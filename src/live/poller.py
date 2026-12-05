from __future__ import annotations

import logging
import os
import signal
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

from src.live.database import LiveDatabase
from src.live.deduplication import Deduplicator
from src.live.incident_assignment import IncidentAssigner
from src.live.live_processor import LiveProcessor
from src.live.providers import create_provider
from src.live.providers.base import LiveProvider
from src.live.providers.bluesky import BlueskyProvider
from src.live.providers.x_api import XProvider
from src.live.schema import NormalizedPost

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class LivePoller:
    """Orchestrates multi-provider live ingestion, AI processing, and SQLite persistence."""

    def __init__(
        self,
        config: Dict[str, Any],
        providers_override: Optional[List[str]] = None,
        stop_file: Optional[str | Path] = None,
    ):
        load_dotenv(override=False)
        self.config = config or {}
        self.stop_event = threading.Event()
        self.stop_file = Path(stop_file) if stop_file else None

        db_path = self.config.get("storage", {}).get("database_path", "data/live/incidents.db")
        self.db = LiveDatabase(db_path)

        self.dedup = Deduplicator(self.db)
        self.processor = LiveProcessor(self.config)
        self.assigner = IncidentAssigner(self.db, self.config)

        self.providers: Dict[str, Any] = {}
        self.provider_init_errors: Dict[str, str] = {}
        self._init_providers(providers_override)

        # Keep `.provider` attribute for compatibility with callers/tests expecting primary provider
        self.provider = next(iter(self.providers.values()), None)

    def _init_providers(self, providers_override: Optional[List[str]] = None) -> None:
        provider_cfg = self.config.get("provider", {})
        if providers_override:
            names = [p.strip().lower() for p in providers_override if p and p.strip()]
        elif provider_cfg.get("enabled"):
            names = [str(p).strip().lower() for p in provider_cfg.get("enabled", []) if str(p).strip()]
        else:
            names = [str(provider_cfg.get("default", "bluesky")).strip().lower()]

        for name in names:
            try:
                # Preserve direct module-level references for existing unit test mocks
                if name == "bluesky":
                    prov = BlueskyProvider(self.config)
                elif name in {"x", "x_api"}:
                    prov = XProvider(self.config)
                else:
                    prov = create_provider(name, self.config)

                self.providers[name] = prov
                is_healthy, msg = prov.health_check()
                self.db.update_service_status(
                    f"provider:{name}",
                    status="HEALTHY" if is_healthy else "DISCONNECTED",
                    provider=name,
                    last_error=None if is_healthy else msg,
                )
                if is_healthy:
                    logger.info("Provider '%s' healthy: %s", name, msg)
                else:
                    logger.warning("Provider '%s' health check failed: %s", name, msg)
            except Exception as exc:
                self.provider_init_errors[name] = str(exc)
                self.db.update_service_status(
                    f"provider:{name}",
                    status="ERROR",
                    provider=name,
                    last_error=str(exc),
                )
                logger.error("Failed to initialize provider '%s': %s", name, exc)

        if not self.providers and len(names) == 1 and names[0] not in {"bluesky", "x", "x_api", "usgs", "gdacs", "nasa_firms", "reliefweb"}:
            raise ValueError(f"Unknown provider: {names[0]}")

    def _should_stop(self) -> bool:
        if self.stop_event.is_set():
            return True
        if self.stop_file and self.stop_file.exists():
            return True
        return False

    def request_stop(self) -> None:
        self.stop_event.set()

    def _run_provider_cycle(self, prov_name: str, prov: Any) -> Dict[str, int]:
        queries = self.config.get("queries", {}).get("disaster_keywords", [])
        limit = int(self.config.get("polling", {}).get("batch_size", 20))
        max_posts = int(self.config.get("polling", {}).get("max_posts_per_cycle", 150))

        metrics = {
            "fetched": 0,
            "duplicates": 0,
            "processed": 0,
            "incidents_updated": 0,
            "incidents_created": 0,
            "errors": 0,
        }

        ingestion_id = self.db.start_ingestion_log(prov_name)
        error_messages: List[str] = []

        try:
            posts: List[NormalizedPost] = []
            if isinstance(prov, LiveProvider):
                posts, fetch_errors = prov.fetch_for_cycle(queries=queries, limit=limit)
                for err in fetch_errors:
                    metrics["errors"] += 1
                    error_messages.append(err)
            else:
                # Backward-compatible path for mocked providers in tests
                if getattr(prov, "supports_query_search", True):
                    for q in queries:
                        try:
                            batch = prov.fetch_posts(q, limit=limit)
                            posts.extend(batch)
                            last_err = getattr(prov, "last_error", None)
                            if isinstance(last_err, str) and last_err:
                                metrics["errors"] += 1
                                error_messages.append(last_err)
                        except Exception as exc:
                            metrics["errors"] += 1
                            error_messages.append(f"{q}: {exc}")
                else:
                    posts = prov.fetch_posts("", limit=limit)

            if max_posts > 0 and len(posts) > max_posts:
                posts = posts[:max_posts]

            metrics["fetched"] = len(posts)

            for post in posts:
                if self._should_stop():
                    break

                is_repost = getattr(post, "is_repost", False) is True
                if is_repost and self.config.get("filters", {}).get("exclude_reposts", True):
                    metrics["duplicates"] += 1
                    continue

                is_official = getattr(post, "is_official_source", False) is True
                if self.dedup.is_duplicate(
                    post.post_id,
                    post.text,
                    allow_official_update=is_official,
                ):
                    metrics["duplicates"] += 1
                    continue

                inserted = self.db.insert_post(post.model_dump())
                if not inserted:
                    metrics["duplicates"] += 1
                    continue

                try:
                    ai_result = self.processor.process_post(post)
                    if not ai_result:
                        continue

                    metrics["processed"] += 1
                    _, action = self.assigner.assign(ai_result, post.created_at)
                    if action == "CREATED":
                        metrics["incidents_created"] += 1
                    elif action == "UPDATED":
                        metrics["incidents_updated"] += 1
                except Exception as exc:
                    logger.error("Error processing post %s: %s", post.post_id, exc)
                    metrics["errors"] += 1
                    error_messages.append(f"process {post.post_id}: {exc}")

            status = "SUCCESS"
            if metrics["errors"] > 0 and metrics["fetched"] == 0:
                status = "FAILED"
            elif metrics["errors"] > 0:
                status = "PARTIAL"

            self.db.complete_ingestion_log(
                ingestion_id,
                status=status,
                posts_fetched=metrics["fetched"],
                posts_processed=metrics["processed"],
                incidents_created=metrics["incidents_created"],
                incidents_updated=metrics["incidents_updated"],
                duplicates_ignored=metrics["duplicates"],
                errors=metrics["errors"],
                error_details="; ".join(error_messages[:5]) if error_messages else None,
            )

            self.db.update_service_status(
                f"provider:{prov_name}",
                status="HEALTHY" if status != "FAILED" else "DISCONNECTED",
                provider=prov_name,
                last_successful_poll=_utc_now().isoformat() if status != "FAILED" else None,
                last_error="; ".join(error_messages[:3]) if error_messages else None,
                metadata=metrics,
            )
        except Exception as exc:
            metrics["errors"] += 1
            error_messages.append(str(exc))
            self.db.complete_ingestion_log(
                ingestion_id,
                status="FAILED",
                posts_fetched=metrics["fetched"],
                posts_processed=metrics["processed"],
                incidents_created=metrics["incidents_created"],
                incidents_updated=metrics["incidents_updated"],
                duplicates_ignored=metrics["duplicates"],
                errors=metrics["errors"],
                error_details=str(exc),
            )
            self.db.update_service_status(
                f"provider:{prov_name}",
                status="ERROR",
                provider=prov_name,
                last_error=str(exc),
            )
            logger.error("Provider cycle failed for '%s': %s", prov_name, exc)

        return metrics

    def run_cycle(self) -> Dict[str, int]:
        aggregate = {
            "fetched": 0,
            "duplicates": 0,
            "processed": 0,
            "incidents_updated": 0,
            "incidents_created": 0,
            "errors": 0,
        }

        for prov_name, prov in self.providers.items():
            if self._should_stop():
                break
            prov_metrics = self._run_provider_cycle(prov_name, prov)
            for k in aggregate:
                aggregate[k] += prov_metrics.get(k, 0)

        self._update_incident_status()
        return aggregate

    def _update_incident_status(self) -> None:
        active = self.db.get_active_incidents()
        now = _utc_now()
        active_hours = float(
            self.config.get("processing", {}).get("time_windows", {}).get("active_timeout_hours", 24)
        )
        closed_days = float(
            self.config.get("processing", {}).get("time_windows", {}).get("closed_timeout_days", 7)
        )

        for inc in active:
            raw_last = inc.get("last_activity_at") or inc.get("updated_at")
            if not raw_last:
                continue
            last_activity = datetime.fromisoformat(str(raw_last).replace("Z", "+00:00"))
            if last_activity.tzinfo is None:
                last_activity = last_activity.replace(tzinfo=timezone.utc)
            hours_diff = (now - last_activity).total_seconds() / 3600.0

            if hours_diff > (closed_days * 24):
                inc["status"] = "CLOSED"
                self.db.update_incident(inc)
            elif hours_diff > active_hours:
                inc["status"] = "QUIET"
                self.db.update_incident(inc)

    def run_continuous(self, interval_override: Optional[int] = None) -> None:
        interval = int(
            interval_override
            if interval_override is not None
            else self.config.get("polling", {}).get("interval_seconds", 60)
        )
        pid = os.getpid()
        active_providers = ",".join(self.providers.keys())
        logger.info(
            "Starting continuous polling every %ss (providers=%s, pid=%s)",
            interval,
            active_providers,
            pid,
        )

        def _handle_signal(signum, frame):
            logger.info("Received signal %s; shutting down gracefully...", signum)
            self.request_stop()

        try:
            signal.signal(signal.SIGINT, _handle_signal)
            signal.signal(signal.SIGTERM, _handle_signal)
        except ValueError:
            # Signals can only be registered on the main thread
            pass

        self.db.update_service_status(
            "ingestion_worker",
            status="RUNNING",
            pid=pid,
            provider=active_providers,
            last_heartbeat=_utc_now().isoformat(),
            last_error=None,
        )

        try:
            while not self._should_stop():
                start_time = time.time()
                self.db.update_service_status(
                    "ingestion_worker",
                    status="RUNNING",
                    pid=pid,
                    provider=active_providers,
                    last_heartbeat=_utc_now().isoformat(),
                )
                try:
                    metrics = self.run_cycle()
                    elapsed = time.time() - start_time
                    next_poll = (_utc_now() + timedelta(seconds=max(0, interval - elapsed))).isoformat()
                    self.db.update_service_status(
                        "ingestion_worker",
                        status="RUNNING",
                        pid=pid,
                        provider=active_providers,
                        last_heartbeat=_utc_now().isoformat(),
                        last_successful_poll=_utc_now().isoformat(),
                        next_scheduled_poll=next_poll,
                        last_error=None,
                        metadata=metrics,
                    )
                    logger.info("Cycle completed in %.2fs. Metrics: %s", elapsed, metrics)
                except Exception as exc:
                    logger.exception("Unexpected error during polling cycle (recovering): %s", exc)
                    self.db.update_service_status(
                        "ingestion_worker",
                        status="DEGRADED",
                        pid=pid,
                        provider=active_providers,
                        last_heartbeat=_utc_now().isoformat(),
                        last_error=str(exc),
                    )

                elapsed = time.time() - start_time
                sleep_remaining = max(0.0, interval - elapsed)
                slept = 0.0
                while slept < sleep_remaining and not self._should_stop():
                    chunk = min(1.0, sleep_remaining - slept)
                    time.sleep(chunk)
                    slept += chunk
        finally:
            self.db.update_service_status(
                "ingestion_worker",
                status="STOPPED",
                pid=None,
                provider=active_providers,
                last_heartbeat=_utc_now().isoformat(),
                next_scheduled_poll=None,
            )
            logger.info("Continuous ingestion worker stopped cleanly.")
