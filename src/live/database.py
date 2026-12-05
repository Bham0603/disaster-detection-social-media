from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional

from src.live.schema import parse_created_at

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _compute_text_hash(text: str) -> str:
    cleaned = re.sub(r"https?://\S+", "", (text or "").lower())
    cleaned = re.sub(r"[^a-z0-9]", "", cleaned)
    return hashlib.md5(cleaned.encode("utf-8")).hexdigest() if cleaned else ""


class LiveDatabase:
    """Thread- and multi-process-safe SQLite store for live disaster monitoring."""

    def __init__(self, db_path: str = "data/live/incidents.db"):
        self.db_path = db_path
        self._mem_conn: Optional[sqlite3.Connection] = None
        if self.db_path != ":memory:":
            parent = os.path.dirname(os.path.abspath(db_path))
            if parent:
                os.makedirs(parent, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        if self.db_path == ":memory:":
            if self._mem_conn is None:
                self._mem_conn = sqlite3.connect(
                    ":memory:", timeout=30.0, check_same_thread=False
                )
                self._configure_connection(self._mem_conn, is_memory=True)
            return self._mem_conn

        conn = sqlite3.connect(self.db_path, timeout=30.0)
        self._configure_connection(conn, is_memory=False)
        return conn

    @staticmethod
    def _configure_connection(conn: sqlite3.Connection, is_memory: bool) -> None:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 30000")
        if not is_memory:
            try:
                conn.execute("PRAGMA journal_mode = WAL")
            except sqlite3.OperationalError:
                # Some read-only/network filesystems do not support WAL
                pass

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            if self.db_path != ":memory:":
                conn.close()

    def close(self) -> None:
        if self._mem_conn is not None:
            self._mem_conn.close()
            self._mem_conn = None

    @staticmethod
    def _existing_columns(cursor: sqlite3.Cursor, table_name: str) -> set[str]:
        cursor.execute(f"PRAGMA table_info({table_name})")
        return {row[1] for row in cursor.fetchall()}

    @staticmethod
    def _safe_add_columns(
        cursor: sqlite3.Cursor, table_name: str, columns: list[tuple[str, str]]
    ) -> None:
        existing = LiveDatabase._existing_columns(cursor, table_name)
        for col, dtype in columns:
            if col not in existing:
                cursor.execute(f"ALTER TABLE {table_name} ADD COLUMN {col} {dtype}")

    def _init_db(self) -> None:
        with self._connection() as conn:
            c = conn.cursor()

            # 1. Legacy/compatible posts table
            c.execute(
                """
                CREATE TABLE IF NOT EXISTS posts (
                    id TEXT PRIMARY KEY,
                    source TEXT,
                    author TEXT,
                    text TEXT,
                    created_at TIMESTAMP,
                    language TEXT,
                    post_url TEXT,
                    media_urls TEXT,
                    is_repost BOOLEAN,
                    raw_payload TEXT,
                    external_post_id TEXT,
                    collected_at TIMESTAMP,
                    text_hash TEXT
                )
                """
            )
            self._safe_add_columns(
                c,
                "posts",
                [
                    ("external_post_id", "TEXT"),
                    ("collected_at", "TIMESTAMP"),
                    ("text_hash", "TEXT"),
                ],
            )

            # 2. Incidents table (supports both canonical dashboard fields and Section 5 fields)
            c.execute(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    incident_id TEXT PRIMARY KEY,
                    title TEXT,
                    description TEXT,
                    representative_text TEXT,
                    disaster_type TEXT,
                    disaster_event TEXT,
                    severity TEXT,
                    severity_score REAL,
                    severity_level TEXT,
                    urgency TEXT,
                    urgency_score REAL,
                    urgency_level TEXT,
                    confidence REAL,
                    confidence_score REAL,
                    post_count INTEGER DEFAULT 1,
                    humanitarian_category TEXT,
                    primary_location TEXT,
                    city TEXT,
                    region TEXT,
                    country TEXT,
                    latitude REAL,
                    longitude REAL,
                    locations_ranked TEXT,
                    location_confidence REAL,
                    source TEXT,
                    source_url TEXT,
                    external_event_id TEXT,
                    verification_status TEXT DEFAULT 'unverified_social',
                    evidence_keywords TEXT,
                    first_seen_at TIMESTAMP,
                    last_activity_at TIMESTAMP,
                    created_at TIMESTAMP,
                    updated_at TIMESTAMP,
                    status TEXT DEFAULT 'ACTIVE',
                    embedding BLOB
                )
                """
            )
            self._safe_add_columns(
                c,
                "incidents",
                [
                    ("title", "TEXT"),
                    ("description", "TEXT"),
                    ("disaster_type", "TEXT"),
                    ("severity", "TEXT"),
                    ("severity_score", "REAL"),
                    ("urgency", "TEXT"),
                    ("urgency_score", "REAL"),
                    ("confidence_score", "REAL"),
                    ("city", "TEXT"),
                    ("country", "TEXT"),
                    ("region", "TEXT"),
                    ("latitude", "REAL"),
                    ("longitude", "REAL"),
                    ("locations_ranked", "TEXT"),
                    ("location_confidence", "REAL"),
                    ("source", "TEXT"),
                    ("source_url", "TEXT"),
                    ("external_event_id", "TEXT"),
                    ("verification_status", "TEXT DEFAULT 'unverified_social'"),
                    ("evidence_keywords", "TEXT"),
                    ("created_at", "TIMESTAMP"),
                    ("updated_at", "TIMESTAMP"),
                ],
            )

            # Non-destructive backfill of newly added alias columns when NULL
            c.execute(
                """
                UPDATE incidents
                SET
                    description = COALESCE(description, representative_text),
                    representative_text = COALESCE(representative_text, description),
                    disaster_type = COALESCE(disaster_type, disaster_event),
                    disaster_event = COALESCE(disaster_event, disaster_type),
                    severity = COALESCE(severity, severity_level),
                    severity_level = COALESCE(severity_level, severity),
                    urgency = COALESCE(urgency, urgency_level),
                    urgency_level = COALESCE(urgency_level, urgency),
                    confidence_score = COALESCE(confidence_score, confidence),
                    confidence = COALESCE(confidence, confidence_score),
                    city = COALESCE(city, primary_location),
                    created_at = COALESCE(created_at, first_seen_at),
                    first_seen_at = COALESCE(first_seen_at, created_at),
                    updated_at = COALESCE(updated_at, last_activity_at),
                    last_activity_at = COALESCE(last_activity_at, updated_at),
                    verification_status = COALESCE(verification_status, 'unverified_social')
                """
            )

            # 3. Incident-Posts mapping table (preserved for compatibility)
            c.execute(
                """
                CREATE TABLE IF NOT EXISTS incident_posts (
                    incident_id TEXT,
                    post_id TEXT,
                    PRIMARY KEY (incident_id, post_id),
                    FOREIGN KEY (incident_id) REFERENCES incidents(incident_id) ON DELETE CASCADE,
                    FOREIGN KEY (post_id) REFERENCES posts(id) ON DELETE CASCADE
                )
                """
            )

            # 4. Normalized source_posts entity (Section 5)
            c.execute(
                """
                CREATE TABLE IF NOT EXISTS source_posts (
                    post_id TEXT PRIMARY KEY,
                    incident_id TEXT,
                    provider TEXT NOT NULL,
                    external_post_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    text_hash TEXT,
                    post_url TEXT,
                    author TEXT,
                    published_at TIMESTAMP,
                    collected_at TIMESTAMP NOT NULL,
                    language TEXT,
                    media_urls TEXT,
                    is_repost INTEGER DEFAULT 0,
                    raw_payload TEXT,
                    FOREIGN KEY (incident_id) REFERENCES incidents(incident_id) ON DELETE SET NULL,
                    UNIQUE (provider, external_post_id)
                )
                """
            )

            # Safe backfill from legacy posts + incident_posts if upgrading an existing DB
            c.execute(
                """
                INSERT OR IGNORE INTO source_posts (
                    post_id, incident_id, provider, external_post_id, text, text_hash,
                    post_url, author, published_at, collected_at, language, media_urls,
                    is_repost, raw_payload
                )
                SELECT
                    p.id,
                    (SELECT ip.incident_id FROM incident_posts ip WHERE ip.post_id = p.id LIMIT 1),
                    COALESCE(p.source, 'unknown'),
                    COALESCE(p.external_post_id, p.id),
                    COALESCE(p.text, ''),
                    p.text_hash,
                    p.post_url,
                    p.author,
                    p.created_at,
                    COALESCE(p.collected_at, p.created_at, ?),
                    p.language,
                    p.media_urls,
                    COALESCE(p.is_repost, 0),
                    p.raw_payload
                FROM posts p
                """,
                (_utc_now_iso(),),
            )

            # 5. Ingestion logs entity (Section 5)
            c.execute(
                """
                CREATE TABLE IF NOT EXISTS ingestion_logs (
                    ingestion_id TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    started_at TIMESTAMP NOT NULL,
                    completed_at TIMESTAMP,
                    posts_fetched INTEGER NOT NULL DEFAULT 0,
                    posts_processed INTEGER NOT NULL DEFAULT 0,
                    incidents_created INTEGER NOT NULL DEFAULT 0,
                    incidents_updated INTEGER NOT NULL DEFAULT 0,
                    duplicates_ignored INTEGER NOT NULL DEFAULT 0,
                    errors INTEGER NOT NULL DEFAULT 0,
                    error_details TEXT,
                    status TEXT NOT NULL
                )
                """
            )

            # 6. Service state / health tracking
            c.execute(
                """
                CREATE TABLE IF NOT EXISTS service_status (
                    service_key TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    pid INTEGER,
                    provider TEXT,
                    last_heartbeat TIMESTAMP,
                    last_successful_poll TIMESTAMP,
                    next_scheduled_poll TIMESTAMP,
                    last_error TEXT,
                    metadata TEXT,
                    updated_at TIMESTAMP NOT NULL
                )
                """
            )

            # 7. Indexes for fast filtering & deduplication
            indexes = [
                "CREATE INDEX IF NOT EXISTS idx_incidents_status ON incidents(status)",
                "CREATE INDEX IF NOT EXISTS idx_incidents_disaster_type ON incidents(disaster_type)",
                "CREATE INDEX IF NOT EXISTS idx_incidents_country ON incidents(country)",
                "CREATE INDEX IF NOT EXISTS idx_incidents_severity_level ON incidents(severity_level)",
                "CREATE INDEX IF NOT EXISTS idx_incidents_verification ON incidents(verification_status)",
                "CREATE INDEX IF NOT EXISTS idx_incidents_created_at ON incidents(created_at)",
                "CREATE INDEX IF NOT EXISTS idx_incidents_updated_at ON incidents(updated_at)",
                "CREATE INDEX IF NOT EXISTS idx_incidents_source ON incidents(source)",
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_incidents_source_ext ON incidents(source, external_event_id) WHERE source IS NOT NULL AND external_event_id IS NOT NULL",
                "CREATE INDEX IF NOT EXISTS idx_posts_text_hash ON posts(text_hash)",
                "CREATE INDEX IF NOT EXISTS idx_posts_created_at ON posts(created_at)",
                "CREATE INDEX IF NOT EXISTS idx_source_posts_incident ON source_posts(incident_id)",
                "CREATE INDEX IF NOT EXISTS idx_source_posts_hash ON source_posts(text_hash)",
                "CREATE INDEX IF NOT EXISTS idx_source_posts_published ON source_posts(published_at)",
                "CREATE INDEX IF NOT EXISTS idx_ingestion_logs_provider ON ingestion_logs(provider, started_at)",
                "CREATE INDEX IF NOT EXISTS idx_ingestion_logs_status ON ingestion_logs(status)",
            ]
            for idx_sql in indexes:
                c.execute(idx_sql)

    @staticmethod
    def _prepare_incident_fields(incident: Dict[str, Any]) -> Dict[str, Any]:
        """Synchronize canonical and legacy incident fields prior to persistence."""
        data = dict(incident)

        locs_ranked = data.get("locations_ranked")
        if isinstance(locs_ranked, (list, dict)):
            locs_ranked = json.dumps(locs_ranked)
        data["locations_ranked"] = locs_ranked

        evidence_kw = data.get("evidence_keywords")
        if isinstance(evidence_kw, (list, dict)):
            evidence_kw = json.dumps(evidence_kw)
        data["evidence_keywords"] = evidence_kw

        rep_text = data.get("representative_text") or data.get("description") or ""
        desc = data.get("description") or rep_text
        title = data.get("title")
        if not title:
            snippet = rep_text.strip().replace("\n", " ")
            title = snippet[:117] + "..." if len(snippet) > 120 else snippet

        disaster_type = data.get("disaster_type") or data.get("disaster_event") or "other"
        disaster_event = data.get("disaster_event") or disaster_type

        sev_lvl = data.get("severity_level") or data.get("severity") or "low"
        urg_lvl = data.get("urgency_level") or data.get("urgency") or "normal"

        conf = data.get("confidence")
        if conf is None:
            conf = data.get("confidence_score")
        conf_score = data.get("confidence_score") if data.get("confidence_score") is not None else conf

        first_seen = data.get("first_seen_at") or data.get("created_at") or _utc_now_iso()
        last_seen = data.get("last_activity_at") or data.get("updated_at") or first_seen

        city = data.get("city") or data.get("primary_location")

        data.update(
            {
                "title": title,
                "description": desc,
                "representative_text": rep_text,
                "disaster_type": disaster_type,
                "disaster_event": disaster_event,
                "severity": sev_lvl,
                "severity_level": sev_lvl,
                "urgency": urg_lvl,
                "urgency_level": urg_lvl,
                "confidence": conf,
                "confidence_score": conf_score,
                "city": city,
                "first_seen_at": first_seen,
                "created_at": data.get("created_at") or first_seen,
                "last_activity_at": last_seen,
                "updated_at": data.get("updated_at") or last_seen,
                "verification_status": data.get("verification_status") or "unverified_social",
                "status": data.get("status") or "ACTIVE",
                "post_count": int(data.get("post_count") or 1),
            }
        )
        return data

    def insert_post(self, post_data: Dict[str, Any]) -> bool:
        """Insert normalized post into both `posts` and `source_posts`.

        Returns True if inserted, False if duplicate (by post_id or provider+external_post_id).
        """
        post_id = post_data["post_id"]
        provider = post_data["source"]
        external_post_id = post_data.get("external_post_id") or post_id
        text = post_data.get("text") or ""
        text_hash = _compute_text_hash(text)
        published_at = parse_created_at(post_data["created_at"]).isoformat()
        collected_raw = post_data.get("collected_at")
        collected_at = (
            parse_created_at(collected_raw).isoformat()
            if collected_raw is not None
            else _utc_now_iso()
        )
        media_urls_json = json.dumps(post_data.get("media_urls", []))
        raw_payload_json = json.dumps(post_data.get("raw_payload_reference") or {}, default=str)
        is_repost = 1 if post_data.get("is_repost", False) else 0

        try:
            with self._connection() as conn:
                c = conn.cursor()
                c.execute(
                    """
                    INSERT INTO posts (
                        id, source, author, text, created_at, language, post_url,
                        media_urls, is_repost, raw_payload, external_post_id, collected_at, text_hash
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        post_id,
                        provider,
                        post_data.get("author_id_or_handle"),
                        text,
                        published_at,
                        post_data.get("language"),
                        post_data.get("post_url"),
                        media_urls_json,
                        is_repost,
                        raw_payload_json,
                        external_post_id,
                        collected_at,
                        text_hash,
                    ),
                )
                c.execute(
                    """
                    INSERT INTO source_posts (
                        post_id, incident_id, provider, external_post_id, text, text_hash,
                        post_url, author, published_at, collected_at, language, media_urls,
                        is_repost, raw_payload
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        post_id,
                        post_data.get("incident_id"),
                        provider,
                        external_post_id,
                        text,
                        text_hash,
                        post_data.get("post_url"),
                        post_data.get("author_id_or_handle"),
                        published_at,
                        collected_at,
                        post_data.get("language"),
                        media_urls_json,
                        is_repost,
                        raw_payload_json,
                    ),
                )
            return True
        except sqlite3.IntegrityError:
            return False

    def has_text_hash(self, text_hash: str) -> bool:
        if not text_hash:
            return False
        rows = self.execute_query(
            "SELECT 1 FROM source_posts WHERE text_hash = ? LIMIT 1", (text_hash,)
        )
        return bool(rows)

    def insert_incident(self, incident: Dict[str, Any]) -> None:
        data = self._prepare_incident_fields(incident)
        with self._connection() as conn:
            c = conn.cursor()
            c.execute(
                """
                INSERT INTO incidents (
                    incident_id, title, description, representative_text,
                    disaster_type, disaster_event,
                    severity, severity_score, severity_level,
                    urgency, urgency_score, urgency_level,
                    confidence, confidence_score, post_count, humanitarian_category,
                    primary_location, city, region, country, latitude, longitude,
                    locations_ranked, location_confidence,
                    source, source_url, external_event_id, verification_status, evidence_keywords,
                    first_seen_at, last_activity_at, created_at, updated_at, status, embedding
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    data["incident_id"],
                    data["title"],
                    data["description"],
                    data["representative_text"],
                    data["disaster_type"],
                    data["disaster_event"],
                    data["severity"],
                    data.get("severity_score"),
                    data["severity_level"],
                    data["urgency"],
                    data.get("urgency_score"),
                    data["urgency_level"],
                    data.get("confidence"),
                    data.get("confidence_score"),
                    data["post_count"],
                    data.get("humanitarian_category"),
                    data.get("primary_location"),
                    data.get("city"),
                    data.get("region"),
                    data.get("country"),
                    data.get("latitude"),
                    data.get("longitude"),
                    data.get("locations_ranked"),
                    data.get("location_confidence"),
                    data.get("source"),
                    data.get("source_url"),
                    data.get("external_event_id"),
                    data["verification_status"],
                    data.get("evidence_keywords"),
                    data["first_seen_at"],
                    data["last_activity_at"],
                    data["created_at"],
                    data["updated_at"],
                    data["status"],
                    data.get("embedding"),
                ),
            )

    def update_incident(self, incident: Dict[str, Any]) -> None:
        data = self._prepare_incident_fields(incident)
        data["updated_at"] = _utc_now_iso()
        with self._connection() as conn:
            c = conn.cursor()
            c.execute(
                """
                UPDATE incidents
                SET
                    title=?, description=?, representative_text=?,
                    disaster_type=?, disaster_event=?,
                    severity=?, severity_score=?, severity_level=?,
                    urgency=?, urgency_score=?, urgency_level=?,
                    confidence=?, confidence_score=?, post_count=?, humanitarian_category=?,
                    primary_location=?, city=?, region=?, country=?, latitude=?, longitude=?,
                    locations_ranked=?, location_confidence=?,
                    source=?, source_url=?, external_event_id=?, verification_status=?, evidence_keywords=?,
                    last_activity_at=?, updated_at=?, status=?, embedding=?
                WHERE incident_id=?
                """,
                (
                    data["title"],
                    data["description"],
                    data["representative_text"],
                    data["disaster_type"],
                    data["disaster_event"],
                    data["severity"],
                    data.get("severity_score"),
                    data["severity_level"],
                    data["urgency"],
                    data.get("urgency_score"),
                    data["urgency_level"],
                    data.get("confidence"),
                    data.get("confidence_score"),
                    data["post_count"],
                    data.get("humanitarian_category"),
                    data.get("primary_location"),
                    data.get("city"),
                    data.get("region"),
                    data.get("country"),
                    data.get("latitude"),
                    data.get("longitude"),
                    data.get("locations_ranked"),
                    data.get("location_confidence"),
                    data.get("source"),
                    data.get("source_url"),
                    data.get("external_event_id"),
                    data["verification_status"],
                    data.get("evidence_keywords"),
                    data["last_activity_at"],
                    data["updated_at"],
                    data["status"],
                    data.get("embedding"),
                    data["incident_id"],
                ),
            )

    def add_post_to_incident(self, incident_id: str, post_id: str) -> None:
        with self._connection() as conn:
            c = conn.cursor()
            post_exists = c.execute(
                "SELECT 1 FROM posts WHERE id = ? LIMIT 1", (post_id,)
            ).fetchone()
            if post_exists:
                c.execute(
                    "INSERT OR IGNORE INTO incident_posts (incident_id, post_id) VALUES (?, ?)",
                    (incident_id, post_id),
                )
            c.execute(
                "UPDATE source_posts SET incident_id = ? WHERE post_id = ?",
                (incident_id, post_id),
            )

    def get_active_incidents(self) -> List[Dict[str, Any]]:
        return self.execute_query("SELECT * FROM incidents WHERE status = 'ACTIVE'")

    def get_incident_by_external_id(
        self, source: str, external_event_id: str
    ) -> Optional[Dict[str, Any]]:
        if not source or not external_event_id:
            return None
        rows = self.execute_query(
            "SELECT * FROM incidents WHERE source = ? AND external_event_id = ? LIMIT 1",
            (source, external_event_id),
        )
        return rows[0] if rows else None

    def get_incident_posts(self, incident_id: str) -> List[Dict[str, Any]]:
        return self.execute_query(
            """
            SELECT sp.*
            FROM source_posts sp
            WHERE sp.incident_id = ?
            ORDER BY sp.published_at DESC
            """,
            (incident_id,),
        )

    def start_ingestion_log(
        self, provider: str, ingestion_id: Optional[str] = None
    ) -> str:
        log_id = ingestion_id or f"ing_{uuid.uuid4().hex[:12]}"
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO ingestion_logs (
                    ingestion_id, provider, started_at, status
                ) VALUES (?, ?, ?, 'RUNNING')
                """,
                (log_id, provider, _utc_now_iso()),
            )
        return log_id

    def complete_ingestion_log(
        self,
        ingestion_id: str,
        status: str,
        posts_fetched: int = 0,
        posts_processed: int = 0,
        incidents_created: int = 0,
        incidents_updated: int = 0,
        duplicates_ignored: int = 0,
        errors: int = 0,
        error_details: Optional[str] = None,
    ) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                UPDATE ingestion_logs
                SET completed_at=?, posts_fetched=?, posts_processed=?,
                    incidents_created=?, incidents_updated=?, duplicates_ignored=?,
                    errors=?, error_details=?, status=?
                WHERE ingestion_id=?
                """,
                (
                    _utc_now_iso(),
                    int(posts_fetched),
                    int(posts_processed),
                    int(incidents_created),
                    int(incidents_updated),
                    int(duplicates_ignored),
                    int(errors),
                    error_details,
                    status,
                    ingestion_id,
                ),
            )

    def get_recent_ingestion_logs(self, limit: int = 20) -> List[Dict[str, Any]]:
        return self.execute_query(
            "SELECT * FROM ingestion_logs ORDER BY started_at DESC LIMIT ?",
            (int(limit),),
        )

    def update_service_status(self, service_key: str, **kwargs: Any) -> None:
        existing = self.get_service_status(service_key) or {}
        now_iso = _utc_now_iso()
        metadata = kwargs.get("metadata", existing.get("metadata"))
        if isinstance(metadata, (dict, list)):
            metadata = json.dumps(metadata)

        payload = {
            "service_key": service_key,
            "status": kwargs.get("status", existing.get("status", "UNKNOWN")),
            "pid": kwargs.get("pid", existing.get("pid")),
            "provider": kwargs.get("provider", existing.get("provider")),
            "last_heartbeat": kwargs.get("last_heartbeat", existing.get("last_heartbeat")),
            "last_successful_poll": kwargs.get(
                "last_successful_poll", existing.get("last_successful_poll")
            ),
            "next_scheduled_poll": kwargs.get(
                "next_scheduled_poll", existing.get("next_scheduled_poll")
            ),
            "last_error": kwargs.get("last_error", existing.get("last_error")),
            "metadata": metadata,
            "updated_at": now_iso,
        }
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO service_status (
                    service_key, status, pid, provider, last_heartbeat,
                    last_successful_poll, next_scheduled_poll, last_error, metadata, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(service_key) DO UPDATE SET
                    status=excluded.status,
                    pid=excluded.pid,
                    provider=excluded.provider,
                    last_heartbeat=excluded.last_heartbeat,
                    last_successful_poll=excluded.last_successful_poll,
                    next_scheduled_poll=excluded.next_scheduled_poll,
                    last_error=excluded.last_error,
                    metadata=excluded.metadata,
                    updated_at=excluded.updated_at
                """,
                (
                    payload["service_key"],
                    payload["status"],
                    payload["pid"],
                    payload["provider"],
                    payload["last_heartbeat"],
                    payload["last_successful_poll"],
                    payload["next_scheduled_poll"],
                    payload["last_error"],
                    payload["metadata"],
                    payload["updated_at"],
                ),
            )

    def get_service_status(self, service_key: str) -> Optional[Dict[str, Any]]:
        rows = self.execute_query(
            "SELECT * FROM service_status WHERE service_key = ? LIMIT 1",
            (service_key,),
        )
        return rows[0] if rows else None

    def get_table_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for table in ("incidents", "posts", "source_posts", "incident_posts", "ingestion_logs"):
            rows = self.execute_query(f"SELECT COUNT(*) AS cnt FROM {table}")
            counts[table] = int(rows[0]["cnt"]) if rows else 0
        return counts

    def check_integrity(self) -> Dict[str, Any]:
        with self._connection() as conn:
            c = conn.cursor()
            c.execute("PRAGMA integrity_check")
            integrity_rows = [r[0] for r in c.fetchall()]
            c.execute("PRAGMA foreign_key_check")
            fk_violations = c.fetchall()

        counts = self.get_table_counts()
        ok = integrity_rows == ["ok"] and len(fk_violations) == 0
        return {
            "ok": ok,
            "integrity_check": integrity_rows,
            "foreign_key_violations": len(fk_violations),
            "table_counts": counts,
        }

    def execute_query(self, query: str, params: tuple = ()) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            conn.row_factory = sqlite3.Row
            c = conn.cursor()
            c.execute(query, params)
            return [dict(row) for row in c.fetchall()]
