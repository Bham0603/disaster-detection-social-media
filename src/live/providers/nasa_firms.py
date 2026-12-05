from __future__ import annotations

import csv
import io
import logging
import os
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import requests

from src.live.providers.base import LiveProvider, request_with_retry
from src.live.schema import NormalizedPost

logger = logging.getLogger(__name__)


class NASAFIRMSProvider(LiveProvider):
    """NASA FIRMS active fire thermal anomaly provider.

    Supports two sanctioned access modes:
    1. Authenticated Area CSV API (`NASA_FIRMS_MAP_KEY` env var).
    2. Public 24-hour global NRT CSV feeds (MODIS C6.1 / VIIRS) when no MAP_KEY is set.

    Filters for high-confidence, high-FRP detections and aggregates nearby detections
    into spatial grid clusters to avoid flooding the database with single-pixel burns.
    Attribution: "NASA FIRMS (LANCE)"
    """

    provider_name = "nasa_firms"
    is_official = True
    attribution = "NASA FIRMS (LANCE)"
    requires_credentials = False
    supports_query_search = False

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        firms_cfg = self.config.get("providers", {}).get("nasa_firms", {})
        self.map_key = os.environ.get("NASA_FIRMS_MAP_KEY", "").strip()
        self.source_instrument = firms_cfg.get("instrument", "VIIRS_SNPP_NRT")
        self.public_csv_url = firms_cfg.get(
            "public_csv_url",
            "https://firms.modaps.eosdis.nasa.gov/data/active_fire/modis-c6.1/csv/MODIS_C6_1_Global_24h.csv",
        )
        self.min_frp = float(firms_cfg.get("min_frp", 80.0))
        self.min_confidence = float(firms_cfg.get("min_confidence", 80.0))
        self.max_clusters = int(firms_cfg.get("max_clusters", 25))

    @staticmethod
    def _parse_confidence(val: Any) -> float:
        s = str(val or "").strip().lower()
        if s in {"h", "high"}:
            return 90.0
        if s in {"n", "nominal"}:
            return 60.0
        if s in {"l", "low"}:
            return 25.0
        try:
            return float(s)
        except (TypeError, ValueError):
            return 0.0

    def _get_feed_url(self) -> str:
        if self.map_key:
            return (
                f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
                f"{self.map_key}/{self.source_instrument}/world/1"
            )
        return self.public_csv_url

    def fetch_posts(self, query: str = "", limit: int = 25) -> List[NormalizedPost]:
        self.last_error = None
        url = self._get_feed_url()
        try:
            resp = request_with_retry(
                requests.get,
                url,
                max_retries=self.max_retries,
                timeout=max(self.timeout, 15.0),
            )
            reader = csv.DictReader(io.StringIO(resp.text))
            buckets: Dict[Tuple[float, float, str], List[Dict[str, Any]]] = defaultdict(list)

            for row in reader:
                try:
                    lat = float(row["latitude"])
                    lon = float(row["longitude"])
                    frp = float(row.get("frp") or 0.0)
                except (KeyError, TypeError, ValueError):
                    continue

                conf = self._parse_confidence(row.get("confidence"))
                if conf < self.min_confidence or frp < self.min_frp:
                    continue

                acq_date = str(row.get("acq_date") or "").strip()
                # Aggregate within ~0.5 degree grid cells per acquisition date
                cell_key = (round(lat * 2.0) / 2.0, round(lon * 2.0) / 2.0, acq_date)
                buckets[cell_key].append(
                    {
                        "lat": lat,
                        "lon": lon,
                        "frp": frp,
                        "conf": conf,
                        "acq_date": acq_date,
                        "acq_time": str(row.get("acq_time") or "0000").zfill(4),
                        "satellite": row.get("satellite") or self.source_instrument,
                    }
                )

            ranked = sorted(
                buckets.items(),
                key=lambda kv: (len(kv[1]), max(item["frp"] for item in kv[1])),
                reverse=True,
            )[: min(int(limit or self.max_clusters), self.max_clusters)]

            records: List[NormalizedPost] = []
            for (cell_lat, cell_lon, acq_date), items in ranked:
                avg_lat = sum(x["lat"] for x in items) / len(items)
                avg_lon = sum(x["lon"] for x in items) / len(items)
                max_frp = max(x["frp"] for x in items)
                avg_conf = sum(x["conf"] for x in items) / len(items)
                latest_time = max(x["acq_time"] for x in items)
                sat = items[0]["satellite"]

                try:
                    dt = datetime.strptime(f"{acq_date} {latest_time[:4]}", "%Y-%m-%d %H%M").replace(
                        tzinfo=timezone.utc
                    )
                except ValueError:
                    dt = datetime.now(timezone.utc)

                ext_id = f"firms_{cell_lat:.1f}_{cell_lon:.1f}_{acq_date}"
                if max_frp >= 300 or len(items) >= 10:
                    sev_score, sev_lvl = 78.0, "high"
                    urg_score, urg_lvl = 74.0, "emergency"
                else:
                    sev_score, sev_lvl = 55.0, "moderate"
                    urg_score, urg_lvl = 50.0, "important"

                text = (
                    f"NASA FIRMS detected {len(items)} high-confidence thermal hotspot(s) "
                    f"near ({avg_lat:.2f}, {avg_lon:.2f}) via {sat}; peak FRP {max_frp:.1f} MW."
                )

                records.append(
                    NormalizedPost(
                        post_id=f"nasa_firms_{ext_id}",
                        external_post_id=ext_id,
                        source="nasa_firms",
                        author_id_or_handle="NASA FIRMS (LANCE)",
                        text=text,
                        created_at=dt,
                        collected_at=datetime.now(timezone.utc),
                        language="en",
                        post_url="https://firms.modaps.eosdis.nasa.gov/map/",
                        media_urls=[],
                        is_repost=False,
                        is_official_source=True,
                        verification_status="official_sensor",
                        provider_metadata={
                            "external_event_id": ext_id,
                            "title": f"Active Wildfire Thermal Hotspot ({avg_lat:.2f}, {avg_lon:.2f})",
                            "disaster_type": "wildfire",
                            "latitude": round(avg_lat, 5),
                            "longitude": round(avg_lon, 5),
                            "severity_score": sev_score,
                            "severity_level": sev_lvl,
                            "urgency_score": urg_score,
                            "urgency_level": urg_lvl,
                            "confidence": round(min(0.95, avg_conf / 100.0), 2),
                            "humanitarian_category": "caution_and_advice",
                            "detection_count": len(items),
                            "max_frp_mw": round(max_frp, 1),
                            "attribution": self.attribution,
                        },
                        raw_payload_reference={
                            "cell": [cell_lat, cell_lon],
                            "acq_date": acq_date,
                            "detections": len(items),
                            "max_frp": max_frp,
                        },
                    )
                )

            self.last_status = "OK"
            return records
        except Exception as e:
            self.last_error = f"NASA FIRMS fetch error: {e}"
            self.last_status = "ERROR"
            logger.warning(self.last_error)
            return []

    def health_check(self) -> Tuple[bool, str]:
        try:
            resp = request_with_retry(
                requests.head,
                self._get_feed_url(),
                max_retries=1,
                timeout=min(self.timeout, 8.0),
            )
            mode = "MAP_KEY API" if self.map_key else "Public 24h CSV feed"
            self.last_status = "OK"
            self.last_error = None
            return True, f"NASA FIRMS healthy ({mode}, status {resp.status_code})"
        except Exception as e:
            self.last_status = "ERROR"
            self.last_error = str(e)
            return False, f"NASA FIRMS connection failed: {e}"
