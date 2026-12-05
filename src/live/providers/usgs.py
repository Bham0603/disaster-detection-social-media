from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import requests

from src.live.providers.base import LiveProvider, request_with_retry
from src.live.schema import NormalizedPost, parse_created_at

logger = logging.getLogger(__name__)


class USGSEarthquakeProvider(LiveProvider):
    """Official USGS Earthquake Hazards GeoJSON feed adapter.

    Documentation: https://earthquake.usgs.gov/earthquakes/feed/v1.0/geojson.php
    Public domain data provided by the U.S. Geological Survey (no API key required).
    """

    provider_name = "usgs"
    is_official = True
    attribution = "USGS Earthquake Hazards Program"
    requires_credentials = False
    supports_query_search = False

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        usgs_cfg = self.config.get("providers", {}).get("usgs", {})
        self.feed_url = usgs_cfg.get(
            "feed_url",
            "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/4.5_day.geojson",
        )
        self.min_magnitude = float(usgs_cfg.get("min_magnitude", 4.5))

    def fetch_posts(self, query: str = "", limit: int = 50) -> List[NormalizedPost]:
        self.last_error = None
        try:
            resp = request_with_retry(
                requests.get,
                self.feed_url,
                max_retries=self.max_retries,
                timeout=self.timeout,
            )
            data = resp.json()
            features = data.get("features", []) or []

            records: List[NormalizedPost] = []
            for feat in features:
                props = feat.get("properties") or {}
                mag = props.get("mag")
                if mag is not None and float(mag) < self.min_magnitude:
                    continue
                norm = self._normalize_feature(feat)
                if norm is not None:
                    records.append(norm)
                if limit and len(records) >= limit:
                    break

            self.last_status = "OK"
            return records
        except Exception as e:
            self.last_error = f"USGS fetch error: {e}"
            self.last_status = "ERROR"
            logger.warning(self.last_error)
            return []

    def _normalize_feature(self, feat: Dict[str, Any]) -> NormalizedPost | None:
        event_id = str(feat.get("id") or "")
        props = feat.get("properties") or {}
        geom = feat.get("geometry") or {}
        coords = geom.get("coordinates") or []
        if not event_id or len(coords) < 2:
            return None

        lon = float(coords[0])
        lat = float(coords[1])
        depth_km = float(coords[2]) if len(coords) > 2 and coords[2] is not None else None
        mag = props.get("mag")
        place = props.get("place") or "Unknown location"
        title = props.get("title") or f"M{mag} Earthquake - {place}"
        tsunami = int(props.get("tsunami") or 0)
        alert = props.get("alert")  # green, yellow, orange, red, or None
        status = props.get("status") or "automatic"

        try:
            created_at = parse_created_at(props.get("time"))
        except (ValueError, TypeError):
            created_at = datetime.now(timezone.utc)

        mag_float = float(mag) if mag is not None else 0.0
        if alert == "red" or mag_float >= 7.0 or tsunami == 1:
            sev_score, sev_lvl = 90.0, "high"
            urg_score, urg_lvl = 92.0, "emergency"
        elif alert in {"orange", "yellow"} or mag_float >= 5.5:
            sev_score, sev_lvl = 68.0, "high"
            urg_score, urg_lvl = 70.0, "emergency"
        elif mag_float >= 4.5:
            sev_score, sev_lvl = 48.0, "moderate"
            urg_score, urg_lvl = 45.0, "important"
        else:
            sev_score, sev_lvl = 25.0, "low"
            urg_score, urg_lvl = 25.0, "normal"

        depth_text = f", depth {depth_km:.1f} km" if depth_km is not None else ""
        tsunami_text = " Tsunami advisory/flag active." if tsunami == 1 else ""
        description = (
            f"USGS reported {title}{depth_text} (status: {status}).{tsunami_text}"
        )

        return NormalizedPost(
            post_id=f"usgs_{event_id}",
            external_post_id=event_id,
            source="usgs",
            author_id_or_handle="USGS Earthquake Hazards Program",
            text=description,
            created_at=created_at,
            collected_at=datetime.now(timezone.utc),
            language="en",
            post_url=props.get("url"),
            media_urls=[],
            is_repost=False,
            is_official_source=True,
            verification_status="official_verified",
            provider_metadata={
                "external_event_id": event_id,
                "title": title,
                "disaster_type": "tsunami" if tsunami == 1 and mag_float >= 6.8 else "earthquake",
                "magnitude": mag_float,
                "depth_km": depth_km,
                "place": place,
                "latitude": lat,
                "longitude": lon,
                "severity_score": sev_score,
                "severity_level": sev_lvl,
                "urgency_score": urg_score,
                "urgency_level": urg_lvl,
                "confidence": 0.99 if status == "reviewed" else 0.92,
                "humanitarian_category": "caution_and_advice"
                if tsunami
                else "infrastructure_and_utilities_damage",
                "alert_level": alert,
                "attribution": self.attribution,
            },
            raw_payload_reference={"id": event_id, "properties": props, "geometry": geom},
        )

    def health_check(self) -> Tuple[bool, str]:
        try:
            resp = request_with_retry(
                requests.get,
                self.feed_url,
                max_retries=1,
                timeout=min(self.timeout, 8.0),
            )
            data = resp.json()
            count = len(data.get("features", []) or [])
            self.last_status = "OK"
            self.last_error = None
            return True, f"USGS Earthquake GeoJSON API healthy ({count} events in feed)"
        except Exception as e:
            self.last_status = "ERROR"
            self.last_error = str(e)
            return False, f"USGS API connection failed: {e}"
