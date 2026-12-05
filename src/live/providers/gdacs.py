from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import requests

from src.live.providers.base import LiveProvider, request_with_retry
from src.live.schema import NormalizedPost, parse_created_at

logger = logging.getLogger(__name__)

GDACS_EVENT_TYPE_MAP = {
    "EQ": "earthquake",
    "TC": "cyclone",
    "FL": "flood",
    "VO": "volcanic_eruption",
    "DR": "drought",
    "WF": "wildfire",
    "TS": "tsunami",
}

GDACS_ALERT_SEVERITY = {
    "red": (88.0, "high", 90.0, "emergency"),
    "orange": (68.0, "high", 70.0, "emergency"),
    "green": (40.0, "moderate", 42.0, "important"),
}


class GDACSProvider(LiveProvider):
    """Global Disaster Alert and Coordination System (GDACS) official API adapter.

    Joint UN-OCHA / European Commission JRC service.
    Attribution: "Global Disaster Alert and Coordination System, GDACS"
    """

    provider_name = "gdacs"
    is_official = True
    attribution = "Global Disaster Alert and Coordination System, GDACS"
    requires_credentials = False
    supports_query_search = False

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        gdacs_cfg = self.config.get("providers", {}).get("gdacs", {})
        self.base_url = gdacs_cfg.get(
            "base_url",
            "https://www.gdacs.org/gdacsapi/api/events/geteventlist/SEARCH",
        )
        self.eventlist = gdacs_cfg.get("eventlist", "EQ,TC,FL,VO,DR,WF")
        self.alertlevel = gdacs_cfg.get("alertlevel", "Green;Orange;Red")

    @staticmethod
    def _infer_cyclone_subtype(name: str) -> str:
        lower = (name or "").lower()
        if "hurricane" in lower:
            return "hurricane"
        if "typhoon" in lower:
            return "typhoon"
        return "cyclone"

    def fetch_posts(self, query: str = "", limit: int = 50) -> List[NormalizedPost]:
        self.last_error = None
        try:
            resp = request_with_retry(
                requests.get,
                self.base_url,
                max_retries=self.max_retries,
                timeout=self.timeout,
                params={
                    "eventlist": self.eventlist,
                    "alertlevel": self.alertlevel,
                },
            )
            data = resp.json()
            features = data.get("features", []) or []

            records: List[NormalizedPost] = []
            for feat in features:
                norm = self._normalize_feature(feat)
                if norm is not None:
                    records.append(norm)
                if limit and len(records) >= limit:
                    break

            self.last_status = "OK"
            return records
        except Exception as e:
            self.last_error = f"GDACS fetch error: {e}"
            self.last_status = "ERROR"
            logger.warning(self.last_error)
            return []

    def _normalize_feature(self, feat: Dict[str, Any]) -> NormalizedPost | None:
        props = feat.get("properties") or {}
        geom = feat.get("geometry") or {}
        coords = geom.get("coordinates") or []

        event_type_code = str(props.get("eventtype") or "").upper()
        event_id = props.get("eventid")
        if not event_type_code or event_id is None:
            return None

        lon, lat = (None, None)
        if len(coords) >= 2 and isinstance(coords[0], (int, float)) and isinstance(coords[1], (int, float)):
            lon = float(coords[0])
            lat = float(coords[1])

        ext_id = f"{event_type_code}_{event_id}"
        name = props.get("name") or props.get("eventname") or f"GDACS {event_type_code} {event_id}"
        if event_type_code == "TC":
            disaster_type = self._infer_cyclone_subtype(name)
        else:
            disaster_type = GDACS_EVENT_TYPE_MAP.get(event_type_code, "other")

        alert_lvl = str(props.get("alertlevel") or "Green").lower()
        sev_score, sev_lvl, urg_score, urg_lvl = GDACS_ALERT_SEVERITY.get(
            alert_lvl, (40.0, "moderate", 42.0, "important")
        )

        severity_data = props.get("severitydata") or {}
        sev_text = severity_data.get("severitytext") or ""
        country_raw = props.get("country") or ""
        iso3 = props.get("iso3") or ""
        affected = props.get("affectedcountries") or []
        if not country_raw and isinstance(affected, list) and affected:
            first_aff = affected[0]
            if isinstance(first_aff, dict):
                country_raw = first_aff.get("countryname") or ""
                iso3 = iso3 or first_aff.get("iso3") or ""

        url_obj = props.get("url") or {}
        report_url = url_obj.get("report") if isinstance(url_obj, dict) else None
        if not report_url:
            report_url = (
                f"https://www.gdacs.org/report.aspx?eventid={event_id}&eventtype={event_type_code}"
            )

        date_str = props.get("datemodified") or props.get("todate") or props.get("fromdate")
        try:
            created_at = parse_created_at(date_str)
        except (ValueError, TypeError):
            created_at = datetime.now(timezone.utc)

        description = props.get("htmldescription") or props.get("description") or name
        if sev_text and sev_text not in description:
            description = f"{description} ({sev_text})"

        return NormalizedPost(
            post_id=f"gdacs_{ext_id}",
            external_post_id=ext_id,
            source="gdacs",
            author_id_or_handle="GDACS (UN-OCHA / EC-JRC)",
            text=description,
            created_at=created_at,
            collected_at=datetime.now(timezone.utc),
            language="en",
            post_url=report_url,
            media_urls=[],
            is_repost=False,
            is_official_source=True,
            verification_status="official_verified",
            provider_metadata={
                "external_event_id": ext_id,
                "title": name,
                "disaster_type": disaster_type,
                "country_raw": country_raw,
                "iso3": iso3,
                "latitude": lat,
                "longitude": lon,
                "severity_score": sev_score,
                "severity_level": sev_lvl,
                "urgency_score": urg_score,
                "urgency_level": urg_lvl,
                "confidence": 0.98,
                "humanitarian_category": "caution_and_advice",
                "alert_level": alert_lvl,
                "attribution": self.attribution,
            },
            raw_payload_reference={"properties": props, "geometry": geom},
        )

    def health_check(self) -> Tuple[bool, str]:
        try:
            resp = request_with_retry(
                requests.get,
                self.base_url,
                max_retries=1,
                timeout=min(self.timeout, 10.0),
                params={"eventlist": "EQ,TC,FL", "alertlevel": "Orange;Red"},
            )
            data = resp.json()
            count = len(data.get("features", []) or [])
            self.last_status = "OK"
            self.last_error = None
            return True, f"GDACS API healthy ({count} Orange/Red global alerts)"
        except Exception as e:
            self.last_status = "ERROR"
            self.last_error = str(e)
            return False, f"GDACS API connection failed: {e}"
