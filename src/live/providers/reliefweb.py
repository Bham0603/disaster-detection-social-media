from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import requests

from src.live.providers.base import LiveProvider, request_with_retry
from src.live.schema import NormalizedPost, parse_created_at

logger = logging.getLogger(__name__)


class ReliefWebProvider(LiveProvider):
    """ReliefWeb API v2 adapter (UN OCHA).

    ReliefWeb decommissioned API v1 and enforces an approved `appname` query
    parameter on all v2 endpoints (`RELIEFWEB_APPNAME` environment variable).
    Registration: https://apidoc.reliefweb.int/#appname
    Attribution: "UN OCHA ReliefWeb"
    """

    provider_name = "reliefweb"
    is_official = True
    attribution = "UN OCHA ReliefWeb"
    requires_credentials = True
    supports_query_search = False

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        rw_cfg = self.config.get("providers", {}).get("reliefweb", {})
        self.base_url = rw_cfg.get(
            "base_url", "https://api.reliefweb.int/v2/disasters"
        )
        self.appname = os.environ.get("RELIEFWEB_APPNAME", "").strip()

    def fetch_posts(self, query: str = "", limit: int = 20) -> List[NormalizedPost]:
        self.last_error = None
        if not self.appname:
            self.last_status = "UNCONFIGURED"
            self.last_error = (
                "RELIEFWEB_APPNAME is not configured; ReliefWeb API v2 requires an approved appname."
            )
            return []

        try:
            resp = request_with_retry(
                requests.get,
                self.base_url,
                max_retries=self.max_retries,
                timeout=self.timeout,
                params={
                    "appname": self.appname,
                    "limit": max(1, min(int(limit), 50)),
                    "preset": "latest",
                    "fields[include][]": [
                        "name",
                        "status",
                        "date",
                        "primary_country",
                        "primary_type",
                        "url",
                        "glide",
                    ],
                },
            )
            data = resp.json()
            items = data.get("data", []) or []

            records: List[NormalizedPost] = []
            for item in items:
                norm = self._normalize_item(item)
                if norm is not None:
                    records.append(norm)

            self.last_status = "OK"
            return records
        except Exception as e:
            self.last_error = f"ReliefWeb API v2 error: {e}"
            self.last_status = "ERROR"
            logger.warning(self.last_error)
            return []

    def _normalize_item(self, item: Dict[str, Any]) -> NormalizedPost | None:
        rw_id = str(item.get("id") or "")
        fields = item.get("fields") or {}
        if not rw_id or not fields:
            return None

        name = fields.get("name") or f"ReliefWeb Disaster {rw_id}"
        primary_country = fields.get("primary_country") or {}
        country_name = primary_country.get("name")
        location = primary_country.get("location") or {}
        lat = location.get("lat")
        lon = location.get("lon")

        primary_type = (fields.get("primary_type") or {}).get("name") or "other"
        status_raw = str(fields.get("status") or "current").lower()
        date_obj = fields.get("date") or {}
        date_str = date_obj.get("event") or date_obj.get("created")
        try:
            created_at = parse_created_at(date_str)
        except (ValueError, TypeError):
            created_at = datetime.now(timezone.utc)

        sev_score, sev_lvl = (65.0, "high") if status_raw == "alert" else (48.0, "moderate")
        urg_score, urg_lvl = (70.0, "emergency") if status_raw == "alert" else (45.0, "important")

        return NormalizedPost(
            post_id=f"reliefweb_{rw_id}",
            external_post_id=rw_id,
            source="reliefweb",
            author_id_or_handle="UN OCHA ReliefWeb",
            text=f"ReliefWeb ({status_raw}): {name}",
            created_at=created_at,
            collected_at=datetime.now(timezone.utc),
            language="en",
            post_url=fields.get("url"),
            media_urls=[],
            is_repost=False,
            is_official_source=True,
            verification_status="official_verified",
            provider_metadata={
                "external_event_id": rw_id,
                "title": name,
                "disaster_type": primary_type.lower().replace(" ", "_"),
                "country_raw": country_name,
                "latitude": float(lat) if lat is not None else None,
                "longitude": float(lon) if lon is not None else None,
                "severity_score": sev_score,
                "severity_level": sev_lvl,
                "urgency_score": urg_score,
                "urgency_level": urg_lvl,
                "confidence": 0.96,
                "humanitarian_category": "caution_and_advice",
                "attribution": self.attribution,
            },
            raw_payload_reference=item,
        )

    def health_check(self) -> Tuple[bool, str]:
        if not self.appname:
            self.last_status = "UNCONFIGURED"
            return (
                False,
                "RELIEFWEB_APPNAME not configured (approved appname required for ReliefWeb API v2)",
            )
        try:
            request_with_retry(
                requests.get,
                self.base_url,
                max_retries=1,
                timeout=min(self.timeout, 8.0),
                params={"appname": self.appname, "limit": 1},
            )
            self.last_status = "OK"
            self.last_error = None
            return True, "ReliefWeb API v2 is healthy"
        except Exception as e:
            self.last_status = "ERROR"
            self.last_error = str(e)
            return False, f"ReliefWeb API v2 connection failed: {e}"
