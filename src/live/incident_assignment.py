from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Tuple

import numpy as np

from src.location.geocoder import haversine_km, validate_coordinates


LEVEL_ORDER = {
    "low": 1,
    "moderate": 2,
    "high": 3,
    "normal": 1,
    "important": 2,
    "emergency": 3,
}


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_ts(value: Any) -> datetime:
    if isinstance(value, datetime):
        return _ensure_utc(value)
    dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return _ensure_utc(dt)


class IncidentAssigner:
    """Assigns processed posts/official bulletins to active disaster incidents."""

    def __init__(self, db, config: Dict[str, Any]):
        self.db = db
        self.similarity_threshold = float(
            config.get("processing", {}).get("similarity_threshold", 0.65)
        )
        self.max_merge_distance_km = float(
            config.get("processing", {}).get("max_merge_distance_km", 250.0)
        )

    @staticmethod
    def _cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 == 0.0 or n2 == 0.0 or v1.shape != v2.shape:
            return 0.0
        return float(np.dot(v1, v2) / (n1 * n2))

    def _merge_into_incident(
        self, inc: Dict[str, Any], post: Dict[str, Any], raw_post_created_at: datetime
    ) -> str:
        inc_id = inc["incident_id"]
        inc["post_count"] = int(inc.get("post_count") or 1) + 1

        # Case-insensitive severity & urgency escalation
        post_sev = str(post.get("severity_level") or "low").lower()
        inc_sev = str(inc.get("severity_level") or "low").lower()
        if LEVEL_ORDER.get(post_sev, 0) > LEVEL_ORDER.get(inc_sev, 0):
            inc["severity_level"] = post["severity_level"]
            inc["severity_score"] = post.get("severity_score")
        elif post.get("severity_score") is not None and (
            inc.get("severity_score") is None
            or float(post["severity_score"]) > float(inc["severity_score"])
        ):
            inc["severity_score"] = post.get("severity_score")

        post_urg = str(post.get("urgency_level") or "normal").lower()
        inc_urg = str(inc.get("urgency_level") or "normal").lower()
        if LEVEL_ORDER.get(post_urg, 0) > LEVEL_ORDER.get(inc_urg, 0):
            inc["urgency_level"] = post["urgency_level"]
            inc["urgency_score"] = post.get("urgency_score")
        elif post.get("urgency_score") is not None and (
            inc.get("urgency_score") is None
            or float(post["urgency_score"]) > float(inc["urgency_score"])
        ):
            inc["urgency_score"] = post.get("urgency_score")

        if post.get("humanitarian") and post["humanitarian"] != "not_humanitarian":
            inc["humanitarian_category"] = post["humanitarian"]

        if post.get("disaster_type") and post["disaster_type"] != "other":
            if not inc.get("disaster_type") or inc.get("disaster_type") in {"unknown", "other"}:
                inc["disaster_type"] = post["disaster_type"]
                inc["disaster_event"] = post["disaster_type"]

        # Preserve official verification if already verified; otherwise upgrade to corroborated_social at >=3 posts
        cur_ver = inc.get("verification_status") or "unverified_social"
        post_ver = post.get("verification_status") or "unverified_social"
        if post_ver == "official_verified":
            inc["verification_status"] = "official_verified"
            inc["source"] = post.get("source") or inc.get("source")
            inc["source_url"] = post.get("source_url") or inc.get("source_url")
            if post.get("title"):
                inc["title"] = post["title"]
            if post.get("raw_text") or post.get("processed_text"):
                inc["representative_text"] = post.get("raw_text") or post.get("processed_text")
                inc["description"] = inc["representative_text"]
        elif cur_ver == "unverified_social" and inc["post_count"] >= 3:
            inc["verification_status"] = "corroborated_social"

        # Location aggregation
        if post.get("primary_location"):
            locs_ranked = inc.get("locations_ranked") or {}
            if isinstance(locs_ranked, str):
                try:
                    parsed = json.loads(locs_ranked)
                    locs_ranked = parsed if isinstance(parsed, dict) else {}
                except Exception:
                    locs_ranked = {}

            loc_name = post["primary_location"]
            locs_ranked[loc_name] = locs_ranked.get(loc_name, 0) + 1
            inc["locations_ranked"] = locs_ranked

            top_loc = max(locs_ranked.items(), key=lambda x: x[1])
            if top_loc[1] / inc["post_count"] >= 0.2:
                inc["primary_location"] = top_loc[0]
                if top_loc[0] == post["primary_location"]:
                    p_lat, p_lon = validate_coordinates(
                        post.get("latitude"), post.get("longitude")
                    )
                    if p_lat is not None and p_lon is not None:
                        inc["latitude"] = p_lat
                        inc["longitude"] = p_lon
                    inc["city"] = post.get("city") or inc.get("city")
                    inc["country"] = post.get("country") or inc.get("country")
                    inc["region"] = post.get("region") or inc.get("region")
                    inc["location_confidence"] = post.get("location_confidence")
        elif inc.get("latitude") is None and post.get("latitude") is not None:
            p_lat, p_lon = validate_coordinates(post.get("latitude"), post.get("longitude"))
            if p_lat is not None and p_lon is not None:
                inc["latitude"] = p_lat
                inc["longitude"] = p_lon
                inc["country"] = post.get("country") or inc.get("country")
                inc["region"] = post.get("region") or inc.get("region")
                inc["city"] = post.get("city") or inc.get("city")

        # Merge evidence keywords
        existing_kw = inc.get("evidence_keywords") or []
        if isinstance(existing_kw, str):
            try:
                existing_kw = json.loads(existing_kw)
            except Exception:
                existing_kw = []
        merged_kw = list(dict.fromkeys(list(existing_kw) + list(post.get("evidence_keywords") or [])))[:12]
        inc["evidence_keywords"] = merged_kw

        # Update last activity timestamp safely
        post_dt = _ensure_utc(raw_post_created_at)
        raw_last = inc.get("last_activity_at") or inc.get("updated_at")
        if raw_last:
            inc_last = _parse_ts(raw_last)
            if post_dt > inc_last:
                inc["last_activity_at"] = post_dt.isoformat()
        else:
            inc["last_activity_at"] = post_dt.isoformat()

        self.db.update_incident(inc)
        self.db.add_post_to_incident(inc_id, post["post_id"])
        return inc_id

    def assign(
        self, post: Dict[str, Any], raw_post_created_at: datetime
    ) -> Tuple[str, str]:
        post_dt = _ensure_utc(raw_post_created_at)
        source = post.get("source")
        ext_event_id = post.get("external_event_id")

        # 1. Exact official external event match (prevents duplicate USGS/GDACS incidents)
        if source and ext_event_id and hasattr(self.db, "get_incident_by_external_id"):
            existing_ext = self.db.get_incident_by_external_id(source, str(ext_event_id))
            if existing_ext:
                inc_id = self._merge_into_incident(existing_ext, post, post_dt)
                return inc_id, "UPDATED"

        # 2. Semantic + geospatial matching against active incidents
        post_emb = np.frombuffer(post["embedding"], dtype=np.float32)
        active_incidents = self.db.get_active_incidents()

        best_match_inc = None
        best_sim = -1.0
        post_lat, post_lon = validate_coordinates(post.get("latitude"), post.get("longitude"))
        post_dtype = post.get("disaster_type")

        for inc in active_incidents:
            if not inc.get("embedding"):
                continue
            inc_emb = np.frombuffer(inc["embedding"], dtype=np.float32)
            sim = self._cosine_similarity(post_emb, inc_emb)

            # Never merge distinct disaster types when both are known
            inc_dtype = inc.get("disaster_type") or inc.get("disaster_event")
            if (
                post_dtype
                and inc_dtype
                and post_dtype not in {"other", "unknown"}
                and inc_dtype not in {"other", "unknown"}
                and post_dtype != inc_dtype
            ):
                continue

            # Geographic distance guard: separate disasters in faraway locations
            inc_lat, inc_lon = validate_coordinates(inc.get("latitude"), inc.get("longitude"))
            if post_lat is not None and post_lon is not None and inc_lat is not None and inc_lon is not None:
                if haversine_km(post_lat, post_lon, inc_lat, inc_lon) > self.max_merge_distance_km:
                    continue

            if post.get("primary_location") and inc.get("primary_location"):
                if str(post["primary_location"]).lower() != str(inc["primary_location"]).lower():
                    sim -= 0.2

            if sim > best_sim:
                best_sim = sim
                best_match_inc = inc

        if best_match_inc is not None and best_sim >= self.similarity_threshold:
            inc_id = self._merge_into_incident(best_match_inc, post, post_dt)
            return inc_id, "UPDATED"

        # 3. Create new incident
        new_id = f"inc_{uuid.uuid4().hex[:8]}"
        locs_ranked: Dict[str, int] = {}
        if post.get("primary_location"):
            locs_ranked[post["primary_location"]] = 1

        lat, lon = validate_coordinates(post.get("latitude"), post.get("longitude"))
        rep_text = post.get("raw_text") or post["processed_text"]
        disaster_type = post.get("disaster_type") or "other"

        new_inc = {
            "incident_id": new_id,
            "title": post.get("title"),
            "description": rep_text,
            "representative_text": rep_text,
            "primary_location": post.get("primary_location"),
            "city": post.get("city"),
            "latitude": lat,
            "longitude": lon,
            "country": post.get("country"),
            "region": post.get("region"),
            "location_confidence": post.get("location_confidence"),
            "locations_ranked": locs_ranked,
            "severity_score": post.get("severity_score"),
            "severity_level": str(post["severity_level"]),
            "urgency_score": post.get("urgency_score"),
            "urgency_level": str(post["urgency_level"]),
            "confidence": post["info_conf"],
            "confidence_score": post["info_conf"],
            "post_count": 1,
            "humanitarian_category": (
                post["humanitarian"] if post["humanitarian"] != "not_humanitarian" else None
            ),
            "disaster_event": disaster_type,
            "disaster_type": disaster_type,
            "source": post.get("source") or "unknown",
            "source_url": post.get("source_url"),
            "external_event_id": str(ext_event_id) if ext_event_id else None,
            "verification_status": post.get("verification_status") or "unverified_social",
            "evidence_keywords": post.get("evidence_keywords") or [],
            "first_seen_at": post_dt.isoformat(),
            "created_at": post_dt.isoformat(),
            "last_activity_at": post_dt.isoformat(),
            "updated_at": post_dt.isoformat(),
            "status": "ACTIVE",
            "embedding": post["embedding"],
        }
        self.db.insert_incident(new_inc)
        self.db.add_post_to_incident(new_id, post["post_id"])
        return new_id, "CREATED"
