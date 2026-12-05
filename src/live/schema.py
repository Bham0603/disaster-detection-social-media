from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class NormalizedPost(BaseModel):
    """Unified record schema emitted by all live ingestion providers."""

    post_id: str
    source: str
    author_id_or_handle: str
    text: str
    created_at: datetime
    language: Optional[str] = "en"
    post_url: Optional[str] = None
    media_urls: List[str] = Field(default_factory=list)
    is_repost: bool = False
    raw_payload_reference: Optional[Any] = None

    # Extended provenance and structured provider fields (optional for backward compatibility)
    external_post_id: Optional[str] = None
    collected_at: Optional[datetime] = None
    is_official_source: bool = False
    verification_status: str = "unverified_social"
    provider_metadata: Dict[str, Any] = Field(default_factory=dict)


def parse_created_at(value: Any) -> datetime:
    """Robustly parse an ISO string, epoch timestamp, or datetime into UTC."""
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, (int, float)):
        # Handle millisecond epochs (e.g., USGS timestamps) and second epochs
        ts = value / 1000.0 if value > 1e12 else float(value)
        dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError("Empty timestamp string")
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError as e:
            raise ValueError(f"Invalid timestamp format: {value}") from e
    else:
        raise TypeError(f"Expected datetime, epoch, or string, got {type(value)}")

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)
