from typing import List, Optional, Any
from datetime import datetime
from pydantic import BaseModel, Field

class NormalizedPost(BaseModel):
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

def parse_created_at(value: Any) -> datetime:
    """Robustly parse an ISO string or datetime into a timezone-aware UTC datetime."""
    from datetime import timezone
    
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
        except ValueError as e:
            raise ValueError(f"Invalid timestamp format: {value}") from e
    else:
        raise TypeError(f"Expected datetime or string, got {type(value)}")
        
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt
