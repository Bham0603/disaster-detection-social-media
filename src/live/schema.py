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
