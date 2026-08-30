import pytest
from datetime import datetime, timezone
from src.live.schema import NormalizedPost

def test_normalized_post_schema():
    now = datetime.now(timezone.utc)
    post = NormalizedPost(
        post_id="test_1",
        source="x",
        author_id_or_handle="user1",
        text="Flood in Mumbai",
        created_at=now
    )
    assert post.post_id == "test_1"
    assert post.language == "en"
    assert post.media_urls == []
    assert not post.is_repost

def test_missing_required_fields():
    with pytest.raises(ValueError):
        NormalizedPost(post_id="test_1", source="x", text="text") # missing author and created_at
