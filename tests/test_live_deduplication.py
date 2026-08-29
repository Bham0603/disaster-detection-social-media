import pytest
import tempfile
from src.live.database import LiveDatabase
from src.live.deduplication import Deduplicator

@pytest.fixture
def dedup():
    with tempfile.NamedTemporaryFile(delete=False) as f:
        db = LiveDatabase(f.name)
        yield Deduplicator(db)

def test_deduplication_exact_match(dedup):
    text = "Huge flood in Mumbai today."
    assert not dedup.is_duplicate("post_1", text)
    # Same exact text, new ID -> still duplicate
    assert dedup.is_duplicate("post_2", text)

def test_deduplication_ignore_urls(dedup):
    text1 = "Fire in forest! https://t.co/xyz"
    text2 = "Fire in forest! https://t.co/abc"
    assert not dedup.is_duplicate("post_3", text1)
    assert dedup.is_duplicate("post_4", text2)

def test_deduplication_ignore_casing_and_punctuation(dedup):
    assert not dedup.is_duplicate("post_5", "Earthquake in Tokyo.")
    assert dedup.is_duplicate("post_6", "EARTHQUAKE IN TOKYO!!!")
