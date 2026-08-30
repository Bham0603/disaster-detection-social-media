import pytest
import tempfile
from datetime import datetime, timezone
from src.live.database import LiveDatabase
from src.live.schema import NormalizedPost

@pytest.fixture
def db():
    with tempfile.NamedTemporaryFile(delete=False) as f:
        database = LiveDatabase(f.name)
        yield database

def test_insert_duplicate_post(db):
    now = datetime.now(timezone.utc)
    post = {
        'post_id': '123', 'source': 'x', 'author_id_or_handle': 'a',
        'text': 't', 'created_at': now, 'language': 'en',
        'post_url': None, 'media_urls': [], 'is_repost': False, 'raw_payload_reference': {}
    }
    
    assert db.insert_post(post) == True
    assert db.insert_post(post) == False # duplicate

def test_insert_and_get_incident(db):
    inc = {
        'incident_id': 'inc_1', 'representative_text': 'test', 'primary_location': 'loc',
        'severity_level': 'LOW', 'urgency_level': 'NORMAL', 'confidence': 0.9,
        'post_count': 1, 'humanitarian_category': None, 'disaster_event': 'unknown',
        'first_seen_at': datetime.now(timezone.utc).isoformat(),
        'last_activity_at': datetime.now(timezone.utc).isoformat(),
        'status': 'ACTIVE', 'embedding': b'123'
    }
    db.insert_incident(inc)
    active = db.get_active_incidents()
    assert len(active) == 1
    assert active[0]['incident_id'] == 'inc_1'
