import pytest
import sqlite3
import pandas as pd
from datetime import datetime
import json
from src.live.schema import NormalizedPost
from src.live.live_processor import LiveProcessor
from src.live.incident_assignment import IncidentAssigner
from src.live.database import LiveDatabase
from app.services.live_incident_provider import load_live_incidents
import yaml

@pytest.fixture
def test_config():
    return {
        'processing': {'similarity_threshold': 0.65},
        'filters': {'minimum_confidence': 0.50}
    }

@pytest.fixture
def live_db(tmp_path):
    db_path = str(tmp_path / "test_incidents.db")
    db = LiveDatabase(db_path)
    return db

@pytest.fixture
def mock_processor(test_config):
    # LiveProcessor loading models might be slow or fail in test environment on Windows,
    # so we might need to mock or just let it load if we can.
    # The user says "Do not retrain any model" but "run pytest -v".
    # We will instantiate it directly.
    return LiveProcessor(test_config)

def test_live_post_resolvable_city(mock_processor):
    post = NormalizedPost(post_id="1", source="demo", author_id_or_handle="a", text="Major floods in Mumbai today.", created_at=datetime.utcnow().isoformat())
    res = mock_processor.process_post(post)
    assert res is not None
    assert res["primary_location"] == "mumbai"
    assert res["latitude"] is not None
    assert res["longitude"] is not None

def test_live_post_country(mock_processor):
    post = NormalizedPost(post_id="2", source="demo", author_id_or_handle="a", text="Earthquake hits Japan heavily.", created_at=datetime.utcnow().isoformat())
    res = mock_processor.process_post(post)
    assert res is not None
    assert res["country"] == "Japan"
    # The geocoder behavior for countries might just be resolved_country with None lat/lon or it might map it.
    assert res["geocoding_status"] == "resolved_country"
    
def test_live_post_multi_word_city(mock_processor):
    post = NormalizedPost(post_id="3", source="demo", author_id_or_handle="a", text="Forest fire spreading in Los Angeles.", created_at=datetime.utcnow().isoformat())
    res = mock_processor.process_post(post)
    assert res is not None
    assert res["primary_location"] == "los angeles"
    assert res["latitude"] is not None
    
def test_live_post_no_location(mock_processor):
    post = NormalizedPost(post_id="4", source="demo", author_id_or_handle="a", text="This is terrible, everything is destroyed by the flood.", created_at=datetime.utcnow().isoformat())
    res = mock_processor.process_post(post)
    if res:
        assert res["primary_location"] is None
        assert res["latitude"] is None
        assert res["longitude"] is None

def test_database_persistence(live_db, mock_processor):
    assigner = IncidentAssigner(live_db, {'processing': {'similarity_threshold': 0.65}})
    post = NormalizedPost(post_id="5", source="demo", author_id_or_handle="a", text="Heavy flooding in London.", created_at=datetime.utcnow().isoformat())
    res = mock_processor.process_post(post)
    
    assert res is not None
    inc_id, action = assigner.assign(res, datetime.utcnow())
    
    # Check SQLite
    conn = sqlite3.connect(live_db.db_path)
    df = pd.read_sql(f"SELECT * FROM incidents WHERE incident_id = '{inc_id}'", conn)
    assert not df.empty
    assert df.iloc[0]['latitude'] == res['latitude']
    assert df.iloc[0]['longitude'] == res['longitude']
    
def test_dashboard_provider(live_db, mock_processor):
    assigner = IncidentAssigner(live_db, {'processing': {'similarity_threshold': 0.65}})
    post = NormalizedPost(post_id="6", source="demo", author_id_or_handle="a", text="Heavy flooding in Kathmandu.", created_at=datetime.utcnow().isoformat())
    res = mock_processor.process_post(post)
    if res:
        inc_id, _ = assigner.assign(res, datetime.utcnow())
        
    df = load_live_incidents(live_db.db_path)
    assert not df.empty
    assert 'latitude' in df.columns
    assert 'longitude' in df.columns
    assert pd.notna(df.iloc[0]['latitude'])

def test_no_fabricated_coordinates(live_db, mock_processor):
    assigner = IncidentAssigner(live_db, {'processing': {'similarity_threshold': 0.65}})
    post = NormalizedPost(post_id="7", source="demo", author_id_or_handle="a", text="Tsunami destroyed houses.", created_at=datetime.utcnow().isoformat())
    res = mock_processor.process_post(post)
    if res:
        inc_id, _ = assigner.assign(res, datetime.utcnow())
        df = load_live_incidents(live_db.db_path)
        assert pd.isna(df.iloc[0]['latitude'])
