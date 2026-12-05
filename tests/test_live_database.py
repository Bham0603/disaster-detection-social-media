import json
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from scripts.init_db import init_live_database
from src.live.database import LiveDatabase


@pytest.fixture
def db(tmp_path):
    database = LiveDatabase(str(tmp_path / "live_test.db"))
    yield database
    database.close()


def test_insert_duplicate_post(db):
    now = datetime.now(timezone.utc)
    post = {
        "post_id": "123",
        "source": "bluesky",
        "author_id_or_handle": "a",
        "text": "Flooding in downtown Osaka",
        "created_at": now,
        "language": "en",
        "post_url": None,
        "media_urls": [],
        "is_repost": False,
        "raw_payload_reference": {},
    }

    assert db.insert_post(post) is True
    assert db.insert_post(post) is False  # duplicate post_id

    # Same provider + external_post_id with different post_id is blocked by UNIQUE constraint
    dup_ext = dict(post, post_id="123_other", external_post_id="123")
    assert db.insert_post(dup_ext) is False


def test_insert_and_get_incident(db):
    now = datetime.now(timezone.utc).isoformat()
    inc = {
        "incident_id": "inc_1",
        "representative_text": "test",
        "primary_location": "loc",
        "severity_level": "LOW",
        "urgency_level": "NORMAL",
        "confidence": 0.9,
        "post_count": 1,
        "humanitarian_category": None,
        "disaster_event": "flood",
        "first_seen_at": now,
        "last_activity_at": now,
        "status": "ACTIVE",
        "embedding": b"123",
        "source": "bluesky",
        "verification_status": "unverified_social",
    }
    db.insert_incident(inc)
    active = db.get_active_incidents()
    assert len(active) == 1
    assert active[0]["incident_id"] == "inc_1"
    assert active[0]["disaster_type"] == "flood"
    assert active[0]["verification_status"] == "unverified_social"


def test_source_posts_and_ingestion_logs_and_integrity(db):
    now = datetime.now(timezone.utc)
    db.insert_post(
        {
            "post_id": "p_1",
            "source": "usgs",
            "external_post_id": "us6000abcd",
            "author_id_or_handle": "usgs_earthquake_feed",
            "text": "M5.8 earthquake near Tokyo, Japan",
            "created_at": now,
            "post_url": "https://earthquake.usgs.gov/earthquakes/eventpage/us6000abcd",
        }
    )
    db.insert_incident(
        {
            "incident_id": "inc_usgs_1",
            "title": "M5.8 Earthquake near Tokyo",
            "representative_text": "M5.8 earthquake near Tokyo, Japan",
            "disaster_type": "earthquake",
            "severity_level": "moderate",
            "severity_score": 58.0,
            "urgency_level": "important",
            "urgency_score": 55.0,
            "confidence": 0.99,
            "post_count": 1,
            "source": "usgs",
            "source_url": "https://earthquake.usgs.gov/earthquakes/eventpage/us6000abcd",
            "external_event_id": "us6000abcd",
            "verification_status": "official_verified",
            "first_seen_at": now.isoformat(),
            "last_activity_at": now.isoformat(),
            "status": "ACTIVE",
        }
    )
    db.add_post_to_incident("inc_usgs_1", "p_1")

    posts = db.get_incident_posts("inc_usgs_1")
    assert len(posts) == 1
    assert posts[0]["provider"] == "usgs"
    assert posts[0]["external_post_id"] == "us6000abcd"

    ing_id = db.start_ingestion_log("usgs")
    db.complete_ingestion_log(
        ing_id,
        status="SUCCESS",
        posts_fetched=1,
        posts_processed=1,
        incidents_created=1,
    )
    logs = db.get_recent_ingestion_logs(limit=5)
    assert len(logs) == 1
    assert logs[0]["provider"] == "usgs"
    assert logs[0]["status"] == "SUCCESS"

    db.update_service_status("ingestion_worker", status="STOPPED", provider="usgs")
    svc = db.get_service_status("ingestion_worker")
    assert svc is not None
    assert svc["status"] == "STOPPED"

    integrity = db.check_integrity()
    assert integrity["ok"] is True
    assert integrity["foreign_key_violations"] == 0
    assert integrity["table_counts"]["incidents"] == 1
    assert integrity["table_counts"]["source_posts"] == 1
    assert integrity["table_counts"]["ingestion_logs"] == 1


def test_non_destructive_migration_from_legacy_db(tmp_path):
    legacy_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(legacy_path)
    conn.execute(
        """
        CREATE TABLE posts (
            id TEXT PRIMARY KEY,
            source TEXT,
            author TEXT,
            text TEXT,
            created_at TIMESTAMP,
            language TEXT,
            post_url TEXT,
            media_urls TEXT,
            is_repost BOOLEAN,
            raw_payload TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE incidents (
            incident_id TEXT PRIMARY KEY,
            representative_text TEXT,
            primary_location TEXT,
            severity_level TEXT,
            urgency_level TEXT,
            confidence REAL,
            post_count INTEGER,
            humanitarian_category TEXT,
            disaster_event TEXT,
            first_seen_at TIMESTAMP,
            last_activity_at TIMESTAMP,
            status TEXT,
            embedding BLOB
        )
        """
    )
    conn.execute(
        """
        INSERT INTO posts (id, source, author, text, created_at)
        VALUES ('legacy_p1', 'bluesky', 'alice', 'Flood in Manila', '2026-01-01T00:00:00+00:00')
        """
    )
    conn.execute(
        """
        INSERT INTO incidents (
            incident_id, representative_text, primary_location, severity_level,
            urgency_level, confidence, post_count, disaster_event, first_seen_at,
            last_activity_at, status
        ) VALUES (
            'legacy_inc1', 'Flood in Manila', 'Manila', 'high', 'emergency',
            0.91, 3, 'flood', '2026-01-01T00:00:00+00:00', '2026-01-01T01:00:00+00:00', 'ACTIVE'
        )
        """
    )
    conn.commit()
    conn.close()

    migrated = LiveDatabase(str(legacy_path))
    try:
        integrity = migrated.check_integrity()
        assert integrity["ok"] is True
        assert integrity["table_counts"]["incidents"] == 1
        assert integrity["table_counts"]["source_posts"] == 1

        active = migrated.get_active_incidents()
        assert active[0]["incident_id"] == "legacy_inc1"
        assert active[0]["disaster_type"] == "flood"
        assert active[0]["created_at"] == "2026-01-01T00:00:00+00:00"
        assert active[0]["confidence_score"] == pytest.approx(0.91)
    finally:
        migrated.close()


def test_init_db_creates_missing_directories_and_file(tmp_path):
    target = tmp_path / "nested" / "live" / "incidents.db"
    report = init_live_database(target)
    assert target.is_file()
    assert report["ok"] is True
    assert report["table_counts"]["incidents"] == 0
