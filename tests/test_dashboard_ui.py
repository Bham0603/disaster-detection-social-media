from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.map_data import prepare_map_records
from app.services.live_incident_provider import inspect_live_source, load_live_incidents
from src.live.database import LiveDatabase


def test_prepare_map_records_rejects_invalid_and_keeps_global_coordinates():
    df = pd.DataFrame(
        [
            {"incident_id": "1", "latitude": 35.6895, "longitude": 139.6917},  # Tokyo
            {"incident_id": "2", "latitude": -33.8688, "longitude": 151.2093},  # Sydney
            {"incident_id": "3", "latitude": 95.0, "longitude": 10.0},  # Invalid lat
            {"incident_id": "4", "latitude": 10.0, "longitude": 190.0},  # Invalid lon
            {"incident_id": "5", "latitude": 0.0, "longitude": 0.0},  # Null island placeholder
            {"incident_id": "6", "latitude": None, "longitude": None},
        ]
    )
    mappable, mapped, unmapped, cov = prepare_map_records(df)
    assert mapped == 2
    assert unmapped == 4
    assert list(mappable["incident_id"]) == ["1", "2"]
    assert cov == pytest.approx((2 / 6) * 100.0)


def test_inspect_live_source_distinguishes_missing_and_empty_db(tmp_path):
    missing = inspect_live_source(db_path=tmp_path / "missing.db")
    assert missing["state_code"] == "DB_MISSING"
    assert missing["headline"] == "Live database has not been initialized."
    assert missing["db_connected"] is False

    empty_db_path = tmp_path / "empty.db"
    db = LiveDatabase(str(empty_db_path))
    db.close()

    empty_status = inspect_live_source(db_path=empty_db_path)
    assert empty_status["state_code"] == "DB_EMPTY"
    assert empty_status["headline"] == "Database connected. No incidents collected yet."
    assert empty_status["db_connected"] is True


def test_inspect_live_source_with_populated_db(tmp_path):
    db_path = tmp_path / "live.db"
    db = LiveDatabase(str(db_path))
    now = datetime.now(timezone.utc).isoformat()
    db.insert_incident(
        {
            "incident_id": "inc_global_1",
            "title": "M6.1 Earthquake near Tokyo",
            "representative_text": "Strong shaking felt in Tokyo.",
            "primary_location": "Tokyo",
            "city": "Tokyo",
            "country": "Japan",
            "latitude": 35.6895,
            "longitude": 139.6917,
            "severity_score": 74.0,
            "severity_level": "high",
            "urgency_score": 78.0,
            "urgency_level": "emergency",
            "confidence": 0.98,
            "post_count": 1,
            "disaster_type": "earthquake",
            "source": "usgs",
            "verification_status": "official_verified",
            "first_seen_at": now,
            "last_activity_at": now,
            "status": "ACTIVE",
        }
    )
    db.close()

    status = inspect_live_source(db_path=db_path)
    assert status["state_code"] == "LIVE_DATA_WORKER_STOPPED"
    df = load_live_incidents(str(db_path))
    assert len(df) == 1
    assert df.iloc[0]["country"] == "Japan"
    assert df.iloc[0]["disaster_type"] == "earthquake"


def test_dashboard_renders_missing_db_empty_db_populated_and_offline(tmp_path, monkeypatch):
    app_file = Path(__file__).resolve().parents[1] / "app" / "main.py"

    # 1. Live mode with missing DB
    missing_db = str(tmp_path / "nonexistent.db")
    monkeypatch.setenv("LIVE_DB_PATH", missing_db)
    at = AppTest.from_file(str(app_file), default_timeout=20)
    at.run()
    assert not at.exception
    warnings = [w.value for w in at.warning]
    assert any("Live database has not been initialized." in w for w in warnings)

    # 2. Live mode with empty DB
    empty_db = tmp_path / "empty.db"
    db = LiveDatabase(str(empty_db))
    db.close()
    monkeypatch.setenv("LIVE_DB_PATH", str(empty_db))
    at = AppTest.from_file(str(app_file), default_timeout=20)
    at.run()
    assert not at.exception
    infos = [i.value for i in at.info]
    assert any("Database connected. No incidents collected yet." in i for i in infos)

    # 3. Live mode with populated global DB
    pop_db = tmp_path / "populated.db"
    pdb_conn = LiveDatabase(str(pop_db))
    now = datetime.now(timezone.utc).isoformat()
    pdb_conn.insert_incident(
        {
            "incident_id": "inc_app_1",
            "title": "M6.4 Earthquake near Osaka",
            "representative_text": "Strong earthquake reported near Osaka, Japan.",
            "primary_location": "Osaka",
            "city": "Osaka",
            "country": "Japan",
            "latitude": 34.6937,
            "longitude": 135.5023,
            "severity_score": 76.0,
            "severity_level": "high",
            "urgency_score": 78.0,
            "urgency_level": "emergency",
            "confidence": 0.99,
            "post_count": 1,
            "disaster_type": "earthquake",
            "source": "usgs",
            "verification_status": "official_verified",
            "first_seen_at": now,
            "last_activity_at": now,
            "status": "ACTIVE",
        }
    )
    pdb_conn.close()
    monkeypatch.setenv("LIVE_DB_PATH", str(pop_db))
    at = AppTest.from_file(str(app_file), default_timeout=20)
    at.run()
    assert not at.exception

    # 4. Offline Historical mode
    at.sidebar.radio[0].set_value("Offline (Historical)").run()
    assert not at.exception
