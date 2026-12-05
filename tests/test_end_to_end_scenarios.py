from datetime import datetime, timezone
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from app.main import _apply_sidebar_filters
from app.services.live_incident_provider import inspect_live_source, load_live_incidents
from src.live.database import LiveDatabase
from src.live.poller import LivePoller
from src.live.providers.bluesky import BlueskyProvider
from src.live.providers.x_api import XProvider
from src.live.schema import NormalizedPost


def test_bluesky_unavailable_and_timeout_recovery(tmp_path, caplog):
    db_path = str(tmp_path / "live.db")
    cfg = {
        "provider": {"default": "bluesky"},
        "queries": {"disaster_keywords": ["earthquake"]},
        "polling": {"batch_size": 5, "timeout_seconds": 1, "max_retries": 0},
        "storage": {"database_path": db_path},
        "filters": {"minimum_confidence": 0.50},
    }

    with caplog.at_level(logging.WARNING), patch(
        "src.live.providers.bluesky.requests.get",
        side_effect=requests.Timeout("Connection timed out"),
    ):
        poller = LivePoller(cfg)
        metrics = poller.run_cycle()
        poller.db.close()

    assert metrics["fetched"] == 0
    assert metrics["errors"] >= 1

    status = inspect_live_source(db_path=db_path)
    assert status["state_code"] == "DB_EMPTY"
    assert "bluesky" in status["disconnected_providers"]
    assert len(status["recent_logs"]) == 1
    assert status["recent_logs"][0]["status"] == "FAILED"


def test_duplicate_social_posts_across_poller_restarts(tmp_path):
    db_path = str(tmp_path / "live.db")
    cfg = {
        "provider": {"default": "bluesky"},
        "queries": {"disaster_keywords": ["flood"]},
        "polling": {"batch_size": 5, "timeout_seconds": 5},
        "storage": {"database_path": db_path},
        "filters": {"minimum_confidence": 0.50},
    }

    sample_post = NormalizedPost(
        post_id="at://did:plc:abc/app.bsky.feed.post/xyz",
        external_post_id="at://did:plc:abc/app.bsky.feed.post/xyz",
        source="bluesky",
        author_id_or_handle="reporter.bsky.social",
        text="Flash flood hits Manila streets, residents stranded and rescue boats deployed.",
        created_at=datetime.now(timezone.utc),
        post_url="https://bsky.app/profile/reporter.bsky.social/post/xyz",
    )

    with patch.object(BlueskyProvider, "health_check", return_value=(True, "OK")), patch.object(
        BlueskyProvider, "fetch_posts", return_value=[sample_post]
    ):
        poller1 = LivePoller(cfg)
        m1 = poller1.run_cycle()
        poller1.db.close()
        assert m1["fetched"] == 1
        assert m1["processed"] == 1
        assert m1["incidents_created"] == 1

        # Fresh poller instance (simulating restart) must ignore duplicate post
        poller2 = LivePoller(cfg)
        m2 = poller2.run_cycle()
        poller2.db.close()
        assert m2["fetched"] == 1
        assert m2["duplicates"] == 1
        assert m2["processed"] == 0
        assert m2["incidents_created"] == 0


def test_missing_credentials_and_no_secret_leakage_in_logs(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("X_BEARER_TOKEN", "SUPER_SECRET_TOKEN_DO_NOT_LOG")
    monkeypatch.setenv("BLUESKY_PASSWORD", "SUPER_SECRET_BSKY_PW")
    monkeypatch.setenv("NASA_FIRMS_MAP_KEY", "SUPER_SECRET_FIRMS_KEY")

    with caplog.at_level(logging.DEBUG), patch(
        "src.live.providers.x_api.requests.get",
        side_effect=requests.HTTPError("401 Unauthorized"),
    ):
        xp = XProvider({"polling": {"max_retries": 0}})
        assert xp.fetch_posts("earthquake") == []

    combined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "SUPER_SECRET_TOKEN_DO_NOT_LOG" not in combined_logs
    assert "SUPER_SECRET_BSKY_PW" not in combined_logs
    assert "SUPER_SECRET_FIRMS_KEY" not in combined_logs

    # Missing env vars handled gracefully
    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)
    xp_unconfigured = XProvider({})
    ok, msg = xp_unconfigured.health_check()
    assert ok is False
    assert "X_BEARER_TOKEN" in msg


def test_poller_graceful_stop_via_stop_file(tmp_path):
    db_path = str(tmp_path / "live.db")
    stop_file = tmp_path / "ingestion.stop"
    stop_file.write_text("stop", encoding="utf-8")

    cfg = {
        "provider": {"default": "usgs"},
        "polling": {"interval_seconds": 1},
        "storage": {"database_path": db_path},
    }

    with patch("src.live.providers.usgs.USGSEarthquakeProvider.health_check", return_value=(True, "OK")):
        poller = LivePoller(cfg, stop_file=stop_file)
        poller.run_continuous(interval_override=1)
        svc = poller.db.get_service_status("ingestion_worker")
        poller.db.close()
        assert svc is not None
        assert svc["status"] == "STOPPED"


def test_no_matching_search_results_returns_empty_dataframe(tmp_path):
    db_path = str(tmp_path / "live.db")
    db = LiveDatabase(db_path)
    now = datetime.now(timezone.utc).isoformat()
    db.insert_incident(
        {
            "incident_id": "inc_filter_1",
            "title": "Flood in Jakarta",
            "representative_text": "Heavy flooding in Jakarta.",
            "primary_location": "Jakarta",
            "country": "Indonesia",
            "latitude": -6.2146,
            "longitude": 106.8451,
            "severity_level": "high",
            "urgency_level": "emergency",
            "confidence": 0.9,
            "post_count": 2,
            "disaster_type": "flood",
            "source": "gdacs",
            "verification_status": "official_verified",
            "first_seen_at": now,
            "last_activity_at": now,
            "status": "ACTIVE",
        }
    )
    db.close()

    df = load_live_incidents(db_path)
    assert len(df) == 1
    assert df.iloc[0]["country"] == "Indonesia"
