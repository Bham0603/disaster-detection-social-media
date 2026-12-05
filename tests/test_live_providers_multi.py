from unittest.mock import MagicMock, patch

import pytest
import requests

from src.live.providers.bluesky import BlueskyProvider
from src.live.providers.gdacs import GDACSProvider
from src.live.providers.nasa_firms import NASAFIRMSProvider
from src.live.providers.reliefweb import ReliefWebProvider
from src.live.providers.usgs import USGSEarthquakeProvider
from src.live.service import (
    get_ingestion_status,
    get_running_worker_pid,
    start_background_worker,
    stop_background_worker,
)


@patch("src.live.providers.usgs.requests.get")
def test_usgs_provider_parses_geojson(mock_get):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "features": [
            {
                "id": "us6000test1",
                "geometry": {"type": "Point", "coordinates": [139.7, 35.6, 25.0]},
                "properties": {
                    "mag": 6.2,
                    "place": "15 km SE of Tokyo, Japan",
                    "time": 1796449775000,
                    "url": "https://earthquake.usgs.gov/earthquakes/eventpage/us6000test1",
                    "alert": "orange",
                    "status": "reviewed",
                    "tsunami": 0,
                    "title": "M 6.2 - 15 km SE of Tokyo, Japan",
                },
            }
        ]
    }
    mock_get.return_value = mock_resp

    provider = USGSEarthquakeProvider({})
    posts = provider.fetch_posts(limit=10)
    assert len(posts) == 1
    p = posts[0]
    assert p.source == "usgs"
    assert p.is_official_source is True
    assert p.verification_status == "official_verified"
    assert p.provider_metadata["latitude"] == pytest.approx(35.6)
    assert p.provider_metadata["longitude"] == pytest.approx(139.7)
    assert p.provider_metadata["disaster_type"] == "earthquake"


@patch("src.live.providers.gdacs.requests.get")
def test_gdacs_provider_parses_events(mock_get):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "features": [
            {
                "geometry": {"type": "Point", "coordinates": [121.0, 14.5]},
                "properties": {
                    "eventtype": "TC",
                    "eventid": 99911,
                    "name": "Typhoon Example in Philippines",
                    "country": "Philippines",
                    "iso3": "PHL",
                    "alertlevel": "Red",
                    "htmldescription": "Red alert Typhoon near Manila",
                    "fromdate": "2026-12-05T04:00:00",
                    "severitydata": {"severitytext": "Max wind 180 km/h"},
                    "url": {"report": "https://www.gdacs.org/report.aspx?eventid=99911&eventtype=TC"},
                },
            }
        ]
    }
    mock_get.return_value = mock_resp

    provider = GDACSProvider({})
    posts = provider.fetch_posts(limit=10)
    assert len(posts) == 1
    p = posts[0]
    assert p.source == "gdacs"
    assert p.verification_status == "official_verified"
    assert p.provider_metadata["disaster_type"] == "typhoon"
    assert p.provider_metadata["severity_level"] == "high"
    assert p.provider_metadata["country_raw"] == "Philippines"


@patch("src.live.providers.nasa_firms.requests.get")
def test_nasa_firms_clusters_high_confidence_fires(mock_get):
    csv_body = (
        "latitude,longitude,brightness,scan,track,acq_date,acq_time,satellite,confidence,version,bright_t31,frp,daynight\n"
        "34.10,-118.25,350.0,1.0,1.0,2026-12-05,0515,Terra,95,6.1,290.0,145.0,N\n"
        "34.12,-118.22,360.0,1.0,1.0,2026-12-05,0520,Terra,92,6.1,291.0,210.0,N\n"
        "10.00,10.00,310.0,1.0,1.0,2026-12-05,0400,Terra,30,6.1,280.0,15.0,D\n"
    )
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.text = csv_body
    mock_get.return_value = mock_resp

    provider = NASAFIRMSProvider({})
    posts = provider.fetch_posts(limit=10)
    assert len(posts) == 1  # Low confidence/FRP row filtered; 2 nearby rows clustered
    assert posts[0].source == "nasa_firms"
    assert posts[0].verification_status == "official_sensor"
    assert posts[0].provider_metadata["disaster_type"] == "wildfire"
    assert posts[0].provider_metadata["detection_count"] == 2


def test_reliefweb_requires_appname(monkeypatch):
    monkeypatch.delenv("RELIEFWEB_APPNAME", raising=False)
    provider = ReliefWebProvider({})
    healthy, msg = provider.health_check()
    assert healthy is False
    assert "RELIEFWEB_APPNAME" in msg
    assert provider.fetch_posts() == []


@patch("src.live.providers.bluesky.requests.get")
def test_bluesky_timeout_and_retry(mock_get):
    mock_get.side_effect = requests.Timeout("timed out")
    provider = BlueskyProvider({"polling": {"timeout_seconds": 1, "max_retries": 1}})
    posts = provider.fetch_posts("earthquake", limit=2)
    assert posts == []
    assert provider.last_error is not None
    assert mock_get.call_count == 2  # initial attempt + 1 retry


@patch("src.live.providers.bluesky.requests.post")
@patch("src.live.providers.bluesky.requests.get")
def test_bluesky_authenticated_pagination(mock_get, mock_post, monkeypatch):
    monkeypatch.setenv("BLUESKY_USERNAME", "tester.bsky.social")
    monkeypatch.setenv("BLUESKY_PASSWORD", "app-pw-secret")

    auth_resp = MagicMock()
    auth_resp.status_code = 200
    auth_resp.json.return_value = {"accessJwt": "jwt-token-123"}
    mock_post.return_value = auth_resp

    page1 = MagicMock()
    page1.status_code = 200
    page1.json.return_value = {
        "cursor": "cur_1",
        "posts": [
            {
                "uri": "at://did:plc:1/app.bsky.feed.post/p1",
                "author": {"handle": "a.bsky.social"},
                "record": {"text": "Flood in Jakarta", "createdAt": "2026-12-05T01:00:00Z", "langs": ["en"]},
            }
        ],
    }
    page2 = MagicMock()
    page2.status_code = 200
    page2.json.return_value = {
        "posts": [
            {
                "uri": "at://did:plc:2/app.bsky.feed.post/p2",
                "author": {"handle": "b.bsky.social"},
                "record": {"text": "Earthquake in Osaka", "createdAt": "2026-12-05T01:05:00Z", "langs": ["en"]},
            }
        ]
    }
    mock_get.side_effect = [page1, page2]

    provider = BlueskyProvider({"providers": {"bluesky": {"max_pages": 2}}})
    posts = provider.fetch_posts("disaster", limit=10)
    assert len(posts) == 2
    assert posts[0].language == "en"
    assert posts[1].external_post_id == "at://did:plc:2/app.bsky.feed.post/p2"


def test_service_status_missing_db(tmp_path):
    status = get_ingestion_status(
        db_path=tmp_path / "does_not_exist.db",
        pid_file=tmp_path / "missing.pid",
    )
    assert status["db_exists"] is False
    assert status["db_connected"] is False
    assert status["worker_running"] is False


@patch("src.live.service.subprocess.Popen")
def test_start_and_stop_worker_prevents_duplicates(mock_popen, tmp_path):
    pid_file = tmp_path / "ingestion.pid"
    stop_file = tmp_path / "ingestion.stop"
    log_file = tmp_path / "ingestion.log"

    mock_proc = MagicMock()
    mock_proc.pid = 999999
    mock_popen.return_value = mock_proc

    # Start worker
    with patch("src.live.service.get_running_worker_pid", side_effect=[None, 999999]):
        res1 = start_background_worker(
            pid_file=pid_file, stop_file=stop_file, log_file=log_file
        )
        assert res1["started"] is True
        assert res1["pid"] == 999999

        # Second start while running must not spawn duplicate
        res2 = start_background_worker(
            pid_file=pid_file, stop_file=stop_file, log_file=log_file
        )
        assert res2["started"] is False
        assert res2["already_running"] is True
        assert mock_popen.call_count == 1

    # Clean stale PID file check
    assert get_running_worker_pid(pid_file) is None
    res_stop = stop_background_worker(pid_file=pid_file, stop_file=stop_file, db_path=tmp_path / "none.db")
    assert res_stop["stopped"] is False
