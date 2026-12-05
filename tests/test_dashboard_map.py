from pathlib import Path
from unittest.mock import MagicMock, patch

from folium.plugins import MarkerCluster
import pandas as pd
from streamlit.testing.v1 import AppTest

from app.components.map_view import (
    BASEMAP_CARTO,
    BASEMAP_OSM,
    CARTO_ATTRIBUTION,
    OSM_ATTRIBUTION,
    OSM_TILE_URL,
    build_folium_map,
    get_marker_color,
    resolve_basemap_config,
)
from app.map_data import prepare_map_records


def test_prepare_map_records():
    df = pd.DataFrame(
        [
            {"incident_id": 1, "latitude": 40.0, "longitude": -70.0},
            {"incident_id": 2, "latitude": None, "longitude": None},
            {"incident_id": 3, "latitude": 10.0, "longitude": 20.0},
        ]
    )

    mappable_df, mapped, unmapped, coverage = prepare_map_records(df)

    assert mapped == 2
    assert unmapped == 1
    assert len(mappable_df) == 2
    assert coverage == (2 / 3) * 100.0


def test_get_marker_color():
    assert get_marker_color("high", "normal") == "red"
    assert get_marker_color("low", "emergency") == "red"
    assert get_marker_color("moderate", "important") == "orange"
    assert get_marker_color("low", "normal") == "lightgreen"


def test_carto_key_present_uses_official_raster_url_and_html_has_single_layer():
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.headers = {"content-type": "image/png", "ETag": '"valid-tile-etag"'}
    mock_resp.content = b"valid_png"

    with patch("app.components.map_view.requests.get", return_value=mock_resp):
        resolved = resolve_basemap_config(
            BASEMAP_CARTO, api_key="test_carto_secret_key", validate_remote=True
        )

    assert resolved["status"] == "CARTO_ACTIVE"
    assert resolved["provider"] == BASEMAP_CARTO
    assert (
        resolved["tiles"]
        == "https://basemaps.cartocdn.com/rastertiles/dark_all/{z}/{x}/{y}.png?key=test_carto_secret_key"
    )
    assert resolved["attr"] == CARTO_ATTRIBUTION

    m = build_folium_map(
        pd.DataFrame(),
        {"map": {"default_center": [20.0, 0.0], "default_zoom": 2}},
        basemap_resolved=resolved,
    )
    html_out = m.get_root().render()
    assert "?key=test_carto_secret_key" in html_out
    assert "basemaps.cartocdn.com/rastertiles/dark_all/{z}/{x}/{y}.png?key=" in html_out
    assert "dark_matter" not in html_out.lower()
    assert html_out.count("L.tileLayer(") == 1


def test_carto_key_missing_falls_back_to_osm_single_layer_no_carto_html():
    resolved = resolve_basemap_config(BASEMAP_CARTO, api_key="", validate_remote=True)
    assert resolved["status"] == "FALLBACK_MISSING_KEY"
    assert resolved["provider"] == BASEMAP_OSM
    assert resolved["tiles"] == OSM_TILE_URL
    assert resolved["attr"] == OSM_ATTRIBUTION

    m = build_folium_map(
        pd.DataFrame(),
        {"map": {"default_center": [20.0, 0.0], "default_zoom": 2}},
        basemap_resolved=resolved,
    )
    html_out = m.get_root().render()
    assert "https://tile.openstreetmap.org/{z}/{x}/{y}.png" in html_out
    assert "cartocdn.com" not in html_out.lower()
    assert "dark_matter" not in html_out.lower()
    assert html_out.count("L.tileLayer(") == 1


def test_carto_watermark_response_rejected_without_leaking_secret():
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.headers = {"content-type": "image/png", "ETag": '"wm-da89c20e77c1-dark"'}
    mock_resp.content = b"watermark"

    with patch("app.components.map_view.requests.get", return_value=mock_resp):
        resolved = resolve_basemap_config(
            BASEMAP_CARTO, api_key="secret_bad_key_123", validate_remote=True
        )

    assert resolved["status"] == "FALLBACK_TILE_ERROR"
    assert resolved["provider"] == BASEMAP_OSM
    assert resolved["tiles"] == OSM_TILE_URL
    assert "secret_bad_key_123" not in resolved["message"]


def test_global_markers_clustering_and_autofit():
    df = pd.DataFrame(
        [
            {
                "incident_id": "G-1",
                "title": "Tokyo Quake",
                "disaster_type": "earthquake",
                "primary_location": "Tokyo",
                "country": "Japan",
                "latitude": 35.6895,
                "longitude": 139.6917,
                "severity_level": "high",
                "severity_score": 82.0,
                "urgency_level": "emergency",
                "urgency_score": 85.0,
                "confidence": 0.98,
                "post_count": 5,
                "source": "usgs",
                "verification_status": "official_verified",
            },
            {
                "incident_id": "G-2",
                "title": "Santiago Quake",
                "disaster_type": "earthquake",
                "primary_location": "Santiago",
                "country": "Chile",
                "latitude": -33.4489,
                "longitude": -70.6693,
                "severity_level": "moderate",
                "severity_score": 55.0,
                "urgency_level": "important",
                "urgency_score": 52.0,
                "confidence": 0.92,
                "post_count": 2,
                "source": "gdacs",
                "verification_status": "official_verified",
            },
        ]
    )

    m_clustered = build_folium_map(
        df,
        {"map": {"default_center": [20.0, 0.0], "default_zoom": 2}},
        auto_fit=True,
        cluster_markers=True,
        tile_style=BASEMAP_OSM,
    )
    html_out = m_clustered.get_root().render()
    assert "Tokyo Quake" in html_out
    assert "Santiago Quake" in html_out
    assert "fitBounds" in html_out
    assert any(isinstance(child, MarkerCluster) for child in m_clustered._children.values())
    assert "OpenStreetMap contributors" in html_out

    m_single = build_folium_map(
        df.iloc[[0]],
        {"map": {"default_center": [20.0, 0.0], "default_zoom": 2}},
        auto_fit=True,
        cluster_markers=False,
        tile_style=BASEMAP_OSM,
    )
    assert m_single.options["zoom"] == 6


def test_selecting_carto_without_key_switches_to_osm_and_warns():
    app_file = Path(__file__).resolve().parents[1] / "app" / "main.py"
    at = AppTest.from_file(str(app_file), default_timeout=20)
    at.run()
    assert not at.exception
    at.sidebar.radio[0].set_value("Offline (Historical)").run()
    assert not at.exception

    # Default should be OpenStreetMap when CARTO_API_KEY is missing
    assert at.selectbox(key="map_basemap_selector").value == BASEMAP_OSM

    # Trying to select CARTO Dark Matter without key switches back to OpenStreetMap and warns
    at.selectbox(key="map_basemap_selector").set_value(BASEMAP_CARTO).run()
    assert not at.exception
    assert at.selectbox(key="map_basemap_selector").value == BASEMAP_OSM
    assert any("CARTO_API_KEY is not configured" in w.value for w in at.warning)
