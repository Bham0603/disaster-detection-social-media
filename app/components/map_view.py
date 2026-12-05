from __future__ import annotations

import hashlib
import html
import logging
import math
from typing import Any, Dict, Optional, Tuple

import folium
from folium.plugins import MarkerCluster
import pandas as pd
import requests
import streamlit as st
from streamlit_folium import st_folium

logger = logging.getLogger(__name__)

CARTO_RASTER_BASE_URL = (
    "https://basemaps.cartocdn.com/rastertiles/dark_all/{z}/{x}/{y}.png"
)
CARTO_ATTRIBUTION = "© OpenStreetMap contributors © CARTO"

OSM_TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
OSM_ATTRIBUTION = "© OpenStreetMap contributors"

BASEMAP_CARTO = "CARTO Dark Matter"
BASEMAP_OSM = "OpenStreetMap"
BASEMAP_OPTIONS = [BASEMAP_CARTO, BASEMAP_OSM]


def get_marker_color(severity_level: Any, urgency_level: Any) -> str:
    """Return Folium marker color from severity and urgency."""
    sev = str(severity_level).lower()
    urg = str(urgency_level).lower()

    if sev == "high" or urg == "emergency":
        return "red"
    if sev == "moderate":
        return "orange"
    return "lightgreen"


def get_marker_icon(urgency_level: Any) -> str:
    urg = str(urgency_level).lower()
    if urg == "emergency":
        return "warning"
    return "info-sign"


def _display_number(value: Any, digits: int = 1) -> str:
    try:
        if value is None or pd.isna(value):
            return "N/A"
        number = float(value)
        if not math.isfinite(number):
            return "N/A"
        return f"{number:.{digits}f}"
    except (TypeError, ValueError):
        return "N/A"


def _format_score(value: Any) -> str:
    try:
        if value is None or pd.isna(value):
            return "N/A"
        num = float(value)
        if not math.isfinite(num):
            return "N/A"
        if 0.0 <= num <= 1.0:
            num = num * 100.0
        return f"{num:.1f} / 100"
    except (TypeError, ValueError):
        return "N/A"


def _pick_str(*values: Any, default: str = "Unknown") -> str:
    for val in values:
        if val is not None and pd.notna(val):
            s = str(val).strip()
            if s:
                return s
    return default


def get_carto_api_key() -> str:
    """Safely read CARTO_API_KEY from Streamlit secrets without raising if missing."""
    try:
        return str(st.secrets.get("CARTO_API_KEY", "") or "").strip()
    except Exception:
        return ""


@st.cache_data(ttl=300, show_spinner=False)
def validate_carto_tile_key(api_key: str) -> Tuple[bool, str]:
    """Verify CARTO raster tile access and reject CARTO watermark responses."""
    key = (api_key or "").strip()
    if not key:
        return False, "CARTO_API_KEY is empty."

    test_url = f"{CARTO_RASTER_BASE_URL.format(z=0, x=0, y=0)}?key={key}"
    try:
        resp = requests.get(test_url, timeout=4.0)
        if resp.status_code != 200:
            return False, f"CARTO tile service returned HTTP {resp.status_code}."

        ctype = resp.headers.get("content-type", "")
        if not ctype.startswith("image/"):
            return False, "CARTO response was not an image tile."

        # CARTO returns HTTP 200 with ETag starting with "wm-" for API-KEY-REQUIRED watermarks
        etag = str(resp.headers.get("ETag", "")).strip('"').lower()
        if etag.startswith("wm-"):
            return False, "CARTO rejected the API key (watermark tile returned)."

        # Also compare against unkeyed z=0 tile if ETag header was stripped by a proxy
        if not etag:
            try:
                nokey = requests.get(CARTO_RASTER_BASE_URL.format(z=0, x=0, y=0), timeout=4.0)
                if (
                    nokey.status_code == 200
                    and hashlib.sha256(resp.content).hexdigest()
                    == hashlib.sha256(nokey.content).hexdigest()
                ):
                    return False, "CARTO returned unauthenticated watermark tile."
            except Exception:
                pass

        return True, "CARTO Dark Matter tiles verified."
    except Exception:
        return False, "Unable to reach CARTO tile service."


def resolve_basemap_config(
    requested_style: str = BASEMAP_CARTO,
    api_key: Optional[str] = None,
    *,
    validate_remote: bool = True,
) -> Dict[str, Any]:
    """Resolve explicit TileLayer configuration with automatic OpenStreetMap fallback."""
    key = get_carto_api_key() if api_key is None else str(api_key or "").strip()

    if requested_style == BASEMAP_CARTO:
        if not key:
            return {
                "provider": BASEMAP_OSM,
                "tiles": OSM_TILE_URL,
                "attr": OSM_ATTRIBUTION,
                "status": "FALLBACK_MISSING_KEY",
                "message": (
                    "CARTO_API_KEY is not configured in .streamlit/secrets.toml. "
                    "Switched to OpenStreetMap basemap."
                ),
            }

        if validate_remote:
            ok, reason = validate_carto_tile_key(key)
            if not ok:
                logger.warning("CARTO basemap fallback triggered: %s", reason)
                return {
                    "provider": BASEMAP_OSM,
                    "tiles": OSM_TILE_URL,
                    "attr": OSM_ATTRIBUTION,
                    "status": "FALLBACK_TILE_ERROR",
                    "message": (
                        f"CARTO Dark Matter unavailable ({reason}) "
                        "Switched to OpenStreetMap basemap."
                    ),
                }

        tile_url = f"{CARTO_RASTER_BASE_URL}?key={key}"
        if "?key=" not in tile_url or not key:
            return {
                "provider": BASEMAP_OSM,
                "tiles": OSM_TILE_URL,
                "attr": OSM_ATTRIBUTION,
                "status": "FALLBACK_MISSING_KEY",
                "message": "CARTO key missing in tile URL; switched to OpenStreetMap.",
            }

        return {
            "provider": BASEMAP_CARTO,
            "tiles": tile_url,
            "attr": CARTO_ATTRIBUTION,
            "status": "CARTO_ACTIVE",
            "message": "CARTO Dark Matter basemap active.",
        }

    return {
        "provider": BASEMAP_OSM,
        "tiles": OSM_TILE_URL,
        "attr": OSM_ATTRIBUTION,
        "status": "OSM_ACTIVE",
        "message": "OpenStreetMap basemap active.",
    }


def build_folium_map(
    mappable_df: pd.DataFrame,
    config: Dict[str, Any],
    *,
    auto_fit: bool = True,
    cluster_markers: bool = True,
    tile_style: str = BASEMAP_CARTO,
    basemap_resolved: Optional[Dict[str, Any]] = None,
) -> folium.Map:
    """Build Folium map with exactly ONE explicit base TileLayer (CARTO or OSM)."""
    map_config = config.get("map", {}) if config else {}
    default_center = map_config.get("default_center", [20.0, 0.0])
    default_zoom = int(map_config.get("default_zoom", 2))
    max_zoom = int(map_config.get("max_zoom", 18))

    resolved = basemap_resolved or resolve_basemap_config(tile_style, validate_remote=False)

    # Create base map with NO built-in Folium tile layer so only our single
    # explicit TileLayer (authenticated CARTO or OpenStreetMap) is added.
    m = folium.Map(
        location=default_center,
        zoom_start=default_zoom,
        min_zoom=2,
        max_zoom=max_zoom,
        tiles=None,
        world_copy_jump=True,
    )

    if resolved["provider"] == BASEMAP_CARTO and "?key=" in str(resolved.get("tiles", "")):
        folium.TileLayer(
            tiles=resolved["tiles"],
            attr=CARTO_ATTRIBUTION,
            name=BASEMAP_CARTO,
            overlay=False,
            control=True,
            max_zoom=max_zoom,
        ).add_to(m)
    else:
        folium.TileLayer(
            OSM_TILE_URL,
            attr=OSM_ATTRIBUTION,
            name=BASEMAP_OSM,
            overlay=False,
            control=True,
            max_zoom=max_zoom,
        ).add_to(m)

    if mappable_df is not None and not mappable_df.empty:
        target_layer = (
            MarkerCluster(name="Incidents", disableClusteringAtZoom=10).add_to(m)
            if cluster_markers
            else m
        )

        coords_list = []
        for _, row in mappable_df.iterrows():
            lat = float(row["latitude"])
            lon = float(row["longitude"])
            coords_list.append([lat, lon])

            color = get_marker_color(row.get("severity_level"), row.get("urgency_level"))
            icon_type = get_marker_icon(row.get("urgency_level"))

            inc_id = html.escape(_pick_str(row.get("incident_id"), default="N/A"))
            title = html.escape(_pick_str(row.get("title"), row.get("disaster_event"), default="Incident"))
            event_type = html.escape(
                _pick_str(row.get("disaster_type"), row.get("disaster_event"), default="other")
                .replace("_", " ")
                .title()
            )
            loc_str = html.escape(_pick_str(row.get("primary_location"), default="Unknown"))
            country_str = html.escape(_pick_str(row.get("country"), default="Unknown"))
            sev_lvl = html.escape(_pick_str(row.get("severity_level"), default="unknown").title())
            urg_lvl = html.escape(_pick_str(row.get("urgency_level"), default="unknown").title())
            source_str = html.escape(_pick_str(row.get("source"), default="Unknown"))
            ver_str = html.escape(
                _pick_str(row.get("verification_status"), default="unverified")
                .replace("_", " ")
                .title()
            )
            posts_cnt = int(row["post_count"]) if pd.notna(row.get("post_count")) else 1
            conf_str = _display_number(row.get("confidence"), 2)
            src_url = row.get("source_url")
            url_html = (
                f"<br><a href='{html.escape(str(src_url))}' target='_blank'>View Source</a>"
                if pd.notna(src_url) and str(src_url).startswith("http")
                else ""
            )

            popup_html = f"""
            <div style='width: 270px; font-family: sans-serif; font-size: 13px;'>
                <h4 style='margin: 0 0 6px 0;'>{title[:80]}</h4>
                <b>ID:</b> {inc_id}<br>
                <b>Category:</b> {event_type}<br>
                <b>Location:</b> {loc_str} ({country_str})<br>
                <b>Severity:</b> {sev_lvl} ({_format_score(row.get('severity_score'))})<br>
                <b>Urgency:</b> {urg_lvl} ({_format_score(row.get('urgency_score'))})<br>
                <b>Confidence:</b> {conf_str} | <b>Posts:</b> {posts_cnt}<br>
                <b>Source:</b> {source_str} | <b>Verification:</b> {ver_str}
                {url_html}
            </div>
            """

            folium.Marker(
                location=[lat, lon],
                popup=folium.Popup(popup_html, max_width=320),
                tooltip=f"{inc_id} | {event_type} | {country_str}",
                icon=folium.Icon(color=color, icon=icon_type),
            ).add_to(target_layer)

        if auto_fit and coords_list:
            lats = [c[0] for c in coords_list]
            lons = [c[1] for c in coords_list]
            min_lat, max_lat = min(lats), max(lats)
            min_lon, max_lon = min(lons), max(lons)
            if abs(max_lat - min_lat) < 0.05 and abs(max_lon - min_lon) < 0.05:
                m.location = [min_lat, min_lon]
                m.options["zoom"] = 6
            else:
                m.fit_bounds([[min_lat, min_lon], [max_lat, max_lon]], padding=(30, 30))

    return m


def render_map(
    mappable_df: pd.DataFrame,
    config: Dict[str, Any],
    *,
    auto_fit: bool = True,
    cluster_markers: bool = True,
    tile_style: str = BASEMAP_CARTO,
    basemap_resolved: Optional[Dict[str, Any]] = None,
):
    """Render an interactive global Folium map using streamlit-folium."""
    resolved = basemap_resolved or resolve_basemap_config(tile_style, validate_remote=False)
    m = build_folium_map(
        mappable_df,
        config,
        auto_fit=auto_fit,
        cluster_markers=cluster_markers,
        tile_style=tile_style,
        basemap_resolved=resolved,
    )

    provider_slug = resolved["provider"].lower().replace(" ", "_")
    return st_folium(
        m,
        width=None,
        height=560,
        returned_objects=["last_object_clicked"],
        key=f"global_disaster_map_{provider_slug}",
    )
