from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st
import yaml

from app.components.charts import render_charts
from app.components.details_panel import render_details_panel
from app.components.map_view import (
    BASEMAP_CARTO,
    BASEMAP_OPTIONS,
    BASEMAP_OSM,
    get_carto_api_key,
    render_map,
    resolve_basemap_config,
)
from app.components.table import render_table
from app.data_loader import has_historical_dataset, load_all_incidents
from app.map_data import prepare_map_records
from app.services.live_incident_provider import (
    inspect_live_source,
    load_live_incident_posts,
    load_live_incidents,
)
from scripts.init_db import init_live_database
from src.live.service import (
    run_single_cycle,
    start_background_worker,
    stop_background_worker,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

GLOBAL_DISASTER_CATEGORIES = [
    "earthquake",
    "flood",
    "flash_flood",
    "cyclone",
    "hurricane",
    "typhoon",
    "tsunami",
    "wildfire",
    "landslide",
    "drought",
    "volcanic_eruption",
    "extreme_weather",
    "industrial_accident",
    "building_collapse",
    "other",
]


@st.cache_data(ttl=60)
def load_config() -> Dict[str, Any]:
    cfg_path = PROJECT_ROOT / "configs" / "dashboard.yaml"
    if cfg_path.is_file():
        with open(cfg_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


@st.cache_data(ttl=30)
def load_live_config_file() -> Dict[str, Any]:
    cfg_path = PROJECT_ROOT / "configs" / "live_ingestion.yaml"
    if cfg_path.is_file():
        with open(cfg_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def _render_live_monitoring_section(
    live_status: Dict[str, Any], live_cfg: Dict[str, Any], db_path: str
) -> None:
    """Render live DB/provider/worker telemetry and non-blocking controls."""
    st.subheader("Live monitoring & ingestion control", anchor=False)

    # Top status banner
    state_code = live_status.get("state_code", "")
    headline = live_status.get("headline", "")
    if state_code in {"DB_MISSING", "DB_ERROR", "SCHEMA_INCOMPLETE"}:
        st.warning(headline, icon=":material/database:")
    elif state_code == "DB_EMPTY":
        st.info(headline, icon=":material/hourglass_empty:")
    elif state_code == "LIVE_ACTIVE":
        st.success(headline, icon=":material/sensors:")
    else:
        st.info(headline, icon=":material/pause_circle:")

    # Disconnected provider notices (Section 8)
    for pname in live_status.get("disconnected_providers", []):
        p_err = live_status["providers"][pname].get("last_error") or "Check provider configuration."
        st.warning(
            f"{pname.upper()} connection unavailable. {p_err}",
            icon=":material/cloud_off:",
        )

    if not live_status.get("worker_running", False):
        st.caption("Ingestion service status: Stopped (use Start ingestion or Run one ingestion cycle below).")

    # Action bar
    default_providers = live_status.get("configured_providers", ["usgs", "gdacs", "bluesky"])
    selected_providers = st.multiselect(
        "Active ingestion providers",
        options=["usgs", "gdacs", "bluesky", "nasa_firms", "reliefweb", "x_api"],
        default=[p for p in default_providers if p in {"usgs", "gdacs", "bluesky", "nasa_firms", "reliefweb", "x_api"}],
        key="live_selected_providers",
    )
    poll_interval = int(live_cfg.get("polling", {}).get("interval_seconds", 60))

    with st.container(horizontal=True):
        if not live_status.get("db_exists") or not live_status.get("schema_ready"):
            if st.button("Initialize live database", type="primary", icon=":material/database:"):
                report = init_live_database(db_path)
                if report.get("ok"):
                    st.toast("Live SQLite database initialized.")
                    st.rerun()
                else:
                    st.error(f"Database initialization failed: {report}")

        if not live_status.get("worker_running"):
            if st.button("Start ingestion", type="primary", icon=":material/play_arrow:"):
                res = start_background_worker(
                    providers=selected_providers or None,
                    interval_seconds=poll_interval,
                )
                st.toast(res.get("message", "Started ingestion."))
                st.rerun()
        else:
            if st.button("Stop ingestion", type="secondary", icon=":material/stop:"):
                res = stop_background_worker(db_path=db_path)
                st.toast(res.get("message", "Stopped ingestion."))
                st.rerun()

        if st.button("Run one ingestion cycle", icon=":material/sync:"):
            with st.spinner("Polling configured disaster feeds..."):
                res = run_single_cycle(providers=selected_providers or None)
            if res.get("ran"):
                m = res.get("metrics", {})
                st.toast(
                    f"Cycle complete: fetched {m.get('fetched', 0)}, "
                    f"created {m.get('incidents_created', 0)}, updated {m.get('incidents_updated', 0)}."
                )
            else:
                st.warning(res.get("message", "Could not run cycle."))
            st.rerun()

        if st.button("Refresh dashboard", icon=":material/refresh:"):
            st.cache_data.clear()
            st.rerun()

    # Service & DB telemetry KPIs
    totals = live_status.get("totals", {})
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Database",
        "Connected" if live_status.get("db_connected") else "Not initialized",
        f"{live_status.get('total_incidents_in_db', 0)} total rows",
        border=True,
    )
    c2.metric(
        "Ingestion service",
        live_status.get("worker_status", "STOPPED"),
        f"PID {live_status['worker_pid']}" if live_status.get("worker_pid") else "Idle",
        border=True,
    )
    c3.metric("Posts fetched", totals.get("posts_fetched", 0), border=True)
    c4.metric("Posts processed", totals.get("posts_processed", 0), border=True)
    c5.metric(
        "Duplicates / Errors",
        f"{totals.get('duplicates_ignored', 0)} / {totals.get('errors', 0)}",
        border=True,
    )

    last_poll = live_status.get("last_successful_poll") or "Never"
    next_poll = live_status.get("next_scheduled_poll") or "Not scheduled"
    st.caption(f"Last successful poll: {last_poll}  |  Next scheduled poll: {next_poll}")

    if live_status.get("providers"):
        with st.container(horizontal=True):
            for pname, pinfo in live_status["providers"].items():
                pstatus = str(pinfo.get("status", "UNKNOWN")).upper()
                color = "green" if pstatus == "HEALTHY" else ("orange" if pstatus == "UNCONFIGURED" else "red")
                st.badge(f"{pname}: {pstatus}", color=color)

    if live_status.get("recent_logs"):
        with st.expander("Recent ingestion logs"):
            log_df = pd.DataFrame(live_status["recent_logs"])
            display_log_cols = [
                c
                for c in (
                    "provider",
                    "status",
                    "posts_fetched",
                    "posts_processed",
                    "incidents_created",
                    "incidents_updated",
                    "duplicates_ignored",
                    "errors",
                    "started_at",
                    "error_details",
                )
                if c in log_df.columns
            ]
            st.dataframe(log_df[display_log_cols], width="stretch", hide_index=True)


def _render_overview_kpis(df: pd.DataFrame) -> None:
    st.subheader("Global overview", anchor=False)
    total = len(df)
    active = (
        int(df["status"].astype(str).str.upper().eq("ACTIVE").sum())
        if "status" in df.columns
        else total
    )
    high_sev = (
        int(df["severity_level"].astype(str).str.lower().eq("high").sum())
        if "severity_level" in df.columns
        else 0
    )
    countries = int(df["country"].dropna().nunique()) if "country" in df.columns else 0

    today_utc = datetime.now(timezone.utc).date()
    today_count = 0
    ts_col = next((c for c in ("created_at", "first_seen_at") if c in df.columns), None)
    if ts_col:
        parsed = pd.to_datetime(df[ts_col], errors="coerce", utc=True)
        today_count = int((parsed.dt.date == today_utc).sum())

    verified = 0
    if "verification_status" in df.columns:
        ver = df["verification_status"].astype(str).str.lower()
        verified = int(ver.isin({"official_verified", "official_sensor", "corroborated_social"}).sum())

    _, _, unmapped_count, _ = prepare_map_records(df)

    with st.container(horizontal=True):
        st.metric("Total incidents", total, border=True)
        st.metric("Active incidents", active, border=True)
        st.metric("High severity", high_sev, border=True)
        st.metric("Countries affected", countries, border=True)
        st.metric("Detected today (UTC)", today_count, border=True)
        st.metric("Verified / corroborated", verified, border=True)
        st.metric("Unmapped incidents", unmapped_count, border=True)


def _apply_sidebar_filters(all_df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filters")

    search_text = st.sidebar.text_input(
        "Search", placeholder="Location, country, disaster, ID..."
    )

    dtype_col = "disaster_type" if "disaster_type" in all_df.columns else "disaster_event"
    present_types = sorted(all_df[dtype_col].dropna().astype(str).unique().tolist())
    # Surface all 15 supported global categories plus any dataset-specific types
    event_options = sorted(set(GLOBAL_DISASTER_CATEGORIES) | set(present_types))
    selected_events = st.sidebar.multiselect("Disaster category", event_options)

    country_options = sorted(all_df["country"].dropna().astype(str).unique().tolist())
    selected_countries = st.sidebar.multiselect("Country", country_options)

    # Date filter
    ts_col = next((c for c in ("created_at", "first_seen_at") if c in all_df.columns), None)
    date_range = None
    if ts_col:
        parsed_dates = pd.to_datetime(all_df[ts_col], errors="coerce", utc=True).dropna()
        if not parsed_dates.empty:
            min_d = parsed_dates.min().date()
            max_d = parsed_dates.max().date()
            if min_d <= max_d:
                date_range = st.sidebar.date_input(
                    "Date range (UTC)",
                    value=(min_d, max_d),
                    min_value=min_d,
                    max_value=max_d,
                )

    severity_options = sorted(all_df["severity_level"].dropna().astype(str).unique().tolist())
    selected_severities = st.sidebar.multiselect("Severity level", severity_options)

    urgency_options = sorted(all_df["urgency_level"].dropna().astype(str).unique().tolist())
    selected_urgencies = st.sidebar.multiselect("Urgency level", urgency_options)

    verification_options = (
        sorted(all_df["verification_status"].dropna().astype(str).unique().tolist())
        if "verification_status" in all_df.columns
        else []
    )
    selected_verifications = (
        st.sidebar.multiselect("Verification status", verification_options)
        if verification_options
        else []
    )

    source_options = (
        sorted(all_df["source"].dropna().astype(str).unique().tolist())
        if "source" in all_df.columns
        else []
    )
    selected_sources = (
        st.sidebar.multiselect("Data source", source_options) if source_options else []
    )

    min_confidence = st.sidebar.slider("Min confidence", 0.0, 1.0, 0.0, 0.05)

    post_count_max = pd.to_numeric(all_df["post_count"], errors="coerce").max()
    post_count_max = 1 if pd.isna(post_count_max) else max(1, int(post_count_max))
    if post_count_max > 1:
        min_post_count = st.sidebar.slider("Min post count", 1, post_count_max, 1)
    else:
        min_post_count = 1

    filtered_df = all_df.copy()

    if search_text:
        q = search_text.strip()
        text_mask = (
            filtered_df["representative_text"].astype(str).str.contains(q, case=False, na=False, regex=False)
            | filtered_df["primary_location"].astype(str).str.contains(q, case=False, na=False, regex=False)
            | filtered_df["country"].astype(str).str.contains(q, case=False, na=False, regex=False)
            | filtered_df[dtype_col].astype(str).str.contains(q, case=False, na=False, regex=False)
            | filtered_df["incident_id"].astype(str).str.contains(q, case=False, na=False, regex=False)
        )
        if "title" in filtered_df.columns:
            text_mask |= filtered_df["title"].astype(str).str.contains(q, case=False, na=False, regex=False)
        filtered_df = filtered_df[text_mask]

    if selected_events:
        filtered_df = filtered_df[
            filtered_df[dtype_col].isin(selected_events)
            | filtered_df["disaster_event"].isin(selected_events)
        ]
    if selected_countries:
        filtered_df = filtered_df[filtered_df["country"].isin(selected_countries)]
    if selected_severities:
        filtered_df = filtered_df[filtered_df["severity_level"].isin(selected_severities)]
    if selected_urgencies:
        filtered_df = filtered_df[filtered_df["urgency_level"].isin(selected_urgencies)]
    if selected_verifications and "verification_status" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["verification_status"].isin(selected_verifications)]
    if selected_sources and "source" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["source"].isin(selected_sources)]

    if date_range and isinstance(date_range, (tuple, list)) and len(date_range) == 2 and ts_col:
        start_d, end_d = date_range
        ts_series = pd.to_datetime(filtered_df[ts_col], errors="coerce", utc=True).dt.date
        filtered_df = filtered_df[ts_series.isna() | ((ts_series >= start_d) & (ts_series <= end_d))]

    if min_confidence > 0.0 and "confidence" in filtered_df.columns:
        conf_vals = pd.to_numeric(filtered_df["confidence"], errors="coerce")
        filtered_df = filtered_df[conf_vals.notna() & (conf_vals >= min_confidence)]

    if min_post_count > 1 and "post_count" in filtered_df.columns:
        pc_vals = pd.to_numeric(filtered_df["post_count"], errors="coerce")
        filtered_df = filtered_df[pc_vals.notna() & (pc_vals >= min_post_count)]

    return filtered_df


def main() -> None:
    config = load_config()
    live_cfg = load_live_config_file()
    ui_config = config.get("ui", {})

    st.set_page_config(
        page_title=ui_config.get("page_title", "AI Disaster Monitoring & Global Situational Awareness"),
        page_icon=ui_config.get("page_icon", ":material/public:"),
        layout=ui_config.get("layout", "wide"),
    )

    st.title("AI Disaster Monitoring & Global Situational Awareness")

    st.sidebar.header("Data source")
    mode = st.sidebar.radio("Mode", ["Live (SQLite)", "Offline (Historical)"])

    live_db_path = os.environ.get("LIVE_DB_PATH") or live_cfg.get("storage", {}).get(
        "database_path", config.get("paths", {}).get("live_db", "data/live/incidents.db")
    )

    live_status: Optional[Dict[str, Any]] = None
    if mode == "Live (SQLite)":
        live_status = inspect_live_source(db_path=live_db_path)
        all_df = load_live_incidents(live_db_path)
        st.caption(
            "Mode: Live multi-provider SQLite monitoring (USGS, GDACS, Bluesky, and configured feeds). "
            "Official alerts and unverified social reports are distinctly labelled."
        )
        _render_live_monitoring_section(live_status, live_cfg, live_db_path)
    else:
        hist_available = has_historical_dataset()
        offline_choices = (
            ["Global Historical Dataset (CrisisBench v1.0)", "Illustrative Demo Sample (DEMO)"]
            if hist_available
            else ["Illustrative Demo Sample (DEMO)"]
        )
        offline_choice = st.sidebar.radio("Historical dataset", offline_choices)
        if offline_choice.startswith("Global Historical"):
            all_df = load_all_incidents("historical_data")
            st.info(
                "HISTORICAL DATASET: Real crisis events compiled from QCRI CrisisBench v1.0 "
                "(CC BY-NC-SA 4.0) with context-resolved global coordinates.",
                icon=":material/history:",
            )
        else:
            all_df = load_all_incidents("incident_data")
            if not all_df.empty and all_df["status"].eq("DEMO").any():
                st.warning(
                    "DEMO DATA: These 6 sample records are illustrative test fixtures only "
                    "(not live reports). Run `python scripts/prepare_historical_data.py` to "
                    "import global CrisisBench historical incidents, or switch to Live (SQLite).",
                    icon=":material/science:",
                )

    if all_df.empty:
        if mode == "Offline (Historical)":
            st.warning("No offline dataset records found. Run `python scripts/prepare_historical_data.py` or verify `configs/dashboard.yaml`.")
        return

    filtered_df = _apply_sidebar_filters(all_df)

    if filtered_df.empty:
        st.warning("No incidents match the selected filters. Adjust or clear sidebar filters to view collected incidents.")
        return

    # Section A: Global Overview
    _render_overview_kpis(filtered_df)

    tab_map, tab_explorer, tab_analytics = st.tabs(
        [
            "Global disaster map",
            "Incident explorer",
            "Analytics",
        ]
    )

    clicked_id: Optional[str] = None

    # Section B: Global Disaster Map
    with tab_map:
        mappable_df, mapped_count, unmapped_count, coverage = prepare_map_records(filtered_df)
        carto_key = get_carto_api_key()
        carto_selected_without_key = False
        if (
            st.session_state.get("map_basemap_selector") == BASEMAP_CARTO
            and not carto_key
        ):
            st.session_state["map_basemap_selector"] = BASEMAP_OSM
            carto_selected_without_key = True

        default_basemap_idx = 0 if carto_key else 1

        with st.container(horizontal=True):
            auto_fit = st.toggle("Auto-fit map to incidents", value=True, key="map_auto_fit")
            cluster_markers = st.toggle("Cluster nearby markers", value=True, key="map_cluster")
            tile_choice = st.selectbox(
                "Basemap",
                BASEMAP_OPTIONS,
                index=default_basemap_idx,
                key="map_basemap_selector",
            )

        basemap_resolved = resolve_basemap_config(
            tile_choice, api_key=carto_key, validate_remote=True
        )
        if carto_selected_without_key:
            st.warning(
                "CARTO_API_KEY is not configured in .streamlit/secrets.toml. "
                "Automatically selected OpenStreetMap instead.",
                icon=":material/warning:",
            )
            st.caption(
                f"Mapping coverage: {coverage:.1f}% ({mapped_count} mapped globally, {unmapped_count} unmapped — never assigned random coordinates)"
            )
        elif basemap_resolved["status"] in {"FALLBACK_MISSING_KEY", "FALLBACK_TILE_ERROR"}:
            st.warning(basemap_resolved["message"], icon=":material/warning:")
            st.caption(
                f"Mapping coverage: {coverage:.1f}% ({mapped_count} mapped globally, {unmapped_count} unmapped — never assigned random coordinates)"
            )
        else:
            st.caption(
                f"Basemap: {basemap_resolved['message']}  |  "
                f"Mapping coverage: {coverage:.1f}% ({mapped_count} mapped globally, {unmapped_count} unmapped — never assigned random coordinates)"
            )

        map_data = render_map(
            mappable_df,
            config,
            auto_fit=auto_fit,
            cluster_markers=cluster_markers,
            tile_style=tile_choice,
            basemap_resolved=basemap_resolved,
        )

        if map_data and map_data.get("last_object_clicked"):
            lat = map_data["last_object_clicked"]["lat"]
            lng = map_data["last_object_clicked"]["lng"]
            if not mappable_df.empty:
                match = mappable_df[
                    (mappable_df["latitude"].round(4) == round(lat, 4))
                    & (mappable_df["longitude"].round(4) == round(lng, 4))
                ]
                if not match.empty:
                    clicked_id = str(match.iloc[0]["incident_id"])

        if unmapped_count > 0:
            unmapped_df = filtered_df[
                ~filtered_df["incident_id"].isin(mappable_df["incident_id"])
                if not mappable_df.empty
                else pd.Series(True, index=filtered_df.index)
            ]
            with st.expander(f"Unmapped incidents ({unmapped_count}) — coordinates unavailable"):
                show_cols = [
                    c
                    for c in ("incident_id", "title", "disaster_type", "primary_location", "country", "severity_level", "source")
                    if c in unmapped_df.columns
                ]
                st.dataframe(unmapped_df[show_cols], width="stretch", hide_index=True)

    # Section D: Incident Explorer
    with tab_explorer:
        st.subheader("Incident explorer", anchor=False)
        table_selected_id = render_table(filtered_df)

        id_options = filtered_df["incident_id"].astype(str).tolist()
        default_id = table_selected_id or clicked_id or id_options[0]
        default_idx = id_options.index(default_id) if default_id in id_options else 0

        selected_id = st.selectbox(
            "Inspect incident details",
            options=id_options,
            index=default_idx,
            key="incident_detail_selector",
        )
        selected_row = filtered_df[filtered_df["incident_id"].astype(str) == selected_id].iloc[0]
        source_posts = (
            load_live_incident_posts(selected_id, live_db_path)
            if mode == "Live (SQLite)"
            else None
        )
        render_details_panel(selected_row, source_posts=source_posts)

        csv = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download filtered incidents (CSV)",
            data=csv,
            file_name="filtered_incidents.csv",
            mime="text/csv",
        )

    # Section E: Analytics
    with tab_analytics:
        st.subheader("Disaster analytics", anchor=False)
        render_charts(filtered_df)


if __name__ == "__main__":
    main()
