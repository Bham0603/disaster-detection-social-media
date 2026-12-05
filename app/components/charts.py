from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

PLOTLY_TEMPLATE = "plotly_dark"


def _prep_counts(series: pd.Series, col_name: str, top_n: int | None = None) -> pd.DataFrame:
    cleaned = series.dropna().astype(str).str.strip()
    cleaned = cleaned[cleaned != ""]
    if cleaned.empty:
        return pd.DataFrame(columns=[col_name, "Count"])
    counts = cleaned.value_counts().reset_index()
    counts.columns = [col_name, "Count"]
    if top_n is not None:
        counts = counts.head(top_n)
    return counts


def render_charts(df: pd.DataFrame) -> None:
    """Render all analytical distributions strictly from filtered records."""
    if df is None or df.empty:
        st.info("No incident records available to render analytics.")
        return

    # Row 1: Disaster Type & Country
    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            dtype_col = "disaster_type" if "disaster_type" in df.columns else "disaster_event"
            type_counts = _prep_counts(df[dtype_col], "Disaster Type", top_n=15)
            if not type_counts.empty:
                type_counts["Disaster Type"] = (
                    type_counts["Disaster Type"].str.replace("_", " ").str.title()
                )
                fig = px.bar(
                    type_counts,
                    x="Count",
                    y="Disaster Type",
                    orientation="h",
                    title="Incidents by disaster type",
                    template=PLOTLY_TEMPLATE,
                )
                fig.update_layout(yaxis={"categoryorder": "total ascending"}, margin=dict(t=45, b=20))
                st.plotly_chart(fig, width="stretch")
            else:
                st.caption("No disaster category values available.")

    with col2:
        with st.container(border=True):
            country_counts = _prep_counts(df["country"], "Country", top_n=15)
            if not country_counts.empty:
                fig = px.bar(
                    country_counts,
                    x="Count",
                    y="Country",
                    orientation="h",
                    title="Incidents by country (top 15)",
                    template=PLOTLY_TEMPLATE,
                )
                fig.update_layout(yaxis={"categoryorder": "total ascending"}, margin=dict(t=45, b=20))
                st.plotly_chart(fig, width="stretch")
            else:
                st.caption("No country information available in current selection.")

    # Row 2: Severity Distribution & Incidents Over Time
    col3, col4 = st.columns(2)

    with col3:
        with st.container(border=True):
            sev_counts = _prep_counts(df["severity_level"], "Severity")
            if not sev_counts.empty:
                fig_sev = px.pie(
                    sev_counts,
                    values="Count",
                    names="Severity",
                    title="Severity distribution",
                    color="Severity",
                    color_discrete_map={
                        "high": "#f85149",
                        "moderate": "#d29922",
                        "low": "#3fb950",
                    },
                    template=PLOTLY_TEMPLATE,
                    hole=0.35,
                )
                fig_sev.update_layout(margin=dict(t=45, b=20))
                st.plotly_chart(fig_sev, width="stretch")
            else:
                st.caption("No severity labels available.")

    with col4:
        with st.container(border=True):
            ts_col = next(
                (c for c in ("created_at", "first_seen_at", "updated_at", "last_activity_at") if c in df.columns),
                None,
            )
            if ts_col:
                ts = pd.to_datetime(df[ts_col], errors="coerce", utc=True).dropna()
                if not ts.empty:
                    span_hours = (ts.max() - ts.min()).total_seconds() / 3600.0
                    freq = "h" if span_hours <= 72 else ("D" if span_hours <= 24 * 120 else "YE")
                    timeline = (
                        ts.dt.floor(freq)
                        .value_counts()
                        .sort_index()
                        .reset_index()
                    )
                    timeline.columns = ["Timestamp", "Incidents"]
                    fig_time = px.area(
                        timeline,
                        x="Timestamp",
                        y="Incidents",
                        title="Incidents over time",
                        template=PLOTLY_TEMPLATE,
                        markers=True,
                    )
                    fig_time.update_layout(margin=dict(t=45, b=20))
                    st.plotly_chart(fig_time, width="stretch")
                else:
                    st.caption("No valid timestamps available for timeline.")
            else:
                st.caption("Timestamp column unavailable.")

    # Row 3: Source Distribution & Verification Distribution
    col5, col6 = st.columns(2)

    with col5:
        with st.container(border=True):
            if "source" in df.columns:
                src_counts = _prep_counts(df["source"], "Source")
                if not src_counts.empty:
                    fig_src = px.bar(
                        src_counts,
                        x="Source",
                        y="Count",
                        title="Source distribution",
                        template=PLOTLY_TEMPLATE,
                    )
                    fig_src.update_layout(margin=dict(t=45, b=20))
                    st.plotly_chart(fig_src, width="stretch")
                else:
                    st.caption("No source provenance recorded.")
            else:
                st.caption("Source field not present in dataset.")

    with col6:
        with st.container(border=True):
            if "verification_status" in df.columns:
                ver_counts = _prep_counts(df["verification_status"], "Verification")
                if not ver_counts.empty:
                    ver_counts["Verification"] = (
                        ver_counts["Verification"].str.replace("_", " ").str.title()
                    )
                    fig_ver = px.pie(
                        ver_counts,
                        values="Count",
                        names="Verification",
                        title="Verification status distribution",
                        template=PLOTLY_TEMPLATE,
                        hole=0.35,
                    )
                    fig_ver.update_layout(margin=dict(t=45, b=20))
                    st.plotly_chart(fig_ver, width="stretch")
                else:
                    st.caption("No verification labels recorded.")
            else:
                st.caption("Verification status not present in dataset.")
