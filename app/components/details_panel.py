from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st


def _safe_str(val: Any, default: str = "Unknown") -> str:
    if val is None or pd.isna(val):
        return default
    s = str(val).strip()
    return s if s else default


def _pick_str(*values: Any, default: str = "Unknown") -> str:
    for val in values:
        if val is not None and pd.notna(val):
            s = str(val).strip()
            if s:
                return s
    return default


def _format_score(val: Any) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    try:
        num = float(val)
        if 0.0 <= num <= 1.0:
            num *= 100.0
        return f"{num:.1f} / 100"
    except (TypeError, ValueError):
        return "N/A"


def render_details_panel(
    incident_data: Optional[pd.Series | Dict[str, Any]],
    source_posts: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """Render detailed inspection panel for a selected incident (mapped or unmapped)."""
    if incident_data is None or (isinstance(incident_data, pd.Series) and incident_data.empty):
        st.info("Select an incident from the table or click a map marker to inspect full details.")
        return

    inc_id = _safe_str(incident_data.get("incident_id"), "N/A")
    title = _pick_str(incident_data.get("title"), incident_data.get("disaster_event"), default=inc_id)
    disaster_type = _pick_str(
        incident_data.get("disaster_type"), incident_data.get("disaster_event"), default="other"
    ).replace("_", " ").title()
    verification = _safe_str(incident_data.get("verification_status"), "unverified").replace("_", " ").title()
    source = _safe_str(incident_data.get("source"), "Unknown")
    status = _safe_str(incident_data.get("status"), "ACTIVE")

    with st.container(border=True):
        st.subheader(f"{title}")
        st.caption(
            f"ID: {inc_id}  |  Category: {disaster_type}  |  Source: {source}  |  Verification: {verification}  |  Status: {status}"
        )

        col1, col2, col3, col4 = st.columns(4)
        col1.metric(
            "Severity",
            _safe_str(incident_data.get("severity_level"), "N/A").title(),
            _format_score(incident_data.get("severity_score")),
        )
        col2.metric(
            "Urgency",
            _safe_str(incident_data.get("urgency_level"), "N/A").title(),
            _format_score(incident_data.get("urgency_score")),
        )
        post_cnt = incident_data.get("post_count")
        col3.metric("Supporting posts", int(post_cnt) if pd.notna(post_cnt) else 1)

        conf = incident_data.get("confidence")
        col4.metric("Confidence", f"{float(conf):.2f}" if pd.notna(conf) else "N/A")

        geo_col, ev_col = st.columns(2)
        with geo_col:
            st.markdown("**Geographic details**")
            loc = _safe_str(incident_data.get("primary_location"))
            city = _safe_str(incident_data.get("city"), "N/A")
            country = _safe_str(incident_data.get("country"))
            region = _safe_str(incident_data.get("region"), "N/A")
            st.write(f"Location: {loc}  |  City: {city}")
            st.write(f"Country: {country}  |  Region: {region}")
            lat = incident_data.get("latitude")
            lon = incident_data.get("longitude")
            if pd.notna(lat) and pd.notna(lon):
                st.write(f"Coordinates: `{float(lat):.4f}, {float(lon):.4f}`")
            else:
                st.warning("Unmapped incident — no verified coordinates extracted (never invented).")

        with ev_col:
            st.markdown("**Classification & provenance**")
            st.write(
                f"Humanitarian category: {_safe_str(incident_data.get('humanitarian_category'), 'Not specified')}"
            )
            st.write(
                f"First seen: {_pick_str(incident_data.get('first_seen_at'), incident_data.get('created_at'), default='N/A')}"
            )
            st.write(
                f"Last updated: {_pick_str(incident_data.get('last_activity_at'), incident_data.get('updated_at'), default='N/A')}"
            )
            src_url = incident_data.get("source_url")
            if pd.notna(src_url) and str(src_url).startswith("http"):
                st.markdown(f"[Open source record]({src_url})")

            ev_kw = incident_data.get("evidence_keywords")
            if pd.notna(ev_kw) and str(ev_kw).strip():
                try:
                    parsed = json.loads(str(ev_kw)) if isinstance(ev_kw, str) else ev_kw
                    if isinstance(parsed, list) and parsed:
                        st.write("Evidence keywords: " + ", ".join(f"`{k}`" for k in parsed))
                except Exception:
                    st.write(f"Evidence keywords: {ev_kw}")

        rep_text = _pick_str(
            incident_data.get("representative_text"),
            incident_data.get("description"),
            default="No text available.",
        )
        st.info(f"**Representative report:**\n\n{rep_text}")

        if source_posts:
            with st.expander(f"Supporting source posts ({len(source_posts)})"):
                for sp in source_posts:
                    author = sp.get("author") or "unknown"
                    pub = sp.get("published_at") or ""
                    url = sp.get("post_url")
                    header = f"**{sp.get('provider', 'source')}** (`{author}`) — {pub}"
                    if url:
                        header += f" — [link]({url})"
                    st.markdown(header)
                    st.caption(sp.get("text", ""))
