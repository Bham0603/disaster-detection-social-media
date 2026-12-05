from __future__ import annotations

from typing import Optional

import pandas as pd
import streamlit as st


def render_table(df: pd.DataFrame) -> Optional[str]:
    """Render the Incident Explorer dataframe and return the selected incident_id."""
    if df is None or df.empty:
        st.info("No incidents to display.")
        return None

    display_df = df.copy()
    if "disaster_type" in display_df.columns and "disaster_event" in display_df.columns:
        display_df["disaster_type"] = display_df["disaster_type"].fillna(display_df["disaster_event"])
    if "created_at" in display_df.columns and "first_seen_at" in display_df.columns:
        display_df["timestamp"] = display_df["created_at"].fillna(display_df["first_seen_at"])
    elif "first_seen_at" in display_df.columns:
        display_df["timestamp"] = display_df["first_seen_at"]

    display_df["mapped"] = display_df["latitude"].notna() & display_df["longitude"].notna()

    preferred_cols = [
        "incident_id",
        "disaster_type",
        "primary_location",
        "country",
        "severity_level",
        "urgency_level",
        "confidence",
        "post_count",
        "source",
        "timestamp",
        "verification_status",
        "mapped",
    ]
    cols = [c for c in preferred_cols if c in display_df.columns]

    event = st.dataframe(
        display_df[cols],
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key="incident_explorer_table",
        column_config={
            "incident_id": st.column_config.TextColumn("Incident ID", pinned=True),
            "disaster_type": st.column_config.TextColumn("Disaster type"),
            "primary_location": st.column_config.TextColumn("Location"),
            "country": st.column_config.TextColumn("Country"),
            "severity_level": st.column_config.TextColumn("Severity"),
            "urgency_level": st.column_config.TextColumn("Urgency"),
            "confidence": st.column_config.NumberColumn("Confidence", format="%.2f"),
            "post_count": st.column_config.NumberColumn("Posts", format="%d"),
            "source": st.column_config.TextColumn("Source"),
            "timestamp": st.column_config.TextColumn("Timestamp"),
            "verification_status": st.column_config.TextColumn("Verification"),
            "mapped": st.column_config.CheckboxColumn("Mapped"),
        },
    )

    try:
        rows = event.selection.rows
        if rows:
            selected_idx = rows[0]
            return str(display_df.iloc[selected_idx]["incident_id"])
    except Exception:
        pass
    return None
