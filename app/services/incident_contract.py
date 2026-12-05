"""Canonical dashboard contract for incident records.

The offline CSV and the live SQLite database are produced by different parts of
the system and may not have exactly the same columns. This module is the
single boundary where those source-specific records become dashboard records.
It deliberately preserves missing values as ``pd.NA`` instead of substituting
display-friendly values, especially for numeric severity and urgency scores.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


CANONICAL_INCIDENT_COLUMNS = (
    "incident_id",
    "title",
    "representative_text",
    "description",
    "primary_location",
    "city",
    "severity_score",
    "severity_level",
    "urgency_score",
    "urgency_level",
    "confidence",
    "post_count",
    "humanitarian_category",
    "disaster_event",
    "disaster_type",
    "first_seen_at",
    "last_activity_at",
    "created_at",
    "updated_at",
    "status",
    "latitude",
    "longitude",
    "country",
    "region",
    "source",
    "source_url",
    "verification_status",
    "evidence_keywords",
    "locations_ranked",
)

_NUMERIC_COLUMNS = (
    "severity_score",
    "urgency_score",
    "confidence",
    "post_count",
    "latitude",
    "longitude",
)

_STRING_COLUMNS = tuple(
    column
    for column in CANONICAL_INCIDENT_COLUMNS
    if column not in _NUMERIC_COLUMNS and column != "locations_ranked"
)

# Aliases are only source-field names for the same underlying value.
# Note: `severity` / `urgency` in the live DB may contain lowercase string labels
# while numeric scores live in `severity_score` / `urgency_score`. Keeping
# `severity_score` first ensures numeric scores are preferred and labels map cleanly.
_FIELD_ALIASES = {
    "incident_id": ("incident_id", "id"),
    "title": ("title",),
    "representative_text": (
        "representative_text",
        "representative_post",
        "description",
        "processed_text",
        "text",
    ),
    "description": (
        "description",
        "representative_text",
        "representative_post",
        "processed_text",
        "text",
    ),
    "primary_location": ("primary_location", "city", "location"),
    "city": ("city", "primary_location", "location"),
    "severity_score": ("severity_score", "severity"),
    "severity_level": ("severity_level", "severity", "severity_label"),
    "urgency_score": ("urgency_score", "urgency"),
    "urgency_level": ("urgency_level", "urgency", "urgency_label"),
    "confidence": ("confidence", "confidence_score", "informativeness_confidence", "info_conf"),
    "post_count": ("post_count", "supporting_post_count"),
    "humanitarian_category": (
        "humanitarian_category",
        "humanitarian",
        "category",
    ),
    "disaster_event": ("disaster_event", "disaster_type", "event", "event_type"),
    "disaster_type": ("disaster_type", "disaster_event", "event", "event_type"),
    "first_seen_at": ("first_seen_at", "created_at"),
    "last_activity_at": ("last_activity_at", "updated_at"),
    "created_at": ("created_at", "first_seen_at"),
    "updated_at": ("updated_at", "last_activity_at"),
    "status": ("status", "lifecycle_status"),
    "latitude": ("latitude", "lat"),
    "longitude": ("longitude", "lon", "lng"),
    "country": ("country",),
    "region": ("region", "state"),
    "source": ("source", "provider"),
    "source_url": ("source_url", "post_url"),
    "verification_status": ("verification_status",),
    "evidence_keywords": ("evidence_keywords",),
    "locations_ranked": ("locations_ranked", "locations"),
}


def empty_incident_dataframe() -> pd.DataFrame:
    """Return an empty dataframe with the dashboard's canonical schema."""

    columns: dict[str, pd.Series[Any]] = {}
    for column in CANONICAL_INCIDENT_COLUMNS:
        if column in _NUMERIC_COLUMNS:
            columns[column] = pd.Series(dtype="Float64")
        elif column == "locations_ranked":
            columns[column] = pd.Series(dtype="object")
        else:
            columns[column] = pd.Series(dtype="string")
    return pd.DataFrame(columns)


def _coalesce_source_columns(
    source: pd.DataFrame, candidates: tuple[str, ...]
) -> pd.Series[Any]:
    """Return the first non-null value across known aliases in each row."""

    values = pd.Series(pd.NA, index=source.index, dtype="object")
    for column in candidates:
        if column in source.columns:
            values = values.where(values.notna(), source[column])
    return values


def normalize_incident_dataframe(records: pd.DataFrame | Any | None) -> pd.DataFrame:
    """Map incident records to the nullable dashboard contract.

    Numeric columns are converted only when a numeric source value exists.
    Invalid or absent values remain null; this function never derives scores
    from levels or supplies presentation defaults.
    """

    if records is None:
        return empty_incident_dataframe()

    source = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    if source.empty:
        return empty_incident_dataframe()

    normalized = pd.DataFrame(index=source.index)
    for column in CANONICAL_INCIDENT_COLUMNS:
        normalized[column] = _coalesce_source_columns(source, _FIELD_ALIASES[column])

    for column in _NUMERIC_COLUMNS:
        normalized[column] = pd.to_numeric(normalized[column], errors="coerce").astype(
            "Float64"
        )

    for column in _STRING_COLUMNS:
        values = normalized[column].astype("string")
        normalized[column] = values.mask(values.str.strip().eq(""), pd.NA)

    # Dashboard filters and color maps use the engine's lower-case labels.
    # This does not derive a label from a score or change a score's meaning.
    for column in ("severity_level", "urgency_level"):
        normalized[column] = normalized[column].str.strip().str.lower()

    return normalized.reset_index(drop=True)
