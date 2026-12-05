from __future__ import annotations

import pandas as pd

from src.location.geocoder import validate_coordinates


def prepare_map_records(df: pd.DataFrame):
    """Filter incidents to those with validated WGS84 coordinates.

    Returns:
        (mappable_df, mapped_count, unmapped_count, coverage_pct)
    """
    if df is None or df.empty:
        return pd.DataFrame(), 0, 0, 0.0

    if "latitude" not in df.columns or "longitude" not in df.columns:
        total = len(df)
        return pd.DataFrame(), 0, total, 0.0

    def _row_is_valid(row) -> bool:
        lat, lon = validate_coordinates(row.get("latitude"), row.get("longitude"))
        return lat is not None and lon is not None

    is_mappable = df.apply(_row_is_valid, axis=1)
    mappable_df = df[is_mappable].copy()

    total = len(df)
    mapped_count = len(mappable_df)
    unmapped_count = total - mapped_count
    coverage = (mapped_count / total) * 100.0 if total > 0 else 0.0

    return mappable_df, mapped_count, unmapped_count, coverage
