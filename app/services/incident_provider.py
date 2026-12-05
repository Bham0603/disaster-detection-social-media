from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import yaml

from app.services.incident_contract import normalize_incident_dataframe
from src.location.gazetteer import Gazetteer

try:
    import reverse_geocoder as rg
except ImportError:
    rg = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config() -> Dict[str, Any]:
    config_path = PROJECT_ROOT / "configs" / "dashboard.yaml"
    if not os.path.exists(config_path):
        return {
            "paths": {"incident_data": "data/demo/incident_clusters_demo.csv"},
            "map": {"default_center": [20.0, 0.0], "default_zoom": 2},
        }
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class IncidentProvider:
    """Loads CSV-backed offline historical or illustrative demo incidents."""

    def __init__(self, config: Optional[Dict[str, Any]] = None, path_key: str = "incident_data"):
        self.config = config or load_config()
        configured_path = Path(self.config.get("paths", {}).get(path_key, "data/demo/incident_clusters_demo.csv"))
        self.data_path = (
            configured_path
            if configured_path.is_absolute()
            else PROJECT_ROOT / configured_path
        )
        self._df: Optional[pd.DataFrame] = None
        self._gazetteer = Gazetteer()

    def _load_data(self) -> pd.DataFrame:
        if self._df is not None:
            return self._df

        if not Path(self.data_path).exists():
            return normalize_incident_dataframe(pd.DataFrame())

        df = pd.read_csv(self.data_path)

        # Fill missing country/region via offline reverse_geocoder when coords exist
        if rg is not None and "latitude" in df.columns and "longitude" in df.columns:
            needs_geo = df["latitude"].notna() & df["longitude"].notna()
            if "country" in df.columns:
                needs_geo = needs_geo & df["country"].isna()
            valid_coords = df.loc[needs_geo].copy()
            if not valid_coords.empty:
                coords = tuple(zip(valid_coords["latitude"], valid_coords["longitude"]))
                results = rg.search(coords)
                valid_coords["country"] = [
                    self._gazetteer.resolve_country_name(res["cc"]) for res in results
                ]
                valid_coords["region"] = [res["admin1"] for res in results]
                df.loc[valid_coords.index, "country"] = valid_coords["country"]
                df.loc[valid_coords.index, "region"] = valid_coords["region"]

        # Normalize ISO2 country codes (e.g. "IN" -> "India") while preserving full names
        if "country" in df.columns:
            df["country"] = df["country"].apply(
                lambda x: self._gazetteer.resolve_country_name(str(x)) if pd.notna(x) else x
            )

        self._df = normalize_incident_dataframe(df)
        return self._df

    def get_incidents(self) -> pd.DataFrame:
        return self._load_data()

    def search_incidents(self, filters: Dict[str, Any]) -> pd.DataFrame:
        df = self.get_incidents()
        if df.empty:
            return df

        mask = pd.Series(True, index=df.index)

        if filters.get("severity_levels"):
            mask &= df["severity_level"].isin(filters["severity_levels"])

        if filters.get("urgency_levels"):
            mask &= df["urgency_level"].isin(filters["urgency_levels"])

        if filters.get("events"):
            mask &= df["disaster_event"].isin(filters["events"])

        if filters.get("countries"):
            mask &= df["country"].isin(filters["countries"])

        if filters.get("regions"):
            mask &= df["region"].isin(filters["regions"])

        if filters.get("categories"):
            cat_mask = pd.Series(False, index=df.index)
            for c in filters["categories"]:
                cat_mask |= df["humanitarian_category"].str.contains(c, na=False, regex=False)
            mask &= cat_mask

        if filters.get("min_confidence") is not None:
            confidence = pd.to_numeric(df["confidence"], errors="coerce")
            mask &= confidence.notna() & (confidence >= filters["min_confidence"])

        if filters.get("min_post_count") is not None:
            post_count = pd.to_numeric(df["post_count"], errors="coerce")
            mask &= post_count.notna() & (post_count >= filters["min_post_count"])

        if filters.get("search_text"):
            q = filters["search_text"].lower()
            text_mask = (
                df["representative_text"].str.lower().str.contains(q, na=False, regex=False)
                | df["primary_location"].str.lower().str.contains(q, na=False, regex=False)
                | df["disaster_event"].str.lower().str.contains(q, na=False, regex=False)
                | df["incident_id"].astype(str).str.lower().str.contains(q, na=False, regex=False)
            )
            mask &= text_mask

        return df[mask]
