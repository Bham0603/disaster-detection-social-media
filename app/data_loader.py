from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd
import streamlit as st

from app.services.incident_contract import normalize_incident_dataframe
from app.services.incident_provider import IncidentProvider, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@st.cache_resource
def get_cached_provider(path_key: str = "incident_data") -> IncidentProvider:
    return IncidentProvider(path_key=path_key)


@st.cache_data(ttl=120)
def load_all_incidents(path_key: str = "incident_data") -> pd.DataFrame:
    provider = get_cached_provider(path_key)
    return normalize_incident_dataframe(provider.get_incidents())


def has_historical_dataset() -> bool:
    cfg = load_config()
    rel = cfg.get("paths", {}).get("historical_data", "outputs/historical_incidents.csv")
    path = Path(rel) if Path(rel).is_absolute() else PROJECT_ROOT / rel
    return path.is_file()


def get_filtered_incidents(filters: Dict[str, Any], path_key: str = "incident_data") -> pd.DataFrame:
    provider = get_cached_provider(path_key)
    return normalize_incident_dataframe(provider.search_incidents(filters))
