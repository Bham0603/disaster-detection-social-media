from __future__ import annotations

import logging
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from app.services.incident_contract import (
    empty_incident_dataframe,
    normalize_incident_dataframe,
)
from src.live.service import get_ingestion_status

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_path(db_path: str | Path) -> Path:
    p = Path(db_path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_live_incidents(db_path: str | Path = "data/live/incidents.db") -> pd.DataFrame:
    """Load ACTIVE/QUIET incidents from the live SQLite database."""
    resolved = _resolve_path(db_path) if not os.path.exists(db_path) else Path(db_path)
    if not resolved.exists():
        return empty_incident_dataframe()

    try:
        conn = sqlite3.connect(str(resolved), timeout=15.0)
        try:
            tables = pd.read_sql_query(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'incidents'",
                conn,
            )
            if tables.empty:
                return empty_incident_dataframe()
            raw_incidents = pd.read_sql_query(
                "SELECT * FROM incidents ORDER BY COALESCE(updated_at, last_activity_at, first_seen_at) DESC",
                conn,
            )
        finally:
            conn.close()

        if "status" in raw_incidents.columns:
            active_statuses = raw_incidents["status"].astype("string").str.upper()
            raw_incidents = raw_incidents.loc[active_statuses.isin({"ACTIVE", "QUIET"})]

        return normalize_incident_dataframe(raw_incidents)
    except Exception as e:
        logger.warning("Error loading live incidents from %s: %s", resolved, e)
        return empty_incident_dataframe()


def load_live_incident_posts(
    incident_id: str, db_path: str | Path = "data/live/incidents.db"
) -> List[Dict[str, Any]]:
    """Fetch source_posts linked to a given incident for the details explorer."""
    resolved = _resolve_path(db_path) if not os.path.exists(db_path) else Path(db_path)
    if not resolved.exists() or not incident_id:
        return []

    try:
        conn = sqlite3.connect(str(resolved), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            has_sp = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='source_posts'"
            ).fetchone()
            if not has_sp:
                return []
            rows = conn.execute(
                """
                SELECT post_id, provider, external_post_id, text, post_url, author, published_at, collected_at
                FROM source_posts
                WHERE incident_id = ?
                ORDER BY published_at DESC
                LIMIT 25
                """,
                (incident_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()
    except Exception as e:
        logger.warning("Error loading posts for incident %s: %s", incident_id, e)
        return []


def inspect_live_source(
    db_path: str | Path = "data/live/incidents.db",
    config_path: str | Path = "configs/live_ingestion.yaml",
) -> Dict[str, Any]:
    """Return structured diagnostics separating DB state, provider state, and worker state."""
    resolved = _resolve_path(db_path) if not os.path.exists(db_path) else Path(db_path)
    status = get_ingestion_status(db_path=resolved, config_path=config_path)

    total_incidents = status.get("table_counts", {}).get("incidents", 0)
    status["total_incidents_in_db"] = total_incidents

    disconnected = [
        pname
        for pname, pinfo in status.get("providers", {}).items()
        if str(pinfo.get("status", "")).upper() in {"DISCONNECTED", "ERROR", "UNCONFIGURED"}
    ]
    status["disconnected_providers"] = disconnected

    if not status["db_exists"]:
        status["state_code"] = "DB_MISSING"
        status["headline"] = "Live database has not been initialized."
    elif not status["db_connected"] or status.get("db_error"):
        status["state_code"] = "DB_ERROR"
        status["headline"] = f"Database connection failed: {status.get('db_error')}"
    elif not status["schema_ready"]:
        status["state_code"] = "SCHEMA_INCOMPLETE"
        status["headline"] = "Live database exists but required schema tables are missing."
    elif total_incidents == 0:
        status["state_code"] = "DB_EMPTY"
        status["headline"] = "Database connected. No incidents collected yet."
    elif status["worker_running"]:
        status["state_code"] = "LIVE_ACTIVE"
        status["headline"] = "Live monitoring active. Showing collected incidents."
    else:
        status["state_code"] = "LIVE_DATA_WORKER_STOPPED"
        status["headline"] = "Database connected. Showing collected incidents (ingestion service is stopped)."

    return status
