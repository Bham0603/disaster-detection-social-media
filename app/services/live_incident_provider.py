import sqlite3
import pandas as pd
import os
import logging

from app.services.incident_contract import (
    empty_incident_dataframe,
    normalize_incident_dataframe,
)


logger = logging.getLogger(__name__)

def load_live_incidents(db_path="data/live/incidents.db"):
    if not os.path.exists(db_path):
        return empty_incident_dataframe()

    try:
        with sqlite3.connect(db_path) as conn:
            tables = pd.read_sql_query(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'incidents'",
                conn,
            )
            if tables.empty:
                return empty_incident_dataframe()
            raw_incidents = pd.read_sql_query("SELECT * FROM incidents", conn)

        # Older databases should still obey the live dashboard's active/quiet
        # view when they contain a status column.  If they predate that column,
        # retain the available records rather than failing the dashboard.
        if "status" in raw_incidents.columns:
            active_statuses = raw_incidents["status"].astype("string").str.upper()
            raw_incidents = raw_incidents.loc[active_statuses.isin({"ACTIVE", "QUIET"})]

        return normalize_incident_dataframe(raw_incidents)
    except Exception as e:
        logger.warning("Error loading live incidents from %s: %s", db_path, e)
        return empty_incident_dataframe()
