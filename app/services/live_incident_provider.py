import sqlite3
import pandas as pd
import os
import yaml
from datetime import datetime

def load_live_incidents(db_path="data/live/incidents.db"):
    if not os.path.exists(db_path):
        return pd.DataFrame()
        
    try:
        # Load from SQLite
        conn = sqlite3.connect(db_path)
        query = "SELECT * FROM incidents WHERE status = 'ACTIVE' OR status = 'QUIET'"
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        if df.empty:
            return pd.DataFrame()
            
        # Ensure columns exist in case of older sqlite DBs before migration
        for col in ['latitude', 'longitude', 'country', 'region']:
            if col not in df.columns:
                df[col] = None
                
        df['state'] = df['region'] # Map region to state for the dashboard map
        df['representative_post'] = df['representative_text'] # map column name
        
        return df
    except Exception as e:
        print(f"Error loading live incidents: {e}")
        return pd.DataFrame()
