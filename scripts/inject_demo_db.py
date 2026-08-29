import sqlite3
import os
from datetime import datetime

def inject_demo():
    db_path = "data/live/incidents.db"
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS incidents (
                    incident_id TEXT PRIMARY KEY,
                    representative_text TEXT,
                    primary_location TEXT,
                    severity_level TEXT,
                    urgency_level TEXT,
                    confidence REAL,
                    post_count INTEGER,
                    humanitarian_category TEXT,
                    disaster_event TEXT,
                    first_seen_at TEXT,
                    last_activity_at TEXT,
                    status TEXT,
                    latitude REAL,
                    longitude REAL,
                    country TEXT,
                    region TEXT,
                    locations_ranked TEXT,
                    embedding BLOB
                 )""")
                 
    now = datetime.utcnow().isoformat()
    incidents = [
        ("inc_1", "LIVE DEMO: Huge flooding in downtown Mumbai right now.", "Mumbai, Maharashtra, India", "high", "emergency", 0.95, 12, "infrastructure_and_utility_damage", "floods", now, now, "ACTIVE", 19.0760, 72.8777, "IN", "Maharashtra", '[{"location_normalized": "mumbai", "latitude": 19.0760, "longitude": 72.8777, "support": 1.0}]', None),
        ("inc_2", "LIVE DEMO: Just felt a massive earthquake in Tokyo.", "Tokyo, Japan", "high", "emergency", 0.92, 45, "infrastructure_and_utility_damage", "earthquake", now, now, "ACTIVE", 35.6895, 139.6917, "JP", "Tokyo", '[{"location_normalized": "tokyo", "latitude": 35.6895, "longitude": 139.6917, "support": 1.0}]', None),
        ("inc_3", "LIVE DEMO: Forest fire spreading near Los Angeles.", "Los Angeles, CA", "moderate", "important", 0.88, 8, "not_humanitarian", "wildfire", now, now, "ACTIVE", 34.0522, -118.2437, "US", "California", '[{"location_normalized": "los angeles", "latitude": 34.0522, "longitude": -118.2437, "support": 1.0}]', None),
        ("inc_4", "LIVE DEMO: Earthquake damage reported in Kathmandu.", "Kathmandu", "high", "emergency", 0.90, 15, "infrastructure_and_utility_damage", "earthquake", now, now, "ACTIVE", 27.70169, 85.3206, "NP", "Bagmati", '[{"location_normalized": "kathmandu", "latitude": 27.70169, "longitude": 85.3206, "support": 1.0}]', None)
    ]
    
    c.executemany("""
        INSERT OR REPLACE INTO incidents (incident_id, representative_text, primary_location, severity_level, urgency_level, confidence, post_count, humanitarian_category, disaster_event, first_seen_at, last_activity_at, status, latitude, longitude, country, region, locations_ranked, embedding)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, incidents)
    
    conn.commit()
    conn.close()
    print("Demo incidents injected successfully.")

if __name__ == "__main__":
    inject_demo()
