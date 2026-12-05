"""Optional demo SQLite fixture generator.

IMPORTANT: Writes to `data/demo/demo_incidents.db` by default so the live
production database (`data/live/incidents.db`) is never polluted with
fabricated demo incidents.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.live.database import LiveDatabase


def inject_demo(db_path: str = "data/demo/demo_incidents.db") -> None:
    if Path(db_path).as_posix().endswith("data/live/incidents.db"):
        raise ValueError(
            "Refusing to inject fabricated demo records into data/live/incidents.db."
        )

    db = LiveDatabase(db_path)
    now = datetime.now(timezone.utc).isoformat()
    incidents = [
        {
            "incident_id": "DEMO-LIVE-001",
            "title": "DEMO SAMPLE: Waterlogging reported in Mumbai",
            "representative_text": "DEMO SAMPLE: Heavy rainfall has caused waterlogging in low-lying areas.",
            "primary_location": "Mumbai",
            "city": "Mumbai",
            "country": "India",
            "region": "Maharashtra",
            "latitude": 19.0760,
            "longitude": 72.8777,
            "severity_score": 78.0,
            "severity_level": "high",
            "urgency_score": 82.0,
            "urgency_level": "emergency",
            "confidence": 0.92,
            "post_count": 12,
            "humanitarian_category": "infrastructure_and_utilities_damage",
            "disaster_event": "flood",
            "disaster_type": "flood",
            "source": "demo_fixture",
            "verification_status": "DEMO",
            "first_seen_at": now,
            "last_activity_at": now,
            "status": "DEMO",
            "locations_ranked": [{"location_normalized": "mumbai", "latitude": 19.0760, "longitude": 72.8777}],
        },
        {
            "incident_id": "DEMO-LIVE-002",
            "title": "DEMO SAMPLE: Seismic shaking felt in Tokyo",
            "representative_text": "DEMO SAMPLE: Residents reported moderate shaking in Tokyo.",
            "primary_location": "Tokyo",
            "city": "Tokyo",
            "country": "Japan",
            "region": "Tokyo",
            "latitude": 35.6895,
            "longitude": 139.6917,
            "severity_score": 72.0,
            "severity_level": "high",
            "urgency_score": 75.0,
            "urgency_level": "emergency",
            "confidence": 0.90,
            "post_count": 20,
            "humanitarian_category": "caution_and_advice",
            "disaster_event": "earthquake",
            "disaster_type": "earthquake",
            "source": "demo_fixture",
            "verification_status": "DEMO",
            "first_seen_at": now,
            "last_activity_at": now,
            "status": "DEMO",
            "locations_ranked": [{"location_normalized": "tokyo", "latitude": 35.6895, "longitude": 139.6917}],
        },
    ]

    try:
        for inc in incidents:
            existing = db.execute_query(
                "SELECT incident_id FROM incidents WHERE incident_id = ?",
                (inc["incident_id"],),
            )
            if existing:
                db.update_incident(inc)
            else:
                db.insert_incident(inc)
        print(f"Demo fixture incidents written to {db_path}")
    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create isolated demo SQLite fixture.")
    parser.add_argument("--db-path", default="data/demo/demo_incidents.db")
    args = parser.parse_args()
    inject_demo(args.db_path)
