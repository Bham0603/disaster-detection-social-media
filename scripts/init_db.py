"""Initialize and verify the live SQLite database and required workspace directories.

Safe to run repeatedly: creates missing directories and tables, applies
non-destructive schema migrations on existing databases, and runs integrity
checks without overwriting or deleting any existing records.

Usage:
    python scripts/init_db.py
    python scripts/init_db.py --db-path data/live/incidents.db
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.live.database import LiveDatabase


REQUIRED_DIRS = [
    PROJECT_ROOT / "data" / "raw",
    PROJECT_ROOT / "data" / "processed",
    PROJECT_ROOT / "data" / "interim",
    PROJECT_ROOT / "data" / "external",
    PROJECT_ROOT / "data" / "live" / "raw",
    PROJECT_ROOT / "data" / "live" / "normalized",
    PROJECT_ROOT / "logs",
]


def ensure_directories() -> None:
    for directory in REQUIRED_DIRS:
        directory.mkdir(parents=True, exist_ok=True)


def init_live_database(db_path: str | Path) -> dict:
    ensure_directories()
    resolved = Path(db_path)
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved

    db = LiveDatabase(str(resolved))
    try:
        report = db.check_integrity()
        report["db_path"] = str(resolved)
        return report
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialize/migrate live SQLite database.")
    parser.add_argument(
        "--db-path",
        default="data/live/incidents.db",
        help="Path to SQLite database (default: data/live/incidents.db)",
    )
    args = parser.parse_args()

    report = init_live_database(args.db_path)
    print(json.dumps(report, indent=2))
    if not report.get("ok"):
        sys.exit(1)


if __name__ == "__main__":
    main()
