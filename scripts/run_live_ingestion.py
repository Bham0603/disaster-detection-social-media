"""Independent CLI entrypoint for the live disaster ingestion service.

Supports:
- One-time ingestion cycle (`--once`)
- Continuous background/foreground polling (`--continuous`)
- Provider selection (`--providers usgs,gdacs,bluesky`)
- Configurable polling interval (`--interval 60`)
- Safe PID and stop-file handling for graceful shutdown
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.live.poller import LivePoller


def configure_logging(log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_file, encoding="utf-8"),
    ]
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Disaster Ingestion Service")
    parser.add_argument("--once", action="store_true", help="Run one polling cycle and exit")
    parser.add_argument("--continuous", action="store_true", help="Run polling loop continuously")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/live_ingestion.yaml",
        help="Path to live ingestion YAML config",
    )
    parser.add_argument(
        "--providers",
        type=str,
        default=None,
        help="Comma-separated list of providers (e.g. usgs,gdacs,bluesky)",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=None,
        help="Polling interval in seconds (overrides config)",
    )
    parser.add_argument(
        "--pid-file",
        type=str,
        default="data/live/ingestion.pid",
        help="PID file path for continuous mode",
    )
    parser.add_argument(
        "--stop-file",
        type=str,
        default="data/live/ingestion.stop",
        help="Stop-signal file path for graceful shutdown",
    )
    args = parser.parse_args()

    if not args.once and not args.continuous:
        parser.error("Must specify --once or --continuous")

    configure_logging(PROJECT_ROOT / "logs" / "live_ingestion.log")

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    providers_list = (
        [p.strip() for p in args.providers.split(",") if p.strip()]
        if args.providers
        else None
    )

    stop_file = Path(args.stop_file)
    if not stop_file.is_absolute():
        stop_file = PROJECT_ROOT / stop_file
    pid_file = Path(args.pid_file)
    if not pid_file.is_absolute():
        pid_file = PROJECT_ROOT / pid_file

    poller = LivePoller(config, providers_override=providers_list, stop_file=stop_file)

    try:
        if args.once:
            metrics = poller.run_cycle()
            print(f"Cycle completed. Metrics: {metrics}")
        elif args.continuous:
            pid_file.parent.mkdir(parents=True, exist_ok=True)
            pid_file.write_text(str(os.getpid()), encoding="utf-8")
            try:
                poller.run_continuous(interval_override=args.interval)
            finally:
                pid_file.unlink(missing_ok=True)
                stop_file.unlink(missing_ok=True)
    finally:
        poller.db.close()


if __name__ == "__main__":
    main()
