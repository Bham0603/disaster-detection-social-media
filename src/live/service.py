"""Safe process and status management for the independent live ingestion service.

Allows both the CLI and the Streamlit dashboard to start/stop continuous
ingestion, run a single polling cycle without duplicate workers, and query
unified DB/provider/worker status without blocking the UI.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil
import yaml

from src.live.database import LiveDatabase

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "live_ingestion.yaml"
PID_FILE = PROJECT_ROOT / "data" / "live" / "ingestion.pid"
STOP_FILE = PROJECT_ROOT / "data" / "live" / "ingestion.stop"
CYCLE_LOCK_FILE = PROJECT_ROOT / "data" / "live" / "cycle.lock"
LOG_FILE = PROJECT_ROOT / "logs" / "live_ingestion.log"


def load_live_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _is_pid_running_worker(pid: int) -> bool:
    if pid <= 0 or not psutil.pid_exists(pid):
        return False
    try:
        proc = psutil.Process(pid)
        if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
            return False
        cmdline = " ".join(proc.cmdline()).lower()
        return "run_live_ingestion" in cmdline or "python" in cmdline
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def get_running_worker_pid(pid_file: Path = PID_FILE) -> Optional[int]:
    if not pid_file.is_file():
        return None
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
    except (ValueError, OSError):
        return None

    if _is_pid_running_worker(pid):
        return pid

    # Clean stale PID file
    try:
        pid_file.unlink(missing_ok=True)
    except OSError:
        pass
    return None


def start_background_worker(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    providers: Optional[List[str]] = None,
    interval_seconds: Optional[int] = None,
    pid_file: Path = PID_FILE,
    stop_file: Path = STOP_FILE,
    log_file: Path = LOG_FILE,
) -> Dict[str, Any]:
    """Start detached continuous ingestion worker if one is not already running."""
    existing_pid = get_running_worker_pid(pid_file)
    if existing_pid is not None:
        return {
            "started": False,
            "already_running": True,
            "pid": existing_pid,
            "message": f"Ingestion worker is already running (PID {existing_pid}).",
        }

    pid_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    stop_file.unlink(missing_ok=True)

    cfg_resolved = Path(config_path)
    if not cfg_resolved.is_absolute():
        cfg_resolved = PROJECT_ROOT / cfg_resolved

    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "run_live_ingestion.py"),
        "--continuous",
        "--config",
        str(cfg_resolved),
        "--pid-file",
        str(pid_file),
        "--stop-file",
        str(stop_file),
    ]
    if providers:
        cmd.extend(["--providers", ",".join(providers)])
    if interval_seconds is not None:
        cmd.extend(["--interval", str(int(interval_seconds))])

    creationflags = 0
    if os.name == "nt":
        creationflags = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "DETACHED_PROCESS", 0)
        )

    log_handle = open(log_file, "a", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=log_handle,
            stderr=log_handle,
            stdin=subprocess.DEVNULL,
            creationflags=creationflags,
            close_fds=(os.name != "nt"),
        )
    finally:
        log_handle.close()

    pid_file.write_text(str(proc.pid), encoding="utf-8")
    return {
        "started": True,
        "already_running": False,
        "pid": proc.pid,
        "message": f"Started background ingestion worker (PID {proc.pid}).",
    }


def stop_background_worker(
    pid_file: Path = PID_FILE,
    stop_file: Path = STOP_FILE,
    db_path: str | Path = PROJECT_ROOT / "data" / "live" / "incidents.db",
    wait_seconds: float = 5.0,
) -> Dict[str, Any]:
    """Signal running background ingestion worker to stop gracefully."""
    pid = get_running_worker_pid(pid_file)
    if pid is None:
        stop_file.unlink(missing_ok=True)
        if Path(db_path).exists():
            db = LiveDatabase(str(db_path))
            try:
                db.update_service_status("ingestion_worker", status="STOPPED", pid=None)
            finally:
                db.close()
        return {"stopped": False, "message": "Ingestion service is not running."}

    stop_file.parent.mkdir(parents=True, exist_ok=True)
    stop_file.write_text(datetime.now(timezone.utc).isoformat(), encoding="utf-8")

    deadline = time.time() + wait_seconds
    while time.time() < deadline:
        if not _is_pid_running_worker(pid):
            break
        time.sleep(0.25)

    if _is_pid_running_worker(pid):
        try:
            proc = psutil.Process(pid)
            proc.terminate()
            proc.wait(timeout=3.0)
        except (psutil.NoSuchProcess, psutil.TimeoutExpired, psutil.AccessDenied):
            pass

    pid_file.unlink(missing_ok=True)
    stop_file.unlink(missing_ok=True)

    if Path(db_path).exists():
        db = LiveDatabase(str(db_path))
        try:
            db.update_service_status(
                "ingestion_worker",
                status="STOPPED",
                pid=None,
                next_scheduled_poll=None,
            )
        finally:
            db.close()

    return {"stopped": True, "pid": pid, "message": f"Stopped ingestion worker (PID {pid})."}


def run_single_cycle(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    providers: Optional[List[str]] = None,
    lock_file: Path = CYCLE_LOCK_FILE,
) -> Dict[str, Any]:
    """Run one ingestion cycle synchronously with a lock to prevent overlapping cycles."""
    from src.live.poller import LivePoller

    lock_file.parent.mkdir(parents=True, exist_ok=True)
    if lock_file.exists():
        age = time.time() - lock_file.stat().st_mtime
        if age < 120:
            return {
                "ran": False,
                "message": "Another ingestion cycle is currently in progress.",
                "metrics": {},
            }

    lock_file.write_text(str(os.getpid()), encoding="utf-8")
    try:
        config = load_live_config(config_path)
        poller = LivePoller(config, providers_override=providers)
        try:
            metrics = poller.run_cycle()
            return {"ran": True, "message": "Ingestion cycle completed.", "metrics": metrics}
        finally:
            poller.db.close()
    finally:
        lock_file.unlink(missing_ok=True)


def get_ingestion_status(
    db_path: str | Path = PROJECT_ROOT / "data" / "live" / "incidents.db",
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    pid_file: Path = PID_FILE,
) -> Dict[str, Any]:
    """Inspect DB availability, counts, worker state, provider states, and recent logs."""
    resolved_db = Path(db_path)
    if not resolved_db.is_absolute():
        resolved_db = PROJECT_ROOT / resolved_db

    config = load_live_config(config_path)
    configured_providers = config.get("provider", {}).get("enabled") or [
        config.get("provider", {}).get("default", "bluesky")
    ]
    worker_pid = get_running_worker_pid(pid_file)

    status: Dict[str, Any] = {
        "db_path": str(resolved_db),
        "db_exists": resolved_db.is_file(),
        "db_connected": False,
        "db_error": None,
        "schema_ready": False,
        "table_counts": {},
        "worker_running": worker_pid is not None,
        "worker_pid": worker_pid,
        "worker_status": "RUNNING" if worker_pid is not None else "STOPPED",
        "last_successful_poll": None,
        "next_scheduled_poll": None,
        "configured_providers": configured_providers,
        "providers": {},
        "recent_logs": [],
        "totals": {
            "posts_fetched": 0,
            "posts_processed": 0,
            "incidents_created": 0,
            "duplicates_ignored": 0,
            "errors": 0,
        },
    }

    if not resolved_db.is_file():
        return status

    try:
        conn = sqlite3.connect(str(resolved_db), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            status["db_connected"] = True
            required = {"incidents", "source_posts", "ingestion_logs"}
            status["schema_ready"] = required.issubset(tables)

            for t in ("incidents", "posts", "source_posts", "ingestion_logs"):
                if t in tables:
                    cnt = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                    status["table_counts"][t] = int(cnt)

            if "service_status" in tables:
                svc_rows = conn.execute("SELECT * FROM service_status").fetchall()
                for row in svc_rows:
                    row_dict = dict(row)
                    key = row_dict["service_key"]
                    if key == "ingestion_worker":
                        # Cross-check against live OS PID so crashed process doesn't appear RUNNING
                        if worker_pid is not None:
                            status["worker_status"] = row_dict.get("status") or "RUNNING"
                        else:
                            status["worker_status"] = "STOPPED"
                        status["last_successful_poll"] = row_dict.get("last_successful_poll")
                        status["next_scheduled_poll"] = row_dict.get("next_scheduled_poll")
                    elif key.startswith("provider:"):
                        pname = key.split(":", 1)[1]
                        status["providers"][pname] = row_dict

            if "ingestion_logs" in tables:
                log_rows = conn.execute(
                    "SELECT * FROM ingestion_logs ORDER BY started_at DESC LIMIT 20"
                ).fetchall()
                status["recent_logs"] = [dict(r) for r in log_rows]

                agg = conn.execute(
                    """
                    SELECT
                        COALESCE(SUM(posts_fetched), 0) AS posts_fetched,
                        COALESCE(SUM(posts_processed), 0) AS posts_processed,
                        COALESCE(SUM(incidents_created), 0) AS incidents_created,
                        COALESCE(SUM(duplicates_ignored), 0) AS duplicates_ignored,
                        COALESCE(SUM(errors), 0) AS errors,
                        MAX(CASE WHEN status IN ('SUCCESS', 'PARTIAL') THEN completed_at END) AS last_poll
                    FROM ingestion_logs
                    """
                ).fetchone()
                if agg:
                    status["totals"] = {
                        "posts_fetched": int(agg["posts_fetched"]),
                        "posts_processed": int(agg["posts_processed"]),
                        "incidents_created": int(agg["incidents_created"]),
                        "duplicates_ignored": int(agg["duplicates_ignored"]),
                        "errors": int(agg["errors"]),
                    }
                    if not status["last_successful_poll"] and agg["last_poll"]:
                        status["last_successful_poll"] = agg["last_poll"]
        finally:
            conn.close()
    except Exception as exc:
        status["db_error"] = str(exc)

    return status
