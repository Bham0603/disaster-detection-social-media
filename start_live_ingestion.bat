@echo off
cd /d "%~dp0"
python scripts\init_db.py
if errorlevel 1 (
    echo Database initialization failed.
    pause
    exit /b 1
)
python scripts\run_live_ingestion.py --continuous
if errorlevel 1 (
    echo.
    echo Live ingestion service exited with an error. Check logs\live_ingestion.log
    pause
)
