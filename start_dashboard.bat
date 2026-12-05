@echo off
cd /d "%~dp0"
python scripts\init_db.py
if errorlevel 1 (
    echo.
    echo Database initialization failed. Verify Python dependencies are installed:
    echo python -m pip install -r requirements.txt
    pause
    exit /b 1
)
python -m streamlit run dashboard.py
if errorlevel 1 (
    echo.
    echo Dashboard could not start. First install dependencies:
    echo python -m pip install -r dashboard-requirements.txt
    pause
)
