@echo off
setlocal
cd /d "%~dp0"

echo ==============================================================
echo   CURVE GUARD - AI Blind-Curve Safety PoC (CoERS 2027)
echo ==============================================================

if not exist ".venv\Scripts\python.exe" (
    echo [SETUP] Creating Python virtual environment in .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Python 3.10+ is required on PATH.
        pause
        exit /b 1
    )
    echo [SETUP] Installing dependencies from requirements.txt ...
    ".venv\Scripts\pip.exe" install -r requirements.txt
)

".venv\Scripts\python.exe" run_demo.py
pause
