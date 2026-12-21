@echo off
title AI Forensic Lab - Launcher

:: Auto-elevate to Administrator (required for Procmon & Dumpcap)
net session >nul 2>&1
if %errorlevel% neq 0 (
    echo Requesting Administrator privileges...
    powershell -Command "Start-Process -FilePath '%~f0' -Verb RunAs"
    exit /b
)

:: Switch to the folder where this .bat file is located
cd /d "%~dp0"

:: Activate virtual environment if present
if exist "venv\Scripts\activate.bat" (
    call "venv\Scripts\activate.bat"
) else if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
)

echo Starting AI Forensic Lab...
python -m streamlit run app.py --server.port 8501 --server.headless false

pause