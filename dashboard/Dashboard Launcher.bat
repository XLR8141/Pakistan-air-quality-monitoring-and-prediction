@echo off
title Pakistan Air Quality Command Center
cd /d "%~dp0"

echo ============================================================
echo   Pakistan Air Quality Command Center - Streamlit Launcher
echo ============================================================
echo.

if not exist "app.py" (
    echo [ERROR] app.py was not found in this folder:
    echo         %~dp0
    echo Please place Launch_Dashboard.bat in the same folder as app.py.
    pause
    exit /b 1
)

if not exist "aq_core.py" (
    echo [ERROR] aq_core.py was not found in this folder:
    echo         %~dp0
    echo Please extract both app.py and aq_core.py into this folder.
    pause
    exit /b 1
)

if not exist "pakistan_10cities_engineered.csv" (
    echo [WARNING] pakistan_10cities_engineered.csv not found in this folder.
    echo           You can still upload the CSV directly in the browser UI.
    echo.
)

set "PY_EXE=E:\Anaconda\python.exe"
if not exist "%PY_EXE%" (
    set "PY_EXE=python"
)

echo Starting Streamlit server using: %PY_EXE%
echo Keep this black window open while using the dashboard.
echo Press Ctrl+C in this window to stop the server.
echo.

"%PY_EXE%" -m streamlit run app.py
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to launch Streamlit. Check that Python and streamlit are installed.
    pause
)