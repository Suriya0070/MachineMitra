@echo off
REM MachineMitra backend. FIRST TIME: run once while on normal internet Wi-Fi (installs packages).
REM Then join the "MachineMitra" Wi-Fi and double-click this file.
cd /d %~dp0
python -m pip install -r requirements.txt --quiet
start http://localhost:8000
python app.py
pause
