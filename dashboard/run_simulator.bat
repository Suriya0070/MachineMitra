@echo off
REM TEST ONLY: SIMULATED data in a separate database. Never show this as real results.
cd /d %~dp0
python -m pip install -r requirements.txt --quiet
start http://localhost:8000
python app.py --sim
pause
