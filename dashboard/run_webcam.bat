@echo off
REM Same as run.bat, but uses the LAPTOP'S OWN WEBCAM as the safety camera (backup if the ESP32-CAM fails).
cd /d %~dp0
start http://localhost:8000
python app.py --webcam
pause
