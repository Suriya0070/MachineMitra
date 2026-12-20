@echo off
REM Run ONCE. Lets phones on the MachineMitra Wi-Fi open the dashboard (opens port 8000 in Windows Firewall).
net session >nul 2>&1
if %errorlevel% neq 0 (
  powershell -Command "Start-Process '%~f0' -Verb RunAs"
  exit /b
)
netsh advfirewall firewall delete rule name="MachineMitra dashboard" >nul 2>&1
netsh advfirewall firewall add rule name="MachineMitra dashboard" dir=in action=allow protocol=TCP localport=8000 profile=any
echo.
echo Done. On the phone: join Wi-Fi MachineMitra, then open the address shown in the run.bat window.
pause
