@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\deploy.ps1" %*
set "taskExitCode=%ERRORLEVEL%"
if not "%taskExitCode%"=="0" echo Setup failed. Read the error above and retry.
pause
exit /b %taskExitCode%
