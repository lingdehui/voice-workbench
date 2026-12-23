@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\workbench.ps1" serve
set "taskExitCode=%ERRORLEVEL%"
if not "%taskExitCode%"=="0" pause
exit /b %taskExitCode%
