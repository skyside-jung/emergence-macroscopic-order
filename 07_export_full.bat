@echo off
setlocal
cd /d "%~dp0"
.venv\Scripts\python.exe export_results.py results\full --summary-only
if errorlevel 1 echo Export failed. Check results folder and manifest.
pause
