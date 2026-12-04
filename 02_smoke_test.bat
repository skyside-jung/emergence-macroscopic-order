@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto fail
.venv\Scripts\python.exe selftest.py
if errorlevel 1 goto fail
.venv\Scripts\python.exe run_all.py --profile smoke
if errorlevel 1 goto fail
.venv\Scripts\python.exe audit_codes.py results\smoke
if errorlevel 1 goto fail
.venv\Scripts\python.exe export_results.py results\smoke --verify-only
if errorlevel 1 goto fail
echo Smoke test completed. Not research evidence.
pause
exit /b 0
:fail
echo Test failed. Run installation first or send the error log.
pause
exit /b 1
