@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto fail
echo Profile: full. Read Final_Experiment_Protocol.md and run benchmark first.
echo Existing completed cells will be reused if configuration and code are unchanged.
set /p ANSWER=Type YES to start or resume full: 
if /I not "%ANSWER%"=="YES" exit /b 0
.venv\Scripts\python.exe run_all.py --profile full
if errorlevel 1 goto fail
echo Requested modules completed. Check results\full\status.json.
pause
exit /b 0
:fail
echo Execution interrupted or failed. See the message and status.json. Re-run to resume.
pause
exit /b 1
