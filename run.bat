@echo off
REM Libaas Vision: sets up, trains and evaluates whatever is missing, then opens the app.
cd /d "%~dp0"
where python >nul 2>nul || (echo Python is not installed. Get it from python.org & pause & exit /b 1)
python -m src.run_all %*
pause
