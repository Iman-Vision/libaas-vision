@echo off
REM Libaas Vision: opens the app in your browser.
REM (To set up, train and evaluate everything instead, run: python -m src.run_all)
cd /d "%~dp0"
where python >nul 2>nul || (echo Python is not installed. Get it from python.org & pause & exit /b 1)
python -c "import gradio, torch, cv2" 2>nul || python -m pip install -r requirements.txt
echo Starting Libaas Vision... the browser opens in a few seconds. Close this window to stop.
python -m app.app --open
pause
