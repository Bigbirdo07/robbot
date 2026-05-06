@echo off
REM Robbot launcher -- Windows.
setlocal

cd /d "%~dp0"

if not exist ".venv" (
    echo ERROR: virtual environment not found.
    echo        Run setup.bat first.
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat
echo Starting Robbot -- your browser will open shortly...
streamlit run app.py %*
