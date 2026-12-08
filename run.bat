@echo off
REM Robbot launcher -- Windows.
setlocal

cd /d "%~dp0"

if "%ROBBOT_HOME%"=="" set "ROBBOT_HOME=%USERPROFILE%\robbot"
if not exist "%ROBBOT_HOME%" mkdir "%ROBBOT_HOME%"
if not exist "%ROBBOT_HOME%\credentials" mkdir "%ROBBOT_HOME%\credentials"
if not exist "%ROBBOT_HOME%\reports" mkdir "%ROBBOT_HOME%\reports"
if not exist "%ROBBOT_HOME%\samples" mkdir "%ROBBOT_HOME%\samples"

if not exist ".venv" (
    echo ERROR: virtual environment not found.
    echo        Run setup.bat first.
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat
echo Starting Robbot -- your browser will open shortly...
streamlit run app.py %*
