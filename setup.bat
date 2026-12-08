@echo off
REM Robbot setup -- Windows.
REM Double-click or run from cmd: setup.bat
setlocal

cd /d "%~dp0"

if "%ROBBOT_HOME%"=="" set "ROBBOT_HOME=%USERPROFILE%\robbot"
echo Using ROBBOT_HOME=%ROBBOT_HOME%

REM Find Python
where python >nul 2>nul
if %ERRORLEVEL% neq 0 (
    where py >nul 2>nul
    if %ERRORLEVEL% neq 0 (
        echo ERROR: Python is not installed.
        echo        Install Python 3.10+ from https://www.python.org/downloads/
        echo        ^(check "Add Python to PATH" during install^)
        pause
        exit /b 1
    )
    set PY=py -3
) else (
    set PY=python
)

echo Using %PY%
%PY% --version

REM Build venv
if not exist ".venv" (
    echo Creating virtual environment in .venv ...
    %PY% -m venv .venv
)

call .venv\Scripts\activate.bat

echo Upgrading pip ...
python -m pip install --upgrade pip --quiet

echo Installing dependencies (this may take a few minutes the first time) ...
python -m pip install -r requirements.txt
if %ERRORLEVEL% neq 0 (
    echo ERROR: Dependency install failed.
    pause
    exit /b 1
)

if not exist "%ROBBOT_HOME%" mkdir "%ROBBOT_HOME%"
if not exist "%ROBBOT_HOME%\credentials" mkdir "%ROBBOT_HOME%\credentials"
if not exist "%ROBBOT_HOME%\reports" mkdir "%ROBBOT_HOME%\reports"
if not exist "%ROBBOT_HOME%\samples" mkdir "%ROBBOT_HOME%\samples"

echo.
echo ----------------------------------------
echo   Robbot setup complete!
echo ----------------------------------------
echo Next steps:
echo   1. Drop your shared Google service-account JSON into:
echo        %ROBBOT_HOME%\credentials\credentials.json
echo   2. Launch the app:
echo        run.bat
echo.
pause
