@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo LeetCode Autopilot (C) - First-Time Setup
echo ============================================

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python 3.11+ was not found in PATH.
    echo Please install Python 3.11+ from https://www.python.org/downloads/
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/4] Creating Python virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        exit /b 1
    )
) else (
    echo [1/4] Virtual environment already exists.
)

echo [2/4] Installing dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Dependency installation failed.
    exit /b 1
)

echo [3/4] Checking browser availability...
if exist "C:\Program Files\Google\Chrome\Application\chrome.exe" (
    echo Local Google Chrome detected.
) else if exist "C:\Program Files (x86)\Google\Chrome\Application\chrome.exe" (
    echo Local Google Chrome detected.
) else (
    echo Local Chrome not found in Program Files; installing Playwright Chromium...
    ".venv\Scripts\python.exe" -m playwright install chromium
)

echo [4/4] Initializing database and .env...
if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo Created .env from .env.example. Remember to add your AI API key!
)
".venv\Scripts\python.exe" -m src.cli init-db
if errorlevel 1 (
    echo [ERROR] Database initialization failed.
    exit /b 1
)

echo.
echo [OK] Setup complete!
echo Next steps:
echo   1. Add your AI API key to .env (or via dashboard.bat -> Settings)
echo   2. Run login.bat once to sign in to LeetCode in Chrome
echo   3. Run dashboard.bat to open the web dashboard
echo   4. Run schedule.bat to enable daily 8:00 AM IST automation
endlocal
