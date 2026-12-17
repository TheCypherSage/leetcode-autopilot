@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Run setup.bat first.
    exit /b 1
)

echo Opening Chrome for one-time LeetCode login...
".venv\Scripts\python.exe" -m src.cli login
exit /b %errorlevel%
