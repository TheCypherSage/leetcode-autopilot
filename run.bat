@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Run setup.bat first.
    exit /b 1
)

set "SOURCE=manual"
if /I "%~1"=="--scheduled" set "SOURCE=scheduled"

".venv\Scripts\python.exe" -m src.cli run --source %SOURCE%
exit /b %errorlevel%
