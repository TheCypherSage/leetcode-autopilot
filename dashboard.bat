@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Run setup.bat first.
    exit /b 1
)

for /f %%P in ('".venv\Scripts\python.exe" -c "from src.config import load_settings; print(load_settings().dashboard_port)"') do set "PORT=%%P"
if "%PORT%"=="" set "PORT=8501"

echo Stopping any stale LeetCode Autopilot dashboard process on port %PORT%...
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\" | Where-Object { $_.CommandLine -like '*src.cli dashboard*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"

echo Starting LeetCode Autopilot Dashboard at http://127.0.0.1:%PORT%
start /b "" cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:%PORT%"
".venv\Scripts\python.exe" -m src.cli dashboard --port %PORT%
endlocal
