
@echo off
setlocal
cd /d "%~dp0"

set "TASK_NAME=LeetCodeAutopilotDaily"
set "PROJECT_DIR=%~dp0"
set "RUN_BAT=%PROJECT_DIR%run.bat"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Run setup.bat first.
    pause
    exit /b 1
)

for /f %%T in ('powershell -NoProfile -Command "$ist=[System.TimeZoneInfo]::FindSystemTimeZoneById('India Standard Time'); $nowIst=[System.TimeZoneInfo]::ConvertTimeFromUtc([DateTime]::UtcNow, $ist); $targetIst=[System.DateTime]::SpecifyKind((Get-Date -Year $nowIst.Year -Month $nowIst.Month -Day $nowIst.Day -Hour 17 -Minute 30 -Second 0), [DateTimeKind]::Unspecified); $targetLocal=[System.TimeZoneInfo]::ConvertTime($targetIst, $ist, [System.TimeZoneInfo]::Local); $targetLocal.ToString('HH:mm', [System.Globalization.CultureInfo]::InvariantCulture)"') do set "LOCAL_TIME=%%T"

if "%LOCAL_TIME%"=="" (
    echo [ERROR] Could not calculate the scheduled time.
    pause
    exit /b 1
)

echo Registering Windows Task Scheduler job "%TASK_NAME%"...
echo Project directory : %PROJECT_DIR%
echo Target schedule   : 05:30 PM IST (local clock: %LOCAL_TIME%)
echo Command           : "%RUN_BAT%" --scheduled

schtasks /Create /TN "%TASK_NAME%" /TR "cmd.exe /c \"\"%RUN_BAT%\" --scheduled\"" /SC DAILY /ST %LOCAL_TIME% /F

if errorlevel 1 (
    echo [ERROR] Failed to create scheduled task.
    pause
    exit /b 1
)

schtasks /Query /TN "%TASK_NAME%" >nul 2>nul

if errorlevel 1 (
    echo [ERROR] Scheduled task was not registered.
    pause
    exit /b 1
)

echo.
echo [SUCCESS] Scheduled task "%TASK_NAME%" created!
echo Daily execution: 05:30 PM IST
echo.
echo To inspect:
echo schtasks /Query /TN "%TASK_NAME%" /V /FO LIST
echo.
echo To remove:
echo remove_schedule.bat
echo.
pause
endlocal
