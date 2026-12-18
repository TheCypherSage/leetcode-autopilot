
@echo off
setlocal
cd /d "%~dp0"

set "TASK_NAME=LeetCodeAutopilotDaily"
set "PROJECT_DIR=%~dp0"
if "%PROJECT_DIR:~-1%"=="\" set "PROJECT_DIR=%PROJECT_DIR:~0,-1%"
set "RUN_BAT=%PROJECT_DIR%\run.bat"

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
echo Daily trigger     : 05:30 PM IST (local clock: %LOCAL_TIME%)
echo Startup trigger   : At Log On for %USERDOMAIN%\%USERNAME% (once-per-day SQLite guard)
echo Command           : "%RUN_BAT%" --scheduled

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$taskName = '%TASK_NAME%';" ^
  "$projDir = '%PROJECT_DIR%';" ^
  "$runBat = '%RUN_BAT%';" ^
  "$userId = if ($env:USERDOMAIN) { \"$env:USERDOMAIN\$env:USERNAME\" } else { $env:USERNAME };" ^
  "$tDaily = New-ScheduledTaskTrigger -Daily -At '%LOCAL_TIME%';" ^
  "$tLogon = New-ScheduledTaskTrigger -AtLogOn -User $userId;" ^
  "$action = New-ScheduledTaskAction -Execute 'cmd.exe' -Argument ('/c \"\"' + $runBat + '\" --scheduled\"') -WorkingDirectory $projDir;" ^
  "$principal = New-ScheduledTaskPrincipal -UserId $userId -LogonType Interactive -RunLevel Limited;" ^
  "$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 2);" ^
  "Register-ScheduledTask -TaskName $taskName -Trigger @($tDaily, $tLogon) -Action $action -Principal $principal -Settings $settings -Description 'LeetCode Autopilot adaptive daily & once-per-day startup runner (protected by SQLite daily_execution_log).' -Force | Out-Null"

if errorlevel 1 (
    echo [ERROR] Failed to register scheduled task.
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
echo [SUCCESS] Scheduled task "%TASK_NAME%" updated!
echo Triggers          : Daily 05:30 PM IST + At Log On (%USERDOMAIN%\%USERNAME%)
echo StartWhenAvailable: Enabled
echo MultipleInstances : IgnoreNew
echo WorkingDirectory  : %PROJECT_DIR%
echo.
echo To inspect:
echo schtasks /Query /TN "%TASK_NAME%" /V /FO LIST
echo.
echo To remove:
echo remove_schedule.bat
echo.
pause
endlocal
