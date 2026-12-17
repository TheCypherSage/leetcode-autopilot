@echo off
setlocal
set "TASK_NAME=LeetCodeAutopilotDaily"

echo Removing scheduled task "%TASK_NAME%"...
schtasks /Delete /TN "%TASK_NAME%" /F
if errorlevel 1 (
    echo [INFO] Scheduled task "%TASK_NAME%" was not found or could not be deleted.
    exit /b 1
)

echo [OK] Scheduled task "%TASK_NAME%" removed.
endlocal
