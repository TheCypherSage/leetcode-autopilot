"""Windows desktop notifications without external binary dependencies."""

from __future__ import annotations

import logging
import os
import subprocess

logger = logging.getLogger("leetcode_autopilot.notify")


def send_windows_notification(title: str, message: str, level: str = "info") -> bool:
    """Display a Windows desktop balloon/toast notification safely."""
    if os.name != "nt":
        logger.info("Notification [%s]: %s - %s", level, title, message)
        return False

    safe_title = title.replace("'", "''").replace("\n", " ")[:100]
    safe_msg = message.replace("'", "''").replace("\n", " ")[:240]
    icon = {
        "error": "Error",
        "warning": "Warning",
        "info": "Info",
    }.get(level, "Info")

    ps_script = f"""
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$notify = New-Object System.Windows.Forms.NotifyIcon
$notify.Icon = [System.Drawing.SystemIcons]::Information
$notify.BalloonTipIcon = '{icon}'
$notify.BalloonTipTitle = '{safe_title}'
$notify.BalloonTipText = '{safe_msg}'
$notify.Visible = $true
$notify.ShowBalloonTip(7000)
Start-Sleep -Milliseconds 1500
$notify.Dispose()
"""
    try:
        subprocess.Popen(
            ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return True
    except Exception as exc:
        logger.warning("Failed to dispatch Windows notification: %s", exc)
        return False
