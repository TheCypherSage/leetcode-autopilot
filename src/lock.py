"""Single-instance process lock and graceful stop signaling."""

from __future__ import annotations

import json
import os
import subprocess
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator

from src.config import (
    BROWSER_PROFILE_DIR,
    LOCK_FILE,
    RESUME_FLAG_FILE,
    STOP_FLAG_FILE,
    ensure_directories,
)
from src.db import is_pid_alive


class RunLockError(RuntimeError):
    """Raised when an overlapping run or conflicting Chrome profile lock is detected."""


def read_lock_info(lock_path: Path | None = None) -> dict | None:
    path = lock_path or LOCK_FILE
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        pid = int(data.get("pid", 0))
        if is_pid_alive(pid):
            return data
        # Clean up stale lock from a crashed process
        path.unlink(missing_ok=True)
        return None
    except Exception:
        path.unlink(missing_ok=True)
        return None


def is_run_active(lock_path: Path | None = None) -> bool:
    return read_lock_info(lock_path) is not None


def is_profile_chrome_running(profile_dir: Path | None = None) -> bool:
    """Detect whether a Chrome process is currently running with the specified profile directory."""
    target_dir = (profile_dir or BROWSER_PROFILE_DIR).resolve()
    is_default_profile = target_dir == BROWSER_PROFILE_DIR.resolve()
    profile_str = str(target_dir).lower()
    if os.name == "nt":
        try:
            ps_cmd = (
                "Get-CimInstance Win32_Process -Filter \"Name = 'chrome.exe'\" | "
                "Select-Object -ExpandProperty CommandLine"
            )
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True,
                text=True,
                timeout=8,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    low = line.lower()
                    if profile_str in low or (is_default_profile and "data\\browser_profile" in low):
                        return True
        except Exception:
            pass
    # Fallback check for Chromium SingletonLock if present
    singleton_lock = target_dir / "SingletonLock"
    return singleton_lock.exists() and profile_str != ""


@contextmanager
def acquire_run_lock(mode: str = "run", lock_path: Path | None = None) -> Iterator[None]:
    """Acquire exclusive run lock to prevent overlapping automated/manual runs."""
    ensure_directories()
    path = lock_path or LOCK_FILE
    existing = read_lock_info(path)
    if existing:
        raise RunLockError(
            f"Another LeetCode Autopilot task ({existing.get('mode', 'run')}) is already running "
            f"(PID {existing.get('pid')}, started {existing.get('started_at')})."
        )

    payload = {
        "pid": os.getpid(),
        "mode": mode,
        "started_at": datetime.now().isoformat(timespec="seconds"),
    }
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
    except FileExistsError:
        existing = read_lock_info(path)
        if existing:
            raise RunLockError(
                f"Another LeetCode Autopilot task is already running (PID {existing.get('pid')})."
            )
        path.write_text(json.dumps(payload), encoding="utf-8")

    try:
        yield
    finally:
        try:
            current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            if current.get("pid") == os.getpid():
                path.unlink(missing_ok=True)
        except Exception:
            path.unlink(missing_ok=True)


def request_stop() -> None:
    ensure_directories()
    STOP_FLAG_FILE.write_text(datetime.now().isoformat(timespec="seconds"), encoding="utf-8")


def clear_stop() -> None:
    STOP_FLAG_FILE.unlink(missing_ok=True)


def is_stop_requested() -> bool:
    return STOP_FLAG_FILE.exists()


def request_resume() -> None:
    ensure_directories()
    RESUME_FLAG_FILE.write_text(datetime.now().isoformat(timespec="seconds"), encoding="utf-8")


def clear_resume() -> None:
    RESUME_FLAG_FILE.unlink(missing_ok=True)


def is_resume_requested() -> bool:
    return RESUME_FLAG_FILE.exists()
