"""Configuration, authorization boundaries, and persistent logging for the submission module."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path

from src.config import (
    LEETCODE_LANGUAGE_NAME,
    LEETCODE_LANGUAGE_SLUG,
    LEETCODE_LANGUAGE_STANDARD,
    LOGS_DIR,
    MAX_CORRECTION_ATTEMPTS,
    OFFICIAL_AUTO_SUBMIT_AUTHORIZED,
    OFFICIAL_SUBMISSION_POLICY_REASON,
    Settings,
    ensure_directories,
    load_settings,
)
from src.logging_setup import SecretRedactingFilter, setup_logging

WINDOWS_COMPILER_DIRS = (
    Path(r"C:\msys64\ucrt64\bin"),
    Path(r"C:\msys64\mingw64\bin"),
    Path(r"C:\msys64\clang64\bin"),
    Path(r"C:\mingw64\bin"),
    Path(r"C:\MinGW\bin"),
    Path(r"C:\TDM-GCC-64\bin"),
    Path(r"C:\Program Files\LLVM\bin"),
    Path(r"C:\Program Files (x86)\LLVM\bin"),
    Path(r"C:\LLVM\bin"),
    Path.home() / "scoop" / "apps" / "gcc" / "current" / "bin",
    Path.home() / "scoop" / "apps" / "llvm" / "current" / "bin",
    Path(r"C:\ProgramData\chocolatey\bin"),
)


@dataclass(frozen=True)
class SubmissionConfig:
    """Configuration for safe, user-authorized LeetCode C submission workflow."""

    language_name: str = LEETCODE_LANGUAGE_NAME
    language_slug: str = LEETCODE_LANGUAGE_SLUG
    language_standard: str = LEETCODE_LANGUAGE_STANDARD
    require_explicit_approval: bool = True
    allow_unattended_auto_submit: bool = OFFICIAL_AUTO_SUBMIT_AUTHORIZED
    browser_submit_permitted_when_approved: bool = True
    policy_notice: str = OFFICIAL_SUBMISSION_POLICY_REASON
    max_correction_attempts: int = MAX_CORRECTION_ATTEMPTS
    local_compile_timeout_seconds: int = 15
    local_run_timeout_seconds: int = 5
    compiler_candidates: tuple[str, ...] = ("gcc", "clang", "cc", "cl", "zig")
    audit_log_path: Path = LOGS_DIR / "submission_audit.jsonl"
    app_settings: Settings | None = None


def load_submission_config() -> SubmissionConfig:
    """Load submission module configuration paired with current project Settings."""
    ensure_directories()
    settings = load_settings()
    return SubmissionConfig(
        allow_unattended_auto_submit=False,  # LeetCode offers no official unattended API
        app_settings=settings,
    )


def get_submission_logger() -> logging.Logger:
    """Return dedicated persistent logger with secret redaction for submission workflow."""
    setup_logging()
    ensure_directories()
    sub_logger = logging.getLogger("leetcode_autopilot.submission")
    sub_logger.setLevel(logging.INFO)
    if not sub_logger.handlers:
        redactor = SecretRedactingFilter()
        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        log_file = LOGS_DIR / "submission.log"
        fh = RotatingFileHandler(
            log_file, maxBytes=2 * 1024 * 1024, backupCount=5, encoding="utf-8"
        )
        fh.setLevel(logging.INFO)
        fh.setFormatter(formatter)
        fh.addFilter(redactor)
        sub_logger.addHandler(fh)
    sub_logger.propagate = True
    return sub_logger
