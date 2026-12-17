"""Structured logging with automatic API key and secret redaction."""

from __future__ import annotations

import logging
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path

from src.config import LOGS_DIR, ensure_directories, load_settings

_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{12,}"),
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
    re.compile(r"(x-api-key['\":=\s]+)[A-Za-z0-9\-._]+", re.IGNORECASE),
]


class SecretRedactingFilter(logging.Filter):
    """Scrub known secret values and API key patterns from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        settings = load_settings()
        for secret in settings.all_secrets():
            if secret and secret in message:
                message = message.replace(secret, "***REDACTED***")

        for pat in _SECRET_PATTERNS:
            if pat.groups >= 1:
                message = pat.sub(r"\1***REDACTED***", message)
            else:
                message = pat.sub("***REDACTED***", message)

        record.msg = message
        record.args = ()
        return True


def setup_logging(log_name: str = "autopilot.log", level: int = logging.INFO) -> logging.Logger:
    """Configure console + rotating file logging with secret redaction."""
    ensure_directories()
    logger = logging.getLogger("leetcode_autopilot")
    logger.setLevel(level)

    if logger.handlers:
        return logger

    redactor = SecretRedactingFilter()
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    console_handler.addFilter(redactor)

    log_path: Path = LOGS_DIR / log_name
    file_handler = RotatingFileHandler(
        log_path, maxBytes=2 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    file_handler.addFilter(redactor)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    logger.propagate = False
    return logger


def get_account_logger(account_id: int) -> logging.Logger:
    """Return an account-scoped logger writing to logs/account_<id>.log with secret redaction."""
    setup_logging()
    ensure_directories()
    logger = logging.getLogger(f"leetcode_autopilot.account_{account_id}")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        redactor = SecretRedactingFilter()
        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] [acct-%(account_id)s] %(message)s"
            if False
            else f"%(asctime)s [%(levelname)s] [account_{account_id}] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        log_path = LOGS_DIR / f"account_{account_id}.log"
        fh = RotatingFileHandler(
            log_path, maxBytes=1 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        fh.setLevel(logging.INFO)
        fh.setFormatter(formatter)
        fh.addFilter(redactor)
        logger.addHandler(fh)
    # Propagate to parent leetcode_autopilot logger so console + autopilot.log also receive it
    logger.propagate = True
    return logger
