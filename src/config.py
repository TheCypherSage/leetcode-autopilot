"""Configuration management for LeetCode Autopilot."""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import dotenv_values, load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
BROWSER_PROFILE_DIR = DATA_DIR / "browser_profile"
ACCOUNTS_DIR = DATA_DIR / "accounts"
DB_PATH = DATA_DIR / "leetcode_autopilot.db"
LOGS_DIR = PROJECT_ROOT / "logs"
REPORTS_DIR = PROJECT_ROOT / "reports"
ENV_PATH = PROJECT_ROOT / ".env"
ENV_EXAMPLE_PATH = PROJECT_ROOT / ".env.example"
LOCK_FILE = DATA_DIR / "autopilot.lock"
STOP_FLAG_FILE = DATA_DIR / "stop.flag"
RESUME_FLAG_FILE = DATA_DIR / "resume.flag"

MANUAL_VERIFICATION_MSG = (
    "LeetCode requires manual verification. Automated interactions have been paused. "
    "Complete verification in the open Chrome window, then return here."
)

IST_OFFSET = timezone(timedelta(hours=5, minutes=30), name="IST")

# Fixed target language constants for LeetCode (C / GNU C11 only)
LEETCODE_LANGUAGE_NAME = "C"
LEETCODE_LANGUAGE_SLUG = "c"
LEETCODE_LANGUAGE_STANDARD = "GNU C11"
MONACO_LANGUAGE_ID = "c"

# Quality control & official submission authorization policy
MAX_CORRECTION_ATTEMPTS = 3
OFFICIAL_AUTO_SUBMIT_AUTHORIZED = False
OFFICIAL_SUBMISSION_POLICY_REASON = (
    "LeetCode does not provide an official public API, OAuth integration, or authorized unattended submission interface, "
    "and its Terms of Service restrict unattended automated submissions and scraping. "
    "Automated workflows verify GNU C11 code, run quality & sample tests (up to 3 correction attempts), "
    "and stage passing solutions as 'Awaiting Submission Approval' for explicit confirmation in Chrome."
)

DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-sonnet-latest",
    "gemini": "gemini-2.5-flash",
}

PROVIDER_LABELS = {
    "openai": "OpenAI / OpenAI-Compatible",
    "anthropic": "Anthropic Claude",
    "gemini": "Google Gemini",
}


def ensure_directories() -> None:
    """Create required runtime directories inside the project."""
    for directory in (DATA_DIR, BROWSER_PROFILE_DIR, ACCOUNTS_DIR, LOGS_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def get_tz(tz_name: str = "Asia/Kolkata") -> timezone | ZoneInfo:
    """Return ZoneInfo for tz_name, supporting 'local' and falling back to fixed IST (+05:30)."""
    clean = (tz_name or "").strip()
    if clean.lower() == "local":
        return datetime.now().astimezone().tzinfo or IST_OFFSET
    try:
        return ZoneInfo(clean or "Asia/Kolkata")
    except ZoneInfoNotFoundError:
        if clean in ("Asia/Kolkata", "Asia/Calcutta", "IST"):
            return IST_OFFSET
        return datetime.now().astimezone().tzinfo or IST_OFFSET


def now_in_app_tz(tz_name: str = "Asia/Kolkata") -> datetime:
    """Return current datetime in the configured application timezone."""
    return datetime.now(get_tz(tz_name))


def today_date_str(tz_name: str = "Asia/Kolkata") -> str:
    """Return YYYY-MM-DD for today in the configured application timezone."""
    return now_in_app_tz(tz_name).strftime("%Y-%m-%d")


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _parse_int(value: str | None, default: int, min_val: int = 1, max_val: int = 65535) -> int:
    if value is None or not str(value).strip():
        return default
    try:
        parsed = int(str(value).strip())
        return max(min_val, min(max_val, parsed))
    except ValueError:
        return default


@dataclass
class Settings:
    ai_provider: str = "openai"
    ai_model: str = "gpt-4o-mini"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    anthropic_api_key: str = ""
    gemini_api_key: str = ""
    daily_target_count: int = 5
    difficulty_mode: str = "progressive"
    allow_retries: bool = False
    max_sample_fix_attempts: int = MAX_CORRECTION_ATTEMPTS
    max_attempts_per_daily_run: int = 20
    max_consecutive_gen_failures: int = 3
    max_network_retries: int = 3
    max_execution_minutes: int = 60
    dashboard_port: int = 8501
    app_timezone: str = "Asia/Kolkata"
    programming_language: str = LEETCODE_LANGUAGE_NAME
    programming_language_slug: str = LEETCODE_LANGUAGE_SLUG
    programming_language_standard: str = LEETCODE_LANGUAGE_STANDARD

    def active_api_key(self) -> str:
        provider = self.ai_provider.lower().strip()
        if provider == "openai":
            return self.openai_api_key.strip()
        if provider == "anthropic":
            return self.anthropic_api_key.strip()
        if provider == "gemini":
            return self.gemini_api_key.strip()
        return ""

    def is_ai_configured(self) -> bool:
        provider = self.ai_provider.lower().strip()
        if provider not in DEFAULT_MODELS:
            return False
        key = self.active_api_key()
        # Local OpenAI-compatible servers (e.g., Ollama / LM Studio) may use a dummy key or localhost URL
        if provider == "openai" and self._is_local_openai_endpoint():
            return bool(key or self.openai_base_url.strip())
        return bool(key) and not key.lower().startswith("your_")

    def _is_local_openai_endpoint(self) -> bool:
        base = self.openai_base_url.lower().strip()
        return any(host in base for host in ("localhost", "127.0.0.1", "0.0.0.0"))

    def ai_setup_message(self) -> str:
        provider = self.ai_provider.lower().strip()
        if provider not in DEFAULT_MODELS:
            return (
                f"Unsupported AI_PROVIDER '{self.ai_provider}'. "
                "Set AI_PROVIDER to 'openai', 'anthropic', or 'gemini' in .env or Dashboard Settings."
            )
        key_var = {
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "gemini": "GEMINI_API_KEY",
        }[provider]
        return (
            f"No API key configured for provider '{provider}'. "
            f"Open .env (copy from .env.example if needed) and set {key_var}, "
            "or configure it in the Dashboard Settings page."
        )

    def all_secrets(self) -> list[str]:
        """Return non-empty secret values for log redaction."""
        return [
            k.strip()
            for k in (self.openai_api_key, self.anthropic_api_key, self.gemini_api_key)
            if k and len(k.strip()) >= 6
        ]

    @staticmethod
    def mask_secret(value: str) -> str:
        v = value.strip()
        if not v:
            return ""
        if len(v) <= 8:
            return "*" * len(v)
        return f"{v[:4]}...{v[-4:]}"


def load_settings() -> Settings:
    """Load settings from .env and environment variables."""
    ensure_directories()
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=True)
    file_vals = dotenv_values(ENV_PATH) if ENV_PATH.exists() else {}

    def get_val(key: str, default: str = "") -> str:
        if key in file_vals and file_vals[key] is not None:
            return str(file_vals[key])
        return os.environ.get(key, default)

    provider = get_val("AI_PROVIDER", "openai").strip().lower() or "openai"
    default_model = DEFAULT_MODELS.get(provider, "gpt-4o-mini")
    model = get_val("AI_MODEL", default_model).strip() or default_model

    difficulty_mode = get_val("DIFFICULTY_MODE", "progressive").strip().lower()
    if difficulty_mode not in ("progressive", "easy_only", "easy_medium", "balanced"):
        difficulty_mode = "progressive"

    return Settings(
        ai_provider=provider,
        ai_model=model,
        openai_api_key=get_val("OPENAI_API_KEY", "").strip(),
        openai_base_url=(get_val("OPENAI_BASE_URL", "https://api.openai.com/v1").strip() or "https://api.openai.com/v1"),
        anthropic_api_key=get_val("ANTHROPIC_API_KEY", "").strip(),
        gemini_api_key=get_val("GEMINI_API_KEY", "").strip(),
        daily_target_count=_parse_int(get_val("DAILY_TARGET_COUNT", "5"), 5, 1, 20),
        difficulty_mode=difficulty_mode,
        allow_retries=_parse_bool(get_val("ALLOW_RETRIES", "false"), False),
        max_sample_fix_attempts=_parse_int(
            get_val("MAX_SAMPLE_FIX_ATTEMPTS", str(MAX_CORRECTION_ATTEMPTS)),
            MAX_CORRECTION_ATTEMPTS,
            0,
            MAX_CORRECTION_ATTEMPTS,
        ),
        max_attempts_per_daily_run=_parse_int(get_val("MAX_ATTEMPTS_PER_DAILY_RUN", "20"), 20, 1, 100),
        max_consecutive_gen_failures=_parse_int(get_val("MAX_CONSECUTIVE_GEN_FAILURES", "3"), 3, 1, 10),
        max_network_retries=_parse_int(get_val("MAX_NETWORK_RETRIES", "3"), 3, 0, 10),
        max_execution_minutes=_parse_int(get_val("MAX_EXECUTION_MINUTES", "60"), 60, 1, 360),
        dashboard_port=_parse_int(get_val("DASHBOARD_PORT", "8501"), 8501, 1024, 65535),
        app_timezone=get_val("APP_TIMEZONE", "Asia/Kolkata").strip() or "Asia/Kolkata",
    )


def save_env_updates(updates: dict[str, str]) -> None:
    """Persist configuration updates to .env safely without discarding comments."""
    ensure_directories()
    if not ENV_PATH.exists():
        if ENV_EXAMPLE_PATH.exists():
            shutil.copyfile(ENV_EXAMPLE_PATH, ENV_PATH)
        else:
            ENV_PATH.write_text("", encoding="utf-8")

    lines = ENV_PATH.read_text(encoding="utf-8").splitlines()
    remaining = {k: str(v).replace("\r", "").replace("\n", "") for k, v in updates.items()}
    new_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            new_lines.append(line)
            continue
        key = line.split("=", 1)[0].strip()
        if key in remaining:
            val = remaining.pop(key)
            if re.search(r"\s|#", val):
                new_lines.append(f'{key}="{val}"')
            else:
                new_lines.append(f"{key}={val}")
        else:
            new_lines.append(line)

    for key, val in remaining.items():
        if re.search(r"\s|#", val):
            new_lines.append(f'{key}="{val}"')
        else:
            new_lines.append(f"{key}={val}")

    ENV_PATH.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    load_dotenv(ENV_PATH, override=True)
