"""Persistent local Chrome management, login detection, and human-challenge safety."""

from __future__ import annotations

import logging
import os
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from playwright.sync_api import BrowserContext, Page, Playwright, sync_playwright

from src.config import BROWSER_PROFILE_DIR, MANUAL_VERIFICATION_MSG, ensure_directories
from src.db import Database
from src.lock import (
    acquire_run_lock,
    clear_resume,
    is_profile_chrome_running,
    is_resume_requested,
    is_stop_requested,
)
from src.notify import send_windows_notification

logger = logging.getLogger("leetcode_autopilot.browser")

LEETCODE_HOME_URL = "https://leetcode.com/"
LEETCODE_LOGIN_URL = "https://leetcode.com/accounts/login/"

CHROME_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    Path(os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe")),
]


class ChallengeBlockedError(RuntimeError):
    """Raised when Cloudflare, CAPTCHA, or human verification appears."""

    def __init__(self, message: str, *, submission_id: str = "") -> None:
        super().__init__(message)
        self.submission_id = submission_id


class VerificationUnresolvedError(RuntimeError):
    """Raised when user attempts to resume or times out while CAPTCHA remains unresolved."""


class RunCancelledError(RuntimeError):
    """Raised when user cancels or closes Chrome during manual verification."""


class LoginRequiredError(RuntimeError):
    """Raised when the LeetCode session is not authenticated."""


class BrowserConflictError(RuntimeError):
    """Raised when the persistent Chrome profile is already open."""


@dataclass
class SessionStatus:
    logged_in: bool
    username: str = ""
    is_premium: bool = False
    challenge_detected: bool = False
    challenge_reason: str = ""
    message: str = ""


def find_local_chrome() -> Path | None:
    """Locate an installed local Google Chrome executable on Windows."""
    for candidate in CHROME_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def detect_human_challenge(page: Page) -> tuple[bool, str]:
    """Detect CAPTCHA, Cloudflare Turnstile, or anti-bot gates without interacting with them."""
    try:
        url = (page.url or "").lower()
        title = (page.title() or "").lower()
    except Exception:
        return False, ""

    title_markers = [
        "just a moment",
        "attention required",
        "cloudflare",
        "verify you are human",
        "access denied",
        "security check",
    ]
    for marker in title_markers:
        if marker in title:
            return True, f"Security check page detected (title: '{page.title()}')"

    if "challenges.cloudflare.com" in url or "cdn-cgi/challenge" in url:
        return True, f"Cloudflare challenge URL detected ({page.url})"

    try:
        probe = page.evaluate(
            """() => {
                const isVisible = (el) => {
                    if (!el) return false;
                    const style = window.getComputedStyle(el);
                    if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') {
                        return false;
                    }
                    const rect = el.getBoundingClientRect();
                    return rect.width > 10 && rect.height > 10;
                };

                const bodyText = (document.body && document.body.innerText || '').toLowerCase();
                const hasTurnstile = !!document.querySelector(
                    'iframe[src*="challenges.cloudflare.com"], input[name="cf-turnstile-response"], .cf-turnstile'
                );

                // Detect interactive/visible reCAPTCHA challenges while ignoring hidden v3 .grecaptcha-badge
                let hasRecaptcha = false;
                const bframes = document.querySelectorAll(
                    'iframe[src*="google.com/recaptcha"][src*="bframe"], iframe[src*="recaptcha.net/recaptcha"][src*="bframe"]'
                );
                for (const fr of bframes) {
                    if (isVisible(fr)) {
                        hasRecaptcha = true;
                        break;
                    }
                }
                if (!hasRecaptcha) {
                    const widgets = document.querySelectorAll(
                        '.g-recaptcha, iframe[src*="google.com/recaptcha"], iframe[src*="recaptcha.net/recaptcha"]'
                    );
                    for (const w of widgets) {
                        if (w.closest('.grecaptcha-badge')) continue;
                        const src = (w.getAttribute('src') || '').toLowerCase();
                        if (src.includes('size=invisible')) continue;
                        if (isVisible(w)) {
                            hasRecaptcha = true;
                            break;
                        }
                    }
                }

                const hasHcaptcha = Array.from(
                    document.querySelectorAll('iframe[src*="hcaptcha.com"], .h-captcha')
                ).some(isVisible);

                const hasChallengeText = (
                    bodyText.includes('verify you are human') ||
                    bodyText.includes('captcha verification required') ||
                    bodyText.includes('complete the captcha') ||
                    bodyText.includes('please verify you are a human') ||
                    bodyText.includes('checking if the site connection is secure') ||
                    bodyText.includes('enable javascript and cookies to continue')
                );
                return { hasTurnstile, hasRecaptcha, hasHcaptcha, hasChallengeText };
            }"""
        )
        if isinstance(probe, dict):
            if probe.get("hasTurnstile") is True:
                return True, "Cloudflare Turnstile challenge detected on page."
            if probe.get("hasRecaptcha") is True:
                return True, "reCAPTCHA verification detected on page."
            if probe.get("hasHcaptcha") is True:
                return True, "hCaptcha verification detected on page."
            if probe.get("hasChallengeText") is True:
                return True, "Human verification prompt detected on page."
    except Exception:
        pass

    return False, ""


class ManagedBrowser:
    """Controlled persistent Chrome lifecycle that preserves window during CAPTCHA pause."""

    def __init__(self, headless: bool = False, profile_dir: Path | None = None) -> None:
        self.headless = headless
        self.profile_dir = (profile_dir or BROWSER_PROFILE_DIR).resolve()
        self.pw: Playwright | None = None
        self.context: BrowserContext | None = None
        self.page: Page | None = None
        self.closed = False

    def start(self) -> tuple[Playwright, BrowserContext, Page]:
        ensure_directories()
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        if is_profile_chrome_running(self.profile_dir):
            raise BrowserConflictError(
                f"A Chrome window using '{self.profile_dir}' is already running. "
                "Close that Chrome window before starting another Autopilot action."
            )

        chrome_exe = find_local_chrome()
        launch_kwargs: dict[str, Any] = {
            "user_data_dir": str(self.profile_dir),
            "headless": self.headless,
            "viewport": {"width": 1366, "height": 880},
            "args": [
                "--no-first-run",
                "--no-default-browser-check",
            ],
        }
        if chrome_exe is not None:
            launch_kwargs["executable_path"] = str(chrome_exe)
            logger.info("Launching local Chrome at %s", chrome_exe)
        else:
            launch_kwargs["channel"] = "chrome"
            logger.info("Launching Chrome via Playwright channel='chrome'")

        self.pw = sync_playwright().start()
        try:
            try:
                self.context = self.pw.chromium.launch_persistent_context(**launch_kwargs)
            except Exception as exc:
                if chrome_exe is None and "channel" in launch_kwargs:
                    logger.warning("System Chrome channel failed (%s); falling back to Playwright Chromium.", exc)
                    launch_kwargs.pop("channel", None)
                    self.context = self.pw.chromium.launch_persistent_context(**launch_kwargs)
                else:
                    raise

            self.context.set_default_timeout(30000)
            self.page = self.context.pages[0] if self.context.pages else self.context.new_page()
            self.closed = False
            return self.pw, self.context, self.page
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.context is not None:
            try:
                self.context.close()
            except Exception as exc:
                logger.debug("Error closing browser context: %s", exc)
            self.context = None
        if self.pw is not None:
            try:
                self.pw.stop()
            except Exception as exc:
                logger.debug("Error stopping Playwright: %s", exc)
            self.pw = None
        self.page = None


@contextmanager
def open_persistent_chrome(
    headless: bool = False,
    profile_dir: Path | None = None,
) -> Iterator[tuple[Playwright, BrowserContext, Page]]:
    """Launch visible local Google Chrome using an isolated profile directory and clean up on exit."""
    manager = ManagedBrowser(headless=headless, profile_dir=profile_dir)
    pw, context, page = manager.start()
    try:
        yield pw, context, page
    finally:
        manager.close()


def verify_page_accessible(page: Page) -> tuple[bool, str]:
    """Recheck whether the open Chrome page is alive, free of CAPTCHA/challenges, and accessible."""
    try:
        if page.is_closed():
            return False, "Chrome window was closed."
    except Exception:
        return False, "Chrome window is no longer available."

    blocked, reason = detect_human_challenge(page)
    if blocked:
        return False, reason

    try:
        ready = page.evaluate("() => document.readyState")
        if ready not in ("interactive", "complete"):
            return False, f"Page is not ready yet (state: {ready})."
    except Exception as exc:
        return False, f"Page could not be inspected: {exc}"

    return True, "Page is accessible and verification is complete."


def wait_for_manual_verification(
    page: Page,
    *,
    db: Database,
    reason: str,
    account_id: int | None = None,
    account_name: str = "",
    on_pause_update: Any = None,
    timeout_seconds: int = 1800,
    poll_interval: float = 0.5,
) -> None:
    """Pause automation without closing Chrome until user clicks Resume (or Cancels)."""
    clear_resume()
    aid = account_id if account_id is not None else db.get_default_account_id()
    db.set_account_state(aid, "session_status", "challenge_blocked")
    db.set_account_state(aid, "session_message", MANUAL_VERIFICATION_MSG)
    db.update_account(aid, session_status="challenge_blocked", session_message=MANUAL_VERIFICATION_MSG)
    if callable(on_pause_update):
        on_pause_update("awaiting_manual_verification", MANUAL_VERIFICATION_MSG, reason)

    acct_prefix = f"[{account_name}] " if account_name else ""
    logger.warning("%sPaused for manual verification (%s). Keeping Chrome open.", acct_prefix, reason)
    send_windows_notification(
        f"LeetCode Autopilot: Manual Verification Needed ({account_name or 'Account'})",
        f"{acct_prefix}Complete CAPTCHA in the open Chrome window, then click Resume in the dashboard.",
        level="warning",
    )

    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if is_stop_requested():
            raise RunCancelledError("Run cancelled by user during manual verification.")

        try:
            if page.is_closed():
                raise RunCancelledError("Chrome window was closed during manual verification.")
        except RunCancelledError:
            raise
        except Exception:
            raise RunCancelledError("Chrome window became unavailable during manual verification.")

        if is_resume_requested():
            clear_resume()
            ok, check_msg = verify_page_accessible(page)
            if ok:
                logger.info("Manual verification confirmed resolved (%s). Resuming automation.", check_msg)
                return
            raise VerificationUnresolvedError(
                f"Manual verification remains unresolved ({check_msg}). Stopping safely."
            )

        time.sleep(poll_interval)

    raise VerificationUnresolvedError(
        "Manual verification timed out after 30 minutes. Closing browser safely."
    )


def check_login_status(page: Page, *, navigate_home: bool = True) -> SessionStatus:
    """Verify whether the persistent Chrome profile is logged into LeetCode."""
    if navigate_home or "leetcode.com" not in (page.url or "").lower():
        page.goto(LEETCODE_HOME_URL, wait_until="domcontentloaded", timeout=45000)
        page.wait_for_timeout(1500)

    blocked, reason = detect_human_challenge(page)
    if blocked:
        return SessionStatus(
            logged_in=False,
            challenge_detected=True,
            challenge_reason=reason,
            message=f"Paused: {reason} Please complete verification manually in Chrome.",
        )

    try:
        gql_result = page.evaluate(
            """async () => {
                try {
                    const resp = await fetch('/graphql', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        credentials: 'include',
                        body: JSON.stringify({
                            query: `query globalData {
                                userStatus {
                                    isSignedIn
                                    username
                                    realName
                                    isPremium
                                }
                            }`
                        })
                    });
                    if (!resp.ok) {
                        return { ok: false, status: resp.status };
                    }
                    const data = await resp.json();
                    return { ok: true, userStatus: data?.data?.userStatus || null };
                } catch (e) {
                    return { ok: false, error: String(e) };
                }
            }"""
        )
    except Exception as exc:
        return SessionStatus(logged_in=False, message=f"Failed to query LeetCode session: {exc}")

    if gql_result.get("ok") and gql_result.get("userStatus"):
        us = gql_result["userStatus"]
        is_signed_in = bool(us.get("isSignedIn"))
        username = str(us.get("username") or "").strip()
        is_premium = bool(us.get("isPremium"))
        if is_signed_in and username:
            return SessionStatus(
                logged_in=True,
                username=username,
                is_premium=is_premium,
                message=f"Authenticated as '{username}'.",
            )
        return SessionStatus(
            logged_in=False,
            message="Not logged in to LeetCode. Run login.bat to sign in once.",
        )

    # Cookie fallback if GraphQL was temporarily unavailable
    try:
        cookies = page.context.cookies("https://leetcode.com")
        has_session = any(c.get("name") == "LEETCODE_SESSION" and c.get("value") for c in cookies)
        if has_session:
            return SessionStatus(
                logged_in=True,
                username="(session cookie present)",
                message="LEETCODE_SESSION cookie detected.",
            )
    except Exception:
        pass

    return SessionStatus(
        logged_in=False,
        message="Unable to confirm LeetCode login. Run login.bat to sign in.",
    )


def resolve_account_context(db: Database, account_id: int | None = None) -> tuple[int, Path, str]:
    """Resolve (account_id, profile_dir, display_name) safely for any configured account."""
    aid = account_id if account_id is not None else db.get_default_account_id()
    acct = db.get_account(aid)
    if not acct:
        raise ValueError(f"Account ID {aid} not found.")
    profile_path = Path(str(acct["profile_dir"])).resolve()
    profile_path.mkdir(parents=True, exist_ok=True)
    return aid, profile_path, str(acct["display_name"])


def record_session_status(
    db: Database,
    status: SessionStatus,
    account_id: int | None = None,
) -> None:
    """Persist latest session status in both accounts table and account-scoped app_state."""
    aid = account_id if account_id is not None else db.get_default_account_id()
    if status.challenge_detected:
        status_code = "challenge_blocked"
    elif status.logged_in:
        status_code = "logged_in"
    else:
        status_code = "logged_out"

    db.set_account_state(aid, "session_status", status_code)
    db.set_account_state(aid, "session_message", status.message)
    if status.username:
        db.set_account_state(aid, "leetcode_username", status.username)

    db.update_account(
        aid,
        session_status=status_code,
        session_message=status.message,
        leetcode_username=status.username if status.username else None,
    )


def verify_saved_session(
    db: Database | None = None,
    account_id: int | None = None,
) -> SessionStatus:
    """Open the account's Chrome profile briefly, verify login status, persist state, and close."""
    database = db or Database()
    aid, profile_dir, acct_name = resolve_account_context(database, account_id)
    with acquire_run_lock(mode="check-login"):
        with open_persistent_chrome(headless=False, profile_dir=profile_dir) as (_pw, _ctx, page):
            status = check_login_status(page, navigate_home=True)
            record_session_status(database, status, account_id=aid)
            logger.info("[%s] Session verification result: %s", acct_name, status.message)
            return status


def run_interactive_login(
    timeout_seconds: int = 300,
    account_id: int | None = None,
) -> SessionStatus:
    """Open standard standalone Google Chrome with the account's isolated profile for manual login."""
    db = Database()
    ensure_directories()
    aid, profile_dir, acct_name = resolve_account_context(db, account_id)

    with acquire_run_lock(mode="login"):
        if is_profile_chrome_running(profile_dir):
            msg = (
                f"A Chrome window for '{acct_name}' ('{profile_dir}') is already open. "
                "Close it first before starting Login Chrome."
            )
            db.update_account(aid, session_message=msg)
            db.set_account_state(aid, "session_message", msg)
            return SessionStatus(logged_in=False, message=msg)

        chrome_exe = find_local_chrome()
        if chrome_exe is not None:
            cmd = [
                str(chrome_exe),
                f"--user-data-dir={profile_dir}",
                "--no-first-run",
                "--no-default-browser-check",
                LEETCODE_LOGIN_URL,
            ]
            logger.info("[%s] Launching standalone Chrome for manual login: %s", acct_name, profile_dir)
            proc = subprocess.Popen(cmd)
            msg = f"Sign in to LeetCode for '{acct_name}' in the open Chrome window, then close Chrome to verify."
            db.update_account(aid, session_status="logging_in", session_message=msg)
            db.set_account_state(aid, "session_status", "logging_in")
            db.set_account_state(aid, "session_message", msg)

            print("\n" + "=" * 64)
            print(f"LEETCODE LOGIN SETUP — {acct_name}")
            print(f"Profile: {profile_dir}")
            print("1. Sign in to LeetCode in the standard Chrome window that just opened.")
            print("2. Complete any verification normally inside Chrome.")
            print("3. Once signed in, CLOSE that Chrome window.")
            print("   Autopilot will automatically verify and save your session right after.")
            print("=" * 64 + "\n")

            deadline = time.monotonic() + timeout_seconds
            time.sleep(2.0)
            while time.monotonic() < deadline:
                if proc.poll() is not None and not is_profile_chrome_running(profile_dir):
                    break
                if is_stop_requested():
                    break
                time.sleep(1.5)

            if is_profile_chrome_running(profile_dir):
                timeout_msg = (
                    f"Chrome for '{acct_name}' is still open after timeout. Finish signing in, "
                    "close Chrome, and click 'Test Connection'."
                )
                db.update_account(aid, session_message=timeout_msg)
                db.set_account_state(aid, "session_message", timeout_msg)
                return SessionStatus(logged_in=False, message=timeout_msg)

            with open_persistent_chrome(headless=False, profile_dir=profile_dir) as (_pw, _ctx, page):
                status = check_login_status(page, navigate_home=True)
                record_session_status(db, status, account_id=aid)
                if status.logged_in:
                    print(f"\n[OK] '{acct_name}' verified as '{status.username}'!")
                    send_windows_notification(
                        f"LeetCode Autopilot: Login Saved ({acct_name})",
                        f"Signed in as {status.username}.",
                        level="info",
                    )
                return status

        # Fallback only if local Google Chrome executable is not installed
        with open_persistent_chrome(headless=False, profile_dir=profile_dir) as (_pw, _ctx, page):
            page.goto(LEETCODE_HOME_URL, wait_until="domcontentloaded", timeout=45000)
            status = check_login_status(page, navigate_home=False)
            if status.logged_in:
                record_session_status(db, status, account_id=aid)
                print(f"\nAlready logged in to LeetCode as '{status.username}'. Session saved.")
                return status

            page.goto(LEETCODE_LOGIN_URL, wait_until="domcontentloaded", timeout=45000)
            deadline = time.monotonic() + timeout_seconds
            while time.monotonic() < deadline:
                if page.is_closed():
                    break
                current_url = (page.url or "").lower()
                if "/accounts/login" not in current_url:
                    status = check_login_status(page, navigate_home=False)
                    if status.logged_in:
                        record_session_status(db, status, account_id=aid)
                        page.wait_for_timeout(1500)
                        return status
                time.sleep(2.5)

            final_status = SessionStatus(
                logged_in=False,
                message="Login timed out or browser window was closed before login completed.",
            )
            record_session_status(db, final_status, account_id=aid)
            return final_status
