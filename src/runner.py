"""Multi-account LeetCode C autopilot orchestrator with safe CAPTCHA pause/resume."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, TypeVar

from src.ai_engine import (
    AIConfigError,
    AIProviderError,
    AISolutionEngine,
    run_quality_control_checks,
    validate_c_solution,
)
from src.browser import (
    BrowserConflictError,
    ChallengeBlockedError,
    RunCancelledError,
    VerificationUnresolvedError,
    check_login_status,
    open_persistent_chrome,
    record_session_status,
    resolve_account_context,
    wait_for_manual_verification,
)
from src.config import (
    DATA_DIR,
    LEETCODE_LANGUAGE_NAME,
    LEETCODE_LANGUAGE_STANDARD,
    LOGS_DIR,
    MANUAL_VERIFICATION_MSG,
    MAX_CORRECTION_ATTEMPTS,
    OFFICIAL_AUTO_SUBMIT_AUTHORIZED,
    OFFICIAL_SUBMISSION_POLICY_REASON,
    Settings,
    load_settings,
    now_in_app_tz,
    today_date_str,
)
from submission.submission_config import SubmissionConfig
from submission.submission_manager import SubmissionManager
from submission.submission_status import SubmissionState, map_verdict_to_state
from src.db import Database, compute_code_hash
from src.leetcode_client import (
    ContestRestrictedError,
    ExecutionResult,
    LanguageSelectionError,
    ProblemCandidate,
    RateLimitError,
    TransientNetworkError,
    check_existing_submission_verdict,
    fetch_unsolved_candidates,
    inject_c_code_into_editor,
    open_and_read_problem,
    open_problem_page,
    plan_difficulty_targets,
    run_sample_tests,
    select_c_language,
    submit_and_wait_verdict,
    verify_c_language_selected,
)
from src.lock import (
    clear_resume,
    clear_stop,
    is_stop_requested,
    read_lock_info,
    acquire_run_lock,
)
from src.logging_setup import get_account_logger
from src.notify import send_windows_notification
from src.reporter import generate_daily_report

logger = logging.getLogger("leetcode_autopilot.runner")

TEST_ONE_STATE_KEY = "test_one_state"
AUTOMATION_STATE_KEY = "automation_state"
GEMINI_TEST_ONE_MODEL = "gemini-3.5-flash-lite"

AUTOMATION_LABELS = {
    "idle": "Idle",
    "running": "Running",
    "generating_solution": "Generating solution",
    "testing_solution": "Testing solution",
    "awaiting_manual_verification": "Awaiting manual CAPTCHA verification",
    "awaiting_approval": "Ready for review",
    "accepted": "Accepted",
    "failed": "Failed",
    "cancelled": "Cancelled",
}


SUBMISSION_STATUS_VALUES = (
    "Generating",
    "Testing",
    "Sample Tests Passed",
    "Awaiting Submission Approval",
    "Submitting",
    "Judging",
    "Accepted",
    "Wrong Answer",
    "Time Limit Exceeded",
    "Runtime Error",
    "Compilation Error",
    "Submission Failed",
)

DAILY_EXECUTION_STATES = (
    "WAITING_FOR_DAILY_RUN",
    "RUNNING",
    "PAUSED_FOR_CAPTCHA",
    "PAUSED_FOR_AUTHENTICATION",
    "RECOVERING",
    "TARGET_COMPLETED",
    "PROBLEM_POOL_EXHAUSTED",
    "FAILED",
)


def _call_with_network_backoff(
    fn: Callable[[], T],
    *,
    max_retries: int = 3,
    log: logging.Logger | None = None,
    step_label: str = "network call",
) -> T:
    """Retry temporary network/5xx errors with bounded exponential backoff."""
    delay = 1.0
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except TransientNetworkError as exc:
            if attempt >= max_retries or is_stop_requested():
                raise
            wait_s = min(8.0, delay)
            if log:
                log.warning(
                    "Temporary network error during %s (%s/%s): %s. Retrying in %.1fs...",
                    step_label,
                    attempt + 1,
                    max_retries,
                    exc,
                    wait_s,
                )
            time.sleep(wait_s)
            delay *= 2.0
    raise TransientNetworkError(f"Exhausted retries during {step_label}")


def is_contest_url(url: str) -> bool:
    """Return True if a problem URL points to a live/virtual contest page."""
    return "/contest/" in (url or "").lower()


def _workflow_audit_mgr(db: Database, settings: Settings) -> SubmissionManager:
    """Create a secret-redacting audit manager isolated to the DB's directory during tests."""
    db_parent = Path(db.db_path).resolve().parent
    audit_path = (
        LOGS_DIR / "submission_audit.jsonl"
        if db_parent == DATA_DIR.resolve()
        else db_parent / "submission_audit.jsonl"
    )
    return SubmissionManager(
        db=db,
        config=SubmissionConfig(audit_log_path=audit_path, app_settings=settings),
    )


def map_verdict_to_submission_status(verdict: str) -> str:
    """Map LeetCode's returned verdict string to a standardized dashboard submission_status."""
    norm = (verdict or "").strip().lower()
    if norm == "accepted":
        return "Accepted"
    if norm == "wrong answer":
        return "Wrong Answer"
    if norm == "time limit exceeded":
        return "Time Limit Exceeded"
    if norm == "runtime error":
        return "Runtime Error"
    if norm in ("compile error", "compilation error"):
        return "Compilation Error"
    return "Submission Failed"

T = TypeVar("T")


def get_automation_state(db: Database | None = None) -> dict[str, Any]:
    """Load the current live automation state for the dashboard."""
    database = db or Database()
    raw = database.get_state(AUTOMATION_STATE_KEY, "")
    if not raw:
        return {"status": "idle", "label": "Idle", "message": "", "mode": "", "problem_title": ""}
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            st = str(parsed.get("status") or "idle")
            parsed.setdefault("label", AUTOMATION_LABELS.get(st, st))
            return parsed
    except Exception:
        pass
    return {"status": "idle", "label": "Idle", "message": "", "mode": "", "problem_title": ""}


def set_automation_state(
    db: Database,
    *,
    status: str,
    message: str = "",
    mode: str = "",
    problem_title: str = "",
    reason: str = "",
    account_id: int | None = None,
    account_name: str = "",
    batch_progress: dict[str, Any] | None = None,
    tz_name: str = "Asia/Kolkata",
) -> dict[str, Any]:
    """Persist structured automation phase/status (including multi-account progress)."""
    payload: dict[str, Any] = {
        "status": status,
        "label": AUTOMATION_LABELS.get(status, status),
        "message": message,
        "mode": mode,
        "problem_title": problem_title,
        "reason": reason,
        "account_id": account_id,
        "account_name": account_name,
        "updated_at": now_in_app_tz(tz_name).isoformat(timespec="seconds"),
    }
    if batch_progress is not None:
        payload["batch_progress"] = batch_progress
    db.set_state(AUTOMATION_STATE_KEY, json.dumps(payload))
    return payload


def get_test_one_state(db: Database | None = None, account_id: int | None = None) -> dict[str, Any]:
    """Load the persisted Test One Problem staging/approval state for a specific account."""
    database = db or Database()
    aid = account_id if account_id is not None else database.get_default_account_id()
    raw = database.get_account_state(aid, TEST_ONE_STATE_KEY, "")
    if not raw:
        return {"status": "idle", "account_id": aid}
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            parsed.setdefault("account_id", aid)
            return parsed
    except Exception:
        pass
    return {"status": "idle", "account_id": aid}


def save_test_one_state(db: Database, state: dict[str, Any], account_id: int | None = None) -> None:
    aid = account_id if account_id is not None else (state.get("account_id") or db.get_default_account_id())
    state["account_id"] = int(aid)
    db.set_account_state(int(aid), TEST_ONE_STATE_KEY, json.dumps(state))


def clear_test_one_state(db: Database | None = None, account_id: int | None = None) -> None:
    database = db or Database()
    aid = account_id if account_id is not None else database.get_default_account_id()
    save_test_one_state(database, {"status": "idle", "account_id": aid}, account_id=aid)


def _resolve_gemini_test_one_settings(settings: Settings) -> Settings:
    """Use Gemini 3.5 Flash Lite for Test One Problem without altering saved .env settings."""
    if not settings.gemini_api_key.strip():
        raise AIConfigError(
            "GEMINI_API_KEY is not configured. Add GEMINI_API_KEY in .env or Settings to use Test One Problem."
        )
    model = (
        settings.ai_model.strip()
        if settings.ai_provider == "gemini" and settings.ai_model.strip()
        else GEMINI_TEST_ONE_MODEL
    )
    return replace(settings, ai_provider="gemini", ai_model=model)


def _pause_and_resume_on_challenge(
    *,
    exc: ChallengeBlockedError,
    page: Any,
    db: Database,
    mode: str,
    resume_status: str,
    resume_message: str,
    account_id: int,
    account_name: str,
    problem_title: str = "",
    run_id: int | None = None,
    attempt_id: int | None = None,
    test_one_state: dict[str, Any] | None = None,
    batch_progress: dict[str, Any] | None = None,
    tz_name: str = "Asia/Kolkata",
) -> None:
    """Pause automation cleanly while keeping the account's Chrome window open for manual CAPTCHA."""
    prev_t1_status = str(test_one_state.get("status") or "") if test_one_state is not None else ""

    def on_pause(status_code: str, msg: str, reason: str) -> None:
        acct_msg = f"[{account_name}] {msg}" if account_name else msg
        if batch_progress is not None:
            batch_progress["current_problem"] = problem_title
            for item in batch_progress.get("account_results", []):
                if item.get("account_id") == account_id:
                    item["status"] = "awaiting_manual_verification"
                    item["message"] = acct_msg
        set_automation_state(
            db,
            status=status_code,
            message=acct_msg,
            mode=mode,
            problem_title=problem_title,
            reason=reason,
            account_id=account_id,
            account_name=account_name,
            batch_progress=batch_progress,
            tz_name=tz_name,
        )
        if run_id is not None:
            db.update_run(run_id, status=status_code, summary=acct_msg, error_message=reason)
        run_date_local = today_date_str(tz_name)
        db.update_daily_execution(
            account_id,
            run_date_local,
            status="PAUSED_FOR_CAPTCHA",
            error_details=acct_msg,
            tz_name=tz_name,
        )
        if attempt_id is not None:
            db.update_attempt(
                attempt_id,
                verdict="Paused (CAPTCHA)",
                error_details=f"{acct_msg}\nDetail: {reason}",
            )
        if test_one_state is not None:
            test_one_state["status"] = status_code
            test_one_state["message"] = acct_msg
            test_one_state["error_details"] = reason
            test_one_state["updated_at"] = now_in_app_tz(tz_name).isoformat(timespec="seconds")
            save_test_one_state(db, test_one_state, account_id=account_id)

    wait_for_manual_verification(
        page,
        db=db,
        reason=str(exc),
        account_id=account_id,
        account_name=account_name,
        on_pause_update=on_pause,
    )

    db.set_account_state(account_id, "session_status", "logged_in")
    db.set_account_state(account_id, "session_message", "Manual verification resolved.")
    db.update_account(account_id, session_status="logged_in", session_message="Manual verification resolved.")
    if batch_progress is not None:
        for item in batch_progress.get("account_results", []):
            if item.get("account_id") == account_id:
                item["status"] = "running"
                item["message"] = resume_message
    set_automation_state(
        db,
        status=resume_status,
        message=resume_message,
        mode=mode,
        problem_title=problem_title,
        account_id=account_id,
        account_name=account_name,
        batch_progress=batch_progress,
        tz_name=tz_name,
    )
    if run_id is not None:
        db.update_run(run_id, status="running", summary=resume_message, error_message="")
    db.update_daily_execution(
        account_id,
        today_date_str(tz_name),
        status="RUNNING",
        error_details="",
        tz_name=tz_name,
    )
    if test_one_state is not None:
        test_one_state["status"] = prev_t1_status or resume_status
        test_one_state["message"] = resume_message
        test_one_state["error_details"] = ""
        test_one_state["updated_at"] = now_in_app_tz(tz_name).isoformat(timespec="seconds")
        save_test_one_state(db, test_one_state, account_id=account_id)


def _run_step_with_captcha_pause(
    action: Callable[[], T],
    *,
    page: Any,
    db: Database,
    mode: str,
    resume_status: str,
    resume_message: str,
    account_id: int,
    account_name: str,
    problem_title: str = "",
    run_id: int | None = None,
    attempt_id: int | None = None,
    test_one_state: dict[str, Any] | None = None,
    batch_progress: dict[str, Any] | None = None,
    tz_name: str = "Asia/Kolkata",
) -> T:
    """Execute a browser step, pausing with Chrome open if CAPTCHA occurs and resuming on confirmation."""
    while True:
        try:
            return action()
        except ChallengeBlockedError as exc:
            _pause_and_resume_on_challenge(
                exc=exc,
                page=page,
                db=db,
                mode=mode,
                resume_status=resume_status,
                resume_message=resume_message,
                account_id=account_id,
                account_name=account_name,
                problem_title=problem_title,
                run_id=run_id,
                attempt_id=attempt_id,
                test_one_state=test_one_state,
                batch_progress=batch_progress,
                tz_name=tz_name,
            )


def _submit_with_captcha_pause(
    *,
    page: Any,
    title_slug: str,
    problem_url: str,
    c_code: str,
    db: Database,
    mode: str,
    account_id: int,
    account_name: str,
    problem_title: str,
    run_id: int | None = None,
    attempt_id: int | None = None,
    test_one_state: dict[str, Any] | None = None,
    tz_name: str = "Asia/Kolkata",
    on_judging: Any = None,
) -> ExecutionResult:
    """Submit once and wait for real verdict, never re-submitting if CAPTCHA appeared post-submit."""
    posted_submission_id = ""
    while True:
        try:
            if posted_submission_id:
                if on_judging is not None:
                    on_judging(posted_submission_id)
                return check_existing_submission_verdict(page, posted_submission_id)
            return submit_and_wait_verdict(page, title_slug, on_judging=on_judging)
        except ChallengeBlockedError as exc:
            if exc.submission_id and not posted_submission_id:
                posted_submission_id = exc.submission_id
                if on_judging is not None:
                    on_judging(posted_submission_id)
            _pause_and_resume_on_challenge(
                exc=exc,
                page=page,
                db=db,
                mode=mode,
                resume_status="testing_solution",
                resume_message=(
                    f"Checking existing submission {posted_submission_id}..."
                    if posted_submission_id
                    else f"Resuming submission for {problem_title}..."
                ),
                account_id=account_id,
                account_name=account_name,
                problem_title=problem_title,
                run_id=run_id,
                attempt_id=attempt_id,
                test_one_state=test_one_state,
                tz_name=tz_name,
            )
            if not posted_submission_id:
                if title_slug not in (page.url or ""):
                    open_problem_page(page, problem_url)
                select_c_language(page)
                verify_c_language_selected(page, context="resume_before_submit")
                inject_c_code_into_editor(page, c_code)
                verify_c_language_selected(page, context="resume_before_submit_2")


@dataclass
class RunSummary:
    run_id: int | None
    run_date: str
    status: str
    attempted: int
    accepted: int
    target: int
    message: str
    report_path: str = ""
    account_id: int | None = None
    account_name: str = ""
    ready_count: int = 0


def _execute_account_workflow(
    db: Database,
    settings: Settings,
    account: dict[str, Any],
    *,
    trigger_source: str,
    allow_auto_submit: bool,
    batch_progress: dict[str, Any] | None = None,
) -> RunSummary:
    """Execute one account's daily workflow in complete isolation (profile, DB history, logs)."""
    aid = int(account["id"])
    acct_name = str(account["display_name"])
    is_default = bool(account.get("is_default", False))
    profile_dir = Path(str(account["profile_dir"])).resolve()
    target_count = int(account.get("daily_target_count") or settings.daily_target_count)
    difficulty_mode = str(account.get("difficulty_mode") or settings.difficulty_mode)
    allow_retries = bool(account.get("allow_retries", settings.allow_retries))
    max_fix = min(
        MAX_CORRECTION_ATTEMPTS,
        max(0, int(account.get("max_sample_fix_attempts") if account.get("max_sample_fix_attempts") is not None else settings.max_sample_fix_attempts)),
    )
    mode_label = "daily" if batch_progress is None else "run-all"

    acct_log = get_account_logger(aid)
    run_date = today_date_str(settings.app_timezone)

    def _update_batch(
        *,
        current_problem: str | None = None,
        completed: int | None = None,
        remaining: int | None = None,
        acct_status: str | None = None,
        acct_msg: str | None = None,
    ) -> None:
        if batch_progress is None:
            return
        batch_progress["active_account_id"] = aid
        batch_progress["active_account_name"] = acct_name
        if current_problem is not None:
            batch_progress["current_problem"] = current_problem
        if completed is not None:
            batch_progress["problems_completed"] = completed
        if remaining is not None:
            batch_progress["problems_remaining"] = remaining
        for item in batch_progress.get("account_results", []):
            if item.get("account_id") == aid:
                if acct_status is not None:
                    item["status"] = acct_status
                if completed is not None:
                    item["completed"] = completed
                if acct_msg is not None:
                    item["message"] = acct_msg

    # Persistent once-per-day execution lock (atomic SQLite transaction per account + local date)
    acquired, daily_row, claim_reason = db.claim_daily_execution(
        aid,
        run_date,
        target_count,
        trigger_source=trigger_source,
        tz_name=settings.app_timezone,
    )
    if not acquired:
        accepted_now = len(db.get_today_accepted_slugs(run_date, account_id=aid))
        attempted_now = len(db.get_today_latest_per_problem(run_date, account_id=aid))
        if claim_reason == "already_completed_today":
            ret_status = "completed"
            msg = f"[{acct_name}] Daily target already met ({accepted_now}/{target_count} Accepted today)."
            batch_status = "completed"
        elif claim_reason == "already_running":
            ret_status = "already_running"
            msg = f"[{acct_name}] Daily execution is already active in another process."
            batch_status = "running"
        else:
            ret_status = "skipped_already_executed"
            msg = (
                f"[{acct_name}] Daily execution already recorded today "
                f"(status={daily_row.get('status')}, accepted={accepted_now}/{target_count}); "
                "skipping duplicate automatic trigger."
            )
            batch_status = "skipped"
        acct_log.info(msg)
        _update_batch(
            completed=accepted_now,
            remaining=max(0, target_count - accepted_now),
            acct_status=batch_status,
            acct_msg=msg,
        )
        return RunSummary(
            run_id=None,
            run_date=run_date,
            status=ret_status,
            attempted=attempted_now,
            accepted=accepted_now,
            target=target_count,
            message=msg,
            account_id=aid,
            account_name=acct_name,
        )

    is_recovering = claim_reason == "recovering_interrupted"
    run_id = db.create_run(
        run_date=run_date,
        trigger_source=trigger_source,
        target_count=target_count,
        account_id=aid,
    )

    _update_batch(
        current_problem="",
        completed=len(db.get_today_accepted_slugs(run_date, account_id=aid)),
        remaining=max(0, target_count - len(db.get_today_accepted_slugs(run_date, account_id=aid))),
        acct_status="running",
        acct_msg="Recovering interrupted run..." if is_recovering else "Starting...",
    )
    set_automation_state(
        db,
        status="running",
        message=f"[{acct_name}] {'Recovering interrupted' if is_recovering else 'Starting'} LeetCode C automation...",
        mode=mode_label,
        account_id=aid,
        account_name=acct_name,
        batch_progress=batch_progress,
        tz_name=settings.app_timezone,
    )

    blockers: list[str] = []
    final_status = "completed"
    summary_msg = ""
    report_path = ""
    ready_count = 0
    total_today_accepted = len(db.get_today_accepted_slugs(run_date, account_id=aid))
    last_problem_id_seen = str(daily_row.get("last_problem_id") or "")

    def refresh_report(status_label: str) -> str:
        attempts = db.get_today_latest_per_problem(run_date, account_id=aid)
        path = generate_daily_report(
            run_date=run_date,
            attempts=attempts,
            run_status=status_label,
            blockers=blockers,
            tz_name=settings.app_timezone,
            account_id=aid,
            account_name=acct_name,
            is_default_account=is_default,
        )
        return str(path)

    try:
        # 1. Verify AI configuration before opening Chrome
        if not settings.is_ai_configured():
            msg = settings.ai_setup_message()
            blockers.append(msg)
            final_status = "config_error"
            summary_msg = msg
            set_automation_state(
                db,
                status="failed",
                message=msg,
                mode=mode_label,
                account_id=aid,
                account_name=acct_name,
                batch_progress=batch_progress,
                tz_name=settings.app_timezone,
            )
            report_path = refresh_report(final_status)
            finished_iso = now_in_app_tz(settings.app_timezone).isoformat(timespec="seconds")
            db.update_run(
                run_id,
                status=final_status,
                finished_at=finished_iso,
                summary=msg,
                error_message=msg,
                report_path=report_path,
            )
            db.update_account(aid, last_run_at=finished_iso, last_run_status=final_status, last_error=msg)
            return RunSummary(
                run_id=run_id,
                run_date=run_date,
                status=final_status,
                attempted=0,
                accepted=total_today_accepted,
                target=target_count,
                message=msg,
                report_path=report_path,
                account_id=aid,
                account_name=acct_name,
            )

        # 2. Check today's already-accepted progress strictly from genuine Accepted verdicts
        today_latest = db.get_today_latest_per_problem(run_date, account_id=aid)
        today_accepted = db.get_today_accepted_slugs(run_date, account_id=aid)
        today_attempted_slugs = {r["title_slug"] for r in today_latest}

        if len(today_accepted) >= target_count:
            summary_msg = (
                f"[{acct_name}] Daily target already met ({len(today_accepted)}/{target_count} Accepted today)."
            )
            _update_batch(completed=len(today_accepted), remaining=0, acct_status="completed", acct_msg=summary_msg)
            set_automation_state(
                db,
                status="accepted",
                message=summary_msg,
                mode=mode_label,
                account_id=aid,
                account_name=acct_name,
                batch_progress=batch_progress,
                tz_name=settings.app_timezone,
            )
            report_path = refresh_report("completed")
            finished_iso = now_in_app_tz(settings.app_timezone).isoformat(timespec="seconds")
            db.update_run(
                run_id,
                status="completed",
                finished_at=finished_iso,
                attempted_count=0,
                accepted_count=len(today_accepted),
                summary=summary_msg,
                report_path=report_path,
            )
            db.update_account(aid, last_run_at=finished_iso, last_run_status="completed", last_error="")
            return RunSummary(
                run_id=run_id,
                run_date=run_date,
                status="completed",
                attempted=0,
                accepted=len(today_accepted),
                target=target_count,
                message=summary_msg,
                report_path=report_path,
                account_id=aid,
                account_name=acct_name,
            )

        # 3. Open this account's isolated Chrome profile
        ai_engine = AISolutionEngine(settings)
        run_attempted = 0
        run_completed = 0
        consec_gen_failures = 0
        run_start_mono = time.monotonic()
        max_exec_secs = max(60, int(settings.max_execution_minutes) * 60)
        max_run_attempts = int(settings.max_attempts_per_daily_run)
        max_consec_gen_fail = int(settings.max_consecutive_gen_failures)
        max_net_retries = int(settings.max_network_retries)

        with open_persistent_chrome(headless=False, profile_dir=profile_dir) as (_pw, _ctx, page):
            def _verify_login() -> Any:
                sess = check_login_status(page, navigate_home=True)
                record_session_status(db, sess, account_id=aid)
                if sess.challenge_detected:
                    raise ChallengeBlockedError(sess.challenge_reason or sess.message)
                return sess

            session = _run_step_with_captcha_pause(
                lambda: _call_with_network_backoff(
                    _verify_login,
                    max_retries=max_net_retries,
                    log=acct_log,
                    step_label="login verification",
                ),
                page=page,
                db=db,
                mode=mode_label,
                resume_status="running",
                resume_message=f"[{acct_name}] Checking LeetCode session...",
                account_id=aid,
                account_name=acct_name,
                run_id=run_id,
                batch_progress=batch_progress,
                tz_name=settings.app_timezone,
            )

            if not session.logged_in:
                msg = (
                    f"[{acct_name}] LeetCode login session is missing or expired. "
                    "Click 'Connect / Login' for this account."
                )
                blockers.append(msg)
                final_status = "login_required"
                summary_msg = msg
                _update_batch(acct_status="login_required", acct_msg=msg)
                set_automation_state(
                    db,
                    status="failed",
                    message=msg,
                    mode=mode_label,
                    account_id=aid,
                    account_name=acct_name,
                    batch_progress=batch_progress,
                    tz_name=settings.app_timezone,
                )
                report_path = refresh_report(final_status)
                finished_iso = now_in_app_tz(settings.app_timezone).isoformat(timespec="seconds")
                db.update_run(
                    run_id,
                    status=final_status,
                    finished_at=finished_iso,
                    summary=msg,
                    error_message=msg,
                    report_path=report_path,
                )
                db.update_account(aid, last_run_at=finished_iso, last_run_status=final_status, last_error=msg)
                send_windows_notification(
                    f"LeetCode Autopilot: Login Needed ({acct_name})",
                    "Session expired. Click Connect / Login in Account Manager.",
                    level="warning",
                )
                return RunSummary(
                    run_id=run_id,
                    run_date=run_date,
                    status=final_status,
                    attempted=0,
                    accepted=len(db.get_today_accepted_slugs(run_date, account_id=aid)),
                    target=target_count,
                    message=msg,
                    report_path=report_path,
                    account_id=aid,
                    account_name=acct_name,
                )

            # Safeguard: Account mismatch detection before touching any problems
            expected_user = str(account.get("leetcode_username") or "").strip()
            actual_user = str(getattr(session, "username", "") or "").strip()
            if expected_user and actual_user and expected_user.lower() != actual_user.lower():
                msg = (
                    f"[{acct_name}] Account mismatch detected: expected '{expected_user}', "
                    f"but Chrome is logged in as '{actual_user}'. Stopping safely without submitting."
                )
                blockers.append(msg)
                final_status = "account_mismatch"
                summary_msg = msg
                _update_batch(acct_status="failed", acct_msg=msg)
                set_automation_state(
                    db,
                    status="failed",
                    message=msg,
                    mode=mode_label,
                    account_id=aid,
                    account_name=acct_name,
                    batch_progress=batch_progress,
                    tz_name=settings.app_timezone,
                )
                report_path = refresh_report(final_status)
                finished_iso = now_in_app_tz(settings.app_timezone).isoformat(timespec="seconds")
                db.update_run(
                    run_id,
                    status=final_status,
                    finished_at=finished_iso,
                    summary=msg,
                    error_message=msg,
                    report_path=report_path,
                )
                db.update_account(aid, last_run_at=finished_iso, last_run_status=final_status, last_error=msg)
                return RunSummary(
                    run_id=run_id,
                    run_date=run_date,
                    status=final_status,
                    attempted=0,
                    accepted=len(db.get_today_accepted_slugs(run_date, account_id=aid)),
                    target=target_count,
                    message=msg,
                    report_path=report_path,
                    account_id=aid,
                    account_name=acct_name,
                )

            # Safe interruption recovery: reconcile any uncertain submitted attempts without re-submitting
            unresolved_reconciliation = False
            if is_recovering:
                uncertain_attempts = [
                    r
                    for r in today_latest
                    if str(r.get("submission_id") or "").strip()
                    and str(r.get("submission_status") or "") in ("SUBMITTED", "Judging", "Submitting")
                ]
                audit_mgr = _workflow_audit_mgr(db, settings)
                for uatt in uncertain_attempts:
                    sid = str(uatt["submission_id"]).strip()
                    uatt_id = int(uatt["id"])
                    acct_log.info("Recovery checking uncertain submission_id=%s for %s", sid, uatt.get("title_slug"))
                    rec = _call_with_network_backoff(
                        lambda s=sid: check_existing_submission_verdict(page, s),
                        max_retries=max_net_retries,
                        log=acct_log,
                        step_label=f"recovery check submission {sid}",
                    )
                    if rec.verdict and rec.verdict != "Unverified (Timeout)":
                        mapped_rec_status = map_verdict_to_submission_status(rec.verdict)
                        db.update_attempt(
                            uatt_id,
                            verdict=rec.verdict,
                            submission_status=mapped_rec_status,
                            runtime_ms=rec.runtime_ms,
                            memory_mb=rec.memory_mb,
                            error_details=rec.error_details,
                        )
                        audit_mgr._record_audit(
                            account_id=aid,
                            attempt_id=uatt_id,
                            problem_id=str(uatt.get("problem_id") or ""),
                            title_slug=str(uatt.get("title_slug") or ""),
                            problem_title=str(uatt.get("title") or ""),
                            problem_url=str(uatt.get("problem_url") or ""),
                            status=map_verdict_to_state(rec.verdict),
                            validation_result="interruption_reconciled",
                            submission_authorization="automated_recovery",
                            submission_result=f"{rec.verdict} (id={sid})",
                            error_details=rec.error_details,
                        )
                        db.sync_daily_execution_counts(
                            aid,
                            run_date,
                            last_problem_id=str(uatt.get("problem_id") or ""),
                            tz_name=settings.app_timezone,
                        )
                    else:
                        msg = (
                            f"[{acct_name}] Recovery paused: submission ID {sid} for "
                            f"{uatt.get('title')} is still unverified and requires reconciliation before continuing."
                        )
                        blockers.append(msg)
                        final_status = "needs_reconciliation"
                        summary_msg = msg
                        unresolved_reconciliation = True
                        break

            # Refresh accepted & excluded sets after any recovery reconciliation
            today_accepted = db.get_today_accepted_slugs(run_date, account_id=aid)
            acct_log.info(
                "Authenticated as '%s'. Adaptive loop starting (%d/%d Accepted today, allow_auto_submit=%s)...",
                session.username,
                len(today_accepted),
                target_count,
                allow_auto_submit,
            )

            # 4. Adaptive problem-solving loop strictly isolated to THIS account's history
            excluded_slugs = (
                set(db.get_solved_slugs(account_id=aid))
                if allow_retries
                else set(db.get_attempted_slugs(account_id=aid))
            )
            excluded_slugs |= set(today_attempted_slugs) | set(today_accepted)
            seen_in_this_run: set[str] = set()
            candidate_queue: list[ProblemCandidate] = []

            while not unresolved_reconciliation:
                accepted_slugs_now = db.get_today_accepted_slugs(run_date, account_id=aid)
                accepted_today = len(accepted_slugs_now)
                excluded_slugs |= accepted_slugs_now | seen_in_this_run

                if accepted_today >= target_count:
                    final_status = "completed"
                    break
                if not allow_auto_submit and (accepted_today + ready_count) >= target_count:
                    final_status = "completed"
                    break
                if is_stop_requested():
                    final_status = "cancelled"
                    blockers.append("Run cancelled by user via Stop button.")
                    break
                if run_attempted >= max_run_attempts:
                    final_status = "max_attempts_reached"
                    msg = (
                        f"[{acct_name}] Stopped after reaching MAX_ATTEMPTS_PER_DAILY_RUN={max_run_attempts} "
                        f"({accepted_today}/{target_count} Accepted)."
                    )
                    blockers.append(msg)
                    summary_msg = msg
                    break
                if (time.monotonic() - run_start_mono) >= max_exec_secs:
                    final_status = "timeout"
                    msg = (
                        f"[{acct_name}] Stopped after reaching MAX_EXECUTION_MINUTES={settings.max_execution_minutes}m "
                        f"({accepted_today}/{target_count} Accepted)."
                    )
                    blockers.append(msg)
                    summary_msg = msg
                    break
                if consec_gen_failures >= max_consec_gen_fail:
                    final_status = "generation_failures_limit"
                    msg = (
                        f"[{acct_name}] Stopped after {consec_gen_failures} consecutive AI generation failures "
                        f"({accepted_today}/{target_count} Accepted)."
                    )
                    blockers.append(msg)
                    summary_msg = msg
                    break

                if not candidate_queue:
                    progress_now = accepted_today if allow_auto_submit else (accepted_today + ready_count)
                    remaining_goal = max(1, target_count - progress_now)
                    fetch_count = min(remaining_goal + 4, max(1, max_run_attempts - run_attempted))
                    diff_targets = plan_difficulty_targets(
                        total_accepted=db.get_total_accepted_count(account_id=aid),
                        count=fetch_count,
                        difficulty_mode=difficulty_mode,
                    )
                    fetched = _run_step_with_captcha_pause(
                        lambda dt=diff_targets, ex=set(excluded_slugs): _call_with_network_backoff(
                            lambda: fetch_unsolved_candidates(
                                page,
                                excluded_slugs=ex,
                                difficulty_targets=dt,
                            ),
                            max_retries=max_net_retries,
                            log=acct_log,
                            step_label="fetching unsolved candidates",
                        ),
                        page=page,
                        db=db,
                        mode=mode_label,
                        resume_status="running",
                        resume_message=f"[{acct_name}] Selecting next unsolved problem...",
                        account_id=aid,
                        account_name=acct_name,
                        run_id=run_id,
                        batch_progress=batch_progress,
                        tz_name=settings.app_timezone,
                    )
                    candidate_queue = [
                        c for c in (fetched or []) if c.title_slug not in excluded_slugs
                    ]
                    if not candidate_queue:
                        msg = (
                            f"[{acct_name}] Eligible problem pool exhausted: "
                            f"{accepted_today}/{target_count} Accepted ({max(0, target_count - accepted_today)} remaining)."
                        )
                        blockers.append(msg)
                        final_status = "problem_pool_exhausted"
                        summary_msg = msg
                        break

                cand = candidate_queue.pop(0)
                if cand.title_slug in excluded_slugs:
                    continue
                seen_in_this_run.add(cand.title_slug)
                excluded_slugs.add(cand.title_slug)

                prob_label = f"{cand.problem_id}. {cand.title}"
                last_problem_id_seen = str(cand.problem_id or "")
                acct_log.info("Opening %s (%s)", prob_label, cand.difficulty)
                _update_batch(
                    current_problem=prob_label,
                    completed=accepted_today if allow_auto_submit else run_completed,
                    remaining=max(0, target_count - (accepted_today if allow_auto_submit else ready_count)),
                    acct_msg=f"Opening {prob_label}...",
                )
                set_automation_state(
                    db,
                    status="running",
                    message=f"[{acct_name}] Opening {prob_label}...",
                    mode=mode_label,
                    problem_title=prob_label,
                    account_id=aid,
                    account_name=acct_name,
                    batch_progress=batch_progress,
                    tz_name=settings.app_timezone,
                )
                details = _run_step_with_captcha_pause(
                    lambda c=cand: _call_with_network_backoff(
                        lambda: open_and_read_problem(page, c),
                        max_retries=max_net_retries,
                        log=acct_log,
                        step_label=f"reading {prob_label}",
                    ),
                    page=page,
                    db=db,
                    mode=mode_label,
                    resume_status="running",
                    resume_message=f"[{acct_name}] Reading {prob_label}...",
                    account_id=aid,
                    account_name=acct_name,
                    problem_title=prob_label,
                    run_id=run_id,
                    batch_progress=batch_progress,
                    tz_name=settings.app_timezone,
                )
                if details is None:
                    continue

                run_attempted += 1
                attempt_id = db.create_attempt(
                    run_id=run_id,
                    problem_id=details.problem_id,
                    title_slug=details.title_slug,
                    title=details.title,
                    difficulty=details.difficulty,
                    problem_url=details.problem_url,
                    date_selected=run_date,
                    verdict="Generating",
                    submission_status="Generating",
                    account_id=aid,
                )

                try:
                    set_automation_state(
                        db,
                        status="generating_solution",
                        message=f"[{acct_name}] Generating GNU C11 solution for {prob_label}...",
                        mode=mode_label,
                        problem_title=prob_label,
                        account_id=aid,
                        account_name=acct_name,
                        batch_progress=batch_progress,
                        tz_name=settings.app_timezone,
                    )
                    solution = ai_engine.generate_c_solution(
                        problem_id=details.problem_id,
                        title=details.title,
                        difficulty=details.difficulty,
                        statement=details.statement_text,
                        starter_code=details.c_starter_code,
                        sample_tests=details.sample_tests,
                    )
                    consec_gen_failures = 0
                    db.update_attempt(
                        attempt_id,
                        c_solution=solution.c_code,
                        complexity_notes=solution.complexity_summary(),
                        verdict="Testing",
                        submission_status="Testing",
                    )

                    set_automation_state(
                        db,
                        status="testing_solution",
                        message=f"[{acct_name}] Testing GNU C11 solution for {prob_label}...",
                        mode=mode_label,
                        problem_title=prob_label,
                        account_id=aid,
                        account_name=acct_name,
                        batch_progress=batch_progress,
                        tz_name=settings.app_timezone,
                    )

                    def _prepare_and_run_sample() -> ExecutionResult:
                        if details.title_slug not in (page.url or ""):
                            open_problem_page(page, details.problem_url)
                        select_c_language(page)
                        verify_c_language_selected(page, context="post_select")
                        inject_c_code_into_editor(page, solution.c_code)
                        verify_c_language_selected(page, context="before_sample_run")
                        return run_sample_tests(page, details.title_slug)

                    sample_res = _run_step_with_captcha_pause(
                        _prepare_and_run_sample,
                        page=page,
                        db=db,
                        mode=mode_label,
                        resume_status="testing_solution",
                        resume_message=f"[{acct_name}] Testing preserved GNU C11 solution for {prob_label}...",
                        account_id=aid,
                        account_name=acct_name,
                        problem_title=prob_label,
                        run_id=run_id,
                        attempt_id=attempt_id,
                        batch_progress=batch_progress,
                        tz_name=settings.app_timezone,
                    )

                    fix_attempts = 0
                    static_repairs = int(getattr(ai_engine, "last_static_repairs", 0) or 0)
                    fix_cap = min(max_fix, max(0, MAX_CORRECTION_ATTEMPTS - static_repairs))
                    while (
                        not sample_res.passed
                        and fix_attempts < fix_cap
                        and sample_res.verdict in ("Compile Error", "Wrong Answer", "Runtime Error", "Time Limit Exceeded")
                    ):
                        if is_stop_requested():
                            break
                        fix_attempts += 1
                        db.update_attempt(attempt_id, verdict="Generating", submission_status="Generating")
                        set_automation_state(
                            db,
                            status="generating_solution",
                            message=f"[{acct_name}] Repairing C solution ({fix_attempts}/{fix_cap}) for {prob_label}...",
                            mode=mode_label,
                            problem_title=prob_label,
                            account_id=aid,
                            account_name=acct_name,
                            batch_progress=batch_progress,
                            tz_name=settings.app_timezone,
                        )
                        solution = ai_engine.repair_c_solution(
                            problem_id=details.problem_id,
                            title=details.title,
                            starter_code=details.c_starter_code,
                            previous_code=solution.c_code,
                            error_feedback=f"LeetCode sample test verdict: {sample_res.verdict}\n{sample_res.error_details}",
                        )
                        db.update_attempt(
                            attempt_id,
                            c_solution=solution.c_code,
                            complexity_notes=solution.complexity_summary(),
                            verdict="Testing",
                            submission_status="Testing",
                        )
                        set_automation_state(
                            db,
                            status="testing_solution",
                            message=f"[{acct_name}] Re-testing repaired GNU C11 solution for {prob_label}...",
                            mode=mode_label,
                            problem_title=prob_label,
                            account_id=aid,
                            account_name=acct_name,
                            batch_progress=batch_progress,
                            tz_name=settings.app_timezone,
                        )
                        sample_res = _run_step_with_captcha_pause(
                            _prepare_and_run_sample,
                            page=page,
                            db=db,
                            mode=mode_label,
                            resume_status="testing_solution",
                            resume_message=f"[{acct_name}] Re-testing preserved C solution for {prob_label}...",
                            account_id=aid,
                            account_name=acct_name,
                            problem_title=prob_label,
                            run_id=run_id,
                            attempt_id=attempt_id,
                            batch_progress=batch_progress,
                            tz_name=settings.app_timezone,
                        )

                    db.update_attempt(
                        attempt_id,
                        sample_test_status="passed" if sample_res.passed else "failed",
                        sample_test_output=sample_res.error_details or sample_res.raw_output or sample_res.verdict,
                        runtime_ms=sample_res.runtime_ms,
                        memory_mb=sample_res.memory_mb,
                    )

                    if is_stop_requested():
                        db.update_attempt(
                            attempt_id,
                            verdict="Cancelled",
                            submission_status="Submission Failed",
                            error_details="Cancelled before completion.",
                        )
                        final_status = "cancelled"
                        blockers.append("Run cancelled by user.")
                        break

                    qc_res = run_quality_control_checks(
                        solution,
                        starter_code=details.c_starter_code,
                        sample_passed=sample_res.passed,
                        sample_feedback=sample_res.error_details or sample_res.verdict,
                    )
                    if not sample_res.passed or not qc_res.valid:
                        err_msg = (
                            "; ".join(qc_res.errors)
                            if not qc_res.valid and sample_res.passed
                            else f"Quality control / sample test rejected ({sample_res.verdict}) after {fix_attempts + int(getattr(ai_engine, 'last_static_repairs', 0) or 0)} correction attempt(s)."
                        )
                        mapped_fail_status = (
                            map_verdict_to_submission_status(sample_res.verdict)
                            if not sample_res.passed
                            else "Submission Failed"
                        )
                        db.update_attempt(
                            attempt_id,
                            verdict=f"Sample Failed ({sample_res.verdict})" if not sample_res.passed else "Quality Rejected",
                            submission_status=mapped_fail_status,
                            error_details=sample_res.error_details or err_msg,
                        )
                        acct_log.warning("%s: %s", details.title_slug, err_msg)
                    else:
                        db.update_attempt(attempt_id, submission_status="Sample Tests Passed")
                        if not allow_auto_submit:
                            # ToS-safe Generate & Sample-Test mode: stage for user review & explicit confirmation
                            ready_count += 1
                            run_completed += 1
                            db.update_attempt(
                                attempt_id,
                                verdict="Awaiting Submission Approval",
                                submission_status="Awaiting Submission Approval",
                                error_details="",
                            )
                            acct_log.info("[AWAITING SUBMISSION APPROVAL] %s (sample tests passed)", prob_label)
                        elif is_contest_url(details.problem_url):
                            err_msg = "Contest submissions are not permitted via automation."
                            db.update_attempt(
                                attempt_id,
                                verdict="Submission Failed",
                                submission_status="Submission Failed",
                                error_details=err_msg,
                            )
                            acct_log.warning("%s: %s", details.title_slug, err_msg)
                        else:
                            code_hash = compute_code_hash(solution.c_code)
                            is_dup, dup_reason = db.has_duplicate_or_existing_submission(
                                account_id=aid,
                                title_slug=details.title_slug,
                                code_hash=code_hash,
                                attempt_id=attempt_id,
                            )
                            if is_dup:
                                db.update_attempt(
                                    attempt_id,
                                    verdict="Submission Failed",
                                    submission_status="Submission Failed",
                                    error_details=dup_reason,
                                )
                                acct_log.warning("%s skipped submission: %s", details.title_slug, dup_reason)
                            else:
                                audit_mgr = _workflow_audit_mgr(db, settings)
                                db.update_attempt(attempt_id, verdict="Submitting", submission_status="Submitting")

                                def _on_workflow_judging(sid: str) -> None:
                                    sub_url = f"https://leetcode.com/submissions/detail/{sid}/" if sid else ""
                                    db.update_attempt(
                                        attempt_id,
                                        submission_id=sid,
                                        submission_url=sub_url,
                                        submission_status="Judging",
                                        verdict="Judging",
                                    )
                                    if sid:
                                        audit_mgr._record_audit(
                                            account_id=aid,
                                            attempt_id=attempt_id,
                                            problem_id=details.problem_id,
                                            title_slug=details.title_slug,
                                            problem_title=details.title,
                                            problem_url=details.problem_url,
                                            status=SubmissionState.SUBMITTED,
                                            validation_result="sample_tests_passed",
                                            submission_authorization="automated_run",
                                            submission_result=f"submission_id={sid}",
                                        )

                                sub_res = _submit_with_captcha_pause(
                                    page=page,
                                    title_slug=details.title_slug,
                                    problem_url=details.problem_url,
                                    c_code=solution.c_code,
                                    db=db,
                                    mode=mode_label,
                                    account_id=aid,
                                    account_name=acct_name,
                                    problem_title=prob_label,
                                    run_id=run_id,
                                    attempt_id=attempt_id,
                                    tz_name=settings.app_timezone,
                                    on_judging=_on_workflow_judging,
                                )
                                if sub_res.submission_id and sub_res.verdict == "Unverified (Timeout)":
                                    try:
                                        recovered = check_existing_submission_verdict(page, sub_res.submission_id)
                                        if recovered.verdict and recovered.verdict != "Unverified (Timeout)":
                                            sub_res = recovered
                                    except ChallengeBlockedError:
                                        pass
                                    except Exception as exc:
                                        acct_log.warning("Timeout detail check failed for id=%s: %s", sub_res.submission_id, exc)

                                if sub_res.submission_id and sub_res.verdict == "Unverified (Timeout)":
                                    mapped_status = "SUBMITTED"
                                    audit_state = SubmissionState.SUBMITTED
                                    err_detail = (
                                        f"Submission ID {sub_res.submission_id} confirmed, verdict polling timed out. "
                                        "Use Recover / Check Result without re-submitting."
                                    )
                                else:
                                    mapped_status = map_verdict_to_submission_status(sub_res.verdict)
                                    audit_state = map_verdict_to_state(sub_res.verdict)
                                    err_detail = sub_res.error_details

                                db.update_attempt(
                                    attempt_id,
                                    submission_id=sub_res.submission_id,
                                    submission_url=sub_res.submission_url,
                                    verdict=sub_res.verdict,
                                    submission_status=mapped_status,
                                    runtime_ms=sub_res.runtime_ms,
                                    memory_mb=sub_res.memory_mb,
                                    error_details=err_detail,
                                )
                                audit_mgr._record_audit(
                                    account_id=aid,
                                    attempt_id=attempt_id,
                                    problem_id=details.problem_id,
                                    title_slug=details.title_slug,
                                    problem_title=details.title,
                                    problem_url=details.problem_url,
                                    status=audit_state,
                                    validation_result="sample_tests_passed",
                                    submission_authorization="automated_run",
                                    submission_result=(
                                        f"{sub_res.verdict} (id={sub_res.submission_id}, {sub_res.runtime_ms or '-'}, {sub_res.memory_mb or '-'})"
                                        if sub_res.submission_id
                                        else sub_res.verdict
                                    ),
                                    error_details=err_detail,
                                )
                                if sub_res.passed:
                                    run_completed += 1
                                    acct_log.info("[ACCEPTED] %s (%s, %s)", prob_label, sub_res.runtime_ms, sub_res.memory_mb)
                                else:
                                    acct_log.warning("[%s] %s: %s", sub_res.verdict, prob_label, err_detail[:200])

                    acc_now = len(db.get_today_accepted_slugs(run_date, account_id=aid))
                    prog_now = acc_now if allow_auto_submit else (acc_now + ready_count)
                    _update_batch(
                        current_problem=prob_label,
                        completed=prog_now,
                        remaining=max(0, target_count - prog_now),
                    )
                except LanguageSelectionError as exc:
                    db.update_attempt(attempt_id, verdict="Language Error", submission_status="Submission Failed", error_details=str(exc))
                    raise
                except RateLimitError as exc:
                    db.update_attempt(attempt_id, verdict="Rate Limited", submission_status="Submission Failed", error_details=str(exc))
                    raise
                except ContestRestrictedError as exc:
                    db.update_attempt(attempt_id, verdict="Contest Restricted", submission_status="Submission Failed", error_details=str(exc))
                    acct_log.warning("Contest blocked on %s: %s", details.title_slug, exc)
                except RunCancelledError as exc:
                    db.update_attempt(attempt_id, verdict="Cancelled", submission_status="Submission Failed", error_details=str(exc))
                    raise
                except VerificationUnresolvedError as exc:
                    db.update_attempt(attempt_id, verdict="Verification Unresolved", submission_status="Submission Failed", error_details=str(exc))
                    raise
                except (AIProviderError, AIConfigError) as exc:
                    consec_gen_failures += 1
                    acct_log.error("AI error on %s (%d consecutive): %s", details.title_slug, consec_gen_failures, exc)
                    db.update_attempt(attempt_id, verdict="AI Error", submission_status="Submission Failed", error_details=str(exc))
                except TransientNetworkError as exc:
                    acct_log.warning("Network error on %s: %s", details.title_slug, exc)
                    db.update_attempt(attempt_id, verdict="Network Error", submission_status="Submission Failed", error_details=str(exc))
                except Exception as exc:
                    acct_log.exception("Error processing %s: %s", details.title_slug, exc)
                    db.update_attempt(attempt_id, verdict="Error", submission_status="Submission Failed", error_details=str(exc))
                finally:
                    accepted_now = len(db.get_today_accepted_slugs(run_date, account_id=aid))
                    total_today_accepted = accepted_now
                    db.update_run(
                        run_id,
                        attempted_count=run_attempted,
                        accepted_count=accepted_now,
                    )
                    db.sync_daily_execution_counts(
                        aid,
                        run_date,
                        daily_target=target_count,
                        last_problem_id=last_problem_id_seen,
                        mark_completed_if_reached=True,
                        tz_name=settings.app_timezone,
                    )
                    refresh_report("running")

    except VerificationUnresolvedError as exc:
        final_status = "verification_unresolved"
        summary_msg = str(exc)
        blockers.append(summary_msg)
        set_automation_state(
            db,
            status="failed",
            message=summary_msg,
            mode=mode_label,
            account_id=aid,
            account_name=acct_name,
            batch_progress=batch_progress,
            tz_name=settings.app_timezone,
        )
        acct_log.warning(summary_msg)
    except RateLimitError as exc:
        final_status = "rate_limited"
        summary_msg = f"[{acct_name}] Rate limited by LeetCode; paused safely: {exc}"
        blockers.append(summary_msg)
        set_automation_state(
            db,
            status="failed",
            message=summary_msg,
            mode=mode_label,
            account_id=aid,
            account_name=acct_name,
            batch_progress=batch_progress,
            tz_name=settings.app_timezone,
        )
        acct_log.warning(summary_msg)
    except TransientNetworkError as exc:
        final_status = "network_error"
        summary_msg = f"[{acct_name}] Temporary network failure persisted after {settings.max_network_retries} retries: {exc}"
        blockers.append(summary_msg)
        set_automation_state(
            db,
            status="failed",
            message=summary_msg,
            mode=mode_label,
            account_id=aid,
            account_name=acct_name,
            batch_progress=batch_progress,
            tz_name=settings.app_timezone,
        )
        acct_log.warning(summary_msg)
    except RunCancelledError as exc:
        final_status = "cancelled"
        summary_msg = str(exc)
        blockers.append(summary_msg)
        set_automation_state(
            db,
            status="cancelled",
            message=summary_msg,
            mode=mode_label,
            account_id=aid,
            account_name=acct_name,
            batch_progress=batch_progress,
            tz_name=settings.app_timezone,
        )
        acct_log.info(summary_msg)
    except LanguageSelectionError as exc:
        final_status = "language_error"
        summary_msg = f"[{acct_name}] Stopped: {exc}"
        blockers.append(summary_msg)
        set_automation_state(
            db,
            status="failed",
            message=summary_msg,
            mode=mode_label,
            account_id=aid,
            account_name=acct_name,
            batch_progress=batch_progress,
            tz_name=settings.app_timezone,
        )
        acct_log.error(summary_msg)
        send_windows_notification(
            f"LeetCode Autopilot: C Language Error ({acct_name})",
            "Could not select/verify C in LeetCode Monaco editor. Run stopped.",
            level="error",
        )
    except BrowserConflictError as exc:
        final_status = "browser_conflict"
        summary_msg = str(exc)
        blockers.append(summary_msg)
        set_automation_state(
            db,
            status="failed",
            message=summary_msg,
            mode=mode_label,
            account_id=aid,
            account_name=acct_name,
            batch_progress=batch_progress,
            tz_name=settings.app_timezone,
        )
        acct_log.warning(summary_msg)
    except Exception as exc:
        final_status = "error"
        summary_msg = f"[{acct_name}] Run failed: {exc}"
        blockers.append(summary_msg)
        set_automation_state(
            db,
            status="failed",
            message=summary_msg,
            mode=mode_label,
            account_id=aid,
            account_name=acct_name,
            batch_progress=batch_progress,
            tz_name=settings.app_timezone,
        )
        acct_log.exception("Unhandled error during account run: %s", exc)
        send_windows_notification(
            f"LeetCode Autopilot: Run Error ({acct_name})",
            str(exc)[:180],
            level="error",
        )
    finally:
        total_today_accepted = len(db.get_today_accepted_slugs(run_date, account_id=aid))
        total_today_attempted = len(db.get_today_latest_per_problem(run_date, account_id=aid))
        if not summary_msg:
            if allow_auto_submit:
                summary_msg = (
                    f"[{acct_name}] Finished ({final_status}): {total_today_accepted}/{target_count} Accepted today "
                    f"({total_today_attempted} attempted)."
                )
            else:
                summary_msg = (
                    f"[{acct_name}] Staged {ready_count} solution(s) awaiting manual submission "
                    f"({total_today_accepted}/{target_count} genuine Accepted today)."
                )
        finished_iso = now_in_app_tz(settings.app_timezone).isoformat(timespec="seconds")

        if total_today_accepted >= target_count:
            end_daily_status = "TARGET_COMPLETED"
            completed_iso = finished_iso
        elif final_status == "login_required":
            end_daily_status = "PAUSED_FOR_AUTHENTICATION"
            completed_iso = ""
        elif final_status == "verification_unresolved":
            end_daily_status = "PAUSED_FOR_CAPTCHA"
            completed_iso = ""
        elif final_status == "problem_pool_exhausted":
            end_daily_status = "PROBLEM_POOL_EXHAUSTED"
            completed_iso = finished_iso
        elif final_status == "needs_reconciliation":
            end_daily_status = "RECOVERING"
            completed_iso = ""
        elif not allow_auto_submit and ready_count > 0 and final_status == "completed":
            # Never mark TARGET_COMPLETED without genuine Accepted verdicts >= target_count
            end_daily_status = "WAITING_FOR_DAILY_RUN"
            completed_iso = ""
        else:
            end_daily_status = "FAILED"
            completed_iso = ""

        db.sync_daily_execution_counts(
            aid,
            run_date,
            daily_target=target_count,
            last_problem_id=last_problem_id_seen,
            mark_completed_if_reached=True,
            tz_name=settings.app_timezone,
        )
        db.update_daily_execution(
            aid,
            run_date,
            status=end_daily_status,
            daily_target=target_count,
            accepted_count=total_today_accepted,
            last_problem_id=last_problem_id_seen,
            error_details="\n".join(blockers),
            completed_at=completed_iso,
            owner_pid=0,
            tz_name=settings.app_timezone,
        )

        if final_status == "completed":
            set_automation_state(
                db,
                status="accepted" if total_today_accepted > 0 else ("awaiting_approval" if ready_count > 0 else "failed"),
                message=summary_msg,
                mode=mode_label,
                account_id=aid,
                account_name=acct_name,
                batch_progress=batch_progress,
                tz_name=settings.app_timezone,
            )
        _update_batch(
            completed=total_today_accepted,
            remaining=max(0, target_count - total_today_accepted),
            acct_status=final_status,
            acct_msg=summary_msg,
        )
        report_path = refresh_report(final_status)
        db.update_run(
            run_id,
            status=final_status,
            finished_at=finished_iso,
            accepted_count=total_today_accepted,
            summary=summary_msg,
            error_message="\n".join(blockers),
            report_path=report_path,
        )
        db.update_account(
            aid,
            last_run_at=finished_iso,
            last_run_status=final_status,
            last_error="\n".join(blockers),
        )

    return RunSummary(
        run_id=run_id,
        run_date=run_date,
        status=final_status,
        attempted=total_today_attempted,
        accepted=total_today_accepted,
        target=target_count,
        message=summary_msg,
        report_path=report_path,
        account_id=aid,
        account_name=acct_name,
        ready_count=ready_count,
    )


def execute_daily_run(
    trigger_source: str = "manual",
    account_id: int | None = None,
    allow_auto_submit: bool = True,
) -> RunSummary:
    """Execute daily workflow for a single account (preserving legacy single-account API)."""
    settings: Settings = load_settings()
    run_date = today_date_str(settings.app_timezone)
    db = Database()
    db.mark_stale_running_runs()

    aid = account_id if account_id is not None else db.get_default_account_id()
    acct = db.get_account(aid)
    if not acct:
        return RunSummary(
            run_id=None,
            run_date=run_date,
            status="error",
            attempted=0,
            accepted=0,
            target=settings.daily_target_count,
            message=f"Account ID {aid} not found.",
        )

    existing_lock = read_lock_info()
    if existing_lock:
        msg = (
            f"Another LeetCode Autopilot task ({existing_lock.get('mode', 'run')}) is already running "
            f"(PID {existing_lock.get('pid')}, started {existing_lock.get('started_at')})."
        )
        logger.warning("Prevented overlapping run: %s", msg)
        return RunSummary(
            run_id=None,
            run_date=run_date,
            status="already_running",
            attempted=0,
            accepted=0,
            target=int(acct.get("daily_target_count") or settings.daily_target_count),
            message=msg,
            account_id=aid,
            account_name=str(acct["display_name"]),
        )

    with acquire_run_lock(mode="run"):
        clear_stop()
        clear_resume()
        try:
            summary = _execute_account_workflow(
                db,
                settings,
                acct,
                trigger_source=trigger_source,
                allow_auto_submit=allow_auto_submit,
            )
            if summary.status in ("completed", "stopped", "cancelled"):
                send_windows_notification(
                    f"LeetCode Autopilot Finished ({summary.account_name})",
                    summary.message[:200],
                    level="info",
                )
            return summary
        finally:
            clear_stop()
            clear_resume()


def run_account(
    account_id: int,
    *,
    trigger_source: str = "manual",
    allow_auto_submit: bool = True,
) -> RunSummary:
    """Run automation for one account."""
    return execute_daily_run(
        trigger_source=trigger_source,
        account_id=account_id,
        allow_auto_submit=allow_auto_submit,
    )


def run_all_accounts(
    trigger_source: str = "manual",
    *,
    allow_auto_submit: bool = True,
) -> dict[str, Any]:
    """Run all enabled LeetCode accounts sequentially."""
    settings: Settings = load_settings()
    db = Database()
    db.mark_stale_running_runs()

    existing_lock = read_lock_info()
    if existing_lock:
        return {
            "status": "already_running",
            "message": (
                f"Another LeetCode Autopilot task ({existing_lock.get('mode', 'run')}) is already running "
                f"(PID {existing_lock.get('pid')}, started {existing_lock.get('started_at')})."
            ),
            "results": [],
        }

    enabled_accounts = db.list_accounts(enabled_only=True)
    if not enabled_accounts:
        msg = "No enabled LeetCode accounts found. Enable at least one account in Account Manager."
        set_automation_state(db, status="failed", message=msg, mode="run-all", tz_name=settings.app_timezone)
        return {"status": "error", "message": msg, "results": []}

    with acquire_run_lock(mode="run-all"):
        clear_stop()
        clear_resume()
        batch_progress: dict[str, Any] = {
            "is_batch": True,
            "active_account_id": int(enabled_accounts[0]["id"]),
            "active_account_name": str(enabled_accounts[0]["display_name"]),
            "accounts_total": len(enabled_accounts),
            "accounts_completed": 0,
            "current_problem": "",
            "problems_completed": 0,
            "problems_remaining": int(enabled_accounts[0].get("daily_target_count") or 5),
            "account_results": [
                {
                    "account_id": int(a["id"]),
                    "display_name": str(a["display_name"]),
                    "status": "pending",
                    "completed": 0,
                    "target": int(a.get("daily_target_count") or 5),
                    "message": "Queued",
                }
                for a in enabled_accounts
            ],
        }

        summaries: list[RunSummary] = []
        try:
            for idx, acct in enumerate(enabled_accounts):
                if is_stop_requested():
                    for rem in batch_progress["account_results"][idx:]:
                        rem["status"] = "cancelled"
                        rem["message"] = "Cancelled before starting."
                    break

                # Reload latest account row before starting
                fresh_acct = db.get_account(int(acct["id"])) or acct
                res = _execute_account_workflow(
                    db,
                    settings,
                    fresh_acct,
                    trigger_source=trigger_source,
                    allow_auto_submit=allow_auto_submit,
                    batch_progress=batch_progress,
                )
                summaries.append(res)
                batch_progress["accounts_completed"] = idx + 1

                if res.status == "cancelled":
                    for rem in batch_progress["account_results"][idx + 1 :]:
                        rem["status"] = "cancelled"
                        rem["message"] = "Cancelled by user."
                    break

            overall_status = "cancelled" if any(s.status == "cancelled" for s in summaries) else "completed"
            ok_accounts = sum(1 for s in summaries if s.status == "completed")
            mode_desc = "Auto-Submit mode" if allow_auto_submit else "Generate & Sample-Test mode"
            final_msg = (
                f"Sequential Run All complete: {ok_accounts}/{len(enabled_accounts)} accounts finished cleanly "
                f"({mode_desc})."
            )
            set_automation_state(
                db,
                status="cancelled" if overall_status == "cancelled" else "accepted",
                message=final_msg,
                mode="run-all",
                batch_progress=batch_progress,
                tz_name=settings.app_timezone,
            )
            send_windows_notification(
                "LeetCode Autopilot: Run All Accounts Finished",
                final_msg,
                level="info",
            )
            return {
                "status": overall_status,
                "message": final_msg,
                "results": [
                    {
                        "account_id": s.account_id,
                        "account_name": s.account_name,
                        "status": s.status,
                        "attempted": s.attempted,
                        "accepted": s.accepted,
                        "ready_count": s.ready_count,
                        "message": s.message,
                    }
                    for s in summaries
                ],
            }
        finally:
            clear_stop()
            clear_resume()


def run_test_one_problem(account_id: int | None = None) -> dict[str, Any]:
    """Select 1 unsolved Easy problem for the given account, test in C (GNU C11), and wait for approval."""
    settings = load_settings()
    db = Database()
    aid, profile_dir, acct_name = resolve_account_context(db, account_id)
    now_iso = now_in_app_tz(settings.app_timezone).isoformat(timespec="seconds")

    existing_lock = read_lock_info()
    if existing_lock:
        return {
            "status": "already_running",
            "account_id": aid,
            "message": (
                f"Another LeetCode Autopilot task ({existing_lock.get('mode', 'run')}) is already running "
                f"(PID {existing_lock.get('pid')}, started {existing_lock.get('started_at')})."
            ),
        }

    with acquire_run_lock(mode="test-one"):
        clear_stop()
        clear_resume()
        state: dict[str, Any] = {
            "account_id": aid,
            "account_name": acct_name,
            "status": "running_test",
            "language": f"{LEETCODE_LANGUAGE_NAME} ({LEETCODE_LANGUAGE_STANDARD})",
            "monaco_verified": False,
            "message": f"[{acct_name}] Selecting 1 unsolved Easy problem and preparing Chrome...",
            "updated_at": now_iso,
        }
        save_test_one_state(db, state, account_id=aid)
        set_automation_state(
            db,
            status="running",
            message=state["message"],
            mode="test-one",
            account_id=aid,
            account_name=acct_name,
            tz_name=settings.app_timezone,
        )

        try:
            gemini_settings = _resolve_gemini_test_one_settings(settings)
            ai_engine = AISolutionEngine(gemini_settings)
            acct_row = db.get_account(aid) or {}
            allow_retries = bool(acct_row.get("allow_retries", settings.allow_retries))
            max_fix = min(
                MAX_CORRECTION_ATTEMPTS,
                max(0, int(acct_row.get("max_sample_fix_attempts") if acct_row.get("max_sample_fix_attempts") is not None else settings.max_sample_fix_attempts)),
            )

            with open_persistent_chrome(headless=False, profile_dir=profile_dir) as (_pw, _ctx, page):
                def _verify_login() -> Any:
                    sess = check_login_status(page, navigate_home=True)
                    record_session_status(db, sess, account_id=aid)
                    if sess.challenge_detected:
                        raise ChallengeBlockedError(sess.challenge_reason or sess.message)
                    return sess

                session = _run_step_with_captcha_pause(
                    _verify_login,
                    page=page,
                    db=db,
                    mode="test-one",
                    resume_status="running",
                    resume_message=f"[{acct_name}] Checking LeetCode session...",
                    account_id=aid,
                    account_name=acct_name,
                    test_one_state=state,
                    tz_name=settings.app_timezone,
                )

                if not session.logged_in:
                    msg = f"[{acct_name}] LeetCode login required. Click Connect / Login for this account first."
                    state.update(
                        {
                            "status": "login_required",
                            "message": msg,
                            "updated_at": now_in_app_tz(settings.app_timezone).isoformat(timespec="seconds"),
                        }
                    )
                    save_test_one_state(db, state, account_id=aid)
                    set_automation_state(
                        db,
                        status="failed",
                        message=msg,
                        mode="test-one",
                        account_id=aid,
                        account_name=acct_name,
                        tz_name=settings.app_timezone,
                    )
                    return state

                excluded = (
                    db.get_solved_slugs(account_id=aid)
                    if allow_retries
                    else db.get_attempted_slugs(account_id=aid)
                )
                candidates = _run_step_with_captcha_pause(
                    lambda: fetch_unsolved_candidates(
                        page,
                        excluded_slugs=excluded,
                        difficulty_targets=["Easy", "Easy", "Easy", "Easy"],
                    ),
                    page=page,
                    db=db,
                    mode="test-one",
                    resume_status="running",
                    resume_message=f"[{acct_name}] Selecting 1 unsolved Easy problem...",
                    account_id=aid,
                    account_name=acct_name,
                    test_one_state=state,
                    tz_name=settings.app_timezone,
                )
                if not candidates:
                    msg = f"[{acct_name}] No unsolved Easy LeetCode problems found."
                    state.update(
                        {
                            "status": "error",
                            "message": msg,
                            "updated_at": now_in_app_tz(settings.app_timezone).isoformat(timespec="seconds"),
                        }
                    )
                    save_test_one_state(db, state, account_id=aid)
                    set_automation_state(
                        db,
                        status="failed",
                        message=msg,
                        mode="test-one",
                        account_id=aid,
                        account_name=acct_name,
                        tz_name=settings.app_timezone,
                    )
                    return state

                details = None
                for cand in candidates:
                    if is_stop_requested():
                        state.update({"status": "cancelled", "message": "Cancelled by user."})
                        save_test_one_state(db, state, account_id=aid)
                        set_automation_state(
                            db,
                            status="cancelled",
                            message="Cancelled by user.",
                            mode="test-one",
                            account_id=aid,
                            account_name=acct_name,
                            tz_name=settings.app_timezone,
                        )
                        return state
                    details = _run_step_with_captcha_pause(
                        lambda c=cand: open_and_read_problem(page, c),
                        page=page,
                        db=db,
                        mode="test-one",
                        resume_status="running",
                        resume_message=f"[{acct_name}] Opening {cand.problem_id}. {cand.title}...",
                        account_id=aid,
                        account_name=acct_name,
                        problem_title=f"{cand.problem_id}. {cand.title}",
                        test_one_state=state,
                        tz_name=settings.app_timezone,
                    )
                    if details is not None:
                        break

                if details is None:
                    msg = f"[{acct_name}] Could not load an Easy problem with C language support."
                    state.update(
                        {
                            "status": "error",
                            "message": msg,
                            "updated_at": now_in_app_tz(settings.app_timezone).isoformat(timespec="seconds"),
                        }
                    )
                    save_test_one_state(db, state, account_id=aid)
                    set_automation_state(
                        db,
                        status="failed",
                        message=msg,
                        mode="test-one",
                        account_id=aid,
                        account_name=acct_name,
                        tz_name=settings.app_timezone,
                    )
                    return state

                prob_label = f"{details.problem_id}. {details.title}"
                state.update(
                    {
                        "problem_id": details.problem_id,
                        "title_slug": details.title_slug,
                        "title": details.title,
                        "difficulty": details.difficulty,
                        "problem_url": details.problem_url,
                        "ai_provider": gemini_settings.ai_provider,
                        "ai_model": gemini_settings.ai_model,
                        "message": f"[{acct_name}] Generating GNU C11 solution for {prob_label}...",
                        "updated_at": now_in_app_tz(settings.app_timezone).isoformat(timespec="seconds"),
                    }
                )
                save_test_one_state(db, state, account_id=aid)
                set_automation_state(
                    db,
                    status="generating_solution",
                    message=state["message"],
                    mode="test-one",
                    problem_title=prob_label,
                    account_id=aid,
                    account_name=acct_name,
                    tz_name=settings.app_timezone,
                )

                solution = ai_engine.generate_c_solution(
                    problem_id=details.problem_id,
                    title=details.title,
                    difficulty=details.difficulty,
                    statement=details.statement_text,
                    starter_code=details.c_starter_code,
                    sample_tests=details.sample_tests,
                )

                state.update(
                    {
                        "c_solution": solution.c_code,
                        "complexity_notes": solution.complexity_summary(),
                        "message": f"[{acct_name}] Testing GNU C11 solution for {prob_label}...",
                        "updated_at": now_in_app_tz(settings.app_timezone).isoformat(timespec="seconds"),
                    }
                )
                save_test_one_state(db, state, account_id=aid)
                set_automation_state(
                    db,
                    status="testing_solution",
                    message=state["message"],
                    mode="test-one",
                    problem_title=prob_label,
                    account_id=aid,
                    account_name=acct_name,
                    tz_name=settings.app_timezone,
                )

                def _prepare_and_run_sample() -> ExecutionResult:
                    if details.title_slug not in (page.url or ""):
                        open_problem_page(page, details.problem_url)
                    select_c_language(page)
                    verify_c_language_selected(page, context="test_one_post_select")
                    inject_c_code_into_editor(page, solution.c_code)
                    verify_c_language_selected(page, context="test_one_before_run")
                    return run_sample_tests(page, details.title_slug)

                sample_res = _run_step_with_captcha_pause(
                    _prepare_and_run_sample,
                    page=page,
                    db=db,
                    mode="test-one",
                    resume_status="testing_solution",
                    resume_message=f"[{acct_name}] Testing preserved GNU C11 solution for {prob_label}...",
                    account_id=aid,
                    account_name=acct_name,
                    problem_title=prob_label,
                    test_one_state=state,
                    tz_name=settings.app_timezone,
                )

                fix_attempts = 0
                static_repairs = int(getattr(ai_engine, "last_static_repairs", 0) or 0)
                fix_cap = min(max_fix, max(0, MAX_CORRECTION_ATTEMPTS - static_repairs))
                while (
                    not sample_res.passed
                    and fix_attempts < fix_cap
                    and sample_res.verdict in ("Compile Error", "Wrong Answer", "Runtime Error", "Time Limit Exceeded")
                ):
                    if is_stop_requested():
                        break
                    fix_attempts += 1
                    set_automation_state(
                        db,
                        status="generating_solution",
                        message=f"[{acct_name}] Repairing C solution ({fix_attempts}/{fix_cap}) for {prob_label}...",
                        mode="test-one",
                        problem_title=prob_label,
                        account_id=aid,
                        account_name=acct_name,
                        tz_name=settings.app_timezone,
                    )
                    solution = ai_engine.repair_c_solution(
                        problem_id=details.problem_id,
                        title=details.title,
                        starter_code=details.c_starter_code,
                        previous_code=solution.c_code,
                        error_feedback=f"LeetCode sample test verdict: {sample_res.verdict}\n{sample_res.error_details}",
                    )
                    state["c_solution"] = solution.c_code
                    state["complexity_notes"] = solution.complexity_summary()
                    save_test_one_state(db, state, account_id=aid)
                    set_automation_state(
                        db,
                        status="testing_solution",
                        message=f"[{acct_name}] Re-testing repaired GNU C11 solution for {prob_label}...",
                        mode="test-one",
                        problem_title=prob_label,
                        account_id=aid,
                        account_name=acct_name,
                        tz_name=settings.app_timezone,
                    )
                    sample_res = _run_step_with_captcha_pause(
                        _prepare_and_run_sample,
                        page=page,
                        db=db,
                        mode="test-one",
                        resume_status="testing_solution",
                        resume_message=f"[{acct_name}] Re-testing preserved C solution for {prob_label}...",
                        account_id=aid,
                        account_name=acct_name,
                        problem_title=prob_label,
                        test_one_state=state,
                        tz_name=settings.app_timezone,
                    )

                ready_msg = (
                    f"[{acct_name}] Sample tests {sample_res.verdict}. Review code and click 'Approve & Submit' to submit."
                )
                state.update(
                    {
                        "status": "awaiting_approval",
                        "monaco_verified": True,
                        "c_solution": solution.c_code,
                        "complexity_notes": solution.complexity_summary(),
                        "sample_test_status": "passed" if sample_res.passed else "failed",
                        "sample_test_verdict": sample_res.verdict,
                        "sample_test_output": sample_res.error_details or sample_res.raw_output or sample_res.verdict,
                        "runtime_ms": sample_res.runtime_ms,
                        "memory_mb": sample_res.memory_mb,
                        "verdict": "Awaiting Approval",
                        "submission_id": "",
                        "submission_url": "",
                        "error_details": "" if sample_res.passed else sample_res.error_details,
                        "message": ready_msg,
                        "updated_at": now_in_app_tz(settings.app_timezone).isoformat(timespec="seconds"),
                    }
                )
                save_test_one_state(db, state, account_id=aid)
                set_automation_state(
                    db,
                    status="awaiting_approval",
                    message=ready_msg,
                    mode="test-one",
                    problem_title=prob_label,
                    account_id=aid,
                    account_name=acct_name,
                    tz_name=settings.app_timezone,
                )
                send_windows_notification(
                    f"LeetCode Autopilot: Sample Ready ({acct_name})",
                    f"{prob_label} ({sample_res.verdict}) awaiting your approval.",
                    level="info",
                )
                return state

        except (AIConfigError, AIProviderError, LanguageSelectionError, VerificationUnresolvedError, RunCancelledError, BrowserConflictError) as exc:
            if isinstance(exc, RunCancelledError):
                t1_status = "cancelled"
                auto_status = "cancelled"
            elif isinstance(exc, LanguageSelectionError):
                t1_status = "language_error"
                auto_status = "failed"
            else:
                t1_status = "error"
                auto_status = "failed"
            state.update(
                {
                    "status": t1_status,
                    "error_details": str(exc),
                    "message": str(exc),
                    "updated_at": now_in_app_tz(settings.app_timezone).isoformat(timespec="seconds"),
                }
            )
            save_test_one_state(db, state, account_id=aid)
            set_automation_state(
                db,
                status=auto_status,
                message=str(exc),
                mode="test-one",
                problem_title=str(state.get("title") or ""),
                account_id=aid,
                account_name=acct_name,
                tz_name=settings.app_timezone,
            )
            return state
        except Exception as exc:
            logger.exception("Test One Problem failed: %s", exc)
            msg = f"Test One Problem failed: {exc}"
            state.update(
                {
                    "status": "error",
                    "error_details": str(exc),
                    "message": msg,
                    "updated_at": now_in_app_tz(settings.app_timezone).isoformat(timespec="seconds"),
                }
            )
            save_test_one_state(db, state, account_id=aid)
            set_automation_state(
                db,
                status="failed",
                message=msg,
                mode="test-one",
                account_id=aid,
                account_name=acct_name,
                tz_name=settings.app_timezone,
            )
            return state
        finally:
            clear_stop()
            clear_resume()


def approve_and_submit_attempt(attempt_id: int) -> dict[str, Any]:
    """Explicitly approve and submit a single sample-tested problem_attempt on its owner account."""
    settings = load_settings()
    db = Database()
    attempt = db.get_attempt(attempt_id)
    if not attempt:
        return {"status": "error", "attempt_id": attempt_id, "message": f"Attempt #{attempt_id} not found."}

    aid, profile_dir, acct_name = resolve_account_context(db, int(attempt["account_id"]))
    acct_log = get_account_logger(aid)
    c_code = str(attempt.get("c_solution") or "")
    slug = str(attempt.get("title_slug") or "")
    prob_url = str(attempt.get("problem_url") or f"https://leetcode.com/problems/{slug}/")
    prob_label = f"{attempt.get('problem_id')}. {attempt.get('title')}"

    # Safety Guard 1: Sample tests and static GNU C11 validation must pass first
    if str(attempt.get("sample_test_status") or "").lower() != "passed" or not c_code.strip():
        return {
            "status": "error",
            "attempt_id": attempt_id,
            "account_id": aid,
            "message": (
                f"[{acct_name}] Cannot submit {prob_label} before sample tests pass "
                f"(sample_test_status='{attempt.get('sample_test_status', 'pending')}')."
            ),
        }
    val_check = validate_c_solution(c_code)
    if not val_check.valid:
        return {
            "status": "error",
            "attempt_id": attempt_id,
            "account_id": aid,
            "message": f"[{acct_name}] C quality control rejected submission: {'; '.join(val_check.errors)}",
        }

    # Safety Guard 2: No automated contest submissions
    if is_contest_url(prob_url):
        return {
            "status": "error",
            "attempt_id": attempt_id,
            "account_id": aid,
            "message": f"[{acct_name}] Contest submissions ({prob_url}) are not permitted via automation.",
        }

    # Safety Guard 3: Prevent duplicate submissions or blind retries
    code_hash = str(attempt.get("code_hash") or compute_code_hash(c_code))
    is_dup, dup_reason = db.has_duplicate_or_existing_submission(
        account_id=aid,
        title_slug=slug,
        code_hash=code_hash,
        attempt_id=attempt_id,
    )
    if is_dup:
        return {
            "status": "error",
            "attempt_id": attempt_id,
            "account_id": aid,
            "message": f"[{acct_name}] {dup_reason}",
        }

    existing_lock = read_lock_info()
    if existing_lock:
        return {
            "status": "already_running",
            "attempt_id": attempt_id,
            "account_id": aid,
            "message": (
                f"Another LeetCode Autopilot task ({existing_lock.get('mode', 'run')}) is already running "
                f"(PID {existing_lock.get('pid')}, started {existing_lock.get('started_at')})."
            ),
        }

    with acquire_run_lock(mode="approve-attempt"):
        clear_stop()
        clear_resume()
        run_date = str(attempt.get("date_selected") or today_date_str(settings.app_timezone))
        is_default = bool((db.get_account(aid) or {}).get("is_default", False))
        parent_run_id = attempt.get("run_id")

        db.update_attempt(
            attempt_id,
            submission_status="Submitting",
            verdict="Submitting",
            error_details="",
        )
        set_automation_state(
            db,
            status="testing_solution",
            message=f"[{acct_name}] Submitting approved C solution for {prob_label}...",
            mode="approve-attempt",
            problem_title=prob_label,
            account_id=aid,
            account_name=acct_name,
            tz_name=settings.app_timezone,
        )

        try:
            with open_persistent_chrome(headless=False, profile_dir=profile_dir) as (_pw, _ctx, page):
                def _verify_login() -> Any:
                    sess = check_login_status(page, navigate_home=True)
                    record_session_status(db, sess, account_id=aid)
                    if sess.challenge_detected:
                        raise ChallengeBlockedError(sess.challenge_reason or sess.message)
                    return sess

                session = _run_step_with_captcha_pause(
                    _verify_login,
                    page=page,
                    db=db,
                    mode="approve-attempt",
                    resume_status="testing_solution",
                    resume_message=f"[{acct_name}] Preparing approved submission for {prob_label}...",
                    account_id=aid,
                    account_name=acct_name,
                    problem_title=prob_label,
                    run_id=parent_run_id,
                    attempt_id=attempt_id,
                    tz_name=settings.app_timezone,
                )
                if not session.logged_in:
                    raise RuntimeError(f"[{acct_name}] LeetCode login session expired. Click Connect / Login first.")

                def _prepare_editor() -> None:
                    open_problem_page(page, prob_url)
                    select_c_language(page)
                    verify_c_language_selected(page, context="approve_attempt_post_select")
                    inject_c_code_into_editor(page, c_code)
                    verify_c_language_selected(page, context="approve_attempt_before_submit")

                _run_step_with_captcha_pause(
                    _prepare_editor,
                    page=page,
                    db=db,
                    mode="approve-attempt",
                    resume_status="testing_solution",
                    resume_message=f"[{acct_name}] Verifying C editor for {prob_label}...",
                    account_id=aid,
                    account_name=acct_name,
                    problem_title=prob_label,
                    run_id=parent_run_id,
                    attempt_id=attempt_id,
                    tz_name=settings.app_timezone,
                )

                def _on_judging(sid: str) -> None:
                    sub_url = f"https://leetcode.com/submissions/detail/{sid}/" if sid else ""
                    db.update_attempt(
                        attempt_id,
                        submission_id=sid,
                        submission_url=sub_url,
                        submission_status="Judging",
                        verdict="Judging",
                    )
                    set_automation_state(
                        db,
                        status="testing_solution",
                        message=f"[{acct_name}] Judging submission {sid or ''} for {prob_label}...",
                        mode="approve-attempt",
                        problem_title=prob_label,
                        account_id=aid,
                        account_name=acct_name,
                        tz_name=settings.app_timezone,
                    )

                sub_res = _submit_with_captcha_pause(
                    page=page,
                    title_slug=slug,
                    problem_url=prob_url,
                    c_code=c_code,
                    db=db,
                    mode="approve-attempt",
                    account_id=aid,
                    account_name=acct_name,
                    problem_title=prob_label,
                    run_id=parent_run_id,
                    attempt_id=attempt_id,
                    tz_name=settings.app_timezone,
                    on_judging=_on_judging,
                )

                mapped_status = map_verdict_to_submission_status(sub_res.verdict)
                db.update_attempt(
                    attempt_id,
                    submission_id=sub_res.submission_id,
                    submission_url=sub_res.submission_url,
                    verdict=sub_res.verdict,
                    submission_status=mapped_status,
                    runtime_ms=sub_res.runtime_ms,
                    memory_mb=sub_res.memory_mb,
                    error_details=sub_res.error_details,
                )

                report_path = str(
                    generate_daily_report(
                        run_date=run_date,
                        attempts=db.get_today_latest_per_problem(run_date, account_id=aid),
                        run_status="completed",
                        tz_name=settings.app_timezone,
                        account_id=aid,
                        account_name=acct_name,
                        is_default_account=is_default,
                    )
                )
                finished_iso = now_in_app_tz(settings.app_timezone).isoformat(timespec="seconds")
                if parent_run_id is not None:
                    db.update_run(
                        int(parent_run_id),
                        accepted_count=len(db.get_today_accepted_slugs(run_date, account_id=aid)),
                        summary=f"[{acct_name}] Submitted {prob_label}: {sub_res.verdict}",
                        report_path=report_path,
                    )
                db.update_account(
                    aid,
                    last_run_at=finished_iso,
                    last_run_status="completed",
                    last_error="" if sub_res.passed else (sub_res.error_details or sub_res.verdict),
                )
                db.sync_daily_execution_counts(
                    aid,
                    run_date,
                    last_problem_id=str(attempt.get("problem_id") or ""),
                    tz_name=settings.app_timezone,
                )
                done_msg = f"[{acct_name}] {prob_label} — Verdict: {sub_res.verdict}"
                acct_log.info("Approved attempt #%s result: %s (%s, %s)", attempt_id, sub_res.verdict, sub_res.runtime_ms, sub_res.memory_mb)
                set_automation_state(
                    db,
                    status="accepted" if sub_res.passed else "failed",
                    message=done_msg,
                    mode="approve-attempt",
                    problem_title=prob_label,
                    account_id=aid,
                    account_name=acct_name,
                    tz_name=settings.app_timezone,
                )
                send_windows_notification(
                    f"LeetCode Autopilot: {sub_res.verdict} ({acct_name})",
                    f"{prob_label}",
                    level="info" if sub_res.passed else "warning",
                )
                return {
                    "status": "submitted",
                    "attempt_id": attempt_id,
                    "account_id": aid,
                    "verdict": sub_res.verdict,
                    "submission_status": mapped_status,
                    "submission_id": sub_res.submission_id,
                    "submission_url": sub_res.submission_url,
                    "runtime_ms": sub_res.runtime_ms,
                    "memory_mb": sub_res.memory_mb,
                    "message": done_msg,
                    "attempt": db.get_attempt(attempt_id),
                }

        except (ContestRestrictedError, LanguageSelectionError, VerificationUnresolvedError, RunCancelledError, BrowserConflictError) as exc:
            if isinstance(exc, RunCancelledError):
                verdict_label = "Cancelled"
                auto_status = "cancelled"
            elif isinstance(exc, LanguageSelectionError):
                verdict_label = "Language Error"
                auto_status = "failed"
            elif isinstance(exc, VerificationUnresolvedError):
                verdict_label = "Verification Unresolved"
                auto_status = "failed"
            elif isinstance(exc, ContestRestrictedError):
                verdict_label = "Contest Restricted"
                auto_status = "failed"
            else:
                verdict_label = "Browser Conflict"
                auto_status = "failed"

            finished_iso = now_in_app_tz(settings.app_timezone).isoformat(timespec="seconds")
            db.update_attempt(
                attempt_id,
                verdict=verdict_label,
                submission_status="Submission Failed",
                error_details=str(exc),
            )
            db.update_account(aid, last_run_at=finished_iso, last_run_status="error", last_error=str(exc))
            set_automation_state(
                db,
                status=auto_status,
                message=str(exc),
                mode="approve-attempt",
                problem_title=prob_label,
                account_id=aid,
                account_name=acct_name,
                tz_name=settings.app_timezone,
            )
            return {
                "status": "error",
                "attempt_id": attempt_id,
                "account_id": aid,
                "submission_status": "Submission Failed",
                "message": str(exc),
            }
        except Exception as exc:
            logger.exception("Approved attempt #%s submission failed: %s", attempt_id, exc)
            finished_iso = now_in_app_tz(settings.app_timezone).isoformat(timespec="seconds")
            db.update_attempt(
                attempt_id,
                verdict="Error",
                submission_status="Submission Failed",
                error_details=str(exc),
            )
            db.update_account(aid, last_run_at=finished_iso, last_run_status="error", last_error=str(exc))
            msg = f"Submission error: {exc}"
            set_automation_state(
                db,
                status="failed",
                message=msg,
                mode="approve-attempt",
                problem_title=prob_label,
                account_id=aid,
                account_name=acct_name,
                tz_name=settings.app_timezone,
            )
            return {
                "status": "error",
                "attempt_id": attempt_id,
                "account_id": aid,
                "submission_status": "Submission Failed",
                "message": msg,
            }
        finally:
            clear_stop()
            clear_resume()


def submit_approved_test_one(account_id: int | None = None) -> dict[str, Any]:
    """Submit the staged Test One Problem solution only after explicit user approval."""
    settings = load_settings()
    db = Database()
    aid, profile_dir, acct_name = resolve_account_context(db, account_id)
    state = get_test_one_state(db, account_id=aid)

    if state.get("status") != "awaiting_approval" or not str(state.get("c_solution") or "").strip():
        return {
            "status": "error",
            "account_id": aid,
            "message": f"[{acct_name}] No staged Test One Problem awaiting approval. Run 'Test One Problem' first.",
        }

    # Safety Guard 1: Sample tests must pass before submission
    if str(state.get("sample_test_status") or "").lower() != "passed":
        return {
            "status": "error",
            "account_id": aid,
            "message": f"[{acct_name}] Cannot submit before sample tests pass (sample_test_status='{state.get('sample_test_status')}').",
        }

    # Safety Guard 2: No contest submissions
    prob_url = str(state.get("problem_url") or "")
    if is_contest_url(prob_url):
        return {
            "status": "error",
            "account_id": aid,
            "message": f"[{acct_name}] Contest submissions are not permitted via automation.",
        }

    # Safety Guard 3: Duplicate prevention
    c_code = str(state.get("c_solution") or "")
    slug = str(state.get("title_slug") or "")
    is_dup, dup_reason = db.has_duplicate_or_existing_submission(
        account_id=aid,
        title_slug=slug,
        code_hash=compute_code_hash(c_code),
    )
    if is_dup:
        return {
            "status": "error",
            "account_id": aid,
            "message": f"[{acct_name}] {dup_reason}",
        }

    existing_lock = read_lock_info()
    if existing_lock:
        return {
            "status": "already_running",
            "account_id": aid,
            "message": (
                f"Another LeetCode Autopilot task ({existing_lock.get('mode', 'run')}) is already running "
                f"(PID {existing_lock.get('pid')}, started {existing_lock.get('started_at')})."
            ),
        }

    with acquire_run_lock(mode="approve-submit"):
        clear_stop()
        clear_resume()
        run_date = today_date_str(settings.app_timezone)
        prob_label = f"{state.get('problem_id')}. {state.get('title')}"
        state["status"] = "submitting"
        state["submission_status"] = "Submitting"
        state["message"] = f"[{acct_name}] Submitting {prob_label} in C..."
        state["updated_at"] = now_in_app_tz(settings.app_timezone).isoformat(timespec="seconds")
        save_test_one_state(db, state, account_id=aid)
        set_automation_state(
            db,
            status="testing_solution",
            message=state["message"],
            mode="approve-submit",
            problem_title=prob_label,
            account_id=aid,
            account_name=acct_name,
            tz_name=settings.app_timezone,
        )

        is_default = bool((db.get_account(aid) or {}).get("is_default", False))
        run_id = db.create_run(
            run_date=run_date,
            trigger_source="test_one_approved",
            target_count=1,
            account_id=aid,
        )
        attempt_id = db.create_attempt(
            run_id=run_id,
            problem_id=str(state.get("problem_id") or ""),
            title_slug=slug,
            title=str(state.get("title") or ""),
            difficulty=str(state.get("difficulty") or "Easy"),
            problem_url=prob_url,
            date_selected=run_date,
            c_solution=c_code,
            complexity_notes=str(state.get("complexity_notes") or ""),
            verdict="Submitting",
            submission_status="Submitting",
            account_id=aid,
        )
        db.update_attempt(
            attempt_id,
            sample_test_status=str(state.get("sample_test_status") or "pending"),
            sample_test_output=str(state.get("sample_test_output") or ""),
        )

        try:
            with open_persistent_chrome(headless=False, profile_dir=profile_dir) as (_pw, _ctx, page):
                def _verify_login() -> Any:
                    sess = check_login_status(page, navigate_home=True)
                    record_session_status(db, sess, account_id=aid)
                    if sess.challenge_detected:
                        raise ChallengeBlockedError(sess.challenge_reason or sess.message)
                    return sess

                session = _run_step_with_captcha_pause(
                    _verify_login,
                    page=page,
                    db=db,
                    mode="approve-submit",
                    resume_status="testing_solution",
                    resume_message=f"[{acct_name}] Preparing submission for {prob_label}...",
                    account_id=aid,
                    account_name=acct_name,
                    problem_title=prob_label,
                    run_id=run_id,
                    attempt_id=attempt_id,
                    test_one_state=state,
                    tz_name=settings.app_timezone,
                )
                if not session.logged_in:
                    raise RuntimeError(f"[{acct_name}] LeetCode login session expired. Click Connect / Login first.")

                def _prepare_editor() -> None:
                    open_problem_page(page, str(state["problem_url"]))
                    select_c_language(page)
                    verify_c_language_selected(page, context="approve_post_select")
                    inject_c_code_into_editor(page, str(state["c_solution"]))
                    verify_c_language_selected(page, context="approve_before_submit")

                _run_step_with_captcha_pause(
                    _prepare_editor,
                    page=page,
                    db=db,
                    mode="approve-submit",
                    resume_status="testing_solution",
                    resume_message=f"[{acct_name}] Verifying C editor for {prob_label}...",
                    account_id=aid,
                    account_name=acct_name,
                    problem_title=prob_label,
                    run_id=run_id,
                    attempt_id=attempt_id,
                    test_one_state=state,
                    tz_name=settings.app_timezone,
                )

                def _on_test_one_judging(sid: str) -> None:
                    sub_url = f"https://leetcode.com/submissions/detail/{sid}/" if sid else ""
                    db.update_attempt(
                        attempt_id,
                        submission_id=sid,
                        submission_url=sub_url,
                        submission_status="Judging",
                        verdict="Judging",
                    )
                    state["submission_status"] = "Judging"
                    state["submission_id"] = sid
                    state["submission_url"] = sub_url
                    save_test_one_state(db, state, account_id=aid)

                sub_res = _submit_with_captcha_pause(
                    page=page,
                    title_slug=slug,
                    problem_url=prob_url,
                    c_code=c_code,
                    db=db,
                    mode="approve-submit",
                    account_id=aid,
                    account_name=acct_name,
                    problem_title=prob_label,
                    run_id=run_id,
                    attempt_id=attempt_id,
                    test_one_state=state,
                    tz_name=settings.app_timezone,
                    on_judging=_on_test_one_judging,
                )
                mapped_status = map_verdict_to_submission_status(sub_res.verdict)
                db.update_attempt(
                    attempt_id,
                    submission_id=sub_res.submission_id,
                    submission_url=sub_res.submission_url,
                    verdict=sub_res.verdict,
                    submission_status=mapped_status,
                    runtime_ms=sub_res.runtime_ms,
                    memory_mb=sub_res.memory_mb,
                    error_details=sub_res.error_details,
                )

                report_path = str(
                    generate_daily_report(
                        run_date=run_date,
                        attempts=db.get_today_latest_per_problem(run_date, account_id=aid),
                        run_status="completed",
                        tz_name=settings.app_timezone,
                        account_id=aid,
                        account_name=acct_name,
                        is_default_account=is_default,
                    )
                )
                finished_iso = now_in_app_tz(settings.app_timezone).isoformat(timespec="seconds")
                db.update_run(
                    run_id,
                    status="completed",
                    finished_at=finished_iso,
                    attempted_count=1,
                    accepted_count=len(db.get_today_accepted_slugs(run_date, account_id=aid)),
                    summary=f"[{acct_name}] Approved Test One submission: {sub_res.verdict}",
                    report_path=report_path,
                )
                db.update_account(aid, last_run_at=finished_iso, last_run_status="completed", last_error="")
                db.sync_daily_execution_counts(
                    aid,
                    run_date,
                    last_problem_id=str(state.get("problem_id") or ""),
                    tz_name=settings.app_timezone,
                )

                final_auto = "accepted" if sub_res.passed else "failed"
                done_msg = f"[{acct_name}] Submission complete — Verdict: {sub_res.verdict}"
                state.update(
                    {
                        "status": "submitted",
                        "submission_status": mapped_status,
                        "monaco_verified": True,
                        "verdict": sub_res.verdict,
                        "submission_id": sub_res.submission_id,
                        "submission_url": sub_res.submission_url,
                        "runtime_ms": sub_res.runtime_ms,
                        "memory_mb": sub_res.memory_mb,
                        "error_details": sub_res.error_details,
                        "message": done_msg,
                        "updated_at": finished_iso,
                    }
                )
                save_test_one_state(db, state, account_id=aid)
                set_automation_state(
                    db,
                    status=final_auto,
                    message=done_msg,
                    mode="approve-submit",
                    problem_title=prob_label,
                    account_id=aid,
                    account_name=acct_name,
                    tz_name=settings.app_timezone,
                )
                send_windows_notification(
                    f"LeetCode Autopilot: Verdict Recorded ({acct_name})",
                    f"{prob_label}: {sub_res.verdict}",
                    level="info" if sub_res.passed else "warning",
                )
                return state

        except (ContestRestrictedError, LanguageSelectionError, VerificationUnresolvedError, RunCancelledError, BrowserConflictError) as exc:
            if isinstance(exc, RunCancelledError):
                verdict_label = "Cancelled"
                run_status = "cancelled"
                t1_status = "cancelled"
                auto_status = "cancelled"
            elif isinstance(exc, LanguageSelectionError):
                verdict_label = "Language Error"
                run_status = "language_error"
                t1_status = "language_error"
                auto_status = "failed"
            elif isinstance(exc, VerificationUnresolvedError):
                verdict_label = "Verification Unresolved"
                run_status = "verification_unresolved"
                t1_status = "error"
                auto_status = "failed"
            elif isinstance(exc, ContestRestrictedError):
                verdict_label = "Contest Restricted"
                run_status = "contest_restricted"
                t1_status = "error"
                auto_status = "failed"
            else:
                verdict_label = "Browser Conflict"
                run_status = "browser_conflict"
                t1_status = "error"
                auto_status = "failed"

            finished_iso = now_in_app_tz(settings.app_timezone).isoformat(timespec="seconds")
            db.update_attempt(attempt_id, verdict=verdict_label, submission_status="Submission Failed", error_details=str(exc))
            db.update_run(
                run_id,
                status=run_status,
                finished_at=finished_iso,
                attempted_count=1,
                error_message=str(exc),
            )
            db.update_account(aid, last_run_at=finished_iso, last_run_status=run_status, last_error=str(exc))
            state.update(
                {
                    "status": t1_status,
                    "submission_status": "Submission Failed",
                    "verdict": verdict_label,
                    "error_details": str(exc),
                    "message": str(exc),
                    "updated_at": finished_iso,
                }
            )
            save_test_one_state(db, state, account_id=aid)
            set_automation_state(
                db,
                status=auto_status,
                message=str(exc),
                mode="approve-submit",
                problem_title=prob_label,
                account_id=aid,
                account_name=acct_name,
                tz_name=settings.app_timezone,
            )
            return state
        except Exception as exc:
            logger.exception("Approved Test One submission failed: %s", exc)
            finished_iso = now_in_app_tz(settings.app_timezone).isoformat(timespec="seconds")
            db.update_attempt(attempt_id, verdict="Error", submission_status="Submission Failed", error_details=str(exc))
            db.update_run(
                run_id,
                status="error",
                finished_at=finished_iso,
                attempted_count=1,
                error_message=str(exc),
            )
            db.update_account(aid, last_run_at=finished_iso, last_run_status="error", last_error=str(exc))
            msg = f"Submission error: {exc}"
            state.update(
                {
                    "status": "error",
                    "submission_status": "Submission Failed",
                    "verdict": "Error",
                    "error_details": str(exc),
                    "message": msg,
                    "updated_at": finished_iso,
                }
            )
            save_test_one_state(db, state, account_id=aid)
            set_automation_state(
                db,
                status="failed",
                message=msg,
                mode="approve-submit",
                problem_title=prob_label,
                account_id=aid,
                account_name=acct_name,
                tz_name=settings.app_timezone,
            )
            return state
        finally:
            clear_stop()
            clear_resume()
