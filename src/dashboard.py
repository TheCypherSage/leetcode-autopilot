"""Lightweight modern dark FastAPI dashboard for multi-account LeetCode Autopilot."""

from __future__ import annotations

import subprocess
import sys
import time
from datetime import datetime, timedelta
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

from src.ai_engine import test_ai_connection
from src.config import (
    DEFAULT_MODELS,
    LEETCODE_LANGUAGE_NAME,
    LEETCODE_LANGUAGE_SLUG,
    LEETCODE_LANGUAGE_STANDARD,
    MAX_CORRECTION_ATTEMPTS,
    OFFICIAL_AUTO_SUBMIT_AUTHORIZED,
    OFFICIAL_SUBMISSION_POLICY_REASON,
    PROJECT_ROOT,
    REPORTS_DIR,
    Settings,
    load_settings,
    save_env_updates,
    today_date_str,
)
from src.db import Database, compute_code_hash
from src.lock import is_run_active, is_stop_requested, read_lock_info, request_resume, request_stop
from src.runner import (
    DAILY_EXECUTION_STATES,
    clear_test_one_state,
    get_automation_state,
    get_test_one_state,
    is_contest_url,
)
from submission.submission_manager import SubmissionManager
from submission.submission_status import SUBMISSION_STATUSES, SubmissionState

app = FastAPI(title="LeetCode Autopilot Dashboard", version="2.0.0")


class SettingsUpdate(BaseModel):
    ai_provider: str
    ai_model: str
    openai_base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    daily_target_count: int = 5
    difficulty_mode: str = "progressive"
    allow_retries: bool = False
    max_sample_fix_attempts: int = 1


class AccountCreate(BaseModel):
    display_name: str
    daily_target_count: int = 5
    difficulty_mode: str = "progressive"
    allow_retries: bool = False
    max_sample_fix_attempts: int = 1


class AccountUpdate(BaseModel):
    display_name: str | None = None
    enabled: bool | None = None
    daily_target_count: int | None = None
    difficulty_mode: str | None = None
    allow_retries: bool | None = None
    max_sample_fix_attempts: int | None = None


class ConfirmSubmitPayload(BaseModel):
    expected_account_id: int | None = None
    confirmed: bool = False
    confirmation_nonce: str = ""


def _spawn_cli_action(args: list[str]) -> None:
    creationflags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0) if sys.platform == "win32" else 0
    subprocess.Popen(
        [sys.executable, "-m", "src.cli", *args],
        cwd=str(PROJECT_ROOT),
        creationflags=creationflags,
    )


def _resolve_active_account(db: Database, account_id: int | None) -> dict[str, Any]:
    if account_id is not None:
        acct = db.get_account(account_id)
        if acct:
            return acct
    acct = db.get_default_account()
    if acct:
        return acct
    raise HTTPException(status_code=404, detail="No LeetCode account configured.")


@app.get("/api/state")
def get_dashboard_state(account_id: int | None = Query(default=None)) -> dict[str, Any]:
    settings = load_settings()
    db = Database()
    today_str = today_date_str(settings.app_timezone)
    lock_info = read_lock_info()
    if not lock_info:
        db.mark_stale_running_runs()

    accounts = db.list_accounts()
    active_acct = _resolve_active_account(db, account_id)
    aid = int(active_acct["id"])
    is_default = bool(active_acct.get("is_default", False))

    today_problems = db.get_today_latest_per_problem(today_str, account_id=aid)
    today_accepted = db.get_today_accepted_slugs(today_str, account_id=aid)
    today_completed = db.get_today_completed_slugs(today_str, account_id=aid)
    overall = db.get_overall_stats(today_str, account_id=aid)
    recent_runs = db.get_recent_runs(limit=25, all_accounts=True)

    report_file = (
        REPORTS_DIR / f"{today_str}.md"
        if is_default
        else REPORTS_DIR / f"{today_str}_account_{aid}.md"
    )
    report_content = report_file.read_text(encoding="utf-8") if report_file.exists() else ""

    daily_row = db.get_daily_execution(aid, today_str)
    target_cnt = int(active_acct.get("daily_target_count") or settings.daily_target_count)
    accepted_cnt = len(today_accepted)
    attempted_cnt = len(today_problems)
    remaining_cnt = max(0, target_cnt - accepted_cnt)
    auto_state = get_automation_state(db)
    raw_daily_status = str(
        (daily_row or {}).get("status")
        or ("TARGET_COMPLETED" if accepted_cnt >= target_cnt else "WAITING_FOR_DAILY_RUN")
    )
    if raw_daily_status == "INTERRUPTED":
        daily_state = "RECOVERING"
    elif lock_info and int(auto_state.get("account_id") or aid) == aid and auto_state.get("status") == "awaiting_manual_verification":
        daily_state = "PAUSED_FOR_CAPTCHA"
    elif raw_daily_status in DAILY_EXECUTION_STATES:
        daily_state = raw_daily_status
    else:
        daily_state = "FAILED"

    latest_prob = today_problems[-1] if today_problems else None
    current_problem_label = (
        str(auto_state.get("problem_title") or "")
        if lock_info and auto_state.get("problem_title")
        else (f"{latest_prob.get('problem_id')}. {latest_prob.get('title')}" if latest_prob else "-")
    )
    current_problem_status = (
        str(auto_state.get("label") or auto_state.get("status") or "")
        if lock_info
        else (str(latest_prob.get("submission_status") or latest_prob.get("verdict") or daily_state) if latest_prob else daily_state)
    )
    tomorrow_str = (datetime.strptime(today_str, "%Y-%m-%d").date() + timedelta(days=1)).strftime("%Y-%m-%d")
    auto_ran_today = (
        (daily_row is not None and daily_state not in ("WAITING_FOR_DAILY_RUN", "RECOVERING"))
        or daily_state == "TARGET_COMPLETED"
    )
    next_eligible_date = tomorrow_str if auto_ran_today else today_str
    last_exec_time = (
        str((daily_row or {}).get("completed_at") or (daily_row or {}).get("updated_at") or active_acct.get("last_run_at") or "-")
    )

    return {
        "active_account_id": aid,
        "accounts": accounts,
        "today": {
            "date": today_str,
            "timezone": settings.app_timezone,
            "accepted_count": len(today_accepted),
            "completed_count": len(today_completed),
            "target_count": int(active_acct.get("daily_target_count") or settings.daily_target_count),
            "problems": today_problems,
            "report_exists": report_file.exists(),
            "report_path": str(report_file) if report_file.exists() else "",
            "report_markdown": report_content,
        },
        "stats": overall,
        "runs": recent_runs,
        "runtime": {
            "is_running": lock_info is not None,
            "lock_info": lock_info,
            "stop_requested": is_stop_requested(),
        },
        "session": {
            "account_id": aid,
            "account_name": active_acct.get("display_name", ""),
            "status": active_acct.get("session_status", "unknown"),
            "username": active_acct.get("leetcode_username", ""),
            "message": active_acct.get(
                "session_message",
                "Session not checked yet. Click 'Test Connection' or 'Connect / Login'.",
            ),
            "updated_at": active_acct.get("updated_at", ""),
        },
        "settings": {
            "ai_provider": settings.ai_provider,
            "ai_model": settings.ai_model,
            "openai_base_url": settings.openai_base_url,
            "ai_configured": settings.is_ai_configured(),
            "ai_setup_message": settings.ai_setup_message() if not settings.is_ai_configured() else "",
            "masked_keys": {
                "openai": Settings.mask_secret(settings.openai_api_key),
                "anthropic": Settings.mask_secret(settings.anthropic_api_key),
                "gemini": Settings.mask_secret(settings.gemini_api_key),
            },
            "daily_target_count": settings.daily_target_count,
            "difficulty_mode": settings.difficulty_mode,
            "allow_retries": settings.allow_retries,
            "max_sample_fix_attempts": settings.max_sample_fix_attempts,
            "max_correction_attempts": MAX_CORRECTION_ATTEMPTS,
            "official_auto_submit_authorized": OFFICIAL_AUTO_SUBMIT_AUTHORIZED,
            "official_submission_policy_reason": OFFICIAL_SUBMISSION_POLICY_REASON,
            "default_models": DEFAULT_MODELS,
            "programming_language": LEETCODE_LANGUAGE_NAME,
            "programming_language_slug": LEETCODE_LANGUAGE_SLUG,
            "programming_language_standard": LEETCODE_LANGUAGE_STANDARD,
        },
        "test_one": get_test_one_state(db, account_id=aid),
        "review_attempts": db.get_review_attempts(account_id=aid, limit=30),
        "submission_audit_logs": db.get_submission_audit_logs(account_id=aid, limit=50),
        "submission_env": SubmissionManager(db=db).get_environment_summary(),
        "automation_state": auto_state,
        "daily_execution": {
            "local_execution_date": today_str,
            "account_id": aid,
            "account_name": active_acct.get("display_name", ""),
            "daily_target": target_cnt,
            "accepted_count": accepted_cnt,
            "attempted_count": attempted_cnt,
            "remaining_count": remaining_cnt,
            "current_problem": current_problem_label,
            "current_problem_status": current_problem_status,
            "automation_state": daily_state,
            "last_execution_time": last_exec_time,
            "next_eligible_date": next_eligible_date,
            "safeguards": {
                "max_attempts_per_daily_run": settings.max_attempts_per_daily_run,
                "max_consecutive_gen_failures": settings.max_consecutive_gen_failures,
                "max_network_retries": settings.max_network_retries,
                "max_execution_minutes": settings.max_execution_minutes,
            },
        },
    }


# ---------------- Account Manager Endpoints ----------------


@app.get("/api/accounts")
def api_list_accounts() -> dict[str, Any]:
    db = Database()
    return {"accounts": db.list_accounts()}


@app.post("/api/accounts")
def api_create_account(payload: AccountCreate) -> dict[str, Any]:
    if not payload.display_name.strip():
        raise HTTPException(status_code=400, detail="Account display name is required.")
    db = Database()
    acct = db.create_account(
        payload.display_name,
        daily_target_count=payload.daily_target_count,
        difficulty_mode=payload.difficulty_mode,
        allow_retries=payload.allow_retries,
        max_sample_fix_attempts=payload.max_sample_fix_attempts,
    )
    return {"status": "created", "account": acct, "message": f"Added account '{acct['display_name']}'."}


@app.patch("/api/accounts/{account_id}")
def api_update_account(account_id: int, payload: AccountUpdate) -> dict[str, Any]:
    db = Database()
    existing = db.get_account(account_id)
    if not existing:
        raise HTTPException(status_code=404, detail="Account not found.")
    updated = db.update_account(
        account_id,
        display_name=payload.display_name,
        enabled=payload.enabled,
        daily_target_count=payload.daily_target_count,
        difficulty_mode=payload.difficulty_mode,
        allow_retries=payload.allow_retries,
        max_sample_fix_attempts=payload.max_sample_fix_attempts,
    )
    return {"status": "updated", "account": updated, "message": "Account updated."}


@app.post("/api/accounts/{account_id}/default")
def api_set_default_account(account_id: int) -> dict[str, Any]:
    db = Database()
    acct = db.set_default_account(account_id)
    if not acct:
        raise HTTPException(status_code=404, detail="Account not found.")
    return {"status": "updated", "account": acct, "message": f"Set '{acct['display_name']}' as default account."}


@app.delete("/api/accounts/{account_id}")
def api_delete_account(account_id: int) -> dict[str, Any]:
    if is_run_active():
        raise HTTPException(status_code=409, detail="Stop active automation before removing an account.")
    db = Database()
    ok, msg = db.delete_account(account_id)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    return {"status": "deleted", "message": msg}


@app.post("/api/accounts/{account_id}/login")
def api_login_account(account_id: int) -> dict[str, str]:
    if is_run_active():
        raise HTTPException(status_code=409, detail="Another task is currently active.")
    db = Database()
    acct = db.get_account(account_id)
    if not acct:
        raise HTTPException(status_code=404, detail="Account not found.")
    _spawn_cli_action(["login", "--account-id", str(account_id)])
    return {
        "status": "started",
        "message": f"Opened standalone Chrome login for '{acct['display_name']}'. Sign in and close Chrome to save.",
    }


@app.post("/api/accounts/{account_id}/test-connection")
def api_test_account_connection(account_id: int) -> dict[str, str]:
    if is_run_active():
        raise HTTPException(status_code=409, detail="Another task is currently active.")
    db = Database()
    acct = db.get_account(account_id)
    if not acct:
        raise HTTPException(status_code=404, detail="Account not found.")
    _spawn_cli_action(["check-login", "--account-id", str(account_id)])
    return {
        "status": "started",
        "message": f"Testing LeetCode session for '{acct['display_name']}'...",
    }


@app.post("/api/accounts/{account_id}/run")
def api_run_single_account(account_id: int) -> dict[str, str]:
    if is_run_active():
        raise HTTPException(status_code=409, detail="Another run or browser action is already active.")
    settings = load_settings()
    if not settings.is_ai_configured():
        raise HTTPException(status_code=400, detail=settings.ai_setup_message())
    db = Database()
    acct = db.get_account(account_id)
    if not acct:
        raise HTTPException(status_code=404, detail="Account not found.")
    _spawn_cli_action(["run", "--source", "dashboard", "--account-id", str(account_id)])
    return {
        "status": "started",
        "message": f"Started automated LeetCode C run for '{acct['display_name']}'.",
    }


@app.post("/api/accounts/run-all")
def api_run_all_accounts() -> dict[str, str]:
    if is_run_active():
        raise HTTPException(status_code=409, detail="Another run or browser action is already active.")
    settings = load_settings()
    if not settings.is_ai_configured():
        raise HTTPException(status_code=400, detail=settings.ai_setup_message())
    db = Database()
    enabled = db.list_accounts(enabled_only=True)
    if not enabled:
        raise HTTPException(status_code=400, detail="No enabled accounts to run. Enable at least one account.")
    _spawn_cli_action(["run-all", "--source", "dashboard"])
    return {
        "status": "started",
        "message": f"Started sequential automated run across {len(enabled)} enabled account(s).",
    }


# ---------------- Existing Single-Account / Test-One Endpoints ----------------


@app.post("/api/run/start")
def start_run(account_id: int | None = Query(default=None)) -> dict[str, str]:
    if is_run_active():
        raise HTTPException(status_code=409, detail="A run or browser login task is already active.")
    settings = load_settings()
    if not settings.is_ai_configured():
        raise HTTPException(status_code=400, detail=settings.ai_setup_message())
    db = Database()
    acct = _resolve_active_account(db, account_id)
    _spawn_cli_action(["run", "--source", "dashboard", "--account-id", str(acct["id"])])
    return {
        "status": "started",
        "message": f"Started automated LeetCode C run for '{acct['display_name']}'.",
    }


@app.post("/api/run/stop")
def stop_run() -> dict[str, str]:
    if not is_run_active():
        return {"status": "idle", "message": "No active run to stop."}
    request_stop()
    return {"status": "stopping", "message": "Stop signal sent. Run will pause safely after the current step."}


@app.post("/api/run/resume")
def resume_run() -> dict[str, str]:
    db = Database()
    auto_state = get_automation_state(db)
    if not is_run_active() or auto_state.get("status") != "awaiting_manual_verification":
        raise HTTPException(
            status_code=400,
            detail="Automation is not currently awaiting manual CAPTCHA verification.",
        )

    request_resume()
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        current = get_automation_state(db)
        st = str(current.get("status") or "")
        if st != "awaiting_manual_verification":
            if st in ("failed", "cancelled"):
                raise HTTPException(
                    status_code=409,
                    detail=str(current.get("message") or "Manual verification remains unresolved. Stopped safely."),
                )
            return {
                "status": "resumed",
                "automation_status": st,
                "message": "Verification confirmed and page accessible. Resuming automation...",
            }
        time.sleep(0.25)

    return {
        "status": "checking",
        "message": "Rechecking verification in Chrome...",
    }


@app.post("/api/test-one/start")
def start_test_one(account_id: int | None = Query(default=None)) -> dict[str, str]:
    if is_run_active():
        raise HTTPException(status_code=409, detail="Another run or browser action is already active.")
    settings = load_settings()
    if not settings.gemini_api_key.strip():
        raise HTTPException(
            status_code=400,
            detail="GEMINI_API_KEY is required for Test One Problem with Gemini 3.5 Flash Lite.",
        )
    db = Database()
    acct = _resolve_active_account(db, account_id)
    _spawn_cli_action(["test-one", "--account-id", str(acct["id"])])
    return {
        "status": "started",
        "message": f"Test One Problem started for '{acct['display_name']}': selecting 1 Easy problem without submitting.",
    }


@app.post("/api/test-one/approve")
def approve_test_one(account_id: int | None = Query(default=None)) -> dict[str, str]:
    if is_run_active():
        raise HTTPException(status_code=409, detail="Another run or browser action is already active.")
    db = Database()
    acct = _resolve_active_account(db, account_id)
    aid = int(acct["id"])
    state = get_test_one_state(db, account_id=aid)
    if state.get("status") != "awaiting_approval" or not str(state.get("c_solution") or "").strip():
        raise HTTPException(
            status_code=400,
            detail="No tested problem is awaiting approval for this account. Run 'Test One Problem' first.",
        )
    _spawn_cli_action(["approve-test-one", "--account-id", str(aid)])
    return {
        "status": "started",
        "message": f"Approved for '{acct['display_name']}'! Submitting verified C solution and recording actual verdict...",
    }


@app.post("/api/attempts/{attempt_id}/approve-submit")
def approve_attempt_submit(
    attempt_id: int,
    payload: ConfirmSubmitPayload | None = Body(default=None),
) -> dict[str, Any]:
    if is_run_active():
        raise HTTPException(status_code=409, detail="Another run or browser action is already active.")
    db = Database()
    attempt = db.get_attempt(attempt_id)
    if not attempt:
        raise HTTPException(status_code=404, detail=f"Attempt #{attempt_id} not found.")
    aid = int(attempt["account_id"])
    if payload is not None:
        if payload.expected_account_id is not None and int(payload.expected_account_id) != aid:
            raise HTTPException(
                status_code=409,
                detail=f"Account mismatch blocked: attempt belongs to account #{aid}, not active account #{payload.expected_account_id}.",
            )
        if not payload.confirmed:
            raise HTTPException(status_code=400, detail="Explicit confirmation checkbox is required before submitting.")
    c_code = str(attempt.get("c_solution") or "")
    if str(attempt.get("sample_test_status") or "").lower() != "passed" or not c_code.strip():
        raise HTTPException(
            status_code=400,
            detail="Cannot submit before sample tests pass for this attempt.",
        )
    prob_url = str(attempt.get("problem_url") or "")
    if is_contest_url(prob_url):
        raise HTTPException(
            status_code=400,
            detail="Automated submissions during contests are not permitted.",
        )
    aid = int(attempt["account_id"])
    code_hash = str(attempt.get("code_hash") or compute_code_hash(c_code))
    is_dup, dup_reason = db.has_duplicate_or_existing_submission(
        account_id=aid,
        title_slug=str(attempt.get("title_slug") or ""),
        code_hash=code_hash,
        attempt_id=attempt_id,
    )
    if is_dup:
        raise HTTPException(status_code=409, detail=dup_reason)

    _spawn_cli_action(["approve-attempt", "--attempt-id", str(attempt_id)])
    return {
        "status": "started",
        "attempt_id": attempt_id,
        "message": (
            f"Approved submission started for {attempt.get('problem_id')}. {attempt.get('title')} "
            f"({attempt.get('account_name') or 'Account #' + str(aid)})."
        ),
    }


@app.get("/api/submission/history")
def api_submission_history(account_id: int | None = Query(default=None), limit: int = 50) -> dict[str, Any]:
    db = Database()
    mgr = SubmissionManager(db=db)
    aid = int(_resolve_active_account(db, account_id)["id"]) if account_id is not None else None
    return {
        "statuses": list(SUBMISSION_STATUSES),
        "environment": mgr.get_environment_summary(),
        "audit_logs": mgr.list_submission_history(account_id=aid, limit=limit),
    }


@app.post("/api/submission/generate")
def api_submission_generate(account_id: int | None = Query(default=None)) -> dict[str, str]:
    if is_run_active():
        raise HTTPException(status_code=409, detail="Another run or browser action is already active.")
    settings = load_settings()
    if not settings.is_ai_configured():
        raise HTTPException(status_code=400, detail=settings.ai_setup_message())
    db = Database()
    acct = _resolve_active_account(db, account_id)
    _spawn_cli_action(["submission-generate", "--account-id", str(acct["id"])])
    return {
        "status": "started",
        "message": f"Generate Solution started for '{acct['display_name']}' via submission module.",
    }


@app.post("/api/submission/{attempt_id}/local-tests")
def api_submission_local_tests(attempt_id: int, browser_sample: bool = Query(default=False)) -> dict[str, Any]:
    if browser_sample and is_run_active():
        raise HTTPException(status_code=409, detail="Another run or browser action is already active.")
    db = Database()
    mgr = SubmissionManager(db=db)
    res = mgr.run_local_tests_step(attempt_id, run_browser_sample_fallback=browser_sample)
    if res.get("status") == "error":
        raise HTTPException(status_code=404, detail=res.get("message", "Local test error"))
    return res


@app.post("/api/submission/{attempt_id}/approve")
def api_submission_approve(attempt_id: int) -> dict[str, Any]:
    db = Database()
    mgr = SubmissionManager(db=db)
    res = mgr.approve_submission_step(attempt_id)
    if res.get("status") == "error":
        raise HTTPException(status_code=400, detail=res.get("message", "Approval failed"))
    return res


@app.post("/api/submission/{attempt_id}/submit")
def api_submission_submit(
    attempt_id: int,
    payload: ConfirmSubmitPayload | None = Body(default=None),
) -> dict[str, Any]:
    if is_run_active():
        raise HTTPException(status_code=409, detail="Another run or browser action is already active.")
    db = Database()
    mgr = SubmissionManager(db=db)
    attempt = db.get_attempt(attempt_id)
    if not attempt:
        raise HTTPException(status_code=404, detail=f"Attempt #{attempt_id} not found.")
    aid = int(attempt["account_id"])
    if payload is not None:
        if payload.expected_account_id is not None and int(payload.expected_account_id) != aid:
            raise HTTPException(
                status_code=409,
                detail=f"Account mismatch blocked: attempt belongs to account #{aid}, not active account #{payload.expected_account_id}.",
            )
        if not payload.confirmed:
            raise HTTPException(status_code=400, detail="Fresh explicit confirmation is required for every submission.")
    if not mgr._is_attempt_approved(attempt_id):
        raise HTTPException(
            status_code=400,
            detail="Explicit user approval is required before submitting. Click 'Approve Submission' first.",
        )
    if is_contest_url(str(attempt.get("problem_url") or "")):
        raise HTTPException(
            status_code=400,
            detail="Contest submissions are blocked. Open problem manually on LeetCode.",
        )
    c_code = str(attempt.get("c_solution") or "")
    is_dup, dup_reason = db.has_duplicate_or_existing_submission(
        account_id=aid,
        title_slug=str(attempt.get("title_slug") or ""),
        code_hash=str(attempt.get("code_hash") or compute_code_hash(c_code)),
        attempt_id=attempt_id,
    )
    if is_dup:
        raise HTTPException(status_code=409, detail=dup_reason)
    cmd = ["submission-submit", "--attempt-id", str(attempt_id)]
    if payload is not None:
        if payload.expected_account_id is not None:
            cmd.extend(["--expected-account-id", str(payload.expected_account_id)])
        if payload.confirmed:
            cmd.append("--confirmed")
        if payload.confirmation_nonce:
            cmd.extend(["--nonce", payload.confirmation_nonce])
    _spawn_cli_action(cmd)
    return {
        "status": "started",
        "attempt_id": attempt_id,
        "message": f"User-authorized submission started for {attempt.get('problem_id')}. {attempt.get('title')}.",
    }


@app.post("/api/submission/{attempt_id}/recover")
def api_submission_recover(
    attempt_id: int,
    account_id: int | None = Query(default=None),
) -> dict[str, Any]:
    if is_run_active():
        raise HTTPException(status_code=409, detail="Another run or browser action is already active.")
    db = Database()
    attempt = db.get_attempt(attempt_id)
    if not attempt:
        raise HTTPException(status_code=404, detail=f"Attempt #{attempt_id} not found.")
    aid = int(attempt["account_id"])
    if account_id is not None and int(account_id) != aid:
        raise HTTPException(
            status_code=409,
            detail=f"Account mismatch blocked during recovery: attempt belongs to account #{aid}, not #{account_id}.",
        )
    cmd = ["submission-recover", "--attempt-id", str(attempt_id), "--expected-account-id", str(aid)]
    _spawn_cli_action(cmd)
    return {
        "status": "started",
        "attempt_id": attempt_id,
        "message": f"Started read-only verdict recovery for {attempt.get('problem_id')}. {attempt.get('title')} (will not re-submit).",
    }


@app.post("/api/test-one/discard")
def discard_test_one(account_id: int | None = Query(default=None)) -> dict[str, str]:
    if is_run_active():
        raise HTTPException(status_code=409, detail="Wait for the active task to finish before discarding.")
    db = Database()
    acct = _resolve_active_account(db, account_id)
    clear_test_one_state(db, account_id=int(acct["id"]))
    return {"status": "discarded", "message": "Cleared staged Test One Problem."}


@app.post("/api/session/login")
def trigger_login(account_id: int | None = Query(default=None)) -> dict[str, str]:
    return api_login_account(_resolve_active_account(Database(), account_id)["id"])


@app.post("/api/session/check")
def trigger_session_check(account_id: int | None = Query(default=None)) -> dict[str, str]:
    return api_test_account_connection(_resolve_active_account(Database(), account_id)["id"])


@app.post("/api/settings")
def update_settings(payload: SettingsUpdate) -> dict[str, Any]:
    provider = payload.ai_provider.lower().strip()
    if provider not in ("openai", "anthropic", "gemini"):
        raise HTTPException(status_code=400, detail="Unsupported AI provider.")

    updates: dict[str, str] = {
        "AI_PROVIDER": provider,
        "AI_MODEL": payload.ai_model.strip() or DEFAULT_MODELS[provider],
        "OPENAI_BASE_URL": payload.openai_base_url.strip() or "https://api.openai.com/v1",
        "DAILY_TARGET_COUNT": str(max(1, min(20, payload.daily_target_count))),
        "DIFFICULTY_MODE": payload.difficulty_mode.strip(),
        "ALLOW_RETRIES": "true" if payload.allow_retries else "false",
        "MAX_SAMPLE_FIX_ATTEMPTS": str(max(0, min(3, payload.max_sample_fix_attempts))),
    }

    key = payload.api_key.strip()
    if key:
        key_env_map = {
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "gemini": "GEMINI_API_KEY",
        }
        updates[key_env_map[provider]] = key

    save_env_updates(updates)
    new_settings = load_settings()
    return {
        "status": "saved",
        "ai_configured": new_settings.is_ai_configured(),
        "message": "Settings saved to .env successfully.",
    }


@app.post("/api/settings/test-ai")
def api_test_ai() -> dict[str, Any]:
    settings = load_settings()
    ok, msg = test_ai_connection(settings)
    return {"ok": ok, "message": msg}


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(content=DASHBOARD_HTML)


@app.get("/favicon.ico")
def favicon() -> Response:
    return Response(status_code=204)


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>LeetCode Autopilot (C)</title>
  <style>
    :root {
      --bg: #0b0f17;
      --surface: #121826;
      --surface-2: #182132;
      --border: #263248;
      --text: #e6edf7;
      --muted: #93a4bd;
      --accent: #3b82f6;
      --accent-hover: #2563eb;
      --green: #22c55e;
      --yellow: #eab308;
      --red: #ef4444;
      --orange: #f97316;
      --radius: 12px;
      --mono: "Cascadia Code", "Fira Code", Consolas, monospace;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    a { color: #60a5fa; text-decoration: none; }
    a:hover { text-decoration: underline; }
    .container { max-width: 1320px; margin: 0 auto; padding: 24px 20px 60px; }
    header {
      display: flex; flex-wrap: wrap; gap: 16px;
      align-items: center; justify-content: space-between;
      margin-bottom: 20px; padding-bottom: 18px;
      border-bottom: 1px solid var(--border);
    }
    .brand h1 { margin: 0; font-size: 1.5rem; letter-spacing: -0.02em; }
    .brand p { margin: 4px 0 0; color: var(--muted); font-size: 0.9rem; }
    .actions { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
    .btn {
      border: 1px solid var(--border);
      background: var(--surface-2);
      color: var(--text);
      padding: 8px 14px;
      border-radius: 8px;
      font-weight: 600;
      font-size: 0.85rem;
      cursor: pointer;
      transition: all 0.15s ease;
    }
    .btn-sm { padding: 5px 10px; font-size: 0.78rem; }
    .btn:hover:not(:disabled) { border-color: #475569; transform: translateY(-1px); }
    .btn:disabled { opacity: 0.48; cursor: not-allowed; }
    .btn-primary { background: var(--accent); border-color: var(--accent); color: #fff; }
    .btn-primary:hover:not(:disabled) { background: var(--accent-hover); }
    .btn-success { background: rgba(34, 197, 94, 0.18); border-color: rgba(34, 197, 94, 0.45); color: #86efac; }
    .btn-danger { background: rgba(239, 68, 68, 0.16); border-color: rgba(239, 68, 68, 0.45); color: #fca5a5; }
    .btn-danger:hover:not(:disabled) { background: rgba(239, 68, 68, 0.28); }
    .tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 20px; align-items: center; justify-content: space-between; }
    .tab-group { display: flex; gap: 8px; }
    .tab {
      padding: 8px 16px; border-radius: 8px; cursor: pointer;
      background: transparent; color: var(--muted); border: 1px solid transparent;
      font-weight: 600; font-size: 0.9rem;
    }
    .tab.active { background: var(--surface); border-color: var(--border); color: var(--text); }
    .grid { display: grid; gap: 16px; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); margin-bottom: 20px; }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 18px;
    }
    .card-title { font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); margin-bottom: 8px; }
    .metric { font-size: 1.9rem; font-weight: 700; }
    .sub { color: var(--muted); font-size: 0.85rem; margin-top: 4px; }
    .progress-track {
      height: 10px; background: #0d131f; border-radius: 999px; overflow: hidden;
      border: 1px solid var(--border); margin-top: 10px;
    }
    .progress-fill { height: 100%; background: linear-gradient(90deg, #3b82f6, #22c55e); transition: width 0.3s ease; }
    .badge {
      display: inline-flex; align-items: center; padding: 3px 9px; border-radius: 999px;
      font-size: 0.75rem; font-weight: 600; border: 1px solid transparent; white-space: nowrap;
    }
    .b-green { background: rgba(34, 197, 94, 0.14); color: #86efac; border-color: rgba(34, 197, 94, 0.35); }
    .b-yellow { background: rgba(234, 179, 8, 0.14); color: #fde047; border-color: rgba(234, 179, 8, 0.35); }
    .b-red { background: rgba(239, 68, 68, 0.14); color: #fca5a5; border-color: rgba(239, 68, 68, 0.35); }
    .b-orange { background: rgba(249, 115, 22, 0.14); color: #fdba74; border-color: rgba(249, 115, 22, 0.35); }
    .b-blue { background: rgba(59, 130, 246, 0.14); color: #93c5fd; border-color: rgba(59, 130, 246, 0.35); }
    .b-muted { background: rgba(148, 163, 184, 0.12); color: #cbd5e1; border-color: rgba(148, 163, 184, 0.25); }
    table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
    th, td { text-align: left; padding: 10px 8px; border-bottom: 1px solid var(--border); vertical-align: middle; }
    th { color: var(--muted); font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; }
    .alert {
      padding: 12px 16px; border-radius: 10px; margin-bottom: 16px;
      border: 1px solid rgba(234, 179, 8, 0.4); background: rgba(234, 179, 8, 0.1);
      color: #fef08a; font-size: 0.88rem;
    }
    .alert.error { border-color: rgba(239, 68, 68, 0.45); background: rgba(239, 68, 68, 0.12); color: #fecaca; }
    .alert.info { border-color: rgba(59, 130, 246, 0.4); background: rgba(59, 130, 246, 0.1); color: #bfdbfe; }
    .chart-bars { display: flex; gap: 10px; align-items: flex-end; height: 110px; padding-top: 14px; }
    .bar-col { flex: 1; display: flex; flex-direction: column; align-items: center; gap: 6px; height: 100%; justify-content: flex-end; }
    .bar-wrap { width: 100%; max-width: 36px; height: 74px; background: #0d131f; border-radius: 6px; display: flex; align-items: flex-end; overflow: hidden; border: 1px solid var(--border); }
    .bar-val { width: 100%; background: linear-gradient(180deg, #22c55e, #16a34a); transition: height 0.3s ease; }
    .bar-lbl { font-size: 0.72rem; color: var(--muted); }
    .form-grid { display: grid; gap: 16px; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); }
    label { display: block; font-size: 0.84rem; color: var(--muted); margin-bottom: 6px; font-weight: 600; }
    input[type="text"], input[type="password"], input[type="number"], select {
      width: 100%; padding: 9px 12px; border-radius: 8px;
      border: 1px solid var(--border); background: #0d131f; color: var(--text);
      font-size: 0.9rem;
    }
    .hidden { display: none !important; }
    pre {
      background: #090d14; border: 1px solid var(--border); border-radius: 8px;
      padding: 12px; overflow-x: auto; font-family: var(--mono); font-size: 0.82rem; color: #dbeafe;
    }
    .toast {
      position: fixed; bottom: 22px; right: 22px; background: var(--surface-2);
      border: 1px solid var(--accent); padding: 12px 16px; border-radius: 10px;
      box-shadow: 0 10px 30px rgba(0,0,0,0.45); font-size: 0.9rem; z-index: 70;
    }
    .modal-bg {
      position: fixed; inset: 0; background: rgba(0,0,0,0.7); display: flex;
      align-items: center; justify-content: center; padding: 20px; z-index: 60;
    }
    .modal-box {
      background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
      max-width: 780px; width: 100%; max-height: 85vh; overflow-y: auto; padding: 22px;
    }
    .row-selected { background: rgba(59, 130, 246, 0.08); }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="brand">
        <h1>LeetCode Autopilot <span class="badge b-blue" id="lang-indicator">Programming Language: C</span></h1>
        <p id="header-subtitle">Multi-account automated C (GNU C11) Generate &amp; Test workspace &bull; Schedule: 05:30 PM IST</p>
      </div>
      <div class="actions">
        <button id="btn-run-all" class="btn btn-primary" onclick="runAllAccounts()">&#9654; Run All Accounts</button>
        <button id="btn-start" class="btn" onclick="startRun()">Run Active Account</button>
        <button id="btn-test-one" class="btn" onclick="startTestOne()">&#9881; Test One Problem</button>
        <button id="btn-resume" class="btn btn-primary hidden" onclick="resumeRun()" disabled>&#9654; Resume</button>
        <button id="btn-stop" class="btn btn-danger" onclick="stopRun()">&#9632; Stop Run</button>
        <button class="btn" onclick="verifySession()">Verify Login</button>
        <button class="btn" onclick="openLogin()">Login Chrome</button>
      </div>
    </header>

    <div id="banner-area"></div>

    <div class="tabs">
      <div class="tab-group">
        <button class="tab active" onclick="switchTab('overview', this)">Overview &amp; Account Manager</button>
        <button class="tab" onclick="switchTab('history', this)">Run History &amp; Report</button>
        <button class="tab" onclick="switchTab('settings', this)">Settings</button>
      </div>
      <div style="display:flex; align-items:center; gap:10px;">
        <span class="sub" style="margin:0;">Viewing Account:</span>
        <select id="account-selector" style="width:auto; min-width:220px;" onchange="onAccountSwitch()"></select>
      </div>
    </div>

    <!-- OVERVIEW TAB -->
    <section id="tab-overview">
      <!-- LIVE BATCH PROGRESS CARD -->
      <div class="card hidden" id="batch-progress-card" style="margin-bottom:20px; border-color: rgba(59, 130, 246, 0.5);">
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-bottom:10px;">
          <div class="card-title" style="margin:0; color:#93c5fd;">Live Sequential Execution Progress</div>
          <span class="badge b-blue" id="batch-summary-badge">-</span>
        </div>
        <div id="batch-progress-body" class="sub"></div>
      </div>

      <!-- ACCOUNT MANAGER SECTION -->
      <div class="card" id="account-manager-card" style="margin-bottom:20px;">
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; margin-bottom:12px;">
          <div>
            <div class="card-title" style="margin:0">Account Manager</div>
            <div class="sub">Each account uses an isolated Chrome browser profile, problem history, and daily target. Automated runs execute sequentially per enabled account.</div>
          </div>
          <div style="display:flex; gap:8px;">
            <button id="btn-add-account" class="btn btn-primary" onclick="openAccountModal(null)">+ Add Account</button>
            <button class="btn btn-success" onclick="runAllAccounts()">&#9654; Run All Accounts</button>
          </div>
        </div>
        <div style="overflow-x:auto">
          <table>
            <thead>
              <tr>
                <th>Account Name</th>
                <th>LeetCode User</th>
                <th>Connection</th>
                <th>Status</th>
                <th>Solved / Target</th>
                <th>Last Run</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody id="accounts-table-body">
              <tr><td colspan="7" class="sub">Loading accounts...</td></tr>
            </tbody>
          </table>
        </div>
      </div>

      <div class="card" id="daily-automation-card" style="margin-bottom:20px;">
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-bottom:12px;">
          <div>
            <div class="card-title" style="margin:0">Daily Automation Status (Adaptive Once-Per-Day Engine)</div>
            <div class="sub">Continues selecting distinct unsolved problems until genuine LeetCode Accepted verdicts reach the account's daily target (at most one automatic run per local calendar day).</div>
          </div>
          <span id="daily-state-badge" class="badge b-muted">WAITING_FOR_DAILY_RUN</span>
        </div>
        <div style="display:grid; gap:10px; grid-template-columns:repeat(auto-fit, minmax(175px, 1fr)); font-size:0.86rem;">
          <div><div class="sub" style="margin:0">Execution Date</div><strong id="ds-date">-</strong></div>
          <div><div class="sub" style="margin:0">Selected Account</div><strong id="ds-account">-</strong></div>
          <div><div class="sub" style="margin:0">Daily Target</div><strong id="ds-target">5</strong></div>
          <div><div class="sub" style="margin:0">Accepted Count</div><strong id="ds-accepted">0 / 5</strong></div>
          <div><div class="sub" style="margin:0">Attempted Count</div><strong id="ds-attempted">0</strong></div>
          <div><div class="sub" style="margin:0">Remaining Problems</div><strong id="ds-remaining">5</strong></div>
          <div><div class="sub" style="margin:0">Current Problem</div><strong id="ds-problem">-</strong></div>
          <div><div class="sub" style="margin:0">Problem Status</div><strong id="ds-problem-status">-</strong></div>
          <div><div class="sub" style="margin:0">Last Execution Time</div><strong id="ds-last-exec">-</strong></div>
          <div><div class="sub" style="margin:0">Next Eligible Date</div><strong id="ds-next-date">-</strong></div>
        </div>
      </div>

      <div class="grid">
        <div class="card">
          <div class="card-title">Today's Progress (<span id="card-acct-name">Active</span>)</div>
          <div class="metric" id="metric-today">0 / 5</div>
          <div class="progress-track"><div id="today-bar" class="progress-fill" style="width:0%"></div></div>
          <div class="sub" id="metric-today-sub">Target date loading...</div>
        </div>

        <div class="card">
          <div class="card-title">Account Session</div>
          <div id="session-badge" class="badge b-muted">Unknown</div>
          <div class="sub" id="session-msg" style="margin-top:10px">Checking...</div>
        </div>

        <div class="card">
          <div class="card-title">Weekly Accepted</div>
          <div class="metric" id="metric-weekly">0</div>
          <div class="sub" id="metric-total-sub">All-time unique accepted: 0</div>
        </div>

        <div class="card">
          <div class="card-title">AI Engine</div>
          <div id="ai-badge" class="badge b-muted">-</div>
          <div class="sub" id="ai-sub" style="margin-top:10px">-</div>
          <div class="sub" id="ai-lang-sub">Programming Language: C (GNU C11)</div>
        </div>
      </div>

      <div class="card" style="margin-bottom:20px" id="test-one-card">
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-bottom:12px;">
          <div>
            <div class="card-title" style="margin:0">Test One Problem (Review &amp; Approval)</div>
            <div class="sub" id="test-one-subtitle">Selects 1 unsolved Easy problem for the selected account, verifies Monaco C, runs sample tests, and waits for your approval before submitting.</div>
          </div>
          <div style="display:flex; gap:8px; align-items:center;">
            <span id="test-one-status-badge" class="badge b-muted">Idle</span>
            <button id="btn-approve-submit" class="btn btn-primary hidden" onclick="approveTestOne()">&#10003; Approve &amp; Submit</button>
            <button id="btn-discard-test-one" class="btn hidden" onclick="discardTestOne()">Discard</button>
          </div>
        </div>
        <div id="test-one-body" class="sub">Click <strong>Test One Problem</strong> above to stage and sample-test one Easy C problem without submitting.</div>
      </div>

      <div class="card" style="margin-bottom:20px" id="submission-review-card">
        <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-bottom:12px;">
          <div>
            <div class="card-title" style="margin:0">Submission Review Panel &amp; Educational Workflow</div>
            <div class="sub">Generate C (GNU C11) solutions, run local validation/tests, explicitly approve submissions, open on LeetCode, or view audit history.</div>
          </div>
          <div style="display:flex; flex-wrap:wrap; gap:8px; align-items:center;">
            <select id="review-attempt-select" onchange="onReviewAttemptChange()" style="min-width:260px; max-width:380px;"></select>
            <span id="review-status-badge" class="badge b-muted">Idle</span>
            <button id="btn-review-approve" class="btn btn-primary hidden" onclick="approveSelectedReviewAttempt()">&#10003; Approve &amp; Submit</button>
          </div>
        </div>
        <div id="submission-workflow-actions" style="display:flex; flex-wrap:wrap; gap:8px; margin-bottom:12px;">
          <button id="btn-sub-generate" class="btn btn-sm btn-primary" onclick="generateSubmissionSolution()">Generate Solution</button>
          <button id="btn-sub-local-tests" class="btn btn-sm" onclick="runSubmissionLocalTests()">Run Local Tests</button>
          <button id="btn-sub-review" class="btn btn-sm" onclick="reviewSubmissionSolution()">Review Solution</button>
          <button id="btn-sub-approve" class="btn btn-sm" onclick="approveSubmissionOnly()">Approve Submission</button>
          <button id="btn-sub-submit" class="btn btn-sm btn-success" onclick="submitAuthorizedSolution()" disabled>Submit</button>
          <button id="btn-sub-recover" class="btn btn-sm hidden" onclick="recoverAttemptSubmission()">Recover / Check Result</button>
          <a id="btn-sub-open-leetcode" class="btn btn-sm" href="https://leetcode.com/problemset/" target="_blank" rel="noopener">Open Problem on LeetCode</a>
          <button id="btn-sub-history" class="btn btn-sm" onclick="viewSubmissionHistory()">View Submission History</button>
        </div>
        <div id="submission-env-note" class="sub" style="margin-bottom:10px;">Checking local compiler and authorization policy...</div>
        <div id="submission-review-body" class="sub">No generated attempts recorded yet for this account.</div>
      </div>

      <div class="card" style="margin-bottom:20px">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
          <div class="card-title" style="margin:0">Today's Problems (<span id="problems-acct-label">Active Account</span>)</div>
          <span class="sub" id="run-status-pill">Idle</span>
        </div>
        <div style="overflow-x:auto">
          <table>
            <thead>
              <tr>
                <th>Problem</th>
                <th>Difficulty</th>
                <th>Sample Test</th>
                <th>Status / Verdict</th>
                <th>Submission ID</th>
                <th>Runtime / Memory</th>
                <th>Error Details</th>
                <th>Code &amp; Details</th>
              </tr>
            </thead>
            <tbody id="today-table-body">
              <tr><td colspan="8" class="sub">No problems selected yet today.</td></tr>
            </tbody>
          </table>
        </div>
      </div>

      <div class="grid" style="grid-template-columns: 2fr 1fr;">
        <div class="card">
          <div class="card-title">Last 7 Days Accepted Submissions</div>
          <div id="weekly-chart" class="chart-bars"></div>
        </div>
        <div class="card">
          <div class="card-title">Accepted by Difficulty</div>
          <div style="display:flex; flex-direction:column; gap:10px; margin-top:12px">
            <div style="display:flex; justify-content:space-between"><span class="badge b-green">Easy</span><strong id="diff-easy">0</strong></div>
            <div style="display:flex; justify-content:space-between"><span class="badge b-yellow">Medium</span><strong id="diff-medium">0</strong></div>
            <div style="display:flex; justify-content:space-between"><span class="badge b-red">Hard</span><strong id="diff-hard">0</strong></div>
          </div>
        </div>
      </div>
    </section>

    <!-- HISTORY & REPORT TAB -->
    <section id="tab-history" class="hidden">
      <div class="card" style="margin-bottom:20px">
        <div class="card-title">Recent Runs (All Accounts)</div>
        <div style="overflow-x:auto">
          <table>
            <thead>
              <tr>
                <th>ID</th>
                <th>Account</th>
                <th>Date</th>
                <th>Trigger</th>
                <th>Status</th>
                <th>Accepted</th>
                <th>Summary</th>
              </tr>
            </thead>
            <tbody id="runs-table-body"></tbody>
          </table>
        </div>
      </div>
      <div class="card" id="submission-audit-card" style="margin-bottom:20px">
        <div class="card-title">Submission History &amp; Audit Log</div>
        <div class="sub" style="margin-bottom:10px;">Every submission step logs problem ID, title, GNU C11 language, timestamp, validation result, authorization, submission result, and error details.</div>
        <div style="overflow-x:auto">
          <table>
            <thead>
              <tr>
                <th>Timestamp</th>
                <th>Problem</th>
                <th>Language</th>
                <th>Status</th>
                <th>Authorization</th>
                <th>Validation</th>
                <th>Result</th>
                <th>Error Details</th>
              </tr>
            </thead>
            <tbody id="submission-audit-body">
              <tr><td colspan="8" class="sub">No submission audit records yet.</td></tr>
            </tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <div class="card-title">Today's Markdown Report</div>
        <div class="sub" id="report-path-label" style="margin-bottom:10px">No report generated for today yet.</div>
        <pre id="report-preview">Run the autopilot to generate reports/YYYY-MM-DD.md</pre>
      </div>
    </section>

    <!-- SETTINGS TAB -->
    <section id="tab-settings" class="hidden">
      <div class="card">
        <div class="card-title" style="margin-bottom:16px">AI Provider &amp; Global Defaults</div>
        <div style="margin-bottom:16px; display:flex; align-items:center; gap:10px;">
          <span class="badge b-blue">Programming Language: C (GNU C11)</span>
          <span class="sub" style="margin:0;">Fixed to LeetCode C (<code>langSlug: "c"</code>)</span>
        </div>
        <form onsubmit="saveSettings(event)">
          <div class="form-grid">
            <div>
              <label for="s-provider">AI Provider</label>
              <select id="s-provider" onchange="onProviderChange()">
                <option value="openai">OpenAI / OpenAI-Compatible</option>
                <option value="anthropic">Anthropic Claude</option>
                <option value="gemini">Google Gemini</option>
              </select>
            </div>
            <div>
              <label for="s-model">Model Name</label>
              <input id="s-model" type="text" placeholder="e.g. gpt-4o-mini" required />
            </div>
            <div id="base-url-wrap">
              <label for="s-baseurl">OpenAI-Compatible Base URL</label>
              <input id="s-baseurl" type="text" placeholder="https://api.openai.com/v1" />
            </div>
            <div>
              <label for="s-apikey">API Key (stored locally in .env)</label>
              <input id="s-apikey" type="password" placeholder="Leave blank to keep existing key" />
              <div class="sub" id="s-key-hint"></div>
            </div>
            <div>
              <label for="s-target">Default Daily Target Problems</label>
              <input id="s-target" type="number" min="1" max="20" value="5" />
            </div>
            <div>
              <label for="s-diff">Default Difficulty Progression</label>
              <select id="s-diff">
                <option value="progressive">Progressive (Easy -> Medium)</option>
                <option value="easy_only">Easy Only</option>
                <option value="easy_medium">Easy &amp; Medium Mix</option>
                <option value="balanced">Balanced (Easy / Medium / Hard)</option>
              </select>
            </div>
            <div>
              <label for="s-fix">Max Sample Fix Attempts</label>
              <input id="s-fix" type="number" min="0" max="3" value="1" />
            </div>
            <div style="display:flex; align-items:center; gap:10px; padding-top:24px;">
              <input id="s-retries" type="checkbox" style="width:18px; height:18px;" />
              <label for="s-retries" style="margin:0; cursor:pointer;">Allow retrying previously failed problems</label>
            </div>
          </div>
          <div style="display:flex; gap:10px; margin-top:20px;">
            <button type="submit" class="btn btn-primary">Save Settings</button>
            <button type="button" class="btn" onclick="testAI()">Test AI Connection</button>
          </div>
          <div id="ai-test-result" class="sub" style="margin-top:12px;"></div>
        </form>
      </div>
    </section>
  </div>

  <!-- CODE DETAILS MODAL -->
  <div id="code-modal" class="modal-bg hidden" onclick="if(event.target===this) closeModal()">
    <div class="modal-box">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
        <strong id="modal-title">Problem Details</strong>
        <button class="btn" onclick="closeModal()">Close</button>
      </div>
      <div id="modal-body"></div>
    </div>
  </div>

  <!-- ADD / EDIT ACCOUNT MODAL -->
  <div id="account-modal" class="modal-bg hidden" onclick="if(event.target===this) closeAccountModal()">
    <div class="modal-box" style="max-width:520px;">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:14px;">
        <strong id="acct-modal-title">Add LeetCode Account</strong>
        <button class="btn" onclick="closeAccountModal()">Close</button>
      </div>
      <form onsubmit="submitAccountForm(event)">
        <input type="hidden" id="acct-form-id" value="" />
        <div class="form-grid" style="grid-template-columns:1fr;">
          <div>
            <label for="acct-form-name">Custom Display Name</label>
            <input id="acct-form-name" type="text" placeholder="e.g. Personal Account / Practice Account 2" required />
          </div>
          <div>
            <label for="acct-form-target">Daily Target Problems</label>
            <input id="acct-form-target" type="number" min="1" max="20" value="5" required />
          </div>
          <div>
            <label for="acct-form-diff">Difficulty Progression</label>
            <select id="acct-form-diff">
              <option value="progressive">Progressive (Easy -> Medium)</option>
              <option value="easy_only">Easy Only</option>
              <option value="easy_medium">Easy &amp; Medium Mix</option>
              <option value="balanced">Balanced (Easy / Medium / Hard)</option>
            </select>
          </div>
          <div>
            <label for="acct-form-fix">Max Sample Fix Attempts</label>
            <input id="acct-form-fix" type="number" min="0" max="3" value="1" />
          </div>
          <div style="display:flex; align-items:center; gap:10px;">
            <input id="acct-form-retries" type="checkbox" style="width:18px; height:18px;" />
            <label for="acct-form-retries" style="margin:0; cursor:pointer;">Allow retrying failed problems for this account</label>
          </div>
        </div>
        <div style="display:flex; justify-content:flex-end; gap:10px; margin-top:18px;">
          <button type="button" class="btn" onclick="closeAccountModal()">Cancel</button>
          <button type="submit" class="btn btn-primary" id="acct-form-submit">Save Account</button>
        </div>
      </form>
    </div>
  </div>

  <!-- SUBMISSION CONFIRMATION MODAL -->
  <div id="submit-confirm-modal" class="modal-bg hidden" onclick="if(event.target===this) closeSubmitConfirmModal()">
    <div class="modal-box" style="max-width:760px;">
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
        <strong>Confirm LeetCode Submission</strong>
        <button class="btn" onclick="closeSubmitConfirmModal()">Cancel</button>
      </div>
      <div id="submit-confirm-body" class="sub" style="margin-bottom:14px;"></div>
      <div style="display:flex; align-items:center; gap:10px; margin-bottom:16px; padding:10px; border:1px solid var(--border); border-radius:8px; background:rgba(245,158,11,0.08);">
        <input id="confirm-submit-checkbox" type="checkbox" style="width:18px; height:18px;" onchange="document.getElementById('btn-confirm-submit-execute').disabled = !this.checked;" />
        <label for="confirm-submit-checkbox" style="margin:0; cursor:pointer; color:var(--text);">
          I explicitly confirm submitting this C (GNU C11) solution under the shown LeetCode account right now.
        </label>
      </div>
      <div style="display:flex; justify-content:flex-end; gap:10px;">
        <button type="button" class="btn" onclick="closeSubmitConfirmModal()">Cancel</button>
        <button type="button" class="btn btn-primary" id="btn-confirm-submit-execute" onclick="executeConfirmedSubmission()" disabled>&#10003; Confirm &amp; Submit Now</button>
      </div>
    </div>
  </div>

  <div id="toast" class="toast hidden"></div>

  <script>
    let latestState = null;
    let selectedAccountId = null;
    let selectedReviewAttemptId = null;
    let settingsLoadedOnce = false;
    let lastApprovalNonces = {};
    let pendingConfirmTarget = null;

    function showToast(msg) {
      const el = document.getElementById('toast');
      el.textContent = msg;
      el.classList.remove('hidden');
      setTimeout(() => el.classList.add('hidden'), 4200);
    }

    function switchTab(name, btn) {
      ['overview', 'history', 'settings'].forEach(t => {
        document.getElementById('tab-' + t).classList.toggle('hidden', t !== name);
      });
      document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
      if (btn) btn.classList.add('active');
    }

    function escapeHtml(str) {
      return String(str || '').replace(/[&<>"']/g, m => ({
        '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'
      }[m]));
    }

    function submissionStatusBadge(st) {
      const map = {
        'GENERATED': 'b-blue',
        'LOCALLY_VALIDATED': 'b-green',
        'AWAITING_APPROVAL': 'b-yellow',
        'SUBMITTED': 'b-blue',
        'ACCEPTED': 'b-green',
        'WRONG_ANSWER': 'b-red',
        'COMPILATION_ERROR': 'b-orange',
        'TIME_LIMIT_EXCEEDED': 'b-orange',
        'RUNTIME_ERROR': 'b-orange',
        'SUBMISSION_FAILED': 'b-red',
        'MANUAL_SUBMISSION_REQUIRED': 'b-orange',
        'Generating': 'b-blue',
        'Testing': 'b-blue',
        'Sample Tests Passed': 'b-green',
        'Awaiting Submission Approval': 'b-yellow',
        'Submitting': 'b-blue',
        'Judging': 'b-blue',
        'Accepted': 'b-green',
        'Wrong Answer': 'b-red',
        'Time Limit Exceeded': 'b-orange',
        'Runtime Error': 'b-orange',
        'Compilation Error': 'b-orange',
        'Submission Failed': 'b-red',
        'Ready for Manual Submit': 'b-yellow',
      };
      const val = st || 'Pending';
      const cls = map[val] || (val.includes('Compile') ? 'b-orange' : val.includes('Wrong') ? 'b-red' : 'b-muted');
      return `<span class="badge ${cls}">${escapeHtml(val)}</span>`;
    }

    function verdictBadge(v) {
      if (!v) return '<span class="badge b-muted">Pending</span>';
      if (v === 'Accepted') return '<span class="badge b-green">Accepted</span>';
      if (v === 'Awaiting Submission Approval' || v === 'Ready for Manual Submit')
        return '<span class="badge b-yellow">' + escapeHtml(v) + '</span>';
      if (v === 'Generating' || v === 'Testing' || v === 'Submitting' || v === 'Judging')
        return '<span class="badge b-blue">' + escapeHtml(v) + '</span>';
      if (v === 'Sample Tests Passed') return '<span class="badge b-green">Sample Tests Passed</span>';
      if (v.includes('Wrong Answer')) return '<span class="badge b-red">' + escapeHtml(v) + '</span>';
      if (v.includes('Time Limit') || v.includes('Runtime') || v.includes('Compile') || v.includes('Sample Failed'))
        return '<span class="badge b-orange">' + escapeHtml(v) + '</span>';
      if (v === 'Submission Failed') return '<span class="badge b-red">Submission Failed</span>';
      if (v === 'Pending') return '<span class="badge b-blue">Running...</span>';
      return '<span class="badge b-muted">' + escapeHtml(v) + '</span>';
    }

    function diffBadge(d) {
      if (d === 'Easy') return '<span class="badge b-green">Easy</span>';
      if (d === 'Medium') return '<span class="badge b-yellow">Medium</span>';
      return '<span class="badge b-red">' + escapeHtml(d || '') + '</span>';
    }

    function sessionBadgeHtml(st, user) {
      if (st === 'logged_in') return `<span class="badge b-green">Connected${user ? ': ' + escapeHtml(user) : ''}</span>`;
      if (st === 'logging_in') return '<span class="badge b-blue">Logging in (Chrome Open)</span>';
      if (st === 'challenge_blocked') return '<span class="badge b-orange">CAPTCHA Paused</span>';
      if (st === 'logged_out') return '<span class="badge b-red">Logged Out</span>';
      return '<span class="badge b-muted">Not Verified</span>';
    }

    async function refreshState() {
      try {
        const qs = selectedAccountId ? `?account_id=${encodeURIComponent(selectedAccountId)}` : '';
        const res = await fetch('/api/state' + qs);
        const data = await res.json();
        latestState = data;
        selectedAccountId = data.active_account_id;
        render(data);
      } catch (e) {
        console.error(e);
      }
    }

    function onAccountSwitch() {
      const sel = document.getElementById('account-selector');
      selectedAccountId = Number(sel.value) || null;
      selectedReviewAttemptId = null;
      closeSubmitConfirmModal();
      refreshState();
    }

    function render(data) {
      const accounts = data.accounts || [];
      const activeId = data.active_account_id;
      const activeAcct = accounts.find(a => a.id === activeId) || {};
      const running = data.runtime.is_running;

      // Account switcher dropdown
      const sel = document.getElementById('account-selector');
      sel.innerHTML = accounts.map(a =>
        `<option value="${a.id}" ${a.id === activeId ? 'selected' : ''}>${escapeHtml(a.display_name)}${a.leetcode_username ? ' (' + escapeHtml(a.leetcode_username) + ')' : ''}${a.is_default ? ' [Default]' : ''}</option>`
      ).join('');

      document.getElementById('card-acct-name').textContent = activeAcct.display_name || 'Active';
      document.getElementById('problems-acct-label').textContent = activeAcct.display_name || 'Active Account';

      // Account Manager Table
      const abody = document.getElementById('accounts-table-body');
      if (!accounts.length) {
        abody.innerHTML = '<tr><td colspan="7" class="sub">No accounts found.</td></tr>';
      } else {
        abody.innerHTML = accounts.map(a => `
          <tr class="${a.id === activeId ? 'row-selected' : ''}">
            <td>
              <a href="#" onclick="selectedAccountId=${a.id}; selectedReviewAttemptId=null; closeSubmitConfirmModal(); refreshState(); return false;"><strong>${escapeHtml(a.display_name)}</strong></a>
              ${a.is_default ? ' <span class="badge b-blue">Default</span>' : ''}
              <div class="sub" style="font-size:0.75rem;">${escapeHtml(a.profile_dir)}</div>
            </td>
            <td>${escapeHtml(a.leetcode_username || '-')}</td>
            <td>${sessionBadgeHtml(a.session_status, '')}</td>
            <td>
              <span class="badge ${a.enabled ? 'b-green' : 'b-muted'}">${a.enabled ? 'Enabled' : 'Disabled'}</span>
            </td>
            <td>
              <strong>${a.solved_count}</strong> Accepted
              ${a.staged_count ? `<span class="badge b-blue">${a.staged_count} awaiting approval</span>` : ''}
              <div class="sub">WA: ${a.wrong_answer_count || 0} &bull; Failed: ${a.failed_count || 0} &bull; Total: ${a.total_attempts || 0}</div>
              <div class="sub">${a.daily_target_count}/day (${escapeHtml(a.difficulty_mode)})</div>
            </td>
            <td class="sub">
              <div>${escapeHtml(a.last_run_at || '-')}</div>
              <div>${escapeHtml(a.last_run_status || '-')}</div>
            </td>
            <td>
              <div style="display:flex; flex-wrap:wrap; gap:5px;">
                <button class="btn btn-sm" ${running ? 'disabled' : ''} onclick="loginAccount(${a.id})">Connect / Login</button>
                <button class="btn btn-sm" ${running ? 'disabled' : ''} onclick="testAccount(${a.id})">Test Connection</button>
                <button class="btn btn-sm btn-primary" ${running ? 'disabled' : ''} onclick="runOneAccount(${a.id})">Run for This Account</button>
                <button class="btn btn-sm" onclick="toggleAccountEnabled(${a.id}, ${!a.enabled})">${a.enabled ? 'Disable' : 'Enable'}</button>
                <button class="btn btn-sm" onclick="openAccountModal(${a.id})">Edit</button>
                ${!a.is_default ? `<button class="btn btn-sm" onclick="setDefaultAccount(${a.id})">Set Default</button>` : ''}
                ${accounts.length > 1 ? `<button class="btn btn-sm btn-danger" ${running ? 'disabled' : ''} onclick="removeAccount(${a.id}, '${escapeHtml(a.display_name)}')">Remove Account</button>` : ''}
              </div>
            </td>
          </tr>
        `).join('');
      }

      // Today's Progress & Daily Automation Status
      const ds = data.daily_execution || {};
      const dsBadge = document.getElementById('daily-state-badge');
      const dsState = ds.automation_state || 'WAITING_FOR_DAILY_RUN';
      const dsBadgeMap = {
        'TARGET_COMPLETED': 'b-green',
        'RUNNING': 'b-blue',
        'RECOVERING': 'b-blue',
        'PAUSED_FOR_CAPTCHA': 'b-orange',
        'PAUSED_FOR_AUTHENTICATION': 'b-orange',
        'PROBLEM_POOL_EXHAUSTED': 'b-yellow',
        'FAILED': 'b-red',
        'WAITING_FOR_DAILY_RUN': 'b-muted',
      };
      dsBadge.className = 'badge ' + (dsBadgeMap[dsState] || 'b-muted');
      dsBadge.textContent = dsState;
      document.getElementById('ds-date').textContent = ds.local_execution_date || data.today.date || '-';
      document.getElementById('ds-account').textContent = ds.account_name || activeAcct.display_name || '-';
      document.getElementById('ds-target').textContent = String(ds.daily_target ?? data.today.target_count ?? 5);
      document.getElementById('ds-accepted').textContent = `${ds.accepted_count ?? data.today.accepted_count ?? 0} / ${ds.daily_target ?? data.today.target_count ?? 5}`;
      document.getElementById('ds-attempted').textContent = String(ds.attempted_count ?? 0);
      document.getElementById('ds-remaining').textContent = String(ds.remaining_count ?? 0);
      document.getElementById('ds-problem').textContent = ds.current_problem || '-';
      document.getElementById('ds-problem-status').textContent = ds.current_problem_status || '-';
      document.getElementById('ds-last-exec').textContent = ds.last_execution_time || '-';
      document.getElementById('ds-next-date').textContent = ds.next_eligible_date || '-';

      const t = data.today;
      const shownDone = t.completed_count ?? t.accepted_count;
      const pct = Math.min(100, Math.round((shownDone / Math.max(1, t.target_count)) * 100));
      document.getElementById('metric-today').textContent = `${shownDone} / ${t.target_count}`;
      document.getElementById('today-bar').style.width = `${pct}%`;
      document.getElementById('metric-today-sub').textContent = `Accepted: ${t.accepted_count} | Date (${t.timezone}): ${t.date}`;

      // Session Card
      const sess = data.session;
      const sb = document.getElementById('session-badge');
      if (sess.status === 'logged_in') {
        sb.className = 'badge b-green';
        sb.textContent = sess.username ? `Logged in: ${sess.username}` : 'Logged in';
      } else if (sess.status === 'logging_in') {
        sb.className = 'badge b-blue';
        sb.textContent = 'Logging in (Chrome Open)';
      } else if (sess.status === 'challenge_blocked') {
        sb.className = 'badge b-orange';
        sb.textContent = 'Challenge Paused';
      } else if (sess.status === 'logged_out') {
        sb.className = 'badge b-red';
        sb.textContent = 'Session Expired / Logged Out';
      } else {
        sb.className = 'badge b-muted';
        sb.textContent = 'Not Verified';
      }
      document.getElementById('session-msg').textContent = sess.message;

      // Stats
      document.getElementById('metric-weekly').textContent = data.stats.weekly_accepted;
      document.getElementById('metric-total-sub').textContent = `All-time unique accepted: ${data.stats.unique_accepted}`;
      document.getElementById('diff-easy').textContent = data.stats.by_difficulty.Easy || 0;
      document.getElementById('diff-medium').textContent = data.stats.by_difficulty.Medium || 0;
      document.getElementById('diff-hard').textContent = data.stats.by_difficulty.Hard || 0;

      // AI badge
      const aiBadge = document.getElementById('ai-badge');
      if (data.settings.ai_configured) {
        aiBadge.className = 'badge b-green';
        aiBadge.textContent = `${data.settings.ai_provider.toUpperCase()} Ready`;
      } else {
        aiBadge.className = 'badge b-red';
        aiBadge.textContent = 'API Key Missing';
      }
      document.getElementById('ai-sub').textContent = `Model: ${data.settings.ai_model}`;
      const langName = data.settings.programming_language || 'C';
      const langStd = data.settings.programming_language_standard || 'GNU C11';
      document.getElementById('lang-indicator').textContent = `Programming Language: ${langName}`;
      document.getElementById('ai-lang-sub').textContent = `Programming Language: ${langName} (${langStd})`;

      const autoState = data.automation_state || { status: 'idle', label: 'Idle', message: '' };
      const isAwaitingVerification = autoState.status === 'awaiting_manual_verification' && running;

      // Batch Progress Card
      const bp = autoState.batch_progress;
      const bpCard = document.getElementById('batch-progress-card');
      if (bp && bp.is_batch) {
        bpCard.classList.remove('hidden');
        document.getElementById('batch-summary-badge').textContent =
          `${bp.accounts_completed || 0} / ${bp.accounts_total || 0} Accounts Processed`;
        const rowsHtml = (bp.account_results || []).map(r =>
          `<div style="display:flex; justify-content:space-between; align-items:center; padding:6px 0; border-bottom:1px solid var(--border);">` +
          `<span><strong>${escapeHtml(r.display_name)}</strong> (${r.completed || 0}/${r.target || 5}) — <span class="sub">${escapeHtml(r.message || '')}</span></span>` +
          `<span class="badge ${r.status === 'completed' ? 'b-green' : r.status === 'running' ? 'b-blue' : r.status === 'awaiting_manual_verification' ? 'b-orange' : r.status === 'pending' ? 'b-muted' : 'b-red'}">${escapeHtml(r.status)}</span>` +
          `</div>`
        ).join('');
        document.getElementById('batch-progress-body').innerHTML =
          `<div style="margin-bottom:10px; color:var(--text);">` +
          `<strong>Active Account:</strong> ${escapeHtml(bp.active_account_name || '-')} &bull; ` +
          `<strong>Current Problem:</strong> ${escapeHtml(bp.current_problem || '-')} &bull; ` +
          `<strong>Completed:</strong> ${bp.problems_completed ?? 0} &bull; ` +
          `<strong>Remaining:</strong> ${bp.problems_remaining ?? 0}` +
          `</div>` + rowsHtml;
      } else {
        bpCard.classList.add('hidden');
      }

      // Banners
      const banners = [];
      if (data.submission_env && !data.submission_env.compiler_available) {
        banners.push(
          `<div class="alert" id="compiler-warning-banner" style="border-color:rgba(245,158,11,0.55); background:rgba(245,158,11,0.12); color:#fde68a;">` +
          `<strong>Local C Compiler Warning:</strong> ${escapeHtml(data.submission_env.compiler_warning || 'No local GCC/Clang compiler detected. Native compiled tests are disabled; install MinGW-w64 GCC or Clang for GNU C11 local compilation.')}` +
          `</div>`
        );
      }
      if (!data.settings.official_auto_submit_authorized) {
        banners.push(
          `<div class="alert" id="submission-policy-banner" style="border-color:rgba(59,130,246,0.45); background:rgba(59,130,246,0.10); color:#bfdbfe;">` +
          `<strong>Automated Run Mode:</strong> Automated CLI/Dashboard runs are configured with auto-submit enabled (note: LeetCode provides no official submission API; CAPTCHA challenges still pause safely for manual verification).` +
          `</div>`
        );
      }
      if (!data.settings.ai_configured) {
        banners.push(`<div class="alert error">${escapeHtml(data.settings.ai_setup_message)}</div>`);
      }
      if (sess.status === 'logged_out') {
        banners.push(`<div class="alert">Selected account <strong>${escapeHtml(activeAcct.display_name || '')}</strong> is logged out. Click <strong>Connect / Login</strong> in Account Manager to sign in.</div>`);
      }
      if (isAwaitingVerification || sess.status === 'challenge_blocked') {
        const who = autoState.account_name ? `[${autoState.account_name}] ` : '';
        const msgText = isAwaitingVerification
          ? `${who}LeetCode requires manual verification. Automated interactions have been paused. Complete verification in the open Chrome window, then return here.`
          : (sess.message || 'Human verification / Cloudflare challenge was detected. Complete verification manually in Chrome.');
        banners.push(
          `<div class="alert" id="captcha-alert-banner" style="display:flex; flex-wrap:wrap; gap:12px; justify-content:space-between; align-items:center;">` +
          `<span>${escapeHtml(msgText)}</span>` +
          (isAwaitingVerification ? `<button class="btn btn-primary" onclick="resumeRun()">Resume</button>` : '') +
          `</div>`
        );
      }
      document.getElementById('banner-area').innerHTML = banners.join('');

      // Header Buttons & Status
      document.getElementById('btn-run-all').disabled = running;
      document.getElementById('btn-start').disabled = running;
      document.getElementById('btn-test-one').disabled = running;
      document.getElementById('btn-stop').disabled = !running;
      const btnResume = document.getElementById('btn-resume');
      btnResume.classList.toggle('hidden', !isAwaitingVerification);
      btnResume.disabled = !isAwaitingVerification;

      const stateLabelMap = {
        idle: 'Idle',
        running: 'Running',
        generating_solution: 'Generating solution',
        testing_solution: 'Testing solution',
        awaiting_manual_verification: 'Awaiting manual CAPTCHA verification',
        awaiting_approval: 'Ready for review',
        accepted: 'Accepted',
        failed: 'Failed',
        cancelled: 'Cancelled',
      };
      const displayLabel = data.runtime.stop_requested
        ? 'Cancelling...'
        : (stateLabelMap[autoState.status] || autoState.label || (running ? 'Running' : 'Idle'));
      const prefix = autoState.account_name ? `[${autoState.account_name}] ` : '';
      document.getElementById('run-status-pill').textContent = autoState.problem_title
        ? `${prefix}${displayLabel} — ${autoState.problem_title}`
        : `${prefix}${displayLabel}`;

      renderTestOne(data.test_one || { status: 'idle' }, running);
      renderSubmissionReview(data.review_attempts || [], running, data.submission_env || null);
      renderSubmissionAuditTable(data.submission_audit_logs || []);

      // Today's Problems Table
      const tbody = document.getElementById('today-table-body');
      if (!t.problems.length) {
        tbody.innerHTML = '<tr><td colspan="8" class="sub">No problems selected yet today for this account.</td></tr>';
      } else {
        tbody.innerHTML = t.problems.map((p, idx) => {
          const subCell = p.submission_id
            ? `<a href="${escapeHtml(p.submission_url || ('https://leetcode.com/submissions/detail/' + p.submission_id + '/'))}" target="_blank" rel="noopener">#${escapeHtml(p.submission_id)}</a>`
            : '<span class="sub">-</span>';
          const errRaw = String(p.error_details || '').trim();
          const errShort = errRaw ? (errRaw.length > 65 ? errRaw.slice(0, 65) + '...' : errRaw) : '-';
          return `
          <tr>
            <td>
              <a href="${escapeHtml(p.problem_url)}" target="_blank" rel="noopener">
                ${escapeHtml(p.problem_id)}. ${escapeHtml(p.title)}
              </a>
            </td>
            <td>${diffBadge(p.difficulty)}</td>
            <td><span class="badge ${p.sample_test_status === 'passed' ? 'b-green' : p.sample_test_status === 'failed' ? 'b-red' : 'b-muted'}">${escapeHtml(p.sample_test_status)}</span></td>
            <td>${submissionStatusBadge(p.submission_status || p.verdict)}</td>
            <td>${subCell}</td>
            <td class="sub">${escapeHtml(p.runtime_ms || '-')} / ${escapeHtml(p.memory_mb || '-')}</td>
            <td class="sub" title="${escapeHtml(errRaw)}">${escapeHtml(errShort)}</td>
            <td style="display:flex; gap:6px; flex-wrap:wrap;">
              <button class="btn btn-sm" onclick="selectReviewAttempt(${Number(p.id)})">Review</button>
              <button class="btn btn-sm" onclick="openProblemModal(${idx})">View C Code</button>
            </td>
          </tr>
        `;
        }).join('');
      }

      // 7-day chart
      const chart = document.getElementById('weekly-chart');
      const maxVal = Math.max(5, ...data.stats.daily_7.map(d => d.accepted));
      chart.innerHTML = data.stats.daily_7.map(d => {
        const h = Math.round((d.accepted / maxVal) * 100);
        return `
          <div class="bar-col" title="${d.date}: ${d.accepted} accepted / ${d.total_attempts} attempts">
            <div class="bar-wrap"><div class="bar-val" style="height:${h}%"></div></div>
            <div class="bar-lbl">${d.date.slice(5)} (${d.accepted})</div>
          </div>
        `;
      }).join('');

      // Run history
      const rbody = document.getElementById('runs-table-body');
      if (!data.runs.length) {
        rbody.innerHTML = '<tr><td colspan="7" class="sub">No runs recorded yet.</td></tr>';
      } else {
        rbody.innerHTML = data.runs.map(r => `
          <tr>
            <td>#${r.id}</td>
            <td><strong>${escapeHtml(r.account_name || ('Account #' + (r.account_id || '?')))}</strong></td>
            <td>${escapeHtml(r.run_date)}<div class="sub">${escapeHtml(r.started_at)}</div></td>
            <td>${escapeHtml(r.trigger_source)}</td>
            <td><span class="badge ${r.status === 'completed' ? 'b-green' : r.status === 'running' ? 'b-blue' : 'b-orange'}">${escapeHtml(r.status)}</span></td>
            <td>${r.accepted_count} / ${r.target_count}</td>
            <td class="sub">${escapeHtml(r.summary || r.error_message || '-')}</td>
          </tr>
        `).join('');
      }

      // Report
      document.getElementById('report-path-label').textContent = t.report_exists
        ? `Report file: ${t.report_path}`
        : 'No report generated for today yet for this account.';
      document.getElementById('report-preview').textContent = t.report_markdown || 'Run the autopilot to generate reports.';

      if (!settingsLoadedOnce) {
        settingsLoadedOnce = true;
        document.getElementById('s-provider').value = data.settings.ai_provider;
        document.getElementById('s-model').value = data.settings.ai_model;
        document.getElementById('s-baseurl').value = data.settings.openai_base_url;
        document.getElementById('s-target').value = data.settings.daily_target_count;
        document.getElementById('s-diff').value = data.settings.difficulty_mode;
        document.getElementById('s-retries').checked = !!data.settings.allow_retries;
        document.getElementById('s-fix').value = data.settings.max_sample_fix_attempts;
        updateKeyHint();
      }
    }

    function updateKeyHint() {
      if (!latestState) return;
      const prov = document.getElementById('s-provider').value;
      const masked = latestState.settings.masked_keys[prov] || '';
      document.getElementById('s-key-hint').textContent = masked
        ? `Current saved key: ${masked}`
        : 'No API key saved for this provider yet.';
      document.getElementById('base-url-wrap').style.display = prov === 'openai' ? 'block' : 'none';
    }

    function onProviderChange() {
      if (!latestState) return;
      const prov = document.getElementById('s-provider').value;
      const defaults = latestState.settings.default_models || {};
      if (defaults[prov]) {
        document.getElementById('s-model').value = defaults[prov];
      }
      updateKeyHint();
    }

    function renderTestOne(t1, running) {
      const badge = document.getElementById('test-one-status-badge');
      const btnApprove = document.getElementById('btn-approve-submit');
      const btnDiscard = document.getElementById('btn-discard-test-one');
      const body = document.getElementById('test-one-body');
      const st = t1?.status || 'idle';

      const statusBadgeMap = {
        idle: ['b-muted', 'Idle'],
        running_test: ['b-blue', 'Testing solution'],
        awaiting_manual_verification: ['b-orange', 'Awaiting manual CAPTCHA verification'],
        awaiting_approval: ['b-yellow', 'Ready for review'],
        submitting: ['b-blue', 'Testing solution'],
        submitted: [t1.verdict === 'Accepted' ? 'b-green' : 'b-red', t1.verdict === 'Accepted' ? 'Accepted' : (t1.verdict || 'Failed')],
        language_error: ['b-red', 'Failed'],
        paused_challenge: ['b-orange', 'Awaiting manual CAPTCHA verification'],
        login_required: ['b-red', 'Failed'],
        error: ['b-red', 'Failed'],
        cancelled: ['b-muted', 'Cancelled'],
        stopped: ['b-muted', 'Cancelled'],
      };
      const [cls, label] = statusBadgeMap[st] || ['b-muted', st];
      badge.className = `badge ${cls}`;
      badge.textContent = label;

      const canApprove = st === 'awaiting_approval' && !running && !!(t1.c_solution || '').trim();
      btnApprove.classList.toggle('hidden', st !== 'awaiting_approval');
      btnApprove.disabled = !canApprove;
      btnDiscard.classList.toggle('hidden', st === 'idle' || running);
      btnDiscard.disabled = running;

      if (st === 'idle') {
        body.innerHTML = 'Click <strong>Test One Problem</strong> above to stage and sample-test one Easy C problem without submitting.';
        return;
      }

      let html = '';
      if (t1.message) {
        html += `<div style="margin-bottom:10px; color: var(--text);">${escapeHtml(t1.message)}</div>`;
      }
      if (t1.title) {
        html += `<div style="display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:12px;">
          <a href="${escapeHtml(t1.problem_url || '#')}" target="_blank" rel="noopener"><strong>${escapeHtml(t1.problem_id || '')}. ${escapeHtml(t1.title)}</strong></a>
          ${diffBadge(t1.difficulty || 'Easy')}
          ${t1.monaco_verified ? '<span class="badge b-green">Monaco Verified: C</span>' : '<span class="badge b-muted">Monaco Unverified</span>'}
          ${t1.ai_model ? `<span class="badge b-blue">${escapeHtml(t1.ai_provider || 'gemini')} / ${escapeHtml(t1.ai_model)}</span>` : ''}
          ${t1.sample_test_status ? `<span class="badge ${t1.sample_test_status === 'passed' ? 'b-green' : 'b-red'}">Sample: ${escapeHtml(t1.sample_test_verdict || t1.sample_test_status)}</span>` : ''}
          ${t1.verdict && st === 'submitted' ? verdictBadge(t1.verdict) : ''}
        </div>`;
      }
      if (t1.submission_url) {
        html += `<div style="margin-bottom:10px;"><strong>Submission:</strong> <a href="${escapeHtml(t1.submission_url)}" target="_blank">${escapeHtml(t1.submission_id)}</a> (${escapeHtml(t1.runtime_ms || '-')} / ${escapeHtml(t1.memory_mb || '-')})</div>`;
      }
      if (t1.sample_test_output) {
        html += `<div style="margin-bottom:10px;"><strong>Sample Test Output:</strong><pre>${escapeHtml(t1.sample_test_output)}</pre></div>`;
      }
      if (t1.error_details) {
        html += `<div style="margin-bottom:10px;"><strong>Error Details:</strong><pre>${escapeHtml(t1.error_details)}</pre></div>`;
      }
      if (t1.complexity_notes) {
        html += `<div style="margin-bottom:10px;"><strong>Analysis:</strong><pre>${escapeHtml(t1.complexity_notes)}</pre></div>`;
      }
      if (t1.c_solution) {
        html += `<div><strong>Generated C (GNU C11) Code:</strong><pre>${escapeHtml(t1.c_solution)}</pre></div>`;
      }
      body.innerHTML = html;
    }

    function renderSubmissionReview(attempts, running, envInfo) {
      const sel = document.getElementById('review-attempt-select');
      const badge = document.getElementById('review-status-badge');
      const btnApprove = document.getElementById('btn-review-approve');
      const body = document.getElementById('submission-review-body');
      const envNote = document.getElementById('submission-env-note');
      const btnGen = document.getElementById('btn-sub-generate');
      const btnLocal = document.getElementById('btn-sub-local-tests');
      const btnReview = document.getElementById('btn-sub-review');
      const btnAppOnly = document.getElementById('btn-sub-approve');
      const btnSub = document.getElementById('btn-sub-submit');
      const btnRecover = document.getElementById('btn-sub-recover');
      const btnOpen = document.getElementById('btn-sub-open-leetcode');
      if (!sel || !badge || !btnApprove || !body) return;

      if (envNote && envInfo) {
        const compTxt = envInfo.compiler_available
          ? `Local Compiler: ${envInfo.compiler_name} (${envInfo.compiler_version || envInfo.compiler_path})`
          : 'Local Compiler: Not detected (Static GNU C11 checks only; native C compilation disabled)';
        envNote.textContent = `${compTxt} | Fresh explicit confirmation required for every submission.`;
      }
      if (btnGen) btnGen.disabled = running;

      if (!attempts || !attempts.length) {
        sel.innerHTML = '<option value="">No attempts yet</option>';
        sel.disabled = true;
        badge.className = 'badge b-muted';
        badge.textContent = 'Idle';
        btnApprove.classList.add('hidden');
        btnApprove.disabled = true;
        if (btnLocal) btnLocal.disabled = true;
        if (btnReview) btnReview.disabled = true;
        if (btnAppOnly) btnAppOnly.disabled = true;
        if (btnSub) btnSub.disabled = true;
        if (btnRecover) { btnRecover.classList.add('hidden'); btnRecover.disabled = true; }
        if (btnOpen) btnOpen.href = 'https://leetcode.com/problemset/';
        body.innerHTML = 'No generated attempts recorded yet for this account. Click <strong>Generate Solution</strong> above to begin.';
        return;
      }

      sel.disabled = false;
      const existing = attempts.find(a => Number(a.id) === Number(selectedReviewAttemptId));
      const chosen = existing || attempts[0];
      selectedReviewAttemptId = Number(chosen.id);

      sel.innerHTML = attempts.map(a => {
        const st = a.submission_status || a.verdict || 'Pending';
        const tag = (st === 'AWAITING_APPROVAL' || st === 'Awaiting Submission Approval' || a.verdict === 'Ready for Manual Submit') ? '[Awaiting Approval] ' : '';
        return `<option value="${Number(a.id)}">${escapeHtml(tag + a.problem_id + '. ' + a.title + ' — ' + st)}</option>`;
      }).join('');
      sel.value = String(chosen.id);

      const st = chosen.submission_status || chosen.verdict || 'Pending';
      badge.outerHTML = submissionStatusBadge(st).replace('<span ', '<span id="review-status-badge" ');

      const samplePassed = String(chosen.sample_test_status || '').toLowerCase() === 'passed';
      const isContest = String(chosen.problem_url || '').toLowerCase().includes('/contest/');
      const isAwaiting = st === 'AWAITING_APPROVAL' || st === 'Awaiting Submission Approval' || chosen.verdict === 'Ready for Manual Submit' || chosen.verdict === 'Awaiting Submission Approval';
      const alreadySubmitted = Boolean((chosen.submission_id || '').trim() || chosen.verdict === 'Accepted' || st === 'ACCEPTED');
      const canSubmit = samplePassed && isAwaiting && !alreadySubmitted && !isContest && !running && !!(chosen.c_solution || '').trim();
      const canAuthorizedSubmit = st === 'AWAITING_APPROVAL' && !alreadySubmitted && !isContest && !running && !!(chosen.c_solution || '').trim();
      const isRecoverable = !running && (
        st === 'SUBMITTED' ||
        st === 'Submitting' ||
        st === 'Judging' ||
        chosen.verdict === 'Unverified (Timeout)' ||
        st === 'MANUAL_SUBMISSION_REQUIRED' ||
        st === 'SUBMISSION_FAILED'
      );

      btnApprove.classList.toggle('hidden', !isAwaiting || alreadySubmitted);
      btnApprove.disabled = !canSubmit;
      if (btnLocal) btnLocal.disabled = running || !(chosen.c_solution || '').trim();
      if (btnReview) btnReview.disabled = !(chosen.c_solution || '').trim();
      if (btnAppOnly) btnAppOnly.disabled = running || alreadySubmitted || isContest || !(chosen.c_solution || '').trim();
      if (btnSub) btnSub.disabled = !canAuthorizedSubmit;
      if (btnRecover) {
        btnRecover.classList.toggle('hidden', !isRecoverable);
        btnRecover.disabled = !isRecoverable;
      }
      if (btnOpen) btnOpen.href = chosen.problem_url || 'https://leetcode.com/problemset/';

      const testOutStr = String(chosen.sample_test_output || '');
      let testModeBadge = '<span class="badge b-blue">Validation: Static GNU C11</span>';
      if (testOutStr.includes('[NATIVE COMPILED')) {
        testModeBadge = '<span class="badge b-green">Testing: Native Compiled GCC/Clang</span>';
      } else if (testOutStr.includes('[BROWSER SAMPLE') || (samplePassed && !testOutStr.includes('[STATIC'))) {
        testModeBadge = '<span class="badge b-green">Testing: LeetCode Browser Sample</span>';
      } else if (chosen.sample_test_status === 'static_only_no_compiler' || testOutStr.includes('[STATIC')) {
        testModeBadge = '<span class="badge b-yellow">Validation: Static Check Only (No Compiler)</span>';
      }

      const acctUser = chosen.account_username
        ? `${chosen.account_name || ''} (@${chosen.account_username})`
        : `${chosen.account_name || 'Account #' + chosen.account_id} (Not linked)`;

      let html = `
        <div style="display:flex; flex-wrap:wrap; gap:8px; align-items:center; justify-content:space-between; margin-bottom:12px;">
          <div style="display:flex; flex-wrap:wrap; gap:8px; align-items:center;">
            <a href="${escapeHtml(chosen.problem_url || '#')}" target="_blank" rel="noopener">
              <strong>${escapeHtml(chosen.problem_id)}. ${escapeHtml(chosen.title)}</strong>
            </a>
            ${diffBadge(chosen.difficulty || '')}
            <span class="badge b-blue">Account: ${escapeHtml(acctUser)}</span>
            ${testModeBadge}
            <span class="badge ${samplePassed ? 'b-green' : chosen.sample_test_status === 'failed' ? 'b-red' : 'b-muted'}">Tests: ${escapeHtml(chosen.sample_test_status || 'pending')}</span>
            ${submissionStatusBadge(st)}
            ${chosen.verdict ? verdictBadge(chosen.verdict) : ''}
          </div>
          <div style="display:flex; gap:8px; flex-wrap:wrap;">
            <button class="btn btn-sm" onclick="copyAttemptCode(${Number(chosen.id)})">Copy C Code</button>
            <a class="btn btn-sm" href="${escapeHtml(chosen.problem_url || '#')}" target="_blank" rel="noopener">Open in LeetCode</a>
          </div>
        </div>
      `;

      if (chosen.submission_url) {
        html += `<div style="margin-bottom:10px;">
          <strong>Submission Record:</strong>
          <a href="${escapeHtml(chosen.submission_url)}" target="_blank" rel="noopener">#${escapeHtml(chosen.submission_id)}</a>
          &bull; Verdict: <strong>${escapeHtml(chosen.verdict || '-')}</strong>
          &bull; Runtime: <strong>${escapeHtml(chosen.runtime_ms || '-')}</strong>
          &bull; Memory: <strong>${escapeHtml(chosen.memory_mb || '-')}</strong>
        </div>`;
      } else {
        html += `<div class="sub" style="margin-bottom:10px;">
          <strong>Submission Status:</strong> ${escapeHtml(st)} &bull; <strong>Final Verdict:</strong> ${escapeHtml(chosen.verdict || 'Not submitted yet')}
          ${chosen.runtime_ms || chosen.memory_mb ? ` &bull; Sample Runtime/Mem: ${escapeHtml(chosen.runtime_ms || '-')} / ${escapeHtml(chosen.memory_mb || '-')}` : ''}
        </div>`;
      }

      if (chosen.sample_test_output) {
        html += `<div style="margin-bottom:10px;"><strong>Validation / Sample Test Results:</strong><pre>${escapeHtml(chosen.sample_test_output)}</pre></div>`;
      }
      if (chosen.error_details) {
        html += `<div style="margin-bottom:10px;"><strong>Error / Safety Details:</strong><pre>${escapeHtml(chosen.error_details)}</pre></div>`;
      }
      if (chosen.c_solution) {
        html += `<div id="review-code-block"><strong>Generated C (GNU C11) Code:</strong><pre>${escapeHtml(chosen.c_solution)}</pre></div>`;
      }
      body.innerHTML = html;
    }

    function renderSubmissionAuditTable(logs) {
      const abody = document.getElementById('submission-audit-body');
      if (!abody) return;
      if (!logs || !logs.length) {
        abody.innerHTML = '<tr><td colspan="8" class="sub">No submission audit records yet for this account.</td></tr>';
        return;
      }
      abody.innerHTML = logs.map(l => `
        <tr>
          <td class="sub">${escapeHtml(l.submission_timestamp)}</td>
          <td><a href="${escapeHtml(l.problem_url || '#')}" target="_blank" rel="noopener">${escapeHtml(l.problem_id)}. ${escapeHtml(l.problem_title)}</a></td>
          <td class="sub">${escapeHtml(l.programming_language)}</td>
          <td>${submissionStatusBadge(l.status)}</td>
          <td class="sub">${escapeHtml(l.submission_authorization)}</td>
          <td class="sub">${escapeHtml(l.validation_result || '-')}</td>
          <td class="sub">${escapeHtml(l.submission_result || '-')}</td>
          <td class="sub">${escapeHtml(l.error_details || '-')}</td>
        </tr>
      `).join('');
    }

    function onReviewAttemptChange() {
      const sel = document.getElementById('review-attempt-select');
      selectedReviewAttemptId = sel && sel.value ? Number(sel.value) : null;
      if (latestState) {
        renderSubmissionReview(latestState.review_attempts || [], !!latestState.runtime?.is_running, latestState.submission_env || null);
      }
    }

    async function generateSubmissionSolution() {
      try { const res = await postAction('/api/submission/generate' + acctQs()); showToast(res.message); refreshState(); }
      catch (e) { showToast(e.message); }
    }

    async function runSubmissionLocalTests() {
      if (!selectedReviewAttemptId) { showToast('Select an attempt first.'); return; }
      try { const res = await postAction(`/api/submission/${Number(selectedReviewAttemptId)}/local-tests`); showToast(res.message); refreshState(); }
      catch (e) { showToast(e.message); }
    }

    function reviewSubmissionSolution() {
      const block = document.getElementById('review-code-block') || document.getElementById('submission-review-body');
      if (block) {
        block.scrollIntoView({ behavior: 'smooth', block: 'center' });
        showToast('Reviewing generated GNU C11 code and validation summary below.');
      }
    }

    async function approveSubmissionOnly() {
      if (!selectedReviewAttemptId) { showToast('Select an attempt first.'); return; }
      try {
        const res = await postAction(`/api/submission/${Number(selectedReviewAttemptId)}/approve`);
        if (res.confirmation_nonce) {
          lastApprovalNonces[Number(selectedReviewAttemptId)] = res.confirmation_nonce;
        }
        showToast(res.message);
        refreshState();
      }
      catch (e) { showToast(e.message); }
    }

    function openSubmitConfirmationModal(attemptId, endpointMode) {
      const att = (latestState?.review_attempts || []).find(a => Number(a.id) === Number(attemptId));
      if (!att) {
        showToast('Selected attempt not found for active account.');
        return;
      }
      if (selectedAccountId && Number(att.account_id) !== Number(selectedAccountId)) {
        showToast('Account mismatch prevented: switch to the owning account before submitting.');
        return;
      }
      pendingConfirmTarget = { attemptId: Number(attemptId), mode: endpointMode, accountId: Number(att.account_id) };
      const acctUser = att.account_username ? `${att.account_name} (@${att.account_username})` : `${att.account_name || 'Account #' + att.account_id}`;
      document.getElementById('submit-confirm-body').innerHTML = `
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-bottom:10px; color:var(--text);">
          <div><strong>Account:</strong> ${escapeHtml(acctUser)} (ID #${Number(att.account_id)})</div>
          <div><strong>Language:</strong> C (GNU C11)</div>
          <div><strong>Problem:</strong> ${escapeHtml(att.problem_id)}. ${escapeHtml(att.title)}</div>
          <div><strong>Test Status:</strong> ${escapeHtml(att.sample_test_status || 'pending')}</div>
        </div>
        ${att.sample_test_output ? `<div style="margin-bottom:8px;"><strong>Validation / Test Output:</strong><pre style="max-height:140px;">${escapeHtml(att.sample_test_output)}</pre></div>` : ''}
        <div><strong>C Code to Submit:</strong><pre style="max-height:220px;">${escapeHtml(att.c_solution || '')}</pre></div>
      `;
      document.getElementById('confirm-submit-checkbox').checked = false;
      document.getElementById('btn-confirm-submit-execute').disabled = true;
      document.getElementById('submit-confirm-modal').classList.remove('hidden');
    }

    function closeSubmitConfirmModal() {
      pendingConfirmTarget = null;
      document.getElementById('submit-confirm-modal')?.classList.add('hidden');
    }

    async function executeConfirmedSubmission() {
      if (!pendingConfirmTarget) return;
      const { attemptId, mode, accountId } = pendingConfirmTarget;
      const checked = document.getElementById('confirm-submit-checkbox')?.checked;
      if (!checked) {
        showToast('Please check the explicit confirmation box first.');
        return;
      }
      const nonce = lastApprovalNonces[attemptId] || '';
      delete lastApprovalNonces[attemptId];
      const url = mode === 'submission'
        ? `/api/submission/${Number(attemptId)}/submit`
        : `/api/attempts/${Number(attemptId)}/approve-submit`;
      closeSubmitConfirmModal();
      try {
        const res = await postAction(url, {
          expected_account_id: Number(selectedAccountId || accountId),
          confirmed: true,
          confirmation_nonce: nonce,
        });
        showToast(res.message);
        refreshState();
      } catch (e) {
        showToast(e.message);
      }
    }

    async function submitAuthorizedSolution() {
      if (!selectedReviewAttemptId) { showToast('Select an attempt first.'); return; }
      openSubmitConfirmationModal(selectedReviewAttemptId, 'submission');
    }

    async function recoverAttemptSubmission() {
      if (!selectedReviewAttemptId) { showToast('Select an attempt first.'); return; }
      try {
        const res = await postAction(`/api/submission/${Number(selectedReviewAttemptId)}/recover${acctQs()}`);
        showToast(res.message);
        refreshState();
      } catch (e) { showToast(e.message); }
    }

    function viewSubmissionHistory() {
      const histBtn = Array.from(document.querySelectorAll('.tab')).find(b => b.textContent.includes('Run History'));
      switchTab('history', histBtn || null);
      document.getElementById('submission-audit-card')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    function selectReviewAttempt(attemptId) {
      selectedReviewAttemptId = Number(attemptId);
      if (latestState) {
        renderSubmissionReview(latestState.review_attempts || [], !!latestState.runtime?.is_running, latestState.submission_env || null);
      }
      document.getElementById('submission-review-card')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    async function approveSelectedReviewAttempt() {
      if (!selectedReviewAttemptId) return;
      openSubmitConfirmationModal(selectedReviewAttemptId, 'attempt');
    }

    async function approveAttemptSubmission(attemptId) {
      openSubmitConfirmationModal(attemptId, 'attempt');
    }

    async function copyAttemptCode(attemptId) {
      const att = (latestState?.review_attempts || []).find(a => Number(a.id) === Number(attemptId));
      if (!att || !att.c_solution) {
        showToast('No generated C code to copy.');
        return;
      }
      try {
        await navigator.clipboard.writeText(att.c_solution);
        showToast('Copied C solution to clipboard.');
      } catch (e) {
        showToast('Clipboard copy failed; select code manually.');
      }
    }

    function openProblemModal(idx) {
      const p = latestState?.today?.problems?.[idx];
      if (!p) return;
      document.getElementById('modal-title').textContent = `${p.problem_id}. ${p.title} (${p.difficulty})`;
      let body = `<p><strong>Status / Verdict:</strong> ${escapeHtml(p.verdict)} &bull; <a href="${escapeHtml(p.problem_url)}" target="_blank" rel="noopener">Open in LeetCode</a></p>`;
      if (p.submission_url) {
        body += `<p><strong>Submission:</strong> <a href="${escapeHtml(p.submission_url)}" target="_blank">${escapeHtml(p.submission_id)}</a></p>`;
      }
      if (p.complexity_notes) {
        body += `<p><strong>Analysis:</strong></p><pre>${escapeHtml(p.complexity_notes)}</pre>`;
      }
      if (p.error_details) {
        body += `<p><strong>Error Details:</strong></p><pre>${escapeHtml(p.error_details)}</pre>`;
      }
      body += `<p><strong>C Solution:</strong></p><pre>${escapeHtml(p.c_solution || '// No code recorded')}</pre>`;
      document.getElementById('modal-body').innerHTML = body;
      document.getElementById('code-modal').classList.remove('hidden');
    }

    function closeModal() {
      document.getElementById('code-modal').classList.add('hidden');
    }

    function openAccountModal(accountId) {
      const modal = document.getElementById('account-modal');
      if (accountId === null) {
        document.getElementById('acct-modal-title').textContent = 'Add LeetCode Account';
        document.getElementById('acct-form-id').value = '';
        document.getElementById('acct-form-name').value = '';
        document.getElementById('acct-form-target').value = 5;
        document.getElementById('acct-form-diff').value = 'progressive';
        document.getElementById('acct-form-fix').value = 1;
        document.getElementById('acct-form-retries').checked = false;
      } else {
        const acct = (latestState?.accounts || []).find(a => a.id === accountId);
        if (!acct) return;
        document.getElementById('acct-modal-title').textContent = `Edit Account — ${acct.display_name}`;
        document.getElementById('acct-form-id').value = acct.id;
        document.getElementById('acct-form-name').value = acct.display_name;
        document.getElementById('acct-form-target').value = acct.daily_target_count;
        document.getElementById('acct-form-diff').value = acct.difficulty_mode;
        document.getElementById('acct-form-fix').value = acct.max_sample_fix_attempts;
        document.getElementById('acct-form-retries').checked = !!acct.allow_retries;
      }
      modal.classList.remove('hidden');
    }

    function closeAccountModal() {
      document.getElementById('account-modal').classList.add('hidden');
    }

    async function submitAccountForm(e) {
      e.preventDefault();
      const idVal = document.getElementById('acct-form-id').value;
      const payload = {
        display_name: document.getElementById('acct-form-name').value.trim(),
        daily_target_count: Number(document.getElementById('acct-form-target').value || 5),
        difficulty_mode: document.getElementById('acct-form-diff').value,
        max_sample_fix_attempts: Number(document.getElementById('acct-form-fix').value || 1),
        allow_retries: document.getElementById('acct-form-retries').checked,
      };
      try {
        const res = idVal
          ? await apiRequest(`/api/accounts/${idVal}`, 'PATCH', payload)
          : await apiRequest('/api/accounts', 'POST', payload);
        closeAccountModal();
        if (!idVal && res.account?.id) {
          selectedAccountId = res.account.id;
        }
        showToast(res.message);
        refreshState();
      } catch (err) { showToast(err.message); }
    }

    async function apiRequest(url, method = 'POST', bodyObj = undefined) {
      const res = await fetch(url, {
        method,
        headers: { 'Content-Type': 'application/json' },
        body: bodyObj !== undefined ? JSON.stringify(bodyObj) : undefined,
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || data.message || 'Request failed');
      }
      return data;
    }

    async function postAction(url, bodyObj) {
      return apiRequest(url, 'POST', bodyObj);
    }

    function acctQs() {
      return selectedAccountId ? `?account_id=${encodeURIComponent(selectedAccountId)}` : '';
    }

    async function loginAccount(id) {
      try { const res = await postAction(`/api/accounts/${id}/login`); showToast(res.message); refreshState(); }
      catch (e) { showToast(e.message); }
    }

    async function testAccount(id) {
      try { const res = await postAction(`/api/accounts/${id}/test-connection`); showToast(res.message); refreshState(); }
      catch (e) { showToast(e.message); }
    }

    async function runOneAccount(id) {
      selectedAccountId = id;
      try { const res = await postAction(`/api/accounts/${id}/run`); showToast(res.message); refreshState(); }
      catch (e) { showToast(e.message); }
    }

    async function runAllAccounts() {
      try { const res = await postAction('/api/accounts/run-all'); showToast(res.message); refreshState(); }
      catch (e) { showToast(e.message); }
    }

    async function toggleAccountEnabled(id, enable) {
      try { const res = await apiRequest(`/api/accounts/${id}`, 'PATCH', { enabled: enable }); showToast(res.message); refreshState(); }
      catch (e) { showToast(e.message); }
    }

    async function setDefaultAccount(id) {
      try { const res = await postAction(`/api/accounts/${id}/default`); selectedAccountId = id; showToast(res.message); refreshState(); }
      catch (e) { showToast(e.message); }
    }

    async function removeAccount(id, name) {
      if (!confirm(`Remove account "${name}" from LeetCode Autopilot?\\n(Your Chrome profile folder on disk will not be deleted.)`)) {
        return;
      }
      try {
        const res = await apiRequest(`/api/accounts/${id}`, 'DELETE');
        if (selectedAccountId === id) selectedAccountId = null;
        showToast(res.message);
        refreshState();
      } catch (e) { showToast(e.message); }
    }

    async function startRun() {
      try { const res = await postAction('/api/run/start' + acctQs()); showToast(res.message); refreshState(); }
      catch (e) { showToast(e.message); }
    }

    async function stopRun() {
      try { const res = await postAction('/api/run/stop'); showToast(res.message); refreshState(); }
      catch (e) { showToast(e.message); }
    }

    async function resumeRun() {
      try { const res = await postAction('/api/run/resume'); showToast(res.message); refreshState(); }
      catch (e) { showToast(e.message); refreshState(); }
    }

    async function startTestOne() {
      try { const res = await postAction('/api/test-one/start' + acctQs()); showToast(res.message); refreshState(); }
      catch (e) { showToast(e.message); }
    }

    async function approveTestOne() {
      try { const res = await postAction('/api/test-one/approve' + acctQs()); showToast(res.message); refreshState(); }
      catch (e) { showToast(e.message); }
    }

    async function discardTestOne() {
      try { const res = await postAction('/api/test-one/discard' + acctQs()); showToast(res.message); refreshState(); }
      catch (e) { showToast(e.message); }
    }

    async function openLogin() {
      try { const res = await postAction('/api/session/login' + acctQs()); showToast(res.message); }
      catch (e) { showToast(e.message); }
    }

    async function verifySession() {
      try { const res = await postAction('/api/session/check' + acctQs()); showToast(res.message); }
      catch (e) { showToast(e.message); }
    }

    async function saveSettings(e) {
      e.preventDefault();
      try {
        const payload = {
          ai_provider: document.getElementById('s-provider').value,
          ai_model: document.getElementById('s-model').value,
          openai_base_url: document.getElementById('s-baseurl').value,
          api_key: document.getElementById('s-apikey').value,
          daily_target_count: Number(document.getElementById('s-target').value || 5),
          difficulty_mode: document.getElementById('s-diff').value,
          allow_retries: document.getElementById('s-retries').checked,
          max_sample_fix_attempts: Number(document.getElementById('s-fix').value || 1),
        };
        const res = await postAction('/api/settings', payload);
        document.getElementById('s-apikey').value = '';
        settingsLoadedOnce = false;
        showToast(res.message);
        refreshState();
      } catch (err) {
        showToast(err.message);
      }
    }

    async function testAI() {
      const out = document.getElementById('ai-test-result');
      out.textContent = 'Testing connection...';
      try {
        const res = await postAction('/api/settings/test-ai');
        out.textContent = (res.ok ? '[OK] ' : '[Error] ') + res.message;
        out.style.color = res.ok ? '#86efac' : '#fca5a5';
      } catch (e) {
        out.textContent = e.message;
        out.style.color = '#fca5a5';
      }
    }

    refreshState();
    setInterval(refreshState, 4000);
  </script>
</body>
</html>
"""
