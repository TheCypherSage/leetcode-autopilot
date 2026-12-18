"""Command-line entrypoints for LeetCode Autopilot (single & multi-account)."""

from __future__ import annotations

import argparse
import sys

import uvicorn

from src.ai_engine import test_ai_connection
from src.browser import run_interactive_login, verify_saved_session
from src.config import OFFICIAL_SUBMISSION_POLICY_REASON, ensure_directories, load_settings, today_date_str
from src.db import Database
from src.lock import request_resume, request_stop
from src.logging_setup import setup_logging
from src.runner import (
    approve_and_submit_attempt,
    execute_daily_run,
    get_automation_state,
    run_account,
    run_all_accounts,
    run_test_one_problem,
    submit_approved_test_one,
)
from submission.submission_manager import SubmissionManager


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    ensure_directories()

    parser = argparse.ArgumentParser(
        prog="leetcode-autopilot",
        description="Multi-account LeetCode C solver & local dashboard.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-db", help="Initialize/migrate SQLite database and project folders.")
    sub.add_parser("accounts", help="List configured LeetCode accounts and status.")

    login_p = sub.add_parser("login", help="Open Chrome for manual LeetCode login.")
    login_p.add_argument("--account-id", type=int, default=None, help="Target account ID.")

    check_p = sub.add_parser("check-login", help="Verify saved persistent LeetCode login session.")
    check_p.add_argument("--account-id", type=int, default=None, help="Target account ID.")

    sub.add_parser("check-ai", help="Verify AI provider configuration and connectivity.")

    run_p = sub.add_parser("run", help="Run automation for one account (or all enabled if scheduled).")
    run_p.add_argument(
        "--source",
        default="manual",
        choices=["manual", "scheduled", "logon", "startup", "dashboard"],
        help="Trigger source recorded in run history.",
    )
    run_p.add_argument("--account-id", type=int, default=None, help="Run specific account ID.")

    run_all_p = sub.add_parser("run-all", help="Run all enabled accounts sequentially.")
    run_all_p.add_argument(
        "--source",
        default="manual",
        choices=["manual", "scheduled", "logon", "startup", "dashboard"],
        help="Trigger source recorded in run history.",
    )

    dash_p = sub.add_parser("dashboard", help="Start the local web dashboard.")
    dash_p.add_argument("--port", type=int, default=0, help="Override dashboard port.")
    dash_p.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1).")

    status_p = sub.add_parser("status", help="Print today's progress and session status.")
    status_p.add_argument("--account-id", type=int, default=None, help="Target account ID.")

    t1_p = sub.add_parser("test-one", help="Select 1 unsolved Easy problem, test in C, and wait for approval.")
    t1_p.add_argument("--account-id", type=int, default=None, help="Target account ID.")

    app_p = sub.add_parser("approve-test-one", help="Submit the approved Test One Problem solution.")
    app_p.add_argument("--account-id", type=int, default=None, help="Target account ID.")

    att_p = sub.add_parser("approve-attempt", help="Submit an approved sample-tested problem attempt.")
    att_p.add_argument("--attempt-id", type=int, required=True, help="Problem attempt ID.")

    sg_p = sub.add_parser("submission-generate", help="[submission module] Fetch Easy problem and generate C solution.")
    sg_p.add_argument("--account-id", type=int, default=None, help="Target account ID.")
    sg_p.add_argument("--slug", default=None, help="Optional LeetCode problem slug.")

    st_p = sub.add_parser("submission-test", help="[submission module] Validate & run local tests for an attempt.")
    st_p.add_argument("--attempt-id", type=int, required=True, help="Attempt ID.")
    st_p.add_argument("--browser-sample", action="store_true", help="Run LeetCode sample tests in Chrome if no local compiler exists.")

    sa_p = sub.add_parser("submission-approve", help="[submission module] Approve an attempt for submission.")
    sa_p.add_argument("--attempt-id", type=int, required=True, help="Attempt ID.")

    ss_p = sub.add_parser("submission-submit", help="[submission module] Submit an explicitly approved attempt.")
    ss_p.add_argument("--attempt-id", type=int, required=True, help="Attempt ID.")
    ss_p.add_argument("--expected-account-id", type=int, default=None, help="Verify attempt belongs to expected account ID.")
    ss_p.add_argument("--confirmed", action="store_true", help="Explicit user confirmation for this submission.")
    ss_p.add_argument("--nonce", default=None, help="One-time confirmation nonce from approval.")

    sr_p = sub.add_parser("submission-recover", help="[submission module] Recover timed-out/interrupted submission verdict without re-submitting.")
    sr_p.add_argument("--attempt-id", type=int, required=True, help="Attempt ID.")
    sr_p.add_argument("--expected-account-id", type=int, default=None, help="Verify attempt belongs to expected account ID.")

    sh_p = sub.add_parser("submission-history", help="[submission module] Show persistent submission audit log.")
    sh_p.add_argument("--account-id", type=int, default=None, help="Target account ID.")

    sub.add_parser("resume", help="Resume an active run paused for manual CAPTCHA verification.")
    sub.add_parser("cancel", help="Cancel an active or paused run cleanly.")

    args = parser.parse_args(argv)
    settings = load_settings()

    if args.command == "init-db":
        db = Database()
        print(f"Database ready at: {db.db_path}")
        return 0

    if args.command == "accounts":
        db = Database()
        for acct in db.list_accounts():
            default_tag = " [DEFAULT]" if acct["is_default"] else ""
            enabled_tag = "ENABLED" if acct["enabled"] else "DISABLED"
            print(
                f"#{acct['id']} {acct['display_name']}{default_tag} | {enabled_tag} | "
                f"user={acct['leetcode_username'] or '-'} | session={acct['session_status']} | "
                f"target={acct['daily_target_count']}/day | solved={acct['solved_count']}"
            )
        return 0

    if args.command == "login":
        status = run_interactive_login(account_id=args.account_id)
        print(status.message)
        return 0 if status.logged_in else 1

    if args.command == "check-login":
        status = verify_saved_session(account_id=args.account_id)
        print(status.message)
        return 0 if status.logged_in else 1

    if args.command == "check-ai":
        ok, msg = test_ai_connection(settings)
        print(msg)
        return 0 if ok else 1

    if args.command == "run":
        if args.source in ("scheduled", "logon", "startup") and args.account_id is None:
            res = run_all_accounts(trigger_source=args.source, allow_auto_submit=True)
            print(f"[{res.get('status')}] {res.get('message')}")
            return 0 if res.get("status") in ("completed", "cancelled") else 1
        if args.account_id is not None:
            summary = run_account(args.account_id, trigger_source=args.source, allow_auto_submit=True)
        else:
            summary = execute_daily_run(
                trigger_source=args.source,
                account_id=args.account_id,
                allow_auto_submit=True,
            )
        print(f"[{summary.status}] {summary.message}")
        if summary.report_path:
            print(f"Report: {summary.report_path}")
        return 0 if summary.status in ("completed", "stopped", "cancelled") else 1

    if args.command == "run-all":
        res = run_all_accounts(trigger_source=args.source, allow_auto_submit=True)
        print(f"[{res.get('status')}] {res.get('message')}")
        return 0 if res.get("status") in ("completed", "cancelled") else 1

    if args.command == "dashboard":
        port = args.port or settings.dashboard_port
        print(f"Starting LeetCode Autopilot Dashboard at http://{args.host}:{port}")
        uvicorn.run("src.dashboard:app", host=args.host, port=port, reload=False, log_level="warning")
        return 0

    if args.command == "status":
        db = Database()
        aid = args.account_id if args.account_id is not None else db.get_default_account_id()
        acct = db.get_account(aid) or {}
        date_str = today_date_str(settings.app_timezone)
        accepted = db.get_today_accepted_slugs(date_str, account_id=aid)
        latest = db.get_today_latest_per_problem(date_str, account_id=aid)
        target = int(acct.get("daily_target_count") or settings.daily_target_count)
        print(f"Date ({settings.app_timezone}): {date_str}")
        print(f"Account: #{aid} {acct.get('display_name', '')} ({acct.get('leetcode_username') or '-'})")
        print(f"Today's Progress: {len(accepted)}/{target} Accepted ({len(latest)} attempted)")
        print(f"Session Status: {acct.get('session_status', 'unknown')}")
        print(f"AI Configured: {settings.is_ai_configured()} ({settings.ai_provider} / {settings.ai_model})")
        return 0

    if args.command == "test-one":
        result = run_test_one_problem(account_id=args.account_id)
        print(f"[{result.get('status')}] {result.get('message')}")
        return 0 if result.get("status") == "awaiting_approval" else 1

    if args.command == "approve-test-one":
        result = submit_approved_test_one(account_id=args.account_id)
        print(f"[{result.get('status')}] {result.get('message')}")
        return 0 if result.get("status") == "submitted" else 1

    if args.command == "approve-attempt":
        result = approve_and_submit_attempt(args.attempt_id)
        print(f"[{result.get('status')}] {result.get('message')}")
        return 0 if result.get("status") == "submitted" else 1

    if args.command == "submission-generate":
        mgr = SubmissionManager()
        result = mgr.generate_solution_step(account_id=args.account_id, title_slug=args.slug)
        print(f"[{result.get('status')}] {result.get('message')}")
        return 0 if result.get("status") == "GENERATED" else 1

    if args.command == "submission-test":
        mgr = SubmissionManager()
        result = mgr.run_local_tests_step(
            args.attempt_id,
            run_browser_sample_fallback=args.browser_sample,
        )
        print(f"[{result.get('status')}] {result.get('message')}")
        return 0 if result.get("status") in ("LOCALLY_VALIDATED", "GENERATED") else 1

    if args.command == "submission-approve":
        mgr = SubmissionManager()
        result = mgr.approve_submission_step(args.attempt_id)
        print(f"[{result.get('status')}] {result.get('message')}")
        return 0 if result.get("status") == "AWAITING_APPROVAL" else 1

    if args.command == "submission-submit":
        mgr = SubmissionManager()
        result = mgr.submit_authorized_step(
            args.attempt_id,
            authorization_confirmed=bool(args.confirmed),
            expected_account_id=args.expected_account_id,
            confirmation_nonce=args.nonce,
        )
        print(f"[{result.get('status')}] {result.get('message')}")
        return 0 if result.get("status") in ("SUBMITTED", "ACCEPTED") else 1

    if args.command == "submission-recover":
        mgr = SubmissionManager()
        result = mgr.recover_submission_step(
            args.attempt_id,
            expected_account_id=args.expected_account_id,
        )
        print(f"[{result.get('status')}] {result.get('message')}")
        return 0 if result.get("status") in ("ACCEPTED", "WRONG_ANSWER", "COMPILATION_ERROR", "TIME_LIMIT_EXCEEDED", "RUNTIME_ERROR") else 1

    if args.command == "submission-history":
        mgr = SubmissionManager()
        for row in mgr.list_submission_history(account_id=args.account_id, limit=30):
            print(
                f"#{row['id']} [{row['submission_timestamp']}] {row['problem_id']}. {row['problem_title']} "
                f"| {row['programming_language']} | status={row['status']} | auth={row['submission_authorization']} "
                f"| res={row['submission_result'] or '-'}"
            )
        return 0

    if args.command == "resume":
        state = get_automation_state()
        if state.get("status") != "awaiting_manual_verification":
            print(f"Not awaiting manual verification (current state: {state.get('status')}).")
            return 1
        request_resume()
        print("Resume signal sent. Waiting for open browser verification check...")
        return 0

    if args.command == "cancel":
        request_stop()
        print("Cancel signal sent.")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
