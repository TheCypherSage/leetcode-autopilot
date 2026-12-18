"""Educational submission workflow orchestrator with strict authorization & persistent audit logging."""

from __future__ import annotations

import json
import re
import secrets
from pathlib import Path
from typing import Any

from src.ai_engine import AIConfigError, AIProviderError, AISolutionEngine, validate_c_solution
from src.browser import (
    BrowserConflictError,
    ChallengeBlockedError,
    RunCancelledError,
    VerificationUnresolvedError,
    check_login_status,
    open_persistent_chrome,
    record_session_status,
    resolve_account_context,
)
from src.config import MAX_CORRECTION_ATTEMPTS, now_in_app_tz, today_date_str
from src.db import Database, compute_code_hash
from src.leetcode_client import (
    ContestRestrictedError,
    ExecutionResult,
    LanguageSelectionError,
    ProblemCandidate,
    check_existing_submission_verdict,
    fetch_unsolved_candidates,
    inject_c_code_into_editor,
    open_and_read_problem,
    open_problem_page,
    run_sample_tests,
    select_c_language,
    submit_and_wait_verdict,
    verify_c_language_selected,
)
from src.lock import acquire_run_lock, clear_resume, clear_stop, read_lock_info
from src.logging_setup import _SECRET_PATTERNS
from src.notify import send_windows_notification
from src.reporter import generate_daily_report
from submission.submission_config import SubmissionConfig, get_submission_logger, load_submission_config
from submission.submission_status import (
    SubmissionState,
    map_verdict_to_state,
)
from submission.submission_validator import (
    ValidationReport,
    find_c_compiler,
    get_compiler_info,
    validate_and_test_locally,
)


class SubmissionManager:
    """Manages step-by-step educational submission workflow without unauthorized auto-submit."""

    def __init__(
        self,
        *,
        db: Database | None = None,
        config: SubmissionConfig | None = None,
    ) -> None:
        self.config = config or load_submission_config()
        self.db = db or Database()
        self.logger = get_submission_logger()

    def _now_iso(self) -> str:
        tz = self.config.app_settings.app_timezone if self.config.app_settings else "Asia/Kolkata"
        return now_in_app_tz(tz).isoformat(timespec="seconds")

    def _today(self) -> str:
        tz = self.config.app_settings.app_timezone if self.config.app_settings else "Asia/Kolkata"
        return today_date_str(tz)

    def _sanitize_text(self, text: str) -> str:
        """Redact API keys, Bearer headers, and session cookies before writing audit logs."""
        cleaned = str(text or "")
        if not cleaned:
            return ""
        if self.config.app_settings:
            for secret in self.config.app_settings.all_secrets():
                if secret and secret in cleaned:
                    cleaned = cleaned.replace(secret, "***REDACTED***")
        for pat in _SECRET_PATTERNS:
            cleaned = pat.sub(r"\1***REDACTED***" if pat.groups >= 1 else "***REDACTED***", cleaned)
        cleaned = re.sub(
            r"((?:LEETCODE_SESSION|csrftoken|Cookie|Set-Cookie)['\":=\s]+)[^\s;,'\"]+",
            r"\1***REDACTED***",
            cleaned,
            flags=re.IGNORECASE,
        )
        return cleaned

    def _record_audit(
        self,
        *,
        account_id: int,
        attempt_id: int | None,
        problem_id: str,
        title_slug: str,
        problem_title: str,
        problem_url: str,
        status: SubmissionState,
        validation_result: str,
        submission_authorization: str,
        submission_result: str,
        error_details: str = "",
    ) -> int:
        ts = self._now_iso()
        lang = f"{self.config.language_name} ({self.config.language_standard})"
        clean_val = self._sanitize_text(validation_result)
        clean_res = self._sanitize_text(submission_result)
        clean_err = self._sanitize_text(error_details)
        audit_id = self.db.record_submission_audit(
            account_id=account_id,
            attempt_id=attempt_id,
            problem_id=problem_id,
            title_slug=title_slug,
            problem_title=problem_title,
            problem_url=problem_url,
            programming_language=lang,
            submission_timestamp=ts,
            status=status.value,
            validation_result=clean_val,
            submission_authorization=submission_authorization,
            submission_result=clean_res,
            error_details=clean_err,
        )
        entry = {
            "audit_id": audit_id,
            "account_id": account_id,
            "attempt_id": attempt_id,
            "problem_id": problem_id,
            "title_slug": title_slug,
            "problem_title": problem_title,
            "problem_url": problem_url,
            "programming_language": lang,
            "submission_timestamp": ts,
            "status": status.value,
            "validation_result": clean_val,
            "submission_authorization": submission_authorization,
            "submission_result": clean_res,
            "error_details": clean_err,
        }
        try:
            self.config.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.config.audit_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception as exc:
            self.logger.warning("Failed writing JSONL audit log: %s", exc)
        self.logger.info(
            "[acct=%s attempt=%s] %s (%s) -> status=%s auth=%s",
            account_id,
            attempt_id,
            problem_id,
            title_slug,
            status.value,
            submission_authorization,
        )
        return audit_id

    def _is_attempt_approved(self, attempt_id: int) -> bool:
        attempt = self.db.get_attempt(attempt_id)
        if not attempt:
            return False
        if str(attempt.get("submission_status") or "") == SubmissionState.AWAITING_APPROVAL.value:
            return True
        if str(attempt.get("verdict") or "") in ("Awaiting Submission Approval", "Ready for Manual Submit"):
            logs = self.db.get_submission_audit_logs(account_id=int(attempt["account_id"]), limit=20)
            for row in logs:
                if row.get("attempt_id") == attempt_id:
                    return str(row.get("submission_authorization") or "") == "user_approved"
        return False

    def get_environment_summary(self) -> dict[str, Any]:
        """Report honest local compiler & submission authorization status."""
        comp = get_compiler_info()
        return {
            "language": f"{self.config.language_name} ({self.config.language_standard})",
            "compiler_available": bool(comp["available"]),
            "compiler_name": comp["name"],
            "compiler_path": comp["path"],
            "compiler_version": comp["version"],
            "compiler_warning": comp["warning"],
            "allow_unattended_auto_submit": False,
            "require_explicit_approval": True,
            "policy_notice": self.config.policy_notice,
        }

    def generate_solution_step(
        self,
        account_id: int | None = None,
        *,
        title_slug: str | None = None,
    ) -> dict[str, Any]:
        """Step 1-2: Retrieve an unsolved Easy LeetCode problem and generate a GNU C11 solution."""
        settings = self.config.app_settings or load_submission_config().app_settings
        assert settings is not None
        if not settings.is_ai_configured():
            return {"status": "error", "message": settings.ai_setup_message()}

        aid, profile_dir, acct_name = resolve_account_context(self.db, account_id)
        existing_lock = read_lock_info()
        if existing_lock:
            return {
                "status": "already_running",
                "account_id": aid,
                "message": f"Another task ({existing_lock.get('mode')}) is currently active.",
            }

        with acquire_run_lock(mode="submission-generate"):
            clear_stop()
            clear_resume()
            run_date = self._today()
            run_id = self.db.create_run(
                run_date=run_date,
                trigger_source="submission_module",
                target_count=1,
                account_id=aid,
            )
            try:
                with open_persistent_chrome(headless=False, profile_dir=profile_dir) as (_pw, _ctx, page):
                    sess = check_login_status(page, navigate_home=True)
                    record_session_status(self.db, sess, account_id=aid)
                    if sess.challenge_detected:
                        msg = f"[{acct_name}] Verification required before fetching problems: {sess.challenge_reason}"
                        self._record_audit(
                            account_id=aid,
                            attempt_id=None,
                            problem_id="-",
                            title_slug=title_slug or "-",
                            problem_title=title_slug or "Problem Fetch",
                            problem_url="https://leetcode.com/problemset/",
                            status=SubmissionState.MANUAL_SUBMISSION_REQUIRED,
                            validation_result="not_run",
                            submission_authorization="not_authorized_challenge",
                            submission_result="not_submitted",
                            error_details=msg,
                        )
                        self.db.update_run(run_id, status="challenge_blocked", error_message=msg)
                        return {"status": SubmissionState.MANUAL_SUBMISSION_REQUIRED.value, "message": msg}

                    if not sess.logged_in:
                        msg = f"[{acct_name}] LeetCode login required. Use Connect / Login first."
                        self._record_audit(
                            account_id=aid,
                            attempt_id=None,
                            problem_id="-",
                            title_slug=title_slug or "-",
                            problem_title=title_slug or "Problem Fetch",
                            problem_url="https://leetcode.com/accounts/login/",
                            status=SubmissionState.SUBMISSION_FAILED,
                            validation_result="not_run",
                            submission_authorization="not_authenticated",
                            submission_result="not_submitted",
                            error_details=msg,
                        )
                        self.db.update_run(run_id, status="login_required", error_message=msg)
                        return {"status": SubmissionState.SUBMISSION_FAILED.value, "message": msg}

                    if title_slug:
                        cand = ProblemCandidate(
                            problem_id="",
                            title_slug=title_slug,
                            title=title_slug.replace("-", " ").title(),
                            difficulty="Easy",
                            ac_rate=50.0,
                            problem_url=f"https://leetcode.com/problems/{title_slug}/description/",
                        )
                    else:
                        excluded = self.db.get_attempted_slugs(account_id=aid)
                        cands = fetch_unsolved_candidates(
                            page,
                            excluded_slugs=excluded,
                            difficulty_targets=["Easy", "Easy", "Easy"],
                        )
                        if not cands:
                            msg = f"[{acct_name}] No eligible unsolved Easy problems found."
                            self.db.update_run(run_id, status="completed", summary=msg)
                            return {"status": "error", "message": msg}
                        cand = cands[0]

                    details = open_and_read_problem(page, cand)
                    if not details:
                        msg = f"[{acct_name}] Failed to load problem statement or C starter code for {cand.title_slug}."
                        self.db.update_run(run_id, status="error", error_message=msg)
                        return {"status": SubmissionState.SUBMISSION_FAILED.value, "message": msg}

                    ai_engine = AISolutionEngine(settings)
                    solution = ai_engine.generate_c_solution(
                        problem_id=details.problem_id,
                        title=details.title,
                        difficulty=details.difficulty,
                        statement=details.statement_text,
                        starter_code=details.c_starter_code,
                        sample_tests=details.sample_tests,
                    )

                    attempt_id = self.db.create_attempt(
                        run_id=run_id,
                        problem_id=details.problem_id,
                        title_slug=details.title_slug,
                        title=details.title,
                        difficulty=details.difficulty,
                        problem_url=details.problem_url,
                        date_selected=run_date,
                        c_solution=solution.c_code,
                        complexity_notes=solution.complexity_summary(),
                        verdict="Generated",
                        submission_status=SubmissionState.GENERATED.value,
                        account_id=aid,
                    )
                    self._record_audit(
                        account_id=aid,
                        attempt_id=attempt_id,
                        problem_id=details.problem_id,
                        title_slug=details.title_slug,
                        problem_title=details.title,
                        problem_url=details.problem_url,
                        status=SubmissionState.GENERATED,
                        validation_result="generated_awaiting_local_tests",
                        submission_authorization="not_authorized_pending",
                        submission_result="not_submitted",
                    )
                    self.db.update_run(
                        run_id,
                        status="completed",
                        attempted_count=1,
                        summary=f"[{acct_name}] Generated GNU C11 solution for {details.problem_id}. {details.title}",
                    )
                    return {
                        "status": SubmissionState.GENERATED.value,
                        "attempt_id": attempt_id,
                        "account_id": aid,
                        "attempt": self.db.get_attempt(attempt_id),
                        "message": f"[{acct_name}] Generated solution for {details.problem_id}. {details.title}. Run Local Tests next.",
                    }
            except (AIConfigError, AIProviderError, ChallengeBlockedError, BrowserConflictError, Exception) as exc:
                err_state = (
                    SubmissionState.MANUAL_SUBMISSION_REQUIRED
                    if isinstance(exc, ChallengeBlockedError)
                    else SubmissionState.SUBMISSION_FAILED
                )
                self._record_audit(
                    account_id=aid,
                    attempt_id=None,
                    problem_id="-",
                    title_slug=title_slug or "-",
                    problem_title=title_slug or "Solution Generation",
                    problem_url="https://leetcode.com/",
                    status=err_state,
                    validation_result="failed",
                    submission_authorization="not_authorized",
                    submission_result="not_submitted",
                    error_details=str(exc),
                )
                self.db.update_run(run_id, status="error", error_message=str(exc))
                return {"status": err_state.value, "account_id": aid, "message": str(exc)}

    def run_local_tests_step(
        self,
        attempt_id: int,
        *,
        starter_code: str = "",
        driver_c_code: str = "",
        test_cases: list[dict[str, str]] | None = None,
        run_browser_sample_fallback: bool = False,
        compiler_override: tuple[str, str] | None = None,
    ) -> dict[str, Any]:
        """Step 3-4: Validate C (GNU C11), compile locally if compiler exists, and execute test cases."""
        attempt = self.db.get_attempt(attempt_id)
        if not attempt:
            return {"status": "error", "message": f"Attempt #{attempt_id} not found."}

        aid = int(attempt["account_id"])
        c_code = str(attempt.get("c_solution") or "")
        pid = str(attempt.get("problem_id") or "")
        slug = str(attempt.get("title_slug") or "")
        title = str(attempt.get("title") or "")
        url = str(attempt.get("problem_url") or f"https://leetcode.com/problems/{slug}/")

        report: ValidationReport = validate_and_test_locally(
            c_code,
            starter_code=starter_code,
            driver_c_code=driver_c_code,
            test_cases=test_cases,
            compiler_override=compiler_override,
        )

        # If host lacks a local compiler and caller requests LeetCode browser sample testing
        browser_sample_res: ExecutionResult | None = None
        if report.static_passed and not report.compiler_available and run_browser_sample_fallback:
            profile_dir = Path(str((self.db.get_account(aid) or {}).get("profile_dir") or ""))
            try:
                with open_persistent_chrome(headless=False, profile_dir=profile_dir) as (_pw, _ctx, page):
                    open_problem_page(page, url)
                    select_c_language(page)
                    verify_c_language_selected(page, context="submission_module_sample_test")
                    inject_c_code_into_editor(page, c_code)
                    verify_c_language_selected(page, context="submission_module_before_sample")
                    browser_sample_res = run_sample_tests(page, slug)
            except (ChallengeBlockedError, LanguageSelectionError, BrowserConflictError, Exception) as exc:
                self._record_audit(
                    account_id=aid,
                    attempt_id=attempt_id,
                    problem_id=pid,
                    title_slug=slug,
                    problem_title=title,
                    problem_url=url,
                    status=SubmissionState.MANUAL_SUBMISSION_REQUIRED if isinstance(exc, ChallengeBlockedError) else SubmissionState.SUBMISSION_FAILED,
                    validation_result="browser_sample_test_blocked",
                    submission_authorization="not_authorized_pending",
                    submission_result="not_submitted",
                    error_details=str(exc),
                )
                return {
                    "status": (
                        SubmissionState.MANUAL_SUBMISSION_REQUIRED.value
                        if isinstance(exc, ChallengeBlockedError)
                        else SubmissionState.SUBMISSION_FAILED.value
                    ),
                    "attempt_id": attempt_id,
                    "message": str(exc),
                }

        if browser_sample_res is not None:
            validation_mode = "browser_sample_test"
            if browser_sample_res.passed:
                final_state = SubmissionState.LOCALLY_VALIDATED
                sample_status = "passed"
                sample_out = f"[BROWSER SAMPLE TEST]\n{browser_sample_res.raw_output or browser_sample_res.verdict}"
                err_txt = ""
                val_summary = f"[Browser Sample Test] Static GNU C11 valid + LeetCode sample tests passed ({browser_sample_res.verdict})."
            else:
                final_state = map_verdict_to_state(browser_sample_res.verdict)
                sample_status = "failed"
                sample_out = f"[BROWSER SAMPLE TEST]\n{browser_sample_res.error_details or browser_sample_res.verdict}"
                err_txt = browser_sample_res.error_details or browser_sample_res.verdict
                val_summary = f"[Browser Sample Test] Failed: {browser_sample_res.verdict}"
        else:
            validation_mode = report.validation_mode
            if not report.valid:
                final_state = report.state
                sample_status = "failed"
                sample_out = f"[{validation_mode.upper()}]\n{report.summary}"
                err_txt = "; ".join(report.errors)
                val_summary = report.summary
            elif report.compiled and report.local_tests_executed and report.local_tests_passed:
                final_state = SubmissionState.LOCALLY_VALIDATED
                sample_status = "passed"
                sample_out = f"[NATIVE COMPILED TEST]\n{json.dumps(report.test_results, ensure_ascii=False)}"
                err_txt = ""
                val_summary = f"[Native Compiled Test] {report.summary}"
            elif report.compiled:
                final_state = SubmissionState.LOCALLY_VALIDATED
                sample_status = "compiled_no_cases"
                sample_out = f"[NATIVE COMPILED CHECK]\n{report.summary}"
                err_txt = "; ".join(report.warnings)
                val_summary = f"[Native Compiled Check] {report.summary}"
            else:
                # Static validation passed, but no local compiler is available on Windows
                validation_mode = "static_validation"
                final_state = SubmissionState.GENERATED
                sample_status = "static_only_no_compiler"
                sample_out = f"[STATIC VALIDATION ONLY]\n{report.summary}"
                err_txt = "; ".join(report.warnings)
                val_summary = f"[Static Validation Only] {report.summary}"

        self.db.update_attempt(
            attempt_id,
            sample_test_status=sample_status,
            sample_test_output=sample_out,
            submission_status=final_state.value,
            verdict=final_state.value,
            error_details=err_txt,
        )
        self._record_audit(
            account_id=aid,
            attempt_id=attempt_id,
            problem_id=pid,
            title_slug=slug,
            problem_title=title,
            problem_url=url,
            status=final_state,
            validation_result=val_summary,
            submission_authorization="not_authorized_pending",
            submission_result="not_submitted",
            error_details=err_txt,
        )
        return {
            "status": final_state.value,
            "attempt_id": attempt_id,
            "validation_mode": validation_mode,
            "compiled": report.compiled,
            "compiler_available": report.compiler_available,
            "local_tests_executed": report.local_tests_executed,
            "local_tests_passed": report.local_tests_passed,
            "static_passed": report.static_passed,
            "test_results": report.test_results,
            "warnings": report.warnings,
            "errors": report.errors,
            "message": val_summary,
            "attempt": self.db.get_attempt(attempt_id),
        }

    def approve_submission_step(self, attempt_id: int) -> dict[str, Any]:
        """Step 6: Explicitly record user authorization before allowing submission."""
        attempt = self.db.get_attempt(attempt_id)
        if not attempt:
            return {"status": "error", "message": f"Attempt #{attempt_id} not found."}

        aid = int(attempt["account_id"])
        pid = str(attempt.get("problem_id") or "")
        slug = str(attempt.get("title_slug") or "")
        title = str(attempt.get("title") or "")
        url = str(attempt.get("problem_url") or f"https://leetcode.com/problems/{slug}/")
        c_code = str(attempt.get("c_solution") or "")

        val = validate_c_solution(c_code)
        if not val.valid:
            err = "; ".join(val.errors)
            self._record_audit(
                account_id=aid,
                attempt_id=attempt_id,
                problem_id=pid,
                title_slug=slug,
                problem_title=title,
                problem_url=url,
                status=SubmissionState.COMPILATION_ERROR,
                validation_result="failed_pre_approval_validation",
                submission_authorization="denied_invalid_code",
                submission_result="not_submitted",
                error_details=err,
            )
            return {"status": "error", "attempt_id": attempt_id, "message": f"Cannot approve invalid C code: {err}"}

        cur_sub_status = str(attempt.get("submission_status") or "")
        if str(attempt.get("sample_test_status") or "").lower() == "failed" or cur_sub_status in (
            SubmissionState.WRONG_ANSWER.value,
            SubmissionState.COMPILATION_ERROR.value,
            SubmissionState.TIME_LIMIT_EXCEEDED.value,
            SubmissionState.RUNTIME_ERROR.value,
            SubmissionState.SUBMISSION_FAILED.value,
            "Wrong Answer",
            "Compilation Error",
            "Time Limit Exceeded",
            "Runtime Error",
            "Submission Failed",
        ):
            msg = f"Cannot approve failed solution (current status: {cur_sub_status}). Regenerate or fix tests first."
            self._record_audit(
                account_id=aid,
                attempt_id=attempt_id,
                problem_id=pid,
                title_slug=slug,
                problem_title=title,
                problem_url=url,
                status=SubmissionState.SUBMISSION_FAILED,
                validation_result="blocked_failed_tests",
                submission_authorization="denied_failed_validation",
                submission_result="not_submitted",
                error_details=msg,
            )
            return {"status": "error", "attempt_id": attempt_id, "message": msg}

        if "/contest/" in url.lower():
            msg = "Contest submissions are not permitted via automation. Submit manually on LeetCode."
            self.db.update_attempt(
                attempt_id,
                submission_status=SubmissionState.MANUAL_SUBMISSION_REQUIRED.value,
                verdict=SubmissionState.MANUAL_SUBMISSION_REQUIRED.value,
                error_details=msg,
            )
            self._record_audit(
                account_id=aid,
                attempt_id=attempt_id,
                problem_id=pid,
                title_slug=slug,
                problem_title=title,
                problem_url=url,
                status=SubmissionState.MANUAL_SUBMISSION_REQUIRED,
                validation_result="contest_blocked",
                submission_authorization="denied_contest_url",
                submission_result="not_submitted",
                error_details=msg,
            )
            return {"status": SubmissionState.MANUAL_SUBMISSION_REQUIRED.value, "attempt_id": attempt_id, "message": msg}

        is_dup, dup_reason = self.db.has_duplicate_or_existing_submission(
            account_id=aid,
            title_slug=slug,
            code_hash=str(attempt.get("code_hash") or compute_code_hash(c_code)),
            attempt_id=attempt_id,
        )
        if is_dup:
            return {"status": "error", "attempt_id": attempt_id, "message": dup_reason}

        nonce = secrets.token_hex(12)
        self.db.set_state(f"approval_nonce_{attempt_id}", nonce)
        self.db.update_attempt(
            attempt_id,
            submission_status=SubmissionState.AWAITING_APPROVAL.value,
            verdict=SubmissionState.AWAITING_APPROVAL.value,
            error_details="",
        )
        self._record_audit(
            account_id=aid,
            attempt_id=attempt_id,
            problem_id=pid,
            title_slug=slug,
            problem_title=title,
            problem_url=url,
            status=SubmissionState.AWAITING_APPROVAL,
            validation_result="approved_for_user_submission",
            submission_authorization="user_approved",
            submission_result="not_submitted",
        )
        return {
            "status": SubmissionState.AWAITING_APPROVAL.value,
            "attempt_id": attempt_id,
            "confirmation_nonce": nonce,
            "attempt": self.db.get_attempt(attempt_id),
            "message": f"Approved {pid}. {title}. Ready for authorized browser submission (or manual handoff).",
        }

    def submit_authorized_step(
        self,
        attempt_id: int,
        *,
        authorization_confirmed: bool = False,
        expected_account_id: int | None = None,
        confirmation_nonce: str | None = None,
    ) -> dict[str, Any]:
        """Step 7-9: Submit through official LeetCode browser UI ONLY after fresh explicit approval."""
        attempt = self.db.get_attempt(attempt_id)
        if not attempt:
            return {"status": "error", "message": f"Attempt #{attempt_id} not found."}

        aid, profile_dir, acct_name = resolve_account_context(self.db, int(attempt["account_id"]))
        pid = str(attempt.get("problem_id") or "")
        slug = str(attempt.get("title_slug") or "")
        title = str(attempt.get("title") or "")
        url = str(attempt.get("problem_url") or f"https://leetcode.com/problems/{slug}/")
        c_code = str(attempt.get("c_solution") or "")

        if expected_account_id is not None and int(expected_account_id) != aid:
            msg = (
                f"Account mismatch blocked: attempt #{attempt_id} belongs to account #{aid} ({acct_name}), "
                f"not active/selected account #{expected_account_id}."
            )
            self._record_audit(
                account_id=aid,
                attempt_id=attempt_id,
                problem_id=pid,
                title_slug=slug,
                problem_title=title,
                problem_url=url,
                status=SubmissionState.SUBMISSION_FAILED,
                validation_result="account_mismatch_blocked",
                submission_authorization="denied_account_mismatch",
                submission_result="not_submitted",
                error_details=msg,
            )
            return {"status": "error", "attempt_id": attempt_id, "message": msg}

        nonce_key = f"approval_nonce_{attempt_id}"
        stored_nonce = self.db.get_state(nonce_key, "")
        has_valid_nonce = bool(stored_nonce) and (
            confirmation_nonce is None or confirmation_nonce == stored_nonce
        )
        approved_by_status = self._is_attempt_approved(attempt_id) and (
            has_valid_nonce or authorization_confirmed
        )
        if self.config.require_explicit_approval and not (authorization_confirmed or approved_by_status):
            msg = "Fresh explicit user approval is required before submitting. Click 'Approve Submission' and confirm first."
            self._record_audit(
                account_id=aid,
                attempt_id=attempt_id,
                problem_id=pid,
                title_slug=slug,
                problem_title=title,
                problem_url=url,
                status=SubmissionState.AWAITING_APPROVAL,
                validation_result="blocked_unapproved",
                submission_authorization="denied_missing_approval",
                submission_result="not_submitted",
                error_details=msg,
            )
            return {"status": "error", "attempt_id": attempt_id, "message": msg}

        # Consume single-use confirmation nonce before proceeding
        self.db.delete_state(nonce_key)

        if "/contest/" in url.lower():
            msg = "Automated submissions during contests are not permitted. Open problem manually on LeetCode."
            self.db.update_attempt(
                attempt_id,
                submission_status=SubmissionState.MANUAL_SUBMISSION_REQUIRED.value,
                verdict=SubmissionState.MANUAL_SUBMISSION_REQUIRED.value,
                error_details=msg,
            )
            self._record_audit(
                account_id=aid,
                attempt_id=attempt_id,
                problem_id=pid,
                title_slug=slug,
                problem_title=title,
                problem_url=url,
                status=SubmissionState.MANUAL_SUBMISSION_REQUIRED,
                validation_result="contest_blocked",
                submission_authorization="denied_contest_url",
                submission_result="not_submitted",
                error_details=msg,
            )
            return {"status": SubmissionState.MANUAL_SUBMISSION_REQUIRED.value, "attempt_id": attempt_id, "handoff_url": url, "message": msg}

        val = validate_c_solution(c_code)
        if not val.valid:
            err = "; ".join(val.errors)
            self.db.update_attempt(
                attempt_id,
                submission_status=SubmissionState.COMPILATION_ERROR.value,
                verdict=SubmissionState.COMPILATION_ERROR.value,
                error_details=err,
            )
            return {"status": SubmissionState.COMPILATION_ERROR.value, "attempt_id": attempt_id, "message": err}

        is_dup, dup_reason = self.db.has_duplicate_or_existing_submission(
            account_id=aid,
            title_slug=slug,
            code_hash=str(attempt.get("code_hash") or compute_code_hash(c_code)),
            attempt_id=attempt_id,
        )
        if is_dup:
            return {"status": "error", "attempt_id": attempt_id, "message": dup_reason}

        existing_lock = read_lock_info()
        if existing_lock:
            return {
                "status": "already_running",
                "attempt_id": attempt_id,
                "message": f"Another task ({existing_lock.get('mode')}) is already running.",
            }

        with acquire_run_lock(mode="submission-submit"):
            clear_stop()
            clear_resume()
            try:
                with open_persistent_chrome(headless=False, profile_dir=profile_dir) as (_pw, _ctx, page):
                    sess = check_login_status(page, navigate_home=True)
                    record_session_status(self.db, sess, account_id=aid)
                    if sess.challenge_detected:
                        msg = (
                            f"[{acct_name}] Human verification / CAPTCHA detected ({sess.challenge_reason}). "
                            "Automated submission halted; complete verification or submit manually on LeetCode."
                        )
                        self.db.update_attempt(
                            attempt_id,
                            submission_status=SubmissionState.MANUAL_SUBMISSION_REQUIRED.value,
                            verdict=SubmissionState.MANUAL_SUBMISSION_REQUIRED.value,
                            error_details=msg,
                        )
                        self._record_audit(
                            account_id=aid,
                            attempt_id=attempt_id,
                            problem_id=pid,
                            title_slug=slug,
                            problem_title=title,
                            problem_url=url,
                            status=SubmissionState.MANUAL_SUBMISSION_REQUIRED,
                            validation_result="captcha_halted",
                            submission_authorization="manual_handoff",
                            submission_result="not_submitted",
                            error_details=msg,
                        )
                        return {
                            "status": SubmissionState.MANUAL_SUBMISSION_REQUIRED.value,
                            "attempt_id": attempt_id,
                            "handoff_url": url,
                            "message": msg,
                        }

                    if not sess.logged_in:
                        msg = f"[{acct_name}] Session expired. Sign in via Chrome and retry or submit manually."
                        self.db.update_attempt(
                            attempt_id,
                            submission_status=SubmissionState.MANUAL_SUBMISSION_REQUIRED.value,
                            verdict=SubmissionState.MANUAL_SUBMISSION_REQUIRED.value,
                            error_details=msg,
                        )
                        self._record_audit(
                            account_id=aid,
                            attempt_id=attempt_id,
                            problem_id=pid,
                            title_slug=slug,
                            problem_title=title,
                            problem_url=url,
                            status=SubmissionState.MANUAL_SUBMISSION_REQUIRED,
                            validation_result="session_expired",
                            submission_authorization="not_authenticated",
                            submission_result="not_submitted",
                            error_details=msg,
                        )
                        return {
                            "status": SubmissionState.MANUAL_SUBMISSION_REQUIRED.value,
                            "attempt_id": attempt_id,
                            "handoff_url": url,
                            "message": msg,
                        }

                    open_problem_page(page, url)
                    select_c_language(page)
                    verify_c_language_selected(page, context="submission_module_post_select")
                    inject_c_code_into_editor(page, c_code)
                    verify_c_language_selected(page, context="submission_module_before_submit")

                    def _on_submitted_id(sid: str) -> None:
                        sub_url = f"https://leetcode.com/submissions/detail/{sid}/" if sid else ""
                        self.db.update_attempt(
                            attempt_id,
                            submission_id=sid,
                            submission_url=sub_url,
                            submission_status=SubmissionState.SUBMITTED.value,
                            verdict="Submitted",
                        )
                        self._record_audit(
                            account_id=aid,
                            attempt_id=attempt_id,
                            problem_id=pid,
                            title_slug=slug,
                            problem_title=title,
                            problem_url=url,
                            status=SubmissionState.SUBMITTED,
                            validation_result="confirmed_submission_id",
                            submission_authorization="user_approved",
                            submission_result=f"submission_id={sid}",
                        )

                    res = submit_and_wait_verdict(page, slug, on_judging=_on_submitted_id)
                    if res.submission_id and res.verdict == "Unverified (Timeout)":
                        # Timeout recovery: check detail page once instead of blindly failing/retrying
                        try:
                            recovered_res = check_existing_submission_verdict(page, res.submission_id)
                            if recovered_res.verdict and recovered_res.verdict != "Unverified (Timeout)":
                                res = recovered_res
                        except ChallengeBlockedError:
                            raise
                        except Exception as exc:
                            self.logger.warning("Post-timeout detail check failed for id=%s: %s", res.submission_id, exc)

                    if res.submission_id and res.verdict == "Unverified (Timeout)":
                        msg = (
                            f"LeetCode confirmed submission ID {res.submission_id}, but verdict polling timed out. "
                            "Use 'Recover / Check Result' later without re-submitting."
                        )
                        self.db.update_attempt(
                            attempt_id,
                            submission_id=res.submission_id,
                            submission_url=res.submission_url,
                            submission_status=SubmissionState.SUBMITTED.value,
                            verdict="Unverified (Timeout)",
                            error_details=msg,
                        )
                        self._record_audit(
                            account_id=aid,
                            attempt_id=attempt_id,
                            problem_id=pid,
                            title_slug=slug,
                            problem_title=title,
                            problem_url=url,
                            status=SubmissionState.SUBMITTED,
                            validation_result="timeout_awaiting_recovery",
                            submission_authorization="user_approved",
                            submission_result=f"submission_id={res.submission_id} (Unverified Timeout)",
                            error_details=msg,
                        )
                        return {
                            "status": SubmissionState.SUBMITTED.value,
                            "attempt_id": attempt_id,
                            "submission_id": res.submission_id,
                            "submission_url": res.submission_url,
                            "handoff_url": res.submission_url or url,
                            "attempt": self.db.get_attempt(attempt_id),
                            "message": msg,
                        }

                    if not res.submission_id:
                        msg = res.error_details or "LeetCode did not confirm a submission ID."
                        next_state = SubmissionState.MANUAL_SUBMISSION_REQUIRED if res.verdict == "Not Submitted" else SubmissionState.SUBMISSION_FAILED
                        self.db.update_attempt(
                            attempt_id,
                            submission_status=next_state.value,
                            verdict=next_state.value,
                            error_details=msg,
                        )
                        self._record_audit(
                            account_id=aid,
                            attempt_id=attempt_id,
                            problem_id=pid,
                            title_slug=slug,
                            problem_title=title,
                            problem_url=url,
                            status=next_state,
                            validation_result="no_submission_id_confirmed",
                            submission_authorization="user_approved",
                            submission_result="not_submitted",
                            error_details=msg,
                        )
                        return {
                            "status": next_state.value,
                            "attempt_id": attempt_id,
                            "handoff_url": url,
                            "message": msg,
                        }

                    final_state = map_verdict_to_state(res.verdict)
                    self.db.update_attempt(
                        attempt_id,
                        submission_id=res.submission_id,
                        submission_url=res.submission_url,
                        verdict=res.verdict,
                        submission_status=final_state.value,
                        runtime_ms=res.runtime_ms,
                        memory_mb=res.memory_mb,
                        error_details=res.error_details,
                    )
                    run_date = str(attempt.get("date_selected") or self._today())
                    is_default = bool((self.db.get_account(aid) or {}).get("is_default", False))
                    generate_daily_report(
                        run_date=run_date,
                        attempts=self.db.get_today_latest_per_problem(run_date, account_id=aid),
                        run_status="completed",
                        account_id=aid,
                        account_name=acct_name,
                        is_default_account=is_default,
                    )
                    self.db.sync_daily_execution_counts(
                        aid,
                        run_date,
                        last_problem_id=str(pid or ""),
                        tz_name=(self.config.app_settings.app_timezone if self.config.app_settings else "Asia/Kolkata"),
                    )
                    self.db.update_account(
                        aid,
                        last_run_at=self._now_iso(),
                        last_run_status="completed" if res.passed else "failed",
                        last_error=res.error_details,
                    )
                    self._record_audit(
                        account_id=aid,
                        attempt_id=attempt_id,
                        problem_id=pid,
                        title_slug=slug,
                        problem_title=title,
                        problem_url=url,
                        status=final_state,
                        validation_result="completed",
                        submission_authorization="user_approved",
                        submission_result=f"{res.verdict} (id={res.submission_id}, {res.runtime_ms or '-'}, {res.memory_mb or '-'})",
                        error_details=res.error_details,
                    )
                    send_windows_notification(
                        f"LeetCode Autopilot: {res.verdict} ({acct_name})",
                        f"{pid}. {title}",
                        level="info" if res.passed else "warning",
                    )
                    return {
                        "status": final_state.value,
                        "attempt_id": attempt_id,
                        "submission_id": res.submission_id,
                        "submission_url": res.submission_url,
                        "verdict": res.verdict,
                        "runtime_ms": res.runtime_ms,
                        "memory_mb": res.memory_mb,
                        "attempt": self.db.get_attempt(attempt_id),
                        "message": f"[{acct_name}] {pid}. {title}: {res.verdict} ({final_state.value})",
                    }
            except ChallengeBlockedError as exc:
                msg = f"CAPTCHA / verification challenge triggered: {exc}. Complete manually on LeetCode."
                self.db.update_attempt(
                    attempt_id,
                    submission_id=exc.submission_id or str(attempt.get("submission_id") or ""),
                    submission_status=SubmissionState.MANUAL_SUBMISSION_REQUIRED.value,
                    verdict=SubmissionState.MANUAL_SUBMISSION_REQUIRED.value,
                    error_details=msg,
                )
                self._record_audit(
                    account_id=aid,
                    attempt_id=attempt_id,
                    problem_id=pid,
                    title_slug=slug,
                    problem_title=title,
                    problem_url=url,
                    status=SubmissionState.MANUAL_SUBMISSION_REQUIRED,
                    validation_result="captcha_interrupted",
                    submission_authorization="manual_handoff",
                    submission_result=f"submission_id={exc.submission_id}" if exc.submission_id else "not_confirmed",
                    error_details=msg,
                )
                return {
                    "status": SubmissionState.MANUAL_SUBMISSION_REQUIRED.value,
                    "attempt_id": attempt_id,
                    "handoff_url": url,
                    "message": msg,
                }
            except (ContestRestrictedError, LanguageSelectionError, VerificationUnresolvedError, RunCancelledError, BrowserConflictError, Exception) as exc:
                self.logger.exception("Submission step error for attempt #%s: %s", attempt_id, exc)
                next_state = (
                    SubmissionState.MANUAL_SUBMISSION_REQUIRED
                    if isinstance(exc, ContestRestrictedError)
                    else SubmissionState.SUBMISSION_FAILED
                )
                self.db.update_attempt(
                    attempt_id,
                    submission_status=next_state.value,
                    verdict=next_state.value,
                    error_details=str(exc),
                )
                self._record_audit(
                    account_id=aid,
                    attempt_id=attempt_id,
                    problem_id=pid,
                    title_slug=slug,
                    problem_title=title,
                    problem_url=url,
                    status=next_state,
                    validation_result="failed",
                    submission_authorization="user_approved",
                    submission_result="failed",
                    error_details=str(exc),
                )
                return {
                    "status": next_state.value,
                    "attempt_id": attempt_id,
                    "handoff_url": url,
                    "message": str(exc),
                }

    def recover_submission_step(
        self,
        attempt_id: int,
        *,
        expected_account_id: int | None = None,
    ) -> dict[str, Any]:
        """Recover a timed-out or interrupted submission WITHOUT blindly repeating Submit."""
        attempt = self.db.get_attempt(attempt_id)
        if not attempt:
            return {"status": "error", "message": f"Attempt #{attempt_id} not found."}

        aid, profile_dir, acct_name = resolve_account_context(self.db, int(attempt["account_id"]))
        if expected_account_id is not None and int(expected_account_id) != aid:
            return {
                "status": "error",
                "attempt_id": attempt_id,
                "message": f"Account mismatch blocked during recovery: belongs to account #{aid}, not #{expected_account_id}.",
            }

        pid = str(attempt.get("problem_id") or "")
        slug = str(attempt.get("title_slug") or "")
        title = str(attempt.get("title") or "")
        url = str(attempt.get("problem_url") or f"https://leetcode.com/problems/{slug}/")
        sub_id = str(attempt.get("submission_id") or "").strip()

        if not sub_id:
            msg = (
                "No confirmed LeetCode submission ID exists for this interrupted attempt. "
                "Cannot recover automatically without risking duplicates; verify on LeetCode or re-approve manually."
            )
            self.db.update_attempt(
                attempt_id,
                submission_status=SubmissionState.MANUAL_SUBMISSION_REQUIRED.value,
                verdict=SubmissionState.MANUAL_SUBMISSION_REQUIRED.value,
                error_details=msg,
            )
            self._record_audit(
                account_id=aid,
                attempt_id=attempt_id,
                problem_id=pid,
                title_slug=slug,
                problem_title=title,
                problem_url=url,
                status=SubmissionState.MANUAL_SUBMISSION_REQUIRED,
                validation_result="interrupted_no_id_manual_handoff",
                submission_authorization="manual_handoff",
                submission_result="not_submitted",
                error_details=msg,
            )
            return {
                "status": SubmissionState.MANUAL_SUBMISSION_REQUIRED.value,
                "attempt_id": attempt_id,
                "handoff_url": url,
                "attempt": self.db.get_attempt(attempt_id),
                "message": msg,
            }

        existing_lock = read_lock_info()
        if existing_lock:
            return {
                "status": "already_running",
                "attempt_id": attempt_id,
                "message": f"Another task ({existing_lock.get('mode')}) is already running.",
            }

        with acquire_run_lock(mode="submission-recover"):
            clear_stop()
            clear_resume()
            try:
                with open_persistent_chrome(headless=False, profile_dir=profile_dir) as (_pw, _ctx, page):
                    sess = check_login_status(page, navigate_home=True)
                    record_session_status(self.db, sess, account_id=aid)
                    if sess.challenge_detected:
                        msg = f"CAPTCHA detected during recovery ({sess.challenge_reason}). Complete manually on LeetCode."
                        self._record_audit(
                            account_id=aid,
                            attempt_id=attempt_id,
                            problem_id=pid,
                            title_slug=slug,
                            problem_title=title,
                            problem_url=url,
                            status=SubmissionState.MANUAL_SUBMISSION_REQUIRED,
                            validation_result="recovery_captcha_blocked",
                            submission_authorization="manual_handoff",
                            submission_result=f"submission_id={sub_id}",
                            error_details=msg,
                        )
                        return {
                            "status": SubmissionState.MANUAL_SUBMISSION_REQUIRED.value,
                            "attempt_id": attempt_id,
                            "handoff_url": f"https://leetcode.com/submissions/detail/{sub_id}/",
                            "message": msg,
                        }
                    if not sess.logged_in:
                        msg = f"[{acct_name}] Session expired during recovery. Re-login in Chrome and retry."
                        return {
                            "status": SubmissionState.MANUAL_SUBMISSION_REQUIRED.value,
                            "attempt_id": attempt_id,
                            "handoff_url": f"https://leetcode.com/submissions/detail/{sub_id}/",
                            "message": msg,
                        }

                    res = check_existing_submission_verdict(page, sub_id)
                    if res.verdict == "Unverified (Timeout)":
                        msg = f"Submission #{sub_id} is still unverified/judging on LeetCode."
                        self.db.update_attempt(
                            attempt_id,
                            submission_status=SubmissionState.SUBMITTED.value,
                            verdict="Unverified (Timeout)",
                            error_details=msg,
                        )
                        return {
                            "status": SubmissionState.SUBMITTED.value,
                            "attempt_id": attempt_id,
                            "submission_id": sub_id,
                            "handoff_url": res.submission_url,
                            "message": msg,
                        }

                    final_state = map_verdict_to_state(res.verdict)
                    self.db.update_attempt(
                        attempt_id,
                        submission_id=sub_id,
                        submission_url=res.submission_url,
                        verdict=res.verdict,
                        submission_status=final_state.value,
                        runtime_ms=res.runtime_ms,
                        memory_mb=res.memory_mb,
                        error_details=res.error_details,
                    )
                    run_date = str(attempt.get("date_selected") or self._today())
                    is_default = bool((self.db.get_account(aid) or {}).get("is_default", False))
                    generate_daily_report(
                        run_date=run_date,
                        attempts=self.db.get_today_latest_per_problem(run_date, account_id=aid),
                        run_status="completed",
                        account_id=aid,
                        account_name=acct_name,
                        is_default_account=is_default,
                    )
                    self.db.sync_daily_execution_counts(
                        aid,
                        run_date,
                        last_problem_id=str(pid or ""),
                        tz_name=(self.config.app_settings.app_timezone if self.config.app_settings else "Asia/Kolkata"),
                    )
                    self._record_audit(
                        account_id=aid,
                        attempt_id=attempt_id,
                        problem_id=pid,
                        title_slug=slug,
                        problem_title=title,
                        problem_url=url,
                        status=final_state,
                        validation_result="recovery_checked_existing_id",
                        submission_authorization="user_approved",
                        submission_result=f"{res.verdict} (id={sub_id}, {res.runtime_ms or '-'}, {res.memory_mb or '-'})",
                        error_details=res.error_details,
                    )
                    return {
                        "status": final_state.value,
                        "attempt_id": attempt_id,
                        "submission_id": sub_id,
                        "submission_url": res.submission_url,
                        "verdict": res.verdict,
                        "runtime_ms": res.runtime_ms,
                        "memory_mb": res.memory_mb,
                        "attempt": self.db.get_attempt(attempt_id),
                        "message": f"[{acct_name}] Recovered verdict for #{sub_id}: {res.verdict} ({final_state.value})",
                    }
            except ChallengeBlockedError as exc:
                msg = f"CAPTCHA encountered during recovery: {exc}"
                return {
                    "status": SubmissionState.MANUAL_SUBMISSION_REQUIRED.value,
                    "attempt_id": attempt_id,
                    "handoff_url": f"https://leetcode.com/submissions/detail/{sub_id}/",
                    "message": msg,
                }
            except Exception as exc:
                return {
                    "status": SubmissionState.SUBMISSION_FAILED.value,
                    "attempt_id": attempt_id,
                    "message": f"Recovery check failed: {exc}",
                }

    def list_submission_history(
        self,
        *,
        account_id: int | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Return persistent submission audit records."""
        return self.db.get_submission_audit_logs(account_id=account_id, limit=limit)
