"""Unit and integration tests for the educational submission/ module."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from src.browser import ChallengeBlockedError, SessionStatus
from src.config import Settings
from src.dashboard import app
from src.db import Database
from src.leetcode_client import ExecutionResult, ProblemCandidate, ProblemDetails
from submission.submission_config import SubmissionConfig
from submission.submission_manager import SubmissionManager
from submission.submission_status import (
    SUBMISSION_STATUSES,
    SubmissionState,
    map_verdict_to_state,
)
from submission.submission_validator import get_compiler_info, validate_and_test_locally


class TestSubmissionModule(unittest.TestCase):
    def test_all_eleven_statuses_and_verdict_mapping(self) -> None:
        expected = {
            "GENERATED",
            "LOCALLY_VALIDATED",
            "AWAITING_APPROVAL",
            "SUBMITTED",
            "ACCEPTED",
            "WRONG_ANSWER",
            "COMPILATION_ERROR",
            "TIME_LIMIT_EXCEEDED",
            "RUNTIME_ERROR",
            "SUBMISSION_FAILED",
            "MANUAL_SUBMISSION_REQUIRED",
        }
        self.assertEqual(set(SUBMISSION_STATUSES), expected)
        self.assertEqual(map_verdict_to_state("Accepted"), SubmissionState.ACCEPTED)
        self.assertEqual(map_verdict_to_state("Wrong Answer"), SubmissionState.WRONG_ANSWER)
        self.assertEqual(map_verdict_to_state("Compile Error"), SubmissionState.COMPILATION_ERROR)
        self.assertEqual(map_verdict_to_state("Time Limit Exceeded"), SubmissionState.TIME_LIMIT_EXCEEDED)
        self.assertEqual(map_verdict_to_state("Runtime Error"), SubmissionState.RUNTIME_ERROR)
        self.assertEqual(map_verdict_to_state("Not Submitted"), SubmissionState.SUBMISSION_FAILED)

    def test_validator_compile_and_execute_local_tests_and_failures(self) -> None:
        starter = "int add(int a, int b) {\n}"
        good_c = "int add(int a, int b) { return a + b; }"
        driver = "int main(void) { printf(\"%d\\n\", add(2, 3)); return 0; }"

        # Static invalid C -> COMPILATION_ERROR
        bad_report = validate_and_test_locally("std::vector<int> v;", starter_code=starter, compiler_override=("", ""))
        self.assertFalse(bad_report.valid)
        self.assertEqual(bad_report.state, SubmissionState.COMPILATION_ERROR)

        # No compiler available -> honest static-only outcome (state GENERATED, compiler_available=False)
        no_comp_report = validate_and_test_locally(good_c, starter_code=starter, compiler_override=("", ""))
        self.assertTrue(no_comp_report.valid)
        self.assertTrue(no_comp_report.static_passed)
        self.assertFalse(no_comp_report.compiler_available)
        self.assertFalse(no_comp_report.compiled)

        # Simulated gcc compile + binary run pass -> LOCALLY_VALIDATED
        fake_sub_ok = [
            SimpleNamespace(returncode=0, stdout="", stderr=""),  # compile
            SimpleNamespace(returncode=0, stdout="5\n", stderr=""),  # run test case
        ]
        with patch("submission.submission_validator.subprocess.run", side_effect=fake_sub_ok):
            ok_rep = validate_and_test_locally(
                good_c,
                starter_code=starter,
                driver_c_code=driver,
                test_cases=[{"stdin": "", "expected": "5"}],
                compiler_override=("gcc", "C:\\msys64\\mingw64\\bin\\gcc.exe"),
            )
        self.assertTrue(ok_rep.valid)
        self.assertEqual(ok_rep.state, SubmissionState.LOCALLY_VALIDATED)
        self.assertTrue(ok_rep.compiled)
        self.assertTrue(ok_rep.local_tests_executed)
        self.assertTrue(ok_rep.local_tests_passed)

        # Wrong Answer from compiled binary -> WRONG_ANSWER
        fake_wa = [
            SimpleNamespace(returncode=0, stdout="", stderr=""),
            SimpleNamespace(returncode=0, stdout="99\n", stderr=""),
        ]
        with patch("submission.submission_validator.subprocess.run", side_effect=fake_wa):
            wa_rep = validate_and_test_locally(
                good_c,
                starter_code=starter,
                driver_c_code=driver,
                test_cases=[{"stdin": "", "expected": "5"}],
                compiler_override=("gcc", "gcc"),
            )
        self.assertFalse(wa_rep.valid)
        self.assertEqual(wa_rep.state, SubmissionState.WRONG_ANSWER)

        # Runtime Timeout -> TIME_LIMIT_EXCEEDED
        with patch(
            "submission.submission_validator.subprocess.run",
            side_effect=[SimpleNamespace(returncode=0, stdout="", stderr=""), subprocess.TimeoutExpired(cmd="a.exe", timeout=5)],
        ):
            tle_rep = validate_and_test_locally(
                good_c,
                starter_code=starter,
                driver_c_code=driver,
                test_cases=[{"stdin": "", "expected": "5"}],
                compiler_override=("gcc", "gcc"),
            )
        self.assertFalse(tle_rep.valid)
        self.assertEqual(tle_rep.state, SubmissionState.TIME_LIMIT_EXCEEDED)

    def test_end_to_end_easy_problem_workflow_requires_approval_and_logs_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_db = Database(db_path=tmp_path / "sub_mod.db", accounts_dir=tmp_path / "accounts")
            fake_settings = Settings(ai_provider="gemini", ai_model="gemini-3.5-flash-lite", gemini_api_key="dummy-key")
            cfg = SubmissionConfig(audit_log_path=tmp_path / "submission_audit.jsonl", app_settings=fake_settings)
            mgr = SubmissionManager(db=test_db, config=cfg)

            cand = ProblemCandidate(
                problem_id="2235",
                title_slug="add-two-integers",
                title="Add Two Integers",
                difficulty="Easy",
                ac_rate=88.0,
                problem_url="https://leetcode.com/problems/add-two-integers/description/",
            )
            details = ProblemDetails(
                problem_id="2235",
                title_slug="add-two-integers",
                title="Add Two Integers",
                difficulty="Easy",
                problem_url="https://leetcode.com/problems/add-two-integers/description/",
                statement_text="Return num1 + num2.",
                c_starter_code="int sum(int num1, int num2) {\n}",
                sample_tests="12\n5",
            )
            ai_json = '{"approach":"Add two ints","time_complexity":"O(1)","space_complexity":"O(1)","edge_cases":["negative ints"],"c_code":"int sum(int num1, int num2) { return num1 + num2; }"}'

            @contextmanager
            def fake_chrome(headless: bool = False, profile_dir: Path | None = None):
                yield (MagicMock(), MagicMock(), MagicMock(url=details.problem_url))

            def fake_submit(page, title_slug, timeout_seconds=75, on_judging=None):
                if callable(on_judging):
                    on_judging("88776655")
                return ExecutionResult(
                    verdict="Accepted",
                    passed=True,
                    submission_id="88776655",
                    submission_url="https://leetcode.com/submissions/detail/88776655/",
                    runtime_ms="0 ms",
                    memory_mb="5.4 MB",
                )

            with (
                patch("src.lock.LOCK_FILE", tmp_path / "autopilot.lock"),
                patch("src.lock.STOP_FLAG_FILE", tmp_path / "stop.flag"),
                patch("src.lock.RESUME_FLAG_FILE", tmp_path / "resume.flag"),
                patch("submission.submission_manager.open_persistent_chrome", side_effect=fake_chrome),
                patch("submission.submission_manager.check_login_status", return_value=SessionStatus(logged_in=True, username="alice")),
                patch("submission.submission_manager.fetch_unsolved_candidates", return_value=[cand]),
                patch("submission.submission_manager.open_and_read_problem", return_value=details),
                patch("src.ai_engine.invoke_ai_text", return_value=ai_json),
                patch("submission.submission_manager.open_problem_page"),
                patch("submission.submission_manager.select_c_language", return_value=True),
                patch("submission.submission_manager.verify_c_language_selected"),
                patch("submission.submission_manager.inject_c_code_into_editor"),
                patch("submission.submission_manager.submit_and_wait_verdict", side_effect=fake_submit),
                patch("submission.submission_manager.send_windows_notification"),
                patch("src.reporter.REPORTS_DIR", tmp_path),
            ):
                # 1. Generate
                gen = mgr.generate_solution_step(account_id=1)
                self.assertEqual(gen["status"], SubmissionState.GENERATED.value)
                att_id = gen["attempt_id"]

                # 2. Submitting without approval MUST fail before opening browser
                unapproved = mgr.submit_authorized_step(att_id)
                self.assertEqual(unapproved["status"], "error")
                self.assertIn("explicit user approval is required", unapproved["message"].lower())

                # 3. Local compile + test execution (simulated gcc)
                with patch(
                    "submission.submission_validator.subprocess.run",
                    side_effect=[
                        SimpleNamespace(returncode=0, stdout="", stderr=""),
                        SimpleNamespace(returncode=0, stdout="17\n", stderr=""),
                    ],
                ):
                    loc = mgr.run_local_tests_step(
                        att_id,
                        starter_code=details.c_starter_code,
                        driver_c_code='int main(void){ printf("%d\\n", sum(12, 5)); return 0; }',
                        test_cases=[{"stdin": "", "expected": "17"}],
                        compiler_override=("gcc", "gcc"),
                    )
                self.assertEqual(loc["status"], SubmissionState.LOCALLY_VALIDATED.value)
                self.assertTrue(loc["compiled"])

                # 4. Approve submission -> AWAITING_APPROVAL
                app_res = mgr.approve_submission_step(att_id)
                self.assertEqual(app_res["status"], SubmissionState.AWAITING_APPROVAL.value)

                # 5. User-authorized submit -> SUBMITTED -> ACCEPTED
                sub_res = mgr.submit_authorized_step(att_id)
                self.assertEqual(sub_res["status"], SubmissionState.ACCEPTED.value)
                self.assertEqual(sub_res["submission_id"], "88776655")

                # Verify audit trail in SQLite and JSONL
                logs = mgr.list_submission_history(account_id=1)
                logged_statuses = [r["status"] for r in logs]
                self.assertIn("GENERATED", logged_statuses)
                self.assertIn("LOCALLY_VALIDATED", logged_statuses)
                self.assertIn("AWAITING_APPROVAL", logged_statuses)
                self.assertIn("SUBMITTED", logged_statuses)
                self.assertIn("ACCEPTED", logged_statuses)
                for row in logs:
                    self.assertTrue(row["submission_timestamp"])
                    self.assertEqual(row["programming_language"], "C (GNU C11)")
                    self.assertTrue(row["submission_authorization"])

                jsonl_lines = (tmp_path / "submission_audit.jsonl").read_text(encoding="utf-8").splitlines()
                self.assertGreaterEqual(len(jsonl_lines), 5)
                parsed = json.loads(jsonl_lines[-1])
                self.assertEqual(parsed["status"], "ACCEPTED")

    def test_graceful_handling_of_captcha_expired_session_and_browser_disconnect(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_db = Database(db_path=tmp_path / "err_mod.db", accounts_dir=tmp_path / "accounts")
            fake_settings = Settings(ai_provider="gemini", ai_model="gemini-3.5-flash-lite", gemini_api_key="dummy-key")
            cfg = SubmissionConfig(audit_log_path=tmp_path / "err_audit.jsonl", app_settings=fake_settings)
            mgr = SubmissionManager(db=test_db, config=cfg)

            run_id = test_db.create_run("2099-06-01", account_id=1)
            att_id = test_db.create_attempt(
                run_id=run_id,
                problem_id="1",
                title_slug="two-sum",
                title="Two Sum",
                difficulty="Easy",
                problem_url="https://leetcode.com/problems/two-sum/",
                date_selected="2099-06-01",
                c_solution="int* twoSum(int* nums, int numsSize, int target, int* returnSize){ *returnSize=0; return NULL; }",
                verdict="Awaiting Submission Approval",
                submission_status=SubmissionState.AWAITING_APPROVAL.value,
                account_id=1,
            )

            @contextmanager
            def fake_chrome(headless: bool = False, profile_dir: Path | None = None):
                yield (MagicMock(), MagicMock(), MagicMock(url="https://leetcode.com/problems/two-sum/"))

            with (
                patch("src.lock.LOCK_FILE", tmp_path / "autopilot.lock"),
                patch("src.lock.STOP_FLAG_FILE", tmp_path / "stop.flag"),
                patch("src.lock.RESUME_FLAG_FILE", tmp_path / "resume.flag"),
                patch("submission.submission_manager.open_persistent_chrome", side_effect=fake_chrome),
                patch(
                    "submission.submission_manager.check_login_status",
                    return_value=SessionStatus(logged_in=False, challenge_detected=True, challenge_reason="Turnstile CAPTCHA"),
                ),
            ):
                res = mgr.submit_authorized_step(att_id, authorization_confirmed=True)
            self.assertEqual(res["status"], SubmissionState.MANUAL_SUBMISSION_REQUIRED.value)
            self.assertIn("two-sum", res.get("handoff_url", ""))
            att_after = test_db.get_attempt(att_id)
            assert att_after is not None
            self.assertEqual(att_after["submission_id"], "")
            self.assertNotEqual(att_after["submission_status"], SubmissionState.SUBMITTED.value)

    def test_dashboard_ui_submission_module_endpoints_and_buttons(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_db = Database(db_path=tmp_path / "dash_sub.db", accounts_dir=tmp_path / "accounts")
            run_id = test_db.create_run("2099-06-02", account_id=1)
            att_id = test_db.create_attempt(
                run_id=run_id,
                problem_id="2235",
                title_slug="add-two-integers",
                title="Add Two Integers",
                difficulty="Easy",
                problem_url="https://leetcode.com/problems/add-two-integers/",
                date_selected="2099-06-02",
                c_solution="int sum(int num1, int num2) { return num1 + num2; }",
                verdict="GENERATED",
                submission_status=SubmissionState.GENERATED.value,
                account_id=1,
            )

            fake_cfg = SubmissionConfig(audit_log_path=tmp_path / "dash_audit.jsonl")
            with (
                patch("src.dashboard.Database", return_value=test_db),
                patch("src.lock.LOCK_FILE", tmp_path / "autopilot.lock"),
                patch("src.lock.STOP_FLAG_FILE", tmp_path / "stop.flag"),
                patch("src.dashboard._spawn_cli_action") as mock_spawn,
                patch("submission.submission_manager.load_submission_config", return_value=fake_cfg),
            ):
                client = TestClient(app)
                html = client.get("/").text
                for btn_label in (
                    "Generate Solution",
                    "Run Local Tests",
                    "Review Solution",
                    "Approve Submission",
                    "Open Problem on LeetCode",
                    "View Submission History",
                ):
                    self.assertIn(btn_label, html)
                for st in SUBMISSION_STATUSES:
                    self.assertIn(st, html)

                # Local tests endpoint validates code without submitting
                lt_resp = client.post(f"/api/submission/{att_id}/local-tests")
                self.assertEqual(lt_resp.status_code, 200)

                # Submit without approval -> blocked 400
                blk = client.post(f"/api/submission/{att_id}/submit")
                self.assertEqual(blk.status_code, 400)

                # Approve -> AWAITING_APPROVAL
                app_resp = client.post(f"/api/submission/{att_id}/approve")
                self.assertEqual(app_resp.status_code, 200)
                self.assertEqual(app_resp.json()["status"], SubmissionState.AWAITING_APPROVAL.value)

                # Submit after approval -> starts authorized submit CLI action
                sub_resp = client.post(f"/api/submission/{att_id}/submit")
                self.assertEqual(sub_resp.status_code, 200)
                mock_spawn.assert_called_once_with(["submission-submit", "--attempt-id", str(att_id)])

                # History endpoint returns persistent audit entries
                hist_resp = client.get("/api/submission/history").json()
                self.assertGreaterEqual(len(hist_resp["audit_logs"]), 2)

    def test_audit_redacts_secrets_and_blocks_failed_or_duplicate_approvals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_db = Database(db_path=tmp_path / "sec.db", accounts_dir=tmp_path / "accounts")
            fake_settings = Settings(ai_provider="gemini", gemini_api_key="AIzaSuperSecretDummyKey1234567890")
            cfg = SubmissionConfig(audit_log_path=tmp_path / "sec_audit.jsonl", app_settings=fake_settings)
            mgr = SubmissionManager(db=test_db, config=cfg)

            run_id = test_db.create_run("2099-07-01", account_id=1)
            failed_id = test_db.create_attempt(
                run_id=run_id,
                problem_id="1",
                title_slug="two-sum",
                title="Two Sum",
                difficulty="Easy",
                problem_url="https://leetcode.com/problems/two-sum/",
                date_selected="2099-07-01",
                c_solution="int* twoSum(int* nums, int numsSize, int target, int* returnSize){ *returnSize=0; return NULL; }",
                verdict="WRONG_ANSWER",
                submission_status="WRONG_ANSWER",
                account_id=1,
            )
            test_db.update_attempt(failed_id, sample_test_status="failed")

            # Failed solution MUST NOT be approvable
            rej = mgr.approve_submission_step(failed_id)
            self.assertEqual(rej["status"], "error")
            self.assertIn("Cannot approve failed solution", rej["message"])

            # Secrets / cookies passed in error_details must be redacted in SQLite and JSONL
            mgr._record_audit(
                account_id=1,
                attempt_id=failed_id,
                problem_id="1",
                title_slug="two-sum",
                problem_title="Two Sum",
                problem_url="https://leetcode.com/problems/two-sum/",
                status=SubmissionState.SUBMISSION_FAILED,
                validation_result="err",
                submission_authorization="not_authorized",
                submission_result="not_submitted",
                error_details="Key AIzaSuperSecretDummyKey1234567890 failed with LEETCODE_SESSION=abc123tokenxyz",
            )
            row = mgr.list_submission_history(account_id=1)[0]
            self.assertNotIn("AIzaSuperSecretDummyKey1234567890", row["error_details"])
            self.assertNotIn("abc123tokenxyz", row["error_details"])
            self.assertIn("***REDACTED***", row["error_details"])
            jsonl_txt = (tmp_path / "sec_audit.jsonl").read_text(encoding="utf-8")
            self.assertNotIn("AIzaSuperSecretDummyKey1234567890", jsonl_txt)
            self.assertNotIn("abc123tokenxyz", jsonl_txt)

    def test_hardening_compiler_warning_and_validation_mode_distinction(self) -> None:
        with patch("submission.submission_validator.find_c_compiler", return_value=("", "")):
            info_none = get_compiler_info()
            self.assertFalse(info_none["available"])
            self.assertIn("No local GCC or Clang", info_none["warning"])

        with (
            patch("submission.submission_validator.find_c_compiler", return_value=("gcc", "C:\\msys64\\ucrt64\\bin\\gcc.exe")),
            patch("submission.submission_validator.subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="gcc (Rev3, Built by MSYS2) 14.2.0\n", stderr="")),
        ):
            info_gcc = get_compiler_info()
            self.assertTrue(info_gcc["available"])
            self.assertEqual(info_gcc["name"], "gcc")
            self.assertIn("14.2.0", info_gcc["version"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_db = Database(db_path=tmp_path / "modes.db", accounts_dir=tmp_path / "accounts")
            cfg = SubmissionConfig(audit_log_path=tmp_path / "modes_audit.jsonl")
            mgr = SubmissionManager(db=test_db, config=cfg)
            run_id = test_db.create_run("2099-08-01", account_id=1)
            att_id = test_db.create_attempt(
                run_id=run_id,
                problem_id="2235",
                title_slug="add-two-integers",
                title="Add Two Integers",
                difficulty="Easy",
                problem_url="https://leetcode.com/problems/add-two-integers/",
                date_selected="2099-08-01",
                c_solution="int sum(int num1, int num2) { return num1 + num2; }",
                verdict="GENERATED",
                submission_status="GENERATED",
                account_id=1,
            )

            # 1) Static only (no compiler)
            res_static = mgr.run_local_tests_step(att_id, compiler_override=("", ""))
            self.assertEqual(res_static["validation_mode"], "static_validation")
            self.assertFalse(res_static["compiled"])
            self.assertIn("[STATIC VALIDATION ONLY]", res_static["attempt"]["sample_test_output"])

            # 2) Native compiled test (simulated gcc)
            with patch(
                "submission.submission_validator.subprocess.run",
                side_effect=[
                    SimpleNamespace(returncode=0, stdout="", stderr=""),
                    SimpleNamespace(returncode=0, stdout="17\n", stderr=""),
                ],
            ):
                res_native = mgr.run_local_tests_step(
                    att_id,
                    driver_c_code='int main(void){ printf("%d\\n", sum(12, 5)); return 0; }',
                    test_cases=[{"stdin": "", "expected": "17"}],
                    compiler_override=("gcc", "gcc"),
                )
            self.assertEqual(res_native["validation_mode"], "native_compiled_test")
            self.assertTrue(res_native["compiled"])
            self.assertIn("[NATIVE COMPILED TEST]", res_native["attempt"]["sample_test_output"])

            # Dashboard exposes compiler warning banner when no compiler is found
            with (
                patch("src.dashboard.Database", return_value=test_db),
                patch("src.lock.LOCK_FILE", tmp_path / "autopilot.lock"),
                patch("src.lock.STOP_FLAG_FILE", tmp_path / "stop.flag"),
                patch("submission.submission_validator.find_c_compiler", return_value=("", "")),
            ):
                client = TestClient(app)
                html = client.get("/").text
                self.assertIn("submit-confirm-modal", html)
                self.assertIn("compiler-warning-banner", html)
                state = client.get("/api/state").json()
                self.assertFalse(state["submission_env"]["compiler_available"])
                self.assertIn("No local GCC or Clang", state["submission_env"]["compiler_warning"])

    def test_hardening_fresh_confirmation_and_account_mismatch_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_db = Database(db_path=tmp_path / "acct_guard.db", accounts_dir=tmp_path / "accounts")
            acct2 = test_db.create_account("Second Account", daily_target_count=2)
            cfg = SubmissionConfig(audit_log_path=tmp_path / "guard_audit.jsonl")
            mgr = SubmissionManager(db=test_db, config=cfg)

            run_id = test_db.create_run("2099-08-02", account_id=acct2["id"])
            att_id = test_db.create_attempt(
                run_id=run_id,
                problem_id="1",
                title_slug="two-sum",
                title="Two Sum",
                difficulty="Easy",
                problem_url="https://leetcode.com/problems/two-sum/",
                date_selected="2099-08-02",
                c_solution="int* twoSum(int* nums, int numsSize, int target, int* returnSize){ *returnSize=0; return NULL; }",
                verdict="LOCALLY_VALIDATED",
                submission_status="LOCALLY_VALIDATED",
                account_id=acct2["id"],
            )
            test_db.update_attempt(att_id, sample_test_status="passed")

            app_res = mgr.approve_submission_step(att_id)
            nonce = app_res.get("confirmation_nonce", "")
            self.assertTrue(bool(nonce))

            # Account switching mismatch MUST block submission without opening Chrome
            with patch("submission.submission_manager.open_persistent_chrome") as mock_chrome:
                mismatch = mgr.submit_authorized_step(
                    att_id,
                    authorization_confirmed=True,
                    expected_account_id=1,
                    confirmation_nonce=nonce,
                )
            mock_chrome.assert_not_called()
            self.assertEqual(mismatch["status"], "error")
            self.assertIn("Account mismatch blocked", mismatch["message"])

            # Dashboard endpoint blocks mismatch (409) & unconfirmed payload (400), accepts confirmed match (200)
            with (
                patch("src.dashboard.Database", return_value=test_db),
                patch("src.lock.LOCK_FILE", tmp_path / "autopilot.lock"),
                patch("src.lock.STOP_FLAG_FILE", tmp_path / "stop.flag"),
                patch("src.dashboard._spawn_cli_action") as mock_spawn,
            ):
                client = TestClient(app)
                r_bad_confirm = client.post(
                    f"/api/submission/{att_id}/submit",
                    json={"expected_account_id": acct2["id"], "confirmed": False},
                )
                self.assertEqual(r_bad_confirm.status_code, 400)

                r_mismatch = client.post(
                    f"/api/submission/{att_id}/submit",
                    json={"expected_account_id": 1, "confirmed": True, "confirmation_nonce": nonce},
                )
                self.assertEqual(r_mismatch.status_code, 409)

                r_ok = client.post(
                    f"/api/submission/{att_id}/submit",
                    json={"expected_account_id": acct2["id"], "confirmed": True, "confirmation_nonce": nonce},
                )
                self.assertEqual(r_ok.status_code, 200)
                mock_spawn.assert_called_once_with(
                    [
                        "submission-submit",
                        "--attempt-id",
                        str(att_id),
                        "--expected-account-id",
                        str(acct2["id"]),
                        "--confirmed",
                        "--nonce",
                        nonce,
                    ]
                )

    def test_hardening_timeout_recovery_and_restart_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_file = tmp_path / "persist.db"
            accounts_dir = tmp_path / "accounts"

            db1 = Database(db_path=db_file, accounts_dir=accounts_dir)
            cfg = SubmissionConfig(audit_log_path=tmp_path / "persist_audit.jsonl")
            mgr1 = SubmissionManager(db=db1, config=cfg)

            run_id = db1.create_run("2099-08-03", account_id=1)
            att_with_id = db1.create_attempt(
                run_id=run_id,
                problem_id="2235",
                title_slug="add-two-integers",
                title="Add Two Integers",
                difficulty="Easy",
                problem_url="https://leetcode.com/problems/add-two-integers/",
                date_selected="2099-08-03",
                c_solution="int sum(int num1, int num2) { return num1 + num2; }",
                verdict="Judging",
                submission_status="Judging",
                account_id=1,
            )
            db1.update_attempt(att_with_id, submission_id="55443322", submission_url="https://leetcode.com/submissions/detail/55443322/")

            att_no_id = db1.create_attempt(
                run_id=run_id,
                problem_id="9",
                title_slug="palindrome-number",
                title="Palindrome Number",
                difficulty="Easy",
                problem_url="https://leetcode.com/problems/palindrome-number/",
                date_selected="2099-08-03",
                c_solution="bool isPalindrome(int x){ return x >= 0; }",
                verdict="Submitting",
                submission_status="Submitting",
                account_id=1,
            )
            mgr1._record_audit(
                account_id=1,
                attempt_id=att_with_id,
                problem_id="2235",
                title_slug="add-two-integers",
                problem_title="Add Two Integers",
                problem_url="https://leetcode.com/problems/add-two-integers/",
                status=SubmissionState.SUBMITTED,
                validation_result="persisted_before_restart",
                submission_authorization="user_approved",
                submission_result="submission_id=55443322",
            )

            # Simulate fresh application restart (new Database + new SubmissionManager)
            db2 = Database(db_path=db_file, accounts_dir=accounts_dir)
            db2.mark_stale_running_runs()
            mgr2 = SubmissionManager(db=db2, config=cfg)

            # Audit log survives restart
            logs = mgr2.list_submission_history(account_id=1)
            self.assertTrue(any(l["submission_result"] == "submission_id=55443322" for l in logs))

            # Interrupted without ID -> MANUAL_SUBMISSION_REQUIRED (no blind retry)
            no_id_after = db2.get_attempt(att_no_id)
            assert no_id_after is not None
            self.assertEqual(no_id_after["submission_status"], "MANUAL_SUBMISSION_REQUIRED")

            # Interrupted WITH ID -> SUBMITTED, then recover_submission_step checks existing ID WITHOUT re-submitting
            with_id_after = db2.get_attempt(att_with_id)
            assert with_id_after is not None
            self.assertEqual(with_id_after["submission_status"], "SUBMITTED")

            @contextmanager
            def fake_chrome(headless: bool = False, profile_dir: Path | None = None):
                yield (MagicMock(), MagicMock(), MagicMock(url="https://leetcode.com/submissions/detail/55443322/"))

            recovered_exec = ExecutionResult(
                verdict="Accepted",
                passed=True,
                submission_id="55443322",
                submission_url="https://leetcode.com/submissions/detail/55443322/",
                runtime_ms="0 ms",
                memory_mb="5.5 MB",
            )
            with (
                patch("src.lock.LOCK_FILE", tmp_path / "autopilot.lock"),
                patch("src.lock.STOP_FLAG_FILE", tmp_path / "stop.flag"),
                patch("src.lock.RESUME_FLAG_FILE", tmp_path / "resume.flag"),
                patch("submission.submission_manager.open_persistent_chrome", side_effect=fake_chrome),
                patch("submission.submission_manager.check_login_status", return_value=SessionStatus(logged_in=True, username="alice")),
                patch("submission.submission_manager.check_existing_submission_verdict", return_value=recovered_exec) as mock_check,
                patch("submission.submission_manager.submit_and_wait_verdict") as mock_submit,
                patch("src.reporter.REPORTS_DIR", tmp_path),
            ):
                rec = mgr2.recover_submission_step(att_with_id, expected_account_id=1)

            mock_submit.assert_not_called()
            mock_check.assert_called_once()
            self.assertEqual(rec["status"], "ACCEPTED")
            self.assertEqual(rec["attempt"]["runtime_ms"], "0 ms")


if __name__ == "__main__":
    unittest.main()
