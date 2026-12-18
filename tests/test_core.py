"""Unit and integration tests for LeetCode Autopilot core components."""

from __future__ import annotations

import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from src.ai_engine import (
    AIProviderError,
    AISolutionEngine,
    GeneratedSolution,
    extract_starter_function_names,
    run_quality_control_checks,
    validate_c_solution,
)
from src.browser import (
    ChallengeBlockedError,
    ManagedBrowser,
    RunCancelledError,
    SessionStatus,
    VerificationUnresolvedError,
    detect_human_challenge,
    open_persistent_chrome,
    run_interactive_login,
    verify_page_accessible,
    wait_for_manual_verification,
)
from src.config import (
    LEETCODE_LANGUAGE_NAME,
    LEETCODE_LANGUAGE_SLUG,
    LEETCODE_LANGUAGE_STANDARD,
    MANUAL_VERIFICATION_MSG,
    MAX_CORRECTION_ATTEMPTS,
    MONACO_LANGUAGE_ID,
    OFFICIAL_AUTO_SUBMIT_AUTHORIZED,
    Settings,
)
from src.dashboard import app
from src.db import Database, compute_code_hash
from src.leetcode_client import (
    ContestRestrictedError,
    ExecutionResult,
    LanguageSelectionError,
    ProblemCandidate,
    ProblemDetails,
    _validate_language_probe,
    plan_difficulty_targets,
    select_c_language,
    submit_and_wait_verdict,
    verify_c_language_selected,
)
from src.lock import (
    RunLockError,
    acquire_run_lock,
    clear_resume,
    clear_stop,
    is_resume_requested,
    is_stop_requested,
    request_resume,
    request_stop,
)
from src.reporter import generate_daily_report
from src.runner import (
    SUBMISSION_STATUS_VALUES,
    approve_and_submit_attempt,
    execute_daily_run,
    get_automation_state,
    get_test_one_state,
    map_verdict_to_submission_status,
    run_account,
    run_all_accounts,
    run_test_one_problem,
    submit_approved_test_one,
)


class TestCoreAutopilot(unittest.TestCase):
    def test_database_roundtrip_and_stats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(db_path=Path(tmp) / "test.db")
            run_id = db.create_run("2026-12-12", trigger_source="manual", target_count=5)
            att_id = db.create_attempt(
                run_id=run_id,
                problem_id="1",
                title_slug="two-sum",
                title="Two Sum",
                difficulty="Easy",
                problem_url="https://leetcode.com/problems/two-sum/description/",
                date_selected="2026-12-12",
                verdict="Pending",
            )
            db.update_attempt(
                att_id,
                c_solution="int* twoSum(int* nums, int numsSize, int target, int* returnSize) { *returnSize = 0; return NULL; }",
                sample_test_status="passed",
                submission_id="123456",
                submission_url="https://leetcode.com/submissions/detail/123456/",
                verdict="Accepted",
                runtime_ms="4 ms",
                memory_mb="8.1 MB",
            )
            db.update_run(run_id, status="completed", accepted_count=1, attempted_count=1)

            self.assertEqual(db.get_solved_slugs(), {"two-sum"})
            self.assertEqual(db.get_today_accepted_slugs("2026-12-12"), {"two-sum"})
            self.assertEqual(db.get_total_accepted_count(), 1)
            stats = db.get_overall_stats("2026-12-12")
            self.assertEqual(stats["weekly_accepted"], 1)
            self.assertEqual(stats["by_difficulty"]["Easy"], 1)

    def test_c_validation_accepts_valid_c_and_rejects_cpp(self) -> None:
        starter = "int* twoSum(int* nums, int numsSize, int target, int* returnSize) {\n    \n}"
        self.assertEqual(extract_starter_function_names(starter), ["twoSum"])

        valid_c = """
#include <stdlib.h>
int* twoSum(int* nums, int numsSize, int target, int* returnSize) {
    int* res = (int*)malloc(2 * sizeof(int));
    *returnSize = 2;
    for (int i = 0; i < numsSize; i++) {
        for (int j = i + 1; j < numsSize; j++) {
            if (nums[i] + nums[j] == target) {
                res[0] = i;
                res[1] = j;
                return res;
            }
        }
    }
    *returnSize = 0;
    return res;
}
"""
        res_ok = validate_c_solution(valid_c, starter)
        self.assertTrue(res_ok.valid, msg=f"Unexpected errors: {res_ok.errors}")

        cpp_code = """
#include <vector>
std::vector<int> twoSum(std::vector<int>& nums, int target) { return {}; }
"""
        res_bad = validate_c_solution(cpp_code, starter)
        self.assertFalse(res_bad.valid)
        self.assertTrue(any("C++" in e or "twoSum" in e or "std::" in e for e in res_bad.errors))

        # Reject C++ <string>, new, and struct ListNode redefinition, while allowing C <string.h>
        list_starter = "/**\n * struct ListNode { int val; struct ListNode *next; };\n */\nstruct ListNode* reverseList(struct ListNode* head) {\n}"
        bad_redef = "struct ListNode { int val; struct ListNode *next; };\nstruct ListNode* reverseList(struct ListNode* head) { return head; }"
        res_redef = validate_c_solution(bad_redef, list_starter)
        self.assertFalse(res_redef.valid)
        self.assertTrue(any("ListNode" in e for e in res_redef.errors))

        bad_cpp_str = "#include <string>\nint* twoSum(int* nums, int numsSize, int target, int* returnSize) { int* p = new int[2]; *returnSize = 0; return p; }"
        res_cpp_str = validate_c_solution(bad_cpp_str, starter)
        self.assertFalse(res_cpp_str.valid)

        good_c_str = "#include <string.h>\n#include <stdlib.h>\nint* twoSum(int* nums, int numsSize, int target, int* returnSize) { *returnSize = 0; return NULL; }"
        self.assertTrue(validate_c_solution(good_c_str, starter).valid)

    def test_difficulty_progression(self) -> None:
        beginner = plan_difficulty_targets(total_accepted=3, count=5, difficulty_mode="progressive")
        self.assertEqual(beginner.count("Easy"), 4)
        self.assertEqual(beginner.count("Medium"), 1)

        intermediate = plan_difficulty_targets(total_accepted=50, count=5, difficulty_mode="progressive")
        self.assertEqual(intermediate.count("Easy"), 2)
        self.assertEqual(intermediate.count("Medium"), 3)

    def test_ai_engine_generation_with_mocked_provider(self) -> None:
        settings = Settings(
            ai_provider="openai",
            ai_model="gpt-4o-mini",
            openai_api_key="sk-test-dummy-key-123456",
        )
        engine = AISolutionEngine(settings)
        starter = "int addDigits(int num) {\n    \n}"
        fake_json = (
            '{"approach": "Digital root formula", '
            '"time_complexity": "O(1)", '
            '"space_complexity": "O(1)", '
            '"edge_cases": ["num == 0", "multiple of 9"], '
            '"c_code": "int addDigits(int num) { if (num == 0) return 0; return 1 + (num - 1) % 9; }"}'
        )
        with patch("src.ai_engine.invoke_ai_text", return_value=fake_json):
            sol = engine.generate_c_solution(
                problem_id="258",
                title="Add Digits",
                difficulty="Easy",
                statement="Given an integer num, repeatedly add all its digits until the result has only one digit.",
                starter_code=starter,
                sample_tests="38\n0",
            )
        self.assertIn("addDigits", sol.c_code)
        self.assertEqual(sol.time_complexity, "O(1)")
        self.assertTrue(validate_c_solution(sol.c_code, starter).valid)

    def test_lock_and_stop_signal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "autopilot.lock"
            with acquire_run_lock(mode="test", lock_path=lock_path):
                with self.assertRaises(RunLockError):
                    with acquire_run_lock(mode="test2", lock_path=lock_path):
                        pass
            self.assertFalse(lock_path.exists())

        clear_stop()
        self.assertFalse(is_stop_requested())
        request_stop()
        self.assertTrue(is_stop_requested())
        clear_stop()

    def test_report_generation(self) -> None:
        report = generate_daily_report(
            run_date="2026-12-12",
            attempts=[
                {
                    "problem_id": "1",
                    "title_slug": "two-sum",
                    "title": "Two Sum",
                    "difficulty": "Easy",
                    "problem_url": "https://leetcode.com/problems/two-sum/description/",
                    "sample_test_status": "passed",
                    "verdict": "Accepted",
                    "runtime_ms": "4 ms",
                    "memory_mb": "8.2 MB",
                    "submission_id": "999",
                    "submission_url": "https://leetcode.com/submissions/detail/999/",
                    "complexity_notes": "Time: O(n^2)",
                    "c_solution": "int* twoSum(...) { return NULL; }",
                }
            ],
            run_status="completed",
        )
        self.assertTrue(report.exists())
        content = report.read_text(encoding="utf-8")
        self.assertIn("Two Sum", content)
        self.assertIn("Accepted", content)
        report.unlink(missing_ok=True)

    def test_dashboard_endpoints(self) -> None:
        client = TestClient(app)
        resp_html = client.get("/")
        self.assertEqual(resp_html.status_code, 200)
        self.assertIn("LeetCode Autopilot", resp_html.text)
        self.assertIn("Programming Language: C", resp_html.text)
        self.assertIn("Test One Problem", resp_html.text)
        self.assertIn("Approve &amp; Submit", resp_html.text)
        self.assertNotIn("s-language", resp_html.text)

        resp_state = client.get("/api/state")
        self.assertEqual(resp_state.status_code, 200)
        data = resp_state.json()
        self.assertIn("today", data)
        self.assertIn("stats", data)
        self.assertIn("settings", data)
        self.assertIn("test_one", data)
        self.assertIn("automation_state", data)
        self.assertEqual(data["settings"]["programming_language"], LEETCODE_LANGUAGE_NAME)
        self.assertEqual(data["settings"]["programming_language_slug"], LEETCODE_LANGUAGE_SLUG)
        self.assertEqual(data["settings"]["programming_language_standard"], LEETCODE_LANGUAGE_STANDARD)

        # Approve endpoint must reject when nothing is staged awaiting approval
        with (
            patch("src.dashboard.is_run_active", return_value=False),
            patch("src.dashboard.get_test_one_state", return_value={"status": "idle"}),
        ):
            resp_approve = client.post("/api/test-one/approve")
            self.assertEqual(resp_approve.status_code, 400)

        # Resume endpoint must reject when not awaiting manual verification
        with (
            patch("src.dashboard.is_run_active", return_value=False),
            patch("src.dashboard.get_automation_state", return_value={"status": "idle"}),
        ):
            resp_resume = client.post("/api/run/resume")
            self.assertEqual(resp_resume.status_code, 400)

    def test_c_language_constants_and_monaco_verification(self) -> None:
        self.assertEqual(LEETCODE_LANGUAGE_NAME, "C")
        self.assertEqual(LEETCODE_LANGUAGE_SLUG, "c")
        self.assertEqual(MONACO_LANGUAGE_ID, "c")

        # Valid C probe
        _validate_language_probe({"uiLang": "C", "monacoLang": "c", "domMode": "c"}, context="test")

        # Reject C++ / Python / unknown in Monaco or UI
        with self.assertRaises(LanguageSelectionError):
            _validate_language_probe({"uiLang": "C++", "monacoLang": "cpp", "domMode": "cpp"}, context="test")
        with self.assertRaises(LanguageSelectionError):
            _validate_language_probe({"uiLang": "C", "monacoLang": "cpp", "domMode": "c"}, context="test")
        with self.assertRaises(LanguageSelectionError):
            _validate_language_probe({"uiLang": "C", "monacoLang": "c", "domMode": "python"}, context="test")
        with self.assertRaises(LanguageSelectionError):
            _validate_language_probe({"uiLang": "", "monacoLang": "", "domMode": ""}, context="test")

        # select_c_language fails loudly if C is absent from menu
        fake_page = MagicMock()
        fake_page.evaluate.side_effect = [
            {"uiLang": "C++", "monacoLang": "cpp", "domMode": "cpp"},
            False,  # "C" not found in dropdown
        ]
        with self.assertRaises(LanguageSelectionError):
            select_c_language(fake_page)

        # verify_c_language_selected checks live page probe
        fake_page_ok = MagicMock()
        fake_page_ok.evaluate.return_value = {"uiLang": "C", "monacoLang": "c", "domMode": "c"}
        verify_c_language_selected(fake_page_ok, context="unit")

    def test_runner_stops_on_language_selection_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_db = Database(db_path=tmp_path / "runner_test.db")
            fake_settings = Settings(
                ai_provider="gemini",
                ai_model="gemini-2.5-flash",
                gemini_api_key="AIzaDummyKeyForUnitTesting123456",
                daily_target_count=1,
            )
            test_db.update_account(1, daily_target_count=1)
            fake_page = MagicMock()
            fake_page.url = "https://leetcode.com/problems/two-sum/description/"
            fake_page.is_closed.return_value = False

            @contextmanager
            def fake_chrome(headless: bool = False, profile_dir: Path | None = None):
                yield (MagicMock(), MagicMock(), fake_page)

            cand = ProblemCandidate(
                problem_id="1",
                title_slug="two-sum",
                title="Two Sum",
                difficulty="Easy",
                ac_rate=50.0,
                problem_url="https://leetcode.com/problems/two-sum/description/",
            )
            details = ProblemDetails(
                problem_id="1",
                title_slug="two-sum",
                title="Two Sum",
                difficulty="Easy",
                problem_url="https://leetcode.com/problems/two-sum/description/",
                statement_text="Find two numbers.",
                c_starter_code="int* twoSum(int* nums, int numsSize, int target, int* returnSize) {\n}",
                sample_tests="[2,7,11,15]\n9",
            )

            with (
                patch("src.lock.LOCK_FILE", tmp_path / "autopilot.lock"),
                patch("src.lock.STOP_FLAG_FILE", tmp_path / "stop.flag"),
                patch("src.lock.RESUME_FLAG_FILE", tmp_path / "resume.flag"),
                patch("src.runner.load_settings", return_value=fake_settings),
                patch("src.runner.Database", return_value=test_db),
                patch("src.runner.today_date_str", return_value="2099-01-01"),
                patch("src.runner.open_persistent_chrome", side_effect=fake_chrome),
                patch("src.runner.check_login_status", return_value=SessionStatus(logged_in=True, username="tester")),
                patch("src.runner.fetch_unsolved_candidates", return_value=[cand]),
                patch("src.runner.open_and_read_problem", return_value=details),
                patch("src.ai_engine.invoke_ai_text", return_value='{"approach":"loop","time_complexity":"O(n^2)","space_complexity":"O(1)","edge_cases":[],"c_code":"int* twoSum(int* nums, int numsSize, int target, int* returnSize){ *returnSize=0; return NULL; }"}'),
                patch("src.runner.select_c_language", side_effect=LanguageSelectionError("C option disabled in editor")),
                patch("src.runner.submit_and_wait_verdict") as mock_submit,
                patch("src.runner.send_windows_notification"),
                patch("src.reporter.REPORTS_DIR", tmp_path),
            ):
                summary = execute_daily_run(trigger_source="manual")

            self.assertEqual(summary.status, "language_error")
            self.assertIn("C option disabled in editor", summary.message)
            mock_submit.assert_not_called()
            attempts = test_db.get_today_attempts("2099-01-01")
            self.assertEqual(len(attempts), 1)
            self.assertEqual(attempts[0]["verdict"], "Language Error")

    def test_test_one_problem_stages_without_submitting_and_submits_only_on_approval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_db = Database(db_path=tmp_path / "test_one.db")
            fake_settings = Settings(
                ai_provider="gemini",
                ai_model="gemini-3.5-flash-lite",
                gemini_api_key="AIzaDummyKeyForUnitTesting123456",
                daily_target_count=5,
            )
            fake_page = MagicMock()
            fake_page.url = "https://leetcode.com/problems/two-sum/description/"
            fake_page.is_closed.return_value = False

            @contextmanager
            def fake_chrome(headless: bool = False, profile_dir: Path | None = None):
                yield (MagicMock(), MagicMock(), fake_page)

            cand = ProblemCandidate(
                problem_id="258",
                title_slug="add-digits",
                title="Add Digits",
                difficulty="Easy",
                ac_rate=66.0,
                problem_url="https://leetcode.com/problems/add-digits/description/",
            )
            details = ProblemDetails(
                problem_id="258",
                title_slug="add-digits",
                title="Add Digits",
                difficulty="Easy",
                problem_url="https://leetcode.com/problems/add-digits/description/",
                statement_text="Repeatedly add digits.",
                c_starter_code="int addDigits(int num) {\n}",
                sample_tests="38\n0",
            )
            sample_ok = ExecutionResult(
                verdict="Accepted",
                passed=True,
                runtime_ms="0 ms",
                memory_mb="5.4 MB",
                raw_output="['2', '0']",
            )
            submit_ok = ExecutionResult(
                verdict="Accepted",
                passed=True,
                submission_id="777888",
                submission_url="https://leetcode.com/submissions/detail/777888/",
                runtime_ms="0 ms",
                memory_mb="5.5 MB",
            )

            with (
                patch("src.lock.LOCK_FILE", tmp_path / "autopilot.lock"),
                patch("src.lock.STOP_FLAG_FILE", tmp_path / "stop.flag"),
                patch("src.lock.RESUME_FLAG_FILE", tmp_path / "resume.flag"),
                patch("src.runner.load_settings", return_value=fake_settings),
                patch("src.runner.Database", return_value=test_db),
                patch("src.runner.today_date_str", return_value="2099-01-02"),
                patch("src.runner.open_persistent_chrome", side_effect=fake_chrome),
                patch("src.runner.check_login_status", return_value=SessionStatus(logged_in=True, username="tester")),
                patch("src.runner.fetch_unsolved_candidates", return_value=[cand]) as mock_fetch,
                patch("src.runner.open_and_read_problem", return_value=details),
                patch("src.ai_engine.invoke_ai_text", return_value='{"approach":"O(1) digital root","time_complexity":"O(1)","space_complexity":"O(1)","edge_cases":["num == 0"],"c_code":"int addDigits(int num) { if (num == 0) return 0; return 1 + (num - 1) % 9; }"}'),
                patch("src.runner.select_c_language", return_value=True),
                patch("src.runner.verify_c_language_selected") as mock_verify,
                patch("src.runner.inject_c_code_into_editor"),
                patch("src.runner.run_sample_tests", return_value=sample_ok),
                patch("src.runner.submit_and_wait_verdict", return_value=submit_ok) as mock_submit,
                patch("src.runner.send_windows_notification"),
                patch("src.reporter.REPORTS_DIR", tmp_path),
            ):
                # Phase 1: Test One Problem -> must NOT submit automatically
                staged = run_test_one_problem()
                self.assertEqual(staged["status"], "awaiting_approval")
                self.assertEqual(staged["difficulty"], "Easy")
                self.assertEqual(staged["ai_model"], "gemini-3.5-flash-lite")
                self.assertTrue(staged["monaco_verified"])
                self.assertEqual(staged["sample_test_status"], "passed")
                self.assertIn("addDigits", staged["c_solution"])
                self.assertTrue(all(d == "Easy" for d in mock_fetch.call_args.kwargs["difficulty_targets"]))
                self.assertGreaterEqual(mock_verify.call_count, 2)
                mock_submit.assert_not_called()
                self.assertEqual(test_db.get_today_attempts("2099-01-02"), [])

                # Phase 2: Explicit Approve & Submit -> verifies Monaco C and submits
                with patch("src.runner.open_problem_page"):
                    submitted = submit_approved_test_one()
                self.assertEqual(submitted["status"], "submitted")
                self.assertEqual(submitted["verdict"], "Accepted")
                self.assertEqual(submitted["submission_id"], "777888")
                mock_submit.assert_called_once()
                saved_attempts = test_db.get_today_attempts("2099-01-02")
                self.assertEqual(len(saved_attempts), 1)
                self.assertEqual(saved_attempts[0]["verdict"], "Accepted")
                self.assertEqual(saved_attempts[0]["submission_id"], "777888")

    def test_captcha_detection_and_page_accessibility(self) -> None:
        page_recaptcha = MagicMock()
        page_recaptcha.url = "https://leetcode.com/problems/two-sum/"
        page_recaptcha.title.return_value = "Two Sum - LeetCode"
        page_recaptcha.is_closed.return_value = False
        page_recaptcha.evaluate.return_value = {
            "hasTurnstile": False,
            "hasRecaptcha": True,
            "hasHcaptcha": False,
            "hasChallengeText": False,
        }
        blocked, reason = detect_human_challenge(page_recaptcha)
        self.assertTrue(blocked)
        self.assertIn("reCAPTCHA", reason)

        ok, _ = verify_page_accessible(page_recaptcha)
        self.assertFalse(ok)

        # Clean page after verification
        page_clean = MagicMock()
        page_clean.url = "https://leetcode.com/problems/two-sum/"
        page_clean.title.return_value = "Two Sum - LeetCode"
        page_clean.is_closed.return_value = False
        page_clean.evaluate.side_effect = [
            {"hasTurnstile": False, "hasRecaptcha": False, "hasHcaptcha": False, "hasChallengeText": False},
            "complete",
        ]
        ok_clean, _ = verify_page_accessible(page_clean)
        self.assertTrue(ok_clean)

    def test_browser_stays_open_during_captcha_and_closes_on_completion_or_error(self) -> None:
        import threading
        import time as _time

        mock_pw = MagicMock()
        mock_ctx = MagicMock()
        mock_page = MagicMock()
        mock_page.is_closed.return_value = False
        mock_ctx.pages = [mock_page]
        mock_pw.chromium.launch_persistent_context.return_value = mock_ctx
        mock_sync_pw = MagicMock()
        mock_sync_pw.start.return_value = mock_pw

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_db = Database(db_path=tmp_path / "lifecycle.db")
            clear_stop()
            clear_resume()

            # 1. Normal completion closes context & stops playwright
            with (
                patch("src.browser.sync_playwright", return_value=mock_sync_pw),
                patch("src.browser.is_profile_chrome_running", return_value=False),
            ):
                with open_persistent_chrome(headless=False) as (_pw, ctx, pg):
                    self.assertIs(pg, mock_page)
                    self.assertEqual(ctx.close.call_count, 0)
                self.assertEqual(mock_ctx.close.call_count, 1)
                self.assertEqual(mock_pw.stop.call_count, 1)

            # 2. Unexpected error still cleans up context & playwright
            mock_ctx.reset_mock()
            mock_pw.reset_mock()
            with (
                patch("src.browser.sync_playwright", return_value=mock_sync_pw),
                patch("src.browser.is_profile_chrome_running", return_value=False),
            ):
                with self.assertRaises(RuntimeError):
                    with open_persistent_chrome(headless=False):
                        raise RuntimeError("Unexpected crash")
                self.assertEqual(mock_ctx.close.call_count, 1)
                self.assertEqual(mock_pw.stop.call_count, 1)

            # 3. During manual CAPTCHA pause, browser remains open until Resume is clicked
            mock_ctx.reset_mock()
            mock_pw.reset_mock()
            pause_observed_open = False

            def trigger_resume_later() -> None:
                nonlocal pause_observed_open
                for _ in range(40):
                    if test_db.get_state("session_status") == "challenge_blocked":
                        # Crucial: while paused, Chrome MUST still be open (close count == 0)
                        pause_observed_open = (mock_ctx.close.call_count == 0)
                        request_resume()
                        return
                    _time.sleep(0.05)

            t = threading.Thread(target=trigger_resume_later, daemon=True)
            t.start()
            with (
                patch("src.browser.sync_playwright", return_value=mock_sync_pw),
                patch("src.browser.is_profile_chrome_running", return_value=False),
                patch("src.browser.verify_page_accessible", return_value=(True, "Accessible")),
                patch("src.browser.send_windows_notification"),
            ):
                with open_persistent_chrome(headless=False) as (_pw, _ctx, pg):
                    wait_for_manual_verification(pg, db=test_db, reason="reCAPTCHA", poll_interval=0.05)
                    self.assertEqual(mock_ctx.close.call_count, 0)
                # Closed only AFTER exiting the run
                self.assertEqual(mock_ctx.close.call_count, 1)
            t.join(timeout=3)
            self.assertTrue(pause_observed_open)

            # 4. Unresolved verification stops safely and closes Chrome
            mock_ctx.reset_mock()
            mock_pw.reset_mock()
            test_db.set_state("session_status", "")

            def trigger_unresolved_resume() -> None:
                for _ in range(40):
                    if test_db.get_state("session_status") == "challenge_blocked":
                        request_resume()
                        return
                    _time.sleep(0.05)

            t2 = threading.Thread(target=trigger_unresolved_resume, daemon=True)
            t2.start()
            with (
                patch("src.browser.sync_playwright", return_value=mock_sync_pw),
                patch("src.browser.is_profile_chrome_running", return_value=False),
                patch("src.browser.verify_page_accessible", return_value=(False, "reCAPTCHA still active")),
                patch("src.browser.send_windows_notification"),
            ):
                with self.assertRaises(VerificationUnresolvedError):
                    with open_persistent_chrome(headless=False) as (_pw, _ctx, pg):
                        wait_for_manual_verification(
                            pg, db=test_db, reason="reCAPTCHA", poll_interval=0.05, timeout_seconds=5
                        )
                self.assertEqual(mock_ctx.close.call_count, 1)
            t2.join(timeout=3)

            # 5. Cancellation during pause raises RunCancelledError and closes Chrome
            mock_ctx.reset_mock()
            mock_pw.reset_mock()
            request_stop()
            with (
                patch("src.browser.sync_playwright", return_value=mock_sync_pw),
                patch("src.browser.is_profile_chrome_running", return_value=False),
                patch("src.browser.send_windows_notification"),
            ):
                with self.assertRaises(RunCancelledError):
                    with open_persistent_chrome(headless=False) as (_pw, _ctx, pg):
                        wait_for_manual_verification(pg, db=test_db, reason="reCAPTCHA", poll_interval=0.05)
                self.assertEqual(mock_ctx.close.call_count, 1)
            clear_stop()
            clear_resume()

    def test_daily_run_captcha_pause_resume_prevents_duplicate_submission_and_preserves_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_db = Database(db_path=tmp_path / "daily_captcha.db")
            fake_settings = Settings(
                ai_provider="gemini",
                ai_model="gemini-3.5-flash-lite",
                gemini_api_key="AIzaDummyKeyForUnitTesting123456",
                daily_target_count=1,
            )
            test_db.update_account(1, daily_target_count=1)
            mock_ctx = MagicMock()
            fake_page = MagicMock()
            fake_page.url = "https://leetcode.com/problems/two-sum/description/"
            fake_page.is_closed.return_value = False
            fake_page.url = "https://leetcode.com/problems/two-sum/description/"
            fake_page.is_closed.return_value = False

            @contextmanager
            def fake_chrome(headless: bool = False, profile_dir: Path | None = None):
                try:
                    yield (MagicMock(), mock_ctx, fake_page)
                finally:
                    mock_ctx.close()

            cand = ProblemCandidate(
                problem_id="1",
                title_slug="two-sum",
                title="Two Sum",
                difficulty="Easy",
                ac_rate=50.0,
                problem_url="https://leetcode.com/problems/two-sum/description/",
            )
            details = ProblemDetails(
                problem_id="1",
                title_slug="two-sum",
                title="Two Sum",
                difficulty="Easy",
                problem_url="https://leetcode.com/problems/two-sum/description/",
                statement_text="Find two numbers.",
                c_starter_code="int* twoSum(int* nums, int numsSize, int target, int* returnSize) {\n}",
                sample_tests="[2,7,11,15]\n9",
            )
            sample_ok = ExecutionResult(verdict="Accepted", passed=True, runtime_ms="0 ms", memory_mb="5 MB")
            existing_ok = ExecutionResult(
                verdict="Accepted",
                passed=True,
                submission_id="888999",
                submission_url="https://leetcode.com/submissions/detail/888999/",
                runtime_ms="4 ms",
                memory_mb="8.1 MB",
            )

            seen_states: list[str] = []

            def fake_wait(pg, *, db, reason, on_pause_update=None, **kwargs):
                if callable(on_pause_update):
                    on_pause_update("awaiting_manual_verification", MANUAL_VERIFICATION_MSG, reason)
                seen_states.append(get_automation_state(db)["status"])
                # Chrome must still be open when paused
                self.assertEqual(mock_ctx.close.call_count, 0)

            with (
                patch("src.lock.LOCK_FILE", tmp_path / "autopilot.lock"),
                patch("src.lock.STOP_FLAG_FILE", tmp_path / "stop.flag"),
                patch("src.lock.RESUME_FLAG_FILE", tmp_path / "resume.flag"),
                patch("src.runner.load_settings", return_value=fake_settings),
                patch("src.runner.Database", return_value=test_db),
                patch("src.runner.today_date_str", return_value="2099-02-01"),
                patch("src.runner.open_persistent_chrome", side_effect=fake_chrome),
                patch("src.runner.check_login_status", return_value=SessionStatus(logged_in=True, username="tester")),
                patch("src.runner.fetch_unsolved_candidates", return_value=[cand]) as mock_fetch,
                patch("src.runner.open_and_read_problem", return_value=details) as mock_open_prob,
                patch("src.ai_engine.invoke_ai_text", return_value='{"approach":"loop","time_complexity":"O(n^2)","space_complexity":"O(1)","edge_cases":[],"c_code":"int* twoSum(int* nums, int numsSize, int target, int* returnSize){ *returnSize=0; return NULL; }"}') as mock_ai,
                patch("src.runner.select_c_language", return_value=True),
                patch("src.runner.verify_c_language_selected"),
                patch("src.runner.inject_c_code_into_editor"),
                patch("src.runner.run_sample_tests", return_value=sample_ok),
                # Simulate CAPTCHA appearing AFTER submission_id="888999" was posted
                patch("src.runner.submit_and_wait_verdict", side_effect=ChallengeBlockedError("reCAPTCHA", submission_id="888999")) as mock_submit,
                patch("src.runner.check_existing_submission_verdict", return_value=existing_ok) as mock_check_existing,
                patch("src.runner.wait_for_manual_verification", side_effect=fake_wait),
                patch("src.runner.send_windows_notification"),
                patch("src.reporter.REPORTS_DIR", tmp_path),
            ):
                summary = execute_daily_run(trigger_source="manual")

            self.assertEqual(summary.status, "completed")
            self.assertEqual(summary.accepted, 1)
            self.assertEqual(seen_states, ["awaiting_manual_verification"])
            # Must NOT re-select problem, re-generate solution, or submit twice!
            mock_fetch.assert_called_once()
            mock_open_prob.assert_called_once()
            mock_ai.assert_called_once()
            mock_submit.assert_called_once()
            mock_check_existing.assert_called_once_with(fake_page, "888999")
            # Only 1 run & 1 attempt saved
            self.assertEqual(len(test_db.get_recent_runs()), 1)
            attempts = test_db.get_today_attempts("2099-02-01")
            self.assertEqual(len(attempts), 1)
            self.assertEqual(attempts[0]["verdict"], "Accepted")
            self.assertEqual(attempts[0]["submission_id"], "888999")
            self.assertEqual(mock_ctx.close.call_count, 1)

    def test_test_one_preserves_solution_on_captcha_pause_and_cancels_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_db = Database(db_path=tmp_path / "t1_captcha.db")
            fake_settings = Settings(
                ai_provider="gemini",
                ai_model="gemini-3.5-flash-lite",
                gemini_api_key="AIzaDummyKeyForUnitTesting123456",
            )
            mock_ctx = MagicMock()
            fake_page = MagicMock()
            fake_page.url = "https://leetcode.com/problems/two-sum/description/"
            fake_page.is_closed.return_value = False
            fake_page.url = "https://leetcode.com/problems/add-digits/description/"
            fake_page.is_closed.return_value = False

            @contextmanager
            def fake_chrome(headless: bool = False, profile_dir: Path | None = None):
                try:
                    yield (MagicMock(), mock_ctx, fake_page)
                finally:
                    mock_ctx.close()

            cand = ProblemCandidate(
                problem_id="258",
                title_slug="add-digits",
                title="Add Digits",
                difficulty="Easy",
                ac_rate=66.0,
                problem_url="https://leetcode.com/problems/add-digits/description/",
            )
            details = ProblemDetails(
                problem_id="258",
                title_slug="add-digits",
                title="Add Digits",
                difficulty="Easy",
                problem_url="https://leetcode.com/problems/add-digits/description/",
                statement_text="Repeatedly add digits.",
                c_starter_code="int addDigits(int num) {\n}",
                sample_tests="38\n0",
            )

            def fake_wait_cancel(pg, *, db, reason, on_pause_update=None, **kwargs):
                if callable(on_pause_update):
                    on_pause_update("awaiting_manual_verification", MANUAL_VERIFICATION_MSG, reason)
                # Preserved generated C code while paused
                staged = get_test_one_state(db)
                self.assertIn("addDigits", staged.get("c_solution", ""))
                self.assertEqual(mock_ctx.close.call_count, 0)
                raise RunCancelledError("Run cancelled by user during manual verification.")

            with (
                patch("src.lock.LOCK_FILE", tmp_path / "autopilot.lock"),
                patch("src.lock.STOP_FLAG_FILE", tmp_path / "stop.flag"),
                patch("src.lock.RESUME_FLAG_FILE", tmp_path / "resume.flag"),
                patch("src.runner.load_settings", return_value=fake_settings),
                patch("src.runner.Database", return_value=test_db),
                patch("src.runner.open_persistent_chrome", side_effect=fake_chrome),
                patch("src.runner.check_login_status", return_value=SessionStatus(logged_in=True, username="tester")),
                patch("src.runner.fetch_unsolved_candidates", return_value=[cand]),
                patch("src.runner.open_and_read_problem", return_value=details),
                patch("src.ai_engine.invoke_ai_text", return_value='{"approach":"O(1)","time_complexity":"O(1)","space_complexity":"O(1)","edge_cases":[],"c_code":"int addDigits(int num) { return num ? 1 + (num - 1) % 9 : 0; }"}'),
                patch("src.runner.select_c_language", return_value=True),
                patch("src.runner.verify_c_language_selected"),
                patch("src.runner.inject_c_code_into_editor"),
                patch("src.runner.run_sample_tests", side_effect=ChallengeBlockedError("reCAPTCHA")),
                patch("src.runner.wait_for_manual_verification", side_effect=fake_wait_cancel),
                patch("src.runner.submit_and_wait_verdict") as mock_submit,
                patch("src.runner.send_windows_notification"),
            ):
                res = run_test_one_problem()

            self.assertEqual(res["status"], "cancelled")
            self.assertIn("addDigits", res.get("c_solution", ""))
            self.assertEqual(get_automation_state(test_db)["status"], "cancelled")
            mock_submit.assert_not_called()
            self.assertEqual(mock_ctx.close.call_count, 1)

    def test_interactive_login_uses_standalone_chrome_without_automation_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_db = Database(db_path=tmp_path / "login_test.db")
            fake_chrome_exe = tmp_path / "chrome.exe"
            fake_chrome_exe.write_text("", encoding="utf-8")
            fake_proc = MagicMock()
            fake_proc.poll.return_value = 0

            @contextmanager
            def fake_open_chrome(headless: bool = False, profile_dir: Path | None = None):
                yield (MagicMock(), MagicMock(), MagicMock())

            with (
                patch("src.lock.LOCK_FILE", tmp_path / "autopilot.lock"),
                patch("src.lock.STOP_FLAG_FILE", tmp_path / "stop.flag"),
                patch("src.lock.RESUME_FLAG_FILE", tmp_path / "resume.flag"),
                patch("src.browser.Database", return_value=test_db),
                patch("src.browser.find_local_chrome", return_value=fake_chrome_exe),
                patch("src.browser.is_profile_chrome_running", return_value=False),
                patch("src.browser.subprocess.Popen", return_value=fake_proc) as mock_popen,
                patch("src.browser.open_persistent_chrome", side_effect=fake_open_chrome),
                patch("src.browser.check_login_status", return_value=SessionStatus(logged_in=True, username="alice")),
                patch("src.browser.send_windows_notification"),
                patch("src.browser.time.sleep"),
            ):
                status = run_interactive_login(timeout_seconds=10)

            self.assertTrue(status.logged_in)
            self.assertEqual(status.username, "alice")
            launched_cmd = mock_popen.call_args.args[0]
            self.assertEqual(launched_cmd[0], str(fake_chrome_exe))
            self.assertTrue(any("--user-data-dir=" in arg for arg in launched_cmd))
            self.assertFalse(any("--enable-automation" in arg for arg in launched_cmd))

    def test_multi_account_db_migration_and_isolation(self) -> None:
        import sqlite3

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            legacy_db = tmp_path / "legacy.db"
            # Build a pre-upgrade legacy SQLite DB with existing runs, attempts, and state
            conn = sqlite3.connect(legacy_db)
            conn.executescript(
                """
                CREATE TABLE runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_date TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    status TEXT NOT NULL DEFAULT 'running',
                    trigger_source TEXT NOT NULL DEFAULT 'manual',
                    target_count INTEGER NOT NULL DEFAULT 5,
                    attempted_count INTEGER NOT NULL DEFAULT 0,
                    accepted_count INTEGER NOT NULL DEFAULT 0,
                    summary TEXT DEFAULT '',
                    error_message TEXT DEFAULT '',
                    report_path TEXT DEFAULT ''
                );
                CREATE TABLE problem_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER,
                    problem_id TEXT NOT NULL,
                    title_slug TEXT NOT NULL,
                    title TEXT NOT NULL,
                    difficulty TEXT NOT NULL,
                    problem_url TEXT NOT NULL,
                    date_selected TEXT NOT NULL,
                    c_solution TEXT DEFAULT '',
                    complexity_notes TEXT DEFAULT '',
                    sample_test_status TEXT DEFAULT 'pending',
                    sample_test_output TEXT DEFAULT '',
                    submission_id TEXT DEFAULT '',
                    submission_url TEXT DEFAULT '',
                    verdict TEXT NOT NULL DEFAULT 'Pending',
                    runtime_ms TEXT DEFAULT '',
                    memory_mb TEXT DEFAULT '',
                    error_details TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE app_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                INSERT INTO app_state VALUES ('leetcode_username', 'legacy_user', '2026-12-12T10:00:00+05:30');
                INSERT INTO app_state VALUES ('session_status', 'logged_in', '2026-12-12T10:00:00+05:30');
                INSERT INTO runs (run_date, started_at, finished_at, status, accepted_count)
                VALUES ('2026-12-12', '2026-12-12T10:00:00+05:30', '2026-12-12T10:05:00+05:30', 'completed', 1);
                INSERT INTO problem_attempts (
                    run_id, problem_id, title_slug, title, difficulty, problem_url,
                    date_selected, verdict, created_at, updated_at
                ) VALUES (1, '1', 'two-sum', 'Two Sum', 'Easy', 'https://leetcode.com/problems/two-sum/', '2026-12-12', 'Accepted', '2026-12-12T10:00:00+05:30', '2026-12-12T10:01:00+05:30');
                """
            )
            conn.commit()
            conn.close()

            db = Database(db_path=legacy_db, accounts_dir=tmp_path / "accounts")
            accounts = db.list_accounts()
            self.assertEqual(len(accounts), 1)
            acct1 = accounts[0]
            self.assertEqual(acct1["leetcode_username"], "legacy_user")
            self.assertTrue(acct1["is_default"])
            self.assertEqual(acct1["solved_count"], 1)
            self.assertEqual(db.get_solved_slugs(account_id=acct1["id"]), {"two-sum"})

            # Add second account with isolated profile and different target
            acct2 = db.create_account("Practice B", daily_target_count=3)
            self.assertNotEqual(acct1["profile_dir"], acct2["profile_dir"])
            self.assertIn("account_2", acct2["profile_dir"])
            self.assertTrue(Path(acct2["profile_dir"]).exists())
            # Account 1's solved problem must NOT affect Account 2
            self.assertEqual(db.get_solved_slugs(account_id=acct2["id"]), set())
            self.assertEqual(db.get_attempted_slugs(account_id=acct2["id"]), set())

            # Edit, disable/enable, default switching, and safe removal
            updated = db.update_account(acct2["id"], display_name="Renamed B", enabled=False)
            self.assertEqual(updated["display_name"], "Renamed B")
            self.assertFalse(updated["enabled"])
            self.assertEqual(len(db.list_accounts(enabled_only=True)), 1)

            db.update_account(acct2["id"], enabled=True)
            db.set_default_account(acct2["id"])
            self.assertEqual(db.get_default_account_id(), acct2["id"])

            ok, _ = db.delete_account(acct2["id"])
            self.assertTrue(ok)
            self.assertEqual(db.get_default_account_id(), acct1["id"])
            # Cannot delete the last remaining account
            ok_last, _ = db.delete_account(acct1["id"])
            self.assertFalse(ok_last)

    def test_multi_account_dashboard_api_and_account_switching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_db = Database(db_path=tmp_path / "dash_multi.db", accounts_dir=tmp_path / "accounts")
            test_db.update_account(1, leetcode_username="user_one", session_status="logged_in")
            acct2 = test_db.create_account("Second Account", daily_target_count=3)
            test_db.update_account(acct2["id"], leetcode_username="user_two", session_status="logged_out")

            client = TestClient(app)
            with (
                patch("src.dashboard.Database", return_value=test_db),
                patch("src.dashboard.is_run_active", return_value=False),
                patch("src.dashboard.read_lock_info", return_value=None),
            ):
                html_resp = client.get("/")
                self.assertEqual(html_resp.status_code, 200)
                self.assertIn("Account Manager", html_resp.text)
                self.assertIn("Run All Accounts", html_resp.text)
                self.assertIn("Add Account", html_resp.text)

                st1 = client.get("/api/state?account_id=1").json()
                st2 = client.get(f"/api/state?account_id={acct2['id']}").json()
                self.assertEqual(st1["session"]["username"], "user_one")
                self.assertEqual(st2["session"]["username"], "user_two")
                self.assertEqual(st1["today"]["target_count"], 5)
                self.assertEqual(st2["today"]["target_count"], 3)

                # Create via API
                created = client.post("/api/accounts", json={"display_name": "Third", "daily_target_count": 2})
                self.assertEqual(created.status_code, 200)
                self.assertEqual(created.json()["account"]["display_name"], "Third")

    def test_run_all_accounts_sequential_tos_safe_and_isolated_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_db = Database(db_path=tmp_path / "seq.db", accounts_dir=tmp_path / "accounts")
            test_db.update_account(1, display_name="Acct One", daily_target_count=1)
            acct2 = test_db.create_account("Acct Two", daily_target_count=1)
            acct3 = test_db.create_account("Acct Three Disabled", daily_target_count=1, enabled=False)

            fake_settings = Settings(
                ai_provider="gemini",
                ai_model="gemini-3.5-flash-lite",
                gemini_api_key="AIzaDummyKeyForUnitTesting123456",
            )

            events: list[tuple[str, str]] = []

            @contextmanager
            def fake_chrome(headless: bool = False, profile_dir: Path | None = None):
                events.append(("open", str(profile_dir)))
                page = MagicMock()
                page.url = "https://leetcode.com/problems/two-sum/description/"
                page.is_closed.return_value = False
                try:
                    yield (MagicMock(), MagicMock(), page)
                finally:
                    events.append(("close", str(profile_dir)))

            # Account 1 is logged out (fails safely), Account 2 succeeds in Generate & Sample-Test mode
            def fake_login_check(page, *, navigate_home: bool = True):
                last_open = [e[1] for e in events if e[0] == "open"][-1]
                if "account_2" in last_open:
                    return SessionStatus(logged_in=True, username="acct2_user")
                return SessionStatus(logged_in=False, message="Expired")

            cand = ProblemCandidate(
                problem_id="1",
                title_slug="two-sum",
                title="Two Sum",
                difficulty="Easy",
                ac_rate=50.0,
                problem_url="https://leetcode.com/problems/two-sum/description/",
            )
            details = ProblemDetails(
                problem_id="1",
                title_slug="two-sum",
                title="Two Sum",
                difficulty="Easy",
                problem_url="https://leetcode.com/problems/two-sum/description/",
                statement_text="Find two numbers.",
                c_starter_code="int* twoSum(int* nums, int numsSize, int target, int* returnSize) {\n}",
                sample_tests="[2,7,11,15]\n9",
            )
            sample_ok = ExecutionResult(verdict="Accepted", passed=True, runtime_ms="0 ms", memory_mb="5 MB")

            def fake_submit_ok(page, title_slug, timeout_seconds=75, on_judging=None):
                if callable(on_judging):
                    on_judging("991122")
                return ExecutionResult(
                    verdict="Accepted",
                    passed=True,
                    submission_id="991122",
                    submission_url="https://leetcode.com/submissions/detail/991122/",
                    runtime_ms="2 ms",
                    memory_mb="6.0 MB",
                )

            with (
                patch("src.lock.LOCK_FILE", tmp_path / "autopilot.lock"),
                patch("src.lock.STOP_FLAG_FILE", tmp_path / "stop.flag"),
                patch("src.lock.RESUME_FLAG_FILE", tmp_path / "resume.flag"),
                patch("src.runner.load_settings", return_value=fake_settings),
                patch("src.runner.Database", return_value=test_db),
                patch("src.runner.today_date_str", return_value="2099-03-01"),
                patch("src.runner.open_persistent_chrome", side_effect=fake_chrome),
                patch("src.runner.check_login_status", side_effect=fake_login_check),
                patch("src.runner.fetch_unsolved_candidates", return_value=[cand]),
                patch("src.runner.open_and_read_problem", return_value=details),
                patch("src.ai_engine.invoke_ai_text", return_value='{"approach":"loop","time_complexity":"O(n^2)","space_complexity":"O(1)","edge_cases":[],"c_code":"int* twoSum(int* nums, int numsSize, int target, int* returnSize){ *returnSize=0; return NULL; }"}'),
                patch("src.runner.select_c_language", return_value=True),
                patch("src.runner.verify_c_language_selected"),
                patch("src.runner.inject_c_code_into_editor"),
                patch("src.runner.run_sample_tests", return_value=sample_ok),
                patch("src.runner.submit_and_wait_verdict", side_effect=fake_submit_ok) as mock_submit,
                patch("src.runner.send_windows_notification"),
                patch("src.reporter.REPORTS_DIR", tmp_path),
            ):
                res = run_all_accounts(trigger_source="manual")

            mock_submit.assert_called_once()
            # Sequential open->close order: Account 1 closes BEFORE Account 2 opens; disabled Account 3 skipped
            self.assertEqual(len(events), 4)
            self.assertEqual(events[0][0], "open")
            self.assertEqual(events[1][0], "close")
            self.assertEqual(events[2][0], "open")
            self.assertEqual(events[3][0], "close")
            self.assertIn("account_2", events[2][1])

            self.assertEqual(res["status"], "completed")
            self.assertEqual(len(res["results"]), 2)
            self.assertEqual(res["results"][0]["status"], "login_required")
            self.assertEqual(res["results"][1]["status"], "completed")
            self.assertEqual(res["results"][1]["accepted"], 1)

            # Account 1 failure did NOT corrupt Account 2's attempts and audit log recorded ACCEPTED
            self.assertEqual(test_db.get_today_attempts("2099-03-01", account_id=1), [])
            a2_attempts = test_db.get_today_attempts("2099-03-01", account_id=acct2["id"])
            self.assertEqual(len(a2_attempts), 1)
            self.assertEqual(a2_attempts[0]["verdict"], "Accepted")
            self.assertEqual(a2_attempts[0]["submission_status"], "Accepted")
            self.assertEqual(a2_attempts[0]["submission_id"], "991122")
            audit_rows = test_db.get_submission_audit_logs(account_id=acct2["id"])
            self.assertTrue(any(r["status"] == "ACCEPTED" for r in audit_rows))
            self.assertEqual(test_db.get_today_attempts("2099-03-01", account_id=acct3["id"]), [])

    def test_multi_account_captcha_pause_resume_identifies_account(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_db = Database(db_path=tmp_path / "captcha_multi.db", accounts_dir=tmp_path / "accounts")
            acct2 = test_db.create_account("Work LeetCode", daily_target_count=1)
            test_db.update_account(1, enabled=False)

            fake_settings = Settings(
                ai_provider="gemini",
                ai_model="gemini-3.5-flash-lite",
                gemini_api_key="AIzaDummyKeyForUnitTesting123456",
            )
            mock_ctx = MagicMock()
            fake_page = MagicMock()
            fake_page.url = "https://leetcode.com/problems/two-sum/description/"
            fake_page.is_closed.return_value = False

            @contextmanager
            def fake_chrome(headless: bool = False, profile_dir: Path | None = None):
                try:
                    yield (MagicMock(), mock_ctx, fake_page)
                finally:
                    mock_ctx.close()

            cand = ProblemCandidate(
                problem_id="1",
                title_slug="two-sum",
                title="Two Sum",
                difficulty="Easy",
                ac_rate=50.0,
                problem_url="https://leetcode.com/problems/two-sum/description/",
            )
            details = ProblemDetails(
                problem_id="1",
                title_slug="two-sum",
                title="Two Sum",
                difficulty="Easy",
                problem_url="https://leetcode.com/problems/two-sum/description/",
                statement_text="Find two numbers.",
                c_starter_code="int* twoSum(int* nums, int numsSize, int target, int* returnSize) {\n}",
                sample_tests="[2,7,11,15]\n9",
            )
            sample_ok = ExecutionResult(verdict="Accepted", passed=True)
            paused_info: dict[str, Any] = {}

            def fake_wait(pg, *, db, reason, account_id=None, account_name="", on_pause_update=None, **kwargs):
                if callable(on_pause_update):
                    on_pause_update("awaiting_manual_verification", MANUAL_VERIFICATION_MSG, reason)
                st = get_automation_state(db)
                paused_info.update(st)
                self.assertEqual(mock_ctx.close.call_count, 0)

            with (
                patch("src.lock.LOCK_FILE", tmp_path / "autopilot.lock"),
                patch("src.lock.STOP_FLAG_FILE", tmp_path / "stop.flag"),
                patch("src.lock.RESUME_FLAG_FILE", tmp_path / "resume.flag"),
                patch("src.runner.load_settings", return_value=fake_settings),
                patch("src.runner.Database", return_value=test_db),
                patch("src.runner.today_date_str", return_value="2099-03-02"),
                patch("src.runner.open_persistent_chrome", side_effect=fake_chrome),
                patch("src.runner.check_login_status", return_value=SessionStatus(logged_in=True, username="work_u")),
                patch("src.runner.fetch_unsolved_candidates", return_value=[cand]),
                patch("src.runner.open_and_read_problem", return_value=details),
                patch("src.ai_engine.invoke_ai_text", return_value='{"approach":"loop","time_complexity":"O(n^2)","space_complexity":"O(1)","edge_cases":[],"c_code":"int* twoSum(int* nums, int numsSize, int target, int* returnSize){ *returnSize=0; return NULL; }"}'),
                patch("src.runner.select_c_language", return_value=True),
                patch("src.runner.verify_c_language_selected"),
                patch("src.runner.inject_c_code_into_editor"),
                patch("src.runner.run_sample_tests", side_effect=[ChallengeBlockedError("reCAPTCHA"), sample_ok]),
                patch("src.runner.submit_and_wait_verdict", return_value=ExecutionResult(verdict="Accepted", passed=True, submission_id="881122", runtime_ms="1 ms", memory_mb="5.8 MB")),
                patch("src.runner.wait_for_manual_verification", side_effect=fake_wait),
                patch("src.runner.send_windows_notification"),
                patch("src.reporter.REPORTS_DIR", tmp_path),
            ):
                res = run_all_accounts(trigger_source="manual")

            self.assertEqual(paused_info.get("status"), "awaiting_manual_verification")
            self.assertEqual(paused_info.get("account_id"), acct2["id"])
            self.assertEqual(paused_info.get("account_name"), "Work LeetCode")
            self.assertIn("[Work LeetCode]", paused_info.get("message", ""))
            self.assertEqual(res["results"][0]["accepted"], 1)
            self.assertEqual(mock_ctx.close.call_count, 1)

    def test_secret_masking(self) -> None:
        self.assertEqual(Settings.mask_secret("sk-1234567890abcdef"), "sk-1...cdef")
        s = Settings(ai_provider="gemini", gemini_api_key="")
        self.assertFalse(s.is_ai_configured())
        self.assertIn("GEMINI_API_KEY", s.ai_setup_message())

    def test_submission_workflow_approval_verdict_and_status_tracking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_db = Database(db_path=tmp_path / "submit_flow.db", accounts_dir=tmp_path / "accounts")
            test_db.update_account(1, display_name="Main Account", leetcode_username="alice_c")
            acct2 = test_db.create_account("Second Account", daily_target_count=2)

            run_id = test_db.create_run("2099-04-01", trigger_source="manual", target_count=1, account_id=1)
            c_code = "int* twoSum(int* nums, int numsSize, int target, int* returnSize){ *returnSize=0; return NULL; }"
            attempt_id = test_db.create_attempt(
                run_id=run_id,
                problem_id="1",
                title_slug="two-sum",
                title="Two Sum",
                difficulty="Easy",
                problem_url="https://leetcode.com/problems/two-sum/description/",
                date_selected="2099-04-01",
                c_solution=c_code,
                complexity_notes="O(n^2)",
                verdict="Awaiting Submission Approval",
                submission_status="Awaiting Submission Approval",
                account_id=1,
            )
            test_db.update_attempt(
                attempt_id,
                sample_test_status="passed",
                sample_test_output="Case 1 & 2 passed",
            )

            observed_statuses: list[str] = []
            orig_update_attempt = test_db.update_attempt

            def tracking_update(aid_arg: int, **kwargs):
                if kwargs.get("submission_status"):
                    observed_statuses.append(str(kwargs["submission_status"]))
                return orig_update_attempt(aid_arg, **kwargs)

            fake_settings = Settings(ai_provider="gemini", ai_model="gemini-3.5-flash-lite", gemini_api_key="dummy-key")
            mock_ctx = MagicMock()
            fake_page = MagicMock()
            fake_page.url = "https://leetcode.com/problems/two-sum/description/"
            fake_page.is_closed.return_value = False

            @contextmanager
            def fake_chrome(headless: bool = False, profile_dir: Path | None = None):
                try:
                    yield (MagicMock(), mock_ctx, fake_page)
                finally:
                    mock_ctx.close()

            def fake_submit(page, title_slug, timeout_seconds=75, on_judging=None):
                if callable(on_judging):
                    on_judging("99887766")
                return ExecutionResult(
                    verdict="Accepted",
                    passed=True,
                    runtime_ms="2 ms",
                    memory_mb="7.4 MB",
                    submission_id="99887766",
                    submission_url="https://leetcode.com/submissions/detail/99887766/",
                )

            with (
                patch("src.lock.LOCK_FILE", tmp_path / "autopilot.lock"),
                patch("src.lock.STOP_FLAG_FILE", tmp_path / "stop.flag"),
                patch("src.lock.RESUME_FLAG_FILE", tmp_path / "resume.flag"),
                patch("src.runner.load_settings", return_value=fake_settings),
                patch("src.runner.Database", return_value=test_db),
                patch("src.runner.open_persistent_chrome", side_effect=fake_chrome),
                patch("src.runner.check_login_status", return_value=SessionStatus(logged_in=True, username="alice_c")),
                patch("src.runner.open_problem_page"),
                patch("src.runner.select_c_language", return_value=True),
                patch("src.runner.verify_c_language_selected"),
                patch("src.runner.inject_c_code_into_editor"),
                patch("src.runner.submit_and_wait_verdict", side_effect=fake_submit),
                patch("src.runner.send_windows_notification"),
                patch("src.reporter.REPORTS_DIR", tmp_path),
                patch.object(test_db, "update_attempt", side_effect=tracking_update),
            ):
                res = approve_and_submit_attempt(attempt_id)

            self.assertEqual(res["status"], "submitted")
            self.assertEqual(observed_statuses, ["Submitting", "Judging", "Accepted"])
            updated = test_db.get_attempt(attempt_id)
            assert updated is not None
            self.assertEqual(updated["submission_id"], "99887766")
            self.assertEqual(updated["submission_url"], "https://leetcode.com/submissions/detail/99887766/")
            self.assertEqual(updated["verdict"], "Accepted")
            self.assertEqual(updated["submission_status"], "Accepted")
            self.assertEqual(updated["runtime_ms"], "2 ms")
            self.assertEqual(updated["memory_mb"], "7.4 MB")
            self.assertEqual(updated["c_solution"], c_code)
            # Account 1 solved_count increments; Account 2 stays untouched at 0
            self.assertEqual((test_db.get_account(1) or {})["solved_count"], 1)
            self.assertEqual((test_db.get_account(acct2["id"]) or {})["solved_count"], 0)
            self.assertEqual(mock_ctx.close.call_count, 1)

    def test_submission_safety_guards_block_untested_duplicate_contest_and_blind_retry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_db = Database(db_path=tmp_path / "safety.db", accounts_dir=tmp_path / "accounts")
            acct2 = test_db.create_account("Alt Account", daily_target_count=2)
            run_id = test_db.create_run("2099-04-02", account_id=1)
            code = "int add(int a, int b){ return a + b; }"

            # 1) Sample tests failed -> blocked before opening Chrome
            untested_id = test_db.create_attempt(
                run_id=run_id,
                problem_id="2235",
                title_slug="add-two-integers",
                title="Add Two Integers",
                difficulty="Easy",
                problem_url="https://leetcode.com/problems/add-two-integers/",
                date_selected="2099-04-02",
                c_solution=code,
                verdict="Sample Failed (Wrong Answer)",
                submission_status="Wrong Answer",
                account_id=1,
            )
            test_db.update_attempt(untested_id, sample_test_status="failed")

            # 2) Contest URL -> blocked before opening Chrome
            contest_id = test_db.create_attempt(
                run_id=run_id,
                problem_id="9999",
                title_slug="contest-q1",
                title="Contest Q1",
                difficulty="Easy",
                problem_url="https://leetcode.com/contest/weekly-contest-400/problems/contest-q1/",
                date_selected="2099-04-02",
                c_solution=code,
                verdict="Awaiting Submission Approval",
                submission_status="Awaiting Submission Approval",
                account_id=1,
            )
            test_db.update_attempt(contest_id, sample_test_status="passed")

            # 3) Existing Wrong Answer -> blind retry blocked on Account 1; duplicate hash blocked on Account 1 but allowed on Account 2
            wa_id = test_db.create_attempt(
                run_id=run_id,
                problem_id="1",
                title_slug="two-sum",
                title="Two Sum",
                difficulty="Easy",
                problem_url="https://leetcode.com/problems/two-sum/",
                date_selected="2099-04-02",
                c_solution=code,
                verdict="Wrong Answer",
                submission_status="Wrong Answer",
                account_id=1,
            )
            test_db.update_attempt(wa_id, sample_test_status="passed", submission_id="112233")

            dup_id = test_db.create_attempt(
                run_id=run_id,
                problem_id="1",
                title_slug="two-sum",
                title="Two Sum",
                difficulty="Easy",
                problem_url="https://leetcode.com/problems/two-sum/",
                date_selected="2099-04-02",
                c_solution=code,
                verdict="Awaiting Submission Approval",
                submission_status="Awaiting Submission Approval",
                account_id=1,
            )
            test_db.update_attempt(dup_id, sample_test_status="passed")

            with (
                patch("src.runner.Database", return_value=test_db),
                patch("src.runner.open_persistent_chrome") as mock_chrome,
            ):
                r1 = approve_and_submit_attempt(untested_id)
                r2 = approve_and_submit_attempt(contest_id)
                r3 = approve_and_submit_attempt(wa_id)
                r4 = approve_and_submit_attempt(dup_id)

            mock_chrome.assert_not_called()
            self.assertEqual(r1["status"], "error")
            self.assertIn("before sample tests pass", r1["message"])
            self.assertEqual(r2["status"], "error")
            self.assertIn("Contest submissions", r2["message"])
            self.assertEqual(r3["status"], "error")
            self.assertIn("submission ID", r3["message"])
            self.assertEqual(r4["status"], "error")
            self.assertIn("Identical C solution", r4["message"])

            # Account 2 is isolated and does NOT treat Account 1's hash as duplicate
            is_dup_a2, _ = test_db.has_duplicate_or_existing_submission(
                account_id=acct2["id"],
                title_slug="two-sum",
                code_hash=compute_code_hash(code),
            )
            self.assertFalse(is_dup_a2)

            # Verdict -> submission_status mapping covers all required verdicts
            self.assertEqual(map_verdict_to_submission_status("Accepted"), "Accepted")
            self.assertEqual(map_verdict_to_submission_status("Wrong Answer"), "Wrong Answer")
            self.assertEqual(map_verdict_to_submission_status("Time Limit Exceeded"), "Time Limit Exceeded")
            self.assertEqual(map_verdict_to_submission_status("Runtime Error"), "Runtime Error")
            self.assertEqual(map_verdict_to_submission_status("Compile Error"), "Compilation Error")
            self.assertEqual(map_verdict_to_submission_status("Unknown Error"), "Submission Failed")

            # Contest URL guard inside leetcode_client.submit_and_wait_verdict itself
            contest_page = MagicMock()
            contest_page.url = "https://leetcode.com/contest/biweekly-contest-130/problems/two-sum/"
            with self.assertRaises(ContestRestrictedError):
                submit_and_wait_verdict(contest_page, "two-sum")

    def test_dashboard_review_panel_and_approve_attempt_endpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_db = Database(db_path=tmp_path / "dash_review.db", accounts_dir=tmp_path / "accounts")
            test_db.update_account(1, display_name="Primary Account", leetcode_username="alice_review")
            run_id = test_db.create_run("2099-04-03", account_id=1)
            c_code = "int* twoSum(int* nums, int numsSize, int target, int* returnSize){ *returnSize=0; return NULL; }"

            ready_id = test_db.create_attempt(
                run_id=run_id,
                problem_id="1",
                title_slug="two-sum",
                title="Two Sum",
                difficulty="Easy",
                problem_url="https://leetcode.com/problems/two-sum/",
                date_selected="2099-04-03",
                c_solution=c_code,
                verdict="Awaiting Submission Approval",
                submission_status="Awaiting Submission Approval",
                account_id=1,
            )
            test_db.update_attempt(ready_id, sample_test_status="passed", sample_test_output="Sample OK")

            untested_id = test_db.create_attempt(
                run_id=run_id,
                problem_id="9",
                title_slug="palindrome-number",
                title="Palindrome Number",
                difficulty="Easy",
                problem_url="https://leetcode.com/problems/palindrome-number/",
                date_selected="2099-04-03",
                c_solution=c_code,
                verdict="Sample Failed (Wrong Answer)",
                submission_status="Wrong Answer",
                account_id=1,
            )
            test_db.update_attempt(untested_id, sample_test_status="failed")

            with (
                patch("src.dashboard.Database", return_value=test_db),
                patch("src.lock.LOCK_FILE", tmp_path / "autopilot.lock"),
                patch("src.lock.STOP_FLAG_FILE", tmp_path / "stop.flag"),
                patch("src.dashboard._spawn_cli_action") as mock_spawn,
            ):
                client = TestClient(app)
                html = client.get("/").text
                self.assertIn("Submission Review Panel", html)
                self.assertIn("/approve-submit", html)
                for status_name in SUBMISSION_STATUS_VALUES:
                    self.assertIn(status_name, html)

                state_resp = client.get("/api/state").json()
                self.assertIn("review_attempts", state_resp)
                self.assertEqual(state_resp["review_attempts"][0]["id"], ready_id)
                self.assertEqual(state_resp["review_attempts"][0]["account_username"], "alice_review")

                bad_resp = client.post(f"/api/attempts/{untested_id}/approve-submit")
                self.assertEqual(bad_resp.status_code, 400)

                ok_resp = client.post(f"/api/attempts/{ready_id}/approve-submit")
                self.assertEqual(ok_resp.status_code, 200)
                mock_spawn.assert_called_once_with(["approve-attempt", "--attempt-id", str(ready_id)])

    def test_quality_control_rejects_invalid_and_caps_corrections_at_three(self) -> None:
        self.assertEqual(MAX_CORRECTION_ATTEMPTS, 3)
        self.assertFalse(OFFICIAL_AUTO_SUBMIT_AUTHORIZED)

        starter = "int add(int a, int b) {\n}"
        self.assertFalse(validate_c_solution("int add(int a, int b) {\n}", starter).valid)
        self.assertFalse(validate_c_solution("int add(int a, int b) { /* TODO */ return 0; }", starter).valid)
        self.assertFalse(validate_c_solution("int add(int a, int b) { int x[2 = {0}; return x[0]; }", starter).valid)

        sol_missing_edges = GeneratedSolution(
            c_code="int add(int a, int b) { return a + b; }",
            approach="sum",
            time_complexity="O(1)",
            space_complexity="O(1)",
            edge_cases=[],
            raw_provider="gemini",
            raw_model="gemini-2.5-flash",
        )
        qc_fail_sample = run_quality_control_checks(
            sol_missing_edges,
            starter_code=starter,
            sample_passed=False,
            sample_feedback="Wrong Answer on case 1",
        )
        self.assertFalse(qc_fail_sample.valid)
        self.assertTrue(any("edge cases" in w.lower() for w in qc_fail_sample.warnings))

        settings = Settings(ai_provider="gemini", ai_model="gemini-2.5-flash", gemini_api_key="dummy-key")
        engine = AISolutionEngine(settings)
        bad_payload = '{"approach":"bad","time_complexity":"O(1)","space_complexity":"O(1)","edge_cases":["0"],"c_code":"int add(int a, int b) { /* TODO */ return 0; }"}'
        # 1 initial call + MAX_CORRECTION_ATTEMPTS (3) repair calls = 4 calls, then raises AIProviderError
        with patch("src.ai_engine.invoke_ai_text", return_value=bad_payload) as mock_ai:
            with self.assertRaises(AIProviderError) as ctx:
                engine.generate_c_solution(
                    problem_id="2235",
                    title="Add Two Integers",
                    difficulty="Easy",
                    statement="Return a + b",
                    starter_code=starter,
                    sample_tests="1\n2",
                )
            self.assertEqual(mock_ai.call_count, 1 + MAX_CORRECTION_ATTEMPTS)
            self.assertEqual(engine.last_static_repairs, MAX_CORRECTION_ATTEMPTS)
            self.assertIn("3 correction attempt(s)", str(ctx.exception))

    def test_cli_run_and_dashboard_expose_tos_policy_and_account_stats(self) -> None:
        import src.cli as cli_mod

        fake_summary = MagicMock(status="completed", message="Done", report_path="")
        with (
            patch("src.cli.setup_logging"),
            patch("src.cli.ensure_directories"),
            patch("src.cli.run_account", return_value=fake_summary) as mock_run_acct,
            patch("src.cli.run_all_accounts", return_value={"status": "completed", "message": "Done"}) as mock_run_all,
        ):
            rc = cli_mod.main(["run", "--account-id", "1"])
            self.assertEqual(rc, 0)
            mock_run_acct.assert_called_once_with(1, trigger_source="manual", allow_auto_submit=True)
            rc2 = cli_mod.main(["run-all"])
            self.assertEqual(rc2, 0)
            mock_run_all.assert_called_once_with(trigger_source="manual", allow_auto_submit=True)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            test_db = Database(db_path=tmp_path / "policy_dash.db", accounts_dir=tmp_path / "accounts")
            run_id = test_db.create_run("2099-05-01", account_id=1)
            att_id = test_db.create_attempt(
                run_id=run_id,
                problem_id="1",
                title_slug="two-sum",
                title="Two Sum",
                difficulty="Easy",
                problem_url="https://leetcode.com/problems/two-sum/",
                date_selected="2099-05-01",
                c_solution="int* twoSum(int* nums, int numsSize, int target, int* returnSize){ *returnSize=0; return NULL; }",
                verdict="Wrong Answer",
                submission_status="Wrong Answer",
                account_id=1,
            )
            test_db.update_attempt(att_id, submission_id="778899", runtime_ms="5 ms", memory_mb="8.1 MB", error_details="Expected [0,1]")

            with (
                patch("src.dashboard.Database", return_value=test_db),
                patch("src.lock.LOCK_FILE", tmp_path / "autopilot.lock"),
                patch("src.lock.STOP_FLAG_FILE", tmp_path / "stop.flag"),
            ):
                client = TestClient(app)
                html = client.get("/").text
                self.assertIn("Submission ID", html)
                self.assertIn("Error Details", html)
                self.assertIn("submission-policy-banner", html)

                state_resp = client.get("/api/state").json()
                self.assertFalse(state_resp["settings"]["official_auto_submit_authorized"])
                self.assertEqual(state_resp["settings"]["max_correction_attempts"], 3)
                self.assertTrue(bool(state_resp["settings"]["official_submission_policy_reason"]))
                acct1 = state_resp["accounts"][0]
                self.assertEqual(acct1["wrong_answer_count"], 1)
                self.assertEqual(acct1["total_attempts"], 1)


if __name__ == "__main__":
    unittest.main()
