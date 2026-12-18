"""Comprehensive tests for Master Update: Adaptive Loop, Once-Per-Day Lock, Recovery, DB Migration, Dashboard."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import threading
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ai_engine import AIProviderError
from src.browser import ChallengeBlockedError, SessionStatus, VerificationUnresolvedError
from src.config import MANUAL_VERIFICATION_MSG, Settings
from src.dashboard import app as dashboard_app
from src.db import Database
from src.leetcode_client import (
    ExecutionResult,
    ProblemCandidate,
    ProblemDetails,
    RateLimitError,
    TransientNetworkError,
)
from src.runner import (
    DAILY_EXECUTION_STATES,
    get_automation_state,
    run_account,
    run_all_accounts,
)


def _cand(num: int) -> ProblemCandidate:
    slug = f"prob-{num}"
    return ProblemCandidate(
        problem_id=str(num),
        title_slug=slug,
        title=f"Problem {num}",
        difficulty="Easy",
        ac_rate=75.0,
        problem_url=f"https://leetcode.com/problems/{slug}/description/",
    )


def _details(cand: ProblemCandidate) -> ProblemDetails:
    return ProblemDetails(
        problem_id=cand.problem_id,
        title_slug=cand.title_slug,
        title=cand.title,
        difficulty=cand.difficulty,
        problem_url=cand.problem_url,
        statement_text=f"Solve {cand.title}.",
        c_starter_code="int solve(int x) {\n    return x;\n}",
        sample_tests="1",
    )


_VALID_AI_JSON = (
    '{"approach":"direct","time_complexity":"O(1)","space_complexity":"O(1)",'
    '"edge_cases":[],"c_code":"int solve(int x) {\\n    int result = x * 2;\\n    return result;\\n}"}'
)


class TestMasterUpdate(unittest.TestCase):
    def _base_patches(
        self,
        tmp_path: Path,
        test_db: Database,
        settings: Settings,
        run_date: str = "2099-05-01",
    ):
        mock_ctx = MagicMock()
        fake_page = MagicMock()
        fake_page.url = "https://leetcode.com/problems/prob-1/description/"
        fake_page.is_closed.return_value = False

        @contextmanager
        def fake_chrome(headless: bool = False, profile_dir: Path | None = None):
            try:
                yield (MagicMock(), mock_ctx, fake_page)
            finally:
                mock_ctx.close()

        return fake_page, [
            patch("src.lock.LOCK_FILE", tmp_path / "autopilot.lock"),
            patch("src.lock.STOP_FLAG_FILE", tmp_path / "stop.flag"),
            patch("src.lock.RESUME_FLAG_FILE", tmp_path / "resume.flag"),
            patch("src.runner.load_settings", return_value=settings),
            patch("src.runner.Database", return_value=test_db),
            patch("src.runner.today_date_str", return_value=run_date),
            patch("src.runner.open_persistent_chrome", side_effect=fake_chrome),
            patch("src.runner.check_login_status", return_value=SessionStatus(logged_in=True, username="tester")),
            patch("src.runner.select_c_language", return_value=True),
            patch("src.runner.verify_c_language_selected"),
            patch("src.runner.inject_c_code_into_editor"),
            patch("src.runner.run_sample_tests", return_value=ExecutionResult(verdict="Accepted", passed=True)),
            patch("src.ai_engine.invoke_ai_text", return_value=_VALID_AI_JSON),
            patch("src.runner.send_windows_notification"),
            patch("src.reporter.REPORTS_DIR", tmp_path),
        ]

    # ==========================================================
    # ADAPTIVE PROBLEM-SOLVING LOOP TESTS (1-10)
    # ==========================================================

    def test_adaptive_01_all_problems_accepted_until_target_reached(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = Database(db_path=tmp_path / "m1.db", accounts_dir=tmp_path / "accounts")
            db.update_account(1, daily_target_count=5)
            settings = Settings(ai_provider="openai", openai_api_key="sk-test", daily_target_count=5)
            pool = [_cand(i) for i in range(1, 8)]
            sub_counter = {"n": 0}

            def fake_submit(page, slug, **kwargs):
                sub_counter["n"] += 1
                return ExecutionResult(
                    verdict="Accepted",
                    passed=True,
                    submission_id=f"100{sub_counter['n']}",
                    submission_url=f"https://leetcode.com/submissions/detail/100{sub_counter['n']}/",
                    runtime_ms="1 ms",
                    memory_mb="5.5 MB",
                )

            _, ctxs = self._base_patches(tmp_path, db, settings)
            with (
                ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4], ctxs[5], ctxs[6],
                ctxs[7], ctxs[8], ctxs[9], ctxs[10], ctxs[11], ctxs[12], ctxs[13], ctxs[14],
                patch("src.runner.fetch_unsolved_candidates", side_effect=lambda pg, excluded_slugs, difficulty_targets, **k: [c for c in pool if c.title_slug not in excluded_slugs]),
                patch("src.runner.open_and_read_problem", side_effect=lambda pg, c: _details(c)),
                patch("src.runner.submit_and_wait_verdict", side_effect=fake_submit),
            ):
                summary = run_account(1, trigger_source="manual", allow_auto_submit=True)

            self.assertEqual(summary.status, "completed")
            self.assertEqual(summary.accepted, 5)
            self.assertEqual(summary.attempted, 5)
            dlog = db.get_daily_execution(1, "2099-05-01")
            assert dlog is not None
            self.assertEqual(dlog["status"], "TARGET_COMPLETED")
            self.assertEqual(dlog["accepted_count"], 5)

    def test_adaptive_02_wrong_answer_followed_by_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = Database(db_path=tmp_path / "m2.db", accounts_dir=tmp_path / "accounts")
            db.update_account(1, daily_target_count=1)
            settings = Settings(ai_provider="openai", openai_api_key="sk-test", daily_target_count=1)
            pool = [_cand(1), _cand(2)]
            verdicts = iter([
                ExecutionResult(verdict="Wrong Answer", passed=False, submission_id="201", error_details="Expected 4"),
                ExecutionResult(verdict="Accepted", passed=True, submission_id="202", runtime_ms="2 ms", memory_mb="6.0 MB"),
            ])

            _, ctxs = self._base_patches(tmp_path, db, settings)
            with (
                ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4], ctxs[5], ctxs[6],
                ctxs[7], ctxs[8], ctxs[9], ctxs[10], ctxs[11], ctxs[12], ctxs[13], ctxs[14],
                patch("src.runner.fetch_unsolved_candidates", side_effect=lambda pg, excluded_slugs, difficulty_targets, **k: [c for c in pool if c.title_slug not in excluded_slugs]),
                patch("src.runner.open_and_read_problem", side_effect=lambda pg, c: _details(c)),
                patch("src.runner.submit_and_wait_verdict", side_effect=lambda pg, slug, **k: next(verdicts)),
            ):
                summary = run_account(1, trigger_source="manual", allow_auto_submit=True)

            self.assertEqual(summary.status, "completed")
            self.assertEqual(summary.accepted, 1)
            self.assertEqual(summary.attempted, 2)
            dlog = db.get_daily_execution(1, "2099-05-01")
            assert dlog is not None
            self.assertEqual(dlog["status"], "TARGET_COMPLETED")
            self.assertEqual(dlog["accepted_count"], 1)

    def test_adaptive_03_compilation_error_followed_by_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = Database(db_path=tmp_path / "m3.db", accounts_dir=tmp_path / "accounts")
            db.update_account(1, daily_target_count=1)
            settings = Settings(ai_provider="openai", openai_api_key="sk-test", daily_target_count=1)
            pool = [_cand(1), _cand(2)]
            verdicts = iter([
                ExecutionResult(verdict="Compile Error", passed=False, submission_id="301", error_details="syntax error"),
                ExecutionResult(verdict="Accepted", passed=True, submission_id="302"),
            ])

            _, ctxs = self._base_patches(tmp_path, db, settings)
            with (
                ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4], ctxs[5], ctxs[6],
                ctxs[7], ctxs[8], ctxs[9], ctxs[10], ctxs[11], ctxs[12], ctxs[13], ctxs[14],
                patch("src.runner.fetch_unsolved_candidates", side_effect=lambda pg, excluded_slugs, difficulty_targets, **k: [c for c in pool if c.title_slug not in excluded_slugs]),
                patch("src.runner.open_and_read_problem", side_effect=lambda pg, c: _details(c)),
                patch("src.runner.submit_and_wait_verdict", side_effect=lambda pg, slug, **k: next(verdicts)),
            ):
                summary = run_account(1, trigger_source="manual", allow_auto_submit=True)

            self.assertEqual(summary.accepted, 1)
            self.assertEqual(summary.attempted, 2)

    def test_adaptive_04_runtime_error_followed_by_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = Database(db_path=tmp_path / "m4.db", accounts_dir=tmp_path / "accounts")
            db.update_account(1, daily_target_count=1)
            settings = Settings(ai_provider="openai", openai_api_key="sk-test", daily_target_count=1)
            pool = [_cand(1), _cand(2)]
            verdicts = iter([
                ExecutionResult(verdict="Runtime Error", passed=False, submission_id="401", error_details="SIGSEGV"),
                ExecutionResult(verdict="Accepted", passed=True, submission_id="402"),
            ])

            _, ctxs = self._base_patches(tmp_path, db, settings)
            with (
                ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4], ctxs[5], ctxs[6],
                ctxs[7], ctxs[8], ctxs[9], ctxs[10], ctxs[11], ctxs[12], ctxs[13], ctxs[14],
                patch("src.runner.fetch_unsolved_candidates", side_effect=lambda pg, excluded_slugs, difficulty_targets, **k: [c for c in pool if c.title_slug not in excluded_slugs]),
                patch("src.runner.open_and_read_problem", side_effect=lambda pg, c: _details(c)),
                patch("src.runner.submit_and_wait_verdict", side_effect=lambda pg, slug, **k: next(verdicts)),
            ):
                summary = run_account(1, trigger_source="manual", allow_auto_submit=True)

            self.assertEqual(summary.accepted, 1)
            self.assertEqual(summary.attempted, 2)

    def test_adaptive_05_multiple_consecutive_failures_then_target_reached(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = Database(db_path=tmp_path / "m5.db", accounts_dir=tmp_path / "accounts")
            db.update_account(1, daily_target_count=2)
            settings = Settings(
                ai_provider="openai",
                openai_api_key="sk-test",
                daily_target_count=2,
                max_attempts_per_daily_run=15,
            )
            pool = [_cand(i) for i in range(1, 10)]
            verdicts = iter([
                ExecutionResult(verdict="Wrong Answer", passed=False, submission_id="501"),
                ExecutionResult(verdict="Time Limit Exceeded", passed=False, submission_id="502"),
                ExecutionResult(verdict="Runtime Error", passed=False, submission_id="503"),
                ExecutionResult(verdict="Accepted", passed=True, submission_id="504"),
                ExecutionResult(verdict="Compile Error", passed=False, submission_id="505"),
                ExecutionResult(verdict="Accepted", passed=True, submission_id="506"),
            ])

            _, ctxs = self._base_patches(tmp_path, db, settings)
            with (
                ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4], ctxs[5], ctxs[6],
                ctxs[7], ctxs[8], ctxs[9], ctxs[10], ctxs[11], ctxs[12], ctxs[13], ctxs[14],
                patch("src.runner.fetch_unsolved_candidates", side_effect=lambda pg, excluded_slugs, difficulty_targets, **k: [c for c in pool if c.title_slug not in excluded_slugs]),
                patch("src.runner.open_and_read_problem", side_effect=lambda pg, c: _details(c)),
                patch("src.runner.submit_and_wait_verdict", side_effect=lambda pg, slug, **k: next(verdicts)),
            ):
                summary = run_account(1, trigger_source="manual", allow_auto_submit=True)

            self.assertEqual(summary.status, "completed")
            self.assertEqual(summary.accepted, 2)
            self.assertEqual(summary.attempted, 6)

    def test_adaptive_06_duplicate_problem_prevention_within_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = Database(db_path=tmp_path / "m6.db", accounts_dir=tmp_path / "accounts")
            db.update_account(1, daily_target_count=2, allow_retries=True)
            settings = Settings(ai_provider="openai", openai_api_key="sk-test", daily_target_count=2)
            seen_opened: list[str] = []

            def fake_fetch(pg, excluded_slugs, difficulty_targets, **k):
                # Intentionally return prob-1 repeatedly to verify runner filters failed/seen slugs!
                return [_cand(1), _cand(2), _cand(3)]

            def fake_read(pg, c):
                seen_opened.append(c.title_slug)
                return _details(c)

            verdicts = iter([
                ExecutionResult(verdict="Wrong Answer", passed=False, submission_id="601"),
                ExecutionResult(verdict="Accepted", passed=True, submission_id="602"),
                ExecutionResult(verdict="Accepted", passed=True, submission_id="603"),
            ])

            _, ctxs = self._base_patches(tmp_path, db, settings)
            with (
                ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4], ctxs[5], ctxs[6],
                ctxs[7], ctxs[8], ctxs[9], ctxs[10], ctxs[11], ctxs[12], ctxs[13], ctxs[14],
                patch("src.runner.fetch_unsolved_candidates", side_effect=fake_fetch),
                patch("src.runner.open_and_read_problem", side_effect=fake_read),
                patch("src.runner.submit_and_wait_verdict", side_effect=lambda pg, slug, **k: next(verdicts)),
            ):
                summary = run_account(1, trigger_source="manual", allow_auto_submit=True)

            self.assertEqual(seen_opened, ["prob-1", "prob-2", "prob-3"])
            self.assertEqual(len(seen_opened), len(set(seen_opened)))
            self.assertEqual(summary.accepted, 2)

    def test_adaptive_07_already_accepted_problem_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = Database(db_path=tmp_path / "m7.db", accounts_dir=tmp_path / "accounts")
            db.update_account(1, daily_target_count=1)
            rid = db.create_run("2099-04-30", trigger_source="manual", target_count=1, account_id=1)
            db.create_attempt(
                run_id=rid,
                problem_id="1",
                title_slug="prob-1",
                title="Problem 1",
                difficulty="Easy",
                problem_url="https://leetcode.com/problems/prob-1/description/",
                date_selected="2099-04-30",
                verdict="Accepted",
                submission_status="Accepted",
                account_id=1,
            )
            settings = Settings(ai_provider="openai", openai_api_key="sk-test", daily_target_count=1)
            captured_excluded: list[set[str]] = []

            def fake_fetch(pg, excluded_slugs, difficulty_targets, **k):
                captured_excluded.append(set(excluded_slugs))
                return [c for c in [_cand(1), _cand(2)] if c.title_slug not in excluded_slugs]

            _, ctxs = self._base_patches(tmp_path, db, settings)
            with (
                ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4], ctxs[5], ctxs[6],
                ctxs[7], ctxs[8], ctxs[9], ctxs[10], ctxs[11], ctxs[12], ctxs[13], ctxs[14],
                patch("src.runner.fetch_unsolved_candidates", side_effect=fake_fetch),
                patch("src.runner.open_and_read_problem", side_effect=lambda pg, c: _details(c)),
                patch("src.runner.submit_and_wait_verdict", return_value=ExecutionResult(verdict="Accepted", passed=True, submission_id="701")),
            ):
                summary = run_account(1, trigger_source="manual", allow_auto_submit=True)

            self.assertIn("prob-1", captured_excluded[0])
            self.assertEqual(summary.accepted, 1)
            latest = db.get_today_latest_per_problem("2099-05-01", account_id=1)
            self.assertEqual([r["title_slug"] for r in latest], ["prob-2"])

    def test_adaptive_08_problem_pool_exhausted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = Database(db_path=tmp_path / "m8.db", accounts_dir=tmp_path / "accounts")
            db.update_account(1, daily_target_count=5)
            settings = Settings(ai_provider="openai", openai_api_key="sk-test", daily_target_count=5)
            pool = [_cand(1), _cand(2)]

            _, ctxs = self._base_patches(tmp_path, db, settings)
            with (
                ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4], ctxs[5], ctxs[6],
                ctxs[7], ctxs[8], ctxs[9], ctxs[10], ctxs[11], ctxs[12], ctxs[13], ctxs[14],
                patch("src.runner.fetch_unsolved_candidates", side_effect=lambda pg, excluded_slugs, difficulty_targets, **k: [c for c in pool if c.title_slug not in excluded_slugs]),
                patch("src.runner.open_and_read_problem", side_effect=lambda pg, c: _details(c)),
                patch("src.runner.submit_and_wait_verdict", side_effect=[
                    ExecutionResult(verdict="Accepted", passed=True, submission_id="801"),
                    ExecutionResult(verdict="Accepted", passed=True, submission_id="802"),
                ]),
            ):
                summary = run_account(1, trigger_source="manual", allow_auto_submit=True)

            self.assertEqual(summary.status, "problem_pool_exhausted")
            self.assertEqual(summary.accepted, 2)
            self.assertIn("3 remaining", summary.message)
            dlog = db.get_daily_execution(1, "2099-05-01")
            assert dlog is not None
            self.assertEqual(dlog["status"], "PROBLEM_POOL_EXHAUSTED")

    def test_adaptive_09_maximum_attempt_limit_and_consecutive_gen_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Case A: max_attempts_per_daily_run = 3
            db = Database(db_path=tmp_path / "m9a.db", accounts_dir=tmp_path / "accounts")
            db.update_account(1, daily_target_count=5)
            settings = Settings(
                ai_provider="openai",
                openai_api_key="sk-test",
                daily_target_count=5,
                max_attempts_per_daily_run=3,
            )
            pool = [_cand(i) for i in range(1, 10)]

            _, ctxs = self._base_patches(tmp_path, db, settings)
            with (
                ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4], ctxs[5], ctxs[6],
                ctxs[7], ctxs[8], ctxs[9], ctxs[10], ctxs[11], ctxs[12], ctxs[13], ctxs[14],
                patch("src.runner.fetch_unsolved_candidates", side_effect=lambda pg, excluded_slugs, difficulty_targets, **k: [c for c in pool if c.title_slug not in excluded_slugs]),
                patch("src.runner.open_and_read_problem", side_effect=lambda pg, c: _details(c)),
                patch("src.runner.submit_and_wait_verdict", return_value=ExecutionResult(verdict="Wrong Answer", passed=False, submission_id="901")),
            ):
                s_limit = run_account(1, trigger_source="manual", allow_auto_submit=True)

            self.assertEqual(s_limit.status, "max_attempts_reached")
            self.assertEqual(s_limit.attempted, 3)

            # Case B: max_consecutive_gen_failures = 2
            db2 = Database(db_path=tmp_path / "m9b.db", accounts_dir=tmp_path / "accounts")
            db2.update_account(1, daily_target_count=5)
            settings2 = Settings(
                ai_provider="openai",
                openai_api_key="sk-test",
                daily_target_count=5,
                max_consecutive_gen_failures=2,
            )
            _, ctxs2 = self._base_patches(tmp_path, db2, settings2)
            with (
                ctxs2[0], ctxs2[1], ctxs2[2], ctxs2[3], ctxs2[4], ctxs2[5], ctxs2[6],
                ctxs2[7], ctxs2[8], ctxs2[9], ctxs2[10], ctxs2[11], ctxs2[12], ctxs2[13], ctxs2[14],
                patch("src.runner.fetch_unsolved_candidates", side_effect=lambda pg, excluded_slugs, difficulty_targets, **k: [c for c in pool if c.title_slug not in excluded_slugs]),
                patch("src.runner.open_and_read_problem", side_effect=lambda pg, c: _details(c)),
                patch("src.ai_engine.AISolutionEngine.generate_c_solution", side_effect=AIProviderError("Upstream AI error")),
            ):
                s_gen = run_account(1, trigger_source="manual", allow_auto_submit=True)

            self.assertEqual(s_gen.status, "generation_failures_limit")
            self.assertEqual(s_gen.attempted, 2)

    def test_adaptive_10_captcha_interruption_sets_paused_and_unresolved_stops_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = Database(db_path=tmp_path / "m10.db", accounts_dir=tmp_path / "accounts")
            db.update_account(1, daily_target_count=2)
            settings = Settings(ai_provider="openai", openai_api_key="sk-test", daily_target_count=2)
            pool = [_cand(1), _cand(2)]
            seen_daily_statuses: list[str] = []

            def fake_wait(pg, *, db, reason, on_pause_update=None, **kwargs):
                if callable(on_pause_update):
                    on_pause_update("awaiting_manual_verification", MANUAL_VERIFICATION_MSG, reason)
                row = db.get_daily_execution(1, "2099-05-01")
                if row:
                    seen_daily_statuses.append(row["status"])
                raise VerificationUnresolvedError("User closed without solving CAPTCHA")

            _, ctxs = self._base_patches(tmp_path, db, settings)
            with (
                ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4], ctxs[5], ctxs[6],
                ctxs[7], ctxs[8], ctxs[9], ctxs[10], ctxs[11], ctxs[12], ctxs[13], ctxs[14],
                patch("src.runner.fetch_unsolved_candidates", side_effect=lambda pg, excluded_slugs, difficulty_targets, **k: [c for c in pool if c.title_slug not in excluded_slugs]),
                patch("src.runner.open_and_read_problem", side_effect=lambda pg, c: _details(c)),
                patch("src.runner.submit_and_wait_verdict", side_effect=ChallengeBlockedError("reCAPTCHA")),
                patch("src.runner.wait_for_manual_verification", side_effect=fake_wait),
            ):
                summary = run_account(1, trigger_source="manual", allow_auto_submit=True)

            self.assertEqual(seen_daily_statuses, ["PAUSED_FOR_CAPTCHA"])
            self.assertEqual(summary.status, "verification_unresolved")
            dlog = db.get_daily_execution(1, "2099-05-01")
            assert dlog is not None
            self.assertEqual(dlog["status"], "PAUSED_FOR_CAPTCHA")
            self.assertEqual(dlog["accepted_count"], 0)

    # ==========================================================
    # SCHEDULER & ONCE-PER-DAY EXECUTION LOCK TESTS (1-8)
    # ==========================================================

    def test_scheduler_01_02_03_04_05_logon_once_per_day_and_next_day(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = Database(db_path=tmp_path / "s1.db", accounts_dir=tmp_path / "accounts")
            db.update_account(1, daily_target_count=1)
            settings = Settings(ai_provider="openai", openai_api_key="sk-test", daily_target_count=1)
            pool = [_cand(1), _cand(2), _cand(3)]
            chrome_opens = {"count": 0}

            @contextmanager
            def counting_chrome(headless: bool = False, profile_dir: Path | None = None):
                chrome_opens["count"] += 1
                fake_page = MagicMock()
                fake_page.url = "https://leetcode.com/problems/prob-1/description/"
                yield (MagicMock(), MagicMock(), fake_page)

            current_day = {"d": "2099-06-01"}

            def fake_submit(pg, slug, **k):
                return ExecutionResult(verdict="Accepted", passed=True, submission_id=f"s-{slug}")

            # 1) Missed 5:30 PM -> First logon at 7:00 PM executes today cleanly
            _, ctxs = self._base_patches(tmp_path, db, settings, run_date="2099-06-01")
            with (
                ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4],
                patch("src.runner.today_date_str", side_effect=lambda *a, **k: current_day["d"]),
                patch("src.runner.open_persistent_chrome", side_effect=counting_chrome),
                ctxs[7], ctxs[8], ctxs[9], ctxs[10], ctxs[11], ctxs[12], ctxs[13], ctxs[14],
                patch("src.runner.fetch_unsolved_candidates", side_effect=lambda pg, excluded_slugs, difficulty_targets, **k: [c for c in pool if c.title_slug not in excluded_slugs]),
                patch("src.runner.open_and_read_problem", side_effect=lambda pg, c: _details(c)),
                patch("src.runner.submit_and_wait_verdict", side_effect=fake_submit),
            ):
                s1 = run_account(1, trigger_source="logon", allow_auto_submit=True)
                self.assertEqual(s1.status, "completed")
                self.assertEqual(s1.accepted, 1)
                self.assertEqual(chrome_opens["count"], 1)

                # 2) Second through fifth logins on same calendar day MUST NOT run Chrome again!
                for login_n in range(2, 6):
                    s_repeat = run_account(1, trigger_source="logon", allow_auto_submit=True)
                    self.assertIn(s_repeat.status, ("completed", "skipped_already_executed"))
                self.assertEqual(chrome_opens["count"], 1)

                # Even if an earlier automatic run ended in EXHAUSTED/FAILED (accepted < target),
                # a later logon on the SAME calendar day won't repeat
                current_day["d"] = "2099-06-03"
                db.claim_daily_execution(1, "2099-06-03", 2, trigger_source="scheduled")
                db.update_daily_execution(1, "2099-06-03", status="PROBLEM_POOL_EXHAUSTED", owner_pid=0)
                s_retry_logon = run_account(1, trigger_source="logon", allow_auto_submit=True)
                self.assertEqual(s_retry_logon.status, "skipped_already_executed")
                self.assertEqual(chrome_opens["count"], 1)

                # 3) Next calendar day permits a brand-new execution
                current_day["d"] = "2099-06-04"
                s_next = run_account(1, trigger_source="logon", allow_auto_submit=True)
                self.assertEqual(s_next.status, "completed")
                self.assertEqual(s_next.accepted, 1)
                self.assertEqual(chrome_opens["count"], 2)

    def test_scheduler_06_daily_and_logon_trigger_race_atomic_winner(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = Database(db_path=tmp_path / "race.db", accounts_dir=tmp_path / "accounts")
            results: list[tuple[bool, str]] = []
            lock = threading.Lock()
            barrier = threading.Barrier(2)

            def racer(source: str) -> None:
                barrier.wait()
                ok, _row, reason = db.claim_daily_execution(
                    1, "2099-06-10", 5, trigger_source=source
                )
                with lock:
                    results.append((ok, reason))

            t1 = threading.Thread(target=racer, args=("scheduled",))
            t2 = threading.Thread(target=racer, args=("logon",))
            t1.start()
            t2.start()
            t1.join()
            t2.join()

            winners = [r for r in results if r[0]]
            losers = [r for r in results if not r[0]]
            self.assertEqual(len(winners), 1)
            self.assertEqual(winners[0][1], "started")
            self.assertEqual(len(losers), 1)
            self.assertEqual(losers[0][1], "already_running")

    def test_scheduler_07_interrupted_execution_recovered_safely_without_duplicate_submit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = Database(db_path=tmp_path / "recover.db", accounts_dir=tmp_path / "accounts")
            db.update_account(1, daily_target_count=3)
            run_date = "2099-06-15"

            # Crash occurred after: prob-1 Accepted, prob-2 submitted id='777' mid-judging, 1 more needed
            ok, _, _ = db.claim_daily_execution(1, run_date, 3, trigger_source="scheduled", owner_pid=999999)
            self.assertTrue(ok)
            old_run = db.create_run(run_date, trigger_source="scheduled", target_count=3, account_id=1)
            att1 = db.create_attempt(
                run_id=old_run,
                problem_id="1",
                title_slug="prob-1",
                title="Problem 1",
                difficulty="Easy",
                problem_url="https://leetcode.com/problems/prob-1/description/",
                date_selected=run_date,
                verdict="Accepted",
                submission_status="Accepted",
                account_id=1,
            )
            db.update_attempt(att1, submission_id="111")
            att2 = db.create_attempt(
                run_id=old_run,
                problem_id="2",
                title_slug="prob-2",
                title="Problem 2",
                difficulty="Easy",
                problem_url="https://leetcode.com/problems/prob-2/description/",
                date_selected=run_date,
                verdict="Judging",
                submission_status="SUBMITTED",
                account_id=1,
            )
            db.update_attempt(att2, submission_id="777")
            # Mark stale on restart -> daily_execution_log transitions to INTERRUPTED
            db.mark_stale_running_runs()
            self.assertEqual(db.get_daily_execution(1, run_date)["status"], "INTERRUPTED")

            settings = Settings(ai_provider="openai", openai_api_key="sk-test", daily_target_count=3)
            pool = [_cand(1), _cand(2), _cand(3), _cand(4)]
            submitted_slugs: list[str] = []

            def fake_submit(pg, slug, **k):
                submitted_slugs.append(slug)
                return ExecutionResult(verdict="Accepted", passed=True, submission_id=f"new-{slug}")

            _, ctxs = self._base_patches(tmp_path, db, settings, run_date=run_date)
            with (
                ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4], ctxs[5], ctxs[6],
                ctxs[7], ctxs[8], ctxs[9], ctxs[10], ctxs[11], ctxs[12], ctxs[13], ctxs[14],
                patch(
                    "src.runner.check_existing_submission_verdict",
                    return_value=ExecutionResult(verdict="Accepted", passed=True, submission_id="777", runtime_ms="3 ms", memory_mb="6.1 MB"),
                ) as mock_reconcile,
                patch("src.runner.fetch_unsolved_candidates", side_effect=lambda pg, excluded_slugs, difficulty_targets, **k: [c for c in pool if c.title_slug not in excluded_slugs]),
                patch("src.runner.open_and_read_problem", side_effect=lambda pg, c: _details(c)),
                patch("src.runner.submit_and_wait_verdict", side_effect=fake_submit),
            ):
                res = run_account(1, trigger_source="logon", allow_auto_submit=True)

            mock_reconcile.assert_called_once()
            # Reconciled prob-2 (777) -> Accepted; MUST NOT re-submit prob-1 or prob-2! Only submits prob-3!
            self.assertEqual(submitted_slugs, ["prob-3"])
            self.assertEqual(res.status, "completed")
            self.assertEqual(res.accepted, 3)
            self.assertEqual(db.get_attempt(att2)["verdict"], "Accepted")
            self.assertEqual(db.get_daily_execution(1, run_date)["status"], "TARGET_COMPLETED")

    def test_scheduler_08_multiple_accounts_remain_isolated_in_daily_lock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = Database(db_path=tmp_path / "iso.db", accounts_dir=tmp_path / "accounts")
            db.update_account(1, display_name="UserA", daily_target_count=1)
            acct2 = db.create_account("UserB", daily_target_count=2)
            aid2 = int(acct2["id"])
            settings = Settings(ai_provider="openai", openai_api_key="sk-test", daily_target_count=2)
            pool = [_cand(1), _cand(2), _cand(3)]

            def fake_chrome(headless: bool = False, profile_dir: Path | None = None):
                @contextmanager
                def _cm():
                    fake_page = MagicMock()
                    fake_page.url = "https://leetcode.com/problems/prob-1/description/"
                    yield (MagicMock(), MagicMock(), fake_page)
                return _cm()

            with (
                patch("src.lock.LOCK_FILE", tmp_path / "autopilot.lock"),
                patch("src.lock.STOP_FLAG_FILE", tmp_path / "stop.flag"),
                patch("src.lock.RESUME_FLAG_FILE", tmp_path / "resume.flag"),
                patch("src.runner.load_settings", return_value=settings),
                patch("src.runner.Database", return_value=db),
                patch("src.runner.today_date_str", return_value="2099-06-20"),
                patch("src.runner.open_persistent_chrome", side_effect=fake_chrome),
                patch("src.runner.check_login_status", return_value=SessionStatus(logged_in=True, username="u")),
                patch("src.runner.fetch_unsolved_candidates", side_effect=lambda pg, excluded_slugs, difficulty_targets, **k: [c for c in pool if c.title_slug not in excluded_slugs]),
                patch("src.runner.open_and_read_problem", side_effect=lambda pg, c: _details(c)),
                patch("src.ai_engine.invoke_ai_text", return_value=_VALID_AI_JSON),
                patch("src.runner.select_c_language", return_value=True),
                patch("src.runner.verify_c_language_selected"),
                patch("src.runner.inject_c_code_into_editor"),
                patch("src.runner.run_sample_tests", return_value=ExecutionResult(verdict="Accepted", passed=True)),
                patch("src.runner.submit_and_wait_verdict", side_effect=[
                    ExecutionResult(verdict="Accepted", passed=True, submission_id="a1-1"),
                    ExecutionResult(verdict="Accepted", passed=True, submission_id="a2-1"),
                    ExecutionResult(verdict="Accepted", passed=True, submission_id="a2-2"),
                ]),
                patch("src.runner.send_windows_notification"),
                patch("src.reporter.REPORTS_DIR", tmp_path),
            ):
                res = run_all_accounts(trigger_source="logon", allow_auto_submit=True)

            self.assertEqual(res["status"], "completed")
            d1 = db.get_daily_execution(1, "2099-06-20")
            d2 = db.get_daily_execution(aid2, "2099-06-20")
            assert d1 is not None and d2 is not None
            self.assertEqual(d1["accepted_count"], 1)
            self.assertEqual(d1["status"], "TARGET_COMPLETED")
            self.assertEqual(d2["accepted_count"], 2)
            self.assertEqual(d2["status"], "TARGET_COMPLETED")

    # ==========================================================
    # DATABASE PERSISTENCE & DASHBOARD & RESILIENCE TESTS
    # ==========================================================

    def test_db_01_02_daily_records_persist_and_never_count_non_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_file = tmp_path / "persist.db"
            acc_dir = tmp_path / "accounts"
            db1 = Database(db_path=db_file, accounts_dir=acc_dir)
            db1.update_account(1, daily_target_count=3)
            r1 = db1.create_run("2099-07-01", target_count=3, account_id=1)

            for slug, verd, sub_st in [
                ("p1", "Generated", "Generating"),
                ("p2", "Sample Tests Passed", "Sample Tests Passed"),
                ("p3", "Awaiting Submission Approval", "Awaiting Submission Approval"),
                ("p4", "Wrong Answer", "Wrong Answer"),
                ("p5", "Accepted", "Accepted"),
                ("p5", "Accepted", "Accepted"),  # duplicate slug must count once!
            ]:
                db1.create_attempt(
                    run_id=r1,
                    problem_id=slug,
                    title_slug=slug,
                    title=slug,
                    difficulty="Easy",
                    problem_url=f"https://leetcode.com/problems/{slug}/description/",
                    date_selected="2099-07-01",
                    verdict=verd,
                    submission_status=sub_st,
                    account_id=1,
                )
            synced = db1.sync_daily_execution_counts(1, "2099-07-01")
            self.assertEqual(synced["accepted_count"], 1)
            self.assertNotEqual(synced["status"], "TARGET_COMPLETED")

            # Reopen fresh Database -> persists cleanly
            db2 = Database(db_path=db_file, accounts_dir=acc_dir)
            loaded = db2.get_daily_execution(1, "2099-07-01")
            assert loaded is not None
            self.assertEqual(loaded["accepted_count"], 1)
            self.assertGreaterEqual(len(db2.get_schema_migrations()), 2)

    def test_db_03_migration_preserves_existing_production_like_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_file = tmp_path / "legacy_pre_master.db"
            conn = sqlite3.connect(db_file)
            conn.executescript(
                """
                CREATE TABLE accounts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    display_name TEXT NOT NULL,
                    leetcode_username TEXT NOT NULL DEFAULT '',
                    profile_dir TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    is_default INTEGER NOT NULL DEFAULT 0,
                    daily_target_count INTEGER NOT NULL DEFAULT 5,
                    difficulty_mode TEXT NOT NULL DEFAULT 'progressive',
                    allow_retries INTEGER NOT NULL DEFAULT 0,
                    max_sample_fix_attempts INTEGER NOT NULL DEFAULT 1,
                    execution_mode TEXT NOT NULL DEFAULT 'generate_and_test',
                    session_status TEXT NOT NULL DEFAULT 'unknown',
                    session_message TEXT DEFAULT '',
                    last_run_at TEXT DEFAULT '',
                    last_run_status TEXT DEFAULT '',
                    last_error TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    account_id INTEGER,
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
                    account_id INTEGER,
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
                    submission_status TEXT NOT NULL DEFAULT 'Pending',
                    code_hash TEXT DEFAULT '',
                    verdict TEXT NOT NULL DEFAULT 'Pending',
                    runtime_ms TEXT DEFAULT '',
                    memory_mb TEXT DEFAULT '',
                    error_details TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE app_state (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL);
                INSERT INTO accounts VALUES (5, 'kamal', 'kamalkant090807', 'p5', 1, 1, 3, 'progressive', 0, 1, 'generate_and_test', 'logged_in', 'ok', '', '', '', '2026-01-01', '2026-01-01');
                INSERT INTO runs VALUES (10, 5, '2026-01-01', '2026-01-01T10:00:00', '2026-01-01T10:05:00', 'completed', 'manual', 3, 1, 1, 'ok', '', '');
                INSERT INTO problem_attempts (id, account_id, run_id, problem_id, title_slug, title, difficulty, problem_url, date_selected, verdict, submission_status, created_at, updated_at)
                VALUES (42, 5, 10, '1', 'two-sum', 'Two Sum', 'Easy', 'u', '2026-01-01', 'Accepted', 'Accepted', '2026-01-01', '2026-01-01');
                """
            )
            conn.commit()
            conn.close()

            migrated_db = Database(db_path=db_file, accounts_dir=tmp_path / "accounts")
            acct = migrated_db.get_account(5)
            assert acct is not None
            self.assertEqual(acct["display_name"], "kamal")
            self.assertEqual(acct["leetcode_username"], "kamalkant090807")
            att = migrated_db.get_attempt(42)
            assert att is not None
            self.assertEqual(att["verdict"], "Accepted")
            self.assertEqual([m["version"] for m in migrated_db.get_schema_migrations()], [1, 2])

    def test_db_04_dashboard_daily_status_and_network_backoff_rate_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = Database(db_path=tmp_path / "dash.db", accounts_dir=tmp_path / "accounts")
            db.update_account(1, daily_target_count=5)
            db.claim_daily_execution(1, "2099-08-01", 5, trigger_source="logon")
            db.update_daily_execution(1, "2099-08-01", status="PROBLEM_POOL_EXHAUSTED", accepted_count=2, last_problem_id="12")
            settings = Settings(ai_provider="openai", openai_api_key="sk-test", daily_target_count=5)

            with (
                patch("src.lock.LOCK_FILE", tmp_path / "autopilot.lock"),
                patch("src.dashboard.Database", return_value=db),
                patch("src.dashboard.load_settings", return_value=settings),
                patch("src.dashboard.today_date_str", return_value="2099-08-01"),
            ):
                client = TestClient(dashboard_app)
                html = client.get("/").text
                self.assertIn("Daily Automation Status", html)
                self.assertIn("daily-automation-card", html)
                for st in DAILY_EXECUTION_STATES:
                    self.assertIn(st, html)

                state = client.get("/api/state").json()
                ds = state["daily_execution"]
                self.assertEqual(ds["local_execution_date"], "2099-08-01")
                self.assertEqual(ds["daily_target"], 5)
                self.assertEqual(ds["automation_state"], "PROBLEM_POOL_EXHAUSTED")
                self.assertEqual(ds["next_eligible_date"], "2099-08-02")

            # Verify transient network retry + rate limit stop cleanly
            settings_net = Settings(
                ai_provider="openai",
                openai_api_key="sk-test",
                daily_target_count=1,
                max_network_retries=2,
            )
            calls = {"n": 0}

            def flaky_login(pg, navigate_home=True):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise TransientNetworkError("Temporary 503")
                return SessionStatus(logged_in=True, username="tester")

            _, ctxs = self._base_patches(tmp_path, db, settings_net, run_date="2099-08-02")
            with (
                ctxs[0], ctxs[1], ctxs[2], ctxs[3], ctxs[4], ctxs[5], ctxs[6],
                patch("src.runner.time.sleep") as mock_sleep,
                patch("src.runner.check_login_status", side_effect=flaky_login),
                patch("src.runner.fetch_unsolved_candidates", side_effect=RateLimitError("HTTP 429")),
            ):
                rate_summary = run_account(1, trigger_source="manual", allow_auto_submit=True)

            mock_sleep.assert_called_once()
            self.assertEqual(calls["n"], 2)
            self.assertEqual(rate_summary.status, "rate_limited")


if __name__ == "__main__":
    unittest.main()
