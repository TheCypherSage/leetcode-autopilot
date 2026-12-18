"""SQLite storage and backward-compatible multi-account migrations for LeetCode Autopilot."""

from __future__ import annotations

import ctypes
import hashlib
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterator

from src.config import ACCOUNTS_DIR, BROWSER_PROFILE_DIR, DB_PATH, ensure_directories, now_in_app_tz


def _utc_or_app_iso(tz_name: str = "Asia/Kolkata") -> str:
    return now_in_app_tz(tz_name).isoformat(timespec="seconds")


def compute_code_hash(c_code: str) -> str:
    """Compute stable SHA-256 digest for duplicate-submission prevention."""
    normalized = "\n".join(line.rstrip() for line in (c_code or "").strip().splitlines())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest() if normalized else ""


class Database:
    """Thread-safe SQLite wrapper with multi-account isolation and safe migrations."""

    def __init__(self, db_path: Path | None = None, accounts_dir: Path | None = None) -> None:
        ensure_directories()
        self.db_path = db_path or DB_PATH
        self.accounts_dir = accounts_dir or ACCOUNTS_DIR
        self.init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 30000;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @contextmanager
    def _atomic_write(self) -> Iterator[sqlite3.Connection]:
        """Acquire an immediate SQLite write lock to serialize racing triggers."""
        conn = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 30000;")
        conn.execute("BEGIN IMMEDIATE;")
        try:
            yield conn
            conn.execute("COMMIT;")
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS accounts (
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

                CREATE TABLE IF NOT EXISTS runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    account_id INTEGER REFERENCES accounts(id) ON DELETE SET NULL,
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

                CREATE TABLE IF NOT EXISTS problem_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    account_id INTEGER REFERENCES accounts(id) ON DELETE SET NULL,
                    run_id INTEGER REFERENCES runs(id) ON DELETE SET NULL,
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

                CREATE INDEX IF NOT EXISTS idx_attempts_date ON problem_attempts(date_selected);
                CREATE INDEX IF NOT EXISTS idx_attempts_slug ON problem_attempts(title_slug);
                CREATE INDEX IF NOT EXISTS idx_attempts_verdict ON problem_attempts(verdict);

                CREATE TABLE IF NOT EXISTS app_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS submission_audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    account_id INTEGER REFERENCES accounts(id) ON DELETE SET NULL,
                    attempt_id INTEGER REFERENCES problem_attempts(id) ON DELETE SET NULL,
                    problem_id TEXT NOT NULL,
                    title_slug TEXT DEFAULT '',
                    problem_title TEXT NOT NULL,
                    problem_url TEXT DEFAULT '',
                    programming_language TEXT NOT NULL DEFAULT 'C (GNU C11)',
                    submission_timestamp TEXT NOT NULL,
                    status TEXT NOT NULL,
                    validation_result TEXT DEFAULT '',
                    submission_authorization TEXT NOT NULL DEFAULT 'not_authorized',
                    submission_result TEXT DEFAULT '',
                    error_details TEXT DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_audit_account ON submission_audit_log(account_id);
                CREATE INDEX IF NOT EXISTS idx_audit_attempt ON submission_audit_log(attempt_id);

                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    description TEXT NOT NULL,
                    applied_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS daily_execution_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    account_id INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
                    local_execution_date TEXT NOT NULL,
                    started_at TEXT NOT NULL DEFAULT '',
                    completed_at TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'WAITING_FOR_DAILY_RUN',
                    daily_target INTEGER NOT NULL DEFAULT 5,
                    accepted_count INTEGER NOT NULL DEFAULT 0,
                    attempted_count INTEGER NOT NULL DEFAULT 0,
                    last_problem_id TEXT NOT NULL DEFAULT '',
                    error_details TEXT NOT NULL DEFAULT '',
                    trigger_source TEXT NOT NULL DEFAULT 'manual',
                    owner_pid INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL DEFAULT '',
                    UNIQUE(account_id, local_execution_date)
                );

                CREATE INDEX IF NOT EXISTS idx_daily_exec_acct_date ON daily_execution_log(account_id, local_execution_date);
                CREATE INDEX IF NOT EXISTS idx_daily_exec_date_status ON daily_execution_log(local_execution_date, status);
                """
            )
            self._migrate_schema_and_data(conn)

    def _migrate_schema_and_data(self, conn: sqlite3.Connection) -> None:
        """Backward-compatible migration preserving existing runs, attempts, and profile."""
        for tbl in ("runs", "problem_attempts"):
            cols = {str(r["name"]) for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
            if "account_id" not in cols:
                conn.execute(
                    f"ALTER TABLE {tbl} ADD COLUMN account_id INTEGER REFERENCES accounts(id) ON DELETE SET NULL;"
                )

        conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_account ON runs(account_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_attempts_account ON problem_attempts(account_id);")

        acct_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(accounts)").fetchall()}
        if "execution_mode" not in acct_cols:
            conn.execute(
                "ALTER TABLE accounts ADD COLUMN execution_mode TEXT NOT NULL DEFAULT 'generate_and_test';"
            )

        att_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(problem_attempts)").fetchall()}
        added_sub_status = False
        if "submission_status" not in att_cols:
            conn.execute(
                "ALTER TABLE problem_attempts ADD COLUMN submission_status TEXT NOT NULL DEFAULT 'Pending';"
            )
            added_sub_status = True
        if "code_hash" not in att_cols:
            conn.execute(
                "ALTER TABLE problem_attempts ADD COLUMN code_hash TEXT DEFAULT '';"
            )
        if added_sub_status:
            conn.execute(
                """
                UPDATE problem_attempts
                SET submission_status = CASE
                    WHEN verdict = 'Accepted' THEN 'Accepted'
                    WHEN verdict IN ('Ready for Manual Submit', 'Awaiting Submission Approval') THEN 'Awaiting Submission Approval'
                    WHEN verdict IN ('Wrong Answer', 'Time Limit Exceeded', 'Runtime Error') THEN verdict
                    WHEN verdict IN ('Compile Error', 'Compilation Error') THEN 'Compilation Error'
                    WHEN verdict = 'Pending' THEN 'Pending'
                    ELSE 'Submission Failed'
                END
                """
            )

        acct_count = int(conn.execute("SELECT COUNT(*) AS cnt FROM accounts").fetchone()["cnt"])
        if acct_count == 0:
            now = _utc_or_app_iso()
            state_rows = {
                str(r["key"]): str(r["value"])
                for r in conn.execute("SELECT key, value FROM app_state").fetchall()
            }
            existing_user = state_rows.get("leetcode_username", "").strip()
            existing_status = state_rows.get("session_status", "unknown").strip() or "unknown"
            existing_msg = state_rows.get("session_message", "").strip()
            latest_run = conn.execute(
                "SELECT finished_at, started_at, status, error_message FROM runs ORDER BY id DESC LIMIT 1"
            ).fetchone()
            last_run_at = (
                str(latest_run["finished_at"] or latest_run["started_at"] or "")
                if latest_run
                else ""
            )
            last_run_status = str(latest_run["status"] or "") if latest_run else ""
            last_error = str(latest_run["error_message"] or "") if latest_run else ""

            display_name = f"Primary ({existing_user})" if existing_user else "Primary Account"
            cur = conn.execute(
                """
                INSERT INTO accounts (
                    display_name, leetcode_username, profile_dir, enabled, is_default,
                    daily_target_count, difficulty_mode, allow_retries, max_sample_fix_attempts,
                    execution_mode, session_status, session_message, last_run_at, last_run_status,
                    last_error, created_at, updated_at
                ) VALUES (?, ?, ?, 1, 1, 5, 'progressive', 0, 1, 'generate_and_test', ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    display_name,
                    existing_user,
                    str(BROWSER_PROFILE_DIR.resolve()),
                    existing_status,
                    existing_msg,
                    last_run_at,
                    last_run_status,
                    last_error,
                    now,
                    now,
                ),
            )
            default_id = int(cur.lastrowid)
        else:
            row = conn.execute(
                "SELECT id FROM accounts WHERE is_default = 1 ORDER BY id ASC LIMIT 1"
            ).fetchone()
            if not row:
                row = conn.execute("SELECT id FROM accounts ORDER BY id ASC LIMIT 1").fetchone()
                if row:
                    conn.execute("UPDATE accounts SET is_default = 1 WHERE id = ?", (int(row["id"]),))
            default_id = int(row["id"])

        conn.execute("UPDATE runs SET account_id = ? WHERE account_id IS NULL", (default_id,))
        conn.execute("UPDATE problem_attempts SET account_id = ? WHERE account_id IS NULL", (default_id,))

        # Record versioned schema migrations safely without disturbing existing rows
        now = _utc_or_app_iso()
        migrations = [
            (1, "Multi-account isolation and submission audit log schema"),
            (2, "Persistent once-per-day execution lock (daily_execution_log)"),
        ]
        for ver, desc in migrations:
            existing = conn.execute(
                "SELECT 1 FROM schema_migrations WHERE version = ?", (ver,)
            ).fetchone()
            if not existing:
                conn.execute(
                    "INSERT INTO schema_migrations (version, description, applied_at) VALUES (?, ?, ?)",
                    (ver, desc, now),
                )

    # ---------------- Account CRUD ----------------

    def get_default_account_id(self) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id FROM accounts WHERE is_default = 1 ORDER BY id ASC LIMIT 1"
            ).fetchone()
            if not row:
                row = conn.execute("SELECT id FROM accounts ORDER BY id ASC LIMIT 1").fetchone()
            return int(row["id"]) if row else 1

    def get_default_account(self) -> dict[str, Any] | None:
        return self.get_account(self.get_default_account_id())

    def get_account(self, account_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM accounts WHERE id = ?", (account_id,)).fetchone()
            if not row:
                return None
            return self._enrich_account_row(conn, dict(row))

    def list_accounts(self, *, enabled_only: bool = False) -> list[dict[str, Any]]:
        with self._connect() as conn:
            where = "WHERE enabled = 1" if enabled_only else ""
            rows = conn.execute(
                f"SELECT * FROM accounts {where} ORDER BY is_default DESC, id ASC"
            ).fetchall()
            return [self._enrich_account_row(conn, dict(r)) for r in rows]

    def _enrich_account_row(self, conn: sqlite3.Connection, acct: dict[str, Any]) -> dict[str, Any]:
        aid = int(acct["id"])
        stats_row = conn.execute(
            """
            SELECT COUNT(*) AS total_attempts,
                   COUNT(DISTINCT CASE WHEN verdict = 'Accepted' THEN title_slug END) AS solved_count,
                   COUNT(DISTINCT CASE WHEN verdict IN ('Ready for Manual Submit', 'Awaiting Submission Approval') OR submission_status = 'Awaiting Submission Approval' THEN title_slug END) AS staged_count,
                   COUNT(DISTINCT CASE WHEN verdict = 'Wrong Answer' OR submission_status = 'Wrong Answer' THEN title_slug END) AS wrong_answer_count,
                   COUNT(DISTINCT CASE WHEN submission_status IN ('Time Limit Exceeded', 'Runtime Error', 'Compilation Error', 'Submission Failed') THEN title_slug END) AS failed_count
            FROM problem_attempts
            WHERE account_id = ?
            """,
            (aid,),
        ).fetchone()
        acct["enabled"] = bool(acct.get("enabled", 1))
        acct["is_default"] = bool(acct.get("is_default", 0))
        acct["allow_retries"] = bool(acct.get("allow_retries", 0))
        acct["total_attempts"] = int(stats_row["total_attempts"] or 0) if stats_row else 0
        acct["solved_count"] = int(stats_row["solved_count"] or 0) if stats_row else 0
        acct["staged_count"] = int(stats_row["staged_count"] or 0) if stats_row else 0
        acct["wrong_answer_count"] = int(stats_row["wrong_answer_count"] or 0) if stats_row else 0
        acct["failed_count"] = int(stats_row["failed_count"] or 0) if stats_row else 0
        return acct

    def create_account(
        self,
        display_name: str,
        *,
        daily_target_count: int = 5,
        difficulty_mode: str = "progressive",
        allow_retries: bool = False,
        max_sample_fix_attempts: int = 1,
        enabled: bool = True,
    ) -> dict[str, Any]:
        clean_name = display_name.strip() or "LeetCode Account"
        now = _utc_or_app_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO accounts (
                    display_name, leetcode_username, profile_dir, enabled, is_default,
                    daily_target_count, difficulty_mode, allow_retries, max_sample_fix_attempts,
                    execution_mode, session_status, session_message, created_at, updated_at
                ) VALUES (?, '', '', ?, 0, ?, ?, ?, ?, 'generate_and_test', 'unknown',
                          'Not logged in yet. Click Connect / Login to sign in.', ?, ?)
                """,
                (
                    clean_name,
                    1 if enabled else 0,
                    max(1, min(20, int(daily_target_count))),
                    difficulty_mode if difficulty_mode in ("progressive", "easy_only", "easy_medium", "balanced") else "progressive",
                    1 if allow_retries else 0,
                    max(0, min(3, int(max_sample_fix_attempts))),
                    now,
                    now,
                ),
            )
            new_id = int(cur.lastrowid)
            profile_dir = (self.accounts_dir / f"account_{new_id}" / "browser_profile").resolve()
            profile_dir.mkdir(parents=True, exist_ok=True)
            conn.execute(
                "UPDATE accounts SET profile_dir = ? WHERE id = ?",
                (str(profile_dir), new_id),
            )
        acct = self.get_account(new_id)
        assert acct is not None
        return acct

    def update_account(
        self,
        account_id: int,
        *,
        display_name: str | None = None,
        leetcode_username: str | None = None,
        enabled: bool | None = None,
        daily_target_count: int | None = None,
        difficulty_mode: str | None = None,
        allow_retries: bool | None = None,
        max_sample_fix_attempts: int | None = None,
        session_status: str | None = None,
        session_message: str | None = None,
        last_run_at: str | None = None,
        last_run_status: str | None = None,
        last_error: str | None = None,
    ) -> dict[str, Any] | None:
        fields: list[str] = ["updated_at = ?"]
        values: list[Any] = [_utc_or_app_iso()]
        mapping: dict[str, Any] = {
            "display_name": display_name.strip() if display_name is not None else None,
            "leetcode_username": leetcode_username,
            "enabled": (1 if enabled else 0) if enabled is not None else None,
            "daily_target_count": max(1, min(20, int(daily_target_count))) if daily_target_count is not None else None,
            "difficulty_mode": difficulty_mode,
            "allow_retries": (1 if allow_retries else 0) if allow_retries is not None else None,
            "max_sample_fix_attempts": max(0, min(3, int(max_sample_fix_attempts))) if max_sample_fix_attempts is not None else None,
            "session_status": session_status,
            "session_message": session_message,
            "last_run_at": last_run_at,
            "last_run_status": last_run_status,
            "last_error": last_error,
        }
        for col, val in mapping.items():
            if val is not None:
                fields.append(f"{col} = ?")
                values.append(val)
        values.append(account_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE accounts SET {', '.join(fields)} WHERE id = ?", values)
        return self.get_account(account_id)

    def set_default_account(self, account_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            exists = conn.execute("SELECT id FROM accounts WHERE id = ?", (account_id,)).fetchone()
            if not exists:
                return None
            now = _utc_or_app_iso()
            conn.execute("UPDATE accounts SET is_default = 0, updated_at = ?", (now,))
            conn.execute("UPDATE accounts SET is_default = 1, updated_at = ? WHERE id = ?", (now, account_id))
        return self.get_account(account_id)

    def delete_account(self, account_id: int) -> tuple[bool, str]:
        """Remove an account record safely without deleting browser profiles on disk."""
        with self._connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) AS cnt FROM accounts").fetchone()["cnt"])
            if total <= 1:
                return False, "Cannot remove the only remaining account."
            target = conn.execute("SELECT id, is_default, display_name FROM accounts WHERE id = ?", (account_id,)).fetchone()
            if not target:
                return False, "Account not found."
            was_default = bool(target["is_default"])
            name = str(target["display_name"])
            # Preserve historical runs/attempts rows (ON DELETE SET NULL), or keep record clean
            conn.execute("DELETE FROM accounts WHERE id = ?", (account_id,))
            conn.execute("DELETE FROM app_state WHERE key LIKE ?", (f"acct:{account_id}:%",))
            if was_default:
                next_row = conn.execute("SELECT id FROM accounts ORDER BY id ASC LIMIT 1").fetchone()
                if next_row:
                    conn.execute("UPDATE accounts SET is_default = 1 WHERE id = ?", (int(next_row["id"]),))
        return True, f"Removed account '{name}' (browser profile preserved on disk)."

    # ---------------- App State (Global & Account-Scoped) ----------------

    def set_state(self, key: str, value: str) -> None:
        now = _utc_or_app_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO app_state(key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, value, now),
            )

    def delete_state(self, key: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM app_state WHERE key = ?", (key,))

    def get_state(self, key: str, default: str = "") -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM app_state WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def get_all_state(self) -> dict[str, dict[str, str]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value, updated_at FROM app_state").fetchall()
            return {
                str(r["key"]): {"value": str(r["value"]), "updated_at": str(r["updated_at"])}
                for r in rows
            }

    def set_account_state(self, account_id: int, key: str, value: str) -> None:
        self.set_state(f"acct:{account_id}:{key}", value)
        if account_id == self.get_default_account_id():
            self.set_state(key, value)

    def get_account_state(self, account_id: int, key: str, default: str = "") -> str:
        val = self.get_state(f"acct:{account_id}:{key}", "")
        if val != "":
            return val
        if account_id == self.get_default_account_id():
            return self.get_state(key, default)
        return default

    # ---------------- Runs & Problem Attempts ----------------

    def _resolve_account_id(self, account_id: int | None) -> int:
        return int(account_id) if account_id is not None else self.get_default_account_id()

    def create_run(
        self,
        run_date: str,
        trigger_source: str = "manual",
        target_count: int = 5,
        account_id: int | None = None,
    ) -> int:
        aid = self._resolve_account_id(account_id)
        now = _utc_or_app_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO runs (account_id, run_date, started_at, status, trigger_source, target_count)
                VALUES (?, ?, ?, 'running', ?, ?)
                """,
                (aid, run_date, now, trigger_source, target_count),
            )
            return int(cur.lastrowid)

    def update_run(
        self,
        run_id: int,
        *,
        status: str | None = None,
        finished_at: str | None = None,
        attempted_count: int | None = None,
        accepted_count: int | None = None,
        summary: str | None = None,
        error_message: str | None = None,
        report_path: str | None = None,
    ) -> None:
        fields: list[str] = []
        values: list[Any] = []
        mapping = {
            "status": status,
            "finished_at": finished_at,
            "attempted_count": attempted_count,
            "accepted_count": accepted_count,
            "summary": summary,
            "error_message": error_message,
            "report_path": report_path,
        }
        for col, val in mapping.items():
            if val is not None:
                fields.append(f"{col} = ?")
                values.append(val)
        if not fields:
            return
        values.append(run_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE runs SET {', '.join(fields)} WHERE id = ?", values)

    def mark_stale_running_runs(self) -> None:
        """Mark leftover in-flight runs and interrupted submission attempts safely on restart."""
        now = _utc_or_app_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE runs
                SET status = 'interrupted', finished_at = COALESCE(finished_at, ?),
                    error_message = CASE WHEN error_message = '' THEN 'Previous process ended unexpectedly' ELSE error_message END
                WHERE status IN ('running', 'awaiting_manual_verification')
                """,
                (now,),
            )
            # Attempts interrupted BEFORE a submission_id was assigned must never auto-retry
            conn.execute(
                """
                UPDATE problem_attempts
                SET submission_status = 'MANUAL_SUBMISSION_REQUIRED',
                    verdict = 'Interrupted',
                    error_details = CASE
                        WHEN error_details = '' THEN 'Process interrupted before LeetCode confirmed a submission ID. Verify manually or re-approve.'
                        ELSE error_details
                    END,
                    updated_at = ?
                WHERE submission_id = ''
                  AND submission_status IN ('Submitting', 'Judging', 'SUBMITTED', 'Generating', 'Testing')
                """,
                (now,),
            )
            # Attempts interrupted AFTER LeetCode assigned a submission_id keep SUBMITTED so user can Recover Verdict
            conn.execute(
                """
                UPDATE problem_attempts
                SET submission_status = 'SUBMITTED',
                    error_details = CASE
                        WHEN error_details = '' THEN 'App restarted while awaiting verdict; click Recover / Check Result without re-submitting.'
                        ELSE error_details
                    END,
                    updated_at = ?
                WHERE submission_id != ''
                  AND submission_status IN ('Submitting', 'Judging')
                """,
                (now,),
            )
            in_flight_daily = conn.execute(
                """
                SELECT id, owner_pid FROM daily_execution_log
                WHERE status IN ('RUNNING', 'RECOVERING')
                """
            ).fetchall()
            current_pid = os.getpid()
            for drow in in_flight_daily:
                opid = int(drow["owner_pid"] or 0)
                if opid <= 0 or opid == current_pid or not is_pid_alive(opid):
                    conn.execute(
                        """
                        UPDATE daily_execution_log
                        SET status = 'INTERRUPTED',
                            owner_pid = 0,
                            error_details = CASE
                                WHEN error_details = '' THEN 'Previous daily execution ended unexpectedly; ready for safe recovery.'
                                ELSE error_details
                            END,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (now, int(drow["id"])),
                    )

    def create_attempt(
        self,
        *,
        run_id: int | None,
        problem_id: str,
        title_slug: str,
        title: str,
        difficulty: str,
        problem_url: str,
        date_selected: str,
        c_solution: str = "",
        complexity_notes: str = "",
        verdict: str = "Pending",
        submission_status: str = "Pending",
        account_id: int | None = None,
    ) -> int:
        aid = self._resolve_account_id(account_id)
        now = _utc_or_app_iso()
        c_hash = compute_code_hash(c_solution)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO problem_attempts (
                    account_id, run_id, problem_id, title_slug, title, difficulty, problem_url,
                    date_selected, c_solution, complexity_notes, submission_status, code_hash, verdict, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    aid,
                    run_id,
                    str(problem_id),
                    title_slug,
                    title,
                    difficulty,
                    problem_url,
                    date_selected,
                    c_solution,
                    complexity_notes,
                    submission_status,
                    c_hash,
                    verdict,
                    now,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def update_attempt(
        self,
        attempt_id: int,
        *,
        c_solution: str | None = None,
        complexity_notes: str | None = None,
        sample_test_status: str | None = None,
        sample_test_output: str | None = None,
        submission_id: str | None = None,
        submission_url: str | None = None,
        submission_status: str | None = None,
        verdict: str | None = None,
        runtime_ms: str | None = None,
        memory_mb: str | None = None,
        error_details: str | None = None,
    ) -> None:
        fields: list[str] = ["updated_at = ?"]
        values: list[Any] = [_utc_or_app_iso()]
        mapping = {
            "c_solution": c_solution,
            "complexity_notes": complexity_notes,
            "sample_test_status": sample_test_status,
            "sample_test_output": sample_test_output,
            "submission_id": submission_id,
            "submission_url": submission_url,
            "submission_status": submission_status,
            "code_hash": compute_code_hash(c_solution) if c_solution is not None else None,
            "verdict": verdict,
            "runtime_ms": runtime_ms,
            "memory_mb": memory_mb,
            "error_details": error_details,
        }
        for col, val in mapping.items():
            if val is not None:
                fields.append(f"{col} = ?")
                values.append(val)
        values.append(attempt_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE problem_attempts SET {', '.join(fields)} WHERE id = ?", values)

    def get_attempt(self, attempt_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT p.*, a.display_name AS account_name, a.leetcode_username AS account_username
                FROM problem_attempts p
                LEFT JOIN accounts a ON p.account_id = a.id
                WHERE p.id = ?
                """,
                (attempt_id,),
            ).fetchone()
            return dict(row) if row else None

    def record_submission_audit(
        self,
        *,
        account_id: int | None = None,
        attempt_id: int | None = None,
        problem_id: str,
        title_slug: str = "",
        problem_title: str,
        problem_url: str = "",
        programming_language: str = "C (GNU C11)",
        submission_timestamp: str | None = None,
        status: str,
        validation_result: str = "",
        submission_authorization: str = "not_authorized",
        submission_result: str = "",
        error_details: str = "",
    ) -> int:
        aid = self._resolve_account_id(account_id)
        ts = submission_timestamp or _utc_or_app_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO submission_audit_log (
                    account_id, attempt_id, problem_id, title_slug, problem_title,
                    problem_url, programming_language, submission_timestamp, status,
                    validation_result, submission_authorization, submission_result, error_details
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    aid,
                    attempt_id,
                    problem_id,
                    title_slug,
                    problem_title,
                    problem_url,
                    programming_language,
                    ts,
                    status,
                    validation_result,
                    submission_authorization,
                    submission_result,
                    error_details,
                ),
            )
            return int(cur.lastrowid)

    def get_submission_audit_logs(
        self,
        account_id: int | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if account_id is None:
                rows = conn.execute(
                    """
                    SELECT s.*, a.display_name AS account_name, a.leetcode_username AS account_username
                    FROM submission_audit_log s
                    LEFT JOIN accounts a ON s.account_id = a.id
                    ORDER BY s.id DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT s.*, a.display_name AS account_name, a.leetcode_username AS account_username
                    FROM submission_audit_log s
                    LEFT JOIN accounts a ON s.account_id = a.id
                    WHERE s.account_id = ?
                    ORDER BY s.id DESC
                    LIMIT ?
                    """,
                    (account_id, limit),
                ).fetchall()
            return [dict(r) for r in rows]

    def get_review_attempts(self, account_id: int | None = None, limit: int = 30) -> list[dict[str, Any]]:
        """Return attempts for Submission Review Panel (awaiting approval first, then newest)."""
        aid = self._resolve_account_id(account_id)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT p.*, a.display_name AS account_name, a.leetcode_username AS account_username
                FROM problem_attempts p
                LEFT JOIN accounts a ON p.account_id = a.id
                WHERE p.account_id = ?
                ORDER BY
                    CASE WHEN p.submission_status = 'Awaiting Submission Approval'
                           OR p.verdict IN ('Ready for Manual Submit', 'Awaiting Submission Approval')
                         THEN 0 ELSE 1 END ASC,
                    p.id DESC
                LIMIT ?
                """,
                (aid, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def has_duplicate_or_existing_submission(
        self,
        *,
        account_id: int,
        title_slug: str,
        code_hash: str,
        attempt_id: int | None = None,
    ) -> tuple[bool, str]:
        """Prevent duplicate or blind retry submissions on an account."""
        with self._connect() as conn:
            if attempt_id is not None:
                row = conn.execute(
                    "SELECT submission_id, submission_status, verdict FROM problem_attempts WHERE id = ?",
                    (attempt_id,),
                ).fetchone()
                if row:
                    sid = str(row["submission_id"] or "").strip()
                    sub_st = str(row["submission_status"] or "")
                    verd = str(row["verdict"] or "")
                    if sid:
                        return True, f"Attempt #{attempt_id} already has submission ID {sid} ({verd})."
                    if verd in ("Accepted", "ACCEPTED") or sub_st in ("Accepted", "ACCEPTED"):
                        return True, f"Attempt #{attempt_id} is already Accepted."
                    if sub_st in (
                        "Submitting",
                        "Judging",
                        "Wrong Answer",
                        "Time Limit Exceeded",
                        "Runtime Error",
                        "Compilation Error",
                        "SUBMITTED",
                        "WRONG_ANSWER",
                        "TIME_LIMIT_EXCEEDED",
                        "RUNTIME_ERROR",
                        "COMPILATION_ERROR",
                        "SUBMISSION_FAILED",
                    ):
                        return True, f"Attempt #{attempt_id} already reached '{sub_st}'. Blind retries are blocked."

            if code_hash:
                dup = conn.execute(
                    """
                    SELECT id, submission_id, verdict FROM problem_attempts
                    WHERE account_id = ? AND title_slug = ? AND code_hash = ?
                      AND (? IS NULL OR id != ?)
                      AND (submission_id != '' OR verdict IN ('Accepted', 'ACCEPTED') OR submission_status IN ('Accepted', 'ACCEPTED'))
                    LIMIT 1
                    """,
                    (account_id, title_slug, code_hash, attempt_id, attempt_id),
                ).fetchone()
                if dup:
                    return True, (
                        f"Identical C solution for '{title_slug}' was already submitted on this account "
                        f"(attempt #{dup['id']}, verdict: {dup['verdict']})."
                    )

            solved = conn.execute(
                """
                SELECT id FROM problem_attempts
                WHERE account_id = ? AND title_slug = ? AND verdict = 'Accepted'
                  AND (? IS NULL OR id != ?)
                LIMIT 1
                """,
                (account_id, title_slug, attempt_id, attempt_id),
            ).fetchone()
            if solved:
                return True, f"'{title_slug}' is already Accepted for this account (attempt #{solved['id']})."
        return False, ""

    def get_solved_slugs(self, account_id: int | None = None) -> set[str]:
        aid = self._resolve_account_id(account_id)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT title_slug FROM problem_attempts
                WHERE account_id = ? AND (verdict IN ('Accepted', 'ACCEPTED') OR submission_status IN ('Accepted', 'ACCEPTED'))
                """,
                (aid,),
            ).fetchall()
            return {str(r["title_slug"]) for r in rows}

    def get_attempted_slugs(self, account_id: int | None = None) -> set[str]:
        aid = self._resolve_account_id(account_id)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT title_slug FROM problem_attempts
                WHERE account_id = ?
                  AND verdict NOT IN ('Pending', 'Cancelled', 'Paused (CAPTCHA)', 'Verification Unresolved')
                """,
                (aid,),
            ).fetchall()
            return {str(r["title_slug"]) for r in rows}

    def get_total_accepted_count(self, account_id: int | None = None) -> int:
        aid = self._resolve_account_id(account_id)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(DISTINCT title_slug) AS cnt FROM problem_attempts
                WHERE account_id = ? AND (verdict IN ('Accepted', 'ACCEPTED') OR submission_status IN ('Accepted', 'ACCEPTED'))
                """,
                (aid,),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def get_today_attempts(self, date_str: str, account_id: int | None = None) -> list[dict[str, Any]]:
        aid = self._resolve_account_id(account_id)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM problem_attempts
                WHERE date_selected = ? AND account_id = ?
                ORDER BY id ASC
                """,
                (date_str, aid),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_today_latest_per_problem(self, date_str: str, account_id: int | None = None) -> list[dict[str, Any]]:
        """Return latest attempt row per title_slug selected on date_str for an account."""
        aid = self._resolve_account_id(account_id)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT p.*
                FROM problem_attempts p
                INNER JOIN (
                    SELECT title_slug, MAX(id) AS max_id
                    FROM problem_attempts
                    WHERE date_selected = ? AND account_id = ?
                    GROUP BY title_slug
                ) latest ON p.id = latest.max_id
                ORDER BY p.id ASC
                """,
                (date_str, aid),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_today_accepted_slugs(self, date_str: str, account_id: int | None = None) -> set[str]:
        aid = self._resolve_account_id(account_id)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT title_slug FROM problem_attempts
                WHERE date_selected = ? AND account_id = ? AND verdict = 'Accepted'
                """,
                (date_str, aid),
            ).fetchall()
            return {str(r["title_slug"]) for r in rows}

    def get_today_completed_slugs(self, date_str: str, account_id: int | None = None) -> set[str]:
        """Return slugs completed today (either Accepted or Ready for Manual Submit in generate-and-test)."""
        aid = self._resolve_account_id(account_id)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT title_slug FROM problem_attempts
                WHERE date_selected = ? AND account_id = ?
                  AND verdict IN ('Accepted', 'Ready for Manual Submit', 'Awaiting Submission Approval')
                """,
                (date_str, aid),
            ).fetchall()
            return {str(r["title_slug"]) for r in rows}

    # ---------------- Persistent Once-Per-Day Execution Lock ----------------

    def _compute_daily_counts(
        self, conn: sqlite3.Connection, account_id: int, local_execution_date: str
    ) -> tuple[int, int, str]:
        row = conn.execute(
            """
            SELECT
                COUNT(DISTINCT CASE WHEN verdict = 'Accepted' THEN title_slug END) AS accepted_cnt,
                COUNT(*) AS attempted_cnt
            FROM problem_attempts
            WHERE account_id = ? AND date_selected = ?
            """,
            (account_id, local_execution_date),
        ).fetchone()
        last_row = conn.execute(
            """
            SELECT problem_id FROM problem_attempts
            WHERE account_id = ? AND date_selected = ?
            ORDER BY id DESC LIMIT 1
            """,
            (account_id, local_execution_date),
        ).fetchone()
        accepted_cnt = int(row["accepted_cnt"] or 0) if row else 0
        attempted_cnt = int(row["attempted_cnt"] or 0) if row else 0
        last_pid = str(last_row["problem_id"] or "") if last_row else ""
        return accepted_cnt, attempted_cnt, last_pid

    def claim_daily_execution(
        self,
        account_id: int,
        local_execution_date: str,
        daily_target: int,
        *,
        trigger_source: str = "manual",
        owner_pid: int | None = None,
        tz_name: str = "Asia/Kolkata",
    ) -> tuple[bool, dict[str, Any], str]:
        """Atomically claim or inspect today's execution slot for one account.

        Returns (acquired, row_dict, reason) where reason is one of:
        - 'started': new execution slot claimed for today
        - 'recovering_interrupted': safely resuming a previously interrupted/crashed run
        - 'manual_resume': explicit manual run/resume after an earlier non-completed stop
        - 'already_completed_today': daily_target genuine Accepted problems already confirmed
        - 'already_running': another live process/thread holds the active slot
        - 'already_executed_today': automatic trigger blocked because today's execution already ran
        """
        aid = self._resolve_account_id(account_id)
        now = _utc_or_app_iso(tz_name)
        pid = int(owner_pid if owner_pid is not None else os.getpid())
        target = max(1, int(daily_target))
        is_auto_trigger = trigger_source in ("scheduled", "logon", "startup")

        with self._atomic_write() as conn:
            accepted_cnt, attempted_cnt, last_pid = self._compute_daily_counts(
                conn, aid, local_execution_date
            )
            existing = conn.execute(
                """
                SELECT * FROM daily_execution_log
                WHERE account_id = ? AND local_execution_date = ?
                """,
                (aid, local_execution_date),
            ).fetchone()

            if existing is None:
                if accepted_cnt >= target:
                    conn.execute(
                        """
                        INSERT INTO daily_execution_log (
                            account_id, local_execution_date, started_at, completed_at, status,
                            daily_target, accepted_count, attempted_count, last_problem_id,
                            error_details, trigger_source, owner_pid, updated_at
                        ) VALUES (?, ?, ?, ?, 'TARGET_COMPLETED', ?, ?, ?, ?, '', ?, 0, ?)
                        """,
                        (
                            aid,
                            local_execution_date,
                            now,
                            now,
                            target,
                            accepted_cnt,
                            attempted_cnt,
                            last_pid,
                            trigger_source,
                            now,
                        ),
                    )
                    row = dict(
                        conn.execute(
                            "SELECT * FROM daily_execution_log WHERE account_id = ? AND local_execution_date = ?",
                            (aid, local_execution_date),
                        ).fetchone()
                    )
                    return False, row, "already_completed_today"

                conn.execute(
                    """
                    INSERT INTO daily_execution_log (
                        account_id, local_execution_date, started_at, completed_at, status,
                        daily_target, accepted_count, attempted_count, last_problem_id,
                        error_details, trigger_source, owner_pid, updated_at
                    ) VALUES (?, ?, ?, '', 'RUNNING', ?, ?, ?, ?, '', ?, ?, ?)
                    """,
                    (
                        aid,
                        local_execution_date,
                        now,
                        target,
                        accepted_cnt,
                        attempted_cnt,
                        last_pid,
                        trigger_source,
                        pid,
                        now,
                    ),
                )
                row = dict(
                    conn.execute(
                        "SELECT * FROM daily_execution_log WHERE account_id = ? AND local_execution_date = ?",
                        (aid, local_execution_date),
                    ).fetchone()
                )
                return True, row, "started"

            ex = dict(existing)
            ex_status = str(ex.get("status") or "")
            ex_pid = int(ex.get("owner_pid") or 0)

            if ex_status == "TARGET_COMPLETED" or accepted_cnt >= target:
                conn.execute(
                    """
                    UPDATE daily_execution_log
                    SET status = 'TARGET_COMPLETED',
                        daily_target = ?,
                        accepted_count = ?,
                        attempted_count = ?,
                        last_problem_id = CASE WHEN ? != '' THEN ? ELSE last_problem_id END,
                        completed_at = CASE WHEN completed_at = '' THEN ? ELSE completed_at END,
                        owner_pid = 0,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (target, accepted_cnt, attempted_cnt, last_pid, last_pid, now, now, int(ex["id"])),
                )
                row = dict(
                    conn.execute("SELECT * FROM daily_execution_log WHERE id = ?", (int(ex["id"]),)).fetchone()
                )
                return False, row, "already_completed_today"

            # Check live concurrent runner holding the lock
            if ex_status in ("RUNNING", "RECOVERING") and ex_pid > 0 and is_pid_alive(ex_pid):
                return False, ex, "already_running"

            # Interrupted / crashed process recovery (dead PID or explicit INTERRUPTED status)
            is_crashed_running = ex_status in ("RUNNING", "RECOVERING") and (
                ex_pid <= 0 or not is_pid_alive(ex_pid)
            )
            if ex_status == "INTERRUPTED" or is_crashed_running:
                conn.execute(
                    """
                    UPDATE daily_execution_log
                    SET status = 'RECOVERING',
                        daily_target = ?,
                        accepted_count = ?,
                        attempted_count = ?,
                        last_problem_id = CASE WHEN ? != '' THEN ? ELSE last_problem_id END,
                        trigger_source = ?,
                        owner_pid = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (target, accepted_cnt, attempted_cnt, last_pid, last_pid, trigger_source, pid, now, int(ex["id"])),
                )
                row = dict(
                    conn.execute("SELECT * FROM daily_execution_log WHERE id = ?", (int(ex["id"]),)).fetchone()
                )
                return True, row, "recovering_interrupted"

            # Non-crashed terminal/paused state already recorded for today:
            # Automatic triggers (5:30 PM / logon / startup) MUST NOT execute again on repeated logins.
            if is_auto_trigger:
                return False, ex, "already_executed_today"

            # Explicit manual trigger may resume from PAUSED / FAILED / WAITING states
            conn.execute(
                """
                UPDATE daily_execution_log
                SET status = 'RUNNING',
                    daily_target = ?,
                    accepted_count = ?,
                    attempted_count = ?,
                    last_problem_id = CASE WHEN ? != '' THEN ? ELSE last_problem_id END,
                    trigger_source = ?,
                    owner_pid = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (target, accepted_cnt, attempted_cnt, last_pid, last_pid, trigger_source, pid, now, int(ex["id"])),
            )
            row = dict(
                conn.execute("SELECT * FROM daily_execution_log WHERE id = ?", (int(ex["id"]),)).fetchone()
            )
            return True, row, "manual_resume"

    def update_daily_execution(
        self,
        account_id: int,
        local_execution_date: str,
        *,
        status: str | None = None,
        daily_target: int | None = None,
        accepted_count: int | None = None,
        attempted_count: int | None = None,
        last_problem_id: str | None = None,
        error_details: str | None = None,
        completed_at: str | None = None,
        owner_pid: int | None = None,
        tz_name: str = "Asia/Kolkata",
    ) -> dict[str, Any] | None:
        aid = self._resolve_account_id(account_id)
        now = _utc_or_app_iso(tz_name)
        fields: list[str] = ["updated_at = ?"]
        values: list[Any] = [now]
        mapping: dict[str, Any] = {
            "status": status,
            "daily_target": daily_target,
            "accepted_count": accepted_count,
            "attempted_count": attempted_count,
            "last_problem_id": last_problem_id,
            "error_details": error_details,
            "completed_at": completed_at,
            "owner_pid": owner_pid,
        }
        for col, val in mapping.items():
            if val is not None:
                fields.append(f"{col} = ?")
                values.append(val)
        values.extend([aid, local_execution_date])
        with self._atomic_write() as conn:
            conn.execute(
                f"UPDATE daily_execution_log SET {', '.join(fields)} WHERE account_id = ? AND local_execution_date = ?",
                values,
            )
            row = conn.execute(
                "SELECT * FROM daily_execution_log WHERE account_id = ? AND local_execution_date = ?",
                (aid, local_execution_date),
            ).fetchone()
            return dict(row) if row else None

    def sync_daily_execution_counts(
        self,
        account_id: int,
        local_execution_date: str,
        *,
        daily_target: int | None = None,
        last_problem_id: str | None = None,
        mark_completed_if_reached: bool = True,
        tz_name: str = "Asia/Kolkata",
    ) -> dict[str, Any]:
        """Recompute true Accepted and Attempted counts strictly from problem_attempts."""
        aid = self._resolve_account_id(account_id)
        now = _utc_or_app_iso(tz_name)
        with self._atomic_write() as conn:
            accepted_cnt, attempted_cnt, latest_pid = self._compute_daily_counts(
                conn, aid, local_execution_date
            )
            acct_row = conn.execute(
                "SELECT daily_target_count FROM accounts WHERE id = ?", (aid,)
            ).fetchone()
            target = max(
                1,
                int(daily_target if daily_target is not None else (acct_row["daily_target_count"] if acct_row else 5)),
            )
            existing = conn.execute(
                "SELECT * FROM daily_execution_log WHERE account_id = ? AND local_execution_date = ?",
                (aid, local_execution_date),
            ).fetchone()
            pid_to_store = last_problem_id if last_problem_id is not None else latest_pid
            if existing is None:
                status = "TARGET_COMPLETED" if (mark_completed_if_reached and accepted_cnt >= target) else "WAITING_FOR_DAILY_RUN"
                completed_at = now if status == "TARGET_COMPLETED" else ""
                conn.execute(
                    """
                    INSERT INTO daily_execution_log (
                        account_id, local_execution_date, started_at, completed_at, status,
                        daily_target, accepted_count, attempted_count, last_problem_id,
                        error_details, trigger_source, owner_pid, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '', 'manual', 0, ?)
                    """,
                    (
                        aid,
                        local_execution_date,
                        now if attempted_cnt > 0 else "",
                        completed_at,
                        status,
                        target,
                        accepted_cnt,
                        attempted_cnt,
                        pid_to_store,
                        now,
                    ),
                )
            else:
                ex = dict(existing)
                new_status = str(ex["status"])
                completed_at = str(ex["completed_at"] or "")
                if mark_completed_if_reached and accepted_cnt >= target:
                    new_status = "TARGET_COMPLETED"
                    if not completed_at:
                        completed_at = now
                conn.execute(
                    """
                    UPDATE daily_execution_log
                    SET accepted_count = ?,
                        attempted_count = ?,
                        daily_target = ?,
                        status = ?,
                        completed_at = ?,
                        last_problem_id = CASE WHEN ? != '' THEN ? ELSE last_problem_id END,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        accepted_cnt,
                        attempted_cnt,
                        target,
                        new_status,
                        completed_at,
                        pid_to_store,
                        pid_to_store,
                        now,
                        int(ex["id"]),
                    ),
                )
            row = conn.execute(
                "SELECT * FROM daily_execution_log WHERE account_id = ? AND local_execution_date = ?",
                (aid, local_execution_date),
            ).fetchone()
            return dict(row)

    def get_daily_execution(
        self, account_id: int | None, local_execution_date: str
    ) -> dict[str, Any] | None:
        aid = self._resolve_account_id(account_id)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM daily_execution_log
                WHERE account_id = ? AND local_execution_date = ?
                """,
                (aid, local_execution_date),
            ).fetchone()
            return dict(row) if row else None

    def list_daily_executions(
        self, limit: int = 30, account_id: int | None = None
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if account_id is not None:
                rows = conn.execute(
                    """
                    SELECT d.*, a.display_name AS account_name
                    FROM daily_execution_log d
                    LEFT JOIN accounts a ON d.account_id = a.id
                    WHERE d.account_id = ?
                    ORDER BY d.local_execution_date DESC, d.id DESC LIMIT ?
                    """,
                    (int(account_id), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT d.*, a.display_name AS account_name
                    FROM daily_execution_log d
                    LEFT JOIN accounts a ON d.account_id = a.id
                    ORDER BY d.local_execution_date DESC, d.id DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def get_schema_migrations(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM schema_migrations ORDER BY version ASC").fetchall()
            return [dict(r) for r in rows]

    def get_recent_runs(self, limit: int = 20, account_id: int | None = None, *, all_accounts: bool = False) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if all_accounts:
                rows = conn.execute(
                    """
                    SELECT r.*, a.display_name AS account_name
                    FROM runs r
                    LEFT JOIN accounts a ON r.account_id = a.id
                    ORDER BY r.id DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            else:
                aid = self._resolve_account_id(account_id)
                rows = conn.execute(
                    """
                    SELECT r.*, a.display_name AS account_name
                    FROM runs r
                    LEFT JOIN accounts a ON r.account_id = a.id
                    WHERE r.account_id = ?
                    ORDER BY r.id DESC LIMIT ?
                    """,
                    (aid, limit),
                ).fetchall()
            return [dict(r) for r in rows]

    def get_recent_attempts(self, limit: int = 50, account_id: int | None = None) -> list[dict[str, Any]]:
        aid = self._resolve_account_id(account_id)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM problem_attempts WHERE account_id = ? ORDER BY id DESC LIMIT ?",
                (aid, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_daily_stats(self, end_date_str: str, days: int = 7, account_id: int | None = None) -> list[dict[str, Any]]:
        aid = self._resolve_account_id(account_id)
        end_dt = datetime.strptime(end_date_str, "%Y-%m-%d").date()
        start_dt = end_dt - timedelta(days=days - 1)
        start_str = start_dt.strftime("%Y-%m-%d")

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT date_selected,
                       COUNT(*) AS total_attempts,
                       SUM(CASE WHEN verdict = 'Accepted' THEN 1 ELSE 0 END) AS accepted,
                       SUM(CASE WHEN verdict != 'Accepted' AND verdict != 'Pending' THEN 1 ELSE 0 END) AS failed
                FROM problem_attempts
                WHERE date_selected >= ? AND date_selected <= ? AND account_id = ?
                GROUP BY date_selected
                """,
                (start_str, end_date_str, aid),
            ).fetchall()

        by_date = {str(r["date_selected"]): dict(r) for r in rows}
        result: list[dict[str, Any]] = []
        for i in range(days):
            d = (start_dt + timedelta(days=i)).strftime("%Y-%m-%d")
            item = by_date.get(
                d, {"date_selected": d, "total_attempts": 0, "accepted": 0, "failed": 0}
            )
            result.append(
                {
                    "date": d,
                    "total_attempts": int(item["total_attempts"] or 0),
                    "accepted": int(item["accepted"] or 0),
                    "failed": int(item["failed"] or 0),
                }
            )
        return result

    def get_overall_stats(self, today_str: str, account_id: int | None = None) -> dict[str, Any]:
        aid = self._resolve_account_id(account_id)
        daily_7 = self.get_daily_stats(today_str, days=7, account_id=aid)
        weekly_accepted = sum(d["accepted"] for d in daily_7)
        weekly_attempts = sum(d["total_attempts"] for d in daily_7)
        with self._connect() as conn:
            tot_row = conn.execute(
                """
                SELECT COUNT(*) AS total_attempts,
                       COUNT(DISTINCT CASE WHEN verdict = 'Accepted' THEN title_slug END) AS unique_accepted,
                       SUM(CASE WHEN verdict = 'Accepted' THEN 1 ELSE 0 END) AS total_accepted
                FROM problem_attempts
                WHERE account_id = ?
                """,
                (aid,),
            ).fetchone()
            diff_rows = conn.execute(
                """
                SELECT difficulty, COUNT(DISTINCT title_slug) AS cnt
                FROM problem_attempts
                WHERE account_id = ? AND (verdict IN ('Accepted', 'ACCEPTED') OR submission_status IN ('Accepted', 'ACCEPTED'))
                GROUP BY difficulty
                """,
                (aid,),
            ).fetchall()
        by_diff = {"Easy": 0, "Medium": 0, "Hard": 0}
        for r in diff_rows:
            d = str(r["difficulty"])
            by_diff[d] = int(r["cnt"])
        return {
            "account_id": aid,
            "weekly_accepted": weekly_accepted,
            "weekly_attempts": weekly_attempts,
            "total_attempts": int(tot_row["total_attempts"] or 0) if tot_row else 0,
            "unique_accepted": int(tot_row["unique_accepted"] or 0) if tot_row else 0,
            "total_accepted": int(tot_row["total_accepted"] or 0) if tot_row else 0,
            "by_difficulty": by_diff,
            "daily_7": daily_7,
        }


def is_pid_alive(pid: int) -> bool:
    """Check whether a process ID is currently alive on Windows or POSIX."""
    if pid <= 0:
        return False
    if hasattr(ctypes, "windll"):
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            STILL_ACTIVE = 259
            return bool(ok and exit_code.value == STILL_ACTIVE)
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    return True
