# LeetCode Autopilot (GNU C11)

A local Windows automation and educational workflow application for **multi-account LeetCode solving in C (`GNU C11`)** using isolated persistent Google Chrome profiles, Playwright, SQLite, configurable AI providers, Windows Task Scheduler, and a dark-mode FastAPI web dashboard.

## Key Features

- **Multi-Account Isolation (`data/accounts/` & `data/browser_profile/`)**:
  - Manage multiple LeetCode accounts with independent display names, Chrome browser profiles, daily problem targets, problem histories, logs, and reports.
  - Sequential execution (`run-all`) processes enabled accounts one at a time, switching profiles safely and verifying the logged-in username to prevent account mismatches.
- **Adaptive Problem-Solving Loop (`C / GNU C11`)**:
  - Verifies that LeetCode's Monaco editor is set to **C (`GNU C11`)** before testing or submitting (stopping cleanly on language selection failure rather than switching languages).
  - Generates C solutions matching LeetCode starter signatures, validates syntax, runs LeetCode sample tests, and performs bounded AI repairs on sample failures.
  - Continues selecting distinct unsolved problems past failed verdicts (`Wrong Answer`, `Compilation Error`, `Runtime Error`, `Time Limit Exceeded`, `Sample Failed`) until the account's daily target of **genuine `Accepted` verdicts** is reached, or bounded safeguards trigger (`MAX_ATTEMPTS_PER_DAILY_RUN`, `MAX_CONSECUTIVE_GEN_FAILURES`, `MAX_NETWORK_RETRIES`, `MAX_EXECUTION_MINUTES`, or `PROBLEM_POOL_EXHAUSTED`).
  - Never repeats already failed problems within the same daily run and never counts generated, staged, or sample-tested solutions as `Accepted`.
- **Once-Per-Day Startup & Windows Task Scheduler Lock (`daily_execution_log`)**:
  - `schedule.bat` configures the single Windows Task Scheduler job `LeetCodeAutopilotDaily` with both a **5:30 PM IST daily trigger** and an **At Log On** trigger (`StartWhenAvailable` enabled, `MultipleInstancesPolicy = IgnoreNew`).
  - Atomic SQLite transactions (`BEGIN IMMEDIATE` on `daily_execution_log`) guarantee at most one automatic daily run per account per local calendar day across missed schedules and repeated Windows logins/restarts, while supporting safe crash recovery (`RECOVERING`) and submission-ID reconciliation without duplicate submissions.
- **Local Web Dashboard (`http://127.0.0.1:8501`)**:
  - **Daily Automation Status** card displaying execution date, selected account, daily target, genuine accepted count, attempted count, remaining problems, current problem/status, automation state (`WAITING_FOR_DAILY_RUN`, `RUNNING`, `PAUSED_FOR_CAPTCHA`, `PAUSED_FOR_AUTHENTICATION`, `RECOVERING`, `TARGET_COMPLETED`, `PROBLEM_POOL_EXHAUSTED`, `FAILED`), last execution time, and next eligible execution date.
  - **Account Manager**, **Test One Problem**, **Submission Review Panel** (`submission/`), live batch progress, weekly statistics, daily markdown reports, and **Settings**.
- **Educational Submission & Audit Module (`submission/`)**:
  - Supports static C validation, optional local GCC/Clang compilation testing, explicit user approval nonces, persistent `submission_audit_log`, and timeout recovery (`Recover / Check Result` without re-submitting).
- **CAPTCHA & Safety First**:
  - Never bypasses CAPTCHA, Cloudflare, contest restrictions, or rate limits (`HTTP 429`). If human verification appears, Chrome stays open while automation pauses in `PAUSED_FOR_CAPTCHA` until you complete verification and resume.
  - API keys and Chrome session cookies/profiles stay local (excluded via `.gitignore`).

## Project Structure

```text
leetcode-autopilot/
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
├── setup.bat
├── login.bat
├── run.bat
├── dashboard.bat
├── schedule.bat
├── remove_schedule.bat
├── src/
│   ├── ai_engine.py         # AI C code generation, repair & static validation
│   ├── browser.py           # Persistent isolated Chrome contexts & CAPTCHA pause
│   ├── cli.py               # CLI entrypoints (run, run-all, status, test-one, etc.)
│   ├── config.py            # .env settings, safeguards & timezone helpers
│   ├── dashboard.py         # FastAPI dark dashboard & REST endpoints
│   ├── db.py                # SQLite schema, migrations & atomic daily lock
│   ├── leetcode_client.py   # Problem discovery, Monaco C verification & verdicts
│   ├── lock.py              # Process lock, stop/resume signal files
│   ├── logging_setup.py     # Secret-redacting rotating loggers
│   ├── notify.py            # Windows toast notifications
│   ├── reporter.py          # Daily markdown report generator (reports/*.md)
│   └── runner.py            # Adaptive workflow orchestrator & recovery
├── submission/
│   ├── submission_config.py
│   ├── submission_manager.py
│   ├── submission_status.py
│   └── submission_validator.py
└── tests/
    ├── test_core.py
    ├── test_master_update.py
    └── test_submission_module.py
```

## Quick Start (Windows)

### 1. First-Time Setup
Run `setup.bat` in the project directory:
```bat
setup.bat
```
This creates `.venv`, installs dependencies from `requirements.txt`, copies `.env.example` to `.env` if absent, and initializes SQLite migrations (`src.cli init-db`).

### 2. Configure Your AI Provider
Edit `.env` (or configure in the Dashboard **Settings** tab):

```ini
# OpenAI / OpenAI-Compatible
AI_PROVIDER=openai
AI_MODEL=gpt-4o-mini
OPENAI_API_KEY=your_key_here
OPENAI_BASE_URL=https://api.openai.com/v1

# Or Anthropic Claude
AI_PROVIDER=anthropic
AI_MODEL=claude-3-5-sonnet-latest
ANTHROPIC_API_KEY=your_key_here

# Or Google Gemini
AI_PROVIDER=gemini
AI_MODEL=gemini-2.5-flash
GEMINI_API_KEY=your_key_here
```

Optional adaptive safeguards in `.env`:
```ini
DAILY_TARGET_COUNT=5
DIFFICULTY_MODE=progressive
ALLOW_RETRIES=false
MAX_SAMPLE_FIX_ATTEMPTS=1
MAX_ATTEMPTS_PER_DAILY_RUN=20
MAX_CONSECUTIVE_GEN_FAILURES=3
MAX_NETWORK_RETRIES=3
MAX_EXECUTION_MINUTES=60
APP_TIMEZONE=Asia/Kolkata
```

### 3. One-Time LeetCode Login
```bat
login.bat
```
Or add and connect accounts via **Account Manager -> Connect / Login** in the dashboard. Sign in manually inside Chrome; cookies remain inside each account's local profile directory and are never pushed to GitHub.

### 4. Launch the Dashboard
```bat
dashboard.bat
```
Opens `http://127.0.0.1:8501`.

### 5. Run Manually via CLI
```bat
run.bat
```
Or target specific workflows with `.venv\Scripts\python.exe -m src.cli <command>`:
- `accounts` — list configured accounts and daily targets
- `status` — show today's accepted/attempted progress and session state
- `run [--source manual|scheduled|logon|startup] [--account-id ID]`
- `run-all [--source manual|scheduled|logon|startup]`
- `test-one [--account-id ID]` & `approve-test-one [--account-id ID]`
- `dashboard` — launch web UI

### 6. Configure Daily & Startup Automation
```bat
schedule.bat
```
Registers `LeetCodeAutopilotDaily` in Windows Task Scheduler (5:30 PM IST daily + user logon trigger with `StartWhenAvailable`). Remove anytime with:
```bat
remove_schedule.bat
```

## Running Tests

All automated tests mock external browser, network, AI, and LeetCode endpoints (no live submissions are sent):

```bat
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Session & Verification Recovery

If LeetCode requests human verification or your session expires:
1. Do **not** close the paused Chrome window when `PAUSED_FOR_CAPTCHA` is active.
2. Complete the verification or sign-in manually inside Chrome.
3. Click **Resume** in the dashboard (or run `.venv\Scripts\python.exe -m src.cli resume`).
4. If an interrupted submission already received a LeetCode submission ID, use **Recover / Check Result** instead of re-submitting.
