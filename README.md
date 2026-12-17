# LeetCode Autopilot (C)

A local Windows automation application that automatically selects, solves, sample-tests, and submits **5 new LeetCode problems every day in C** using a persistent local Google Chrome profile, Playwright, SQLite, configurable AI providers, and a modern dark web dashboard.

## Key Features

- **Persistent Local Chrome Profile (`data/browser_profile/`)**: Sign in once manually in a visible Chrome browser; cookies and session state persist across runs without ever storing your password.
- **Pure C Solutions**: Generates ANSI/C11 code matching LeetCode's exact starter signature and structs, validates C syntax, runs LeetCode's sample tests first, and repairs errors automatically before submitting.
- **Real Verdict Tracking**: Submits through LeetCode's normal browser UI and records the actual verdict (`Accepted`, `Wrong Answer`, `Runtime Error`, `Time Limit Exceeded`, `Compile Error`, etc.), runtime, memory, and submission ID.
- **Configurable AI Engine**: Supports OpenAI / OpenAI-compatible endpoints, Anthropic Claude, and Google Gemini via `.env` or the Dashboard Settings page.
- **SQLite History & Daily Reports**: Tracks every problem attempt and run in `data/leetcode_autopilot.db` and writes daily markdown reports to `reports/YYYY-MM-DD.md`.
- **Windows Task Scheduler & Desktop Notifications**: Runs daily at **8:00 AM IST (`Asia/Kolkata`)** and sends Windows notifications on completion or if human action (login/CAPTCHA) is needed.
- **Safety First**: Never bypasses CAPTCHA or Cloudflare challenges—if one appears, it pauses and notifies you. Prevents overlapping runs and duplicate submissions.

## Project Structure

```text
leetcode-autopilot/
├── .env.example
├── README.md
├── requirements.txt
├── setup.bat
├── login.bat
├── run.bat
├── dashboard.bat
├── schedule.bat
├── remove_schedule.bat
├── data/
│   ├── browser_profile/
│   └── leetcode_autopilot.db
├── logs/
├── reports/
├── src/
│   ├── ai_engine.py
│   ├── browser.py
│   ├── cli.py
│   ├── config.py
│   ├── dashboard.py
│   ├── db.py
│   ├── leetcode_client.py
│   ├── lock.py
│   ├── logging_setup.py
│   ├── notify.py
│   ├── reporter.py
│   └── runner.py
└── tests/
    └── test_core.py
```

## Quick Start (Windows)

### 1. First-Time Setup
Run `setup.bat` in the project directory:
```bat
setup.bat
```
This creates `.venv`, installs dependencies, copies `.env.example` to `.env` if needed, and initializes SQLite.

### 2. Configure Your AI API Key
Open `.env` and set your preferred provider and API key (or configure it later in the Dashboard **Settings** tab):

- **OpenAI / OpenAI-Compatible**:
  ```ini
  AI_PROVIDER=openai
  AI_MODEL=gpt-4o-mini
  OPENAI_API_KEY=your_key_here
  OPENAI_BASE_URL=https://api.openai.com/v1
  ```
- **Anthropic Claude**:
  ```ini
  AI_PROVIDER=anthropic
  AI_MODEL=claude-3-5-sonnet-latest
  ANTHROPIC_API_KEY=your_key_here
  ```
- **Google Gemini**:
  ```ini
  AI_PROVIDER=gemini
  AI_MODEL=gemini-2.5-flash
  GEMINI_API_KEY=your_key_here
  ```

### 3. One-Time LeetCode Login
```bat
login.bat
```
A visible local Chrome window opens to LeetCode. Sign in manually (Google, GitHub, or email). Keep the window open until the terminal confirms login is saved into `data/browser_profile/`.

### 4. Launch the Dashboard
```bat
dashboard.bat
```
Opens `http://127.0.0.1:8501` where you can view today's `0/5`–`5/5` progress, selected problems, verdicts, weekly charts, run history, markdown reports, **Start Now / Stop Run**, and **Settings**.

### 5. Run Manually
```bat
run.bat
```

### 6. Enable Daily 8:00 AM IST Automation
```bat
schedule.bat
```
To remove the scheduled task later:
```bat
remove_schedule.bat
```

## Session Recovery

If your LeetCode cookies expire or a CAPTCHA/Cloudflare check appears:
1. Make sure no other Autopilot Chrome window is open.
2. Run `login.bat` (or click **Login Chrome** in the dashboard).
3. Sign in or complete verification manually inside the Chrome window.
4. Click **Verify Login** or run `run.bat`.
