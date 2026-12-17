"""Daily markdown report generation in reports/YYYY-MM-DD.md."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config import REPORTS_DIR, ensure_directories, now_in_app_tz


def generate_daily_report(
    *,
    run_date: str,
    attempts: list[dict[str, Any]],
    run_status: str,
    blockers: list[str] | None = None,
    tz_name: str = "Asia/Kolkata",
    account_id: int | None = None,
    account_name: str = "",
    is_default_account: bool = True,
) -> Path:
    """Write or refresh reports/YYYY-MM-DD.md (and per-account report when account_id is given)."""
    ensure_directories()
    if account_id is not None and not is_default_account:
        report_path = REPORTS_DIR / f"{run_date}_account_{account_id}.md"
    else:
        report_path = REPORTS_DIR / f"{run_date}.md"
    generated_at = now_in_app_tz(tz_name).strftime("%Y-%m-%d %H:%M:%S %Z")

    accepted_slugs = {
        a["title_slug"] for a in attempts if str(a.get("verdict", "")) == "Accepted"
    }
    ready_slugs = {
        a["title_slug"]
        for a in attempts
        if str(a.get("verdict", "")) in ("Ready for Manual Submit", "Awaiting Submission Approval")
        or str(a.get("submission_status", "")) == "Awaiting Submission Approval"
    }
    total_problems = len({a["title_slug"] for a in attempts})

    lines: list[str] = [
        f"# LeetCode Autopilot Daily Report — {run_date}"
        + (f" ({account_name})" if account_name else ""),
        "",
        f"- **Generated At:** {generated_at}",
        *([f"- **Account:** {account_name} (ID `{account_id}`)"] if account_name else []),
        f"- **Run Status:** `{run_status}`",
        f"- **Problems Selected:** {total_problems}",
        f"- **Total Accepted Submissions:** {len(accepted_slugs)}",
        *([f"- **Ready for Manual Submit:** {len(ready_slugs)}"] if ready_slugs else []),
        "",
    ]

    if blockers:
        lines.append("## Blockers & Alerts")
        lines.append("")
        for b in blockers:
            lines.append(f"- {b}")
        lines.append("")

    lines.append("## Summary Table")
    lines.append("")
    lines.append("| # | Problem | Difficulty | Sample Test | Verdict | Runtime | Memory | Submission |")
    lines.append("|---|---|---|---|---|---|---|---|")

    for idx, att in enumerate(attempts, start=1):
        pid = att.get("problem_id", "")
        title = att.get("title", "")
        url = att.get("problem_url", "")
        diff = att.get("difficulty", "")
        sample_st = att.get("sample_test_status", "pending")
        verdict = att.get("verdict", "Pending")
        runtime = att.get("runtime_ms") or "-"
        memory = att.get("memory_mb") or "-"
        sub_id = att.get("submission_id") or "-"
        sub_url = att.get("submission_url") or ""
        sub_cell = f"[{sub_id}]({sub_url})" if sub_url else sub_id
        title_cell = f"[{pid}. {title}]({url})" if url else f"{pid}. {title}"
        lines.append(
            f"| {idx} | {title_cell} | {diff} | {sample_st} | **{verdict}** | {runtime} | {memory} | {sub_cell} |"
        )

    lines.append("")
    lines.append("## Problem Details & C Solutions")
    lines.append("")

    if not attempts:
        lines.append("_No problems were attempted during this run._")
        lines.append("")

    for idx, att in enumerate(attempts, start=1):
        pid = att.get("problem_id", "")
        title = att.get("title", "")
        url = att.get("problem_url", "")
        diff = att.get("difficulty", "")
        verdict = att.get("verdict", "Pending")
        lines.append(f"### {idx}. {pid}. {title} ({diff})")
        lines.append("")
        lines.append(f"- **Link:** {url}")
        lines.append(f"- **Sample Test Status:** `{att.get('sample_test_status', 'pending')}`")
        lines.append(f"- **Actual Verdict:** **{verdict}**")
        if att.get("submission_id"):
            lines.append(f"- **Submission ID:** `{att['submission_id']}`")
        if att.get("runtime_ms") or att.get("memory_mb"):
            lines.append(
                f"- **Performance:** Runtime `{att.get('runtime_ms') or '-'}` | Memory `{att.get('memory_mb') or '-'}`"
            )
        if att.get("complexity_notes"):
            lines.append("")
            lines.append("**Analysis & Edge Cases:**")
            lines.append("")
            for note_line in str(att["complexity_notes"]).splitlines():
                lines.append(f"> {note_line}")
        if att.get("error_details"):
            lines.append("")
            lines.append("**Errors / Details:**")
            lines.append("```text")
            lines.append(str(att["error_details"]).strip())
            lines.append("```")
        if att.get("c_solution"):
            lines.append("")
            lines.append("**Generated C Solution:**")
            lines.append("```c")
            lines.append(str(att["c_solution"]).rstrip())
            lines.append("```")
        lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
