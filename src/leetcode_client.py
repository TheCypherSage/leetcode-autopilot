"""LeetCode browser client: problem discovery, C editor automation, Run tests, Submit, and verdict detection."""

from __future__ import annotations

import html
import logging
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any

from playwright.sync_api import Page, Response

from src.browser import ChallengeBlockedError, detect_human_challenge
from src.config import LEETCODE_LANGUAGE_NAME, LEETCODE_LANGUAGE_SLUG, MONACO_LANGUAGE_ID

logger = logging.getLogger("leetcode_autopilot.leetcode")


class LanguageSelectionError(RuntimeError):
    """Raised when LeetCode cannot be switched to or verified in C."""


class ContestRestrictedError(RuntimeError):
    """Raised when a contest URL/context is detected; automated contest submissions are blocked."""


class RateLimitError(RuntimeError):
    """Raised when LeetCode responds with HTTP 429 or explicit rate-limiting."""


class TransientNetworkError(RuntimeError):
    """Raised on temporary network/5xx errors that can be retried with bounded backoff."""


@dataclass
class ProblemCandidate:
    problem_id: str
    title_slug: str
    title: str
    difficulty: str
    ac_rate: float
    problem_url: str


@dataclass
class ProblemDetails:
    problem_id: str
    title_slug: str
    title: str
    difficulty: str
    problem_url: str
    statement_text: str
    c_starter_code: str
    sample_tests: str


@dataclass
class ExecutionResult:
    verdict: str
    passed: bool
    submission_id: str = ""
    submission_url: str = ""
    runtime_ms: str = ""
    memory_mb: str = ""
    error_details: str = ""
    raw_output: str = ""


def _html_to_text(raw_html: str) -> str:
    if not raw_html:
        return ""
    text = re.sub(r"<\s*br\s*/?>", "\n", raw_html, flags=re.IGNORECASE)
    text = re.sub(r"</(?:p|div|li|pre|h\d)>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<li[^>]*>", "- ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def plan_difficulty_targets(
    *,
    total_accepted: int,
    count: int,
    difficulty_mode: str,
) -> list[str]:
    """Compute target difficulty sequence with gradual Easy->Medium progression."""
    mode = (difficulty_mode or "progressive").lower().strip()
    if count <= 0:
        return []

    if mode == "easy_only":
        return ["Easy"] * count

    if mode == "easy_medium":
        easy_n = max(1, (count * 3 + 2) // 5)
        med_n = max(0, count - easy_n)
        return (["Easy"] * easy_n + ["Medium"] * med_n)[:count]

    if mode == "balanced":
        easy_n = max(1, count // 2)
        med_n = max(0, count - easy_n - (1 if count >= 5 else 0))
        hard_n = max(0, count - easy_n - med_n)
        return (["Easy"] * easy_n + ["Medium"] * med_n + ["Hard"] * hard_n)[:count]

    # progressive mode based on cumulative solved count
    if total_accepted < 15:
        easy_ratio = 0.8
        hard_n = 0
    elif total_accepted < 40:
        easy_ratio = 0.6
        hard_n = 0
    elif total_accepted < 80:
        easy_ratio = 0.4
        hard_n = 0
    else:
        easy_ratio = 0.3
        hard_n = 1 if count >= 5 else 0

    easy_n = max(1 if count >= 2 else count, round(count * easy_ratio))
    easy_n = min(easy_n, count - hard_n)
    med_n = max(0, count - easy_n - hard_n)
    return (["Easy"] * easy_n + ["Medium"] * med_n + ["Hard"] * hard_n)[:count]


def fetch_unsolved_candidates(
    page: Page,
    *,
    excluded_slugs: set[str],
    difficulty_targets: list[str],
    max_pages: int = 8,
) -> list[ProblemCandidate]:
    """Query LeetCode GraphQL for free, unsolved algorithm problems matching target difficulties."""
    blocked, reason = detect_human_challenge(page)
    if blocked:
        raise ChallengeBlockedError(reason)

    needed_by_diff: dict[str, int] = {}
    for d in difficulty_targets:
        needed_by_diff[d] = needed_by_diff.get(d, 0) + 1

    picked: list[ProblemCandidate] = []
    seen_slugs = set(excluded_slugs)

    for diff_label in ("Easy", "Medium", "Hard"):
        target_for_diff = needed_by_diff.get(diff_label, 0)
        if target_for_diff <= 0:
            continue

        diff_upper = diff_label.upper()
        candidates_for_diff: list[ProblemCandidate] = []
        # Scan up to max_pages pages so skipped/failed problems never prematurely exhaust discovery
        for page_idx in range(max_pages):
            skip = page_idx * 50
            try:
                data = page.evaluate(
                    """async ({ diffUpper, skip }) => {
                        try {
                            const resp = await fetch('/graphql', {
                                method: 'POST',
                                headers: { 'Content-Type': 'application/json' },
                                credentials: 'include',
                                body: JSON.stringify({
                                    query: `query problemsetQuestionList($categorySlug: String, $limit: Int, $skip: Int, $filters: QuestionListFilterInput) {
                                        problemsetQuestionList: questionList(
                                            categorySlug: $categorySlug
                                            limit: $limit
                                            skip: $skip
                                            filters: $filters
                                        ) {
                                            total: totalNum
                                            questions: data {
                                                acRate
                                                difficulty
                                                frontendQuestionId: questionFrontendId
                                                paidOnly: isPaidOnly
                                                status
                                                title
                                                titleSlug
                                            }
                                        }
                                    }`,
                                    variables: {
                                        categorySlug: "algorithms",
                                        limit: 50,
                                        skip: skip,
                                        filters: { difficulty: diffUpper }
                                    }
                                })
                            });
                            if (!resp.ok) {
                                return { ok: false, status: resp.status };
                            }
                            const json = await resp.json();
                            return { ok: true, list: json?.data?.problemsetQuestionList || null };
                        } catch (err) {
                            return { ok: false, status: 0, error: String(err) };
                        }
                    }""",
                    {"diffUpper": diff_upper, "skip": skip},
                )
            except Exception as exc:
                raise TransientNetworkError(f"GraphQL request failed on page {page_idx}: {exc}") from exc

            status_code = int(data.get("status") or 0)
            if status_code == 429:
                raise RateLimitError("LeetCode GraphQL rate limit (HTTP 429) reached.")
            if not data.get("ok"):
                if status_code == 0 or status_code >= 500:
                    raise TransientNetworkError(
                        f"Temporary GraphQL error HTTP {status_code}: {data.get('error', '')}"
                    )
                logger.warning("Failed to fetch %s problem list page skip=%s: %s", diff_label, skip, data)
                break
            if not data.get("list"):
                logger.warning("Empty %s problem list payload at skip=%s", diff_label, skip)
                break

            questions = data["list"].get("questions") or []
            if not questions:
                break

            for q in questions:
                slug = str(q.get("titleSlug") or "").strip()
                if not slug or slug in seen_slugs:
                    continue
                if q.get("paidOnly"):
                    continue
                # LeetCode returns status === 'ac' for already solved problems on the account
                if str(q.get("status") or "").lower() == "ac":
                    continue
                candidates_for_diff.append(
                    ProblemCandidate(
                        problem_id=str(q.get("frontendQuestionId") or ""),
                        title_slug=slug,
                        title=str(q.get("title") or slug),
                        difficulty=str(q.get("difficulty") or diff_label),
                        ac_rate=float(q.get("acRate") or 0.0),
                        problem_url=f"https://leetcode.com/problems/{slug}/description/",
                    )
                )

            if len(candidates_for_diff) >= target_for_diff * 4:
                break

        # Prefer higher-acceptance problems first (better clarity / fewer broken prompts) with light shuffle among top pool
        candidates_for_diff.sort(key=lambda c: c.ac_rate, reverse=True)
        pool = candidates_for_diff[: max(target_for_diff * 3, 12)]
        random.shuffle(pool)
        selected = pool[:target_for_diff]
        for item in selected:
            seen_slugs.add(item.title_slug)
            picked.append(item)

    # Top up with Easy/Medium if a difficulty bucket came up short
    total_target = len(difficulty_targets)
    if len(picked) < total_target:
        for fallback_diff in ("EASY", "MEDIUM"):
            if len(picked) >= total_target:
                break
            data = page.evaluate(
                """async ({ diffUpper }) => {
                    const resp = await fetch('/graphql', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        credentials: 'include',
                        body: JSON.stringify({
                            query: `query problemsetQuestionList($categorySlug: String, $limit: Int, $skip: Int, $filters: QuestionListFilterInput) {
                                problemsetQuestionList: questionList(
                                    categorySlug: $categorySlug
                                    limit: $limit
                                    skip: $skip
                                    filters: $filters
                                ) {
                                    questions: data {
                                        acRate
                                        difficulty
                                        frontendQuestionId: questionFrontendId
                                        paidOnly: isPaidOnly
                                        status
                                        title
                                        titleSlug
                                    }
                                }
                            }`,
                            variables: {
                                categorySlug: "algorithms",
                                limit: 60,
                                skip: 0,
                                filters: { difficulty: diffUpper }
                            }
                        })
                    });
                    if (!resp.ok) return { ok: false };
                    const json = await resp.json();
                    return { ok: true, list: json?.data?.problemsetQuestionList || null };
                }""",
                {"diffUpper": fallback_diff},
            )
            questions = (data.get("list") or {}).get("questions") or []
            for q in questions:
                if len(picked) >= total_target:
                    break
                slug = str(q.get("titleSlug") or "").strip()
                if not slug or slug in seen_slugs or q.get("paidOnly"):
                    continue
                if str(q.get("status") or "").lower() == "ac":
                    continue
                seen_slugs.add(slug)
                picked.append(
                    ProblemCandidate(
                        problem_id=str(q.get("frontendQuestionId") or ""),
                        title_slug=slug,
                        title=str(q.get("title") or slug),
                        difficulty=str(q.get("difficulty") or fallback_diff.title()),
                        ac_rate=float(q.get("acRate") or 0.0),
                        problem_url=f"https://leetcode.com/problems/{slug}/description/",
                    )
                )

    return picked[:total_target]


def open_problem_page(page: Page, problem_url: str) -> None:
    """Navigate to a LeetCode problem URL and verify no human-verification gate appeared."""
    try:
        page.goto(problem_url, wait_until="domcontentloaded", timeout=45000)
    except Exception as exc:
        msg = str(exc)
        if any(tok in msg for tok in ("Timeout", "ERR_", "net::", "Navigation", "Target closed")):
            raise TransientNetworkError(f"Problem navigation error: {exc}") from exc
        raise
    page.wait_for_timeout(1500)

    blocked, reason = detect_human_challenge(page)
    if blocked:
        raise ChallengeBlockedError(reason)


def open_and_read_problem(page: Page, candidate: ProblemCandidate) -> ProblemDetails | None:
    """Navigate to problem page, verify no challenge, and extract statement + C starter code."""
    open_problem_page(page, candidate.problem_url)

    qdata = page.evaluate(
        """async ({ slug }) => {
            const resp = await fetch('/graphql', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                credentials: 'include',
                body: JSON.stringify({
                    query: `query questionData($titleSlug: String!) {
                        question(titleSlug: $titleSlug) {
                            questionId
                            questionFrontendId
                            title
                            titleSlug
                            content
                            difficulty
                            exampleTestcaseList
                            sampleTestCase
                            codeSnippets {
                                lang
                                langSlug
                                code
                            }
                        }
                    }`,
                    variables: { titleSlug: slug }
                })
            });
            if (!resp.ok) return { ok: false, status: resp.status };
            const json = await resp.json();
            return { ok: true, question: json?.data?.question || null };
        }""",
        {"slug": candidate.title_slug},
    )

    question = qdata.get("question")
    if not qdata.get("ok") or not question:
        logger.warning("Could not load questionData for %s: %s", candidate.title_slug, qdata)
        return None

    snippets = question.get("codeSnippets") or []
    c_snippet = ""
    for snip in snippets:
        if str(snip.get("langSlug") or "").lower() == LEETCODE_LANGUAGE_SLUG:
            c_snippet = str(snip.get("code") or "")
            break

    if not c_snippet.strip():
        logger.info(
            "Skipping %s because LeetCode '%s' (langSlug='%s') snippet is unavailable.",
            candidate.title_slug,
            LEETCODE_LANGUAGE_NAME,
            LEETCODE_LANGUAGE_SLUG,
        )
        return None

    statement_text = _html_to_text(str(question.get("content") or ""))
    examples = question.get("exampleTestcaseList") or []
    if examples:
        sample_tests = "\n---\n".join(str(ex) for ex in examples)
    else:
        sample_tests = str(question.get("sampleTestCase") or "")

    return ProblemDetails(
        problem_id=str(question.get("questionFrontendId") or candidate.problem_id),
        title_slug=candidate.title_slug,
        title=str(question.get("title") or candidate.title),
        difficulty=str(question.get("difficulty") or candidate.difficulty),
        problem_url=candidate.problem_url,
        statement_text=statement_text,
        c_starter_code=c_snippet,
        sample_tests=sample_tests,
    )


def _validate_language_probe(probe: dict[str, str], *, context: str = "editor") -> None:
    """Validate that both UI and Monaco editor report pure C ('c'), never C++/Python/Java."""
    monaco_lang = str(probe.get("monacoLang") or "").lower().strip()
    dom_mode = str(probe.get("domMode") or "").lower().strip()
    ui_lang = str(probe.get("uiLang") or "").strip()

    if ui_lang and ui_lang != LEETCODE_LANGUAGE_NAME:
        raise LanguageSelectionError(
            f"[{context}] LeetCode UI language is '{ui_lang}', expected '{LEETCODE_LANGUAGE_NAME}'. "
            "Stopping rather than running or submitting in another language."
        )
    if monaco_lang and monaco_lang != MONACO_LANGUAGE_ID:
        raise LanguageSelectionError(
            f"[{context}] Monaco editor language ID is '{monaco_lang}', expected '{MONACO_LANGUAGE_ID}'. "
            "Stopping rather than running or submitting in another language."
        )
    if dom_mode and dom_mode != MONACO_LANGUAGE_ID:
        raise LanguageSelectionError(
            f"[{context}] Monaco editor DOM mode is '{dom_mode}', expected '{MONACO_LANGUAGE_ID}'. "
            "Stopping rather than running or submitting in another language."
        )
    if not (ui_lang == LEETCODE_LANGUAGE_NAME or monaco_lang == MONACO_LANGUAGE_ID or dom_mode == MONACO_LANGUAGE_ID):
        raise LanguageSelectionError(
            f"[{context}] Could not confirm '{LEETCODE_LANGUAGE_NAME}' ('{MONACO_LANGUAGE_ID}') "
            "is selected in the Monaco editor. Stopping safely."
        )


def _read_editor_language_probe(page: Page) -> dict[str, str]:
    """Read active UI language label and Monaco model/DOM language ID from the page."""
    result = page.evaluate(
        """() => {
            let monacoLang = '';
            try {
                if (window.monaco && window.monaco.editor) {
                    const models = window.monaco.editor.getModels();
                    if (models && models.length > 0) {
                        const m = models[0];
                        if (typeof m.getLanguageId === 'function') {
                            monacoLang = m.getLanguageId();
                        } else if (typeof m.getModeId === 'function') {
                            monacoLang = m.getModeId();
                        }
                    }
                }
            } catch (e) {}

            const domEl = document.querySelector('.monaco-editor');
            const domMode = domEl ? (domEl.getAttribute('data-mode-id') || '') : '';

            const known = new Set([
                'C++', 'Java', 'Python', 'Python3', 'C', 'C#', 'JavaScript',
                'TypeScript', 'PHP', 'Swift', 'Kotlin', 'Dart', 'Go', 'Ruby',
                'Scala', 'Rust', 'Racket', 'Erlang', 'Elixir'
            ]);
            let uiLang = '';
            for (const b of document.querySelectorAll('button')) {
                const txt = (b.innerText || '').trim().split('\\n')[0].trim();
                if (known.has(txt)) {
                    b.setAttribute('data-autopilot-lang-btn', '1');
                    uiLang = txt;
                    break;
                }
            }
            return {
                monacoLang: String(monacoLang || ''),
                domMode: String(domMode || ''),
                uiLang: String(uiLang || ''),
            };
        }"""
    )
    return result if isinstance(result, dict) else {}


def verify_c_language_selected(page: Page, *, context: str = "editor") -> None:
    """Verify LeetCode UI and Monaco editor are actively set to C, or raise LanguageSelectionError."""
    probe = _read_editor_language_probe(page)
    _validate_language_probe(probe, context=context)


def select_c_language(page: Page) -> bool:
    """Ensure the LeetCode code editor is switched to C (langSlug='c') and verified in Monaco."""
    blocked, reason = detect_human_challenge(page)
    if blocked:
        raise ChallengeBlockedError(reason)
    page.wait_for_selector(".monaco-editor", timeout=25000)
    page.wait_for_timeout(800)

    probe = _read_editor_language_probe(page)
    try:
        _validate_language_probe(probe, context="initial_check")
        return True
    except LanguageSelectionError:
        pass

    ui_lang = str(probe.get("uiLang") or "").strip()
    if not ui_lang:
        raise LanguageSelectionError(
            "Could not locate LeetCode language selector button to switch editor to C (langSlug='c')."
        )

    page.locator('[data-autopilot-lang-btn="1"]').first.click()
    page.wait_for_timeout(600)

    clicked = page.evaluate(
        """(targetLang) => {
            const candidates = Array.from(
                document.querySelectorAll('[role="menuitem"], [role="option"], div[class*="cursor-pointer"], li, button')
            );
            for (const el of candidates) {
                const txt = (el.innerText || '').trim();
                if (txt === targetLang) {
                    el.click();
                    return true;
                }
            }
            return false;
        }""",
        LEETCODE_LANGUAGE_NAME,
    )
    if not clicked:
        raise LanguageSelectionError(
            f"Language '{LEETCODE_LANGUAGE_NAME}' (langSlug='{LEETCODE_LANGUAGE_SLUG}') was not found in LeetCode's language menu."
        )

    deadline = time.monotonic() + 5.0
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        page.wait_for_timeout(450)
        try:
            verify_c_language_selected(page, context="post_select")
            return True
        except LanguageSelectionError as exc:
            last_err = exc

    raise LanguageSelectionError(
        str(last_err)
        if last_err
        else f"Failed to verify '{LEETCODE_LANGUAGE_NAME}' in Monaco editor after selecting it."
    )


def inject_c_code_into_editor(page: Page, c_code: str) -> None:
    """Place the generated C solution into LeetCode's Monaco editor reliably after verifying C."""
    page.wait_for_selector(".monaco-editor", timeout=20000)
    verify_c_language_selected(page, context="before_inject")

    # Primary method: Monaco editor model API (updates React state cleanly without auto-indent glitches)
    applied = page.evaluate(
        """(code) => {
            try {
                if (window.monaco && window.monaco.editor) {
                    const models = window.monaco.editor.getModels();
                    if (models && models.length > 0) {
                        models[0].setValue(code);
                        return models[0].getValue() === code;
                    }
                }
            } catch (e) {}
            return false;
        }""",
        c_code,
    )
    if applied:
        page.wait_for_timeout(500)
        return

    # Fallback: focus Monaco editor, select all, clear, and paste via DataTransfer/clipboard
    editor = page.locator(".monaco-editor .view-lines").first
    editor.click()
    page.keyboard.press("Control+A")
    page.keyboard.press("Backspace")
    page.wait_for_timeout(200)

    # Grant clipboard permission on origin and paste cleanly
    try:
        page.context.grant_permissions(["clipboard-read", "clipboard-write"], origin="https://leetcode.com")
        page.evaluate("(txt) => navigator.clipboard.writeText(txt)", c_code)
        page.keyboard.press("Control+V")
        page.wait_for_timeout(600)
    except Exception:
        page.keyboard.insert_text(c_code)
        page.wait_for_timeout(600)


def _format_check_error(payload: dict[str, Any]) -> str:
    parts: list[str] = []
    for key in ("full_compile_error", "compile_error", "full_runtime_error", "runtime_error"):
        val = str(payload.get(key) or "").strip()
        if val:
            parts.append(val)
    last_tc = str(payload.get("last_testcase") or "").strip()
    expected = payload.get("expected_output") or payload.get("expected_code_answer")
    actual = payload.get("code_output") or payload.get("code_answer")
    if last_tc:
        parts.append(f"Input: {last_tc}")
    if expected is not None and str(expected).strip():
        parts.append(f"Expected: {expected}")
    if actual is not None and str(actual).strip():
        parts.append(f"Output: {actual}")
    return "\n".join(parts)[:1200]


def run_sample_tests(page: Page, title_slug: str, timeout_seconds: int = 45) -> ExecutionResult:
    """Verify Monaco is set to C, click LeetCode's Run button, and wait for sample test results."""
    blocked, reason = detect_human_challenge(page)
    if blocked:
        raise ChallengeBlockedError(reason)
    verify_c_language_selected(page, context="before_run")

    captured_checks: list[dict[str, Any]] = []
    interpret_ids: list[str] = []

    def on_response(resp: Response) -> None:
        url = resp.url
        try:
            if f"/problems/{title_slug}/interpret_solution/" in url and resp.status == 200:
                data = resp.json()
                if data.get("interpret_id"):
                    interpret_ids.append(str(data["interpret_id"]))
            elif "/submissions/detail/" in url and "/check/" in url and resp.status == 200:
                data = resp.json()
                captured_checks.append(data)
        except Exception:
            pass

    page.on("response", on_response)
    try:
        run_btn = page.locator('[data-e2e-locator="console-run-button"]')
        if run_btn.count() == 0:
            run_btn = page.locator('button:has-text("Run")')
        if run_btn.count() == 0:
            return ExecutionResult(
                verdict="Run Error",
                passed=False,
                error_details="Could not locate LeetCode 'Run' button on page.",
            )

        run_btn.first.click()

        deadline = time.monotonic() + timeout_seconds
        final_payload: dict[str, Any] | None = None
        while time.monotonic() < deadline:
            blocked, reason = detect_human_challenge(page)
            if blocked:
                raise ChallengeBlockedError(reason)

            for item in reversed(captured_checks):
                if str(item.get("state") or "").upper() == "SUCCESS":
                    final_payload = item
                    break
            if final_payload is not None:
                break
            page.wait_for_timeout(800)

        if final_payload is not None:
            status_msg = str(final_payload.get("status_msg") or "Unknown")
            correct = bool(final_payload.get("correct_answer")) and status_msg == "Accepted"
            err_details = "" if correct else _format_check_error(final_payload)
            return ExecutionResult(
                verdict=status_msg,
                passed=correct,
                submission_id=interpret_ids[-1] if interpret_ids else "",
                runtime_ms=str(final_payload.get("status_runtime") or ""),
                memory_mb=str(final_payload.get("status_memory") or ""),
                error_details=err_details,
                raw_output=str(final_payload.get("code_answer") or "")[:500],
            )

        return ExecutionResult(
            verdict="Timeout",
            passed=False,
            error_details="Timed out waiting for LeetCode sample test result.",
        )
    finally:
        try:
            page.remove_listener("response", on_response)
        except Exception:
            pass


def submit_and_wait_verdict(
    page: Page,
    title_slug: str,
    timeout_seconds: int = 75,
    on_judging: Any = None,
) -> ExecutionResult:
    """Verify Monaco is set to C, click LeetCode's official Submit button, and wait for the real verdict."""
    if "/contest/" in (page.url or "").lower():
        raise ContestRestrictedError("Contest URL detected. Refusing automated submission during contests.")

    blocked, reason = detect_human_challenge(page)
    if blocked:
        raise ChallengeBlockedError(reason)
    verify_c_language_selected(page, context="before_submit")

    captured_checks: list[dict[str, Any]] = []
    submission_ids: list[str] = []
    judging_notified = False

    def on_response(resp: Response) -> None:
        url = resp.url
        try:
            if f"/problems/{title_slug}/submit/" in url and resp.status in (200, 201):
                data = resp.json()
                if data.get("submission_id"):
                    submission_ids.append(str(data["submission_id"]))
            elif "/submissions/detail/" in url and "/check/" in url and resp.status == 200:
                data = resp.json()
                captured_checks.append(data)
        except Exception:
            pass

    page.on("response", on_response)
    try:
        submit_btn = page.locator('[data-e2e-locator="console-submit-button"]')
        if submit_btn.count() == 0:
            submit_btn = page.locator('button:has-text("Submit")')
        if submit_btn.count() == 0:
            return ExecutionResult(
                verdict="Not Submitted",
                passed=False,
                error_details="Could not locate LeetCode 'Submit' button on page.",
            )

        submit_btn.first.click()

        deadline = time.monotonic() + timeout_seconds
        final_payload: dict[str, Any] | None = None
        while time.monotonic() < deadline:
            if submission_ids and not judging_notified:
                judging_notified = True
                if callable(on_judging):
                    on_judging(submission_ids[-1])

            blocked, reason = detect_human_challenge(page)
            if blocked:
                raise ChallengeBlockedError(
                    reason,
                    submission_id=submission_ids[-1] if submission_ids else "",
                )

            for item in reversed(captured_checks):
                if str(item.get("state") or "").upper() == "SUCCESS":
                    final_payload = item
                    break
            if final_payload is not None:
                break
            page.wait_for_timeout(1000)

        sub_id = submission_ids[-1] if submission_ids else ""
        sub_url = f"https://leetcode.com/submissions/detail/{sub_id}/" if sub_id else ""

        if final_payload is not None:
            status_msg = str(final_payload.get("status_msg") or "Unknown")
            accepted = status_msg == "Accepted"
            err_details = "" if accepted else _format_check_error(final_payload)
            total_ok = final_payload.get("total_correct")
            total_all = final_payload.get("total_testcases")
            if not accepted and total_ok is not None and total_all is not None:
                err_details = f"Passed {total_ok}/{total_all} test cases.\n{err_details}".strip()
            return ExecutionResult(
                verdict=status_msg,
                passed=accepted,
                submission_id=str(final_payload.get("submission_id") or sub_id),
                submission_url=sub_url,
                runtime_ms=str(final_payload.get("status_runtime") or ""),
                memory_mb=str(final_payload.get("status_memory") or ""),
                error_details=err_details,
            )

        return ExecutionResult(
            verdict="Unverified (Timeout)",
            passed=False,
            submission_id=sub_id,
            submission_url=sub_url,
            error_details="Submission was triggered, but LeetCode did not return a final verdict before timeout.",
        )
    finally:
        try:
            page.remove_listener("response", on_response)
        except Exception:
            pass


def check_existing_submission_verdict(
    page: Page,
    submission_id: str,
    timeout_seconds: int = 45,
) -> ExecutionResult:
    """Open LeetCode's official submission detail page and read the rendered verdict without re-submitting."""
    sub_id = str(submission_id).strip()
    sub_url = f"https://leetcode.com/submissions/detail/{sub_id}/" if sub_id else ""
    if not sub_id:
        return ExecutionResult(
            verdict="Unverified",
            passed=False,
            error_details="No submission_id available to verify.",
        )

    captured_checks: list[dict[str, Any]] = []

    def on_response(resp: Response) -> None:
        if f"/submissions/detail/{sub_id}/check/" in resp.url and resp.status == 200:
            try:
                captured_checks.append(resp.json())
            except Exception:
                pass

    page.on("response", on_response)
    try:
        page.goto(sub_url, wait_until="domcontentloaded", timeout=45000)
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            blocked, reason = detect_human_challenge(page)
            if blocked:
                raise ChallengeBlockedError(reason, submission_id=sub_id)

            for payload in reversed(captured_checks):
                if str(payload.get("state") or "").upper() == "SUCCESS":
                    status_msg = str(payload.get("status_msg") or "Unknown")
                    accepted = status_msg == "Accepted"
                    err_details = "" if accepted else _format_check_error(payload)
                    total_ok = payload.get("total_correct")
                    total_all = payload.get("total_testcases")
                    if not accepted and total_ok is not None and total_all is not None:
                        err_details = f"Passed {total_ok}/{total_all} test cases.\n{err_details}".strip()
                    return ExecutionResult(
                        verdict=status_msg,
                        passed=accepted,
                        submission_id=str(payload.get("submission_id") or sub_id),
                        submission_url=sub_url,
                        runtime_ms=str(payload.get("status_runtime") or ""),
                        memory_mb=str(payload.get("status_memory") or ""),
                        error_details=err_details,
                    )

            # Fallback: inspect official rendered submission page DOM
            dom_info = page.evaluate(
                """() => {
                    const resultEl = document.querySelector('[data-e2e-locator="submission-result"]');
                    const body = (document.body && document.body.innerText) || '';
                    const known = ['Accepted', 'Wrong Answer', 'Time Limit Exceeded', 'Memory Limit Exceeded', 'Runtime Error', 'Compile Error', 'Output Limit Exceeded'];
                    let verdict = resultEl ? (resultEl.innerText || '').trim() : '';
                    if (!verdict) {
                        for (const k of known) {
                            if (body.includes(k)) { verdict = k; break; }
                        }
                    }
                    const rtMatch = body.match(/(\\d+\\s*ms)/i);
                    const memMatch = body.match(/([\\d.]+\\s*MB)/i);
                    return {
                        verdict,
                        runtime: rtMatch ? rtMatch[1] : '',
                        memory: memMatch ? memMatch[1] : '',
                    };
                }"""
            )
            if isinstance(dom_info, dict) and dom_info.get("verdict"):
                verdict_str = str(dom_info["verdict"]).strip()
                return ExecutionResult(
                    verdict=verdict_str,
                    passed=(verdict_str == "Accepted"),
                    submission_id=sub_id,
                    submission_url=sub_url,
                    runtime_ms=str(dom_info.get("runtime") or ""),
                    memory_mb=str(dom_info.get("memory") or ""),
                )

            page.wait_for_timeout(1000)

        return ExecutionResult(
            verdict="Unverified (Timeout)",
            passed=False,
            submission_id=sub_id,
            submission_url=sub_url,
            error_details="Timed out waiting for official submission detail page verdict.",
        )
    finally:
        try:
            page.remove_listener("response", on_response)
        except Exception:
            pass
