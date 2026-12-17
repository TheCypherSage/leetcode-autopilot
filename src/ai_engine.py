"""Configurable AI provider adapter and pure-C solution generator/validator."""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from src.config import MAX_CORRECTION_ATTEMPTS, Settings

logger = logging.getLogger("leetcode_autopilot.ai")

FORBIDDEN_NON_C_PATTERNS = [
    (re.compile(r"\bstd::"), "Contains C++ 'std::' namespace usage."),
    (re.compile(r"\busing\s+namespace\b"), "Contains C++ 'using namespace'."),
    (re.compile(r"\bnamespace\s+[A-Za-z_]\w*\s*\{"), "Contains C++ namespace block."),
    (re.compile(r"\btemplate\s*<"), "Contains C++ template syntax."),
    (
        re.compile(
            r"#\s*include\s*<(?:iostream|vector|string|unordered_map|unordered_set|map|set|queue|stack|deque|algorithm|numeric|utility|memory|functional|sstream|bits/stdc\+\+\.h)>"
        ),
        "Includes C++ header; only standard C headers (e.g. <stdlib.h>, <string.h>, <stdbool.h>) are allowed.",
    ),
    (re.compile(r"\b(?:cout|cin|nullptr)\b"), "Contains C++ keyword/stream (cout/cin/nullptr); use NULL in C."),
    (re.compile(r"\bnew\s+[A-Za-z_]\w*(?:\s*\[|\s*\(|\s*\{)"), "Contains C++ 'new' operator; use malloc/calloc in C."),
    (re.compile(r"\bdelete\s*(?:\[\])?\s+[A-Za-z_]\w*"), "Contains C++ 'delete' operator; use free() in C."),
    (re.compile(r"\bclass\s+[A-Za-z_]\w*\s*\{"), "Contains C++/Java class definition."),
    (re.compile(r"\bpublic\s+class\b"), "Contains Java class definition."),
    (re.compile(r"^\s*def\s+[A-Za-z_]\w*\s*\(", re.MULTILINE), "Contains Python 'def' function."),
    (re.compile(r"\bint\s+main\s*\("), "Defines 'main()', which conflicts with LeetCode's C test harness."),
]


@dataclass
class GeneratedSolution:
    c_code: str
    approach: str
    time_complexity: str
    space_complexity: str
    edge_cases: list[str]
    raw_provider: str
    raw_model: str

    def complexity_summary(self) -> str:
        edges = "; ".join(self.edge_cases[:5]) if self.edge_cases else "Checked standard boundaries"
        return (
            f"Approach: {self.approach}\n"
            f"Time: {self.time_complexity} | Space: {self.space_complexity}\n"
            f"Edge cases: {edges}"
        )


@dataclass
class ValidationResult:
    valid: bool
    errors: list[str]
    warnings: list[str]
    compiler_checked: bool = False


class AIConfigError(RuntimeError):
    """Raised when AI provider credentials are missing or invalid."""


class AIProviderError(RuntimeError):
    """Raised when the AI provider returns an HTTP or parsing error."""


def extract_starter_function_names(starter_code: str) -> list[str]:
    """Extract likely top-level C function names from LeetCode C starter code."""
    if not starter_code:
        return []
    # Match C function definitions or declarations outside comments
    cleaned = re.sub(r"/\*.*?\*/", "", starter_code, flags=re.DOTALL)
    cleaned = re.sub(r"//.*", "", cleaned)
    matches = re.findall(
        r"(?:^|\n)\s*[A-Za-z_][\w\s\*]*?\b([A-Za-z_]\w*)\s*\([^;{}]*\)\s*\{",
        cleaned,
    )
    ignore = {"if", "for", "while", "switch", "sizeof", "return"}
    return [m for m in matches if m not in ignore]


def _strip_comments_and_strings(code: str) -> str:
    pattern = re.compile(
        r'//.*?$|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
        re.DOTALL | re.MULTILINE,
    )
    return pattern.sub(" ", code)


def validate_c_solution(c_code: str, starter_code: str = "") -> ValidationResult:
    """Validate that generated code is pure C, balanced, and matches LeetCode's signature."""
    errors: list[str] = []
    warnings: list[str] = []

    code = (c_code or "").strip()
    if not code:
        return ValidationResult(valid=False, errors=["Generated C code is empty."], warnings=[])

    stripped = _strip_comments_and_strings(code)
    for regex, message in FORBIDDEN_NON_C_PATTERNS:
        if regex.search(stripped):
            errors.append(message)

    # Check balanced braces, parentheses, and square brackets
    brace_depth = 0
    paren_depth = 0
    bracket_depth = 0
    for ch in stripped:
        if ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth -= 1
            if brace_depth < 0:
                errors.append("Unmatched closing brace '}'.")
                break
        elif ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth -= 1
            if paren_depth < 0:
                errors.append("Unmatched closing parenthesis ')'.")
                break
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth -= 1
            if bracket_depth < 0:
                errors.append("Unmatched closing bracket ']'.")
                break
    if brace_depth > 0:
        errors.append("Unclosed '{' brace in C code.")
    if paren_depth > 0:
        errors.append("Unclosed '(' parenthesis in C code.")
    if bracket_depth > 0:
        errors.append("Unclosed '[' bracket in C code.")

    if starter_code.strip():
        norm_code = re.sub(r"\s+", "", stripped)
        norm_starter = re.sub(r"\s+", "", _strip_comments_and_strings(starter_code))
        if norm_code == norm_starter:
            errors.append("Solution is still an unmodified starter stub with no implementation.")
    if re.search(r"\b(?:TODO|FIXME)\b", code):
        errors.append("Solution contains unresolved TODO/FIXME placeholder.")

    expected_funcs = extract_starter_function_names(starter_code)
    for fn in expected_funcs:
        if not re.search(rf"\b{re.escape(fn)}\s*\(", stripped):
            errors.append(f"Missing required LeetCode starter function '{fn}(...)'.")

    if "returnSize" in starter_code and "*returnSize" not in stripped:
        warnings.append("Starter signature uses returnSize; verify *returnSize is assigned.")
    if "returnColumnSizes" in starter_code and "*returnColumnSizes" not in stripped:
        warnings.append("Starter signature uses returnColumnSizes; verify *returnColumnSizes is assigned.")

    # Disallow redefining LeetCode built-in structs when starter code references them in comments
    for builtin_struct in ("ListNode", "TreeNode"):
        if (
            f"struct {builtin_struct}" in starter_code
            and re.search(rf"\bstruct\s+{builtin_struct}\s*\{{", stripped)
        ):
            errors.append(
                f"Redefines 'struct {builtin_struct}'; LeetCode's C driver already defines it."
            )

    # Optional local C syntax compile check if gcc or clang exists on PATH
    compiler_checked = False
    compiler = shutil.which("gcc") or shutil.which("clang")
    if compiler and not errors:
        compiler_checked = True
        harness_code = (
            "#include <stdio.h>\n"
            "#include <stdlib.h>\n"
            "#include <string.h>\n"
            "#include <stdbool.h>\n"
            "#include <stdint.h>\n"
            "#include <limits.h>\n"
            "#include <math.h>\n\n"
            "struct ListNode { int val; struct ListNode *next; };\n"
            "struct TreeNode { int val; struct TreeNode *left; struct TreeNode *right; };\n\n"
            f"{code}\n"
        )
        # Skip adding dummy struct definitions if code already defines them
        if "struct ListNode" in stripped or "struct TreeNode" in stripped:
            harness_code = (
                "#include <stdio.h>\n#include <stdlib.h>\n#include <string.h>\n"
                "#include <stdbool.h>\n#include <stdint.h>\n#include <limits.h>\n#include <math.h>\n\n"
                f"{code}\n"
            )
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                c_file = Path(tmpdir) / "check.c"
                c_file.write_text(harness_code, encoding="utf-8")
                proc = subprocess.run(
                    [compiler, "-std=gnu11", "-Wall", "-Wextra", "-Werror=implicit-function-declaration", "-fsyntax-only", str(c_file)],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if proc.returncode != 0:
                    err_text = (proc.stderr or proc.stdout or "GNU C11 syntax check failed").strip()
                    errors.append(f"Local GNU C11 compile check failed: {err_text[:400]}")
        except Exception as exc:
            warnings.append(f"Local compiler check skipped: {exc}")

    return ValidationResult(
        valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        compiler_checked=compiler_checked,
    )


def run_quality_control_checks(
    solution: GeneratedSolution,
    *,
    starter_code: str = "",
    sample_passed: bool | None = None,
    sample_feedback: str = "",
) -> ValidationResult:
    """Verify GNU C11 static validity, edge-case coverage, and sample test success."""
    val = validate_c_solution(solution.c_code, starter_code=starter_code)
    errors = list(val.errors)
    warnings = list(val.warnings)

    if not any(bool(str(ec).strip()) for ec in (solution.edge_cases or [])):
        warnings.append("AI response did not document explicit edge cases checked.")

    if sample_passed is False:
        detail = sample_feedback.strip() or "Sample tests failed"
        errors.append(f"Quality control rejected solution after sample tests: {detail[:300]}")

    return ValidationResult(
        valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        compiler_checked=val.compiler_checked,
    )


def _extract_json_or_code(raw_text: str) -> dict[str, Any]:
    """Parse structured JSON response from AI, falling back to code fence extraction."""
    text = raw_text.strip()
    # Try direct JSON or JSON inside ```json ... ```
    json_match = re.search(r"```json\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    candidate = json_match.group(1) if json_match else text

    # Find outermost braces if extra commentary surrounds JSON
    if not candidate.startswith("{"):
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            candidate = candidate[start : end + 1]

    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict) and parsed.get("c_code"):
            return parsed
    except Exception:
        pass

    # Fallback: extract ```c ... ``` block
    code_match = re.search(r"```(?:c)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    c_code = code_match.group(1).strip() if code_match else text
    return {
        "c_code": c_code,
        "approach": "Generated C solution",
        "time_complexity": "See implementation",
        "space_complexity": "See implementation",
        "edge_cases": [],
    }


def _call_openai_compatible(settings: Settings, system_prompt: str, user_prompt: str) -> str:
    base_url = settings.openai_base_url.rstrip("/")
    url = f"{base_url}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if settings.openai_api_key:
        headers["Authorization"] = f"Bearer {settings.openai_api_key}"

    payload = {
        "model": settings.ai_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.2,
    }
    try:
        with httpx.Client(timeout=90.0) as client:
            resp = client.post(url, headers=headers, json=payload)
    except httpx.HTTPError as exc:
        raise AIProviderError(f"Network error contacting OpenAI-compatible endpoint: {exc}") from exc

    if resp.status_code >= 400:
        raise AIProviderError(
            f"OpenAI-compatible API error ({resp.status_code}): {resp.text[:300]}"
        )
    data = resp.json()
    try:
        return str(data["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError) as exc:
        raise AIProviderError(f"Unexpected OpenAI-compatible response format: {data}") from exc


def _call_anthropic(settings: Settings, system_prompt: str, user_prompt: str) -> str:
    url = "https://api.anthropic.com/v1/messages"
    headers = {
        "Content-Type": "application/json",
        "x-api-key": settings.anthropic_api_key,
        "anthropic-version": "2023-06-01",
    }
    payload = {
        "model": settings.ai_model,
        "max_tokens": 4096,
        "temperature": 0.2,
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_prompt}],
    }
    try:
        with httpx.Client(timeout=90.0) as client:
            resp = client.post(url, headers=headers, json=payload)
    except httpx.HTTPError as exc:
        raise AIProviderError(f"Network error contacting Anthropic API: {exc}") from exc

    if resp.status_code >= 400:
        raise AIProviderError(f"Anthropic API error ({resp.status_code}): {resp.text[:300]}")
    data = resp.json()
    try:
        parts = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
        return "\n".join(parts).strip()
    except Exception as exc:
        raise AIProviderError(f"Unexpected Anthropic response format: {data}") from exc


def _call_gemini(settings: Settings, system_prompt: str, user_prompt: str) -> str:
    model = settings.ai_model.removeprefix("models/")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": settings.gemini_api_key,
    }
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": 0.2},
    }
    try:
        with httpx.Client(timeout=90.0) as client:
            resp = client.post(url, headers=headers, json=payload)
    except httpx.HTTPError as exc:
        raise AIProviderError(f"Network error contacting Gemini API: {exc}") from exc

    if resp.status_code >= 400:
        raise AIProviderError(f"Gemini API error ({resp.status_code}): {resp.text[:300]}")
    data = resp.json()
    try:
        parts = data["candidates"][0]["content"]["parts"]
        return "\n".join(str(p.get("text", "")) for p in parts).strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise AIProviderError(f"Unexpected Gemini response format: {data}") from exc


def invoke_ai_text(settings: Settings, system_prompt: str, user_prompt: str) -> str:
    """Call the configured AI provider and return raw text."""
    if not settings.is_ai_configured():
        raise AIConfigError(settings.ai_setup_message())

    provider = settings.ai_provider.lower().strip()
    if provider == "openai":
        return _call_openai_compatible(settings, system_prompt, user_prompt)
    if provider == "anthropic":
        return _call_anthropic(settings, system_prompt, user_prompt)
    if provider == "gemini":
        return _call_gemini(settings, system_prompt, user_prompt)
    raise AIConfigError(f"Unsupported AI provider: {provider}")


def test_ai_connection(settings: Settings) -> tuple[bool, str]:
    """Perform a minimal health check against the configured AI provider."""
    if not settings.is_ai_configured():
        return False, settings.ai_setup_message()
    try:
        reply = invoke_ai_text(
            settings,
            "You are a concise assistant.",
            "Reply with exactly: OK",
        )
        return True, f"Connected to {settings.ai_provider} ({settings.ai_model}): {reply.strip()[:40]}"
    except Exception as exc:
        return False, str(exc)


class AISolutionEngine:
    """Generates and validates pure GNU C11 LeetCode solutions using configured AI provider."""

    SYSTEM_PROMPT = (
        "You are an expert competitive programmer specializing strictly in GNU C11 (-std=gnu11) on LeetCode.\n"
        "STRICT RULES:\n"
        "1. Write ONLY valid pure C (GNU C11) using standard C libraries (<stdio.h>, <stdlib.h>, <string.h>, <stdbool.h>, <stdint.h>, <limits.h>, <math.h>, <ctype.h>).\n"
        "2. NEVER use C++, Python, or Java features: no std::, vector, unordered_map, <string>, cout, cin, nullptr, new, delete, references (& params), templates, or classes.\n"
        "3. Preserve LeetCode's exact C starter function signature, parameter names, struct pointers (e.g. struct ListNode*, struct TreeNode*), and return conventions (*returnSize, **returnColumnSizes).\n"
        "4. Do NOT define int main(). Do NOT redefine struct ListNode or struct TreeNode (LeetCode's C driver already defines them).\n"
        "5. Allocate returned arrays/strings dynamically with malloc/calloc, always initialize *returnSize (and *returnColumnSizes for 2D arrays) even for empty results, and null-terminate returned char* strings.\n"
        "6. Handle all edge cases (empty inputs, NULL pointers, single elements, negative numbers, 32-bit signed integer overflow via long long).\n"
        "7. Optimize time and space complexity.\n"
        "8. Respond ONLY with a single JSON object matching this schema:\n"
        "{\n"
        '  "approach": "short 1-2 sentence explanation",\n'
        '  "time_complexity": "O(...)",\n'
        '  "space_complexity": "O(...)",\n'
        '  "edge_cases": ["edge case 1", "edge case 2"],\n'
        '  "c_code": "complete GNU C11 code ready to paste into LeetCode C editor"\n'
        "}"
    )

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.last_static_repairs = 0

    def generate_c_solution(
        self,
        *,
        problem_id: str,
        title: str,
        difficulty: str,
        statement: str,
        starter_code: str,
        sample_tests: str,
    ) -> GeneratedSolution:
        self.last_static_repairs = 0
        user_prompt = (
            f"Target Language: C (GNU C11)\n"
            f"Problem: {problem_id}. {title} ({difficulty})\n\n"
            f"=== PROBLEM STATEMENT & CONSTRAINTS ===\n{statement}\n\n"
            f"=== SAMPLE TEST CASES ===\n{sample_tests or 'See examples in statement.'}\n\n"
            f"=== REQUIRED LEETCODE C STARTER CODE ===\n```c\n{starter_code}\n```\n\n"
            "Generate an optimal, bug-free GNU C11 solution using standard C libraries and matching the exact LeetCode C signature and structs. "
            "Explicitly handle edge cases (empty inputs, NULL pointers, single elements, 0/negative values, INT_MIN/INT_MAX overflow) and list them in edge_cases. "
            "Include any needed standard C headers (#include <stdlib.h>, <string.h>, <stdbool.h>, <limits.h>, <math.h>) cleanly without redefining LeetCode structs. "
            "Return valid JSON only."
        )
        raw = invoke_ai_text(self.settings, self.SYSTEM_PROMPT, user_prompt)
        parsed = _extract_json_or_code(raw)
        c_code = str(parsed.get("c_code", "")).strip()
        current = GeneratedSolution(
            c_code=c_code,
            approach=str(parsed.get("approach", "Optimized C implementation")),
            time_complexity=str(parsed.get("time_complexity", "O(n)")),
            space_complexity=str(parsed.get("space_complexity", "O(1)")),
            edge_cases=[str(x) for x in (parsed.get("edge_cases") or [])],
            raw_provider=self.settings.ai_provider,
            raw_model=self.settings.ai_model,
        )

        validation = validate_c_solution(current.c_code, starter_code)
        while not validation.valid and self.last_static_repairs < MAX_CORRECTION_ATTEMPTS:
            self.last_static_repairs += 1
            logger.warning(
                "AI C code failed validation (attempt %d/%d): %s. Requesting repair.",
                self.last_static_repairs,
                MAX_CORRECTION_ATTEMPTS,
                validation.errors,
            )
            current = self._request_repair(
                problem_id=problem_id,
                title=title,
                starter_code=starter_code,
                previous_code=current.c_code,
                error_feedback="Static GNU C11 validation errors:\n- " + "\n- ".join(validation.errors),
            )
            validation = validate_c_solution(current.c_code, starter_code)

        if not validation.valid:
            raise AIProviderError(
                f"Generated C code rejected after {self.last_static_repairs} correction attempt(s): "
                + "; ".join(validation.errors)
            )
        return current

    def _request_repair(
        self,
        *,
        problem_id: str,
        title: str,
        starter_code: str,
        previous_code: str,
        error_feedback: str,
    ) -> GeneratedSolution:
        user_prompt = (
            f"Fix the following GNU C11 solution for LeetCode {problem_id}. {title}.\n\n"
            f"=== REQUIRED C STARTER CODE ===\n```c\n{starter_code}\n```\n\n"
            f"=== PREVIOUS C CODE ===\n```c\n{previous_code}\n```\n\n"
            f"=== ERROR / QUALITY CHECK FAILURE ===\n{error_feedback}\n\n"
            "Fix the bug completely while keeping pure GNU C11, verifying edge cases (NULL/empty/bounds/overflow), and matching the exact LeetCode function signature. "
            "Return valid JSON only."
        )
        raw = invoke_ai_text(self.settings, self.SYSTEM_PROMPT, user_prompt)
        parsed = _extract_json_or_code(raw)
        c_code = str(parsed.get("c_code", "")).strip()
        return GeneratedSolution(
            c_code=c_code,
            approach=str(parsed.get("approach", "Repaired C implementation")),
            time_complexity=str(parsed.get("time_complexity", "O(n)")),
            space_complexity=str(parsed.get("space_complexity", "O(1)")),
            edge_cases=[str(x) for x in (parsed.get("edge_cases") or [])],
            raw_provider=self.settings.ai_provider,
            raw_model=self.settings.ai_model,
        )

    def repair_c_solution(
        self,
        *,
        problem_id: str,
        title: str,
        starter_code: str,
        previous_code: str,
        error_feedback: str,
    ) -> GeneratedSolution:
        repaired = self._request_repair(
            problem_id=problem_id,
            title=title,
            starter_code=starter_code,
            previous_code=previous_code,
            error_feedback=error_feedback,
        )
        validation = validate_c_solution(repaired.c_code, starter_code)
        if not validation.valid:
            raise AIProviderError(
                "Generated C code failed validation after repair: " + "; ".join(validation.errors)
            )
        return repaired
