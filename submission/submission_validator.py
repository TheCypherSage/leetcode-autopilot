"""GNU C11 validation, local compilation, and local test-case execution."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.ai_engine import validate_c_solution
from submission.submission_config import WINDOWS_COMPILER_DIRS, load_submission_config
from submission.submission_status import SubmissionState


@dataclass
class ValidationReport:
    """Structured outcome of GNU C11 validation, compilation, and local tests."""

    valid: bool
    state: SubmissionState
    language: str = "C (GNU C11)"
    validation_mode: str = "static_validation"
    static_passed: bool = False
    compiler_available: bool = False
    compiler_path: str = ""
    compiled: bool = False
    local_tests_executed: bool = False
    local_tests_passed: bool = False
    test_results: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    summary: str = ""


def find_c_compiler() -> tuple[str, str]:
    """Return (compiler_name, compiler_executable_path) if a local C compiler exists, else ('', '')."""
    cfg = load_submission_config()
    for candidate in cfg.compiler_candidates:
        found = shutil.which(candidate)
        if found:
            return candidate, found

    for folder in WINDOWS_COMPILER_DIRS:
        if not folder.exists():
            continue
        for candidate in cfg.compiler_candidates:
            exe = folder / f"{candidate}.exe"
            if exe.exists():
                return candidate, str(exe)
    return "", ""


def get_compiler_info() -> dict[str, Any]:
    """Inspect host GCC/Clang availability and capture its reported version string safely."""
    cname, cpath = find_c_compiler()
    if not cpath:
        return {
            "available": False,
            "name": "",
            "path": "",
            "version": "",
            "warning": (
                "No local GCC or Clang C compiler was detected. "
                "Native compiled local testing is disabled; only static GNU C11 syntax checks or LeetCode browser sample tests can run."
            ),
        }

    version_line = ""
    try:
        cmd = [cpath, "version"] if cname == "zig" else ([cpath] if cname == "cl" else [cpath, "--version"])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3)
        raw = (proc.stdout or proc.stderr or "").strip().splitlines()
        if raw:
            version_line = raw[0].strip()[:140]
    except Exception:
        version_line = ""

    return {
        "available": True,
        "name": cname,
        "path": cpath,
        "version": version_line,
        "warning": "",
    }


def _build_compile_command(
    compiler_name: str,
    compiler_path: str,
    source_path: Path,
    output_exe: Path | None = None,
) -> list[str]:
    if compiler_name == "cl":
        if output_exe is None:
            return [compiler_path, "/nologo", "/TC", "/Zs", str(source_path)]
        return [compiler_path, "/nologo", "/TC", f"/Fe:{output_exe}", str(source_path)]
    if compiler_name == "zig":
        base = [compiler_path, "cc", "-std=gnu11", "-Wall", "-Wextra", "-Werror=implicit-function-declaration"]
    else:
        base = [compiler_path, "-std=gnu11", "-Wall", "-Wextra", "-Werror=implicit-function-declaration"]
    if output_exe is None:
        return [*base, "-fsyntax-only", str(source_path)]
    return [*base, str(source_path), "-o", str(output_exe)]


def _prepare_c_harness(c_code: str, driver_c_code: str = "") -> str:
    """Wrap LeetCode C solution with standard headers and dummy LeetCode structs when needed."""
    stripped = c_code
    includes = (
        "#include <stdio.h>\n"
        "#include <stdlib.h>\n"
        "#include <string.h>\n"
        "#include <stdbool.h>\n"
        "#include <stdint.h>\n"
        "#include <limits.h>\n"
        "#include <math.h>\n\n"
    )
    need_structs = ""
    if "struct ListNode" not in stripped:
        need_structs += "struct ListNode { int val; struct ListNode *next; };\n"
    if "struct TreeNode" not in stripped:
        need_structs += "struct TreeNode { int val; struct TreeNode *left; struct TreeNode *right; };\n"
    if need_structs:
        need_structs += "\n"
    return f"{includes}{need_structs}{c_code.strip()}\n\n{driver_c_code.strip()}\n"


def validate_and_test_locally(
    c_code: str,
    *,
    starter_code: str = "",
    driver_c_code: str = "",
    test_cases: list[dict[str, str]] | None = None,
    compiler_override: tuple[str, str] | None = None,
) -> ValidationReport:
    """Validate pure GNU C11 code, compile with local compiler if available, and run local tests."""
    cfg = load_submission_config()
    static_res = validate_c_solution(c_code, starter_code=starter_code)
    errors = list(static_res.errors)
    warnings = list(static_res.warnings)
    lang_label = f"{cfg.language_name} ({cfg.language_standard})"

    if not static_res.valid:
        return ValidationReport(
            valid=False,
            state=SubmissionState.COMPILATION_ERROR,
            language=lang_label,
            static_passed=False,
            errors=errors,
            warnings=warnings,
            summary="Static GNU C11 validation failed: " + "; ".join(errors),
        )

    compiler_name, compiler_path = compiler_override if compiler_override is not None else find_c_compiler()
    if not compiler_path:
        warnings.append(
            "No local C compiler (gcc/clang/cl/zig) was found on Windows. "
            "Static GNU C11 validation passed, but local binary compilation/execution could not run."
        )
        return ValidationReport(
            valid=True,
            state=SubmissionState.GENERATED,
            language=lang_label,
            static_passed=True,
            compiler_available=False,
            compiler_path="",
            compiled=False,
            local_tests_executed=False,
            local_tests_passed=False,
            errors=[],
            warnings=warnings,
            summary="Static GNU C11 validation passed (no local C compiler installed for binary test execution).",
        )

    has_driver = bool(driver_c_code.strip())
    harness_source = _prepare_c_harness(c_code, driver_c_code=driver_c_code)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        src_path = tmp / "solution_harness.c"
        exe_path = (tmp / "solution_harness.exe") if has_driver else None
        src_path.write_text(harness_source, encoding="utf-8")

        compile_cmd = _build_compile_command(compiler_name, compiler_path, src_path, exe_path)
        try:
            cproc = subprocess.run(
                compile_cmd,
                capture_output=True,
                text=True,
                timeout=cfg.local_compile_timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return ValidationReport(
                valid=False,
                state=SubmissionState.COMPILATION_ERROR,
                language=lang_label,
                static_passed=True,
                compiler_available=True,
                compiler_path=compiler_path,
                compiled=False,
                errors=["Local GNU C11 compilation timed out."],
                warnings=warnings,
                summary="Local GNU C11 compilation timed out.",
            )
        except Exception as exc:
            return ValidationReport(
                valid=False,
                state=SubmissionState.SUBMISSION_FAILED,
                language=lang_label,
                static_passed=True,
                compiler_available=True,
                compiler_path=compiler_path,
                compiled=False,
                errors=[f"Failed to invoke compiler '{compiler_path}': {exc}"],
                warnings=warnings,
                summary=f"Compiler invocation error: {exc}",
            )

        if cproc.returncode != 0:
            err_msg = (cproc.stderr or cproc.stdout or "Compilation failed").strip()[:800]
            return ValidationReport(
                valid=False,
                state=SubmissionState.COMPILATION_ERROR,
                language=lang_label,
                static_passed=True,
                compiler_available=True,
                compiler_path=compiler_path,
                compiled=False,
                errors=[err_msg],
                warnings=warnings,
                summary=f"GNU C11 compilation failed: {err_msg[:200]}",
            )

        if not has_driver:
            return ValidationReport(
                valid=True,
                state=SubmissionState.LOCALLY_VALIDATED,
                language=lang_label,
                validation_mode="native_compiled_test",
                static_passed=True,
                compiler_available=True,
                compiler_path=compiler_path,
                compiled=True,
                local_tests_executed=False,
                local_tests_passed=False,
                errors=[],
                warnings=warnings,
                summary=f"Compiled successfully with {compiler_name} (-std=gnu11). No local test driver provided.",
            )

        cases = test_cases or [{"stdin": "", "expected": ""}]
        case_results: list[dict[str, Any]] = []
        all_passed = True
        failure_state: SubmissionState | None = None

        for idx, tc in enumerate(cases, start=1):
            stdin_val = str(tc.get("stdin") or "")
            expected_val = str(tc.get("expected") or "").strip()
            try:
                rproc = subprocess.run(
                    [str(exe_path)],
                    input=stdin_val,
                    capture_output=True,
                    text=True,
                    timeout=cfg.local_run_timeout_seconds,
                )
            except subprocess.TimeoutExpired:
                all_passed = False
                failure_state = SubmissionState.TIME_LIMIT_EXCEEDED
                case_results.append(
                    {"case": idx, "passed": False, "status": "TIME_LIMIT_EXCEEDED", "stdout": "", "expected": expected_val}
                )
                errors.append(f"Case {idx}: Time Limit Exceeded ({cfg.local_run_timeout_seconds}s).")
                break
            except Exception as exc:
                all_passed = False
                failure_state = SubmissionState.RUNTIME_ERROR
                case_results.append(
                    {"case": idx, "passed": False, "status": "RUNTIME_ERROR", "error": str(exc)}
                )
                errors.append(f"Case {idx}: Runtime execution failed ({exc}).")
                break

            actual_out = (rproc.stdout or "").strip()
            stderr_out = (rproc.stderr or "").strip()
            if rproc.returncode != 0:
                all_passed = False
                failure_state = SubmissionState.RUNTIME_ERROR
                case_results.append(
                    {
                        "case": idx,
                        "passed": False,
                        "status": "RUNTIME_ERROR",
                        "returncode": rproc.returncode,
                        "stderr": stderr_out,
                    }
                )
                errors.append(f"Case {idx}: Runtime Error (exit code {rproc.returncode}) {stderr_out}".strip())
                break

            matched = True if not expected_val else (actual_out == expected_val)
            if not matched:
                all_passed = False
                failure_state = failure_state or SubmissionState.WRONG_ANSWER
                errors.append(f"Case {idx}: Expected '{expected_val}', got '{actual_out}'.")
            case_results.append(
                {
                    "case": idx,
                    "passed": matched,
                    "status": "PASSED" if matched else "WRONG_ANSWER",
                    "stdout": actual_out,
                    "expected": expected_val,
                }
            )

        final_state = SubmissionState.LOCALLY_VALIDATED if all_passed else (failure_state or SubmissionState.WRONG_ANSWER)
        return ValidationReport(
            valid=all_passed,
            state=final_state,
            language=lang_label,
            validation_mode="native_compiled_test",
            static_passed=True,
            compiler_available=True,
            compiler_path=compiler_path,
            compiled=True,
            local_tests_executed=True,
            local_tests_passed=all_passed,
            test_results=case_results,
            errors=errors,
            warnings=warnings,
            summary=(
                f"Compiled ({compiler_name}) & passed {len(case_results)} local test case(s)."
                if all_passed
                else f"Local test execution finished with status {final_state.value}."
            ),
        )
