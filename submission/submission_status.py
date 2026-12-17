"""Standardized submission workflow status definitions and verdict mapping."""

from __future__ import annotations

from enum import Enum


class SubmissionState(str, Enum):
    """Exact lifecycle states for educational submission tracking."""

    GENERATED = "GENERATED"
    LOCALLY_VALIDATED = "LOCALLY_VALIDATED"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    SUBMITTED = "SUBMITTED"
    ACCEPTED = "ACCEPTED"
    WRONG_ANSWER = "WRONG_ANSWER"
    COMPILATION_ERROR = "COMPILATION_ERROR"
    TIME_LIMIT_EXCEEDED = "TIME_LIMIT_EXCEEDED"
    RUNTIME_ERROR = "RUNTIME_ERROR"
    SUBMISSION_FAILED = "SUBMISSION_FAILED"
    MANUAL_SUBMISSION_REQUIRED = "MANUAL_SUBMISSION_REQUIRED"


SUBMISSION_STATUSES: tuple[str, ...] = tuple(s.value for s in SubmissionState)


def map_verdict_to_state(verdict: str) -> SubmissionState:
    """Map LeetCode or local runner verdict text onto SubmissionState accurately."""
    norm = (verdict or "").strip().lower()
    if norm == "accepted":
        return SubmissionState.ACCEPTED
    if norm == "wrong answer" or norm == "wrong_answer":
        return SubmissionState.WRONG_ANSWER
    if norm in ("compile error", "compilation error", "compilation_error"):
        return SubmissionState.COMPILATION_ERROR
    if norm in ("time limit exceeded", "time_limit_exceeded"):
        return SubmissionState.TIME_LIMIT_EXCEEDED
    if norm in ("runtime error", "runtime_error"):
        return SubmissionState.RUNTIME_ERROR
    if norm in ("manual_submission_required", "contest restricted"):
        return SubmissionState.MANUAL_SUBMISSION_REQUIRED
    if norm == "submitted":
        return SubmissionState.SUBMITTED
    return SubmissionState.SUBMISSION_FAILED


def state_to_dashboard_label(state: SubmissionState | str) -> str:
    """Convert SubmissionState to existing dashboard human-readable status where compatible."""
    val = state.value if isinstance(state, SubmissionState) else str(state)
    mapping = {
        SubmissionState.GENERATED.value: "Generating",
        SubmissionState.LOCALLY_VALIDATED.value: "Sample Tests Passed",
        SubmissionState.AWAITING_APPROVAL.value: "Awaiting Submission Approval",
        SubmissionState.SUBMITTED.value: "Judging",
        SubmissionState.ACCEPTED.value: "Accepted",
        SubmissionState.WRONG_ANSWER.value: "Wrong Answer",
        SubmissionState.COMPILATION_ERROR.value: "Compilation Error",
        SubmissionState.TIME_LIMIT_EXCEEDED.value: "Time Limit Exceeded",
        SubmissionState.RUNTIME_ERROR.value: "Runtime Error",
        SubmissionState.SUBMISSION_FAILED.value: "Submission Failed",
        SubmissionState.MANUAL_SUBMISSION_REQUIRED.value: "Submission Failed",
    }
    return mapping.get(val, val)
