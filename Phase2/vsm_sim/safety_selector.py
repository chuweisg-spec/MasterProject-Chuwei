"""Controller-agnostic safety-aware candidate selection utilities.

This module ranks already-evaluated VSM parameter candidates. It is pure
Python: it does not call MATLAB/Simulink, does not read campaign result files,
and does not change any controller behavior.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from typing import Any, Iterable, Mapping, Optional, Sequence

from .safety import (
    AggregateSafetyEvaluation,
    SafetyConstraint,
    SafetyEvaluationOptions,
    evaluate_safety,
    example_proxy_safety_constraints,
    validate_safety_factor,
)


HARD_CONSTRAINT_MODE = "hard"
SOFT_PENALTY_MODE = "soft_penalty"

MINIMUM_VIOLATION_FALLBACK = "minimum_violation"
BEST_PERFORMANCE_FALLBACK = "best_performance"

DEFAULT_SCORE_KEYS = ("performance_score", "score", "objective_score")
DEFAULT_IDENTIFIER_KEYS = (
    "case_id",
    "candidate_id",
    "source_case_id",
    "id",
)

_SELECTION_MODE_ALIASES = {
    HARD_CONSTRAINT_MODE: HARD_CONSTRAINT_MODE,
    "hard_constraint": HARD_CONSTRAINT_MODE,
    "hard_constraints": HARD_CONSTRAINT_MODE,
    SOFT_PENALTY_MODE: SOFT_PENALTY_MODE,
    "soft": SOFT_PENALTY_MODE,
    "penalty": SOFT_PENALTY_MODE,
}

_FALLBACK_POLICIES = {
    MINIMUM_VIOLATION_FALLBACK,
    BEST_PERFORMANCE_FALLBACK,
}


class SafetySelectorError(ValueError):
    """Base error for invalid safety-selector inputs."""


class MissingPerformanceScoreError(SafetySelectorError):
    """Raised when a candidate has no configured performance score key."""


@dataclass(frozen=True)
class SafetySelectionResult:
    """Result returned by :func:`select_safety_candidate`."""

    selected_candidate: dict[str, Any]
    selected_candidate_id: Optional[Any]
    selected_J: Optional[Any]
    selected_D: Optional[Any]
    gamma: float
    selection_mode: str
    selected_performance_score: float
    selected_overall_safe: bool
    selected_violation_count: int
    selected_total_violation_severity: float
    selected_worst_violation_name: Optional[str]
    selected_worst_violation_severity: float
    safe_candidate_count: int
    unsafe_candidate_count: int
    total_candidate_count: int
    fallback_used: bool
    fallback_policy: Optional[str]
    fallback_reason: str
    rejected_candidate_count: int
    selected_constraint_details: tuple[dict[str, Any], ...]
    ranked_candidates: Optional[tuple[dict[str, Any], ...]] = None

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary representation."""

        row = asdict(self)
        if self.ranked_candidates is not None:
            row["ranked_candidates"] = [dict(item) for item in self.ranked_candidates]
        row["selected_constraint_details"] = [
            dict(item) for item in self.selected_constraint_details
        ]
        return row


@dataclass(frozen=True)
class _EvaluatedCandidate:
    candidate: dict[str, Any]
    index: int
    candidate_id: Optional[Any]
    performance_score: float
    safety: AggregateSafetyEvaluation

    @property
    def overall_safe(self) -> bool:
        return self.safety.overall_safe


def evaluate_candidate_safety(
    candidate: Mapping[str, Any] | Any,
    *,
    gamma: Any = 1.0,
    constraints: Optional[Sequence[SafetyConstraint] | Iterable[SafetyConstraint]] = None,
    safety_options: Optional[SafetyEvaluationOptions] = None,
    disable_unavailable_constraints: bool = True,
) -> AggregateSafetyEvaluation:
    """Evaluate one candidate with the Step 1 safety evaluator.

    When ``disable_unavailable_constraints`` is true, constraints whose metric
    keys do not appear in the candidate are treated as unavailable rather than
    as per-candidate failures. Selection over a candidate set uses the same
    rule at set level: unavailable means absent from every candidate.
    """

    candidate_dict = _candidate_to_dict(candidate)
    selected_constraints = _constraints_for_candidates(
        [candidate_dict],
        constraints=constraints,
        disable_unavailable_constraints=disable_unavailable_constraints,
    )
    return evaluate_safety(
        candidate_dict,
        constraints=selected_constraints,
        gamma=gamma,
        options=safety_options,
    )


def rank_safety_candidates(
    candidates: Sequence[Mapping[str, Any] | Any],
    *,
    gamma: Any = 1.0,
    selection_mode: str = HARD_CONSTRAINT_MODE,
    fallback_policy: str = MINIMUM_VIOLATION_FALLBACK,
    penalty_weight: float = 1.0,
    constraints: Optional[Sequence[SafetyConstraint] | Iterable[SafetyConstraint]] = None,
    score_keys: Sequence[str] = DEFAULT_SCORE_KEYS,
    fallback_score_key: Optional[str] = None,
    safety_options: Optional[SafetyEvaluationOptions] = None,
    disable_unavailable_constraints: bool = True,
) -> list[dict[str, Any]]:
    """Return ranked diagnostics for all candidates.

    This function is schedule-generation support only. It does not read files,
    write files, or generate a schedule.
    """

    ranked, _ = _rank_records(
        candidates,
        gamma=gamma,
        selection_mode=selection_mode,
        fallback_policy=fallback_policy,
        penalty_weight=penalty_weight,
        constraints=constraints,
        score_keys=score_keys,
        fallback_score_key=fallback_score_key,
        safety_options=safety_options,
        disable_unavailable_constraints=disable_unavailable_constraints,
    )
    return ranked


def select_safety_candidate(
    candidates: Sequence[Mapping[str, Any] | Any],
    *,
    gamma: Any = 1.0,
    selection_mode: str = HARD_CONSTRAINT_MODE,
    fallback_policy: str = MINIMUM_VIOLATION_FALLBACK,
    penalty_weight: float = 1.0,
    constraints: Optional[Sequence[SafetyConstraint] | Iterable[SafetyConstraint]] = None,
    score_keys: Sequence[str] = DEFAULT_SCORE_KEYS,
    fallback_score_key: Optional[str] = None,
    include_diagnostics: bool = False,
    safety_options: Optional[SafetyEvaluationOptions] = None,
    disable_unavailable_constraints: bool = True,
) -> SafetySelectionResult:
    """Select one candidate using hard constraints or soft penalties."""

    ranked_rows, ranked_records = _rank_records(
        candidates,
        gamma=gamma,
        selection_mode=selection_mode,
        fallback_policy=fallback_policy,
        penalty_weight=penalty_weight,
        constraints=constraints,
        score_keys=score_keys,
        fallback_score_key=fallback_score_key,
        safety_options=safety_options,
        disable_unavailable_constraints=disable_unavailable_constraints,
    )
    mode = _normalize_selection_mode(selection_mode)
    fallback = _normalize_fallback_policy(fallback_policy)
    gamma_value = validate_safety_factor(gamma)

    if not ranked_records:
        raise SafetySelectorError("At least one candidate is required for selection.")

    safe_records = [record for record in ranked_records if record.overall_safe]
    unsafe_records = [record for record in ranked_records if not record.overall_safe]

    fallback_used = False
    fallback_reason = ""
    selected = ranked_records[0]
    if mode == HARD_CONSTRAINT_MODE and not safe_records:
        fallback_used = True
        fallback_reason = (
            "No candidate satisfied all enabled safety constraints; selected "
            f"using fallback policy {fallback!r}."
        )

    rejected_candidate_count = len(unsafe_records) if mode == HARD_CONSTRAINT_MODE else 0
    selected_details = tuple(asdict(detail) for detail in selected.safety.details)

    return SafetySelectionResult(
        selected_candidate=dict(selected.candidate),
        selected_candidate_id=selected.candidate_id,
        selected_J=selected.candidate.get("J"),
        selected_D=selected.candidate.get("D"),
        gamma=gamma_value,
        selection_mode=mode,
        selected_performance_score=selected.performance_score,
        selected_overall_safe=selected.overall_safe,
        selected_violation_count=selected.safety.violation_count,
        selected_total_violation_severity=selected.safety.total_violation_severity,
        selected_worst_violation_name=selected.safety.worst_violation_name,
        selected_worst_violation_severity=selected.safety.worst_violation_severity,
        safe_candidate_count=len(safe_records),
        unsafe_candidate_count=len(unsafe_records),
        total_candidate_count=len(ranked_records),
        fallback_used=fallback_used,
        fallback_policy=fallback if mode == HARD_CONSTRAINT_MODE else None,
        fallback_reason=fallback_reason,
        rejected_candidate_count=rejected_candidate_count,
        selected_constraint_details=selected_details,
        ranked_candidates=tuple(ranked_rows) if include_diagnostics else None,
    )


def _rank_records(
    candidates: Sequence[Mapping[str, Any] | Any],
    *,
    gamma: Any,
    selection_mode: str,
    fallback_policy: str,
    penalty_weight: float,
    constraints: Optional[Sequence[SafetyConstraint] | Iterable[SafetyConstraint]],
    score_keys: Sequence[str],
    fallback_score_key: Optional[str],
    safety_options: Optional[SafetyEvaluationOptions],
    disable_unavailable_constraints: bool,
) -> tuple[list[dict[str, Any]], list[_EvaluatedCandidate]]:
    mode = _normalize_selection_mode(selection_mode)
    fallback = _normalize_fallback_policy(fallback_policy)
    gamma_value = validate_safety_factor(gamma)
    penalty = _validate_penalty_weight(penalty_weight)
    candidate_dicts = [_candidate_to_dict(candidate) for candidate in candidates]
    if not candidate_dicts:
        raise SafetySelectorError("At least one candidate is required.")

    selected_constraints = _constraints_for_candidates(
        candidate_dicts,
        constraints=constraints,
        disable_unavailable_constraints=disable_unavailable_constraints,
    )
    evaluated = [
        _evaluate_record(
            candidate,
            index=index,
            gamma=gamma_value,
            constraints=selected_constraints,
            score_keys=score_keys,
            fallback_score_key=fallback_score_key,
            safety_options=safety_options,
        )
        for index, candidate in enumerate(candidate_dicts)
    ]
    safe_exists = any(record.overall_safe for record in evaluated)
    ordered = sorted(
        evaluated,
        key=lambda record: _selection_sort_key(
            record,
            mode=mode,
            fallback_policy=fallback,
            penalty_weight=penalty,
            safe_exists=safe_exists,
        ),
    )
    ranked_rows = [
        _diagnostic_row(
            record,
            rank=rank,
            mode=mode,
            fallback_policy=fallback,
            penalty_weight=penalty,
            safe_exists=safe_exists,
        )
        for rank, record in enumerate(ordered, start=1)
    ]
    return ranked_rows, ordered


def _evaluate_record(
    candidate: dict[str, Any],
    *,
    index: int,
    gamma: float,
    constraints: Sequence[SafetyConstraint],
    score_keys: Sequence[str],
    fallback_score_key: Optional[str],
    safety_options: Optional[SafetyEvaluationOptions],
) -> _EvaluatedCandidate:
    return _EvaluatedCandidate(
        candidate=dict(candidate),
        index=index,
        candidate_id=_candidate_identifier(candidate),
        performance_score=_performance_score(
            candidate,
            score_keys=score_keys,
            fallback_score_key=fallback_score_key,
        ),
        safety=evaluate_safety(
            candidate,
            constraints=constraints,
            gamma=gamma,
            options=safety_options,
        ),
    )


def _constraints_for_candidates(
    candidates: Sequence[Mapping[str, Any]],
    *,
    constraints: Optional[Sequence[SafetyConstraint] | Iterable[SafetyConstraint]],
    disable_unavailable_constraints: bool,
) -> tuple[SafetyConstraint, ...]:
    base_constraints = tuple(constraints or example_proxy_safety_constraints())
    if not disable_unavailable_constraints:
        return base_constraints

    available_keys = set()
    for candidate in candidates:
        available_keys.update(str(key) for key in candidate.keys())
    return tuple(
        replace(
            constraint,
            enabled=constraint.enabled and constraint.metric_key in available_keys,
        )
        for constraint in base_constraints
    )


def _selection_sort_key(
    record: _EvaluatedCandidate,
    *,
    mode: str,
    fallback_policy: str,
    penalty_weight: float,
    safe_exists: bool,
) -> tuple[Any, ...]:
    severity = record.safety.total_violation_severity
    performance = record.performance_score

    if mode == SOFT_PENALTY_MODE:
        return (
            _weighted_selection_score(performance, severity, penalty_weight),
            performance,
            severity,
            record.index,
        )

    if record.overall_safe:
        return (0, performance, severity, record.index)

    if safe_exists:
        return (1, math.inf, severity, performance, record.index)

    if fallback_policy == MINIMUM_VIOLATION_FALLBACK:
        return (0, severity, performance, record.index)
    if fallback_policy == BEST_PERFORMANCE_FALLBACK:
        return (0, performance, severity, record.index)

    raise SafetySelectorError(f"Unsupported fallback policy: {fallback_policy!r}.")


def _diagnostic_row(
    record: _EvaluatedCandidate,
    *,
    rank: int,
    mode: str,
    fallback_policy: str,
    penalty_weight: float,
    safe_exists: bool,
) -> dict[str, Any]:
    safety = record.safety
    return {
        "rank": rank,
        "candidate_index": record.index,
        "candidate_id": record.candidate_id,
        "J": record.candidate.get("J"),
        "D": record.candidate.get("D"),
        "performance_score": record.performance_score,
        "overall_safe": safety.overall_safe,
        "violation_count": safety.violation_count,
        "total_violation_severity": safety.total_violation_severity,
        "worst_violation_name": safety.worst_violation_name,
        "worst_violation_severity": safety.worst_violation_severity,
        "selection_score": _diagnostic_selection_score(
            record,
            mode=mode,
            fallback_policy=fallback_policy,
            penalty_weight=penalty_weight,
            safe_exists=safe_exists,
        ),
        "rejection_reason": _rejection_reason(record, mode=mode),
    }


def _diagnostic_selection_score(
    record: _EvaluatedCandidate,
    *,
    mode: str,
    fallback_policy: str,
    penalty_weight: float,
    safe_exists: bool,
) -> float:
    if mode == SOFT_PENALTY_MODE:
        return _weighted_selection_score(
            record.performance_score,
            record.safety.total_violation_severity,
            penalty_weight,
        )
    if record.overall_safe:
        return record.performance_score
    if safe_exists:
        return math.inf
    if fallback_policy == MINIMUM_VIOLATION_FALLBACK:
        return record.safety.total_violation_severity
    return record.performance_score


def _rejection_reason(record: _EvaluatedCandidate, *, mode: str) -> str:
    if mode != HARD_CONSTRAINT_MODE or record.overall_safe:
        return ""
    safety = record.safety
    if safety.simulation_failed:
        return safety.failure_reason or "simulation failed"
    if safety.worst_violation_name:
        return f"unsafe: worst violation {safety.worst_violation_name}"
    return "unsafe under enabled safety constraints"


def _weighted_selection_score(
    performance_score: float,
    violation_severity: float,
    penalty_weight: float,
) -> float:
    if penalty_weight == 0.0:
        return performance_score
    if math.isinf(violation_severity):
        return math.inf
    return performance_score + penalty_weight * violation_severity


def _performance_score(
    candidate: Mapping[str, Any],
    *,
    score_keys: Sequence[str],
    fallback_score_key: Optional[str],
) -> float:
    keys = tuple(score_keys)
    if fallback_score_key:
        keys = (*keys, fallback_score_key)
    for key in keys:
        if key in candidate and not _blank(candidate.get(key)):
            return _finite_float(f"performance score key {key!r}", candidate.get(key))
    raise MissingPerformanceScoreError(
        "Candidate is missing a performance score. Checked keys: "
        f"{', '.join(keys) or '<none>'}."
    )


def _candidate_identifier(candidate: Mapping[str, Any]) -> Optional[Any]:
    for key in DEFAULT_IDENTIFIER_KEYS:
        value = candidate.get(key)
        if not _blank(value):
            return value
    return None


def _candidate_to_dict(candidate: Mapping[str, Any] | Any) -> dict[str, Any]:
    if isinstance(candidate, Mapping):
        return dict(candidate)
    if hasattr(candidate, "to_dict"):
        row = candidate.to_dict()
        if isinstance(row, Mapping):
            return dict(row)
    raise TypeError("Each candidate must be a mapping/dict-like row.")


def _normalize_selection_mode(selection_mode: str) -> str:
    key = str(selection_mode).strip().lower()
    try:
        return _SELECTION_MODE_ALIASES[key]
    except KeyError as exc:
        raise SafetySelectorError(
            "selection_mode must be 'hard' or 'soft_penalty'; "
            f"got {selection_mode!r}."
        ) from exc


def _normalize_fallback_policy(fallback_policy: str) -> str:
    key = str(fallback_policy).strip().lower()
    if key not in _FALLBACK_POLICIES:
        raise SafetySelectorError(
            "fallback_policy must be one of "
            f"{sorted(_FALLBACK_POLICIES)}; got {fallback_policy!r}."
        )
    return key


def _validate_penalty_weight(penalty_weight: Any) -> float:
    value = _finite_float("penalty_weight", penalty_weight)
    if value < 0.0:
        raise SafetySelectorError(f"penalty_weight must be >= 0; got {value}.")
    return value


def _finite_float(name: str, value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise SafetySelectorError(f"{name} must be a finite number; got {value!r}.") from exc
    if not math.isfinite(parsed):
        raise SafetySelectorError(f"{name} must be finite; got {parsed}.")
    return parsed


def _blank(value: Any) -> bool:
    return value is None or str(value).strip() == ""


__all__ = [
    "BEST_PERFORMANCE_FALLBACK",
    "DEFAULT_IDENTIFIER_KEYS",
    "DEFAULT_SCORE_KEYS",
    "HARD_CONSTRAINT_MODE",
    "MINIMUM_VIOLATION_FALLBACK",
    "MissingPerformanceScoreError",
    "SOFT_PENALTY_MODE",
    "SafetySelectionResult",
    "SafetySelectorError",
    "evaluate_candidate_safety",
    "rank_safety_candidates",
    "select_safety_candidate",
]
