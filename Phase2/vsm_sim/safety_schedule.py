"""Offline safety-factor schedule generation from existing sweep tables.

This module is pure Python. It reads already-computed case-level sweep
results, applies the Step 3 safety-aware selector, and writes auditable
schedule/baseline tables. It does not call MATLAB/Simulink and it does not
change controller behavior.
"""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from .safety_selector import (
    BEST_PERFORMANCE_FALLBACK,
    HARD_CONSTRAINT_MODE,
    MINIMUM_VIOLATION_FALLBACK,
    SOFT_PENALTY_MODE,
    evaluate_candidate_safety,
    select_safety_candidate,
)


PHASE2_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PHASE2_DIR.parent
SUMMARY_DIR = PHASE2_DIR / "results" / "summary"

DEFAULT_SOURCE_CSV = SUMMARY_DIR / "closed_loop_jd_sweep_summary.csv"
DEFAULT_SOURCE_MANIFEST_CSV = SUMMARY_DIR / "safety_schedule_source_manifest.csv"
DEFAULT_CANDIDATES_CSV = SUMMARY_DIR / "safety_factor_schedule_candidates.csv"
DEFAULT_SCHEDULES_CSV = SUMMARY_DIR / "safety_factor_schedules.csv"
DEFAULT_CONSTRAINT_DETAILS_CSV = (
    SUMMARY_DIR / "safety_factor_schedule_constraint_details.csv"
)
DEFAULT_BASELINE_TABLE_CSV = SUMMARY_DIR / "safety_factor_baseline_table.csv"
DEFAULT_SUMMARY_BY_GAMMA_CSV = (
    SUMMARY_DIR / "safety_factor_schedule_summary_by_gamma.csv"
)
DEFAULT_SUMMARY_BY_SCR_GAMMA_CSV = (
    SUMMARY_DIR / "safety_factor_schedule_summary_by_scr_gamma.csv"
)
DEFAULT_SUMMARY_BY_DISTURBANCE_GAMMA_CSV = (
    SUMMARY_DIR / "safety_factor_schedule_summary_by_disturbance_gamma.csv"
)
DEFAULT_KEY_FINDINGS_MD = SUMMARY_DIR / "safety_factor_schedule_key_findings.md"
DEFAULT_SCHEDULE_DOC_MD = REPO_DIR / "paper" / "safety" / "safety_schedule_generation.md"

DEFAULT_GAMMAS: tuple[float, ...] = (1.0, 1.1, 1.25, 1.5, 2.0)
GROUP_COLUMNS: tuple[str, ...] = ("SCR", "disturbance_mag")
CORE_METRIC_COLUMNS: tuple[str, ...] = (
    "rocof_abs_max",
    "nadir",
    "max_voltage_dev",
    "settling_time_freq",
)
REQUIRED_SOURCE_COLUMNS: tuple[str, ...] = (
    "SCR",
    "disturbance_mag",
    "J",
    "D",
    *CORE_METRIC_COLUMNS,
)
PERFORMANCE_SCORE_COLUMNS: tuple[str, ...] = (
    "score",
    "performance_score",
    "objective_score",
)
NOMINAL_FIXED_J = 0.10
NOMINAL_FIXED_D = 2.0


@dataclass(frozen=True)
class SafetyScheduleSelectorConfig:
    """One schedule selector variant to evaluate."""

    selector_type: str
    selection_mode: str
    fallback_policy: str = MINIMUM_VIOLATION_FALLBACK
    penalty_weight: Optional[float] = None


DEFAULT_SELECTOR_CONFIGS: tuple[SafetyScheduleSelectorConfig, ...] = (
    SafetyScheduleSelectorConfig(
        selector_type="hard_min_violation",
        selection_mode=HARD_CONSTRAINT_MODE,
        fallback_policy=MINIMUM_VIOLATION_FALLBACK,
    ),
    SafetyScheduleSelectorConfig(
        selector_type="hard_best_performance",
        selection_mode=HARD_CONSTRAINT_MODE,
        fallback_policy=BEST_PERFORMANCE_FALLBACK,
    ),
    SafetyScheduleSelectorConfig(
        selector_type="soft_penalty_1",
        selection_mode=SOFT_PENALTY_MODE,
        fallback_policy=MINIMUM_VIOLATION_FALLBACK,
        penalty_weight=1.0,
    ),
)


@dataclass(frozen=True)
class ScheduleSourceValidation:
    """Validation result for the case-level sweep source."""

    path: Path
    row_count: int
    columns: tuple[str, ...]
    score_column: str
    missing_required_columns: tuple[str, ...]
    compatible: bool
    reason: str


@dataclass(frozen=True)
class SafetyScheduleGenerationConfig:
    """Input/output paths and selection settings for Step 4."""

    source_csv: Path | str = DEFAULT_SOURCE_CSV
    gammas: tuple[float, ...] = DEFAULT_GAMMAS
    selector_configs: tuple[SafetyScheduleSelectorConfig, ...] = (
        DEFAULT_SELECTOR_CONFIGS
    )
    source_manifest_csv: Path | str = DEFAULT_SOURCE_MANIFEST_CSV
    candidates_csv: Path | str = DEFAULT_CANDIDATES_CSV
    schedules_csv: Path | str = DEFAULT_SCHEDULES_CSV
    constraint_details_csv: Path | str = DEFAULT_CONSTRAINT_DETAILS_CSV
    baseline_table_csv: Path | str = DEFAULT_BASELINE_TABLE_CSV
    summary_by_gamma_csv: Path | str = DEFAULT_SUMMARY_BY_GAMMA_CSV
    summary_by_scr_gamma_csv: Path | str = DEFAULT_SUMMARY_BY_SCR_GAMMA_CSV
    summary_by_disturbance_gamma_csv: Path | str = (
        DEFAULT_SUMMARY_BY_DISTURBANCE_GAMMA_CSV
    )
    key_findings_md: Path | str = DEFAULT_KEY_FINDINGS_MD
    schedule_doc_md: Path | str = DEFAULT_SCHEDULE_DOC_MD
    allow_overwrite_result_files: bool = False


@dataclass(frozen=True)
class SafetyScheduleGenerationResult:
    """In-memory Step 4 outputs."""

    validation: ScheduleSourceValidation
    manifest_rows: list[dict[str, Any]]
    schedule_rows: list[dict[str, Any]]
    candidate_rows: list[dict[str, Any]]
    constraint_detail_rows: list[dict[str, Any]]
    baseline_rows: list[dict[str, Any]]
    summary_by_gamma_rows: list[dict[str, Any]]
    summary_by_scr_gamma_rows: list[dict[str, Any]]
    summary_by_disturbance_gamma_rows: list[dict[str, Any]]
    key_findings_markdown: str
    schedule_doc_markdown: str


SOURCE_MANIFEST_COLUMNS: tuple[str, ...] = (
    "source_file",
    "source_path",
    "row_count",
    "column_count",
    "columns",
    "compatible",
    "reason",
    "score_column",
    "missing_required_columns",
    "gamma_values",
    "selector_types",
    "scenario_group_count",
    "candidate_count",
)

SCHEDULE_COLUMNS: tuple[str, ...] = (
    "source_file",
    "SCR",
    "disturbance_mag",
    "gamma",
    "selector_type",
    "selection_mode",
    "fallback_policy",
    "penalty_weight",
    "selected_J",
    "selected_D",
    "selected_candidate_id",
    "selected_source_row_id",
    "selected_performance_score",
    "selected_overall_safe",
    "selected_violation_count",
    "selected_total_violation_severity",
    "selected_worst_violation_name",
    "selected_worst_violation_severity",
    "safe_candidate_count",
    "unsafe_candidate_count",
    "total_candidate_count",
    "fallback_used",
    "fallback_reason",
    "rejected_candidate_count",
)

CANDIDATE_COLUMNS: tuple[str, ...] = (
    "source_file",
    "SCR",
    "disturbance_mag",
    "gamma",
    "selector_type",
    "selection_mode",
    "fallback_policy",
    "penalty_weight",
    "J",
    "D",
    "candidate_id",
    "source_row_id",
    "performance_score",
    "overall_safe",
    "violation_count",
    "total_violation_severity",
    "worst_violation_name",
    "worst_violation_severity",
    "selection_score",
    "rank",
    "selected_candidate",
    "rejection_reason",
)

CONSTRAINT_DETAIL_COLUMNS: tuple[str, ...] = (
    "source_file",
    "SCR",
    "disturbance_mag",
    "gamma",
    "selector_type",
    "selection_mode",
    "candidate_id",
    "source_row_id",
    "J",
    "D",
    "selected_candidate",
    "constraint_name",
    "metric_key",
    "observed_value",
    "base_limit",
    "effective_limit",
    "direction",
    "safe",
    "violation_amount",
    "normalized_violation_severity",
    "signed_margin",
    "normalized_margin",
    "unit",
    "is_proxy",
    "enabled",
    "evaluable",
    "reason",
)

BASELINE_COLUMNS: tuple[str, ...] = (
    "source_file",
    "baseline_type",
    "baseline_scope",
    "SCR",
    "disturbance_mag",
    "gamma",
    "candidate_found",
    "selected_J",
    "selected_D",
    "selected_candidate_id",
    "selected_source_row_id",
    "selected_performance_score",
    "selected_overall_safe",
    "selected_violation_count",
    "selected_total_violation_severity",
    "selected_worst_violation_name",
    "selected_worst_violation_severity",
    "fallback_used",
    "fallback_reason",
    "missing_reason",
    "is_oracle",
    "is_upper_bound",
    "selection_ignored_safety",
    "global_safe_group_count",
    "global_total_group_count",
    "global_safe_across_all_groups",
    "global_mean_performance_score",
    "global_mean_total_violation_severity",
    "baseline_note",
)

SUMMARY_COLUMNS: tuple[str, ...] = (
    "gamma",
    "selector_type",
    "schedule_group_count",
    "mean_selected_performance_score",
    "safe_selection_ratio",
    "fallback_rate",
    "mean_safe_candidate_count",
    "mean_selected_total_violation_severity",
    "most_common_selected_worst_violation",
    "mean_selected_J",
    "mean_selected_D",
    "fraction_selected_at_J_min",
    "fraction_selected_at_J_max",
    "fraction_selected_at_D_min",
    "fraction_selected_at_D_max",
)

SUMMARY_BY_SCR_GAMMA_COLUMNS: tuple[str, ...] = (
    "SCR",
    *SUMMARY_COLUMNS,
)

SUMMARY_BY_DISTURBANCE_GAMMA_COLUMNS: tuple[str, ...] = (
    "disturbance_mag",
    *SUMMARY_COLUMNS,
)


def validate_schedule_source(path: Path | str) -> ScheduleSourceValidation:
    """Validate the primary schedule-generation source CSV."""

    csv_path = Path(path)
    try:
        rows, columns = read_csv_rows(csv_path)
        read_error = ""
    except (FileNotFoundError, ValueError, OSError) as exc:
        rows = []
        columns = []
        read_error = str(exc)

    score_column = next(
        (column for column in PERFORMANCE_SCORE_COLUMNS if column in columns),
        "",
    )
    missing = [column for column in REQUIRED_SOURCE_COLUMNS if column not in columns]
    if not score_column:
        missing.append("score|performance_score|objective_score")

    compatible = not read_error and not missing and bool(rows)
    if read_error:
        reason = read_error
    elif not rows:
        reason = "CSV has no data rows"
    elif missing:
        reason = "missing required columns: " + ", ".join(missing)
    else:
        reason = "compatible"

    return ScheduleSourceValidation(
        path=csv_path,
        row_count=len(rows),
        columns=tuple(columns),
        score_column=score_column,
        missing_required_columns=tuple(missing),
        compatible=compatible,
        reason=reason,
    )


def load_schedule_source(
    path: Path | str,
) -> tuple[list[dict[str, Any]], ScheduleSourceValidation]:
    """Read and normalize a validated schedule source."""

    validation = validate_schedule_source(path)
    if not validation.compatible:
        raise ValueError(
            "Schedule source is not suitable for Step 4 generation: "
            f"{validation.reason}"
        )

    rows, _ = read_csv_rows(validation.path)
    normalized: list[dict[str, Any]] = []
    for source_row_id, row in enumerate(rows):
        normalized_row = dict(row)
        normalized_row["source_file"] = validation.path.name
        normalized_row["source_path"] = _display_path(validation.path)
        normalized_row["source_row_id"] = source_row_id
        normalized_row["source_csv_line_number"] = source_row_id + 2
        normalized_row["performance_score"] = _required_float(
            row.get(validation.score_column),
            f"{validation.score_column} at source row {source_row_id}",
        )
        if _blank(normalized_row.get("candidate_id")):
            normalized_row["candidate_id"] = (
                normalized_row.get("case_id") or f"source_row_{source_row_id}"
            )
        for column in REQUIRED_SOURCE_COLUMNS:
            normalized_row[column] = _required_float(
                normalized_row.get(column),
                f"{column} at source row {source_row_id}",
            )
        normalized.append(normalized_row)
    return normalized, validation


def generate_schedule_tables(
    rows: Sequence[Mapping[str, Any]],
    *,
    gammas: Sequence[float] = DEFAULT_GAMMAS,
    selector_configs: Sequence[SafetyScheduleSelectorConfig] = (
        DEFAULT_SELECTOR_CONFIGS
    ),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate schedule, candidate-diagnostic, and constraint-detail rows."""

    groups = grouped_candidate_rows(rows)
    schedule_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    constraint_detail_rows: list[dict[str, Any]] = []

    for group_key, group_rows in groups.items():
        scr, disturbance = group_key
        for gamma in gammas:
            for selector in selector_configs:
                penalty_weight = (
                    selector.penalty_weight
                    if selector.penalty_weight is not None
                    else 1.0
                )
                result = select_safety_candidate(
                    group_rows,
                    gamma=gamma,
                    selection_mode=selector.selection_mode,
                    fallback_policy=selector.fallback_policy,
                    penalty_weight=penalty_weight,
                    include_diagnostics=True,
                )
                selected_source_row_id = result.selected_candidate.get(
                    "source_row_id",
                    "",
                )
                schedule_rows.append(
                    _ordered(
                        {
                            "source_file": _source_file_for_rows(group_rows),
                            "SCR": scr,
                            "disturbance_mag": disturbance,
                            "gamma": float(gamma),
                            "selector_type": selector.selector_type,
                            "selection_mode": result.selection_mode,
                            "fallback_policy": result.fallback_policy or "",
                            "penalty_weight": (
                                penalty_weight
                                if selector.selection_mode == SOFT_PENALTY_MODE
                                else ""
                            ),
                            "selected_J": result.selected_J,
                            "selected_D": result.selected_D,
                            "selected_candidate_id": result.selected_candidate_id or "",
                            "selected_source_row_id": selected_source_row_id,
                            "selected_performance_score": (
                                result.selected_performance_score
                            ),
                            "selected_overall_safe": result.selected_overall_safe,
                            "selected_violation_count": result.selected_violation_count,
                            "selected_total_violation_severity": (
                                result.selected_total_violation_severity
                            ),
                            "selected_worst_violation_name": (
                                result.selected_worst_violation_name or ""
                            ),
                            "selected_worst_violation_severity": (
                                result.selected_worst_violation_severity
                            ),
                            "safe_candidate_count": result.safe_candidate_count,
                            "unsafe_candidate_count": result.unsafe_candidate_count,
                            "total_candidate_count": result.total_candidate_count,
                            "fallback_used": result.fallback_used,
                            "fallback_reason": result.fallback_reason,
                            "rejected_candidate_count": (
                                result.rejected_candidate_count
                            ),
                        },
                        SCHEDULE_COLUMNS,
                    )
                )

                diagnostics = result.ranked_candidates or ()
                for diagnostic in diagnostics:
                    source_row = group_rows[int(diagnostic["candidate_index"])]
                    candidate_selected = (
                        source_row.get("source_row_id") == selected_source_row_id
                    )
                    candidate_rows.append(
                        _ordered(
                            {
                                "source_file": source_row.get("source_file", ""),
                                "SCR": scr,
                                "disturbance_mag": disturbance,
                                "gamma": float(gamma),
                                "selector_type": selector.selector_type,
                                "selection_mode": result.selection_mode,
                                "fallback_policy": result.fallback_policy or "",
                                "penalty_weight": (
                                    penalty_weight
                                    if selector.selection_mode
                                    == SOFT_PENALTY_MODE
                                    else ""
                                ),
                                "J": diagnostic.get("J"),
                                "D": diagnostic.get("D"),
                                "candidate_id": diagnostic.get("candidate_id") or "",
                                "source_row_id": source_row.get("source_row_id", ""),
                                "performance_score": diagnostic.get(
                                    "performance_score",
                                ),
                                "overall_safe": diagnostic.get("overall_safe"),
                                "violation_count": diagnostic.get("violation_count"),
                                "total_violation_severity": diagnostic.get(
                                    "total_violation_severity",
                                ),
                                "worst_violation_name": (
                                    diagnostic.get("worst_violation_name") or ""
                                ),
                                "worst_violation_severity": diagnostic.get(
                                    "worst_violation_severity",
                                ),
                                "selection_score": diagnostic.get("selection_score"),
                                "rank": diagnostic.get("rank"),
                                "selected_candidate": candidate_selected,
                                "rejection_reason": diagnostic.get(
                                    "rejection_reason",
                                    "",
                                ),
                            },
                            CANDIDATE_COLUMNS,
                        )
                    )

                    safety = evaluate_candidate_safety(source_row, gamma=gamma)
                    for detail in safety.details:
                        constraint_detail_rows.append(
                            _ordered(
                                {
                                    "source_file": source_row.get("source_file", ""),
                                    "SCR": scr,
                                    "disturbance_mag": disturbance,
                                    "gamma": float(gamma),
                                    "selector_type": selector.selector_type,
                                    "selection_mode": result.selection_mode,
                                    "candidate_id": (
                                        diagnostic.get("candidate_id") or ""
                                    ),
                                    "source_row_id": source_row.get(
                                        "source_row_id",
                                        "",
                                    ),
                                    "J": source_row.get("J", ""),
                                    "D": source_row.get("D", ""),
                                    "selected_candidate": candidate_selected,
                                    "constraint_name": detail.name,
                                    "metric_key": detail.metric_key,
                                    "observed_value": detail.observed_value,
                                    "base_limit": detail.base_limit,
                                    "effective_limit": detail.effective_limit,
                                    "direction": detail.direction,
                                    "safe": detail.safe,
                                    "violation_amount": detail.violation_amount,
                                    "normalized_violation_severity": (
                                        detail.normalized_violation_severity
                                    ),
                                    "signed_margin": detail.signed_margin,
                                    "normalized_margin": detail.normalized_margin,
                                    "unit": detail.unit or "",
                                    "is_proxy": detail.is_proxy,
                                    "enabled": detail.enabled,
                                    "evaluable": detail.evaluable,
                                    "reason": detail.reason or "",
                                },
                                CONSTRAINT_DETAIL_COLUMNS,
                            )
                        )

    return schedule_rows, candidate_rows, constraint_detail_rows


def generate_baseline_table(
    rows: Sequence[Mapping[str, Any]],
    *,
    gammas: Sequence[float] = DEFAULT_GAMMAS,
) -> list[dict[str, Any]]:
    """Generate offline baseline rows from existing candidate data only."""

    groups = grouped_candidate_rows(rows)
    fixed_pair_rows = grouped_by_fixed_pair(rows)
    source_file = _source_file_for_rows(rows)
    baseline_rows: list[dict[str, Any]] = []

    best_perf_pair, best_perf_mean = best_fixed_performance_pair(rows)

    for gamma in gammas:
        best_safe_choice = best_fixed_safe_pair(rows, gamma=gamma)
        for (scr, disturbance), group_rows in groups.items():
            nominal = find_candidate(group_rows, NOMINAL_FIXED_J, NOMINAL_FIXED_D)
            baseline_rows.append(
                baseline_result_row(
                    source_file=source_file,
                    baseline_type="nominal_fixed",
                    baseline_scope="global_fixed",
                    scr=scr,
                    disturbance=disturbance,
                    gamma=gamma,
                    candidate=nominal,
                    missing_reason=(
                        ""
                        if nominal is not None
                        else "nominal J=0.10, D=2.0 candidate not found"
                    ),
                    note="Nominal fixed J=0.10, D=2.0 if present in source table.",
                )
            )

            best_perf_candidate = find_candidate(
                group_rows,
                best_perf_pair[0],
                best_perf_pair[1],
            )
            baseline_rows.append(
                baseline_result_row(
                    source_file=source_file,
                    baseline_type="best_fixed_performance",
                    baseline_scope="global_fixed",
                    scr=scr,
                    disturbance=disturbance,
                    gamma=gamma,
                    candidate=best_perf_candidate,
                    missing_reason=(
                        ""
                        if best_perf_candidate is not None
                        else "global best-performance fixed pair not found"
                    ),
                    global_mean_performance_score=best_perf_mean,
                    note=(
                        "Single fixed J,D pair minimizing mean performance score "
                        "over the design grid, ignoring safety during selection."
                    ),
                )
            )

            best_safe_candidate = find_candidate(
                group_rows,
                best_safe_choice["J"],
                best_safe_choice["D"],
            )
            baseline_rows.append(
                baseline_result_row(
                    source_file=source_file,
                    baseline_type="best_fixed_safe",
                    baseline_scope="global_fixed_per_gamma",
                    scr=scr,
                    disturbance=disturbance,
                    gamma=gamma,
                    candidate=best_safe_candidate,
                    missing_reason=(
                        ""
                        if best_safe_candidate is not None
                        else "global best-safe fixed pair not found"
                    ),
                    global_safe_group_count=best_safe_choice["safe_group_count"],
                    global_total_group_count=best_safe_choice["total_group_count"],
                    global_safe_across_all_groups=best_safe_choice[
                        "safe_across_all_groups"
                    ],
                    global_mean_performance_score=best_safe_choice[
                        "mean_performance_score"
                    ],
                    global_mean_total_violation_severity=best_safe_choice[
                        "mean_total_violation_severity"
                    ],
                    note=(
                        "No fixed pair is safe across all groups."
                        if not best_safe_choice["safe_across_all_groups"]
                        else "Single fixed J,D pair safe across all groups."
                    ),
                )
            )

            oracle_result = select_safety_candidate(
                group_rows,
                gamma=gamma,
                selection_mode=HARD_CONSTRAINT_MODE,
                fallback_policy=MINIMUM_VIOLATION_FALLBACK,
            )
            baseline_rows.append(
                baseline_result_row(
                    source_file=source_file,
                    baseline_type="oracle_safe_per_case",
                    baseline_scope="per_case_oracle",
                    scr=scr,
                    disturbance=disturbance,
                    gamma=gamma,
                    candidate=oracle_result.selected_candidate,
                    fallback_used=oracle_result.fallback_used,
                    fallback_reason=oracle_result.fallback_reason,
                    is_oracle=True,
                    is_upper_bound=True,
                    note=(
                        "Offline per-case upper-bound: best safe candidate when "
                        "available, otherwise minimum-violation fallback."
                    ),
                )
            )

            unconstrained_candidate = min(
                group_rows,
                key=lambda row: (
                    _required_float(row.get("performance_score"), "performance_score"),
                    _required_float(row.get("J"), "J"),
                    _required_float(row.get("D"), "D"),
                ),
            )
            baseline_rows.append(
                baseline_result_row(
                    source_file=source_file,
                    baseline_type="unconstrained_oracle_per_case",
                    baseline_scope="per_case_oracle",
                    scr=scr,
                    disturbance=disturbance,
                    gamma=gamma,
                    candidate=unconstrained_candidate,
                    is_oracle=True,
                    is_upper_bound=True,
                    selection_ignored_safety=True,
                    note=(
                        "Offline per-case performance oracle: selection ignores "
                        "safety, then reports safety metrics."
                    ),
                )
            )

    # Keep deterministic order independent of dictionary insertion details.
    baseline_rows.sort(
        key=lambda row: (
            str(row["baseline_type"]),
            _sort_value(row["gamma"]),
            _sort_value(row["SCR"]),
            _sort_value(row["disturbance_mag"]),
        )
    )
    _ = fixed_pair_rows
    return baseline_rows


def baseline_result_row(
    *,
    source_file: str,
    baseline_type: str,
    baseline_scope: str,
    scr: Any,
    disturbance: Any,
    gamma: Any,
    candidate: Optional[Mapping[str, Any]],
    missing_reason: str = "",
    fallback_used: bool = False,
    fallback_reason: str = "",
    is_oracle: bool = False,
    is_upper_bound: bool = False,
    selection_ignored_safety: bool = False,
    global_safe_group_count: Any = "",
    global_total_group_count: Any = "",
    global_safe_across_all_groups: Any = "",
    global_mean_performance_score: Any = "",
    global_mean_total_violation_severity: Any = "",
    note: str = "",
) -> dict[str, Any]:
    """Render one baseline row and evaluate safety when a candidate exists."""

    if candidate is None:
        return _ordered(
            {
                "source_file": source_file,
                "baseline_type": baseline_type,
                "baseline_scope": baseline_scope,
                "SCR": scr,
                "disturbance_mag": disturbance,
                "gamma": float(gamma),
                "candidate_found": False,
                "missing_reason": missing_reason,
                "fallback_used": fallback_used,
                "fallback_reason": fallback_reason,
                "is_oracle": is_oracle,
                "is_upper_bound": is_upper_bound,
                "selection_ignored_safety": selection_ignored_safety,
                "global_safe_group_count": global_safe_group_count,
                "global_total_group_count": global_total_group_count,
                "global_safe_across_all_groups": global_safe_across_all_groups,
                "global_mean_performance_score": global_mean_performance_score,
                "global_mean_total_violation_severity": (
                    global_mean_total_violation_severity
                ),
                "baseline_note": note,
            },
            BASELINE_COLUMNS,
        )

    safety = evaluate_candidate_safety(candidate, gamma=gamma)
    return _ordered(
        {
            "source_file": source_file,
            "baseline_type": baseline_type,
            "baseline_scope": baseline_scope,
            "SCR": scr,
            "disturbance_mag": disturbance,
            "gamma": float(gamma),
            "candidate_found": True,
            "selected_J": candidate.get("J", ""),
            "selected_D": candidate.get("D", ""),
            "selected_candidate_id": candidate.get("candidate_id", "")
            or candidate.get("case_id", ""),
            "selected_source_row_id": candidate.get("source_row_id", ""),
            "selected_performance_score": candidate.get("performance_score", ""),
            "selected_overall_safe": safety.overall_safe,
            "selected_violation_count": safety.violation_count,
            "selected_total_violation_severity": safety.total_violation_severity,
            "selected_worst_violation_name": safety.worst_violation_name or "",
            "selected_worst_violation_severity": safety.worst_violation_severity,
            "fallback_used": fallback_used,
            "fallback_reason": fallback_reason,
            "missing_reason": missing_reason,
            "is_oracle": is_oracle,
            "is_upper_bound": is_upper_bound,
            "selection_ignored_safety": selection_ignored_safety,
            "global_safe_group_count": global_safe_group_count,
            "global_total_group_count": global_total_group_count,
            "global_safe_across_all_groups": global_safe_across_all_groups,
            "global_mean_performance_score": global_mean_performance_score,
            "global_mean_total_violation_severity": (
                global_mean_total_violation_severity
            ),
            "baseline_note": note,
        },
        BASELINE_COLUMNS,
    )


def best_fixed_performance_pair(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[tuple[float, float], float]:
    """Return the fixed J,D pair with lowest mean performance score."""

    grouped = grouped_by_fixed_pair(rows)
    if not grouped:
        raise ValueError("No fixed J,D candidates are available.")
    scored = []
    for pair, pair_rows in grouped.items():
        mean_score = _mean(
            [
                _required_float(row.get("performance_score"), "performance_score")
                for row in pair_rows
            ]
        )
        scored.append((mean_score, pair[0], pair[1]))
    mean_score, j_value, d_value = min(scored)
    return (j_value, d_value), mean_score


def best_fixed_safe_pair(
    rows: Sequence[Mapping[str, Any]],
    *,
    gamma: Any,
) -> dict[str, Any]:
    """Select one fixed J,D pair globally for a gamma using hard safety metrics."""

    groups = grouped_candidate_rows(rows)
    fixed_pairs = grouped_by_fixed_pair(rows)
    candidates: list[dict[str, Any]] = []
    for pair, pair_rows in fixed_pairs.items():
        by_group = {
            _group_key(row): row
            for row in pair_rows
        }
        safe_count = 0
        severities: list[float] = []
        scores: list[float] = []
        missing_count = 0
        for group_key in groups:
            row = by_group.get(group_key)
            if row is None:
                missing_count += 1
                severities.append(math.inf)
                continue
            safety = evaluate_candidate_safety(row, gamma=gamma)
            if safety.overall_safe:
                safe_count += 1
            severities.append(safety.total_violation_severity)
            scores.append(_required_float(row.get("performance_score"), "score"))
        total_group_count = len(groups)
        mean_severity = _mean(severities)
        mean_score = _mean(scores)
        safe_across_all = safe_count == total_group_count and missing_count == 0
        candidates.append(
            {
                "J": pair[0],
                "D": pair[1],
                "safe_group_count": safe_count,
                "total_group_count": total_group_count,
                "missing_group_count": missing_count,
                "safe_across_all_groups": safe_across_all,
                "mean_total_violation_severity": mean_severity,
                "mean_performance_score": mean_score,
            }
        )

    if not candidates:
        raise ValueError("No fixed J,D candidates are available.")
    return min(
        candidates,
        key=lambda item: (
            -int(item["safe_group_count"]),
            _sort_value(item["mean_total_violation_severity"]),
            _sort_value(item["mean_performance_score"]),
            _sort_value(item["J"]),
            _sort_value(item["D"]),
        ),
    )


def summarize_schedule_rows(
    schedule_rows: Sequence[Mapping[str, Any]],
    group_columns: Sequence[str],
    *,
    j_min: Optional[float] = None,
    j_max: Optional[float] = None,
    d_min: Optional[float] = None,
    d_max: Optional[float] = None,
) -> list[dict[str, Any]]:
    """Summarize selected schedule rows for gamma/SCR/disturbance tables."""

    grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in schedule_rows:
        grouped[tuple(row.get(column, "") for column in group_columns)].append(row)

    output: list[dict[str, Any]] = []
    for group_key in sorted(grouped, key=_sort_tuple):
        rows = grouped[group_key]
        values = dict(zip(group_columns, group_key))
        summary = {
            **values,
            "schedule_group_count": len(rows),
            "mean_selected_performance_score": _mean(
                _numeric_values(rows, "selected_performance_score")
            ),
            "safe_selection_ratio": _ratio(
                _as_bool(row.get("selected_overall_safe")) for row in rows
            ),
            "fallback_rate": _ratio(
                _as_bool(row.get("fallback_used")) for row in rows
            ),
            "mean_safe_candidate_count": _mean(
                _numeric_values(rows, "safe_candidate_count")
            ),
            "mean_selected_total_violation_severity": _mean(
                _numeric_values(rows, "selected_total_violation_severity")
            ),
            "most_common_selected_worst_violation": _most_common(
                Counter(
                    str(row.get("selected_worst_violation_name") or "").strip()
                    for row in rows
                    if str(row.get("selected_worst_violation_name") or "").strip()
                )
            ),
            "mean_selected_J": _mean(_numeric_values(rows, "selected_J")),
            "mean_selected_D": _mean(_numeric_values(rows, "selected_D")),
            "fraction_selected_at_J_min": _fraction_at_value(
                rows,
                "selected_J",
                j_min,
            ),
            "fraction_selected_at_J_max": _fraction_at_value(
                rows,
                "selected_J",
                j_max,
            ),
            "fraction_selected_at_D_min": _fraction_at_value(
                rows,
                "selected_D",
                d_min,
            ),
            "fraction_selected_at_D_max": _fraction_at_value(
                rows,
                "selected_D",
                d_max,
            ),
        }
        columns = tuple(group_columns) + tuple(
            column
            for column in SUMMARY_COLUMNS
            if column not in group_columns
        )
        output.append(_ordered(summary, columns))
    return output


def run_safety_schedule_generation(
    config: SafetyScheduleGenerationConfig | None = None,
) -> SafetyScheduleGenerationResult:
    """Run Step 4 schedule generation and write configured outputs."""

    cfg = config or SafetyScheduleGenerationConfig()
    rows, validation = load_schedule_source(cfg.source_csv)

    result_paths = (
        cfg.source_manifest_csv,
        cfg.candidates_csv,
        cfg.schedules_csv,
        cfg.constraint_details_csv,
        cfg.baseline_table_csv,
        cfg.summary_by_gamma_csv,
        cfg.summary_by_scr_gamma_csv,
        cfg.summary_by_disturbance_gamma_csv,
        cfg.key_findings_md,
    )
    if not cfg.allow_overwrite_result_files:
        existing = [Path(path) for path in result_paths if Path(path).exists()]
        if existing:
            names = ", ".join(_display_path(path) for path in existing)
            raise FileExistsError(
                "Refusing to overwrite existing Step 4 result files: " + names
            )

    schedule_rows, candidate_rows, detail_rows = generate_schedule_tables(
        rows,
        gammas=cfg.gammas,
        selector_configs=cfg.selector_configs,
    )
    baseline_rows = generate_baseline_table(rows, gammas=cfg.gammas)

    j_values = _numeric_values(rows, "J")
    d_values = _numeric_values(rows, "D")
    summary_kwargs = {
        "j_min": min(j_values) if j_values else None,
        "j_max": max(j_values) if j_values else None,
        "d_min": min(d_values) if d_values else None,
        "d_max": max(d_values) if d_values else None,
    }
    summary_by_gamma = summarize_schedule_rows(
        schedule_rows,
        ("gamma", "selector_type"),
        **summary_kwargs,
    )
    summary_by_scr_gamma = summarize_schedule_rows(
        schedule_rows,
        ("SCR", "gamma", "selector_type"),
        **summary_kwargs,
    )
    summary_by_disturbance_gamma = summarize_schedule_rows(
        schedule_rows,
        ("disturbance_mag", "gamma", "selector_type"),
        **summary_kwargs,
    )

    manifest_rows = [
        manifest_row(
            validation=validation,
            rows=rows,
            gammas=cfg.gammas,
            selector_configs=cfg.selector_configs,
        )
    ]
    key_findings = render_key_findings_markdown(
        schedule_rows=schedule_rows,
        candidate_rows=candidate_rows,
        baseline_rows=baseline_rows,
        gammas=cfg.gammas,
        main_selector_type="hard_min_violation",
    )
    schedule_doc = render_schedule_doc_markdown(
        validation=validation,
        gammas=cfg.gammas,
        selector_configs=cfg.selector_configs,
    )

    write_csv(cfg.source_manifest_csv, SOURCE_MANIFEST_COLUMNS, manifest_rows)
    write_csv(cfg.candidates_csv, CANDIDATE_COLUMNS, candidate_rows)
    write_csv(cfg.schedules_csv, SCHEDULE_COLUMNS, schedule_rows)
    write_csv(cfg.constraint_details_csv, CONSTRAINT_DETAIL_COLUMNS, detail_rows)
    write_csv(cfg.baseline_table_csv, BASELINE_COLUMNS, baseline_rows)
    write_csv(cfg.summary_by_gamma_csv, SUMMARY_COLUMNS, summary_by_gamma)
    write_csv(
        cfg.summary_by_scr_gamma_csv,
        SUMMARY_BY_SCR_GAMMA_COLUMNS,
        summary_by_scr_gamma,
    )
    write_csv(
        cfg.summary_by_disturbance_gamma_csv,
        SUMMARY_BY_DISTURBANCE_GAMMA_COLUMNS,
        summary_by_disturbance_gamma,
    )
    write_text(cfg.key_findings_md, key_findings)
    write_text(cfg.schedule_doc_md, schedule_doc)

    return SafetyScheduleGenerationResult(
        validation=validation,
        manifest_rows=manifest_rows,
        schedule_rows=schedule_rows,
        candidate_rows=candidate_rows,
        constraint_detail_rows=detail_rows,
        baseline_rows=baseline_rows,
        summary_by_gamma_rows=summary_by_gamma,
        summary_by_scr_gamma_rows=summary_by_scr_gamma,
        summary_by_disturbance_gamma_rows=summary_by_disturbance_gamma,
        key_findings_markdown=key_findings,
        schedule_doc_markdown=schedule_doc,
    )


def manifest_row(
    *,
    validation: ScheduleSourceValidation,
    rows: Sequence[Mapping[str, Any]],
    gammas: Sequence[float],
    selector_configs: Sequence[SafetyScheduleSelectorConfig],
) -> dict[str, Any]:
    """Render the source manifest row."""

    return _ordered(
        {
            "source_file": validation.path.name,
            "source_path": _display_path(validation.path),
            "row_count": validation.row_count,
            "column_count": len(validation.columns),
            "columns": "|".join(validation.columns),
            "compatible": validation.compatible,
            "reason": validation.reason,
            "score_column": validation.score_column,
            "missing_required_columns": "|".join(
                validation.missing_required_columns
            ),
            "gamma_values": "|".join(_format_number(gamma) for gamma in gammas),
            "selector_types": "|".join(
                selector.selector_type for selector in selector_configs
            ),
            "scenario_group_count": len(grouped_candidate_rows(rows)),
            "candidate_count": len(rows),
        },
        SOURCE_MANIFEST_COLUMNS,
    )


def render_key_findings_markdown(
    *,
    schedule_rows: Sequence[Mapping[str, Any]],
    candidate_rows: Sequence[Mapping[str, Any]],
    baseline_rows: Sequence[Mapping[str, Any]],
    gammas: Sequence[float],
    main_selector_type: str = "hard_min_violation",
) -> str:
    """Render the Step 4 findings file from generated tables."""

    main_rows = [
        row for row in schedule_rows if row.get("selector_type") == main_selector_type
    ]
    gamma_change_count = count_groups_with_gamma_dependent_selection(main_rows)
    total_main_groups = len(
        {
            (row.get("SCR"), row.get("disturbance_mag"))
            for row in main_rows
        }
    )
    gamma_changed = gamma_change_count > 0
    safe_count_lines = safe_candidate_count_lines(main_rows, gammas)
    fallback_lines = fallback_rate_lines(schedule_rows, gammas)
    performance_lines = metric_by_gamma_lines(
        main_rows,
        gammas,
        "selected_performance_score",
        "mean selected performance score",
    )
    severity_lines = metric_by_gamma_lines(
        main_rows,
        gammas,
        "selected_total_violation_severity",
        "mean selected violation severity",
    )
    no_safe_lines = no_safe_candidate_lines(main_rows)
    conservative_statement = selector_conservativeness_statement(schedule_rows)
    safe_count_shrinks = monotonic_nonincreasing(
        [
            _mean(
                [
                    _required_float(row.get("safe_candidate_count"), "safe count")
                    for row in main_rows
                    if _same_float(row.get("gamma"), gamma)
                ]
            )
            for gamma in gammas
        ]
    )
    performance_worsened = first_last_increased(
        main_rows,
        gammas,
        "selected_performance_score",
    )
    severity_decreased = first_last_decreased(
        main_rows,
        gammas,
        "selected_total_violation_severity",
    )
    baseline_types = sorted(
        {
            str(row.get("baseline_type") or "")
            for row in baseline_rows
            if str(row.get("baseline_type") or "")
        }
    )
    candidate_count = len(candidate_rows)

    lines = [
        "# Safety-Factor Schedule Key Findings",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "This is offline schedule generation from existing sweep data. It does not validate a safety-aware controller, run new simulations, or prove real-grid or hardware safety.",
        "",
        "## Scope",
        "",
        f"- Main selector for directional findings: `{main_selector_type}`.",
        f"- Gamma values: {', '.join(_format_number(gamma) for gamma in gammas)}.",
        f"- Candidate diagnostic rows: {candidate_count}.",
        f"- Baselines generated: {', '.join(baseline_types)}.",
        "",
        "## Answers",
        "",
        f"1. Did gamma change selected J,D? {'Yes' if gamma_changed else 'No'}; {gamma_change_count}/{total_main_groups} SCR/disturbance groups changed at least one selected J,D pair across gamma for the main selector.",
        f"2. Did safe_candidate_count shrink as gamma increased? {'Yes' if safe_count_shrinks else 'No or not monotonically'} for the main selector.",
        *safe_count_lines,
        "3. How often was fallback needed by gamma?",
        *fallback_lines,
        f"4. Which selector type was most conservative? {conservative_statement}",
        "5. Which SCR/disturbance groups had no safe candidate?",
        *no_safe_lines,
        f"6. Did selected performance worsen as gamma increased? {'Yes' if performance_worsened else 'No'} for the main selector based on first-to-last mean score.",
        *performance_lines,
        f"7. Did selected violation severity decrease as gamma increased? {'Yes' if severity_decreased else 'No'} for the main selector based on first-to-last mean severity.",
        *severity_lines,
        "8. What does this suggest for the next closed-loop campaign? Use the generated schedules as offline candidates, prioritize the gamma values and SCR/disturbance groups where fallback appears, and keep a minimal campaign that compares performance-only, hard-min-violation, hard-best-performance, and soft-penalty schedules without changing model equations.",
        "9. What cannot be claimed yet? These tables do not show closed-loop safety-factor-aware control, formal safety guarantees, grid-code compliance, hardware safety, or superiority of any deployable controller.",
        "",
        "Proxy limits remain study diagnostics only. No thresholds were tuned here to force a desired result.",
    ]
    return "\n".join(lines) + "\n"


def render_schedule_doc_markdown(
    *,
    validation: ScheduleSourceValidation,
    gammas: Sequence[float],
    selector_configs: Sequence[SafetyScheduleSelectorConfig],
) -> str:
    """Render the paper-side Step 4 schedule-generation documentation."""

    selector_lines = [
        (
            f"- `{selector.selector_type}`: selection_mode=`{selector.selection_mode}`, "
            f"fallback_policy=`{selector.fallback_policy if selector.selection_mode == HARD_CONSTRAINT_MODE else ''}`, "
            f"penalty_weight=`{selector.penalty_weight if selector.penalty_weight is not None else ''}`."
        )
        for selector in selector_configs
    ]
    lines = [
        "# Safety Schedule Generation",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "## Purpose",
        "",
        "Step 4 defines safety-aware offline baselines and safety-factor schedule candidates from existing sweep result tables. The outputs are auditable tables that can later feed a minimal closed-loop safety-factor campaign.",
        "",
        "This is offline schedule generation from existing sweep data. It does not validate a safety-aware controller, does not run new simulations, and does not modify controller behavior.",
        "",
        "## Data Source",
        "",
        f"- Primary source used: `{_display_path(validation.path)}`.",
        f"- Source row count: {validation.row_count}.",
        f"- Required columns present: {'yes' if validation.compatible else 'no'}.",
        f"- Performance score column: `{validation.score_column}`.",
        "",
        "The generator requires `SCR`, `disturbance_mag`, `J`, `D`, one performance score column, and the four core safety metrics `rocof_abs_max`, `nadir`, `max_voltage_dev`, and `settling_time_freq`. If the primary source is missing any of these fields, schedule generation stops instead of using weaker aggregate-only alternatives.",
        "",
        "## Gamma Values",
        "",
        f"- {', '.join(_format_number(gamma) for gamma in gammas)}",
        "",
        "## Selector Types",
        "",
        *selector_lines,
        "",
        "Each selector is applied within each `SCR` and `disturbance_mag` group, using all available candidate `J,D` rows for that scenario and gamma.",
        "",
        "## Baselines",
        "",
        "- `nominal_fixed`: reports the candidate row for J=0.10 and D=2.0 when present.",
        "- `best_fixed_performance`: one global fixed J,D pair minimizing mean performance score, ignoring safety during selection.",
        "- `best_fixed_safe`: one global fixed J,D pair per gamma, preferring more safe scenario groups, then lower mean violation severity, then lower mean performance score.",
        "- `oracle_safe_per_case`: per-case offline upper bound that selects the best safe candidate when possible and minimum-violation fallback otherwise.",
        "- `unconstrained_oracle_per_case`: per-case performance oracle that ignores safety during selection and reports safety afterward.",
        "",
        "These baselines are not validated controllers. They are offline reference tables derived from existing sweep rows.",
        "",
        "## Schedule Logic",
        "",
        "For each `SCR`, `disturbance_mag`, `gamma`, and selector type, the generator evaluates candidate rows with the existing proxy safety constraints and records exactly one selected candidate. Hard mode chooses the lowest-score safe candidate when one exists. If no safe candidate exists, hard mode records fallback explicitly. Soft-penalty mode ranks by performance score plus penalty-weighted violation severity.",
        "",
        "Fallback means the candidate set contained no row satisfying all enabled proxy constraints for that scenario and gamma under hard mode. It is an infeasibility diagnostic, not evidence that the fallback candidate is safe.",
        "",
        "## Limitations",
        "",
        "- The schedule is generated only from existing sweep rows; no interpolation or new simulation is performed.",
        "- Constraint thresholds are study proxies, not official grid-code, hardware, current-limit, thermal, or DC-link limits.",
        "- The normalized violation severity is a ranking diagnostic, not a calibrated physical risk measure.",
        "- The oracle baselines use per-case knowledge and are not deployable controllers.",
        "",
        "## What This Step Can Claim",
        "",
        "- It produced auditable offline safety-factor schedule and baseline tables from an existing case-level sweep.",
        "- It quantified how gamma changes candidate safety counts, fallback use, selected parameters, and selected proxy violations within the available grid.",
        "- It prepared inputs for a future closed-loop safety-factor campaign.",
        "",
        "## What This Step Cannot Claim",
        "",
        "- It does not validate a safety-aware controller.",
        "- It does not prove real-grid or hardware safety.",
        "- It does not establish formal safety guarantees or grid-code compliance.",
        "- It does not show closed-loop safety-factor-aware control performance.",
        "",
        "## Future Use",
        "",
        "The next step should plan a minimal closed-loop campaign that consumes these offline schedule candidates, runs only the necessary cases, and compares performance, safety-constraint satisfaction, conservativeness, and performance-safety trade-offs while preserving the reduced-order model boundary.",
    ]
    return "\n".join(lines) + "\n"


def grouped_candidate_rows(
    rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[float, float], list[dict[str, Any]]]:
    """Group candidate rows by SCR and disturbance magnitude."""

    grouped: dict[tuple[float, float], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[_group_key(row)].append(dict(row))
    return dict(sorted(grouped.items(), key=lambda item: _sort_tuple(item[0])))


def grouped_by_fixed_pair(
    rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[float, float], list[dict[str, Any]]]:
    """Group candidate rows by fixed J,D pair."""

    grouped: dict[tuple[float, float], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                _required_float(row.get("J"), "J"),
                _required_float(row.get("D"), "D"),
            )
        ].append(dict(row))
    return dict(sorted(grouped.items(), key=lambda item: _sort_tuple(item[0])))


def find_candidate(
    rows: Sequence[Mapping[str, Any]],
    j_value: Any,
    d_value: Any,
) -> Optional[dict[str, Any]]:
    """Find a candidate matching J,D in a scenario group."""

    target_j = _required_float(j_value, "target J")
    target_d = _required_float(d_value, "target D")
    for row in rows:
        if _same_float(row.get("J"), target_j) and _same_float(row.get("D"), target_d):
            return dict(row)
    return None


def count_groups_with_gamma_dependent_selection(
    rows: Sequence[Mapping[str, Any]],
) -> int:
    """Count scenario groups whose selected J,D changes across gamma."""

    by_group: dict[tuple[Any, Any], set[tuple[float, float]]] = defaultdict(set)
    for row in rows:
        by_group[(row.get("SCR"), row.get("disturbance_mag"))].add(
            (
                _required_float(row.get("selected_J"), "selected_J"),
                _required_float(row.get("selected_D"), "selected_D"),
            )
        )
    return sum(1 for values in by_group.values() if len(values) > 1)


def no_safe_candidate_lines(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Render no-safe-candidate groups for key findings."""

    items = [
        (
            row.get("SCR"),
            row.get("disturbance_mag"),
            row.get("gamma"),
        )
        for row in rows
        if int(_required_float(row.get("safe_candidate_count"), "safe count")) == 0
    ]
    if not items:
        return ["- None for the main selector."]
    return [
        "- SCR="
        f"{_format_number(scr)}, disturbance_mag={_format_number(disturbance)}, "
        f"gamma={_format_number(gamma)}."
        for scr, disturbance, gamma in items
    ]


def safe_candidate_count_lines(
    rows: Sequence[Mapping[str, Any]],
    gammas: Sequence[float],
) -> list[str]:
    """Render mean safe candidate count by gamma."""

    output = []
    for gamma in gammas:
        values = [
            _required_float(row.get("safe_candidate_count"), "safe_candidate_count")
            for row in rows
            if _same_float(row.get("gamma"), gamma)
        ]
        output.append(
            f"- gamma={_format_number(gamma)} mean safe_candidate_count={_format_number(_mean(values))}."
        )
    return output


def fallback_rate_lines(
    rows: Sequence[Mapping[str, Any]],
    gammas: Sequence[float],
) -> list[str]:
    """Render fallback rates by gamma and selector type."""

    selector_types = sorted(
        {
            str(row.get("selector_type") or "")
            for row in rows
            if str(row.get("selector_type") or "")
        }
    )
    output: list[str] = []
    for gamma in gammas:
        parts = []
        for selector_type in selector_types:
            selected = [
                row
                for row in rows
                if _same_float(row.get("gamma"), gamma)
                and row.get("selector_type") == selector_type
            ]
            if selected:
                parts.append(
                    f"{selector_type}={_format_number(_ratio(_as_bool(row.get('fallback_used')) for row in selected))}"
                )
        output.append(f"- gamma={_format_number(gamma)} fallback_rate: " + ", ".join(parts) + ".")
    return output


def metric_by_gamma_lines(
    rows: Sequence[Mapping[str, Any]],
    gammas: Sequence[float],
    metric: str,
    label: str,
) -> list[str]:
    """Render mean metric values by gamma."""

    output = []
    for gamma in gammas:
        values = [
            _required_float(row.get(metric), metric)
            for row in rows
            if _same_float(row.get("gamma"), gamma)
        ]
        output.append(
            f"- gamma={_format_number(gamma)} {label}={_format_number(_mean(values))}."
        )
    return output


def selector_conservativeness_statement(
    rows: Sequence[Mapping[str, Any]],
) -> str:
    """Identify the most conservative selector from generated diagnostics."""

    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("selector_type") or "")].append(row)
    if not grouped:
        return "not assessable because no schedule rows were generated."

    scored = []
    for selector_type, selector_rows in grouped.items():
        safe_ratio = _ratio(
            _as_bool(row.get("selected_overall_safe")) for row in selector_rows
        )
        mean_severity = _mean(
            _numeric_values(selector_rows, "selected_total_violation_severity")
        )
        mean_score = _mean(
            _numeric_values(selector_rows, "selected_performance_score")
        )
        scored.append((selector_type, safe_ratio, mean_severity, mean_score))
    selector_type, safe_ratio, severity, score = sorted(
        scored,
        key=lambda item: (-item[1], item[2], -item[3], item[0]),
    )[0]
    return (
        f"`{selector_type}` by highest selected safe ratio and lowest mean "
        f"violation severity (safe_ratio={_format_number(safe_ratio)}, "
        f"mean_severity={_format_number(severity)}, "
        f"mean_score={_format_number(score)})."
    )


def monotonic_nonincreasing(values: Sequence[float]) -> bool:
    """Return True if finite values do not increase."""

    finite = [value for value in values if not math.isnan(value)]
    return all(b <= a + 1.0e-12 for a, b in zip(finite, finite[1:]))


def first_last_increased(
    rows: Sequence[Mapping[str, Any]],
    gammas: Sequence[float],
    metric: str,
) -> bool:
    """Return True if the final gamma mean is higher than the first gamma mean."""

    means = [
        _mean(
            [
                _required_float(row.get(metric), metric)
                for row in rows
                if _same_float(row.get("gamma"), gamma)
            ]
        )
        for gamma in gammas
    ]
    if not means or math.isnan(means[0]) or math.isnan(means[-1]):
        return False
    return means[-1] > means[0] + 1.0e-12


def first_last_decreased(
    rows: Sequence[Mapping[str, Any]],
    gammas: Sequence[float],
    metric: str,
) -> bool:
    """Return True if the final gamma mean is lower than the first gamma mean."""

    means = [
        _mean(
            [
                _required_float(row.get(metric), metric)
                for row in rows
                if _same_float(row.get("gamma"), gamma)
            ]
        )
        for gamma in gammas
    ]
    if not means or math.isnan(means[0]) or math.isnan(means[-1]):
        return False
    return means[-1] < means[0] - 1.0e-12


def read_csv_rows(path: Path | str) -> tuple[list[dict[str, str]], list[str]]:
    """Read a CSV as dictionaries with UTF-8 BOM handling."""

    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV does not exist: {csv_path}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV is not a file: {csv_path}")
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")
        return list(reader), list(reader.fieldnames)


def write_csv(
    path: Path | str,
    columns: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    """Write rows to CSV using a stable column order."""

    csv_path = Path(path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _csv_value(row.get(column, "")) for column in columns})


def write_text(path: Path | str, text: str) -> None:
    """Write a UTF-8 text artifact."""

    text_path = Path(path)
    text_path.parent.mkdir(parents=True, exist_ok=True)
    text_path.write_text(text, encoding="utf-8")


def _group_key(row: Mapping[str, Any]) -> tuple[float, float]:
    return (
        _required_float(row.get("SCR"), "SCR"),
        _required_float(row.get("disturbance_mag"), "disturbance_mag"),
    )


def _source_file_for_rows(rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        return ""
    return str(rows[0].get("source_file") or "")


def _required_float(value: Any, name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric; got {value!r}.") from exc
    if math.isnan(parsed):
        raise ValueError(f"{name} must not be NaN.")
    return parsed


def _numeric_values(rows: Sequence[Mapping[str, Any]], column: str) -> list[float]:
    values = []
    for row in rows:
        value = row.get(column)
        if _blank(value):
            continue
        values.append(_required_float(value, column))
    return values


def _mean(values: Sequence[float]) -> float:
    if not values:
        return math.nan
    if any(math.isinf(value) for value in values):
        return math.inf
    return sum(values) / len(values)


def _ratio(values: Iterable[bool]) -> float:
    parsed = list(values)
    if not parsed:
        return math.nan
    return sum(1 for value in parsed if value) / len(parsed)


def _fraction_at_value(
    rows: Sequence[Mapping[str, Any]],
    column: str,
    target: Optional[float],
) -> Any:
    if target is None:
        return ""
    values = _numeric_values(rows, column)
    if not values:
        return math.nan
    return sum(1 for value in values if _same_float(value, target)) / len(values)


def _same_float(left: Any, right: Any, *, tol: float = 1.0e-9) -> bool:
    try:
        return abs(float(left) - float(right)) <= tol
    except (TypeError, ValueError):
        return False


def _sort_value(value: Any) -> tuple[int, float | str]:
    if _blank(value):
        return (1, "")
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return (1, str(value))
    if math.isnan(parsed):
        return (1, "")
    return (0, parsed)


def _sort_tuple(values: Sequence[Any]) -> tuple[Any, ...]:
    return tuple(_sort_value(value) for value in values)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _blank(value: Any) -> bool:
    return value is None or str(value).strip() == ""


def _most_common(counter: Counter[str]) -> str:
    if not counter:
        return ""
    return sorted(counter.items(), key=lambda item: (-item[1], item[0]))[0][0]


def _ordered(row: Mapping[str, Any], columns: Sequence[str]) -> dict[str, Any]:
    return {column: row.get(column, "") for column in columns}


def _display_path(path: Path | str) -> str:
    path_obj = Path(path)
    try:
        return path_obj.resolve().relative_to(REPO_DIR.resolve()).as_posix()
    except ValueError:
        return path_obj.as_posix()


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
    return value


def _format_number(value: Any) -> str:
    if _blank(value):
        return ""
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(parsed):
        return "nan"
    if math.isinf(parsed):
        return "inf" if parsed > 0 else "-inf"
    return f"{parsed:g}"


__all__ = [
    "BASELINE_COLUMNS",
    "CANDIDATE_COLUMNS",
    "CONSTRAINT_DETAIL_COLUMNS",
    "DEFAULT_GAMMAS",
    "DEFAULT_SELECTOR_CONFIGS",
    "DEFAULT_SOURCE_CSV",
    "GROUP_COLUMNS",
    "PERFORMANCE_SCORE_COLUMNS",
    "REQUIRED_SOURCE_COLUMNS",
    "SCHEDULE_COLUMNS",
    "SUMMARY_COLUMNS",
    "SOURCE_MANIFEST_COLUMNS",
    "SafetyScheduleGenerationConfig",
    "SafetyScheduleGenerationResult",
    "SafetyScheduleSelectorConfig",
    "ScheduleSourceValidation",
    "best_fixed_performance_pair",
    "best_fixed_safe_pair",
    "find_candidate",
    "generate_baseline_table",
    "generate_schedule_tables",
    "grouped_candidate_rows",
    "load_schedule_source",
    "manifest_row",
    "render_key_findings_markdown",
    "render_schedule_doc_markdown",
    "run_safety_schedule_generation",
    "summarize_schedule_rows",
    "validate_schedule_source",
]
