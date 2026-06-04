"""Gamma-sensitive offline selectors for VSM J,D schedules.

This module ranks already-computed closed-loop J,D sweep candidates. It does
not call MATLAB/Simulink and does not modify existing controller behavior.
"""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import pandas as pd

from .safety import (
    LOWER_BOUND,
    UPPER_BOUND,
    SafetyConstraint,
    evaluate_safety,
    example_proxy_safety_constraints,
    validate_safety_factor,
)


PHASE2_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PHASE2_DIR.parent
SUMMARY_DIR = PHASE2_DIR / "results" / "summary"

DEFAULT_SOURCE_CSV = SUMMARY_DIR / "closed_loop_jd_sweep_summary.csv"
DEFAULT_SOURCE_MANIFEST_CSV = (
    SUMMARY_DIR / "gamma_sensitive_schedule_source_manifest.csv"
)
DEFAULT_CANDIDATES_CSV = SUMMARY_DIR / "gamma_sensitive_schedule_candidates.csv"
DEFAULT_SCHEDULES_CSV = SUMMARY_DIR / "gamma_sensitive_schedules.csv"
DEFAULT_CONSTRAINT_DETAILS_CSV = (
    SUMMARY_DIR / "gamma_sensitive_schedule_constraint_details.csv"
)
DEFAULT_SUMMARY_BY_GAMMA_CSV = (
    SUMMARY_DIR / "gamma_sensitive_schedule_summary_by_gamma.csv"
)
DEFAULT_SUMMARY_BY_SCR_GAMMA_CSV = (
    SUMMARY_DIR / "gamma_sensitive_schedule_summary_by_scr_gamma.csv"
)
DEFAULT_SUMMARY_BY_DISTURBANCE_GAMMA_CSV = (
    SUMMARY_DIR / "gamma_sensitive_schedule_summary_by_disturbance_gamma.csv"
)
DEFAULT_ACTION_SENSITIVITY_CSV = (
    SUMMARY_DIR / "gamma_sensitive_action_sensitivity_summary.csv"
)
DEFAULT_KEY_FINDINGS_MD = SUMMARY_DIR / "gamma_sensitive_schedule_key_findings.md"

DEFAULT_GAMMAS: tuple[float, ...] = (1.0, 1.1, 1.25, 1.5, 2.0)

GAMMA_RISK_EFFORT_LINEAR = "gamma_risk_effort_linear"
GAMMA_EFFORT_BUDGET = "gamma_effort_budget"
GAMMA_PARETO_PREFERENCE = "gamma_pareto_preference"
DEFAULT_SELECTOR_TYPES: tuple[str, ...] = (
    GAMMA_RISK_EFFORT_LINEAR,
    GAMMA_EFFORT_BUDGET,
    GAMMA_PARETO_PREFERENCE,
)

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

NOMINAL_J = 0.10
NOMINAL_D = 2.0
FLOAT_TOL = 1.0e-12


@dataclass(frozen=True)
class GammaSensitiveSourceValidation:
    """Validation result for the case-level sweep source."""

    path: Path
    row_count: int
    columns: tuple[str, ...]
    score_column: str
    missing_required_columns: tuple[str, ...]
    compatible: bool
    reason: str


@dataclass(frozen=True)
class GammaSensitiveSelectionResult:
    """One selector result for one SCR/disturbance/gamma candidate group."""

    selector_type: str
    gamma: float
    selected_candidate: dict[str, Any]
    ranked_candidates: tuple[dict[str, Any], ...]
    constraint_details: tuple[dict[str, Any], ...]
    safe_candidate_count: int
    total_candidate_count: int
    fallback_used: bool
    fallback_reason: str

    @property
    def selected_candidate_id(self) -> Any:
        return self.selected_candidate.get("candidate_id", "")

    @property
    def selected_J(self) -> Any:
        return self.selected_candidate.get("J", "")

    @property
    def selected_D(self) -> Any:
        return self.selected_candidate.get("D", "")


@dataclass(frozen=True)
class GammaSensitiveGenerationConfig:
    """Input/output paths for Step 5C schedule generation."""

    source_csv: Path | str = DEFAULT_SOURCE_CSV
    gammas: tuple[float, ...] = DEFAULT_GAMMAS
    selector_types: tuple[str, ...] = DEFAULT_SELECTOR_TYPES
    source_manifest_csv: Path | str = DEFAULT_SOURCE_MANIFEST_CSV
    candidates_csv: Path | str = DEFAULT_CANDIDATES_CSV
    schedules_csv: Path | str = DEFAULT_SCHEDULES_CSV
    constraint_details_csv: Path | str = DEFAULT_CONSTRAINT_DETAILS_CSV
    summary_by_gamma_csv: Path | str = DEFAULT_SUMMARY_BY_GAMMA_CSV
    summary_by_scr_gamma_csv: Path | str = DEFAULT_SUMMARY_BY_SCR_GAMMA_CSV
    summary_by_disturbance_gamma_csv: Path | str = (
        DEFAULT_SUMMARY_BY_DISTURBANCE_GAMMA_CSV
    )
    action_sensitivity_csv: Path | str = DEFAULT_ACTION_SENSITIVITY_CSV
    key_findings_md: Path | str = DEFAULT_KEY_FINDINGS_MD
    allow_overwrite_result_files: bool = False


@dataclass(frozen=True)
class GammaSensitiveGenerationResult:
    """In-memory Step 5C outputs."""

    validation: GammaSensitiveSourceValidation
    manifest_rows: list[dict[str, Any]]
    schedule_rows: list[dict[str, Any]]
    candidate_rows: list[dict[str, Any]]
    constraint_detail_rows: list[dict[str, Any]]
    summary_by_gamma_rows: list[dict[str, Any]]
    summary_by_scr_gamma_rows: list[dict[str, Any]]
    summary_by_disturbance_gamma_rows: list[dict[str, Any]]
    action_sensitivity_rows: list[dict[str, Any]]
    key_findings_markdown: str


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
    "normalized_performance_score",
    "normalized_safety_risk",
    "normalized_control_effort",
    "selection_score",
    "safe_candidate_count",
    "total_candidate_count",
    "fallback_used",
    "fallback_reason",
    "gamma_changed_action_vs_gamma_1",
    "lambda_safety",
    "lambda_effort",
    "effort_budget_fallback_used",
    "J_effort_upper",
    "D_effort_upper",
    "effort_limit_violation",
    "pareto_front_size",
    "selected_is_pareto",
    "selected_pareto_rank",
    "performance_weight",
    "safety_weight",
    "effort_weight",
)

CANDIDATE_COLUMNS: tuple[str, ...] = (
    "source_file",
    "SCR",
    "disturbance_mag",
    "gamma",
    "selector_type",
    "J",
    "D",
    "candidate_id",
    "source_row_id",
    "performance_score",
    "normalized_performance_score",
    "overall_safe",
    "violation_count",
    "total_violation_severity",
    "worst_violation_name",
    "worst_violation_severity",
    "normalized_safety_risk",
    "normalized_control_effort",
    "selection_score",
    "rank",
    "selected_candidate",
    "rejection_reason",
    "fallback_reason",
    "lambda_safety",
    "lambda_effort",
    "effort_admissible",
    "effort_budget_fallback_used",
    "J_effort_upper",
    "D_effort_upper",
    "effort_limit_violation",
    "normalized_effort_limit_violation",
    "pareto_front_size",
    "is_pareto",
    "pareto_rank",
    "weighted_pareto_score",
    "performance_weight",
    "safety_weight",
    "effort_weight",
)

CONSTRAINT_DETAIL_COLUMNS: tuple[str, ...] = (
    "source_file",
    "SCR",
    "disturbance_mag",
    "gamma",
    "selector_type",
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

SUMMARY_COLUMNS: tuple[str, ...] = (
    "gamma",
    "selector_type",
    "row_count",
    "mean_selected_performance_score",
    "safe_selection_ratio",
    "mean_selected_total_violation_severity",
    "mean_selected_J",
    "mean_selected_D",
    "mean_normalized_control_effort",
    "action_change_rate_vs_gamma_1",
    "fallback_rate",
    "most_common_worst_violation",
)

SUMMARY_BY_SCR_GAMMA_COLUMNS: tuple[str, ...] = (
    "SCR",
    *SUMMARY_COLUMNS,
)

SUMMARY_BY_DISTURBANCE_GAMMA_COLUMNS: tuple[str, ...] = (
    "disturbance_mag",
    *SUMMARY_COLUMNS,
)

ACTION_SENSITIVITY_COLUMNS: tuple[str, ...] = (
    "selector_type",
    "SCR",
    "disturbance_mag",
    "gamma_value_count",
    "unique_selected_action_count",
    "gamma_changed_action",
    "unique_simulation_id_count",
    "dynamic_performance_can_differ_across_gamma",
    "notes",
)


def validate_gamma_sensitive_source(path: Path | str) -> GammaSensitiveSourceValidation:
    """Validate the primary source CSV for Step 5C generation."""

    csv_path = Path(path)
    try:
        df = pd.read_csv(csv_path)
        columns = tuple(str(column) for column in df.columns)
        read_error = ""
    except (FileNotFoundError, ValueError, OSError) as exc:
        df = pd.DataFrame()
        columns = ()
        read_error = str(exc)

    score_column = next(
        (column for column in PERFORMANCE_SCORE_COLUMNS if column in columns),
        "",
    )
    missing = [column for column in REQUIRED_SOURCE_COLUMNS if column not in columns]
    if not score_column:
        missing.append("score|performance_score|objective_score")

    compatible = not read_error and not missing and len(df) > 0
    if read_error:
        reason = read_error
    elif len(df) == 0:
        reason = "CSV has no data rows"
    elif missing:
        reason = "missing required columns: " + ", ".join(missing)
    else:
        reason = "compatible"

    return GammaSensitiveSourceValidation(
        path=csv_path,
        row_count=len(df),
        columns=columns,
        score_column=score_column,
        missing_required_columns=tuple(missing),
        compatible=compatible,
        reason=reason,
    )


def load_gamma_sensitive_source(
    path: Path | str,
) -> tuple[pd.DataFrame, GammaSensitiveSourceValidation]:
    """Read and normalize the validated Step 5C source table."""

    validation = validate_gamma_sensitive_source(path)
    if not validation.compatible:
        raise ValueError(
            "Gamma-sensitive schedule source is not suitable: "
            f"{validation.reason}"
        )

    df = pd.read_csv(validation.path).copy(deep=True)
    df["source_file"] = validation.path.name
    df["source_path"] = _display_path(validation.path)
    df["source_row_id"] = range(len(df))
    df["performance_score"] = _numeric_series(
        df[validation.score_column],
        validation.score_column,
    )
    if "candidate_id" not in df.columns:
        df["candidate_id"] = ""
    if "case_id" in df.columns:
        df["candidate_id"] = [
            value if not _blank(value) else fallback
            for value, fallback in zip(df["case_id"], df["candidate_id"])
        ]
    df["candidate_id"] = [
        value if not _blank(value) else f"source_row_{index}"
        for index, value in enumerate(df["candidate_id"])
    ]

    for column in REQUIRED_SOURCE_COLUMNS:
        df[column] = _numeric_series(df[column], column)

    return df, validation


def select_gamma_sensitive_candidate(
    candidates: pd.DataFrame | Sequence[Mapping[str, Any]],
    *,
    gamma: Any = 1.0,
    selector_type: str = GAMMA_RISK_EFFORT_LINEAR,
) -> GammaSensitiveSelectionResult:
    """Select one candidate using a gamma-sensitive ranking variant."""

    selector = normalize_selector_type(selector_type)
    gamma_value = validate_safety_factor(gamma)
    df, details = _base_candidate_diagnostics(candidates, gamma=gamma_value)

    if selector == GAMMA_RISK_EFFORT_LINEAR:
        ranked = _rank_linear(df, gamma_value)
        fallback_used = False
        fallback_reason = ""
    elif selector == GAMMA_EFFORT_BUDGET:
        ranked, fallback_used, fallback_reason = _rank_effort_budget(df, gamma_value)
    elif selector == GAMMA_PARETO_PREFERENCE:
        ranked = _rank_pareto_preference(df, gamma_value)
        fallback_used = False
        fallback_reason = ""
    else:
        raise ValueError(f"Unsupported selector_type: {selector_type!r}.")

    selected = ranked.iloc[0].to_dict()
    selected_id = selected.get("candidate_id", "")
    candidate_rows: list[dict[str, Any]] = []
    for _, row in ranked.iterrows():
        item = row.to_dict()
        item["selector_type"] = selector
        item["gamma"] = gamma_value
        item["selected_candidate"] = _same_text(item.get("candidate_id"), selected_id)
        item["fallback_reason"] = fallback_reason
        candidate_rows.append(_ordered(item, CANDIDATE_COLUMNS))

    selected_detail_rows: list[dict[str, Any]] = []
    for detail in details:
        row = dict(detail)
        row["selector_type"] = selector
        row["selected_candidate"] = _same_text(row.get("candidate_id"), selected_id)
        selected_detail_rows.append(_ordered(row, CONSTRAINT_DETAIL_COLUMNS))

    return GammaSensitiveSelectionResult(
        selector_type=selector,
        gamma=gamma_value,
        selected_candidate=dict(selected),
        ranked_candidates=tuple(candidate_rows),
        constraint_details=tuple(selected_detail_rows),
        safe_candidate_count=int(df["overall_safe"].sum()),
        total_candidate_count=len(df),
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
    )


def generate_gamma_sensitive_schedule_tables(
    rows: pd.DataFrame | Sequence[Mapping[str, Any]],
    *,
    gammas: Sequence[float] = DEFAULT_GAMMAS,
    selector_types: Sequence[str] = DEFAULT_SELECTOR_TYPES,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate selected schedules, candidate diagnostics, and constraints."""

    df = _candidate_frame(rows)
    if df.empty:
        raise ValueError("At least one candidate row is required.")
    groups = _grouped_candidate_frames(df)

    schedule_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    constraint_detail_rows: list[dict[str, Any]] = []

    for (scr, disturbance), group in groups:
        for gamma in gammas:
            for selector in selector_types:
                result = select_gamma_sensitive_candidate(
                    group,
                    gamma=gamma,
                    selector_type=selector,
                )
                selected = result.selected_candidate
                schedule_rows.append(
                    _ordered(
                        {
                            "source_file": selected.get("source_file", ""),
                            "SCR": scr,
                            "disturbance_mag": disturbance,
                            "gamma": result.gamma,
                            "selector_type": result.selector_type,
                            "selected_J": selected.get("J", ""),
                            "selected_D": selected.get("D", ""),
                            "selected_candidate_id": (
                                selected.get("candidate_id", "")
                            ),
                            "selected_source_row_id": (
                                selected.get("source_row_id", "")
                            ),
                            "selected_performance_score": (
                                selected.get("performance_score", "")
                            ),
                            "selected_overall_safe": (
                                selected.get("overall_safe", "")
                            ),
                            "selected_violation_count": (
                                selected.get("violation_count", "")
                            ),
                            "selected_total_violation_severity": (
                                selected.get("total_violation_severity", "")
                            ),
                            "selected_worst_violation_name": (
                                selected.get("worst_violation_name", "")
                            ),
                            "selected_worst_violation_severity": (
                                selected.get("worst_violation_severity", "")
                            ),
                            "normalized_performance_score": (
                                selected.get("normalized_performance_score", "")
                            ),
                            "normalized_safety_risk": (
                                selected.get("normalized_safety_risk", "")
                            ),
                            "normalized_control_effort": (
                                selected.get("normalized_control_effort", "")
                            ),
                            "selection_score": selected.get("selection_score", ""),
                            "safe_candidate_count": result.safe_candidate_count,
                            "total_candidate_count": result.total_candidate_count,
                            "fallback_used": result.fallback_used,
                            "fallback_reason": result.fallback_reason,
                            "lambda_safety": selected.get("lambda_safety", ""),
                            "lambda_effort": selected.get("lambda_effort", ""),
                            "effort_budget_fallback_used": selected.get(
                                "effort_budget_fallback_used",
                                "",
                            ),
                            "J_effort_upper": selected.get("J_effort_upper", ""),
                            "D_effort_upper": selected.get("D_effort_upper", ""),
                            "effort_limit_violation": selected.get(
                                "effort_limit_violation",
                                "",
                            ),
                            "pareto_front_size": selected.get(
                                "pareto_front_size",
                                "",
                            ),
                            "selected_is_pareto": selected.get("is_pareto", ""),
                            "selected_pareto_rank": selected.get(
                                "pareto_rank",
                                "",
                            ),
                            "performance_weight": selected.get(
                                "performance_weight",
                                "",
                            ),
                            "safety_weight": selected.get("safety_weight", ""),
                            "effort_weight": selected.get("effort_weight", ""),
                        },
                        SCHEDULE_COLUMNS,
                    )
                )
                candidate_rows.extend(result.ranked_candidates)
                constraint_detail_rows.extend(result.constraint_details)

    _attach_gamma_change_flag(schedule_rows)
    return schedule_rows, candidate_rows, constraint_detail_rows


def build_action_sensitivity_summary(
    schedule_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize whether selected J,D actions change across gamma."""

    grouped: dict[tuple[Any, Any, Any], list[Mapping[str, Any]]] = defaultdict(list)
    for row in schedule_rows:
        grouped[
            (row.get("selector_type"), row.get("SCR"), row.get("disturbance_mag"))
        ].append(row)

    output = []
    for key in sorted(grouped, key=_sort_tuple):
        selector_type, scr, disturbance = key
        rows = grouped[key]
        actions = {
            (_required_float(row.get("selected_J"), "selected_J"), _required_float(row.get("selected_D"), "selected_D"))
            for row in rows
        }
        simulation_ids = {
            str(row.get("selected_candidate_id") or action)
            for row, action in zip(
                rows,
                [
                    (
                        _required_float(item.get("selected_J"), "selected_J"),
                        _required_float(item.get("selected_D"), "selected_D"),
                    )
                    for item in rows
                ],
            )
        }
        gamma_count = len({_required_float(row.get("gamma"), "gamma") for row in rows})
        gamma_changed = len(actions) > 1
        dynamic_can_differ = gamma_changed and len(simulation_ids) > 1
        if dynamic_can_differ:
            notes = (
                "Dynamic performance can differ after mapping to existing sweep "
                "rows because gamma changes selected J,D."
            )
        else:
            notes = (
                "Dynamic performance is duplicated across gamma because selected "
                "J,D stays identical."
            )
        output.append(
            _ordered(
                {
                    "selector_type": selector_type,
                    "SCR": scr,
                    "disturbance_mag": disturbance,
                    "gamma_value_count": gamma_count,
                    "unique_selected_action_count": len(actions),
                    "gamma_changed_action": gamma_changed,
                    "unique_simulation_id_count": len(simulation_ids),
                    "dynamic_performance_can_differ_across_gamma": dynamic_can_differ,
                    "notes": notes,
                },
                ACTION_SENSITIVITY_COLUMNS,
            )
        )
    return output


def summarize_gamma_sensitive_schedules(
    schedule_rows: Sequence[Mapping[str, Any]],
    group_columns: Sequence[str],
) -> list[dict[str, Any]]:
    """Summarize generated selected schedule rows."""

    grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in schedule_rows:
        grouped[tuple(row.get(column, "") for column in group_columns)].append(row)

    output: list[dict[str, Any]] = []
    columns = tuple(group_columns) + tuple(
        column for column in SUMMARY_COLUMNS if column not in group_columns
    )
    for group_key in sorted(grouped, key=_sort_tuple):
        rows = grouped[group_key]
        values = dict(zip(group_columns, group_key))
        summary = {
            **values,
            "row_count": len(rows),
            "mean_selected_performance_score": _mean(
                _numeric_values(rows, "selected_performance_score")
            ),
            "safe_selection_ratio": _ratio(
                _as_bool(row.get("selected_overall_safe")) for row in rows
            ),
            "mean_selected_total_violation_severity": _mean(
                _numeric_values(rows, "selected_total_violation_severity")
            ),
            "mean_selected_J": _mean(_numeric_values(rows, "selected_J")),
            "mean_selected_D": _mean(_numeric_values(rows, "selected_D")),
            "mean_normalized_control_effort": _mean(
                _numeric_values(rows, "normalized_control_effort")
            ),
            "action_change_rate_vs_gamma_1": _ratio(
                _as_bool(row.get("gamma_changed_action_vs_gamma_1")) for row in rows
            ),
            "fallback_rate": _ratio(
                _as_bool(row.get("fallback_used")) for row in rows
            ),
            "most_common_worst_violation": _most_common(
                Counter(
                    str(row.get("selected_worst_violation_name") or "").strip()
                    for row in rows
                    if str(row.get("selected_worst_violation_name") or "").strip()
                )
            ),
        }
        output.append(_ordered(summary, columns))
    return output


def run_gamma_sensitive_schedule_generation(
    config: GammaSensitiveGenerationConfig | None = None,
) -> GammaSensitiveGenerationResult:
    """Run Step 5C generation and write configured output files."""

    cfg = config or GammaSensitiveGenerationConfig()
    rows, validation = load_gamma_sensitive_source(cfg.source_csv)

    result_paths = (
        cfg.source_manifest_csv,
        cfg.candidates_csv,
        cfg.schedules_csv,
        cfg.constraint_details_csv,
        cfg.summary_by_gamma_csv,
        cfg.summary_by_scr_gamma_csv,
        cfg.summary_by_disturbance_gamma_csv,
        cfg.action_sensitivity_csv,
        cfg.key_findings_md,
    )
    if not cfg.allow_overwrite_result_files:
        existing = [Path(path) for path in result_paths if Path(path).exists()]
        if existing:
            names = ", ".join(_display_path(path) for path in existing)
            raise FileExistsError(
                "Refusing to overwrite existing Step 5C result files: " + names
            )

    schedule_rows, candidate_rows, detail_rows = (
        generate_gamma_sensitive_schedule_tables(
            rows,
            gammas=cfg.gammas,
            selector_types=cfg.selector_types,
        )
    )
    action_sensitivity_rows = build_action_sensitivity_summary(schedule_rows)
    summary_by_gamma = summarize_gamma_sensitive_schedules(
        schedule_rows,
        ("gamma", "selector_type"),
    )
    summary_by_scr_gamma = summarize_gamma_sensitive_schedules(
        schedule_rows,
        ("SCR", "gamma", "selector_type"),
    )
    summary_by_disturbance_gamma = summarize_gamma_sensitive_schedules(
        schedule_rows,
        ("disturbance_mag", "gamma", "selector_type"),
    )
    manifest_rows = [
        manifest_row(
            validation=validation,
            rows=rows,
            gammas=cfg.gammas,
            selector_types=cfg.selector_types,
        )
    ]
    key_findings = render_key_findings_markdown(
        schedule_rows=schedule_rows,
        action_sensitivity_rows=action_sensitivity_rows,
        summary_by_gamma_rows=summary_by_gamma,
        gammas=cfg.gammas,
    )

    write_csv(cfg.source_manifest_csv, SOURCE_MANIFEST_COLUMNS, manifest_rows)
    write_csv(cfg.candidates_csv, CANDIDATE_COLUMNS, candidate_rows)
    write_csv(cfg.schedules_csv, SCHEDULE_COLUMNS, schedule_rows)
    write_csv(cfg.constraint_details_csv, CONSTRAINT_DETAIL_COLUMNS, detail_rows)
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
    write_csv(
        cfg.action_sensitivity_csv,
        ACTION_SENSITIVITY_COLUMNS,
        action_sensitivity_rows,
    )
    write_text(cfg.key_findings_md, key_findings)

    return GammaSensitiveGenerationResult(
        validation=validation,
        manifest_rows=manifest_rows,
        schedule_rows=schedule_rows,
        candidate_rows=candidate_rows,
        constraint_detail_rows=detail_rows,
        summary_by_gamma_rows=summary_by_gamma,
        summary_by_scr_gamma_rows=summary_by_scr_gamma,
        summary_by_disturbance_gamma_rows=summary_by_disturbance_gamma,
        action_sensitivity_rows=action_sensitivity_rows,
        key_findings_markdown=key_findings,
    )


def manifest_row(
    *,
    validation: GammaSensitiveSourceValidation,
    rows: pd.DataFrame,
    gammas: Sequence[float],
    selector_types: Sequence[str],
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
            "selector_types": "|".join(selector_types),
            "scenario_group_count": len(_grouped_candidate_frames(rows)),
            "candidate_count": len(rows),
        },
        SOURCE_MANIFEST_COLUMNS,
    )


def render_key_findings_markdown(
    *,
    schedule_rows: Sequence[Mapping[str, Any]],
    action_sensitivity_rows: Sequence[Mapping[str, Any]],
    summary_by_gamma_rows: Sequence[Mapping[str, Any]],
    gammas: Sequence[float],
) -> str:
    """Render the Step 5C key findings markdown."""

    selector_stats = []
    for selector in DEFAULT_SELECTOR_TYPES:
        rows = [
            row for row in action_sensitivity_rows if row.get("selector_type") == selector
        ]
        changed = sum(1 for row in rows if _as_bool(row.get("gamma_changed_action")))
        selector_stats.append((selector, changed, len(rows)))

    any_changed = any(changed > 0 for _, changed, _ in selector_stats)
    max_changed = max(changed for _, changed, _ in selector_stats)
    most_changed_selectors = [
        selector for selector, changed, _ in selector_stats if changed == max_changed
    ]
    most_changed_total = next(
        total for _, changed, total in selector_stats if changed == max_changed
    )
    if len(most_changed_selectors) == 1:
        most_changed_sentence = (
            f"`{most_changed_selectors[0]}` with "
            f"{max_changed}/{most_changed_total} changed groups."
        )
    else:
        most_changed_sentence = (
            f"{', '.join(f'`{selector}`' for selector in most_changed_selectors)} "
            f"tied with {max_changed}/{most_changed_total} changed groups."
        )
    changed_lines = [
        (
            f"- `{selector}`: {changed}/{total} SCR/disturbance groups changed "
            "selected J,D across gamma."
        )
        for selector, changed, total in selector_stats
    ]

    overall_by_gamma = _aggregate_rows_by_gamma(schedule_rows, gammas)
    safe_lines = [
        (
            f"- gamma={_format_number(gamma)}: safe_selection_ratio="
            f"{_format_number(values['safe_ratio'])}."
        )
        for gamma, values in overall_by_gamma
    ]
    performance_lines = [
        (
            f"- gamma={_format_number(gamma)}: mean_performance_score="
            f"{_format_number(values['mean_score'])}."
        )
        for gamma, values in overall_by_gamma
    ]
    effort_lines = [
        (
            f"- gamma={_format_number(gamma)}: mean_normalized_control_effort="
            f"{_format_number(values['mean_effort'])}."
        )
        for gamma, values in overall_by_gamma
    ]
    severity_lines = [
        (
            f"- gamma={_format_number(gamma)}: mean_violation_severity="
            f"{_format_number(values['mean_severity'])}."
        )
        for gamma, values in overall_by_gamma
    ]

    meaningful_groups = [
        (
            row.get("selector_type"),
            row.get("SCR"),
            row.get("disturbance_mag"),
        )
        for row in action_sensitivity_rows
        if _as_bool(row.get("gamma_changed_action"))
    ]
    unchanged_groups = [
        (
            row.get("selector_type"),
            row.get("SCR"),
            row.get("disturbance_mag"),
        )
        for row in action_sensitivity_rows
        if not _as_bool(row.get("gamma_changed_action"))
    ]

    safe_trend = _first_last_trend(overall_by_gamma, "safe_ratio", higher_is_worse=False)
    performance_trend = _first_last_trend(
        overall_by_gamma,
        "mean_score",
        higher_is_worse=True,
    )
    effort_trend = _decrease_trend(overall_by_gamma, "mean_effort")

    lines = [
        "# Gamma-Sensitive Schedule Key Findings",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "This Step 5C output is offline schedule selection from the existing closed-loop J/D sweep. No MATLAB/Simulink simulations were run, no Simulink model was modified, and no existing Step 4/5A/5B result file was overwritten.",
        "",
        "## Answers",
        "",
        f"1. Did the new selectors cause gamma to change selected J,D? {'Yes' if any_changed else 'No'}.",
        *changed_lines,
        "2. Which selector variants changed action most often? "
        + most_changed_sentence,
        "3. Did action changes lead to the expected offline trade-off? This can only be judged at the schedule level here. The relevant offline indicators are selected score, proxy safety classification/severity, and normalized J/D effort; dynamic response still requires mapping selected actions to existing sweep metrics.",
        "4. Did safe selection ratio improve or worsen with gamma? "
        + safe_trend,
        *safe_lines,
        "5. Did mean performance score worsen with gamma? "
        + performance_trend,
        *performance_lines,
        "6. Did mean control effort decrease with gamma? "
        + effort_trend,
        *effort_lines,
        "Selected violation severity by gamma:",
        *severity_lines,
        "7. SCR/disturbance groups with action-level sensitivity:",
        *_format_group_lines(meaningful_groups),
        "8. SCR/disturbance groups that still selected identical actions across gamma:",
        *_format_group_lines(unchanged_groups),
        "9. Should these schedules be materialized using existing closed-loop sweep results in the next step? Yes, if the goal is to evaluate dynamic metrics without new simulations. Every selected action is drawn from the existing candidate grid, so materialization should be an exact join to existing sweep rows rather than a MATLAB rerun.",
        "10. What cannot be claimed yet? These tables do not prove hardware/grid-code safety, formal safety guarantees, online safety-aware control, or new dynamic performance. They also do not prove a performance-safety trade-off in time-domain response until selected actions are mapped to dynamic metrics.",
        "",
        "Proxy safety limits and normalized risk are study diagnostics only. No weights were tuned here to force action changes.",
    ]
    return "\n".join(lines) + "\n"


def normalize_selector_type(selector_type: str) -> str:
    """Validate and normalize a selector type string."""

    key = str(selector_type).strip().lower()
    if key not in DEFAULT_SELECTOR_TYPES:
        raise ValueError(
            "selector_type must be one of "
            f"{', '.join(DEFAULT_SELECTOR_TYPES)}; got {selector_type!r}."
        )
    return key


def write_csv(
    path: Path | str,
    columns: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    """Write rows to CSV using stable columns and UTF-8 encoding."""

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


def _base_candidate_diagnostics(
    candidates: pd.DataFrame | Sequence[Mapping[str, Any]],
    *,
    gamma: float,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    df = _candidate_frame(candidates)
    if df.empty:
        raise ValueError("At least one candidate row is required.")

    constraints = _constraints_for_frame(df)
    constraints_by_name = {constraint.name: constraint for constraint in constraints}
    details: list[dict[str, Any]] = []
    safety_rows: list[dict[str, Any]] = []

    for candidate_index, row in df.iterrows():
        candidate = row.to_dict()
        safety = evaluate_safety(candidate, constraints=constraints, gamma=gamma)
        safety_rows.append(
            {
                "overall_safe": safety.overall_safe,
                "violation_count": safety.violation_count,
                "total_violation_severity": safety.total_violation_severity,
                "worst_violation_name": safety.worst_violation_name or "",
                "worst_violation_severity": safety.worst_violation_severity,
                "raw_safety_risk": _raw_safety_risk(safety, constraints_by_name),
            }
        )
        for detail in safety.details:
            detail_row = {
                **_candidate_identity_fields(candidate, gamma=gamma),
                **{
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
            }
            detail_row["candidate_index"] = candidate_index
            details.append(detail_row)

    safety_df = pd.DataFrame(safety_rows)
    df = pd.concat([df.reset_index(drop=True), safety_df.reset_index(drop=True)], axis=1)
    df["normalized_performance_score"] = _normalize_values(df["performance_score"])
    df["normalized_safety_risk"] = _normalize_values(df["raw_safety_risk"])
    df["normalized_control_effort"] = _control_effort(df)
    df["rank"] = 0
    df["selection_score"] = 0.0
    df["rejection_reason"] = ""
    df["fallback_reason"] = ""
    df["lambda_safety"] = ""
    df["lambda_effort"] = ""
    df["effort_admissible"] = ""
    df["effort_budget_fallback_used"] = ""
    df["J_effort_upper"] = ""
    df["D_effort_upper"] = ""
    df["effort_limit_violation"] = ""
    df["normalized_effort_limit_violation"] = ""
    df["pareto_front_size"] = ""
    df["is_pareto"] = ""
    df["pareto_rank"] = ""
    df["weighted_pareto_score"] = ""
    df["performance_weight"] = ""
    df["safety_weight"] = ""
    df["effort_weight"] = ""
    return df, details


def _rank_linear(df: pd.DataFrame, gamma: float) -> pd.DataFrame:
    ranked = df.copy(deep=True)
    lambda_value = gamma - 1.0
    ranked["lambda_safety"] = lambda_value
    ranked["lambda_effort"] = lambda_value
    ranked["selection_score"] = (
        ranked["normalized_performance_score"]
        + lambda_value * ranked["normalized_safety_risk"]
        + lambda_value * ranked["normalized_control_effort"]
    )
    ranked["rejection_reason"] = [
        "" if _as_bool(safe) else "unsafe under enabled safety constraints"
        for safe in ranked["overall_safe"]
    ]
    return _finalize_ranks(
        ranked,
        [
            "selection_score",
            "normalized_performance_score",
            "normalized_safety_risk",
            "normalized_control_effort",
            "candidate_index",
        ],
    )


def _rank_effort_budget(
    df: pd.DataFrame,
    gamma: float,
) -> tuple[pd.DataFrame, bool, str]:
    ranked = df.copy(deep=True)
    j_max = float(ranked["J"].max())
    d_max = float(ranked["D"].max())
    j_upper = NOMINAL_J + (j_max - NOMINAL_J) / gamma
    d_upper = NOMINAL_D + (d_max - NOMINAL_D) / gamma

    j_scale = max(abs(j_max - NOMINAL_J), FLOAT_TOL)
    d_scale = max(abs(d_max - NOMINAL_D), FLOAT_TOL)
    ranked["J_effort_upper"] = j_upper
    ranked["D_effort_upper"] = d_upper
    ranked["effort_limit_violation"] = [
        max(0.0, (float(j) - j_upper) / j_scale)
        + max(0.0, (float(d) - d_upper) / d_scale)
        for j, d in zip(ranked["J"], ranked["D"])
    ]
    ranked["normalized_effort_limit_violation"] = _normalize_values(
        ranked["effort_limit_violation"]
    )
    ranked["effort_admissible"] = [
        violation <= FLOAT_TOL for violation in ranked["effort_limit_violation"]
    ]

    effort_admissible = ranked[ranked["effort_admissible"] == True]  # noqa: E712
    safe_admissible = effort_admissible[
        effort_admissible["overall_safe"] == True  # noqa: E712
    ]

    fallback_used = False
    fallback_reason = ""
    if not effort_admissible.empty and not safe_admissible.empty:
        ranked["budget_gate"] = [
            0 if effort_ok and safe else 2 if effort_ok else 3
            for effort_ok, safe in zip(
                ranked["effort_admissible"],
                ranked["overall_safe"],
            )
        ]
        sort_columns = [
            "budget_gate",
            "normalized_performance_score",
            "normalized_safety_risk",
            "normalized_control_effort",
            "candidate_index",
        ]
    elif not effort_admissible.empty:
        fallback_used = True
        fallback_reason = (
            "No effort-admissible candidate was safe; selected minimum "
            "normalized safety risk, then lower performance score."
        )
        ranked["budget_gate"] = [
            0 if effort_ok else 2 for effort_ok in ranked["effort_admissible"]
        ]
        sort_columns = [
            "budget_gate",
            "normalized_safety_risk",
            "normalized_performance_score",
            "normalized_control_effort",
            "candidate_index",
        ]
    else:
        fallback_used = True
        fallback_reason = (
            "No candidate satisfied the gamma-tightened effort budget; selected "
            "minimum effort-limit violation, then lower performance score."
        )
        ranked["budget_gate"] = 0
        sort_columns = [
            "effort_limit_violation",
            "normalized_performance_score",
            "normalized_safety_risk",
            "candidate_index",
        ]

    ranked["effort_budget_fallback_used"] = fallback_used
    ranked["selection_score"] = (
        ranked["normalized_performance_score"]
        + ranked["normalized_safety_risk"]
        + ranked["normalized_effort_limit_violation"]
    )
    ranked["rejection_reason"] = [
        _effort_budget_rejection_reason(effort_ok, safe)
        for effort_ok, safe in zip(ranked["effort_admissible"], ranked["overall_safe"])
    ]
    return _finalize_ranks(ranked, sort_columns), fallback_used, fallback_reason


def _rank_pareto_preference(df: pd.DataFrame, gamma: float) -> pd.DataFrame:
    ranked = df.copy(deep=True)
    objectives = ranked[
        [
            "normalized_performance_score",
            "normalized_safety_risk",
            "normalized_control_effort",
        ]
    ].to_numpy(dtype=float)
    pareto_ranks = _pareto_ranks(objectives)
    front_size = sum(1 for value in pareto_ranks if value == 1)
    performance_weight = 1.0 / gamma
    safety_weight = 1.0 - 1.0 / gamma
    effort_weight = 1.0 - 1.0 / gamma
    ranked["pareto_rank"] = pareto_ranks
    ranked["is_pareto"] = [value == 1 for value in pareto_ranks]
    ranked["pareto_front_size"] = front_size
    ranked["performance_weight"] = performance_weight
    ranked["safety_weight"] = safety_weight
    ranked["effort_weight"] = effort_weight
    ranked["weighted_pareto_score"] = (
        performance_weight * ranked["normalized_performance_score"]
        + safety_weight * ranked["normalized_safety_risk"]
        + effort_weight * ranked["normalized_control_effort"]
    )
    ranked["selection_score"] = ranked["weighted_pareto_score"]
    ranked["rejection_reason"] = [
        "" if is_pareto else "dominated in performance-safety-effort space"
        for is_pareto in ranked["is_pareto"]
    ]
    return _finalize_ranks(
        ranked,
        [
            "pareto_rank",
            "weighted_pareto_score",
            "normalized_performance_score",
            "normalized_safety_risk",
            "normalized_control_effort",
            "candidate_index",
        ],
    )


def _candidate_frame(
    rows: pd.DataFrame | Sequence[Mapping[str, Any]],
) -> pd.DataFrame:
    if isinstance(rows, pd.DataFrame):
        df = rows.copy(deep=True)
    else:
        df = pd.DataFrame([dict(row) for row in rows]).copy(deep=True)

    if df.empty:
        return df

    score_column = next(
        (column for column in PERFORMANCE_SCORE_COLUMNS if column in df.columns),
        "",
    )
    if not score_column:
        raise ValueError(
            "Candidate rows require one score column: "
            + ", ".join(PERFORMANCE_SCORE_COLUMNS)
        )

    missing = [column for column in REQUIRED_SOURCE_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError("missing required columns: " + ", ".join(missing))

    if "source_file" not in df.columns:
        df["source_file"] = ""
    if "source_row_id" not in df.columns:
        df["source_row_id"] = range(len(df))
    if "candidate_id" not in df.columns:
        if "case_id" in df.columns:
            df["candidate_id"] = df["case_id"]
        else:
            df["candidate_id"] = [f"candidate_{index}" for index in range(len(df))]
    df["candidate_id"] = [
        value if not _blank(value) else f"candidate_{index}"
        for index, value in enumerate(df["candidate_id"])
    ]
    df["performance_score"] = _numeric_series(df[score_column], score_column)
    for column in REQUIRED_SOURCE_COLUMNS:
        df[column] = _numeric_series(df[column], column)
    df["candidate_index"] = range(len(df))
    return df.reset_index(drop=True)


def _grouped_candidate_frames(df: pd.DataFrame) -> list[tuple[tuple[float, float], pd.DataFrame]]:
    groups = []
    for key, group in df.groupby(list(GROUP_COLUMNS), sort=True):
        scr, disturbance = key
        groups.append(((float(scr), float(disturbance)), group.copy(deep=True)))
    return groups


def _constraints_for_frame(df: pd.DataFrame) -> tuple[SafetyConstraint, ...]:
    available_keys = {str(column) for column in df.columns}
    return tuple(
        replace(
            constraint,
            enabled=constraint.enabled and constraint.metric_key in available_keys,
        )
        for constraint in example_proxy_safety_constraints()
    )


def _raw_safety_risk(
    safety: Any,
    constraints_by_name: Mapping[str, SafetyConstraint],
) -> float:
    severity = safety.total_violation_severity
    if not math.isfinite(float(severity)):
        severity = 1.0e12
    penalties = [
        _boundary_proximity_penalty(detail, constraints_by_name.get(detail.name))
        for detail in safety.details
        if detail.enabled
    ]
    proximity = _mean(penalties) if penalties else 0.0
    return float(severity) + proximity


def _boundary_proximity_penalty(
    detail: Any,
    constraint: Optional[SafetyConstraint],
) -> float:
    if not detail.evaluable:
        return 1.0
    if not detail.safe:
        return 1.0
    if constraint is None:
        return max(0.0, 1.0 - max(0.0, float(detail.normalized_margin)))

    margin = max(0.0, float(detail.signed_margin))
    if constraint.direction == UPPER_BOUND:
        denominator = max(abs(float(detail.effective_limit)), FLOAT_TOL)
    elif constraint.direction == LOWER_BOUND and constraint.reference_value is not None:
        denominator = max(
            abs(float(constraint.reference_value) - float(detail.effective_limit)),
            FLOAT_TOL,
        )
    else:
        denominator = max(abs(float(detail.effective_limit)), FLOAT_TOL)
    margin_ratio = margin / denominator
    return max(0.0, 1.0 - min(1.0, margin_ratio))


def _control_effort(df: pd.DataFrame) -> list[float]:
    j_values = [float(value) for value in df["J"]]
    d_values = [float(value) for value in df["D"]]
    j_min, j_max = min(j_values), max(j_values)
    d_min, d_max = min(d_values), max(d_values)
    return [
        0.5 * (_position(j, j_min, j_max) + _position(d, d_min, d_max))
        for j, d in zip(j_values, d_values)
    ]


def _position(value: float, lower: float, upper: float) -> float:
    span = upper - lower
    if abs(span) <= FLOAT_TOL:
        return 0.0
    return (float(value) - lower) / span


def _normalize_values(values: Sequence[Any]) -> list[float]:
    parsed = [float(value) for value in values]
    finite = [value for value in parsed if math.isfinite(value)]
    if not finite:
        return [1.0 for _ in parsed]
    lower = min(finite)
    upper = max(finite)
    if upper - lower <= FLOAT_TOL:
        return [0.0 for _ in parsed]
    normalized = []
    for value in parsed:
        if math.isinf(value):
            normalized.append(1.0 if value > 0 else 0.0)
        else:
            normalized.append((value - lower) / (upper - lower))
    return normalized


def _finalize_ranks(df: pd.DataFrame, sort_columns: Sequence[str]) -> pd.DataFrame:
    ranked = df.sort_values(list(sort_columns), kind="mergesort").reset_index(drop=True)
    ranked["rank"] = range(1, len(ranked) + 1)
    return ranked


def _pareto_ranks(objectives: Any) -> list[int]:
    remaining = set(range(len(objectives)))
    ranks = [0 for _ in range(len(objectives))]
    rank = 1
    while remaining:
        front = {
            index
            for index in remaining
            if not any(
                _dominates(objectives[other], objectives[index])
                for other in remaining
                if other != index
            )
        }
        for index in front:
            ranks[index] = rank
        remaining -= front
        rank += 1
    return ranks


def _dominates(left: Any, right: Any) -> bool:
    return all(l <= r + FLOAT_TOL for l, r in zip(left, right)) and any(
        l < r - FLOAT_TOL for l, r in zip(left, right)
    )


def _effort_budget_rejection_reason(effort_ok: Any, safe: Any) -> str:
    if not _as_bool(effort_ok):
        return "exceeds gamma-tightened effort budget"
    if not _as_bool(safe):
        return "unsafe under enabled safety constraints"
    return ""


def _attach_gamma_change_flag(schedule_rows: list[dict[str, Any]]) -> None:
    baseline: dict[tuple[Any, Any, Any], tuple[float, float]] = {}
    for row in schedule_rows:
        if _same_float(row.get("gamma"), 1.0):
            baseline[
                (row.get("selector_type"), row.get("SCR"), row.get("disturbance_mag"))
            ] = (
                _required_float(row.get("selected_J"), "selected_J"),
                _required_float(row.get("selected_D"), "selected_D"),
            )
    for row in schedule_rows:
        key = (row.get("selector_type"), row.get("SCR"), row.get("disturbance_mag"))
        action = (
            _required_float(row.get("selected_J"), "selected_J"),
            _required_float(row.get("selected_D"), "selected_D"),
        )
        base_action = baseline.get(key)
        if base_action is None:
            row["gamma_changed_action_vs_gamma_1"] = ""
        else:
            row["gamma_changed_action_vs_gamma_1"] = action != base_action


def _candidate_identity_fields(candidate: Mapping[str, Any], *, gamma: float) -> dict[str, Any]:
    return {
        "source_file": candidate.get("source_file", ""),
        "SCR": candidate.get("SCR", ""),
        "disturbance_mag": candidate.get("disturbance_mag", ""),
        "gamma": gamma,
        "candidate_id": candidate.get("candidate_id", ""),
        "source_row_id": candidate.get("source_row_id", ""),
        "J": candidate.get("J", ""),
        "D": candidate.get("D", ""),
    }


def _aggregate_rows_by_gamma(
    schedule_rows: Sequence[Mapping[str, Any]],
    gammas: Sequence[float],
) -> list[tuple[float, dict[str, float]]]:
    output = []
    for gamma in gammas:
        rows = [
            row for row in schedule_rows if _same_float(row.get("gamma"), gamma)
        ]
        output.append(
            (
                float(gamma),
                {
                    "safe_ratio": _ratio(
                        _as_bool(row.get("selected_overall_safe")) for row in rows
                    ),
                    "mean_score": _mean(
                        _numeric_values(rows, "selected_performance_score")
                    ),
                    "mean_effort": _mean(
                        _numeric_values(rows, "normalized_control_effort")
                    ),
                    "mean_severity": _mean(
                        _numeric_values(rows, "selected_total_violation_severity")
                    ),
                },
            )
        )
    return output


def _first_last_trend(
    rows_by_gamma: Sequence[tuple[float, Mapping[str, float]]],
    key: str,
    *,
    higher_is_worse: bool,
) -> str:
    values = [float(values[key]) for _, values in rows_by_gamma if not math.isnan(float(values[key]))]
    if len(values) < 2:
        return "not assessable."
    first, last = values[0], values[-1]
    if abs(last - first) <= FLOAT_TOL:
        return "No material first-to-last change."
    if higher_is_worse:
        return "Yes, worsened first-to-last." if last > first else "No, improved first-to-last."
    return "Improved first-to-last." if last > first else "Worsened first-to-last."


def _decrease_trend(
    rows_by_gamma: Sequence[tuple[float, Mapping[str, float]]],
    key: str,
) -> str:
    values = [float(values[key]) for _, values in rows_by_gamma if not math.isnan(float(values[key]))]
    if len(values) < 2:
        return "not assessable."
    first, last = values[0], values[-1]
    if abs(last - first) <= FLOAT_TOL:
        return "No material first-to-last change."
    return "Yes, decreased first-to-last." if last < first else "No, increased first-to-last."


def _format_group_lines(groups: Sequence[tuple[Any, Any, Any]]) -> list[str]:
    if not groups:
        return ["- None."]
    return [
        (
            f"- selector={selector}, SCR={_format_number(scr)}, "
            f"disturbance_mag={_format_number(disturbance)}."
        )
        for selector, scr, disturbance in groups
    ]


def _numeric_series(values: Any, name: str) -> pd.Series:
    parsed = pd.to_numeric(values, errors="raise")
    if parsed.isna().any():
        raise ValueError(f"{name} contains NaN values.")
    return parsed.astype(float)


def _numeric_values(rows: Sequence[Mapping[str, Any]], column: str) -> list[float]:
    values = []
    for row in rows:
        value = row.get(column)
        if _blank(value):
            continue
        values.append(_required_float(value, column))
    return values


def _required_float(value: Any, name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric; got {value!r}.") from exc
    if math.isnan(parsed):
        raise ValueError(f"{name} must not be NaN.")
    return parsed


def _mean(values: Sequence[float]) -> float:
    if not values:
        return math.nan
    if any(math.isinf(value) for value in values):
        return math.inf
    return sum(values) / len(values)


def _ratio(values: Any) -> float:
    parsed = list(values)
    if not parsed:
        return math.nan
    return sum(1 for value in parsed if value) / len(parsed)


def _most_common(counter: Counter[str]) -> str:
    if not counter:
        return ""
    return sorted(counter.items(), key=lambda item: (-item[1], item[0]))[0][0]


def _ordered(row: Mapping[str, Any], columns: Sequence[str]) -> dict[str, Any]:
    return {column: row.get(column, "") for column in columns}


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _blank(value: Any) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    return str(value).strip() == ""


def _same_float(left: Any, right: Any, *, tol: float = 1.0e-9) -> bool:
    try:
        return abs(float(left) - float(right)) <= tol
    except (TypeError, ValueError):
        return False


def _same_text(left: Any, right: Any) -> bool:
    return str(left) == str(right)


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
    "ACTION_SENSITIVITY_COLUMNS",
    "CANDIDATE_COLUMNS",
    "CONSTRAINT_DETAIL_COLUMNS",
    "DEFAULT_ACTION_SENSITIVITY_CSV",
    "DEFAULT_CANDIDATES_CSV",
    "DEFAULT_CONSTRAINT_DETAILS_CSV",
    "DEFAULT_GAMMAS",
    "DEFAULT_KEY_FINDINGS_MD",
    "DEFAULT_SCHEDULES_CSV",
    "DEFAULT_SELECTOR_TYPES",
    "DEFAULT_SOURCE_CSV",
    "DEFAULT_SOURCE_MANIFEST_CSV",
    "DEFAULT_SUMMARY_BY_DISTURBANCE_GAMMA_CSV",
    "DEFAULT_SUMMARY_BY_GAMMA_CSV",
    "DEFAULT_SUMMARY_BY_SCR_GAMMA_CSV",
    "GAMMA_EFFORT_BUDGET",
    "GAMMA_PARETO_PREFERENCE",
    "GAMMA_RISK_EFFORT_LINEAR",
    "GammaSensitiveGenerationConfig",
    "GammaSensitiveGenerationResult",
    "GammaSensitiveSelectionResult",
    "GammaSensitiveSourceValidation",
    "REQUIRED_SOURCE_COLUMNS",
    "SCHEDULE_COLUMNS",
    "SOURCE_MANIFEST_COLUMNS",
    "SUMMARY_COLUMNS",
    "build_action_sensitivity_summary",
    "generate_gamma_sensitive_schedule_tables",
    "load_gamma_sensitive_source",
    "manifest_row",
    "normalize_selector_type",
    "render_key_findings_markdown",
    "run_gamma_sensitive_schedule_generation",
    "select_gamma_sensitive_candidate",
    "summarize_gamma_sensitive_schedules",
    "validate_gamma_sensitive_source",
]
