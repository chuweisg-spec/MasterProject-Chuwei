"""Step 5F normalized effort/reserve robustness analysis.

This module reuses existing reduced-order result tables only. It does not run
MATLAB/Simulink, change selector behavior, or modify the Simulink model.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence

from .gamma_decomposition_analysis import (
    DEFAULT_CLOSED_LOOP_JD_SWEEP_SUMMARY_CSV,
    DEFAULT_GAMMA_DYNAMIC_VALUES,
    DEFAULT_GAMMA_EFFORT_VALUES,
    DEFAULT_GAMMA_SENSITIVE_SCHEDULES_CSV,
    REPO_DIR,
    SUMMARY_DIR,
    action_from_row,
    action_tuple,
    dynamic_result_id,
    dynamic_rows_by_action_key,
    find_score_column,
    infer_candidate_grid_bounds,
    metrics_from_sweep_row,
    nadir_deviation_from_metrics,
    normalized_position,
    pareto_front_indices,
    pearson_correlation,
    read_csv_rows,
    same_action,
    write_csv,
    write_text,
)
from .safety import SafetyConstraint, evaluate_safety, example_proxy_safety_constraints, validate_safety_factor


DEFAULT_GAMMA_DECOMPOSITION_CANDIDATE_SURFACE_CSV = (
    SUMMARY_DIR / "gamma_decomposition_candidate_surface.csv"
)
DEFAULT_GAMMA_DECOMPOSITION_SELECTED_ACTION_SURFACE_CSV = (
    SUMMARY_DIR / "gamma_decomposition_selected_action_surface.csv"
)
DEFAULT_GAMMA_DECOMPOSITION_PARETO_CONFLICT_SUMMARY_CSV = (
    SUMMARY_DIR / "gamma_decomposition_pareto_conflict_summary.csv"
)

DEFAULT_SOURCE_MANIFEST_CSV = SUMMARY_DIR / "effort_reserve_source_manifest.csv"
DEFAULT_DEFINITION_TABLE_CSV = SUMMARY_DIR / "effort_reserve_definition_table.csv"
DEFAULT_CANDIDATE_SURFACE_CSV = SUMMARY_DIR / "effort_reserve_candidate_surface.csv"
DEFAULT_SELECTED_ACTION_SURFACE_CSV = (
    SUMMARY_DIR / "effort_reserve_selected_action_surface.csv"
)
DEFAULT_SUMMARY_BY_GAMMA_DYNAMIC_EFFORT_CSV = (
    SUMMARY_DIR / "effort_reserve_summary_by_gamma_dynamic_effort.csv"
)
DEFAULT_SUMMARY_BY_SELECTOR_GAMMA_DYNAMIC_EFFORT_CSV = (
    SUMMARY_DIR / "effort_reserve_summary_by_selector_gamma_dynamic_effort.csv"
)
DEFAULT_PARETO_CONFLICT_SUMMARY_CSV = (
    SUMMARY_DIR / "effort_reserve_pareto_conflict_summary.csv"
)
DEFAULT_COMPARISON_WITH_STEP5E_CSV = (
    SUMMARY_DIR / "effort_reserve_comparison_with_step5e.csv"
)
DEFAULT_KEY_FINDINGS_MD = SUMMARY_DIR / "effort_reserve_key_findings.md"
DEFAULT_DOC_MD = REPO_DIR / "paper" / "safety" / "effort_reserve_robustness.md"

DYNAMIC_CONSTRAINT_NAMES: frozenset[str] = frozenset(
    {
        "proxy_rocof_abs_max",
        "proxy_frequency_nadir",
        "proxy_voltage_deviation",
        "proxy_frequency_settling_time",
    }
)
PERFORMANCE_SCORE_COLUMNS: tuple[str, ...] = (
    "score",
    "performance_score",
    "objective_score",
)
REQUIRED_SWEEP_COLUMNS: frozenset[str] = frozenset(
    {
        "SCR",
        "disturbance_mag",
        "J",
        "D",
        "rocof_abs_max",
        "nadir",
        "max_voltage_dev",
        "settling_time_freq",
        "status",
    }
)
REQUIRED_SCHEDULE_COLUMNS: frozenset[str] = frozenset(
    {"selector_type", "SCR", "disturbance_mag", "gamma", "selected_J", "selected_D"}
)
REQUIRED_STEP5E_SELECTED_COLUMNS: frozenset[str] = frozenset(
    {
        "selector_type",
        "SCR",
        "disturbance_mag",
        "policy_gamma",
        "gamma_dynamic",
        "gamma_effort",
        "selected_J",
        "selected_D",
        "action_effort_safe",
        "joint_safe",
    }
)
REQUIRED_STEP5E_PARETO_COLUMNS: frozenset[str] = frozenset(
    {"SCR", "disturbance_mag", "conflict_flag"}
)

SOURCE_MANIFEST_COLUMNS: tuple[str, ...] = (
    "source_file",
    "source_path",
    "source_role",
    "row_count",
    "column_count",
    "columns",
    "compatible",
    "reason",
    "required_columns",
    "missing_required_columns",
    "score_column",
)
DEFINITION_TABLE_COLUMNS: tuple[str, ...] = (
    "effort_definition_name",
    "formula",
    "gamma_effort",
    "normalized_effort_limit",
    "interpretation",
    "limitation",
)
CANDIDATE_SURFACE_COLUMNS: tuple[str, ...] = (
    "source_row_id",
    "candidate_id",
    "SCR",
    "disturbance_mag",
    "J",
    "D",
    "gamma_dynamic",
    "gamma_effort",
    "performance_score",
    "rocof_abs_max",
    "nadir_deviation",
    "settling_time_freq",
    "max_voltage_dev",
    "normalized_J_position",
    "normalized_D_position",
    "normalized_control_effort",
    "normalized_effort_limit",
    "normalized_effort_safe",
    "normalized_effort_violation",
    "normalized_effort_margin",
    "dynamic_safe",
    "joint_safe_normalized_effort",
    "dynamic_violation_severity",
    "normalized_effort_violation_severity",
    "joint_violation_severity_normalized_effort",
    "dynamic_violation_count",
    "dynamic_worst_violation_name",
)
SELECTED_ACTION_SURFACE_COLUMNS: tuple[str, ...] = (
    "source_row_id",
    "selector_type",
    "SCR",
    "disturbance_mag",
    "policy_gamma",
    "gamma_dynamic",
    "gamma_effort",
    "selected_J",
    "selected_D",
    "selected_action_tuple",
    "performance_score",
    "rocof_abs_max",
    "nadir_deviation",
    "settling_time_freq",
    "max_voltage_dev",
    "normalized_J_position",
    "normalized_D_position",
    "normalized_control_effort",
    "normalized_effort_limit",
    "normalized_effort_safe",
    "normalized_effort_violation",
    "normalized_effort_margin",
    "dynamic_safe",
    "joint_safe_normalized_effort",
    "dynamic_violation_severity",
    "normalized_effort_violation_severity",
    "joint_violation_severity_normalized_effort",
    "dynamic_violation_count",
    "dynamic_worst_violation_name",
    "dynamic_metrics_found",
    "missing_dynamic_metrics_reason",
    "dynamic_result_id",
)
SUMMARY_METRIC_COLUMNS: tuple[str, ...] = (
    "row_count",
    "mean_performance_score",
    "mean_rocof_abs_max",
    "mean_nadir_deviation",
    "mean_settling_time_freq",
    "mean_max_voltage_dev",
    "dynamic_safe_ratio",
    "normalized_effort_safe_ratio",
    "joint_safe_ratio_normalized_effort",
    "mean_dynamic_violation_severity",
    "mean_normalized_effort_violation",
    "mean_joint_violation_severity_normalized_effort",
    "mean_normalized_control_effort",
)
SUMMARY_BY_GAMMA_DYNAMIC_EFFORT_COLUMNS: tuple[str, ...] = (
    "gamma_dynamic",
    "gamma_effort",
    *SUMMARY_METRIC_COLUMNS,
)
SUMMARY_BY_SELECTOR_GAMMA_DYNAMIC_EFFORT_COLUMNS: tuple[str, ...] = (
    "selector_type",
    "gamma_dynamic",
    "gamma_effort",
    *SUMMARY_METRIC_COLUMNS,
)
PARETO_CONFLICT_COLUMNS: tuple[str, ...] = (
    "SCR",
    "disturbance_mag",
    "candidate_count",
    "pareto_front_size",
    "best_performance_action",
    "best_dynamic_safety_action",
    "lowest_normalized_effort_action",
    "best_dynamic_safety_equals_lowest_effort",
    "best_performance_equals_best_dynamic_safety",
    "correlation_normalized_effort_rocof_abs_max",
    "correlation_normalized_effort_performance_score",
    "conflict_flag",
    "step5e_conflict_flag",
    "conflict_flag_matches_step5e",
    "notes",
)
COMPARISON_WITH_STEP5E_COLUMNS: tuple[str, ...] = (
    "gamma_dynamic",
    "gamma_effort",
    "row_count",
    "step5e_action_effort_safe_ratio",
    "normalized_effort_safe_ratio",
    "step5e_joint_safe_ratio",
    "new_joint_safe_ratio_normalized_effort",
    "action_effort_safe_ratio_delta",
    "joint_safe_ratio_delta",
    "step5e_conflict_group_count",
    "normalized_conflict_group_count",
    "conflict_flags_match_all_groups",
    "conclusion_changes",
    "interpretation",
)

FLOAT_TOL = 1.0e-12


@dataclass(frozen=True)
class EffortReserveRobustnessConfig:
    """Input and output paths for Step 5F."""

    closed_loop_jd_sweep_summary_csv: Path | str = (
        DEFAULT_CLOSED_LOOP_JD_SWEEP_SUMMARY_CSV
    )
    gamma_sensitive_schedules_csv: Path | str = DEFAULT_GAMMA_SENSITIVE_SCHEDULES_CSV
    gamma_decomposition_candidate_surface_csv: Path | str = (
        DEFAULT_GAMMA_DECOMPOSITION_CANDIDATE_SURFACE_CSV
    )
    gamma_decomposition_selected_action_surface_csv: Path | str = (
        DEFAULT_GAMMA_DECOMPOSITION_SELECTED_ACTION_SURFACE_CSV
    )
    gamma_decomposition_pareto_conflict_summary_csv: Path | str = (
        DEFAULT_GAMMA_DECOMPOSITION_PARETO_CONFLICT_SUMMARY_CSV
    )
    gamma_dynamic_values: tuple[float, ...] = DEFAULT_GAMMA_DYNAMIC_VALUES
    gamma_effort_values: tuple[float, ...] = DEFAULT_GAMMA_EFFORT_VALUES
    source_manifest_csv: Path | str = DEFAULT_SOURCE_MANIFEST_CSV
    definition_table_csv: Path | str = DEFAULT_DEFINITION_TABLE_CSV
    candidate_surface_csv: Path | str = DEFAULT_CANDIDATE_SURFACE_CSV
    selected_action_surface_csv: Path | str = DEFAULT_SELECTED_ACTION_SURFACE_CSV
    summary_by_gamma_dynamic_effort_csv: Path | str = (
        DEFAULT_SUMMARY_BY_GAMMA_DYNAMIC_EFFORT_CSV
    )
    summary_by_selector_gamma_dynamic_effort_csv: Path | str = (
        DEFAULT_SUMMARY_BY_SELECTOR_GAMMA_DYNAMIC_EFFORT_CSV
    )
    pareto_conflict_summary_csv: Path | str = DEFAULT_PARETO_CONFLICT_SUMMARY_CSV
    comparison_with_step5e_csv: Path | str = DEFAULT_COMPARISON_WITH_STEP5E_CSV
    key_findings_md: Path | str = DEFAULT_KEY_FINDINGS_MD
    robustness_doc_md: Path | str = DEFAULT_DOC_MD
    allow_overwrite_result_files: bool = False


@dataclass(frozen=True)
class EffortReserveInputTables:
    """Loaded Step 5F input tables."""

    sweep_rows: list[dict[str, str]]
    schedule_rows: list[dict[str, str]]
    step5e_candidate_surface_rows: list[dict[str, str]]
    step5e_selected_surface_rows: list[dict[str, str]]
    step5e_pareto_conflict_rows: list[dict[str, str]]
    source_manifest_rows: list[dict[str, Any]]
    score_column: str


@dataclass(frozen=True)
class EffortReserveRobustnessResult:
    """In-memory Step 5F outputs."""

    source_manifest_rows: list[dict[str, Any]]
    definition_table_rows: list[dict[str, Any]]
    candidate_surface_rows: list[dict[str, Any]]
    selected_action_surface_rows: list[dict[str, Any]]
    summary_by_gamma_dynamic_effort_rows: list[dict[str, Any]]
    summary_by_selector_gamma_dynamic_effort_rows: list[dict[str, Any]]
    pareto_conflict_rows: list[dict[str, Any]]
    comparison_with_step5e_rows: list[dict[str, Any]]
    key_findings_markdown: str
    robustness_doc_markdown: str


def run_effort_reserve_robustness(
    config: EffortReserveRobustnessConfig | None = None,
) -> EffortReserveRobustnessResult:
    """Run Step 5F and write configured artifacts."""

    cfg = config or EffortReserveRobustnessConfig()
    for gamma in (*cfg.gamma_dynamic_values, *cfg.gamma_effort_values):
        validate_safety_factor(gamma)

    result_paths = (
        cfg.source_manifest_csv,
        cfg.definition_table_csv,
        cfg.candidate_surface_csv,
        cfg.selected_action_surface_csv,
        cfg.summary_by_gamma_dynamic_effort_csv,
        cfg.summary_by_selector_gamma_dynamic_effort_csv,
        cfg.pareto_conflict_summary_csv,
        cfg.comparison_with_step5e_csv,
        cfg.key_findings_md,
        cfg.robustness_doc_md,
    )
    if not cfg.allow_overwrite_result_files:
        existing = [Path(path) for path in result_paths if Path(path).exists()]
        if existing:
            names = ", ".join(_display_path(path) for path in existing)
            raise FileExistsError(
                "Refusing to overwrite existing Step 5F result files: " + names
            )

    inputs = load_effort_reserve_input_tables(cfg)
    definition_table = build_effort_definition_table(cfg.gamma_effort_values)
    candidate_surface = build_effort_reserve_candidate_surface(
        inputs.sweep_rows,
        score_column=inputs.score_column,
        gamma_dynamic_values=cfg.gamma_dynamic_values,
        gamma_effort_values=cfg.gamma_effort_values,
    )
    selected_surface = build_effort_reserve_selected_action_surface(
        schedule_rows=inputs.schedule_rows,
        sweep_rows=inputs.sweep_rows,
        score_column=inputs.score_column,
        gamma_dynamic_values=cfg.gamma_dynamic_values,
        gamma_effort_values=cfg.gamma_effort_values,
    )
    summary_by_gamma = summarize_effort_reserve_rows(
        selected_surface,
        group_columns=("gamma_dynamic", "gamma_effort"),
        output_columns=SUMMARY_BY_GAMMA_DYNAMIC_EFFORT_COLUMNS,
    )
    summary_by_selector = summarize_effort_reserve_rows(
        selected_surface,
        group_columns=("selector_type", "gamma_dynamic", "gamma_effort"),
        output_columns=SUMMARY_BY_SELECTOR_GAMMA_DYNAMIC_EFFORT_COLUMNS,
    )
    pareto_conflict = build_effort_reserve_pareto_conflict_summary(
        candidate_surface,
        step5e_pareto_rows=inputs.step5e_pareto_conflict_rows,
    )
    comparison = build_comparison_with_step5e(
        step5e_selected_surface_rows=inputs.step5e_selected_surface_rows,
        new_summary_by_gamma=summary_by_gamma,
        pareto_conflict_rows=pareto_conflict,
    )
    key_findings = render_effort_reserve_key_findings_markdown(
        candidate_surface_rows=candidate_surface,
        selected_surface_rows=selected_surface,
        summary_by_gamma_dynamic_effort=summary_by_gamma,
        pareto_conflict_rows=pareto_conflict,
        comparison_rows=comparison,
    )
    doc = render_effort_reserve_doc_markdown(
        source_manifest_rows=inputs.source_manifest_rows,
        key_findings_markdown=key_findings,
    )

    write_csv(cfg.source_manifest_csv, SOURCE_MANIFEST_COLUMNS, inputs.source_manifest_rows)
    write_csv(cfg.definition_table_csv, DEFINITION_TABLE_COLUMNS, definition_table)
    write_csv(cfg.candidate_surface_csv, CANDIDATE_SURFACE_COLUMNS, candidate_surface)
    write_csv(
        cfg.selected_action_surface_csv,
        SELECTED_ACTION_SURFACE_COLUMNS,
        selected_surface,
    )
    write_csv(
        cfg.summary_by_gamma_dynamic_effort_csv,
        SUMMARY_BY_GAMMA_DYNAMIC_EFFORT_COLUMNS,
        summary_by_gamma,
    )
    write_csv(
        cfg.summary_by_selector_gamma_dynamic_effort_csv,
        SUMMARY_BY_SELECTOR_GAMMA_DYNAMIC_EFFORT_COLUMNS,
        summary_by_selector,
    )
    write_csv(cfg.pareto_conflict_summary_csv, PARETO_CONFLICT_COLUMNS, pareto_conflict)
    write_csv(
        cfg.comparison_with_step5e_csv,
        COMPARISON_WITH_STEP5E_COLUMNS,
        comparison,
    )
    write_text(cfg.key_findings_md, key_findings)
    write_text(cfg.robustness_doc_md, doc)

    return EffortReserveRobustnessResult(
        source_manifest_rows=inputs.source_manifest_rows,
        definition_table_rows=definition_table,
        candidate_surface_rows=candidate_surface,
        selected_action_surface_rows=selected_surface,
        summary_by_gamma_dynamic_effort_rows=summary_by_gamma,
        summary_by_selector_gamma_dynamic_effort_rows=summary_by_selector,
        pareto_conflict_rows=pareto_conflict,
        comparison_with_step5e_rows=comparison,
        key_findings_markdown=key_findings,
        robustness_doc_markdown=doc,
    )


def load_effort_reserve_input_tables(
    config: EffortReserveRobustnessConfig,
) -> EffortReserveInputTables:
    """Load and validate all Step 5F source CSVs."""

    sweep_rows, sweep_columns = read_csv_rows(config.closed_loop_jd_sweep_summary_csv)
    schedule_rows, schedule_columns = read_csv_rows(config.gamma_sensitive_schedules_csv)
    step5e_candidate_rows, step5e_candidate_columns = read_csv_rows(
        config.gamma_decomposition_candidate_surface_csv
    )
    step5e_selected_rows, step5e_selected_columns = read_csv_rows(
        config.gamma_decomposition_selected_action_surface_csv
    )
    step5e_pareto_rows, step5e_pareto_columns = read_csv_rows(
        config.gamma_decomposition_pareto_conflict_summary_csv
    )

    score_column = find_score_column(sweep_columns)
    sources = [
        (
            config.closed_loop_jd_sweep_summary_csv,
            "existing_reduced_order_closed_loop_sweep_metrics",
            sweep_rows,
            sweep_columns,
            REQUIRED_SWEEP_COLUMNS,
            score_column,
        ),
        (
            config.gamma_sensitive_schedules_csv,
            "step5c_selected_gamma_sensitive_schedules",
            schedule_rows,
            schedule_columns,
            REQUIRED_SCHEDULE_COLUMNS,
            "",
        ),
        (
            config.gamma_decomposition_candidate_surface_csv,
            "step5e_decomposed_candidate_surface_reference",
            step5e_candidate_rows,
            step5e_candidate_columns,
            frozenset(),
            "",
        ),
        (
            config.gamma_decomposition_selected_action_surface_csv,
            "step5e_absolute_effort_selected_action_surface_reference",
            step5e_selected_rows,
            step5e_selected_columns,
            REQUIRED_STEP5E_SELECTED_COLUMNS,
            "",
        ),
        (
            config.gamma_decomposition_pareto_conflict_summary_csv,
            "step5e_pareto_conflict_reference",
            step5e_pareto_rows,
            step5e_pareto_columns,
            REQUIRED_STEP5E_PARETO_COLUMNS,
            "",
        ),
    ]

    manifest_rows: list[dict[str, Any]] = []
    missing_messages: list[str] = []
    for path, role, rows, columns, required, source_score_column in sources:
        missing = sorted(required - set(columns))
        if role == "existing_reduced_order_closed_loop_sweep_metrics" and not score_column:
            missing.append("score|performance_score|objective_score")
        compatible = not missing
        reason = "compatible" if compatible else "missing columns: " + ", ".join(missing)
        manifest_rows.append(
            _ordered(
                {
                    "source_file": Path(path).name,
                    "source_path": _display_path(path),
                    "source_role": role,
                    "row_count": len(rows),
                    "column_count": len(columns),
                    "columns": "|".join(columns),
                    "compatible": compatible,
                    "reason": reason,
                    "required_columns": "|".join(sorted(required)),
                    "missing_required_columns": "|".join(missing),
                    "score_column": source_score_column,
                },
                SOURCE_MANIFEST_COLUMNS,
            )
        )
        if missing:
            missing_messages.append(f"{Path(path).name}: {', '.join(missing)}")

    if missing_messages:
        raise ValueError(
            "Step 5F input files are missing required columns: "
            + "; ".join(missing_messages)
        )

    return EffortReserveInputTables(
        sweep_rows=sweep_rows,
        schedule_rows=schedule_rows,
        step5e_candidate_surface_rows=step5e_candidate_rows,
        step5e_selected_surface_rows=step5e_selected_rows,
        step5e_pareto_conflict_rows=step5e_pareto_rows,
        source_manifest_rows=manifest_rows,
        score_column=score_column,
    )


def build_effort_definition_table(
    gamma_effort_values: Sequence[float] = DEFAULT_GAMMA_EFFORT_VALUES,
) -> list[dict[str, Any]]:
    """Return the Step 5E absolute and Step 5F normalized effort definitions."""

    rows: list[dict[str, Any]] = []
    for gamma in gamma_effort_values:
        limit = normalized_effort_limit(gamma)
        rows.append(
            _ordered(
                {
                    "effort_definition_name": "absolute_JD_limits_from_step5e",
                    "formula": (
                        "J <= 0.20 / gamma_effort; D <= 8.0 / gamma_effort; "
                        "delta_J_abs and delta_D_abs only if available"
                    ),
                    "gamma_effort": float(gamma),
                    "normalized_effort_limit": "",
                    "interpretation": (
                        "Step 5E action-effort proxy using absolute study "
                        "limits from safety.py."
                    ),
                    "limitation": (
                        "D is not binding on the current D<=4 candidate grid "
                        "at gamma_effort<=2 because the tightened D limit is "
                        "at least 4."
                    ),
                },
                DEFINITION_TABLE_COLUMNS,
            )
        )
        rows.append(
            _ordered(
                {
                    "effort_definition_name": "normalized_grid_effort_reserve",
                    "formula": (
                        "0.5 * ((J-J_min)/(J_max-J_min) + "
                        "(D-D_min)/(D_max-D_min)) <= 1 / gamma_effort"
                    ),
                    "gamma_effort": float(gamma),
                    "normalized_effort_limit": limit,
                    "interpretation": (
                        "Proxy reserve over the finite candidate grid; lower "
                        "values mean less J/D action effort."
                    ),
                    "limitation": (
                        "Grid-normalized diagnostic only; not a hardware "
                        "current, thermal, or grid-code limit."
                    ),
                },
                DEFINITION_TABLE_COLUMNS,
            )
        )
    return rows


def build_effort_reserve_candidate_surface(
    sweep_rows: Sequence[Mapping[str, Any]],
    *,
    score_column: str | None = None,
    gamma_dynamic_values: Sequence[float] = DEFAULT_GAMMA_DYNAMIC_VALUES,
    gamma_effort_values: Sequence[float] = DEFAULT_GAMMA_EFFORT_VALUES,
) -> list[dict[str, Any]]:
    """Evaluate every sweep candidate under dynamic gamma and normalized effort."""

    score_col = score_column or find_score_column(tuple(sweep_rows[0].keys()))
    if not score_col:
        raise ValueError("Closed-loop sweep rows require a supported score column.")
    grid_bounds = infer_candidate_grid_bounds(sweep_rows)

    rows: list[dict[str, Any]] = []
    for source_row_id, sweep in enumerate(sweep_rows):
        scr = _key_float(sweep.get("SCR"))
        disturbance = _key_float(sweep.get("disturbance_mag"))
        j_value = _required_float(sweep.get("J"), "J")
        d_value = _required_float(sweep.get("D"), "D")
        effort_base = normalized_effort_fields(j_value, d_value, grid_bounds)
        metrics = metrics_from_sweep_row(sweep, score_column=score_col)
        candidate_id = str(sweep.get("case_id") or f"source_row_{source_row_id}")
        for gamma_dynamic in gamma_dynamic_values:
            dynamic_eval = evaluate_dynamic_safety(metrics, gamma_dynamic=gamma_dynamic)
            for gamma_effort in gamma_effort_values:
                effort_eval = evaluate_normalized_effort_reserve(
                    effort_base["normalized_control_effort"],
                    gamma_effort=gamma_effort,
                )
                row = {
                    "source_row_id": source_row_id,
                    "candidate_id": candidate_id,
                    "SCR": scr,
                    "disturbance_mag": disturbance,
                    "J": j_value,
                    "D": d_value,
                    "gamma_dynamic": float(gamma_dynamic),
                    "gamma_effort": float(gamma_effort),
                    "performance_score": _optional_float(
                        metrics.get("performance_score")
                    ),
                    "rocof_abs_max": _optional_float(metrics.get("rocof_abs_max")),
                    "nadir_deviation": nadir_deviation_from_metrics(metrics),
                    "settling_time_freq": _optional_float(
                        metrics.get("settling_time_freq")
                    ),
                    "max_voltage_dev": _optional_float(metrics.get("max_voltage_dev")),
                }
                row.update(effort_base)
                row.update(effort_eval)
                row.update(dynamic_eval)
                row["joint_safe_normalized_effort"] = (
                    dynamic_eval["dynamic_safe"]
                    and effort_eval["normalized_effort_safe"]
                )
                row["joint_violation_severity_normalized_effort"] = _severity_sum(
                    dynamic_eval["dynamic_violation_severity"],
                    effort_eval["normalized_effort_violation_severity"],
                )
                rows.append(_ordered(row, CANDIDATE_SURFACE_COLUMNS))
    return rows


def build_effort_reserve_selected_action_surface(
    *,
    schedule_rows: Sequence[Mapping[str, Any]],
    sweep_rows: Sequence[Mapping[str, Any]],
    score_column: str | None = None,
    gamma_dynamic_values: Sequence[float] = DEFAULT_GAMMA_DYNAMIC_VALUES,
    gamma_effort_values: Sequence[float] = DEFAULT_GAMMA_EFFORT_VALUES,
) -> list[dict[str, Any]]:
    """Map selected J,D rows to dynamic metrics and normalized effort reserve."""

    score_col = score_column or find_score_column(tuple(sweep_rows[0].keys()))
    if not score_col:
        raise ValueError("Closed-loop sweep rows require a supported score column.")
    dynamic_by_key = dynamic_rows_by_action_key(sweep_rows)
    grid_bounds = infer_candidate_grid_bounds(sweep_rows)

    rows: list[dict[str, Any]] = []
    for source_row_id, schedule in enumerate(schedule_rows):
        selector = str(schedule.get("selector_type") or "")
        scr = _key_float(schedule.get("SCR"))
        disturbance = _key_float(schedule.get("disturbance_mag"))
        policy_gamma = _required_float(schedule.get("gamma"), "gamma")
        selected_j = _required_float(schedule.get("selected_J"), "selected_J")
        selected_d = _required_float(schedule.get("selected_D"), "selected_D")
        effort_base = normalized_effort_fields(selected_j, selected_d, grid_bounds)
        dynamic_row = dynamic_by_key.get((scr, disturbance, selected_j, selected_d))
        base_fields = {
            "source_row_id": source_row_id,
            "selector_type": selector,
            "SCR": scr,
            "disturbance_mag": disturbance,
            "policy_gamma": policy_gamma,
            "selected_J": selected_j,
            "selected_D": selected_d,
            "selected_action_tuple": action_tuple(selected_j, selected_d),
        }
        base_fields.update(effort_base)

        if dynamic_row is None:
            reason = (
                "No exact dynamic result for SCR="
                f"{_format_number(scr)}, disturbance_mag={_format_number(disturbance)}, "
                f"J={_format_number(selected_j)}, D={_format_number(selected_d)}."
            )
            for gamma_dynamic in gamma_dynamic_values:
                for gamma_effort in gamma_effort_values:
                    effort_eval = evaluate_normalized_effort_reserve(
                        effort_base["normalized_control_effort"],
                        gamma_effort=gamma_effort,
                    )
                    row = dict(base_fields)
                    row.update(effort_eval)
                    row.update(
                        {
                            "gamma_dynamic": float(gamma_dynamic),
                            "gamma_effort": float(gamma_effort),
                            "dynamic_safe": False,
                            "joint_safe_normalized_effort": False,
                            "dynamic_violation_severity": math.inf,
                            "joint_violation_severity_normalized_effort": math.inf,
                            "dynamic_violation_count": 1,
                            "dynamic_worst_violation_name": "missing_dynamic_metrics",
                            "dynamic_metrics_found": False,
                            "missing_dynamic_metrics_reason": reason,
                            "dynamic_result_id": "",
                        }
                    )
                    rows.append(_ordered(row, SELECTED_ACTION_SURFACE_COLUMNS))
            continue

        metrics = metrics_from_sweep_row(dynamic_row, score_column=score_col)
        dynamic_id = dynamic_result_id(
            dynamic_row,
            selected_j=selected_j,
            selected_d=selected_d,
        )
        for gamma_dynamic in gamma_dynamic_values:
            dynamic_eval = evaluate_dynamic_safety(metrics, gamma_dynamic=gamma_dynamic)
            for gamma_effort in gamma_effort_values:
                effort_eval = evaluate_normalized_effort_reserve(
                    effort_base["normalized_control_effort"],
                    gamma_effort=gamma_effort,
                )
                row = dict(base_fields)
                row.update(
                    {
                        "gamma_dynamic": float(gamma_dynamic),
                        "gamma_effort": float(gamma_effort),
                        "performance_score": _optional_float(
                            metrics.get("performance_score")
                        ),
                        "rocof_abs_max": _optional_float(metrics.get("rocof_abs_max")),
                        "nadir_deviation": nadir_deviation_from_metrics(metrics),
                        "settling_time_freq": _optional_float(
                            metrics.get("settling_time_freq")
                        ),
                        "max_voltage_dev": _optional_float(
                            metrics.get("max_voltage_dev")
                        ),
                        "dynamic_metrics_found": True,
                        "missing_dynamic_metrics_reason": "",
                        "dynamic_result_id": dynamic_id,
                    }
                )
                row.update(effort_eval)
                row.update(dynamic_eval)
                row["joint_safe_normalized_effort"] = (
                    dynamic_eval["dynamic_safe"]
                    and effort_eval["normalized_effort_safe"]
                )
                row["joint_violation_severity_normalized_effort"] = _severity_sum(
                    dynamic_eval["dynamic_violation_severity"],
                    effort_eval["normalized_effort_violation_severity"],
                )
                rows.append(_ordered(row, SELECTED_ACTION_SURFACE_COLUMNS))
    return rows


def normalized_effort_fields(
    j_value: float,
    d_value: float,
    grid_bounds: Mapping[str, tuple[float, float]],
) -> dict[str, float]:
    """Return normalized J/D positions and their mean effort."""

    normalized_j = normalized_position(j_value, grid_bounds.get("J"))
    normalized_d = normalized_position(d_value, grid_bounds.get("D"))
    normalized_effort = (
        math.nan
        if math.isnan(normalized_j) or math.isnan(normalized_d)
        else 0.5 * (normalized_j + normalized_d)
    )
    return {
        "normalized_J_position": normalized_j,
        "normalized_D_position": normalized_d,
        "normalized_control_effort": normalized_effort,
    }


def normalized_effort_limit(gamma_effort: float) -> float:
    """Return the normalized effort reserve limit for gamma_effort."""

    gamma = validate_safety_factor(gamma_effort)
    return 1.0 / gamma


def evaluate_normalized_effort_reserve(
    normalized_control_effort: Any,
    *,
    gamma_effort: float,
) -> dict[str, Any]:
    """Evaluate the grid-normalized effort/reserve proxy."""

    effort = _required_float(normalized_control_effort, "normalized_control_effort")
    limit = normalized_effort_limit(gamma_effort)
    margin = limit - effort
    violation = max(0.0, effort - limit)
    severity = violation / limit if limit > FLOAT_TOL else math.inf
    return {
        "normalized_effort_limit": limit,
        "normalized_effort_safe": effort <= limit + FLOAT_TOL,
        "normalized_effort_violation": violation,
        "normalized_effort_margin": margin,
        "normalized_effort_violation_severity": severity,
    }


def evaluate_dynamic_safety(
    metrics: Mapping[str, Any],
    *,
    gamma_dynamic: float,
    constraints: Sequence[SafetyConstraint] | None = None,
) -> dict[str, Any]:
    """Evaluate only Step 5E dynamic proxy constraints."""

    available_metrics = {key for key, value in metrics.items() if not _blank(value)}
    dynamic_constraints = tuple(
        constraint
        for constraint in constraints or example_proxy_safety_constraints()
        if constraint.name in DYNAMIC_CONSTRAINT_NAMES
        and constraint.metric_key in available_metrics
    )
    result = evaluate_safety(
        metrics,
        constraints=dynamic_constraints,
        gamma=gamma_dynamic,
    )
    return {
        "dynamic_safe": result.overall_safe,
        "dynamic_violation_severity": result.total_violation_severity,
        "dynamic_violation_count": result.violation_count,
        "dynamic_worst_violation_name": result.worst_violation_name or "",
    }


def summarize_effort_reserve_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    group_columns: Sequence[str],
    output_columns: Sequence[str],
) -> list[dict[str, Any]]:
    """Aggregate selected-action surface rows by requested dimensions."""

    grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(column, "") for column in group_columns)].append(row)

    output: list[dict[str, Any]] = []
    for key in sorted(grouped, key=_sort_tuple):
        group_rows = grouped[key]
        summary = dict(zip(group_columns, key))
        summary.update(effort_reserve_summary_metrics(group_rows))
        output.append(_ordered(summary, output_columns))
    return output


def effort_reserve_summary_metrics(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute common Step 5F aggregate metrics."""

    return {
        "row_count": len(rows),
        "mean_performance_score": _mean_column(rows, "performance_score"),
        "mean_rocof_abs_max": _mean_column(rows, "rocof_abs_max"),
        "mean_nadir_deviation": _mean_column(rows, "nadir_deviation"),
        "mean_settling_time_freq": _mean_column(rows, "settling_time_freq"),
        "mean_max_voltage_dev": _mean_column(rows, "max_voltage_dev"),
        "dynamic_safe_ratio": _bool_ratio(rows, "dynamic_safe"),
        "normalized_effort_safe_ratio": _bool_ratio(rows, "normalized_effort_safe"),
        "joint_safe_ratio_normalized_effort": _bool_ratio(
            rows,
            "joint_safe_normalized_effort",
        ),
        "mean_dynamic_violation_severity": _mean_column(
            rows,
            "dynamic_violation_severity",
        ),
        "mean_normalized_effort_violation": _mean_column(
            rows,
            "normalized_effort_violation",
        ),
        "mean_joint_violation_severity_normalized_effort": _mean_column(
            rows,
            "joint_violation_severity_normalized_effort",
        ),
        "mean_normalized_control_effort": _mean_column(
            rows,
            "normalized_control_effort",
        ),
    }


def build_effort_reserve_pareto_conflict_summary(
    candidate_surface_rows: Sequence[Mapping[str, Any]],
    *,
    step5e_pareto_rows: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Assess effort/RoCoF/performance conflict using normalized effort."""

    step5e_by_key = {
        (_key_float(row.get("SCR")), _key_float(row.get("disturbance_mag"))): row
        for row in step5e_pareto_rows
    }
    base_rows = [
        row
        for row in candidate_surface_rows
        if _same_float(row.get("gamma_dynamic"), 1.0)
        and _same_float(row.get("gamma_effort"), 1.0)
    ]
    grouped: dict[tuple[float, float], list[Mapping[str, Any]]] = defaultdict(list)
    for row in base_rows:
        grouped[(_key_float(row.get("SCR")), _key_float(row.get("disturbance_mag")))].append(row)

    output: list[dict[str, Any]] = []
    for (scr, disturbance), rows in sorted(grouped.items()):
        objectives = [
            (
                _required_float(row.get("performance_score"), "performance_score"),
                _required_float(row.get("rocof_abs_max"), "rocof_abs_max"),
                _required_float(
                    row.get("normalized_control_effort"),
                    "normalized_control_effort",
                ),
            )
            for row in rows
        ]
        front_indices = pareto_front_indices(objectives)
        best_performance = min(
            rows,
            key=lambda row: (
                _required_float(row.get("performance_score"), "performance_score"),
                _required_float(row.get("rocof_abs_max"), "rocof_abs_max"),
                _required_float(
                    row.get("normalized_control_effort"),
                    "normalized_control_effort",
                ),
            ),
        )
        best_dynamic = min(
            rows,
            key=lambda row: (
                _required_float(
                    row.get("dynamic_violation_severity"),
                    "dynamic_violation_severity",
                ),
                _required_float(row.get("rocof_abs_max"), "rocof_abs_max"),
                _required_float(row.get("performance_score"), "performance_score"),
                _required_float(
                    row.get("normalized_control_effort"),
                    "normalized_control_effort",
                ),
            ),
        )
        lowest_effort = min(
            rows,
            key=lambda row: (
                _required_float(
                    row.get("normalized_control_effort"),
                    "normalized_control_effort",
                ),
                _required_float(row.get("performance_score"), "performance_score"),
            ),
        )
        corr_effort_rocof = pearson_correlation(
            _numeric_values(rows, "normalized_control_effort"),
            _numeric_values(rows, "rocof_abs_max"),
        )
        corr_effort_score = pearson_correlation(
            _numeric_values(rows, "normalized_control_effort"),
            _numeric_values(rows, "performance_score"),
        )
        conflict_flag = (
            (not math.isnan(corr_effort_rocof) and corr_effort_rocof < -FLOAT_TOL)
            or (not math.isnan(corr_effort_score) and corr_effort_score < -FLOAT_TOL)
        )
        step5e_row = step5e_by_key.get((scr, disturbance))
        step5e_conflict = _as_bool(step5e_row.get("conflict_flag")) if step5e_row else False
        conflict_matches = bool(step5e_row) and conflict_flag == step5e_conflict
        if conflict_flag:
            notes = (
                "Lower normalized effort is associated with worse RoCoF and/or "
                "worse performance in this candidate grid."
            )
        elif same_action(best_dynamic, lowest_effort):
            notes = "Lowest normalized effort aligns with best dynamic-safety action."
        else:
            notes = "No negative normalized-effort/performance correlation detected."
        output.append(
            _ordered(
                {
                    "SCR": scr,
                    "disturbance_mag": disturbance,
                    "candidate_count": len(rows),
                    "pareto_front_size": len(front_indices),
                    "best_performance_action": action_from_row(best_performance),
                    "best_dynamic_safety_action": action_from_row(best_dynamic),
                    "lowest_normalized_effort_action": action_from_row(lowest_effort),
                    "best_dynamic_safety_equals_lowest_effort": same_action(
                        best_dynamic,
                        lowest_effort,
                    ),
                    "best_performance_equals_best_dynamic_safety": same_action(
                        best_performance,
                        best_dynamic,
                    ),
                    "correlation_normalized_effort_rocof_abs_max": corr_effort_rocof,
                    "correlation_normalized_effort_performance_score": (
                        corr_effort_score
                    ),
                    "conflict_flag": conflict_flag,
                    "step5e_conflict_flag": step5e_conflict,
                    "conflict_flag_matches_step5e": conflict_matches,
                    "notes": notes,
                },
                PARETO_CONFLICT_COLUMNS,
            )
        )
    return output


def build_comparison_with_step5e(
    *,
    step5e_selected_surface_rows: Sequence[Mapping[str, Any]],
    new_summary_by_gamma: Sequence[Mapping[str, Any]],
    pareto_conflict_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Compare Step 5E absolute effort ratios with Step 5F normalized ratios."""

    step5e_summary = summarize_step5e_selected_rows(step5e_selected_surface_rows)
    new_by_gamma = {
        (_key_float(row.get("gamma_dynamic")), _key_float(row.get("gamma_effort"))): row
        for row in new_summary_by_gamma
    }
    step5e_conflict_count = sum(
        1 for row in pareto_conflict_rows if _as_bool(row.get("step5e_conflict_flag"))
    )
    normalized_conflict_count = sum(
        1 for row in pareto_conflict_rows if _as_bool(row.get("conflict_flag"))
    )
    conflict_flags_match = all(
        _as_bool(row.get("conflict_flag_matches_step5e")) for row in pareto_conflict_rows
    )
    conclusion_changes = not (
        conflict_flags_match
        and normalized_conflict_count == step5e_conflict_count
        and normalized_conflict_count == len(pareto_conflict_rows)
    )

    output: list[dict[str, Any]] = []
    for key in sorted(step5e_summary, key=_sort_tuple):
        step5e = step5e_summary[key]
        new = new_by_gamma.get(key)
        if new is None:
            continue
        step5e_action_ratio = _optional_float(step5e["action_effort_safe_ratio"])
        new_effort_ratio = _optional_float(new["normalized_effort_safe_ratio"])
        step5e_joint_ratio = _optional_float(step5e["joint_safe_ratio"])
        new_joint_ratio = _optional_float(new["joint_safe_ratio_normalized_effort"])
        interpretation = (
            "Conflict conclusion changes under normalized effort reserve."
            if conclusion_changes
            else (
                "Effort safe ratios can change, but the effort/RoCoF conflict "
                "conclusion is preserved."
            )
        )
        output.append(
            _ordered(
                {
                    "gamma_dynamic": key[0],
                    "gamma_effort": key[1],
                    "row_count": new.get("row_count", ""),
                    "step5e_action_effort_safe_ratio": step5e_action_ratio,
                    "normalized_effort_safe_ratio": new_effort_ratio,
                    "step5e_joint_safe_ratio": step5e_joint_ratio,
                    "new_joint_safe_ratio_normalized_effort": new_joint_ratio,
                    "action_effort_safe_ratio_delta": _difference(
                        new_effort_ratio,
                        step5e_action_ratio,
                    ),
                    "joint_safe_ratio_delta": _difference(
                        new_joint_ratio,
                        step5e_joint_ratio,
                    ),
                    "step5e_conflict_group_count": step5e_conflict_count,
                    "normalized_conflict_group_count": normalized_conflict_count,
                    "conflict_flags_match_all_groups": conflict_flags_match,
                    "conclusion_changes": conclusion_changes,
                    "interpretation": interpretation,
                },
                COMPARISON_WITH_STEP5E_COLUMNS,
            )
        )
    return output


def summarize_step5e_selected_rows(
    rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[float, float], dict[str, Any]]:
    """Summarize Step 5E selected-action surface by gamma pair."""

    grouped: dict[tuple[float, float], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(_key_float(row.get("gamma_dynamic")), _key_float(row.get("gamma_effort")))].append(row)
    return {
        key: {
            "row_count": len(group_rows),
            "action_effort_safe_ratio": _bool_ratio(group_rows, "action_effort_safe"),
            "joint_safe_ratio": _bool_ratio(group_rows, "joint_safe"),
        }
        for key, group_rows in grouped.items()
    }


def render_effort_reserve_key_findings_markdown(
    *,
    candidate_surface_rows: Sequence[Mapping[str, Any]],
    selected_surface_rows: Sequence[Mapping[str, Any]],
    summary_by_gamma_dynamic_effort: Sequence[Mapping[str, Any]],
    pareto_conflict_rows: Sequence[Mapping[str, Any]],
    comparison_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Render Step 5F key findings answering the requested questions."""

    base_candidate_rows = candidate_surface_rows_at_base(candidate_surface_rows)
    conflict_rows = [row for row in pareto_conflict_rows if _as_bool(row.get("conflict_flag"))]
    effort_rocof_corr = pearson_correlation(
        _numeric_values(base_candidate_rows, "normalized_control_effort"),
        _numeric_values(base_candidate_rows, "rocof_abs_max"),
    )
    effort_score_corr = pearson_correlation(
        _numeric_values(base_candidate_rows, "normalized_control_effort"),
        _numeric_values(base_candidate_rows, "performance_score"),
    )
    d_visibility = normalized_d_visibility_stats(candidate_surface_rows)
    conclusion_changes = any(_as_bool(row.get("conclusion_changes")) for row in comparison_rows)
    normalized_effort_lines = gamma_axis_summary_lines(
        summary_by_gamma_dynamic_effort,
        axis="gamma_effort",
        metric="normalized_effort_safe_ratio",
    )
    joint_lines = gamma_axis_summary_lines(
        summary_by_gamma_dynamic_effort,
        axis="gamma_effort",
        metric="joint_safe_ratio_normalized_effort",
    )
    all_groups_conflict = len(conflict_rows) == len(pareto_conflict_rows) and bool(pareto_conflict_rows)
    conflict_statement = (
        "Yes"
        if not math.isnan(effort_rocof_corr) and effort_rocof_corr < -FLOAT_TOL
        else "Not clearly"
    )
    d_binding_statement = (
        "Yes, within this proxy definition"
        if d_visibility["d_driven_unsafe_count"] > 0
        else "Only partially"
    )
    final_claim_statement = (
        "Yes, but only within the reduced-order proxy-analysis boundary."
        if not conclusion_changes and all_groups_conflict
        else "No; the robustness check weakens or changes the Step 5E conclusion."
    )
    next_step_statement = (
        "Further selector/model complexity is not needed for the current paper goal; proceed to claim-evidence and figure synthesis."
        if not conclusion_changes and all_groups_conflict
        else "Do not proceed directly to synthesis; first explain why the normalized effort definition changes the conclusion."
    )

    lines = [
        "# Effort Reserve Robustness Key Findings",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "This Step 5F analysis uses existing reduced-order result tables only. No MATLAB/Simulink simulations were run.",
        "",
        "## A. Data Scope",
        "",
        f"1. Candidate-surface rows evaluated: {len(candidate_surface_rows)}.",
        f"2. Selected-action surface rows evaluated: {len(selected_surface_rows)}.",
        f"3. Pareto SCR/disturbance groups evaluated: {len(pareto_conflict_rows)}.",
        "",
        "## B. Direct Answers",
        "",
        "1. Why was this robustness check needed? Step 5E used absolute J/D action-effort limits; because `proxy_D_effort` has base_limit=8.0 and the current D grid stops at 4.0, D was not binding up to gamma_effort=2.0. That made the effort-safety interpretation depend too much on J.",
        f"2. Does the normalized effort definition make D effort binding? {d_binding_statement}: D enters `normalized_control_effort` directly. Candidate rows where D position alone exceeded the active limit: {d_visibility['d_position_above_limit_count']}; unsafe rows where J position was within the limit but D pushed the mean effort over the limit: {d_visibility['d_driven_unsafe_count']}.",
        f"3. Does lower normalized effort still worsen RoCoF? {conflict_statement}; corr(normalized effort, RoCoF)={_format_number(effort_rocof_corr)}, corr(normalized effort, score)={_format_number(effort_score_corr)}.",
        f"4. Do all SCR/disturbance groups still show Pareto conflict? {'Yes' if all_groups_conflict else 'No'}: {len(conflict_rows)}/{len(pareto_conflict_rows)} groups are flagged.",
        f"5. Does the Step 5E conclusion hold under normalized effort reserve? {'Yes' if not conclusion_changes else 'No'}; Step 5E conflict flags match the normalized-effort conflict flags for every group: {_yes_no(all(_as_bool(row.get('conflict_flag_matches_step5e')) for row in pareto_conflict_rows))}.",
        f"6. Does this strengthen the final paper claim? {final_claim_statement}",
        f"7. Is further model/selector complexity needed now? {next_step_statement}",
        "",
        "## C. Normalized Effort Axis",
        "",
        *normalized_effort_lines,
        "",
        "## D. Joint Safety Axis",
        "",
        *joint_lines,
        "",
        "## E. Claim Boundary",
        "",
        "This is a proxy effort-reserve robustness check over a finite candidate grid. It is not a hardware limit, not a grid-code safety claim, and not validation of a real online controller.",
    ]
    return "\n".join(lines) + "\n"


def render_effort_reserve_doc_markdown(
    *,
    source_manifest_rows: Sequence[Mapping[str, Any]],
    key_findings_markdown: str,
) -> str:
    """Render paper-side Step 5F documentation."""

    source_lines = [
        "- "
        f"`{row.get('source_file')}`: role={row.get('source_role')}, "
        f"rows={row.get('row_count')}, compatible={_yes_no(_as_bool(row.get('compatible')))}."
        for row in source_manifest_rows
    ]
    answer_lines: list[str] = []
    in_answers = False
    for line in key_findings_markdown.splitlines():
        if line == "## B. Direct Answers":
            in_answers = True
            continue
        if in_answers and line.startswith("## "):
            break
        if in_answers and line:
            answer_lines.append(line)

    lines = [
        "# Effort Reserve Robustness",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "## Why Step 5F Was Needed",
        "",
        "Step 5E decomposed scalar gamma into dynamic safety and action-effort safety. It found a conflict between lower action effort and RoCoF-driven dynamic safety, but the absolute action-effort definition had a weakness: the D effort proxy used base_limit=8.0 while the current D candidate grid only reaches D=4.0. Therefore D effort did not become restrictive for gamma_effort up to 2.0.",
        "",
        "The reality test is whether the conflict remains when effort reserve is defined on the finite candidate grid in a way that is sensitive to both J and D.",
        "",
        "## Normalized Effort Reserve Definition",
        "",
        "The candidate-grid bounds are inferred from `closed_loop_jd_sweep_summary.csv`:",
        "",
        "```text",
        "normalized_J_position = (J - J_min) / (J_max - J_min)",
        "normalized_D_position = (D - D_min) / (D_max - D_min)",
        "normalized_control_effort = mean(normalized_J_position, normalized_D_position)",
        "normalized_effort_limit(gamma_effort) = 1 / gamma_effort",
        "normalized_effort_safe = normalized_control_effort <= normalized_effort_limit",
        "```",
        "",
        "This is a proxy reserve definition, not a hardware current, thermal, voltage, or grid-code limit.",
        "",
        "## Data Source",
        "",
        *source_lines,
        "",
        "This step does not run simulations. It reuses existing reduced-order CSV outputs only.",
        "",
        "## Analysis Logic",
        "",
        "- Candidate rows from `closed_loop_jd_sweep_summary.csv` are expanded over gamma_dynamic x gamma_effort.",
        "- Dynamic constraints reuse the Step 5E dynamic proxy constraints from `safety.py`.",
        "- Action effort is reevaluated using the normalized grid effort reserve definition.",
        "- Selected Step 5C actions are mapped back to the existing closed-loop J/D sweep by exact SCR, disturbance, J, and D.",
        "- Pareto conflict is checked over performance score, RoCoF, and normalized control effort.",
        "- Step 5F ratios and conflict flags are compared against the Step 5E absolute-effort result tables.",
        "",
        "## Key Interpretation",
        "",
        *answer_lines,
        "",
        "## Limitations",
        "",
        "- The normalized effort reserve is grid-relative; changing the candidate grid changes the scale.",
        "- The analysis is retrospective and uses already-computed reduced-order simulations.",
        "- It does not model converter current, DC-link, thermal, switching, or protection limits.",
        "- It does not validate a real controller or online safety-aware controller behavior.",
        "- It does not prove grid-code compliance or formal safety guarantees.",
        "",
        "## What This Can Claim",
        "",
        "- It tests whether the Step 5E effort/RoCoF conflict is robust to an effort definition that includes both J and D grid position.",
        "- It quantifies normalized effort reserve satisfaction, joint dynamic-plus-effort satisfaction, and Pareto conflict over the existing candidate grid.",
        "- It can strengthen the paper claim if the conflict remains stable under the normalized definition.",
        "",
        "## What This Cannot Claim",
        "",
        "- It cannot claim hardware-safe converter operation.",
        "- It cannot claim grid-code safety.",
        "- It cannot claim a fully online safety-aware controller has been validated.",
        "- It cannot claim the normalized effort limit is a physical reserve limit.",
        "",
        "## Recommendation For Next Step",
        "",
        "If the effort/RoCoF conflict remains stable, proceed to claim-evidence and figure synthesis. More selector or model complexity is not needed for the current research goal unless the project changes from explanation to controller improvement.",
    ]
    return "\n".join(lines) + "\n"


def normalized_d_visibility_stats(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    """Return counts showing whether D contributes to normalized effort safety."""

    d_position_above_limit_count = 0
    d_driven_unsafe_count = 0
    for row in rows:
        d_position = _optional_float(row.get("normalized_D_position"))
        j_position = _optional_float(row.get("normalized_J_position"))
        limit = _optional_float(row.get("normalized_effort_limit"))
        if d_position is None or j_position is None or limit is None:
            continue
        unsafe = not _as_bool(row.get("normalized_effort_safe"))
        if d_position > limit + FLOAT_TOL:
            d_position_above_limit_count += 1
        if unsafe and j_position <= limit + FLOAT_TOL and d_position > limit + FLOAT_TOL:
            d_driven_unsafe_count += 1
    return {
        "d_position_above_limit_count": d_position_above_limit_count,
        "d_driven_unsafe_count": d_driven_unsafe_count,
    }


def candidate_surface_rows_at_base(
    rows: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    """Filter candidate surface to gamma_dynamic=gamma_effort=1."""

    return [
        row
        for row in rows
        if _same_float(row.get("gamma_dynamic"), 1.0)
        and _same_float(row.get("gamma_effort"), 1.0)
    ]


def gamma_axis_summary_lines(
    rows: Sequence[Mapping[str, Any]],
    *,
    axis: str,
    metric: str,
) -> list[str]:
    """Summarize one gamma axis by averaging over the other gamma dimension."""

    grouped: dict[float, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[_key_float(row.get(axis))].append(row)
    lines = []
    for gamma in sorted(grouped):
        value = _mean_column(grouped[gamma], metric)
        lines.append(f"- {axis}={_format_number(gamma)}: mean_{metric}={_format_number(value)}.")
    return lines or [f"- {axis}: not assessable."]


def _severity_sum(left: Any, right: Any) -> float:
    left_value = _optional_float(left)
    right_value = _optional_float(right)
    left_value = 0.0 if left_value is None else left_value
    right_value = 0.0 if right_value is None else right_value
    if math.isinf(left_value) or math.isinf(right_value):
        return math.inf
    return left_value + right_value


def _difference(left: float | None, right: float | None) -> float:
    if left is None or right is None:
        return math.nan
    return left - right


def _mean_column(rows: Sequence[Mapping[str, Any]], column: str) -> float:
    return _mean(_numeric_values(rows, column))


def _numeric_values(rows: Sequence[Mapping[str, Any]], column: str) -> list[float]:
    values = []
    for row in rows:
        value = _optional_float(row.get(column))
        if value is not None:
            values.append(value)
    return values


def _mean(values: Sequence[float]) -> float:
    if not values:
        return math.nan
    if any(math.isinf(value) for value in values):
        return math.inf
    return sum(values) / len(values)


def _bool_ratio(rows: Sequence[Mapping[str, Any]], column: str) -> float:
    if not rows:
        return math.nan
    values = [_as_bool(row.get(column)) for row in rows]
    return sum(1 for value in values if value) / len(values)


def _required_float(value: Any, name: str) -> float:
    parsed = _optional_float(value)
    if parsed is None:
        raise ValueError(f"{name} must be numeric; got {value!r}.")
    return parsed


def _optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        text = str(value).strip()
        if not text:
            return None
        if text.lower() == "inf":
            return math.inf
        if text.lower() == "-inf":
            return -math.inf
        try:
            number = float(text)
        except ValueError:
            return None
    if math.isnan(number):
        return None
    return number


def _key_float(value: Any) -> float:
    return round(_required_float(value, "key value"), 12)


def _same_float(left: Any, right: Any, *, tol: float = 1.0e-9) -> bool:
    left_value = _optional_float(left)
    right_value = _optional_float(right)
    if left_value is None or right_value is None:
        return False
    return abs(left_value - right_value) <= tol


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _blank(value: Any) -> bool:
    return value is None or str(value).strip() == ""


def _ordered(row: Mapping[str, Any], columns: Sequence[str]) -> dict[str, Any]:
    return {column: row.get(column, "") for column in columns}


def _sort_tuple(values: Sequence[Any]) -> tuple[Any, ...]:
    output = []
    for value in values:
        parsed = _optional_float(value)
        output.append((0, parsed) if parsed is not None else (1, str(value)))
    return tuple(output)


def _display_path(path: Path | str) -> str:
    path_obj = Path(path)
    try:
        return path_obj.resolve().relative_to(REPO_DIR.resolve()).as_posix()
    except ValueError:
        return path_obj.as_posix()


def _format_number(value: Any) -> str:
    parsed = _optional_float(value)
    if parsed is None:
        return str(value)
    if math.isinf(parsed):
        return "inf" if parsed > 0 else "-inf"
    return f"{parsed:g}"


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


__all__ = [
    "CANDIDATE_SURFACE_COLUMNS",
    "COMPARISON_WITH_STEP5E_COLUMNS",
    "DEFAULT_CANDIDATE_SURFACE_CSV",
    "DEFAULT_COMPARISON_WITH_STEP5E_CSV",
    "DEFAULT_DEFINITION_TABLE_CSV",
    "DEFAULT_DOC_MD",
    "DEFAULT_GAMMA_DYNAMIC_VALUES",
    "DEFAULT_GAMMA_EFFORT_VALUES",
    "DEFAULT_KEY_FINDINGS_MD",
    "DEFAULT_PARETO_CONFLICT_SUMMARY_CSV",
    "DEFAULT_SELECTED_ACTION_SURFACE_CSV",
    "DEFAULT_SOURCE_MANIFEST_CSV",
    "DEFAULT_SUMMARY_BY_GAMMA_DYNAMIC_EFFORT_CSV",
    "DEFAULT_SUMMARY_BY_SELECTOR_GAMMA_DYNAMIC_EFFORT_CSV",
    "DEFINITION_TABLE_COLUMNS",
    "EffortReserveRobustnessConfig",
    "EffortReserveRobustnessResult",
    "PARETO_CONFLICT_COLUMNS",
    "SELECTED_ACTION_SURFACE_COLUMNS",
    "SUMMARY_BY_GAMMA_DYNAMIC_EFFORT_COLUMNS",
    "SUMMARY_BY_SELECTOR_GAMMA_DYNAMIC_EFFORT_COLUMNS",
    "build_comparison_with_step5e",
    "build_effort_definition_table",
    "build_effort_reserve_candidate_surface",
    "build_effort_reserve_pareto_conflict_summary",
    "build_effort_reserve_selected_action_surface",
    "evaluate_dynamic_safety",
    "evaluate_normalized_effort_reserve",
    "normalized_effort_fields",
    "normalized_effort_limit",
    "run_effort_reserve_robustness",
    "summarize_effort_reserve_rows",
]
