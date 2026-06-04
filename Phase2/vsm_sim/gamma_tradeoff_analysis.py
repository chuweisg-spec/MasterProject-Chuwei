"""Materialize Step 5D gamma-sensitive trade-off analysis.

This module joins Step 5C gamma-sensitive selected J,D actions to existing
closed-loop J/D sweep metrics, then re-evaluates proxy safety constraints and
builds gamma-model ablations. It does not call MATLAB/Simulink and does not
change controller behavior.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .safety import (
    AggregateSafetyEvaluation,
    ConstraintEvaluation,
    SafetyConstraint,
    evaluate_safety,
    example_proxy_safety_constraints,
    validate_safety_factor,
)


PHASE2_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PHASE2_DIR.parent
SUMMARY_DIR = PHASE2_DIR / "results" / "summary"

DEFAULT_SCHEDULES_CSV = SUMMARY_DIR / "gamma_sensitive_schedules.csv"
DEFAULT_CANDIDATES_CSV = SUMMARY_DIR / "gamma_sensitive_schedule_candidates.csv"
DEFAULT_ACTION_SENSITIVITY_INPUT_CSV = (
    SUMMARY_DIR / "gamma_sensitive_action_sensitivity_summary.csv"
)
DEFAULT_CLOSED_LOOP_JD_SWEEP_SUMMARY_CSV = (
    SUMMARY_DIR / "closed_loop_jd_sweep_summary.csv"
)

DEFAULT_SOURCE_MANIFEST_CSV = SUMMARY_DIR / "gamma_tradeoff_source_manifest.csv"
DEFAULT_EVALUATED_RESULTS_CSV = (
    SUMMARY_DIR / "gamma_tradeoff_evaluated_results.csv"
)
DEFAULT_CONSTRAINT_DETAILS_CSV = (
    SUMMARY_DIR / "gamma_tradeoff_constraint_details.csv"
)
DEFAULT_ABLATION_RESULTS_CSV = SUMMARY_DIR / "gamma_tradeoff_ablation_results.csv"
DEFAULT_SUMMARY_BY_SELECTOR_GAMMA_CSV = (
    SUMMARY_DIR / "gamma_tradeoff_summary_by_selector_gamma.csv"
)
DEFAULT_SUMMARY_BY_SELECTOR_GAMMA_ABLATION_CSV = (
    SUMMARY_DIR / "gamma_tradeoff_summary_by_selector_gamma_ablation.csv"
)
DEFAULT_SUMMARY_BY_SCR_GAMMA_ABLATION_CSV = (
    SUMMARY_DIR / "gamma_tradeoff_summary_by_scr_gamma_ablation.csv"
)
DEFAULT_SUMMARY_BY_DISTURBANCE_GAMMA_ABLATION_CSV = (
    SUMMARY_DIR / "gamma_tradeoff_summary_by_disturbance_gamma_ablation.csv"
)
DEFAULT_PAIRWISE_VS_GAMMA1_CSV = (
    SUMMARY_DIR / "gamma_tradeoff_pairwise_vs_gamma1.csv"
)
DEFAULT_ACTION_SENSITIVITY_SUMMARY_CSV = (
    SUMMARY_DIR / "gamma_tradeoff_action_sensitivity_summary.csv"
)
DEFAULT_SELECTOR_COMPARISON_CSV = (
    SUMMARY_DIR / "gamma_tradeoff_selector_comparison.csv"
)
DEFAULT_KEY_FINDINGS_MD = SUMMARY_DIR / "gamma_tradeoff_key_findings.md"
DEFAULT_ABLATION_DOC_MD = REPO_DIR / "paper" / "safety" / "gamma_tradeoff_ablation.md"

DEFAULT_GAMMAS: tuple[float, ...] = (1.0, 1.1, 1.25, 1.5, 2.0)
GAMMA_RISK_EFFORT_LINEAR = "gamma_risk_effort_linear"
GAMMA_EFFORT_BUDGET = "gamma_effort_budget"
GAMMA_PARETO_PREFERENCE = "gamma_pareto_preference"
DEFAULT_SELECTOR_TYPES: tuple[str, ...] = (
    GAMMA_RISK_EFFORT_LINEAR,
    GAMMA_EFFORT_BUDGET,
    GAMMA_PARETO_PREFERENCE,
)

CONSTRAINT_ONLY = "constraint_only"
POLICY_ONLY = "policy_only"
COUPLED_GAMMA = "coupled_gamma"
ABLATION_MODES: tuple[str, ...] = (CONSTRAINT_ONLY, POLICY_ONLY, COUPLED_GAMMA)

PERFORMANCE_SCORE_COLUMNS: tuple[str, ...] = (
    "score",
    "performance_score",
    "objective_score",
)

REQUIRED_SCHEDULE_COLUMNS: frozenset[str] = frozenset(
    {
        "SCR",
        "disturbance_mag",
        "gamma",
        "selector_type",
        "selected_J",
        "selected_D",
        "selected_performance_score",
        "selected_overall_safe",
        "selected_violation_count",
        "selected_total_violation_severity",
        "selected_worst_violation_name",
        "normalized_performance_score",
        "normalized_safety_risk",
        "normalized_control_effort",
        "selection_score",
    }
)
OPTIONAL_SCHEDULE_COLUMNS: tuple[str, ...] = ("fallback_used", "fallback_reason")
REQUIRED_SWEEP_COLUMNS: frozenset[str] = frozenset(
    {
        "SCR",
        "disturbance_mag",
        "J",
        "D",
        "rocof_abs_max",
        "nadir",
        "settling_time_freq",
        "max_voltage_dev",
        "status",
    }
)
OPTIONAL_DYNAMIC_METRIC_COLUMNS: tuple[str, ...] = (
    "nadir_deviation",
    "freq_peak",
    "settling_time_voltage",
    "steady_state_error_freq",
    "steady_state_error_voltage",
    "raw_json_path",
    "case_id",
)
DYNAMIC_METRIC_COLUMNS: tuple[str, ...] = (
    "performance_score",
    "rocof_abs_max",
    "nadir",
    "nadir_deviation",
    "freq_peak",
    "settling_time_freq",
    "settling_time_voltage",
    "max_voltage_dev",
    "steady_state_error_freq",
    "steady_state_error_voltage",
)
DYNAMIC_RESPONSE_COMPARISON_COLUMNS: tuple[str, ...] = (
    "performance_score",
    "rocof_abs_max",
    "nadir_deviation",
    "settling_time_freq",
    "max_voltage_dev",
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

EVALUATED_RESULT_COLUMNS: tuple[str, ...] = (
    "row_id",
    "selector_type",
    "SCR",
    "disturbance_mag",
    "gamma",
    "selected_J",
    "selected_D",
    "selected_action_tuple",
    "performance_score",
    "rocof_abs_max",
    "nadir",
    "nadir_deviation",
    "freq_peak",
    "settling_time_freq",
    "settling_time_voltage",
    "max_voltage_dev",
    "steady_state_error_freq",
    "steady_state_error_voltage",
    "evaluated_overall_safe",
    "evaluated_violation_count",
    "evaluated_total_violation_severity",
    "evaluated_worst_violation_name",
    "evaluated_worst_violation_severity",
    "enabled_constraint_count",
    "normalized_J_position",
    "normalized_D_position",
    "normalized_control_effort",
    "J_effort_proxy",
    "D_effort_proxy",
    "action_changed_vs_gamma_1",
    "same_action_as_gamma_1",
    "dynamic_response_can_differ_vs_gamma_1",
    "dynamic_response_changed_vs_gamma_1",
    "fallback_used",
    "fallback_reason",
    "dynamic_metrics_found",
    "missing_dynamic_metrics_reason",
    "dynamic_result_id",
    "status",
    "raw_json_path",
)

CONSTRAINT_DETAIL_COLUMNS: tuple[str, ...] = (
    "row_id",
    "selector_type",
    "SCR",
    "disturbance_mag",
    "gamma",
    "selected_J",
    "selected_D",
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

ABLATION_RESULT_COLUMNS: tuple[str, ...] = (
    "selector_type",
    "SCR",
    "disturbance_mag",
    "gamma",
    "policy_gamma",
    "evaluation_gamma",
    "ablation_mode",
    "selected_J",
    "selected_D",
    "selected_action_tuple",
    "performance_score",
    "rocof_abs_max",
    "nadir",
    "nadir_deviation",
    "freq_peak",
    "settling_time_freq",
    "settling_time_voltage",
    "max_voltage_dev",
    "steady_state_error_freq",
    "steady_state_error_voltage",
    "evaluated_overall_safe",
    "evaluated_violation_count",
    "evaluated_total_violation_severity",
    "evaluated_worst_violation_name",
    "evaluated_worst_violation_severity",
    "enabled_constraint_count",
    "normalized_J_position",
    "normalized_D_position",
    "normalized_control_effort",
    "J_effort_proxy",
    "D_effort_proxy",
    "action_changed_vs_gamma_1",
    "dynamic_response_can_differ_vs_gamma_1",
    "dynamic_response_changed_vs_gamma_1",
    "fallback_used",
    "fallback_reason",
    "dynamic_metrics_found",
    "missing_dynamic_metrics_reason",
    "dynamic_result_id",
    "status",
    "raw_json_path",
)

TRADEOFF_METRIC_COLUMNS: tuple[str, ...] = (
    "row_count",
    "mean_performance_score",
    "mean_rocof_abs_max",
    "mean_nadir_deviation",
    "mean_settling_time_freq",
    "mean_max_voltage_dev",
    "safe_case_ratio",
    "violation_rate",
    "mean_violation_count",
    "mean_total_violation_severity",
    "max_total_violation_severity",
    "mean_selected_J",
    "mean_selected_D",
    "mean_normalized_control_effort",
    "action_change_rate_vs_gamma_1",
    "dynamic_response_change_rate_vs_gamma_1",
    "fallback_rate",
)
SUMMARY_BY_SELECTOR_GAMMA_COLUMNS: tuple[str, ...] = (
    "selector_type",
    "gamma",
    *TRADEOFF_METRIC_COLUMNS,
)
SUMMARY_BY_SELECTOR_GAMMA_ABLATION_COLUMNS: tuple[str, ...] = (
    "selector_type",
    "gamma",
    "ablation_mode",
    *TRADEOFF_METRIC_COLUMNS,
)
SUMMARY_BY_SCR_GAMMA_ABLATION_COLUMNS: tuple[str, ...] = (
    "SCR",
    "gamma",
    "ablation_mode",
    *TRADEOFF_METRIC_COLUMNS,
)
SUMMARY_BY_DISTURBANCE_GAMMA_ABLATION_COLUMNS: tuple[str, ...] = (
    "disturbance_mag",
    "gamma",
    "ablation_mode",
    *TRADEOFF_METRIC_COLUMNS,
)

PAIRWISE_COLUMNS: tuple[str, ...] = (
    "selector_type",
    "SCR",
    "disturbance_mag",
    "gamma",
    "ablation_mode",
    "baseline_gamma",
    "delta_performance_score",
    "delta_rocof_abs_max",
    "delta_nadir_deviation",
    "delta_settling_time_freq",
    "delta_max_voltage_dev",
    "delta_total_violation_severity",
    "delta_normalized_control_effort",
    "action_changed",
    "safe_status_changed",
    "dynamic_response_changed",
)

ACTION_SENSITIVITY_COLUMNS: tuple[str, ...] = (
    "summary_scope",
    "selector_type",
    "SCR",
    "disturbance_mag",
    "gamma_count",
    "unique_selected_actions",
    "gamma_changed_action",
    "unique_dynamic_responses",
    "dynamic_response_can_differ_across_gamma",
    "first_gamma_action",
    "last_gamma_action",
    "action_changing_groups",
    "dynamic_response_changing_groups",
    "total_groups",
    "action_changing_group_ratio",
    "dynamic_response_changing_group_ratio",
    "notes",
)

SELECTOR_COMPARISON_COLUMNS: tuple[str, ...] = (
    "selector_type",
    "gamma",
    "mean_performance_score",
    "mean_total_violation_severity",
    "safe_case_ratio",
    "mean_normalized_control_effort",
    "action_change_rate_vs_gamma_1",
    "risk_effort_and_pareto_identical_actions_this_gamma",
    "risk_effort_and_pareto_identical_actions_all_groups",
    "effort_budget_more_conservative_than_smoothers",
    "effort_budget_performance_cost_vs_smoothers",
    "effort_budget_safety_ratio_advantage_vs_smoothers",
    "effort_budget_overly_conservative_flag",
    "comparison_note",
)


@dataclass(frozen=True)
class GammaTradeoffAnalysisConfig:
    """Input and output paths for Step 5D gamma trade-off analysis."""

    schedules_csv: Path | str = DEFAULT_SCHEDULES_CSV
    candidates_csv: Path | str = DEFAULT_CANDIDATES_CSV
    action_sensitivity_input_csv: Path | str = DEFAULT_ACTION_SENSITIVITY_INPUT_CSV
    closed_loop_jd_sweep_summary_csv: Path | str = (
        DEFAULT_CLOSED_LOOP_JD_SWEEP_SUMMARY_CSV
    )
    gammas: tuple[float, ...] = DEFAULT_GAMMAS
    selector_types: tuple[str, ...] = DEFAULT_SELECTOR_TYPES
    source_manifest_csv: Path | str = DEFAULT_SOURCE_MANIFEST_CSV
    evaluated_results_csv: Path | str = DEFAULT_EVALUATED_RESULTS_CSV
    constraint_details_csv: Path | str = DEFAULT_CONSTRAINT_DETAILS_CSV
    ablation_results_csv: Path | str = DEFAULT_ABLATION_RESULTS_CSV
    summary_by_selector_gamma_csv: Path | str = DEFAULT_SUMMARY_BY_SELECTOR_GAMMA_CSV
    summary_by_selector_gamma_ablation_csv: Path | str = (
        DEFAULT_SUMMARY_BY_SELECTOR_GAMMA_ABLATION_CSV
    )
    summary_by_scr_gamma_ablation_csv: Path | str = (
        DEFAULT_SUMMARY_BY_SCR_GAMMA_ABLATION_CSV
    )
    summary_by_disturbance_gamma_ablation_csv: Path | str = (
        DEFAULT_SUMMARY_BY_DISTURBANCE_GAMMA_ABLATION_CSV
    )
    pairwise_vs_gamma1_csv: Path | str = DEFAULT_PAIRWISE_VS_GAMMA1_CSV
    action_sensitivity_summary_csv: Path | str = (
        DEFAULT_ACTION_SENSITIVITY_SUMMARY_CSV
    )
    selector_comparison_csv: Path | str = DEFAULT_SELECTOR_COMPARISON_CSV
    key_findings_md: Path | str = DEFAULT_KEY_FINDINGS_MD
    ablation_doc_md: Path | str = DEFAULT_ABLATION_DOC_MD
    allow_overwrite_result_files: bool = False


@dataclass(frozen=True)
class GammaTradeoffInputTables:
    """Loaded Step 5D input rows and source manifest records."""

    schedule_rows: list[dict[str, str]]
    candidate_rows: list[dict[str, str]]
    prior_action_sensitivity_rows: list[dict[str, str]]
    sweep_rows: list[dict[str, str]]
    source_manifest_rows: list[dict[str, Any]]
    score_column: str


@dataclass(frozen=True)
class GammaTradeoffAnalysisResult:
    """In-memory Step 5D outputs."""

    source_manifest_rows: list[dict[str, Any]]
    evaluated_result_rows: list[dict[str, Any]]
    constraint_detail_rows: list[dict[str, Any]]
    ablation_result_rows: list[dict[str, Any]]
    summary_by_selector_gamma_rows: list[dict[str, Any]]
    summary_by_selector_gamma_ablation_rows: list[dict[str, Any]]
    summary_by_scr_gamma_ablation_rows: list[dict[str, Any]]
    summary_by_disturbance_gamma_ablation_rows: list[dict[str, Any]]
    pairwise_vs_gamma1_rows: list[dict[str, Any]]
    action_sensitivity_rows: list[dict[str, Any]]
    selector_comparison_rows: list[dict[str, Any]]
    key_findings_markdown: str
    ablation_doc_markdown: str


def run_gamma_tradeoff_analysis(
    config: GammaTradeoffAnalysisConfig | None = None,
) -> GammaTradeoffAnalysisResult:
    """Run Step 5D materialization, ablation, summaries, and artifact writes."""

    cfg = config or GammaTradeoffAnalysisConfig()
    result_paths = (
        cfg.source_manifest_csv,
        cfg.evaluated_results_csv,
        cfg.constraint_details_csv,
        cfg.ablation_results_csv,
        cfg.summary_by_selector_gamma_csv,
        cfg.summary_by_selector_gamma_ablation_csv,
        cfg.summary_by_scr_gamma_ablation_csv,
        cfg.summary_by_disturbance_gamma_ablation_csv,
        cfg.pairwise_vs_gamma1_csv,
        cfg.action_sensitivity_summary_csv,
        cfg.selector_comparison_csv,
        cfg.key_findings_md,
    )
    if not cfg.allow_overwrite_result_files:
        existing = [Path(path) for path in result_paths if Path(path).exists()]
        if existing:
            names = ", ".join(_display_path(path) for path in existing)
            raise FileExistsError(
                "Refusing to overwrite existing Step 5D result files: " + names
            )

    inputs = load_gamma_tradeoff_input_tables(cfg)
    evaluated_rows, constraint_rows = materialize_gamma_tradeoff_rows(
        schedule_rows=inputs.schedule_rows,
        sweep_rows=inputs.sweep_rows,
        score_column=inputs.score_column,
    )
    ablation_rows = build_gamma_tradeoff_ablation_results(
        schedule_rows=inputs.schedule_rows,
        sweep_rows=inputs.sweep_rows,
        score_column=inputs.score_column,
    )
    pairwise_rows = build_pairwise_vs_gamma1(ablation_rows)
    summary_by_selector_gamma = summarize_tradeoff_rows(
        evaluated_rows,
        group_columns=("selector_type", "gamma"),
        output_columns=SUMMARY_BY_SELECTOR_GAMMA_COLUMNS,
    )
    summary_by_selector_gamma_ablation = summarize_tradeoff_rows(
        ablation_rows,
        group_columns=("selector_type", "gamma", "ablation_mode"),
        output_columns=SUMMARY_BY_SELECTOR_GAMMA_ABLATION_COLUMNS,
    )
    summary_by_scr_gamma_ablation = summarize_tradeoff_rows(
        ablation_rows,
        group_columns=("SCR", "gamma", "ablation_mode"),
        output_columns=SUMMARY_BY_SCR_GAMMA_ABLATION_COLUMNS,
    )
    summary_by_disturbance_gamma_ablation = summarize_tradeoff_rows(
        ablation_rows,
        group_columns=("disturbance_mag", "gamma", "ablation_mode"),
        output_columns=SUMMARY_BY_DISTURBANCE_GAMMA_ABLATION_COLUMNS,
    )
    action_sensitivity = build_action_sensitivity_summary(evaluated_rows)
    selector_comparison = build_selector_comparison(
        evaluated_rows,
        summary_by_selector_gamma,
    )
    key_findings = render_key_findings_markdown(
        evaluated_rows=evaluated_rows,
        ablation_rows=ablation_rows,
        pairwise_rows=pairwise_rows,
        summary_by_selector_gamma=summary_by_selector_gamma,
        summary_by_selector_gamma_ablation=summary_by_selector_gamma_ablation,
        action_sensitivity_rows=action_sensitivity,
        selector_comparison_rows=selector_comparison,
    )
    ablation_doc = render_gamma_tradeoff_ablation_doc_markdown(
        source_manifest_rows=inputs.source_manifest_rows,
    )

    write_csv(cfg.source_manifest_csv, SOURCE_MANIFEST_COLUMNS, inputs.source_manifest_rows)
    write_csv(cfg.evaluated_results_csv, EVALUATED_RESULT_COLUMNS, evaluated_rows)
    write_csv(cfg.constraint_details_csv, CONSTRAINT_DETAIL_COLUMNS, constraint_rows)
    write_csv(cfg.ablation_results_csv, ABLATION_RESULT_COLUMNS, ablation_rows)
    write_csv(
        cfg.summary_by_selector_gamma_csv,
        SUMMARY_BY_SELECTOR_GAMMA_COLUMNS,
        summary_by_selector_gamma,
    )
    write_csv(
        cfg.summary_by_selector_gamma_ablation_csv,
        SUMMARY_BY_SELECTOR_GAMMA_ABLATION_COLUMNS,
        summary_by_selector_gamma_ablation,
    )
    write_csv(
        cfg.summary_by_scr_gamma_ablation_csv,
        SUMMARY_BY_SCR_GAMMA_ABLATION_COLUMNS,
        summary_by_scr_gamma_ablation,
    )
    write_csv(
        cfg.summary_by_disturbance_gamma_ablation_csv,
        SUMMARY_BY_DISTURBANCE_GAMMA_ABLATION_COLUMNS,
        summary_by_disturbance_gamma_ablation,
    )
    write_csv(cfg.pairwise_vs_gamma1_csv, PAIRWISE_COLUMNS, pairwise_rows)
    write_csv(
        cfg.action_sensitivity_summary_csv,
        ACTION_SENSITIVITY_COLUMNS,
        action_sensitivity,
    )
    write_csv(
        cfg.selector_comparison_csv,
        SELECTOR_COMPARISON_COLUMNS,
        selector_comparison,
    )
    write_text(cfg.key_findings_md, key_findings)
    write_text(cfg.ablation_doc_md, ablation_doc)

    return GammaTradeoffAnalysisResult(
        source_manifest_rows=inputs.source_manifest_rows,
        evaluated_result_rows=evaluated_rows,
        constraint_detail_rows=constraint_rows,
        ablation_result_rows=ablation_rows,
        summary_by_selector_gamma_rows=summary_by_selector_gamma,
        summary_by_selector_gamma_ablation_rows=summary_by_selector_gamma_ablation,
        summary_by_scr_gamma_ablation_rows=summary_by_scr_gamma_ablation,
        summary_by_disturbance_gamma_ablation_rows=(
            summary_by_disturbance_gamma_ablation
        ),
        pairwise_vs_gamma1_rows=pairwise_rows,
        action_sensitivity_rows=action_sensitivity,
        selector_comparison_rows=selector_comparison,
        key_findings_markdown=key_findings,
        ablation_doc_markdown=ablation_doc,
    )


def load_gamma_tradeoff_input_tables(
    config: GammaTradeoffAnalysisConfig,
) -> GammaTradeoffInputTables:
    """Load Step 5C schedules and existing closed-loop sweep metrics."""

    schedule_rows, schedule_columns = read_csv_rows(config.schedules_csv)
    candidate_rows, candidate_columns = read_csv_rows(config.candidates_csv)
    action_rows, action_columns = read_csv_rows(config.action_sensitivity_input_csv)
    sweep_rows, sweep_columns = read_csv_rows(config.closed_loop_jd_sweep_summary_csv)
    score_column = find_score_column(sweep_columns)

    sources = [
        (
            config.schedules_csv,
            "step5c_selected_gamma_sensitive_schedules",
            schedule_rows,
            schedule_columns,
            REQUIRED_SCHEDULE_COLUMNS,
            "",
        ),
        (
            config.candidates_csv,
            "step5c_gamma_sensitive_schedule_candidates",
            candidate_rows,
            candidate_columns,
            frozenset(),
            "",
        ),
        (
            config.action_sensitivity_input_csv,
            "step5c_action_sensitivity_summary",
            action_rows,
            action_columns,
            frozenset(),
            "",
        ),
        (
            config.closed_loop_jd_sweep_summary_csv,
            "existing_reduced_order_closed_loop_sweep_metrics",
            sweep_rows,
            sweep_columns,
            REQUIRED_SWEEP_COLUMNS,
            score_column,
        ),
    ]

    manifest_rows: list[dict[str, Any]] = []
    missing_messages: list[str] = []
    for path, role, rows, columns, required, source_score_column in sources:
        missing = sorted(required - set(columns))
        if role == "existing_reduced_order_closed_loop_sweep_metrics":
            if not source_score_column:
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
            "Step 5D input files are missing required columns: "
            + "; ".join(missing_messages)
        )

    validate_schedule_domain(
        schedule_rows,
        gammas=config.gammas,
        selector_types=config.selector_types,
    )

    return GammaTradeoffInputTables(
        schedule_rows=schedule_rows,
        candidate_rows=candidate_rows,
        prior_action_sensitivity_rows=action_rows,
        sweep_rows=sweep_rows,
        source_manifest_rows=manifest_rows,
        score_column=score_column,
    )


def find_score_column(columns: Sequence[str]) -> str:
    """Return the first supported performance score column."""

    for column in PERFORMANCE_SCORE_COLUMNS:
        if column in columns:
            return column
    return ""


def validate_schedule_domain(
    schedule_rows: Sequence[Mapping[str, Any]],
    *,
    gammas: Sequence[float],
    selector_types: Sequence[str],
) -> None:
    """Validate that the schedule uses the configured Step 5C domain."""

    expected_gammas = {_key_float(gamma) for gamma in gammas}
    expected_selectors = {str(selector) for selector in selector_types}
    observed_gammas = {_key_float(row.get("gamma")) for row in schedule_rows}
    observed_selectors = {str(row.get("selector_type") or "") for row in schedule_rows}
    extra_gammas = observed_gammas - expected_gammas
    missing_gammas = expected_gammas - observed_gammas
    extra_selectors = observed_selectors - expected_selectors
    missing_selectors = expected_selectors - observed_selectors
    messages = []
    if extra_gammas:
        messages.append(
            "unexpected gamma values: "
            + ", ".join(_format_number(value) for value in sorted(extra_gammas))
        )
    if missing_gammas:
        messages.append(
            "missing gamma values: "
            + ", ".join(_format_number(value) for value in sorted(missing_gammas))
        )
    if extra_selectors:
        messages.append("unexpected selector types: " + ", ".join(sorted(extra_selectors)))
    if missing_selectors:
        messages.append("missing selector types: " + ", ".join(sorted(missing_selectors)))
    if messages:
        raise ValueError("Step 5D schedule domain mismatch: " + "; ".join(messages))
    for gamma in observed_gammas:
        validate_safety_factor(gamma)


def materialize_gamma_tradeoff_rows(
    *,
    schedule_rows: Sequence[Mapping[str, Any]],
    sweep_rows: Sequence[Mapping[str, Any]],
    score_column: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Join Step 5C selected actions to dynamic metrics and evaluate safety."""

    score_col = score_column or find_score_column(tuple(sweep_rows[0].keys()))
    if not score_col:
        raise ValueError("Closed-loop sweep rows require a supported score column.")
    dynamic_by_key = dynamic_rows_by_action_key(sweep_rows)
    grid_bounds = infer_candidate_grid_bounds(sweep_rows)
    gamma_1_actions = gamma_one_action_reference(schedule_rows)

    evaluated_rows: list[dict[str, Any]] = []
    constraint_rows: list[dict[str, Any]] = []
    for row_id, schedule in enumerate(schedule_rows):
        row, details = materialize_single_schedule_row(
            row_id=row_id,
            schedule=schedule,
            dynamic_by_key=dynamic_by_key,
            score_column=score_col,
            grid_bounds=grid_bounds,
            gamma_1_actions=gamma_1_actions,
        )
        evaluated_rows.append(row)
        constraint_rows.extend(details)

    attach_dynamic_response_changed_flags(evaluated_rows)
    return evaluated_rows, constraint_rows


def materialize_single_schedule_row(
    *,
    row_id: int,
    schedule: Mapping[str, Any],
    dynamic_by_key: Mapping[tuple[float, float, float, float], Mapping[str, Any]],
    score_column: str,
    grid_bounds: Mapping[str, tuple[float, float]],
    gamma_1_actions: Mapping[tuple[str, float, float], tuple[float, float]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Render one materialized Step 5D evaluated row."""

    selector = str(schedule.get("selector_type") or "")
    scr = _key_float(schedule.get("SCR"))
    disturbance = _key_float(schedule.get("disturbance_mag"))
    gamma = _required_float(schedule.get("gamma"), "gamma")
    selected_j = _required_float(schedule.get("selected_J"), "selected_J")
    selected_d = _required_float(schedule.get("selected_D"), "selected_D")
    reference_action = gamma_1_actions.get((selector, scr, disturbance))
    action_changed, same_action = compare_action_to_reference(
        selected_j,
        selected_d,
        reference_action,
    )
    dynamic_row = dynamic_by_key.get((scr, disturbance, selected_j, selected_d))
    if dynamic_row is None:
        reason = (
            "No exact dynamic result for SCR="
            f"{_format_number(scr)}, disturbance_mag={_format_number(disturbance)}, "
            f"J={_format_number(selected_j)}, D={_format_number(selected_d)}."
        )
        row = missing_dynamic_evaluated_row(
            row_id=row_id,
            selector=selector,
            scr=scr,
            disturbance=disturbance,
            gamma=gamma,
            selected_j=selected_j,
            selected_d=selected_d,
            action_changed=action_changed,
            same_action=same_action,
            grid_bounds=grid_bounds,
            schedule=schedule,
            reason=reason,
        )
        return row, []

    metrics = metrics_from_dynamic_row(dynamic_row, score_column=score_column)
    action_metadata = {"J": selected_j, "D": selected_d}
    constraints = enabled_proxy_constraints(metrics, action_metadata)
    evaluation = evaluate_safety(
        metrics,
        constraints=constraints,
        gamma=gamma,
        action_metadata=action_metadata,
    )
    row = evaluated_result_row(
        row_id=row_id,
        selector=selector,
        scr=scr,
        disturbance=disturbance,
        gamma=gamma,
        selected_j=selected_j,
        selected_d=selected_d,
        dynamic_row=dynamic_row,
        metrics=metrics,
        evaluation=evaluation,
        action_changed=action_changed,
        same_action=same_action,
        grid_bounds=grid_bounds,
        schedule=schedule,
    )
    details = constraint_detail_rows_for_evaluated_row(
        evaluated_row=row,
        details=evaluation.details,
    )
    return row, details


def dynamic_rows_by_action_key(
    sweep_rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[float, float, float, float], Mapping[str, Any]]:
    """Index closed-loop sweep rows by exact SCR/disturbance/J/D values."""

    output: dict[tuple[float, float, float, float], Mapping[str, Any]] = {}
    for row in sweep_rows:
        key = (
            _key_float(row.get("SCR")),
            _key_float(row.get("disturbance_mag")),
            _key_float(row.get("J")),
            _key_float(row.get("D")),
        )
        if key in output:
            raise ValueError(
                "Duplicate closed-loop sweep dynamic row for key "
                f"{tuple(_format_number(value) for value in key)}."
            )
        output[key] = row
    return output


def metrics_from_dynamic_row(
    dynamic_row: Mapping[str, Any],
    *,
    score_column: str,
) -> dict[str, Any]:
    """Extract dynamic metrics from a closed-loop sweep row."""

    metrics = {
        "performance_score": dynamic_row.get(score_column, ""),
        "rocof_abs_max": dynamic_row.get("rocof_abs_max", ""),
        "nadir": dynamic_row.get("nadir", ""),
        "nadir_deviation": dynamic_row.get("nadir_deviation", ""),
        "freq_peak": dynamic_row.get("freq_peak", ""),
        "settling_time_freq": dynamic_row.get("settling_time_freq", ""),
        "settling_time_voltage": dynamic_row.get("settling_time_voltage", ""),
        "max_voltage_dev": dynamic_row.get("max_voltage_dev", ""),
        "steady_state_error_freq": dynamic_row.get("steady_state_error_freq", ""),
        "steady_state_error_voltage": dynamic_row.get(
            "steady_state_error_voltage",
            "",
        ),
        "status": dynamic_row.get("status", ""),
        "raw_json_path": dynamic_row.get("raw_json_path", ""),
    }
    error = dynamic_row.get("error_message")
    if not _blank(error):
        metrics["error"] = error
    return metrics


def enabled_proxy_constraints(
    metrics: Mapping[str, Any],
    action_metadata: Mapping[str, Any],
    constraints: Sequence[SafetyConstraint] | None = None,
) -> tuple[SafetyConstraint, ...]:
    """Enable only proxy constraints whose metric/action keys are available."""

    observations = dict(metrics)
    observations.update(action_metadata)
    available_keys = {
        key for key, value in observations.items() if key != "error" and not _blank(value)
    }
    return tuple(
        replace(constraint, enabled=constraint.metric_key in available_keys)
        for constraint in tuple(constraints or example_proxy_safety_constraints())
    )


def evaluated_result_row(
    *,
    row_id: int,
    selector: str,
    scr: float,
    disturbance: float,
    gamma: float,
    selected_j: float,
    selected_d: float,
    dynamic_row: Mapping[str, Any],
    metrics: Mapping[str, Any],
    evaluation: AggregateSafetyEvaluation,
    action_changed: bool | str,
    same_action: bool | str,
    grid_bounds: Mapping[str, tuple[float, float]],
    schedule: Mapping[str, Any],
) -> dict[str, Any]:
    """Render one materialized evaluated result row."""

    normalized_j = normalized_position(selected_j, grid_bounds.get("J"))
    normalized_d = normalized_position(selected_d, grid_bounds.get("D"))
    normalized_effort = normalized_control_effort(normalized_j, normalized_d)
    dynamic_id = dynamic_result_id(dynamic_row, selected_j=selected_j, selected_d=selected_d)
    row = {
        "row_id": row_id,
        "selector_type": selector,
        "SCR": scr,
        "disturbance_mag": disturbance,
        "gamma": gamma,
        "selected_J": selected_j,
        "selected_D": selected_d,
        "selected_action_tuple": action_tuple(selected_j, selected_d),
        "performance_score": _optional_float(metrics.get("performance_score")),
        "rocof_abs_max": _optional_float(metrics.get("rocof_abs_max")),
        "nadir": _optional_float(metrics.get("nadir")),
        "nadir_deviation": _optional_float(metrics.get("nadir_deviation")),
        "freq_peak": _optional_float(metrics.get("freq_peak")),
        "settling_time_freq": _optional_float(metrics.get("settling_time_freq")),
        "settling_time_voltage": _optional_float(metrics.get("settling_time_voltage")),
        "max_voltage_dev": _optional_float(metrics.get("max_voltage_dev")),
        "steady_state_error_freq": _optional_float(
            metrics.get("steady_state_error_freq")
        ),
        "steady_state_error_voltage": _optional_float(
            metrics.get("steady_state_error_voltage")
        ),
        "evaluated_overall_safe": evaluation.overall_safe,
        "evaluated_violation_count": evaluation.violation_count,
        "evaluated_total_violation_severity": evaluation.total_violation_severity,
        "evaluated_worst_violation_name": evaluation.worst_violation_name or "",
        "evaluated_worst_violation_severity": evaluation.worst_violation_severity,
        "enabled_constraint_count": evaluation.enabled_constraint_count,
        "normalized_J_position": normalized_j,
        "normalized_D_position": normalized_d,
        "normalized_control_effort": normalized_effort,
        "J_effort_proxy": selected_j,
        "D_effort_proxy": selected_d,
        "action_changed_vs_gamma_1": action_changed,
        "same_action_as_gamma_1": same_action,
        "dynamic_response_can_differ_vs_gamma_1": action_changed,
        "dynamic_response_changed_vs_gamma_1": "",
        "fallback_used": _as_bool(schedule.get("fallback_used")),
        "fallback_reason": schedule.get("fallback_reason", ""),
        "dynamic_metrics_found": True,
        "missing_dynamic_metrics_reason": "",
        "dynamic_result_id": dynamic_id,
        "status": dynamic_row.get("status", ""),
        "raw_json_path": dynamic_row.get("raw_json_path", ""),
    }
    return _ordered(row, EVALUATED_RESULT_COLUMNS)


def missing_dynamic_evaluated_row(
    *,
    row_id: int,
    selector: str,
    scr: float,
    disturbance: float,
    gamma: float,
    selected_j: float,
    selected_d: float,
    action_changed: bool | str,
    same_action: bool | str,
    grid_bounds: Mapping[str, tuple[float, float]],
    schedule: Mapping[str, Any],
    reason: str,
) -> dict[str, Any]:
    """Render a row whose selected action has no reusable dynamic metrics."""

    normalized_j = normalized_position(selected_j, grid_bounds.get("J"))
    normalized_d = normalized_position(selected_d, grid_bounds.get("D"))
    row = {
        "row_id": row_id,
        "selector_type": selector,
        "SCR": scr,
        "disturbance_mag": disturbance,
        "gamma": gamma,
        "selected_J": selected_j,
        "selected_D": selected_d,
        "selected_action_tuple": action_tuple(selected_j, selected_d),
        "evaluated_overall_safe": False,
        "evaluated_violation_count": "",
        "evaluated_total_violation_severity": "",
        "evaluated_worst_violation_name": "missing_dynamic_metrics",
        "evaluated_worst_violation_severity": "",
        "enabled_constraint_count": 0,
        "normalized_J_position": normalized_j,
        "normalized_D_position": normalized_d,
        "normalized_control_effort": normalized_control_effort(
            normalized_j,
            normalized_d,
        ),
        "J_effort_proxy": selected_j,
        "D_effort_proxy": selected_d,
        "action_changed_vs_gamma_1": action_changed,
        "same_action_as_gamma_1": same_action,
        "dynamic_response_can_differ_vs_gamma_1": action_changed,
        "dynamic_response_changed_vs_gamma_1": "",
        "fallback_used": _as_bool(schedule.get("fallback_used")),
        "fallback_reason": schedule.get("fallback_reason", ""),
        "dynamic_metrics_found": False,
        "missing_dynamic_metrics_reason": reason,
        "dynamic_result_id": "",
        "status": "missing_dynamic_metrics",
        "raw_json_path": "",
    }
    return _ordered(row, EVALUATED_RESULT_COLUMNS)


def constraint_detail_rows_for_evaluated_row(
    *,
    evaluated_row: Mapping[str, Any],
    details: Sequence[ConstraintEvaluation],
) -> list[dict[str, Any]]:
    """Render enabled per-constraint details for one evaluated row."""

    rows: list[dict[str, Any]] = []
    for detail in details:
        if not detail.enabled:
            continue
        rows.append(
            _ordered(
                {
                    "row_id": evaluated_row.get("row_id", ""),
                    "selector_type": evaluated_row.get("selector_type", ""),
                    "SCR": evaluated_row.get("SCR", ""),
                    "disturbance_mag": evaluated_row.get("disturbance_mag", ""),
                    "gamma": evaluated_row.get("gamma", ""),
                    "selected_J": evaluated_row.get("selected_J", ""),
                    "selected_D": evaluated_row.get("selected_D", ""),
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
    return rows


def build_gamma_tradeoff_ablation_results(
    *,
    schedule_rows: Sequence[Mapping[str, Any]],
    sweep_rows: Sequence[Mapping[str, Any]],
    score_column: str | None = None,
) -> list[dict[str, Any]]:
    """Build constraint-only, policy-only, and coupled-gamma ablation rows."""

    score_col = score_column or find_score_column(tuple(sweep_rows[0].keys()))
    if not score_col:
        raise ValueError("Closed-loop sweep rows require a supported score column.")
    dynamic_by_key = dynamic_rows_by_action_key(sweep_rows)
    grid_bounds = infer_candidate_grid_bounds(sweep_rows)
    schedule_by_key = schedule_rows_by_policy_key(schedule_rows)

    rows: list[dict[str, Any]] = []
    for schedule in sorted(schedule_rows, key=schedule_sort_key):
        selector = str(schedule.get("selector_type") or "")
        scr = _key_float(schedule.get("SCR"))
        disturbance = _key_float(schedule.get("disturbance_mag"))
        current_gamma = _required_float(schedule.get("gamma"), "gamma")
        baseline = schedule_by_key.get((selector, scr, disturbance, 1.0))
        if baseline is None:
            raise ValueError(
                "Cannot build ablation without gamma=1 reference for "
                f"{selector}, SCR={scr}, disturbance={disturbance}."
            )

        rows.append(
            ablation_row_for_schedule(
                source_schedule=baseline,
                reference_schedule=baseline,
                policy_gamma=1.0,
                evaluation_gamma=current_gamma,
                gamma=current_gamma,
                ablation_mode=CONSTRAINT_ONLY,
                dynamic_by_key=dynamic_by_key,
                score_column=score_col,
                grid_bounds=grid_bounds,
            )
        )
        rows.append(
            ablation_row_for_schedule(
                source_schedule=schedule,
                reference_schedule=baseline,
                policy_gamma=current_gamma,
                evaluation_gamma=1.0,
                gamma=current_gamma,
                ablation_mode=POLICY_ONLY,
                dynamic_by_key=dynamic_by_key,
                score_column=score_col,
                grid_bounds=grid_bounds,
            )
        )
        rows.append(
            ablation_row_for_schedule(
                source_schedule=schedule,
                reference_schedule=baseline,
                policy_gamma=current_gamma,
                evaluation_gamma=current_gamma,
                gamma=current_gamma,
                ablation_mode=COUPLED_GAMMA,
                dynamic_by_key=dynamic_by_key,
                score_column=score_col,
                grid_bounds=grid_bounds,
            )
        )

    attach_dynamic_response_changed_flags(rows)
    return [_ordered(row, ABLATION_RESULT_COLUMNS) for row in rows]


def ablation_row_for_schedule(
    *,
    source_schedule: Mapping[str, Any],
    reference_schedule: Mapping[str, Any],
    policy_gamma: float,
    evaluation_gamma: float,
    gamma: float,
    ablation_mode: str,
    dynamic_by_key: Mapping[tuple[float, float, float, float], Mapping[str, Any]],
    score_column: str,
    grid_bounds: Mapping[str, tuple[float, float]],
) -> dict[str, Any]:
    """Evaluate one selected action under a policy/evaluation gamma split."""

    selector = str(source_schedule.get("selector_type") or "")
    scr = _key_float(source_schedule.get("SCR"))
    disturbance = _key_float(source_schedule.get("disturbance_mag"))
    selected_j = _required_float(source_schedule.get("selected_J"), "selected_J")
    selected_d = _required_float(source_schedule.get("selected_D"), "selected_D")
    reference_action = (
        _required_float(reference_schedule.get("selected_J"), "selected_J"),
        _required_float(reference_schedule.get("selected_D"), "selected_D"),
    )
    action_changed, _ = compare_action_to_reference(
        selected_j,
        selected_d,
        reference_action,
    )
    dynamic_row = dynamic_by_key.get((scr, disturbance, selected_j, selected_d))
    normalized_j = normalized_position(selected_j, grid_bounds.get("J"))
    normalized_d = normalized_position(selected_d, grid_bounds.get("D"))
    normalized_effort = normalized_control_effort(normalized_j, normalized_d)
    base_fields = {
        "selector_type": selector,
        "SCR": scr,
        "disturbance_mag": disturbance,
        "gamma": gamma,
        "policy_gamma": policy_gamma,
        "evaluation_gamma": evaluation_gamma,
        "ablation_mode": ablation_mode,
        "selected_J": selected_j,
        "selected_D": selected_d,
        "selected_action_tuple": action_tuple(selected_j, selected_d),
        "normalized_J_position": normalized_j,
        "normalized_D_position": normalized_d,
        "normalized_control_effort": normalized_effort,
        "J_effort_proxy": selected_j,
        "D_effort_proxy": selected_d,
        "action_changed_vs_gamma_1": action_changed,
        "dynamic_response_can_differ_vs_gamma_1": action_changed,
        "dynamic_response_changed_vs_gamma_1": "",
        "fallback_used": _as_bool(source_schedule.get("fallback_used")),
        "fallback_reason": source_schedule.get("fallback_reason", ""),
    }
    if dynamic_row is None:
        reason = (
            "No exact dynamic result for SCR="
            f"{_format_number(scr)}, disturbance_mag={_format_number(disturbance)}, "
            f"J={_format_number(selected_j)}, D={_format_number(selected_d)}."
        )
        base_fields.update(
            {
                "evaluated_overall_safe": False,
                "evaluated_violation_count": "",
                "evaluated_total_violation_severity": "",
                "evaluated_worst_violation_name": "missing_dynamic_metrics",
                "evaluated_worst_violation_severity": "",
                "enabled_constraint_count": 0,
                "dynamic_metrics_found": False,
                "missing_dynamic_metrics_reason": reason,
                "dynamic_result_id": "",
                "status": "missing_dynamic_metrics",
                "raw_json_path": "",
            }
        )
        return base_fields

    metrics = metrics_from_dynamic_row(dynamic_row, score_column=score_column)
    action_metadata = {"J": selected_j, "D": selected_d}
    constraints = enabled_proxy_constraints(metrics, action_metadata)
    evaluation = evaluate_safety(
        metrics,
        constraints=constraints,
        gamma=evaluation_gamma,
        action_metadata=action_metadata,
    )
    base_fields.update(
        {
            "performance_score": _optional_float(metrics.get("performance_score")),
            "rocof_abs_max": _optional_float(metrics.get("rocof_abs_max")),
            "nadir": _optional_float(metrics.get("nadir")),
            "nadir_deviation": _optional_float(metrics.get("nadir_deviation")),
            "freq_peak": _optional_float(metrics.get("freq_peak")),
            "settling_time_freq": _optional_float(metrics.get("settling_time_freq")),
            "settling_time_voltage": _optional_float(
                metrics.get("settling_time_voltage")
            ),
            "max_voltage_dev": _optional_float(metrics.get("max_voltage_dev")),
            "steady_state_error_freq": _optional_float(
                metrics.get("steady_state_error_freq")
            ),
            "steady_state_error_voltage": _optional_float(
                metrics.get("steady_state_error_voltage")
            ),
            "evaluated_overall_safe": evaluation.overall_safe,
            "evaluated_violation_count": evaluation.violation_count,
            "evaluated_total_violation_severity": evaluation.total_violation_severity,
            "evaluated_worst_violation_name": evaluation.worst_violation_name or "",
            "evaluated_worst_violation_severity": (
                evaluation.worst_violation_severity
            ),
            "enabled_constraint_count": evaluation.enabled_constraint_count,
            "dynamic_metrics_found": True,
            "missing_dynamic_metrics_reason": "",
            "dynamic_result_id": dynamic_result_id(
                dynamic_row,
                selected_j=selected_j,
                selected_d=selected_d,
            ),
            "status": dynamic_row.get("status", ""),
            "raw_json_path": dynamic_row.get("raw_json_path", ""),
        }
    )
    return base_fields


def schedule_rows_by_policy_key(
    schedule_rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, float, float, float], Mapping[str, Any]]:
    """Index schedules by selector, scenario, and gamma."""

    output: dict[tuple[str, float, float, float], Mapping[str, Any]] = {}
    for row in schedule_rows:
        key = (
            str(row.get("selector_type") or ""),
            _key_float(row.get("SCR")),
            _key_float(row.get("disturbance_mag")),
            _key_float(row.get("gamma")),
        )
        if key in output:
            raise ValueError(f"Duplicate gamma-sensitive schedule row for key {key}.")
        output[key] = row
    return output


def build_pairwise_vs_gamma1(
    ablation_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build pairwise deltas versus gamma=1 for each ablation mode."""

    grouped: dict[tuple[str, float, float, str], dict[float, Mapping[str, Any]]] = (
        defaultdict(dict)
    )
    for row in ablation_rows:
        grouped[
            (
                str(row.get("selector_type") or ""),
                _key_float(row.get("SCR")),
                _key_float(row.get("disturbance_mag")),
                str(row.get("ablation_mode") or ""),
            )
        ][_key_float(row.get("gamma"))] = row

    output: list[dict[str, Any]] = []
    for key in sorted(grouped, key=_sort_tuple):
        by_gamma = grouped[key]
        baseline = by_gamma.get(1.0)
        if baseline is None:
            continue
        selector, scr, disturbance, ablation_mode = key
        for gamma in sorted(value for value in by_gamma if not _same_float(value, 1.0)):
            current = by_gamma[gamma]
            dynamic_changed = any(
                not _same_optional_float(current.get(column), baseline.get(column))
                for column in DYNAMIC_RESPONSE_COMPARISON_COLUMNS
            )
            row = {
                "selector_type": selector,
                "SCR": scr,
                "disturbance_mag": disturbance,
                "gamma": gamma,
                "ablation_mode": ablation_mode,
                "baseline_gamma": 1.0,
                "delta_performance_score": _delta(
                    current,
                    baseline,
                    "performance_score",
                ),
                "delta_rocof_abs_max": _delta(current, baseline, "rocof_abs_max"),
                "delta_nadir_deviation": _delta(
                    current,
                    baseline,
                    "nadir_deviation",
                ),
                "delta_settling_time_freq": _delta(
                    current,
                    baseline,
                    "settling_time_freq",
                ),
                "delta_max_voltage_dev": _delta(current, baseline, "max_voltage_dev"),
                "delta_total_violation_severity": _delta(
                    current,
                    baseline,
                    "evaluated_total_violation_severity",
                ),
                "delta_normalized_control_effort": _delta(
                    current,
                    baseline,
                    "normalized_control_effort",
                ),
                "action_changed": _as_bool(current.get("action_changed_vs_gamma_1")),
                "safe_status_changed": _as_bool(
                    current.get("evaluated_overall_safe")
                )
                != _as_bool(baseline.get("evaluated_overall_safe")),
                "dynamic_response_changed": dynamic_changed,
            }
            output.append(_ordered(row, PAIRWISE_COLUMNS))
    return output


def summarize_tradeoff_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    group_columns: Sequence[str],
    output_columns: Sequence[str],
) -> list[dict[str, Any]]:
    """Aggregate materialized or ablation rows by requested grouping columns."""

    grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(column, "") for column in group_columns)].append(row)

    output: list[dict[str, Any]] = []
    for key in sorted(grouped, key=_sort_tuple):
        group_rows = grouped[key]
        summary = dict(zip(group_columns, key))
        summary.update(tradeoff_metrics(group_rows))
        output.append(_ordered(summary, output_columns))
    return output


def tradeoff_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute common performance, safety, and conservativeness aggregates."""

    safe_ratio = _bool_ratio(rows, "evaluated_overall_safe")
    return {
        "row_count": len(rows),
        "mean_performance_score": _mean_column(rows, "performance_score"),
        "mean_rocof_abs_max": _mean_column(rows, "rocof_abs_max"),
        "mean_nadir_deviation": _mean_column(rows, "nadir_deviation"),
        "mean_settling_time_freq": _mean_column(rows, "settling_time_freq"),
        "mean_max_voltage_dev": _mean_column(rows, "max_voltage_dev"),
        "safe_case_ratio": safe_ratio,
        "violation_rate": 1.0 - safe_ratio if not math.isnan(safe_ratio) else math.nan,
        "mean_violation_count": _mean_column(rows, "evaluated_violation_count"),
        "mean_total_violation_severity": _mean_column(
            rows,
            "evaluated_total_violation_severity",
        ),
        "max_total_violation_severity": _max_column(
            rows,
            "evaluated_total_violation_severity",
        ),
        "mean_selected_J": _mean_column(rows, "selected_J"),
        "mean_selected_D": _mean_column(rows, "selected_D"),
        "mean_normalized_control_effort": _mean_column(
            rows,
            "normalized_control_effort",
        ),
        "action_change_rate_vs_gamma_1": _bool_ratio(
            rows,
            "action_changed_vs_gamma_1",
            skip_blank=True,
        ),
        "dynamic_response_change_rate_vs_gamma_1": _bool_ratio(
            rows,
            "dynamic_response_changed_vs_gamma_1",
            skip_blank=True,
        ),
        "fallback_rate": _bool_ratio(rows, "fallback_used"),
    }


def build_action_sensitivity_summary(
    evaluated_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize gamma action and dynamic-response sensitivity."""

    grouped: dict[tuple[str, float, float], list[Mapping[str, Any]]] = defaultdict(list)
    for row in evaluated_rows:
        grouped[
            (
                str(row.get("selector_type") or ""),
                _key_float(row.get("SCR")),
                _key_float(row.get("disturbance_mag")),
            )
        ].append(row)

    per_case_rows: list[dict[str, Any]] = []
    for (selector, scr, disturbance), group_rows in sorted(
        grouped.items(),
        key=lambda item: (_selector_sort_key(item[0][0]), item[0][1], item[0][2]),
    ):
        sorted_rows = sorted(group_rows, key=lambda row: _key_float(row.get("gamma")))
        gamma_values = {_key_float(row.get("gamma")) for row in sorted_rows}
        actions = {str(row.get("selected_action_tuple") or "") for row in sorted_rows}
        dynamic_ids = {
            str(row.get("dynamic_result_id") or row.get("selected_action_tuple") or "")
            for row in sorted_rows
        }
        changed = len(actions) > 1
        dynamic_can_differ = len(dynamic_ids) > 1
        note = (
            "Gamma changes selected J,D and maps to different dynamic rows."
            if dynamic_can_differ
            else "Selected action and reused dynamic response are identical across gamma."
        )
        per_case_rows.append(
            _ordered(
                {
                    "summary_scope": "selector_scenario",
                    "selector_type": selector,
                    "SCR": scr,
                    "disturbance_mag": disturbance,
                    "gamma_count": len(gamma_values),
                    "unique_selected_actions": len(actions),
                    "gamma_changed_action": changed,
                    "unique_dynamic_responses": len(dynamic_ids),
                    "dynamic_response_can_differ_across_gamma": dynamic_can_differ,
                    "first_gamma_action": sorted_rows[0].get(
                        "selected_action_tuple",
                        "",
                    ),
                    "last_gamma_action": sorted_rows[-1].get(
                        "selected_action_tuple",
                        "",
                    ),
                    "notes": note,
                },
                ACTION_SENSITIVITY_COLUMNS,
            )
        )

    overall_rows: list[dict[str, Any]] = []
    by_selector: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in per_case_rows:
        by_selector[str(row.get("selector_type") or "")].append(row)
    for selector in sorted(by_selector, key=_selector_sort_key):
        rows = by_selector[selector]
        total = len(rows)
        changed_groups = sum(1 for row in rows if _as_bool(row.get("gamma_changed_action")))
        dynamic_groups = sum(
            1
            for row in rows
            if _as_bool(row.get("dynamic_response_can_differ_across_gamma"))
        )
        overall_rows.append(
            _ordered(
                {
                    "summary_scope": "selector_overall",
                    "selector_type": selector,
                    "action_changing_groups": changed_groups,
                    "dynamic_response_changing_groups": dynamic_groups,
                    "total_groups": total,
                    "action_changing_group_ratio": (
                        changed_groups / total if total else math.nan
                    ),
                    "dynamic_response_changing_group_ratio": (
                        dynamic_groups / total if total else math.nan
                    ),
                    "notes": (
                        f"{changed_groups}/{total} groups changed action; "
                        f"{dynamic_groups}/{total} groups can differ dynamically."
                    ),
                },
                ACTION_SENSITIVITY_COLUMNS,
            )
        )
    return per_case_rows + overall_rows


def build_selector_comparison(
    evaluated_rows: Sequence[Mapping[str, Any]],
    summary_by_selector_gamma: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Compare the three Step 5C selectors at each gamma."""

    all_identical = risk_effort_and_pareto_identical_actions(evaluated_rows)
    identical_by_gamma = {
        gamma: risk_effort_and_pareto_identical_actions(
            [row for row in evaluated_rows if _same_float(row.get("gamma"), gamma)]
        )
        for gamma in sorted({_key_float(row.get("gamma")) for row in evaluated_rows})
    }
    by_gamma_selector: dict[tuple[float, str], Mapping[str, Any]] = {
        (_key_float(row.get("gamma")), str(row.get("selector_type") or "")): row
        for row in summary_by_selector_gamma
    }

    rows: list[dict[str, Any]] = []
    for summary in summary_by_selector_gamma:
        selector = str(summary.get("selector_type") or "")
        gamma = _key_float(summary.get("gamma"))
        budget_more_conservative = ""
        budget_performance_cost = ""
        budget_safety_advantage = ""
        budget_overly_conservative = ""
        note = ""
        if selector == GAMMA_EFFORT_BUDGET:
            smoothers = [
                by_gamma_selector.get((gamma, GAMMA_RISK_EFFORT_LINEAR)),
                by_gamma_selector.get((gamma, GAMMA_PARETO_PREFERENCE)),
            ]
            smoothers = [row for row in smoothers if row is not None]
            if smoothers:
                smoother_effort = _mean(
                    [
                        _required_float(
                            row.get("mean_normalized_control_effort"),
                            "mean_normalized_control_effort",
                        )
                        for row in smoothers
                    ]
                )
                smoother_score = _mean(
                    [
                        _required_float(
                            row.get("mean_performance_score"),
                            "mean_performance_score",
                        )
                        for row in smoothers
                    ]
                )
                smoother_safe = _mean(
                    [
                        _required_float(row.get("safe_case_ratio"), "safe_case_ratio")
                        for row in smoothers
                    ]
                )
                effort = _required_float(
                    summary.get("mean_normalized_control_effort"),
                    "mean_normalized_control_effort",
                )
                score = _required_float(
                    summary.get("mean_performance_score"),
                    "mean_performance_score",
                )
                safe = _required_float(summary.get("safe_case_ratio"), "safe_case_ratio")
                budget_more_conservative = effort < smoother_effort - 1.0e-12
                budget_performance_cost = score - smoother_score
                budget_safety_advantage = safe - smoother_safe
                budget_overly_conservative = (
                    budget_more_conservative
                    and budget_performance_cost > 1.0e-12
                    and budget_safety_advantage <= 1.0e-12
                )
                if budget_overly_conservative:
                    note = (
                        "Effort-budget is lower-effort with worse mean score "
                        "and no safe-ratio advantage over smoother selectors."
                    )
                elif budget_more_conservative:
                    note = (
                        "Effort-budget uses lower control effort than the smoother "
                        "selectors at this gamma."
                    )
                else:
                    note = "Effort-budget is not lower-effort than the smoother selectors."
        rows.append(
            _ordered(
                {
                    "selector_type": selector,
                    "gamma": gamma,
                    "mean_performance_score": summary.get("mean_performance_score", ""),
                    "mean_total_violation_severity": summary.get(
                        "mean_total_violation_severity",
                        "",
                    ),
                    "safe_case_ratio": summary.get("safe_case_ratio", ""),
                    "mean_normalized_control_effort": summary.get(
                        "mean_normalized_control_effort",
                        "",
                    ),
                    "action_change_rate_vs_gamma_1": summary.get(
                        "action_change_rate_vs_gamma_1",
                        "",
                    ),
                    "risk_effort_and_pareto_identical_actions_this_gamma": (
                        identical_by_gamma.get(gamma, False)
                    ),
                    "risk_effort_and_pareto_identical_actions_all_groups": (
                        all_identical
                    ),
                    "effort_budget_more_conservative_than_smoothers": (
                        budget_more_conservative
                    ),
                    "effort_budget_performance_cost_vs_smoothers": (
                        budget_performance_cost
                    ),
                    "effort_budget_safety_ratio_advantage_vs_smoothers": (
                        budget_safety_advantage
                    ),
                    "effort_budget_overly_conservative_flag": (
                        budget_overly_conservative
                    ),
                    "comparison_note": note,
                },
                SELECTOR_COMPARISON_COLUMNS,
            )
        )
    return rows


def risk_effort_and_pareto_identical_actions(
    evaluated_rows: Sequence[Mapping[str, Any]],
) -> bool:
    """Return True when risk-effort and Pareto selected identical actions."""

    by_selector: dict[str, dict[tuple[float, float, float], str]] = defaultdict(dict)
    for row in evaluated_rows:
        selector = str(row.get("selector_type") or "")
        if selector not in {GAMMA_RISK_EFFORT_LINEAR, GAMMA_PARETO_PREFERENCE}:
            continue
        key = (
            _key_float(row.get("SCR")),
            _key_float(row.get("disturbance_mag")),
            _key_float(row.get("gamma")),
        )
        by_selector[selector][key] = str(row.get("selected_action_tuple") or "")
    risk = by_selector.get(GAMMA_RISK_EFFORT_LINEAR, {})
    pareto = by_selector.get(GAMMA_PARETO_PREFERENCE, {})
    if not risk or not pareto or set(risk) != set(pareto):
        return False
    return all(risk[key] == pareto[key] for key in risk)


def attach_dynamic_response_changed_flags(rows: list[dict[str, Any]]) -> None:
    """Attach actual dynamic metric change flags relative to gamma=1."""

    references: dict[tuple[str, float, float, str], Mapping[str, Any]] = {}
    for row in rows:
        if not _same_float(row.get("gamma"), 1.0):
            continue
        references[_response_reference_key(row)] = row
    for row in rows:
        reference = references.get(_response_reference_key(row))
        if reference is None:
            row["dynamic_response_changed_vs_gamma_1"] = ""
            continue
        changed = any(
            not _same_optional_float(row.get(column), reference.get(column))
            for column in DYNAMIC_RESPONSE_COMPARISON_COLUMNS
        )
        row["dynamic_response_changed_vs_gamma_1"] = changed


def _response_reference_key(row: Mapping[str, Any]) -> tuple[str, float, float, str]:
    return (
        str(row.get("selector_type") or ""),
        _key_float(row.get("SCR")),
        _key_float(row.get("disturbance_mag")),
        str(row.get("ablation_mode") or "main"),
    )


def gamma_one_action_reference(
    schedule_rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, float, float], tuple[float, float]]:
    """Index selected gamma=1 actions by selector and scenario."""

    references: dict[tuple[str, float, float], tuple[float, float]] = {}
    for row in schedule_rows:
        if not _same_float(row.get("gamma"), 1.0):
            continue
        references[
            (
                str(row.get("selector_type") or ""),
                _key_float(row.get("SCR")),
                _key_float(row.get("disturbance_mag")),
            )
        ] = (
            _required_float(row.get("selected_J"), "selected_J"),
            _required_float(row.get("selected_D"), "selected_D"),
        )
    return references


def compare_action_to_reference(
    selected_j: float,
    selected_d: float,
    reference_action: tuple[float, float] | None,
) -> tuple[bool | str, bool | str]:
    """Return action_changed and same_action flags versus gamma=1."""

    if reference_action is None:
        return "", ""
    action = (_key_float(selected_j), _key_float(selected_d))
    reference = (_key_float(reference_action[0]), _key_float(reference_action[1]))
    changed = action != reference
    return changed, not changed


def infer_candidate_grid_bounds(
    sweep_rows: Sequence[Mapping[str, Any]],
) -> dict[str, tuple[float, float]]:
    """Infer min/max J and D bounds from the existing candidate grid."""

    bounds: dict[str, tuple[float, float]] = {}
    for column in ("J", "D"):
        values = [_required_float(row.get(column), column) for row in sweep_rows]
        if values:
            bounds[column] = (min(values), max(values))
    return bounds


def normalized_position(value: float, bounds: tuple[float, float] | None) -> float:
    """Return 0..1 position of a selected value within an inferred grid."""

    if bounds is None:
        return math.nan
    lower, upper = bounds
    if math.isclose(upper, lower):
        return math.nan
    return (value - lower) / (upper - lower)


def normalized_control_effort(normalized_j: float, normalized_d: float) -> float:
    """Return the average normalized J/D grid position."""

    if math.isnan(normalized_j) or math.isnan(normalized_d):
        return math.nan
    return 0.5 * (normalized_j + normalized_d)


def render_key_findings_markdown(
    *,
    evaluated_rows: Sequence[Mapping[str, Any]],
    ablation_rows: Sequence[Mapping[str, Any]],
    pairwise_rows: Sequence[Mapping[str, Any]],
    summary_by_selector_gamma: Sequence[Mapping[str, Any]],
    summary_by_selector_gamma_ablation: Sequence[Mapping[str, Any]],
    action_sensitivity_rows: Sequence[Mapping[str, Any]],
    selector_comparison_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Render Step 5D key findings with explicit claim boundaries."""

    evaluated_count = len(evaluated_rows)
    matched_count = sum(1 for row in evaluated_rows if _as_bool(row.get("dynamic_metrics_found")))
    all_matched = matched_count == evaluated_count
    overall_rows = [
        row
        for row in action_sensitivity_rows
        if row.get("summary_scope") == "selector_overall"
    ]
    action_lines = [
        "- "
        f"`{row.get('selector_type')}`: "
        f"{row.get('action_changing_groups')}/{row.get('total_groups')} "
        "groups changed selected J,D."
        for row in overall_rows
    ]
    dynamic_lines = [
        "- "
        f"`{row.get('selector_type')}`: "
        f"{row.get('dynamic_response_changing_groups')}/{row.get('total_groups')} "
        "groups mapped to different dynamic responses."
        for row in overall_rows
    ]
    sensitive_cases = sensitive_case_lines(action_sensitivity_rows, limit=10)
    performance_lines = selector_gamma_metric_lines(
        summary_by_selector_gamma,
        "mean_performance_score",
    )
    dynamic_metric_lines = selector_gamma_multi_metric_lines(
        summary_by_selector_gamma,
        (
            "mean_rocof_abs_max",
            "mean_nadir_deviation",
            "mean_settling_time_freq",
            "mean_max_voltage_dev",
        ),
    )
    effort_lines = selector_gamma_multi_metric_lines(
        summary_by_selector_gamma,
        ("mean_selected_J", "mean_selected_D", "mean_normalized_control_effort"),
    )
    safety_lines = selector_gamma_multi_metric_lines(
        summary_by_selector_gamma,
        ("safe_case_ratio", "mean_total_violation_severity"),
    )
    monotonic_statement = monotonic_performance_statement(summary_by_selector_gamma)
    most_conservative = most_conservative_selector(summary_by_selector_gamma)
    effort_budget_statement = effort_budget_conservativeness_statement(
        selector_comparison_rows
    )
    constraint_only_statement = ablation_mode_statement(
        summary_by_selector_gamma_ablation,
        CONSTRAINT_ONLY,
    )
    policy_only_statement = policy_only_statement_from_pairwise(pairwise_rows)
    coupled_statement = ablation_mode_statement(
        summary_by_selector_gamma_ablation,
        COUPLED_GAMMA,
    )
    risk_pareto_identical = any(
        _as_bool(row.get("risk_effort_and_pareto_identical_actions_all_groups"))
        for row in selector_comparison_rows
    )

    lines = [
        "# Gamma Trade-Off Key Findings",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "This Step 5D output materializes Step 5C gamma-sensitive schedules by exact joining selected J,D actions to existing reduced-order closed-loop sweep rows. No MATLAB/Simulink simulations were run.",
        "",
        "## A. Materialization",
        "",
        f"1. Gamma-sensitive schedule rows evaluated: {evaluated_count}.",
        f"2. All selected actions matched existing closed-loop dynamic results: {_yes_no(all_matched)} ({matched_count}/{evaluated_count}).",
        "3. New simulations run: 0.",
        "",
        "## B. Action-Level Gamma Effect",
        "",
        "4. Gamma changed selected J,D as follows:",
        *(action_lines or ["- No selector-level action sensitivity rows were available."]),
        "5. Gamma changed dynamic response where selected actions mapped to different closed-loop sweep rows:",
        *(dynamic_lines or ["- No selector-level dynamic sensitivity rows were available."]),
        "6. Most sensitive SCR/disturbance cases:",
        *sensitive_cases,
        "",
        "## C. Performance Trade-Off",
        "",
        "7. Mean performance score by selector and gamma:",
        *performance_lines,
        "8. Dynamic metrics by selector and gamma:",
        *dynamic_metric_lines,
        f"9. Performance degradation monotonicity: {monotonic_statement}",
        "",
        "## D. Conservativeness Trade-Off",
        "",
        "10. Selected J,D and normalized control effort by selector and gamma:",
        *effort_lines,
        f"11. Most conservative selector by mean normalized control effort: `{most_conservative}`.",
        f"12. Effort-budget conservativeness: {effort_budget_statement}",
        "",
        "## E. Safety Satisfaction",
        "",
        "13-14. Safe-case ratio and total violation severity by selector and gamma:",
        *safety_lines,
        "15. Higher gamma mainly exposes tighter infeasibility when safe-case ratio falls or violation severity rises; it should not be described as automatically improving safety satisfaction.",
        "",
        "## F. Ablation Interpretation",
        "",
        f"16. `constraint_only`: {constraint_only_statement}",
        f"17. `policy_only`: {policy_only_statement}",
        f"18. `coupled_gamma`: {coupled_statement}",
        "19. The result separates feasibility from conservativeness: conservative action selection can reduce effort and alter dynamics, but tightened constraints can still dominate aggregate safety satisfaction.",
        "",
        "## G. Paper Value",
        "",
        "20. The result supports a valuable paper claim if framed as a reduced-order, proxy-safety trade-off study rather than a validated safety controller.",
        "21. Safe final claim: explicit gamma-sensitive selection creates measurable action-level conservativeness and dynamic-performance changes, while stricter proxy constraints reveal a performance-safety-feasibility trade-off across SCR and disturbance conditions.",
        "22. Do not claim hardware/grid-code safety, formal safety guarantees, advanced AI control, fully online safety-aware controller validation, or that higher gamma necessarily improves safety satisfaction.",
        "23. Further gamma-model refinement is not required before paper figure/claim synthesis unless the goal changes to improving the selector; the next step should synthesize figures and a claim-evidence matrix.",
        "",
        "## Selector Comparison Note",
        "",
        (
            "`gamma_risk_effort_linear` and `gamma_pareto_preference` produced identical selected actions across all groups."
            if risk_pareto_identical
            else "`gamma_risk_effort_linear` and `gamma_pareto_preference` did not produce identical selected actions across all groups."
        ),
        "",
        "Proxy safety limits and normalized violation severities remain study diagnostics only.",
    ]
    return "\n".join(lines) + "\n"


def render_gamma_tradeoff_ablation_doc_markdown(
    *,
    source_manifest_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Render paper-side Step 5D documentation."""

    source_lines = [
        f"- `{row.get('source_file')}`: role={row.get('source_role')}, rows={row.get('row_count')}, compatible={_yes_no(_as_bool(row.get('compatible')))}."
        for row in source_manifest_rows
    ]
    lines = [
        "# Gamma Trade-Off Ablation",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "## Purpose of Step 5D",
        "",
        "Step 5D tests whether the Step 5C gamma-sensitive selectors create a material action-level performance, safety-satisfaction, and conservativeness trade-off after selected J,D actions are mapped to dynamic metrics.",
        "",
        "## Why This Was Needed After Step 5B and Step 5C",
        "",
        "Step 5B showed that post-hoc gamma evaluation could change safety labels and violation severity without changing dynamic response when selected J,D were duplicated. Step 5C redesigned selectors so gamma enters action selection. Step 5D materializes those selected actions against existing dynamics to test whether the action changes matter.",
        "",
        "## Data Source Used",
        "",
        *source_lines,
        "",
        "This step uses existing reduced-order closed-loop sweep results only. This step does not run MATLAB/Simulink.",
        "",
        "## Materialization Logic",
        "",
        "Each row of `gamma_sensitive_schedules.csv` is preserved as one evaluated row. The selected action is joined to `closed_loop_jd_sweep_summary.csv` by exact `SCR`, `disturbance_mag`, `J=selected_J`, and `D=selected_D`. If no exact row exists, the output marks missing dynamic metrics instead of fabricating performance values.",
        "",
        "## Ablation Definitions",
        "",
        "- `constraint_only`: uses the gamma=1 action for the same selector and scenario, evaluates safety under the current gamma, and therefore isolates constraint tightening with fixed dynamics.",
        "- `policy_only`: uses the current-gamma action, evaluates safety under gamma=1, and therefore isolates the effect of conservative policy/action selection without tightened safety boundaries.",
        "- `coupled_gamma`: uses the current-gamma action and current-gamma safety evaluation, matching the coupled Step 5C behavior.",
        "",
        "## Policy Gamma Versus Evaluation Gamma",
        "",
        "`policy_gamma` identifies which gamma selected the action. `evaluation_gamma` identifies which gamma tightened the safety constraints. The same selected action can therefore be evaluated under different safety boundaries.",
        "",
        "## Metrics",
        "",
        "Performance metrics are performance score, RoCoF, nadir, nadir deviation, frequency peak, frequency and voltage settling time, voltage deviation, and steady-state errors when present. Safety metrics are overall safe status, violation count, total normalized violation severity, worst violation, and enabled constraint count. Conservativeness metrics are selected J,D, normalized J/D grid position, normalized control effort, and action/dynamic-response change versus gamma=1.",
        "",
        "## Interpretation of Possible Outcomes",
        "",
        "If gamma changes selected actions but not safety satisfaction, the result is still informative: it means the tightened constraint boundary may dominate over conservative policy movement. If conservative action worsens performance while reducing control effort, that supports a conservativeness-performance trade-off. If gamma-induced conservative action does not improve safety satisfaction under tightened constraints, that is a valid feasibility finding, not a failure.",
        "",
        "## Limitations",
        "",
        "- This step uses existing reduced-order closed-loop sweep results.",
        "- This step does not validate hardware safety or grid-code compliance.",
        "- This step does not prove a fully online safety-aware controller.",
        "- Proxy constraints are study diagnostics, not certified limits.",
        "- No interpolation or new dynamic simulation is performed.",
        "",
        "## What This Step Can Claim",
        "",
        "- It materializes gamma-sensitive offline schedules against existing dynamic metrics.",
        "- It quantifies dynamic performance, proxy safety satisfaction, and controller conservativeness for those actions.",
        "- It separates constraint tightening, policy conservativeness, and coupled gamma effects through ablation.",
        "",
        "## What This Step Cannot Claim",
        "",
        "- It cannot claim hardware-safe converter operation.",
        "- It cannot claim grid-code compliance or formal safety guarantees.",
        "- It cannot claim advanced AI control.",
        "- It cannot claim fully online safety-aware controller validation.",
        "",
        "## Recommendation for Next Step",
        "",
        "Use the generated tables for paper figure and claim synthesis. Do not tune selector weights to force a more favorable result; the honest result is the performance-safety-conservativeness trade-off shown by the materialized and ablated data.",
    ]
    return "\n".join(lines) + "\n"


def sensitive_case_lines(
    action_sensitivity_rows: Sequence[Mapping[str, Any]],
    *,
    limit: int,
) -> list[str]:
    per_case = [
        row
        for row in action_sensitivity_rows
        if row.get("summary_scope") == "selector_scenario"
        and _as_bool(row.get("gamma_changed_action"))
    ]
    per_case = sorted(
        per_case,
        key=lambda row: (
            -int(_optional_float(row.get("unique_selected_actions")) or 0),
            _selector_sort_key(row.get("selector_type")),
            _key_float(row.get("SCR")),
            _key_float(row.get("disturbance_mag")),
        ),
    )
    lines = [
        "- "
        f"selector=`{row.get('selector_type')}`, SCR={_format_number(row.get('SCR'))}, "
        f"disturbance_mag={_format_number(row.get('disturbance_mag'))}, "
        f"unique_actions={row.get('unique_selected_actions')}, "
        f"unique_dynamic_responses={row.get('unique_dynamic_responses')}."
        for row in per_case[:limit]
    ]
    if len(per_case) > limit:
        lines.append(f"- Additional sensitive selector/scenario rows: {len(per_case) - limit}.")
    return lines or ["- None."]


def selector_gamma_metric_lines(
    rows: Sequence[Mapping[str, Any]],
    metric: str,
) -> list[str]:
    lines = []
    for row in rows:
        lines.append(
            "- "
            f"selector=`{row.get('selector_type')}`, gamma={_format_number(row.get('gamma'))}: "
            f"{metric}={_format_number(row.get(metric))}."
        )
    return lines or ["- No selector/gamma summary rows were available."]


def selector_gamma_multi_metric_lines(
    rows: Sequence[Mapping[str, Any]],
    metrics: Sequence[str],
) -> list[str]:
    lines = []
    for row in rows:
        metric_text = ", ".join(
            f"{metric}={_format_number(row.get(metric))}" for metric in metrics
        )
        lines.append(
            "- "
            f"selector=`{row.get('selector_type')}`, gamma={_format_number(row.get('gamma'))}: "
            f"{metric_text}."
        )
    return lines or ["- No selector/gamma summary rows were available."]


def monotonic_performance_statement(rows: Sequence[Mapping[str, Any]]) -> str:
    by_selector: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_selector[str(row.get("selector_type") or "")].append(row)
    parts = []
    for selector, selector_rows in sorted(by_selector.items(), key=lambda item: _selector_sort_key(item[0])):
        ordered = sorted(selector_rows, key=lambda row: _key_float(row.get("gamma")))
        values = [
            _optional_float(row.get("mean_performance_score")) for row in ordered
        ]
        values = [value for value in values if value is not None]
        if len(values) < 2:
            trend = "not assessable"
        elif all(right >= left - 1.0e-12 for left, right in zip(values, values[1:])):
            trend = "monotonic nondecreasing score"
        else:
            trend = "not monotonic"
        parts.append(f"`{selector}` {trend}")
    return "; ".join(parts) if parts else "not assessable"


def most_conservative_selector(rows: Sequence[Mapping[str, Any]]) -> str:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = _optional_float(row.get("mean_normalized_control_effort"))
        if value is not None:
            grouped[str(row.get("selector_type") or "")].append(value)
    if not grouped:
        return "not assessable"
    means = {selector: _mean(values) for selector, values in grouped.items()}
    return min(means, key=lambda selector: (means[selector], _selector_sort_key(selector)))


def effort_budget_conservativeness_statement(
    selector_comparison_rows: Sequence[Mapping[str, Any]],
) -> str:
    budget_rows = [
        row
        for row in selector_comparison_rows
        if row.get("selector_type") == GAMMA_EFFORT_BUDGET
    ]
    flagged = [
        row
        for row in budget_rows
        if _as_bool(row.get("effort_budget_overly_conservative_flag"))
    ]
    if flagged:
        gammas = ", ".join(_format_number(row.get("gamma")) for row in flagged)
        return (
            "flagged as overly conservative at gamma values "
            f"{gammas}: lower effort, worse mean score, and no safe-ratio advantage."
        )
    lower_effort = [
        row
        for row in budget_rows
        if _as_bool(row.get("effort_budget_more_conservative_than_smoothers"))
    ]
    if lower_effort:
        gammas = ", ".join(_format_number(row.get("gamma")) for row in lower_effort)
        return f"lower-effort than smoother selectors at gamma values {gammas}."
    return "not lower-effort than the smoother selectors under this summary."


def ablation_mode_statement(
    rows: Sequence[Mapping[str, Any]],
    mode: str,
) -> str:
    mode_rows = [row for row in rows if row.get("ablation_mode") == mode]
    if not mode_rows:
        return "not assessable."
    first = [row for row in mode_rows if _same_float(row.get("gamma"), 1.0)]
    last_gamma = max(_key_float(row.get("gamma")) for row in mode_rows)
    last = [row for row in mode_rows if _same_float(row.get("gamma"), last_gamma)]
    first_safe = _mean_column(first, "safe_case_ratio")
    last_safe = _mean_column(last, "safe_case_ratio")
    first_severity = _mean_column(first, "mean_total_violation_severity")
    last_severity = _mean_column(last, "mean_total_violation_severity")
    return (
        f"safe_case_ratio changes from {_format_number(first_safe)} at gamma=1 "
        f"to {_format_number(last_safe)} at gamma={_format_number(last_gamma)}, "
        f"while mean severity changes from {_format_number(first_severity)} "
        f"to {_format_number(last_severity)}."
    )


def policy_only_statement_from_pairwise(
    pairwise_rows: Sequence[Mapping[str, Any]],
) -> str:
    rows = [row for row in pairwise_rows if row.get("ablation_mode") == POLICY_ONLY]
    if not rows:
        return "not assessable."
    mean_delta_score = _mean_column(rows, "delta_performance_score")
    mean_delta_severity = _mean_column(rows, "delta_total_violation_severity")
    dynamic_change_rate = _bool_ratio(rows, "dynamic_response_changed")
    if mean_delta_severity < -1.0e-12:
        safety_reading = "improves base proxy safety severity on average"
    elif mean_delta_severity > 1.0e-12:
        safety_reading = "does not improve base proxy safety severity on average"
    else:
        safety_reading = "leaves base proxy safety severity roughly unchanged"
    if mean_delta_score > 1.0e-12:
        performance_reading = "with a mean performance-score cost"
    elif mean_delta_score < -1.0e-12:
        performance_reading = "with a mean performance-score improvement"
    else:
        performance_reading = "with roughly unchanged mean performance score"
    return (
        "under gamma=1 safety evaluation, conservative current-gamma actions "
        f"have mean delta score {_format_number(mean_delta_score)}, mean delta "
        f"violation severity {_format_number(mean_delta_severity)}, and dynamic "
        f"response change rate {_format_number(dynamic_change_rate)} versus gamma=1 "
        f"actions; this {safety_reading}, {performance_reading}."
    )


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
            writer.writerow(
                {column: _csv_value(row.get(column, "")) for column in columns}
            )


def write_text(path: Path | str, text: str) -> None:
    """Write a UTF-8 text artifact."""

    text_path = Path(path)
    text_path.parent.mkdir(parents=True, exist_ok=True)
    text_path.write_text(text, encoding="utf-8")


def schedule_sort_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        _selector_sort_key(row.get("selector_type")),
        _key_float(row.get("SCR")),
        _key_float(row.get("disturbance_mag")),
        _key_float(row.get("gamma")),
    )


def dynamic_result_id(
    dynamic_row: Mapping[str, Any],
    *,
    selected_j: float,
    selected_d: float,
) -> str:
    """Return a stable dynamic-result identity string."""

    case_id = dynamic_row.get("case_id")
    if not _blank(case_id):
        return str(case_id)
    raw_path = dynamic_row.get("raw_json_path")
    if not _blank(raw_path):
        return str(raw_path)
    return action_tuple(selected_j, selected_d)


def action_tuple(j_value: float, d_value: float) -> str:
    """Format a selected action as a stable `(J, D)` string."""

    return f"({_format_number(j_value)}, {_format_number(d_value)})"


def _delta(
    current: Mapping[str, Any],
    baseline: Mapping[str, Any],
    column: str,
) -> float:
    current_value = _optional_float(current.get(column))
    baseline_value = _optional_float(baseline.get(column))
    if current_value is None or baseline_value is None:
        return math.nan
    return current_value - baseline_value


def _mean_column(rows: Sequence[Mapping[str, Any]], column: str) -> float:
    return _mean(_numeric_values(rows, column))


def _max_column(rows: Sequence[Mapping[str, Any]], column: str) -> float:
    values = _numeric_values(rows, column)
    return max(values) if values else math.nan


def _numeric_values(rows: Sequence[Mapping[str, Any]], column: str) -> list[float]:
    values = []
    for row in rows:
        value = _optional_float(row.get(column))
        if value is None:
            continue
        values.append(value)
    return values


def _mean(values: Sequence[float]) -> float:
    if not values:
        return math.nan
    if any(math.isinf(value) for value in values):
        return math.inf
    return sum(values) / len(values)


def _bool_ratio(
    rows: Sequence[Mapping[str, Any]],
    column: str,
    *,
    skip_blank: bool = False,
) -> float:
    values = []
    for row in rows:
        value = row.get(column)
        if skip_blank and _blank(value):
            continue
        values.append(_as_bool(value))
    if not values:
        return math.nan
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
    try:
        return abs(float(left) - float(right)) <= tol
    except (TypeError, ValueError):
        return False


def _same_optional_float(left: Any, right: Any, *, tol: float = 1.0e-9) -> bool:
    left_value = _optional_float(left)
    right_value = _optional_float(right)
    if left_value is None and right_value is None:
        return True
    if left_value is None or right_value is None:
        return False
    if math.isinf(left_value) or math.isinf(right_value):
        return left_value == right_value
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


def _selector_sort_key(value: Any) -> tuple[int, str]:
    selector = str(value or "")
    order = (
        GAMMA_RISK_EFFORT_LINEAR,
        GAMMA_EFFORT_BUDGET,
        GAMMA_PARETO_PREFERENCE,
    )
    try:
        return (order.index(selector), selector)
    except ValueError:
        return (len(order), selector)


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
    parsed = _optional_float(value)
    if parsed is None:
        return str(value)
    if math.isinf(parsed):
        return "inf" if parsed > 0 else "-inf"
    return f"{parsed:g}"


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


__all__ = [
    "ABLATION_MODES",
    "ABLATION_RESULT_COLUMNS",
    "ACTION_SENSITIVITY_COLUMNS",
    "CONSTRAINT_DETAIL_COLUMNS",
    "CONSTRAINT_ONLY",
    "COUPLED_GAMMA",
    "DEFAULT_ABLATION_DOC_MD",
    "DEFAULT_ABLATION_RESULTS_CSV",
    "DEFAULT_ACTION_SENSITIVITY_INPUT_CSV",
    "DEFAULT_ACTION_SENSITIVITY_SUMMARY_CSV",
    "DEFAULT_CANDIDATES_CSV",
    "DEFAULT_CLOSED_LOOP_JD_SWEEP_SUMMARY_CSV",
    "DEFAULT_CONSTRAINT_DETAILS_CSV",
    "DEFAULT_EVALUATED_RESULTS_CSV",
    "DEFAULT_GAMMAS",
    "DEFAULT_KEY_FINDINGS_MD",
    "DEFAULT_PAIRWISE_VS_GAMMA1_CSV",
    "DEFAULT_SCHEDULES_CSV",
    "DEFAULT_SELECTOR_COMPARISON_CSV",
    "DEFAULT_SELECTOR_TYPES",
    "DEFAULT_SOURCE_MANIFEST_CSV",
    "DEFAULT_SUMMARY_BY_DISTURBANCE_GAMMA_ABLATION_CSV",
    "DEFAULT_SUMMARY_BY_SCR_GAMMA_ABLATION_CSV",
    "DEFAULT_SUMMARY_BY_SELECTOR_GAMMA_ABLATION_CSV",
    "DEFAULT_SUMMARY_BY_SELECTOR_GAMMA_CSV",
    "EVALUATED_RESULT_COLUMNS",
    "GAMMA_EFFORT_BUDGET",
    "GAMMA_PARETO_PREFERENCE",
    "GAMMA_RISK_EFFORT_LINEAR",
    "GammaTradeoffAnalysisConfig",
    "GammaTradeoffAnalysisResult",
    "GammaTradeoffInputTables",
    "PAIRWISE_COLUMNS",
    "POLICY_ONLY",
    "SELECTOR_COMPARISON_COLUMNS",
    "SOURCE_MANIFEST_COLUMNS",
    "SUMMARY_BY_DISTURBANCE_GAMMA_ABLATION_COLUMNS",
    "SUMMARY_BY_SCR_GAMMA_ABLATION_COLUMNS",
    "SUMMARY_BY_SELECTOR_GAMMA_ABLATION_COLUMNS",
    "SUMMARY_BY_SELECTOR_GAMMA_COLUMNS",
    "build_action_sensitivity_summary",
    "build_gamma_tradeoff_ablation_results",
    "build_pairwise_vs_gamma1",
    "build_selector_comparison",
    "enabled_proxy_constraints",
    "find_score_column",
    "infer_candidate_grid_bounds",
    "load_gamma_tradeoff_input_tables",
    "materialize_gamma_tradeoff_rows",
    "materialize_single_schedule_row",
    "normalized_control_effort",
    "normalized_position",
    "render_gamma_tradeoff_ablation_doc_markdown",
    "render_key_findings_markdown",
    "risk_effort_and_pareto_identical_actions",
    "run_gamma_tradeoff_analysis",
    "summarize_tradeoff_rows",
    "validate_schedule_domain",
]
