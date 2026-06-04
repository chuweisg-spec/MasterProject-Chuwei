"""Step 5E decomposed gamma trade-off analysis.

This module reuses existing reduced-order closed-loop sweep and Step 5C/5D
tables. It does not run MATLAB/Simulink, modify controller behavior, or change
the Simulink model.
"""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence

from .safety import (
    SafetyConstraint,
    evaluate_safety,
    example_proxy_safety_constraints,
    validate_safety_factor,
)


PHASE2_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PHASE2_DIR.parent
SUMMARY_DIR = PHASE2_DIR / "results" / "summary"

DEFAULT_CLOSED_LOOP_JD_SWEEP_SUMMARY_CSV = (
    SUMMARY_DIR / "closed_loop_jd_sweep_summary.csv"
)
DEFAULT_GAMMA_SENSITIVE_SCHEDULES_CSV = (
    SUMMARY_DIR / "gamma_sensitive_schedules.csv"
)
DEFAULT_GAMMA_SENSITIVE_CANDIDATES_CSV = (
    SUMMARY_DIR / "gamma_sensitive_schedule_candidates.csv"
)
DEFAULT_GAMMA_TRADEOFF_EVALUATED_RESULTS_CSV = (
    SUMMARY_DIR / "gamma_tradeoff_evaluated_results.csv"
)
DEFAULT_GAMMA_TRADEOFF_ABLATION_RESULTS_CSV = (
    SUMMARY_DIR / "gamma_tradeoff_ablation_results.csv"
)
DEFAULT_GAMMA_TRADEOFF_CONSTRAINT_DETAILS_CSV = (
    SUMMARY_DIR / "gamma_tradeoff_constraint_details.csv"
)

DEFAULT_SOURCE_MANIFEST_CSV = (
    SUMMARY_DIR / "gamma_decomposition_source_manifest.csv"
)
DEFAULT_CONSTRAINT_TAXONOMY_CSV = (
    SUMMARY_DIR / "gamma_decomposition_constraint_taxonomy.csv"
)
DEFAULT_CANDIDATE_SURFACE_CSV = (
    SUMMARY_DIR / "gamma_decomposition_candidate_surface.csv"
)
DEFAULT_SELECTED_ACTION_SURFACE_CSV = (
    SUMMARY_DIR / "gamma_decomposition_selected_action_surface.csv"
)
DEFAULT_SUMMARY_BY_GAMMA_DYNAMIC_EFFORT_CSV = (
    SUMMARY_DIR / "gamma_decomposition_summary_by_gamma_dynamic_effort.csv"
)
DEFAULT_SUMMARY_BY_SELECTOR_GAMMA_DYNAMIC_EFFORT_CSV = (
    SUMMARY_DIR / "gamma_decomposition_summary_by_selector_gamma_dynamic_effort.csv"
)
DEFAULT_SUMMARY_BY_SCR_GAMMA_DYNAMIC_EFFORT_CSV = (
    SUMMARY_DIR / "gamma_decomposition_summary_by_scr_gamma_dynamic_effort.csv"
)
DEFAULT_SUMMARY_BY_DISTURBANCE_GAMMA_DYNAMIC_EFFORT_CSV = (
    SUMMARY_DIR
    / "gamma_decomposition_summary_by_disturbance_gamma_dynamic_effort.csv"
)
DEFAULT_PARETO_CONFLICT_SUMMARY_CSV = (
    SUMMARY_DIR / "gamma_decomposition_pareto_conflict_summary.csv"
)
DEFAULT_PAIRWISE_VS_SCALAR_GAMMA_CSV = (
    SUMMARY_DIR / "gamma_decomposition_pairwise_vs_scalar_gamma.csv"
)
DEFAULT_KEY_FINDINGS_MD = (
    SUMMARY_DIR / "gamma_decomposition_key_findings.md"
)
DEFAULT_DOC_MD = REPO_DIR / "paper" / "safety" / "gamma_decomposition_analysis.md"

DEFAULT_GAMMA_DYNAMIC_VALUES: tuple[float, ...] = (1.0, 1.25, 1.5, 2.0)
DEFAULT_GAMMA_EFFORT_VALUES: tuple[float, ...] = (1.0, 1.25, 1.5, 2.0)

DYNAMIC = "dynamic"
ACTION_EFFORT = "action_effort"
UNAVAILABLE = "unavailable"

DYNAMIC_CONSTRAINT_NAMES: frozenset[str] = frozenset(
    {
        "proxy_rocof_abs_max",
        "proxy_frequency_nadir",
        "proxy_voltage_deviation",
        "proxy_frequency_settling_time",
    }
)
ACTION_EFFORT_CONSTRAINT_NAMES: frozenset[str] = frozenset(
    {
        "proxy_J_effort",
        "proxy_D_effort",
        "proxy_delta_J_abs",
        "proxy_delta_D_abs",
    }
)
DELTA_CONSTRAINT_NAMES: frozenset[str] = frozenset(
    {"proxy_delta_J_abs", "proxy_delta_D_abs"}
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
REQUIRED_SCALAR_COLUMNS: frozenset[str] = frozenset(
    {
        "selector_type",
        "SCR",
        "disturbance_mag",
        "gamma",
        "selected_J",
        "selected_D",
        "evaluated_overall_safe",
        "evaluated_total_violation_severity",
        "evaluated_worst_violation_name",
    }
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
CONSTRAINT_TAXONOMY_COLUMNS: tuple[str, ...] = (
    "constraint_name",
    "metric_key",
    "category",
    "direction",
    "base_limit",
    "unit",
    "is_proxy",
    "availability_in_current_tables",
    "available_in_closed_loop_sweep",
    "available_in_gamma_sensitive_schedules",
    "available_in_gamma_sensitive_candidates",
    "available_in_gamma_tradeoff_results",
    "availability_note",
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
    "dynamic_safe",
    "action_effort_safe",
    "joint_safe",
    "dynamic_violation_count",
    "action_effort_violation_count",
    "joint_violation_count",
    "dynamic_violation_severity",
    "action_effort_violation_severity",
    "joint_violation_severity",
    "dynamic_worst_violation_name",
    "action_effort_worst_violation_name",
    "joint_worst_violation_name",
    "normalized_control_effort",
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
    "normalized_control_effort",
    "dynamic_safe",
    "action_effort_safe",
    "joint_safe",
    "dynamic_violation_count",
    "action_effort_violation_count",
    "joint_violation_count",
    "dynamic_violation_severity",
    "action_effort_violation_severity",
    "joint_violation_severity",
    "dynamic_worst_violation_name",
    "action_effort_worst_violation_name",
    "joint_worst_violation_name",
    "rocof_abs_max",
    "nadir_deviation",
    "settling_time_freq",
    "max_voltage_dev",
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
    "action_effort_safe_ratio",
    "joint_safe_ratio",
    "mean_dynamic_violation_severity",
    "mean_action_effort_violation_severity",
    "mean_joint_violation_severity",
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
SUMMARY_BY_SCR_GAMMA_DYNAMIC_EFFORT_COLUMNS: tuple[str, ...] = (
    "SCR",
    "gamma_dynamic",
    "gamma_effort",
    *SUMMARY_METRIC_COLUMNS,
)
SUMMARY_BY_DISTURBANCE_GAMMA_DYNAMIC_EFFORT_COLUMNS: tuple[str, ...] = (
    "disturbance_mag",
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
    "lowest_effort_action",
    "best_dynamic_safety_equals_lowest_effort",
    "best_performance_equals_best_dynamic_safety",
    "correlation_effort_rocof_abs_max",
    "correlation_effort_performance_score",
    "conflict_flag",
    "notes",
)
PAIRWISE_VS_SCALAR_COLUMNS: tuple[str, ...] = (
    "selector_type",
    "SCR",
    "disturbance_mag",
    "policy_gamma",
    "gamma_dynamic",
    "gamma_effort",
    "selected_J",
    "selected_D",
    "scalar_evaluated_safe",
    "decomposed_dynamic_safe",
    "decomposed_action_effort_safe",
    "decomposed_joint_safe",
    "scalar_violation_count",
    "scalar_total_violation_severity",
    "scalar_worst_violation_name",
    "scalar_worst_violation_category",
    "decomposed_dynamic_violation_severity",
    "decomposed_action_effort_violation_severity",
    "decomposed_joint_violation_severity",
    "scalar_result_dominated_by",
    "scalar_and_decomposed_joint_safe_match",
)

FLOAT_TOL = 1.0e-12


@dataclass(frozen=True)
class GammaDecompositionAnalysisConfig:
    """Input and output paths for Step 5E gamma decomposition."""

    closed_loop_jd_sweep_summary_csv: Path | str = (
        DEFAULT_CLOSED_LOOP_JD_SWEEP_SUMMARY_CSV
    )
    gamma_sensitive_schedules_csv: Path | str = DEFAULT_GAMMA_SENSITIVE_SCHEDULES_CSV
    gamma_sensitive_candidates_csv: Path | str = DEFAULT_GAMMA_SENSITIVE_CANDIDATES_CSV
    gamma_tradeoff_evaluated_results_csv: Path | str = (
        DEFAULT_GAMMA_TRADEOFF_EVALUATED_RESULTS_CSV
    )
    gamma_tradeoff_ablation_results_csv: Path | str = (
        DEFAULT_GAMMA_TRADEOFF_ABLATION_RESULTS_CSV
    )
    gamma_tradeoff_constraint_details_csv: Path | str = (
        DEFAULT_GAMMA_TRADEOFF_CONSTRAINT_DETAILS_CSV
    )
    gamma_dynamic_values: tuple[float, ...] = DEFAULT_GAMMA_DYNAMIC_VALUES
    gamma_effort_values: tuple[float, ...] = DEFAULT_GAMMA_EFFORT_VALUES
    source_manifest_csv: Path | str = DEFAULT_SOURCE_MANIFEST_CSV
    constraint_taxonomy_csv: Path | str = DEFAULT_CONSTRAINT_TAXONOMY_CSV
    candidate_surface_csv: Path | str = DEFAULT_CANDIDATE_SURFACE_CSV
    selected_action_surface_csv: Path | str = DEFAULT_SELECTED_ACTION_SURFACE_CSV
    summary_by_gamma_dynamic_effort_csv: Path | str = (
        DEFAULT_SUMMARY_BY_GAMMA_DYNAMIC_EFFORT_CSV
    )
    summary_by_selector_gamma_dynamic_effort_csv: Path | str = (
        DEFAULT_SUMMARY_BY_SELECTOR_GAMMA_DYNAMIC_EFFORT_CSV
    )
    summary_by_scr_gamma_dynamic_effort_csv: Path | str = (
        DEFAULT_SUMMARY_BY_SCR_GAMMA_DYNAMIC_EFFORT_CSV
    )
    summary_by_disturbance_gamma_dynamic_effort_csv: Path | str = (
        DEFAULT_SUMMARY_BY_DISTURBANCE_GAMMA_DYNAMIC_EFFORT_CSV
    )
    pareto_conflict_summary_csv: Path | str = DEFAULT_PARETO_CONFLICT_SUMMARY_CSV
    pairwise_vs_scalar_gamma_csv: Path | str = DEFAULT_PAIRWISE_VS_SCALAR_GAMMA_CSV
    key_findings_md: Path | str = DEFAULT_KEY_FINDINGS_MD
    decomposition_doc_md: Path | str = DEFAULT_DOC_MD
    allow_overwrite_result_files: bool = False


@dataclass(frozen=True)
class GammaDecompositionInputTables:
    """Loaded Step 5E source rows."""

    sweep_rows: list[dict[str, str]]
    schedule_rows: list[dict[str, str]]
    candidate_rows: list[dict[str, str]]
    scalar_evaluated_rows: list[dict[str, str]]
    scalar_ablation_rows: list[dict[str, str]]
    scalar_constraint_detail_rows: list[dict[str, str]]
    source_manifest_rows: list[dict[str, Any]]
    score_column: str
    source_columns_by_role: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class GammaDecompositionAnalysisResult:
    """In-memory Step 5E outputs."""

    source_manifest_rows: list[dict[str, Any]]
    constraint_taxonomy_rows: list[dict[str, Any]]
    candidate_surface_rows: list[dict[str, Any]]
    selected_action_surface_rows: list[dict[str, Any]]
    summary_by_gamma_dynamic_effort_rows: list[dict[str, Any]]
    summary_by_selector_gamma_dynamic_effort_rows: list[dict[str, Any]]
    summary_by_scr_gamma_dynamic_effort_rows: list[dict[str, Any]]
    summary_by_disturbance_gamma_dynamic_effort_rows: list[dict[str, Any]]
    pareto_conflict_rows: list[dict[str, Any]]
    pairwise_vs_scalar_gamma_rows: list[dict[str, Any]]
    key_findings_markdown: str
    decomposition_doc_markdown: str


def run_gamma_decomposition_analysis(
    config: GammaDecompositionAnalysisConfig | None = None,
) -> GammaDecompositionAnalysisResult:
    """Run Step 5E analysis and write configured artifacts."""

    cfg = config or GammaDecompositionAnalysisConfig()
    for gamma in (*cfg.gamma_dynamic_values, *cfg.gamma_effort_values):
        validate_safety_factor(gamma)

    result_paths = (
        cfg.source_manifest_csv,
        cfg.constraint_taxonomy_csv,
        cfg.candidate_surface_csv,
        cfg.selected_action_surface_csv,
        cfg.summary_by_gamma_dynamic_effort_csv,
        cfg.summary_by_selector_gamma_dynamic_effort_csv,
        cfg.summary_by_scr_gamma_dynamic_effort_csv,
        cfg.summary_by_disturbance_gamma_dynamic_effort_csv,
        cfg.pareto_conflict_summary_csv,
        cfg.pairwise_vs_scalar_gamma_csv,
        cfg.key_findings_md,
        cfg.decomposition_doc_md,
    )
    if not cfg.allow_overwrite_result_files:
        existing = [Path(path) for path in result_paths if Path(path).exists()]
        if existing:
            names = ", ".join(_display_path(path) for path in existing)
            raise FileExistsError(
                "Refusing to overwrite existing Step 5E result files: " + names
            )

    inputs = load_gamma_decomposition_input_tables(cfg)
    taxonomy = build_constraint_taxonomy(inputs.source_columns_by_role)
    candidate_surface = build_candidate_gamma_surface(
        inputs.sweep_rows,
        score_column=inputs.score_column,
        gamma_dynamic_values=cfg.gamma_dynamic_values,
        gamma_effort_values=cfg.gamma_effort_values,
    )
    selected_surface = build_selected_action_gamma_surface(
        schedule_rows=inputs.schedule_rows,
        sweep_rows=inputs.sweep_rows,
        score_column=inputs.score_column,
        gamma_dynamic_values=cfg.gamma_dynamic_values,
        gamma_effort_values=cfg.gamma_effort_values,
    )
    summary_by_gamma = summarize_decomposition_rows(
        selected_surface,
        group_columns=("gamma_dynamic", "gamma_effort"),
        output_columns=SUMMARY_BY_GAMMA_DYNAMIC_EFFORT_COLUMNS,
    )
    summary_by_selector = summarize_decomposition_rows(
        selected_surface,
        group_columns=("selector_type", "gamma_dynamic", "gamma_effort"),
        output_columns=SUMMARY_BY_SELECTOR_GAMMA_DYNAMIC_EFFORT_COLUMNS,
    )
    summary_by_scr = summarize_decomposition_rows(
        selected_surface,
        group_columns=("SCR", "gamma_dynamic", "gamma_effort"),
        output_columns=SUMMARY_BY_SCR_GAMMA_DYNAMIC_EFFORT_COLUMNS,
    )
    summary_by_disturbance = summarize_decomposition_rows(
        selected_surface,
        group_columns=("disturbance_mag", "gamma_dynamic", "gamma_effort"),
        output_columns=SUMMARY_BY_DISTURBANCE_GAMMA_DYNAMIC_EFFORT_COLUMNS,
    )
    pareto_conflict = build_pareto_conflict_summary(candidate_surface)
    pairwise = build_pairwise_vs_scalar_gamma(
        scalar_rows=inputs.scalar_evaluated_rows,
        selected_surface_rows=selected_surface,
        taxonomy_rows=taxonomy,
    )
    key_findings = render_key_findings_markdown(
        candidate_surface_rows=candidate_surface,
        selected_surface_rows=selected_surface,
        summary_by_gamma_dynamic_effort=summary_by_gamma,
        pareto_conflict_rows=pareto_conflict,
        pairwise_rows=pairwise,
    )
    doc = render_decomposition_doc_markdown(
        source_manifest_rows=inputs.source_manifest_rows,
        taxonomy_rows=taxonomy,
        key_findings_markdown=key_findings,
    )

    write_csv(cfg.source_manifest_csv, SOURCE_MANIFEST_COLUMNS, inputs.source_manifest_rows)
    write_csv(cfg.constraint_taxonomy_csv, CONSTRAINT_TAXONOMY_COLUMNS, taxonomy)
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
    write_csv(
        cfg.summary_by_scr_gamma_dynamic_effort_csv,
        SUMMARY_BY_SCR_GAMMA_DYNAMIC_EFFORT_COLUMNS,
        summary_by_scr,
    )
    write_csv(
        cfg.summary_by_disturbance_gamma_dynamic_effort_csv,
        SUMMARY_BY_DISTURBANCE_GAMMA_DYNAMIC_EFFORT_COLUMNS,
        summary_by_disturbance,
    )
    write_csv(
        cfg.pareto_conflict_summary_csv,
        PARETO_CONFLICT_COLUMNS,
        pareto_conflict,
    )
    write_csv(
        cfg.pairwise_vs_scalar_gamma_csv,
        PAIRWISE_VS_SCALAR_COLUMNS,
        pairwise,
    )
    write_text(cfg.key_findings_md, key_findings)
    write_text(cfg.decomposition_doc_md, doc)

    return GammaDecompositionAnalysisResult(
        source_manifest_rows=inputs.source_manifest_rows,
        constraint_taxonomy_rows=taxonomy,
        candidate_surface_rows=candidate_surface,
        selected_action_surface_rows=selected_surface,
        summary_by_gamma_dynamic_effort_rows=summary_by_gamma,
        summary_by_selector_gamma_dynamic_effort_rows=summary_by_selector,
        summary_by_scr_gamma_dynamic_effort_rows=summary_by_scr,
        summary_by_disturbance_gamma_dynamic_effort_rows=summary_by_disturbance,
        pareto_conflict_rows=pareto_conflict,
        pairwise_vs_scalar_gamma_rows=pairwise,
        key_findings_markdown=key_findings,
        decomposition_doc_markdown=doc,
    )


def load_gamma_decomposition_input_tables(
    config: GammaDecompositionAnalysisConfig,
) -> GammaDecompositionInputTables:
    """Load and validate all Step 5E input CSVs."""

    sweep_rows, sweep_columns = read_csv_rows(config.closed_loop_jd_sweep_summary_csv)
    schedule_rows, schedule_columns = read_csv_rows(config.gamma_sensitive_schedules_csv)
    candidate_rows, candidate_columns = read_csv_rows(config.gamma_sensitive_candidates_csv)
    scalar_rows, scalar_columns = read_csv_rows(
        config.gamma_tradeoff_evaluated_results_csv
    )
    ablation_rows, ablation_columns = read_csv_rows(
        config.gamma_tradeoff_ablation_results_csv
    )
    constraint_detail_rows, constraint_detail_columns = read_csv_rows(
        config.gamma_tradeoff_constraint_details_csv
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
            config.gamma_sensitive_candidates_csv,
            "step5c_gamma_sensitive_schedule_candidates",
            candidate_rows,
            candidate_columns,
            frozenset(),
            "",
        ),
        (
            config.gamma_tradeoff_evaluated_results_csv,
            "step5d_scalar_gamma_evaluated_results",
            scalar_rows,
            scalar_columns,
            REQUIRED_SCALAR_COLUMNS,
            "",
        ),
        (
            config.gamma_tradeoff_ablation_results_csv,
            "step5d_scalar_gamma_ablation_results",
            ablation_rows,
            ablation_columns,
            frozenset(),
            "",
        ),
        (
            config.gamma_tradeoff_constraint_details_csv,
            "step5d_scalar_gamma_constraint_details",
            constraint_detail_rows,
            constraint_detail_columns,
            frozenset(),
            "",
        ),
    ]

    manifest_rows: list[dict[str, Any]] = []
    missing_messages: list[str] = []
    source_columns_by_role: dict[str, tuple[str, ...]] = {}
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
        source_columns_by_role[role] = tuple(columns)
        if missing:
            missing_messages.append(f"{Path(path).name}: {', '.join(missing)}")

    if missing_messages:
        raise ValueError(
            "Step 5E input files are missing required columns: "
            + "; ".join(missing_messages)
        )

    return GammaDecompositionInputTables(
        sweep_rows=sweep_rows,
        schedule_rows=schedule_rows,
        candidate_rows=candidate_rows,
        scalar_evaluated_rows=scalar_rows,
        scalar_ablation_rows=ablation_rows,
        scalar_constraint_detail_rows=constraint_detail_rows,
        source_manifest_rows=manifest_rows,
        score_column=score_column,
        source_columns_by_role=source_columns_by_role,
    )


def build_constraint_taxonomy(
    source_columns_by_role: Mapping[str, Sequence[str]],
    constraints: Sequence[SafetyConstraint] | None = None,
) -> list[dict[str, Any]]:
    """Classify safety constraints into decomposed safety dimensions."""

    constraint_rows: list[dict[str, Any]] = []
    all_columns = {
        column
        for columns in source_columns_by_role.values()
        for column in columns
    }
    selected_action_aliases = {
        "J": {"J", "selected_J"},
        "D": {"D", "selected_D"},
        "delta_J_abs": {"delta_J_abs", "selected_delta_J_abs"},
        "delta_D_abs": {"delta_D_abs", "selected_delta_D_abs"},
    }
    for constraint in constraints or example_proxy_safety_constraints():
        available_in_closed_loop = constraint.metric_key in set(
            source_columns_by_role.get(
                "existing_reduced_order_closed_loop_sweep_metrics",
                (),
            )
        )
        schedule_columns = set(
            source_columns_by_role.get(
                "step5c_selected_gamma_sensitive_schedules",
                (),
            )
        )
        metric_aliases = selected_action_aliases.get(
            constraint.metric_key,
            {constraint.metric_key},
        )
        available_in_schedules = bool(schedule_columns & metric_aliases)
        available_in_candidates = constraint.metric_key in set(
            source_columns_by_role.get(
                "step5c_gamma_sensitive_schedule_candidates",
                (),
            )
        )
        available_in_tradeoff = constraint.metric_key in all_columns or bool(
            all_columns & metric_aliases
        )
        available = (
            available_in_closed_loop
            or available_in_schedules
            or available_in_candidates
            or available_in_tradeoff
        )
        category = classify_constraint(
            constraint,
            available=available,
        )
        if constraint.name in DELTA_CONSTRAINT_NAMES and not available:
            note = "Delta action-jump proxy is unavailable in current tables."
        elif category == UNAVAILABLE:
            note = "Constraint metric is unavailable in current tables."
        else:
            note = "Constraint metric is available for Step 5E evaluation."
        constraint_rows.append(
            _ordered(
                {
                    "constraint_name": constraint.name,
                    "metric_key": constraint.metric_key,
                    "category": category,
                    "direction": constraint.direction,
                    "base_limit": constraint.base_limit,
                    "unit": constraint.unit or "",
                    "is_proxy": constraint.is_proxy,
                    "availability_in_current_tables": "available"
                    if available
                    else "unavailable",
                    "available_in_closed_loop_sweep": available_in_closed_loop,
                    "available_in_gamma_sensitive_schedules": available_in_schedules,
                    "available_in_gamma_sensitive_candidates": available_in_candidates,
                    "available_in_gamma_tradeoff_results": available_in_tradeoff,
                    "availability_note": note,
                },
                CONSTRAINT_TAXONOMY_COLUMNS,
            )
        )
    return constraint_rows


def classify_constraint(
    constraint: SafetyConstraint,
    *,
    available: bool = True,
) -> str:
    """Return the Step 5E safety-dimension category for one constraint."""

    if not available:
        return UNAVAILABLE
    if constraint.name in DYNAMIC_CONSTRAINT_NAMES:
        return DYNAMIC
    if constraint.name in ACTION_EFFORT_CONSTRAINT_NAMES:
        return ACTION_EFFORT
    return UNAVAILABLE


def build_candidate_gamma_surface(
    sweep_rows: Sequence[Mapping[str, Any]],
    *,
    score_column: str | None = None,
    gamma_dynamic_values: Sequence[float] = DEFAULT_GAMMA_DYNAMIC_VALUES,
    gamma_effort_values: Sequence[float] = DEFAULT_GAMMA_EFFORT_VALUES,
) -> list[dict[str, Any]]:
    """Evaluate every candidate row under gamma_dynamic x gamma_effort."""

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
        metrics = metrics_from_sweep_row(sweep, score_column=score_col)
        action_metadata = action_metadata_from_row(sweep, j_value=j_value, d_value=d_value)
        normalized_effort = normalized_action_effort(j_value, d_value, grid_bounds)
        candidate_id = str(sweep.get("case_id") or f"source_row_{source_row_id}")
        for gamma_dynamic in gamma_dynamic_values:
            for gamma_effort in gamma_effort_values:
                evaluation = evaluate_decomposed_safety(
                    metrics=metrics,
                    action_metadata=action_metadata,
                    gamma_dynamic=gamma_dynamic,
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
                    "normalized_control_effort": normalized_effort,
                }
                row.update(evaluation)
                rows.append(_ordered(row, CANDIDATE_SURFACE_COLUMNS))
    return rows


def build_selected_action_gamma_surface(
    *,
    schedule_rows: Sequence[Mapping[str, Any]],
    sweep_rows: Sequence[Mapping[str, Any]],
    score_column: str | None = None,
    gamma_dynamic_values: Sequence[float] = DEFAULT_GAMMA_DYNAMIC_VALUES,
    gamma_effort_values: Sequence[float] = DEFAULT_GAMMA_EFFORT_VALUES,
) -> list[dict[str, Any]]:
    """Map selected J,D actions to dynamic metrics and evaluate 2D gamma."""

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
        dynamic_row = dynamic_by_key.get((scr, disturbance, selected_j, selected_d))
        normalized_effort = normalized_action_effort(selected_j, selected_d, grid_bounds)
        base_fields = {
            "source_row_id": source_row_id,
            "selector_type": selector,
            "SCR": scr,
            "disturbance_mag": disturbance,
            "policy_gamma": policy_gamma,
            "selected_J": selected_j,
            "selected_D": selected_d,
            "selected_action_tuple": action_tuple(selected_j, selected_d),
            "normalized_control_effort": normalized_effort,
        }
        if dynamic_row is None:
            reason = (
                "No exact dynamic result for SCR="
                f"{_format_number(scr)}, disturbance_mag={_format_number(disturbance)}, "
                f"J={_format_number(selected_j)}, D={_format_number(selected_d)}."
            )
            for gamma_dynamic in gamma_dynamic_values:
                for gamma_effort in gamma_effort_values:
                    row = dict(base_fields)
                    row.update(
                        {
                            "gamma_dynamic": float(gamma_dynamic),
                            "gamma_effort": float(gamma_effort),
                            "dynamic_safe": False,
                            "action_effort_safe": False,
                            "joint_safe": False,
                            "dynamic_violation_count": "",
                            "action_effort_violation_count": "",
                            "joint_violation_count": "",
                            "dynamic_violation_severity": "",
                            "action_effort_violation_severity": "",
                            "joint_violation_severity": "",
                            "dynamic_worst_violation_name": "missing_dynamic_metrics",
                            "action_effort_worst_violation_name": "",
                            "joint_worst_violation_name": "missing_dynamic_metrics",
                            "dynamic_metrics_found": False,
                            "missing_dynamic_metrics_reason": reason,
                            "dynamic_result_id": "",
                        }
                    )
                    rows.append(_ordered(row, SELECTED_ACTION_SURFACE_COLUMNS))
            continue

        metrics = metrics_from_sweep_row(dynamic_row, score_column=score_col)
        action_metadata = action_metadata_from_row(
            dynamic_row,
            j_value=selected_j,
            d_value=selected_d,
        )
        dynamic_id = dynamic_result_id(
            dynamic_row,
            selected_j=selected_j,
            selected_d=selected_d,
        )
        for gamma_dynamic in gamma_dynamic_values:
            for gamma_effort in gamma_effort_values:
                evaluation = evaluate_decomposed_safety(
                    metrics=metrics,
                    action_metadata=action_metadata,
                    gamma_dynamic=gamma_dynamic,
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
                row.update(evaluation)
                rows.append(_ordered(row, SELECTED_ACTION_SURFACE_COLUMNS))
    return rows


def evaluate_decomposed_safety(
    *,
    metrics: Mapping[str, Any],
    action_metadata: Mapping[str, Any],
    gamma_dynamic: float,
    gamma_effort: float,
    constraints: Sequence[SafetyConstraint] | None = None,
) -> dict[str, Any]:
    """Evaluate dynamic and action-effort constraints separately."""

    constraint_list = tuple(constraints or example_proxy_safety_constraints())
    dynamic_constraints = enabled_constraints_for_category(
        constraint_list,
        category=DYNAMIC,
        observations=metrics,
    )
    action_constraints = enabled_constraints_for_category(
        constraint_list,
        category=ACTION_EFFORT,
        observations=action_metadata,
    )

    dynamic_eval = evaluate_safety(
        metrics,
        constraints=dynamic_constraints,
        gamma=gamma_dynamic,
    )
    action_eval = evaluate_safety(
        {},
        constraints=action_constraints,
        gamma=gamma_effort,
        action_metadata=action_metadata,
    )

    joint_violation_count = (
        dynamic_eval.violation_count + action_eval.violation_count
    )
    joint_violation_severity = _severity_sum(
        dynamic_eval.total_violation_severity,
        action_eval.total_violation_severity,
    )
    joint_worst_name = worst_violation_name(
        (
            dynamic_eval.worst_violation_name or "",
            dynamic_eval.worst_violation_severity,
        ),
        (
            action_eval.worst_violation_name or "",
            action_eval.worst_violation_severity,
        ),
    )
    return {
        "dynamic_safe": dynamic_eval.overall_safe,
        "action_effort_safe": action_eval.overall_safe,
        "joint_safe": dynamic_eval.overall_safe and action_eval.overall_safe,
        "dynamic_violation_count": dynamic_eval.violation_count,
        "action_effort_violation_count": action_eval.violation_count,
        "joint_violation_count": joint_violation_count,
        "dynamic_violation_severity": dynamic_eval.total_violation_severity,
        "action_effort_violation_severity": action_eval.total_violation_severity,
        "joint_violation_severity": joint_violation_severity,
        "dynamic_worst_violation_name": dynamic_eval.worst_violation_name or "",
        "action_effort_worst_violation_name": action_eval.worst_violation_name or "",
        "joint_worst_violation_name": joint_worst_name,
    }


def enabled_constraints_for_category(
    constraints: Sequence[SafetyConstraint],
    *,
    category: str,
    observations: Mapping[str, Any],
) -> tuple[SafetyConstraint, ...]:
    """Return constraints in one category whose metric keys are available."""

    available_keys = {
        key for key, value in observations.items() if not _blank(value)
    }
    output = []
    for constraint in constraints:
        classified = classify_constraint(
            constraint,
            available=constraint.metric_key in available_keys,
        )
        if classified != category:
            continue
        output.append(constraint)
    return tuple(output)


def summarize_decomposition_rows(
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
        summary.update(decomposition_summary_metrics(group_rows))
        output.append(_ordered(summary, output_columns))
    return output


def decomposition_summary_metrics(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute common Step 5E performance/safety/effort aggregates."""

    return {
        "row_count": len(rows),
        "mean_performance_score": _mean_column(rows, "performance_score"),
        "mean_rocof_abs_max": _mean_column(rows, "rocof_abs_max"),
        "mean_nadir_deviation": _mean_column(rows, "nadir_deviation"),
        "mean_settling_time_freq": _mean_column(rows, "settling_time_freq"),
        "mean_max_voltage_dev": _mean_column(rows, "max_voltage_dev"),
        "dynamic_safe_ratio": _bool_ratio(rows, "dynamic_safe"),
        "action_effort_safe_ratio": _bool_ratio(rows, "action_effort_safe"),
        "joint_safe_ratio": _bool_ratio(rows, "joint_safe"),
        "mean_dynamic_violation_severity": _mean_column(
            rows,
            "dynamic_violation_severity",
        ),
        "mean_action_effort_violation_severity": _mean_column(
            rows,
            "action_effort_violation_severity",
        ),
        "mean_joint_violation_severity": _mean_column(
            rows,
            "joint_violation_severity",
        ),
        "mean_normalized_control_effort": _mean_column(
            rows,
            "normalized_control_effort",
        ),
    }


def build_pareto_conflict_summary(
    candidate_surface_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Assess performance/dynamic/effort Pareto conflict by scenario."""

    base_rows = [
        row
        for row in candidate_surface_rows
        if _same_float(row.get("gamma_dynamic"), 1.0)
        and _same_float(row.get("gamma_effort"), 1.0)
    ]
    grouped: dict[tuple[float, float], list[Mapping[str, Any]]] = defaultdict(list)
    for row in base_rows:
        grouped[
            (_key_float(row.get("SCR")), _key_float(row.get("disturbance_mag")))
        ].append(row)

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
        effort_values = _numeric_values(rows, "normalized_control_effort")
        rocof_values = _numeric_values(rows, "rocof_abs_max")
        score_values = _numeric_values(rows, "performance_score")
        corr_effort_rocof = pearson_correlation(effort_values, rocof_values)
        corr_effort_score = pearson_correlation(effort_values, score_values)
        conflict_flag = (
            (not math.isnan(corr_effort_rocof) and corr_effort_rocof < -FLOAT_TOL)
            or (not math.isnan(corr_effort_score) and corr_effort_score < -FLOAT_TOL)
        )
        dynamic_equals_effort = same_action(best_dynamic, lowest_effort)
        performance_equals_dynamic = same_action(best_performance, best_dynamic)
        if conflict_flag:
            notes = (
                "Lower effort is associated with worse RoCoF and/or worse "
                "performance in this candidate grid."
            )
        elif dynamic_equals_effort:
            notes = "Lowest effort aligns with best dynamic-safety action."
        else:
            notes = "No negative effort-performance correlation detected."
        output.append(
            _ordered(
                {
                    "SCR": scr,
                    "disturbance_mag": disturbance,
                    "candidate_count": len(rows),
                    "pareto_front_size": len(front_indices),
                    "best_performance_action": action_from_row(best_performance),
                    "best_dynamic_safety_action": action_from_row(best_dynamic),
                    "lowest_effort_action": action_from_row(lowest_effort),
                    "best_dynamic_safety_equals_lowest_effort": dynamic_equals_effort,
                    "best_performance_equals_best_dynamic_safety": (
                        performance_equals_dynamic
                    ),
                    "correlation_effort_rocof_abs_max": corr_effort_rocof,
                    "correlation_effort_performance_score": corr_effort_score,
                    "conflict_flag": conflict_flag,
                    "notes": notes,
                },
                PARETO_CONFLICT_COLUMNS,
            )
        )
    return output


def pareto_front_indices(
    objectives: Sequence[Sequence[float]],
) -> tuple[int, ...]:
    """Return nondominated indices for minimization objectives."""

    front = []
    for index, current in enumerate(objectives):
        dominated = False
        for other_index, other in enumerate(objectives):
            if other_index == index:
                continue
            if dominates(other, current):
                dominated = True
                break
        if not dominated:
            front.append(index)
    return tuple(front)


def dominates(left: Sequence[float], right: Sequence[float]) -> bool:
    """Return True if left dominates right for minimization objectives."""

    return all(l <= r + FLOAT_TOL for l, r in zip(left, right)) and any(
        l < r - FLOAT_TOL for l, r in zip(left, right)
    )


def build_pairwise_vs_scalar_gamma(
    *,
    scalar_rows: Sequence[Mapping[str, Any]],
    selected_surface_rows: Sequence[Mapping[str, Any]],
    taxonomy_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Compare decomposed gamma with comparable scalar-gamma evaluations."""

    taxonomy_by_name = {
        str(row.get("constraint_name") or ""): str(row.get("category") or "")
        for row in taxonomy_rows
    }
    decomposed_by_key: dict[tuple[str, float, float, float], Mapping[str, Any]] = {}
    for row in selected_surface_rows:
        policy_gamma = _key_float(row.get("policy_gamma"))
        gamma_dynamic = _key_float(row.get("gamma_dynamic"))
        gamma_effort = _key_float(row.get("gamma_effort"))
        if not (_same_float(policy_gamma, gamma_dynamic) and _same_float(policy_gamma, gamma_effort)):
            continue
        key = (
            str(row.get("selector_type") or ""),
            _key_float(row.get("SCR")),
            _key_float(row.get("disturbance_mag")),
            policy_gamma,
        )
        decomposed_by_key[key] = row

    output: list[dict[str, Any]] = []
    for scalar in sorted(scalar_rows, key=scalar_sort_key):
        policy_gamma = _key_float(scalar.get("gamma"))
        key = (
            str(scalar.get("selector_type") or ""),
            _key_float(scalar.get("SCR")),
            _key_float(scalar.get("disturbance_mag")),
            policy_gamma,
        )
        decomposed = decomposed_by_key.get(key)
        if decomposed is None:
            continue
        scalar_worst = str(scalar.get("evaluated_worst_violation_name") or "")
        scalar_worst_category = taxonomy_by_name.get(scalar_worst, "")
        dominant = dominant_constraint_category(
            decomposed.get("dynamic_violation_severity"),
            decomposed.get("action_effort_violation_severity"),
        )
        row = {
            "selector_type": key[0],
            "SCR": key[1],
            "disturbance_mag": key[2],
            "policy_gamma": policy_gamma,
            "gamma_dynamic": decomposed.get("gamma_dynamic", ""),
            "gamma_effort": decomposed.get("gamma_effort", ""),
            "selected_J": decomposed.get("selected_J", ""),
            "selected_D": decomposed.get("selected_D", ""),
            "scalar_evaluated_safe": _as_bool(
                scalar.get("evaluated_overall_safe")
            ),
            "decomposed_dynamic_safe": _as_bool(decomposed.get("dynamic_safe")),
            "decomposed_action_effort_safe": _as_bool(
                decomposed.get("action_effort_safe")
            ),
            "decomposed_joint_safe": _as_bool(decomposed.get("joint_safe")),
            "scalar_violation_count": scalar.get("evaluated_violation_count", ""),
            "scalar_total_violation_severity": _optional_float(
                scalar.get("evaluated_total_violation_severity")
            ),
            "scalar_worst_violation_name": scalar_worst,
            "scalar_worst_violation_category": scalar_worst_category,
            "decomposed_dynamic_violation_severity": _optional_float(
                decomposed.get("dynamic_violation_severity")
            ),
            "decomposed_action_effort_violation_severity": _optional_float(
                decomposed.get("action_effort_violation_severity")
            ),
            "decomposed_joint_violation_severity": _optional_float(
                decomposed.get("joint_violation_severity")
            ),
            "scalar_result_dominated_by": dominant,
            "scalar_and_decomposed_joint_safe_match": _as_bool(
                scalar.get("evaluated_overall_safe")
            )
            == _as_bool(decomposed.get("joint_safe")),
        }
        output.append(_ordered(row, PAIRWISE_VS_SCALAR_COLUMNS))
    return output


def dominant_constraint_category(dynamic_severity: Any, action_severity: Any) -> str:
    """Return which decomposed severity dominates a scalar result."""

    dynamic_value = _optional_float(dynamic_severity)
    action_value = _optional_float(action_severity)
    dynamic_value = 0.0 if dynamic_value is None else dynamic_value
    action_value = 0.0 if action_value is None else action_value
    if dynamic_value <= FLOAT_TOL and action_value <= FLOAT_TOL:
        return "none"
    if dynamic_value > action_value + FLOAT_TOL:
        return DYNAMIC
    if action_value > dynamic_value + FLOAT_TOL:
        return ACTION_EFFORT
    return "mixed"


def render_key_findings_markdown(
    *,
    candidate_surface_rows: Sequence[Mapping[str, Any]],
    selected_surface_rows: Sequence[Mapping[str, Any]],
    summary_by_gamma_dynamic_effort: Sequence[Mapping[str, Any]],
    pareto_conflict_rows: Sequence[Mapping[str, Any]],
    pairwise_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Render Step 5E key findings answering the requested questions."""

    selected_count = len(selected_surface_rows)
    candidate_count = len(candidate_surface_rows)
    conflict_rows = [row for row in pareto_conflict_rows if _as_bool(row.get("conflict_flag"))]
    strongest_conflicts = sorted(
        conflict_rows,
        key=lambda row: (
            _optional_float(row.get("correlation_effort_rocof_abs_max")) or 0.0,
            _optional_float(row.get("correlation_effort_performance_score")) or 0.0,
            _key_float(row.get("SCR")),
            _key_float(row.get("disturbance_mag")),
        ),
    )[:5]
    dynamic_worst_counts = Counter(
        str(row.get("dynamic_worst_violation_name") or "none")
        for row in selected_surface_rows
        if not _as_bool(row.get("dynamic_safe"))
    )
    dominant_dynamic = _most_common(dynamic_worst_counts)
    d_rocof_corr = pearson_correlation(
        _numeric_values(candidate_surface_rows_at_base(candidate_surface_rows), "D"),
        _numeric_values(candidate_surface_rows_at_base(candidate_surface_rows), "rocof_abs_max"),
    )
    d_rocof_stats = conditional_d_rocof_stats(
        candidate_surface_rows_at_base(candidate_surface_rows)
    )
    effort_rocof_corr = pearson_correlation(
        _numeric_values(candidate_surface_rows_at_base(candidate_surface_rows), "normalized_control_effort"),
        _numeric_values(candidate_surface_rows_at_base(candidate_surface_rows), "rocof_abs_max"),
    )
    effort_score_corr = pearson_correlation(
        _numeric_values(candidate_surface_rows_at_base(candidate_surface_rows), "normalized_control_effort"),
        _numeric_values(candidate_surface_rows_at_base(candidate_surface_rows), "performance_score"),
    )
    gamma_dynamic_lines = gamma_axis_summary_lines(
        summary_by_gamma_dynamic_effort,
        axis="gamma_dynamic",
        metric="dynamic_safe_ratio",
    )
    gamma_effort_lines = gamma_axis_summary_lines(
        summary_by_gamma_dynamic_effort,
        axis="gamma_effort",
        metric="action_effort_safe_ratio",
    )
    high_joint_rows = [
        row
        for row in summary_by_gamma_dynamic_effort
        if _same_float(row.get("gamma_dynamic"), 2.0)
        and _same_float(row.get("gamma_effort"), 2.0)
    ]
    high_joint_ratio = (
        _optional_float(high_joint_rows[0].get("joint_safe_ratio"))
        if high_joint_rows
        else math.nan
    )
    scalar_matches = _bool_ratio(pairwise_rows, "scalar_and_decomposed_joint_safe_match")
    conflict_statement = (
        "conflicting"
        if conflict_rows
        else "not clearly conflicting under the current candidate grid"
    )
    lower_effort_rocof_statement = (
        "worsens RoCoF on average"
        if not math.isnan(effort_rocof_corr) and effort_rocof_corr < -FLOAT_TOL
        else "does not show a RoCoF penalty on average"
    )
    d_statement = d_rocof_statement(d_rocof_stats, d_rocof_corr)
    infeasible_statement = (
        "fully infeasible"
        if not math.isnan(high_joint_ratio) and high_joint_ratio <= FLOAT_TOL
        else "not fully infeasible, but more restrictive"
    )
    conflict_lines = [
        "- "
        f"SCR={_format_number(row.get('SCR'))}, disturbance_mag={_format_number(row.get('disturbance_mag'))}, "
        f"corr(effort, RoCoF)={_format_number(row.get('correlation_effort_rocof_abs_max'))}, "
        f"corr(effort, score)={_format_number(row.get('correlation_effort_performance_score'))}."
        for row in strongest_conflicts
    ] or ["- No scenario was flagged as an effort-dynamic conflict."]

    lines = [
        "# Gamma Decomposition Key Findings",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "This Step 5E analysis uses existing reduced-order closed-loop sweep and Step 5C/5D result tables only. No MATLAB/Simulink simulations were run.",
        "",
        "## A. Data Scope",
        "",
        f"1. Candidate-surface rows evaluated: {candidate_count}.",
        f"2. Selected-action surface rows evaluated: {selected_count}.",
        f"3. Pairwise scalar-gamma comparison rows: {len(pairwise_rows)} for scalar gamma values present in the 2D grid; scalar/decomposed joint-safe agreement ratio={_format_number(scalar_matches)}.",
        "",
        "## B. Direct Answers",
        "",
        f"1. Dynamic safety and action-effort safety are {conflict_statement} in this grid. Pareto conflict appears in {len(conflict_rows)}/{len(pareto_conflict_rows)} SCR/disturbance groups.",
        f"2. Lower control effort {lower_effort_rocof_statement}; corr(effort, RoCoF)={_format_number(effort_rocof_corr)}, corr(effort, score)={_format_number(effort_score_corr)}.",
        f"3. The dominant dynamic violation metric is `{dominant_dynamic}` among selected-action unsafe rows.",
        f"4. Does RoCoF worsen when D is reduced? {d_statement}.",
        "5. `gamma_effort` does not improve action-effort safe ratio by itself; it tightens action-effort limits, so satisfaction can only stay flat or fall for fixed selected actions.",
        "6. `gamma_dynamic` reduces or preserves dynamic safe ratio because it tightens dynamic limits; the observed axis summaries are:",
        *gamma_dynamic_lines,
        "7. At gamma_dynamic=2 and gamma_effort=2, joint safety is "
        f"{infeasible_statement}: joint_safe_ratio={_format_number(high_joint_ratio)}.",
        "8. Strongest conflict groups:",
        *conflict_lines,
        "9. The decomposed analysis supports a more valuable claim than scalar gamma alone because it separates dynamic-margin tightening from action-reserve conservativeness.",
        "10. The final paper should describe both: scalar gamma as the Step 5D baseline, and decomposed gamma as the clearer interpretation of the conflict.",
        "11. Further selector/model complexity is not needed for the current paper goal. The next step should be claim-evidence and figure synthesis, unless the goal changes to controller improvement.",
        "",
        "## C. Gamma Effort Axis",
        "",
        *gamma_effort_lines,
        "",
        "## D. Claim Boundary",
        "",
        "These are proxy constraints inside a reduced-order retrospective analysis. They are not official grid-code limits, hardware limits, or a certified online safety-aware controller validation.",
    ]
    return "\n".join(lines) + "\n"


def render_decomposition_doc_markdown(
    *,
    source_manifest_rows: Sequence[Mapping[str, Any]],
    taxonomy_rows: Sequence[Mapping[str, Any]],
    key_findings_markdown: str,
) -> str:
    """Render paper-side Step 5E documentation."""

    source_lines = [
        "- "
        f"`{row.get('source_file')}`: role={row.get('source_role')}, "
        f"rows={row.get('row_count')}, compatible={_yes_no(_as_bool(row.get('compatible')))}."
        for row in source_manifest_rows
    ]
    taxonomy_lines = [
        "- "
        f"`{row.get('constraint_name')}` -> {row.get('category')} "
        f"(`{row.get('metric_key')}`, {row.get('direction')}, base_limit={_format_number(row.get('base_limit'))})."
        for row in taxonomy_rows
    ]
    answer_lines = []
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
        "# Gamma Decomposition Analysis",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "## Purpose",
        "",
        "Step 5E decomposes the scalar proxy safety factor into a dynamic dimension and an action-effort dimension. The purpose is to test whether dynamic safety margins and action conservativeness are aligned or in conflict under the current finite J,D candidate grid.",
        "",
        "## Why Step 5E Was Needed After Step 5D",
        "",
        "Step 5D showed that gamma-sensitive selectors changed selected J,D actions, reduced control effort at higher gamma, and worsened performance metrics such as RoCoF and score. It also showed that higher scalar gamma did not automatically improve proxy safety satisfaction. The hidden problem was that one scalar gamma mixed two meanings: stricter dynamic response limits and lower action-effort reserve use.",
        "",
        "## Data Source Used",
        "",
        *source_lines,
        "",
        "This step uses existing reduced-order result tables only. No new simulation, interpolation, MATLAB execution, or Simulink model change is performed.",
        "",
        "## Constraint Taxonomy",
        "",
        *taxonomy_lines,
        "",
        "## Gamma Definitions",
        "",
        "- `gamma_dynamic` tightens dynamic constraints: RoCoF, nadir, voltage deviation, and frequency settling time.",
        "- `gamma_effort` tightens action-effort constraints: J effort, D effort, and delta action-jump proxies only if those delta columns are available.",
        "- Joint proxy safety is `dynamic_safe AND action_effort_safe`.",
        "",
        "## Candidate-Level Analysis",
        "",
        "Every row of `closed_loop_jd_sweep_summary.csv` is evaluated across the 4 x 4 `gamma_dynamic` and `gamma_effort` grid. This creates a candidate-level surface for dynamic safety, action-effort safety, joint safety, violation severity, and normalized control effort.",
        "",
        "## Selected-Action Analysis",
        "",
        "Every selected action in `gamma_sensitive_schedules.csv` is mapped back to existing closed-loop J,D sweep metrics by exact `SCR`, `disturbance_mag`, `J=selected_J`, and `D=selected_D`. Each selected action is then evaluated across the same 2D gamma grid.",
        "",
        "## Pareto Conflict Analysis",
        "",
        "For each SCR/disturbance group at gamma_dynamic=1 and gamma_effort=1, the candidate grid is checked for nondominated candidates over performance score, RoCoF, and normalized control effort. A conflict is flagged when lower control effort is associated with worse RoCoF or worse performance.",
        "",
        "## Key Interpretation",
        "",
        *answer_lines,
        "",
        "## Limitations",
        "",
        "- Proxy constraints are not official grid-code or hardware limits.",
        "- This does not validate hardware safety.",
        "- This does not run new simulations.",
        "- This does not introduce advanced AI.",
        "- Decomposed gamma is an interpretive analysis of safety dimensions, not a certified controller.",
        "- Delta J/D action-jump constraints are recorded as unavailable when current tables do not contain delta columns.",
        "",
        "## What This Step Can Claim",
        "",
        "- It separates dynamic proxy constraints from action-effort proxy constraints.",
        "- It evaluates a 2D gamma surface using existing reduced-order sweep and schedule data.",
        "- It quantifies whether lower action effort aligns with or conflicts with dynamic frequency response in the current candidate grid.",
        "- It clarifies why scalar gamma alone can hide the mechanism behind safety/performance/conservativeness trade-offs.",
        "",
        "## What This Step Cannot Claim",
        "",
        "- It cannot claim grid-code compliance.",
        "- It cannot claim hardware-safe converter operation.",
        "- It cannot claim formal safety guarantees.",
        "- It cannot claim fully online safety-aware controller validation.",
        "- It cannot claim that higher gamma improves safety satisfaction unless the decomposed metrics support that specific statement.",
        "",
        "## Recommendation For Next Step",
        "",
        "Proceed to claim-evidence and figure synthesis. More selector or model complexity is not needed for the current research goal unless the project changes from explanation to controller improvement.",
    ]
    return "\n".join(lines) + "\n"


def metrics_from_sweep_row(
    row: Mapping[str, Any],
    *,
    score_column: str,
) -> dict[str, Any]:
    """Extract metric keys used by safety and summaries."""

    metrics = {
        "performance_score": row.get(score_column, ""),
        "rocof_abs_max": row.get("rocof_abs_max", ""),
        "nadir": row.get("nadir", ""),
        "nadir_deviation": row.get("nadir_deviation", ""),
        "settling_time_freq": row.get("settling_time_freq", ""),
        "max_voltage_dev": row.get("max_voltage_dev", ""),
        "status": row.get("status", ""),
        "case_id": row.get("case_id", ""),
        "raw_json_path": row.get("raw_json_path", ""),
    }
    error = row.get("error_message")
    if not _blank(error):
        metrics["error"] = error
    return metrics


def action_metadata_from_row(
    row: Mapping[str, Any],
    *,
    j_value: float,
    d_value: float,
) -> dict[str, Any]:
    """Build available action metadata without inventing unavailable deltas."""

    metadata = {"J": j_value, "D": d_value}
    for key in ("delta_J_abs", "delta_D_abs"):
        if key in row and not _blank(row.get(key)):
            metadata[key] = row.get(key)
    return metadata


def nadir_deviation_from_metrics(metrics: Mapping[str, Any]) -> float:
    """Return nadir deviation, deriving from 50 Hz if absent."""

    direct = _optional_float(metrics.get("nadir_deviation"))
    if direct is not None:
        return direct
    nadir = _optional_float(metrics.get("nadir"))
    if nadir is None:
        return math.nan
    return abs(50.0 - nadir)


def dynamic_rows_by_action_key(
    sweep_rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[float, float, float, float], Mapping[str, Any]]:
    """Index closed-loop sweep rows by exact SCR/disturbance/J/D."""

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


def infer_candidate_grid_bounds(
    sweep_rows: Sequence[Mapping[str, Any]],
) -> dict[str, tuple[float, float]]:
    """Infer global J and D min/max from the candidate grid."""

    bounds: dict[str, tuple[float, float]] = {}
    for column in ("J", "D"):
        values = [_required_float(row.get(column), column) for row in sweep_rows]
        if values:
            bounds[column] = (min(values), max(values))
    return bounds


def normalized_action_effort(
    j_value: float,
    d_value: float,
    grid_bounds: Mapping[str, tuple[float, float]],
) -> float:
    """Return normalized average J/D effort over the inferred grid."""

    j_position = normalized_position(j_value, grid_bounds.get("J"))
    d_position = normalized_position(d_value, grid_bounds.get("D"))
    if math.isnan(j_position) or math.isnan(d_position):
        return math.nan
    return 0.5 * (j_position + d_position)


def normalized_position(value: float, bounds: tuple[float, float] | None) -> float:
    """Return 0..1 grid position for a scalar value."""

    if bounds is None:
        return math.nan
    lower, upper = bounds
    if math.isclose(upper, lower):
        return math.nan
    return (value - lower) / (upper - lower)


def dynamic_result_id(
    row: Mapping[str, Any],
    *,
    selected_j: float,
    selected_d: float,
) -> str:
    """Return stable dynamic-result identity."""

    case_id = row.get("case_id")
    if not _blank(case_id):
        return str(case_id)
    raw_path = row.get("raw_json_path")
    if not _blank(raw_path):
        return str(raw_path)
    return action_tuple(selected_j, selected_d)


def action_tuple(j_value: Any, d_value: Any) -> str:
    """Format a J,D action as a stable string."""

    return f"({_format_number(j_value)}, {_format_number(d_value)})"


def action_from_row(row: Mapping[str, Any]) -> str:
    """Return formatted action tuple from a candidate/surface row."""

    return action_tuple(row.get("J", row.get("selected_J")), row.get("D", row.get("selected_D")))


def same_action(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    """Return True when two rows have the same J,D or selected_J,D action."""

    left_j = left.get("J", left.get("selected_J"))
    left_d = left.get("D", left.get("selected_D"))
    right_j = right.get("J", right.get("selected_J"))
    right_d = right.get("D", right.get("selected_D"))
    return _same_float(left_j, right_j) and _same_float(left_d, right_d)


def worst_violation_name(
    left: tuple[str, float],
    right: tuple[str, float],
) -> str:
    """Return the worse violation name from two aggregate evaluations."""

    left_name, left_severity = left
    right_name, right_severity = right
    if not left_name and not right_name:
        return ""
    if right_severity > left_severity:
        return right_name
    return left_name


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


def conditional_d_rocof_stats(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Assess D/RoCoF direction within fixed SCR, disturbance, and J groups."""

    grouped: dict[tuple[float, float, float], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                _key_float(row.get("SCR")),
                _key_float(row.get("disturbance_mag")),
                _key_float(row.get("J")),
            )
        ].append(row)

    correlations = []
    monotonic_nonincreasing = 0
    group_count = 0
    for group_rows in grouped.values():
        if len({_key_float(row.get("D")) for row in group_rows}) < 2:
            continue
        ordered = sorted(group_rows, key=lambda row: _key_float(row.get("D")))
        corr = pearson_correlation(
            _numeric_values(ordered, "D"),
            _numeric_values(ordered, "rocof_abs_max"),
        )
        if not math.isnan(corr):
            correlations.append(corr)
        rocof_values = [
            _required_float(row.get("rocof_abs_max"), "rocof_abs_max")
            for row in ordered
        ]
        if all(
            right <= left + FLOAT_TOL
            for left, right in zip(rocof_values, rocof_values[1:])
        ):
            monotonic_nonincreasing += 1
        group_count += 1

    return {
        "group_count": group_count,
        "negative_correlation_count": sum(
            1 for value in correlations if value < -FLOAT_TOL
        ),
        "mean_correlation": _mean(correlations),
        "monotonic_nonincreasing_count": monotonic_nonincreasing,
    }


def d_rocof_statement(stats: Mapping[str, Any], global_corr: float) -> str:
    """Render a careful D/RoCoF interpretation."""

    group_count = int(_optional_float(stats.get("group_count")) or 0)
    negative_count = int(_optional_float(stats.get("negative_correlation_count")) or 0)
    monotonic_count = int(_optional_float(stats.get("monotonic_nonincreasing_count")) or 0)
    mean_corr = _optional_float(stats.get("mean_correlation"))
    if group_count and negative_count == group_count:
        return (
            "Yes within fixed SCR/disturbance/J groups: "
            f"{negative_count}/{group_count} D-RoCoF correlations are negative "
            f"and {monotonic_count}/{group_count} groups are monotonic "
            f"nonincreasing as D rises; mean conditional corr={_format_number(mean_corr)} "
            f"(global corr(D, RoCoF)={_format_number(global_corr)})"
        )
    if not math.isnan(global_corr) and global_corr < -FLOAT_TOL:
        return (
            "Directionally yes in the global candidate table, but the evidence is "
            f"weaker than the conditional check; global corr(D, RoCoF)="
            f"{_format_number(global_corr)}"
        )
    return "Not clearly from the current data."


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


def pearson_correlation(left: Sequence[float], right: Sequence[float]) -> float:
    """Return Pearson correlation, or NaN when undefined."""

    pairs = [
        (float(x), float(y))
        for x, y in zip(left, right)
        if math.isfinite(float(x)) and math.isfinite(float(y))
    ]
    if len(pairs) < 2:
        return math.nan
    xs = [x for x, _ in pairs]
    ys = [y for _, y in pairs]
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    x_var = sum((x - x_mean) ** 2 for x in xs)
    y_var = sum((y - y_mean) ** 2 for y in ys)
    if x_var <= FLOAT_TOL or y_var <= FLOAT_TOL:
        return math.nan
    cov = sum((x - x_mean) * (y - y_mean) for x, y in pairs)
    return cov / math.sqrt(x_var * y_var)


def find_score_column(columns: Sequence[str]) -> str:
    """Return the first supported performance score column."""

    for column in PERFORMANCE_SCORE_COLUMNS:
        if column in columns:
            return column
    return ""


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
    """Write rows to CSV with stable column order."""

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
    """Write UTF-8 text."""

    text_path = Path(path)
    text_path.parent.mkdir(parents=True, exist_ok=True)
    text_path.write_text(text, encoding="utf-8")


def scalar_sort_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    """Stable sort key for scalar gamma rows."""

    return (
        str(row.get("selector_type") or ""),
        _key_float(row.get("SCR")),
        _key_float(row.get("disturbance_mag")),
        _key_float(row.get("gamma")),
    )


def _severity_sum(left: Any, right: Any) -> float:
    left_value = _optional_float(left)
    right_value = _optional_float(right)
    left_value = 0.0 if left_value is None else left_value
    right_value = 0.0 if right_value is None else right_value
    if math.isinf(left_value) or math.isinf(right_value):
        return math.inf
    return left_value + right_value


def _mean_column(rows: Sequence[Mapping[str, Any]], column: str) -> float:
    return _mean(_numeric_values(rows, column))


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
) -> float:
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


def _most_common(counter: Counter[str]) -> str:
    if not counter:
        return "none"
    return sorted(counter.items(), key=lambda item: (-item[1], item[0]))[0][0]


__all__ = [
    "ACTION_EFFORT",
    "CANDIDATE_SURFACE_COLUMNS",
    "CONSTRAINT_TAXONOMY_COLUMNS",
    "DEFAULT_CANDIDATE_SURFACE_CSV",
    "DEFAULT_CONSTRAINT_TAXONOMY_CSV",
    "DEFAULT_DOC_MD",
    "DEFAULT_GAMMA_DYNAMIC_VALUES",
    "DEFAULT_GAMMA_EFFORT_VALUES",
    "DEFAULT_KEY_FINDINGS_MD",
    "DEFAULT_PAIRWISE_VS_SCALAR_GAMMA_CSV",
    "DEFAULT_PARETO_CONFLICT_SUMMARY_CSV",
    "DEFAULT_SELECTED_ACTION_SURFACE_CSV",
    "DEFAULT_SOURCE_MANIFEST_CSV",
    "DYNAMIC",
    "GammaDecompositionAnalysisConfig",
    "GammaDecompositionAnalysisResult",
    "GammaDecompositionInputTables",
    "PAIRWISE_VS_SCALAR_COLUMNS",
    "PARETO_CONFLICT_COLUMNS",
    "SELECTED_ACTION_SURFACE_COLUMNS",
    "SUMMARY_BY_DISTURBANCE_GAMMA_DYNAMIC_EFFORT_COLUMNS",
    "SUMMARY_BY_GAMMA_DYNAMIC_EFFORT_COLUMNS",
    "SUMMARY_BY_SCR_GAMMA_DYNAMIC_EFFORT_COLUMNS",
    "SUMMARY_BY_SELECTOR_GAMMA_DYNAMIC_EFFORT_COLUMNS",
    "UNAVAILABLE",
    "build_candidate_gamma_surface",
    "build_constraint_taxonomy",
    "build_pairwise_vs_scalar_gamma",
    "build_pareto_conflict_summary",
    "build_selected_action_gamma_surface",
    "classify_constraint",
    "decomposition_summary_metrics",
    "dominant_constraint_category",
    "evaluate_decomposed_safety",
    "load_gamma_decomposition_input_tables",
    "pareto_front_indices",
    "pearson_correlation",
    "render_decomposition_doc_markdown",
    "render_key_findings_markdown",
    "run_gamma_decomposition_analysis",
    "summarize_decomposition_rows",
]
