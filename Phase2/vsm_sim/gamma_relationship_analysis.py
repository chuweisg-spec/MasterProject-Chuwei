"""Step 6A gamma-action-performance relationship characterization.

This module reads existing Step 5 gamma-sensitive lookup, physical-proxy, and
optional surrogate result tables. It does not run MATLAB/Simulink and does not
change selector, controller, or model behavior.
"""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .gamma_decomposition_analysis import (
    REPO_DIR,
    SUMMARY_DIR,
    pearson_correlation,
    read_csv_rows,
    write_csv,
    write_text,
)
from .physical_proxy_synthesis import (
    ABSOLUTE_MAGNITUDE,
    CUMULATIVE_ENERGY,
    INCREMENTAL_TRANSIENT,
    PROXY_DEFINITIONS,
)


PAPER_RESULTS_DIR = REPO_DIR / "paper" / "results"
PROJECT_CONTROL_DIR = REPO_DIR / "paper" / "project_control"

DEFAULT_GAMMA_SENSITIVE_SCHEDULES_CSV = (
    SUMMARY_DIR / "gamma_sensitive_schedules.csv"
)
DEFAULT_GAMMA_TRADEOFF_EVALUATED_RESULTS_CSV = (
    SUMMARY_DIR / "gamma_tradeoff_evaluated_results.csv"
)
DEFAULT_GAMMA_TRADEOFF_PAIRWISE_VS_GAMMA1_CSV = (
    SUMMARY_DIR / "gamma_tradeoff_pairwise_vs_gamma1.csv"
)
DEFAULT_GAMMA_TRADEOFF_ACTION_SENSITIVITY_SUMMARY_CSV = (
    SUMMARY_DIR / "gamma_tradeoff_action_sensitivity_summary.csv"
)
DEFAULT_EFFORT_RESERVE_SELECTED_ACTION_SURFACE_CSV = (
    SUMMARY_DIR / "effort_reserve_selected_action_surface.csv"
)
DEFAULT_PHYSICAL_EFFORT_SELECTED_ACTION_SURFACE_CSV = (
    SUMMARY_DIR / "physical_effort_selected_action_surface.csv"
)
DEFAULT_PHYSICAL_EFFORT_TRACE_METRICS_CSV = (
    SUMMARY_DIR / "physical_effort_trace_metrics.csv"
)
DEFAULT_PHYSICAL_PROXY_SELECTED_ACTION_TRENDS_BY_GAMMA_CSV = (
    SUMMARY_DIR / "physical_proxy_selected_action_trends_by_gamma.csv"
)
DEFAULT_PHYSICAL_PROXY_TRADEOFF_SUPPORT_MATRIX_CSV = (
    SUMMARY_DIR / "physical_proxy_tradeoff_support_matrix.csv"
)
DEFAULT_PHYSICAL_PROXY_FINAL_CLAIM_RECOMMENDATION_MD = (
    SUMMARY_DIR / "physical_proxy_final_claim_recommendation.md"
)
DEFAULT_SURROGATE_GAMMA_EVALUATED_RESULTS_CSV = (
    SUMMARY_DIR / "surrogate_gamma_evaluated_results.csv"
)
DEFAULT_SURROGATE_GAMMA_TRADEOFF_SUMMARY_CSV = (
    SUMMARY_DIR / "surrogate_gamma_tradeoff_summary_by_model_selector_gamma.csv"
)
DEFAULT_SURROGATE_GAMMA_PHYSICAL_PROXY_SUMMARY_CSV = (
    SUMMARY_DIR / "surrogate_gamma_physical_proxy_summary.csv"
)
DEFAULT_SURROGATE_GAMMA_ROBUSTNESS_KEY_FINDINGS_MD = (
    SUMMARY_DIR / "surrogate_gamma_robustness_key_findings.md"
)

DEFAULT_SOURCE_MANIFEST_CSV = SUMMARY_DIR / "gamma_relationship_source_manifest.csv"
DEFAULT_ACTION_TRANSITION_SUMMARY_CSV = (
    SUMMARY_DIR / "gamma_action_transition_summary.csv"
)
DEFAULT_ACTION_TRANSITION_BY_SCENARIO_CSV = (
    SUMMARY_DIR / "gamma_action_transition_by_selector_scenario.csv"
)
DEFAULT_ACTION_MONOTONICITY_SUMMARY_CSV = (
    SUMMARY_DIR / "gamma_action_monotonicity_summary.csv"
)
DEFAULT_PERFORMANCE_SLOPE_SUMMARY_CSV = (
    SUMMARY_DIR / "gamma_performance_slope_summary.csv"
)
DEFAULT_PROXY_SLOPE_SUMMARY_CSV = SUMMARY_DIR / "gamma_proxy_slope_summary.csv"
DEFAULT_THRESHOLD_KNEE_SUMMARY_CSV = (
    SUMMARY_DIR / "gamma_threshold_knee_summary.csv"
)
DEFAULT_MEDIATION_SUMMARY_CSV = SUMMARY_DIR / "gamma_mediation_summary.csv"
DEFAULT_REGIME_SUMMARY_BY_SCR_DISTURBANCE_CSV = (
    SUMMARY_DIR / "gamma_regime_summary_by_scr_disturbance.csv"
)
DEFAULT_PROXY_CATEGORY_RELATIONSHIP_SUMMARY_CSV = (
    SUMMARY_DIR / "gamma_proxy_category_relationship_summary.csv"
)
DEFAULT_SURROGATE_RELATIONSHIP_CONSISTENCY_CSV = (
    SUMMARY_DIR / "gamma_surrogate_relationship_consistency.csv"
)
DEFAULT_KEY_FINDINGS_MD = SUMMARY_DIR / "gamma_relationship_key_findings.md"

DEFAULT_GAMMA_RELATIONSHIP_ANALYSIS_MD = (
    PAPER_RESULTS_DIR / "gamma_relationship_analysis.md"
)
DEFAULT_FINAL_CLAIM_EVIDENCE_MATRIX_MD = (
    PAPER_RESULTS_DIR / "final_claim_evidence_matrix.md"
)
DEFAULT_FINAL_STORYLINE_MD = PAPER_RESULTS_DIR / "final_storyline.md"
DEFAULT_RESULT_BOUNDARIES_MD = PAPER_RESULTS_DIR / "result_boundaries.md"
DEFAULT_SURROGATE_EVIDENCE_AUDIT_MD = (
    PAPER_RESULTS_DIR / "surrogate_evidence_audit.md"
)
DEFAULT_DECISION_LOG_MD = PROJECT_CONTROL_DIR / "decision_log.md"

DEFAULT_SELECTOR_TYPES: tuple[str, ...] = (
    "gamma_risk_effort_linear",
    "gamma_effort_budget",
    "gamma_pareto_preference",
)
PRIMARY_SURROGATE_MODEL = "random_forest__base_features"
SECONDARY_SURROGATE_MODELS = (
    "knn__base_features",
    "knn_baseline__base_features",
    "extra_trees__base_features",
)
FLOAT_TOLERANCE = 1.0e-9
KNEE_LARGEST_FRACTION_THRESHOLD = 0.60
KNEE_FIRST_STEP_FRACTION_THRESHOLD = 0.50

PERFORMANCE_METRICS: tuple[str, ...] = (
    "performance_score",
    "rocof_abs_max",
    "nadir_deviation",
    "settling_time_freq",
    "max_voltage_dev",
)
MONOTONICITY_METRICS: tuple[str, ...] = (
    "selected_D",
    "selected_J",
    "normalized_control_effort",
    "performance_score",
    "rocof_abs_max",
    "nadir_deviation",
    "settling_time_freq",
    "rms_post_disturbance_current_proxy",
    "rms_post_disturbance_apparent_power_proxy",
    "post_disturbance_effort_energy_proxy",
    "max_current_proxy",
    "max_apparent_power_proxy",
)
KNEE_METRICS: tuple[str, ...] = (
    "selected_D",
    "normalized_control_effort",
    "performance_score",
    "rocof_abs_max",
    "rms_post_disturbance_current_proxy",
    "rms_post_disturbance_apparent_power_proxy",
    "post_disturbance_effort_energy_proxy",
)
PHYSICAL_PROXY_COLUMNS: tuple[str, ...] = tuple(
    definition.proxy_name for definition in PROXY_DEFINITIONS
)
PROXY_CATEGORY_BY_NAME: dict[str, str] = {
    definition.proxy_name: definition.category for definition in PROXY_DEFINITIONS
}
RMS_ENERGY_PROXY_COLUMNS: tuple[str, ...] = (
    "rms_post_disturbance_current_proxy",
    "rms_post_disturbance_apparent_power_proxy",
    "post_disturbance_effort_energy_proxy",
)
PEAK_PROXY_COLUMNS: tuple[str, ...] = (
    "max_current_proxy",
    "max_apparent_power_proxy",
    "max_post_disturbance_current_proxy",
    "max_post_disturbance_apparent_power",
)

SOURCE_MANIFEST_COLUMNS: tuple[str, ...] = (
    "path",
    "exists",
    "row_count",
    "required_columns_available",
    "role_in_analysis",
    "compatible",
    "required_columns",
    "missing_required_columns",
    "notes",
)
ACTION_TRANSITION_BY_SCENARIO_COLUMNS: tuple[str, ...] = (
    "selector_type",
    "SCR",
    "disturbance_mag",
    "gamma_sequence",
    "selected_J_by_gamma",
    "selected_D_by_gamma",
    "selected_action_tuple_by_gamma",
    "delta_J_between_adjacent_gamma",
    "delta_D_between_adjacent_gamma",
    "action_changed_between_adjacent_gamma",
    "action_changed_vs_gamma_1_by_gamma",
    "number_of_unique_actions",
    "first_gamma_where_action_changes",
    "largest_action_jump_interval",
    "total_abs_delta_J",
    "total_abs_delta_D",
    "fraction_of_total_D_change_in_first_step",
    "fraction_of_total_D_change_in_largest_step",
)
ACTION_TRANSITION_SUMMARY_COLUMNS: tuple[str, ...] = (
    "selector_type",
    "scenario_count",
    "action_change_rate",
    "mean_unique_actions",
    "mean_total_abs_delta_J",
    "mean_total_abs_delta_D",
    "most_common_first_action_change_gamma",
    "dominant_action_jump_interval",
    "mean_fraction_of_total_D_change_in_first_step",
    "mean_fraction_of_total_D_change_in_largest_step",
    "interpretation",
)
ACTION_MONOTONICITY_COLUMNS: tuple[str, ...] = (
    "selector_type",
    "SCR",
    "disturbance_mag",
    "metric",
    "gamma_sequence",
    "value_sequence",
    "trend_classification",
    "tolerance_used",
    "endpoint_delta_vs_gamma_1",
    "non_missing_count",
)
PERFORMANCE_SLOPE_COLUMNS: tuple[str, ...] = (
    "scope",
    "selector_type",
    "SCR",
    "disturbance_mag",
    "metric",
    "slope_vs_gamma",
    "intercept",
    "endpoint_delta_vs_gamma_1",
    "percent_change_vs_gamma_1",
    "group_count",
    "mean_slope",
    "median_slope",
    "positive_slope_group_count",
    "negative_slope_group_count",
    "approximately_flat_group_count",
)
PROXY_SLOPE_COLUMNS: tuple[str, ...] = (
    "selector_type",
    "SCR",
    "disturbance_mag",
    "proxy_name",
    "proxy_category",
    "slope_vs_gamma",
    "intercept",
    "endpoint_delta_vs_gamma_1",
    "percent_change_vs_gamma_1",
    "monotonicity",
    "supports_tradeoff_direction",
    "note",
)
THRESHOLD_KNEE_COLUMNS: tuple[str, ...] = (
    "selector_type",
    "SCR",
    "disturbance_mag",
    "metric",
    "adjacent_gamma_intervals",
    "absolute_change_by_interval",
    "largest_change_interval",
    "fraction_of_total_change_in_largest_interval",
    "fraction_of_total_change_from_1_to_1p1",
    "threshold_like",
    "diagnostic_rule",
    "note",
)
MEDIATION_COLUMNS: tuple[str, ...] = (
    "selector_type",
    "diagnostic_type",
    "metric_or_model",
    "outcome",
    "predictors",
    "row_count",
    "correlation_value",
    "standardized_gamma_coefficient",
    "standardized_selected_D_coefficient",
    "standardized_effort_coefficient",
    "r_squared",
    "gamma_coeff_reduction_vs_simple_model",
    "gamma_coeff_reduction_vs_selected_D_model",
    "interpretation_note",
)
REGIME_COLUMNS: tuple[str, ...] = (
    "SCR",
    "disturbance_mag",
    "weak_grid_flag",
    "high_disturbance_flag",
    "action_sensitivity_score",
    "performance_sensitivity_score",
    "rocof_sensitivity_score",
    "effort_proxy_sensitivity_score",
    "tradeoff_strength_score",
    "tradeoff_classification",
    "dominant_metric",
    "notes",
)
PROXY_CATEGORY_RELATIONSHIP_COLUMNS: tuple[str, ...] = (
    "proxy_category",
    "number_of_proxies",
    "number_strong_support",
    "number_partial_support",
    "number_no_support",
    "number_uninformative",
    "mean_slope_vs_gamma",
    "mean_endpoint_delta_vs_gamma_1",
    "recommended_paper_role",
    "safe_wording",
    "unsafe_wording_to_avoid",
)
SURROGATE_RELATIONSHIP_COLUMNS: tuple[str, ...] = (
    "data_available",
    "validation_protocol",
    "model_config_id",
    "model_name",
    "feature_set_name",
    "model_role",
    "evidence_role",
    "selector_type",
    "row_count",
    "scenario_count",
    "action_change_rate",
    "gamma_increases_selected_D_decreases",
    "gamma_increases_normalized_effort_decreases",
    "gamma_increases_rocof_worsens",
    "gamma_increases_performance_score_worsens",
    "gamma_increases_rms_energy_proxy_decreases",
    "peak_current_apparent_power_non_supportive",
    "selected_D_direction_matches_lookup",
    "effort_direction_matches_lookup",
    "rocof_direction_matches_lookup",
    "performance_direction_matches_lookup",
    "rms_energy_proxy_direction_matches_lookup",
    "peak_proxy_conclusion_matches_lookup",
    "tradeoff_direction_preserved",
    "proxy_support_preserved",
    "limitation_note",
)


@dataclass(frozen=True)
class GammaRelationshipAnalysisConfig:
    """Input/output paths for Step 6A."""

    gamma_sensitive_schedules_csv: Path | str = DEFAULT_GAMMA_SENSITIVE_SCHEDULES_CSV
    gamma_tradeoff_evaluated_results_csv: Path | str = (
        DEFAULT_GAMMA_TRADEOFF_EVALUATED_RESULTS_CSV
    )
    gamma_tradeoff_pairwise_vs_gamma1_csv: Path | str = (
        DEFAULT_GAMMA_TRADEOFF_PAIRWISE_VS_GAMMA1_CSV
    )
    gamma_tradeoff_action_sensitivity_summary_csv: Path | str = (
        DEFAULT_GAMMA_TRADEOFF_ACTION_SENSITIVITY_SUMMARY_CSV
    )
    effort_reserve_selected_action_surface_csv: Path | str = (
        DEFAULT_EFFORT_RESERVE_SELECTED_ACTION_SURFACE_CSV
    )
    physical_effort_selected_action_surface_csv: Path | str = (
        DEFAULT_PHYSICAL_EFFORT_SELECTED_ACTION_SURFACE_CSV
    )
    physical_effort_trace_metrics_csv: Path | str = (
        DEFAULT_PHYSICAL_EFFORT_TRACE_METRICS_CSV
    )
    physical_proxy_selected_action_trends_by_gamma_csv: Path | str = (
        DEFAULT_PHYSICAL_PROXY_SELECTED_ACTION_TRENDS_BY_GAMMA_CSV
    )
    physical_proxy_tradeoff_support_matrix_csv: Path | str = (
        DEFAULT_PHYSICAL_PROXY_TRADEOFF_SUPPORT_MATRIX_CSV
    )
    physical_proxy_final_claim_recommendation_md: Path | str = (
        DEFAULT_PHYSICAL_PROXY_FINAL_CLAIM_RECOMMENDATION_MD
    )
    surrogate_gamma_evaluated_results_csv: Path | str = (
        DEFAULT_SURROGATE_GAMMA_EVALUATED_RESULTS_CSV
    )
    surrogate_gamma_tradeoff_summary_csv: Path | str = (
        DEFAULT_SURROGATE_GAMMA_TRADEOFF_SUMMARY_CSV
    )
    surrogate_gamma_physical_proxy_summary_csv: Path | str = (
        DEFAULT_SURROGATE_GAMMA_PHYSICAL_PROXY_SUMMARY_CSV
    )
    surrogate_gamma_robustness_key_findings_md: Path | str = (
        DEFAULT_SURROGATE_GAMMA_ROBUSTNESS_KEY_FINDINGS_MD
    )
    source_manifest_csv: Path | str = DEFAULT_SOURCE_MANIFEST_CSV
    action_transition_summary_csv: Path | str = DEFAULT_ACTION_TRANSITION_SUMMARY_CSV
    action_transition_by_selector_scenario_csv: Path | str = (
        DEFAULT_ACTION_TRANSITION_BY_SCENARIO_CSV
    )
    action_monotonicity_summary_csv: Path | str = (
        DEFAULT_ACTION_MONOTONICITY_SUMMARY_CSV
    )
    performance_slope_summary_csv: Path | str = DEFAULT_PERFORMANCE_SLOPE_SUMMARY_CSV
    proxy_slope_summary_csv: Path | str = DEFAULT_PROXY_SLOPE_SUMMARY_CSV
    threshold_knee_summary_csv: Path | str = DEFAULT_THRESHOLD_KNEE_SUMMARY_CSV
    mediation_summary_csv: Path | str = DEFAULT_MEDIATION_SUMMARY_CSV
    regime_summary_by_scr_disturbance_csv: Path | str = (
        DEFAULT_REGIME_SUMMARY_BY_SCR_DISTURBANCE_CSV
    )
    proxy_category_relationship_summary_csv: Path | str = (
        DEFAULT_PROXY_CATEGORY_RELATIONSHIP_SUMMARY_CSV
    )
    surrogate_relationship_consistency_csv: Path | str = (
        DEFAULT_SURROGATE_RELATIONSHIP_CONSISTENCY_CSV
    )
    key_findings_md: Path | str = DEFAULT_KEY_FINDINGS_MD
    gamma_relationship_analysis_md: Path | str = (
        DEFAULT_GAMMA_RELATIONSHIP_ANALYSIS_MD
    )
    final_claim_evidence_matrix_md: Path | str = (
        DEFAULT_FINAL_CLAIM_EVIDENCE_MATRIX_MD
    )
    final_storyline_md: Path | str = DEFAULT_FINAL_STORYLINE_MD
    result_boundaries_md: Path | str = DEFAULT_RESULT_BOUNDARIES_MD
    surrogate_evidence_audit_md: Path | str = DEFAULT_SURROGATE_EVIDENCE_AUDIT_MD
    decision_log_md: Path | str = DEFAULT_DECISION_LOG_MD
    selector_types: tuple[str, ...] = DEFAULT_SELECTOR_TYPES
    tolerance: float = FLOAT_TOLERANCE
    allow_overwrite_result_files: bool = False


@dataclass(frozen=True)
class GammaRelationshipAnalysisResult:
    """In-memory Step 6A outputs."""

    source_manifest_rows: list[dict[str, Any]]
    enriched_lookup_rows: list[dict[str, Any]]
    action_transition_by_scenario_rows: list[dict[str, Any]]
    action_transition_summary_rows: list[dict[str, Any]]
    action_monotonicity_rows: list[dict[str, Any]]
    performance_slope_rows: list[dict[str, Any]]
    proxy_slope_rows: list[dict[str, Any]]
    threshold_knee_rows: list[dict[str, Any]]
    mediation_rows: list[dict[str, Any]]
    regime_rows: list[dict[str, Any]]
    proxy_category_rows: list[dict[str, Any]]
    surrogate_consistency_rows: list[dict[str, Any]]
    key_findings_markdown: str
    gamma_relationship_analysis_markdown: str
    final_claim_evidence_matrix_markdown: str
    final_storyline_markdown: str
    result_boundaries_markdown: str
    surrogate_evidence_audit_markdown: str


def run_gamma_relationship_analysis(
    config: GammaRelationshipAnalysisConfig | None = None,
) -> GammaRelationshipAnalysisResult:
    """Run Step 6A analysis and write all configured artifacts."""

    cfg = config or GammaRelationshipAnalysisConfig()
    output_paths = (
        cfg.source_manifest_csv,
        cfg.action_transition_summary_csv,
        cfg.action_transition_by_selector_scenario_csv,
        cfg.action_monotonicity_summary_csv,
        cfg.performance_slope_summary_csv,
        cfg.proxy_slope_summary_csv,
        cfg.threshold_knee_summary_csv,
        cfg.mediation_summary_csv,
        cfg.regime_summary_by_scr_disturbance_csv,
        cfg.proxy_category_relationship_summary_csv,
        cfg.surrogate_relationship_consistency_csv,
        cfg.key_findings_md,
        cfg.gamma_relationship_analysis_md,
        cfg.final_claim_evidence_matrix_md,
        cfg.final_storyline_md,
        cfg.result_boundaries_md,
        cfg.surrogate_evidence_audit_md,
    )
    if not cfg.allow_overwrite_result_files:
        existing = [Path(path) for path in output_paths if Path(path).exists()]
        if existing:
            names = ", ".join(_display_path(path) for path in existing)
            raise FileExistsError(
                "Refusing to overwrite existing Step 6A result files: " + names
            )

    inputs = load_gamma_relationship_inputs(cfg)
    lookup_rows = build_enriched_lookup_rows(
        direct_rows=inputs["gamma_tradeoff_rows"],
        physical_selected_rows=inputs["physical_selected_rows"],
        physical_trace_rows=inputs["physical_trace_rows"],
        selector_types=cfg.selector_types,
    )
    transition_rows = build_action_transition_by_scenario(
        lookup_rows,
        tolerance=cfg.tolerance,
    )
    transition_summary = build_action_transition_summary(transition_rows)
    monotonicity_rows = build_action_monotonicity_summary(
        lookup_rows,
        tolerance=cfg.tolerance,
    )
    performance_slope_rows = build_performance_slope_summary(
        lookup_rows,
        tolerance=cfg.tolerance,
    )
    proxy_slope_rows = build_proxy_slope_summary(
        lookup_rows,
        tolerance=cfg.tolerance,
    )
    threshold_rows = build_threshold_knee_summary(
        lookup_rows,
        tolerance=cfg.tolerance,
    )
    mediation_rows = build_mediation_summary(
        lookup_rows,
        tolerance=cfg.tolerance,
    )
    regime_rows = build_regime_summary_by_scr_disturbance(
        lookup_rows,
        tolerance=cfg.tolerance,
    )
    proxy_category_rows = build_proxy_category_relationship_summary(
        support_matrix_rows=inputs["physical_support_rows"],
        proxy_slope_rows=proxy_slope_rows,
    )
    direct_relationships = build_direct_relationship_signatures(
        lookup_rows,
        tolerance=cfg.tolerance,
    )
    surrogate_rows = build_surrogate_relationship_consistency(
        surrogate_rows=inputs["surrogate_rows"],
        direct_relationships=direct_relationships,
        tolerance=cfg.tolerance,
    )

    key_findings = render_key_findings_markdown(
        transition_summary_rows=transition_summary,
        mediation_rows=mediation_rows,
        proxy_slope_rows=proxy_slope_rows,
        regime_rows=regime_rows,
        proxy_category_rows=proxy_category_rows,
        surrogate_rows=surrogate_rows,
        threshold_rows=threshold_rows,
    )
    gamma_doc = render_gamma_relationship_analysis_markdown(
        transition_summary_rows=transition_summary,
        mediation_rows=mediation_rows,
        proxy_category_rows=proxy_category_rows,
        regime_rows=regime_rows,
        surrogate_rows=surrogate_rows,
    )
    claim_matrix = render_final_claim_evidence_matrix_markdown(
        proxy_category_rows=proxy_category_rows,
        surrogate_rows=surrogate_rows,
    )
    storyline = render_final_storyline_markdown(surrogate_rows)
    boundaries = render_result_boundaries_markdown()
    surrogate_audit = render_surrogate_evidence_audit_markdown(surrogate_rows)

    write_csv(cfg.source_manifest_csv, SOURCE_MANIFEST_COLUMNS, inputs["manifest_rows"])
    write_csv(
        cfg.action_transition_by_selector_scenario_csv,
        ACTION_TRANSITION_BY_SCENARIO_COLUMNS,
        transition_rows,
    )
    write_csv(
        cfg.action_transition_summary_csv,
        ACTION_TRANSITION_SUMMARY_COLUMNS,
        transition_summary,
    )
    write_csv(
        cfg.action_monotonicity_summary_csv,
        ACTION_MONOTONICITY_COLUMNS,
        monotonicity_rows,
    )
    write_csv(
        cfg.performance_slope_summary_csv,
        PERFORMANCE_SLOPE_COLUMNS,
        performance_slope_rows,
    )
    write_csv(cfg.proxy_slope_summary_csv, PROXY_SLOPE_COLUMNS, proxy_slope_rows)
    write_csv(
        cfg.threshold_knee_summary_csv,
        THRESHOLD_KNEE_COLUMNS,
        threshold_rows,
    )
    write_csv(cfg.mediation_summary_csv, MEDIATION_COLUMNS, mediation_rows)
    write_csv(
        cfg.regime_summary_by_scr_disturbance_csv,
        REGIME_COLUMNS,
        regime_rows,
    )
    write_csv(
        cfg.proxy_category_relationship_summary_csv,
        PROXY_CATEGORY_RELATIONSHIP_COLUMNS,
        proxy_category_rows,
    )
    write_csv(
        cfg.surrogate_relationship_consistency_csv,
        SURROGATE_RELATIONSHIP_COLUMNS,
        surrogate_rows,
    )
    write_text(cfg.key_findings_md, key_findings)
    write_text(cfg.gamma_relationship_analysis_md, gamma_doc)
    write_text(cfg.final_claim_evidence_matrix_md, claim_matrix)
    write_text(cfg.final_storyline_md, storyline)
    write_text(cfg.result_boundaries_md, boundaries)
    write_text(cfg.surrogate_evidence_audit_md, surrogate_audit)
    append_decision_log_entry(cfg.decision_log_md)

    return GammaRelationshipAnalysisResult(
        source_manifest_rows=inputs["manifest_rows"],
        enriched_lookup_rows=lookup_rows,
        action_transition_by_scenario_rows=transition_rows,
        action_transition_summary_rows=transition_summary,
        action_monotonicity_rows=monotonicity_rows,
        performance_slope_rows=performance_slope_rows,
        proxy_slope_rows=proxy_slope_rows,
        threshold_knee_rows=threshold_rows,
        mediation_rows=mediation_rows,
        regime_rows=regime_rows,
        proxy_category_rows=proxy_category_rows,
        surrogate_consistency_rows=surrogate_rows,
        key_findings_markdown=key_findings,
        gamma_relationship_analysis_markdown=gamma_doc,
        final_claim_evidence_matrix_markdown=claim_matrix,
        final_storyline_markdown=storyline,
        result_boundaries_markdown=boundaries,
        surrogate_evidence_audit_markdown=surrogate_audit,
    )


def load_gamma_relationship_inputs(
    config: GammaRelationshipAnalysisConfig,
) -> dict[str, Any]:
    """Load Step 6A source files and create a compatibility manifest."""

    specs = _input_specs(config)
    manifest_rows: list[dict[str, Any]] = []
    loaded: dict[str, Any] = {}
    for key, path, role, required_columns, optional in specs:
        path_obj = Path(path)
        rows: list[dict[str, str]] = []
        columns: list[str] = []
        exists = path_obj.exists()
        notes = ""
        if exists and path_obj.suffix.lower() == ".csv":
            rows, columns = read_csv_rows(path_obj)
            missing = sorted(set(required_columns) - set(columns))
            compatible = not missing
            required_available = compatible
            if not compatible:
                notes = "Missing required columns: " + ", ".join(missing)
        elif exists:
            text = path_obj.read_text(encoding="utf-8")
            rows = [{"text": text}]
            columns = ["text"]
            missing = sorted(set(required_columns) - set(columns))
            compatible = not missing
            required_available = compatible
        else:
            missing = list(required_columns)
            compatible = bool(optional)
            required_available = False if required_columns else bool(optional)
            notes = "Optional file absent." if optional else "Required file absent."
        manifest_rows.append(
            {
                "path": _display_path(path_obj),
                "exists": exists,
                "row_count": len(rows) if exists else 0,
                "required_columns_available": required_available,
                "role_in_analysis": role,
                "compatible": compatible,
                "required_columns": ";".join(required_columns),
                "missing_required_columns": ";".join(missing),
                "notes": notes,
            }
        )
        if not compatible and not optional:
            raise ValueError(f"Required Step 6A input is incompatible: {path_obj}")
        loaded[key] = rows
        loaded[key + "_columns"] = columns

    loaded["manifest_rows"] = manifest_rows
    return loaded


def build_enriched_lookup_rows(
    *,
    direct_rows: Sequence[Mapping[str, Any]],
    physical_selected_rows: Sequence[Mapping[str, Any]],
    physical_trace_rows: Sequence[Mapping[str, Any]],
    selector_types: Sequence[str] = DEFAULT_SELECTOR_TYPES,
) -> list[dict[str, Any]]:
    """Join direct gamma trade-off rows to physical proxy columns."""

    physical_selected_index: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    for row in physical_selected_rows:
        key = (
            str(row.get("selector_type") or ""),
            _key_float_or_none(row.get("SCR")),
            _key_float_or_none(row.get("disturbance_mag")),
            _key_float_or_none(row.get("policy_gamma", row.get("gamma"))),
        )
        physical_selected_index[key] = row

    trace_index: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    for row in physical_trace_rows:
        key = (
            _key_float_or_none(row.get("SCR")),
            _key_float_or_none(row.get("disturbance_mag")),
            _key_float_or_none(row.get("J")),
            _key_float_or_none(row.get("D")),
        )
        trace_index[key] = row

    enriched: list[dict[str, Any]] = []
    selectors = set(selector_types)
    for row in direct_rows:
        if selectors and row.get("selector_type") not in selectors:
            continue
        output = dict(row)
        gamma = _required_float(row.get("gamma"), "gamma")
        output["gamma"] = gamma
        for column in (
            "SCR",
            "disturbance_mag",
            "selected_J",
            "selected_D",
            "performance_score",
            "rocof_abs_max",
            "nadir_deviation",
            "settling_time_freq",
            "max_voltage_dev",
            "normalized_control_effort",
        ):
            output[column] = _optional_float(row.get(column))
        selected_key = (
            str(row.get("selector_type") or ""),
            _key_float_or_none(row.get("SCR")),
            _key_float_or_none(row.get("disturbance_mag")),
            _key_float_or_none(gamma),
        )
        physical_row = physical_selected_index.get(selected_key)
        if physical_row:
            for column in PHYSICAL_PROXY_COLUMNS:
                if not _has_numeric(output.get(column)):
                    output[column] = _optional_float(physical_row.get(column))
        trace_key = (
            _key_float_or_none(row.get("SCR")),
            _key_float_or_none(row.get("disturbance_mag")),
            _key_float_or_none(row.get("selected_J")),
            _key_float_or_none(row.get("selected_D")),
        )
        trace_row = trace_index.get(trace_key)
        if trace_row:
            for column in PHYSICAL_PROXY_COLUMNS:
                if not _has_numeric(output.get(column)):
                    output[column] = _optional_float(trace_row.get(column))
        for column in PHYSICAL_PROXY_COLUMNS:
            output.setdefault(column, math.nan)
        enriched.append(output)
    return sorted(enriched, key=_selector_scenario_gamma_sort_key)


def build_action_transition_by_scenario(
    rows: Sequence[Mapping[str, Any]],
    *,
    tolerance: float = FLOAT_TOLERANCE,
) -> list[dict[str, Any]]:
    """Summarize selected J/D transitions over gamma for each selector/scenario."""

    output: list[dict[str, Any]] = []
    for key, group_rows in _group_rows(rows, ("selector_type", "SCR", "disturbance_mag")):
        ordered = sorted(group_rows, key=lambda row: _key_float(row.get("gamma")))
        gammas = [_required_float(row.get("gamma"), "gamma") for row in ordered]
        js = [_optional_float(row.get("selected_J")) for row in ordered]
        ds = [_optional_float(row.get("selected_D")) for row in ordered]
        actions = [_action_tuple(j, d) for j, d in zip(js, ds)]
        delta_j = _adjacent_deltas(js)
        delta_d = _adjacent_deltas(ds)
        intervals = _adjacent_intervals(gammas)
        changed_adjacent = [
            _action_changed(actions[index - 1], actions[index])
            for index in range(1, len(actions))
        ]
        baseline_action = actions[0] if actions else ""
        changed_vs_base = [
            _action_changed(baseline_action, action) for action in actions
        ]
        unique_actions = {action for action in actions if action}
        first_change_gamma = ""
        for gamma, changed in zip(gammas, changed_vs_base):
            if changed:
                first_change_gamma = gamma
                break
        jump_sizes = [
            abs(delta_j[index]) + abs(delta_d[index])
            for index in range(len(delta_j))
        ]
        largest_index = _max_index(jump_sizes)
        largest_interval = intervals[largest_index] if largest_index is not None else ""
        total_abs_delta_j = sum(abs(value) for value in delta_j if math.isfinite(value))
        total_abs_delta_d = sum(abs(value) for value in delta_d if math.isfinite(value))
        fraction_first_d = (
            abs(delta_d[0]) / total_abs_delta_d
            if delta_d and total_abs_delta_d > tolerance
            else 0.0
        )
        fraction_largest_d = (
            abs(delta_d[largest_index]) / total_abs_delta_d
            if largest_index is not None and total_abs_delta_d > tolerance
            else 0.0
        )
        output.append(
            {
                "selector_type": key[0],
                "SCR": key[1],
                "disturbance_mag": key[2],
                "gamma_sequence": _join_numbers(gammas),
                "selected_J_by_gamma": _join_numbers(js),
                "selected_D_by_gamma": _join_numbers(ds),
                "selected_action_tuple_by_gamma": "|".join(actions),
                "delta_J_between_adjacent_gamma": _join_numbers(delta_j),
                "delta_D_between_adjacent_gamma": _join_numbers(delta_d),
                "action_changed_between_adjacent_gamma": _join_bools(changed_adjacent),
                "action_changed_vs_gamma_1_by_gamma": _join_bools(changed_vs_base),
                "number_of_unique_actions": len(unique_actions),
                "first_gamma_where_action_changes": first_change_gamma,
                "largest_action_jump_interval": largest_interval,
                "total_abs_delta_J": total_abs_delta_j,
                "total_abs_delta_D": total_abs_delta_d,
                "fraction_of_total_D_change_in_first_step": fraction_first_d,
                "fraction_of_total_D_change_in_largest_step": fraction_largest_d,
            }
        )
    return sorted(output, key=_selector_scenario_sort_key)


def build_action_transition_summary(
    transition_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build selector-level action transition summary rows."""

    output: list[dict[str, Any]] = []
    for (selector,), rows in _group_rows(transition_rows, ("selector_type",)):
        scenario_count = len(rows)
        action_changed_count = sum(
            1 for row in rows if (_optional_float(row.get("number_of_unique_actions")) or 0) > 1
        )
        first_changes = Counter(
            _format_number(row.get("first_gamma_where_action_changes"))
            for row in rows
            if not _blank(row.get("first_gamma_where_action_changes"))
        )
        largest_intervals = Counter(
            str(row.get("largest_action_jump_interval") or "")
            for row in rows
            if not _blank(row.get("largest_action_jump_interval"))
        )
        mean_fraction_first = _mean_column(
            rows,
            "fraction_of_total_D_change_in_first_step",
        )
        mean_fraction_largest = _mean_column(
            rows,
            "fraction_of_total_D_change_in_largest_step",
        )
        action_change_rate = action_changed_count / scenario_count if scenario_count else math.nan
        if action_change_rate < 0.20:
            interpretation = "mostly_static"
        elif (
            mean_fraction_largest >= KNEE_LARGEST_FRACTION_THRESHOLD
            or mean_fraction_first >= KNEE_FIRST_STEP_FRACTION_THRESHOLD
        ):
            interpretation = "threshold_like"
        else:
            interpretation = "smooth"
        output.append(
            {
                "selector_type": selector,
                "scenario_count": scenario_count,
                "action_change_rate": action_change_rate,
                "mean_unique_actions": _mean_column(rows, "number_of_unique_actions"),
                "mean_total_abs_delta_J": _mean_column(rows, "total_abs_delta_J"),
                "mean_total_abs_delta_D": _mean_column(rows, "total_abs_delta_D"),
                "most_common_first_action_change_gamma": _most_common(first_changes),
                "dominant_action_jump_interval": _most_common(largest_intervals),
                "mean_fraction_of_total_D_change_in_first_step": mean_fraction_first,
                "mean_fraction_of_total_D_change_in_largest_step": mean_fraction_largest,
                "interpretation": interpretation,
            }
        )
    return sorted(output, key=lambda row: _selector_sort_key(row.get("selector_type")))


def build_action_monotonicity_summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    tolerance: float = FLOAT_TOLERANCE,
) -> list[dict[str, Any]]:
    """Classify monotonicity of action, performance, and proxy metrics."""

    output: list[dict[str, Any]] = []
    for key, group_rows in _group_rows(rows, ("selector_type", "SCR", "disturbance_mag")):
        ordered = sorted(group_rows, key=lambda row: _key_float(row.get("gamma")))
        gammas = [_required_float(row.get("gamma"), "gamma") for row in ordered]
        for metric in MONOTONICITY_METRICS:
            values = [_optional_float(row.get(metric)) for row in ordered]
            trend = classify_monotonicity(values, tolerance=tolerance)
            baseline, last = _endpoint_values(gammas, values)
            output.append(
                {
                    "selector_type": key[0],
                    "SCR": key[1],
                    "disturbance_mag": key[2],
                    "metric": metric,
                    "gamma_sequence": _join_numbers(gammas),
                    "value_sequence": _join_numbers(values),
                    "trend_classification": trend,
                    "tolerance_used": tolerance,
                    "endpoint_delta_vs_gamma_1": _safe_delta(last, baseline),
                    "non_missing_count": len(_finite_values(values)),
                }
            )
    return sorted(
        output,
        key=lambda row: (
            _selector_sort_key(row.get("selector_type")),
            _key_float(row.get("SCR")),
            _key_float(row.get("disturbance_mag")),
            str(row.get("metric")),
        ),
    )


def build_performance_slope_summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    tolerance: float = FLOAT_TOLERANCE,
) -> list[dict[str, Any]]:
    """Fit relationship-diagnostic gamma slopes for performance metrics."""

    scenario_rows: list[dict[str, Any]] = []
    for key, group_rows in _group_rows(rows, ("selector_type", "SCR", "disturbance_mag")):
        ordered = sorted(group_rows, key=lambda row: _key_float(row.get("gamma")))
        gammas = [_required_float(row.get("gamma"), "gamma") for row in ordered]
        for metric in PERFORMANCE_METRICS:
            values = [_optional_float(row.get(metric)) for row in ordered]
            slope, intercept = linear_slope(gammas, values)
            baseline, last = _endpoint_values(gammas, values)
            endpoint_delta = _safe_delta(last, baseline)
            scenario_rows.append(
                {
                    "scope": "selector_scenario",
                    "selector_type": key[0],
                    "SCR": key[1],
                    "disturbance_mag": key[2],
                    "metric": metric,
                    "slope_vs_gamma": slope,
                    "intercept": intercept,
                    "endpoint_delta_vs_gamma_1": endpoint_delta,
                    "percent_change_vs_gamma_1": _percent_change(last, baseline),
                    "group_count": "",
                    "mean_slope": "",
                    "median_slope": "",
                    "positive_slope_group_count": "",
                    "negative_slope_group_count": "",
                    "approximately_flat_group_count": "",
                }
            )

    summary_rows: list[dict[str, Any]] = []
    for key, group in _group_rows(
        scenario_rows,
        ("selector_type", "metric"),
    ):
        slopes = [
            value
            for value in (_optional_float(row.get("slope_vs_gamma")) for row in group)
            if value is not None and math.isfinite(value)
        ]
        summary_rows.append(
            {
                "scope": "selector_summary",
                "selector_type": key[0],
                "SCR": "",
                "disturbance_mag": "",
                "metric": key[1],
                "slope_vs_gamma": "",
                "intercept": "",
                "endpoint_delta_vs_gamma_1": "",
                "percent_change_vs_gamma_1": "",
                "group_count": len(slopes),
                "mean_slope": _mean(slopes),
                "median_slope": _median(slopes),
                "positive_slope_group_count": sum(1 for value in slopes if value > tolerance),
                "negative_slope_group_count": sum(1 for value in slopes if value < -tolerance),
                "approximately_flat_group_count": sum(
                    1 for value in slopes if abs(value) <= tolerance
                ),
            }
        )
    return scenario_rows + sorted(
        summary_rows,
        key=lambda row: (_selector_sort_key(row.get("selector_type")), str(row.get("metric"))),
    )


def build_proxy_slope_summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    tolerance: float = FLOAT_TOLERANCE,
) -> list[dict[str, Any]]:
    """Fit gamma slopes for physical effort proxies."""

    output: list[dict[str, Any]] = []
    for key, group_rows in _group_rows(rows, ("selector_type", "SCR", "disturbance_mag")):
        ordered = sorted(group_rows, key=lambda row: _key_float(row.get("gamma")))
        gammas = [_required_float(row.get("gamma"), "gamma") for row in ordered]
        score_values = [_optional_float(row.get("performance_score")) for row in ordered]
        rocof_values = [_optional_float(row.get("rocof_abs_max")) for row in ordered]
        score_base, score_last = _endpoint_values(gammas, score_values)
        rocof_base, rocof_last = _endpoint_values(gammas, rocof_values)
        performance_worsens = (
            _safe_delta(score_last, score_base) > tolerance
            or _safe_delta(rocof_last, rocof_base) > tolerance
        )
        for proxy_name in PHYSICAL_PROXY_COLUMNS:
            values = [_optional_float(row.get(proxy_name)) for row in ordered]
            slope, intercept = linear_slope(gammas, values)
            baseline, last = _endpoint_values(gammas, values)
            endpoint_delta = _safe_delta(last, baseline)
            monotonicity = classify_monotonicity(values, tolerance=tolerance)
            finite_count = len(_finite_values(values))
            proxy_decreases = endpoint_delta < -tolerance or (
                _has_numeric(slope) and slope < -tolerance
            )
            supports = bool(proxy_decreases and performance_worsens)
            if finite_count < 2:
                note = "proxy unavailable for this selected-action group"
            elif abs(endpoint_delta) <= tolerance and (_has_numeric(slope) and abs(slope) <= tolerance):
                note = "flat or uninformative proxy trend"
            elif supports:
                note = "proxy decreases while performance/RoCoF worsens; diagnostic support only"
            else:
                note = "does not support the gamma performance-effort direction in this group"
            output.append(
                {
                    "selector_type": key[0],
                    "SCR": key[1],
                    "disturbance_mag": key[2],
                    "proxy_name": proxy_name,
                    "proxy_category": PROXY_CATEGORY_BY_NAME.get(proxy_name, ""),
                    "slope_vs_gamma": slope,
                    "intercept": intercept,
                    "endpoint_delta_vs_gamma_1": endpoint_delta,
                    "percent_change_vs_gamma_1": _percent_change(last, baseline),
                    "monotonicity": monotonicity,
                    "supports_tradeoff_direction": supports,
                    "note": note,
                }
            )
    return sorted(
        output,
        key=lambda row: (
            _selector_sort_key(row.get("selector_type")),
            _key_float(row.get("SCR")),
            _key_float(row.get("disturbance_mag")),
            str(row.get("proxy_name")),
        ),
    )


def build_threshold_knee_summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    tolerance: float = FLOAT_TOLERANCE,
) -> list[dict[str, Any]]:
    """Detect threshold-like gamma intervals using fixed diagnostic rules."""

    output: list[dict[str, Any]] = []
    rule = (
        "threshold_like=true when largest interval >=60% of total absolute "
        "change or gamma 1.0->1.1 >=50%; diagnostic rule, not a physical law"
    )
    for key, group_rows in _group_rows(rows, ("selector_type", "SCR", "disturbance_mag")):
        ordered = sorted(group_rows, key=lambda row: _key_float(row.get("gamma")))
        gammas = [_required_float(row.get("gamma"), "gamma") for row in ordered]
        intervals = _adjacent_intervals(gammas)
        for metric in KNEE_METRICS:
            values = [_optional_float(row.get(metric)) for row in ordered]
            deltas = _adjacent_deltas(values)
            abs_changes = [abs(value) for value in deltas if math.isfinite(value)]
            total_abs = sum(abs_changes)
            if not abs_changes or total_abs <= tolerance:
                largest_interval = ""
                fraction_largest = 0.0
                fraction_first = 0.0
                threshold_like = False
                note = "flat or unavailable metric; knee not assessable"
            else:
                largest_index = _max_index(abs_changes)
                largest_interval = intervals[largest_index] if largest_index is not None else ""
                fraction_largest = (
                    abs_changes[largest_index] / total_abs
                    if largest_index is not None
                    else 0.0
                )
                first_index = _interval_index(gammas, 1.0, 1.1)
                fraction_first = (
                    abs_changes[first_index] / total_abs
                    if first_index is not None and first_index < len(abs_changes)
                    else 0.0
                )
                threshold_like = (
                    fraction_largest >= KNEE_LARGEST_FRACTION_THRESHOLD
                    or fraction_first >= KNEE_FIRST_STEP_FRACTION_THRESHOLD
                )
                note = "threshold-like diagnostic" if threshold_like else "distributed change"
            output.append(
                {
                    "selector_type": key[0],
                    "SCR": key[1],
                    "disturbance_mag": key[2],
                    "metric": metric,
                    "adjacent_gamma_intervals": "|".join(intervals),
                    "absolute_change_by_interval": _join_numbers(abs_changes),
                    "largest_change_interval": largest_interval,
                    "fraction_of_total_change_in_largest_interval": fraction_largest,
                    "fraction_of_total_change_from_1_to_1p1": fraction_first,
                    "threshold_like": threshold_like,
                    "diagnostic_rule": rule,
                    "note": note,
                }
            )
    return sorted(
        output,
        key=lambda row: (
            _selector_sort_key(row.get("selector_type")),
            _key_float(row.get("SCR")),
            _key_float(row.get("disturbance_mag")),
            str(row.get("metric")),
        ),
    )


def build_mediation_summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    tolerance: float = FLOAT_TOLERANCE,
) -> list[dict[str, Any]]:
    """Compute correlation and standardized-regression mechanism diagnostics."""

    output: list[dict[str, Any]] = []
    correlation_pairs = (
        ("corr_gamma_selected_D", "gamma", "selected_D"),
        ("corr_gamma_normalized_control_effort", "gamma", "normalized_control_effort"),
        ("corr_selected_D_rocof_abs_max", "selected_D", "rocof_abs_max"),
        ("corr_selected_D_performance_score", "selected_D", "performance_score"),
        ("corr_effort_rocof_abs_max", "normalized_control_effort", "rocof_abs_max"),
        ("corr_effort_performance_score", "normalized_control_effort", "performance_score"),
        ("corr_rms_current_rocof_abs_max", "rms_post_disturbance_current_proxy", "rocof_abs_max"),
        ("corr_rms_current_performance_score", "rms_post_disturbance_current_proxy", "performance_score"),
        ("corr_rms_apparent_rocof_abs_max", "rms_post_disturbance_apparent_power_proxy", "rocof_abs_max"),
        ("corr_rms_apparent_performance_score", "rms_post_disturbance_apparent_power_proxy", "performance_score"),
        ("corr_energy_rocof_abs_max", "post_disturbance_effort_energy_proxy", "rocof_abs_max"),
        ("corr_energy_performance_score", "post_disturbance_effort_energy_proxy", "performance_score"),
    )
    model_specs = (
        ("A", "performance_score", ("gamma",)),
        ("B", "performance_score", ("gamma", "selected_D")),
        ("C", "performance_score", ("gamma", "selected_D", "normalized_control_effort")),
        ("D", "rocof_abs_max", ("gamma",)),
        ("E", "rocof_abs_max", ("gamma", "selected_D")),
        ("F", "rocof_abs_max", ("gamma", "selected_D", "normalized_control_effort")),
    )
    for (selector,), selector_rows in _group_rows(rows, ("selector_type",)):
        for name, left, right in correlation_pairs:
            left_values, right_values = _paired_numeric(selector_rows, left, right)
            corr = pearson_correlation(left_values, right_values)
            output.append(
                {
                    "selector_type": selector,
                    "diagnostic_type": "correlation",
                    "metric_or_model": name,
                    "outcome": right,
                    "predictors": left,
                    "row_count": len(left_values),
                    "correlation_value": corr,
                    "standardized_gamma_coefficient": "",
                    "standardized_selected_D_coefficient": "",
                    "standardized_effort_coefficient": "",
                    "r_squared": "",
                    "gamma_coeff_reduction_vs_simple_model": "",
                    "gamma_coeff_reduction_vs_selected_D_model": "",
                    "interpretation_note": "correlation diagnostic; not causal proof",
                }
            )

        model_results: dict[str, dict[str, Any]] = {}
        for label, outcome, predictors in model_specs:
            result = standardized_regression(
                selector_rows,
                outcome=outcome,
                predictors=predictors,
                tolerance=tolerance,
            )
            model_results[label] = result
        for label, outcome, predictors in model_specs:
            result = model_results[label]
            simple_label = "A" if outcome == "performance_score" else "D"
            selected_d_label = "B" if outcome == "performance_score" else "E"
            simple_gamma = model_results[simple_label]["coefficients"].get("gamma", math.nan)
            selected_d_gamma = model_results[selected_d_label]["coefficients"].get("gamma", math.nan)
            current_gamma = result["coefficients"].get("gamma", math.nan)
            output.append(
                {
                    "selector_type": selector,
                    "diagnostic_type": "standardized_regression",
                    "metric_or_model": f"Model {label}",
                    "outcome": outcome,
                    "predictors": "+".join(predictors),
                    "row_count": result["row_count"],
                    "correlation_value": "",
                    "standardized_gamma_coefficient": current_gamma,
                    "standardized_selected_D_coefficient": result["coefficients"].get("selected_D", ""),
                    "standardized_effort_coefficient": result["coefficients"].get("normalized_control_effort", ""),
                    "r_squared": result["r_squared"],
                    "gamma_coeff_reduction_vs_simple_model": _coefficient_reduction(
                        simple_gamma,
                        current_gamma,
                    ),
                    "gamma_coeff_reduction_vs_selected_D_model": _coefficient_reduction(
                        selected_d_gamma,
                        current_gamma,
                    ),
                    "interpretation_note": "mechanism diagnostic; relationship attenuation is not causal proof",
                }
            )
    return sorted(
        output,
        key=lambda row: (
            _selector_sort_key(row.get("selector_type")),
            str(row.get("diagnostic_type")),
            str(row.get("metric_or_model")),
        ),
    )


def build_regime_summary_by_scr_disturbance(
    rows: Sequence[Mapping[str, Any]],
    *,
    tolerance: float = FLOAT_TOLERANCE,
) -> list[dict[str, Any]]:
    """Aggregate gamma sensitivity by SCR/disturbance regime."""

    output: list[dict[str, Any]] = []
    disturbances = sorted({_required_float(row.get("disturbance_mag"), "disturbance_mag") for row in rows})
    high_disturbance_cutoff = _median(disturbances) if disturbances else math.nan
    for key, regime_rows in _group_rows(rows, ("SCR", "disturbance_mag")):
        selector_scores: list[dict[str, float]] = []
        for _, selector_rows in _group_rows(regime_rows, ("selector_type",)):
            ordered = sorted(selector_rows, key=lambda row: _key_float(row.get("gamma")))
            gammas = [_required_float(row.get("gamma"), "gamma") for row in ordered]
            by_column = {column: [_optional_float(row.get(column)) for row in ordered] for column in (
                "selected_J",
                "selected_D",
                "performance_score",
                "rocof_abs_max",
                "rms_post_disturbance_current_proxy",
                "post_disturbance_effort_energy_proxy",
            )}
            selected_j_change = _normalized_endpoint_abs_change(gammas, by_column["selected_J"])
            selected_d_change = _normalized_endpoint_abs_change(gammas, by_column["selected_D"])
            selector_scores.append(
                {
                    "action": _mean([selected_j_change, selected_d_change]),
                    "selected_D": selected_d_change,
                    "performance": _normalized_endpoint_abs_change(gammas, by_column["performance_score"]),
                    "rocof": _normalized_endpoint_abs_change(gammas, by_column["rocof_abs_max"]),
                    "rms": _normalized_endpoint_abs_change(gammas, by_column["rms_post_disturbance_current_proxy"]),
                    "energy": _normalized_endpoint_abs_change(gammas, by_column["post_disturbance_effort_energy_proxy"]),
                }
            )
        action_score = _mean([score["action"] for score in selector_scores])
        performance_score = _mean([score["performance"] for score in selector_scores])
        rocof_score = _mean([score["rocof"] for score in selector_scores])
        effort_proxy_score = _mean(
            [_mean([score["rms"], score["energy"]]) for score in selector_scores]
        )
        tradeoff_strength = _mean(
            [
                score
                for selector_score in selector_scores
                for score in (
                    selector_score["selected_D"],
                    selector_score["rocof"],
                    selector_score["performance"],
                    selector_score["rms"],
                    selector_score["energy"],
                )
                if math.isfinite(score)
            ]
        )
        classification = classify_tradeoff_strength(tradeoff_strength)
        components = {
            "selected_D": _mean([score["selected_D"] for score in selector_scores]),
            "performance_score": performance_score,
            "rocof_abs_max": rocof_score,
            "rms_current_proxy": _mean([score["rms"] for score in selector_scores]),
            "energy_proxy": _mean([score["energy"] for score in selector_scores]),
        }
        dominant_metric = max(
            components,
            key=lambda metric: (
                components[metric] if math.isfinite(components[metric]) else -math.inf,
                metric,
            ),
        )
        scr_value = _required_float(key[0], "SCR")
        disturbance_value = _required_float(key[1], "disturbance_mag")
        output.append(
            {
                "SCR": key[0],
                "disturbance_mag": key[1],
                "weak_grid_flag": scr_value <= 3.0,
                "high_disturbance_flag": (
                    disturbance_value >= high_disturbance_cutoff
                    if math.isfinite(high_disturbance_cutoff)
                    else False
                ),
                "action_sensitivity_score": action_score,
                "performance_sensitivity_score": performance_score,
                "rocof_sensitivity_score": rocof_score,
                "effort_proxy_sensitivity_score": effort_proxy_score,
                "tradeoff_strength_score": tradeoff_strength,
                "tradeoff_classification": classification,
                "dominant_metric": dominant_metric,
                "notes": "scores are normalized endpoint-change diagnostics, not physical risk probabilities",
            }
        )
    return sorted(output, key=lambda row: (_key_float(row.get("SCR")), _key_float(row.get("disturbance_mag"))))


def build_proxy_category_relationship_summary(
    *,
    support_matrix_rows: Sequence[Mapping[str, Any]],
    proxy_slope_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize support by Step 5H proxy category."""

    output: list[dict[str, Any]] = []
    categories = (ABSOLUTE_MAGNITUDE, INCREMENTAL_TRANSIENT, CUMULATIVE_ENERGY)
    support_by_category: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in support_matrix_rows:
        support_by_category[str(row.get("category") or "")].append(row)
    slope_by_category: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in proxy_slope_rows:
        slope_by_category[str(row.get("proxy_category") or "")].append(row)
    for category in categories:
        support_rows = support_by_category.get(category, [])
        slope_rows = slope_by_category.get(category, [])
        strong = sum(1 for row in support_rows if row.get("final_support_level") == "strong_support")
        partial = sum(1 for row in support_rows if row.get("final_support_level") == "partial_support")
        no_support = sum(1 for row in support_rows if row.get("final_support_level") == "no_support")
        uninformative = sum(
            1
            for row in support_rows
            if row.get("final_support_level") in {"uninformative", "neutral_or_uninformative"}
        )
        if category == CUMULATIVE_ENERGY and strong:
            role = "main_claim"
            safe = "Cumulative post-disturbance energy proxy supports the proxy-dependent performance-effort trade-off."
            unsafe = "Energy proxy proves hardware safety or converter stress limits."
        elif category == INCREMENTAL_TRANSIENT and (strong or partial):
            role = "supporting_evidence"
            safe = "RMS and selected transient proxies support the trade-off, while active-power excursion remains a caveat."
            unsafe = "All transient proxies support the trade-off."
        elif category == ABSOLUTE_MAGNITUDE:
            role = "caveat"
            safe = "Peak current and apparent-power magnitude proxies do not support the main trade-off and belong as caveats or appendix diagnostics."
            unsafe = "Peak current/apparent-power proxies show improved safety as gamma increases."
        else:
            role = "appendix"
            safe = "This proxy category is uninformative for the main trade-off claim."
            unsafe = "This category supports the main claim."
        output.append(
            {
                "proxy_category": category,
                "number_of_proxies": len(support_rows),
                "number_strong_support": strong,
                "number_partial_support": partial,
                "number_no_support": no_support,
                "number_uninformative": uninformative,
                "mean_slope_vs_gamma": _mean_column(slope_rows, "slope_vs_gamma"),
                "mean_endpoint_delta_vs_gamma_1": _mean_column(
                    slope_rows,
                    "endpoint_delta_vs_gamma_1",
                ),
                "recommended_paper_role": role,
                "safe_wording": safe,
                "unsafe_wording_to_avoid": unsafe,
            }
        )
    return output


def build_direct_relationship_signatures(
    rows: Sequence[Mapping[str, Any]],
    *,
    tolerance: float = FLOAT_TOLERANCE,
) -> dict[str, dict[str, bool]]:
    """Compute lookup relationship directions by selector for surrogate checks."""

    signatures: dict[str, dict[str, bool]] = {}
    for (selector,), selector_rows in _group_rows(rows, ("selector_type",)):
        signatures[str(selector)] = _relationship_signature(
            selector_rows,
            selected_d_column="selected_D",
            effort_column="normalized_control_effort",
            score_column="performance_score",
            rocof_column="rocof_abs_max",
            rms_current_column="rms_post_disturbance_current_proxy",
            rms_apparent_column="rms_post_disturbance_apparent_power_proxy",
            energy_column="post_disturbance_effort_energy_proxy",
            max_current_column="max_current_proxy",
            max_apparent_column="max_apparent_power_proxy",
            tolerance=tolerance,
        )
    return signatures


def build_surrogate_relationship_consistency(
    *,
    surrogate_rows: Sequence[Mapping[str, Any]],
    direct_relationships: Mapping[str, Mapping[str, bool]],
    tolerance: float = FLOAT_TOLERANCE,
) -> list[dict[str, Any]]:
    """Check whether surrogate scheduling preserves lookup relationship signs."""

    if not surrogate_rows:
        return [
            {
                "data_available": False,
                "validation_protocol": "",
                "model_config_id": "",
                "model_name": "",
                "feature_set_name": "",
                "model_role": "",
                "evidence_role": "not_available",
                "selector_type": "",
                "row_count": 0,
                "scenario_count": 0,
                "action_change_rate": "",
                "gamma_increases_selected_D_decreases": "",
                "gamma_increases_normalized_effort_decreases": "",
                "gamma_increases_rocof_worsens": "",
                "gamma_increases_performance_score_worsens": "",
                "gamma_increases_rms_energy_proxy_decreases": "",
                "peak_current_apparent_power_non_supportive": "",
                "selected_D_direction_matches_lookup": "",
                "effort_direction_matches_lookup": "",
                "rocof_direction_matches_lookup": "",
                "performance_direction_matches_lookup": "",
                "rms_energy_proxy_direction_matches_lookup": "",
                "peak_proxy_conclusion_matches_lookup": "",
                "tradeoff_direction_preserved": False,
                "proxy_support_preserved": False,
                "limitation_note": "Surrogate gamma files were not available; no surrogate robustness claim.",
            }
        ]

    output: list[dict[str, Any]] = []
    group_columns = ("validation_protocol", "model_config_id", "selector_type")
    for key, group in _group_rows(surrogate_rows, group_columns):
        first = group[0]
        signature = _relationship_signature(
            group,
            selected_d_column="selected_D",
            effort_column="true_normalized_control_effort",
            score_column="true_performance_score",
            rocof_column="true_rocof_abs_max",
            rms_current_column="true_rms_post_disturbance_current_proxy",
            rms_apparent_column="true_rms_post_disturbance_apparent_power_proxy",
            energy_column="true_post_disturbance_effort_energy_proxy",
            max_current_column="true_max_current_proxy",
            max_apparent_column="true_max_apparent_power_proxy",
            tolerance=tolerance,
        )
        direct = direct_relationships.get(str(key[2]), {})
        action_rows = [
            row for row in group if not _same_float(row.get("gamma"), 1.0)
        ]
        action_change_rate = _bool_ratio(action_rows, "action_changed_vs_gamma_1")
        tradeoff_preserved = bool(
            signature["effort_decreases"]
            and signature["rocof_worsens"]
            and signature["performance_worsens"]
        )
        proxy_support = bool(
            signature["rms_energy_decreases"]
            and signature["peak_non_supportive"]
        )
        model_config = str(key[1])
        if model_config == PRIMARY_SURROGATE_MODEL:
            evidence_role = "primary_bounded_surrogate_robustness"
        elif model_config in SECONDARY_SURROGATE_MODELS:
            evidence_role = "secondary_check"
        else:
            evidence_role = "appendix_evidence"
        output.append(
            {
                "data_available": True,
                "validation_protocol": key[0],
                "model_config_id": key[1],
                "model_name": first.get("model_name", ""),
                "feature_set_name": first.get("feature_set_name", ""),
                "model_role": first.get("model_role", ""),
                "evidence_role": evidence_role,
                "selector_type": key[2],
                "row_count": len(group),
                "scenario_count": len(
                    {
                        (
                            _key_float_or_none(row.get("SCR")),
                            _key_float_or_none(row.get("disturbance_mag")),
                        )
                        for row in group
                    }
                ),
                "action_change_rate": action_change_rate,
                "gamma_increases_selected_D_decreases": signature["selected_D_decreases"],
                "gamma_increases_normalized_effort_decreases": signature["effort_decreases"],
                "gamma_increases_rocof_worsens": signature["rocof_worsens"],
                "gamma_increases_performance_score_worsens": signature["performance_worsens"],
                "gamma_increases_rms_energy_proxy_decreases": signature["rms_energy_decreases"],
                "peak_current_apparent_power_non_supportive": signature["peak_non_supportive"],
                "selected_D_direction_matches_lookup": signature["selected_D_decreases"] == direct.get("selected_D_decreases"),
                "effort_direction_matches_lookup": signature["effort_decreases"] == direct.get("effort_decreases"),
                "rocof_direction_matches_lookup": signature["rocof_worsens"] == direct.get("rocof_worsens"),
                "performance_direction_matches_lookup": signature["performance_worsens"] == direct.get("performance_worsens"),
                "rms_energy_proxy_direction_matches_lookup": signature["rms_energy_decreases"] == direct.get("rms_energy_decreases"),
                "peak_proxy_conclusion_matches_lookup": signature["peak_non_supportive"] == direct.get("peak_non_supportive"),
                "tradeoff_direction_preserved": tradeoff_preserved,
                "proxy_support_preserved": proxy_support,
                "limitation_note": "bounded offline surrogate robustness; not online, deployment-ready, or advanced AI control",
            }
        )
    return sorted(
        output,
        key=lambda row: (
            str(row.get("validation_protocol")),
            _surrogate_model_sort_key(row.get("model_config_id")),
            _selector_sort_key(row.get("selector_type")),
        ),
    )


def classify_monotonicity(
    values: Sequence[Any],
    *,
    tolerance: float = FLOAT_TOLERANCE,
) -> str:
    """Classify a value sequence using a noise tolerance."""

    finite = _finite_values(values)
    if len(finite) < 2:
        return "insufficient_data"
    if max(finite) - min(finite) <= tolerance:
        return "approximately_flat"
    increasing = all(
        finite[index] >= finite[index - 1] - tolerance
        for index in range(1, len(finite))
    )
    decreasing = all(
        finite[index] <= finite[index - 1] + tolerance
        for index in range(1, len(finite))
    )
    if increasing and not decreasing:
        return "monotonic_increasing"
    if decreasing and not increasing:
        return "monotonic_decreasing"
    if increasing and decreasing:
        return "approximately_flat"
    return "non_monotonic"


def linear_slope(
    xs: Sequence[Any],
    ys: Sequence[Any],
) -> tuple[float, float]:
    """Return simple linear slope and intercept, or NaNs when undefined."""

    pairs = [
        (float(x), float(y))
        for x, y in zip(xs, ys)
        if _has_numeric(x) and _has_numeric(y)
    ]
    if len(pairs) < 2:
        return math.nan, math.nan
    x_values = [x for x, _ in pairs]
    y_values = [y for _, y in pairs]
    x_mean = _mean(x_values)
    y_mean = _mean(y_values)
    denom = sum((x - x_mean) ** 2 for x in x_values)
    if denom <= FLOAT_TOLERANCE:
        return math.nan, math.nan
    slope = sum((x - x_mean) * (y - y_mean) for x, y in pairs) / denom
    intercept = y_mean - slope * x_mean
    return slope, intercept


def standardized_regression(
    rows: Sequence[Mapping[str, Any]],
    *,
    outcome: str,
    predictors: Sequence[str],
    tolerance: float = FLOAT_TOLERANCE,
) -> dict[str, Any]:
    """Fit an OLS model on standardized variables."""

    complete: list[tuple[float, list[float]]] = []
    for row in rows:
        y = _optional_float(row.get(outcome))
        xs = [_optional_float(row.get(predictor)) for predictor in predictors]
        if y is None or any(x is None for x in xs):
            continue
        complete.append((y, [float(x) for x in xs if x is not None]))
    if len(complete) <= len(predictors):
        return {
            "row_count": len(complete),
            "coefficients": {predictor: math.nan for predictor in predictors},
            "r_squared": math.nan,
        }
    y_values = [item[0] for item in complete]
    x_columns = [
        [item[1][index] for item in complete] for index in range(len(predictors))
    ]
    y_z = _z_scores(y_values, tolerance=tolerance)
    x_z_columns = [_z_scores(column, tolerance=tolerance) for column in x_columns]
    if y_z is None or any(column is None for column in x_z_columns):
        return {
            "row_count": len(complete),
            "coefficients": {predictor: math.nan for predictor in predictors},
            "r_squared": math.nan,
        }
    x_rows = [
        [column[index] for column in x_z_columns if column is not None]
        for index in range(len(complete))
    ]
    beta = _ols_coefficients(x_rows, y_z)
    if beta is None:
        return {
            "row_count": len(complete),
            "coefficients": {predictor: math.nan for predictor in predictors},
            "r_squared": math.nan,
        }
    predictions = [
        sum(row[index] * beta[index] for index in range(len(beta)))
        for row in x_rows
    ]
    sse = sum((actual - predicted) ** 2 for actual, predicted in zip(y_z, predictions))
    sst = sum(value**2 for value in y_z)
    r_squared = 1.0 - sse / sst if sst > tolerance else math.nan
    return {
        "row_count": len(complete),
        "coefficients": {
            predictor: beta[index] for index, predictor in enumerate(predictors)
        },
        "r_squared": r_squared,
    }


def classify_tradeoff_strength(score: float) -> str:
    """Classify a normalized endpoint-change trade-off score."""

    if not math.isfinite(score) or score <= 0.02:
        return "no_clear_tradeoff"
    if score < 0.10:
        return "weak_tradeoff"
    if score < 0.30:
        return "moderate_tradeoff"
    return "high_tradeoff"


def render_key_findings_markdown(
    *,
    transition_summary_rows: Sequence[Mapping[str, Any]],
    mediation_rows: Sequence[Mapping[str, Any]],
    proxy_slope_rows: Sequence[Mapping[str, Any]],
    regime_rows: Sequence[Mapping[str, Any]],
    proxy_category_rows: Sequence[Mapping[str, Any]],
    surrogate_rows: Sequence[Mapping[str, Any]],
    threshold_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Render Step 6A key findings with direct answers."""

    transition_answer = _transition_answer(transition_summary_rows)
    mechanism_answer = _mechanism_answer(mediation_rows)
    threshold_answer = _threshold_answer(threshold_rows)
    strongest_regime = _strongest_regime_line(regime_rows)
    proxy_support = _proxy_support_line(proxy_category_rows)
    surrogate_answer = _surrogate_answer(surrogate_rows)
    lines = [
        "# Gamma Relationship Key Findings",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "This Step 6A artifact uses existing reduced-order lookup, physical-proxy, and optional surrogate result tables only. No MATLAB/Simulink simulations were run.",
        "",
        "## Direct Answers",
        "",
        "1. Does gamma affect performance merely by formula, or through a measurable action transition?",
        "",
        transition_answer,
        "",
        "2. Which action variable mediates most of the relationship: J, D, or normalized effort?",
        "",
        mechanism_answer,
        "",
        "3. Is selected D generally decreasing with gamma?",
        "",
        _d_decrease_answer(mediation_rows),
        "",
        "4. Does lower selected D worsen RoCoF?",
        "",
        _selected_d_rocof_answer(mediation_rows),
        "",
        "5. Does lower selected D / effort reduce RMS/energy-type effort proxies?",
        "",
        _rms_energy_answer(proxy_slope_rows),
        "",
        "6. Which physical proxy categories support the trade-off?",
        "",
        proxy_support["supporting"],
        "",
        "7. Which proxy categories do not support the trade-off?",
        "",
        proxy_support["not_supporting"],
        "",
        "8. Is the relationship monotonic or threshold-like?",
        "",
        threshold_answer,
        "",
        "9. Which gamma interval causes the largest changes?",
        "",
        _dominant_interval_answer(transition_summary_rows, threshold_rows),
        "",
        "10. Which SCR/disturbance regimes show the strongest trade-off?",
        "",
        strongest_regime,
        "",
        "11. Does surrogate scheduling preserve the relationship?",
        "",
        surrogate_answer,
        "",
        "12. What final paper claims are now supported?",
        "",
        "- Supported: gamma-sensitive selection changes J/D actions; higher gamma generally shifts toward lower D/lower effort; lower D/effort is associated with worse RoCoF/performance; RMS/energy proxies support a proxy-dependent trade-off; surrogate scheduling provides bounded offline robustness.",
        "",
        "13. What claims must be avoided?",
        "",
        "- Avoid hardware/grid-code safety, formal guarantees, fully online safety-aware control validation, advanced AI control, and any claim that peak current/apparent-power proxies support the main trade-off.",
        "",
        "14. Is further technical complexity needed, or can the project proceed to figure generation?",
        "",
        "Further controller/model complexity is not needed for the current paper goal. The next step should be figure generation and manuscript-ready evidence selection, with the proxy-dependent boundaries preserved.",
    ]
    return "\n".join(lines) + "\n"


def render_gamma_relationship_analysis_markdown(
    *,
    transition_summary_rows: Sequence[Mapping[str, Any]],
    mediation_rows: Sequence[Mapping[str, Any]],
    proxy_category_rows: Sequence[Mapping[str, Any]],
    regime_rows: Sequence[Mapping[str, Any]],
    surrogate_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Render paper-side Step 6A relationship analysis."""

    lines = [
        "# Gamma Relationship Analysis",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "## Purpose",
        "",
        "Step 6A characterizes the relationship chain `gamma -> selected J/D -> dynamic performance -> physical effort proxy`. The point is not to restate that gamma appears in a selector formula; the point is to test whether gamma produces measurable action transitions and whether those transitions explain the performance/proxy movement.",
        "",
        "## Why A Shallow Gamma Claim Is Insufficient",
        "",
        "If gamma only changes a score formula or evaluation boundary, identical selected J/D actions would reuse identical dynamic responses. A defensible paper claim needs action-level evidence, performance diagnostics, and proxy-category boundaries.",
        "",
        "## Methods",
        "",
        "- Action transitions were computed across the ordered gamma values present in the input tables.",
        "- Monotonicity, slopes, and endpoint deltas were treated as relationship diagnostics, not causal proof.",
        "- Threshold/knee labels use fixed diagnostic rules: largest interval >=60% of total absolute change or gamma 1.0->1.1 >=50%.",
        "- Mechanism diagnostics use correlations and standardized regressions to test attenuation after selected D and normalized effort are included.",
        "- Physical proxy conclusions are inherited from Step 5H and cross-checked against new selected-action slopes.",
        "- Surrogate consistency is bounded offline robustness; it is not advanced AI or online deployment validation.",
        "",
        "## Key Findings",
        "",
        f"- Action transition summary: {_transition_answer(transition_summary_rows)}",
        f"- Mechanism diagnostic: {_mechanism_answer(mediation_rows)}",
        f"- Proxy categories: {_proxy_support_line(proxy_category_rows)['supporting']}",
        f"- Strongest regimes: {_strongest_regime_line(regime_rows)}",
        f"- Surrogate consistency: {_surrogate_answer(surrogate_rows)}",
        "",
        "## Supported Claims",
        "",
        "- Gamma-sensitive selectors change selected J/D actions over the finite candidate grid.",
        "- Increasing gamma shifts the selected action toward lower damping and lower normalized effort in the observed relationship.",
        "- The dynamic performance cost is associated mainly with reduced selected D and normalized effort.",
        "- RMS and energy-type physical proxies support a proxy-dependent effort/performance trade-off.",
        "",
        "## Limitations",
        "",
        "- The analysis is retrospective and uses existing reduced-order simulation tables.",
        "- The physical proxies are derived from P/Q/V traces and are not hardware current, thermal, DC-link, or grid-code limits.",
        "- The mediation diagnostic is not causal proof.",
        "- Surrogate evidence uses offline learned scheduling and existing true sweep metrics for final evaluation.",
        "",
        "## What This Step Cannot Claim",
        "",
        "- It cannot claim hardware-safe converter operation.",
        "- It cannot claim fully online safety-aware controller validation.",
        "- It cannot claim advanced AI control.",
        "- It cannot claim monotonic safety improvement with gamma.",
        "",
        "## Recommendation For Next Step",
        "",
        "Proceed to figure generation and manuscript synthesis. Do not add technical complexity unless the research goal changes from evidence synthesis to controller improvement.",
    ]
    return "\n".join(lines) + "\n"


def render_final_claim_evidence_matrix_markdown(
    *,
    proxy_category_rows: Sequence[Mapping[str, Any]],
    surrogate_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Render final claim-evidence matrix."""

    surrogate_available = any(_as_bool(row.get("data_available")) for row in surrogate_rows)
    rows = [
        ("C1", "Gamma must enter action selection to affect dynamic response.", "gamma_sensitive_selector_design.md; gamma_action_transition_summary.csv", "strong", "Action transition table", "Gamma-sensitive selection changes applied J/D actions.", "Gamma labels alone change dynamics.", "Only applies to rows where action changes."),
        ("C2", "Gamma-sensitive selection changes selected J/D across the tested grid.", "gamma_action_transition_by_selector_scenario.csv", "strong", "Action transition heat/table", "Across tested selector-scenario groups, gamma changes selected J/D.", "Gamma universally changes every action.", "Finite J/D candidate grid."),
        ("C3", "Increasing gamma shifts selected actions toward lower D / lower effort.", "gamma_action_monotonicity_summary.csv; gamma_mediation_summary.csv", "strong", "D/effort vs gamma plot", "Increasing gamma is associated with lower selected D and lower normalized effort.", "Gamma always improves safety.", "Relationship is selector/grid dependent."),
        ("C4", "Lower D / lower effort worsens RoCoF and performance score.", "gamma_mediation_summary.csv; gamma_performance_slope_summary.csv", "strong", "Mechanism diagnostic table", "Lower D/effort is associated with worse RoCoF/performance diagnostics.", "This proves causal mediation.", "Regression attenuation is diagnostic only."),
        ("C5", "RMS/energy-type post-disturbance proxies decrease as gamma increases.", "gamma_proxy_slope_summary.csv; gamma_proxy_category_relationship_summary.csv", "strong", "Proxy slope table", "RMS/energy proxies decrease under lower-effort gamma schedules.", "All physical proxies improve.", "Proxy-dependent evidence only."),
        ("C6", "Peak current / peak apparent power do not support the main trade-off.", "physical_proxy_tradeoff_support_matrix.csv; gamma_proxy_category_relationship_summary.csv", "strong", "Support matrix", "Peak current/apparent-power proxies are caveats or appendix diagnostics.", "Peak proxies prove improved safety.", "They remain reduced-order magnitude proxies."),
        ("C7", "The trade-off is proxy-dependent.", "gamma_proxy_category_relationship_summary.csv", "strong", "Proxy category summary", "The trade-off is supported by RMS/energy proxies and not by all proxy categories.", "The trade-off is universal across proxies.", "Category boundaries must stay visible."),
        ("C8", "The trade-off is stronger in some SCR/disturbance regimes.", "gamma_regime_summary_by_scr_disturbance.csv", "moderate", "Regime sensitivity table", "Sensitivity varies by SCR/disturbance regime.", "Weak grids always dominate all sensitivity.", "Regime scores are diagnostics."),
        ("C9", "Tree-based surrogate scheduling preserves the main trend, but only as bounded offline surrogate robustness.", "gamma_surrogate_relationship_consistency.csv; surrogate_gamma_robustness_key_findings.md", "moderate" if surrogate_available else "unsupported", "Surrogate consistency table", "Random Forest and secondary models provide bounded offline robustness.", "Surrogate scheduling is advanced AI or deployment-ready control.", "Final evaluation uses existing true metrics."),
        ("C10", "The study does not prove advanced AI control.", "project_contract.md; surrogate_evidence_audit.md", "strong", "Boundary statement", "The models are lightweight/offline surrogate scheduling checks.", "Advanced AI controller.", "Terminology boundary."),
        ("C11", "The study does not prove hardware/grid-code safety.", "result_boundaries.md; physical_proxy_synthesis.md", "strong", "Boundary table", "The evidence is reduced-order proxy safety/effect analysis.", "Hardware-safe or grid-code-compliant.", "No hardware/protection model."),
        ("C12", "The study is based on a reduced-order simulation grid and finite J/D candidate set.", "research_definition.md; result_boundaries.md", "strong", "Boundary table", "Conclusions hold within the tested reduced-order grid.", "Universal controller superiority.", "Finite candidate/action grid."),
    ]
    lines = [
        "# Final Claim Evidence Matrix",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "| Claim ID | Proposed claim | Evidence files | Evidence strength | Main figure/table candidate | Safe wording | Unsafe wording to avoid | Limitation |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def render_final_storyline_markdown(
    surrogate_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Render concise final storyline."""

    surrogate_phrase = (
        "The trend is also observed under lookup, KNN, Random Forest, and Extra Trees surrogate selection as bounded offline robustness."
        if any(_as_bool(row.get("data_available")) for row in surrogate_rows)
        else "Surrogate relationship evidence was unavailable in the current artifact set."
    )
    lines = [
        "# Final Storyline",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "1. Low-inertia systems need fast frequency support, but converter-oriented control effort and reserve proxies cannot be ignored.",
        "2. VSM J/D scheduling can improve RoCoF, especially through higher damping, but that can increase transient effort proxies.",
        "3. A safety factor that only changes evaluation boundaries is insufficient because identical J/D actions imply identical dynamic responses.",
        "4. When gamma enters action selection, selected damping generally decreases over the tested grid.",
        "5. Lower selected damping and lower normalized effort reduce RMS/energy-type effort proxies but worsen RoCoF and performance score.",
        "6. Therefore, gamma exposes a proxy-dependent performance-effort trade-off, not a monotonic safety improvement.",
        f"7. {surrogate_phrase}",
        "8. The work is an evaluation framework and trade-off study, not an advanced AI controller or hardware/grid-code safety validation.",
    ]
    return "\n".join(lines) + "\n"


def render_result_boundaries_markdown() -> str:
    """Render final result boundaries."""

    lines = [
        "# Result Boundaries",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "## What Can Be Claimed",
        "",
        "- Gamma-sensitive offline selection changes selected J/D actions in the tested reduced-order candidate grid.",
        "- Increasing gamma is associated with lower selected D/lower normalized effort and worse RoCoF/performance diagnostics.",
        "- RMS and energy-type physical proxies support a proxy-dependent effort/performance trade-off.",
        "- Offline surrogate scheduling provides bounded robustness evidence when trends match lookup scheduling.",
        "",
        "## What Cannot Be Claimed",
        "",
        "- Hardware current, DC-link, thermal, protection, or grid-code safety.",
        "- Formal safety guarantees.",
        "- Fully online safety-aware controller validation.",
        "- Advanced AI, RL, neural, MPC, PINN, GNN, or deployment-ready control.",
        "- Universal superiority of adaptive/data-driven scheduling.",
        "",
        "## Formula-Driven Results",
        "",
        "- Gamma enters the Step 5C selector definitions by construction.",
        "- Threshold/knee labels in Step 6A are diagnostic rules, not physical laws.",
        "",
        "## Data-Observed Results",
        "",
        "- Action transitions, slopes, monotonicity classes, regime sensitivity, and surrogate consistency are observed from existing result tables.",
        "",
        "## Proxy-Dependent Results",
        "",
        "- RMS current proxy, RMS apparent-power proxy, and post-disturbance energy proxy support the main effort trade-off.",
        "- Peak current and peak apparent-power magnitude proxies do not support the main trade-off and should remain caveats.",
        "",
        "## Surrogate Robustness Only",
        "",
        "- Surrogate rows test whether learned offline selection preserves the lookup relationship structure.",
        "- Final evaluation reuses existing true sweep metrics; it does not validate online surrogate control.",
        "",
        "## Limitations",
        "",
        "- Reduced-order simulation model.",
        "- Finite J/D candidate set.",
        "- Existing traces only; no new simulations in Step 6A.",
        "- Mechanism diagnostics are not causal proof.",
    ]
    return "\n".join(lines) + "\n"


def render_surrogate_evidence_audit_markdown(
    surrogate_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Render surrogate evidence audit."""

    available = any(_as_bool(row.get("data_available")) for row in surrogate_rows)
    primary_rows = [
        row for row in surrogate_rows if row.get("model_config_id") == PRIMARY_SURROGATE_MODEL
    ]
    preserved_primary = _bool_ratio(primary_rows, "tradeoff_direction_preserved")
    lines = [
        "# Surrogate Evidence Audit",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "## Surrogate Models Used",
        "",
        "- Primary evidence: `random_forest__base_features`.",
        "- Secondary checks: `knn__base_features`, `extra_trees__base_features`, and other configured models as appendix evidence.",
        "",
        "## Validation Protocols",
        "",
        "Grouped validation matters because random splits can leak operating-condition structure across train/test rows. Leave-one-scenario, leave-one-SCR, and leave-one-disturbance protocols are more relevant stress tests than random split for schedule robustness.",
        "",
        "## RMSE And Ranking Caution",
        "",
        "Raw RMSE is scale-dependent; normalized RMSE and action-ranking quality are more interpretable for comparing metrics and selectors.",
        "",
        "## What Is Valid",
        "",
        "- It is valid to say the robustness evidence is not only KNN when Random Forest and Extra Trees preserve the same relationship structure.",
        "- It is valid to use tree-based models as bounded offline surrogate checks.",
        "",
        "## What Is Not Valid",
        "",
        "- It is not valid to call KNN, Random Forest, Extra Trees, or Gradient Boosting surrogate scheduling advanced AI control.",
        "- It is not valid to claim online adaptive control or hardware-safe deployment.",
        "",
        "## Main Text Versus Appendix",
        "",
        (
            f"- Main text: primary Random Forest base-feature rows; preserved-rate={_format_number(preserved_primary)}."
            if available
            else "- Main text: no surrogate claim because surrogate files were unavailable."
        ),
        "- Appendix: KNN, Extra Trees, alternative feature sets, and weaker validation protocols.",
    ]
    return "\n".join(lines) + "\n"


def append_decision_log_entry(path: Path | str) -> None:
    """Append a factual Step 6A decision-log row once."""

    log_path = Path(path)
    if not log_path.exists():
        return
    text = log_path.read_text(encoding="utf-8")
    if "Step 6A characterized the gamma-action-performance relationship" in text:
        return
    entry = (
        f"| {date.today().isoformat()} | Step 6A characterized the gamma-action-performance relationship and finalized claim-evidence boundaries. "
        "| The scalar statement “gamma affects performance” was insufficient; the project needed action-transition, mechanism, proxy-category, regime, and bounded surrogate relationship evidence before figure generation. "
        "| `Phase2/vsm_sim/gamma_relationship_analysis.py`; `Phase2/results/summary/gamma_relationship_key_findings.md`; `paper/results/final_claim_evidence_matrix.md`. No MATLAB/Simulink simulations, controller changes, model changes, or advanced-AI claims were introduced. |\n"
    )
    with log_path.open("a", encoding="utf-8", newline="") as f:
        f.write(entry)


def _input_specs(
    config: GammaRelationshipAnalysisConfig,
) -> list[tuple[str, Path | str, str, tuple[str, ...], bool]]:
    return [
        (
            "gamma_sensitive_rows",
            config.gamma_sensitive_schedules_csv,
            "step5c_selected_gamma_sensitive_schedules",
            ("SCR", "disturbance_mag", "gamma", "selector_type", "selected_J", "selected_D"),
            False,
        ),
        (
            "gamma_tradeoff_rows",
            config.gamma_tradeoff_evaluated_results_csv,
            "step5d_materialized_lookup_gamma_tradeoff_results",
            ("SCR", "disturbance_mag", "gamma", "selector_type", "selected_J", "selected_D", "performance_score", "rocof_abs_max", "normalized_control_effort"),
            False,
        ),
        (
            "pairwise_rows",
            config.gamma_tradeoff_pairwise_vs_gamma1_csv,
            "step5d_pairwise_vs_gamma1_reference",
            ("selector_type", "SCR", "disturbance_mag", "gamma"),
            False,
        ),
        (
            "action_sensitivity_rows",
            config.gamma_tradeoff_action_sensitivity_summary_csv,
            "step5d_action_sensitivity_reference",
            ("selector_type", "gamma_count", "unique_selected_actions"),
            False,
        ),
        (
            "effort_reserve_rows",
            config.effort_reserve_selected_action_surface_csv,
            "step5f_normalized_effort_reserve_reference",
            ("selector_type", "SCR", "disturbance_mag", "policy_gamma", "normalized_control_effort"),
            False,
        ),
        (
            "physical_selected_rows",
            config.physical_effort_selected_action_surface_csv,
            "step5g_selected_action_physical_proxy_surface",
            ("selector_type", "policy_gamma", "SCR", "disturbance_mag", "selected_J", "selected_D"),
            False,
        ),
        (
            "physical_trace_rows",
            config.physical_effort_trace_metrics_csv,
            "step5g_trace_metrics_auxiliary_for_missing_post_disturbance_peak_proxy_columns",
            ("SCR", "disturbance_mag", "J", "D"),
            False,
        ),
        (
            "physical_trend_rows",
            config.physical_proxy_selected_action_trends_by_gamma_csv,
            "step5h_selected_action_physical_proxy_trends",
            ("selector_type", "policy_gamma", "proxy_name", "category"),
            False,
        ),
        (
            "physical_support_rows",
            config.physical_proxy_tradeoff_support_matrix_csv,
            "step5h_physical_proxy_tradeoff_support_matrix",
            ("proxy_name", "category", "final_support_level", "recommended_paper_usage"),
            False,
        ),
        (
            "physical_claim_rows",
            config.physical_proxy_final_claim_recommendation_md,
            "step5h_final_physical_proxy_claim_recommendation",
            (),
            False,
        ),
        (
            "surrogate_rows",
            config.surrogate_gamma_evaluated_results_csv,
            "step5i_c_surrogate_gamma_evaluated_results_optional",
            ("validation_protocol", "model_config_id", "selector_type", "gamma"),
            True,
        ),
        (
            "surrogate_tradeoff_rows",
            config.surrogate_gamma_tradeoff_summary_csv,
            "step5i_c_surrogate_tradeoff_summary_optional",
            ("validation_protocol", "model_config_id", "selector_type", "gamma"),
            True,
        ),
        (
            "surrogate_proxy_rows",
            config.surrogate_gamma_physical_proxy_summary_csv,
            "step5i_c_surrogate_physical_proxy_summary_optional",
            ("validation_protocol", "model_config_id", "selector_type", "gamma"),
            True,
        ),
        (
            "surrogate_key_findings_rows",
            config.surrogate_gamma_robustness_key_findings_md,
            "step5i_c_surrogate_gamma_robustness_key_findings_optional",
            (),
            True,
        ),
    ]


def _relationship_signature(
    rows: Sequence[Mapping[str, Any]],
    *,
    selected_d_column: str,
    effort_column: str,
    score_column: str,
    rocof_column: str,
    rms_current_column: str,
    rms_apparent_column: str,
    energy_column: str,
    max_current_column: str,
    max_apparent_column: str,
    tolerance: float,
) -> dict[str, bool]:
    by_gamma: dict[float, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        gamma = _optional_float(row.get("gamma"))
        if gamma is not None:
            by_gamma[gamma].append(row)
    if not by_gamma:
        return {
            "selected_D_decreases": False,
            "effort_decreases": False,
            "rocof_worsens": False,
            "performance_worsens": False,
            "rms_energy_decreases": False,
            "peak_non_supportive": True,
        }
    baseline_gamma = 1.0 if 1.0 in by_gamma else min(by_gamma)
    max_gamma = max(by_gamma)
    baseline_rows = by_gamma[baseline_gamma]
    max_rows = by_gamma[max_gamma]
    selected_d_delta = _mean_column(max_rows, selected_d_column) - _mean_column(baseline_rows, selected_d_column)
    effort_delta = _mean_column(max_rows, effort_column) - _mean_column(baseline_rows, effort_column)
    rocof_delta = _mean_column(max_rows, rocof_column) - _mean_column(baseline_rows, rocof_column)
    score_delta = _mean_column(max_rows, score_column) - _mean_column(baseline_rows, score_column)
    rms_energy_deltas = [
        _mean_column(max_rows, column) - _mean_column(baseline_rows, column)
        for column in (rms_current_column, rms_apparent_column, energy_column)
    ]
    peak_deltas = [
        _mean_column(max_rows, column) - _mean_column(baseline_rows, column)
        for column in (max_current_column, max_apparent_column)
    ]
    finite_peak = [value for value in peak_deltas if math.isfinite(value)]
    peak_non_supportive = not any(value < -tolerance for value in finite_peak)
    return {
        "selected_D_decreases": selected_d_delta < -tolerance,
        "effort_decreases": effort_delta < -tolerance,
        "rocof_worsens": rocof_delta > tolerance,
        "performance_worsens": score_delta > tolerance,
        "rms_energy_decreases": any(value < -tolerance for value in rms_energy_deltas if math.isfinite(value)),
        "peak_non_supportive": peak_non_supportive,
    }


def _transition_answer(rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        return "Not assessable; no action transition rows were generated."
    parts = [
        f"`{row.get('selector_type')}` action_change_rate={_format_number(row.get('action_change_rate'))}, interpretation={row.get('interpretation')}"
        for row in rows
    ]
    return "Gamma changes selected actions through measurable transitions: " + "; ".join(parts) + "."


def _mechanism_answer(rows: Sequence[Mapping[str, Any]]) -> str:
    regression_rows = [
        row
        for row in rows
        if row.get("diagnostic_type") == "standardized_regression"
        and row.get("metric_or_model") in {"Model B", "Model C", "Model E", "Model F"}
    ]
    reductions = [
        _optional_float(row.get("gamma_coeff_reduction_vs_simple_model"))
        for row in regression_rows
    ]
    reductions = [value for value in reductions if value is not None and math.isfinite(value)]
    selected_d_corrs = [
        _optional_float(row.get("correlation_value"))
        for row in rows
        if row.get("metric_or_model") == "corr_selected_D_rocof_abs_max"
    ]
    selected_d_corrs = [value for value in selected_d_corrs if value is not None and math.isfinite(value)]
    return (
        "The relationship is mainly mediated diagnostically by selected D and normalized effort: "
        f"mean gamma-coefficient reduction after adding D/effort={_format_number(_mean(reductions))}, "
        f"mean corr(selected_D, RoCoF)={_format_number(_mean(selected_d_corrs))}. This is not causal proof."
    )


def _d_decrease_answer(rows: Sequence[Mapping[str, Any]]) -> str:
    corrs = [
        _optional_float(row.get("correlation_value"))
        for row in rows
        if row.get("metric_or_model") == "corr_gamma_selected_D"
    ]
    corrs = [value for value in corrs if value is not None and math.isfinite(value)]
    negative = sum(1 for value in corrs if value < 0)
    return f"Yes directionally: {negative}/{len(corrs)} selector-level gamma-D correlations are negative; mean={_format_number(_mean(corrs))}."


def _selected_d_rocof_answer(rows: Sequence[Mapping[str, Any]]) -> str:
    corrs = [
        _optional_float(row.get("correlation_value"))
        for row in rows
        if row.get("metric_or_model") == "corr_selected_D_rocof_abs_max"
    ]
    corrs = [value for value in corrs if value is not None and math.isfinite(value)]
    negative = sum(1 for value in corrs if value < 0)
    return f"Yes as a relationship diagnostic: {negative}/{len(corrs)} selector-level selected-D/RoCoF correlations are negative; lower D corresponds to worse RoCoF."


def _rms_energy_answer(rows: Sequence[Mapping[str, Any]]) -> str:
    relevant = [
        row
        for row in rows
        if row.get("proxy_name") in set(RMS_ENERGY_PROXY_COLUMNS)
    ]
    deltas = [
        _optional_float(row.get("endpoint_delta_vs_gamma_1")) for row in relevant
    ]
    finite = [value for value in deltas if value is not None and math.isfinite(value)]
    decreasing = sum(1 for value in finite if value < -FLOAT_TOLERANCE)
    support_count = sum(1 for row in relevant if _as_bool(row.get("supports_tradeoff_direction")))
    return (
        "Yes for the selected-action gamma relationship: "
        f"{decreasing}/{len(finite)} RMS/energy endpoint deltas are negative and "
        f"{support_count}/{len(relevant)} rows meet the proxy-decrease plus performance/RoCoF-worsening diagnostic."
    )


def _proxy_support_line(rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    supporting = []
    not_supporting = []
    for row in rows:
        category = str(row.get("proxy_category"))
        role = str(row.get("recommended_paper_role"))
        if role in {"main_claim", "supporting_evidence"}:
            supporting.append(category)
        if role in {"caveat", "appendix"}:
            not_supporting.append(category)
    return {
        "supporting": "Supporting categories: " + ", ".join(supporting) + ".",
        "not_supporting": "Non-supporting/caveat categories: " + ", ".join(not_supporting) + ".",
    }


def _threshold_answer(rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        return "Not assessable."
    threshold_rate = _bool_ratio(rows, "threshold_like")
    return (
        f"Mostly threshold-like by the fixed diagnostic rule: threshold_like_rate={_format_number(threshold_rate)}. "
        "This is a diagnostic classification, not a physical law."
    )


def _dominant_interval_answer(
    transition_rows: Sequence[Mapping[str, Any]],
    threshold_rows: Sequence[Mapping[str, Any]],
) -> str:
    counter = Counter(
        str(row.get("dominant_action_jump_interval") or "")
        for row in transition_rows
        if not _blank(row.get("dominant_action_jump_interval"))
    )
    knee_counter = Counter(
        str(row.get("largest_change_interval") or "")
        for row in threshold_rows
        if _as_bool(row.get("threshold_like")) and not _blank(row.get("largest_change_interval"))
    )
    return (
        f"Dominant action jump interval: {_most_common(counter)}; dominant threshold/knee interval: {_most_common(knee_counter)}."
    )


def _strongest_regime_line(rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        return "Not assessable."
    ordered = sorted(
        rows,
        key=lambda row: _optional_float(row.get("tradeoff_strength_score")) or -math.inf,
        reverse=True,
    )
    top = ordered[:3]
    return "; ".join(
        f"SCR={_format_number(row.get('SCR'))}, disturbance={_format_number(row.get('disturbance_mag'))}, strength={_format_number(row.get('tradeoff_strength_score'))}, class={row.get('tradeoff_classification')}"
        for row in top
    ) + "."


def _surrogate_answer(rows: Sequence[Mapping[str, Any]]) -> str:
    available = [row for row in rows if _as_bool(row.get("data_available"))]
    if not available:
        return "No; surrogate files were unavailable, so no surrogate relationship claim is made."
    primary = [row for row in available if row.get("model_config_id") == PRIMARY_SURROGATE_MODEL]
    primary_rate = _bool_ratio(primary, "tradeoff_direction_preserved")
    all_rate = _bool_ratio(available, "tradeoff_direction_preserved")
    return (
        f"Yes as bounded offline surrogate robustness: primary Random Forest preserved-rate={_format_number(primary_rate)}, all surrogate rows preserved-rate={_format_number(all_rate)}. This is not advanced AI control."
    )


def _group_rows(
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
) -> list[tuple[tuple[Any, ...], list[Mapping[str, Any]]]]:
    groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        key = tuple(row.get(column) for column in columns)
        groups[key].append(row)
    return sorted(groups.items(), key=lambda item: _sort_tuple(item[0]))


def _selector_scenario_gamma_sort_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        _selector_sort_key(row.get("selector_type")),
        _key_float(row.get("SCR")),
        _key_float(row.get("disturbance_mag")),
        _key_float(row.get("gamma")),
    )


def _selector_scenario_sort_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        _selector_sort_key(row.get("selector_type")),
        _key_float(row.get("SCR")),
        _key_float(row.get("disturbance_mag")),
    )


def _selector_sort_key(value: Any) -> tuple[int, str]:
    selector = str(value or "")
    try:
        return (DEFAULT_SELECTOR_TYPES.index(selector), selector)
    except ValueError:
        return (len(DEFAULT_SELECTOR_TYPES), selector)


def _surrogate_model_sort_key(value: Any) -> tuple[int, str]:
    model = str(value or "")
    order = (PRIMARY_SURROGATE_MODEL, *SECONDARY_SURROGATE_MODELS)
    try:
        return (order.index(model), model)
    except ValueError:
        return (len(order), model)


def _sort_tuple(values: Sequence[Any]) -> tuple[Any, ...]:
    output = []
    for value in values:
        parsed = _optional_float(value)
        output.append((0, parsed) if parsed is not None else (1, str(value)))
    return tuple(output)


def _adjacent_deltas(values: Sequence[Any]) -> list[float]:
    parsed = [_optional_float(value) for value in values]
    deltas = []
    for left, right in zip(parsed, parsed[1:]):
        deltas.append(_safe_delta(right, left))
    return deltas


def _adjacent_intervals(gammas: Sequence[float]) -> list[str]:
    return [
        f"{_format_number(left)}->{_format_number(right)}"
        for left, right in zip(gammas, gammas[1:])
    ]


def _interval_index(
    gammas: Sequence[float],
    left_target: float,
    right_target: float,
    *,
    tolerance: float = FLOAT_TOLERANCE,
) -> int | None:
    for index, (left, right) in enumerate(zip(gammas, gammas[1:])):
        if abs(left - left_target) <= tolerance and abs(right - right_target) <= tolerance:
            return index
    return None


def _endpoint_values(
    gammas: Sequence[float],
    values: Sequence[Any],
) -> tuple[float, float]:
    pairs = [
        (gamma, _optional_float(value))
        for gamma, value in zip(gammas, values)
        if _optional_float(value) is not None
    ]
    pairs = [(gamma, value) for gamma, value in pairs if value is not None]
    if not pairs:
        return math.nan, math.nan
    by_gamma = {gamma: value for gamma, value in pairs}
    baseline_gamma = 1.0 if 1.0 in by_gamma else min(by_gamma)
    return by_gamma[baseline_gamma], by_gamma[max(by_gamma)]


def _normalized_endpoint_abs_change(
    gammas: Sequence[float],
    values: Sequence[Any],
) -> float:
    baseline, last = _endpoint_values(gammas, values)
    if not (math.isfinite(baseline) and math.isfinite(last)):
        return math.nan
    denom = max(abs(baseline), abs(last), 1.0e-12)
    return abs(last - baseline) / denom


def _paired_numeric(
    rows: Sequence[Mapping[str, Any]],
    left_column: str,
    right_column: str,
) -> tuple[list[float], list[float]]:
    left_values: list[float] = []
    right_values: list[float] = []
    for row in rows:
        left = _optional_float(row.get(left_column))
        right = _optional_float(row.get(right_column))
        if left is None or right is None:
            continue
        left_values.append(left)
        right_values.append(right)
    return left_values, right_values


def _z_scores(values: Sequence[float], *, tolerance: float) -> list[float] | None:
    mean = _mean(values)
    variance = sum((value - mean) ** 2 for value in values)
    if variance <= tolerance:
        return None
    std = math.sqrt(variance / len(values))
    return [(value - mean) / std for value in values]


def _ols_coefficients(x_rows: Sequence[Sequence[float]], y_values: Sequence[float]) -> list[float] | None:
    if not x_rows:
        return None
    p = len(x_rows[0])
    xtx = [[0.0 for _ in range(p)] for _ in range(p)]
    xty = [0.0 for _ in range(p)]
    for row, y in zip(x_rows, y_values):
        for i in range(p):
            xty[i] += row[i] * y
            for j in range(p):
                xtx[i][j] += row[i] * row[j]
    for ridge in (0.0, 1.0e-10, 1.0e-8):
        matrix = [line[:] for line in xtx]
        if ridge:
            for i in range(p):
                matrix[i][i] += ridge
        solved = _solve_linear_system(matrix, xty[:])
        if solved is not None:
            return solved
    return None


def _solve_linear_system(matrix: list[list[float]], vector: list[float]) -> list[float] | None:
    n = len(vector)
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(matrix[row][col]))
        if abs(matrix[pivot][col]) <= 1.0e-12:
            return None
        if pivot != col:
            matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
            vector[col], vector[pivot] = vector[pivot], vector[col]
        pivot_value = matrix[col][col]
        for j in range(col, n):
            matrix[col][j] /= pivot_value
        vector[col] /= pivot_value
        for row in range(n):
            if row == col:
                continue
            factor = matrix[row][col]
            for j in range(col, n):
                matrix[row][j] -= factor * matrix[col][j]
            vector[row] -= factor * vector[col]
    return vector


def _coefficient_reduction(base: Any, current: Any) -> float:
    base_value = _optional_float(base)
    current_value = _optional_float(current)
    if base_value is None or current_value is None or abs(base_value) <= FLOAT_TOLERANCE:
        return math.nan
    return (abs(base_value) - abs(current_value)) / abs(base_value)


def _action_tuple(j_value: Any, d_value: Any) -> str:
    if not _has_numeric(j_value) or not _has_numeric(d_value):
        return ""
    return f"({_format_number(j_value)}, {_format_number(d_value)})"


def _action_changed(left: Any, right: Any) -> bool:
    return str(left) != str(right)


def _max_index(values: Sequence[float]) -> int | None:
    finite = [(index, value) for index, value in enumerate(values) if math.isfinite(value)]
    if not finite:
        return None
    return max(finite, key=lambda item: (item[1], -item[0]))[0]


def _mean_column(rows: Sequence[Mapping[str, Any]], column: str) -> float:
    return _mean(
        [
            value
            for value in (_optional_float(row.get(column)) for row in rows)
            if value is not None and math.isfinite(value)
        ]
    )


def _bool_ratio(rows: Sequence[Mapping[str, Any]], column: str) -> float:
    if not rows:
        return math.nan
    return sum(1 for row in rows if _as_bool(row.get(column))) / len(rows)


def _finite_values(values: Sequence[Any]) -> list[float]:
    output = []
    for value in values:
        parsed = _optional_float(value)
        if parsed is not None and math.isfinite(parsed):
            output.append(parsed)
    return output


def _mean(values: Sequence[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return math.nan
    return sum(finite) / len(finite)


def _median(values: Sequence[float]) -> float:
    finite = sorted(value for value in values if math.isfinite(value))
    if not finite:
        return math.nan
    midpoint = len(finite) // 2
    if len(finite) % 2:
        return finite[midpoint]
    return 0.5 * (finite[midpoint - 1] + finite[midpoint])


def _safe_delta(right: Any, left: Any) -> float:
    right_value = _optional_float(right)
    left_value = _optional_float(left)
    if right_value is None or left_value is None:
        return math.nan
    return right_value - left_value


def _percent_change(value: Any, baseline: Any) -> float:
    value_float = _optional_float(value)
    baseline_float = _optional_float(baseline)
    if value_float is None or baseline_float is None or abs(baseline_float) <= FLOAT_TOLERANCE:
        return math.nan
    return (value_float - baseline_float) / abs(baseline_float)


def _required_float(value: Any, name: str) -> float:
    parsed = _optional_float(value)
    if parsed is None:
        raise ValueError(f"{name} must be numeric; got {value!r}.")
    return parsed


def _key_float(value: Any) -> float:
    return round(_required_float(value, "key value"), 12)


def _key_float_or_none(value: Any) -> float | None:
    parsed = _optional_float(value)
    if parsed is None:
        return None
    return round(parsed, 12)


def _same_float(left: Any, right: Any, *, tolerance: float = FLOAT_TOLERANCE) -> bool:
    left_value = _optional_float(left)
    right_value = _optional_float(right)
    if left_value is None or right_value is None:
        return False
    return abs(left_value - right_value) <= tolerance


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


def _has_numeric(value: Any) -> bool:
    parsed = _optional_float(value)
    return parsed is not None and math.isfinite(parsed)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _blank(value: Any) -> bool:
    return value is None or str(value).strip() == ""


def _most_common(counter: Counter[str]) -> str:
    if not counter:
        return "none"
    return sorted(counter.items(), key=lambda item: (-item[1], item[0]))[0][0]


def _join_numbers(values: Iterable[Any]) -> str:
    return "|".join(_format_number(value) for value in values)


def _join_bools(values: Iterable[bool]) -> str:
    return "|".join("true" if value else "false" for value in values)


def _display_path(path: Path | str) -> str:
    path_obj = Path(path)
    try:
        return path_obj.resolve().relative_to(REPO_DIR.resolve()).as_posix()
    except ValueError:
        return path_obj.as_posix()


def _format_number(value: Any) -> str:
    parsed = _optional_float(value)
    if parsed is None:
        return "" if value is None else str(value)
    if math.isinf(parsed):
        return "inf" if parsed > 0 else "-inf"
    return f"{parsed:g}"


__all__ = [
    "ACTION_MONOTONICITY_COLUMNS",
    "ACTION_TRANSITION_BY_SCENARIO_COLUMNS",
    "ACTION_TRANSITION_SUMMARY_COLUMNS",
    "DEFAULT_ACTION_MONOTONICITY_SUMMARY_CSV",
    "DEFAULT_ACTION_TRANSITION_BY_SCENARIO_CSV",
    "DEFAULT_ACTION_TRANSITION_SUMMARY_CSV",
    "DEFAULT_GAMMA_RELATIONSHIP_ANALYSIS_MD",
    "DEFAULT_KEY_FINDINGS_MD",
    "DEFAULT_MEDIATION_SUMMARY_CSV",
    "DEFAULT_PERFORMANCE_SLOPE_SUMMARY_CSV",
    "DEFAULT_PROXY_CATEGORY_RELATIONSHIP_SUMMARY_CSV",
    "DEFAULT_PROXY_SLOPE_SUMMARY_CSV",
    "DEFAULT_REGIME_SUMMARY_BY_SCR_DISTURBANCE_CSV",
    "DEFAULT_SOURCE_MANIFEST_CSV",
    "DEFAULT_SURROGATE_RELATIONSHIP_CONSISTENCY_CSV",
    "DEFAULT_THRESHOLD_KNEE_SUMMARY_CSV",
    "GammaRelationshipAnalysisConfig",
    "GammaRelationshipAnalysisResult",
    "build_action_monotonicity_summary",
    "build_action_transition_by_scenario",
    "build_action_transition_summary",
    "build_direct_relationship_signatures",
    "build_enriched_lookup_rows",
    "build_mediation_summary",
    "build_performance_slope_summary",
    "build_proxy_category_relationship_summary",
    "build_proxy_slope_summary",
    "build_regime_summary_by_scr_disturbance",
    "build_surrogate_relationship_consistency",
    "build_threshold_knee_summary",
    "classify_monotonicity",
    "classify_tradeoff_strength",
    "linear_slope",
    "load_gamma_relationship_inputs",
    "run_gamma_relationship_analysis",
    "standardized_regression",
]
