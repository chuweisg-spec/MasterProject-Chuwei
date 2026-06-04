"""Step 5I-C surrogate-driven gamma-sensitive scheduling robustness.

This module uses learned surrogate predictions to choose offline gamma-sensitive
J,D schedules, then evaluates the selected actions with existing true sweep
metrics. It does not run MATLAB/Simulink and does not change controller
behavior.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence

from .gamma_decomposition_analysis import (
    REPO_DIR,
    SUMMARY_DIR,
    read_csv_rows,
    write_csv,
    write_text,
)
from .gamma_sensitive_selector import (
    DEFAULT_GAMMAS,
    DEFAULT_SELECTOR_TYPES,
    select_gamma_sensitive_candidate,
)
from .surrogate_dataset import (
    DEFAULT_FEATURE_SCHEMA_CSV,
    DEFAULT_TARGET_SCHEMA_CSV,
    DEFAULT_TRAINING_DATASET_CSV,
    DEFAULT_VALIDATION_GROUPS_CSV,
)
from .surrogate_models import (
    BASE_FEATURES,
    BASE_PLUS_EFFORT_FEATURES,
    LEAVE_ONE_DISTURBANCE_OUT,
    LEAVE_ONE_SCENARIO_OUT,
    LEAVE_ONE_SCR_OUT,
    build_group_validation_folds,
    estimator_type,
    feature_matrix,
    fit_surrogate_estimator,
    model_hyperparameters,
    predict_surrogate_estimator,
    recommended_target_names,
    target_matrix,
)


DEFAULT_SURROGATE_MODEL_REGISTRY_CSV = SUMMARY_DIR / "surrogate_model_registry.csv"
DEFAULT_SURROGATE_MODEL_VALIDATION_KEY_FINDINGS_MD = (
    SUMMARY_DIR / "surrogate_model_validation_key_findings.md"
)
DEFAULT_SURROGATE_METRIC_ERROR_SUMMARY_CSV = (
    SUMMARY_DIR / "surrogate_metric_error_summary.csv"
)
DEFAULT_SURROGATE_RANK_QUALITY_SUMMARY_CSV = (
    SUMMARY_DIR / "surrogate_rank_quality_summary.csv"
)
DEFAULT_GAMMA_SENSITIVE_SCHEDULES_CSV = (
    SUMMARY_DIR / "gamma_sensitive_schedules.csv"
)
DEFAULT_GAMMA_TRADEOFF_EVALUATED_RESULTS_CSV = (
    SUMMARY_DIR / "gamma_tradeoff_evaluated_results.csv"
)
DEFAULT_PHYSICAL_PROXY_TRADEOFF_SUPPORT_MATRIX_CSV = (
    SUMMARY_DIR / "physical_proxy_tradeoff_support_matrix.csv"
)

DEFAULT_SOURCE_MANIFEST_CSV = (
    SUMMARY_DIR / "surrogate_gamma_scheduling_source_manifest.csv"
)
DEFAULT_MODEL_CONFIG_MANIFEST_CSV = (
    SUMMARY_DIR / "surrogate_gamma_model_config_manifest.csv"
)
DEFAULT_PREDICTED_CANDIDATE_METRICS_CSV = (
    SUMMARY_DIR / "surrogate_gamma_predicted_candidate_metrics.csv"
)
DEFAULT_SCHEDULES_CSV = SUMMARY_DIR / "surrogate_gamma_schedules.csv"
DEFAULT_EVALUATED_RESULTS_CSV = (
    SUMMARY_DIR / "surrogate_gamma_evaluated_results.csv"
)
DEFAULT_ACTION_SENSITIVITY_SUMMARY_CSV = (
    SUMMARY_DIR / "surrogate_gamma_action_sensitivity_summary.csv"
)
DEFAULT_TRADEOFF_SUMMARY_BY_MODEL_GAMMA_CSV = (
    SUMMARY_DIR / "surrogate_gamma_tradeoff_summary_by_model_gamma.csv"
)
DEFAULT_TRADEOFF_SUMMARY_BY_MODEL_SELECTOR_GAMMA_CSV = (
    SUMMARY_DIR / "surrogate_gamma_tradeoff_summary_by_model_selector_gamma.csv"
)
DEFAULT_COMPARISON_WITH_LOOKUP_CSV = (
    SUMMARY_DIR / "surrogate_gamma_comparison_with_lookup.csv"
)
DEFAULT_PHYSICAL_PROXY_SUMMARY_CSV = (
    SUMMARY_DIR / "surrogate_gamma_physical_proxy_summary.csv"
)
DEFAULT_KEY_FINDINGS_MD = (
    SUMMARY_DIR / "surrogate_gamma_robustness_key_findings.md"
)
DEFAULT_DOC_MD = REPO_DIR / "paper" / "safety" / (
    "surrogate_gamma_scheduling_robustness.md"
)

TARGET_COLUMNS: tuple[str, ...] = (
    "rocof_abs_max",
    "nadir",
    "nadir_deviation",
    "settling_time_freq",
    "max_voltage_dev",
    "performance_score",
    "rms_post_disturbance_current_proxy",
    "rms_post_disturbance_apparent_power_proxy",
    "post_disturbance_effort_energy_proxy",
)
OPTIONAL_TRUE_PROXY_COLUMNS: tuple[str, ...] = (
    "max_current_proxy",
    "max_apparent_power_proxy",
)
DYNAMIC_TRUE_COLUMNS: tuple[str, ...] = (
    "performance_score",
    "rocof_abs_max",
    "nadir",
    "nadir_deviation",
    "settling_time_freq",
    "max_voltage_dev",
)
EFFORT_TRUE_COLUMNS: tuple[str, ...] = (
    "normalized_control_effort",
    "rms_post_disturbance_current_proxy",
    "rms_post_disturbance_apparent_power_proxy",
    "post_disturbance_effort_energy_proxy",
)
MAIN_PROTOCOLS: tuple[str, ...] = (
    LEAVE_ONE_SCENARIO_OUT,
    LEAVE_ONE_SCR_OUT,
    LEAVE_ONE_DISTURBANCE_OUT,
)
PRIMARY_MODEL_CONFIG_ID = "random_forest__base_features"
SECONDARY_MODEL_CONFIG_ID = "extra_trees__base_features"
KNN_MODEL_CONFIG_ID = "knn_baseline__base_features"
FLOAT_TOL = 1.0e-9


@dataclass(frozen=True)
class SurrogateGammaModelConfig:
    """One Step 5I-C model/feature configuration."""

    model_config_id: str
    model_name: str
    feature_set_name: str
    feature_columns: tuple[str, ...]
    model_role: str


@dataclass(frozen=True)
class SurrogateGammaValidationProtocol:
    """One grouped validation protocol for Step 5I-C scheduling."""

    name: str
    group_column: str
    evidence_role: str


DEFAULT_MODEL_CONFIGS: tuple[SurrogateGammaModelConfig, ...] = (
    SurrogateGammaModelConfig(
        model_config_id="knn_baseline__base_features",
        model_name="knn_baseline",
        feature_set_name="base_features",
        feature_columns=BASE_FEATURES,
        model_role="baseline",
    ),
    SurrogateGammaModelConfig(
        model_config_id="random_forest__base_features",
        model_name="random_forest",
        feature_set_name="base_features",
        feature_columns=BASE_FEATURES,
        model_role="primary_evidence",
    ),
    SurrogateGammaModelConfig(
        model_config_id="extra_trees__base_features",
        model_name="extra_trees",
        feature_set_name="base_features",
        feature_columns=BASE_FEATURES,
        model_role="secondary_prediction_strong",
    ),
    SurrogateGammaModelConfig(
        model_config_id="random_forest__base_plus_effort_features",
        model_name="random_forest",
        feature_set_name="base_plus_effort_features",
        feature_columns=BASE_PLUS_EFFORT_FEATURES,
        model_role="effort_feature_sensitivity",
    ),
    SurrogateGammaModelConfig(
        model_config_id="extra_trees__base_plus_effort_features",
        model_name="extra_trees",
        feature_set_name="base_plus_effort_features",
        feature_columns=BASE_PLUS_EFFORT_FEATURES,
        model_role="effort_feature_sensitivity",
    ),
)

DEFAULT_VALIDATION_PROTOCOLS: tuple[SurrogateGammaValidationProtocol, ...] = (
    SurrogateGammaValidationProtocol(
        name=LEAVE_ONE_SCENARIO_OUT,
        group_column="scenario_group_id",
        evidence_role="main_evidence",
    ),
    SurrogateGammaValidationProtocol(
        name=LEAVE_ONE_SCR_OUT,
        group_column="scr_group_id",
        evidence_role="stress_test",
    ),
    SurrogateGammaValidationProtocol(
        name=LEAVE_ONE_DISTURBANCE_OUT,
        group_column="disturbance_group_id",
        evidence_role="hard_stress_test",
    ),
)


@dataclass(frozen=True)
class SurrogateGammaSchedulingConfig:
    """Input and output paths for Step 5I-C."""

    training_dataset_csv: Path | str = DEFAULT_TRAINING_DATASET_CSV
    feature_schema_csv: Path | str = DEFAULT_FEATURE_SCHEMA_CSV
    target_schema_csv: Path | str = DEFAULT_TARGET_SCHEMA_CSV
    validation_groups_csv: Path | str = DEFAULT_VALIDATION_GROUPS_CSV
    surrogate_model_registry_csv: Path | str = DEFAULT_SURROGATE_MODEL_REGISTRY_CSV
    surrogate_model_validation_key_findings_md: Path | str = (
        DEFAULT_SURROGATE_MODEL_VALIDATION_KEY_FINDINGS_MD
    )
    surrogate_metric_error_summary_csv: Path | str = (
        DEFAULT_SURROGATE_METRIC_ERROR_SUMMARY_CSV
    )
    surrogate_rank_quality_summary_csv: Path | str = (
        DEFAULT_SURROGATE_RANK_QUALITY_SUMMARY_CSV
    )
    gamma_sensitive_schedules_csv: Path | str = DEFAULT_GAMMA_SENSITIVE_SCHEDULES_CSV
    gamma_tradeoff_evaluated_results_csv: Path | str = (
        DEFAULT_GAMMA_TRADEOFF_EVALUATED_RESULTS_CSV
    )
    physical_proxy_tradeoff_support_matrix_csv: Path | str = (
        DEFAULT_PHYSICAL_PROXY_TRADEOFF_SUPPORT_MATRIX_CSV
    )
    gammas: tuple[float, ...] = DEFAULT_GAMMAS
    selector_types: tuple[str, ...] = DEFAULT_SELECTOR_TYPES
    model_configs: tuple[SurrogateGammaModelConfig, ...] = DEFAULT_MODEL_CONFIGS
    validation_protocols: tuple[SurrogateGammaValidationProtocol, ...] = (
        DEFAULT_VALIDATION_PROTOCOLS
    )
    source_manifest_csv: Path | str = DEFAULT_SOURCE_MANIFEST_CSV
    model_config_manifest_csv: Path | str = DEFAULT_MODEL_CONFIG_MANIFEST_CSV
    predicted_candidate_metrics_csv: Path | str = (
        DEFAULT_PREDICTED_CANDIDATE_METRICS_CSV
    )
    schedules_csv: Path | str = DEFAULT_SCHEDULES_CSV
    evaluated_results_csv: Path | str = DEFAULT_EVALUATED_RESULTS_CSV
    action_sensitivity_summary_csv: Path | str = (
        DEFAULT_ACTION_SENSITIVITY_SUMMARY_CSV
    )
    tradeoff_summary_by_model_gamma_csv: Path | str = (
        DEFAULT_TRADEOFF_SUMMARY_BY_MODEL_GAMMA_CSV
    )
    tradeoff_summary_by_model_selector_gamma_csv: Path | str = (
        DEFAULT_TRADEOFF_SUMMARY_BY_MODEL_SELECTOR_GAMMA_CSV
    )
    comparison_with_lookup_csv: Path | str = DEFAULT_COMPARISON_WITH_LOOKUP_CSV
    physical_proxy_summary_csv: Path | str = DEFAULT_PHYSICAL_PROXY_SUMMARY_CSV
    key_findings_md: Path | str = DEFAULT_KEY_FINDINGS_MD
    robustness_doc_md: Path | str = DEFAULT_DOC_MD
    allow_overwrite_result_files: bool = False


@dataclass(frozen=True)
class SurrogateGammaSchedulingResult:
    """In-memory Step 5I-C outputs."""

    source_manifest_rows: list[dict[str, Any]]
    model_config_manifest_rows: list[dict[str, Any]]
    predicted_candidate_metric_rows: list[dict[str, Any]]
    schedule_rows: list[dict[str, Any]]
    evaluated_result_rows: list[dict[str, Any]]
    action_sensitivity_rows: list[dict[str, Any]]
    tradeoff_by_model_gamma_rows: list[dict[str, Any]]
    tradeoff_by_model_selector_gamma_rows: list[dict[str, Any]]
    comparison_with_lookup_rows: list[dict[str, Any]]
    physical_proxy_summary_rows: list[dict[str, Any]]
    key_findings_markdown: str
    robustness_doc_markdown: str


SOURCE_MANIFEST_COLUMNS: tuple[str, ...] = (
    "source_file",
    "source_role",
    "row_count",
    "column_count",
    "columns_found",
    "compatible",
    "notes",
)
MODEL_CONFIG_MANIFEST_COLUMNS: tuple[str, ...] = (
    "model_config_id",
    "model_name",
    "feature_set_name",
    "model_role",
    "estimator_type",
    "hyperparameters",
    "feature_columns",
    "targets_trained",
    "registry_present",
    "notes",
)
PREDICTED_CANDIDATE_COLUMNS: tuple[str, ...] = (
    "validation_protocol",
    "fold_id",
    "heldout_group",
    "model_config_id",
    "model_name",
    "feature_set_name",
    "model_role",
    "row_id",
    "SCR",
    "disturbance_mag",
    "J",
    "D",
    *(f"predicted_{target}" for target in TARGET_COLUMNS),
    *(f"true_{target}" for target in TARGET_COLUMNS),
)
SCHEDULE_COLUMNS: tuple[str, ...] = (
    "validation_protocol",
    "fold_id",
    "heldout_group",
    "model_config_id",
    "model_name",
    "feature_set_name",
    "model_role",
    "selector_type",
    "SCR",
    "disturbance_mag",
    "gamma",
    "selected_J",
    "selected_D",
    "selected_candidate_row_id",
    "predicted_selection_score",
    "predicted_performance_score",
    "predicted_overall_safe",
    "predicted_violation_count",
    "predicted_total_violation_severity",
    "predicted_normalized_control_effort",
    "predicted_normalized_safety_risk",
    "fallback_used",
    "fallback_reason",
)
EVALUATED_RESULT_COLUMNS: tuple[str, ...] = (
    *SCHEDULE_COLUMNS,
    "true_performance_score",
    "true_rocof_abs_max",
    "true_nadir",
    "true_nadir_deviation",
    "true_settling_time_freq",
    "true_max_voltage_dev",
    "true_normalized_control_effort",
    "true_rms_post_disturbance_current_proxy",
    "true_rms_post_disturbance_apparent_power_proxy",
    "true_post_disturbance_effort_energy_proxy",
    "true_max_current_proxy",
    "true_max_apparent_power_proxy",
    "action_changed_vs_gamma_1",
    "dynamic_response_changed_vs_gamma_1",
    "effort_proxy_changed_vs_gamma_1",
    "effort_proxy_decreased_vs_gamma_1",
    "rocof_worsened_vs_gamma_1",
    "true_performance_delta_vs_gamma_1",
    "true_rocof_delta_vs_gamma_1",
    "true_effort_delta_vs_gamma_1",
    "true_rms_current_delta_vs_gamma_1",
    "true_rms_apparent_power_delta_vs_gamma_1",
    "true_energy_delta_vs_gamma_1",
    "lookup_selected_J",
    "lookup_selected_D",
    "matches_lookup_action",
    "lookup_true_performance_score",
    "lookup_true_rocof_abs_max",
    "lookup_true_normalized_control_effort",
    "lookup_true_rms_post_disturbance_current_proxy",
    "lookup_true_rms_post_disturbance_apparent_power_proxy",
    "lookup_true_post_disturbance_effort_energy_proxy",
    "true_performance_regret_vs_lookup",
    "true_rocof_delta_vs_lookup",
    "true_effort_delta_vs_lookup",
    "true_rms_current_delta_vs_lookup",
    "true_rms_apparent_power_delta_vs_lookup",
    "true_energy_delta_vs_lookup",
)
ACTION_SENSITIVITY_COLUMNS: tuple[str, ...] = (
    "validation_protocol",
    "model_config_id",
    "model_name",
    "feature_set_name",
    "model_role",
    "selector_type",
    "SCR",
    "disturbance_mag",
    "gamma_count",
    "unique_selected_actions",
    "gamma_changed_action",
    "dynamic_response_can_differ_across_gamma",
    "first_gamma_action",
    "last_gamma_action",
    "notes",
)
TRADEOFF_SUMMARY_BY_MODEL_GAMMA_COLUMNS: tuple[str, ...] = (
    "validation_protocol",
    "model_config_id",
    "model_name",
    "feature_set_name",
    "model_role",
    "gamma",
    "row_count",
    "mean_true_performance_score",
    "mean_true_rocof_abs_max",
    "mean_true_nadir_deviation",
    "mean_true_settling_time_freq",
    "mean_true_max_voltage_dev",
    "mean_true_normalized_control_effort",
    "mean_true_rms_current_proxy",
    "mean_true_rms_apparent_power_proxy",
    "mean_true_energy_proxy",
    "action_change_rate_vs_gamma_1",
    "dynamic_response_change_rate_vs_gamma_1",
    "effort_proxy_decrease_rate_vs_gamma_1",
    "rocof_worsen_rate_vs_gamma_1",
    "tradeoff_direction_preserved",
)
TRADEOFF_SUMMARY_BY_MODEL_SELECTOR_GAMMA_COLUMNS: tuple[str, ...] = (
    "validation_protocol",
    "model_config_id",
    "model_name",
    "feature_set_name",
    "model_role",
    "selector_type",
    "gamma",
    "row_count",
    "mean_true_performance_score",
    "mean_true_rocof_abs_max",
    "mean_true_nadir_deviation",
    "mean_true_settling_time_freq",
    "mean_true_max_voltage_dev",
    "mean_true_normalized_control_effort",
    "mean_true_rms_current_proxy",
    "mean_true_rms_apparent_power_proxy",
    "mean_true_energy_proxy",
    "action_change_rate_vs_gamma_1",
    "dynamic_response_change_rate_vs_gamma_1",
    "effort_proxy_decrease_rate_vs_gamma_1",
    "rocof_worsen_rate_vs_gamma_1",
    "tradeoff_direction_preserved",
)
COMPARISON_WITH_LOOKUP_COLUMNS: tuple[str, ...] = (
    "validation_protocol",
    "model_config_id",
    "model_name",
    "feature_set_name",
    "model_role",
    "selector_type",
    "gamma",
    "row_count",
    "action_match_rate",
    "mean_true_performance_regret_vs_lookup",
    "mean_true_rocof_delta_vs_lookup",
    "mean_true_effort_delta_vs_lookup",
    "mean_true_rms_current_proxy_delta_vs_lookup",
    "mean_true_rms_apparent_power_proxy_delta_vs_lookup",
    "mean_true_energy_proxy_delta_vs_lookup",
    "notes",
)
PHYSICAL_PROXY_SUMMARY_COLUMNS: tuple[str, ...] = (
    "validation_protocol",
    "model_config_id",
    "model_name",
    "feature_set_name",
    "model_role",
    "selector_type",
    "gamma",
    "row_count",
    "mean_true_rms_current_proxy",
    "mean_true_rms_apparent_power_proxy",
    "mean_true_energy_proxy",
    "mean_true_max_current_proxy",
    "mean_true_max_apparent_power_proxy",
    "proxy_support_direction",
)


def run_surrogate_gamma_scheduling(
    config: SurrogateGammaSchedulingConfig | None = None,
) -> SurrogateGammaSchedulingResult:
    """Run Step 5I-C and write all requested artifacts."""

    cfg = config or SurrogateGammaSchedulingConfig()
    output_paths = (
        cfg.source_manifest_csv,
        cfg.model_config_manifest_csv,
        cfg.predicted_candidate_metrics_csv,
        cfg.schedules_csv,
        cfg.evaluated_results_csv,
        cfg.action_sensitivity_summary_csv,
        cfg.tradeoff_summary_by_model_gamma_csv,
        cfg.tradeoff_summary_by_model_selector_gamma_csv,
        cfg.comparison_with_lookup_csv,
        cfg.physical_proxy_summary_csv,
        cfg.key_findings_md,
        cfg.robustness_doc_md,
    )
    if not cfg.allow_overwrite_result_files:
        existing = [Path(path) for path in output_paths if Path(path).exists()]
        if existing:
            names = ", ".join(_display_path(path) for path in existing)
            raise FileExistsError(
                "Refusing to overwrite existing Step 5I-C result files: " + names
            )

    inputs = load_surrogate_gamma_inputs(cfg)
    training_rows = inputs["training_rows"]
    training_columns = inputs["training_columns"]
    target_names = recommended_target_names(
        target_schema_rows=inputs["target_schema_rows"],
        training_columns=training_columns,
    )
    validate_step5ic_inputs(
        training_rows=training_rows,
        training_columns=training_columns,
        target_names=target_names,
        model_configs=cfg.model_configs,
        validation_protocols=cfg.validation_protocols,
    )
    source_manifest_rows = build_source_manifest_rows(inputs)
    model_config_manifest_rows = build_model_config_manifest_rows(
        model_configs=cfg.model_configs,
        target_names=target_names,
        registry_rows=inputs["model_registry_rows"],
    )
    predicted_candidate_rows = build_predicted_candidate_metric_rows(
        training_rows=training_rows,
        target_names=target_names,
        model_configs=cfg.model_configs,
        validation_protocols=cfg.validation_protocols,
    )
    schedule_rows = build_surrogate_gamma_schedule_rows(
        predicted_candidate_rows,
        gammas=cfg.gammas,
        selector_types=cfg.selector_types,
    )
    evaluated_rows = evaluate_surrogate_gamma_schedules(
        schedule_rows=schedule_rows,
        training_rows=training_rows,
        lookup_schedule_rows=inputs["lookup_schedule_rows"],
    )
    action_sensitivity_rows = build_action_sensitivity_summary(evaluated_rows)
    tradeoff_by_model_gamma_rows = summarize_tradeoff_by_model_gamma(
        evaluated_rows
    )
    tradeoff_by_model_selector_gamma_rows = (
        summarize_tradeoff_by_model_selector_gamma(evaluated_rows)
    )
    comparison_rows = summarize_comparison_with_lookup(evaluated_rows)
    physical_proxy_rows = summarize_physical_proxy_support(evaluated_rows)
    key_findings = render_key_findings_markdown(
        schedule_rows=schedule_rows,
        evaluated_rows=evaluated_rows,
        action_sensitivity_rows=action_sensitivity_rows,
        tradeoff_by_model_selector_gamma_rows=tradeoff_by_model_selector_gamma_rows,
        comparison_with_lookup_rows=comparison_rows,
        physical_proxy_summary_rows=physical_proxy_rows,
    )
    robustness_doc = render_robustness_doc_markdown(
        model_config_rows=model_config_manifest_rows,
        key_findings_markdown=key_findings,
    )

    write_csv(cfg.source_manifest_csv, SOURCE_MANIFEST_COLUMNS, source_manifest_rows)
    write_csv(
        cfg.model_config_manifest_csv,
        MODEL_CONFIG_MANIFEST_COLUMNS,
        model_config_manifest_rows,
    )
    write_csv(
        cfg.predicted_candidate_metrics_csv,
        PREDICTED_CANDIDATE_COLUMNS,
        predicted_candidate_rows,
    )
    write_csv(cfg.schedules_csv, SCHEDULE_COLUMNS, schedule_rows)
    write_csv(cfg.evaluated_results_csv, EVALUATED_RESULT_COLUMNS, evaluated_rows)
    write_csv(
        cfg.action_sensitivity_summary_csv,
        ACTION_SENSITIVITY_COLUMNS,
        action_sensitivity_rows,
    )
    write_csv(
        cfg.tradeoff_summary_by_model_gamma_csv,
        TRADEOFF_SUMMARY_BY_MODEL_GAMMA_COLUMNS,
        tradeoff_by_model_gamma_rows,
    )
    write_csv(
        cfg.tradeoff_summary_by_model_selector_gamma_csv,
        TRADEOFF_SUMMARY_BY_MODEL_SELECTOR_GAMMA_COLUMNS,
        tradeoff_by_model_selector_gamma_rows,
    )
    write_csv(
        cfg.comparison_with_lookup_csv,
        COMPARISON_WITH_LOOKUP_COLUMNS,
        comparison_rows,
    )
    write_csv(
        cfg.physical_proxy_summary_csv,
        PHYSICAL_PROXY_SUMMARY_COLUMNS,
        physical_proxy_rows,
    )
    write_text(cfg.key_findings_md, key_findings)
    write_text(cfg.robustness_doc_md, robustness_doc)

    return SurrogateGammaSchedulingResult(
        source_manifest_rows=source_manifest_rows,
        model_config_manifest_rows=model_config_manifest_rows,
        predicted_candidate_metric_rows=predicted_candidate_rows,
        schedule_rows=schedule_rows,
        evaluated_result_rows=evaluated_rows,
        action_sensitivity_rows=action_sensitivity_rows,
        tradeoff_by_model_gamma_rows=tradeoff_by_model_gamma_rows,
        tradeoff_by_model_selector_gamma_rows=tradeoff_by_model_selector_gamma_rows,
        comparison_with_lookup_rows=comparison_rows,
        physical_proxy_summary_rows=physical_proxy_rows,
        key_findings_markdown=key_findings,
        robustness_doc_markdown=robustness_doc,
    )


def load_surrogate_gamma_inputs(
    config: SurrogateGammaSchedulingConfig,
) -> dict[str, Any]:
    """Load Step 5I-C CSV/Markdown inputs."""

    training_rows, training_columns = read_csv_rows(config.training_dataset_csv)
    feature_schema_rows, feature_schema_columns = read_csv_rows(
        config.feature_schema_csv
    )
    target_schema_rows, target_schema_columns = read_csv_rows(
        config.target_schema_csv
    )
    validation_group_rows, validation_group_columns = read_csv_rows(
        config.validation_groups_csv
    )
    model_registry_rows, model_registry_columns = read_csv_rows(
        config.surrogate_model_registry_csv
    )
    metric_error_rows, metric_error_columns = read_csv_rows(
        config.surrogate_metric_error_summary_csv
    )
    rank_quality_rows, rank_quality_columns = read_csv_rows(
        config.surrogate_rank_quality_summary_csv
    )
    lookup_schedule_rows, lookup_schedule_columns = read_csv_rows(
        config.gamma_sensitive_schedules_csv
    )
    gamma_tradeoff_rows, gamma_tradeoff_columns = read_csv_rows(
        config.gamma_tradeoff_evaluated_results_csv
    )
    physical_support_rows, physical_support_columns = read_csv_rows(
        config.physical_proxy_tradeoff_support_matrix_csv
    )
    key_findings_path = Path(config.surrogate_model_validation_key_findings_md)
    key_findings_text = key_findings_path.read_text(encoding="utf-8")
    return {
        "training_rows": training_rows,
        "training_columns": training_columns,
        "feature_schema_rows": feature_schema_rows,
        "feature_schema_columns": feature_schema_columns,
        "target_schema_rows": target_schema_rows,
        "target_schema_columns": target_schema_columns,
        "validation_group_rows": validation_group_rows,
        "validation_group_columns": validation_group_columns,
        "model_registry_rows": model_registry_rows,
        "model_registry_columns": model_registry_columns,
        "metric_error_rows": metric_error_rows,
        "metric_error_columns": metric_error_columns,
        "rank_quality_rows": rank_quality_rows,
        "rank_quality_columns": rank_quality_columns,
        "lookup_schedule_rows": lookup_schedule_rows,
        "lookup_schedule_columns": lookup_schedule_columns,
        "gamma_tradeoff_rows": gamma_tradeoff_rows,
        "gamma_tradeoff_columns": gamma_tradeoff_columns,
        "physical_support_rows": physical_support_rows,
        "physical_support_columns": physical_support_columns,
        "key_findings_text": key_findings_text,
        "paths": {
            "training_dataset": Path(config.training_dataset_csv),
            "feature_schema": Path(config.feature_schema_csv),
            "target_schema": Path(config.target_schema_csv),
            "validation_groups": Path(config.validation_groups_csv),
            "model_registry": Path(config.surrogate_model_registry_csv),
            "model_validation_key_findings": key_findings_path,
            "metric_error_summary": Path(config.surrogate_metric_error_summary_csv),
            "rank_quality_summary": Path(config.surrogate_rank_quality_summary_csv),
            "gamma_sensitive_schedules": Path(config.gamma_sensitive_schedules_csv),
            "gamma_tradeoff_evaluated_results": Path(
                config.gamma_tradeoff_evaluated_results_csv
            ),
            "physical_proxy_tradeoff_support_matrix": Path(
                config.physical_proxy_tradeoff_support_matrix_csv
            ),
        },
    }


def validate_step5ic_inputs(
    *,
    training_rows: Sequence[Mapping[str, Any]],
    training_columns: Sequence[str],
    target_names: Sequence[str],
    model_configs: Sequence[SurrogateGammaModelConfig],
    validation_protocols: Sequence[SurrogateGammaValidationProtocol],
) -> None:
    """Validate Step 5I-C inputs before fitting any surrogate."""

    if not training_rows:
        raise ValueError("Surrogate training dataset is empty.")
    missing_targets = [target for target in TARGET_COLUMNS if target not in target_names]
    if missing_targets:
        raise ValueError(
            "Step 5I-C requires target columns: " + ", ".join(missing_targets)
        )
    present = set(training_columns)
    required_identity = {
        "row_id",
        "SCR",
        "disturbance_mag",
        "J",
        "D",
        "scenario_group_id",
        "scr_group_id",
        "disturbance_group_id",
        "normalized_control_effort",
        *TARGET_COLUMNS,
    }
    missing_required = sorted(required_identity - present)
    if missing_required:
        raise ValueError(
            "Surrogate training dataset missing required columns: "
            + ", ".join(missing_required)
        )
    for model_config in model_configs:
        missing_features = [
            column for column in model_config.feature_columns if column not in present
        ]
        if missing_features:
            raise ValueError(
                f"{model_config.model_config_id} missing feature columns: "
                + ", ".join(missing_features)
            )
    protocol_names = [protocol.name for protocol in validation_protocols]
    if any(name == "random_split" for name in protocol_names):
        raise ValueError("random_split must not be used for Step 5I-C scheduling.")
    unsupported = sorted(set(protocol_names) - set(MAIN_PROTOCOLS))
    if unsupported:
        raise ValueError(
            "Unsupported Step 5I-C validation protocol(s): " + ", ".join(unsupported)
        )


def build_source_manifest_rows(inputs: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Build a source manifest for Step 5I-C."""

    specs = (
        ("training_dataset", "step5ia_training_dataset", "training_rows", "training_columns"),
        ("feature_schema", "step5ia_feature_schema", "feature_schema_rows", "feature_schema_columns"),
        ("target_schema", "step5ia_target_schema", "target_schema_rows", "target_schema_columns"),
        ("validation_groups", "step5ia_validation_groups", "validation_group_rows", "validation_group_columns"),
        ("model_registry", "step5ib_model_registry", "model_registry_rows", "model_registry_columns"),
        ("metric_error_summary", "step5ib_metric_error_summary", "metric_error_rows", "metric_error_columns"),
        ("rank_quality_summary", "step5ib_rank_quality_summary", "rank_quality_rows", "rank_quality_columns"),
        ("gamma_sensitive_schedules", "step5c_lookup_gamma_sensitive_schedules", "lookup_schedule_rows", "lookup_schedule_columns"),
        ("gamma_tradeoff_evaluated_results", "step5d_lookup_evaluated_results", "gamma_tradeoff_rows", "gamma_tradeoff_columns"),
        ("physical_proxy_tradeoff_support_matrix", "step5h_physical_proxy_support_matrix", "physical_support_rows", "physical_support_columns"),
    )
    rows: list[dict[str, Any]] = []
    for path_key, role, rows_key, columns_key in specs:
        source_rows = inputs[rows_key]
        columns = inputs[columns_key]
        rows.append(
            _ordered(
                {
                    "source_file": _display_path(inputs["paths"][path_key]),
                    "source_role": role,
                    "row_count": len(source_rows),
                    "column_count": len(columns),
                    "columns_found": "|".join(columns),
                    "compatible": len(source_rows) > 0,
                    "notes": "Read-only existing input; not mutated by Step 5I-C.",
                },
                SOURCE_MANIFEST_COLUMNS,
            )
        )
    key_findings_text = str(inputs.get("key_findings_text") or "")
    rows.append(
        _ordered(
            {
                "source_file": _display_path(
                    inputs["paths"]["model_validation_key_findings"]
                ),
                "source_role": "step5ib_key_findings_context",
                "row_count": len(key_findings_text.splitlines()),
                "column_count": 0,
                "columns_found": "",
                "compatible": bool(key_findings_text.strip()),
                "notes": "Read-only Markdown context for model-role interpretation.",
            },
            SOURCE_MANIFEST_COLUMNS,
        )
    )
    return rows


def build_model_config_manifest_rows(
    *,
    model_configs: Sequence[SurrogateGammaModelConfig],
    target_names: Sequence[str],
    registry_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build the exact Step 5I-C model configuration manifest."""

    registry_keys = {
        (str(row.get("model_name") or ""), str(row.get("feature_set_name") or ""))
        for row in registry_rows
    }
    rows: list[dict[str, Any]] = []
    for model_config in model_configs:
        registry_present = (
            model_config.model_name,
            model_config.feature_set_name,
        ) in registry_keys
        if not registry_present:
            raise ValueError(
                "Required Step 5I-C model is missing from registry: "
                f"{model_config.model_config_id}"
            )
        rows.append(
            _ordered(
                {
                    "model_config_id": model_config.model_config_id,
                    "model_name": model_config.model_name,
                    "feature_set_name": model_config.feature_set_name,
                    "model_role": model_config.model_role,
                    "estimator_type": estimator_type(model_config.model_name),
                    "hyperparameters": json.dumps(
                        model_hyperparameters(model_config.model_name),
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                    "feature_columns": "|".join(model_config.feature_columns),
                    "targets_trained": "|".join(target_names),
                    "registry_present": registry_present,
                    "notes": _model_config_note(model_config),
                },
                MODEL_CONFIG_MANIFEST_COLUMNS,
            )
        )
    return rows


def build_predicted_candidate_metric_rows(
    *,
    training_rows: Sequence[Mapping[str, Any]],
    target_names: Sequence[str],
    model_configs: Sequence[SurrogateGammaModelConfig],
    validation_protocols: Sequence[SurrogateGammaValidationProtocol],
) -> list[dict[str, Any]]:
    """Train grouped surrogates and predict held-out candidate metrics."""

    validate_step5ic_inputs(
        training_rows=training_rows,
        training_columns=tuple(training_rows[0].keys()),
        target_names=target_names,
        model_configs=model_configs,
        validation_protocols=validation_protocols,
    )
    output: list[dict[str, Any]] = []
    y_all = target_matrix(training_rows, target_names)
    for model_config in model_configs:
        x_all = feature_matrix(training_rows, model_config.feature_columns)
        for protocol in validation_protocols:
            folds = build_group_validation_folds(
                training_rows,
                group_column=protocol.group_column,
                validation_protocol=protocol.name,
            )
            for fold in folds:
                x_train = x_all[list(fold.train_indices), :]
                y_train = y_all[list(fold.train_indices), :]
                x_test = x_all[list(fold.test_indices), :]
                estimator = fit_surrogate_estimator(
                    model_config.model_name,
                    x_train,
                    y_train,
                )
                predictions = predict_surrogate_estimator(estimator, x_test)
                test_rows = [training_rows[index] for index in fold.test_indices]
                for row_index, source_row in enumerate(test_rows):
                    row = {
                        "validation_protocol": protocol.name,
                        "fold_id": fold.fold_id,
                        "heldout_group": fold.test_group,
                        "model_config_id": model_config.model_config_id,
                        "model_name": model_config.model_name,
                        "feature_set_name": model_config.feature_set_name,
                        "model_role": model_config.model_role,
                        "row_id": source_row.get("row_id", ""),
                        "SCR": _required_float(source_row.get("SCR"), "SCR"),
                        "disturbance_mag": _required_float(
                            source_row.get("disturbance_mag"),
                            "disturbance_mag",
                        ),
                        "J": _required_float(source_row.get("J"), "J"),
                        "D": _required_float(source_row.get("D"), "D"),
                    }
                    prediction_by_target = {
                        target_name: float(predictions[row_index, target_index])
                        for target_index, target_name in enumerate(target_names)
                    }
                    for target_name in TARGET_COLUMNS:
                        row[f"predicted_{target_name}"] = prediction_by_target[
                            target_name
                        ]
                        row[f"true_{target_name}"] = _required_float(
                            source_row.get(target_name),
                            target_name,
                        )
                    output.append(_ordered(row, PREDICTED_CANDIDATE_COLUMNS))
    return output


def build_surrogate_gamma_schedule_rows(
    predicted_candidate_rows: Sequence[Mapping[str, Any]],
    *,
    gammas: Sequence[float] = DEFAULT_GAMMAS,
    selector_types: Sequence[str] = DEFAULT_SELECTOR_TYPES,
) -> list[dict[str, Any]]:
    """Apply gamma-sensitive selection to predicted candidate metrics only."""

    grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in predicted_candidate_rows:
        grouped[
            (
                row.get("validation_protocol"),
                row.get("fold_id"),
                row.get("heldout_group"),
                row.get("model_config_id"),
                row.get("model_name"),
                row.get("feature_set_name"),
                row.get("model_role"),
                _key_float(row.get("SCR")),
                _key_float(row.get("disturbance_mag")),
            )
        ].append(row)

    output: list[dict[str, Any]] = []
    for key in sorted(grouped, key=_sort_tuple):
        (
            validation_protocol,
            fold_id,
            heldout_group,
            model_config_id,
            model_name,
            feature_set_name,
            model_role,
            scr,
            disturbance,
        ) = key
        candidate_rows = _predicted_selection_candidate_rows(grouped[key])
        for selector_type in selector_types:
            for gamma in gammas:
                result = select_gamma_sensitive_candidate(
                    candidate_rows,
                    gamma=gamma,
                    selector_type=selector_type,
                )
                selected = result.selected_candidate
                output.append(
                    _ordered(
                        {
                            "validation_protocol": validation_protocol,
                            "fold_id": fold_id,
                            "heldout_group": heldout_group,
                            "model_config_id": model_config_id,
                            "model_name": model_name,
                            "feature_set_name": feature_set_name,
                            "model_role": model_role,
                            "selector_type": result.selector_type,
                            "SCR": scr,
                            "disturbance_mag": disturbance,
                            "gamma": result.gamma,
                            "selected_J": selected.get("J", ""),
                            "selected_D": selected.get("D", ""),
                            "selected_candidate_row_id": selected.get(
                                "candidate_id",
                                "",
                            ),
                            "predicted_selection_score": selected.get(
                                "selection_score",
                                "",
                            ),
                            "predicted_performance_score": selected.get(
                                "performance_score",
                                "",
                            ),
                            "predicted_overall_safe": selected.get(
                                "overall_safe",
                                "",
                            ),
                            "predicted_violation_count": selected.get(
                                "violation_count",
                                "",
                            ),
                            "predicted_total_violation_severity": selected.get(
                                "total_violation_severity",
                                "",
                            ),
                            "predicted_normalized_control_effort": selected.get(
                                "normalized_control_effort",
                                "",
                            ),
                            "predicted_normalized_safety_risk": selected.get(
                                "normalized_safety_risk",
                                "",
                            ),
                            "fallback_used": result.fallback_used,
                            "fallback_reason": result.fallback_reason,
                        },
                        SCHEDULE_COLUMNS,
                    )
                )
    return output


def evaluate_surrogate_gamma_schedules(
    *,
    schedule_rows: Sequence[Mapping[str, Any]],
    training_rows: Sequence[Mapping[str, Any]],
    lookup_schedule_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Evaluate surrogate-selected actions using true existing sweep metrics."""

    true_by_action = {_action_key(row): row for row in training_rows}
    lookup_by_key = {
        (
            str(row.get("selector_type") or ""),
            _key_float(row.get("SCR")),
            _key_float(row.get("disturbance_mag")),
            _key_float(row.get("gamma")),
        ): row
        for row in lookup_schedule_rows
    }
    evaluated: list[dict[str, Any]] = []
    for schedule in schedule_rows:
        true_row = _lookup_required_true_row(
            true_by_action,
            scr=schedule.get("SCR"),
            disturbance=schedule.get("disturbance_mag"),
            j_value=schedule.get("selected_J"),
            d_value=schedule.get("selected_D"),
        )
        lookup_row = lookup_by_key.get(
            (
                str(schedule.get("selector_type") or ""),
                _key_float(schedule.get("SCR")),
                _key_float(schedule.get("disturbance_mag")),
                _key_float(schedule.get("gamma")),
            )
        )
        lookup_true_row = None
        if lookup_row is not None:
            lookup_true_row = _lookup_required_true_row(
                true_by_action,
                scr=lookup_row.get("SCR"),
                disturbance=lookup_row.get("disturbance_mag"),
                j_value=lookup_row.get("selected_J"),
                d_value=lookup_row.get("selected_D"),
            )
        row = dict(schedule)
        row.update(_true_metric_fields(true_row, prefix="true_"))
        row.update(_lookup_fields(schedule, lookup_row, lookup_true_row))
        evaluated.append(_ordered(row, EVALUATED_RESULT_COLUMNS))

    _attach_gamma1_deltas(evaluated)
    return [_ordered(row, EVALUATED_RESULT_COLUMNS) for row in evaluated]


def build_action_sensitivity_summary(
    evaluated_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize gamma-induced action sensitivity per scenario."""

    grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in evaluated_rows:
        grouped[
            (
                row.get("validation_protocol"),
                row.get("model_config_id"),
                row.get("model_name"),
                row.get("feature_set_name"),
                row.get("model_role"),
                row.get("selector_type"),
                _key_float(row.get("SCR")),
                _key_float(row.get("disturbance_mag")),
            )
        ].append(row)
    output: list[dict[str, Any]] = []
    for key in sorted(grouped, key=_sort_tuple):
        rows = sorted(grouped[key], key=lambda row: _required_float(row.get("gamma"), "gamma"))
        actions = {
            _action_text(row.get("selected_J"), row.get("selected_D")) for row in rows
        }
        gamma_changed = len(actions) > 1
        output.append(
            _ordered(
                {
                    "validation_protocol": key[0],
                    "model_config_id": key[1],
                    "model_name": key[2],
                    "feature_set_name": key[3],
                    "model_role": key[4],
                    "selector_type": key[5],
                    "SCR": key[6],
                    "disturbance_mag": key[7],
                    "gamma_count": len({_key_float(row.get("gamma")) for row in rows}),
                    "unique_selected_actions": len(actions),
                    "gamma_changed_action": gamma_changed,
                    "dynamic_response_can_differ_across_gamma": gamma_changed,
                    "first_gamma_action": _action_text(
                        rows[0].get("selected_J"),
                        rows[0].get("selected_D"),
                    ),
                    "last_gamma_action": _action_text(
                        rows[-1].get("selected_J"),
                        rows[-1].get("selected_D"),
                    ),
                    "notes": (
                        "Gamma changes selected J,D, so true dynamic response can differ."
                        if gamma_changed
                        else "Selected J,D is identical across gamma."
                    ),
                },
                ACTION_SENSITIVITY_COLUMNS,
            )
        )
    return output


def summarize_tradeoff_by_model_gamma(
    evaluated_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize trade-off robustness by protocol, model, and gamma."""

    group_columns = (
        "validation_protocol",
        "model_config_id",
        "model_name",
        "feature_set_name",
        "model_role",
        "gamma",
    )
    return [
        _ordered(row, TRADEOFF_SUMMARY_BY_MODEL_GAMMA_COLUMNS)
        for row in _summarize_tradeoff(evaluated_rows, group_columns)
    ]


def summarize_tradeoff_by_model_selector_gamma(
    evaluated_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize trade-off robustness by protocol, model, selector, and gamma."""

    group_columns = (
        "validation_protocol",
        "model_config_id",
        "model_name",
        "feature_set_name",
        "model_role",
        "selector_type",
        "gamma",
    )
    return [
        _ordered(row, TRADEOFF_SUMMARY_BY_MODEL_SELECTOR_GAMMA_COLUMNS)
        for row in _summarize_tradeoff(evaluated_rows, group_columns)
    ]


def summarize_comparison_with_lookup(
    evaluated_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize surrogate-selected actions against lookup gamma schedules."""

    group_columns = (
        "validation_protocol",
        "model_config_id",
        "model_name",
        "feature_set_name",
        "model_role",
        "selector_type",
        "gamma",
    )
    grouped = _group_rows(evaluated_rows, group_columns)
    output: list[dict[str, Any]] = []
    for key in sorted(grouped, key=_sort_tuple):
        rows = grouped[key]
        match_rate = _mean_bool(row.get("matches_lookup_action") for row in rows)
        output.append(
            _ordered(
                {
                    **dict(zip(group_columns, key)),
                    "row_count": len(rows),
                    "action_match_rate": match_rate,
                    "mean_true_performance_regret_vs_lookup": _mean_column(
                        rows,
                        "true_performance_regret_vs_lookup",
                    ),
                    "mean_true_rocof_delta_vs_lookup": _mean_column(
                        rows,
                        "true_rocof_delta_vs_lookup",
                    ),
                    "mean_true_effort_delta_vs_lookup": _mean_column(
                        rows,
                        "true_effort_delta_vs_lookup",
                    ),
                    "mean_true_rms_current_proxy_delta_vs_lookup": _mean_column(
                        rows,
                        "true_rms_current_delta_vs_lookup",
                    ),
                    "mean_true_rms_apparent_power_proxy_delta_vs_lookup": _mean_column(
                        rows,
                        "true_rms_apparent_power_delta_vs_lookup",
                    ),
                    "mean_true_energy_proxy_delta_vs_lookup": _mean_column(
                        rows,
                        "true_energy_delta_vs_lookup",
                    ),
                    "notes": (
                        f"Matched lookup action in {sum(1 for row in rows if _as_bool(row.get('matches_lookup_action')))} "
                        f"of {len(rows)} rows."
                    ),
                },
                COMPARISON_WITH_LOOKUP_COLUMNS,
            )
        )
    return output


def summarize_physical_proxy_support(
    evaluated_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize whether Step 5H physical-proxy direction is preserved."""

    group_columns = (
        "validation_protocol",
        "model_config_id",
        "model_name",
        "feature_set_name",
        "model_role",
        "selector_type",
        "gamma",
    )
    grouped = _group_rows(evaluated_rows, group_columns)
    output: list[dict[str, Any]] = []
    for key in sorted(grouped, key=_sort_tuple):
        rows = grouped[key]
        output.append(
            _ordered(
                {
                    **dict(zip(group_columns, key)),
                    "row_count": len(rows),
                    "mean_true_rms_current_proxy": _mean_column(
                        rows,
                        "true_rms_post_disturbance_current_proxy",
                    ),
                    "mean_true_rms_apparent_power_proxy": _mean_column(
                        rows,
                        "true_rms_post_disturbance_apparent_power_proxy",
                    ),
                    "mean_true_energy_proxy": _mean_column(
                        rows,
                        "true_post_disturbance_effort_energy_proxy",
                    ),
                    "mean_true_max_current_proxy": _mean_column(
                        rows,
                        "true_max_current_proxy",
                    ),
                    "mean_true_max_apparent_power_proxy": _mean_column(
                        rows,
                        "true_max_apparent_power_proxy",
                    ),
                    "proxy_support_direction": _physical_proxy_direction(rows),
                },
                PHYSICAL_PROXY_SUMMARY_COLUMNS,
            )
        )
    return output


def render_key_findings_markdown(
    *,
    schedule_rows: Sequence[Mapping[str, Any]],
    evaluated_rows: Sequence[Mapping[str, Any]],
    action_sensitivity_rows: Sequence[Mapping[str, Any]],
    tradeoff_by_model_selector_gamma_rows: Sequence[Mapping[str, Any]],
    comparison_with_lookup_rows: Sequence[Mapping[str, Any]],
    physical_proxy_summary_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Render Step 5I-C direct-answer key findings."""

    primary_action = _action_change_statement(
        action_sensitivity_rows,
        model_config_id=PRIMARY_MODEL_CONFIG_ID,
        validation_protocol=LEAVE_ONE_SCENARIO_OUT,
    )
    primary_tradeoff = _tradeoff_statement(
        tradeoff_by_model_selector_gamma_rows,
        model_config_id=PRIMARY_MODEL_CONFIG_ID,
        validation_protocol=LEAVE_ONE_SCENARIO_OUT,
    )
    primary_physical = _physical_statement(
        physical_proxy_summary_rows,
        model_config_id=PRIMARY_MODEL_CONFIG_ID,
        validation_protocol=LEAVE_ONE_SCENARIO_OUT,
    )
    extra_trees_statement = _model_agreement_statement(
        tradeoff_by_model_selector_gamma_rows,
        primary_model_config_id=PRIMARY_MODEL_CONFIG_ID,
        other_model_config_id=SECONDARY_MODEL_CONFIG_ID,
        validation_protocol=LEAVE_ONE_SCENARIO_OUT,
        label="ExtraTrees",
    )
    knn_statement = _model_agreement_statement(
        tradeoff_by_model_selector_gamma_rows,
        primary_model_config_id=PRIMARY_MODEL_CONFIG_ID,
        other_model_config_id=KNN_MODEL_CONFIG_ID,
        validation_protocol=LEAVE_ONE_SCENARIO_OUT,
        label="KNN",
    )
    base_plus_statement = _base_plus_effort_statement(
        tradeoff_by_model_selector_gamma_rows
    )
    loso_statement = _protocol_support_statement(
        tradeoff_by_model_selector_gamma_rows,
        model_config_id=PRIMARY_MODEL_CONFIG_ID,
        validation_protocol=LEAVE_ONE_SCENARIO_OUT,
        label="leave-one-scenario-out",
    )
    loscr_statement = _protocol_support_statement(
        tradeoff_by_model_selector_gamma_rows,
        model_config_id=PRIMARY_MODEL_CONFIG_ID,
        validation_protocol=LEAVE_ONE_SCR_OUT,
        label="leave-one-SCR-out",
    )
    lodist_statement = _protocol_support_statement(
        tradeoff_by_model_selector_gamma_rows,
        model_config_id=PRIMARY_MODEL_CONFIG_ID,
        validation_protocol=LEAVE_ONE_DISTURBANCE_OUT,
        label="leave-one-disturbance-out",
    )
    final_claim = _final_claim_recommendation(
        tradeoff_by_model_selector_gamma_rows,
        action_sensitivity_rows,
    )
    lookup_match = _lookup_statement(
        comparison_with_lookup_rows,
        model_config_id=PRIMARY_MODEL_CONFIG_ID,
        validation_protocol=LEAVE_ONE_SCENARIO_OUT,
    )
    lines = [
        "# Surrogate Gamma Scheduling Robustness Key Findings",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "This Step 5I-C artifact uses learned surrogate predictions for offline action selection and existing true sweep metrics for final evaluation. No MATLAB/Simulink simulations were run.",
        "",
        "## Direct Answers",
        "",
        f"1. How many surrogate-driven schedule rows were generated? {len(schedule_rows)} rows.",
        "2. Was selection based only on surrogate predictions? Yes. Candidate dynamic and physical metrics were passed to the selector only through `predicted_*` values.",
        "3. Was final evaluation based only on true sweep metrics? Yes. Selected J,D actions were rejoined to `surrogate_training_dataset.csv` true metrics by SCR, disturbance, J, and D.",
        f"4. Which model_config is primary evidence? `{PRIMARY_MODEL_CONFIG_ID}`.",
        f"5. Does `random_forest__base_features` reproduce gamma-induced action changes? {primary_action}",
        f"6. Does it reproduce the performance-effort trade-off direction? {primary_tradeoff}",
        f"7. Does it reproduce the Step 5H physical proxy conclusion? {primary_physical}",
        f"8. Does ExtraTrees agree or differ? {extra_trees_statement}",
        f"9. Does KNN differ from learned surrogates? {knn_statement}",
        f"10. Does base_plus_effort change the conclusion? {base_plus_statement}",
        f"11. Does leave-one-scenario-out support surrogate robustness? {loso_statement}",
        f"12. Does leave-one-SCR-out support or weaken it? {loscr_statement}",
        f"13. Does leave-one-disturbance-out fail or only weaken the claim? {lodist_statement}",
        f"14. Should the final paper claim surrogate-robustness, partial surrogate-robustness, or lookup-only robustness? {final_claim}",
        "15. What claims must be avoided? Avoid deployment-ready AI control, online adaptive control, formal safety guarantees, hardware/grid-code safety, and any claim that surrogate predictions were used for final performance evaluation.",
        "",
        "## Additional Audit Notes",
        "",
        f"- Evaluated rows generated: {len(evaluated_rows)}.",
        f"- Primary lookup comparison: {lookup_match}",
        "- Random split was not used for scheduling robustness.",
        "- `leave_one_disturbance_out` remains a hard extrapolation stress test, not a strong-evidence protocol.",
    ]
    return "\n".join(lines) + "\n"


def render_robustness_doc_markdown(
    *,
    model_config_rows: Sequence[Mapping[str, Any]],
    key_findings_markdown: str,
) -> str:
    """Render paper-side Step 5I-C documentation."""

    model_lines = [
        (
            f"- `{row['model_config_id']}`: model={row['model_name']}, "
            f"feature_set={row['feature_set_name']}, role={row['model_role']}."
        )
        for row in model_config_rows
    ]
    direct_answers = _extract_direct_answers(key_findings_markdown)
    lines = [
        "# Surrogate Gamma Scheduling Robustness",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "## Purpose of Step 5I-C",
        "",
        "Step 5I-C checks whether the gamma-sensitive scheduling trade-off remains visible when candidate metrics are predicted by learned surrogates rather than directly looked up before selection.",
        "",
        "## Why Learned Surrogate Robustness Was Needed",
        "",
        "Lookup-based gamma schedules already showed action-level conservativeness and performance changes. A surrogate-driven check tests whether that evidence is only a direct lookup artifact. This remains an offline robustness check, not an online controller.",
        "",
        "## Model Configurations",
        "",
        *model_lines,
        "",
        "## Validation Protocols",
        "",
        "- `leave_one_scenario_out`: main evidence.",
        "- `leave_one_scr_out`: stress test across held-out SCR groups.",
        "- `leave_one_disturbance_out`: hard stress test across held-out disturbance magnitudes.",
        "- `random_split` is excluded because it does not preserve complete held-out scenario candidate sets.",
        "",
        "## Selection Versus Evaluation",
        "",
        "Selection used only surrogate-predicted candidate metrics. Final evaluation used only true existing sweep metrics from `surrogate_training_dataset.csv` matched by SCR, disturbance magnitude, J, and D.",
        "",
        "## Lookup Comparison",
        "",
        "Each surrogate-selected action was compared with the Step 5C lookup gamma-sensitive schedule for the same SCR, disturbance, selector, and gamma. Performance and physical-proxy deltas were computed from true metrics, not predictions.",
        "",
        "## Feature-Set Sensitivity",
        "",
        "`base_features` is the cleaner primary evidence path. `base_plus_effort_features` is retained only as a sensitivity check because normalized effort features are action-derived and close to the conservativeness interpretation.",
        "",
        "## Physical Proxy Comparison",
        "",
        "The Step 5H boundary is retained: RMS current proxy, RMS apparent-power proxy, and post-disturbance energy are the main physical-proxy support. Peak current and peak apparent-power proxies are caveats, not main support.",
        "",
        "## Limitations",
        "",
        "- The dataset has 192 existing reduced-order candidate rows.",
        "- Surrogate predictions are offline estimates over a finite J,D grid.",
        "- The hard disturbance-held-out protocol is an extrapolation stress test.",
        "- No new dynamic simulation or hardware validation is introduced.",
        "",
        "## Claims",
        "",
        "This step can support, at most, partial learned-surrogate robustness if the main protocol and primary model preserve action changes and the performance-effort trade-off direction. It cannot support deployment-ready AI control, formal safety, hardware safety, grid-code compliance, or online adaptation claims.",
        "",
        "## Key Findings",
        "",
        *direct_answers,
        "",
        "## Recommendation For Final Synthesis",
        "",
        "Use the primary main-protocol result as bounded surrogate-robustness evidence, report SCR and disturbance stress tests separately, and keep the final wording within lookup/surrogate offline evidence boundaries.",
    ]
    return "\n".join(lines) + "\n"


def _predicted_selection_candidate_rows(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for row in rows:
        candidate = {
            "source_file": "surrogate_gamma_predicted_candidate_metrics.csv",
            "source_row_id": row.get("row_id", ""),
            "candidate_id": row.get("row_id", ""),
            "SCR": _required_float(row.get("SCR"), "SCR"),
            "disturbance_mag": _required_float(
                row.get("disturbance_mag"),
                "disturbance_mag",
            ),
            "J": _required_float(row.get("J"), "J"),
            "D": _required_float(row.get("D"), "D"),
        }
        for target in TARGET_COLUMNS:
            candidate[target] = _required_float(
                row.get(f"predicted_{target}"),
                f"predicted_{target}",
            )
        candidates.append(candidate)
    return candidates


def _lookup_required_true_row(
    true_by_action: Mapping[tuple[float, float, float, float], Mapping[str, Any]],
    *,
    scr: Any,
    disturbance: Any,
    j_value: Any,
    d_value: Any,
) -> Mapping[str, Any]:
    key = (
        _key_float(scr),
        _key_float(disturbance),
        _key_float(j_value),
        _key_float(d_value),
    )
    row = true_by_action.get(key)
    if row is None:
        raise ValueError(
            "No exact true sweep row for SCR="
            f"{scr}, disturbance_mag={disturbance}, J={j_value}, D={d_value}."
        )
    return row


def _true_metric_fields(
    true_row: Mapping[str, Any],
    *,
    prefix: str,
) -> dict[str, Any]:
    fields = {
        f"{prefix}performance_score": _required_float(
            true_row.get("performance_score"),
            "performance_score",
        ),
        f"{prefix}rocof_abs_max": _required_float(
            true_row.get("rocof_abs_max"),
            "rocof_abs_max",
        ),
        f"{prefix}nadir": _required_float(true_row.get("nadir"), "nadir"),
        f"{prefix}nadir_deviation": _required_float(
            true_row.get("nadir_deviation"),
            "nadir_deviation",
        ),
        f"{prefix}settling_time_freq": _required_float(
            true_row.get("settling_time_freq"),
            "settling_time_freq",
        ),
        f"{prefix}max_voltage_dev": _required_float(
            true_row.get("max_voltage_dev"),
            "max_voltage_dev",
        ),
        f"{prefix}normalized_control_effort": _required_float(
            true_row.get("normalized_control_effort"),
            "normalized_control_effort",
        ),
        f"{prefix}rms_post_disturbance_current_proxy": _required_float(
            true_row.get("rms_post_disturbance_current_proxy"),
            "rms_post_disturbance_current_proxy",
        ),
        f"{prefix}rms_post_disturbance_apparent_power_proxy": _required_float(
            true_row.get("rms_post_disturbance_apparent_power_proxy"),
            "rms_post_disturbance_apparent_power_proxy",
        ),
        f"{prefix}post_disturbance_effort_energy_proxy": _required_float(
            true_row.get("post_disturbance_effort_energy_proxy"),
            "post_disturbance_effort_energy_proxy",
        ),
    }
    for column in OPTIONAL_TRUE_PROXY_COLUMNS:
        fields[f"{prefix}{column}"] = _optional_float(true_row.get(column), "")
    return fields


def _lookup_fields(
    schedule: Mapping[str, Any],
    lookup_row: Mapping[str, Any] | None,
    lookup_true_row: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if lookup_row is None or lookup_true_row is None:
        return {
            "lookup_selected_J": "",
            "lookup_selected_D": "",
            "matches_lookup_action": "",
            "lookup_true_performance_score": "",
            "lookup_true_rocof_abs_max": "",
            "lookup_true_normalized_control_effort": "",
            "lookup_true_rms_post_disturbance_current_proxy": "",
            "lookup_true_rms_post_disturbance_apparent_power_proxy": "",
            "lookup_true_post_disturbance_effort_energy_proxy": "",
            "true_performance_regret_vs_lookup": "",
            "true_rocof_delta_vs_lookup": "",
            "true_effort_delta_vs_lookup": "",
            "true_rms_current_delta_vs_lookup": "",
            "true_rms_apparent_power_delta_vs_lookup": "",
            "true_energy_delta_vs_lookup": "",
        }
    lookup_j = _required_float(lookup_row.get("selected_J"), "lookup selected_J")
    lookup_d = _required_float(lookup_row.get("selected_D"), "lookup selected_D")
    matches = _same_float(schedule.get("selected_J"), lookup_j) and _same_float(
        schedule.get("selected_D"),
        lookup_d,
    )
    lookup_true = _true_metric_fields(lookup_true_row, prefix="lookup_true_")
    true_prefix = _true_metric_fields(
        _lookup_required_true_row(
            {_action_key(lookup_true_row): lookup_true_row},
            scr=lookup_true_row.get("SCR"),
            disturbance=lookup_true_row.get("disturbance_mag"),
            j_value=lookup_true_row.get("J"),
            d_value=lookup_true_row.get("D"),
        ),
        prefix="lookup_true_",
    )
    # Keep the explicit variable to make the deltas below auditable.
    del lookup_true
    true_fields = {
        "lookup_selected_J": lookup_j,
        "lookup_selected_D": lookup_d,
        "matches_lookup_action": matches,
        "lookup_true_performance_score": true_prefix["lookup_true_performance_score"],
        "lookup_true_rocof_abs_max": true_prefix["lookup_true_rocof_abs_max"],
        "lookup_true_normalized_control_effort": true_prefix[
            "lookup_true_normalized_control_effort"
        ],
        "lookup_true_rms_post_disturbance_current_proxy": true_prefix[
            "lookup_true_rms_post_disturbance_current_proxy"
        ],
        "lookup_true_rms_post_disturbance_apparent_power_proxy": true_prefix[
            "lookup_true_rms_post_disturbance_apparent_power_proxy"
        ],
        "lookup_true_post_disturbance_effort_energy_proxy": true_prefix[
            "lookup_true_post_disturbance_effort_energy_proxy"
        ],
    }
    return true_fields


def _attach_gamma1_deltas(evaluated: list[dict[str, Any]]) -> None:
    baseline_by_key: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    for row in evaluated:
        if _same_float(row.get("gamma"), 1.0):
            baseline_by_key[_gamma_baseline_key(row)] = row

    for row in evaluated:
        baseline = baseline_by_key.get(_gamma_baseline_key(row))
        if baseline is None:
            continue
        action_changed = not (
            _same_float(row.get("selected_J"), baseline.get("selected_J"))
            and _same_float(row.get("selected_D"), baseline.get("selected_D"))
        )
        dynamic_changed = any(
            not _same_float(
                row.get(f"true_{column}"),
                baseline.get(f"true_{column}"),
            )
            for column in DYNAMIC_TRUE_COLUMNS
        )
        effort_changed = any(
            not _same_float(
                row.get(f"true_{column}"),
                baseline.get(f"true_{column}"),
            )
            for column in EFFORT_TRUE_COLUMNS
        )
        perf_delta = _required_float(
            row.get("true_performance_score"),
            "true_performance_score",
        ) - _required_float(
            baseline.get("true_performance_score"),
            "baseline true_performance_score",
        )
        rocof_delta = _required_float(
            row.get("true_rocof_abs_max"),
            "true_rocof_abs_max",
        ) - _required_float(
            baseline.get("true_rocof_abs_max"),
            "baseline true_rocof_abs_max",
        )
        effort_delta = _required_float(
            row.get("true_normalized_control_effort"),
            "true_normalized_control_effort",
        ) - _required_float(
            baseline.get("true_normalized_control_effort"),
            "baseline true_normalized_control_effort",
        )
        rms_current_delta = _required_float(
            row.get("true_rms_post_disturbance_current_proxy"),
            "true_rms_post_disturbance_current_proxy",
        ) - _required_float(
            baseline.get("true_rms_post_disturbance_current_proxy"),
            "baseline true_rms_post_disturbance_current_proxy",
        )
        rms_apparent_delta = _required_float(
            row.get("true_rms_post_disturbance_apparent_power_proxy"),
            "true_rms_post_disturbance_apparent_power_proxy",
        ) - _required_float(
            baseline.get("true_rms_post_disturbance_apparent_power_proxy"),
            "baseline true_rms_post_disturbance_apparent_power_proxy",
        )
        energy_delta = _required_float(
            row.get("true_post_disturbance_effort_energy_proxy"),
            "true_post_disturbance_effort_energy_proxy",
        ) - _required_float(
            baseline.get("true_post_disturbance_effort_energy_proxy"),
            "baseline true_post_disturbance_effort_energy_proxy",
        )
        row["action_changed_vs_gamma_1"] = action_changed
        row["dynamic_response_changed_vs_gamma_1"] = dynamic_changed
        row["effort_proxy_changed_vs_gamma_1"] = effort_changed
        row["effort_proxy_decreased_vs_gamma_1"] = effort_delta < -FLOAT_TOL
        row["rocof_worsened_vs_gamma_1"] = rocof_delta > FLOAT_TOL
        row["true_performance_delta_vs_gamma_1"] = perf_delta
        row["true_rocof_delta_vs_gamma_1"] = rocof_delta
        row["true_effort_delta_vs_gamma_1"] = effort_delta
        row["true_rms_current_delta_vs_gamma_1"] = rms_current_delta
        row["true_rms_apparent_power_delta_vs_gamma_1"] = rms_apparent_delta
        row["true_energy_delta_vs_gamma_1"] = energy_delta
        _attach_lookup_deltas(row)


def _attach_lookup_deltas(row: dict[str, Any]) -> None:
    if _blank(row.get("lookup_selected_J")):
        return
    row["true_performance_regret_vs_lookup"] = _required_float(
        row.get("true_performance_score"),
        "true_performance_score",
    ) - _required_float(
        row.get("lookup_true_performance_score"),
        "lookup_true_performance_score",
    )
    row["true_rocof_delta_vs_lookup"] = _required_float(
        row.get("true_rocof_abs_max"),
        "true_rocof_abs_max",
    ) - _required_float(
        row.get("lookup_true_rocof_abs_max"),
        "lookup_true_rocof_abs_max",
    )
    row["true_effort_delta_vs_lookup"] = _required_float(
        row.get("true_normalized_control_effort"),
        "true_normalized_control_effort",
    ) - _required_float(
        row.get("lookup_true_normalized_control_effort"),
        "lookup_true_normalized_control_effort",
    )
    row["true_rms_current_delta_vs_lookup"] = _required_float(
        row.get("true_rms_post_disturbance_current_proxy"),
        "true_rms_post_disturbance_current_proxy",
    ) - _required_float(
        row.get("lookup_true_rms_post_disturbance_current_proxy"),
        "lookup_true_rms_post_disturbance_current_proxy",
    )
    row["true_rms_apparent_power_delta_vs_lookup"] = _required_float(
        row.get("true_rms_post_disturbance_apparent_power_proxy"),
        "true_rms_post_disturbance_apparent_power_proxy",
    ) - _required_float(
        row.get("lookup_true_rms_post_disturbance_apparent_power_proxy"),
        "lookup_true_rms_post_disturbance_apparent_power_proxy",
    )
    row["true_energy_delta_vs_lookup"] = _required_float(
        row.get("true_post_disturbance_effort_energy_proxy"),
        "true_post_disturbance_effort_energy_proxy",
    ) - _required_float(
        row.get("lookup_true_post_disturbance_effort_energy_proxy"),
        "lookup_true_post_disturbance_effort_energy_proxy",
    )


def _summarize_tradeoff(
    evaluated_rows: Sequence[Mapping[str, Any]],
    group_columns: Sequence[str],
) -> list[dict[str, Any]]:
    grouped = _group_rows(evaluated_rows, group_columns)
    output: list[dict[str, Any]] = []
    for key in sorted(grouped, key=_sort_tuple):
        rows = grouped[key]
        output.append(
            {
                **dict(zip(group_columns, key)),
                "row_count": len(rows),
                "mean_true_performance_score": _mean_column(
                    rows,
                    "true_performance_score",
                ),
                "mean_true_rocof_abs_max": _mean_column(rows, "true_rocof_abs_max"),
                "mean_true_nadir_deviation": _mean_column(
                    rows,
                    "true_nadir_deviation",
                ),
                "mean_true_settling_time_freq": _mean_column(
                    rows,
                    "true_settling_time_freq",
                ),
                "mean_true_max_voltage_dev": _mean_column(
                    rows,
                    "true_max_voltage_dev",
                ),
                "mean_true_normalized_control_effort": _mean_column(
                    rows,
                    "true_normalized_control_effort",
                ),
                "mean_true_rms_current_proxy": _mean_column(
                    rows,
                    "true_rms_post_disturbance_current_proxy",
                ),
                "mean_true_rms_apparent_power_proxy": _mean_column(
                    rows,
                    "true_rms_post_disturbance_apparent_power_proxy",
                ),
                "mean_true_energy_proxy": _mean_column(
                    rows,
                    "true_post_disturbance_effort_energy_proxy",
                ),
                "action_change_rate_vs_gamma_1": _mean_bool(
                    row.get("action_changed_vs_gamma_1") for row in rows
                ),
                "dynamic_response_change_rate_vs_gamma_1": _mean_bool(
                    row.get("dynamic_response_changed_vs_gamma_1") for row in rows
                ),
                "effort_proxy_decrease_rate_vs_gamma_1": _mean_bool(
                    row.get("effort_proxy_decreased_vs_gamma_1") for row in rows
                ),
                "rocof_worsen_rate_vs_gamma_1": _mean_bool(
                    row.get("rocof_worsened_vs_gamma_1") for row in rows
                ),
                "tradeoff_direction_preserved": _tradeoff_preserved(rows),
            }
        )
    return output


def _tradeoff_preserved(rows: Sequence[Mapping[str, Any]]) -> bool:
    if not rows:
        return False
    if all(_same_float(row.get("gamma"), 1.0) for row in rows):
        return True
    action_change_rate = _mean_bool(row.get("action_changed_vs_gamma_1") for row in rows)
    if action_change_rate <= FLOAT_TOL:
        return False
    mean_effort_delta = _mean_column(rows, "true_effort_delta_vs_gamma_1")
    mean_rocof_delta = _mean_column(rows, "true_rocof_delta_vs_gamma_1")
    mean_perf_delta = _mean_column(rows, "true_performance_delta_vs_gamma_1")
    return (
        mean_effort_delta < -FLOAT_TOL
        and mean_rocof_delta > FLOAT_TOL
        and mean_perf_delta >= -FLOAT_TOL
    )


def _physical_proxy_direction(rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        return "inconclusive"
    if all(_same_float(row.get("gamma"), 1.0) for row in rows):
        return "inconclusive"
    if _mean_bool(row.get("action_changed_vs_gamma_1") for row in rows) <= FLOAT_TOL:
        return "inconclusive"
    effort_delta = _mean_column(rows, "true_effort_delta_vs_gamma_1")
    rocof_delta = _mean_column(rows, "true_rocof_delta_vs_gamma_1")
    rms_current_delta = _mean_column(rows, "true_rms_current_delta_vs_gamma_1")
    rms_apparent_delta = _mean_column(
        rows,
        "true_rms_apparent_power_delta_vs_gamma_1",
    )
    energy_delta = _mean_column(rows, "true_energy_delta_vs_gamma_1")
    if (
        effort_delta < -FLOAT_TOL
        and rocof_delta > FLOAT_TOL
        and rms_current_delta <= FLOAT_TOL
        and rms_apparent_delta <= FLOAT_TOL
        and energy_delta <= FLOAT_TOL
    ):
        return "supports_step5h"
    if (
        effort_delta < -FLOAT_TOL
        and (
            rms_current_delta > FLOAT_TOL
            or rms_apparent_delta > FLOAT_TOL
            or energy_delta > FLOAT_TOL
        )
    ):
        return "weakens_step5h"
    return "inconclusive"


def _mean_relative_to_gamma1(
    rows: Sequence[Mapping[str, Any]],
    column: str,
) -> float:
    grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[_gamma_baseline_key(row)].append(row)
    deltas: list[float] = []
    for group_rows in grouped.values():
        baseline = next(
            (row for row in group_rows if _same_float(row.get("gamma"), 1.0)),
            None,
        )
        if baseline is None:
            continue
        baseline_value = _optional_float(baseline.get(column), "")
        if baseline_value is None:
            continue
        for row in group_rows:
            value = _optional_float(row.get(column), "")
            if value is not None:
                deltas.append(value - baseline_value)
    return _mean(deltas)


def _action_change_statement(
    rows: Sequence[Mapping[str, Any]],
    *,
    model_config_id: str,
    validation_protocol: str,
) -> str:
    selected = [
        row
        for row in rows
        if row.get("model_config_id") == model_config_id
        and row.get("validation_protocol") == validation_protocol
    ]
    if not selected:
        return "No action-sensitivity rows were available."
    changed = sum(1 for row in selected if _as_bool(row.get("gamma_changed_action")))
    return f"Yes, in {changed}/{len(selected)} selector-scenario groups." if changed else f"No, 0/{len(selected)} groups changed action."


def _tradeoff_statement(
    rows: Sequence[Mapping[str, Any]],
    *,
    model_config_id: str,
    validation_protocol: str,
) -> str:
    selected = [
        row
        for row in rows
        if row.get("model_config_id") == model_config_id
        and row.get("validation_protocol") == validation_protocol
        and not _same_float(row.get("gamma"), 1.0)
    ]
    if not selected:
        return "No non-baseline trade-off rows were available."
    preserved = sum(
        1 for row in selected if _as_bool(row.get("tradeoff_direction_preserved"))
    )
    return (
        f"Yes, preserved in {preserved}/{len(selected)} non-baseline selector-gamma summaries."
        if preserved
        else f"No, preserved in 0/{len(selected)} non-baseline summaries."
    )


def _physical_statement(
    rows: Sequence[Mapping[str, Any]],
    *,
    model_config_id: str,
    validation_protocol: str,
) -> str:
    selected = [
        row
        for row in rows
        if row.get("model_config_id") == model_config_id
        and row.get("validation_protocol") == validation_protocol
        and not _same_float(row.get("gamma"), 1.0)
    ]
    if not selected:
        return "No non-baseline physical-proxy summaries were available."
    support = sum(
        1 for row in selected if row.get("proxy_support_direction") == "supports_step5h"
    )
    weaken = sum(
        1 for row in selected if row.get("proxy_support_direction") == "weakens_step5h"
    )
    if support and not weaken:
        return f"Yes, {support}/{len(selected)} non-baseline summaries support Step 5H and none weaken it."
    if weaken:
        return f"Mixed: {support}/{len(selected)} support Step 5H, {weaken}/{len(selected)} weaken it."
    return f"Inconclusive: 0/{len(selected)} non-baseline summaries support Step 5H."


def _model_agreement_statement(
    rows: Sequence[Mapping[str, Any]],
    *,
    primary_model_config_id: str,
    other_model_config_id: str,
    validation_protocol: str,
    label: str,
) -> str:
    primary_rate = _preserved_rate(
        rows,
        model_config_id=primary_model_config_id,
        validation_protocol=validation_protocol,
    )
    other_rate = _preserved_rate(
        rows,
        model_config_id=other_model_config_id,
        validation_protocol=validation_protocol,
    )
    if math.isnan(other_rate):
        return f"{label} evidence is unavailable."
    delta = other_rate - primary_rate
    if abs(delta) <= 0.10:
        return f"{label} broadly agrees: preserved-rate={other_rate:g} versus primary={primary_rate:g}."
    if delta > 0:
        return f"{label} is stronger on this summary: preserved-rate={other_rate:g} versus primary={primary_rate:g}."
    return f"{label} is weaker: preserved-rate={other_rate:g} versus primary={primary_rate:g}."


def _base_plus_effort_statement(
    rows: Sequence[Mapping[str, Any]],
) -> str:
    base_rate = _preserved_rate(
        rows,
        model_config_id=PRIMARY_MODEL_CONFIG_ID,
        validation_protocol=LEAVE_ONE_SCENARIO_OUT,
    )
    plus_rate = _preserved_rate(
        rows,
        model_config_id="random_forest__base_plus_effort_features",
        validation_protocol=LEAVE_ONE_SCENARIO_OUT,
    )
    if math.isnan(plus_rate):
        return "Effort-feature sensitivity evidence is unavailable."
    if abs(plus_rate - base_rate) <= 0.10:
        return f"No material change: base={base_rate:g}, base_plus_effort={plus_rate:g}."
    if plus_rate > base_rate:
        return f"It strengthens only with effort features: base={base_rate:g}, base_plus_effort={plus_rate:g}; downgrade the primary claim."
    return f"It weakens with effort features: base={base_rate:g}, base_plus_effort={plus_rate:g}."


def _protocol_support_statement(
    rows: Sequence[Mapping[str, Any]],
    *,
    model_config_id: str,
    validation_protocol: str,
    label: str,
) -> str:
    rate = _preserved_rate(
        rows,
        model_config_id=model_config_id,
        validation_protocol=validation_protocol,
    )
    if math.isnan(rate):
        return f"{label}: unavailable."
    if validation_protocol == LEAVE_ONE_DISTURBANCE_OUT:
        if rate >= 0.75:
            return (
                f"{label}: does not fail the trend, but remains a hard "
                f"stress-test limitation; preserved-rate={rate:g}."
            )
        if rate >= 0.50:
            return f"{label}: weakens but does not fail the claim; preserved-rate={rate:g}."
        return f"{label}: fails as a hard extrapolation check; preserved-rate={rate:g}."
    if rate >= 0.75:
        return f"{label}: supports bounded surrogate robustness; preserved-rate={rate:g}."
    if rate >= 0.25:
        return f"{label}: weakens the claim; preserved-rate={rate:g}."
    return f"{label}: does not support the claim; preserved-rate={rate:g}."


def _final_claim_recommendation(
    tradeoff_rows: Sequence[Mapping[str, Any]],
    action_rows: Sequence[Mapping[str, Any]],
) -> str:
    primary_rate = _preserved_rate(
        tradeoff_rows,
        model_config_id=PRIMARY_MODEL_CONFIG_ID,
        validation_protocol=LEAVE_ONE_SCENARIO_OUT,
    )
    primary_actions = [
        row
        for row in action_rows
        if row.get("model_config_id") == PRIMARY_MODEL_CONFIG_ID
        and row.get("validation_protocol") == LEAVE_ONE_SCENARIO_OUT
    ]
    action_rate = _mean_bool(row.get("gamma_changed_action") for row in primary_actions)
    plus_rate = _preserved_rate(
        tradeoff_rows,
        model_config_id="random_forest__base_plus_effort_features",
        validation_protocol=LEAVE_ONE_SCENARIO_OUT,
    )
    if action_rate > 0 and primary_rate >= 0.50:
        return "partial learned-surrogate robustness."
    if plus_rate >= 0.50 and primary_rate < 0.50:
        return "downgraded; robustness depends on effort-augmented features."
    return "lookup-only robustness."


def _lookup_statement(
    rows: Sequence[Mapping[str, Any]],
    *,
    model_config_id: str,
    validation_protocol: str,
) -> str:
    selected = [
        row
        for row in rows
        if row.get("model_config_id") == model_config_id
        and row.get("validation_protocol") == validation_protocol
    ]
    if not selected:
        return "unavailable."
    mean_match = _mean_column(selected, "action_match_rate")
    mean_regret = _mean_column(selected, "mean_true_performance_regret_vs_lookup")
    return f"mean action_match_rate={mean_match:g}, mean performance regret={mean_regret:g}."


def _preserved_rate(
    rows: Sequence[Mapping[str, Any]],
    *,
    model_config_id: str,
    validation_protocol: str,
) -> float:
    selected = [
        row
        for row in rows
        if row.get("model_config_id") == model_config_id
        and row.get("validation_protocol") == validation_protocol
        and not _same_float(row.get("gamma"), 1.0)
    ]
    return _mean_bool(row.get("tradeoff_direction_preserved") for row in selected)


def _group_rows(
    rows: Sequence[Mapping[str, Any]],
    group_columns: Sequence[str],
) -> dict[tuple[Any, ...], list[Mapping[str, Any]]]:
    grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(column, "") for column in group_columns)].append(row)
    return grouped


def _action_key(row: Mapping[str, Any]) -> tuple[float, float, float, float]:
    return (
        _key_float(row.get("SCR")),
        _key_float(row.get("disturbance_mag")),
        _key_float(row.get("J")),
        _key_float(row.get("D")),
    )


def _gamma_baseline_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("validation_protocol"),
        row.get("fold_id"),
        row.get("heldout_group"),
        row.get("model_config_id"),
        row.get("selector_type"),
        _key_float(row.get("SCR")),
        _key_float(row.get("disturbance_mag")),
    )


def _model_config_note(model_config: SurrogateGammaModelConfig) -> str:
    if model_config.model_role == "primary_evidence":
        return "Primary ranking-sensitive Step 5I-C evidence path."
    if model_config.model_role == "secondary_prediction_strong":
        return "Secondary model with stronger Step 5I-B metric prediction."
    if model_config.model_role == "baseline":
        return "KNN baseline; used to test whether results are a learned-tree artifact."
    return "Effort-feature sensitivity only; not promoted as primary evidence."


def _extract_direct_answers(markdown: str) -> list[str]:
    lines = markdown.splitlines()
    output: list[str] = []
    in_direct_answers = False
    for line in lines:
        if line == "## Direct Answers":
            in_direct_answers = True
            continue
        if in_direct_answers and line.startswith("## "):
            break
        if in_direct_answers:
            output.append(line)
    return output


def _mean_column(rows: Sequence[Mapping[str, Any]], column: str) -> float:
    return _mean(
        [
            value
            for row in rows
            for value in [_optional_float(row.get(column), column)]
            if value is not None
        ]
    )


def _mean(values: Sequence[float]) -> float:
    if not values:
        return math.nan
    return sum(values) / len(values)


def _mean_bool(values: Any) -> float:
    parsed = list(values)
    if not parsed:
        return math.nan
    return sum(1 for value in parsed if _as_bool(value)) / len(parsed)


def _required_float(value: Any, name: str) -> float:
    parsed = _optional_float(value, name)
    if parsed is None or not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite numeric; got {value!r}.")
    return parsed


def _optional_float(value: Any, _name: str) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (float, int)):
        number = float(value)
    else:
        text = str(value).strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
    if math.isnan(number):
        return None
    return number


def _key_float(value: Any) -> float:
    return round(_required_float(value, "key value"), 12)


def _same_float(left: Any, right: Any, *, tol: float = FLOAT_TOL) -> bool:
    left_value = _optional_float(left, "left")
    right_value = _optional_float(right, "right")
    if left_value is None or right_value is None:
        return False
    return abs(left_value - right_value) <= tol


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _blank(value: Any) -> bool:
    return value is None or str(value).strip() == ""


def _action_text(j_value: Any, d_value: Any) -> str:
    return f"({_format_float(j_value)}, {_format_float(d_value)})"


def _format_float(value: Any) -> str:
    parsed = _optional_float(value, "number")
    if parsed is None:
        return ""
    return f"{parsed:g}"


def _sort_tuple(values: Sequence[Any]) -> tuple[Any, ...]:
    return tuple(_sort_value(value) for value in values)


def _sort_value(value: Any) -> tuple[int, float | str]:
    parsed = _optional_float(value, "sort")
    if parsed is None:
        return (1, str(value))
    return (0, parsed)


def _ordered(row: Mapping[str, Any], columns: Sequence[str]) -> dict[str, Any]:
    return {column: row.get(column, "") for column in columns}


def _display_path(path: Path | str) -> str:
    path_obj = Path(path)
    try:
        return path_obj.resolve().relative_to(REPO_DIR.resolve()).as_posix()
    except ValueError:
        return path_obj.as_posix()


__all__ = [
    "ACTION_SENSITIVITY_COLUMNS",
    "COMPARISON_WITH_LOOKUP_COLUMNS",
    "DEFAULT_ACTION_SENSITIVITY_SUMMARY_CSV",
    "DEFAULT_COMPARISON_WITH_LOOKUP_CSV",
    "DEFAULT_DOC_MD",
    "DEFAULT_EVALUATED_RESULTS_CSV",
    "DEFAULT_KEY_FINDINGS_MD",
    "DEFAULT_MODEL_CONFIG_MANIFEST_CSV",
    "DEFAULT_MODEL_CONFIGS",
    "DEFAULT_PHYSICAL_PROXY_SUMMARY_CSV",
    "DEFAULT_PREDICTED_CANDIDATE_METRICS_CSV",
    "DEFAULT_SCHEDULES_CSV",
    "DEFAULT_SOURCE_MANIFEST_CSV",
    "DEFAULT_TRADEOFF_SUMMARY_BY_MODEL_GAMMA_CSV",
    "DEFAULT_TRADEOFF_SUMMARY_BY_MODEL_SELECTOR_GAMMA_CSV",
    "DEFAULT_VALIDATION_PROTOCOLS",
    "EVALUATED_RESULT_COLUMNS",
    "MODEL_CONFIG_MANIFEST_COLUMNS",
    "PHYSICAL_PROXY_SUMMARY_COLUMNS",
    "PREDICTED_CANDIDATE_COLUMNS",
    "SCHEDULE_COLUMNS",
    "SOURCE_MANIFEST_COLUMNS",
    "TARGET_COLUMNS",
    "TRADEOFF_SUMMARY_BY_MODEL_GAMMA_COLUMNS",
    "TRADEOFF_SUMMARY_BY_MODEL_SELECTOR_GAMMA_COLUMNS",
    "SurrogateGammaModelConfig",
    "SurrogateGammaSchedulingConfig",
    "SurrogateGammaSchedulingResult",
    "SurrogateGammaValidationProtocol",
    "build_action_sensitivity_summary",
    "build_model_config_manifest_rows",
    "build_predicted_candidate_metric_rows",
    "build_source_manifest_rows",
    "build_surrogate_gamma_schedule_rows",
    "evaluate_surrogate_gamma_schedules",
    "render_key_findings_markdown",
    "render_robustness_doc_markdown",
    "run_surrogate_gamma_scheduling",
    "summarize_comparison_with_lookup",
    "summarize_physical_proxy_support",
    "summarize_tradeoff_by_model_gamma",
    "summarize_tradeoff_by_model_selector_gamma",
    "validate_step5ic_inputs",
]
