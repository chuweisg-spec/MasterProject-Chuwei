"""Materialize reused Step 5B safety-campaign evaluation tables.

This module joins the Step 5A campaign mapping to already-existing reduced-order
closed-loop J/D sweep metrics. It does not call MATLAB/Simulink and it does not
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
)


PHASE2_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PHASE2_DIR.parent
SUMMARY_DIR = PHASE2_DIR / "results" / "summary"

DEFAULT_GAMMA_MAPPING_CSV = SUMMARY_DIR / "safety_campaign_gamma_mapping.csv"
DEFAULT_UNIQUE_SIMULATION_MANIFEST_CSV = (
    SUMMARY_DIR / "safety_campaign_unique_simulation_manifest.csv"
)
DEFAULT_REUSE_MANIFEST_CSV = SUMMARY_DIR / "safety_campaign_reuse_manifest.csv"
DEFAULT_CLOSED_LOOP_JD_SWEEP_SUMMARY_CSV = (
    SUMMARY_DIR / "closed_loop_jd_sweep_summary.csv"
)

DEFAULT_SOURCE_MANIFEST_CSV = (
    SUMMARY_DIR / "safety_campaign_evaluation_source_manifest.csv"
)
DEFAULT_EVALUATED_RESULTS_CSV = (
    SUMMARY_DIR / "safety_campaign_evaluated_results.csv"
)
DEFAULT_CONSTRAINT_DETAILS_CSV = (
    SUMMARY_DIR / "safety_campaign_evaluation_constraint_details.csv"
)
DEFAULT_SUMMARY_BY_CONTROLLER_GAMMA_CSV = (
    SUMMARY_DIR / "safety_campaign_tradeoff_summary_by_controller_gamma.csv"
)
DEFAULT_SUMMARY_BY_SCR_GAMMA_CSV = (
    SUMMARY_DIR / "safety_campaign_tradeoff_summary_by_scr_gamma.csv"
)
DEFAULT_SUMMARY_BY_DISTURBANCE_GAMMA_CSV = (
    SUMMARY_DIR / "safety_campaign_tradeoff_summary_by_disturbance_gamma.csv"
)
DEFAULT_SUMMARY_BY_DEPLOYABLE_CONTROLLER_GAMMA_CSV = (
    SUMMARY_DIR
    / "safety_campaign_tradeoff_summary_by_deployable_controller_gamma.csv"
)
DEFAULT_ACTION_SENSITIVITY_SUMMARY_CSV = (
    SUMMARY_DIR / "safety_campaign_action_sensitivity_summary.csv"
)
DEFAULT_KEY_FINDINGS_MD = SUMMARY_DIR / "safety_campaign_evaluation_key_findings.md"
DEFAULT_CAMPAIGN_EVALUATION_DOC_MD = (
    REPO_DIR / "paper" / "safety" / "safety_campaign_evaluation.md"
)

ORACLE_CONTROLLER_LABELS: frozenset[str] = frozenset(
    {"oracle_safe_per_case", "unconstrained_oracle_per_case"}
)

METRIC_COLUMNS: tuple[str, ...] = (
    "score",
    "rocof_abs_max",
    "nadir",
    "nadir_deviation",
    "freq_peak",
    "settling_time_freq",
    "settling_time_voltage",
    "max_voltage_dev",
    "steady_state_error_freq",
    "steady_state_error_voltage",
    "status",
    "raw_json_path",
)

REQUIRED_GAMMA_MAPPING_COLUMNS: frozenset[str] = frozenset(
    {
        "controller_label",
        "controller_family",
        "SCR",
        "disturbance_mag",
        "gamma",
        "selected_J",
        "selected_D",
        "simulation_id",
        "selected_overall_safe",
        "fallback_used",
        "is_oracle",
        "not_deployable",
        "selection_ignored_safety",
    }
)
REQUIRED_UNIQUE_MANIFEST_COLUMNS: frozenset[str] = frozenset(
    {
        "simulation_id",
        "SCR",
        "disturbance_mag",
        "J",
        "D",
        "segment_duration",
        "reuse_source_file",
        "reuse_case_id",
        "needs_new_simulation",
    }
)
REQUIRED_REUSE_MANIFEST_COLUMNS: frozenset[str] = frozenset(
    {
        "simulation_id",
        "SCR",
        "disturbance_mag",
        "J",
        "D",
        "segment_duration",
        "reuse_source_file",
        "reuse_case_id",
        "needs_new_simulation",
    }
)
REQUIRED_SWEEP_COLUMNS: frozenset[str] = frozenset(
    {
        "case_id",
        "SCR",
        "disturbance_mag",
        "J",
        "D",
        "segment_duration",
        "score",
        "rocof_abs_max",
        "nadir",
        "max_voltage_dev",
        "settling_time_freq",
        "status",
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
)

EVALUATED_RESULT_COLUMNS: tuple[str, ...] = (
    "campaign_row_id",
    "controller_label",
    "controller_family",
    "SCR",
    "disturbance_mag",
    "gamma",
    "selected_J",
    "selected_D",
    "simulation_id",
    "reuse_case_id",
    "reuse_source_file",
    "dynamic_result_reused",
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
    "fallback_used",
    "is_oracle",
    "not_deployable",
    "deployable_controller",
    "include_in_main_deployable_comparison",
    "selection_ignored_safety",
    "selected_overall_safe",
    "selected_total_violation_severity_from_selection",
    "action_changed_vs_gamma_1",
    "same_simulation_as_gamma_1",
    "normalized_J_position",
    "normalized_D_position",
    "J_effort_proxy",
    "D_effort_proxy",
    "status",
    "raw_json_path",
    "source_table",
    "source_row_ref",
)

CONSTRAINT_DETAIL_COLUMNS: tuple[str, ...] = (
    "campaign_row_id",
    "controller_label",
    "SCR",
    "disturbance_mag",
    "gamma",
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
)

TRADEOFF_METRIC_COLUMNS: tuple[str, ...] = (
    "row_count",
    "deployable_row_count",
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
    "fallback_rate",
    "mean_selected_J",
    "mean_selected_D",
    "mean_normalized_J_position",
    "mean_normalized_D_position",
    "action_change_rate_vs_gamma_1",
    "duplicate_dynamic_response_rate_vs_gamma_1",
    "not_deployable_count",
)

SUMMARY_BY_CONTROLLER_GAMMA_COLUMNS: tuple[str, ...] = (
    "controller_label",
    "gamma",
    *TRADEOFF_METRIC_COLUMNS,
)
SUMMARY_BY_SCR_GAMMA_COLUMNS: tuple[str, ...] = (
    "SCR",
    "gamma",
    *TRADEOFF_METRIC_COLUMNS,
)
SUMMARY_BY_DISTURBANCE_GAMMA_COLUMNS: tuple[str, ...] = (
    "disturbance_mag",
    "gamma",
    *TRADEOFF_METRIC_COLUMNS,
)
SUMMARY_BY_DEPLOYABLE_CONTROLLER_GAMMA_COLUMNS: tuple[str, ...] = (
    "controller_label",
    "gamma",
    *TRADEOFF_METRIC_COLUMNS,
)

ACTION_SENSITIVITY_COLUMNS: tuple[str, ...] = (
    "controller_label",
    "SCR",
    "disturbance_mag",
    "gamma_value_count",
    "unique_selected_action_count",
    "gamma_changed_action",
    "unique_simulation_id_count",
    "dynamic_performance_can_differ_across_gamma",
    "duplicated_dynamic_response_note",
)


@dataclass(frozen=True)
class SafetyCampaignEvaluationConfig:
    """Input and output paths for Step 5B materialization."""

    gamma_mapping_csv: Path | str = DEFAULT_GAMMA_MAPPING_CSV
    unique_simulation_manifest_csv: Path | str = (
        DEFAULT_UNIQUE_SIMULATION_MANIFEST_CSV
    )
    reuse_manifest_csv: Path | str = DEFAULT_REUSE_MANIFEST_CSV
    closed_loop_jd_sweep_summary_csv: Path | str = (
        DEFAULT_CLOSED_LOOP_JD_SWEEP_SUMMARY_CSV
    )
    source_manifest_csv: Path | str = DEFAULT_SOURCE_MANIFEST_CSV
    evaluated_results_csv: Path | str = DEFAULT_EVALUATED_RESULTS_CSV
    constraint_details_csv: Path | str = DEFAULT_CONSTRAINT_DETAILS_CSV
    summary_by_controller_gamma_csv: Path | str = (
        DEFAULT_SUMMARY_BY_CONTROLLER_GAMMA_CSV
    )
    summary_by_scr_gamma_csv: Path | str = DEFAULT_SUMMARY_BY_SCR_GAMMA_CSV
    summary_by_disturbance_gamma_csv: Path | str = (
        DEFAULT_SUMMARY_BY_DISTURBANCE_GAMMA_CSV
    )
    summary_by_deployable_controller_gamma_csv: Path | str = (
        DEFAULT_SUMMARY_BY_DEPLOYABLE_CONTROLLER_GAMMA_CSV
    )
    action_sensitivity_summary_csv: Path | str = (
        DEFAULT_ACTION_SENSITIVITY_SUMMARY_CSV
    )
    key_findings_md: Path | str = DEFAULT_KEY_FINDINGS_MD
    campaign_evaluation_doc_md: Path | str = DEFAULT_CAMPAIGN_EVALUATION_DOC_MD
    allow_overwrite_result_files: bool = False


@dataclass(frozen=True)
class CampaignInputTables:
    """Loaded input rows and source manifest records."""

    gamma_mapping_rows: list[dict[str, str]]
    unique_simulation_rows: list[dict[str, str]]
    reuse_manifest_rows: list[dict[str, str]]
    sweep_rows: list[dict[str, str]]
    source_manifest_rows: list[dict[str, Any]]


@dataclass(frozen=True)
class SafetyCampaignEvaluationResult:
    """In-memory Step 5B outputs."""

    source_manifest_rows: list[dict[str, Any]]
    evaluated_result_rows: list[dict[str, Any]]
    constraint_detail_rows: list[dict[str, Any]]
    summary_by_controller_gamma_rows: list[dict[str, Any]]
    summary_by_scr_gamma_rows: list[dict[str, Any]]
    summary_by_disturbance_gamma_rows: list[dict[str, Any]]
    summary_by_deployable_controller_gamma_rows: list[dict[str, Any]]
    action_sensitivity_rows: list[dict[str, Any]]
    key_findings_markdown: str
    campaign_evaluation_doc_markdown: str


def run_safety_campaign_evaluation(
    config: SafetyCampaignEvaluationConfig | None = None,
) -> SafetyCampaignEvaluationResult:
    """Run Step 5B materialization and write configured artifacts."""

    cfg = config or SafetyCampaignEvaluationConfig()
    result_paths = (
        cfg.source_manifest_csv,
        cfg.evaluated_results_csv,
        cfg.constraint_details_csv,
        cfg.summary_by_controller_gamma_csv,
        cfg.summary_by_scr_gamma_csv,
        cfg.summary_by_disturbance_gamma_csv,
        cfg.summary_by_deployable_controller_gamma_csv,
        cfg.action_sensitivity_summary_csv,
        cfg.key_findings_md,
    )
    if not cfg.allow_overwrite_result_files:
        existing = [Path(path) for path in result_paths if Path(path).exists()]
        if existing:
            names = ", ".join(_display_path(path) for path in existing)
            raise FileExistsError(
                "Refusing to overwrite existing Step 5B result files: " + names
            )

    inputs = load_campaign_input_tables(cfg)
    validate_reuse_manifests(
        inputs.unique_simulation_rows,
        inputs.reuse_manifest_rows,
    )

    evaluated_rows, constraint_rows = materialize_evaluated_campaign_rows(
        gamma_mapping_rows=inputs.gamma_mapping_rows,
        unique_simulation_rows=inputs.unique_simulation_rows,
        sweep_rows=inputs.sweep_rows,
    )
    summary_by_controller_gamma = summarize_tradeoff_rows(
        evaluated_rows,
        group_columns=("controller_label", "gamma"),
        output_columns=SUMMARY_BY_CONTROLLER_GAMMA_COLUMNS,
    )
    summary_by_scr_gamma = summarize_tradeoff_rows(
        evaluated_rows,
        group_columns=("SCR", "gamma"),
        output_columns=SUMMARY_BY_SCR_GAMMA_COLUMNS,
    )
    summary_by_disturbance_gamma = summarize_tradeoff_rows(
        evaluated_rows,
        group_columns=("disturbance_mag", "gamma"),
        output_columns=SUMMARY_BY_DISTURBANCE_GAMMA_COLUMNS,
    )
    deployable_rows = [
        row
        for row in evaluated_rows
        if _as_bool(row.get("include_in_main_deployable_comparison"))
    ]
    summary_by_deployable_controller_gamma = summarize_tradeoff_rows(
        deployable_rows,
        group_columns=("controller_label", "gamma"),
        output_columns=SUMMARY_BY_DEPLOYABLE_CONTROLLER_GAMMA_COLUMNS,
    )
    action_sensitivity = build_action_sensitivity_summary(evaluated_rows)
    key_findings = render_key_findings_markdown(
        evaluated_rows=evaluated_rows,
        unique_simulation_rows=inputs.unique_simulation_rows,
        action_sensitivity_rows=action_sensitivity,
        summary_by_controller_gamma=summary_by_controller_gamma,
        summary_by_deployable_controller_gamma=summary_by_deployable_controller_gamma,
    )
    campaign_doc = render_campaign_evaluation_doc_markdown(
        source_manifest_rows=inputs.source_manifest_rows,
        evaluated_rows=evaluated_rows,
        action_sensitivity_rows=action_sensitivity,
    )

    write_csv(cfg.source_manifest_csv, SOURCE_MANIFEST_COLUMNS, inputs.source_manifest_rows)
    write_csv(cfg.evaluated_results_csv, EVALUATED_RESULT_COLUMNS, evaluated_rows)
    write_csv(cfg.constraint_details_csv, CONSTRAINT_DETAIL_COLUMNS, constraint_rows)
    write_csv(
        cfg.summary_by_controller_gamma_csv,
        SUMMARY_BY_CONTROLLER_GAMMA_COLUMNS,
        summary_by_controller_gamma,
    )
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
        cfg.summary_by_deployable_controller_gamma_csv,
        SUMMARY_BY_DEPLOYABLE_CONTROLLER_GAMMA_COLUMNS,
        summary_by_deployable_controller_gamma,
    )
    write_csv(
        cfg.action_sensitivity_summary_csv,
        ACTION_SENSITIVITY_COLUMNS,
        action_sensitivity,
    )
    write_text(cfg.key_findings_md, key_findings)
    write_text(cfg.campaign_evaluation_doc_md, campaign_doc)

    return SafetyCampaignEvaluationResult(
        source_manifest_rows=inputs.source_manifest_rows,
        evaluated_result_rows=evaluated_rows,
        constraint_detail_rows=constraint_rows,
        summary_by_controller_gamma_rows=summary_by_controller_gamma,
        summary_by_scr_gamma_rows=summary_by_scr_gamma,
        summary_by_disturbance_gamma_rows=summary_by_disturbance_gamma,
        summary_by_deployable_controller_gamma_rows=(
            summary_by_deployable_controller_gamma
        ),
        action_sensitivity_rows=action_sensitivity,
        key_findings_markdown=key_findings,
        campaign_evaluation_doc_markdown=campaign_doc,
    )


def load_campaign_input_tables(
    config: SafetyCampaignEvaluationConfig,
) -> CampaignInputTables:
    """Load Step 5A manifests and existing closed-loop sweep metrics."""

    gamma_rows, gamma_columns = read_csv_rows(config.gamma_mapping_csv)
    unique_rows, unique_columns = read_csv_rows(config.unique_simulation_manifest_csv)
    reuse_rows, reuse_columns = read_csv_rows(config.reuse_manifest_csv)
    sweep_rows, sweep_columns = read_csv_rows(config.closed_loop_jd_sweep_summary_csv)

    sources = [
        (
            config.gamma_mapping_csv,
            "step5a_gamma_mapping",
            gamma_rows,
            gamma_columns,
            REQUIRED_GAMMA_MAPPING_COLUMNS,
        ),
        (
            config.unique_simulation_manifest_csv,
            "step5a_unique_simulation_manifest",
            unique_rows,
            unique_columns,
            REQUIRED_UNIQUE_MANIFEST_COLUMNS,
        ),
        (
            config.reuse_manifest_csv,
            "step5a_reuse_manifest",
            reuse_rows,
            reuse_columns,
            REQUIRED_REUSE_MANIFEST_COLUMNS,
        ),
        (
            config.closed_loop_jd_sweep_summary_csv,
            "existing_reduced_order_closed_loop_sweep_metrics",
            sweep_rows,
            sweep_columns,
            REQUIRED_SWEEP_COLUMNS,
        ),
    ]
    manifest_rows: list[dict[str, Any]] = []
    missing_messages: list[str] = []
    for path, role, rows, columns, required in sources:
        missing = sorted(required - set(columns))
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
                },
                SOURCE_MANIFEST_COLUMNS,
            )
        )
        if missing:
            missing_messages.append(f"{Path(path).name}: {', '.join(missing)}")

    if missing_messages:
        raise ValueError(
            "Step 5B input files are missing required columns: "
            + "; ".join(missing_messages)
        )

    return CampaignInputTables(
        gamma_mapping_rows=gamma_rows,
        unique_simulation_rows=unique_rows,
        reuse_manifest_rows=reuse_rows,
        sweep_rows=sweep_rows,
        source_manifest_rows=manifest_rows,
    )


def validate_reuse_manifests(
    unique_simulation_rows: Sequence[Mapping[str, Any]],
    reuse_manifest_rows: Sequence[Mapping[str, Any]],
) -> None:
    """Fail clearly when Step 5A says any dynamic result needs a new run."""

    needs_new = [
        row
        for row in unique_simulation_rows
        if _as_bool(row.get("needs_new_simulation"))
    ]
    needs_new.extend(
        row for row in reuse_manifest_rows if _as_bool(row.get("needs_new_simulation"))
    )
    if needs_new:
        examples = ", ".join(
            str(row.get("simulation_id") or "") for row in needs_new[:5]
        )
        raise ValueError(
            f"{len(needs_new)} manifest rows require new simulation; Step 5B "
            f"must not fabricate dynamic metrics. Examples: {examples}"
        )


def materialize_evaluated_campaign_rows(
    *,
    gamma_mapping_rows: Sequence[Mapping[str, Any]],
    unique_simulation_rows: Sequence[Mapping[str, Any]],
    sweep_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Join planned rows to reused metrics and evaluate safety under gamma."""

    unique_by_simulation = {
        str(row.get("simulation_id") or ""): row for row in unique_simulation_rows
    }
    dynamic_by_case_id = {str(row.get("case_id") or ""): row for row in sweep_rows}
    dynamic_by_key = {
        _simulation_key(row): row for row in sweep_rows if _has_simulation_key(row)
    }
    grid = infer_candidate_grid_bounds(sweep_rows)
    gamma_1_reference = gamma_one_reference_rows(gamma_mapping_rows)

    evaluated_rows: list[dict[str, Any]] = []
    constraint_rows: list[dict[str, Any]] = []
    for campaign_row_id, mapping in enumerate(gamma_mapping_rows):
        simulation_id = str(mapping.get("simulation_id") or "")
        unique_row = unique_by_simulation.get(simulation_id)
        if unique_row is None:
            raise ValueError(
                f"Mapping row {campaign_row_id} references unknown simulation_id "
                f"{simulation_id!r}."
            )
        if _as_bool(unique_row.get("needs_new_simulation")):
            raise ValueError(
                f"Mapping row {campaign_row_id} requires a new simulation for "
                f"{simulation_id!r}; Step 5B cannot evaluate it."
            )

        dynamic_row = find_reused_dynamic_row(unique_row, dynamic_by_case_id, dynamic_by_key)
        selected_j = _required_float(mapping.get("selected_J"), "selected_J")
        selected_d = _required_float(mapping.get("selected_D"), "selected_D")
        gamma = _required_float(mapping.get("gamma"), "gamma")
        metrics = metrics_from_dynamic_row(dynamic_row)
        action_metadata = {"J": selected_j, "D": selected_d}
        constraints = enabled_proxy_constraints(metrics, action_metadata)
        evaluation = evaluate_safety(
            metrics,
            constraints=constraints,
            gamma=gamma,
            action_metadata=action_metadata,
        )
        action_changed, same_simulation = compare_to_gamma_one(
            mapping,
            gamma_1_reference,
        )

        evaluated = evaluated_result_row(
            campaign_row_id=campaign_row_id,
            mapping=mapping,
            unique_row=unique_row,
            dynamic_row=dynamic_row,
            evaluation=evaluation,
            selected_j=selected_j,
            selected_d=selected_d,
            action_changed_vs_gamma_1=action_changed,
            same_simulation_as_gamma_1=same_simulation,
            grid_bounds=grid,
        )
        evaluated_rows.append(evaluated)
        constraint_rows.extend(
            constraint_detail_rows_for_campaign_row(
                campaign_row_id=campaign_row_id,
                evaluated_row=evaluated,
                details=evaluation.details,
            )
        )

    return evaluated_rows, constraint_rows


def find_reused_dynamic_row(
    unique_row: Mapping[str, Any],
    dynamic_by_case_id: Mapping[str, Mapping[str, Any]],
    dynamic_by_key: Mapping[tuple[float, ...], Mapping[str, Any]],
) -> Mapping[str, Any]:
    """Find the closed-loop sweep row for a unique Step 5A simulation."""

    reuse_case_id = str(unique_row.get("reuse_case_id") or "")
    if reuse_case_id and reuse_case_id in dynamic_by_case_id:
        return dynamic_by_case_id[reuse_case_id]
    key = _simulation_key(unique_row)
    if key in dynamic_by_key:
        return dynamic_by_key[key]
    raise ValueError(
        "No reusable dynamic result found for simulation_id "
        f"{unique_row.get('simulation_id')!r} with reuse_case_id "
        f"{reuse_case_id!r}."
    )


def metrics_from_dynamic_row(dynamic_row: Mapping[str, Any]) -> dict[str, Any]:
    """Extract dynamic metrics for safety and performance evaluation."""

    metrics = {
        "rocof_abs_max": dynamic_row.get("rocof_abs_max", ""),
        "nadir": dynamic_row.get("nadir", ""),
        "max_voltage_dev": dynamic_row.get("max_voltage_dev", ""),
        "settling_time_freq": dynamic_row.get("settling_time_freq", ""),
        "status": dynamic_row.get("status", ""),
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
    """Enable proxy constraints whose metric/action key is available."""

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
    campaign_row_id: int,
    mapping: Mapping[str, Any],
    unique_row: Mapping[str, Any],
    dynamic_row: Mapping[str, Any],
    evaluation: AggregateSafetyEvaluation,
    selected_j: float,
    selected_d: float,
    action_changed_vs_gamma_1: bool | str,
    same_simulation_as_gamma_1: bool | str,
    grid_bounds: Mapping[str, tuple[float, float]],
) -> dict[str, Any]:
    """Render one evaluated campaign row."""

    not_deployable = _as_bool(mapping.get("not_deployable"))
    is_oracle = _as_bool(mapping.get("is_oracle"))
    controller_label = str(mapping.get("controller_label") or "")
    deployable_controller = not not_deployable
    include_in_main = (
        deployable_controller
        and not is_oracle
        and controller_label not in ORACLE_CONTROLLER_LABELS
    )
    normalized_j = normalized_position(selected_j, grid_bounds.get("J"))
    normalized_d = normalized_position(selected_d, grid_bounds.get("D"))
    row = {
        "campaign_row_id": campaign_row_id,
        "controller_label": controller_label,
        "controller_family": mapping.get("controller_family", ""),
        "SCR": _required_float(mapping.get("SCR"), "SCR"),
        "disturbance_mag": _required_float(
            mapping.get("disturbance_mag"),
            "disturbance_mag",
        ),
        "gamma": _required_float(mapping.get("gamma"), "gamma"),
        "selected_J": selected_j,
        "selected_D": selected_d,
        "simulation_id": mapping.get("simulation_id", ""),
        "reuse_case_id": unique_row.get("reuse_case_id", dynamic_row.get("case_id", "")),
        "reuse_source_file": unique_row.get("reuse_source_file", ""),
        "dynamic_result_reused": True,
        "performance_score": _optional_float(dynamic_row.get("score")),
        "rocof_abs_max": _optional_float(dynamic_row.get("rocof_abs_max")),
        "nadir": _optional_float(dynamic_row.get("nadir")),
        "nadir_deviation": _optional_float(dynamic_row.get("nadir_deviation")),
        "freq_peak": _optional_float(dynamic_row.get("freq_peak")),
        "settling_time_freq": _optional_float(dynamic_row.get("settling_time_freq")),
        "settling_time_voltage": _optional_float(
            dynamic_row.get("settling_time_voltage")
        ),
        "max_voltage_dev": _optional_float(dynamic_row.get("max_voltage_dev")),
        "steady_state_error_freq": _optional_float(
            dynamic_row.get("steady_state_error_freq")
        ),
        "steady_state_error_voltage": _optional_float(
            dynamic_row.get("steady_state_error_voltage")
        ),
        "evaluated_overall_safe": evaluation.overall_safe,
        "evaluated_violation_count": evaluation.violation_count,
        "evaluated_total_violation_severity": evaluation.total_violation_severity,
        "evaluated_worst_violation_name": evaluation.worst_violation_name or "",
        "evaluated_worst_violation_severity": evaluation.worst_violation_severity,
        "enabled_constraint_count": evaluation.enabled_constraint_count,
        "fallback_used": _as_bool(mapping.get("fallback_used")),
        "is_oracle": is_oracle,
        "not_deployable": not_deployable,
        "deployable_controller": deployable_controller,
        "include_in_main_deployable_comparison": include_in_main,
        "selection_ignored_safety": _as_bool(mapping.get("selection_ignored_safety")),
        "selected_overall_safe": _as_bool(mapping.get("selected_overall_safe")),
        "selected_total_violation_severity_from_selection": mapping.get(
            "selected_total_violation_severity",
            "",
        ),
        "action_changed_vs_gamma_1": action_changed_vs_gamma_1,
        "same_simulation_as_gamma_1": same_simulation_as_gamma_1,
        "normalized_J_position": normalized_j,
        "normalized_D_position": normalized_d,
        "J_effort_proxy": selected_j,
        "D_effort_proxy": selected_d,
        "status": dynamic_row.get("status", ""),
        "raw_json_path": dynamic_row.get("raw_json_path", ""),
        "source_table": mapping.get("source_table", ""),
        "source_row_ref": mapping.get("source_row_ref", ""),
    }
    return _ordered(row, EVALUATED_RESULT_COLUMNS)


def constraint_detail_rows_for_campaign_row(
    *,
    campaign_row_id: int,
    evaluated_row: Mapping[str, Any],
    details: Sequence[ConstraintEvaluation],
) -> list[dict[str, Any]]:
    """Render enabled per-constraint details for one evaluated campaign row."""

    rows: list[dict[str, Any]] = []
    for detail in details:
        if not detail.enabled:
            continue
        rows.append(
            _ordered(
                {
                    "campaign_row_id": campaign_row_id,
                    "controller_label": evaluated_row.get("controller_label", ""),
                    "SCR": evaluated_row.get("SCR", ""),
                    "disturbance_mag": evaluated_row.get("disturbance_mag", ""),
                    "gamma": evaluated_row.get("gamma", ""),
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
                },
                CONSTRAINT_DETAIL_COLUMNS,
            )
        )
    return rows


def infer_candidate_grid_bounds(
    sweep_rows: Sequence[Mapping[str, Any]],
) -> dict[str, tuple[float, float]]:
    """Infer min/max J and D bounds from the candidate sweep grid."""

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
    minimum, maximum = bounds
    if math.isclose(maximum, minimum):
        return math.nan
    return (value - minimum) / (maximum - minimum)


def gamma_one_reference_rows(
    gamma_mapping_rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, float, float], Mapping[str, Any]]:
    """Index gamma=1 rows for action/simulation comparison."""

    references: dict[tuple[str, float, float], Mapping[str, Any]] = {}
    for row in gamma_mapping_rows:
        if not _same_float(row.get("gamma"), 1.0):
            continue
        references[
            (
                str(row.get("controller_label") or ""),
                _key_float(row.get("SCR")),
                _key_float(row.get("disturbance_mag")),
            )
        ] = row
    return references


def compare_to_gamma_one(
    mapping: Mapping[str, Any],
    gamma_1_reference: Mapping[tuple[str, float, float], Mapping[str, Any]],
) -> tuple[bool | str, bool | str]:
    """Compare a mapping row action and simulation id against gamma=1."""

    key = (
        str(mapping.get("controller_label") or ""),
        _key_float(mapping.get("SCR")),
        _key_float(mapping.get("disturbance_mag")),
    )
    reference = gamma_1_reference.get(key)
    if reference is None:
        return "", ""
    current_action = (
        _key_float(mapping.get("selected_J")),
        _key_float(mapping.get("selected_D")),
    )
    reference_action = (
        _key_float(reference.get("selected_J")),
        _key_float(reference.get("selected_D")),
    )
    return (
        current_action != reference_action,
        str(mapping.get("simulation_id") or "")
        == str(reference.get("simulation_id") or ""),
    )


def summarize_tradeoff_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    group_columns: Sequence[str],
    output_columns: Sequence[str],
) -> list[dict[str, Any]]:
    """Aggregate evaluated campaign rows by the requested grouping columns."""

    grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(column, "") for column in group_columns)].append(row)

    output: list[dict[str, Any]] = []
    for key in sorted(grouped, key=_sort_tuple):
        group_rows = grouped[key]
        summary = dict(zip(group_columns, key))
        summary.update(_tradeoff_metrics(group_rows))
        output.append(_ordered(summary, output_columns))
    return output


def build_action_sensitivity_summary(
    evaluated_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize whether gamma changes actions and dynamic responses."""

    grouped: dict[tuple[str, float, float], list[Mapping[str, Any]]] = defaultdict(list)
    for row in evaluated_rows:
        grouped[
            (
                str(row.get("controller_label") or ""),
                _key_float(row.get("SCR")),
                _key_float(row.get("disturbance_mag")),
            )
        ].append(row)

    rows: list[dict[str, Any]] = []
    for (controller_label, scr, disturbance), group_rows in sorted(
        grouped.items(),
        key=lambda item: (_controller_sort_key(item[0][0]), item[0][1], item[0][2]),
    ):
        gamma_values = {_key_float(row.get("gamma")) for row in group_rows}
        selected_actions = {
            (_key_float(row.get("selected_J")), _key_float(row.get("selected_D")))
            for row in group_rows
        }
        simulation_ids = {str(row.get("simulation_id") or "") for row in group_rows}
        changed = len(selected_actions) > 1
        can_differ = len(simulation_ids) > 1
        if can_differ:
            note = (
                "Dynamic performance can differ across gamma only where selected "
                "J,D map to different reused simulation IDs."
            )
        else:
            note = (
                "Dynamic performance is identical across gamma because all rows "
                "reuse the same selected action and simulation ID."
            )
        rows.append(
            _ordered(
                {
                    "controller_label": controller_label,
                    "SCR": scr,
                    "disturbance_mag": disturbance,
                    "gamma_value_count": len(gamma_values),
                    "unique_selected_action_count": len(selected_actions),
                    "gamma_changed_action": changed,
                    "unique_simulation_id_count": len(simulation_ids),
                    "dynamic_performance_can_differ_across_gamma": can_differ,
                    "duplicated_dynamic_response_note": note,
                },
                ACTION_SENSITIVITY_COLUMNS,
            )
        )
    return rows


def render_key_findings_markdown(
    *,
    evaluated_rows: Sequence[Mapping[str, Any]],
    unique_simulation_rows: Sequence[Mapping[str, Any]],
    action_sensitivity_rows: Sequence[Mapping[str, Any]],
    summary_by_controller_gamma: Sequence[Mapping[str, Any]],
    summary_by_deployable_controller_gamma: Sequence[Mapping[str, Any]],
) -> str:
    """Render the Step 5B key findings file."""

    del summary_by_controller_gamma
    evaluated_count = len(evaluated_rows)
    reused_rows = sum(1 for row in evaluated_rows if _as_bool(row.get("dynamic_result_reused")))
    unique_count = len(unique_simulation_rows)
    reused_unique_count = sum(
        1
        for row in unique_simulation_rows
        if not _as_bool(row.get("needs_new_simulation"))
    )
    new_unique_count = unique_count - reused_unique_count
    deployable_labels = _labels_where(
        evaluated_rows,
        lambda row: _as_bool(row.get("deployable_controller")),
    )
    oracle_labels = _labels_where(
        evaluated_rows,
        lambda row: _as_bool(row.get("is_oracle"))
        or _as_bool(row.get("not_deployable")),
    )
    changed_labels = _labels_from_action_sensitivity(
        action_sensitivity_rows,
        "gamma_changed_action",
        expected=True,
    )
    duplicated_labels = labels_with_all_duplicated_dynamic_response(
        action_sensitivity_rows
    )
    can_differ_labels = _labels_from_action_sensitivity(
        action_sensitivity_rows,
        "dynamic_performance_can_differ_across_gamma",
        expected=True,
    )
    gamma_lines = _gamma_summary_lines(evaluated_rows)
    severity_lines = _gamma_summary_lines(
        evaluated_rows,
        metric="evaluated_total_violation_severity",
        label="mean_violation_severity",
    )
    performance_lines = _gamma_performance_lines(evaluated_rows)
    deployable_gamma_lines = _summary_lines_from_rows(
        summary_by_deployable_controller_gamma,
        key_columns=("controller_label", "gamma"),
        metric_columns=("safe_case_ratio", "mean_total_violation_severity"),
        limit=12,
    )

    tradeoff_statement = (
        "The current materialized data mainly supports a safety-classification "
        "and conservativeness trade-off. Dynamic performance across gamma can "
        "only differ for controller/scenario groups whose selected J,D changes; "
        f"in this result set that applies to: {_format_labels(can_differ_labels)}."
    )

    lines = [
        "# Safety Campaign Evaluation Key Findings",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "This Step 5B output materializes reused reduced-order closed-loop sweep results. No MATLAB/Simulink simulations were run, no Simulink model was modified, and no safety-aware closed-loop controller was newly validated.",
        "",
        "## Answers",
        "",
        f"1. Campaign rows evaluated: {evaluated_count}.",
        f"2. All dynamic results reused: {_yes_no(reused_rows == evaluated_count)} ({reused_rows}/{evaluated_count} evaluated rows; {reused_unique_count}/{unique_count} unique simulations reused; {new_unique_count} new simulations).",
        f"3. Deployable controllers: {_format_labels(deployable_labels)}. Oracle/not-deployable controllers: {_format_labels(oracle_labels)}.",
        "4. Gamma effect on safe_case_ratio:",
        *gamma_lines,
        "5. Gamma effect on mean violation severity:",
        *severity_lines,
        "6. Gamma effect on performance metrics:",
        *performance_lines,
        f"7. Controllers where gamma changes selected J,D: {_format_labels(changed_labels)}.",
        f"8. Controllers with duplicated dynamic response across gamma: {_format_labels(duplicated_labels)}.",
        f"9. Trade-off support: {tradeoff_statement}",
        "10. Main paper claims should use deployable-controller rows and the deployable controller/gamma summary, with oracle rows treated only as offline references:",
        *deployable_gamma_lines,
        "11. What cannot be claimed yet: no new safety-aware closed-loop control validation; no hardware/grid-code safety; no formal safety guarantee; no deployable oracle controller; no gamma-caused dynamic-performance change where selected J,D and simulation_id are duplicated.",
        "",
        "## Interpretation Boundary",
        "",
        "If gamma does not change selected J,D for a controller/scenario group, the dynamic response is the same reused simulation. In those cases gamma changes safety classification, violation severity, fallback interpretation, or conservativeness labels only.",
    ]
    return "\n".join(lines) + "\n"


def render_campaign_evaluation_doc_markdown(
    *,
    source_manifest_rows: Sequence[Mapping[str, Any]],
    evaluated_rows: Sequence[Mapping[str, Any]],
    action_sensitivity_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Render the paper-side Step 5B documentation page."""

    deployable_labels = _labels_where(
        evaluated_rows,
        lambda row: _as_bool(row.get("deployable_controller")),
    )
    oracle_labels = _labels_where(
        evaluated_rows,
        lambda row: _as_bool(row.get("is_oracle"))
        or _as_bool(row.get("not_deployable")),
    )
    changed_labels = _labels_from_action_sensitivity(
        action_sensitivity_rows,
        "gamma_changed_action",
        expected=True,
    )
    duplicated_labels = labels_with_all_duplicated_dynamic_response(
        action_sensitivity_rows
    )
    source_lines = [
        f"- `{row.get('source_file')}`: role={row.get('source_role')}, rows={row.get('row_count')}, compatible={_yes_no(_as_bool(row.get('compatible')))}."
        for row in source_manifest_rows
    ]

    lines = [
        "# Safety Campaign Evaluation",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "## Purpose of Step 5B",
        "",
        "Step 5B materializes the Step 5A campaign plan into evaluated result tables by joining planned controller/gamma rows to already-existing closed-loop J/D sweep metrics.",
        "",
        "This step does not run new simulations. It materializes reused reduced-order closed-loop sweep results and evaluates safety under gamma post-selection.",
        "",
        "## Input Files",
        "",
        *source_lines,
        "",
        "## Reuse and Materialization Logic",
        "",
        "Each row from `safety_campaign_gamma_mapping.csv` is preserved as one evaluated campaign row. The row is joined to `safety_campaign_unique_simulation_manifest.csv` by `simulation_id`, then to `closed_loop_jd_sweep_summary.csv` by `reuse_case_id` or by exact SCR, disturbance magnitude, J, D, and segment-duration matching.",
        "",
        "If any unique simulation manifest row has `needs_new_simulation=true`, or if the referenced dynamic row cannot be found, the evaluator fails instead of fabricating metrics.",
        "",
        "## Safety Re-Evaluation Under Gamma",
        "",
        "The attached dynamic metrics are evaluated with `Phase2/vsm_sim/safety.py` for each campaign-row gamma. This is important because one reused dynamic trace can be safe at gamma=1 and unsafe at a stricter gamma.",
        "",
        "The enabled constraints are the available proxy constraints for RoCoF, frequency nadir, voltage deviation, frequency settling time, and J/D effort. Missing action-jump metrics are not forced into the evaluation.",
        "",
        "## Performance Metrics",
        "",
        "The performance fields are copied from the reused closed-loop sweep row: score, RoCoF, nadir, nadir deviation, frequency peak, settling times, voltage deviation, steady-state errors, status, and raw JSON path.",
        "",
        "Dynamic performance can only vary with gamma when selected J,D or controller behavior changes. If selected J,D and `simulation_id` are identical across gamma, the transient response is identical by construction.",
        "",
        "## Conservativeness Metrics",
        "",
        "The evaluated table records selected J,D, inferred normalized J/D positions within the available sweep grid, J/D effort proxies, fallback status, action change versus gamma=1, and whether the same simulation as gamma=1 was reused.",
        "",
        "## Deployability and Oracle Handling",
        "",
        f"Deployable controllers in this table: {_format_labels(deployable_labels)}.",
        f"Oracle/not-deployable rows: {_format_labels(oracle_labels)}.",
        "",
        "Oracle baselines are offline references and must not be treated as deployable controllers. Main deployable comparisons should use `safety_campaign_tradeoff_summary_by_deployable_controller_gamma.csv`.",
        "",
        "## What This Step Can Claim",
        "",
        "- It materializes reused reduced-order closed-loop sweep metrics for the planned Step 5A controller/gamma rows.",
        "- It evaluates proxy safety constraints under each gamma after selection.",
        "- It quantifies performance, safety classification, violation severity, fallback frequency, and action conservativeness for the materialized campaign table.",
        f"- Gamma changes selected J,D for: {_format_labels(changed_labels)}.",
        f"- Dynamic response is duplicated across gamma for: {_format_labels(duplicated_labels)}.",
        "",
        "## What This Step Cannot Claim",
        "",
        "- It does not validate hardware safety.",
        "- It does not prove a fully online safety-aware controller.",
        "- It does not validate safety-aware closed-loop control with new Simulink runs.",
        "- It does not establish grid-code compliance or formal safety guarantees.",
        "- It does not make oracle baselines deployable.",
        "- It does not support claims that gamma changes dynamic performance when selected J,D and the reused simulation ID are identical.",
        "",
        "## Limitations",
        "",
        "- The safety limits are study proxy constraints, not official grid-code or converter protection limits.",
        "- The normalized violation severity is diagnostic, not calibrated physical risk.",
        "- The evaluation is limited to metrics already present in `closed_loop_jd_sweep_summary.csv`.",
        "- Action-jump constraints are not evaluated because this materialized table uses fixed selected J,D rows and no segment-wise action-jump metrics are present.",
        "",
        "## Recommendation for the Next Step",
        "",
        "Use these result tables to build paper-oriented trade-off figures and a claim-evidence matrix. Figures should separate deployable schedules from oracle references and should mark duplicated dynamic responses across gamma explicitly.",
    ]
    return "\n".join(lines) + "\n"


def labels_with_all_duplicated_dynamic_response(
    action_sensitivity_rows: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Return controllers whose scenario groups all reuse one simulation across gamma."""

    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in action_sensitivity_rows:
        grouped[str(row.get("controller_label") or "")].append(row)
    output = []
    for label, rows in grouped.items():
        if rows and all(
            not _as_bool(row.get("dynamic_performance_can_differ_across_gamma"))
            for row in rows
        ):
            output.append(label)
    return sorted(output, key=_controller_sort_key)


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


def _tradeoff_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    row_count = len(rows)
    safe_ratio = _bool_ratio(rows, "evaluated_overall_safe")
    return {
        "row_count": row_count,
        "deployable_row_count": sum(
            1 for row in rows if _as_bool(row.get("deployable_controller"))
        ),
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
        "fallback_rate": _bool_ratio(rows, "fallback_used"),
        "mean_selected_J": _mean_column(rows, "selected_J"),
        "mean_selected_D": _mean_column(rows, "selected_D"),
        "mean_normalized_J_position": _mean_column(rows, "normalized_J_position"),
        "mean_normalized_D_position": _mean_column(rows, "normalized_D_position"),
        "action_change_rate_vs_gamma_1": _bool_ratio(
            rows,
            "action_changed_vs_gamma_1",
            skip_blank=True,
        ),
        "duplicate_dynamic_response_rate_vs_gamma_1": _bool_ratio(
            rows,
            "same_simulation_as_gamma_1",
            skip_blank=True,
        ),
        "not_deployable_count": sum(
            1 for row in rows if _as_bool(row.get("not_deployable"))
        ),
    }


def _summary_lines_from_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    key_columns: Sequence[str],
    metric_columns: Sequence[str],
    limit: int,
) -> list[str]:
    if not rows:
        return ["- No deployable summary rows were available."]
    lines = []
    for row in rows[:limit]:
        key = ", ".join(
            f"{column}={_format_number(row.get(column))}" for column in key_columns
        )
        metrics = ", ".join(
            f"{column}={_format_number(row.get(column))}"
            for column in metric_columns
        )
        lines.append(f"- {key}: {metrics}.")
    if len(rows) > limit:
        lines.append(f"- Additional deployable summary rows: {len(rows) - limit}.")
    return lines


def _gamma_summary_lines(
    rows: Sequence[Mapping[str, Any]],
    *,
    metric: str = "evaluated_overall_safe",
    label: str = "safe_case_ratio",
) -> list[str]:
    grouped: dict[float, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[_key_float(row.get("gamma"))].append(row)
    lines = []
    for gamma in sorted(grouped):
        group_rows = grouped[gamma]
        if metric == "evaluated_overall_safe":
            value = _bool_ratio(group_rows, metric)
        else:
            value = _mean_column(group_rows, metric)
        lines.append(f"- gamma={_format_number(gamma)}: {label}={_format_number(value)}.")
    return lines or ["- No gamma-level rows were available."]


def _gamma_performance_lines(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    grouped: dict[float, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[_key_float(row.get("gamma"))].append(row)
    lines = []
    for gamma in sorted(grouped):
        group_rows = grouped[gamma]
        lines.append(
            "- gamma="
            f"{_format_number(gamma)}: mean_performance_score="
            f"{_format_number(_mean_column(group_rows, 'performance_score'))}, "
            f"mean_rocof_abs_max={_format_number(_mean_column(group_rows, 'rocof_abs_max'))}, "
            f"mean_settling_time_freq={_format_number(_mean_column(group_rows, 'settling_time_freq'))}."
        )
    lines.append(
        "- Interpret performance changes only where gamma changes selected J,D or simulation_id; duplicated simulation rows have identical dynamics."
    )
    return lines


def _labels_where(
    rows: Sequence[Mapping[str, Any]],
    predicate: Any,
) -> list[str]:
    labels = {
        str(row.get("controller_label") or "")
        for row in rows
        if str(row.get("controller_label") or "") and predicate(row)
    }
    return sorted(labels, key=_controller_sort_key)


def _labels_from_action_sensitivity(
    rows: Sequence[Mapping[str, Any]],
    column: str,
    *,
    expected: bool,
) -> list[str]:
    labels = {
        str(row.get("controller_label") or "")
        for row in rows
        if _as_bool(row.get(column)) is expected
    }
    return sorted(labels, key=_controller_sort_key)


def _format_labels(labels: Sequence[str]) -> str:
    if not labels:
        return "none"
    return ", ".join(f"`{label}`" for label in labels)


def _simulation_key(row: Mapping[str, Any]) -> tuple[float, ...]:
    return (
        _key_float(row.get("SCR")),
        _key_float(row.get("disturbance_mag")),
        _key_float(row.get("J", row.get("selected_J"))),
        _key_float(row.get("D", row.get("selected_D"))),
        _key_float(row.get("segment_duration")),
    )


def _has_simulation_key(row: Mapping[str, Any]) -> bool:
    return all(
        not _blank(row.get(column))
        for column in ("SCR", "disturbance_mag", "J", "D", "segment_duration")
    )


def _mean_column(rows: Sequence[Mapping[str, Any]], column: str) -> float:
    return _mean(_numeric_values(rows, column))


def _max_column(rows: Sequence[Mapping[str, Any]], column: str) -> float:
    values = _numeric_values(rows, column)
    return max(values) if values else math.nan


def _numeric_values(rows: Sequence[Mapping[str, Any]], column: str) -> list[float]:
    values = []
    for row in rows:
        value = _parse_optional_float(row.get(column))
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
    parsed = _parse_optional_float(value)
    if parsed is None:
        raise ValueError(f"{name} must be numeric; got {value!r}.")
    return parsed


def _optional_float(value: Any) -> float:
    parsed = _parse_optional_float(value)
    return math.nan if parsed is None else parsed


def _parse_optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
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


def _same_float(left: Any, right: Any, *, tol: float = 1.0e-9) -> bool:
    try:
        return abs(float(left) - float(right)) <= tol
    except (TypeError, ValueError):
        return False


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
        parsed = _parse_optional_float(value)
        output.append((0, parsed) if parsed is not None else (1, str(value)))
    return tuple(output)


def _controller_sort_key(value: Any) -> tuple[int, str]:
    label = str(value or "")
    order = (
        "hard_min_violation",
        "hard_best_performance",
        "soft_penalty_1",
        "nominal_fixed",
        "best_fixed_performance",
        "best_fixed_safe",
        "oracle_safe_per_case",
        "unconstrained_oracle_per_case",
    )
    try:
        return (order.index(label), label)
    except ValueError:
        return (len(order), label)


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
    parsed = _parse_optional_float(value)
    if parsed is None:
        return str(value)
    if math.isinf(parsed):
        return "inf" if parsed > 0 else "-inf"
    return f"{parsed:g}"


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


__all__ = [
    "ACTION_SENSITIVITY_COLUMNS",
    "CONSTRAINT_DETAIL_COLUMNS",
    "DEFAULT_ACTION_SENSITIVITY_SUMMARY_CSV",
    "DEFAULT_CAMPAIGN_EVALUATION_DOC_MD",
    "DEFAULT_CLOSED_LOOP_JD_SWEEP_SUMMARY_CSV",
    "DEFAULT_CONSTRAINT_DETAILS_CSV",
    "DEFAULT_EVALUATED_RESULTS_CSV",
    "DEFAULT_GAMMA_MAPPING_CSV",
    "DEFAULT_KEY_FINDINGS_MD",
    "DEFAULT_REUSE_MANIFEST_CSV",
    "DEFAULT_SOURCE_MANIFEST_CSV",
    "DEFAULT_SUMMARY_BY_CONTROLLER_GAMMA_CSV",
    "DEFAULT_SUMMARY_BY_DEPLOYABLE_CONTROLLER_GAMMA_CSV",
    "DEFAULT_SUMMARY_BY_DISTURBANCE_GAMMA_CSV",
    "DEFAULT_SUMMARY_BY_SCR_GAMMA_CSV",
    "DEFAULT_UNIQUE_SIMULATION_MANIFEST_CSV",
    "EVALUATED_RESULT_COLUMNS",
    "SOURCE_MANIFEST_COLUMNS",
    "SUMMARY_BY_CONTROLLER_GAMMA_COLUMNS",
    "SUMMARY_BY_DEPLOYABLE_CONTROLLER_GAMMA_COLUMNS",
    "SUMMARY_BY_DISTURBANCE_GAMMA_COLUMNS",
    "SUMMARY_BY_SCR_GAMMA_COLUMNS",
    "SafetyCampaignEvaluationConfig",
    "SafetyCampaignEvaluationResult",
    "build_action_sensitivity_summary",
    "compare_to_gamma_one",
    "enabled_proxy_constraints",
    "find_reused_dynamic_row",
    "infer_candidate_grid_bounds",
    "labels_with_all_duplicated_dynamic_response",
    "load_campaign_input_tables",
    "materialize_evaluated_campaign_rows",
    "normalized_position",
    "read_csv_rows",
    "render_campaign_evaluation_doc_markdown",
    "render_key_findings_markdown",
    "run_safety_campaign_evaluation",
    "summarize_tradeoff_rows",
    "validate_reuse_manifests",
    "write_csv",
]
