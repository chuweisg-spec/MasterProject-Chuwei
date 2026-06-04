"""Step 5I-A surrogate robustness dataset and validation protocol.

This module builds a learned-surrogate robustness dataset from existing
reduced-order result tables only. It does not train surrogate models, generate
surrogate-driven schedules, run MATLAB/Simulink, or change controller behavior.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence

from .gamma_decomposition_analysis import (
    DEFAULT_CLOSED_LOOP_JD_SWEEP_SUMMARY_CSV,
    REPO_DIR,
    SUMMARY_DIR,
    read_csv_rows,
    write_csv,
    write_text,
)


DEFAULT_PHYSICAL_EFFORT_TRACE_METRICS_CSV = (
    SUMMARY_DIR / "physical_effort_trace_metrics.csv"
)
DEFAULT_PHYSICAL_PROXY_TRADEOFF_SUPPORT_MATRIX_CSV = (
    SUMMARY_DIR / "physical_proxy_tradeoff_support_matrix.csv"
)

DEFAULT_SOURCE_MANIFEST_CSV = SUMMARY_DIR / "surrogate_dataset_source_manifest.csv"
DEFAULT_TRAINING_DATASET_CSV = SUMMARY_DIR / "surrogate_training_dataset.csv"
DEFAULT_FEATURE_SCHEMA_CSV = SUMMARY_DIR / "surrogate_feature_schema.csv"
DEFAULT_TARGET_SCHEMA_CSV = SUMMARY_DIR / "surrogate_target_schema.csv"
DEFAULT_VALIDATION_GROUPS_CSV = SUMMARY_DIR / "surrogate_validation_groups.csv"
DEFAULT_KEY_FINDINGS_MD = SUMMARY_DIR / "surrogate_protocol_key_findings.md"
DEFAULT_PROTOCOL_DOC_MD = (
    REPO_DIR / "paper" / "safety" / "surrogate_robustness_protocol.md"
)

SOURCE_CLOSED_LOOP = "closed_loop_jd_sweep_summary.csv"
SOURCE_PHYSICAL_EFFORT = "physical_effort_trace_metrics.csv"
SOURCE_PROXY_SUPPORT = "physical_proxy_tradeoff_support_matrix.csv"

IDENTITY_COLUMNS: tuple[str, ...] = (
    "row_id",
    "case_id",
    "SCR",
    "disturbance_mag",
    "J",
    "D",
)
FEATURE_COLUMNS: tuple[str, ...] = (
    "SCR",
    "disturbance_mag",
    "J",
    "D",
    "Xg",
    "interaction_SCR_D",
    "interaction_disturbance_D",
    "interaction_J_D",
    "interaction_Xg_D",
    "normalized_J_position",
    "normalized_D_position",
    "normalized_control_effort",
)
VALIDATION_COLUMNS: tuple[str, ...] = (
    "scenario_group_id",
    "scr_group_id",
    "disturbance_group_id",
    "random_split_group_id",
)
VALIDATION_GROUP_COLUMNS: tuple[str, ...] = (
    "row_id",
    "scenario_group_id",
    "scr_group_id",
    "disturbance_group_id",
    "random_split_group_id",
)
SOURCE_MANIFEST_COLUMNS: tuple[str, ...] = (
    "source_file",
    "source_role",
    "row_count",
    "columns_found",
    "missing_columns",
    "compatible",
    "notes",
)
FEATURE_SCHEMA_COLUMNS: tuple[str, ...] = (
    "feature_name",
    "formula",
    "source_columns",
    "role",
    "leakage_risk",
    "notes",
)
TARGET_SCHEMA_COLUMNS: tuple[str, ...] = (
    "target_name",
    "source_file",
    "source_columns",
    "available",
    "target_category",
    "recommended_for_modeling",
    "notes",
)

PHYSICAL_EFFORT_TARGET_COLUMNS: tuple[str, ...] = (
    "rms_post_disturbance_current_proxy",
    "rms_post_disturbance_apparent_power_proxy",
    "post_disturbance_effort_energy_proxy",
    "max_current_proxy",
    "max_apparent_power_proxy",
)
TARGET_COLUMN_ORDER: tuple[str, ...] = (
    "rocof_abs_max",
    "nadir",
    "nadir_deviation",
    "settling_time_freq",
    "max_voltage_dev",
    "performance_score",
    *PHYSICAL_EFFORT_TARGET_COLUMNS,
)
FORBIDDEN_FEATURE_NAMES: frozenset[str] = frozenset(
    {
        "rocof_abs_max",
        "nadir",
        "nadir_deviation",
        "freq_peak",
        "settling_time_freq",
        "settling_time_voltage",
        "max_voltage_dev",
        "steady_state_error_freq",
        "steady_state_error_voltage",
        "score",
        "performance_score",
        *PHYSICAL_EFFORT_TARGET_COLUMNS,
    }
)

MAIN_VALIDATION_PROTOCOL = "leave_one_scr_disturbance_scenario_out"
SECONDARY_RANDOM_SPLIT_PROTOCOL = "random_split_diagnostic_only"


@dataclass(frozen=True)
class FeatureDefinition:
    """Fixed feature definition for the surrogate robustness dataset."""

    feature_name: str
    formula: str
    source_columns: str
    role: str
    leakage_risk: str
    notes: str


@dataclass(frozen=True)
class TargetDefinition:
    """Fixed target definition for the surrogate robustness dataset."""

    target_name: str
    source_file: str
    source_columns: tuple[str, ...]
    target_category: str
    recommended_by_default: bool
    notes: str


@dataclass(frozen=True)
class SurrogateDatasetConfig:
    """Input and output paths for Step 5I-A."""

    closed_loop_jd_sweep_summary_csv: Path | str = (
        DEFAULT_CLOSED_LOOP_JD_SWEEP_SUMMARY_CSV
    )
    physical_effort_trace_metrics_csv: Path | str = (
        DEFAULT_PHYSICAL_EFFORT_TRACE_METRICS_CSV
    )
    physical_proxy_tradeoff_support_matrix_csv: Path | str = (
        DEFAULT_PHYSICAL_PROXY_TRADEOFF_SUPPORT_MATRIX_CSV
    )
    source_manifest_csv: Path | str = DEFAULT_SOURCE_MANIFEST_CSV
    training_dataset_csv: Path | str = DEFAULT_TRAINING_DATASET_CSV
    feature_schema_csv: Path | str = DEFAULT_FEATURE_SCHEMA_CSV
    target_schema_csv: Path | str = DEFAULT_TARGET_SCHEMA_CSV
    validation_groups_csv: Path | str = DEFAULT_VALIDATION_GROUPS_CSV
    key_findings_md: Path | str = DEFAULT_KEY_FINDINGS_MD
    protocol_doc_md: Path | str = DEFAULT_PROTOCOL_DOC_MD
    allow_overwrite_result_files: bool = False
    random_split_fold_count: int = 5


@dataclass(frozen=True)
class SurrogateDatasetResult:
    """In-memory Step 5I-A outputs."""

    source_manifest_rows: list[dict[str, Any]]
    training_dataset_rows: list[dict[str, Any]]
    feature_schema_rows: list[dict[str, Any]]
    target_schema_rows: list[dict[str, Any]]
    validation_group_rows: list[dict[str, Any]]
    key_findings_markdown: str
    protocol_doc_markdown: str


FEATURE_DEFINITIONS: tuple[FeatureDefinition, ...] = (
    FeatureDefinition(
        "SCR",
        "source SCR",
        "closed_loop_jd_sweep_summary.csv:SCR",
        "operating_condition",
        "low",
        "Grid-strength input; not a simulated dynamic response metric.",
    ),
    FeatureDefinition(
        "disturbance_mag",
        "source disturbance_mag",
        "closed_loop_jd_sweep_summary.csv:disturbance_mag",
        "operating_condition",
        "low",
        "Disturbance magnitude input; not a simulated dynamic response metric.",
    ),
    FeatureDefinition(
        "J",
        "source J",
        "closed_loop_jd_sweep_summary.csv:J",
        "candidate_action",
        "low",
        "Candidate VSM inertia-like parameter.",
    ),
    FeatureDefinition(
        "D",
        "source D",
        "closed_loop_jd_sweep_summary.csv:D",
        "candidate_action",
        "low",
        "Candidate VSM damping parameter.",
    ),
    FeatureDefinition(
        "Xg",
        "1 / SCR",
        "SCR",
        "derived_operating_condition",
        "low",
        "Grid reactance proxy computed from SCR rather than copied from a response metric.",
    ),
    FeatureDefinition(
        "interaction_SCR_D",
        "SCR * D",
        "SCR|D",
        "interaction_feature",
        "low",
        "Captures damping dependence on grid strength.",
    ),
    FeatureDefinition(
        "interaction_disturbance_D",
        "disturbance_mag * D",
        "disturbance_mag|D",
        "interaction_feature",
        "low",
        "Captures damping dependence on disturbance size.",
    ),
    FeatureDefinition(
        "interaction_J_D",
        "J * D",
        "J|D",
        "interaction_feature",
        "low",
        "Action-only interaction; does not use response metrics.",
    ),
    FeatureDefinition(
        "interaction_Xg_D",
        "Xg * D",
        "SCR|D",
        "interaction_feature",
        "low",
        "Equivalent to D / SCR; useful for weak-grid damping interactions.",
    ),
    FeatureDefinition(
        "normalized_J_position",
        "(J - J_min) / (J_max - J_min)",
        "J",
        "grid_relative_action_feature",
        "low",
        "Derived from candidate-grid bounds only.",
    ),
    FeatureDefinition(
        "normalized_D_position",
        "(D - D_min) / (D_max - D_min)",
        "D",
        "grid_relative_action_feature",
        "low",
        "Derived from candidate-grid bounds only.",
    ),
    FeatureDefinition(
        "normalized_control_effort",
        "0.5 * (normalized_J_position + normalized_D_position)",
        "J|D",
        "grid_relative_action_feature",
        "medium",
        "Action-effort proxy, not a dynamic response metric; use with the explicit leakage caveat in the protocol.",
    ),
)

TARGET_DEFINITIONS: tuple[TargetDefinition, ...] = (
    TargetDefinition(
        "rocof_abs_max",
        SOURCE_CLOSED_LOOP,
        ("rocof_abs_max",),
        "safety_relevant_metric",
        True,
        "Core dynamic frequency-response target; lower is generally better.",
    ),
    TargetDefinition(
        "nadir",
        SOURCE_CLOSED_LOOP,
        ("nadir",),
        "safety_relevant_metric",
        True,
        "Frequency nadir target from the closed-loop sweep.",
    ),
    TargetDefinition(
        "nadir_deviation",
        SOURCE_CLOSED_LOOP,
        ("nadir_deviation",),
        "safety_relevant_metric",
        True,
        "Optional frequency-nadir deviation target when present.",
    ),
    TargetDefinition(
        "settling_time_freq",
        SOURCE_CLOSED_LOOP,
        ("settling_time_freq",),
        "safety_relevant_metric",
        True,
        "Frequency settling-time target.",
    ),
    TargetDefinition(
        "max_voltage_dev",
        SOURCE_CLOSED_LOOP,
        ("max_voltage_dev",),
        "safety_relevant_metric",
        True,
        "Voltage-deviation target.",
    ),
    TargetDefinition(
        "performance_score",
        SOURCE_CLOSED_LOOP,
        ("performance_score", "score"),
        "dynamic_performance",
        True,
        "Standardized target name; sourced from score/performance_score when available.",
    ),
    TargetDefinition(
        "rms_post_disturbance_current_proxy",
        SOURCE_PHYSICAL_EFFORT,
        ("rms_post_disturbance_current_proxy",),
        "physical_effort_proxy",
        True,
        "Reduced-order RMS current proxy; not hardware current.",
    ),
    TargetDefinition(
        "rms_post_disturbance_apparent_power_proxy",
        SOURCE_PHYSICAL_EFFORT,
        ("rms_post_disturbance_apparent_power_proxy",),
        "physical_effort_proxy",
        True,
        "Reduced-order RMS apparent-power proxy.",
    ),
    TargetDefinition(
        "post_disturbance_effort_energy_proxy",
        SOURCE_PHYSICAL_EFFORT,
        ("post_disturbance_effort_energy_proxy",),
        "physical_effort_proxy",
        True,
        "Cumulative P/Q excursion energy proxy over the post-disturbance window.",
    ),
    TargetDefinition(
        "max_current_proxy",
        SOURCE_PHYSICAL_EFFORT,
        ("max_current_proxy",),
        "physical_effort_proxy",
        True,
        "Reduced-order peak current proxy; Step 5H treats it as appendix/caveat evidence.",
    ),
    TargetDefinition(
        "max_apparent_power_proxy",
        SOURCE_PHYSICAL_EFFORT,
        ("max_apparent_power_proxy",),
        "physical_effort_proxy",
        True,
        "Reduced-order peak apparent-power proxy; Step 5H treats it as appendix/caveat evidence.",
    ),
)


def run_surrogate_dataset_preparation(
    config: SurrogateDatasetConfig | None = None,
) -> SurrogateDatasetResult:
    """Build Step 5I-A dataset/protocol artifacts and write them to disk."""

    cfg = config or SurrogateDatasetConfig()
    output_paths = (
        cfg.source_manifest_csv,
        cfg.training_dataset_csv,
        cfg.feature_schema_csv,
        cfg.target_schema_csv,
        cfg.validation_groups_csv,
        cfg.key_findings_md,
        cfg.protocol_doc_md,
    )
    if not cfg.allow_overwrite_result_files:
        existing = [Path(path) for path in output_paths if Path(path).exists()]
        if existing:
            names = ", ".join(_display_path(path) for path in existing)
            raise FileExistsError(
                "Refusing to overwrite existing Step 5I-A files: " + names
            )
    if cfg.random_split_fold_count < 2:
        raise ValueError("random_split_fold_count must be at least 2.")

    inputs = load_surrogate_inputs(cfg)
    source_manifest = build_source_manifest_rows(inputs)
    feature_schema = build_feature_schema_rows()
    target_schema = build_target_schema_rows(
        sweep_columns=inputs["sweep_columns"],
        physical_columns=inputs["physical_columns"],
        support_rows=inputs["support_rows"],
    )
    training_dataset = build_training_dataset_rows(
        sweep_rows=inputs["sweep_rows"],
        physical_rows=inputs["physical_rows"],
        target_schema_rows=target_schema,
        random_split_fold_count=cfg.random_split_fold_count,
    )
    validation_groups = build_validation_group_rows(training_dataset)
    key_findings = render_key_findings_markdown(
        training_dataset_rows=training_dataset,
        target_schema_rows=target_schema,
        validation_group_rows=validation_groups,
    )
    protocol_doc = render_protocol_doc_markdown(
        feature_schema_rows=feature_schema,
        target_schema_rows=target_schema,
        key_findings_markdown=key_findings,
    )

    available_targets = available_target_names(target_schema)
    training_columns = (
        ("row_id", "case_id")
        + FEATURE_COLUMNS
        + tuple(available_targets)
        + VALIDATION_COLUMNS
    )
    write_csv(cfg.source_manifest_csv, SOURCE_MANIFEST_COLUMNS, source_manifest)
    write_csv(cfg.training_dataset_csv, training_columns, training_dataset)
    write_csv(cfg.feature_schema_csv, FEATURE_SCHEMA_COLUMNS, feature_schema)
    write_csv(cfg.target_schema_csv, TARGET_SCHEMA_COLUMNS, target_schema)
    write_csv(cfg.validation_groups_csv, VALIDATION_GROUP_COLUMNS, validation_groups)
    write_text(cfg.key_findings_md, key_findings)
    write_text(cfg.protocol_doc_md, protocol_doc)

    return SurrogateDatasetResult(
        source_manifest_rows=source_manifest,
        training_dataset_rows=training_dataset,
        feature_schema_rows=feature_schema,
        target_schema_rows=target_schema,
        validation_group_rows=validation_groups,
        key_findings_markdown=key_findings,
        protocol_doc_markdown=protocol_doc,
    )


def load_surrogate_inputs(config: SurrogateDatasetConfig) -> dict[str, Any]:
    """Load the existing CSV inputs used by Step 5I-A."""

    sweep_rows, sweep_columns = read_csv_rows(config.closed_loop_jd_sweep_summary_csv)
    physical_rows, physical_columns = read_csv_rows(
        config.physical_effort_trace_metrics_csv
    )
    support_rows, support_columns = read_csv_rows(
        config.physical_proxy_tradeoff_support_matrix_csv
    )
    return {
        "sweep_rows": sweep_rows,
        "sweep_columns": sweep_columns,
        "physical_rows": physical_rows,
        "physical_columns": physical_columns,
        "support_rows": support_rows,
        "support_columns": support_columns,
        "closed_loop_path": Path(config.closed_loop_jd_sweep_summary_csv),
        "physical_path": Path(config.physical_effort_trace_metrics_csv),
        "support_path": Path(config.physical_proxy_tradeoff_support_matrix_csv),
    }


def build_source_manifest_rows(inputs: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Build the Step 5I-A source manifest."""

    sweep_missing = _closed_loop_missing_columns(inputs["sweep_columns"])
    sweep_required_missing = [
        column for column in sweep_missing if column != "nadir_deviation"
    ]
    physical_missing = _missing_columns(
        inputs["physical_columns"],
        (
            "SCR",
            "disturbance_mag",
            "J",
            "D",
            *PHYSICAL_EFFORT_TARGET_COLUMNS,
        ),
    )
    support_missing = _missing_columns(
        inputs["support_columns"],
        ("proxy_name", "final_support_level", "recommended_paper_usage"),
    )
    rows = [
        {
            "source_file": _display_path(inputs["closed_loop_path"]),
            "source_role": "one_row_per_closed_loop_jd_sweep_case",
            "row_count": len(inputs["sweep_rows"]),
            "columns_found": "|".join(inputs["sweep_columns"]),
            "missing_columns": "|".join(sweep_missing),
            "compatible": len(sweep_required_missing) == 0
            and len(inputs["sweep_rows"]) > 0,
            "notes": "Primary case table for identity, operating/action features, and dynamic targets.",
        },
        {
            "source_file": _display_path(inputs["physical_path"]),
            "source_role": "physical_effort_proxy_targets",
            "row_count": len(inputs["physical_rows"]),
            "columns_found": "|".join(inputs["physical_columns"]),
            "missing_columns": "|".join(physical_missing),
            "compatible": len(physical_missing) == 0,
            "notes": "Joined to closed-loop cases by case_id when available, with SCR/disturbance/J/D fallback.",
        },
        {
            "source_file": _display_path(inputs["support_path"]),
            "source_role": "physical_proxy_claim_boundary_context",
            "row_count": len(inputs["support_rows"]),
            "columns_found": "|".join(inputs["support_columns"]),
            "missing_columns": "|".join(support_missing),
            "compatible": len(support_missing) == 0,
            "notes": "Used only to mark which physical proxy targets are main-model candidates versus caveat diagnostics.",
        },
    ]
    return [_ordered(row, SOURCE_MANIFEST_COLUMNS) for row in rows]


def build_feature_schema_rows() -> list[dict[str, Any]]:
    """Return the fixed Step 5I-A feature schema."""

    leaked = sorted(set(FEATURE_COLUMNS) & FORBIDDEN_FEATURE_NAMES)
    if leaked:
        raise ValueError(
            "Feature list contains target-leakage columns: " + ", ".join(leaked)
        )
    return [
        _ordered(
            {
                "feature_name": definition.feature_name,
                "formula": definition.formula,
                "source_columns": definition.source_columns,
                "role": definition.role,
                "leakage_risk": definition.leakage_risk,
                "notes": definition.notes,
            },
            FEATURE_SCHEMA_COLUMNS,
        )
        for definition in FEATURE_DEFINITIONS
    ]


def build_target_schema_rows(
    *,
    sweep_columns: Sequence[str],
    physical_columns: Sequence[str],
    support_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build target availability/recommendation schema."""

    support_by_proxy = {
        str(row.get("proxy_name") or ""): row for row in support_rows
    }
    rows: list[dict[str, Any]] = []
    for definition in TARGET_DEFINITIONS:
        source_columns = (
            physical_columns
            if definition.source_file == SOURCE_PHYSICAL_EFFORT
            else sweep_columns
        )
        found = [
            column for column in definition.source_columns if column in source_columns
        ]
        available = bool(found)
        recommended = available and definition.recommended_by_default
        notes = definition.notes
        if not available:
            notes = notes + " Unavailable in the current source table."
            recommended = False
        if definition.target_name in support_by_proxy:
            support_row = support_by_proxy[definition.target_name]
            support_level = str(support_row.get("final_support_level") or "")
            usage = str(support_row.get("recommended_paper_usage") or "")
            notes = (
                notes
                + f" Step 5H support_level={support_level or 'unknown'}, "
                + f"paper_usage={usage or 'unknown'}."
            )
            if support_level == "no_support" or usage == "appendix_only":
                recommended = False
        rows.append(
            _ordered(
                {
                    "target_name": definition.target_name,
                    "source_file": definition.source_file,
                    "source_columns": "|".join(definition.source_columns),
                    "available": available,
                    "target_category": definition.target_category,
                    "recommended_for_modeling": recommended,
                    "notes": notes,
                },
                TARGET_SCHEMA_COLUMNS,
            )
        )
    return rows


def build_training_dataset_rows(
    *,
    sweep_rows: Sequence[Mapping[str, Any]],
    physical_rows: Sequence[Mapping[str, Any]],
    target_schema_rows: Sequence[Mapping[str, Any]],
    random_split_fold_count: int = 5,
) -> list[dict[str, Any]]:
    """Build one surrogate dataset row per closed-loop J/D sweep case."""

    bounds = infer_action_grid_bounds(sweep_rows)
    physical_by_case = {
        str(row.get("case_id") or ""): row
        for row in physical_rows
        if not _blank(row.get("case_id"))
    }
    physical_by_key = {
        _action_key(row): row
        for row in physical_rows
        if _has_action_key(row)
    }
    active_targets = available_target_names(target_schema_rows)
    rows: list[dict[str, Any]] = []
    for index, sweep_row in enumerate(sweep_rows, start=1):
        scr = _required_float(sweep_row.get("SCR"), "SCR")
        if abs(scr) <= 0.0:
            raise ValueError("SCR must be nonzero to compute Xg.")
        disturbance = _required_float(
            sweep_row.get("disturbance_mag"), "disturbance_mag"
        )
        j_value = _required_float(sweep_row.get("J"), "J")
        d_value = _required_float(sweep_row.get("D"), "D")
        case_id = str(sweep_row.get("case_id") or "")
        physical_row = (
            physical_by_case.get(case_id)
            if case_id
            else None
        )
        if physical_row is None:
            physical_row = physical_by_key.get(
                (round(scr, 12), round(disturbance, 12), round(j_value, 12), round(d_value, 12))
            )

        row_id = f"surrogate_row_{index:04d}"
        xg = 1.0 / scr
        normalized_j = _physical_or_grid_normalized(
            physical_row,
            "normalized_J_position",
            value=j_value,
            min_value=bounds["J_min"],
            max_value=bounds["J_max"],
        )
        normalized_d = _physical_or_grid_normalized(
            physical_row,
            "normalized_D_position",
            value=d_value,
            min_value=bounds["D_min"],
            max_value=bounds["D_max"],
        )
        normalized_effort = _optional_float(
            physical_row.get("normalized_control_effort")
            if physical_row is not None
            else None
        )
        if normalized_effort is None:
            normalized_effort = 0.5 * (normalized_j + normalized_d)

        dataset_row: dict[str, Any] = {
            "row_id": row_id,
            "case_id": case_id,
            "SCR": scr,
            "disturbance_mag": disturbance,
            "J": j_value,
            "D": d_value,
            "Xg": xg,
            "interaction_SCR_D": scr * d_value,
            "interaction_disturbance_D": disturbance * d_value,
            "interaction_J_D": j_value * d_value,
            "interaction_Xg_D": xg * d_value,
            "normalized_J_position": normalized_j,
            "normalized_D_position": normalized_d,
            "normalized_control_effort": normalized_effort,
            "scenario_group_id": scenario_group_id(scr, disturbance),
            "scr_group_id": scr_group_id(scr),
            "disturbance_group_id": disturbance_group_id(disturbance),
            "random_split_group_id": random_split_group_id(
                row_id,
                fold_count=random_split_fold_count,
            ),
        }
        for target_name in active_targets:
            dataset_row[target_name] = target_value(
                target_name,
                sweep_row=sweep_row,
                physical_row=physical_row,
            )
        rows.append(dataset_row)
    return rows


def build_validation_group_rows(
    training_dataset_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Return validation group mapping rows."""

    return [
        _ordered(row, VALIDATION_GROUP_COLUMNS)
        for row in training_dataset_rows
    ]


def available_target_names(
    target_schema_rows: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Return available target names in the fixed target order."""

    available = {
        str(row.get("target_name") or "")
        for row in target_schema_rows
        if _as_bool(row.get("available"))
    }
    return [target for target in TARGET_COLUMN_ORDER if target in available]


def target_value(
    target_name: str,
    *,
    sweep_row: Mapping[str, Any],
    physical_row: Mapping[str, Any] | None,
) -> Any:
    """Return a target value from the correct source table."""

    if target_name == "performance_score":
        return _first_available_float(sweep_row, ("performance_score", "score"))
    if target_name in PHYSICAL_EFFORT_TARGET_COLUMNS:
        if physical_row is None:
            return ""
        return _float_or_blank(physical_row.get(target_name))
    return _float_or_blank(sweep_row.get(target_name))


def infer_action_grid_bounds(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, float]:
    """Infer finite J/D candidate-grid bounds from sweep rows."""

    j_values = [_required_float(row.get("J"), "J") for row in rows]
    d_values = [_required_float(row.get("D"), "D") for row in rows]
    if not j_values or not d_values:
        raise ValueError("Cannot infer action grid bounds from an empty sweep table.")
    return {
        "J_min": min(j_values),
        "J_max": max(j_values),
        "D_min": min(d_values),
        "D_max": max(d_values),
    }


def scenario_group_id(scr: Any, disturbance_mag: Any) -> str:
    """Return a deterministic SCR-disturbance validation group id."""

    return (
        f"scenario_SCR_{_format_group_number(scr)}"
        f"__dmag_{_format_group_number(disturbance_mag)}"
    )


def scr_group_id(scr: Any) -> str:
    """Return a deterministic leave-one-SCR group id."""

    return f"SCR_{_format_group_number(scr)}"


def disturbance_group_id(disturbance_mag: Any) -> str:
    """Return a deterministic leave-one-disturbance group id."""

    return f"dmag_{_format_group_number(disturbance_mag)}"


def random_split_group_id(row_id: str, *, fold_count: int = 5) -> str:
    """Return a deterministic diagnostic random-split fold id."""

    digest = hashlib.sha256(row_id.encode("utf-8")).hexdigest()
    fold = int(digest[:8], 16) % fold_count
    return f"random_split_fold_{fold}"


def render_key_findings_markdown(
    *,
    training_dataset_rows: Sequence[Mapping[str, Any]],
    target_schema_rows: Sequence[Mapping[str, Any]],
    validation_group_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Render Step 5I-A direct-answer key findings."""

    scr_values = sorted({_key_float(row.get("SCR")) for row in training_dataset_rows})
    disturbance_values = sorted(
        {_key_float(row.get("disturbance_mag")) for row in training_dataset_rows}
    )
    scenario_counts = Counter(
        str(row.get("scenario_group_id") or "") for row in validation_group_rows
    )
    candidate_counts = sorted(set(scenario_counts.values()))
    available_targets = available_target_names(target_schema_rows)
    unavailable_targets = [
        str(row.get("target_name"))
        for row in target_schema_rows
        if not _as_bool(row.get("available"))
    ]
    recommended_targets = [
        str(row.get("target_name"))
        for row in target_schema_rows
        if _as_bool(row.get("available"))
        and _as_bool(row.get("recommended_for_modeling"))
    ]
    caveat_targets = [
        str(row.get("target_name"))
        for row in target_schema_rows
        if _as_bool(row.get("available"))
        and not _as_bool(row.get("recommended_for_modeling"))
    ]
    candidate_count_text = (
        str(candidate_counts[0])
        if len(candidate_counts) == 1
        else f"min={min(candidate_counts)}, max={max(candidate_counts)}"
    )
    lines = [
        "# Surrogate Robustness Protocol Key Findings",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "This Step 5I-A artifact uses existing reduced-order CSV results only. No MATLAB/Simulink simulations were run, no surrogate models were trained, and no schedules were generated.",
        "",
        "## Direct Answers",
        "",
        f"1. How many rows are available? {len(training_dataset_rows)} closed-loop J/D candidate rows.",
        f"2. How many SCR values? {len(scr_values)}: {_format_number_list(scr_values)}.",
        f"3. How many disturbance values? {len(disturbance_values)}: {_format_number_list(disturbance_values)}.",
        f"4. How many J/D candidates per scenario? {candidate_count_text}.",
        f"5. Which targets are available? {', '.join(f'`{target}`' for target in available_targets) or 'none'}.",
        f"6. Recommended main modeling targets: {', '.join(f'`{target}`' for target in recommended_targets) or 'none'}.",
        f"7. Caveat/diagnostic targets retained in the dataset: {', '.join(f'`{target}`' for target in caveat_targets) or 'none'}.",
        f"8. Missing targets recorded in schema: {', '.join(f'`{target}`' for target in unavailable_targets) or 'none'}.",
        "9. Which validation protocol should be treated as main evidence? Leave-one-SCR-disturbance-scenario-out using `scenario_group_id`.",
        "10. Why is random split alone not sufficient? Rows within the same SCR/disturbance scenario share neighboring J/D candidates, so a random row split can place nearly identical local candidate-grid structure in both train and test.",
        "11. Why is this a learned surrogate robustness check, not an advanced AI controller? The dataset is for offline prediction of existing candidate metrics only; it does not apply actions online, modify controllers, train an RL/neural policy, or generate schedules.",
        "",
        "## Validation Protocol Priority",
        "",
        f"- Main evidence: `{MAIN_VALIDATION_PROTOCOL}` with one held-out `(SCR, disturbance_mag)` scenario group at a time.",
        "- Stress tests: leave-one-SCR-out and leave-one-disturbance-out.",
        f"- Secondary diagnostic only: `{SECONDARY_RANDOM_SPLIT_PROTOCOL}`.",
    ]
    return "\n".join(lines) + "\n"


def render_protocol_doc_markdown(
    *,
    feature_schema_rows: Sequence[Mapping[str, Any]],
    target_schema_rows: Sequence[Mapping[str, Any]],
    key_findings_markdown: str,
) -> str:
    """Render paper-side Step 5I-A protocol documentation."""

    feature_lines = [
        f"- `{row.get('feature_name')}`: {row.get('formula')}; role={row.get('role')}; leakage_risk={row.get('leakage_risk')}."
        for row in feature_schema_rows
    ]
    target_lines = [
        f"- `{row.get('target_name')}`: available={_yes_no(_as_bool(row.get('available')))}, category={row.get('target_category')}, recommended_for_modeling={_yes_no(_as_bool(row.get('recommended_for_modeling')))}."
        for row in target_schema_rows
    ]
    direct_answers = _extract_direct_answers(key_findings_markdown)
    lines = [
        "# Surrogate Robustness Protocol",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "## Purpose of Step 5I-A",
        "",
        "Step 5I-A prepares the dataset, feature schema, target schema, validation groups, and evaluation protocol for learned surrogate robustness checking. It deliberately stops before training final surrogate models or generating surrogate-driven schedules.",
        "",
        "## Why KNN/Lookup Robustness Is Needed",
        "",
        "The current lookup/KNN scheduling evidence is too weak to support an advanced-AI claim. A moderately stronger learned surrogate can test whether the gamma-induced performance-effort trade-off remains visible when candidate metrics are inferred rather than directly looked up. The test is about robustness of the trade-off evidence, not about deploying a new controller.",
        "",
        "## Why This Does Not Introduce Advanced AI",
        "",
        "This step only materializes supervised-learning inputs and validation groups from existing result tables. It does not train a final model, run online adaptation, implement RL/neural/MPC/PINN/GNN controllers, or modify the Simulink/control model.",
        "",
        "## Dataset Construction",
        "",
        "- One row is created per existing closed-loop J/D sweep case.",
        "- Identity columns are `row_id`, `case_id`, `SCR`, `disturbance_mag`, `J`, and `D`.",
        "- Dynamic-response metrics are targets only, never features.",
        "- Physical effort targets are joined from `physical_effort_trace_metrics.csv` by `case_id` when available, with `(SCR, disturbance_mag, J, D)` as fallback.",
        "",
        "## Feature Schema",
        "",
        *feature_lines,
        "",
        "## Target Schema",
        "",
        *target_lines,
        "",
        "## Validation Protocols",
        "",
        "- Main evidence: leave-one-`(SCR, disturbance_mag)`-scenario-out validation using `scenario_group_id`.",
        "- Stress test 1: leave-one-SCR-out validation using `scr_group_id`.",
        "- Stress test 2: leave-one-disturbance-out validation using `disturbance_group_id`.",
        "- Secondary diagnostic only: deterministic random split using `random_split_group_id`.",
        "",
        "## Leakage Risks",
        "",
        "- Do not include `rocof_abs_max`, `nadir`, `nadir_deviation`, `settling_time_freq`, `max_voltage_dev`, `score`, `performance_score`, or physical effort proxy metrics as features.",
        "- Random row splits can leak scenario-local candidate-grid structure because neighboring J/D candidates from the same SCR/disturbance group can appear in both train and test.",
        "- `normalized_control_effort` is action-derived, not response-derived. It is acceptable as a conservativeness feature, but it should be reported transparently because effort is also part of the research interpretation.",
        "",
        "## What This Step Can Claim",
        "",
        "- It defines an auditable supervised dataset for surrogate robustness checking.",
        "- It defines leakage-aware feature and target schemas.",
        "- It defines scenario-group validation as the main evidence standard.",
        "- It prepares Step 5I-B model training without running new simulations.",
        "",
        "## What This Step Cannot Claim",
        "",
        "- It cannot claim surrogate model accuracy because no final models are trained here.",
        "- It cannot claim surrogate-driven schedules or controller improvements.",
        "- It cannot claim advanced AI, hardware safety, grid-code compliance, or formal safety guarantees.",
        "- It cannot claim random-split validation is sufficient evidence.",
        "",
        "## Key Findings",
        "",
        *direct_answers,
        "",
        "## Next Step Recommendation",
        "",
        "Proceed to Step 5I-B only by training modest supervised surrogate models with scenario-group validation as the primary evidence. Stop if leave-one-scenario performance fails while random-split performance looks good, because that would indicate interpolation leakage rather than useful robustness.",
    ]
    return "\n".join(lines) + "\n"


def _closed_loop_missing_columns(columns: Sequence[str]) -> list[str]:
    required = (
        "SCR",
        "disturbance_mag",
        "J",
        "D",
        "rocof_abs_max",
        "nadir",
        "settling_time_freq",
        "max_voltage_dev",
    )
    missing = _missing_columns(columns, required)
    if "score" not in columns and "performance_score" not in columns:
        missing.append("score|performance_score")
    if "nadir_deviation" not in columns:
        missing.append("nadir_deviation")
    return missing


def _missing_columns(
    columns: Sequence[str],
    expected_columns: Sequence[str],
) -> list[str]:
    present = set(columns)
    return [column for column in expected_columns if column not in present]


def _has_action_key(row: Mapping[str, Any]) -> bool:
    return all(
        _optional_float(row.get(column)) is not None
        for column in ("SCR", "disturbance_mag", "J", "D")
    )


def _action_key(row: Mapping[str, Any]) -> tuple[float, float, float, float]:
    return (
        _key_float(row.get("SCR")),
        _key_float(row.get("disturbance_mag")),
        _key_float(row.get("J")),
        _key_float(row.get("D")),
    )


def _physical_or_grid_normalized(
    physical_row: Mapping[str, Any] | None,
    column: str,
    *,
    value: float,
    min_value: float,
    max_value: float,
) -> float:
    parsed = (
        _optional_float(physical_row.get(column))
        if physical_row is not None
        else None
    )
    if parsed is not None:
        return parsed
    if math.isclose(max_value, min_value):
        return 0.0
    return (value - min_value) / (max_value - min_value)


def _first_available_float(row: Mapping[str, Any], columns: Sequence[str]) -> Any:
    for column in columns:
        parsed = _optional_float(row.get(column))
        if parsed is not None:
            return parsed
    return ""


def _float_or_blank(value: Any) -> Any:
    parsed = _optional_float(value)
    return "" if parsed is None else parsed


def _ordered(row: Mapping[str, Any], columns: Sequence[str]) -> dict[str, Any]:
    return {column: row.get(column, "") for column in columns}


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


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _blank(value: Any) -> bool:
    return value is None or str(value).strip() == ""


def _format_group_number(value: Any) -> str:
    return f"{_required_float(value, 'group value'):g}".replace("-", "m").replace(
        ".", "p"
    )


def _format_number_list(values: Sequence[float]) -> str:
    return ", ".join(f"{value:g}" for value in values)


def _display_path(path: Path | str) -> str:
    path_obj = Path(path)
    try:
        return path_obj.resolve().relative_to(REPO_DIR.resolve()).as_posix()
    except ValueError:
        return path_obj.as_posix()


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


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


__all__ = [
    "DEFAULT_FEATURE_SCHEMA_CSV",
    "DEFAULT_KEY_FINDINGS_MD",
    "DEFAULT_PHYSICAL_EFFORT_TRACE_METRICS_CSV",
    "DEFAULT_PHYSICAL_PROXY_TRADEOFF_SUPPORT_MATRIX_CSV",
    "DEFAULT_PROTOCOL_DOC_MD",
    "DEFAULT_SOURCE_MANIFEST_CSV",
    "DEFAULT_TARGET_SCHEMA_CSV",
    "DEFAULT_TRAINING_DATASET_CSV",
    "DEFAULT_VALIDATION_GROUPS_CSV",
    "FEATURE_COLUMNS",
    "FORBIDDEN_FEATURE_NAMES",
    "MAIN_VALIDATION_PROTOCOL",
    "PHYSICAL_EFFORT_TARGET_COLUMNS",
    "SECONDARY_RANDOM_SPLIT_PROTOCOL",
    "TARGET_COLUMN_ORDER",
    "SurrogateDatasetConfig",
    "SurrogateDatasetResult",
    "available_target_names",
    "build_feature_schema_rows",
    "build_source_manifest_rows",
    "build_target_schema_rows",
    "build_training_dataset_rows",
    "build_validation_group_rows",
    "disturbance_group_id",
    "infer_action_grid_bounds",
    "random_split_group_id",
    "render_key_findings_markdown",
    "render_protocol_doc_markdown",
    "run_surrogate_dataset_preparation",
    "scenario_group_id",
    "scr_group_id",
]
