"""Retrospective safety analysis over existing Phase 2 result CSV files.

This module is pure Python and offline. It reads already-generated result
tables, applies the Step 1 proxy safety constraints source by source, and
writes diagnostic summaries. It does not call MATLAB/Simulink and does not
change controller behavior.
"""

from __future__ import annotations

import csv
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from .safety import (
    LOWER_BOUND,
    UPPER_BOUND,
    AggregateSafetyEvaluation,
    ConstraintEvaluation,
    SafetyConstraint,
    evaluate_safety,
    example_proxy_safety_constraints,
)


PHASE2_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PHASE2_DIR.parent
SUMMARY_DIR = PHASE2_DIR / "results" / "summary"

DEFAULT_GAMMAS: Tuple[float, ...] = (1.0, 1.1, 1.25, 1.5, 2.0)
DEFAULT_MIN_CORE_METRIC_COUNT = 2

DEFAULT_SOURCE_MANIFEST_CSV = (
    SUMMARY_DIR / "safety_retrospective_source_manifest.csv"
)
DEFAULT_EVALUATED_CASES_CSV = (
    SUMMARY_DIR / "safety_retrospective_evaluated_cases.csv"
)
DEFAULT_CONSTRAINT_DETAILS_CSV = (
    SUMMARY_DIR / "safety_retrospective_constraint_details.csv"
)
DEFAULT_SUMMARY_BY_SOURCE_GAMMA_CSV = (
    SUMMARY_DIR / "safety_retrospective_summary_by_source_gamma.csv"
)
DEFAULT_SUMMARY_BY_SCR_GAMMA_CSV = (
    SUMMARY_DIR / "safety_retrospective_summary_by_scr_gamma.csv"
)
DEFAULT_SUMMARY_BY_DISTURBANCE_GAMMA_CSV = (
    SUMMARY_DIR / "safety_retrospective_summary_by_disturbance_gamma.csv"
)
DEFAULT_SUMMARY_BY_CONTROLLER_GAMMA_CSV = (
    SUMMARY_DIR / "safety_retrospective_summary_by_controller_gamma.csv"
)
DEFAULT_KEY_FINDINGS_MD = SUMMARY_DIR / "safety_retrospective_key_findings.md"
DEFAULT_RETROSPECTIVE_DOC_MD = (
    REPO_DIR / "paper" / "safety" / "retrospective_safety_analysis.md"
)

RETROSPECTIVE_OUTPUT_PREFIX = "safety_retrospective_"

CORE_METRIC_KEYS: Tuple[str, ...] = (
    "rocof_abs_max",
    "nadir",
    "max_voltage_dev",
    "settling_time_freq",
)
OPTIONAL_ACTION_KEYS: Tuple[str, ...] = (
    "J",
    "D",
    "delta_J_abs",
    "delta_D_abs",
)
SAFETY_OBSERVATION_KEYS: Tuple[str, ...] = (
    *CORE_METRIC_KEYS,
    *OPTIONAL_ACTION_KEYS,
    "status",
)

COLUMN_ALIASES: Mapping[str, Tuple[str, ...]] = {
    "rocof_abs_max": (
        "rocof_abs_max",
        "rocof_max_abs",
        "max_rocof_abs",
        "rocof_abs",
        "absolute_rocof_max",
        "max_absolute_rocof",
    ),
    "nadir": (
        "nadir",
        "freq_nadir",
        "frequency_nadir",
        "min_freq",
        "freq_min",
        "frequency_min",
    ),
    "max_voltage_dev": (
        "max_voltage_dev",
        "max_voltage_deviation",
        "voltage_dev_max",
        "voltage_deviation_max",
        "max_abs_voltage_dev",
        "max_absolute_voltage_deviation",
    ),
    "settling_time_freq": (
        "settling_time_freq",
        "freq_settling_time",
        "frequency_settling_time",
        "settling_time_frequency",
    ),
    "J": (
        "J",
        "final_J",
        "best_J",
        "selected_J",
        "scheduled_J",
        "J_new",
        "initial_J",
        "baseline_J",
    ),
    "D": (
        "D",
        "final_D",
        "best_D",
        "selected_D",
        "scheduled_D",
        "D_new",
        "initial_D",
        "baseline_D",
    ),
    "delta_J_abs": (
        "delta_J_abs",
        "abs_delta_J",
        "J_delta_abs",
        "max_delta_J_abs",
        "max_abs_delta_J",
    ),
    "delta_D_abs": (
        "delta_D_abs",
        "abs_delta_D",
        "D_delta_abs",
        "max_delta_D_abs",
        "max_abs_delta_D",
    ),
    "status": (
        "status",
        "simulation_status",
        "run_status",
    ),
    "SCR": (
        "SCR",
        "scr",
    ),
    "Xg": (
        "Xg",
        "xg",
    ),
    "disturbance_mag": (
        "disturbance_mag",
        "disturbance_magnitude",
        "disturbance",
        "disturbance_size",
        "load_step",
    ),
    "disturbance_time": (
        "disturbance_time",
        "disturbance_t",
    ),
    "sim_time": (
        "sim_time",
        "simulation_time",
    ),
    "segment_duration": (
        "segment_duration",
        "segment_time",
    ),
    "controller_type": (
        "controller_type",
        "controller_label",
        "controller",
        "policy",
        "policy_type",
        "policy_label",
    ),
    "performance_score": (
        "score",
        "best_score",
        "actual_score",
        "ai_actual_score",
        "baseline_score",
    ),
    "case_id": (
        "case_id",
        "source_case_id",
        "id",
    ),
    "raw_json_path": (
        "raw_json_path",
        "raw_result_path",
    ),
    "action_log_path": (
        "action_log_path",
    ),
    "per_case_action_log_path": (
        "per_case_action_log_path",
    ),
    "error_message": (
        "error_message",
        "error",
        "failure_reason",
    ),
}

SOURCE_MANIFEST_COLUMNS: Tuple[str, ...] = (
    "source_file",
    "source_path",
    "row_count",
    "column_count",
    "columns",
    "compatible",
    "skip_reason",
    "enabled_core_metric_count",
    "enabled_constraint_count",
    "enabled_constraints",
    "unavailable_constraints",
    "missing_core_metrics",
    "column_mapping",
)

EVALUATED_CASE_COLUMNS: Tuple[str, ...] = (
    "source_file",
    "source_path",
    "source_row_id",
    "source_csv_line_number",
    "source_case_id",
    "gamma",
    "overall_safe",
    "violation_count",
    "total_violation_severity",
    "worst_violation_name",
    "worst_violation_severity",
    "enabled_constraint_count",
    "unavailable_constraints",
    "simulation_failed",
    "failure_reason",
    "status",
    "error_message",
    "SCR",
    "Xg",
    "disturbance_mag",
    "disturbance_time",
    "sim_time",
    "segment_duration",
    "controller_type",
    "J",
    "D",
    "performance_score",
    "raw_json_path",
    "action_log_path",
    "per_case_action_log_path",
    "column_mapping",
)

CONSTRAINT_DETAIL_COLUMNS: Tuple[str, ...] = (
    "source_file",
    "source_path",
    "source_row_id",
    "source_csv_line_number",
    "source_case_id",
    "gamma",
    "constraint_name",
    "metric_key",
    "source_column",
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

SUMMARY_METRIC_COLUMNS: Tuple[str, ...] = (
    "evaluated_case_count",
    "safe_case_count",
    "safe_case_ratio",
    "violation_rate",
    "mean_violation_count",
    "mean_total_violation_severity",
    "max_total_violation_severity",
    "most_common_worst_violation",
    "mean_enabled_constraint_count",
)

SUMMARY_BY_SOURCE_GAMMA_COLUMNS: Tuple[str, ...] = (
    "source_file",
    "gamma",
    *SUMMARY_METRIC_COLUMNS,
)
SUMMARY_BY_SCR_GAMMA_COLUMNS: Tuple[str, ...] = (
    "SCR",
    "gamma",
    *SUMMARY_METRIC_COLUMNS,
)
SUMMARY_BY_DISTURBANCE_GAMMA_COLUMNS: Tuple[str, ...] = (
    "disturbance_mag",
    "gamma",
    *SUMMARY_METRIC_COLUMNS,
)
SUMMARY_BY_CONTROLLER_GAMMA_COLUMNS: Tuple[str, ...] = (
    "controller_type",
    "gamma",
    *SUMMARY_METRIC_COLUMNS,
)


@dataclass(frozen=True)
class SourceManifestEntry:
    """Compatibility record for one candidate result CSV."""

    path: Path
    row_count: int
    columns: Tuple[str, ...]
    column_mapping: Dict[str, str]
    compatible: bool
    skip_reason: str
    enabled_constraints: Tuple[str, ...]
    unavailable_constraints: Tuple[str, ...]
    enabled_core_metric_count: int
    missing_core_metrics: Tuple[str, ...]


@dataclass(frozen=True)
class RetrospectiveSafetyAnalysisConfig:
    """Input/output paths and safety factors for Step 2 analysis."""

    source_dirs: Tuple[Path | str, ...] = (SUMMARY_DIR,)
    gammas: Tuple[float, ...] = DEFAULT_GAMMAS
    min_core_metric_count: int = DEFAULT_MIN_CORE_METRIC_COUNT
    source_manifest_csv: Path | str = DEFAULT_SOURCE_MANIFEST_CSV
    evaluated_cases_csv: Path | str = DEFAULT_EVALUATED_CASES_CSV
    constraint_details_csv: Path | str = DEFAULT_CONSTRAINT_DETAILS_CSV
    summary_by_source_gamma_csv: Path | str = DEFAULT_SUMMARY_BY_SOURCE_GAMMA_CSV
    summary_by_scr_gamma_csv: Path | str = DEFAULT_SUMMARY_BY_SCR_GAMMA_CSV
    summary_by_disturbance_gamma_csv: Path | str = (
        DEFAULT_SUMMARY_BY_DISTURBANCE_GAMMA_CSV
    )
    summary_by_controller_gamma_csv: Path | str = (
        DEFAULT_SUMMARY_BY_CONTROLLER_GAMMA_CSV
    )
    key_findings_md: Path | str = DEFAULT_KEY_FINDINGS_MD
    retrospective_doc_md: Path | str = DEFAULT_RETROSPECTIVE_DOC_MD


@dataclass(frozen=True)
class RetrospectiveSafetyAnalysisResult:
    """In-memory rows and generated text from Step 2 analysis."""

    manifest_entries: List[SourceManifestEntry]
    evaluated_case_rows: List[Dict[str, Any]]
    constraint_detail_rows: List[Dict[str, Any]]
    summary_by_source_gamma_rows: List[Dict[str, Any]]
    summary_by_scr_gamma_rows: List[Dict[str, Any]]
    summary_by_disturbance_gamma_rows: List[Dict[str, Any]]
    summary_by_controller_gamma_rows: List[Dict[str, Any]]
    key_findings_markdown: str
    retrospective_doc_markdown: str


def discover_candidate_result_files(
    source_dirs: Sequence[Path | str] = (SUMMARY_DIR,),
) -> List[Path]:
    """Return sorted CSV paths from expected result folders."""

    paths: Dict[str, Path] = {}
    for source_dir in source_dirs:
        root = Path(source_dir)
        if root.is_file() and root.suffix.lower() == ".csv":
            paths[str(root.resolve())] = root
            continue
        if not root.is_dir():
            continue
        for path in root.rglob("*.csv"):
            if path.name.startswith(RETROSPECTIVE_OUTPUT_PREFIX):
                continue
            if path.is_file():
                paths[str(path.resolve())] = path
    return sorted(paths.values(), key=lambda item: item.as_posix().lower())


def discover_candidate_sources(
    source_dirs: Sequence[Path | str] = (SUMMARY_DIR,),
    *,
    min_core_metric_count: int = DEFAULT_MIN_CORE_METRIC_COUNT,
) -> List[SourceManifestEntry]:
    """Inspect candidate CSVs and return source compatibility records."""

    return [
        inspect_candidate_source(path, min_core_metric_count=min_core_metric_count)
        for path in discover_candidate_result_files(source_dirs)
    ]


def inspect_candidate_source(
    path: Path | str,
    *,
    min_core_metric_count: int = DEFAULT_MIN_CORE_METRIC_COUNT,
) -> SourceManifestEntry:
    """Inspect one CSV and decide whether it can be evaluated safely."""

    csv_path = Path(path)
    try:
        rows, columns = read_csv_rows(csv_path)
        read_error = ""
    except (FileNotFoundError, ValueError, OSError) as exc:
        rows = []
        columns = []
        read_error = str(exc)

    column_mapping = map_safety_columns(columns)
    constraints = select_constraints_for_source(column_mapping)
    enabled_constraints = tuple(
        constraint.name for constraint in constraints if constraint.enabled
    )
    unavailable_constraints = tuple(
        constraint.name for constraint in constraints if not constraint.enabled
    )
    enabled_core_metric_count = sum(
        1 for key in CORE_METRIC_KEYS if key in column_mapping
    )
    missing_core_metrics = tuple(
        key for key in CORE_METRIC_KEYS if key not in column_mapping
    )

    compatible = True
    skip_reason = "compatible"
    if csv_path.name.startswith(RETROSPECTIVE_OUTPUT_PREFIX):
        compatible = False
        skip_reason = "generated Step 2 retrospective safety output; excluded"
    elif read_error:
        compatible = False
        skip_reason = read_error
    elif not columns:
        compatible = False
        skip_reason = "CSV has no header"
    elif not rows:
        compatible = False
        skip_reason = "CSV has no data rows"
    elif enabled_core_metric_count < min_core_metric_count:
        compatible = False
        missing = ", ".join(missing_core_metrics) or "none"
        skip_reason = (
            f"only {enabled_core_metric_count}/{len(CORE_METRIC_KEYS)} core "
            f"safety metrics available; minimum {min_core_metric_count} required; "
            f"missing: {missing}"
        )

    return SourceManifestEntry(
        path=csv_path,
        row_count=len(rows),
        columns=tuple(columns),
        column_mapping=dict(column_mapping),
        compatible=compatible,
        skip_reason=skip_reason,
        enabled_constraints=enabled_constraints,
        unavailable_constraints=unavailable_constraints,
        enabled_core_metric_count=enabled_core_metric_count,
        missing_core_metrics=missing_core_metrics,
    )


def map_safety_columns(columns: Sequence[str]) -> Dict[str, str]:
    """Map available source columns to canonical safety-analysis keys."""

    normalized_to_column: Dict[str, str] = {}
    for column in columns:
        normalized_to_column.setdefault(_normalize_column_name(column), column)

    mapping: Dict[str, str] = {}
    for key, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            normalized = _normalize_column_name(alias)
            if normalized in normalized_to_column:
                mapping[key] = normalized_to_column[normalized]
                break
    return mapping


def select_constraints_for_source(
    column_mapping: Mapping[str, str],
    constraints: Sequence[SafetyConstraint] | None = None,
) -> Tuple[SafetyConstraint, ...]:
    """Enable only constraints whose required source metric is available."""

    base_constraints = tuple(constraints or example_proxy_safety_constraints())
    selected: List[SafetyConstraint] = []
    for constraint in base_constraints:
        selected.append(
            replace(constraint, enabled=constraint.metric_key in column_mapping)
        )
    return tuple(selected)


def evaluate_compatible_sources(
    manifest_entries: Sequence[SourceManifestEntry],
    gammas: Sequence[float] = DEFAULT_GAMMAS,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Evaluate every compatible source row under every gamma."""

    evaluated_case_rows: List[Dict[str, Any]] = []
    constraint_detail_rows: List[Dict[str, Any]] = []
    for entry in manifest_entries:
        if not entry.compatible:
            continue
        source_rows, _ = read_csv_rows(entry.path)
        constraints = select_constraints_for_source(entry.column_mapping)
        for source_row_id, source_row in enumerate(source_rows):
            for gamma in gammas:
                observations = observations_from_row(source_row, entry.column_mapping)
                evaluation = evaluate_safety(
                    observations,
                    constraints=constraints,
                    gamma=gamma,
                )
                evaluated_case_rows.append(
                    evaluated_case_row(
                        entry=entry,
                        source_row=source_row,
                        source_row_id=source_row_id,
                        gamma=float(gamma),
                        evaluation=evaluation,
                    )
                )
                constraint_detail_rows.extend(
                    constraint_detail_rows_for_case(
                        entry=entry,
                        source_row=source_row,
                        source_row_id=source_row_id,
                        gamma=float(gamma),
                        details=evaluation.details,
                    )
                )
    return evaluated_case_rows, constraint_detail_rows


def observations_from_row(
    row: Mapping[str, Any],
    column_mapping: Mapping[str, str],
) -> Dict[str, Any]:
    """Build canonical observation keys for the Step 1 safety evaluator."""

    observations: Dict[str, Any] = {}
    for key in SAFETY_OBSERVATION_KEYS:
        source_column = column_mapping.get(key)
        if source_column is not None:
            observations[key] = row.get(source_column)
    error_column = column_mapping.get("error_message")
    if error_column is not None:
        observations["error"] = row.get(error_column)
    return observations


def evaluated_case_row(
    *,
    entry: SourceManifestEntry,
    source_row: Mapping[str, Any],
    source_row_id: int,
    gamma: float,
    evaluation: AggregateSafetyEvaluation,
) -> Dict[str, Any]:
    """Render one aggregate case/gamma evaluation row."""

    mapping = entry.column_mapping
    row = {
        "source_file": entry.path.name,
        "source_path": _display_path(entry.path),
        "source_row_id": source_row_id,
        "source_csv_line_number": source_row_id + 2,
        "source_case_id": _mapped_value(source_row, mapping, "case_id"),
        "gamma": gamma,
        "overall_safe": evaluation.overall_safe,
        "violation_count": evaluation.violation_count,
        "total_violation_severity": evaluation.total_violation_severity,
        "worst_violation_name": evaluation.worst_violation_name or "",
        "worst_violation_severity": evaluation.worst_violation_severity,
        "enabled_constraint_count": evaluation.enabled_constraint_count,
        "unavailable_constraints": _join_items(entry.unavailable_constraints),
        "simulation_failed": evaluation.simulation_failed,
        "failure_reason": evaluation.failure_reason or "",
        "status": _mapped_value(source_row, mapping, "status"),
        "error_message": _mapped_value(source_row, mapping, "error_message"),
        "SCR": _mapped_value(source_row, mapping, "SCR"),
        "Xg": _mapped_value(source_row, mapping, "Xg"),
        "disturbance_mag": _mapped_value(source_row, mapping, "disturbance_mag"),
        "disturbance_time": _mapped_value(source_row, mapping, "disturbance_time"),
        "sim_time": _mapped_value(source_row, mapping, "sim_time"),
        "segment_duration": _mapped_value(source_row, mapping, "segment_duration"),
        "controller_type": _mapped_value(source_row, mapping, "controller_type"),
        "J": _mapped_value(source_row, mapping, "J"),
        "D": _mapped_value(source_row, mapping, "D"),
        "performance_score": _mapped_value(source_row, mapping, "performance_score"),
        "raw_json_path": _mapped_value(source_row, mapping, "raw_json_path"),
        "action_log_path": _mapped_value(source_row, mapping, "action_log_path"),
        "per_case_action_log_path": _mapped_value(
            source_row,
            mapping,
            "per_case_action_log_path",
        ),
        "column_mapping": _mapping_text(mapping),
    }
    return _ordered(row, EVALUATED_CASE_COLUMNS)


def constraint_detail_rows_for_case(
    *,
    entry: SourceManifestEntry,
    source_row: Mapping[str, Any],
    source_row_id: int,
    gamma: float,
    details: Sequence[ConstraintEvaluation],
) -> List[Dict[str, Any]]:
    """Render per-constraint rows for one case/gamma."""

    rows: List[Dict[str, Any]] = []
    mapping = entry.column_mapping
    for detail in details:
        source_column = mapping.get(detail.metric_key, "")
        reason = detail.reason or ""
        if not detail.enabled and not reason:
            reason = f"unavailable source metric for {detail.metric_key}"
        elif not detail.enabled and reason == "constraint disabled":
            reason = f"unavailable source metric for {detail.metric_key}"
        row = {
            "source_file": entry.path.name,
            "source_path": _display_path(entry.path),
            "source_row_id": source_row_id,
            "source_csv_line_number": source_row_id + 2,
            "source_case_id": _mapped_value(source_row, mapping, "case_id"),
            "gamma": gamma,
            "constraint_name": detail.name,
            "metric_key": detail.metric_key,
            "source_column": source_column,
            "observed_value": detail.observed_value,
            "base_limit": detail.base_limit,
            "effective_limit": detail.effective_limit,
            "direction": detail.direction,
            "safe": detail.safe,
            "violation_amount": detail.violation_amount,
            "normalized_violation_severity": detail.normalized_violation_severity,
            "signed_margin": detail.signed_margin,
            "normalized_margin": detail.normalized_margin,
            "unit": detail.unit or "",
            "is_proxy": detail.is_proxy,
            "enabled": detail.enabled,
            "evaluable": detail.evaluable,
            "reason": reason,
        }
        rows.append(_ordered(row, CONSTRAINT_DETAIL_COLUMNS))
    return rows


def summarize_case_rows(
    rows: Sequence[Mapping[str, Any]],
    group_columns: Sequence[str],
) -> List[Dict[str, Any]]:
    """Aggregate case-level safety rows by requested grouping columns."""

    groups: Dict[Tuple[Any, ...], List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        key_values: List[Any] = []
        skip = False
        for column in group_columns:
            value = row.get(column, "")
            if _blank(value):
                skip = True
                break
            key_values.append(value)
        if not skip:
            groups[tuple(key_values)].append(row)

    output_rows: List[Dict[str, Any]] = []
    for key, group_rows in sorted(groups.items(), key=lambda item: _sort_key(item[0])):
        summary = _summary_metrics(group_rows)
        group_part = {column: key[index] for index, column in enumerate(group_columns)}
        output_rows.append({**group_part, **summary})
    return output_rows


def run_retrospective_safety_analysis(
    config: RetrospectiveSafetyAnalysisConfig = RetrospectiveSafetyAnalysisConfig(),
) -> RetrospectiveSafetyAnalysisResult:
    """Run Step 2 analysis and write all requested CSV/Markdown outputs."""

    manifest_entries = discover_candidate_sources(
        config.source_dirs,
        min_core_metric_count=config.min_core_metric_count,
    )
    evaluated_case_rows, constraint_detail_rows = evaluate_compatible_sources(
        manifest_entries,
        gammas=config.gammas,
    )
    summary_by_source_gamma_rows = summarize_case_rows(
        evaluated_case_rows,
        ("source_file", "gamma"),
    )
    summary_by_scr_gamma_rows = summarize_case_rows(
        evaluated_case_rows,
        ("SCR", "gamma"),
    )
    summary_by_disturbance_gamma_rows = summarize_case_rows(
        evaluated_case_rows,
        ("disturbance_mag", "gamma"),
    )
    summary_by_controller_gamma_rows = summarize_case_rows(
        evaluated_case_rows,
        ("controller_type", "gamma"),
    )

    key_findings = render_key_findings_markdown(
        manifest_entries=manifest_entries,
        evaluated_case_rows=evaluated_case_rows,
        constraint_detail_rows=constraint_detail_rows,
        summary_by_scr_gamma_rows=summary_by_scr_gamma_rows,
        summary_by_disturbance_gamma_rows=summary_by_disturbance_gamma_rows,
        summary_by_controller_gamma_rows=summary_by_controller_gamma_rows,
        gammas=config.gammas,
    )
    retrospective_doc = render_retrospective_doc_markdown(
        manifest_entries=manifest_entries,
        gammas=config.gammas,
    )

    write_csv(
        config.source_manifest_csv,
        SOURCE_MANIFEST_COLUMNS,
        [manifest_entry_row(entry) for entry in manifest_entries],
    )
    write_csv(
        config.evaluated_cases_csv,
        EVALUATED_CASE_COLUMNS,
        evaluated_case_rows,
    )
    write_csv(
        config.constraint_details_csv,
        CONSTRAINT_DETAIL_COLUMNS,
        constraint_detail_rows,
    )
    write_csv(
        config.summary_by_source_gamma_csv,
        SUMMARY_BY_SOURCE_GAMMA_COLUMNS,
        summary_by_source_gamma_rows,
    )
    write_csv(
        config.summary_by_scr_gamma_csv,
        SUMMARY_BY_SCR_GAMMA_COLUMNS,
        summary_by_scr_gamma_rows,
    )
    write_csv(
        config.summary_by_disturbance_gamma_csv,
        SUMMARY_BY_DISTURBANCE_GAMMA_COLUMNS,
        summary_by_disturbance_gamma_rows,
    )
    write_csv(
        config.summary_by_controller_gamma_csv,
        SUMMARY_BY_CONTROLLER_GAMMA_COLUMNS,
        summary_by_controller_gamma_rows,
    )
    write_text(config.key_findings_md, key_findings)
    write_text(config.retrospective_doc_md, retrospective_doc)

    return RetrospectiveSafetyAnalysisResult(
        manifest_entries=manifest_entries,
        evaluated_case_rows=evaluated_case_rows,
        constraint_detail_rows=constraint_detail_rows,
        summary_by_source_gamma_rows=summary_by_source_gamma_rows,
        summary_by_scr_gamma_rows=summary_by_scr_gamma_rows,
        summary_by_disturbance_gamma_rows=summary_by_disturbance_gamma_rows,
        summary_by_controller_gamma_rows=summary_by_controller_gamma_rows,
        key_findings_markdown=key_findings,
        retrospective_doc_markdown=retrospective_doc,
    )


def manifest_entry_row(entry: SourceManifestEntry) -> Dict[str, Any]:
    """Render one source manifest row."""

    row = {
        "source_file": entry.path.name,
        "source_path": _display_path(entry.path),
        "row_count": entry.row_count,
        "column_count": len(entry.columns),
        "columns": _join_items(entry.columns),
        "compatible": entry.compatible,
        "skip_reason": "" if entry.compatible else entry.skip_reason,
        "enabled_core_metric_count": entry.enabled_core_metric_count,
        "enabled_constraint_count": len(entry.enabled_constraints),
        "enabled_constraints": _join_items(entry.enabled_constraints),
        "unavailable_constraints": _join_items(entry.unavailable_constraints),
        "missing_core_metrics": _join_items(entry.missing_core_metrics),
        "column_mapping": _mapping_text(entry.column_mapping),
    }
    return _ordered(row, SOURCE_MANIFEST_COLUMNS)


def render_key_findings_markdown(
    *,
    manifest_entries: Sequence[SourceManifestEntry],
    evaluated_case_rows: Sequence[Mapping[str, Any]],
    constraint_detail_rows: Sequence[Mapping[str, Any]],
    summary_by_scr_gamma_rows: Sequence[Mapping[str, Any]],
    summary_by_disturbance_gamma_rows: Sequence[Mapping[str, Any]],
    summary_by_controller_gamma_rows: Sequence[Mapping[str, Any]],
    gammas: Sequence[float],
) -> str:
    """Render required Step 2 diagnostic answers."""

    compatible_sources = [entry for entry in manifest_entries if entry.compatible]
    skipped_sources = [entry for entry in manifest_entries if not entry.compatible]
    total_rows = len(evaluated_case_rows)
    safe_rows = sum(1 for row in evaluated_case_rows if _as_bool(row.get("overall_safe")))
    all_safe = total_rows > 0 and safe_rows == total_rows
    all_unsafe = total_rows > 0 and safe_rows == 0
    gamma_changed = classification_changes_with_gamma(evaluated_case_rows)
    threshold_judgment, step3_readiness = threshold_diagnostic_judgment(
        evaluated_case_rows,
        gamma_changed=gamma_changed,
    )

    violation_counts = constraint_violation_counts(constraint_detail_rows)
    dominant_constraints = _format_counter(violation_counts)
    scr_pattern = condition_pressure_statement(
        summary_by_scr_gamma_rows,
        condition_column="SCR",
        weak_or_high_label="lowest SCR",
    )
    disturbance_pattern = condition_pressure_statement(
        summary_by_disturbance_gamma_rows,
        condition_column="disturbance_mag",
        weak_or_high_label="highest disturbance",
    )
    controller_pattern = controller_pressure_statement(
        summary_by_controller_gamma_rows
    )
    gamma_lines = gamma_summary_lines(evaluated_case_rows, gammas)

    if not compatible_sources:
        source_line = "- No compatible case-level safety source was found."
    else:
        source_line = "- Compatible sources: " + ", ".join(
            entry.path.name for entry in compatible_sources
        )

    lines = [
        "# Retrospective Safety Key Findings",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "This is a post-hoc diagnostic over existing result tables. It does not mean controller behavior was changed by safety factor.",
        "",
        "## Scope",
        "",
        f"- Candidate CSV files scanned: {len(manifest_entries)}.",
        f"- Compatible source files: {len(compatible_sources)}.",
        f"- Skipped source files: {len(skipped_sources)}.",
        f"- Gamma values: {', '.join(_format_number(gamma) for gamma in gammas)}.",
        source_line,
        "- Aggregate SCR, disturbance, and controller summaries retain all compatible source rows; overlapping result tables are not deduplicated.",
        "",
        "## Gamma Sensitivity",
        "",
        f"- All evaluated cases safe for all gamma values: {_yes_no(all_safe)}.",
        f"- All evaluated cases unsafe for all gamma values: {_yes_no(all_unsafe)}.",
        f"- Gamma changed at least one case classification: {_yes_no(gamma_changed)}.",
        *gamma_lines,
        "",
        "## Violation Structure",
        "",
        f"- Dominant violated constraints: {dominant_constraints}.",
        f"- Grid-strength pressure: {scr_pattern}",
        f"- Disturbance pressure: {disturbance_pattern}",
        f"- Controller/policy pressure: {controller_pattern}",
        "",
        "## Threshold Diagnostic",
        "",
        f"- Current proxy-threshold interpretation: {threshold_judgment}",
        f"- Step 3 readiness: {step3_readiness}",
        "",
        "Do not tune thresholds from this file alone. If the classification is all-safe, all-unsafe, or insensitive to gamma, Step 2B threshold calibration is needed before implementing a safety-aware selector/filter.",
    ]
    return "\n".join(lines) + "\n"


def render_retrospective_doc_markdown(
    *,
    manifest_entries: Sequence[SourceManifestEntry],
    gammas: Sequence[float],
) -> str:
    """Render the paper-side Step 2 documentation page."""

    compatible_sources = [entry for entry in manifest_entries if entry.compatible]
    skipped_sources = [entry for entry in manifest_entries if not entry.compatible]
    constraints = example_proxy_safety_constraints()
    constraint_lines = [
        (
            f"- {constraint.name}: `{constraint.metric_key}` "
            f"{'<=' if constraint.direction == UPPER_BOUND else '>='} "
            f"{_format_number(constraint.base_limit)}"
            f"{' ' + constraint.unit if constraint.unit else ''}; proxy={constraint.is_proxy}."
        )
        for constraint in constraints
    ]

    analyzed_lines = (
        [
            (
                f"- `{entry.path.name}`: {entry.row_count} rows; enabled constraints "
                f"{len(entry.enabled_constraints)}; unavailable "
                f"{_join_items(entry.unavailable_constraints) or 'none'}."
            )
            for entry in compatible_sources
        ]
        or ["- No compatible case-level source files were available."]
    )
    skipped_lines = (
        [
            f"- `{entry.path.name}`: {entry.skip_reason}."
            for entry in skipped_sources
        ]
        or ["- No candidate source files were skipped."]
    )

    lines = [
        "# Retrospective Safety Analysis",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "## Purpose",
        "",
        "Step 2 applies the Step 1 safety-factor evaluation infrastructure to existing result tables. The aim is to test whether the current proxy constraints have diagnostic value before any safety-aware selector, filter, or controller behavior is implemented.",
        "",
        "This is post-hoc retrospective analysis. It does not mean controller behavior was changed by safety factor.",
        "",
        "## Analyzed Source Files",
        "",
        *analyzed_lines,
        "",
        "## Skipped Source Files",
        "",
        *skipped_lines,
        "",
        "## Gamma Values",
        "",
        f"- {', '.join(_format_number(gamma) for gamma in gammas)}",
        "",
        "## Metrics and Constraints Used",
        "",
        "Constraints are enabled source by source only when the required metric column exists. Missing optional J/D effort or action-jump columns do not make a source unsafe; those constraints are marked unavailable.",
        "",
        *constraint_lines,
        "",
        "## What This Analysis Can Claim",
        "",
        "- It reports how existing result rows classify as safe or unsafe under the current Step 1 proxy constraints.",
        "- It reports how classification, violation rate, dominant constraints, and safety pressure change with gamma.",
        "- It compares retrospective safety pressure by source file, SCR, disturbance magnitude, and controller label when those columns exist.",
        "- It can indicate whether the current proxy thresholds look too loose, too strict, or diagnostically useful for the next step.",
        "",
        "## What This Analysis Cannot Claim",
        "",
        "- It does not implement a safety-aware controller, selector, or action filter.",
        "- It does not show that safety-factor-aware control has been achieved.",
        "- It does not modify Simulink, MATLAB model-building scripts, controller behavior, or existing result files.",
        "- It does not treat proxy limits as official grid-code limits, hardware limits, or formal safety guarantees.",
        "",
        "## Main Limitations",
        "",
        "- The analysis is limited to metrics already present in existing CSV result tables.",
        "- Source files with too few core safety metrics are skipped instead of being forced into misleading all-unsafe classifications.",
        "- Aggregate summaries may include overlapping result campaigns or derived tables; use source-by-source summaries and the manifest for provenance before making detailed claims.",
        "- Action-effort constraints use available J/D columns such as `J`, `D`, `final_J`, `final_D`, `best_J`, or `best_D`; they do not reconstruct unreported segment-wise maxima.",
        "- `delta_J_abs` and `delta_D_abs` constraints are enabled only when explicit action-jump columns exist.",
        "- The normalized violation severity is a diagnostic scale from Step 1, not a calibrated physical risk measure.",
        "",
        "## Interpretation Guidance for Step 3",
        "",
        "Step 3 should proceed only if Step 2 shows that the proxy constraints produce nontrivial, gamma-sensitive classifications without collapsing into all-safe or all-unsafe behavior. If the thresholds are insensitive, too loose, or too strict, a Step 2B threshold-calibration pass is needed before implementing any safety-aware selector/filter.",
    ]
    return "\n".join(lines) + "\n"


def threshold_diagnostic_judgment(
    evaluated_case_rows: Sequence[Mapping[str, Any]],
    *,
    gamma_changed: bool,
) -> Tuple[str, str]:
    """Classify proxy threshold usefulness from observed classifications."""

    if not evaluated_case_rows:
        return (
            "not assessable because no compatible case-level sources were evaluated",
            "not ready; first fix source compatibility or analysis inputs",
        )
    safe_count = sum(
        1 for row in evaluated_case_rows if _as_bool(row.get("overall_safe"))
    )
    total = len(evaluated_case_rows)
    if safe_count == total:
        return (
            "too loose for Step 3 because every evaluated case is safe at every gamma",
            "not ready; Step 2B threshold calibration is needed",
        )
    if safe_count == 0:
        return (
            "too strict for Step 3 because every evaluated case is unsafe at every gamma",
            "not ready; Step 2B threshold calibration is needed",
        )
    if gamma_changed:
        return (
            "diagnostically useful: classifications are nontrivial and gamma-sensitive",
            "ready to proceed to Step 3, with proxy-limit caveats kept explicit",
        )
    return (
        "partly useful but gamma-insensitive: it separates cases but does not yet test safety-factor effects well",
        "not ready; Step 2B threshold calibration is recommended",
    )


def classification_changes_with_gamma(
    evaluated_case_rows: Sequence[Mapping[str, Any]],
) -> bool:
    """Return True when the same source row changes safe/unsafe across gamma."""

    by_case: Dict[Tuple[Any, Any], set[bool]] = defaultdict(set)
    for row in evaluated_case_rows:
        key = (row.get("source_file"), row.get("source_row_id"))
        by_case[key].add(_as_bool(row.get("overall_safe")))
    return any(len(values) > 1 for values in by_case.values())


def constraint_violation_counts(
    constraint_detail_rows: Sequence[Mapping[str, Any]],
) -> Counter[str]:
    """Count unsafe enabled constraint-detail rows by constraint name."""

    counter: Counter[str] = Counter()
    for row in constraint_detail_rows:
        if not _as_bool(row.get("enabled")):
            continue
        if _as_bool(row.get("safe")):
            continue
        name = str(row.get("constraint_name") or "").strip()
        if name:
            counter[name] += 1
    return counter


def gamma_summary_lines(
    evaluated_case_rows: Sequence[Mapping[str, Any]],
    gammas: Sequence[float],
) -> List[str]:
    """Render compact aggregate safe ratios for each gamma."""

    if not evaluated_case_rows:
        return ["- No evaluated cases were available for gamma-level summaries."]
    rows = summarize_case_rows(evaluated_case_rows, ("gamma",))
    by_gamma = {_parse_optional_float(row.get("gamma")): row for row in rows}
    output: List[str] = []
    for gamma in gammas:
        row = by_gamma.get(float(gamma))
        if not row:
            continue
        output.append(
            "- gamma="
            f"{_format_number(gamma)}: safe_case_ratio="
            f"{_format_number(row.get('safe_case_ratio'))}, violation_rate="
            f"{_format_number(row.get('violation_rate'))}, evaluated_cases="
            f"{row.get('evaluated_case_count')}."
        )
    return output


def condition_pressure_statement(
    summary_rows: Sequence[Mapping[str, Any]],
    *,
    condition_column: str,
    weak_or_high_label: str,
) -> str:
    """Summarize violation-rate concentration by numeric condition."""

    if not summary_rows:
        return f"not assessed because `{condition_column}` was unavailable."
    grouped: Dict[float, List[float]] = defaultdict(list)
    for row in summary_rows:
        condition = _parse_optional_float(row.get(condition_column))
        rate = _parse_optional_float(row.get("violation_rate"))
        if condition is None or rate is None:
            continue
        grouped[condition].append(rate)
    if not grouped:
        return f"not assessed because `{condition_column}` values were nonnumeric."
    averaged = {
        key: sum(values) / len(values)
        for key, values in grouped.items()
        if values
    }
    if not averaged:
        return f"not assessed because `{condition_column}` had no valid groups."
    max_key = max(averaged, key=lambda key: (averaged[key], -key))
    min_key = min(averaged, key=lambda key: (averaged[key], key))
    low_key = min(averaged)
    high_key = max(averaged)
    concentration = "yes" if max_key == low_key else "no clear concentration"
    if "highest" in weak_or_high_label:
        concentration = "yes" if max_key == high_key else "no clear concentration"
    return (
        f"{concentration}; highest mean violation_rate at {condition_column}="
        f"{_format_number(max_key)} ({_format_number(averaged[max_key])}), "
        f"lowest at {condition_column}={_format_number(min_key)} "
        f"({_format_number(averaged[min_key])})."
    )


def controller_pressure_statement(
    summary_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Summarize controller/policy safety pressure when labels exist."""

    if not summary_rows:
        return "not assessed because controller/policy labels were unavailable."
    grouped: Dict[str, List[float]] = defaultdict(list)
    for row in summary_rows:
        controller = str(row.get("controller_type") or "").strip()
        rate = _parse_optional_float(row.get("violation_rate"))
        if controller and rate is not None:
            grouped[controller].append(rate)
    if not grouped:
        return "not assessed because controller/policy labels were blank."
    averaged = {
        key: sum(values) / len(values)
        for key, values in grouped.items()
        if values
    }
    safest = min(averaged, key=lambda key: (averaged[key], key))
    least_safe = max(averaged, key=lambda key: (averaged[key], key))
    return (
        f"lowest mean violation_rate for `{safest}` "
        f"({_format_number(averaged[safest])}); highest for `{least_safe}` "
        f"({_format_number(averaged[least_safe])})."
    )


def read_csv_rows(path: Path | str) -> Tuple[List[Dict[str, str]], List[str]]:
    """Read a CSV as dictionaries with utf-8-sig handling."""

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


def _summary_metrics(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    count = len(rows)
    safe_count = sum(1 for row in rows if _as_bool(row.get("overall_safe")))
    violation_counts = [
        _parse_optional_float(row.get("violation_count")) or 0.0 for row in rows
    ]
    severities = [
        _parse_optional_float(row.get("total_violation_severity"))
        for row in rows
    ]
    finite_or_inf_severities = [
        value for value in severities if value is not None
    ]
    enabled_counts = [
        _parse_optional_float(row.get("enabled_constraint_count")) or 0.0
        for row in rows
    ]
    worst_counter: Counter[str] = Counter(
        str(row.get("worst_violation_name") or "").strip()
        for row in rows
        if str(row.get("worst_violation_name") or "").strip()
    )
    safe_ratio = safe_count / count if count else math.nan
    violation_rate = 1.0 - safe_ratio if count else math.nan
    row = {
        "evaluated_case_count": count,
        "safe_case_count": safe_count,
        "safe_case_ratio": safe_ratio,
        "violation_rate": violation_rate,
        "mean_violation_count": _mean(violation_counts),
        "mean_total_violation_severity": _mean(finite_or_inf_severities),
        "max_total_violation_severity": (
            max(finite_or_inf_severities) if finite_or_inf_severities else math.nan
        ),
        "most_common_worst_violation": _most_common(worst_counter),
        "mean_enabled_constraint_count": _mean(enabled_counts),
    }
    return _ordered(row, SUMMARY_METRIC_COLUMNS)


def _normalize_column_name(value: Any) -> str:
    text = str(value or "").strip().lower()
    return "".join(ch for ch in text if ch.isalnum())


def _mapped_value(
    row: Mapping[str, Any],
    mapping: Mapping[str, str],
    key: str,
) -> Any:
    column = mapping.get(key)
    if column is None:
        return ""
    return row.get(column, "")


def _mapping_text(mapping: Mapping[str, str]) -> str:
    return "|".join(f"{key}:{value}" for key, value in sorted(mapping.items()))


def _join_items(values: Iterable[Any]) -> str:
    return "|".join(str(value) for value in values if str(value) != "")


def _display_path(path: Path | str) -> str:
    path_obj = Path(path)
    try:
        return path_obj.resolve().relative_to(REPO_DIR.resolve()).as_posix()
    except ValueError:
        return path_obj.as_posix()


def _ordered(row: Mapping[str, Any], columns: Sequence[str]) -> Dict[str, Any]:
    return {column: row.get(column, "") for column in columns}


def _sort_key(values: Tuple[Any, ...]) -> Tuple[Any, ...]:
    output: List[Any] = []
    for value in values:
        parsed = _parse_optional_float(value)
        output.append((0, parsed) if parsed is not None else (1, str(value)))
    return tuple(output)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _blank(value: Any) -> bool:
    return value is None or str(value).strip() == ""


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


def _mean(values: Sequence[float]) -> float:
    if not values:
        return math.nan
    if any(math.isinf(value) for value in values):
        return math.inf
    return sum(values) / len(values)


def _most_common(counter: Counter[str]) -> str:
    if not counter:
        return ""
    return sorted(counter.items(), key=lambda item: (-item[1], item[0]))[0][0]


def _format_counter(counter: Counter[str], limit: int = 4) -> str:
    if not counter:
        return "none observed"
    items = sorted(counter.items(), key=lambda item: (-item[1], item[0]))[:limit]
    return ", ".join(f"{name} ({count})" for name, count in items)


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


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


__all__ = [
    "COLUMN_ALIASES",
    "CONSTRAINT_DETAIL_COLUMNS",
    "CORE_METRIC_KEYS",
    "DEFAULT_GAMMAS",
    "DEFAULT_MIN_CORE_METRIC_COUNT",
    "EVALUATED_CASE_COLUMNS",
    "RetrospectiveSafetyAnalysisConfig",
    "RetrospectiveSafetyAnalysisResult",
    "SOURCE_MANIFEST_COLUMNS",
    "SUMMARY_BY_CONTROLLER_GAMMA_COLUMNS",
    "SUMMARY_BY_DISTURBANCE_GAMMA_COLUMNS",
    "SUMMARY_BY_SCR_GAMMA_COLUMNS",
    "SUMMARY_BY_SOURCE_GAMMA_COLUMNS",
    "SourceManifestEntry",
    "classification_changes_with_gamma",
    "constraint_violation_counts",
    "discover_candidate_result_files",
    "discover_candidate_sources",
    "evaluate_compatible_sources",
    "inspect_candidate_source",
    "map_safety_columns",
    "manifest_entry_row",
    "observations_from_row",
    "read_csv_rows",
    "render_key_findings_markdown",
    "render_retrospective_doc_markdown",
    "run_retrospective_safety_analysis",
    "select_constraints_for_source",
    "summarize_case_rows",
    "threshold_diagnostic_judgment",
    "write_csv",
]
