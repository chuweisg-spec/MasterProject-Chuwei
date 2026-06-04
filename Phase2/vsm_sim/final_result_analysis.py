"""Step 17 final result analysis, figures, and interpretation.

This module is deliberately offline. It reads existing Step 16/16E CSV and raw
JSON artifacts, writes final summary tables, creates matplotlib figures, and
renders a thesis-ready interpretation. It does not start MATLAB, modify the VSM
equations, or add new controllers.
"""

from __future__ import annotations

import csv
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from .closed_loop_policy_refinement import OBJECTIVE_WEIGHT_PRESETS


PROJECT_DIR = Path(__file__).resolve().parents[1]
SUMMARY_DIR = PROJECT_DIR / "results" / "summary"
DEFAULT_FIGURES_DIR = PROJECT_DIR / "results" / "figures"

DEFAULT_CLOSED_LOOP_CAMPAIGN_SUMMARY_CSV = (
    SUMMARY_DIR / "closed_loop_campaign_summary.csv"
)
DEFAULT_CLOSED_LOOP_POLICY_COMPARISON_CSV = (
    SUMMARY_DIR / "closed_loop_policy_comparison.csv"
)
DEFAULT_REFINED_CAMPAIGN_SUMMARY_CSV = (
    SUMMARY_DIR / "closed_loop_refined_policy_campaign_summary.csv"
)
DEFAULT_CLOSED_LOOP_CAMPAIGN_ACTION_LOG_CSV = (
    SUMMARY_DIR / "closed_loop_campaign_action_log.csv"
)
DEFAULT_REFINED_CAMPAIGN_ACTION_LOG_CSV = (
    SUMMARY_DIR / "closed_loop_refined_policy_action_log.csv"
)
DEFAULT_REFINED_POLICY_COMPARISON_CSV = (
    SUMMARY_DIR / "closed_loop_refined_policy_comparison.csv"
)
DEFAULT_OBJECTIVE_SENSITIVITY_CSV = (
    SUMMARY_DIR / "closed_loop_objective_sensitivity.csv"
)
DEFAULT_D_BOUNDARY_SUMMARY_CSV = SUMMARY_DIR / "d_boundary_check_summary.csv"
DEFAULT_D_BOUNDARY_BEST_CSV = SUMMARY_DIR / "d_boundary_check_best_params.csv"
DEFAULT_POLICY_TRANSFER_DIAGNOSTICS_CSV = (
    SUMMARY_DIR / "policy_transfer_diagnostics.csv"
)
DEFAULT_POLICY_REFINEMENT_FINDINGS_MD = (
    SUMMARY_DIR / "closed_loop_policy_refinement_key_findings.md"
)

DEFAULT_FINAL_CONTROLLER_TABLE_CSV = (
    SUMMARY_DIR / "final_controller_comparison_table.csv"
)
DEFAULT_FINAL_OBJECTIVE_TABLE_CSV = (
    SUMMARY_DIR / "final_objective_sensitivity_table.csv"
)
DEFAULT_FINAL_D_BOUNDARY_TABLE_CSV = SUMMARY_DIR / "final_d_boundary_table.csv"
DEFAULT_FINAL_CAMPAIGN_INTEGRITY_TABLE_CSV = (
    SUMMARY_DIR / "final_campaign_integrity_table.csv"
)
DEFAULT_FINAL_SCENARIO_WINNER_TABLE_CSV = (
    SUMMARY_DIR / "final_scenario_winner_table.csv"
)
DEFAULT_FINAL_OBJECTIVE_DEFINITION_TABLE_CSV = (
    SUMMARY_DIR / "final_objective_definition_table.csv"
)
DEFAULT_FINAL_KEY_FINDINGS_MD = SUMMARY_DIR / "final_key_findings.md"
DEFAULT_CLOSED_LOOP_CAMPAIGN_RAW_DIR = (
    PROJECT_DIR / "results" / "raw" / "closed_loop_campaign"
)
DEFAULT_REFINED_CAMPAIGN_RAW_DIR = (
    PROJECT_DIR / "results" / "raw" / "closed_loop_refined_policy_campaign"
)
BASELINE_NEAR_OPTIMAL_ABSOLUTE_THRESHOLD = 0.01
BASELINE_NEAR_OPTIMAL_RELATIVE_THRESHOLD = 0.05
DEFAULT_IMPROVEMENT_TOLERANCE = 1e-12

METRIC_SPECS = (
    (
        "rocof",
        "RoCoF",
        "delta_rocof_abs_max_vs_fixed",
        "rocof_abs_max_improved_vs_fixed",
    ),
    (
        "nadir",
        "Nadir deviation",
        "delta_nadir_deviation_vs_fixed",
        "nadir_deviation_improved_vs_fixed",
    ),
    (
        "settling",
        "Settling time",
        "delta_settling_time_freq_vs_fixed",
        "settling_time_freq_improved_vs_fixed",
    ),
    (
        "voltage",
        "Voltage deviation",
        "delta_max_voltage_dev_vs_fixed",
        "max_voltage_dev_improved_vs_fixed",
    ),
)

FINAL_CONTROLLER_COMPARISON_COLUMNS = (
    "controller_label",
    "controller_type",
    "source",
    "comparison_basis",
    "cases_total",
    "success_cases",
    "rocof_improved_count",
    "nadir_improved_count",
    "settling_improved_count",
    "voltage_improved_count",
    "rocof_worsened_count",
    "rocof_unchanged_count",
    "nadir_worsened_count",
    "nadir_unchanged_count",
    "settling_worsened_count",
    "settling_unchanged_count",
    "voltage_worsened_count",
    "voltage_unchanged_count",
    "all_metrics_improved_count",
    "any_metric_worse_count",
    "mean_delta_rocof_abs_max_vs_fixed",
    "mean_delta_nadir_deviation_vs_fixed",
    "mean_delta_settling_time_freq_vs_fixed",
    "mean_delta_max_voltage_dev_vs_fixed",
    "notes",
)

D_BUCKETS = (
    (0.5, "best_D_0p5_count"),
    (1.0, "best_D_1_count"),
    (2.0, "best_D_2_count"),
    (4.0, "best_D_4_count"),
    (6.0, "best_D_6_count"),
    (8.0, "best_D_8_count"),
)

FINAL_OBJECTIVE_SENSITIVITY_COLUMNS = (
    "weight_preset",
    "cases_total",
    "baseline_near_optimal_cases",
    "baseline_near_optimal_fraction",
    "best_D_0p5_count",
    "best_D_1_count",
    "best_D_2_count",
    "best_D_4_count",
    "best_D_6_count",
    "best_D_8_count",
    "best_D_other_count",
    "dominant_best_D",
    "interpretation",
)

FINAL_OBJECTIVE_DEFINITION_COLUMNS = (
    "weight_preset",
    "w_rocof",
    "w_nadir",
    "w_settling",
    "w_voltage",
    "w_J",
    "w_D",
    "baseline_near_optimal_absolute_threshold",
    "baseline_near_optimal_relative_threshold",
)

FINAL_CAMPAIGN_INTEGRITY_COLUMNS = (
    "source",
    "summary_rows",
    "success_rows",
    "action_rows",
    "expected_action_rows_from_summary",
    "per_case_action_log_files",
    "expected_per_case_action_log_files",
    "integrity_status",
    "integrity_message",
)

FINAL_SCENARIO_WINNER_COLUMNS = (
    "SCR",
    "disturbance_mag",
    "best_controller_by_rocof",
    "best_rocof_abs_max",
    "best_controller_by_nadir_deviation",
    "best_nadir_deviation",
    "best_controller_by_settling_time_freq",
    "best_settling_time_freq",
    "best_controller_by_max_voltage_dev",
    "best_max_voltage_dev",
)

SCENARIO_CONTROLLER_LABELS = {
    "fixed": "fixed",
    "gain_scheduled": "one_shot_gain_scheduled",
    "ai": "ai_surrogate",
    "closed_loop_gain_scheduled": (
        "closed_loop_derived_gain_scheduled_not_independent_generalization"
    ),
}

D_BOUNDARY_D_VALUES = (4.0, 6.0, 8.0)

FINAL_D_BOUNDARY_COLUMNS = (
    "SCR",
    "disturbance_mag",
    "best_J",
    "best_D",
    "best_score",
    "best_D_is_upper_tested_boundary",
    "score_at_D4",
    "score_at_D6",
    "score_at_D8",
    "rocof_at_D4",
    "rocof_at_D6",
    "rocof_at_D8",
    "interpretation",
)

REPRESENTATIVE_CASES = ((2.0, 0.05), (10.0, 0.10))


@dataclass(frozen=True)
class FinalResultAnalysisConfig:
    """Paths for the offline final analysis."""

    closed_loop_campaign_summary_csv: Path | str = DEFAULT_CLOSED_LOOP_CAMPAIGN_SUMMARY_CSV
    closed_loop_policy_comparison_csv: Path | str = (
        DEFAULT_CLOSED_LOOP_POLICY_COMPARISON_CSV
    )
    refined_campaign_summary_csv: Path | str = DEFAULT_REFINED_CAMPAIGN_SUMMARY_CSV
    closed_loop_campaign_action_log_csv: Path | str = (
        DEFAULT_CLOSED_LOOP_CAMPAIGN_ACTION_LOG_CSV
    )
    refined_campaign_action_log_csv: Path | str = DEFAULT_REFINED_CAMPAIGN_ACTION_LOG_CSV
    refined_policy_comparison_csv: Path | str = DEFAULT_REFINED_POLICY_COMPARISON_CSV
    objective_sensitivity_csv: Path | str = DEFAULT_OBJECTIVE_SENSITIVITY_CSV
    d_boundary_summary_csv: Path | str = DEFAULT_D_BOUNDARY_SUMMARY_CSV
    d_boundary_best_csv: Path | str = DEFAULT_D_BOUNDARY_BEST_CSV
    policy_transfer_diagnostics_csv: Path | str = (
        DEFAULT_POLICY_TRANSFER_DIAGNOSTICS_CSV
    )
    policy_refinement_findings_md: Path | str = DEFAULT_POLICY_REFINEMENT_FINDINGS_MD
    final_controller_table_csv: Path | str = DEFAULT_FINAL_CONTROLLER_TABLE_CSV
    final_objective_table_csv: Path | str = DEFAULT_FINAL_OBJECTIVE_TABLE_CSV
    final_d_boundary_table_csv: Path | str = DEFAULT_FINAL_D_BOUNDARY_TABLE_CSV
    final_campaign_integrity_table_csv: Path | str = (
        DEFAULT_FINAL_CAMPAIGN_INTEGRITY_TABLE_CSV
    )
    final_scenario_winner_table_csv: Path | str = DEFAULT_FINAL_SCENARIO_WINNER_TABLE_CSV
    final_objective_definition_table_csv: Path | str = (
        DEFAULT_FINAL_OBJECTIVE_DEFINITION_TABLE_CSV
    )
    final_key_findings_md: Path | str = DEFAULT_FINAL_KEY_FINDINGS_MD
    figures_dir: Path | str = DEFAULT_FIGURES_DIR
    closed_loop_campaign_raw_dir: Path | str = DEFAULT_CLOSED_LOOP_CAMPAIGN_RAW_DIR
    refined_campaign_raw_dir: Path | str = DEFAULT_REFINED_CAMPAIGN_RAW_DIR
    project_dir: Path | str = PROJECT_DIR


@dataclass(frozen=True)
class FinalResultAnalysisResult:
    """Output paths and compact in-memory rows from Step 17."""

    controller_rows: List[Dict[str, Any]]
    objective_rows: List[Dict[str, Any]]
    d_boundary_rows: List[Dict[str, Any]]
    campaign_integrity_rows: List[Dict[str, Any]]
    scenario_winner_rows: List[Dict[str, Any]]
    objective_definition_rows: List[Dict[str, Any]]
    key_findings_markdown: str
    figure_paths: List[Path]
    warning_messages: List[str]


def run_final_result_analysis(
    config: FinalResultAnalysisConfig = FinalResultAnalysisConfig(),
) -> FinalResultAnalysisResult:
    """Generate final Step 17 CSVs, figures, and Markdown from existing artifacts."""
    original_summary_rows, _ = read_csv_rows(config.closed_loop_campaign_summary_csv)
    original_comparison_rows, _ = read_csv_rows(
        config.closed_loop_policy_comparison_csv
    )
    refined_summary_rows, _ = read_csv_rows(config.refined_campaign_summary_csv)
    original_action_rows, _ = read_csv_rows(config.closed_loop_campaign_action_log_csv)
    refined_action_rows, _ = read_csv_rows(config.refined_campaign_action_log_csv)
    refined_comparison_rows, _ = read_csv_rows(config.refined_policy_comparison_csv)
    objective_sensitivity_rows, _ = read_csv_rows(config.objective_sensitivity_csv)
    d_boundary_summary_rows, _ = read_csv_rows(config.d_boundary_summary_csv)
    d_boundary_best_rows, _ = read_csv_rows(config.d_boundary_best_csv)
    transfer_rows, _ = read_csv_rows(config.policy_transfer_diagnostics_csv)
    prior_findings = read_optional_text(config.policy_refinement_findings_md)

    controller_rows = compute_controller_comparison_table(
        original_comparison_rows=original_comparison_rows,
        refined_comparison_rows=refined_comparison_rows,
    )
    objective_rows = summarize_objective_sensitivity(objective_sensitivity_rows)
    d_boundary_rows = summarize_d_boundary(
        summary_rows=d_boundary_summary_rows,
        best_rows=d_boundary_best_rows,
    )
    campaign_integrity_rows = compute_campaign_integrity_table(
        original_summary_rows=original_summary_rows,
        original_action_rows=original_action_rows,
        original_raw_dir=config.closed_loop_campaign_raw_dir,
        refined_summary_rows=refined_summary_rows,
        refined_action_rows=refined_action_rows,
        refined_raw_dir=config.refined_campaign_raw_dir,
        project_dir=config.project_dir,
    )
    scenario_winner_rows = compute_scenario_winner_table(
        original_comparison_rows=original_comparison_rows,
        refined_comparison_rows=refined_comparison_rows,
    )
    objective_definition_rows = compute_objective_definition_table()

    write_controller_comparison_csv(
        config.final_controller_table_csv,
        controller_rows,
    )
    write_objective_sensitivity_table_csv(
        config.final_objective_table_csv,
        objective_rows,
    )
    write_d_boundary_table_csv(config.final_d_boundary_table_csv, d_boundary_rows)
    write_campaign_integrity_table_csv(
        config.final_campaign_integrity_table_csv,
        campaign_integrity_rows,
    )
    write_scenario_winner_table_csv(
        config.final_scenario_winner_table_csv,
        scenario_winner_rows,
    )
    write_objective_definition_table_csv(
        config.final_objective_definition_table_csv,
        objective_definition_rows,
    )

    warning_messages: List[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        figure_paths = generate_final_figures(
            controller_rows=controller_rows,
            original_comparison_rows=original_comparison_rows,
            refined_comparison_rows=refined_comparison_rows,
            objective_sensitivity_rows=objective_sensitivity_rows,
            objective_summary_rows=objective_rows,
            d_boundary_summary_rows=d_boundary_summary_rows,
            refined_campaign_summary_rows=refined_summary_rows,
            figures_dir=config.figures_dir,
            project_dir=config.project_dir,
        )
        warning_messages = [str(item.message) for item in caught]

    key_findings = render_final_key_findings(
        controller_rows=controller_rows,
        objective_rows=objective_rows,
        d_boundary_rows=d_boundary_rows,
        transfer_rows=transfer_rows,
        original_campaign_summary_rows=original_summary_rows,
        refined_campaign_summary_rows=refined_summary_rows,
        campaign_integrity_rows=campaign_integrity_rows,
        objective_definition_rows=objective_definition_rows,
        prior_refinement_findings=prior_findings,
    )
    final_md_path = Path(config.final_key_findings_md)
    final_md_path.parent.mkdir(parents=True, exist_ok=True)
    final_md_path.write_text(key_findings, encoding="utf-8")

    return FinalResultAnalysisResult(
        controller_rows=controller_rows,
        objective_rows=objective_rows,
        d_boundary_rows=d_boundary_rows,
        campaign_integrity_rows=campaign_integrity_rows,
        scenario_winner_rows=scenario_winner_rows,
        objective_definition_rows=objective_definition_rows,
        key_findings_markdown=key_findings,
        figure_paths=figure_paths,
        warning_messages=warning_messages,
    )


def compute_controller_comparison_table(
    *,
    original_comparison_rows: Sequence[Mapping[str, Any]],
    refined_comparison_rows: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Summarize one-shot, AI, and closed-loop-derived policies vs fixed."""
    specs = (
        (
            "one_shot_gain_scheduled",
            "gain_scheduled",
            "original_closed_loop_campaign",
            original_comparison_rows,
            "Original one-shot gain schedule evaluated in the closed-loop campaign.",
        ),
        (
            "ai_surrogate",
            "ai",
            "original_closed_loop_campaign",
            original_comparison_rows,
            "AI score-surrogate policy; no superiority claim is inferred from mixed or equal deltas.",
        ),
        (
            "closed_loop_derived_gain_scheduled",
            "closed_loop_gain_scheduled",
            "refined_closed_loop_campaign",
            refined_comparison_rows,
            "Schedule derived from the closed-loop sweep; this is not independent generalization.",
        ),
    )

    output_rows: List[Dict[str, Any]] = []
    for label, controller_type, source, rows, notes in specs:
        controller_rows = [
            row
            for row in rows
            if _clean_string(row.get("controller_type")) == controller_type
        ]
        counts = count_improvements_vs_fixed(controller_rows)
        mean_deltas = {
            column: _mean_optional(
                _parse_optional_float(row.get(column))
                for row in controller_rows
                if _is_success(row)
            )
            for _, _, column, _ in METRIC_SPECS
        }
        row = {
            "controller_label": label,
            "controller_type": controller_type,
            "source": source,
            "comparison_basis": "candidate minus fixed; lower metric values are better",
            **counts,
            "mean_delta_rocof_abs_max_vs_fixed": _csv_float(
                mean_deltas["delta_rocof_abs_max_vs_fixed"]
            ),
            "mean_delta_nadir_deviation_vs_fixed": _csv_float(
                mean_deltas["delta_nadir_deviation_vs_fixed"]
            ),
            "mean_delta_settling_time_freq_vs_fixed": _csv_float(
                mean_deltas["delta_settling_time_freq_vs_fixed"]
            ),
            "mean_delta_max_voltage_dev_vs_fixed": _csv_float(
                mean_deltas["delta_max_voltage_dev_vs_fixed"]
            ),
            "notes": notes,
        }
        output_rows.append(_ordered(row, FINAL_CONTROLLER_COMPARISON_COLUMNS))
    return output_rows


def count_improvements_vs_fixed(
    rows: Sequence[Mapping[str, Any]],
    *,
    tolerance: float = DEFAULT_IMPROVEMENT_TOLERANCE,
) -> Dict[str, int]:
    """Count lower-is-better metric outcomes against the fixed baseline."""
    success_rows = [row for row in rows if _is_success(row)]
    counts: Dict[str, int] = {
        "cases_total": len(rows),
        "success_cases": len(success_rows),
        "rocof_improved_count": 0,
        "nadir_improved_count": 0,
        "settling_improved_count": 0,
        "voltage_improved_count": 0,
        "rocof_worsened_count": 0,
        "rocof_unchanged_count": 0,
        "nadir_worsened_count": 0,
        "nadir_unchanged_count": 0,
        "settling_worsened_count": 0,
        "settling_unchanged_count": 0,
        "voltage_worsened_count": 0,
        "voltage_unchanged_count": 0,
        "all_metrics_improved_count": 0,
        "any_metric_worse_count": 0,
    }

    for row in success_rows:
        improved_flags: List[bool] = []
        worse_flags: List[bool] = []
        for metric_key, _, delta_column, improved_column in METRIC_SPECS:
            delta = _parse_optional_float(row.get(delta_column))
            improved = _truthy(row.get(improved_column))
            worsened = False
            unchanged = False
            if delta is not None:
                improved = delta < -float(tolerance)
                worsened = delta > float(tolerance)
                unchanged = abs(delta) <= float(tolerance)
                worse_flags.append(worsened)
            improved_flags.append(improved)
            if improved:
                counts[f"{metric_key}_improved_count"] += 1
            if worsened:
                counts[f"{metric_key}_worsened_count"] += 1
            if unchanged:
                counts[f"{metric_key}_unchanged_count"] += 1
        if improved_flags and all(improved_flags):
            counts["all_metrics_improved_count"] += 1
        if any(worse_flags):
            counts["any_metric_worse_count"] += 1
    return counts


def summarize_objective_sensitivity(
    rows: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Summarize objective-weight sensitivity by preset."""
    grouped = _group_by_ordered(rows, lambda row: _clean_string(row.get("weight_preset")))
    output_rows: List[Dict[str, Any]] = []
    for preset, preset_rows in grouped:
        if not preset:
            continue
        d_counts = {column: 0 for _, column in D_BUCKETS}
        other_count = 0
        d_value_counts: Dict[float, int] = {}
        for row in preset_rows:
            best_d = _parse_optional_float(row.get("best_D"))
            bucket_column = _d_bucket_column(best_d)
            if bucket_column is None:
                other_count += 1
            else:
                d_counts[bucket_column] += 1
            if best_d is not None:
                rounded_d = round(best_d, 12)
                d_value_counts[rounded_d] = d_value_counts.get(rounded_d, 0) + 1

        cases_total = len(preset_rows)
        baseline_near = sum(
            1 for row in preset_rows if _truthy(row.get("baseline_near_optimal_flag"))
        )
        dominant_best_d = _dominant_float_value(d_value_counts)
        row = {
            "weight_preset": preset,
            "cases_total": cases_total,
            "baseline_near_optimal_cases": baseline_near,
            "baseline_near_optimal_fraction": _csv_float(
                None if cases_total == 0 else baseline_near / cases_total
            ),
            **d_counts,
            "best_D_other_count": other_count,
            "dominant_best_D": _csv_float(dominant_best_d),
            "interpretation": _objective_interpretation(
                preset=preset,
                cases_total=cases_total,
                baseline_near=baseline_near,
                dominant_best_d=dominant_best_d,
            ),
        }
        output_rows.append(_ordered(row, FINAL_OBJECTIVE_SENSITIVITY_COLUMNS))
    return output_rows


def summarize_d_boundary(
    *,
    summary_rows: Sequence[Mapping[str, Any]],
    best_rows: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Summarize the focused D-boundary check by SCR/disturbance group."""
    summary_by_group: Dict[Tuple[float, float], List[Mapping[str, Any]]] = {}
    for row in summary_rows:
        if not _is_success(row):
            continue
        key = _scr_disturbance_key(row)
        if key is not None:
            summary_by_group.setdefault(key, []).append(row)

    best_by_group: Dict[Tuple[float, float], Mapping[str, Any]] = {}
    for row in best_rows:
        key = _scr_disturbance_key(row)
        if key is not None:
            best_by_group[key] = row

    all_groups = sorted(set(summary_by_group) | set(best_by_group))
    output_rows: List[Dict[str, Any]] = []
    for key in all_groups:
        group_rows = summary_by_group.get(key, [])
        best = best_by_group.get(key, {})
        best_d = _parse_optional_float(best.get("best_D"))
        observed_d_values = sorted(
            {
                parsed
                for parsed in (_parse_optional_float(row.get("D")) for row in group_rows)
                if parsed is not None
            }
        )
        max_observed_d = observed_d_values[-1] if observed_d_values else None
        upper_boundary = (
            best_d is not None
            and max_observed_d is not None
            and math.isclose(best_d, max_observed_d, rel_tol=0.0, abs_tol=1e-9)
        )
        min_score_by_d = _min_metric_by_d(group_rows, "score")
        min_rocof_by_d = _min_metric_by_d(group_rows, "rocof_abs_max")
        row = {
            "SCR": key[0],
            "disturbance_mag": key[1],
            "best_J": _csv_float(best.get("best_J")),
            "best_D": _csv_float(best_d),
            "best_score": _csv_float(best.get("best_score")),
            "best_D_is_upper_tested_boundary": upper_boundary,
            "score_at_D4": _csv_float(min_score_by_d.get(4.0)),
            "score_at_D6": _csv_float(min_score_by_d.get(6.0)),
            "score_at_D8": _csv_float(min_score_by_d.get(8.0)),
            "rocof_at_D4": _csv_float(min_rocof_by_d.get(4.0)),
            "rocof_at_D6": _csv_float(min_rocof_by_d.get(6.0)),
            "rocof_at_D8": _csv_float(min_rocof_by_d.get(8.0)),
            "interpretation": _d_boundary_interpretation(upper_boundary),
        }
        output_rows.append(_ordered(row, FINAL_D_BOUNDARY_COLUMNS))
    return output_rows


def compute_campaign_integrity_table(
    *,
    original_summary_rows: Sequence[Mapping[str, Any]],
    original_action_rows: Sequence[Mapping[str, Any]],
    original_raw_dir: Path | str,
    refined_summary_rows: Sequence[Mapping[str, Any]],
    refined_action_rows: Sequence[Mapping[str, Any]],
    refined_raw_dir: Path | str,
    project_dir: Path | str = PROJECT_DIR,
) -> List[Dict[str, Any]]:
    """Check aggregate and per-case action logs against campaign summaries."""
    return [
        _campaign_integrity_row(
            source="original_closed_loop_campaign",
            summary_rows=original_summary_rows,
            action_rows=original_action_rows,
            raw_dir=original_raw_dir,
            project_dir=project_dir,
        ),
        _campaign_integrity_row(
            source="refined_closed_loop_campaign",
            summary_rows=refined_summary_rows,
            action_rows=refined_action_rows,
            raw_dir=refined_raw_dir,
            project_dir=project_dir,
        ),
    ]


def compute_scenario_winner_table(
    *,
    original_comparison_rows: Sequence[Mapping[str, Any]],
    refined_comparison_rows: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Pick the lower-is-better winner for each scenario and metric."""
    candidate_by_key: Dict[Tuple[float, float], Dict[str, Dict[str, float]]] = {}
    _add_scenario_candidates(
        candidate_by_key,
        original_comparison_rows,
        include_controller_types=("gain_scheduled", "ai"),
    )
    _add_scenario_candidates(
        candidate_by_key,
        refined_comparison_rows,
        include_controller_types=("closed_loop_gain_scheduled",),
    )

    output_rows: List[Dict[str, Any]] = []
    for key in sorted(candidate_by_key):
        candidates = candidate_by_key[key]
        rocof_winner = _best_scenario_candidate(candidates, "rocof_abs_max")
        nadir_winner = _best_scenario_candidate(candidates, "nadir_deviation")
        settling_winner = _best_scenario_candidate(candidates, "settling_time_freq")
        voltage_winner = _best_scenario_candidate(candidates, "max_voltage_dev")
        row = {
            "SCR": key[0],
            "disturbance_mag": key[1],
            "best_controller_by_rocof": rocof_winner[0],
            "best_rocof_abs_max": _csv_float(rocof_winner[1]),
            "best_controller_by_nadir_deviation": nadir_winner[0],
            "best_nadir_deviation": _csv_float(nadir_winner[1]),
            "best_controller_by_settling_time_freq": settling_winner[0],
            "best_settling_time_freq": _csv_float(settling_winner[1]),
            "best_controller_by_max_voltage_dev": voltage_winner[0],
            "best_max_voltage_dev": _csv_float(voltage_winner[1]),
        }
        output_rows.append(_ordered(row, FINAL_SCENARIO_WINNER_COLUMNS))
    return output_rows


def compute_objective_definition_table() -> List[Dict[str, Any]]:
    """Return the objective weights and near-optimal thresholds used upstream."""
    output_rows: List[Dict[str, Any]] = []
    for preset in OBJECTIVE_WEIGHT_PRESETS:
        row = {
            "weight_preset": preset.name,
            "w_rocof": preset.rocof,
            "w_nadir": preset.nadir,
            "w_settling": preset.settling,
            "w_voltage": preset.voltage,
            "w_J": preset.J,
            "w_D": preset.D,
            "baseline_near_optimal_absolute_threshold": (
                BASELINE_NEAR_OPTIMAL_ABSOLUTE_THRESHOLD
            ),
            "baseline_near_optimal_relative_threshold": (
                BASELINE_NEAR_OPTIMAL_RELATIVE_THRESHOLD
            ),
        }
        output_rows.append(_ordered(row, FINAL_OBJECTIVE_DEFINITION_COLUMNS))
    return output_rows


def generate_final_figures(
    *,
    controller_rows: Sequence[Mapping[str, Any]],
    original_comparison_rows: Sequence[Mapping[str, Any]],
    refined_comparison_rows: Sequence[Mapping[str, Any]],
    objective_sensitivity_rows: Sequence[Mapping[str, Any]],
    objective_summary_rows: Sequence[Mapping[str, Any]],
    d_boundary_summary_rows: Sequence[Mapping[str, Any]],
    refined_campaign_summary_rows: Sequence[Mapping[str, Any]],
    figures_dir: Path | str = DEFAULT_FIGURES_DIR,
    project_dir: Path | str = PROJECT_DIR,
) -> List[Path]:
    """Generate all required Step 17 figures with matplotlib only."""
    output_dir = Path(figures_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = [
        plot_improvement_counts(
            controller_rows,
            output_dir / "final_improvement_counts_vs_fixed.png",
        ),
        plot_metric_outcome_counts(
            controller_rows,
            output_dir / "final_improved_unchanged_worsened_counts.png",
        ),
        plot_heatmap(
            _filter_controller(original_comparison_rows, "gain_scheduled"),
            value_column="delta_rocof_abs_max_vs_fixed",
            output_path=output_dir
            / "final_one_shot_gain_schedule_delta_rocof_heatmap.png",
            title="One-shot gain schedule delta RoCoF vs fixed (negative = improvement)",
            cbar_label="Delta RoCoF (candidate - fixed; negative = improvement)",
        ),
        plot_heatmap(
            _filter_controller(original_comparison_rows, "gain_scheduled"),
            value_column="delta_nadir_deviation_vs_fixed",
            output_path=output_dir
            / "final_one_shot_gain_schedule_delta_nadir_heatmap.png",
            title="One-shot gain schedule delta nadir vs fixed (negative = improvement)",
            cbar_label="Delta nadir deviation (candidate - fixed; negative = improvement)",
        ),
        plot_heatmap(
            _filter_controller(original_comparison_rows, "ai"),
            value_column="delta_rocof_abs_max_vs_fixed",
            output_path=output_dir / "final_ai_delta_rocof_heatmap.png",
            title="AI surrogate delta RoCoF vs fixed (negative = improvement)",
            cbar_label="Delta RoCoF (candidate - fixed; negative = improvement)",
        ),
        plot_heatmap(
            _filter_controller(original_comparison_rows, "ai"),
            value_column="delta_nadir_deviation_vs_fixed",
            output_path=output_dir / "final_ai_delta_nadir_heatmap.png",
            title="AI surrogate delta nadir vs fixed (negative = improvement)",
            cbar_label="Delta nadir deviation (candidate - fixed; negative = improvement)",
        ),
        plot_heatmap(
            _filter_controller(refined_comparison_rows, "closed_loop_gain_scheduled"),
            value_column="delta_rocof_abs_max_vs_fixed",
            output_path=output_dir
            / "final_closed_loop_schedule_delta_rocof_heatmap.png",
            title="Closed-loop-derived schedule delta RoCoF vs fixed (negative = improvement)",
            cbar_label="Delta RoCoF (candidate - fixed; negative = improvement)",
        ),
        plot_heatmap(
            _filter_controller(refined_comparison_rows, "closed_loop_gain_scheduled"),
            value_column="delta_nadir_deviation_vs_fixed",
            output_path=output_dir
            / "final_closed_loop_schedule_delta_nadir_heatmap.png",
            title="Closed-loop-derived schedule delta nadir vs fixed (negative = improvement)",
            cbar_label="Delta nadir deviation (candidate - fixed; negative = improvement)",
        ),
        plot_objective_baseline_near_optimal(
            objective_summary_rows,
            output_dir / "final_objective_sensitivity_baseline_near_optimal.png",
        ),
        plot_objective_best_d_distribution(
            objective_summary_rows,
            output_dir / "final_objective_sensitivity_best_d_distribution.png",
        ),
        plot_d_boundary(
            d_boundary_summary_rows,
            output_dir / "final_d_boundary_score_vs_d.png",
        ),
        plot_representative_time_series(
            refined_campaign_summary_rows,
            output_dir / "final_representative_frequency_timeseries.png",
            project_dir=project_dir,
        ),
    ]
    return [path for path in paths if path is not None]


def plot_improvement_counts(
    controller_rows: Sequence[Mapping[str, Any]],
    output_path: Path | str,
) -> Path:
    """Bar chart of improvement counts vs fixed for the three policies."""
    plt = _pyplot()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    labels = [str(row.get("controller_label", "")) for row in controller_rows]
    metric_columns = (
        ("RoCoF", "rocof_improved_count"),
        ("Nadir", "nadir_improved_count"),
        ("Settling", "settling_improved_count"),
        ("Voltage", "voltage_improved_count"),
    )
    x_positions = list(range(len(labels)))
    width = 0.18

    fig, ax = plt.subplots(figsize=(10, 5.2))
    for index, (metric_label, column) in enumerate(metric_columns):
        offset = (index - 1.5) * width
        values = [int(_parse_optional_float(row.get(column)) or 0) for row in controller_rows]
        ax.bar(
            [x + offset for x in x_positions],
            values,
            width=width,
            label=metric_label,
        )
    ax.set_xticks(x_positions)
    ax.set_xticklabels([_display_controller_label(label) for label in labels], rotation=15)
    ax.set_ylabel("Improved cases vs fixed")
    ax.set_title("Metric improvement counts against fixed baseline")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_metric_outcome_counts(
    controller_rows: Sequence[Mapping[str, Any]],
    output_path: Path | str,
) -> Path:
    """Stacked improved/unchanged/worsened counts across all four metrics."""
    plt = _pyplot()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    labels = [str(row.get("controller_label", "")) for row in controller_rows]
    outcomes = (
        ("improved", "#4c78a8"),
        ("unchanged", "#bab0ab"),
        ("worsened", "#e45756"),
    )
    totals_by_outcome: Dict[str, List[int]] = {name: [] for name, _ in outcomes}
    for row in controller_rows:
        for outcome, _ in outcomes:
            total = sum(
                int(_parse_optional_float(row.get(f"{metric_key}_{outcome}_count")) or 0)
                for metric_key, _, _, _ in METRIC_SPECS
            )
            totals_by_outcome[outcome].append(total)

    x_positions = list(range(len(labels)))
    bottoms = [0 for _ in labels]
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    for outcome, color in outcomes:
        values = totals_by_outcome[outcome]
        ax.bar(
            x_positions,
            values,
            bottom=bottoms,
            label=outcome,
            color=color,
        )
        bottoms = [bottom + value for bottom, value in zip(bottoms, values)]

    ax.set_xticks(x_positions)
    ax.set_xticklabels([_display_controller_label(label) for label in labels], rotation=15)
    ax.set_ylabel("Metric-case count")
    ax.set_title("Improved, unchanged, and worsened counts vs fixed")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_heatmap(
    rows: Sequence[Mapping[str, Any]],
    *,
    value_column: str,
    output_path: Path | str,
    title: str,
    cbar_label: str,
) -> Path:
    """Heatmap over SCR and disturbance magnitude."""
    plt = _pyplot()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    success_rows = [row for row in rows if _is_success(row)]
    scr_values = _sorted_unique_float(row.get("SCR") for row in success_rows)
    dmag_values = _sorted_unique_float(row.get("disturbance_mag") for row in success_rows)
    value_by_key = {
        (
            _parse_optional_float(row.get("SCR")),
            _parse_optional_float(row.get("disturbance_mag")),
        ): _parse_optional_float(row.get(value_column))
        for row in success_rows
    }
    matrix = [
        [
            _nan_if_none(value_by_key.get((scr, dmag)))
            for scr in scr_values
        ]
        for dmag in dmag_values
    ]

    fig, ax = plt.subplots(figsize=(7, 4.8))
    vmin, vmax = _symmetric_color_limits(
        value for row_values in matrix for value in row_values
    )
    image = ax.imshow(matrix, cmap="coolwarm", aspect="auto", vmin=vmin, vmax=vmax)
    ax.set_xticks(list(range(len(scr_values))))
    ax.set_xticklabels([_format_number(value) for value in scr_values])
    ax.set_yticks(list(range(len(dmag_values))))
    ax.set_yticklabels([_format_number(value) for value in dmag_values])
    ax.set_xlabel("SCR")
    ax.set_ylabel("Disturbance magnitude")
    ax.set_title(title)
    for y_index, row_values in enumerate(matrix):
        for x_index, value in enumerate(row_values):
            text = "" if math.isnan(value) else f"{value:.3g}"
            ax.text(x_index, y_index, text, ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, label=cbar_label)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_objective_baseline_near_optimal(
    objective_summary_rows: Sequence[Mapping[str, Any]],
    output_path: Path | str,
) -> Path:
    """Plot baseline-near-optimal cases by objective weight preset."""
    plt = _pyplot()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = [str(row.get("weight_preset", "")) for row in objective_summary_rows]
    values = [
        int(_parse_optional_float(row.get("baseline_near_optimal_cases")) or 0)
        for row in objective_summary_rows
    ]

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.bar(range(len(labels)), values, color="#4c78a8")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Baseline-near-optimal cases")
    ax.set_xlabel("Weight preset")
    ax.set_title("Objective sensitivity: baseline near-optimal count")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_objective_best_d_distribution(
    objective_summary_rows: Sequence[Mapping[str, Any]],
    output_path: Path | str,
) -> Path:
    """Plot best-D distribution counts by objective weight preset."""
    plt = _pyplot()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = [str(row.get("weight_preset", "")) for row in objective_summary_rows]
    x_positions = list(range(len(labels)))
    bottoms = [0 for _ in labels]
    colors = ("#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2")

    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    for index, (d_value, column) in enumerate(D_BUCKETS):
        values = [
            int(_parse_optional_float(row.get(column)) or 0)
            for row in objective_summary_rows
        ]
        ax.bar(
            x_positions,
            values,
            bottom=bottoms,
            label=f"D={_format_number(d_value)}",
            color=colors[index % len(colors)],
        )
        bottoms = [bottom + value for bottom, value in zip(bottoms, values)]
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Best-D count")
    ax.set_xlabel("Weight preset")
    ax.set_title("Objective sensitivity: best-D distribution")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_d_boundary(
    summary_rows: Sequence[Mapping[str, Any]],
    output_path: Path | str,
) -> Path:
    """Plot min score versus D for each SCR/disturbance group."""
    plt = _pyplot()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    grouped: Dict[Tuple[float, float], List[Mapping[str, Any]]] = {}
    for row in summary_rows:
        if not _is_success(row):
            continue
        key = _scr_disturbance_key(row)
        if key is not None:
            grouped.setdefault(key, []).append(row)

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    for key in sorted(grouped):
        metric_by_d = _min_metric_by_d(grouped[key], "score")
        metric_name = "score"
        if not metric_by_d:
            metric_by_d = _min_metric_by_d(grouped[key], "rocof_abs_max")
            metric_name = "RoCoF"
        d_values = sorted(metric_by_d)
        y_values = [metric_by_d[d_value] for d_value in d_values]
        ax.plot(
            d_values,
            y_values,
            marker="o",
            linewidth=1.8,
            label=f"SCR={_format_number(key[0])}, d={_format_number(key[1])}",
        )
    ax.set_xlabel("D")
    ax.set_ylabel("Minimum score across J")
    ax.set_title("Focused D-boundary check")
    ax.grid(alpha=0.25)
    if grouped:
        ax.legend(frameon=False, fontsize=8, ncol=2)
    if grouped and any(
        not _min_metric_by_d(rows, "score") for rows in grouped.values()
    ):
        ax.set_ylabel(f"Minimum {metric_name} across J")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_representative_time_series(
    refined_campaign_summary_rows: Sequence[Mapping[str, Any]],
    output_path: Path | str,
    *,
    project_dir: Path | str = PROJECT_DIR,
    cases: Sequence[Tuple[float, float]] = REPRESENTATIVE_CASES,
) -> Path:
    """Plot fixed vs closed-loop-derived frequency traces for representative cases."""
    plt = _pyplot()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    project_path = Path(project_dir)

    fig, axes = plt.subplots(len(cases), 1, figsize=(9.2, 3.8 * len(cases)), sharex=True)
    if len(cases) == 1:
        axes = [axes]

    for ax, (scr, disturbance_mag) in zip(axes, cases):
        plotted = False
        for controller_type, label in (
            ("fixed", "fixed"),
            ("closed_loop_gain_scheduled", "closed-loop-derived gain schedule"),
        ):
            row = _find_summary_row(
                refined_campaign_summary_rows,
                controller_type=controller_type,
                scr=scr,
                disturbance_mag=disturbance_mag,
            )
            if row is None:
                warnings.warn(
                    f"Missing summary row for {controller_type} SCR={scr:g}, disturbance={disturbance_mag:g}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            series = load_time_series_from_summary_row(row, project_dir=project_path)
            if series is None:
                continue
            ax.plot(series["t"], series["freq"], linewidth=1.7, label=label)
            plotted = True
        ax.set_ylabel("Frequency (Hz)")
        ax.set_title(
            f"SCR={_format_number(scr)}, disturbance={_format_number(disturbance_mag)}"
        )
        ax.grid(alpha=0.25)
        if plotted:
            ax.legend(frameon=False)
        else:
            ax.text(
                0.5,
                0.5,
                "Raw time-series file unavailable",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def load_time_series_from_summary_row(
    row: Mapping[str, Any],
    *,
    project_dir: Path | str = PROJECT_DIR,
) -> Dict[str, List[float]] | None:
    """Resolve and load canonical time/frequency arrays from a summary row."""
    raw_value = row.get("raw_json_path", "")
    try:
        raw_path = resolve_result_path(raw_value, project_dir=project_dir)
    except FileNotFoundError as exc:
        warnings.warn(str(exc), RuntimeWarning, stacklevel=2)
        return None

    try:
        with raw_path.open("r", encoding="utf-8") as f:
            result = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        warnings.warn(f"Could not read raw time-series JSON {raw_path}: {exc}", RuntimeWarning, stacklevel=2)
        return None

    t = _float_list(result.get("t"))
    signals = result.get("signals", {})
    freq = _float_list(signals.get("freq") if isinstance(signals, Mapping) else None)
    if not t or not freq:
        warnings.warn(
            f"Raw time-series JSON lacks usable t/freq arrays: {raw_path}",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    length = min(len(t), len(freq))
    return {"t": t[:length], "freq": freq[:length]}


def resolve_result_path(
    path_value: Any,
    *,
    project_dir: Path | str = PROJECT_DIR,
    raw_dir: Path | str | None = None,
    must_exist: bool = True,
) -> Path:
    """Resolve raw artifact paths, including Windows-style relative separators."""
    text = str(path_value or "").strip()
    if not text:
        raise FileNotFoundError("Result path is empty.")

    project_path = Path(project_dir)
    normalized = text.replace("\\", "/")
    candidates: List[Path] = []

    def add_candidate(candidate: Path) -> None:
        candidates.append(candidate)

    # Required order: first the path as written, then slash-normalized text.
    add_candidate(Path(text))
    if normalized != text:
        add_candidate(Path(normalized))

    marker = "Phase2/results/"
    if marker in normalized:
        suffix = normalized.split(marker, 1)[1]
        add_candidate(project_path / "results" / Path(suffix))

    marker = "results/"
    if marker in normalized:
        suffix = normalized.split(marker, 1)[1]
        add_candidate(project_path / "results" / Path(suffix))

    # Preserve existing relative-path behavior for older CSVs.
    roots = (Path.cwd(), project_path, project_path.parent)
    for raw_text in (text, normalized):
        candidate = Path(raw_text)
        if not candidate.is_absolute():
            for root in roots:
                add_candidate(root / candidate)

    if raw_dir is not None:
        add_candidate(Path(raw_dir) / _path_basename(text))

    seen: set[str] = set()
    unique_candidates: List[Path] = []
    for candidate in candidates:
        key = str(candidate)
        if key not in seen:
            unique_candidates.append(candidate)
            seen.add(key)

    for candidate in unique_candidates:
        if candidate.exists():
            return candidate.resolve()

    if must_exist:
        searched = "; ".join(str(candidate) for candidate in unique_candidates[:6])
        raise FileNotFoundError(
            f"Result path could not be resolved: {text}. Checked: {searched}"
        )
    first = unique_candidates[0]
    return first if first.is_absolute() else (project_path / first)


def render_final_key_findings(
    *,
    controller_rows: Sequence[Mapping[str, Any]],
    objective_rows: Sequence[Mapping[str, Any]],
    d_boundary_rows: Sequence[Mapping[str, Any]],
    transfer_rows: Sequence[Mapping[str, Any]],
    original_campaign_summary_rows: Sequence[Mapping[str, Any]] = (),
    refined_campaign_summary_rows: Sequence[Mapping[str, Any]] = (),
    campaign_integrity_rows: Sequence[Mapping[str, Any]] = (),
    objective_definition_rows: Sequence[Mapping[str, Any]] = (),
    prior_refinement_findings: str = "",
) -> str:
    """Render the final thesis-ready interpretation."""
    controller_by_label = {
        str(row.get("controller_label", "")): row for row in controller_rows
    }
    one_shot = controller_by_label.get("one_shot_gain_scheduled", {})
    ai = controller_by_label.get("ai_surrogate", {})
    refined = controller_by_label.get("closed_loop_derived_gain_scheduled", {})

    transfer_cases = len(transfer_rows)
    same_best = sum(1 for row in transfer_rows if _truthy(row.get("same_best_params")))
    transfer_failed = sum(
        1
        for row in transfer_rows
        if str(row.get("conclusion_label", "")).strip()
        == "one_shot_policy_transfer_failed"
    )

    original_success = sum(1 for row in original_campaign_summary_rows if _is_success(row))
    refined_success = sum(1 for row in refined_campaign_summary_rows if _is_success(row))
    current_objective = _find_objective_row(objective_rows, "current")
    high_effort = _find_objective_row(objective_rows, "high_effort")
    boundary_upper = sum(
        1 for row in d_boundary_rows if _truthy(row.get("best_D_is_upper_tested_boundary"))
    )
    integrity_lines = _campaign_integrity_markdown_lines(campaign_integrity_rows)
    objective_definition_lines = _objective_definition_markdown_lines(
        objective_definition_rows
    )

    lines = [
        "# Final Result Analysis",
        "",
        "## Modelling pipeline summary",
        "",
        "- The project progressed from fixed-parameter VSM simulation to one-shot J/D sweeps, closed-loop segmented evaluation, policy-transfer diagnostics, closed-loop-derived gain scheduling, objective sensitivity, and a focused D-boundary check.",
        "- Step 17 does not rerun MATLAB. It consolidates existing CSV and raw JSON artifacts into final tables, figures, and interpretation.",
        "",
        "## Validation summary",
        "",
        f"- Original closed-loop campaign successful rows: {original_success}/{len(original_campaign_summary_rows)}.",
        f"- Refined closed-loop-derived campaign successful rows: {refined_success}/{len(refined_campaign_summary_rows)}.",
        "- Canonical signals remain freq, voltage, P, and Q; this analysis only reads existing outputs.",
        "",
        "## Campaign integrity status",
        "",
        *integrity_lines,
        "",
        "## One-shot transfer failure",
        "",
        f"- One-shot and closed-loop best parameters matched in {same_best}/{transfer_cases} transfer-diagnostic cases.",
        f"- The transfer-failure label appeared in {transfer_failed}/{transfer_cases} cases.",
        "- This means the one-shot optimum should not be treated as a reliable closed-loop schedule.",
        "",
        "## Original campaign result",
        "",
        _controller_markdown_bullet(
            "Original one-shot gain schedule",
            one_shot,
        ),
        _controller_markdown_bullet("AI surrogate", ai),
        "- No-overclaim statement for AI surrogate: the AI result is evidence about this score surrogate and this grid only; it is not proof of adaptive-control superiority, online learning, or real-time AI control.",
        "",
        "## Refined closed-loop-derived policy result",
        "",
        _controller_markdown_bullet(
            "Closed-loop-derived gain schedule",
            refined,
        ),
        "- No-overclaim statement for closed-loop-derived gain schedule: it is derived from the closed-loop sweep and is not independent generalization.",
        "",
        "## Objective sensitivity result",
        "",
        *objective_definition_lines,
        _objective_markdown_bullet("Current/performance-heavy objective", current_objective),
        _objective_markdown_bullet("High-effort objective", high_effort),
        "- Objective sensitivity changes the conclusion: performance-heavy objectives favor high D, while high-effort objectives make the fixed baseline near-optimal in most cases.",
        "",
        "## D-boundary result",
        "",
        f"- D=8 was the upper-boundary winner in {boundary_upper}/{len(d_boundary_rows)} focused-grid groups.",
        "- This shows D=4 was not saturated in the tested focused grid.",
        "- The D-boundary check covered only focused cases, not all possible operating points.",
        "- D=8 being best in the focused tests means physical constraints are missing from the objective; it is not evidence that D=8 is a real engineering optimum.",
        "- Without physical converter current, energy, delay, and saturation constraints, further increasing D is not a meaningful engineering optimum.",
        "",
        "## Final answer: Is more optimization justified?",
        "",
        "Adaptive VSM parameter scheduling can improve transient metrics when the schedule is optimized for the same closed-loop objective and when control effort is weakly penalized. However, the improvement is not universal and is highly dependent on damping/control-effort assumptions. In the absence of converter current, energy, delay, and saturation constraints, further increasing damping is not a physically meaningful optimization direction.",
        "",
        "Therefore more offline numerical optimization is not justified as the next thesis step. The next useful work is to add missing physical constraints or validate the schedule on a genuinely independent operating set.",
        "",
        "## Limitations",
        "",
        "- The refined schedule is evaluated on the same closed-loop objective surface from which it was derived.",
        "- The AI surrogate is not a demonstrated real-time adaptive controller.",
        "- Converter current limits, energy limits, delays, saturation, and measurement noise are not represented in the optimization objective.",
        "- The D-boundary check is focused, not an unlimited proof that D=8 is physically optimal.",
        "",
        "## Recommended future work",
        "",
        "- Add converter current, energy, delay, and saturation constraints before extending damping searches.",
        "- Test the final schedule on withheld SCR/disturbance combinations and changed operating points.",
        "- Report objective weights next to every optimization claim.",
        "- Keep the fixed baseline in all comparisons because high-effort objectives can make it near-optimal.",
        "",
    ]
    if prior_refinement_findings.strip():
        lines.extend(
            [
                "## Source continuity check",
                "",
                "- The Step 16E refinement findings were consumed as prior context; Step 17 restates the conclusion using the final consolidated tables.",
                "",
            ]
        )
    return "\n".join(lines)


def write_controller_comparison_csv(
    path: Path | str,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    _write_csv(Path(path), FINAL_CONTROLLER_COMPARISON_COLUMNS, rows)


def write_objective_sensitivity_table_csv(
    path: Path | str,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    _write_csv(Path(path), FINAL_OBJECTIVE_SENSITIVITY_COLUMNS, rows)


def write_d_boundary_table_csv(
    path: Path | str,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    _write_csv(Path(path), FINAL_D_BOUNDARY_COLUMNS, rows)


def write_campaign_integrity_table_csv(
    path: Path | str,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    _write_csv(Path(path), FINAL_CAMPAIGN_INTEGRITY_COLUMNS, rows)


def write_scenario_winner_table_csv(
    path: Path | str,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    _write_csv(Path(path), FINAL_SCENARIO_WINNER_COLUMNS, rows)


def write_objective_definition_table_csv(
    path: Path | str,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    _write_csv(Path(path), FINAL_OBJECTIVE_DEFINITION_COLUMNS, rows)


def read_csv_rows(path: Path | str) -> Tuple[List[Dict[str, str]], List[str]]:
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


def read_optional_text(path: Path | str) -> str:
    text_path = Path(path)
    if not text_path.is_file():
        return ""
    return text_path.read_text(encoding="utf-8")


def _campaign_integrity_row(
    *,
    source: str,
    summary_rows: Sequence[Mapping[str, Any]],
    action_rows: Sequence[Mapping[str, Any]],
    raw_dir: Path | str,
    project_dir: Path | str,
) -> Dict[str, Any]:
    success_rows = [row for row in summary_rows if _is_success(row)]
    expected_action_rows = sum(
        _parse_optional_int(row.get("action_count")) or 0 for row in success_rows
    )
    raw_path = Path(raw_dir)
    actual_per_case_files = (
        sorted(raw_path.glob("*__actions.csv")) if raw_path.is_dir() else []
    )
    expected_paths = [
        _expected_per_case_action_log_path(row, raw_path, project_dir)
        for row in success_rows
    ]
    missing_expected_paths = [
        path for path in expected_paths if path is not None and not path.is_file()
    ]

    per_case_action_rows = 0
    unreadable_files: List[Path] = []
    for path in actual_per_case_files:
        try:
            rows, _ = read_csv_rows(path)
        except (FileNotFoundError, ValueError, OSError):
            unreadable_files.append(path)
            continue
        per_case_action_rows += len(rows)

    messages: List[str] = []
    if len(action_rows) != expected_action_rows:
        messages.append(
            "aggregate action rows "
            f"{len(action_rows)} != expected {expected_action_rows}"
        )
    if len(actual_per_case_files) != len(success_rows):
        messages.append(
            "per-case action log files "
            f"{len(actual_per_case_files)} != expected {len(success_rows)}"
        )
    if missing_expected_paths:
        preview = ", ".join(path.name for path in missing_expected_paths[:3])
        suffix = "" if len(missing_expected_paths) <= 3 else ", ..."
        messages.append(f"missing expected per-case logs: {preview}{suffix}")
    if per_case_action_rows != expected_action_rows:
        messages.append(
            "per-case action rows "
            f"{per_case_action_rows} != expected {expected_action_rows}"
        )
    if unreadable_files:
        preview = ", ".join(path.name for path in unreadable_files[:3])
        suffix = "" if len(unreadable_files) <= 3 else ", ..."
        messages.append(f"unreadable per-case logs: {preview}{suffix}")

    status = "pass" if not messages else "fail"
    message = (
        "OK: aggregate and per-case action logs match summary action_count."
        if not messages
        else "; ".join(messages)
    )
    row = {
        "source": source,
        "summary_rows": len(summary_rows),
        "success_rows": len(success_rows),
        "action_rows": len(action_rows),
        "expected_action_rows_from_summary": expected_action_rows,
        "per_case_action_log_files": len(actual_per_case_files),
        "expected_per_case_action_log_files": len(success_rows),
        "integrity_status": status,
        "integrity_message": message,
    }
    return _ordered(row, FINAL_CAMPAIGN_INTEGRITY_COLUMNS)


def _expected_per_case_action_log_path(
    row: Mapping[str, Any],
    raw_dir: Path,
    project_dir: Path | str,
) -> Path | None:
    path_value = row.get("per_case_action_log_path")
    if path_value:
        try:
            return resolve_result_path(
                path_value,
                project_dir=project_dir,
                raw_dir=raw_dir,
            )
        except FileNotFoundError:
            return raw_dir / _path_basename(path_value)
    case_id = str(row.get("case_id", "")).strip()
    if not case_id:
        return None
    return raw_dir / f"{case_id}__actions.csv"


def _add_scenario_candidates(
    candidate_by_key: Dict[Tuple[float, float], Dict[str, Dict[str, float]]],
    rows: Sequence[Mapping[str, Any]],
    *,
    include_controller_types: Sequence[str],
) -> None:
    include_set = {_clean_string(item) for item in include_controller_types}
    for row in rows:
        if not _is_success(row):
            continue
        key = _scr_disturbance_key(row)
        if key is None:
            continue
        candidates = candidate_by_key.setdefault(key, {})
        candidates.setdefault(
            "fixed",
            _scenario_metrics_from_row(
                row,
                {
                    "rocof_abs_max": "fixed_rocof_abs_max",
                    "nadir_deviation": "fixed_nadir_deviation",
                    "settling_time_freq": "fixed_settling_time_freq",
                    "max_voltage_dev": "fixed_max_voltage_dev",
                },
            ),
        )
        controller_type = _clean_string(row.get("controller_type"))
        if controller_type not in include_set:
            continue
        label = SCENARIO_CONTROLLER_LABELS.get(controller_type)
        if not label:
            continue
        candidates[label] = _scenario_metrics_from_row(
            row,
            {
                "rocof_abs_max": "rocof_abs_max",
                "nadir_deviation": "nadir_deviation",
                "settling_time_freq": "settling_time_freq",
                "max_voltage_dev": "max_voltage_dev",
            },
        )


def _scenario_metrics_from_row(
    row: Mapping[str, Any],
    column_by_metric: Mapping[str, str],
) -> Dict[str, float]:
    output: Dict[str, float] = {}
    for metric, column in column_by_metric.items():
        value = _parse_optional_float(row.get(column))
        if value is not None:
            output[metric] = value
    return output


def _best_scenario_candidate(
    candidates: Mapping[str, Mapping[str, float]],
    metric: str,
) -> Tuple[str, float | None]:
    priority = {
        label: index
        for index, label in enumerate(
            (
                "fixed",
                "one_shot_gain_scheduled",
                "ai_surrogate",
                "closed_loop_derived_gain_scheduled_not_independent_generalization",
            )
        )
    }
    available = [
        (label, values[metric])
        for label, values in candidates.items()
        if metric in values
    ]
    if not available:
        return "", None
    return min(
        available,
        key=lambda item: (item[1], priority.get(item[0], len(priority)), item[0]),
    )


def _filter_controller(
    rows: Sequence[Mapping[str, Any]],
    controller_type: str,
) -> List[Mapping[str, Any]]:
    expected = _clean_string(controller_type)
    return [row for row in rows if _clean_string(row.get("controller_type")) == expected]


def _find_summary_row(
    rows: Sequence[Mapping[str, Any]],
    *,
    controller_type: str,
    scr: float,
    disturbance_mag: float,
) -> Mapping[str, Any] | None:
    expected = _clean_string(controller_type)
    for row in rows:
        if not _is_success(row):
            continue
        if _clean_string(row.get("controller_type")) != expected:
            continue
        row_scr = _parse_optional_float(row.get("SCR"))
        row_dmag = _parse_optional_float(row.get("disturbance_mag"))
        if row_scr is None or row_dmag is None:
            continue
        if math.isclose(row_scr, scr, rel_tol=0.0, abs_tol=1e-9) and math.isclose(
            row_dmag,
            disturbance_mag,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            return row
    return None


def _find_objective_row(
    rows: Sequence[Mapping[str, Any]],
    preset: str,
) -> Mapping[str, Any]:
    for row in rows:
        if _clean_string(row.get("weight_preset")) == preset:
            return row
    return {}


def _controller_markdown_bullet(label: str, row: Mapping[str, Any]) -> str:
    if not row:
        return f"- {label}: no successful comparison row was available."
    return (
        f"- {label}: RoCoF improved in {row.get('rocof_improved_count', 0)}/"
        f"{row.get('success_cases', 0)} cases, nadir deviation improved in "
        f"{row.get('nadir_improved_count', 0)}/{row.get('success_cases', 0)} cases, "
        f"and at least one metric worsened in {row.get('any_metric_worse_count', 0)} cases."
    )


def _objective_markdown_bullet(label: str, row: Mapping[str, Any]) -> str:
    if not row:
        return f"- {label}: no objective-sensitivity row was available."
    return (
        f"- {label}: baseline near-optimal in "
        f"{row.get('baseline_near_optimal_cases', 0)}/{row.get('cases_total', 0)} "
        f"cases; dominant best D = {row.get('dominant_best_D', '')}."
    )


def _campaign_integrity_markdown_lines(
    rows: Sequence[Mapping[str, Any]],
) -> List[str]:
    if not rows:
        return ["- Campaign integrity table was not available to this renderer."]
    return [
        (
            f"- {row.get('source', '')}: {row.get('integrity_status', '')}; "
            f"summary rows {row.get('summary_rows', '')}, success rows "
            f"{row.get('success_rows', '')}, aggregate action rows "
            f"{row.get('action_rows', '')}/{row.get('expected_action_rows_from_summary', '')}, "
            f"per-case logs {row.get('per_case_action_log_files', '')}/"
            f"{row.get('expected_per_case_action_log_files', '')}. "
            f"{row.get('integrity_message', '')}"
        )
        for row in rows
    ]


def _objective_definition_markdown_lines(
    rows: Sequence[Mapping[str, Any]],
) -> List[str]:
    if not rows:
        return [
            "- Objective weights were not available to this renderer; near-optimal thresholds are absolute <= 0.01 or relative <= 0.05."
        ]
    lines = [
        "- Objective weights and near-optimal threshold are reported explicitly below; baseline near-optimal means regret <= absolute threshold or relative threshold."
    ]
    for row in rows:
        lines.append(
            f"- {row.get('weight_preset', '')}: "
            f"w_rocof={_format_number(row.get('w_rocof'))}, "
            f"w_nadir={_format_number(row.get('w_nadir'))}, "
            f"w_settling={_format_number(row.get('w_settling'))}, "
            f"w_voltage={_format_number(row.get('w_voltage'))}, "
            f"w_J={_format_number(row.get('w_J'))}, "
            f"w_D={_format_number(row.get('w_D'))}; "
            f"near-optimal thresholds abs<="
            f"{_format_number(row.get('baseline_near_optimal_absolute_threshold'))}, "
            f"rel<={_format_number(row.get('baseline_near_optimal_relative_threshold'))}."
        )
    return lines


def _min_metric_by_d(
    rows: Sequence[Mapping[str, Any]],
    metric: str,
) -> Dict[float, float]:
    output: Dict[float, float] = {}
    for row in rows:
        d_value = _parse_optional_float(row.get("D"))
        metric_value = _parse_optional_float(row.get(metric))
        if d_value is None or metric_value is None:
            continue
        rounded_d = round(d_value, 12)
        if rounded_d not in output or metric_value < output[rounded_d]:
            output[rounded_d] = metric_value
    return output


def _scr_disturbance_key(row: Mapping[str, Any]) -> Tuple[float, float] | None:
    scr = _parse_optional_float(row.get("SCR"))
    disturbance_mag = _parse_optional_float(row.get("disturbance_mag"))
    if scr is None or disturbance_mag is None:
        return None
    return (round(scr, 12), round(disturbance_mag, 12))


def _d_bucket_column(value: float | None) -> str | None:
    if value is None:
        return None
    for bucket_value, column in D_BUCKETS:
        if math.isclose(value, bucket_value, rel_tol=0.0, abs_tol=1e-9):
            return column
    return None


def _dominant_float_value(counts: Mapping[float, int]) -> float | None:
    if not counts:
        return None
    return min(counts, key=lambda value: (-counts[value], value))


def _objective_interpretation(
    *,
    preset: str,
    cases_total: int,
    baseline_near: int,
    dominant_best_d: float | None,
) -> str:
    near_majority = cases_total > 0 and baseline_near > cases_total / 2
    if "high_effort" in preset or near_majority:
        return "High effort penalty makes the fixed baseline near-optimal in many cases."
    if dominant_best_d is not None and dominant_best_d >= 4.0:
        return "Performance-heavy weighting favors higher damping in this grid."
    return "Conclusion depends on the chosen objective weights."


def _d_boundary_interpretation(upper_boundary: bool) -> str:
    if upper_boundary:
        return "Best tested D is the upper boundary; D=4 is not saturated in this focused grid."
    return "Best tested D is inside the focused grid."


def _group_by_ordered(
    rows: Sequence[Mapping[str, Any]],
    key_fn: Any,
) -> List[Tuple[str, List[Mapping[str, Any]]]]:
    order: List[str] = []
    groups: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        key = key_fn(row)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(row)
    return [(key, groups[key]) for key in order]


def _sorted_unique_float(values: Iterable[Any]) -> List[float]:
    parsed = {
        round(value, 12)
        for value in (_parse_optional_float(item) for item in values)
        if value is not None
    }
    return sorted(parsed)


def _symmetric_color_limits(values: Iterable[float]) -> Tuple[float | None, float | None]:
    finite_values = [value for value in values if math.isfinite(value)]
    if not finite_values:
        return None, None
    maximum = max(abs(value) for value in finite_values)
    if maximum <= 0.0:
        maximum = 1.0
    return -maximum, maximum


def _float_list(value: Any) -> List[float]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    output: List[float] = []
    for item in value:
        parsed = _parse_optional_float(item)
        if parsed is None:
            return []
        output.append(parsed)
    return output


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
    if not math.isfinite(number):
        return None
    return number


def _parse_optional_int(value: Any) -> int | None:
    parsed = _parse_optional_float(value)
    if parsed is None:
        return None
    return int(round(parsed))


def _mean_optional(values: Iterable[float | None]) -> float | None:
    finite_values = [value for value in values if value is not None]
    if not finite_values:
        return None
    return sum(finite_values) / len(finite_values)


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _is_success(row: Mapping[str, Any]) -> bool:
    return _clean_string(row.get("status")) == "success"


def _clean_string(value: Any) -> str:
    return str(value or "").strip().lower()


def _csv_float(value: Any) -> Any:
    parsed = _parse_optional_float(value)
    return "" if parsed is None else parsed


def _nan_if_none(value: float | None) -> float:
    return float("nan") if value is None else value


def _format_number(value: Any) -> str:
    parsed = _parse_optional_float(value)
    if parsed is None:
        return str(value)
    return f"{parsed:g}"


def _path_basename(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    windows_name = PureWindowsPath(text).name
    if windows_name:
        return windows_name
    return Path(text.replace("\\", "/")).name


def _display_controller_label(label: str) -> str:
    replacements = {
        "one_shot_gain_scheduled": "one-shot\ngain scheduled",
        "ai_surrogate": "AI\nsurrogate",
        "closed_loop_derived_gain_scheduled": "closed-loop-derived\ngain schedule",
    }
    return replacements.get(label, label)


def _ordered(row: Mapping[str, Any], columns: Sequence[str]) -> Dict[str, Any]:
    return {column: row.get(column, "") for column in columns}


def _write_csv(
    path: Path,
    columns: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def _pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


__all__ = [
    "DEFAULT_CLOSED_LOOP_CAMPAIGN_ACTION_LOG_CSV",
    "DEFAULT_CLOSED_LOOP_CAMPAIGN_RAW_DIR",
    "DEFAULT_FINAL_CONTROLLER_TABLE_CSV",
    "DEFAULT_FINAL_CAMPAIGN_INTEGRITY_TABLE_CSV",
    "DEFAULT_FINAL_D_BOUNDARY_TABLE_CSV",
    "DEFAULT_FINAL_KEY_FINDINGS_MD",
    "DEFAULT_FINAL_OBJECTIVE_DEFINITION_TABLE_CSV",
    "DEFAULT_FINAL_OBJECTIVE_TABLE_CSV",
    "DEFAULT_FINAL_SCENARIO_WINNER_TABLE_CSV",
    "DEFAULT_FIGURES_DIR",
    "DEFAULT_IMPROVEMENT_TOLERANCE",
    "DEFAULT_REFINED_CAMPAIGN_ACTION_LOG_CSV",
    "DEFAULT_REFINED_CAMPAIGN_RAW_DIR",
    "FINAL_CAMPAIGN_INTEGRITY_COLUMNS",
    "FINAL_CONTROLLER_COMPARISON_COLUMNS",
    "FINAL_D_BOUNDARY_COLUMNS",
    "FINAL_OBJECTIVE_DEFINITION_COLUMNS",
    "FINAL_OBJECTIVE_SENSITIVITY_COLUMNS",
    "FINAL_SCENARIO_WINNER_COLUMNS",
    "FinalResultAnalysisConfig",
    "FinalResultAnalysisResult",
    "compute_campaign_integrity_table",
    "compute_controller_comparison_table",
    "compute_objective_definition_table",
    "compute_scenario_winner_table",
    "count_improvements_vs_fixed",
    "generate_final_figures",
    "load_time_series_from_summary_row",
    "plot_d_boundary",
    "plot_heatmap",
    "plot_improvement_counts",
    "plot_metric_outcome_counts",
    "plot_objective_baseline_near_optimal",
    "plot_objective_best_d_distribution",
    "plot_representative_time_series",
    "read_csv_rows",
    "render_final_key_findings",
    "resolve_result_path",
    "run_final_result_analysis",
    "summarize_d_boundary",
    "summarize_objective_sensitivity",
    "write_campaign_integrity_table_csv",
    "write_controller_comparison_csv",
    "write_d_boundary_table_csv",
    "write_objective_definition_table_csv",
    "write_objective_sensitivity_table_csv",
    "write_scenario_winner_table_csv",
]
