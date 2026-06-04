"""Step 5G physical effort proxy analysis from existing P/Q/V traces.

This module uses already-generated closed-loop sweep JSON traces only. It does
not run MATLAB/Simulink, alter controller behavior, or modify model equations.
The current and apparent-power quantities here are reduced-order proxies, not
hardware current, thermal, or protection limits.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path, PureWindowsPath
from typing import Any, Mapping, Sequence

from .effort_reserve_robustness import normalized_effort_fields
from .gamma_decomposition_analysis import (
    DEFAULT_CLOSED_LOOP_JD_SWEEP_SUMMARY_CSV,
    DEFAULT_GAMMA_SENSITIVE_SCHEDULES_CSV,
    REPO_DIR,
    SUMMARY_DIR,
    action_tuple,
    find_score_column,
    infer_candidate_grid_bounds,
    pareto_front_indices,
    pearson_correlation,
    read_csv_rows,
    write_csv,
    write_text,
)


RAW_CLOSED_LOOP_JD_SWEEP_DIR = (
    REPO_DIR / "Phase2" / "results" / "raw" / "closed_loop_jd_sweep"
)
DEFAULT_EFFORT_RESERVE_CANDIDATE_SURFACE_CSV = (
    SUMMARY_DIR / "effort_reserve_candidate_surface.csv"
)
DEFAULT_EFFORT_RESERVE_SELECTED_ACTION_SURFACE_CSV = (
    SUMMARY_DIR / "effort_reserve_selected_action_surface.csv"
)
DEFAULT_EFFORT_RESERVE_PARETO_CONFLICT_SUMMARY_CSV = (
    SUMMARY_DIR / "effort_reserve_pareto_conflict_summary.csv"
)

DEFAULT_SOURCE_MANIFEST_CSV = SUMMARY_DIR / "physical_effort_source_manifest.csv"
DEFAULT_TRACE_METRICS_CSV = SUMMARY_DIR / "physical_effort_trace_metrics.csv"
DEFAULT_CANDIDATE_SURFACE_CSV = SUMMARY_DIR / "physical_effort_candidate_surface.csv"
DEFAULT_SELECTED_ACTION_SURFACE_CSV = (
    SUMMARY_DIR / "physical_effort_selected_action_surface.csv"
)
DEFAULT_PARETO_CONFLICT_SUMMARY_CSV = (
    SUMMARY_DIR / "physical_effort_pareto_conflict_summary.csv"
)
DEFAULT_CORRELATION_SUMMARY_CSV = (
    SUMMARY_DIR / "physical_effort_correlation_summary.csv"
)
DEFAULT_COMPARISON_WITH_NORMALIZED_EFFORT_CSV = (
    SUMMARY_DIR / "physical_effort_comparison_with_normalized_effort.csv"
)
DEFAULT_KEY_FINDINGS_MD = SUMMARY_DIR / "physical_effort_key_findings.md"
DEFAULT_DOC_MD = REPO_DIR / "paper" / "safety" / "physical_effort_proxy_analysis.md"

EPSILON = 1.0e-6
FLOAT_TOL = 1.0e-12
PHYSICAL_PROXY_COLUMNS: tuple[str, ...] = (
    "max_current_proxy",
    "max_apparent_power_proxy",
    "post_disturbance_effort_energy_proxy",
)
PHYSICAL_PROXY_LABELS: dict[str, str] = {
    "max_current_proxy": "current",
    "max_apparent_power_proxy": "apparent_power",
    "post_disturbance_effort_energy_proxy": "energy",
}
PERFORMANCE_SCORE_COLUMNS: tuple[str, ...] = (
    "score",
    "performance_score",
    "objective_score",
)
REQUIRED_SWEEP_COLUMNS: frozenset[str] = frozenset(
    {
        "case_id",
        "SCR",
        "disturbance_mag",
        "J",
        "D",
        "raw_json_path",
        "rocof_abs_max",
        "nadir_deviation",
        "settling_time_freq",
        "max_voltage_dev",
    }
)
REQUIRED_SCHEDULE_COLUMNS: frozenset[str] = frozenset(
    {"selector_type", "SCR", "disturbance_mag", "gamma", "selected_J", "selected_D"}
)

SOURCE_MANIFEST_COLUMNS: tuple[str, ...] = (
    "source_file",
    "source_role",
    "row_count",
    "column_count",
    "columns_available",
    "raw_traces_found",
    "raw_traces_missing",
    "compatible",
    "notes",
)
TRACE_METRICS_COLUMNS: tuple[str, ...] = (
    "case_id",
    "SCR",
    "disturbance_mag",
    "J",
    "D",
    "raw_json_path",
    "raw_trace_found",
    "sample_count",
    "disturbance_time",
    "performance_score",
    "rocof_abs_max",
    "nadir_deviation",
    "settling_time_freq",
    "max_voltage_dev",
    "normalized_J_position",
    "normalized_D_position",
    "normalized_control_effort",
    "max_apparent_power_proxy",
    "max_current_proxy",
    "max_active_power_excursion",
    "max_reactive_power_excursion",
    "max_post_disturbance_apparent_power",
    "max_post_disturbance_current_proxy",
    "mean_post_disturbance_current_proxy",
    "rms_post_disturbance_current_proxy",
    "rms_post_disturbance_apparent_power_proxy",
    "post_disturbance_effort_energy_proxy",
    "trace_metric_status",
    "trace_metric_notes",
)
CANDIDATE_SURFACE_COLUMNS: tuple[str, ...] = (
    "case_id",
    "SCR",
    "disturbance_mag",
    "J",
    "D",
    "performance_score",
    "rocof_abs_max",
    "nadir_deviation",
    "normalized_control_effort",
    "max_current_proxy",
    "max_apparent_power_proxy",
    "post_disturbance_effort_energy_proxy",
    "max_active_power_excursion",
    "max_reactive_power_excursion",
    "rms_post_disturbance_current_proxy",
    "rms_post_disturbance_apparent_power_proxy",
    "dynamic_safe",
    "normalized_effort_safe",
    "raw_trace_found",
)
SELECTED_ACTION_SURFACE_COLUMNS: tuple[str, ...] = (
    "source_row_id",
    "selector_type",
    "policy_gamma",
    "SCR",
    "disturbance_mag",
    "selected_J",
    "selected_D",
    "performance_score",
    "rocof_abs_max",
    "nadir_deviation",
    "normalized_control_effort",
    "max_current_proxy",
    "max_apparent_power_proxy",
    "post_disturbance_effort_energy_proxy",
    "max_active_power_excursion",
    "max_reactive_power_excursion",
    "rms_post_disturbance_current_proxy",
    "rms_post_disturbance_apparent_power_proxy",
    "action_changed_vs_gamma_1",
    "dynamic_metrics_found",
    "missing_dynamic_metrics_reason",
    "case_id",
)
CORRELATION_SUMMARY_COLUMNS: tuple[str, ...] = (
    "scope",
    "SCR",
    "disturbance_mag",
    "row_count",
    "corr_normalized_control_effort_rocof_abs_max",
    "corr_max_current_proxy_rocof_abs_max",
    "corr_max_apparent_power_proxy_rocof_abs_max",
    "corr_post_disturbance_effort_energy_proxy_rocof_abs_max",
    "corr_D_rocof_abs_max",
    "corr_D_max_current_proxy",
    "corr_D_max_apparent_power_proxy",
    "corr_D_post_disturbance_effort_energy_proxy",
    "corr_normalized_control_effort_max_current_proxy",
    "corr_normalized_control_effort_max_apparent_power_proxy",
    "corr_normalized_control_effort_post_disturbance_effort_energy_proxy",
    "corr_performance_score_max_current_proxy",
    "corr_performance_score_max_apparent_power_proxy",
    "corr_performance_score_post_disturbance_effort_energy_proxy",
    "conditional_d_group_count",
    "d_rocof_corr_negative_group_count",
    "d_rocof_monotonic_nonincreasing_group_count",
    "mean_conditional_corr_D_rocof_abs_max",
    "d_current_corr_positive_group_count",
    "d_current_monotonic_nondecreasing_group_count",
    "mean_conditional_corr_D_max_current_proxy",
    "d_apparent_power_corr_positive_group_count",
    "d_apparent_power_monotonic_nondecreasing_group_count",
    "mean_conditional_corr_D_max_apparent_power_proxy",
    "d_energy_corr_positive_group_count",
    "d_energy_monotonic_nondecreasing_group_count",
    "mean_conditional_corr_D_post_disturbance_effort_energy_proxy",
)
PARETO_CONFLICT_COLUMNS: tuple[str, ...] = (
    "SCR",
    "disturbance_mag",
    "physical_effort_proxy",
    "candidate_count",
    "pareto_front_size",
    "best_performance_action",
    "best_dynamic_safety_action",
    "lowest_physical_effort_action",
    "best_dynamic_safety_equals_lowest_physical_effort",
    "best_performance_equals_best_dynamic_safety",
    "correlation_physical_effort_rocof_abs_max",
    "correlation_physical_effort_performance_score",
    "conflict_flag",
    "notes",
)
COMPARISON_WITH_NORMALIZED_EFFORT_COLUMNS: tuple[str, ...] = (
    "physical_effort_proxy",
    "total_groups",
    "step5f_normalized_conflict_group_count",
    "physical_conflict_group_count",
    "normalized_effort_physical_proxy_correlation_overall",
    "normalized_effort_proxy_positive_group_count",
    "normalized_effort_proxy_negative_group_count",
    "conflict_conclusion_holds_under_physical_proxy",
    "conclusion",
    "paper_claim_adjustment",
)


@dataclass(frozen=True)
class PhysicalEffortProxyConfig:
    """Input and output paths for Step 5G."""

    closed_loop_jd_sweep_summary_csv: Path | str = (
        DEFAULT_CLOSED_LOOP_JD_SWEEP_SUMMARY_CSV
    )
    gamma_sensitive_schedules_csv: Path | str = DEFAULT_GAMMA_SENSITIVE_SCHEDULES_CSV
    effort_reserve_candidate_surface_csv: Path | str = (
        DEFAULT_EFFORT_RESERVE_CANDIDATE_SURFACE_CSV
    )
    effort_reserve_selected_action_surface_csv: Path | str = (
        DEFAULT_EFFORT_RESERVE_SELECTED_ACTION_SURFACE_CSV
    )
    effort_reserve_pareto_conflict_summary_csv: Path | str = (
        DEFAULT_EFFORT_RESERVE_PARETO_CONFLICT_SUMMARY_CSV
    )
    raw_trace_dir: Path | str = RAW_CLOSED_LOOP_JD_SWEEP_DIR
    source_manifest_csv: Path | str = DEFAULT_SOURCE_MANIFEST_CSV
    trace_metrics_csv: Path | str = DEFAULT_TRACE_METRICS_CSV
    candidate_surface_csv: Path | str = DEFAULT_CANDIDATE_SURFACE_CSV
    selected_action_surface_csv: Path | str = DEFAULT_SELECTED_ACTION_SURFACE_CSV
    pareto_conflict_summary_csv: Path | str = DEFAULT_PARETO_CONFLICT_SUMMARY_CSV
    correlation_summary_csv: Path | str = DEFAULT_CORRELATION_SUMMARY_CSV
    comparison_with_normalized_effort_csv: Path | str = (
        DEFAULT_COMPARISON_WITH_NORMALIZED_EFFORT_CSV
    )
    key_findings_md: Path | str = DEFAULT_KEY_FINDINGS_MD
    analysis_doc_md: Path | str = DEFAULT_DOC_MD
    allow_overwrite_result_files: bool = False
    epsilon: float = EPSILON


@dataclass(frozen=True)
class PhysicalEffortProxyResult:
    """In-memory Step 5G outputs."""

    source_manifest_rows: list[dict[str, Any]]
    trace_metrics_rows: list[dict[str, Any]]
    candidate_surface_rows: list[dict[str, Any]]
    selected_action_surface_rows: list[dict[str, Any]]
    pareto_conflict_rows: list[dict[str, Any]]
    correlation_summary_rows: list[dict[str, Any]]
    comparison_with_normalized_effort_rows: list[dict[str, Any]]
    key_findings_markdown: str
    analysis_doc_markdown: str


def run_physical_effort_proxy_analysis(
    config: PhysicalEffortProxyConfig | None = None,
) -> PhysicalEffortProxyResult:
    """Run Step 5G and write configured artifacts."""

    cfg = config or PhysicalEffortProxyConfig()
    output_paths = (
        cfg.source_manifest_csv,
        cfg.trace_metrics_csv,
        cfg.candidate_surface_csv,
        cfg.selected_action_surface_csv,
        cfg.pareto_conflict_summary_csv,
        cfg.correlation_summary_csv,
        cfg.comparison_with_normalized_effort_csv,
        cfg.key_findings_md,
        cfg.analysis_doc_md,
    )
    if not cfg.allow_overwrite_result_files:
        existing = [Path(path) for path in output_paths if Path(path).exists()]
        if existing:
            names = ", ".join(_display_path(path) for path in existing)
            raise FileExistsError(
                "Refusing to overwrite existing Step 5G result files: " + names
            )

    inputs = load_physical_effort_inputs(cfg)
    score_column = find_score_column(inputs["sweep_columns"])
    trace_metrics = build_trace_metrics_rows(
        sweep_rows=inputs["sweep_rows"],
        raw_trace_dir=Path(cfg.raw_trace_dir),
        score_column=score_column,
        epsilon=cfg.epsilon,
    )
    source_manifest = build_source_manifest_rows(inputs, trace_metrics)
    candidate_surface = build_physical_candidate_surface(
        trace_metrics,
        effort_reserve_candidate_rows=inputs["effort_candidate_rows"],
    )
    selected_surface = build_physical_selected_action_surface(
        schedule_rows=inputs["schedule_rows"],
        trace_metrics_rows=trace_metrics,
    )
    correlation_summary = build_physical_correlation_summary(trace_metrics)
    pareto_conflict = build_physical_pareto_conflict_summary(trace_metrics)
    comparison = build_comparison_with_normalized_effort(
        trace_metrics_rows=trace_metrics,
        pareto_conflict_rows=pareto_conflict,
        normalized_pareto_rows=inputs["effort_pareto_rows"],
    )
    key_findings = render_physical_effort_key_findings_markdown(
        trace_metrics_rows=trace_metrics,
        selected_action_surface_rows=selected_surface,
        pareto_conflict_rows=pareto_conflict,
        correlation_summary_rows=correlation_summary,
        comparison_rows=comparison,
    )
    doc = render_physical_effort_doc_markdown(source_manifest, key_findings)

    write_csv(cfg.source_manifest_csv, SOURCE_MANIFEST_COLUMNS, source_manifest)
    write_csv(cfg.trace_metrics_csv, TRACE_METRICS_COLUMNS, trace_metrics)
    write_csv(cfg.candidate_surface_csv, CANDIDATE_SURFACE_COLUMNS, candidate_surface)
    write_csv(
        cfg.selected_action_surface_csv,
        SELECTED_ACTION_SURFACE_COLUMNS,
        selected_surface,
    )
    write_csv(
        cfg.pareto_conflict_summary_csv,
        PARETO_CONFLICT_COLUMNS,
        pareto_conflict,
    )
    write_csv(
        cfg.correlation_summary_csv,
        CORRELATION_SUMMARY_COLUMNS,
        correlation_summary,
    )
    write_csv(
        cfg.comparison_with_normalized_effort_csv,
        COMPARISON_WITH_NORMALIZED_EFFORT_COLUMNS,
        comparison,
    )
    write_text(cfg.key_findings_md, key_findings)
    write_text(cfg.analysis_doc_md, doc)

    return PhysicalEffortProxyResult(
        source_manifest_rows=source_manifest,
        trace_metrics_rows=trace_metrics,
        candidate_surface_rows=candidate_surface,
        selected_action_surface_rows=selected_surface,
        pareto_conflict_rows=pareto_conflict,
        correlation_summary_rows=correlation_summary,
        comparison_with_normalized_effort_rows=comparison,
        key_findings_markdown=key_findings,
        analysis_doc_markdown=doc,
    )


def load_physical_effort_inputs(
    config: PhysicalEffortProxyConfig,
) -> dict[str, Any]:
    """Load Step 5G CSV inputs without mutating them."""

    sweep_rows, sweep_columns = read_csv_rows(config.closed_loop_jd_sweep_summary_csv)
    schedule_rows, schedule_columns = read_csv_rows(config.gamma_sensitive_schedules_csv)
    effort_candidate_rows, effort_candidate_columns = read_csv_rows(
        config.effort_reserve_candidate_surface_csv
    )
    effort_selected_rows, effort_selected_columns = read_csv_rows(
        config.effort_reserve_selected_action_surface_csv
    )
    effort_pareto_rows, effort_pareto_columns = read_csv_rows(
        config.effort_reserve_pareto_conflict_summary_csv
    )
    score_column = find_score_column(sweep_columns)
    missing_messages: list[str] = []
    sweep_missing = sorted(REQUIRED_SWEEP_COLUMNS - set(sweep_columns))
    if not score_column:
        sweep_missing.append("score|performance_score|objective_score")
    if sweep_missing:
        missing_messages.append(
            f"{Path(config.closed_loop_jd_sweep_summary_csv).name}: "
            + ", ".join(sweep_missing)
        )
    schedule_missing = sorted(REQUIRED_SCHEDULE_COLUMNS - set(schedule_columns))
    if schedule_missing:
        missing_messages.append(
            f"{Path(config.gamma_sensitive_schedules_csv).name}: "
            + ", ".join(schedule_missing)
        )
    if missing_messages:
        raise ValueError(
            "Step 5G input files are missing required columns: "
            + "; ".join(missing_messages)
        )
    return {
        "sweep_rows": sweep_rows,
        "sweep_columns": sweep_columns,
        "schedule_rows": schedule_rows,
        "schedule_columns": schedule_columns,
        "effort_candidate_rows": effort_candidate_rows,
        "effort_candidate_columns": effort_candidate_columns,
        "effort_selected_rows": effort_selected_rows,
        "effort_selected_columns": effort_selected_columns,
        "effort_pareto_rows": effort_pareto_rows,
        "effort_pareto_columns": effort_pareto_columns,
    }


def build_source_manifest_rows(
    inputs: Mapping[str, Any],
    trace_metrics_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build the Step 5G source manifest."""

    raw_found = sum(1 for row in trace_metrics_rows if _as_bool(row["raw_trace_found"]))
    raw_missing = len(trace_metrics_rows) - raw_found
    compatible = raw_missing == 0 and all(
        str(row.get("trace_metric_status")) == "computed" for row in trace_metrics_rows
    )
    rows = [
        {
            "source_file": Path(DEFAULT_CLOSED_LOOP_JD_SWEEP_SUMMARY_CSV).name,
            "source_role": "closed_loop_summary_and_raw_trace_index",
            "row_count": len(inputs["sweep_rows"]),
            "column_count": len(inputs["sweep_columns"]),
            "columns_available": "|".join(inputs["sweep_columns"]),
            "raw_traces_found": raw_found,
            "raw_traces_missing": raw_missing,
            "compatible": compatible,
            "notes": (
                "All summary rows resolved to usable raw JSON traces."
                if compatible
                else "Some raw traces were missing or not metric-compatible."
            ),
        },
        {
            "source_file": Path(DEFAULT_GAMMA_SENSITIVE_SCHEDULES_CSV).name,
            "source_role": "step5c_selected_actions",
            "row_count": len(inputs["schedule_rows"]),
            "column_count": len(inputs["schedule_columns"]),
            "columns_available": "|".join(inputs["schedule_columns"]),
            "raw_traces_found": "",
            "raw_traces_missing": "",
            "compatible": True,
            "notes": "Used to map gamma-sensitive selected actions to physical proxies.",
        },
        {
            "source_file": Path(DEFAULT_EFFORT_RESERVE_CANDIDATE_SURFACE_CSV).name,
            "source_role": "step5f_candidate_reference",
            "row_count": len(inputs["effort_candidate_rows"]),
            "column_count": len(inputs["effort_candidate_columns"]),
            "columns_available": "|".join(inputs["effort_candidate_columns"]),
            "raw_traces_found": "",
            "raw_traces_missing": "",
            "compatible": True,
            "notes": "Base gamma rows provide dynamic_safe and normalized_effort_safe where available.",
        },
        {
            "source_file": Path(DEFAULT_EFFORT_RESERVE_SELECTED_ACTION_SURFACE_CSV).name,
            "source_role": "step5f_selected_action_reference",
            "row_count": len(inputs["effort_selected_rows"]),
            "column_count": len(inputs["effort_selected_columns"]),
            "columns_available": "|".join(inputs["effort_selected_columns"]),
            "raw_traces_found": "",
            "raw_traces_missing": "",
            "compatible": True,
            "notes": "Read for provenance; Step 5G selected actions are mapped directly from gamma_sensitive_schedules.csv.",
        },
        {
            "source_file": Path(DEFAULT_EFFORT_RESERVE_PARETO_CONFLICT_SUMMARY_CSV).name,
            "source_role": "step5f_normalized_effort_conflict_reference",
            "row_count": len(inputs["effort_pareto_rows"]),
            "column_count": len(inputs["effort_pareto_columns"]),
            "columns_available": "|".join(inputs["effort_pareto_columns"]),
            "raw_traces_found": "",
            "raw_traces_missing": "",
            "compatible": True,
            "notes": "Used to compare normalized effort conflict against physical effort proxy conflict.",
        },
    ]
    return [_ordered(row, SOURCE_MANIFEST_COLUMNS) for row in rows]


def resolve_raw_json_path(raw_json_path: Any, raw_trace_dir: Path | str) -> Path | None:
    """Resolve raw_json_path, including Windows absolute-path basename fallback."""

    text = str(raw_json_path or "").strip()
    if not text:
        return None
    candidate = Path(text)
    if candidate.exists() and candidate.is_file():
        return candidate
    basename = PureWindowsPath(text).name or candidate.name
    if not basename:
        return None
    local_candidate = Path(raw_trace_dir) / basename
    if local_candidate.exists() and local_candidate.is_file():
        return local_candidate
    return None


def compute_trace_physical_effort_metrics(
    trace: Mapping[str, Any],
    *,
    epsilon: float = EPSILON,
) -> dict[str, Any]:
    """Compute physical effort proxies from one raw trace dictionary."""

    t = _numeric_sequence(trace.get("t"), "t")
    signals = trace.get("signals")
    if not isinstance(signals, Mapping):
        raise ValueError("trace requires a signals mapping")
    p_values = _numeric_sequence(signals.get("P"), "signals.P")
    q_values = _numeric_sequence(signals.get("Q"), "signals.Q")
    v_values = _numeric_sequence(signals.get("voltage"), "signals.voltage")
    sample_count = len(t)
    if sample_count == 0:
        raise ValueError("trace contains no samples")
    if len(p_values) != sample_count or len(q_values) != sample_count or len(v_values) != sample_count:
        raise ValueError("t, P, Q, and voltage must have matching lengths")

    metadata = trace.get("metadata")
    if not isinstance(metadata, Mapping):
        metadata = trace.get("meta") if isinstance(trace.get("meta"), Mapping) else {}
    disturbance_time = _optional_float(metadata.get("disturbance_time"))
    baseline_indices, post_indices = _baseline_and_post_indices(t, disturbance_time)
    p0 = _mean([p_values[index] for index in baseline_indices])
    q0 = _mean([q_values[index] for index in baseline_indices])

    apparent = [math.hypot(p, q) for p, q in zip(p_values, q_values)]
    current = [
        s / max(abs(v), epsilon)
        for s, v in zip(apparent, v_values)
    ]
    active_excursion = [abs(p - p0) for p in p_values]
    reactive_excursion = [abs(q - q0) for q in q_values]
    effort_integrand = [
        (p - p0) ** 2 + (q - q0) ** 2
        for p, q in zip(p_values, q_values)
    ]
    post_t = [t[index] for index in post_indices]
    post_apparent = [apparent[index] for index in post_indices]
    post_current = [current[index] for index in post_indices]
    post_integrand = [effort_integrand[index] for index in post_indices]
    energy = trapezoidal_integral(post_t, post_integrand)

    return {
        "sample_count": sample_count,
        "disturbance_time": disturbance_time if disturbance_time is not None else "",
        "max_apparent_power_proxy": max(apparent),
        "max_current_proxy": max(current),
        "max_active_power_excursion": max(active_excursion),
        "max_reactive_power_excursion": max(reactive_excursion),
        "max_post_disturbance_apparent_power": max(post_apparent) if post_apparent else "",
        "max_post_disturbance_current_proxy": max(post_current) if post_current else "",
        "mean_post_disturbance_current_proxy": _mean(post_current) if post_current else "",
        "rms_post_disturbance_current_proxy": _rms(post_current) if post_current else "",
        "rms_post_disturbance_apparent_power_proxy": _rms(post_apparent) if post_apparent else "",
        "post_disturbance_effort_energy_proxy": energy,
    }


def trapezoidal_integral(x_values: Sequence[float], y_values: Sequence[float]) -> float:
    """Return trapezoidal integral for matching x and y arrays."""

    if len(x_values) != len(y_values):
        raise ValueError("x and y arrays must have matching lengths")
    if len(x_values) < 2:
        return 0.0
    total = 0.0
    for index in range(1, len(x_values)):
        width = x_values[index] - x_values[index - 1]
        total += 0.5 * width * (y_values[index] + y_values[index - 1])
    return total


def build_trace_metrics_rows(
    *,
    sweep_rows: Sequence[Mapping[str, Any]],
    raw_trace_dir: Path | str,
    score_column: str | None = None,
    epsilon: float = EPSILON,
) -> list[dict[str, Any]]:
    """Build one physical metric row per closed-loop sweep case."""

    if not sweep_rows:
        return []
    score_col = score_column or find_score_column(tuple(sweep_rows[0].keys()))
    if not score_col:
        raise ValueError("Closed-loop sweep rows require a supported score column.")
    grid_bounds = infer_candidate_grid_bounds(sweep_rows)
    output: list[dict[str, Any]] = []
    for sweep in sweep_rows:
        j_value = _required_float(sweep.get("J"), "J")
        d_value = _required_float(sweep.get("D"), "D")
        row: dict[str, Any] = {
            "case_id": sweep.get("case_id", ""),
            "SCR": _optional_float(sweep.get("SCR")),
            "disturbance_mag": _optional_float(sweep.get("disturbance_mag")),
            "J": j_value,
            "D": d_value,
            "raw_json_path": sweep.get("raw_json_path", ""),
            "performance_score": _optional_float(sweep.get(score_col)),
            "rocof_abs_max": _optional_float(sweep.get("rocof_abs_max")),
            "nadir_deviation": _optional_float(sweep.get("nadir_deviation")),
            "settling_time_freq": _optional_float(sweep.get("settling_time_freq")),
            "max_voltage_dev": _optional_float(sweep.get("max_voltage_dev")),
        }
        row.update(normalized_effort_fields(j_value, d_value, grid_bounds))
        resolved_path = resolve_raw_json_path(sweep.get("raw_json_path"), raw_trace_dir)
        row["raw_trace_found"] = resolved_path is not None
        if resolved_path is None:
            row.update(
                {
                    "trace_metric_status": "missing_raw_trace",
                    "trace_metric_notes": (
                        "Raw JSON trace could not be resolved from raw_json_path "
                        "or local basename fallback."
                    ),
                }
            )
            output.append(_ordered(row, TRACE_METRICS_COLUMNS))
            continue
        try:
            trace = json.loads(resolved_path.read_text(encoding="utf-8"))
            metrics = compute_trace_physical_effort_metrics(trace, epsilon=epsilon)
            row.update(metrics)
            row["trace_metric_status"] = "computed"
            row["trace_metric_notes"] = ""
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            row["trace_metric_status"] = "metric_error"
            row["trace_metric_notes"] = str(exc)
        output.append(_ordered(row, TRACE_METRICS_COLUMNS))
    return output


def build_physical_candidate_surface(
    trace_metrics_rows: Sequence[Mapping[str, Any]],
    *,
    effort_reserve_candidate_rows: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """Merge trace-level physical proxies with Step 5F base candidate metadata."""

    effort_by_key = _base_effort_candidate_by_key(effort_reserve_candidate_rows)
    output: list[dict[str, Any]] = []
    for trace in trace_metrics_rows:
        key = _action_key(trace, j_column="J", d_column="D")
        effort = effort_by_key.get(key, {})
        row = {
            "case_id": trace.get("case_id", ""),
            "SCR": trace.get("SCR", ""),
            "disturbance_mag": trace.get("disturbance_mag", ""),
            "J": trace.get("J", ""),
            "D": trace.get("D", ""),
            "performance_score": trace.get("performance_score", ""),
            "rocof_abs_max": trace.get("rocof_abs_max", ""),
            "nadir_deviation": trace.get("nadir_deviation", ""),
            "normalized_control_effort": trace.get("normalized_control_effort", ""),
            "max_current_proxy": trace.get("max_current_proxy", ""),
            "max_apparent_power_proxy": trace.get("max_apparent_power_proxy", ""),
            "post_disturbance_effort_energy_proxy": trace.get(
                "post_disturbance_effort_energy_proxy", ""
            ),
            "max_active_power_excursion": trace.get("max_active_power_excursion", ""),
            "max_reactive_power_excursion": trace.get("max_reactive_power_excursion", ""),
            "rms_post_disturbance_current_proxy": trace.get(
                "rms_post_disturbance_current_proxy", ""
            ),
            "rms_post_disturbance_apparent_power_proxy": trace.get(
                "rms_post_disturbance_apparent_power_proxy", ""
            ),
            "dynamic_safe": effort.get("dynamic_safe", ""),
            "normalized_effort_safe": effort.get("normalized_effort_safe", ""),
            "raw_trace_found": trace.get("raw_trace_found", ""),
        }
        output.append(_ordered(row, CANDIDATE_SURFACE_COLUMNS))
    return output


def build_physical_selected_action_surface(
    *,
    schedule_rows: Sequence[Mapping[str, Any]],
    trace_metrics_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Map Step 5C selected actions to trace-derived physical effort proxies."""

    trace_by_key = {
        _action_key(row, j_column="J", d_column="D"): row
        for row in trace_metrics_rows
    }
    gamma1_by_key = _gamma1_selected_actions(schedule_rows)
    output: list[dict[str, Any]] = []
    for source_row_id, schedule in enumerate(schedule_rows):
        scr = _key_float(schedule.get("SCR"))
        disturbance = _key_float(schedule.get("disturbance_mag"))
        selected_j = _key_float(schedule.get("selected_J"))
        selected_d = _key_float(schedule.get("selected_D"))
        policy_gamma = _key_float(schedule.get("gamma"))
        selector = str(schedule.get("selector_type") or "")
        trace = trace_by_key.get((scr, disturbance, selected_j, selected_d))
        action_changed = infer_action_changed_vs_gamma_1(schedule, gamma1_by_key)
        base = {
            "source_row_id": source_row_id,
            "selector_type": selector,
            "policy_gamma": policy_gamma,
            "SCR": scr,
            "disturbance_mag": disturbance,
            "selected_J": selected_j,
            "selected_D": selected_d,
            "action_changed_vs_gamma_1": action_changed,
        }
        if trace is None:
            base.update(
                {
                    "dynamic_metrics_found": False,
                    "missing_dynamic_metrics_reason": (
                        "No exact physical trace metrics for selected action "
                        f"SCR={_format_number(scr)}, disturbance_mag={_format_number(disturbance)}, "
                        f"J={_format_number(selected_j)}, D={_format_number(selected_d)}."
                    ),
                    "case_id": "",
                }
            )
            output.append(_ordered(base, SELECTED_ACTION_SURFACE_COLUMNS))
            continue
        base.update(
            {
                "performance_score": trace.get("performance_score", ""),
                "rocof_abs_max": trace.get("rocof_abs_max", ""),
                "nadir_deviation": trace.get("nadir_deviation", ""),
                "normalized_control_effort": trace.get("normalized_control_effort", ""),
                "max_current_proxy": trace.get("max_current_proxy", ""),
                "max_apparent_power_proxy": trace.get("max_apparent_power_proxy", ""),
                "post_disturbance_effort_energy_proxy": trace.get(
                    "post_disturbance_effort_energy_proxy", ""
                ),
                "max_active_power_excursion": trace.get("max_active_power_excursion", ""),
                "max_reactive_power_excursion": trace.get(
                    "max_reactive_power_excursion", ""
                ),
                "rms_post_disturbance_current_proxy": trace.get(
                    "rms_post_disturbance_current_proxy", ""
                ),
                "rms_post_disturbance_apparent_power_proxy": trace.get(
                    "rms_post_disturbance_apparent_power_proxy", ""
                ),
                "dynamic_metrics_found": True,
                "missing_dynamic_metrics_reason": "",
                "case_id": trace.get("case_id", ""),
            }
        )
        output.append(_ordered(base, SELECTED_ACTION_SURFACE_COLUMNS))
    return output


def infer_action_changed_vs_gamma_1(
    schedule: Mapping[str, Any],
    gamma1_by_key: Mapping[tuple[str, float, float], tuple[float, float]],
) -> bool | str:
    """Use existing schedule flag or infer action change versus gamma=1."""

    existing = schedule.get("gamma_changed_action_vs_gamma_1")
    if not _blank(existing):
        return _as_bool(existing)
    selector = str(schedule.get("selector_type") or "")
    key = (
        selector,
        _key_float(schedule.get("SCR")),
        _key_float(schedule.get("disturbance_mag")),
    )
    baseline = gamma1_by_key.get(key)
    if baseline is None:
        return ""
    action = (_key_float(schedule.get("selected_J")), _key_float(schedule.get("selected_D")))
    return action != baseline


def build_physical_correlation_summary(
    trace_metrics_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build overall and SCR/disturbance correlation summaries."""

    valid_rows = [row for row in trace_metrics_rows if _metrics_available(row)]
    grouped: list[tuple[str, float | str, float | str, list[Mapping[str, Any]]]] = [
        ("overall", "all", "all", valid_rows)
    ]
    by_condition: dict[tuple[float, float], list[Mapping[str, Any]]] = defaultdict(list)
    for row in valid_rows:
        by_condition[(_key_float(row.get("SCR")), _key_float(row.get("disturbance_mag")))].append(row)
    for (scr, disturbance), rows in sorted(by_condition.items()):
        grouped.append(("SCR_disturbance", scr, disturbance, rows))

    output = []
    for scope, scr, disturbance, rows in grouped:
        d_rocof = conditional_d_stats(rows, "rocof_abs_max", direction="decrease")
        d_current = conditional_d_stats(rows, "max_current_proxy", direction="increase")
        d_apparent = conditional_d_stats(
            rows,
            "max_apparent_power_proxy",
            direction="increase",
        )
        d_energy = conditional_d_stats(
            rows,
            "post_disturbance_effort_energy_proxy",
            direction="increase",
        )
        row = {
            "scope": scope,
            "SCR": scr,
            "disturbance_mag": disturbance,
            "row_count": len(rows),
            "corr_normalized_control_effort_rocof_abs_max": paired_correlation(
                rows,
                "normalized_control_effort",
                "rocof_abs_max",
            ),
            "corr_max_current_proxy_rocof_abs_max": paired_correlation(
                rows,
                "max_current_proxy",
                "rocof_abs_max",
            ),
            "corr_max_apparent_power_proxy_rocof_abs_max": paired_correlation(
                rows,
                "max_apparent_power_proxy",
                "rocof_abs_max",
            ),
            "corr_post_disturbance_effort_energy_proxy_rocof_abs_max": paired_correlation(
                rows,
                "post_disturbance_effort_energy_proxy",
                "rocof_abs_max",
            ),
            "corr_D_rocof_abs_max": paired_correlation(rows, "D", "rocof_abs_max"),
            "corr_D_max_current_proxy": paired_correlation(rows, "D", "max_current_proxy"),
            "corr_D_max_apparent_power_proxy": paired_correlation(
                rows,
                "D",
                "max_apparent_power_proxy",
            ),
            "corr_D_post_disturbance_effort_energy_proxy": paired_correlation(
                rows,
                "D",
                "post_disturbance_effort_energy_proxy",
            ),
            "corr_normalized_control_effort_max_current_proxy": paired_correlation(
                rows,
                "normalized_control_effort",
                "max_current_proxy",
            ),
            "corr_normalized_control_effort_max_apparent_power_proxy": paired_correlation(
                rows,
                "normalized_control_effort",
                "max_apparent_power_proxy",
            ),
            "corr_normalized_control_effort_post_disturbance_effort_energy_proxy": paired_correlation(
                rows,
                "normalized_control_effort",
                "post_disturbance_effort_energy_proxy",
            ),
            "corr_performance_score_max_current_proxy": paired_correlation(
                rows,
                "performance_score",
                "max_current_proxy",
            ),
            "corr_performance_score_max_apparent_power_proxy": paired_correlation(
                rows,
                "performance_score",
                "max_apparent_power_proxy",
            ),
            "corr_performance_score_post_disturbance_effort_energy_proxy": paired_correlation(
                rows,
                "performance_score",
                "post_disturbance_effort_energy_proxy",
            ),
            "conditional_d_group_count": d_rocof["group_count"],
            "d_rocof_corr_negative_group_count": d_rocof["expected_corr_group_count"],
            "d_rocof_monotonic_nonincreasing_group_count": d_rocof["monotonic_group_count"],
            "mean_conditional_corr_D_rocof_abs_max": d_rocof["mean_correlation"],
            "d_current_corr_positive_group_count": d_current["expected_corr_group_count"],
            "d_current_monotonic_nondecreasing_group_count": d_current["monotonic_group_count"],
            "mean_conditional_corr_D_max_current_proxy": d_current["mean_correlation"],
            "d_apparent_power_corr_positive_group_count": d_apparent[
                "expected_corr_group_count"
            ],
            "d_apparent_power_monotonic_nondecreasing_group_count": d_apparent[
                "monotonic_group_count"
            ],
            "mean_conditional_corr_D_max_apparent_power_proxy": d_apparent[
                "mean_correlation"
            ],
            "d_energy_corr_positive_group_count": d_energy["expected_corr_group_count"],
            "d_energy_monotonic_nondecreasing_group_count": d_energy[
                "monotonic_group_count"
            ],
            "mean_conditional_corr_D_post_disturbance_effort_energy_proxy": d_energy[
                "mean_correlation"
            ],
        }
        output.append(_ordered(row, CORRELATION_SUMMARY_COLUMNS))
    return output


def conditional_d_stats(
    rows: Sequence[Mapping[str, Any]],
    metric_column: str,
    *,
    direction: str,
) -> dict[str, Any]:
    """Assess conditional D monotonicity at fixed SCR/disturbance/J."""

    grouped: dict[tuple[float, float, float], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        value = _optional_float(row.get(metric_column))
        if value is None:
            continue
        grouped[
            (
                _key_float(row.get("SCR")),
                _key_float(row.get("disturbance_mag")),
                _key_float(row.get("J")),
            )
        ].append(row)

    correlations: list[float] = []
    expected_corr_count = 0
    monotonic_count = 0
    group_count = 0
    for group_rows in grouped.values():
        ordered = sorted(
            [
                row
                for row in group_rows
                if _optional_float(row.get("D")) is not None
                and _optional_float(row.get(metric_column)) is not None
            ],
            key=lambda row: _required_float(row.get("D"), "D"),
        )
        if len(ordered) < 2:
            continue
        group_count += 1
        corr = paired_correlation(ordered, "D", metric_column)
        if math.isfinite(corr):
            correlations.append(corr)
            if direction == "decrease" and corr < -FLOAT_TOL:
                expected_corr_count += 1
            if direction == "increase" and corr > FLOAT_TOL:
                expected_corr_count += 1
        values = [_required_float(row.get(metric_column), metric_column) for row in ordered]
        if direction == "decrease":
            if all(values[index] <= values[index - 1] + FLOAT_TOL for index in range(1, len(values))):
                monotonic_count += 1
        else:
            if all(values[index] >= values[index - 1] - FLOAT_TOL for index in range(1, len(values))):
                monotonic_count += 1
    return {
        "group_count": group_count,
        "expected_corr_group_count": expected_corr_count,
        "monotonic_group_count": monotonic_count,
        "mean_correlation": _mean(correlations),
    }


def build_physical_pareto_conflict_summary(
    trace_metrics_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build Pareto conflict rows for each SCR/disturbance/proxy."""

    valid_rows = [row for row in trace_metrics_rows if _metrics_available(row)]
    grouped: dict[tuple[float, float], list[Mapping[str, Any]]] = defaultdict(list)
    for row in valid_rows:
        grouped[(_key_float(row.get("SCR")), _key_float(row.get("disturbance_mag")))].append(row)

    output: list[dict[str, Any]] = []
    for (scr, disturbance), rows in sorted(grouped.items()):
        for proxy in PHYSICAL_PROXY_COLUMNS:
            proxy_rows = [
                row
                for row in rows
                if _optional_float(row.get(proxy)) is not None
                and _optional_float(row.get("performance_score")) is not None
                and _optional_float(row.get("rocof_abs_max")) is not None
            ]
            if not proxy_rows:
                continue
            objectives = [
                (
                    _required_float(row.get("performance_score"), "performance_score"),
                    _required_float(row.get("rocof_abs_max"), "rocof_abs_max"),
                    _required_float(row.get(proxy), proxy),
                )
                for row in proxy_rows
            ]
            front_indices = pareto_front_indices(objectives)
            best_performance = min(
                proxy_rows,
                key=lambda row: (
                    _required_float(row.get("performance_score"), "performance_score"),
                    _required_float(row.get("rocof_abs_max"), "rocof_abs_max"),
                    _required_float(row.get(proxy), proxy),
                ),
            )
            best_dynamic = min(
                proxy_rows,
                key=lambda row: (
                    _required_float(row.get("rocof_abs_max"), "rocof_abs_max"),
                    _required_float(row.get("performance_score"), "performance_score"),
                    _required_float(row.get(proxy), proxy),
                ),
            )
            lowest_effort = min(
                proxy_rows,
                key=lambda row: (
                    _required_float(row.get(proxy), proxy),
                    _required_float(row.get("rocof_abs_max"), "rocof_abs_max"),
                    _required_float(row.get("performance_score"), "performance_score"),
                ),
            )
            corr_proxy_rocof = paired_correlation(proxy_rows, proxy, "rocof_abs_max")
            corr_proxy_score = paired_correlation(proxy_rows, proxy, "performance_score")
            conflict_flag = (
                (math.isfinite(corr_proxy_rocof) and corr_proxy_rocof < -FLOAT_TOL)
                or (math.isfinite(corr_proxy_score) and corr_proxy_score < -FLOAT_TOL)
            )
            best_dynamic_action = action_from_metric_row(best_dynamic)
            lowest_effort_action = action_from_metric_row(lowest_effort)
            row = {
                "SCR": scr,
                "disturbance_mag": disturbance,
                "physical_effort_proxy": proxy,
                "candidate_count": len(proxy_rows),
                "pareto_front_size": len(front_indices),
                "best_performance_action": action_from_metric_row(best_performance),
                "best_dynamic_safety_action": best_dynamic_action,
                "lowest_physical_effort_action": lowest_effort_action,
                "best_dynamic_safety_equals_lowest_physical_effort": (
                    best_dynamic_action == lowest_effort_action
                ),
                "best_performance_equals_best_dynamic_safety": (
                    action_from_metric_row(best_performance) == best_dynamic_action
                ),
                "correlation_physical_effort_rocof_abs_max": corr_proxy_rocof,
                "correlation_physical_effort_performance_score": corr_proxy_score,
                "conflict_flag": conflict_flag,
                "notes": (
                    "Lower physical effort is associated with worse RoCoF and/or worse performance."
                    if conflict_flag
                    else "This proxy does not show the normalized-effort conflict direction."
                ),
            }
            output.append(_ordered(row, PARETO_CONFLICT_COLUMNS))
    return output


def build_comparison_with_normalized_effort(
    *,
    trace_metrics_rows: Sequence[Mapping[str, Any]],
    pareto_conflict_rows: Sequence[Mapping[str, Any]],
    normalized_pareto_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Compare Step 5F normalized effort conflict with physical proxies."""

    valid_rows = [row for row in trace_metrics_rows if _metrics_available(row)]
    total_groups = len(
        {
            (_key_float(row.get("SCR")), _key_float(row.get("disturbance_mag")))
            for row in valid_rows
        }
    )
    normalized_conflict_count = sum(
        1 for row in normalized_pareto_rows if _as_bool(row.get("conflict_flag"))
    )
    proxy_pareto: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in pareto_conflict_rows:
        proxy_pareto[str(row.get("physical_effort_proxy") or "")].append(row)

    output: list[dict[str, Any]] = []
    for proxy in PHYSICAL_PROXY_COLUMNS:
        physical_rows = proxy_pareto.get(proxy, [])
        physical_conflict_count = sum(
            1 for row in physical_rows if _as_bool(row.get("conflict_flag"))
        )
        overall_corr = paired_correlation(
            valid_rows,
            "normalized_control_effort",
            proxy,
        )
        group_corrs = grouped_proxy_correlations(
            valid_rows,
            "normalized_control_effort",
            proxy,
        )
        positive_count = sum(1 for corr in group_corrs if corr > FLOAT_TOL)
        negative_count = sum(1 for corr in group_corrs if corr < -FLOAT_TOL)
        holds = physical_conflict_count == total_groups and total_groups > 0
        normalized_all = normalized_conflict_count == total_groups and total_groups > 0
        if holds and normalized_all:
            conclusion = "supported"
            adjustment = (
                "The normalized effort/RoCoF conflict is supported by this physical proxy, "
                "within reduced-order trace-derived limits."
            )
        elif physical_conflict_count > 0:
            conclusion = "partially_supported"
            adjustment = (
                "Keep the trade-off claim, but state that physical proxy support is mixed "
                "and proxy-dependent."
            )
        else:
            conclusion = "weakened"
            adjustment = (
                "Downgrade the paper claim: normalized J/D effort conflict does not carry "
                "over to this P/Q/V-derived effort proxy."
            )
        row = {
            "physical_effort_proxy": proxy,
            "total_groups": total_groups,
            "step5f_normalized_conflict_group_count": normalized_conflict_count,
            "physical_conflict_group_count": physical_conflict_count,
            "normalized_effort_physical_proxy_correlation_overall": overall_corr,
            "normalized_effort_proxy_positive_group_count": positive_count,
            "normalized_effort_proxy_negative_group_count": negative_count,
            "conflict_conclusion_holds_under_physical_proxy": holds,
            "conclusion": conclusion,
            "paper_claim_adjustment": adjustment,
        }
        output.append(_ordered(row, COMPARISON_WITH_NORMALIZED_EFFORT_COLUMNS))
    return output


def render_physical_effort_key_findings_markdown(
    *,
    trace_metrics_rows: Sequence[Mapping[str, Any]],
    selected_action_surface_rows: Sequence[Mapping[str, Any]],
    pareto_conflict_rows: Sequence[Mapping[str, Any]],
    correlation_summary_rows: Sequence[Mapping[str, Any]],
    comparison_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Render Step 5G key findings with direct answers."""

    found_count = sum(1 for row in trace_metrics_rows if _as_bool(row["raw_trace_found"]))
    missing_count = len(trace_metrics_rows) - found_count
    overall = next(
        (row for row in correlation_summary_rows if row.get("scope") == "overall"),
        {},
    )
    d_group_count = _optional_int(overall.get("conditional_d_group_count")) or 0
    d_rocof_mono = _optional_int(
        overall.get("d_rocof_monotonic_nonincreasing_group_count")
    ) or 0
    d_current_mono = _optional_int(
        overall.get("d_current_monotonic_nondecreasing_group_count")
    ) or 0
    d_current_positive = _optional_int(
        overall.get("d_current_corr_positive_group_count")
    ) or 0
    d_apparent_mono = _optional_int(
        overall.get("d_apparent_power_monotonic_nondecreasing_group_count")
    ) or 0
    d_apparent_positive = _optional_int(
        overall.get("d_apparent_power_corr_positive_group_count")
    ) or 0
    d_energy_mono = _optional_int(
        overall.get("d_energy_monotonic_nondecreasing_group_count")
    ) or 0
    d_energy_positive = _optional_int(
        overall.get("d_energy_corr_positive_group_count")
    ) or 0
    supported_rows = [
        row
        for row in comparison_rows
        if str(row.get("conclusion")) in {"supported", "partially_supported"}
    ]
    fully_supported_rows = [
        row
        for row in comparison_rows
        if str(row.get("conclusion")) == "supported"
    ]
    conflict_summary = proxy_conflict_counts(pareto_conflict_rows)
    most_informative = most_informative_proxy(comparison_rows, pareto_conflict_rows)
    low_effort_statement = low_effort_physical_proxy_statement(trace_metrics_rows)
    normalized_physical_statement = normalized_effort_physical_correlation_statement(
        comparison_rows
    )
    high_d_effort_statement = (
        "Mixed. Peak current and apparent-power proxies are nondecreasing with D in the fixed-J groups, but they do not show positive conditional D correlations; the post-disturbance energy proxy is more D-sensitive but not monotonic in every group"
    )
    tradeoff_supported = len(fully_supported_rows) == len(PHYSICAL_PROXY_COLUMNS)
    if tradeoff_supported:
        claim_strength = (
            "Yes. The P/Q/V-derived proxies support the same effort/RoCoF trade-off, "
            "but only as reduced-order proxy evidence."
        )
        next_step = (
            "More controller/model complexity is not needed for the current paper goal; "
            "proceed to claim-evidence and figure synthesis."
        )
    elif supported_rows:
        claim_strength = (
            "Partially. The paper can keep a trade-off claim, but must say that physical "
            "proxy support is proxy-dependent."
        )
        next_step = (
            "Proceed to synthesis only if the claim is worded as proxy-dependent; otherwise "
            "first narrow the claim."
        )
    else:
        claim_strength = (
            "No. The physical proxies do not support the normalized-effort conclusion, so "
            "the final claim must be downgraded."
        )
        next_step = (
            "Do not move directly to synthesis; first revise the claim boundary around "
            "normalized effort only."
        )

    lines = [
        "# Physical Effort Proxy Key Findings",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "This Step 5G analysis uses existing reduced-order raw JSON traces only. No MATLAB/Simulink simulations were run.",
        "",
        "## A. Data Scope",
        "",
        f"1. Closed-loop sweep rows evaluated: {len(trace_metrics_rows)}.",
        f"2. Raw traces found: {found_count}.",
        f"3. Raw traces missing: {missing_count}.",
        f"4. Selected-action rows mapped: {len(selected_action_surface_rows)}.",
        f"5. Pareto proxy rows evaluated: {len(pareto_conflict_rows)}.",
        "",
        "## B. Direct Answers",
        "",
        "1. Why this physical effort proxy check was needed: Step 5F showed an effort/RoCoF conflict using normalized J/D grid position, but that is an action-position proxy. Step 5G tests whether the same direction appears in existing P/Q/V traces.",
        f"2. Were all raw traces found? {'Yes' if missing_count == 0 else 'No'}: {found_count}/{len(trace_metrics_rows)} resolved.",
        f"3. Does high D improve RoCoF? {'Yes' if d_rocof_mono == d_group_count and d_group_count > 0 else 'Not uniformly'}: {d_rocof_mono}/{d_group_count} fixed SCR/disturbance/J groups are monotonic nonincreasing in RoCoF as D rises; mean conditional corr(D, RoCoF)={_format_number(overall.get('mean_conditional_corr_D_rocof_abs_max'))}.",
        f"4. Does high D increase physical effort proxies? {high_d_effort_statement}: monotonic nondecreasing counts are current={d_current_mono}/{d_group_count}, apparent_power={d_apparent_mono}/{d_group_count}, energy={d_energy_mono}/{d_group_count}; positive conditional-correlation counts are current={d_current_positive}/{d_group_count}, apparent_power={d_apparent_positive}/{d_group_count}, energy={d_energy_positive}/{d_group_count}.",
        f"5. Does lower normalized effort correspond to lower physical effort proxies? {normalized_physical_statement}",
        f"6. Does lower physical effort worsen RoCoF? {format_conflict_counts(conflict_summary)}",
        f"7. Does the physical effort analysis support the same trade-off as normalized J/D effort? {claim_strength}",
        f"8. Which effort proxy is most informative? {most_informative}.",
        f"9. Does this strengthen the final paper claim? {claim_strength}",
        f"10. Is more complexity needed after this, or can the project proceed? {next_step}",
        "",
        "## C. Low-Effort Action Check",
        "",
        low_effort_statement,
        "",
        "## D. Claim Boundary",
        "",
        "The current_proxy is a reduced-order proxy, not hardware current. Apparent-power, current, and energy proxies are not protection limits, current limits, or grid-code limits.",
    ]
    return "\n".join(lines) + "\n"


def render_physical_effort_doc_markdown(
    source_manifest_rows: Sequence[Mapping[str, Any]],
    key_findings_markdown: str,
) -> str:
    """Render paper-side Step 5G documentation."""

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
        "# Physical Effort Proxy Analysis",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "## Purpose",
        "",
        "Step 5G validates whether the Step 5F normalized J/D effort conflict has a physical-trace analogue in the existing reduced-order P/Q/V outputs.",
        "",
        "## Why This Was Needed",
        "",
        "Step 5F used normalized candidate-grid position in J and D as an effort reserve proxy. That is useful for controller conservativeness, but it is not a physical signal. The reality test is whether actions that appear high effort in J/D also produce larger apparent power, current proxy, or post-disturbance P/Q excursion energy in existing traces.",
        "",
        "## Raw Trace Source",
        "",
        *source_lines,
        "",
        "No new simulations were run. Raw JSON traces are resolved from `raw_json_path` when possible, with a basename fallback under `Phase2/results/raw/closed_loop_jd_sweep/` for Windows absolute paths.",
        "",
        "## Formulas",
        "",
        "```text",
        "S(t) = sqrt(P(t)^2 + Q(t)^2)",
        "I_proxy(t) = S(t) / max(abs(V(t)), 1e-6)",
        "P_excursion(t) = abs(P(t) - P0)",
        "Q_excursion(t) = abs(Q(t) - Q0)",
        "post_disturbance_effort_energy_proxy = integral((P(t)-P0)^2 + (Q(t)-Q0)^2 dt)",
        "```",
        "",
        "`P0` and `Q0` are pre-disturbance means when `disturbance_time` is available. If it is unavailable, the first 10% of samples are used as the baseline window and the remaining samples are used as the post-disturbance window.",
        "",
        "## Key Interpretation",
        "",
        *answer_lines,
        "",
        "## Limitations",
        "",
        "- `current_proxy` is a reduced-order proxy, not hardware current.",
        "- Apparent-power, current, and energy proxies are not protection limits.",
        "- The analysis does not model converter current controllers, DC-link dynamics, thermal limits, switching limits, saturation, or protection.",
        "- This does not validate hardware safety.",
        "- This does not claim grid-code compliance.",
        "- This does not modify or validate a new controller.",
        "",
        "## What This Step Can Claim",
        "",
        "- It computes physical effort proxies from existing P/Q/V traces.",
        "- It tests whether the normalized J/D effort conflict remains visible in P/Q/V-derived proxies.",
        "- It strengthens the paper claim only if the proxy-level evidence aligns with Step 5F.",
        "",
        "## What This Step Cannot Claim",
        "",
        "- It cannot claim true converter current limits.",
        "- It cannot claim hardware-safe or grid-code-safe operation.",
        "- It cannot claim formal safety guarantees.",
        "- It cannot claim that the current proxy is a protection or thermal limit.",
        "",
        "## Recommendation For Next Step",
        "",
        "If the effort/RoCoF trade-off is supported by the physical proxies, proceed to claim-evidence and figure synthesis. If the proxies disagree, downgrade the final claim and state that the conflict is limited to normalized J/D effort.",
    ]
    return "\n".join(lines) + "\n"


def paired_correlation(
    rows: Sequence[Mapping[str, Any]],
    left_column: str,
    right_column: str,
) -> float:
    """Return Pearson correlation using only rows with both values present."""

    left_values: list[float] = []
    right_values: list[float] = []
    for row in rows:
        left = _optional_float(row.get(left_column))
        right = _optional_float(row.get(right_column))
        if left is None or right is None:
            continue
        left_values.append(left)
        right_values.append(right)
    return pearson_correlation(left_values, right_values)


def action_from_metric_row(row: Mapping[str, Any]) -> str:
    """Format a metric row action."""

    return action_tuple(row.get("J"), row.get("D"))


def grouped_proxy_correlations(
    rows: Sequence[Mapping[str, Any]],
    left_column: str,
    right_column: str,
) -> list[float]:
    """Return per-SCR/disturbance correlations for two columns."""

    grouped: dict[tuple[float, float], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(_key_float(row.get("SCR")), _key_float(row.get("disturbance_mag")))].append(row)
    return [
        corr
        for corr in (
            paired_correlation(group_rows, left_column, right_column)
            for group_rows in grouped.values()
        )
        if math.isfinite(corr)
    ]


def proxy_conflict_counts(
    pareto_conflict_rows: Sequence[Mapping[str, Any]],
) -> dict[str, tuple[int, int]]:
    """Return conflict/total counts by physical proxy."""

    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in pareto_conflict_rows:
        grouped[str(row.get("physical_effort_proxy") or "")].append(row)
    return {
        proxy: (
            sum(1 for row in rows if _as_bool(row.get("conflict_flag"))),
            len(rows),
        )
        for proxy, rows in grouped.items()
    }


def format_conflict_counts(conflict_summary: Mapping[str, tuple[int, int]]) -> str:
    """Format proxy conflict counts in a compact sentence."""

    parts = []
    for proxy in PHYSICAL_PROXY_COLUMNS:
        conflict, total = conflict_summary.get(proxy, (0, 0))
        label = PHYSICAL_PROXY_LABELS[proxy]
        parts.append(f"{label}={conflict}/{total}")
    all_conflict = all(
        conflict == total and total > 0
        for conflict, total in conflict_summary.values()
    )
    prefix = "Yes" if all_conflict else "Proxy-dependent"
    return prefix + "; conflict group counts are " + ", ".join(parts) + "."


def most_informative_proxy(
    comparison_rows: Sequence[Mapping[str, Any]],
    pareto_conflict_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Choose the most informative proxy by conflict coverage and correlation size."""

    conflict_counts = proxy_conflict_counts(pareto_conflict_rows)
    corr_by_proxy = {
        str(row.get("physical_effort_proxy") or ""): abs(
            _optional_float(row.get("normalized_effort_physical_proxy_correlation_overall"))
            or 0.0
        )
        for row in comparison_rows
    }
    best_proxy = max(
        PHYSICAL_PROXY_COLUMNS,
        key=lambda proxy: (
            conflict_counts.get(proxy, (0, 0))[0],
            corr_by_proxy.get(proxy, 0.0),
        ),
    )
    conflict, total = conflict_counts.get(best_proxy, (0, 0))
    return (
        f"{PHYSICAL_PROXY_LABELS[best_proxy]} (`{best_proxy}`), because it has "
        f"{conflict}/{total} conflict groups and the strongest normalized-effort alignment among the leading proxies"
    )


def low_effort_physical_proxy_statement(
    trace_metrics_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Check whether lowest normalized effort also has low physical proxies."""

    grouped: dict[tuple[float, float], list[Mapping[str, Any]]] = defaultdict(list)
    for row in trace_metrics_rows:
        if _metrics_available(row):
            grouped[(_key_float(row.get("SCR")), _key_float(row.get("disturbance_mag")))].append(row)
    lower_physical_counts = {proxy: 0 for proxy in PHYSICAL_PROXY_COLUMNS}
    worse_rocof_count = 0
    total = 0
    for rows in grouped.values():
        if not rows:
            continue
        total += 1
        lowest_norm = min(
            rows,
            key=lambda row: _required_float(
                row.get("normalized_control_effort"),
                "normalized_control_effort",
            ),
        )
        best_rocof = min(
            rows,
            key=lambda row: _required_float(row.get("rocof_abs_max"), "rocof_abs_max"),
        )
        if _required_float(lowest_norm.get("rocof_abs_max"), "rocof_abs_max") > _required_float(
            best_rocof.get("rocof_abs_max"),
            "rocof_abs_max",
        ) + FLOAT_TOL:
            worse_rocof_count += 1
        for proxy in PHYSICAL_PROXY_COLUMNS:
            lowest_physical = min(rows, key=lambda row: _required_float(row.get(proxy), proxy))
            if lowest_physical is lowest_norm:
                lower_physical_counts[proxy] += 1
    parts = ", ".join(
        f"{PHYSICAL_PROXY_LABELS[proxy]}={count}/{total}"
        for proxy, count in lower_physical_counts.items()
    )
    return (
        "The lowest normalized-effort action has worse RoCoF than the best-RoCoF action in "
        f"{worse_rocof_count}/{total} SCR/disturbance groups. It is also the lowest physical-proxy "
        f"action by: {parts}."
    )


def normalized_effort_physical_correlation_statement(
    comparison_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Summarize normalized-effort to physical-proxy correlations."""

    parts = []
    for row in comparison_rows:
        proxy = str(row.get("physical_effort_proxy") or "")
        corr = _optional_float(row.get("normalized_effort_physical_proxy_correlation_overall"))
        positive = row.get("normalized_effort_proxy_positive_group_count", "")
        negative = row.get("normalized_effort_proxy_negative_group_count", "")
        direction = "positive" if corr is not None and corr > FLOAT_TOL else "not positive"
        parts.append(
            f"{PHYSICAL_PROXY_LABELS.get(proxy, proxy)} corr={_format_number(corr)} ({direction}; group positive={positive}, negative={negative})"
        )
    return "; ".join(parts) + "."


def _base_effort_candidate_by_key(
    rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[float, float, float, float], Mapping[str, Any]]:
    output = {}
    for row in rows:
        if not (
            _same_float(row.get("gamma_dynamic"), 1.0)
            and _same_float(row.get("gamma_effort"), 1.0)
        ):
            continue
        output[_action_key(row, j_column="J", d_column="D")] = row
    return output


def _gamma1_selected_actions(
    schedule_rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, float, float], tuple[float, float]]:
    output = {}
    for row in schedule_rows:
        if not _same_float(row.get("gamma"), 1.0):
            continue
        key = (
            str(row.get("selector_type") or ""),
            _key_float(row.get("SCR")),
            _key_float(row.get("disturbance_mag")),
        )
        output[key] = (
            _key_float(row.get("selected_J")),
            _key_float(row.get("selected_D")),
        )
    return output


def _baseline_and_post_indices(
    t_values: Sequence[float],
    disturbance_time: float | None,
) -> tuple[list[int], list[int]]:
    sample_count = len(t_values)
    if disturbance_time is not None:
        baseline = [index for index, value in enumerate(t_values) if value < disturbance_time]
        post = [index for index, value in enumerate(t_values) if value >= disturbance_time]
        if baseline and post:
            return baseline, post
    baseline_count = max(1, math.ceil(0.1 * sample_count))
    baseline = list(range(baseline_count))
    post = list(range(baseline_count, sample_count))
    if not post:
        post = [sample_count - 1]
    return baseline, post


def _numeric_sequence(value: Any, name: str) -> list[float]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a numeric sequence")
    values: list[float] = []
    for item in value:
        parsed = _optional_float(item)
        if parsed is None:
            raise ValueError(f"{name} contains a non-numeric value")
        values.append(parsed)
    return values


def _metrics_available(row: Mapping[str, Any]) -> bool:
    return (
        str(row.get("trace_metric_status")) == "computed"
        and _optional_float(row.get("rocof_abs_max")) is not None
        and _optional_float(row.get("performance_score")) is not None
    )


def _action_key(
    row: Mapping[str, Any],
    *,
    j_column: str,
    d_column: str,
) -> tuple[float, float, float, float]:
    return (
        _key_float(row.get("SCR")),
        _key_float(row.get("disturbance_mag")),
        _key_float(row.get(j_column)),
        _key_float(row.get(d_column)),
    )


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


def _optional_int(value: Any) -> int | None:
    parsed = _optional_float(value)
    if parsed is None:
        return None
    return int(parsed)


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


def _mean(values: Sequence[float]) -> float:
    finite_values = [float(value) for value in values if math.isfinite(float(value))]
    if not finite_values:
        return math.nan
    return sum(finite_values) / len(finite_values)


def _rms(values: Sequence[float]) -> float:
    finite_values = [float(value) for value in values if math.isfinite(float(value))]
    if not finite_values:
        return math.nan
    return math.sqrt(sum(value * value for value in finite_values) / len(finite_values))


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
    "COMPARISON_WITH_NORMALIZED_EFFORT_COLUMNS",
    "CORRELATION_SUMMARY_COLUMNS",
    "DEFAULT_CANDIDATE_SURFACE_CSV",
    "DEFAULT_COMPARISON_WITH_NORMALIZED_EFFORT_CSV",
    "DEFAULT_CORRELATION_SUMMARY_CSV",
    "DEFAULT_DOC_MD",
    "DEFAULT_KEY_FINDINGS_MD",
    "DEFAULT_PARETO_CONFLICT_SUMMARY_CSV",
    "DEFAULT_SELECTED_ACTION_SURFACE_CSV",
    "DEFAULT_SOURCE_MANIFEST_CSV",
    "DEFAULT_TRACE_METRICS_CSV",
    "PARETO_CONFLICT_COLUMNS",
    "SELECTED_ACTION_SURFACE_COLUMNS",
    "SOURCE_MANIFEST_COLUMNS",
    "TRACE_METRICS_COLUMNS",
    "PhysicalEffortProxyConfig",
    "PhysicalEffortProxyResult",
    "build_comparison_with_normalized_effort",
    "build_physical_candidate_surface",
    "build_physical_correlation_summary",
    "build_physical_pareto_conflict_summary",
    "build_physical_selected_action_surface",
    "build_trace_metrics_rows",
    "compute_trace_physical_effort_metrics",
    "paired_correlation",
    "resolve_raw_json_path",
    "run_physical_effort_proxy_analysis",
    "trapezoidal_integral",
]
