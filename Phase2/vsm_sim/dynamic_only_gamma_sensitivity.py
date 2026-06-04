"""Pure-Python dynamic-only gamma sensitivity diagnostics.

This module uses existing closed-loop J/D sweep CSV outputs only. It does not
import MATLAB tooling, run Simulink, or change controller behavior.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


PHASE2_DIR = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PHASE2_DIR / "results" / "local_gamma_recheck_split_v2"
DEFAULT_CANDIDATE_CSV = DEFAULT_OUTPUT_DIR / "closed_loop_jd_sweep_summary.csv"
DEFAULT_GAMMA_RESULTS_CSV = (
    DEFAULT_OUTPUT_DIR / "gamma_tradeoff_evaluated_results.csv"
)

EVALUATED_RESULTS_FILENAME = "gamma_dynamic_only_evaluated_results.csv"
SUMMARY_BY_SELECTOR_GAMMA_FILENAME = (
    "gamma_dynamic_only_summary_by_selector_gamma.csv"
)
PAIRWISE_VS_GAMMA1_FILENAME = "gamma_dynamic_only_pairwise_vs_gamma1.csv"
SLOPE_SUMMARY_FILENAME = "gamma_dynamic_only_slope_summary.csv"
KEY_FINDINGS_FILENAME = "gamma_dynamic_only_key_findings.md"

FLOAT_TOLERANCE = 1e-12
BASELINE_GAMMA = 1.0

DYNAMIC_METRICS: tuple[str, ...] = (
    "rocof_abs_max",
    "nadir_deviation",
    "settling_time_freq",
    "max_voltage_dev",
)
FREQUENCY_METRICS: tuple[str, ...] = (
    "rocof_abs_max",
    "nadir_deviation",
)

NORM_COLUMNS: tuple[str, ...] = tuple(f"norm_{metric}" for metric in DYNAMIC_METRICS)
ZERO_RANGE_COLUMNS: tuple[str, ...] = tuple(
    f"zero_range_{metric}" for metric in DYNAMIC_METRICS
)

REQUIRED_CANDIDATE_COLUMNS: frozenset[str] = frozenset(
    {
        "SCR",
        "disturbance_mag",
        "J",
        "D",
        *DYNAMIC_METRICS,
    }
)
REQUIRED_GAMMA_COLUMNS: frozenset[str] = frozenset(
    {
        "selector_type",
        "SCR",
        "disturbance_mag",
        "gamma",
        "selected_J",
        "selected_D",
        "normalized_control_effort",
    }
)

EVALUATED_COLUMNS: tuple[str, ...] = (
    "selector_type",
    "SCR",
    "disturbance_mag",
    "gamma",
    "selected_J",
    "selected_D",
    "normalized_control_effort",
    "rocof_abs_max",
    "nadir_deviation",
    "settling_time_freq",
    "max_voltage_dev",
    "norm_rocof_abs_max",
    "norm_nadir_deviation",
    "norm_settling_time_freq",
    "norm_max_voltage_dev",
    "dynamic_only_score",
    "frequency_only_score",
    "zero_range_rocof_abs_max",
    "zero_range_nadir_deviation",
    "zero_range_settling_time_freq",
    "zero_range_max_voltage_dev",
    "candidate_count_for_scenario",
    "dynamic_result_id",
    "status",
)

SUMMARY_BY_SELECTOR_GAMMA_COLUMNS: tuple[str, ...] = (
    "selector_type",
    "gamma",
    "row_count",
    "mean_dynamic_only_score",
    "mean_frequency_only_score",
    "mean_rocof_abs_max",
    "mean_nadir_deviation",
    "mean_settling_time_freq",
    "mean_max_voltage_dev",
    "mean_selected_J",
    "mean_selected_D",
    "mean_normalized_control_effort",
)

PAIRWISE_COLUMNS: tuple[str, ...] = (
    "selector_type",
    "SCR",
    "disturbance_mag",
    "gamma",
    "baseline_gamma",
    "delta_dynamic_only_score",
    "delta_frequency_only_score",
    "delta_rocof_abs_max",
    "delta_nadir_deviation",
    "delta_settling_time_freq",
    "delta_max_voltage_dev",
    "delta_selected_J",
    "delta_selected_D",
    "delta_normalized_control_effort",
)

SLOPE_SUMMARY_COLUMNS: tuple[str, ...] = (
    "row_type",
    "selector_type",
    "SCR",
    "disturbance_mag",
    "row_count",
    "gamma_count",
    "dynamic_only_score_slope",
    "dynamic_only_score_slope_direction",
    "frequency_only_score_slope",
    "frequency_only_score_slope_direction",
    "dynamic_only_positive_slope_count",
    "dynamic_only_negative_slope_count",
    "dynamic_only_flat_slope_count",
    "frequency_only_positive_slope_count",
    "frequency_only_negative_slope_count",
    "frequency_only_flat_slope_count",
)


@dataclass(frozen=True)
class DynamicOnlyGammaSensitivityConfig:
    """Input and output paths for dynamic-only gamma sensitivity analysis."""

    candidate_csv: Path | str = DEFAULT_CANDIDATE_CSV
    gamma_results_csv: Path | str = DEFAULT_GAMMA_RESULTS_CSV
    output_dir: Path | str = DEFAULT_OUTPUT_DIR
    allow_overwrite_result_files: bool = False


@dataclass(frozen=True)
class DynamicOnlyGammaSensitivityResult:
    """In-memory dynamic-only gamma sensitivity outputs."""

    evaluated_rows: list[dict[str, Any]]
    summary_by_selector_gamma_rows: list[dict[str, Any]]
    pairwise_vs_gamma1_rows: list[dict[str, Any]]
    slope_summary_rows: list[dict[str, Any]]
    key_findings_markdown: str
    output_paths: dict[str, Path]


def run_dynamic_only_gamma_sensitivity(
    config: DynamicOnlyGammaSensitivityConfig | None = None,
) -> DynamicOnlyGammaSensitivityResult:
    """Run dynamic-only materialization, summaries, pairwise deltas, and writes."""

    cfg = config or DynamicOnlyGammaSensitivityConfig()
    paths = output_paths(cfg.output_dir)
    if not cfg.allow_overwrite_result_files:
        existing = [path for path in paths.values() if path.exists()]
        if existing:
            names = ", ".join(_display_path(path) for path in existing)
            raise FileExistsError(
                "Refusing to overwrite existing dynamic-only result files: "
                + names
            )

    candidate_rows, candidate_columns = read_csv_rows(cfg.candidate_csv)
    gamma_rows, gamma_columns = read_csv_rows(cfg.gamma_results_csv)
    validate_columns(
        candidate_columns,
        REQUIRED_CANDIDATE_COLUMNS,
        "candidate J/D sweep CSV",
    )
    validate_columns(
        gamma_columns,
        REQUIRED_GAMMA_COLUMNS,
        "gamma evaluated results CSV",
    )

    evaluated_rows = materialize_dynamic_only_rows(
        candidate_rows=candidate_rows,
        gamma_rows=gamma_rows,
    )
    summary_rows = summarize_by_selector_gamma(evaluated_rows)
    pairwise_rows = build_pairwise_vs_gamma1(evaluated_rows)
    slope_rows = build_slope_summary(evaluated_rows)
    key_findings = render_key_findings_markdown(
        evaluated_rows=evaluated_rows,
        summary_rows=summary_rows,
        pairwise_rows=pairwise_rows,
        slope_rows=slope_rows,
    )

    write_csv(paths["evaluated_results"], EVALUATED_COLUMNS, evaluated_rows)
    write_csv(
        paths["summary_by_selector_gamma"],
        SUMMARY_BY_SELECTOR_GAMMA_COLUMNS,
        summary_rows,
    )
    write_csv(paths["pairwise_vs_gamma1"], PAIRWISE_COLUMNS, pairwise_rows)
    write_csv(paths["slope_summary"], SLOPE_SUMMARY_COLUMNS, slope_rows)
    write_text(paths["key_findings"], key_findings)

    return DynamicOnlyGammaSensitivityResult(
        evaluated_rows=evaluated_rows,
        summary_by_selector_gamma_rows=summary_rows,
        pairwise_vs_gamma1_rows=pairwise_rows,
        slope_summary_rows=slope_rows,
        key_findings_markdown=key_findings,
        output_paths=paths,
    )


def output_paths(output_dir: Path | str) -> dict[str, Path]:
    """Return output artifact paths for a directory."""

    base = Path(output_dir)
    return {
        "evaluated_results": base / EVALUATED_RESULTS_FILENAME,
        "summary_by_selector_gamma": base / SUMMARY_BY_SELECTOR_GAMMA_FILENAME,
        "pairwise_vs_gamma1": base / PAIRWISE_VS_GAMMA1_FILENAME,
        "slope_summary": base / SLOPE_SUMMARY_FILENAME,
        "key_findings": base / KEY_FINDINGS_FILENAME,
    }


def materialize_dynamic_only_rows(
    *,
    candidate_rows: Sequence[Mapping[str, Any]],
    gamma_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Attach sweep-based dynamic normalization to selected gamma actions."""

    normalization = build_metric_normalization(candidate_rows)
    candidate_index = index_candidate_rows(candidate_rows)
    candidate_counts = count_candidates_by_scenario(candidate_rows)

    output: list[dict[str, Any]] = []
    for gamma_row in gamma_rows:
        selector = str(gamma_row.get("selector_type") or "")
        scr = _required_float(gamma_row.get("SCR"), "SCR")
        disturbance = _required_float(
            gamma_row.get("disturbance_mag"),
            "disturbance_mag",
        )
        gamma = _required_float(gamma_row.get("gamma"), "gamma")
        selected_j = _required_float(gamma_row.get("selected_J"), "selected_J")
        selected_d = _required_float(gamma_row.get("selected_D"), "selected_D")
        control_effort = _required_float(
            gamma_row.get("normalized_control_effort"),
            "normalized_control_effort",
        )

        scenario = (_key_float(scr), _key_float(disturbance))
        candidate_key = (
            _key_float(scr),
            _key_float(disturbance),
            _key_float(selected_j),
            _key_float(selected_d),
        )
        candidate_row = candidate_index.get(candidate_key)
        if candidate_row is None:
            raise ValueError(
                "No candidate sweep row for selected action "
                f"selector={selector}, SCR={scr}, disturbance_mag={disturbance}, "
                f"gamma={gamma}, J={selected_j}, D={selected_d}."
            )

        metric_values = {
            metric: _required_float(candidate_row.get(metric), metric)
            for metric in DYNAMIC_METRICS
        }
        norm_values: dict[str, float] = {}
        zero_range_flags: dict[str, bool] = {}
        for metric in DYNAMIC_METRICS:
            stats = normalization[scenario][metric]
            zero_range = stats["zero_range"]
            zero_range_flags[metric] = zero_range
            if zero_range:
                norm_values[metric] = 0.0
            else:
                norm_values[metric] = (
                    (metric_values[metric] - stats["min"])
                    / (stats["max"] - stats["min"])
                )

        dynamic_only_score = _mean([norm_values[metric] for metric in DYNAMIC_METRICS])
        frequency_only_score = _mean(
            [norm_values[metric] for metric in FREQUENCY_METRICS]
        )

        row = {
            "selector_type": selector,
            "SCR": scr,
            "disturbance_mag": disturbance,
            "gamma": gamma,
            "selected_J": selected_j,
            "selected_D": selected_d,
            "normalized_control_effort": control_effort,
            "dynamic_only_score": dynamic_only_score,
            "frequency_only_score": frequency_only_score,
            "candidate_count_for_scenario": candidate_counts[scenario],
            "dynamic_result_id": dynamic_result_id(candidate_row),
            "status": candidate_row.get("status", ""),
        }
        for metric in DYNAMIC_METRICS:
            row[metric] = metric_values[metric]
            row[f"norm_{metric}"] = norm_values[metric]
            row[f"zero_range_{metric}"] = zero_range_flags[metric]
        output.append(_ordered(row, EVALUATED_COLUMNS))

    return sorted(output, key=evaluated_sort_key)


def build_metric_normalization(
    candidate_rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[float, float], dict[str, dict[str, Any]]]:
    """Compute per-scenario min/max ranges from all candidate J/D rows."""

    grouped: dict[tuple[float, float], list[Mapping[str, Any]]] = defaultdict(list)
    for row in candidate_rows:
        scenario = (
            _key_float(_required_float(row.get("SCR"), "SCR")),
            _key_float(_required_float(row.get("disturbance_mag"), "disturbance_mag")),
        )
        grouped[scenario].append(row)

    output: dict[tuple[float, float], dict[str, dict[str, Any]]] = {}
    for scenario, rows in grouped.items():
        metric_stats: dict[str, dict[str, Any]] = {}
        for metric in DYNAMIC_METRICS:
            values = [_required_float(row.get(metric), metric) for row in rows]
            min_value = min(values)
            max_value = max(values)
            metric_stats[metric] = {
                "min": min_value,
                "max": max_value,
                "zero_range": _same_float(min_value, max_value),
            }
        output[scenario] = metric_stats
    return output


def index_candidate_rows(
    candidate_rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[float, float, float, float], Mapping[str, Any]]:
    """Index candidate sweep rows by physical scenario and J/D action."""

    output: dict[tuple[float, float, float, float], Mapping[str, Any]] = {}
    for row in candidate_rows:
        key = (
            _key_float(_required_float(row.get("SCR"), "SCR")),
            _key_float(_required_float(row.get("disturbance_mag"), "disturbance_mag")),
            _key_float(_required_float(row.get("J"), "J")),
            _key_float(_required_float(row.get("D"), "D")),
        )
        if key in output:
            raise ValueError(f"Duplicate candidate sweep row for key {key}.")
        output[key] = row
    return output


def count_candidates_by_scenario(
    candidate_rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[float, float], int]:
    """Count candidate rows in each SCR/disturbance group."""

    output: dict[tuple[float, float], int] = defaultdict(int)
    for row in candidate_rows:
        scenario = (
            _key_float(_required_float(row.get("SCR"), "SCR")),
            _key_float(_required_float(row.get("disturbance_mag"), "disturbance_mag")),
        )
        output[scenario] += 1
    return dict(output)


def summarize_by_selector_gamma(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate dynamic-only rows by selector and gamma."""

    grouped: dict[tuple[str, float], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                str(row.get("selector_type") or ""),
                _key_float(row.get("gamma")),
            )
        ].append(row)

    output: list[dict[str, Any]] = []
    for (selector, gamma), group_rows in sorted(grouped.items(), key=lambda item: _sort_tuple(item[0])):
        row = {
            "selector_type": selector,
            "gamma": gamma,
            "row_count": len(group_rows),
            "mean_dynamic_only_score": _mean_column(
                group_rows,
                "dynamic_only_score",
            ),
            "mean_frequency_only_score": _mean_column(
                group_rows,
                "frequency_only_score",
            ),
            "mean_rocof_abs_max": _mean_column(group_rows, "rocof_abs_max"),
            "mean_nadir_deviation": _mean_column(group_rows, "nadir_deviation"),
            "mean_settling_time_freq": _mean_column(
                group_rows,
                "settling_time_freq",
            ),
            "mean_max_voltage_dev": _mean_column(group_rows, "max_voltage_dev"),
            "mean_selected_J": _mean_column(group_rows, "selected_J"),
            "mean_selected_D": _mean_column(group_rows, "selected_D"),
            "mean_normalized_control_effort": _mean_column(
                group_rows,
                "normalized_control_effort",
            ),
        }
        output.append(_ordered(row, SUMMARY_BY_SELECTOR_GAMMA_COLUMNS))
    return output


def build_pairwise_vs_gamma1(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Compare selected gamma rows against the same scenario at gamma=1."""

    grouped: dict[tuple[str, float, float], dict[float, Mapping[str, Any]]] = (
        defaultdict(dict)
    )
    for row in rows:
        key = (
            str(row.get("selector_type") or ""),
            _key_float(row.get("SCR")),
            _key_float(row.get("disturbance_mag")),
        )
        gamma = _key_float(row.get("gamma"))
        if gamma in grouped[key]:
            raise ValueError(f"Duplicate evaluated row for pairwise key {key}, gamma={gamma}.")
        grouped[key][gamma] = row

    output: list[dict[str, Any]] = []
    delta_columns = (
        "dynamic_only_score",
        "frequency_only_score",
        *DYNAMIC_METRICS,
        "selected_J",
        "selected_D",
        "normalized_control_effort",
    )
    for key in sorted(grouped, key=_sort_tuple):
        by_gamma = grouped[key]
        baseline = by_gamma.get(BASELINE_GAMMA)
        if baseline is None:
            continue
        selector, scr, disturbance = key
        for gamma in sorted(value for value in by_gamma if not _same_float(value, BASELINE_GAMMA)):
            current = by_gamma[gamma]
            row = {
                "selector_type": selector,
                "SCR": scr,
                "disturbance_mag": disturbance,
                "gamma": gamma,
                "baseline_gamma": BASELINE_GAMMA,
            }
            for column in delta_columns:
                row[f"delta_{column}"] = _delta(current, baseline, column)
            output.append(_ordered(row, PAIRWISE_COLUMNS))
    return output


def build_slope_summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    tolerance: float = FLOAT_TOLERANCE,
) -> list[dict[str, Any]]:
    """Build per-scenario and aggregate gamma slope direction summaries."""

    grouped: dict[tuple[str, float, float], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                str(row.get("selector_type") or ""),
                _key_float(row.get("SCR")),
                _key_float(row.get("disturbance_mag")),
            )
        ].append(row)

    scenario_rows: list[dict[str, Any]] = []
    for (selector, scr, disturbance), group_rows in sorted(
        grouped.items(),
        key=lambda item: _sort_tuple(item[0]),
    ):
        gamma_values = {_key_float(row.get("gamma")) for row in group_rows}
        dynamic_slope = linear_slope(
            group_rows,
            x_column="gamma",
            y_column="dynamic_only_score",
        )
        frequency_slope = linear_slope(
            group_rows,
            x_column="gamma",
            y_column="frequency_only_score",
        )
        scenario_rows.append(
            _ordered(
                {
                    "row_type": "selector_scenario",
                    "selector_type": selector,
                    "SCR": scr,
                    "disturbance_mag": disturbance,
                    "row_count": len(group_rows),
                    "gamma_count": len(gamma_values),
                    "dynamic_only_score_slope": dynamic_slope,
                    "dynamic_only_score_slope_direction": classify_slope_direction(
                        dynamic_slope,
                        tolerance=tolerance,
                    ),
                    "frequency_only_score_slope": frequency_slope,
                    "frequency_only_score_slope_direction": classify_slope_direction(
                        frequency_slope,
                        tolerance=tolerance,
                    ),
                },
                SLOPE_SUMMARY_COLUMNS,
            )
        )

    output = list(scenario_rows)
    by_selector: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in scenario_rows:
        by_selector[str(row.get("selector_type") or "")].append(row)
    for selector, selector_rows in sorted(by_selector.items()):
        output.append(
            aggregate_slope_counts(
                selector_rows,
                row_type="selector_aggregate",
                selector_type=selector,
            )
        )
    output.append(
        aggregate_slope_counts(
            scenario_rows,
            row_type="overall",
            selector_type="ALL",
        )
    )
    return output


def aggregate_slope_counts(
    rows: Sequence[Mapping[str, Any]],
    *,
    row_type: str,
    selector_type: str,
) -> dict[str, Any]:
    """Count positive, negative, and flat slope directions for a row group."""

    dynamic_counts = _direction_counts(rows, "dynamic_only_score_slope_direction")
    frequency_counts = _direction_counts(rows, "frequency_only_score_slope_direction")
    return _ordered(
        {
            "row_type": row_type,
            "selector_type": selector_type,
            "row_count": len(rows),
            "dynamic_only_positive_slope_count": dynamic_counts["positive"],
            "dynamic_only_negative_slope_count": dynamic_counts["negative"],
            "dynamic_only_flat_slope_count": dynamic_counts["flat"],
            "frequency_only_positive_slope_count": frequency_counts["positive"],
            "frequency_only_negative_slope_count": frequency_counts["negative"],
            "frequency_only_flat_slope_count": frequency_counts["flat"],
        },
        SLOPE_SUMMARY_COLUMNS,
    )


def linear_slope(
    rows: Sequence[Mapping[str, Any]],
    *,
    x_column: str,
    y_column: str,
) -> float:
    """Return ordinary least-squares slope y ~ x for finite paired values."""

    pairs: list[tuple[float, float]] = []
    for row in rows:
        x_value = _optional_float(row.get(x_column))
        y_value = _optional_float(row.get(y_column))
        if x_value is None or y_value is None:
            continue
        if math.isfinite(x_value) and math.isfinite(y_value):
            pairs.append((x_value, y_value))
    if len(pairs) < 2:
        return math.nan
    x_mean = _mean([pair[0] for pair in pairs])
    y_mean = _mean([pair[1] for pair in pairs])
    denominator = sum((x_value - x_mean) ** 2 for x_value, _ in pairs)
    if _same_float(denominator, 0.0):
        return math.nan
    numerator = sum((x_value - x_mean) * (y_value - y_mean) for x_value, y_value in pairs)
    return numerator / denominator


def classify_slope_direction(
    slope: float,
    *,
    tolerance: float = FLOAT_TOLERANCE,
) -> str:
    """Classify a slope as positive, negative, flat, or insufficient data."""

    if not math.isfinite(slope):
        return "insufficient_data"
    if slope > tolerance:
        return "positive"
    if slope < -tolerance:
        return "negative"
    return "flat"


def render_key_findings_markdown(
    *,
    evaluated_rows: Sequence[Mapping[str, Any]],
    summary_rows: Sequence[Mapping[str, Any]],
    pairwise_rows: Sequence[Mapping[str, Any]],
    slope_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Render concise evidence notes for the dynamic-only diagnostic."""

    delta_lines = gamma1_to_gamma2_delta_lines(summary_rows)
    slope_lines = slope_count_lines(slope_rows)
    zero_range_count = sum(
        1
        for row in evaluated_rows
        for column in ZERO_RANGE_COLUMNS
        if _as_bool(row.get(column))
    )

    lines = [
        "# Dynamic-only gamma sensitivity key findings",
        "",
        "## Formula-defined relationships",
        "",
        "- Each dynamic metric is min-max normalized within its own (SCR, disturbance_mag) group using all candidate J/D sweep rows in the candidate CSV.",
        "- If a metric has zero range inside a group, its normalized value is set to 0.0 and the corresponding zero-range flag is recorded.",
        "- dynamic_only_score = mean(norm_rocof_abs_max, norm_nadir_deviation, norm_settling_time_freq, norm_max_voltage_dev).",
        "- frequency_only_score = mean(norm_rocof_abs_max, norm_nadir_deviation).",
        "- selected_J, selected_D, and normalized_control_effort are reported as context but are not score terms.",
        "",
        "## Data-supported dynamic-only findings",
        "",
        f"- Evaluated gamma-selected rows: {len(evaluated_rows)}.",
        f"- Pairwise non-baseline rows compared against gamma=1.0: {len(pairwise_rows)}.",
        f"- Zero-range normalized metric flags observed: {zero_range_count}.",
    ]
    if delta_lines:
        lines.extend(["", "Gamma=1.0 to gamma=2.0 mean score changes by selector:"])
        lines.extend(delta_lines)
    if slope_lines:
        lines.extend(["", "Slope direction counts across selector/scenario groups:"])
        lines.extend(slope_lines)
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- This is an analysis-only diagnostic over existing local reproduction CSVs; it did not rerun MATLAB or Simulink.",
            "- The normalized dynamic-only scores are relative within each physical scenario, so absolute magnitudes are not directly comparable across SCR/disturbance groups.",
            "- The analysis does not prove hardware safety, grid-code safety, or direct plant effects of gamma.",
            "- Any observed gamma relationship is mediated by selected J/D actions already present in the input result table; gamma is not treated as a physical plant parameter here.",
        ]
    )
    return "\n".join(lines) + "\n"


def gamma1_to_gamma2_delta_lines(
    summary_rows: Sequence[Mapping[str, Any]],
) -> list[str]:
    """Build markdown lines for gamma=1 to gamma=2 mean-score changes."""

    by_key = {
        (str(row.get("selector_type") or ""), _key_float(row.get("gamma"))): row
        for row in summary_rows
    }
    selectors = sorted({key[0] for key in by_key})
    output: list[str] = []
    for selector in selectors:
        baseline = by_key.get((selector, 1.0))
        gamma2 = by_key.get((selector, 2.0))
        if baseline is None or gamma2 is None:
            continue
        dynamic_delta = _delta(
            gamma2,
            baseline,
            "mean_dynamic_only_score",
        )
        frequency_delta = _delta(
            gamma2,
            baseline,
            "mean_frequency_only_score",
        )
        output.append(
            "- "
            f"{selector}: delta mean_dynamic_only_score={_format_number(dynamic_delta)}, "
            f"delta mean_frequency_only_score={_format_number(frequency_delta)}."
        )
    return output


def slope_count_lines(slope_rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Build markdown lines from selector aggregate and overall slope rows."""

    output: list[str] = []
    aggregate_rows = [
        row
        for row in slope_rows
        if row.get("row_type") in {"selector_aggregate", "overall"}
    ]
    for row in aggregate_rows:
        label = str(row.get("selector_type") or "")
        output.append(
            "- "
            f"{label}: dynamic_only +/{_as_int(row.get('dynamic_only_positive_slope_count'))}, "
            f"-/{_as_int(row.get('dynamic_only_negative_slope_count'))}, "
            f"flat/{_as_int(row.get('dynamic_only_flat_slope_count'))}; "
            f"frequency_only +/{_as_int(row.get('frequency_only_positive_slope_count'))}, "
            f"-/{_as_int(row.get('frequency_only_negative_slope_count'))}, "
            f"flat/{_as_int(row.get('frequency_only_flat_slope_count'))}."
        )
    return output


def read_csv_rows(path: Path | str) -> tuple[list[dict[str, str]], list[str]]:
    """Read a CSV into dictionaries and return rows plus header columns."""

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


def validate_columns(
    columns: Sequence[str],
    required_columns: frozenset[str],
    source_label: str,
) -> None:
    """Raise a clear error when a CSV is missing required columns."""

    missing = sorted(required_columns.difference(columns))
    if missing:
        raise ValueError(
            f"{source_label} is missing required columns: {', '.join(missing)}"
        )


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


def evaluated_sort_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        str(row.get("selector_type") or ""),
        _key_float(row.get("SCR")),
        _key_float(row.get("disturbance_mag")),
        _key_float(row.get("gamma")),
    )


def dynamic_result_id(row: Mapping[str, Any]) -> str:
    case_id = row.get("case_id")
    if not _blank(case_id):
        return str(case_id)
    raw_json_path = row.get("raw_json_path")
    if not _blank(raw_json_path):
        return str(raw_json_path)
    return ""


def _direction_counts(
    rows: Sequence[Mapping[str, Any]],
    column: str,
) -> dict[str, int]:
    counts = {"positive": 0, "negative": 0, "flat": 0}
    for row in rows:
        direction = str(row.get(column) or "")
        if direction in counts:
            counts[direction] += 1
    return counts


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
    values = []
    for row in rows:
        value = _optional_float(row.get(column))
        if value is not None:
            values.append(value)
    return _mean(values)


def _mean(values: Sequence[float]) -> float:
    if not values:
        return math.nan
    if any(math.isinf(value) for value in values):
        return math.inf
    return sum(values) / len(values)


def _required_float(value: Any, field_name: str) -> float:
    result = _optional_float(value)
    if result is None:
        raise ValueError(f"Missing or non-numeric value for {field_name}: {value!r}")
    return result


def _optional_float(value: Any) -> float | None:
    if _blank(value):
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result


def _key_float(value: Any) -> float:
    result = _required_float(value, "key")
    return round(result, 12)


def _same_float(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=FLOAT_TOLERANCE, abs_tol=FLOAT_TOLERANCE)


def _blank(value: Any) -> bool:
    return value is None or str(value).strip() == ""


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _as_int(value: Any) -> int:
    number = _optional_float(value)
    if number is None or not math.isfinite(number):
        return 0
    return int(number)


def _format_number(value: Any) -> str:
    number = _optional_float(value)
    if number is None:
        return ""
    if not math.isfinite(number):
        return str(number)
    return f"{number:.6g}"


def _csv_value(value: Any) -> Any:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return format(value, ".17g")
    return value


def _ordered(row: Mapping[str, Any], columns: Sequence[str]) -> dict[str, Any]:
    return {column: row.get(column, "") for column in columns}


def _sort_tuple(values: Sequence[Any]) -> tuple[Any, ...]:
    output: list[Any] = []
    for value in values:
        numeric = _optional_float(value)
        if numeric is None:
            output.append(str(value))
        else:
            output.append(numeric)
    return tuple(output)


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(PHASE2_DIR.parent))
    except ValueError:
        return str(path)


__all__ = [
    "BASELINE_GAMMA",
    "DEFAULT_CANDIDATE_CSV",
    "DEFAULT_GAMMA_RESULTS_CSV",
    "DEFAULT_OUTPUT_DIR",
    "DYNAMIC_METRICS",
    "DynamicOnlyGammaSensitivityConfig",
    "DynamicOnlyGammaSensitivityResult",
    "aggregate_slope_counts",
    "build_metric_normalization",
    "build_pairwise_vs_gamma1",
    "build_slope_summary",
    "classify_slope_direction",
    "index_candidate_rows",
    "linear_slope",
    "materialize_dynamic_only_rows",
    "output_paths",
    "render_key_findings_markdown",
    "run_dynamic_only_gamma_sensitivity",
    "summarize_by_selector_gamma",
]
