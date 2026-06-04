"""Step 11 objective scoring and grid-search selection helpers."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


FREQUENCY_REFERENCE_HZ = 50.0
DEFAULT_NAN_PENALTY = 1.0

OBJECTIVE_COMPONENT_COLUMNS = (
    "rocof_abs_max",
    "nadir_deviation",
    "settling_time_freq",
    "max_voltage_dev",
    "J",
    "D",
)

BEST_PARAM_COLUMNS = (
    "SCR",
    "disturbance_mag",
    "best_J",
    "best_D",
    "best_Xg",
    "score",
    "rocof_abs_max",
    "nadir",
    "freq_peak",
    "settling_time_freq",
    "settling_time_voltage",
    "max_voltage_dev",
    "steady_state_error_freq",
    "steady_state_error_voltage",
    "raw_json_path",
)


@dataclass(frozen=True)
class ObjectiveWeights:
    """Weights for the Step 11 scalar objective."""

    w_rocof: float = 0.30
    w_nadir: float = 0.25
    w_settling: float = 0.20
    w_voltage: float = 0.15
    w_effort_J: float = 0.05
    w_effort_D: float = 0.05

    def as_component_weights(self) -> Dict[str, float]:
        return {
            "rocof_abs_max": self.w_rocof,
            "nadir_deviation": self.w_nadir,
            "settling_time_freq": self.w_settling,
            "max_voltage_dev": self.w_voltage,
            "J": self.w_effort_J,
            "D": self.w_effort_D,
        }


DEFAULT_WEIGHTS = ObjectiveWeights()


@dataclass(frozen=True)
class GridSearchResult:
    """In-memory result of scoring rows and selecting grouped best rows."""

    scored_rows: List[Dict[str, Any]]
    best_rows: List[Dict[str, Any]]
    scored_fieldnames: List[str]
    diagnostics: Dict[str, int]


def parse_optional_float(value: Any) -> Optional[float]:
    """Parse a CSV scalar into a finite float, or return None for bad values."""
    if value is None or isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):
        number = float(value)
    else:
        text = str(value).strip()
        if text == "":
            return None
        try:
            number = float(text)
        except ValueError:
            return None

    if not math.isfinite(number):
        return None
    return number


def min_max_normalize(
    values: Sequence[Optional[float]],
    nan_penalty: float = DEFAULT_NAN_PENALTY,
) -> List[float]:
    """
    Min-max normalize finite values.

    Missing, NaN, and Inf values receive ``nan_penalty`` after normalization.
    If all finite values are constant, finite entries contribute 0.0.
    """
    penalty = _validate_nan_penalty(nan_penalty)
    clean_values = [parse_optional_float(value) for value in values]
    finite_values = [value for value in clean_values if value is not None]

    if not finite_values:
        return [penalty for _ in clean_values]

    min_value = min(finite_values)
    max_value = max(finite_values)
    span = max_value - min_value

    normalized: List[float] = []
    for value in clean_values:
        if value is None:
            normalized.append(penalty)
        elif span == 0.0:
            normalized.append(0.0)
        else:
            normalized.append((value - min_value) / span)
    return normalized


def score_grid_search_rows(
    rows: Iterable[Mapping[str, Any]],
    fieldnames: Optional[Sequence[str]] = None,
    weights: ObjectiveWeights = DEFAULT_WEIGHTS,
    nan_penalty: float = DEFAULT_NAN_PENALTY,
) -> GridSearchResult:
    """Score successful rows and select the lowest-score J,D per SCR/disturbance."""
    penalty = _validate_nan_penalty(nan_penalty)
    component_weights = _validated_component_weights(weights)
    input_rows = [dict(row) for row in rows]
    scored_rows = [dict(row) for row in input_rows]
    for row in scored_rows:
        row["score"] = ""

    success_indices = [
        index
        for index, row in enumerate(input_rows)
        if _is_success_status(row.get("status"))
    ]

    objective_values_by_index: Dict[int, Dict[str, Optional[float]]] = {}
    values_by_component: Dict[str, List[Optional[float]]] = {
        component: [] for component in OBJECTIVE_COMPONENT_COLUMNS
    }

    penalized_values = 0
    for index in success_indices:
        objective_values = _objective_values(input_rows[index])
        objective_values_by_index[index] = objective_values
        for component in OBJECTIVE_COMPONENT_COLUMNS:
            value = objective_values[component]
            if value is None:
                penalized_values += 1
            values_by_component[component].append(value)

    normalized_by_component = {
        component: min_max_normalize(values, nan_penalty=penalty)
        for component, values in values_by_component.items()
    }

    for position, index in enumerate(success_indices):
        score = 0.0
        for component in OBJECTIVE_COMPONENT_COLUMNS:
            score += (
                component_weights[component]
                * normalized_by_component[component][position]
            )
        scored_rows[index]["score"] = float(score)

    best_rows, excluded_selection_rows = _select_best_rows(
        input_rows=input_rows,
        scored_rows=scored_rows,
        success_indices=success_indices,
    )

    diagnostics = {
        "total_rows": len(input_rows),
        "success_rows": len(success_indices),
        "non_success_rows": len(input_rows) - len(success_indices),
        "penalized_objective_values": penalized_values,
        "selection_excluded_rows": excluded_selection_rows,
        "best_groups": len(best_rows),
    }

    return GridSearchResult(
        scored_rows=scored_rows,
        best_rows=best_rows,
        scored_fieldnames=scored_csv_fieldnames(fieldnames, scored_rows),
        diagnostics=diagnostics,
    )


def read_summary_csv(input_csv: Path) -> Tuple[List[Dict[str, str]], List[str]]:
    """Read an existing Step 10 summary CSV, failing clearly if absent."""
    path = Path(input_csv)
    if not path.exists():
        raise FileNotFoundError(f"Input summary CSV does not exist: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Input summary CSV is not a file: {path}")

    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Input summary CSV has no header: {path}")
        return list(reader), list(reader.fieldnames)


def scored_csv_fieldnames(
    input_fieldnames: Optional[Sequence[str]],
    rows: Sequence[Mapping[str, Any]],
) -> List[str]:
    """Return stable scored CSV columns: original columns plus score."""
    if input_fieldnames is not None:
        fieldnames = list(input_fieldnames)
    elif rows:
        fieldnames = list(rows[0].keys())
    else:
        fieldnames = []

    if "score" not in fieldnames:
        fieldnames.append("score")
    return fieldnames


def write_scored_csv(
    rows: Sequence[Mapping[str, Any]],
    output_csv: Path,
    fieldnames: Sequence[str],
) -> None:
    """Write the scored table, preserving failed rows with blank score."""
    _write_csv(output_csv, fieldnames, rows)


def write_best_params_csv(
    rows: Sequence[Mapping[str, Any]],
    output_csv: Path,
) -> None:
    """Write the grouped best-parameter table with stable Step 11 columns."""
    _write_csv(output_csv, BEST_PARAM_COLUMNS, rows)


def run_grid_search_analysis(
    input_csv: Path,
    scored_csv: Path,
    best_csv: Path,
    nan_penalty: float = DEFAULT_NAN_PENALTY,
    weights: ObjectiveWeights = DEFAULT_WEIGHTS,
) -> GridSearchResult:
    """Read summary CSV, score rows, select grouped best rows, and write outputs."""
    rows, fieldnames = read_summary_csv(Path(input_csv))
    result = score_grid_search_rows(
        rows=rows,
        fieldnames=fieldnames,
        weights=weights,
        nan_penalty=nan_penalty,
    )
    write_scored_csv(
        rows=result.scored_rows,
        output_csv=Path(scored_csv),
        fieldnames=result.scored_fieldnames,
    )
    write_best_params_csv(rows=result.best_rows, output_csv=Path(best_csv))
    return result


def _objective_values(row: Mapping[str, Any]) -> Dict[str, Optional[float]]:
    nadir = parse_optional_float(row.get("nadir"))
    nadir_deviation = None if nadir is None else abs(FREQUENCY_REFERENCE_HZ - nadir)

    return {
        "rocof_abs_max": parse_optional_float(row.get("rocof_abs_max")),
        "nadir_deviation": nadir_deviation,
        "settling_time_freq": parse_optional_float(row.get("settling_time_freq")),
        "max_voltage_dev": parse_optional_float(row.get("max_voltage_dev")),
        "J": parse_optional_float(row.get("J")),
        "D": parse_optional_float(row.get("D")),
    }


def _select_best_rows(
    input_rows: Sequence[Mapping[str, Any]],
    scored_rows: Sequence[Mapping[str, Any]],
    success_indices: Sequence[int],
) -> Tuple[List[Dict[str, Any]], int]:
    best_by_group: Dict[Tuple[float, float], Tuple[Tuple[float, float, float, int], int]] = {}
    excluded_rows = 0

    for index in success_indices:
        row = input_rows[index]
        scored_row = scored_rows[index]
        scr = parse_optional_float(row.get("SCR"))
        disturbance_mag = parse_optional_float(row.get("disturbance_mag"))
        j_value = parse_optional_float(row.get("J"))
        d_value = parse_optional_float(row.get("D"))
        score = parse_optional_float(scored_row.get("score"))

        if (
            scr is None
            or disturbance_mag is None
            or j_value is None
            or d_value is None
            or score is None
        ):
            excluded_rows += 1
            continue

        group_key = (scr, disturbance_mag)
        tie_breaker = (score, j_value, d_value, index)
        if group_key not in best_by_group or tie_breaker < best_by_group[group_key][0]:
            best_by_group[group_key] = (tie_breaker, index)

    best_rows = []
    for group_key in sorted(best_by_group):
        _, index = best_by_group[group_key]
        best_rows.append(_format_best_row(input_rows[index], scored_rows[index]))
    return best_rows, excluded_rows


def _format_best_row(
    row: Mapping[str, Any],
    scored_row: Mapping[str, Any],
) -> Dict[str, Any]:
    return {
        "SCR": _csv_float(row.get("SCR")),
        "disturbance_mag": _csv_float(row.get("disturbance_mag")),
        "best_J": _csv_float(row.get("J")),
        "best_D": _csv_float(row.get("D")),
        "best_Xg": _csv_float(row.get("Xg")),
        "score": _csv_float(scored_row.get("score")),
        "rocof_abs_max": _csv_float(row.get("rocof_abs_max")),
        "nadir": _csv_float(row.get("nadir")),
        "freq_peak": _csv_float(row.get("freq_peak")),
        "settling_time_freq": _csv_float(row.get("settling_time_freq")),
        "settling_time_voltage": _csv_float(row.get("settling_time_voltage")),
        "max_voltage_dev": _csv_float(row.get("max_voltage_dev")),
        "steady_state_error_freq": _csv_float(row.get("steady_state_error_freq")),
        "steady_state_error_voltage": _csv_float(row.get("steady_state_error_voltage")),
        "raw_json_path": str(row.get("raw_json_path", "")),
    }


def _csv_float(value: Any) -> Any:
    parsed = parse_optional_float(value)
    return "" if parsed is None else parsed


def _is_success_status(value: Any) -> bool:
    return str(value).strip().lower() == "success"


def _validated_component_weights(weights: ObjectiveWeights) -> Dict[str, float]:
    component_weights = weights.as_component_weights()
    for component in OBJECTIVE_COMPONENT_COLUMNS:
        value = float(component_weights[component])
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"Objective weight for {component} must be finite and >= 0.")
        component_weights[component] = value
    return component_weights


def _validate_nan_penalty(nan_penalty: float) -> float:
    penalty = float(nan_penalty)
    if not math.isfinite(penalty) or penalty < 0.0:
        raise ValueError("nan_penalty must be finite and >= 0.")
    return penalty


def _write_csv(
    output_csv: Path,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    path = Path(output_csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


__all__ = [
    "BEST_PARAM_COLUMNS",
    "DEFAULT_NAN_PENALTY",
    "DEFAULT_WEIGHTS",
    "FREQUENCY_REFERENCE_HZ",
    "GridSearchResult",
    "OBJECTIVE_COMPONENT_COLUMNS",
    "ObjectiveWeights",
    "min_max_normalize",
    "parse_optional_float",
    "read_summary_csv",
    "run_grid_search_analysis",
    "score_grid_search_rows",
    "scored_csv_fieldnames",
    "write_best_params_csv",
    "write_scored_csv",
]
