"""Offline gain-scheduled VSM policy for Step 12.

The policy is deliberately deterministic: it loads the Step 11
``grid_search_best_params.csv`` table and recommends the nearest available
best J,D pair for a requested SCR and disturbance magnitude. Invalid required
CSV values fail clearly instead of being skipped, because silent row removal
would make recommendations hard to audit.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple


DEFAULT_BEST_PARAMS_CSV = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "summary"
    / "grid_search_best_params.csv"
)

REQUIRED_BEST_PARAM_COLUMNS = (
    "SCR",
    "disturbance_mag",
    "best_J",
    "best_D",
    "best_Xg",
    "score",
)

RECOMMENDATION_COLUMNS = (
    "J",
    "D",
    "SCR",
    "disturbance_mag",
    "matched_SCR",
    "matched_disturbance_mag",
    "source",
    "match_type",
    "score",
    "reason",
)


class GainScheduledVSMPolicy:
    """Nearest-neighbour offline VSM gain scheduler based on Step 11 results."""

    def __init__(
        self,
        best_csv: Path | str = DEFAULT_BEST_PARAMS_CSV,
        *,
        J_min: float = 0.02,
        J_max: float = 0.20,
        D_min: float = 0.5,
        D_max: float = 4.0,
    ) -> None:
        self.best_csv = Path(best_csv)
        self.rows = load_best_params_csv(self.best_csv)
        self.J_min, self.J_max = _validate_bounds(J_min, J_max, "J")
        self.D_min, self.D_max = _validate_bounds(D_min, D_max, "D")

    def recommend(self, SCR: Any, disturbance_mag: Any) -> Dict[str, Any]:
        """Return a stable recommendation dictionary for the requested condition."""
        return recommend_from_best_params(
            self.rows,
            SCR=SCR,
            disturbance_mag=disturbance_mag,
            J_min=self.J_min,
            J_max=self.J_max,
            D_min=self.D_min,
            D_max=self.D_max,
        )


def load_best_params_csv(path: Path | str) -> List[Dict[str, Any]]:
    """Load and validate a Step 11 best-parameter CSV.

    Required columns must exist, and every required value must be finite and
    numeric. SCR values must be positive and disturbance magnitudes must be
    non-negative. J and D may be outside policy safety bounds; those are
    handled later by explicit clamps in recommendation output.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Best-params CSV does not exist: {csv_path}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"Best-params CSV is not a file: {csv_path}")

    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Best-params CSV has no header: {csv_path}")

        missing_columns = [
            column
            for column in REQUIRED_BEST_PARAM_COLUMNS
            if column not in reader.fieldnames
        ]
        if missing_columns:
            joined = ", ".join(missing_columns)
            raise ValueError(f"Best-params CSV is missing required columns: {joined}")

        rows: List[Dict[str, Any]] = []
        for row_number, row in enumerate(reader, start=2):
            parsed = dict(row)
            for column in REQUIRED_BEST_PARAM_COLUMNS:
                parsed[column] = _parse_finite_float(
                    row.get(column),
                    column_name=column,
                    row_number=row_number,
                )

            if parsed["SCR"] <= 0.0:
                raise ValueError(
                    f"Best-params CSV row {row_number} has SCR <= 0: "
                    f"{parsed['SCR']}"
                )
            if parsed["disturbance_mag"] < 0.0:
                raise ValueError(
                    f"Best-params CSV row {row_number} has disturbance_mag < 0: "
                    f"{parsed['disturbance_mag']}"
                )

            parsed["_source_csv"] = str(csv_path)
            rows.append(parsed)

    if not rows:
        raise ValueError(f"Best-params CSV has no data rows: {csv_path}")
    return rows


def recommend_from_best_params(
    rows: Sequence[Mapping[str, Any]],
    SCR: Any,
    disturbance_mag: Any,
    *,
    J_min: float = 0.02,
    J_max: float = 0.20,
    D_min: float = 0.5,
    D_max: float = 4.0,
) -> Dict[str, Any]:
    """Recommend J,D from pre-loaded best rows using normalized nearest distance."""
    request_scr = _validate_policy_input(SCR, "SCR", lower_bound=0.0, inclusive=False)
    request_disturbance = _validate_policy_input(
        disturbance_mag,
        "disturbance_mag",
        lower_bound=0.0,
        inclusive=True,
    )
    j_min, j_max = _validate_bounds(J_min, J_max, "J")
    d_min, d_max = _validate_bounds(D_min, D_max, "D")

    clean_rows = [_coerce_best_param_row(row, index) for index, row in enumerate(rows)]
    if not clean_rows:
        raise ValueError("Best-params rows are empty.")

    scr_span = _span(row["SCR"] for row in clean_rows)
    disturbance_span = _span(row["disturbance_mag"] for row in clean_rows)
    matched_row = min(
        clean_rows,
        key=lambda row: (
            _normalized_distance(
                request_scr=request_scr,
                request_disturbance=request_disturbance,
                row=row,
                scr_span=scr_span,
                disturbance_span=disturbance_span,
            ),
            row["SCR"],
            row["disturbance_mag"],
            row["best_J"],
            row["best_D"],
            row["_row_index"],
        ),
    )

    exact_match = (
        math.isclose(request_scr, matched_row["SCR"], rel_tol=0.0, abs_tol=1e-12)
        and math.isclose(
            request_disturbance,
            matched_row["disturbance_mag"],
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    )
    match_type = "exact" if exact_match else "nearest"

    recommended_j, j_reason = _clamp_with_reason(
        value=matched_row["best_J"],
        lower=j_min,
        upper=j_max,
        name="J",
    )
    recommended_d, d_reason = _clamp_with_reason(
        value=matched_row["best_D"],
        lower=d_min,
        upper=d_max,
        name="D",
    )

    reason_parts = [
        "Exact match in best-params table."
        if exact_match
        else "Nearest row selected by normalized SCR/disturbance_mag distance."
    ]
    reason_parts.extend(part for part in (j_reason, d_reason) if part)

    return {
        "J": recommended_j,
        "D": recommended_d,
        "SCR": request_scr,
        "disturbance_mag": request_disturbance,
        "matched_SCR": matched_row["SCR"],
        "matched_disturbance_mag": matched_row["disturbance_mag"],
        "source": matched_row["_source_csv"],
        "match_type": match_type,
        "score": matched_row["score"],
        "reason": " ".join(reason_parts),
    }


def _coerce_best_param_row(row: Mapping[str, Any], index: int) -> Dict[str, Any]:
    parsed = dict(row)
    row_number = index + 1
    for column in REQUIRED_BEST_PARAM_COLUMNS:
        parsed[column] = _parse_finite_float(
            row.get(column),
            column_name=column,
            row_number=row_number,
        )

    if parsed["SCR"] <= 0.0:
        raise ValueError(f"Best-params row {row_number} has SCR <= 0: {parsed['SCR']}")
    if parsed["disturbance_mag"] < 0.0:
        raise ValueError(
            f"Best-params row {row_number} has disturbance_mag < 0: "
            f"{parsed['disturbance_mag']}"
        )

    parsed["_source_csv"] = str(row.get("_source_csv", "best_params_rows"))
    parsed["_row_index"] = index
    return parsed


def _parse_finite_float(value: Any, *, column_name: str, row_number: int) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(
            f"Best-params row {row_number} column {column_name} must be numeric."
        )

    try:
        number = float(str(value).strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Best-params row {row_number} column {column_name} must be numeric."
        ) from exc

    if not math.isfinite(number):
        raise ValueError(
            f"Best-params row {row_number} column {column_name} must be finite."
        )
    return number


def _validate_policy_input(
    value: Any,
    name: str,
    *,
    lower_bound: float,
    inclusive: bool,
) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} must be numeric.")

    try:
        number = float(str(value).strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric.") from exc

    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite.")
    if inclusive:
        if number < lower_bound:
            raise ValueError(f"{name} must be >= {lower_bound}.")
    elif number <= lower_bound:
        raise ValueError(f"{name} must be > {lower_bound}.")
    return number


def _validate_bounds(lower: Any, upper: Any, name: str) -> Tuple[float, float]:
    lower_value = _validate_policy_input(
        lower,
        f"{name}_min",
        lower_bound=-math.inf,
        inclusive=True,
    )
    upper_value = _validate_policy_input(
        upper,
        f"{name}_max",
        lower_bound=-math.inf,
        inclusive=True,
    )
    if lower_value > upper_value:
        raise ValueError(f"{name}_min must be <= {name}_max.")
    return lower_value, upper_value


def _span(values: Sequence[float] | Any) -> float:
    value_list = list(values)
    span = max(value_list) - min(value_list)
    return span if span > 0.0 else 1.0


def _normalized_distance(
    *,
    request_scr: float,
    request_disturbance: float,
    row: Mapping[str, float],
    scr_span: float,
    disturbance_span: float,
) -> float:
    normalized_scr = (request_scr - row["SCR"]) / scr_span
    normalized_disturbance = (
        request_disturbance - row["disturbance_mag"]
    ) / disturbance_span
    return normalized_scr * normalized_scr + normalized_disturbance * normalized_disturbance


def _clamp_with_reason(
    *,
    value: float,
    lower: float,
    upper: float,
    name: str,
) -> Tuple[float, str]:
    if value < lower:
        return lower, f"{name} clamped from {value} to lower bound {lower}."
    if value > upper:
        return upper, f"{name} clamped from {value} to upper bound {upper}."
    return value, ""


__all__ = [
    "DEFAULT_BEST_PARAMS_CSV",
    "GainScheduledVSMPolicy",
    "RECOMMENDATION_COLUMNS",
    "REQUIRED_BEST_PARAM_COLUMNS",
    "load_best_params_csv",
    "recommend_from_best_params",
]
