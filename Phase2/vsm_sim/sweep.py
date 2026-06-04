"""Batch sweep helpers for Step 10 VSM experiments."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

from .api import CANONICAL_SIGNAL_KEYS, make_case_filename, save_result_json
from .metrics import compute_metrics


DEFAULT_SCR_LIST = (2.0, 3.0, 5.0, 10.0)
DEFAULT_J_LIST = (0.02, 0.05, 0.10, 0.20)
DEFAULT_D_LIST = (0.5, 1.0, 2.0, 4.0)
DEFAULT_DISTURBANCE_MAG_LIST = (0.02, 0.05, 0.10)
DEFAULT_DISTURBANCE_TIME = 1.0
DEFAULT_SIM_TIME = 5.0

METRIC_COLUMNS = (
    "rocof_abs_max",
    "rocof_max",
    "rocof_min",
    "nadir",
    "freq_peak",
    "settling_time_freq",
    "settling_time_voltage",
    "max_voltage_dev",
    "steady_state_error_freq",
    "steady_state_error_voltage",
)

SUMMARY_COLUMNS = (
    "case_id",
    "SCR",
    "Xg",
    "grid_strength_source",
    "J",
    "D",
    "disturbance_mag",
    "disturbance_time",
    "sim_time",
    *METRIC_COLUMNS,
    "raw_json_path",
    "status",
    "error_message",
)


@dataclass(frozen=True)
class SweepCase:
    """One externally specified SCR/J/D/disturbance simulation case."""

    SCR: float
    J: float
    D: float
    disturbance_mag: float
    disturbance_time: float = DEFAULT_DISTURBANCE_TIME
    sim_time: float = DEFAULT_SIM_TIME

    @property
    def case_id(self) -> str:
        parts = [
            f"SCR_{_format_id_value(self.SCR)}",
            f"J_{_format_id_value(self.J)}",
            f"D_{_format_id_value(self.D)}",
            f"dmag_{_format_id_value(self.disturbance_mag)}",
            f"dt_{_format_id_value(self.disturbance_time)}",
            f"sim_{_format_id_value(self.sim_time)}",
        ]
        return "__".join(parts)

    def run_kwargs(self) -> Dict[str, Any]:
        """Return kwargs for SimulinkAPI.run using SCR, not Xg."""
        return {
            "J": self.J,
            "D": self.D,
            "SCR": self.SCR,
            "disturbance_mag": self.disturbance_mag,
            "disturbance_time": self.disturbance_time,
            "sim_time": self.sim_time,
            "keys": list(CANONICAL_SIGNAL_KEYS),
        }


def generate_case_grid(
    SCR_list: Sequence[float] = DEFAULT_SCR_LIST,
    J_list: Sequence[float] = DEFAULT_J_LIST,
    D_list: Sequence[float] = DEFAULT_D_LIST,
    disturbance_mag_list: Sequence[float] = DEFAULT_DISTURBANCE_MAG_LIST,
    disturbance_time: float = DEFAULT_DISTURBANCE_TIME,
    sim_time: float = DEFAULT_SIM_TIME,
) -> List[SweepCase]:
    """Generate the deterministic Cartesian product for the batch sweep."""
    return [
        SweepCase(
            SCR=float(SCR),
            J=float(J),
            D=float(D),
            disturbance_mag=float(disturbance_mag),
            disturbance_time=float(disturbance_time),
            sim_time=float(sim_time),
        )
        for SCR in SCR_list
        for J in J_list
        for D in D_list
        for disturbance_mag in disturbance_mag_list
    ]


def limit_cases(cases: Iterable[SweepCase], limit: Optional[int]) -> List[SweepCase]:
    """Return at most the first ``limit`` cases while preserving order."""
    case_list = list(cases)
    if limit is None:
        return case_list
    if limit < 0:
        raise ValueError("limit must be >= 0.")
    return case_list[:limit]


def format_success_row(
    case: SweepCase,
    result: Mapping[str, Any],
    metrics: Mapping[str, Any],
    raw_json_path: Path,
) -> Dict[str, Any]:
    """Format one successful simulation row for the summary CSV."""
    meta = result.get("meta", {})
    row = _base_summary_row(case=case, meta=meta)

    for column in METRIC_COLUMNS:
        row[column] = metrics[column]

    row["raw_json_path"] = str(raw_json_path)
    row["status"] = "success"
    row["error_message"] = ""
    return row


def format_failed_row(
    case: SweepCase,
    error_message: str,
    result: Optional[Mapping[str, Any]] = None,
    raw_json_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Format one failed simulation row for the summary CSV."""
    meta = result.get("meta", {}) if result is not None else {}
    row = _base_summary_row(case=case, meta=meta)

    for column in METRIC_COLUMNS:
        row[column] = ""

    row["raw_json_path"] = "" if raw_json_path is None else str(raw_json_path)
    row["status"] = "failed"
    row["error_message"] = str(error_message)
    return row


def run_single_case(api: Any, case: SweepCase, raw_dir: Path) -> Dict[str, Any]:
    """Run one case, save raw JSON when available, and return a CSV row."""
    result: Optional[Mapping[str, Any]] = None
    raw_json_path: Optional[Path] = None

    try:
        result = api.run(**case.run_kwargs())

        candidate_path = raw_dir / make_case_filename(dict(result))
        save_result_json(dict(result), str(candidate_path))
        raw_json_path = candidate_path

        metrics = compute_metrics(result)
        return format_success_row(
            case=case,
            result=result,
            metrics=metrics,
            raw_json_path=raw_json_path,
        )
    except Exception as exc:
        return format_failed_row(
            case=case,
            error_message=str(exc),
            result=result,
            raw_json_path=raw_json_path,
        )


def run_sweep(
    api: Any,
    cases: Iterable[SweepCase],
    raw_dir: Path,
    output_csv: Path,
    on_case_start: Optional[Callable[[int, int, SweepCase], None]] = None,
    on_case_done: Optional[Callable[[int, int, SweepCase, Mapping[str, Any]], None]] = None,
) -> List[Dict[str, Any]]:
    """
    Run a sweep and write summary rows incrementally.

    A failed case is recorded as one CSV row and does not stop later cases.
    """
    case_list = list(cases)
    raw_dir.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(SUMMARY_COLUMNS))
        writer.writeheader()

        total = len(case_list)
        for index, case in enumerate(case_list, start=1):
            if on_case_start is not None:
                on_case_start(index, total, case)

            row = run_single_case(api=api, case=case, raw_dir=raw_dir)
            writer.writerow(_ordered_row(row))
            f.flush()
            rows.append(row)

            if on_case_done is not None:
                on_case_done(index, total, case, row)

    return rows


def write_summary_csv(rows: Iterable[Mapping[str, Any]], output_csv: Path) -> None:
    """Write rows using the stable Step 10 summary column order."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(SUMMARY_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow(_ordered_row(row))


def _base_summary_row(
    case: SweepCase,
    meta: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    meta = meta or {}
    row = {column: "" for column in SUMMARY_COLUMNS}

    row["case_id"] = case.case_id
    row["SCR"] = _value_or_default(meta.get("SCR"), case.SCR)
    row["Xg"] = _value_or_default(meta.get("Xg"), "")
    row["grid_strength_source"] = _value_or_default(
        meta.get("grid_strength_source"),
        "SCR",
    )
    row["J"] = _value_or_default(meta.get("J"), case.J)
    row["D"] = _value_or_default(meta.get("D"), case.D)
    row["disturbance_mag"] = _value_or_default(
        meta.get("disturbance_mag"),
        case.disturbance_mag,
    )
    row["disturbance_time"] = _value_or_default(
        meta.get("disturbance_time"),
        case.disturbance_time,
    )
    row["sim_time"] = _value_or_default(meta.get("sim_time"), case.sim_time)
    return row


def _ordered_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    return {column: row.get(column, "") for column in SUMMARY_COLUMNS}


def _value_or_default(value: Any, default: Any) -> Any:
    return default if value is None else value


def _format_id_value(value: float) -> str:
    return f"{float(value):.4f}".replace("-", "m").replace(".", "p")


__all__ = [
    "DEFAULT_D_LIST",
    "DEFAULT_DISTURBANCE_MAG_LIST",
    "DEFAULT_DISTURBANCE_TIME",
    "DEFAULT_J_LIST",
    "DEFAULT_SCR_LIST",
    "DEFAULT_SIM_TIME",
    "METRIC_COLUMNS",
    "SUMMARY_COLUMNS",
    "SweepCase",
    "format_failed_row",
    "format_success_row",
    "generate_case_grid",
    "limit_cases",
    "run_single_case",
    "run_sweep",
    "write_summary_csv",
]
