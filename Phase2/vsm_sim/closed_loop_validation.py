"""Validate fixed piecewise closed-loop runs against one-shot Simulink runs.

The validation compares a fixed-controller segmented run with a normal
SimulinkAPI.run(...) baseline under the same J,D and disturbance settings.
Signal comparisons are interpolated onto a shared grid. The exact global
disturbance timestamp is excluded from that grid because one-shot and segmented
solver event samples can legitimately report opposite sides of the step at the
same nominal time.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Sequence

import numpy as np

from .api import CANONICAL_SIGNAL_KEYS, SimulinkAPI, save_result_json
from .closed_loop import generate_segment_schedule, run_piecewise_closed_loop, segment_to_dict
from .metrics import compute_metrics


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_VALIDATION_CSV = PROJECT_DIR / "results" / "summary" / "closed_loop_validation.csv"
DEFAULT_VALIDATION_ACTION_LOG_CSV = (
    PROJECT_DIR / "results" / "summary" / "closed_loop_validation_action_log.csv"
)
DEFAULT_VALIDATION_PIECEWISE_COMPARISON_CSV = (
    PROJECT_DIR / "results" / "summary" / "closed_loop_validation_piecewise_comparison.csv"
)

SIGNAL_ERROR_COLUMNS = (
    "max_abs_error_freq",
    "rms_error_freq",
    "max_abs_error_voltage",
    "rms_error_voltage",
    "max_abs_error_P",
    "rms_error_P",
    "max_abs_error_Q",
    "rms_error_Q",
)

METRIC_DIFF_COLUMNS = (
    "single_rocof_abs_max",
    "piecewise_rocof_abs_max",
    "metric_diff_rocof_abs_max",
    "single_nadir",
    "piecewise_nadir",
    "metric_diff_nadir",
    "single_freq_peak",
    "piecewise_freq_peak",
    "metric_diff_freq_peak",
    "single_settling_time_freq",
    "piecewise_settling_time_freq",
    "metric_diff_settling_time_freq",
    "single_max_voltage_dev",
    "piecewise_max_voltage_dev",
    "metric_diff_max_voltage_dev",
)

VALIDATION_COLUMNS = (
    "status",
    "error_message",
    "SCR",
    "disturbance_mag",
    "disturbance_time",
    "sim_time",
    "segment_duration",
    "J",
    "D",
    "max_step",
    "comparison_dt",
    "comparison_grid_start",
    "comparison_grid_end",
    "comparison_grid_points",
    "discontinuity_handling",
    "freq_tol",
    "voltage_tol",
    "p_tol",
    "q_tol",
    "nadir_diff_tol",
    "voltage_metric_diff_tol",
    "single_raw_output",
    "piecewise_raw_output",
    "action_log_csv",
    "comparison_csv",
    *SIGNAL_ERROR_COLUMNS,
    *METRIC_DIFF_COLUMNS,
    "signal_pass_freq",
    "signal_pass_voltage",
    "signal_pass_P",
    "signal_pass_Q",
    "metric_pass_nadir",
    "metric_pass_max_voltage_dev",
    "rocof_diff_reported_only",
)

DISCONTINUITY_HANDLING = (
    "common-grid interpolation excludes exactly disturbance_time; "
    "segment boundaries remain included"
)


class ValidationDataError(ValueError):
    """Raised when validation inputs are missing or inconsistent."""


@dataclass(frozen=True)
class ValidationTolerances:
    freq_tol: float = 2e-3
    voltage_tol: float = 2e-5
    p_tol: float = 1e-3
    q_tol: float = 1e-4
    nadir_diff_tol: float = 5e-4
    voltage_metric_diff_tol: float = 2e-5


@dataclass(frozen=True)
class ValidationConfig:
    SCR: float = 2.0
    disturbance_mag: float = 0.05
    disturbance_time: float = 1.0
    sim_time: float = 5.0
    segment_duration: float = 0.5
    J: float = 0.10
    D: float = 2.0
    max_step: float | None = 0.01
    comparison_dt: float = 0.01
    output_csv: Path | str = DEFAULT_VALIDATION_CSV
    single_raw_output: Path | str | None = None
    piecewise_raw_output: Path | str | None = None
    action_log_csv: Path | str = DEFAULT_VALIDATION_ACTION_LOG_CSV
    comparison_csv: Path | str = DEFAULT_VALIDATION_PIECEWISE_COMPARISON_CSV
    tolerances: ValidationTolerances = field(default_factory=ValidationTolerances)
    dry_run: bool = False
    project_dir: Path | str = PROJECT_DIR


@dataclass(frozen=True)
class ValidationPaths:
    output_csv: Path
    single_raw_output: Path
    piecewise_raw_output: Path
    action_log_csv: Path
    comparison_csv: Path


def default_validation_single_raw_output_path(
    *,
    SCR: float,
    disturbance_mag: float,
) -> Path:
    filename = (
        "validation_single_run_fixed"
        f"__SCR_{_format_id_value(SCR)}"
        f"__dmag_{_format_id_value(disturbance_mag)}.json"
    )
    return PROJECT_DIR / "results" / "raw" / filename


def default_validation_piecewise_raw_output_path(
    *,
    SCR: float,
    disturbance_mag: float,
    segment_duration: float,
) -> Path:
    filename = (
        "validation_piecewise_fixed"
        f"__SCR_{_format_id_value(SCR)}"
        f"__dmag_{_format_id_value(disturbance_mag)}"
        f"__seg_{_format_id_value(segment_duration)}.json"
    )
    return PROJECT_DIR / "results" / "raw" / filename


def plan_closed_loop_validation(config: ValidationConfig) -> Dict[str, Any]:
    cfg = _validated_config(config)
    paths = _validation_paths(cfg)
    schedule = generate_segment_schedule(cfg.sim_time, cfg.segment_duration)
    return {
        "status": "dry_run",
        "single_raw_output": str(paths.single_raw_output),
        "piecewise_raw_output": str(paths.piecewise_raw_output),
        "output_csv": str(paths.output_csv),
        "action_log_csv": str(paths.action_log_csv),
        "comparison_csv": str(paths.comparison_csv),
        "segments": [segment_to_dict(segment) for segment in schedule],
        "tolerances": _tolerance_dict(cfg.tolerances),
        "max_step": cfg.max_step,
        "comparison_dt": cfg.comparison_dt,
        "discontinuity_handling": DISCONTINUITY_HANDLING,
    }


def run_closed_loop_validation(
    config: ValidationConfig,
    *,
    api_factory: Callable[..., Any] = SimulinkAPI,
    piecewise_runner: Callable[..., Dict[str, Any]] = run_piecewise_closed_loop,
) -> Dict[str, Any]:
    cfg = _validated_config(config)
    paths = _validation_paths(cfg)

    if cfg.dry_run:
        return plan_closed_loop_validation(cfg)

    api = api_factory(
        project_dir=str(Path(cfg.project_dir)),
        model="phase2_min_vsm",
        start_matlab=True,
    )
    try:
        single_result = api.run(
            J=cfg.J,
            D=cfg.D,
            SCR=cfg.SCR,
            disturbance_mag=cfg.disturbance_mag,
            disturbance_time=cfg.disturbance_time,
            sim_time=cfg.sim_time,
            keys=list(CANONICAL_SIGNAL_KEYS),
            max_step=cfg.max_step,
        )
    finally:
        if hasattr(api, "close"):
            api.close()

    save_result_json(single_result, str(paths.single_raw_output))

    piecewise_outcome = piecewise_runner(
        controller_type="fixed",
        SCR=cfg.SCR,
        disturbance_mag=cfg.disturbance_mag,
        disturbance_time=cfg.disturbance_time,
        sim_time=cfg.sim_time,
        segment_duration=cfg.segment_duration,
        initial_J=cfg.J,
        initial_D=cfg.D,
        raw_output=paths.piecewise_raw_output,
        action_log_csv=paths.action_log_csv,
        comparison_csv=paths.comparison_csv,
        dry_run=False,
        project_dir=cfg.project_dir,
        max_step=cfg.max_step,
    )

    if piecewise_outcome.get("status") != "success":
        row = format_failed_validation_row(
            cfg,
            paths,
            error_message=str(piecewise_outcome.get("error_message", "")),
        )
        write_validation_csv(paths.output_csv, [row])
        return {
            "status": "failed",
            "validation_row": row,
            "single_result": single_result,
            "piecewise_outcome": piecewise_outcome,
            "output_csv": str(paths.output_csv),
        }

    piecewise_result = piecewise_outcome["result"]
    row = build_validation_row(
        single_result=single_result,
        piecewise_result=piecewise_result,
        config=cfg,
        paths=paths,
    )
    write_validation_csv(paths.output_csv, [row])
    return {
        "status": row["status"],
        "validation_row": row,
        "single_result": single_result,
        "piecewise_result": piecewise_result,
        "piecewise_outcome": piecewise_outcome,
        "output_csv": str(paths.output_csv),
    }


def build_validation_row(
    *,
    single_result: Mapping[str, Any],
    piecewise_result: Mapping[str, Any],
    config: ValidationConfig,
    paths: ValidationPaths,
) -> Dict[str, Any]:
    cfg = _validated_config(config)
    signal_errors, grid_meta = compute_signal_errors(
        single_result,
        piecewise_result,
        comparison_dt=cfg.comparison_dt,
        excluded_times=[cfg.disturbance_time],
    )
    metric_diffs = compute_metric_differences(single_result, piecewise_result)
    status, error_message, pass_flags = evaluate_validation_status(
        signal_errors,
        metric_diffs,
        cfg.tolerances,
    )

    row = _base_validation_row(cfg, paths)
    row.update(grid_meta)
    row.update(signal_errors)
    row.update(metric_diffs)
    row.update(pass_flags)
    row["status"] = status
    row["error_message"] = error_message
    row["rocof_diff_reported_only"] = True
    return _ordered_validation_row(row)


def format_failed_validation_row(
    config: ValidationConfig,
    paths: ValidationPaths,
    *,
    error_message: str,
) -> Dict[str, Any]:
    row = _base_validation_row(config, paths)
    row["status"] = "failed"
    row["error_message"] = error_message
    row["rocof_diff_reported_only"] = True
    return _ordered_validation_row(row)


def compute_signal_errors(
    single_result: Mapping[str, Any],
    piecewise_result: Mapping[str, Any],
    *,
    comparison_dt: float,
    excluded_times: Sequence[float] = (),
) -> tuple[Dict[str, float], Dict[str, Any]]:
    single = validate_time_series_result(single_result, label="single_result")
    piecewise = validate_time_series_result(piecewise_result, label="piecewise_result")
    grid = build_common_time_grid(
        single["t"],
        piecewise["t"],
        dt=comparison_dt,
        excluded_times=excluded_times,
    )
    single_interp = interpolate_signals_to_grid(single, grid)
    piecewise_interp = interpolate_signals_to_grid(piecewise, grid)

    errors: Dict[str, float] = {}
    for signal in CANONICAL_SIGNAL_KEYS:
        diff = piecewise_interp[signal] - single_interp[signal]
        errors[f"max_abs_error_{signal}"] = float(np.max(np.abs(diff)))
        errors[f"rms_error_{signal}"] = float(np.sqrt(np.mean(diff * diff)))

    grid_meta = {
        "comparison_grid_start": float(grid[0]),
        "comparison_grid_end": float(grid[-1]),
        "comparison_grid_points": int(grid.size),
        "discontinuity_handling": DISCONTINUITY_HANDLING,
    }
    return errors, grid_meta


def compute_metric_differences(
    single_result: Mapping[str, Any],
    piecewise_result: Mapping[str, Any],
) -> Dict[str, float]:
    validate_time_series_result(single_result, label="single_result")
    validate_time_series_result(piecewise_result, label="piecewise_result")
    single_metrics = compute_metrics(single_result)
    piecewise_metrics = compute_metrics(piecewise_result)

    return {
        "single_rocof_abs_max": float(single_metrics["rocof_abs_max"]),
        "piecewise_rocof_abs_max": float(piecewise_metrics["rocof_abs_max"]),
        "metric_diff_rocof_abs_max": _abs_metric_diff(
            single_metrics["rocof_abs_max"],
            piecewise_metrics["rocof_abs_max"],
        ),
        "single_nadir": float(single_metrics["nadir"]),
        "piecewise_nadir": float(piecewise_metrics["nadir"]),
        "metric_diff_nadir": _abs_metric_diff(
            single_metrics["nadir"],
            piecewise_metrics["nadir"],
        ),
        "single_freq_peak": float(single_metrics["freq_peak"]),
        "piecewise_freq_peak": float(piecewise_metrics["freq_peak"]),
        "metric_diff_freq_peak": _abs_metric_diff(
            single_metrics["freq_peak"],
            piecewise_metrics["freq_peak"],
        ),
        "single_settling_time_freq": float(single_metrics["settling_time_freq"]),
        "piecewise_settling_time_freq": float(piecewise_metrics["settling_time_freq"]),
        "metric_diff_settling_time_freq": _abs_metric_diff(
            single_metrics["settling_time_freq"],
            piecewise_metrics["settling_time_freq"],
        ),
        "single_max_voltage_dev": float(single_metrics["max_voltage_dev"]),
        "piecewise_max_voltage_dev": float(piecewise_metrics["max_voltage_dev"]),
        "metric_diff_max_voltage_dev": _abs_metric_diff(
            single_metrics["max_voltage_dev"],
            piecewise_metrics["max_voltage_dev"],
        ),
    }


def evaluate_validation_status(
    signal_errors: Mapping[str, Any],
    metric_diffs: Mapping[str, Any],
    tolerances: ValidationTolerances = ValidationTolerances(),
) -> tuple[str, str, Dict[str, bool]]:
    tol = _validated_tolerances(tolerances)
    flags = {
        "signal_pass_freq": _within_tolerance(
            signal_errors.get("max_abs_error_freq"),
            tol.freq_tol,
        ),
        "signal_pass_voltage": _within_tolerance(
            signal_errors.get("max_abs_error_voltage"),
            tol.voltage_tol,
        ),
        "signal_pass_P": _within_tolerance(
            signal_errors.get("max_abs_error_P"),
            tol.p_tol,
        ),
        "signal_pass_Q": _within_tolerance(
            signal_errors.get("max_abs_error_Q"),
            tol.q_tol,
        ),
        "metric_pass_nadir": _within_tolerance(
            metric_diffs.get("metric_diff_nadir"),
            tol.nadir_diff_tol,
        ),
        "metric_pass_max_voltage_dev": _within_tolerance(
            metric_diffs.get("metric_diff_max_voltage_dev"),
            tol.voltage_metric_diff_tol,
        ),
    }
    failed = [name for name, passed in flags.items() if not passed]
    if failed:
        return "failed", "Validation tolerances exceeded: " + ", ".join(failed), flags
    return "pass", "", flags


def validate_time_series_result(
    result: Mapping[str, Any],
    *,
    label: str,
) -> Dict[str, Any]:
    if not isinstance(result, Mapping):
        raise ValidationDataError(f"{label} must be a mapping.")
    if "t" not in result:
        raise ValidationDataError(f"{label} is missing required key 't'.")
    if "signals" not in result:
        raise ValidationDataError(f"{label} is missing required key 'signals'.")

    t = _as_1d_float_array(result["t"], name=f"{label} time axis")
    if t.size < 2:
        raise ValidationDataError(f"{label} time axis must contain at least 2 points.")
    if not np.all(np.isfinite(t)):
        raise ValidationDataError(f"{label} time axis contains NaN or Inf.")
    if not np.all(np.diff(t) > 0):
        raise ValidationDataError(f"{label} time axis must be strictly increasing.")

    signals_in = result["signals"]
    if not isinstance(signals_in, Mapping):
        raise ValidationDataError(f"{label} signals must be a mapping.")

    signals: Dict[str, np.ndarray] = {}
    for key in CANONICAL_SIGNAL_KEYS:
        if key not in signals_in:
            raise ValidationDataError(f'{label} missing required signal "{key}".')
        values = _as_1d_float_array(
            signals_in[key],
            name=f"{label} signal {key}",
        )
        if values.size != t.size:
            raise ValidationDataError(
                f"{label} signal {key} length {values.size} does not match "
                f"time axis length {t.size}."
            )
        if not np.all(np.isfinite(values)):
            raise ValidationDataError(f"{label} signal {key} contains NaN or Inf.")
        signals[key] = values

    return {
        "meta": dict(result.get("meta", {})),
        "t": t,
        "signals": signals,
    }


def build_common_time_grid(
    single_t: Sequence[float],
    piecewise_t: Sequence[float],
    *,
    dt: float,
    excluded_times: Sequence[float] = (),
) -> np.ndarray:
    dt_value = _positive_float(dt, "comparison_dt")
    t_single = _validated_time_axis(single_t, label="single_result")
    t_piecewise = _validated_time_axis(piecewise_t, label="piecewise_result")
    start = max(float(t_single[0]), float(t_piecewise[0]))
    end = min(float(t_single[-1]), float(t_piecewise[-1]))
    if end <= start:
        raise ValidationDataError(
            "single_result and piecewise_result time axes do not overlap."
        )

    count = int(math.floor((end - start) / dt_value)) + 1
    grid = start + np.arange(count, dtype=float) * dt_value
    grid = grid[grid <= end + max(1e-12, dt_value * 1e-9)]
    if grid.size == 0 or grid[-1] < end - max(1e-12, dt_value * 1e-9):
        grid = np.append(grid, end)

    for excluded in excluded_times:
        value = _nonnegative_float(excluded, "excluded_time")
        tolerance = max(1e-12, dt_value * 1e-9)
        grid = grid[np.abs(grid - value) > tolerance]

    if grid.size < 2:
        raise ValidationDataError("common comparison time grid has fewer than 2 points.")
    return grid.astype(float, copy=False)


def interpolate_signals_to_grid(
    normalized_result: Mapping[str, Any],
    grid: Sequence[float],
) -> Dict[str, np.ndarray]:
    t = _validated_time_axis(normalized_result["t"], label="normalized_result")
    grid_array = _as_1d_float_array(grid, name="comparison grid")
    if grid_array.size < 2:
        raise ValidationDataError("comparison grid must contain at least 2 points.")
    if grid_array[0] < t[0] - 1e-12 or grid_array[-1] > t[-1] + 1e-12:
        raise ValidationDataError("comparison grid is outside a result time axis.")

    signals = normalized_result["signals"]
    return {
        key: np.interp(grid_array, t, np.asarray(signals[key], dtype=float))
        for key in CANONICAL_SIGNAL_KEYS
    }


def write_validation_csv(
    path: Path | str,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(VALIDATION_COLUMNS),
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in VALIDATION_COLUMNS})


def _base_validation_row(
    config: ValidationConfig,
    paths: ValidationPaths,
) -> Dict[str, Any]:
    cfg = _validated_config(config)
    tol = cfg.tolerances
    row = {column: "" for column in VALIDATION_COLUMNS}
    row.update(
        {
            "SCR": cfg.SCR,
            "disturbance_mag": cfg.disturbance_mag,
            "disturbance_time": cfg.disturbance_time,
            "sim_time": cfg.sim_time,
            "segment_duration": cfg.segment_duration,
            "J": cfg.J,
            "D": cfg.D,
            "max_step": "" if cfg.max_step is None else cfg.max_step,
            "comparison_dt": cfg.comparison_dt,
            "discontinuity_handling": DISCONTINUITY_HANDLING,
            "freq_tol": tol.freq_tol,
            "voltage_tol": tol.voltage_tol,
            "p_tol": tol.p_tol,
            "q_tol": tol.q_tol,
            "nadir_diff_tol": tol.nadir_diff_tol,
            "voltage_metric_diff_tol": tol.voltage_metric_diff_tol,
            "single_raw_output": str(paths.single_raw_output),
            "piecewise_raw_output": str(paths.piecewise_raw_output),
            "action_log_csv": str(paths.action_log_csv),
            "comparison_csv": str(paths.comparison_csv),
        }
    )
    return row


def _ordered_validation_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    return {column: row.get(column, "") for column in VALIDATION_COLUMNS}


def _validation_paths(config: ValidationConfig) -> ValidationPaths:
    return ValidationPaths(
        output_csv=Path(config.output_csv),
        single_raw_output=(
            Path(config.single_raw_output)
            if config.single_raw_output is not None
            else default_validation_single_raw_output_path(
                SCR=config.SCR,
                disturbance_mag=config.disturbance_mag,
            )
        ),
        piecewise_raw_output=(
            Path(config.piecewise_raw_output)
            if config.piecewise_raw_output is not None
            else default_validation_piecewise_raw_output_path(
                SCR=config.SCR,
                disturbance_mag=config.disturbance_mag,
                segment_duration=config.segment_duration,
            )
        ),
        action_log_csv=Path(config.action_log_csv),
        comparison_csv=Path(config.comparison_csv),
    )


def _validated_config(config: ValidationConfig) -> ValidationConfig:
    tolerances = _validated_tolerances(config.tolerances)
    scr = _positive_float(config.SCR, "SCR")
    dmag = _nonnegative_float(config.disturbance_mag, "disturbance_mag")
    dtime = _nonnegative_float(config.disturbance_time, "disturbance_time")
    sim_time = _positive_float(config.sim_time, "sim_time")
    segment_duration = _positive_float(config.segment_duration, "segment_duration")
    j_value = _positive_float(config.J, "J")
    d_value = _nonnegative_float(config.D, "D")
    max_step = None if config.max_step is None else _positive_float(config.max_step, "max_step")
    comparison_dt = _positive_float(config.comparison_dt, "comparison_dt")
    if dtime > sim_time:
        raise ValueError("disturbance_time must be <= sim_time.")
    return ValidationConfig(
        SCR=scr,
        disturbance_mag=dmag,
        disturbance_time=dtime,
        sim_time=sim_time,
        segment_duration=segment_duration,
        J=j_value,
        D=d_value,
        max_step=max_step,
        comparison_dt=comparison_dt,
        output_csv=config.output_csv,
        single_raw_output=config.single_raw_output,
        piecewise_raw_output=config.piecewise_raw_output,
        action_log_csv=config.action_log_csv,
        comparison_csv=config.comparison_csv,
        tolerances=tolerances,
        dry_run=bool(config.dry_run),
        project_dir=config.project_dir,
    )


def _validated_tolerances(tolerances: ValidationTolerances) -> ValidationTolerances:
    return ValidationTolerances(
        freq_tol=_positive_float(tolerances.freq_tol, "freq_tol"),
        voltage_tol=_positive_float(tolerances.voltage_tol, "voltage_tol"),
        p_tol=_positive_float(tolerances.p_tol, "p_tol"),
        q_tol=_positive_float(tolerances.q_tol, "q_tol"),
        nadir_diff_tol=_positive_float(tolerances.nadir_diff_tol, "nadir_diff_tol"),
        voltage_metric_diff_tol=_positive_float(
            tolerances.voltage_metric_diff_tol,
            "voltage_metric_diff_tol",
        ),
    )


def _tolerance_dict(tolerances: ValidationTolerances) -> Dict[str, float]:
    tol = _validated_tolerances(tolerances)
    return {
        "freq_tol": tol.freq_tol,
        "voltage_tol": tol.voltage_tol,
        "p_tol": tol.p_tol,
        "q_tol": tol.q_tol,
        "nadir_diff_tol": tol.nadir_diff_tol,
        "voltage_metric_diff_tol": tol.voltage_metric_diff_tol,
    }


def _validated_time_axis(values: Sequence[float], *, label: str) -> np.ndarray:
    t = _as_1d_float_array(values, name=f"{label} time axis")
    if t.size < 2:
        raise ValidationDataError(f"{label} time axis must contain at least 2 points.")
    if not np.all(np.isfinite(t)):
        raise ValidationDataError(f"{label} time axis contains NaN or Inf.")
    if not np.all(np.diff(t) > 0):
        raise ValidationDataError(f"{label} time axis must be strictly increasing.")
    return t


def _as_1d_float_array(values: Any, *, name: str) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValidationDataError(f"{name} must be numeric.") from exc
    array = np.squeeze(array)
    if array.ndim != 1:
        raise ValidationDataError(f"{name} must be 1D after squeeze.")
    return array.astype(float, copy=False)


def _positive_float(value: Any, name: str) -> float:
    number = _finite_float(value, name)
    if number <= 0.0:
        raise ValueError(f"{name} must be > 0.")
    return number


def _nonnegative_float(value: Any, name: str) -> float:
    number = _finite_float(value, name)
    if number < 0.0:
        raise ValueError(f"{name} must be >= 0.")
    return number


def _finite_float(value: Any, name: str) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite numeric scalar.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite numeric scalar.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite.")
    return number


def _within_tolerance(value: Any, tolerance: float) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number) and abs(number) <= tolerance


def _abs_metric_diff(a: Any, b: Any) -> float:
    a_float = float(a)
    b_float = float(b)
    if math.isnan(a_float) and math.isnan(b_float):
        return 0.0
    if not math.isfinite(a_float) or not math.isfinite(b_float):
        return float("nan")
    return abs(b_float - a_float)


def _format_id_value(value: float) -> str:
    return f"{float(value):.4f}".replace("-", "m").replace(".", "p")


__all__ = [
    "DEFAULT_VALIDATION_ACTION_LOG_CSV",
    "DEFAULT_VALIDATION_CSV",
    "DEFAULT_VALIDATION_PIECEWISE_COMPARISON_CSV",
    "DISCONTINUITY_HANDLING",
    "METRIC_DIFF_COLUMNS",
    "SIGNAL_ERROR_COLUMNS",
    "VALIDATION_COLUMNS",
    "ValidationConfig",
    "ValidationDataError",
    "ValidationPaths",
    "ValidationTolerances",
    "build_common_time_grid",
    "build_validation_row",
    "compute_metric_differences",
    "compute_signal_errors",
    "default_validation_piecewise_raw_output_path",
    "default_validation_single_raw_output_path",
    "evaluate_validation_status",
    "format_failed_validation_row",
    "interpolate_signals_to_grid",
    "plan_closed_loop_validation",
    "run_closed_loop_validation",
    "validate_time_series_result",
    "write_validation_csv",
]
