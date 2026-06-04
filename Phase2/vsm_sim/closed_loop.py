"""Piecewise segmented closed-loop VSM simulation helpers for Step 15.

The implementation separates the auditable pure-Python orchestration from the
MATLAB/Simulink segment runner. Unit tests exercise the schedule, disturbance
mapping, controller adapters, concatenation, schemas, and dry-run behavior
without starting MATLAB.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Protocol, Sequence

from .ai_policy import DEFAULT_AI_MODEL_JSON, AIScoreSurrogatePolicy
from .api import (
    CANONICAL_SIGNAL_KEYS,
    OutputValidationError,
    SCR_MAPPING_ASSUMPTION,
    SimulinkAPI,
    compute_xg_from_scr,
    save_result_json,
)
from .metrics import compute_metrics
from .policy import DEFAULT_BEST_PARAMS_CSV, GainScheduledVSMPolicy


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_ACTION_LOG_CSV = PROJECT_DIR / "results" / "summary" / "closed_loop_action_log.csv"
DEFAULT_COMPARISON_CSV = (
    PROJECT_DIR / "results" / "summary" / "closed_loop_comparison.csv"
)

ACTION_LOG_COLUMNS = (
    "case_id",
    "segment_index",
    "t_start",
    "t_end",
    "observed_freq",
    "observed_voltage",
    "observed_P",
    "observed_Q",
    "estimated_rocof",
    "J_old",
    "D_old",
    "J_new",
    "D_new",
    "controller_type",
    "reason",
    "state_mode",
    "status",
    "error_message",
)

COMPARISON_COLUMNS = (
    "SCR",
    "disturbance_mag",
    "controller_type",
    "segment_duration",
    "J_initial",
    "D_initial",
    "rocof_abs_max",
    "nadir",
    "freq_peak",
    "settling_time_freq",
    "settling_time_voltage",
    "max_voltage_dev",
    "steady_state_error_freq",
    "steady_state_error_voltage",
    "raw_json_path",
    "action_log_path",
    "status",
    "error_message",
)

SUPPORTED_CONTROLLER_TYPES = (
    "fixed",
    "gain_scheduled",
    "one_shot_gain_scheduled",
    "closed_loop_gain_scheduled",
    "closed_loop_derived_schedule",
    "ai",
)
SIMULINK_FINAL_STATE_MODE = "simulink_final_state"


@dataclass(frozen=True)
class SegmentWindow:
    """One closed-loop simulation window in global time."""

    segment_index: int
    t_start: float
    t_end: float

    @property
    def duration(self) -> float:
        return float(self.t_end - self.t_start)


@dataclass(frozen=True)
class SegmentDisturbanceParams:
    """Segment-local representation of one global load disturbance."""

    segment_start_time: float
    global_disturbance_time: float
    P_load_offset: float
    dP_load_segment: float
    t_step: float
    status: str


class SegmentRunner(Protocol):
    """Runtime boundary for one segmented Simulink call."""

    def run_segment(
        self,
        *,
        segment: SegmentWindow,
        J: float,
        D: float,
        SCR: float,
        disturbance_mag: float,
        disturbance_time: float,
    ) -> Dict[str, Any]:
        """Run one segment and return a result with local segment time."""


class FixedVSMPolicy:
    """Closed-loop adapter for the fixed-parameter baseline."""

    controller_type = "fixed"

    def __init__(self, J: float, D: float) -> None:
        self.J = _required_positive_finite_float(J, "initial_J")
        self.D = _required_nonnegative_finite_float(D, "initial_D")

    def recommend(self, SCR: Any, disturbance_mag: Any) -> Dict[str, Any]:
        _required_positive_finite_float(SCR, "SCR")
        _required_nonnegative_finite_float(disturbance_mag, "disturbance_mag")
        return {
            "J": self.J,
            "D": self.D,
            "SCR": float(SCR),
            "disturbance_mag": float(disturbance_mag),
            "source": "fixed_initial_parameters",
            "reason": "Fixed baseline keeps J,D constant across all segments.",
        }


class MatlabSegmentRunner:
    """MATLAB/Simulink segment runner using final-state carryover."""

    def __init__(
        self,
        *,
        project_dir: Path | str = PROJECT_DIR,
        model: str = "phase2_min_vsm",
        max_step: float | None = None,
    ) -> None:
        self.api = SimulinkAPI(
            project_dir=str(Path(project_dir)),
            model=model,
            start_matlab=True,
        )
        self.max_step = (
            None
            if max_step is None
            else _required_positive_finite_float(max_step, "max_step")
        )
        self.final_state_var = "xClosedLoopFinalState"
        self._has_final_state = False
        self.last_segment_extraction_diagnostics: Dict[str, Any] = {}

    def reset_case_state(self) -> None:
        """Clear state that must not carry across independent J/D cases."""
        self._has_final_state = False
        self.api._ensure_engine()
        try:
            self.api.eng.eval(
                f"if exist('{self.final_state_var}', 'var'), clear('{self.final_state_var}'); end",
                nargout=0,
            )
        except Exception as exc:
            raise RuntimeError(
                f'Failed to clear MATLAB final state "{self.final_state_var}": {exc}'
            ) from exc

        try:
            self.api.eng.set_param(
                self.api.model,
                "LoadInitialState",
                "off",
                "InitialState",
                "",
                nargout=0,
            )
        except Exception as exc:
            raise RuntimeError(
                f'Failed to disable LoadInitialState for model "{self.api.model}": {exc}'
            ) from exc

        self._restore_disturbance_step_block(strict=True)

    def close(self) -> None:
        try:
            self._restore_disturbance_step_block()
        finally:
            self.api.close()

    def run_segment(
        self,
        *,
        segment: SegmentWindow,
        J: float,
        D: float,
        SCR: float,
        disturbance_mag: float,
        disturbance_time: float,
    ) -> Dict[str, Any]:
        self.api._ensure_engine()
        disturbance = map_global_disturbance_to_segment(
            segment.t_start,
            segment.t_end,
            disturbance_time=disturbance_time,
            disturbance_mag=disturbance_mag,
        )

        self.api.eng.feval(
            "set_segment_params",
            self.api.model,
            float(J),
            float(D),
            float(SCR),
            float(disturbance_mag),
            float(disturbance_time),
            float(segment.t_start),
            float(segment.duration),
            nargout=1,
        )

        initial_state_var = self.final_state_var if self._has_final_state else ""
        run_args: list[Any] = [
            self.api.model,
            float(segment.duration),
            initial_state_var,
            self.final_state_var,
        ]
        if self.max_step is not None:
            run_args.append(float(self.max_step))
        try:
            (
                segment_state_mode,
                t_values,
                freq_values,
                voltage_values,
                p_values,
                q_values,
                source,
                diagnostics_json,
            ) = self.api.eng.feval(
                "run_segment_once_for_python",
                *run_args,
                nargout=8,
            )
            extracted = python_safe_segment_outputs_to_dict(
                t=t_values,
                freq=freq_values,
                voltage=voltage_values,
                p_signal=p_values,
                q_signal=q_values,
                source=source,
                diagnostics_json=diagnostics_json,
            )
        except Exception as exc:
            if _is_undefined_function_error(exc, "run_segment_once_for_python"):
                segment_state_mode, extracted = self._run_segment_once_legacy(run_args)
            else:
                diagnostics = self._read_last_canonical_extraction_diagnostics()
                self.last_segment_extraction_diagnostics = diagnostics
                raise RuntimeError(
                    "MATLAB segment execution or Python-safe output transfer failed. "
                    f"MATLAB error: {exc}. "
                    f"Diagnostics: {_compact_diagnostics_for_error(diagnostics)}. "
                    "Nonempty signal arrays are required for t, freq, voltage, P, and Q."
                ) from exc
        self._has_final_state = True
        self.last_segment_extraction_diagnostics = dict(
            extracted.get("diagnostics", {})
        )
        state_mode = _matlab_text(segment_state_mode) or SIMULINK_FINAL_STATE_MODE
        meta = self._segment_meta(
            J=J,
            D=D,
            SCR=SCR,
            disturbance_mag=disturbance_mag,
            disturbance_time=disturbance_time,
            segment=segment,
            disturbance=disturbance,
            state_mode=state_mode,
        )
        meta["output_extraction_diagnostics"] = extracted.get("diagnostics", {})
        meta["output_extraction_source"] = extracted.get("source", "")
        return {
            "meta": meta,
            "t": extracted["t"],
            "signals": extracted["signals"],
        }

    def _run_segment_once_legacy(
        self,
        run_args: Sequence[Any],
    ) -> tuple[Any, Dict[str, Any]]:
        extracted_from_matlab: Any | None = None
        try:
            sim_out, segment_state_mode, extracted_from_matlab = self.api.eng.feval(
                "run_segment_once",
                *run_args,
                nargout=3,
            )
        except Exception as exc:
            if not _is_too_many_output_arguments_error(exc):
                diagnostics = self._read_last_canonical_extraction_diagnostics()
                self.last_segment_extraction_diagnostics = diagnostics
                raise RuntimeError(
                    "MATLAB segment execution or Python-safe output transfer failed. "
                    f"MATLAB error: {exc}. "
                    f"Diagnostics: {_compact_diagnostics_for_error(diagnostics)}. "
                    "Nonempty signal arrays are required for t, freq, voltage, P, and Q."
                ) from exc
            sim_out, segment_state_mode = self.api.eng.feval(
                "run_segment_once",
                *run_args,
                nargout=2,
            )

        if extracted_from_matlab is not None:
            extracted = matlab_extracted_to_dict(extracted_from_matlab)
        else:
            extracted = self.api._extract_outputs_by_name(
                sim_out,
                list(CANONICAL_SIGNAL_KEYS),
            )
        return segment_state_mode, extracted

    def _read_last_canonical_extraction_diagnostics(self) -> Dict[str, Any]:
        if self.api.eng is None:
            return {}
        for name in (
            "LAST_SEGMENT_OUTPUT_EXTRACTION_DIAGNOSTICS_JSON",
            "LAST_TEMP_WORKSPACE_EXTRACTION_DIAGNOSTICS_JSON",
            "LAST_CANONICAL_EXTRACTION_DIAGNOSTICS_JSON",
        ):
            if not _matlab_base_variable_exists(self.api.eng, name):
                continue
            try:
                value = self.api.eng.eval(name, nargout=1)
            except Exception:
                continue
            diagnostics = _diagnostics_from_json_text(value)
            if diagnostics:
                diagnostics.setdefault("diagnostic_workspace_variable", name)
                return diagnostics

        for name in (
            "LAST_SEGMENT_OUTPUT_EXTRACTION_DIAGNOSTICS",
            "LAST_TEMP_WORKSPACE_EXTRACTION_DIAGNOSTICS",
            "LAST_CANONICAL_EXTRACTION_DIAGNOSTICS",
        ):
            if not _matlab_base_variable_exists(self.api.eng, name):
                continue
            try:
                value = self.api.eng.eval(name, nargout=1)
            except Exception:
                try:
                    value = self.api.eng.workspace[name]
                except Exception:
                    continue
            diagnostics = _to_builtin(value)
            if isinstance(diagnostics, dict):
                diagnostics.setdefault("diagnostic_workspace_variable", name)
            return diagnostics
        return {}

    def _segment_meta(
        self,
        *,
        J: float,
        D: float,
        SCR: float,
        disturbance_mag: float,
        disturbance_time: float,
        segment: SegmentWindow,
        disturbance: SegmentDisturbanceParams,
        state_mode: str,
    ) -> Dict[str, Any]:
        return {
            "J": float(J),
            "D": float(D),
            "SCR": float(SCR),
            "Xg": self.api._get_scalar_from_base("Xg"),
            "grid_strength_source": "SCR",
            "scr_mapping_assumption": SCR_MAPPING_ASSUMPTION,
            "Xf": self.api._get_scalar_from_base("Xf"),
            "P_ref": self.api._get_scalar_from_base("P_ref"),
            "E0": self.api._get_scalar_from_base("E0"),
            "Vg": self.api._get_scalar_from_base("Vg"),
            "disturbance_mag": float(disturbance_mag),
            "disturbance_time": float(disturbance_time),
            "sim_time": float(segment.duration),
            "delta0": self.api._get_scalar_from_base("delta0"),
            "model": self.api.model,
            "segment_index": segment.segment_index,
            "segment_start_time": segment.t_start,
            "segment_end_time": segment.t_end,
            "segment_duration": segment.duration,
            "segment_local_t_step": disturbance.t_step,
            "P_load_offset": disturbance.P_load_offset,
            "dP_load_segment": disturbance.dP_load_segment,
            "disturbance_segment_status": disturbance.status,
            "state_mode": state_mode,
            "time_axis": "local_segment",
            "max_step": self.max_step,
        }

    def _restore_disturbance_step_block(self, *, strict: bool = False) -> None:
        if self.api.eng is None:
            return
        try:
            block = f"{self.api.model}/Disturbance_Load/P_load_step"
            self.api.eng.set_param(
                block,
                "Before",
                "0",
                "After",
                "dP_load",
                "Time",
                "t_step",
                nargout=0,
            )
        except Exception as exc:
            if strict:
                raise RuntimeError(
                    f'Failed to restore disturbance step block for model "{self.api.model}": {exc}'
                ) from exc


def matlab_extracted_to_dict(
    extracted: Any,
    *,
    required_keys: Sequence[str] = CANONICAL_SIGNAL_KEYS,
) -> Dict[str, Any]:
    """Convert MATLAB-side extracted canonical struct into Python lists."""
    if extracted is None:
        raise OutputValidationError("MATLAB extracted output struct is missing.")

    t_values = _numeric_list_from_matlab(_get_matlab_field(extracted, "t"))
    if not t_values:
        raise OutputValidationError("MATLAB extracted output time vector is empty.")

    signals_obj = _get_matlab_field(extracted, "signals")
    signals: Dict[str, list[float]] = {}
    for key in required_keys:
        values = _numeric_list_from_matlab(_get_matlab_field(signals_obj, key))
        if not values:
            raise OutputValidationError(
                f'MATLAB extracted output "{key}" has empty data.'
            )
        if len(values) != len(t_values):
            raise OutputValidationError(
                f'MATLAB extracted output "{key}" length {len(values)} '
                f"does not match time length {len(t_values)}."
            )
        signals[key] = values

    diagnostics = _to_builtin(_get_matlab_field(extracted, "diagnostics"))
    if not isinstance(diagnostics, dict):
        diagnostics = {}

    return {
        "t": t_values,
        "signals": signals,
        "available_outputs": _string_list_from_matlab(
            _get_matlab_field(extracted, "available_outputs")
        ),
        "source": _matlab_text(_get_matlab_field(extracted, "source")),
        "diagnostics": diagnostics,
    }


def python_safe_segment_outputs_to_dict(
    *,
    t: Any,
    freq: Any,
    voltage: Any,
    p_signal: Any,
    q_signal: Any,
    source: Any,
    diagnostics_json: Any,
    required_keys: Sequence[str] = CANONICAL_SIGNAL_KEYS,
) -> Dict[str, Any]:
    """Build canonical output dict from Python-safe MATLAB return values."""
    t_values = _numeric_list_from_matlab(t)
    if not t_values:
        raise OutputValidationError("MATLAB Python-safe output time vector is empty.")

    raw_signals = {
        "freq": freq,
        "voltage": voltage,
        "P": p_signal,
        "Q": q_signal,
    }
    signals: Dict[str, list[float]] = {}
    for key in required_keys:
        values = _numeric_list_from_matlab(raw_signals.get(key))
        if not values:
            raise OutputValidationError(
                f'MATLAB Python-safe output "{key}" has empty data.'
            )
        if len(values) != len(t_values):
            raise OutputValidationError(
                f'MATLAB Python-safe output "{key}" length {len(values)} '
                f"does not match time length {len(t_values)}."
            )
        signals[key] = values

    source_text = _matlab_text(source)
    if not source_text:
        raise OutputValidationError("MATLAB Python-safe output source is empty.")

    diagnostics = _diagnostics_from_json_text(diagnostics_json)
    return {
        "t": t_values,
        "signals": signals,
        "available_outputs": list(required_keys),
        "source": source_text,
        "diagnostics": diagnostics,
    }


def _get_matlab_field(value: Any, field: str) -> Any:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return value.get(field)
    if hasattr(value, field):
        return getattr(value, field)
    try:
        return value[field]
    except Exception:
        pass
    try:
        return value[0][field]
    except Exception:
        return None


def _numeric_list_from_matlab(value: Any) -> list[float]:
    if value is None:
        return []
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        number = float(value)
        return [number] if math.isfinite(number) else []
    out: list[float] = []
    try:
        iterator = iter(value)
    except TypeError:
        return []
    for item in iterator:
        if isinstance(item, (list, tuple)):
            for nested in item:
                try:
                    number = float(nested)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(number):
                    out.append(number)
        else:
            try:
                number = float(item)
            except (TypeError, ValueError):
                nested_values = _numeric_list_from_matlab(item)
                out.extend(nested_values)
                continue
            if math.isfinite(number):
                out.append(number)
    return out


def _string_list_from_matlab(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    out: list[str] = []
    try:
        iterator = iter(value)
    except TypeError:
        return [str(value)]
    for item in iterator:
        if isinstance(item, (list, tuple)) and item:
            out.append(str(item[0]))
        else:
            out.append(str(item))
    return [item for item in out if item]


def _to_builtin(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _to_builtin(item) for key, item in value.items()}
    if hasattr(value, "_fieldnames"):
        return {
            str(field): _to_builtin(_get_matlab_field(value, str(field)))
            for field in value._fieldnames
        }
    if isinstance(value, (list, tuple)):
        return [_to_builtin(item) for item in value]
    try:
        return [_to_builtin(item) for item in value]
    except TypeError:
        return str(value)


def _diagnostics_from_json_text(value: Any) -> Dict[str, Any]:
    text = _matlab_text(value)
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return {
            "diagnostics_json_parse_error": str(exc),
            "diagnostics_json_raw": text[:1000],
        }
    if isinstance(parsed, dict):
        return parsed
    return {"diagnostics_json_value": parsed}


def _matlab_base_variable_exists(eng: Any, name: str) -> bool:
    safe_name = str(name).replace("'", "''")
    try:
        exists = eng.eval(f"exist('{safe_name}', 'var')", nargout=1)
    except Exception:
        return False
    try:
        return int(float(exists)) != 0
    except (TypeError, ValueError):
        return bool(exists)


def _is_too_many_output_arguments_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return "too many output" in text or "too many output arguments" in text


def _is_undefined_function_error(exc: Exception, function_name: str) -> bool:
    text = str(exc).lower()
    needle = function_name.lower()
    return needle in text and (
        "undefined" in text
        or "unrecognized" in text
        or "无法识别" in text
        or "未定义" in text
    )


def _compact_diagnostics_for_error(diagnostics: Mapping[str, Any]) -> str:
    if not diagnostics:
        return "{}"
    try:
        return json_dumps_compact(diagnostics)
    except Exception:
        return str(diagnostics)


def json_dumps_compact(value: Mapping[str, Any]) -> str:
    return json.dumps(dict(value), sort_keys=True, separators=(",", ":"))


def run_piecewise_closed_loop(
    *,
    controller_type: str,
    SCR: float,
    disturbance_mag: float,
    disturbance_time: float,
    sim_time: float,
    segment_duration: float,
    initial_J: float,
    initial_D: float,
    best_csv: Path | str = DEFAULT_BEST_PARAMS_CSV,
    ai_model_json: Path | str | None = None,
    raw_output: Path | str | None = None,
    action_log_csv: Path | str | None = None,
    comparison_csv: Path | str | None = None,
    segment_runner: SegmentRunner | None = None,
    dry_run: bool = False,
    project_dir: Path | str = PROJECT_DIR,
    max_step: float | None = None,
) -> Dict[str, Any]:
    """Run or plan a piecewise segmented closed-loop simulation."""
    normalized_controller = _normalize_controller_type(controller_type)
    scr = _required_positive_finite_float(SCR, "SCR")
    dmag = _required_nonnegative_finite_float(disturbance_mag, "disturbance_mag")
    dtime = _required_nonnegative_finite_float(disturbance_time, "disturbance_time")
    total_time = _required_positive_finite_float(sim_time, "sim_time")
    segment_dt = _required_positive_finite_float(segment_duration, "segment_duration")
    j_initial = _required_positive_finite_float(initial_J, "initial_J")
    d_initial = _required_nonnegative_finite_float(initial_D, "initial_D")
    max_step_value = (
        None
        if max_step is None
        else _required_positive_finite_float(max_step, "max_step")
    )
    if dtime > total_time:
        raise ValueError("disturbance_time must be <= sim_time.")

    schedule = generate_segment_schedule(total_time, segment_dt)
    raw_path = Path(raw_output) if raw_output is not None else default_raw_output_path(
        controller_type=normalized_controller,
        SCR=scr,
        disturbance_mag=dmag,
        segment_duration=segment_dt,
    )
    action_path = (
        Path(action_log_csv) if action_log_csv is not None else DEFAULT_ACTION_LOG_CSV
    )
    comparison_path = (
        Path(comparison_csv) if comparison_csv is not None else DEFAULT_COMPARISON_CSV
    )
    case_id = make_closed_loop_case_id(
        controller_type=normalized_controller,
        SCR=scr,
        disturbance_mag=dmag,
        segment_duration=segment_dt,
        sim_time=total_time,
    )

    if dry_run:
        return {
            "status": "dry_run",
            "controller_type": normalized_controller,
            "case_id": case_id,
            "segments": [segment_to_dict(segment) for segment in schedule],
            "raw_output": str(raw_path),
            "action_log_csv": str(action_path),
            "comparison_csv": str(comparison_path),
            "max_step": max_step_value,
        }

    controller = build_controller(
        normalized_controller,
        initial_J=j_initial,
        initial_D=d_initial,
        best_csv=best_csv,
        ai_model_json=ai_model_json,
    )
    runner_created = segment_runner is None
    runner = segment_runner or MatlabSegmentRunner(
        project_dir=project_dir,
        max_step=max_step_value,
    )

    segment_results: list[Dict[str, Any]] = []
    action_rows: list[Dict[str, Any]] = []
    j_current = j_initial
    d_current = d_initial

    try:
        for segment in schedule:
            try:
                segment_result = runner.run_segment(
                    segment=segment,
                    J=j_current,
                    D=d_current,
                    SCR=scr,
                    disturbance_mag=dmag,
                    disturbance_time=dtime,
                )
            except Exception as exc:
                error_message = str(exc)
                failed_action = format_action_row(
                    case_id=case_id,
                    segment=segment,
                    observed={},
                    estimated_rocof=None,
                    J_old=j_current,
                    D_old=d_current,
                    J_new=j_current,
                    D_new=d_current,
                    controller_type=normalized_controller,
                    reason="Segment simulation failed before controller update.",
                    state_mode=SIMULINK_FINAL_STATE_MODE,
                    status="failed",
                    error_message=error_message,
                )
                action_rows.append(failed_action)
                failed_comparison = format_failed_comparison_row(
                    SCR=scr,
                    disturbance_mag=dmag,
                    controller_type=normalized_controller,
                    segment_duration=segment_dt,
                    initial_J=j_initial,
                    initial_D=d_initial,
                    raw_json_path=raw_path,
                    action_log_path=action_path,
                    error_message=error_message,
                )
                write_action_log_csv(action_path, action_rows)
                write_comparison_csv(comparison_path, [failed_comparison])
                return {
                    "status": "failed",
                    "error_message": error_message,
                    "action_rows": action_rows,
                    "comparison_row": failed_comparison,
                }

            _ensure_segment_meta(segment_result, segment)
            observed = latest_observation(segment_result)
            estimated_rocof = estimate_terminal_rocof(segment_result)
            recommendation = recommend_controller_action(
                controller,
                controller_type=normalized_controller,
                SCR=scr,
                disturbance_mag=dmag,
            )
            j_new = _required_positive_finite_float(recommendation["J"], "J_new")
            d_new = _required_nonnegative_finite_float(recommendation["D"], "D_new")
            action_rows.append(
                format_action_row(
                    case_id=case_id,
                    segment=segment,
                    observed=observed,
                    estimated_rocof=estimated_rocof,
                    J_old=j_current,
                    D_old=d_current,
                    J_new=j_new,
                    D_new=d_new,
                    controller_type=normalized_controller,
                    reason=str(recommendation.get("reason", "")),
                    state_mode=str(
                        segment_result.get("meta", {}).get(
                            "state_mode",
                            SIMULINK_FINAL_STATE_MODE,
                        )
                    ),
                    status="success",
                    error_message="",
                )
            )
            segment_results.append(segment_result)
            j_current = j_new
            d_current = d_new

        base_meta = _closed_loop_meta(
            case_id=case_id,
            controller_type=normalized_controller,
            SCR=scr,
            disturbance_mag=dmag,
            disturbance_time=dtime,
            sim_time=total_time,
            segment_duration=segment_dt,
            initial_J=j_initial,
            initial_D=d_initial,
            final_J=j_current,
            final_D=d_current,
            max_step=max_step_value,
        )
        _inherit_actual_segment_meta(base_meta, segment_results[0].get("meta", {}))

        result = concatenate_segment_results(
            segment_results,
            base_meta=base_meta,
        )
        metrics = compute_metrics(result)
        result["metrics"] = metrics
        result["meta"]["action_count"] = len(action_rows)
        save_result_json(result, str(raw_path))

        comparison_row = format_success_comparison_row(
            SCR=scr,
            disturbance_mag=dmag,
            controller_type=normalized_controller,
            segment_duration=segment_dt,
            initial_J=j_initial,
            initial_D=d_initial,
            metrics=metrics,
            raw_json_path=raw_path,
            action_log_path=action_path,
        )
        write_action_log_csv(action_path, action_rows)
        write_comparison_csv(comparison_path, [comparison_row])
        return {
            "status": "success",
            "result": result,
            "metrics": metrics,
            "action_rows": action_rows,
            "comparison_row": comparison_row,
            "raw_json_path": str(raw_path),
            "action_log_path": str(action_path),
            "comparison_csv_path": str(comparison_path),
        }
    finally:
        if runner_created and hasattr(runner, "close"):
            runner.close()


def build_controller(
    controller_type: str,
    *,
    initial_J: float,
    initial_D: float,
    best_csv: Path | str = DEFAULT_BEST_PARAMS_CSV,
    ai_model_json: Path | str | None = None,
) -> Any:
    normalized = _normalize_controller_type(controller_type)
    if normalized == "fixed":
        return FixedVSMPolicy(J=initial_J, D=initial_D)
    if normalized in {
        "gain_scheduled",
        "one_shot_gain_scheduled",
        "closed_loop_gain_scheduled",
        "closed_loop_derived_schedule",
    }:
        return GainScheduledVSMPolicy(best_csv=best_csv)
    model_path = ai_model_json if ai_model_json is not None else DEFAULT_AI_MODEL_JSON
    return AIScoreSurrogatePolicy(model_json=model_path)


def recommend_controller_action(
    controller: Any,
    *,
    controller_type: str,
    SCR: float,
    disturbance_mag: float,
) -> Dict[str, Any]:
    _normalize_controller_type(controller_type)
    recommendation = controller.recommend(SCR=SCR, disturbance_mag=disturbance_mag)
    return dict(recommendation)


def generate_segment_schedule(
    sim_time: float,
    segment_duration: float,
) -> list[SegmentWindow]:
    total = _required_positive_finite_float(sim_time, "sim_time")
    duration = _required_positive_finite_float(segment_duration, "segment_duration")
    segments: list[SegmentWindow] = []
    t_start = 0.0
    tolerance = max(1e-12, total * 1e-12)

    while t_start < total - tolerance:
        t_end = min(total, t_start + duration)
        segments.append(
            SegmentWindow(
                segment_index=len(segments),
                t_start=float(t_start),
                t_end=float(t_end),
            )
        )
        t_start = t_end

    return segments


def map_global_disturbance_to_segment(
    t_start: float,
    t_end: float,
    *,
    disturbance_time: float,
    disturbance_mag: float,
) -> SegmentDisturbanceParams:
    start = _required_nonnegative_finite_float(t_start, "t_start")
    end = _required_positive_finite_float(t_end, "t_end")
    if end <= start:
        raise ValueError("t_end must be greater than t_start.")
    global_time = _required_nonnegative_finite_float(
        disturbance_time,
        "disturbance_time",
    )
    magnitude = _required_nonnegative_finite_float(
        disturbance_mag,
        "disturbance_mag",
    )
    duration = end - start
    no_event_time = duration + max(1.0, duration)

    if global_time <= start:
        return SegmentDisturbanceParams(
            segment_start_time=start,
            global_disturbance_time=global_time,
            P_load_offset=magnitude,
            dP_load_segment=0.0,
            t_step=no_event_time,
            status="already_applied",
        )
    if global_time >= end:
        return SegmentDisturbanceParams(
            segment_start_time=start,
            global_disturbance_time=global_time,
            P_load_offset=0.0,
            dP_load_segment=0.0,
            t_step=no_event_time,
            status="pending",
        )
    return SegmentDisturbanceParams(
        segment_start_time=start,
        global_disturbance_time=global_time,
        P_load_offset=0.0,
        dP_load_segment=magnitude,
        t_step=float(global_time - start),
        status="crossing",
    )


def concatenate_segment_results(
    segment_results: Sequence[Mapping[str, Any]],
    *,
    base_meta: Mapping[str, Any] | None = None,
    duplicate_tolerance: float = 1e-9,
) -> Dict[str, Any]:
    """Concatenate local segment outputs into one global-time result."""
    if not segment_results:
        raise ValueError("segment_results must not be empty.")

    t_out: list[float] = []
    signals_out: Dict[str, list[float]] = {key: [] for key in CANONICAL_SIGNAL_KEYS}

    for segment_result in segment_results:
        meta = segment_result.get("meta", {})
        if not isinstance(meta, Mapping):
            raise ValueError("segment result meta must be a mapping.")
        t_values = list(segment_result.get("t", []))
        signals = segment_result.get("signals", {})
        if not isinstance(signals, Mapping):
            raise ValueError("segment result signals must be a mapping.")
        segment_start = _required_nonnegative_finite_float(
            meta.get("segment_start_time", 0.0),
            "segment_start_time",
        )
        time_axis = str(meta.get("time_axis", "local_segment"))

        for index, local_t_raw in enumerate(t_values):
            local_t = _required_nonnegative_finite_float(local_t_raw, "segment t")
            global_t = local_t if time_axis == "global" else segment_start + local_t
            if t_out and global_t <= t_out[-1] + duplicate_tolerance:
                continue
            t_out.append(float(global_t))
            for key in CANONICAL_SIGNAL_KEYS:
                values = signals.get(key)
                if values is None:
                    raise KeyError(f'segment signal "{key}" is missing.')
                signals_out[key].append(float(values[index]))

    if len(t_out) < 2:
        raise ValueError("concatenated result must contain at least two time points.")

    meta_out = dict(base_meta or {})
    if not meta_out:
        meta_out.update(dict(segment_results[0].get("meta", {})))
    return {
        "meta": meta_out,
        "t": t_out,
        "signals": signals_out,
    }


def latest_observation(result: Mapping[str, Any]) -> Dict[str, float]:
    t_values = result.get("t", [])
    if not t_values:
        return {}
    signals = result.get("signals", {})
    if not isinstance(signals, Mapping):
        return {}
    index = len(t_values) - 1
    return {key: float(signals[key][index]) for key in CANONICAL_SIGNAL_KEYS}


def estimate_terminal_rocof(
    result: Mapping[str, Any],
    *,
    min_dt: float = 1e-6,
) -> float | None:
    min_delta = _required_positive_finite_float(min_dt, "min_dt")
    t_values = [float(value) for value in result.get("t", [])]
    signals = result.get("signals", {})
    if len(t_values) < 2 or not isinstance(signals, Mapping):
        return None
    freq_values = [float(value) for value in signals.get("freq", [])]
    if len(freq_values) != len(t_values):
        return None

    latest_t = t_values[-1]
    latest_f = freq_values[-1]
    for index in range(len(t_values) - 2, -1, -1):
        dt = latest_t - t_values[index]
        if dt >= min_delta:
            return float((latest_f - freq_values[index]) / dt)
    return None


def format_action_row(
    *,
    case_id: str,
    segment: SegmentWindow,
    observed: Mapping[str, Any],
    estimated_rocof: float | None,
    J_old: float,
    D_old: float,
    J_new: float,
    D_new: float,
    controller_type: str,
    reason: str,
    state_mode: str,
    status: str,
    error_message: str,
) -> Dict[str, Any]:
    row = {column: "" for column in ACTION_LOG_COLUMNS}
    row.update(
        {
            "case_id": case_id,
            "segment_index": segment.segment_index,
            "t_start": segment.t_start,
            "t_end": segment.t_end,
            "observed_freq": observed.get("freq", ""),
            "observed_voltage": observed.get("voltage", ""),
            "observed_P": observed.get("P", ""),
            "observed_Q": observed.get("Q", ""),
            "estimated_rocof": "" if estimated_rocof is None else estimated_rocof,
            "J_old": J_old,
            "D_old": D_old,
            "J_new": J_new,
            "D_new": D_new,
            "controller_type": controller_type,
            "reason": reason,
            "state_mode": state_mode,
            "status": status,
            "error_message": error_message,
        }
    )
    return {column: row.get(column, "") for column in ACTION_LOG_COLUMNS}


def format_success_comparison_row(
    *,
    SCR: float,
    disturbance_mag: float,
    controller_type: str,
    segment_duration: float,
    initial_J: float,
    initial_D: float,
    metrics: Mapping[str, Any],
    raw_json_path: Path,
    action_log_path: Path,
) -> Dict[str, Any]:
    row = _base_comparison_row(
        SCR=SCR,
        disturbance_mag=disturbance_mag,
        controller_type=controller_type,
        segment_duration=segment_duration,
        initial_J=initial_J,
        initial_D=initial_D,
        raw_json_path=raw_json_path,
        action_log_path=action_log_path,
    )
    for column in (
        "rocof_abs_max",
        "nadir",
        "freq_peak",
        "settling_time_freq",
        "settling_time_voltage",
        "max_voltage_dev",
        "steady_state_error_freq",
        "steady_state_error_voltage",
    ):
        row[column] = metrics[column]
    row["status"] = "success"
    row["error_message"] = ""
    return {column: row.get(column, "") for column in COMPARISON_COLUMNS}


def format_failed_comparison_row(
    *,
    SCR: float,
    disturbance_mag: float,
    controller_type: str,
    segment_duration: float,
    initial_J: float,
    initial_D: float,
    raw_json_path: Path,
    action_log_path: Path,
    error_message: str,
) -> Dict[str, Any]:
    row = _base_comparison_row(
        SCR=SCR,
        disturbance_mag=disturbance_mag,
        controller_type=controller_type,
        segment_duration=segment_duration,
        initial_J=initial_J,
        initial_D=initial_D,
        raw_json_path=raw_json_path,
        action_log_path=action_log_path,
    )
    row["status"] = "failed"
    row["error_message"] = error_message
    return {column: row.get(column, "") for column in COMPARISON_COLUMNS}


def write_action_log_csv(path: Path | str, rows: Sequence[Mapping[str, Any]]) -> None:
    _write_csv(Path(path), ACTION_LOG_COLUMNS, rows)


def write_comparison_csv(path: Path | str, rows: Sequence[Mapping[str, Any]]) -> None:
    _write_csv(Path(path), COMPARISON_COLUMNS, rows)


def default_raw_output_path(
    *,
    controller_type: str,
    SCR: float,
    disturbance_mag: float,
    segment_duration: float,
) -> Path:
    filename = (
        "closed_loop_"
        f"{_normalize_controller_type(controller_type)}"
        f"__SCR_{_format_id_value(SCR)}"
        f"__dmag_{_format_id_value(disturbance_mag)}"
        f"__seg_{_format_id_value(segment_duration)}.json"
    )
    return PROJECT_DIR / "results" / "raw" / filename


def make_closed_loop_case_id(
    *,
    controller_type: str,
    SCR: float,
    disturbance_mag: float,
    segment_duration: float,
    sim_time: float,
) -> str:
    return (
        f"closed_loop_{_normalize_controller_type(controller_type)}"
        f"__SCR_{_format_id_value(SCR)}"
        f"__dmag_{_format_id_value(disturbance_mag)}"
        f"__seg_{_format_id_value(segment_duration)}"
        f"__sim_{_format_id_value(sim_time)}"
    )


def segment_to_dict(segment: SegmentWindow) -> Dict[str, float | int]:
    return {
        "segment_index": segment.segment_index,
        "t_start": segment.t_start,
        "t_end": segment.t_end,
        "duration": segment.duration,
    }


def _closed_loop_meta(
    *,
    case_id: str,
    controller_type: str,
    SCR: float,
    disturbance_mag: float,
    disturbance_time: float,
    sim_time: float,
    segment_duration: float,
    initial_J: float,
    initial_D: float,
    final_J: float,
    final_D: float,
    max_step: float | None = None,
) -> Dict[str, Any]:
    xg = compute_xg_from_scr(SCR)
    return {
        "case_id": case_id,
        "J": initial_J,
        "D": initial_D,
        "J_initial": initial_J,
        "D_initial": initial_D,
        "J_final": final_J,
        "D_final": final_D,
        "SCR": SCR,
        "Xg": xg,
        "grid_strength_source": "SCR",
        "scr_mapping_assumption": SCR_MAPPING_ASSUMPTION,
        "Xf": 0.15,
        "P_ref": 0.20,
        "E0": 1.0,
        "Vg": 1.0,
        "disturbance_mag": disturbance_mag,
        "disturbance_time": disturbance_time,
        "sim_time": sim_time,
        "delta0": math.asin(0.20 * (0.15 + xg)),
        "model": "phase2_min_vsm",
        "controller_type": controller_type,
        "closed_loop_mode": "piecewise_segmented",
        "closed_loop_state_mode": SIMULINK_FINAL_STATE_MODE,
        "segment_duration": segment_duration,
        "action_count": 0,
        "max_step": max_step,
    }


def _ensure_segment_meta(result: Dict[str, Any], segment: SegmentWindow) -> None:
    meta = result.setdefault("meta", {})
    meta.setdefault("segment_index", segment.segment_index)
    meta.setdefault("segment_start_time", segment.t_start)
    meta.setdefault("segment_end_time", segment.t_end)
    meta.setdefault("segment_duration", segment.duration)
    meta.setdefault("state_mode", SIMULINK_FINAL_STATE_MODE)
    meta.setdefault("time_axis", "local_segment")


def _inherit_actual_segment_meta(
    base_meta: Dict[str, Any],
    segment_meta: Mapping[str, Any],
) -> None:
    for key in ("Xg", "Xf", "P_ref", "E0", "Vg", "delta0", "model"):
        value = segment_meta.get(key)
        if value is not None:
            base_meta[key] = value


def _base_comparison_row(
    *,
    SCR: float,
    disturbance_mag: float,
    controller_type: str,
    segment_duration: float,
    initial_J: float,
    initial_D: float,
    raw_json_path: Path,
    action_log_path: Path,
) -> Dict[str, Any]:
    row = {column: "" for column in COMPARISON_COLUMNS}
    row.update(
        {
            "SCR": SCR,
            "disturbance_mag": disturbance_mag,
            "controller_type": controller_type,
            "segment_duration": segment_duration,
            "J_initial": initial_J,
            "D_initial": initial_D,
            "raw_json_path": str(raw_json_path),
            "action_log_path": str(action_log_path),
        }
    )
    return row


def _write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in fieldnames})


def _normalize_controller_type(controller_type: str) -> str:
    normalized = str(controller_type).strip().lower()
    if normalized not in SUPPORTED_CONTROLLER_TYPES:
        raise ValueError(
            "controller_type must be one of: "
            + ", ".join(SUPPORTED_CONTROLLER_TYPES)
        )
    return normalized


def _required_finite_float(value: Any, name: str) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite numeric scalar.")
    try:
        number = float(str(value).strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite numeric scalar.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite.")
    return number


def _required_positive_finite_float(value: Any, name: str) -> float:
    number = _required_finite_float(value, name)
    if number <= 0.0:
        raise ValueError(f"{name} must be > 0.")
    return number


def _required_nonnegative_finite_float(value: Any, name: str) -> float:
    number = _required_finite_float(value, name)
    if number < 0.0:
        raise ValueError(f"{name} must be >= 0.")
    return number


def _format_id_value(value: float) -> str:
    return f"{float(value):.4f}".replace("-", "m").replace(".", "p")


def _matlab_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return "".join(_matlab_text(item) for item in value).strip()
    return str(value).strip()


__all__ = [
    "ACTION_LOG_COLUMNS",
    "COMPARISON_COLUMNS",
    "DEFAULT_ACTION_LOG_CSV",
    "DEFAULT_COMPARISON_CSV",
    "FixedVSMPolicy",
    "MatlabSegmentRunner",
    "SIMULINK_FINAL_STATE_MODE",
    "SegmentDisturbanceParams",
    "SegmentWindow",
    "build_controller",
    "concatenate_segment_results",
    "default_raw_output_path",
    "estimate_terminal_rocof",
    "format_action_row",
    "format_failed_comparison_row",
    "format_success_comparison_row",
    "generate_segment_schedule",
    "latest_observation",
    "make_closed_loop_case_id",
    "map_global_disturbance_to_segment",
    "matlab_extracted_to_dict",
    "recommend_controller_action",
    "python_safe_segment_outputs_to_dict",
    "run_piecewise_closed_loop",
    "segment_to_dict",
    "write_action_log_csv",
    "write_comparison_csv",
]
