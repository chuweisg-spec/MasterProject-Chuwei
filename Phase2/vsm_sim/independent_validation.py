"""Step 18 independent validation on withheld operating points.

This module is deliberately orchestration-only. It reuses the existing
piecewise closed-loop runner, existing policy classes, and existing metrics.
It does not retrain models, rescore validation cases into best parameters, or
write to the Step 11/16/17 result tables.
"""

from __future__ import annotations

import csv
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .ai_policy import DEFAULT_AI_MODEL_JSON, AIScoreSurrogatePolicy
from .api import compute_xg_from_scr, load_result_json, save_result_json
from .closed_loop import (
    FixedVSMPolicy,
    SIMULINK_FINAL_STATE_MODE,
    run_piecewise_closed_loop,
)
from .closed_loop_policy_refinement import DEFAULT_CLOSED_LOOP_GAIN_SCHEDULE_CSV
from .metrics import compute_metrics
from .policy import DEFAULT_BEST_PARAMS_CSV, GainScheduledVSMPolicy


PROJECT_DIR = Path(__file__).resolve().parents[1]
SUMMARY_DIR = PROJECT_DIR / "results" / "summary"
FIGURES_DIR = PROJECT_DIR / "results" / "figures"

DEFAULT_VALIDATION_SCR_LIST = (2.5, 4.0, 7.5)
DEFAULT_VALIDATION_DISTURBANCE_MAG_LIST = (0.035, 0.075)
DEFAULT_VALIDATION_SEGMENT_DURATION_LIST = (0.5,)
DEFAULT_VALIDATION_CONTROLLER_LIST = ("fixed", "one_shot_gain_scheduled")
DEFAULT_DISTURBANCE_TIME = 1.0
DEFAULT_SIM_TIME = 5.0
DEFAULT_INITIAL_J = 0.10
DEFAULT_INITIAL_D = 2.0
DEFAULT_MAX_STEP = 0.01

ORIGINAL_TRAINING_SCR_LIST = (2.0, 3.0, 5.0, 10.0)
ORIGINAL_TRAINING_DISTURBANCE_MAG_LIST = (0.02, 0.05, 0.10)
WITHHELD_TOLERANCE = 1e-12

DEFAULT_RAW_DIR = PROJECT_DIR / "results" / "raw" / "independent_validation"
DEFAULT_SUMMARY_CSV = SUMMARY_DIR / "independent_validation_summary.csv"
DEFAULT_ACTION_LOG_CSV = SUMMARY_DIR / "independent_validation_action_log.csv"
DEFAULT_POLICY_COMPARISON_CSV = (
    SUMMARY_DIR / "independent_validation_policy_comparison.csv"
)
DEFAULT_INTEGRITY_CSV = SUMMARY_DIR / "independent_validation_integrity_table.csv"
DEFAULT_KEY_FINDINGS_MD = SUMMARY_DIR / "independent_validation_key_findings.md"

SUPPORTED_VALIDATION_CONTROLLERS = (
    "fixed",
    "one_shot_gain_scheduled",
    "ai",
    "closed_loop_derived_schedule",
)

CONTROLLER_ALIASES = {
    "gain_scheduled": "one_shot_gain_scheduled",
    "one_shot": "one_shot_gain_scheduled",
    "closed_loop_gain_scheduled": "closed_loop_derived_schedule",
}

SUMMARY_COLUMNS = (
    "case_id",
    "controller_type",
    "SCR",
    "Xg",
    "disturbance_mag",
    "disturbance_time",
    "sim_time",
    "segment_duration",
    "initial_J",
    "initial_D",
    "final_J",
    "final_D",
    "action_count",
    "closed_loop_mode",
    "closed_loop_state_mode",
    "rocof_abs_max",
    "rocof_max",
    "rocof_min",
    "nadir",
    "nadir_deviation",
    "freq_peak",
    "settling_time_freq",
    "settling_time_voltage",
    "max_voltage_dev",
    "steady_state_error_freq",
    "steady_state_error_voltage",
    "raw_json_path",
    "per_case_action_log_path",
    "status",
    "error_message",
)

ACTION_LOG_COLUMNS = (
    "case_id",
    "controller_type",
    "SCR",
    "disturbance_mag",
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
    "reason",
    "state_mode",
    "status",
    "error_message",
)

POLICY_COMPARISON_COLUMNS = (
    "case_id",
    "baseline_case_id",
    "controller_type",
    "baseline_controller_type",
    "SCR",
    "disturbance_mag",
    "segment_duration",
    "rocof_abs_max",
    "fixed_rocof_abs_max",
    "delta_rocof_abs_max_vs_fixed",
    "rocof_abs_max_vs_fixed",
    "nadir_deviation",
    "fixed_nadir_deviation",
    "delta_nadir_deviation_vs_fixed",
    "nadir_deviation_vs_fixed",
    "settling_time_freq",
    "fixed_settling_time_freq",
    "delta_settling_time_freq_vs_fixed",
    "settling_time_freq_vs_fixed",
    "max_voltage_dev",
    "fixed_max_voltage_dev",
    "delta_max_voltage_dev_vs_fixed",
    "max_voltage_dev_vs_fixed",
    "status",
    "error_message",
)

INTEGRITY_COLUMNS = (
    "summary_rows",
    "success_rows",
    "action_rows",
    "expected_action_rows",
    "per_case_action_logs",
    "expected_per_case_action_logs",
    "integrity_status",
    "integrity_message",
)

COMPARISON_METRICS = (
    "rocof_abs_max",
    "nadir_deviation",
    "settling_time_freq",
    "max_voltage_dev",
)


@dataclass(frozen=True)
class SkippedController:
    controller_type: str
    reason: str


@dataclass(frozen=True)
class ControllerResolution:
    controllers: Tuple[str, ...]
    skipped: Tuple[SkippedController, ...]


@dataclass(frozen=True)
class IndependentValidationCase:
    controller_type: str
    SCR: float
    disturbance_mag: float
    segment_duration: float
    disturbance_time: float = DEFAULT_DISTURBANCE_TIME
    sim_time: float = DEFAULT_SIM_TIME
    initial_J: float = DEFAULT_INITIAL_J
    initial_D: float = DEFAULT_INITIAL_D
    max_step: float | None = DEFAULT_MAX_STEP

    @property
    def Xg(self) -> float:
        return compute_xg_from_scr(self.SCR)

    @property
    def case_id(self) -> str:
        return make_independent_validation_case_id(
            controller_type=self.controller_type,
            SCR=self.SCR,
            disturbance_mag=self.disturbance_mag,
            segment_duration=self.segment_duration,
            sim_time=self.sim_time,
        )

    def run_kwargs(self) -> Dict[str, Any]:
        return {
            "controller_type": self.controller_type,
            "SCR": self.SCR,
            "disturbance_mag": self.disturbance_mag,
            "disturbance_time": self.disturbance_time,
            "sim_time": self.sim_time,
            "segment_duration": self.segment_duration,
            "initial_J": self.initial_J,
            "initial_D": self.initial_D,
            "max_step": self.max_step,
        }


@dataclass(frozen=True)
class IndependentValidationConfig:
    SCR_list: Sequence[float] = DEFAULT_VALIDATION_SCR_LIST
    disturbance_mag_list: Sequence[float] = DEFAULT_VALIDATION_DISTURBANCE_MAG_LIST
    controller_list: Sequence[str] = DEFAULT_VALIDATION_CONTROLLER_LIST
    segment_duration_list: Sequence[float] = DEFAULT_VALIDATION_SEGMENT_DURATION_LIST
    disturbance_time: float = DEFAULT_DISTURBANCE_TIME
    sim_time: float = DEFAULT_SIM_TIME
    initial_J: float = DEFAULT_INITIAL_J
    initial_D: float = DEFAULT_INITIAL_D
    max_step: float | None = DEFAULT_MAX_STEP
    best_csv: Path | str = DEFAULT_BEST_PARAMS_CSV
    ai_model_json: Path | str = DEFAULT_AI_MODEL_JSON
    closed_loop_derived_csv: Path | str = DEFAULT_CLOSED_LOOP_GAIN_SCHEDULE_CSV
    raw_dir: Path | str = DEFAULT_RAW_DIR
    summary_csv: Path | str = DEFAULT_SUMMARY_CSV
    action_log_csv: Path | str = DEFAULT_ACTION_LOG_CSV
    limit: int | None = None
    resume: bool = False
    dry_run: bool = False
    include_ai: bool = False
    include_closed_loop_derived: bool = False
    allow_original_grid_points: bool = False
    project_dir: Path | str = PROJECT_DIR


@dataclass(frozen=True)
class IndependentValidationPaths:
    raw_dir: Path
    summary_csv: Path
    action_log_csv: Path


@dataclass(frozen=True)
class IndependentValidationIntegrity:
    summary_rows: int
    success_rows: int
    action_rows: int
    expected_action_rows: int
    per_case_action_logs: int
    expected_per_case_action_logs: int
    integrity_status: str
    integrity_message: str

    def to_dict(self) -> Dict[str, Any]:
        return {column: getattr(self, column) for column in INTEGRITY_COLUMNS}


class FixedValidationPolicyAdapter:
    """Adapter used by tests and preflight checks for the fixed baseline."""

    controller_type = "fixed"

    def __init__(self, J: float = DEFAULT_INITIAL_J, D: float = DEFAULT_INITIAL_D) -> None:
        self.policy = FixedVSMPolicy(J=J, D=D)

    def recommend(self, SCR: Any, disturbance_mag: Any) -> Dict[str, Any]:
        return self.policy.recommend(SCR=SCR, disturbance_mag=disturbance_mag)


class OneShotGainScheduledValidationPolicyAdapter:
    """Adapter around the original one-shot gain schedule."""

    controller_type = "one_shot_gain_scheduled"

    def __init__(self, best_csv: Path | str = DEFAULT_BEST_PARAMS_CSV) -> None:
        self.best_csv = Path(best_csv)
        self.policy = GainScheduledVSMPolicy(best_csv=self.best_csv)

    def recommend(self, SCR: Any, disturbance_mag: Any) -> Dict[str, Any]:
        return self.policy.recommend(SCR=SCR, disturbance_mag=disturbance_mag)


class AIValidationPolicyAdapter:
    """Adapter around the saved score-surrogate policy; no training is done."""

    controller_type = "ai"

    def __init__(self, model_json: Path | str = DEFAULT_AI_MODEL_JSON) -> None:
        self.model_json = Path(model_json)
        self.policy = AIScoreSurrogatePolicy(model_json=self.model_json)

    def recommend(self, SCR: Any, disturbance_mag: Any) -> Dict[str, Any]:
        return self.policy.recommend(SCR=SCR, disturbance_mag=disturbance_mag)


class ClosedLoopDerivedScheduleValidationPolicyAdapter:
    """Adapter around an existing closed-loop-derived schedule CSV."""

    controller_type = "closed_loop_derived_schedule"

    def __init__(
        self,
        schedule_csv: Path | str = DEFAULT_CLOSED_LOOP_GAIN_SCHEDULE_CSV,
    ) -> None:
        self.schedule_csv = Path(schedule_csv)
        self.policy = GainScheduledVSMPolicy(best_csv=self.schedule_csv)

    def recommend(self, SCR: Any, disturbance_mag: Any) -> Dict[str, Any]:
        return self.policy.recommend(SCR=SCR, disturbance_mag=disturbance_mag)


def build_validation_policy_adapter(
    controller_type: str,
    *,
    initial_J: float = DEFAULT_INITIAL_J,
    initial_D: float = DEFAULT_INITIAL_D,
    best_csv: Path | str = DEFAULT_BEST_PARAMS_CSV,
    ai_model_json: Path | str = DEFAULT_AI_MODEL_JSON,
    closed_loop_derived_csv: Path | str = DEFAULT_CLOSED_LOOP_GAIN_SCHEDULE_CSV,
) -> Any:
    controller = normalize_validation_controller_type(controller_type)
    if controller == "fixed":
        return FixedValidationPolicyAdapter(J=initial_J, D=initial_D)
    if controller == "one_shot_gain_scheduled":
        return OneShotGainScheduledValidationPolicyAdapter(best_csv=best_csv)
    if controller == "ai":
        return AIValidationPolicyAdapter(model_json=ai_model_json)
    if not Path(closed_loop_derived_csv).is_file():
        raise FileNotFoundError(
            "Closed-loop-derived schedule CSV is missing: "
            f"{closed_loop_derived_csv}"
        )
    return ClosedLoopDerivedScheduleValidationPolicyAdapter(
        schedule_csv=closed_loop_derived_csv,
    )


def normalize_validation_controller_type(controller_type: str) -> str:
    normalized = str(controller_type).strip().lower()
    normalized = CONTROLLER_ALIASES.get(normalized, normalized)
    if normalized not in SUPPORTED_VALIDATION_CONTROLLERS:
        raise ValueError(
            "controller_type must be one of: "
            + ", ".join(SUPPORTED_VALIDATION_CONTROLLERS)
        )
    return normalized


def _split_controller_tokens(values: Sequence[object]) -> List[str]:
    tokens: List[str] = []
    for value in values:
        for part in str(value).split(","):
            clean = part.strip()
            if clean:
                tokens.append(clean)
    return tokens


def resolve_validation_controllers(
    controller_list: Sequence[str] | None = None,
    *,
    include_ai: bool = False,
    include_closed_loop_derived: bool = False,
    ai_model_json: Path | str = DEFAULT_AI_MODEL_JSON,
    closed_loop_derived_csv: Path | str = DEFAULT_CLOSED_LOOP_GAIN_SCHEDULE_CSV,
) -> ControllerResolution:
    requested = _split_controller_tokens(
        list(controller_list or DEFAULT_VALIDATION_CONTROLLER_LIST)
    )
    normalized_requested: List[str] = []
    skipped: List[SkippedController] = []

    for controller in requested:
        normalized = normalize_validation_controller_type(controller)
        if normalized in normalized_requested:
            continue
        normalized_requested.append(normalized)

    if include_ai and "ai" not in normalized_requested:
        normalized_requested.append("ai")
    if include_closed_loop_derived and "closed_loop_derived_schedule" not in normalized_requested:
        normalized_requested.append("closed_loop_derived_schedule")

    controllers: List[str] = []
    for controller in normalized_requested:
        if controller == "ai":
            if not include_ai:
                skipped.append(
                    SkippedController(
                        controller,
                        "AI controller requires --include-ai; no retraining is allowed.",
                    )
                )
                continue
            if not Path(ai_model_json).is_file():
                skipped.append(
                    SkippedController(
                        controller,
                        f"AI model JSON is missing: {ai_model_json}",
                    )
                )
                continue
        if controller == "closed_loop_derived_schedule":
            if not include_closed_loop_derived:
                skipped.append(
                    SkippedController(
                        controller,
                        "Closed-loop-derived schedule requires "
                        "--include-closed-loop-derived.",
                    )
                )
                continue
            if not Path(closed_loop_derived_csv).is_file():
                skipped.append(
                    SkippedController(
                        controller,
                        "Closed-loop-derived schedule CSV is missing: "
                        f"{closed_loop_derived_csv}",
                    )
                )
                continue
        controllers.append(controller)

    return ControllerResolution(
        controllers=tuple(controllers),
        skipped=tuple(skipped),
    )


def parse_validation_controller_types(
    controller_list: Sequence[str] | None = None,
    *,
    include_ai: bool = False,
    include_closed_loop_derived: bool = False,
    ai_model_json: Path | str = DEFAULT_AI_MODEL_JSON,
    closed_loop_derived_csv: Path | str = DEFAULT_CLOSED_LOOP_GAIN_SCHEDULE_CSV,
) -> Tuple[str, ...]:
    return resolve_validation_controllers(
        controller_list,
        include_ai=include_ai,
        include_closed_loop_derived=include_closed_loop_derived,
        ai_model_json=ai_model_json,
        closed_loop_derived_csv=closed_loop_derived_csv,
    ).controllers


def validate_withheld_grid(
    *,
    SCR_list: Sequence[float],
    disturbance_mag_list: Sequence[float],
    allow_original_grid_points: bool = False,
    original_scr_list: Sequence[float] = ORIGINAL_TRAINING_SCR_LIST,
    original_disturbance_mag_list: Sequence[float] = ORIGINAL_TRAINING_DISTURBANCE_MAG_LIST,
) -> None:
    if allow_original_grid_points:
        return

    leaking_scr = [
        float(value)
        for value in SCR_list
        if _matches_any(value, original_scr_list, tolerance=WITHHELD_TOLERANCE)
    ]
    leaking_dmag = [
        float(value)
        for value in disturbance_mag_list
        if _matches_any(
            value,
            original_disturbance_mag_list,
            tolerance=WITHHELD_TOLERANCE,
        )
    ]
    if leaking_scr or leaking_dmag:
        parts: List[str] = []
        if leaking_scr:
            parts.append("SCR values already used: " + ", ".join(map(str, leaking_scr)))
        if leaking_dmag:
            parts.append(
                "disturbance_mag values already used: "
                + ", ".join(map(str, leaking_dmag))
            )
        raise ValueError(
            "Step 18 validation grid must be withheld from original grids unless "
            "allow_original_grid_points=True. "
            + "; ".join(parts)
        )


def generate_validation_cases(
    *,
    SCR_list: Sequence[float] = DEFAULT_VALIDATION_SCR_LIST,
    disturbance_mag_list: Sequence[float] = DEFAULT_VALIDATION_DISTURBANCE_MAG_LIST,
    controller_list: Sequence[str] = DEFAULT_VALIDATION_CONTROLLER_LIST,
    segment_duration_list: Sequence[float] = DEFAULT_VALIDATION_SEGMENT_DURATION_LIST,
    disturbance_time: float = DEFAULT_DISTURBANCE_TIME,
    sim_time: float = DEFAULT_SIM_TIME,
    initial_J: float = DEFAULT_INITIAL_J,
    initial_D: float = DEFAULT_INITIAL_D,
    max_step: float | None = DEFAULT_MAX_STEP,
    include_ai: bool = False,
    include_closed_loop_derived: bool = False,
    ai_model_json: Path | str = DEFAULT_AI_MODEL_JSON,
    closed_loop_derived_csv: Path | str = DEFAULT_CLOSED_LOOP_GAIN_SCHEDULE_CSV,
    allow_original_grid_points: bool = False,
) -> List[IndependentValidationCase]:
    scr_values = [_positive_float(value, "SCR") for value in SCR_list]
    dmag_values = [_nonnegative_float(value, "disturbance_mag") for value in disturbance_mag_list]
    validate_withheld_grid(
        SCR_list=scr_values,
        disturbance_mag_list=dmag_values,
        allow_original_grid_points=allow_original_grid_points,
    )
    controllers = parse_validation_controller_types(
        controller_list,
        include_ai=include_ai,
        include_closed_loop_derived=include_closed_loop_derived,
        ai_model_json=ai_model_json,
        closed_loop_derived_csv=closed_loop_derived_csv,
    )
    max_step_value = None if max_step is None else _positive_float(max_step, "max_step")

    return [
        IndependentValidationCase(
            controller_type=controller,
            SCR=scr,
            disturbance_mag=dmag,
            segment_duration=_positive_float(segment_duration, "segment_duration"),
            disturbance_time=_nonnegative_float(
                disturbance_time,
                "disturbance_time",
            ),
            sim_time=_positive_float(sim_time, "sim_time"),
            initial_J=_positive_float(initial_J, "initial_J"),
            initial_D=_nonnegative_float(initial_D, "initial_D"),
            max_step=max_step_value,
        )
        for scr in scr_values
        for dmag in dmag_values
        for segment_duration in segment_duration_list
        for controller in controllers
    ]


def limit_validation_cases(
    cases: Iterable[IndependentValidationCase],
    limit: int | None,
) -> List[IndependentValidationCase]:
    case_list = list(cases)
    if limit is None:
        return case_list
    if limit < 0:
        raise ValueError("limit must be >= 0.")
    return case_list[:limit]


def validation_paths(config: IndependentValidationConfig) -> IndependentValidationPaths:
    return IndependentValidationPaths(
        raw_dir=Path(config.raw_dir),
        summary_csv=Path(config.summary_csv),
        action_log_csv=Path(config.action_log_csv),
    )


def planned_validation_cases(
    config: IndependentValidationConfig,
) -> List[IndependentValidationCase]:
    cases = generate_validation_cases(
        SCR_list=config.SCR_list,
        disturbance_mag_list=config.disturbance_mag_list,
        controller_list=config.controller_list,
        segment_duration_list=config.segment_duration_list,
        disturbance_time=config.disturbance_time,
        sim_time=config.sim_time,
        initial_J=config.initial_J,
        initial_D=config.initial_D,
        max_step=config.max_step,
        include_ai=config.include_ai,
        include_closed_loop_derived=config.include_closed_loop_derived,
        ai_model_json=config.ai_model_json,
        closed_loop_derived_csv=config.closed_loop_derived_csv,
        allow_original_grid_points=config.allow_original_grid_points,
    )
    return limit_validation_cases(cases, config.limit)


def default_validation_raw_json_path(
    case: IndependentValidationCase,
    raw_dir: Path | str = DEFAULT_RAW_DIR,
) -> Path:
    return Path(raw_dir) / f"{case.case_id}.json"


def default_validation_action_log_path(
    case: IndependentValidationCase,
    raw_dir: Path | str = DEFAULT_RAW_DIR,
) -> Path:
    return Path(raw_dir) / f"{case.case_id}__actions.csv"


def resolve_independent_validation_result_path(
    path_value: Any,
    *,
    project_dir: Path | str = PROJECT_DIR,
    raw_dir: Path | str = DEFAULT_RAW_DIR,
    must_exist: bool = True,
) -> Path:
    """Resolve Step 18 result paths written on another machine."""
    text = str(path_value or "").strip()
    if not text:
        raise FileNotFoundError("Independent validation result path is empty.")

    project_path = Path(project_dir)
    raw_path = Path(raw_dir)
    normalized = text.replace("\\", "/")
    candidates: List[Path] = []

    def add_candidate(candidate: Path) -> None:
        candidates.append(candidate)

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

    add_candidate(raw_path / _path_basename(text))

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
            "Independent validation result path could not be resolved: "
            f"{text}. Checked: {searched}"
        )
    return unique_candidates[-1]


def plan_independent_validation(config: IndependentValidationConfig) -> Dict[str, Any]:
    paths = validation_paths(config)
    resolution = resolve_validation_controllers(
        config.controller_list,
        include_ai=config.include_ai,
        include_closed_loop_derived=config.include_closed_loop_derived,
        ai_model_json=config.ai_model_json,
        closed_loop_derived_csv=config.closed_loop_derived_csv,
    )
    cases = planned_validation_cases(config)
    return {
        "status": "dry_run",
        "case_count": len(cases),
        "controllers": list(resolution.controllers),
        "skipped_controllers": [
            {"controller_type": item.controller_type, "reason": item.reason}
            for item in resolution.skipped
        ],
        "cases": [
            {
                "case_id": case.case_id,
                "controller_type": case.controller_type,
                "SCR": case.SCR,
                "Xg": case.Xg,
                "disturbance_mag": case.disturbance_mag,
                "disturbance_time": case.disturbance_time,
                "sim_time": case.sim_time,
                "segment_duration": case.segment_duration,
                "initial_J": case.initial_J,
                "initial_D": case.initial_D,
                "max_step": case.max_step,
                "raw_json_path": str(default_validation_raw_json_path(case, paths.raw_dir)),
            }
            for case in cases
        ],
        "raw_dir": str(paths.raw_dir),
        "summary_csv": str(paths.summary_csv),
        "action_log_csv": str(paths.action_log_csv),
        "anti_leakage": anti_leakage_statement(),
    }


def run_independent_validation(
    config: IndependentValidationConfig,
    *,
    piecewise_runner: Callable[..., Mapping[str, Any]] = run_piecewise_closed_loop,
) -> Dict[str, Any]:
    """Run Step 18 validation, isolating failures to individual cases."""
    paths = validation_paths(config)
    resolution = resolve_validation_controllers(
        config.controller_list,
        include_ai=config.include_ai,
        include_closed_loop_derived=config.include_closed_loop_derived,
        ai_model_json=config.ai_model_json,
        closed_loop_derived_csv=config.closed_loop_derived_csv,
    )
    cases = planned_validation_cases(config)

    if config.dry_run:
        return plan_independent_validation(config)

    paths.raw_dir.mkdir(parents=True, exist_ok=True)
    paths.summary_csv.parent.mkdir(parents=True, exist_ok=True)
    paths.action_log_csv.parent.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict[str, Any]] = []
    action_rows: List[Dict[str, Any]] = []

    with paths.summary_csv.open("w", newline="", encoding="utf-8") as summary_file:
        summary_writer = csv.DictWriter(
            summary_file,
            fieldnames=list(SUMMARY_COLUMNS),
            extrasaction="ignore",
        )
        summary_writer.writeheader()

        with paths.action_log_csv.open("w", newline="", encoding="utf-8") as action_file:
            action_writer = csv.DictWriter(
                action_file,
                fieldnames=list(ACTION_LOG_COLUMNS),
                extrasaction="ignore",
            )
            action_writer.writeheader()

            for case in cases:
                raw_json_path = default_validation_raw_json_path(case, paths.raw_dir)
                per_case_action_log_path = default_validation_action_log_path(
                    case,
                    paths.raw_dir,
                )
                if config.resume and raw_json_path.exists():
                    outcome = _resume_validation_case(
                        case=case,
                        raw_json_path=raw_json_path,
                        per_case_action_log_path=per_case_action_log_path,
                    )
                else:
                    outcome = _run_validation_case(
                        case=case,
                        raw_json_path=raw_json_path,
                        per_case_action_log_path=per_case_action_log_path,
                        config=config,
                        piecewise_runner=piecewise_runner,
                    )

                for action_row in outcome.action_rows:
                    ordered_action = _ordered_action_row(action_row)
                    action_writer.writerow(ordered_action)
                    action_rows.append(ordered_action)
                action_file.flush()

                summary_writer.writerow(_ordered_summary_row(outcome.summary_row))
                summary_file.flush()
                summary_rows.append(outcome.summary_row)

    integrity = compute_integrity_table(
        summary_rows=summary_rows,
        action_rows=action_rows,
    )
    failed_count = sum(1 for row in summary_rows if _status(row) != "success")
    if failed_count:
        status = "completed_with_failures"
    elif integrity.integrity_status != "pass":
        status = "completed_with_integrity_gaps"
    else:
        status = "success"

    return {
        "status": status,
        "case_count": len(cases),
        "controllers": list(resolution.controllers),
        "skipped_controllers": [
            {"controller_type": item.controller_type, "reason": item.reason}
            for item in resolution.skipped
        ],
        "summary_rows": summary_rows,
        "action_rows": action_rows,
        "integrity_report": integrity.to_dict(),
        "failed_count": failed_count,
        "summary_csv": str(paths.summary_csv),
        "action_log_csv": str(paths.action_log_csv),
        "raw_dir": str(paths.raw_dir),
    }


@dataclass(frozen=True)
class _ValidationCaseOutcome:
    summary_row: Dict[str, Any]
    action_rows: List[Dict[str, Any]]


def _run_validation_case(
    *,
    case: IndependentValidationCase,
    raw_json_path: Path,
    per_case_action_log_path: Path,
    config: IndependentValidationConfig,
    piecewise_runner: Callable[..., Mapping[str, Any]],
) -> _ValidationCaseOutcome:
    try:
        with tempfile.TemporaryDirectory(prefix="independent_validation_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            outcome = dict(
                piecewise_runner(
                    **case.run_kwargs(),
                    best_csv=_best_csv_for_case(case, config),
                    ai_model_json=config.ai_model_json,
                    raw_output=raw_json_path,
                    action_log_csv=tmp_path / "case_action_log.csv",
                    comparison_csv=tmp_path / "case_comparison.csv",
                    dry_run=False,
                    project_dir=config.project_dir,
                )
            )
    except Exception as exc:
        write_action_log_csv(per_case_action_log_path, [])
        return _ValidationCaseOutcome(
            summary_row=format_failed_summary_row(
                case=case,
                raw_json_path=raw_json_path,
                per_case_action_log_path=per_case_action_log_path,
                error_message=str(exc),
            ),
            action_rows=[],
        )

    converted_actions = [
        format_validation_action_row(
            action_row=row,
            case=case,
            case_id=case.case_id,
        )
        for row in list(outcome.get("action_rows", []))
    ]
    write_action_log_csv(per_case_action_log_path, converted_actions)

    if outcome.get("status") != "success":
        return _ValidationCaseOutcome(
            summary_row=format_failed_summary_row(
                case=case,
                raw_json_path=raw_json_path,
                per_case_action_log_path=per_case_action_log_path,
                error_message=str(outcome.get("error_message", "")),
                action_count=len(converted_actions),
            ),
            action_rows=converted_actions,
        )

    result = outcome.get("result")
    if not isinstance(result, Mapping):
        return _ValidationCaseOutcome(
            summary_row=format_failed_summary_row(
                case=case,
                raw_json_path=raw_json_path,
                per_case_action_log_path=per_case_action_log_path,
                error_message="Piecewise runner returned success without a result mapping.",
                action_count=len(converted_actions),
            ),
            action_rows=converted_actions,
        )

    result_dict = dict(result)
    meta = dict(result_dict.get("meta", {}))
    meta["case_id"] = case.case_id
    meta["controller_type"] = case.controller_type
    meta["validation_role"] = "withheld_point_independent_validation"
    meta["anti_leakage"] = anti_leakage_statement()
    meta["action_count"] = len(converted_actions)
    result_dict["meta"] = meta
    save_result_json(result_dict, str(raw_json_path))

    try:
        metrics = dict(outcome.get("metrics", {})) or compute_metrics(result_dict)
        row = format_success_summary_row(
            case=case,
            result=result_dict,
            metrics=metrics,
            raw_json_path=raw_json_path,
            per_case_action_log_path=per_case_action_log_path,
            action_count=len(converted_actions),
        )
    except Exception as exc:
        row = format_failed_summary_row(
            case=case,
            raw_json_path=raw_json_path,
            per_case_action_log_path=per_case_action_log_path,
            error_message=str(exc),
            action_count=len(converted_actions),
        )

    return _ValidationCaseOutcome(summary_row=row, action_rows=converted_actions)


def _resume_validation_case(
    *,
    case: IndependentValidationCase,
    raw_json_path: Path,
    per_case_action_log_path: Path,
) -> _ValidationCaseOutcome:
    try:
        result = load_result_json(str(raw_json_path))
        metrics = compute_metrics(result)
        action_count = _optional_int(result.get("meta", {}).get("action_count"))
        action_rows: List[Dict[str, Any]] = []
        if per_case_action_log_path.exists():
            action_rows = read_action_log_csv(per_case_action_log_path)

        summary_row = format_success_summary_row(
            case=case,
            result=result,
            metrics=metrics,
            raw_json_path=raw_json_path,
            per_case_action_log_path=per_case_action_log_path,
            action_count=action_count,
        )
        return _ValidationCaseOutcome(summary_row=summary_row, action_rows=action_rows)
    except Exception as exc:
        return _ValidationCaseOutcome(
            summary_row=format_failed_summary_row(
                case=case,
                raw_json_path=raw_json_path,
                per_case_action_log_path=per_case_action_log_path,
                error_message=f"Resume raw JSON exists but could not be used: {exc}",
            ),
            action_rows=[],
        )


def _best_csv_for_case(
    case: IndependentValidationCase,
    config: IndependentValidationConfig,
) -> Path | str:
    if case.controller_type == "closed_loop_derived_schedule":
        return config.closed_loop_derived_csv
    return config.best_csv


def format_validation_action_row(
    *,
    action_row: Mapping[str, Any],
    case: IndependentValidationCase,
    case_id: str,
) -> Dict[str, Any]:
    row = {column: "" for column in ACTION_LOG_COLUMNS}
    row.update(
        {
            "case_id": case_id,
            "controller_type": case.controller_type,
            "SCR": case.SCR,
            "disturbance_mag": case.disturbance_mag,
            "segment_index": action_row.get("segment_index", ""),
            "t_start": action_row.get("t_start", ""),
            "t_end": action_row.get("t_end", ""),
            "observed_freq": action_row.get("observed_freq", ""),
            "observed_voltage": action_row.get("observed_voltage", ""),
            "observed_P": action_row.get("observed_P", ""),
            "observed_Q": action_row.get("observed_Q", ""),
            "estimated_rocof": action_row.get("estimated_rocof", ""),
            "J_old": action_row.get("J_old", ""),
            "D_old": action_row.get("D_old", ""),
            "J_new": action_row.get("J_new", ""),
            "D_new": action_row.get("D_new", ""),
            "reason": action_row.get("reason", ""),
            "state_mode": action_row.get("state_mode", ""),
            "status": action_row.get("status", ""),
            "error_message": action_row.get("error_message", ""),
        }
    )
    return _ordered_action_row(row)


def format_success_summary_row(
    *,
    case: IndependentValidationCase,
    result: Mapping[str, Any],
    metrics: Mapping[str, Any],
    raw_json_path: Path,
    per_case_action_log_path: Path,
    action_count: int | None = None,
) -> Dict[str, Any]:
    meta = result.get("meta", {})
    if not isinstance(meta, Mapping):
        meta = {}
    row = _base_summary_row(
        case=case,
        raw_json_path=raw_json_path,
        per_case_action_log_path=per_case_action_log_path,
        meta=meta,
    )
    row["final_J"] = _value_or_default(
        _first_present(meta, ("J_final", "final_J")),
        case.initial_J,
    )
    row["final_D"] = _value_or_default(
        _first_present(meta, ("D_final", "final_D")),
        case.initial_D,
    )
    row["action_count"] = _value_or_default(
        action_count,
        _value_or_default(meta.get("action_count"), ""),
    )
    row["closed_loop_mode"] = _value_or_default(
        meta.get("closed_loop_mode"),
        "piecewise_segmented",
    )
    row["closed_loop_state_mode"] = _value_or_default(
        meta.get("closed_loop_state_mode"),
        SIMULINK_FINAL_STATE_MODE,
    )
    for column in (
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
    ):
        row[column] = metrics[column]
    row["nadir_deviation"] = abs(50.0 - float(metrics["nadir"]))
    row["status"] = "success"
    row["error_message"] = ""
    return _ordered_summary_row(row)


def format_failed_summary_row(
    *,
    case: IndependentValidationCase,
    raw_json_path: Path,
    per_case_action_log_path: Path,
    error_message: str,
    action_count: int = 0,
) -> Dict[str, Any]:
    row = _base_summary_row(
        case=case,
        raw_json_path=raw_json_path,
        per_case_action_log_path=per_case_action_log_path,
    )
    row["final_J"] = case.initial_J
    row["final_D"] = case.initial_D
    row["action_count"] = action_count
    row["closed_loop_mode"] = "piecewise_segmented"
    row["closed_loop_state_mode"] = SIMULINK_FINAL_STATE_MODE
    row["status"] = "failed"
    row["error_message"] = str(error_message)
    return _ordered_summary_row(row)


def _base_summary_row(
    *,
    case: IndependentValidationCase,
    raw_json_path: Path,
    per_case_action_log_path: Path,
    meta: Mapping[str, Any] | None = None,
) -> Dict[str, Any]:
    meta = meta or {}
    row = {column: "" for column in SUMMARY_COLUMNS}
    row.update(
        {
            "case_id": case.case_id,
            "controller_type": case.controller_type,
            "SCR": _value_or_default(meta.get("SCR"), case.SCR),
            "Xg": _value_or_default(meta.get("Xg"), case.Xg),
            "disturbance_mag": _value_or_default(
                meta.get("disturbance_mag"),
                case.disturbance_mag,
            ),
            "disturbance_time": _value_or_default(
                meta.get("disturbance_time"),
                case.disturbance_time,
            ),
            "sim_time": _value_or_default(meta.get("sim_time"), case.sim_time),
            "segment_duration": _value_or_default(
                meta.get("segment_duration"),
                case.segment_duration,
            ),
            "initial_J": _value_or_default(
                _first_present(meta, ("J_initial", "initial_J", "J")),
                case.initial_J,
            ),
            "initial_D": _value_or_default(
                _first_present(meta, ("D_initial", "initial_D", "D")),
                case.initial_D,
            ),
            "raw_json_path": str(raw_json_path),
            "per_case_action_log_path": str(per_case_action_log_path),
        }
    )
    return row


def analyze_independent_validation_csv(
    *,
    summary_csv: Path | str = DEFAULT_SUMMARY_CSV,
    action_log_csv: Path | str = DEFAULT_ACTION_LOG_CSV,
    output_comparison_csv: Path | str = DEFAULT_POLICY_COMPARISON_CSV,
    output_integrity_csv: Path | str = DEFAULT_INTEGRITY_CSV,
    output_md: Path | str = DEFAULT_KEY_FINDINGS_MD,
    figures_dir: Path | str = FIGURES_DIR,
    make_plots: bool = True,
) -> Dict[str, Any]:
    summary_rows = read_summary_csv(summary_csv)
    action_rows = read_action_log_csv(action_log_csv)
    comparison_rows = compute_policy_comparison_rows(summary_rows)
    integrity = compute_integrity_table(
        summary_rows=summary_rows,
        action_rows=action_rows,
    )
    counts = count_improvement_states(comparison_rows)

    write_policy_comparison_csv(output_comparison_csv, comparison_rows)
    write_integrity_csv(output_integrity_csv, [integrity.to_dict()])
    markdown = render_key_findings_markdown(
        summary_rows=summary_rows,
        comparison_rows=comparison_rows,
        integrity=integrity,
        counts=counts,
    )
    md_path = Path(output_md)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(markdown, encoding="utf-8")
    figure_paths: List[str] = []
    if make_plots:
        figure_paths = write_optional_figures(
            comparison_rows=comparison_rows,
            figures_dir=figures_dir,
        )

    return {
        "comparison_rows": comparison_rows,
        "integrity_row": integrity.to_dict(),
        "counts": counts,
        "comparison_csv": str(output_comparison_csv),
        "integrity_csv": str(output_integrity_csv),
        "markdown": str(output_md),
        "figure_paths": figure_paths,
    }


def compute_policy_comparison_rows(
    summary_rows: Sequence[Mapping[str, Any]],
    *,
    tolerance: float = 1e-12,
) -> List[Dict[str, Any]]:
    fixed_index = _fixed_baseline_index(summary_rows)
    output_rows: List[Dict[str, Any]] = []

    for row in summary_rows:
        controller = str(row.get("controller_type", "")).strip().lower()
        if controller == "fixed":
            continue

        output = {column: "" for column in POLICY_COMPARISON_COLUMNS}
        output.update(
            {
                "case_id": row.get("case_id", ""),
                "controller_type": controller,
                "baseline_controller_type": "fixed",
                "SCR": row.get("SCR", ""),
                "disturbance_mag": row.get("disturbance_mag", ""),
                "segment_duration": row.get("segment_duration", ""),
            }
        )
        group_key = _summary_group_key(row)
        baseline = fixed_index.get(group_key) if group_key is not None else None
        if baseline is None:
            output["status"] = "missing_fixed_baseline"
            output["error_message"] = "No successful fixed baseline exists for this group."
            output_rows.append(_ordered_policy_comparison_row(output))
            continue

        output["baseline_case_id"] = baseline.get("case_id", "")
        if _status(row) != "success":
            output["status"] = "candidate_not_success"
            output["error_message"] = str(row.get("error_message", ""))
            output_rows.append(_ordered_policy_comparison_row(output))
            continue

        missing_metrics: List[str] = []
        for metric in COMPARISON_METRICS:
            _add_metric_delta(
                output,
                row=row,
                baseline=baseline,
                metric=metric,
                tolerance=tolerance,
                missing_metrics=missing_metrics,
            )

        if missing_metrics:
            output["status"] = "missing_metrics"
            output["error_message"] = "Missing or non-finite metrics: " + ", ".join(
                sorted(set(missing_metrics))
            )
        else:
            output["status"] = "success"
            output["error_message"] = ""

        output_rows.append(_ordered_policy_comparison_row(output))

    return output_rows


def _add_metric_delta(
    output: Dict[str, Any],
    *,
    row: Mapping[str, Any],
    baseline: Mapping[str, Any],
    metric: str,
    tolerance: float,
    missing_metrics: List[str],
) -> None:
    candidate = _metric_value(row, metric)
    fixed = _metric_value(baseline, metric)
    if candidate is None or fixed is None:
        missing_metrics.append(metric)
        return

    delta = float(candidate - fixed)
    output[metric] = candidate
    output[f"fixed_{metric}"] = fixed
    output[f"delta_{metric}_vs_fixed"] = delta
    output[f"{metric}_vs_fixed"] = classify_delta(delta, tolerance=tolerance)


def _metric_value(row: Mapping[str, Any], metric: str) -> Optional[float]:
    if metric == "nadir_deviation":
        explicit = _optional_float(row.get("nadir_deviation"))
        if explicit is not None:
            return explicit
        nadir = _optional_float(row.get("nadir"))
        return None if nadir is None else abs(50.0 - nadir)
    return _optional_float(row.get(metric))


def classify_delta(delta: Any, *, tolerance: float = 1e-12) -> str:
    value = _optional_float(delta)
    if value is None:
        return ""
    if abs(value) <= tolerance:
        return "unchanged"
    if value < 0.0:
        return "improved"
    return "worsened"


def count_improvement_states(
    comparison_rows: Sequence[Mapping[str, Any]],
    *,
    tolerance: float = 1e-12,
) -> Dict[str, Dict[str, Dict[str, int]]]:
    counts: Dict[str, Dict[str, Dict[str, int]]] = {}
    for row in comparison_rows:
        if _status(row) != "success":
            continue
        controller = str(row.get("controller_type", ""))
        if controller not in counts:
            counts[controller] = {
                metric: {"improved": 0, "worsened": 0, "unchanged": 0}
                for metric in COMPARISON_METRICS
            }
        for metric in COMPARISON_METRICS:
            state = str(row.get(f"{metric}_vs_fixed", "")).strip()
            if not state:
                state = classify_delta(
                    row.get(f"delta_{metric}_vs_fixed"),
                    tolerance=tolerance,
                )
            if state in counts[controller][metric]:
                counts[controller][metric][state] += 1
    return counts


def compute_integrity_table(
    *,
    summary_rows: Sequence[Mapping[str, Any]],
    action_rows: Sequence[Mapping[str, Any]],
    raw_dir: Path | str = DEFAULT_RAW_DIR,
    project_dir: Path | str = PROJECT_DIR,
) -> IndependentValidationIntegrity:
    summary_count = len(summary_rows)
    success_rows = [row for row in summary_rows if _status(row) == "success"]
    expected_action_rows = sum(_optional_int(row.get("action_count")) or 0 for row in summary_rows)
    action_count = len(action_rows)
    expected_per_case_logs = len(success_rows)
    per_case_logs = 0
    for row in success_rows:
        path_text = str(row.get("per_case_action_log_path", "")).strip()
        if not path_text:
            continue
        try:
            resolved_path = resolve_independent_validation_result_path(
                path_text,
                project_dir=project_dir,
                raw_dir=raw_dir,
            )
        except FileNotFoundError:
            continue
        if resolved_path.is_file():
            per_case_logs += 1

    expected_summary_rows = _expected_summary_row_count(summary_rows)
    messages: List[str] = []
    if expected_summary_rows is not None and summary_count != expected_summary_rows:
        messages.append(
            f"summary rows {summary_count} != inferred expected {expected_summary_rows}"
        )
    if action_count != expected_action_rows:
        messages.append(
            f"action rows {action_count} != expected action rows {expected_action_rows}"
        )
    if per_case_logs != expected_per_case_logs:
        messages.append(
            f"per-case action logs {per_case_logs} != successful cases "
            f"{expected_per_case_logs}"
        )

    status = "pass" if not messages else "fail"
    message = "All Step 18 integrity checks passed." if not messages else "; ".join(messages)
    return IndependentValidationIntegrity(
        summary_rows=summary_count,
        success_rows=len(success_rows),
        action_rows=action_count,
        expected_action_rows=expected_action_rows,
        per_case_action_logs=per_case_logs,
        expected_per_case_action_logs=expected_per_case_logs,
        integrity_status=status,
        integrity_message=message,
    )


def render_key_findings_markdown(
    *,
    summary_rows: Sequence[Mapping[str, Any]],
    comparison_rows: Sequence[Mapping[str, Any]],
    integrity: IndependentValidationIntegrity,
    counts: Mapping[str, Mapping[str, Mapping[str, int]]] | None = None,
) -> str:
    counts = counts or count_improvement_states(comparison_rows)
    scr_values = _sorted_unique(summary_rows, "SCR")
    dmag_values = _sorted_unique(summary_rows, "disturbance_mag")
    segment_values = _sorted_unique(summary_rows, "segment_duration")
    controllers = sorted({str(row.get("controller_type", "")) for row in summary_rows})

    lines = [
        "# Independent Validation Key Findings",
        "",
        "## Validation grid",
        f"- SCR_list = {_format_number_list(scr_values)}",
        f"- disturbance_mag_list = {_format_number_list(dmag_values)}",
        f"- segment_duration_list = {_format_number_list(segment_values)}",
        f"- Controllers evaluated = {', '.join(controllers)}",
        "",
        "## Anti-leakage statement",
        "- This is a withheld-point validation, not a new optimization.",
        "- The Step 18 rows are not added to batch_sweep_scored.csv and are not used to update grid_search_best_params.csv.",
        "- The AI model is loaded from the existing JSON only; it is not retrained.",
        "- No validation result is used to select J,D or build an oracle policy.",
        "",
        "## Integrity status",
        f"- integrity_status = {integrity.integrity_status}",
        f"- {integrity.integrity_message}",
        "",
        "## Controller interpretation",
    ]

    if not comparison_rows:
        lines.append("- No adaptive-controller comparison rows were available.")
    for controller in sorted(counts):
        judgement = controller_generalization_judgement(counts[controller])
        lines.append(f"- {controller}: {judgement}")
        for metric in COMPARISON_METRICS:
            metric_counts = counts[controller].get(metric, {})
            lines.append(
                "  "
                f"{metric}: improved={metric_counts.get('improved', 0)}, "
                f"worsened={metric_counts.get('worsened', 0)}, "
                f"unchanged={metric_counts.get('unchanged', 0)}"
            )

    lines.extend(
        [
            "",
            "## No-overclaim statement",
            "- If a controller improves some metrics but worsens others, the correct claim is selective improvement, not general superiority.",
            "- If a controller does not consistently beat the fixed baseline on these withheld points, it failed to demonstrate general superiority in this validation.",
            "",
        ]
    )
    return "\n".join(lines)


def controller_generalization_judgement(
    metric_counts: Mapping[str, Mapping[str, int]],
) -> str:
    improved = sum(int(counts.get("improved", 0)) for counts in metric_counts.values())
    worsened = sum(int(counts.get("worsened", 0)) for counts in metric_counts.values())
    unchanged = sum(int(counts.get("unchanged", 0)) for counts in metric_counts.values())
    if improved > 0 and worsened == 0:
        if unchanged > 0:
            return "selective improvement with some metrics matching fixed baseline."
        return "improved versus fixed on all completed comparison metrics."
    if improved > 0 and worsened > 0:
        return "selective improvement only; not general superiority."
    if improved == 0 and worsened > 0:
        return "failed to generalize versus fixed baseline on completed comparisons."
    if unchanged > 0:
        return "matched fixed baseline within tolerance."
    return "insufficient successful comparison evidence."


def anti_leakage_statement() -> str:
    return (
        "Step 18 uses withheld SCR/disturbance values and existing policies only; "
        "it does not retrain AI, update grid_search_best_params.csv, append to "
        "batch_sweep_scored.csv, or derive controller actions from validation results."
    )


def write_optional_figures(
    *,
    comparison_rows: Sequence[Mapping[str, Any]],
    figures_dir: Path | str = FIGURES_DIR,
) -> List[str]:
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return []

    counts = count_improvement_states(comparison_rows)
    if not counts:
        return []
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    controllers = sorted(counts)
    improved = [
        sum(counts[controller][metric]["improved"] for metric in COMPARISON_METRICS)
        for controller in controllers
    ]
    worsened = [
        sum(counts[controller][metric]["worsened"] for metric in COMPARISON_METRICS)
        for controller in controllers
    ]
    unchanged = [
        sum(counts[controller][metric]["unchanged"] for metric in COMPARISON_METRICS)
        for controller in controllers
    ]

    x_values = list(range(len(controllers)))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([x - width for x in x_values], improved, width, label="improved")
    ax.bar(x_values, worsened, width, label="worsened")
    ax.bar([x + width for x in x_values], unchanged, width, label="unchanged")
    ax.set_xticks(x_values)
    ax.set_xticklabels(controllers, rotation=20, ha="right")
    ax.set_ylabel("metric-case count")
    ax.legend()
    fig.tight_layout()
    path = out_dir / "independent_validation_improvement_counts.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)

    figure_paths = [str(path)]
    for delta_column, filename, title in (
        (
            "delta_rocof_abs_max_vs_fixed",
            "independent_validation_rocof_delta_heatmap.png",
            "RoCoF delta vs fixed baseline",
        ),
        (
            "delta_nadir_deviation_vs_fixed",
            "independent_validation_nadir_delta_heatmap.png",
            "Nadir-deviation delta vs fixed baseline",
        ),
    ):
        heatmap_path = _write_delta_heatmap(
            comparison_rows=comparison_rows,
            figures_dir=out_dir,
            delta_column=delta_column,
            filename=filename,
            title=title,
            plt=plt,
        )
        if heatmap_path is not None:
            figure_paths.append(str(heatmap_path))
    return figure_paths


def _write_delta_heatmap(
    *,
    comparison_rows: Sequence[Mapping[str, Any]],
    figures_dir: Path,
    delta_column: str,
    filename: str,
    title: str,
    plt: Any,
) -> Path | None:
    rows = [
        row
        for row in comparison_rows
        if _status(row) == "success" and _optional_float(row.get(delta_column)) is not None
    ]
    controllers = sorted({str(row.get("controller_type", "")).strip() for row in rows})
    controllers = [controller for controller in controllers if controller]
    scr_values = _sorted_unique(rows, "SCR")
    dmag_values = _sorted_unique(rows, "disturbance_mag")
    if not controllers or not scr_values or not dmag_values:
        return None

    grids: Dict[str, List[List[float]]] = {}
    finite_values: List[float] = []
    for controller in controllers:
        grid: List[List[float]] = []
        for scr in scr_values:
            row_values: List[float] = []
            for disturbance_mag in dmag_values:
                value = _find_delta_for_heatmap(
                    rows,
                    controller=controller,
                    scr=scr,
                    disturbance_mag=disturbance_mag,
                    delta_column=delta_column,
                )
                if value is None:
                    row_values.append(float("nan"))
                else:
                    row_values.append(value)
                    finite_values.append(value)
            grid.append(row_values)
        grids[controller] = grid

    if not finite_values:
        return None
    limit = max(abs(value) for value in finite_values)
    if limit <= 0.0:
        limit = 1.0

    fig_width = max(5.0, 3.4 * len(controllers))
    fig, axes = plt.subplots(
        1,
        len(controllers),
        figsize=(fig_width, 3.8),
        squeeze=False,
        constrained_layout=True,
    )
    image = None
    for ax, controller in zip(axes[0], controllers):
        image = ax.imshow(
            grids[controller],
            cmap="coolwarm",
            vmin=-limit,
            vmax=limit,
            aspect="auto",
        )
        ax.set_title(_heatmap_controller_label(controller))
        ax.set_xticks(range(len(dmag_values)))
        ax.set_xticklabels([f"{value:g}" for value in dmag_values])
        ax.set_yticks(range(len(scr_values)))
        ax.set_yticklabels([f"{value:g}" for value in scr_values])
        ax.set_xlabel("disturbance_mag")
        ax.set_ylabel("SCR")
        for y_index, row_values in enumerate(grids[controller]):
            for x_index, value in enumerate(row_values):
                if math.isfinite(value):
                    ax.text(
                        x_index,
                        y_index,
                        f"{value:.3g}",
                        ha="center",
                        va="center",
                        fontsize=8,
                    )

    if image is not None:
        cbar = fig.colorbar(image, ax=list(axes[0]), shrink=0.88)
        cbar.set_label("candidate - fixed (negative = improvement)")
    fig.suptitle(f"{title}\nlower is better")
    path = figures_dir / filename
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _find_delta_for_heatmap(
    rows: Sequence[Mapping[str, Any]],
    *,
    controller: str,
    scr: float,
    disturbance_mag: float,
    delta_column: str,
) -> float | None:
    for row in rows:
        if str(row.get("controller_type", "")).strip() != controller:
            continue
        row_scr = _optional_float(row.get("SCR"))
        row_dmag = _optional_float(row.get("disturbance_mag"))
        if row_scr is None or row_dmag is None:
            continue
        if not math.isclose(row_scr, scr, rel_tol=0.0, abs_tol=1e-9):
            continue
        if not math.isclose(row_dmag, disturbance_mag, rel_tol=0.0, abs_tol=1e-9):
            continue
        return _optional_float(row.get(delta_column))
    return None


def _heatmap_controller_label(controller: str) -> str:
    labels = {
        "one_shot_gain_scheduled": "one-shot\ngain scheduled",
        "closed_loop_derived_schedule": "closed-loop-derived\nschedule",
    }
    return labels.get(controller, controller)


def write_summary_csv(path: Path | str, rows: Sequence[Mapping[str, Any]]) -> None:
    _write_csv(Path(path), SUMMARY_COLUMNS, rows)


def write_action_log_csv(path: Path | str, rows: Sequence[Mapping[str, Any]]) -> None:
    _write_csv(Path(path), ACTION_LOG_COLUMNS, rows)


def write_policy_comparison_csv(
    path: Path | str,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    _write_csv(Path(path), POLICY_COMPARISON_COLUMNS, rows)


def write_integrity_csv(path: Path | str, rows: Sequence[Mapping[str, Any]]) -> None:
    _write_csv(Path(path), INTEGRITY_COLUMNS, rows)


def read_summary_csv(path: Path | str) -> List[Dict[str, str]]:
    csv_path = Path(path)
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")
        missing = [column for column in SUMMARY_COLUMNS if column not in reader.fieldnames]
        if missing:
            raise ValueError(
                "Independent validation summary CSV is missing required columns: "
                + ", ".join(missing)
            )
        return [{column: row.get(column, "") for column in SUMMARY_COLUMNS} for row in reader]


def read_action_log_csv(path: Path | str) -> List[Dict[str, str]]:
    csv_path = Path(path)
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")
        missing = [column for column in ACTION_LOG_COLUMNS if column not in reader.fieldnames]
        if missing:
            raise ValueError(
                "Independent validation action log CSV is missing required columns: "
                + ", ".join(missing)
            )
        return [{column: row.get(column, "") for column in ACTION_LOG_COLUMNS} for row in reader]


def make_independent_validation_case_id(
    *,
    controller_type: str,
    SCR: float,
    disturbance_mag: float,
    segment_duration: float,
    sim_time: float,
) -> str:
    controller = normalize_validation_controller_type(controller_type)
    return (
        f"independent_validation_{controller}"
        f"__SCR_{_format_id_value(SCR)}"
        f"__dmag_{_format_id_value(disturbance_mag)}"
        f"__seg_{_format_id_value(segment_duration)}"
        f"__sim_{_format_id_value(sim_time)}"
    )


def _fixed_baseline_index(
    rows: Sequence[Mapping[str, Any]],
) -> Dict[Tuple[float, float, float], Mapping[str, Any]]:
    index: Dict[Tuple[float, float, float], Mapping[str, Any]] = {}
    for row in rows:
        if str(row.get("controller_type", "")).strip().lower() != "fixed":
            continue
        if _status(row) != "success":
            continue
        key = _summary_group_key(row)
        if key is not None and key not in index:
            index[key] = row
    return index


def _summary_group_key(row: Mapping[str, Any]) -> Tuple[float, float, float] | None:
    scr = _optional_float(row.get("SCR"))
    disturbance_mag = _optional_float(row.get("disturbance_mag"))
    segment_duration = _optional_float(row.get("segment_duration"))
    if None in (scr, disturbance_mag, segment_duration):
        return None
    return (
        round(float(scr), 12),
        round(float(disturbance_mag), 12),
        round(float(segment_duration), 12),
    )


def _expected_summary_row_count(rows: Sequence[Mapping[str, Any]]) -> int | None:
    if not rows:
        return 0
    scr_values = {key[0] for key in filter(None, (_summary_group_key(row) for row in rows))}
    dmag_values = {key[1] for key in filter(None, (_summary_group_key(row) for row in rows))}
    seg_values = {key[2] for key in filter(None, (_summary_group_key(row) for row in rows))}
    controllers = {str(row.get("controller_type", "")).strip() for row in rows}
    controllers.discard("")
    if not scr_values or not dmag_values or not seg_values or not controllers:
        return None
    return len(scr_values) * len(dmag_values) * len(seg_values) * len(controllers)


def _sorted_unique(rows: Sequence[Mapping[str, Any]], column: str) -> List[float]:
    values = [_optional_float(row.get(column)) for row in rows]
    return sorted({float(value) for value in values if value is not None})


def _format_number_list(values: Sequence[float]) -> str:
    return "[" + ", ".join(f"{value:g}" for value in values) + "]"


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


def _ordered_summary_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    return {column: row.get(column, "") for column in SUMMARY_COLUMNS}


def _ordered_action_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    return {column: row.get(column, "") for column in ACTION_LOG_COLUMNS}


def _ordered_policy_comparison_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    return {column: row.get(column, "") for column in POLICY_COMPARISON_COLUMNS}


def _value_or_default(value: Any, default: Any) -> Any:
    return default if value is None else value


def _first_present(row: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return None


def _matches_any(value: Any, candidates: Sequence[float], *, tolerance: float) -> bool:
    number = _finite_float(value, "grid value")
    return any(
        math.isclose(number, float(candidate), rel_tol=0.0, abs_tol=tolerance)
        for candidate in candidates
    )


def _status(row: Mapping[str, Any]) -> str:
    return str(row.get("status", "")).strip().lower()


def _optional_int(value: Any) -> int | None:
    if value in (None, "") or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _optional_float(value: Any) -> Optional[float]:
    if value in (None, "") or isinstance(value, bool):
        return None
    try:
        number = float(str(value).strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _path_basename(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    windows_name = PureWindowsPath(text).name
    if windows_name:
        return windows_name
    return Path(text.replace("\\", "/")).name


def _finite_float(value: Any, name: str) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite numeric scalar.")
    try:
        number = float(str(value).strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite numeric scalar.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite.")
    return number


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


def _format_id_value(value: float) -> str:
    return f"{float(value):.4f}".replace("-", "m").replace(".", "p")


__all__ = [
    "ACTION_LOG_COLUMNS",
    "COMPARISON_METRICS",
    "DEFAULT_ACTION_LOG_CSV",
    "DEFAULT_DISTURBANCE_TIME",
    "DEFAULT_INITIAL_D",
    "DEFAULT_INITIAL_J",
    "DEFAULT_INTEGRITY_CSV",
    "DEFAULT_KEY_FINDINGS_MD",
    "DEFAULT_MAX_STEP",
    "DEFAULT_POLICY_COMPARISON_CSV",
    "DEFAULT_RAW_DIR",
    "DEFAULT_SIM_TIME",
    "DEFAULT_SUMMARY_CSV",
    "DEFAULT_VALIDATION_CONTROLLER_LIST",
    "DEFAULT_VALIDATION_DISTURBANCE_MAG_LIST",
    "DEFAULT_VALIDATION_SCR_LIST",
    "DEFAULT_VALIDATION_SEGMENT_DURATION_LIST",
    "INTEGRITY_COLUMNS",
    "POLICY_COMPARISON_COLUMNS",
    "SUMMARY_COLUMNS",
    "SUPPORTED_VALIDATION_CONTROLLERS",
    "AIValidationPolicyAdapter",
    "ClosedLoopDerivedScheduleValidationPolicyAdapter",
    "ControllerResolution",
    "FixedValidationPolicyAdapter",
    "IndependentValidationCase",
    "IndependentValidationConfig",
    "IndependentValidationIntegrity",
    "IndependentValidationPaths",
    "OneShotGainScheduledValidationPolicyAdapter",
    "SkippedController",
    "analyze_independent_validation_csv",
    "anti_leakage_statement",
    "build_validation_policy_adapter",
    "classify_delta",
    "compute_integrity_table",
    "compute_policy_comparison_rows",
    "controller_generalization_judgement",
    "count_improvement_states",
    "default_validation_action_log_path",
    "default_validation_raw_json_path",
    "format_failed_summary_row",
    "format_success_summary_row",
    "format_validation_action_row",
    "generate_validation_cases",
    "limit_validation_cases",
    "make_independent_validation_case_id",
    "normalize_validation_controller_type",
    "parse_validation_controller_types",
    "plan_independent_validation",
    "planned_validation_cases",
    "read_action_log_csv",
    "read_summary_csv",
    "render_key_findings_markdown",
    "resolve_independent_validation_result_path",
    "resolve_validation_controllers",
    "run_independent_validation",
    "validate_withheld_grid",
    "validation_paths",
    "write_action_log_csv",
    "write_integrity_csv",
    "write_optional_figures",
    "write_policy_comparison_csv",
    "write_summary_csv",
]
