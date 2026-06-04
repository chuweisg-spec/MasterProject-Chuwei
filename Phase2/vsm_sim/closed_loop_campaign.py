"""Step 16 closed-loop campaign orchestration and policy comparison.

This module stays above the Step 15 segmented runner. It does not change the
VSM model equations or canonical output signals; it only builds deterministic
campaign cases, calls ``run_piecewise_closed_loop(...)``, records outcomes, and
compares adaptive policies against the fixed baseline.
"""

from __future__ import annotations

import csv
import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .ai_policy import DEFAULT_AI_MODEL_JSON
from .api import SCR_MAPPING_ASSUMPTION, compute_xg_from_scr, load_result_json
from .closed_loop import (
    ACTION_LOG_COLUMNS,
    SIMULINK_FINAL_STATE_MODE,
    make_closed_loop_case_id,
    run_piecewise_closed_loop,
)
from .metrics import compute_metrics
from .policy import DEFAULT_BEST_PARAMS_CSV


PROJECT_DIR = Path(__file__).resolve().parents[1]

DEFAULT_SCR_LIST = (2.0, 3.0, 5.0, 10.0)
DEFAULT_DISTURBANCE_MAG_LIST = (0.02, 0.05, 0.10)
DEFAULT_CONTROLLER_LIST = ("fixed", "gain_scheduled")
DEFAULT_SEGMENT_DURATION_LIST = (0.5,)
DEFAULT_DISTURBANCE_TIME = 1.0
DEFAULT_SIM_TIME = 5.0
DEFAULT_INITIAL_J = 0.10
DEFAULT_INITIAL_D = 2.0
DEFAULT_MAX_STEP = 0.01

DEFAULT_RAW_DIR = PROJECT_DIR / "results" / "raw" / "closed_loop_campaign"
DEFAULT_SUMMARY_CSV = (
    PROJECT_DIR / "results" / "summary" / "closed_loop_campaign_summary.csv"
)
DEFAULT_ACTION_LOG_CSV = (
    PROJECT_DIR / "results" / "summary" / "closed_loop_campaign_action_log.csv"
)
DEFAULT_POLICY_COMPARISON_CSV = (
    PROJECT_DIR / "results" / "summary" / "closed_loop_policy_comparison.csv"
)

SUPPORTED_CAMPAIGN_CONTROLLERS = (
    "fixed",
    "gain_scheduled",
    "closed_loop_gain_scheduled",
    "ai",
)

SUMMARY_METRIC_COLUMNS = (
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
    *SUMMARY_METRIC_COLUMNS,
    "raw_json_path",
    "action_log_path",
    "per_case_action_log_path",
    "action_log_recovery_status",
    "action_log_recovery_message",
    "status",
    "error_message",
)

CAMPAIGN_ACTION_LOG_COLUMNS = ACTION_LOG_COLUMNS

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
    "rocof_abs_max_improved_vs_fixed",
    "nadir_deviation",
    "fixed_nadir_deviation",
    "delta_nadir_deviation_vs_fixed",
    "nadir_deviation_improved_vs_fixed",
    "settling_time_freq",
    "fixed_settling_time_freq",
    "delta_settling_time_freq_vs_fixed",
    "settling_time_freq_improved_vs_fixed",
    "max_voltage_dev",
    "fixed_max_voltage_dev",
    "delta_max_voltage_dev_vs_fixed",
    "max_voltage_dev_improved_vs_fixed",
    "status",
    "error_message",
)


@dataclass(frozen=True)
class ClosedLoopCampaignCase:
    """One closed-loop campaign condition and controller choice."""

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
        return make_closed_loop_case_id(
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
class ClosedLoopCampaignConfig:
    """Configuration for a Step 16 closed-loop campaign run."""

    SCR_list: Sequence[float] = DEFAULT_SCR_LIST
    disturbance_mag_list: Sequence[float] = DEFAULT_DISTURBANCE_MAG_LIST
    controller_list: Sequence[str] = DEFAULT_CONTROLLER_LIST
    segment_duration_list: Sequence[float] = DEFAULT_SEGMENT_DURATION_LIST
    disturbance_time: float = DEFAULT_DISTURBANCE_TIME
    sim_time: float = DEFAULT_SIM_TIME
    initial_J: float = DEFAULT_INITIAL_J
    initial_D: float = DEFAULT_INITIAL_D
    max_step: float | None = DEFAULT_MAX_STEP
    raw_dir: Path | str = DEFAULT_RAW_DIR
    summary_csv: Path | str = DEFAULT_SUMMARY_CSV
    action_log_csv: Path | str = DEFAULT_ACTION_LOG_CSV
    policy_comparison_csv: Path | str = DEFAULT_POLICY_COMPARISON_CSV
    best_csv: Path | str = DEFAULT_BEST_PARAMS_CSV
    ai_model_json: Path | str = DEFAULT_AI_MODEL_JSON
    limit: int | None = None
    dry_run: bool = False
    resume: bool = False
    include_ai: bool = False
    project_dir: Path | str = PROJECT_DIR


@dataclass(frozen=True)
class ClosedLoopCampaignPaths:
    raw_dir: Path
    summary_csv: Path
    action_log_csv: Path
    policy_comparison_csv: Path


@dataclass(frozen=True)
class CampaignIntegrityReport:
    """Audit counts for summary rows versus aggregate action-log rows."""

    expected_summary_rows: int
    actual_summary_rows: int
    expected_action_rows: int
    actual_action_rows: int
    missing_action_case_ids: Tuple[str, ...]

    @property
    def status(self) -> str:
        if self.actual_summary_rows != self.expected_summary_rows:
            return "summary_row_count_mismatch"
        if self.missing_action_case_ids:
            return "missing_action_rows"
        if self.actual_action_rows != self.expected_action_rows:
            return "action_row_count_mismatch"
        return "pass"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "expected_summary_rows": self.expected_summary_rows,
            "actual_summary_rows": self.actual_summary_rows,
            "expected_action_rows": self.expected_action_rows,
            "actual_action_rows": self.actual_action_rows,
            "missing_action_case_ids": list(self.missing_action_case_ids),
            "status": self.status,
        }


def parse_campaign_controller_types(
    controller_list: Sequence[str] | None = None,
    *,
    include_ai: bool = False,
    ai_model_json: Path | str = DEFAULT_AI_MODEL_JSON,
) -> Tuple[str, ...]:
    """Normalize controller names and apply the explicit AI opt-in rule."""
    requested = list(controller_list or DEFAULT_CONTROLLER_LIST)
    normalized: List[str] = []

    for controller in requested:
        value = str(controller).strip().lower()
        if value not in SUPPORTED_CAMPAIGN_CONTROLLERS:
            raise ValueError(
                "controller_type must be one of: "
                + ", ".join(SUPPORTED_CAMPAIGN_CONTROLLERS)
            )
        if value == "ai" and not include_ai:
            continue
        if value not in normalized:
            normalized.append(value)

    if include_ai and "ai" not in normalized and Path(ai_model_json).is_file():
        normalized.append("ai")
    if include_ai and "ai" in normalized and not Path(ai_model_json).is_file():
        normalized = [controller for controller in normalized if controller != "ai"]

    return tuple(normalized)


def generate_campaign_cases(
    *,
    SCR_list: Sequence[float] = DEFAULT_SCR_LIST,
    disturbance_mag_list: Sequence[float] = DEFAULT_DISTURBANCE_MAG_LIST,
    controller_list: Sequence[str] = DEFAULT_CONTROLLER_LIST,
    segment_duration_list: Sequence[float] = DEFAULT_SEGMENT_DURATION_LIST,
    disturbance_time: float = DEFAULT_DISTURBANCE_TIME,
    sim_time: float = DEFAULT_SIM_TIME,
    initial_J: float = DEFAULT_INITIAL_J,
    initial_D: float = DEFAULT_INITIAL_D,
    max_step: float | None = DEFAULT_MAX_STEP,
    include_ai: bool = False,
    ai_model_json: Path | str = DEFAULT_AI_MODEL_JSON,
) -> List[ClosedLoopCampaignCase]:
    """Generate the deterministic Step 16 Cartesian campaign grid."""
    controllers = parse_campaign_controller_types(
        controller_list,
        include_ai=include_ai,
        ai_model_json=ai_model_json,
    )
    max_step_value = None if max_step is None else _positive_float(max_step, "max_step")

    return [
        ClosedLoopCampaignCase(
            controller_type=controller,
            SCR=_positive_float(SCR, "SCR"),
            disturbance_mag=_nonnegative_float(
                disturbance_mag,
                "disturbance_mag",
            ),
            segment_duration=_positive_float(segment_duration, "segment_duration"),
            disturbance_time=_nonnegative_float(disturbance_time, "disturbance_time"),
            sim_time=_positive_float(sim_time, "sim_time"),
            initial_J=_positive_float(initial_J, "initial_J"),
            initial_D=_nonnegative_float(initial_D, "initial_D"),
            max_step=max_step_value,
        )
        for SCR in SCR_list
        for disturbance_mag in disturbance_mag_list
        for segment_duration in segment_duration_list
        for controller in controllers
    ]


def limit_campaign_cases(
    cases: Iterable[ClosedLoopCampaignCase],
    limit: int | None,
) -> List[ClosedLoopCampaignCase]:
    """Return at most the first ``limit`` cases while preserving order."""
    case_list = list(cases)
    if limit is None:
        return case_list
    if limit < 0:
        raise ValueError("limit must be >= 0.")
    return case_list[:limit]


def campaign_paths(config: ClosedLoopCampaignConfig) -> ClosedLoopCampaignPaths:
    return ClosedLoopCampaignPaths(
        raw_dir=Path(config.raw_dir),
        summary_csv=Path(config.summary_csv),
        action_log_csv=Path(config.action_log_csv),
        policy_comparison_csv=Path(config.policy_comparison_csv),
    )


def planned_campaign_cases(
    config: ClosedLoopCampaignConfig,
) -> List[ClosedLoopCampaignCase]:
    cases = generate_campaign_cases(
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
        ai_model_json=config.ai_model_json,
    )
    return limit_campaign_cases(cases, config.limit)


def default_campaign_raw_json_path(
    case: ClosedLoopCampaignCase,
    raw_dir: Path | str = DEFAULT_RAW_DIR,
) -> Path:
    return Path(raw_dir) / f"{case.case_id}.json"


def default_campaign_action_log_path(
    case: ClosedLoopCampaignCase,
    raw_dir: Path | str = DEFAULT_RAW_DIR,
) -> Path:
    return Path(raw_dir) / f"{case.case_id}__actions.csv"


def plan_closed_loop_campaign(config: ClosedLoopCampaignConfig) -> Dict[str, Any]:
    paths = campaign_paths(config)
    cases = planned_campaign_cases(config)
    return {
        "status": "dry_run",
        "case_count": len(cases),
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
                "raw_json_path": str(default_campaign_raw_json_path(case, paths.raw_dir)),
            }
            for case in cases
        ],
        "raw_dir": str(paths.raw_dir),
        "summary_csv": str(paths.summary_csv),
        "action_log_csv": str(paths.action_log_csv),
        "policy_comparison_csv": str(paths.policy_comparison_csv),
    }


def run_closed_loop_campaign(
    config: ClosedLoopCampaignConfig,
    *,
    piecewise_runner: Callable[..., Mapping[str, Any]] = run_piecewise_closed_loop,
) -> Dict[str, Any]:
    """Run a closed-loop campaign, isolating failures to individual cases."""
    paths = campaign_paths(config)
    cases = planned_campaign_cases(config)

    if config.dry_run:
        return plan_closed_loop_campaign(config)

    paths.raw_dir.mkdir(parents=True, exist_ok=True)
    paths.summary_csv.parent.mkdir(parents=True, exist_ok=True)
    paths.action_log_csv.parent.mkdir(parents=True, exist_ok=True)
    paths.policy_comparison_csv.parent.mkdir(parents=True, exist_ok=True)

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
                fieldnames=list(CAMPAIGN_ACTION_LOG_COLUMNS),
                extrasaction="ignore",
            )
            action_writer.writeheader()

            for case in cases:
                raw_json_path = default_campaign_raw_json_path(case, paths.raw_dir)
                per_case_action_log_path = default_campaign_action_log_path(
                    case,
                    paths.raw_dir,
                )
                if config.resume and raw_json_path.exists():
                    outcome = _resume_campaign_case(
                        case=case,
                        raw_json_path=raw_json_path,
                        action_log_path=paths.action_log_csv,
                        per_case_action_log_path=per_case_action_log_path,
                    )
                    for action_row in outcome.action_rows:
                        ordered_action = _ordered_action_row(action_row)
                        action_writer.writerow(ordered_action)
                        action_rows.append(ordered_action)
                    action_file.flush()

                    summary_writer.writerow(_ordered_summary_row(outcome.summary_row))
                    summary_file.flush()
                    summary_rows.append(outcome.summary_row)
                    continue

                outcome = _run_campaign_case(
                    case=case,
                    raw_json_path=raw_json_path,
                    action_log_path=paths.action_log_csv,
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

    comparison_rows = compute_policy_comparison_rows(summary_rows)
    write_policy_comparison_csv(paths.policy_comparison_csv, comparison_rows)
    integrity_report = validate_campaign_output_integrity(
        summary_rows=summary_rows,
        action_rows=action_rows,
        expected_summary_rows=len(cases),
    )

    failed_count = sum(1 for row in summary_rows if row.get("status") != "success")
    if failed_count:
        status = "completed_with_failures"
    elif integrity_report.status != "pass":
        status = "completed_with_action_log_gaps"
    else:
        status = "success"
    return {
        "status": status,
        "case_count": len(cases),
        "summary_rows": summary_rows,
        "action_rows": action_rows,
        "policy_comparison_rows": comparison_rows,
        "integrity_report": integrity_report.to_dict(),
        "failed_count": failed_count,
        "summary_csv": str(paths.summary_csv),
        "action_log_csv": str(paths.action_log_csv),
        "policy_comparison_csv": str(paths.policy_comparison_csv),
        "raw_dir": str(paths.raw_dir),
    }


@dataclass(frozen=True)
class _CampaignCaseOutcome:
    summary_row: Dict[str, Any]
    action_rows: List[Dict[str, Any]]


def _run_campaign_case(
    *,
    case: ClosedLoopCampaignCase,
    raw_json_path: Path,
    action_log_path: Path,
    per_case_action_log_path: Path,
    config: ClosedLoopCampaignConfig,
    piecewise_runner: Callable[..., Mapping[str, Any]],
) -> _CampaignCaseOutcome:
    try:
        with tempfile.TemporaryDirectory(prefix="closed_loop_campaign_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            outcome = dict(
                piecewise_runner(
                    **case.run_kwargs(),
                    best_csv=config.best_csv,
                    ai_model_json=config.ai_model_json,
                    raw_output=raw_json_path,
                    action_log_csv=tmp_path / "case_action_log.csv",
                    comparison_csv=tmp_path / "case_comparison.csv",
                    dry_run=False,
                    project_dir=config.project_dir,
                )
            )
    except Exception as exc:
        write_campaign_action_log_csv(per_case_action_log_path, [])
        return _CampaignCaseOutcome(
            summary_row=format_failed_summary_row(
                case=case,
                raw_json_path=raw_json_path,
                action_log_path=action_log_path,
                per_case_action_log_path=per_case_action_log_path,
                error_message=str(exc),
            ),
            action_rows=[],
        )

    case_action_rows = [
        _ordered_action_row(row) for row in list(outcome.get("action_rows", []))
    ]
    write_campaign_action_log_csv(per_case_action_log_path, case_action_rows)

    if outcome.get("status") != "success":
        return _CampaignCaseOutcome(
            summary_row=format_failed_summary_row(
                case=case,
                raw_json_path=raw_json_path,
                action_log_path=action_log_path,
                per_case_action_log_path=per_case_action_log_path,
                error_message=str(outcome.get("error_message", "")),
                action_count=len(case_action_rows),
            ),
            action_rows=case_action_rows,
        )

    result = outcome.get("result")
    if not isinstance(result, Mapping):
        return _CampaignCaseOutcome(
            summary_row=format_failed_summary_row(
                case=case,
                raw_json_path=raw_json_path,
                action_log_path=action_log_path,
                per_case_action_log_path=per_case_action_log_path,
                error_message="Piecewise runner returned success without a result mapping.",
                action_count=len(case_action_rows),
            ),
            action_rows=case_action_rows,
        )

    try:
        metrics = compute_metrics(result)
        row = format_success_summary_row(
            case=case,
            result=result,
            metrics=metrics,
            raw_json_path=raw_json_path,
            action_log_path=action_log_path,
            per_case_action_log_path=per_case_action_log_path,
            action_count=len(case_action_rows),
            action_log_recovery_status="written",
            action_log_recovery_message="",
        )
    except Exception as exc:
        row = format_failed_summary_row(
            case=case,
            raw_json_path=raw_json_path,
            action_log_path=action_log_path,
            per_case_action_log_path=per_case_action_log_path,
            error_message=str(exc),
            action_count=len(case_action_rows),
        )

    return _CampaignCaseOutcome(summary_row=row, action_rows=case_action_rows)


def format_success_summary_row(
    *,
    case: ClosedLoopCampaignCase,
    result: Mapping[str, Any],
    metrics: Mapping[str, Any],
    raw_json_path: Path,
    action_log_path: Path,
    per_case_action_log_path: Path | None = None,
    action_count: int | None = None,
    action_log_recovery_status: str = "not_applicable",
    action_log_recovery_message: str = "",
) -> Dict[str, Any]:
    meta = result.get("meta", {})
    if not isinstance(meta, Mapping):
        meta = {}
    row = _base_summary_row(
        case=case,
        raw_json_path=raw_json_path,
        action_log_path=action_log_path,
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
    for column in SUMMARY_METRIC_COLUMNS:
        row[column] = metrics[column]
    row["action_log_recovery_status"] = action_log_recovery_status
    row["action_log_recovery_message"] = action_log_recovery_message
    row["status"] = "success"
    row["error_message"] = ""
    return _ordered_summary_row(row)


def format_failed_summary_row(
    *,
    case: ClosedLoopCampaignCase,
    raw_json_path: Path,
    action_log_path: Path,
    per_case_action_log_path: Path | None = None,
    error_message: str,
    action_count: int = 0,
) -> Dict[str, Any]:
    row = _base_summary_row(
        case=case,
        raw_json_path=raw_json_path,
        action_log_path=action_log_path,
        per_case_action_log_path=per_case_action_log_path,
    )
    row["final_J"] = case.initial_J
    row["final_D"] = case.initial_D
    row["action_count"] = action_count
    row["closed_loop_mode"] = "piecewise_segmented"
    row["closed_loop_state_mode"] = SIMULINK_FINAL_STATE_MODE
    row["action_log_recovery_status"] = "not_applicable"
    row["action_log_recovery_message"] = ""
    row["status"] = "failed"
    row["error_message"] = str(error_message)
    return _ordered_summary_row(row)


def write_summary_csv(
    path: Path | str,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    _write_csv(Path(path), SUMMARY_COLUMNS, rows)


def write_campaign_action_log_csv(
    path: Path | str,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    _write_csv(Path(path), CAMPAIGN_ACTION_LOG_COLUMNS, rows)


def read_summary_csv(path: Path | str) -> List[Dict[str, str]]:
    csv_path = Path(path)
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")
        return list(reader)


def read_campaign_action_log_csv(path: Path | str) -> List[Dict[str, str]]:
    csv_path = Path(path)
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")
        missing = [
            column
            for column in CAMPAIGN_ACTION_LOG_COLUMNS
            if column not in reader.fieldnames
        ]
        if missing:
            raise ValueError(
                "Campaign action log CSV is missing required columns: "
                + ", ".join(missing)
            )
        return [
            {column: row.get(column, "") for column in CAMPAIGN_ACTION_LOG_COLUMNS}
            for row in reader
        ]


def analyze_closed_loop_campaign_csv(
    *,
    input_csv: Path | str = DEFAULT_SUMMARY_CSV,
    output_csv: Path | str = DEFAULT_POLICY_COMPARISON_CSV,
) -> List[Dict[str, Any]]:
    rows = read_summary_csv(input_csv)
    comparison_rows = compute_policy_comparison_rows(rows)
    write_policy_comparison_csv(output_csv, comparison_rows)
    return comparison_rows


def compute_policy_comparison_rows(
    summary_rows: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Compare non-fixed controllers against fixed within each campaign group."""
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
        if str(row.get("status", "")).strip().lower() != "success":
            output["status"] = "candidate_not_success"
            output["error_message"] = str(row.get("error_message", ""))
            output_rows.append(_ordered_policy_comparison_row(output))
            continue

        missing_metrics: List[str] = []
        _add_lower_is_better_delta(
            output,
            row=row,
            baseline=baseline,
            metric="rocof_abs_max",
            candidate_column="rocof_abs_max",
            baseline_column="fixed_rocof_abs_max",
            delta_column="delta_rocof_abs_max_vs_fixed",
            improved_column="rocof_abs_max_improved_vs_fixed",
            missing_metrics=missing_metrics,
        )
        _add_nadir_deviation_delta(
            output,
            row=row,
            baseline=baseline,
            missing_metrics=missing_metrics,
        )
        _add_lower_is_better_delta(
            output,
            row=row,
            baseline=baseline,
            metric="settling_time_freq",
            candidate_column="settling_time_freq",
            baseline_column="fixed_settling_time_freq",
            delta_column="delta_settling_time_freq_vs_fixed",
            improved_column="settling_time_freq_improved_vs_fixed",
            missing_metrics=missing_metrics,
        )
        _add_lower_is_better_delta(
            output,
            row=row,
            baseline=baseline,
            metric="max_voltage_dev",
            candidate_column="max_voltage_dev",
            baseline_column="fixed_max_voltage_dev",
            delta_column="delta_max_voltage_dev_vs_fixed",
            improved_column="max_voltage_dev_improved_vs_fixed",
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


def write_policy_comparison_csv(
    path: Path | str,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    _write_csv(Path(path), POLICY_COMPARISON_COLUMNS, rows)


def validate_campaign_output_integrity(
    *,
    summary_rows: Sequence[Mapping[str, Any]],
    action_rows: Sequence[Mapping[str, Any]],
    expected_summary_rows: int | None = None,
) -> CampaignIntegrityReport:
    actual_summary_rows = len(summary_rows)
    expected_summary_count = (
        actual_summary_rows if expected_summary_rows is None else int(expected_summary_rows)
    )
    expected_action_rows = 0
    action_count_by_case: Dict[str, int] = {}
    for action_row in action_rows:
        case_id = str(action_row.get("case_id", ""))
        if case_id:
            action_count_by_case[case_id] = action_count_by_case.get(case_id, 0) + 1

    missing_case_ids: List[str] = []
    for row in summary_rows:
        case_id = str(row.get("case_id", ""))
        expected_for_case = _optional_int(row.get("action_count")) or 0
        expected_action_rows += expected_for_case
        actual_for_case = action_count_by_case.get(case_id, 0)
        if expected_for_case > actual_for_case:
            missing_case_ids.append(case_id)

    return CampaignIntegrityReport(
        expected_summary_rows=expected_summary_count,
        actual_summary_rows=actual_summary_rows,
        expected_action_rows=expected_action_rows,
        actual_action_rows=len(action_rows),
        missing_action_case_ids=tuple(missing_case_ids),
    )


def validate_campaign_output_integrity_csv(
    *,
    summary_csv: Path | str = DEFAULT_SUMMARY_CSV,
    action_log_csv: Path | str = DEFAULT_ACTION_LOG_CSV,
    expected_summary_rows: int | None = None,
) -> CampaignIntegrityReport:
    return validate_campaign_output_integrity(
        summary_rows=read_summary_csv(summary_csv),
        action_rows=read_campaign_action_log_csv(action_log_csv),
        expected_summary_rows=expected_summary_rows,
    )


def _resume_campaign_case(
    *,
    case: ClosedLoopCampaignCase,
    raw_json_path: Path,
    action_log_path: Path,
    per_case_action_log_path: Path,
) -> _CampaignCaseOutcome:
    try:
        result = load_result_json(str(raw_json_path))
        metrics = compute_metrics(result)
        action_count = _optional_int(result.get("meta", {}).get("action_count"))
        action_rows: List[Dict[str, Any]] = []
        recovery_status = "missing"
        recovery_message = (
            "Per-case action log is missing; aggregate action rows were not recovered."
        )

        if per_case_action_log_path.exists():
            try:
                action_rows = [
                    _ordered_action_row(row)
                    for row in read_campaign_action_log_csv(per_case_action_log_path)
                ]
                if action_count is not None and len(action_rows) != action_count:
                    recovery_status = "row_count_mismatch"
                    recovery_message = (
                        f"Per-case action log has {len(action_rows)} row(s), "
                        f"but raw JSON metadata action_count is {action_count}."
                    )
                else:
                    recovery_status = "recovered"
                    recovery_message = ""
            except Exception as exc:
                recovery_status = "invalid"
                recovery_message = f"Per-case action log could not be read: {exc}"

        summary_row = format_success_summary_row(
            case=case,
            result=result,
            metrics=metrics,
            raw_json_path=raw_json_path,
            action_log_path=action_log_path,
            per_case_action_log_path=per_case_action_log_path,
            action_count=action_count,
            action_log_recovery_status=recovery_status,
            action_log_recovery_message=recovery_message,
        )
        return _CampaignCaseOutcome(summary_row=summary_row, action_rows=action_rows)
    except Exception as exc:
        return _CampaignCaseOutcome(
            summary_row=format_failed_summary_row(
                case=case,
                raw_json_path=raw_json_path,
                action_log_path=action_log_path,
                per_case_action_log_path=per_case_action_log_path,
                error_message=f"Resume raw JSON exists but could not be used: {exc}",
            ),
            action_rows=[],
        )


def _base_summary_row(
    *,
    case: ClosedLoopCampaignCase,
    raw_json_path: Path,
    action_log_path: Path,
    per_case_action_log_path: Path | None = None,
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
            "action_log_path": str(action_log_path),
            "per_case_action_log_path": (
                "" if per_case_action_log_path is None else str(per_case_action_log_path)
            ),
        }
    )
    return row


def _fixed_baseline_index(
    rows: Sequence[Mapping[str, Any]],
) -> Dict[Tuple[float, float, float], Mapping[str, Any]]:
    index: Dict[Tuple[float, float, float], Mapping[str, Any]] = {}
    for row in rows:
        if str(row.get("controller_type", "")).strip().lower() != "fixed":
            continue
        if str(row.get("status", "")).strip().lower() != "success":
            continue
        key = _summary_group_key(row)
        if key is not None and key not in index:
            index[key] = row
    return index


def _summary_group_key(row: Mapping[str, Any]) -> Tuple[float, float, float] | None:
    scr = _optional_finite_float(row.get("SCR"))
    disturbance_mag = _optional_finite_float(row.get("disturbance_mag"))
    segment_duration = _optional_finite_float(row.get("segment_duration"))
    if None in (scr, disturbance_mag, segment_duration):
        return None
    return (
        round(float(scr), 12),
        round(float(disturbance_mag), 12),
        round(float(segment_duration), 12),
    )


def _add_lower_is_better_delta(
    output: Dict[str, Any],
    *,
    row: Mapping[str, Any],
    baseline: Mapping[str, Any],
    metric: str,
    candidate_column: str,
    baseline_column: str,
    delta_column: str,
    improved_column: str,
    missing_metrics: List[str],
) -> None:
    candidate = _optional_finite_float(row.get(metric))
    fixed = _optional_finite_float(baseline.get(metric))
    if candidate is None or fixed is None:
        missing_metrics.append(metric)
        return

    delta = float(candidate - fixed)
    output[candidate_column] = candidate
    output[baseline_column] = fixed
    output[delta_column] = delta
    output[improved_column] = delta < 0.0


def _add_nadir_deviation_delta(
    output: Dict[str, Any],
    *,
    row: Mapping[str, Any],
    baseline: Mapping[str, Any],
    missing_metrics: List[str],
) -> None:
    candidate_nadir = _optional_finite_float(row.get("nadir"))
    fixed_nadir = _optional_finite_float(baseline.get("nadir"))
    if candidate_nadir is None or fixed_nadir is None:
        missing_metrics.append("nadir")
        return

    candidate_dev = abs(50.0 - candidate_nadir)
    fixed_dev = abs(50.0 - fixed_nadir)
    delta = float(candidate_dev - fixed_dev)
    output["nadir_deviation"] = candidate_dev
    output["fixed_nadir_deviation"] = fixed_dev
    output["delta_nadir_deviation_vs_fixed"] = delta
    output["nadir_deviation_improved_vs_fixed"] = delta < 0.0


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
    return {column: row.get(column, "") for column in CAMPAIGN_ACTION_LOG_COLUMNS}


def _ordered_policy_comparison_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    return {column: row.get(column, "") for column in POLICY_COMPARISON_COLUMNS}


def _value_or_default(value: Any, default: Any) -> Any:
    return default if value is None else value


def _first_present(row: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return None


def _optional_finite_float(value: Any) -> Optional[float]:
    if value in (None, "") or isinstance(value, bool):
        return None
    try:
        number = float(str(value).strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _optional_int(value: Any) -> int | None:
    if value in (None, "") or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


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


def campaign_case_to_json_dict(case: ClosedLoopCampaignCase) -> Dict[str, Any]:
    """Return a small JSON-safe case record for dry-run consumers."""
    return {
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
    }


def write_plan_json(path: Path | str, plan: Mapping[str, Any]) -> None:
    """Optional helper for external scripts that want a dry-run artifact."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(dict(plan), f, indent=2, sort_keys=True)
        f.write("\n")


__all__ = [
    "CAMPAIGN_ACTION_LOG_COLUMNS",
    "DEFAULT_ACTION_LOG_CSV",
    "DEFAULT_CONTROLLER_LIST",
    "DEFAULT_DISTURBANCE_MAG_LIST",
    "DEFAULT_DISTURBANCE_TIME",
    "DEFAULT_INITIAL_D",
    "DEFAULT_INITIAL_J",
    "DEFAULT_MAX_STEP",
    "DEFAULT_POLICY_COMPARISON_CSV",
    "DEFAULT_RAW_DIR",
    "DEFAULT_SCR_LIST",
    "DEFAULT_SEGMENT_DURATION_LIST",
    "DEFAULT_SIM_TIME",
    "DEFAULT_SUMMARY_CSV",
    "POLICY_COMPARISON_COLUMNS",
    "SUMMARY_COLUMNS",
    "SUMMARY_METRIC_COLUMNS",
    "CampaignIntegrityReport",
    "ClosedLoopCampaignCase",
    "ClosedLoopCampaignConfig",
    "ClosedLoopCampaignPaths",
    "analyze_closed_loop_campaign_csv",
    "campaign_case_to_json_dict",
    "campaign_paths",
    "compute_policy_comparison_rows",
    "default_campaign_action_log_path",
    "default_campaign_raw_json_path",
    "format_failed_summary_row",
    "format_success_summary_row",
    "generate_campaign_cases",
    "limit_campaign_cases",
    "parse_campaign_controller_types",
    "plan_closed_loop_campaign",
    "planned_campaign_cases",
    "read_campaign_action_log_csv",
    "read_summary_csv",
    "run_closed_loop_campaign",
    "validate_campaign_output_integrity",
    "validate_campaign_output_integrity_csv",
    "write_campaign_action_log_csv",
    "write_plan_json",
    "write_policy_comparison_csv",
    "write_summary_csv",
]
