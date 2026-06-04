"""Step 16D closed-loop diagnostics for fixed J,D sweeps and policy transfer.

This module does not change the VSM equations or canonical signal names. It
stays above the segmented closed-loop runner and provides pure-Python scoring,
selection, resume, and transfer-analysis helpers that can be tested without
MATLAB.
"""

from __future__ import annotations

import csv
import json
import math
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .api import compute_xg_from_scr, load_result_json, save_result_json
from .closed_loop import MatlabSegmentRunner, run_piecewise_closed_loop
from .metrics import compute_metrics
from .objectives import DEFAULT_NAN_PENALTY, FREQUENCY_REFERENCE_HZ, min_max_normalize
from .sweep import DEFAULT_D_LIST, DEFAULT_DISTURBANCE_MAG_LIST, DEFAULT_J_LIST, DEFAULT_SCR_LIST


PROJECT_DIR = Path(__file__).resolve().parents[1]

DEFAULT_SEGMENT_DURATION = 0.5
DEFAULT_DISTURBANCE_TIME = 1.0
DEFAULT_SIM_TIME = 5.0
DEFAULT_BASELINE_J = 0.10
DEFAULT_BASELINE_D = 2.0
DEFAULT_MAX_STEP = 0.01

DEFAULT_JD_SWEEP_RAW_DIR = PROJECT_DIR / "results" / "raw" / "closed_loop_jd_sweep"
DEFAULT_JD_SWEEP_SUMMARY_CSV = (
    PROJECT_DIR / "results" / "summary" / "closed_loop_jd_sweep_summary.csv"
)
DEFAULT_JD_SWEEP_BEST_CSV = (
    PROJECT_DIR / "results" / "summary" / "closed_loop_jd_sweep_best_params.csv"
)

DEFAULT_ONE_SHOT_BEST_CSV = (
    PROJECT_DIR / "results" / "summary" / "grid_search_best_params.csv"
)
DEFAULT_CAMPAIGN_SUMMARY_CSV = (
    PROJECT_DIR / "results" / "summary" / "closed_loop_campaign_summary.csv"
)
DEFAULT_POLICY_COMPARISON_CSV = (
    PROJECT_DIR / "results" / "summary" / "closed_loop_policy_comparison.csv"
)
DEFAULT_TRANSFER_DIAGNOSTICS_CSV = (
    PROJECT_DIR / "results" / "summary" / "policy_transfer_diagnostics.csv"
)
DEFAULT_TRANSFER_FINDINGS_MD = (
    PROJECT_DIR / "results" / "summary" / "policy_transfer_key_findings.md"
)

JD_SWEEP_SCORE_COMPONENT_COLUMNS = (
    "rocof_abs_max",
    "nadir_deviation",
    "settling_time_freq",
    "max_voltage_dev",
    "J",
    "D",
)

JD_SWEEP_SCORE_WEIGHTS = {
    "rocof_abs_max": 0.30,
    "nadir_deviation": 0.25,
    "settling_time_freq": 0.20,
    "max_voltage_dev": 0.15,
    "J": 0.05,
    "D": 0.05,
}

JD_SWEEP_SUMMARY_COLUMNS = (
    "case_id",
    "SCR",
    "Xg",
    "disturbance_mag",
    "J",
    "D",
    "segment_duration",
    "rocof_abs_max",
    "nadir",
    "nadir_deviation",
    "freq_peak",
    "settling_time_freq",
    "settling_time_voltage",
    "max_voltage_dev",
    "steady_state_error_freq",
    "steady_state_error_voltage",
    "score",
    "raw_json_path",
    "status",
    "error_message",
)

JD_SWEEP_BEST_COLUMNS = (
    "SCR",
    "disturbance_mag",
    "best_J",
    "best_D",
    "best_score",
    "baseline_J",
    "baseline_D",
    "baseline_score",
    "baseline_regret",
    "baseline_near_optimal_flag",
)

POLICY_TRANSFER_COLUMNS = (
    "SCR",
    "disturbance_mag",
    "one_shot_best_J",
    "one_shot_best_D",
    "closed_loop_best_J",
    "closed_loop_best_D",
    "same_best_params",
    "fixed_baseline_score",
    "closed_loop_oracle_score",
    "gain_scheduled_campaign_metrics",
    "ai_campaign_metrics",
    "conclusion_label",
)

CONCLUSION_BASELINE_NEAR = "baseline_near_closed_loop_optimal"
CONCLUSION_TRANSFER_FAILED = "one_shot_policy_transfer_failed"
CONCLUSION_ADAPTIVE_IMPROVED = "adaptive_policy_improved"
CONCLUSION_INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class ClosedLoopJDSweepCase:
    """One fixed J,D case evaluated in the segmented closed-loop framework."""

    SCR: float
    disturbance_mag: float
    J: float
    D: float
    segment_duration: float = DEFAULT_SEGMENT_DURATION
    disturbance_time: float = DEFAULT_DISTURBANCE_TIME
    sim_time: float = DEFAULT_SIM_TIME
    max_step: float | None = DEFAULT_MAX_STEP

    @property
    def Xg(self) -> float:
        return compute_xg_from_scr(self.SCR)

    @property
    def case_id(self) -> str:
        return make_jd_sweep_case_id(
            SCR=self.SCR,
            disturbance_mag=self.disturbance_mag,
            J=self.J,
            D=self.D,
            segment_duration=self.segment_duration,
            sim_time=self.sim_time,
        )

    def run_kwargs(self) -> Dict[str, Any]:
        return {
            "controller_type": "fixed",
            "SCR": self.SCR,
            "disturbance_mag": self.disturbance_mag,
            "disturbance_time": self.disturbance_time,
            "sim_time": self.sim_time,
            "segment_duration": self.segment_duration,
            "initial_J": self.J,
            "initial_D": self.D,
            "max_step": self.max_step,
        }


@dataclass(frozen=True)
class ClosedLoopJDSweepConfig:
    """Configuration for the Step 16D fixed J,D closed-loop sweep."""

    SCR_list: Sequence[float] = DEFAULT_SCR_LIST
    disturbance_mag_list: Sequence[float] = DEFAULT_DISTURBANCE_MAG_LIST
    J_list: Sequence[float] = DEFAULT_J_LIST
    D_list: Sequence[float] = DEFAULT_D_LIST
    segment_duration: float = DEFAULT_SEGMENT_DURATION
    disturbance_time: float = DEFAULT_DISTURBANCE_TIME
    sim_time: float = DEFAULT_SIM_TIME
    max_step: float | None = DEFAULT_MAX_STEP
    summary_csv: Path | str = DEFAULT_JD_SWEEP_SUMMARY_CSV
    best_csv: Path | str = DEFAULT_JD_SWEEP_BEST_CSV
    raw_dir: Path | str = DEFAULT_JD_SWEEP_RAW_DIR
    limit: int | None = None
    resume: bool = False
    dry_run: bool = False
    project_dir: Path | str = PROJECT_DIR
    reuse_matlab_per_process: bool = False
    case_retries: int = 0
    retry_delay_sec: float = 0.0
    fail_on_case_failure: bool = False
    require_complete_groups_for_best: bool = True


@dataclass(frozen=True)
class PolicyTransferAnalysisResult:
    rows: List[Dict[str, Any]]
    findings_markdown: str


def generate_jd_sweep_cases(
    *,
    SCR_list: Sequence[float] = DEFAULT_SCR_LIST,
    disturbance_mag_list: Sequence[float] = DEFAULT_DISTURBANCE_MAG_LIST,
    J_list: Sequence[float] = DEFAULT_J_LIST,
    D_list: Sequence[float] = DEFAULT_D_LIST,
    segment_duration: float = DEFAULT_SEGMENT_DURATION,
    disturbance_time: float = DEFAULT_DISTURBANCE_TIME,
    sim_time: float = DEFAULT_SIM_TIME,
    max_step: float | None = DEFAULT_MAX_STEP,
) -> List[ClosedLoopJDSweepCase]:
    """Generate the deterministic fixed J,D diagnostic grid."""
    max_step_value = None if max_step is None else _positive_float(max_step, "max_step")
    return [
        ClosedLoopJDSweepCase(
            SCR=_positive_float(SCR, "SCR"),
            disturbance_mag=_nonnegative_float(disturbance_mag, "disturbance_mag"),
            J=_positive_float(J, "J"),
            D=_nonnegative_float(D, "D"),
            segment_duration=_positive_float(segment_duration, "segment_duration"),
            disturbance_time=_nonnegative_float(disturbance_time, "disturbance_time"),
            sim_time=_positive_float(sim_time, "sim_time"),
            max_step=max_step_value,
        )
        for SCR in SCR_list
        for disturbance_mag in disturbance_mag_list
        for J in J_list
        for D in D_list
    ]


def limit_jd_sweep_cases(
    cases: Iterable[ClosedLoopJDSweepCase],
    limit: int | None,
) -> List[ClosedLoopJDSweepCase]:
    case_list = list(cases)
    if limit is None:
        return case_list
    if limit < 0:
        raise ValueError("limit must be >= 0.")
    return case_list[:limit]


def planned_jd_sweep_cases(config: ClosedLoopJDSweepConfig) -> List[ClosedLoopJDSweepCase]:
    cases = generate_jd_sweep_cases(
        SCR_list=config.SCR_list,
        disturbance_mag_list=config.disturbance_mag_list,
        J_list=config.J_list,
        D_list=config.D_list,
        segment_duration=config.segment_duration,
        disturbance_time=config.disturbance_time,
        sim_time=config.sim_time,
        max_step=config.max_step,
    )
    return limit_jd_sweep_cases(cases, config.limit)


def plan_closed_loop_jd_sweep(config: ClosedLoopJDSweepConfig) -> Dict[str, Any]:
    cases = planned_jd_sweep_cases(config)
    raw_dir = Path(config.raw_dir)
    return {
        "status": "dry_run",
        "case_count": len(cases),
        "cases": [
            {
                "case_id": case.case_id,
                "SCR": case.SCR,
                "Xg": case.Xg,
                "disturbance_mag": case.disturbance_mag,
                "J": case.J,
                "D": case.D,
                "segment_duration": case.segment_duration,
                "disturbance_time": case.disturbance_time,
                "sim_time": case.sim_time,
                "max_step": case.max_step,
                "raw_json_path": str(default_jd_sweep_raw_json_path(case, raw_dir)),
            }
            for case in cases
        ],
        "raw_dir": str(raw_dir),
        "summary_csv": str(config.summary_csv),
        "best_csv": str(config.best_csv),
    }


def run_closed_loop_jd_sweep(
    config: ClosedLoopJDSweepConfig,
    *,
    piecewise_runner: Callable[..., Mapping[str, Any]] = run_piecewise_closed_loop,
    segment_runner_factory: Callable[..., Any] = MatlabSegmentRunner,
) -> Dict[str, Any]:
    """Run the fixed J,D diagnostic sweep or return a dry-run plan."""
    cases = planned_jd_sweep_cases(config)
    raw_dir = Path(config.raw_dir)
    summary_csv = Path(config.summary_csv)
    best_csv = Path(config.best_csv)
    case_retries = _nonnegative_int(config.case_retries, "case_retries")
    retry_delay_sec = _nonnegative_float(config.retry_delay_sec, "retry_delay_sec")
    expected_group_size = len(config.J_list) * len(config.D_list)

    if config.dry_run:
        return plan_closed_loop_jd_sweep(config)

    raw_dir.mkdir(parents=True, exist_ok=True)
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    best_csv.parent.mkdir(parents=True, exist_ok=True)

    shared_segment_runner: Any | None = None

    def ensure_shared_segment_runner() -> Any:
        nonlocal shared_segment_runner
        if shared_segment_runner is None:
            shared_segment_runner = segment_runner_factory(
                project_dir=Path(config.project_dir),
                max_step=config.max_step,
            )
        return shared_segment_runner

    def close_shared_segment_runner() -> None:
        nonlocal shared_segment_runner
        if shared_segment_runner is not None and hasattr(shared_segment_runner, "close"):
            shared_segment_runner.close()
        shared_segment_runner = None

    rows: List[Dict[str, Any]] = []
    try:
        for case in cases:
            raw_json_path = default_jd_sweep_raw_json_path(case, raw_dir)
            if config.resume and raw_json_path.exists():
                rows.append(_resume_jd_sweep_case(case, raw_json_path))
                continue

            rows.append(
                _run_jd_sweep_case_with_retries(
                    case=case,
                    raw_json_path=raw_json_path,
                    project_dir=Path(config.project_dir),
                    piecewise_runner=piecewise_runner,
                    case_retries=case_retries,
                    retry_delay_sec=retry_delay_sec,
                    reuse_matlab_per_process=config.reuse_matlab_per_process,
                    ensure_shared_segment_runner=ensure_shared_segment_runner,
                    close_shared_segment_runner=close_shared_segment_runner,
                )
            )
    finally:
        close_shared_segment_runner()

    scored_rows = score_closed_loop_jd_sweep_rows(rows)
    best_rows = select_closed_loop_jd_best_params(
        scored_rows,
        expected_group_size=(
            expected_group_size if config.require_complete_groups_for_best else None
        ),
    )
    write_jd_sweep_summary_csv(summary_csv, scored_rows)
    write_jd_sweep_best_params_csv(best_csv, best_rows)

    failed_count = sum(1 for row in scored_rows if _status(row) != "success")
    return {
        "status": "completed_with_failures" if failed_count else "success",
        "case_count": len(cases),
        "summary_rows": scored_rows,
        "best_rows": best_rows,
        "failed_count": failed_count,
        "summary_csv": str(summary_csv),
        "best_csv": str(best_csv),
        "raw_dir": str(raw_dir),
    }


def default_jd_sweep_raw_json_path(
    case: ClosedLoopJDSweepCase,
    raw_dir: Path | str = DEFAULT_JD_SWEEP_RAW_DIR,
) -> Path:
    return Path(raw_dir) / f"{case.case_id}.json"


def make_jd_sweep_case_id(
    *,
    SCR: float,
    disturbance_mag: float,
    J: float,
    D: float,
    segment_duration: float,
    sim_time: float,
) -> str:
    return (
        "closed_loop_jd_sweep"
        f"__SCR_{_format_id_value(SCR)}"
        f"__dmag_{_format_id_value(disturbance_mag)}"
        f"__J_{_format_id_value(J)}"
        f"__D_{_format_id_value(D)}"
        f"__seg_{_format_id_value(segment_duration)}"
        f"__sim_{_format_id_value(sim_time)}"
    )


def score_closed_loop_jd_sweep_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    nan_penalty: float = DEFAULT_NAN_PENALTY,
) -> List[Dict[str, Any]]:
    """Score successful rows after min-max normalization within each group."""
    output_rows = [_ordered_jd_summary_row(row) for row in rows]
    for row in output_rows:
        row["score"] = ""

    groups: Dict[Tuple[float, float], List[int]] = {}
    for index, row in enumerate(output_rows):
        if _status(row) != "success":
            continue
        key = _scr_disturbance_key(row)
        if key is None:
            continue
        groups.setdefault(key, []).append(index)

    for indices in groups.values():
        values_by_component: Dict[str, List[Optional[float]]] = {
            component: [] for component in JD_SWEEP_SCORE_COMPONENT_COLUMNS
        }
        for index in indices:
            values = _jd_score_objective_values(output_rows[index])
            for component in JD_SWEEP_SCORE_COMPONENT_COLUMNS:
                values_by_component[component].append(values[component])

        normalized_by_component = {
            component: min_max_normalize(values, nan_penalty=nan_penalty)
            for component, values in values_by_component.items()
        }
        for position, index in enumerate(indices):
            score = 0.0
            for component in JD_SWEEP_SCORE_COMPONENT_COLUMNS:
                score += JD_SWEEP_SCORE_WEIGHTS[component] * normalized_by_component[
                    component
                ][position]
            output_rows[index]["score"] = float(score)

    return [_ordered_jd_summary_row(row) for row in output_rows]


def select_closed_loop_jd_best_params(
    rows: Sequence[Mapping[str, Any]],
    *,
    baseline_J: float = DEFAULT_BASELINE_J,
    baseline_D: float = DEFAULT_BASELINE_D,
    expected_group_size: int | None = None,
) -> List[Dict[str, Any]]:
    """Select best fixed J,D per SCR/disturbance and compare the baseline.

    The near-optimal flag is true when absolute regret is <= 0.01, or when the
    relative regret against a positive oracle score is <= 5 percent.
    """
    baseline_j = _positive_float(baseline_J, "baseline_J")
    baseline_d = _nonnegative_float(baseline_D, "baseline_D")
    expected_size = (
        None
        if expected_group_size is None
        else _positive_int(expected_group_size, "expected_group_size")
    )
    grouped_indices: Dict[Tuple[float, float], List[int]] = {}
    row_list = [dict(row) for row in rows]

    for index, row in enumerate(row_list):
        if _status(row) != "success":
            continue
        if parse_optional_float(row.get("score")) is None:
            continue
        key = _scr_disturbance_key(row)
        if key is not None:
            grouped_indices.setdefault(key, []).append(index)

    best_rows: List[Dict[str, Any]] = []
    for group_key in sorted(grouped_indices):
        indices = grouped_indices[group_key]
        if expected_size is not None and len(indices) != expected_size:
            continue
        best_index = min(
            indices,
            key=lambda i: (
                float(parse_optional_float(row_list[i].get("score"))),
                float(parse_optional_float(row_list[i].get("J"))),
                float(parse_optional_float(row_list[i].get("D"))),
                i,
            ),
        )
        best = row_list[best_index]
        best_score = parse_optional_float(best.get("score"))

        baseline = find_baseline_row(
            [row_list[i] for i in indices],
            baseline_J=baseline_j,
            baseline_D=baseline_d,
        )
        baseline_score = None if baseline is None else parse_optional_float(baseline.get("score"))
        regret = (
            None
            if baseline_score is None or best_score is None
            else float(baseline_score - best_score)
        )
        near_optimal = baseline_near_optimal_flag(
            best_score=best_score,
            baseline_score=baseline_score,
        )

        row = {
            "SCR": group_key[0],
            "disturbance_mag": group_key[1],
            "best_J": _csv_float(best.get("J")),
            "best_D": _csv_float(best.get("D")),
            "best_score": _csv_float(best_score),
            "baseline_J": baseline_j,
            "baseline_D": baseline_d,
            "baseline_score": _csv_float(baseline_score),
            "baseline_regret": _csv_float(regret),
            "baseline_near_optimal_flag": near_optimal,
        }
        best_rows.append(_ordered_jd_best_row(row))

    return best_rows


def find_baseline_row(
    rows: Sequence[Mapping[str, Any]],
    *,
    baseline_J: float = DEFAULT_BASELINE_J,
    baseline_D: float = DEFAULT_BASELINE_D,
    tolerance: float = 1e-9,
) -> Mapping[str, Any] | None:
    baseline_j = _positive_float(baseline_J, "baseline_J")
    baseline_d = _nonnegative_float(baseline_D, "baseline_D")
    for row in rows:
        if _status(row) != "success":
            continue
        j_value = parse_optional_float(row.get("J"))
        d_value = parse_optional_float(row.get("D"))
        if j_value is None or d_value is None:
            continue
        if math.isclose(j_value, baseline_j, rel_tol=0.0, abs_tol=tolerance) and math.isclose(
            d_value,
            baseline_d,
            rel_tol=0.0,
            abs_tol=tolerance,
        ):
            return row
    return None


def baseline_near_optimal_flag(
    *,
    best_score: Any,
    baseline_score: Any,
    absolute_threshold: float = 0.01,
    relative_threshold: float = 0.05,
) -> bool:
    best = parse_optional_float(best_score)
    baseline = parse_optional_float(baseline_score)
    if best is None or baseline is None:
        return False
    regret = baseline - best
    if regret <= float(absolute_threshold):
        return True
    if best > 1e-12 and regret / abs(best) <= float(relative_threshold):
        return True
    return False


def write_jd_sweep_summary_csv(
    path: Path | str,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    _write_csv(Path(path), JD_SWEEP_SUMMARY_COLUMNS, rows)


def write_jd_sweep_best_params_csv(
    path: Path | str,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    _write_csv(Path(path), JD_SWEEP_BEST_COLUMNS, rows)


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


def analyze_policy_transfer(
    *,
    one_shot_best_csv: Path | str = DEFAULT_ONE_SHOT_BEST_CSV,
    closed_loop_best_csv: Path | str = DEFAULT_JD_SWEEP_BEST_CSV,
    closed_loop_sweep_summary_csv: Path | str = DEFAULT_JD_SWEEP_SUMMARY_CSV,
    campaign_summary_csv: Path | str = DEFAULT_CAMPAIGN_SUMMARY_CSV,
    policy_comparison_csv: Path | str = DEFAULT_POLICY_COMPARISON_CSV,
    output_csv: Path | str = DEFAULT_TRANSFER_DIAGNOSTICS_CSV,
    output_md: Path | str = DEFAULT_TRANSFER_FINDINGS_MD,
) -> PolicyTransferAnalysisResult:
    one_shot_rows, _ = read_csv_rows(one_shot_best_csv)
    closed_loop_best_rows, _ = read_csv_rows(closed_loop_best_csv)
    sweep_rows, _ = read_csv_rows(closed_loop_sweep_summary_csv)
    campaign_rows, _ = read_csv_rows(campaign_summary_csv)
    comparison_rows, _ = read_csv_rows(policy_comparison_csv)

    rows = compute_policy_transfer_diagnostics(
        one_shot_best_rows=one_shot_rows,
        closed_loop_best_rows=closed_loop_best_rows,
        closed_loop_sweep_rows=sweep_rows,
        campaign_summary_rows=campaign_rows,
        policy_comparison_rows=comparison_rows,
    )
    markdown = render_policy_transfer_findings(rows)
    _write_csv(Path(output_csv), POLICY_TRANSFER_COLUMNS, rows)
    Path(output_md).parent.mkdir(parents=True, exist_ok=True)
    Path(output_md).write_text(markdown, encoding="utf-8")
    return PolicyTransferAnalysisResult(rows=rows, findings_markdown=markdown)


def compute_policy_transfer_diagnostics(
    *,
    one_shot_best_rows: Sequence[Mapping[str, Any]],
    closed_loop_best_rows: Sequence[Mapping[str, Any]],
    closed_loop_sweep_rows: Sequence[Mapping[str, Any]],
    campaign_summary_rows: Sequence[Mapping[str, Any]],
    policy_comparison_rows: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    one_shot_index = _best_param_index(one_shot_best_rows)
    closed_loop_index = _best_param_index(closed_loop_best_rows)
    campaign_index = _campaign_summary_index(campaign_summary_rows)
    comparison_index = _policy_comparison_index(policy_comparison_rows)
    all_keys = sorted(set(one_shot_index) | set(closed_loop_index))

    diagnostics: List[Dict[str, Any]] = []
    for key in all_keys:
        one_shot = one_shot_index.get(key, {})
        closed_loop = closed_loop_index.get(key, {})
        scr, dmag = key
        one_shot_j = parse_optional_float(one_shot.get("best_J"))
        one_shot_d = parse_optional_float(one_shot.get("best_D"))
        closed_loop_j = parse_optional_float(closed_loop.get("best_J"))
        closed_loop_d = parse_optional_float(closed_loop.get("best_D"))
        same_params = same_jd_params(
            one_shot_j,
            one_shot_d,
            closed_loop_j,
            closed_loop_d,
        )

        fixed_baseline_score = parse_optional_float(closed_loop.get("baseline_score"))
        oracle_score = parse_optional_float(
            _first_present(closed_loop, ("best_score", "score"))
        )
        static_policy_row = lookup_static_policy_sweep_row(
            closed_loop_sweep_rows,
            SCR=scr,
            disturbance_mag=dmag,
            J=one_shot_j,
            D=one_shot_d,
        )
        gain_campaign = campaign_index.get((scr, dmag, "gain_scheduled"))
        ai_campaign = campaign_index.get((scr, dmag, "ai"))
        gain_comparison = comparison_index.get((scr, dmag, "gain_scheduled"))
        ai_comparison = comparison_index.get((scr, dmag, "ai"))

        gain_metrics = campaign_metrics_blob(
            campaign_row=gain_campaign,
            comparison_row=gain_comparison,
            static_policy_row=static_policy_row,
            oracle_row=closed_loop,
            policy_J=one_shot_j,
            policy_D=one_shot_d,
        )
        ai_metrics = campaign_metrics_blob(
            campaign_row=ai_campaign,
            comparison_row=ai_comparison,
        )
        conclusion = assign_conclusion_label(
            closed_loop_best_row=closed_loop,
            same_best_params=same_params,
            static_policy_row=static_policy_row,
            gain_scheduled_comparison_row=gain_comparison,
        )

        diagnostics.append(
            _ordered_policy_transfer_row(
                {
                    "SCR": scr,
                    "disturbance_mag": dmag,
                    "one_shot_best_J": _csv_float(one_shot_j),
                    "one_shot_best_D": _csv_float(one_shot_d),
                    "closed_loop_best_J": _csv_float(closed_loop_j),
                    "closed_loop_best_D": _csv_float(closed_loop_d),
                    "same_best_params": same_params,
                    "fixed_baseline_score": _csv_float(fixed_baseline_score),
                    "closed_loop_oracle_score": _csv_float(oracle_score),
                    "gain_scheduled_campaign_metrics": _json_cell(gain_metrics),
                    "ai_campaign_metrics": _json_cell(ai_metrics),
                    "conclusion_label": conclusion,
                }
            )
        )
    return diagnostics


def lookup_static_policy_sweep_row(
    rows: Sequence[Mapping[str, Any]],
    *,
    SCR: Any,
    disturbance_mag: Any,
    J: Any,
    D: Any,
    tolerance: float = 1e-9,
) -> Mapping[str, Any] | None:
    """Find the successful fixed run using a policy-recommended J,D from t=0."""
    scr = parse_optional_float(SCR)
    dmag = parse_optional_float(disturbance_mag)
    j_value = parse_optional_float(J)
    d_value = parse_optional_float(D)
    if None in (scr, dmag, j_value, d_value):
        return None

    for row in rows:
        if _status(row) != "success":
            continue
        if _float_matches(row.get("SCR"), scr, tolerance) and _float_matches(
            row.get("disturbance_mag"),
            dmag,
            tolerance,
        ) and _float_matches(row.get("J"), j_value, tolerance) and _float_matches(
            row.get("D"),
            d_value,
            tolerance,
        ):
            return row
    return None


def same_jd_params(
    one_shot_J: Any,
    one_shot_D: Any,
    closed_loop_J: Any,
    closed_loop_D: Any,
    *,
    tolerance: float = 1e-9,
) -> bool:
    one_j = parse_optional_float(one_shot_J)
    one_d = parse_optional_float(one_shot_D)
    closed_j = parse_optional_float(closed_loop_J)
    closed_d = parse_optional_float(closed_loop_D)
    if None in (one_j, one_d, closed_j, closed_d):
        return False
    return math.isclose(one_j, closed_j, rel_tol=0.0, abs_tol=tolerance) and math.isclose(
        one_d,
        closed_d,
        rel_tol=0.0,
        abs_tol=tolerance,
    )


def assign_conclusion_label(
    *,
    closed_loop_best_row: Mapping[str, Any],
    same_best_params: bool,
    static_policy_row: Mapping[str, Any] | None,
    gain_scheduled_comparison_row: Mapping[str, Any] | None,
    absolute_regret_threshold: float = 0.01,
) -> str:
    if _bool_value(closed_loop_best_row.get("baseline_near_optimal_flag")):
        return CONCLUSION_BASELINE_NEAR
    if adaptive_policy_improved(gain_scheduled_comparison_row):
        return CONCLUSION_ADAPTIVE_IMPROVED

    best_score = parse_optional_float(
        _first_present(closed_loop_best_row, ("best_score", "score"))
    )
    static_score = None if static_policy_row is None else parse_optional_float(
        static_policy_row.get("score")
    )
    static_regret = (
        None
        if best_score is None or static_score is None
        else float(static_score - best_score)
    )
    if (
        not same_best_params
        and static_regret is not None
        and static_regret > absolute_regret_threshold
    ):
        return CONCLUSION_TRANSFER_FAILED
    if not same_best_params and campaign_worse_than_fixed(gain_scheduled_comparison_row):
        return CONCLUSION_TRANSFER_FAILED
    return CONCLUSION_INCONCLUSIVE


def adaptive_policy_improved(
    comparison_row: Mapping[str, Any] | None,
    *,
    tolerance: float = 1e-12,
) -> bool:
    if comparison_row is None or _status(comparison_row) != "success":
        return False
    deltas = _comparison_deltas(comparison_row)
    if not deltas:
        return False
    return all(delta <= tolerance for delta in deltas) and any(
        delta < -tolerance for delta in deltas
    )


def campaign_worse_than_fixed(
    comparison_row: Mapping[str, Any] | None,
    *,
    tolerance: float = 1e-12,
) -> bool:
    if comparison_row is None or _status(comparison_row) != "success":
        return False
    return any(delta > tolerance for delta in _comparison_deltas(comparison_row))


def campaign_metrics_blob(
    *,
    campaign_row: Mapping[str, Any] | None,
    comparison_row: Mapping[str, Any] | None,
    static_policy_row: Mapping[str, Any] | None = None,
    oracle_row: Mapping[str, Any] | None = None,
    policy_J: Any = None,
    policy_D: Any = None,
) -> Dict[str, Any]:
    blob: Dict[str, Any] = {}
    if campaign_row is not None:
        blob["campaign"] = _compact_metric_record(campaign_row)
    if comparison_row is not None:
        blob["comparison_vs_fixed"] = _compact_comparison_record(comparison_row)
    if static_policy_row is not None:
        blob["static_policy_from_t0"] = {
            "J": _csv_float(policy_J),
            "D": _csv_float(policy_D),
            "score": _csv_float(static_policy_row.get("score")),
            "rocof_abs_max": _csv_float(static_policy_row.get("rocof_abs_max")),
            "nadir_deviation": _csv_float(static_policy_row.get("nadir_deviation")),
            "settling_time_freq": _csv_float(static_policy_row.get("settling_time_freq")),
            "max_voltage_dev": _csv_float(static_policy_row.get("max_voltage_dev")),
            "raw_json_path": str(static_policy_row.get("raw_json_path", "")),
            "status": _status(static_policy_row),
        }
    if oracle_row is not None:
        blob["closed_loop_oracle_fixed"] = {
            "J": _csv_float(oracle_row.get("best_J")),
            "D": _csv_float(oracle_row.get("best_D")),
            "score": _csv_float(_first_present(oracle_row, ("best_score", "score"))),
        }
    return blob


def render_policy_transfer_findings(rows: Sequence[Mapping[str, Any]]) -> str:
    counts: Dict[str, int] = {}
    same_count = 0
    baseline_near_count = 0
    for row in rows:
        label = str(row.get("conclusion_label", CONCLUSION_INCONCLUSIVE))
        counts[label] = counts.get(label, 0) + 1
        if _bool_value(row.get("same_best_params")):
            same_count += 1
        if label == CONCLUSION_BASELINE_NEAR:
            baseline_near_count += 1

    lines = [
        "# Policy Transfer Diagnostics",
        "",
        f"- Cases analyzed: {len(rows)}",
        f"- One-shot and closed-loop best parameters match: {same_count}",
        f"- Baseline near closed-loop optimal: {baseline_near_count}",
    ]
    for label in (
        CONCLUSION_BASELINE_NEAR,
        CONCLUSION_TRANSFER_FAILED,
        CONCLUSION_ADAPTIVE_IMPROVED,
        CONCLUSION_INCONCLUSIVE,
    ):
        lines.append(f"- {label}: {counts.get(label, 0)}")
    lines.extend(
        [
            "",
            "Interpretation rule:",
            (
                "- Baseline near-optimal uses the Step 16D closed-loop fixed sweep "
                "regret threshold: absolute regret <= 0.01, or relative regret <= 5% "
                "when the oracle score is positive."
            ),
            (
                "- Static-policy transfer is read from the fixed J,D sweep when the "
                "one-shot policy-recommended J,D exists there; this analysis does not "
                "rerun MATLAB."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def parse_optional_float(value: Any) -> Optional[float]:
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


def _run_jd_sweep_case(
    *,
    case: ClosedLoopJDSweepCase,
    raw_json_path: Path,
    project_dir: Path,
    piecewise_runner: Callable[..., Mapping[str, Any]],
    segment_runner: Any | None = None,
) -> Dict[str, Any]:
    try:
        with tempfile.TemporaryDirectory(prefix="closed_loop_jd_sweep_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            run_args = {
                **case.run_kwargs(),
                "raw_output": raw_json_path,
                "action_log_csv": tmp_path / "actions.csv",
                "comparison_csv": tmp_path / "comparison.csv",
                "dry_run": False,
                "project_dir": project_dir,
            }
            if segment_runner is not None:
                run_args["segment_runner"] = segment_runner
            outcome = dict(piecewise_runner(**run_args))
    except Exception as exc:
        return format_jd_sweep_failed_row(case, raw_json_path, str(exc))

    if outcome.get("status") != "success":
        return format_jd_sweep_failed_row(
            case,
            raw_json_path,
            str(outcome.get("error_message", "")),
        )
    result = outcome.get("result")
    if not isinstance(result, Mapping):
        return format_jd_sweep_failed_row(
            case,
            raw_json_path,
            "Piecewise runner returned success without a result mapping.",
        )

    result_dict = dict(result)
    meta = dict(result_dict.get("meta", {}))
    meta["case_id"] = case.case_id
    meta["J"] = case.J
    meta["D"] = case.D
    meta["J_initial"] = case.J
    meta["D_initial"] = case.D
    result_dict["meta"] = meta
    save_result_json(result_dict, str(raw_json_path))
    metrics = dict(outcome.get("metrics", {})) or compute_metrics(result_dict)
    return format_jd_sweep_success_row(case, result_dict, metrics, raw_json_path)


def _run_jd_sweep_case_with_retries(
    *,
    case: ClosedLoopJDSweepCase,
    raw_json_path: Path,
    project_dir: Path,
    piecewise_runner: Callable[..., Mapping[str, Any]],
    case_retries: int,
    retry_delay_sec: float,
    reuse_matlab_per_process: bool,
    ensure_shared_segment_runner: Callable[[], Any],
    close_shared_segment_runner: Callable[[], None],
) -> Dict[str, Any]:
    max_attempts = case_retries + 1
    attempt_errors: list[str] = []

    for attempt in range(1, max_attempts + 1):
        try:
            segment_runner = (
                ensure_shared_segment_runner() if reuse_matlab_per_process else None
            )
            if segment_runner is not None:
                _reset_segment_runner_case_state(segment_runner)
            row = _run_jd_sweep_case(
                case=case,
                raw_json_path=raw_json_path,
                project_dir=project_dir,
                piecewise_runner=piecewise_runner,
                segment_runner=segment_runner,
            )
        except Exception as exc:
            row = format_jd_sweep_failed_row(case, raw_json_path, str(exc))

        if _status(row) == "success":
            return row

        error_message = str(row.get("error_message", ""))
        attempt_errors.append(error_message)
        if attempt >= max_attempts or not is_transient_jd_sweep_error(error_message):
            if reuse_matlab_per_process:
                close_shared_segment_runner()
            return _with_attempt_diagnostics(row, attempt, attempt_errors)

        if reuse_matlab_per_process:
            close_shared_segment_runner()
        if retry_delay_sec > 0:
            time.sleep(retry_delay_sec)

    return _with_attempt_diagnostics(row, max_attempts, attempt_errors)


def is_transient_jd_sweep_error(error_message: Any) -> bool:
    text = str(error_message).lower()
    transient_patterns = (
        "matlab license",
        "license error",
        "licensing shutdown",
        "unable to launch mvm server",
        "failed to start matlab engine",
        "time axis t_out is empty after extraction",
    )
    return any(pattern in text for pattern in transient_patterns)


def _reset_segment_runner_case_state(segment_runner: Any) -> None:
    reset = getattr(segment_runner, "reset_case_state", None)
    if reset is None:
        raise RuntimeError(
            "Reusable segment runner does not provide reset_case_state()."
        )
    reset()


def _with_attempt_diagnostics(
    row: Mapping[str, Any],
    attempts: int,
    attempt_errors: Sequence[str],
) -> Dict[str, Any]:
    output = dict(row)
    original = str(output.get("error_message", "")).strip()
    previous = [
        str(message).strip()
        for message in attempt_errors[:-1]
        if str(message).strip()
    ]
    prefix = f"[attempts={attempts}]"
    if previous:
        output["error_message"] = (
            f"{prefix} {original} | previous_attempt_errors="
            + " || ".join(previous)
        )
    else:
        output["error_message"] = f"{prefix} {original}".strip()
    return _ordered_jd_summary_row(output)


def _resume_jd_sweep_case(
    case: ClosedLoopJDSweepCase,
    raw_json_path: Path,
) -> Dict[str, Any]:
    try:
        result = load_result_json(str(raw_json_path))
        metrics = compute_metrics(result)
        return format_jd_sweep_success_row(case, result, metrics, raw_json_path)
    except Exception as exc:
        return format_jd_sweep_failed_row(
            case,
            raw_json_path,
            f"Resume raw JSON exists but could not be used: {exc}",
        )


def format_jd_sweep_success_row(
    case: ClosedLoopJDSweepCase,
    result: Mapping[str, Any],
    metrics: Mapping[str, Any],
    raw_json_path: Path,
) -> Dict[str, Any]:
    meta = result.get("meta", {}) if isinstance(result.get("meta", {}), Mapping) else {}
    nadir = metrics["nadir"]
    row = _base_jd_summary_row(case, meta=meta, raw_json_path=raw_json_path)
    row.update(
        {
            "rocof_abs_max": metrics["rocof_abs_max"],
            "nadir": nadir,
            "nadir_deviation": abs(FREQUENCY_REFERENCE_HZ - float(nadir)),
            "freq_peak": metrics["freq_peak"],
            "settling_time_freq": metrics["settling_time_freq"],
            "settling_time_voltage": metrics["settling_time_voltage"],
            "max_voltage_dev": metrics["max_voltage_dev"],
            "steady_state_error_freq": metrics["steady_state_error_freq"],
            "steady_state_error_voltage": metrics["steady_state_error_voltage"],
            "status": "success",
            "error_message": "",
        }
    )
    return _ordered_jd_summary_row(row)


def format_jd_sweep_failed_row(
    case: ClosedLoopJDSweepCase,
    raw_json_path: Path,
    error_message: str,
) -> Dict[str, Any]:
    row = _base_jd_summary_row(case, meta={}, raw_json_path=raw_json_path)
    row["status"] = "failed"
    row["error_message"] = str(error_message)
    return _ordered_jd_summary_row(row)


def _base_jd_summary_row(
    case: ClosedLoopJDSweepCase,
    *,
    meta: Mapping[str, Any],
    raw_json_path: Path,
) -> Dict[str, Any]:
    row = {column: "" for column in JD_SWEEP_SUMMARY_COLUMNS}
    row.update(
        {
            "case_id": case.case_id,
            "SCR": _value_or_default(meta.get("SCR"), case.SCR),
            "Xg": _value_or_default(meta.get("Xg"), case.Xg),
            "disturbance_mag": _value_or_default(
                meta.get("disturbance_mag"),
                case.disturbance_mag,
            ),
            "J": _value_or_default(meta.get("J"), case.J),
            "D": _value_or_default(meta.get("D"), case.D),
            "segment_duration": _value_or_default(
                meta.get("segment_duration"),
                case.segment_duration,
            ),
            "raw_json_path": str(raw_json_path),
        }
    )
    return row


def _jd_score_objective_values(row: Mapping[str, Any]) -> Dict[str, Optional[float]]:
    nadir_deviation = parse_optional_float(row.get("nadir_deviation"))
    if nadir_deviation is None:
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


def _best_param_index(
    rows: Sequence[Mapping[str, Any]],
) -> Dict[Tuple[float, float], Mapping[str, Any]]:
    index: Dict[Tuple[float, float], Mapping[str, Any]] = {}
    for row in rows:
        key = _scr_disturbance_key(row)
        if key is not None:
            index[key] = row
    return index


def _campaign_summary_index(
    rows: Sequence[Mapping[str, Any]],
) -> Dict[Tuple[float, float, str], Mapping[str, Any]]:
    index: Dict[Tuple[float, float, str], Mapping[str, Any]] = {}
    for row in rows:
        key = _scr_disturbance_key(row)
        controller = str(row.get("controller_type", "")).strip().lower()
        if key is not None and controller:
            index[(key[0], key[1], controller)] = row
    return index


def _policy_comparison_index(
    rows: Sequence[Mapping[str, Any]],
) -> Dict[Tuple[float, float, str], Mapping[str, Any]]:
    return _campaign_summary_index(rows)


def _scr_disturbance_key(row: Mapping[str, Any]) -> Tuple[float, float] | None:
    scr = parse_optional_float(row.get("SCR"))
    dmag = parse_optional_float(row.get("disturbance_mag"))
    if scr is None or dmag is None:
        return None
    return (round(scr, 12), round(dmag, 12))


def _comparison_deltas(row: Mapping[str, Any]) -> List[float]:
    columns = (
        "delta_rocof_abs_max_vs_fixed",
        "delta_nadir_deviation_vs_fixed",
        "delta_settling_time_freq_vs_fixed",
        "delta_max_voltage_dev_vs_fixed",
    )
    deltas: List[float] = []
    for column in columns:
        value = parse_optional_float(row.get(column))
        if value is not None:
            deltas.append(value)
    return deltas


def _compact_metric_record(row: Mapping[str, Any]) -> Dict[str, Any]:
    nadir = parse_optional_float(row.get("nadir"))
    return {
        "status": _status(row),
        "rocof_abs_max": _csv_float(row.get("rocof_abs_max")),
        "nadir": _csv_float(nadir),
        "nadir_deviation": "" if nadir is None else abs(FREQUENCY_REFERENCE_HZ - nadir),
        "settling_time_freq": _csv_float(row.get("settling_time_freq")),
        "max_voltage_dev": _csv_float(row.get("max_voltage_dev")),
        "raw_json_path": str(row.get("raw_json_path", "")),
        "error_message": str(row.get("error_message", "")),
    }


def _compact_comparison_record(row: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "status": _status(row),
        "delta_rocof_abs_max_vs_fixed": _csv_float(
            row.get("delta_rocof_abs_max_vs_fixed")
        ),
        "delta_nadir_deviation_vs_fixed": _csv_float(
            row.get("delta_nadir_deviation_vs_fixed")
        ),
        "delta_settling_time_freq_vs_fixed": _csv_float(
            row.get("delta_settling_time_freq_vs_fixed")
        ),
        "delta_max_voltage_dev_vs_fixed": _csv_float(
            row.get("delta_max_voltage_dev_vs_fixed")
        ),
        "error_message": str(row.get("error_message", "")),
    }


def _ordered_jd_summary_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    return {column: row.get(column, "") for column in JD_SWEEP_SUMMARY_COLUMNS}


def _ordered_jd_best_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    return {column: row.get(column, "") for column in JD_SWEEP_BEST_COLUMNS}


def _ordered_policy_transfer_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    return {column: row.get(column, "") for column in POLICY_TRANSFER_COLUMNS}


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


def _status(row: Mapping[str, Any]) -> str:
    return str(row.get("status", "")).strip().lower()


def _float_matches(value: Any, target: float, tolerance: float) -> bool:
    parsed = parse_optional_float(value)
    return parsed is not None and math.isclose(
        parsed,
        float(target),
        rel_tol=0.0,
        abs_tol=tolerance,
    )


def _bool_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y"}


def _json_cell(value: Mapping[str, Any]) -> str:
    return json.dumps(dict(value), sort_keys=True, separators=(",", ":"))


def _csv_float(value: Any) -> Any:
    parsed = parse_optional_float(value)
    return "" if parsed is None else parsed


def _value_or_default(value: Any, default: Any) -> Any:
    return default if value is None else value


def _first_present(row: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return value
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


def _positive_int(value: Any, name: str) -> int:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer.")
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    if number <= 0:
        raise ValueError(f"{name} must be > 0.")
    return number


def _nonnegative_int(value: Any, name: str) -> int:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} must be a nonnegative integer.")
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a nonnegative integer.") from exc
    if number < 0:
        raise ValueError(f"{name} must be >= 0.")
    return number


def _format_id_value(value: float) -> str:
    return f"{float(value):.4f}".replace("-", "m").replace(".", "p")


__all__ = [
    "CONCLUSION_ADAPTIVE_IMPROVED",
    "CONCLUSION_BASELINE_NEAR",
    "CONCLUSION_INCONCLUSIVE",
    "CONCLUSION_TRANSFER_FAILED",
    "DEFAULT_BASELINE_D",
    "DEFAULT_BASELINE_J",
    "DEFAULT_JD_SWEEP_BEST_CSV",
    "DEFAULT_JD_SWEEP_RAW_DIR",
    "DEFAULT_JD_SWEEP_SUMMARY_CSV",
    "DEFAULT_TRANSFER_DIAGNOSTICS_CSV",
    "DEFAULT_TRANSFER_FINDINGS_MD",
    "JD_SWEEP_BEST_COLUMNS",
    "JD_SWEEP_SCORE_COMPONENT_COLUMNS",
    "JD_SWEEP_SUMMARY_COLUMNS",
    "POLICY_TRANSFER_COLUMNS",
    "ClosedLoopJDSweepCase",
    "ClosedLoopJDSweepConfig",
    "PolicyTransferAnalysisResult",
    "adaptive_policy_improved",
    "analyze_policy_transfer",
    "assign_conclusion_label",
    "baseline_near_optimal_flag",
    "campaign_metrics_blob",
    "campaign_worse_than_fixed",
    "compute_policy_transfer_diagnostics",
    "default_jd_sweep_raw_json_path",
    "find_baseline_row",
    "format_jd_sweep_failed_row",
    "format_jd_sweep_success_row",
    "generate_jd_sweep_cases",
    "limit_jd_sweep_cases",
    "lookup_static_policy_sweep_row",
    "make_jd_sweep_case_id",
    "parse_optional_float",
    "plan_closed_loop_jd_sweep",
    "planned_jd_sweep_cases",
    "render_policy_transfer_findings",
    "run_closed_loop_jd_sweep",
    "same_jd_params",
    "score_closed_loop_jd_sweep_rows",
    "select_closed_loop_jd_best_params",
    "write_jd_sweep_best_params_csv",
    "write_jd_sweep_summary_csv",
]
