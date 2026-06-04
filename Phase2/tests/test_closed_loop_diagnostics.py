import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping

import pytest

from vsm_sim.api import save_result_json
from vsm_sim.api import SCR_MAPPING_ASSUMPTION
from vsm_sim.closed_loop_diagnostics import (
    CONCLUSION_ADAPTIVE_IMPROVED,
    CONCLUSION_BASELINE_NEAR,
    CONCLUSION_INCONCLUSIVE,
    CONCLUSION_TRANSFER_FAILED,
    JD_SWEEP_BEST_COLUMNS,
    JD_SWEEP_SUMMARY_COLUMNS,
    POLICY_TRANSFER_COLUMNS,
    ClosedLoopJDSweepConfig,
    assign_conclusion_label,
    baseline_near_optimal_flag,
    compute_policy_transfer_diagnostics,
    default_jd_sweep_raw_json_path,
    generate_jd_sweep_cases,
    lookup_static_policy_sweep_row,
    make_jd_sweep_case_id,
    plan_closed_loop_jd_sweep,
    run_closed_loop_jd_sweep,
    score_closed_loop_jd_sweep_rows,
    select_closed_loop_jd_best_params,
    write_jd_sweep_best_params_csv,
    write_jd_sweep_summary_csv,
)


def jd_row(
    *,
    scr: float = 2.0,
    dmag: float = 0.02,
    j: float = 0.10,
    d: float = 2.0,
    rocof: float = 1.0,
    nadir_deviation: float = 0.10,
    settling: float = 1.0,
    voltage: float = 0.02,
    score: Any = "",
    status: str = "success",
) -> dict:
    nadir = 50.0 - nadir_deviation
    row = {column: "" for column in JD_SWEEP_SUMMARY_COLUMNS}
    row.update(
        {
            "case_id": make_jd_sweep_case_id(
                SCR=scr,
                disturbance_mag=dmag,
                J=j,
                D=d,
                segment_duration=0.5,
                sim_time=5.0,
            ),
            "SCR": scr,
            "Xg": 1.0 / scr,
            "disturbance_mag": dmag,
            "J": j,
            "D": d,
            "segment_duration": 0.5,
            "rocof_abs_max": rocof,
            "nadir": nadir,
            "nadir_deviation": nadir_deviation,
            "freq_peak": 50.0,
            "settling_time_freq": settling,
            "settling_time_voltage": 1.0,
            "max_voltage_dev": voltage,
            "steady_state_error_freq": 0.0,
            "steady_state_error_voltage": 0.0,
            "score": score,
            "raw_json_path": "raw.json",
            "status": status,
            "error_message": "" if status == "success" else "failed",
        }
    )
    return row


def make_resume_result(case) -> dict:
    t = [0.0, 0.5, 0.9, 1.0, 1.1, 1.5, 2.0, 3.0, 4.0, 5.0]
    freq = [
        50.0 if value < 1.0 else 50.0 - 0.02 * math.exp(-(value - 1.0))
        for value in t
    ]
    voltage = [
        1.0 if value < 1.0 else 1.0 - 0.01 * math.exp(-(value - 1.0))
        for value in t
    ]
    return {
        "meta": {
            "case_id": case.case_id,
            "SCR": case.SCR,
            "Xg": case.Xg,
            "grid_strength_source": "SCR",
            "scr_mapping_assumption": SCR_MAPPING_ASSUMPTION,
            "Xf": 0.15,
            "J": case.J,
            "D": case.D,
            "disturbance_mag": case.disturbance_mag,
            "disturbance_time": case.disturbance_time,
            "sim_time": case.sim_time,
            "segment_duration": case.segment_duration,
            "model": "phase2_min_vsm",
        },
        "t": t,
        "signals": {
            "freq": freq,
            "voltage": voltage,
            "P": [0.2 + case.disturbance_mag for _ in t],
            "Q": [0.0 for _ in t],
        },
    }


def make_piecewise_success_result(
    *,
    scr: float,
    dmag: float,
    j: float,
    d: float,
    disturbance_time: float = 1.0,
    sim_time: float = 2.0,
) -> dict:
    t = [0.0, disturbance_time, sim_time]
    return {
        "meta": {
            "SCR": scr,
            "Xg": 1.0 / scr,
            "grid_strength_source": "SCR",
            "scr_mapping_assumption": SCR_MAPPING_ASSUMPTION,
            "Xf": 0.15,
            "J": j,
            "D": d,
            "disturbance_mag": dmag,
            "disturbance_time": disturbance_time,
            "sim_time": sim_time,
            "segment_duration": 1.0,
            "model": "phase2_min_vsm",
        },
        "t": t,
        "signals": {
            "freq": [50.0, 49.98, 49.99],
            "voltage": [1.0, 0.99, 0.995],
            "P": [0.2, 0.2 + dmag, 0.2 + dmag],
            "Q": [0.0, 0.0, 0.0],
        },
    }


def piecewise_success_outcome(**kwargs: Any) -> Mapping[str, Any]:
    result = make_piecewise_success_result(
        scr=float(kwargs["SCR"]),
        dmag=float(kwargs["disturbance_mag"]),
        j=float(kwargs["initial_J"]),
        d=float(kwargs["initial_D"]),
        disturbance_time=float(kwargs["disturbance_time"]),
        sim_time=float(kwargs["sim_time"]),
    )
    metrics = {
        "rocof_abs_max": 0.1,
        "nadir": 49.98,
        "freq_peak": 50.0,
        "settling_time_freq": 1.0,
        "settling_time_voltage": 1.0,
        "max_voltage_dev": 0.01,
        "steady_state_error_freq": 0.01,
        "steady_state_error_voltage": 0.005,
    }
    return {"status": "success", "result": result, "metrics": metrics}


def test_closed_loop_jd_sweep_case_grid_generation() -> None:
    cases = generate_jd_sweep_cases(
        SCR_list=[2, 3],
        disturbance_mag_list=[0.02],
        J_list=[0.10, 0.20],
        D_list=[2.0],
    )

    assert len(cases) == 4
    assert cases[0].SCR == 2.0
    assert cases[0].J == 0.10
    assert cases[-1].SCR == 3.0
    assert cases[-1].J == 0.20


def test_closed_loop_jd_sweep_case_ids_are_deterministic() -> None:
    case_id = make_jd_sweep_case_id(
        SCR=2.0,
        disturbance_mag=0.05,
        J=0.10,
        D=2.0,
        segment_duration=0.5,
        sim_time=5.0,
    )

    assert case_id == (
        "closed_loop_jd_sweep__SCR_2p0000__dmag_0p0500__J_0p1000"
        "__D_2p0000__seg_0p5000__sim_5p0000"
    )
    assert case_id == make_jd_sweep_case_id(
        SCR=2.0,
        disturbance_mag=0.05,
        J=0.10,
        D=2.0,
        segment_duration=0.5,
        sim_time=5.0,
    )


def test_score_normalization_is_within_scr_disturbance_group() -> None:
    rows = score_closed_loop_jd_sweep_rows(
        [
            jd_row(j=0.10, d=2.0, rocof=1.0, nadir_deviation=0.1, settling=1.0, voltage=0.02),
            jd_row(j=0.20, d=4.0, rocof=3.0, nadir_deviation=0.3, settling=3.0, voltage=0.06),
            jd_row(scr=3.0, j=0.20, d=4.0, rocof=99.0, nadir_deviation=9.0, settling=9.0, voltage=9.0),
        ]
    )

    assert rows[0]["score"] == pytest.approx(0.0)
    assert rows[1]["score"] == pytest.approx(1.0)
    assert rows[2]["score"] == pytest.approx(0.0)


def test_baseline_regret_calculation() -> None:
    best_rows = select_closed_loop_jd_best_params(
        [
            jd_row(j=0.02, d=0.5, score=0.10),
            jd_row(j=0.10, d=2.0, score=0.12),
            jd_row(j=0.20, d=4.0, score=0.30),
        ]
    )

    assert len(best_rows) == 1
    assert best_rows[0]["best_J"] == 0.02
    assert best_rows[0]["baseline_score"] == 0.12
    assert best_rows[0]["baseline_regret"] == pytest.approx(0.02)
    assert best_rows[0]["baseline_near_optimal_flag"] is False


def test_near_optimal_flag_logic() -> None:
    assert baseline_near_optimal_flag(best_score=0.20, baseline_score=0.205) is True
    assert baseline_near_optimal_flag(best_score=0.20, baseline_score=0.215) is False
    assert baseline_near_optimal_flag(best_score=0.0, baseline_score=0.005) is True
    assert baseline_near_optimal_flag(best_score=0.0, baseline_score=0.02) is False


def test_one_shot_vs_closed_loop_best_params_comparison() -> None:
    rows = compute_policy_transfer_diagnostics(
        one_shot_best_rows=[
            {"SCR": 2.0, "disturbance_mag": 0.02, "best_J": 0.10, "best_D": 2.0}
        ],
        closed_loop_best_rows=[
            {
                "SCR": 2.0,
                "disturbance_mag": 0.02,
                "best_J": 0.20,
                "best_D": 4.0,
                "best_score": 0.10,
                "baseline_score": 0.30,
                "baseline_near_optimal_flag": False,
            }
        ],
        closed_loop_sweep_rows=[jd_row(j=0.10, d=2.0, score=0.40)],
        campaign_summary_rows=[
            {
                "SCR": 2.0,
                "disturbance_mag": 0.02,
                "controller_type": "gain_scheduled",
                "status": "success",
                "rocof_abs_max": 2.0,
                "nadir": 49.8,
                "settling_time_freq": 1.0,
                "max_voltage_dev": 0.02,
                "raw_json_path": "campaign.json",
            }
        ],
        policy_comparison_rows=[
            {
                "SCR": 2.0,
                "disturbance_mag": 0.02,
                "controller_type": "gain_scheduled",
                "status": "success",
                "delta_rocof_abs_max_vs_fixed": 1.0,
            }
        ],
    )

    assert len(rows) == 1
    assert rows[0]["same_best_params"] is False
    assert rows[0]["fixed_baseline_score"] == 0.30
    assert rows[0]["closed_loop_oracle_score"] == 0.10
    gain_metrics = json.loads(rows[0]["gain_scheduled_campaign_metrics"])
    assert gain_metrics["static_policy_from_t0"]["score"] == 0.40


def test_conclusion_label_assignment() -> None:
    assert assign_conclusion_label(
        closed_loop_best_row={"baseline_near_optimal_flag": True},
        same_best_params=False,
        static_policy_row={"score": 0.9},
        gain_scheduled_comparison_row=None,
    ) == CONCLUSION_BASELINE_NEAR

    assert assign_conclusion_label(
        closed_loop_best_row={"best_score": 0.1, "baseline_near_optimal_flag": False},
        same_best_params=True,
        static_policy_row={"score": 0.1},
        gain_scheduled_comparison_row={
            "status": "success",
            "delta_rocof_abs_max_vs_fixed": -0.1,
            "delta_nadir_deviation_vs_fixed": 0.0,
        },
    ) == CONCLUSION_ADAPTIVE_IMPROVED

    assert assign_conclusion_label(
        closed_loop_best_row={"best_score": 0.1, "baseline_near_optimal_flag": False},
        same_best_params=False,
        static_policy_row={"score": 0.2},
        gain_scheduled_comparison_row=None,
    ) == CONCLUSION_TRANSFER_FAILED

    assert assign_conclusion_label(
        closed_loop_best_row={"best_score": 0.1, "baseline_near_optimal_flag": False},
        same_best_params=True,
        static_policy_row={"score": 0.1},
        gain_scheduled_comparison_row=None,
    ) == CONCLUSION_INCONCLUSIVE


def test_warm_start_static_policy_lookup_logic() -> None:
    rows = [
        jd_row(j=0.10, d=2.0, score=0.9, status="failed"),
        jd_row(j=0.10, d=2.0, score=0.3, status="success"),
    ]

    found = lookup_static_policy_sweep_row(
        rows,
        SCR=2.0,
        disturbance_mag=0.02,
        J=0.10,
        D=2.0,
    )

    assert found is not None
    assert found["score"] == 0.3


def test_failed_cases_are_excluded_from_best_selection() -> None:
    best_rows = select_closed_loop_jd_best_params(
        [
            jd_row(j=0.02, d=0.5, score=0.0, status="failed"),
            jd_row(j=0.10, d=2.0, score=0.2, status="success"),
        ]
    )

    assert len(best_rows) == 1
    assert best_rows[0]["best_J"] == 0.10


def test_output_csv_column_order_is_stable(tmp_path: Path) -> None:
    summary_csv = tmp_path / "summary.csv"
    best_csv = tmp_path / "best.csv"
    transfer_csv = tmp_path / "transfer.csv"

    write_jd_sweep_summary_csv(summary_csv, [jd_row()])
    write_jd_sweep_best_params_csv(
        best_csv,
        [
            {
                "SCR": 2.0,
                "disturbance_mag": 0.02,
                "best_J": 0.10,
                "best_D": 2.0,
                "best_score": 0.0,
                "baseline_J": 0.10,
                "baseline_D": 2.0,
                "baseline_score": 0.0,
                "baseline_regret": 0.0,
                "baseline_near_optimal_flag": True,
            }
        ],
    )
    with transfer_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(POLICY_TRANSFER_COLUMNS))
        writer.writeheader()

    with summary_csv.open("r", newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == list(JD_SWEEP_SUMMARY_COLUMNS)
    with best_csv.open("r", newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == list(JD_SWEEP_BEST_COLUMNS)
    with transfer_csv.open("r", newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == list(POLICY_TRANSFER_COLUMNS)


def test_dry_run_does_not_call_matlab(tmp_path: Path) -> None:
    config = ClosedLoopJDSweepConfig(
        SCR_list=[2.0],
        disturbance_mag_list=[0.02],
        J_list=[0.10],
        D_list=[2.0],
        summary_csv=tmp_path / "summary.csv",
        best_csv=tmp_path / "best.csv",
        raw_dir=tmp_path / "raw",
        dry_run=True,
    )

    def fail_if_called(**kwargs: Any) -> Mapping[str, Any]:
        raise AssertionError("MATLAB should not be called during dry-run.")

    result = run_closed_loop_jd_sweep(config, piecewise_runner=fail_if_called)

    assert result["status"] == "dry_run"
    assert result["case_count"] == 1
    assert not Path(config.summary_csv).exists()
    assert not Path(config.best_csv).exists()


def test_resume_behavior_skips_existing_raw_files(tmp_path: Path) -> None:
    config = ClosedLoopJDSweepConfig(
        SCR_list=[2.0],
        disturbance_mag_list=[0.02],
        J_list=[0.10],
        D_list=[2.0],
        summary_csv=tmp_path / "summary.csv",
        best_csv=tmp_path / "best.csv",
        raw_dir=tmp_path / "raw",
        resume=True,
    )
    case = generate_jd_sweep_cases(
        SCR_list=config.SCR_list,
        disturbance_mag_list=config.disturbance_mag_list,
        J_list=config.J_list,
        D_list=config.D_list,
        segment_duration=config.segment_duration,
        disturbance_time=config.disturbance_time,
        sim_time=config.sim_time,
        max_step=config.max_step,
    )[0]
    raw_path = default_jd_sweep_raw_json_path(case, config.raw_dir)
    save_result_json(make_resume_result(case), str(raw_path))

    def fail_if_called(**kwargs: Any) -> Mapping[str, Any]:
        raise AssertionError("Existing raw JSON should be skipped in resume mode.")

    result = run_closed_loop_jd_sweep(config, piecewise_runner=fail_if_called)

    assert result["status"] == "success"
    assert result["summary_rows"][0]["status"] == "success"
    assert result["summary_rows"][0]["raw_json_path"] == str(raw_path)


def test_default_jd_sweep_plan_has_192_cases() -> None:
    plan = plan_closed_loop_jd_sweep(ClosedLoopJDSweepConfig())

    assert plan["case_count"] == 192


def test_reusable_runner_reset_is_called_before_each_case(tmp_path: Path) -> None:
    created_runners = []
    reset_counts_seen = []

    class FakeReusableRunner:
        def __init__(self, **kwargs: Any) -> None:
            self.reset_count = 0
            self.close_count = 0
            created_runners.append(self)

        def reset_case_state(self) -> None:
            self.reset_count += 1

        def close(self) -> None:
            self.close_count += 1

    def fake_piecewise_runner(**kwargs: Any) -> Mapping[str, Any]:
        runner = kwargs.get("segment_runner")
        assert runner is created_runners[0]
        reset_counts_seen.append(runner.reset_count)
        return piecewise_success_outcome(**kwargs)

    config = ClosedLoopJDSweepConfig(
        SCR_list=[2.0],
        disturbance_mag_list=[0.02],
        J_list=[0.02, 0.05],
        D_list=[0.5],
        summary_csv=tmp_path / "summary.csv",
        best_csv=tmp_path / "best.csv",
        raw_dir=tmp_path / "raw",
        reuse_matlab_per_process=True,
    )

    result = run_closed_loop_jd_sweep(
        config,
        piecewise_runner=fake_piecewise_runner,
        segment_runner_factory=FakeReusableRunner,
    )

    assert result["status"] == "success"
    assert len(created_runners) == 1
    assert reset_counts_seen == [1, 2]
    assert created_runners[0].close_count == 1


def test_transient_case_error_is_retried(tmp_path: Path) -> None:
    calls = 0

    def flaky_piecewise_runner(**kwargs: Any) -> Mapping[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return {
                "status": "failed",
                "error_message": "Time axis T_OUT is empty after extraction.",
            }
        return piecewise_success_outcome(**kwargs)

    config = ClosedLoopJDSweepConfig(
        SCR_list=[2.0],
        disturbance_mag_list=[0.02],
        J_list=[0.10],
        D_list=[2.0],
        summary_csv=tmp_path / "summary.csv",
        best_csv=tmp_path / "best.csv",
        raw_dir=tmp_path / "raw",
        case_retries=1,
    )

    result = run_closed_loop_jd_sweep(config, piecewise_runner=flaky_piecewise_runner)

    assert calls == 2
    assert result["status"] == "success"
    assert result["summary_rows"][0]["status"] == "success"


def test_fail_on_case_failure_cli_returns_nonzero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from experiments import run_closed_loop_jd_sweep as jd_cli

    def fake_run(config: ClosedLoopJDSweepConfig) -> Mapping[str, Any]:
        assert config.fail_on_case_failure is True
        return {
            "status": "completed_with_failures",
            "case_count": 1,
            "failed_count": 1,
            "summary_csv": str(tmp_path / "summary.csv"),
            "best_csv": str(tmp_path / "best.csv"),
            "raw_dir": str(tmp_path / "raw"),
        }

    monkeypatch.setattr(jd_cli, "run_closed_loop_jd_sweep", fake_run)

    exit_code = jd_cli.main(
        [
            "--SCR-list",
            "2",
            "--disturbance-mag-list",
            "0.02",
            "--J-list",
            "0.10",
            "--D-list",
            "2.0",
            "--summary-csv",
            str(tmp_path / "summary.csv"),
            "--best-csv",
            str(tmp_path / "best.csv"),
            "--raw-dir",
            str(tmp_path / "raw"),
            "--fail-on-case-failure",
        ]
    )

    assert exit_code == 1


def test_incomplete_groups_are_not_valid_best_param_evidence() -> None:
    scored_rows = score_closed_loop_jd_sweep_rows(
        [
            jd_row(j=0.02, d=0.5, score=0.0, status="success"),
            jd_row(j=0.05, d=0.5, score=0.1, status="failed"),
        ]
    )

    assert (
        select_closed_loop_jd_best_params(scored_rows, expected_group_size=2)
        == []
    )
