import csv
import json
from pathlib import Path
from typing import Any, Mapping

import pytest

from experiments.run_d_boundary_check import main as d_boundary_main
from vsm_sim.closed_loop_policy_refinement import (
    CLOSED_LOOP_GAIN_SCHEDULE_COLUMNS,
    OBJECTIVE_SENSITIVITY_COLUMNS,
    OBJECTIVE_WEIGHT_PRESETS,
    closed_loop_best_rows_to_gain_schedule,
    compute_objective_sensitivity,
    d_boundary_config,
    generate_d_boundary_cases,
    run_d_boundary_check,
    write_closed_loop_gain_schedule_csv,
    write_objective_sensitivity_csv,
)


def closed_loop_best_row(
    *,
    scr: float = 2.0,
    dmag: float = 0.05,
    best_j: float = 0.20,
    best_d: float = 4.0,
    best_score: float = 0.12,
) -> dict:
    return {
        "SCR": scr,
        "disturbance_mag": dmag,
        "best_J": best_j,
        "best_D": best_d,
        "best_score": best_score,
        "baseline_J": 0.10,
        "baseline_D": 2.0,
        "baseline_score": 0.20,
        "baseline_regret": 0.08,
        "baseline_near_optimal_flag": False,
    }


def sweep_row(
    *,
    scr: float = 2.0,
    dmag: float = 0.05,
    j: float = 0.10,
    d: float = 2.0,
    rocof: float = 1.2,
    nadir_deviation: float = 0.12,
    settling: float = 1.2,
    voltage: float = 0.012,
    status: str = "success",
) -> dict:
    return {
        "case_id": f"synthetic_{scr}_{dmag}_{j}_{d}",
        "SCR": scr,
        "Xg": 1.0 / scr,
        "disturbance_mag": dmag,
        "J": j,
        "D": d,
        "segment_duration": 0.5,
        "rocof_abs_max": rocof,
        "nadir": 50.0 - nadir_deviation,
        "nadir_deviation": nadir_deviation,
        "freq_peak": 50.0,
        "settling_time_freq": settling,
        "settling_time_voltage": 0.0,
        "max_voltage_dev": voltage,
        "steady_state_error_freq": 0.0,
        "steady_state_error_voltage": 0.0,
        "score": "",
        "raw_json_path": "raw.json",
        "status": status,
        "error_message": "",
    }


def sensitivity_fixture_rows() -> list[dict]:
    return [
        sweep_row(j=0.20, d=4.0, rocof=1.0, nadir_deviation=0.10, settling=1.0, voltage=0.010),
        sweep_row(j=0.10, d=2.0, rocof=1.2, nadir_deviation=0.12, settling=1.2, voltage=0.012),
        sweep_row(j=0.20, d=8.0, rocof=2.0, nadir_deviation=0.20, settling=2.0, voltage=0.020),
    ]


def test_closed_loop_best_params_convert_to_policy_compatible_csv() -> None:
    rows = closed_loop_best_rows_to_gain_schedule([closed_loop_best_row()])

    assert list(rows[0]) == list(CLOSED_LOOP_GAIN_SCHEDULE_COLUMNS)
    for column in ("SCR", "disturbance_mag", "best_J", "best_D", "best_Xg", "score"):
        assert column in rows[0]
    assert rows[0]["source"] == "closed_loop_jd_sweep"


def test_closed_loop_gain_schedule_best_xg_is_inverse_scr() -> None:
    rows = closed_loop_best_rows_to_gain_schedule(
        [closed_loop_best_row(scr=5.0, dmag=0.10)]
    )

    assert rows[0]["best_Xg"] == pytest.approx(0.2)


def test_closed_loop_gain_schedule_score_maps_from_best_score() -> None:
    rows = closed_loop_best_rows_to_gain_schedule(
        [closed_loop_best_row(best_score=0.12345)]
    )

    assert rows[0]["score"] == pytest.approx(0.12345)


def test_objective_sensitivity_rescoring_works_on_synthetic_fixture() -> None:
    result = compute_objective_sensitivity(sensitivity_fixture_rows())

    assert len(result.rows) == len(OBJECTIVE_WEIGHT_PRESETS)
    current = [row for row in result.rows if row["weight_preset"] == "current"][0]
    assert current["SCR"] == 2.0
    assert current["disturbance_mag"] == 0.05
    assert current["best_J"] == 0.20
    assert current["best_D"] == 4.0
    assert current["baseline_score"] != ""
    assert current["baseline_regret"] > 0.0


def test_weight_presets_change_selected_best_params_when_effort_weight_changes() -> None:
    result = compute_objective_sensitivity(sensitivity_fixture_rows())
    by_preset = {row["weight_preset"]: row for row in result.rows}

    assert by_preset["current"]["best_D"] == 4.0
    assert by_preset["high_effort"]["best_D"] == 2.0
    assert by_preset["high_effort"]["best_params_changed_from_current"] is True


def test_objective_sensitivity_baseline_near_optimal_flag_works() -> None:
    result = compute_objective_sensitivity(
        [
            sweep_row(j=0.10, d=2.0, rocof=1.0, nadir_deviation=0.10, settling=1.0, voltage=0.01),
            sweep_row(j=0.20, d=4.0, rocof=2.0, nadir_deviation=0.20, settling=2.0, voltage=0.02),
        ]
    )

    current = [row for row in result.rows if row["weight_preset"] == "current"][0]
    assert current["best_J"] == 0.10
    assert current["baseline_score"] == pytest.approx(current["best_score"])
    assert current["baseline_near_optimal_flag"] is True


def test_d_boundary_default_case_grid_generation() -> None:
    cases = generate_d_boundary_cases()

    assert len(cases) == 36
    assert sorted({case.SCR for case in cases}) == [2.0, 5.0, 10.0]
    assert sorted({case.disturbance_mag for case in cases}) == [0.05, 0.10]
    assert sorted({case.J for case in cases}) == [0.10, 0.20]
    assert sorted({case.D for case in cases}) == [4.0, 6.0, 8.0]


def test_d_boundary_dry_run_does_not_call_matlab(tmp_path: Path) -> None:
    config = d_boundary_config(
        SCR_list=[2.0],
        disturbance_mag_list=[0.05],
        J_list=[0.10],
        D_list=[4.0],
        raw_dir=tmp_path / "raw",
        summary_csv=tmp_path / "summary.csv",
        best_csv=tmp_path / "best.csv",
        dry_run=True,
    )

    def fail_if_called(**kwargs: Any) -> Mapping[str, Any]:
        raise AssertionError("MATLAB should not be called during D-boundary dry-run.")

    result = run_d_boundary_check(config, piecewise_runner=fail_if_called)

    assert result["status"] == "dry_run"
    assert result["case_count"] == 1
    assert not Path(config.summary_csv).exists()
    assert not Path(config.best_csv).exists()


def test_output_csv_column_order_is_stable(tmp_path: Path) -> None:
    schedule_csv = tmp_path / "schedule.csv"
    sensitivity_csv = tmp_path / "sensitivity.csv"
    schedule_rows = closed_loop_best_rows_to_gain_schedule([closed_loop_best_row()])
    sensitivity_rows = compute_objective_sensitivity(sensitivity_fixture_rows()).rows

    write_closed_loop_gain_schedule_csv(schedule_csv, schedule_rows)
    write_objective_sensitivity_csv(sensitivity_csv, sensitivity_rows)

    with schedule_csv.open("r", newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == list(CLOSED_LOOP_GAIN_SCHEDULE_COLUMNS)
    with sensitivity_csv.open("r", newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == list(OBJECTIVE_SENSITIVITY_COLUMNS)


def test_no_existing_raw_json_is_modified_by_offline_or_dry_run_steps(
    tmp_path: Path,
) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    existing_raw = raw_dir / "existing.json"
    original = {"signals": {"freq": [50.0], "voltage": [1.0], "P": [0.2], "Q": [0.0]}}
    existing_raw.write_text(json.dumps(original, sort_keys=True), encoding="utf-8")

    schedule_rows = closed_loop_best_rows_to_gain_schedule([closed_loop_best_row()])
    sensitivity_rows = compute_objective_sensitivity(sensitivity_fixture_rows()).rows
    write_closed_loop_gain_schedule_csv(tmp_path / "schedule.csv", schedule_rows)
    write_objective_sensitivity_csv(tmp_path / "sensitivity.csv", sensitivity_rows)
    code = d_boundary_main(
        [
            "--dry-run",
            "--limit",
            "1",
            "--raw-dir",
            str(raw_dir),
            "--summary-csv",
            str(tmp_path / "boundary_summary.csv"),
            "--best-csv",
            str(tmp_path / "boundary_best.csv"),
        ]
    )

    assert code == 0
    assert json.loads(existing_raw.read_text(encoding="utf-8")) == original
