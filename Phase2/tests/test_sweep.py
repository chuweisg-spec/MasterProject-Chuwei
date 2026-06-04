import csv
from pathlib import Path

import pytest

from vsm_sim.sweep import (
    METRIC_COLUMNS,
    SUMMARY_COLUMNS,
    SweepCase,
    format_failed_row,
    format_success_row,
    generate_case_grid,
    limit_cases,
    write_summary_csv,
)


def make_case() -> SweepCase:
    return SweepCase(
        SCR=2.0,
        J=0.02,
        D=0.5,
        disturbance_mag=0.02,
        disturbance_time=1.0,
        sim_time=5.0,
    )


def make_result() -> dict:
    case = make_case()
    return {
        "meta": {
            "SCR": case.SCR,
            "Xg": 0.5,
            "grid_strength_source": "SCR",
            "J": case.J,
            "D": case.D,
            "disturbance_mag": case.disturbance_mag,
            "disturbance_time": case.disturbance_time,
            "sim_time": case.sim_time,
        }
    }


def make_metrics() -> dict:
    return {column: float(index) for index, column in enumerate(METRIC_COLUMNS, start=1)}


def test_case_grid_generation_order_and_values() -> None:
    cases = generate_case_grid(
        SCR_list=[2, 3],
        J_list=[0.02],
        D_list=[0.5],
        disturbance_mag_list=[0.02, 0.05],
        disturbance_time=1.0,
        sim_time=5.0,
    )

    assert len(cases) == 4
    assert cases[0] == SweepCase(2.0, 0.02, 0.5, 0.02, 1.0, 5.0)
    assert cases[-1] == SweepCase(3.0, 0.02, 0.5, 0.05, 1.0, 5.0)


def test_default_sweep_case_count() -> None:
    assert len(generate_case_grid()) == 192


def test_limit_cases_preserves_first_n_cases() -> None:
    cases = generate_case_grid(
        SCR_list=[2],
        J_list=[0.02, 0.05],
        D_list=[0.5],
        disturbance_mag_list=[0.02, 0.05],
    )

    assert limit_cases(cases, None) == cases
    assert limit_cases(cases, 2) == cases[:2]
    assert limit_cases(cases, 0) == []

    with pytest.raises(ValueError, match="limit"):
        limit_cases(cases, -1)


def test_success_summary_row_formatting() -> None:
    case = make_case()
    raw_path = Path("Phase2/results/raw/example.json")
    row = format_success_row(
        case=case,
        result=make_result(),
        metrics=make_metrics(),
        raw_json_path=raw_path,
    )

    assert list(row.keys()) == list(SUMMARY_COLUMNS)
    assert row["case_id"] == case.case_id
    assert row["SCR"] == 2.0
    assert row["Xg"] == 0.5
    assert row["grid_strength_source"] == "SCR"
    assert row["rocof_abs_max"] == 1.0
    assert row["steady_state_error_voltage"] == float(len(METRIC_COLUMNS))
    assert row["raw_json_path"] == str(raw_path)
    assert row["status"] == "success"
    assert row["error_message"] == ""


def test_failed_summary_row_formatting() -> None:
    case = make_case()
    row = format_failed_row(case=case, error_message="MATLAB failed")

    assert list(row.keys()) == list(SUMMARY_COLUMNS)
    assert row["case_id"] == case.case_id
    assert row["SCR"] == 2.0
    assert row["Xg"] == ""
    assert row["grid_strength_source"] == "SCR"
    for column in METRIC_COLUMNS:
        assert row[column] == ""
    assert row["raw_json_path"] == ""
    assert row["status"] == "failed"
    assert row["error_message"] == "MATLAB failed"


def test_summary_csv_column_order_is_stable(tmp_path: Path) -> None:
    output_csv = tmp_path / "summary.csv"
    write_summary_csv([format_failed_row(make_case(), "failed")], output_csv)

    with output_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)

    assert header == list(SUMMARY_COLUMNS)


def test_generated_cases_use_scr_not_xg_for_api_kwargs() -> None:
    cases = generate_case_grid(
        SCR_list=[2, 5],
        J_list=[0.02],
        D_list=[0.5],
        disturbance_mag_list=[0.02],
    )

    for case in cases:
        kwargs = case.run_kwargs()
        assert kwargs["SCR"] == case.SCR
        assert "Xg" not in kwargs
        assert kwargs["keys"] == ["freq", "voltage", "P", "Q"]
