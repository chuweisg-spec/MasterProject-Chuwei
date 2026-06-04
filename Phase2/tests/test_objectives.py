import csv
from pathlib import Path

import pytest

from vsm_sim.objectives import (
    BEST_PARAM_COLUMNS,
    min_max_normalize,
    read_summary_csv,
    run_grid_search_analysis,
    score_grid_search_rows,
)


FIELDNAMES = [
    "case_id",
    "SCR",
    "Xg",
    "J",
    "D",
    "disturbance_mag",
    "rocof_abs_max",
    "nadir",
    "freq_peak",
    "settling_time_freq",
    "settling_time_voltage",
    "max_voltage_dev",
    "steady_state_error_freq",
    "steady_state_error_voltage",
    "raw_json_path",
    "status",
    "error_message",
]


def make_row(
    *,
    case_id: str,
    scr: str = "2.0",
    xg: str = "0.5",
    j: str = "0.02",
    d: str = "0.5",
    disturbance_mag: str = "0.02",
    rocof: str = "1.0",
    nadir: str = "49.5",
    freq_peak: str = "50.1",
    settling_freq: str = "1.0",
    settling_voltage: str = "1.2",
    max_voltage_dev: str = "0.05",
    ss_error_freq: str = "0.01",
    ss_error_voltage: str = "0.02",
    status: str = "success",
) -> dict:
    return {
        "case_id": case_id,
        "SCR": scr,
        "Xg": xg,
        "J": j,
        "D": d,
        "disturbance_mag": disturbance_mag,
        "rocof_abs_max": rocof,
        "nadir": nadir,
        "freq_peak": freq_peak,
        "settling_time_freq": settling_freq,
        "settling_time_voltage": settling_voltage,
        "max_voltage_dev": max_voltage_dev,
        "steady_state_error_freq": ss_error_freq,
        "steady_state_error_voltage": ss_error_voltage,
        "raw_json_path": f"raw/{case_id}.json",
        "status": status,
        "error_message": "" if status == "success" else "failed",
    }


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def test_objective_score_calculation_uses_default_weights() -> None:
    rows = [
        make_row(case_id="best"),
        make_row(
            case_id="worst",
            j="0.20",
            d="4.0",
            rocof="3.0",
            nadir="48.0",
            settling_freq="4.0",
            max_voltage_dev="0.20",
        ),
    ]

    result = score_grid_search_rows(rows, fieldnames=FIELDNAMES)

    assert result.scored_rows[0]["score"] == pytest.approx(0.0)
    assert result.scored_rows[1]["score"] == pytest.approx(1.0)


def test_min_max_normalization() -> None:
    assert min_max_normalize([1.0, 3.0, 5.0]) == pytest.approx([0.0, 0.5, 1.0])


def test_constant_column_normalization_returns_zero_for_finite_values() -> None:
    assert min_max_normalize([2.0, 2.0, None], nan_penalty=7.0) == pytest.approx(
        [0.0, 0.0, 7.0]
    )


def test_nan_and_missing_metric_values_receive_penalty() -> None:
    rows = [
        make_row(case_id="missing_settling", settling_freq=""),
        make_row(case_id="valid_settling", settling_freq="2.0"),
    ]

    result = score_grid_search_rows(rows, fieldnames=FIELDNAMES, nan_penalty=2.0)

    assert result.scored_rows[0]["score"] == pytest.approx(0.20 * 2.0)
    assert result.scored_rows[1]["score"] == pytest.approx(0.0)
    assert result.diagnostics["penalized_objective_values"] == 1


def test_failed_rows_are_excluded_from_best_parameter_selection() -> None:
    rows = [
        make_row(case_id="failed_low_score", j="0.01", d="0.1", status="failed"),
        make_row(case_id="success_selected", j="0.05", d="1.0", status="success"),
    ]

    result = score_grid_search_rows(rows, fieldnames=FIELDNAMES)

    assert result.scored_rows[0]["score"] == ""
    assert len(result.best_rows) == 1
    assert result.best_rows[0]["best_J"] == 0.05
    assert result.diagnostics["non_success_rows"] == 1


def test_best_parameter_selection_is_grouped_by_scr_and_disturbance() -> None:
    rows = [
        make_row(case_id="g1_bad", scr="2.0", disturbance_mag="0.02", rocof="3.0"),
        make_row(case_id="g1_best", scr="2.0", disturbance_mag="0.02", rocof="1.0"),
        make_row(case_id="g2_best", scr="3.0", disturbance_mag="0.05", rocof="1.5"),
        make_row(case_id="g2_bad", scr="3.0", disturbance_mag="0.05", rocof="2.5"),
    ]

    result = score_grid_search_rows(rows, fieldnames=FIELDNAMES)

    assert len(result.best_rows) == 2
    assert [row["SCR"] for row in result.best_rows] == [2.0, 3.0]
    assert result.best_rows[0]["raw_json_path"] == "raw/g1_best.json"
    assert result.best_rows[1]["raw_json_path"] == "raw/g2_best.json"


def test_output_columns_are_stable(tmp_path: Path) -> None:
    input_csv = tmp_path / "summary.csv"
    scored_csv = tmp_path / "scored.csv"
    best_csv = tmp_path / "best.csv"
    write_rows(input_csv, [make_row(case_id="one")])

    result = run_grid_search_analysis(input_csv, scored_csv, best_csv)

    assert result.scored_fieldnames == [*FIELDNAMES, "score"]
    with best_csv.open("r", newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == list(BEST_PARAM_COLUMNS)


def test_missing_input_csv_fails_clearly(tmp_path: Path) -> None:
    missing = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError, match="Input summary CSV does not exist"):
        read_summary_csv(missing)
