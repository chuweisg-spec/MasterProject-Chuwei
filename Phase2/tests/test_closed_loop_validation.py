import csv
import json
import math
import os
from pathlib import Path

import pytest

import experiments.run_closed_loop_adaptive as adaptive_cli
from experiments.validate_closed_loop_against_baseline import main as validation_main
from vsm_sim.api import ModelLoadError, SimulinkAPIError
from vsm_sim.closed_loop_validation import (
    METRIC_DIFF_COLUMNS,
    SIGNAL_ERROR_COLUMNS,
    VALIDATION_COLUMNS,
    ValidationConfig,
    ValidationDataError,
    ValidationPaths,
    ValidationTolerances,
    build_common_time_grid,
    build_validation_row,
    compute_metric_differences,
    compute_signal_errors,
    default_validation_piecewise_raw_output_path,
    default_validation_single_raw_output_path,
    evaluate_validation_status,
    interpolate_signals_to_grid,
    run_closed_loop_validation,
    validate_time_series_result,
    write_validation_csv,
)


def synthetic_result(
    *,
    freq_offset: float = 0.0,
    voltage_offset: float = 0.0,
    p_offset: float = 0.0,
    q_offset: float = 0.0,
    t: list[float] | None = None,
    disturbance_time: float = 0.5,
) -> dict:
    t_values = t or [index * 0.1 for index in range(21)]
    freq = []
    voltage = []
    p_values = []
    q_values = []
    for value in t_values:
        if value < disturbance_time:
            freq.append(50.0 + freq_offset)
            voltage.append(1.0 + voltage_offset)
            p_values.append(0.2 + p_offset)
        else:
            tau = value - disturbance_time
            freq.append(50.0 - 0.02 * math.exp(-3.0 * tau) + freq_offset)
            voltage.append(1.0 - 0.005 * math.exp(-2.0 * tau) + voltage_offset)
            p_values.append(0.25 + p_offset)
        q_values.append(0.01 * math.sin(value) + q_offset)
    return {
        "meta": {
            "J": 0.10,
            "D": 2.0,
            "SCR": 2.0,
            "Xg": 0.5,
            "grid_strength_source": "SCR",
            "scr_mapping_assumption": "test",
            "Xf": 0.15,
            "disturbance_mag": 0.05,
            "disturbance_time": disturbance_time,
            "sim_time": t_values[-1],
            "model": "phase2_min_vsm",
        },
        "t": t_values,
        "signals": {
            "freq": freq,
            "voltage": voltage,
            "P": p_values,
            "Q": q_values,
        },
    }


def validation_paths(tmp_path: Path) -> ValidationPaths:
    return ValidationPaths(
        output_csv=tmp_path / "closed_loop_validation.csv",
        single_raw_output=tmp_path / "validation_single_run_fixed__SCR_2p0000.json",
        piecewise_raw_output=tmp_path / "validation_piecewise_fixed__SCR_2p0000.json",
        action_log_csv=tmp_path / "closed_loop_validation_action_log.csv",
        comparison_csv=tmp_path / "closed_loop_validation_piecewise_comparison.csv",
    )


def test_interpolation_onto_common_time_grid() -> None:
    result = synthetic_result(t=[0.0, 0.5, 1.0], disturbance_time=0.5)
    normalized = validate_time_series_result(result, label="single_result")

    grid = build_common_time_grid(
        [0.0, 0.5, 1.0],
        [0.0, 0.25, 0.75, 1.0],
        dt=0.25,
    )
    interpolated = interpolate_signals_to_grid(normalized, grid)

    assert grid.tolist() == pytest.approx([0.0, 0.25, 0.5, 0.75, 1.0])
    assert interpolated["freq"].shape == grid.shape
    assert interpolated["P"][1] == pytest.approx(0.225)


def test_signal_error_calculation() -> None:
    single = synthetic_result()
    piecewise = synthetic_result(freq_offset=1e-3, voltage_offset=1e-5, p_offset=5e-4)

    errors, grid_meta = compute_signal_errors(
        single,
        piecewise,
        comparison_dt=0.1,
        excluded_times=[0.5],
    )

    assert errors["max_abs_error_freq"] == pytest.approx(1e-3)
    assert errors["rms_error_voltage"] == pytest.approx(1e-5)
    assert errors["max_abs_error_P"] == pytest.approx(5e-4)
    assert grid_meta["comparison_grid_points"] == 20


def test_metric_difference_calculation() -> None:
    diffs = compute_metric_differences(
        synthetic_result(),
        synthetic_result(freq_offset=1e-4, voltage_offset=1e-6),
    )

    assert list(diffs.keys()) == list(METRIC_DIFF_COLUMNS)
    assert diffs["metric_diff_nadir"] == pytest.approx(1e-4)
    assert "metric_diff_rocof_abs_max" in diffs


def test_validation_row_schema_is_stable(tmp_path: Path) -> None:
    config = ValidationConfig(
        output_csv=tmp_path / "validation.csv",
        single_raw_output=tmp_path / "single.json",
        piecewise_raw_output=tmp_path / "piecewise.json",
        action_log_csv=tmp_path / "actions.csv",
        comparison_csv=tmp_path / "comparison.csv",
    )

    row = build_validation_row(
        single_result=synthetic_result(),
        piecewise_result=synthetic_result(freq_offset=1e-4),
        config=config,
        paths=validation_paths(tmp_path),
    )

    assert list(row.keys()) == list(VALIDATION_COLUMNS)
    for column in SIGNAL_ERROR_COLUMNS:
        assert column in row


def test_pass_fail_tolerance_logic() -> None:
    signal_errors = {
        "max_abs_error_freq": 1e-3,
        "max_abs_error_voltage": 1e-5,
        "max_abs_error_P": 5e-4,
        "max_abs_error_Q": 5e-5,
    }
    metric_diffs = {
        "metric_diff_nadir": 1e-4,
        "metric_diff_max_voltage_dev": 1e-6,
        "metric_diff_rocof_abs_max": 999.0,
    }

    status, _, flags = evaluate_validation_status(
        signal_errors,
        metric_diffs,
        ValidationTolerances(),
    )
    assert status == "pass"
    assert all(flags.values())

    signal_errors["max_abs_error_freq"] = 3e-3
    status, message, flags = evaluate_validation_status(
        signal_errors,
        metric_diffs,
        ValidationTolerances(),
    )
    assert status == "failed"
    assert not flags["signal_pass_freq"]
    assert "signal_pass_freq" in message


def test_dry_run_does_not_start_matlab(tmp_path: Path) -> None:
    def fail_if_called(**kwargs):
        raise AssertionError("MATLAB should not be started during dry-run.")

    outcome = run_closed_loop_validation(
        ValidationConfig(
            dry_run=True,
            output_csv=tmp_path / "validation.csv",
            single_raw_output=tmp_path / "single.json",
            piecewise_raw_output=tmp_path / "piecewise.json",
            action_log_csv=tmp_path / "actions.csv",
            comparison_csv=tmp_path / "comparison.csv",
        ),
        api_factory=fail_if_called,
    )

    assert outcome["status"] == "dry_run"
    assert not (tmp_path / "validation.csv").exists()


def test_validation_cli_dry_run_prints_plan_and_does_not_write_outputs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_csv = tmp_path / "validation.csv"
    exit_code = validation_main(
        [
            "--output-csv",
            str(output_csv),
            "--single-raw-output",
            str(tmp_path / "single.json"),
            "--piecewise-raw-output",
            str(tmp_path / "piecewise.json"),
            "--action-log-csv",
            str(tmp_path / "actions.csv"),
            "--comparison-csv",
            str(tmp_path / "comparison.csv"),
            "--dry-run",
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "One-shot baseline raw JSON" in captured.out
    assert "Dry run only: MATLAB was not started." in captured.out
    assert not output_csv.exists()


def test_missing_canonical_signals_fail_clearly() -> None:
    bad = synthetic_result()
    del bad["signals"]["Q"]

    with pytest.raises(ValidationDataError, match='missing required signal "Q"'):
        compute_signal_errors(
            synthetic_result(),
            bad,
            comparison_dt=0.1,
        )


def test_mismatched_or_non_monotonic_time_axes_fail_clearly() -> None:
    mismatched = synthetic_result()
    mismatched["signals"]["freq"] = mismatched["signals"]["freq"][:-1]
    with pytest.raises(ValidationDataError, match="does not match time axis length"):
        validate_time_series_result(mismatched, label="piecewise_result")

    non_monotonic = synthetic_result(t=[0.0, 0.2, 0.1, 0.3], disturbance_time=0.1)
    with pytest.raises(ValidationDataError, match="time axis must be strictly increasing"):
        validate_time_series_result(non_monotonic, label="single_result")


def test_validation_raw_paths_are_validation_specific_and_do_not_overwrite_closed_loop_json(
    tmp_path: Path,
) -> None:
    closed_loop_raw = tmp_path / "closed_loop_fixed__SCR_2p0000.json"
    closed_loop_raw.write_text(json.dumps({"sentinel": "keep"}), encoding="utf-8")

    class FakeAPI:
        def __init__(self, **kwargs):
            pass

        def run(self, **kwargs):
            return synthetic_result()

        def close(self):
            pass

    def fake_piecewise_runner(**kwargs):
        return {"status": "success", "result": synthetic_result(freq_offset=1e-4)}

    paths = validation_paths(tmp_path)
    outcome = run_closed_loop_validation(
        ValidationConfig(
            output_csv=paths.output_csv,
            single_raw_output=paths.single_raw_output,
            piecewise_raw_output=paths.piecewise_raw_output,
            action_log_csv=paths.action_log_csv,
            comparison_csv=paths.comparison_csv,
        ),
        api_factory=FakeAPI,
        piecewise_runner=fake_piecewise_runner,
    )

    assert outcome["status"] == "pass"
    assert json.loads(closed_loop_raw.read_text(encoding="utf-8")) == {"sentinel": "keep"}
    assert default_validation_single_raw_output_path(SCR=2.0, disturbance_mag=0.05).name.startswith(
        "validation_single_run_fixed__"
    )
    assert default_validation_piecewise_raw_output_path(
        SCR=2.0,
        disturbance_mag=0.05,
        segment_duration=0.5,
    ).name.startswith("validation_piecewise_fixed__")


def test_run_closed_loop_adaptive_catches_model_load_error_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def raise_model_load_error(**kwargs):
        raise ModelLoadError("MATLAB Engine is unavailable")

    monkeypatch.setattr(adaptive_cli, "run_piecewise_closed_loop", raise_model_load_error)

    exit_code = adaptive_cli.main(
        [
            "--controller",
            "fixed",
            "--SCR",
            "2.0",
            "--disturbance-mag",
            "0.05",
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Closed-loop run failed: MATLAB Engine is unavailable" in captured.err
    assert "Traceback" not in captured.err


def test_output_csv_column_order_is_stable(tmp_path: Path) -> None:
    row = {column: "" for column in VALIDATION_COLUMNS}
    write_validation_csv(tmp_path / "validation.csv", [row])

    with (tmp_path / "validation.csv").open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)

    assert header == list(VALIDATION_COLUMNS)


def test_rocof_difference_is_reported_but_not_a_default_failure() -> None:
    signal_errors = {
        "max_abs_error_freq": 0.0,
        "max_abs_error_voltage": 0.0,
        "max_abs_error_P": 0.0,
        "max_abs_error_Q": 0.0,
    }
    metric_diffs = {
        "metric_diff_rocof_abs_max": 1000.0,
        "metric_diff_nadir": 0.0,
        "metric_diff_max_voltage_dev": 0.0,
    }

    status, message, _ = evaluate_validation_status(signal_errors, metric_diffs)

    assert status == "pass"
    assert message == ""


@pytest.mark.skipif(
    os.environ.get("RUN_MATLAB_TESTS") != "1",
    reason="Set RUN_MATLAB_TESTS=1 to run MATLAB/Simulink integration tests.",
)
def test_closed_loop_validation_matlab_short_case(tmp_path: Path) -> None:
    paths = validation_paths(tmp_path)
    try:
        outcome = run_closed_loop_validation(
            ValidationConfig(
                SCR=2.0,
                disturbance_mag=0.05,
                disturbance_time=0.5,
                sim_time=1.5,
                segment_duration=0.5,
                J=0.10,
                D=2.0,
                max_step=0.01,
                comparison_dt=0.01,
                output_csv=paths.output_csv,
                single_raw_output=paths.single_raw_output,
                piecewise_raw_output=paths.piecewise_raw_output,
                action_log_csv=paths.action_log_csv,
                comparison_csv=paths.comparison_csv,
            )
        )
    except SimulinkAPIError as exc:
        pytest.skip(f"MATLAB/Simulink unavailable: {exc}")

    assert paths.output_csv.exists()
    with paths.output_csv.open(newline="", encoding="utf-8") as f:
        row = next(csv.DictReader(f))

    assert row["status"] in {"pass", "failed"}
    assert row["status"] == outcome["status"]
    for column in (
        "max_abs_error_freq",
        "max_abs_error_voltage",
        "metric_diff_nadir",
        "metric_diff_rocof_abs_max",
    ):
        assert row[column] != ""
        assert math.isfinite(float(row[column]))
