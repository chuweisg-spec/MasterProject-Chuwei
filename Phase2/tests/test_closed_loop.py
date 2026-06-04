import csv
import json
import math
import os
from pathlib import Path

import pytest

from experiments.run_closed_loop_adaptive import main as closed_loop_main
from vsm_sim.ai_policy import KNNScoreSurrogateModel
from vsm_sim.api import OutputValidationError
from vsm_sim.closed_loop import (
    ACTION_LOG_COLUMNS,
    COMPARISON_COLUMNS,
    SIMULINK_FINAL_STATE_MODE,
    FixedVSMPolicy,
    MatlabSegmentRunner,
    SegmentWindow,
    build_controller,
    concatenate_segment_results,
    format_action_row,
    format_failed_comparison_row,
    generate_segment_schedule,
    map_global_disturbance_to_segment,
    matlab_extracted_to_dict,
    python_safe_segment_outputs_to_dict,
    recommend_controller_action,
    run_piecewise_closed_loop,
)


BEST_FIELDNAMES = [
    "SCR",
    "disturbance_mag",
    "best_J",
    "best_D",
    "best_Xg",
    "score",
]


class FakeSegmentRunner:
    def __init__(self, *, fail_on_segment: int | None = None) -> None:
        self.fail_on_segment = fail_on_segment
        self.calls = []

    def run_segment(
        self,
        *,
        segment: SegmentWindow,
        J: float,
        D: float,
        SCR: float,
        disturbance_mag: float,
        disturbance_time: float,
    ) -> dict:
        self.calls.append((segment.segment_index, J, D))
        if self.fail_on_segment == segment.segment_index:
            raise RuntimeError("synthetic segment failure")

        n = 11
        local_t = [segment.duration * index / (n - 1) for index in range(n)]
        global_t = [segment.t_start + value for value in local_t]
        freq = [
            50.0
            if t < disturbance_time
            else 50.0 - 0.05 * math.exp(-4.0 * (t - disturbance_time))
            for t in global_t
        ]
        voltage = [
            1.0
            if t < disturbance_time
            else 1.0 - 0.02 * math.exp(-4.0 * (t - disturbance_time))
            for t in global_t
        ]
        p_values = [0.2 if t < disturbance_time else 0.2 + disturbance_mag for t in global_t]
        q_values = [0.0 for _ in global_t]
        state_mode = (
            "simulink_initial_conditions"
            if segment.segment_index == 0
            else SIMULINK_FINAL_STATE_MODE
        )
        return {
            "meta": {
                "segment_index": segment.segment_index,
                "segment_start_time": segment.t_start,
                "segment_end_time": segment.t_end,
                "segment_duration": segment.duration,
                "time_axis": "local_segment",
                "state_mode": state_mode,
            },
            "t": local_t,
            "signals": {
                "freq": freq,
                "voltage": voltage,
                "P": p_values,
                "Q": q_values,
            },
        }


def write_best_csv(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BEST_FIELDNAMES)
        writer.writeheader()
        writer.writerow(
            {
                "SCR": "2.0",
                "disturbance_mag": "0.05",
                "best_J": "0.20",
                "best_D": "4.0",
                "best_Xg": "0.5",
                "score": "0.1",
            }
        )


def write_ai_model_json(path: Path) -> None:
    model = KNNScoreSurrogateModel.fit(
        [
            {"SCR": 2.0, "disturbance_mag": 0.05, "J": 0.10, "D": 1.0, "score": 1.0},
            {"SCR": 2.0, "disturbance_mag": 0.05, "J": 0.20, "D": 2.0, "score": 0.1},
        ],
        candidate_J_values=[0.10, 0.20],
        candidate_D_values=[1.0, 2.0],
        source_csv="synthetic",
        k=1,
    )
    model.save_json(path)


def output_paths(tmp_path: Path) -> dict:
    return {
        "raw_output": tmp_path / "closed_loop_fixture.json",
        "action_log_csv": tmp_path / "closed_loop_action_log.csv",
        "comparison_csv": tmp_path / "closed_loop_comparison.csv",
    }


def test_matlab_extracted_struct_conversion_preserves_canonical_schema() -> None:
    extracted = matlab_extracted_to_dict(
        {
            "t": [[0.0], [0.1], [0.2]],
            "signals": {
                "freq": [[50.0], [49.9], [50.0]],
                "voltage": [[1.0], [0.99], [1.0]],
                "P": [[0.2], [0.25], [0.25]],
                "Q": [[0.0], [0.0], [0.0]],
            },
            "available_outputs": ["freq", "voltage", "P", "Q"],
            "source": "logsout",
            "diagnostics": {"source": "logsout"},
        }
    )

    assert extracted["t"] == [0.0, 0.1, 0.2]
    assert list(extracted["signals"].keys()) == ["freq", "voltage", "P", "Q"]
    assert extracted["signals"]["freq"] == [50.0, 49.9, 50.0]
    assert extracted["source"] == "logsout"
    assert extracted["diagnostics"]["source"] == "logsout"


def test_matlab_extracted_struct_rejects_empty_signal_data() -> None:
    with pytest.raises(OutputValidationError, match="freq.*empty data"):
        matlab_extracted_to_dict(
            {
                "t": [0.0, 0.1],
                "signals": {
                    "freq": [],
                    "voltage": [1.0, 1.0],
                    "P": [0.2, 0.2],
                    "Q": [0.0, 0.0],
                },
                "source": "yout",
            }
        )


def test_python_safe_segment_output_conversion_preserves_schema() -> None:
    extracted = python_safe_segment_outputs_to_dict(
        t=[[0.0], [0.1], [0.2]],
        freq=[[50.0], [49.9], [50.0]],
        voltage=[[1.0], [0.99], [1.0]],
        p_signal=[[0.2], [0.25], [0.25]],
        q_signal=[[0.0], [0.0], [0.0]],
        source="temporary_to_workspace",
        diagnostics_json=json.dumps(
            {
                "source": "temporary_to_workspace",
                "variables": [{"status": "success"}],
            }
        ),
    )

    assert extracted["t"] == [0.0, 0.1, 0.2]
    assert list(extracted["signals"].keys()) == ["freq", "voltage", "P", "Q"]
    assert extracted["signals"]["P"] == [0.2, 0.25, 0.25]
    assert extracted["source"] == "temporary_to_workspace"
    assert extracted["diagnostics"]["source"] == "temporary_to_workspace"


def test_python_safe_segment_output_rejects_empty_time() -> None:
    with pytest.raises(OutputValidationError, match="time vector is empty"):
        python_safe_segment_outputs_to_dict(
            t=[],
            freq=[50.0],
            voltage=[1.0],
            p_signal=[0.2],
            q_signal=[0.0],
            source="temporary_to_workspace",
            diagnostics_json="{}",
        )


def test_python_safe_segment_output_rejects_mismatched_lengths() -> None:
    with pytest.raises(OutputValidationError, match="freq.*does not match"):
        python_safe_segment_outputs_to_dict(
            t=[0.0, 0.1],
            freq=[50.0],
            voltage=[1.0, 1.0],
            p_signal=[0.2, 0.2],
            q_signal=[0.0, 0.0],
            source="temporary_to_workspace",
            diagnostics_json="{}",
        )


def test_python_safe_segment_output_diagnostics_json_always_returns_dict() -> None:
    extracted = python_safe_segment_outputs_to_dict(
        t=[0.0],
        freq=[50.0],
        voltage=[1.0],
        p_signal=[0.2],
        q_signal=[0.0],
        source="temporary_to_workspace",
        diagnostics_json="[1, 2]",
    )

    assert extracted["diagnostics"] == {"diagnostics_json_value": [1, 2]}


def test_matlab_diagnostics_retrieval_checks_existence_before_reading() -> None:
    class StrictWorkspace:
        def __getitem__(self, name: str) -> object:
            raise AssertionError(f"workspace should not be read directly: {name}")

    class FakeMatlabEngine:
        def __init__(self) -> None:
            self.variables = {
                "LAST_TEMP_WORKSPACE_EXTRACTION_DIAGNOSTICS_JSON": json.dumps(
                    {"source": "temporary_to_workspace"}
                )
            }
            self.workspace = StrictWorkspace()
            self.eval_calls: list[str] = []

        def eval(self, expression: str, nargout: int = 0) -> object:
            self.eval_calls.append(expression)
            if expression.startswith("exist('"):
                name = expression.split("'")[1]
                return 1.0 if name in self.variables else 0.0
            if expression in self.variables:
                return self.variables[expression]
            raise AssertionError(f"unexpected MATLAB eval: {expression}")

    fake_eng = FakeMatlabEngine()
    runner = object.__new__(MatlabSegmentRunner)
    runner.api = type("FakeApi", (), {"eng": fake_eng})()

    diagnostics = runner._read_last_canonical_extraction_diagnostics()

    assert diagnostics["source"] == "temporary_to_workspace"
    assert (
        diagnostics["diagnostic_workspace_variable"]
        == "LAST_TEMP_WORKSPACE_EXTRACTION_DIAGNOSTICS_JSON"
    )
    assert any(
        "LAST_SEGMENT_OUTPUT_EXTRACTION_DIAGNOSTICS_JSON" in call
        for call in fake_eng.eval_calls
    )


def test_segment_schedule_generation() -> None:
    schedule = generate_segment_schedule(sim_time=1.0, segment_duration=0.4)

    assert [(s.t_start, s.t_end) for s in schedule] == pytest.approx(
        [(0.0, 0.4), (0.4, 0.8), (0.8, 1.0)]
    )
    assert [s.segment_index for s in schedule] == [0, 1, 2]


def test_global_disturbance_maps_to_segment_local_step() -> None:
    params = map_global_disturbance_to_segment(
        0.0,
        1.0,
        disturbance_time=0.4,
        disturbance_mag=0.05,
    )

    assert params.status == "crossing"
    assert params.P_load_offset == 0.0
    assert params.dP_load_segment == 0.05
    assert params.t_step == pytest.approx(0.4)


def test_disturbance_is_not_retriggered_after_it_happened() -> None:
    params = map_global_disturbance_to_segment(
        1.0,
        2.0,
        disturbance_time=0.4,
        disturbance_mag=0.05,
    )

    assert params.status == "already_applied"
    assert params.P_load_offset == 0.05
    assert params.dP_load_segment == 0.0
    assert params.t_step > 1.0


def test_action_log_schema_is_stable() -> None:
    row = format_action_row(
        case_id="case",
        segment=SegmentWindow(0, 0.0, 0.5),
        observed={"freq": 50.0, "voltage": 1.0, "P": 0.2, "Q": 0.0},
        estimated_rocof=-0.1,
        J_old=0.1,
        D_old=2.0,
        J_new=0.2,
        D_new=4.0,
        controller_type="gain_scheduled",
        reason="test",
        state_mode=SIMULINK_FINAL_STATE_MODE,
        status="success",
        error_message="",
    )

    assert list(row.keys()) == list(ACTION_LOG_COLUMNS)


def test_comparison_row_schema_is_stable(tmp_path: Path) -> None:
    row = format_failed_comparison_row(
        SCR=2.0,
        disturbance_mag=0.05,
        controller_type="fixed",
        segment_duration=0.5,
        initial_J=0.1,
        initial_D=2.0,
        raw_json_path=tmp_path / "raw.json",
        action_log_path=tmp_path / "actions.csv",
        error_message="failed",
    )

    assert list(row.keys()) == list(COMPARISON_COLUMNS)
    assert row["status"] == "failed"


def test_fixed_controller_returns_constant_j_d() -> None:
    policy = FixedVSMPolicy(J=0.1, D=2.0)

    first = policy.recommend(SCR=2.0, disturbance_mag=0.05)
    second = policy.recommend(SCR=5.0, disturbance_mag=0.10)

    assert first["J"] == second["J"] == 0.1
    assert first["D"] == second["D"] == 2.0


def test_gain_scheduled_controller_adapter_uses_synthetic_csv(tmp_path: Path) -> None:
    best_csv = tmp_path / "best.csv"
    write_best_csv(best_csv)
    controller = build_controller(
        "gain_scheduled",
        initial_J=0.1,
        initial_D=2.0,
        best_csv=best_csv,
    )

    recommendation = recommend_controller_action(
        controller,
        controller_type="gain_scheduled",
        SCR=2.0,
        disturbance_mag=0.05,
    )

    assert recommendation["J"] == 0.20
    assert recommendation["D"] == 4.0


def test_ai_controller_adapter_loads_synthetic_model(tmp_path: Path) -> None:
    model_json = tmp_path / "ai_model.json"
    write_ai_model_json(model_json)
    controller = build_controller(
        "ai",
        initial_J=0.1,
        initial_D=2.0,
        ai_model_json=model_json,
    )

    recommendation = recommend_controller_action(
        controller,
        controller_type="ai",
        SCR=2.0,
        disturbance_mag=0.05,
    )

    assert recommendation["J"] == 0.20
    assert recommendation["D"] == 2.0


def test_concatenation_removes_duplicate_segment_boundary_timestamps() -> None:
    first = {
        "meta": {"segment_start_time": 0.0, "time_axis": "local_segment"},
        "t": [0.0, 0.5, 1.0],
        "signals": {"freq": [50, 49, 50], "voltage": [1, 1, 1], "P": [0, 0, 0], "Q": [0, 0, 0]},
    }
    second = {
        "meta": {"segment_start_time": 1.0, "time_axis": "local_segment"},
        "t": [0.0, 0.5, 1.0],
        "signals": {"freq": [50, 50, 50], "voltage": [1, 1, 1], "P": [0, 0, 0], "Q": [0, 0, 0]},
    }

    result = concatenate_segment_results([first, second], base_meta={"disturbance_time": 0.5})

    assert result["t"] == [0.0, 0.5, 1.0, 1.5, 2.0]
    assert len(result["signals"]["freq"]) == 5


def test_metrics_are_computed_on_concatenated_result(tmp_path: Path) -> None:
    best_csv = tmp_path / "best.csv"
    write_best_csv(best_csv)
    paths = output_paths(tmp_path)

    outcome = run_piecewise_closed_loop(
        controller_type="gain_scheduled",
        SCR=2.0,
        disturbance_mag=0.05,
        disturbance_time=1.0,
        sim_time=2.0,
        segment_duration=1.0,
        initial_J=0.1,
        initial_D=2.0,
        best_csv=best_csv,
        segment_runner=FakeSegmentRunner(),
        **paths,
    )

    assert outcome["status"] == "success"
    assert "rocof_abs_max" in outcome["metrics"]
    assert outcome["result"]["meta"]["closed_loop_mode"] == "piecewise_segmented"
    assert outcome["result"]["meta"]["closed_loop_state_mode"] == SIMULINK_FINAL_STATE_MODE
    assert paths["raw_output"].exists()
    assert paths["action_log_csv"].exists()
    assert paths["comparison_csv"].exists()


def test_failed_segment_produces_clear_failed_status(tmp_path: Path) -> None:
    best_csv = tmp_path / "best.csv"
    write_best_csv(best_csv)
    outcome = run_piecewise_closed_loop(
        controller_type="gain_scheduled",
        SCR=2.0,
        disturbance_mag=0.05,
        disturbance_time=1.0,
        sim_time=2.0,
        segment_duration=1.0,
        initial_J=0.1,
        initial_D=2.0,
        best_csv=best_csv,
        segment_runner=FakeSegmentRunner(fail_on_segment=1),
        **output_paths(tmp_path),
    )

    assert outcome["status"] == "failed"
    assert outcome["comparison_row"]["status"] == "failed"
    assert "synthetic segment failure" in outcome["comparison_row"]["error_message"]
    assert outcome["action_rows"][-1]["status"] == "failed"


def test_dry_run_does_not_call_matlab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import vsm_sim.closed_loop as closed_loop

    def fail_if_called(*args, **kwargs):
        raise AssertionError("MATLAB should not be started during dry-run.")

    monkeypatch.setattr(closed_loop, "MatlabSegmentRunner", fail_if_called)
    paths = output_paths(tmp_path)

    outcome = run_piecewise_closed_loop(
        controller_type="fixed",
        SCR=2.0,
        disturbance_mag=0.05,
        disturbance_time=1.0,
        sim_time=2.0,
        segment_duration=1.0,
        initial_J=0.1,
        initial_D=2.0,
        dry_run=True,
        **paths,
    )

    assert outcome["status"] == "dry_run"
    assert not paths["raw_output"].exists()


def test_cli_dry_run_prints_plan_and_does_not_write_outputs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    paths = output_paths(tmp_path)

    exit_code = closed_loop_main(
        [
            "--controller",
            "fixed",
            "--SCR",
            "2.0",
            "--disturbance-mag",
            "0.05",
            "--sim-time",
            "2.0",
            "--segment-duration",
            "1.0",
            "--raw-output",
            str(paths["raw_output"]),
            "--action-log-csv",
            str(paths["action_log_csv"]),
            "--comparison-csv",
            str(paths["comparison_csv"]),
            "--dry-run",
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Dry run only: MATLAB was not started." in captured.out
    assert not paths["raw_output"].exists()
    assert not paths["action_log_csv"].exists()
    assert not paths["comparison_csv"].exists()


def test_run_does_not_mutate_existing_raw_json_files(tmp_path: Path) -> None:
    best_csv = tmp_path / "best.csv"
    write_best_csv(best_csv)
    existing_raw = tmp_path / "existing_raw.json"
    existing_payload = {"sentinel": "do not change"}
    existing_raw.write_text(json.dumps(existing_payload), encoding="utf-8")

    run_piecewise_closed_loop(
        controller_type="gain_scheduled",
        SCR=2.0,
        disturbance_mag=0.05,
        disturbance_time=1.0,
        sim_time=2.0,
        segment_duration=1.0,
        initial_J=0.1,
        initial_D=2.0,
        best_csv=best_csv,
        segment_runner=FakeSegmentRunner(),
        **output_paths(tmp_path),
    )

    assert json.loads(existing_raw.read_text(encoding="utf-8")) == existing_payload


@pytest.mark.skipif(
    os.environ.get("RUN_MATLAB_TESTS") != "1",
    reason="Set RUN_MATLAB_TESTS=1 to run MATLAB/Simulink integration tests.",
)
def test_closed_loop_matlab_smoke_short_case(tmp_path: Path) -> None:
    best_csv = tmp_path / "best.csv"
    write_best_csv(best_csv)
    outcome = run_piecewise_closed_loop(
        controller_type="fixed",
        SCR=2.0,
        disturbance_mag=0.05,
        disturbance_time=0.6,
        sim_time=1.2,
        segment_duration=0.6,
        initial_J=0.1,
        initial_D=2.0,
        best_csv=best_csv,
        **output_paths(tmp_path),
    )

    assert outcome["status"] == "success"
    assert list(outcome["result"]["signals"].keys()) == ["freq", "voltage", "P", "Q"]
