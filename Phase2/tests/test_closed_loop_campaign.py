import csv
import math
import os
from pathlib import Path
from typing import Any, Mapping

import pytest

from experiments.analyze_closed_loop_campaign import main as analyze_campaign_main
from experiments.run_closed_loop_campaign import main as campaign_main
from vsm_sim.api import SCR_MAPPING_ASSUMPTION, compute_xg_from_scr, save_result_json
from vsm_sim.closed_loop import SegmentWindow, format_action_row
from vsm_sim.closed_loop_campaign import (
    CAMPAIGN_ACTION_LOG_COLUMNS,
    DEFAULT_CONTROLLER_LIST,
    POLICY_COMPARISON_COLUMNS,
    SUMMARY_COLUMNS,
    ClosedLoopCampaignCase,
    ClosedLoopCampaignConfig,
    compute_policy_comparison_rows,
    default_campaign_action_log_path,
    default_campaign_raw_json_path,
    format_failed_summary_row,
    generate_campaign_cases,
    limit_campaign_cases,
    parse_campaign_controller_types,
    read_campaign_action_log_csv,
    run_closed_loop_campaign,
    validate_campaign_output_integrity,
    write_campaign_action_log_csv,
    write_policy_comparison_csv,
    write_summary_csv,
)
from vsm_sim.policy import REQUIRED_BEST_PARAM_COLUMNS


def write_best_csv(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(REQUIRED_BEST_PARAM_COLUMNS))
        writer.writeheader()
        for scr in (2.0, 3.0, 5.0, 10.0):
            for dmag in (0.02, 0.05, 0.10):
                writer.writerow(
                    {
                        "SCR": scr,
                        "disturbance_mag": dmag,
                        "best_J": 0.20,
                        "best_D": 4.0,
                        "best_Xg": compute_xg_from_scr(scr),
                        "score": 0.1,
                    }
                )


def make_result(case: ClosedLoopCampaignCase, *, final_J: float | None = None) -> dict:
    xg = compute_xg_from_scr(case.SCR)
    t = [0.0, 0.25, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0]
    disturbance_time = min(case.disturbance_time, 0.5)
    freq = [
        50.0
        if value < disturbance_time
        else 50.0 - 0.05 * math.exp(-2.0 * (value - disturbance_time))
        for value in t
    ]
    voltage = [
        1.0
        if value < disturbance_time
        else 1.0 - 0.02 * math.exp(-2.0 * (value - disturbance_time))
        for value in t
    ]
    return {
        "meta": {
            "case_id": case.case_id,
            "J": case.initial_J,
            "D": case.initial_D,
            "J_initial": case.initial_J,
            "D_initial": case.initial_D,
            "J_final": case.initial_J if final_J is None else final_J,
            "D_final": case.initial_D,
            "SCR": case.SCR,
            "Xg": xg,
            "grid_strength_source": "SCR",
            "scr_mapping_assumption": SCR_MAPPING_ASSUMPTION,
            "Xf": 0.15,
            "P_ref": 0.20,
            "E0": 1.0,
            "Vg": 1.0,
            "disturbance_mag": case.disturbance_mag,
            "disturbance_time": disturbance_time,
            "sim_time": t[-1],
            "delta0": math.asin(0.20 * (0.15 + xg)),
            "model": "phase2_min_vsm",
            "controller_type": case.controller_type,
            "closed_loop_mode": "piecewise_segmented",
            "closed_loop_state_mode": "simulink_final_state",
            "segment_duration": case.segment_duration,
            "action_count": 1,
            "max_step": case.max_step,
        },
        "t": t,
        "signals": {
            "freq": freq,
            "voltage": voltage,
            "P": [0.2 + case.disturbance_mag for _ in t],
            "Q": [0.0 for _ in t],
        },
    }


def make_action_row(case: ClosedLoopCampaignCase) -> dict:
    return format_action_row(
        case_id=case.case_id,
        segment=SegmentWindow(0, 0.0, case.segment_duration),
        observed={"freq": 50.0, "voltage": 1.0, "P": 0.2, "Q": 0.0},
        estimated_rocof=0.0,
        J_old=case.initial_J,
        D_old=case.initial_D,
        J_new=case.initial_J,
        D_new=case.initial_D,
        controller_type=case.controller_type,
        reason="synthetic",
        state_mode="simulink_final_state",
        status="success",
        error_message="",
    )


class FakePiecewiseRunner:
    def __init__(self, *, fail_first: bool = False) -> None:
        self.fail_first = fail_first
        self.calls: list[dict] = []

    def __call__(self, **kwargs: Any) -> Mapping[str, Any]:
        self.calls.append(kwargs)
        case = ClosedLoopCampaignCase(
            controller_type=kwargs["controller_type"],
            SCR=kwargs["SCR"],
            disturbance_mag=kwargs["disturbance_mag"],
            disturbance_time=kwargs["disturbance_time"],
            sim_time=kwargs["sim_time"],
            segment_duration=kwargs["segment_duration"],
            initial_J=kwargs["initial_J"],
            initial_D=kwargs["initial_D"],
            max_step=kwargs["max_step"],
        )
        if self.fail_first and len(self.calls) == 1:
            raise RuntimeError("synthetic campaign failure")

        final_j = 0.20 if case.controller_type == "gain_scheduled" else case.initial_J
        result = make_result(case, final_J=final_j)
        save_result_json(result, str(kwargs["raw_output"]))
        action_row = make_action_row(case)
        action_row["J_new"] = final_j
        return {"status": "success", "result": result, "action_rows": [action_row]}


def campaign_config(tmp_path: Path, **overrides: Any) -> ClosedLoopCampaignConfig:
    best_csv = tmp_path / "best.csv"
    write_best_csv(best_csv)
    values = {
        "SCR_list": [2.0],
        "disturbance_mag_list": [0.02],
        "controller_list": ["fixed", "gain_scheduled"],
        "segment_duration_list": [0.5],
        "disturbance_time": 0.5,
        "sim_time": 2.0,
        "initial_J": 0.10,
        "initial_D": 2.0,
        "max_step": 0.01,
        "raw_dir": tmp_path / "raw",
        "summary_csv": tmp_path / "summary.csv",
        "action_log_csv": tmp_path / "actions.csv",
        "policy_comparison_csv": tmp_path / "comparison.csv",
        "best_csv": best_csv,
        "ai_model_json": tmp_path / "missing_ai.json",
        "project_dir": Path(__file__).resolve().parents[1],
    }
    values.update(overrides)
    return ClosedLoopCampaignConfig(**values)


def summary_row(
    *,
    controller_type: str,
    rocof_abs_max: Any = 1.0,
    nadir: Any = 49.8,
    settling_time_freq: Any = 1.0,
    max_voltage_dev: Any = 0.02,
    status: str = "success",
    error_message: str = "",
) -> dict:
    case = ClosedLoopCampaignCase(
        controller_type=controller_type,
        SCR=2.0,
        disturbance_mag=0.05,
        segment_duration=0.5,
    )
    row = {column: "" for column in SUMMARY_COLUMNS}
    row.update(
        {
            "case_id": case.case_id,
            "controller_type": controller_type,
            "SCR": 2.0,
            "Xg": 0.5,
            "disturbance_mag": 0.05,
            "disturbance_time": 1.0,
            "sim_time": 5.0,
            "segment_duration": 0.5,
            "initial_J": 0.10,
            "initial_D": 2.0,
            "final_J": 0.10,
            "final_D": 2.0,
            "action_count": 10,
            "closed_loop_mode": "piecewise_segmented",
            "closed_loop_state_mode": "simulink_final_state",
            "rocof_abs_max": rocof_abs_max,
            "rocof_max": rocof_abs_max,
            "rocof_min": -float(rocof_abs_max) if isinstance(rocof_abs_max, float) else "",
            "nadir": nadir,
            "freq_peak": 50.0,
            "settling_time_freq": settling_time_freq,
            "settling_time_voltage": 1.2,
            "max_voltage_dev": max_voltage_dev,
            "steady_state_error_freq": 0.0,
            "steady_state_error_voltage": 0.0,
            "raw_json_path": "raw.json",
            "action_log_path": "actions.csv",
            "status": status,
            "error_message": error_message,
        }
    )
    return row


def test_campaign_case_grid_generation_default_count_and_order() -> None:
    cases = generate_campaign_cases(ai_model_json=Path("missing_ai.json"))

    assert len(cases) == 24
    assert cases[0] == ClosedLoopCampaignCase("fixed", 2.0, 0.02, 0.5)
    assert cases[1] == ClosedLoopCampaignCase("gain_scheduled", 2.0, 0.02, 0.5)
    assert cases[-1] == ClosedLoopCampaignCase("gain_scheduled", 10.0, 0.10, 0.5)


def test_campaign_case_id_generation_is_deterministic() -> None:
    case = ClosedLoopCampaignCase("fixed", 2.0, 0.05, 0.5, sim_time=5.0)

    assert case.case_id == (
        "closed_loop_fixed__SCR_2p0000__dmag_0p0500__seg_0p5000__sim_5p0000"
    )
    assert ClosedLoopCampaignCase("fixed", 2.0, 0.05, 0.5, sim_time=5.0).case_id == case.case_id


def test_limit_behavior_preserves_first_n_cases() -> None:
    cases = generate_campaign_cases(
        SCR_list=[2.0],
        disturbance_mag_list=[0.02, 0.05],
        controller_list=DEFAULT_CONTROLLER_LIST,
        segment_duration_list=[0.5],
    )

    assert limit_campaign_cases(cases, None) == cases
    assert limit_campaign_cases(cases, 2) == cases[:2]
    assert limit_campaign_cases(cases, 0) == []
    with pytest.raises(ValueError, match="limit"):
        limit_campaign_cases(cases, -1)


def test_dry_run_does_not_call_matlab_or_write_outputs(tmp_path: Path) -> None:
    config = campaign_config(tmp_path, dry_run=True)

    def fail_if_called(**kwargs: Any) -> Mapping[str, Any]:
        raise AssertionError("MATLAB runner should not be called during dry-run.")

    result = run_closed_loop_campaign(config, piecewise_runner=fail_if_called)

    assert result["status"] == "dry_run"
    assert result["case_count"] == 2
    assert not Path(config.summary_csv).exists()
    assert not Path(config.action_log_csv).exists()


def test_fixed_and_gain_scheduled_controller_parsing(tmp_path: Path) -> None:
    controllers = parse_campaign_controller_types(
        [" fixed ", "gain_scheduled", "fixed"],
        include_ai=False,
        ai_model_json=tmp_path / "missing.json",
    )

    assert controllers == ("fixed", "gain_scheduled")
    with pytest.raises(ValueError, match="controller_type"):
        parse_campaign_controller_types(["bad"], include_ai=False)


def test_ai_is_skipped_unless_include_ai_is_passed(tmp_path: Path) -> None:
    model_json = tmp_path / "ai_score_surrogate.json"
    model_json.write_text("{}", encoding="utf-8")

    assert parse_campaign_controller_types(["ai"], include_ai=False, ai_model_json=model_json) == ()
    assert parse_campaign_controller_types(["fixed"], include_ai=True, ai_model_json=tmp_path / "missing.json") == ("fixed",)
    assert parse_campaign_controller_types(["fixed"], include_ai=True, ai_model_json=model_json) == ("fixed", "ai")


def test_summary_row_schema_is_stable(tmp_path: Path) -> None:
    row = format_failed_summary_row(
        case=ClosedLoopCampaignCase("fixed", 2.0, 0.02, 0.5),
        raw_json_path=tmp_path / "raw.json",
        action_log_path=tmp_path / "actions.csv",
        error_message="failed",
    )

    assert list(row.keys()) == list(SUMMARY_COLUMNS)


def test_action_log_schema_is_stable() -> None:
    assert list(CAMPAIGN_ACTION_LOG_COLUMNS) == [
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
    ]


def test_failed_case_records_status_and_campaign_continues(tmp_path: Path) -> None:
    config = campaign_config(tmp_path)
    runner = FakePiecewiseRunner(fail_first=True)

    result = run_closed_loop_campaign(config, piecewise_runner=runner)

    assert result["status"] == "completed_with_failures"
    assert result["failed_count"] == 1
    assert len(runner.calls) == 2
    assert result["summary_rows"][0]["status"] == "failed"
    assert "synthetic campaign failure" in result["summary_rows"][0]["error_message"]
    assert result["summary_rows"][1]["status"] == "success"


def test_resume_skips_existing_raw_json(tmp_path: Path) -> None:
    config = campaign_config(
        tmp_path,
        controller_list=["fixed"],
        resume=True,
    )
    case = generate_campaign_cases(
        SCR_list=config.SCR_list,
        disturbance_mag_list=config.disturbance_mag_list,
        controller_list=config.controller_list,
        segment_duration_list=config.segment_duration_list,
        disturbance_time=config.disturbance_time,
        sim_time=config.sim_time,
        initial_J=config.initial_J,
        initial_D=config.initial_D,
        max_step=config.max_step,
    )[0]
    raw_path = default_campaign_raw_json_path(case, config.raw_dir)
    save_result_json(make_result(case), str(raw_path))

    def fail_if_called(**kwargs: Any) -> Mapping[str, Any]:
        raise AssertionError("Existing raw JSON should be skipped in resume mode.")

    result = run_closed_loop_campaign(config, piecewise_runner=fail_if_called)

    assert result["summary_rows"][0]["status"] == "success"
    assert result["summary_rows"][0]["raw_json_path"] == str(raw_path)
    assert result["summary_rows"][0]["action_log_recovery_status"] == "missing"
    assert result["integrity_report"]["missing_action_case_ids"] == [case.case_id]


def test_resume_with_existing_per_case_action_log_restores_action_rows(
    tmp_path: Path,
) -> None:
    config = campaign_config(
        tmp_path,
        controller_list=["fixed"],
        resume=True,
    )
    case = generate_campaign_cases(
        SCR_list=config.SCR_list,
        disturbance_mag_list=config.disturbance_mag_list,
        controller_list=config.controller_list,
        segment_duration_list=config.segment_duration_list,
        disturbance_time=config.disturbance_time,
        sim_time=config.sim_time,
        initial_J=config.initial_J,
        initial_D=config.initial_D,
        max_step=config.max_step,
    )[0]
    raw_path = default_campaign_raw_json_path(case, config.raw_dir)
    per_case_action_log = default_campaign_action_log_path(case, config.raw_dir)
    save_result_json(make_result(case), str(raw_path))
    write_campaign_action_log_csv(per_case_action_log, [make_action_row(case)])

    def fail_if_called(**kwargs: Any) -> Mapping[str, Any]:
        raise AssertionError("Existing raw JSON should be skipped in resume mode.")

    result = run_closed_loop_campaign(config, piecewise_runner=fail_if_called)
    aggregate_rows = read_campaign_action_log_csv(config.action_log_csv)

    assert result["status"] == "success"
    assert result["summary_rows"][0]["action_log_recovery_status"] == "recovered"
    assert result["summary_rows"][0]["per_case_action_log_path"] == str(per_case_action_log)
    assert len(result["action_rows"]) == 1
    assert len(aggregate_rows) == 1
    assert aggregate_rows[0]["case_id"] == case.case_id
    assert result["integrity_report"]["status"] == "pass"


def test_run_writes_per_case_action_log_and_aggregate_count_matches_sum(
    tmp_path: Path,
) -> None:
    config = campaign_config(tmp_path)
    runner = FakePiecewiseRunner()

    result = run_closed_loop_campaign(config, piecewise_runner=runner)
    aggregate_rows = read_campaign_action_log_csv(config.action_log_csv)
    expected_action_rows = sum(int(row["action_count"]) for row in result["summary_rows"])

    assert result["status"] == "success"
    assert len(aggregate_rows) == expected_action_rows
    assert result["integrity_report"]["expected_action_rows"] == expected_action_rows
    assert result["integrity_report"]["actual_action_rows"] == expected_action_rows
    for row in result["summary_rows"]:
        per_case_path = Path(row["per_case_action_log_path"])
        assert per_case_path.exists()
        assert len(read_campaign_action_log_csv(per_case_path)) == int(row["action_count"])


def test_integrity_helper_reports_missing_action_case_ids() -> None:
    fixed = summary_row(controller_type="fixed")
    action_row = make_action_row(
        ClosedLoopCampaignCase("fixed", 2.0, 0.05, 0.5),
    )

    report = validate_campaign_output_integrity(
        summary_rows=[fixed],
        action_rows=[action_row],
        expected_summary_rows=1,
    )

    assert report.status == "missing_action_rows"
    assert report.expected_summary_rows == 1
    assert report.actual_summary_rows == 1
    assert report.expected_action_rows == 10
    assert report.actual_action_rows == 1
    assert report.missing_action_case_ids == (fixed["case_id"],)


def test_policy_comparison_computes_metric_deltas_correctly() -> None:
    rows = compute_policy_comparison_rows(
        [
            summary_row(controller_type="fixed", rocof_abs_max=1.0, nadir=49.8, settling_time_freq=1.5, max_voltage_dev=0.04),
            summary_row(controller_type="gain_scheduled", rocof_abs_max=0.8, nadir=49.9, settling_time_freq=1.0, max_voltage_dev=0.02),
        ]
    )

    assert len(rows) == 1
    row = rows[0]
    assert row["delta_rocof_abs_max_vs_fixed"] == pytest.approx(-0.2)
    assert row["delta_nadir_deviation_vs_fixed"] == pytest.approx(-0.1)
    assert row["delta_settling_time_freq_vs_fixed"] == pytest.approx(-0.5)
    assert row["delta_max_voltage_dev_vs_fixed"] == pytest.approx(-0.02)
    assert row["rocof_abs_max_improved_vs_fixed"] is True


def test_nadir_deviation_uses_absolute_distance_from_50_hz() -> None:
    rows = compute_policy_comparison_rows(
        [
            summary_row(controller_type="fixed", nadir=50.1),
            summary_row(controller_type="gain_scheduled", nadir=49.8),
        ]
    )

    assert rows[0]["fixed_nadir_deviation"] == pytest.approx(0.1)
    assert rows[0]["nadir_deviation"] == pytest.approx(0.2)
    assert rows[0]["delta_nadir_deviation_vs_fixed"] == pytest.approx(0.1)
    assert rows[0]["nadir_deviation_improved_vs_fixed"] is False


def test_missing_metrics_do_not_create_false_improvement_claims() -> None:
    rows = compute_policy_comparison_rows(
        [
            summary_row(controller_type="fixed", rocof_abs_max=1.0),
            summary_row(controller_type="gain_scheduled", rocof_abs_max="nan"),
        ]
    )

    assert rows[0]["status"] == "missing_metrics"
    assert rows[0]["delta_rocof_abs_max_vs_fixed"] == ""
    assert rows[0]["rocof_abs_max_improved_vs_fixed"] == ""


def test_output_csv_column_order_is_stable(tmp_path: Path) -> None:
    summary_csv = tmp_path / "summary.csv"
    actions_csv = tmp_path / "actions.csv"
    comparison_csv = tmp_path / "comparison.csv"
    write_summary_csv(summary_csv, [summary_row(controller_type="fixed")])
    write_campaign_action_log_csv(actions_csv, [])
    write_policy_comparison_csv(comparison_csv, [])

    with summary_csv.open("r", newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == list(SUMMARY_COLUMNS)
    with actions_csv.open("r", newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == list(CAMPAIGN_ACTION_LOG_COLUMNS)
    with comparison_csv.open("r", newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == list(POLICY_COMPARISON_COLUMNS)


def test_cli_dry_run_and_analysis_script_do_not_require_matlab(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    best_csv = tmp_path / "best.csv"
    summary_csv = tmp_path / "summary.csv"
    comparison_csv = tmp_path / "comparison.csv"
    write_best_csv(best_csv)
    write_summary_csv(
        summary_csv,
        [
            summary_row(controller_type="fixed"),
            summary_row(controller_type="gain_scheduled", rocof_abs_max=0.8),
        ],
    )

    dry_run_code = campaign_main(
        [
            "--dry-run",
            "--limit",
            "1",
            "--best-csv",
            str(best_csv),
            "--summary-csv",
            str(tmp_path / "planned_summary.csv"),
            "--action-log-csv",
            str(tmp_path / "planned_actions.csv"),
            "--policy-comparison-csv",
            str(tmp_path / "planned_comparison.csv"),
            "--raw-dir",
            str(tmp_path / "raw"),
        ]
    )
    analysis_code = analyze_campaign_main(
        [
            "--input-csv",
            str(summary_csv),
            "--output-csv",
            str(comparison_csv),
        ]
    )
    captured = capsys.readouterr()

    assert dry_run_code == 0
    assert analysis_code == 0
    assert "Dry run only: MATLAB was not started." in captured.out
    assert comparison_csv.exists()


def test_cli_accepts_space_and_comma_separated_lists(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    best_csv = tmp_path / "best.csv"
    write_best_csv(best_csv)

    comma_code = campaign_main(
        [
            "--dry-run",
            "--controllers",
            "fixed,gain_scheduled",
            "--SCR-list",
            "2,3",
            "--disturbance-mag-list",
            "0.02,0.05",
            "--segment-duration-list",
            "0.5,1.0",
            "--best-csv",
            str(best_csv),
            "--raw-dir",
            str(tmp_path / "raw_comma"),
        ]
    )
    space_code = campaign_main(
        [
            "--dry-run",
            "--controllers",
            "fixed",
            "gain_scheduled",
            "--SCR-list",
            "2",
            "3",
            "--disturbance-mag-list",
            "0.02",
            "0.05",
            "--segment-duration-list",
            "0.5",
            "1.0",
            "--best-csv",
            str(best_csv),
            "--raw-dir",
            str(tmp_path / "raw_space"),
        ]
    )
    captured = capsys.readouterr()

    assert comma_code == 0
    assert space_code == 0
    assert captured.out.count("Planned campaign cases: 16") == 2


@pytest.mark.skipif(
    os.environ.get("RUN_MATLAB_TESTS") != "1",
    reason="Set RUN_MATLAB_TESTS=1 to run MATLAB/Simulink integration tests.",
)
def test_closed_loop_campaign_matlab_smoke_short_cases(tmp_path: Path) -> None:
    best_csv = tmp_path / "best.csv"
    write_best_csv(best_csv)
    config = ClosedLoopCampaignConfig(
        SCR_list=[2.0],
        disturbance_mag_list=[0.02],
        controller_list=["fixed", "gain_scheduled"],
        segment_duration_list=[0.5],
        disturbance_time=1.0,
        sim_time=1.5,
        initial_J=0.10,
        initial_D=2.0,
        max_step=0.01,
        raw_dir=tmp_path / "raw",
        summary_csv=tmp_path / "summary.csv",
        action_log_csv=tmp_path / "actions.csv",
        policy_comparison_csv=tmp_path / "comparison.csv",
        best_csv=best_csv,
    )

    result = run_closed_loop_campaign(config)
    if result["failed_count"]:
        messages = " ".join(str(row.get("error_message", "")) for row in result["summary_rows"])
        if "matlab" in messages.lower():
            pytest.skip(f"MATLAB unavailable or failed to start: {messages}")

    assert result["failed_count"] == 0
    assert [row["controller_type"] for row in result["summary_rows"]] == [
        "fixed",
        "gain_scheduled",
    ]
