import csv
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

import pytest

from experiments.analyze_independent_validation import main as analyze_validation_main
from experiments.run_independent_validation import main as run_validation_main
from vsm_sim.api import SCR_MAPPING_ASSUMPTION, compute_xg_from_scr, save_result_json
from vsm_sim.closed_loop import SegmentWindow, format_action_row
from vsm_sim.independent_validation import (
    ACTION_LOG_COLUMNS,
    DEFAULT_VALIDATION_DISTURBANCE_MAG_LIST,
    DEFAULT_VALIDATION_SCR_LIST,
    INTEGRITY_COLUMNS,
    POLICY_COMPARISON_COLUMNS,
    SUMMARY_COLUMNS,
    AIValidationPolicyAdapter,
    ClosedLoopDerivedScheduleValidationPolicyAdapter,
    FixedValidationPolicyAdapter,
    IndependentValidationCase,
    IndependentValidationConfig,
    OneShotGainScheduledValidationPolicyAdapter,
    analyze_independent_validation_csv,
    build_validation_policy_adapter,
    classify_delta,
    compute_integrity_table,
    compute_policy_comparison_rows,
    count_improvement_states,
    default_validation_action_log_path,
    default_validation_raw_json_path,
    format_failed_summary_row,
    generate_validation_cases,
    make_independent_validation_case_id,
    parse_validation_controller_types,
    read_action_log_csv,
    render_key_findings_markdown,
    resolve_validation_controllers,
    run_independent_validation,
    validate_withheld_grid,
    write_action_log_csv,
    write_integrity_csv,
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


def write_ai_model(path: Path) -> None:
    payload = {
        "schema_version": 1,
        "model_type": "knn",
        "k": 1,
        "feature_columns": ["SCR", "disturbance_mag", "J", "D"],
        "target_column": "score",
        "feature_mins": [2.0, 0.02, 0.10, 2.0],
        "feature_spans": [1.0, 0.01, 0.10, 2.0],
        "training_features": [[2.0, 0.02, 0.10, 2.0]],
        "training_targets": [0.5],
        "candidate_J_values": [0.10, 0.20],
        "candidate_D_values": [2.0, 4.0],
        "source_csv": "original_batch_sweep_scored.csv",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def make_metrics(*, rocof: float = 1.0, nadir: float = 49.9, settling: float = 1.0, voltage: float = 0.02) -> dict:
    return {
        "rocof_abs_max": rocof,
        "rocof_max": rocof,
        "rocof_min": -rocof,
        "nadir": nadir,
        "freq_peak": 50.01,
        "settling_time_freq": settling,
        "settling_time_voltage": 1.1,
        "max_voltage_dev": voltage,
        "steady_state_error_freq": 0.0,
        "steady_state_error_voltage": 0.0,
    }


def make_result(case: IndependentValidationCase, *, final_J: float | None = None) -> dict:
    xg = compute_xg_from_scr(case.SCR)
    t = [0.0, 0.5, 0.99, 1.0, 1.05, 1.1, 1.5, 2.0, 3.0, 4.0, 5.0]
    freq = [
        50.0
        if value < case.disturbance_time
        else 50.0 - 0.05 * math.exp(-2.0 * (value - case.disturbance_time))
        for value in t
    ]
    voltage = [
        1.0
        if value < case.disturbance_time
        else 1.0 - 0.02 * math.exp(-2.0 * (value - case.disturbance_time))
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
            "disturbance_time": case.disturbance_time,
            "sim_time": case.sim_time,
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


def make_closed_loop_action_row(case: IndependentValidationCase) -> dict:
    return format_action_row(
        case_id="closed_loop_internal_case",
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
        case = IndependentValidationCase(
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
            raise RuntimeError("synthetic validation failure")
        final_j = 0.20 if case.controller_type != "fixed" else case.initial_J
        return {
            "status": "success",
            "result": make_result(case, final_J=final_j),
            "metrics": make_metrics(rocof=0.8 if case.controller_type != "fixed" else 1.0),
            "action_rows": [make_closed_loop_action_row(case)],
        }


def validation_config(tmp_path: Path, **overrides: Any) -> IndependentValidationConfig:
    best_csv = tmp_path / "best.csv"
    ai_model = tmp_path / "ai_model.json"
    write_best_csv(best_csv)
    write_ai_model(ai_model)
    values = {
        "SCR_list": [2.5],
        "disturbance_mag_list": [0.035],
        "controller_list": ["fixed", "one_shot_gain_scheduled"],
        "segment_duration_list": [0.5],
        "disturbance_time": 1.0,
        "sim_time": 5.0,
        "initial_J": 0.10,
        "initial_D": 2.0,
        "max_step": 0.01,
        "best_csv": best_csv,
        "ai_model_json": ai_model,
        "closed_loop_derived_csv": tmp_path / "missing_schedule.csv",
        "raw_dir": tmp_path / "raw",
        "summary_csv": tmp_path / "summary.csv",
        "action_log_csv": tmp_path / "actions.csv",
        "project_dir": Path(__file__).resolve().parents[1],
    }
    values.update(overrides)
    return IndependentValidationConfig(**values)


def summary_row(
    *,
    controller_type: str,
    rocof_abs_max: Any = 1.0,
    nadir: Any = 49.8,
    nadir_deviation: Any = "",
    settling_time_freq: Any = 1.5,
    max_voltage_dev: Any = 0.04,
    action_count: int = 1,
    status: str = "success",
    per_case_action_log_path: str = "case_actions.csv",
) -> dict:
    case = IndependentValidationCase(
        controller_type=controller_type,
        SCR=2.5,
        disturbance_mag=0.035,
        segment_duration=0.5,
    )
    row = {column: "" for column in SUMMARY_COLUMNS}
    row.update(
        {
            "case_id": case.case_id,
            "controller_type": controller_type,
            "SCR": case.SCR,
            "Xg": case.Xg,
            "disturbance_mag": case.disturbance_mag,
            "disturbance_time": case.disturbance_time,
            "sim_time": case.sim_time,
            "segment_duration": case.segment_duration,
            "initial_J": 0.10,
            "initial_D": 2.0,
            "final_J": 0.10,
            "final_D": 2.0,
            "action_count": action_count,
            "closed_loop_mode": "piecewise_segmented",
            "closed_loop_state_mode": "simulink_final_state",
            "rocof_abs_max": rocof_abs_max,
            "rocof_max": rocof_abs_max,
            "rocof_min": -float(rocof_abs_max) if isinstance(rocof_abs_max, float) else "",
            "nadir": nadir,
            "nadir_deviation": nadir_deviation,
            "freq_peak": 50.0,
            "settling_time_freq": settling_time_freq,
            "settling_time_voltage": 1.0,
            "max_voltage_dev": max_voltage_dev,
            "steady_state_error_freq": 0.0,
            "steady_state_error_voltage": 0.0,
            "raw_json_path": "raw.json",
            "per_case_action_log_path": per_case_action_log_path,
            "status": status,
            "error_message": "",
        }
    )
    return row


def action_row(case_id: str) -> dict:
    row = {column: "" for column in ACTION_LOG_COLUMNS}
    row.update(
        {
            "case_id": case_id,
            "controller_type": "fixed",
            "SCR": 2.5,
            "disturbance_mag": 0.035,
            "segment_index": 0,
            "t_start": 0.0,
            "t_end": 0.5,
            "J_old": 0.10,
            "D_old": 2.0,
            "J_new": 0.10,
            "D_new": 2.0,
            "status": "success",
        }
    )
    return row


def test_validation_grid_generation_uses_withheld_points() -> None:
    cases = generate_validation_cases()

    assert len(cases) == 12
    assert sorted({case.SCR for case in cases}) == list(DEFAULT_VALIDATION_SCR_LIST)
    assert sorted({case.disturbance_mag for case in cases}) == list(
        DEFAULT_VALIDATION_DISTURBANCE_MAG_LIST
    )
    assert all(case.SCR not in {2.0, 3.0, 5.0, 10.0} for case in cases)
    assert all(case.disturbance_mag not in {0.02, 0.05, 0.10} for case in cases)


def test_anti_leakage_guard_rejects_original_grid_points() -> None:
    with pytest.raises(ValueError, match="withheld"):
        validate_withheld_grid(SCR_list=[2.0], disturbance_mag_list=[0.035])
    with pytest.raises(ValueError, match="withheld"):
        validate_withheld_grid(SCR_list=[2.5], disturbance_mag_list=[0.05])

    validate_withheld_grid(
        SCR_list=[2.0],
        disturbance_mag_list=[0.05],
        allow_original_grid_points=True,
    )


def test_deterministic_case_id_generation() -> None:
    case_id = make_independent_validation_case_id(
        controller_type="fixed",
        SCR=2.5,
        disturbance_mag=0.035,
        segment_duration=0.5,
        sim_time=5.0,
    )

    assert case_id == (
        "independent_validation_fixed__SCR_2p5000__dmag_0p0350__seg_0p5000__sim_5p0000"
    )
    assert case_id == make_independent_validation_case_id(
        controller_type="fixed",
        SCR=2.5,
        disturbance_mag=0.035,
        segment_duration=0.5,
        sim_time=5.0,
    )


def test_controller_parsing_supports_space_and_comma_forms(tmp_path: Path) -> None:
    ai_model = tmp_path / "ai.json"
    schedule = tmp_path / "schedule.csv"
    write_ai_model(ai_model)
    write_best_csv(schedule)

    assert parse_validation_controller_types(
        ["fixed", "one_shot_gain_scheduled"],
    ) == ("fixed", "one_shot_gain_scheduled")
    assert parse_validation_controller_types(
        ["fixed,one_shot_gain_scheduled,ai"],
        include_ai=True,
        ai_model_json=ai_model,
    ) == ("fixed", "one_shot_gain_scheduled", "ai")
    assert parse_validation_controller_types(
        ["fixed", "closed_loop_derived_schedule"],
        include_closed_loop_derived=True,
        closed_loop_derived_csv=schedule,
    ) == ("fixed", "closed_loop_derived_schedule")


def test_dry_run_does_not_start_matlab(tmp_path: Path) -> None:
    config = validation_config(tmp_path, dry_run=True)

    def fail_if_called(**kwargs: Any) -> Mapping[str, Any]:
        raise AssertionError("MATLAB runner should not be called in dry-run.")

    result = run_independent_validation(config, piecewise_runner=fail_if_called)

    assert result["status"] == "dry_run"
    assert result["case_count"] == 2
    assert not Path(config.summary_csv).exists()
    assert not Path(config.action_log_csv).exists()


def test_fixed_controller_adapter_works() -> None:
    adapter = FixedValidationPolicyAdapter(J=0.10, D=2.0)

    recommendation = adapter.recommend(SCR=2.5, disturbance_mag=0.035)

    assert recommendation["J"] == pytest.approx(0.10)
    assert recommendation["D"] == pytest.approx(2.0)


def test_one_shot_adapter_uses_existing_policy_without_modifying_csv(tmp_path: Path) -> None:
    best_csv = tmp_path / "best.csv"
    write_best_csv(best_csv)
    before = best_csv.read_text(encoding="utf-8")

    adapter = OneShotGainScheduledValidationPolicyAdapter(best_csv=best_csv)
    recommendation = adapter.recommend(SCR=2.5, disturbance_mag=0.035)

    assert recommendation["match_type"] == "nearest"
    assert recommendation["J"] == pytest.approx(0.20)
    assert best_csv.read_text(encoding="utf-8") == before


def test_ai_adapter_loads_existing_model_without_retraining(tmp_path: Path) -> None:
    model_json = tmp_path / "ai_model.json"
    write_ai_model(model_json)

    adapter = AIValidationPolicyAdapter(model_json=model_json)
    recommendation = adapter.recommend(SCR=2.5, disturbance_mag=0.035)

    assert recommendation["candidate_count"] == 4
    assert adapter.model_json == model_json


def test_closed_loop_derived_controller_is_skipped_when_source_missing(tmp_path: Path) -> None:
    resolution = resolve_validation_controllers(
        ["fixed", "closed_loop_derived_schedule"],
        include_closed_loop_derived=True,
        closed_loop_derived_csv=tmp_path / "missing.csv",
    )

    assert resolution.controllers == ("fixed",)
    assert resolution.skipped[0].controller_type == "closed_loop_derived_schedule"
    assert "missing" in resolution.skipped[0].reason.lower()
    with pytest.raises(FileNotFoundError, match="Closed-loop-derived"):
        build_validation_policy_adapter(
            "closed_loop_derived_schedule",
            closed_loop_derived_csv=tmp_path / "missing.csv",
        )


def test_summary_row_schema_is_stable(tmp_path: Path) -> None:
    row = format_failed_summary_row(
        case=IndependentValidationCase("fixed", 2.5, 0.035, 0.5),
        raw_json_path=tmp_path / "raw.json",
        per_case_action_log_path=tmp_path / "actions.csv",
        error_message="failed",
    )

    assert list(row.keys()) == list(SUMMARY_COLUMNS)


def test_action_log_schema_is_stable() -> None:
    assert list(ACTION_LOG_COLUMNS) == [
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
    ]


def test_failed_case_records_status_and_campaign_continues(tmp_path: Path) -> None:
    config = validation_config(tmp_path)
    runner = FakePiecewiseRunner(fail_first=True)

    result = run_independent_validation(config, piecewise_runner=runner)

    assert result["status"] == "completed_with_failures"
    assert result["failed_count"] == 1
    assert len(runner.calls) == 2
    assert result["summary_rows"][0]["status"] == "failed"
    assert "synthetic validation failure" in result["summary_rows"][0]["error_message"]
    assert result["summary_rows"][1]["status"] == "success"


def test_resume_behavior_restores_per_case_action_logs(tmp_path: Path) -> None:
    config = validation_config(tmp_path, controller_list=["fixed"], resume=True)
    case = generate_validation_cases(
        SCR_list=config.SCR_list,
        disturbance_mag_list=config.disturbance_mag_list,
        controller_list=config.controller_list,
        segment_duration_list=config.segment_duration_list,
        disturbance_time=config.disturbance_time,
        sim_time=config.sim_time,
        initial_J=config.initial_J,
        initial_D=config.initial_D,
        max_step=config.max_step,
        allow_original_grid_points=config.allow_original_grid_points,
    )[0]
    raw_path = default_validation_raw_json_path(case, config.raw_dir)
    per_case_log = default_validation_action_log_path(case, config.raw_dir)
    save_result_json(make_result(case), str(raw_path))
    write_action_log_csv(per_case_log, [action_row(case.case_id)])

    def fail_if_called(**kwargs: Any) -> Mapping[str, Any]:
        raise AssertionError("Existing raw JSON should be skipped in resume mode.")

    result = run_independent_validation(config, piecewise_runner=fail_if_called)
    aggregate = read_action_log_csv(config.action_log_csv)

    assert result["status"] == "success"
    assert len(result["action_rows"]) == 1
    assert len(aggregate) == 1
    assert aggregate[0]["case_id"] == case.case_id


def test_policy_comparison_computes_deltas_correctly() -> None:
    rows = compute_policy_comparison_rows(
        [
            summary_row(controller_type="fixed", rocof_abs_max=1.0, nadir=49.8, settling_time_freq=1.5, max_voltage_dev=0.04),
            summary_row(controller_type="one_shot_gain_scheduled", rocof_abs_max=0.8, nadir=49.9, settling_time_freq=1.0, max_voltage_dev=0.02),
        ]
    )

    assert len(rows) == 1
    row = rows[0]
    assert row["delta_rocof_abs_max_vs_fixed"] == pytest.approx(-0.2)
    assert row["delta_nadir_deviation_vs_fixed"] == pytest.approx(-0.1)
    assert row["delta_settling_time_freq_vs_fixed"] == pytest.approx(-0.5)
    assert row["delta_max_voltage_dev_vs_fixed"] == pytest.approx(-0.02)
    assert row["rocof_abs_max_vs_fixed"] == "improved"


def test_improvement_worsening_unchanged_count_uses_tolerance() -> None:
    rows = [
        {
            "controller_type": "ai",
            "status": "success",
            "delta_rocof_abs_max_vs_fixed": -1e-6,
            "rocof_abs_max_vs_fixed": classify_delta(-1e-6),
            "delta_nadir_deviation_vs_fixed": 1e-6,
            "nadir_deviation_vs_fixed": classify_delta(1e-6),
            "delta_settling_time_freq_vs_fixed": 5e-13,
            "settling_time_freq_vs_fixed": classify_delta(5e-13),
            "delta_max_voltage_dev_vs_fixed": 0.0,
            "max_voltage_dev_vs_fixed": classify_delta(0.0),
        }
    ]

    counts = count_improvement_states(rows)

    assert counts["ai"]["rocof_abs_max"]["improved"] == 1
    assert counts["ai"]["nadir_deviation"]["worsened"] == 1
    assert counts["ai"]["settling_time_freq"]["unchanged"] == 1
    assert counts["ai"]["max_voltage_dev"]["unchanged"] == 1


def test_integrity_table_detects_missing_action_rows(tmp_path: Path) -> None:
    fixed = summary_row(
        controller_type="fixed",
        action_count=2,
        per_case_action_log_path=str(tmp_path / "missing_actions.csv"),
    )

    integrity = compute_integrity_table(
        summary_rows=[fixed],
        action_rows=[action_row(fixed["case_id"])],
    )

    assert list(integrity.to_dict()) == list(INTEGRITY_COLUMNS)
    assert integrity.integrity_status == "fail"
    assert integrity.expected_action_rows == 2
    assert integrity.action_rows == 1


def test_integrity_table_resolves_windows_absolute_action_log_paths(
    tmp_path: Path,
) -> None:
    project_dir = tmp_path / "Phase2"
    raw_dir = tmp_path / "raw_fallback"
    per_case = project_dir / "results" / "raw" / "independent_validation" / "case_actions.csv"
    per_case.parent.mkdir(parents=True, exist_ok=True)
    per_case.write_text("placeholder", encoding="utf-8")
    windows_path = (
        "C:\\Users\\legacy\\repo\\Phase2\\results\\raw\\"
        "independent_validation\\case_actions.csv"
    )
    fixed = summary_row(
        controller_type="fixed",
        per_case_action_log_path=windows_path,
    )

    integrity = compute_integrity_table(
        summary_rows=[fixed],
        action_rows=[action_row(fixed["case_id"])],
        raw_dir=raw_dir,
        project_dir=project_dir,
    )

    assert integrity.integrity_status == "pass"
    assert integrity.per_case_action_logs == 1


def test_markdown_includes_anti_leakage_and_no_overclaim_statements(tmp_path: Path) -> None:
    per_case = tmp_path / "case_actions.csv"
    per_case.write_text("placeholder", encoding="utf-8")
    rows = [
        summary_row(controller_type="fixed", per_case_action_log_path=str(per_case)),
        summary_row(controller_type="ai", rocof_abs_max=0.8, max_voltage_dev=0.06, per_case_action_log_path=str(per_case)),
    ]
    comparison = compute_policy_comparison_rows(rows)
    integrity = compute_integrity_table(
        summary_rows=rows,
        action_rows=[action_row(rows[0]["case_id"]), action_row(rows[1]["case_id"])],
    )

    markdown = render_key_findings_markdown(
        summary_rows=rows,
        comparison_rows=comparison,
        integrity=integrity,
    )

    assert "withheld-point validation, not a new optimization" in markdown
    assert "not general superiority" in markdown
    assert "not retrained" in markdown


def test_analysis_cli_writes_required_outputs(tmp_path: Path) -> None:
    per_case = tmp_path / "case_actions.csv"
    per_case.write_text("placeholder", encoding="utf-8")
    summary_csv = tmp_path / "summary.csv"
    action_csv = tmp_path / "actions.csv"
    comparison_csv = tmp_path / "comparison.csv"
    integrity_csv = tmp_path / "integrity.csv"
    findings_md = tmp_path / "findings.md"
    fixed = summary_row(controller_type="fixed", per_case_action_log_path=str(per_case))
    adaptive = summary_row(
        controller_type="one_shot_gain_scheduled",
        rocof_abs_max=0.8,
        per_case_action_log_path=str(per_case),
    )
    write_summary_csv(summary_csv, [fixed, adaptive])
    write_action_log_csv(action_csv, [action_row(fixed["case_id"]), action_row(adaptive["case_id"])])

    code = analyze_validation_main(
        [
            "--summary-csv",
            str(summary_csv),
            "--action-log-csv",
            str(action_csv),
            "--output-comparison-csv",
            str(comparison_csv),
            "--output-integrity-csv",
            str(integrity_csv),
            "--output-md",
            str(findings_md),
            "--no-plots",
        ]
    )

    assert code == 0
    assert comparison_csv.exists()
    assert integrity_csv.exists()
    assert findings_md.exists()


def test_run_cli_accepts_dry_run_without_matlab(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    best_csv = tmp_path / "best.csv"
    write_best_csv(best_csv)

    code = run_validation_main(
        [
            "--dry-run",
            "--controllers",
            "fixed,one_shot_gain_scheduled",
            "--SCR-list",
            "2.5",
            "--disturbance-mag-list",
            "0.035",
            "--segment-duration-list",
            "0.5",
            "--best-csv",
            str(best_csv),
            "--raw-dir",
            str(tmp_path / "raw"),
            "--summary-csv",
            str(tmp_path / "summary.csv"),
            "--action-log-csv",
            str(tmp_path / "actions.csv"),
        ]
    )
    captured = capsys.readouterr()

    assert code == 0
    assert "Dry run only: MATLAB was not started." in captured.out
    assert "Planned independent validation cases: 2" in captured.out


def test_closed_loop_derived_adapter_loads_existing_schedule(tmp_path: Path) -> None:
    schedule = tmp_path / "closed_loop_schedule.csv"
    write_best_csv(schedule)

    adapter = ClosedLoopDerivedScheduleValidationPolicyAdapter(schedule_csv=schedule)
    recommendation = adapter.recommend(SCR=2.5, disturbance_mag=0.035)

    assert recommendation["J"] == pytest.approx(0.20)


@pytest.mark.skipif(
    os.environ.get("RUN_MATLAB_TESTS") != "1",
    reason="Set RUN_MATLAB_TESTS=1 to run MATLAB/Simulink integration tests.",
)
def test_independent_validation_matlab_smoke_fixed_short_case(tmp_path: Path) -> None:
    config = validation_config(
        tmp_path,
        SCR_list=[2.5],
        disturbance_mag_list=[0.035],
        controller_list=["fixed"],
        sim_time=1.5,
        segment_duration_list=[0.5],
    )

    result = run_independent_validation(config)
    if result["failed_count"]:
        messages = " ".join(str(row.get("error_message", "")) for row in result["summary_rows"])
        if "matlab" in messages.lower():
            pytest.skip(f"MATLAB unavailable or failed to start: {messages}")

    assert result["failed_count"] == 0
    assert result["summary_rows"][0]["controller_type"] == "fixed"
