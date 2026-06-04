import csv
import math
from pathlib import Path
from typing import Any

from experiments.repair_closed_loop_campaign_outputs import (
    STEP_16B_SUMMARY_FIELDS,
    repair_closed_loop_campaign_outputs,
)
from vsm_sim.api import SCR_MAPPING_ASSUMPTION, compute_xg_from_scr, save_result_json
from vsm_sim.closed_loop import SegmentWindow, format_action_row
from vsm_sim.closed_loop_campaign import (
    CAMPAIGN_ACTION_LOG_COLUMNS,
    SUMMARY_COLUMNS,
    ClosedLoopCampaignCase,
    ClosedLoopCampaignConfig,
    default_campaign_raw_json_path,
    read_campaign_action_log_csv,
    read_summary_csv,
    run_closed_loop_campaign,
    write_campaign_action_log_csv,
)


OLD_SUMMARY_COLUMNS = [
    column for column in SUMMARY_COLUMNS if column not in STEP_16B_SUMMARY_FIELDS
]


def test_repair_splits_aggregate_action_log_into_per_case_logs(
    tmp_path: Path,
) -> None:
    fixture = make_repair_fixture(tmp_path, counts=(2, 3))

    result = repair_closed_loop_campaign_outputs(
        summary_csv=fixture["summary_csv"],
        action_log_csv=fixture["action_log_csv"],
        raw_dir=fixture["raw_dir"],
        expected_summary_rows=2,
    )

    assert result.per_case_logs_written == 2
    for case, expected_count in zip(fixture["cases"], (2, 3), strict=True):
        per_case_path = fixture["raw_dir"] / f"{case.case_id}__actions.csv"
        rows = read_campaign_action_log_csv(per_case_path)
        assert len(rows) == expected_count
        assert {row["case_id"] for row in rows} == {case.case_id}


def test_repaired_summary_includes_step_16b_fields(tmp_path: Path) -> None:
    fixture = make_repair_fixture(tmp_path, counts=(1, 1))

    repair_closed_loop_campaign_outputs(
        summary_csv=fixture["summary_csv"],
        action_log_csv=fixture["action_log_csv"],
        raw_dir=fixture["raw_dir"],
        expected_summary_rows=2,
    )

    with fixture["summary_csv"].open("r", newline="", encoding="utf-8") as f:
        header = next(csv.reader(f))
    rows = read_summary_csv(fixture["summary_csv"])

    assert header == list(SUMMARY_COLUMNS)
    for field in STEP_16B_SUMMARY_FIELDS:
        assert field in header
    assert rows[0]["action_log_recovery_status"] == "repaired_from_aggregate"
    assert rows[0]["action_log_recovery_message"] == ""
    assert rows[0]["per_case_action_log_path"].endswith("__actions.csv")


def test_repaired_per_case_action_counts_match_summary_action_count(
    tmp_path: Path,
) -> None:
    fixture = make_repair_fixture(tmp_path, counts=(4, 2))

    repair_closed_loop_campaign_outputs(
        summary_csv=fixture["summary_csv"],
        action_log_csv=fixture["action_log_csv"],
        raw_dir=fixture["raw_dir"],
        expected_summary_rows=2,
    )

    rows = read_summary_csv(fixture["summary_csv"])
    for row in rows:
        per_case_rows = read_campaign_action_log_csv(row["per_case_action_log_path"])
        assert len(per_case_rows) == int(row["action_count"])


def test_repair_dry_run_does_not_write_files(tmp_path: Path) -> None:
    fixture = make_repair_fixture(tmp_path, counts=(1, 1))
    summary_before = fixture["summary_csv"].read_text(encoding="utf-8")

    result = repair_closed_loop_campaign_outputs(
        summary_csv=fixture["summary_csv"],
        action_log_csv=fixture["action_log_csv"],
        raw_dir=fixture["raw_dir"],
        dry_run=True,
        expected_summary_rows=2,
    )

    assert result.status == "dry_run"
    assert result.per_case_logs_written == 0
    assert fixture["summary_csv"].read_text(encoding="utf-8") == summary_before
    assert list(fixture["raw_dir"].glob("*__actions.csv")) == []


def test_repaired_integrity_validation_passes_after_repair(tmp_path: Path) -> None:
    fixture = make_repair_fixture(tmp_path, counts=(2, 3))

    result = repair_closed_loop_campaign_outputs(
        summary_csv=fixture["summary_csv"],
        action_log_csv=fixture["action_log_csv"],
        raw_dir=fixture["raw_dir"],
        expected_summary_rows=2,
    )

    assert result.integrity_report.status == "pass"
    assert result.integrity_report.actual_summary_rows == 2
    assert result.integrity_report.actual_action_rows == 5
    assert result.integrity_report.expected_action_rows == 5
    assert result.integrity_report.missing_action_case_ids == ()


def test_resume_with_repaired_per_case_logs_restores_aggregate_action_rows(
    tmp_path: Path,
) -> None:
    fixture = make_repair_fixture(tmp_path, counts=(3,))
    case = fixture["cases"][0]
    raw_json_path = default_campaign_raw_json_path(case, fixture["raw_dir"])
    save_result_json(make_result(case, action_count=3), str(raw_json_path))
    repair_closed_loop_campaign_outputs(
        summary_csv=fixture["summary_csv"],
        action_log_csv=fixture["action_log_csv"],
        raw_dir=fixture["raw_dir"],
        expected_summary_rows=1,
    )
    config = ClosedLoopCampaignConfig(
        SCR_list=[case.SCR],
        disturbance_mag_list=[case.disturbance_mag],
        controller_list=[case.controller_type],
        segment_duration_list=[case.segment_duration],
        disturbance_time=case.disturbance_time,
        sim_time=case.sim_time,
        initial_J=case.initial_J,
        initial_D=case.initial_D,
        max_step=case.max_step,
        raw_dir=fixture["raw_dir"],
        summary_csv=tmp_path / "resumed_summary.csv",
        action_log_csv=tmp_path / "resumed_actions.csv",
        policy_comparison_csv=tmp_path / "resumed_comparison.csv",
        best_csv=tmp_path / "not_used_best.csv",
        resume=True,
    )

    def fail_if_called(**kwargs: Any) -> dict:
        raise AssertionError("Resume should rebuild from raw JSON and per-case logs.")

    result = run_closed_loop_campaign(config, piecewise_runner=fail_if_called)
    aggregate_rows = read_campaign_action_log_csv(config.action_log_csv)

    assert result["status"] == "success"
    assert result["summary_rows"][0]["action_log_recovery_status"] == "recovered"
    assert len(result["action_rows"]) == 3
    assert len(aggregate_rows) == 3
    assert {row["case_id"] for row in aggregate_rows} == {case.case_id}
    assert result["integrity_report"]["status"] == "pass"


def test_gitignore_contains_simulink_cache_patterns() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    content = (repo_root / ".gitignore").read_text(encoding="utf-8")

    for pattern in ("slprj/", "**/slprj/", "*.slxc", "**/*.slxc"):
        assert pattern in content.splitlines()


def make_repair_fixture(
    tmp_path: Path,
    *,
    counts: tuple[int, ...],
) -> dict[str, Any]:
    raw_dir = tmp_path / "raw"
    summary_csv = tmp_path / "summary.csv"
    action_log_csv = tmp_path / "actions.csv"
    raw_dir.mkdir()

    cases = [
        ClosedLoopCampaignCase("fixed", 2.0, 0.02, 0.5),
        ClosedLoopCampaignCase("gain_scheduled", 2.0, 0.02, 0.5),
    ][: len(counts)]
    summary_rows = [
        make_old_summary_row(
            case=case,
            action_count=count,
            raw_dir=raw_dir,
            action_log_csv=action_log_csv,
        )
        for case, count in zip(cases, counts, strict=True)
    ]
    action_rows = [
        action_row
        for case, count in zip(cases, counts, strict=True)
        for action_row in make_action_rows(case, count)
    ]

    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OLD_SUMMARY_COLUMNS)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)
    write_campaign_action_log_csv(action_log_csv, action_rows)
    return {
        "raw_dir": raw_dir,
        "summary_csv": summary_csv,
        "action_log_csv": action_log_csv,
        "cases": cases,
    }


def make_old_summary_row(
    *,
    case: ClosedLoopCampaignCase,
    action_count: int,
    raw_dir: Path,
    action_log_csv: Path,
) -> dict[str, Any]:
    row = {column: "" for column in OLD_SUMMARY_COLUMNS}
    row.update(
        {
            "case_id": case.case_id,
            "controller_type": case.controller_type,
            "SCR": case.SCR,
            "Xg": compute_xg_from_scr(case.SCR),
            "disturbance_mag": case.disturbance_mag,
            "disturbance_time": case.disturbance_time,
            "sim_time": case.sim_time,
            "segment_duration": case.segment_duration,
            "initial_J": case.initial_J,
            "initial_D": case.initial_D,
            "final_J": case.initial_J,
            "final_D": case.initial_D,
            "action_count": action_count,
            "closed_loop_mode": "piecewise_segmented",
            "closed_loop_state_mode": "simulink_final_state",
            "rocof_abs_max": 0.1,
            "rocof_max": 0.1,
            "rocof_min": -0.1,
            "nadir": 49.95,
            "freq_peak": 50.0,
            "settling_time_freq": 0.0,
            "settling_time_voltage": 0.0,
            "max_voltage_dev": 0.01,
            "steady_state_error_freq": 0.0,
            "steady_state_error_voltage": 0.0,
            "raw_json_path": raw_dir / f"{case.case_id}.json",
            "action_log_path": action_log_csv,
            "status": "success",
            "error_message": "",
        }
    )
    return row


def make_action_rows(
    case: ClosedLoopCampaignCase,
    count: int,
) -> list[dict[str, Any]]:
    rows = []
    for index in range(count):
        row = format_action_row(
            case_id=case.case_id,
            segment=SegmentWindow(
                segment_index=index,
                t_start=index * case.segment_duration,
                t_end=(index + 1) * case.segment_duration,
            ),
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
        rows.append({column: row.get(column, "") for column in CAMPAIGN_ACTION_LOG_COLUMNS})
    return rows


def make_result(case: ClosedLoopCampaignCase, *, action_count: int) -> dict[str, Any]:
    xg = compute_xg_from_scr(case.SCR)
    t = [0.0, 0.5, 0.8, 0.9, 1.0, 1.5, 2.0, 5.0]
    freq = [
        50.0
        if value < case.disturbance_time
        else 50.0 - 0.02 * math.exp(-2.0 * (value - case.disturbance_time))
        for value in t
    ]
    voltage = [
        1.0
        if value < case.disturbance_time
        else 1.0 - 0.01 * math.exp(-2.0 * (value - case.disturbance_time))
        for value in t
    ]
    return {
        "meta": {
            "case_id": case.case_id,
            "J": case.initial_J,
            "D": case.initial_D,
            "J_initial": case.initial_J,
            "D_initial": case.initial_D,
            "J_final": case.initial_J,
            "D_final": case.initial_D,
            "SCR": case.SCR,
            "Xg": xg,
            "grid_strength_source": "SCR",
            "scr_mapping_assumption": SCR_MAPPING_ASSUMPTION,
            "Xf": 0.15,
            "disturbance_mag": case.disturbance_mag,
            "disturbance_time": case.disturbance_time,
            "sim_time": case.sim_time,
            "delta0": math.asin(0.20 * (0.15 + xg)),
            "model": "phase2_min_vsm",
            "controller_type": case.controller_type,
            "closed_loop_mode": "piecewise_segmented",
            "closed_loop_state_mode": "simulink_final_state",
            "segment_duration": case.segment_duration,
            "action_count": action_count,
            "max_step": case.max_step,
        },
        "t": t,
        "signals": {
            "freq": freq,
            "voltage": voltage,
            "P": [0.2 for _ in t],
            "Q": [0.0 for _ in t],
        },
    }
