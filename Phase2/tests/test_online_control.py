import copy
import csv
import json
from pathlib import Path

import pytest

from experiments.run_shadow_online_policy import (
    SHADOW_OUTPUT_COLUMNS,
    main as shadow_policy_main,
    plan_shadow_replay_files,
    run_shadow_policy_for_files,
)
from vsm_sim.online_control import (
    ONLINE_ACTION_COLUMNS,
    GainScheduledOnlineController,
    replay_result_shadow_mode,
)
from vsm_sim.policy import GainScheduledVSMPolicy


BEST_FIELDNAMES = [
    "SCR",
    "disturbance_mag",
    "best_J",
    "best_D",
    "best_Xg",
    "score",
]


def write_best_csv(path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BEST_FIELDNAMES)
        writer.writeheader()
        writer.writerow(
            {
                "SCR": "2.0",
                "disturbance_mag": "0.02",
                "best_J": "0.05",
                "best_D": "1.0",
                "best_Xg": "0.5",
                "score": "0.1",
            }
        )


def make_policy(tmp_path: Path) -> GainScheduledVSMPolicy:
    best_csv = tmp_path / "grid_search_best_params.csv"
    write_best_csv(best_csv)
    return GainScheduledVSMPolicy(best_csv=best_csv)


def make_controller(tmp_path: Path) -> GainScheduledOnlineController:
    return GainScheduledOnlineController(policy=make_policy(tmp_path), rocof_window=0.2)


def valid_meta() -> dict:
    return {
        "J": 0.02,
        "D": 0.5,
        "SCR": 2.0,
        "Xg": 0.5,
        "grid_strength_source": "SCR",
        "scr_mapping_assumption": "test mapping",
        "Xf": 0.15,
        "disturbance_mag": 0.02,
        "disturbance_time": 1.0,
        "sim_time": 5.0,
        "model": "phase2_min_vsm",
    }


def make_result() -> dict:
    return {
        "meta": valid_meta(),
        "t": [0.0, 0.05, 0.1, 0.15, 0.2, 0.25],
        "signals": {
            "freq": [50.0, 49.99, 49.98, 49.97, 49.96, 49.95],
            "voltage": [1.0, 0.999, 0.998, 0.997, 0.996, 0.995],
            "P": [0.2, 0.21, 0.22, 0.23, 0.24, 0.25],
            "Q": [0.0, 0.01, 0.02, 0.03, 0.04, 0.05],
        },
    }


def write_result_json(path: Path, result: dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(result, f)


def test_controller_reset_clears_observation_buffer(tmp_path: Path) -> None:
    controller = make_controller(tmp_path)
    meta = valid_meta()
    controller.reset(meta)
    controller.observe(0.0, {"freq": 50.0, "voltage": 1.0, "P": 0.2, "Q": 0.0}, meta)
    controller.observe(0.1, {"freq": 49.9, "voltage": 0.99, "P": 0.3, "Q": 0.1}, meta)

    assert controller.propose_action()["buffer_size"] == 2

    controller.reset(meta)
    action = controller.propose_action()

    assert action["buffer_size"] == 0
    assert action["observed_freq"] is None


def test_observe_stores_latest_sample(tmp_path: Path) -> None:
    controller = make_controller(tmp_path)
    meta = valid_meta()
    controller.reset(meta)
    controller.observe(0.1, {"freq": 49.9, "voltage": 0.99, "P": 0.3, "Q": 0.1}, meta)

    action = controller.propose_action()

    assert action["t"] == 0.1
    assert action["observed_freq"] == 49.9
    assert action["observed_voltage"] == 0.99
    assert action["observed_P"] == 0.3
    assert action["observed_Q"] == 0.1


def test_propose_action_returns_stable_schema(tmp_path: Path) -> None:
    controller = make_controller(tmp_path)
    meta = valid_meta()
    controller.reset(meta)
    controller.observe(0.0, {"freq": 50.0, "voltage": 1.0, "P": 0.2, "Q": 0.0}, meta)

    action = controller.propose_action()

    assert list(action.keys()) == list(ONLINE_ACTION_COLUMNS)
    assert action["J"] == 0.05
    assert action["D"] == 1.0
    assert action["controller_type"] == "GainScheduledOnlineController"


def test_rolling_rocof_is_none_when_insufficient_samples_exist(tmp_path: Path) -> None:
    controller = make_controller(tmp_path)
    meta = valid_meta()
    controller.reset(meta)
    controller.observe(0.0, {"freq": 50.0, "voltage": 1.0, "P": 0.2, "Q": 0.0}, meta)

    assert controller.propose_action()["estimated_rocof"] is None


def test_rolling_rocof_is_finite_for_normal_samples(tmp_path: Path) -> None:
    controller = make_controller(tmp_path)
    meta = valid_meta()
    controller.reset(meta)
    controller.observe(0.0, {"freq": 50.0, "voltage": 1.0, "P": 0.2, "Q": 0.0}, meta)
    controller.observe(0.1, {"freq": 49.9, "voltage": 0.99, "P": 0.3, "Q": 0.1}, meta)

    rocof = controller.propose_action()["estimated_rocof"]

    assert rocof == pytest.approx(-1.0)


def test_near_duplicate_timestamps_do_not_create_huge_rocof(tmp_path: Path) -> None:
    controller = GainScheduledOnlineController(
        policy=make_policy(tmp_path),
        rocof_window=0.2,
        min_dt=1e-6,
    )
    meta = valid_meta()
    controller.reset(meta)
    controller.observe(0.0, {"freq": 50.0, "voltage": 1.0, "P": 0.2, "Q": 0.0}, meta)
    controller.observe(
        1e-9,
        {"freq": 40.0, "voltage": 0.99, "P": 0.3, "Q": 0.1},
        meta,
    )

    assert controller.propose_action()["estimated_rocof"] is None


def test_replay_result_shadow_mode_does_not_mutate_input_result(tmp_path: Path) -> None:
    result = make_result()
    original = copy.deepcopy(result)

    replay_result_shadow_mode(result, make_controller(tmp_path), decision_interval=0.1)

    assert result == original


def test_replay_logs_actions_at_expected_decision_intervals(tmp_path: Path) -> None:
    actions = replay_result_shadow_mode(
        make_result(),
        make_controller(tmp_path),
        decision_interval=0.1,
    )

    assert [row["t"] for row in actions] == [0.0, 0.1, 0.2]


def test_replay_uses_canonical_signals_freq_voltage_p_q(tmp_path: Path) -> None:
    actions = replay_result_shadow_mode(
        make_result(),
        make_controller(tmp_path),
        decision_interval=0.1,
    )

    first = actions[0]
    assert first["observed_freq"] == 50.0
    assert first["observed_voltage"] == 1.0
    assert first["observed_P"] == 0.2
    assert first["observed_Q"] == 0.0


def test_missing_scr_metadata_is_rejected_clearly(tmp_path: Path) -> None:
    result = make_result()
    result["meta"].pop("SCR")

    with pytest.raises(ValueError, match="SCR"):
        replay_result_shadow_mode(
            result,
            make_controller(tmp_path),
            decision_interval=0.1,
        )


def test_run_shadow_online_policy_dry_run_does_not_write_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    input_json = raw_dir / "case.json"
    output_csv = tmp_path / "shadow.csv"
    best_csv = tmp_path / "best.csv"
    write_best_csv(best_csv)
    write_result_json(input_json, make_result())

    exit_code = shadow_policy_main(
        [
            "--raw-dir",
            str(raw_dir),
            "--best-csv",
            str(best_csv),
            "--output-csv",
            str(output_csv),
            "--dry-run",
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Dry run only" in captured.out
    assert not output_csv.exists()


def test_raw_dir_scanning_skips_old_xg_only_files_without_scr(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    valid_json = raw_dir / "valid.json"
    old_json = raw_dir / "old_xg_only.json"
    write_result_json(valid_json, make_result())

    old_result = make_result()
    old_result["meta"].pop("SCR")
    write_result_json(old_json, old_result)

    planned = plan_shadow_replay_files(raw_dir=raw_dir)

    assert planned == [valid_json]


def test_output_csv_column_order_is_stable(tmp_path: Path) -> None:
    raw_json = tmp_path / "case.json"
    output_csv = tmp_path / "shadow.csv"
    write_result_json(raw_json, make_result())

    rows = run_shadow_policy_for_files(
        json_paths=[raw_json],
        policy=make_policy(tmp_path),
        output_csv=output_csv,
        decision_interval=0.1,
    )

    assert rows
    with output_csv.open("r", newline="", encoding="utf-8") as f:
        header = next(csv.reader(f))

    assert header == list(SHADOW_OUTPUT_COLUMNS)
