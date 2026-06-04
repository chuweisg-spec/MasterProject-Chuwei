import csv
import json
import warnings
from pathlib import Path

import matplotlib
import pytest

from vsm_sim.final_result_analysis import (
    FINAL_CAMPAIGN_INTEGRITY_COLUMNS,
    FINAL_CONTROLLER_COMPARISON_COLUMNS,
    FINAL_D_BOUNDARY_COLUMNS,
    FINAL_OBJECTIVE_DEFINITION_COLUMNS,
    FINAL_OBJECTIVE_SENSITIVITY_COLUMNS,
    FINAL_SCENARIO_WINNER_COLUMNS,
    compute_campaign_integrity_table,
    compute_controller_comparison_table,
    compute_objective_definition_table,
    compute_scenario_winner_table,
    count_improvements_vs_fixed,
    plot_d_boundary,
    plot_heatmap,
    plot_improvement_counts,
    plot_metric_outcome_counts,
    plot_objective_baseline_near_optimal,
    plot_objective_best_d_distribution,
    plot_representative_time_series,
    render_final_key_findings,
    resolve_result_path,
    summarize_d_boundary,
    summarize_objective_sensitivity,
    write_campaign_integrity_table_csv,
    write_controller_comparison_csv,
    write_d_boundary_table_csv,
    write_objective_definition_table_csv,
    write_objective_sensitivity_table_csv,
    write_scenario_winner_table_csv,
)


matplotlib.use("Agg", force=True)


def comparison_row(
    *,
    controller_type: str = "gain_scheduled",
    scr: float = 2.0,
    dmag: float = 0.05,
    rocof_abs_max: float = 1.0,
    fixed_rocof_abs_max: float = 1.0,
    rocof_delta: float = -0.1,
    nadir_deviation: float = 0.2,
    fixed_nadir_deviation: float = 0.2,
    nadir_delta: float = -0.01,
    settling_time_freq: float = 1.0,
    fixed_settling_time_freq: float = 1.0,
    settling_delta: float = -0.2,
    max_voltage_dev: float = 0.01,
    fixed_max_voltage_dev: float = 0.01,
    voltage_delta: float = 0.0,
    status: str = "success",
) -> dict:
    return {
        "controller_type": controller_type,
        "SCR": scr,
        "disturbance_mag": dmag,
        "rocof_abs_max": rocof_abs_max,
        "fixed_rocof_abs_max": fixed_rocof_abs_max,
        "delta_rocof_abs_max_vs_fixed": rocof_delta,
        "rocof_abs_max_improved_vs_fixed": rocof_delta < 0.0,
        "nadir_deviation": nadir_deviation,
        "fixed_nadir_deviation": fixed_nadir_deviation,
        "delta_nadir_deviation_vs_fixed": nadir_delta,
        "nadir_deviation_improved_vs_fixed": nadir_delta < 0.0,
        "settling_time_freq": settling_time_freq,
        "fixed_settling_time_freq": fixed_settling_time_freq,
        "delta_settling_time_freq_vs_fixed": settling_delta,
        "settling_time_freq_improved_vs_fixed": settling_delta < 0.0,
        "max_voltage_dev": max_voltage_dev,
        "fixed_max_voltage_dev": fixed_max_voltage_dev,
        "delta_max_voltage_dev_vs_fixed": voltage_delta,
        "max_voltage_dev_improved_vs_fixed": voltage_delta < 0.0,
        "status": status,
        "error_message": "",
    }


def objective_row(
    *,
    preset: str = "current",
    scr: float = 2.0,
    dmag: float = 0.05,
    best_d: float = 4.0,
    baseline_near: bool = False,
) -> dict:
    return {
        "weight_preset": preset,
        "SCR": scr,
        "disturbance_mag": dmag,
        "best_J": 0.2,
        "best_D": best_d,
        "best_score": 0.1,
        "baseline_score": 0.2,
        "baseline_regret": 0.1,
        "baseline_near_optimal_flag": baseline_near,
        "best_params_changed_from_current": False,
        "notes": "",
    }


def d_boundary_summary_row(
    *,
    scr: float = 2.0,
    dmag: float = 0.05,
    j: float = 0.2,
    d: float = 8.0,
    score: float = 0.1,
    rocof: float = 0.6,
) -> dict:
    return {
        "SCR": scr,
        "disturbance_mag": dmag,
        "J": j,
        "D": d,
        "score": score,
        "rocof_abs_max": rocof,
        "status": "success",
    }


def d_boundary_best_row(
    *,
    scr: float = 2.0,
    dmag: float = 0.05,
    best_j: float = 0.2,
    best_d: float = 8.0,
    best_score: float = 0.1,
) -> dict:
    return {
        "SCR": scr,
        "disturbance_mag": dmag,
        "best_J": best_j,
        "best_D": best_d,
        "best_score": best_score,
    }


def summary_row(
    *,
    controller_type: str,
    raw_json_path: str,
    scr: float = 2.0,
    dmag: float = 0.05,
    case_id: str = "case",
    action_count: int = 10,
    per_case_action_log_path: str = "",
) -> dict:
    return {
        "case_id": case_id,
        "controller_type": controller_type,
        "SCR": scr,
        "disturbance_mag": dmag,
        "action_count": action_count,
        "raw_json_path": raw_json_path,
        "per_case_action_log_path": per_case_action_log_path,
        "status": "success",
    }


def write_raw_timeseries(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "t": [0.0, 0.5, 1.0],
                "signals": {
                    "freq": [50.0, 49.95, 49.98],
                    "voltage": [1.0, 0.99, 1.0],
                    "P": [0.2, 0.25, 0.25],
                    "Q": [0.0, 0.0, 0.0],
                },
            }
        ),
        encoding="utf-8",
    )


def write_action_log(path: Path, rows: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["case_id", "segment_index", "status"])
        writer.writeheader()
        for index in range(rows):
            writer.writerow(
                {"case_id": path.stem.removesuffix("__actions"), "segment_index": index, "status": "success"}
            )


def test_improvement_count_calculation() -> None:
    counts = count_improvements_vs_fixed(
        [
            comparison_row(rocof_delta=-0.1, nadir_delta=-0.1, settling_delta=0.1),
            comparison_row(rocof_delta=-0.2, nadir_delta=0.0, settling_delta=-0.1),
            comparison_row(status="failed"),
        ]
    )

    assert counts["cases_total"] == 3
    assert counts["success_cases"] == 2
    assert counts["rocof_improved_count"] == 2
    assert counts["nadir_improved_count"] == 1
    assert counts["nadir_unchanged_count"] == 1
    assert counts["settling_improved_count"] == 1
    assert counts["settling_worsened_count"] == 1
    assert counts["voltage_unchanged_count"] == 2
    assert counts["any_metric_worse_count"] == 1


def test_improvement_count_uses_default_tolerance_for_tiny_deltas() -> None:
    counts = count_improvements_vs_fixed(
        [
            comparison_row(
                rocof_delta=-1e-12,
                nadir_delta=1e-12,
                settling_delta=-1.0001e-12,
                voltage_delta=1.0001e-12,
            )
        ]
    )

    assert counts["rocof_unchanged_count"] == 1
    assert counts["rocof_improved_count"] == 0
    assert counts["nadir_unchanged_count"] == 1
    assert counts["nadir_worsened_count"] == 0
    assert counts["settling_improved_count"] == 1
    assert counts["voltage_worsened_count"] == 1
    assert counts["any_metric_worse_count"] == 1


def test_objective_sensitivity_summarization() -> None:
    rows = summarize_objective_sensitivity(
        [
            objective_row(preset="current", best_d=4.0),
            objective_row(preset="current", best_d=4.0, scr=5.0),
            objective_row(preset="high_effort", best_d=2.0, baseline_near=True),
            objective_row(preset="high_effort", best_d=2.0, scr=5.0, baseline_near=True),
        ]
    )
    by_preset = {row["weight_preset"]: row for row in rows}

    assert by_preset["current"]["best_D_4_count"] == 2
    assert by_preset["current"]["dominant_best_D"] == pytest.approx(4.0)
    assert by_preset["high_effort"]["baseline_near_optimal_cases"] == 2
    assert by_preset["high_effort"]["best_D_2_count"] == 2


def test_d_boundary_summarization() -> None:
    rows = summarize_d_boundary(
        summary_rows=[
            d_boundary_summary_row(d=4.0, score=0.8, rocof=1.2),
            d_boundary_summary_row(d=6.0, score=0.5, rocof=0.9),
            d_boundary_summary_row(d=8.0, score=0.1, rocof=0.6),
        ],
        best_rows=[d_boundary_best_row(best_d=8.0, best_score=0.1)],
    )

    assert len(rows) == 1
    assert rows[0]["best_D"] == pytest.approx(8.0)
    assert rows[0]["best_D_is_upper_tested_boundary"] is True
    assert rows[0]["score_at_D4"] == pytest.approx(0.8)
    assert "D=4 is not saturated" in rows[0]["interpretation"]


def test_path_resolver_handles_windows_style_paths(tmp_path: Path) -> None:
    project_dir = tmp_path / "Phase2"
    raw_path = project_dir / "results" / "raw" / "case.json"
    raw_path.parent.mkdir(parents=True)
    raw_path.write_text("{}", encoding="utf-8")

    assert resolve_result_path(
        "results\\raw\\case.json",
        project_dir=project_dir,
    ) == raw_path.resolve()
    assert resolve_result_path(
        "Phase2\\results\\raw\\case.json",
        project_dir=project_dir,
    ) == raw_path.resolve()


def test_path_resolver_handles_absolute_windows_paths_from_csv(tmp_path: Path) -> None:
    project_dir = tmp_path / "Phase2"
    raw_path = project_dir / "results" / "raw" / "closed_loop_campaign" / "case.json"
    raw_path.parent.mkdir(parents=True)
    raw_path.write_text("{}", encoding="utf-8")

    csv_path = (
        "C:\\Users\\someone\\Master-Project-Chuwei\\Phase2\\results\\raw"
        "\\closed_loop_campaign\\case.json"
    )

    assert resolve_result_path(csv_path, project_dir=project_dir) == raw_path.resolve()


def test_campaign_integrity_table_detects_correct_counts(tmp_path: Path) -> None:
    project_dir = tmp_path / "Phase2"
    raw_dir = project_dir / "results" / "raw" / "closed_loop_campaign"
    first_actions = raw_dir / "case_a__actions.csv"
    second_actions = raw_dir / "case_b__actions.csv"
    write_action_log(first_actions, 2)
    write_action_log(second_actions, 2)

    rows = compute_campaign_integrity_table(
        original_summary_rows=[
            summary_row(
                controller_type="fixed",
                raw_json_path="",
                case_id="case_a",
                action_count=2,
                per_case_action_log_path=str(first_actions),
            ),
            summary_row(
                controller_type="ai",
                raw_json_path="",
                case_id="case_b",
                action_count=2,
                per_case_action_log_path=str(second_actions),
            ),
        ],
        original_action_rows=[{}, {}, {}, {}],
        original_raw_dir=raw_dir,
        refined_summary_rows=[],
        refined_action_rows=[],
        refined_raw_dir=project_dir / "results" / "raw" / "refined",
        project_dir=project_dir,
    )

    original = rows[0]
    assert original["summary_rows"] == 2
    assert original["success_rows"] == 2
    assert original["action_rows"] == 4
    assert original["expected_action_rows_from_summary"] == 4
    assert original["per_case_action_log_files"] == 2
    assert original["expected_per_case_action_log_files"] == 2
    assert original["integrity_status"] == "pass"


def test_campaign_integrity_table_detects_missing_per_case_logs(tmp_path: Path) -> None:
    project_dir = tmp_path / "Phase2"
    raw_dir = project_dir / "results" / "raw" / "closed_loop_campaign"
    raw_dir.mkdir(parents=True)

    rows = compute_campaign_integrity_table(
        original_summary_rows=[
            summary_row(
                controller_type="fixed",
                raw_json_path="",
                case_id="case_a",
                action_count=1,
                per_case_action_log_path=str(raw_dir / "case_a__actions.csv"),
            )
        ],
        original_action_rows=[{}],
        original_raw_dir=raw_dir,
        refined_summary_rows=[],
        refined_action_rows=[],
        refined_raw_dir=project_dir / "results" / "raw" / "refined",
        project_dir=project_dir,
    )

    original = rows[0]
    assert original["integrity_status"] == "fail"
    assert "missing expected per-case logs" in original["integrity_message"]


def test_scenario_winner_table_logic() -> None:
    rows = compute_scenario_winner_table(
        original_comparison_rows=[
            comparison_row(
                controller_type="gain_scheduled",
                rocof_abs_max=0.9,
                fixed_rocof_abs_max=1.0,
                nadir_deviation=0.4,
                fixed_nadir_deviation=0.5,
                settling_time_freq=5.0,
                fixed_settling_time_freq=4.0,
                max_voltage_dev=0.2,
                fixed_max_voltage_dev=0.3,
            ),
            comparison_row(
                controller_type="ai",
                rocof_abs_max=0.8,
                fixed_rocof_abs_max=1.0,
                nadir_deviation=0.6,
                fixed_nadir_deviation=0.5,
                settling_time_freq=4.5,
                fixed_settling_time_freq=4.0,
                max_voltage_dev=0.4,
                fixed_max_voltage_dev=0.3,
            ),
        ],
        refined_comparison_rows=[
            comparison_row(
                controller_type="closed_loop_gain_scheduled",
                rocof_abs_max=0.85,
                fixed_rocof_abs_max=1.0,
                nadir_deviation=0.2,
                fixed_nadir_deviation=0.5,
                settling_time_freq=3.0,
                fixed_settling_time_freq=4.0,
                max_voltage_dev=0.1,
                fixed_max_voltage_dev=0.3,
            )
        ],
    )

    assert len(rows) == 1
    row = rows[0]
    assert row["best_controller_by_rocof"] == "ai_surrogate"
    assert row["best_rocof_abs_max"] == pytest.approx(0.8)
    assert "not_independent_generalization" in row["best_controller_by_nadir_deviation"]
    assert row["best_nadir_deviation"] == pytest.approx(0.2)
    assert "not_independent_generalization" in row["best_controller_by_max_voltage_dev"]


def test_objective_definition_table_has_correct_weights() -> None:
    rows = compute_objective_definition_table()
    by_preset = {row["weight_preset"]: row for row in rows}

    assert by_preset["current"]["w_rocof"] == pytest.approx(0.30)
    assert by_preset["current"]["w_nadir"] == pytest.approx(0.25)
    assert by_preset["current"]["w_settling"] == pytest.approx(0.20)
    assert by_preset["current"]["w_voltage"] == pytest.approx(0.15)
    assert by_preset["current"]["w_J"] == pytest.approx(0.05)
    assert by_preset["current"]["w_D"] == pytest.approx(0.05)
    assert by_preset["current"]["baseline_near_optimal_absolute_threshold"] == pytest.approx(0.01)
    assert by_preset["current"]["baseline_near_optimal_relative_threshold"] == pytest.approx(0.05)


def test_markdown_includes_no_overclaim_conclusions() -> None:
    controller_rows = compute_controller_comparison_table(
        original_comparison_rows=[
            comparison_row(controller_type="gain_scheduled", rocof_delta=0.1),
            comparison_row(controller_type="ai", rocof_delta=0.0),
        ],
        refined_comparison_rows=[
            comparison_row(controller_type="closed_loop_gain_scheduled"),
        ],
    )
    objective_rows = summarize_objective_sensitivity(
        [
            objective_row(preset="current", best_d=4.0),
            objective_row(preset="high_effort", best_d=2.0, baseline_near=True),
        ]
    )
    d_rows = summarize_d_boundary(
        summary_rows=[d_boundary_summary_row(d=8.0)],
        best_rows=[d_boundary_best_row(best_d=8.0)],
    )

    markdown = render_final_key_findings(
        controller_rows=controller_rows,
        objective_rows=objective_rows,
        d_boundary_rows=d_rows,
        transfer_rows=[{"same_best_params": False, "conclusion_label": "one_shot_policy_transfer_failed"}],
        campaign_integrity_rows=[
            {
                "source": "original_closed_loop_campaign",
                "summary_rows": 1,
                "success_rows": 1,
                "action_rows": 10,
                "expected_action_rows_from_summary": 10,
                "per_case_action_log_files": 1,
                "expected_per_case_action_log_files": 1,
                "integrity_status": "pass",
                "integrity_message": "OK",
            }
        ],
        objective_definition_rows=compute_objective_definition_table(),
    )

    assert "Campaign integrity status" in markdown
    assert "Objective weights and near-optimal threshold" in markdown
    assert "not independent generalization" in markdown
    assert "not proof of adaptive-control superiority" in markdown
    assert "covered only focused cases, not all possible operating points" in markdown
    assert "not evidence that D=8 is a real engineering optimum" in markdown
    assert "further increasing damping is not a physically meaningful optimization direction" in markdown
    assert "Adaptive VSM parameter scheduling can improve transient metrics" in markdown


def test_plotting_functions_run_with_matplotlib_noninteractive_backend(tmp_path: Path) -> None:
    project_dir = tmp_path / "Phase2"
    fixed_json = project_dir / "results" / "raw" / "fixed.json"
    adaptive_json = project_dir / "results" / "raw" / "adaptive.json"
    write_raw_timeseries(fixed_json)
    write_raw_timeseries(adaptive_json)

    controller_rows = compute_controller_comparison_table(
        original_comparison_rows=[
            comparison_row(controller_type="gain_scheduled"),
            comparison_row(controller_type="ai", rocof_delta=0.0),
        ],
        refined_comparison_rows=[
            comparison_row(controller_type="closed_loop_gain_scheduled"),
        ],
    )
    objective_summary = summarize_objective_sensitivity(
        [
            objective_row(preset="current", best_d=4.0),
            objective_row(preset="high_effort", best_d=2.0, baseline_near=True),
        ]
    )
    d_summary = [
        d_boundary_summary_row(d=4.0, score=0.8),
        d_boundary_summary_row(d=6.0, score=0.5),
        d_boundary_summary_row(d=8.0, score=0.1),
    ]
    summary_rows = [
        summary_row(controller_type="fixed", raw_json_path="results\\raw\\fixed.json"),
        summary_row(
            controller_type="closed_loop_gain_scheduled",
            raw_json_path="results\\raw\\adaptive.json",
        ),
    ]

    output_paths = [
        plot_improvement_counts(controller_rows, tmp_path / "improvements.png"),
        plot_metric_outcome_counts(controller_rows, tmp_path / "outcomes.png"),
        plot_heatmap(
            [comparison_row(controller_type="ai")],
            value_column="delta_rocof_abs_max_vs_fixed",
            output_path=tmp_path / "heatmap.png",
            title="Heatmap",
            cbar_label="Delta",
        ),
        plot_objective_baseline_near_optimal(objective_summary, tmp_path / "near.png"),
        plot_objective_best_d_distribution(objective_summary, tmp_path / "dist.png"),
        plot_d_boundary(d_summary, tmp_path / "boundary.png"),
        plot_representative_time_series(
            summary_rows,
            tmp_path / "timeseries.png",
            project_dir=project_dir,
            cases=[(2.0, 0.05)],
        ),
    ]

    assert all(path.is_file() for path in output_paths)


def test_output_csv_column_order_is_stable(tmp_path: Path) -> None:
    controller_csv = tmp_path / "controller.csv"
    objective_csv = tmp_path / "objective.csv"
    d_csv = tmp_path / "d.csv"
    integrity_csv = tmp_path / "integrity.csv"
    scenario_csv = tmp_path / "scenario.csv"
    objective_definition_csv = tmp_path / "objective_definition.csv"

    write_controller_comparison_csv(controller_csv, [])
    write_objective_sensitivity_table_csv(objective_csv, [])
    write_d_boundary_table_csv(d_csv, [])
    write_campaign_integrity_table_csv(integrity_csv, [])
    write_scenario_winner_table_csv(scenario_csv, [])
    write_objective_definition_table_csv(objective_definition_csv, [])

    with controller_csv.open("r", newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == list(FINAL_CONTROLLER_COMPARISON_COLUMNS)
    with objective_csv.open("r", newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == list(FINAL_OBJECTIVE_SENSITIVITY_COLUMNS)
    with d_csv.open("r", newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == list(FINAL_D_BOUNDARY_COLUMNS)
    with integrity_csv.open("r", newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == list(FINAL_CAMPAIGN_INTEGRITY_COLUMNS)
    with scenario_csv.open("r", newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == list(FINAL_SCENARIO_WINNER_COLUMNS)
    with objective_definition_csv.open("r", newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == list(FINAL_OBJECTIVE_DEFINITION_COLUMNS)


def test_missing_optional_raw_time_series_warns_not_crashes(tmp_path: Path) -> None:
    rows = [
        summary_row(controller_type="fixed", raw_json_path="results\\raw\\missing_fixed.json"),
        summary_row(
            controller_type="closed_loop_gain_scheduled",
            raw_json_path="results\\raw\\missing_adaptive.json",
        ),
    ]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        output = plot_representative_time_series(
            rows,
            tmp_path / "missing_timeseries.png",
            project_dir=tmp_path / "Phase2",
            cases=[(2.0, 0.05)],
        )

    assert output.is_file()
    assert len(caught) >= 2
    assert any("could not be resolved" in str(item.message) for item in caught)
