from pathlib import Path

import pandas as pd
import pytest

from vsm_sim.effort_reserve_robustness import (
    EffortReserveRobustnessConfig,
    build_comparison_with_step5e,
    build_effort_reserve_candidate_surface,
    build_effort_reserve_pareto_conflict_summary,
    build_effort_reserve_selected_action_surface,
    evaluate_normalized_effort_reserve,
    normalized_effort_fields,
    normalized_effort_limit,
    run_effort_reserve_robustness,
    summarize_effort_reserve_rows,
)


def _sweep_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "case_id": "case_low_effort",
                "SCR": 2.0,
                "disturbance_mag": 0.02,
                "J": 0.1,
                "D": 1.0,
                "score": 5.0,
                "rocof_abs_max": 5.0,
                "nadir": 49.8,
                "nadir_deviation": 0.2,
                "settling_time_freq": 0.5,
                "max_voltage_dev": 0.02,
                "status": "success",
                "raw_json_path": "case_low_effort.json",
            },
            {
                "case_id": "case_mid_effort",
                "SCR": 2.0,
                "disturbance_mag": 0.02,
                "J": 0.2,
                "D": 3.0,
                "score": 2.0,
                "rocof_abs_max": 2.0,
                "nadir": 49.9,
                "nadir_deviation": 0.1,
                "settling_time_freq": 0.3,
                "max_voltage_dev": 0.015,
                "status": "success",
                "raw_json_path": "case_mid_effort.json",
            },
            {
                "case_id": "case_high_effort",
                "SCR": 2.0,
                "disturbance_mag": 0.02,
                "J": 0.3,
                "D": 5.0,
                "score": 1.0,
                "rocof_abs_max": 0.5,
                "nadir": 49.95,
                "nadir_deviation": 0.05,
                "settling_time_freq": 0.2,
                "max_voltage_dev": 0.01,
                "status": "success",
                "raw_json_path": "case_high_effort.json",
            },
        ]
    )


def _schedule_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "selector_type": "gamma_risk_effort_linear",
                "SCR": 2.0,
                "disturbance_mag": 0.02,
                "gamma": 1.0,
                "selected_J": 0.3,
                "selected_D": 5.0,
            },
            {
                "selector_type": "gamma_risk_effort_linear",
                "SCR": 2.0,
                "disturbance_mag": 0.02,
                "gamma": 2.0,
                "selected_J": 0.1,
                "selected_D": 1.0,
            },
        ]
    )


def _step5e_selected_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "selector_type": "gamma_risk_effort_linear",
                "SCR": 2.0,
                "disturbance_mag": 0.02,
                "policy_gamma": 1.0,
                "gamma_dynamic": 1.0,
                "gamma_effort": 1.0,
                "selected_J": 0.3,
                "selected_D": 5.0,
                "action_effort_safe": True,
                "joint_safe": True,
            },
            {
                "selector_type": "gamma_risk_effort_linear",
                "SCR": 2.0,
                "disturbance_mag": 0.02,
                "policy_gamma": 2.0,
                "gamma_dynamic": 1.0,
                "gamma_effort": 1.0,
                "selected_J": 0.1,
                "selected_D": 1.0,
                "action_effort_safe": False,
                "joint_safe": False,
            },
        ]
    )


def test_normalized_jd_position_computation() -> None:
    fields = normalized_effort_fields(
        0.2,
        3.0,
        {"J": (0.1, 0.3), "D": (1.0, 5.0)},
    )

    assert fields["normalized_J_position"] == pytest.approx(0.5)
    assert fields["normalized_D_position"] == pytest.approx(0.5)


def test_normalized_control_effort_computation() -> None:
    fields = normalized_effort_fields(
        0.3,
        3.0,
        {"J": (0.1, 0.3), "D": (1.0, 5.0)},
    )

    assert fields["normalized_control_effort"] == pytest.approx(0.75)


def test_normalized_effort_limit_is_inverse_gamma() -> None:
    assert normalized_effort_limit(2.0) == pytest.approx(0.5)


def test_normalized_effort_safe_classification() -> None:
    safe = evaluate_normalized_effort_reserve(0.5, gamma_effort=2.0)
    unsafe = evaluate_normalized_effort_reserve(0.75, gamma_effort=2.0)

    assert safe["normalized_effort_safe"] is True
    assert safe["normalized_effort_violation"] == pytest.approx(0.0)
    assert unsafe["normalized_effort_safe"] is False
    assert unsafe["normalized_effort_violation"] == pytest.approx(0.25)


def test_candidate_surface_expands_over_gamma_dynamic_and_effort() -> None:
    rows = build_effort_reserve_candidate_surface(
        _sweep_df().iloc[[0, 1]].to_dict("records"),
        gamma_dynamic_values=(1.0, 2.0),
        gamma_effort_values=(1.0, 2.0),
    )

    assert len(rows) == 2 * 2 * 2


def test_selected_action_surface_maps_selected_jd_to_dynamic_metrics() -> None:
    rows = build_effort_reserve_selected_action_surface(
        schedule_rows=_schedule_df().iloc[[0]].to_dict("records"),
        sweep_rows=_sweep_df().to_dict("records"),
        gamma_dynamic_values=(1.0,),
        gamma_effort_values=(1.0,),
    )

    assert len(rows) == 1
    assert rows[0]["performance_score"] == pytest.approx(1.0)
    assert rows[0]["rocof_abs_max"] == pytest.approx(0.5)
    assert rows[0]["dynamic_result_id"] == "case_high_effort"


def test_summary_computes_dynamic_effort_and_joint_safe_ratios() -> None:
    rows = [
        {
            "gamma_dynamic": 1.0,
            "gamma_effort": 1.0,
            "performance_score": 1.0,
            "rocof_abs_max": 0.5,
            "nadir_deviation": 0.05,
            "settling_time_freq": 0.2,
            "max_voltage_dev": 0.01,
            "dynamic_safe": True,
            "normalized_effort_safe": True,
            "joint_safe_normalized_effort": True,
            "dynamic_violation_severity": 0.0,
            "normalized_effort_violation": 0.0,
            "joint_violation_severity_normalized_effort": 0.0,
            "normalized_control_effort": 1.0,
        },
        {
            "gamma_dynamic": 1.0,
            "gamma_effort": 1.0,
            "performance_score": 5.0,
            "rocof_abs_max": 5.0,
            "nadir_deviation": 0.2,
            "settling_time_freq": 0.5,
            "max_voltage_dev": 0.02,
            "dynamic_safe": False,
            "normalized_effort_safe": True,
            "joint_safe_normalized_effort": False,
            "dynamic_violation_severity": 4.0,
            "normalized_effort_violation": 0.0,
            "joint_violation_severity_normalized_effort": 4.0,
            "normalized_control_effort": 0.0,
        },
    ]

    summary = summarize_effort_reserve_rows(
        rows,
        group_columns=("gamma_dynamic", "gamma_effort"),
        output_columns=(
            "gamma_dynamic",
            "gamma_effort",
            "row_count",
            "dynamic_safe_ratio",
            "normalized_effort_safe_ratio",
            "joint_safe_ratio_normalized_effort",
        ),
    )

    assert summary[0]["row_count"] == 2
    assert summary[0]["dynamic_safe_ratio"] == pytest.approx(0.5)
    assert summary[0]["normalized_effort_safe_ratio"] == pytest.approx(1.0)
    assert summary[0]["joint_safe_ratio_normalized_effort"] == pytest.approx(0.5)


def test_pareto_conflict_summary_detects_effort_rocof_conflict() -> None:
    candidate_surface = build_effort_reserve_candidate_surface(
        _sweep_df().to_dict("records"),
        gamma_dynamic_values=(1.0,),
        gamma_effort_values=(1.0,),
    )

    summary = build_effort_reserve_pareto_conflict_summary(
        candidate_surface,
        step5e_pareto_rows=[
            {"SCR": 2.0, "disturbance_mag": 0.02, "conflict_flag": True}
        ],
    )

    assert summary[0]["conflict_flag"] is True
    assert summary[0]["conflict_flag_matches_step5e"] is True
    assert summary[0]["correlation_normalized_effort_rocof_abs_max"] < 0


def test_comparison_with_step5e_handles_matching_gamma_rows() -> None:
    new_summary = [
        {
            "gamma_dynamic": 1.0,
            "gamma_effort": 1.0,
            "row_count": 2,
            "normalized_effort_safe_ratio": 1.0,
            "joint_safe_ratio_normalized_effort": 0.5,
        }
    ]
    pareto = [
        {
            "SCR": 2.0,
            "disturbance_mag": 0.02,
            "conflict_flag": True,
            "step5e_conflict_flag": True,
            "conflict_flag_matches_step5e": True,
        }
    ]

    comparison = build_comparison_with_step5e(
        step5e_selected_surface_rows=_step5e_selected_df().to_dict("records"),
        new_summary_by_gamma=new_summary,
        pareto_conflict_rows=pareto,
    )

    assert len(comparison) == 1
    assert comparison[0]["step5e_action_effort_safe_ratio"] == pytest.approx(0.5)
    assert comparison[0]["normalized_effort_safe_ratio"] == pytest.approx(1.0)
    assert comparison[0]["conclusion_changes"] is False


def test_input_files_are_not_mutated_and_outputs_are_protected(tmp_path: Path) -> None:
    sweep = _write_csv(tmp_path / "closed_loop_jd_sweep_summary.csv", _sweep_df())
    schedules = _write_csv(tmp_path / "gamma_sensitive_schedules.csv", _schedule_df())
    step5e_candidate = _write_csv(
        tmp_path / "gamma_decomposition_candidate_surface.csv",
        pd.DataFrame([{"source": "synthetic"}]),
    )
    step5e_selected = _write_csv(
        tmp_path / "gamma_decomposition_selected_action_surface.csv",
        _step5e_selected_df(),
    )
    step5e_pareto = _write_csv(
        tmp_path / "gamma_decomposition_pareto_conflict_summary.csv",
        pd.DataFrame(
            [{"SCR": 2.0, "disturbance_mag": 0.02, "conflict_flag": True}]
        ),
    )
    input_paths = [
        sweep,
        schedules,
        step5e_candidate,
        step5e_selected,
        step5e_pareto,
    ]
    before = {path: path.read_bytes() for path in input_paths}
    out = tmp_path / "out"

    config = EffortReserveRobustnessConfig(
        closed_loop_jd_sweep_summary_csv=sweep,
        gamma_sensitive_schedules_csv=schedules,
        gamma_decomposition_candidate_surface_csv=step5e_candidate,
        gamma_decomposition_selected_action_surface_csv=step5e_selected,
        gamma_decomposition_pareto_conflict_summary_csv=step5e_pareto,
        gamma_dynamic_values=(1.0, 2.0),
        gamma_effort_values=(1.0, 2.0),
        source_manifest_csv=out / "manifest.csv",
        definition_table_csv=out / "definitions.csv",
        candidate_surface_csv=out / "candidate.csv",
        selected_action_surface_csv=out / "selected.csv",
        summary_by_gamma_dynamic_effort_csv=out / "summary_gamma.csv",
        summary_by_selector_gamma_dynamic_effort_csv=out / "summary_selector.csv",
        pareto_conflict_summary_csv=out / "pareto.csv",
        comparison_with_step5e_csv=out / "comparison.csv",
        key_findings_md=out / "findings.md",
        robustness_doc_md=out / "doc.md",
    )

    result = run_effort_reserve_robustness(config)

    assert len(result.candidate_surface_rows) == 3 * 2 * 2
    assert len(result.selected_action_surface_rows) == 2 * 2 * 2
    assert {path: path.read_bytes() for path in input_paths} == before

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_effort_reserve_robustness(config)
    assert (out / "candidate.csv").exists()


def _write_csv(path: Path, df: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
