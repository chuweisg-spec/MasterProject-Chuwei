from pathlib import Path

import pandas as pd
import pytest

from vsm_sim.gamma_decomposition_analysis import (
    ACTION_EFFORT,
    DYNAMIC,
    UNAVAILABLE,
    GammaDecompositionAnalysisConfig,
    build_candidate_gamma_surface,
    build_constraint_taxonomy,
    build_pairwise_vs_scalar_gamma,
    build_pareto_conflict_summary,
    build_selected_action_gamma_surface,
    pareto_front_indices,
    run_gamma_decomposition_analysis,
    summarize_decomposition_rows,
)


def _sweep_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "case_id": "case_low",
                "SCR": 2.0,
                "disturbance_mag": 0.02,
                "J": 0.1,
                "D": 2.0,
                "score": 0.20,
                "rocof_abs_max": 0.8,
                "nadir": 49.9,
                "nadir_deviation": 0.1,
                "settling_time_freq": 0.5,
                "max_voltage_dev": 0.02,
                "status": "success",
                "raw_json_path": "case_low.json",
            },
            {
                "case_id": "case_high",
                "SCR": 2.0,
                "disturbance_mag": 0.02,
                "J": 0.2,
                "D": 4.0,
                "score": 0.10,
                "rocof_abs_max": 0.4,
                "nadir": 49.95,
                "nadir_deviation": 0.05,
                "settling_time_freq": 0.25,
                "max_voltage_dev": 0.01,
                "status": "success",
                "raw_json_path": "case_high.json",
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
                "selected_J": 0.1,
                "selected_D": 2.0,
            },
            {
                "selector_type": "gamma_risk_effort_linear",
                "SCR": 2.0,
                "disturbance_mag": 0.02,
                "gamma": 2.0,
                "selected_J": 0.2,
                "selected_D": 4.0,
            },
        ]
    )


def test_constraint_taxonomy_classifies_dynamic_action_and_unavailable() -> None:
    taxonomy = build_constraint_taxonomy(
        {
            "existing_reduced_order_closed_loop_sweep_metrics": tuple(_sweep_df().columns),
            "step5c_selected_gamma_sensitive_schedules": tuple(_schedule_df().columns),
            "step5c_gamma_sensitive_schedule_candidates": ("J", "D"),
        }
    )

    by_name = {row["constraint_name"]: row for row in taxonomy}
    assert by_name["proxy_rocof_abs_max"]["category"] == DYNAMIC
    assert by_name["proxy_J_effort"]["category"] == ACTION_EFFORT
    assert by_name["proxy_delta_J_abs"]["category"] == UNAVAILABLE


def test_candidate_surface_expands_over_two_gamma_dimensions() -> None:
    rows = build_candidate_gamma_surface(
        _sweep_df().to_dict("records"),
        gamma_dynamic_values=(1.0, 2.0),
        gamma_effort_values=(1.0, 2.0),
    )

    assert len(rows) == 2 * 2 * 2


def test_dynamic_constraints_use_gamma_dynamic() -> None:
    rows = build_candidate_gamma_surface(
        _sweep_df().iloc[[0]].to_dict("records"),
        gamma_dynamic_values=(1.0, 2.0),
        gamma_effort_values=(1.0,),
    )

    by_gamma = {row["gamma_dynamic"]: row for row in rows}
    assert by_gamma[1.0]["dynamic_safe"] is True
    assert by_gamma[2.0]["dynamic_safe"] is False
    assert by_gamma[2.0]["dynamic_worst_violation_name"] == "proxy_rocof_abs_max"


def test_action_constraints_use_gamma_effort() -> None:
    sweep = _sweep_df().iloc[[1]].copy()
    sweep.loc[:, "D"] = 6.0
    rows = build_candidate_gamma_surface(
        sweep.to_dict("records"),
        gamma_dynamic_values=(1.0,),
        gamma_effort_values=(1.0, 2.0),
    )

    by_gamma = {row["gamma_effort"]: row for row in rows}
    assert by_gamma[1.0]["action_effort_safe"] is True
    assert by_gamma[2.0]["action_effort_safe"] is False
    assert by_gamma[2.0]["action_effort_worst_violation_name"] in {
        "proxy_J_effort",
        "proxy_D_effort",
    }


def test_joint_safe_is_dynamic_and_action_effort_safe() -> None:
    rows = build_candidate_gamma_surface(
        _sweep_df().iloc[[0]].to_dict("records"),
        gamma_dynamic_values=(2.0,),
        gamma_effort_values=(1.0,),
    )

    assert rows[0]["dynamic_safe"] is False
    assert rows[0]["action_effort_safe"] is True
    assert rows[0]["joint_safe"] is False


def test_selected_action_surface_maps_selected_jd_to_dynamic_metrics() -> None:
    rows = build_selected_action_gamma_surface(
        schedule_rows=_schedule_df().iloc[[0]].to_dict("records"),
        sweep_rows=_sweep_df().to_dict("records"),
        gamma_dynamic_values=(1.0,),
        gamma_effort_values=(1.0,),
    )

    assert len(rows) == 1
    assert rows[0]["performance_score"] == pytest.approx(0.20)
    assert rows[0]["rocof_abs_max"] == pytest.approx(0.8)
    assert rows[0]["dynamic_result_id"] == "case_low"


def test_summary_computes_dynamic_action_and_joint_ratios() -> None:
    rows = [
        {
            "gamma_dynamic": 1.0,
            "gamma_effort": 1.0,
            "performance_score": 0.1,
            "rocof_abs_max": 0.4,
            "nadir_deviation": 0.05,
            "settling_time_freq": 0.2,
            "max_voltage_dev": 0.01,
            "dynamic_safe": True,
            "action_effort_safe": True,
            "joint_safe": True,
            "dynamic_violation_severity": 0.0,
            "action_effort_violation_severity": 0.0,
            "joint_violation_severity": 0.0,
            "normalized_control_effort": 1.0,
        },
        {
            "gamma_dynamic": 1.0,
            "gamma_effort": 1.0,
            "performance_score": 0.2,
            "rocof_abs_max": 0.8,
            "nadir_deviation": 0.1,
            "settling_time_freq": 0.5,
            "max_voltage_dev": 0.02,
            "dynamic_safe": False,
            "action_effort_safe": True,
            "joint_safe": False,
            "dynamic_violation_severity": 1.0,
            "action_effort_violation_severity": 0.0,
            "joint_violation_severity": 1.0,
            "normalized_control_effort": 0.0,
        },
    ]

    summary = summarize_decomposition_rows(
        rows,
        group_columns=("gamma_dynamic", "gamma_effort"),
        output_columns=(
            "gamma_dynamic",
            "gamma_effort",
            "row_count",
            "dynamic_safe_ratio",
            "action_effort_safe_ratio",
            "joint_safe_ratio",
        ),
    )

    assert summary[0]["row_count"] == 2
    assert summary[0]["dynamic_safe_ratio"] == pytest.approx(0.5)
    assert summary[0]["action_effort_safe_ratio"] == pytest.approx(1.0)
    assert summary[0]["joint_safe_ratio"] == pytest.approx(0.5)


def test_pareto_front_identifies_nondominated_candidates() -> None:
    front = pareto_front_indices(
        (
            (1.0, 1.0, 1.0),
            (2.0, 0.0, 1.0),
            (3.0, 3.0, 3.0),
        )
    )

    assert set(front) == {0, 1}


def test_conflict_flag_detects_lower_effort_worse_rocof_relationship() -> None:
    rows = [
        {
            "SCR": 2.0,
            "disturbance_mag": 0.02,
            "J": 0.1,
            "D": 1.0,
            "gamma_dynamic": 1.0,
            "gamma_effort": 1.0,
            "performance_score": 5.0,
            "rocof_abs_max": 5.0,
            "dynamic_violation_severity": 4.0,
            "normalized_control_effort": 0.0,
        },
        {
            "SCR": 2.0,
            "disturbance_mag": 0.02,
            "J": 0.2,
            "D": 4.0,
            "gamma_dynamic": 1.0,
            "gamma_effort": 1.0,
            "performance_score": 1.0,
            "rocof_abs_max": 1.0,
            "dynamic_violation_severity": 0.0,
            "normalized_control_effort": 1.0,
        },
    ]

    summary = build_pareto_conflict_summary(rows)

    assert summary[0]["conflict_flag"] is True
    assert summary[0]["correlation_effort_rocof_abs_max"] < 0


def test_pairwise_scalar_comparison_identifies_dominant_category() -> None:
    taxonomy = [
        {"constraint_name": "proxy_rocof_abs_max", "category": DYNAMIC},
        {"constraint_name": "proxy_D_effort", "category": ACTION_EFFORT},
    ]
    scalar_rows = [
        {
            "selector_type": "gamma_risk_effort_linear",
            "SCR": 2.0,
            "disturbance_mag": 0.02,
            "gamma": 2.0,
            "selected_J": 0.1,
            "selected_D": 2.0,
            "evaluated_overall_safe": "false",
            "evaluated_violation_count": 1,
            "evaluated_total_violation_severity": 3.0,
            "evaluated_worst_violation_name": "proxy_rocof_abs_max",
        },
        {
            "selector_type": "gamma_effort_budget",
            "SCR": 2.0,
            "disturbance_mag": 0.02,
            "gamma": 2.0,
            "selected_J": 0.2,
            "selected_D": 8.0,
            "evaluated_overall_safe": "false",
            "evaluated_violation_count": 1,
            "evaluated_total_violation_severity": 2.0,
            "evaluated_worst_violation_name": "proxy_D_effort",
        },
    ]
    selected_surface = [
        {
            "selector_type": "gamma_risk_effort_linear",
            "SCR": 2.0,
            "disturbance_mag": 0.02,
            "policy_gamma": 2.0,
            "gamma_dynamic": 2.0,
            "gamma_effort": 2.0,
            "selected_J": 0.1,
            "selected_D": 2.0,
            "dynamic_safe": False,
            "action_effort_safe": True,
            "joint_safe": False,
            "dynamic_violation_severity": 3.0,
            "action_effort_violation_severity": 0.0,
            "joint_violation_severity": 3.0,
        },
        {
            "selector_type": "gamma_effort_budget",
            "SCR": 2.0,
            "disturbance_mag": 0.02,
            "policy_gamma": 2.0,
            "gamma_dynamic": 2.0,
            "gamma_effort": 2.0,
            "selected_J": 0.2,
            "selected_D": 8.0,
            "dynamic_safe": True,
            "action_effort_safe": False,
            "joint_safe": False,
            "dynamic_violation_severity": 0.0,
            "action_effort_violation_severity": 2.0,
            "joint_violation_severity": 2.0,
        },
    ]

    pairwise = build_pairwise_vs_scalar_gamma(
        scalar_rows=scalar_rows,
        selected_surface_rows=selected_surface,
        taxonomy_rows=taxonomy,
    )

    by_selector = {row["selector_type"]: row for row in pairwise}
    assert by_selector["gamma_risk_effort_linear"]["scalar_result_dominated_by"] == DYNAMIC
    assert by_selector["gamma_effort_budget"]["scalar_result_dominated_by"] == ACTION_EFFORT


def test_input_files_are_not_mutated_and_outputs_are_protected(tmp_path: Path) -> None:
    sweep = _write_csv(tmp_path / "closed_loop_jd_sweep_summary.csv", _sweep_df())
    schedules = _write_csv(tmp_path / "gamma_sensitive_schedules.csv", _schedule_df())
    candidates = _write_csv(
        tmp_path / "gamma_sensitive_schedule_candidates.csv",
        pd.DataFrame([{"J": 0.1, "D": 2.0}]),
    )
    scalar = _write_csv(
        tmp_path / "gamma_tradeoff_evaluated_results.csv",
        pd.DataFrame(
            [
                {
                    "selector_type": "gamma_risk_effort_linear",
                    "SCR": 2.0,
                    "disturbance_mag": 0.02,
                    "gamma": 1.0,
                    "selected_J": 0.1,
                    "selected_D": 2.0,
                    "evaluated_overall_safe": True,
                    "evaluated_violation_count": 0,
                    "evaluated_total_violation_severity": 0.0,
                    "evaluated_worst_violation_name": "",
                }
            ]
        ),
    )
    ablation = _write_csv(
        tmp_path / "gamma_tradeoff_ablation_results.csv",
        pd.DataFrame([{"ablation_mode": "synthetic"}]),
    )
    details = _write_csv(
        tmp_path / "gamma_tradeoff_constraint_details.csv",
        pd.DataFrame([{"constraint_name": "proxy_rocof_abs_max"}]),
    )
    input_paths = [sweep, schedules, candidates, scalar, ablation, details]
    before = {path: path.read_bytes() for path in input_paths}
    out = tmp_path / "out"

    config = GammaDecompositionAnalysisConfig(
        closed_loop_jd_sweep_summary_csv=sweep,
        gamma_sensitive_schedules_csv=schedules,
        gamma_sensitive_candidates_csv=candidates,
        gamma_tradeoff_evaluated_results_csv=scalar,
        gamma_tradeoff_ablation_results_csv=ablation,
        gamma_tradeoff_constraint_details_csv=details,
        gamma_dynamic_values=(1.0, 2.0),
        gamma_effort_values=(1.0, 2.0),
        source_manifest_csv=out / "manifest.csv",
        constraint_taxonomy_csv=out / "taxonomy.csv",
        candidate_surface_csv=out / "candidate.csv",
        selected_action_surface_csv=out / "selected.csv",
        summary_by_gamma_dynamic_effort_csv=out / "summary_gamma.csv",
        summary_by_selector_gamma_dynamic_effort_csv=out / "summary_selector.csv",
        summary_by_scr_gamma_dynamic_effort_csv=out / "summary_scr.csv",
        summary_by_disturbance_gamma_dynamic_effort_csv=out / "summary_disturbance.csv",
        pareto_conflict_summary_csv=out / "pareto.csv",
        pairwise_vs_scalar_gamma_csv=out / "pairwise.csv",
        key_findings_md=out / "findings.md",
        decomposition_doc_md=out / "doc.md",
    )

    result = run_gamma_decomposition_analysis(config)

    assert len(result.candidate_surface_rows) == 8
    assert len(result.selected_action_surface_rows) == 8
    assert {path: path.read_bytes() for path in input_paths} == before

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_gamma_decomposition_analysis(config)
    assert (out / "candidate.csv").exists()


def _write_csv(path: Path, df: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
