from pathlib import Path

import pandas as pd
import pytest

from vsm_sim.surrogate_gamma_scheduling import (
    DEFAULT_MODEL_CONFIGS,
    DEFAULT_VALIDATION_PROTOCOLS,
    TARGET_COLUMNS,
    SurrogateGammaModelConfig,
    SurrogateGammaSchedulingConfig,
    SurrogateGammaValidationProtocol,
    build_action_sensitivity_summary,
    build_model_config_manifest_rows,
    build_predicted_candidate_metric_rows,
    build_surrogate_gamma_schedule_rows,
    evaluate_surrogate_gamma_schedules,
    run_surrogate_gamma_scheduling,
    summarize_comparison_with_lookup,
    summarize_physical_proxy_support,
    summarize_tradeoff_by_model_selector_gamma,
    validate_step5ic_inputs,
)
from vsm_sim.surrogate_models import BASE_FEATURES, BASE_PLUS_EFFORT_FEATURES


SELECTOR = "gamma_effort_budget"


def test_model_config_manifest_creation_uses_requested_configs() -> None:
    rows = build_model_config_manifest_rows(
        model_configs=DEFAULT_MODEL_CONFIGS,
        target_names=TARGET_COLUMNS,
        registry_rows=_registry_rows(DEFAULT_MODEL_CONFIGS),
    )

    assert len(rows) == 5
    assert {row["model_config_id"] for row in rows} == {
        "knn_baseline__base_features",
        "random_forest__base_features",
        "extra_trees__base_features",
        "random_forest__base_plus_effort_features",
        "extra_trees__base_plus_effort_features",
    }
    assert all(row["model_name"] != "gradient_boosting" for row in rows)
    primary = _row_for(rows, model_config_id="random_forest__base_features")
    assert primary["model_role"] == "primary_evidence"


def test_group_validation_prediction_rows_keep_heldout_group_separate() -> None:
    training_rows = _synthetic_training_rows()
    model_config = SurrogateGammaModelConfig(
        "knn_baseline__base_features",
        "knn_baseline",
        "base_features",
        BASE_FEATURES,
        "baseline",
    )
    protocol = DEFAULT_VALIDATION_PROTOCOLS[0]

    predicted = build_predicted_candidate_metric_rows(
        training_rows=training_rows,
        target_names=TARGET_COLUMNS,
        model_configs=(model_config,),
        validation_protocols=(protocol,),
    )

    group_by_row_id = {row["row_id"]: row["scenario_group_id"] for row in training_rows}
    assert len(predicted) == len(training_rows)
    for row in predicted:
        assert row["heldout_group"] == group_by_row_id[row["row_id"]]


def test_selection_uses_predicted_metrics_not_true_audit_values() -> None:
    predicted_rows = [
        _predicted_row("row_high_true", j_value=0.2, d_value=4.0, predicted_score=5.0, true_score=0.01),
        _predicted_row("row_low_pred", j_value=0.1, d_value=2.0, predicted_score=0.01, true_score=9.0),
    ]

    schedules = build_surrogate_gamma_schedule_rows(
        predicted_rows,
        gammas=(1.0,),
        selector_types=("gamma_risk_effort_linear",),
    )

    assert len(schedules) == 1
    assert schedules[0]["selected_candidate_row_id"] == "row_low_pred"
    assert schedules[0]["selected_J"] == pytest.approx(0.1)


def test_evaluation_uses_true_metrics_only_and_lookup_deltas() -> None:
    training_rows = _manual_training_rows()
    schedules = [
        _schedule_row(gamma=1.0, j_value=0.2, d_value=4.0, predicted_score=-99.0),
        _schedule_row(gamma=2.0, j_value=0.1, d_value=2.0, predicted_score=-99.0),
    ]
    lookup_rows = [
        _lookup_row(gamma=1.0, j_value=0.2, d_value=4.0),
        _lookup_row(gamma=2.0, j_value=0.2, d_value=4.0),
    ]

    evaluated = evaluate_surrogate_gamma_schedules(
        schedule_rows=schedules,
        training_rows=training_rows,
        lookup_schedule_rows=lookup_rows,
    )

    gamma2 = _row_for(evaluated, gamma=2.0)
    assert gamma2["true_performance_score"] == pytest.approx(0.2)
    assert gamma2["predicted_performance_score"] == pytest.approx(-99.0)
    assert gamma2["action_changed_vs_gamma_1"] is True
    assert gamma2["dynamic_response_changed_vs_gamma_1"] is True
    assert gamma2["effort_proxy_changed_vs_gamma_1"] is True
    assert gamma2["matches_lookup_action"] is False
    assert gamma2["true_performance_regret_vs_lookup"] == pytest.approx(0.15)


def test_one_selected_action_per_scenario_gamma_selector_model_config() -> None:
    predicted_rows = [
        _predicted_row("row_a1", scr=2.0, disturbance=0.02, j_value=0.2, d_value=4.0, predicted_score=0.1),
        _predicted_row("row_a2", scr=2.0, disturbance=0.02, j_value=0.1, d_value=2.0, predicted_score=0.2),
        _predicted_row("row_b1", scr=3.0, disturbance=0.02, j_value=0.2, d_value=4.0, predicted_score=0.1),
        _predicted_row("row_b2", scr=3.0, disturbance=0.02, j_value=0.1, d_value=2.0, predicted_score=0.2),
    ]

    schedules = build_surrogate_gamma_schedule_rows(
        predicted_rows,
        gammas=(1.0, 2.0),
        selector_types=(SELECTOR,),
    )

    assert len(schedules) == 4
    keys = {
        (
            row["model_config_id"],
            row["selector_type"],
            row["SCR"],
            row["disturbance_mag"],
            row["gamma"],
        )
        for row in schedules
    }
    assert len(keys) == len(schedules)


def test_tradeoff_and_physical_proxy_summaries_classify_direction() -> None:
    evaluated = evaluate_surrogate_gamma_schedules(
        schedule_rows=[
            _schedule_row(gamma=1.0, j_value=0.2, d_value=4.0),
            _schedule_row(gamma=2.0, j_value=0.1, d_value=2.0),
        ],
        training_rows=_manual_training_rows(),
        lookup_schedule_rows=[
            _lookup_row(gamma=1.0, j_value=0.2, d_value=4.0),
            _lookup_row(gamma=2.0, j_value=0.2, d_value=4.0),
        ],
    )

    tradeoff = summarize_tradeoff_by_model_selector_gamma(evaluated)
    physical = summarize_physical_proxy_support(evaluated)
    sensitivity = build_action_sensitivity_summary(evaluated)
    comparison = summarize_comparison_with_lookup(evaluated)

    gamma2_tradeoff = _row_for(tradeoff, gamma=2.0)
    gamma2_physical = _row_for(physical, gamma=2.0)
    gamma2_comparison = _row_for(comparison, gamma=2.0)
    assert gamma2_tradeoff["tradeoff_direction_preserved"] is True
    assert gamma2_tradeoff["effort_proxy_decrease_rate_vs_gamma_1"] == pytest.approx(1.0)
    assert gamma2_tradeoff["rocof_worsen_rate_vs_gamma_1"] == pytest.approx(1.0)
    assert gamma2_physical["proxy_support_direction"] == "supports_step5h"
    assert sensitivity[0]["gamma_changed_action"] is True
    assert gamma2_comparison["action_match_rate"] == pytest.approx(0.0)


def test_base_plus_effort_sensitivity_is_manifested_separately() -> None:
    rows = build_model_config_manifest_rows(
        model_configs=DEFAULT_MODEL_CONFIGS,
        target_names=TARGET_COLUMNS,
        registry_rows=_registry_rows(DEFAULT_MODEL_CONFIGS),
    )

    plus = _row_for(
        rows,
        model_config_id="random_forest__base_plus_effort_features",
    )
    base = _row_for(rows, model_config_id="random_forest__base_features")
    assert "normalized_control_effort" in plus["feature_columns"]
    assert "normalized_control_effort" not in base["feature_columns"]
    assert plus["model_role"] == "effort_feature_sensitivity"


def test_random_split_is_rejected_for_scheduling() -> None:
    rows = _synthetic_training_rows()

    with pytest.raises(ValueError, match="random_split"):
        validate_step5ic_inputs(
            training_rows=rows,
            training_columns=tuple(rows[0].keys()),
            target_names=TARGET_COLUMNS,
            model_configs=(DEFAULT_MODEL_CONFIGS[0],),
            validation_protocols=(
                SurrogateGammaValidationProtocol(
                    "random_split",
                    "random_split_group_id",
                    "diagnostic_only",
                ),
            ),
        )


def test_run_surrogate_gamma_scheduling_does_not_mutate_inputs(tmp_path: Path) -> None:
    config, input_paths = _write_step5ic_inputs(tmp_path)
    before = {path: path.read_bytes() for path in input_paths}

    result = run_surrogate_gamma_scheduling(config)

    assert result.predicted_candidate_metric_rows
    assert result.schedule_rows
    assert result.evaluated_result_rows
    assert {path: path.read_bytes() for path in input_paths} == before
    assert Path(config.predicted_candidate_metrics_csv).exists()
    assert Path(config.key_findings_md).exists()

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_surrogate_gamma_scheduling(config)


def _synthetic_training_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    row_index = 1
    for scr in (2.0, 3.0):
        for disturbance in (0.02, 0.05):
            for j_value, d_value, effort, rocof, score, rms in (
                (0.1, 2.0, 0.0, 2.0, 0.2, 0.10),
                (0.1, 4.0, 0.5, 1.0, 0.1, 0.20),
                (0.2, 2.0, 0.5, 1.0, 0.1, 0.20),
                (0.2, 4.0, 1.0, 0.5, 0.05, 0.30),
            ):
                xg = 1.0 / scr
                rows.append(
                    {
                        "row_id": f"row_{row_index:03d}",
                        "case_id": f"case_{row_index:03d}",
                        "SCR": scr,
                        "disturbance_mag": disturbance,
                        "J": j_value,
                        "D": d_value,
                        "Xg": xg,
                        "interaction_SCR_D": scr * d_value,
                        "interaction_disturbance_D": disturbance * d_value,
                        "interaction_J_D": j_value * d_value,
                        "interaction_Xg_D": xg * d_value,
                        "normalized_J_position": 0.0 if j_value == 0.1 else 1.0,
                        "normalized_D_position": 0.0 if d_value == 2.0 else 1.0,
                        "normalized_control_effort": effort,
                        "rocof_abs_max": rocof,
                        "nadir": 50.0 - 0.01 * rocof,
                        "nadir_deviation": 0.01 * rocof,
                        "settling_time_freq": 0.1 * rocof,
                        "max_voltage_dev": 0.001 * rocof,
                        "performance_score": score,
                        "rms_post_disturbance_current_proxy": rms,
                        "rms_post_disturbance_apparent_power_proxy": rms + 0.01,
                        "post_disturbance_effort_energy_proxy": rms * rms,
                        "max_current_proxy": 1.0,
                        "max_apparent_power_proxy": 1.0,
                        "scenario_group_id": f"scenario_SCR_{scr:g}__dmag_{disturbance:g}",
                        "scr_group_id": f"SCR_{scr:g}",
                        "disturbance_group_id": f"dmag_{disturbance:g}",
                        "random_split_group_id": f"random_split_fold_{row_index % 3}",
                    }
                )
                row_index += 1
    return rows


def _manual_training_rows() -> list[dict[str, object]]:
    rows = _synthetic_training_rows()
    return [
        row
        for row in rows
        if row["SCR"] == 2.0
        and row["disturbance_mag"] == 0.02
        and (row["J"], row["D"]) in {(0.1, 2.0), (0.2, 4.0)}
    ]


def _predicted_row(
    row_id: str,
    *,
    scr: float = 2.0,
    disturbance: float = 0.02,
    j_value: float,
    d_value: float,
    predicted_score: float,
    true_score: float = 0.0,
) -> dict[str, object]:
    row = {
        "validation_protocol": "leave_one_scenario_out",
        "fold_id": "fold_001",
        "heldout_group": f"scenario_SCR_{scr:g}__dmag_{disturbance:g}",
        "model_config_id": "random_forest__base_features",
        "model_name": "random_forest",
        "feature_set_name": "base_features",
        "model_role": "primary_evidence",
        "row_id": row_id,
        "SCR": scr,
        "disturbance_mag": disturbance,
        "J": j_value,
        "D": d_value,
    }
    values = {
        "rocof_abs_max": predicted_score + 0.5,
        "nadir": 49.99,
        "nadir_deviation": 0.01,
        "settling_time_freq": 0.1,
        "max_voltage_dev": 0.001,
        "performance_score": predicted_score,
        "rms_post_disturbance_current_proxy": 0.1,
        "rms_post_disturbance_apparent_power_proxy": 0.11,
        "post_disturbance_effort_energy_proxy": 0.01,
    }
    for target, value in values.items():
        row[f"predicted_{target}"] = value
        row[f"true_{target}"] = true_score if target == "performance_score" else value
    return row


def _schedule_row(
    *,
    gamma: float,
    j_value: float,
    d_value: float,
    predicted_score: float = 0.0,
) -> dict[str, object]:
    return {
        "validation_protocol": "leave_one_scenario_out",
        "fold_id": "fold_001",
        "heldout_group": "scenario_SCR_2__dmag_0p02",
        "model_config_id": "random_forest__base_features",
        "model_name": "random_forest",
        "feature_set_name": "base_features",
        "model_role": "primary_evidence",
        "selector_type": SELECTOR,
        "SCR": 2.0,
        "disturbance_mag": 0.02,
        "gamma": gamma,
        "selected_J": j_value,
        "selected_D": d_value,
        "selected_candidate_row_id": f"row_J_{j_value}_D_{d_value}",
        "predicted_selection_score": predicted_score,
        "predicted_performance_score": predicted_score,
        "predicted_overall_safe": True,
        "predicted_violation_count": 0,
        "predicted_total_violation_severity": 0.0,
        "predicted_normalized_control_effort": 0.0,
        "predicted_normalized_safety_risk": 0.0,
        "fallback_used": False,
        "fallback_reason": "",
    }


def _lookup_row(*, gamma: float, j_value: float, d_value: float) -> dict[str, object]:
    return {
        "selector_type": SELECTOR,
        "SCR": 2.0,
        "disturbance_mag": 0.02,
        "gamma": gamma,
        "selected_J": j_value,
        "selected_D": d_value,
    }


def _write_step5ic_inputs(
    tmp_path: Path,
) -> tuple[SurrogateGammaSchedulingConfig, list[Path]]:
    input_dir = tmp_path / "inputs"
    output_dir = tmp_path / "outputs"
    rows = _synthetic_training_rows()
    model_config = SurrogateGammaModelConfig(
        "knn_baseline__base_features",
        "knn_baseline",
        "base_features",
        BASE_FEATURES,
        "baseline",
    )
    protocol = DEFAULT_VALIDATION_PROTOCOLS[0]
    training_csv = _write_csv(input_dir / "surrogate_training_dataset.csv", rows)
    feature_schema_csv = _write_csv(
        input_dir / "surrogate_feature_schema.csv",
        [{"feature_name": column, "role": "synthetic", "leakage_risk": "low"} for column in BASE_PLUS_EFFORT_FEATURES],
    )
    target_schema_csv = _write_csv(
        input_dir / "surrogate_target_schema.csv",
        [
            {
                "target_name": target,
                "available": "true",
                "recommended_for_modeling": "true",
                "target_category": "synthetic",
            }
            for target in TARGET_COLUMNS
        ],
    )
    validation_groups_csv = _write_csv(
        input_dir / "surrogate_validation_groups.csv",
        [
            {
                "row_id": row["row_id"],
                "scenario_group_id": row["scenario_group_id"],
                "scr_group_id": row["scr_group_id"],
                "disturbance_group_id": row["disturbance_group_id"],
                "random_split_group_id": row["random_split_group_id"],
            }
            for row in rows
        ],
    )
    registry_csv = _write_csv(
        input_dir / "surrogate_model_registry.csv",
        _registry_rows((model_config,)),
    )
    metric_error_csv = _write_csv(
        input_dir / "surrogate_metric_error_summary.csv",
        [{"feature_set_name": "base_features", "model_name": "knn_baseline"}],
    )
    rank_quality_csv = _write_csv(
        input_dir / "surrogate_rank_quality_summary.csv",
        [{"feature_set_name": "base_features", "model_name": "knn_baseline"}],
    )
    lookup_csv = _write_csv(
        input_dir / "gamma_sensitive_schedules.csv",
        _lookup_rows_for_training(rows, gammas=(1.0, 2.0), selector_types=(SELECTOR,)),
    )
    tradeoff_csv = _write_csv(
        input_dir / "gamma_tradeoff_evaluated_results.csv",
        [{"selector_type": SELECTOR, "gamma": 1.0}],
    )
    support_csv = _write_csv(
        input_dir / "physical_proxy_tradeoff_support_matrix.csv",
        [{"proxy_name": "rms_post_disturbance_current_proxy", "final_support_level": "strong_support"}],
    )
    key_findings_md = input_dir / "surrogate_model_validation_key_findings.md"
    key_findings_md.write_text("# Key Findings\n\nSynthetic.\n", encoding="utf-8")
    config = SurrogateGammaSchedulingConfig(
        training_dataset_csv=training_csv,
        feature_schema_csv=feature_schema_csv,
        target_schema_csv=target_schema_csv,
        validation_groups_csv=validation_groups_csv,
        surrogate_model_registry_csv=registry_csv,
        surrogate_model_validation_key_findings_md=key_findings_md,
        surrogate_metric_error_summary_csv=metric_error_csv,
        surrogate_rank_quality_summary_csv=rank_quality_csv,
        gamma_sensitive_schedules_csv=lookup_csv,
        gamma_tradeoff_evaluated_results_csv=tradeoff_csv,
        physical_proxy_tradeoff_support_matrix_csv=support_csv,
        gammas=(1.0, 2.0),
        selector_types=(SELECTOR,),
        model_configs=(model_config,),
        validation_protocols=(protocol,),
        source_manifest_csv=output_dir / "surrogate_gamma_scheduling_source_manifest.csv",
        model_config_manifest_csv=output_dir / "surrogate_gamma_model_config_manifest.csv",
        predicted_candidate_metrics_csv=output_dir / "surrogate_gamma_predicted_candidate_metrics.csv",
        schedules_csv=output_dir / "surrogate_gamma_schedules.csv",
        evaluated_results_csv=output_dir / "surrogate_gamma_evaluated_results.csv",
        action_sensitivity_summary_csv=output_dir / "surrogate_gamma_action_sensitivity_summary.csv",
        tradeoff_summary_by_model_gamma_csv=output_dir / "surrogate_gamma_tradeoff_summary_by_model_gamma.csv",
        tradeoff_summary_by_model_selector_gamma_csv=output_dir / "surrogate_gamma_tradeoff_summary_by_model_selector_gamma.csv",
        comparison_with_lookup_csv=output_dir / "surrogate_gamma_comparison_with_lookup.csv",
        physical_proxy_summary_csv=output_dir / "surrogate_gamma_physical_proxy_summary.csv",
        key_findings_md=output_dir / "surrogate_gamma_robustness_key_findings.md",
        robustness_doc_md=output_dir / "surrogate_gamma_scheduling_robustness.md",
    )
    return config, [
        training_csv,
        feature_schema_csv,
        target_schema_csv,
        validation_groups_csv,
        registry_csv,
        metric_error_csv,
        rank_quality_csv,
        lookup_csv,
        tradeoff_csv,
        support_csv,
        key_findings_md,
    ]


def _registry_rows(
    model_configs: tuple[SurrogateGammaModelConfig, ...],
) -> list[dict[str, object]]:
    return [
        {
            "feature_set_name": config.feature_set_name,
            "model_name": config.model_name,
            "estimator_type": "synthetic",
            "hyperparameters": "{}",
            "targets_trained": "|".join(TARGET_COLUMNS),
            "feature_columns": "|".join(config.feature_columns),
            "notes": "synthetic",
        }
        for config in model_configs
    ]


def _lookup_rows_for_training(
    rows: list[dict[str, object]],
    *,
    gammas: tuple[float, ...],
    selector_types: tuple[str, ...],
) -> list[dict[str, object]]:
    scenarios = sorted({(row["SCR"], row["disturbance_mag"]) for row in rows})
    output: list[dict[str, object]] = []
    for scr, disturbance in scenarios:
        for selector in selector_types:
            for gamma in gammas:
                output.append(
                    {
                        "selector_type": selector,
                        "SCR": scr,
                        "disturbance_mag": disturbance,
                        "gamma": gamma,
                        "selected_J": 0.2 if gamma == 1.0 else 0.1,
                        "selected_D": 4.0 if gamma == 1.0 else 2.0,
                    }
                )
    return output


def _write_csv(path: Path, rows: list[dict[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _row_for(rows: list[dict[str, object]], **criteria: object) -> dict[str, object]:
    for row in rows:
        if all(row.get(key) == value for key, value in criteria.items()):
            return row
    raise AssertionError(f"No row found for criteria {criteria}")
