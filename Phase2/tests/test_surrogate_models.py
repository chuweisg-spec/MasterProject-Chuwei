from pathlib import Path

import pandas as pd
import pytest

from vsm_sim.surrogate_models import (
    FEATURE_SETS,
    LEAVE_ONE_SCENARIO_OUT,
    MODEL_NAMES,
    SurrogateModelValidationConfig,
    build_group_validation_folds,
    build_model_registry_rows,
    fit_surrogate_estimator,
    predict_surrogate_estimator,
    run_surrogate_model_validation,
    summarize_prediction_errors,
    summarize_rank_quality,
)


def test_model_registry_creation_includes_feature_sets() -> None:
    rows = build_model_registry_rows(
        feature_sets=FEATURE_SETS,
        target_names=("rocof_abs_max", "performance_score"),
    )

    assert len(rows) == len(FEATURE_SETS) * len(MODEL_NAMES)
    assert {row["feature_set_name"] for row in rows} == {
        "base_features",
        "base_plus_effort_features",
    }
    assert all(row["targets_trained"] == "rocof_abs_max|performance_score" for row in rows)


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_train_predict_for_supported_models(model_name: str) -> None:
    x_train = [
        [2.0, 0.02, 0.1],
        [2.0, 0.02, 0.2],
        [4.0, 0.05, 0.1],
        [4.0, 0.05, 0.2],
    ]
    y_train = [
        [1.0, 0.5],
        [0.8, 0.4],
        [0.6, 0.3],
        [0.4, 0.2],
    ]

    estimator = fit_surrogate_estimator(model_name, x_train, y_train)
    predictions = predict_surrogate_estimator(estimator, x_train[:2])

    assert predictions.shape == (2, 2)
    assert predictions[0, 0] == pytest.approx(predictions[0, 0])


def test_group_validation_split_without_leakage() -> None:
    rows = _synthetic_training_rows()

    folds = build_group_validation_folds(
        rows,
        group_column="scenario_group_id",
        validation_protocol=LEAVE_ONE_SCENARIO_OUT,
    )

    assert len(folds) == 4
    for fold in folds:
        train_groups = {rows[index]["scenario_group_id"] for index in fold.train_indices}
        test_groups = {rows[index]["scenario_group_id"] for index in fold.test_indices}
        assert train_groups.isdisjoint(test_groups)
        assert test_groups == {fold.test_group}


def test_metric_error_summary_calculation() -> None:
    prediction_rows = [
        _prediction_row("row_a", y_true=1.0, y_pred=1.5),
        _prediction_row("row_b", y_true=3.0, y_pred=2.5),
    ]

    summary = summarize_prediction_errors(prediction_rows)

    assert len(summary) == 1
    assert summary[0]["feature_set_name"] == "base_features"
    assert summary[0]["row_count"] == 2
    assert summary[0]["MAE"] == pytest.approx(0.5)
    assert summary[0]["RMSE"] == pytest.approx(0.5)
    assert summary[0]["R2"] == pytest.approx(0.75)


def test_action_ranking_best_match_and_top3_hit() -> None:
    training_rows = _synthetic_training_rows()
    scenario = training_rows[0]["scenario_group_id"]
    scenario_rows = [row for row in training_rows if row["scenario_group_id"] == scenario]
    true_sorted = sorted(scenario_rows, key=lambda row: row["performance_score"])
    predicted_best_inside_true_top3 = true_sorted[1]
    prediction_rows = []
    for row in scenario_rows:
        prediction_rows.append(
            {
                "feature_set_name": "base_features",
                "validation_protocol": LEAVE_ONE_SCENARIO_OUT,
                "fold_id": "fold_001",
                "model_name": "knn_baseline",
                "row_id": row["row_id"],
                "target_name": "performance_score",
                "y_true": row["performance_score"],
                "y_pred": (
                    -1.0
                    if row["row_id"] == predicted_best_inside_true_top3["row_id"]
                    else row["performance_score"] + 1.0
                ),
            }
        )

    summary = summarize_rank_quality(
        prediction_rows=prediction_rows,
        training_rows=training_rows,
    )
    target = _row_for(
        summary,
        feature_set_name="base_features",
        model_name="knn_baseline",
        validation_protocol=LEAVE_ONE_SCENARIO_OUT,
    )

    assert target["scenario_count"] == 1
    assert target["best_action_match_rate"] == pytest.approx(0.0)
    assert target["top3_hit_rate"] == pytest.approx(1.0)
    assert target["mean_true_performance_regret"] > 0.0


def test_input_files_are_not_mutated_and_outputs_are_protected(tmp_path: Path) -> None:
    config, input_paths = _write_inputs(tmp_path)
    before = {path: path.read_bytes() for path in input_paths}

    result = run_surrogate_model_validation(config)

    assert len(result.model_registry_rows) == len(FEATURE_SETS) * len(MODEL_NAMES)
    assert result.prediction_result_rows
    assert result.metric_error_summary_rows
    assert result.rank_quality_summary_rows
    assert {path: path.read_bytes() for path in input_paths} == before
    assert Path(config.model_registry_csv).exists()
    assert Path(config.key_findings_md).exists()
    assert all("feature_set_name" in row for row in result.model_registry_rows)
    assert all("feature_set_name" in row for row in result.metric_error_summary_rows)

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_surrogate_model_validation(config)


def _synthetic_training_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    row_index = 1
    for scr in (2.0, 4.0):
        for disturbance in (0.02, 0.05):
            for j_value in (0.1, 0.2):
                for d_value in (1.0, 2.0):
                    xg = 1.0 / scr
                    normalized_j = (j_value - 0.1) / 0.1
                    normalized_d = d_value - 1.0
                    effort = 0.5 * (normalized_j + normalized_d)
                    rocof = 3.0 / scr + 4.0 * disturbance - 0.8 * j_value - 0.25 * d_value
                    performance = rocof + 0.05 * effort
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
                            "normalized_J_position": normalized_j,
                            "normalized_D_position": normalized_d,
                            "normalized_control_effort": effort,
                            "rocof_abs_max": rocof,
                            "performance_score": performance,
                            "scenario_group_id": f"scenario_SCR_{scr:g}__dmag_{disturbance:g}",
                            "scr_group_id": f"SCR_{scr:g}",
                            "disturbance_group_id": f"dmag_{disturbance:g}",
                            "random_split_group_id": f"random_split_fold_{row_index % 3}",
                        }
                    )
                    row_index += 1
    return rows


def _prediction_row(row_id: str, *, y_true: float, y_pred: float) -> dict[str, object]:
    error = y_pred - y_true
    return {
        "feature_set_name": "base_features",
        "validation_protocol": LEAVE_ONE_SCENARIO_OUT,
        "fold_id": "fold_001",
        "model_name": "knn_baseline",
        "row_id": row_id,
        "SCR": 2.0,
        "disturbance_mag": 0.02,
        "J": 0.1,
        "D": 1.0,
        "target_name": "performance_score",
        "y_true": y_true,
        "y_pred": y_pred,
        "abs_error": abs(error),
        "squared_error": error * error,
    }


def _write_inputs(tmp_path: Path) -> tuple[SurrogateModelValidationConfig, list[Path]]:
    input_dir = tmp_path / "inputs"
    output_dir = tmp_path / "outputs"
    rows = _synthetic_training_rows()
    training_csv = _write_csv(input_dir / "surrogate_training_dataset.csv", rows)
    feature_schema_csv = _write_csv(
        input_dir / "surrogate_feature_schema.csv",
        [
            {
                "feature_name": column,
                "role": "synthetic",
                "leakage_risk": "low",
            }
            for column in rows[0]
            if column
            in {
                "SCR",
                "disturbance_mag",
                "J",
                "D",
                "Xg",
                "interaction_SCR_D",
                "interaction_disturbance_D",
                "interaction_J_D",
                "interaction_Xg_D",
                "normalized_J_position",
                "normalized_D_position",
                "normalized_control_effort",
            }
        ],
    )
    target_schema_csv = _write_csv(
        input_dir / "surrogate_target_schema.csv",
        [
            {
                "target_name": "rocof_abs_max",
                "available": "true",
                "recommended_for_modeling": "true",
                "target_category": "synthetic_dynamic",
            },
            {
                "target_name": "performance_score",
                "available": "true",
                "recommended_for_modeling": "true",
                "target_category": "synthetic_score",
            },
            {
                "target_name": "max_current_proxy",
                "available": "true",
                "recommended_for_modeling": "false",
                "target_category": "diagnostic",
            },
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
    config = SurrogateModelValidationConfig(
        training_dataset_csv=training_csv,
        feature_schema_csv=feature_schema_csv,
        target_schema_csv=target_schema_csv,
        validation_groups_csv=validation_groups_csv,
        source_manifest_csv=output_dir / "surrogate_model_validation_source_manifest.csv",
        model_registry_csv=output_dir / "surrogate_model_registry.csv",
        prediction_results_csv=output_dir / "surrogate_prediction_results.csv",
        metric_error_summary_csv=output_dir / "surrogate_metric_error_summary.csv",
        group_validation_summary_csv=output_dir
        / "surrogate_group_validation_summary.csv",
        rank_quality_summary_csv=output_dir / "surrogate_rank_quality_summary.csv",
        key_findings_md=output_dir / "surrogate_model_validation_key_findings.md",
        validation_doc_md=output_dir / "surrogate_model_validation.md",
    )
    return config, [
        training_csv,
        feature_schema_csv,
        target_schema_csv,
        validation_groups_csv,
    ]


def _write_csv(path: Path, rows: list[dict[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _row_for(rows: list[dict[str, object]], **criteria: object) -> dict[str, object]:
    for row in rows:
        if all(row.get(key) == value for key, value in criteria.items()):
            return row
    raise AssertionError(f"No row found for criteria {criteria}")
