"""Step 5I-B learned surrogate model validation.

This module trains modest scikit-learn regressors on the existing Step 5I-A
surrogate dataset. It does not run MATLAB/Simulink, generate gamma-sensitive
schedules, modify controller behavior, or change the Simulink model.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .gamma_decomposition_analysis import (
    REPO_DIR,
    SUMMARY_DIR,
    read_csv_rows,
    write_csv,
    write_text,
)
from .surrogate_dataset import (
    DEFAULT_FEATURE_SCHEMA_CSV,
    DEFAULT_TARGET_SCHEMA_CSV,
    DEFAULT_TRAINING_DATASET_CSV,
    DEFAULT_VALIDATION_GROUPS_CSV,
    TARGET_COLUMN_ORDER,
)


DEFAULT_SOURCE_MANIFEST_CSV = (
    SUMMARY_DIR / "surrogate_model_validation_source_manifest.csv"
)
DEFAULT_MODEL_REGISTRY_CSV = SUMMARY_DIR / "surrogate_model_registry.csv"
DEFAULT_PREDICTION_RESULTS_CSV = SUMMARY_DIR / "surrogate_prediction_results.csv"
DEFAULT_METRIC_ERROR_SUMMARY_CSV = (
    SUMMARY_DIR / "surrogate_metric_error_summary.csv"
)
DEFAULT_GROUP_VALIDATION_SUMMARY_CSV = (
    SUMMARY_DIR / "surrogate_group_validation_summary.csv"
)
DEFAULT_RANK_QUALITY_SUMMARY_CSV = (
    SUMMARY_DIR / "surrogate_rank_quality_summary.csv"
)
DEFAULT_KEY_FINDINGS_MD = (
    SUMMARY_DIR / "surrogate_model_validation_key_findings.md"
)
DEFAULT_DOC_MD = REPO_DIR / "paper" / "safety" / "surrogate_model_validation.md"

BASE_FEATURES: tuple[str, ...] = (
    "SCR",
    "disturbance_mag",
    "J",
    "D",
    "Xg",
    "interaction_SCR_D",
    "interaction_disturbance_D",
    "interaction_J_D",
    "interaction_Xg_D",
)
EFFORT_FEATURES: tuple[str, ...] = (
    "normalized_J_position",
    "normalized_D_position",
    "normalized_control_effort",
)
BASE_PLUS_EFFORT_FEATURES: tuple[str, ...] = BASE_FEATURES + EFFORT_FEATURES

MODEL_NAMES: tuple[str, ...] = (
    "knn_baseline",
    "random_forest",
    "extra_trees",
    "gradient_boosting",
)

LEAVE_ONE_SCENARIO_OUT = "leave_one_scenario_out"
LEAVE_ONE_SCR_OUT = "leave_one_scr_out"
LEAVE_ONE_DISTURBANCE_OUT = "leave_one_disturbance_out"
RANDOM_SPLIT = "random_split"
MAIN_VALIDATION_PROTOCOL = LEAVE_ONE_SCENARIO_OUT

CORE_TARGETS: tuple[str, ...] = (
    "rocof_abs_max",
    "nadir",
    "nadir_deviation",
    "settling_time_freq",
    "max_voltage_dev",
    "performance_score",
    "rms_post_disturbance_current_proxy",
    "rms_post_disturbance_apparent_power_proxy",
    "post_disturbance_effort_energy_proxy",
)
RANKING_TARGET = "performance_score"
ROCOF_TARGET = "rocof_abs_max"
EFFORT_COLUMN = "normalized_control_effort"

RANDOM_STATE = 42
FLOAT_TOL = 1.0e-12
MATERIAL_RMSE_RELATIVE_THRESHOLD = 0.05
MATERIAL_RANK_RATE_THRESHOLD = 0.10

SOURCE_MANIFEST_COLUMNS: tuple[str, ...] = (
    "source_file",
    "source_role",
    "row_count",
    "columns_found",
    "missing_columns",
    "compatible",
    "notes",
)
MODEL_REGISTRY_COLUMNS: tuple[str, ...] = (
    "feature_set_name",
    "model_name",
    "estimator_type",
    "hyperparameters",
    "targets_trained",
    "feature_columns",
    "notes",
)
PREDICTION_RESULT_COLUMNS: tuple[str, ...] = (
    "feature_set_name",
    "validation_protocol",
    "fold_id",
    "model_name",
    "row_id",
    "SCR",
    "disturbance_mag",
    "J",
    "D",
    "target_name",
    "y_true",
    "y_pred",
    "abs_error",
    "squared_error",
)
METRIC_ERROR_SUMMARY_COLUMNS: tuple[str, ...] = (
    "feature_set_name",
    "model_name",
    "validation_protocol",
    "target_name",
    "row_count",
    "MAE",
    "RMSE",
    "R2",
    "pearson_correlation",
    "spearman_correlation",
)
GROUP_VALIDATION_SUMMARY_COLUMNS: tuple[str, ...] = (
    "feature_set_name",
    "model_name",
    "validation_protocol",
    "fold_id",
    "test_group",
    "test_row_count",
    "mean_MAE_core_targets",
    "mean_RMSE_core_targets",
    "notes",
)
RANK_QUALITY_SUMMARY_COLUMNS: tuple[str, ...] = (
    "feature_set_name",
    "model_name",
    "validation_protocol",
    "scenario_count",
    "best_action_match_rate",
    "top3_hit_rate",
    "mean_true_performance_regret",
    "mean_true_rocof_regret",
    "mean_true_effort_difference",
    "notes",
)


@dataclass(frozen=True)
class FeatureSet:
    """Named feature set used for robustness checks."""

    name: str
    feature_columns: tuple[str, ...]
    notes: str


@dataclass(frozen=True)
class ValidationProtocol:
    """Group-validation protocol definition."""

    name: str
    group_column: str
    notes: str


@dataclass(frozen=True)
class ValidationFold:
    """One held-out group fold."""

    validation_protocol: str
    fold_id: str
    test_group: str
    train_indices: tuple[int, ...]
    test_indices: tuple[int, ...]


@dataclass(frozen=True)
class SurrogateModelValidationConfig:
    """Input and output paths for Step 5I-B."""

    training_dataset_csv: Path | str = DEFAULT_TRAINING_DATASET_CSV
    feature_schema_csv: Path | str = DEFAULT_FEATURE_SCHEMA_CSV
    target_schema_csv: Path | str = DEFAULT_TARGET_SCHEMA_CSV
    validation_groups_csv: Path | str = DEFAULT_VALIDATION_GROUPS_CSV
    source_manifest_csv: Path | str = DEFAULT_SOURCE_MANIFEST_CSV
    model_registry_csv: Path | str = DEFAULT_MODEL_REGISTRY_CSV
    prediction_results_csv: Path | str = DEFAULT_PREDICTION_RESULTS_CSV
    metric_error_summary_csv: Path | str = DEFAULT_METRIC_ERROR_SUMMARY_CSV
    group_validation_summary_csv: Path | str = (
        DEFAULT_GROUP_VALIDATION_SUMMARY_CSV
    )
    rank_quality_summary_csv: Path | str = DEFAULT_RANK_QUALITY_SUMMARY_CSV
    key_findings_md: Path | str = DEFAULT_KEY_FINDINGS_MD
    validation_doc_md: Path | str = DEFAULT_DOC_MD
    allow_overwrite_result_files: bool = False


@dataclass(frozen=True)
class SurrogateModelValidationResult:
    """In-memory Step 5I-B outputs."""

    source_manifest_rows: list[dict[str, Any]]
    model_registry_rows: list[dict[str, Any]]
    prediction_result_rows: list[dict[str, Any]]
    metric_error_summary_rows: list[dict[str, Any]]
    group_validation_summary_rows: list[dict[str, Any]]
    rank_quality_summary_rows: list[dict[str, Any]]
    key_findings_markdown: str
    validation_doc_markdown: str


FEATURE_SETS: tuple[FeatureSet, ...] = (
    FeatureSet(
        name="base_features",
        feature_columns=BASE_FEATURES,
        notes=(
            "Operating-condition, action, Xg, and interaction features only; "
            "normalized effort features excluded."
        ),
    ),
    FeatureSet(
        name="base_plus_effort_features",
        feature_columns=BASE_PLUS_EFFORT_FEATURES,
        notes=(
            "Base features plus normalized J/D grid positions and normalized "
            "control effort. Effort columns are action-derived but should be "
            "reported as a robustness sensitivity."
        ),
    ),
)
VALIDATION_PROTOCOLS: tuple[ValidationProtocol, ...] = (
    ValidationProtocol(
        name=LEAVE_ONE_SCENARIO_OUT,
        group_column="scenario_group_id",
        notes="Main evidence: one held-out SCR-disturbance scenario.",
    ),
    ValidationProtocol(
        name=LEAVE_ONE_SCR_OUT,
        group_column="scr_group_id",
        notes="Stress test: one held-out SCR value.",
    ),
    ValidationProtocol(
        name=LEAVE_ONE_DISTURBANCE_OUT,
        group_column="disturbance_group_id",
        notes="Stress test: one held-out disturbance magnitude.",
    ),
    ValidationProtocol(
        name=RANDOM_SPLIT,
        group_column="random_split_group_id",
        notes="Secondary diagnostic only: deterministic random row folds.",
    ),
)


def run_surrogate_model_validation(
    config: SurrogateModelValidationConfig | None = None,
) -> SurrogateModelValidationResult:
    """Train and validate Step 5I-B surrogate models and write artifacts."""

    cfg = config or SurrogateModelValidationConfig()
    output_paths = (
        cfg.source_manifest_csv,
        cfg.model_registry_csv,
        cfg.prediction_results_csv,
        cfg.metric_error_summary_csv,
        cfg.group_validation_summary_csv,
        cfg.rank_quality_summary_csv,
        cfg.key_findings_md,
        cfg.validation_doc_md,
    )
    if not cfg.allow_overwrite_result_files:
        existing = [Path(path) for path in output_paths if Path(path).exists()]
        if existing:
            names = ", ".join(_display_path(path) for path in existing)
            raise FileExistsError(
                "Refusing to overwrite existing Step 5I-B result files: "
                + names
            )

    inputs = load_surrogate_model_inputs(cfg)
    training_rows = inputs["training_rows"]
    target_names = recommended_target_names(
        target_schema_rows=inputs["target_schema_rows"],
        training_columns=inputs["training_columns"],
    )
    validate_training_rows(training_rows, target_names)
    validate_feature_sets(FEATURE_SETS, inputs["training_columns"])

    source_manifest_rows = build_source_manifest_rows(
        inputs=inputs,
        feature_sets=FEATURE_SETS,
        target_names=target_names,
    )
    model_registry_rows = build_model_registry_rows(
        feature_sets=FEATURE_SETS,
        target_names=target_names,
    )

    prediction_rows: list[dict[str, Any]] = []
    group_summary_rows: list[dict[str, Any]] = []
    y_all = target_matrix(training_rows, target_names)

    for feature_set in FEATURE_SETS:
        x_all = feature_matrix(training_rows, feature_set.feature_columns)
        for protocol in VALIDATION_PROTOCOLS:
            folds = build_group_validation_folds(
                training_rows,
                group_column=protocol.group_column,
                validation_protocol=protocol.name,
            )
            for fold in folds:
                x_train = x_all[list(fold.train_indices), :]
                y_train = y_all[list(fold.train_indices), :]
                x_test = x_all[list(fold.test_indices), :]
                y_test = y_all[list(fold.test_indices), :]
                test_rows = [training_rows[index] for index in fold.test_indices]
                for model_name in MODEL_NAMES:
                    estimator = fit_surrogate_estimator(
                        model_name,
                        x_train,
                        y_train,
                    )
                    y_pred = predict_surrogate_estimator(estimator, x_test)
                    fold_predictions = build_prediction_rows(
                        feature_set_name=feature_set.name,
                        validation_protocol=protocol.name,
                        fold_id=fold.fold_id,
                        model_name=model_name,
                        test_group=fold.test_group,
                        test_rows=test_rows,
                        target_names=target_names,
                        y_true=y_test,
                        y_pred=y_pred,
                    )
                    prediction_rows.extend(fold_predictions)
                    group_summary_rows.append(
                        summarize_fold_prediction_errors(
                            fold_predictions,
                            feature_set_name=feature_set.name,
                            model_name=model_name,
                            validation_protocol=protocol.name,
                            fold_id=fold.fold_id,
                            test_group=fold.test_group,
                            test_row_count=len(test_rows),
                            target_names=target_names,
                        )
                    )

    metric_summary_rows = summarize_prediction_errors(prediction_rows)
    rank_quality_rows = summarize_rank_quality(
        prediction_rows=prediction_rows,
        training_rows=training_rows,
    )
    key_findings = render_key_findings_markdown(
        training_rows=training_rows,
        target_names=target_names,
        metric_summary_rows=metric_summary_rows,
        rank_quality_rows=rank_quality_rows,
    )
    validation_doc = render_validation_doc_markdown(
        source_manifest_rows=source_manifest_rows,
        target_names=target_names,
        key_findings_markdown=key_findings,
    )

    write_csv(cfg.source_manifest_csv, SOURCE_MANIFEST_COLUMNS, source_manifest_rows)
    write_csv(cfg.model_registry_csv, MODEL_REGISTRY_COLUMNS, model_registry_rows)
    write_csv(
        cfg.prediction_results_csv,
        PREDICTION_RESULT_COLUMNS,
        prediction_rows,
    )
    write_csv(
        cfg.metric_error_summary_csv,
        METRIC_ERROR_SUMMARY_COLUMNS,
        metric_summary_rows,
    )
    write_csv(
        cfg.group_validation_summary_csv,
        GROUP_VALIDATION_SUMMARY_COLUMNS,
        group_summary_rows,
    )
    write_csv(
        cfg.rank_quality_summary_csv,
        RANK_QUALITY_SUMMARY_COLUMNS,
        rank_quality_rows,
    )
    write_text(cfg.key_findings_md, key_findings)
    write_text(cfg.validation_doc_md, validation_doc)

    return SurrogateModelValidationResult(
        source_manifest_rows=source_manifest_rows,
        model_registry_rows=model_registry_rows,
        prediction_result_rows=prediction_rows,
        metric_error_summary_rows=metric_summary_rows,
        group_validation_summary_rows=group_summary_rows,
        rank_quality_summary_rows=rank_quality_rows,
        key_findings_markdown=key_findings,
        validation_doc_markdown=validation_doc,
    )


def load_surrogate_model_inputs(
    config: SurrogateModelValidationConfig,
) -> dict[str, Any]:
    """Load Step 5I-B input tables."""

    training_rows, training_columns = read_csv_rows(config.training_dataset_csv)
    feature_schema_rows, feature_schema_columns = read_csv_rows(
        config.feature_schema_csv
    )
    target_schema_rows, target_schema_columns = read_csv_rows(
        config.target_schema_csv
    )
    validation_group_rows, validation_group_columns = read_csv_rows(
        config.validation_groups_csv
    )
    return {
        "training_rows": training_rows,
        "training_columns": training_columns,
        "feature_schema_rows": feature_schema_rows,
        "feature_schema_columns": feature_schema_columns,
        "target_schema_rows": target_schema_rows,
        "target_schema_columns": target_schema_columns,
        "validation_group_rows": validation_group_rows,
        "validation_group_columns": validation_group_columns,
        "training_dataset_path": Path(config.training_dataset_csv),
        "feature_schema_path": Path(config.feature_schema_csv),
        "target_schema_path": Path(config.target_schema_csv),
        "validation_groups_path": Path(config.validation_groups_csv),
    }


def recommended_target_names(
    *,
    target_schema_rows: Sequence[Mapping[str, Any]],
    training_columns: Sequence[str],
) -> list[str]:
    """Return available recommended targets in stable target-schema order."""

    recommended = {
        str(row.get("target_name") or "")
        for row in target_schema_rows
        if _as_bool(row.get("available"))
        and _as_bool(row.get("recommended_for_modeling"))
    }
    present = set(training_columns)
    targets = [
        target
        for target in TARGET_COLUMN_ORDER
        if target in recommended and target in present
    ]
    missing = sorted(recommended - present)
    if missing:
        raise ValueError(
            "Recommended target columns are absent from the training dataset: "
            + ", ".join(missing)
        )
    if not targets:
        raise ValueError("No recommended surrogate targets are available.")
    return targets


def validate_feature_sets(
    feature_sets: Sequence[FeatureSet],
    training_columns: Sequence[str],
) -> None:
    """Validate that all configured feature columns exist."""

    present = set(training_columns)
    missing_by_set = {
        feature_set.name: [
            column for column in feature_set.feature_columns if column not in present
        ]
        for feature_set in feature_sets
    }
    missing_text = [
        f"{name}: {', '.join(columns)}"
        for name, columns in missing_by_set.items()
        if columns
    ]
    if missing_text:
        raise ValueError("Missing surrogate feature columns: " + "; ".join(missing_text))


def validate_training_rows(
    rows: Sequence[Mapping[str, Any]],
    target_names: Sequence[str],
) -> None:
    """Validate required identity, validation, feature, and target fields."""

    if not rows:
        raise ValueError("Surrogate training dataset is empty.")
    required_columns = (
        "row_id",
        "SCR",
        "disturbance_mag",
        "J",
        "D",
        "scenario_group_id",
        "scr_group_id",
        "disturbance_group_id",
        "random_split_group_id",
        EFFORT_COLUMN,
        *BASE_PLUS_EFFORT_FEATURES,
        *target_names,
    )
    first_row_columns = set(rows[0].keys())
    missing = [column for column in required_columns if column not in first_row_columns]
    if missing:
        raise ValueError(
            "Surrogate training dataset is missing required columns: "
            + ", ".join(dict.fromkeys(missing))
        )
    row_ids: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        row_id = str(row.get("row_id") or "").strip()
        if not row_id:
            raise ValueError(f"row {row_number} has blank row_id.")
        if row_id in row_ids:
            raise ValueError(f"Duplicate row_id in surrogate dataset: {row_id}")
        row_ids.add(row_id)
        for column in (*BASE_PLUS_EFFORT_FEATURES, *target_names):
            _required_finite_float(row.get(column), f"row {row_number} column {column}")


def build_source_manifest_rows(
    *,
    inputs: Mapping[str, Any],
    feature_sets: Sequence[FeatureSet],
    target_names: Sequence[str],
) -> list[dict[str, Any]]:
    """Build the Step 5I-B source manifest."""

    training_required = {
        "row_id",
        "SCR",
        "disturbance_mag",
        "J",
        "D",
        "scenario_group_id",
        "scr_group_id",
        "disturbance_group_id",
        "random_split_group_id",
        *BASE_PLUS_EFFORT_FEATURES,
        *target_names,
    }
    feature_required = {"feature_name", "role", "leakage_risk"}
    target_required = {
        "target_name",
        "available",
        "recommended_for_modeling",
        "target_category",
    }
    validation_required = {
        "row_id",
        "scenario_group_id",
        "scr_group_id",
        "disturbance_group_id",
        "random_split_group_id",
    }
    rows = [
        _manifest_row(
            path=inputs["training_dataset_path"],
            role="step5ia_training_dataset",
            row_count=len(inputs["training_rows"]),
            columns=inputs["training_columns"],
            required=training_required,
            notes=(
                "One row per existing closed-loop J/D candidate. Used for "
                f"{len(feature_sets)} feature sets and {len(target_names)} targets."
            ),
        ),
        _manifest_row(
            path=inputs["feature_schema_path"],
            role="step5ia_feature_schema",
            row_count=len(inputs["feature_schema_rows"]),
            columns=inputs["feature_schema_columns"],
            required=feature_required,
            notes=(
                "Read to preserve leakage-aware feature definitions. "
                "No response targets are used as features."
            ),
        ),
        _manifest_row(
            path=inputs["target_schema_path"],
            role="step5ia_target_schema",
            row_count=len(inputs["target_schema_rows"]),
            columns=inputs["target_schema_columns"],
            required=target_required,
            notes="Read to select available recommended modeling targets.",
        ),
        _manifest_row(
            path=inputs["validation_groups_path"],
            role="step5ia_validation_groups",
            row_count=len(inputs["validation_group_rows"]),
            columns=inputs["validation_group_columns"],
            required=validation_required,
            notes="Read to audit grouped validation identities.",
        ),
    ]
    return [_ordered(row, SOURCE_MANIFEST_COLUMNS) for row in rows]


def build_model_registry_rows(
    *,
    feature_sets: Sequence[FeatureSet],
    target_names: Sequence[str],
) -> list[dict[str, Any]]:
    """Build the model registry rows for all feature-set/model pairs."""

    rows: list[dict[str, Any]] = []
    for feature_set in feature_sets:
        for model_name in MODEL_NAMES:
            rows.append(
                _ordered(
                    {
                        "feature_set_name": feature_set.name,
                        "model_name": model_name,
                        "estimator_type": estimator_type(model_name),
                        "hyperparameters": json.dumps(
                            model_hyperparameters(model_name),
                            sort_keys=True,
                            separators=(",", ":"),
                        ),
                        "targets_trained": "|".join(target_names),
                        "feature_columns": "|".join(feature_set.feature_columns),
                        "notes": feature_set.notes,
                    },
                    MODEL_REGISTRY_COLUMNS,
                )
            )
    return rows


def build_group_validation_folds(
    rows: Sequence[Mapping[str, Any]],
    *,
    group_column: str,
    validation_protocol: str,
) -> list[ValidationFold]:
    """Return leave-one-group folds and verify train/test group separation."""

    if not rows:
        raise ValueError("Cannot build validation folds for an empty dataset.")
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        group = str(row.get(group_column) or "").strip()
        if not group:
            raise ValueError(f"row {index + 2} has blank {group_column}.")
        groups.setdefault(group, []).append(index)
    if len(groups) < 2:
        raise ValueError(
            f"Validation protocol {validation_protocol} requires at least two "
            f"groups in {group_column}."
        )

    folds: list[ValidationFold] = []
    all_indices = set(range(len(rows)))
    for fold_number, (test_group, test_indices_list) in enumerate(groups.items(), start=1):
        test_indices = tuple(test_indices_list)
        train_indices = tuple(sorted(all_indices - set(test_indices)))
        train_groups = {str(rows[index].get(group_column) or "") for index in train_indices}
        test_groups = {str(rows[index].get(group_column) or "") for index in test_indices}
        overlap = train_groups & test_groups
        if overlap:
            raise ValueError(
                f"Train/test group leakage in {validation_protocol}: "
                + ", ".join(sorted(overlap))
            )
        if not train_indices:
            raise ValueError(f"Fold {fold_number} has no training rows.")
        folds.append(
            ValidationFold(
                validation_protocol=validation_protocol,
                fold_id=f"fold_{fold_number:03d}",
                test_group=test_group,
                train_indices=train_indices,
                test_indices=test_indices,
            )
        )
    return folds


def feature_matrix(
    rows: Sequence[Mapping[str, Any]],
    feature_columns: Sequence[str],
) -> np.ndarray:
    """Return a finite feature matrix."""

    return np.asarray(
        [
            [
                _required_finite_float(row.get(column), f"feature {column}")
                for column in feature_columns
            ]
            for row in rows
        ],
        dtype=float,
    )


def target_matrix(
    rows: Sequence[Mapping[str, Any]],
    target_names: Sequence[str],
) -> np.ndarray:
    """Return a finite multi-target matrix."""

    return np.asarray(
        [
            [
                _required_finite_float(row.get(column), f"target {column}")
                for column in target_names
            ]
            for row in rows
        ],
        dtype=float,
    )


def create_surrogate_estimator(model_name: str) -> Any:
    """Create an unfitted sklearn estimator for a supported model name."""

    if model_name == "knn_baseline":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "estimator",
                    KNeighborsRegressor(n_neighbors=3, weights="uniform"),
                ),
            ]
        )
    if model_name == "random_forest":
        return RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=1,
            random_state=RANDOM_STATE,
        )
    if model_name == "extra_trees":
        return ExtraTreesRegressor(
            n_estimators=200,
            min_samples_leaf=1,
            random_state=RANDOM_STATE,
        )
    if model_name == "gradient_boosting":
        base = GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=2,
            random_state=RANDOM_STATE,
        )
        return MultiOutputRegressor(base)
    raise ValueError(f"Unsupported surrogate model: {model_name}")


def fit_surrogate_estimator(
    model_name: str,
    x_train: Any,
    y_train: Any,
) -> Any:
    """Fit a supported surrogate estimator."""

    x_array = np.asarray(x_train, dtype=float)
    y_array = _ensure_2d_targets(y_train)
    estimator = create_surrogate_estimator(model_name)
    estimator.fit(x_array, y_array)
    return estimator


def predict_surrogate_estimator(estimator: Any, x_test: Any) -> np.ndarray:
    """Predict and return a two-dimensional target matrix."""

    predictions = np.asarray(estimator.predict(np.asarray(x_test, dtype=float)), dtype=float)
    if predictions.ndim == 1:
        predictions = predictions.reshape(-1, 1)
    return predictions


def build_prediction_rows(
    *,
    feature_set_name: str,
    validation_protocol: str,
    fold_id: str,
    model_name: str,
    test_group: str,
    test_rows: Sequence[Mapping[str, Any]],
    target_names: Sequence[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> list[dict[str, Any]]:
    """Build one prediction-result row per test row and target."""

    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Prediction shape mismatch for {model_name}: "
            f"y_true={y_true.shape}, y_pred={y_pred.shape}"
        )
    rows: list[dict[str, Any]] = []
    for row_index, source_row in enumerate(test_rows):
        for target_index, target_name in enumerate(target_names):
            true_value = float(y_true[row_index, target_index])
            pred_value = float(y_pred[row_index, target_index])
            error = pred_value - true_value
            rows.append(
                {
                    "feature_set_name": feature_set_name,
                    "validation_protocol": validation_protocol,
                    "fold_id": fold_id,
                    "test_group": test_group,
                    "model_name": model_name,
                    "row_id": source_row.get("row_id", ""),
                    "SCR": _required_finite_float(source_row.get("SCR"), "SCR"),
                    "disturbance_mag": _required_finite_float(
                        source_row.get("disturbance_mag"),
                        "disturbance_mag",
                    ),
                    "J": _required_finite_float(source_row.get("J"), "J"),
                    "D": _required_finite_float(source_row.get("D"), "D"),
                    "target_name": target_name,
                    "y_true": true_value,
                    "y_pred": pred_value,
                    "abs_error": abs(error),
                    "squared_error": error * error,
                }
            )
    return rows


def summarize_prediction_errors(
    prediction_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize prediction errors by feature set, model, protocol, and target."""

    grouped: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in prediction_rows:
        grouped[
            (
                str(row.get("feature_set_name") or ""),
                str(row.get("model_name") or ""),
                str(row.get("validation_protocol") or ""),
                str(row.get("target_name") or ""),
            )
        ].append(row)

    rows: list[dict[str, Any]] = []
    for key in sorted(grouped, key=_metric_summary_sort_key):
        feature_set_name, model_name, validation_protocol, target_name = key
        group_rows = grouped[key]
        y_true = [_required_finite_float(row.get("y_true"), "y_true") for row in group_rows]
        y_pred = [_required_finite_float(row.get("y_pred"), "y_pred") for row in group_rows]
        abs_errors = [
            _required_finite_float(row.get("abs_error"), "abs_error")
            for row in group_rows
        ]
        squared_errors = [
            _required_finite_float(row.get("squared_error"), "squared_error")
            for row in group_rows
        ]
        rows.append(
            _ordered(
                {
                    "feature_set_name": feature_set_name,
                    "model_name": model_name,
                    "validation_protocol": validation_protocol,
                    "target_name": target_name,
                    "row_count": len(group_rows),
                    "MAE": _mean(abs_errors),
                    "RMSE": math.sqrt(_mean(squared_errors)),
                    "R2": r2_score(y_true, y_pred),
                    "pearson_correlation": paired_correlation(y_true, y_pred),
                    "spearman_correlation": spearman_correlation(y_true, y_pred),
                },
                METRIC_ERROR_SUMMARY_COLUMNS,
            )
        )
    return rows


def summarize_fold_prediction_errors(
    prediction_rows: Sequence[Mapping[str, Any]],
    *,
    feature_set_name: str,
    model_name: str,
    validation_protocol: str,
    fold_id: str,
    test_group: str,
    test_row_count: int,
    target_names: Sequence[str],
) -> dict[str, Any]:
    """Summarize core-target error for one model/fold."""

    core_targets = [target for target in CORE_TARGETS if target in target_names]
    mae_values: list[float] = []
    rmse_values: list[float] = []
    for target in core_targets:
        target_rows = [
            row for row in prediction_rows if row.get("target_name") == target
        ]
        if not target_rows:
            continue
        mae_values.append(
            _mean(
                [
                    _required_finite_float(row.get("abs_error"), "abs_error")
                    for row in target_rows
                ]
            )
        )
        rmse_values.append(
            math.sqrt(
                _mean(
                    [
                        _required_finite_float(row.get("squared_error"), "squared_error")
                        for row in target_rows
                    ]
                )
            )
        )
    notes = (
        f"core_targets={len(mae_values)}"
        if mae_values
        else "No core target predictions available for this fold."
    )
    return _ordered(
        {
            "feature_set_name": feature_set_name,
            "model_name": model_name,
            "validation_protocol": validation_protocol,
            "fold_id": fold_id,
            "test_group": test_group,
            "test_row_count": test_row_count,
            "mean_MAE_core_targets": _mean(mae_values) if mae_values else math.nan,
            "mean_RMSE_core_targets": _mean(rmse_values) if rmse_values else math.nan,
            "notes": notes,
        },
        GROUP_VALIDATION_SUMMARY_COLUMNS,
    )


def summarize_rank_quality(
    *,
    prediction_rows: Sequence[Mapping[str, Any]],
    training_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize action-ranking usefulness by feature set, model, and protocol."""

    rows_by_id = {str(row.get("row_id") or ""): row for row in training_rows}
    expected_scenario_counts: dict[str, int] = defaultdict(int)
    for row in training_rows:
        expected_scenario_counts[str(row.get("scenario_group_id") or "")] += 1

    scenario_predictions: dict[
        tuple[str, str, str, str, str], list[Mapping[str, Any]]
    ] = defaultdict(list)
    for row in prediction_rows:
        if row.get("target_name") != RANKING_TARGET:
            continue
        row_id = str(row.get("row_id") or "")
        source_row = rows_by_id.get(row_id)
        if source_row is None:
            continue
        key = (
            str(row.get("feature_set_name") or ""),
            str(row.get("model_name") or ""),
            str(row.get("validation_protocol") or ""),
            str(row.get("fold_id") or ""),
            str(source_row.get("scenario_group_id") or ""),
        )
        scenario_predictions[key].append(row)

    rank_records: list[dict[str, Any]] = []
    for key, rows in scenario_predictions.items():
        feature_set_name, model_name, validation_protocol, _fold_id, scenario = key
        unique_row_ids = {str(row.get("row_id") or "") for row in rows}
        if len(unique_row_ids) != expected_scenario_counts.get(scenario, 0):
            continue
        sorted_by_pred = sorted(
            rows,
            key=lambda row: (
                _required_finite_float(row.get("y_pred"), "predicted score"),
                str(row.get("row_id") or ""),
            ),
        )
        sorted_by_true = sorted(
            rows,
            key=lambda row: (
                _required_finite_float(row.get("y_true"), "true score"),
                str(row.get("row_id") or ""),
            ),
        )
        predicted_best = sorted_by_pred[0]
        true_best = sorted_by_true[0]
        predicted_best_id = str(predicted_best.get("row_id") or "")
        true_best_id = str(true_best.get("row_id") or "")
        true_top3_ids = {str(row.get("row_id") or "") for row in sorted_by_true[:3]}
        predicted_source = rows_by_id[predicted_best_id]
        true_source = rows_by_id[true_best_id]
        rank_records.append(
            {
                "feature_set_name": feature_set_name,
                "model_name": model_name,
                "validation_protocol": validation_protocol,
                "best_action_match": predicted_best_id == true_best_id,
                "top3_hit": predicted_best_id in true_top3_ids,
                "true_performance_regret": (
                    _required_finite_float(
                        predicted_source.get(RANKING_TARGET),
                        RANKING_TARGET,
                    )
                    - _required_finite_float(true_source.get(RANKING_TARGET), RANKING_TARGET)
                ),
                "true_rocof_regret": (
                    _required_finite_float(predicted_source.get(ROCOF_TARGET), ROCOF_TARGET)
                    - _required_finite_float(true_source.get(ROCOF_TARGET), ROCOF_TARGET)
                ),
                "true_effort_difference": (
                    _required_finite_float(predicted_source.get(EFFORT_COLUMN), EFFORT_COLUMN)
                    - _required_finite_float(true_source.get(EFFORT_COLUMN), EFFORT_COLUMN)
                ),
            }
        )

    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rank_records:
        grouped[
            (
                str(row.get("feature_set_name") or ""),
                str(row.get("model_name") or ""),
                str(row.get("validation_protocol") or ""),
            )
        ].append(row)

    output_rows: list[dict[str, Any]] = []
    for feature_set in FEATURE_SETS:
        for model_name in MODEL_NAMES:
            for protocol in VALIDATION_PROTOCOLS:
                key = (feature_set.name, model_name, protocol.name)
                group_rows = grouped.get(key, [])
                if not group_rows:
                    output_rows.append(
                        _ordered(
                            {
                                "feature_set_name": feature_set.name,
                                "model_name": model_name,
                                "validation_protocol": protocol.name,
                                "scenario_count": 0,
                                "best_action_match_rate": math.nan,
                                "top3_hit_rate": math.nan,
                                "mean_true_performance_regret": math.nan,
                                "mean_true_rocof_regret": math.nan,
                                "mean_true_effort_difference": math.nan,
                                "notes": (
                                    "No complete held-out scenario action sets; "
                                    "random split usually separates candidates "
                                    "within a scenario."
                                ),
                            },
                            RANK_QUALITY_SUMMARY_COLUMNS,
                        )
                    )
                    continue
                output_rows.append(
                    _ordered(
                        {
                            "feature_set_name": feature_set.name,
                            "model_name": model_name,
                            "validation_protocol": protocol.name,
                            "scenario_count": len(group_rows),
                            "best_action_match_rate": _mean_bool(
                                row.get("best_action_match") for row in group_rows
                            ),
                            "top3_hit_rate": _mean_bool(
                                row.get("top3_hit") for row in group_rows
                            ),
                            "mean_true_performance_regret": _mean(
                                [
                                    _required_finite_float(
                                        row.get("true_performance_regret"),
                                        "true_performance_regret",
                                    )
                                    for row in group_rows
                                ]
                            ),
                            "mean_true_rocof_regret": _mean(
                                [
                                    _required_finite_float(
                                        row.get("true_rocof_regret"),
                                        "true_rocof_regret",
                                    )
                                    for row in group_rows
                                ]
                            ),
                            "mean_true_effort_difference": _mean(
                                [
                                    _required_finite_float(
                                        row.get("true_effort_difference"),
                                        "true_effort_difference",
                                    )
                                    for row in group_rows
                                ]
                            ),
                            "notes": (
                                "Top-3 hit means the predicted best action is "
                                "inside the true top-3 actions by performance_score."
                            ),
                        },
                        RANK_QUALITY_SUMMARY_COLUMNS,
                    )
                )
    return output_rows


def render_key_findings_markdown(
    *,
    training_rows: Sequence[Mapping[str, Any]],
    target_names: Sequence[str],
    metric_summary_rows: Sequence[Mapping[str, Any]],
    rank_quality_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Render Step 5I-B direct-answer findings."""

    prediction_quality = aggregate_prediction_quality(metric_summary_rows)
    rank_quality = aggregate_rank_quality(rank_quality_rows)
    best_prediction = prediction_quality[0] if prediction_quality else {}
    best_rank = rank_quality[0] if rank_quality else {}
    prediction_feature_comparison = compare_feature_sets_for_prediction(
        prediction_quality
    )
    rank_feature_comparison = compare_feature_sets_for_ranking(rank_quality)
    knn_comparison = compare_learned_models_against_knn(prediction_quality, rank_quality)
    hardest_protocol = hardest_validation_protocol(prediction_quality)
    scr_assessment = leave_one_scr_assessment(prediction_quality, rank_quality)
    sparsity_assessment = data_sparsity_assessment(
        training_rows=training_rows,
        prediction_quality=prediction_quality,
        rank_quality=rank_quality,
    )
    step5ic_recommendation = step5ic_feature_set_recommendation(
        prediction_feature_comparison=prediction_feature_comparison,
        rank_feature_comparison=rank_feature_comparison,
    )
    scenario_count = len({row.get("scenario_group_id") for row in training_rows})
    lines = [
        "# Surrogate Model Validation Key Findings",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "This Step 5I-B artifact trains and validates offline learned surrogate regressors on existing Step 5I-A CSV data only. No MATLAB/Simulink simulations were run, no controller behavior was changed, and no gamma-sensitive schedules were generated.",
        "",
        "## Direct Answers",
        "",
        (
            "1. Which surrogate model predicts metrics best? "
            + _prediction_answer(best_prediction)
        ),
        (
            "2. Which model ranks actions best? "
            + _rank_answer(best_rank)
        ),
        (
            "3. Does learned surrogate clearly outperform KNN? "
            + knn_comparison
        ),
        (
            "4. Which validation protocol is hardest? "
            + hardest_protocol
        ),
        (
            "5. Is leave-one-SCR-out too difficult? "
            + scr_assessment
        ),
        (
            "6. Is the data too sparse for reliable surrogate scheduling? "
            + sparsity_assessment
        ),
        (
            "7. Does including normalized effort features materially improve prediction? "
            + prediction_feature_comparison["answer"]
        ),
        (
            "8. Does including normalized effort features materially improve action ranking? "
            + rank_feature_comparison["answer"]
        ),
        (
            "9. Should Step 5I-C use base_features, base_plus_effort_features, or both? "
            + step5ic_recommendation
        ),
        (
            "10. Which model should be used in Step 5I-C? "
            + _step5ic_model_answer(best_prediction, best_rank)
        ),
        (
            "11. What claims are allowed? The results may support an offline "
            "surrogate robustness check over the reduced-order candidate grid, "
            "including whether prediction and action ranking are sensitive to "
            "the chosen feature set."
        ),
        (
            "12. What claims must be avoided? Do not claim advanced AI, RL, "
            "neural control, hardware safety, grid-code compliance, formal "
            "safety guarantees, online adaptation, or surrogate-driven schedule "
            "superiority from this step."
        ),
        "",
        "## Evidence Snapshot",
        "",
        f"- Training rows: {len(training_rows)}.",
        f"- SCR-disturbance scenarios: {scenario_count}.",
        f"- Targets trained: {', '.join(f'`{target}`' for target in target_names)}.",
        f"- Feature sets evaluated: {', '.join(f'`{item.name}`' for item in FEATURE_SETS)}.",
        f"- Material prediction threshold: at least {_format_percent(MATERIAL_RMSE_RELATIVE_THRESHOLD)} lower main-protocol mean RMSE.",
        f"- Material ranking threshold: at least {_format_percent(MATERIAL_RANK_RATE_THRESHOLD)} absolute improvement in main-protocol best-action or top-3 hit rate.",
        "",
        "## Feature-Set Robustness",
        "",
        f"- Prediction comparison: {prediction_feature_comparison['details']}",
        f"- Ranking comparison: {rank_feature_comparison['details']}",
        "",
        "## Boundary",
        "",
        "- Main evidence is leave-one-scenario-out grouped validation.",
        "- Random split is diagnostic only because it can split neighboring candidates from the same scenario across train and test.",
        "- `normalized_control_effort` is action-derived, not target leakage, but it is close to the final conservativeness interpretation and must remain explicit in any downstream claim.",
    ]
    return "\n".join(lines) + "\n"


def render_validation_doc_markdown(
    *,
    source_manifest_rows: Sequence[Mapping[str, Any]],
    target_names: Sequence[str],
    key_findings_markdown: str,
) -> str:
    """Render paper-side Step 5I-B validation documentation."""

    source_lines = [
        f"- `{row.get('source_file')}`: role={row.get('source_role')}, compatible={row.get('compatible')}."
        for row in source_manifest_rows
    ]
    model_lines = [
        f"- `{model_name}`: {estimator_type(model_name)} with {json.dumps(model_hyperparameters(model_name), sort_keys=True)}."
        for model_name in MODEL_NAMES
    ]
    feature_lines = [
        f"- `{feature_set.name}`: {', '.join(f'`{column}`' for column in feature_set.feature_columns)}."
        for feature_set in FEATURE_SETS
    ]
    protocol_lines = [
        f"- `{protocol.name}` using `{protocol.group_column}`. {protocol.notes}"
        for protocol in VALIDATION_PROTOCOLS
    ]
    direct_answers = _extract_direct_answers(key_findings_markdown)
    lines = [
        "# Surrogate Model Validation",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "## Purpose",
        "",
        "Step 5I-B tests whether modest supervised surrogate regressors can predict candidate VSM metrics and rank candidate J/D actions well enough to support a later robustness check. It is not a controller implementation step.",
        "",
        "## Source Tables",
        "",
        *source_lines,
        "",
        "## Models Used",
        "",
        *model_lines,
        "",
        "## Feature-Set Robustness Check",
        "",
        *feature_lines,
        "",
        "The effort-augmented feature set is not treated as target leakage because the normalized effort terms are derived from the candidate action grid. It is nevertheless reported separately because `normalized_control_effort` is close to the later conservativeness interpretation.",
        "",
        "## Validation Protocols",
        "",
        *protocol_lines,
        "",
        "## Target Metrics",
        "",
        *[f"- `{target}`." for target in target_names],
        "",
        "## Prediction Metrics",
        "",
        "- MAE.",
        "- RMSE.",
        "- R2 when target variance makes it meaningful.",
        "- Pearson correlation when both vectors vary.",
        "- Spearman rank correlation when both rank vectors vary.",
        "",
        "## Action-Ranking Metrics",
        "",
        "- Best-action match rate.",
        "- Top-3 hit rate, defined as the predicted best action landing inside the true top-3 actions by `performance_score`.",
        "- True performance regret.",
        "- True RoCoF regret.",
        "- True normalized-effort difference.",
        "",
        "## Leakage Control",
        "",
        "- Dynamic response metrics are targets only, never features.",
        "- Grouped validation prevents the same SCR-disturbance scenario from appearing in both train and test for the main evidence protocol.",
        "- Random split is retained only as a diagnostic because it can share scenario-local candidate-grid structure between train and test.",
        "",
        "## Limitations",
        "",
        "- The dataset has only the existing reduced-order candidate grid.",
        "- The models use fixed simple hyperparameters; no aggressive tuning was used.",
        "- Good random-split performance alone is not evidence of generalization.",
        "- This step does not generate schedules or test closed-loop behavior under surrogate-chosen actions.",
        "",
        "## Key Findings",
        "",
        *direct_answers,
        "",
        "## Recommendation for Step 5I-C",
        "",
        "Use these validation results only to select a bounded surrogate robustness check for gamma-sensitive scheduling. Treat base-feature results as the cleaner evidence path and effort-augmented results as an explicit sensitivity analysis unless the key findings justify using both as co-primary evidence.",
    ]
    return "\n".join(lines) + "\n"


def estimator_type(model_name: str) -> str:
    """Return a stable estimator description."""

    if model_name == "knn_baseline":
        return "Pipeline(StandardScaler,KNeighborsRegressor)"
    if model_name == "random_forest":
        return "RandomForestRegressor"
    if model_name == "extra_trees":
        return "ExtraTreesRegressor"
    if model_name == "gradient_boosting":
        return "MultiOutputRegressor(GradientBoostingRegressor)"
    raise ValueError(f"Unsupported surrogate model: {model_name}")


def model_hyperparameters(model_name: str) -> dict[str, Any]:
    """Return fixed simple hyperparameters for registry output."""

    if model_name == "knn_baseline":
        return {"n_neighbors": 3, "weights": "uniform", "standardize": True}
    if model_name == "random_forest":
        return {
            "n_estimators": 200,
            "min_samples_leaf": 1,
            "random_state": RANDOM_STATE,
        }
    if model_name == "extra_trees":
        return {
            "n_estimators": 200,
            "min_samples_leaf": 1,
            "random_state": RANDOM_STATE,
        }
    if model_name == "gradient_boosting":
        return {
            "n_estimators": 100,
            "learning_rate": 0.05,
            "max_depth": 2,
            "random_state": RANDOM_STATE,
        }
    raise ValueError(f"Unsupported surrogate model: {model_name}")


def aggregate_prediction_quality(
    metric_summary_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate main-protocol core-target prediction quality."""

    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    core_targets = set(CORE_TARGETS)
    for row in metric_summary_rows:
        if row.get("target_name") not in core_targets:
            continue
        grouped[
            (
                str(row.get("feature_set_name") or ""),
                str(row.get("model_name") or ""),
                str(row.get("validation_protocol") or ""),
            )
        ].append(row)
    output: list[dict[str, Any]] = []
    for (feature_set_name, model_name, protocol), rows in grouped.items():
        rmse_values = _finite_values(row.get("RMSE") for row in rows)
        mae_values = _finite_values(row.get("MAE") for row in rows)
        r2_values = _finite_values(row.get("R2") for row in rows)
        spearman_values = _finite_values(row.get("spearman_correlation") for row in rows)
        if not rmse_values:
            continue
        output.append(
            {
                "feature_set_name": feature_set_name,
                "model_name": model_name,
                "validation_protocol": protocol,
                "target_count": len(rmse_values),
                "mean_RMSE": _mean(rmse_values),
                "mean_MAE": _mean(mae_values) if mae_values else math.nan,
                "mean_R2": _mean(r2_values) if r2_values else math.nan,
                "mean_spearman": _mean(spearman_values)
                if spearman_values
                else math.nan,
            }
        )
    return sorted(
        output,
        key=lambda row: (
            row.get("validation_protocol") != MAIN_VALIDATION_PROTOCOL,
            _required_finite_float(row.get("mean_RMSE"), "mean_RMSE"),
            _model_sort_index(str(row.get("model_name") or "")),
            str(row.get("feature_set_name") or ""),
        ),
    )


def aggregate_rank_quality(
    rank_quality_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate rank-quality rows into a sortable list."""

    output: list[dict[str, Any]] = []
    for row in rank_quality_rows:
        scenario_count = int(_required_finite_float(row.get("scenario_count"), "scenario_count"))
        if scenario_count <= 0:
            continue
        output.append(
            {
                "feature_set_name": str(row.get("feature_set_name") or ""),
                "model_name": str(row.get("model_name") or ""),
                "validation_protocol": str(row.get("validation_protocol") or ""),
                "scenario_count": scenario_count,
                "best_action_match_rate": _required_finite_float(
                    row.get("best_action_match_rate"),
                    "best_action_match_rate",
                ),
                "top3_hit_rate": _required_finite_float(
                    row.get("top3_hit_rate"),
                    "top3_hit_rate",
                ),
                "mean_true_performance_regret": _required_finite_float(
                    row.get("mean_true_performance_regret"),
                    "mean_true_performance_regret",
                ),
                "mean_true_rocof_regret": _required_finite_float(
                    row.get("mean_true_rocof_regret"),
                    "mean_true_rocof_regret",
                ),
                "mean_true_effort_difference": _required_finite_float(
                    row.get("mean_true_effort_difference"),
                    "mean_true_effort_difference",
                ),
            }
        )
    return sorted(
        output,
        key=lambda row: (
            row.get("validation_protocol") != MAIN_VALIDATION_PROTOCOL,
            -float(row.get("top3_hit_rate", 0.0)),
            -float(row.get("best_action_match_rate", 0.0)),
            float(row.get("mean_true_performance_regret", math.inf)),
            _model_sort_index(str(row.get("model_name") or "")),
            str(row.get("feature_set_name") or ""),
        ),
    )


def compare_feature_sets_for_prediction(
    prediction_quality: Sequence[Mapping[str, Any]],
) -> dict[str, str]:
    """Compare best main-protocol prediction quality by feature set."""

    best_by_feature = _best_prediction_by_feature_set(prediction_quality)
    base = best_by_feature.get("base_features")
    plus = best_by_feature.get("base_plus_effort_features")
    if base is None or plus is None:
        return {
            "answer": "Insufficient paired feature-set evidence.",
            "details": "One of the configured feature sets has no main-protocol prediction summary.",
        }
    base_rmse = _required_finite_float(base.get("mean_RMSE"), "base mean_RMSE")
    plus_rmse = _required_finite_float(plus.get("mean_RMSE"), "plus mean_RMSE")
    improvement = (base_rmse - plus_rmse) / base_rmse if base_rmse > FLOAT_TOL else 0.0
    material = improvement >= MATERIAL_RMSE_RELATIVE_THRESHOLD
    answer = (
        "Yes; effort features lower the best main-protocol mean RMSE by "
        f"{_format_percent(improvement)}."
        if material
        else "No material prediction gain under the 5% RMSE threshold; "
        f"the best main-protocol mean RMSE changes by {_format_percent(improvement)}."
    )
    details = (
        f"`base_features`: best={base['model_name']}, mean_RMSE={base_rmse:g}; "
        f"`base_plus_effort_features`: best={plus['model_name']}, mean_RMSE={plus_rmse:g}; "
        f"relative_change={_format_percent(improvement)}."
    )
    return {"answer": answer, "details": details}


def compare_feature_sets_for_ranking(
    rank_quality: Sequence[Mapping[str, Any]],
) -> dict[str, str]:
    """Compare best main-protocol ranking quality by feature set."""

    best_by_feature = _best_rank_by_feature_set(rank_quality)
    base = best_by_feature.get("base_features")
    plus = best_by_feature.get("base_plus_effort_features")
    if base is None or plus is None:
        return {
            "answer": "Insufficient paired feature-set evidence.",
            "details": "One of the configured feature sets has no complete-scenario ranking summary.",
        }
    base_top3 = _required_finite_float(base.get("top3_hit_rate"), "base top3")
    plus_top3 = _required_finite_float(plus.get("top3_hit_rate"), "plus top3")
    base_match = _required_finite_float(base.get("best_action_match_rate"), "base match")
    plus_match = _required_finite_float(plus.get("best_action_match_rate"), "plus match")
    top3_delta = plus_top3 - base_top3
    match_delta = plus_match - base_match
    material = (
        top3_delta >= MATERIAL_RANK_RATE_THRESHOLD
        or match_delta >= MATERIAL_RANK_RATE_THRESHOLD
    )
    answer = (
        "Yes; effort features materially improve main-protocol action ranking."
        if material
        else "No material action-ranking gain under the 10 percentage-point hit-rate threshold."
    )
    details = (
        f"`base_features`: best={base['model_name']}, match={base_match:g}, top3={base_top3:g}; "
        f"`base_plus_effort_features`: best={plus['model_name']}, match={plus_match:g}, top3={plus_top3:g}; "
        f"match_delta={match_delta:g}, top3_delta={top3_delta:g}."
    )
    return {"answer": answer, "details": details}


def compare_learned_models_against_knn(
    prediction_quality: Sequence[Mapping[str, Any]],
    rank_quality: Sequence[Mapping[str, Any]],
) -> str:
    """Compare non-KNN models with KNN under the main protocol."""

    main_prediction = [
        row
        for row in prediction_quality
        if row.get("validation_protocol") == MAIN_VALIDATION_PROTOCOL
    ]
    knn_rows = [row for row in main_prediction if row.get("model_name") == "knn_baseline"]
    learned_rows = [
        row for row in main_prediction if row.get("model_name") != "knn_baseline"
    ]
    if not knn_rows or not learned_rows:
        return "Insufficient evidence because KNN or learned-model summaries are missing."
    best_knn = min(knn_rows, key=lambda row: _required_finite_float(row.get("mean_RMSE"), "RMSE"))
    best_learned = min(
        learned_rows,
        key=lambda row: _required_finite_float(row.get("mean_RMSE"), "RMSE"),
    )
    knn_rmse = _required_finite_float(best_knn.get("mean_RMSE"), "KNN RMSE")
    learned_rmse = _required_finite_float(best_learned.get("mean_RMSE"), "learned RMSE")
    improvement = (knn_rmse - learned_rmse) / knn_rmse if knn_rmse > FLOAT_TOL else 0.0

    main_rank = [
        row
        for row in rank_quality
        if row.get("validation_protocol") == MAIN_VALIDATION_PROTOCOL
    ]
    best_knn_rank = _best_rank_for_model(main_rank, "knn_baseline")
    best_learned_rank = _best_rank_excluding_model(main_rank, "knn_baseline")
    rank_text = ""
    if best_knn_rank is not None and best_learned_rank is not None:
        rank_text = (
            f" KNN best top3={_format_float(best_knn_rank.get('top3_hit_rate'))}; "
            f"best learned top3={_format_float(best_learned_rank.get('top3_hit_rate'))}."
        )
    if improvement >= MATERIAL_RMSE_RELATIVE_THRESHOLD:
        return (
            "Yes for metric prediction under the main protocol: best learned "
            f"model `{best_learned['model_name']}` with `{best_learned['feature_set_name']}` "
            f"has mean_RMSE={learned_rmse:g} versus KNN mean_RMSE={knn_rmse:g} "
            f"({_format_percent(improvement)} lower).{rank_text}"
        )
    return (
        "No clear prediction advantage under the 5% RMSE threshold: best learned "
        f"mean_RMSE={learned_rmse:g}, best KNN mean_RMSE={knn_rmse:g}, "
        f"relative improvement={_format_percent(improvement)}.{rank_text}"
    )


def hardest_validation_protocol(
    prediction_quality: Sequence[Mapping[str, Any]],
) -> str:
    """Return the hardest protocol by best achievable mean RMSE."""

    best_by_protocol: dict[str, Mapping[str, Any]] = {}
    for row in prediction_quality:
        protocol = str(row.get("validation_protocol") or "")
        current = best_by_protocol.get(protocol)
        if current is None or _required_finite_float(row.get("mean_RMSE"), "RMSE") < _required_finite_float(current.get("mean_RMSE"), "RMSE"):
            best_by_protocol[protocol] = row
    if not best_by_protocol:
        return "Insufficient prediction summaries."
    hardest = max(
        best_by_protocol.values(),
        key=lambda row: _required_finite_float(row.get("mean_RMSE"), "RMSE"),
    )
    return (
        f"`{hardest['validation_protocol']}` by best achievable core-target "
        f"mean_RMSE={_format_float(hardest.get('mean_RMSE'))} "
        f"using `{hardest['model_name']}` with `{hardest['feature_set_name']}`."
    )


def leave_one_scr_assessment(
    prediction_quality: Sequence[Mapping[str, Any]],
    rank_quality: Sequence[Mapping[str, Any]],
) -> str:
    """Assess whether leave-one-SCR-out is too hard for scheduling claims."""

    scr_prediction = [
        row
        for row in prediction_quality
        if row.get("validation_protocol") == LEAVE_ONE_SCR_OUT
    ]
    scr_rank = [
        row for row in rank_quality if row.get("validation_protocol") == LEAVE_ONE_SCR_OUT
    ]
    if not scr_prediction:
        return "Insufficient leave-one-SCR prediction evidence."
    best_prediction = min(
        scr_prediction,
        key=lambda row: _required_finite_float(row.get("mean_RMSE"), "RMSE"),
    )
    best_rank = _best_rank_overall(scr_rank)
    if best_rank is None:
        return (
            "Prediction summaries exist, but complete-scenario ranking evidence "
            "is unavailable for leave-one-SCR-out."
        )
    top3 = _required_finite_float(best_rank.get("top3_hit_rate"), "top3_hit_rate")
    match = _required_finite_float(
        best_rank.get("best_action_match_rate"),
        "best_action_match_rate",
    )
    verdict = (
        "Yes, it is too difficult for strong surrogate-scheduling claims"
        if top3 < 0.5
        else "Not too difficult as a stress test, but still not enough alone for deployment claims"
    )
    return (
        f"{verdict}: best leave-one-SCR mean_RMSE="
        f"{_format_float(best_prediction.get('mean_RMSE'))}, match={match:g}, top3={top3:g}."
    )


def data_sparsity_assessment(
    *,
    training_rows: Sequence[Mapping[str, Any]],
    prediction_quality: Sequence[Mapping[str, Any]],
    rank_quality: Sequence[Mapping[str, Any]],
) -> str:
    """Assess sparse-data risk for surrogate-driven scheduling."""

    scenario_count = len({row.get("scenario_group_id") for row in training_rows})
    main_rank = [
        row
        for row in rank_quality
        if row.get("validation_protocol") == MAIN_VALIDATION_PROTOCOL
    ]
    best_rank = _best_rank_overall(main_rank)
    if best_rank is None:
        return (
            f"Yes; only {len(training_rows)} rows across {scenario_count} scenarios "
            "and no complete main-protocol ranking evidence."
        )
    top3 = _required_finite_float(best_rank.get("top3_hit_rate"), "top3_hit_rate")
    if scenario_count < 20 or top3 < 0.75:
        return (
            f"Yes for reliable scheduling claims: {len(training_rows)} rows across "
            f"{scenario_count} scenarios is sparse. Best main-protocol top3="
            f"{top3:g} is useful ranking evidence, but it does not remove the "
            "small-scenario-count risk."
        )
    return (
        f"Borderline rather than proven sufficient: {len(training_rows)} rows across "
        f"{scenario_count} scenarios and best main-protocol top3={top3:g}."
    )


def step5ic_feature_set_recommendation(
    *,
    prediction_feature_comparison: Mapping[str, str],
    rank_feature_comparison: Mapping[str, str],
) -> str:
    """Recommend feature-set handling for Step 5I-C."""

    prediction_answer = prediction_feature_comparison.get("answer", "")
    rank_answer = rank_feature_comparison.get("answer", "")
    if prediction_answer.startswith("Yes") or rank_answer.startswith("Yes"):
        return (
            "Use both. Treat `base_features` as the cleaner non-effort primary "
            "check and `base_plus_effort_features` as an effort-aware sensitivity, "
            "because effort features materially change at least one validation axis."
        )
    return (
        "Use `base_features` as the primary evidence path and keep "
        "`base_plus_effort_features` as a reported robustness sensitivity. Do not "
        "make Step 5I-C depend only on effort-augmented inputs."
    )


def r2_score(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Return R2 or NaN when target variance is not meaningful."""

    pairs = _finite_pairs(y_true, y_pred)
    if len(pairs) < 2:
        return math.nan
    true_values = [left for left, _right in pairs]
    pred_values = [right for _left, right in pairs]
    mean_true = _mean(true_values)
    ss_tot = sum((value - mean_true) ** 2 for value in true_values)
    if ss_tot <= FLOAT_TOL:
        return math.nan
    ss_res = sum((actual - pred) ** 2 for actual, pred in zip(true_values, pred_values))
    return 1.0 - ss_res / ss_tot


def paired_correlation(
    left_values: Sequence[float],
    right_values: Sequence[float],
) -> float:
    """Return Pearson correlation or NaN when correlation is not meaningful."""

    pairs = _finite_pairs(left_values, right_values)
    if len(pairs) < 2:
        return math.nan
    xs = [left for left, _right in pairs]
    ys = [right for _left, right in pairs]
    x_mean = _mean(xs)
    y_mean = _mean(ys)
    x_var = sum((value - x_mean) ** 2 for value in xs)
    y_var = sum((value - y_mean) ** 2 for value in ys)
    if x_var <= FLOAT_TOL or y_var <= FLOAT_TOL:
        return math.nan
    cov = sum((left - x_mean) * (right - y_mean) for left, right in pairs)
    return cov / math.sqrt(x_var * y_var)


def spearman_correlation(
    left_values: Sequence[float],
    right_values: Sequence[float],
) -> float:
    """Return Spearman rank correlation or NaN when not meaningful."""

    pairs = _finite_pairs(left_values, right_values)
    if len(pairs) < 2:
        return math.nan
    left_ranks = average_ranks([left for left, _right in pairs])
    right_ranks = average_ranks([right for _left, right in pairs])
    return paired_correlation(left_ranks, right_ranks)


def average_ranks(values: Sequence[float]) -> list[float]:
    """Return 1-based average ranks with tie handling."""

    indexed = sorted(enumerate(values), key=lambda item: (item[1], item[0]))
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and math.isclose(
            indexed[j][1],
            indexed[i][1],
            rel_tol=0.0,
            abs_tol=FLOAT_TOL,
        ):
            j += 1
        average_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            original_index = indexed[k][0]
            ranks[original_index] = average_rank
        i = j
    return ranks


def _manifest_row(
    *,
    path: Path | str,
    role: str,
    row_count: int,
    columns: Sequence[str],
    required: set[str],
    notes: str,
) -> dict[str, Any]:
    missing = [column for column in required if column not in columns]
    return {
        "source_file": _display_path(path),
        "source_role": role,
        "row_count": row_count,
        "columns_found": "|".join(columns),
        "missing_columns": "|".join(sorted(missing)),
        "compatible": len(missing) == 0 and row_count > 0,
        "notes": notes,
    }


def _prediction_answer(best_prediction: Mapping[str, Any]) -> str:
    if not best_prediction:
        return "Insufficient prediction evidence."
    return (
        f"`{best_prediction['model_name']}` with `{best_prediction['feature_set_name']}` "
        f"has the lowest main-protocol core-target mean_RMSE="
        f"{_format_float(best_prediction.get('mean_RMSE'))}."
    )


def _rank_answer(best_rank: Mapping[str, Any]) -> str:
    if not best_rank:
        return "Insufficient complete-scenario ranking evidence."
    return (
        f"`{best_rank['model_name']}` with `{best_rank['feature_set_name']}` "
        f"has the best main-protocol ranking profile: match="
        f"{_format_float(best_rank.get('best_action_match_rate'))}, top3="
        f"{_format_float(best_rank.get('top3_hit_rate'))}, mean performance regret="
        f"{_format_float(best_rank.get('mean_true_performance_regret'))}."
    )


def _step5ic_model_answer(
    best_prediction: Mapping[str, Any],
    best_rank: Mapping[str, Any],
) -> str:
    if not best_prediction and not best_rank:
        return "No model should be promoted; evidence is insufficient."
    if best_rank:
        return (
            f"Use `{best_rank['model_name']}` as the first candidate for "
            "ranking-sensitive Step 5I-C checks, while reporting prediction "
            f"quality for `{best_prediction.get('model_name', 'unavailable')}`."
        )
    return (
        f"Use `{best_prediction['model_name']}` only for metric-prediction "
        "robustness; ranking evidence is insufficient."
    )


def _best_prediction_by_feature_set(
    prediction_quality: Sequence[Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    output: dict[str, Mapping[str, Any]] = {}
    for row in prediction_quality:
        if row.get("validation_protocol") != MAIN_VALIDATION_PROTOCOL:
            continue
        feature_set = str(row.get("feature_set_name") or "")
        current = output.get(feature_set)
        if current is None or _required_finite_float(row.get("mean_RMSE"), "RMSE") < _required_finite_float(current.get("mean_RMSE"), "RMSE"):
            output[feature_set] = row
    return output


def _best_rank_by_feature_set(
    rank_quality: Sequence[Mapping[str, Any]],
) -> dict[str, Mapping[str, Any]]:
    output: dict[str, Mapping[str, Any]] = {}
    for row in rank_quality:
        if row.get("validation_protocol") != MAIN_VALIDATION_PROTOCOL:
            continue
        feature_set = str(row.get("feature_set_name") or "")
        current = output.get(feature_set)
        if current is None or _rank_sort_tuple(row) < _rank_sort_tuple(current):
            output[feature_set] = row
    return output


def _best_rank_for_model(
    rank_quality: Sequence[Mapping[str, Any]],
    model_name: str,
) -> Mapping[str, Any] | None:
    rows = [row for row in rank_quality if row.get("model_name") == model_name]
    return _best_rank_overall(rows)


def _best_rank_excluding_model(
    rank_quality: Sequence[Mapping[str, Any]],
    model_name: str,
) -> Mapping[str, Any] | None:
    rows = [row for row in rank_quality if row.get("model_name") != model_name]
    return _best_rank_overall(rows)


def _best_rank_overall(
    rank_quality: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    if not rank_quality:
        return None
    return min(rank_quality, key=_rank_sort_tuple)


def _rank_sort_tuple(row: Mapping[str, Any]) -> tuple[float, float, float, int, str]:
    return (
        -_required_finite_float(row.get("top3_hit_rate"), "top3_hit_rate"),
        -_required_finite_float(
            row.get("best_action_match_rate"),
            "best_action_match_rate",
        ),
        _required_finite_float(
            row.get("mean_true_performance_regret"),
            "mean_true_performance_regret",
        ),
        _model_sort_index(str(row.get("model_name") or "")),
        str(row.get("feature_set_name") or ""),
    )


def _metric_summary_sort_key(
    key: tuple[str, str, str, str],
) -> tuple[int, int, int, int]:
    feature_set_name, model_name, validation_protocol, target_name = key
    return (
        _feature_set_sort_index(feature_set_name),
        _model_sort_index(model_name),
        _protocol_sort_index(validation_protocol),
        _target_sort_index(target_name),
    )


def _feature_set_sort_index(name: str) -> int:
    names = [feature_set.name for feature_set in FEATURE_SETS]
    return names.index(name) if name in names else len(names)


def _model_sort_index(name: str) -> int:
    return MODEL_NAMES.index(name) if name in MODEL_NAMES else len(MODEL_NAMES)


def _protocol_sort_index(name: str) -> int:
    names = [protocol.name for protocol in VALIDATION_PROTOCOLS]
    return names.index(name) if name in names else len(names)


def _target_sort_index(name: str) -> int:
    return TARGET_COLUMN_ORDER.index(name) if name in TARGET_COLUMN_ORDER else len(TARGET_COLUMN_ORDER)


def _ensure_2d_targets(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2:
        raise ValueError(f"Targets must be one- or two-dimensional; got {array.shape}.")
    return array


def _finite_pairs(
    left_values: Sequence[float],
    right_values: Sequence[float],
) -> list[tuple[float, float]]:
    pairs: list[tuple[float, float]] = []
    for left, right in zip(left_values, right_values):
        left_value = _optional_float(left)
        right_value = _optional_float(right)
        if (
            left_value is not None
            and right_value is not None
            and math.isfinite(left_value)
            and math.isfinite(right_value)
        ):
            pairs.append((left_value, right_value))
    return pairs


def _finite_values(values: Sequence[Any]) -> list[float]:
    output: list[float] = []
    for value in values:
        parsed = _optional_float(value)
        if parsed is not None and math.isfinite(parsed):
            output.append(parsed)
    return output


def _mean(values: Sequence[float]) -> float:
    if not values:
        return math.nan
    return sum(values) / len(values)


def _mean_bool(values: Sequence[Any]) -> float:
    value_list = list(values)
    if not value_list:
        return math.nan
    return sum(1 for value in value_list if bool(value)) / len(value_list)


def _required_finite_float(value: Any, name: str) -> float:
    parsed = _optional_float(value)
    if parsed is None or not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite numeric; got {value!r}.")
    return parsed


def _optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        text = str(value).strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
    if math.isnan(number):
        return None
    return number


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _ordered(row: Mapping[str, Any], columns: Sequence[str]) -> dict[str, Any]:
    return {column: row.get(column, "") for column in columns}


def _display_path(path: Path | str) -> str:
    path_obj = Path(path)
    try:
        return path_obj.resolve().relative_to(REPO_DIR.resolve()).as_posix()
    except ValueError:
        return path_obj.as_posix()


def _format_float(value: Any) -> str:
    parsed = _optional_float(value)
    if parsed is None:
        return "n/a"
    return f"{parsed:g}"


def _format_percent(value: float) -> str:
    return f"{100.0 * value:g}%"


def _extract_direct_answers(markdown: str) -> list[str]:
    lines = markdown.splitlines()
    output: list[str] = []
    in_direct_answers = False
    for line in lines:
        if line == "## Direct Answers":
            in_direct_answers = True
            continue
        if in_direct_answers and line.startswith("## "):
            break
        if in_direct_answers:
            output.append(line)
    return output


__all__ = [
    "BASE_FEATURES",
    "BASE_PLUS_EFFORT_FEATURES",
    "CORE_TARGETS",
    "DEFAULT_DOC_MD",
    "DEFAULT_GROUP_VALIDATION_SUMMARY_CSV",
    "DEFAULT_KEY_FINDINGS_MD",
    "DEFAULT_METRIC_ERROR_SUMMARY_CSV",
    "DEFAULT_MODEL_REGISTRY_CSV",
    "DEFAULT_PREDICTION_RESULTS_CSV",
    "DEFAULT_RANK_QUALITY_SUMMARY_CSV",
    "DEFAULT_SOURCE_MANIFEST_CSV",
    "FEATURE_SETS",
    "LEAVE_ONE_DISTURBANCE_OUT",
    "LEAVE_ONE_SCENARIO_OUT",
    "LEAVE_ONE_SCR_OUT",
    "MODEL_NAMES",
    "RANDOM_SPLIT",
    "RANKING_TARGET",
    "SurrogateModelValidationConfig",
    "SurrogateModelValidationResult",
    "ValidationFold",
    "ValidationProtocol",
    "aggregate_prediction_quality",
    "aggregate_rank_quality",
    "average_ranks",
    "build_group_validation_folds",
    "build_model_registry_rows",
    "create_surrogate_estimator",
    "fit_surrogate_estimator",
    "paired_correlation",
    "predict_surrogate_estimator",
    "r2_score",
    "recommended_target_names",
    "render_key_findings_markdown",
    "run_surrogate_model_validation",
    "spearman_correlation",
    "summarize_prediction_errors",
    "summarize_rank_quality",
]
