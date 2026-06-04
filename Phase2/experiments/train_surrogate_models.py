#!/usr/bin/env python3
"""Train and validate Step 5I-B learned surrogate models.

This script reads existing Step 5I-A CSV artifacts only. It does not run
MATLAB/Simulink, modify controller behavior, or generate gamma-sensitive
schedules.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.surrogate_dataset import (  # noqa: E402
    DEFAULT_FEATURE_SCHEMA_CSV,
    DEFAULT_TARGET_SCHEMA_CSV,
    DEFAULT_TRAINING_DATASET_CSV,
    DEFAULT_VALIDATION_GROUPS_CSV,
)
from vsm_sim.surrogate_models import (  # noqa: E402
    DEFAULT_DOC_MD,
    DEFAULT_GROUP_VALIDATION_SUMMARY_CSV,
    DEFAULT_KEY_FINDINGS_MD,
    DEFAULT_METRIC_ERROR_SUMMARY_CSV,
    DEFAULT_MODEL_REGISTRY_CSV,
    DEFAULT_PREDICTION_RESULTS_CSV,
    DEFAULT_RANK_QUALITY_SUMMARY_CSV,
    DEFAULT_SOURCE_MANIFEST_CSV,
    FEATURE_SETS,
    MODEL_NAMES,
    SurrogateModelValidationConfig,
    aggregate_prediction_quality,
    aggregate_rank_quality,
    run_surrogate_model_validation,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train and validate Step 5I-B learned surrogate regressors on "
            "existing Step 5I-A CSV data."
        ),
    )
    parser.add_argument(
        "--training-dataset-csv",
        type=Path,
        default=DEFAULT_TRAINING_DATASET_CSV,
        help="Input Step 5I-A surrogate training dataset CSV.",
    )
    parser.add_argument(
        "--feature-schema-csv",
        type=Path,
        default=DEFAULT_FEATURE_SCHEMA_CSV,
        help="Input Step 5I-A feature schema CSV.",
    )
    parser.add_argument(
        "--target-schema-csv",
        type=Path,
        default=DEFAULT_TARGET_SCHEMA_CSV,
        help="Input Step 5I-A target schema CSV.",
    )
    parser.add_argument(
        "--validation-groups-csv",
        type=Path,
        default=DEFAULT_VALIDATION_GROUPS_CSV,
        help="Input Step 5I-A validation groups CSV.",
    )
    parser.add_argument(
        "--source-manifest-csv",
        type=Path,
        default=DEFAULT_SOURCE_MANIFEST_CSV,
        help="Output source manifest CSV.",
    )
    parser.add_argument(
        "--model-registry-csv",
        type=Path,
        default=DEFAULT_MODEL_REGISTRY_CSV,
        help="Output surrogate model registry CSV.",
    )
    parser.add_argument(
        "--prediction-results-csv",
        type=Path,
        default=DEFAULT_PREDICTION_RESULTS_CSV,
        help="Output per-target prediction results CSV.",
    )
    parser.add_argument(
        "--metric-error-summary-csv",
        type=Path,
        default=DEFAULT_METRIC_ERROR_SUMMARY_CSV,
        help="Output target-level metric error summary CSV.",
    )
    parser.add_argument(
        "--group-validation-summary-csv",
        type=Path,
        default=DEFAULT_GROUP_VALIDATION_SUMMARY_CSV,
        help="Output grouped validation fold summary CSV.",
    )
    parser.add_argument(
        "--rank-quality-summary-csv",
        type=Path,
        default=DEFAULT_RANK_QUALITY_SUMMARY_CSV,
        help="Output action-ranking quality summary CSV.",
    )
    parser.add_argument(
        "--key-findings-md",
        type=Path,
        default=DEFAULT_KEY_FINDINGS_MD,
        help="Output Step 5I-B key findings Markdown.",
    )
    parser.add_argument(
        "--validation-doc-md",
        type=Path,
        default=DEFAULT_DOC_MD,
        help="Output paper-side validation documentation Markdown.",
    )
    parser.add_argument(
        "--allow-overwrite-result-files",
        action="store_true",
        help="Allow overwriting configured Step 5I-B output files.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = SurrogateModelValidationConfig(
        training_dataset_csv=args.training_dataset_csv,
        feature_schema_csv=args.feature_schema_csv,
        target_schema_csv=args.target_schema_csv,
        validation_groups_csv=args.validation_groups_csv,
        source_manifest_csv=args.source_manifest_csv,
        model_registry_csv=args.model_registry_csv,
        prediction_results_csv=args.prediction_results_csv,
        metric_error_summary_csv=args.metric_error_summary_csv,
        group_validation_summary_csv=args.group_validation_summary_csv,
        rank_quality_summary_csv=args.rank_quality_summary_csv,
        key_findings_md=args.key_findings_md,
        validation_doc_md=args.validation_doc_md,
        allow_overwrite_result_files=args.allow_overwrite_result_files,
    )

    try:
        result = run_surrogate_model_validation(config)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"Surrogate model validation failed: {exc}", file=sys.stderr)
        return 1

    prediction_quality = aggregate_prediction_quality(
        result.metric_error_summary_rows
    )
    rank_quality = aggregate_rank_quality(result.rank_quality_summary_rows)
    best_prediction = prediction_quality[0] if prediction_quality else {}
    best_rank = rank_quality[0] if rank_quality else {}

    print(f"Feature sets evaluated: {[item.name for item in FEATURE_SETS]}")
    print(f"Models evaluated: {list(MODEL_NAMES)}")
    print(f"Registry rows: {len(result.model_registry_rows)}")
    print(f"Prediction rows: {len(result.prediction_result_rows)}")
    print(f"Metric summary rows: {len(result.metric_error_summary_rows)}")
    print(f"Rank summary rows: {len(result.rank_quality_summary_rows)}")
    if best_prediction:
        print(
            "Best prediction: "
            f"{best_prediction['model_name']} / "
            f"{best_prediction['feature_set_name']} "
            f"mean_RMSE={best_prediction['mean_RMSE']:.6g}"
        )
    if best_rank:
        print(
            "Best ranking: "
            f"{best_rank['model_name']} / {best_rank['feature_set_name']} "
            f"top3={best_rank['top3_hit_rate']:.6g}"
        )
    print(f"Source manifest CSV: {args.source_manifest_csv}")
    print(f"Model registry CSV: {args.model_registry_csv}")
    print(f"Prediction results CSV: {args.prediction_results_csv}")
    print(f"Metric error summary CSV: {args.metric_error_summary_csv}")
    print(f"Group validation summary CSV: {args.group_validation_summary_csv}")
    print(f"Rank quality summary CSV: {args.rank_quality_summary_csv}")
    print(f"Key findings MD: {args.key_findings_md}")
    print(f"Validation documentation MD: {args.validation_doc_md}")
    print("MATLAB/Simulink simulations run: 0")
    print("Gamma-sensitive schedules generated: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
