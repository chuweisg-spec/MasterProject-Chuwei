#!/usr/bin/env python3
"""Evaluate Step 5I-C surrogate-driven gamma-sensitive scheduling.

This script trains grouped surrogate models on existing Step 5I-A data, uses
predicted candidate metrics for offline gamma-sensitive selection, and evaluates
selected actions with existing true sweep metrics only. It does not run MATLAB
or Simulink.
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
from vsm_sim.surrogate_gamma_scheduling import (  # noqa: E402
    DEFAULT_ACTION_SENSITIVITY_SUMMARY_CSV,
    DEFAULT_COMPARISON_WITH_LOOKUP_CSV,
    DEFAULT_DOC_MD,
    DEFAULT_EVALUATED_RESULTS_CSV,
    DEFAULT_GAMMA_SENSITIVE_SCHEDULES_CSV,
    DEFAULT_GAMMA_TRADEOFF_EVALUATED_RESULTS_CSV,
    DEFAULT_KEY_FINDINGS_MD,
    DEFAULT_MODEL_CONFIG_MANIFEST_CSV,
    DEFAULT_MODEL_CONFIGS,
    DEFAULT_PHYSICAL_PROXY_SUMMARY_CSV,
    DEFAULT_PHYSICAL_PROXY_TRADEOFF_SUPPORT_MATRIX_CSV,
    DEFAULT_PREDICTED_CANDIDATE_METRICS_CSV,
    DEFAULT_SCHEDULES_CSV,
    DEFAULT_SOURCE_MANIFEST_CSV,
    DEFAULT_SURROGATE_METRIC_ERROR_SUMMARY_CSV,
    DEFAULT_SURROGATE_MODEL_REGISTRY_CSV,
    DEFAULT_SURROGATE_MODEL_VALIDATION_KEY_FINDINGS_MD,
    DEFAULT_SURROGATE_RANK_QUALITY_SUMMARY_CSV,
    DEFAULT_TRADEOFF_SUMMARY_BY_MODEL_GAMMA_CSV,
    DEFAULT_TRADEOFF_SUMMARY_BY_MODEL_SELECTOR_GAMMA_CSV,
    DEFAULT_VALIDATION_PROTOCOLS,
    SurrogateGammaSchedulingConfig,
    run_surrogate_gamma_scheduling,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Step 5I-C surrogate-driven gamma-sensitive scheduling "
            "robustness using existing result files only."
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
        "--surrogate-model-registry-csv",
        type=Path,
        default=DEFAULT_SURROGATE_MODEL_REGISTRY_CSV,
        help="Input Step 5I-B surrogate model registry CSV.",
    )
    parser.add_argument(
        "--surrogate-model-validation-key-findings-md",
        type=Path,
        default=DEFAULT_SURROGATE_MODEL_VALIDATION_KEY_FINDINGS_MD,
        help="Input Step 5I-B model validation key findings Markdown.",
    )
    parser.add_argument(
        "--surrogate-metric-error-summary-csv",
        type=Path,
        default=DEFAULT_SURROGATE_METRIC_ERROR_SUMMARY_CSV,
        help="Input Step 5I-B metric error summary CSV.",
    )
    parser.add_argument(
        "--surrogate-rank-quality-summary-csv",
        type=Path,
        default=DEFAULT_SURROGATE_RANK_QUALITY_SUMMARY_CSV,
        help="Input Step 5I-B rank quality summary CSV.",
    )
    parser.add_argument(
        "--gamma-sensitive-schedules-csv",
        type=Path,
        default=DEFAULT_GAMMA_SENSITIVE_SCHEDULES_CSV,
        help="Input Step 5C lookup gamma-sensitive schedules CSV.",
    )
    parser.add_argument(
        "--gamma-tradeoff-evaluated-results-csv",
        type=Path,
        default=DEFAULT_GAMMA_TRADEOFF_EVALUATED_RESULTS_CSV,
        help="Input Step 5D evaluated lookup results CSV.",
    )
    parser.add_argument(
        "--physical-proxy-tradeoff-support-matrix-csv",
        type=Path,
        default=DEFAULT_PHYSICAL_PROXY_TRADEOFF_SUPPORT_MATRIX_CSV,
        help="Input Step 5H physical proxy support matrix CSV.",
    )
    parser.add_argument(
        "--source-manifest-csv",
        type=Path,
        default=DEFAULT_SOURCE_MANIFEST_CSV,
        help="Output source manifest CSV.",
    )
    parser.add_argument(
        "--model-config-manifest-csv",
        type=Path,
        default=DEFAULT_MODEL_CONFIG_MANIFEST_CSV,
        help="Output model configuration manifest CSV.",
    )
    parser.add_argument(
        "--predicted-candidate-metrics-csv",
        type=Path,
        default=DEFAULT_PREDICTED_CANDIDATE_METRICS_CSV,
        help="Output predicted candidate metrics CSV.",
    )
    parser.add_argument(
        "--schedules-csv",
        type=Path,
        default=DEFAULT_SCHEDULES_CSV,
        help="Output surrogate gamma schedules CSV.",
    )
    parser.add_argument(
        "--evaluated-results-csv",
        type=Path,
        default=DEFAULT_EVALUATED_RESULTS_CSV,
        help="Output true-metric evaluated results CSV.",
    )
    parser.add_argument(
        "--action-sensitivity-summary-csv",
        type=Path,
        default=DEFAULT_ACTION_SENSITIVITY_SUMMARY_CSV,
        help="Output action sensitivity summary CSV.",
    )
    parser.add_argument(
        "--tradeoff-summary-by-model-gamma-csv",
        type=Path,
        default=DEFAULT_TRADEOFF_SUMMARY_BY_MODEL_GAMMA_CSV,
        help="Output trade-off summary by model and gamma CSV.",
    )
    parser.add_argument(
        "--tradeoff-summary-by-model-selector-gamma-csv",
        type=Path,
        default=DEFAULT_TRADEOFF_SUMMARY_BY_MODEL_SELECTOR_GAMMA_CSV,
        help="Output trade-off summary by model, selector, and gamma CSV.",
    )
    parser.add_argument(
        "--comparison-with-lookup-csv",
        type=Path,
        default=DEFAULT_COMPARISON_WITH_LOOKUP_CSV,
        help="Output lookup comparison summary CSV.",
    )
    parser.add_argument(
        "--physical-proxy-summary-csv",
        type=Path,
        default=DEFAULT_PHYSICAL_PROXY_SUMMARY_CSV,
        help="Output physical proxy summary CSV.",
    )
    parser.add_argument(
        "--key-findings-md",
        type=Path,
        default=DEFAULT_KEY_FINDINGS_MD,
        help="Output Step 5I-C key findings Markdown.",
    )
    parser.add_argument(
        "--robustness-doc-md",
        type=Path,
        default=DEFAULT_DOC_MD,
        help="Output paper-side robustness documentation Markdown.",
    )
    parser.add_argument(
        "--allow-overwrite-result-files",
        action="store_true",
        help="Allow overwriting configured Step 5I-C result/doc files.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = SurrogateGammaSchedulingConfig(
        training_dataset_csv=args.training_dataset_csv,
        feature_schema_csv=args.feature_schema_csv,
        target_schema_csv=args.target_schema_csv,
        validation_groups_csv=args.validation_groups_csv,
        surrogate_model_registry_csv=args.surrogate_model_registry_csv,
        surrogate_model_validation_key_findings_md=(
            args.surrogate_model_validation_key_findings_md
        ),
        surrogate_metric_error_summary_csv=args.surrogate_metric_error_summary_csv,
        surrogate_rank_quality_summary_csv=args.surrogate_rank_quality_summary_csv,
        gamma_sensitive_schedules_csv=args.gamma_sensitive_schedules_csv,
        gamma_tradeoff_evaluated_results_csv=(
            args.gamma_tradeoff_evaluated_results_csv
        ),
        physical_proxy_tradeoff_support_matrix_csv=(
            args.physical_proxy_tradeoff_support_matrix_csv
        ),
        source_manifest_csv=args.source_manifest_csv,
        model_config_manifest_csv=args.model_config_manifest_csv,
        predicted_candidate_metrics_csv=args.predicted_candidate_metrics_csv,
        schedules_csv=args.schedules_csv,
        evaluated_results_csv=args.evaluated_results_csv,
        action_sensitivity_summary_csv=args.action_sensitivity_summary_csv,
        tradeoff_summary_by_model_gamma_csv=(
            args.tradeoff_summary_by_model_gamma_csv
        ),
        tradeoff_summary_by_model_selector_gamma_csv=(
            args.tradeoff_summary_by_model_selector_gamma_csv
        ),
        comparison_with_lookup_csv=args.comparison_with_lookup_csv,
        physical_proxy_summary_csv=args.physical_proxy_summary_csv,
        key_findings_md=args.key_findings_md,
        robustness_doc_md=args.robustness_doc_md,
        allow_overwrite_result_files=args.allow_overwrite_result_files,
    )

    try:
        result = run_surrogate_gamma_scheduling(config)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"Surrogate gamma scheduling failed: {exc}", file=sys.stderr)
        return 1

    print(
        "Model configs used: "
        f"{[item.model_config_id for item in DEFAULT_MODEL_CONFIGS]}"
    )
    print(
        "Validation protocols used: "
        f"{[item.name for item in DEFAULT_VALIDATION_PROTOCOLS]}"
    )
    print(f"Predicted candidate rows: {len(result.predicted_candidate_metric_rows)}")
    print(f"Surrogate schedule rows: {len(result.schedule_rows)}")
    print(f"True-metric evaluated rows: {len(result.evaluated_result_rows)}")
    print(f"Lookup comparison rows: {len(result.comparison_with_lookup_rows)}")
    print(f"Source manifest CSV: {args.source_manifest_csv}")
    print(f"Model config manifest CSV: {args.model_config_manifest_csv}")
    print(
        "Predicted candidate metrics CSV: "
        f"{args.predicted_candidate_metrics_csv}"
    )
    print(f"Schedules CSV: {args.schedules_csv}")
    print(f"Evaluated results CSV: {args.evaluated_results_csv}")
    print(f"Action sensitivity CSV: {args.action_sensitivity_summary_csv}")
    print(
        "Tradeoff summary by model/gamma CSV: "
        f"{args.tradeoff_summary_by_model_gamma_csv}"
    )
    print(
        "Tradeoff summary by model/selector/gamma CSV: "
        f"{args.tradeoff_summary_by_model_selector_gamma_csv}"
    )
    print(f"Comparison with lookup CSV: {args.comparison_with_lookup_csv}")
    print(f"Physical proxy summary CSV: {args.physical_proxy_summary_csv}")
    print(f"Key findings MD: {args.key_findings_md}")
    print(f"Robustness documentation MD: {args.robustness_doc_md}")
    print("Selection used surrogate predictions only: yes")
    print("Evaluation used true sweep metrics only: yes")
    print("Random split used for scheduling: no")
    print("MATLAB/Simulink simulations run: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
