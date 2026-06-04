#!/usr/bin/env python3
"""Prepare Step 5I-A surrogate robustness dataset and protocol files.

The script reads existing reduced-order CSV files only. It does not train
surrogate models, generate surrogate-driven schedules, run MATLAB/Simulink, or
modify controller behavior.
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
    DEFAULT_KEY_FINDINGS_MD,
    DEFAULT_PHYSICAL_EFFORT_TRACE_METRICS_CSV,
    DEFAULT_PHYSICAL_PROXY_TRADEOFF_SUPPORT_MATRIX_CSV,
    DEFAULT_PROTOCOL_DOC_MD,
    DEFAULT_SOURCE_MANIFEST_CSV,
    DEFAULT_TARGET_SCHEMA_CSV,
    DEFAULT_TRAINING_DATASET_CSV,
    DEFAULT_VALIDATION_GROUPS_CSV,
    MAIN_VALIDATION_PROTOCOL,
    SurrogateDatasetConfig,
    available_target_names,
    run_surrogate_dataset_preparation,
)
from vsm_sim.gamma_decomposition_analysis import (  # noqa: E402
    DEFAULT_CLOSED_LOOP_JD_SWEEP_SUMMARY_CSV,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the Step 5I-A surrogate robustness dataset, schemas, "
            "validation groups, key findings, and protocol documentation."
        ),
    )
    parser.add_argument(
        "--closed-loop-jd-sweep-summary-csv",
        type=Path,
        default=DEFAULT_CLOSED_LOOP_JD_SWEEP_SUMMARY_CSV,
        help="Input closed-loop J/D sweep summary CSV.",
    )
    parser.add_argument(
        "--physical-effort-trace-metrics-csv",
        type=Path,
        default=DEFAULT_PHYSICAL_EFFORT_TRACE_METRICS_CSV,
        help="Input physical effort trace metrics CSV.",
    )
    parser.add_argument(
        "--physical-proxy-tradeoff-support-matrix-csv",
        type=Path,
        default=DEFAULT_PHYSICAL_PROXY_TRADEOFF_SUPPORT_MATRIX_CSV,
        help="Input physical proxy support matrix CSV.",
    )
    parser.add_argument(
        "--source-manifest-csv",
        type=Path,
        default=DEFAULT_SOURCE_MANIFEST_CSV,
        help="Output surrogate dataset source manifest CSV.",
    )
    parser.add_argument(
        "--training-dataset-csv",
        type=Path,
        default=DEFAULT_TRAINING_DATASET_CSV,
        help="Output surrogate training dataset CSV.",
    )
    parser.add_argument(
        "--feature-schema-csv",
        type=Path,
        default=DEFAULT_FEATURE_SCHEMA_CSV,
        help="Output surrogate feature schema CSV.",
    )
    parser.add_argument(
        "--target-schema-csv",
        type=Path,
        default=DEFAULT_TARGET_SCHEMA_CSV,
        help="Output surrogate target schema CSV.",
    )
    parser.add_argument(
        "--validation-groups-csv",
        type=Path,
        default=DEFAULT_VALIDATION_GROUPS_CSV,
        help="Output surrogate validation groups CSV.",
    )
    parser.add_argument(
        "--key-findings-md",
        type=Path,
        default=DEFAULT_KEY_FINDINGS_MD,
        help="Output protocol key findings Markdown.",
    )
    parser.add_argument(
        "--protocol-doc-md",
        type=Path,
        default=DEFAULT_PROTOCOL_DOC_MD,
        help="Output paper-side protocol Markdown.",
    )
    parser.add_argument(
        "--random-split-fold-count",
        type=int,
        default=5,
        help="Deterministic diagnostic random-split fold count.",
    )
    parser.add_argument(
        "--allow-overwrite-result-files",
        action="store_true",
        help="Allow overwriting configured Step 5I-A output files.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = SurrogateDatasetConfig(
        closed_loop_jd_sweep_summary_csv=args.closed_loop_jd_sweep_summary_csv,
        physical_effort_trace_metrics_csv=args.physical_effort_trace_metrics_csv,
        physical_proxy_tradeoff_support_matrix_csv=(
            args.physical_proxy_tradeoff_support_matrix_csv
        ),
        source_manifest_csv=args.source_manifest_csv,
        training_dataset_csv=args.training_dataset_csv,
        feature_schema_csv=args.feature_schema_csv,
        target_schema_csv=args.target_schema_csv,
        validation_groups_csv=args.validation_groups_csv,
        key_findings_md=args.key_findings_md,
        protocol_doc_md=args.protocol_doc_md,
        allow_overwrite_result_files=args.allow_overwrite_result_files,
        random_split_fold_count=args.random_split_fold_count,
    )

    try:
        result = run_surrogate_dataset_preparation(config)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"Surrogate dataset preparation failed: {exc}", file=sys.stderr)
        return 1

    available_targets = available_target_names(result.target_schema_rows)
    scenario_count = len(
        {row.get("scenario_group_id") for row in result.validation_group_rows}
    )
    scr_count = len({row.get("scr_group_id") for row in result.validation_group_rows})
    disturbance_count = len(
        {row.get("disturbance_group_id") for row in result.validation_group_rows}
    )

    print(f"Training dataset rows: {len(result.training_dataset_rows)}")
    print(f"Available targets: {available_targets}")
    print(f"Scenario groups: {scenario_count}")
    print(f"SCR groups: {scr_count}")
    print(f"Disturbance groups: {disturbance_count}")
    print(f"Main validation protocol: {MAIN_VALIDATION_PROTOCOL}")
    print(f"Source manifest CSV: {args.source_manifest_csv}")
    print(f"Training dataset CSV: {args.training_dataset_csv}")
    print(f"Feature schema CSV: {args.feature_schema_csv}")
    print(f"Target schema CSV: {args.target_schema_csv}")
    print(f"Validation groups CSV: {args.validation_groups_csv}")
    print(f"Key findings MD: {args.key_findings_md}")
    print(f"Protocol documentation MD: {args.protocol_doc_md}")
    print("Surrogate models trained: 0")
    print("MATLAB/Simulink simulations run: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
