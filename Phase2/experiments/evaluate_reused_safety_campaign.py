#!/usr/bin/env python3
"""Materialize Step 5B reused safety-campaign evaluation tables."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.safety_campaign_evaluation import (  # noqa: E402
    DEFAULT_ACTION_SENSITIVITY_SUMMARY_CSV,
    DEFAULT_CAMPAIGN_EVALUATION_DOC_MD,
    DEFAULT_CLOSED_LOOP_JD_SWEEP_SUMMARY_CSV,
    DEFAULT_CONSTRAINT_DETAILS_CSV,
    DEFAULT_EVALUATED_RESULTS_CSV,
    DEFAULT_GAMMA_MAPPING_CSV,
    DEFAULT_KEY_FINDINGS_MD,
    DEFAULT_REUSE_MANIFEST_CSV,
    DEFAULT_SOURCE_MANIFEST_CSV,
    DEFAULT_SUMMARY_BY_CONTROLLER_GAMMA_CSV,
    DEFAULT_SUMMARY_BY_DEPLOYABLE_CONTROLLER_GAMMA_CSV,
    DEFAULT_SUMMARY_BY_DISTURBANCE_GAMMA_CSV,
    DEFAULT_SUMMARY_BY_SCR_GAMMA_CSV,
    DEFAULT_UNIQUE_SIMULATION_MANIFEST_CSV,
    SafetyCampaignEvaluationConfig,
    run_safety_campaign_evaluation,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the Step 5A safety campaign plan by reusing existing "
            "closed-loop J/D sweep metrics. This does not run MATLAB or Simulink."
        ),
    )
    parser.add_argument(
        "--gamma-mapping-csv",
        type=Path,
        default=DEFAULT_GAMMA_MAPPING_CSV,
        help="Input Step 5A gamma mapping CSV.",
    )
    parser.add_argument(
        "--unique-simulation-manifest-csv",
        type=Path,
        default=DEFAULT_UNIQUE_SIMULATION_MANIFEST_CSV,
        help="Input Step 5A unique simulation manifest CSV.",
    )
    parser.add_argument(
        "--reuse-manifest-csv",
        type=Path,
        default=DEFAULT_REUSE_MANIFEST_CSV,
        help="Input Step 5A reuse manifest CSV.",
    )
    parser.add_argument(
        "--closed-loop-jd-sweep-summary-csv",
        type=Path,
        default=DEFAULT_CLOSED_LOOP_JD_SWEEP_SUMMARY_CSV,
        help="Input existing closed-loop J/D sweep summary CSV.",
    )
    parser.add_argument(
        "--source-manifest-csv",
        type=Path,
        default=DEFAULT_SOURCE_MANIFEST_CSV,
        help="Output Step 5B source manifest CSV.",
    )
    parser.add_argument(
        "--evaluated-results-csv",
        type=Path,
        default=DEFAULT_EVALUATED_RESULTS_CSV,
        help="Output evaluated campaign results CSV.",
    )
    parser.add_argument(
        "--constraint-details-csv",
        type=Path,
        default=DEFAULT_CONSTRAINT_DETAILS_CSV,
        help="Output per-constraint detail CSV.",
    )
    parser.add_argument(
        "--summary-by-controller-gamma-csv",
        type=Path,
        default=DEFAULT_SUMMARY_BY_CONTROLLER_GAMMA_CSV,
        help="Output trade-off summary grouped by controller and gamma.",
    )
    parser.add_argument(
        "--summary-by-scr-gamma-csv",
        type=Path,
        default=DEFAULT_SUMMARY_BY_SCR_GAMMA_CSV,
        help="Output trade-off summary grouped by SCR and gamma.",
    )
    parser.add_argument(
        "--summary-by-disturbance-gamma-csv",
        type=Path,
        default=DEFAULT_SUMMARY_BY_DISTURBANCE_GAMMA_CSV,
        help="Output trade-off summary grouped by disturbance magnitude and gamma.",
    )
    parser.add_argument(
        "--summary-by-deployable-controller-gamma-csv",
        type=Path,
        default=DEFAULT_SUMMARY_BY_DEPLOYABLE_CONTROLLER_GAMMA_CSV,
        help="Output deployable-only trade-off summary by controller and gamma.",
    )
    parser.add_argument(
        "--action-sensitivity-summary-csv",
        type=Path,
        default=DEFAULT_ACTION_SENSITIVITY_SUMMARY_CSV,
        help="Output gamma action-sensitivity summary CSV.",
    )
    parser.add_argument(
        "--key-findings-md",
        type=Path,
        default=DEFAULT_KEY_FINDINGS_MD,
        help="Output Step 5B key findings Markdown.",
    )
    parser.add_argument(
        "--campaign-evaluation-doc-md",
        type=Path,
        default=DEFAULT_CAMPAIGN_EVALUATION_DOC_MD,
        help="Output paper-side Step 5B documentation Markdown.",
    )
    parser.add_argument(
        "--allow-overwrite-result-files",
        action="store_true",
        help=(
            "Allow overwriting configured Step 5B result files. Default refuses "
            "to overwrite existing result files."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = SafetyCampaignEvaluationConfig(
        gamma_mapping_csv=args.gamma_mapping_csv,
        unique_simulation_manifest_csv=args.unique_simulation_manifest_csv,
        reuse_manifest_csv=args.reuse_manifest_csv,
        closed_loop_jd_sweep_summary_csv=args.closed_loop_jd_sweep_summary_csv,
        source_manifest_csv=args.source_manifest_csv,
        evaluated_results_csv=args.evaluated_results_csv,
        constraint_details_csv=args.constraint_details_csv,
        summary_by_controller_gamma_csv=args.summary_by_controller_gamma_csv,
        summary_by_scr_gamma_csv=args.summary_by_scr_gamma_csv,
        summary_by_disturbance_gamma_csv=args.summary_by_disturbance_gamma_csv,
        summary_by_deployable_controller_gamma_csv=(
            args.summary_by_deployable_controller_gamma_csv
        ),
        action_sensitivity_summary_csv=args.action_sensitivity_summary_csv,
        key_findings_md=args.key_findings_md,
        campaign_evaluation_doc_md=args.campaign_evaluation_doc_md,
        allow_overwrite_result_files=args.allow_overwrite_result_files,
    )

    try:
        result = run_safety_campaign_evaluation(config)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"Safety campaign evaluation failed: {exc}", file=sys.stderr)
        return 1

    evaluated_count = len(result.evaluated_result_rows)
    reused_count = sum(
        1
        for row in result.evaluated_result_rows
        if row["dynamic_result_reused"]
    )
    safe_count = sum(
        1
        for row in result.evaluated_result_rows
        if row["evaluated_overall_safe"]
    )

    print(f"Gamma mapping CSV: {args.gamma_mapping_csv}")
    print(
        "Unique simulation manifest CSV: "
        f"{args.unique_simulation_manifest_csv}"
    )
    print(f"Reuse manifest CSV: {args.reuse_manifest_csv}")
    print(
        "Closed-loop J/D sweep summary CSV: "
        f"{args.closed_loop_jd_sweep_summary_csv}"
    )
    print(f"Campaign rows evaluated: {evaluated_count}")
    print(f"Dynamic results reused: {reused_count}/{evaluated_count}")
    print(f"Evaluated safe rows: {safe_count}/{evaluated_count}")
    print(f"Source manifest CSV: {args.source_manifest_csv}")
    print(f"Evaluated results CSV: {args.evaluated_results_csv}")
    print(f"Constraint details CSV: {args.constraint_details_csv}")
    print(
        "Summary by controller/gamma CSV: "
        f"{args.summary_by_controller_gamma_csv}"
    )
    print(f"Summary by SCR/gamma CSV: {args.summary_by_scr_gamma_csv}")
    print(
        "Summary by disturbance/gamma CSV: "
        f"{args.summary_by_disturbance_gamma_csv}"
    )
    print(
        "Deployable summary by controller/gamma CSV: "
        f"{args.summary_by_deployable_controller_gamma_csv}"
    )
    print(
        "Action sensitivity summary CSV: "
        f"{args.action_sensitivity_summary_csv}"
    )
    print(f"Key findings MD: {args.key_findings_md}")
    print(f"Campaign evaluation documentation MD: {args.campaign_evaluation_doc_md}")
    print("MATLAB/Simulink simulations run: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
