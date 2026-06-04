#!/usr/bin/env python3
"""Evaluate Step 5D gamma-sensitive schedule trade-offs.

The script materializes Step 5C selected actions against existing closed-loop
J/D sweep metrics. It does not run MATLAB or Simulink.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.gamma_tradeoff_analysis import (  # noqa: E402
    DEFAULT_ABLATION_DOC_MD,
    DEFAULT_ABLATION_RESULTS_CSV,
    DEFAULT_ACTION_SENSITIVITY_INPUT_CSV,
    DEFAULT_ACTION_SENSITIVITY_SUMMARY_CSV,
    DEFAULT_CANDIDATES_CSV,
    DEFAULT_CLOSED_LOOP_JD_SWEEP_SUMMARY_CSV,
    DEFAULT_CONSTRAINT_DETAILS_CSV,
    DEFAULT_EVALUATED_RESULTS_CSV,
    DEFAULT_GAMMAS,
    DEFAULT_KEY_FINDINGS_MD,
    DEFAULT_PAIRWISE_VS_GAMMA1_CSV,
    DEFAULT_SCHEDULES_CSV,
    DEFAULT_SELECTOR_COMPARISON_CSV,
    DEFAULT_SELECTOR_TYPES,
    DEFAULT_SOURCE_MANIFEST_CSV,
    DEFAULT_SUMMARY_BY_DISTURBANCE_GAMMA_ABLATION_CSV,
    DEFAULT_SUMMARY_BY_SCR_GAMMA_ABLATION_CSV,
    DEFAULT_SUMMARY_BY_SELECTOR_GAMMA_ABLATION_CSV,
    DEFAULT_SUMMARY_BY_SELECTOR_GAMMA_CSV,
    GammaTradeoffAnalysisConfig,
    run_gamma_tradeoff_analysis,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Materialize Step 5C gamma-sensitive schedules, evaluate proxy "
            "safety, and run gamma-model ablations using existing closed-loop "
            "J/D sweep metrics only."
        ),
    )
    parser.add_argument(
        "--schedules-csv",
        type=Path,
        default=DEFAULT_SCHEDULES_CSV,
        help="Input Step 5C selected gamma-sensitive schedules CSV.",
    )
    parser.add_argument(
        "--candidates-csv",
        type=Path,
        default=DEFAULT_CANDIDATES_CSV,
        help="Input Step 5C candidate diagnostics CSV.",
    )
    parser.add_argument(
        "--action-sensitivity-input-csv",
        type=Path,
        default=DEFAULT_ACTION_SENSITIVITY_INPUT_CSV,
        help="Input Step 5C action-sensitivity summary CSV.",
    )
    parser.add_argument(
        "--closed-loop-jd-sweep-summary-csv",
        type=Path,
        default=DEFAULT_CLOSED_LOOP_JD_SWEEP_SUMMARY_CSV,
        help="Input existing closed-loop J/D sweep summary CSV.",
    )
    parser.add_argument(
        "--gamma",
        action="append",
        type=float,
        default=None,
        help=(
            "Safety factor to include. May be repeated. Defaults to "
            f"{', '.join(str(value) for value in DEFAULT_GAMMAS)}."
        ),
    )
    parser.add_argument(
        "--selector-type",
        action="append",
        choices=DEFAULT_SELECTOR_TYPES,
        default=None,
        help=(
            "Step 5C selector type to include. May be repeated. Defaults to "
            "all three gamma-sensitive selector variants."
        ),
    )
    parser.add_argument(
        "--source-manifest-csv",
        type=Path,
        default=DEFAULT_SOURCE_MANIFEST_CSV,
        help="Output source manifest CSV.",
    )
    parser.add_argument(
        "--evaluated-results-csv",
        type=Path,
        default=DEFAULT_EVALUATED_RESULTS_CSV,
        help="Output materialized evaluated results CSV.",
    )
    parser.add_argument(
        "--constraint-details-csv",
        type=Path,
        default=DEFAULT_CONSTRAINT_DETAILS_CSV,
        help="Output per-constraint detail CSV.",
    )
    parser.add_argument(
        "--ablation-results-csv",
        type=Path,
        default=DEFAULT_ABLATION_RESULTS_CSV,
        help="Output gamma-model ablation results CSV.",
    )
    parser.add_argument(
        "--summary-by-selector-gamma-csv",
        type=Path,
        default=DEFAULT_SUMMARY_BY_SELECTOR_GAMMA_CSV,
        help="Output summary grouped by selector and gamma.",
    )
    parser.add_argument(
        "--summary-by-selector-gamma-ablation-csv",
        type=Path,
        default=DEFAULT_SUMMARY_BY_SELECTOR_GAMMA_ABLATION_CSV,
        help="Output summary grouped by selector, gamma, and ablation mode.",
    )
    parser.add_argument(
        "--summary-by-scr-gamma-ablation-csv",
        type=Path,
        default=DEFAULT_SUMMARY_BY_SCR_GAMMA_ABLATION_CSV,
        help="Output summary grouped by SCR, gamma, and ablation mode.",
    )
    parser.add_argument(
        "--summary-by-disturbance-gamma-ablation-csv",
        type=Path,
        default=DEFAULT_SUMMARY_BY_DISTURBANCE_GAMMA_ABLATION_CSV,
        help="Output summary grouped by disturbance, gamma, and ablation mode.",
    )
    parser.add_argument(
        "--pairwise-vs-gamma1-csv",
        type=Path,
        default=DEFAULT_PAIRWISE_VS_GAMMA1_CSV,
        help="Output pairwise delta table versus gamma=1.",
    )
    parser.add_argument(
        "--action-sensitivity-summary-csv",
        type=Path,
        default=DEFAULT_ACTION_SENSITIVITY_SUMMARY_CSV,
        help="Output Step 5D action-sensitivity summary CSV.",
    )
    parser.add_argument(
        "--selector-comparison-csv",
        type=Path,
        default=DEFAULT_SELECTOR_COMPARISON_CSV,
        help="Output selector comparison CSV.",
    )
    parser.add_argument(
        "--key-findings-md",
        type=Path,
        default=DEFAULT_KEY_FINDINGS_MD,
        help="Output Step 5D key findings Markdown.",
    )
    parser.add_argument(
        "--ablation-doc-md",
        type=Path,
        default=DEFAULT_ABLATION_DOC_MD,
        help="Output paper-side Step 5D documentation Markdown.",
    )
    parser.add_argument(
        "--allow-overwrite-result-files",
        action="store_true",
        help="Allow overwriting configured Step 5D result files.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    gammas = tuple(args.gamma) if args.gamma else DEFAULT_GAMMAS
    selector_types = (
        tuple(args.selector_type) if args.selector_type else DEFAULT_SELECTOR_TYPES
    )
    config = GammaTradeoffAnalysisConfig(
        schedules_csv=args.schedules_csv,
        candidates_csv=args.candidates_csv,
        action_sensitivity_input_csv=args.action_sensitivity_input_csv,
        closed_loop_jd_sweep_summary_csv=args.closed_loop_jd_sweep_summary_csv,
        gammas=gammas,
        selector_types=selector_types,
        source_manifest_csv=args.source_manifest_csv,
        evaluated_results_csv=args.evaluated_results_csv,
        constraint_details_csv=args.constraint_details_csv,
        ablation_results_csv=args.ablation_results_csv,
        summary_by_selector_gamma_csv=args.summary_by_selector_gamma_csv,
        summary_by_selector_gamma_ablation_csv=(
            args.summary_by_selector_gamma_ablation_csv
        ),
        summary_by_scr_gamma_ablation_csv=args.summary_by_scr_gamma_ablation_csv,
        summary_by_disturbance_gamma_ablation_csv=(
            args.summary_by_disturbance_gamma_ablation_csv
        ),
        pairwise_vs_gamma1_csv=args.pairwise_vs_gamma1_csv,
        action_sensitivity_summary_csv=args.action_sensitivity_summary_csv,
        selector_comparison_csv=args.selector_comparison_csv,
        key_findings_md=args.key_findings_md,
        ablation_doc_md=args.ablation_doc_md,
        allow_overwrite_result_files=args.allow_overwrite_result_files,
    )

    try:
        result = run_gamma_tradeoff_analysis(config)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"Gamma trade-off analysis failed: {exc}", file=sys.stderr)
        return 1

    evaluated_count = len(result.evaluated_result_rows)
    matched_count = sum(
        1
        for row in result.evaluated_result_rows
        if row["dynamic_metrics_found"]
    )
    safe_count = sum(
        1
        for row in result.evaluated_result_rows
        if row["evaluated_overall_safe"]
    )

    print(f"Schedules CSV: {args.schedules_csv}")
    print(f"Candidates CSV: {args.candidates_csv}")
    print(f"Action sensitivity input CSV: {args.action_sensitivity_input_csv}")
    print(
        "Closed-loop J/D sweep summary CSV: "
        f"{args.closed_loop_jd_sweep_summary_csv}"
    )
    print(f"Evaluated schedule rows: {evaluated_count}")
    print(f"Dynamic metric matches: {matched_count}/{evaluated_count}")
    print(f"Evaluated safe rows: {safe_count}/{evaluated_count}")
    print(f"Ablation rows: {len(result.ablation_result_rows)}")
    print(f"Pairwise rows: {len(result.pairwise_vs_gamma1_rows)}")
    print(f"Source manifest CSV: {args.source_manifest_csv}")
    print(f"Evaluated results CSV: {args.evaluated_results_csv}")
    print(f"Constraint details CSV: {args.constraint_details_csv}")
    print(f"Ablation results CSV: {args.ablation_results_csv}")
    print(
        "Summary by selector/gamma CSV: "
        f"{args.summary_by_selector_gamma_csv}"
    )
    print(
        "Summary by selector/gamma/ablation CSV: "
        f"{args.summary_by_selector_gamma_ablation_csv}"
    )
    print(
        "Summary by SCR/gamma/ablation CSV: "
        f"{args.summary_by_scr_gamma_ablation_csv}"
    )
    print(
        "Summary by disturbance/gamma/ablation CSV: "
        f"{args.summary_by_disturbance_gamma_ablation_csv}"
    )
    print(f"Pairwise vs gamma=1 CSV: {args.pairwise_vs_gamma1_csv}")
    print(
        "Action sensitivity summary CSV: "
        f"{args.action_sensitivity_summary_csv}"
    )
    print(f"Selector comparison CSV: {args.selector_comparison_csv}")
    print(f"Key findings MD: {args.key_findings_md}")
    print(f"Ablation documentation MD: {args.ablation_doc_md}")
    print("MATLAB/Simulink simulations run: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
