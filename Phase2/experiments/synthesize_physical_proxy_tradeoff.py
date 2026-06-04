#!/usr/bin/env python3
"""Run Step 5H physical proxy taxonomy and robustness synthesis.

The script reads existing Step 5G and gamma-tradeoff CSV files only. It does
not run MATLAB/Simulink and does not modify controller behavior.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.physical_proxy_synthesis import (  # noqa: E402
    DEFAULT_EFFORT_RESERVE_CANDIDATE_SURFACE_CSV,
    DEFAULT_EXTENDED_CORRELATION_SUMMARY_CSV,
    DEFAULT_EXTENDED_PARETO_CONFLICT_SUMMARY_CSV,
    DEFAULT_FINAL_CLAIM_RECOMMENDATION_MD,
    DEFAULT_GAMMA_TRADEOFF_EVALUATED_RESULTS_CSV,
    DEFAULT_PHYSICAL_EFFORT_CANDIDATE_SURFACE_CSV,
    DEFAULT_PHYSICAL_EFFORT_COMPARISON_WITH_NORMALIZED_EFFORT_CSV,
    DEFAULT_PHYSICAL_EFFORT_CORRELATION_SUMMARY_CSV,
    DEFAULT_PHYSICAL_EFFORT_PARETO_CONFLICT_SUMMARY_CSV,
    DEFAULT_PHYSICAL_EFFORT_SELECTED_ACTION_SURFACE_CSV,
    DEFAULT_PHYSICAL_EFFORT_TRACE_METRICS_CSV,
    DEFAULT_PROXY_TAXONOMY_CSV,
    DEFAULT_SELECTED_ACTION_TRENDS_BY_GAMMA_CSV,
    DEFAULT_SYNTHESIS_DOC_MD,
    DEFAULT_TRADEOFF_SUPPORT_MATRIX_CSV,
    PhysicalProxySynthesisConfig,
    run_physical_proxy_synthesis,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build Step 5H physical proxy taxonomy, extended correlations, "
            "Pareto conflicts, gamma trends, and final claim recommendation "
            "from existing result files."
        ),
    )
    parser.add_argument(
        "--physical-effort-trace-metrics-csv",
        type=Path,
        default=DEFAULT_PHYSICAL_EFFORT_TRACE_METRICS_CSV,
        help="Input Step 5G trace metrics CSV.",
    )
    parser.add_argument(
        "--physical-effort-candidate-surface-csv",
        type=Path,
        default=DEFAULT_PHYSICAL_EFFORT_CANDIDATE_SURFACE_CSV,
        help="Input Step 5G candidate surface CSV.",
    )
    parser.add_argument(
        "--physical-effort-selected-action-surface-csv",
        type=Path,
        default=DEFAULT_PHYSICAL_EFFORT_SELECTED_ACTION_SURFACE_CSV,
        help="Input Step 5G selected-action physical proxy CSV.",
    )
    parser.add_argument(
        "--physical-effort-correlation-summary-csv",
        type=Path,
        default=DEFAULT_PHYSICAL_EFFORT_CORRELATION_SUMMARY_CSV,
        help="Input Step 5G correlation summary CSV.",
    )
    parser.add_argument(
        "--physical-effort-pareto-conflict-summary-csv",
        type=Path,
        default=DEFAULT_PHYSICAL_EFFORT_PARETO_CONFLICT_SUMMARY_CSV,
        help="Input Step 5G Pareto conflict summary CSV.",
    )
    parser.add_argument(
        "--physical-effort-comparison-with-normalized-effort-csv",
        type=Path,
        default=DEFAULT_PHYSICAL_EFFORT_COMPARISON_WITH_NORMALIZED_EFFORT_CSV,
        help="Input Step 5G normalized-effort comparison CSV.",
    )
    parser.add_argument(
        "--gamma-tradeoff-evaluated-results-csv",
        type=Path,
        default=DEFAULT_GAMMA_TRADEOFF_EVALUATED_RESULTS_CSV,
        help="Input Step 5D gamma-tradeoff evaluated results CSV.",
    )
    parser.add_argument(
        "--effort-reserve-candidate-surface-csv",
        type=Path,
        default=DEFAULT_EFFORT_RESERVE_CANDIDATE_SURFACE_CSV,
        help="Input Step 5F normalized effort candidate surface CSV.",
    )
    parser.add_argument(
        "--physical-proxy-taxonomy-csv",
        type=Path,
        default=DEFAULT_PROXY_TAXONOMY_CSV,
        help="Output Step 5H proxy taxonomy CSV.",
    )
    parser.add_argument(
        "--physical-proxy-extended-correlation-summary-csv",
        type=Path,
        default=DEFAULT_EXTENDED_CORRELATION_SUMMARY_CSV,
        help="Output Step 5H extended correlation summary CSV.",
    )
    parser.add_argument(
        "--physical-proxy-extended-pareto-conflict-summary-csv",
        type=Path,
        default=DEFAULT_EXTENDED_PARETO_CONFLICT_SUMMARY_CSV,
        help="Output Step 5H extended Pareto conflict summary CSV.",
    )
    parser.add_argument(
        "--physical-proxy-selected-action-trends-by-gamma-csv",
        type=Path,
        default=DEFAULT_SELECTED_ACTION_TRENDS_BY_GAMMA_CSV,
        help="Output Step 5H selected-action trends by gamma CSV.",
    )
    parser.add_argument(
        "--physical-proxy-tradeoff-support-matrix-csv",
        type=Path,
        default=DEFAULT_TRADEOFF_SUPPORT_MATRIX_CSV,
        help="Output Step 5H support matrix CSV.",
    )
    parser.add_argument(
        "--physical-proxy-final-claim-recommendation-md",
        type=Path,
        default=DEFAULT_FINAL_CLAIM_RECOMMENDATION_MD,
        help="Output Step 5H final claim recommendation Markdown.",
    )
    parser.add_argument(
        "--physical-proxy-synthesis-doc-md",
        type=Path,
        default=DEFAULT_SYNTHESIS_DOC_MD,
        help="Output paper-side Step 5H documentation Markdown.",
    )
    parser.add_argument(
        "--allow-overwrite-result-files",
        action="store_true",
        help="Allow overwriting configured Step 5H output files.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = PhysicalProxySynthesisConfig(
        physical_effort_trace_metrics_csv=args.physical_effort_trace_metrics_csv,
        physical_effort_candidate_surface_csv=(
            args.physical_effort_candidate_surface_csv
        ),
        physical_effort_selected_action_surface_csv=(
            args.physical_effort_selected_action_surface_csv
        ),
        physical_effort_correlation_summary_csv=(
            args.physical_effort_correlation_summary_csv
        ),
        physical_effort_pareto_conflict_summary_csv=(
            args.physical_effort_pareto_conflict_summary_csv
        ),
        physical_effort_comparison_with_normalized_effort_csv=(
            args.physical_effort_comparison_with_normalized_effort_csv
        ),
        gamma_tradeoff_evaluated_results_csv=args.gamma_tradeoff_evaluated_results_csv,
        effort_reserve_candidate_surface_csv=args.effort_reserve_candidate_surface_csv,
        physical_proxy_taxonomy_csv=args.physical_proxy_taxonomy_csv,
        physical_proxy_extended_correlation_summary_csv=(
            args.physical_proxy_extended_correlation_summary_csv
        ),
        physical_proxy_extended_pareto_conflict_summary_csv=(
            args.physical_proxy_extended_pareto_conflict_summary_csv
        ),
        physical_proxy_selected_action_trends_by_gamma_csv=(
            args.physical_proxy_selected_action_trends_by_gamma_csv
        ),
        physical_proxy_tradeoff_support_matrix_csv=(
            args.physical_proxy_tradeoff_support_matrix_csv
        ),
        physical_proxy_final_claim_recommendation_md=(
            args.physical_proxy_final_claim_recommendation_md
        ),
        physical_proxy_synthesis_doc_md=args.physical_proxy_synthesis_doc_md,
        allow_overwrite_result_files=args.allow_overwrite_result_files,
    )

    try:
        result = run_physical_proxy_synthesis(config)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"Physical proxy synthesis failed: {exc}", file=sys.stderr)
        return 1

    support_counts: dict[str, int] = {}
    for row in result.support_matrix_rows:
        level = str(row.get("final_support_level") or "")
        support_counts[level] = support_counts.get(level, 0) + 1

    print(f"Proxy taxonomy rows: {len(result.taxonomy_rows)}")
    print(f"Extended correlation rows: {len(result.extended_correlation_rows)}")
    print(f"Extended Pareto rows: {len(result.extended_pareto_conflict_rows)}")
    print(f"Selected-action trend rows: {len(result.selected_action_trend_rows)}")
    print(f"Support matrix rows: {len(result.support_matrix_rows)}")
    print(f"Support levels: {support_counts}")
    print(f"Proxy taxonomy CSV: {args.physical_proxy_taxonomy_csv}")
    print(
        "Extended correlation summary CSV: "
        f"{args.physical_proxy_extended_correlation_summary_csv}"
    )
    print(
        "Extended Pareto conflict summary CSV: "
        f"{args.physical_proxy_extended_pareto_conflict_summary_csv}"
    )
    print(
        "Selected-action trends by gamma CSV: "
        f"{args.physical_proxy_selected_action_trends_by_gamma_csv}"
    )
    print(
        "Tradeoff support matrix CSV: "
        f"{args.physical_proxy_tradeoff_support_matrix_csv}"
    )
    print(
        "Final claim recommendation MD: "
        f"{args.physical_proxy_final_claim_recommendation_md}"
    )
    print(f"Paper synthesis documentation MD: {args.physical_proxy_synthesis_doc_md}")
    print("MATLAB/Simulink simulations run: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
