#!/usr/bin/env python3
"""Evaluate Step 5G physical effort proxies from existing P/Q/V traces.

The script reads existing reduced-order CSV and JSON outputs only. It does not
run MATLAB/Simulink and does not modify controller behavior.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.physical_effort_proxy import (  # noqa: E402
    DEFAULT_CANDIDATE_SURFACE_CSV,
    DEFAULT_CLOSED_LOOP_JD_SWEEP_SUMMARY_CSV,
    DEFAULT_COMPARISON_WITH_NORMALIZED_EFFORT_CSV,
    DEFAULT_CORRELATION_SUMMARY_CSV,
    DEFAULT_DOC_MD,
    DEFAULT_EFFORT_RESERVE_CANDIDATE_SURFACE_CSV,
    DEFAULT_EFFORT_RESERVE_PARETO_CONFLICT_SUMMARY_CSV,
    DEFAULT_EFFORT_RESERVE_SELECTED_ACTION_SURFACE_CSV,
    DEFAULT_GAMMA_SENSITIVE_SCHEDULES_CSV,
    DEFAULT_KEY_FINDINGS_MD,
    DEFAULT_PARETO_CONFLICT_SUMMARY_CSV,
    DEFAULT_SELECTED_ACTION_SURFACE_CSV,
    DEFAULT_SOURCE_MANIFEST_CSV,
    DEFAULT_TRACE_METRICS_CSV,
    RAW_CLOSED_LOOP_JD_SWEEP_DIR,
    PhysicalEffortProxyConfig,
    run_physical_effort_proxy_analysis,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build Step 5G physical effort proxy tables from existing "
            "closed-loop sweep summary, gamma-sensitive schedules, Step 5F "
            "normalized effort results, and raw P/Q/V JSON traces."
        ),
    )
    parser.add_argument(
        "--closed-loop-jd-sweep-summary-csv",
        type=Path,
        default=DEFAULT_CLOSED_LOOP_JD_SWEEP_SUMMARY_CSV,
        help="Input existing closed-loop J/D sweep summary CSV.",
    )
    parser.add_argument(
        "--gamma-sensitive-schedules-csv",
        type=Path,
        default=DEFAULT_GAMMA_SENSITIVE_SCHEDULES_CSV,
        help="Input Step 5C selected gamma-sensitive schedules CSV.",
    )
    parser.add_argument(
        "--effort-reserve-candidate-surface-csv",
        type=Path,
        default=DEFAULT_EFFORT_RESERVE_CANDIDATE_SURFACE_CSV,
        help="Input Step 5F normalized effort candidate surface CSV.",
    )
    parser.add_argument(
        "--effort-reserve-selected-action-surface-csv",
        type=Path,
        default=DEFAULT_EFFORT_RESERVE_SELECTED_ACTION_SURFACE_CSV,
        help="Input Step 5F normalized effort selected-action surface CSV.",
    )
    parser.add_argument(
        "--effort-reserve-pareto-conflict-summary-csv",
        type=Path,
        default=DEFAULT_EFFORT_RESERVE_PARETO_CONFLICT_SUMMARY_CSV,
        help="Input Step 5F normalized effort Pareto conflict summary CSV.",
    )
    parser.add_argument(
        "--raw-trace-dir",
        type=Path,
        default=RAW_CLOSED_LOOP_JD_SWEEP_DIR,
        help="Directory containing existing raw closed-loop J/D sweep JSON traces.",
    )
    parser.add_argument(
        "--source-manifest-csv",
        type=Path,
        default=DEFAULT_SOURCE_MANIFEST_CSV,
        help="Output physical effort source manifest CSV.",
    )
    parser.add_argument(
        "--trace-metrics-csv",
        type=Path,
        default=DEFAULT_TRACE_METRICS_CSV,
        help="Output one-row-per-trace physical effort metrics CSV.",
    )
    parser.add_argument(
        "--candidate-surface-csv",
        type=Path,
        default=DEFAULT_CANDIDATE_SURFACE_CSV,
        help="Output physical effort candidate surface CSV.",
    )
    parser.add_argument(
        "--selected-action-surface-csv",
        type=Path,
        default=DEFAULT_SELECTED_ACTION_SURFACE_CSV,
        help="Output physical effort selected-action surface CSV.",
    )
    parser.add_argument(
        "--pareto-conflict-summary-csv",
        type=Path,
        default=DEFAULT_PARETO_CONFLICT_SUMMARY_CSV,
        help="Output physical effort Pareto conflict summary CSV.",
    )
    parser.add_argument(
        "--correlation-summary-csv",
        type=Path,
        default=DEFAULT_CORRELATION_SUMMARY_CSV,
        help="Output physical effort correlation summary CSV.",
    )
    parser.add_argument(
        "--comparison-with-normalized-effort-csv",
        type=Path,
        default=DEFAULT_COMPARISON_WITH_NORMALIZED_EFFORT_CSV,
        help="Output comparison with Step 5F normalized effort CSV.",
    )
    parser.add_argument(
        "--key-findings-md",
        type=Path,
        default=DEFAULT_KEY_FINDINGS_MD,
        help="Output physical effort key findings Markdown.",
    )
    parser.add_argument(
        "--analysis-doc-md",
        type=Path,
        default=DEFAULT_DOC_MD,
        help="Output paper-side physical effort proxy analysis Markdown.",
    )
    parser.add_argument(
        "--allow-overwrite-result-files",
        action="store_true",
        help="Allow overwriting configured Step 5G output files.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = PhysicalEffortProxyConfig(
        closed_loop_jd_sweep_summary_csv=args.closed_loop_jd_sweep_summary_csv,
        gamma_sensitive_schedules_csv=args.gamma_sensitive_schedules_csv,
        effort_reserve_candidate_surface_csv=args.effort_reserve_candidate_surface_csv,
        effort_reserve_selected_action_surface_csv=(
            args.effort_reserve_selected_action_surface_csv
        ),
        effort_reserve_pareto_conflict_summary_csv=(
            args.effort_reserve_pareto_conflict_summary_csv
        ),
        raw_trace_dir=args.raw_trace_dir,
        source_manifest_csv=args.source_manifest_csv,
        trace_metrics_csv=args.trace_metrics_csv,
        candidate_surface_csv=args.candidate_surface_csv,
        selected_action_surface_csv=args.selected_action_surface_csv,
        pareto_conflict_summary_csv=args.pareto_conflict_summary_csv,
        correlation_summary_csv=args.correlation_summary_csv,
        comparison_with_normalized_effort_csv=(
            args.comparison_with_normalized_effort_csv
        ),
        key_findings_md=args.key_findings_md,
        analysis_doc_md=args.analysis_doc_md,
        allow_overwrite_result_files=args.allow_overwrite_result_files,
    )

    try:
        result = run_physical_effort_proxy_analysis(config)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"Physical effort proxy analysis failed: {exc}", file=sys.stderr)
        return 1

    raw_found = sum(
        1 for row in result.trace_metrics_rows if row["raw_trace_found"] is True
    )
    raw_missing = len(result.trace_metrics_rows) - raw_found
    conflict_count = sum(
        1 for row in result.pareto_conflict_rows if row["conflict_flag"] is True
    )
    print(f"Closed-loop J/D sweep summary CSV: {args.closed_loop_jd_sweep_summary_csv}")
    print(f"Gamma-sensitive schedules CSV: {args.gamma_sensitive_schedules_csv}")
    print(f"Raw trace directory: {args.raw_trace_dir}")
    print(f"Trace metric rows: {len(result.trace_metrics_rows)}")
    print(f"Raw traces found/missing: {raw_found}/{raw_missing}")
    print(f"Candidate surface rows: {len(result.candidate_surface_rows)}")
    print(f"Selected-action surface rows: {len(result.selected_action_surface_rows)}")
    print(
        "Physical Pareto conflict rows flagged: "
        f"{conflict_count}/{len(result.pareto_conflict_rows)}"
    )
    print(f"Source manifest CSV: {args.source_manifest_csv}")
    print(f"Trace metrics CSV: {args.trace_metrics_csv}")
    print(f"Candidate surface CSV: {args.candidate_surface_csv}")
    print(f"Selected-action surface CSV: {args.selected_action_surface_csv}")
    print(f"Pareto conflict summary CSV: {args.pareto_conflict_summary_csv}")
    print(f"Correlation summary CSV: {args.correlation_summary_csv}")
    print(
        "Comparison with normalized effort CSV: "
        f"{args.comparison_with_normalized_effort_csv}"
    )
    print(f"Key findings MD: {args.key_findings_md}")
    print(f"Paper documentation MD: {args.analysis_doc_md}")
    print("MATLAB/Simulink simulations run: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
