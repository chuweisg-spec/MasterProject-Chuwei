#!/usr/bin/env python3
"""Evaluate Step 5F normalized effort/reserve robustness.

The script uses existing reduced-order CSV results only. It does not run
MATLAB/Simulink and does not modify controller behavior.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.effort_reserve_robustness import (  # noqa: E402
    DEFAULT_CANDIDATE_SURFACE_CSV,
    DEFAULT_CLOSED_LOOP_JD_SWEEP_SUMMARY_CSV,
    DEFAULT_COMPARISON_WITH_STEP5E_CSV,
    DEFAULT_DEFINITION_TABLE_CSV,
    DEFAULT_DOC_MD,
    DEFAULT_GAMMA_DECOMPOSITION_CANDIDATE_SURFACE_CSV,
    DEFAULT_GAMMA_DECOMPOSITION_PARETO_CONFLICT_SUMMARY_CSV,
    DEFAULT_GAMMA_DECOMPOSITION_SELECTED_ACTION_SURFACE_CSV,
    DEFAULT_GAMMA_DYNAMIC_VALUES,
    DEFAULT_GAMMA_EFFORT_VALUES,
    DEFAULT_GAMMA_SENSITIVE_SCHEDULES_CSV,
    DEFAULT_KEY_FINDINGS_MD,
    DEFAULT_PARETO_CONFLICT_SUMMARY_CSV,
    DEFAULT_SELECTED_ACTION_SURFACE_CSV,
    DEFAULT_SOURCE_MANIFEST_CSV,
    DEFAULT_SUMMARY_BY_GAMMA_DYNAMIC_EFFORT_CSV,
    DEFAULT_SUMMARY_BY_SELECTOR_GAMMA_DYNAMIC_EFFORT_CSV,
    EffortReserveRobustnessConfig,
    run_effort_reserve_robustness,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build Step 5F normalized effort/reserve robustness tables from "
            "existing closed-loop sweep, Step 5C schedules, and Step 5E "
            "decomposed gamma result CSVs."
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
        "--gamma-decomposition-candidate-surface-csv",
        type=Path,
        default=DEFAULT_GAMMA_DECOMPOSITION_CANDIDATE_SURFACE_CSV,
        help="Input Step 5E candidate surface CSV.",
    )
    parser.add_argument(
        "--gamma-decomposition-selected-action-surface-csv",
        type=Path,
        default=DEFAULT_GAMMA_DECOMPOSITION_SELECTED_ACTION_SURFACE_CSV,
        help="Input Step 5E selected-action surface CSV.",
    )
    parser.add_argument(
        "--gamma-decomposition-pareto-conflict-summary-csv",
        type=Path,
        default=DEFAULT_GAMMA_DECOMPOSITION_PARETO_CONFLICT_SUMMARY_CSV,
        help="Input Step 5E Pareto conflict summary CSV.",
    )
    parser.add_argument(
        "--gamma-dynamic",
        action="append",
        type=float,
        default=None,
        help=(
            "Dynamic safety factor. May be repeated. Defaults to "
            f"{', '.join(str(value) for value in DEFAULT_GAMMA_DYNAMIC_VALUES)}."
        ),
    )
    parser.add_argument(
        "--gamma-effort",
        action="append",
        type=float,
        default=None,
        help=(
            "Effort reserve safety factor. May be repeated. Defaults to "
            f"{', '.join(str(value) for value in DEFAULT_GAMMA_EFFORT_VALUES)}."
        ),
    )
    parser.add_argument(
        "--source-manifest-csv",
        type=Path,
        default=DEFAULT_SOURCE_MANIFEST_CSV,
        help="Output source manifest CSV.",
    )
    parser.add_argument(
        "--definition-table-csv",
        type=Path,
        default=DEFAULT_DEFINITION_TABLE_CSV,
        help="Output effort definition table CSV.",
    )
    parser.add_argument(
        "--candidate-surface-csv",
        type=Path,
        default=DEFAULT_CANDIDATE_SURFACE_CSV,
        help="Output normalized-effort candidate surface CSV.",
    )
    parser.add_argument(
        "--selected-action-surface-csv",
        type=Path,
        default=DEFAULT_SELECTED_ACTION_SURFACE_CSV,
        help="Output normalized-effort selected-action surface CSV.",
    )
    parser.add_argument(
        "--summary-by-gamma-dynamic-effort-csv",
        type=Path,
        default=DEFAULT_SUMMARY_BY_GAMMA_DYNAMIC_EFFORT_CSV,
        help="Output summary grouped by gamma_dynamic and gamma_effort.",
    )
    parser.add_argument(
        "--summary-by-selector-gamma-dynamic-effort-csv",
        type=Path,
        default=DEFAULT_SUMMARY_BY_SELECTOR_GAMMA_DYNAMIC_EFFORT_CSV,
        help="Output summary grouped by selector and 2D gamma.",
    )
    parser.add_argument(
        "--pareto-conflict-summary-csv",
        type=Path,
        default=DEFAULT_PARETO_CONFLICT_SUMMARY_CSV,
        help="Output normalized-effort Pareto conflict summary CSV.",
    )
    parser.add_argument(
        "--comparison-with-step5e-csv",
        type=Path,
        default=DEFAULT_COMPARISON_WITH_STEP5E_CSV,
        help="Output comparison against Step 5E absolute effort CSV.",
    )
    parser.add_argument(
        "--key-findings-md",
        type=Path,
        default=DEFAULT_KEY_FINDINGS_MD,
        help="Output Step 5F key findings Markdown.",
    )
    parser.add_argument(
        "--robustness-doc-md",
        type=Path,
        default=DEFAULT_DOC_MD,
        help="Output paper-side Step 5F documentation Markdown.",
    )
    parser.add_argument(
        "--allow-overwrite-result-files",
        action="store_true",
        help="Allow overwriting configured Step 5F output files.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    gamma_dynamic_values = (
        tuple(args.gamma_dynamic)
        if args.gamma_dynamic
        else DEFAULT_GAMMA_DYNAMIC_VALUES
    )
    gamma_effort_values = (
        tuple(args.gamma_effort)
        if args.gamma_effort
        else DEFAULT_GAMMA_EFFORT_VALUES
    )
    config = EffortReserveRobustnessConfig(
        closed_loop_jd_sweep_summary_csv=args.closed_loop_jd_sweep_summary_csv,
        gamma_sensitive_schedules_csv=args.gamma_sensitive_schedules_csv,
        gamma_decomposition_candidate_surface_csv=(
            args.gamma_decomposition_candidate_surface_csv
        ),
        gamma_decomposition_selected_action_surface_csv=(
            args.gamma_decomposition_selected_action_surface_csv
        ),
        gamma_decomposition_pareto_conflict_summary_csv=(
            args.gamma_decomposition_pareto_conflict_summary_csv
        ),
        gamma_dynamic_values=gamma_dynamic_values,
        gamma_effort_values=gamma_effort_values,
        source_manifest_csv=args.source_manifest_csv,
        definition_table_csv=args.definition_table_csv,
        candidate_surface_csv=args.candidate_surface_csv,
        selected_action_surface_csv=args.selected_action_surface_csv,
        summary_by_gamma_dynamic_effort_csv=(
            args.summary_by_gamma_dynamic_effort_csv
        ),
        summary_by_selector_gamma_dynamic_effort_csv=(
            args.summary_by_selector_gamma_dynamic_effort_csv
        ),
        pareto_conflict_summary_csv=args.pareto_conflict_summary_csv,
        comparison_with_step5e_csv=args.comparison_with_step5e_csv,
        key_findings_md=args.key_findings_md,
        robustness_doc_md=args.robustness_doc_md,
        allow_overwrite_result_files=args.allow_overwrite_result_files,
    )

    try:
        result = run_effort_reserve_robustness(config)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"Effort reserve robustness analysis failed: {exc}", file=sys.stderr)
        return 1

    conflict_count = sum(
        1 for row in result.pareto_conflict_rows if row["conflict_flag"]
    )
    dynamic_safe_ratio = _ratio(
        row["dynamic_safe"] for row in result.selected_action_surface_rows
    )
    effort_safe_ratio = _ratio(
        row["normalized_effort_safe"]
        for row in result.selected_action_surface_rows
    )
    joint_safe_ratio = _ratio(
        row["joint_safe_normalized_effort"]
        for row in result.selected_action_surface_rows
    )

    print(f"Closed-loop J/D sweep summary CSV: {args.closed_loop_jd_sweep_summary_csv}")
    print(f"Gamma-sensitive schedules CSV: {args.gamma_sensitive_schedules_csv}")
    print(
        "Step 5E selected-action surface CSV: "
        f"{args.gamma_decomposition_selected_action_surface_csv}"
    )
    print(f"Candidate surface rows: {len(result.candidate_surface_rows)}")
    print(f"Selected-action surface rows: {len(result.selected_action_surface_rows)}")
    print(
        "Pareto conflict groups: "
        f"{conflict_count}/{len(result.pareto_conflict_rows)}"
    )
    print(f"Overall dynamic safe ratio: {dynamic_safe_ratio:.6g}")
    print(f"Overall normalized effort safe ratio: {effort_safe_ratio:.6g}")
    print(f"Overall normalized joint safe ratio: {joint_safe_ratio:.6g}")
    print(f"Source manifest CSV: {args.source_manifest_csv}")
    print(f"Definition table CSV: {args.definition_table_csv}")
    print(f"Candidate surface CSV: {args.candidate_surface_csv}")
    print(f"Selected-action surface CSV: {args.selected_action_surface_csv}")
    print(
        "Summary by gamma_dynamic/gamma_effort CSV: "
        f"{args.summary_by_gamma_dynamic_effort_csv}"
    )
    print(
        "Summary by selector/gamma_dynamic/gamma_effort CSV: "
        f"{args.summary_by_selector_gamma_dynamic_effort_csv}"
    )
    print(f"Pareto conflict summary CSV: {args.pareto_conflict_summary_csv}")
    print(f"Comparison with Step 5E CSV: {args.comparison_with_step5e_csv}")
    print(f"Key findings MD: {args.key_findings_md}")
    print(f"Paper documentation MD: {args.robustness_doc_md}")
    print("MATLAB/Simulink simulations run: 0")
    return 0


def _ratio(values: Sequence[object]) -> float:
    parsed = [bool(value) for value in values]
    return sum(1 for value in parsed if value) / len(parsed) if parsed else float("nan")


if __name__ == "__main__":
    raise SystemExit(main())
