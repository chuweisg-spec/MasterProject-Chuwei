#!/usr/bin/env python3
"""Evaluate Step 5E decomposed gamma trade-off surfaces.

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

from vsm_sim.gamma_decomposition_analysis import (  # noqa: E402
    DEFAULT_CANDIDATE_SURFACE_CSV,
    DEFAULT_CLOSED_LOOP_JD_SWEEP_SUMMARY_CSV,
    DEFAULT_CONSTRAINT_TAXONOMY_CSV,
    DEFAULT_DOC_MD,
    DEFAULT_GAMMA_DYNAMIC_VALUES,
    DEFAULT_GAMMA_EFFORT_VALUES,
    DEFAULT_GAMMA_SENSITIVE_CANDIDATES_CSV,
    DEFAULT_GAMMA_SENSITIVE_SCHEDULES_CSV,
    DEFAULT_GAMMA_TRADEOFF_ABLATION_RESULTS_CSV,
    DEFAULT_GAMMA_TRADEOFF_CONSTRAINT_DETAILS_CSV,
    DEFAULT_GAMMA_TRADEOFF_EVALUATED_RESULTS_CSV,
    DEFAULT_KEY_FINDINGS_MD,
    DEFAULT_PAIRWISE_VS_SCALAR_GAMMA_CSV,
    DEFAULT_PARETO_CONFLICT_SUMMARY_CSV,
    DEFAULT_SELECTED_ACTION_SURFACE_CSV,
    DEFAULT_SOURCE_MANIFEST_CSV,
    DEFAULT_SUMMARY_BY_DISTURBANCE_GAMMA_DYNAMIC_EFFORT_CSV,
    DEFAULT_SUMMARY_BY_GAMMA_DYNAMIC_EFFORT_CSV,
    DEFAULT_SUMMARY_BY_SCR_GAMMA_DYNAMIC_EFFORT_CSV,
    DEFAULT_SUMMARY_BY_SELECTOR_GAMMA_DYNAMIC_EFFORT_CSV,
    GammaDecompositionAnalysisConfig,
    run_gamma_decomposition_analysis,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build Step 5E decomposed gamma_dynamic/gamma_effort surfaces from "
            "existing closed-loop sweep, Step 5C schedule, and Step 5D scalar "
            "gamma result CSVs."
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
        "--gamma-sensitive-candidates-csv",
        type=Path,
        default=DEFAULT_GAMMA_SENSITIVE_CANDIDATES_CSV,
        help="Input Step 5C candidate diagnostics CSV.",
    )
    parser.add_argument(
        "--gamma-tradeoff-evaluated-results-csv",
        type=Path,
        default=DEFAULT_GAMMA_TRADEOFF_EVALUATED_RESULTS_CSV,
        help="Input Step 5D scalar-gamma evaluated results CSV.",
    )
    parser.add_argument(
        "--gamma-tradeoff-ablation-results-csv",
        type=Path,
        default=DEFAULT_GAMMA_TRADEOFF_ABLATION_RESULTS_CSV,
        help="Input Step 5D scalar-gamma ablation results CSV.",
    )
    parser.add_argument(
        "--gamma-tradeoff-constraint-details-csv",
        type=Path,
        default=DEFAULT_GAMMA_TRADEOFF_CONSTRAINT_DETAILS_CSV,
        help="Input Step 5D scalar-gamma constraint details CSV.",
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
            "Action-effort safety factor. May be repeated. Defaults to "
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
        "--constraint-taxonomy-csv",
        type=Path,
        default=DEFAULT_CONSTRAINT_TAXONOMY_CSV,
        help="Output decomposed constraint taxonomy CSV.",
    )
    parser.add_argument(
        "--candidate-surface-csv",
        type=Path,
        default=DEFAULT_CANDIDATE_SURFACE_CSV,
        help="Output candidate-level 2D gamma surface CSV.",
    )
    parser.add_argument(
        "--selected-action-surface-csv",
        type=Path,
        default=DEFAULT_SELECTED_ACTION_SURFACE_CSV,
        help="Output selected-action 2D gamma surface CSV.",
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
        "--summary-by-scr-gamma-dynamic-effort-csv",
        type=Path,
        default=DEFAULT_SUMMARY_BY_SCR_GAMMA_DYNAMIC_EFFORT_CSV,
        help="Output summary grouped by SCR and 2D gamma.",
    )
    parser.add_argument(
        "--summary-by-disturbance-gamma-dynamic-effort-csv",
        type=Path,
        default=DEFAULT_SUMMARY_BY_DISTURBANCE_GAMMA_DYNAMIC_EFFORT_CSV,
        help="Output summary grouped by disturbance magnitude and 2D gamma.",
    )
    parser.add_argument(
        "--pareto-conflict-summary-csv",
        type=Path,
        default=DEFAULT_PARETO_CONFLICT_SUMMARY_CSV,
        help="Output Pareto conflict summary CSV.",
    )
    parser.add_argument(
        "--pairwise-vs-scalar-gamma-csv",
        type=Path,
        default=DEFAULT_PAIRWISE_VS_SCALAR_GAMMA_CSV,
        help="Output decomposed-vs-scalar gamma pairwise comparison CSV.",
    )
    parser.add_argument(
        "--key-findings-md",
        type=Path,
        default=DEFAULT_KEY_FINDINGS_MD,
        help="Output Step 5E key findings Markdown.",
    )
    parser.add_argument(
        "--decomposition-doc-md",
        type=Path,
        default=DEFAULT_DOC_MD,
        help="Output paper-side Step 5E documentation Markdown.",
    )
    parser.add_argument(
        "--allow-overwrite-result-files",
        action="store_true",
        help="Allow overwriting configured Step 5E output files.",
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
    config = GammaDecompositionAnalysisConfig(
        closed_loop_jd_sweep_summary_csv=args.closed_loop_jd_sweep_summary_csv,
        gamma_sensitive_schedules_csv=args.gamma_sensitive_schedules_csv,
        gamma_sensitive_candidates_csv=args.gamma_sensitive_candidates_csv,
        gamma_tradeoff_evaluated_results_csv=(
            args.gamma_tradeoff_evaluated_results_csv
        ),
        gamma_tradeoff_ablation_results_csv=args.gamma_tradeoff_ablation_results_csv,
        gamma_tradeoff_constraint_details_csv=(
            args.gamma_tradeoff_constraint_details_csv
        ),
        gamma_dynamic_values=gamma_dynamic_values,
        gamma_effort_values=gamma_effort_values,
        source_manifest_csv=args.source_manifest_csv,
        constraint_taxonomy_csv=args.constraint_taxonomy_csv,
        candidate_surface_csv=args.candidate_surface_csv,
        selected_action_surface_csv=args.selected_action_surface_csv,
        summary_by_gamma_dynamic_effort_csv=(
            args.summary_by_gamma_dynamic_effort_csv
        ),
        summary_by_selector_gamma_dynamic_effort_csv=(
            args.summary_by_selector_gamma_dynamic_effort_csv
        ),
        summary_by_scr_gamma_dynamic_effort_csv=(
            args.summary_by_scr_gamma_dynamic_effort_csv
        ),
        summary_by_disturbance_gamma_dynamic_effort_csv=(
            args.summary_by_disturbance_gamma_dynamic_effort_csv
        ),
        pareto_conflict_summary_csv=args.pareto_conflict_summary_csv,
        pairwise_vs_scalar_gamma_csv=args.pairwise_vs_scalar_gamma_csv,
        key_findings_md=args.key_findings_md,
        decomposition_doc_md=args.decomposition_doc_md,
        allow_overwrite_result_files=args.allow_overwrite_result_files,
    )

    try:
        result = run_gamma_decomposition_analysis(config)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"Gamma decomposition analysis failed: {exc}", file=sys.stderr)
        return 1

    conflict_count = sum(
        1 for row in result.pareto_conflict_rows if row["conflict_flag"]
    )
    dynamic_safe_ratio = _ratio(
        row["dynamic_safe"] for row in result.selected_action_surface_rows
    )
    action_safe_ratio = _ratio(
        row["action_effort_safe"] for row in result.selected_action_surface_rows
    )
    joint_safe_ratio = _ratio(
        row["joint_safe"] for row in result.selected_action_surface_rows
    )

    print(f"Closed-loop J/D sweep summary CSV: {args.closed_loop_jd_sweep_summary_csv}")
    print(f"Gamma-sensitive schedules CSV: {args.gamma_sensitive_schedules_csv}")
    print(f"Scalar gamma evaluated results CSV: {args.gamma_tradeoff_evaluated_results_csv}")
    print(f"Constraint taxonomy rows: {len(result.constraint_taxonomy_rows)}")
    print(f"Candidate surface rows: {len(result.candidate_surface_rows)}")
    print(f"Selected-action surface rows: {len(result.selected_action_surface_rows)}")
    print(f"Pairwise scalar comparison rows: {len(result.pairwise_vs_scalar_gamma_rows)}")
    print(
        "Pareto conflict groups: "
        f"{conflict_count}/{len(result.pareto_conflict_rows)}"
    )
    print(f"Overall dynamic safe ratio: {dynamic_safe_ratio:.6g}")
    print(f"Overall action-effort safe ratio: {action_safe_ratio:.6g}")
    print(f"Overall joint safe ratio: {joint_safe_ratio:.6g}")
    print(f"Source manifest CSV: {args.source_manifest_csv}")
    print(f"Constraint taxonomy CSV: {args.constraint_taxonomy_csv}")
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
    print(
        "Summary by SCR/gamma_dynamic/gamma_effort CSV: "
        f"{args.summary_by_scr_gamma_dynamic_effort_csv}"
    )
    print(
        "Summary by disturbance/gamma_dynamic/gamma_effort CSV: "
        f"{args.summary_by_disturbance_gamma_dynamic_effort_csv}"
    )
    print(f"Pareto conflict summary CSV: {args.pareto_conflict_summary_csv}")
    print(f"Pairwise vs scalar gamma CSV: {args.pairwise_vs_scalar_gamma_csv}")
    print(f"Key findings MD: {args.key_findings_md}")
    print(f"Paper documentation MD: {args.decomposition_doc_md}")
    print("MATLAB/Simulink simulations run: 0")
    return 0


def _ratio(values: Sequence[object]) -> float:
    parsed = [bool(value) for value in values]
    return sum(1 for value in parsed if value) / len(parsed) if parsed else float("nan")


if __name__ == "__main__":
    raise SystemExit(main())
