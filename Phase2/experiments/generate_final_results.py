#!/usr/bin/env python3
"""Generate Step 17 final tables, figures, and interpretation without MATLAB."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.final_result_analysis import (  # noqa: E402
    DEFAULT_CLOSED_LOOP_CAMPAIGN_SUMMARY_CSV,
    DEFAULT_CLOSED_LOOP_CAMPAIGN_ACTION_LOG_CSV,
    DEFAULT_CLOSED_LOOP_CAMPAIGN_RAW_DIR,
    DEFAULT_CLOSED_LOOP_POLICY_COMPARISON_CSV,
    DEFAULT_D_BOUNDARY_BEST_CSV,
    DEFAULT_D_BOUNDARY_SUMMARY_CSV,
    DEFAULT_FIGURES_DIR,
    DEFAULT_FINAL_CAMPAIGN_INTEGRITY_TABLE_CSV,
    DEFAULT_FINAL_CONTROLLER_TABLE_CSV,
    DEFAULT_FINAL_D_BOUNDARY_TABLE_CSV,
    DEFAULT_FINAL_KEY_FINDINGS_MD,
    DEFAULT_FINAL_OBJECTIVE_DEFINITION_TABLE_CSV,
    DEFAULT_FINAL_OBJECTIVE_TABLE_CSV,
    DEFAULT_FINAL_SCENARIO_WINNER_TABLE_CSV,
    DEFAULT_OBJECTIVE_SENSITIVITY_CSV,
    DEFAULT_POLICY_REFINEMENT_FINDINGS_MD,
    DEFAULT_POLICY_TRANSFER_DIAGNOSTICS_CSV,
    DEFAULT_REFINED_CAMPAIGN_ACTION_LOG_CSV,
    DEFAULT_REFINED_CAMPAIGN_RAW_DIR,
    DEFAULT_REFINED_CAMPAIGN_SUMMARY_CSV,
    DEFAULT_REFINED_POLICY_COMPARISON_CSV,
    FinalResultAnalysisConfig,
    run_final_result_analysis,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate final Step 17 result tables, thesis-ready figures, and "
            "interpretation from existing CSV/JSON artifacts. MATLAB is not started."
        ),
    )
    parser.add_argument(
        "--closed-loop-campaign-summary-csv",
        type=Path,
        default=DEFAULT_CLOSED_LOOP_CAMPAIGN_SUMMARY_CSV,
    )
    parser.add_argument(
        "--closed-loop-policy-comparison-csv",
        type=Path,
        default=DEFAULT_CLOSED_LOOP_POLICY_COMPARISON_CSV,
    )
    parser.add_argument(
        "--refined-campaign-summary-csv",
        type=Path,
        default=DEFAULT_REFINED_CAMPAIGN_SUMMARY_CSV,
    )
    parser.add_argument(
        "--closed-loop-campaign-action-log-csv",
        type=Path,
        default=DEFAULT_CLOSED_LOOP_CAMPAIGN_ACTION_LOG_CSV,
    )
    parser.add_argument(
        "--refined-campaign-action-log-csv",
        type=Path,
        default=DEFAULT_REFINED_CAMPAIGN_ACTION_LOG_CSV,
    )
    parser.add_argument(
        "--refined-policy-comparison-csv",
        type=Path,
        default=DEFAULT_REFINED_POLICY_COMPARISON_CSV,
    )
    parser.add_argument(
        "--objective-sensitivity-csv",
        type=Path,
        default=DEFAULT_OBJECTIVE_SENSITIVITY_CSV,
    )
    parser.add_argument(
        "--d-boundary-summary-csv",
        type=Path,
        default=DEFAULT_D_BOUNDARY_SUMMARY_CSV,
    )
    parser.add_argument(
        "--d-boundary-best-csv",
        type=Path,
        default=DEFAULT_D_BOUNDARY_BEST_CSV,
    )
    parser.add_argument(
        "--policy-transfer-diagnostics-csv",
        type=Path,
        default=DEFAULT_POLICY_TRANSFER_DIAGNOSTICS_CSV,
    )
    parser.add_argument(
        "--policy-refinement-findings-md",
        type=Path,
        default=DEFAULT_POLICY_REFINEMENT_FINDINGS_MD,
    )
    parser.add_argument(
        "--final-controller-table-csv",
        type=Path,
        default=DEFAULT_FINAL_CONTROLLER_TABLE_CSV,
    )
    parser.add_argument(
        "--final-objective-table-csv",
        type=Path,
        default=DEFAULT_FINAL_OBJECTIVE_TABLE_CSV,
    )
    parser.add_argument(
        "--final-d-boundary-table-csv",
        type=Path,
        default=DEFAULT_FINAL_D_BOUNDARY_TABLE_CSV,
    )
    parser.add_argument(
        "--final-campaign-integrity-table-csv",
        type=Path,
        default=DEFAULT_FINAL_CAMPAIGN_INTEGRITY_TABLE_CSV,
    )
    parser.add_argument(
        "--final-scenario-winner-table-csv",
        type=Path,
        default=DEFAULT_FINAL_SCENARIO_WINNER_TABLE_CSV,
    )
    parser.add_argument(
        "--final-objective-definition-table-csv",
        type=Path,
        default=DEFAULT_FINAL_OBJECTIVE_DEFINITION_TABLE_CSV,
    )
    parser.add_argument(
        "--final-key-findings-md",
        type=Path,
        default=DEFAULT_FINAL_KEY_FINDINGS_MD,
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
    )
    parser.add_argument(
        "--closed-loop-campaign-raw-dir",
        type=Path,
        default=DEFAULT_CLOSED_LOOP_CAMPAIGN_RAW_DIR,
    )
    parser.add_argument(
        "--refined-campaign-raw-dir",
        type=Path,
        default=DEFAULT_REFINED_CAMPAIGN_RAW_DIR,
    )
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> FinalResultAnalysisConfig:
    return FinalResultAnalysisConfig(
        closed_loop_campaign_summary_csv=args.closed_loop_campaign_summary_csv,
        closed_loop_policy_comparison_csv=args.closed_loop_policy_comparison_csv,
        refined_campaign_summary_csv=args.refined_campaign_summary_csv,
        closed_loop_campaign_action_log_csv=args.closed_loop_campaign_action_log_csv,
        refined_campaign_action_log_csv=args.refined_campaign_action_log_csv,
        refined_policy_comparison_csv=args.refined_policy_comparison_csv,
        objective_sensitivity_csv=args.objective_sensitivity_csv,
        d_boundary_summary_csv=args.d_boundary_summary_csv,
        d_boundary_best_csv=args.d_boundary_best_csv,
        policy_transfer_diagnostics_csv=args.policy_transfer_diagnostics_csv,
        policy_refinement_findings_md=args.policy_refinement_findings_md,
        final_controller_table_csv=args.final_controller_table_csv,
        final_objective_table_csv=args.final_objective_table_csv,
        final_d_boundary_table_csv=args.final_d_boundary_table_csv,
        final_campaign_integrity_table_csv=args.final_campaign_integrity_table_csv,
        final_scenario_winner_table_csv=args.final_scenario_winner_table_csv,
        final_objective_definition_table_csv=args.final_objective_definition_table_csv,
        final_key_findings_md=args.final_key_findings_md,
        figures_dir=args.figures_dir,
        closed_loop_campaign_raw_dir=args.closed_loop_campaign_raw_dir,
        refined_campaign_raw_dir=args.refined_campaign_raw_dir,
        project_dir=PROJECT_DIR,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = run_final_result_analysis(config_from_args(args))
    except (FileNotFoundError, ValueError) as exc:
        print(f"Final result generation failed: {exc}", file=sys.stderr)
        return 1

    print(f"Controller comparison table: {args.final_controller_table_csv}")
    print(f"Objective sensitivity table: {args.final_objective_table_csv}")
    print(f"D-boundary table: {args.final_d_boundary_table_csv}")
    print(f"Campaign integrity table: {args.final_campaign_integrity_table_csv}")
    print(f"Scenario winner table: {args.final_scenario_winner_table_csv}")
    print(f"Objective definition table: {args.final_objective_definition_table_csv}")
    print(f"Final key findings: {args.final_key_findings_md}")
    print(f"Figures directory: {args.figures_dir}")
    for path in result.figure_paths:
        print(f"Figure: {path}")
    for message in result.warning_messages:
        print(f"Warning: {message}")
    print("MATLAB was not started.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
