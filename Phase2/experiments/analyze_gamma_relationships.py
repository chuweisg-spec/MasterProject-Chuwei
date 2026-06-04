#!/usr/bin/env python3
"""Run Step 6A gamma relationship analysis from existing result tables only."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.gamma_relationship_analysis import (  # noqa: E402
    DEFAULT_ACTION_MONOTONICITY_SUMMARY_CSV,
    DEFAULT_ACTION_TRANSITION_BY_SCENARIO_CSV,
    DEFAULT_ACTION_TRANSITION_SUMMARY_CSV,
    DEFAULT_DECISION_LOG_MD,
    DEFAULT_EFFORT_RESERVE_SELECTED_ACTION_SURFACE_CSV,
    DEFAULT_FINAL_CLAIM_EVIDENCE_MATRIX_MD,
    DEFAULT_FINAL_STORYLINE_MD,
    DEFAULT_GAMMA_RELATIONSHIP_ANALYSIS_MD,
    DEFAULT_GAMMA_SENSITIVE_SCHEDULES_CSV,
    DEFAULT_GAMMA_TRADEOFF_ACTION_SENSITIVITY_SUMMARY_CSV,
    DEFAULT_GAMMA_TRADEOFF_EVALUATED_RESULTS_CSV,
    DEFAULT_GAMMA_TRADEOFF_PAIRWISE_VS_GAMMA1_CSV,
    DEFAULT_KEY_FINDINGS_MD,
    DEFAULT_MEDIATION_SUMMARY_CSV,
    DEFAULT_PERFORMANCE_SLOPE_SUMMARY_CSV,
    DEFAULT_PHYSICAL_EFFORT_SELECTED_ACTION_SURFACE_CSV,
    DEFAULT_PHYSICAL_EFFORT_TRACE_METRICS_CSV,
    DEFAULT_PHYSICAL_PROXY_FINAL_CLAIM_RECOMMENDATION_MD,
    DEFAULT_PHYSICAL_PROXY_SELECTED_ACTION_TRENDS_BY_GAMMA_CSV,
    DEFAULT_PHYSICAL_PROXY_TRADEOFF_SUPPORT_MATRIX_CSV,
    DEFAULT_PROXY_CATEGORY_RELATIONSHIP_SUMMARY_CSV,
    DEFAULT_PROXY_SLOPE_SUMMARY_CSV,
    DEFAULT_REGIME_SUMMARY_BY_SCR_DISTURBANCE_CSV,
    DEFAULT_RESULT_BOUNDARIES_MD,
    DEFAULT_SOURCE_MANIFEST_CSV,
    DEFAULT_SURROGATE_EVIDENCE_AUDIT_MD,
    DEFAULT_SURROGATE_GAMMA_EVALUATED_RESULTS_CSV,
    DEFAULT_SURROGATE_GAMMA_PHYSICAL_PROXY_SUMMARY_CSV,
    DEFAULT_SURROGATE_GAMMA_ROBUSTNESS_KEY_FINDINGS_MD,
    DEFAULT_SURROGATE_GAMMA_TRADEOFF_SUMMARY_CSV,
    DEFAULT_SURROGATE_RELATIONSHIP_CONSISTENCY_CSV,
    DEFAULT_THRESHOLD_KNEE_SUMMARY_CSV,
    DEFAULT_SELECTOR_TYPES,
    GammaRelationshipAnalysisConfig,
    run_gamma_relationship_analysis,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Characterize the gamma -> action -> performance -> physical proxy "
            "relationship using existing Step 5 result files only."
        ),
    )
    parser.add_argument("--gamma-sensitive-schedules-csv", type=Path, default=DEFAULT_GAMMA_SENSITIVE_SCHEDULES_CSV)
    parser.add_argument("--gamma-tradeoff-evaluated-results-csv", type=Path, default=DEFAULT_GAMMA_TRADEOFF_EVALUATED_RESULTS_CSV)
    parser.add_argument("--gamma-tradeoff-pairwise-vs-gamma1-csv", type=Path, default=DEFAULT_GAMMA_TRADEOFF_PAIRWISE_VS_GAMMA1_CSV)
    parser.add_argument("--gamma-tradeoff-action-sensitivity-summary-csv", type=Path, default=DEFAULT_GAMMA_TRADEOFF_ACTION_SENSITIVITY_SUMMARY_CSV)
    parser.add_argument("--effort-reserve-selected-action-surface-csv", type=Path, default=DEFAULT_EFFORT_RESERVE_SELECTED_ACTION_SURFACE_CSV)
    parser.add_argument("--physical-effort-selected-action-surface-csv", type=Path, default=DEFAULT_PHYSICAL_EFFORT_SELECTED_ACTION_SURFACE_CSV)
    parser.add_argument("--physical-effort-trace-metrics-csv", type=Path, default=DEFAULT_PHYSICAL_EFFORT_TRACE_METRICS_CSV)
    parser.add_argument("--physical-proxy-selected-action-trends-by-gamma-csv", type=Path, default=DEFAULT_PHYSICAL_PROXY_SELECTED_ACTION_TRENDS_BY_GAMMA_CSV)
    parser.add_argument("--physical-proxy-tradeoff-support-matrix-csv", type=Path, default=DEFAULT_PHYSICAL_PROXY_TRADEOFF_SUPPORT_MATRIX_CSV)
    parser.add_argument("--physical-proxy-final-claim-recommendation-md", type=Path, default=DEFAULT_PHYSICAL_PROXY_FINAL_CLAIM_RECOMMENDATION_MD)
    parser.add_argument("--surrogate-gamma-evaluated-results-csv", type=Path, default=DEFAULT_SURROGATE_GAMMA_EVALUATED_RESULTS_CSV)
    parser.add_argument("--surrogate-gamma-tradeoff-summary-csv", type=Path, default=DEFAULT_SURROGATE_GAMMA_TRADEOFF_SUMMARY_CSV)
    parser.add_argument("--surrogate-gamma-physical-proxy-summary-csv", type=Path, default=DEFAULT_SURROGATE_GAMMA_PHYSICAL_PROXY_SUMMARY_CSV)
    parser.add_argument("--surrogate-gamma-robustness-key-findings-md", type=Path, default=DEFAULT_SURROGATE_GAMMA_ROBUSTNESS_KEY_FINDINGS_MD)
    parser.add_argument("--source-manifest-csv", type=Path, default=DEFAULT_SOURCE_MANIFEST_CSV)
    parser.add_argument("--action-transition-summary-csv", type=Path, default=DEFAULT_ACTION_TRANSITION_SUMMARY_CSV)
    parser.add_argument("--action-transition-by-selector-scenario-csv", type=Path, default=DEFAULT_ACTION_TRANSITION_BY_SCENARIO_CSV)
    parser.add_argument("--action-monotonicity-summary-csv", type=Path, default=DEFAULT_ACTION_MONOTONICITY_SUMMARY_CSV)
    parser.add_argument("--performance-slope-summary-csv", type=Path, default=DEFAULT_PERFORMANCE_SLOPE_SUMMARY_CSV)
    parser.add_argument("--proxy-slope-summary-csv", type=Path, default=DEFAULT_PROXY_SLOPE_SUMMARY_CSV)
    parser.add_argument("--threshold-knee-summary-csv", type=Path, default=DEFAULT_THRESHOLD_KNEE_SUMMARY_CSV)
    parser.add_argument("--mediation-summary-csv", type=Path, default=DEFAULT_MEDIATION_SUMMARY_CSV)
    parser.add_argument("--regime-summary-by-scr-disturbance-csv", type=Path, default=DEFAULT_REGIME_SUMMARY_BY_SCR_DISTURBANCE_CSV)
    parser.add_argument("--proxy-category-relationship-summary-csv", type=Path, default=DEFAULT_PROXY_CATEGORY_RELATIONSHIP_SUMMARY_CSV)
    parser.add_argument("--surrogate-relationship-consistency-csv", type=Path, default=DEFAULT_SURROGATE_RELATIONSHIP_CONSISTENCY_CSV)
    parser.add_argument("--key-findings-md", type=Path, default=DEFAULT_KEY_FINDINGS_MD)
    parser.add_argument("--gamma-relationship-analysis-md", type=Path, default=DEFAULT_GAMMA_RELATIONSHIP_ANALYSIS_MD)
    parser.add_argument("--final-claim-evidence-matrix-md", type=Path, default=DEFAULT_FINAL_CLAIM_EVIDENCE_MATRIX_MD)
    parser.add_argument("--final-storyline-md", type=Path, default=DEFAULT_FINAL_STORYLINE_MD)
    parser.add_argument("--result-boundaries-md", type=Path, default=DEFAULT_RESULT_BOUNDARIES_MD)
    parser.add_argument("--surrogate-evidence-audit-md", type=Path, default=DEFAULT_SURROGATE_EVIDENCE_AUDIT_MD)
    parser.add_argument("--decision-log-md", type=Path, default=DEFAULT_DECISION_LOG_MD)
    parser.add_argument(
        "--selector-type",
        action="append",
        choices=DEFAULT_SELECTOR_TYPES,
        default=None,
        help="Selector type to include. May be repeated. Defaults to all Step 5C gamma-sensitive selectors.",
    )
    parser.add_argument(
        "--allow-overwrite-result-files",
        action="store_true",
        help="Allow overwriting configured Step 6A outputs.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    selector_types = tuple(args.selector_type) if args.selector_type else DEFAULT_SELECTOR_TYPES
    config = GammaRelationshipAnalysisConfig(
        gamma_sensitive_schedules_csv=args.gamma_sensitive_schedules_csv,
        gamma_tradeoff_evaluated_results_csv=args.gamma_tradeoff_evaluated_results_csv,
        gamma_tradeoff_pairwise_vs_gamma1_csv=args.gamma_tradeoff_pairwise_vs_gamma1_csv,
        gamma_tradeoff_action_sensitivity_summary_csv=args.gamma_tradeoff_action_sensitivity_summary_csv,
        effort_reserve_selected_action_surface_csv=args.effort_reserve_selected_action_surface_csv,
        physical_effort_selected_action_surface_csv=args.physical_effort_selected_action_surface_csv,
        physical_effort_trace_metrics_csv=args.physical_effort_trace_metrics_csv,
        physical_proxy_selected_action_trends_by_gamma_csv=args.physical_proxy_selected_action_trends_by_gamma_csv,
        physical_proxy_tradeoff_support_matrix_csv=args.physical_proxy_tradeoff_support_matrix_csv,
        physical_proxy_final_claim_recommendation_md=args.physical_proxy_final_claim_recommendation_md,
        surrogate_gamma_evaluated_results_csv=args.surrogate_gamma_evaluated_results_csv,
        surrogate_gamma_tradeoff_summary_csv=args.surrogate_gamma_tradeoff_summary_csv,
        surrogate_gamma_physical_proxy_summary_csv=args.surrogate_gamma_physical_proxy_summary_csv,
        surrogate_gamma_robustness_key_findings_md=args.surrogate_gamma_robustness_key_findings_md,
        source_manifest_csv=args.source_manifest_csv,
        action_transition_summary_csv=args.action_transition_summary_csv,
        action_transition_by_selector_scenario_csv=args.action_transition_by_selector_scenario_csv,
        action_monotonicity_summary_csv=args.action_monotonicity_summary_csv,
        performance_slope_summary_csv=args.performance_slope_summary_csv,
        proxy_slope_summary_csv=args.proxy_slope_summary_csv,
        threshold_knee_summary_csv=args.threshold_knee_summary_csv,
        mediation_summary_csv=args.mediation_summary_csv,
        regime_summary_by_scr_disturbance_csv=args.regime_summary_by_scr_disturbance_csv,
        proxy_category_relationship_summary_csv=args.proxy_category_relationship_summary_csv,
        surrogate_relationship_consistency_csv=args.surrogate_relationship_consistency_csv,
        key_findings_md=args.key_findings_md,
        gamma_relationship_analysis_md=args.gamma_relationship_analysis_md,
        final_claim_evidence_matrix_md=args.final_claim_evidence_matrix_md,
        final_storyline_md=args.final_storyline_md,
        result_boundaries_md=args.result_boundaries_md,
        surrogate_evidence_audit_md=args.surrogate_evidence_audit_md,
        decision_log_md=args.decision_log_md,
        selector_types=selector_types,
        allow_overwrite_result_files=args.allow_overwrite_result_files,
    )
    try:
        result = run_gamma_relationship_analysis(config)
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"Gamma relationship analysis failed: {exc}", file=sys.stderr)
        return 1

    print(f"Enriched lookup rows: {len(result.enriched_lookup_rows)}")
    print(f"Action transition scenario rows: {len(result.action_transition_by_scenario_rows)}")
    print(f"Action transition selector rows: {len(result.action_transition_summary_rows)}")
    print(f"Monotonicity rows: {len(result.action_monotonicity_rows)}")
    print(f"Performance slope rows: {len(result.performance_slope_rows)}")
    print(f"Proxy slope rows: {len(result.proxy_slope_rows)}")
    print(f"Threshold/knee rows: {len(result.threshold_knee_rows)}")
    print(f"Mediation rows: {len(result.mediation_rows)}")
    print(f"Regime rows: {len(result.regime_rows)}")
    print(f"Proxy category rows: {len(result.proxy_category_rows)}")
    print(f"Surrogate consistency rows: {len(result.surrogate_consistency_rows)}")
    print(f"Source manifest CSV: {args.source_manifest_csv}")
    print(f"Key findings MD: {args.key_findings_md}")
    print("MATLAB/Simulink simulations run: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
