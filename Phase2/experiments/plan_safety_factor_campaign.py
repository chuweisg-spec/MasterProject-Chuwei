#!/usr/bin/env python3
"""Plan the Step 5A minimal safety-factor campaign without running Simulink."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.safety_campaign_plan import (  # noqa: E402
    DEFAULT_BASELINE_TABLE_CSV,
    DEFAULT_CAMPAIGN_DOC_MD,
    DEFAULT_GAMMA_MAPPING_CSV,
    DEFAULT_KEY_FINDINGS_MD,
    DEFAULT_REUSE_MANIFEST_CSV,
    DEFAULT_REUSE_SOURCE_CSV,
    DEFAULT_SCHEDULES_CSV,
    DEFAULT_SOURCE_MANIFEST_CSV,
    DEFAULT_SUMMARY_BY_CONTROLLER_GAMMA_CSV,
    DEFAULT_SUMMARY_BY_SCR_DISTURBANCE_CSV,
    DEFAULT_UNIQUE_SIMULATION_MANIFEST_CSV,
    SafetyCampaignPlanConfig,
    run_safety_campaign_plan,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plan a minimal closed-loop safety-factor campaign from existing "
            "offline schedule and baseline CSVs. This does not run MATLAB or "
            "Simulink."
        ),
    )
    parser.add_argument(
        "--schedules-csv",
        type=Path,
        default=DEFAULT_SCHEDULES_CSV,
        help="Input Step 4 safety-factor schedule CSV.",
    )
    parser.add_argument(
        "--baseline-table-csv",
        type=Path,
        default=DEFAULT_BASELINE_TABLE_CSV,
        help="Input Step 4 safety-factor baseline table CSV.",
    )
    parser.add_argument(
        "--reuse-source-csv",
        type=Path,
        default=DEFAULT_REUSE_SOURCE_CSV,
        help=(
            "Optional existing closed-loop J,D sweep summary used for reuse "
            "matching."
        ),
    )
    parser.add_argument(
        "--source-manifest-csv",
        type=Path,
        default=DEFAULT_SOURCE_MANIFEST_CSV,
        help="Output source manifest CSV.",
    )
    parser.add_argument(
        "--unique-simulation-manifest-csv",
        type=Path,
        default=DEFAULT_UNIQUE_SIMULATION_MANIFEST_CSV,
        help="Output deduplicated unique simulation manifest CSV.",
    )
    parser.add_argument(
        "--gamma-mapping-csv",
        type=Path,
        default=DEFAULT_GAMMA_MAPPING_CSV,
        help="Output mapping from every source row to a unique simulation id.",
    )
    parser.add_argument(
        "--reuse-manifest-csv",
        type=Path,
        default=DEFAULT_REUSE_MANIFEST_CSV,
        help="Output reuse manifest CSV.",
    )
    parser.add_argument(
        "--summary-by-controller-gamma-csv",
        type=Path,
        default=DEFAULT_SUMMARY_BY_CONTROLLER_GAMMA_CSV,
        help="Output planning summary by controller and gamma.",
    )
    parser.add_argument(
        "--summary-by-scr-disturbance-csv",
        type=Path,
        default=DEFAULT_SUMMARY_BY_SCR_DISTURBANCE_CSV,
        help="Output planning summary by SCR and disturbance magnitude.",
    )
    parser.add_argument(
        "--key-findings-md",
        type=Path,
        default=DEFAULT_KEY_FINDINGS_MD,
        help="Output key findings Markdown.",
    )
    parser.add_argument(
        "--campaign-doc-md",
        type=Path,
        default=DEFAULT_CAMPAIGN_DOC_MD,
        help="Output paper-side campaign planning documentation.",
    )
    parser.add_argument(
        "--allow-overwrite-result-files",
        action="store_true",
        help=(
            "Allow overwriting configured Step 5A result files. Default refuses "
            "to overwrite existing result files."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = SafetyCampaignPlanConfig(
        schedules_csv=args.schedules_csv,
        baseline_table_csv=args.baseline_table_csv,
        reuse_source_csv=args.reuse_source_csv,
        source_manifest_csv=args.source_manifest_csv,
        unique_simulation_manifest_csv=args.unique_simulation_manifest_csv,
        gamma_mapping_csv=args.gamma_mapping_csv,
        reuse_manifest_csv=args.reuse_manifest_csv,
        summary_by_controller_gamma_csv=args.summary_by_controller_gamma_csv,
        summary_by_scr_disturbance_csv=args.summary_by_scr_disturbance_csv,
        key_findings_md=args.key_findings_md,
        campaign_doc_md=args.campaign_doc_md,
        allow_overwrite_result_files=args.allow_overwrite_result_files,
    )

    try:
        result = run_safety_campaign_plan(config)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"Safety campaign planning failed: {exc}", file=sys.stderr)
        return 1

    reused_count = sum(
        1
        for row in result.unique_simulation_rows
        if row["can_reuse_existing_closed_loop_sweep_result"]
    )
    new_count = sum(
        1 for row in result.unique_simulation_rows if row["needs_new_simulation"]
    )

    print(f"Schedules CSV: {args.schedules_csv}")
    print(f"Baseline table CSV: {args.baseline_table_csv}")
    print(f"Reuse source CSV: {args.reuse_source_csv}")
    print(f"Planned schedule/baseline rows: {len(result.planned_actions)}")
    print(f"Unique dynamic simulations: {len(result.unique_simulation_rows)}")
    print(f"Reusable simulations: {reused_count}")
    print(f"New simulations needed: {new_count}")
    print(f"Source manifest CSV: {args.source_manifest_csv}")
    print(
        "Unique simulation manifest CSV: "
        f"{args.unique_simulation_manifest_csv}"
    )
    print(f"Gamma mapping CSV: {args.gamma_mapping_csv}")
    print(f"Reuse manifest CSV: {args.reuse_manifest_csv}")
    print(
        "Summary by controller/gamma CSV: "
        f"{args.summary_by_controller_gamma_csv}"
    )
    print(
        "Summary by SCR/disturbance CSV: "
        f"{args.summary_by_scr_disturbance_csv}"
    )
    print(f"Key findings MD: {args.key_findings_md}")
    print(f"Campaign documentation MD: {args.campaign_doc_md}")
    print("MATLAB/Simulink simulations run: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
