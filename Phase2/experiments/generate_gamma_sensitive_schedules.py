#!/usr/bin/env python3
"""Generate Step 5C gamma-sensitive offline schedules.

The script uses only existing closed-loop J/D sweep summary data. It does not
run MATLAB/Simulink.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.gamma_sensitive_selector import (  # noqa: E402
    DEFAULT_ACTION_SENSITIVITY_CSV,
    DEFAULT_CANDIDATES_CSV,
    DEFAULT_CONSTRAINT_DETAILS_CSV,
    DEFAULT_GAMMAS,
    DEFAULT_KEY_FINDINGS_MD,
    DEFAULT_SCHEDULES_CSV,
    DEFAULT_SELECTOR_TYPES,
    DEFAULT_SOURCE_CSV,
    DEFAULT_SOURCE_MANIFEST_CSV,
    DEFAULT_SUMMARY_BY_DISTURBANCE_GAMMA_CSV,
    DEFAULT_SUMMARY_BY_GAMMA_CSV,
    DEFAULT_SUMMARY_BY_SCR_GAMMA_CSV,
    GammaSensitiveGenerationConfig,
    run_gamma_sensitive_schedule_generation,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate gamma-sensitive offline J,D schedules from an existing "
            "closed-loop sweep CSV. This does not run MATLAB or Simulink."
        ),
    )
    parser.add_argument(
        "--source-csv",
        type=Path,
        default=DEFAULT_SOURCE_CSV,
        help="Primary case-level closed-loop J,D sweep CSV.",
    )
    parser.add_argument(
        "--gamma",
        action="append",
        type=float,
        default=None,
        help=(
            "Safety factor to evaluate. May be repeated. Defaults to "
            f"{', '.join(str(value) for value in DEFAULT_GAMMAS)}."
        ),
    )
    parser.add_argument(
        "--source-manifest-csv",
        type=Path,
        default=DEFAULT_SOURCE_MANIFEST_CSV,
        help="Output source manifest CSV.",
    )
    parser.add_argument(
        "--candidates-csv",
        type=Path,
        default=DEFAULT_CANDIDATES_CSV,
        help="Output candidate diagnostics CSV.",
    )
    parser.add_argument(
        "--schedules-csv",
        type=Path,
        default=DEFAULT_SCHEDULES_CSV,
        help="Output selected gamma-sensitive schedules CSV.",
    )
    parser.add_argument(
        "--constraint-details-csv",
        type=Path,
        default=DEFAULT_CONSTRAINT_DETAILS_CSV,
        help="Output per-constraint candidate diagnostics CSV.",
    )
    parser.add_argument(
        "--summary-by-gamma-csv",
        type=Path,
        default=DEFAULT_SUMMARY_BY_GAMMA_CSV,
        help="Output summary by gamma and selector type.",
    )
    parser.add_argument(
        "--summary-by-scr-gamma-csv",
        type=Path,
        default=DEFAULT_SUMMARY_BY_SCR_GAMMA_CSV,
        help="Output summary by SCR, gamma, and selector type.",
    )
    parser.add_argument(
        "--summary-by-disturbance-gamma-csv",
        type=Path,
        default=DEFAULT_SUMMARY_BY_DISTURBANCE_GAMMA_CSV,
        help="Output summary by disturbance, gamma, and selector type.",
    )
    parser.add_argument(
        "--action-sensitivity-csv",
        type=Path,
        default=DEFAULT_ACTION_SENSITIVITY_CSV,
        help="Output action sensitivity summary CSV.",
    )
    parser.add_argument(
        "--key-findings-md",
        type=Path,
        default=DEFAULT_KEY_FINDINGS_MD,
        help="Output key findings Markdown.",
    )
    parser.add_argument(
        "--selector-type",
        action="append",
        choices=DEFAULT_SELECTOR_TYPES,
        default=None,
        help=(
            "Selector variant to run. May be repeated. Defaults to all Step "
            "5C gamma-sensitive variants."
        ),
    )
    parser.add_argument(
        "--allow-overwrite-result-files",
        action="store_true",
        help="Allow overwriting configured Step 5C output files.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    gammas = tuple(args.gamma) if args.gamma else DEFAULT_GAMMAS
    selector_types = (
        tuple(args.selector_type) if args.selector_type else DEFAULT_SELECTOR_TYPES
    )
    config = GammaSensitiveGenerationConfig(
        source_csv=args.source_csv,
        gammas=gammas,
        selector_types=selector_types,
        source_manifest_csv=args.source_manifest_csv,
        candidates_csv=args.candidates_csv,
        schedules_csv=args.schedules_csv,
        constraint_details_csv=args.constraint_details_csv,
        summary_by_gamma_csv=args.summary_by_gamma_csv,
        summary_by_scr_gamma_csv=args.summary_by_scr_gamma_csv,
        summary_by_disturbance_gamma_csv=args.summary_by_disturbance_gamma_csv,
        action_sensitivity_csv=args.action_sensitivity_csv,
        key_findings_md=args.key_findings_md,
        allow_overwrite_result_files=args.allow_overwrite_result_files,
    )

    try:
        result = run_gamma_sensitive_schedule_generation(config)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"Gamma-sensitive schedule generation failed: {exc}", file=sys.stderr)
        return 1

    safe_schedule_count = sum(
        1 for row in result.schedule_rows if row["selected_overall_safe"]
    )
    fallback_count = sum(1 for row in result.schedule_rows if row["fallback_used"])
    changed_groups = sum(
        1
        for row in result.action_sensitivity_rows
        if row["gamma_changed_action"]
    )

    print(f"Source CSV: {args.source_csv}")
    print(f"Required columns present: {result.validation.compatible}")
    print(f"Performance score column: {result.validation.score_column}")
    print(f"Source rows: {result.validation.row_count}")
    print(f"Schedule rows: {len(result.schedule_rows)}")
    print(f"Candidate diagnostic rows: {len(result.candidate_rows)}")
    print(f"Constraint detail rows: {len(result.constraint_detail_rows)}")
    print(f"Safe selected schedule rows: {safe_schedule_count}")
    print(f"Fallback schedule rows: {fallback_count}")
    print(f"Action-sensitive selector/scenario groups: {changed_groups}")
    print(f"Source manifest CSV: {args.source_manifest_csv}")
    print(f"Candidates CSV: {args.candidates_csv}")
    print(f"Schedules CSV: {args.schedules_csv}")
    print(f"Constraint details CSV: {args.constraint_details_csv}")
    print(f"Summary by gamma CSV: {args.summary_by_gamma_csv}")
    print(f"Summary by SCR/gamma CSV: {args.summary_by_scr_gamma_csv}")
    print(
        "Summary by disturbance/gamma CSV: "
        f"{args.summary_by_disturbance_gamma_csv}"
    )
    print(f"Action sensitivity CSV: {args.action_sensitivity_csv}")
    print(f"Key findings MD: {args.key_findings_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
