#!/usr/bin/env python3
"""Re-score the closed-loop J,D sweep under Step 16E objective presets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.closed_loop_diagnostics import DEFAULT_JD_SWEEP_SUMMARY_CSV  # noqa: E402
from vsm_sim.closed_loop_policy_refinement import (  # noqa: E402
    DEFAULT_OBJECTIVE_SENSITIVITY_CSV,
    DEFAULT_POLICY_REFINEMENT_FINDINGS_MD,
    DEFAULT_POLICY_TRANSFER_DIAGNOSTICS_CSV,
    run_objective_sensitivity_analysis,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Re-score existing closed-loop J,D sweep rows under alternate "
            "objective weights. This analysis does not start MATLAB."
        ),
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=DEFAULT_JD_SWEEP_SUMMARY_CSV,
        help="Closed-loop J,D sweep summary CSV.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OBJECTIVE_SENSITIVITY_CSV,
        help="Output objective sensitivity CSV.",
    )
    parser.add_argument(
        "--findings-md",
        type=Path,
        default=DEFAULT_POLICY_REFINEMENT_FINDINGS_MD,
        help="Output Step 16E key-findings Markdown.",
    )
    parser.add_argument(
        "--transfer-diagnostics-csv",
        type=Path,
        default=DEFAULT_POLICY_TRANSFER_DIAGNOSTICS_CSV,
        help="Existing Step 16D transfer diagnostics CSV used for findings context.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = run_objective_sensitivity_analysis(
            input_csv=args.input_csv,
            output_csv=args.output_csv,
            findings_md=args.findings_md,
            transfer_diagnostics_csv=args.transfer_diagnostics_csv,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Objective sensitivity analysis failed: {exc}", file=sys.stderr)
        return 1

    print(f"Objective sensitivity CSV: {args.output_csv}")
    print(f"Key findings Markdown: {args.findings_md}")
    for preset, counts in result.preset_counts.items():
        print(
            f"{preset}: rows={counts['rows']} "
            f"baseline_near_optimal={counts['baseline_near_optimal']} "
            f"changed_from_current={counts['changed']}"
        )
    print("MATLAB was not started.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
