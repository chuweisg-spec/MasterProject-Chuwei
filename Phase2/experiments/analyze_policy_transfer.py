#!/usr/bin/env python3
"""Analyze one-shot versus closed-loop policy transfer for Step 16D."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.closed_loop_diagnostics import (  # noqa: E402
    DEFAULT_CAMPAIGN_SUMMARY_CSV,
    DEFAULT_JD_SWEEP_BEST_CSV,
    DEFAULT_JD_SWEEP_SUMMARY_CSV,
    DEFAULT_ONE_SHOT_BEST_CSV,
    DEFAULT_POLICY_COMPARISON_CSV,
    DEFAULT_TRANSFER_DIAGNOSTICS_CSV,
    DEFAULT_TRANSFER_FINDINGS_MD,
    analyze_policy_transfer,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare Step 11 one-shot best J,D against Step 16D closed-loop "
            "fixed-sweep oracle and existing adaptive campaign results."
        ),
    )
    parser.add_argument(
        "--one-shot-best-csv",
        type=Path,
        default=DEFAULT_ONE_SHOT_BEST_CSV,
        help="Step 11 one-shot best-parameter CSV.",
    )
    parser.add_argument(
        "--closed-loop-best-csv",
        type=Path,
        default=DEFAULT_JD_SWEEP_BEST_CSV,
        help="Step 16D closed-loop fixed-sweep best-parameter CSV.",
    )
    parser.add_argument(
        "--closed-loop-sweep-summary-csv",
        type=Path,
        default=DEFAULT_JD_SWEEP_SUMMARY_CSV,
        help="Step 16D closed-loop fixed J,D sweep summary CSV.",
    )
    parser.add_argument(
        "--campaign-summary-csv",
        type=Path,
        default=DEFAULT_CAMPAIGN_SUMMARY_CSV,
        help="Existing closed-loop adaptive campaign summary CSV.",
    )
    parser.add_argument(
        "--policy-comparison-csv",
        type=Path,
        default=DEFAULT_POLICY_COMPARISON_CSV,
        help="Existing adaptive-vs-fixed policy comparison CSV.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_TRANSFER_DIAGNOSTICS_CSV,
        help="Output transfer diagnostics CSV.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=DEFAULT_TRANSFER_FINDINGS_MD,
        help="Output markdown key findings.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = analyze_policy_transfer(
            one_shot_best_csv=args.one_shot_best_csv,
            closed_loop_best_csv=args.closed_loop_best_csv,
            closed_loop_sweep_summary_csv=args.closed_loop_sweep_summary_csv,
            campaign_summary_csv=args.campaign_summary_csv,
            policy_comparison_csv=args.policy_comparison_csv,
            output_csv=args.output_csv,
            output_md=args.output_md,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Policy transfer analysis failed: {exc}", file=sys.stderr)
        return 1

    print(f"Diagnostics CSV: {args.output_csv}")
    print(f"Key findings Markdown: {args.output_md}")
    print(f"Rows analyzed: {len(result.rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
