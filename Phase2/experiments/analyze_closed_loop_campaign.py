#!/usr/bin/env python3
"""Analyze Step 16 closed-loop campaign policy deltas against fixed baseline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.closed_loop_campaign import (  # noqa: E402
    DEFAULT_POLICY_COMPARISON_CSV,
    DEFAULT_SUMMARY_CSV,
    analyze_closed_loop_campaign_csv,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare adaptive closed-loop campaign controllers against the "
            "fixed baseline within each SCR, disturbance magnitude, and "
            "segment-duration group."
        ),
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=DEFAULT_SUMMARY_CSV,
        help="Closed-loop campaign summary CSV.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_POLICY_COMPARISON_CSV,
        help="Output policy comparison CSV.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        rows = analyze_closed_loop_campaign_csv(
            input_csv=args.input_csv,
            output_csv=args.output_csv,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Closed-loop campaign analysis failed: {exc}", file=sys.stderr)
        return 1

    success_count = sum(1 for row in rows if row.get("status") == "success")
    print(f"Input CSV: {args.input_csv}")
    print(f"Output CSV: {args.output_csv}")
    print(f"Comparison rows written: {len(rows)}")
    print(f"Rows with complete deltas: {success_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
