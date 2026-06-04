#!/usr/bin/env python3
"""Build a gain-schedule CSV from closed-loop fixed-sweep best parameters."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.closed_loop_diagnostics import DEFAULT_JD_SWEEP_BEST_CSV  # noqa: E402
from vsm_sim.closed_loop_policy_refinement import (  # noqa: E402
    DEFAULT_CLOSED_LOOP_GAIN_SCHEDULE_CSV,
    convert_closed_loop_best_to_gain_schedule,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert closed_loop_jd_sweep_best_params.csv into the "
            "GainScheduledVSMPolicy-compatible CSV required for Step 16E."
        ),
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=DEFAULT_JD_SWEEP_BEST_CSV,
        help="Closed-loop fixed-sweep best-parameter CSV.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_CLOSED_LOOP_GAIN_SCHEDULE_CSV,
        help="Policy-compatible closed-loop gain schedule CSV.",
    )
    parser.add_argument(
        "--source",
        default="closed_loop_jd_sweep",
        help="Metadata value written to the optional source column.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        rows = convert_closed_loop_best_to_gain_schedule(
            input_csv=args.input_csv,
            output_csv=args.output_csv,
            source=args.source,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Closed-loop gain schedule build failed: {exc}", file=sys.stderr)
        return 1

    print(f"Rows converted: {len(rows)}")
    print(f"Closed-loop gain schedule CSV: {args.output_csv}")
    print("Use with closed-loop campaign: --best-csv " + str(args.output_csv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
