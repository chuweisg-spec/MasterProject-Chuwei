#!/usr/bin/env python3
"""Evaluate the Step 14 AI score-surrogate policy offline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.ai_policy import (  # noqa: E402
    DEFAULT_AI_EVAL_CSV,
    DEFAULT_AI_MODEL_JSON,
    DEFAULT_SCORED_CSV,
    evaluate_ai_policy_csv,
)
from vsm_sim.policy import DEFAULT_BEST_PARAMS_CSV  # noqa: E402


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare fixed baseline, gain-scheduled, AI score-surrogate, and "
            "grid-search oracle policies using existing scored sweep rows. "
            "This script does not run Simulink."
        ),
    )
    parser.add_argument(
        "--scored-csv",
        type=Path,
        default=DEFAULT_SCORED_CSV,
        help="Step 11 scored sweep CSV used for actual score lookup.",
    )
    parser.add_argument(
        "--best-csv",
        type=Path,
        default=DEFAULT_BEST_PARAMS_CSV,
        help="Step 11 grid-search best-parameter CSV used by oracle and Step 12 policy.",
    )
    parser.add_argument(
        "--model-json",
        type=Path,
        default=DEFAULT_AI_MODEL_JSON,
        help="Trained AI score-surrogate JSON.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_AI_EVAL_CSV,
        help="Output AI policy evaluation CSV.",
    )
    parser.add_argument(
        "--baseline-J",
        type=float,
        default=0.10,
        help="Fixed baseline virtual inertia J.",
    )
    parser.add_argument(
        "--baseline-D",
        type=float,
        default=2.0,
        help="Fixed baseline damping D.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        rows = evaluate_ai_policy_csv(
            scored_csv=args.scored_csv,
            best_csv=args.best_csv,
            model_json=args.model_json,
            output_csv=args.output_csv,
            baseline_J=args.baseline_J,
            baseline_D=args.baseline_D,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"AI policy evaluation failed: {exc}", file=sys.stderr)
        return 1

    print(f"Scored CSV: {args.scored_csv}")
    print(f"Best-parameter CSV: {args.best_csv}")
    print(f"Model JSON: {args.model_json}")
    print(f"Output CSV: {args.output_csv}")
    print(f"Rows written: {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
