#!/usr/bin/env python3
"""Analyze Step 10 batch sweep summary CSV with Step 11 grid-search scoring."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.objectives import (  # noqa: E402
    DEFAULT_NAN_PENALTY,
    run_grid_search_analysis,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Score a Phase 2 Step 10 batch sweep summary CSV and select the "
            "best J,D per SCR and disturbance magnitude."
        ),
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=PROJECT_DIR / "results" / "summary" / "batch_sweep_summary.csv",
        help="Existing Step 10 batch sweep summary CSV.",
    )
    parser.add_argument(
        "--scored-csv",
        type=Path,
        default=PROJECT_DIR / "results" / "summary" / "batch_sweep_scored.csv",
        help="Output CSV containing all input rows plus score.",
    )
    parser.add_argument(
        "--best-csv",
        type=Path,
        default=PROJECT_DIR / "results" / "summary" / "grid_search_best_params.csv",
        help="Output CSV containing the best J,D per SCR and disturbance magnitude.",
    )
    parser.add_argument(
        "--nan-penalty",
        type=float,
        default=DEFAULT_NAN_PENALTY,
        help="Normalized penalty assigned to missing, NaN, or Inf objective values.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        result = run_grid_search_analysis(
            input_csv=args.input_csv,
            scored_csv=args.scored_csv,
            best_csv=args.best_csv,
            nan_penalty=args.nan_penalty,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Grid-search analysis failed: {exc}", file=sys.stderr)
        return 1

    diagnostics = result.diagnostics
    print(f"Input CSV: {args.input_csv}")
    print(f"Scored CSV: {args.scored_csv}")
    print(f"Best-parameter CSV: {args.best_csv}")
    print(f"Rows read: {diagnostics['total_rows']}")
    print(f"Successful rows scored: {diagnostics['success_rows']}")
    print(f"Non-success rows excluded from ranking: {diagnostics['non_success_rows']}")
    print(
        "Missing/NaN objective values penalized: "
        f"{diagnostics['penalized_objective_values']}"
    )
    print(f"Best groups selected: {diagnostics['best_groups']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
