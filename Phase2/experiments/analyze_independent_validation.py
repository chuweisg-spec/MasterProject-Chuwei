#!/usr/bin/env python3
"""Analyze Step 18 independent validation results."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.independent_validation import (  # noqa: E402
    DEFAULT_ACTION_LOG_CSV,
    DEFAULT_INTEGRITY_CSV,
    DEFAULT_KEY_FINDINGS_MD,
    DEFAULT_POLICY_COMPARISON_CSV,
    DEFAULT_SUMMARY_CSV,
    FIGURES_DIR,
    analyze_independent_validation_csv,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare Step 18 independent-validation policies against fixed "
            "baseline and write integrity/key-finding artifacts."
        ),
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=DEFAULT_SUMMARY_CSV,
        help="Step 18 independent validation summary CSV.",
    )
    parser.add_argument(
        "--action-log-csv",
        type=Path,
        default=DEFAULT_ACTION_LOG_CSV,
        help="Step 18 independent validation aggregate action-log CSV.",
    )
    parser.add_argument(
        "--output-comparison-csv",
        type=Path,
        default=DEFAULT_POLICY_COMPARISON_CSV,
        help="Output policy comparison CSV.",
    )
    parser.add_argument(
        "--output-integrity-csv",
        type=Path,
        default=DEFAULT_INTEGRITY_CSV,
        help="Output integrity table CSV.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=DEFAULT_KEY_FINDINGS_MD,
        help="Output key-findings markdown path.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=FIGURES_DIR,
        help="Output directory for optional figures.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Do not attempt to generate optional figures.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = analyze_independent_validation_csv(
            summary_csv=args.summary_csv,
            action_log_csv=args.action_log_csv,
            output_comparison_csv=args.output_comparison_csv,
            output_integrity_csv=args.output_integrity_csv,
            output_md=args.output_md,
            figures_dir=args.figures_dir,
            make_plots=not args.no_plots,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Independent validation analysis failed: {exc}", file=sys.stderr)
        return 1

    comparison_rows = result["comparison_rows"]
    integrity = result["integrity_row"]
    success_count = sum(1 for row in comparison_rows if row.get("status") == "success")
    print(f"Summary CSV: {args.summary_csv}")
    print(f"Action log CSV: {args.action_log_csv}")
    print(f"Policy comparison CSV: {result['comparison_csv']}")
    print(f"Integrity CSV: {result['integrity_csv']}")
    print(f"Key findings MD: {result['markdown']}")
    print(f"Comparison rows written: {len(comparison_rows)}")
    print(f"Rows with complete deltas: {success_count}")
    print(f"Integrity status: {integrity.get('integrity_status', '')}")
    if result["figure_paths"]:
        print("Figures written: " + ", ".join(result["figure_paths"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
