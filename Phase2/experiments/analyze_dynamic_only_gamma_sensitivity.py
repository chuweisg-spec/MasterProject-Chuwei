#!/usr/bin/env python3
"""Run pure-Python dynamic-only gamma sensitivity analysis."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.dynamic_only_gamma_sensitivity import (  # noqa: E402
    DEFAULT_CANDIDATE_CSV,
    DEFAULT_GAMMA_RESULTS_CSV,
    DEFAULT_OUTPUT_DIR,
    DynamicOnlyGammaSensitivityConfig,
    run_dynamic_only_gamma_sensitivity,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute gamma sensitivity with dynamic-only scores from existing "
            "closed-loop J/D sweep CSV results. This script does not run "
            "MATLAB or Simulink."
        ),
    )
    parser.add_argument(
        "--candidate-csv",
        type=Path,
        default=DEFAULT_CANDIDATE_CSV,
        help="Input closed-loop J/D sweep summary CSV used for normalization.",
    )
    parser.add_argument(
        "--gamma-results-csv",
        type=Path,
        default=DEFAULT_GAMMA_RESULTS_CSV,
        help="Input gamma evaluated results CSV containing selected J/D actions.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for dynamic-only gamma sensitivity output files.",
    )
    parser.add_argument(
        "--allow-overwrite-result-files",
        action="store_true",
        help="Allow overwriting configured dynamic-only result files.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = DynamicOnlyGammaSensitivityConfig(
        candidate_csv=args.candidate_csv,
        gamma_results_csv=args.gamma_results_csv,
        output_dir=args.output_dir,
        allow_overwrite_result_files=args.allow_overwrite_result_files,
    )
    try:
        result = run_dynamic_only_gamma_sensitivity(config)
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"Dynamic-only gamma sensitivity analysis failed: {exc}", file=sys.stderr)
        return 1

    print(f"Candidate CSV: {args.candidate_csv}")
    print(f"Gamma results CSV: {args.gamma_results_csv}")
    print(f"Output directory: {args.output_dir}")
    print(f"Evaluated rows: {len(result.evaluated_rows)}")
    print(
        "Summary by selector/gamma rows: "
        f"{len(result.summary_by_selector_gamma_rows)}"
    )
    print(f"Pairwise vs gamma=1 rows: {len(result.pairwise_vs_gamma1_rows)}")
    print(f"Slope summary rows: {len(result.slope_summary_rows)}")
    for label, path in result.output_paths.items():
        print(f"{label}: {path}")
    print("MATLAB/Simulink simulations run: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
