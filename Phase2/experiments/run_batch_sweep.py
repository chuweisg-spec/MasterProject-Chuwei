#!/usr/bin/env python3
"""Run the Step 10 SCR/J/D/disturbance batch sweep."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.api import SimulinkAPI  # noqa: E402
from vsm_sim.sweep import (  # noqa: E402
    generate_case_grid,
    limit_cases,
    run_sweep,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Phase 2 Step 10 VSM batch sweep.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned cases and do not start MATLAB.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N cases.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=PROJECT_DIR / "results" / "summary" / "batch_sweep_summary.csv",
        help="Optional custom summary CSV path.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=PROJECT_DIR / "results" / "raw",
        help="Optional custom raw JSON output directory.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    all_cases = generate_case_grid()
    cases = limit_cases(all_cases, args.limit)

    if args.dry_run:
        print(f"Default sweep cases: {len(all_cases)}")
        print(f"Planned cases: {len(cases)}")
        for index, case in enumerate(cases, start=1):
            print(
                f"{index:03d}: case_id={case.case_id} "
                f"SCR={case.SCR:g} J={case.J:g} D={case.D:g} "
                f"disturbance_mag={case.disturbance_mag:g} "
                f"disturbance_time={case.disturbance_time:g} "
                f"sim_time={case.sim_time:g}"
            )
        print("Dry run only: MATLAB was not started.")
        return 0

    print(f"Running {len(cases)} case(s).")
    print(f"Raw JSON directory: {args.raw_dir}")
    print(f"Summary CSV: {args.output_csv}")

    api = SimulinkAPI(
        project_dir=str(PROJECT_DIR),
        model="phase2_min_vsm",
        start_matlab=True,
    )

    def on_case_start(index: int, total: int, case) -> None:
        print(f"[{index}/{total}] running {case.case_id}")

    def on_case_done(index: int, total: int, case, row) -> None:
        status = row.get("status", "")
        if status == "failed":
            print(f"[{index}/{total}] failed: {row.get('error_message', '')}")
        else:
            print(f"[{index}/{total}] success")

    try:
        run_sweep(
            api=api,
            cases=cases,
            raw_dir=args.raw_dir,
            output_csv=args.output_csv,
            on_case_start=on_case_start,
            on_case_done=on_case_done,
        )
    finally:
        api.close()

    print("Batch sweep complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
