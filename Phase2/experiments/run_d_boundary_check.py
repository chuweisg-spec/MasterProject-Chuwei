#!/usr/bin/env python3
"""Run or plan the Step 16E focused D-boundary check."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.closed_loop_policy_refinement import (  # noqa: E402
    DEFAULT_D_BOUNDARY_BEST_CSV,
    DEFAULT_D_BOUNDARY_D_LIST,
    DEFAULT_D_BOUNDARY_DISTURBANCE_MAG_LIST,
    DEFAULT_D_BOUNDARY_J_LIST,
    DEFAULT_D_BOUNDARY_RAW_DIR,
    DEFAULT_D_BOUNDARY_SCR_LIST,
    DEFAULT_D_BOUNDARY_SEGMENT_DURATION,
    DEFAULT_D_BOUNDARY_SIM_TIME,
    DEFAULT_D_BOUNDARY_SUMMARY_CSV,
    d_boundary_config,
    plan_d_boundary_check,
    run_d_boundary_check,
)
from vsm_sim.closed_loop_diagnostics import (  # noqa: E402
    DEFAULT_DISTURBANCE_TIME,
    DEFAULT_MAX_STEP,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate whether the apparent D=4 optimum is a boundary effect by "
            "checking D values above 4 in the segmented closed-loop framework."
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="Plan cases only.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse an existing raw JSON file for a case when present.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N deterministic boundary-check cases.",
    )
    parser.add_argument(
        "--SCR-list",
        nargs="+",
        default=list(DEFAULT_D_BOUNDARY_SCR_LIST),
        help="SCR values for the focused grid.",
    )
    parser.add_argument(
        "--disturbance-mag-list",
        nargs="+",
        default=list(DEFAULT_D_BOUNDARY_DISTURBANCE_MAG_LIST),
        help="Disturbance magnitudes for the focused grid.",
    )
    parser.add_argument(
        "--J-list",
        nargs="+",
        default=list(DEFAULT_D_BOUNDARY_J_LIST),
        help="Virtual inertia J values for the focused grid.",
    )
    parser.add_argument(
        "--D-list",
        nargs="+",
        default=list(DEFAULT_D_BOUNDARY_D_LIST),
        help="Damping D values for the focused grid.",
    )
    parser.add_argument(
        "--segment-duration",
        type=float,
        default=DEFAULT_D_BOUNDARY_SEGMENT_DURATION,
        help="Segment duration in seconds.",
    )
    parser.add_argument(
        "--sim-time",
        type=float,
        default=DEFAULT_D_BOUNDARY_SIM_TIME,
        help="Total simulation time in seconds.",
    )
    parser.add_argument(
        "--disturbance-time",
        type=float,
        default=DEFAULT_DISTURBANCE_TIME,
        help="Global disturbance time in seconds.",
    )
    parser.add_argument(
        "--max-step",
        type=float,
        default=DEFAULT_MAX_STEP,
        help="Optional Simulink MaxStep passed to the segmented runner.",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=DEFAULT_D_BOUNDARY_SUMMARY_CSV,
        help="Output D-boundary summary CSV.",
    )
    parser.add_argument(
        "--best-csv",
        type=Path,
        default=DEFAULT_D_BOUNDARY_BEST_CSV,
        help="Output D-boundary best-parameter CSV.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_D_BOUNDARY_RAW_DIR,
        help="Raw JSON output directory for D-boundary cases.",
    )
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace):
    return d_boundary_config(
        SCR_list=_parse_float_list(args.SCR_list, "SCR-list"),
        disturbance_mag_list=_parse_float_list(
            args.disturbance_mag_list,
            "disturbance-mag-list",
        ),
        J_list=_parse_float_list(args.J_list, "J-list"),
        D_list=_parse_float_list(args.D_list, "D-list"),
        segment_duration=args.segment_duration,
        disturbance_time=args.disturbance_time,
        sim_time=args.sim_time,
        max_step=args.max_step,
        summary_csv=args.summary_csv,
        best_csv=args.best_csv,
        raw_dir=args.raw_dir,
        limit=args.limit,
        resume=args.resume,
        dry_run=args.dry_run,
        project_dir=PROJECT_DIR,
    )


def _split_list_tokens(values: Sequence[object]) -> list[str]:
    tokens: list[str] = []
    for value in values:
        for part in str(value).split(","):
            clean = part.strip()
            if clean:
                tokens.append(clean)
    return tokens


def _parse_float_list(values: Sequence[object], name: str) -> list[float]:
    tokens = _split_list_tokens(values)
    if not tokens:
        raise ValueError(f"{name} must contain at least one value.")
    try:
        return [float(token) for token in tokens]
    except ValueError as exc:
        raise ValueError(f"{name} must contain numeric values.") from exc


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = config_from_args(args)
        if args.dry_run:
            plan = plan_d_boundary_check(config)
            full_plan = plan_d_boundary_check(replace(config, limit=None))
            print(f"Full grid cases before limit: {full_plan['case_count']}")
            print(f"Planned D-boundary cases: {plan['case_count']}")
            print(f"Raw JSON directory: {plan['raw_dir']}")
            print(f"Summary CSV: {plan['summary_csv']}")
            print(f"Best params CSV: {plan['best_csv']}")
            for index, case in enumerate(plan["cases"], start=1):
                print(
                    f"{index:03d}: case_id={case['case_id']} "
                    f"SCR={case['SCR']:g} disturbance_mag={case['disturbance_mag']:g} "
                    f"J={case['J']:g} D={case['D']:g} "
                    f"segment_duration={case['segment_duration']:g}"
                )
            print("Dry run only: MATLAB was not started.")
            return 0

        print("Running D-boundary closed-loop diagnostic sweep.")
        print(f"Raw JSON directory: {args.raw_dir}")
        print(f"Summary CSV: {args.summary_csv}")
        print(f"Best params CSV: {args.best_csv}")
        result = run_d_boundary_check(config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"D-boundary check failed before execution: {exc}", file=sys.stderr)
        return 1

    print(f"D-boundary status: {result['status']}")
    print(f"Cases planned: {result['case_count']}")
    print(f"Failed cases: {result['failed_count']}")
    print(f"Summary CSV: {result['summary_csv']}")
    print(f"Best params CSV: {result['best_csv']}")
    print(f"Raw JSON directory: {result['raw_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
