#!/usr/bin/env python3
"""Run Step 16D fixed J,D diagnostics in the segmented closed-loop framework."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.closed_loop_diagnostics import (  # noqa: E402
    DEFAULT_DISTURBANCE_TIME,
    DEFAULT_JD_SWEEP_BEST_CSV,
    DEFAULT_JD_SWEEP_RAW_DIR,
    DEFAULT_JD_SWEEP_SUMMARY_CSV,
    DEFAULT_MAX_STEP,
    DEFAULT_SEGMENT_DURATION,
    DEFAULT_SIM_TIME,
    ClosedLoopJDSweepConfig,
    plan_closed_loop_jd_sweep,
    run_closed_loop_jd_sweep,
)
from vsm_sim.sweep import (  # noqa: E402
    DEFAULT_D_LIST,
    DEFAULT_DISTURBANCE_MAG_LIST,
    DEFAULT_J_LIST,
    DEFAULT_SCR_LIST,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate fixed J,D combinations using the same piecewise segmented "
            "closed-loop runner used by the adaptive campaign."
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="Plan cases only.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse an existing raw JSON file for a case when present.",
    )
    parser.add_argument(
        "--reuse-matlab-per-process",
        action="store_true",
        help=(
            "Create one MATLAB segment runner for the Python process and reset "
            "case state before each J/D case."
        ),
    )
    parser.add_argument(
        "--case-retries",
        type=int,
        default=0,
        help="Retry each case this many times for transient MATLAB/extraction failures.",
    )
    parser.add_argument(
        "--retry-delay-sec",
        type=float,
        default=0.0,
        help="Delay between retry attempts for transient case failures.",
    )
    parser.add_argument(
        "--fail-on-case-failure",
        action="store_true",
        help="Exit nonzero after writing the summary CSV if any case failed.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N deterministic sweep cases.",
    )
    parser.add_argument(
        "--SCR-list",
        nargs="+",
        default=list(DEFAULT_SCR_LIST),
        help="SCR values for the diagnostic grid.",
    )
    parser.add_argument(
        "--disturbance-mag-list",
        nargs="+",
        default=list(DEFAULT_DISTURBANCE_MAG_LIST),
        help="Disturbance magnitudes for the diagnostic grid.",
    )
    parser.add_argument(
        "--J-list",
        nargs="+",
        default=list(DEFAULT_J_LIST),
        help="Virtual inertia J values for the diagnostic grid.",
    )
    parser.add_argument(
        "--D-list",
        nargs="+",
        default=list(DEFAULT_D_LIST),
        help="Damping D values for the diagnostic grid.",
    )
    parser.add_argument(
        "--segment-duration",
        type=float,
        default=DEFAULT_SEGMENT_DURATION,
        help="Segment duration in seconds.",
    )
    parser.add_argument(
        "--sim-time",
        type=float,
        default=DEFAULT_SIM_TIME,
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
        default=DEFAULT_JD_SWEEP_SUMMARY_CSV,
        help="Output sweep summary CSV.",
    )
    parser.add_argument(
        "--best-csv",
        type=Path,
        default=DEFAULT_JD_SWEEP_BEST_CSV,
        help="Output grouped best-parameter CSV.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_JD_SWEEP_RAW_DIR,
        help="Raw JSON output directory for this diagnostic sweep.",
    )
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> ClosedLoopJDSweepConfig:
    return ClosedLoopJDSweepConfig(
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
        reuse_matlab_per_process=args.reuse_matlab_per_process,
        case_retries=args.case_retries,
        retry_delay_sec=args.retry_delay_sec,
        fail_on_case_failure=args.fail_on_case_failure,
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
            plan = plan_closed_loop_jd_sweep(config)
            full_plan = plan_closed_loop_jd_sweep(replace(config, limit=None))
            print(f"Full grid cases before limit: {full_plan['case_count']}")
            print(f"Planned cases: {plan['case_count']}")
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

        print("Running closed-loop fixed J,D diagnostic sweep.")
        print(f"Raw JSON directory: {args.raw_dir}")
        print(f"Summary CSV: {args.summary_csv}")
        print(f"Best params CSV: {args.best_csv}")
        result = run_closed_loop_jd_sweep(config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Closed-loop J,D sweep failed before execution: {exc}", file=sys.stderr)
        return 1

    print(f"Sweep status: {result['status']}")
    print(f"Cases planned: {result['case_count']}")
    print(f"Failed cases: {result['failed_count']}")
    print(f"Summary CSV: {result['summary_csv']}")
    print(f"Best params CSV: {result['best_csv']}")
    print(f"Raw JSON directory: {result['raw_dir']}")
    if args.fail_on_case_failure and result["failed_count"]:
        print(
            "--fail-on-case-failure is enabled and one or more cases failed.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
