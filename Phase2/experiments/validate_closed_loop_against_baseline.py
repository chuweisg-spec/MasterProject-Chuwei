#!/usr/bin/env python3
"""Validate fixed segmented closed-loop VSM against one-shot Simulink."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.api import SimulinkAPIError  # noqa: E402
from vsm_sim.closed_loop_validation import (  # noqa: E402
    DEFAULT_VALIDATION_ACTION_LOG_CSV,
    DEFAULT_VALIDATION_CSV,
    DEFAULT_VALIDATION_PIECEWISE_COMPARISON_CSV,
    ValidationConfig,
    ValidationTolerances,
    run_closed_loop_validation,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate that fixed-controller piecewise closed-loop simulation "
            "matches a one-shot SimulinkAPI.run(...) baseline."
        ),
    )
    parser.add_argument("--SCR", type=float, default=2.0)
    parser.add_argument("--disturbance-mag", type=float, default=0.05)
    parser.add_argument("--disturbance-time", type=float, default=1.0)
    parser.add_argument("--sim-time", type=float, default=5.0)
    parser.add_argument("--segment-duration", type=float, default=0.5)
    parser.add_argument("--J", type=float, default=0.10)
    parser.add_argument("--D", type=float, default=2.0)
    parser.add_argument("--max-step", type=float, default=0.01)
    parser.add_argument("--comparison-dt", type=float, default=0.01)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_VALIDATION_CSV)
    parser.add_argument("--single-raw-output", type=Path, default=None)
    parser.add_argument("--piecewise-raw-output", type=Path, default=None)
    parser.add_argument(
        "--action-log-csv",
        type=Path,
        default=DEFAULT_VALIDATION_ACTION_LOG_CSV,
    )
    parser.add_argument(
        "--comparison-csv",
        type=Path,
        default=DEFAULT_VALIDATION_PIECEWISE_COMPARISON_CSV,
    )
    parser.add_argument("--freq-tol", type=float, default=2e-3)
    parser.add_argument("--voltage-tol", type=float, default=2e-5)
    parser.add_argument("--p-tol", type=float, default=1e-3)
    parser.add_argument("--q-tol", type=float, default=1e-4)
    parser.add_argument("--nadir-diff-tol", type=float, default=5e-4)
    parser.add_argument("--voltage-metric-diff-tol", type=float, default=2e-5)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned validation without starting MATLAB.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = ValidationConfig(
        SCR=args.SCR,
        disturbance_mag=args.disturbance_mag,
        disturbance_time=args.disturbance_time,
        sim_time=args.sim_time,
        segment_duration=args.segment_duration,
        J=args.J,
        D=args.D,
        max_step=args.max_step,
        comparison_dt=args.comparison_dt,
        output_csv=args.output_csv,
        single_raw_output=args.single_raw_output,
        piecewise_raw_output=args.piecewise_raw_output,
        action_log_csv=args.action_log_csv,
        comparison_csv=args.comparison_csv,
        tolerances=ValidationTolerances(
            freq_tol=args.freq_tol,
            voltage_tol=args.voltage_tol,
            p_tol=args.p_tol,
            q_tol=args.q_tol,
            nadir_diff_tol=args.nadir_diff_tol,
            voltage_metric_diff_tol=args.voltage_metric_diff_tol,
        ),
        dry_run=args.dry_run,
    )

    try:
        outcome = run_closed_loop_validation(config)
    except (SimulinkAPIError, FileNotFoundError, ValueError, KeyError) as exc:
        print(f"Closed-loop validation failed: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        _print_dry_run(outcome)
        return 0

    row = outcome["validation_row"]
    print(f"Validation status: {row['status']}")
    print(f"Validation CSV: {outcome['output_csv']}")
    print(f"Single-run raw JSON: {row['single_raw_output']}")
    print(f"Piecewise raw JSON: {row['piecewise_raw_output']}")
    print(f"max_abs_error_freq: {row['max_abs_error_freq']}")
    print(f"max_abs_error_voltage: {row['max_abs_error_voltage']}")
    print(f"metric_diff_nadir: {row['metric_diff_nadir']}")
    print(f"metric_diff_rocof_abs_max: {row['metric_diff_rocof_abs_max']}")
    if row["status"] != "pass":
        print(f"Validation error: {row['error_message']}", file=sys.stderr)
        return 1
    return 0


def _print_dry_run(plan: dict) -> None:
    print("Closed-loop validation dry run")
    print(f"One-shot baseline raw JSON: {plan['single_raw_output']}")
    print(f"Piecewise fixed raw JSON: {plan['piecewise_raw_output']}")
    print(f"Validation CSV: {plan['output_csv']}")
    print(f"Action log CSV: {plan['action_log_csv']}")
    print(f"Piecewise comparison CSV: {plan['comparison_csv']}")
    print(f"MaxStep: {plan['max_step']}")
    print(f"Comparison dt: {plan['comparison_dt']}")
    print(f"Discontinuity handling: {plan['discontinuity_handling']}")
    print("Validation tolerances:")
    for key, value in plan["tolerances"].items():
        print(f"  {key}: {value}")
    print("Segment schedule:")
    for segment in plan["segments"]:
        print(
            "{segment_index:03d}: t_start={t_start:g}, "
            "t_end={t_end:g}, duration={duration:g}".format(**segment)
        )
    print("Dry run only: MATLAB was not started.")


if __name__ == "__main__":
    raise SystemExit(main())
