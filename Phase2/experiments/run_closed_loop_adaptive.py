#!/usr/bin/env python3
"""Run the Step 15 piecewise segmented closed-loop adaptive VSM experiment."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.ai_policy import DEFAULT_AI_MODEL_JSON  # noqa: E402
from vsm_sim.closed_loop import (  # noqa: E402
    DEFAULT_ACTION_LOG_CSV,
    DEFAULT_COMPARISON_CSV,
    default_raw_output_path,
    generate_segment_schedule,
    run_piecewise_closed_loop,
)
from vsm_sim.api import SimulinkAPIError  # noqa: E402
from vsm_sim.policy import DEFAULT_BEST_PARAMS_CSV  # noqa: E402


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a first closed-loop adaptive VSM simulation by segmenting "
            "Simulink runs and carrying final state between segments."
        ),
    )
    parser.add_argument(
        "--controller",
        choices=("fixed", "gain_scheduled", "ai"),
        default="gain_scheduled",
        help="Controller policy used between segments.",
    )
    parser.add_argument("--SCR", type=float, required=True, help="External SCR input.")
    parser.add_argument(
        "--disturbance-mag",
        type=float,
        required=True,
        help="Global load disturbance magnitude.",
    )
    parser.add_argument(
        "--disturbance-time",
        type=float,
        default=1.0,
        help="Global load disturbance time in seconds.",
    )
    parser.add_argument(
        "--sim-time",
        type=float,
        default=5.0,
        help="Total global simulation time in seconds.",
    )
    parser.add_argument(
        "--segment-duration",
        type=float,
        default=0.25,
        help="Closed-loop segment duration in seconds.",
    )
    parser.add_argument(
        "--initial-J",
        type=float,
        default=0.10,
        help="Initial virtual inertia J.",
    )
    parser.add_argument(
        "--initial-D",
        type=float,
        default=2.0,
        help="Initial damping D.",
    )
    parser.add_argument(
        "--best-csv",
        type=Path,
        default=DEFAULT_BEST_PARAMS_CSV,
        help="Step 11 best-parameter CSV for gain scheduling.",
    )
    parser.add_argument(
        "--ai-model-json",
        type=Path,
        default=DEFAULT_AI_MODEL_JSON,
        help="Optional Step 14 AI score-surrogate JSON.",
    )
    parser.add_argument(
        "--raw-output",
        type=Path,
        default=None,
        help="Closed-loop raw JSON output path.",
    )
    parser.add_argument(
        "--action-log-csv",
        type=Path,
        default=DEFAULT_ACTION_LOG_CSV,
        help="Closed-loop action log CSV path.",
    )
    parser.add_argument(
        "--comparison-csv",
        type=Path,
        default=DEFAULT_COMPARISON_CSV,
        help="Closed-loop comparison CSV path.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned segments and output paths without starting MATLAB.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    raw_output = args.raw_output or default_raw_output_path(
        controller_type=args.controller,
        SCR=args.SCR,
        disturbance_mag=args.disturbance_mag,
        segment_duration=args.segment_duration,
    )

    if args.dry_run:
        try:
            plan = run_piecewise_closed_loop(
                controller_type=args.controller,
                SCR=args.SCR,
                disturbance_mag=args.disturbance_mag,
                disturbance_time=args.disturbance_time,
                sim_time=args.sim_time,
                segment_duration=args.segment_duration,
                initial_J=args.initial_J,
                initial_D=args.initial_D,
                best_csv=args.best_csv,
                ai_model_json=args.ai_model_json,
                raw_output=raw_output,
                action_log_csv=args.action_log_csv,
                comparison_csv=args.comparison_csv,
                dry_run=True,
            )
        except ValueError as exc:
            print(f"Closed-loop dry run failed: {exc}", file=sys.stderr)
            return 1

        print(f"Controller: {plan['controller_type']}")
        print(f"Case ID: {plan['case_id']}")
        print(f"Raw JSON: {plan['raw_output']}")
        print(f"Action log CSV: {plan['action_log_csv']}")
        print(f"Comparison CSV: {plan['comparison_csv']}")
        print("Planned segments:")
        for segment in plan["segments"]:
            print(
                "{segment_index:03d}: t_start={t_start:g}, "
                "t_end={t_end:g}, duration={duration:g}".format(**segment)
            )
        print("Dry run only: MATLAB was not started.")
        return 0

    print(f"Controller: {args.controller}")
    print(f"Raw JSON: {raw_output}")
    print(f"Action log CSV: {args.action_log_csv}")
    print(f"Comparison CSV: {args.comparison_csv}")
    print(f"Planned segments: {len(generate_segment_schedule(args.sim_time, args.segment_duration))}")

    try:
        outcome = run_piecewise_closed_loop(
            controller_type=args.controller,
            SCR=args.SCR,
            disturbance_mag=args.disturbance_mag,
            disturbance_time=args.disturbance_time,
            sim_time=args.sim_time,
            segment_duration=args.segment_duration,
            initial_J=args.initial_J,
            initial_D=args.initial_D,
            best_csv=args.best_csv,
            ai_model_json=args.ai_model_json,
            raw_output=raw_output,
            action_log_csv=args.action_log_csv,
            comparison_csv=args.comparison_csv,
            dry_run=False,
        )
    except (SimulinkAPIError, FileNotFoundError, ValueError) as exc:
        print(f"Closed-loop run failed: {exc}", file=sys.stderr)
        return 1

    if outcome["status"] != "success":
        print(f"Closed-loop run failed: {outcome.get('error_message', '')}", file=sys.stderr)
        return 1

    print("Closed-loop run complete.")
    print(f"Action rows: {len(outcome['action_rows'])}")
    print(f"rocof_abs_max: {outcome['metrics']['rocof_abs_max']}")
    print(f"nadir: {outcome['metrics']['nadir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
