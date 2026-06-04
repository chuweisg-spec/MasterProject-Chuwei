#!/usr/bin/env python3
"""Run Step 18 independent validation on withheld operating points."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.ai_policy import DEFAULT_AI_MODEL_JSON  # noqa: E402
from vsm_sim.closed_loop_policy_refinement import (  # noqa: E402
    DEFAULT_CLOSED_LOOP_GAIN_SCHEDULE_CSV,
)
from vsm_sim.independent_validation import (  # noqa: E402
    DEFAULT_ACTION_LOG_CSV,
    DEFAULT_DISTURBANCE_TIME,
    DEFAULT_INITIAL_D,
    DEFAULT_INITIAL_J,
    DEFAULT_MAX_STEP,
    DEFAULT_RAW_DIR,
    DEFAULT_SIM_TIME,
    DEFAULT_SUMMARY_CSV,
    DEFAULT_VALIDATION_CONTROLLER_LIST,
    DEFAULT_VALIDATION_DISTURBANCE_MAG_LIST,
    DEFAULT_VALIDATION_SCR_LIST,
    DEFAULT_VALIDATION_SEGMENT_DURATION_LIST,
    IndependentValidationConfig,
    plan_independent_validation,
    run_independent_validation,
)
from vsm_sim.policy import DEFAULT_BEST_PARAMS_CSV  # noqa: E402


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Step 18 withheld-point independent validation. This evaluates "
            "existing policies only; it does not retrain or tune controllers."
        ),
    )
    parser.add_argument(
        "--controllers",
        nargs="+",
        default=list(DEFAULT_VALIDATION_CONTROLLER_LIST),
        help=(
            "Controllers to consider: fixed one_shot_gain_scheduled ai "
            "closed_loop_derived_schedule. Comma-separated forms are accepted."
        ),
    )
    parser.add_argument(
        "--include-ai",
        action="store_true",
        help="Allow the existing AI score-surrogate JSON to be loaded.",
    )
    parser.add_argument(
        "--include-closed-loop-derived",
        action="store_true",
        help="Allow an existing Step 17/17B closed-loop-derived schedule CSV.",
    )
    parser.add_argument(
        "--SCR-list",
        nargs="+",
        default=list(DEFAULT_VALIDATION_SCR_LIST),
        help="Withheld SCR values.",
    )
    parser.add_argument(
        "--disturbance-mag-list",
        nargs="+",
        default=list(DEFAULT_VALIDATION_DISTURBANCE_MAG_LIST),
        help="Withheld disturbance magnitudes.",
    )
    parser.add_argument(
        "--segment-duration-list",
        nargs="+",
        default=list(DEFAULT_VALIDATION_SEGMENT_DURATION_LIST),
        help="Segment durations for the piecewise runner.",
    )
    parser.add_argument(
        "--disturbance-time",
        type=float,
        default=DEFAULT_DISTURBANCE_TIME,
        help="Global disturbance time in seconds.",
    )
    parser.add_argument(
        "--sim-time",
        type=float,
        default=DEFAULT_SIM_TIME,
        help="Total simulation time in seconds.",
    )
    parser.add_argument(
        "--initial-J",
        type=float,
        default=DEFAULT_INITIAL_J,
        help="Initial virtual inertia J.",
    )
    parser.add_argument(
        "--initial-D",
        type=float,
        default=DEFAULT_INITIAL_D,
        help="Initial damping D.",
    )
    parser.add_argument(
        "--max-step",
        type=float,
        default=DEFAULT_MAX_STEP,
        help="Simulink MaxStep passed to the current runner.",
    )
    parser.add_argument(
        "--best-csv",
        type=Path,
        default=DEFAULT_BEST_PARAMS_CSV,
        help="Original one-shot best-parameter CSV.",
    )
    parser.add_argument(
        "--ai-model-json",
        type=Path,
        default=DEFAULT_AI_MODEL_JSON,
        help="Existing AI score-surrogate model JSON.",
    )
    parser.add_argument(
        "--closed-loop-derived-csv",
        type=Path,
        default=DEFAULT_CLOSED_LOOP_GAIN_SCHEDULE_CSV,
        help="Existing closed-loop-derived schedule/best-parameter CSV.",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=DEFAULT_SUMMARY_CSV,
        help="Output Step 18 summary CSV.",
    )
    parser.add_argument(
        "--action-log-csv",
        type=Path,
        default=DEFAULT_ACTION_LOG_CSV,
        help="Output Step 18 aggregate action-log CSV.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Output Step 18 raw JSON directory.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N deterministic validation cases.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip a case when its Step 18 raw JSON already exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan cases only; MATLAB is not started.",
    )
    parser.add_argument(
        "--allow-original-grid-points",
        action="store_true",
        help="Explicitly override the withheld-grid anti-leakage guard.",
    )
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> IndependentValidationConfig:
    return IndependentValidationConfig(
        SCR_list=_parse_float_list(args.SCR_list, "SCR-list"),
        disturbance_mag_list=_parse_float_list(
            args.disturbance_mag_list,
            "disturbance-mag-list",
        ),
        controller_list=_parse_string_list(args.controllers),
        segment_duration_list=_parse_float_list(
            args.segment_duration_list,
            "segment-duration-list",
        ),
        disturbance_time=args.disturbance_time,
        sim_time=args.sim_time,
        initial_J=args.initial_J,
        initial_D=args.initial_D,
        max_step=args.max_step,
        best_csv=args.best_csv,
        ai_model_json=args.ai_model_json,
        closed_loop_derived_csv=args.closed_loop_derived_csv,
        summary_csv=args.summary_csv,
        action_log_csv=args.action_log_csv,
        raw_dir=args.raw_dir,
        limit=args.limit,
        resume=args.resume,
        dry_run=args.dry_run,
        include_ai=args.include_ai,
        include_closed_loop_derived=args.include_closed_loop_derived,
        allow_original_grid_points=args.allow_original_grid_points,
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


def _parse_string_list(values: Sequence[object]) -> list[str]:
    tokens = _split_list_tokens(values)
    if not tokens:
        raise ValueError("controllers must contain at least one value.")
    return tokens


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = config_from_args(args)
        if args.dry_run:
            plan = plan_independent_validation(config)
            print(f"Planned independent validation cases: {plan['case_count']}")
            print(f"Controllers included: {', '.join(plan['controllers'])}")
            for skipped in plan["skipped_controllers"]:
                print(
                    "Skipped controller "
                    f"{skipped['controller_type']}: {skipped['reason']}"
                )
            print(f"Raw JSON directory: {plan['raw_dir']}")
            print(f"Summary CSV: {plan['summary_csv']}")
            print(f"Action log CSV: {plan['action_log_csv']}")
            for index, case in enumerate(plan["cases"], start=1):
                print(
                    f"{index:03d}: case_id={case['case_id']} "
                    f"controller={case['controller_type']} SCR={case['SCR']:g} "
                    f"disturbance_mag={case['disturbance_mag']:g} "
                    f"segment_duration={case['segment_duration']:g}"
                )
            print("Dry run only: MATLAB was not started.")
            return 0

        print("Running Step 18 independent validation.")
        print(f"Raw JSON directory: {args.raw_dir}")
        print(f"Summary CSV: {args.summary_csv}")
        print(f"Action log CSV: {args.action_log_csv}")
        result = run_independent_validation(config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Independent validation failed before execution: {exc}", file=sys.stderr)
        return 1

    for skipped in result.get("skipped_controllers", []):
        print(f"Skipped controller {skipped['controller_type']}: {skipped['reason']}")
    print(f"Validation status: {result['status']}")
    print(f"Cases planned: {result['case_count']}")
    print(f"Failed cases: {result['failed_count']}")
    integrity = result.get("integrity_report", {})
    print(f"Integrity status: {integrity.get('integrity_status', '')}")
    print(
        "Action rows: "
        f"{integrity.get('action_rows', '')}/"
        f"{integrity.get('expected_action_rows', '')}"
    )
    print(f"Summary CSV: {result['summary_csv']}")
    print(f"Action log CSV: {result['action_log_csv']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
