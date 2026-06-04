#!/usr/bin/env python3
"""Run the Step 16 closed-loop VSM campaign and policy comparison."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.ai_policy import DEFAULT_AI_MODEL_JSON  # noqa: E402
from vsm_sim.closed_loop_campaign import (  # noqa: E402
    DEFAULT_ACTION_LOG_CSV,
    DEFAULT_CONTROLLER_LIST,
    DEFAULT_DISTURBANCE_MAG_LIST,
    DEFAULT_DISTURBANCE_TIME,
    DEFAULT_INITIAL_D,
    DEFAULT_INITIAL_J,
    DEFAULT_MAX_STEP,
    DEFAULT_POLICY_COMPARISON_CSV,
    DEFAULT_RAW_DIR,
    DEFAULT_SCR_LIST,
    DEFAULT_SEGMENT_DURATION_LIST,
    DEFAULT_SIM_TIME,
    DEFAULT_SUMMARY_CSV,
    ClosedLoopCampaignConfig,
    plan_closed_loop_campaign,
    run_closed_loop_campaign,
)
from vsm_sim.policy import DEFAULT_BEST_PARAMS_CSV  # noqa: E402


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Step 16 closed-loop segmented VSM campaign across SCR, "
            "disturbance, segment-duration, and controller choices."
        ),
    )
    parser.add_argument("--dry-run", action="store_true", help="Plan cases only.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N deterministic campaign cases.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip a case when its campaign raw JSON already exists.",
    )
    parser.add_argument(
        "--include-ai",
        action="store_true",
        help="Include the AI score-surrogate controller only if the model JSON exists.",
    )
    parser.add_argument(
        "--SCR-list",
        nargs="+",
        default=list(DEFAULT_SCR_LIST),
        help="SCR values for the campaign grid.",
    )
    parser.add_argument(
        "--disturbance-mag-list",
        nargs="+",
        default=list(DEFAULT_DISTURBANCE_MAG_LIST),
        help="Disturbance magnitudes for the campaign grid.",
    )
    parser.add_argument(
        "--controllers",
        nargs="+",
        default=list(DEFAULT_CONTROLLER_LIST),
        help="Controller list. AI still requires --include-ai and an existing model.",
    )
    parser.add_argument(
        "--segment-duration-list",
        nargs="+",
        default=list(DEFAULT_SEGMENT_DURATION_LIST),
        help="Segment durations for the closed-loop runner.",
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
        help="Best-parameter CSV used by the gain-scheduled policy.",
    )
    parser.add_argument(
        "--ai-model-json",
        type=Path,
        default=DEFAULT_AI_MODEL_JSON,
        help="Optional AI score-surrogate model JSON.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Campaign raw JSON directory.",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=DEFAULT_SUMMARY_CSV,
        help="Campaign summary CSV path.",
    )
    parser.add_argument(
        "--action-log-csv",
        type=Path,
        default=DEFAULT_ACTION_LOG_CSV,
        help="Campaign action-log CSV path.",
    )
    parser.add_argument(
        "--policy-comparison-csv",
        type=Path,
        default=DEFAULT_POLICY_COMPARISON_CSV,
        help="Policy comparison CSV path.",
    )
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> ClosedLoopCampaignConfig:
    return ClosedLoopCampaignConfig(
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
        raw_dir=args.raw_dir,
        summary_csv=args.summary_csv,
        action_log_csv=args.action_log_csv,
        policy_comparison_csv=args.policy_comparison_csv,
        best_csv=args.best_csv,
        ai_model_json=args.ai_model_json,
        limit=args.limit,
        dry_run=args.dry_run,
        resume=args.resume,
        include_ai=args.include_ai,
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
    config = config_from_args(args)

    try:
        if args.dry_run:
            plan = plan_closed_loop_campaign(config)
            print(f"Planned campaign cases: {plan['case_count']}")
            print(f"Raw JSON directory: {plan['raw_dir']}")
            print(f"Summary CSV: {plan['summary_csv']}")
            print(f"Action log CSV: {plan['action_log_csv']}")
            print(f"Policy comparison CSV: {plan['policy_comparison_csv']}")
            for index, case in enumerate(plan["cases"], start=1):
                print(
                    f"{index:03d}: case_id={case['case_id']} "
                    f"controller={case['controller_type']} SCR={case['SCR']:g} "
                    f"disturbance_mag={case['disturbance_mag']:g} "
                    f"segment_duration={case['segment_duration']:g}"
                )
            print("Dry run only: MATLAB was not started.")
            return 0

        print("Running closed-loop campaign.")
        print(f"Raw JSON directory: {args.raw_dir}")
        print(f"Summary CSV: {args.summary_csv}")
        print(f"Action log CSV: {args.action_log_csv}")
        print(f"Policy comparison CSV: {args.policy_comparison_csv}")
        result = run_closed_loop_campaign(config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Closed-loop campaign failed before execution: {exc}", file=sys.stderr)
        return 1

    print(f"Campaign status: {result['status']}")
    print(f"Cases planned: {result['case_count']}")
    print(f"Failed cases: {result['failed_count']}")
    integrity = result.get("integrity_report", {})
    if integrity:
        print(f"Integrity status: {integrity.get('status', '')}")
        print(
            "Action rows: "
            f"{integrity.get('actual_action_rows', '')}/"
            f"{integrity.get('expected_action_rows', '')}"
        )
        missing = integrity.get("missing_action_case_ids", [])
        if missing:
            print(f"Cases with missing action rows: {len(missing)}")
    print(f"Summary CSV: {result['summary_csv']}")
    print(f"Action log CSV: {result['action_log_csv']}")
    print(f"Policy comparison CSV: {result['policy_comparison_csv']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
