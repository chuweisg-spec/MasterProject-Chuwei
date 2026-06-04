#!/usr/bin/env python3
"""Replay completed simulations through the Step 13 shadow online policy."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.online_control import (  # noqa: E402
    GainScheduledOnlineController,
    has_finite_shadow_metadata,
    replay_result_shadow_mode,
    require_finite_shadow_metadata,
)
from vsm_sim.policy import DEFAULT_BEST_PARAMS_CSV, GainScheduledVSMPolicy  # noqa: E402


DEFAULT_RAW_DIR = PROJECT_DIR / "results" / "raw"
DEFAULT_OUTPUT_CSV = PROJECT_DIR / "results" / "summary" / "shadow_online_policy_log.csv"

SHADOW_OUTPUT_COLUMNS = (
    "source_json",
    "case_id",
    "t",
    "J",
    "D",
    "source",
    "controller_type",
    "SCR",
    "disturbance_mag",
    "observed_freq",
    "observed_voltage",
    "observed_P",
    "observed_Q",
    "estimated_rocof",
    "buffer_size",
    "reason",
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Replay existing raw result JSON files through an online VSM "
            "controller in shadow mode. This script does not run Simulink."
        ),
    )
    parser.add_argument(
        "--input-json",
        type=Path,
        default=None,
        help="Replay one raw result JSON file.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory of raw result JSON files used when --input-json is absent.",
    )
    parser.add_argument(
        "--best-csv",
        type=Path,
        default=DEFAULT_BEST_PARAMS_CSV,
        help="Step 11 best-parameter CSV used by the gain-scheduled policy.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Output shadow-mode action log CSV.",
    )
    parser.add_argument(
        "--decision-interval",
        type=float,
        default=0.1,
        help="Controller decision interval in seconds.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N valid raw JSON files.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned files and do not write output.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        planned_files = plan_shadow_replay_files(
            input_json=args.input_json,
            raw_dir=args.raw_dir,
            limit=args.limit,
        )
        if args.dry_run:
            print(f"Best-parameter CSV: {args.best_csv}")
            print(f"Decision interval: {args.decision_interval:g}")
            print(f"Planned valid JSON files: {len(planned_files)}")
            for index, path in enumerate(planned_files, start=1):
                print(f"{index:03d}: {path}")
            print("Dry run only: no output CSV was written.")
            return 0

        policy = GainScheduledVSMPolicy(best_csv=args.best_csv)
        rows = run_shadow_policy_for_files(
            json_paths=planned_files,
            policy=policy,
            output_csv=args.output_csv,
            decision_interval=args.decision_interval,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Shadow online policy failed: {exc}", file=sys.stderr)
        return 1

    print(f"Best-parameter CSV: {args.best_csv}")
    print(f"Output CSV: {args.output_csv}")
    print(f"Input JSON files processed: {len(planned_files)}")
    print(f"Action rows written: {len(rows)}")
    return 0


def plan_shadow_replay_files(
    *,
    input_json: Path | None = None,
    raw_dir: Path = DEFAULT_RAW_DIR,
    limit: int | None = None,
) -> List[Path]:
    """Return valid raw result JSON files for shadow replay."""
    if limit is not None and limit < 0:
        raise ValueError("limit must be >= 0.")

    if input_json is not None:
        path = Path(input_json)
        result = load_raw_result_json(path)
        require_finite_shadow_metadata(result.get("meta"))
        return [path]

    raw_path = Path(raw_dir)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw JSON directory does not exist: {raw_path}")
    if not raw_path.is_dir():
        raise FileNotFoundError(f"Raw JSON path is not a directory: {raw_path}")

    valid_paths: List[Path] = []
    for path in sorted(raw_path.glob("*.json")):
        try:
            result = load_raw_result_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        if not has_finite_shadow_metadata(result.get("meta")):
            continue

        valid_paths.append(path)
        if limit is not None and len(valid_paths) >= limit:
            break
    return valid_paths


def run_shadow_policy_for_files(
    *,
    json_paths: Sequence[Path],
    policy: GainScheduledVSMPolicy,
    output_csv: Path,
    decision_interval: float = 0.1,
) -> List[Dict[str, Any]]:
    """Replay JSON files and write a stable action-log CSV."""
    controller = GainScheduledOnlineController(policy=policy)
    output_rows: List[Dict[str, Any]] = []

    for path in json_paths:
        result = load_raw_result_json(Path(path))
        actions = replay_result_shadow_mode(
            result,
            controller,
            decision_interval=decision_interval,
        )
        case_id = _case_id_for_result(result, Path(path))
        for action in actions:
            output_rows.append(
                _format_output_row(
                    source_json=Path(path),
                    case_id=case_id,
                    action=action,
                )
            )

    write_shadow_output_csv(output_csv, output_rows)
    return output_rows


def load_raw_result_json(path: Path) -> Dict[str, Any]:
    """Load raw JSON without modifying or re-saving it."""
    json_path = Path(path)
    if not json_path.exists():
        raise FileNotFoundError(f"Raw result JSON does not exist: {json_path}")
    if not json_path.is_file():
        raise FileNotFoundError(f"Raw result JSON is not a file: {json_path}")

    with json_path.open("r", encoding="utf-8") as f:
        result = json.load(f)
    if not isinstance(result, dict):
        raise ValueError(f"Raw result JSON must contain an object: {json_path}")
    return result


def write_shadow_output_csv(
    output_csv: Path,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(SHADOW_OUTPUT_COLUMNS),
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {column: row.get(column, "") for column in SHADOW_OUTPUT_COLUMNS}
            )


def _format_output_row(
    *,
    source_json: Path,
    case_id: str,
    action: Mapping[str, Any],
) -> Dict[str, Any]:
    row = {column: "" for column in SHADOW_OUTPUT_COLUMNS}
    row["source_json"] = str(source_json)
    row["case_id"] = case_id
    for column in SHADOW_OUTPUT_COLUMNS:
        if column in ("source_json", "case_id"):
            continue
        row[column] = action.get(column, "")
    return row


def _case_id_for_result(result: Mapping[str, Any], path: Path) -> str:
    meta = result.get("meta", {})
    if isinstance(meta, Mapping):
        case_id = meta.get("case_id")
        if case_id not in (None, ""):
            return str(case_id)
    return path.stem


if __name__ == "__main__":
    raise SystemExit(main())
