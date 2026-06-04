#!/usr/bin/env python3
"""Evaluate the Step 12 offline gain-scheduled policy against sweep rows."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.objectives import parse_optional_float  # noqa: E402
from vsm_sim.policy import (  # noqa: E402
    DEFAULT_BEST_PARAMS_CSV,
    GainScheduledVSMPolicy,
)
from vsm_sim.sweep import METRIC_COLUMNS  # noqa: E402


DEFAULT_SUMMARY_CSV = PROJECT_DIR / "results" / "summary" / "batch_sweep_summary.csv"
DEFAULT_OUTPUT_CSV = PROJECT_DIR / "results" / "summary" / "policy_vs_baseline.csv"
SUMMARY_VALUE_COLUMNS = ("score", *METRIC_COLUMNS)

OUTPUT_COLUMNS = (
    "SCR",
    "disturbance_mag",
    "baseline_J",
    "baseline_D",
    "policy_J",
    "policy_D",
    "policy_match_type",
    "policy_score",
    "baseline_existing_score",
    "policy_existing_score",
    *(f"baseline_{column}" for column in METRIC_COLUMNS),
    *(f"policy_{column}" for column in METRIC_COLUMNS),
    "status",
    "error_message",
)


def evaluate_policy_csv(
    *,
    best_csv: Path | str = DEFAULT_BEST_PARAMS_CSV,
    summary_csv: Path | str = DEFAULT_SUMMARY_CSV,
    output_csv: Path | str = DEFAULT_OUTPUT_CSV,
    baseline_J: float = 0.10,
    baseline_D: float = 2.0,
) -> List[Dict[str, Any]]:
    """Compare fixed baseline J,D with policy J,D using existing summary rows."""
    summary_path = Path(summary_csv)
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Batch sweep summary CSV does not exist: {summary_path}. "
            "Run the batch sweep first or use --dry-run to print policy "
            "recommendations without evaluation."
        )
    if not summary_path.is_file():
        raise FileNotFoundError(f"Batch sweep summary CSV is not a file: {summary_path}")

    policy = GainScheduledVSMPolicy(best_csv=best_csv)
    summary_rows = _read_csv(summary_path)
    rows = evaluate_policy_rows(
        policy=policy,
        summary_rows=summary_rows,
        baseline_J=baseline_J,
        baseline_D=baseline_D,
    )
    _write_output_csv(Path(output_csv), rows)
    return rows


def evaluate_policy_rows(
    *,
    policy: GainScheduledVSMPolicy,
    summary_rows: Sequence[Mapping[str, Any]],
    baseline_J: float = 0.10,
    baseline_D: float = 2.0,
) -> List[Dict[str, Any]]:
    """Evaluate policy recommendations against already available sweep results."""
    baseline_j = _required_finite_float(baseline_J, "baseline_J")
    baseline_d = _required_finite_float(baseline_D, "baseline_D")
    success_index = _successful_summary_index(summary_rows)

    output_rows: List[Dict[str, Any]] = []
    for scr, disturbance_mag in _policy_scenarios(policy.rows):
        recommendation = policy.recommend(SCR=scr, disturbance_mag=disturbance_mag)
        row = {column: "" for column in OUTPUT_COLUMNS}
        row.update(
            {
                "SCR": scr,
                "disturbance_mag": disturbance_mag,
                "baseline_J": baseline_j,
                "baseline_D": baseline_d,
                "policy_J": recommendation["J"],
                "policy_D": recommendation["D"],
                "policy_match_type": recommendation["match_type"],
                "policy_score": recommendation["score"],
            }
        )

        baseline_row = success_index.get(
            _case_key(scr, disturbance_mag, baseline_j, baseline_d)
        )
        policy_row = success_index.get(
            _case_key(
                scr,
                disturbance_mag,
                recommendation["J"],
                recommendation["D"],
            )
        )

        _copy_summary_values(row, "baseline", baseline_row)
        _copy_summary_values(row, "policy", policy_row)

        missing = []
        if baseline_row is None:
            missing.append(
                "baseline successful row "
                f"(J={baseline_j}, D={baseline_d})"
            )
        if policy_row is None:
            missing.append(
                "policy successful row "
                f"(J={recommendation['J']}, D={recommendation['D']})"
            )

        if not missing:
            row["status"] = "success"
            row["error_message"] = ""
        elif len(missing) == 2:
            row["status"] = "missing_baseline_and_policy_rows"
            row["error_message"] = (
                "Missing "
                + " and ".join(missing)
                + f" for SCR={scr}, disturbance_mag={disturbance_mag}."
            )
        elif baseline_row is None:
            row["status"] = "missing_baseline_row"
            row["error_message"] = (
                f"Missing {missing[0]} for SCR={scr}, "
                f"disturbance_mag={disturbance_mag}."
            )
        else:
            row["status"] = "missing_policy_row"
            row["error_message"] = (
                f"Missing {missing[0]} for SCR={scr}, "
                f"disturbance_mag={disturbance_mag}."
            )

        output_rows.append(row)

    return output_rows


def dry_run_recommendations(
    best_csv: Path | str = DEFAULT_BEST_PARAMS_CSV,
) -> List[Dict[str, Any]]:
    """Return policy recommendations for the conditions present in best_csv."""
    policy = GainScheduledVSMPolicy(best_csv=best_csv)
    return [
        policy.recommend(SCR=scr, disturbance_mag=disturbance_mag)
        for scr, disturbance_mag in _policy_scenarios(policy.rows)
    ]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the offline gain-scheduled VSM policy against existing "
            "batch sweep rows. This script does not run Simulink."
        ),
    )
    parser.add_argument(
        "--best-csv",
        type=Path,
        default=DEFAULT_BEST_PARAMS_CSV,
        help="Step 11 best-parameter CSV used by the policy.",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=DEFAULT_SUMMARY_CSV,
        help="Existing Step 10 batch sweep summary CSV used for offline matching.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Output policy-vs-baseline comparison CSV.",
    )
    parser.add_argument(
        "--baseline-J",
        type=float,
        default=0.10,
        help="Fixed baseline virtual inertia J.",
    )
    parser.add_argument(
        "--baseline-D",
        type=float,
        default=2.0,
        help="Fixed baseline damping D.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print policy recommendations only; do not require a summary CSV.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        if args.dry_run:
            recommendations = dry_run_recommendations(best_csv=args.best_csv)
            print(f"Best-parameter CSV: {args.best_csv}")
            print("Dry-run recommendations:")
            for recommendation in recommendations:
                print(
                    "SCR={SCR:g}, disturbance_mag={disturbance_mag:g} -> "
                    "J={J:g}, D={D:g}, match={match_type}, score={score:g}".format(
                        **recommendation
                    )
                )
            return 0

        rows = evaluate_policy_csv(
            best_csv=args.best_csv,
            summary_csv=args.summary_csv,
            output_csv=args.output_csv,
            baseline_J=args.baseline_J,
            baseline_D=args.baseline_D,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Policy evaluation failed: {exc}", file=sys.stderr)
        return 1

    print(f"Best-parameter CSV: {args.best_csv}")
    print(f"Summary CSV: {args.summary_csv}")
    print(f"Output CSV: {args.output_csv}")
    print(f"Rows written: {len(rows)}")
    return 0


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader)


def _write_output_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(OUTPUT_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in OUTPUT_COLUMNS})


def _policy_scenarios(rows: Sequence[Mapping[str, Any]]) -> List[Tuple[float, float]]:
    scenarios = {
        (
            _required_finite_float(row.get("SCR"), "SCR"),
            _required_finite_float(row.get("disturbance_mag"), "disturbance_mag"),
        )
        for row in rows
    }
    return sorted(scenarios)


def _successful_summary_index(
    rows: Sequence[Mapping[str, Any]],
) -> Dict[Tuple[float, float, float, float], Mapping[str, Any]]:
    index: Dict[Tuple[float, float, float, float], Mapping[str, Any]] = {}
    for row in rows:
        if str(row.get("status", "")).strip().lower() != "success":
            continue

        scr = parse_optional_float(row.get("SCR"))
        disturbance_mag = parse_optional_float(row.get("disturbance_mag"))
        j_value = parse_optional_float(row.get("J"))
        d_value = parse_optional_float(row.get("D"))
        if None in (scr, disturbance_mag, j_value, d_value):
            continue

        key = _case_key(scr, disturbance_mag, j_value, d_value)
        if key not in index:
            index[key] = row
    return index


def _case_key(
    scr: float,
    disturbance_mag: float,
    j_value: float,
    d_value: float,
) -> Tuple[float, float, float, float]:
    return (
        round(float(scr), 12),
        round(float(disturbance_mag), 12),
        round(float(j_value), 12),
        round(float(d_value), 12),
    )


def _copy_summary_values(
    output_row: Dict[str, Any],
    prefix: str,
    summary_row: Mapping[str, Any] | None,
) -> None:
    if summary_row is None:
        return

    for column in SUMMARY_VALUE_COLUMNS:
        output_column = (
            f"{prefix}_existing_score" if column == "score" else f"{prefix}_{column}"
        )
        output_row[output_column] = summary_row.get(column, "")


def _required_finite_float(value: Any, name: str) -> float:
    parsed = parse_optional_float(value)
    if parsed is None:
        raise ValueError(f"{name} must be numeric and finite.")
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
