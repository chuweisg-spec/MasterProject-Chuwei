#!/usr/bin/env python3
"""Repair Step 16 closed-loop campaign CSV outputs without rerunning MATLAB."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.closed_loop_campaign import (  # noqa: E402
    DEFAULT_ACTION_LOG_CSV,
    DEFAULT_RAW_DIR,
    DEFAULT_SUMMARY_CSV,
    SUMMARY_COLUMNS,
    read_campaign_action_log_csv,
    read_summary_csv,
    write_campaign_action_log_csv,
    write_summary_csv,
)


DEFAULT_EXPECTED_SUMMARY_ROWS = 36
STEP_16B_SUMMARY_FIELDS = (
    "per_case_action_log_path",
    "action_log_recovery_status",
    "action_log_recovery_message",
)


@dataclass(frozen=True)
class RepairIntegrityReport:
    """Post-repair consistency checks for campaign summary and action logs."""

    expected_summary_rows: int
    actual_summary_rows: int
    expected_action_rows: int
    actual_action_rows: int
    missing_action_case_ids: tuple[str, ...]
    extra_action_case_ids: tuple[str, ...]
    missing_per_case_action_logs: tuple[str, ...]
    per_case_action_count_mismatches: tuple[str, ...]
    action_rows_without_case_id: int

    @property
    def status(self) -> str:
        if self.actual_summary_rows != self.expected_summary_rows:
            return "summary_row_count_mismatch"
        if self.action_rows_without_case_id:
            return "action_rows_without_case_id"
        if self.extra_action_case_ids:
            return "extra_action_case_ids"
        if self.missing_action_case_ids:
            return "missing_action_case_ids"
        if self.actual_action_rows != self.expected_action_rows:
            return "aggregate_action_row_count_mismatch"
        if self.missing_per_case_action_logs:
            return "missing_per_case_action_logs"
        if self.per_case_action_count_mismatches:
            return "per_case_action_count_mismatch"
        return "pass"

    def to_dict(self) -> Dict[str, object]:
        return {
            "expected_summary_rows": self.expected_summary_rows,
            "actual_summary_rows": self.actual_summary_rows,
            "expected_action_rows": self.expected_action_rows,
            "actual_action_rows": self.actual_action_rows,
            "missing_action_case_ids": list(self.missing_action_case_ids),
            "extra_action_case_ids": list(self.extra_action_case_ids),
            "missing_per_case_action_logs": list(self.missing_per_case_action_logs),
            "per_case_action_count_mismatches": list(
                self.per_case_action_count_mismatches
            ),
            "action_rows_without_case_id": self.action_rows_without_case_id,
            "status": self.status,
        }


@dataclass(frozen=True)
class CampaignRepairResult:
    """Summary of a dry run or completed campaign output repair."""

    summary_csv: Path
    action_log_csv: Path
    raw_dir: Path
    dry_run: bool
    summary_rows: int
    aggregate_action_rows: int
    summary_columns: int
    per_case_logs_planned: int
    per_case_logs_written: int
    summary_updated: bool
    integrity_report: RepairIntegrityReport

    @property
    def status(self) -> str:
        if self.dry_run:
            return "dry_run"
        return self.integrity_report.status


def repair_closed_loop_campaign_outputs(
    *,
    summary_csv: Path | str = DEFAULT_SUMMARY_CSV,
    action_log_csv: Path | str = DEFAULT_ACTION_LOG_CSV,
    raw_dir: Path | str = DEFAULT_RAW_DIR,
    dry_run: bool = False,
    expected_summary_rows: int | None = None,
) -> CampaignRepairResult:
    """Split aggregate action rows by case and update the Step 16B summary schema."""
    summary_path = Path(summary_csv)
    action_log_path = Path(action_log_csv)
    raw_path = Path(raw_dir)

    summary_rows = read_summary_csv(summary_path)
    action_rows = read_campaign_action_log_csv(action_log_path)
    action_rows_by_case = _group_action_rows_by_case(action_rows)
    updated_summary_rows = _updated_summary_rows(
        summary_rows=summary_rows,
        action_rows_by_case=action_rows_by_case,
        raw_dir=raw_path,
    )
    case_ids_to_write = _case_ids_to_write(updated_summary_rows, action_rows_by_case)

    if not dry_run:
        raw_path.mkdir(parents=True, exist_ok=True)
        for case_id in case_ids_to_write:
            write_campaign_action_log_csv(
                _per_case_action_log_path(raw_path, case_id),
                action_rows_by_case.get(case_id, []),
            )
        write_summary_csv(summary_path, updated_summary_rows)

    default_expected = len(updated_summary_rows)
    integrity_report = validate_repaired_campaign_integrity(
        summary_rows=updated_summary_rows,
        action_rows=action_rows,
        raw_dir=raw_path,
        expected_summary_rows=expected_summary_rows or default_expected,
        require_per_case_files=not dry_run,
    )
    return CampaignRepairResult(
        summary_csv=summary_path,
        action_log_csv=action_log_path,
        raw_dir=raw_path,
        dry_run=dry_run,
        summary_rows=len(updated_summary_rows),
        aggregate_action_rows=len(action_rows),
        summary_columns=len(SUMMARY_COLUMNS),
        per_case_logs_planned=len(case_ids_to_write),
        per_case_logs_written=0 if dry_run else len(case_ids_to_write),
        summary_updated=not dry_run,
        integrity_report=integrity_report,
    )


def validate_repaired_campaign_integrity(
    *,
    summary_rows: Sequence[Mapping[str, object]],
    action_rows: Sequence[Mapping[str, object]],
    raw_dir: Path | str,
    expected_summary_rows: int,
    require_per_case_files: bool = True,
) -> RepairIntegrityReport:
    """Validate aggregate and per-case action-log consistency."""
    raw_path = Path(raw_dir)
    action_rows_by_case = _group_action_rows_by_case(action_rows)
    summary_case_ids = {
        str(row.get("case_id", "")).strip()
        for row in summary_rows
        if str(row.get("case_id", "")).strip()
    }
    successful_rows = [
        row
        for row in summary_rows
        if str(row.get("status", "")).strip().lower() == "success"
    ]

    expected_action_rows = 0
    missing_action_case_ids: List[str] = []
    missing_per_case_logs: List[str] = []
    per_case_mismatches: List[str] = []

    for row in successful_rows:
        case_id = str(row.get("case_id", "")).strip()
        expected_count = _parse_action_count(row.get("action_count"), case_id=case_id)
        expected_action_rows += expected_count
        aggregate_count = len(action_rows_by_case.get(case_id, []))
        if expected_count > 0 and aggregate_count == 0:
            missing_action_case_ids.append(case_id)

        if require_per_case_files:
            per_case_path = _summary_per_case_path(row, raw_path, case_id)
            if not per_case_path.is_file():
                missing_per_case_logs.append(case_id)
                continue
            per_case_count = len(read_campaign_action_log_csv(per_case_path))
            if per_case_count != expected_count:
                per_case_mismatches.append(
                    f"{case_id}: expected {expected_count}, found {per_case_count}"
                )
        elif aggregate_count != expected_count:
            per_case_mismatches.append(
                f"{case_id}: expected {expected_count}, found {aggregate_count}"
            )

    extra_action_case_ids = sorted(
        case_id for case_id in action_rows_by_case if case_id not in summary_case_ids
    )
    return RepairIntegrityReport(
        expected_summary_rows=expected_summary_rows,
        actual_summary_rows=len(summary_rows),
        expected_action_rows=expected_action_rows,
        actual_action_rows=len(action_rows),
        missing_action_case_ids=tuple(sorted(missing_action_case_ids)),
        extra_action_case_ids=tuple(extra_action_case_ids),
        missing_per_case_action_logs=tuple(sorted(missing_per_case_logs)),
        per_case_action_count_mismatches=tuple(sorted(per_case_mismatches)),
        action_rows_without_case_id=_count_action_rows_without_case_id(action_rows),
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Repair closed-loop campaign outputs by rebuilding per-case action logs "
            "from the aggregate action-log CSV and updating the Step 16B summary schema."
        ),
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=DEFAULT_SUMMARY_CSV,
        help="Campaign summary CSV to update.",
    )
    parser.add_argument(
        "--action-log-csv",
        type=Path,
        default=DEFAULT_ACTION_LOG_CSV,
        help="Aggregate campaign action-log CSV to split.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory where per-case action CSVs should be written.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned repairs without writing files.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    expected_summary_rows = (
        DEFAULT_EXPECTED_SUMMARY_ROWS if _uses_default_paths(args) else None
    )

    try:
        result = repair_closed_loop_campaign_outputs(
            summary_csv=args.summary_csv,
            action_log_csv=args.action_log_csv,
            raw_dir=args.raw_dir,
            dry_run=args.dry_run,
            expected_summary_rows=expected_summary_rows,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Repair failed: {exc}", file=sys.stderr)
        return 1

    _print_result(result)
    if result.dry_run:
        return 0
    return 0 if result.integrity_report.status == "pass" else 1


def _updated_summary_rows(
    *,
    summary_rows: Sequence[Mapping[str, object]],
    action_rows_by_case: Mapping[str, Sequence[Mapping[str, object]]],
    raw_dir: Path,
) -> List[Dict[str, object]]:
    updated_rows: List[Dict[str, object]] = []
    for row in summary_rows:
        updated = {column: row.get(column, "") for column in SUMMARY_COLUMNS}
        case_id = str(row.get("case_id", "")).strip()
        if _is_success(row) and case_id:
            expected_count = _parse_action_count(row.get("action_count"), case_id=case_id)
            actual_count = len(action_rows_by_case.get(case_id, []))
            updated["per_case_action_log_path"] = str(
                _per_case_action_log_path(raw_dir, case_id)
            )
            updated["action_log_recovery_status"] = "repaired_from_aggregate"
            updated["action_log_recovery_message"] = _mismatch_message(
                expected_count=expected_count,
                actual_count=actual_count,
            )
        elif not updated.get("action_log_recovery_status"):
            updated["action_log_recovery_status"] = "not_applicable"
        updated_rows.append(updated)
    return updated_rows


def _group_action_rows_by_case(
    action_rows: Sequence[Mapping[str, object]],
) -> Dict[str, List[Mapping[str, object]]]:
    grouped: Dict[str, List[Mapping[str, object]]] = {}
    for row in action_rows:
        case_id = str(row.get("case_id", "")).strip()
        if case_id:
            grouped.setdefault(case_id, []).append(row)
    return grouped


def _case_ids_to_write(
    summary_rows: Sequence[Mapping[str, object]],
    action_rows_by_case: Mapping[str, Sequence[Mapping[str, object]]],
) -> tuple[str, ...]:
    case_ids = set(action_rows_by_case)
    case_ids.update(
        str(row.get("case_id", "")).strip()
        for row in summary_rows
        if _is_success(row) and str(row.get("case_id", "")).strip()
    )
    return tuple(sorted(case_ids))


def _summary_per_case_path(row: Mapping[str, object], raw_dir: Path, case_id: str) -> Path:
    value = str(row.get("per_case_action_log_path", "")).strip()
    if value:
        return Path(value)
    return _per_case_action_log_path(raw_dir, case_id)


def _per_case_action_log_path(raw_dir: Path, case_id: str) -> Path:
    return raw_dir / f"{case_id}__actions.csv"


def _is_success(row: Mapping[str, object]) -> bool:
    return str(row.get("status", "")).strip().lower() == "success"


def _parse_action_count(value: object, *, case_id: str) -> int:
    if value in (None, ""):
        return 0
    try:
        number = float(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid action_count for case {case_id}: {value}") from exc
    if number < 0 or not number.is_integer():
        raise ValueError(f"Invalid action_count for case {case_id}: {value}")
    return int(number)


def _mismatch_message(*, expected_count: int, actual_count: int) -> str:
    if expected_count == actual_count:
        return ""
    return (
        f"Aggregate action log has {actual_count} row(s), "
        f"but summary action_count is {expected_count}."
    )


def _count_action_rows_without_case_id(
    action_rows: Sequence[Mapping[str, object]],
) -> int:
    return sum(1 for row in action_rows if not str(row.get("case_id", "")).strip())


def _uses_default_paths(args: argparse.Namespace) -> bool:
    return (
        Path(args.summary_csv).resolve() == Path(DEFAULT_SUMMARY_CSV).resolve()
        and Path(args.action_log_csv).resolve() == Path(DEFAULT_ACTION_LOG_CSV).resolve()
        and Path(args.raw_dir).resolve() == Path(DEFAULT_RAW_DIR).resolve()
    )


def _print_result(result: CampaignRepairResult) -> None:
    mode = "Dry run" if result.dry_run else "Repair"
    print(f"{mode} status: {result.status}")
    print(f"Summary CSV: {result.summary_csv}")
    print(f"Action log CSV: {result.action_log_csv}")
    print(f"Raw directory: {result.raw_dir}")
    print(f"Summary rows: {result.summary_rows}")
    print(f"Summary columns after repair: {result.summary_columns}")
    print(f"Aggregate action rows: {result.aggregate_action_rows}")
    print(f"Per-case action logs planned: {result.per_case_logs_planned}")
    print(f"Per-case action logs written: {result.per_case_logs_written}")
    if result.dry_run:
        print("Dry run only: no files were written.")
    integrity = result.integrity_report
    print(f"Integrity status: {integrity.status}")
    print(
        "Action rows: "
        f"{integrity.actual_action_rows}/{integrity.expected_action_rows}"
    )
    if integrity.missing_action_case_ids:
        print(f"Missing action case IDs: {len(integrity.missing_action_case_ids)}")
    if integrity.per_case_action_count_mismatches:
        print(
            "Per-case action count mismatches: "
            f"{len(integrity.per_case_action_count_mismatches)}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
