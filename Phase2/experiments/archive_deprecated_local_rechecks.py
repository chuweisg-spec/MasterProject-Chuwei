#!/usr/bin/env python3
"""Archive deprecated local gamma recheck folders without rerunning simulations."""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEPRECATED_FOLDER_NAMES = ("local_gamma_recheck", "local_gamma_recheck_split")
VALID_LOCAL_RECHECK_FOLDER = "local_gamma_recheck_split_v2"
ARCHIVE_SUBDIR = Path("archive") / "deprecated_local_rechecks"
MANIFEST_NAME = "deprecated_local_rechecks_manifest.csv"
README_NAME = "README.md"
SUMMARY_CSV_NAME = "closed_loop_jd_sweep_summary.csv"
DEPRECATION_REASON = (
    "These folders are incomplete/deprecated local reproduction outputs and "
    "should not be used as paper evidence."
)
MANIFEST_COLUMNS = (
    "original_path",
    "archived_path",
    "moved",
    "reason",
    "closed_loop_jd_sweep_rows",
    "success_count",
    "failed_count",
    "notes",
)


@dataclass(frozen=True)
class SweepCounts:
    closed_loop_jd_sweep_rows: int
    success_count: int
    failed_count: int
    notes: str = ""


@dataclass(frozen=True)
class ArchiveRecord:
    original_path: Path
    archived_path: Path
    moved: bool
    reason: str
    closed_loop_jd_sweep_rows: int
    success_count: int
    failed_count: int
    notes: str

    def manifest_row(self, repo_root: Path) -> dict[str, object]:
        return {
            "original_path": _display_path(self.original_path, repo_root),
            "archived_path": _display_path(self.archived_path, repo_root),
            "moved": str(self.moved).lower(),
            "reason": self.reason,
            "closed_loop_jd_sweep_rows": self.closed_loop_jd_sweep_rows,
            "success_count": self.success_count,
            "failed_count": self.failed_count,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class ArchiveRunResult:
    dry_run: bool
    archive_root: Path
    manifest_path: Path
    readme_path: Path
    records: tuple[ArchiveRecord, ...]

    @property
    def moved_count(self) -> int:
        return sum(1 for record in self.records if record.moved)


def archive_deprecated_local_rechecks(
    *,
    phase2_dir: Path | str = PROJECT_DIR,
    execute: bool = False,
) -> ArchiveRunResult:
    """Archive known deprecated local recheck folders under results/archive."""
    phase2_path = Path(phase2_dir).resolve()
    repo_root = phase2_path.parent.resolve()
    results_dir = (phase2_path / "results").resolve()
    archive_root = (results_dir / ARCHIVE_SUBDIR).resolve()
    manifest_path = archive_root / MANIFEST_NAME
    readme_path = archive_root / README_NAME

    _assert_inside(results_dir, phase2_path, "results directory")
    _assert_inside(archive_root, results_dir, "archive directory")

    records = tuple(
        _archive_one_folder(
            folder_name=folder_name,
            results_dir=results_dir,
            archive_root=archive_root,
            execute=execute,
        )
        for folder_name in DEPRECATED_FOLDER_NAMES
    )

    archive_root.mkdir(parents=True, exist_ok=True)
    _write_manifest(manifest_path, records, repo_root)
    _write_readme(readme_path)
    return ArchiveRunResult(
        dry_run=not execute,
        archive_root=archive_root,
        manifest_path=manifest_path,
        readme_path=readme_path,
        records=records,
    )


def _archive_one_folder(
    *,
    folder_name: str,
    results_dir: Path,
    archive_root: Path,
    execute: bool,
) -> ArchiveRecord:
    source = (results_dir / folder_name).resolve()
    destination = (archive_root / folder_name).resolve()
    _assert_inside(source, results_dir, f"source {folder_name}")
    _assert_inside(destination, archive_root, f"archive destination {folder_name}")

    source_exists = source.exists()
    destination_exists = destination.exists()
    counts = _read_sweep_counts(source if source_exists else destination)
    notes = _combine_notes(counts.notes)
    moved = False

    if source_exists and not source.is_dir():
        notes = _combine_notes(notes, "source exists but is not a directory; skipped")
    elif source_exists and destination_exists:
        notes = _combine_notes(
            notes,
            "archive destination already exists; source left in place to avoid overwrite",
        )
    elif source_exists and execute:
        archive_root.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
        moved = True
        notes = _combine_notes(notes, "moved to archive")
    elif source_exists:
        notes = _combine_notes(notes, "dry-run only; source left in place")
    elif destination_exists:
        notes = _combine_notes(notes, "source missing; archive destination already exists")
    else:
        notes = _combine_notes(notes, "source missing; nothing to archive")

    return ArchiveRecord(
        original_path=source,
        archived_path=destination,
        moved=moved,
        reason=DEPRECATION_REASON,
        closed_loop_jd_sweep_rows=counts.closed_loop_jd_sweep_rows,
        success_count=counts.success_count,
        failed_count=counts.failed_count,
        notes=notes,
    )


def _read_sweep_counts(folder: Path) -> SweepCounts:
    summary_path = folder / SUMMARY_CSV_NAME
    if not folder.exists():
        return SweepCounts(0, 0, 0, "summary CSV unavailable because folder is absent")
    if not summary_path.is_file():
        return SweepCounts(0, 0, 0, "summary CSV missing")

    rows = 0
    success_count = 0
    failed_count = 0
    with summary_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows += 1
            status = str(row.get("status", "")).strip().lower()
            if status == "success":
                success_count += 1
            elif status == "failed":
                failed_count += 1
    return SweepCounts(rows, success_count, failed_count)


def _write_manifest(
    manifest_path: Path,
    records: Iterable[ArchiveRecord],
    repo_root: Path,
) -> None:
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for record in records:
            writer.writerow(record.manifest_row(repo_root))


def _write_readme(readme_path: Path) -> None:
    content = f"""# Deprecated Local Rechecks Archive

This directory preserves incomplete/deprecated local reproduction folders for auditability.

Do not use these archived folders as paper evidence. The valid local reproduction result is `Phase2/results/{VALID_LOCAL_RECHECK_FOLDER}/`.

Deprecated folders covered by this archive:

- `Phase2/results/local_gamma_recheck/`
- `Phase2/results/local_gamma_recheck_split/`

The manifest `{MANIFEST_NAME}` records the original path, archived path, whether a folder was moved during the latest run, the deprecation reason, and closed-loop J/D sweep row counts.
"""
    readme_path.write_text(content, encoding="utf-8")


def _assert_inside(path: Path, parent: Path, label: str) -> None:
    try:
        path.relative_to(parent)
    except ValueError as exc:
        raise ValueError(f"{label} is outside expected root: {path}") from exc


def _combine_notes(*parts: str) -> str:
    return "; ".join(part for part in parts if part)


def _display_path(path: Path, repo_root: Path) -> str:
    try:
        relative = path.resolve().relative_to(repo_root)
    except ValueError:
        return path.as_posix()
    return relative.as_posix()


def _print_records(records: Sequence[ArchiveRecord], repo_root: Path, execute: bool) -> None:
    for record in records:
        source = _display_path(record.original_path, repo_root)
        destination = _display_path(record.archived_path, repo_root)
        if record.moved:
            print(f"MOVED: {source} -> {destination}")
        elif record.original_path.exists() and not record.archived_path.exists():
            print(f"WOULD MOVE: {source} -> {destination}")
        else:
            action = "SKIP" if execute else "WOULD SKIP"
            print(f"{action}: {source} -> {destination} ({record.notes})")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Archive deprecated local gamma recheck folders under "
            "Phase2/results/archive/deprecated_local_rechecks."
        ),
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually move folders. Without this flag, only a dry-run manifest is written.",
    )
    parser.add_argument(
        "--phase2-dir",
        type=Path,
        default=PROJECT_DIR,
        help="Path to the Phase2 directory. Defaults to this script's parent project.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = archive_deprecated_local_rechecks(
            phase2_dir=args.phase2_dir,
            execute=args.execute,
        )
    except (OSError, ValueError) as exc:
        print(f"Archive deprecated local rechecks failed: {exc}", file=sys.stderr)
        return 1

    _print_records(result.records, Path(args.phase2_dir).resolve().parent, args.execute)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
