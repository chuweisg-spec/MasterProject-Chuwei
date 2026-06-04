import csv
from pathlib import Path

from experiments.archive_deprecated_local_rechecks import (
    MANIFEST_NAME,
    README_NAME,
    archive_deprecated_local_rechecks,
)


def test_dry_run_does_not_move_folders(tmp_path: Path) -> None:
    phase2_dir = make_phase2_fixture(tmp_path)

    result = archive_deprecated_local_rechecks(phase2_dir=phase2_dir)

    assert result.dry_run is True
    assert (phase2_dir / "results" / "local_gamma_recheck").is_dir()
    assert (phase2_dir / "results" / "local_gamma_recheck_split").is_dir()
    assert not (
        phase2_dir
        / "results"
        / "archive"
        / "deprecated_local_rechecks"
        / "local_gamma_recheck"
    ).exists()
    assert result.moved_count == 0


def test_execute_moves_deprecated_folders(tmp_path: Path) -> None:
    phase2_dir = make_phase2_fixture(tmp_path)

    result = archive_deprecated_local_rechecks(phase2_dir=phase2_dir, execute=True)

    archive_root = phase2_dir / "results" / "archive" / "deprecated_local_rechecks"
    assert result.moved_count == 2
    assert not (phase2_dir / "results" / "local_gamma_recheck").exists()
    assert not (phase2_dir / "results" / "local_gamma_recheck_split").exists()
    assert (archive_root / "local_gamma_recheck" / "marker.txt").read_text(
        encoding="utf-8"
    ) == "local_gamma_recheck"
    assert (archive_root / "local_gamma_recheck_split" / "marker.txt").read_text(
        encoding="utf-8"
    ) == "local_gamma_recheck_split"


def test_existing_archive_destination_is_not_overwritten(tmp_path: Path) -> None:
    phase2_dir = make_phase2_fixture(tmp_path)
    archive_destination = (
        phase2_dir
        / "results"
        / "archive"
        / "deprecated_local_rechecks"
        / "local_gamma_recheck"
    )
    archive_destination.mkdir(parents=True)
    (archive_destination / "marker.txt").write_text("already archived", encoding="utf-8")

    result = archive_deprecated_local_rechecks(phase2_dir=phase2_dir, execute=True)

    assert (phase2_dir / "results" / "local_gamma_recheck").is_dir()
    assert (archive_destination / "marker.txt").read_text(encoding="utf-8") == (
        "already archived"
    )
    conflict_record = next(
        record
        for record in result.records
        if record.original_path.name == "local_gamma_recheck"
    )
    assert conflict_record.moved is False
    assert "archive destination already exists" in conflict_record.notes


def test_manifest_and_readme_are_written(tmp_path: Path) -> None:
    phase2_dir = make_phase2_fixture(tmp_path)

    result = archive_deprecated_local_rechecks(phase2_dir=phase2_dir, execute=True)

    manifest_path = result.archive_root / MANIFEST_NAME
    readme_path = result.archive_root / README_NAME
    assert manifest_path.is_file()
    assert readme_path.is_file()

    with manifest_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[0]["reason"].endswith("should not be used as paper evidence.")
    assert rows[0]["closed_loop_jd_sweep_rows"] == "3"
    assert rows[0]["success_count"] == "2"
    assert rows[0]["failed_count"] == "1"
    assert "local_gamma_recheck_split_v2" in readme_path.read_text(encoding="utf-8")


def test_valid_split_v2_is_never_moved(tmp_path: Path) -> None:
    phase2_dir = make_phase2_fixture(tmp_path)

    archive_deprecated_local_rechecks(phase2_dir=phase2_dir, execute=True)

    valid_dir = phase2_dir / "results" / "local_gamma_recheck_split_v2"
    archived_valid_dir = (
        phase2_dir
        / "results"
        / "archive"
        / "deprecated_local_rechecks"
        / "local_gamma_recheck_split_v2"
    )
    assert valid_dir.is_dir()
    assert (valid_dir / "valid_marker.txt").read_text(encoding="utf-8") == "valid"
    assert not archived_valid_dir.exists()


def make_phase2_fixture(tmp_path: Path) -> Path:
    phase2_dir = tmp_path / "Phase2"
    results_dir = phase2_dir / "results"
    results_dir.mkdir(parents=True)

    make_deprecated_folder(results_dir, "local_gamma_recheck")
    make_deprecated_folder(results_dir, "local_gamma_recheck_split")

    valid_dir = results_dir / "local_gamma_recheck_split_v2"
    valid_dir.mkdir()
    (valid_dir / "valid_marker.txt").write_text("valid", encoding="utf-8")
    return phase2_dir


def make_deprecated_folder(results_dir: Path, name: str) -> None:
    folder = results_dir / name
    folder.mkdir()
    (folder / "marker.txt").write_text(name, encoding="utf-8")
    with (folder / "closed_loop_jd_sweep_summary.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(f, fieldnames=["case_id", "status", "error_message"])
        writer.writeheader()
        writer.writerow({"case_id": "case_1", "status": "success", "error_message": ""})
        writer.writerow({"case_id": "case_2", "status": "failed", "error_message": "x"})
        writer.writerow({"case_id": "case_3", "status": "success", "error_message": ""})
