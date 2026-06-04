import csv
import json
import shutil
import sys
from pathlib import Path

import pytest

from experiments.generate_gamma_paper_figures import (
    ALL_INPUT_FILENAMES,
    DEFAULT_GAMMA_EVIDENCE_DIR,
    DYNAMIC_ONLY_MAIN_PANEL_SPECS,
    MAIN_FIGURE_FILENAMES,
    REQUIRED_INPUT_COLUMNS,
    GammaPaperFigureConfig,
    find_representative_waveform_pair,
    load_input_tables,
    resolve_raw_json_path,
    run_gamma_paper_figure_generation,
)


PHASE2_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PHASE2_DIR.parent


def test_final_gamma_figures_run_without_matlab_and_preserve_inputs(tmp_path: Path) -> None:
    input_paths = [DEFAULT_GAMMA_EVIDENCE_DIR / filename for filename in ALL_INPUT_FILENAMES]
    before = {path: path.read_bytes() for path in input_paths}

    result = run_gamma_paper_figure_generation(
        GammaPaperFigureConfig(figures_dir=tmp_path / "figures")
    )

    generated_names = {path.name for path in result.figure_paths}
    for filename in MAIN_FIGURE_FILENAMES:
        assert filename in generated_names
        assert (tmp_path / "figures" / filename).is_file()

    assert result.manifest_csv.is_file()
    assert result.figure_data_audit_md.is_file()
    assert result.figure_caption_notes_md.is_file()
    assert "matlab.engine" not in sys.modules
    assert {path: path.read_bytes() for path in input_paths} == before


def test_missing_required_columns_fail_loudly(tmp_path: Path) -> None:
    evidence_dir = tmp_path / "gamma_final"
    shutil.copytree(DEFAULT_GAMMA_EVIDENCE_DIR, evidence_dir)
    target = evidence_dir / "gamma_dynamic_only_summary_by_selector_gamma.csv"
    rows, fieldnames = _read_csv(target)
    bad_fieldnames = [field for field in fieldnames if field != "mean_rocof_abs_max"]
    with target.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=bad_fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in bad_fieldnames})

    with pytest.raises(ValueError, match="missing required columns: mean_rocof_abs_max"):
        load_input_tables(evidence_dir)


def test_dynamic_only_figure_inputs_do_not_use_performance_score(tmp_path: Path) -> None:
    panel_columns = [spec[0] for spec in DYNAMIC_ONLY_MAIN_PANEL_SPECS]
    assert "mean_dynamic_only_score" in panel_columns
    assert "mean_frequency_only_score" in panel_columns
    assert "performance_score" not in panel_columns

    dynamic_inputs = (
        REQUIRED_INPUT_COLUMNS["gamma_dynamic_only_summary_by_selector_gamma.csv"]
        + REQUIRED_INPUT_COLUMNS["gamma_dynamic_only_evaluated_results.csv"]
    )
    assert "performance_score" not in dynamic_inputs

    result = run_gamma_paper_figure_generation(
        GammaPaperFigureConfig(figures_dir=tmp_path / "figures")
    )
    audit_text = result.figure_data_audit_md.read_text(encoding="utf-8")
    assert "does not use `performance_score` as a dynamic-only metric" in audit_text
    assert "mean_dynamic_only_score" in audit_text
    assert "mean_frequency_only_score" in audit_text


def test_data_audit_contains_full_figure_contract(tmp_path: Path) -> None:
    result = run_gamma_paper_figure_generation(
        GammaPaperFigureConfig(figures_dir=tmp_path / "figures")
    )
    audit_text = result.figure_data_audit_md.read_text(encoding="utf-8")

    required_labels = (
        "Source CSVs",
        "Required columns",
        "Filters used",
        "Derived calculations",
        "Panel definitions",
        "Direction interpretation",
        "Supported claim",
        "Must not be used to claim",
        "Caveat",
    )
    for label in required_labels:
        assert f"- {label}:" in audit_text


def test_raw_json_path_normalization_and_waveform_pair_matching(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    baseline_json = raw_dir / "baseline.json"
    endpoint_json = raw_dir / "endpoint.json"
    baseline_json.write_text(
        json.dumps(
            {
                "t": [0.0, 1.0],
                "signals": {"freq": [50.0, 49.95]},
                "metrics": {
                    "rocof_abs_max": 1.0,
                    "nadir": 49.9,
                    "nadir_deviation": 0.1,
                },
            }
        ),
        encoding="utf-8",
    )
    endpoint_json.write_text(
        json.dumps(
            {
                "t": [0.0, 1.0],
                "signals": {"freq": [50.0, 49.90]},
                "metrics": {
                    "rocof_abs_max": 1.0,
                    "nadir": 49.9,
                    "nadir_deviation": 0.1,
                },
            }
        ),
        encoding="utf-8",
    )

    normalized = resolve_raw_json_path(r"raw\baseline.json", project_root=tmp_path)
    assert normalized == baseline_json

    rows = [
        _waveform_row(gamma=1.0, selected_d=4.0, raw_path=r"raw\baseline.json"),
        _waveform_row(gamma=2.0, selected_d=2.0, raw_path=r"raw\endpoint.json"),
    ]
    pair = find_representative_waveform_pair(rows, project_root=tmp_path)

    assert pair["baseline_trace"]["freq"] == [50.0, 49.95]
    assert pair["endpoint_trace"]["freq"] == [50.0, 49.90]


def _read_csv(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames is not None
        return list(reader), list(reader.fieldnames)


def _waveform_row(*, gamma: float, selected_d: float, raw_path: str) -> dict[str, object]:
    return {
        "selector_type": "gamma_effort_budget",
        "SCR": "2",
        "disturbance_mag": "0.02",
        "gamma": str(gamma),
        "selected_J": "0.1",
        "selected_D": str(selected_d),
        "selected_action_tuple": f"(0.1, {selected_d:g})",
        "normalized_control_effort": "0.5",
        "rocof_abs_max": "1.0",
        "nadir": "49.9",
        "nadir_deviation": "0.1",
        "dynamic_result_id": f"case_{gamma}",
        "status": "success",
        "raw_json_path": raw_path,
    }
