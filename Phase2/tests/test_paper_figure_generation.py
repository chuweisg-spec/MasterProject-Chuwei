from pathlib import Path

import pytest

from experiments.generate_paper_figures import (
    ALL_INPUT_FILENAMES,
    EXPECTED_FIGURE_FILENAMES,
    REQUIRED_INPUT_FILENAMES,
    PaperFigureConfig,
    load_input_tables,
    run_paper_figure_generation,
)


PHASE2_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PHASE2_DIR.parent
SUMMARY_DIR = PHASE2_DIR / "results" / "summary"


def test_script_can_load_required_csvs() -> None:
    tables = load_input_tables(PaperFigureConfig(update_decision_log=False))

    for filename in REQUIRED_INPUT_FILENAMES:
        assert filename in tables
        assert tables[filename], f"{filename} should contain at least one row"


def test_generates_figures_audit_caveats_and_preserves_inputs(tmp_path: Path) -> None:
    config = PaperFigureConfig(
        figures_dir=tmp_path / "figures",
        main_figures_plan_md=tmp_path / "main_figures_plan.md",
        appendix_figures_plan_md=tmp_path / "appendix_figures_plan.md",
        figure_data_audit_md=tmp_path / "figure_data_audit.md",
        figure_caption_notes_md=tmp_path / "figure_caption_notes.md",
        decision_log_md=tmp_path / "decision_log.md",
    )
    input_paths = [
        SUMMARY_DIR / filename
        for filename in ALL_INPUT_FILENAMES
        if (SUMMARY_DIR / filename).exists()
    ]
    before = {path: path.read_bytes() for path in input_paths}

    result = run_paper_figure_generation(config)

    assert Path(config.figures_dir).is_dir()
    generated_names = {path.name for path in result.figure_paths}
    assert generated_names == set(EXPECTED_FIGURE_FILENAMES)
    for path in result.figure_paths:
        assert path.is_file()
        assert path.stat().st_size > 0

    audit_text = result.figure_data_audit_md.read_text(encoding="utf-8")
    caption_text = result.figure_caption_notes_md.read_text(encoding="utf-8")
    for filename in EXPECTED_FIGURE_FILENAMES:
        assert filename in audit_text

    assert "Peak current and apparent-power magnitude proxies are caveats" in audit_text
    assert "not positive safety evidence" in audit_text
    assert "bounded offline surrogate robustness" in audit_text
    assert "not advanced AI" in caption_text
    assert {path: path.read_bytes() for path in input_paths} == before

