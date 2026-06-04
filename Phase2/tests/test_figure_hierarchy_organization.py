from pathlib import Path

from experiments.organize_figure_hierarchy import (
    ACTIVE_APPENDIX_FIGURES,
    ACTIVE_MAIN_FIGURES,
    AUDIT_ONLY_FIGURES,
    OLD_PAPER_PNG_FILENAMES,
    FigureHierarchyConfig,
    run_figure_hierarchy_organization,
)


def test_dry_run_writes_docs_but_does_not_move_files(tmp_path: Path) -> None:
    figures_dir = _build_figure_tree(tmp_path)
    old_source = figures_dir / "paper" / OLD_PAPER_PNG_FILENAMES[0]
    old_target = (
        figures_dir
        / "archive_deprecated_step6b_paper_figures"
        / OLD_PAPER_PNG_FILENAMES[0]
    )
    root_source = figures_dir / "final_ai_delta_rocof_heatmap.png"
    root_target = (
        figures_dir
        / "archive_previous_ai_adaptive_figures"
        / "final_ai_delta_rocof_heatmap.png"
    )

    result = run_figure_hierarchy_organization(
        FigureHierarchyConfig(figures_dir=figures_dir)
    )

    assert old_source.exists()
    assert not old_target.exists()
    assert root_source.exists()
    assert not root_target.exists()
    assert result.cleanup_manifest_csv.exists()
    assert result.hierarchy_readme.exists()
    assert result.manuscript_selection_md.exists()
    assert result.old_paper_archive_readme.exists()
    assert result.previous_stage_archive_readme.exists()
    assert "moved_true_false" in result.cleanup_manifest_csv.read_text(encoding="utf-8")


def test_execute_moves_only_deprecated_and_previous_stage_pngs(tmp_path: Path) -> None:
    figures_dir = _build_figure_tree(tmp_path)
    csv_path = figures_dir / "source_metrics.csv"
    json_path = figures_dir / "raw_trace.json"
    before_csv = csv_path.read_bytes()
    before_json = json_path.read_bytes()

    result = run_figure_hierarchy_organization(
        FigureHierarchyConfig(figures_dir=figures_dir, execute=True)
    )

    for filename in OLD_PAPER_PNG_FILENAMES:
        assert not (figures_dir / "paper" / filename).exists()
        assert (
            figures_dir / "archive_deprecated_step6b_paper_figures" / filename
        ).exists()

    assert not (figures_dir / "final_ai_delta_rocof_heatmap.png").exists()
    assert (
        figures_dir
        / "archive_previous_ai_adaptive_figures"
        / "final_ai_delta_rocof_heatmap.png"
    ).exists()

    for filename in ACTIVE_MAIN_FIGURES:
        assert (figures_dir / "paper_gamma_final" / filename).exists()
    for filename in ACTIVE_APPENDIX_FIGURES:
        assert (figures_dir / "paper_gamma_final" / filename).exists()
    for filename, _reason in AUDIT_ONLY_FIGURES:
        assert (figures_dir / "paper_gamma_final" / filename).exists()

    assert csv_path.exists()
    assert json_path.exists()
    assert csv_path.read_bytes() == before_csv
    assert json_path.read_bytes() == before_json

    manifest_text = result.cleanup_manifest_csv.read_text(encoding="utf-8")
    assert "deprecated_old_step6b_paper" in manifest_text
    assert "previous_ai_adaptive_baseline" in manifest_text
    assert "active_main" in manifest_text
    assert "audit_only" in manifest_text
    assert "true" in manifest_text


def test_selection_doc_lists_main_appendix_audit_and_archived_categories(tmp_path: Path) -> None:
    figures_dir = _build_figure_tree(tmp_path)

    result = run_figure_hierarchy_organization(
        FigureHierarchyConfig(figures_dir=figures_dir, execute=True)
    )

    selection_text = result.manuscript_selection_md.read_text(encoding="utf-8")
    assert "## Main" in selection_text
    assert "## Appendix" in selection_text
    assert "## Audit-Only" in selection_text
    assert "## Archived Categories" in selection_text
    assert "fig1_framework_gamma_selector_not_plant.png" in selection_text
    assert "app_fig_proxy_slopes_by_proxy.png" in selection_text
    assert "app_fig_threshold_knee_diagnostic.png" in selection_text
    assert "archive_deprecated_step6b_paper_figures/" in selection_text
    assert "archive_previous_ai_adaptive_figures/" in selection_text
    assert (
        figures_dir / "archive_deprecated_step6b_paper_figures" / "README.md"
    ).exists()
    assert (
        figures_dir / "archive_previous_ai_adaptive_figures" / "README.md"
    ).exists()


def _build_figure_tree(tmp_path: Path) -> Path:
    figures_dir = tmp_path / "figures"
    paper_dir = figures_dir / "paper"
    final_dir = figures_dir / "paper_gamma_final"
    paper_dir.mkdir(parents=True)
    final_dir.mkdir(parents=True)

    for filename in OLD_PAPER_PNG_FILENAMES:
        _write_file(paper_dir / filename)
    _write_file(paper_dir / "figure_plan_gamma_final.md", content=b"# plan\n")

    for filename in ACTIVE_MAIN_FIGURES:
        _write_file(final_dir / filename)
    for filename in ACTIVE_APPENDIX_FIGURES:
        _write_file(final_dir / filename)
    for filename, _reason in AUDIT_ONLY_FIGURES:
        _write_file(final_dir / filename)

    _write_file(figures_dir / "final_ai_delta_rocof_heatmap.png")
    _write_file(figures_dir / "independent_validation_rocof_delta_heatmap.png")
    _write_file(figures_dir / "source_metrics.csv", content=b"a,b\n1,2\n")
    _write_file(figures_dir / "raw_trace.json", content=b'{"t":[0]}\n')
    return figures_dir


def _write_file(path: Path, *, content: bytes = b"png-placeholder\n") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)

