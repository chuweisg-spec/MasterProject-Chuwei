#!/usr/bin/env python3
"""Organize final gamma paper figures without deleting evidence.

The script defaults to dry-run. It writes hierarchy documentation and a cleanup
manifest in both modes, but only moves deprecated PNG files when `--execute` is
passed.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


PHASE2_DIR = Path(__file__).resolve().parents[1]
DEFAULT_FIGURES_DIR = PHASE2_DIR / "results" / "figures"

PAPER_DIRNAME = "paper"
FINAL_DIRNAME = "paper_gamma_final"
OLD_PAPER_ARCHIVE_DIRNAME = "archive_deprecated_step6b_paper_figures"
PREVIOUS_STAGE_ARCHIVE_DIRNAME = "archive_previous_ai_adaptive_figures"

ACTIVE_MAIN_FIGURES: tuple[str, ...] = (
    "fig1_framework_gamma_selector_not_plant.png",
    "fig2_gamma_action_mediation_ablation.png",
    "fig3_dynamic_only_gamma_trends.png",
    "fig4_proxy_category_support_matrix.png",
    "fig5_regime_direct_delta_heatmaps.png",
)

ACTIVE_APPENDIX_FIGURES: tuple[str, ...] = (
    "app_fig_selected_action_transition_heatmap.png",
    "app_fig_representative_gamma_selected_frequency_response.png",
    "app_fig_proxy_slopes_by_proxy.png",
)

AUDIT_ONLY_FIGURES: tuple[tuple[str, str], ...] = (
    (
        "app_fig_surrogate_relationship_consistency.png",
        "all/near-all relationship-preservation diagnostic; useful as audit/table, low figure value",
    ),
    (
        "app_fig_dynamic_only_slope_summary.png",
        "all positive slope counts; useful audit, redundant with Fig.3",
    ),
    (
        "app_fig_threshold_knee_diagnostic.png",
        "mostly threshold-like diagnostics; can be misread as a physical threshold",
    ),
)

OLD_PAPER_PNG_FILENAMES: tuple[str, ...] = (
    "fig1_framework_schematic.png",
    "fig2_gamma_action_transition.png",
    "fig3_action_performance_tradeoff.png",
    "fig4_proxy_category_support_matrix.png",
    "fig5_regime_tradeoff_heatmap.png",
    "fig6_surrogate_relationship_consistency.png",
    "app_fig_monotonicity_summary.png",
    "app_fig_proxy_slopes_by_proxy.png",
    "app_fig_surrogate_protocol_stress_tests.png",
    "app_fig_threshold_knee_summary.png",
)


@dataclass(frozen=True)
class FigureMoveRecord:
    """One manifest row."""

    source_path: Path
    target_path: Path | None
    category: str
    recommended_status: str
    reason: str
    moved: bool


@dataclass(frozen=True)
class FigureHierarchyConfig:
    """Configuration for figure hierarchy organization."""

    figures_dir: Path | str = DEFAULT_FIGURES_DIR
    execute: bool = False


@dataclass(frozen=True)
class FigureHierarchyResult:
    """Outputs from figure hierarchy organization."""

    records: tuple[FigureMoveRecord, ...]
    hierarchy_readme: Path
    manuscript_selection_md: Path
    cleanup_manifest_csv: Path
    old_paper_archive_readme: Path
    previous_stage_archive_readme: Path


def run_figure_hierarchy_organization(
    config: FigureHierarchyConfig = FigureHierarchyConfig(),
) -> FigureHierarchyResult:
    """Create hierarchy docs and optionally archive deprecated PNG figures."""

    figures_dir = Path(config.figures_dir)
    final_dir = figures_dir / FINAL_DIRNAME
    paper_dir = figures_dir / PAPER_DIRNAME
    old_archive_dir = figures_dir / OLD_PAPER_ARCHIVE_DIRNAME
    previous_archive_dir = figures_dir / PREVIOUS_STAGE_ARCHIVE_DIRNAME
    old_archive_dir.mkdir(parents=True, exist_ok=True)
    previous_archive_dir.mkdir(parents=True, exist_ok=True)

    plan_record = copy_final_plan_if_execute(
        figures_dir=figures_dir,
        execute=config.execute,
    )
    records: list[FigureMoveRecord] = []
    records.extend(build_active_records(final_dir))
    records.extend(build_audit_only_records(final_dir))
    records.extend(
        archive_old_paper_pngs(
            paper_dir=paper_dir,
            archive_dir=old_archive_dir,
            execute=config.execute,
        )
    )
    records.extend(
        archive_previous_stage_root_pngs(
            figures_dir=figures_dir,
            archive_dir=previous_archive_dir,
            execute=config.execute,
        )
    )
    if plan_record is not None:
        records.append(plan_record)

    hierarchy_readme = write_text(
        figures_dir / "figure_hierarchy_README.md",
        render_hierarchy_readme(),
    )
    manuscript_selection_md = write_text(
        final_dir / "manuscript_figure_selection.md",
        render_manuscript_selection(),
    )
    cleanup_manifest_csv = write_manifest(
        figures_dir / "figure_cleanup_manifest.csv",
        records,
        base_dir=figures_dir.parent.parent,
    )
    old_paper_archive_readme = write_text(
        old_archive_dir / "README.md",
        render_archive_readme(
            title="Deprecated Step 6B Paper Figures Archive",
            reason=(
                "These PNGs came from the older Step 6B paper figure set and "
                "are not the active final gamma-performance manuscript figures."
            ),
        ),
    )
    previous_stage_archive_readme = write_text(
        previous_archive_dir / "README.md",
        render_archive_readme(
            title="Previous Adaptive/AI/Baseline Figures Archive",
            reason=(
                "These root-level PNGs are earlier adaptive, AI, baseline, "
                "objective-sensitivity, or validation figures. They are not "
                "final gamma-performance evidence."
            ),
        ),
    )

    return FigureHierarchyResult(
        records=tuple(records),
        hierarchy_readme=hierarchy_readme,
        manuscript_selection_md=manuscript_selection_md,
        cleanup_manifest_csv=cleanup_manifest_csv,
        old_paper_archive_readme=old_paper_archive_readme,
        previous_stage_archive_readme=previous_stage_archive_readme,
    )


def build_active_records(final_dir: Path) -> list[FigureMoveRecord]:
    """Return manifest records for active final manuscript figures."""

    records: list[FigureMoveRecord] = []
    for filename in ACTIVE_MAIN_FIGURES:
        records.append(
            FigureMoveRecord(
                source_path=final_dir / filename,
                target_path=None,
                category="active_main",
                recommended_status="use_in_main_manuscript",
                reason="Active final gamma main figure; keep in paper_gamma_final.",
                moved=False,
            )
        )
    for filename in ACTIVE_APPENDIX_FIGURES:
        records.append(
            FigureMoveRecord(
                source_path=final_dir / filename,
                target_path=None,
                category="active_appendix",
                recommended_status="use_in_appendix",
                reason="Active final gamma appendix figure; keep in paper_gamma_final.",
                moved=False,
            )
        )
    return records


def build_audit_only_records(final_dir: Path) -> list[FigureMoveRecord]:
    """Return manifest records for audit-only final figures."""

    return [
        FigureMoveRecord(
            source_path=final_dir / filename,
            target_path=None,
            category="audit_only",
            recommended_status="keep_but_do_not_select_by_default",
            reason=reason,
            moved=False,
        )
        for filename, reason in AUDIT_ONLY_FIGURES
    ]


def archive_old_paper_pngs(
    *,
    paper_dir: Path,
    archive_dir: Path,
    execute: bool,
) -> list[FigureMoveRecord]:
    """Archive deprecated old Step 6B paper PNGs."""

    records: list[FigureMoveRecord] = []
    for filename in OLD_PAPER_PNG_FILENAMES:
        source = paper_dir / filename
        target = archive_dir / filename
        moved = move_png_if_requested(source, target, execute=execute)
        records.append(
            FigureMoveRecord(
                source_path=source,
                target_path=target,
                category="deprecated_old_step6b_paper",
                recommended_status="archived_not_final_gamma_evidence",
                reason="Old Step 6B paper PNG superseded by paper_gamma_final figures.",
                moved=moved,
            )
        )
    return records


def archive_previous_stage_root_pngs(
    *,
    figures_dir: Path,
    archive_dir: Path,
    execute: bool,
) -> list[FigureMoveRecord]:
    """Archive root-level previous-stage PNGs."""

    records: list[FigureMoveRecord] = []
    for source in sorted(figures_dir.glob("*.png"), key=lambda path: path.name):
        target = archive_dir / source.name
        moved = move_png_if_requested(source, target, execute=execute)
        records.append(
            FigureMoveRecord(
                source_path=source,
                target_path=target,
                category="previous_ai_adaptive_baseline",
                recommended_status="archived_previous_stage_not_final_gamma_evidence",
                reason=(
                    "Root-level previous-stage adaptive/AI/baseline PNG; not "
                    "final gamma-performance evidence."
                ),
                moved=moved,
            )
        )
    return records


def copy_final_plan_if_execute(
    *,
    figures_dir: Path,
    execute: bool,
) -> FigureMoveRecord | None:
    """Copy figure plan to final gamma folder when executing."""

    source = figures_dir / PAPER_DIRNAME / "figure_plan_gamma_final.md"
    target = figures_dir / FINAL_DIRNAME / "figure_plan_gamma_final.md"
    if not source.exists():
        return None
    copied = False
    if execute:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied = True
    return FigureMoveRecord(
        source_path=source,
        target_path=target,
        category="final_plan_copy",
        recommended_status="copy_to_final_gamma_folder_keep_original_as_legacy",
        reason=(
            "Copy final gamma figure plan to paper_gamma_final before treating "
            "the old paper folder as deprecated."
        ),
        moved=copied,
    )


def move_png_if_requested(source: Path, target: Path, *, execute: bool) -> bool:
    """Move a PNG only in execute mode, never deleting or overwriting."""

    if source.suffix.lower() != ".png":
        raise ValueError(f"Refusing to move non-PNG file: {source}")
    if not source.exists():
        return False
    if target.exists():
        return False
    if execute:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(target))
        return True
    return False


def render_hierarchy_readme() -> str:
    """Render top-level figure hierarchy README."""

    return "\n".join(
        [
            "# Figure Hierarchy",
            "",
            "This folder separates active final gamma manuscript figures from deprecated and previous-stage figures.",
            "",
            "## Active Final Gamma Figures",
            "",
            "`paper_gamma_final/` contains the active final gamma-performance figure set. Gamma is interpreted as a proxy-safety/conservativeness factor in offline VSM scheduling. Gamma affects dynamic performance only through selected J/D action changes.",
            "",
            "## Deprecated Old Step 6B Figures",
            "",
            "`paper/` is deprecated after archiving. Older PNGs from that folder are moved to `archive_deprecated_step6b_paper_figures/` by `Phase2/experiments/organize_figure_hierarchy.py --execute`.",
            "",
            "## Previous Adaptive/AI/Baseline Figures",
            "",
            "Root-level `Phase2/results/figures/*.png` files are previous-stage adaptive, AI, baseline, independent-validation, objective-sensitivity, or boundary figures. They are not final gamma-performance evidence and are archived to `archive_previous_ai_adaptive_figures/`.",
            "",
            "## Audit-Only Final Figures",
            "",
            "Surrogate consistency, dynamic-only slope-count, and threshold/knee diagnostic figures in `paper_gamma_final/` are audit-only. They should usually be summarized in text or a table rather than selected as main manuscript figures. The threshold/knee figure is a non-physical diagnostic only.",
            "",
            "Do not use archived or audit-only figures to claim hardware safety, grid-code safety, online AI safety, advanced AI control, or physical gamma thresholds.",
            "",
        ]
    )


def render_manuscript_selection() -> str:
    """Render final gamma manuscript figure selection markdown."""

    lines = [
        "# Final Gamma Manuscript Figure Selection",
        "",
        "Use this file to select figures for the final gamma-performance manuscript. Do not use old AI/adaptive baseline figures as final gamma evidence.",
        "",
        "## Main",
        "",
    ]
    lines.extend(f"- `{filename}`" for filename in ACTIVE_MAIN_FIGURES)
    lines.extend(["", "## Appendix", ""])
    lines.extend(f"- `{filename}`" for filename in ACTIVE_APPENDIX_FIGURES)
    lines.extend(["", "## Audit-Only", ""])
    for filename, reason in AUDIT_ONLY_FIGURES:
        lines.append(f"- `{filename}` - {reason}.")
    lines.extend(
        [
            "",
            "## Archived Categories",
            "",
            "- `archive_deprecated_step6b_paper_figures/`: old Step 6B paper PNGs, superseded by `paper_gamma_final/`.",
            "- `archive_previous_ai_adaptive_figures/`: previous adaptive/AI/baseline/root-level PNGs, not final gamma-performance evidence.",
            "",
            "Boundary: these figures do not establish hardware safety, grid-code safety, online AI safety, advanced AI control, or physical gamma thresholds.",
            "",
        ]
    )
    return "\n".join(lines)


def render_archive_readme(*, title: str, reason: str) -> str:
    """Render archive README."""

    return "\n".join(
        [
            f"# {title}",
            "",
            reason,
            "",
            "Files in this archive are preserved for provenance. They are not deleted, but they should not be selected as active final gamma manuscript figures.",
            "",
            "Do not use archived figures to claim hardware safety, grid-code safety, online AI safety, advanced AI control, or physical gamma thresholds.",
            "",
        ]
    )


def write_manifest(
    path: Path,
    records: Sequence[FigureMoveRecord],
    *,
    base_dir: Path,
) -> Path:
    """Write cleanup manifest CSV."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        "source_path",
        "target_path",
        "category",
        "recommended_status",
        "reason",
        "moved_true_false",
    )
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "source_path": format_path(record.source_path, base_dir=base_dir),
                    "target_path": format_path(record.target_path, base_dir=base_dir)
                    if record.target_path is not None
                    else "",
                    "category": record.category,
                    "recommended_status": record.recommended_status,
                    "reason": record.reason,
                    "moved_true_false": str(record.moved).lower(),
                }
            )
    return path


def write_text(path: Path, content: str) -> Path:
    """Write text file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def format_path(path: Path, *, base_dir: Path) -> str:
    """Format path relative to a base directory when possible."""

    try:
        return str(path.resolve().relative_to(base_dir.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def print_result(result: FigureHierarchyResult, *, execute: bool) -> None:
    """Print concise CLI result."""

    mode = "execute" if execute else "dry-run"
    print(f"Figure hierarchy organization mode: {mode}")
    print(f"Manifest: {result.cleanup_manifest_csv}")
    print(f"Hierarchy README: {result.hierarchy_readme}")
    print(f"Manuscript selection: {result.manuscript_selection_md}")
    moved_count = sum(1 for record in result.records if record.moved)
    print(f"Moved files: {moved_count}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(
        description="Organize final gamma paper figure hierarchy."
    )
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Preview moves only.")
    mode.add_argument("--execute", action="store_true", help="Move deprecated PNGs.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""

    args = parse_args(argv)
    config = FigureHierarchyConfig(
        figures_dir=args.figures_dir,
        execute=bool(args.execute),
    )
    try:
        result = run_figure_hierarchy_organization(config)
    except (OSError, ValueError) as exc:
        print(f"Figure hierarchy organization failed: {exc}", file=sys.stderr)
        return 1
    print_result(result, execute=config.execute)
    return 0


__all__ = [
    "ACTIVE_APPENDIX_FIGURES",
    "ACTIVE_MAIN_FIGURES",
    "AUDIT_ONLY_FIGURES",
    "FigureHierarchyConfig",
    "FigureHierarchyResult",
    "OLD_PAPER_PNG_FILENAMES",
    "run_figure_hierarchy_organization",
]


if __name__ == "__main__":
    raise SystemExit(main())

