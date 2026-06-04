# Figure Hierarchy

This folder separates active final gamma manuscript figures from deprecated and previous-stage figures.

## Active Final Gamma Figures

`paper_gamma_final/` contains the active final gamma-performance figure set. Gamma is interpreted as a proxy-safety/conservativeness factor in offline VSM scheduling. Gamma affects dynamic performance only through selected J/D action changes.

## Deprecated Old Step 6B Figures

`paper/` is deprecated after archiving. Older PNGs from that folder are moved to `archive_deprecated_step6b_paper_figures/` by `Phase2/experiments/organize_figure_hierarchy.py --execute`.

## Previous Adaptive/AI/Baseline Figures

Root-level `Phase2/results/figures/*.png` files are previous-stage adaptive, AI, baseline, independent-validation, objective-sensitivity, or boundary figures. They are not final gamma-performance evidence and are archived to `archive_previous_ai_adaptive_figures/`.

## Audit-Only Final Figures

Surrogate consistency, dynamic-only slope-count, and threshold/knee diagnostic figures in `paper_gamma_final/` are audit-only. They should usually be summarized in text or a table rather than selected as main manuscript figures. The threshold/knee figure is a non-physical diagnostic only.

Do not use archived or audit-only figures to claim hardware safety, grid-code safety, online AI safety, advanced AI control, or physical gamma thresholds.
