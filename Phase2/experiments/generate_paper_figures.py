#!/usr/bin/env python3
"""Generate Step 6B manuscript figures and figure-data audit.

This script is deliberately offline. It reads existing Step 6A and source CSV
artifacts, writes matplotlib figures, and renders paper-side audit notes. It
does not run MATLAB/Simulink, change model equations, add selectors, or train
new models.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


PHASE2_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PHASE2_DIR.parent
SUMMARY_DIR = PHASE2_DIR / "results" / "summary"
DEFAULT_FIGURES_DIR = PHASE2_DIR / "results" / "figures" / "paper"
PAPER_RESULTS_DIR = REPO_DIR / "paper" / "results"
PROJECT_CONTROL_DIR = REPO_DIR / "paper" / "project_control"

DEFAULT_MAIN_FIGURES_PLAN_MD = PAPER_RESULTS_DIR / "main_figures_plan.md"
DEFAULT_APPENDIX_FIGURES_PLAN_MD = PAPER_RESULTS_DIR / "appendix_figures_plan.md"
DEFAULT_FIGURE_DATA_AUDIT_MD = PAPER_RESULTS_DIR / "figure_data_audit.md"
DEFAULT_FIGURE_CAPTION_NOTES_MD = PAPER_RESULTS_DIR / "figure_caption_notes.md"
DEFAULT_DECISION_LOG_MD = PROJECT_CONTROL_DIR / "decision_log.md"

MAIN_FIGURE_FILENAMES: tuple[str, ...] = (
    "fig1_framework_schematic.png",
    "fig2_gamma_action_transition.png",
    "fig3_action_performance_tradeoff.png",
    "fig4_proxy_category_support_matrix.png",
    "fig5_regime_tradeoff_heatmap.png",
    "fig6_surrogate_relationship_consistency.png",
)
APPENDIX_FIGURE_FILENAMES: tuple[str, ...] = (
    "app_fig_monotonicity_summary.png",
    "app_fig_threshold_knee_summary.png",
    "app_fig_proxy_slopes_by_proxy.png",
    "app_fig_surrogate_protocol_stress_tests.png",
)
EXPECTED_FIGURE_FILENAMES: tuple[str, ...] = (
    MAIN_FIGURE_FILENAMES + APPENDIX_FIGURE_FILENAMES
)

REQUIRED_INPUT_FILENAMES: tuple[str, ...] = (
    "gamma_action_transition_summary.csv",
    "gamma_action_transition_by_selector_scenario.csv",
    "gamma_action_monotonicity_summary.csv",
    "gamma_performance_slope_summary.csv",
    "gamma_proxy_slope_summary.csv",
    "gamma_threshold_knee_summary.csv",
    "gamma_mediation_summary.csv",
    "gamma_regime_summary_by_scr_disturbance.csv",
    "gamma_proxy_category_relationship_summary.csv",
    "gamma_surrogate_relationship_consistency.csv",
    "gamma_tradeoff_evaluated_results.csv",
    "physical_proxy_tradeoff_support_matrix.csv",
    "physical_proxy_selected_action_trends_by_gamma.csv",
)
OPTIONAL_INPUT_FILENAMES: tuple[str, ...] = ("surrogate_gamma_evaluated_results.csv",)
ALL_INPUT_FILENAMES: tuple[str, ...] = (
    REQUIRED_INPUT_FILENAMES + OPTIONAL_INPUT_FILENAMES
)

REQUIRED_COLUMNS_BY_FILE: dict[str, tuple[str, ...]] = {
    "gamma_action_transition_summary.csv": (
        "selector_type",
        "action_change_rate",
        "dominant_action_jump_interval",
        "interpretation",
    ),
    "gamma_action_transition_by_selector_scenario.csv": (
        "selector_type",
        "SCR",
        "disturbance_mag",
        "gamma_sequence",
        "selected_D_by_gamma",
    ),
    "gamma_action_monotonicity_summary.csv": (
        "selector_type",
        "metric",
        "trend_classification",
    ),
    "gamma_performance_slope_summary.csv": (
        "scope",
        "selector_type",
        "metric",
        "slope_vs_gamma",
    ),
    "gamma_proxy_slope_summary.csv": (
        "selector_type",
        "proxy_name",
        "proxy_category",
        "slope_vs_gamma",
        "endpoint_delta_vs_gamma_1",
    ),
    "gamma_threshold_knee_summary.csv": (
        "selector_type",
        "metric",
        "largest_change_interval",
        "threshold_like",
        "diagnostic_rule",
    ),
    "gamma_mediation_summary.csv": (
        "selector_type",
        "diagnostic_type",
        "metric_or_model",
        "interpretation_note",
    ),
    "gamma_regime_summary_by_scr_disturbance.csv": (
        "SCR",
        "disturbance_mag",
        "tradeoff_strength_score",
        "tradeoff_classification",
    ),
    "gamma_proxy_category_relationship_summary.csv": (
        "proxy_category",
        "number_strong_support",
        "number_partial_support",
        "number_no_support",
        "recommended_paper_role",
        "safe_wording",
        "unsafe_wording_to_avoid",
    ),
    "gamma_surrogate_relationship_consistency.csv": (
        "data_available",
        "validation_protocol",
        "model_config_id",
        "selector_type",
        "tradeoff_direction_preserved",
        "proxy_support_preserved",
        "limitation_note",
    ),
    "gamma_tradeoff_evaluated_results.csv": (
        "selector_type",
        "SCR",
        "disturbance_mag",
        "gamma",
        "selected_D",
        "performance_score",
        "rocof_abs_max",
        "normalized_control_effort",
    ),
    "physical_proxy_tradeoff_support_matrix.csv": (
        "proxy_name",
        "category",
        "support_ratio",
        "final_support_level",
        "recommended_paper_usage",
    ),
    "physical_proxy_selected_action_trends_by_gamma.csv": (
        "selector_type",
        "policy_gamma",
        "proxy_name",
        "category",
        "delta_proxy_vs_gamma_1",
    ),
    "surrogate_gamma_evaluated_results.csv": (
        "validation_protocol",
        "model_config_id",
        "selector_type",
        "gamma",
        "selected_D",
        "true_rocof_delta_vs_gamma_1",
    ),
}

SELECTOR_LABELS: dict[str, str] = {
    "gamma_risk_effort_linear": "risk-effort linear",
    "gamma_effort_budget": "effort budget",
    "gamma_pareto_preference": "pareto preference",
}
MODEL_LABELS: dict[str, str] = {
    "random_forest__base_features": "RF base",
    "random_forest__base_plus_effort_features": "RF + effort",
    "extra_trees__base_features": "ET base",
    "extra_trees__base_plus_effort_features": "ET + effort",
    "knn_baseline__base_features": "KNN base",
    "knn__base_features": "KNN base",
}
PRIMARY_SURROGATE_MODEL = "random_forest__base_features"

PROXY_LABELS: dict[str, str] = {
    "max_current_proxy": "peak current",
    "max_apparent_power_proxy": "peak apparent power",
    "max_post_disturbance_current_proxy": "post peak current",
    "max_post_disturbance_apparent_power": "post peak apparent power",
    "max_active_power_excursion": "active excursion",
    "max_reactive_power_excursion": "reactive excursion",
    "rms_post_disturbance_current_proxy": "RMS current",
    "rms_post_disturbance_apparent_power_proxy": "RMS apparent power",
    "post_disturbance_effort_energy_proxy": "post-disturbance energy",
}

CATEGORY_LABELS: dict[str, str] = {
    "absolute_magnitude_proxies": "peak magnitude",
    "incremental_transient_proxies": "RMS/transient",
    "cumulative_energy_proxies": "cumulative energy",
}

SUPPORT_COLORS: dict[str, str] = {
    "strong_support": "#2f6b4f",
    "partial_support": "#d49a2a",
    "no_support": "#b64f4f",
    "uninformative": "#8a8a8a",
}

TREND_COLORS: dict[str, str] = {
    "monotonic_decreasing": "#2f6b4f",
    "monotonic_increasing": "#b64f4f",
    "approximately_flat": "#8a8a8a",
    "non_monotonic": "#5b6f9f",
}


@dataclass(frozen=True)
class PaperFigureConfig:
    """Paths and switches for Step 6B figure generation."""

    summary_dir: Path | str = SUMMARY_DIR
    figures_dir: Path | str = DEFAULT_FIGURES_DIR
    main_figures_plan_md: Path | str = DEFAULT_MAIN_FIGURES_PLAN_MD
    appendix_figures_plan_md: Path | str = DEFAULT_APPENDIX_FIGURES_PLAN_MD
    figure_data_audit_md: Path | str = DEFAULT_FIGURE_DATA_AUDIT_MD
    figure_caption_notes_md: Path | str = DEFAULT_FIGURE_CAPTION_NOTES_MD
    decision_log_md: Path | str = DEFAULT_DECISION_LOG_MD
    update_decision_log: bool = True


@dataclass(frozen=True)
class FigureSpec:
    """Audit metadata for one generated figure."""

    filename: str
    title: str
    source_csvs: tuple[str, ...]
    columns_used: tuple[str, ...]
    claim_supported: str
    safe_interpretation: str
    caveat: str
    paper_location: str
    caption: str
    caveat_sentence: str
    unsafe_wording_to_avoid: str


@dataclass(frozen=True)
class PaperFigureResult:
    """Generated figure and document paths."""

    figure_paths: tuple[Path, ...]
    main_figures_plan_md: Path
    appendix_figures_plan_md: Path
    figure_data_audit_md: Path
    figure_caption_notes_md: Path
    decision_log_md: Path | None
    figure_specs: tuple[FigureSpec, ...]


def run_paper_figure_generation(
    config: PaperFigureConfig = PaperFigureConfig(),
) -> PaperFigureResult:
    """Generate all Step 6B figures and paper-side figure documentation."""
    tables = load_input_tables(config)
    output_dir = Path(config.figures_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    figure_paths = (
        plot_framework_schematic(output_dir / "fig1_framework_schematic.png"),
        plot_gamma_action_transition(
            tables["gamma_tradeoff_evaluated_results.csv"],
            output_dir / "fig2_gamma_action_transition.png",
        ),
        plot_action_performance_tradeoff(
            tables["gamma_tradeoff_evaluated_results.csv"],
            output_dir / "fig3_action_performance_tradeoff.png",
        ),
        plot_proxy_category_support_matrix(
            tables["gamma_proxy_category_relationship_summary.csv"],
            tables["physical_proxy_tradeoff_support_matrix.csv"],
            output_dir / "fig4_proxy_category_support_matrix.png",
        ),
        plot_regime_tradeoff_heatmap(
            tables["gamma_regime_summary_by_scr_disturbance.csv"],
            output_dir / "fig5_regime_tradeoff_heatmap.png",
        ),
        plot_surrogate_relationship_consistency(
            tables["gamma_surrogate_relationship_consistency.csv"],
            output_dir / "fig6_surrogate_relationship_consistency.png",
        ),
        plot_monotonicity_summary(
            tables["gamma_action_monotonicity_summary.csv"],
            output_dir / "app_fig_monotonicity_summary.png",
        ),
        plot_threshold_knee_summary(
            tables["gamma_threshold_knee_summary.csv"],
            output_dir / "app_fig_threshold_knee_summary.png",
        ),
        plot_proxy_slopes_by_proxy(
            tables["gamma_proxy_slope_summary.csv"],
            tables["physical_proxy_tradeoff_support_matrix.csv"],
            output_dir / "app_fig_proxy_slopes_by_proxy.png",
        ),
        plot_surrogate_protocol_stress_tests(
            tables["gamma_surrogate_relationship_consistency.csv"],
            output_dir / "app_fig_surrogate_protocol_stress_tests.png",
        ),
    )

    specs = build_figure_specs()
    main_plan_path = write_text(
        config.main_figures_plan_md,
        render_main_figures_plan(specs),
    )
    appendix_plan_path = write_text(
        config.appendix_figures_plan_md,
        render_appendix_figures_plan(specs),
    )
    audit_path = write_text(
        config.figure_data_audit_md,
        render_figure_data_audit(specs),
    )
    caption_path = write_text(
        config.figure_caption_notes_md,
        render_caption_notes(specs),
    )
    decision_log_path: Path | None = None
    if config.update_decision_log:
        decision_log_path = append_decision_log(config.decision_log_md)

    return PaperFigureResult(
        figure_paths=tuple(figure_paths),
        main_figures_plan_md=main_plan_path,
        appendix_figures_plan_md=appendix_plan_path,
        figure_data_audit_md=audit_path,
        figure_caption_notes_md=caption_path,
        decision_log_md=decision_log_path,
        figure_specs=specs,
    )


def load_input_tables(
    config: PaperFigureConfig = PaperFigureConfig(),
) -> dict[str, list[dict[str, str]]]:
    """Load and validate all required CSV inputs."""
    summary_dir = Path(config.summary_dir)
    tables: dict[str, list[dict[str, str]]] = {}

    for filename in REQUIRED_INPUT_FILENAMES:
        path = summary_dir / filename
        rows, fieldnames = read_csv_rows(path)
        _require_columns(path, fieldnames, REQUIRED_COLUMNS_BY_FILE[filename])
        tables[filename] = rows

    for filename in OPTIONAL_INPUT_FILENAMES:
        path = summary_dir / filename
        if not path.exists():
            tables[filename] = []
            continue
        rows, fieldnames = read_csv_rows(path)
        _require_columns(path, fieldnames, REQUIRED_COLUMNS_BY_FILE[filename])
        tables[filename] = rows
    return tables


def plot_framework_schematic(output_path: Path | str) -> Path:
    """Create conceptual gamma-to-tradeoff framework schematic."""
    plt = _pyplot()
    from matplotlib.patches import FancyBboxPatch

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    boxes = (
        ("gamma\nsafety factor", "#e9eef5", 0.025, 0.13),
        ("selector", "#dbe8dc", 0.195, 0.13),
        ("selected\nJ / D", "#f4ead1", 0.365, 0.13),
        ("dynamic\nmetrics", "#e7e1ef", 0.535, 0.13),
        ("physical\nproxies", "#d9edf0", 0.705, 0.13),
        ("trade-off\nassessment", "#f1dfdf", 0.855, 0.12),
    )

    fig, ax = plt.subplots(figsize=(12.0, 3.6))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    for index, (label, color, left, width) in enumerate(boxes):
        x_pos = left + width / 2
        box = FancyBboxPatch(
            (left, 0.38),
            width,
            0.26,
            boxstyle="round,pad=0.02,rounding_size=0.018",
            linewidth=1.2,
            edgecolor="#333333",
            facecolor=color,
        )
        ax.add_patch(box)
        ax.text(
            x_pos,
            0.51,
            label,
            ha="center",
            va="center",
            fontsize=11,
            color="#222222",
            weight="semibold",
        )
        if index < len(boxes) - 1:
            next_left = boxes[index + 1][2]
            ax.annotate(
                "",
                xy=(next_left - 0.004, 0.51),
                xytext=(left + width + 0.004, 0.51),
                arrowprops={"arrowstyle": "->", "lw": 1.4, "color": "#333333"},
            )

    ax.text(
        0.5,
        0.78,
        "Step 6B figure logic: gamma changes actions before it can change response",
        ha="center",
        fontsize=13,
        weight="bold",
    )
    ax.text(
        0.5,
        0.19,
        (
            "Conceptual map only: numerical claims must come from the CSV-backed "
            "action, performance, proxy, regime, and surrogate figures."
        ),
        ha="center",
        fontsize=9.5,
        color="#444444",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


def plot_gamma_action_transition(
    rows: Sequence[Mapping[str, Any]],
    output_path: Path | str,
) -> Path:
    """Plot mean selected D by gamma for each selector."""
    plt = _pyplot()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    grouped: dict[tuple[str, float], list[float]] = defaultdict(list)
    for row in rows:
        selector = str(row.get("selector_type", "")).strip()
        gamma = _parse_float(row.get("gamma"))
        selected_d = _parse_float(row.get("selected_D"))
        if not selector or gamma is None or selected_d is None:
            continue
        grouped[(selector, gamma)].append(selected_d)

    selectors = sorted({key[0] for key in grouped}, key=_selector_sort_key)
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    markers = ("o", "s", "^", "D")
    for index, selector in enumerate(selectors):
        gammas = sorted(gamma for item_selector, gamma in grouped if item_selector == selector)
        means = [_mean(grouped[(selector, gamma)]) for gamma in gammas]
        mins = [min(grouped[(selector, gamma)]) for gamma in gammas]
        maxs = [max(grouped[(selector, gamma)]) for gamma in gammas]
        label = SELECTOR_LABELS.get(selector, selector)
        ax.plot(
            gammas,
            means,
            marker=markers[index % len(markers)],
            linewidth=2.1,
            label=label,
        )
        ax.fill_between(gammas, mins, maxs, alpha=0.12)

    ax.set_xlabel("gamma")
    ax.set_ylabel("Selected damping D")
    ax.set_title("Gamma-sensitive selectors reduce selected damping")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


def plot_action_performance_tradeoff(
    rows: Sequence[Mapping[str, Any]],
    output_path: Path | str,
) -> Path:
    """Plot selected damping against performance and effort diagnostics."""
    plt = _pyplot()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    grouped = aggregate_numeric_rows(
        rows,
        group_columns=("selector_type", "gamma"),
        value_columns=(
            "selected_D",
            "rocof_abs_max",
            "performance_score",
            "normalized_control_effort",
        ),
    )
    selectors = sorted({str(row["selector_type"]) for row in grouped}, key=_selector_sort_key)
    metrics = (
        ("rocof_abs_max", "RoCoF absolute max"),
        ("performance_score", "Performance score"),
        ("normalized_control_effort", "Normalized control effort"),
    )
    gammas = [
        _parse_float(row.get("gamma"))
        for row in grouped
        if _parse_float(row.get("gamma")) is not None
    ]
    if not gammas:
        raise ValueError("No gamma values available for Figure 3.")
    norm = plt.Normalize(min(gammas), max(gammas))
    cmap = plt.get_cmap("viridis")
    markers = ("o", "s", "^", "D")

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13.0, 4.9),
        sharex=True,
        constrained_layout=True,
    )
    last_scatter = None
    for ax, (metric, label) in zip(axes, metrics):
        for index, selector in enumerate(selectors):
            selector_rows = [
                row
                for row in grouped
                if str(row.get("selector_type")) == selector
                and _parse_float(row.get("mean_selected_D")) is not None
                and _parse_float(row.get(f"mean_{metric}")) is not None
            ]
            selector_rows.sort(key=lambda row: _parse_float(row.get("gamma")) or 0.0)
            x_values = [_parse_float(row.get("mean_selected_D")) for row in selector_rows]
            y_values = [_parse_float(row.get(f"mean_{metric}")) for row in selector_rows]
            gamma_values = [_parse_float(row.get("gamma")) for row in selector_rows]
            clean_points = [
                (x, y, gamma)
                for x, y, gamma in zip(x_values, y_values, gamma_values)
                if x is not None and y is not None and gamma is not None
            ]
            if not clean_points:
                continue
            xs, ys, gs = zip(*clean_points)
            ax.plot(xs, ys, color="#666666", alpha=0.30, linewidth=1.1)
            last_scatter = ax.scatter(
                xs,
                ys,
                c=gs,
                cmap=cmap,
                norm=norm,
                marker=markers[index % len(markers)],
                s=68,
                edgecolor="#222222",
                linewidth=0.5,
                label=SELECTOR_LABELS.get(selector, selector) if metric == "rocof_abs_max" else None,
            )
        ax.set_xlabel("Mean selected D")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
    axes[0].set_title("Worse RoCoF at lower D", fontsize=12)
    axes[1].set_title("Worse score at lower D", fontsize=12)
    axes[2].set_title("Lower effort at lower D", fontsize=12)
    if last_scatter is not None:
        fig.colorbar(last_scatter, ax=axes, shrink=0.88, label="gamma")
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


def plot_proxy_category_support_matrix(
    category_rows: Sequence[Mapping[str, Any]],
    support_rows: Sequence[Mapping[str, Any]],
    output_path: Path | str,
) -> Path:
    """Visualize proxy category and proxy-level support boundaries."""
    plt = _pyplot()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    ordered_categories = sorted(
        category_rows,
        key=lambda row: _category_sort_key(str(row.get("proxy_category", ""))),
    )
    category_labels = [
        CATEGORY_LABELS.get(str(row.get("proxy_category", "")), str(row.get("proxy_category", "")))
        for row in ordered_categories
    ]
    support_specs = (
        ("number_strong_support", "strong", SUPPORT_COLORS["strong_support"]),
        ("number_partial_support", "partial", SUPPORT_COLORS["partial_support"]),
        ("number_no_support", "no support", SUPPORT_COLORS["no_support"]),
        ("number_uninformative", "uninformative", SUPPORT_COLORS["uninformative"]),
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13.2, 5.6),
        gridspec_kw={"width_ratios": [1.0, 1.25]},
    )
    ax = axes[0]
    bottoms = [0.0 for _ in ordered_categories]
    x_positions = list(range(len(ordered_categories)))
    for column, label, color in support_specs:
        values = [_parse_float(row.get(column)) or 0.0 for row in ordered_categories]
        ax.bar(x_positions, values, bottom=bottoms, label=label, color=color)
        bottoms = [bottom + value for bottom, value in zip(bottoms, values)]
    ax.set_xticks(x_positions)
    ax.set_xticklabels(category_labels, rotation=15, ha="right")
    ax.set_ylabel("Proxy count")
    ax.set_title("Category support counts")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    proxy_rows = sorted(
        support_rows,
        key=lambda row: (
            _category_sort_key(str(row.get("category", ""))),
            str(row.get("proxy_name", "")),
        ),
    )
    y_positions = list(range(len(proxy_rows)))
    support_ratios = [_parse_float(row.get("support_ratio")) or 0.0 for row in proxy_rows]
    colors = [
        SUPPORT_COLORS.get(str(row.get("final_support_level", "")), "#8a8a8a")
        for row in proxy_rows
    ]
    proxy_labels = [
        PROXY_LABELS.get(str(row.get("proxy_name", "")), str(row.get("proxy_name", "")))
        for row in proxy_rows
    ]
    axes[1].barh(y_positions, support_ratios, color=colors)
    axes[1].set_yticks(y_positions)
    axes[1].set_yticklabels(proxy_labels, fontsize=8)
    axes[1].set_xlim(0, 1.05)
    axes[1].set_xlabel("Support ratio")
    axes[1].set_title("Proxy-level support matrix")
    axes[1].grid(axis="x", alpha=0.25)
    for y_pos, row in zip(y_positions, proxy_rows):
        support = str(row.get("final_support_level", "")).replace("_", " ")
        axes[1].text(
            1.02,
            y_pos,
            support,
            va="center",
            ha="left",
            fontsize=8,
            color="#333333",
        )

    fig.suptitle("Physical proxy evidence is category-dependent", y=0.98, fontsize=12)
    fig.text(
        0.60,
        0.02,
        "Peak current/apparent-power rows are caveats, not positive safety evidence.",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


def plot_regime_tradeoff_heatmap(
    rows: Sequence[Mapping[str, Any]],
    output_path: Path | str,
) -> Path:
    """Heatmap tradeoff strength over SCR and disturbance."""
    plt = _pyplot()
    import numpy as np

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    scr_values = sorted(
        {
            value
            for value in (_parse_float(row.get("SCR")) for row in rows)
            if value is not None
        }
    )
    dmag_values = sorted(
        {
            value
            for value in (_parse_float(row.get("disturbance_mag")) for row in rows)
            if value is not None
        }
    )
    matrix = np.full((len(scr_values), len(dmag_values)), np.nan)
    class_by_cell: dict[tuple[float, float], str] = {}
    for row in rows:
        scr = _parse_float(row.get("SCR"))
        dmag = _parse_float(row.get("disturbance_mag"))
        score = _parse_float(row.get("tradeoff_strength_score"))
        if scr is None or dmag is None or score is None:
            continue
        matrix[scr_values.index(scr), dmag_values.index(dmag)] = score
        class_by_cell[(scr, dmag)] = str(row.get("tradeoff_classification", ""))

    fig, ax = plt.subplots(figsize=(7.8, 5.2))
    image = ax.imshow(matrix, cmap="YlGnBu", aspect="auto", vmin=0.0)
    ax.set_xticks(range(len(dmag_values)))
    ax.set_xticklabels([f"{value:g}" for value in dmag_values])
    ax.set_yticks(range(len(scr_values)))
    ax.set_yticklabels([f"{value:g}" for value in scr_values])
    ax.set_xlabel("Disturbance magnitude")
    ax.set_ylabel("SCR")
    ax.set_title("Trade-off strength depends on SCR and disturbance")
    fig.colorbar(image, ax=ax, label="Trade-off strength score")
    for i, scr in enumerate(scr_values):
        for j, dmag in enumerate(dmag_values):
            value = matrix[i, j]
            if math.isnan(float(value)):
                continue
            label = class_by_cell.get((scr, dmag), "").replace("_tradeoff", "")
            ax.text(
                j,
                i,
                f"{float(value):.2f}\n{label}",
                ha="center",
                va="center",
                fontsize=8,
                color="#1f1f1f",
            )
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


def plot_surrogate_relationship_consistency(
    rows: Sequence[Mapping[str, Any]],
    output_path: Path | str,
) -> Path:
    """Summarize preserved trend rates by surrogate model."""
    plt = _pyplot()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    grouped: dict[str, list[bool]] = defaultdict(list)
    evidence_role: dict[str, str] = {}
    for row in rows:
        if not _truthy(row.get("data_available")):
            continue
        model = str(row.get("model_config_id", "")).strip()
        if not model:
            continue
        grouped[model].append(_truthy(row.get("tradeoff_direction_preserved")))
        evidence_role[model] = str(row.get("evidence_role", ""))

    models = sorted(grouped, key=_model_sort_key)
    rates = [
        sum(1 for value in grouped[model] if value) / len(grouped[model])
        if grouped[model]
        else 0.0
        for model in models
    ]
    colors = [
        "#2f6b4f" if model == PRIMARY_SURROGATE_MODEL else "#6f7892"
        for model in models
    ]

    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    x_positions = list(range(len(models)))
    bars = ax.bar(x_positions, rates, color=colors)
    ax.set_ylim(0, 1.08)
    ax.set_xticks(x_positions)
    ax.set_xticklabels([MODEL_LABELS.get(model, model) for model in models], rotation=20, ha="right")
    ax.set_ylabel("Preserved trade-off direction rate")
    ax.set_title("Offline surrogate selection preserves the relationship structure")
    ax.axhline(1.0, color="#333333", linewidth=0.8, linestyle="--", alpha=0.7)
    ax.grid(axis="y", alpha=0.25)
    for bar, rate, model in zip(bars, rates, models):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            min(rate + 0.03, 1.05),
            f"{rate:.0%}",
            ha="center",
            va="bottom",
            fontsize=9,
            weight="bold" if model == PRIMARY_SURROGATE_MODEL else "normal",
        )
        if model == PRIMARY_SURROGATE_MODEL:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                0.05,
                "primary",
                ha="center",
                va="bottom",
                fontsize=8,
                color="white",
                weight="bold",
            )
    ax.text(
        0.01,
        -0.20,
        (
            "Rates summarize existing true-metric evaluations under offline "
            "lookup/surrogate selection; this is not advanced AI control."
        ),
        transform=ax.transAxes,
        fontsize=8.5,
        color="#444444",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


def plot_monotonicity_summary(
    rows: Sequence[Mapping[str, Any]],
    output_path: Path | str,
) -> Path:
    """Appendix stacked trend counts by metric."""
    plt = _pyplot()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    metric_order = (
        "selected_D",
        "selected_J",
        "normalized_control_effort",
        "performance_score",
        "rocof_abs_max",
        "rms_post_disturbance_current_proxy",
        "rms_post_disturbance_apparent_power_proxy",
        "post_disturbance_effort_energy_proxy",
        "max_current_proxy",
        "max_apparent_power_proxy",
    )
    trend_order = (
        "monotonic_decreasing",
        "monotonic_increasing",
        "approximately_flat",
        "non_monotonic",
    )
    counts: dict[str, Counter[str]] = {metric: Counter() for metric in metric_order}
    for row in rows:
        metric = str(row.get("metric", ""))
        if metric not in counts:
            continue
        counts[metric][str(row.get("trend_classification", ""))] += 1

    fig, ax = plt.subplots(figsize=(11.2, 5.8))
    x_positions = list(range(len(metric_order)))
    bottoms = [0 for _ in metric_order]
    for trend in trend_order:
        values = [counts[metric][trend] for metric in metric_order]
        ax.bar(
            x_positions,
            values,
            bottom=bottoms,
            label=trend.replace("_", " "),
            color=TREND_COLORS[trend],
        )
        bottoms = [bottom + value for bottom, value in zip(bottoms, values)]
    ax.set_xticks(x_positions)
    ax.set_xticklabels([_metric_label(metric) for metric in metric_order], rotation=35, ha="right")
    ax.set_ylabel("Selector-scenario count")
    ax.set_title("Appendix monotonicity diagnostics by metric")
    ax.legend(frameon=False, ncol=2, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


def plot_threshold_knee_summary(
    rows: Sequence[Mapping[str, Any]],
    output_path: Path | str,
) -> Path:
    """Appendix threshold/knee diagnostic rate by metric."""
    plt = _pyplot()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        metric = str(row.get("metric", ""))
        if metric:
            grouped[metric].append(row)

    metrics = sorted(grouped, key=_metric_sort_key)
    rates: list[float] = []
    dominant_intervals: list[str] = []
    for metric in metrics:
        metric_rows = grouped[metric]
        rate = (
            sum(1 for row in metric_rows if _truthy(row.get("threshold_like")))
            / len(metric_rows)
        )
        rates.append(rate)
        dominant = Counter(
            str(row.get("largest_change_interval", "")) for row in metric_rows
        ).most_common(1)
        dominant_intervals.append(dominant[0][0] if dominant else "")

    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    y_positions = list(range(len(metrics)))
    ax.barh(y_positions, rates, color="#5b6f9f")
    ax.set_yticks(y_positions)
    ax.set_yticklabels([_metric_label(metric) for metric in metrics], fontsize=8)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Threshold-like diagnostic rate")
    ax.set_title("Appendix threshold/knee diagnostics")
    ax.grid(axis="x", alpha=0.25)
    for y_pos, rate, interval in zip(y_positions, rates, dominant_intervals):
        ax.text(
            min(rate + 0.02, 1.02),
            y_pos,
            f"{rate:.0%}; dominant {interval}",
            va="center",
            fontsize=8,
        )
    ax.text(
        0.0,
        -0.12,
        "Threshold/knee labels follow fixed diagnostic rules; they are not physical laws.",
        transform=ax.transAxes,
        fontsize=8.5,
        color="#444444",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


def plot_proxy_slopes_by_proxy(
    slope_rows: Sequence[Mapping[str, Any]],
    support_rows: Sequence[Mapping[str, Any]],
    output_path: Path | str,
) -> Path:
    """Appendix proxy slope summary by proxy."""
    plt = _pyplot()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    support_by_proxy = {
        str(row.get("proxy_name", "")): str(row.get("final_support_level", ""))
        for row in support_rows
    }
    grouped: dict[str, list[float]] = defaultdict(list)
    category_by_proxy: dict[str, str] = {}
    for row in slope_rows:
        proxy = str(row.get("proxy_name", ""))
        delta = _parse_float(row.get("endpoint_delta_vs_gamma_1"))
        if not proxy or delta is None:
            continue
        grouped[proxy].append(delta)
        category_by_proxy[proxy] = str(row.get("proxy_category", ""))
    proxies = sorted(
        grouped,
        key=lambda proxy: (
            _category_sort_key(category_by_proxy.get(proxy, "")),
            proxy,
        ),
    )
    deltas = [_mean(grouped[proxy]) for proxy in proxies]
    colors = [
        SUPPORT_COLORS.get(support_by_proxy.get(proxy, ""), "#8a8a8a")
        for proxy in proxies
    ]

    fig, ax = plt.subplots(figsize=(9.8, 5.8))
    y_positions = list(range(len(proxies)))
    ax.barh(y_positions, deltas, color=colors)
    ax.axvline(0.0, color="#333333", linewidth=0.8)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([PROXY_LABELS.get(proxy, proxy) for proxy in proxies], fontsize=8)
    ax.set_xlabel("Mean endpoint delta vs gamma=1")
    ax.set_title("Appendix proxy slopes by proxy")
    ax.grid(axis="x", alpha=0.25)
    ax.text(
        0.0,
        -0.14,
        "Negative slopes are interpretable as support only for RMS/energy-type proxies.",
        transform=ax.transAxes,
        fontsize=8.5,
        color="#444444",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


def plot_surrogate_protocol_stress_tests(
    rows: Sequence[Mapping[str, Any]],
    output_path: Path | str,
) -> Path:
    """Appendix model/protocol heatmap for surrogate consistency."""
    plt = _pyplot()
    import numpy as np
    from matplotlib.patches import Rectangle

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    filtered = [row for row in rows if _truthy(row.get("data_available"))]
    protocols = sorted({str(row.get("validation_protocol", "")) for row in filtered})
    models = sorted(
        {str(row.get("model_config_id", "")) for row in filtered},
        key=_model_sort_key,
    )
    matrix = np.full((len(protocols), len(models)), np.nan)
    for i, protocol in enumerate(protocols):
        for j, model in enumerate(models):
            subset = [
                row
                for row in filtered
                if str(row.get("validation_protocol", "")) == protocol
                and str(row.get("model_config_id", "")) == model
            ]
            if not subset:
                continue
            tradeoff_rate = sum(
                1 for row in subset if _truthy(row.get("tradeoff_direction_preserved"))
            ) / len(subset)
            proxy_rate = sum(
                1 for row in subset if _truthy(row.get("proxy_support_preserved"))
            ) / len(subset)
            matrix[i, j] = (tradeoff_rate + proxy_rate) / 2.0

    fig, ax = plt.subplots(figsize=(9.6, 4.9))
    image = ax.imshow(matrix, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([MODEL_LABELS.get(model, model) for model in models], rotation=25, ha="right")
    ax.set_yticks(range(len(protocols)))
    ax.set_yticklabels([protocol.replace("_", " ") for protocol in protocols])
    ax.set_title("Appendix surrogate protocol stress-test consistency")
    fig.colorbar(image, ax=ax, label="Mean preserved-rate diagnostic")
    for i in range(len(protocols)):
        for j, model in enumerate(models):
            value = matrix[i, j]
            if math.isnan(float(value)):
                continue
            ax.text(j, i, f"{float(value):.0%}", ha="center", va="center", color="white", weight="bold")
            if model == PRIMARY_SURROGATE_MODEL:
                ax.add_patch(
                    Rectangle(
                        (j - 0.5, i - 0.5),
                        1,
                        1,
                        fill=False,
                        edgecolor="#111111",
                        linewidth=2.0,
                    )
                )
    ax.text(
        0.0,
        -0.22,
        "Protocol stress tests are offline robustness diagnostics, not deployment validation.",
        transform=ax.transAxes,
        fontsize=8.5,
        color="#444444",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


def build_figure_specs() -> tuple[FigureSpec, ...]:
    """Return fixed audit metadata for all Step 6B figures."""
    specs = (
        FigureSpec(
            filename="fig1_framework_schematic.png",
            title="Framework schematic",
            source_csvs=(),
            columns_used=(),
            claim_supported=(
                "Frames the evidence chain: gamma -> selector -> selected J/D -> "
                "metrics -> proxies -> trade-off."
            ),
            safe_interpretation="Conceptual roadmap only; no numerical claim is made by this figure.",
            caveat="It must not be cited as empirical evidence.",
            paper_location="main paper",
            caption=(
                "Conceptual framework for reading the Step 6B evidence chain from "
                "safety factor to selected actions, dynamic metrics, proxy metrics, "
                "and trade-off interpretation."
            ),
            caveat_sentence="This schematic is conceptual and does not report new numerical results.",
            unsafe_wording_to_avoid="The framework proves safety-factor-aware control.",
        ),
        FigureSpec(
            filename="fig2_gamma_action_transition.png",
            title="Gamma action transition",
            source_csvs=("gamma_tradeoff_evaluated_results.csv",),
            columns_used=("selector_type", "SCR", "disturbance_mag", "gamma", "selected_D"),
            claim_supported="Gamma-sensitive selectors change applied action, especially selected D.",
            safe_interpretation=(
                "Increasing gamma is associated with lower selected damping over the "
                "tested finite J/D grid."
            ),
            caveat="Action changes are selector- and scenario-dependent.",
            paper_location="main paper",
            caption="Mean selected damping D versus gamma for the three gamma-sensitive selectors.",
            caveat_sentence="The plot reports selected actions from the tested candidate grid only.",
            unsafe_wording_to_avoid="Gamma universally changes every controller action.",
        ),
        FigureSpec(
            filename="fig3_action_performance_tradeoff.png",
            title="Action-performance trade-off",
            source_csvs=("gamma_tradeoff_evaluated_results.csv",),
            columns_used=(
                "selector_type",
                "gamma",
                "selected_D",
                "rocof_abs_max",
                "performance_score",
                "normalized_control_effort",
            ),
            claim_supported=(
                "Lower selected D/lower normalized effort is associated with worse "
                "RoCoF and performance score."
            ),
            safe_interpretation="This is a diagnostic association through selected action changes.",
            caveat="Mediation/regression diagnostics are not causal proof.",
            paper_location="main paper",
            caption=(
                "Action-context diagnostic linking selected damping to RoCoF, "
                "performance score, and normalized control effort."
            ),
            caveat_sentence="The figure supports an association, not a causal mediation proof.",
            unsafe_wording_to_avoid="Gamma directly causes worse performance independent of selected actions.",
        ),
        FigureSpec(
            filename="fig4_proxy_category_support_matrix.png",
            title="Proxy category support matrix",
            source_csvs=(
                "gamma_proxy_category_relationship_summary.csv",
                "physical_proxy_tradeoff_support_matrix.csv",
            ),
            columns_used=(
                "proxy_category",
                "number_strong_support",
                "number_partial_support",
                "number_no_support",
                "proxy_name",
                "support_ratio",
                "final_support_level",
            ),
            claim_supported=(
                "RMS/energy proxies support the effort-side trade-off; peak "
                "current/apparent-power proxies do not support the main claim."
            ),
            safe_interpretation="The trade-off is proxy-dependent and bounded to reduced-order proxies.",
            caveat=(
                "Peak current and apparent-power magnitude proxies are caveats, "
                "not positive safety evidence."
            ),
            paper_location="main paper",
            caption=(
                "Proxy support matrix showing that RMS and energy-type proxies "
                "support the trade-off while peak magnitude proxies do not."
            ),
            caveat_sentence=(
                "Peak current and apparent-power proxies should not be described "
                "as supporting improved safety."
            ),
            unsafe_wording_to_avoid="All physical proxies show safety improvement as gamma increases.",
        ),
        FigureSpec(
            filename="fig5_regime_tradeoff_heatmap.png",
            title="Regime trade-off heatmap",
            source_csvs=("gamma_regime_summary_by_scr_disturbance.csv",),
            columns_used=(
                "SCR",
                "disturbance_mag",
                "tradeoff_strength_score",
                "tradeoff_classification",
            ),
            claim_supported="Trade-off strength varies by SCR and disturbance regime.",
            safe_interpretation="Regime scores are normalized diagnostics, not risk probabilities.",
            caveat="The heatmap does not prove that weak grids always dominate sensitivity.",
            paper_location="main paper",
            caption="Trade-off strength score across tested SCR and disturbance combinations.",
            caveat_sentence="The score is a diagnostic summary, not a physical risk probability.",
            unsafe_wording_to_avoid="Weak-grid regimes always dominate all sensitivity.",
        ),
        FigureSpec(
            filename="fig6_surrogate_relationship_consistency.png",
            title="Surrogate relationship consistency",
            source_csvs=("gamma_surrogate_relationship_consistency.csv",),
            columns_used=(
                "validation_protocol",
                "model_config_id",
                "tradeoff_direction_preserved",
                "proxy_support_preserved",
                "limitation_note",
            ),
            claim_supported=(
                "Lookup, KNN, Random Forest, and tree-based offline surrogate "
                "selection preserve the relationship structure."
            ),
            safe_interpretation=(
                "This is bounded offline surrogate robustness, with Random Forest "
                "base features as the primary row."
            ),
            caveat="It is not advanced AI control or online deployment validation.",
            paper_location="main paper",
            caption=(
                "Preserved trade-off direction rates for offline surrogate-based "
                "gamma-sensitive selection."
            ),
            caveat_sentence=(
                "Surrogate evidence is bounded offline surrogate robustness, not "
                "advanced AI or deployment-ready control."
            ),
            unsafe_wording_to_avoid="The surrogate results validate an advanced AI controller.",
        ),
        FigureSpec(
            filename="app_fig_monotonicity_summary.png",
            title="Monotonicity summary",
            source_csvs=("gamma_action_monotonicity_summary.csv",),
            columns_used=("metric", "trend_classification", "selector_type"),
            claim_supported="Monotonicity diagnostics summarize trend direction across selector-scenarios.",
            safe_interpretation="Useful as appendix diagnostics for action and metric trends.",
            caveat="Monotonicity classes are descriptive and depend on tested gamma values.",
            paper_location="appendix",
            caption="Appendix monotonicity classification counts for selected action, performance, and proxy metrics.",
            caveat_sentence="These trend classes are diagnostics over the sampled gamma grid only.",
            unsafe_wording_to_avoid="Monotonicity proves a physical law.",
        ),
        FigureSpec(
            filename="app_fig_threshold_knee_summary.png",
            title="Threshold/knee summary",
            source_csvs=("gamma_threshold_knee_summary.csv",),
            columns_used=("metric", "largest_change_interval", "threshold_like", "diagnostic_rule"),
            claim_supported="Most observed changes are threshold-like under a fixed diagnostic rule.",
            safe_interpretation="Useful for describing where changes concentrate in gamma.",
            caveat="Threshold/knee labels are diagnostic rules, not physical laws.",
            paper_location="appendix",
            caption="Appendix threshold-like diagnostic rates and dominant gamma intervals by metric.",
            caveat_sentence="The threshold-like label follows a fixed diagnostic rule and is not a physical law.",
            unsafe_wording_to_avoid="The knee point is a universal physical threshold.",
        ),
        FigureSpec(
            filename="app_fig_proxy_slopes_by_proxy.png",
            title="Proxy slopes by proxy",
            source_csvs=(
                "gamma_proxy_slope_summary.csv",
                "physical_proxy_tradeoff_support_matrix.csv",
            ),
            columns_used=(
                "proxy_name",
                "proxy_category",
                "endpoint_delta_vs_gamma_1",
                "final_support_level",
            ),
            claim_supported="Proxy-level slopes expose which proxies support or fail the trade-off claim.",
            safe_interpretation="A negative endpoint delta is supportive only for the RMS/energy effort proxies.",
            caveat="Peak proxy slopes should remain caveats rather than main positive evidence.",
            paper_location="appendix",
            caption="Appendix endpoint deltas by physical proxy, colored by final support level.",
            caveat_sentence="Peak current/apparent-power rows must not be used as main supporting evidence.",
            unsafe_wording_to_avoid="Every proxy slope supports the safety claim.",
        ),
        FigureSpec(
            filename="app_fig_surrogate_protocol_stress_tests.png",
            title="Surrogate protocol stress tests",
            source_csvs=("gamma_surrogate_relationship_consistency.csv",),
            columns_used=(
                "validation_protocol",
                "model_config_id",
                "tradeoff_direction_preserved",
                "proxy_support_preserved",
            ),
            claim_supported="Surrogate relationship consistency survives grouped offline protocol checks.",
            safe_interpretation="Appendix stress-test view of bounded offline robustness.",
            caveat="Grouped validation is still offline and does not validate online control.",
            paper_location="appendix",
            caption="Appendix protocol-by-model preserved-rate diagnostics for surrogate scheduling.",
            caveat_sentence="These protocol checks are offline robustness diagnostics only.",
            unsafe_wording_to_avoid="The protocol stress tests prove deployment-ready AI control.",
        ),
    )
    return specs


def render_main_figures_plan(specs: Sequence[FigureSpec]) -> str:
    main_specs = [spec for spec in specs if spec.paper_location == "main paper"]
    lines = [
        "# Main Figures Plan",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "Purpose: select manuscript-ready figures that support the bounded Step 6B storyline without creating new scientific results.",
        "",
        "| Figure | Filename | Main message | Source CSVs | Required caveat |",
        "|---|---|---|---|---|",
    ]
    for index, spec in enumerate(main_specs, start=1):
        lines.append(
            "| "
            f"Figure {index} | `{spec.filename}` | {spec.claim_supported} | "
            f"{_format_sources(spec.source_csvs)} | {spec.caveat} |"
        )
    lines.extend(
        [
            "",
            "Recommended main-paper sequence:",
            "",
            "1. Start with the framework schematic to fix the causal-reading boundary.",
            "2. Show action transition before performance or proxy movement.",
            "3. Show the action-performance-effort diagnostic as an association, not causal proof.",
            "4. Keep proxy category limitations visible in the main paper.",
            "5. Use regime and surrogate figures as bounded robustness/context evidence.",
        ]
    )
    return "\n".join(lines) + "\n"


def render_appendix_figures_plan(specs: Sequence[FigureSpec]) -> str:
    appendix_specs = [spec for spec in specs if spec.paper_location == "appendix"]
    lines = [
        "# Appendix Figures Plan",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "Purpose: keep diagnostics visible without overloading the main paper or inflating claims.",
        "",
        "| Appendix figure | Filename | Role | Source CSVs | Boundary |",
        "|---|---|---|---|---|",
    ]
    for index, spec in enumerate(appendix_specs, start=1):
        lines.append(
            "| "
            f"Appendix Figure {index} | `{spec.filename}` | {spec.claim_supported} | "
            f"{_format_sources(spec.source_csvs)} | {spec.caveat} |"
        )
    lines.extend(
        [
            "",
            "Appendix-only rationale:",
            "",
            "- Monotonicity and threshold/knee figures are diagnostic summaries, not physical mechanisms.",
            "- Proxy slope details are useful for auditability, but the main paper should foreground category boundaries.",
            "- Protocol stress tests support bounded offline surrogate robustness only.",
        ]
    )
    return "\n".join(lines) + "\n"


def render_figure_data_audit(specs: Sequence[FigureSpec]) -> str:
    lines = [
        "# Figure Data Audit",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "Scope: every listed figure is regenerated by `Phase2/experiments/generate_paper_figures.py` from existing CSV files or from the conceptual framework specification. No MATLAB/Simulink simulation is run.",
        "",
    ]
    for spec in specs:
        lines.extend(
            [
                f"## `{spec.filename}`",
                "",
                f"- Paper location: {spec.paper_location}.",
                f"- Source CSVs: {_format_sources(spec.source_csvs)}.",
                f"- Columns used: {_format_columns(spec.columns_used)}.",
                f"- Claim supported: {spec.claim_supported}",
                f"- Safe interpretation: {spec.safe_interpretation}",
                f"- Caveat: {spec.caveat}",
                "",
            ]
        )
    return "\n".join(lines)


def render_caption_notes(specs: Sequence[FigureSpec]) -> str:
    lines = [
        "# Figure Caption Notes",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "Use these notes to keep caption wording aligned with the project boundaries.",
        "",
    ]
    for spec in specs:
        lines.extend(
            [
                f"## `{spec.filename}`",
                "",
                f"- Proposed caption: {spec.caption}",
                f"- Explicit caveat sentence: {spec.caveat_sentence}",
                f"- Unsafe wording to avoid: {spec.unsafe_wording_to_avoid}",
                "",
            ]
        )
    return "\n".join(lines)


def append_decision_log(path: Path | str) -> Path:
    """Append an idempotent Step 6B decision-log row."""
    log_path = Path(path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    marker = "Step 6B generated manuscript-ready figures and figure-data audit"
    row = (
        f"| {date.today().isoformat()} | {marker}. | "
        "The paper needs reproducible figures that preserve the Step 6A "
        "action-transition, proxy-category, regime, and bounded surrogate "
        "claim boundaries before manuscript drafting. | "
        "`Phase2/experiments/generate_paper_figures.py`; "
        "`Phase2/results/figures/paper/`; "
        "`paper/results/figure_data_audit.md`; "
        "`paper/results/figure_caption_notes.md`. No MATLAB/Simulink "
        "simulation, model edit, controller edit, new selector, or new AI model "
        "was introduced. |\n"
    )
    if log_path.exists():
        text = log_path.read_text(encoding="utf-8")
    else:
        text = (
            "# Decision Log\n\n"
            "| Date | Decision | Rationale | Evidence/source |\n"
            "|---|---|---|---|\n"
        )
    if marker not in text:
        if not text.endswith("\n"):
            text += "\n"
        text += row
        log_path.write_text(text, encoding="utf-8")
    return log_path


def aggregate_numeric_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    group_columns: Sequence[str],
    value_columns: Sequence[str],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], dict[str, list[float]]] = defaultdict(
        lambda: {column: [] for column in value_columns}
    )
    for row in rows:
        key_values: list[Any] = []
        valid_key = True
        for column in group_columns:
            if column == "gamma":
                value = _parse_float(row.get(column))
                if value is None:
                    valid_key = False
                    break
                key_values.append(value)
            else:
                value = str(row.get(column, "")).strip()
                if not value:
                    valid_key = False
                    break
                key_values.append(value)
        if not valid_key:
            continue
        key = tuple(key_values)
        for column in value_columns:
            value = _parse_float(row.get(column))
            if value is not None:
                grouped[key][column].append(value)

    output: list[dict[str, Any]] = []
    for key, values_by_column in grouped.items():
        item = {column: value for column, value in zip(group_columns, key)}
        for column, values in values_by_column.items():
            item[f"mean_{column}"] = _mean(values) if values else ""
        output.append(item)
    return output


def read_csv_rows(path: Path | str) -> tuple[list[dict[str, str]], list[str]]:
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV does not exist: {csv_path}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV is not a file: {csv_path}")
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")
        return list(reader), list(reader.fieldnames)


def write_text(path: Path | str, content: str) -> Path:
    text_path = Path(path)
    text_path.parent.mkdir(parents=True, exist_ok=True)
    text_path.write_text(content, encoding="utf-8")
    return text_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate Step 6B manuscript-ready figures and figure-data audit "
            "from existing CSV artifacts only."
        ),
    )
    parser.add_argument("--summary-dir", type=Path, default=SUMMARY_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument(
        "--main-figures-plan-md",
        type=Path,
        default=DEFAULT_MAIN_FIGURES_PLAN_MD,
    )
    parser.add_argument(
        "--appendix-figures-plan-md",
        type=Path,
        default=DEFAULT_APPENDIX_FIGURES_PLAN_MD,
    )
    parser.add_argument(
        "--figure-data-audit-md",
        type=Path,
        default=DEFAULT_FIGURE_DATA_AUDIT_MD,
    )
    parser.add_argument(
        "--figure-caption-notes-md",
        type=Path,
        default=DEFAULT_FIGURE_CAPTION_NOTES_MD,
    )
    parser.add_argument("--decision-log-md", type=Path, default=DEFAULT_DECISION_LOG_MD)
    parser.add_argument(
        "--skip-decision-log",
        action="store_true",
        help="Do not append the Step 6B row to the decision log.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = PaperFigureConfig(
        summary_dir=args.summary_dir,
        figures_dir=args.figures_dir,
        main_figures_plan_md=args.main_figures_plan_md,
        appendix_figures_plan_md=args.appendix_figures_plan_md,
        figure_data_audit_md=args.figure_data_audit_md,
        figure_caption_notes_md=args.figure_caption_notes_md,
        decision_log_md=args.decision_log_md,
        update_decision_log=not args.skip_decision_log,
    )
    try:
        result = run_paper_figure_generation(config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Paper figure generation failed: {exc}", file=sys.stderr)
        return 1

    print(f"Figures directory: {args.figures_dir}")
    for path in result.figure_paths:
        print(f"Figure: {path}")
    print(f"Main figures plan: {result.main_figures_plan_md}")
    print(f"Appendix figures plan: {result.appendix_figures_plan_md}")
    print(f"Figure data audit: {result.figure_data_audit_md}")
    print(f"Figure caption notes: {result.figure_caption_notes_md}")
    if result.decision_log_md is not None:
        print(f"Decision log: {result.decision_log_md}")
    print("MATLAB/Simulink simulations run: 0")
    return 0


def _pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "semibold",
            "font.size": 10,
        }
    )
    return plt


def _require_columns(path: Path, fieldnames: Sequence[str], required: Sequence[str]) -> None:
    missing = [column for column in required if column not in fieldnames]
    if missing:
        raise ValueError(f"CSV {path} missing required columns: {', '.join(missing)}")


def _parse_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        text = str(value).strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
    if not math.isfinite(number):
        return None
    return number


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


def _mean(values: Iterable[float]) -> float:
    items = [float(value) for value in values]
    if not items:
        raise ValueError("Cannot compute mean of an empty sequence.")
    return sum(items) / len(items)


def _selector_sort_key(selector: str) -> tuple[int, str]:
    order = {
        "gamma_risk_effort_linear": 0,
        "gamma_effort_budget": 1,
        "gamma_pareto_preference": 2,
    }
    return (order.get(selector, 99), selector)


def _category_sort_key(category: str) -> tuple[int, str]:
    order = {
        "absolute_magnitude_proxies": 0,
        "incremental_transient_proxies": 1,
        "cumulative_energy_proxies": 2,
    }
    return (order.get(category, 99), category)


def _model_sort_key(model: str) -> tuple[int, str]:
    order = {
        PRIMARY_SURROGATE_MODEL: 0,
        "knn_baseline__base_features": 1,
        "knn__base_features": 1,
        "extra_trees__base_features": 2,
        "random_forest__base_plus_effort_features": 3,
        "extra_trees__base_plus_effort_features": 4,
    }
    return (order.get(model, 99), model)


def _metric_sort_key(metric: str) -> tuple[int, str]:
    order = {
        "selected_D": 0,
        "selected_J": 1,
        "normalized_control_effort": 2,
        "performance_score": 3,
        "rocof_abs_max": 4,
        "rms_post_disturbance_current_proxy": 5,
        "rms_post_disturbance_apparent_power_proxy": 6,
        "post_disturbance_effort_energy_proxy": 7,
    }
    return (order.get(metric, 99), metric)


def _metric_label(metric: str) -> str:
    labels = {
        "selected_D": "selected D",
        "selected_J": "selected J",
        "normalized_control_effort": "normalized effort",
        "performance_score": "performance score",
        "rocof_abs_max": "RoCoF",
        "nadir_deviation": "nadir deviation",
        "settling_time_freq": "settling time",
        "max_voltage_dev": "voltage deviation",
        "rms_post_disturbance_current_proxy": "RMS current",
        "rms_post_disturbance_apparent_power_proxy": "RMS apparent power",
        "post_disturbance_effort_energy_proxy": "energy proxy",
        "max_current_proxy": "peak current",
        "max_apparent_power_proxy": "peak apparent power",
    }
    return labels.get(metric, metric.replace("_", " "))


def _format_sources(source_csvs: Sequence[str]) -> str:
    if not source_csvs:
        return "conceptual; no CSV source"
    return ", ".join(f"`{source}`" for source in source_csvs)


def _format_columns(columns: Sequence[str]) -> str:
    if not columns:
        return "not applicable"
    return ", ".join(f"`{column}`" for column in columns)


__all__ = [
    "ALL_INPUT_FILENAMES",
    "APPENDIX_FIGURE_FILENAMES",
    "EXPECTED_FIGURE_FILENAMES",
    "MAIN_FIGURE_FILENAMES",
    "PaperFigureConfig",
    "PaperFigureResult",
    "build_figure_specs",
    "load_input_tables",
    "render_caption_notes",
    "render_figure_data_audit",
    "run_paper_figure_generation",
]


if __name__ == "__main__":
    raise SystemExit(main())
