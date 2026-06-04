#!/usr/bin/env python3
"""Generate final gamma-performance paper figures from canonical CSV evidence.

This script is Python-only. It reads existing CSV/JSON artifacts, writes
manuscript figures and audit files, and never runs MATLAB/Simulink or mutates
input CSV files.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


PHASE2_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PHASE2_DIR.parent
DEFAULT_GAMMA_EVIDENCE_DIR = PHASE2_DIR / "results" / "summary" / "gamma_final"
DEFAULT_FIGURES_DIR = PHASE2_DIR / "results" / "figures" / "paper_gamma_final"

MAIN_FIGURE_FILENAMES: tuple[str, ...] = (
    "fig1_framework_gamma_selector_not_plant.png",
    "fig2_gamma_action_mediation_ablation.png",
    "fig3_dynamic_only_gamma_trends.png",
    "fig4_proxy_category_support_matrix.png",
    "fig5_regime_direct_delta_heatmaps.png",
)

APPENDIX_FIGURE_FILENAMES: tuple[str, ...] = (
    "app_fig_selected_action_transition_heatmap.png",
    "app_fig_representative_gamma_selected_frequency_response.png",
    "app_fig_surrogate_relationship_consistency.png",
    "app_fig_proxy_slopes_by_proxy.png",
    "app_fig_dynamic_only_slope_summary.png",
    "app_fig_threshold_knee_diagnostic.png",
)

REQUIRED_INPUT_COLUMNS: dict[str, tuple[str, ...]] = {
    "gamma_tradeoff_pairwise_vs_gamma1.csv": (
        "selector_type",
        "SCR",
        "disturbance_mag",
        "gamma",
        "ablation_mode",
        "baseline_gamma",
        "delta_performance_score",
        "delta_rocof_abs_max",
        "delta_nadir_deviation",
        "delta_settling_time_freq",
        "delta_max_voltage_dev",
        "delta_total_violation_severity",
        "delta_normalized_control_effort",
        "action_changed",
        "dynamic_response_changed",
    ),
    "gamma_dynamic_only_summary_by_selector_gamma.csv": (
        "selector_type",
        "gamma",
        "row_count",
        "mean_dynamic_only_score",
        "mean_frequency_only_score",
        "mean_rocof_abs_max",
        "mean_nadir_deviation",
        "mean_settling_time_freq",
        "mean_max_voltage_dev",
        "mean_selected_J",
        "mean_selected_D",
        "mean_normalized_control_effort",
    ),
    "gamma_dynamic_only_evaluated_results.csv": (
        "selector_type",
        "SCR",
        "disturbance_mag",
        "gamma",
        "selected_J",
        "selected_D",
        "normalized_control_effort",
        "rocof_abs_max",
        "nadir_deviation",
        "settling_time_freq",
        "max_voltage_dev",
        "dynamic_only_score",
        "frequency_only_score",
        "candidate_count_for_scenario",
        "dynamic_result_id",
        "status",
    ),
    "gamma_dynamic_only_pairwise_vs_gamma1.csv": (
        "selector_type",
        "SCR",
        "disturbance_mag",
        "gamma",
        "baseline_gamma",
        "delta_dynamic_only_score",
        "delta_frequency_only_score",
        "delta_rocof_abs_max",
        "delta_nadir_deviation",
        "delta_settling_time_freq",
        "delta_max_voltage_dev",
        "delta_selected_J",
        "delta_selected_D",
        "delta_normalized_control_effort",
    ),
    "gamma_proxy_category_relationship_summary.csv": (
        "proxy_category",
        "number_of_proxies",
        "number_strong_support",
        "number_partial_support",
        "number_no_support",
        "number_uninformative",
        "recommended_paper_role",
        "safe_wording",
        "unsafe_wording_to_avoid",
    ),
    "physical_proxy_tradeoff_support_matrix.csv": (
        "proxy_name",
        "category",
        "support_ratio",
        "final_support_level",
        "recommended_paper_usage",
    ),
    "gamma_action_transition_by_selector_scenario.csv": (
        "selector_type",
        "SCR",
        "disturbance_mag",
        "gamma_sequence",
        "selected_J_by_gamma",
        "selected_D_by_gamma",
        "selected_action_tuple_by_gamma",
        "action_changed_between_adjacent_gamma",
        "action_changed_vs_gamma_1_by_gamma",
        "number_of_unique_actions",
        "first_gamma_where_action_changes",
        "largest_action_jump_interval",
    ),
    "gamma_action_transition_summary.csv": (
        "selector_type",
        "scenario_count",
        "action_change_rate",
        "dominant_action_jump_interval",
        "interpretation",
    ),
    "gamma_surrogate_relationship_consistency.csv": (
        "data_available",
        "validation_protocol",
        "model_config_id",
        "model_name",
        "feature_set_name",
        "model_role",
        "evidence_role",
        "selector_type",
        "tradeoff_direction_preserved",
        "proxy_support_preserved",
        "limitation_note",
    ),
    "gamma_proxy_slope_summary.csv": (
        "selector_type",
        "SCR",
        "disturbance_mag",
        "proxy_name",
        "proxy_category",
        "slope_vs_gamma",
        "endpoint_delta_vs_gamma_1",
        "monotonicity",
        "supports_tradeoff_direction",
        "note",
    ),
    "gamma_dynamic_only_slope_summary.csv": (
        "row_type",
        "selector_type",
        "row_count",
        "dynamic_only_positive_slope_count",
        "dynamic_only_negative_slope_count",
        "dynamic_only_flat_slope_count",
        "frequency_only_positive_slope_count",
        "frequency_only_negative_slope_count",
        "frequency_only_flat_slope_count",
    ),
    "gamma_threshold_knee_summary.csv": (
        "selector_type",
        "SCR",
        "disturbance_mag",
        "metric",
        "adjacent_gamma_intervals",
        "absolute_change_by_interval",
        "largest_change_interval",
        "threshold_like",
        "diagnostic_rule",
        "note",
    ),
    "gamma_tradeoff_evaluated_results.csv": (
        "selector_type",
        "SCR",
        "disturbance_mag",
        "gamma",
        "selected_J",
        "selected_D",
        "selected_action_tuple",
        "normalized_control_effort",
        "rocof_abs_max",
        "nadir",
        "nadir_deviation",
        "dynamic_result_id",
        "status",
        "raw_json_path",
        "raw_json_path_for_waveform",
    ),
}

ALL_INPUT_FILENAMES: tuple[str, ...] = tuple(REQUIRED_INPUT_COLUMNS)

SELECTOR_LABELS: dict[str, str] = {
    "gamma_risk_effort_linear": "risk-effort linear",
    "gamma_effort_budget": "effort budget",
    "gamma_pareto_preference": "pareto preference",
}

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

MODEL_LABELS: dict[str, str] = {
    "random_forest__base_features": "RF base",
    "random_forest__base_plus_effort_features": "RF + effort",
    "extra_trees__base_features": "ET base",
    "extra_trees__base_plus_effort_features": "ET + effort",
    "knn_baseline__base_features": "KNN base",
    "knn__base_features": "KNN base",
}

DYNAMIC_ONLY_MAIN_PANEL_SPECS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "mean_selected_D",
        "selected_D",
        "Selected damping D",
        "A. Selected damping",
        "Lower values indicate lower selected damping action.",
    ),
    (
        "mean_normalized_control_effort",
        "normalized_control_effort",
        "Normalized control effort",
        "B. Normalized effort",
        "Lower values indicate lower normalized control-effort proxy.",
    ),
    (
        "mean_dynamic_only_score",
        "dynamic_only_score",
        "Dynamic-only score",
        "C. Dynamic-only score",
        "Higher values are worse; effort terms are excluded.",
    ),
    (
        "mean_frequency_only_score",
        "frequency_only_score",
        "Frequency-only score",
        "D. Frequency-only score",
        "Higher values are worse; effort terms are excluded.",
    ),
    (
        "mean_rocof_abs_max",
        "rocof_abs_max",
        "RoCoF abs max",
        "E. RoCoF",
        "Higher values are worse.",
    ),
    (
        "mean_nadir_deviation",
        "nadir_deviation",
        "Nadir deviation",
        "F. Nadir deviation",
        "Higher values are worse.",
    ),
)

FIGURE_AUDIT_DETAILS: dict[str, dict[str, str]] = {
    "fig1_framework_gamma_selector_not_plant.png": {
        "filters_used": "None.",
        "derived_calculations": "None.",
        "panel_definitions": "Conceptual blocks: finite J/D grid, offline selector/evaluation, selected action, plant dynamics, direct metrics/proxies.",
        "direction_interpretation": "No numeric direction; it defines the evidence chain.",
        "must_not_claim": "Do not claim gamma is a plant input, hardware safety factor, online AI safety mechanism, or proof of safety.",
    },
    "fig2_gamma_action_mediation_ablation.png": {
        "filters_used": "gamma=2 versus baseline_gamma=1; ablation_mode in constraint_only, policy_only, coupled_gamma.",
        "derived_calculations": "Mean and min/max endpoint deltas by ablation_mode; action_changed and dynamic_response_changed fractions; bars average over the three gamma-sensitive selectors and tested SCR/disturbance scenarios.",
        "panel_definitions": "Changed-row fraction plus delta_rocof_abs_max, delta_nadir_deviation, delta_normalized_control_effort, delta_total_violation_severity.",
        "direction_interpretation": "Positive RoCoF/nadir/violation deltas are worse; negative normalized-effort delta means lower effort.",
        "must_not_claim": "Do not claim formal causal mediation, direct gamma physics, hardware safety, grid-code safety, or physical thresholds.",
    },
    "fig3_dynamic_only_gamma_trends.png": {
        "filters_used": "All gamma values and all gamma-sensitive selectors; evaluated overlays use status=success rows.",
        "derived_calculations": "Trend lines use precomputed selector/gamma means; shaded ranges use scenario-level min/max from evaluated rows.",
        "panel_definitions": "2x3 panels: mean_selected_D, mean_normalized_control_effort, mean_dynamic_only_score, mean_frequency_only_score, mean_rocof_abs_max, mean_nadir_deviation.",
        "direction_interpretation": "Lower D/effort means lower selected action/effort proxy; higher dynamic-only, frequency-only, RoCoF, and nadir-deviation values are worse.",
        "must_not_claim": "Do not claim performance_score-only evidence, direct gamma physics, universal behavior, or hardware/grid-code safety.",
    },
    "fig4_proxy_category_support_matrix.png": {
        "filters_used": "All proxy categories and all proxy names.",
        "derived_calculations": "Uses precomputed category support counts and proxy support ratios.",
        "panel_definitions": "Category support-count panel and proxy-level support-ratio panel.",
        "direction_interpretation": "Strong support means support for the reduced-order trade-off pattern only; peak magnitude proxies are caveats.",
        "must_not_claim": "Do not claim all proxies improve or reduced-order proxies prove hardware safety.",
    },
    "fig5_regime_direct_delta_heatmaps.png": {
        "filters_used": "gamma=2 versus baseline_gamma=1 across all gamma-sensitive selectors.",
        "derived_calculations": "Mean endpoint deltas by SCR and disturbance magnitude across selectors.",
        "panel_definitions": "Heatmaps for delta_selected_D, delta_normalized_control_effort, delta_rocof_abs_max, delta_nadir_deviation.",
        "direction_interpretation": "Negative D/effort deltas mean lower selected damping/effort; positive RoCoF/nadir deltas are worse.",
        "must_not_claim": "Do not claim composite risk, weak-grid universality, physical risk probabilities, or universal thresholds.",
    },
    "app_fig_selected_action_transition_heatmap.png": {
        "filters_used": "All selector/scenario transition rows.",
        "derived_calculations": "Pipe-separated gamma and selected-D sequences are parsed into heatmap cells.",
        "panel_definitions": "One selected-D heatmap per selector; x marks action changes versus gamma=1.",
        "direction_interpretation": "Lower cell values are lower selected damping; x marks action transition only.",
        "must_not_claim": "Do not claim transition intervals are physical thresholds or action changes alone prove performance.",
    },
    "app_fig_representative_gamma_selected_frequency_response.png": {
        "filters_used": "First deterministic selector/SCR/disturbance pair with unique gamma=1 and gamma=2 rows, changed action, and JSON/CSV metric consistency.",
        "derived_calculations": "Frequency deviation is freq - 50.0; JSON metrics are checked against selected CSV row where available.",
        "panel_definitions": "Overlay of gamma=1 and gamma=2 frequency-deviation traces with selected J/D, RoCoF, and nadir-deviation annotations.",
        "direction_interpretation": "More negative frequency deviation and larger RoCoF/nadir deviation are worse.",
        "must_not_claim": "Do not claim a representative trace proves aggregate behavior or grid-code safety.",
    },
    "app_fig_surrogate_relationship_consistency.png": {
        "filters_used": "data_available=true.",
        "derived_calculations": "Preserved-rate diagnostics by model for trade-off direction and proxy support.",
        "panel_definitions": "Grouped bars by model configuration.",
        "direction_interpretation": "Higher preserved rate means offline relationship direction matched lookup evidence more often.",
        "must_not_claim": "Do not claim advanced AI, online AI safety, deployment-ready control, or physical validation.",
    },
    "app_fig_proxy_slopes_by_proxy.png": {
        "filters_used": "All proxy slope rows and proxy support rows.",
        "derived_calculations": "Mean endpoint delta versus gamma=1 by proxy; color by final support level.",
        "panel_definitions": "Horizontal proxy-level endpoint-delta bars.",
        "direction_interpretation": "Negative deltas support the claim only for RMS/energy-type proxies classified as support.",
        "must_not_claim": "Do not claim sign alone proves support or hardware stress reduction.",
    },
    "app_fig_dynamic_only_slope_summary.png": {
        "filters_used": "row_type=selector_aggregate.",
        "derived_calculations": "Uses precomputed positive/negative/flat slope counts.",
        "panel_definitions": "Dynamic-only score and frequency-only score slope-count panels.",
        "direction_interpretation": "Positive slope count indicates worsening score over sampled gamma values.",
        "must_not_claim": "Do not claim slope classes are physical laws or replace direct RoCoF/nadir evidence.",
    },
    "app_fig_threshold_knee_diagnostic.png": {
        "filters_used": "Selected action, dynamic, effort, and RMS/energy proxy metrics only.",
        "derived_calculations": "Threshold-like fraction and most common largest-change interval by metric.",
        "panel_definitions": "Horizontal diagnostic-rate bars with dominant interval labels.",
        "direction_interpretation": "Higher rate means changes concentrate under the fixed diagnostic rule.",
        "must_not_claim": "Do not claim physical gamma thresholds, hardware thresholds, or grid-code transition points.",
    },
}


@dataclass(frozen=True)
class GammaPaperFigureConfig:
    """Inputs and outputs for final gamma paper figures."""

    gamma_evidence_dir: Path | str = DEFAULT_GAMMA_EVIDENCE_DIR
    figures_dir: Path | str = DEFAULT_FIGURES_DIR
    project_root: Path | str = PROJECT_ROOT


@dataclass(frozen=True)
class FigureRecord:
    """Manifest and audit metadata for one figure."""

    filename: str
    placement: str
    status: str
    output_path: Path | None
    source_csvs: tuple[str, ...]
    required_columns: tuple[str, ...]
    claim_type: str
    claim_supported: str
    caveat: str
    caption: str
    omitted_reason: str = ""
    filters_used: str = ""
    derived_calculations: str = ""
    panel_definitions: str = ""
    direction_interpretation: str = ""
    must_not_claim: str = ""


@dataclass(frozen=True)
class GammaPaperFigureResult:
    """Generated final gamma paper figure outputs."""

    figure_paths: tuple[Path, ...]
    manifest_csv: Path
    figure_data_audit_md: Path
    figure_caption_notes_md: Path
    figure_records: tuple[FigureRecord, ...]


def run_gamma_paper_figure_generation(
    config: GammaPaperFigureConfig = GammaPaperFigureConfig(),
) -> GammaPaperFigureResult:
    """Generate final gamma paper figures and audit artifacts."""

    evidence_dir = Path(config.gamma_evidence_dir)
    figures_dir = Path(config.figures_dir)
    project_root = Path(config.project_root)
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables = load_input_tables(evidence_dir)

    records: list[FigureRecord] = []

    records.append(
        _record_generated(
            filename="fig1_framework_gamma_selector_not_plant.png",
            placement="main",
            output_path=plot_framework_schematic(
                figures_dir / "fig1_framework_gamma_selector_not_plant.png"
            ),
            source_csvs=(),
            required_columns=(),
            claim_type="formula-driven conceptual",
            claim_supported=(
                "Gamma is a proxy-safety/conservativeness factor in offline "
                "selection, not a plant dynamics parameter."
            ),
            caveat="Conceptual map only; no numerical result is reported.",
            caption=(
                "Framework for interpreting gamma as an offline selector/evaluation "
                "factor that can affect dynamics only through selected J/D actions."
            ),
        )
    )
    records.append(
        _record_generated(
            filename="fig2_gamma_action_mediation_ablation.png",
            placement="main",
            output_path=plot_action_mediation_ablation(
                tables["gamma_tradeoff_pairwise_vs_gamma1.csv"],
                figures_dir / "fig2_gamma_action_mediation_ablation.png",
            ),
            source_csvs=("gamma_tradeoff_pairwise_vs_gamma1.csv",),
            required_columns=REQUIRED_INPUT_COLUMNS[
                "gamma_tradeoff_pairwise_vs_gamma1.csv"
            ],
            claim_type="experiment-supported diagnostic",
            claim_supported=(
                "Gamma-related dynamic changes appear when gamma changes selected "
                "actions; ablation panels separate action-mediated deltas from "
                "label-only changes."
            ),
            caveat="Diagnostic ablation only; not a formal causal mediation proof.",
            caption=(
                "Gamma=2 minus gamma=1 ablation deltas over the finite J/D grid, "
                "with bars averaged over the three gamma-sensitive selectors and "
                "tested SCR/disturbance scenarios."
            ),
        )
    )
    records.append(
        _record_generated(
            filename="fig3_dynamic_only_gamma_trends.png",
            placement="main",
            output_path=plot_dynamic_only_gamma_trends(
                tables["gamma_dynamic_only_summary_by_selector_gamma.csv"],
                tables["gamma_dynamic_only_evaluated_results.csv"],
                figures_dir / "fig3_dynamic_only_gamma_trends.png",
            ),
            source_csvs=(
                "gamma_dynamic_only_summary_by_selector_gamma.csv",
                "gamma_dynamic_only_evaluated_results.csv",
            ),
            required_columns=(
                REQUIRED_INPUT_COLUMNS[
                    "gamma_dynamic_only_summary_by_selector_gamma.csv"
                ]
                + REQUIRED_INPUT_COLUMNS["gamma_dynamic_only_evaluated_results.csv"]
            ),
            claim_type="experiment-supported",
            claim_supported=(
                "Increasing gamma shifts selected damping and normalized effort "
                "downward while dynamic-only, frequency-only, RoCoF, and "
                "nadir-deviation trends worsen."
            ),
            caveat=(
                "Dynamic-only and frequency-only scores exclude selected J/D effort "
                "terms and normalized effort."
            ),
            caption=(
                "Dynamic-only gamma trends using selector/gamma summary means, "
                "including effort-excluded dynamic-only and frequency-only scores."
            ),
        )
    )
    records.append(
        _record_generated(
            filename="fig4_proxy_category_support_matrix.png",
            placement="main",
            output_path=plot_proxy_category_support_matrix(
                tables["gamma_proxy_category_relationship_summary.csv"],
                tables["physical_proxy_tradeoff_support_matrix.csv"],
                figures_dir / "fig4_proxy_category_support_matrix.png",
            ),
            source_csvs=(
                "gamma_proxy_category_relationship_summary.csv",
                "physical_proxy_tradeoff_support_matrix.csv",
            ),
            required_columns=(
                REQUIRED_INPUT_COLUMNS[
                    "gamma_proxy_category_relationship_summary.csv"
                ]
                + REQUIRED_INPUT_COLUMNS["physical_proxy_tradeoff_support_matrix.csv"]
            ),
            claim_type="experiment-supported with formula-defined proxy categories",
            claim_supported=(
                "RMS/energy proxies support the effort-side trade-off; peak "
                "magnitude proxies are caveats."
            ),
            caveat=(
                "Reduced-order proxies do not establish hardware safety or "
                "grid-code safety."
            ),
            caption=(
                "Proxy support matrix showing category-dependent evidence for "
                "the performance-effort trade-off."
            ),
        )
    )
    records.append(
        _record_generated(
            filename="fig5_regime_direct_delta_heatmaps.png",
            placement="main",
            output_path=plot_regime_direct_delta_heatmaps(
                tables["gamma_dynamic_only_pairwise_vs_gamma1.csv"],
                figures_dir / "fig5_regime_direct_delta_heatmaps.png",
            ),
            source_csvs=("gamma_dynamic_only_pairwise_vs_gamma1.csv",),
            required_columns=REQUIRED_INPUT_COLUMNS[
                "gamma_dynamic_only_pairwise_vs_gamma1.csv"
            ],
            claim_type="experiment-supported",
            claim_supported=(
                "SCR/disturbance regimes change direct endpoint deltas in selected "
                "D, normalized effort, RoCoF, and nadir deviation."
            ),
            caveat=(
                "Heatmaps show endpoint deltas, not physical risk probabilities "
                "or universal thresholds; proxy evidence is handled in Figure 4."
            ),
            caption=(
                "Direct gamma=2 minus gamma=1 endpoint deltas by SCR and "
                "disturbance magnitude."
            ),
        )
    )

    records.append(
        _record_generated(
            filename="app_fig_selected_action_transition_heatmap.png",
            placement="appendix",
            output_path=plot_selected_action_transition_heatmap(
                tables["gamma_action_transition_by_selector_scenario.csv"],
                figures_dir / "app_fig_selected_action_transition_heatmap.png",
            ),
            source_csvs=("gamma_action_transition_by_selector_scenario.csv",),
            required_columns=REQUIRED_INPUT_COLUMNS[
                "gamma_action_transition_by_selector_scenario.csv"
            ],
            claim_type="diagnostic",
            claim_supported="Scenario-level selected action transitions across gamma.",
            caveat="Transition locations are sampled-grid diagnostics only.",
            caption=(
                "Scenario-level selected damping transitions over the sampled "
                "gamma grid."
            ),
        )
    )

    waveform_record = plot_representative_frequency_response_if_available(
        tables["gamma_tradeoff_evaluated_results.csv"],
        figures_dir / "app_fig_representative_gamma_selected_frequency_response.png",
        project_root=project_root,
    )
    records.append(waveform_record)

    records.append(
        _record_generated(
            filename="app_fig_surrogate_relationship_consistency.png",
            placement="appendix",
            output_path=plot_surrogate_relationship_consistency(
                tables["gamma_surrogate_relationship_consistency.csv"],
                figures_dir / "app_fig_surrogate_relationship_consistency.png",
            ),
            source_csvs=("gamma_surrogate_relationship_consistency.csv",),
            required_columns=REQUIRED_INPUT_COLUMNS[
                "gamma_surrogate_relationship_consistency.csv"
            ],
            claim_type="diagnostic robustness",
            claim_supported=(
                "Offline surrogate checks preserve the relationship structure in "
                "bounded protocols."
            ),
            caveat="Offline robustness only; not online AI control or deployment validation.",
            caption=(
                "Offline surrogate relationship-consistency diagnostics by model."
            ),
        )
    )
    records.append(
        _record_generated(
            filename="app_fig_proxy_slopes_by_proxy.png",
            placement="appendix",
            output_path=plot_proxy_slopes_by_proxy(
                tables["gamma_proxy_slope_summary.csv"],
                tables["physical_proxy_tradeoff_support_matrix.csv"],
                figures_dir / "app_fig_proxy_slopes_by_proxy.png",
            ),
            source_csvs=(
                "gamma_proxy_slope_summary.csv",
                "physical_proxy_tradeoff_support_matrix.csv",
            ),
            required_columns=(
                REQUIRED_INPUT_COLUMNS["gamma_proxy_slope_summary.csv"]
                + REQUIRED_INPUT_COLUMNS["physical_proxy_tradeoff_support_matrix.csv"]
            ),
            claim_type="diagnostic",
            claim_supported="Proxy-level slopes identify supporting proxies and caveats.",
            caveat="Interpret support by proxy category and support level, not sign alone.",
            caption="Proxy-level endpoint deltas colored by support classification.",
        )
    )
    records.append(
        _record_generated(
            filename="app_fig_dynamic_only_slope_summary.png",
            placement="appendix",
            output_path=plot_dynamic_only_slope_summary(
                tables["gamma_dynamic_only_slope_summary.csv"],
                figures_dir / "app_fig_dynamic_only_slope_summary.png",
            ),
            source_csvs=("gamma_dynamic_only_slope_summary.csv",),
            required_columns=REQUIRED_INPUT_COLUMNS[
                "gamma_dynamic_only_slope_summary.csv"
            ],
            claim_type="diagnostic",
            claim_supported=(
                "Dynamic-only and frequency-only trend directions summarized "
                "across selector-scenario groups."
            ),
            caveat="Slope classes are sampled-grid diagnostics only.",
            caption="Appendix dynamic-only and frequency-only slope direction counts.",
        )
    )
    records.append(
        _record_generated(
            filename="app_fig_threshold_knee_diagnostic.png",
            placement="appendix",
            output_path=plot_threshold_knee_diagnostic(
                tables["gamma_threshold_knee_summary.csv"],
                figures_dir / "app_fig_threshold_knee_diagnostic.png",
            ),
            source_csvs=("gamma_threshold_knee_summary.csv",),
            required_columns=REQUIRED_INPUT_COLUMNS[
                "gamma_threshold_knee_summary.csv"
            ],
            claim_type="diagnostic",
            claim_supported=(
                "Some sampled gamma changes concentrate in adjacent intervals "
                "under a fixed rule."
            ),
            caveat="Threshold-like labels are not physical gamma thresholds.",
            caption="Non-physical threshold/knee diagnostics over sampled gamma values.",
        )
    )

    manifest_csv = write_manifest_csv(
        figures_dir / "figure_manifest.csv",
        records,
        project_root=project_root,
    )
    audit_md = write_text(
        figures_dir / "figure_data_audit.md",
        render_figure_data_audit(records, evidence_dir, project_root=project_root),
    )
    caption_md = write_text(
        figures_dir / "figure_caption_notes.md",
        render_caption_notes(records),
    )
    return GammaPaperFigureResult(
        figure_paths=tuple(
            record.output_path
            for record in records
            if record.status == "generated" and record.output_path is not None
        ),
        manifest_csv=manifest_csv,
        figure_data_audit_md=audit_md,
        figure_caption_notes_md=caption_md,
        figure_records=tuple(records),
    )


def load_input_tables(evidence_dir: Path | str) -> dict[str, list[dict[str, str]]]:
    """Load and validate all required canonical evidence CSVs."""

    base = Path(evidence_dir)
    tables: dict[str, list[dict[str, str]]] = {}
    for filename, required_columns in REQUIRED_INPUT_COLUMNS.items():
        path = base / filename
        rows, fieldnames = read_csv_rows(path)
        require_columns(path, fieldnames, required_columns)
        if not rows:
            raise ValueError(f"CSV has no data rows: {path}")
        tables[filename] = rows
    return tables


def plot_framework_schematic(output_path: Path | str) -> Path:
    """Create the gamma selector-not-plant schematic."""

    plt = pyplot()
    from matplotlib.patches import FancyBboxPatch

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12.5, 4.1))
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    boxes = (
        ("finite J/D\ncandidate grid", "#e8eef7", 0.03, 0.35, 0.16, 0.24),
        ("offline selector /\nevaluation", "#dcebd9", 0.25, 0.35, 0.16, 0.24),
        ("selected\naction (J,D)", "#f4ead1", 0.47, 0.35, 0.14, 0.24),
        ("plant dynamics\nuses selected J/D", "#e7e1ef", 0.67, 0.35, 0.16, 0.24),
        ("direct metrics\nand proxies", "#d9edf0", 0.86, 0.35, 0.11, 0.24),
    )
    for label, color, left, bottom, width, height in boxes:
        patch = FancyBboxPatch(
            (left, bottom),
            width,
            height,
            boxstyle="round,pad=0.02,rounding_size=0.018",
            linewidth=1.1,
            edgecolor="#333333",
            facecolor=color,
        )
        ax.add_patch(patch)
        ax.text(
            left + width / 2,
            bottom + height / 2,
            label,
            ha="center",
            va="center",
            fontsize=10.5,
            weight="semibold",
        )
    arrow_pairs = ((0.19, 0.33), (0.41, 0.47), (0.61, 0.67), (0.83, 0.86))
    for start, end in arrow_pairs:
        ax.annotate(
            "",
            xy=(end, 0.47),
            xytext=(start, 0.47),
            arrowprops={"arrowstyle": "->", "lw": 1.4, "color": "#333333"},
        )

    gamma_patch = FancyBboxPatch(
        (0.25, 0.72),
        0.16,
        0.13,
        boxstyle="round,pad=0.02,rounding_size=0.018",
        linewidth=1.1,
        edgecolor="#333333",
        facecolor="#f1dfdf",
    )
    ax.add_patch(gamma_patch)
    ax.text(
        0.33,
        0.785,
        "gamma:\nproxy-safety /\nconservativeness",
        ha="center",
        va="center",
        fontsize=9.5,
        weight="semibold",
    )
    ax.annotate(
        "",
        xy=(0.33, 0.61),
        xytext=(0.33, 0.72),
        arrowprops={"arrowstyle": "->", "lw": 1.2, "color": "#333333"},
    )
    ax.annotate(
        "not a plant input",
        xy=(0.75, 0.63),
        xytext=(0.50, 0.80),
        ha="center",
        fontsize=9.0,
        color="#7a2d2d",
        arrowprops={"arrowstyle": "-|>", "lw": 1.0, "color": "#7a2d2d", "linestyle": "--"},
    )
    ax.text(
        0.5,
        0.12,
        (
            "Gamma can change dynamic results only through the selected J/D "
            "candidate in this offline reduced-order scheduling study."
        ),
        ha="center",
        fontsize=9.5,
        color="#444444",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


def plot_action_mediation_ablation(
    rows: Sequence[Mapping[str, Any]],
    output_path: Path | str,
) -> Path:
    """Plot ablation/action-mediation endpoint deltas."""

    plt = pyplot()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    filtered = [
        row
        for row in rows
        if float_equals(_parse_float(row.get("gamma")), 2.0)
        and float_equals(_parse_float(row.get("baseline_gamma")), 1.0)
    ]
    modes = ["constraint_only", "policy_only", "coupled_gamma"]
    labels = ["constraint\nonly", "policy\nonly", "coupled\ngamma"]
    metrics = (
        ("delta_rocof_abs_max", "Delta RoCoF\n(larger worse)"),
        ("delta_nadir_deviation", "Delta nadir dev.\n(larger worse)"),
        ("delta_normalized_control_effort", "Delta norm. effort\n(lower is less effort)"),
        ("delta_total_violation_severity", "Delta violation\nseverity"),
    )
    fig, axes = plt.subplots(1, 5, figsize=(16.5, 4.4), constrained_layout=True)
    x_positions = list(range(len(modes)))

    action_fracs = []
    response_fracs = []
    for mode in modes:
        subset = [row for row in filtered if str(row.get("ablation_mode")) == mode]
        if not subset:
            action_fracs.append(0.0)
            response_fracs.append(0.0)
            continue
        action_fracs.append(sum(_truthy(row.get("action_changed")) for row in subset) / len(subset))
        response_fracs.append(
            sum(_truthy(row.get("dynamic_response_changed")) for row in subset) / len(subset)
        )
    width = 0.36
    axes[0].bar([x - width / 2 for x in x_positions], action_fracs, width=width, label="action")
    axes[0].bar([x + width / 2 for x in x_positions], response_fracs, width=width, label="response")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Fraction")
    axes[0].set_title("Changed rows")
    axes[0].set_xticks(x_positions)
    axes[0].set_xticklabels(labels)
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    for ax, (metric, ylabel) in zip(axes[1:], metrics):
        means: list[float] = []
        lows: list[float] = []
        highs: list[float] = []
        for mode in modes:
            values = [
                value
                for value in (_parse_float(row.get(metric)) for row in filtered if str(row.get("ablation_mode")) == mode)
                if value is not None
            ]
            means.append(_mean(values) if values else 0.0)
            lows.append(min(values) if values else 0.0)
            highs.append(max(values) if values else 0.0)
        ax.bar(x_positions, means, color="#6f7892")
        ax.axhline(0.0, color="#333333", linewidth=0.8)
        yerr_low = [mean - low for mean, low in zip(means, lows)]
        yerr_high = [high - mean for mean, high in zip(means, highs)]
        ax.errorbar(
            x_positions,
            means,
            yerr=[yerr_low, yerr_high],
            fmt="none",
            ecolor="#333333",
            capsize=3,
            linewidth=0.9,
        )
        ax.set_xticks(x_positions)
        ax.set_xticklabels(labels)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Gamma endpoint deltas are interpreted through selected-action changes")
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


def plot_dynamic_only_gamma_trends(
    summary_rows: Sequence[Mapping[str, Any]],
    evaluated_rows: Sequence[Mapping[str, Any]],
    output_path: Path | str,
) -> Path:
    """Plot dynamic-only trend lines from summary rows with evaluated ranges."""

    plt = pyplot()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    selectors = sorted(
        {str(row.get("selector_type")) for row in summary_rows},
        key=selector_sort_key,
    )
    colors = ("#2f6b4f", "#5b6f9f", "#b64f4f")
    fig, axes = plt.subplots(2, 3, figsize=(14.8, 7.6), constrained_layout=False)
    axes_flat = list(axes.ravel())
    range_index = build_range_index(evaluated_rows)

    for ax, (summary_metric, raw_metric, ylabel, title, direction_note) in zip(
        axes_flat,
        DYNAMIC_ONLY_MAIN_PANEL_SPECS,
    ):
        for index, selector in enumerate(selectors):
            selector_rows = [
                row
                for row in summary_rows
                if str(row.get("selector_type")) == selector
                and _parse_float(row.get("gamma")) is not None
                and _parse_float(row.get(summary_metric)) is not None
            ]
            selector_rows.sort(key=lambda row: _parse_float(row.get("gamma")) or 0.0)
            gammas = [_parse_float(row.get("gamma")) for row in selector_rows]
            means = [_parse_float(row.get(summary_metric)) for row in selector_rows]
            clean = [
                (gamma, mean)
                for gamma, mean in zip(gammas, means)
                if gamma is not None and mean is not None
            ]
            if not clean:
                continue
            xs, ys = zip(*clean)
            color = colors[index % len(colors)]
            ax.plot(
                xs,
                ys,
                marker="o",
                linewidth=2.0,
                label=SELECTOR_LABELS.get(selector, selector),
                color=color,
            )
            lows: list[float] = []
            highs: list[float] = []
            range_xs: list[float] = []
            for gamma in xs:
                values = range_index.get((selector, gamma, raw_metric), [])
                if values:
                    range_xs.append(gamma)
                    lows.append(min(values))
                    highs.append(max(values))
            if range_xs:
                ax.fill_between(range_xs, lows, highs, color=color, alpha=0.06, linewidth=0)
        ax.set_xlabel("gamma")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.text(
            0.02,
            0.03,
            direction_note,
            transform=ax.transAxes,
            fontsize=7.4,
            color="#444444",
        va="bottom",
    )
    axes_flat[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Dynamic-only gamma trends exclude effort terms from the score")
    fig.tight_layout(rect=(0.0, 0.085, 1.0, 0.94))
    fig.text(
        0.5,
        0.03,
        (
            "Dynamic-only/frequency-only scores are based on direct dynamic "
            "metrics and exclude selected J/D effort terms and normalized effort."
        ),
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


def plot_proxy_category_support_matrix(
    category_rows: Sequence[Mapping[str, Any]],
    support_rows: Sequence[Mapping[str, Any]],
    output_path: Path | str,
) -> Path:
    """Visualize category and proxy-level support."""

    plt = pyplot()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered_categories = sorted(
        category_rows,
        key=lambda row: category_sort_key(str(row.get("proxy_category", ""))),
    )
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
        constrained_layout=True,
    )
    x_positions = list(range(len(ordered_categories)))
    bottoms = [0.0 for _ in ordered_categories]
    for column, label, color in support_specs:
        values = [_parse_float(row.get(column)) or 0.0 for row in ordered_categories]
        axes[0].bar(x_positions, values, bottom=bottoms, label=label, color=color)
        bottoms = [bottom + value for bottom, value in zip(bottoms, values)]
    axes[0].set_xticks(x_positions)
    axes[0].set_xticklabels(
        [
            CATEGORY_LABELS.get(str(row.get("proxy_category")), str(row.get("proxy_category")))
            for row in ordered_categories
        ],
        rotation=15,
        ha="right",
    )
    axes[0].set_ylabel("Proxy count")
    axes[0].set_title("Category support counts")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    proxy_rows = sorted(
        support_rows,
        key=lambda row: (
            category_sort_key(str(row.get("category", ""))),
            str(row.get("proxy_name", "")),
        ),
    )
    y_positions = list(range(len(proxy_rows)))
    ratios = [_parse_float(row.get("support_ratio")) or 0.0 for row in proxy_rows]
    colors = [
        SUPPORT_COLORS.get(str(row.get("final_support_level", "")), "#8a8a8a")
        for row in proxy_rows
    ]
    axes[1].barh(y_positions, ratios, color=colors)
    axes[1].set_yticks(y_positions)
    axes[1].set_yticklabels(
        [
            PROXY_LABELS.get(str(row.get("proxy_name", "")), str(row.get("proxy_name", "")))
            for row in proxy_rows
        ],
        fontsize=8,
    )
    axes[1].set_xlim(0, 1.05)
    axes[1].set_xlabel("Support ratio")
    axes[1].set_title("Proxy-level support matrix")
    axes[1].grid(axis="x", alpha=0.25)
    for y_pos, row in zip(y_positions, proxy_rows):
        axes[1].text(
            1.02,
            y_pos,
            str(row.get("final_support_level", "")).replace("_", " "),
            va="center",
            fontsize=8,
        )
    fig.suptitle("Physical proxy support is category-dependent")
    fig.text(
        0.60,
        0.01,
        "Peak current/apparent-power rows are caveats, not positive safety evidence.",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


def plot_regime_direct_delta_heatmaps(
    rows: Sequence[Mapping[str, Any]],
    output_path: Path | str,
) -> Path:
    """Plot direct endpoint delta heatmaps by SCR and disturbance."""

    plt = pyplot()
    import numpy as np

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    filtered = [
        row
        for row in rows
        if float_equals(_parse_float(row.get("gamma")), 2.0)
        and float_equals(_parse_float(row.get("baseline_gamma")), 1.0)
    ]
    scr_values = sorted(
        {
            value
            for value in (_parse_float(row.get("SCR")) for row in filtered)
            if value is not None
        }
    )
    dmag_values = sorted(
        {
            value
            for value in (_parse_float(row.get("disturbance_mag")) for row in filtered)
            if value is not None
        }
    )
    metrics = (
        ("delta_selected_D", "Delta selected D"),
        ("delta_normalized_control_effort", "Delta normalized effort"),
        ("delta_rocof_abs_max", "Delta RoCoF abs max"),
        ("delta_nadir_deviation", "Delta nadir deviation"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.0), constrained_layout=True)
    for ax, (metric, title) in zip(axes.ravel(), metrics):
        matrix = np.full((len(scr_values), len(dmag_values)), np.nan)
        for i, scr in enumerate(scr_values):
            for j, dmag in enumerate(dmag_values):
                values = [
                    value
                    for value in (
                        _parse_float(row.get(metric))
                        for row in filtered
                        if float_equals(_parse_float(row.get("SCR")), scr)
                        and float_equals(_parse_float(row.get("disturbance_mag")), dmag)
                    )
                    if value is not None
                ]
                if values:
                    matrix[i, j] = _mean(values)
        finite = [float(value) for value in matrix.ravel() if math.isfinite(float(value))]
        limit = max(abs(value) for value in finite) if finite else 1.0
        if limit == 0.0:
            limit = 1.0
        image = ax.imshow(matrix, cmap="coolwarm", vmin=-limit, vmax=limit, aspect="auto")
        ax.set_title(title)
        ax.set_xticks(range(len(dmag_values)))
        ax.set_xticklabels([f"{value:g}" for value in dmag_values])
        ax.set_yticks(range(len(scr_values)))
        ax.set_yticklabels([f"{value:g}" for value in scr_values])
        ax.set_xlabel("disturbance magnitude")
        ax.set_ylabel("SCR")
        fig.colorbar(image, ax=ax, shrink=0.82)
        for i in range(len(scr_values)):
            for j in range(len(dmag_values)):
                value = matrix[i, j]
                if math.isfinite(float(value)):
                    ax.text(j, i, f"{float(value):.3g}", ha="center", va="center", fontsize=8)
    fig.suptitle("Direct endpoint deltas by SCR and disturbance (gamma=2 minus gamma=1)")
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


def plot_selected_action_transition_heatmap(
    rows: Sequence[Mapping[str, Any]],
    output_path: Path | str,
) -> Path:
    """Plot selected damping transition heatmaps by selector."""

    plt = pyplot()
    import numpy as np

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    selectors = sorted({str(row.get("selector_type")) for row in rows}, key=selector_sort_key)
    fig, axes = plt.subplots(len(selectors), 1, figsize=(9.5, 9.2), constrained_layout=True)
    if len(selectors) == 1:
        axes = [axes]
    for ax, selector in zip(axes, selectors):
        subset = [
            row for row in rows if str(row.get("selector_type")) == selector
        ]
        subset.sort(
            key=lambda row: (
                _parse_float(row.get("SCR")) or 0.0,
                _parse_float(row.get("disturbance_mag")) or 0.0,
            )
        )
        gamma_sequence = parse_pipe_floats(subset[0].get("gamma_sequence")) if subset else []
        matrix = np.full((len(subset), len(gamma_sequence)), np.nan)
        changed_matrix: list[list[bool]] = []
        labels: list[str] = []
        for i, row in enumerate(subset):
            selected_d = parse_pipe_floats(row.get("selected_D_by_gamma"))
            changed = parse_pipe_bools(row.get("action_changed_vs_gamma_1_by_gamma"))
            changed_matrix.append(changed)
            labels.append(
                f"SCR {(_parse_float(row.get('SCR')) or 0.0):g}, d {(_parse_float(row.get('disturbance_mag')) or 0.0):g}"
            )
            for j, value in enumerate(selected_d[: len(gamma_sequence)]):
                matrix[i, j] = value
        image = ax.imshow(matrix, cmap="viridis_r", aspect="auto")
        ax.set_title(SELECTOR_LABELS.get(selector, selector))
        ax.set_xticks(range(len(gamma_sequence)))
        ax.set_xticklabels([f"{value:g}" for value in gamma_sequence])
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel("gamma")
        ax.set_ylabel("scenario")
        for i, changed in enumerate(changed_matrix):
            for j, flag in enumerate(changed[: len(gamma_sequence)]):
                if flag:
                    ax.text(j, i, "x", ha="center", va="center", fontsize=8, color="white")
        fig.colorbar(image, ax=ax, shrink=0.80, label="selected D")
    fig.suptitle("Scenario-level selected damping transitions")
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


def plot_representative_frequency_response_if_available(
    rows: Sequence[Mapping[str, Any]],
    output_path: Path | str,
    *,
    project_root: Path,
) -> FigureRecord:
    """Plot a representative frequency response if raw JSON matching is robust."""

    source_csvs = ("gamma_tradeoff_evaluated_results.csv",)
    required_columns = REQUIRED_INPUT_COLUMNS["gamma_tradeoff_evaluated_results.csv"]
    try:
        pair = find_representative_waveform_pair(rows, project_root=project_root)
    except ValueError as exc:
        return _record_omitted(
            filename="app_fig_representative_gamma_selected_frequency_response.png",
            placement="appendix",
            source_csvs=source_csvs,
            required_columns=required_columns,
            claim_type="diagnostic example",
            claim_supported="Representative waveform only when raw JSON is robust.",
            caveat="Omitted if raw JSON matching is ambiguous or unavailable.",
            caption="Representative gamma-selected frequency response.",
            omitted_reason=str(exc),
        )

    plt = pyplot()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    annotation_lines: list[str] = []
    for label, trace, row in (
        ("gamma=1", pair["baseline_trace"], pair["baseline_row"]),
        ("gamma=2", pair["endpoint_trace"], pair["endpoint_row"]),
    ):
        freq_dev = [value - 50.0 for value in trace["freq"]]
        ax.plot(
            trace["t"],
            freq_dev,
            linewidth=2.0,
            label=f"{label}, J={row['selected_J']}, D={row['selected_D']}",
        )
        annotation_lines.append(
            (
                f"{label}: J={row['selected_J']}, D={row['selected_D']}, "
                f"RoCoF={format_float_for_note(row.get('rocof_abs_max'))}, "
                f"nadir dev={format_float_for_note(row.get('nadir_deviation'))}"
            )
        )
    ax.set_xlabel("time")
    ax.set_ylabel("Frequency deviation Δf (Hz)")
    ax.set_title(
        "Representative frequency-deviation trace: selected action changes with gamma"
    )
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    ax.text(
        0.01,
        -0.18,
        (
            f"Scenario: {pair['selector_type']}, SCR={pair['SCR']}, "
            f"disturbance={pair['disturbance_mag']}. Representative only."
        ),
        transform=ax.transAxes,
        fontsize=8.5,
        color="#444444",
    )
    ax.text(
        0.01,
        0.02,
        "\n".join(annotation_lines),
        transform=ax.transAxes,
        fontsize=8.2,
        color="#222222",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.82, "edgecolor": "#cccccc"},
    )
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return _record_generated(
        filename="app_fig_representative_gamma_selected_frequency_response.png",
        placement="appendix",
        output_path=path,
        source_csvs=source_csvs,
        required_columns=required_columns,
        claim_type="diagnostic example",
        claim_supported=(
            "For one deterministic representative scenario, the frequency trace "
            "changes with the selected J/D action."
        ),
        caveat="Representative trace only; aggregate evidence comes from direct deltas.",
        caption=(
            "Representative frequency-deviation response for gamma=1 and gamma=2 "
            "selected actions, annotated with selected J/D, RoCoF, and nadir deviation."
        ),
    )


def plot_surrogate_relationship_consistency(
    rows: Sequence[Mapping[str, Any]],
    output_path: Path | str,
) -> Path:
    """Plot offline surrogate relationship consistency."""

    plt = pyplot()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if not _truthy(row.get("data_available")):
            continue
        model = str(row.get("model_config_id", "")).strip()
        if not model:
            continue
        grouped[model]["tradeoff"].append(_truthy(row.get("tradeoff_direction_preserved")))
        grouped[model]["proxy"].append(_truthy(row.get("proxy_support_preserved")))
    models = sorted(grouped, key=model_sort_key)
    x_positions = list(range(len(models)))
    tradeoff_rates = [
        true_rate(grouped[model]["tradeoff"]) for model in models
    ]
    proxy_rates = [true_rate(grouped[model]["proxy"]) for model in models]
    fig, ax = plt.subplots(figsize=(10.2, 5.0), constrained_layout=True)
    width = 0.36
    ax.bar([x - width / 2 for x in x_positions], tradeoff_rates, width=width, label="trade-off")
    ax.bar([x + width / 2 for x in x_positions], proxy_rates, width=width, label="proxy support")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x_positions)
    ax.set_xticklabels([MODEL_LABELS.get(model, model) for model in models], rotation=25, ha="right")
    ax.set_ylabel("Preserved-rate diagnostic")
    ax.set_title("Offline surrogate relationship consistency")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    ax.text(
        0.0,
        -0.24,
        "Offline robustness diagnostic only; not online AI control or deployment validation.",
        transform=ax.transAxes,
        fontsize=8.5,
        color="#444444",
    )
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


def plot_proxy_slopes_by_proxy(
    slope_rows: Sequence[Mapping[str, Any]],
    support_rows: Sequence[Mapping[str, Any]],
    output_path: Path | str,
) -> Path:
    """Plot proxy endpoint deltas by proxy."""

    plt = pyplot()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    support_by_proxy = {
        str(row.get("proxy_name", "")): str(row.get("final_support_level", ""))
        for row in support_rows
    }
    category_by_proxy: dict[str, str] = {}
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in slope_rows:
        proxy = str(row.get("proxy_name", "")).strip()
        value = _parse_float(row.get("endpoint_delta_vs_gamma_1"))
        if proxy and value is not None:
            grouped[proxy].append(value)
            category_by_proxy[proxy] = str(row.get("proxy_category", ""))
    proxies = sorted(
        grouped,
        key=lambda proxy: (category_sort_key(category_by_proxy.get(proxy, "")), proxy),
    )
    y_positions = list(range(len(proxies)))
    means = [_mean(grouped[proxy]) for proxy in proxies]
    colors = [
        SUPPORT_COLORS.get(support_by_proxy.get(proxy, ""), "#8a8a8a")
        for proxy in proxies
    ]
    fig, ax = plt.subplots(figsize=(9.8, 5.8), constrained_layout=True)
    ax.barh(y_positions, means, color=colors)
    ax.axvline(0.0, color="#333333", linewidth=0.8)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([PROXY_LABELS.get(proxy, proxy) for proxy in proxies], fontsize=8)
    ax.set_xlabel("Mean endpoint delta vs gamma=1")
    ax.set_title("Proxy slopes by proxy")
    ax.grid(axis="x", alpha=0.25)
    ax.text(
        0.0,
        -0.15,
        "Negative deltas support the claim only for RMS/energy-type proxies.",
        transform=ax.transAxes,
        fontsize=8.5,
        color="#444444",
    )
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


def plot_dynamic_only_slope_summary(
    rows: Sequence[Mapping[str, Any]],
    output_path: Path | str,
) -> Path:
    """Plot dynamic-only slope direction counts by selector."""

    plt = pyplot()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    aggregate_rows = [row for row in rows if str(row.get("row_type")) == "selector_aggregate"]
    aggregate_rows.sort(key=lambda row: selector_sort_key(str(row.get("selector_type", ""))))
    selectors = [str(row.get("selector_type", "")) for row in aggregate_rows]
    labels = [SELECTOR_LABELS.get(selector, selector) for selector in selectors]
    count_specs = (
        (
            "dynamic-only score",
            "dynamic_only_positive_slope_count",
            "dynamic_only_negative_slope_count",
            "dynamic_only_flat_slope_count",
        ),
        (
            "frequency-only score",
            "frequency_only_positive_slope_count",
            "frequency_only_negative_slope_count",
            "frequency_only_flat_slope_count",
        ),
    )
    colors = ("#b64f4f", "#2f6b4f", "#8a8a8a")
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8), constrained_layout=True)
    for ax, (title, pos_col, neg_col, flat_col) in zip(axes, count_specs):
        x_positions = list(range(len(aggregate_rows)))
        bottoms = [0.0 for _ in aggregate_rows]
        for column, label, color in (
            (pos_col, "positive (worse)", colors[0]),
            (neg_col, "negative", colors[1]),
            (flat_col, "flat", colors[2]),
        ):
            values = [_parse_float(row.get(column)) or 0.0 for row in aggregate_rows]
            ax.bar(x_positions, values, bottom=bottoms, label=label, color=color)
            bottoms = [bottom + value for bottom, value in zip(bottoms, values)]
        ax.set_xticks(x_positions)
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel("Scenario count")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Dynamic-only slope directions over sampled gamma grid")
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


def plot_threshold_knee_diagnostic(
    rows: Sequence[Mapping[str, Any]],
    output_path: Path | str,
) -> Path:
    """Plot non-physical threshold/knee diagnostics."""

    plt = pyplot()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metric_priority = (
        "selected_D",
        "normalized_control_effort",
        "rocof_abs_max",
        "nadir_deviation",
        "rms_post_disturbance_current_proxy",
        "rms_post_disturbance_apparent_power_proxy",
        "post_disturbance_effort_energy_proxy",
    )
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        metric = str(row.get("metric", ""))
        if metric in metric_priority:
            grouped[metric].append(row)
    metrics = [metric for metric in metric_priority if metric in grouped]
    rates = [
        sum(_truthy(row.get("threshold_like")) for row in grouped[metric]) / len(grouped[metric])
        for metric in metrics
    ]
    intervals = [
        Counter(str(row.get("largest_change_interval", "")) for row in grouped[metric]).most_common(1)[0][0]
        for metric in metrics
    ]
    fig, ax = plt.subplots(figsize=(9.8, 5.8), constrained_layout=True)
    y_positions = list(range(len(metrics)))
    ax.barh(y_positions, rates, color="#5b6f9f")
    ax.set_yticks(y_positions)
    ax.set_yticklabels([metric_label(metric) for metric in metrics], fontsize=8)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Threshold-like diagnostic rate")
    ax.set_title("Non-physical threshold/knee diagnostics")
    ax.grid(axis="x", alpha=0.25)
    for y_pos, rate, interval in zip(y_positions, rates, intervals):
        ax.text(
            min(rate + 0.02, 1.02),
            y_pos,
            f"{rate:.0%}; {interval}",
            va="center",
            fontsize=8,
        )
    ax.text(
        0.0,
        -0.16,
        "Labels follow a fixed diagnostic rule and are not physical gamma thresholds.",
        transform=ax.transAxes,
        fontsize=8.5,
        color="#444444",
    )
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return path


def find_representative_waveform_pair(
    rows: Sequence[Mapping[str, Any]],
    *,
    project_root: Path,
) -> dict[str, Any]:
    """Find a deterministic gamma=1/gamma=2 waveform pair with robust JSON."""

    grouped: dict[tuple[str, float, float], dict[float, list[Mapping[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        if str(row.get("status", "")).strip().lower() != "success":
            continue
        selector = str(row.get("selector_type", "")).strip()
        scr = _parse_float(row.get("SCR"))
        dmag = _parse_float(row.get("disturbance_mag"))
        gamma = _parse_float(row.get("gamma"))
        if selector and scr is not None and dmag is not None and gamma is not None:
            grouped[(selector, scr, dmag)][gamma].append(row)

    last_error = ""
    for selector, scr, dmag in sorted(grouped, key=lambda key: (selector_sort_key(key[0]), key[1], key[2])):
        gamma_rows = grouped[(selector, scr, dmag)]
        baseline_rows = gamma_rows.get(1.0, [])
        endpoint_rows = gamma_rows.get(2.0, [])
        if len(baseline_rows) != 1 or len(endpoint_rows) != 1:
            continue
        baseline = baseline_rows[0]
        endpoint = endpoint_rows[0]
        if not selected_action_differs(baseline, endpoint):
            continue
        try:
            baseline_trace = load_frequency_trace(baseline, project_root=project_root)
            endpoint_trace = load_frequency_trace(endpoint, project_root=project_root)
        except ValueError as exc:
            last_error = str(exc)
            continue
        if len(baseline_trace["t"]) != len(baseline_trace["freq"]):
            continue
        if len(endpoint_trace["t"]) != len(endpoint_trace["freq"]):
            continue
        return {
            "selector_type": selector,
            "SCR": scr,
            "disturbance_mag": dmag,
            "baseline_row": baseline,
            "endpoint_row": endpoint,
            "baseline_trace": baseline_trace,
            "endpoint_trace": endpoint_trace,
        }
    reason = "No unambiguous gamma=1/gamma=2 raw JSON pair with changed action was found."
    if last_error:
        reason += f" Last trace check failure: {last_error}"
    raise ValueError(reason)


def load_frequency_trace(
    row: Mapping[str, Any],
    *,
    project_root: Path,
) -> dict[str, list[float]]:
    """Load `t` and canonical `freq` from a row's raw JSON path."""

    raw_path = resolve_row_raw_json_path(row, project_root=project_root)
    if not raw_path.exists():
        raise ValueError(f"Raw JSON path does not exist: {raw_path}")
    with raw_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    t_values = parse_numeric_sequence(payload.get("t"))
    signals = payload.get("signals")
    if not isinstance(signals, Mapping):
        raise ValueError(f"Raw JSON missing signals object: {raw_path}")
    freq_values = parse_numeric_sequence(signals.get("freq"))
    if not t_values or not freq_values or len(t_values) != len(freq_values):
        raise ValueError(f"Raw JSON has invalid t/freq arrays: {raw_path}")
    verify_json_metrics_match_row(payload, row, raw_path)
    return {"t": t_values, "freq": freq_values}


def resolve_row_raw_json_path(row: Mapping[str, Any], *, project_root: Path) -> Path:
    """Resolve waveform path, preferring the explicit waveform-access column."""

    path_value = row.get("raw_json_path_for_waveform") or row.get("raw_json_path")
    return resolve_raw_json_path(path_value, project_root=project_root)


def resolve_raw_json_path(raw_path_value: Any, *, project_root: Path) -> Path:
    """Normalize raw_json_path values, including Windows-style backslashes."""

    raw_path = Path(str(raw_path_value).replace("\\", "/"))
    if not raw_path.is_absolute():
        raw_path = project_root / raw_path
    return raw_path


def verify_json_metrics_match_row(
    payload: Mapping[str, Any],
    row: Mapping[str, Any],
    raw_path: Path,
    *,
    tolerance: float = 1e-6,
) -> None:
    """Verify JSON metrics match the selected CSV row where metrics are present."""

    metrics = payload.get("metrics")
    if not isinstance(metrics, Mapping):
        return
    checks = (
        ("rocof_abs_max", "rocof_abs_max"),
        ("nadir", "nadir"),
    )
    for csv_column, json_metric in checks:
        csv_value = _parse_float(row.get(csv_column))
        json_value = _parse_float(metrics.get(json_metric))
        if csv_value is None or json_value is None:
            continue
        if abs(csv_value - json_value) > tolerance:
            raise ValueError(
                f"Raw JSON metric {json_metric} in {raw_path} does not match "
                f"CSV {csv_column}: {json_value} vs {csv_value}"
            )
    csv_nadir_deviation = _parse_float(row.get("nadir_deviation"))
    json_nadir_deviation = _parse_float(metrics.get("nadir_deviation"))
    if json_nadir_deviation is None:
        json_nadir = _parse_float(metrics.get("nadir"))
        if json_nadir is not None:
            json_nadir_deviation = abs(50.0 - json_nadir)
    if (
        csv_nadir_deviation is not None
        and json_nadir_deviation is not None
        and abs(csv_nadir_deviation - json_nadir_deviation) > tolerance
    ):
        raise ValueError(
            f"Raw JSON nadir deviation in {raw_path} does not match CSV: "
            f"{json_nadir_deviation} vs {csv_nadir_deviation}"
        )


def selected_action_differs(
    baseline: Mapping[str, Any],
    endpoint: Mapping[str, Any],
) -> bool:
    """Return whether selected J/D action differs between two rows."""

    for column in ("selected_J", "selected_D"):
        left = _parse_float(baseline.get(column))
        right = _parse_float(endpoint.get(column))
        if left is not None and right is not None and not float_equals(left, right):
            return True
    return str(baseline.get("selected_action_tuple", "")).strip() != str(
        endpoint.get("selected_action_tuple", "")
    ).strip()


def build_range_index(
    rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, float, str], list[float]]:
    """Index evaluated rows by selector, gamma, and metric."""

    metrics = (
        "selected_D",
        "normalized_control_effort",
        "dynamic_only_score",
        "frequency_only_score",
        "rocof_abs_max",
        "nadir_deviation",
    )
    index: dict[tuple[str, float, str], list[float]] = defaultdict(list)
    for row in rows:
        if str(row.get("status", "")).strip().lower() not in {"", "success"}:
            continue
        selector = str(row.get("selector_type", "")).strip()
        gamma = _parse_float(row.get("gamma"))
        if not selector or gamma is None:
            continue
        for metric in metrics:
            value = _parse_float(row.get(metric))
            if value is not None:
                index[(selector, gamma, metric)].append(value)
    return index


def write_manifest_csv(
    path: Path | str,
    records: Sequence[FigureRecord],
    *,
    project_root: Path,
) -> Path:
    """Write the figure manifest."""

    manifest_path = Path(path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        "filename",
        "placement",
        "status",
        "output_path",
        "source_csvs",
        "claim_type",
        "claim_supported",
        "caveat",
        "omitted_reason",
    )
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "filename": record.filename,
                    "placement": record.placement,
                    "status": record.status,
                    "output_path": format_project_path(record.output_path, project_root=project_root)
                    if record.output_path is not None
                    else "",
                    "source_csvs": ";".join(record.source_csvs),
                    "claim_type": record.claim_type,
                    "claim_supported": record.claim_supported,
                    "caveat": record.caveat,
                    "omitted_reason": record.omitted_reason,
                }
            )
    return manifest_path


def render_figure_data_audit(
    records: Sequence[FigureRecord],
    evidence_dir: Path,
    *,
    project_root: Path,
) -> str:
    """Render figure data audit markdown."""

    lines = [
        "# Final Gamma Figure Data Audit",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        f"Canonical evidence directory: `{format_project_path(evidence_dir, project_root=project_root)}`",
        "",
        "No MATLAB/Simulink runs are performed. Input CSV files are read-only.",
        "",
        "The dynamic-only main figure uses `gamma_dynamic_only_summary_by_selector_gamma.csv` for trend lines and does not use `performance_score` as a dynamic-only metric.",
        "",
        (
            "`gamma_tradeoff_evaluated_results.csv` preserves the original "
            "`raw_json_path`; `raw_json_path_for_waveform` is a separate "
            "project-relative trace-access column for the representative "
            "waveform figure. Numerical metrics and selected-action values "
            "are not changed by figure generation."
        ),
        "",
    ]
    for record in records:
        lines.extend(
            [
                f"## `{record.filename}`",
                "",
                f"- Placement: {record.placement}",
                f"- Status: {record.status}",
                f"- Source CSVs: {format_sources(record.source_csvs)}",
                f"- Required columns: {format_columns(record.required_columns)}",
                f"- Filters used: {record.filters_used}",
                f"- Derived calculations: {record.derived_calculations}",
                f"- Panel definitions: {record.panel_definitions}",
                f"- Direction interpretation: {record.direction_interpretation}",
                f"- Claim type: {record.claim_type}",
                f"- Supported claim: {record.claim_supported}",
                f"- Must not be used to claim: {record.must_not_claim}",
                f"- Caveat: {record.caveat}",
            ]
        )
        if record.omitted_reason:
            lines.append(f"- Omitted reason: {record.omitted_reason}")
        lines.append("")
    return "\n".join(lines)


def render_caption_notes(records: Sequence[FigureRecord]) -> str:
    """Render caption notes markdown."""

    lines = [
        "# Final Gamma Figure Caption Notes",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "Captions must keep gamma as a proxy-safety/conservativeness factor in offline selection, not as plant physics.",
        "",
    ]
    for record in records:
        lines.extend(
            [
                f"## `{record.filename}`",
                "",
                f"- Caption: {record.caption}",
                f"- Required caveat: {record.caveat}",
                "- Avoid: hardware safety, grid-code safety, online AI safety, advanced AI control, or physical gamma thresholds.",
                "",
            ]
        )
    return "\n".join(lines)


def read_csv_rows(path: Path | str) -> tuple[list[dict[str, str]], list[str]]:
    """Read CSV rows and fieldnames."""

    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Required CSV does not exist: {csv_path}")
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")
        return list(reader), list(reader.fieldnames)


def require_columns(path: Path, fieldnames: Sequence[str], required: Sequence[str]) -> None:
    """Raise a clear error if required columns are missing."""

    missing = [column for column in required if column not in fieldnames]
    if missing:
        raise ValueError(
            f"CSV {path} missing required columns: {', '.join(missing)}"
        )


def write_text(path: Path | str, content: str) -> Path:
    """Write UTF-8 text."""

    text_path = Path(path)
    text_path.parent.mkdir(parents=True, exist_ok=True)
    text_path.write_text(content, encoding="utf-8")
    return text_path


def parse_numeric_sequence(value: Any) -> list[float]:
    """Parse a JSON array-like object into finite floats."""

    if not isinstance(value, list):
        return []
    output: list[float] = []
    for item in value:
        number = _parse_float(item)
        if number is None:
            return []
        output.append(number)
    return output


def parse_pipe_floats(value: Any) -> list[float]:
    """Parse pipe-separated floats."""

    output: list[float] = []
    for item in str(value or "").split("|"):
        number = _parse_float(item)
        if number is not None:
            output.append(number)
    return output


def parse_pipe_bools(value: Any) -> list[bool]:
    """Parse pipe-separated booleans."""

    return [_truthy(item) for item in str(value or "").split("|") if str(item).strip()]


def _record_generated(
    *,
    filename: str,
    placement: str,
    output_path: Path,
    source_csvs: tuple[str, ...],
    required_columns: tuple[str, ...],
    claim_type: str,
    claim_supported: str,
    caveat: str,
    caption: str,
) -> FigureRecord:
    details = figure_audit_details(filename)
    return FigureRecord(
        filename=filename,
        placement=placement,
        status="generated",
        output_path=output_path,
        source_csvs=source_csvs,
        required_columns=required_columns,
        claim_type=claim_type,
        claim_supported=claim_supported,
        caveat=caveat,
        caption=caption,
        filters_used=details["filters_used"],
        derived_calculations=details["derived_calculations"],
        panel_definitions=details["panel_definitions"],
        direction_interpretation=details["direction_interpretation"],
        must_not_claim=details["must_not_claim"],
    )


def _record_omitted(
    *,
    filename: str,
    placement: str,
    source_csvs: tuple[str, ...],
    required_columns: tuple[str, ...],
    claim_type: str,
    claim_supported: str,
    caveat: str,
    caption: str,
    omitted_reason: str,
) -> FigureRecord:
    details = figure_audit_details(filename)
    return FigureRecord(
        filename=filename,
        placement=placement,
        status="omitted",
        output_path=None,
        source_csvs=source_csvs,
        required_columns=required_columns,
        claim_type=claim_type,
        claim_supported=claim_supported,
        caveat=caveat,
        caption=caption,
        omitted_reason=omitted_reason,
        filters_used=details["filters_used"],
        derived_calculations=details["derived_calculations"],
        panel_definitions=details["panel_definitions"],
        direction_interpretation=details["direction_interpretation"],
        must_not_claim=details["must_not_claim"],
    )


def figure_audit_details(filename: str) -> dict[str, str]:
    """Return audit details for a figure filename."""

    default = {
        "filters_used": "Not specified.",
        "derived_calculations": "Not specified.",
        "panel_definitions": "Not specified.",
        "direction_interpretation": "Not specified.",
        "must_not_claim": "Do not overstate beyond the bounded offline reduced-order evidence.",
    }
    return {**default, **FIGURE_AUDIT_DETAILS.get(filename, {})}


def pyplot() -> Any:
    """Load matplotlib in deterministic non-interactive mode."""

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "semibold",
            "font.size": 10,
            "figure.dpi": 100,
            "savefig.dpi": 240,
        }
    )
    return plt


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


def float_equals(left: float | None, right: float, *, tolerance: float = 1e-9) -> bool:
    return left is not None and abs(left - right) <= tolerance


def _mean(values: Iterable[float]) -> float:
    items = [float(value) for value in values]
    if not items:
        raise ValueError("Cannot compute mean of an empty sequence.")
    return sum(items) / len(items)


def true_rate(values: Sequence[bool]) -> float:
    if not values:
        return 0.0
    return sum(1 for value in values if value) / len(values)


def selector_sort_key(selector: str) -> tuple[int, str]:
    order = {
        "gamma_risk_effort_linear": 0,
        "gamma_effort_budget": 1,
        "gamma_pareto_preference": 2,
    }
    return (order.get(selector, 99), selector)


def category_sort_key(category: str) -> tuple[int, str]:
    order = {
        "absolute_magnitude_proxies": 0,
        "incremental_transient_proxies": 1,
        "cumulative_energy_proxies": 2,
    }
    return (order.get(category, 99), category)


def model_sort_key(model: str) -> tuple[int, str]:
    order = {
        "random_forest__base_features": 0,
        "knn_baseline__base_features": 1,
        "knn__base_features": 1,
        "extra_trees__base_features": 2,
        "random_forest__base_plus_effort_features": 3,
        "extra_trees__base_plus_effort_features": 4,
    }
    return (order.get(model, 99), model)


def metric_label(metric: str) -> str:
    labels = {
        "selected_D": "selected D",
        "normalized_control_effort": "normalized effort",
        "rocof_abs_max": "RoCoF",
        "nadir_deviation": "nadir deviation",
        "rms_post_disturbance_current_proxy": "RMS current",
        "rms_post_disturbance_apparent_power_proxy": "RMS apparent power",
        "post_disturbance_effort_energy_proxy": "energy proxy",
    }
    return labels.get(metric, metric.replace("_", " "))


def format_sources(source_csvs: Sequence[str]) -> str:
    if not source_csvs:
        return "conceptual; no CSV source"
    return ", ".join(f"`{source}`" for source in source_csvs)


def format_columns(columns: Sequence[str]) -> str:
    if not columns:
        return "not applicable"
    unique = list(dict.fromkeys(columns))
    return ", ".join(f"`{column}`" for column in unique)


def format_project_path(path: Path | str | None, *, project_root: Path) -> str:
    """Format a path relative to the project root when possible."""

    if path is None:
        return ""
    path_obj = Path(path)
    try:
        return str(path_obj.resolve().relative_to(project_root.resolve())).replace("\\", "/")
    except ValueError:
        return str(path_obj)


def format_float_for_note(value: Any) -> str:
    """Format numeric annotation values without hard-coding result values."""

    number = _parse_float(value)
    if number is None:
        return "n/a"
    return f"{number:.4g}"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate final gamma paper figures from canonical CSV evidence."
    )
    parser.add_argument(
        "--gamma-evidence-dir",
        type=Path,
        default=DEFAULT_GAMMA_EVIDENCE_DIR,
        help="Canonical gamma evidence CSV directory.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
        help="Output directory for final gamma figures and audit files.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = GammaPaperFigureConfig(
        gamma_evidence_dir=args.gamma_evidence_dir,
        figures_dir=args.figures_dir,
    )
    try:
        result = run_gamma_paper_figure_generation(config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Final gamma paper figure generation failed: {exc}", file=sys.stderr)
        return 1

    print(f"Figures directory: {args.figures_dir}")
    for record in result.figure_records:
        if record.status == "generated":
            print(f"Figure: {record.output_path} | sources: {', '.join(record.source_csvs) or 'conceptual'}")
        else:
            print(f"Omitted: {record.filename} | reason: {record.omitted_reason}")
    print(f"Figure manifest: {result.manifest_csv}")
    print(f"Figure data audit: {result.figure_data_audit_md}")
    print(f"Figure caption notes: {result.figure_caption_notes_md}")
    print("MATLAB/Simulink simulations run: 0")
    return 0


__all__ = [
    "ALL_INPUT_FILENAMES",
    "APPENDIX_FIGURE_FILENAMES",
    "DEFAULT_FIGURES_DIR",
    "DEFAULT_GAMMA_EVIDENCE_DIR",
    "DYNAMIC_ONLY_MAIN_PANEL_SPECS",
    "GammaPaperFigureConfig",
    "GammaPaperFigureResult",
    "MAIN_FIGURE_FILENAMES",
    "REQUIRED_INPUT_COLUMNS",
    "find_representative_waveform_pair",
    "load_input_tables",
    "resolve_raw_json_path",
    "run_gamma_paper_figure_generation",
]


if __name__ == "__main__":
    raise SystemExit(main())
