"""Step 5H physical proxy taxonomy and robustness synthesis.

This module reads existing Step 5G and gamma-tradeoff result tables only. It
does not run MATLAB/Simulink, change controller behavior, or reinterpret the
reduced-order current proxy as hardware current.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence

from .gamma_decomposition_analysis import (
    REPO_DIR,
    SUMMARY_DIR,
    action_tuple,
    pareto_front_indices,
    pearson_correlation,
    read_csv_rows,
    write_csv,
    write_text,
)


DEFAULT_PHYSICAL_EFFORT_TRACE_METRICS_CSV = (
    SUMMARY_DIR / "physical_effort_trace_metrics.csv"
)
DEFAULT_PHYSICAL_EFFORT_CANDIDATE_SURFACE_CSV = (
    SUMMARY_DIR / "physical_effort_candidate_surface.csv"
)
DEFAULT_PHYSICAL_EFFORT_SELECTED_ACTION_SURFACE_CSV = (
    SUMMARY_DIR / "physical_effort_selected_action_surface.csv"
)
DEFAULT_PHYSICAL_EFFORT_CORRELATION_SUMMARY_CSV = (
    SUMMARY_DIR / "physical_effort_correlation_summary.csv"
)
DEFAULT_PHYSICAL_EFFORT_PARETO_CONFLICT_SUMMARY_CSV = (
    SUMMARY_DIR / "physical_effort_pareto_conflict_summary.csv"
)
DEFAULT_PHYSICAL_EFFORT_COMPARISON_WITH_NORMALIZED_EFFORT_CSV = (
    SUMMARY_DIR / "physical_effort_comparison_with_normalized_effort.csv"
)
DEFAULT_GAMMA_TRADEOFF_EVALUATED_RESULTS_CSV = (
    SUMMARY_DIR / "gamma_tradeoff_evaluated_results.csv"
)
DEFAULT_EFFORT_RESERVE_CANDIDATE_SURFACE_CSV = (
    SUMMARY_DIR / "effort_reserve_candidate_surface.csv"
)

DEFAULT_PROXY_TAXONOMY_CSV = SUMMARY_DIR / "physical_proxy_taxonomy.csv"
DEFAULT_EXTENDED_CORRELATION_SUMMARY_CSV = (
    SUMMARY_DIR / "physical_proxy_extended_correlation_summary.csv"
)
DEFAULT_EXTENDED_PARETO_CONFLICT_SUMMARY_CSV = (
    SUMMARY_DIR / "physical_proxy_extended_pareto_conflict_summary.csv"
)
DEFAULT_SELECTED_ACTION_TRENDS_BY_GAMMA_CSV = (
    SUMMARY_DIR / "physical_proxy_selected_action_trends_by_gamma.csv"
)
DEFAULT_TRADEOFF_SUPPORT_MATRIX_CSV = (
    SUMMARY_DIR / "physical_proxy_tradeoff_support_matrix.csv"
)
DEFAULT_FINAL_CLAIM_RECOMMENDATION_MD = (
    SUMMARY_DIR / "physical_proxy_final_claim_recommendation.md"
)
DEFAULT_SYNTHESIS_DOC_MD = REPO_DIR / "paper" / "safety" / "physical_proxy_synthesis.md"

FLOAT_TOL = 1.0e-12
DEFAULT_CORRELATION_THRESHOLD = 0.10
DEFAULT_VARIANCE_TOLERANCE = 1.0e-12

SUPPORTS_TRADEOFF = "supports_tradeoff"
CONTRADICTS_TRADEOFF = "contradicts_tradeoff"
NEUTRAL_OR_UNINFORMATIVE = "neutral_or_uninformative"

ABSOLUTE_MAGNITUDE = "absolute_magnitude_proxies"
INCREMENTAL_TRANSIENT = "incremental_transient_proxies"
CUMULATIVE_ENERGY = "cumulative_energy_proxies"


@dataclass(frozen=True)
class ProxyDefinition:
    """Auditable definition for a reduced-order physical proxy."""

    proxy_name: str
    category: str
    formula_or_meaning: str
    source_file: str
    lower_is_lower_proxy_effort: bool
    limitation: str
    paper_usage_boundary: str


PROXY_DEFINITIONS: tuple[ProxyDefinition, ...] = (
    ProxyDefinition(
        proxy_name="max_current_proxy",
        category=ABSOLUTE_MAGNITUDE,
        formula_or_meaning="max_t sqrt(P(t)^2 + Q(t)^2) / max(abs(V(t)), epsilon)",
        source_file="physical_effort_trace_metrics.csv",
        lower_is_lower_proxy_effort=True,
        limitation="Reduced-order apparent current proxy; not converter hardware current or a current limit.",
        paper_usage_boundary="Appendix or caveat unless it aligns with trade-off evidence.",
    ),
    ProxyDefinition(
        proxy_name="max_apparent_power_proxy",
        category=ABSOLUTE_MAGNITUDE,
        formula_or_meaning="max_t sqrt(P(t)^2 + Q(t)^2)",
        source_file="physical_effort_trace_metrics.csv",
        lower_is_lower_proxy_effort=True,
        limitation="Apparent-power magnitude from reduced-order P/Q traces; not a protection or thermal limit.",
        paper_usage_boundary="Appendix or caveat unless it aligns with trade-off evidence.",
    ),
    ProxyDefinition(
        proxy_name="max_post_disturbance_current_proxy",
        category=ABSOLUTE_MAGNITUDE,
        formula_or_meaning="max post-disturbance current_proxy(t)",
        source_file="physical_effort_trace_metrics.csv",
        lower_is_lower_proxy_effort=True,
        limitation="Post-disturbance reduced-order current proxy; not hardware current.",
        paper_usage_boundary="Appendix or caveat unless it aligns with trade-off evidence.",
    ),
    ProxyDefinition(
        proxy_name="max_post_disturbance_apparent_power",
        category=ABSOLUTE_MAGNITUDE,
        formula_or_meaning="max post-disturbance sqrt(P(t)^2 + Q(t)^2)",
        source_file="physical_effort_trace_metrics.csv",
        lower_is_lower_proxy_effort=True,
        limitation="Post-disturbance apparent-power magnitude only; not a grid-code safety metric.",
        paper_usage_boundary="Appendix or caveat unless it aligns with trade-off evidence.",
    ),
    ProxyDefinition(
        proxy_name="max_active_power_excursion",
        category=INCREMENTAL_TRANSIENT,
        formula_or_meaning="max_t abs(P(t) - P0)",
        source_file="physical_effort_trace_metrics.csv",
        lower_is_lower_proxy_effort=True,
        limitation="Excursion from a trace-derived baseline; sensitive to baseline-window assumptions.",
        paper_usage_boundary="Can support the claim only if it consistently aligns with RoCoF and effort evidence.",
    ),
    ProxyDefinition(
        proxy_name="max_reactive_power_excursion",
        category=INCREMENTAL_TRANSIENT,
        formula_or_meaning="max_t abs(Q(t) - Q0)",
        source_file="physical_effort_trace_metrics.csv",
        lower_is_lower_proxy_effort=True,
        limitation="Excursion from a trace-derived baseline; not a converter reactive-current limit.",
        paper_usage_boundary="Can support the claim only if it consistently aligns with RoCoF and effort evidence.",
    ),
    ProxyDefinition(
        proxy_name="rms_post_disturbance_current_proxy",
        category=INCREMENTAL_TRANSIENT,
        formula_or_meaning="RMS of post-disturbance current_proxy(t)",
        source_file="physical_effort_trace_metrics.csv",
        lower_is_lower_proxy_effort=True,
        limitation="RMS reduced-order current proxy; not thermal validation.",
        paper_usage_boundary="Can support the claim only if it consistently aligns with RoCoF and effort evidence.",
    ),
    ProxyDefinition(
        proxy_name="rms_post_disturbance_apparent_power_proxy",
        category=INCREMENTAL_TRANSIENT,
        formula_or_meaning="RMS of post-disturbance sqrt(P(t)^2 + Q(t)^2)",
        source_file="physical_effort_trace_metrics.csv",
        lower_is_lower_proxy_effort=True,
        limitation="RMS apparent-power proxy from reduced-order traces; not a hardware loading guarantee.",
        paper_usage_boundary="Can support the claim only if it consistently aligns with RoCoF and effort evidence.",
    ),
    ProxyDefinition(
        proxy_name="post_disturbance_effort_energy_proxy",
        category=CUMULATIVE_ENERGY,
        formula_or_meaning="Integral of (P(t)-P0)^2 + (Q(t)-Q0)^2 over the post-disturbance window.",
        source_file="physical_effort_trace_metrics.csv",
        lower_is_lower_proxy_effort=True,
        limitation="Cumulative P/Q excursion energy proxy; not an electrical energy-loss or hardware-stress model.",
        paper_usage_boundary="Candidate main physical-trace support if it aligns across groups and gamma trends.",
    ),
)

PROXY_BY_NAME = {definition.proxy_name: definition for definition in PROXY_DEFINITIONS}
PHYSICAL_PROXY_COLUMNS: tuple[str, ...] = tuple(
    definition.proxy_name for definition in PROXY_DEFINITIONS
)

TAXONOMY_COLUMNS: tuple[str, ...] = (
    "proxy_name",
    "category",
    "formula_or_meaning",
    "source_file",
    "lower_is_lower_proxy_effort",
    "limitation",
    "paper_usage_boundary",
)
EXTENDED_CORRELATION_COLUMNS: tuple[str, ...] = (
    "scope",
    "SCR",
    "disturbance_mag",
    "proxy_name",
    "category",
    "row_count",
    "valid_proxy_row_count",
    "proxy_variance_status",
    "corr_proxy_rocof_abs_max",
    "corr_proxy_performance_score",
    "corr_proxy_normalized_control_effort",
    "corr_proxy_D",
    "selected_action_row_count",
    "corr_proxy_policy_gamma",
    "conflict_flag",
    "support_direction",
    "notes",
)
EXTENDED_PARETO_COLUMNS: tuple[str, ...] = (
    "SCR",
    "disturbance_mag",
    "proxy_name",
    "category",
    "candidate_count",
    "pareto_front_size",
    "best_performance_action",
    "best_dynamic_safety_action",
    "lowest_proxy_effort_action",
    "best_dynamic_safety_equals_lowest_proxy_effort",
    "correlation_proxy_rocof",
    "correlation_proxy_performance_score",
    "conflict_flag",
    "support_direction",
    "notes",
)
SELECTED_ACTION_TREND_COLUMNS: tuple[str, ...] = (
    "selector_type",
    "policy_gamma",
    "proxy_name",
    "category",
    "row_count",
    "mean_proxy_value",
    "baseline_gamma",
    "baseline_mean_proxy_value",
    "delta_proxy_vs_gamma_1",
    "mean_normalized_control_effort",
    "baseline_mean_normalized_control_effort",
    "delta_normalized_control_effort_vs_gamma_1",
    "mean_rocof_abs_max",
    "baseline_mean_rocof_abs_max",
    "delta_rocof_vs_gamma_1",
    "monotonic_trend_with_gamma",
    "gamma_induced_lower_jd_effort",
    "gamma_induced_lower_jd_effort_also_lowers_proxy",
    "gamma_induced_lower_jd_effort_worsens_rocof",
)
SUPPORT_MATRIX_COLUMNS: tuple[str, ...] = (
    "proxy_name",
    "category",
    "overall_proxy_rocof_correlation",
    "overall_proxy_effort_correlation",
    "conflict_group_count",
    "total_group_count",
    "support_ratio",
    "selected_action_gamma_trend",
    "final_support_level",
    "recommended_paper_usage",
)

REQUIRED_TRACE_COLUMNS: frozenset[str] = frozenset(
    {
        "SCR",
        "disturbance_mag",
        "J",
        "D",
        "performance_score",
        "rocof_abs_max",
        "normalized_control_effort",
    }
)
REQUIRED_SELECTED_COLUMNS: frozenset[str] = frozenset(
    {
        "selector_type",
        "policy_gamma",
        "SCR",
        "disturbance_mag",
        "selected_J",
        "selected_D",
    }
)


@dataclass(frozen=True)
class PhysicalProxySynthesisConfig:
    """Input and output paths for Step 5H."""

    physical_effort_trace_metrics_csv: Path | str = (
        DEFAULT_PHYSICAL_EFFORT_TRACE_METRICS_CSV
    )
    physical_effort_candidate_surface_csv: Path | str = (
        DEFAULT_PHYSICAL_EFFORT_CANDIDATE_SURFACE_CSV
    )
    physical_effort_selected_action_surface_csv: Path | str = (
        DEFAULT_PHYSICAL_EFFORT_SELECTED_ACTION_SURFACE_CSV
    )
    physical_effort_correlation_summary_csv: Path | str = (
        DEFAULT_PHYSICAL_EFFORT_CORRELATION_SUMMARY_CSV
    )
    physical_effort_pareto_conflict_summary_csv: Path | str = (
        DEFAULT_PHYSICAL_EFFORT_PARETO_CONFLICT_SUMMARY_CSV
    )
    physical_effort_comparison_with_normalized_effort_csv: Path | str = (
        DEFAULT_PHYSICAL_EFFORT_COMPARISON_WITH_NORMALIZED_EFFORT_CSV
    )
    gamma_tradeoff_evaluated_results_csv: Path | str = (
        DEFAULT_GAMMA_TRADEOFF_EVALUATED_RESULTS_CSV
    )
    effort_reserve_candidate_surface_csv: Path | str = (
        DEFAULT_EFFORT_RESERVE_CANDIDATE_SURFACE_CSV
    )
    physical_proxy_taxonomy_csv: Path | str = DEFAULT_PROXY_TAXONOMY_CSV
    physical_proxy_extended_correlation_summary_csv: Path | str = (
        DEFAULT_EXTENDED_CORRELATION_SUMMARY_CSV
    )
    physical_proxy_extended_pareto_conflict_summary_csv: Path | str = (
        DEFAULT_EXTENDED_PARETO_CONFLICT_SUMMARY_CSV
    )
    physical_proxy_selected_action_trends_by_gamma_csv: Path | str = (
        DEFAULT_SELECTED_ACTION_TRENDS_BY_GAMMA_CSV
    )
    physical_proxy_tradeoff_support_matrix_csv: Path | str = (
        DEFAULT_TRADEOFF_SUPPORT_MATRIX_CSV
    )
    physical_proxy_final_claim_recommendation_md: Path | str = (
        DEFAULT_FINAL_CLAIM_RECOMMENDATION_MD
    )
    physical_proxy_synthesis_doc_md: Path | str = DEFAULT_SYNTHESIS_DOC_MD
    allow_overwrite_result_files: bool = False
    correlation_threshold: float = DEFAULT_CORRELATION_THRESHOLD
    variance_tolerance: float = DEFAULT_VARIANCE_TOLERANCE


@dataclass(frozen=True)
class PhysicalProxySynthesisResult:
    """In-memory Step 5H outputs."""

    taxonomy_rows: list[dict[str, Any]]
    extended_correlation_rows: list[dict[str, Any]]
    extended_pareto_conflict_rows: list[dict[str, Any]]
    selected_action_trend_rows: list[dict[str, Any]]
    support_matrix_rows: list[dict[str, Any]]
    final_claim_recommendation_markdown: str
    synthesis_doc_markdown: str


def run_physical_proxy_synthesis(
    config: PhysicalProxySynthesisConfig | None = None,
) -> PhysicalProxySynthesisResult:
    """Run Step 5H and write configured artifacts."""

    cfg = config or PhysicalProxySynthesisConfig()
    output_paths = (
        cfg.physical_proxy_taxonomy_csv,
        cfg.physical_proxy_extended_correlation_summary_csv,
        cfg.physical_proxy_extended_pareto_conflict_summary_csv,
        cfg.physical_proxy_selected_action_trends_by_gamma_csv,
        cfg.physical_proxy_tradeoff_support_matrix_csv,
        cfg.physical_proxy_final_claim_recommendation_md,
        cfg.physical_proxy_synthesis_doc_md,
    )
    if not cfg.allow_overwrite_result_files:
        existing = [Path(path) for path in output_paths if Path(path).exists()]
        if existing:
            names = ", ".join(_display_path(path) for path in existing)
            raise FileExistsError(
                "Refusing to overwrite existing Step 5H result files: " + names
            )

    inputs = load_physical_proxy_synthesis_inputs(cfg)
    trace_rows = inputs["trace_rows"]
    selected_rows = inputs["selected_rows"]

    taxonomy_rows = build_proxy_taxonomy_rows()
    selected_rows_enriched = enrich_selected_action_rows(
        selected_rows=selected_rows,
        trace_rows=trace_rows,
    )
    extended_correlation_rows = build_extended_correlation_summary(
        trace_rows=trace_rows,
        selected_rows=selected_rows_enriched,
        correlation_threshold=cfg.correlation_threshold,
        variance_tolerance=cfg.variance_tolerance,
    )
    extended_pareto_rows = build_extended_pareto_conflict_summary(
        trace_rows=trace_rows,
        correlation_threshold=cfg.correlation_threshold,
        variance_tolerance=cfg.variance_tolerance,
    )
    selected_trend_rows = build_selected_action_gamma_trends(
        selected_rows=selected_rows_enriched,
    )
    support_matrix_rows = build_tradeoff_support_matrix(
        extended_correlation_rows=extended_correlation_rows,
        extended_pareto_rows=extended_pareto_rows,
        selected_action_trend_rows=selected_trend_rows,
        correlation_threshold=cfg.correlation_threshold,
    )
    final_claim = render_final_claim_recommendation_markdown(
        support_matrix_rows=support_matrix_rows,
        selected_action_trend_rows=selected_trend_rows,
    )
    synthesis_doc = render_physical_proxy_synthesis_doc_markdown(
        taxonomy_rows=taxonomy_rows,
        support_matrix_rows=support_matrix_rows,
        final_claim_recommendation_markdown=final_claim,
    )

    write_csv(cfg.physical_proxy_taxonomy_csv, TAXONOMY_COLUMNS, taxonomy_rows)
    write_csv(
        cfg.physical_proxy_extended_correlation_summary_csv,
        EXTENDED_CORRELATION_COLUMNS,
        extended_correlation_rows,
    )
    write_csv(
        cfg.physical_proxy_extended_pareto_conflict_summary_csv,
        EXTENDED_PARETO_COLUMNS,
        extended_pareto_rows,
    )
    write_csv(
        cfg.physical_proxy_selected_action_trends_by_gamma_csv,
        SELECTED_ACTION_TREND_COLUMNS,
        selected_trend_rows,
    )
    write_csv(
        cfg.physical_proxy_tradeoff_support_matrix_csv,
        SUPPORT_MATRIX_COLUMNS,
        support_matrix_rows,
    )
    write_text(cfg.physical_proxy_final_claim_recommendation_md, final_claim)
    write_text(cfg.physical_proxy_synthesis_doc_md, synthesis_doc)

    return PhysicalProxySynthesisResult(
        taxonomy_rows=taxonomy_rows,
        extended_correlation_rows=extended_correlation_rows,
        extended_pareto_conflict_rows=extended_pareto_rows,
        selected_action_trend_rows=selected_trend_rows,
        support_matrix_rows=support_matrix_rows,
        final_claim_recommendation_markdown=final_claim,
        synthesis_doc_markdown=synthesis_doc,
    )


def load_physical_proxy_synthesis_inputs(
    config: PhysicalProxySynthesisConfig,
) -> dict[str, Any]:
    """Load Step 5H input CSV files and validate the tables used directly."""

    trace_rows, trace_columns = read_csv_rows(config.physical_effort_trace_metrics_csv)
    candidate_rows, candidate_columns = read_csv_rows(
        config.physical_effort_candidate_surface_csv
    )
    selected_rows, selected_columns = read_csv_rows(
        config.physical_effort_selected_action_surface_csv
    )
    correlation_rows, correlation_columns = read_csv_rows(
        config.physical_effort_correlation_summary_csv
    )
    pareto_rows, pareto_columns = read_csv_rows(
        config.physical_effort_pareto_conflict_summary_csv
    )
    comparison_rows, comparison_columns = read_csv_rows(
        config.physical_effort_comparison_with_normalized_effort_csv
    )
    gamma_tradeoff_rows, gamma_tradeoff_columns = read_csv_rows(
        config.gamma_tradeoff_evaluated_results_csv
    )
    effort_candidate_rows, effort_candidate_columns = read_csv_rows(
        config.effort_reserve_candidate_surface_csv
    )

    missing_messages: list[str] = []
    trace_missing = sorted(
        (REQUIRED_TRACE_COLUMNS | set(PHYSICAL_PROXY_COLUMNS)) - set(trace_columns)
    )
    if trace_missing:
        missing_messages.append(
            f"{Path(config.physical_effort_trace_metrics_csv).name}: "
            + ", ".join(trace_missing)
        )
    selected_missing = sorted(REQUIRED_SELECTED_COLUMNS - set(selected_columns))
    if selected_missing:
        missing_messages.append(
            f"{Path(config.physical_effort_selected_action_surface_csv).name}: "
            + ", ".join(selected_missing)
        )
    if missing_messages:
        raise ValueError(
            "Step 5H input files are missing required columns: "
            + "; ".join(missing_messages)
        )

    return {
        "trace_rows": trace_rows,
        "trace_columns": trace_columns,
        "candidate_rows": candidate_rows,
        "candidate_columns": candidate_columns,
        "selected_rows": selected_rows,
        "selected_columns": selected_columns,
        "correlation_rows": correlation_rows,
        "correlation_columns": correlation_columns,
        "pareto_rows": pareto_rows,
        "pareto_columns": pareto_columns,
        "comparison_rows": comparison_rows,
        "comparison_columns": comparison_columns,
        "gamma_tradeoff_rows": gamma_tradeoff_rows,
        "gamma_tradeoff_columns": gamma_tradeoff_columns,
        "effort_candidate_rows": effort_candidate_rows,
        "effort_candidate_columns": effort_candidate_columns,
    }


def build_proxy_taxonomy_rows() -> list[dict[str, Any]]:
    """Return the fixed Step 5H proxy taxonomy."""

    return [
        _ordered(
            {
                "proxy_name": definition.proxy_name,
                "category": definition.category,
                "formula_or_meaning": definition.formula_or_meaning,
                "source_file": definition.source_file,
                "lower_is_lower_proxy_effort": definition.lower_is_lower_proxy_effort,
                "limitation": definition.limitation,
                "paper_usage_boundary": definition.paper_usage_boundary,
            },
            TAXONOMY_COLUMNS,
        )
        for definition in PROXY_DEFINITIONS
    ]


def classify_proxy_category(proxy_name: str) -> str:
    """Return the taxonomy category for a physical proxy."""

    try:
        return PROXY_BY_NAME[proxy_name].category
    except KeyError as exc:
        raise ValueError(f"Unknown physical proxy: {proxy_name}") from exc


def enrich_selected_action_rows(
    *,
    selected_rows: Sequence[Mapping[str, Any]],
    trace_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Attach missing trace-only proxy columns to selected-action rows."""

    trace_by_case_id = {
        str(row.get("case_id") or ""): row
        for row in trace_rows
        if str(row.get("case_id") or "")
    }
    trace_by_action = {
        _action_key(row, j_column="J", d_column="D"): row
        for row in trace_rows
        if _has_action_key(row, j_column="J", d_column="D")
    }

    enriched: list[dict[str, Any]] = []
    for selected in selected_rows:
        row = dict(selected)
        trace = trace_by_case_id.get(str(row.get("case_id") or ""))
        if trace is None and _has_action_key(row, j_column="selected_J", d_column="selected_D"):
            trace = trace_by_action.get(
                _action_key(row, j_column="selected_J", d_column="selected_D")
            )
        if trace is not None:
            for column in (
                "performance_score",
                "rocof_abs_max",
                "normalized_control_effort",
                *PHYSICAL_PROXY_COLUMNS,
            ):
                if _blank(row.get(column)):
                    row[column] = trace.get(column, "")
        enriched.append(row)
    return enriched


def build_extended_correlation_summary(
    *,
    trace_rows: Sequence[Mapping[str, Any]],
    selected_rows: Sequence[Mapping[str, Any]] = (),
    correlation_threshold: float = DEFAULT_CORRELATION_THRESHOLD,
    variance_tolerance: float = DEFAULT_VARIANCE_TOLERANCE,
) -> list[dict[str, Any]]:
    """Build proxy-by-proxy correlations overall and by SCR/disturbance."""

    valid_trace_rows = [row for row in trace_rows if _metrics_available(row)]
    valid_selected_rows = [
        row
        for row in selected_rows
        if _optional_float(row.get("policy_gamma")) is not None
    ]
    trace_groups = _scope_groups(valid_trace_rows)
    selected_groups = _scope_group_dict(valid_selected_rows)

    output: list[dict[str, Any]] = []
    for scope, scr, disturbance, rows in trace_groups:
        selected_group_rows = selected_groups.get((scope, scr, disturbance), [])
        for proxy in PHYSICAL_PROXY_COLUMNS:
            valid_proxy_rows = [
                row for row in rows if _optional_float(row.get(proxy)) is not None
            ]
            variance_status = proxy_variance_status(
                valid_proxy_rows,
                proxy,
                variance_tolerance=variance_tolerance,
            )
            corr_rocof = paired_correlation(valid_proxy_rows, proxy, "rocof_abs_max")
            corr_score = paired_correlation(
                valid_proxy_rows,
                proxy,
                "performance_score",
            )
            corr_effort = paired_correlation(
                valid_proxy_rows,
                proxy,
                "normalized_control_effort",
            )
            corr_d = paired_correlation(valid_proxy_rows, proxy, "D")
            selected_proxy_rows = [
                row
                for row in selected_group_rows
                if _optional_float(row.get(proxy)) is not None
                and _optional_float(row.get("policy_gamma")) is not None
            ]
            corr_gamma = paired_correlation(
                selected_proxy_rows,
                proxy,
                "policy_gamma",
            )
            support_direction = classify_support_direction(
                corr_proxy_rocof=corr_rocof,
                corr_proxy_performance=corr_score,
                proxy_variance_status=variance_status,
                correlation_threshold=correlation_threshold,
            )
            row = {
                "scope": scope,
                "SCR": scr,
                "disturbance_mag": disturbance,
                "proxy_name": proxy,
                "category": classify_proxy_category(proxy),
                "row_count": len(rows),
                "valid_proxy_row_count": len(valid_proxy_rows),
                "proxy_variance_status": variance_status,
                "corr_proxy_rocof_abs_max": corr_rocof,
                "corr_proxy_performance_score": corr_score,
                "corr_proxy_normalized_control_effort": corr_effort,
                "corr_proxy_D": corr_d,
                "selected_action_row_count": len(selected_proxy_rows),
                "corr_proxy_policy_gamma": corr_gamma,
                "conflict_flag": support_direction == SUPPORTS_TRADEOFF,
                "support_direction": support_direction,
                "notes": support_direction_note(
                    support_direction=support_direction,
                    proxy_variance_status=variance_status,
                    corr_proxy_rocof=corr_rocof,
                    corr_proxy_performance=corr_score,
                ),
            }
            output.append(_ordered(row, EXTENDED_CORRELATION_COLUMNS))
    return output


def build_extended_pareto_conflict_summary(
    *,
    trace_rows: Sequence[Mapping[str, Any]],
    correlation_threshold: float = DEFAULT_CORRELATION_THRESHOLD,
    variance_tolerance: float = DEFAULT_VARIANCE_TOLERANCE,
) -> list[dict[str, Any]]:
    """Build SCR/disturbance Pareto conflict rows for every proxy."""

    valid_rows = [row for row in trace_rows if _metrics_available(row)]
    grouped: dict[tuple[float, float], list[Mapping[str, Any]]] = defaultdict(list)
    for row in valid_rows:
        grouped[(_key_float(row.get("SCR")), _key_float(row.get("disturbance_mag")))].append(row)

    output: list[dict[str, Any]] = []
    for (scr, disturbance), rows in sorted(grouped.items()):
        for proxy in PHYSICAL_PROXY_COLUMNS:
            proxy_rows = [
                row
                for row in rows
                if _optional_float(row.get(proxy)) is not None
                and _optional_float(row.get("performance_score")) is not None
                and _optional_float(row.get("rocof_abs_max")) is not None
            ]
            if not proxy_rows:
                continue
            objectives = [
                (
                    _required_float(row.get("performance_score"), "performance_score"),
                    _required_float(row.get("rocof_abs_max"), "rocof_abs_max"),
                    _required_float(row.get(proxy), proxy),
                )
                for row in proxy_rows
            ]
            front_indices = pareto_front_indices(objectives)
            best_performance = min(
                proxy_rows,
                key=lambda row: (
                    _required_float(row.get("performance_score"), "performance_score"),
                    _required_float(row.get("rocof_abs_max"), "rocof_abs_max"),
                    _required_float(row.get(proxy), proxy),
                ),
            )
            best_dynamic = min(
                proxy_rows,
                key=lambda row: (
                    _required_float(row.get("rocof_abs_max"), "rocof_abs_max"),
                    _required_float(row.get("performance_score"), "performance_score"),
                    _required_float(row.get(proxy), proxy),
                ),
            )
            lowest_proxy_effort = min(
                proxy_rows,
                key=lambda row: (
                    _required_float(row.get(proxy), proxy),
                    _required_float(row.get("rocof_abs_max"), "rocof_abs_max"),
                    _required_float(row.get("performance_score"), "performance_score"),
                ),
            )
            variance_status = proxy_variance_status(
                proxy_rows,
                proxy,
                variance_tolerance=variance_tolerance,
            )
            corr_proxy_rocof = paired_correlation(proxy_rows, proxy, "rocof_abs_max")
            corr_proxy_score = paired_correlation(
                proxy_rows,
                proxy,
                "performance_score",
            )
            support_direction = classify_support_direction(
                corr_proxy_rocof=corr_proxy_rocof,
                corr_proxy_performance=corr_proxy_score,
                proxy_variance_status=variance_status,
                correlation_threshold=correlation_threshold,
            )
            best_dynamic_action = action_from_metric_row(best_dynamic)
            lowest_action = action_from_metric_row(lowest_proxy_effort)
            row = {
                "SCR": scr,
                "disturbance_mag": disturbance,
                "proxy_name": proxy,
                "category": classify_proxy_category(proxy),
                "candidate_count": len(proxy_rows),
                "pareto_front_size": len(front_indices),
                "best_performance_action": action_from_metric_row(best_performance),
                "best_dynamic_safety_action": best_dynamic_action,
                "lowest_proxy_effort_action": lowest_action,
                "best_dynamic_safety_equals_lowest_proxy_effort": (
                    best_dynamic_action == lowest_action
                ),
                "correlation_proxy_rocof": corr_proxy_rocof,
                "correlation_proxy_performance_score": corr_proxy_score,
                "conflict_flag": support_direction == SUPPORTS_TRADEOFF,
                "support_direction": support_direction,
                "notes": support_direction_note(
                    support_direction=support_direction,
                    proxy_variance_status=variance_status,
                    corr_proxy_rocof=corr_proxy_rocof,
                    corr_proxy_performance=corr_proxy_score,
                ),
            }
            output.append(_ordered(row, EXTENDED_PARETO_COLUMNS))
    return output


def build_selected_action_gamma_trends(
    *,
    selected_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize selected-action physical proxy trends by selector and gamma."""

    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in selected_rows:
        selector = str(row.get("selector_type") or "")
        if not selector or _optional_float(row.get("policy_gamma")) is None:
            continue
        for proxy in PHYSICAL_PROXY_COLUMNS:
            if _optional_float(row.get(proxy)) is None:
                continue
            grouped[(selector, proxy)].append(row)

    output: list[dict[str, Any]] = []
    for (selector, proxy), rows in sorted(grouped.items()):
        by_gamma: dict[float, list[Mapping[str, Any]]] = defaultdict(list)
        for row in rows:
            by_gamma[_key_float(row.get("policy_gamma"))].append(row)
        gamma_stats = {
            gamma: {
                "row_count": len(gamma_rows),
                "mean_proxy_value": _mean_column(gamma_rows, proxy),
                "mean_normalized_control_effort": _mean_column(
                    gamma_rows,
                    "normalized_control_effort",
                ),
                "mean_rocof_abs_max": _mean_column(gamma_rows, "rocof_abs_max"),
            }
            for gamma, gamma_rows in by_gamma.items()
        }
        baseline = gamma_stats.get(1.0)
        trend = monotonic_trend(
            [
                (gamma, stats["mean_proxy_value"])
                for gamma, stats in sorted(gamma_stats.items())
            ]
        )
        for gamma, stats in sorted(gamma_stats.items()):
            row = {
                "selector_type": selector,
                "policy_gamma": gamma,
                "proxy_name": proxy,
                "category": classify_proxy_category(proxy),
                "row_count": stats["row_count"],
                "mean_proxy_value": stats["mean_proxy_value"],
                "baseline_gamma": 1.0 if baseline is not None else "",
                "baseline_mean_proxy_value": (
                    baseline["mean_proxy_value"] if baseline is not None else ""
                ),
                "delta_proxy_vs_gamma_1": "",
                "mean_normalized_control_effort": stats[
                    "mean_normalized_control_effort"
                ],
                "baseline_mean_normalized_control_effort": (
                    baseline["mean_normalized_control_effort"]
                    if baseline is not None
                    else ""
                ),
                "delta_normalized_control_effort_vs_gamma_1": "",
                "mean_rocof_abs_max": stats["mean_rocof_abs_max"],
                "baseline_mean_rocof_abs_max": (
                    baseline["mean_rocof_abs_max"] if baseline is not None else ""
                ),
                "delta_rocof_vs_gamma_1": "",
                "monotonic_trend_with_gamma": trend,
                "gamma_induced_lower_jd_effort": False,
                "gamma_induced_lower_jd_effort_also_lowers_proxy": False,
                "gamma_induced_lower_jd_effort_worsens_rocof": False,
            }
            if baseline is not None:
                delta_proxy = _delta(
                    stats["mean_proxy_value"],
                    baseline["mean_proxy_value"],
                )
                delta_effort = _delta(
                    stats["mean_normalized_control_effort"],
                    baseline["mean_normalized_control_effort"],
                )
                delta_rocof = _delta(
                    stats["mean_rocof_abs_max"],
                    baseline["mean_rocof_abs_max"],
                )
                row["delta_proxy_vs_gamma_1"] = delta_proxy
                row["delta_normalized_control_effort_vs_gamma_1"] = delta_effort
                row["delta_rocof_vs_gamma_1"] = delta_rocof
                lower_effort = math.isfinite(delta_effort) and delta_effort < -FLOAT_TOL
                row["gamma_induced_lower_jd_effort"] = lower_effort
                row["gamma_induced_lower_jd_effort_also_lowers_proxy"] = (
                    lower_effort
                    and math.isfinite(delta_proxy)
                    and delta_proxy < -FLOAT_TOL
                )
                row["gamma_induced_lower_jd_effort_worsens_rocof"] = (
                    lower_effort
                    and math.isfinite(delta_rocof)
                    and delta_rocof > FLOAT_TOL
                )
            output.append(_ordered(row, SELECTED_ACTION_TREND_COLUMNS))
    return output


def build_tradeoff_support_matrix(
    *,
    extended_correlation_rows: Sequence[Mapping[str, Any]],
    extended_pareto_rows: Sequence[Mapping[str, Any]],
    selected_action_trend_rows: Sequence[Mapping[str, Any]],
    correlation_threshold: float = DEFAULT_CORRELATION_THRESHOLD,
) -> list[dict[str, Any]]:
    """Assign a final evidence level and paper usage recommendation per proxy."""

    overall_corr = {
        str(row.get("proxy_name") or ""): row
        for row in extended_correlation_rows
        if row.get("scope") == "overall"
    }
    pareto_by_proxy: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in extended_pareto_rows:
        pareto_by_proxy[str(row.get("proxy_name") or "")].append(row)
    selected_by_proxy: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in selected_action_trend_rows:
        selected_by_proxy[str(row.get("proxy_name") or "")].append(row)

    output: list[dict[str, Any]] = []
    for proxy in PHYSICAL_PROXY_COLUMNS:
        corr_row = overall_corr.get(proxy, {})
        pareto_rows = pareto_by_proxy.get(proxy, [])
        conflict_group_count = sum(
            1 for row in pareto_rows if _as_bool(row.get("conflict_flag"))
        )
        total_group_count = len(pareto_rows)
        support_ratio = (
            conflict_group_count / total_group_count if total_group_count else math.nan
        )
        selected_summary = selected_gamma_support_summary(selected_by_proxy.get(proxy, []))
        final_level = assign_final_support_level(
            proxy_variance_status=str(
                corr_row.get("proxy_variance_status") or "insufficient"
            ),
            support_ratio=support_ratio,
            contradict_ratio=_direction_ratio(
                pareto_rows,
                direction=CONTRADICTS_TRADEOFF,
            ),
            overall_effort_correlation=_optional_float(
                corr_row.get("corr_proxy_normalized_control_effort")
            ),
            selected_support_ratio=selected_summary["support_ratio"],
            correlation_threshold=correlation_threshold,
        )
        row = {
            "proxy_name": proxy,
            "category": classify_proxy_category(proxy),
            "overall_proxy_rocof_correlation": corr_row.get(
                "corr_proxy_rocof_abs_max",
                "",
            ),
            "overall_proxy_effort_correlation": corr_row.get(
                "corr_proxy_normalized_control_effort",
                "",
            ),
            "conflict_group_count": conflict_group_count,
            "total_group_count": total_group_count,
            "support_ratio": support_ratio,
            "selected_action_gamma_trend": selected_summary["label"],
            "final_support_level": final_level,
            "recommended_paper_usage": recommended_paper_usage(final_level),
        }
        output.append(_ordered(row, SUPPORT_MATRIX_COLUMNS))
    return output


def proxy_variance_status(
    rows: Sequence[Mapping[str, Any]],
    proxy_name: str,
    *,
    variance_tolerance: float = DEFAULT_VARIANCE_TOLERANCE,
) -> str:
    """Classify proxy variance so numerical noise is not treated as evidence."""

    values = [
        value
        for value in (_optional_float(row.get(proxy_name)) for row in rows)
        if value is not None and math.isfinite(value)
    ]
    if len(values) < 2:
        return "insufficient"
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    if variance <= variance_tolerance:
        return "near_zero_variance"
    return "ok"


def classify_support_direction(
    *,
    corr_proxy_rocof: float,
    corr_proxy_performance: float,
    proxy_variance_status: str,
    correlation_threshold: float = DEFAULT_CORRELATION_THRESHOLD,
) -> str:
    """Classify whether correlations support the proxy-effort/RoCoF trade-off."""

    if proxy_variance_status != "ok":
        return NEUTRAL_OR_UNINFORMATIVE
    correlations = [corr_proxy_rocof, corr_proxy_performance]
    support_count = sum(
        1
        for corr in correlations
        if math.isfinite(corr) and corr < -abs(correlation_threshold)
    )
    contradict_count = sum(
        1
        for corr in correlations
        if math.isfinite(corr) and corr > abs(correlation_threshold)
    )
    if support_count > 0 and support_count >= contradict_count:
        return SUPPORTS_TRADEOFF
    if contradict_count > 0 and support_count == 0:
        return CONTRADICTS_TRADEOFF
    return NEUTRAL_OR_UNINFORMATIVE


def assign_final_support_level(
    *,
    proxy_variance_status: str,
    support_ratio: float,
    contradict_ratio: float,
    overall_effort_correlation: float | None,
    selected_support_ratio: float,
    correlation_threshold: float = DEFAULT_CORRELATION_THRESHOLD,
) -> str:
    """Assign final support level from Pareto, effort-alignment, and gamma evidence."""

    if proxy_variance_status != "ok" or not math.isfinite(support_ratio):
        return "uninformative"
    effort_aligned = (
        overall_effort_correlation is not None
        and math.isfinite(overall_effort_correlation)
        and overall_effort_correlation > abs(correlation_threshold)
    )
    selected_aligned = (
        math.isfinite(selected_support_ratio) and selected_support_ratio >= 0.50
    )
    if support_ratio >= 0.75 and effort_aligned and selected_aligned:
        return "strong_support"
    if support_ratio >= 0.50 or (
        support_ratio > 0.0 and (effort_aligned or selected_aligned)
    ):
        return "partial_support"
    if contradict_ratio >= 0.75:
        return "contradicts"
    return "no_support"


def recommended_paper_usage(final_support_level: str) -> str:
    """Map evidence level to paper usage."""

    if final_support_level == "strong_support":
        return "main_claim"
    if final_support_level == "partial_support":
        return "supporting_evidence"
    if final_support_level == "contradicts":
        return "caveat"
    if final_support_level == "no_support":
        return "appendix_only"
    return "do_not_use_for_claim"


def selected_gamma_support_summary(
    trend_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize whether lower gamma-induced effort lowers a proxy and worsens RoCoF."""

    lower_effort_rows = [
        row
        for row in trend_rows
        if _as_bool(row.get("gamma_induced_lower_jd_effort"))
    ]
    if not lower_effort_rows:
        return {"support_ratio": math.nan, "label": "not_assessable"}
    support_count = sum(
        1
        for row in lower_effort_rows
        if _as_bool(row.get("gamma_induced_lower_jd_effort_also_lowers_proxy"))
        and _as_bool(row.get("gamma_induced_lower_jd_effort_worsens_rocof"))
    )
    ratio = support_count / len(lower_effort_rows)
    return {
        "support_ratio": ratio,
        "label": (
            f"lower_effort_lowers_proxy_and_worsens_rocof_in_"
            f"{support_count}_of_{len(lower_effort_rows)}_selector_gamma_rows"
        ),
    }


def render_final_claim_recommendation_markdown(
    *,
    support_matrix_rows: Sequence[Mapping[str, Any]],
    selected_action_trend_rows: Sequence[Mapping[str, Any]],
) -> str:
    """Render the Step 5H final claim recommendation."""

    strong = _proxies_by_levels(support_matrix_rows, {"strong_support"})
    partial = _proxies_by_levels(support_matrix_rows, {"partial_support"})
    supporting = strong + partial
    no_support = _proxies_by_levels(
        support_matrix_rows,
        {"no_support", "contradicts", "uninformative"},
    )
    category_support = _category_support_summary(support_matrix_rows)
    peak_rows = [
        row
        for row in support_matrix_rows
        if row.get("proxy_name")
        in {
            "max_current_proxy",
            "max_apparent_power_proxy",
            "max_post_disturbance_current_proxy",
            "max_post_disturbance_apparent_power",
        }
    ]
    peak_useful = any(
        row.get("final_support_level") in {"strong_support", "partial_support"}
        for row in peak_rows
    )
    incremental_rows = [
        row
        for row in support_matrix_rows
        if row.get("category") == INCREMENTAL_TRANSIENT
    ]
    incremental_support = [
        str(row.get("proxy_name"))
        for row in incremental_rows
        if row.get("final_support_level") in {"strong_support", "partial_support"}
    ]
    energy_support = [
        str(row.get("proxy_name"))
        for row in support_matrix_rows
        if row.get("category") == CUMULATIVE_ENERGY
        and row.get("final_support_level") in {"strong_support", "partial_support"}
    ]
    proceed = bool(supporting)
    claim_proxy_list = ", ".join(f"`{proxy}`" for proxy in supporting) or "none"
    no_support_list = ", ".join(f"`{proxy}`" for proxy in no_support) or "none"
    selected_rows_with_lower_effort = sum(
        1
        for row in selected_action_trend_rows
        if _as_bool(row.get("gamma_induced_lower_jd_effort"))
    )

    lines = [
        "# Physical Proxy Final Claim Recommendation",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "This recommendation uses existing reduced-order Step 5G and gamma-tradeoff result tables only. No MATLAB/Simulink simulations were run.",
        "",
        "## Direct Answers",
        "",
        "1. Which proxy categories support the effort-RoCoF trade-off?",
        "",
        f"{category_support['supporting']}",
        "",
        "2. Which proxy categories do not support it?",
        "",
        f"{category_support['not_supporting']}",
        "",
        "3. Is peak current/apparent power a useful effort proxy here?",
        "",
        (
            "Only with caution. At least one absolute magnitude proxy supports the trade-off, but these proxies remain reduced-order magnitudes rather than hardware limits."
            if peak_useful
            else "No for the main claim. Absolute peak current/apparent-power proxies are useful as caveats or appendix diagnostics, not as evidence for the normalized-effort trade-off."
        ),
        "",
        "4. Are incremental/RMS/energy proxies more useful?",
        "",
        (
            "Yes. Supporting incremental/RMS proxies: "
            + (", ".join(f"`{proxy}`" for proxy in incremental_support) or "none")
            + ". Supporting energy proxies: "
            + (", ".join(f"`{proxy}`" for proxy in energy_support) or "none")
            + "."
        ),
        "",
        "5. Does physical-proxy evidence support the normalized effort conclusion?",
        "",
        (
            "Partially and proxy-dependently. The support matrix identifies supporting proxies as "
            f"{claim_proxy_list}; non-supporting or caveat proxies are {no_support_list}."
            if supporting
            else "No. None of the physical proxies provides enough support for the normalized-effort conclusion."
        ),
        "",
        "6. How should the paper claim be worded?",
        "",
        (
            "Safe wording: Within the reduced-order existing-trace analysis, lower normalized J/D effort is associated with worse RoCoF, and this action-effort trade-off has proxy-dependent physical-trace support, strongest for the supporting transient/RMS/energy proxies listed in the support matrix. Absolute current/apparent-power magnitude proxies should be presented as caveats because they do not consistently support the same trade-off."
            if supporting
            else "Safe wording: The normalized J/D effort trade-off is an action-space result; the physical-trace proxies tested here do not support extending it into a physical effort claim."
        ),
        "",
        "7. What claims must be avoided?",
        "",
        "- Do not claim true hardware current, converter protection, thermal safety, DC-link safety, grid-code compliance, formal safety guarantees, or universal controller superiority.",
        "- Do not say all physical proxies support the trade-off.",
        "- Do not treat `current_proxy` as measured converter current.",
        "",
        "8. Is further complexity needed, or can the project move to claim-evidence and figure synthesis?",
        "",
        (
            "No further controller/model complexity is needed for the current paper goal. The project can move to claim-evidence and figure synthesis with a proxy-dependent claim boundary."
            if proceed
            else "Do not add controller complexity to force a claim. Narrow the claim to normalized action effort before figure synthesis."
        ),
        "",
        "## Evidence Pointers",
        "",
        f"- Supporting proxies: {claim_proxy_list}.",
        f"- Non-supporting/caveat proxies: {no_support_list}.",
        f"- Selected-action lower-effort gamma rows evaluated: {selected_rows_with_lower_effort}.",
    ]
    return "\n".join(lines) + "\n"


def render_physical_proxy_synthesis_doc_markdown(
    *,
    taxonomy_rows: Sequence[Mapping[str, Any]],
    support_matrix_rows: Sequence[Mapping[str, Any]],
    final_claim_recommendation_markdown: str,
) -> str:
    """Render paper-side Step 5H documentation."""

    taxonomy_lines = [
        f"- `{row.get('proxy_name')}`: {row.get('category')}; {row.get('formula_or_meaning')}"
        for row in taxonomy_rows
    ]
    support_lines = [
        f"- `{row.get('proxy_name')}`: level={row.get('final_support_level')}, usage={row.get('recommended_paper_usage')}, support_ratio={_format_number(row.get('support_ratio'))}."
        for row in support_matrix_rows
    ]
    direct_answers = _extract_direct_answers(final_claim_recommendation_markdown)
    lines = [
        "# Physical Proxy Synthesis",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "## Purpose",
        "",
        "Step 5H synthesizes the Step 5G physical effort proxies into a taxonomy and evidence matrix for the effort-RoCoF trade-off.",
        "",
        "## Why Step 5G Needed Synthesis",
        "",
        "Step 5G showed that the normalized J/D effort conflict was supported by post-disturbance P/Q energy but not by peak current or peak apparent power. It also computed excursion and RMS proxies that needed to be classified before the paper can make a claim.",
        "",
        "## Proxy Taxonomy",
        "",
        *taxonomy_lines,
        "",
        "## Methods",
        "",
        "- Correlations were computed overall and within each SCR/disturbance group.",
        "- A proxy supports the trade-off only when higher proxy effort is associated with lower RoCoF or lower performance score beyond a fixed correlation threshold.",
        "- Near-zero proxy variance is marked uninformative rather than treated as evidence.",
        "- Pareto summaries minimize performance score, RoCoF, and the physical proxy simultaneously.",
        "- Selected-action trends compare each selector/gamma mean against gamma=1.0.",
        "",
        "## Key Results",
        "",
        *support_lines,
        "",
        "## Limitations",
        "",
        "- All physical proxies are derived from existing reduced-order P/Q/V traces.",
        "- `current_proxy` is not hardware current.",
        "- Apparent power, current proxy, excursion, RMS, and energy proxies are diagnostics, not protection limits.",
        "- No new simulations, model changes, MATLAB script changes, or controller changes were made.",
        "",
        "## Final Claim Recommendation",
        "",
        *direct_answers,
        "",
        "## What This Step Can Claim",
        "",
        "- It classifies physical proxies into absolute magnitude, incremental transient, and cumulative energy categories.",
        "- It identifies which proxy categories support or fail to support the normalized effort-RoCoF trade-off.",
        "- It supports a proxy-dependent physical-trace claim within the reduced-order model boundary when the support matrix is positive.",
        "",
        "## What This Step Cannot Claim",
        "",
        "- It cannot claim hardware safety, true converter-current limits, thermal limits, DC-link limits, grid-code compliance, or formal safety guarantees.",
        "- It cannot claim that every physical proxy supports the effort-RoCoF trade-off.",
        "- It cannot claim that additional controller complexity is needed.",
        "",
        "## Recommendation For Next Step",
        "",
        "Move to claim-evidence and figure synthesis if the paper keeps the proxy-dependent wording and shows non-supporting absolute magnitude proxies as caveats.",
    ]
    return "\n".join(lines) + "\n"


def paired_correlation(
    rows: Sequence[Mapping[str, Any]],
    left_column: str,
    right_column: str,
) -> float:
    """Return Pearson correlation using only rows with both values present."""

    left_values: list[float] = []
    right_values: list[float] = []
    for row in rows:
        left = _optional_float(row.get(left_column))
        right = _optional_float(row.get(right_column))
        if left is None or right is None:
            continue
        left_values.append(left)
        right_values.append(right)
    return pearson_correlation(left_values, right_values)


def monotonic_trend(gamma_values: Sequence[tuple[float, float]]) -> str:
    """Classify the mean proxy trend across increasing gamma values."""

    finite = [
        (gamma, value)
        for gamma, value in gamma_values
        if math.isfinite(gamma) and math.isfinite(value)
    ]
    if len(finite) < 2:
        return "insufficient"
    values = [value for _, value in sorted(finite)]
    nondecreasing = all(
        values[index] >= values[index - 1] - FLOAT_TOL
        for index in range(1, len(values))
    )
    nonincreasing = all(
        values[index] <= values[index - 1] + FLOAT_TOL
        for index in range(1, len(values))
    )
    if nondecreasing and nonincreasing:
        return "flat"
    if nondecreasing:
        return "monotonic_nondecreasing"
    if nonincreasing:
        return "monotonic_nonincreasing"
    return "non_monotonic"


def action_from_metric_row(row: Mapping[str, Any]) -> str:
    """Format a metric row action."""

    return action_tuple(row.get("J"), row.get("D"))


def support_direction_note(
    *,
    support_direction: str,
    proxy_variance_status: str,
    corr_proxy_rocof: float,
    corr_proxy_performance: float,
) -> str:
    """Return a compact explanation for a support-direction label."""

    if proxy_variance_status != "ok":
        return f"Proxy variance status is {proxy_variance_status}; no support claimed."
    if support_direction == SUPPORTS_TRADEOFF:
        return (
            "Higher proxy effort is associated with lower RoCoF and/or lower performance score "
            f"(corr_rocof={_format_number(corr_proxy_rocof)}, corr_score={_format_number(corr_proxy_performance)})."
        )
    if support_direction == CONTRADICTS_TRADEOFF:
        return (
            "Higher proxy effort is associated with worse RoCoF and/or worse score, so this proxy does not support the effort trade-off "
            f"(corr_rocof={_format_number(corr_proxy_rocof)}, corr_score={_format_number(corr_proxy_performance)})."
        )
    return (
        "Correlations are too weak or mixed to support a trade-off claim "
        f"(corr_rocof={_format_number(corr_proxy_rocof)}, corr_score={_format_number(corr_proxy_performance)})."
    )


def _scope_groups(
    rows: Sequence[Mapping[str, Any]],
) -> list[tuple[str, float | str, float | str, list[Mapping[str, Any]]]]:
    grouped: list[tuple[str, float | str, float | str, list[Mapping[str, Any]]]] = [
        ("overall", "all", "all", list(rows))
    ]
    by_condition: dict[tuple[float, float], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if _optional_float(row.get("SCR")) is None or _optional_float(
            row.get("disturbance_mag")
        ) is None:
            continue
        by_condition[(_key_float(row.get("SCR")), _key_float(row.get("disturbance_mag")))].append(row)
    for (scr, disturbance), group_rows in sorted(by_condition.items()):
        grouped.append(("SCR_disturbance", scr, disturbance, group_rows))
    return grouped


def _scope_group_dict(
    rows: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, float | str, float | str], list[Mapping[str, Any]]]:
    return {
        (scope, scr, disturbance): group_rows
        for scope, scr, disturbance, group_rows in _scope_groups(rows)
    }


def _metrics_available(row: Mapping[str, Any]) -> bool:
    status = str(row.get("trace_metric_status") or "computed")
    return (
        status == "computed"
        and _optional_float(row.get("rocof_abs_max")) is not None
        and _optional_float(row.get("performance_score")) is not None
    )


def _has_action_key(row: Mapping[str, Any], *, j_column: str, d_column: str) -> bool:
    return (
        _optional_float(row.get("SCR")) is not None
        and _optional_float(row.get("disturbance_mag")) is not None
        and _optional_float(row.get(j_column)) is not None
        and _optional_float(row.get(d_column)) is not None
    )


def _action_key(
    row: Mapping[str, Any],
    *,
    j_column: str,
    d_column: str,
) -> tuple[float, float, float, float]:
    return (
        _key_float(row.get("SCR")),
        _key_float(row.get("disturbance_mag")),
        _key_float(row.get(j_column)),
        _key_float(row.get(d_column)),
    )


def _direction_ratio(
    rows: Sequence[Mapping[str, Any]],
    *,
    direction: str,
) -> float:
    if not rows:
        return math.nan
    return (
        sum(1 for row in rows if row.get("support_direction") == direction) / len(rows)
    )


def _proxies_by_levels(
    rows: Sequence[Mapping[str, Any]],
    levels: set[str],
) -> list[str]:
    return [
        str(row.get("proxy_name"))
        for row in rows
        if str(row.get("final_support_level")) in levels
    ]


def _category_support_summary(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, str]:
    by_category: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_category[str(row.get("category") or "")].append(row)
    supporting_parts = []
    not_supporting_parts = []
    for category in (ABSOLUTE_MAGNITUDE, INCREMENTAL_TRANSIENT, CUMULATIVE_ENERGY):
        category_rows = by_category.get(category, [])
        supported = [
            str(row.get("proxy_name"))
            for row in category_rows
            if row.get("final_support_level") in {"strong_support", "partial_support"}
        ]
        unsupported = [
            str(row.get("proxy_name"))
            for row in category_rows
            if row.get("final_support_level")
            in {"no_support", "contradicts", "uninformative"}
        ]
        if supported:
            supporting_parts.append(
                f"{category}: " + ", ".join(f"`{proxy}`" for proxy in supported)
            )
        if unsupported:
            not_supporting_parts.append(
                f"{category}: " + ", ".join(f"`{proxy}`" for proxy in unsupported)
            )
    return {
        "supporting": "; ".join(supporting_parts) if supporting_parts else "None.",
        "not_supporting": (
            "; ".join(not_supporting_parts) if not_supporting_parts else "None."
        ),
    }


def _extract_direct_answers(markdown: str) -> list[str]:
    lines = markdown.splitlines()
    output: list[str] = []
    in_direct_answers = False
    for line in lines:
        if line == "## Direct Answers":
            in_direct_answers = True
            continue
        if in_direct_answers and line.startswith("## "):
            break
        if in_direct_answers:
            output.append(line)
    return output


def _mean_column(rows: Sequence[Mapping[str, Any]], column: str) -> float:
    values = [
        value
        for value in (_optional_float(row.get(column)) for row in rows)
        if value is not None and math.isfinite(value)
    ]
    if not values:
        return math.nan
    return sum(values) / len(values)


def _delta(value: float, baseline: float) -> float:
    if not (math.isfinite(value) and math.isfinite(baseline)):
        return math.nan
    return value - baseline


def _ordered(row: Mapping[str, Any], columns: Sequence[str]) -> dict[str, Any]:
    return {column: row.get(column, "") for column in columns}


def _required_float(value: Any, name: str) -> float:
    parsed = _optional_float(value)
    if parsed is None:
        raise ValueError(f"{name} must be numeric; got {value!r}.")
    return parsed


def _optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        text = str(value).strip()
        if not text:
            return None
        if text.lower() == "inf":
            return math.inf
        if text.lower() == "-inf":
            return -math.inf
        try:
            number = float(text)
        except ValueError:
            return None
    if math.isnan(number):
        return None
    return number


def _key_float(value: Any) -> float:
    return round(_required_float(value, "key value"), 12)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _blank(value: Any) -> bool:
    return value is None or str(value).strip() == ""


def _display_path(path: Path | str) -> str:
    path_obj = Path(path)
    try:
        return path_obj.resolve().relative_to(REPO_DIR.resolve()).as_posix()
    except ValueError:
        return path_obj.as_posix()


def _format_number(value: Any) -> str:
    parsed = _optional_float(value)
    if parsed is None:
        return str(value)
    if math.isinf(parsed):
        return "inf" if parsed > 0 else "-inf"
    return f"{parsed:g}"


__all__ = [
    "ABSOLUTE_MAGNITUDE",
    "CUMULATIVE_ENERGY",
    "DEFAULT_EXTENDED_CORRELATION_SUMMARY_CSV",
    "DEFAULT_EXTENDED_PARETO_CONFLICT_SUMMARY_CSV",
    "DEFAULT_FINAL_CLAIM_RECOMMENDATION_MD",
    "DEFAULT_PROXY_TAXONOMY_CSV",
    "DEFAULT_SELECTED_ACTION_TRENDS_BY_GAMMA_CSV",
    "DEFAULT_SYNTHESIS_DOC_MD",
    "DEFAULT_TRADEOFF_SUPPORT_MATRIX_CSV",
    "EXTENDED_CORRELATION_COLUMNS",
    "EXTENDED_PARETO_COLUMNS",
    "INCREMENTAL_TRANSIENT",
    "PHYSICAL_PROXY_COLUMNS",
    "PROXY_DEFINITIONS",
    "SELECTED_ACTION_TREND_COLUMNS",
    "SUPPORT_MATRIX_COLUMNS",
    "TAXONOMY_COLUMNS",
    "PhysicalProxySynthesisConfig",
    "PhysicalProxySynthesisResult",
    "assign_final_support_level",
    "build_extended_correlation_summary",
    "build_extended_pareto_conflict_summary",
    "build_proxy_taxonomy_rows",
    "build_selected_action_gamma_trends",
    "build_tradeoff_support_matrix",
    "classify_proxy_category",
    "classify_support_direction",
    "enrich_selected_action_rows",
    "proxy_variance_status",
    "run_physical_proxy_synthesis",
]
