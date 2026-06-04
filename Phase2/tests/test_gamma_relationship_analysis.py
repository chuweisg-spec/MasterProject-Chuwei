from pathlib import Path

import pandas as pd
import pytest

from vsm_sim.gamma_relationship_analysis import (
    GammaRelationshipAnalysisConfig,
    build_action_monotonicity_summary,
    build_action_transition_by_scenario,
    build_action_transition_summary,
    build_direct_relationship_signatures,
    build_mediation_summary,
    build_performance_slope_summary,
    build_proxy_category_relationship_summary,
    build_proxy_slope_summary,
    build_regime_summary_by_scr_disturbance,
    build_surrogate_relationship_consistency,
    build_threshold_knee_summary,
    classify_monotonicity,
    run_gamma_relationship_analysis,
)


SELECTOR = "gamma_risk_effort_linear"


def test_action_transition_summary_detects_selected_d_changes() -> None:
    rows = _lookup_df().to_dict("records")

    by_scenario = build_action_transition_by_scenario(rows)
    summary = build_action_transition_summary(by_scenario)

    assert by_scenario[0]["number_of_unique_actions"] == 2
    assert by_scenario[0]["first_gamma_where_action_changes"] == pytest.approx(1.25)
    assert summary[0]["action_change_rate"] == pytest.approx(1.0)
    assert summary[0]["interpretation"] == "threshold_like"


def test_monotonicity_classification_works() -> None:
    assert classify_monotonicity([3.0, 2.0, 2.0, 1.0]) == "monotonic_decreasing"
    assert classify_monotonicity([1.0, 1.0 + 1e-10, 1.0]) == "approximately_flat"
    assert classify_monotonicity([1.0, 3.0, 2.0]) == "non_monotonic"

    rows = build_action_monotonicity_summary(_lookup_df().to_dict("records"))
    selected_d = _row_for(rows, metric="selected_D")
    score = _row_for(rows, metric="performance_score")

    assert selected_d["trend_classification"] == "monotonic_decreasing"
    assert score["trend_classification"] == "monotonic_increasing"


def test_slope_summary_works_for_performance_and_proxy_metrics() -> None:
    records = _lookup_df().to_dict("records")

    performance = build_performance_slope_summary(records)
    proxy = build_proxy_slope_summary(records)

    score_row = _row_for(
        performance,
        scope="selector_scenario",
        metric="performance_score",
    )
    energy_row = _row_for(
        proxy,
        proxy_name="post_disturbance_effort_energy_proxy",
    )

    assert score_row["slope_vs_gamma"] > 0
    assert energy_row["slope_vs_gamma"] < 0
    assert energy_row["supports_tradeoff_direction"] is True


def test_threshold_knee_summary_detects_largest_jump_interval() -> None:
    rows = build_threshold_knee_summary(_lookup_df().to_dict("records"))

    selected_d = _row_for(rows, metric="selected_D")

    assert selected_d["largest_change_interval"] == "1.1->1.25"
    assert selected_d["threshold_like"] is True
    assert selected_d["fraction_of_total_change_in_largest_interval"] == pytest.approx(1.0)


def test_mediation_diagnostic_computes_correlations_and_regressions() -> None:
    rows = build_mediation_summary(_lookup_df().to_dict("records"))

    corr = _row_for(rows, diagnostic_type="correlation", metric_or_model="corr_gamma_selected_D")
    model = _row_for(rows, diagnostic_type="standardized_regression", metric_or_model="Model C")

    assert corr["correlation_value"] < 0
    assert model["row_count"] == 5
    assert "standardized_gamma_coefficient" in model
    assert "r_squared" in model


def test_regime_classification_works() -> None:
    df = pd.concat(
        [
            _lookup_df(scr=2.0, disturbance=0.08, rocof_last=5.0),
            _lookup_df(scr=10.0, disturbance=0.02, rocof_last=1.05, score_last=1.05),
        ],
        ignore_index=True,
    )

    regimes = build_regime_summary_by_scr_disturbance(df.to_dict("records"))
    strongest = max(regimes, key=lambda row: row["tradeoff_strength_score"])

    assert strongest["SCR"] == 2.0
    assert strongest["weak_grid_flag"] is True
    assert strongest["tradeoff_classification"] in {"moderate_tradeoff", "high_tradeoff"}


def test_proxy_category_summary_preserves_unsupported_peak_current_caveat() -> None:
    support = _support_matrix_df().to_dict("records")
    slopes = build_proxy_slope_summary(_lookup_df().to_dict("records"))

    categories = build_proxy_category_relationship_summary(
        support_matrix_rows=support,
        proxy_slope_rows=slopes,
    )
    absolute = _row_for(categories, proxy_category="absolute_magnitude_proxies")
    energy = _row_for(categories, proxy_category="cumulative_energy_proxies")

    assert absolute["recommended_paper_role"] == "caveat"
    assert absolute["number_no_support"] == 4
    assert "Peak current" in absolute["safe_wording"]
    assert energy["recommended_paper_role"] == "main_claim"


def test_surrogate_consistency_marks_bounded_robustness_without_advanced_ai_claim() -> None:
    direct = build_direct_relationship_signatures(_lookup_df().to_dict("records"))
    surrogate = build_surrogate_relationship_consistency(
        surrogate_rows=_surrogate_df().to_dict("records"),
        direct_relationships=direct,
    )

    primary = _row_for(
        surrogate,
        model_config_id="random_forest__base_features",
        selector_type=SELECTOR,
    )

    assert primary["evidence_role"] == "primary_bounded_surrogate_robustness"
    assert primary["tradeoff_direction_preserved"] is True
    assert "bounded offline surrogate robustness" in primary["limitation_note"]
    assert "advanced AI controller" not in primary["limitation_note"]


def test_input_files_are_not_mutated(tmp_path: Path) -> None:
    config, input_paths = _write_run_inputs(tmp_path)
    before = {path: path.read_bytes() for path in input_paths}

    result = run_gamma_relationship_analysis(config)

    assert len(result.enriched_lookup_rows) == 5
    assert len(result.proxy_category_rows) == 3
    assert {path: path.read_bytes() for path in input_paths} == before

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_gamma_relationship_analysis(config)


def _lookup_df(
    *,
    scr: float = 2.0,
    disturbance: float = 0.02,
    rocof_last: float = 3.0,
    score_last: float = 2.0,
) -> pd.DataFrame:
    gammas = [1.0, 1.1, 1.25, 1.5, 2.0]
    selected_d = [4.0, 4.0, 2.0, 2.0, 2.0]
    effort = [0.8, 0.8, 0.4, 0.4, 0.4]
    performance = [1.0, 1.0, score_last, score_last, score_last]
    rocof = [1.0, 1.0, rocof_last, rocof_last, rocof_last]
    rms = [10.0, 10.0, 6.0, 6.0, 6.0]
    energy = [100.0, 100.0, 40.0, 40.0, 40.0]
    rows = []
    for index, gamma in enumerate(gammas):
        rows.append(
            {
                "selector_type": SELECTOR,
                "SCR": scr,
                "disturbance_mag": disturbance,
                "gamma": gamma,
                "selected_J": 0.1,
                "selected_D": selected_d[index],
                "normalized_control_effort": effort[index],
                "performance_score": performance[index],
                "rocof_abs_max": rocof[index],
                "nadir_deviation": 0.01 + 0.01 * index,
                "settling_time_freq": 0.1 + 0.02 * index,
                "max_voltage_dev": 0.001,
                "max_current_proxy": 1.0 + 0.001 * index,
                "max_apparent_power_proxy": 1.0 + 0.001 * index,
                "max_post_disturbance_current_proxy": 1.0 + 0.001 * index,
                "max_post_disturbance_apparent_power": 1.0 + 0.001 * index,
                "max_active_power_excursion": 1.0,
                "max_reactive_power_excursion": rms[index],
                "rms_post_disturbance_current_proxy": rms[index],
                "rms_post_disturbance_apparent_power_proxy": rms[index],
                "post_disturbance_effort_energy_proxy": energy[index],
            }
        )
    return pd.DataFrame(rows)


def _surrogate_df() -> pd.DataFrame:
    base = _lookup_df().rename(
        columns={
            "performance_score": "true_performance_score",
            "rocof_abs_max": "true_rocof_abs_max",
            "normalized_control_effort": "true_normalized_control_effort",
            "rms_post_disturbance_current_proxy": "true_rms_post_disturbance_current_proxy",
            "rms_post_disturbance_apparent_power_proxy": "true_rms_post_disturbance_apparent_power_proxy",
            "post_disturbance_effort_energy_proxy": "true_post_disturbance_effort_energy_proxy",
            "max_current_proxy": "true_max_current_proxy",
            "max_apparent_power_proxy": "true_max_apparent_power_proxy",
        }
    )
    base["validation_protocol"] = "leave_one_scenario_out"
    base["model_config_id"] = "random_forest__base_features"
    base["model_name"] = "random_forest"
    base["feature_set_name"] = "base_features"
    base["model_role"] = "primary"
    base["action_changed_vs_gamma_1"] = base["gamma"] >= 1.25
    return base


def _support_matrix_df() -> pd.DataFrame:
    rows = [
        ("max_current_proxy", "absolute_magnitude_proxies", "no_support", "appendix_only"),
        ("max_apparent_power_proxy", "absolute_magnitude_proxies", "no_support", "appendix_only"),
        ("max_post_disturbance_current_proxy", "absolute_magnitude_proxies", "no_support", "appendix_only"),
        ("max_post_disturbance_apparent_power", "absolute_magnitude_proxies", "no_support", "appendix_only"),
        ("max_active_power_excursion", "incremental_transient_proxies", "no_support", "appendix_only"),
        ("max_reactive_power_excursion", "incremental_transient_proxies", "partial_support", "supporting_evidence"),
        ("rms_post_disturbance_current_proxy", "incremental_transient_proxies", "strong_support", "main_claim"),
        ("rms_post_disturbance_apparent_power_proxy", "incremental_transient_proxies", "strong_support", "main_claim"),
        ("post_disturbance_effort_energy_proxy", "cumulative_energy_proxies", "strong_support", "main_claim"),
    ]
    return pd.DataFrame(
        [
            {
                "proxy_name": proxy,
                "category": category,
                "overall_proxy_rocof_correlation": -0.8,
                "overall_proxy_effort_correlation": 0.8,
                "conflict_group_count": 1,
                "total_group_count": 1,
                "support_ratio": 1.0 if support != "no_support" else 0.0,
                "selected_action_gamma_trend": "synthetic",
                "final_support_level": support,
                "recommended_paper_usage": usage,
            }
            for proxy, category, support, usage in rows
        ]
    )


def _write_run_inputs(tmp_path: Path) -> tuple[GammaRelationshipAnalysisConfig, list[Path]]:
    lookup = _lookup_df()
    support = _support_matrix_df()
    surrogate = _surrogate_df()
    minimal_action = pd.DataFrame(
        [
            {
                "summary_scope": "selector_scenario",
                "selector_type": SELECTOR,
                "gamma_count": 5,
                "unique_selected_actions": 2,
            }
        ]
    )
    pairwise = pd.DataFrame(
        [{"selector_type": SELECTOR, "SCR": 2.0, "disturbance_mag": 0.02, "gamma": 2.0}]
    )
    effort = lookup.rename(columns={"gamma": "policy_gamma"})
    trends = pd.DataFrame(
        [
            {
                "selector_type": SELECTOR,
                "policy_gamma": 2.0,
                "proxy_name": "post_disturbance_effort_energy_proxy",
                "category": "cumulative_energy_proxies",
            }
        ]
    )
    gamma_sensitive = lookup[
        ["SCR", "disturbance_mag", "gamma", "selector_type", "selected_J", "selected_D"]
    ]
    physical_selected = lookup.rename(columns={"gamma": "policy_gamma"})
    physical_trace = lookup.rename(
        columns={"selected_J": "J", "selected_D": "D"}
    )

    paths = {
        "gamma_sensitive": _write_csv(tmp_path / "gamma_sensitive_schedules.csv", gamma_sensitive),
        "lookup": _write_csv(tmp_path / "gamma_tradeoff_evaluated_results.csv", lookup),
        "pairwise": _write_csv(tmp_path / "gamma_tradeoff_pairwise_vs_gamma1.csv", pairwise),
        "action": _write_csv(tmp_path / "gamma_tradeoff_action_sensitivity_summary.csv", minimal_action),
        "effort": _write_csv(tmp_path / "effort_reserve_selected_action_surface.csv", effort),
        "physical_selected": _write_csv(tmp_path / "physical_effort_selected_action_surface.csv", physical_selected),
        "physical_trace": _write_csv(tmp_path / "physical_effort_trace_metrics.csv", physical_trace),
        "trends": _write_csv(tmp_path / "physical_proxy_selected_action_trends_by_gamma.csv", trends),
        "support": _write_csv(tmp_path / "physical_proxy_tradeoff_support_matrix.csv", support),
        "surrogate": _write_csv(tmp_path / "surrogate_gamma_evaluated_results.csv", surrogate),
        "surrogate_tradeoff": _write_csv(tmp_path / "surrogate_gamma_tradeoff_summary_by_model_selector_gamma.csv", pd.DataFrame([{"validation_protocol": "leave_one_scenario_out", "model_config_id": "random_forest__base_features", "selector_type": SELECTOR, "gamma": 2.0}])),
        "surrogate_proxy": _write_csv(tmp_path / "surrogate_gamma_physical_proxy_summary.csv", pd.DataFrame([{"validation_protocol": "leave_one_scenario_out", "model_config_id": "random_forest__base_features", "selector_type": SELECTOR, "gamma": 2.0}])),
    }
    claim_md = tmp_path / "physical_proxy_final_claim_recommendation.md"
    claim_md.write_text("synthetic claim recommendation", encoding="utf-8")
    surrogate_md = tmp_path / "surrogate_gamma_robustness_key_findings.md"
    surrogate_md.write_text("synthetic surrogate findings", encoding="utf-8")
    out = tmp_path / "out"
    config = GammaRelationshipAnalysisConfig(
        gamma_sensitive_schedules_csv=paths["gamma_sensitive"],
        gamma_tradeoff_evaluated_results_csv=paths["lookup"],
        gamma_tradeoff_pairwise_vs_gamma1_csv=paths["pairwise"],
        gamma_tradeoff_action_sensitivity_summary_csv=paths["action"],
        effort_reserve_selected_action_surface_csv=paths["effort"],
        physical_effort_selected_action_surface_csv=paths["physical_selected"],
        physical_effort_trace_metrics_csv=paths["physical_trace"],
        physical_proxy_selected_action_trends_by_gamma_csv=paths["trends"],
        physical_proxy_tradeoff_support_matrix_csv=paths["support"],
        physical_proxy_final_claim_recommendation_md=claim_md,
        surrogate_gamma_evaluated_results_csv=paths["surrogate"],
        surrogate_gamma_tradeoff_summary_csv=paths["surrogate_tradeoff"],
        surrogate_gamma_physical_proxy_summary_csv=paths["surrogate_proxy"],
        surrogate_gamma_robustness_key_findings_md=surrogate_md,
        source_manifest_csv=out / "manifest.csv",
        action_transition_summary_csv=out / "transition_summary.csv",
        action_transition_by_selector_scenario_csv=out / "transition.csv",
        action_monotonicity_summary_csv=out / "monotonicity.csv",
        performance_slope_summary_csv=out / "performance.csv",
        proxy_slope_summary_csv=out / "proxy.csv",
        threshold_knee_summary_csv=out / "knee.csv",
        mediation_summary_csv=out / "mediation.csv",
        regime_summary_by_scr_disturbance_csv=out / "regime.csv",
        proxy_category_relationship_summary_csv=out / "proxy_category.csv",
        surrogate_relationship_consistency_csv=out / "surrogate.csv",
        key_findings_md=out / "findings.md",
        gamma_relationship_analysis_md=out / "gamma_doc.md",
        final_claim_evidence_matrix_md=out / "claims.md",
        final_storyline_md=out / "storyline.md",
        result_boundaries_md=out / "boundaries.md",
        surrogate_evidence_audit_md=out / "surrogate_audit.md",
        decision_log_md=out / "decision_log.md",
    )
    input_paths = list(paths.values()) + [claim_md, surrogate_md]
    return config, input_paths


def _write_csv(path: Path, df: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def _row_for(rows: list[dict[str, object]], **criteria: object) -> dict[str, object]:
    for row in rows:
        if all(row.get(key) == value for key, value in criteria.items()):
            return row
    raise AssertionError(f"No row found for criteria {criteria}")
