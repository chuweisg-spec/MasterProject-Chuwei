from pathlib import Path

import pandas as pd
import pytest

from vsm_sim.physical_proxy_synthesis import (
    ABSOLUTE_MAGNITUDE,
    CUMULATIVE_ENERGY,
    INCREMENTAL_TRANSIENT,
    SUPPORTS_TRADEOFF,
    PhysicalProxySynthesisConfig,
    assign_final_support_level,
    build_extended_correlation_summary,
    build_extended_pareto_conflict_summary,
    build_proxy_taxonomy_rows,
    build_selected_action_gamma_trends,
    build_tradeoff_support_matrix,
    classify_proxy_category,
    classify_support_direction,
    run_physical_proxy_synthesis,
)


def test_proxy_taxonomy_classification() -> None:
    taxonomy = build_proxy_taxonomy_rows()

    assert len(taxonomy) == 9
    assert classify_proxy_category("max_current_proxy") == ABSOLUTE_MAGNITUDE
    assert classify_proxy_category("max_active_power_excursion") == INCREMENTAL_TRANSIENT
    assert (
        classify_proxy_category("post_disturbance_effort_energy_proxy")
        == CUMULATIVE_ENERGY
    )


def test_near_zero_variance_proxy_is_uninformative() -> None:
    rows = [
        _metric_row("low", effort=1.0, rocof=3.0, score=3.0, current=10.0),
        _metric_row("mid", effort=2.0, rocof=2.0, score=2.0, current=10.0),
        _metric_row("high", effort=3.0, rocof=1.0, score=1.0, current=10.0),
    ]

    summary = build_extended_correlation_summary(trace_rows=rows)
    current = _row_for(summary, proxy_name="max_current_proxy", scope="overall")

    assert current["proxy_variance_status"] == "near_zero_variance"
    assert current["support_direction"] == "neutral_or_uninformative"
    assert current["conflict_flag"] is False


def test_proxy_rocof_correlation_support_direction() -> None:
    assert (
        classify_support_direction(
            corr_proxy_rocof=-0.8,
            corr_proxy_performance=-0.7,
            proxy_variance_status="ok",
        )
        == SUPPORTS_TRADEOFF
    )
    assert (
        classify_support_direction(
            corr_proxy_rocof=0.8,
            corr_proxy_performance=0.7,
            proxy_variance_status="ok",
        )
        == "contradicts_tradeoff"
    )
    assert (
        classify_support_direction(
            corr_proxy_rocof=0.02,
            corr_proxy_performance=-0.02,
            proxy_variance_status="ok",
        )
        == "neutral_or_uninformative"
    )


def test_extended_pareto_conflict_summary_generation() -> None:
    rows = [
        _metric_row("low", effort=1.0, rocof=3.0, score=3.0),
        _metric_row("mid", effort=2.0, rocof=2.0, score=2.0),
        _metric_row("high", effort=3.0, rocof=1.0, score=1.0),
    ]

    pareto = build_extended_pareto_conflict_summary(trace_rows=rows)
    energy = _row_for(
        pareto,
        proxy_name="post_disturbance_effort_energy_proxy",
        SCR=2.0,
        disturbance_mag=0.02,
    )

    assert energy["candidate_count"] == 3
    assert energy["conflict_flag"] is True
    assert energy["support_direction"] == SUPPORTS_TRADEOFF
    assert energy["best_dynamic_safety_action"] == "(0.3, 3)"
    assert energy["lowest_proxy_effort_action"] == "(0.1, 1)"


def test_selected_action_gamma_trend_calculation() -> None:
    selected = [
        _selected_row(gamma=1.0, effort=3.0, rocof=1.0),
        _selected_row(gamma=2.0, effort=1.0, rocof=3.0),
    ]

    trends = build_selected_action_gamma_trends(selected_rows=selected)
    energy_gamma_2 = _row_for(
        trends,
        selector_type="selector",
        policy_gamma=2.0,
        proxy_name="post_disturbance_effort_energy_proxy",
    )

    assert energy_gamma_2["monotonic_trend_with_gamma"] == "monotonic_nonincreasing"
    assert energy_gamma_2["gamma_induced_lower_jd_effort"] is True
    assert energy_gamma_2["gamma_induced_lower_jd_effort_also_lowers_proxy"] is True
    assert energy_gamma_2["gamma_induced_lower_jd_effort_worsens_rocof"] is True


def test_support_matrix_final_support_level_assignment() -> None:
    assert (
        assign_final_support_level(
            proxy_variance_status="ok",
            support_ratio=1.0,
            contradict_ratio=0.0,
            overall_effort_correlation=0.9,
            selected_support_ratio=1.0,
        )
        == "strong_support"
    )

    rows = [
        _metric_row("low", effort=1.0, rocof=3.0, score=3.0),
        _metric_row("mid", effort=2.0, rocof=2.0, score=2.0),
        _metric_row("high", effort=3.0, rocof=1.0, score=1.0),
    ]
    selected = [
        _selected_row(gamma=1.0, effort=3.0, rocof=1.0),
        _selected_row(gamma=2.0, effort=1.0, rocof=3.0),
    ]

    correlations = build_extended_correlation_summary(
        trace_rows=rows,
        selected_rows=selected,
    )
    pareto = build_extended_pareto_conflict_summary(trace_rows=rows)
    trends = build_selected_action_gamma_trends(selected_rows=selected)
    matrix = build_tradeoff_support_matrix(
        extended_correlation_rows=correlations,
        extended_pareto_rows=pareto,
        selected_action_trend_rows=trends,
    )
    energy = _row_for(matrix, proxy_name="post_disturbance_effort_energy_proxy")

    assert energy["final_support_level"] == "strong_support"
    assert energy["recommended_paper_usage"] == "main_claim"


def test_input_files_are_not_mutated(tmp_path: Path) -> None:
    input_paths = _write_synthesis_inputs(tmp_path)
    before = {path: path.read_bytes() for path in input_paths}
    out = tmp_path / "out"
    config = PhysicalProxySynthesisConfig(
        physical_effort_trace_metrics_csv=tmp_path / "physical_effort_trace_metrics.csv",
        physical_effort_candidate_surface_csv=(
            tmp_path / "physical_effort_candidate_surface.csv"
        ),
        physical_effort_selected_action_surface_csv=(
            tmp_path / "physical_effort_selected_action_surface.csv"
        ),
        physical_effort_correlation_summary_csv=(
            tmp_path / "physical_effort_correlation_summary.csv"
        ),
        physical_effort_pareto_conflict_summary_csv=(
            tmp_path / "physical_effort_pareto_conflict_summary.csv"
        ),
        physical_effort_comparison_with_normalized_effort_csv=(
            tmp_path / "physical_effort_comparison_with_normalized_effort.csv"
        ),
        gamma_tradeoff_evaluated_results_csv=(
            tmp_path / "gamma_tradeoff_evaluated_results.csv"
        ),
        effort_reserve_candidate_surface_csv=(
            tmp_path / "effort_reserve_candidate_surface.csv"
        ),
        physical_proxy_taxonomy_csv=out / "physical_proxy_taxonomy.csv",
        physical_proxy_extended_correlation_summary_csv=out / "correlation.csv",
        physical_proxy_extended_pareto_conflict_summary_csv=out / "pareto.csv",
        physical_proxy_selected_action_trends_by_gamma_csv=out / "trends.csv",
        physical_proxy_tradeoff_support_matrix_csv=out / "support.csv",
        physical_proxy_final_claim_recommendation_md=out / "claim.md",
        physical_proxy_synthesis_doc_md=out / "doc.md",
    )

    result = run_physical_proxy_synthesis(config)

    assert len(result.taxonomy_rows) == 9
    assert len(result.support_matrix_rows) == 9
    assert (out / "support.csv").exists()
    assert {path: path.read_bytes() for path in input_paths} == before

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_physical_proxy_synthesis(config)


def _metric_row(
    case_id: str,
    *,
    effort: float,
    rocof: float,
    score: float,
    current: float | None = None,
) -> dict[str, object]:
    current_value = effort if current is None else current
    return {
        "case_id": case_id,
        "SCR": 2.0,
        "disturbance_mag": 0.02,
        "J": round(effort / 10.0, 6),
        "D": effort,
        "performance_score": score,
        "rocof_abs_max": rocof,
        "nadir_deviation": 0.1,
        "normalized_control_effort": effort,
        "max_current_proxy": current_value,
        "max_apparent_power_proxy": current_value,
        "max_post_disturbance_current_proxy": current_value,
        "max_post_disturbance_apparent_power": current_value,
        "max_active_power_excursion": effort,
        "max_reactive_power_excursion": effort,
        "rms_post_disturbance_current_proxy": effort,
        "rms_post_disturbance_apparent_power_proxy": effort,
        "post_disturbance_effort_energy_proxy": effort,
        "trace_metric_status": "computed",
        "raw_trace_found": True,
    }


def _selected_row(
    *,
    gamma: float,
    effort: float,
    rocof: float,
) -> dict[str, object]:
    row = _metric_row(
        f"selected_{gamma}",
        effort=effort,
        rocof=rocof,
        score=rocof,
    )
    return {
        **row,
        "selector_type": "selector",
        "policy_gamma": gamma,
        "selected_J": row["J"],
        "selected_D": row["D"],
        "dynamic_metrics_found": True,
    }


def _write_synthesis_inputs(tmp_path: Path) -> list[Path]:
    trace_rows = pd.DataFrame(
        [
            _metric_row("low", effort=1.0, rocof=3.0, score=3.0),
            _metric_row("mid", effort=2.0, rocof=2.0, score=2.0),
            _metric_row("high", effort=3.0, rocof=1.0, score=1.0),
        ]
    )
    selected_rows = pd.DataFrame(
        [
            _selected_row(gamma=1.0, effort=3.0, rocof=1.0),
            _selected_row(gamma=2.0, effort=1.0, rocof=3.0),
        ]
    )
    minimal = pd.DataFrame([{"source": "synthetic"}])
    paths = [
        _write_csv(tmp_path / "physical_effort_trace_metrics.csv", trace_rows),
        _write_csv(tmp_path / "physical_effort_candidate_surface.csv", trace_rows),
        _write_csv(tmp_path / "physical_effort_selected_action_surface.csv", selected_rows),
        _write_csv(tmp_path / "physical_effort_correlation_summary.csv", minimal),
        _write_csv(tmp_path / "physical_effort_pareto_conflict_summary.csv", minimal),
        _write_csv(
            tmp_path / "physical_effort_comparison_with_normalized_effort.csv",
            minimal,
        ),
        _write_csv(tmp_path / "gamma_tradeoff_evaluated_results.csv", minimal),
        _write_csv(tmp_path / "effort_reserve_candidate_surface.csv", minimal),
    ]
    return paths


def _write_csv(path: Path, df: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def _row_for(rows: list[dict[str, object]], **criteria: object) -> dict[str, object]:
    for row in rows:
        if all(row.get(key) == value for key, value in criteria.items()):
            return row
    raise AssertionError(f"No row found for criteria {criteria}")
