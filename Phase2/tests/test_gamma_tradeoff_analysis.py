from pathlib import Path

import pandas as pd
import pytest

from vsm_sim.gamma_tradeoff_analysis import (
    CONSTRAINT_ONLY,
    COUPLED_GAMMA,
    GAMMA_EFFORT_BUDGET,
    GAMMA_PARETO_PREFERENCE,
    GAMMA_RISK_EFFORT_LINEAR,
    POLICY_ONLY,
    GammaTradeoffAnalysisConfig,
    build_gamma_tradeoff_ablation_results,
    build_pairwise_vs_gamma1,
    build_selector_comparison,
    load_gamma_tradeoff_input_tables,
    materialize_gamma_tradeoff_rows,
    risk_effort_and_pareto_identical_actions,
    run_gamma_tradeoff_analysis,
    summarize_tradeoff_rows,
)


SELECTORS = (
    GAMMA_RISK_EFFORT_LINEAR,
    GAMMA_EFFORT_BUDGET,
    GAMMA_PARETO_PREFERENCE,
)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _schedule_row(
    *,
    selector: str = GAMMA_RISK_EFFORT_LINEAR,
    gamma: float = 1.0,
    j_value: float = 0.2,
    d_value: float = 4.0,
    fallback_used: bool = False,
) -> dict[str, object]:
    return {
        "SCR": 2.0,
        "disturbance_mag": 0.02,
        "gamma": gamma,
        "selector_type": selector,
        "selected_J": j_value,
        "selected_D": d_value,
        "selected_performance_score": 0.1 if j_value == 0.2 else 0.2,
        "selected_overall_safe": "true",
        "selected_violation_count": 0,
        "selected_total_violation_severity": 0.0,
        "selected_worst_violation_name": "",
        "normalized_performance_score": 0.0 if j_value == 0.2 else 1.0,
        "normalized_safety_risk": 0.2,
        "normalized_control_effort": 1.0 if j_value == 0.2 else 0.0,
        "selection_score": 0.0,
        "fallback_used": "true" if fallback_used else "false",
        "fallback_reason": "synthetic fallback" if fallback_used else "",
    }


def _sweep_row(
    *,
    j_value: float = 0.2,
    d_value: float = 4.0,
    score: float = 0.1,
    rocof: float = 0.8,
) -> dict[str, object]:
    return {
        "case_id": f"case_J_{j_value}_D_{d_value}",
        "SCR": 2.0,
        "disturbance_mag": 0.02,
        "J": j_value,
        "D": d_value,
        "score": score,
        "rocof_abs_max": rocof,
        "nadir": 49.9,
        "nadir_deviation": 0.1 if j_value == 0.2 else 0.05,
        "freq_peak": 50.01,
        "settling_time_freq": 0.5 if j_value == 0.2 else 0.25,
        "settling_time_voltage": 0.0,
        "max_voltage_dev": 0.02 if j_value == 0.2 else 0.01,
        "steady_state_error_freq": 0.0,
        "steady_state_error_voltage": 0.0,
        "status": "success",
        "raw_json_path": f"raw_J_{j_value}_D_{d_value}.json",
    }


def _schedule_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for selector in SELECTORS:
        rows.append(_schedule_row(selector=selector, gamma=1.0, j_value=0.2, d_value=4.0))
        rows.append(_schedule_row(selector=selector, gamma=2.0, j_value=0.1, d_value=2.0))
    return rows


def _sweep_rows() -> list[dict[str, object]]:
    return [
        _sweep_row(j_value=0.2, d_value=4.0, score=0.1, rocof=0.8),
        _sweep_row(j_value=0.1, d_value=2.0, score=0.2, rocof=0.4),
    ]


def _config(
    tmp_path: Path,
    *,
    schedule_rows: list[dict[str, object]] | None = None,
    sweep_rows: list[dict[str, object]] | None = None,
) -> GammaTradeoffAnalysisConfig:
    schedules = _write_csv(tmp_path / "gamma_sensitive_schedules.csv", schedule_rows or _schedule_rows())
    candidates = _write_csv(
        tmp_path / "gamma_sensitive_schedule_candidates.csv",
        [{"selector_type": GAMMA_RISK_EFFORT_LINEAR, "rank": 1}],
    )
    action_input = _write_csv(
        tmp_path / "gamma_sensitive_action_sensitivity_summary.csv",
        [{"selector_type": GAMMA_RISK_EFFORT_LINEAR, "gamma_changed_action": "true"}],
    )
    sweep = _write_csv(tmp_path / "closed_loop_jd_sweep_summary.csv", sweep_rows or _sweep_rows())
    out = tmp_path / "out"
    return GammaTradeoffAnalysisConfig(
        schedules_csv=schedules,
        candidates_csv=candidates,
        action_sensitivity_input_csv=action_input,
        closed_loop_jd_sweep_summary_csv=sweep,
        gammas=(1.0, 2.0),
        selector_types=SELECTORS,
        source_manifest_csv=out / "source_manifest.csv",
        evaluated_results_csv=out / "evaluated.csv",
        constraint_details_csv=out / "details.csv",
        ablation_results_csv=out / "ablation.csv",
        summary_by_selector_gamma_csv=out / "summary_selector_gamma.csv",
        summary_by_selector_gamma_ablation_csv=out / "summary_selector_gamma_ablation.csv",
        summary_by_scr_gamma_ablation_csv=out / "summary_scr_gamma_ablation.csv",
        summary_by_disturbance_gamma_ablation_csv=out
        / "summary_disturbance_gamma_ablation.csv",
        pairwise_vs_gamma1_csv=out / "pairwise.csv",
        action_sensitivity_summary_csv=out / "action_sensitivity.csv",
        selector_comparison_csv=out / "selector_comparison.csv",
        key_findings_md=out / "findings.md",
        ablation_doc_md=out / "doc.md",
    )


def test_loads_gamma_sensitive_schedules(tmp_path: Path) -> None:
    config = _config(tmp_path)

    tables = load_gamma_tradeoff_input_tables(config)

    assert len(tables.schedule_rows) == 6
    assert tables.score_column == "score"
    assert {row["source_role"] for row in tables.source_manifest_rows} == {
        "step5c_selected_gamma_sensitive_schedules",
        "step5c_gamma_sensitive_schedule_candidates",
        "step5c_action_sensitivity_summary",
        "existing_reduced_order_closed_loop_sweep_metrics",
    }


def test_joins_selected_jd_to_dynamic_metrics(tmp_path: Path) -> None:
    config = _config(tmp_path)
    tables = load_gamma_tradeoff_input_tables(config)

    evaluated, details = materialize_gamma_tradeoff_rows(
        schedule_rows=tables.schedule_rows,
        sweep_rows=tables.sweep_rows,
        score_column=tables.score_column,
    )

    first = evaluated[0]
    assert first["performance_score"] == pytest.approx(0.1)
    assert first["rocof_abs_max"] == pytest.approx(0.8)
    assert first["dynamic_metrics_found"] is True
    assert details


def test_detects_missing_dynamic_result_rows_clearly() -> None:
    schedule_rows = [
        _schedule_row(gamma=1.0, j_value=0.2, d_value=4.0),
        _schedule_row(gamma=2.0, j_value=0.15, d_value=3.0),
    ]

    evaluated, details = materialize_gamma_tradeoff_rows(
        schedule_rows=schedule_rows,
        sweep_rows=_sweep_rows(),
        score_column="score",
    )

    missing = evaluated[1]
    assert missing["dynamic_metrics_found"] is False
    assert "No exact dynamic result" in missing["missing_dynamic_metrics_reason"]
    assert len(details) > 0


def test_reevaluates_safety_using_safety_module() -> None:
    schedule_rows = [
        _schedule_row(gamma=1.0, j_value=0.2, d_value=4.0),
        _schedule_row(gamma=2.0, j_value=0.2, d_value=4.0),
    ]

    evaluated, _ = materialize_gamma_tradeoff_rows(
        schedule_rows=schedule_rows,
        sweep_rows=_sweep_rows(),
        score_column="score",
    )

    assert evaluated[0]["evaluated_overall_safe"] is True
    assert evaluated[1]["evaluated_overall_safe"] is False
    assert evaluated[1]["evaluated_worst_violation_name"] in {
        "proxy_rocof_abs_max",
        "proxy_J_effort",
    }


def test_creates_one_evaluated_row_per_schedule_row(tmp_path: Path) -> None:
    config = _config(tmp_path)
    tables = load_gamma_tradeoff_input_tables(config)

    evaluated, _ = materialize_gamma_tradeoff_rows(
        schedule_rows=tables.schedule_rows,
        sweep_rows=tables.sweep_rows,
        score_column=tables.score_column,
    )

    assert len(evaluated) == len(tables.schedule_rows)


def test_computes_normalized_j_d_and_control_effort(tmp_path: Path) -> None:
    config = _config(tmp_path)
    tables = load_gamma_tradeoff_input_tables(config)
    evaluated, _ = materialize_gamma_tradeoff_rows(
        schedule_rows=tables.schedule_rows,
        sweep_rows=tables.sweep_rows,
        score_column=tables.score_column,
    )

    baseline = evaluated[0]
    conservative = evaluated[1]
    assert baseline["normalized_J_position"] == pytest.approx(1.0)
    assert baseline["normalized_D_position"] == pytest.approx(1.0)
    assert baseline["normalized_control_effort"] == pytest.approx(1.0)
    assert conservative["normalized_control_effort"] == pytest.approx(0.0)


def test_detects_action_changed_vs_gamma_one(tmp_path: Path) -> None:
    config = _config(tmp_path)
    tables = load_gamma_tradeoff_input_tables(config)
    evaluated, _ = materialize_gamma_tradeoff_rows(
        schedule_rows=tables.schedule_rows,
        sweep_rows=tables.sweep_rows,
        score_column=tables.score_column,
    )

    assert evaluated[0]["action_changed_vs_gamma_1"] is False
    assert evaluated[1]["action_changed_vs_gamma_1"] is True
    assert evaluated[1]["same_action_as_gamma_1"] is False


def test_detects_dynamic_response_can_differ_vs_gamma_one(tmp_path: Path) -> None:
    config = _config(tmp_path)
    tables = load_gamma_tradeoff_input_tables(config)
    evaluated, _ = materialize_gamma_tradeoff_rows(
        schedule_rows=tables.schedule_rows,
        sweep_rows=tables.sweep_rows,
        score_column=tables.score_column,
    )

    assert evaluated[1]["dynamic_response_can_differ_vs_gamma_1"] is True
    assert evaluated[1]["dynamic_response_changed_vs_gamma_1"] is True


def test_creates_constraint_only_ablation() -> None:
    rows = build_gamma_tradeoff_ablation_results(
        schedule_rows=_schedule_rows(),
        sweep_rows=_sweep_rows(),
        score_column="score",
    )

    target = next(
        row
        for row in rows
        if row["ablation_mode"] == CONSTRAINT_ONLY
        and row["selector_type"] == GAMMA_RISK_EFFORT_LINEAR
        and row["gamma"] == 2.0
    )
    assert target["policy_gamma"] == pytest.approx(1.0)
    assert target["evaluation_gamma"] == pytest.approx(2.0)
    assert target["selected_J"] == pytest.approx(0.2)


def test_creates_policy_only_ablation() -> None:
    rows = build_gamma_tradeoff_ablation_results(
        schedule_rows=_schedule_rows(),
        sweep_rows=_sweep_rows(),
        score_column="score",
    )

    target = next(
        row
        for row in rows
        if row["ablation_mode"] == POLICY_ONLY
        and row["selector_type"] == GAMMA_RISK_EFFORT_LINEAR
        and row["gamma"] == 2.0
    )
    assert target["policy_gamma"] == pytest.approx(2.0)
    assert target["evaluation_gamma"] == pytest.approx(1.0)
    assert target["selected_J"] == pytest.approx(0.1)


def test_creates_coupled_gamma_ablation() -> None:
    rows = build_gamma_tradeoff_ablation_results(
        schedule_rows=_schedule_rows(),
        sweep_rows=_sweep_rows(),
        score_column="score",
    )

    target = next(
        row
        for row in rows
        if row["ablation_mode"] == COUPLED_GAMMA
        and row["selector_type"] == GAMMA_RISK_EFFORT_LINEAR
        and row["gamma"] == 2.0
    )
    assert target["policy_gamma"] == pytest.approx(2.0)
    assert target["evaluation_gamma"] == pytest.approx(2.0)
    assert target["selected_J"] == pytest.approx(0.1)


def test_pairwise_delta_vs_gamma_one_computation() -> None:
    ablation = build_gamma_tradeoff_ablation_results(
        schedule_rows=_schedule_rows(),
        sweep_rows=_sweep_rows(),
        score_column="score",
    )

    pairwise = build_pairwise_vs_gamma1(ablation)

    policy = next(
        row
        for row in pairwise
        if row["selector_type"] == GAMMA_RISK_EFFORT_LINEAR
        and row["ablation_mode"] == POLICY_ONLY
        and row["gamma"] == 2.0
    )
    constraint = next(
        row
        for row in pairwise
        if row["selector_type"] == GAMMA_RISK_EFFORT_LINEAR
        and row["ablation_mode"] == CONSTRAINT_ONLY
        and row["gamma"] == 2.0
    )
    assert policy["delta_performance_score"] == pytest.approx(0.1)
    assert policy["dynamic_response_changed"] is True
    assert constraint["delta_performance_score"] == pytest.approx(0.0)
    assert constraint["dynamic_response_changed"] is False


def test_summary_by_selector_gamma(tmp_path: Path) -> None:
    config = _config(tmp_path)
    tables = load_gamma_tradeoff_input_tables(config)
    evaluated, _ = materialize_gamma_tradeoff_rows(
        schedule_rows=tables.schedule_rows,
        sweep_rows=tables.sweep_rows,
        score_column=tables.score_column,
    )

    summary = summarize_tradeoff_rows(
        evaluated,
        group_columns=("selector_type", "gamma"),
        output_columns=("selector_type", "gamma", "row_count", "safe_case_ratio"),
    )

    assert len(summary) == 6
    assert summary[0]["row_count"] == 1


def test_summary_by_selector_gamma_ablation() -> None:
    ablation = build_gamma_tradeoff_ablation_results(
        schedule_rows=_schedule_rows(),
        sweep_rows=_sweep_rows(),
        score_column="score",
    )

    summary = summarize_tradeoff_rows(
        ablation,
        group_columns=("selector_type", "gamma", "ablation_mode"),
        output_columns=(
            "selector_type",
            "gamma",
            "ablation_mode",
            "row_count",
            "safe_case_ratio",
        ),
    )

    assert len(summary) == 18
    assert {row["ablation_mode"] for row in summary} == {
        CONSTRAINT_ONLY,
        POLICY_ONLY,
        COUPLED_GAMMA,
    }


def test_detects_identical_actions_between_risk_effort_and_pareto(tmp_path: Path) -> None:
    config = _config(tmp_path)
    tables = load_gamma_tradeoff_input_tables(config)
    evaluated, _ = materialize_gamma_tradeoff_rows(
        schedule_rows=tables.schedule_rows,
        sweep_rows=tables.sweep_rows,
        score_column=tables.score_column,
    )
    summary = summarize_tradeoff_rows(
        evaluated,
        group_columns=("selector_type", "gamma"),
        output_columns=(
            "selector_type",
            "gamma",
            "row_count",
            "mean_performance_score",
            "mean_total_violation_severity",
            "safe_case_ratio",
            "mean_normalized_control_effort",
            "action_change_rate_vs_gamma_1",
        ),
    )

    comparison = build_selector_comparison(evaluated, summary)

    assert risk_effort_and_pareto_identical_actions(evaluated) is True
    assert any(
        row["risk_effort_and_pareto_identical_actions_all_groups"] is True
        for row in comparison
    )


def test_input_files_are_not_mutated_and_outputs_are_protected(tmp_path: Path) -> None:
    config = _config(tmp_path)
    input_paths = [
        Path(config.schedules_csv),
        Path(config.candidates_csv),
        Path(config.action_sensitivity_input_csv),
        Path(config.closed_loop_jd_sweep_summary_csv),
    ]
    before = {path: path.read_bytes() for path in input_paths}

    result = run_gamma_tradeoff_analysis(config)

    assert len(result.evaluated_result_rows) == 6
    assert {path: path.read_bytes() for path in input_paths} == before

    protected = _config(tmp_path / "protected")
    existing_output = Path(protected.evaluated_results_csv)
    existing_output.parent.mkdir(parents=True)
    existing_output.write_text("do not overwrite", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_gamma_tradeoff_analysis(protected)
    assert existing_output.read_text(encoding="utf-8") == "do not overwrite"
