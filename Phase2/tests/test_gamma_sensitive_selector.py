import copy

import pandas as pd
import pytest

from vsm_sim.gamma_sensitive_selector import (
    DEFAULT_SELECTOR_TYPES,
    GAMMA_EFFORT_BUDGET,
    GAMMA_PARETO_PREFERENCE,
    GAMMA_RISK_EFFORT_LINEAR,
    build_action_sensitivity_summary,
    generate_gamma_sensitive_schedule_tables,
    select_gamma_sensitive_candidate,
)


def _row(case_id: str, score: float, **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "case_id": case_id,
        "SCR": 2.0,
        "disturbance_mag": 0.02,
        "J": 0.10,
        "D": 2.0,
        "score": score,
        "rocof_abs_max": 0.3,
        "nadir": 49.9,
        "max_voltage_dev": 0.02,
        "settling_time_freq": 0.5,
        "status": "success",
    }
    row.update(overrides)
    return row


def _two_action_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            _row(
                "aggressive",
                0.0,
                J=0.20,
                D=4.0,
                rocof_abs_max=0.99,
            ),
            _row("conservative", 0.2, J=0.10, D=2.0, rocof_abs_max=0.3),
        ]
    )


def test_gamma_risk_effort_linear_changes_selection_when_tradeoff_warrants() -> None:
    df = _two_action_frame()

    low_gamma = select_gamma_sensitive_candidate(
        df,
        gamma=1.0,
        selector_type=GAMMA_RISK_EFFORT_LINEAR,
    )
    high_gamma = select_gamma_sensitive_candidate(
        df,
        gamma=2.0,
        selector_type=GAMMA_RISK_EFFORT_LINEAR,
    )

    assert low_gamma.selected_candidate_id == "aggressive"
    assert high_gamma.selected_candidate_id == "conservative"


def test_gamma_risk_effort_linear_does_not_force_change_when_candidate_dominates() -> None:
    df = pd.DataFrame(
        [
            _row("dominant", 0.0, J=0.10, D=2.0, rocof_abs_max=0.2),
            _row("worse", 1.0, J=0.20, D=4.0, rocof_abs_max=0.8),
        ]
    )

    selected = [
        select_gamma_sensitive_candidate(
            df,
            gamma=gamma,
            selector_type=GAMMA_RISK_EFFORT_LINEAR,
        ).selected_candidate_id
        for gamma in (1.0, 2.0)
    ]

    assert selected == ["dominant", "dominant"]


def test_gamma_effort_budget_tightens_limits_as_gamma_increases() -> None:
    df = _two_action_frame()

    low_gamma = select_gamma_sensitive_candidate(
        df,
        gamma=1.0,
        selector_type=GAMMA_EFFORT_BUDGET,
    )
    high_gamma = select_gamma_sensitive_candidate(
        df,
        gamma=2.0,
        selector_type=GAMMA_EFFORT_BUDGET,
    )

    assert high_gamma.selected_candidate["J_effort_upper"] < low_gamma.selected_candidate["J_effort_upper"]
    assert high_gamma.selected_candidate["D_effort_upper"] < low_gamma.selected_candidate["D_effort_upper"]


def test_gamma_effort_budget_can_reject_high_effort_candidate_at_high_gamma() -> None:
    df = _two_action_frame()

    result = select_gamma_sensitive_candidate(
        df,
        gamma=2.0,
        selector_type=GAMMA_EFFORT_BUDGET,
    )

    assert result.selected_candidate_id == "conservative"
    aggressive = next(
        row for row in result.ranked_candidates if row["candidate_id"] == "aggressive"
    )
    assert aggressive["effort_admissible"] is False
    assert "effort budget" in aggressive["rejection_reason"]


def test_gamma_pareto_preference_identifies_nondominated_candidates() -> None:
    df = pd.DataFrame(
        [
            _row("best_performance", 0.0, J=0.20, D=4.0, rocof_abs_max=0.8),
            _row("low_risk_effort", 0.2, J=0.10, D=2.0, rocof_abs_max=0.3),
            _row("dominated", 0.3, J=0.10, D=4.0, rocof_abs_max=0.6),
        ]
    )

    result = select_gamma_sensitive_candidate(
        df,
        gamma=2.0,
        selector_type=GAMMA_PARETO_PREFERENCE,
    )

    by_id = {row["candidate_id"]: row for row in result.ranked_candidates}
    assert by_id["best_performance"]["is_pareto"] is True
    assert by_id["low_risk_effort"]["is_pareto"] is True
    assert by_id["dominated"]["is_pareto"] is False
    assert result.selected_candidate["pareto_front_size"] == 2


def test_gamma_pareto_preference_changes_weights_with_gamma() -> None:
    df = _two_action_frame()

    gamma_1 = select_gamma_sensitive_candidate(
        df,
        gamma=1.0,
        selector_type=GAMMA_PARETO_PREFERENCE,
    )
    gamma_2 = select_gamma_sensitive_candidate(
        df,
        gamma=2.0,
        selector_type=GAMMA_PARETO_PREFERENCE,
    )

    assert gamma_1.selected_candidate["performance_weight"] == pytest.approx(1.0)
    assert gamma_1.selected_candidate["safety_weight"] == pytest.approx(0.0)
    assert gamma_2.selected_candidate["performance_weight"] == pytest.approx(0.5)
    assert gamma_2.selected_candidate["safety_weight"] == pytest.approx(0.5)
    assert gamma_2.selected_candidate["effort_weight"] == pytest.approx(0.5)


def test_all_selectors_produce_one_selected_row_per_scr_disturbance_gamma() -> None:
    df = pd.DataFrame(
        [
            _row("g1_a", 0.0, SCR=2.0, disturbance_mag=0.02, J=0.20, D=4.0),
            _row("g1_b", 0.2, SCR=2.0, disturbance_mag=0.02, J=0.10, D=2.0),
            _row("g2_a", 0.0, SCR=3.0, disturbance_mag=0.05, J=0.20, D=4.0),
            _row("g2_b", 0.2, SCR=3.0, disturbance_mag=0.05, J=0.10, D=2.0),
        ]
    )

    schedules, _, _ = generate_gamma_sensitive_schedule_tables(
        df,
        gammas=(1.0, 2.0),
        selector_types=DEFAULT_SELECTOR_TYPES,
    )

    assert len(schedules) == 2 * 2 * len(DEFAULT_SELECTOR_TYPES)
    unique_keys = {
        (
            row["SCR"],
            row["disturbance_mag"],
            row["gamma"],
            row["selector_type"],
        )
        for row in schedules
    }
    assert len(unique_keys) == len(schedules)


def test_candidate_diagnostics_include_normalized_metrics_and_rank() -> None:
    df = _two_action_frame()

    _, candidates, _ = generate_gamma_sensitive_schedule_tables(
        df,
        gammas=(1.0,),
        selector_types=(GAMMA_RISK_EFFORT_LINEAR,),
    )

    assert len(candidates) == 2
    for field in {
        "normalized_performance_score",
        "normalized_safety_risk",
        "normalized_control_effort",
        "rank",
    }:
        assert field in candidates[0]
    assert {row["rank"] for row in candidates} == {1, 2}


def test_action_sensitivity_summary_detects_selected_action_changes() -> None:
    schedule_rows = [
        {
            "selector_type": "selector",
            "SCR": 2.0,
            "disturbance_mag": 0.02,
            "gamma": 1.0,
            "selected_J": 0.10,
            "selected_D": 2.0,
            "selected_candidate_id": "a",
        },
        {
            "selector_type": "selector",
            "SCR": 2.0,
            "disturbance_mag": 0.02,
            "gamma": 2.0,
            "selected_J": 0.20,
            "selected_D": 4.0,
            "selected_candidate_id": "b",
        },
    ]

    summary = build_action_sensitivity_summary(schedule_rows)

    assert summary[0]["gamma_changed_action"] is True
    assert summary[0]["unique_selected_action_count"] == 2
    assert summary[0]["dynamic_performance_can_differ_across_gamma"] is True


def test_input_dataframes_are_not_mutated() -> None:
    df = _two_action_frame()
    before = copy.deepcopy(df)

    select_gamma_sensitive_candidate(
        df,
        gamma=2.0,
        selector_type=GAMMA_RISK_EFFORT_LINEAR,
    )
    generate_gamma_sensitive_schedule_tables(
        df,
        gammas=(1.0,),
        selector_types=(GAMMA_EFFORT_BUDGET,),
    )

    pd.testing.assert_frame_equal(df, before)
