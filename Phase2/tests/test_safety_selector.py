import copy

import pytest

from vsm_sim.safety import SafetyConstraint
from vsm_sim.safety_selector import (
    BEST_PERFORMANCE_FALLBACK,
    HARD_CONSTRAINT_MODE,
    MINIMUM_VIOLATION_FALLBACK,
    MissingPerformanceScoreError,
    SOFT_PENALTY_MODE,
    rank_safety_candidates,
    select_safety_candidate,
)


def _candidate(case_id: str, score: float, **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "case_id": case_id,
        "J": 0.10,
        "D": 2.0,
        "SCR": 5.0,
        "disturbance_mag": 0.05,
        "rocof_abs_max": 0.5,
        "nadir": 49.8,
        "max_voltage_dev": 0.02,
        "settling_time_freq": 0.8,
        "score": score,
        "status": "success",
    }
    row.update(overrides)
    return row


def _rocof_constraint() -> list[SafetyConstraint]:
    return [
        SafetyConstraint(
            name="rocof_limit",
            metric_key="rocof_abs_max",
            direction="upper",
            base_limit=1.0,
        )
    ]


def test_hard_mode_selects_lowest_score_safe_candidate() -> None:
    result = select_safety_candidate(
        [
            _candidate("safe_high", 3.0),
            _candidate("safe_low", 1.5),
        ],
        selection_mode=HARD_CONSTRAINT_MODE,
    )

    assert result.selected_candidate_id == "safe_low"
    assert result.selected_performance_score == pytest.approx(1.5)
    assert result.selected_overall_safe is True
    assert result.fallback_used is False


def test_hard_mode_rejects_unsafe_low_score_when_safe_candidate_exists() -> None:
    result = select_safety_candidate(
        [
            _candidate("unsafe_fast", 0.1, rocof_abs_max=2.0),
            _candidate("safe_slower", 2.0),
        ],
        constraints=_rocof_constraint(),
        include_diagnostics=True,
    )

    assert result.selected_candidate_id == "safe_slower"
    assert result.selected_overall_safe is True
    assert result.safe_candidate_count == 1
    assert result.unsafe_candidate_count == 1
    assert result.rejected_candidate_count == 1
    assert result.ranked_candidates is not None
    assert result.ranked_candidates[1]["candidate_id"] == "unsafe_fast"
    assert "worst violation" in result.ranked_candidates[1]["rejection_reason"]


def test_hard_mode_fallback_minimum_violation_when_no_candidate_is_safe() -> None:
    result = select_safety_candidate(
        [
            _candidate("small_violation", 100.0, rocof_abs_max=1.1),
            _candidate("large_violation", 1.0, rocof_abs_max=2.0),
        ],
        constraints=_rocof_constraint(),
        fallback_policy=MINIMUM_VIOLATION_FALLBACK,
    )

    assert result.selected_candidate_id == "small_violation"
    assert result.selected_overall_safe is False
    assert result.fallback_used is True
    assert result.fallback_policy == MINIMUM_VIOLATION_FALLBACK
    assert result.safe_candidate_count == 0
    assert result.unsafe_candidate_count == 2
    assert "No candidate satisfied" in result.fallback_reason


def test_hard_mode_fallback_best_performance_when_requested() -> None:
    result = select_safety_candidate(
        [
            _candidate("small_violation", 100.0, rocof_abs_max=1.1),
            _candidate("best_score", 1.0, rocof_abs_max=2.0),
        ],
        constraints=_rocof_constraint(),
        fallback_policy=BEST_PERFORMANCE_FALLBACK,
    )

    assert result.selected_candidate_id == "best_score"
    assert result.selected_overall_safe is False
    assert result.fallback_used is True
    assert result.fallback_policy == BEST_PERFORMANCE_FALLBACK


def test_soft_penalty_can_select_unsafe_candidate_when_penalty_is_low() -> None:
    result = select_safety_candidate(
        [
            _candidate("unsafe_fast", 1.0, rocof_abs_max=2.0),
            _candidate("safe_slow", 2.0),
        ],
        selection_mode=SOFT_PENALTY_MODE,
        constraints=_rocof_constraint(),
        penalty_weight=0.1,
    )

    assert result.selected_candidate_id == "unsafe_fast"
    assert result.selected_overall_safe is False
    assert result.fallback_used is False


def test_soft_penalty_selects_safer_candidate_when_penalty_is_high() -> None:
    result = select_safety_candidate(
        [
            _candidate("unsafe_fast", 1.0, rocof_abs_max=2.0),
            _candidate("safe_slow", 2.0),
        ],
        selection_mode=SOFT_PENALTY_MODE,
        constraints=_rocof_constraint(),
        penalty_weight=2.0,
    )

    assert result.selected_candidate_id == "safe_slow"
    assert result.selected_overall_safe is True


def test_output_reports_counts_fallback_and_selected_safety_metrics() -> None:
    result = select_safety_candidate(
        [
            _candidate("unsafe", 1.0, rocof_abs_max=2.0),
            _candidate("safe", 2.0),
        ],
        constraints=_rocof_constraint(),
    )

    assert result.safe_candidate_count == 1
    assert result.unsafe_candidate_count == 1
    assert result.total_candidate_count == 2
    assert result.fallback_used is False
    assert result.selected_violation_count == 0
    assert result.selected_total_violation_severity == 0.0
    assert result.selected_worst_violation_name is None


def test_missing_score_raises_clear_error() -> None:
    candidate = _candidate("missing_score", 1.0)
    del candidate["score"]

    with pytest.raises(MissingPerformanceScoreError, match="missing a performance score"):
        select_safety_candidate([candidate], constraints=_rocof_constraint())


def test_fallback_score_key_is_explicitly_supported() -> None:
    candidate = _candidate("fallback_score", 1.0)
    del candidate["score"]
    candidate["legacy_score"] = 4.0

    result = select_safety_candidate(
        [candidate],
        constraints=_rocof_constraint(),
        fallback_score_key="legacy_score",
    )

    assert result.selected_performance_score == pytest.approx(4.0)


def test_input_candidates_are_not_mutated() -> None:
    candidates = [
        _candidate("unsafe", 1.0, rocof_abs_max=2.0),
        _candidate("safe", 2.0),
    ]
    before = copy.deepcopy(candidates)

    select_safety_candidate(candidates, constraints=_rocof_constraint())

    assert candidates == before


def test_deterministic_tie_breaking_uses_stable_candidate_order() -> None:
    result = select_safety_candidate(
        [
            _candidate("first", 1.0),
            _candidate("second", 1.0),
        ],
        constraints=_rocof_constraint(),
    )

    assert result.selected_candidate_id == "first"


def test_disabled_custom_constraints_can_be_passed_in() -> None:
    disabled_constraint = SafetyConstraint(
        name="disabled_rocof",
        metric_key="rocof_abs_max",
        direction="upper",
        base_limit=1.0,
        enabled=False,
    )

    result = select_safety_candidate(
        [_candidate("would_be_unsafe", 1.0, rocof_abs_max=99.0)],
        constraints=[disabled_constraint],
    )

    assert result.selected_candidate_id == "would_be_unsafe"
    assert result.selected_overall_safe is True
    assert result.selected_violation_count == 0


def test_simulation_failure_candidate_is_treated_as_unsafe() -> None:
    result = select_safety_candidate(
        [
            _candidate(
                "failed",
                0.1,
                status="failed",
                failure_reason="solver did not converge",
            ),
            _candidate("safe", 2.0),
        ],
        constraints=_rocof_constraint(),
        include_diagnostics=True,
    )

    assert result.selected_candidate_id == "safe"
    assert result.unsafe_candidate_count == 1
    assert result.ranked_candidates is not None
    failed_row = next(
        row for row in result.ranked_candidates if row["candidate_id"] == "failed"
    )
    assert failed_row["overall_safe"] is False
    assert failed_row["worst_violation_name"] == "simulation_failure"
    assert "solver did not converge" in failed_row["rejection_reason"]


def test_ranked_diagnostics_include_all_candidates_and_useful_fields() -> None:
    ranked = rank_safety_candidates(
        [
            _candidate("unsafe", 1.0, rocof_abs_max=2.0),
            _candidate("safe", 2.0),
        ],
        constraints=_rocof_constraint(),
    )

    assert len(ranked) == 2
    assert [row["rank"] for row in ranked] == [1, 2]
    assert ranked[0]["candidate_id"] == "safe"
    for field in {
        "candidate_id",
        "J",
        "D",
        "performance_score",
        "overall_safe",
        "violation_count",
        "total_violation_severity",
        "worst_violation_name",
        "selection_score",
        "rejection_reason",
    }:
        assert field in ranked[0]
