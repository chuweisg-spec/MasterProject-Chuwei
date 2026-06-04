import math

import pytest

from vsm_sim.safety import (
    LOWER_BOUND,
    MISSING_RAISE,
    NON_FINITE_RAISE,
    UPPER_BOUND,
    SafetyConstraint,
    SafetyEvaluationOptions,
    effective_limit_for_constraint,
    evaluate_constraint,
    evaluate_safety,
    example_proxy_safety_constraints,
    validate_safety_factor,
)


def test_gamma_validation_accepts_one_and_larger_values() -> None:
    assert validate_safety_factor(1.0) == 1.0
    assert validate_safety_factor(2.5) == 2.5


@pytest.mark.parametrize("gamma", [0.0, -1.0, 0.5])
def test_gamma_validation_rejects_values_below_one(gamma: float) -> None:
    with pytest.raises(ValueError, match="gamma must be >= 1.0"):
        validate_safety_factor(gamma)


@pytest.mark.parametrize("gamma", [math.nan, math.inf, -math.inf])
def test_gamma_validation_rejects_non_finite_values(gamma: float) -> None:
    with pytest.raises(ValueError, match="gamma must be finite"):
        validate_safety_factor(gamma)


def test_upper_bound_tightening_and_evaluation() -> None:
    constraint = SafetyConstraint(
        name="rocof_proxy",
        metric_key="rocof_abs_max",
        direction="upper",
        base_limit=10.0,
    )

    assert effective_limit_for_constraint(constraint, gamma=2.0) == 5.0

    safe = evaluate_constraint(
        {"rocof_abs_max": 4.0},
        constraint,
        gamma=2.0,
    )
    assert safe.direction == UPPER_BOUND
    assert safe.safe is True
    assert safe.violation_amount == 0.0
    assert safe.signed_margin == 1.0

    unsafe = evaluate_constraint(
        {"rocof_abs_max": 6.0},
        constraint,
        gamma=2.0,
    )
    assert unsafe.safe is False
    assert unsafe.violation_amount == 1.0
    assert unsafe.signed_margin == -1.0
    assert unsafe.normalized_violation_severity == pytest.approx(0.2)


def test_lower_bound_tightening_and_evaluation() -> None:
    constraint = SafetyConstraint(
        name="nadir_proxy",
        metric_key="nadir",
        direction="lower",
        base_limit=49.5,
        reference_value=50.0,
        unit="Hz",
    )

    assert effective_limit_for_constraint(constraint, gamma=1.0) == 49.5
    assert effective_limit_for_constraint(constraint, gamma=2.0) == 49.75

    safe = evaluate_constraint({"nadir": 49.8}, constraint, gamma=2.0)
    assert safe.direction == LOWER_BOUND
    assert safe.safe is True
    assert safe.violation_amount == 0.0
    assert safe.signed_margin == pytest.approx(0.05)

    unsafe = evaluate_constraint({"nadir": 49.7}, constraint, gamma=2.0)
    assert unsafe.safe is False
    assert unsafe.violation_amount == pytest.approx(0.05)
    assert unsafe.signed_margin == pytest.approx(-0.05)


def test_lower_bound_requires_reference_value() -> None:
    with pytest.raises(ValueError, match="require reference_value"):
        SafetyConstraint(
            name="bad_lower",
            metric_key="nadir",
            direction="lower",
            base_limit=49.5,
        )


def test_aggregate_all_constraints_safe() -> None:
    constraints = [
        SafetyConstraint(
            name="rocof_proxy",
            metric_key="rocof_abs_max",
            direction="upper",
            base_limit=10.0,
        ),
        SafetyConstraint(
            name="nadir_proxy",
            metric_key="nadir",
            direction="lower",
            base_limit=49.5,
            reference_value=50.0,
        ),
    ]

    result = evaluate_safety(
        {"rocof_abs_max": 4.0, "nadir": 49.8},
        constraints,
        gamma=2.0,
    )

    assert result.overall_safe is True
    assert result.safety_factor == 2.0
    assert result.enabled_constraint_count == 2
    assert result.number_of_enabled_constraints == 2
    assert result.violation_count == 0
    assert result.total_violation_severity == 0.0
    assert result.worst_violation_name is None
    assert len(result.per_constraint_details) == 2


def test_aggregate_violation_count_and_worst_violation() -> None:
    constraints = [
        SafetyConstraint(
            name="minor_rocof_violation",
            metric_key="rocof_abs_max",
            direction="upper",
            base_limit=10.0,
        ),
        SafetyConstraint(
            name="worst_voltage_violation",
            metric_key="max_voltage_dev",
            direction="upper",
            base_limit=1.0,
        ),
    ]

    result = evaluate_safety(
        {"rocof_abs_max": 6.0, "max_voltage_dev": 2.0},
        constraints,
        gamma=2.0,
    )

    assert result.overall_safe is False
    assert result.violation_count == 2
    assert result.worst_violation_name == "worst_voltage_violation"
    assert result.worst_violation_severity == pytest.approx(3.0)


def test_missing_metric_default_marks_constraint_unevaluable_and_unsafe() -> None:
    constraint = SafetyConstraint(
        name="rocof_proxy",
        metric_key="rocof_abs_max",
        direction="upper",
        base_limit=10.0,
    )

    result = evaluate_safety({}, [constraint])

    assert result.overall_safe is False
    assert result.violation_count == 1
    assert result.details[0].safe is False
    assert result.details[0].evaluable is False
    assert "Missing required metric" in result.details[0].reason


def test_missing_metric_can_raise() -> None:
    constraint = SafetyConstraint(
        name="rocof_proxy",
        metric_key="rocof_abs_max",
        direction="upper",
        base_limit=10.0,
    )
    options = SafetyEvaluationOptions(missing_metric_behavior=MISSING_RAISE)

    with pytest.raises(KeyError, match="Missing required metric"):
        evaluate_safety({}, [constraint], options=options)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_metric_default_marks_unsafe(value: float) -> None:
    constraint = SafetyConstraint(
        name="rocof_proxy",
        metric_key="rocof_abs_max",
        direction="upper",
        base_limit=10.0,
    )

    result = evaluate_safety({"rocof_abs_max": value}, [constraint])

    assert result.overall_safe is False
    assert result.details[0].safe is False
    assert result.details[0].evaluable is False
    assert "must be finite" in result.details[0].reason


def test_non_finite_metric_can_raise() -> None:
    constraint = SafetyConstraint(
        name="rocof_proxy",
        metric_key="rocof_abs_max",
        direction="upper",
        base_limit=10.0,
    )
    options = SafetyEvaluationOptions(non_finite_metric_behavior=NON_FINITE_RAISE)

    with pytest.raises(ValueError, match="must be finite"):
        evaluate_safety({"rocof_abs_max": math.inf}, [constraint], options=options)


def test_disabled_constraint_does_not_affect_overall_result() -> None:
    constraint = SafetyConstraint(
        name="disabled_rocof_proxy",
        metric_key="rocof_abs_max",
        direction="upper",
        base_limit=1.0,
        enabled=False,
    )

    result = evaluate_safety({"rocof_abs_max": 999.0}, [constraint])

    assert result.overall_safe is True
    assert result.enabled_constraint_count == 0
    assert result.violation_count == 0
    assert result.details[0].enabled is False
    assert result.details[0].safe is True


def test_failed_simulation_status_produces_unsafe_aggregate() -> None:
    constraint = SafetyConstraint(
        name="rocof_proxy",
        metric_key="rocof_abs_max",
        direction="upper",
        base_limit=10.0,
    )

    result = evaluate_safety(
        {
            "status": "failed",
            "failure_reason": "solver did not converge",
            "rocof_abs_max": 0.5,
        },
        [constraint],
    )

    assert result.overall_safe is False
    assert result.simulation_failed is True
    assert result.failure_reason == "simulation status 'failed': solver did not converge"
    assert result.violation_count == 1
    assert result.worst_violation_name == "simulation_failure"
    assert math.isinf(result.worst_violation_severity)


def test_action_constraints_are_evaluated_from_action_metadata() -> None:
    constraints = [
        SafetyConstraint(
            name="J_effort",
            metric_key="J",
            direction="upper",
            base_limit=0.20,
        ),
        SafetyConstraint(
            name="D_effort",
            metric_key="D",
            direction="upper",
            base_limit=4.0,
        ),
        SafetyConstraint(
            name="delta_J_abs",
            metric_key="delta_J_abs",
            direction="upper",
            base_limit=0.10,
        ),
        SafetyConstraint(
            name="delta_D_abs",
            metric_key="delta_D_abs",
            direction="upper",
            base_limit=2.0,
        ),
    ]

    safe = evaluate_safety(
        metrics={"status": "success"},
        action_metadata={
            "J": 0.10,
            "D": 2.0,
            "delta_J_abs": 0.05,
            "delta_D_abs": 1.0,
        },
        constraints=constraints,
    )
    assert safe.overall_safe is True
    assert safe.violation_count == 0

    unsafe = evaluate_safety(
        metrics={"status": "success"},
        action_metadata={
            "J": 0.10,
            "D": 5.0,
            "delta_J_abs": 0.05,
            "delta_D_abs": 1.0,
        },
        constraints=constraints,
    )
    assert unsafe.overall_safe is False
    assert unsafe.violation_count == 1
    assert unsafe.worst_violation_name == "D_effort"


def test_example_proxy_constraints_are_marked_as_proxy_defaults() -> None:
    constraints = example_proxy_safety_constraints()

    assert len(constraints) > 0
    assert all(constraint.is_proxy for constraint in constraints)
    assert any(constraint.metric_key == "nadir" for constraint in constraints)
    assert any(constraint.metric_key == "J" for constraint in constraints)
