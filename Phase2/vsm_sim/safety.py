"""Safety-factor semantics and constraint evaluation for Phase 2.

This module is intentionally pure Python. It evaluates already-computed
metrics and optional action metadata; it does not call MATLAB/Simulink and it
does not change controller behavior.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple


UPPER_BOUND = "upper_bound"
LOWER_BOUND = "lower_bound"

MISSING_UNSAFE = "unsafe"
MISSING_RAISE = "raise"
NON_FINITE_UNSAFE = "unsafe"
NON_FINITE_RAISE = "raise"

_DIRECTION_ALIASES = {
    "upper": UPPER_BOUND,
    "upper_bound": UPPER_BOUND,
    "upper-bound": UPPER_BOUND,
    "<=": UPPER_BOUND,
    "lower": LOWER_BOUND,
    "lower_bound": LOWER_BOUND,
    "lower-bound": LOWER_BOUND,
    ">=": LOWER_BOUND,
}

_MISSING_BEHAVIORS = {MISSING_UNSAFE, MISSING_RAISE}
_NON_FINITE_BEHAVIORS = {NON_FINITE_UNSAFE, NON_FINITE_RAISE}


@dataclass(frozen=True)
class SafetyConstraint:
    """Specification for one scalar safety constraint.

    ``direction`` uses normalized values ``upper_bound`` or ``lower_bound``.
    Common aliases such as ``upper``, ``lower``, ``<=`` and ``>=`` are accepted
    at construction time.
    """

    name: str
    metric_key: str
    direction: str
    base_limit: float
    reference_value: Optional[float] = None
    unit: Optional[str] = None
    description: Optional[str] = None
    is_proxy: bool = False
    enabled: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _required_non_empty_string("name", self.name))
        object.__setattr__(
            self,
            "metric_key",
            _required_non_empty_string("metric_key", self.metric_key),
        )
        object.__setattr__(
            self,
            "direction",
            normalize_constraint_direction(self.direction),
        )
        object.__setattr__(
            self,
            "base_limit",
            _as_finite_float("base_limit", self.base_limit),
        )

        if self.reference_value is not None:
            object.__setattr__(
                self,
                "reference_value",
                _as_finite_float("reference_value", self.reference_value),
            )

        if self.direction == LOWER_BOUND:
            if self.reference_value is None:
                raise ValueError(
                    "lower-bound constraints require reference_value for "
                    "safety-factor tightening."
                )
            if self.reference_value < self.base_limit:
                raise ValueError(
                    "lower-bound reference_value must be >= base_limit so "
                    "gamma tightens the limit toward the reference value."
                )


@dataclass(frozen=True)
class SafetyEvaluationOptions:
    """Configuration for unevaluable metric behavior."""

    missing_metric_behavior: str = MISSING_UNSAFE
    non_finite_metric_behavior: str = NON_FINITE_UNSAFE
    failed_status_is_unsafe: bool = True
    status_key: str = "status"
    success_status: str = "success"

    def __post_init__(self) -> None:
        if self.missing_metric_behavior not in _MISSING_BEHAVIORS:
            raise ValueError(
                "missing_metric_behavior must be one of "
                f"{sorted(_MISSING_BEHAVIORS)}; got "
                f"{self.missing_metric_behavior!r}."
            )
        if self.non_finite_metric_behavior not in _NON_FINITE_BEHAVIORS:
            raise ValueError(
                "non_finite_metric_behavior must be one of "
                f"{sorted(_NON_FINITE_BEHAVIORS)}; got "
                f"{self.non_finite_metric_behavior!r}."
            )
        object.__setattr__(
            self,
            "status_key",
            _required_non_empty_string("status_key", self.status_key),
        )


@dataclass(frozen=True)
class ConstraintEvaluation:
    """Result of evaluating one constraint."""

    name: str
    metric_key: str
    observed_value: Optional[float]
    base_limit: float
    effective_limit: float
    direction: str
    safe: bool
    violation_amount: float
    normalized_violation_severity: float
    signed_margin: float
    normalized_margin: float
    unit: Optional[str]
    is_proxy: bool
    enabled: bool
    evaluable: bool
    reason: Optional[str] = None


@dataclass(frozen=True)
class AggregateSafetyEvaluation:
    """Aggregate safety result for a metrics/action dictionary."""

    overall_safe: bool
    safety_factor: float
    enabled_constraint_count: int
    violation_count: int
    total_violation_severity: float
    worst_violation_name: Optional[str]
    worst_violation_severity: float
    details: Tuple[ConstraintEvaluation, ...]
    simulation_failed: bool = False
    failure_reason: Optional[str] = None

    @property
    def number_of_enabled_constraints(self) -> int:
        """Alias matching the project-control wording."""
        return self.enabled_constraint_count

    @property
    def per_constraint_details(self) -> Tuple[ConstraintEvaluation, ...]:
        """Alias matching the project-control wording."""
        return self.details


def validate_safety_factor(gamma: Any) -> float:
    """Return a validated scalar safety factor.

    ``gamma = 1.0`` means no additional tightening. Larger finite values apply
    stricter internal limits. Values below 1.0, NaN and infinity are rejected.
    """

    value = _as_finite_float("gamma", gamma)
    if value < 1.0:
        raise ValueError(f"gamma must be >= 1.0; got {value}.")
    return value


def normalize_constraint_direction(direction: Any) -> str:
    """Normalize a constraint direction string."""

    if not isinstance(direction, str):
        raise TypeError("direction must be a string.")
    key = direction.strip().lower()
    try:
        return _DIRECTION_ALIASES[key]
    except KeyError as exc:
        raise ValueError(
            "direction must be an upper-bound or lower-bound constraint "
            f"({sorted(_DIRECTION_ALIASES)} accepted); got {direction!r}."
        ) from exc


def effective_limit_for_constraint(
    constraint: SafetyConstraint,
    gamma: Any = 1.0,
) -> float:
    """Compute the gamma-tightened effective limit for a constraint."""

    gamma_value = validate_safety_factor(gamma)
    if constraint.direction == UPPER_BOUND:
        return float(constraint.base_limit / gamma_value)
    if constraint.direction == LOWER_BOUND:
        if constraint.reference_value is None:
            raise ValueError(
                "lower-bound constraints require reference_value for "
                "safety-factor tightening."
            )
        return float(
            constraint.reference_value
            - (constraint.reference_value - constraint.base_limit) / gamma_value
        )
    raise ValueError(f"Unsupported constraint direction: {constraint.direction!r}.")


def evaluate_constraint(
    observations: Mapping[str, Any],
    constraint: SafetyConstraint,
    gamma: Any = 1.0,
    options: Optional[SafetyEvaluationOptions] = None,
) -> ConstraintEvaluation:
    """Evaluate one constraint against already-computed observations."""

    if not isinstance(observations, Mapping):
        raise TypeError("observations must be a mapping/dict.")

    opts = options or SafetyEvaluationOptions()
    effective_limit = effective_limit_for_constraint(constraint, gamma)

    if not constraint.enabled:
        return ConstraintEvaluation(
            name=constraint.name,
            metric_key=constraint.metric_key,
            observed_value=None,
            base_limit=constraint.base_limit,
            effective_limit=effective_limit,
            direction=constraint.direction,
            safe=True,
            violation_amount=0.0,
            normalized_violation_severity=0.0,
            signed_margin=0.0,
            normalized_margin=0.0,
            unit=constraint.unit,
            is_proxy=constraint.is_proxy,
            enabled=False,
            evaluable=False,
            reason="constraint disabled",
        )

    if constraint.metric_key not in observations:
        message = f"Missing required metric/action key: {constraint.metric_key!r}."
        if opts.missing_metric_behavior == MISSING_RAISE:
            raise KeyError(message)
        return _unsafe_unevaluable_result(
            constraint=constraint,
            effective_limit=effective_limit,
            observed_value=None,
            reason=message,
        )

    raw_value = observations[constraint.metric_key]
    try:
        observed = float(raw_value)
    except (TypeError, ValueError) as exc:
        message = (
            f"Metric/action {constraint.metric_key!r} must be numeric; "
            f"got {raw_value!r}."
        )
        if opts.non_finite_metric_behavior == NON_FINITE_RAISE:
            raise ValueError(message) from exc
        return _unsafe_unevaluable_result(
            constraint=constraint,
            effective_limit=effective_limit,
            observed_value=None,
            reason=message,
        )

    if not math.isfinite(observed):
        message = (
            f"Metric/action {constraint.metric_key!r} must be finite; "
            f"got {observed}."
        )
        if opts.non_finite_metric_behavior == NON_FINITE_RAISE:
            raise ValueError(message)
        return _unsafe_unevaluable_result(
            constraint=constraint,
            effective_limit=effective_limit,
            observed_value=observed,
            reason=message,
        )

    if constraint.direction == UPPER_BOUND:
        signed_margin = effective_limit - observed
        violation_amount = max(0.0, observed - effective_limit)
    elif constraint.direction == LOWER_BOUND:
        signed_margin = observed - effective_limit
        violation_amount = max(0.0, effective_limit - observed)
    else:
        raise ValueError(f"Unsupported constraint direction: {constraint.direction!r}.")

    scale = _normalization_scale(effective_limit)
    normalized_violation = violation_amount / scale
    normalized_margin = signed_margin / scale

    return ConstraintEvaluation(
        name=constraint.name,
        metric_key=constraint.metric_key,
        observed_value=observed,
        base_limit=constraint.base_limit,
        effective_limit=effective_limit,
        direction=constraint.direction,
        safe=violation_amount == 0.0,
        violation_amount=violation_amount,
        normalized_violation_severity=normalized_violation,
        signed_margin=signed_margin,
        normalized_margin=normalized_margin,
        unit=constraint.unit,
        is_proxy=constraint.is_proxy,
        enabled=True,
        evaluable=True,
        reason=None,
    )


def evaluate_safety(
    metrics: Mapping[str, Any],
    constraints: Sequence[SafetyConstraint] | Iterable[SafetyConstraint],
    gamma: Any = 1.0,
    options: Optional[SafetyEvaluationOptions] = None,
    action_metadata: Optional[Mapping[str, Any]] = None,
) -> AggregateSafetyEvaluation:
    """Evaluate a metric/action dictionary against a constraint list.

    ``action_metadata`` is merged with ``metrics`` so constraints can refer to
    keys such as ``J``, ``D``, ``delta_J_abs`` and ``delta_D_abs`` without a
    separate code path.
    """

    if not isinstance(metrics, Mapping):
        raise TypeError("metrics must be a mapping/dict.")
    if action_metadata is not None and not isinstance(action_metadata, Mapping):
        raise TypeError("action_metadata must be a mapping/dict when provided.")

    gamma_value = validate_safety_factor(gamma)
    opts = options or SafetyEvaluationOptions()

    observations = dict(metrics)
    if action_metadata is not None:
        observations.update(action_metadata)

    constraint_list = tuple(constraints)
    details = tuple(
        evaluate_constraint(
            observations=observations,
            constraint=constraint,
            gamma=gamma_value,
            options=opts,
        )
        for constraint in constraint_list
    )

    simulation_failed, failure_reason = _simulation_failure_status(observations, opts)

    enabled_details = tuple(detail for detail in details if detail.enabled)
    unsafe_details = tuple(detail for detail in enabled_details if not detail.safe)

    violation_count = len(unsafe_details)
    total_violation_severity = sum(
        detail.normalized_violation_severity for detail in unsafe_details
    )

    worst_violation_name = None
    worst_violation_severity = 0.0
    if unsafe_details:
        worst = max(
            unsafe_details,
            key=lambda detail: detail.normalized_violation_severity,
        )
        worst_violation_name = worst.name
        worst_violation_severity = worst.normalized_violation_severity

    if simulation_failed:
        violation_count += 1
        total_violation_severity = math.inf
        if worst_violation_name is None or not math.isinf(worst_violation_severity):
            worst_violation_name = "simulation_failure"
            worst_violation_severity = math.inf

    overall_safe = (not simulation_failed) and all(
        detail.safe for detail in enabled_details
    )

    return AggregateSafetyEvaluation(
        overall_safe=overall_safe,
        safety_factor=gamma_value,
        enabled_constraint_count=len(enabled_details),
        violation_count=violation_count,
        total_violation_severity=total_violation_severity,
        worst_violation_name=worst_violation_name,
        worst_violation_severity=worst_violation_severity,
        details=details,
        simulation_failed=simulation_failed,
        failure_reason=failure_reason,
    )


def example_proxy_safety_constraints() -> Tuple[SafetyConstraint, ...]:
    """Return initial proxy constraints for Step 2 experiments.

    These are study placeholders only. They are not grid-code limits, not
    hardware safety limits, and not evidence of certified safe behavior. Step 2
    should check whether these values are meaningful before using them for
    substantive interpretation.
    """

    return (
        SafetyConstraint(
            name="proxy_rocof_abs_max",
            metric_key="rocof_abs_max",
            direction=UPPER_BOUND,
            base_limit=1.0,
            unit="Hz/s",
            description=(
                "Initial study proxy for maximum absolute RoCoF; not an "
                "official grid-code limit."
            ),
            is_proxy=True,
        ),
        SafetyConstraint(
            name="proxy_frequency_nadir",
            metric_key="nadir",
            direction=LOWER_BOUND,
            base_limit=49.5,
            reference_value=50.0,
            unit="Hz",
            description=(
                "Initial study proxy for frequency nadir relative to a 50 Hz "
                "reference; not a grid-code limit."
            ),
            is_proxy=True,
        ),
        SafetyConstraint(
            name="proxy_voltage_deviation",
            metric_key="max_voltage_dev",
            direction=UPPER_BOUND,
            base_limit=0.10,
            unit="pu",
            description=(
                "Initial study proxy for maximum voltage deviation; not a "
                "hardware or grid-code limit."
            ),
            is_proxy=True,
        ),
        SafetyConstraint(
            name="proxy_frequency_settling_time",
            metric_key="settling_time_freq",
            direction=UPPER_BOUND,
            base_limit=2.0,
            unit="s",
            description=(
                "Initial study proxy for frequency settling time; threshold "
                "requires retrospective calibration."
            ),
            is_proxy=True,
        ),
        SafetyConstraint(
            name="proxy_J_effort",
            metric_key="J",
            direction=UPPER_BOUND,
            base_limit=0.20,
            unit=None,
            description=(
                "Initial study proxy for scheduled inertia effort; not a "
                "hardware limit."
            ),
            is_proxy=True,
        ),
        SafetyConstraint(
            name="proxy_D_effort",
            metric_key="D",
            direction=UPPER_BOUND,
            base_limit=8.0,
            unit=None,
            description=(
                "Initial study proxy for scheduled damping effort; not a "
                "hardware limit."
            ),
            is_proxy=True,
        ),
        SafetyConstraint(
            name="proxy_delta_J_abs",
            metric_key="delta_J_abs",
            direction=UPPER_BOUND,
            base_limit=0.10,
            unit=None,
            description=(
                "Initial study proxy for absolute J action jump between "
                "segments."
            ),
            is_proxy=True,
        ),
        SafetyConstraint(
            name="proxy_delta_D_abs",
            metric_key="delta_D_abs",
            direction=UPPER_BOUND,
            base_limit=4.0,
            unit=None,
            description=(
                "Initial study proxy for absolute D action jump between "
                "segments."
            ),
            is_proxy=True,
        ),
    )


def _unsafe_unevaluable_result(
    constraint: SafetyConstraint,
    effective_limit: float,
    observed_value: Optional[float],
    reason: str,
) -> ConstraintEvaluation:
    return ConstraintEvaluation(
        name=constraint.name,
        metric_key=constraint.metric_key,
        observed_value=observed_value,
        base_limit=constraint.base_limit,
        effective_limit=effective_limit,
        direction=constraint.direction,
        safe=False,
        violation_amount=math.inf,
        normalized_violation_severity=math.inf,
        signed_margin=-math.inf,
        normalized_margin=-math.inf,
        unit=constraint.unit,
        is_proxy=constraint.is_proxy,
        enabled=True,
        evaluable=False,
        reason=reason,
    )


def _simulation_failure_status(
    observations: Mapping[str, Any],
    options: SafetyEvaluationOptions,
) -> Tuple[bool, Optional[str]]:
    if not options.failed_status_is_unsafe:
        return False, None
    if options.status_key not in observations:
        return False, None

    status = observations[options.status_key]
    if status == options.success_status:
        return False, None

    reason_source = observations.get("failure_reason") or observations.get("error")
    if reason_source:
        reason = f"simulation status {status!r}: {reason_source}"
    else:
        reason = (
            f"simulation status {status!r} is not the success status "
            f"{options.success_status!r}"
        )
    return True, reason


def _normalization_scale(effective_limit: float) -> float:
    return max(abs(float(effective_limit)), 1.0e-12)


def _as_finite_float(name: str, value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite scalar number; got {value!r}.") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite; got {parsed}.")
    return parsed


def _required_non_empty_string(name: str, value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{name} must be a non-empty string.")
    return stripped


__all__ = [
    "AggregateSafetyEvaluation",
    "ConstraintEvaluation",
    "LOWER_BOUND",
    "MISSING_RAISE",
    "MISSING_UNSAFE",
    "NON_FINITE_RAISE",
    "NON_FINITE_UNSAFE",
    "SafetyConstraint",
    "SafetyEvaluationOptions",
    "UPPER_BOUND",
    "effective_limit_for_constraint",
    "evaluate_constraint",
    "evaluate_safety",
    "example_proxy_safety_constraints",
    "normalize_constraint_direction",
    "validate_safety_factor",
]
