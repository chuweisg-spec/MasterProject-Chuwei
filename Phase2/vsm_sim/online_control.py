"""Online VSM controller interfaces for Step 13 shadow-mode replay.

Shadow mode observes completed simulation traces sample-by-sample and logs
proposed J,D actions. It does not feed those actions back into Simulink.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, Mapping, Protocol, Sequence, Tuple

from .api import CANONICAL_SIGNAL_KEYS, validate_result_schema
from .policy import DEFAULT_BEST_PARAMS_CSV, GainScheduledVSMPolicy


ONLINE_ACTION_COLUMNS = (
    "t",
    "J",
    "D",
    "source",
    "controller_type",
    "reason",
    "SCR",
    "disturbance_mag",
    "observed_freq",
    "observed_voltage",
    "observed_P",
    "observed_Q",
    "estimated_rocof",
    "buffer_size",
)


class OnlineVSMController(Protocol):
    """Protocol for online VSM controllers used by shadow-mode replay."""

    def reset(self, meta: dict | None = None) -> None:
        """Reset controller state before replaying a new simulation result."""

    def observe(self, t: float, sample: dict, meta: dict) -> None:
        """Observe one time sample from a completed simulation trace."""

    def propose_action(self) -> dict:
        """Return the current proposed J,D action using a stable schema."""


@dataclass(frozen=True)
class _Observation:
    t: float
    freq: float
    voltage: float
    P: float
    Q: float


class GainScheduledOnlineController:
    """Online wrapper around the Step 12 offline gain-scheduled policy."""

    controller_type = "GainScheduledOnlineController"

    def __init__(
        self,
        policy: GainScheduledVSMPolicy | None = None,
        *,
        best_csv: Path | str = DEFAULT_BEST_PARAMS_CSV,
        rocof_window: float = 0.1,
        min_dt: float = 1e-6,
    ) -> None:
        self.policy = (
            policy if policy is not None else GainScheduledVSMPolicy(best_csv=best_csv)
        )
        self.rocof_window = _required_positive_finite_float(
            rocof_window,
            "rocof_window",
        )
        self.min_dt = _required_positive_finite_float(min_dt, "min_dt")
        self.reset()

    def reset(self, meta: dict | None = None) -> None:
        self._meta: Dict[str, Any] = dict(meta) if meta is not None else {}
        self._observations: Deque[_Observation] = deque()

    def observe(self, t: float, sample: dict, meta: dict) -> None:
        if not isinstance(sample, Mapping):
            raise ValueError("sample must be a mapping.")
        if not isinstance(meta, Mapping):
            raise ValueError("meta must be a mapping.")

        observation = _Observation(
            t=_required_finite_float(t, "t"),
            freq=_required_finite_float(sample.get("freq"), "sample.freq"),
            voltage=_required_finite_float(sample.get("voltage"), "sample.voltage"),
            P=_required_finite_float(sample.get("P"), "sample.P"),
            Q=_required_finite_float(sample.get("Q"), "sample.Q"),
        )
        self._meta = dict(meta)
        self._observations.append(observation)
        self._prune_observations(observation.t)

    def propose_action(self) -> dict:
        SCR, disturbance_mag = require_finite_shadow_metadata(self._meta)
        recommendation = self.policy.recommend(
            SCR=SCR,
            disturbance_mag=disturbance_mag,
        )
        latest = self._latest_observation()

        action = {
            "t": None if latest is None else latest.t,
            "J": recommendation["J"],
            "D": recommendation["D"],
            "source": recommendation["source"],
            "controller_type": self.controller_type,
            "reason": (
                f"{recommendation['reason']} "
                "Shadow mode only: proposed action was logged, not applied."
            ),
            "SCR": SCR,
            "disturbance_mag": disturbance_mag,
            "observed_freq": None if latest is None else latest.freq,
            "observed_voltage": None if latest is None else latest.voltage,
            "observed_P": None if latest is None else latest.P,
            "observed_Q": None if latest is None else latest.Q,
            "estimated_rocof": self._estimate_rocof(),
            "buffer_size": len(self._observations),
        }
        return {column: action[column] for column in ONLINE_ACTION_COLUMNS}

    def _latest_observation(self) -> _Observation | None:
        if not self._observations:
            return None
        return self._observations[-1]

    def _prune_observations(self, current_t: float) -> None:
        cutoff = current_t - self.rocof_window
        while self._observations and self._observations[0].t < cutoff:
            self._observations.popleft()

    def _estimate_rocof(self) -> float | None:
        latest = self._latest_observation()
        if latest is None or len(self._observations) < 2:
            return None

        for earlier in self._observations:
            dt = latest.t - earlier.t
            if dt >= self.min_dt:
                return (latest.freq - earlier.freq) / dt
        return None


def replay_result_shadow_mode(
    result: dict,
    controller: OnlineVSMController,
    decision_interval: float = 0.1,
) -> list[dict]:
    """Replay one completed result and return logged shadow-mode actions."""
    interval = _required_positive_finite_float(
        decision_interval,
        "decision_interval",
    )
    if not isinstance(result, dict):
        raise ValueError("result must be a dict.")

    meta = result.get("meta")
    if isinstance(meta, Mapping):
        require_finite_shadow_metadata(meta)
    validate_result_schema(result)

    t_values = result["t"]
    signals = result["signals"]
    controller.reset(dict(meta))

    action_rows: list[dict] = []
    next_decision_t = 0.0
    tolerance = max(1e-12, interval * 1e-9)

    for index, raw_t in enumerate(t_values):
        t = _required_finite_float(raw_t, "t")
        sample = {key: signals[key][index] for key in CANONICAL_SIGNAL_KEYS}
        controller.observe(t, sample, dict(meta))

        if not action_rows:
            if t + tolerance >= 0.0:
                action_rows.append(controller.propose_action())
                next_decision_t = interval
            continue

        if t + tolerance >= next_decision_t:
            action_rows.append(controller.propose_action())
            while next_decision_t <= t + tolerance:
                next_decision_t += interval

    return action_rows


def has_finite_shadow_metadata(meta: Mapping[str, Any] | None) -> bool:
    """Return True when meta contains finite SCR and disturbance magnitude."""
    try:
        require_finite_shadow_metadata(meta)
    except ValueError:
        return False
    return True


def require_finite_shadow_metadata(
    meta: Mapping[str, Any] | None,
) -> Tuple[float, float]:
    """Validate Step 13 policy inputs from a result meta mapping."""
    if not isinstance(meta, Mapping):
        raise ValueError("result meta must be a mapping.")

    SCR = _required_finite_float(meta.get("SCR"), "SCR")
    disturbance_mag = _required_finite_float(
        meta.get("disturbance_mag"),
        "disturbance_mag",
    )
    if SCR <= 0.0:
        raise ValueError("SCR must be finite and > 0 for shadow-mode replay.")
    if disturbance_mag < 0.0:
        raise ValueError(
            "disturbance_mag must be finite and >= 0 for shadow-mode replay."
        )
    return SCR, disturbance_mag


def _required_finite_float(value: Any, name: str) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite numeric scalar.")

    try:
        number = float(str(value).strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite numeric scalar.") from exc

    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite.")
    return number


def _required_positive_finite_float(value: Any, name: str) -> float:
    number = _required_finite_float(value, name)
    if number <= 0.0:
        raise ValueError(f"{name} must be > 0.")
    return number


__all__ = [
    "GainScheduledOnlineController",
    "ONLINE_ACTION_COLUMNS",
    "OnlineVSMController",
    "has_finite_shadow_metadata",
    "replay_result_shadow_mode",
    "require_finite_shadow_metadata",
]
