"""Exception types raised by the Phase 2 simulation API."""

from .api import (
    ModelLoadError,
    OutputKeyError,
    OutputValidationError,
    ParameterError,
    SimulinkAPIError,
    SimulationRunError,
)

__all__ = [
    "ModelLoadError",
    "OutputKeyError",
    "OutputValidationError",
    "ParameterError",
    "SimulinkAPIError",
    "SimulationRunError",
]
