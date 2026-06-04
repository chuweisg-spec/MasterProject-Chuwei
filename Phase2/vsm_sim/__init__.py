"""Python interface for the Phase 2 VSM Simulink model."""

from .api import (
    CANONICAL_SIGNAL_KEYS,
    ModelLoadError,
    OutputKeyError,
    OutputValidationError,
    ParameterError,
    SCR_MAPPING_ASSUMPTION,
    SimulinkAPI,
    SimulinkAPIError,
    SimulationRunError,
    compute_xg_from_scr,
    load_result_json,
    make_case_filename,
    save_result_json,
    validate_grid_strength_params,
    validate_result_schema,
)
from .matlab_bridge import MatlabEngineUnavailableError
from .metrics import compute_metrics, preprocess_result

__all__ = [
    "CANONICAL_SIGNAL_KEYS",
    "ModelLoadError",
    "MatlabEngineUnavailableError",
    "OutputKeyError",
    "OutputValidationError",
    "ParameterError",
    "SCR_MAPPING_ASSUMPTION",
    "SimulinkAPI",
    "SimulinkAPIError",
    "SimulationRunError",
    "compute_metrics",
    "compute_xg_from_scr",
    "load_result_json",
    "make_case_filename",
    "preprocess_result",
    "save_result_json",
    "validate_grid_strength_params",
    "validate_result_schema",
]
