"""Small MATLAB Engine boundary used by the Phase 2 API."""


class MatlabEngineUnavailableError(RuntimeError):
    """Raised when MATLAB Engine for Python cannot be imported."""


def start_matlab_engine():
    try:
        import matlab.engine
    except ImportError as e:
        raise MatlabEngineUnavailableError(
            "MATLAB Engine for Python is not available. Install/configure MATLAB Engine "
            "or run only the pure-Python tests."
        ) from e

    return matlab.engine.start_matlab()
