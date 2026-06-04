import numpy as np
from typing import Any, Dict, Mapping, Optional, Tuple

# ============================================================
# Phase 3 / Step 7
# Formal metrics module: preprocessing + individual metrics
# + unified public output
# ============================================================

_REQUIRED_SIGNALS = ("freq", "voltage", "P", "Q")
_DEFAULT_F_REF = 50.0
_DEFAULT_V_REF = 1.0

# Preprocessing defaults
_DEFAULT_PRE_WINDOW_SEC = 0.2
_DEFAULT_SS_WINDOW_SEC = 0.5

# RoCoF defaults (Step 5 first version)
_DEFAULT_ROCOF_WINDOW_SEC = 1.0
_DEFAULT_ROCOF_SMOOTH_WINDOW = 5  # must be odd if > 1
_DEFAULT_ROCOF_DERIVATIVE_MIN_DT_SEC = 1e-6

# Step 6 defaults
_DEFAULT_SETTLING_BAND_FREQ = 0.01     # Hz
_DEFAULT_SETTLING_BAND_VOLTAGE = 0.01  # pu

# Formal public output order for Step 7
_PUBLIC_METRIC_KEYS = (
    "rocof_max",
    "rocof_max_time",
    "rocof_min",
    "rocof_min_time",
    "rocof_abs_max",
    "rocof_abs_max_time",
    "nadir",
    "nadir_time",
    "freq_peak",
    "peak_time",
    "overshoot",
    "undershoot",
    "settling_time_freq",
    "settling_time_voltage",
    "steady_state_error_freq",
    "steady_state_error_voltage",
    "max_voltage_dev",
    # Useful supporting values
    "f_ss",
    "V_ss",
    "V_pre",
)


# ============================================================
# Public API
# ============================================================

def preprocess_result(result: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Public preprocessing entry.

    It:
    1) validates the raw result structure
    2) normalizes arrays to numpy.float64
    3) standardizes meta fields
    4) computes commonly used derived indices/windows

    Returns
    -------
    normalized : dict
        {
            "meta": {...},
            "t": np.ndarray,
            "signals": {
                "freq": np.ndarray,
                "voltage": np.ndarray,
                "P": np.ndarray,
                "Q": np.ndarray,
            },
            "_derived": {
                "idx_step": int,
                "pre_window": (i0, i1),
                "post_window": (i0, i1),
                "ss_window": (i0, i1),
            }
        }
    """
    normalized = _validate_result(result)

    t = normalized["t"]
    meta = normalized["meta"]
    disturbance_time = float(meta["disturbance_time"])

    idx_step = _find_step_index(t, disturbance_time)
    pre_window = _pre_disturbance_window(
        t=t,
        disturbance_time=disturbance_time,
        window_sec=float(meta.get("pre_window_sec", _DEFAULT_PRE_WINDOW_SEC)),
    )
    post_window = _post_disturbance_window(
        t=t,
        disturbance_time=disturbance_time,
        duration=None,
    )
    ss_window = _steady_state_window(
        t=t,
        disturbance_time=disturbance_time,
        window_sec=float(meta.get("ss_window_sec", _DEFAULT_SS_WINDOW_SEC)),
    )

    normalized["_derived"] = {
        "idx_step": idx_step,
        "pre_window": pre_window,
        "post_window": post_window,
        "ss_window": ss_window,
    }
    return normalized


def compute_nadir(normalized: Mapping[str, Any]) -> Dict[str, float]:
    """
    Compute frequency nadir over the post-disturbance window.

    Definition
    ----------
    nadir = min(freq(t)) for t in [disturbance_time, t_end]
    """
    t = normalized["t"]
    freq = normalized["signals"]["freq"]
    post_window = normalized["_derived"]["post_window"]

    nadir, nadir_time = _window_min_with_time(t, freq, post_window)

    return {
        "nadir": float(nadir),
        "nadir_time": float(nadir_time),
    }


def compute_peak_and_excursions(normalized: Mapping[str, Any]) -> Dict[str, float]:
    """
    Compute post-disturbance frequency peak and excursions.

    Definitions
    ----------
    freq_peak   = max(freq(t)) over post-disturbance window
    overshoot   = max(freq(t) - f_ss)
    undershoot  = max(f_ss - freq(t))

    where f_ss is the steady-state average over the terminal steady-state window.
    """
    t = normalized["t"]
    freq = normalized["signals"]["freq"]
    post_window = normalized["_derived"]["post_window"]
    ss_window = normalized["_derived"]["ss_window"]

    f_ss = _window_mean(freq, ss_window)

    freq_peak, peak_time = _window_max_with_time(t, freq, post_window)

    i0, i1 = post_window
    freq_post = freq[i0:i1]

    overshoot = float(np.max(freq_post - f_ss))
    undershoot = float(np.max(f_ss - freq_post))

    return {
        "freq_peak": float(freq_peak),
        "peak_time": float(peak_time),
        "overshoot": overshoot,
        "undershoot": undershoot,
        "f_ss": float(f_ss),
    }


def compute_voltage_metrics(normalized: Mapping[str, Any]) -> Dict[str, float]:
    """
    Compute basic post-disturbance voltage deviation.

    Definition
    ----------
    max_voltage_dev = max |V(t) - V_pre| for t in [disturbance_time, t_end]

    where V_pre is the pre-disturbance average over the pre-disturbance window.
    """
    voltage = normalized["signals"]["voltage"]
    pre_window = normalized["_derived"]["pre_window"]
    post_window = normalized["_derived"]["post_window"]

    V_pre = _window_mean(voltage, pre_window)

    i0, i1 = post_window
    voltage_post = voltage[i0:i1]

    max_voltage_dev = float(np.max(np.abs(voltage_post - V_pre)))

    return {
        "max_voltage_dev": max_voltage_dev,
        "V_pre": float(V_pre),
    }


def compute_rocof(
    normalized: Mapping[str, Any],
    window_sec: float = _DEFAULT_ROCOF_WINDOW_SEC,
    smooth_window: int = _DEFAULT_ROCOF_SMOOTH_WINDOW,
    derivative_min_dt: float = _DEFAULT_ROCOF_DERIVATIVE_MIN_DT_SEC,
) -> Dict[str, float]:
    """
    Compute RoCoF (Step 5 first version) over the early post-disturbance window.

    Implementation
    --------------
    1) Reporting/search window:
           [disturbance_time, disturbance_time + window_sec]
       clipped to simulation end time.
    2) Differentiation window:
       include one sample BEFORE the disturbance if available.
    3) Sanitize the derivative time axis only: near-duplicate solver event
       samples separated by less than derivative_min_dt are collapsed before
       differentiation. The raw result and public metric schema are unchanged.
    4) Apply optional light smoothing with edge-preserving moving average.
    5) Compute derivative on the sanitized time axis using np.gradient.
    6) Only report extrema for t >= disturbance_time.

    Outputs
    -------
    rocof_max
    rocof_max_time
    rocof_min
    rocof_min_time
    rocof_abs_max
    rocof_abs_max_time
    """
    window_sec = _as_positive_float("window_sec", window_sec)
    derivative_min_dt = _as_positive_float("derivative_min_dt", derivative_min_dt)

    t = normalized["t"]
    freq = normalized["signals"]["freq"]
    disturbance_time = float(normalized["meta"]["disturbance_time"])
    idx_step = int(normalized["_derived"]["idx_step"])

    search_i0, search_i1 = _post_disturbance_window(
        t=t,
        disturbance_time=disturbance_time,
        duration=window_sec,
    )

    diff_i0 = max(0, idx_step - 1)
    diff_i1 = search_i1

    t_win_raw = t[diff_i0:diff_i1]
    f_win_raw = freq[diff_i0:diff_i1]

    if t_win_raw.size < 3:
        raise ValueError(
            "RoCoF window contains fewer than 3 points. "
            "Cannot compute a stable derivative."
        )

    t_win, f_win = _sanitize_derivative_axis(
        t=t_win_raw,
        x=f_win_raw,
        min_dt=derivative_min_dt,
    )

    if t_win.size < 3:
        raise ValueError(
            "RoCoF window contains fewer than 3 points after derivative "
            "time-axis sanitization. Lower derivative_min_dt or provide a "
            "longer simulation/window."
        )

    if smooth_window < 1:
        raise ValueError("smooth_window must be >= 1.")

    if smooth_window > 1:
        f_proc = _moving_average(f_win, smooth_window)
    else:
        f_proc = f_win.copy()

    rocof_all = np.gradient(f_proc, t_win)

    mask_report = t_win >= disturbance_time
    if not np.any(mask_report):
        raise ValueError("No valid RoCoF samples exist at or after disturbance_time.")

    t_rep = t_win[mask_report]
    rocof_rep = rocof_all[mask_report]

    idx_max = int(np.argmax(rocof_rep))
    idx_min = int(np.argmin(rocof_rep))
    idx_abs = int(np.argmax(np.abs(rocof_rep)))

    return {
        "rocof_max": float(rocof_rep[idx_max]),
        "rocof_max_time": float(t_rep[idx_max]),
        "rocof_min": float(rocof_rep[idx_min]),
        "rocof_min_time": float(t_rep[idx_min]),
        "rocof_abs_max": float(np.abs(rocof_rep[idx_abs])),
        "rocof_abs_max_time": float(t_rep[idx_abs]),
    }


def compute_settling_and_steady_state_metrics(
    normalized: Mapping[str, Any],
    settling_band_freq: float = _DEFAULT_SETTLING_BAND_FREQ,
    settling_band_voltage: float = _DEFAULT_SETTLING_BAND_VOLTAGE,
) -> Dict[str, float]:
    """
    Compute Step 6 metrics:
    - settling_time_freq
    - settling_time_voltage
    - steady_state_error_freq
    - steady_state_error_voltage

    Definitions
    ----------
    steady_state_error_freq    = f_ss - f_ref
    steady_state_error_voltage = V_ss - V_ref

    settling_time_freq:
        earliest time after disturbance such that
        |freq(tau) - f_ss| <= settling_band_freq
        for all tau from that time to end of simulation.

    settling_time_voltage:
        earliest time after disturbance such that
        |voltage(tau) - V_ss| <= settling_band_voltage
        for all tau from that time to end of simulation.

    If a signal never settles, the corresponding settling time is NaN.
    """
    settling_band_freq = _as_positive_float("settling_band_freq", settling_band_freq)
    settling_band_voltage = _as_positive_float("settling_band_voltage", settling_band_voltage)

    t = normalized["t"]
    meta = normalized["meta"]
    signals = normalized["signals"]
    post_window = normalized["_derived"]["post_window"]
    ss_window = normalized["_derived"]["ss_window"]

    freq = signals["freq"]
    voltage = signals["voltage"]

    f_ref = float(meta["f_ref"])
    V_ref = float(meta["V_ref"])

    f_ss = _window_mean(freq, ss_window)
    V_ss = _window_mean(voltage, ss_window)

    settling_time_freq = _compute_settling_time(
        t=t,
        signal=freq,
        post_window=post_window,
        target_value=f_ss,
        band=settling_band_freq,
        disturbance_time=float(meta["disturbance_time"]),
    )

    settling_time_voltage = _compute_settling_time(
        t=t,
        signal=voltage,
        post_window=post_window,
        target_value=V_ss,
        band=settling_band_voltage,
        disturbance_time=float(meta["disturbance_time"]),
    )

    return {
        "settling_time_freq": float(settling_time_freq),
        "settling_time_voltage": float(settling_time_voltage),
        "steady_state_error_freq": float(f_ss - f_ref),
        "steady_state_error_voltage": float(V_ss - V_ref),
        "V_ss": float(V_ss),
    }


def compute_all_metrics(normalized: Mapping[str, Any]) -> Dict[str, float]:
    """
    Internal integration layer used by the formal public API.

    This function assumes the input has already been normalized by
    preprocess_result(...).
    """
    metrics: Dict[str, float] = {}
    metrics.update(compute_rocof(normalized))
    metrics.update(compute_nadir(normalized))
    metrics.update(compute_peak_and_excursions(normalized))
    metrics.update(compute_settling_and_steady_state_metrics(normalized))
    metrics.update(compute_voltage_metrics(normalized))
    return metrics


def ordered_metrics_dict(metrics: Mapping[str, Any]) -> Dict[str, float]:
    """
    Return a stable, ordered public metrics dict with fixed key names.

    Only keys listed in _PUBLIC_METRIC_KEYS are exported in the formal output.
    """
    output: Dict[str, float] = {}
    for key in _PUBLIC_METRIC_KEYS:
        if key not in metrics:
            raise KeyError(f"Required metric key missing from integration output: '{key}'")
        output[key] = float(metrics[key])
    return output


def compute_metrics(result: Mapping[str, Any]) -> Dict[str, float]:
    """
    Formal public entry point for the metrics module.

    Parameters
    ----------
    result : dict
        Standardized simulation result structure:
        {
            "meta": {...},
            "t": [...],
            "signals": {
                "freq": [...],
                "voltage": [...],
                "P": [...],
                "Q": [...]
            }
        }

    Returns
    -------
    metrics : dict
        Stable formal output schema:
        {
            "rocof_max": ...,
            "rocof_max_time": ...,
            "rocof_min": ...,
            "rocof_min_time": ...,
            "rocof_abs_max": ...,
            "rocof_abs_max_time": ...,
            "nadir": ...,
            "nadir_time": ...,
            "freq_peak": ...,
            "peak_time": ...,
            "overshoot": ...,
            "undershoot": ...,
            "settling_time_freq": ...,
            "settling_time_voltage": ...,
            "steady_state_error_freq": ...,
            "steady_state_error_voltage": ...,
            "max_voltage_dev": ...,
            "f_ss": ...,
            "V_ss": ...,
            "V_pre": ...
        }
    """
    normalized = preprocess_result(result)
    metrics = compute_all_metrics(normalized)
    return ordered_metrics_dict(metrics)


# ============================================================
# Validation / normalization
# ============================================================

def _validate_result(result: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Validate and normalize the input result dict.
    """
    if not isinstance(result, Mapping):
        raise TypeError("result must be a mapping/dict.")

    if "meta" not in result:
        raise KeyError("result is missing required key: 'meta'")
    if "t" not in result:
        raise KeyError("result is missing required key: 't'")
    if "signals" not in result:
        raise KeyError("result is missing required key: 'signals'")

    meta_in = result["meta"]
    signals_in = result["signals"]

    if not isinstance(meta_in, Mapping):
        raise TypeError("result['meta'] must be a mapping/dict.")
    if not isinstance(signals_in, Mapping):
        raise TypeError("result['signals'] must be a mapping/dict.")

    t = _as_1d_float_array("t", result["t"])
    if t.size < 2:
        raise ValueError("t must contain at least 2 points.")
    if not np.all(np.isfinite(t)):
        raise ValueError("t contains NaN or Inf.")
    dt = np.diff(t)
    if not np.all(dt > 0):
        raise ValueError("t must be strictly increasing.")

    signals: Dict[str, np.ndarray] = {}
    for key in _REQUIRED_SIGNALS:
        if key not in signals_in:
            raise KeyError(
                f"result['signals'] is missing required signal: '{key}'"
            )
        x = _as_1d_float_array(f"signals['{key}']", signals_in[key])
        if x.size != t.size:
            raise ValueError(
                f"signals['{key}'] length ({x.size}) does not match t length ({t.size})."
            )
        if not np.all(np.isfinite(x)):
            raise ValueError(f"signals['{key}'] contains NaN or Inf.")
        signals[key] = x

    meta = dict(meta_in)

    if "disturbance_time" in meta:
        disturbance_time = meta["disturbance_time"]
    elif "t_step" in meta:
        disturbance_time = meta["t_step"]
    else:
        raise KeyError(
            "meta must contain 'disturbance_time' "
            "(or legacy alias 't_step')."
        )

    disturbance_time = _as_finite_float("meta['disturbance_time']", disturbance_time)

    if disturbance_time < t[0] or disturbance_time > t[-1]:
        raise ValueError(
            f"disturbance_time={disturbance_time} is outside the simulation time range "
            f"[{t[0]}, {t[-1]}]."
        )

    f_ref = _as_finite_float("meta['f_ref']", meta.get("f_ref", _DEFAULT_F_REF))
    V_ref = _as_finite_float("meta['V_ref']", meta.get("V_ref", _DEFAULT_V_REF))

    meta["disturbance_time"] = disturbance_time
    meta["f_ref"] = f_ref
    meta["V_ref"] = V_ref

    return {
        "meta": meta,
        "t": t,
        "signals": signals,
    }


# ============================================================
# Window helpers
# ============================================================

def _find_step_index(t: np.ndarray, disturbance_time: float) -> int:
    """
    Return the first index i such that t[i] >= disturbance_time.
    """
    idx = int(np.searchsorted(t, disturbance_time, side="left"))
    if idx >= t.size:
        raise ValueError(
            "No sample exists at or after disturbance_time. "
            "Check time axis and disturbance_time."
        )
    return idx


def _pre_disturbance_window(
    t: np.ndarray,
    disturbance_time: float,
    window_sec: float = _DEFAULT_PRE_WINDOW_SEC,
) -> Tuple[int, int]:
    """
    Return a half-open index interval [i0, i1) for the pre-disturbance window.
    """
    window_sec = _as_positive_float("pre_window_sec", window_sec)

    i1 = int(np.searchsorted(t, disturbance_time, side="left"))
    if i1 <= 0:
        raise ValueError(
            "No pre-disturbance samples available before disturbance_time."
        )

    start_time = max(float(t[0]), float(disturbance_time - window_sec))
    i0 = int(np.searchsorted(t, start_time, side="left"))

    if i0 >= i1:
        raise ValueError(
            "Pre-disturbance window is empty. "
            "Increase simulation time before disturbance or enlarge the window."
        )

    return i0, i1


def _post_disturbance_window(
    t: np.ndarray,
    disturbance_time: float,
    duration: Optional[float] = None,
) -> Tuple[int, int]:
    """
    Return a half-open index interval [i0, i1) for the post-disturbance window.
    """
    i0 = _find_step_index(t, disturbance_time)

    if duration is None:
        return i0, t.size

    duration = _as_positive_float("duration", duration)
    end_time = min(float(t[-1]), float(disturbance_time + duration))
    i1 = int(np.searchsorted(t, end_time, side="right"))

    if i1 <= i0:
        raise ValueError("Post-disturbance window is empty.")
    return i0, i1


def _steady_state_window(
    t: np.ndarray,
    disturbance_time: float,
    window_sec: float = _DEFAULT_SS_WINDOW_SEC,
) -> Tuple[int, int]:
    """
    Return a half-open index interval [i0, i1) for the terminal steady-state window.
    """
    window_sec = _as_positive_float("ss_window_sec", window_sec)

    end_time = float(t[-1])
    start_time = max(float(disturbance_time), float(end_time - window_sec))

    i0 = int(np.searchsorted(t, start_time, side="left"))
    i1 = t.size

    if i0 >= i1:
        raise ValueError("Steady-state window is empty.")
    return i0, i1


# ============================================================
# Optional numeric helpers
# ============================================================

def _sanitize_derivative_axis(
    t: np.ndarray,
    x: np.ndarray,
    min_dt: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Collapse near-duplicate timestamps for derivative calculations only.

    Deterministic rule
    ------------------
    Scan samples in input order and form a cluster whenever consecutive
    timestamps are separated by less than min_dt. Each cluster is represented
    by its final sample. This removes extremely close Simulink solver event
    outputs that would otherwise dominate np.gradient, while preserving the
    post-event value for step-like discontinuities.

    The returned arrays are copies. The raw simulation result, canonical
    signals, and public metric keys are not modified.
    """
    min_dt = _as_positive_float("min_dt", min_dt)
    t = _as_1d_float_array("t", t)
    x = _as_1d_float_array("x", x)

    if t.size != x.size:
        raise ValueError(f"x length ({x.size}) does not match t length ({t.size}).")
    if t.size == 0:
        return t.copy(), x.copy()
    if not np.all(np.isfinite(t)):
        raise ValueError("t contains NaN or Inf.")
    if not np.all(np.isfinite(x)):
        raise ValueError("x contains NaN or Inf.")

    dt = np.diff(t)
    if not np.all(dt > 0):
        raise ValueError("t must be strictly increasing for derivative sanitization.")

    keep_indices = []
    cluster_last = 0

    for i in range(1, t.size):
        if t[i] - t[i - 1] < min_dt:
            cluster_last = i
            continue

        keep_indices.append(cluster_last)
        cluster_last = i

    keep_indices.append(cluster_last)
    keep = np.asarray(keep_indices, dtype=int)

    return t[keep].copy(), x[keep].copy()


def _resample_uniform(
    t: np.ndarray,
    x: np.ndarray,
    start_time: float,
    end_time: float,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Linearly resample x(t) to a uniform time grid.

    Reserved for a possible future RoCoF v2 implementation.
    """
    start_time = _as_finite_float("start_time", start_time)
    end_time = _as_finite_float("end_time", end_time)
    dt = _as_positive_float("dt", dt)

    if end_time <= start_time:
        raise ValueError("end_time must be greater than start_time.")

    if start_time < t[0] or end_time > t[-1]:
        raise ValueError(
            f"Resampling range [{start_time}, {end_time}] is outside time axis "
            f"[{t[0]}, {t[-1]}]."
        )

    n = int(np.floor((end_time - start_time) / dt)) + 1
    if n < 2:
        raise ValueError("Uniform resampling needs at least 2 points.")

    t_uniform = start_time + np.arange(n, dtype=float) * dt
    t_uniform = t_uniform[t_uniform <= end_time + 1e-12]

    if t_uniform.size < 2:
        raise ValueError("Uniform resampling produced fewer than 2 points.")

    x_uniform = np.interp(t_uniform, t, x)
    return t_uniform, x_uniform


def _moving_average(x: np.ndarray, window_size: int) -> np.ndarray:
    """
    Edge-preserving centered moving average with same-length output.
    """
    if not isinstance(window_size, int):
        raise TypeError("window_size must be an integer.")
    if window_size < 1:
        raise ValueError("window_size must be >= 1.")
    if window_size == 1:
        return x.copy()
    if window_size % 2 == 0:
        raise ValueError("window_size must be odd for centered moving average.")

    pad = window_size // 2
    kernel = np.ones(window_size, dtype=float) / float(window_size)

    x_pad = np.pad(x, pad_width=pad, mode="edge")
    y = np.convolve(x_pad, kernel, mode="valid")

    if y.shape != x.shape:
        raise RuntimeError(
            f"Unexpected moving average output shape: got {y.shape}, expected {x.shape}."
        )
    return y


# ============================================================
# Basic window statistics
# ============================================================

def _window_mean(x: np.ndarray, window: Tuple[int, int]) -> float:
    i0, i1 = window
    if i1 <= i0:
        raise ValueError("Window is empty.")
    return float(np.mean(x[i0:i1]))


def _window_min_with_time(
    t: np.ndarray,
    x: np.ndarray,
    window: Tuple[int, int],
) -> Tuple[float, float]:
    i0, i1 = window
    if i1 <= i0:
        raise ValueError("Window is empty.")
    local_idx = int(np.argmin(x[i0:i1]))
    idx = i0 + local_idx
    return float(x[idx]), float(t[idx])


def _window_max_with_time(
    t: np.ndarray,
    x: np.ndarray,
    window: Tuple[int, int],
) -> Tuple[float, float]:
    i0, i1 = window
    if i1 <= i0:
        raise ValueError("Window is empty.")
    local_idx = int(np.argmax(x[i0:i1]))
    idx = i0 + local_idx
    return float(x[idx]), float(t[idx])


def _compute_settling_time(
    t: np.ndarray,
    signal: np.ndarray,
    post_window: Tuple[int, int],
    target_value: float,
    band: float,
    disturbance_time: float,
) -> float:
    """
    Earliest time after the disturbance such that from that time to the end of
    simulation, the signal always remains within the target band.

    If never settled, returns NaN.
    """
    i0, i1 = post_window
    if i1 <= i0:
        raise ValueError("Post-disturbance window is empty.")

    x = signal[i0:i1]
    tt = t[i0:i1]

    within = np.abs(x - target_value) <= band

    # suffix_all_true[k] = whether all entries from k to end are True
    suffix_all_true = np.logical_and.accumulate(within[::-1])[::-1]

    true_idx = np.flatnonzero(suffix_all_true)
    if true_idx.size == 0:
        return float("nan")

    idx_local = int(true_idx[0])
    settle_time_abs = float(tt[idx_local])
    return float(settle_time_abs - disturbance_time)


# ============================================================
# Low-level scalar/array converters
# ============================================================

def _as_1d_float_array(name: str, x: Any) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    arr = np.squeeze(arr)

    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D after squeeze; got shape {arr.shape}.")
    return arr.astype(float, copy=False)


def _as_finite_float(name: str, x: Any) -> float:
    value = float(x)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite; got {value}.")
    return value


def _as_positive_float(name: str, x: Any) -> float:
    value = _as_finite_float(name, x)
    if value <= 0.0:
        raise ValueError(f"{name} must be > 0; got {value}.")
    return value
