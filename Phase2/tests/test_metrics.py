import math
from typing import Callable, Dict, List, Tuple

import numpy as np

from vsm_sim.metrics import preprocess_result, compute_metrics, compute_rocof


ABS_TOL = 1e-10
REL_TOL = 1e-8

EXPECTED_PUBLIC_KEYS = [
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
    "f_ss",
    "V_ss",
    "V_pre",
]


def assert_close(
    name: str,
    actual: float,
    expected: float,
    abs_tol: float = ABS_TOL,
    rel_tol: float = REL_TOL,
) -> None:
    if not math.isclose(actual, expected, abs_tol=abs_tol, rel_tol=rel_tol):
        raise AssertionError(
            f"{name} mismatch: actual={actual}, expected={expected}, "
            f"abs_tol={abs_tol}, rel_tol={rel_tol}"
        )


def assert_true(name: str, condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(f"{name} failed: {message}")


def assert_is_nan(name: str, value: float) -> None:
    if not math.isnan(value):
        raise AssertionError(f"{name} should be NaN, got {value}")


def assert_raises(name: str, func: Callable[[], None], expected_exc: type) -> None:
    try:
        func()
    except expected_exc:
        return
    except Exception as exc:
        raise AssertionError(
            f"{name} raised {type(exc).__name__}, expected {expected_exc.__name__}"
        ) from exc
    else:
        raise AssertionError(f"{name} did not raise {expected_exc.__name__}")


def make_time_axis(t_start: float = 0.0, t_end: float = 3.0, dt: float = 0.1) -> np.ndarray:
    n = int(round((t_end - t_start) / dt))
    t = t_start + np.arange(n + 1, dtype=float) * dt
    return np.round(t, 12)


def make_base_result() -> Dict:
    """
    Standard valid result:
    - disturbance_time = 1.0 s
    - constant freq = 50 Hz
    - constant voltage = 1.0 pu
    """
    t = make_time_axis(0.0, 3.0, 0.1)

    freq = np.full_like(t, 50.0)
    voltage = np.full_like(t, 1.0)
    P = np.zeros_like(t)
    Q = np.zeros_like(t)

    return {
        "meta": {
            "disturbance_time": 1.0,
            "f_ref": 50.0,
            "V_ref": 1.0,
        },
        "t": t.tolist(),
        "signals": {
            "freq": freq.tolist(),
            "voltage": voltage.tolist(),
            "P": P.tolist(),
            "Q": Q.tolist(),
        },
    }


# ============================================================
# Step 3 tests: preprocessing
# ============================================================

def test_preprocess_known_case() -> None:
    result = make_base_result()
    normalized = preprocess_result(result)

    t = normalized["t"]
    idx_step = normalized["_derived"]["idx_step"]
    pre_window = normalized["_derived"]["pre_window"]
    post_window = normalized["_derived"]["post_window"]
    ss_window = normalized["_derived"]["ss_window"]

    assert_true("normalized_t_is_ndarray", isinstance(t, np.ndarray), "t should be ndarray")
    assert_true("idx_step_type", isinstance(idx_step, int), "idx_step should be int")
    assert_true("idx_step_value", idx_step == 10, f"expected idx_step=10, got {idx_step}")
    assert_true("pre_window", pre_window == (8, 10), f"unexpected pre_window={pre_window}")
    assert_true(
        "post_window",
        post_window == (10, len(t)),
        f"unexpected post_window={post_window}",
    )
    assert_true(
        "ss_window",
        ss_window == (25, len(t)),
        f"unexpected ss_window={ss_window}",
    )


def test_invalid_non_monotonic_time() -> None:
    result = make_base_result()
    result["t"] = [0.0, 0.1, 0.2, 0.2, 0.4, 1.0, 1.1, 1.2]

    n = len(result["t"])
    result["signals"]["freq"] = [50.0] * n
    result["signals"]["voltage"] = [1.0] * n
    result["signals"]["P"] = [0.0] * n
    result["signals"]["Q"] = [0.0] * n

    assert_raises(
        "invalid_non_monotonic_time",
        lambda: preprocess_result(result),
        ValueError,
    )


def test_invalid_length_mismatch() -> None:
    result = make_base_result()
    result["signals"]["freq"] = result["signals"]["freq"][:-1]

    assert_raises(
        "invalid_length_mismatch",
        lambda: preprocess_result(result),
        ValueError,
    )


def test_invalid_missing_signal() -> None:
    result = make_base_result()
    del result["signals"]["voltage"]

    assert_raises(
        "invalid_missing_signal",
        lambda: preprocess_result(result),
        KeyError,
    )


def test_invalid_nan_signal() -> None:
    result = make_base_result()
    freq = np.array(result["signals"]["freq"], dtype=float)
    freq[5] = np.nan
    result["signals"]["freq"] = freq.tolist()

    assert_raises(
        "invalid_nan_signal",
        lambda: preprocess_result(result),
        ValueError,
    )


def test_invalid_inf_signal() -> None:
    result = make_base_result()
    voltage = np.array(result["signals"]["voltage"], dtype=float)
    voltage[7] = np.inf
    result["signals"]["voltage"] = voltage.tolist()

    assert_raises(
        "invalid_inf_signal",
        lambda: preprocess_result(result),
        ValueError,
    )


def test_invalid_disturbance_out_of_range() -> None:
    result = make_base_result()
    result["meta"]["disturbance_time"] = 10.0

    assert_raises(
        "invalid_disturbance_out_of_range",
        lambda: preprocess_result(result),
        ValueError,
    )


def test_legacy_t_step_alias() -> None:
    result = make_base_result()
    result["meta"] = {
        "t_step": 1.0,
        "f_ref": 50.0,
        "V_ref": 1.0,
    }

    metrics = compute_metrics(result)
    assert_close("legacy_alias_nadir_time", metrics["nadir_time"], 1.0)


# ============================================================
# Step 4 tests: nadir / peak / excursions / voltage deviation
# ============================================================

def test_metrics_known_case_step4() -> None:
    """
    Expected:
        nadir = 49.96 at t=1.0
        freq_peak = 50.02 at t=1.2
        overshoot = 0.02
        undershoot = 0.04
        max_voltage_dev = 0.03
        f_ss = 50.0
        V_pre = 1.0
    """
    result = make_base_result()
    t = np.array(result["t"], dtype=float)

    freq = np.array(result["signals"]["freq"], dtype=float)
    voltage = np.array(result["signals"]["voltage"], dtype=float)

    freq[np.isclose(t, 1.0)] = 49.96
    freq[np.isclose(t, 1.1)] = 49.99
    freq[np.isclose(t, 1.2)] = 50.02

    voltage[np.isclose(t, 1.0)] = 0.97
    voltage[np.isclose(t, 1.1)] = 0.99
    voltage[np.isclose(t, 1.2)] = 1.01

    result["signals"]["freq"] = freq.tolist()
    result["signals"]["voltage"] = voltage.tolist()

    metrics = compute_metrics(result)

    expected = {
        "nadir": 49.96,
        "nadir_time": 1.0,
        "freq_peak": 50.02,
        "peak_time": 1.2,
        "overshoot": 0.02,
        "undershoot": 0.04,
        "max_voltage_dev": 0.03,
        "f_ss": 50.0,
        "V_pre": 1.0,
    }

    for key, expected_value in expected.items():
        assert_close(key, metrics[key], expected_value)


def test_metrics_zero_disturbance_case() -> None:
    result = make_base_result()
    metrics = compute_metrics(result)

    expected = {
        "nadir": 50.0,
        "nadir_time": 1.0,
        "freq_peak": 50.0,
        "peak_time": 1.0,
        "overshoot": 0.0,
        "undershoot": 0.0,
        "max_voltage_dev": 0.0,
        "f_ss": 50.0,
        "V_pre": 1.0,
        "V_ss": 1.0,
        "steady_state_error_freq": 0.0,
        "steady_state_error_voltage": 0.0,
        "settling_time_freq": 0.0,
        "settling_time_voltage": 0.0,
    }

    for key, expected_value in expected.items():
        assert_close(key, metrics[key], expected_value)


def test_normal_disturbance_case_returns_all_metrics() -> None:
    """
    Step 8 required normal-disturbance case:
    must return all formal public metrics and all values should be numeric.
    """
    result = make_base_result()
    t = np.array(result["t"], dtype=float)

    freq = np.array(result["signals"]["freq"], dtype=float)
    voltage = np.array(result["signals"]["voltage"], dtype=float)
    P = np.array(result["signals"]["P"], dtype=float)
    Q = np.array(result["signals"]["Q"], dtype=float)

    # Normal disturbance: dip -> recovery -> mild overshoot
    freq[np.isclose(t, 1.0)] = 49.94
    freq[np.isclose(t, 1.1)] = 49.97
    freq[np.isclose(t, 1.2)] = 49.99
    freq[np.isclose(t, 1.3)] = 50.01
    freq[np.isclose(t, 1.4)] = 50.005

    voltage[np.isclose(t, 1.0)] = 0.96
    voltage[np.isclose(t, 1.1)] = 0.985
    voltage[np.isclose(t, 1.2)] = 0.995
    voltage[np.isclose(t, 1.3)] = 1.003

    P[t >= 1.0] = 0.05
    Q[t >= 1.0] = -0.01

    result["signals"]["freq"] = freq.tolist()
    result["signals"]["voltage"] = voltage.tolist()
    result["signals"]["P"] = P.tolist()
    result["signals"]["Q"] = Q.tolist()

    metrics = compute_metrics(result)

    for key in EXPECTED_PUBLIC_KEYS:
        assert_true(
            f"normal_case_missing_{key}",
            key in metrics,
            f"normal disturbance case missing key '{key}'",
        )
        assert_true(
            f"normal_case_type_{key}",
            isinstance(metrics[key], float),
            f"expected float for key '{key}', got {type(metrics[key]).__name__}",
        )

    assert_true(
        "normal_case_nadir_below_nominal",
        metrics["nadir"] < 50.0,
        f"expected nadir < 50.0, got {metrics['nadir']}",
    )
    assert_true(
        "normal_case_voltage_dev_positive",
        metrics["max_voltage_dev"] > 0.0,
        f"expected positive voltage deviation, got {metrics['max_voltage_dev']}",
    )


# ============================================================
# Step 5 tests: RoCoF
# ============================================================

def test_rocof_constant_signal() -> None:
    result = make_base_result()
    metrics = compute_metrics(result)

    assert_close("rocof_max", metrics["rocof_max"], 0.0, abs_tol=1e-12, rel_tol=1e-9)
    assert_close("rocof_min", metrics["rocof_min"], 0.0, abs_tol=1e-12, rel_tol=1e-9)
    assert_close("rocof_abs_max", metrics["rocof_abs_max"], 0.0, abs_tol=1e-12, rel_tol=1e-9)


def test_rocof_monotonic_ramp_after_disturbance() -> None:
    result = make_base_result()
    t = np.array(result["t"], dtype=float)
    freq = np.array(result["signals"]["freq"], dtype=float)

    slope = 0.2  # Hz/s
    mask = t >= 1.0
    freq[mask] = 50.0 + slope * (t[mask] - 1.0)

    result["signals"]["freq"] = freq.tolist()
    metrics = compute_metrics(result)

    assert_true(
        "rocof_max_positive",
        metrics["rocof_max"] > 0.0,
        f"expected positive rocof_max, got {metrics['rocof_max']}",
    )
    assert_true(
        "rocof_abs_max_reasonable",
        abs(metrics["rocof_abs_max"] - slope) < 0.08,
        f"expected rocof_abs_max close to {slope}, got {metrics['rocof_abs_max']}",
    )
    assert_true(
        "rocof_min_not_large_negative",
        metrics["rocof_min"] > -0.08,
        f"expected rocof_min not strongly negative, got {metrics['rocof_min']}",
    )
    assert_true(
        "rocof_abs_max_time_in_window",
        1.0 <= metrics["rocof_abs_max_time"] <= 2.0,
        f"unexpected rocof_abs_max_time={metrics['rocof_abs_max_time']}",
    )


def test_rocof_step_drop_event() -> None:
    result = make_base_result()
    t = np.array(result["t"], dtype=float)
    freq = np.array(result["signals"]["freq"], dtype=float)

    freq[t >= 1.0] = 49.9
    result["signals"]["freq"] = freq.tolist()

    metrics = compute_metrics(result)

    assert_true(
        "rocof_min_negative",
        metrics["rocof_min"] < 0.0,
        f"expected negative rocof_min, got {metrics['rocof_min']}",
    )
    assert_true(
        "rocof_abs_matches_negative_event",
        abs(metrics["rocof_abs_max"] - abs(metrics["rocof_min"])) < 1e-8
        or metrics["rocof_abs_max"] >= abs(metrics["rocof_min"]) - 1e-8,
        "rocof_abs_max should correspond to the strongest event magnitude",
    )
    assert_true(
        "rocof_min_time_in_window",
        1.0 <= metrics["rocof_min_time"] <= 2.0,
        f"unexpected rocof_min_time={metrics['rocof_min_time']}",
    )


def test_rocof_near_duplicate_timestamps_around_disturbance() -> None:
    """
    Simulink variable-step output can emit event samples separated by tiny dt.
    RoCoF should ignore that numerical spacing for derivative purposes only.
    """
    t = np.concatenate(
        [
            make_time_axis(0.0, 0.9, 0.1),
            np.array([1.0, 1.0 + 1e-12], dtype=float),
            make_time_axis(1.1, 3.0, 0.1),
        ]
    )

    freq = np.full_like(t, 50.0)
    voltage = np.full_like(t, 1.0)
    P = np.zeros_like(t)
    Q = np.zeros_like(t)

    near_duplicate_idx = int(np.searchsorted(t, 1.0, side="right"))
    freq[near_duplicate_idx:] = 49.9

    result = {
        "meta": {
            "disturbance_time": 1.0,
            "f_ref": 50.0,
            "V_ref": 1.0,
        },
        "t": t.tolist(),
        "signals": {
            "freq": freq.tolist(),
            "voltage": voltage.tolist(),
            "P": P.tolist(),
            "Q": Q.tolist(),
        },
    }

    metrics = compute_metrics(result)

    for key in ["rocof_max", "rocof_min", "rocof_abs_max"]:
        assert_true(
            f"near_duplicate_{key}_finite",
            math.isfinite(metrics[key]),
            f"expected finite {key}, got {metrics[key]}",
        )

    assert_true(
        "near_duplicate_rocof_reasonable",
        metrics["rocof_abs_max"] < 2.0,
        f"near-duplicate timestamp produced unreasonable RoCoF={metrics['rocof_abs_max']}",
    )
    assert_true(
        "near_duplicate_rocof_min_negative",
        metrics["rocof_min"] < 0.0,
        f"expected negative RoCoF for frequency drop, got {metrics['rocof_min']}",
    )


def test_rocof_uniform_ramp_preserves_expected_slope_without_smoothing() -> None:
    result = make_base_result()
    t = np.array(result["t"], dtype=float)
    freq = np.array(result["signals"]["freq"], dtype=float)

    slope = 0.2  # Hz/s
    mask = t >= 1.0
    freq[mask] = 50.0 + slope * (t[mask] - 1.0)

    result["signals"]["freq"] = freq.tolist()
    normalized = preprocess_result(result)

    metrics = compute_rocof(normalized, smooth_window=1)

    assert_close(
        "uniform_ramp_rocof_abs_max",
        metrics["rocof_abs_max"],
        slope,
        abs_tol=1e-10,
        rel_tol=1e-8,
    )
    assert_true(
        "uniform_ramp_no_large_negative",
        metrics["rocof_min"] >= -1e-10,
        f"expected no negative RoCoF for monotonic ramp, got {metrics['rocof_min']}",
    )


# ============================================================
# Step 6 tests: settling / steady-state error
# ============================================================

def test_step6_known_settling_case() -> None:
    """
    Frequency:
        earliest permanently-inside time = 1.3 s
        -> settling_time_freq = 0.3 s

    Voltage:
        earliest permanently-inside time = 1.2 s
        -> settling_time_voltage = 0.2 s
    """
    result = make_base_result()
    t = np.array(result["t"], dtype=float)

    freq = np.array(result["signals"]["freq"], dtype=float)
    voltage = np.array(result["signals"]["voltage"], dtype=float)

    freq[np.isclose(t, 1.0)] = 49.90
    freq[np.isclose(t, 1.1)] = 49.97
    freq[np.isclose(t, 1.2)] = 49.985
    freq[np.isclose(t, 1.3)] = 49.995
    freq[np.isclose(t, 1.4)] = 50.005

    voltage[np.isclose(t, 1.0)] = 0.95
    voltage[np.isclose(t, 1.1)] = 0.985
    voltage[np.isclose(t, 1.2)] = 0.992
    voltage[np.isclose(t, 1.3)] = 1.005

    result["signals"]["freq"] = freq.tolist()
    result["signals"]["voltage"] = voltage.tolist()

    metrics = compute_metrics(result)

    assert_close("f_ss", metrics["f_ss"], 50.0)
    assert_close("V_ss", metrics["V_ss"], 1.0)
    assert_close("steady_state_error_freq", metrics["steady_state_error_freq"], 0.0)
    assert_close("steady_state_error_voltage", metrics["steady_state_error_voltage"], 0.0)

    assert_close("settling_time_freq", metrics["settling_time_freq"], 0.3, abs_tol=1e-9)
    assert_close("settling_time_voltage", metrics["settling_time_voltage"], 0.2, abs_tol=1e-9)


def test_step6_nonzero_steady_state_error_case() -> None:
    result = make_base_result()
    t = np.array(result["t"], dtype=float)

    freq = np.array(result["signals"]["freq"], dtype=float)
    voltage = np.array(result["signals"]["voltage"], dtype=float)

    freq[t >= 1.5] = 49.98
    voltage[t >= 1.5] = 0.99

    result["signals"]["freq"] = freq.tolist()
    result["signals"]["voltage"] = voltage.tolist()

    metrics = compute_metrics(result)

    assert_close("f_ss", metrics["f_ss"], 49.98, abs_tol=1e-12)
    assert_close("V_ss", metrics["V_ss"], 0.99, abs_tol=1e-12)
    assert_close("steady_state_error_freq", metrics["steady_state_error_freq"], -0.02, abs_tol=1e-12)
    assert_close("steady_state_error_voltage", metrics["steady_state_error_voltage"], -0.01, abs_tol=1e-12)


def test_step6_never_settles_case() -> None:
    result = make_base_result()
    t = np.array(result["t"], dtype=float)

    freq = np.array(result["signals"]["freq"], dtype=float)
    voltage = np.array(result["signals"]["voltage"], dtype=float)

    mask = t >= 1.0
    idx = np.flatnonzero(mask)

    for k, i in enumerate(idx):
        freq[i] = 49.98 if (k % 2 == 0) else 50.02
        voltage[i] = 0.985 if (k % 2 == 0) else 1.015

    result["signals"]["freq"] = freq.tolist()
    result["signals"]["voltage"] = voltage.tolist()

    metrics = compute_metrics(result)

    assert_close("f_ss", metrics["f_ss"], 50.0, abs_tol=1e-12)
    assert_close("V_ss", metrics["V_ss"], 1.0, abs_tol=1e-12)
    assert_is_nan("settling_time_freq", metrics["settling_time_freq"])
    assert_is_nan("settling_time_voltage", metrics["settling_time_voltage"])


def test_short_simulation_case_returns_nan_settling() -> None:
    """
    Step 8 required short-simulation case:
    the simulation ends before the signal has had enough time to settle.
    Expect settling times to be NaN.
    """
    t = make_time_axis(0.0, 1.2, 0.1)  # very short after disturbance
    freq = np.full_like(t, 50.0)
    voltage = np.full_like(t, 1.0)
    P = np.zeros_like(t)
    Q = np.zeros_like(t)

    # Disturbance at 1.0 s, but simulation ends at 1.2 s.
    # Signal is still clearly outside the band at the end.
    freq[np.isclose(t, 1.0)] = 49.90
    freq[np.isclose(t, 1.1)] = 49.92
    freq[np.isclose(t, 1.2)] = 49.94

    voltage[np.isclose(t, 1.0)] = 0.95
    voltage[np.isclose(t, 1.1)] = 0.96
    voltage[np.isclose(t, 1.2)] = 0.97

    result = {
        "meta": {
            "disturbance_time": 1.0,
            "f_ref": 50.0,
            "V_ref": 1.0,
        },
        "t": t.tolist(),
        "signals": {
            "freq": freq.tolist(),
            "voltage": voltage.tolist(),
            "P": P.tolist(),
            "Q": Q.tolist(),
        },
    }

    metrics = compute_metrics(result)

    assert_is_nan("short_case_settling_time_freq", metrics["settling_time_freq"])
    assert_is_nan("short_case_settling_time_voltage", metrics["settling_time_voltage"])


# ============================================================
# Step 7 tests: formal interface / schema / ordering
# ============================================================

def test_step7_public_keys_exist() -> None:
    result = make_base_result()
    metrics = compute_metrics(result)

    for key in EXPECTED_PUBLIC_KEYS:
        assert_true(
            f"missing_key_{key}",
            key in metrics,
            f"compute_metrics output is missing key '{key}'",
        )


def test_step7_public_key_order_is_fixed() -> None:
    result = make_base_result()
    metrics = compute_metrics(result)

    actual_keys = list(metrics.keys())
    assert_true(
        "public_key_order",
        actual_keys == EXPECTED_PUBLIC_KEYS,
        f"unexpected key order.\nactual={actual_keys}\nexpected={EXPECTED_PUBLIC_KEYS}",
    )


def test_step7_output_values_are_numeric() -> None:
    result = make_base_result()
    metrics = compute_metrics(result)

    for key in EXPECTED_PUBLIC_KEYS:
        value = metrics[key]
        assert_true(
            f"value_type_{key}",
            isinstance(value, float),
            f"expected float for key '{key}', got {type(value).__name__}",
        )


def test_step7_formal_entry_returns_dict() -> None:
    result = make_base_result()
    metrics = compute_metrics(result)

    assert_true(
        "formal_entry_returns_dict",
        isinstance(metrics, dict),
        f"compute_metrics should return dict, got {type(metrics).__name__}",
    )


# ============================================================
# Test runner
# ============================================================

def run_all_tests() -> Tuple[int, int]:
    tests: List[Tuple[str, Callable[[], None]]] = [
        # Step 3
        ("test_preprocess_known_case", test_preprocess_known_case),
        ("test_invalid_non_monotonic_time", test_invalid_non_monotonic_time),
        ("test_invalid_length_mismatch", test_invalid_length_mismatch),
        ("test_invalid_missing_signal", test_invalid_missing_signal),
        ("test_invalid_nan_signal", test_invalid_nan_signal),
        ("test_invalid_inf_signal", test_invalid_inf_signal),
        ("test_invalid_disturbance_out_of_range", test_invalid_disturbance_out_of_range),
        ("test_legacy_t_step_alias", test_legacy_t_step_alias),

        # Step 4 / Step 8 normal + zero disturbance
        ("test_metrics_known_case_step4", test_metrics_known_case_step4),
        ("test_metrics_zero_disturbance_case", test_metrics_zero_disturbance_case),
        ("test_normal_disturbance_case_returns_all_metrics", test_normal_disturbance_case_returns_all_metrics),

        # Step 5
        ("test_rocof_constant_signal", test_rocof_constant_signal),
        ("test_rocof_monotonic_ramp_after_disturbance", test_rocof_monotonic_ramp_after_disturbance),
        ("test_rocof_step_drop_event", test_rocof_step_drop_event),
        ("test_rocof_near_duplicate_timestamps_around_disturbance", test_rocof_near_duplicate_timestamps_around_disturbance),
        ("test_rocof_uniform_ramp_preserves_expected_slope_without_smoothing", test_rocof_uniform_ramp_preserves_expected_slope_without_smoothing),

        # Step 6 / Step 8 short simulation
        ("test_step6_known_settling_case", test_step6_known_settling_case),
        ("test_step6_nonzero_steady_state_error_case", test_step6_nonzero_steady_state_error_case),
        ("test_step6_never_settles_case", test_step6_never_settles_case),
        ("test_short_simulation_case_returns_nan_settling", test_short_simulation_case_returns_nan_settling),

        # Step 7
        ("test_step7_public_keys_exist", test_step7_public_keys_exist),
        ("test_step7_public_key_order_is_fixed", test_step7_public_key_order_is_fixed),
        ("test_step7_output_values_are_numeric", test_step7_output_values_are_numeric),
        ("test_step7_formal_entry_returns_dict", test_step7_formal_entry_returns_dict),
    ]

    passed = 0
    failed = 0

    print("=" * 80)
    print("Running test_metrics_full.py")
    print("=" * 80)

    for name, test_func in tests:
        try:
            test_func()
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
        else:
            passed += 1
            print(f"[PASS] {name}")

    print("=" * 80)
    print(f"Summary: passed={passed}, failed={failed}, total={len(tests)}")
    print("=" * 80)

    return passed, failed


def main() -> None:
    passed, failed = run_all_tests()
    if failed > 0:
        raise SystemExit(1)
    raise SystemExit(0)


if __name__ == "__main__":
    main()
