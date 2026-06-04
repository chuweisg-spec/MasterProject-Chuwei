import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from vsm_sim.dynamic_only_gamma_sensitivity import (
    DynamicOnlyGammaSensitivityConfig,
    build_pairwise_vs_gamma1,
    build_slope_summary,
    classify_slope_direction,
    materialize_dynamic_only_rows,
    output_paths,
    run_dynamic_only_gamma_sensitivity,
)


SELECTOR = "gamma_risk_effort_linear"


def test_dynamic_only_score_excludes_j_d_and_control_effort() -> None:
    rows = materialize_dynamic_only_rows(
        candidate_rows=_base_candidate_rows(),
        gamma_rows=[
            _gamma_row(gamma=1.0, j_value=0.1, d_value=1.0, effort=1.0),
        ],
    )

    row = rows[0]
    assert row["selected_J"] == pytest.approx(0.1)
    assert row["selected_D"] == pytest.approx(1.0)
    assert row["normalized_control_effort"] == pytest.approx(1.0)
    assert row["dynamic_only_score"] == pytest.approx(0.0)
    assert row["frequency_only_score"] == pytest.approx(0.0)

    score_if_effort_were_included = 1.0 / 5.0
    assert row["dynamic_only_score"] != pytest.approx(score_if_effort_were_included)


def test_normalization_uses_all_candidate_rows_not_only_selected_gamma_rows() -> None:
    rows = materialize_dynamic_only_rows(
        candidate_rows=_base_candidate_rows(),
        gamma_rows=[
            _gamma_row(gamma=1.0, j_value=0.1, d_value=1.0, effort=1.0),
            _gamma_row(gamma=2.0, j_value=0.2, d_value=2.0, effort=0.0),
        ],
    )

    gamma2 = _row_for(rows, gamma=2.0)

    assert gamma2["norm_rocof_abs_max"] == pytest.approx(0.5)
    assert gamma2["norm_nadir_deviation"] == pytest.approx(0.5)
    assert gamma2["norm_settling_time_freq"] == pytest.approx(0.5)
    assert gamma2["norm_max_voltage_dev"] == pytest.approx(0.5)
    assert gamma2["dynamic_only_score"] == pytest.approx(0.5)
    assert gamma2["candidate_count_for_scenario"] == 3


def test_zero_metric_range_is_handled_safely() -> None:
    rows = materialize_dynamic_only_rows(
        candidate_rows=[
            _candidate_row(j_value=0.1, d_value=1.0, rocof=1.0, nadir=0.0, settling=0.0, voltage=0.0),
            _candidate_row(j_value=0.2, d_value=2.0, rocof=1.0, nadir=10.0, settling=10.0, voltage=1.0),
        ],
        gamma_rows=[
            _gamma_row(gamma=1.0, j_value=0.2, d_value=2.0, effort=0.5),
        ],
    )

    row = rows[0]
    assert row["norm_rocof_abs_max"] == pytest.approx(0.0)
    assert row["zero_range_rocof_abs_max"] is True
    assert row["norm_nadir_deviation"] == pytest.approx(1.0)
    assert row["dynamic_only_score"] == pytest.approx(0.75)


def test_pairwise_gamma_vs_one_comparison_is_correct() -> None:
    evaluated = materialize_dynamic_only_rows(
        candidate_rows=_base_candidate_rows(),
        gamma_rows=[
            _gamma_row(gamma=1.0, j_value=0.1, d_value=1.0, effort=1.0),
            _gamma_row(gamma=2.0, j_value=0.2, d_value=2.0, effort=0.0),
        ],
    )

    pairwise = build_pairwise_vs_gamma1(evaluated)

    assert len(pairwise) == 1
    row = pairwise[0]
    assert row["gamma"] == pytest.approx(2.0)
    assert row["delta_dynamic_only_score"] == pytest.approx(0.5)
    assert row["delta_frequency_only_score"] == pytest.approx(0.5)
    assert row["delta_rocof_abs_max"] == pytest.approx(50.0)
    assert row["delta_nadir_deviation"] == pytest.approx(5.0)
    assert row["delta_settling_time_freq"] == pytest.approx(5.0)
    assert row["delta_max_voltage_dev"] == pytest.approx(0.5)
    assert row["delta_selected_J"] == pytest.approx(0.1)
    assert row["delta_selected_D"] == pytest.approx(1.0)
    assert row["delta_normalized_control_effort"] == pytest.approx(-1.0)


def test_slope_direction_classification_is_correct() -> None:
    assert classify_slope_direction(1e-3) == "positive"
    assert classify_slope_direction(-1e-3) == "negative"
    assert classify_slope_direction(0.0) == "flat"

    slope_rows = build_slope_summary(
        [
            _evaluated_row(disturbance=0.02, gamma=1.0, dynamic=0.0, frequency=1.0),
            _evaluated_row(disturbance=0.02, gamma=2.0, dynamic=1.0, frequency=0.0),
            _evaluated_row(disturbance=0.05, gamma=1.0, dynamic=1.0, frequency=0.5),
            _evaluated_row(disturbance=0.05, gamma=2.0, dynamic=0.0, frequency=0.5),
        ]
    )

    positive = _row_for(slope_rows, row_type="selector_scenario", disturbance_mag=0.02)
    negative = _row_for(slope_rows, row_type="selector_scenario", disturbance_mag=0.05)
    aggregate = _row_for(slope_rows, row_type="selector_aggregate")

    assert positive["dynamic_only_score_slope_direction"] == "positive"
    assert positive["frequency_only_score_slope_direction"] == "negative"
    assert negative["dynamic_only_score_slope_direction"] == "negative"
    assert negative["frequency_only_score_slope_direction"] == "flat"
    assert aggregate["dynamic_only_positive_slope_count"] == 1
    assert aggregate["dynamic_only_negative_slope_count"] == 1
    assert aggregate["dynamic_only_flat_slope_count"] == 0
    assert aggregate["frequency_only_negative_slope_count"] == 1
    assert aggregate["frequency_only_flat_slope_count"] == 1


def test_cli_writes_all_expected_files(tmp_path: Path) -> None:
    candidate_csv = _write_csv(tmp_path / "candidates.csv", _base_candidate_rows())
    gamma_csv = _write_csv(
        tmp_path / "gamma.csv",
        [
            _gamma_row(gamma=1.0, j_value=0.1, d_value=1.0, effort=1.0),
            _gamma_row(gamma=2.0, j_value=0.2, d_value=2.0, effort=0.0),
        ],
    )
    output_dir = tmp_path / "out"
    script = Path(__file__).resolve().parents[1] / "experiments" / "analyze_dynamic_only_gamma_sensitivity.py"

    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--candidate-csv",
            str(candidate_csv),
            "--gamma-results-csv",
            str(gamma_csv),
            "--output-dir",
            str(output_dir),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert "MATLAB/Simulink simulations run: 0" in completed.stdout
    for path in output_paths(output_dir).values():
        assert path.exists()


def test_run_refuses_overwrite_and_does_not_require_matlab(tmp_path: Path) -> None:
    candidate_csv = _write_csv(tmp_path / "candidates.csv", _base_candidate_rows())
    gamma_csv = _write_csv(
        tmp_path / "gamma.csv",
        [
            _gamma_row(gamma=1.0, j_value=0.1, d_value=1.0, effort=1.0),
        ],
    )
    config = DynamicOnlyGammaSensitivityConfig(
        candidate_csv=candidate_csv,
        gamma_results_csv=gamma_csv,
        output_dir=tmp_path / "out",
    )

    result = run_dynamic_only_gamma_sensitivity(config)

    assert len(result.evaluated_rows) == 1
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_dynamic_only_gamma_sensitivity(config)

    import_check = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                f"sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r}); "
                "import vsm_sim.dynamic_only_gamma_sensitivity; "
                "print('matlab.engine' in sys.modules)"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert import_check.returncode == 0, import_check.stderr
    assert import_check.stdout.strip() == "False"


def _base_candidate_rows() -> list[dict[str, object]]:
    return [
        _candidate_row(j_value=0.1, d_value=1.0, rocof=0.0, nadir=0.0, settling=0.0, voltage=0.0),
        _candidate_row(j_value=0.2, d_value=2.0, rocof=50.0, nadir=5.0, settling=5.0, voltage=0.5),
        _candidate_row(j_value=0.3, d_value=3.0, rocof=100.0, nadir=10.0, settling=10.0, voltage=1.0),
    ]


def _candidate_row(
    *,
    j_value: float,
    d_value: float,
    rocof: float,
    nadir: float,
    settling: float,
    voltage: float,
    scr: float = 2.0,
    disturbance: float = 0.02,
) -> dict[str, object]:
    return {
        "case_id": f"case_J_{j_value}_D_{d_value}",
        "SCR": scr,
        "disturbance_mag": disturbance,
        "J": j_value,
        "D": d_value,
        "rocof_abs_max": rocof,
        "nadir_deviation": nadir,
        "settling_time_freq": settling,
        "max_voltage_dev": voltage,
        "status": "success",
    }


def _gamma_row(
    *,
    gamma: float,
    j_value: float,
    d_value: float,
    effort: float,
    scr: float = 2.0,
    disturbance: float = 0.02,
    selector: str = SELECTOR,
) -> dict[str, object]:
    return {
        "selector_type": selector,
        "SCR": scr,
        "disturbance_mag": disturbance,
        "gamma": gamma,
        "selected_J": j_value,
        "selected_D": d_value,
        "normalized_control_effort": effort,
    }


def _evaluated_row(
    *,
    gamma: float,
    dynamic: float,
    frequency: float,
    disturbance: float,
    selector: str = SELECTOR,
) -> dict[str, object]:
    return {
        "selector_type": selector,
        "SCR": 2.0,
        "disturbance_mag": disturbance,
        "gamma": gamma,
        "dynamic_only_score": dynamic,
        "frequency_only_score": frequency,
    }


def _write_csv(path: Path, rows: list[dict[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _row_for(rows: list[dict[str, object]], **criteria: object) -> dict[str, object]:
    for row in rows:
        matched = True
        for key, expected in criteria.items():
            value = row.get(key)
            if isinstance(expected, float):
                matched = matched and value == pytest.approx(expected)
            else:
                matched = matched and value == expected
        if matched:
            return row
    raise AssertionError(f"No row matched {criteria}: {rows}")
