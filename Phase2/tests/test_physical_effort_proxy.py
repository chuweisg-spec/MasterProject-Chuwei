import json
from pathlib import Path

import pandas as pd
import pytest

from vsm_sim.physical_effort_proxy import (
    PhysicalEffortProxyConfig,
    build_physical_correlation_summary,
    build_physical_pareto_conflict_summary,
    build_trace_metrics_rows,
    compute_trace_physical_effort_metrics,
    resolve_raw_json_path,
    run_physical_effort_proxy_analysis,
)


def _trace(
    *,
    t: list[float],
    p: list[float],
    q: list[float],
    voltage: list[float],
    disturbance_time: float | None = 1.0,
) -> dict[str, object]:
    meta = {} if disturbance_time is None else {"disturbance_time": disturbance_time}
    return {
        "t": t,
        "signals": {
            "freq": [50.0 for _ in t],
            "voltage": voltage,
            "P": p,
            "Q": q,
        },
        "meta": meta,
    }


def _sweep_df(raw_dir: Path) -> pd.DataFrame:
    rows = []
    values = [
        ("case_low", 0.1, 1.0, 5.0, 5.0, [0.0, 0.0, 1.0]),
        ("case_mid", 0.2, 2.0, 2.0, 2.0, [0.0, 0.0, 3.0]),
        ("case_high", 0.3, 3.0, 1.0, 0.5, [0.0, 0.0, 5.0]),
    ]
    for case_id, j_value, d_value, score, rocof, p_values in values:
        path = raw_dir / f"{case_id}.json"
        _write_json(
            path,
            _trace(
                t=[0.0, 1.0, 2.0],
                p=p_values,
                q=[0.0, 0.0, d_value],
                voltage=[1.0, 1.0, 1.0],
                disturbance_time=1.0,
            ),
        )
        rows.append(
            {
                "case_id": case_id,
                "SCR": 2.0,
                "disturbance_mag": 0.02,
                "J": j_value,
                "D": d_value,
                "score": score,
                "rocof_abs_max": rocof,
                "nadir_deviation": 0.1,
                "settling_time_freq": 0.2,
                "max_voltage_dev": 0.01,
                "status": "success",
                "raw_json_path": str(path),
            }
        )
    return pd.DataFrame(rows)


def _schedule_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "source_file": "closed_loop_jd_sweep_summary.csv",
                "SCR": 2.0,
                "disturbance_mag": 0.02,
                "gamma": 1.0,
                "selector_type": "gamma_effort_budget",
                "selected_J": 0.3,
                "selected_D": 3.0,
                "gamma_changed_action_vs_gamma_1": False,
            },
            {
                "source_file": "closed_loop_jd_sweep_summary.csv",
                "SCR": 2.0,
                "disturbance_mag": 0.02,
                "gamma": 2.0,
                "selector_type": "gamma_effort_budget",
                "selected_J": 0.1,
                "selected_D": 1.0,
                "gamma_changed_action_vs_gamma_1": True,
            },
        ]
    )


def _effort_candidate_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "SCR": 2.0,
                "disturbance_mag": 0.02,
                "J": 0.1,
                "D": 1.0,
                "gamma_dynamic": 1.0,
                "gamma_effort": 1.0,
                "dynamic_safe": False,
                "normalized_effort_safe": True,
            },
            {
                "SCR": 2.0,
                "disturbance_mag": 0.02,
                "J": 0.2,
                "D": 2.0,
                "gamma_dynamic": 1.0,
                "gamma_effort": 1.0,
                "dynamic_safe": True,
                "normalized_effort_safe": True,
            },
            {
                "SCR": 2.0,
                "disturbance_mag": 0.02,
                "J": 0.3,
                "D": 3.0,
                "gamma_dynamic": 1.0,
                "gamma_effort": 1.0,
                "dynamic_safe": True,
                "normalized_effort_safe": True,
            },
        ]
    )


def test_apparent_power_calculation() -> None:
    metrics = compute_trace_physical_effort_metrics(
        _trace(
            t=[0.0, 1.0],
            p=[3.0, 0.0],
            q=[4.0, 5.0],
            voltage=[1.0, 1.0],
            disturbance_time=1.0,
        )
    )

    assert metrics["max_apparent_power_proxy"] == pytest.approx(5.0)


def test_current_proxy_calculation_with_voltage_epsilon() -> None:
    metrics = compute_trace_physical_effort_metrics(
        _trace(
            t=[0.0, 1.0],
            p=[1.0, 1.0],
            q=[0.0, 0.0],
            voltage=[0.0, 0.0],
            disturbance_time=1.0,
        )
    )

    assert metrics["max_current_proxy"] == pytest.approx(1_000_000.0)


def test_pre_disturbance_baseline_calculation() -> None:
    metrics = compute_trace_physical_effort_metrics(
        _trace(
            t=[0.0, 0.5, 1.0, 1.5],
            p=[2.0, 4.0, 8.0, 10.0],
            q=[0.0, 0.0, 0.0, 0.0],
            voltage=[1.0, 1.0, 1.0, 1.0],
            disturbance_time=1.0,
        )
    )

    assert metrics["max_active_power_excursion"] == pytest.approx(7.0)


def test_post_disturbance_energy_proxy_integration() -> None:
    metrics = compute_trace_physical_effort_metrics(
        _trace(
            t=[0.0, 1.0, 2.0],
            p=[0.0, 0.0, 2.0],
            q=[0.0, 0.0, 0.0],
            voltage=[1.0, 1.0, 1.0],
            disturbance_time=1.0,
        )
    )

    assert metrics["post_disturbance_effort_energy_proxy"] == pytest.approx(2.0)


def test_resolving_windows_raw_json_path_basename_to_local_raw_dir(tmp_path: Path) -> None:
    local = tmp_path / "case.json"
    _write_json(local, {"ok": True})

    resolved = resolve_raw_json_path(r"C:\old\absolute\path\case.json", tmp_path)

    assert resolved == local


def test_missing_raw_trace_handling(tmp_path: Path) -> None:
    rows = [
        {
            "case_id": "missing",
            "SCR": 2.0,
            "disturbance_mag": 0.02,
            "J": 0.1,
            "D": 1.0,
            "score": 1.0,
            "rocof_abs_max": 5.0,
            "nadir_deviation": 0.1,
            "settling_time_freq": 0.2,
            "max_voltage_dev": 0.01,
            "raw_json_path": str(tmp_path / "missing.json"),
        }
    ]

    metrics = build_trace_metrics_rows(sweep_rows=rows, raw_trace_dir=tmp_path)

    assert metrics[0]["raw_trace_found"] is False
    assert metrics[0]["trace_metric_status"] == "missing_raw_trace"


def test_trace_metrics_row_generation(tmp_path: Path) -> None:
    raw = tmp_path / "case.json"
    _write_json(
        raw,
        _trace(
            t=[0.0, 1.0, 2.0],
            p=[0.0, 0.0, 2.0],
            q=[0.0, 0.0, 0.0],
            voltage=[1.0, 1.0, 1.0],
            disturbance_time=1.0,
        ),
    )
    rows = [
        {
            "case_id": "case",
            "SCR": 2.0,
            "disturbance_mag": 0.02,
            "J": 0.1,
            "D": 1.0,
            "score": 1.0,
            "rocof_abs_max": 5.0,
            "nadir_deviation": 0.1,
            "settling_time_freq": 0.2,
            "max_voltage_dev": 0.01,
            "raw_json_path": str(raw),
        }
    ]

    metrics = build_trace_metrics_rows(sweep_rows=rows, raw_trace_dir=tmp_path)

    assert metrics[0]["case_id"] == "case"
    assert metrics[0]["sample_count"] == 3
    assert metrics[0]["post_disturbance_effort_energy_proxy"] == pytest.approx(2.0)


def test_correlation_summary_generation() -> None:
    rows = [
        _metric_row("low", d_value=1.0, rocof=5.0, current=1.0, apparent=1.0, energy=1.0),
        _metric_row("mid", d_value=2.0, rocof=2.0, current=2.0, apparent=2.0, energy=4.0),
        _metric_row("high", d_value=3.0, rocof=0.5, current=3.0, apparent=3.0, energy=9.0),
    ]

    summary = build_physical_correlation_summary(rows)
    overall = summary[0]

    assert overall["corr_D_rocof_abs_max"] < 0
    assert overall["corr_D_max_current_proxy"] > 0
    assert overall["d_rocof_monotonic_nonincreasing_group_count"] == 1


def test_pareto_conflict_flag_generation() -> None:
    rows = [
        _metric_row("low", d_value=1.0, rocof=5.0, current=1.0, apparent=1.0, energy=1.0, score=5.0),
        _metric_row("mid", d_value=2.0, rocof=2.0, current=2.0, apparent=2.0, energy=4.0, score=2.0),
        _metric_row("high", d_value=3.0, rocof=0.5, current=3.0, apparent=3.0, energy=9.0, score=1.0),
    ]

    pareto = build_physical_pareto_conflict_summary(rows)

    assert {row["physical_effort_proxy"] for row in pareto} == {
        "max_current_proxy",
        "max_apparent_power_proxy",
        "post_disturbance_effort_energy_proxy",
    }
    assert all(row["conflict_flag"] is True for row in pareto)


def test_input_files_are_not_mutated_and_outputs_are_protected(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    sweep = _write_csv(tmp_path / "closed_loop_jd_sweep_summary.csv", _sweep_df(raw_dir))
    schedules = _write_csv(tmp_path / "gamma_sensitive_schedules.csv", _schedule_df())
    effort_candidate = _write_csv(
        tmp_path / "effort_reserve_candidate_surface.csv",
        _effort_candidate_df(),
    )
    effort_selected = _write_csv(
        tmp_path / "effort_reserve_selected_action_surface.csv",
        pd.DataFrame([{"source": "synthetic"}]),
    )
    effort_pareto = _write_csv(
        tmp_path / "effort_reserve_pareto_conflict_summary.csv",
        pd.DataFrame(
            [{"SCR": 2.0, "disturbance_mag": 0.02, "conflict_flag": True}]
        ),
    )
    input_paths = [
        sweep,
        schedules,
        effort_candidate,
        effort_selected,
        effort_pareto,
        *raw_dir.glob("*.json"),
    ]
    before = {path: path.read_bytes() for path in input_paths}
    out = tmp_path / "out"
    config = PhysicalEffortProxyConfig(
        closed_loop_jd_sweep_summary_csv=sweep,
        gamma_sensitive_schedules_csv=schedules,
        effort_reserve_candidate_surface_csv=effort_candidate,
        effort_reserve_selected_action_surface_csv=effort_selected,
        effort_reserve_pareto_conflict_summary_csv=effort_pareto,
        raw_trace_dir=raw_dir,
        source_manifest_csv=out / "manifest.csv",
        trace_metrics_csv=out / "trace_metrics.csv",
        candidate_surface_csv=out / "candidate.csv",
        selected_action_surface_csv=out / "selected.csv",
        pareto_conflict_summary_csv=out / "pareto.csv",
        correlation_summary_csv=out / "correlation.csv",
        comparison_with_normalized_effort_csv=out / "comparison.csv",
        key_findings_md=out / "findings.md",
        analysis_doc_md=out / "doc.md",
    )

    result = run_physical_effort_proxy_analysis(config)

    assert len(result.trace_metrics_rows) == 3
    assert len(result.selected_action_surface_rows) == 2
    assert {path: path.read_bytes() for path in input_paths} == before
    assert (out / "trace_metrics.csv").exists()

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_physical_effort_proxy_analysis(config)


def _metric_row(
    case_id: str,
    *,
    d_value: float,
    rocof: float,
    current: float,
    apparent: float,
    energy: float,
    score: float = 1.0,
) -> dict[str, object]:
    return {
        "case_id": case_id,
        "SCR": 2.0,
        "disturbance_mag": 0.02,
        "J": 0.1,
        "D": d_value,
        "performance_score": score,
        "rocof_abs_max": rocof,
        "nadir_deviation": 0.1,
        "normalized_control_effort": d_value,
        "max_current_proxy": current,
        "max_apparent_power_proxy": apparent,
        "post_disturbance_effort_energy_proxy": energy,
        "trace_metric_status": "computed",
        "raw_trace_found": True,
    }


def _write_csv(path: Path, df: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def _write_json(path: Path, data: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path
