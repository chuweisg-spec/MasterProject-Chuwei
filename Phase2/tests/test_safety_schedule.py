from pathlib import Path

import pandas as pd
import pytest

from vsm_sim.safety_selector import (
    HARD_CONSTRAINT_MODE,
    MINIMUM_VIOLATION_FALLBACK,
)
from vsm_sim.safety_schedule import (
    DEFAULT_SELECTOR_CONFIGS,
    SafetyScheduleGenerationConfig,
    SafetyScheduleSelectorConfig,
    generate_baseline_table,
    generate_schedule_tables,
    grouped_candidate_rows,
    load_schedule_source,
    run_safety_schedule_generation,
    summarize_schedule_rows,
    validate_schedule_source,
)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> Path:
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "case_id": "case",
        "source_file": "synthetic.csv",
        "source_row_id": 0,
        "SCR": 2.0,
        "disturbance_mag": 0.02,
        "J": 0.10,
        "D": 2.0,
        "performance_score": 1.0,
        "rocof_abs_max": 0.5,
        "nadir": 49.8,
        "max_voltage_dev": 0.02,
        "settling_time_freq": 0.8,
        "status": "success",
    }
    row.update(overrides)
    return row


def _hard_min_selector() -> tuple[SafetyScheduleSelectorConfig, ...]:
    return (
        SafetyScheduleSelectorConfig(
            selector_type="hard_min_violation",
            selection_mode=HARD_CONSTRAINT_MODE,
            fallback_policy=MINIMUM_VIOLATION_FALLBACK,
        ),
    )


def test_source_validation_rejects_missing_core_columns(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "missing_core.csv",
        [
            {
                "SCR": 2.0,
                "disturbance_mag": 0.02,
                "J": 0.10,
                "D": 2.0,
                "score": 1.0,
                "rocof_abs_max": 0.5,
                "nadir": 49.8,
                "max_voltage_dev": 0.02,
            }
        ],
    )

    validation = validate_schedule_source(csv_path)

    assert validation.compatible is False
    assert "settling_time_freq" in validation.missing_required_columns
    assert "missing required columns" in validation.reason


def test_grouping_by_scr_and_disturbance() -> None:
    rows = [
        _row(case_id="a", source_row_id=0, SCR=2.0, disturbance_mag=0.02),
        _row(case_id="b", source_row_id=1, SCR=2.0, disturbance_mag=0.05),
        _row(case_id="c", source_row_id=2, SCR=3.0, disturbance_mag=0.02),
    ]

    grouped = grouped_candidate_rows(rows)

    assert sorted(grouped) == [(2.0, 0.02), (2.0, 0.05), (3.0, 0.02)]
    assert len(grouped[(2.0, 0.02)]) == 1


def test_one_selected_row_per_group_gamma_and_selector() -> None:
    rows = [
        _row(case_id="g1", source_row_id=0, SCR=2.0, disturbance_mag=0.02),
        _row(case_id="g2", source_row_id=1, SCR=3.0, disturbance_mag=0.05),
    ]

    schedules, _, _ = generate_schedule_tables(
        rows,
        gammas=(1.0, 2.0),
        selector_configs=DEFAULT_SELECTOR_CONFIGS,
    )

    assert len(schedules) == 2 * 2 * len(DEFAULT_SELECTOR_CONFIGS)
    unique_keys = {
        (
            row["SCR"],
            row["disturbance_mag"],
            row["gamma"],
            row["selector_type"],
        )
        for row in schedules
    }
    assert len(unique_keys) == len(schedules)


def test_hard_min_violation_selector_integrates_with_safety_selector() -> None:
    rows = [
        _row(
            case_id="unsafe_fast",
            source_row_id=0,
            J=0.05,
            D=1.0,
            performance_score=0.1,
            rocof_abs_max=2.0,
        ),
        _row(
            case_id="safe_slower",
            source_row_id=1,
            J=0.10,
            D=2.0,
            performance_score=2.0,
            rocof_abs_max=0.5,
        ),
    ]

    schedules, _, _ = generate_schedule_tables(
        rows,
        gammas=(1.0,),
        selector_configs=_hard_min_selector(),
    )

    assert schedules[0]["selected_candidate_id"] == "safe_slower"
    assert schedules[0]["selected_overall_safe"] is True
    assert schedules[0]["rejected_candidate_count"] == 1


def test_fallback_is_recorded_when_no_candidate_is_safe() -> None:
    rows = [
        _row(
            case_id="small_violation",
            source_row_id=0,
            J=0.05,
            D=1.0,
            performance_score=10.0,
            rocof_abs_max=1.1,
        ),
        _row(
            case_id="large_violation",
            source_row_id=1,
            J=0.10,
            D=2.0,
            performance_score=1.0,
            rocof_abs_max=2.0,
        ),
    ]

    schedules, _, _ = generate_schedule_tables(
        rows,
        gammas=(1.0,),
        selector_configs=_hard_min_selector(),
    )

    assert schedules[0]["fallback_used"] is True
    assert schedules[0]["safe_candidate_count"] == 0
    assert schedules[0]["selected_candidate_id"] == "small_violation"
    assert "No candidate satisfied" in schedules[0]["fallback_reason"]


def test_candidate_diagnostics_include_all_candidates() -> None:
    rows = [
        _row(case_id="a", source_row_id=0, J=0.05, D=1.0),
        _row(case_id="b", source_row_id=1, J=0.10, D=2.0),
    ]

    _, candidates, _ = generate_schedule_tables(
        rows,
        gammas=(1.0,),
        selector_configs=_hard_min_selector(),
    )

    assert len(candidates) == 2
    assert {row["candidate_id"] for row in candidates} == {"a", "b"}
    assert {row["rank"] for row in candidates} == {1, 2}


def test_nominal_fixed_baseline_is_found_when_present() -> None:
    rows = [_row(case_id="nominal", source_row_id=0, J=0.10, D=2.0)]

    baselines = generate_baseline_table(rows, gammas=(1.0,))
    nominal = [
        row for row in baselines if row["baseline_type"] == "nominal_fixed"
    ][0]

    assert nominal["candidate_found"] is True
    assert nominal["selected_J"] == pytest.approx(0.10)
    assert nominal["selected_D"] == pytest.approx(2.0)


def test_best_fixed_performance_baseline_is_selected_globally() -> None:
    rows = [
        _row(case_id="a1", source_row_id=0, SCR=2.0, J=0.10, D=2.0, performance_score=5.0),
        _row(case_id="a2", source_row_id=1, SCR=3.0, J=0.10, D=2.0, performance_score=5.0),
        _row(case_id="b1", source_row_id=2, SCR=2.0, J=0.20, D=4.0, performance_score=1.0),
        _row(case_id="b2", source_row_id=3, SCR=3.0, J=0.20, D=4.0, performance_score=2.0),
    ]

    baselines = generate_baseline_table(rows, gammas=(1.0,))
    best_rows = [
        row
        for row in baselines
        if row["baseline_type"] == "best_fixed_performance"
    ]

    assert all(float(row["selected_J"]) == pytest.approx(0.20) for row in best_rows)
    assert all(float(row["selected_D"]) == pytest.approx(4.0) for row in best_rows)


def test_best_fixed_safe_baseline_handles_no_globally_safe_fixed_pair() -> None:
    rows = [
        _row(case_id="a1", source_row_id=0, SCR=2.0, J=0.10, D=2.0, rocof_abs_max=0.5),
        _row(case_id="a2", source_row_id=1, SCR=3.0, J=0.10, D=2.0, rocof_abs_max=2.0),
        _row(case_id="b1", source_row_id=2, SCR=2.0, J=0.20, D=2.0, rocof_abs_max=2.0),
        _row(case_id="b2", source_row_id=3, SCR=3.0, J=0.20, D=2.0, rocof_abs_max=0.5),
    ]

    baselines = generate_baseline_table(rows, gammas=(1.0,))
    safe_rows = [
        row for row in baselines if row["baseline_type"] == "best_fixed_safe"
    ]

    assert safe_rows
    assert {row["global_safe_across_all_groups"] for row in safe_rows} == {False}
    assert all("No fixed pair" in row["baseline_note"] for row in safe_rows)


def test_oracle_safe_per_case_is_marked_as_upper_bound() -> None:
    baselines = generate_baseline_table([_row()], gammas=(1.0,))
    oracle = [
        row for row in baselines if row["baseline_type"] == "oracle_safe_per_case"
    ][0]

    assert oracle["is_oracle"] is True
    assert oracle["is_upper_bound"] is True


def test_unconstrained_oracle_ignores_safety_but_reports_safety_metrics() -> None:
    rows = [
        _row(
            case_id="unsafe_best",
            source_row_id=0,
            J=0.05,
            D=1.0,
            performance_score=0.1,
            rocof_abs_max=2.0,
        ),
        _row(
            case_id="safe_slow",
            source_row_id=1,
            J=0.10,
            D=2.0,
            performance_score=5.0,
            rocof_abs_max=0.5,
        ),
    ]

    baselines = generate_baseline_table(rows, gammas=(1.0,))
    unconstrained = [
        row
        for row in baselines
        if row["baseline_type"] == "unconstrained_oracle_per_case"
    ][0]

    assert unconstrained["selection_ignored_safety"] is True
    assert unconstrained["selected_candidate_id"] == "unsafe_best"
    assert unconstrained["selected_overall_safe"] is False
    assert unconstrained["selected_violation_count"] > 0


def test_summary_by_gamma_computes_fallback_and_safe_ratios() -> None:
    rows = [
        {
            "gamma": 1.0,
            "selector_type": "hard_min_violation",
            "selected_performance_score": 1.0,
            "selected_overall_safe": True,
            "fallback_used": False,
            "safe_candidate_count": 1,
            "selected_total_violation_severity": 0.0,
            "selected_worst_violation_name": "",
            "selected_J": 0.10,
            "selected_D": 2.0,
        },
        {
            "gamma": 1.0,
            "selector_type": "hard_min_violation",
            "selected_performance_score": 2.0,
            "selected_overall_safe": False,
            "fallback_used": True,
            "safe_candidate_count": 0,
            "selected_total_violation_severity": 0.5,
            "selected_worst_violation_name": "proxy_rocof_abs_max",
            "selected_J": 0.20,
            "selected_D": 4.0,
        },
    ]

    summary = summarize_schedule_rows(
        rows,
        ("gamma", "selector_type"),
        j_min=0.10,
        j_max=0.20,
        d_min=2.0,
        d_max=4.0,
    )

    assert summary[0]["schedule_group_count"] == 2
    assert summary[0]["safe_selection_ratio"] == pytest.approx(0.5)
    assert summary[0]["fallback_rate"] == pytest.approx(0.5)
    assert summary[0]["mean_safe_candidate_count"] == pytest.approx(0.5)


def test_input_files_are_not_mutated_and_existing_outputs_are_protected(
    tmp_path: Path,
) -> None:
    source_csv = _write_csv(
        tmp_path / "source.csv",
        [
            _row(case_id="a", source_row_id=0, SCR=2.0, disturbance_mag=0.02),
            _row(case_id="b", source_row_id=1, SCR=2.0, disturbance_mag=0.02, J=0.20, D=4.0),
        ],
    )
    before = source_csv.read_bytes()

    out_dir = tmp_path / "out"
    config = SafetyScheduleGenerationConfig(
        source_csv=source_csv,
        gammas=(1.0,),
        selector_configs=_hard_min_selector(),
        source_manifest_csv=out_dir / "manifest.csv",
        candidates_csv=out_dir / "candidates.csv",
        schedules_csv=out_dir / "schedules.csv",
        constraint_details_csv=out_dir / "details.csv",
        baseline_table_csv=out_dir / "baseline.csv",
        summary_by_gamma_csv=out_dir / "by_gamma.csv",
        summary_by_scr_gamma_csv=out_dir / "by_scr.csv",
        summary_by_disturbance_gamma_csv=out_dir / "by_disturbance.csv",
        key_findings_md=out_dir / "findings.md",
        schedule_doc_md=out_dir / "doc.md",
    )

    run_safety_schedule_generation(config)

    assert source_csv.read_bytes() == before

    protected_dir = tmp_path / "protected"
    protected_dir.mkdir()
    existing = protected_dir / "schedules.csv"
    existing.write_text("do not overwrite", encoding="utf-8")
    protected_config = SafetyScheduleGenerationConfig(
        source_csv=source_csv,
        gammas=(1.0,),
        selector_configs=_hard_min_selector(),
        source_manifest_csv=protected_dir / "manifest.csv",
        candidates_csv=protected_dir / "candidates.csv",
        schedules_csv=existing,
        constraint_details_csv=protected_dir / "details.csv",
        baseline_table_csv=protected_dir / "baseline.csv",
        summary_by_gamma_csv=protected_dir / "by_gamma.csv",
        summary_by_scr_gamma_csv=protected_dir / "by_scr.csv",
        summary_by_disturbance_gamma_csv=protected_dir / "by_disturbance.csv",
        key_findings_md=protected_dir / "findings.md",
        schedule_doc_md=protected_dir / "doc.md",
    )

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_safety_schedule_generation(protected_config)


def test_load_schedule_source_maps_score_column(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "source.csv",
        [
            {
                "case_id": "case_001",
                "SCR": 2.0,
                "disturbance_mag": 0.02,
                "J": 0.10,
                "D": 2.0,
                "score": 3.5,
                "rocof_abs_max": 0.5,
                "nadir": 49.8,
                "max_voltage_dev": 0.02,
                "settling_time_freq": 0.8,
            }
        ],
    )

    rows, validation = load_schedule_source(csv_path)

    assert validation.score_column == "score"
    assert rows[0]["performance_score"] == pytest.approx(3.5)
