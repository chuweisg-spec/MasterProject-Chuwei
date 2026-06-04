from pathlib import Path

import pandas as pd
import pytest

from vsm_sim.safety_analysis import (
    RetrospectiveSafetyAnalysisConfig,
    classification_changes_with_gamma,
    discover_candidate_sources,
    evaluate_compatible_sources,
    inspect_candidate_source,
    map_safety_columns,
    run_retrospective_safety_analysis,
    select_constraints_for_source,
    summarize_case_rows,
)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> Path:
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _safe_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "case_id": "case_001",
        "SCR": 5.0,
        "disturbance_mag": 0.05,
        "controller_type": "fixed",
        "rocof_abs_max": 0.5,
        "nadir": 49.8,
        "max_voltage_dev": 0.02,
        "settling_time_freq": 0.8,
        "status": "success",
    }
    row.update(overrides)
    return row


def test_candidate_source_manifest_creation(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "compatible.csv",
        [_safe_row(), _safe_row(case_id="case_002")],
    )

    entries = discover_candidate_sources((tmp_path,))

    assert len(entries) == 1
    assert entries[0].path == csv_path
    assert entries[0].row_count == 2
    assert entries[0].compatible is True
    assert "rocof_abs_max" in entries[0].column_mapping


def test_compatible_file_detection(tmp_path: Path) -> None:
    csv_path = _write_csv(tmp_path / "case_metrics.csv", [_safe_row()])

    entry = inspect_candidate_source(csv_path)

    assert entry.compatible is True
    assert entry.enabled_core_metric_count == 4
    assert "proxy_delta_J_abs" in entry.unavailable_constraints


def test_skipping_unsuitable_files_with_reasons(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "aggregate_only.csv",
        [{"controller_type": "fixed", "score": 1.0}],
    )

    entry = inspect_candidate_source(csv_path)

    assert entry.compatible is False
    assert "minimum 2 required" in entry.skip_reason
    assert "rocof_abs_max" in entry.missing_core_metrics


def test_column_mapping_for_standard_names() -> None:
    mapping = map_safety_columns(
        [
            "case_id",
            "SCR",
            "disturbance_mag",
            "rocof_abs_max",
            "nadir",
            "max_voltage_dev",
            "settling_time_freq",
            "J",
            "D",
            "status",
        ]
    )

    assert mapping["SCR"] == "SCR"
    assert mapping["rocof_abs_max"] == "rocof_abs_max"
    assert mapping["nadir"] == "nadir"
    assert mapping["J"] == "J"
    assert mapping["status"] == "status"


def test_missing_optional_action_columns_are_unavailable_not_unsafe(
    tmp_path: Path,
) -> None:
    csv_path = _write_csv(tmp_path / "no_actions.csv", [_safe_row()])
    entry = inspect_candidate_source(csv_path)

    constraints = select_constraints_for_source(entry.column_mapping)
    action_constraints = {
        constraint.metric_key: constraint.enabled
        for constraint in constraints
        if constraint.metric_key in {"J", "D", "delta_J_abs", "delta_D_abs"}
    }
    evaluated_rows, detail_rows = evaluate_compatible_sources([entry], gammas=(1.0,))

    assert action_constraints == {
        "J": False,
        "D": False,
        "delta_J_abs": False,
        "delta_D_abs": False,
    }
    assert evaluated_rows[0]["overall_safe"] is True
    assert all(
        row["safe"] is True
        for row in detail_rows
        if row["metric_key"] in action_constraints
    )


def test_gamma_expansion_one_input_row_becomes_multiple_rows(
    tmp_path: Path,
) -> None:
    csv_path = _write_csv(
        tmp_path / "gamma_sensitive.csv",
        [_safe_row(rocof_abs_max=0.75, settling_time_freq=0.5)],
    )
    entry = inspect_candidate_source(csv_path)

    evaluated_rows, _ = evaluate_compatible_sources([entry], gammas=(1.0, 2.0))

    assert len(evaluated_rows) == 2
    assert [row["gamma"] for row in evaluated_rows] == [1.0, 2.0]
    assert classification_changes_with_gamma(evaluated_rows) is True


def test_correct_aggregate_safe_case_ratio() -> None:
    rows = [
        {
            "gamma": 1.0,
            "overall_safe": True,
            "violation_count": 0,
            "total_violation_severity": 0.0,
            "worst_violation_name": "",
            "enabled_constraint_count": 4,
        },
        {
            "gamma": 1.0,
            "overall_safe": False,
            "violation_count": 1,
            "total_violation_severity": 0.5,
            "worst_violation_name": "proxy_rocof_abs_max",
            "enabled_constraint_count": 4,
        },
    ]

    summary = summarize_case_rows(rows, ("gamma",))

    assert summary[0]["evaluated_case_count"] == 2
    assert summary[0]["safe_case_ratio"] == pytest.approx(0.5)
    assert summary[0]["violation_rate"] == pytest.approx(0.5)


def test_correct_worst_violation_aggregation() -> None:
    rows = [
        {
            "gamma": 1.0,
            "overall_safe": False,
            "violation_count": 1,
            "total_violation_severity": 0.2,
            "worst_violation_name": "proxy_voltage_deviation",
            "enabled_constraint_count": 4,
        },
        {
            "gamma": 1.0,
            "overall_safe": False,
            "violation_count": 1,
            "total_violation_severity": 0.1,
            "worst_violation_name": "proxy_rocof_abs_max",
            "enabled_constraint_count": 4,
        },
        {
            "gamma": 1.0,
            "overall_safe": False,
            "violation_count": 1,
            "total_violation_severity": 0.4,
            "worst_violation_name": "proxy_voltage_deviation",
            "enabled_constraint_count": 4,
        },
    ]

    summary = summarize_case_rows(rows, ("gamma",))

    assert summary[0]["most_common_worst_violation"] == "proxy_voltage_deviation"


def test_grouping_by_scr_if_scr_exists() -> None:
    rows = [
        {
            "SCR": 2.0,
            "gamma": 1.0,
            "overall_safe": False,
            "violation_count": 1,
            "total_violation_severity": 0.5,
            "worst_violation_name": "proxy_rocof_abs_max",
            "enabled_constraint_count": 4,
        },
        {
            "SCR": 10.0,
            "gamma": 1.0,
            "overall_safe": True,
            "violation_count": 0,
            "total_violation_severity": 0.0,
            "worst_violation_name": "",
            "enabled_constraint_count": 4,
        },
    ]

    summary = summarize_case_rows(rows, ("SCR", "gamma"))

    assert [row["SCR"] for row in summary] == [2.0, 10.0]
    assert summary[0]["safe_case_ratio"] == pytest.approx(0.0)
    assert summary[1]["safe_case_ratio"] == pytest.approx(1.0)


def test_grouping_by_controller_if_label_exists() -> None:
    rows = [
        {
            "controller_type": "fixed",
            "gamma": 1.0,
            "overall_safe": True,
            "violation_count": 0,
            "total_violation_severity": 0.0,
            "worst_violation_name": "",
            "enabled_constraint_count": 4,
        },
        {
            "controller_type": "gain_scheduled",
            "gamma": 1.0,
            "overall_safe": False,
            "violation_count": 1,
            "total_violation_severity": 0.3,
            "worst_violation_name": "proxy_frequency_settling_time",
            "enabled_constraint_count": 4,
        },
    ]

    summary = summarize_case_rows(rows, ("controller_type", "gamma"))

    assert [row["controller_type"] for row in summary] == [
        "fixed",
        "gain_scheduled",
    ]
    assert summary[0]["safe_case_ratio"] == pytest.approx(1.0)
    assert summary[1]["safe_case_ratio"] == pytest.approx(0.0)


def test_analysis_does_not_mutate_input_files(tmp_path: Path) -> None:
    source_dir = tmp_path / "summary"
    source_dir.mkdir()
    input_csv = _write_csv(source_dir / "input.csv", [_safe_row()])
    before = input_csv.read_bytes()

    config = RetrospectiveSafetyAnalysisConfig(
        source_dirs=(source_dir,),
        gammas=(1.0,),
        source_manifest_csv=source_dir / "manifest.csv",
        evaluated_cases_csv=source_dir / "evaluated.csv",
        constraint_details_csv=source_dir / "details.csv",
        summary_by_source_gamma_csv=source_dir / "by_source.csv",
        summary_by_scr_gamma_csv=source_dir / "by_scr.csv",
        summary_by_disturbance_gamma_csv=source_dir / "by_disturbance.csv",
        summary_by_controller_gamma_csv=source_dir / "by_controller.csv",
        key_findings_md=source_dir / "findings.md",
        retrospective_doc_md=tmp_path / "retrospective.md",
    )

    run_retrospective_safety_analysis(config)

    assert input_csv.read_bytes() == before


def test_clear_behavior_when_no_compatible_files_are_found(tmp_path: Path) -> None:
    source_dir = tmp_path / "summary"
    source_dir.mkdir()
    _write_csv(source_dir / "aggregate.csv", [{"score": 1.0, "status": "success"}])

    config = RetrospectiveSafetyAnalysisConfig(
        source_dirs=(source_dir,),
        gammas=(1.0,),
        source_manifest_csv=source_dir / "manifest.csv",
        evaluated_cases_csv=source_dir / "evaluated.csv",
        constraint_details_csv=source_dir / "details.csv",
        summary_by_source_gamma_csv=source_dir / "by_source.csv",
        summary_by_scr_gamma_csv=source_dir / "by_scr.csv",
        summary_by_disturbance_gamma_csv=source_dir / "by_disturbance.csv",
        summary_by_controller_gamma_csv=source_dir / "by_controller.csv",
        key_findings_md=source_dir / "findings.md",
        retrospective_doc_md=tmp_path / "retrospective.md",
    )

    result = run_retrospective_safety_analysis(config)

    assert result.evaluated_case_rows == []
    assert result.constraint_detail_rows == []
    assert "No compatible case-level safety source" in result.key_findings_markdown
    assert (source_dir / "evaluated.csv").read_text(encoding="utf-8").startswith(
        "source_file,source_path"
    )
