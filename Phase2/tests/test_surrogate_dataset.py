from pathlib import Path

import pandas as pd
import pytest

from vsm_sim.surrogate_dataset import (
    FEATURE_COLUMNS,
    FORBIDDEN_FEATURE_NAMES,
    SurrogateDatasetConfig,
    build_feature_schema_rows,
    build_source_manifest_rows,
    build_target_schema_rows,
    build_training_dataset_rows,
    build_validation_group_rows,
    disturbance_group_id,
    run_surrogate_dataset_preparation,
    scenario_group_id,
    scr_group_id,
)


def test_feature_construction_xg_and_interactions() -> None:
    sweep_rows, sweep_columns = _sweep_rows()
    physical_rows, physical_columns = _physical_rows()
    target_schema = build_target_schema_rows(
        sweep_columns=sweep_columns,
        physical_columns=physical_columns,
        support_rows=_support_rows(),
    )

    dataset = build_training_dataset_rows(
        sweep_rows=sweep_rows,
        physical_rows=physical_rows,
        target_schema_rows=target_schema,
    )
    row = dataset[0]

    assert row["SCR"] == 2.0
    assert row["Xg"] == pytest.approx(0.5)
    assert row["interaction_SCR_D"] == pytest.approx(2.0)
    assert row["interaction_disturbance_D"] == pytest.approx(0.02)
    assert row["interaction_J_D"] == pytest.approx(0.1)
    assert row["interaction_Xg_D"] == pytest.approx(0.5)
    assert row["normalized_J_position"] == pytest.approx(0.0)
    assert row["normalized_D_position"] == pytest.approx(0.0)
    assert row["normalized_control_effort"] == pytest.approx(0.0)


def test_feature_schema_has_no_target_leakage() -> None:
    schema = build_feature_schema_rows()
    feature_names = {row["feature_name"] for row in schema}

    assert tuple(row["feature_name"] for row in schema) == FEATURE_COLUMNS
    assert not (feature_names & FORBIDDEN_FEATURE_NAMES)


def test_target_schema_marks_missing_optional_targets() -> None:
    _rows, sweep_columns = _sweep_rows(include_nadir_deviation=False)
    _physical, physical_columns = _physical_rows()

    schema = build_target_schema_rows(
        sweep_columns=sweep_columns,
        physical_columns=physical_columns,
        support_rows=_support_rows(),
    )
    nadir_deviation = _row_for(schema, target_name="nadir_deviation")
    performance = _row_for(schema, target_name="performance_score")
    peak_current = _row_for(schema, target_name="max_current_proxy")

    assert nadir_deviation["available"] is False
    assert nadir_deviation["recommended_for_modeling"] is False
    assert performance["available"] is True
    assert peak_current["available"] is True
    assert peak_current["recommended_for_modeling"] is False


def test_validation_group_creation() -> None:
    sweep_rows, sweep_columns = _sweep_rows()
    physical_rows, physical_columns = _physical_rows()
    target_schema = build_target_schema_rows(
        sweep_columns=sweep_columns,
        physical_columns=physical_columns,
        support_rows=_support_rows(),
    )

    dataset = build_training_dataset_rows(
        sweep_rows=sweep_rows,
        physical_rows=physical_rows,
        target_schema_rows=target_schema,
    )
    groups = build_validation_group_rows(dataset)

    assert groups[0]["scenario_group_id"] == scenario_group_id(2.0, 0.02)
    assert groups[0]["scenario_group_id"] == "scenario_SCR_2__dmag_0p02"
    assert groups[0]["scr_group_id"] == scr_group_id(2.0)
    assert groups[0]["scr_group_id"] == "SCR_2"
    assert groups[0]["disturbance_group_id"] == disturbance_group_id(0.02)
    assert groups[0]["disturbance_group_id"] == "dmag_0p02"
    assert groups[0]["random_split_group_id"].startswith("random_split_fold_")


def test_source_manifest_creation() -> None:
    sweep_rows, sweep_columns = _sweep_rows()
    physical_rows, physical_columns = _physical_rows()
    manifest = build_source_manifest_rows(
        {
            "sweep_rows": sweep_rows,
            "sweep_columns": sweep_columns,
            "physical_rows": physical_rows,
            "physical_columns": physical_columns,
            "support_rows": _support_rows(),
            "support_columns": _support_columns(),
            "closed_loop_path": Path("closed_loop_jd_sweep_summary.csv"),
            "physical_path": Path("physical_effort_trace_metrics.csv"),
            "support_path": Path("physical_proxy_tradeoff_support_matrix.csv"),
        }
    )

    assert len(manifest) == 3
    assert manifest[0]["row_count"] == 2
    assert manifest[0]["compatible"] is True
    assert manifest[1]["compatible"] is True
    assert manifest[2]["source_role"] == "physical_proxy_claim_boundary_context"


def test_input_files_are_not_mutated(tmp_path: Path) -> None:
    input_paths = _write_surrogate_inputs(tmp_path)
    before = {path: path.read_bytes() for path in input_paths}
    out = tmp_path / "out"
    config = SurrogateDatasetConfig(
        closed_loop_jd_sweep_summary_csv=tmp_path / "closed_loop_jd_sweep_summary.csv",
        physical_effort_trace_metrics_csv=tmp_path
        / "physical_effort_trace_metrics.csv",
        physical_proxy_tradeoff_support_matrix_csv=tmp_path
        / "physical_proxy_tradeoff_support_matrix.csv",
        source_manifest_csv=out / "surrogate_dataset_source_manifest.csv",
        training_dataset_csv=out / "surrogate_training_dataset.csv",
        feature_schema_csv=out / "surrogate_feature_schema.csv",
        target_schema_csv=out / "surrogate_target_schema.csv",
        validation_groups_csv=out / "surrogate_validation_groups.csv",
        key_findings_md=out / "surrogate_protocol_key_findings.md",
        protocol_doc_md=out / "surrogate_robustness_protocol.md",
    )

    result = run_surrogate_dataset_preparation(config)

    assert len(result.training_dataset_rows) == 2
    assert (out / "surrogate_training_dataset.csv").exists()
    assert (out / "surrogate_protocol_key_findings.md").exists()
    assert {path: path.read_bytes() for path in input_paths} == before

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_surrogate_dataset_preparation(config)


def _sweep_rows(
    *,
    include_nadir_deviation: bool = True,
) -> tuple[list[dict[str, object]], list[str]]:
    rows: list[dict[str, object]] = [
        {
            "case_id": "case_a",
            "SCR": 2.0,
            "disturbance_mag": 0.02,
            "J": 0.1,
            "D": 1.0,
            "rocof_abs_max": 4.0,
            "nadir": 49.9,
            "nadir_deviation": 0.1,
            "settling_time_freq": 0.2,
            "max_voltage_dev": 0.01,
            "score": 0.5,
        },
        {
            "case_id": "case_b",
            "SCR": 3.0,
            "disturbance_mag": 0.05,
            "J": 0.2,
            "D": 2.0,
            "rocof_abs_max": 3.0,
            "nadir": 49.95,
            "nadir_deviation": 0.05,
            "settling_time_freq": 0.1,
            "max_voltage_dev": 0.02,
            "score": 0.4,
        },
    ]
    if not include_nadir_deviation:
        for row in rows:
            row.pop("nadir_deviation")
    columns = list(rows[0].keys())
    return rows, columns


def _physical_rows() -> tuple[list[dict[str, object]], list[str]]:
    rows: list[dict[str, object]] = [
        {
            "case_id": "case_a",
            "SCR": 2.0,
            "disturbance_mag": 0.02,
            "J": 0.1,
            "D": 1.0,
            "normalized_J_position": 0.0,
            "normalized_D_position": 0.0,
            "normalized_control_effort": 0.0,
            "rms_post_disturbance_current_proxy": 0.2,
            "rms_post_disturbance_apparent_power_proxy": 0.3,
            "post_disturbance_effort_energy_proxy": 0.4,
            "max_current_proxy": 0.5,
            "max_apparent_power_proxy": 0.6,
        },
        {
            "case_id": "case_b",
            "SCR": 3.0,
            "disturbance_mag": 0.05,
            "J": 0.2,
            "D": 2.0,
            "normalized_J_position": 1.0,
            "normalized_D_position": 1.0,
            "normalized_control_effort": 1.0,
            "rms_post_disturbance_current_proxy": 0.7,
            "rms_post_disturbance_apparent_power_proxy": 0.8,
            "post_disturbance_effort_energy_proxy": 0.9,
            "max_current_proxy": 1.0,
            "max_apparent_power_proxy": 1.1,
        },
    ]
    return rows, list(rows[0].keys())


def _support_rows() -> list[dict[str, object]]:
    return [
        {
            "proxy_name": "max_current_proxy",
            "final_support_level": "no_support",
            "recommended_paper_usage": "appendix_only",
        },
        {
            "proxy_name": "max_apparent_power_proxy",
            "final_support_level": "no_support",
            "recommended_paper_usage": "appendix_only",
        },
    ]


def _support_columns() -> list[str]:
    return ["proxy_name", "final_support_level", "recommended_paper_usage"]


def _write_surrogate_inputs(tmp_path: Path) -> list[Path]:
    sweep_rows, _columns = _sweep_rows()
    physical_rows, _physical_columns = _physical_rows()
    paths = [
        _write_csv(tmp_path / "closed_loop_jd_sweep_summary.csv", pd.DataFrame(sweep_rows)),
        _write_csv(
            tmp_path / "physical_effort_trace_metrics.csv",
            pd.DataFrame(physical_rows),
        ),
        _write_csv(
            tmp_path / "physical_proxy_tradeoff_support_matrix.csv",
            pd.DataFrame(_support_rows()),
        ),
    ]
    return paths


def _write_csv(path: Path, df: pd.DataFrame) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def _row_for(rows: list[dict[str, object]], **criteria: object) -> dict[str, object]:
    for row in rows:
        if all(row.get(key) == value for key, value in criteria.items()):
            return row
    raise AssertionError(f"No row found for criteria {criteria}")
