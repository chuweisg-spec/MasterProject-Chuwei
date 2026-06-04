from pathlib import Path

import pandas as pd
import pytest

from vsm_sim.safety_campaign_evaluation import (
    SafetyCampaignEvaluationConfig,
    build_action_sensitivity_summary,
    load_campaign_input_tables,
    materialize_evaluated_campaign_rows,
    run_safety_campaign_evaluation,
    summarize_tradeoff_rows,
    validate_reuse_manifests,
)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _simulation_id(
    *,
    scr: float = 2.0,
    disturbance: float = 0.02,
    j_value: float = 0.1,
    d_value: float = 4.0,
) -> str:
    def token(value: float) -> str:
        return f"{value:.4f}".replace(".", "p")

    return (
        f"safety_campaign__SCR_{token(scr)}__dmag_{token(disturbance)}"
        f"__J_{token(j_value)}__D_{token(d_value)}__seg_0p5000__sim_5p0000"
    )


def _case_id(
    *,
    scr: float = 2.0,
    disturbance: float = 0.02,
    j_value: float = 0.1,
    d_value: float = 4.0,
) -> str:
    def token(value: float) -> str:
        return f"{value:.4f}".replace(".", "p")

    return (
        f"closed_loop_jd_sweep__SCR_{token(scr)}__dmag_{token(disturbance)}"
        f"__J_{token(j_value)}__D_{token(d_value)}__seg_0p5000__sim_5p0000"
    )


def _mapping_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "controller_label": "hard_min_violation",
        "controller_family": "safety_schedule",
        "SCR": 2.0,
        "disturbance_mag": 0.02,
        "gamma": 1.0,
        "selected_J": 0.1,
        "selected_D": 4.0,
        "simulation_id": _simulation_id(),
        "selected_overall_safe": "true",
        "fallback_used": "false",
        "is_oracle": "false",
        "not_deployable": "false",
        "selection_ignored_safety": "false",
        "source_table": "safety_factor_schedules.csv",
        "source_row_ref": "safety_factor_schedules.csv:2",
    }
    row.update(overrides)
    return row


def _unique_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "simulation_id": _simulation_id(),
        "SCR": 2.0,
        "disturbance_mag": 0.02,
        "J": 0.1,
        "D": 4.0,
        "segment_duration": 0.5,
        "sim_time": 5.0,
        "associated_controller_labels": "hard_min_violation",
        "associated_gammas": "1|2",
        "associated_source_rows": "safety_factor_schedules.csv:2",
        "can_reuse_existing_closed_loop_sweep_result": "true",
        "reuse_source_file": "closed_loop_jd_sweep_summary.csv",
        "reuse_case_id": _case_id(),
        "needs_new_simulation": "false",
        "reason": "Exact match found in existing closed-loop J,D sweep.",
    }
    row.update(overrides)
    return row


def _reuse_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "simulation_id": _simulation_id(),
        "SCR": 2.0,
        "disturbance_mag": 0.02,
        "J": 0.1,
        "D": 4.0,
        "segment_duration": 0.5,
        "sim_time": 5.0,
        "can_reuse_existing_closed_loop_sweep_result": "true",
        "reuse_source_file": "closed_loop_jd_sweep_summary.csv",
        "reuse_case_id": _case_id(),
        "needs_new_simulation": "false",
        "reason": "Exact match found in existing closed-loop J,D sweep.",
    }
    row.update(overrides)
    return row


def _sweep_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "case_id": _case_id(),
        "SCR": 2.0,
        "Xg": 0.5,
        "disturbance_mag": 0.02,
        "J": 0.1,
        "D": 4.0,
        "segment_duration": 0.5,
        "rocof_abs_max": 0.75,
        "nadir": 49.9,
        "nadir_deviation": 0.1,
        "freq_peak": 50.01,
        "settling_time_freq": 0.5,
        "settling_time_voltage": 0.0,
        "max_voltage_dev": 0.01,
        "steady_state_error_freq": 0.0,
        "steady_state_error_voltage": 0.0,
        "score": 0.2,
        "raw_json_path": "raw.json",
        "status": "success",
        "error_message": "",
    }
    row.update(overrides)
    return row


def _config(
    tmp_path: Path,
    *,
    mapping_rows: list[dict[str, object]] | None = None,
    unique_rows: list[dict[str, object]] | None = None,
    reuse_rows: list[dict[str, object]] | None = None,
    sweep_rows: list[dict[str, object]] | None = None,
) -> SafetyCampaignEvaluationConfig:
    mapping = _write_csv(tmp_path / "mapping.csv", mapping_rows or [_mapping_row()])
    unique = _write_csv(tmp_path / "unique.csv", unique_rows or [_unique_row()])
    reuse = _write_csv(tmp_path / "reuse.csv", reuse_rows or [_reuse_row()])
    sweep = _write_csv(
        tmp_path / "sweep.csv",
        sweep_rows
        or [
            _sweep_row(),
            _sweep_row(
                case_id=_case_id(j_value=0.2, d_value=4.0),
                J=0.2,
                D=4.0,
                score=0.1,
            ),
            _sweep_row(
                case_id=_case_id(j_value=0.1, d_value=2.0),
                J=0.1,
                D=2.0,
                score=0.3,
            ),
        ],
    )
    out = tmp_path / "out"
    return SafetyCampaignEvaluationConfig(
        gamma_mapping_csv=mapping,
        unique_simulation_manifest_csv=unique,
        reuse_manifest_csv=reuse,
        closed_loop_jd_sweep_summary_csv=sweep,
        source_manifest_csv=out / "source_manifest.csv",
        evaluated_results_csv=out / "evaluated.csv",
        constraint_details_csv=out / "details.csv",
        summary_by_controller_gamma_csv=out / "by_controller_gamma.csv",
        summary_by_scr_gamma_csv=out / "by_scr_gamma.csv",
        summary_by_disturbance_gamma_csv=out / "by_disturbance_gamma.csv",
        summary_by_deployable_controller_gamma_csv=out
        / "by_deployable_controller_gamma.csv",
        action_sensitivity_summary_csv=out / "action_sensitivity.csv",
        key_findings_md=out / "findings.md",
        campaign_evaluation_doc_md=out / "doc.md",
    )


def test_loads_gamma_mapping_and_unique_manifest(tmp_path: Path) -> None:
    config = _config(tmp_path)

    tables = load_campaign_input_tables(config)

    assert len(tables.gamma_mapping_rows) == 1
    assert len(tables.unique_simulation_rows) == 1
    assert {row["source_role"] for row in tables.source_manifest_rows} == {
        "step5a_gamma_mapping",
        "step5a_unique_simulation_manifest",
        "step5a_reuse_manifest",
        "existing_reduced_order_closed_loop_sweep_metrics",
    }


def test_joins_mapping_to_reuse_and_closed_loop_metrics(tmp_path: Path) -> None:
    config = _config(tmp_path)
    tables = load_campaign_input_tables(config)

    evaluated, details = materialize_evaluated_campaign_rows(
        gamma_mapping_rows=tables.gamma_mapping_rows,
        unique_simulation_rows=tables.unique_simulation_rows,
        sweep_rows=tables.sweep_rows,
    )

    assert evaluated[0]["simulation_id"] == _simulation_id()
    assert evaluated[0]["reuse_case_id"] == _case_id()
    assert evaluated[0]["performance_score"] == pytest.approx(0.2)
    assert evaluated[0]["rocof_abs_max"] == pytest.approx(0.75)
    assert details


def test_detects_missing_reusable_dynamic_result_clearly(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        unique_rows=[
            _unique_row(
                reuse_case_id="missing_case",
                J=0.15,
                simulation_id=_simulation_id(j_value=0.15),
            )
        ],
        mapping_rows=[
            _mapping_row(
                selected_J=0.15,
                simulation_id=_simulation_id(j_value=0.15),
            )
        ],
    )
    tables = load_campaign_input_tables(config)

    with pytest.raises(ValueError, match="No reusable dynamic result found"):
        materialize_evaluated_campaign_rows(
            gamma_mapping_rows=tables.gamma_mapping_rows,
            unique_simulation_rows=tables.unique_simulation_rows,
            sweep_rows=tables.sweep_rows,
        )


def test_needs_new_simulation_is_rejected(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        unique_rows=[_unique_row(needs_new_simulation="true")],
    )
    tables = load_campaign_input_tables(config)

    with pytest.raises(ValueError, match="require new simulation"):
        validate_reuse_manifests(tables.unique_simulation_rows, tables.reuse_manifest_rows)


def test_reevaluates_safety_under_different_gamma_for_same_metrics(
    tmp_path: Path,
) -> None:
    config = _config(
        tmp_path,
        mapping_rows=[
            _mapping_row(gamma=1.0, source_row_ref="row:1"),
            _mapping_row(gamma=2.0, source_row_ref="row:2"),
        ],
    )
    tables = load_campaign_input_tables(config)
    evaluated, _ = materialize_evaluated_campaign_rows(
        gamma_mapping_rows=tables.gamma_mapping_rows,
        unique_simulation_rows=tables.unique_simulation_rows,
        sweep_rows=tables.sweep_rows,
    )

    assert len(evaluated) == 2
    assert evaluated[0]["evaluated_overall_safe"] is True
    assert evaluated[1]["evaluated_overall_safe"] is False
    assert evaluated[1]["evaluated_worst_violation_name"] == "proxy_rocof_abs_max"


def test_preserves_oracle_flags_and_computes_deployable_controller(
    tmp_path: Path,
) -> None:
    config = _config(
        tmp_path,
        mapping_rows=[
            _mapping_row(
                controller_label="oracle_safe_per_case",
                controller_family="oracle_upper_bound",
                is_oracle="true",
                not_deployable="true",
            )
        ],
    )
    tables = load_campaign_input_tables(config)
    evaluated, _ = materialize_evaluated_campaign_rows(
        gamma_mapping_rows=tables.gamma_mapping_rows,
        unique_simulation_rows=tables.unique_simulation_rows,
        sweep_rows=tables.sweep_rows,
    )

    assert evaluated[0]["is_oracle"] is True
    assert evaluated[0]["not_deployable"] is True
    assert evaluated[0]["deployable_controller"] is False
    assert evaluated[0]["include_in_main_deployable_comparison"] is False


def test_computes_action_change_and_same_simulation_vs_gamma_one(
    tmp_path: Path,
) -> None:
    sim_changed = _simulation_id(j_value=0.2)
    case_changed = _case_id(j_value=0.2)
    config = _config(
        tmp_path,
        mapping_rows=[
            _mapping_row(gamma=1.0, source_row_ref="row:1"),
            _mapping_row(
                gamma=2.0,
                selected_J=0.2,
                simulation_id=sim_changed,
                source_row_ref="row:2",
            ),
        ],
        unique_rows=[
            _unique_row(),
            _unique_row(
                simulation_id=sim_changed,
                J=0.2,
                reuse_case_id=case_changed,
            ),
        ],
        reuse_rows=[
            _reuse_row(),
            _reuse_row(
                simulation_id=sim_changed,
                J=0.2,
                reuse_case_id=case_changed,
            ),
        ],
    )
    tables = load_campaign_input_tables(config)
    evaluated, _ = materialize_evaluated_campaign_rows(
        gamma_mapping_rows=tables.gamma_mapping_rows,
        unique_simulation_rows=tables.unique_simulation_rows,
        sweep_rows=tables.sweep_rows,
    )

    assert evaluated[0]["action_changed_vs_gamma_1"] is False
    assert evaluated[0]["same_simulation_as_gamma_1"] is True
    assert evaluated[1]["action_changed_vs_gamma_1"] is True
    assert evaluated[1]["same_simulation_as_gamma_1"] is False


def test_infers_normalized_j_d_positions_from_candidate_grid(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    tables = load_campaign_input_tables(config)
    evaluated, _ = materialize_evaluated_campaign_rows(
        gamma_mapping_rows=tables.gamma_mapping_rows,
        unique_simulation_rows=tables.unique_simulation_rows,
        sweep_rows=tables.sweep_rows,
    )

    assert evaluated[0]["normalized_J_position"] == pytest.approx(0.0)
    assert evaluated[0]["normalized_D_position"] == pytest.approx(1.0)


def test_summary_by_controller_gamma_computes_core_rates_and_means(
    tmp_path: Path,
) -> None:
    config = _config(
        tmp_path,
        mapping_rows=[
            _mapping_row(gamma=1.0, fallback_used="false", source_row_ref="row:1"),
            _mapping_row(gamma=2.0, fallback_used="true", source_row_ref="row:2"),
        ],
    )
    tables = load_campaign_input_tables(config)
    evaluated, _ = materialize_evaluated_campaign_rows(
        gamma_mapping_rows=tables.gamma_mapping_rows,
        unique_simulation_rows=tables.unique_simulation_rows,
        sweep_rows=tables.sweep_rows,
    )
    summary = summarize_tradeoff_rows(
        evaluated,
        group_columns=("controller_label", "gamma"),
        output_columns=("controller_label", "gamma", "row_count", "safe_case_ratio", "fallback_rate", "mean_performance_score"),
    )

    by_gamma = {row["gamma"]: row for row in summary}
    assert by_gamma[1.0]["safe_case_ratio"] == pytest.approx(1.0)
    assert by_gamma[2.0]["safe_case_ratio"] == pytest.approx(0.0)
    assert by_gamma[2.0]["fallback_rate"] == pytest.approx(1.0)
    assert by_gamma[1.0]["mean_performance_score"] == pytest.approx(0.2)


def test_action_sensitivity_identifies_duplicated_dynamic_responses(
    tmp_path: Path,
) -> None:
    config = _config(
        tmp_path,
        mapping_rows=[
            _mapping_row(gamma=1.0, source_row_ref="row:1"),
            _mapping_row(gamma=2.0, source_row_ref="row:2"),
        ],
    )
    tables = load_campaign_input_tables(config)
    evaluated, _ = materialize_evaluated_campaign_rows(
        gamma_mapping_rows=tables.gamma_mapping_rows,
        unique_simulation_rows=tables.unique_simulation_rows,
        sweep_rows=tables.sweep_rows,
    )

    sensitivity = build_action_sensitivity_summary(evaluated)

    assert sensitivity[0]["gamma_value_count"] == 2
    assert sensitivity[0]["unique_selected_action_count"] == 1
    assert sensitivity[0]["gamma_changed_action"] is False
    assert sensitivity[0]["unique_simulation_id_count"] == 1
    assert sensitivity[0]["dynamic_performance_can_differ_across_gamma"] is False


def test_input_files_are_not_mutated_and_existing_outputs_are_protected(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    input_paths = [
        Path(config.gamma_mapping_csv),
        Path(config.unique_simulation_manifest_csv),
        Path(config.reuse_manifest_csv),
        Path(config.closed_loop_jd_sweep_summary_csv),
    ]
    before = {path: path.read_bytes() for path in input_paths}

    result = run_safety_campaign_evaluation(config)

    assert len(result.evaluated_result_rows) == 1
    assert {path: path.read_bytes() for path in input_paths} == before

    protected = _config(tmp_path / "protected")
    existing_output = Path(protected.evaluated_results_csv)
    existing_output.parent.mkdir(parents=True)
    existing_output.write_text("do not overwrite", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_safety_campaign_evaluation(protected)
    assert existing_output.read_text(encoding="utf-8") == "do not overwrite"
