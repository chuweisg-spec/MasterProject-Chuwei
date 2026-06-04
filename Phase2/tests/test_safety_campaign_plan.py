from pathlib import Path

import pandas as pd
import pytest

from vsm_sim.safety_campaign_plan import (
    SafetyCampaignPlanConfig,
    build_gamma_mapping,
    build_unique_simulation_key,
    build_unique_simulation_manifest,
    load_planned_actions,
    mark_reusable_simulations,
    normalize_baseline_action,
    normalize_reuse_source_row,
    normalize_schedule_action,
    run_safety_campaign_plan,
    summarize_by_controller_gamma,
)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> Path:
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _schedule_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "source_file": "closed_loop_jd_sweep_summary.csv",
        "SCR": 2.0,
        "disturbance_mag": 0.02,
        "gamma": 1.0,
        "selector_type": "hard_min_violation",
        "selection_mode": "hard",
        "fallback_policy": "minimum_violation",
        "selected_J": 0.10,
        "selected_D": 4.0,
        "selected_candidate_id": (
            "closed_loop_jd_sweep__SCR_2p0000__dmag_0p0200"
            "__J_0p1000__D_4p0000__seg_0p5000__sim_5p0000"
        ),
        "selected_source_row_id": 11,
        "selected_performance_score": 0.1,
        "selected_overall_safe": "true",
        "selected_violation_count": 0,
        "selected_total_violation_severity": 0.0,
        "fallback_used": "false",
        "fallback_reason": "",
        "safe_candidate_count": 2,
    }
    row.update(overrides)
    return row


def _baseline_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "source_file": "closed_loop_jd_sweep_summary.csv",
        "baseline_type": "nominal_fixed",
        "baseline_scope": "global_fixed",
        "SCR": 2.0,
        "disturbance_mag": 0.02,
        "gamma": 1.0,
        "candidate_found": "true",
        "selected_J": 0.10,
        "selected_D": 2.0,
        "selected_candidate_id": (
            "closed_loop_jd_sweep__SCR_2p0000__dmag_0p0200"
            "__J_0p1000__D_2p0000__seg_0p5000__sim_5p0000"
        ),
        "selected_source_row_id": 10,
        "selected_performance_score": 0.2,
        "selected_overall_safe": "true",
        "selected_violation_count": 0,
        "selected_total_violation_severity": 0.0,
        "fallback_used": "false",
        "fallback_reason": "",
        "is_oracle": "false",
        "selection_ignored_safety": "false",
    }
    row.update(overrides)
    return row


def _reuse_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "case_id": (
            "closed_loop_jd_sweep__SCR_2p0000__dmag_0p0200"
            "__J_0p1000__D_4p0000__seg_0p5000__sim_5p0000"
        ),
        "SCR": 2.0,
        "disturbance_mag": 0.02,
        "J": 0.10,
        "D": 4.0,
        "segment_duration": 0.5,
        "score": 0.1,
    }
    row.update(overrides)
    return row


def _plan_config(tmp_path: Path, schedules: Path, baselines: Path, reuse: Path) -> SafetyCampaignPlanConfig:
    out_dir = tmp_path / "out"
    return SafetyCampaignPlanConfig(
        schedules_csv=schedules,
        baseline_table_csv=baselines,
        reuse_source_csv=reuse,
        source_manifest_csv=out_dir / "source_manifest.csv",
        unique_simulation_manifest_csv=out_dir / "unique.csv",
        gamma_mapping_csv=out_dir / "mapping.csv",
        reuse_manifest_csv=out_dir / "reuse.csv",
        summary_by_controller_gamma_csv=out_dir / "by_controller_gamma.csv",
        summary_by_scr_disturbance_csv=out_dir / "by_scr_disturbance.csv",
        key_findings_md=out_dir / "findings.md",
        campaign_doc_md=out_dir / "doc.md",
    )


def test_loads_schedule_and_baseline_rows(tmp_path: Path) -> None:
    schedules = _write_csv(
        tmp_path / "schedules.csv",
        [
            _schedule_row(),
            _schedule_row(selector_type="not_requested"),
        ],
    )
    baselines = _write_csv(
        tmp_path / "baselines.csv",
        [
            _baseline_row(),
            _baseline_row(baseline_type="nominal_fixed", candidate_found="false"),
        ],
    )

    actions, manifest = load_planned_actions(schedules, baselines)

    assert len(actions) == 2
    assert {row["controller_label"] for row in actions} == {
        "hard_min_violation",
        "nominal_fixed",
    }
    assert manifest[0]["rows_skipped"] == 1
    assert manifest[1]["rows_skipped"] == 1


def test_normalizes_controller_labels_and_families() -> None:
    schedule = normalize_schedule_action(
        _schedule_row(selector_type="soft_penalty_1"),
        source_table="schedules.csv",
        source_row_index=0,
    )
    fixed = normalize_baseline_action(
        _baseline_row(baseline_type="best_fixed_performance"),
        source_table="baselines.csv",
        source_row_index=0,
    )

    assert schedule["controller_family"] == "safety_schedule"
    assert fixed["controller_family"] == "fixed_baseline"
    assert fixed["selection_ignored_safety"] is True
    assert fixed["not_deployable"] is False


def test_unique_simulation_key_excludes_gamma() -> None:
    first = normalize_schedule_action(
        _schedule_row(gamma=1.0),
        source_table="schedules.csv",
        source_row_index=0,
    )
    second = normalize_schedule_action(
        _schedule_row(gamma=2.0, selected_overall_safe="false"),
        source_table="schedules.csv",
        source_row_index=1,
    )

    assert build_unique_simulation_key(first) == build_unique_simulation_key(second)


def test_deduplicates_repeated_gamma_rows_with_identical_action() -> None:
    actions = [
        normalize_schedule_action(
            _schedule_row(gamma=1.0),
            source_table="schedules.csv",
            source_row_index=0,
        ),
        normalize_schedule_action(
            _schedule_row(gamma=2.0),
            source_table="schedules.csv",
            source_row_index=1,
        ),
    ]

    unique = build_unique_simulation_manifest(actions)

    assert len(unique) == 1
    assert unique[0]["associated_gammas"] == "1|2"


def test_gamma_mapping_maps_rows_to_same_simulation_id() -> None:
    actions = [
        normalize_schedule_action(
            _schedule_row(gamma=1.0),
            source_table="schedules.csv",
            source_row_index=0,
        ),
        normalize_schedule_action(
            _schedule_row(gamma=2.0),
            source_table="schedules.csv",
            source_row_index=1,
        ),
    ]
    unique = build_unique_simulation_manifest(actions)

    mapping = build_gamma_mapping(actions, unique)

    assert len(mapping) == 2
    assert {row["simulation_id"] for row in mapping} == {unique[0]["simulation_id"]}


def test_oracle_rows_are_marked_not_deployable() -> None:
    oracle = normalize_baseline_action(
        _baseline_row(
            baseline_type="unconstrained_oracle_per_case",
            is_oracle="true",
            selection_ignored_safety="true",
        ),
        source_table="baselines.csv",
        source_row_index=0,
    )

    assert oracle["is_oracle"] is True
    assert oracle["not_deployable"] is True
    assert oracle["controller_family"] == "unconstrained_performance_oracle"


def test_matches_reusable_existing_closed_loop_sweep_rows() -> None:
    action = normalize_schedule_action(
        _schedule_row(),
        source_table="schedules.csv",
        source_row_index=0,
    )
    unique = build_unique_simulation_manifest([action])
    reuse = normalize_reuse_source_row(_reuse_row(), source_table="sweep.csv")

    matched = mark_reusable_simulations(unique, [reuse])

    assert matched[0]["can_reuse_existing_closed_loop_sweep_result"] is True
    assert matched[0]["needs_new_simulation"] is False
    assert matched[0]["reuse_case_id"] == reuse["case_id"]


def test_missing_dynamic_result_needs_new_simulation() -> None:
    action = normalize_schedule_action(
        _schedule_row(),
        source_table="schedules.csv",
        source_row_index=0,
    )
    unique = build_unique_simulation_manifest([action])
    reuse = normalize_reuse_source_row(
        _reuse_row(J=0.20),
        source_table="sweep.csv",
    )

    matched = mark_reusable_simulations(unique, [reuse])

    assert matched[0]["can_reuse_existing_closed_loop_sweep_result"] is False
    assert matched[0]["needs_new_simulation"] is True
    assert "No exact matching" in matched[0]["reason"]


def test_summary_by_controller_gamma_computes_unique_count_and_fallback_rate() -> None:
    actions = [
        normalize_schedule_action(
            _schedule_row(
                disturbance_mag=0.02,
                selected_candidate_id=(
                    "closed_loop_jd_sweep__SCR_2p0000__dmag_0p0200"
                    "__J_0p1000__D_4p0000__seg_0p5000__sim_5p0000"
                ),
            ),
            source_table="schedules.csv",
            source_row_index=0,
        ),
        normalize_schedule_action(
            _schedule_row(
                disturbance_mag=0.05,
                fallback_used="true",
                selected_overall_safe="false",
                selected_total_violation_severity=0.5,
                selected_candidate_id=(
                    "closed_loop_jd_sweep__SCR_2p0000__dmag_0p0500"
                    "__J_0p2000__D_4p0000__seg_0p5000__sim_5p0000"
                ),
                selected_J=0.20,
            ),
            source_table="schedules.csv",
            source_row_index=1,
        ),
    ]
    unique = mark_reusable_simulations(build_unique_simulation_manifest(actions), [])
    mapping = build_gamma_mapping(actions, unique)

    summary = summarize_by_controller_gamma(actions, mapping, unique)

    assert summary[0]["planned_rows"] == 2
    assert summary[0]["unique_simulation_count"] == 2
    assert summary[0]["fallback_rate"] == pytest.approx(0.5)
    assert summary[0]["safe_selection_ratio"] == pytest.approx(0.5)


def test_input_files_are_not_mutated_and_existing_outputs_are_protected(
    tmp_path: Path,
) -> None:
    schedules = _write_csv(tmp_path / "schedules.csv", [_schedule_row()])
    baselines = _write_csv(tmp_path / "baselines.csv", [_baseline_row()])
    reuse = _write_csv(tmp_path / "reuse.csv", [_reuse_row()])
    before = {
        schedules: schedules.read_bytes(),
        baselines: baselines.read_bytes(),
        reuse: reuse.read_bytes(),
    }

    config = _plan_config(tmp_path, schedules, baselines, reuse)
    run_safety_campaign_plan(config)

    assert {path: path.read_bytes() for path in before} == before

    protected = _plan_config(tmp_path / "protected_case", schedules, baselines, reuse)
    protected_path = Path(protected.unique_simulation_manifest_csv)
    protected_path.parent.mkdir(parents=True)
    protected_path.write_text("do not overwrite", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_safety_campaign_plan(protected)
    assert protected_path.read_text(encoding="utf-8") == "do not overwrite"
