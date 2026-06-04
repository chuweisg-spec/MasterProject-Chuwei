"""Plan a minimal closed-loop safety-factor campaign from offline schedules.

This module is pure Python planning infrastructure. It reads the Step 4
offline safety-factor schedules and baselines, deduplicates dynamic simulation
actions, and checks whether matching reduced-order closed-loop sweep rows
already exist. It does not call MATLAB/Simulink and it does not change
controller behavior.
"""

from __future__ import annotations

import csv
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


PHASE2_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PHASE2_DIR.parent
SUMMARY_DIR = PHASE2_DIR / "results" / "summary"

DEFAULT_SCHEDULES_CSV = SUMMARY_DIR / "safety_factor_schedules.csv"
DEFAULT_BASELINE_TABLE_CSV = SUMMARY_DIR / "safety_factor_baseline_table.csv"
DEFAULT_REUSE_SOURCE_CSV = SUMMARY_DIR / "closed_loop_jd_sweep_summary.csv"

DEFAULT_SOURCE_MANIFEST_CSV = (
    SUMMARY_DIR / "safety_campaign_plan_source_manifest.csv"
)
DEFAULT_UNIQUE_SIMULATION_MANIFEST_CSV = (
    SUMMARY_DIR / "safety_campaign_unique_simulation_manifest.csv"
)
DEFAULT_GAMMA_MAPPING_CSV = SUMMARY_DIR / "safety_campaign_gamma_mapping.csv"
DEFAULT_REUSE_MANIFEST_CSV = SUMMARY_DIR / "safety_campaign_reuse_manifest.csv"
DEFAULT_SUMMARY_BY_CONTROLLER_GAMMA_CSV = (
    SUMMARY_DIR / "safety_campaign_plan_summary_by_controller_gamma.csv"
)
DEFAULT_SUMMARY_BY_SCR_DISTURBANCE_CSV = (
    SUMMARY_DIR / "safety_campaign_plan_summary_by_scr_disturbance.csv"
)
DEFAULT_KEY_FINDINGS_MD = SUMMARY_DIR / "safety_campaign_plan_key_findings.md"
DEFAULT_CAMPAIGN_DOC_MD = REPO_DIR / "paper" / "safety" / "safety_campaign_plan.md"

DEFAULT_SEGMENT_DURATION = 0.5
DEFAULT_SIM_TIME = 5.0

SCHEDULE_CONTROLLER_LABELS: tuple[str, ...] = (
    "hard_min_violation",
    "hard_best_performance",
    "soft_penalty_1",
)
BASELINE_CONTROLLER_LABELS: tuple[str, ...] = (
    "nominal_fixed",
    "best_fixed_performance",
    "best_fixed_safe",
    "oracle_safe_per_case",
    "unconstrained_oracle_per_case",
)
CONTROLLER_LABEL_ORDER: tuple[str, ...] = (
    *SCHEDULE_CONTROLLER_LABELS,
    *BASELINE_CONTROLLER_LABELS,
)

ORACLE_CONTROLLER_LABELS: frozenset[str] = frozenset(
    {"oracle_safe_per_case", "unconstrained_oracle_per_case"}
)
SAFETY_IGNORING_SELECTION_LABELS: frozenset[str] = frozenset(
    {"best_fixed_performance", "unconstrained_oracle_per_case"}
)

CONTROLLER_FAMILY_BY_LABEL: dict[str, str] = {
    "hard_min_violation": "safety_schedule",
    "hard_best_performance": "safety_schedule",
    "soft_penalty_1": "safety_schedule",
    "nominal_fixed": "fixed_baseline",
    "best_fixed_performance": "fixed_baseline",
    "best_fixed_safe": "fixed_baseline",
    "oracle_safe_per_case": "oracle_upper_bound",
    "unconstrained_oracle_per_case": "unconstrained_performance_oracle",
}

SOURCE_MANIFEST_COLUMNS: tuple[str, ...] = (
    "source_table",
    "source_path",
    "source_role",
    "row_count",
    "rows_included",
    "rows_skipped",
    "controller_labels_requested",
    "controller_labels_included",
    "columns",
    "compatible",
    "reason",
)

UNIQUE_SIMULATION_COLUMNS: tuple[str, ...] = (
    "simulation_id",
    "SCR",
    "disturbance_mag",
    "J",
    "D",
    "segment_duration",
    "sim_time",
    "associated_controller_labels",
    "associated_gammas",
    "associated_source_rows",
    "can_reuse_existing_closed_loop_sweep_result",
    "reuse_source_file",
    "reuse_case_id",
    "needs_new_simulation",
    "reason",
)

GAMMA_MAPPING_COLUMNS: tuple[str, ...] = (
    "controller_label",
    "controller_family",
    "SCR",
    "disturbance_mag",
    "gamma",
    "selected_J",
    "selected_D",
    "simulation_id",
    "selected_overall_safe",
    "fallback_used",
    "is_oracle",
    "not_deployable",
    "selection_ignored_safety",
    "source_table",
    "source_row_ref",
)

REUSE_MANIFEST_COLUMNS: tuple[str, ...] = (
    "simulation_id",
    "SCR",
    "disturbance_mag",
    "J",
    "D",
    "segment_duration",
    "sim_time",
    "can_reuse_existing_closed_loop_sweep_result",
    "reuse_source_file",
    "reuse_case_id",
    "needs_new_simulation",
    "reason",
)

SUMMARY_BY_CONTROLLER_GAMMA_COLUMNS: tuple[str, ...] = (
    "controller_label",
    "gamma",
    "planned_rows",
    "unique_simulation_count",
    "reused_simulation_count",
    "new_simulation_count",
    "safe_selection_ratio",
    "fallback_rate",
    "mean_selected_total_violation_severity",
    "mean_selected_J",
    "mean_selected_D",
    "gamma_changes_action",
)

SUMMARY_BY_SCR_DISTURBANCE_COLUMNS: tuple[str, ...] = (
    "SCR",
    "disturbance_mag",
    "planned_rows",
    "unique_simulation_count",
    "new_simulation_count",
    "controllers_included",
    "gammas_included",
    "any_no_safe_candidate_or_fallback",
    "notes",
)


@dataclass(frozen=True)
class SafetyCampaignPlanConfig:
    """Input and output paths for Step 5A campaign planning."""

    schedules_csv: Path | str = DEFAULT_SCHEDULES_CSV
    baseline_table_csv: Path | str = DEFAULT_BASELINE_TABLE_CSV
    reuse_source_csv: Path | str | None = DEFAULT_REUSE_SOURCE_CSV
    source_manifest_csv: Path | str = DEFAULT_SOURCE_MANIFEST_CSV
    unique_simulation_manifest_csv: Path | str = (
        DEFAULT_UNIQUE_SIMULATION_MANIFEST_CSV
    )
    gamma_mapping_csv: Path | str = DEFAULT_GAMMA_MAPPING_CSV
    reuse_manifest_csv: Path | str = DEFAULT_REUSE_MANIFEST_CSV
    summary_by_controller_gamma_csv: Path | str = (
        DEFAULT_SUMMARY_BY_CONTROLLER_GAMMA_CSV
    )
    summary_by_scr_disturbance_csv: Path | str = (
        DEFAULT_SUMMARY_BY_SCR_DISTURBANCE_CSV
    )
    key_findings_md: Path | str = DEFAULT_KEY_FINDINGS_MD
    campaign_doc_md: Path | str = DEFAULT_CAMPAIGN_DOC_MD
    allow_overwrite_result_files: bool = False


@dataclass(frozen=True)
class SafetyCampaignPlanResult:
    """In-memory Step 5A campaign planning outputs."""

    planned_actions: list[dict[str, Any]]
    source_manifest_rows: list[dict[str, Any]]
    unique_simulation_rows: list[dict[str, Any]]
    gamma_mapping_rows: list[dict[str, Any]]
    reuse_manifest_rows: list[dict[str, Any]]
    summary_by_controller_gamma_rows: list[dict[str, Any]]
    summary_by_scr_disturbance_rows: list[dict[str, Any]]
    key_findings_markdown: str
    campaign_doc_markdown: str


def run_safety_campaign_plan(
    config: SafetyCampaignPlanConfig | None = None,
) -> SafetyCampaignPlanResult:
    """Run Step 5A campaign planning and write configured output artifacts."""

    cfg = config or SafetyCampaignPlanConfig()
    result_paths = (
        cfg.source_manifest_csv,
        cfg.unique_simulation_manifest_csv,
        cfg.gamma_mapping_csv,
        cfg.reuse_manifest_csv,
        cfg.summary_by_controller_gamma_csv,
        cfg.summary_by_scr_disturbance_csv,
        cfg.key_findings_md,
    )
    if not cfg.allow_overwrite_result_files:
        existing = [Path(path) for path in result_paths if Path(path).exists()]
        if existing:
            names = ", ".join(_display_path(path) for path in existing)
            raise FileExistsError(
                "Refusing to overwrite existing Step 5A result files: " + names
            )

    actions, source_manifest_rows = load_planned_actions(
        cfg.schedules_csv,
        cfg.baseline_table_csv,
    )
    reuse_rows, reuse_manifest = load_reuse_source_rows(cfg.reuse_source_csv)
    source_manifest_rows.append(reuse_manifest)

    unique_rows = build_unique_simulation_manifest(actions)
    unique_rows = mark_reusable_simulations(unique_rows, reuse_rows)
    gamma_mapping_rows = build_gamma_mapping(actions, unique_rows)
    reuse_manifest_rows = build_reuse_manifest(unique_rows)
    summary_by_controller_gamma = summarize_by_controller_gamma(
        actions,
        gamma_mapping_rows,
        unique_rows,
    )
    summary_by_scr_disturbance = summarize_by_scr_disturbance(
        actions,
        gamma_mapping_rows,
        unique_rows,
    )
    key_findings = render_key_findings_markdown(
        actions=actions,
        unique_rows=unique_rows,
        summary_by_controller_gamma=summary_by_controller_gamma,
        summary_by_scr_disturbance=summary_by_scr_disturbance,
        reuse_source_csv=cfg.reuse_source_csv,
    )
    campaign_doc = render_campaign_doc_markdown(
        actions=actions,
        source_manifest_rows=source_manifest_rows,
        unique_rows=unique_rows,
        reuse_source_csv=cfg.reuse_source_csv,
    )

    write_csv(cfg.source_manifest_csv, SOURCE_MANIFEST_COLUMNS, source_manifest_rows)
    write_csv(
        cfg.unique_simulation_manifest_csv,
        UNIQUE_SIMULATION_COLUMNS,
        unique_rows,
    )
    write_csv(cfg.gamma_mapping_csv, GAMMA_MAPPING_COLUMNS, gamma_mapping_rows)
    write_csv(cfg.reuse_manifest_csv, REUSE_MANIFEST_COLUMNS, reuse_manifest_rows)
    write_csv(
        cfg.summary_by_controller_gamma_csv,
        SUMMARY_BY_CONTROLLER_GAMMA_COLUMNS,
        summary_by_controller_gamma,
    )
    write_csv(
        cfg.summary_by_scr_disturbance_csv,
        SUMMARY_BY_SCR_DISTURBANCE_COLUMNS,
        summary_by_scr_disturbance,
    )
    write_text(cfg.key_findings_md, key_findings)
    write_text(cfg.campaign_doc_md, campaign_doc)

    return SafetyCampaignPlanResult(
        planned_actions=actions,
        source_manifest_rows=source_manifest_rows,
        unique_simulation_rows=unique_rows,
        gamma_mapping_rows=gamma_mapping_rows,
        reuse_manifest_rows=reuse_manifest_rows,
        summary_by_controller_gamma_rows=summary_by_controller_gamma,
        summary_by_scr_disturbance_rows=summary_by_scr_disturbance,
        key_findings_markdown=key_findings,
        campaign_doc_markdown=campaign_doc,
    )


def load_planned_actions(
    schedules_csv: Path | str,
    baseline_table_csv: Path | str,
    *,
    schedule_controller_labels: Sequence[str] = SCHEDULE_CONTROLLER_LABELS,
    baseline_controller_labels: Sequence[str] = BASELINE_CONTROLLER_LABELS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load and normalize Step 4 schedules and baselines into planned actions."""

    schedule_path = Path(schedules_csv)
    baseline_path = Path(baseline_table_csv)
    schedule_rows, schedule_columns = read_csv_rows(schedule_path)
    baseline_rows, baseline_columns = read_csv_rows(baseline_path)

    actions: list[dict[str, Any]] = []
    schedule_included = []
    schedule_skipped = 0
    for row_index, row in enumerate(schedule_rows):
        label = str(row.get("selector_type") or "")
        if label not in schedule_controller_labels:
            schedule_skipped += 1
            continue
        action = normalize_schedule_action(
            row,
            source_table=schedule_path.name,
            source_row_index=row_index,
        )
        actions.append(action)
        schedule_included.append(label)

    baseline_included = []
    baseline_skipped = 0
    for row_index, row in enumerate(baseline_rows):
        label = str(row.get("baseline_type") or "")
        candidate_found = _as_bool(row.get("candidate_found", True))
        if label not in baseline_controller_labels or not candidate_found:
            baseline_skipped += 1
            continue
        action = normalize_baseline_action(
            row,
            source_table=baseline_path.name,
            source_row_index=row_index,
        )
        actions.append(action)
        baseline_included.append(label)

    manifest_rows = [
        _source_manifest_row(
            source_path=schedule_path,
            role="offline_safety_schedule_actions",
            row_count=len(schedule_rows),
            rows_included=len(schedule_included),
            rows_skipped=schedule_skipped,
            requested_labels=schedule_controller_labels,
            included_labels=schedule_included,
            columns=schedule_columns,
            compatible=True,
            reason="loaded selected offline safety schedule actions",
        ),
        _source_manifest_row(
            source_path=baseline_path,
            role="offline_baseline_actions",
            row_count=len(baseline_rows),
            rows_included=len(baseline_included),
            rows_skipped=baseline_skipped,
            requested_labels=baseline_controller_labels,
            included_labels=baseline_included,
            columns=baseline_columns,
            compatible=True,
            reason="loaded selected offline baseline actions",
        ),
    ]

    actions.sort(
        key=lambda row: (
            _controller_order(row.get("controller_label")),
            _sort_value(row.get("gamma")),
            _sort_value(row.get("SCR")),
            _sort_value(row.get("disturbance_mag")),
            _sort_value(row.get("selected_J")),
            _sort_value(row.get("selected_D")),
            str(row.get("source_row_ref") or ""),
        )
    )
    return actions, manifest_rows


def normalize_schedule_action(
    row: Mapping[str, Any],
    *,
    source_table: str,
    source_row_index: int,
) -> dict[str, Any]:
    """Normalize one row from `safety_factor_schedules.csv`."""

    label = str(row.get("selector_type") or "")
    if label not in CONTROLLER_FAMILY_BY_LABEL:
        raise ValueError(f"Unknown schedule controller label: {label!r}.")
    candidate_id = str(row.get("selected_candidate_id") or "")
    return _planned_action(
        source_table=source_table,
        source_row_index=source_row_index,
        controller_label=label,
        controller_family=CONTROLLER_FAMILY_BY_LABEL[label],
        scr=row.get("SCR"),
        disturbance=row.get("disturbance_mag"),
        gamma=row.get("gamma"),
        selected_j=row.get("selected_J"),
        selected_d=row.get("selected_D"),
        selected_overall_safe=row.get("selected_overall_safe"),
        selected_violation_count=row.get("selected_violation_count"),
        selected_total_violation_severity=row.get(
            "selected_total_violation_severity"
        ),
        fallback_used=row.get("fallback_used"),
        fallback_reason=row.get("fallback_reason", ""),
        is_oracle=False,
        not_deployable=False,
        selection_ignored_safety=False,
        selected_candidate_id=candidate_id,
        selected_source_row_id=row.get("selected_source_row_id", ""),
        segment_duration=_infer_segment_duration(row, candidate_id),
        sim_time=_infer_sim_time(row, candidate_id),
        safe_candidate_count=row.get("safe_candidate_count", ""),
    )


def normalize_baseline_action(
    row: Mapping[str, Any],
    *,
    source_table: str,
    source_row_index: int,
) -> dict[str, Any]:
    """Normalize one row from `safety_factor_baseline_table.csv`."""

    label = str(row.get("baseline_type") or "")
    if label not in CONTROLLER_FAMILY_BY_LABEL:
        raise ValueError(f"Unknown baseline controller label: {label!r}.")
    is_oracle = _as_bool(row.get("is_oracle")) or label in ORACLE_CONTROLLER_LABELS
    candidate_id = str(row.get("selected_candidate_id") or "")
    selection_ignored = (
        _as_bool(row.get("selection_ignored_safety"))
        or label in SAFETY_IGNORING_SELECTION_LABELS
    )
    return _planned_action(
        source_table=source_table,
        source_row_index=source_row_index,
        controller_label=label,
        controller_family=CONTROLLER_FAMILY_BY_LABEL[label],
        scr=row.get("SCR"),
        disturbance=row.get("disturbance_mag"),
        gamma=row.get("gamma"),
        selected_j=row.get("selected_J"),
        selected_d=row.get("selected_D"),
        selected_overall_safe=row.get("selected_overall_safe"),
        selected_violation_count=row.get("selected_violation_count"),
        selected_total_violation_severity=row.get(
            "selected_total_violation_severity"
        ),
        fallback_used=row.get("fallback_used"),
        fallback_reason=row.get("fallback_reason", ""),
        is_oracle=is_oracle,
        not_deployable=is_oracle,
        selection_ignored_safety=selection_ignored,
        selected_candidate_id=candidate_id,
        selected_source_row_id=row.get("selected_source_row_id", ""),
        segment_duration=_infer_segment_duration(row, candidate_id),
        sim_time=_infer_sim_time(row, candidate_id),
        safe_candidate_count=row.get("safe_candidate_count", ""),
    )


def build_unique_simulation_key(row: Mapping[str, Any]) -> tuple[float, ...]:
    """Build the dynamic simulation key without including gamma."""

    return (
        _key_float(row.get("SCR")),
        _key_float(row.get("disturbance_mag")),
        _key_float(row.get("selected_J", row.get("J"))),
        _key_float(row.get("selected_D", row.get("D"))),
        _key_float(row.get("segment_duration")),
        _key_float(row.get("sim_time")),
    )


def build_unique_simulation_manifest(
    actions: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Deduplicate planned actions into unique dynamic simulation rows."""

    grouped: dict[tuple[float, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for action in actions:
        grouped[build_unique_simulation_key(action)].append(action)

    unique_rows: list[dict[str, Any]] = []
    for key in sorted(grouped, key=_sort_tuple):
        scr, disturbance, j_value, d_value, segment_duration, sim_time = key
        group = grouped[key]
        simulation_id = simulation_id_for_key(key)
        unique_rows.append(
            _ordered(
                {
                    "simulation_id": simulation_id,
                    "SCR": scr,
                    "disturbance_mag": disturbance,
                    "J": j_value,
                    "D": d_value,
                    "segment_duration": segment_duration,
                    "sim_time": sim_time,
                    "associated_controller_labels": _join_ordered_labels(
                        row.get("controller_label") for row in group
                    ),
                    "associated_gammas": _join_numbers(
                        row.get("gamma") for row in group
                    ),
                    "associated_source_rows": ";".join(
                        sorted(str(row.get("source_row_ref") or "") for row in group)
                    ),
                    "can_reuse_existing_closed_loop_sweep_result": False,
                    "reuse_source_file": "",
                    "reuse_case_id": "",
                    "needs_new_simulation": True,
                    "reason": "Reuse matching has not been applied.",
                },
                UNIQUE_SIMULATION_COLUMNS,
            )
        )
    return unique_rows


def build_gamma_mapping(
    actions: Sequence[Mapping[str, Any]],
    unique_simulation_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Map every source schedule/baseline action to a unique simulation id."""

    simulation_by_key = {
        build_unique_simulation_key(row): row["simulation_id"]
        for row in unique_simulation_rows
    }
    mapping_rows: list[dict[str, Any]] = []
    for action in sorted(
        actions,
        key=lambda row: (
            _controller_order(row.get("controller_label")),
            _sort_value(row.get("gamma")),
            _sort_value(row.get("SCR")),
            _sort_value(row.get("disturbance_mag")),
            str(row.get("source_row_ref") or ""),
        ),
    ):
        simulation_id = simulation_by_key[build_unique_simulation_key(action)]
        mapping_rows.append(
            _ordered(
                {
                    "controller_label": action["controller_label"],
                    "controller_family": action["controller_family"],
                    "SCR": action["SCR"],
                    "disturbance_mag": action["disturbance_mag"],
                    "gamma": action["gamma"],
                    "selected_J": action["selected_J"],
                    "selected_D": action["selected_D"],
                    "simulation_id": simulation_id,
                    "selected_overall_safe": action["selected_overall_safe"],
                    "fallback_used": action["fallback_used"],
                    "is_oracle": action["is_oracle"],
                    "not_deployable": action["not_deployable"],
                    "selection_ignored_safety": action["selection_ignored_safety"],
                    "source_table": action["source_table"],
                    "source_row_ref": action["source_row_ref"],
                },
                GAMMA_MAPPING_COLUMNS,
            )
        )
    return mapping_rows


def load_reuse_source_rows(
    reuse_source_csv: Path | str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load optional existing closed-loop sweep rows for reuse matching."""

    if reuse_source_csv is None:
        return [], _source_manifest_row(
            source_path=Path(""),
            role="existing_closed_loop_sweep_reuse_source",
            row_count=0,
            rows_included=0,
            rows_skipped=0,
            requested_labels=(),
            included_labels=(),
            columns=(),
            compatible=False,
            reason="no reuse source configured",
            source_table="",
        )

    path = Path(reuse_source_csv)
    if not path.exists():
        return [], _source_manifest_row(
            source_path=path,
            role="existing_closed_loop_sweep_reuse_source",
            row_count=0,
            rows_included=0,
            rows_skipped=0,
            requested_labels=(),
            included_labels=(),
            columns=(),
            compatible=False,
            reason="reuse source file not found",
        )

    rows, columns = read_csv_rows(path)
    normalized: list[dict[str, Any]] = []
    skipped = 0
    for row in rows:
        try:
            normalized.append(normalize_reuse_source_row(row, source_table=path.name))
        except ValueError:
            skipped += 1

    return normalized, _source_manifest_row(
        source_path=path,
        role="existing_closed_loop_sweep_reuse_source",
        row_count=len(rows),
        rows_included=len(normalized),
        rows_skipped=skipped,
        requested_labels=(),
        included_labels=(),
        columns=columns,
        compatible=bool(normalized),
        reason=(
            "loaded existing reduced-order closed-loop sweep rows for exact matching"
            if normalized
            else "no reusable rows with complete simulation keys"
        ),
    )


def normalize_reuse_source_row(
    row: Mapping[str, Any],
    *,
    source_table: str,
) -> dict[str, Any]:
    """Normalize one existing sweep row for exact dynamic-result matching."""

    case_id = str(row.get("case_id") or row.get("selected_candidate_id") or "")
    segment_duration = _infer_segment_duration(row, case_id)
    sim_time = _infer_sim_time(row, case_id)
    return {
        "source_table": source_table,
        "case_id": case_id,
        "SCR": _required_float(row.get("SCR"), "reuse SCR"),
        "disturbance_mag": _required_float(
            row.get("disturbance_mag"),
            "reuse disturbance_mag",
        ),
        "J": _required_float(row.get("J"), "reuse J"),
        "D": _required_float(row.get("D"), "reuse D"),
        "segment_duration": segment_duration,
        "sim_time": sim_time,
    }


def mark_reusable_simulations(
    unique_rows: Sequence[Mapping[str, Any]],
    reuse_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Mark unique simulations that exactly match existing sweep results."""

    reuse_by_key: dict[tuple[float, ...], Mapping[str, Any]] = {}
    for row in reuse_rows:
        key = build_unique_simulation_key(row)
        reuse_by_key.setdefault(key, row)

    matched_rows: list[dict[str, Any]] = []
    for row in unique_rows:
        key = build_unique_simulation_key(row)
        match = reuse_by_key.get(key)
        updated = dict(row)
        if match is None:
            if reuse_rows:
                reason = "No exact matching existing closed-loop J,D sweep row found."
            else:
                reason = "No existing closed-loop J,D sweep reuse source was available."
            updated.update(
                {
                    "can_reuse_existing_closed_loop_sweep_result": False,
                    "reuse_source_file": "",
                    "reuse_case_id": "",
                    "needs_new_simulation": True,
                    "reason": reason,
                }
            )
        else:
            updated.update(
                {
                    "can_reuse_existing_closed_loop_sweep_result": True,
                    "reuse_source_file": match.get("source_table", ""),
                    "reuse_case_id": match.get("case_id", ""),
                    "needs_new_simulation": False,
                    "reason": "Exact match found in existing closed-loop J,D sweep.",
                }
            )
        matched_rows.append(_ordered(updated, UNIQUE_SIMULATION_COLUMNS))
    return matched_rows


def build_reuse_manifest(
    unique_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Render the reuse manifest from the matched unique simulation rows."""

    return [
        _ordered(row, REUSE_MANIFEST_COLUMNS)
        for row in sorted(
            unique_rows,
            key=lambda item: (
                _sort_value(item.get("SCR")),
                _sort_value(item.get("disturbance_mag")),
                _sort_value(item.get("J")),
                _sort_value(item.get("D")),
                _sort_value(item.get("segment_duration")),
                _sort_value(item.get("sim_time")),
            ),
        )
    ]


def summarize_by_controller_gamma(
    actions: Sequence[Mapping[str, Any]],
    gamma_mapping_rows: Sequence[Mapping[str, Any]],
    unique_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize planned rows, deduplication, reuse, and action changes."""

    action_by_mapping_key = _actions_by_mapping_key(actions)
    unique_by_id = {str(row["simulation_id"]): row for row in unique_rows}
    grouped: dict[tuple[str, float], list[Mapping[str, Any]]] = defaultdict(list)
    for mapping in gamma_mapping_rows:
        grouped[
            (
                str(mapping.get("controller_label") or ""),
                _required_float(mapping.get("gamma"), "gamma"),
            )
        ].append(mapping)

    baseline_actions = _gamma_one_actions(actions)
    summary_rows: list[dict[str, Any]] = []
    for key in sorted(
        grouped,
        key=lambda item: (_controller_order(item[0]), _sort_value(item[1])),
    ):
        controller_label, gamma = key
        mappings = grouped[key]
        simulation_ids = sorted({str(row["simulation_id"]) for row in mappings})
        unique_for_group = [unique_by_id[simulation_id] for simulation_id in simulation_ids]
        action_rows = [
            action_by_mapping_key[_mapping_identity(row)]
            for row in mappings
            if _mapping_identity(row) in action_by_mapping_key
        ]
        gamma_changes = gamma_changes_action_for_group(
            action_rows,
            baseline_actions,
        )
        summary_rows.append(
            _ordered(
                {
                    "controller_label": controller_label,
                    "gamma": gamma,
                    "planned_rows": len(mappings),
                    "unique_simulation_count": len(simulation_ids),
                    "reused_simulation_count": sum(
                        1
                        for row in unique_for_group
                        if _as_bool(
                            row.get("can_reuse_existing_closed_loop_sweep_result")
                        )
                    ),
                    "new_simulation_count": sum(
                        1
                        for row in unique_for_group
                        if _as_bool(row.get("needs_new_simulation"))
                    ),
                    "safe_selection_ratio": _ratio(
                        _as_bool(row.get("selected_overall_safe"))
                        for row in action_rows
                    ),
                    "fallback_rate": _ratio(
                        _as_bool(row.get("fallback_used")) for row in action_rows
                    ),
                    "mean_selected_total_violation_severity": _mean(
                        _numeric_values(
                            action_rows,
                            "selected_total_violation_severity",
                        )
                    ),
                    "mean_selected_J": _mean(_numeric_values(action_rows, "selected_J")),
                    "mean_selected_D": _mean(_numeric_values(action_rows, "selected_D")),
                    "gamma_changes_action": gamma_changes,
                },
                SUMMARY_BY_CONTROLLER_GAMMA_COLUMNS,
            )
        )
    return summary_rows


def summarize_by_scr_disturbance(
    actions: Sequence[Mapping[str, Any]],
    gamma_mapping_rows: Sequence[Mapping[str, Any]],
    unique_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize planned actions by operating condition."""

    action_by_mapping_key = _actions_by_mapping_key(actions)
    unique_by_id = {str(row["simulation_id"]): row for row in unique_rows}
    grouped: dict[tuple[float, float], list[Mapping[str, Any]]] = defaultdict(list)
    for mapping in gamma_mapping_rows:
        grouped[
            (
                _required_float(mapping.get("SCR"), "SCR"),
                _required_float(mapping.get("disturbance_mag"), "disturbance_mag"),
            )
        ].append(mapping)

    output: list[dict[str, Any]] = []
    for key in sorted(grouped, key=_sort_tuple):
        scr, disturbance = key
        mappings = grouped[key]
        simulation_ids = sorted({str(row["simulation_id"]) for row in mappings})
        unique_for_group = [unique_by_id[simulation_id] for simulation_id in simulation_ids]
        action_rows = [
            action_by_mapping_key[_mapping_identity(row)]
            for row in mappings
            if _mapping_identity(row) in action_by_mapping_key
        ]
        fallback_or_no_safe = any(
            _as_bool(row.get("fallback_used")) or _safe_candidate_count_is_zero(row)
            for row in action_rows
        )
        unsafe_count = sum(
            1 for row in action_rows if not _as_bool(row.get("selected_overall_safe"))
        )
        oracle_count = sum(1 for row in action_rows if _as_bool(row.get("is_oracle")))
        new_count = sum(
            1 for row in unique_for_group if _as_bool(row.get("needs_new_simulation"))
        )
        notes = _scenario_notes(
            fallback_or_no_safe=fallback_or_no_safe,
            unsafe_count=unsafe_count,
            oracle_count=oracle_count,
            new_count=new_count,
        )
        output.append(
            _ordered(
                {
                    "SCR": scr,
                    "disturbance_mag": disturbance,
                    "planned_rows": len(mappings),
                    "unique_simulation_count": len(simulation_ids),
                    "new_simulation_count": new_count,
                    "controllers_included": _join_ordered_labels(
                        row.get("controller_label") for row in mappings
                    ),
                    "gammas_included": _join_numbers(
                        row.get("gamma") for row in mappings
                    ),
                    "any_no_safe_candidate_or_fallback": fallback_or_no_safe,
                    "notes": notes,
                },
                SUMMARY_BY_SCR_DISTURBANCE_COLUMNS,
            )
        )
    return output


def gamma_changes_action_for_group(
    action_rows: Sequence[Mapping[str, Any]],
    gamma_one_actions: Mapping[tuple[str, float, float], tuple[float, float]],
) -> bool | str:
    """Compare a controller/gamma group against gamma=1.0 actions if possible."""

    if not action_rows:
        return ""
    gamma_values = {_key_float(row.get("gamma")) for row in action_rows}
    if gamma_values == {1.0}:
        return False

    comparable = 0
    changed = False
    for row in action_rows:
        lookup_key = (
            str(row.get("controller_label") or ""),
            _key_float(row.get("SCR")),
            _key_float(row.get("disturbance_mag")),
        )
        base = gamma_one_actions.get(lookup_key)
        if base is None:
            continue
        comparable += 1
        current = (_key_float(row.get("selected_J")), _key_float(row.get("selected_D")))
        if current != base:
            changed = True
    if comparable == 0:
        return ""
    return changed


def controller_gamma_action_change_counts(
    actions: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    """Count SCR/disturbance groups whose selected J,D changes across gamma."""

    grouped: dict[tuple[str, float, float], set[tuple[float, float]]] = defaultdict(set)
    for row in actions:
        grouped[
            (
                str(row.get("controller_label") or ""),
                _key_float(row.get("SCR")),
                _key_float(row.get("disturbance_mag")),
            )
        ].add((_key_float(row.get("selected_J")), _key_float(row.get("selected_D"))))

    counts: dict[str, int] = {label: 0 for label in CONTROLLER_LABEL_ORDER}
    for (controller_label, _, _), actions_for_group in grouped.items():
        if len(actions_for_group) > 1:
            counts[controller_label] = counts.get(controller_label, 0) + 1
    return {key: counts[key] for key in CONTROLLER_LABEL_ORDER if key in counts}


def simulation_id_for_key(key: Sequence[float]) -> str:
    """Return a deterministic simulation id for a unique dynamic action."""

    scr, disturbance, j_value, d_value, segment_duration, sim_time = key
    return (
        "safety_campaign"
        f"__SCR_{_format_id_value(scr)}"
        f"__dmag_{_format_id_value(disturbance)}"
        f"__J_{_format_id_value(j_value)}"
        f"__D_{_format_id_value(d_value)}"
        f"__seg_{_format_id_value(segment_duration)}"
        f"__sim_{_format_id_value(sim_time)}"
    )


def render_key_findings_markdown(
    *,
    actions: Sequence[Mapping[str, Any]],
    unique_rows: Sequence[Mapping[str, Any]],
    summary_by_controller_gamma: Sequence[Mapping[str, Any]],
    summary_by_scr_disturbance: Sequence[Mapping[str, Any]],
    reuse_source_csv: Path | str | None,
) -> str:
    """Render the Step 5A key findings file."""

    del summary_by_controller_gamma
    planned_count = len(actions)
    unique_count = len(unique_rows)
    reused_count = sum(
        1
        for row in unique_rows
        if _as_bool(row.get("can_reuse_existing_closed_loop_sweep_result"))
    )
    new_count = sum(1 for row in unique_rows if _as_bool(row.get("needs_new_simulation")))
    duplicate_count = planned_count - unique_count
    action_change_counts = controller_gamma_action_change_counts(actions)
    any_gamma_changes = any(count > 0 for count in action_change_counts.values())
    deployable_actions = [row for row in actions if not _as_bool(row.get("not_deployable"))]
    oracle_labels = sorted(
        {
            str(row.get("controller_label") or "")
            for row in actions
            if _as_bool(row.get("not_deployable"))
        },
        key=_controller_order,
    )

    lines = [
        "# Safety Campaign Plan Key Findings",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "This is campaign planning only. No MATLAB/Simulink simulations were run, no Simulink model was modified, and no safety-aware closed-loop control has been validated.",
        "",
        "## Answers",
        "",
        f"1. Planned schedule/baseline rows: {planned_count}.",
        f"2. Unique dynamic simulations after deduplication: {unique_count}.",
        f"3. Reusable from `{_path_name(reuse_source_csv)}`: {reused_count}.",
        f"4. New MATLAB/Simulink simulations needed: {new_count}.",
        f"5. Duplicate action rows removed by the unique simulation key: {duplicate_count}.",
        "",
        "## Duplicate Actions by Controller",
        "",
        *_duplicate_action_lines(actions),
        "",
        "## Gamma Action Sensitivity",
        "",
        (
            "Gamma changed selected J,D actions for at least one controller."
            if any_gamma_changes
            else "Gamma did not change selected J,D actions for any included controller."
        ),
        "",
        *_gamma_action_change_lines(actions, action_change_counts),
        "",
        "When gamma does not change J,D or controller behavior, the dynamic performance trace is the same simulation. In those duplicate cases, gamma can change safety classification, violation severity, fallback labels, and conservativeness interpretation, but it cannot by itself create a different closed-loop transient response.",
        "",
        "## Future Campaign Priorities",
        "",
        *_priority_lines(deployable_actions, summary_by_scr_disturbance),
        "",
        "## Oracle Boundary",
        "",
        (
            "Exclude these oracle baselines from deployable-controller claims: "
            + ", ".join(f"`{label}`" for label in oracle_labels)
            + "."
            if oracle_labels
            else "No oracle rows were included."
        ),
        "",
        "Oracle rows are offline upper bounds or performance references. They use per-case knowledge and are not realistic deployable controllers.",
        "",
        "## Cannot Claim Yet",
        "",
        "- Safety-aware closed-loop control has been validated.",
        "- The reduced-order sweep rows are hardware validation.",
        "- The proxy safety limits are grid-code or converter protection limits.",
        "- Oracle baselines are deployable controllers.",
        "- Dynamic performance differs across gamma when the selected action is duplicated.",
    ]
    return "\n".join(lines) + "\n"


def render_campaign_doc_markdown(
    *,
    actions: Sequence[Mapping[str, Any]],
    source_manifest_rows: Sequence[Mapping[str, Any]],
    unique_rows: Sequence[Mapping[str, Any]],
    reuse_source_csv: Path | str | None,
) -> str:
    """Render paper-side documentation for the campaign planning step."""

    planned_count = len(actions)
    unique_count = len(unique_rows)
    reused_count = sum(
        1
        for row in unique_rows
        if _as_bool(row.get("can_reuse_existing_closed_loop_sweep_result"))
    )
    new_count = sum(1 for row in unique_rows if _as_bool(row.get("needs_new_simulation")))
    source_lines = [
        (
            f"- `{row.get('source_path')}`: role={row.get('source_role')}, "
            f"rows_included={row.get('rows_included')}, reason={row.get('reason')}."
        )
        for row in source_manifest_rows
    ]

    lines = [
        "# Safety Campaign Plan",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "## Purpose of Step 5A",
        "",
        "Step 5A plans a minimal closed-loop safety-factor campaign using the offline schedules and baselines generated in Step 4. It identifies which planned actions are distinct dynamic simulations and which gamma/controller rows are duplicates because they share the same operating condition, selected J,D, and segment settings.",
        "",
        "This is campaign planning only. No MATLAB/Simulink simulations were run.",
        "",
        "## Inputs Used",
        "",
        *source_lines,
        "",
        "Planned controller families:",
        "",
        "- `fixed_baseline`: nominal and fixed J,D baselines.",
        "- `safety_schedule`: hard and soft offline safety-factor schedule rows.",
        "- `oracle_upper_bound`: per-case safe oracle upper bound.",
        "- `unconstrained_performance_oracle`: per-case performance oracle that ignores safety during selection.",
        "",
        "Oracle baselines are upper bounds, not deployable controllers.",
        "",
        "## Deduplication Logic",
        "",
        "Each planned action is normalized to a common schema containing source table, controller label/family, SCR, disturbance magnitude, gamma, selected J,D, selected safety status, violation count/severity, fallback metadata, oracle flags, and whether selection ignored safety.",
        "",
        "The unique dynamic simulation key is:",
        "",
        "`SCR, disturbance_mag, selected_J, selected_D, segment_duration, sim_time`",
        "",
        "`gamma` is deliberately excluded from the unique simulation key. Gamma tightens the safety evaluator and can change feasibility, violation severity, fallback labels, and interpretation. It should only be part of the simulation key if it changes the actual J,D action or controller behavior applied to the plant.",
        "",
        "## Gamma Mapping",
        "",
        "`safety_campaign_gamma_mapping.csv` keeps one row per original schedule/baseline action and maps it to a `simulation_id`. This preserves gamma-specific safety classifications even when multiple gamma values reuse one dynamic result.",
        "",
        "## Reuse Logic",
        "",
        f"The planner checks `{_path_name(reuse_source_csv)}` when available. A planned unique simulation is reusable when an exact existing reduced-order closed-loop J,D sweep row matches SCR, disturbance magnitude, J, D, segment duration, and inferred simulation time.",
        "",
        "Reused closed-loop sweep rows are still reduced-order simulation results, not hardware validation.",
        "",
        "## Planning Counts",
        "",
        f"- Planned schedule/baseline rows: {planned_count}.",
        f"- Unique dynamic simulations after deduplication: {unique_count}.",
        f"- Reusable existing reduced-order sweep simulations: {reused_count}.",
        f"- New MATLAB/Simulink simulations needed by this plan: {new_count}.",
        "",
        "## What This Step Can Claim",
        "",
        "- It produced an auditable campaign plan from existing Step 4 schedule and baseline tables.",
        "- It identified duplicate gamma/controller actions that do not require separate dynamic simulations.",
        "- It identified whether planned dynamic actions can be reused from existing reduced-order closed-loop J,D sweep results.",
        "",
        "## What This Step Cannot Claim",
        "",
        "- It does not validate safety-aware closed-loop control.",
        "- It does not run a closed-loop safety-factor campaign.",
        "- It does not modify Simulink, MATLAB scripts, model equations, or existing controller behavior.",
        "- It does not prove formal safety, grid-code compliance, or hardware-safe converter operation.",
        "- It does not make oracle baselines deployable controllers.",
        "",
        "## Limitations",
        "",
        "- The plan depends on Step 4 offline selected actions and existing reduced-order sweep rows.",
        "- If a future controller changes J,D during the trajectory in a way not represented by a fixed selected J,D and segment setting, a new simulation key is required.",
        "- The current proxy safety limits remain study diagnostics, not official protection limits.",
        "- Dynamic performance comparisons across duplicated gamma rows must be interpreted as reused dynamics with different safety classifications, not different transient responses.",
        "",
        "## Recommendation for the Next Step",
        "",
        "Use the generated manifests to perform result analysis first for all reusable simulations. If a later Step 5B introduces controller behavior or segment settings not present in the existing sweep, run only the non-oracle, non-reused unique simulations, prioritizing fallback/no-safe-candidate cases and any controller/gamma combinations where J,D actually changes.",
    ]
    return "\n".join(lines) + "\n"


def read_csv_rows(path: Path | str) -> tuple[list[dict[str, str]], list[str]]:
    """Read a CSV as dictionaries with UTF-8 BOM handling."""

    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV does not exist: {csv_path}")
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV is not a file: {csv_path}")
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")
        return list(reader), list(reader.fieldnames)


def write_csv(
    path: Path | str,
    columns: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    """Write rows to CSV using a stable column order."""

    csv_path = Path(path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _csv_value(row.get(column, "")) for column in columns})


def write_text(path: Path | str, text: str) -> None:
    """Write a UTF-8 text artifact."""

    text_path = Path(path)
    text_path.parent.mkdir(parents=True, exist_ok=True)
    text_path.write_text(text, encoding="utf-8")


def _planned_action(
    *,
    source_table: str,
    source_row_index: int,
    controller_label: str,
    controller_family: str,
    scr: Any,
    disturbance: Any,
    gamma: Any,
    selected_j: Any,
    selected_d: Any,
    selected_overall_safe: Any,
    selected_violation_count: Any,
    selected_total_violation_severity: Any,
    fallback_used: Any,
    fallback_reason: Any,
    is_oracle: bool,
    not_deployable: bool,
    selection_ignored_safety: bool,
    selected_candidate_id: str,
    selected_source_row_id: Any,
    segment_duration: Any,
    sim_time: Any,
    safe_candidate_count: Any = "",
) -> dict[str, Any]:
    source_line = source_row_index + 2
    return {
        "source_table": source_table,
        "source_row_index": source_row_index,
        "source_csv_line_number": source_line,
        "source_row_ref": f"{source_table}:{source_line}",
        "controller_label": controller_label,
        "controller_family": controller_family,
        "SCR": _required_float(scr, "SCR"),
        "disturbance_mag": _required_float(disturbance, "disturbance_mag"),
        "gamma": _required_float(gamma, "gamma"),
        "selected_J": _required_float(selected_j, "selected_J"),
        "selected_D": _required_float(selected_d, "selected_D"),
        "selected_overall_safe": _as_bool(selected_overall_safe),
        "selected_violation_count": _optional_int(
            selected_violation_count,
            default=0,
        ),
        "selected_total_violation_severity": _optional_float(
            selected_total_violation_severity,
            default=0.0,
        ),
        "fallback_used": _as_bool(fallback_used),
        "fallback_reason": str(fallback_reason or ""),
        "is_oracle": bool(is_oracle),
        "not_deployable": bool(not_deployable),
        "selection_ignored_safety": bool(selection_ignored_safety),
        "selected_candidate_id": selected_candidate_id,
        "selected_source_row_id": selected_source_row_id,
        "segment_duration": _required_float(segment_duration, "segment_duration"),
        "sim_time": _required_float(sim_time, "sim_time"),
        "safe_candidate_count": safe_candidate_count,
    }


def _source_manifest_row(
    *,
    source_path: Path,
    role: str,
    row_count: int,
    rows_included: int,
    rows_skipped: int,
    requested_labels: Sequence[str],
    included_labels: Iterable[str],
    columns: Sequence[str],
    compatible: bool,
    reason: str,
    source_table: str | None = None,
) -> dict[str, Any]:
    return _ordered(
        {
            "source_table": source_table if source_table is not None else source_path.name,
            "source_path": _display_path(source_path) if str(source_path) else "",
            "source_role": role,
            "row_count": row_count,
            "rows_included": rows_included,
            "rows_skipped": rows_skipped,
            "controller_labels_requested": "|".join(requested_labels),
            "controller_labels_included": _join_ordered_labels(included_labels),
            "columns": "|".join(columns),
            "compatible": compatible,
            "reason": reason,
        },
        SOURCE_MANIFEST_COLUMNS,
    )


def _infer_segment_duration(row: Mapping[str, Any], encoded_id: str) -> float:
    value = row.get("segment_duration")
    if not _blank(value):
        return _required_float(value, "segment_duration")
    parsed = _parse_encoded_number(encoded_id, "seg")
    if parsed is not None:
        return parsed
    return DEFAULT_SEGMENT_DURATION


def _infer_sim_time(row: Mapping[str, Any], encoded_id: str) -> float:
    for column in ("sim_time", "simulation_time"):
        value = row.get(column)
        if not _blank(value):
            return _required_float(value, column)
    parsed = _parse_encoded_number(encoded_id, "sim")
    if parsed is not None:
        return parsed
    return DEFAULT_SIM_TIME


def _parse_encoded_number(encoded_id: str, field: str) -> float | None:
    if not encoded_id:
        return None
    match = re.search(rf"__{re.escape(field)}_([^_]+)", encoded_id)
    if match is None:
        return None
    token = match.group(1).replace("m", "-").replace("p", ".")
    try:
        return float(token)
    except ValueError:
        return None


def _actions_by_mapping_key(
    actions: Sequence[Mapping[str, Any]],
) -> dict[tuple[Any, ...], Mapping[str, Any]]:
    return {
        (
            row.get("controller_label"),
            _key_float(row.get("SCR")),
            _key_float(row.get("disturbance_mag")),
            _key_float(row.get("gamma")),
            _key_float(row.get("selected_J")),
            _key_float(row.get("selected_D")),
            row.get("source_table"),
            row.get("source_row_ref"),
        ): row
        for row in actions
    }


def _mapping_identity(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("controller_label"),
        _key_float(row.get("SCR")),
        _key_float(row.get("disturbance_mag")),
        _key_float(row.get("gamma")),
        _key_float(row.get("selected_J")),
        _key_float(row.get("selected_D")),
        row.get("source_table"),
        row.get("source_row_ref"),
    )


def _gamma_one_actions(
    actions: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, float, float], tuple[float, float]]:
    output: dict[tuple[str, float, float], tuple[float, float]] = {}
    for row in actions:
        if not _same_float(row.get("gamma"), 1.0):
            continue
        output[
            (
                str(row.get("controller_label") or ""),
                _key_float(row.get("SCR")),
                _key_float(row.get("disturbance_mag")),
            )
        ] = (_key_float(row.get("selected_J")), _key_float(row.get("selected_D")))
    return output


def _safe_candidate_count_is_zero(row: Mapping[str, Any]) -> bool:
    value = row.get("safe_candidate_count")
    if _blank(value):
        return False
    try:
        return int(float(value)) == 0
    except (TypeError, ValueError):
        return False


def _scenario_notes(
    *,
    fallback_or_no_safe: bool,
    unsafe_count: int,
    oracle_count: int,
    new_count: int,
) -> str:
    notes = []
    if fallback_or_no_safe:
        notes.append("fallback or no-safe-candidate diagnostic present")
    if unsafe_count:
        notes.append(f"{unsafe_count} planned rows selected unsafe actions")
    if oracle_count:
        notes.append(f"{oracle_count} oracle rows are non-deployable")
    if new_count:
        notes.append(f"{new_count} unique simulations need new runs")
    if not notes:
        notes.append("all unique simulations matched existing reduced-order sweep rows")
    return "; ".join(notes)


def _duplicate_action_lines(actions: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = []
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in actions:
        grouped[str(row.get("controller_label") or "")].append(row)
    change_counts = controller_gamma_action_change_counts(actions)
    for label in sorted(grouped, key=_controller_order):
        rows = grouped[label]
        unique_keys = {build_unique_simulation_key(row) for row in rows}
        duplicate_rows = len(rows) - len(unique_keys)
        change_count = change_counts.get(label, 0)
        if change_count:
            change_text = f"{change_count} SCR/disturbance groups changed J,D across gamma"
        else:
            change_text = "no SCR/disturbance groups changed J,D across gamma"
        lines.append(
            f"- `{label}`: {len(rows)} planned rows, {len(unique_keys)} unique simulations, {duplicate_rows} duplicate rows; {change_text}."
        )
    return lines or ["- No planned actions were available."]


def _gamma_action_change_lines(
    actions: Sequence[Mapping[str, Any]],
    change_counts: Mapping[str, int],
) -> list[str]:
    scenario_counts = _scenario_counts_by_controller(actions)
    output = []
    for label in sorted(scenario_counts, key=_controller_order):
        changed = change_counts.get(label, 0)
        total = scenario_counts[label]
        output.append(
            f"- `{label}`: {changed}/{total} SCR/disturbance groups changed selected J,D across gamma."
        )
    return output or ["- No gamma action sensitivity could be assessed."]


def _priority_lines(
    deployable_actions: Sequence[Mapping[str, Any]],
    summary_by_scr_disturbance: Sequence[Mapping[str, Any]],
) -> list[str]:
    fallback_groups = [
        row
        for row in summary_by_scr_disturbance
        if _as_bool(row.get("any_no_safe_candidate_or_fallback"))
    ]
    new_groups = [
        row
        for row in summary_by_scr_disturbance
        if int(_required_float(row.get("new_simulation_count"), "new count")) > 0
    ]
    unsafe_by_group: dict[tuple[float, float], int] = defaultdict(int)
    for row in deployable_actions:
        if not _as_bool(row.get("selected_overall_safe")):
            unsafe_by_group[
                (
                    _key_float(row.get("SCR")),
                    _key_float(row.get("disturbance_mag")),
                )
            ] += 1

    lines = []
    if new_groups:
        lines.append(
            "Prioritize non-oracle groups that both need new simulation and have fallback/no-safe diagnostics."
        )
    else:
        lines.append(
            "No new MATLAB/Simulink runs are required by this reuse plan; analyze the reusable reduced-order sweep rows first."
        )
    if fallback_groups:
        top_groups = sorted(
            fallback_groups,
            key=lambda row: (
                -unsafe_by_group.get(
                    (
                        _key_float(row.get("SCR")),
                        _key_float(row.get("disturbance_mag")),
                    ),
                    0,
                ),
                _sort_value(row.get("SCR")),
                _sort_value(row.get("disturbance_mag")),
            ),
        )[:5]
        lines.append(
            "For future closed-loop campaign design, focus on fallback/no-safe groups:"
        )
        for row in top_groups:
            key = (
                _key_float(row.get("SCR")),
                _key_float(row.get("disturbance_mag")),
            )
            lines.append(
                f"- SCR={_format_number(key[0])}, disturbance_mag={_format_number(key[1])}, deployable unsafe rows={unsafe_by_group.get(key, 0)}."
            )
    else:
        lines.append("No fallback/no-safe groups were present in deployable actions.")
    return lines


def _scenario_counts_by_controller(
    actions: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    grouped: dict[str, set[tuple[float, float]]] = defaultdict(set)
    for row in actions:
        grouped[str(row.get("controller_label") or "")].add(
            (_key_float(row.get("SCR")), _key_float(row.get("disturbance_mag")))
        )
    return {label: len(values) for label, values in grouped.items()}


def _join_ordered_labels(values: Iterable[Any]) -> str:
    labels = {str(value) for value in values if not _blank(value)}
    return "|".join(sorted(labels, key=_controller_order))


def _join_numbers(values: Iterable[Any]) -> str:
    parsed = sorted({_key_float(value) for value in values}, key=float)
    return "|".join(_format_number(value) for value in parsed)


def _controller_order(value: Any) -> tuple[int, str]:
    label = str(value or "")
    try:
        return (CONTROLLER_LABEL_ORDER.index(label), label)
    except ValueError:
        return (len(CONTROLLER_LABEL_ORDER), label)


def _path_name(path: Path | str | None) -> str:
    if path is None:
        return ""
    return Path(path).name


def _required_float(value: Any, name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric; got {value!r}.") from exc
    if math.isnan(parsed):
        raise ValueError(f"{name} must not be NaN.")
    return parsed


def _optional_float(value: Any, *, default: float) -> float:
    if _blank(value):
        return default
    return _required_float(value, "optional float")


def _optional_int(value: Any, *, default: int) -> int:
    if _blank(value):
        return default
    return int(_required_float(value, "optional integer"))


def _numeric_values(rows: Sequence[Mapping[str, Any]], column: str) -> list[float]:
    output = []
    for row in rows:
        value = row.get(column)
        if _blank(value):
            continue
        output.append(_required_float(value, column))
    return output


def _mean(values: Sequence[float]) -> float:
    if not values:
        return math.nan
    if any(math.isinf(value) for value in values):
        return math.inf
    return sum(values) / len(values)


def _ratio(values: Iterable[bool]) -> float:
    parsed = list(values)
    if not parsed:
        return math.nan
    return sum(1 for value in parsed if value) / len(parsed)


def _key_float(value: Any) -> float:
    return round(_required_float(value, "simulation key value"), 12)


def _same_float(left: Any, right: Any, *, tol: float = 1.0e-9) -> bool:
    try:
        return abs(float(left) - float(right)) <= tol
    except (TypeError, ValueError):
        return False


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _blank(value: Any) -> bool:
    return value is None or str(value).strip() == ""


def _sort_value(value: Any) -> tuple[int, float | str]:
    if _blank(value):
        return (1, "")
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return (1, str(value))
    if math.isnan(parsed):
        return (1, "")
    return (0, parsed)


def _sort_tuple(values: Sequence[Any]) -> tuple[Any, ...]:
    return tuple(_sort_value(value) for value in values)


def _ordered(row: Mapping[str, Any], columns: Sequence[str]) -> dict[str, Any]:
    return {column: row.get(column, "") for column in columns}


def _display_path(path: Path | str) -> str:
    path_obj = Path(path)
    if not str(path_obj):
        return ""
    try:
        return path_obj.resolve().relative_to(REPO_DIR.resolve()).as_posix()
    except ValueError:
        return path_obj.as_posix()


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
    return value


def _format_number(value: Any) -> str:
    if _blank(value):
        return ""
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(parsed):
        return "nan"
    if math.isinf(parsed):
        return "inf" if parsed > 0 else "-inf"
    return f"{parsed:g}"


def _format_id_value(value: Any) -> str:
    parsed = _required_float(value, "id value")
    formatted = f"{parsed:.4f}"
    return formatted.replace("-", "m").replace(".", "p")


__all__ = [
    "BASELINE_CONTROLLER_LABELS",
    "CONTROLLER_FAMILY_BY_LABEL",
    "DEFAULT_BASELINE_TABLE_CSV",
    "DEFAULT_CAMPAIGN_DOC_MD",
    "DEFAULT_GAMMA_MAPPING_CSV",
    "DEFAULT_KEY_FINDINGS_MD",
    "DEFAULT_REUSE_MANIFEST_CSV",
    "DEFAULT_REUSE_SOURCE_CSV",
    "DEFAULT_SCHEDULES_CSV",
    "DEFAULT_SOURCE_MANIFEST_CSV",
    "DEFAULT_SUMMARY_BY_CONTROLLER_GAMMA_CSV",
    "DEFAULT_SUMMARY_BY_SCR_DISTURBANCE_CSV",
    "DEFAULT_UNIQUE_SIMULATION_MANIFEST_CSV",
    "GAMMA_MAPPING_COLUMNS",
    "REUSE_MANIFEST_COLUMNS",
    "SCHEDULE_CONTROLLER_LABELS",
    "SOURCE_MANIFEST_COLUMNS",
    "SUMMARY_BY_CONTROLLER_GAMMA_COLUMNS",
    "SUMMARY_BY_SCR_DISTURBANCE_COLUMNS",
    "SafetyCampaignPlanConfig",
    "SafetyCampaignPlanResult",
    "UNIQUE_SIMULATION_COLUMNS",
    "build_gamma_mapping",
    "build_reuse_manifest",
    "build_unique_simulation_key",
    "build_unique_simulation_manifest",
    "controller_gamma_action_change_counts",
    "gamma_changes_action_for_group",
    "load_planned_actions",
    "load_reuse_source_rows",
    "mark_reusable_simulations",
    "normalize_baseline_action",
    "normalize_reuse_source_row",
    "normalize_schedule_action",
    "render_campaign_doc_markdown",
    "render_key_findings_markdown",
    "run_safety_campaign_plan",
    "simulation_id_for_key",
    "summarize_by_controller_gamma",
    "summarize_by_scr_disturbance",
]
