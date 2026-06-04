"""Step 16E closed-loop policy refinement and objective sensitivity helpers.

This module stays in the Python orchestration layer. It converts closed-loop
fixed-sweep oracle rows into a policy-compatible gain schedule, re-scores the
existing closed-loop sweep under alternate objective weights, and defines the
focused D-boundary grid. It does not run MATLAB unless the caller uses the
D-boundary runner without dry-run.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .api import compute_xg_from_scr
from .closed_loop_diagnostics import (
    DEFAULT_BASELINE_D,
    DEFAULT_BASELINE_J,
    DEFAULT_JD_SWEEP_BEST_CSV,
    DEFAULT_JD_SWEEP_SUMMARY_CSV,
    ClosedLoopJDSweepCase,
    ClosedLoopJDSweepConfig,
    baseline_near_optimal_flag,
    generate_jd_sweep_cases,
    parse_optional_float,
    plan_closed_loop_jd_sweep,
    run_closed_loop_jd_sweep,
)
from .objectives import DEFAULT_NAN_PENALTY, FREQUENCY_REFERENCE_HZ, min_max_normalize
from .policy import REQUIRED_BEST_PARAM_COLUMNS


PROJECT_DIR = Path(__file__).resolve().parents[1]

DEFAULT_CLOSED_LOOP_GAIN_SCHEDULE_CSV = (
    PROJECT_DIR / "results" / "summary" / "closed_loop_gain_schedule_best_params.csv"
)
DEFAULT_OBJECTIVE_SENSITIVITY_CSV = (
    PROJECT_DIR / "results" / "summary" / "closed_loop_objective_sensitivity.csv"
)
DEFAULT_POLICY_REFINEMENT_FINDINGS_MD = (
    PROJECT_DIR / "results" / "summary" / "closed_loop_policy_refinement_key_findings.md"
)
DEFAULT_POLICY_TRANSFER_DIAGNOSTICS_CSV = (
    PROJECT_DIR / "results" / "summary" / "policy_transfer_diagnostics.csv"
)

DEFAULT_D_BOUNDARY_RAW_DIR = PROJECT_DIR / "results" / "raw" / "d_boundary_check"
DEFAULT_D_BOUNDARY_SUMMARY_CSV = (
    PROJECT_DIR / "results" / "summary" / "d_boundary_check_summary.csv"
)
DEFAULT_D_BOUNDARY_BEST_CSV = (
    PROJECT_DIR / "results" / "summary" / "d_boundary_check_best_params.csv"
)

DEFAULT_D_BOUNDARY_SCR_LIST = (2.0, 5.0, 10.0)
DEFAULT_D_BOUNDARY_DISTURBANCE_MAG_LIST = (0.05, 0.10)
DEFAULT_D_BOUNDARY_J_LIST = (0.10, 0.20)
DEFAULT_D_BOUNDARY_D_LIST = (4.0, 6.0, 8.0)
DEFAULT_D_BOUNDARY_SEGMENT_DURATION = 0.5
DEFAULT_D_BOUNDARY_SIM_TIME = 5.0

CLOSED_LOOP_GAIN_SCHEDULE_COLUMNS = (
    *REQUIRED_BEST_PARAM_COLUMNS,
    "source",
)

OBJECTIVE_SENSITIVITY_COLUMNS = (
    "weight_preset",
    "SCR",
    "disturbance_mag",
    "best_J",
    "best_D",
    "best_score",
    "baseline_score",
    "baseline_regret",
    "baseline_near_optimal_flag",
    "best_params_changed_from_current",
    "notes",
)

OBJECTIVE_COMPONENT_COLUMNS = (
    "rocof_abs_max",
    "nadir_deviation",
    "settling_time_freq",
    "max_voltage_dev",
    "J",
    "D",
)


@dataclass(frozen=True)
class ObjectiveWeightPreset:
    """Named objective weights for offline re-scoring."""

    name: str
    rocof: float
    nadir: float
    settling: float
    voltage: float
    J: float
    D: float

    def as_component_weights(self) -> Dict[str, float]:
        return {
            "rocof_abs_max": self.rocof,
            "nadir_deviation": self.nadir,
            "settling_time_freq": self.settling,
            "max_voltage_dev": self.voltage,
            "J": self.J,
            "D": self.D,
        }


OBJECTIVE_WEIGHT_PRESETS = (
    ObjectiveWeightPreset("current", 0.30, 0.25, 0.20, 0.15, 0.05, 0.05),
    ObjectiveWeightPreset("no_effort", 0.35, 0.30, 0.20, 0.15, 0.00, 0.00),
    ObjectiveWeightPreset("balanced_effort", 0.25, 0.25, 0.15, 0.15, 0.10, 0.10),
    ObjectiveWeightPreset("high_effort", 0.20, 0.20, 0.15, 0.15, 0.15, 0.15),
    ObjectiveWeightPreset("d_effort_high", 0.25, 0.25, 0.15, 0.15, 0.05, 0.15),
)


@dataclass(frozen=True)
class ObjectiveSensitivityResult:
    """Rows plus compact counts used by scripts and reports."""

    rows: List[Dict[str, Any]]
    preset_counts: Dict[str, Dict[str, int]]


def convert_closed_loop_best_to_gain_schedule(
    *,
    input_csv: Path | str = DEFAULT_JD_SWEEP_BEST_CSV,
    output_csv: Path | str = DEFAULT_CLOSED_LOOP_GAIN_SCHEDULE_CSV,
    source: str = "closed_loop_jd_sweep",
) -> List[Dict[str, Any]]:
    """Convert Step 16D closed-loop best rows to GainScheduledVSMPolicy CSV."""
    rows, _ = read_csv_rows(input_csv)
    converted = closed_loop_best_rows_to_gain_schedule(rows, source=source)
    write_closed_loop_gain_schedule_csv(output_csv, converted)
    return converted


def closed_loop_best_rows_to_gain_schedule(
    rows: Sequence[Mapping[str, Any]],
    *,
    source: str = "closed_loop_jd_sweep",
) -> List[Dict[str, Any]]:
    output_rows: List[Dict[str, Any]] = []
    for index, row in enumerate(rows, start=2):
        scr = _required_float(row.get("SCR"), "SCR", index)
        disturbance_mag = _required_float(
            row.get("disturbance_mag"),
            "disturbance_mag",
            index,
        )
        best_j = _required_float(row.get("best_J"), "best_J", index)
        best_d = _required_float(row.get("best_D"), "best_D", index)
        best_score = _required_float(
            _first_present(row, ("best_score", "score")),
            "best_score",
            index,
        )
        if scr <= 0.0:
            raise ValueError(f"Row {index} SCR must be > 0.")
        if disturbance_mag < 0.0:
            raise ValueError(f"Row {index} disturbance_mag must be >= 0.")
        output_rows.append(
            _ordered_gain_schedule_row(
                {
                    "SCR": scr,
                    "disturbance_mag": disturbance_mag,
                    "best_J": best_j,
                    "best_D": best_d,
                    "best_Xg": compute_xg_from_scr(scr),
                    "score": best_score,
                    "source": source,
                }
            )
        )
    if not output_rows:
        raise ValueError("Closed-loop best-params CSV has no data rows.")
    return output_rows


def write_closed_loop_gain_schedule_csv(
    path: Path | str,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    _write_csv(Path(path), CLOSED_LOOP_GAIN_SCHEDULE_COLUMNS, rows)


def run_objective_sensitivity_analysis(
    *,
    input_csv: Path | str = DEFAULT_JD_SWEEP_SUMMARY_CSV,
    output_csv: Path | str = DEFAULT_OBJECTIVE_SENSITIVITY_CSV,
    findings_md: Path | str | None = DEFAULT_POLICY_REFINEMENT_FINDINGS_MD,
    transfer_diagnostics_csv: Path | str = DEFAULT_POLICY_TRANSFER_DIAGNOSTICS_CSV,
    presets: Sequence[ObjectiveWeightPreset] = OBJECTIVE_WEIGHT_PRESETS,
    baseline_J: float = DEFAULT_BASELINE_J,
    baseline_D: float = DEFAULT_BASELINE_D,
    nan_penalty: float = DEFAULT_NAN_PENALTY,
) -> ObjectiveSensitivityResult:
    """Read closed-loop fixed-sweep rows, re-score them, and write outputs."""
    rows, _ = read_csv_rows(input_csv)
    result = compute_objective_sensitivity(
        rows,
        presets=presets,
        baseline_J=baseline_J,
        baseline_D=baseline_D,
        nan_penalty=nan_penalty,
    )
    write_objective_sensitivity_csv(output_csv, result.rows)
    if findings_md is not None:
        transfer_rows = _read_optional_csv_rows(transfer_diagnostics_csv)
        markdown = render_policy_refinement_findings(
            sensitivity_rows=result.rows,
            transfer_rows=transfer_rows,
        )
        findings_path = Path(findings_md)
        findings_path.parent.mkdir(parents=True, exist_ok=True)
        findings_path.write_text(markdown, encoding="utf-8")
    return result


def compute_objective_sensitivity(
    rows: Sequence[Mapping[str, Any]],
    *,
    presets: Sequence[ObjectiveWeightPreset] = OBJECTIVE_WEIGHT_PRESETS,
    baseline_J: float = DEFAULT_BASELINE_J,
    baseline_D: float = DEFAULT_BASELINE_D,
    nan_penalty: float = DEFAULT_NAN_PENALTY,
) -> ObjectiveSensitivityResult:
    """Re-score successful fixed J,D rows under multiple weight presets.

    Normalization is done within each ``SCR``/``disturbance_mag`` group for
    every preset. Lower score is better.
    """
    if not presets:
        raise ValueError("At least one objective weight preset is required.")
    for preset in presets:
        _validate_weight_preset(preset)

    grouped_indices: Dict[Tuple[float, float], List[int]] = {}
    row_list = [dict(row) for row in rows]
    for index, row in enumerate(row_list):
        if _status(row) != "success":
            continue
        key = _scr_disturbance_key(row)
        if key is not None:
            grouped_indices.setdefault(key, []).append(index)
    if not grouped_indices:
        raise ValueError("No successful closed-loop sweep rows were available.")

    selections_by_preset: Dict[str, Dict[Tuple[float, float], Dict[str, Any]]] = {}
    for preset in presets:
        selections_by_preset[preset.name] = _select_best_by_preset(
            row_list=row_list,
            grouped_indices=grouped_indices,
            preset=preset,
            baseline_J=baseline_J,
            baseline_D=baseline_D,
            nan_penalty=nan_penalty,
        )

    current_name = presets[0].name
    current_selection = selections_by_preset.get("current") or selections_by_preset[
        current_name
    ]

    output_rows: List[Dict[str, Any]] = []
    for preset in presets:
        selected_by_group = selections_by_preset[preset.name]
        for group_key in sorted(selected_by_group):
            row = dict(selected_by_group[group_key])
            reference = current_selection.get(group_key)
            changed = False
            if reference is not None:
                changed = not _same_params(
                    row.get("best_J"),
                    row.get("best_D"),
                    reference.get("best_J"),
                    reference.get("best_D"),
                )
            row["best_params_changed_from_current"] = changed
            row["notes"] = _sensitivity_notes(
                preset_name=preset.name,
                changed=changed,
                baseline_score=row.get("baseline_score"),
                baseline_near=row.get("baseline_near_optimal_flag"),
            )
            output_rows.append(_ordered_objective_sensitivity_row(row))

    return ObjectiveSensitivityResult(
        rows=output_rows,
        preset_counts=_objective_sensitivity_counts(output_rows),
    )


def write_objective_sensitivity_csv(
    path: Path | str,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    _write_csv(Path(path), OBJECTIVE_SENSITIVITY_COLUMNS, rows)


def generate_d_boundary_cases(
    *,
    SCR_list: Sequence[float] = DEFAULT_D_BOUNDARY_SCR_LIST,
    disturbance_mag_list: Sequence[float] = DEFAULT_D_BOUNDARY_DISTURBANCE_MAG_LIST,
    J_list: Sequence[float] = DEFAULT_D_BOUNDARY_J_LIST,
    D_list: Sequence[float] = DEFAULT_D_BOUNDARY_D_LIST,
    segment_duration: float = DEFAULT_D_BOUNDARY_SEGMENT_DURATION,
    sim_time: float = DEFAULT_D_BOUNDARY_SIM_TIME,
    disturbance_time: float = 1.0,
    max_step: float | None = 0.01,
) -> List[ClosedLoopJDSweepCase]:
    """Generate the focused 36-case D-boundary grid by default."""
    return generate_jd_sweep_cases(
        SCR_list=SCR_list,
        disturbance_mag_list=disturbance_mag_list,
        J_list=J_list,
        D_list=D_list,
        segment_duration=segment_duration,
        disturbance_time=disturbance_time,
        sim_time=sim_time,
        max_step=max_step,
    )


def d_boundary_config(
    *,
    SCR_list: Sequence[float] = DEFAULT_D_BOUNDARY_SCR_LIST,
    disturbance_mag_list: Sequence[float] = DEFAULT_D_BOUNDARY_DISTURBANCE_MAG_LIST,
    J_list: Sequence[float] = DEFAULT_D_BOUNDARY_J_LIST,
    D_list: Sequence[float] = DEFAULT_D_BOUNDARY_D_LIST,
    segment_duration: float = DEFAULT_D_BOUNDARY_SEGMENT_DURATION,
    sim_time: float = DEFAULT_D_BOUNDARY_SIM_TIME,
    disturbance_time: float = 1.0,
    max_step: float | None = 0.01,
    summary_csv: Path | str = DEFAULT_D_BOUNDARY_SUMMARY_CSV,
    best_csv: Path | str = DEFAULT_D_BOUNDARY_BEST_CSV,
    raw_dir: Path | str = DEFAULT_D_BOUNDARY_RAW_DIR,
    limit: int | None = None,
    resume: bool = False,
    dry_run: bool = False,
    project_dir: Path | str = PROJECT_DIR,
) -> ClosedLoopJDSweepConfig:
    """Build a closed-loop J,D sweep config for the focused D-boundary check."""
    return ClosedLoopJDSweepConfig(
        SCR_list=SCR_list,
        disturbance_mag_list=disturbance_mag_list,
        J_list=J_list,
        D_list=D_list,
        segment_duration=segment_duration,
        disturbance_time=disturbance_time,
        sim_time=sim_time,
        max_step=max_step,
        summary_csv=summary_csv,
        best_csv=best_csv,
        raw_dir=raw_dir,
        limit=limit,
        resume=resume,
        dry_run=dry_run,
        project_dir=project_dir,
    )


def plan_d_boundary_check(config: ClosedLoopJDSweepConfig) -> Dict[str, Any]:
    return plan_closed_loop_jd_sweep(config)


def run_d_boundary_check(
    config: ClosedLoopJDSweepConfig,
    **kwargs: Any,
) -> Dict[str, Any]:
    return run_closed_loop_jd_sweep(config, **kwargs)


def render_policy_refinement_findings(
    *,
    sensitivity_rows: Sequence[Mapping[str, Any]],
    transfer_rows: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Render Step 16E interpretation with counts from available CSVs."""
    transfer_failed = _count_rows_with_value(
        transfer_rows,
        "conclusion_label",
        "one_shot_policy_transfer_failed",
    )
    transfer_cases = len(transfer_rows)
    same_best = _count_truthy(transfer_rows, "same_best_params")

    current_rows = [
        row for row in sensitivity_rows if str(row.get("weight_preset")) == "current"
    ]
    current_d4 = sum(1 for row in current_rows if _float_matches(row.get("best_D"), 4.0))
    cases = len(current_rows)

    near_by_preset: Dict[str, int] = {}
    d4_by_preset: Dict[str, int] = {}
    for row in sensitivity_rows:
        preset = str(row.get("weight_preset", ""))
        if _truthy(row.get("baseline_near_optimal_flag")):
            near_by_preset[preset] = near_by_preset.get(preset, 0) + 1
        if _float_matches(row.get("best_D"), 4.0):
            d4_by_preset[preset] = d4_by_preset.get(preset, 0) + 1

    lines = [
        "# Closed-Loop Policy Refinement Key Findings",
        "",
        "- One-shot-derived gain scheduling failed to transfer to closed-loop.",
    ]
    if transfer_cases:
        lines.append(
            f"  Evidence: one-shot and closed-loop best params match in {same_best}/{transfer_cases} cases; "
            f"one_shot_policy_transfer_failed appears in {transfer_failed}/{transfer_cases} cases."
        )
    lines.extend(
        [
            "- Closed-loop-derived scheduling is the appropriate next comparison because it uses the same segmented closed-loop evaluation surface as the campaign.",
            f"- Under the current performance-heavy objective, D=4 is selected in {current_d4}/{cases} scenarios.",
            "- Objective sensitivity changes the interpretation: when J/D effort penalties are increased, the fixed baseline becomes near-optimal in more scenarios.",
        ]
    )
    for preset in ("balanced_effort", "high_effort", "d_effort_high"):
        if preset in near_by_preset or preset in d4_by_preset:
            lines.append(
                f"  {preset}: baseline near-optimal in {near_by_preset.get(preset, 0)}/{cases} cases; "
                f"D=4 selected in {d4_by_preset.get(preset, 0)}/{cases} cases."
            )
    lines.extend(
        [
            "- Therefore any improvement claim must state the objective weights and control-effort assumptions. Without that, the claim is underspecified.",
            "",
            "Next real-world test: run the closed-loop-derived gain-scheduled campaign and compare it against the fixed baseline using the same objective definition.",
            "",
        ]
    )
    return "\n".join(lines)


def read_csv_rows(path: Path | str) -> Tuple[List[Dict[str, str]], List[str]]:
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


def _select_best_by_preset(
    *,
    row_list: Sequence[Mapping[str, Any]],
    grouped_indices: Mapping[Tuple[float, float], Sequence[int]],
    preset: ObjectiveWeightPreset,
    baseline_J: float,
    baseline_D: float,
    nan_penalty: float,
) -> Dict[Tuple[float, float], Dict[str, Any]]:
    selected: Dict[Tuple[float, float], Dict[str, Any]] = {}
    weights = preset.as_component_weights()
    for group_key, indices in grouped_indices.items():
        scores = _score_group(row_list, indices, weights, nan_penalty=nan_penalty)
        best_index = min(
            indices,
            key=lambda index: (
                scores[index],
                float(parse_optional_float(row_list[index].get("J")) or math.inf),
                float(parse_optional_float(row_list[index].get("D")) or math.inf),
                index,
            ),
        )
        best_row = row_list[best_index]
        best_score = scores[best_index]
        baseline_index = _find_baseline_index(
            row_list,
            indices,
            baseline_J=baseline_J,
            baseline_D=baseline_D,
        )
        baseline_score = None if baseline_index is None else scores[baseline_index]
        regret = (
            None
            if baseline_score is None
            else float(baseline_score - best_score)
        )
        selected[group_key] = {
            "weight_preset": preset.name,
            "SCR": group_key[0],
            "disturbance_mag": group_key[1],
            "best_J": _csv_float(best_row.get("J")),
            "best_D": _csv_float(best_row.get("D")),
            "best_score": _csv_float(best_score),
            "baseline_score": _csv_float(baseline_score),
            "baseline_regret": _csv_float(regret),
            "baseline_near_optimal_flag": baseline_near_optimal_flag(
                best_score=best_score,
                baseline_score=baseline_score,
            ),
        }
    return selected


def _score_group(
    row_list: Sequence[Mapping[str, Any]],
    indices: Sequence[int],
    weights: Mapping[str, float],
    *,
    nan_penalty: float,
) -> Dict[int, float]:
    values_by_component: Dict[str, List[Optional[float]]] = {
        component: [] for component in OBJECTIVE_COMPONENT_COLUMNS
    }
    for index in indices:
        values = _objective_values(row_list[index])
        for component in OBJECTIVE_COMPONENT_COLUMNS:
            values_by_component[component].append(values[component])

    normalized_by_component = {
        component: min_max_normalize(values, nan_penalty=nan_penalty)
        for component, values in values_by_component.items()
    }
    scores: Dict[int, float] = {}
    for position, index in enumerate(indices):
        score = 0.0
        for component in OBJECTIVE_COMPONENT_COLUMNS:
            score += float(weights[component]) * normalized_by_component[component][position]
        scores[index] = float(score)
    return scores


def _objective_values(row: Mapping[str, Any]) -> Dict[str, Optional[float]]:
    nadir_deviation = parse_optional_float(row.get("nadir_deviation"))
    if nadir_deviation is None:
        nadir = parse_optional_float(row.get("nadir"))
        nadir_deviation = None if nadir is None else abs(FREQUENCY_REFERENCE_HZ - nadir)
    return {
        "rocof_abs_max": parse_optional_float(row.get("rocof_abs_max")),
        "nadir_deviation": nadir_deviation,
        "settling_time_freq": parse_optional_float(row.get("settling_time_freq")),
        "max_voltage_dev": parse_optional_float(row.get("max_voltage_dev")),
        "J": parse_optional_float(row.get("J")),
        "D": parse_optional_float(row.get("D")),
    }


def _find_baseline_index(
    row_list: Sequence[Mapping[str, Any]],
    indices: Sequence[int],
    *,
    baseline_J: float,
    baseline_D: float,
    tolerance: float = 1e-9,
) -> int | None:
    for index in indices:
        row = row_list[index]
        j_value = parse_optional_float(row.get("J"))
        d_value = parse_optional_float(row.get("D"))
        if j_value is None or d_value is None:
            continue
        if math.isclose(j_value, baseline_J, rel_tol=0.0, abs_tol=tolerance) and math.isclose(
            d_value,
            baseline_D,
            rel_tol=0.0,
            abs_tol=tolerance,
        ):
            return index
    return None


def _objective_sensitivity_counts(
    rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Dict[str, int]]:
    counts: Dict[str, Dict[str, int]] = {}
    for row in rows:
        preset = str(row.get("weight_preset", ""))
        if preset not in counts:
            counts[preset] = {"rows": 0, "baseline_near_optimal": 0, "changed": 0}
        counts[preset]["rows"] += 1
        if _truthy(row.get("baseline_near_optimal_flag")):
            counts[preset]["baseline_near_optimal"] += 1
        if _truthy(row.get("best_params_changed_from_current")):
            counts[preset]["changed"] += 1
    return counts


def _sensitivity_notes(
    *,
    preset_name: str,
    changed: bool,
    baseline_score: Any,
    baseline_near: Any,
) -> str:
    notes: List[str] = []
    if preset_name == "current":
        notes.append("reference current objective")
    elif changed:
        notes.append("best params changed vs current objective")
    else:
        notes.append("same best params as current objective")
    if parse_optional_float(baseline_score) is None:
        notes.append("baseline row J=0.1,D=2.0 not found")
    elif _truthy(baseline_near):
        notes.append("baseline near optimal under this preset")
    return "; ".join(notes)


def _scr_disturbance_key(row: Mapping[str, Any]) -> Tuple[float, float] | None:
    scr = parse_optional_float(row.get("SCR"))
    dmag = parse_optional_float(row.get("disturbance_mag"))
    if scr is None or dmag is None:
        return None
    return (round(scr, 12), round(dmag, 12))


def _same_params(
    left_j: Any,
    left_d: Any,
    right_j: Any,
    right_d: Any,
    *,
    tolerance: float = 1e-9,
) -> bool:
    lj = parse_optional_float(left_j)
    ld = parse_optional_float(left_d)
    rj = parse_optional_float(right_j)
    rd = parse_optional_float(right_d)
    if None in (lj, ld, rj, rd):
        return False
    return math.isclose(lj, rj, rel_tol=0.0, abs_tol=tolerance) and math.isclose(
        ld,
        rd,
        rel_tol=0.0,
        abs_tol=tolerance,
    )


def _status(row: Mapping[str, Any]) -> str:
    return str(row.get("status", "")).strip().lower()


def _required_float(value: Any, column: str, row_number: int) -> float:
    parsed = parse_optional_float(value)
    if parsed is None:
        raise ValueError(f"Row {row_number} column {column} must be finite numeric.")
    return parsed


def _validate_weight_preset(preset: ObjectiveWeightPreset) -> None:
    if not str(preset.name).strip():
        raise ValueError("Objective weight preset name must not be empty.")
    for component, value in preset.as_component_weights().items():
        number = float(value)
        if not math.isfinite(number) or number < 0.0:
            raise ValueError(f"Weight {preset.name}.{component} must be finite and >= 0.")


def _ordered_gain_schedule_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    return {column: row.get(column, "") for column in CLOSED_LOOP_GAIN_SCHEDULE_COLUMNS}


def _ordered_objective_sensitivity_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    return {column: row.get(column, "") for column in OBJECTIVE_SENSITIVITY_COLUMNS}


def _write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in fieldnames})


def _read_optional_csv_rows(path: Path | str) -> List[Dict[str, str]]:
    csv_path = Path(path)
    if not csv_path.exists() or not csv_path.is_file():
        return []
    rows, _ = read_csv_rows(csv_path)
    return rows


def _first_present(row: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return value
    return None


def _csv_float(value: Any) -> Any:
    parsed = parse_optional_float(value)
    return "" if parsed is None else parsed


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _count_truthy(rows: Sequence[Mapping[str, Any]], column: str) -> int:
    return sum(1 for row in rows if _truthy(row.get(column)))


def _count_rows_with_value(
    rows: Sequence[Mapping[str, Any]],
    column: str,
    value: str,
) -> int:
    return sum(1 for row in rows if str(row.get(column, "")).strip() == value)


def _float_matches(value: Any, target: float, tolerance: float = 1e-9) -> bool:
    parsed = parse_optional_float(value)
    return parsed is not None and math.isclose(
        parsed,
        float(target),
        rel_tol=0.0,
        abs_tol=tolerance,
    )


__all__ = [
    "CLOSED_LOOP_GAIN_SCHEDULE_COLUMNS",
    "DEFAULT_CLOSED_LOOP_GAIN_SCHEDULE_CSV",
    "DEFAULT_D_BOUNDARY_BEST_CSV",
    "DEFAULT_D_BOUNDARY_D_LIST",
    "DEFAULT_D_BOUNDARY_DISTURBANCE_MAG_LIST",
    "DEFAULT_D_BOUNDARY_J_LIST",
    "DEFAULT_D_BOUNDARY_RAW_DIR",
    "DEFAULT_D_BOUNDARY_SCR_LIST",
    "DEFAULT_D_BOUNDARY_SEGMENT_DURATION",
    "DEFAULT_D_BOUNDARY_SIM_TIME",
    "DEFAULT_OBJECTIVE_SENSITIVITY_CSV",
    "DEFAULT_POLICY_REFINEMENT_FINDINGS_MD",
    "OBJECTIVE_SENSITIVITY_COLUMNS",
    "OBJECTIVE_WEIGHT_PRESETS",
    "ObjectiveSensitivityResult",
    "ObjectiveWeightPreset",
    "closed_loop_best_rows_to_gain_schedule",
    "compute_objective_sensitivity",
    "convert_closed_loop_best_to_gain_schedule",
    "d_boundary_config",
    "generate_d_boundary_cases",
    "plan_d_boundary_check",
    "read_csv_rows",
    "render_policy_refinement_findings",
    "run_d_boundary_check",
    "run_objective_sensitivity_analysis",
    "write_closed_loop_gain_schedule_csv",
    "write_objective_sensitivity_csv",
]
