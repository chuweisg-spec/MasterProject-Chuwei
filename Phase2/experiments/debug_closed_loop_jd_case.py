#!/usr/bin/env python3
"""Run one fixed J,D closed-loop case and write segment extraction diagnostics."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from vsm_sim.closed_loop import MatlabSegmentRunner, run_piecewise_closed_loop  # noqa: E402
from vsm_sim.closed_loop_diagnostics import (  # noqa: E402
    DEFAULT_DISTURBANCE_TIME,
    DEFAULT_MAX_STEP,
    DEFAULT_SEGMENT_DURATION,
    DEFAULT_SIM_TIME,
)


DIAGNOSTIC_COLUMNS = (
    "case_id",
    "segment_index",
    "t_start",
    "t_end",
    "status",
    "error_message",
    "extraction_source",
    "temp_setup_statuses",
    "temp_setup_blocks",
    "temp_variable_names",
    "temp_freq_time_length",
    "temp_freq_data_length",
    "temp_voltage_time_length",
    "temp_voltage_data_length",
    "temp_P_time_length",
    "temp_P_data_length",
    "temp_Q_time_length",
    "temp_Q_data_length",
    "available_outputs",
    "yout_element_names",
    "logsout_element_names",
    "yout_class",
    "yout_num_elements",
    "logsout_class",
    "logsout_num_elements",
    "simout_tout_length",
    "stop_event",
    "simulation_error_message",
    "yout_freq_time_length",
    "yout_freq_data_length",
    "yout_voltage_time_length",
    "yout_voltage_data_length",
    "yout_P_time_length",
    "yout_P_data_length",
    "yout_Q_time_length",
    "yout_Q_data_length",
    "logsout_freq_time_length",
    "logsout_freq_data_length",
    "logsout_voltage_time_length",
    "logsout_voltage_data_length",
    "logsout_P_time_length",
    "logsout_P_data_length",
    "logsout_Q_time_length",
    "logsout_Q_data_length",
    "freq_time_length",
    "freq_data_length",
    "freq_time_source",
    "voltage_time_length",
    "voltage_data_length",
    "voltage_time_source",
    "P_time_length",
    "P_data_length",
    "P_time_source",
    "Q_time_length",
    "Q_data_length",
    "Q_time_source",
)


class RecordingMatlabSegmentRunner(MatlabSegmentRunner):
    """MatlabSegmentRunner that records output extraction diagnostics per segment."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.diagnostic_rows: list[dict[str, Any]] = []

    def run_segment(self, **kwargs: Any) -> dict[str, Any]:
        segment = kwargs.get("segment")
        try:
            result = super().run_segment(**kwargs)
        except Exception as exc:
            diagnostics = getattr(self, "last_segment_extraction_diagnostics", {})
            if not diagnostics:
                diagnostics = getattr(self.api, "last_output_extraction_diagnostics", {})
            self.diagnostic_rows.append(
                _diagnostic_row(
                    case_id="",
                    segment=segment,
                    status="failed",
                    error_message=str(exc),
                    diagnostics=diagnostics,
                )
            )
            raise

        meta = result.get("meta", {})
        diagnostics = {}
        if isinstance(meta, Mapping):
            diagnostics = dict(meta.get("output_extraction_diagnostics", {}))
        self.diagnostic_rows.append(
            _diagnostic_row(
                case_id="",
                segment=segment,
                status="success",
                error_message="",
                diagnostics=diagnostics,
            )
        )
        return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one fixed J,D closed-loop case with per-segment diagnostics.",
    )
    parser.add_argument("--SCR", type=float, required=True)
    parser.add_argument("--disturbance-mag", type=float, required=True)
    parser.add_argument("--J", type=float, required=True)
    parser.add_argument("--D", type=float, required=True)
    parser.add_argument(
        "--segment-duration",
        type=float,
        default=DEFAULT_SEGMENT_DURATION,
    )
    parser.add_argument("--sim-time", type=float, default=DEFAULT_SIM_TIME)
    parser.add_argument(
        "--disturbance-time",
        type=float,
        default=DEFAULT_DISTURBANCE_TIME,
    )
    parser.add_argument("--max-step", type=float, default=DEFAULT_MAX_STEP)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_output = out_dir / "closed_loop_debug_result.json"
    action_log_csv = out_dir / "closed_loop_debug_action_log.csv"
    comparison_csv = out_dir / "closed_loop_debug_comparison.csv"
    diagnostics_json = out_dir / "closed_loop_debug_diagnostics.json"
    diagnostics_csv = out_dir / "closed_loop_debug_diagnostics.csv"

    runner: RecordingMatlabSegmentRunner | None = None
    fallback_diagnostic_rows: list[dict[str, Any]] = []
    outcome: dict[str, Any]
    try:
        runner = RecordingMatlabSegmentRunner(
            project_dir=PROJECT_DIR,
            max_step=args.max_step,
        )
        runner.reset_case_state()
        outcome = dict(
            run_piecewise_closed_loop(
                controller_type="fixed",
                SCR=args.SCR,
                disturbance_mag=args.disturbance_mag,
                disturbance_time=args.disturbance_time,
                sim_time=args.sim_time,
                segment_duration=args.segment_duration,
                initial_J=args.J,
                initial_D=args.D,
                raw_output=raw_output,
                action_log_csv=action_log_csv,
                comparison_csv=comparison_csv,
                segment_runner=runner,
                dry_run=False,
                project_dir=PROJECT_DIR,
                max_step=args.max_step,
            )
        )
    except Exception as exc:
        outcome = {"status": "failed", "error_message": str(exc)}
        if runner is None:
            fallback_diagnostic_rows.append(
                _diagnostic_row(
                    case_id="",
                    segment=None,
                    status="failed",
                    error_message=str(exc),
                    diagnostics={},
                )
            )
        elif not runner.diagnostic_rows:
            runner.diagnostic_rows.append(
                _diagnostic_row(
                    case_id="",
                    segment=None,
                    status="failed",
                    error_message=str(exc),
                    diagnostics=(
                        getattr(runner, "last_segment_extraction_diagnostics", {})
                        or getattr(runner.api, "last_output_extraction_diagnostics", {})
                    ),
                )
            )
    finally:
        if runner is not None:
            runner.close()

    case_id = ""
    result = outcome.get("result")
    if isinstance(result, Mapping):
        meta = result.get("meta", {})
        if isinstance(meta, Mapping):
            case_id = str(meta.get("case_id", ""))
    rows = []
    if runner is not None:
        for row in runner.diagnostic_rows:
            item = dict(row)
            item["case_id"] = case_id
            rows.append(_ordered_diagnostic_row(item))
    rows.extend(fallback_diagnostic_rows)

    _write_csv(diagnostics_csv, DIAGNOSTIC_COLUMNS, rows)
    diagnostics_json.write_text(
        json.dumps(
            {
                "status": outcome.get("status", ""),
                "error_message": outcome.get("error_message", ""),
                "case": {
                    "SCR": args.SCR,
                    "disturbance_mag": args.disturbance_mag,
                    "J": args.J,
                    "D": args.D,
                    "segment_duration": args.segment_duration,
                    "sim_time": args.sim_time,
                    "disturbance_time": args.disturbance_time,
                    "max_step": args.max_step,
                },
                "outputs": {
                    "raw_result_json": str(raw_output),
                    "action_log_csv": str(action_log_csv),
                    "comparison_csv": str(comparison_csv),
                    "diagnostics_csv": str(diagnostics_csv),
                },
                "segment_diagnostics": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Debug case status: {outcome.get('status', '')}")
    if outcome.get("error_message"):
        print(f"Error: {outcome.get('error_message')}", file=sys.stderr)
    print(f"Raw result JSON: {raw_output}")
    print(f"Action log CSV: {action_log_csv}")
    print(f"Comparison CSV: {comparison_csv}")
    print(f"Diagnostics JSON: {diagnostics_json}")
    print(f"Diagnostics CSV: {diagnostics_csv}")
    return 0 if outcome.get("status") == "success" else 1


def _diagnostic_row(
    *,
    case_id: str,
    segment: Any,
    status: str,
    error_message: str,
    diagnostics: Mapping[str, Any],
) -> dict[str, Any]:
    fallback_diagnostics = _fallback_output_diagnostics(diagnostics)
    temp_extraction = _temp_extraction_diagnostics(diagnostics)
    temp_setup = _temp_setup_diagnostics(diagnostics)
    yout_diag = _dataset_diagnostics(fallback_diagnostics, "yout")
    logsout_diag = _dataset_diagnostics(fallback_diagnostics, "logsout")
    selected_source = str(
        diagnostics.get("source", "")
        or temp_extraction.get("source", "")
        or fallback_diagnostics.get("source", "")
        or ""
    )
    selected_diag = _dataset_diagnostics(diagnostics, selected_source)
    if not selected_diag:
        selected_diag = _dataset_diagnostics(fallback_diagnostics, selected_source)
    details = _details_by_output(selected_diag.get("requested_output_details", []))
    if not details:
        details = _details_by_output(diagnostics.get("requested_output_details", []))
    available = selected_diag.get("element_names", diagnostics.get("available_outputs", []))
    if not available and selected_source == "temporary_to_workspace":
        available = diagnostics.get("available_outputs", [])
    if isinstance(available, str):
        available_values = [available]
    elif isinstance(available, Sequence):
        available_values = list(available)
    else:
        available_values = []
    temp_variables = _temp_variables_by_signal(temp_extraction)
    setup_rows = _temp_setup_rows(temp_setup)
    row: dict[str, Any] = {
        "case_id": case_id,
        "segment_index": getattr(segment, "segment_index", ""),
        "t_start": getattr(segment, "t_start", ""),
        "t_end": getattr(segment, "t_end", ""),
        "status": status,
        "error_message": error_message,
        "extraction_source": selected_source,
        "temp_setup_statuses": _join_values(
            [item.get("status", "") for item in setup_rows]
        ),
        "temp_setup_blocks": _join_values(
            [item.get("block_path", "") for item in setup_rows]
        ),
        "temp_variable_names": _join_values(
            [item.get("variable_name", "") for item in setup_rows]
        ),
        "available_outputs": "|".join(str(value) for value in available_values),
        "yout_element_names": _join_values(yout_diag.get("element_names", [])),
        "logsout_element_names": _join_values(logsout_diag.get("element_names", [])),
        "yout_class": yout_diag.get("dataset_class", diagnostics.get("yout_class", "")),
        "yout_num_elements": yout_diag.get(
            "num_elements",
            diagnostics.get("yout_num_elements", ""),
        ),
        "logsout_class": logsout_diag.get("dataset_class", ""),
        "logsout_num_elements": logsout_diag.get("num_elements", ""),
        "simout_tout_length": diagnostics.get(
            "tout_length",
            diagnostics.get("simout_tout_length", ""),
        ),
        "stop_event": diagnostics.get("stop_event", ""),
        "simulation_error_message": diagnostics.get(
            "simulation_error_message",
            diagnostics.get("ErrorMessage", ""),
        ),
    }
    simulation_diag = diagnostics.get("simulation", {})
    if isinstance(simulation_diag, Mapping):
        row["simout_tout_length"] = row["simout_tout_length"] or simulation_diag.get(
            "tout_length",
            "",
        )
        row["stop_event"] = row["stop_event"] or simulation_diag.get("stop_event", "")
        row["simulation_error_message"] = row[
            "simulation_error_message"
        ] or simulation_diag.get("simulation_error_message", "")
    for key in ("freq", "voltage", "P", "Q"):
        detail = temp_variables.get(key, {})
        row[f"temp_{key}_time_length"] = detail.get("time_length", "")
        row[f"temp_{key}_data_length"] = detail.get("data_length", "")
    for source_name, dataset_diag in (("yout", yout_diag), ("logsout", logsout_diag)):
        source_details = _details_by_output(dataset_diag.get("requested_output_details", []))
        for key in ("freq", "voltage", "P", "Q"):
            detail = source_details.get(key, {})
            row[f"{source_name}_{key}_time_length"] = detail.get("time_length", "")
            row[f"{source_name}_{key}_data_length"] = detail.get("data_length", "")
    for key in ("freq", "voltage", "P", "Q"):
        detail = details.get(key, {})
        row[f"{key}_time_length"] = detail.get("time_length", "")
        row[f"{key}_data_length"] = detail.get("data_length", "")
        row[f"{key}_time_source"] = detail.get("time_source", "")
    return _ordered_diagnostic_row(row)


def _fallback_output_diagnostics(diagnostics: Mapping[str, Any]) -> Mapping[str, Any]:
    value = diagnostics.get("yout_logsout_extraction", diagnostics)
    return value if isinstance(value, Mapping) else diagnostics


def _temp_extraction_diagnostics(diagnostics: Mapping[str, Any]) -> Mapping[str, Any]:
    if "variables" in diagnostics:
        return diagnostics
    value = diagnostics.get("workspace_sink_extraction", {})
    return value if isinstance(value, Mapping) else {}


def _temp_setup_diagnostics(diagnostics: Mapping[str, Any]) -> Mapping[str, Any]:
    value = diagnostics.get("workspace_sink_setup", {})
    return value if isinstance(value, Mapping) else {}


def _dataset_diagnostics(diagnostics: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = diagnostics.get(name, {})
    return value if isinstance(value, Mapping) else {}


def _temp_variables_by_signal(diagnostics: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    variables = diagnostics.get("variables", [])
    if isinstance(variables, Mapping):
        items = [variables]
    elif isinstance(variables, Sequence) and not isinstance(variables, (str, bytes)):
        items = list(variables)
    else:
        items = []
    out: dict[str, Mapping[str, Any]] = {}
    for item in items:
        if isinstance(item, Mapping):
            signal_name = str(item.get("signal_name", ""))
            if signal_name:
                out[signal_name] = item
    return out


def _temp_setup_rows(diagnostics: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    rows = diagnostics.get("added_blocks", [])
    if isinstance(rows, Mapping):
        return [rows]
    if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)):
        return [row for row in rows if isinstance(row, Mapping)]
    return []


def _details_by_output(value: Any) -> dict[str, dict[str, Any]]:
    if isinstance(value, Mapping):
        items = [value]
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        items = list(value)
    else:
        items = []
    out: dict[str, dict[str, Any]] = {}
    for item in items:
        if isinstance(item, Mapping):
            name = str(item.get("name", ""))
            if name:
                out[name] = dict(item)
    return out


def _join_values(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence):
        return "|".join(str(item) for item in value)
    return ""


def _ordered_diagnostic_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {column: row.get(column, "") for column in DIAGNOSTIC_COLUMNS}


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


if __name__ == "__main__":
    raise SystemExit(main())
