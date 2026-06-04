#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import glob
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .matlab_bridge import MatlabEngineUnavailableError, start_matlab_engine


CANONICAL_SIGNAL_KEYS = ("freq", "voltage", "P", "Q")
SCR_MAPPING_ASSUMPTION = "Reduced per-unit model: S_base=1.0 pu, Xg = Vg^2 / SCR"


class SimulinkAPIError(Exception):
    """Base exception for the real-model Simulink API."""


class ModelLoadError(SimulinkAPIError):
    """Raised when MATLAB/Simulink model cannot be loaded."""


class ParameterError(SimulinkAPIError):
    """Raised when parameter injection fails or is invalid."""


class SimulationRunError(SimulinkAPIError):
    """Raised when simulation itself fails."""


class OutputKeyError(SimulinkAPIError):
    """Raised when required output keys are missing."""


class OutputValidationError(SimulinkAPIError):
    """Raised when outputs are empty, inconsistent, or contain NaN/Inf."""


def _as_positive_float(name: str, value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as e:
        raise ParameterError(f"{name} must be a finite numeric scalar.") from e

    if not math.isfinite(out):
        raise ParameterError(f"{name} must be finite.")
    if out <= 0.0:
        raise ParameterError(f"{name} must be > 0.")
    return out


def compute_xg_from_scr(SCR: float, Vg: float = 1.0) -> float:
    """
    Map external SCR to the reduced-order model's internal grid reactance.
    """
    scr = _as_positive_float("SCR", SCR)
    vg = _as_positive_float("Vg", Vg)
    return (vg * vg) / scr


def validate_grid_strength_params(
    SCR: Optional[float] = None,
    Xg: Optional[float] = None,
) -> None:
    """
    Validate external/internal grid-strength inputs before MATLAB is required.
    """
    if SCR is not None and Xg is not None:
        raise ParameterError(
            "SCR and Xg were both explicitly provided. "
            "Provide only SCR for external grid strength, or only Xg for direct internal reactance."
        )
    if SCR is not None:
        _as_positive_float("SCR", SCR)


def _flatten_numeric(x) -> List[float]:
    """
    Convert matlab.double / nested lists / scalars to Python list[float].
    """
    if x is None:
        return []

    if isinstance(x, (int, float)):
        return [float(x)]

    try:
        out: List[float] = []
        for row in x:
            try:
                for v in row:
                    out.append(float(v))
            except TypeError:
                out.append(float(row))
        return out
    except Exception:
        try:
            return [float(v) for v in x]
        except Exception:
            return []


def _flatten_strings(x) -> List[str]:
    """
    Convert MATLAB cellstr-ish data to Python list[str].
    """
    if x is None:
        return []

    out: List[str] = []
    try:
        for item in x:
            if isinstance(item, (list, tuple)):
                if len(item) > 0:
                    out.append(str(item[0]))
            else:
                out.append(str(item))
        return out
    except Exception:
        try:
            return [str(v) for v in x]
        except Exception:
            return []


def _format_output_extraction_diagnostics(diagnostics: Dict[str, Any]) -> str:
    if not diagnostics:
        return "Output extraction diagnostics were unavailable."

    available = diagnostics.get("available_outputs", [])
    if not isinstance(available, list):
        available = [available]

    details = diagnostics.get("requested_output_details", [])
    if isinstance(details, dict):
        details = [details]
    detail_parts = []
    if isinstance(details, list):
        for item in details:
            if not isinstance(item, dict):
                continue
            detail_parts.append(
                (
                    f"{item.get('name', '')}: "
                    f"found={item.get('found', '')}, "
                    f"Values.class={item.get('values_class', '')}, "
                    f"len(Values.Time)={item.get('time_length', '')}, "
                    f"len(Values.Data)={item.get('data_length', '')}, "
                    f"time_source={item.get('time_source', '')}"
                )
            )

    return (
        "Diagnostics: "
        f"yout class={diagnostics.get('yout_class', '')}; "
        f"numElements(yout)={diagnostics.get('yout_num_elements', '')}; "
        f"AVAILABLE_OUTPUTS={available}; "
        f"requested output details=[{'; '.join(detail_parts)}]; "
        f"len(simOut.get('tout'))={diagnostics.get('simout_tout_length', '')}; "
        f"simOut.get('tout') error={diagnostics.get('simout_tout_error', '')}; "
        "SimulationMetadata.ExecutionInfo.StopEvent="
        f"{diagnostics.get('stop_event', '')}; "
        "SimulationMetadata.ExecutionInfo.ErrorMessage="
        f"{diagnostics.get('simulation_error_message', '')}."
    )


def _require_finite_nonempty(name: str, values: List[float]) -> None:
    if not values:
        raise OutputValidationError(f'Output "{name}" is empty.')

    for i, v in enumerate(values):
        if not math.isfinite(v):
            raise OutputValidationError(
                f'Output "{name}" contains non-finite value at index {i}: {v}'
            )


def _format_value_for_filename(v: Any) -> str:
    if v is None:
        return "na"
    if isinstance(v, float):
        return f"{v:.4f}".replace("-", "m").replace(".", "p")
    return str(v).replace("-", "m").replace(".", "p").replace(" ", "_")


def make_case_filename(result_or_meta: Dict[str, Any], suffix: str = ".json") -> str:
    """
    Build a deterministic filename from result["meta"] or a meta dict.
    """
    meta = result_or_meta.get("meta", result_or_meta)

    parts = [
        f"J_{_format_value_for_filename(meta.get('J'))}",
        f"D_{_format_value_for_filename(meta.get('D'))}",
    ]
    if meta.get("SCR") is not None:
        parts.append(f"SCR_{_format_value_for_filename(meta.get('SCR'))}")
    parts.extend(
        [
            f"Xg_{_format_value_for_filename(meta.get('Xg'))}",
            f"dmag_{_format_value_for_filename(meta.get('disturbance_mag'))}",
            f"dt_{_format_value_for_filename(meta.get('disturbance_time'))}",
        ]
    )
    return "__".join(parts) + suffix


def validate_result_schema(result: Dict[str, Any]) -> None:
    """
    Validate the fixed Step 7 schema.
    """
    if not isinstance(result, dict):
        raise OutputValidationError("Result must be a dict.")

    for top_key in ("meta", "t", "signals"):
        if top_key not in result:
            raise OutputValidationError(f'Result missing top-level key "{top_key}".')

    if not isinstance(result["meta"], dict):
        raise OutputValidationError('"meta" must be a dict.')

    if not isinstance(result["signals"], dict):
        raise OutputValidationError('"signals" must be a dict.')

    t = result["t"]
    if not isinstance(t, list):
        raise OutputValidationError('"t" must be a list.')
    _require_finite_nonempty("t", t)

    required_meta_keys = (
        "J",
        "D",
        "SCR",
        "Xg",
        "grid_strength_source",
        "scr_mapping_assumption",
        "Xf",
        "disturbance_mag",
        "disturbance_time",
        "sim_time",
        "model",
    )
    for k in required_meta_keys:
        if k not in result["meta"]:
            raise OutputValidationError(f'"meta" missing required key "{k}".')

    for sig in CANONICAL_SIGNAL_KEYS:
        if sig not in result["signals"]:
            raise OutputValidationError(f'"signals" missing required key "{sig}".')

        values = result["signals"][sig]
        if not isinstance(values, list):
            raise OutputValidationError(f'Signal "{sig}" must be a list.')

        _require_finite_nonempty(sig, values)

        if len(values) != len(t):
            raise OutputValidationError(
                f'Signal "{sig}" length {len(values)} does not match time length {len(t)}.'
            )


def save_result_json(result: Dict[str, Any], filepath: str) -> None:
    """
    Save one simulation result to JSON after schema validation.
    """
    validate_result_schema(result)

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


def load_result_json(filepath: str) -> Dict[str, Any]:
    """
    Load one simulation result from JSON and validate schema.
    """
    path = Path(filepath)
    with path.open("r", encoding="utf-8") as f:
        result = json.load(f)

    validate_result_schema(result)
    return result


class SimulinkAPI:
    """
    Real-model API for phase2_min_vsm.

    Step 7 version:
      - Start MATLAB once
      - Load real Simulink model once
      - Set real model parameters through set_case_params.m
      - Run simulation
      - Read canonical outputs by name from yout Dataset
      - ALWAYS return fixed data schema for later metrics.py

    Fixed result schema:
    {
      "meta": {
        "J": ...,
        "D": ...,
        "SCR": ... or None,
        "Xg": ...,  # actual internal Simulink reactance
        "grid_strength_source": "SCR" or "Xg",
        "scr_mapping_assumption": ... or None,
        "Xf": ...,
        "P_ref": ...,
        "E0": ...,
        "Vg": ...,
        "disturbance_mag": ...,
        "disturbance_time": ...,
        "sim_time": ...,
        "delta0": ...,
        "model": ...,
        ...
      },
      "t": [...],
      "signals": {
        "freq": [...],
        "voltage": [...],
        "P": [...],
        "Q": [...]
      }
    }
    """

    def __init__(
        self,
        project_dir: str,
        model: str = "phase2_min_vsm",
        start_matlab: bool = True,
    ):
        self.project_dir = os.path.abspath(project_dir)
        self.model = model
        self.eng = None

        self.model_file = self._find_model_file()
        self.t_start_matlab: Optional[float] = None
        self.t_load_model: Optional[float] = None
        self.last_output_extraction_diagnostics: Dict[str, Any] = {}

        if start_matlab:
            self._start_and_load()

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def _find_model_file(self) -> str:
        model_slx = os.path.join(self.project_dir, self.model + ".slx")
        model_mdl = os.path.join(self.project_dir, self.model + ".mdl")

        if os.path.isfile(model_slx):
            return model_slx
        if os.path.isfile(model_mdl):
            return model_mdl

        slx_list = glob.glob(os.path.join(self.project_dir, "*.slx"))
        msg = [
            "Real Simulink model file not found.",
            f"project_dir = {self.project_dir}",
            f'model      = "{self.model}"',
            "Available .slx files in directory:",
        ]
        msg += [f"  - {os.path.basename(f)}" for f in slx_list]
        raise FileNotFoundError("\n".join(msg))

    def _start_and_load(self) -> None:
        try:
            t0 = time.time()
            self.eng = start_matlab_engine()
            self.t_start_matlab = time.time() - t0
        except MatlabEngineUnavailableError as e:
            raise ModelLoadError(str(e)) from e
        except Exception as e:
            raise ModelLoadError(f"Failed to start MATLAB engine: {e}") from e

        try:
            self.eng.cd(self.project_dir, nargout=0)
            self.eng.addpath(self.project_dir, nargout=0)

            t1 = time.time()
            self.eng.load_system(self.model_file, nargout=0)
            self.t_load_model = time.time() - t1

            # Force canonical output mechanism
            self.eng.set_param(self.model, "SaveTime", "on", nargout=0)
            self.eng.set_param(self.model, "TimeSaveName", "tout", nargout=0)
            self.eng.set_param(self.model, "SaveOutput", "on", nargout=0)
            self.eng.set_param(self.model, "OutputSaveName", "yout", nargout=0)
            self.eng.set_param(self.model, "SaveFormat", "Dataset", nargout=0)
            self.eng.set_param(self.model, "ReturnWorkspaceOutputs", "on", nargout=0)

        except Exception as e:
            raise ModelLoadError(
                f'Failed to load/configure model "{self.model}" from "{self.project_dir}": {e}'
            ) from e

    def close(self) -> None:
        if self.eng is not None:
            try:
                self.eng.quit()
            except Exception:
                pass
            self.eng = None

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _ensure_engine(self) -> None:
        if self.eng is None:
            self._start_and_load()

    def _get_scalar_from_base(self, name: str) -> Optional[float]:
        try:
            value = self.eng.workspace[name]
            arr = _flatten_numeric(value)
            if len(arr) == 0:
                return None
            return float(arr[0])
        except Exception:
            return None

    def _get_text_from_base(self, name: str) -> Optional[str]:
        try:
            value = self.eng.workspace[name]
        except Exception:
            return None

        if value is None:
            return None
        if isinstance(value, str):
            text = value.strip()
            return text or None

        strings = _flatten_strings(value)
        if strings:
            text = "".join(strings).strip()
            return text or None

        text = str(value).strip()
        return text or None

    def _read_output_extraction_diagnostics(self) -> Dict[str, Any]:
        if self.eng is None:
            return {}
        try:
            raw = self.eng.workspace["EXTRACTION_DIAGNOSTICS_JSON"]
        except Exception:
            return {}
        if isinstance(raw, str):
            text = raw
        else:
            strings = _flatten_strings(raw)
            text = "".join(strings).strip()
        if not text:
            return {}
        try:
            loaded = json.loads(text)
        except Exception:
            return {"raw": text}
        return loaded if isinstance(loaded, dict) else {"raw": loaded}

    def _set_case_params(
        self,
        J: float,
        D: float,
        Xg: Optional[float] = None,
        SCR: Optional[float] = None,
        Xf: Optional[float] = None,
        P_ref: Optional[float] = None,
        E0: Optional[float] = None,
        Vg: Optional[float] = None,
        disturbance_time: Optional[float] = None,
        disturbance_mag: Optional[float] = None,
        sim_time: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Use MATLAB helper set_case_params.m so that:
          - parameters are validated
          - delta0 is recomputed consistently
          - values are written into base workspace
        """
        validate_grid_strength_params(SCR=SCR, Xg=Xg)
        self._ensure_engine()

        args: List[Any] = ["J", float(J), "D", float(D)]

        if Xg is not None:
            args += ["Xg", float(Xg)]
        if Xf is not None:
            args += ["Xf", float(Xf)]
        if P_ref is not None:
            args += ["P_ref", float(P_ref)]
        if E0 is not None:
            args += ["E0", float(E0)]
        if Vg is not None:
            args += ["Vg", float(Vg)]
        if SCR is not None:
            args += ["SCR", float(SCR)]
        if disturbance_time is not None:
            args += ["disturbance_time", float(disturbance_time)]
        if disturbance_mag is not None:
            args += ["disturbance_mag", float(disturbance_mag)]
        if sim_time is not None:
            args += ["sim_time", float(sim_time)]

        try:
            self.eng.feval("set_case_params", *args, nargout=1)
        except Exception as e:
            raise ParameterError(
                "Failed to set case parameters through set_case_params.m. "
                f"Arguments = {args}. MATLAB error: {e}"
            ) from e

        scr_value = self._get_scalar_from_base("SCR")
        grid_strength_source = self._get_text_from_base("grid_strength_source")
        scr_mapping_assumption = self._get_text_from_base("scr_mapping_assumption")

        if SCR is not None and scr_value is None:
            scr_value = float(SCR)
        if grid_strength_source is None:
            grid_strength_source = "SCR" if SCR is not None else "Xg"
        if grid_strength_source == "SCR" and scr_mapping_assumption is None:
            scr_mapping_assumption = SCR_MAPPING_ASSUMPTION
        if grid_strength_source != "SCR":
            scr_mapping_assumption = None

        meta = {
            "J": self._get_scalar_from_base("J"),
            "D": self._get_scalar_from_base("D"),
            "SCR": scr_value,
            "Xf": self._get_scalar_from_base("Xf"),
            "Xg": self._get_scalar_from_base("Xg"),
            "grid_strength_source": grid_strength_source,
            "scr_mapping_assumption": scr_mapping_assumption,
            "P_ref": self._get_scalar_from_base("P_ref"),
            "E0": self._get_scalar_from_base("E0"),
            "Vg": self._get_scalar_from_base("Vg"),
            "disturbance_time": self._get_scalar_from_base("t_step"),
            "disturbance_mag": self._get_scalar_from_base("dP_load"),
            "sim_time": self._get_scalar_from_base("sim_time"),
            "delta0": self._get_scalar_from_base("delta0"),
        }
        return meta

    def _extract_outputs_by_name(
        self,
        simOut: Any,
        keys: List[str],
    ) -> Dict[str, Any]:
        """
        Extract named outputs from yout Dataset in MATLAB, then read them back
        into Python lists.

        Also checks:
          - required key exists
          - same time axis across all requested outputs
        """
        self._ensure_engine()

        if not keys:
            raise OutputKeyError("keys must be a non-empty list of output names.")

        # Clear old temporary extraction vars
        try:
            self.eng.eval(
                (
                    "clear T_OUT AVAILABLE_OUTPUTS AVAILABLE_OUTPUTS_STR "
                    "EXTRACTION_DIAGNOSTICS_JSON OUT__freq OUT__voltage OUT__P OUT__Q"
                ),
                nargout=0,
            )
        except Exception:
            pass

        self.eng.workspace["simOut_tmp"] = simOut

        def _escape_matlab_str(s: str) -> str:
            return s.replace("'", "''")

        req_keys_literal = "{%s}" % ", ".join(f"'{_escape_matlab_str(k)}'" for k in keys)

        matlab_extract = """
        REQ_KEYS = __REQ_KEYS_LITERAL__;
        T_OUT = [];
        AVAILABLE_OUTPUTS = {};
        AVAILABLE_OUTPUTS_STR = '';
        EXTRACTION_DIAGNOSTICS_JSON = '{}';
        clear OUT__freq OUT__voltage OUT__P OUT__Q

        REQUESTED_DETAILS = repmat(struct( ...
            'name', '', ...
            'found', false, ...
            'values_class', '', ...
            'time_length', NaN, ...
            'data_length', NaN, ...
            'time_source', ''), 1, numel(REQ_KEYS));
        for k_tmp = 1:numel(REQ_KEYS)
            REQUESTED_DETAILS(k_tmp).name = REQ_KEYS{k_tmp};
        end

        simout_tout_tmp = [];
        simout_tout_len_tmp = NaN;
        simout_tout_error_tmp = '';
        try
            tout_tmp = simOut_tmp.get('tout');
            if isnumeric(tout_tmp)
                simout_tout_tmp = tout_tmp(:);
                simout_tout_len_tmp = numel(simout_tout_tmp);
            elseif isa(tout_tmp, 'timeseries')
                simout_tout_tmp = tout_tmp.Time(:);
                simout_tout_len_tmp = numel(simout_tout_tmp);
            else
                simout_tout_error_tmp = sprintf('tout class is %s', class(tout_tmp));
            end
        catch e_tmp
            simout_tout_error_tmp = e_tmp.message;
        end

        stop_event_tmp = '';
        sim_error_message_tmp = '';
        try
            metadata_tmp = simOut_tmp.SimulationMetadata;
            execution_tmp = metadata_tmp.ExecutionInfo;
            try
                stop_event_tmp = char(execution_tmp.StopEvent);
            catch
                stop_event_tmp = '';
            end
            try
                sim_error_message_tmp = char(execution_tmp.ErrorMessage);
            catch
                sim_error_message_tmp = '';
            end
        catch
        end

        yout_error_tmp = '';
        try
            yout_tmp = simOut_tmp.get('yout');
            yout_class_tmp = class(yout_tmp);
        catch e_tmp
            yout_tmp = [];
            yout_class_tmp = '';
            yout_error_tmp = e_tmp.message;
        end

        if ~isa(yout_tmp, 'Simulink.SimulationData.Dataset')
            diag_tmp = struct( ...
                'requested_outputs', {REQ_KEYS}, ...
                'yout_class', yout_class_tmp, ...
                'yout_error', yout_error_tmp, ...
                'yout_num_elements', NaN, ...
                'available_outputs', {AVAILABLE_OUTPUTS}, ...
                'requested_output_details', REQUESTED_DETAILS, ...
                'simout_tout_length', simout_tout_len_tmp, ...
                'simout_tout_error', simout_tout_error_tmp, ...
                'stop_event', stop_event_tmp, ...
                'simulation_error_message', sim_error_message_tmp);
            EXTRACTION_DIAGNOSTICS_JSON = jsonencode(diag_tmp);
            error('Expected yout to be Simulink.SimulationData.Dataset.');
        end

        n_tmp = numElements(yout_tmp);
        AVAILABLE_OUTPUTS = cell(1, n_tmp);

        for i_tmp = 1:n_tmp
            el_tmp = yout_tmp.getElement(i_tmp);
            AVAILABLE_OUTPUTS{i_tmp} = char(el_tmp.Name);
        end

        for i_tmp = 1:n_tmp
            el_tmp = yout_tmp.getElement(i_tmp);
            nm_tmp = char(el_tmp.Name);
            match_idx_tmp = find(strcmp(REQ_KEYS, nm_tmp), 1);

            if ~isempty(match_idx_tmp)
                vals_tmp = el_tmp.Values;
                REQUESTED_DETAILS(match_idx_tmp).found = true;
                REQUESTED_DETAILS(match_idx_tmp).values_class = class(vals_tmp);

                if ~isa(vals_tmp, 'timeseries')
                    diag_tmp = struct( ...
                        'requested_outputs', {REQ_KEYS}, ...
                        'yout_class', yout_class_tmp, ...
                        'yout_error', yout_error_tmp, ...
                        'yout_num_elements', n_tmp, ...
                        'available_outputs', {AVAILABLE_OUTPUTS}, ...
                        'requested_output_details', REQUESTED_DETAILS, ...
                        'simout_tout_length', simout_tout_len_tmp, ...
                        'simout_tout_error', simout_tout_error_tmp, ...
                        'stop_event', stop_event_tmp, ...
                        'simulation_error_message', sim_error_message_tmp);
                    EXTRACTION_DIAGNOSTICS_JSON = jsonencode(diag_tmp);
                    error('Output "%s" is not a timeseries.', nm_tmp);
                end

                t_cur = vals_tmp.Time(:);
                y_cur = vals_tmp.Data;
                REQUESTED_DETAILS(match_idx_tmp).time_length = numel(t_cur);
                REQUESTED_DETAILS(match_idx_tmp).data_length = numel(y_cur);
                REQUESTED_DETAILS(match_idx_tmp).time_source = 'Values.Time';

                if ~isvector(y_cur)
                    y_cur = y_cur(:,1);
                end
                y_cur = y_cur(:);

                if isempty(t_cur) && ~isempty(simout_tout_tmp) && numel(y_cur) == numel(simout_tout_tmp)
                    t_cur = simout_tout_tmp;
                    REQUESTED_DETAILS(match_idx_tmp).time_source = 'simOut.tout';
                elseif isempty(t_cur)
                    REQUESTED_DETAILS(match_idx_tmp).time_source = 'empty';
                end

                if isempty(T_OUT)
                    T_OUT = t_cur;
                else
                    if numel(T_OUT) ~= numel(t_cur) || any(abs(T_OUT - t_cur) > 1e-9)
                        diag_tmp = struct( ...
                            'requested_outputs', {REQ_KEYS}, ...
                            'yout_class', yout_class_tmp, ...
                            'yout_error', yout_error_tmp, ...
                            'yout_num_elements', n_tmp, ...
                            'available_outputs', {AVAILABLE_OUTPUTS}, ...
                            'requested_output_details', REQUESTED_DETAILS, ...
                            'simout_tout_length', simout_tout_len_tmp, ...
                            'simout_tout_error', simout_tout_error_tmp, ...
                            'stop_event', stop_event_tmp, ...
                            'simulation_error_message', sim_error_message_tmp);
                        EXTRACTION_DIAGNOSTICS_JSON = jsonencode(diag_tmp);
                        error('Time axis mismatch for output "%s".', nm_tmp);
                    end
                end

                switch nm_tmp
                    case 'freq'
                        OUT__freq = y_cur;
                    case 'voltage'
                        OUT__voltage = y_cur;
                    case 'P'
                        OUT__P = y_cur;
                    case 'Q'
                        OUT__Q = y_cur;
                end
            end
        end

        missing_tmp = {};
        for k_tmp = 1:numel(REQ_KEYS)
            nm_req = REQ_KEYS{k_tmp};
            switch nm_req
                case 'freq'
                    if ~exist('OUT__freq', 'var'), missing_tmp{end+1} = 'freq'; end
                case 'voltage'
                    if ~exist('OUT__voltage', 'var'), missing_tmp{end+1} = 'voltage'; end
                case 'P'
                    if ~exist('OUT__P', 'var'), missing_tmp{end+1} = 'P'; end
                case 'Q'
                    if ~exist('OUT__Q', 'var'), missing_tmp{end+1} = 'Q'; end
                otherwise
                    missing_tmp{end+1} = nm_req;
            end
        end

        AVAILABLE_OUTPUTS_STR = strjoin(AVAILABLE_OUTPUTS, ', ');
        diag_tmp = struct( ...
            'requested_outputs', {REQ_KEYS}, ...
            'yout_class', yout_class_tmp, ...
            'yout_error', yout_error_tmp, ...
            'yout_num_elements', n_tmp, ...
            'available_outputs', {AVAILABLE_OUTPUTS}, ...
            'requested_output_details', REQUESTED_DETAILS, ...
            'simout_tout_length', simout_tout_len_tmp, ...
            'simout_tout_error', simout_tout_error_tmp, ...
            'stop_event', stop_event_tmp, ...
            'simulation_error_message', sim_error_message_tmp);
        EXTRACTION_DIAGNOSTICS_JSON = jsonencode(diag_tmp);

        if ~isempty(missing_tmp)
            error('Required output(s) missing: %s | Available: %s', ...
                  strjoin(missing_tmp, ', '), AVAILABLE_OUTPUTS_STR);
        end
        """.replace("__REQ_KEYS_LITERAL__", req_keys_literal)

        try:
            self.eng.eval(matlab_extract, nargout=0)
        except Exception as e:
            diagnostics = self._read_output_extraction_diagnostics()
            self.last_output_extraction_diagnostics = diagnostics
            raise OutputKeyError(
                "Failed to extract outputs by canonical names from yout Dataset. "
                f"Requested keys = {keys}. MATLAB error: {e}. "
                + _format_output_extraction_diagnostics(diagnostics)
            ) from e

        diagnostics = self._read_output_extraction_diagnostics()
        self.last_output_extraction_diagnostics = diagnostics
        available_outputs = _flatten_strings(self.eng.workspace["AVAILABLE_OUTPUTS"])
        t = _flatten_numeric(self.eng.workspace["T_OUT"])

        if not t:
            raise OutputValidationError(
                "Time axis T_OUT is empty after extraction. "
                + _format_output_extraction_diagnostics(diagnostics)
            )

        signals: Dict[str, List[float]] = {}
        for key in keys:
            varname = f"OUT__{key}"
            try:
                values = _flatten_numeric(self.eng.workspace[varname])
            except Exception as e:
                raise OutputKeyError(
                    f'Output key "{key}" was requested but variable "{varname}" was not found '
                    f"after MATLAB extraction. Available outputs: {available_outputs}"
                ) from e

            _require_finite_nonempty(key, values)

            if len(values) != len(t):
                raise OutputValidationError(
                    f'Output "{key}" length {len(values)} does not match time length {len(t)}.'
                )

            signals[key] = values

        _require_finite_nonempty("time", t)

        return {
            "t": t,
            "signals": signals,
            "available_outputs": available_outputs,
            "diagnostics": diagnostics,
        }

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def run(
        self,
        J: float,
        D: float,
        keys: Optional[List[str]] = None,
        Xg: Optional[float] = None,
        SCR: Optional[float] = None,
        Xf: Optional[float] = None,
        P_ref: Optional[float] = None,
        E0: Optional[float] = None,
        Vg: Optional[float] = None,
        disturbance_time: Optional[float] = None,
        disturbance_mag: Optional[float] = None,
        sim_time: Optional[float] = None,
        max_step: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Run one real-model simulation.

        Step 7 rule:
          - Result schema is fixed.
          - Even if caller passes a subset of keys, saved result still contains
            all canonical signals: freq / voltage / P / Q.

        Example:
            result = api.run(
                J=0.10,
                D=2.0,
                Xg=0.15,
                disturbance_mag=0.05,
                disturbance_time=1.0,
                sim_time=5.0,
                keys=["freq", "voltage", "P", "Q"],
            )
        """
        validate_grid_strength_params(SCR=SCR, Xg=Xg)

        requested_keys = list(keys) if keys is not None else list(CANONICAL_SIGNAL_KEYS)

        allowed_keys = set(CANONICAL_SIGNAL_KEYS)
        bad_keys = [k for k in requested_keys if k not in allowed_keys]
        if bad_keys:
            raise OutputKeyError(
                f"Unsupported output keys: {bad_keys}. "
                f"Allowed keys are: {sorted(allowed_keys)}"
            )

        self._ensure_engine()

        meta = self._set_case_params(
            J=J,
            D=D,
            Xg=Xg,
            SCR=SCR,
            Xf=Xf,
            P_ref=P_ref,
            E0=E0,
            Vg=Vg,
            disturbance_time=disturbance_time,
            disturbance_mag=disturbance_mag,
            sim_time=sim_time,
        )

        max_step_value: Optional[float] = None
        if max_step is not None:
            max_step_value = _as_positive_float("max_step", max_step)
            try:
                self.eng.set_param(
                    self.model,
                    "MaxStep",
                    f"{max_step_value:.17g}",
                    nargout=0,
                )
            except Exception as e:
                raise ParameterError(
                    f"Failed to set Simulink MaxStep={max_step_value}. MATLAB error: {e}"
                ) from e

        t_sim_start = time.time()
        try:
            simOut = self.eng.sim(self.model, nargout=1)
        except Exception as e:
            raise SimulationRunError(
                f'Failed to run simulation for model "{self.model}". MATLAB error: {e}'
            ) from e
        t_sim_elapsed = time.time() - t_sim_start

        # Step 7: always extract and store the full canonical signal set
        extracted = self._extract_outputs_by_name(simOut, list(CANONICAL_SIGNAL_KEYS))

        result: Dict[str, Any] = {
            "meta": {
                "J": meta["J"],
                "D": meta["D"],
                "SCR": meta["SCR"],
                "Xg": meta["Xg"],
                "grid_strength_source": meta["grid_strength_source"],
                "scr_mapping_assumption": meta["scr_mapping_assumption"],
                "Xf": meta["Xf"],
                "P_ref": meta["P_ref"],
                "E0": meta["E0"],
                "Vg": meta["Vg"],
                "disturbance_mag": meta["disturbance_mag"],
                "disturbance_time": meta["disturbance_time"],
                "sim_time": meta["sim_time"],
                "delta0": meta["delta0"],
                "model": self.model,
                "project_dir": self.project_dir,
                "requested_keys": requested_keys,
                "stored_keys": list(CANONICAL_SIGNAL_KEYS),
                "available_outputs": extracted["available_outputs"],
                "output_extraction_diagnostics": extracted.get("diagnostics", {}),
                "t_start_matlab": self.t_start_matlab,
                "t_load_model": self.t_load_model,
                "t_sim": t_sim_elapsed,
                "max_step": max_step_value,
            },
            "t": extracted["t"],
            "signals": {
                "freq": extracted["signals"]["freq"],
                "voltage": extracted["signals"]["voltage"],
                "P": extracted["signals"]["P"],
                "Q": extracted["signals"]["Q"],
            },
        }

        validate_result_schema(result)
        return result


def main() -> None:
    project_dir = str(Path(__file__).resolve().parents[1])

    api = SimulinkAPI(project_dir=project_dir, model="phase2_min_vsm", start_matlab=True)
    try:
        result = api.run(
            J=0.10,
            D=2.0,
            Xg=0.15,
            disturbance_mag=0.05,
            disturbance_time=1.0,
            sim_time=5.0,
            keys=["freq", "voltage", "P", "Q"],
        )

        out_dir = Path(project_dir) / "results" / "raw"
        out_file = out_dir / make_case_filename(result)
        save_result_json(result, str(out_file))

        print("\n[sim_api.py] Real-model run successful.")
        print("Saved to:", out_file)
        print("Stored keys:", result["meta"]["stored_keys"])
        print("Time points:", len(result["t"]))

    finally:
        api.close()


if __name__ == "__main__":
    main()
