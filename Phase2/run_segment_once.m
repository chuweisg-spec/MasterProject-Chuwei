function [simOut, state_mode, extracted] = run_segment_once(model, segment_duration, initial_state_var, final_state_var, max_step)
%RUN_SEGMENT_ONCE Run one closed-loop segment and save final Simulink state.
%
% This helper intentionally does not modify the VSM equations. It configures
% Simulink final-state save/load so the continuous states in Int_fdev and
% Int_delta are carried into the next segment while J,D can be updated between
% calls.

    if nargin < 1 || isempty(model)
        model = 'phase2_min_vsm';
    end
    if nargin < 2
        error('run_segment_once:MissingSegmentDuration', ...
            'segment_duration is required.');
    end
    if nargin < 3 || isempty(initial_state_var)
        initial_state_var = '';
    end
    if nargin < 4 || isempty(final_state_var)
        final_state_var = 'xClosedLoopFinalState';
    end
    if nargin < 5
        max_step = [];
    end

    validate_scalar_positive(segment_duration, 'segment_duration');
    if ~isempty(max_step)
        validate_scalar_positive(max_step, 'max_step');
    end

    if ~bdIsLoaded(model)
        load_system(model);
    end

    assignin('base', 'segment_duration', segment_duration);
    extracted = struct();
    requiredNames = {'freq', 'voltage', 'P', 'Q'};
    originalDirty = get_param(model, 'Dirty');
    cleanupObj = onCleanup( ...
        @() cleanup_temp_workspace_sinks(model, requiredNames, originalDirty));
    clear_temp_workspace_variables(requiredNames);

    set_param(model, ...
        'StartTime', '0', ...
        'StopTime', 'segment_duration', ...
        'SaveTime', 'on', ...
        'TimeSaveName', 'tout', ...
        'SaveOutput', 'on', ...
        'OutputSaveName', 'yout', ...
        'SaveFormat', 'Dataset', ...
        'ReturnWorkspaceOutputs', 'on', ...
        'LimitDataPoints', 'off', ...
        'Decimation', '1', ...
        'SignalLogging', 'on', ...
        'SignalLoggingName', 'logsout', ...
        'SaveFinalState', 'on', ...
        'FinalStateName', final_state_var);
    try
        set_param(model, 'OutputOption', 'RefineOutputTimes');
    catch
    end
    try
        set_param(model, 'Refine', '1');
    catch
    end
    enable_canonical_signal_logging(model);
    ws_diag = ensure_temp_workspace_sinks(model, requiredNames);

    if ~isempty(max_step)
        set_param(model, 'MaxStep', num2str(max_step, '%.17g'));
    end

    if ~isempty(initial_state_var)
        hasState = evalin('base', sprintf('exist(''%s'', ''var'')', initial_state_var));
        if ~hasState
            error('run_segment_once:InitialStateMissing', ...
                'Initial state variable "%s" does not exist in base workspace.', ...
                initial_state_var);
        end
        set_param(model, ...
            'LoadInitialState', 'on', ...
            'InitialState', initial_state_var);
        state_mode = 'simulink_final_state';
    else
        set_param(model, 'LoadInitialState', 'off');
        state_mode = 'simulink_initial_conditions';
    end

    simOut = sim(model);
    try
        extracted = extract_canonical_outputs_from_workspace_sinks( ...
            simOut, requiredNames);
        extracted.diagnostics.workspace_sink_setup = ws_diag;
        extracted.diagnostics.simulation = simulation_diagnostics(simOut);
    catch ws_error
        ws_extract_diag = read_base_diag('LAST_TEMP_WORKSPACE_EXTRACTION_DIAGNOSTICS');
        try
            extracted = extract_canonical_outputs_from_simout(simOut, requiredNames);
            extracted.diagnostics.workspace_sink_setup = ws_diag;
            extracted.diagnostics.workspace_sink_failure = ws_error.message;
            extracted.diagnostics.workspace_sink_extraction = ws_extract_diag;
            extracted.diagnostics.simulation = simulation_diagnostics(simOut);
        catch fallback_error
            fallback_diag = read_base_diag('LAST_CANONICAL_EXTRACTION_DIAGNOSTICS');
            combined = struct();
            combined.workspace_sink_setup = ws_diag;
            combined.workspace_sink_extraction = ws_extract_diag;
            combined.workspace_sink_error = ws_error.message;
            combined.yout_logsout_extraction = fallback_diag;
            combined.yout_logsout_error = fallback_error.message;
            combined.simulation = simulation_diagnostics(simOut);
            assign_segment_diagnostics(combined);
            error('run_segment_once:CanonicalOutputExtractionFailed', ...
                ['Temporary To Workspace and yout/logsout extraction both failed. ' ...
                 'Diagnostics: %s'], safe_jsonencode(combined));
        end
    end

    if isfield(extracted, 'diagnostics')
        assign_segment_diagnostics(extracted.diagnostics);
    end

    try
        xFinal = simOut.get(final_state_var);
    catch e
        error('run_segment_once:FinalStateMissing', ...
            'Simulation did not return final state "%s": %s', ...
            final_state_var, e.message);
    end

    assignin('base', final_state_var, xFinal);
end

function clear_temp_workspace_variables(requiredNames)
    for i = 1:numel(requiredNames)
        variableName = ['CL_TMP_' requiredNames{i}];
        evalin('base', sprintf('if exist(''%s'', ''var''), clear(''%s''); end', ...
            variableName, variableName));
    end
end

function enable_canonical_signal_logging(model)
    names = {'freq', 'voltage', 'P', 'Q'};
    for i = 1:numel(names)
        lineHandles = find_system( ...
            model, ...
            'FindAll', 'on', ...
            'Type', 'line', ...
            'Name', names{i});
        for j = 1:numel(lineHandles)
            try
                set_param(lineHandles(j), 'DataLogging', 'on');
            catch
            end
            try
                set_param(lineHandles(j), 'DataLoggingNameMode', 'SignalName');
            catch
            end
        end
    end
end

function diagnostics = read_base_diag(name)
    diagnostics = struct();
    try
        existsInBase = evalin('base', sprintf('exist(''%s'', ''var'')', name));
        if existsInBase
            diagnostics = evalin('base', name);
        end
    catch
    end
end

function diagnostics = simulation_diagnostics(simOut)
    diagnostics = struct();
    diagnostics.tout_length = NaN;
    diagnostics.tout_class = '';
    diagnostics.stop_event = '';
    diagnostics.simulation_error_message = '';
    try
        tout = simOut.get('tout');
        diagnostics.tout_class = class(tout);
        diagnostics.tout_length = numel(tout);
    catch e
        diagnostics.tout_error = e.message;
    end
    try
        metadata = simOut.SimulationMetadata;
        execution = metadata.ExecutionInfo;
        try
            diagnostics.stop_event = char(execution.StopEvent);
        catch
        end
        try
            diagnostics.simulation_error_message = char(execution.ErrorMessage);
        catch
        end
    catch
    end
end

function text = safe_jsonencode(value)
    try
        text = jsonencode(value);
    catch
        text = '<diagnostics could not be JSON encoded>';
    end
end

function assign_segment_diagnostics(diagnostics)
    assignin('base', 'LAST_SEGMENT_OUTPUT_EXTRACTION_DIAGNOSTICS', diagnostics);
    assignin('base', 'LAST_SEGMENT_OUTPUT_EXTRACTION_DIAGNOSTICS_JSON', ...
        diagnostics_json(diagnostics));
end

function text = diagnostics_json(value)
    try
        text = jsonencode(value);
    catch
        text = '{}';
    end
end

function validate_scalar_positive(x, name)
    if ~isscalar(x) || ~isnumeric(x) || ~isfinite(x) || x <= 0
        error('run_segment_once:InvalidValue', ...
            '%s must be a finite numeric scalar > 0.', name);
    end
end
