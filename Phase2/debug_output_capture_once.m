function debug_output_capture_once()
%DEBUG_OUTPUT_CAPTURE_ONCE Inspect one segment's output capture path.
%
% Diagnostic only. This does not change physical equations and does not save
% the model.

    model = 'phase2_min_vsm';
    SCR = 2;
    disturbance_mag = 0.05;
    J = 0.02;
    D = 0.5;
    disturbance_time = 1.0;
    segment_start_time = 0.0;
    segment_duration = 0.5;
    max_step = 0.01;
    loadedByScript = false;

    if ~exist([model '.slx'], 'file')
        error('debug_output_capture_once:ModelNotFound', ...
            'Model file "%s.slx" not found. Run phase2_02_build first.', model);
    end
    if ~bdIsLoaded(model)
        load_system(model);
        loadedByScript = true;
    end
    closeObj = onCleanup(@() close_debug_model(model, loadedByScript));

    set_case_params( ...
        'J', J, ...
        'D', D, ...
        'SCR', SCR, ...
        'disturbance_time', disturbance_time, ...
        'disturbance_mag', disturbance_mag, ...
        'sim_time', segment_duration);
    set_segment_params( ...
        model, ...
        J, ...
        D, ...
        SCR, ...
        disturbance_mag, ...
        disturbance_time, ...
        segment_start_time, ...
        segment_duration);

    [simOut, state_mode, extracted] = run_segment_once( ...
        model, segment_duration, '', 'xClosedLoopFinalState', max_step);

    fprintf('\n[debug_output_capture_once]\n');
    fprintf('state_mode: %s\n', state_mode);
    fprintf('extraction source: %s\n', char(extracted.source));

    try
        tout = simOut.get('tout');
        fprintf('len(tout): %d\n', numel(tout));
    catch e
        fprintf('len(tout): unavailable (%s)\n', e.message);
    end

    print_dataset_lengths(simOut, 'yout');
    print_temp_workspace_lengths(extracted);
    print_signal_edges(extracted);
end

function print_dataset_lengths(simOut, datasetName)
    fprintf('\n%s diagnostics:\n', datasetName);
    try
        dataset = simOut.get(datasetName);
    catch e
        fprintf('  unavailable: %s\n', e.message);
        return;
    end
    if ~isa(dataset, 'Simulink.SimulationData.Dataset')
        fprintf('  class: %s\n', class(dataset));
        return;
    end
    for i = 1:numElements(dataset)
        element = dataset.getElement(i);
        name = char(element.Name);
        values = element.Values;
        if isa(values, 'timeseries')
            timeLength = numel(values.Time);
            dataLength = numel(values.Data);
        else
            timeLength = NaN;
            dataLength = NaN;
        end
        fprintf('  %s: Time=%g Data=%g ValuesClass=%s\n', ...
            name, timeLength, dataLength, class(values));
    end
end

function close_debug_model(model, loadedByScript)
    if loadedByScript && bdIsLoaded(model)
        close_system(model, 0);
    end
end

function print_temp_workspace_lengths(extracted)
    fprintf('\ntemporary To Workspace diagnostics:\n');
    diagnostics = extracted.diagnostics;
    if ~isfield(diagnostics, 'variables')
        fprintf('  no variable diagnostics present\n');
        return;
    end
    variables = diagnostics.variables;
    for i = 1:numel(variables)
        row = variables(i);
        fprintf('  %s (%s): Time=%g Data=%g status=%s source=%s\n', ...
            row.signal_name, ...
            row.variable_name, ...
            row.time_length, ...
            row.data_length, ...
            row.status, ...
            row.read_source);
    end
end

function print_signal_edges(extracted)
    fprintf('\nfirst/last canonical values:\n');
    names = {'freq', 'voltage', 'P', 'Q'};
    for i = 1:numel(names)
        name = names{i};
        values = extracted.signals.(name);
        if isempty(values)
            fprintf('  %s: empty\n', name);
        else
            fprintf('  %s: first=%.12g last=%.12g length=%d\n', ...
                name, values(1), values(end), numel(values));
        end
    end
end
