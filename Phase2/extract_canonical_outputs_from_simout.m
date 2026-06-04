function extracted = extract_canonical_outputs_from_simout(simOut, requiredNames)
%EXTRACT_CANONICAL_OUTPUTS_FROM_SIMOUT Extract plain canonical arrays in MATLAB.
%
% The caller receives only numeric arrays and structs. Simulink objects stay on
% the MATLAB side so Python does not need to round-trip SimulationOutput,
% Dataset, or timeseries objects.

    if nargin < 2 || isempty(requiredNames)
        requiredNames = {'freq', 'voltage', 'P', 'Q'};
    end
    requiredNames = normalize_required_names(requiredNames);

    [tout, toutInfo] = extract_tout(simOut);
    diagnostics = base_diagnostics(simOut, requiredNames, toutInfo);

    [ok, candidate, youtDiag] = try_extract_dataset( ...
        simOut, 'yout', requiredNames, tout);
    diagnostics.yout = youtDiag;
    if ok
        extracted = finalize_extracted(candidate, 'yout', diagnostics);
        return;
    end

    [ok, candidate, logsoutDiag] = try_extract_dataset( ...
        simOut, 'logsout', requiredNames, tout);
    diagnostics.logsout = logsoutDiag;
    if ok
        extracted = finalize_extracted(candidate, 'logsout', diagnostics);
        return;
    end

    diagnostics.source = 'none';
    diagnostics.failure_reason = sprintf( ...
        'yout: %s | logsout: %s', ...
        youtDiag.reason, logsoutDiag.reason);
    assign_canonical_diagnostics(diagnostics);
    error('extract_canonical_outputs_from_simout:ExtractionFailed', ...
        'Failed to extract canonical outputs. Diagnostics: %s', ...
        safe_jsonencode(diagnostics));
end

function names = normalize_required_names(requiredNames)
    if ischar(requiredNames)
        names = {char(requiredNames)};
    elseif isstring(requiredNames)
        names = cellstr(requiredNames);
    elseif iscell(requiredNames)
        names = cell(size(requiredNames));
        for i = 1:numel(requiredNames)
            names{i} = char(requiredNames{i});
        end
    else
        error('extract_canonical_outputs_from_simout:InvalidRequiredNames', ...
            'requiredNames must be char, string, or cell array.');
    end
    names = reshape(names, 1, []);
end

function diagnostics = base_diagnostics(simOut, requiredNames, toutInfo)
    diagnostics = struct();
    diagnostics.required_names = requiredNames;
    diagnostics.source = 'none';
    diagnostics.tout_length = toutInfo.length;
    diagnostics.tout_class = toutInfo.class;
    diagnostics.tout_error = toutInfo.error;
    diagnostics.stop_event = '';
    diagnostics.simulation_error_message = '';
    diagnostics.failure_reason = '';

    try
        metadata = simOut.SimulationMetadata;
        execution = metadata.ExecutionInfo;
        try
            diagnostics.stop_event = char(execution.StopEvent);
        catch
            diagnostics.stop_event = '';
        end
        try
            diagnostics.simulation_error_message = char(execution.ErrorMessage);
        catch
            diagnostics.simulation_error_message = '';
        end
    catch
    end
end

function [tout, info] = extract_tout(simOut)
    tout = [];
    info = struct('length', NaN, 'class', '', 'error', '');
    try
        value = simOut.get('tout');
        info.class = class(value);
        if isnumeric(value)
            tout = value(:);
        elseif isa(value, 'timeseries')
            tout = value.Time(:);
        else
            info.error = sprintf('tout class is %s', class(value));
        end
        info.length = numel(tout);
    catch e
        info.error = e.message;
    end
end

function [ok, extracted, diag] = try_extract_dataset( ...
    simOut, datasetName, requiredNames, tout)

    ok = false;
    extracted = empty_extracted(requiredNames);
    diag = empty_dataset_diagnostics(datasetName, requiredNames);

    try
        dataset = simOut.get(datasetName);
        diag.dataset_class = class(dataset);
        diag.exists = true;
    catch e
        diag.reason = e.message;
        return;
    end

    if ~isa(dataset, 'Simulink.SimulationData.Dataset')
        diag.reason = sprintf('%s is %s, not Simulink.SimulationData.Dataset.', ...
            datasetName, class(dataset));
        return;
    end

    n = numElements(dataset);
    diag.num_elements = n;
    names = cell(1, n);
    for i = 1:n
        element = dataset.getElement(i);
        names{i} = char(element.Name);
    end
    diag.element_names = names;
    extracted.available_outputs = names;

    messages = {};
    tRef = [];
    for k = 1:numel(requiredNames)
        name = requiredNames{k};
        detail = diag.requested_output_details(k);
        detail.name = name;

        elementIndex = find(strcmp(names, name), 1);
        if isempty(elementIndex)
            detail.status = 'missing';
            detail.message = sprintf('Required output "%s" is missing.', name);
            messages{end + 1} = detail.message; %#ok<AGROW>
            diag.requested_output_details(k) = detail;
            continue;
        end

        detail.found = true;
        element = dataset.getElement(elementIndex);
        values = element.Values;
        detail.values_class = class(values);
        if ~isa(values, 'timeseries')
            detail.status = 'invalid_values_class';
            detail.message = sprintf('Output "%s" Values is %s, not timeseries.', ...
                name, class(values));
            messages{end + 1} = detail.message; %#ok<AGROW>
            diag.requested_output_details(k) = detail;
            continue;
        end

        t = values.Time(:);
        data = values.Data;
        detail.time_length = numel(t);
        detail.data_length = numel(data);
        detail.time_source = 'Values.Time';

        if ~isvector(data)
            data = data(:, 1);
        end
        data = data(:);
        detail.data_length = numel(data);

        if isempty(data)
            detail.status = 'empty_data';
            detail.message = sprintf('Output "%s" has empty Values.Data.', name);
            messages{end + 1} = detail.message; %#ok<AGROW>
            diag.requested_output_details(k) = detail;
            continue;
        end

        if isempty(t)
            if ~isempty(tout) && numel(data) == numel(tout)
                t = tout;
                detail.time_length = numel(t);
                detail.time_source = 'simOut.tout';
            else
                detail.status = 'empty_time';
                detail.message = sprintf( ...
                    'Output "%s" has empty Values.Time and cannot use tout fallback.', ...
                    name);
                messages{end + 1} = detail.message; %#ok<AGROW>
                diag.requested_output_details(k) = detail;
                continue;
            end
        end

        if isempty(tRef)
            tRef = t;
        elseif numel(tRef) ~= numel(t) || any(abs(tRef - t) > 1e-9)
            detail.status = 'time_mismatch';
            detail.message = sprintf('Time axis mismatch for output "%s".', name);
            messages{end + 1} = detail.message; %#ok<AGROW>
            diag.requested_output_details(k) = detail;
            continue;
        end

        detail.status = 'success';
        detail.message = '';
        diag.requested_output_details(k) = detail;
        extracted.signals.(name) = data;
    end

    if ~isempty(messages)
        diag.reason = strjoin(messages, ' | ');
        return;
    end
    if isempty(tRef)
        diag.reason = 'No nonempty time axis was extracted.';
        return;
    end

    extracted.t = tRef;
    diag.reason = 'compatible';
    ok = true;
end

function extracted = empty_extracted(requiredNames)
    extracted = struct();
    extracted.t = [];
    extracted.signals = struct();
    for i = 1:numel(requiredNames)
        extracted.signals.(requiredNames{i}) = [];
    end
    extracted.available_outputs = {};
end

function diag = empty_dataset_diagnostics(datasetName, requiredNames)
    detail = repmat(struct( ...
        'name', '', ...
        'found', false, ...
        'values_class', '', ...
        'time_length', 0, ...
        'data_length', 0, ...
        'time_source', '', ...
        'status', 'not_checked', ...
        'message', ''), 1, numel(requiredNames));
    for i = 1:numel(requiredNames)
        detail(i).name = requiredNames{i};
    end

    diag = struct();
    diag.dataset_name = datasetName;
    diag.exists = false;
    diag.dataset_class = '';
    diag.num_elements = 0;
    diag.element_names = {};
    diag.requested_output_details = detail;
    diag.reason = '';
end

function extracted = finalize_extracted(candidate, source, diagnostics)
    diagnostics.source = source;
    diagnostics.failure_reason = '';

    extracted = candidate;
    extracted.source = source;
    extracted.diagnostics = diagnostics;
    assign_canonical_diagnostics(diagnostics);
end

function text = safe_jsonencode(value)
    try
        text = jsonencode(value);
    catch
        text = '<diagnostics could not be JSON encoded>';
    end
end

function assign_canonical_diagnostics(diagnostics)
    assignin('base', 'LAST_CANONICAL_EXTRACTION_DIAGNOSTICS', diagnostics);
    assignin('base', 'LAST_CANONICAL_EXTRACTION_DIAGNOSTICS_JSON', ...
        diagnostics_json(diagnostics));
end

function text = diagnostics_json(value)
    try
        text = jsonencode(value);
    catch
        text = '{}';
    end
end
