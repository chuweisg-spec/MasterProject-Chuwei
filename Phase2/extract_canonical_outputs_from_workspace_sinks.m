function extracted = extract_canonical_outputs_from_workspace_sinks(simOut, requiredNames)
%EXTRACT_CANONICAL_OUTPUTS_FROM_WORKSPACE_SINKS Read temporary To Workspace taps.
%
% Supports To Workspace SaveFormat values "Structure With Time" and
% "Timeseries". It returns only numeric arrays and diagnostics.

    if nargin < 2 || isempty(requiredNames)
        requiredNames = {'freq', 'voltage', 'P', 'Q'};
    end
    requiredNames = normalize_required_names(requiredNames);

    diagnostics = struct();
    diagnostics.source = 'temporary_to_workspace';
    diagnostics.required_names = requiredNames;
    diagnostics.variables = repmat(empty_variable_diag(), 1, numel(requiredNames));
    diagnostics.failure_reason = '';

    extracted = struct();
    extracted.t = [];
    extracted.signals = struct();
    extracted.available_outputs = cell(1, numel(requiredNames));
    extracted.source = 'temporary_to_workspace';

    messages = {};
    tRef = [];
    for i = 1:numel(requiredNames)
        name = requiredNames{i};
        variableName = ['CL_TMP_' name];
        [value, valueSource, readMessage] = read_workspace_sink_value(simOut, variableName);

        variableDiag = empty_variable_diag();
        variableDiag.signal_name = name;
        variableDiag.variable_name = variableName;
        variableDiag.read_source = valueSource;
        variableDiag.message = readMessage;

        if isempty(valueSource)
            variableDiag.status = 'missing';
            messages{end + 1} = sprintf('%s missing: %s', variableName, readMessage); %#ok<AGROW>
            diagnostics.variables(i) = variableDiag;
            continue;
        end

        variableDiag.value_class = class(value);
        [ok, t, data, formatName, parseMessage] = parse_workspace_sink_value(value);
        variableDiag.format = formatName;
        variableDiag.time_length = numel(t);
        variableDiag.data_length = numel(data);

        if ~ok
            variableDiag.status = 'invalid';
            variableDiag.message = parseMessage;
            messages{end + 1} = sprintf('%s invalid: %s', variableName, parseMessage); %#ok<AGROW>
            diagnostics.variables(i) = variableDiag;
            continue;
        end

        if isempty(t)
            variableDiag.status = 'empty_time';
            variableDiag.message = 'time vector is empty';
            messages{end + 1} = sprintf('%s has empty time vector.', variableName); %#ok<AGROW>
            diagnostics.variables(i) = variableDiag;
            continue;
        end

        if isempty(data)
            variableDiag.status = 'empty_data';
            variableDiag.message = 'signal data is empty';
            messages{end + 1} = sprintf('%s has empty data.', variableName); %#ok<AGROW>
            diagnostics.variables(i) = variableDiag;
            continue;
        end

        if numel(data) ~= numel(t)
            variableDiag.status = 'length_mismatch';
            variableDiag.message = sprintf( ...
                'data length %d does not match time length %d', ...
                numel(data), numel(t));
            messages{end + 1} = sprintf('%s length mismatch.', variableName); %#ok<AGROW>
            diagnostics.variables(i) = variableDiag;
            continue;
        end

        if isempty(tRef)
            tRef = t;
        elseif numel(tRef) ~= numel(t) || any(abs(tRef - t) > 1e-9)
            variableDiag.status = 'time_mismatch';
            variableDiag.message = 'time axis does not match previous signals';
            messages{end + 1} = sprintf('%s time axis mismatch.', variableName); %#ok<AGROW>
            diagnostics.variables(i) = variableDiag;
            continue;
        end

        variableDiag.status = 'success';
        variableDiag.message = '';
        diagnostics.variables(i) = variableDiag;
        extracted.signals.(name) = data;
        extracted.available_outputs{i} = variableName;
    end

    if ~isempty(messages)
        diagnostics.failure_reason = strjoin(messages, ' | ');
        extracted.diagnostics = diagnostics;
        assign_workspace_diagnostics(diagnostics);
        error('extract_canonical_outputs_from_workspace_sinks:ExtractionFailed', ...
            'Failed to extract temporary To Workspace outputs. Diagnostics: %s', ...
            safe_jsonencode(diagnostics));
    end

    if isempty(tRef)
        diagnostics.failure_reason = 'No common nonempty time vector was extracted.';
        extracted.diagnostics = diagnostics;
        assign_workspace_diagnostics(diagnostics);
        error('extract_canonical_outputs_from_workspace_sinks:EmptyTime', ...
            'No common nonempty time vector was extracted. Diagnostics: %s', ...
            safe_jsonencode(diagnostics));
    end

    extracted.t = tRef;
    diagnostics.failure_reason = '';
    extracted.diagnostics = diagnostics;
    assign_workspace_diagnostics(diagnostics);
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
        error('extract_canonical_outputs_from_workspace_sinks:InvalidRequiredNames', ...
            'requiredNames must be char, string, or cell array.');
    end
    names = reshape(names, 1, []);
end

function diag = empty_variable_diag()
    diag = struct();
    diag.signal_name = '';
    diag.variable_name = '';
    diag.read_source = '';
    diag.value_class = '';
    diag.format = '';
    diag.time_length = 0;
    diag.data_length = 0;
    diag.status = 'not_checked';
    diag.message = '';
end

function [value, source, message] = read_workspace_sink_value(simOut, variableName)
    value = [];
    source = '';
    message = '';

    try
        value = simOut.get(variableName);
        source = 'simOut';
        return;
    catch e
        message = e.message;
    end

    try
        existsInBase = evalin('base', sprintf('exist(''%s'', ''var'')', variableName));
        if existsInBase
            value = evalin('base', variableName);
            source = 'base';
            message = '';
        end
    catch e
        if isempty(message)
            message = e.message;
        else
            message = [message ' | base: ' e.message];
        end
    end
end

function [ok, t, data, formatName, message] = parse_workspace_sink_value(value)
    ok = false;
    t = [];
    data = [];
    formatName = class(value);
    message = '';

    try
        if isa(value, 'timeseries')
            formatName = 'timeseries';
            t = to_column(value.Time);
            data = to_column(value.Data);
            ok = true;
            return;
        end

        if isstruct(value)
            if isfield(value, 'time') && isfield(value, 'signals')
                formatName = 'Structure With Time';
                t = to_column(value.time);
                signals = value.signals;
                if isstruct(signals) && isfield(signals, 'values')
                    data = to_column(signals.values);
                    ok = true;
                    return;
                end
                message = 'Structure With Time is missing signals.values.';
                return;
            end

            if isfield(value, 'Time') && isfield(value, 'Data')
                formatName = 'struct_timeseries_like';
                t = to_column(value.Time);
                data = to_column(value.Data);
                ok = true;
                return;
            end

            message = 'Unsupported struct format.';
            return;
        end

        message = sprintf('Unsupported workspace sink value class: %s', class(value));
    catch e
        message = e.message;
    end
end

function out = to_column(value)
    out = squeeze(value);
    if ~isvector(out)
        out = out(:, 1);
    end
    out = out(:);
end

function text = safe_jsonencode(value)
    try
        text = jsonencode(value);
    catch
        text = '<diagnostics could not be JSON encoded>';
    end
end

function assign_workspace_diagnostics(diagnostics)
    assignin('base', 'LAST_TEMP_WORKSPACE_EXTRACTION_DIAGNOSTICS', diagnostics);
    assignin('base', 'LAST_TEMP_WORKSPACE_EXTRACTION_DIAGNOSTICS_JSON', ...
        diagnostics_json(diagnostics));
end

function text = diagnostics_json(value)
    try
        text = jsonencode(value);
    catch
        text = '{}';
    end
end
