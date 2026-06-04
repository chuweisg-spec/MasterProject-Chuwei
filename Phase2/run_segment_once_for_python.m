function [state_mode, t, freq, voltage, P, Q, source, diagnostics_json] = run_segment_once_for_python(model, segment_duration, initial_state_var, final_state_var, max_step)
%RUN_SEGMENT_ONCE_FOR_PYTHON Return Python-safe canonical segment outputs.
%
% This wrapper keeps SimulationOutput and nested diagnostics structs inside
% MATLAB. Python receives only numeric vectors and char arrays, avoiding
% MATLAB Engine marshalling failures for complex Simulink structs.

    if nargin < 5
        [~, state_mode, extracted] = run_segment_once( ...
            model, segment_duration, initial_state_var, final_state_var);
    else
        [~, state_mode, extracted] = run_segment_once( ...
            model, segment_duration, initial_state_var, final_state_var, max_step);
    end

    t = numeric_column(extracted.t, 't');
    freq = numeric_column(extracted.signals.freq, 'freq');
    voltage = numeric_column(extracted.signals.voltage, 'voltage');
    P = numeric_column(extracted.signals.P, 'P');
    Q = numeric_column(extracted.signals.Q, 'Q');

    source = '';
    if isfield(extracted, 'source')
        source = char(extracted.source);
    end

    diagnostics_json = '{}';
    if isfield(extracted, 'diagnostics')
        try
            diagnostics_json = jsonencode(extracted.diagnostics);
        catch
            diagnostics_json = '{}';
        end
    end
    assignin('base', 'LAST_SEGMENT_OUTPUT_EXTRACTION_DIAGNOSTICS_JSON', diagnostics_json);
    assignin('base', 'LAST_SEGMENT_OUTPUT_EXTRACTION_SOURCE', source);

    validate_vector_lengths(t, freq, voltage, P, Q);
    if isempty(source)
        error('run_segment_once_for_python:EmptySource', ...
            'Canonical output extraction source is empty.');
    end
end

function out = numeric_column(value, name)
    if ~isnumeric(value)
        error('run_segment_once_for_python:InvalidOutputType', ...
            'Canonical output "%s" must be numeric.', name);
    end
    out = value(:);
end

function validate_vector_lengths(t, freq, voltage, P, Q)
    names = {'t', 'freq', 'voltage', 'P', 'Q'};
    values = {t, freq, voltage, P, Q};
    expectedLength = numel(t);

    for i = 1:numel(values)
        if isempty(values{i})
            error('run_segment_once_for_python:EmptyOutput', ...
                'Canonical output "%s" is empty.', names{i});
        end
    end

    for i = 2:numel(values)
        if numel(values{i}) ~= expectedLength
            error('run_segment_once_for_python:LengthMismatch', ...
                'Canonical output "%s" length %d does not match t length %d.', ...
                names{i}, numel(values{i}), expectedLength);
        end
    end
end
