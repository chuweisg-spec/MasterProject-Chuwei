function result = run_case_once(doPlot)
%RUN_CASE_ONCE Run one simulation case for phase2_min_vsm
%
% Step 4 version:
% - Read outputs by canonical names from yout Dataset
% - Verify a common time axis for freq / voltage / P / Q
%
% Usage:
%   result = run_case_once();
%   result = run_case_once(true);
%   result = run_case_once(false);

    if nargin < 1
        doPlot = true;
    end

    model = 'phase2_min_vsm';

    if ~exist([model '.slx'], 'file')
        error('run_case_once:ModelNotFound', ...
            'Model file "%s.slx" not found. Run phase2_02_build first.', model);
    end

    if ~bdIsLoaded(model)
        load_system(model);
    end

    simOut = sim(model);
    yout = simOut.get('yout');

    [t, signals, availableNames] = read_named_yout_dataset(yout, {'freq','voltage','P','Q'});

    result = struct();
    result.meta = struct();
    result.meta.J        = evalin('base', 'J');
    result.meta.D        = evalin('base', 'D');
    result.meta.Xf       = evalin('base', 'Xf');
    result.meta.Xg       = evalin('base', 'Xg');
    result.meta.P_ref    = evalin('base', 'P_ref');
    result.meta.E0       = evalin('base', 'E0');
    result.meta.Vg       = evalin('base', 'Vg');
    result.meta.t_step   = evalin('base', 't_step');
    result.meta.dP_load  = evalin('base', 'dP_load');
    result.meta.sim_time = evalin('base', 'sim_time');
    result.meta.delta0   = evalin('base', 'delta0');
    result.meta.model    = model;
    result.meta.available_output_names = availableNames;

    result.t = t;
    result.signals = signals;

    result.metrics = compute_basic_metrics(result.t, result.signals.freq, result.meta.t_step);

    if doPlot
        figure('Name', 'phase2_min_vsm results', 'Color', 'w');

        subplot(2,2,1);
        plot(result.t, result.signals.freq, 'LineWidth', 1.5);
        grid on;
        xlabel('Time (s)');
        ylabel('Frequency (Hz)');
        title(sprintf('Frequency | J=%.3f, D=%.3f, Xg=%.3f', ...
            result.meta.J, result.meta.D, result.meta.Xg));

        subplot(2,2,2);
        plot(result.t, result.signals.voltage, 'LineWidth', 1.5);
        grid on;
        xlabel('Time (s)');
        ylabel('Voltage (pu)');
        title('PCC Voltage');

        subplot(2,2,3);
        plot(result.t, result.signals.P, 'LineWidth', 1.5);
        grid on;
        xlabel('Time (s)');
        ylabel('Active Power (pu)');
        title('Active Power');

        subplot(2,2,4);
        plot(result.t, result.signals.Q, 'LineWidth', 1.5);
        grid on;
        xlabel('Time (s)');
        ylabel('Reactive Power (pu)');
        title('Reactive Power');
    end

    fprintf('[run_case_once] Done.\n');
    fprintf('  outputs by name: freq, voltage, P, Q\n');
    fprintf('  freq nadir = %.6f Hz\n', result.metrics.freq_nadir);
    fprintf('  freq peak  = %.6f Hz\n', result.metrics.freq_peak);
    fprintf('  min after disturbance time = %.6f s\n\n', result.metrics.nadir_time);
end

% -------------------------------------------------------------------------
function [t, signals, availableNames] = read_named_yout_dataset(yout, requiredNames)
    if ~isa(yout, 'Simulink.SimulationData.Dataset')
        error('run_case_once:UnexpectedYoutType', ...
            'Expected yout to be Simulink.SimulationData.Dataset, but got %s.', class(yout));
    end

    n = numElements(yout);
    availableNames = cell(1, n);

    dataMap = containers.Map('KeyType', 'char', 'ValueType', 'any');

    for i = 1:n
        el = yout.getElement(i);
        name = char(string(el.Name));
        availableNames{i} = name;

        vals = el.Values;
        if ~isa(vals, 'timeseries')
            error('run_case_once:UnexpectedElementType', ...
                'Output "%s" is not a timeseries.', name);
        end

        tmp.t = to_column(vals.Time);
        tmp.data = to_column(vals.Data);
        dataMap(name) = tmp;
    end

    signals = struct();
    t = [];

    for i = 1:numel(requiredNames)
        req = requiredNames{i};

        if ~isKey(dataMap, req)
            error('run_case_once:MissingRequiredOutput', ...
                'Required output "%s" not found in yout. Available outputs: %s', ...
                req, strjoin(availableNames, ', '));
        end

        entry = dataMap(req);

        if isempty(t)
            t = entry.t;
        else
            if numel(t) ~= numel(entry.t) || max(abs(t - entry.t)) > 1e-9
                error('run_case_once:TimeAxisMismatch', ...
                    'Output "%s" does not share the same time axis as previous outputs.', req);
            end
        end

        signals.(req) = entry.data;
    end
end

function x = to_column(x)
    x = squeeze(x);
    if isrow(x)
        x = x.';
    end
end

function metrics = compute_basic_metrics(t, f, t_step)
    metrics = struct();

    idx_after = find(t >= t_step);
    if isempty(idx_after)
        metrics.freq_nadir = NaN;
        metrics.freq_peak = NaN;
        metrics.nadir_time = NaN;
        metrics.peak_time = NaN;
        return;
    end

    t2 = t(idx_after);
    f2 = f(idx_after);

    [metrics.freq_nadir, idx_min] = min(f2);
    [metrics.freq_peak,  idx_max] = max(f2);

    metrics.nadir_time = t2(idx_min);
    metrics.peak_time  = t2(idx_max);
end