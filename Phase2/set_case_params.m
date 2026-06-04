function params = set_case_params(varargin)
%SET_CASE_PARAMS Unified parameter entry for phase2_min_vsm
%
% Usage examples:
%   set_case_params('J', 0.10, 'D', 1.5, 'Xg', 0.30)
%   set_case_params('disturbance_mag', 0.08, 'disturbance_time', 1.2)
%   p = set_case_params();   % return current/default parameter struct
%
% Notes:
% - This helper writes parameters into the base workspace.
% - Current reduced-order model uses Xg as grid-strength parameter.
% - SCR is an external grid-strength input mapped to internal Xg when used.

    % ---------- read current values if they already exist ----------
    params = struct();

    params.f0      = read_or_default('f0',      50);
    params.Vg      = read_or_default('Vg',      1.0);
    params.E0      = read_or_default('E0',      1.0);

    params.J       = read_or_default('J',       0.05);
    params.D       = read_or_default('D',       1.0);

    params.Xf      = read_or_default('Xf',      0.15);
    params.Xg      = read_or_default('Xg',      0.15);
    params.SCR     = [];
    params.grid_strength_source = 'Xg';
    params.scr_mapping_assumption = '';

    params.P_ref   = read_or_default('P_ref',   0.20);
    params.Q_ref   = read_or_default('Q_ref',   0.0);

    params.t_step  = read_or_default('t_step',  1.0);
    params.dP_load = read_or_default('dP_load', 0.05);

    params.sim_time = read_or_default('sim_time', 5.0);

    % ---------- parse name-value inputs ----------
    if mod(nargin, 2) ~= 0
        error('set_case_params:InputsMustBeNameValue', ...
            'Inputs must be provided as name-value pairs.');
    end

    scr_was_provided = false;
    xg_was_provided = false;

    for k = 1:2:nargin
        name = varargin{k};
        value = varargin{k+1};

        if ~ischar(name) && ~isstring(name)
            error('set_case_params:InvalidName', ...
                'Parameter names must be char or string.');
        end

        key = lower(strtrim(string(name)));

        switch key
            case "j"
                params.J = value;

            case "d"
                params.D = value;

            case "xg"
                params.Xg = value;
                xg_was_provided = true;

            case "xf"
                params.Xf = value;

            case "p_ref"
                params.P_ref = value;

            case "q_ref"
                params.Q_ref = value;

            case "f0"
                params.f0 = value;

            case "e0"
                params.E0 = value;

            case "vg"
                params.Vg = value;

            case "scr"
                params.SCR = value;
                scr_was_provided = true;

            case {"t_step", "disturbance_time", "dist_t"}
                params.t_step = value;

            case {"dp_load", "disturbance_mag", "dist_mag"}
                params.dP_load = value;

            case "sim_time"
                params.sim_time = value;

            otherwise
                error('set_case_params:UnknownParameter', ...
                    'Unknown parameter name: %s', name);
        end
    end

    if scr_was_provided && xg_was_provided
        error('set_case_params:AmbiguousGridStrength', ...
            ['SCR and Xg were both explicitly provided. ', ...
             'Provide only SCR for external grid strength, or only Xg for direct internal reactance.']);
    end

    % ---------- validation ----------
    validate_scalar_positive(params.f0, 'f0');
    validate_scalar_positive(params.Vg, 'Vg');
    validate_scalar_positive(params.E0, 'E0');

    validate_scalar_positive(params.J, 'J');
    validate_scalar_nonnegative(params.D, 'D');

    validate_scalar_positive(params.Xf, 'Xf');

    if scr_was_provided
        validate_scalar_positive(params.SCR, 'SCR');
        params.Xg = params.Vg^2 / params.SCR;  % S_base = 1.0 pu
        params.grid_strength_source = 'SCR';
        params.scr_mapping_assumption = ...
            'Reduced per-unit model: S_base=1.0 pu, Xg = Vg^2 / SCR';
    else
        params.SCR = [];
        params.grid_strength_source = 'Xg';
        params.scr_mapping_assumption = '';
    end

    validate_scalar_positive(params.Xg, 'Xg');

    validate_scalar(params.P_ref, 'P_ref');
    validate_scalar(params.Q_ref, 'Q_ref');

    validate_scalar_nonnegative(params.t_step, 't_step');
    validate_scalar_nonnegative(params.dP_load, 'dP_load');
    validate_scalar_positive(params.sim_time, 'sim_time');

    % ---------- recompute delta0 ----------
    Xtot = params.Xf + params.Xg;
    arg = params.P_ref * Xtot / (params.E0 * params.Vg);

    if abs(arg) >= 1
        error('set_case_params:InvalidOperatingPoint', ...
            ['Invalid operating point after parameter update. ', ...
             '|P_ref*(Xf+Xg)/(E0*Vg)| must be < 1, but got %.6f.'], arg);
    end

    params.delta0 = asin(arg);

    % ---------- write all values to base workspace ----------
    names = fieldnames(params);
    for i = 1:numel(names)
        assignin('base', names{i}, params.(names{i}));
    end

    % ---------- console summary ----------
    fprintf('\n[set_case_params] Updated parameters:\n');
    fprintf('  J       = %.6f\n', params.J);
    fprintf('  D       = %.6f\n', params.D);
    fprintf('  Xf      = %.6f\n', params.Xf);
    fprintf('  Xg      = %.6f\n', params.Xg);
    if strcmp(params.grid_strength_source, 'SCR')
        fprintf('  SCR     = %.6f\n', params.SCR);
    end
    fprintf('  grid_strength_source = %s\n', params.grid_strength_source);
    fprintf('  P_ref   = %.6f\n', params.P_ref);
    fprintf('  E0      = %.6f\n', params.E0);
    fprintf('  Vg      = %.6f\n', params.Vg);
    fprintf('  t_step  = %.6f\n', params.t_step);
    fprintf('  dP_load = %.6f\n', params.dP_load);
    fprintf('  sim_time= %.6f\n', params.sim_time);
    fprintf('  delta0  = %.6f rad\n\n', params.delta0);
end

% -------------------------------------------------------------------------
function value = read_or_default(varname, defaultValue)
    if evalin('base', sprintf('exist(''%s'', ''var'')', varname))
        value = evalin('base', varname);
    else
        value = defaultValue;
    end
end

function validate_scalar(x, name)
    if ~isscalar(x) || ~isnumeric(x) || ~isfinite(x)
        error('set_case_params:InvalidValue', ...
            '%s must be a finite numeric scalar.', name);
    end
end

function validate_scalar_positive(x, name)
    validate_scalar(x, name);
    if x <= 0
        error('set_case_params:InvalidValue', ...
            '%s must be > 0.', name);
    end
end

function validate_scalar_nonnegative(x, name)
    validate_scalar(x, name);
    if x < 0
        error('set_case_params:InvalidValue', ...
            '%s must be >= 0.', name);
    end
end
