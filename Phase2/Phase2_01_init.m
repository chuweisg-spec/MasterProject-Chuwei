function params = Phase2_01_init()
%PHASE2_01_INIT Initialize default parameters for phase2_min_vsm
%
% Usage:
%   Phase2_01_init
%   params = Phase2_01_init()
%
% Notes:
% - This function writes parameters into the base workspace.
% - It does NOT use clear/clc, so it is safe to call from other functions.
% - delta0 is recomputed from the current default operating point.

    params = struct();

    %% Base settings
    params.f0 = 50;          % Hz
    params.Vg = 1.0;         % pu, infinite-bus voltage magnitude
    params.E0 = 1.0;         % pu, inverter internal voltage magnitude

    %% VSM parameters
    params.J = 0.05;         % reduced-order inertia-like parameter
    params.D = 1.0;          % damping coefficient

    %% Network parameters
    params.Xf = 0.15;        % pu, inverter/filter reactance
    params.Xg = 0.15;        % pu, grid reactance

    %% Operating point
    params.P_ref = 0.20;     % pu
    params.Q_ref = 0.0;      % placeholder, not used in first version

    %% Disturbance
    params.t_step = 1.0;     % s
    params.dP_load = 0.05;   % pu additional active-power demand after step

    %% Simulation
    params.sim_time = 5.0;   % s

    %% Initial condition
    Xtot = params.Xf + params.Xg;
    arg = params.P_ref * Xtot / (params.E0 * params.Vg);

    if abs(arg) >= 1
        error('Phase2_01_init:InvalidOperatingPoint', ...
            'Invalid operating point: |P_ref*(Xf+Xg)/(E0*Vg)| must be < 1.');
    end

    params.delta0 = asin(arg);   % rad

    %% Write to base workspace
    names = fieldnames(params);
    for i = 1:numel(names)
        assignin('base', names{i}, params.(names{i}));
    end

    fprintf('[Phase2_01_init] Default parameters loaded into base workspace.\n');
end