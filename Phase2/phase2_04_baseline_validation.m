function phase2_04_baseline_validation()
%PHASE2_04_BASELINE_VALIDATION
% Step 6: two baseline-case validations for the real minimal model.
%
% Goal:
%   Case A: fixed J,D, compare strong grid vs weak grid
%   Case B: fixed grid strength, compare different J and different D
%
% Deliverables:
%   1) strong vs weak grid: frequency
%   2) strong vs weak grid: voltage
%   3) different J: frequency
%   4) different D: frequency
%
% Dependencies:
%   - Phase2_01_init.m
%   - phase2_02_build.m
%   - set_case_params.m
%   - run_case_once.m

    model = 'phase2_min_vsm';
    if ~exist([model '.slx'], 'file')
        error('phase2_04_baseline_validation:ModelNotFound', ...
            'Model file not found. Run phase2_02_build first.');
    end

    % ---------------------------------------------------------------------
    % Baseline setup
    % ---------------------------------------------------------------------
    Phase2_01_init();

    % For clearer differences in Step 6, use a moderate disturbance.
    % You can reduce this back to 0.02 later if needed.
    baseDisturbanceMag = 0.05;
    baseDisturbanceTime = 1.0;
    baseSimTime = 5.0;

    % Case A: fixed J,D, compare grid strength
    J_caseA = 0.05;
    D_caseA = 1.0;
    Xg_strong = 0.10;
    Xg_weak   = 0.40;

    % Case B1: fixed grid strength, compare J
    Xg_caseB = 0.15;
    D_fixed_for_J = 1.0;
    J_list = [0.02, 0.05, 0.10];

    % Case B2: fixed grid strength, compare D
    J_fixed_for_D = 0.05;
    D_list = [0.5, 1.0, 2.0];

    % ---------------------------------------------------------------------
    % Case A: strong grid vs weak grid
    % ---------------------------------------------------------------------
    Phase2_01_init();
    set_case_params( ...
        'J', J_caseA, ...
        'D', D_caseA, ...
        'Xg', Xg_strong, ...
        'disturbance_mag', baseDisturbanceMag, ...
        'disturbance_time', baseDisturbanceTime, ...
        'sim_time', baseSimTime);
    res_strong = run_case_once(false);

    Phase2_01_init();
    set_case_params( ...
        'J', J_caseA, ...
        'D', D_caseA, ...
        'Xg', Xg_weak, ...
        'disturbance_mag', baseDisturbanceMag, ...
        'disturbance_time', baseDisturbanceTime, ...
        'sim_time', baseSimTime);
    res_weak = run_case_once(false);

    % Figure 1: strong vs weak grid - frequency
    figure('Name', 'Step6_CaseA_Frequency', 'Color', 'w');
    plot(res_strong.t, res_strong.signals.freq, 'LineWidth', 1.8, ...
        'DisplayName', sprintf('Strong grid (Xg = %.2f)', Xg_strong));
    hold on;
    plot(res_weak.t, res_weak.signals.freq, 'LineWidth', 1.8, ...
        'DisplayName', sprintf('Weak grid (Xg = %.2f)', Xg_weak));
    grid on;
    xlabel('Time (s)');
    ylabel('Frequency (Hz)');
    title(sprintf('Case A: Strong grid vs Weak grid | Frequency | J=%.2f, D=%.2f', J_caseA, D_caseA));
    legend('Location', 'best');
    hold off;

    % Figure 2: strong vs weak grid - voltage
    figure('Name', 'Step6_CaseA_Voltage', 'Color', 'w');
    plot(res_strong.t, res_strong.signals.voltage, 'LineWidth', 1.8, ...
        'DisplayName', sprintf('Strong grid (Xg = %.2f)', Xg_strong));
    hold on;
    plot(res_weak.t, res_weak.signals.voltage, 'LineWidth', 1.8, ...
        'DisplayName', sprintf('Weak grid (Xg = %.2f)', Xg_weak));
    grid on;
    xlabel('Time (s)');
    ylabel('Voltage (pu)');
    title(sprintf('Case A: Strong grid vs Weak grid | Voltage | J=%.2f, D=%.2f', J_caseA, D_caseA));
    legend('Location', 'best');
    hold off;

    % ---------------------------------------------------------------------
    % Case B1: fixed grid strength, compare J
    % ---------------------------------------------------------------------
    resJ = cell(size(J_list));
    for i = 1:numel(J_list)
        Phase2_01_init();
        set_case_params( ...
            'J', J_list(i), ...
            'D', D_fixed_for_J, ...
            'Xg', Xg_caseB, ...
            'disturbance_mag', baseDisturbanceMag, ...
            'disturbance_time', baseDisturbanceTime, ...
            'sim_time', baseSimTime);
        resJ{i} = run_case_once(false);
    end

    % Figure 3: different J - frequency
    figure('Name', 'Step6_CaseB_J_Frequency', 'Color', 'w');
    hold on;
    for i = 1:numel(J_list)
        plot(resJ{i}.t, resJ{i}.signals.freq, 'LineWidth', 1.8, ...
            'DisplayName', sprintf('J = %.3f', J_list(i)));
    end
    grid on;
    xlabel('Time (s)');
    ylabel('Frequency (Hz)');
    title(sprintf('Case B: Different J | Frequency | Xg=%.2f, D=%.2f', Xg_caseB, D_fixed_for_J));
    legend('Location', 'best');
    hold off;

    % ---------------------------------------------------------------------
    % Case B2: fixed grid strength, compare D
    % ---------------------------------------------------------------------
    resD = cell(size(D_list));
    for i = 1:numel(D_list)
        Phase2_01_init();
        set_case_params( ...
            'J', J_fixed_for_D, ...
            'D', D_list(i), ...
            'Xg', Xg_caseB, ...
            'disturbance_mag', baseDisturbanceMag, ...
            'disturbance_time', baseDisturbanceTime, ...
            'sim_time', baseSimTime);
        resD{i} = run_case_once(false);
    end

    % Figure 4: different D - frequency
    figure('Name', 'Step6_CaseB_D_Frequency', 'Color', 'w');
    hold on;
    for i = 1:numel(D_list)
        plot(resD{i}.t, resD{i}.signals.freq, 'LineWidth', 1.8, ...
            'DisplayName', sprintf('D = %.3f', D_list(i)));
    end
    grid on;
    xlabel('Time (s)');
    ylabel('Frequency (Hz)');
    title(sprintf('Case B: Different D | Frequency | Xg=%.2f, J=%.2f', Xg_caseB, J_fixed_for_D));
    legend('Location', 'best');
    hold off;

    % ---------------------------------------------------------------------
    % Console summary
    % ---------------------------------------------------------------------
    fprintf('\n============================================================\n');
    fprintf('Step 6 baseline validation summary\n');
    fprintf('============================================================\n');

    fprintf('\nCase A: Strong grid vs Weak grid\n');
    fprintf('  Strong grid | Xg = %.3f | nadir = %.6f Hz | peak = %.6f Hz | nadir time = %.6f s\n', ...
        Xg_strong, res_strong.metrics.freq_nadir, res_strong.metrics.freq_peak, res_strong.metrics.nadir_time);
    fprintf('  Weak grid   | Xg = %.3f | nadir = %.6f Hz | peak = %.6f Hz | nadir time = %.6f s\n', ...
        Xg_weak, res_weak.metrics.freq_nadir, res_weak.metrics.freq_peak, res_weak.metrics.nadir_time);

    fprintf('\nCase B1: Different J (fixed Xg = %.3f, D = %.3f)\n', Xg_caseB, D_fixed_for_J);
    for i = 1:numel(J_list)
        fprintf('  J = %.3f | nadir = %.6f Hz | peak = %.6f Hz | nadir time = %.6f s\n', ...
            J_list(i), resJ{i}.metrics.freq_nadir, resJ{i}.metrics.freq_peak, resJ{i}.metrics.nadir_time);
    end

    fprintf('\nCase B2: Different D (fixed Xg = %.3f, J = %.3f)\n', Xg_caseB, J_fixed_for_D);
    for i = 1:numel(D_list)
        fprintf('  D = %.3f | nadir = %.6f Hz | peak = %.6f Hz | nadir time = %.6f s\n', ...
            D_list(i), resD{i}.metrics.freq_nadir, resD{i}.metrics.freq_peak, resD{i}.metrics.nadir_time);
    end

    fprintf('\nInterpretation guide:\n');
    fprintf('  - Case A should show visible differences between strong and weak grid responses.\n');
    fprintf('  - In Case B1, changing J should affect the initial frequency dip / response speed.\n');
    fprintf('  - In Case B2, changing D should affect oscillation and recovery behavior.\n');
    fprintf('============================================================\n\n');
end