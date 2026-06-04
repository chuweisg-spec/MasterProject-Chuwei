function sensitivity_check()
%SENSITIVITY_CHECK Basic one-at-a-time sensitivity checks
%
% This script assumes:
%   1) Phase2_01_init has been run or is available
%   2) phase2_02_build has been run

    model = 'phase2_min_vsm';
    if ~exist([model '.slx'], 'file')
        error('sensitivity_check:ModelNotFound', ...
            'Model file not found. Run phase2_02_build first.');
    end

    % -------- Case group 1: vary J --------
    Phase2_01_init();
    casesJ = [0.02, 0.05, 0.10];
    resJ = cell(size(casesJ));

    for i = 1:numel(casesJ)
        set_case_params('J', casesJ(i));
        resJ{i} = run_case_once(false);
    end

    figure('Name', 'Sensitivity - J', 'Color', 'w');
    hold on;
    for i = 1:numel(casesJ)
        plot(resJ{i}.t, resJ{i}.signals.freq, 'LineWidth', 1.5, ...
            'DisplayName', sprintf('J = %.3f', casesJ(i)));
    end
    grid on;
    xlabel('Time (s)');
    ylabel('Frequency (Hz)');
    title('Sensitivity check: vary J only');
    legend('Location', 'best');
    hold off;

    % -------- Case group 2: vary D --------
    Phase2_01_init();
    casesD = [0.5, 1.0, 2.0];
    resD = cell(size(casesD));

    for i = 1:numel(casesD)
        set_case_params('D', casesD(i));
        resD{i} = run_case_once(false);
    end

    figure('Name', 'Sensitivity - D', 'Color', 'w');
    hold on;
    for i = 1:numel(casesD)
        plot(resD{i}.t, resD{i}.signals.freq, 'LineWidth', 1.5, ...
            'DisplayName', sprintf('D = %.3f', casesD(i)));
    end
    grid on;
    xlabel('Time (s)');
    ylabel('Frequency (Hz)');
    title('Sensitivity check: vary D only');
    legend('Location', 'best');
    hold off;

    % -------- Case group 3: vary Xg --------
    Phase2_01_init();
    casesXg = [0.10, 0.15, 0.40];
    resXg = cell(size(casesXg));

    for i = 1:numel(casesXg)
        set_case_params('Xg', casesXg(i));
        resXg{i} = run_case_once(false);
    end

    figure('Name', 'Sensitivity - Xg', 'Color', 'w');
    hold on;
    for i = 1:numel(casesXg)
        plot(resXg{i}.t, resXg{i}.signals.freq, 'LineWidth', 1.5, ...
            'DisplayName', sprintf('Xg = %.3f', casesXg(i)));
    end
    grid on;
    xlabel('Time (s)');
    ylabel('Frequency (Hz)');
    title('Sensitivity check: vary Xg only');
    legend('Location', 'best');
    hold off;

    % -------- print simple summary --------
    fprintf('\n=== Sensitivity summary: vary J ===\n');
    for i = 1:numel(casesJ)
        fprintf('J = %.3f | nadir = %.6f Hz | peak = %.6f Hz\n', ...
            casesJ(i), resJ{i}.metrics.freq_nadir, resJ{i}.metrics.freq_peak);
    end

    fprintf('\n=== Sensitivity summary: vary D ===\n');
    for i = 1:numel(casesD)
        fprintf('D = %.3f | nadir = %.6f Hz | peak = %.6f Hz\n', ...
            casesD(i), resD{i}.metrics.freq_nadir, resD{i}.metrics.freq_peak);
    end

    fprintf('\n=== Sensitivity summary: vary Xg ===\n');
    for i = 1:numel(casesXg)
        fprintf('Xg = %.3f | nadir = %.6f Hz | peak = %.6f Hz\n', ...
            casesXg(i), resXg{i}.metrics.freq_nadir, resXg{i}.metrics.freq_peak);
    end
    fprintf('\n');
end