function diagnostics = ensure_temp_workspace_sinks(model, requiredNames)
%ENSURE_TEMP_WORKSPACE_SINKS Add temporary To Workspace taps for outputs.
%
% The taps are added in memory only. They branch from the source port feeding
% the existing top-level Outport blocks and do not alter the original signal
% path. This helper intentionally does not save the model.

    if nargin < 1 || isempty(model)
        model = 'phase2_min_vsm';
    end
    if nargin < 2 || isempty(requiredNames)
        requiredNames = {'freq', 'voltage', 'P', 'Q'};
    end
    requiredNames = normalize_required_names(requiredNames);

    if ~bdIsLoaded(model)
        load_system(model);
    end

    diagnostics = struct();
    diagnostics.model = model;
    diagnostics.required_names = requiredNames;
    diagnostics.added_blocks = repmat(empty_row(), 1, numel(requiredNames));

    for i = 1:numel(requiredNames)
        name = requiredNames{i};
        blockName = ['__CL_TMP_WS_' name];
        blockPath = [model '/' blockName];
        variableName = ['CL_TMP_' name];
        row = empty_row();
        row.signal_name = name;
        row.block_path = blockPath;
        row.variable_name = variableName;

        remove_stale_block(blockPath);

        outportPath = [model '/' name];
        if ~block_exists(outportPath)
            row.status = 'failed';
            row.message = ['Top-level Outport not found: ' outportPath];
            diagnostics.added_blocks(i) = row;
            continue;
        end

        try
            outportHandles = get_param(outportPath, 'PortHandles');
            inputLine = get_param(outportHandles.Inport(1), 'Line');
            if inputLine < 0
                error('ensure_temp_workspace_sinks:UnconnectedOutport', ...
                    'Outport "%s" has no input line.', name);
            end
            sourcePort = get_param(inputLine, 'SrcPortHandle');
            sourceBlock = get_param(sourcePort, 'Parent');
            sourcePortNumber = get_param(sourcePort, 'PortNumber');

            add_block('simulink/Sinks/To Workspace', blockPath, ...
                'VariableName', variableName, ...
                'Position', [1180, 80 + 45 * (i - 1), 1280, 110 + 45 * (i - 1)]);
            saveFormat = configure_to_workspace_block(blockPath);
            sinkHandles = get_param(blockPath, 'PortHandles');
            add_line(model, sourcePort, sinkHandles.Inport(1), 'autorouting', 'on');

            row.status = 'added';
            row.message = '';
            row.source_block = char(sourceBlock);
            row.source_port = sourcePortNumber;
            row.save_format = saveFormat;
        catch e
            remove_stale_block(blockPath);
            row.status = 'failed';
            row.message = e.message;
        end

        diagnostics.added_blocks(i) = row;
    end

    assignin('base', 'LAST_TEMP_WORKSPACE_SINK_DIAGNOSTICS', diagnostics);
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
        error('ensure_temp_workspace_sinks:InvalidRequiredNames', ...
            'requiredNames must be char, string, or cell array.');
    end
    names = reshape(names, 1, []);
end

function row = empty_row()
    row = struct();
    row.signal_name = '';
    row.block_path = '';
    row.variable_name = '';
    row.status = 'not_checked';
    row.message = '';
    row.source_block = '';
    row.source_port = NaN;
    row.save_format = '';
end

function remove_stale_block(blockPath)
    if block_exists(blockPath)
        try
            delete_block(blockPath);
        catch ME
            error('ensure_temp_workspace_sinks:DeleteStaleTempBlockFailed', ...
                'Failed to delete stale temporary block "%s": %s', ...
                blockPath, ME.message);
        end
    end
end

function tf = block_exists(blockPath)
    tf = false;
    try
        get_param(blockPath, 'Handle');
        tf = true;
    catch
        tf = false;
    end
end

function saveFormat = configure_to_workspace_block(blockPath)
    saveFormat = 'Structure With Time';
    try
        set_param(blockPath, 'SaveFormat', saveFormat);
    catch
        saveFormat = 'Timeseries';
        set_param(blockPath, 'SaveFormat', saveFormat);
    end

    try
        set_param(blockPath, 'Decimation', '1');
    catch
    end
    try
        set_param(blockPath, 'MaxDataPoints', 'inf');
    catch
    end
    try
        set_param(blockPath, 'LimitDataPoints', 'off');
    catch
    end
end
