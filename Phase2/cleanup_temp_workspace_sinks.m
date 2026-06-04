function cleanup_temp_workspace_sinks(model, requiredNames, originalDirty)
%CLEANUP_TEMP_WORKSPACE_SINKS Remove temporary To Workspace taps.
%
% This helper never saves the model. It restores the model Dirty flag to the
% state observed before temporary instrumentation was added.

    if nargin < 1 || isempty(model)
        model = 'phase2_min_vsm';
    end
    if nargin < 2 || isempty(requiredNames)
        requiredNames = {'freq', 'voltage', 'P', 'Q'};
    end
    if nargin < 3 || isempty(originalDirty)
        originalDirty = '';
    end
    requiredNames = normalize_required_names(requiredNames);

    if ~bdIsLoaded(model)
        return;
    end

    for i = 1:numel(requiredNames)
        blockPath = [model '/__CL_TMP_WS_' requiredNames{i}];
        if block_exists(blockPath)
            try
                delete_block(blockPath);
            catch
            end
        end
        variableName = ['CL_TMP_' requiredNames{i}];
        try
            evalin('base', sprintf( ...
                'if exist(''%s'', ''var''), clear(''%s''); end', ...
                variableName, variableName));
        catch
        end
    end

    if ~isempty(originalDirty) && bdIsLoaded(model)
        try
            set_param(model, 'Dirty', originalDirty);
        catch
        end
    end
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
        error('cleanup_temp_workspace_sinks:InvalidRequiredNames', ...
            'requiredNames must be char, string, or cell array.');
    end
    names = reshape(names, 1, []);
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
