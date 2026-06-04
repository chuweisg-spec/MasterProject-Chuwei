function segment = set_segment_params(model, J, D, SCR, disturbance_mag, disturbance_time, segment_start_time, segment_duration)
%SET_SEGMENT_PARAMS Configure one closed-loop segment for phase2_min_vsm.
%
% The global load disturbance is mapped into segment-local Step-block
% parameters:
%   - P_load_offset persists after the global disturbance has happened.
%   - dP_load_segment is nonzero only for the segment that crosses the
%     global disturbance time.
%   - t_step is local segment time and is moved outside the segment when no
%     new step should occur.

    if nargin < 1 || isempty(model)
        model = 'phase2_min_vsm';
    end

    validate_scalar_positive(J, 'J');
    validate_scalar_nonnegative(D, 'D');
    validate_scalar_positive(SCR, 'SCR');
    validate_scalar_nonnegative(disturbance_mag, 'disturbance_mag');
    validate_scalar_nonnegative(disturbance_time, 'disturbance_time');
    validate_scalar_nonnegative(segment_start_time, 'segment_start_time');
    validate_scalar_positive(segment_duration, 'segment_duration');

    segment_end_time = segment_start_time + segment_duration;
    no_event_time = segment_duration + max(1.0, segment_duration);

    if disturbance_time <= segment_start_time
        P_load_offset = disturbance_mag;
        dP_load_segment = 0.0;
        local_step_time = no_event_time;
        disturbance_status = 'already_applied';
    elseif disturbance_time >= segment_end_time
        P_load_offset = 0.0;
        dP_load_segment = 0.0;
        local_step_time = no_event_time;
        disturbance_status = 'pending';
    else
        P_load_offset = 0.0;
        dP_load_segment = disturbance_mag;
        local_step_time = disturbance_time - segment_start_time;
        disturbance_status = 'crossing';
    end

    params = set_case_params( ...
        'J', J, ...
        'D', D, ...
        'SCR', SCR, ...
        'disturbance_time', local_step_time, ...
        'disturbance_mag', dP_load_segment, ...
        'sim_time', segment_duration);

    assignin('base', 'segment_start_time', segment_start_time);
    assignin('base', 'segment_end_time', segment_end_time);
    assignin('base', 'segment_duration', segment_duration);
    assignin('base', 'global_disturbance_time', disturbance_time);
    assignin('base', 'global_disturbance_mag', disturbance_mag);
    assignin('base', 'P_load_offset', P_load_offset);
    assignin('base', 'dP_load_segment', dP_load_segment);

    if ~bdIsLoaded(model)
        load_system(model);
    end

    stepBlock = [model '/Disturbance_Load/P_load_step'];
    set_param(stepBlock, ...
        'Before', 'P_load_offset', ...
        'After', 'P_load_offset + dP_load_segment', ...
        'Time', 't_step');

    segment = params;
    segment.segment_start_time = segment_start_time;
    segment.segment_end_time = segment_end_time;
    segment.segment_duration = segment_duration;
    segment.global_disturbance_time = disturbance_time;
    segment.P_load_offset = P_load_offset;
    segment.dP_load_segment = dP_load_segment;
    segment.segment_local_t_step = local_step_time;
    segment.disturbance_segment_status = disturbance_status;
end

function validate_scalar(x, name)
    if ~isscalar(x) || ~isnumeric(x) || ~isfinite(x)
        error('set_segment_params:InvalidValue', ...
            '%s must be a finite numeric scalar.', name);
    end
end

function validate_scalar_positive(x, name)
    validate_scalar(x, name);
    if x <= 0
        error('set_segment_params:InvalidValue', '%s must be > 0.', name);
    end
end

function validate_scalar_nonnegative(x, name)
    validate_scalar(x, name);
    if x < 0
        error('set_segment_params:InvalidValue', '%s must be >= 0.', name);
    end
end
