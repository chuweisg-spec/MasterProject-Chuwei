# Independent Validation Key Findings

## Validation grid
- SCR_list = [2.5, 4, 7.5]
- disturbance_mag_list = [0.035, 0.075]
- segment_duration_list = [0.5]
- Controllers evaluated = ai, closed_loop_derived_schedule, fixed, one_shot_gain_scheduled

## Anti-leakage statement
- This is a withheld-point validation, not a new optimization.
- The Step 18 rows are not added to batch_sweep_scored.csv and are not used to update grid_search_best_params.csv.
- The AI model is loaded from the existing JSON only; it is not retrained.
- No validation result is used to select J,D or build an oracle policy.

## Integrity status
- integrity_status = pass
- All Step 18 integrity checks passed.

## Controller interpretation
- ai: matched fixed baseline within tolerance.
  rocof_abs_max: improved=0, worsened=0, unchanged=6
  nadir_deviation: improved=0, worsened=0, unchanged=6
  settling_time_freq: improved=0, worsened=0, unchanged=6
  max_voltage_dev: improved=0, worsened=0, unchanged=6
- closed_loop_derived_schedule: selective improvement only; not general superiority.
  rocof_abs_max: improved=6, worsened=0, unchanged=0
  nadir_deviation: improved=6, worsened=0, unchanged=0
  settling_time_freq: improved=3, worsened=3, unchanged=0
  max_voltage_dev: improved=6, worsened=0, unchanged=0
- one_shot_gain_scheduled: failed to generalize versus fixed baseline on completed comparisons.
  rocof_abs_max: improved=0, worsened=1, unchanged=5
  nadir_deviation: improved=0, worsened=1, unchanged=5
  settling_time_freq: improved=0, worsened=1, unchanged=5
  max_voltage_dev: improved=0, worsened=1, unchanged=5

## No-overclaim statement
- If a controller improves some metrics but worsens others, the correct claim is selective improvement, not general superiority.
- If a controller does not consistently beat the fixed baseline on these withheld points, it failed to demonstrate general superiority in this validation.
