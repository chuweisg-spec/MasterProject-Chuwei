# Surrogate Robustness Protocol Key Findings

Generated: 2026-05-31

This Step 5I-A artifact uses existing reduced-order CSV results only. No MATLAB/Simulink simulations were run, no surrogate models were trained, and no schedules were generated.

## Direct Answers

1. How many rows are available? 192 closed-loop J/D candidate rows.
2. How many SCR values? 4: 2, 3, 5, 10.
3. How many disturbance values? 3: 0.02, 0.05, 0.1.
4. How many J/D candidates per scenario? 16.
5. Which targets are available? `rocof_abs_max`, `nadir`, `nadir_deviation`, `settling_time_freq`, `max_voltage_dev`, `performance_score`, `rms_post_disturbance_current_proxy`, `rms_post_disturbance_apparent_power_proxy`, `post_disturbance_effort_energy_proxy`, `max_current_proxy`, `max_apparent_power_proxy`.
6. Recommended main modeling targets: `rocof_abs_max`, `nadir`, `nadir_deviation`, `settling_time_freq`, `max_voltage_dev`, `performance_score`, `rms_post_disturbance_current_proxy`, `rms_post_disturbance_apparent_power_proxy`, `post_disturbance_effort_energy_proxy`.
7. Caveat/diagnostic targets retained in the dataset: `max_current_proxy`, `max_apparent_power_proxy`.
8. Missing targets recorded in schema: none.
9. Which validation protocol should be treated as main evidence? Leave-one-SCR-disturbance-scenario-out using `scenario_group_id`.
10. Why is random split alone not sufficient? Rows within the same SCR/disturbance scenario share neighboring J/D candidates, so a random row split can place nearly identical local candidate-grid structure in both train and test.
11. Why is this a learned surrogate robustness check, not an advanced AI controller? The dataset is for offline prediction of existing candidate metrics only; it does not apply actions online, modify controllers, train an RL/neural policy, or generate schedules.

## Validation Protocol Priority

- Main evidence: `leave_one_scr_disturbance_scenario_out` with one held-out `(SCR, disturbance_mag)` scenario group at a time.
- Stress tests: leave-one-SCR-out and leave-one-disturbance-out.
- Secondary diagnostic only: `random_split_diagnostic_only`.
