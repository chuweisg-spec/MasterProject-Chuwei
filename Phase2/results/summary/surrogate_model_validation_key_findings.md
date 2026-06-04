# Surrogate Model Validation Key Findings

Generated: 2026-05-31

This Step 5I-B artifact trains and validates offline learned surrogate regressors on existing Step 5I-A CSV data only. No MATLAB/Simulink simulations were run, no controller behavior was changed, and no gamma-sensitive schedules were generated.

## Direct Answers

1. Which surrogate model predicts metrics best? `extra_trees` with `base_plus_effort_features` has the lowest main-protocol core-target mean_RMSE=0.00913076.
2. Which model ranks actions best? `random_forest` with `base_features` has the best main-protocol ranking profile: match=0.75, top3=1, mean performance regret=0.000176177.
3. Does learned surrogate clearly outperform KNN? Yes for metric prediction under the main protocol: best learned model `extra_trees` with `base_plus_effort_features` has mean_RMSE=0.00913076 versus KNN mean_RMSE=0.540694 (98.3113% lower). KNN best top3=1; best learned top3=1.
4. Which validation protocol is hardest? `leave_one_disturbance_out` by best achievable core-target mean_RMSE=0.678301 using `extra_trees` with `base_plus_effort_features`.
5. Is leave-one-SCR-out too difficult? Not too difficult as a stress test, but still not enough alone for deployment claims: best leave-one-SCR mean_RMSE=0.0091654, match=0.833333, top3=1.
6. Is the data too sparse for reliable surrogate scheduling? Yes for reliable scheduling claims: 192 rows across 12 scenarios is sparse. Best main-protocol top3=1 is useful ranking evidence, but it does not remove the small-scenario-count risk.
7. Does including normalized effort features materially improve prediction? No material prediction gain under the 5% RMSE threshold; the best main-protocol mean RMSE changes by 0.314339%.
8. Does including normalized effort features materially improve action ranking? No material action-ranking gain under the 10 percentage-point hit-rate threshold.
9. Should Step 5I-C use base_features, base_plus_effort_features, or both? Use `base_features` as the primary evidence path and keep `base_plus_effort_features` as a reported robustness sensitivity. Do not make Step 5I-C depend only on effort-augmented inputs.
10. Which model should be used in Step 5I-C? Use `random_forest` as the first candidate for ranking-sensitive Step 5I-C checks, while reporting prediction quality for `extra_trees`.
11. What claims are allowed? The results may support an offline surrogate robustness check over the reduced-order candidate grid, including whether prediction and action ranking are sensitive to the chosen feature set.
12. What claims must be avoided? Do not claim advanced AI, RL, neural control, hardware safety, grid-code compliance, formal safety guarantees, online adaptation, or surrogate-driven schedule superiority from this step.

## Evidence Snapshot

- Training rows: 192.
- SCR-disturbance scenarios: 12.
- Targets trained: `rocof_abs_max`, `nadir`, `nadir_deviation`, `settling_time_freq`, `max_voltage_dev`, `performance_score`, `rms_post_disturbance_current_proxy`, `rms_post_disturbance_apparent_power_proxy`, `post_disturbance_effort_energy_proxy`.
- Feature sets evaluated: `base_features`, `base_plus_effort_features`.
- Material prediction threshold: at least 5% lower main-protocol mean RMSE.
- Material ranking threshold: at least 10% absolute improvement in main-protocol best-action or top-3 hit rate.

## Feature-Set Robustness

- Prediction comparison: `base_features`: best=extra_trees, mean_RMSE=0.00915955; `base_plus_effort_features`: best=extra_trees, mean_RMSE=0.00913076; relative_change=0.314339%.
- Ranking comparison: `base_features`: best=random_forest, match=0.75, top3=1; `base_plus_effort_features`: best=random_forest, match=0.75, top3=1; match_delta=0, top3_delta=0.

## Boundary

- Main evidence is leave-one-scenario-out grouped validation.
- Random split is diagnostic only because it can split neighboring candidates from the same scenario across train and test.
- `normalized_control_effort` is action-derived, not target leakage, but it is close to the final conservativeness interpretation and must remain explicit in any downstream claim.
