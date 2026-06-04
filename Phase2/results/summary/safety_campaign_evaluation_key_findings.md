# Safety Campaign Evaluation Key Findings

Generated: 2026-05-29

This Step 5B output materializes reused reduced-order closed-loop sweep results. No MATLAB/Simulink simulations were run, no Simulink model was modified, and no safety-aware closed-loop controller was newly validated.

## Answers

1. Campaign rows evaluated: 480.
2. All dynamic results reused: yes (480/480 evaluated rows; 36/36 unique simulations reused; 0 new simulations).
3. Deployable controllers: `hard_min_violation`, `hard_best_performance`, `soft_penalty_1`, `nominal_fixed`, `best_fixed_performance`, `best_fixed_safe`. Oracle/not-deployable controllers: `oracle_safe_per_case`, `unconstrained_oracle_per_case`.
4. Gamma effect on safe_case_ratio:
- gamma=1: safe_case_ratio=0.625.
- gamma=1.1: safe_case_ratio=0.291667.
- gamma=1.25: safe_case_ratio=0.291667.
- gamma=1.5: safe_case_ratio=0.291667.
- gamma=2: safe_case_ratio=0.291667.
5. Gamma effect on mean violation severity:
- gamma=1: mean_violation_severity=0.794752.
- gamma=1.1: mean_violation_severity=1.15504.
- gamma=1.25: mean_violation_severity=1.44038.
- gamma=1.5: mean_violation_severity=1.94273.
- gamma=2: mean_violation_severity=2.98615.
6. Gamma effect on performance metrics:
- gamma=1: mean_performance_score=0.114283, mean_rocof_abs_max=1.50746, mean_settling_time_freq=0.12639.
- gamma=1.1: mean_performance_score=0.115061, mean_rocof_abs_max=1.69979, mean_settling_time_freq=0.126679.
- gamma=1.25: mean_performance_score=0.115061, mean_rocof_abs_max=1.69979, mean_settling_time_freq=0.126679.
- gamma=1.5: mean_performance_score=0.115061, mean_rocof_abs_max=1.69979, mean_settling_time_freq=0.126679.
- gamma=2: mean_performance_score=0.115061, mean_rocof_abs_max=1.69979, mean_settling_time_freq=0.126679.
- Interpret performance changes only where gamma changes selected J,D or simulation_id; duplicated simulation rows have identical dynamics.
7. Controllers where gamma changes selected J,D: `best_fixed_safe`.
8. Controllers with duplicated dynamic response across gamma: `hard_min_violation`, `hard_best_performance`, `soft_penalty_1`, `nominal_fixed`, `best_fixed_performance`, `oracle_safe_per_case`, `unconstrained_oracle_per_case`.
9. Trade-off support: The current materialized data mainly supports a safety-classification and conservativeness trade-off. Dynamic performance across gamma can only differ for controller/scenario groups whose selected J,D changes; in this result set that applies to: `best_fixed_safe`.
10. Main paper claims should use deployable-controller rows and the deployable controller/gamma summary, with oracle rows treated only as offline references:
- controller_label=best_fixed_performance, gamma=1: safe_case_ratio=0.666667, mean_total_violation_severity=0.541484.
- controller_label=best_fixed_performance, gamma=1.1: safe_case_ratio=0, mean_total_violation_severity=0.728966.
- controller_label=best_fixed_performance, gamma=1.25: safe_case_ratio=0, mean_total_violation_severity=1.01019.
- controller_label=best_fixed_performance, gamma=1.5: safe_case_ratio=0, mean_total_violation_severity=1.51459.
- controller_label=best_fixed_performance, gamma=2: safe_case_ratio=0, mean_total_violation_severity=2.57501.
- controller_label=best_fixed_safe, gamma=1: safe_case_ratio=0.666667, mean_total_violation_severity=0.541484.
- controller_label=best_fixed_safe, gamma=1.1: safe_case_ratio=0.333333, mean_total_violation_severity=2.15878.
- controller_label=best_fixed_safe, gamma=1.25: safe_case_ratio=0.333333, mean_total_violation_severity=2.54407.
- controller_label=best_fixed_safe, gamma=1.5: safe_case_ratio=0.333333, mean_total_violation_severity=3.18621.
- controller_label=best_fixed_safe, gamma=2: safe_case_ratio=0.333333, mean_total_violation_severity=4.47051.
- controller_label=hard_best_performance, gamma=1: safe_case_ratio=0.666667, mean_total_violation_severity=0.770658.
- controller_label=hard_best_performance, gamma=1.1: safe_case_ratio=0.333333, mean_total_violation_severity=0.939391.
- Additional deployable summary rows: 18.
11. What cannot be claimed yet: no new safety-aware closed-loop control validation; no hardware/grid-code safety; no formal safety guarantee; no deployable oracle controller; no gamma-caused dynamic-performance change where selected J,D and simulation_id are duplicated.

## Interpretation Boundary

If gamma does not change selected J,D for a controller/scenario group, the dynamic response is the same reused simulation. In those cases gamma changes safety classification, violation severity, fallback interpretation, or conservativeness labels only.
