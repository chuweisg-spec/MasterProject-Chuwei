# Gamma Trade-Off Key Findings

Generated: 2026-05-29

This Step 5D output materializes Step 5C gamma-sensitive schedules by exact joining selected J,D actions to existing reduced-order closed-loop sweep rows. No MATLAB/Simulink simulations were run.

## A. Materialization

1. Gamma-sensitive schedule rows evaluated: 180.
2. All selected actions matched existing closed-loop dynamic results: yes (180/180).
3. New simulations run: 0.

## B. Action-Level Gamma Effect

4. Gamma changed selected J,D as follows:
- `gamma_risk_effort_linear`: 12/12 groups changed selected J,D.
- `gamma_effort_budget`: 12/12 groups changed selected J,D.
- `gamma_pareto_preference`: 12/12 groups changed selected J,D.
5. Gamma changed dynamic response where selected actions mapped to different closed-loop sweep rows:
- `gamma_risk_effort_linear`: 12/12 groups mapped to different dynamic responses.
- `gamma_effort_budget`: 12/12 groups mapped to different dynamic responses.
- `gamma_pareto_preference`: 12/12 groups mapped to different dynamic responses.
6. Most sensitive SCR/disturbance cases:
- selector=`gamma_risk_effort_linear`, SCR=2, disturbance_mag=0.05, unique_actions=3, unique_dynamic_responses=3.
- selector=`gamma_risk_effort_linear`, SCR=10, disturbance_mag=0.02, unique_actions=3, unique_dynamic_responses=3.
- selector=`gamma_risk_effort_linear`, SCR=10, disturbance_mag=0.05, unique_actions=3, unique_dynamic_responses=3.
- selector=`gamma_risk_effort_linear`, SCR=10, disturbance_mag=0.1, unique_actions=3, unique_dynamic_responses=3.
- selector=`gamma_pareto_preference`, SCR=2, disturbance_mag=0.05, unique_actions=3, unique_dynamic_responses=3.
- selector=`gamma_pareto_preference`, SCR=10, disturbance_mag=0.02, unique_actions=3, unique_dynamic_responses=3.
- selector=`gamma_pareto_preference`, SCR=10, disturbance_mag=0.05, unique_actions=3, unique_dynamic_responses=3.
- selector=`gamma_pareto_preference`, SCR=10, disturbance_mag=0.1, unique_actions=3, unique_dynamic_responses=3.
- selector=`gamma_risk_effort_linear`, SCR=2, disturbance_mag=0.02, unique_actions=2, unique_dynamic_responses=2.
- selector=`gamma_risk_effort_linear`, SCR=2, disturbance_mag=0.1, unique_actions=2, unique_dynamic_responses=2.
- Additional sensitive selector/scenario rows: 26.

## C. Performance Trade-Off

7. Mean performance score by selector and gamma:
- selector=`gamma_effort_budget`, gamma=1: mean_performance_score=0.108308.
- selector=`gamma_effort_budget`, gamma=1.1: mean_performance_score=0.151239.
- selector=`gamma_effort_budget`, gamma=1.25: mean_performance_score=0.151239.
- selector=`gamma_effort_budget`, gamma=1.5: mean_performance_score=0.151239.
- selector=`gamma_effort_budget`, gamma=2: mean_performance_score=0.151239.
- selector=`gamma_pareto_preference`, gamma=1: mean_performance_score=0.108255.
- selector=`gamma_pareto_preference`, gamma=1.1: mean_performance_score=0.112853.
- selector=`gamma_pareto_preference`, gamma=1.25: mean_performance_score=0.120139.
- selector=`gamma_pareto_preference`, gamma=1.5: mean_performance_score=0.143452.
- selector=`gamma_pareto_preference`, gamma=2: mean_performance_score=0.158375.
- selector=`gamma_risk_effort_linear`, gamma=1: mean_performance_score=0.108255.
- selector=`gamma_risk_effort_linear`, gamma=1.1: mean_performance_score=0.112853.
- selector=`gamma_risk_effort_linear`, gamma=1.25: mean_performance_score=0.120139.
- selector=`gamma_risk_effort_linear`, gamma=1.5: mean_performance_score=0.143452.
- selector=`gamma_risk_effort_linear`, gamma=2: mean_performance_score=0.158375.
8. Dynamic metrics by selector and gamma:
- selector=`gamma_effort_budget`, gamma=1: mean_rocof_abs_max=1.26318, mean_nadir_deviation=0.0109536, mean_settling_time_freq=0.122872, mean_max_voltage_dev=0.000392223.
- selector=`gamma_effort_budget`, gamma=1.1: mean_rocof_abs_max=2.94085, mean_nadir_deviation=0.0192249, mean_settling_time_freq=0.158714, mean_max_voltage_dev=0.000395995.
- selector=`gamma_effort_budget`, gamma=1.25: mean_rocof_abs_max=2.94085, mean_nadir_deviation=0.0192249, mean_settling_time_freq=0.158714, mean_max_voltage_dev=0.000395995.
- selector=`gamma_effort_budget`, gamma=1.5: mean_rocof_abs_max=2.94085, mean_nadir_deviation=0.0192249, mean_settling_time_freq=0.158714, mean_max_voltage_dev=0.000395995.
- selector=`gamma_effort_budget`, gamma=2: mean_rocof_abs_max=2.94085, mean_nadir_deviation=0.0192249, mean_settling_time_freq=0.158714, mean_max_voltage_dev=0.000395995.
- selector=`gamma_pareto_preference`, gamma=1: mean_rocof_abs_max=1.49236, mean_nadir_deviation=0.0111095, mean_settling_time_freq=0.119024, mean_max_voltage_dev=0.000392223.
- selector=`gamma_pareto_preference`, gamma=1.1: mean_rocof_abs_max=2.37996, mean_nadir_deviation=0.014493, mean_settling_time_freq=0.103111, mean_max_voltage_dev=0.000392377.
- selector=`gamma_pareto_preference`, gamma=1.25: mean_rocof_abs_max=2.55149, mean_nadir_deviation=0.0159927, mean_settling_time_freq=0.103111, mean_max_voltage_dev=0.000393694.
- selector=`gamma_pareto_preference`, gamma=1.5: mean_rocof_abs_max=2.91693, mean_nadir_deviation=0.0187685, mean_settling_time_freq=0.146846, mean_max_voltage_dev=0.000395276.
- selector=`gamma_pareto_preference`, gamma=2: mean_rocof_abs_max=2.94412, mean_nadir_deviation=0.0194085, mean_settling_time_freq=0.158714, mean_max_voltage_dev=0.000397199.
- selector=`gamma_risk_effort_linear`, gamma=1: mean_rocof_abs_max=1.49236, mean_nadir_deviation=0.0111095, mean_settling_time_freq=0.119024, mean_max_voltage_dev=0.000392223.
- selector=`gamma_risk_effort_linear`, gamma=1.1: mean_rocof_abs_max=2.37996, mean_nadir_deviation=0.014493, mean_settling_time_freq=0.103111, mean_max_voltage_dev=0.000392377.
- selector=`gamma_risk_effort_linear`, gamma=1.25: mean_rocof_abs_max=2.55149, mean_nadir_deviation=0.0159927, mean_settling_time_freq=0.103111, mean_max_voltage_dev=0.000393694.
- selector=`gamma_risk_effort_linear`, gamma=1.5: mean_rocof_abs_max=2.91693, mean_nadir_deviation=0.0187685, mean_settling_time_freq=0.146846, mean_max_voltage_dev=0.000395276.
- selector=`gamma_risk_effort_linear`, gamma=2: mean_rocof_abs_max=2.94412, mean_nadir_deviation=0.0194085, mean_settling_time_freq=0.158714, mean_max_voltage_dev=0.000397199.
9. Performance degradation monotonicity: `gamma_risk_effort_linear` monotonic nondecreasing score; `gamma_effort_budget` monotonic nondecreasing score; `gamma_pareto_preference` monotonic nondecreasing score

## D. Conservativeness Trade-Off

10. Selected J,D and normalized control effort by selector and gamma:
- selector=`gamma_effort_budget`, gamma=1: mean_selected_J=0.166667, mean_selected_D=4, mean_normalized_control_effort=0.907407.
- selector=`gamma_effort_budget`, gamma=1.1: mean_selected_J=0.1, mean_selected_D=2, mean_normalized_control_effort=0.436508.
- selector=`gamma_effort_budget`, gamma=1.25: mean_selected_J=0.1, mean_selected_D=2, mean_normalized_control_effort=0.436508.
- selector=`gamma_effort_budget`, gamma=1.5: mean_selected_J=0.1, mean_selected_D=2, mean_normalized_control_effort=0.436508.
- selector=`gamma_effort_budget`, gamma=2: mean_selected_J=0.1, mean_selected_D=2, mean_normalized_control_effort=0.436508.
- selector=`gamma_pareto_preference`, gamma=1: mean_selected_J=0.158333, mean_selected_D=4, mean_normalized_control_effort=0.884259.
- selector=`gamma_pareto_preference`, gamma=1.1: mean_selected_J=0.125, mean_selected_D=3.33333, mean_normalized_control_effort=0.696429.
- selector=`gamma_pareto_preference`, gamma=1.25: mean_selected_J=0.116667, mean_selected_D=2.83333, mean_normalized_control_effort=0.601852.
- selector=`gamma_pareto_preference`, gamma=1.5: mean_selected_J=0.1, mean_selected_D=2.16667, mean_normalized_control_effort=0.460317.
- selector=`gamma_pareto_preference`, gamma=2: mean_selected_J=0.1, mean_selected_D=1.91667, mean_normalized_control_effort=0.424603.
- selector=`gamma_risk_effort_linear`, gamma=1: mean_selected_J=0.158333, mean_selected_D=4, mean_normalized_control_effort=0.884259.
- selector=`gamma_risk_effort_linear`, gamma=1.1: mean_selected_J=0.125, mean_selected_D=3.33333, mean_normalized_control_effort=0.696429.
- selector=`gamma_risk_effort_linear`, gamma=1.25: mean_selected_J=0.116667, mean_selected_D=2.83333, mean_normalized_control_effort=0.601852.
- selector=`gamma_risk_effort_linear`, gamma=1.5: mean_selected_J=0.1, mean_selected_D=2.16667, mean_normalized_control_effort=0.460317.
- selector=`gamma_risk_effort_linear`, gamma=2: mean_selected_J=0.1, mean_selected_D=1.91667, mean_normalized_control_effort=0.424603.
11. Most conservative selector by mean normalized control effort: `gamma_effort_budget`.
12. Effort-budget conservativeness: flagged as overly conservative at gamma values 1.1, 1.25, 1.5: lower effort, worse mean score, and no safe-ratio advantage.

## E. Safety Satisfaction

13-14. Safe-case ratio and total violation severity by selector and gamma:
- selector=`gamma_effort_budget`, gamma=1: safe_case_ratio=0.666667, mean_total_violation_severity=0.541484.
- selector=`gamma_effort_budget`, gamma=1.1: safe_case_ratio=0.333333, mean_total_violation_severity=2.38688.
- selector=`gamma_effort_budget`, gamma=1.25: safe_case_ratio=0.333333, mean_total_violation_severity=2.80327.
- selector=`gamma_effort_budget`, gamma=1.5: safe_case_ratio=0.333333, mean_total_violation_severity=3.49726.
- selector=`gamma_effort_budget`, gamma=2: safe_case_ratio=0.333333, mean_total_violation_severity=4.88523.
- selector=`gamma_pareto_preference`, gamma=1: safe_case_ratio=0.666667, mean_total_violation_severity=0.770658.
- selector=`gamma_pareto_preference`, gamma=1.1: safe_case_ratio=0.333333, mean_total_violation_severity=1.85439.
- selector=`gamma_pareto_preference`, gamma=1.25: safe_case_ratio=0.333333, mean_total_violation_severity=2.37112.
- selector=`gamma_pareto_preference`, gamma=1.5: safe_case_ratio=0.333333, mean_total_violation_severity=3.46137.
- selector=`gamma_pareto_preference`, gamma=2: safe_case_ratio=0.25, mean_total_violation_severity=4.89059.
- selector=`gamma_risk_effort_linear`, gamma=1: safe_case_ratio=0.666667, mean_total_violation_severity=0.770658.
- selector=`gamma_risk_effort_linear`, gamma=1.1: safe_case_ratio=0.333333, mean_total_violation_severity=1.85439.
- selector=`gamma_risk_effort_linear`, gamma=1.25: safe_case_ratio=0.333333, mean_total_violation_severity=2.37112.
- selector=`gamma_risk_effort_linear`, gamma=1.5: safe_case_ratio=0.333333, mean_total_violation_severity=3.46137.
- selector=`gamma_risk_effort_linear`, gamma=2: safe_case_ratio=0.25, mean_total_violation_severity=4.89059.
15. Higher gamma mainly exposes tighter infeasibility when safe-case ratio falls or violation severity rises; it should not be described as automatically improving safety satisfaction.

## F. Ablation Interpretation

16. `constraint_only`: safe_case_ratio changes from 0.666667 at gamma=1 to 0.333333 at gamma=2, while mean severity changes from 0.694267 to 2.49169.
17. `policy_only`: under gamma=1 safety evaluation, conservative current-gamma actions have mean delta score 0.031277, mean delta violation severity 1.27273, and dynamic response change rate 0.888889 versus gamma=1 actions; this does not improve base proxy safety severity on average, with a mean performance-score cost.
18. `coupled_gamma`: safe_case_ratio changes from 0.666667 at gamma=1 to 0.277778 at gamma=2, while mean severity changes from 0.694267 to 4.88881.
19. The result separates feasibility from conservativeness: conservative action selection can reduce effort and alter dynamics, but tightened constraints can still dominate aggregate safety satisfaction.

## G. Paper Value

20. The result supports a valuable paper claim if framed as a reduced-order, proxy-safety trade-off study rather than a validated safety controller.
21. Safe final claim: explicit gamma-sensitive selection creates measurable action-level conservativeness and dynamic-performance changes, while stricter proxy constraints reveal a performance-safety-feasibility trade-off across SCR and disturbance conditions.
22. Do not claim hardware/grid-code safety, formal safety guarantees, advanced AI control, fully online safety-aware controller validation, or that higher gamma necessarily improves safety satisfaction.
23. Further gamma-model refinement is not required before paper figure/claim synthesis unless the goal changes to improving the selector; the next step should synthesize figures and a claim-evidence matrix.

## Selector Comparison Note

`gamma_risk_effort_linear` and `gamma_pareto_preference` produced identical selected actions across all groups.

Proxy safety limits and normalized violation severities remain study diagnostics only.
