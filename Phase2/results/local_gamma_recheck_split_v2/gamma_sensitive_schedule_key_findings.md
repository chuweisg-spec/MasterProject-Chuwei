# Gamma-Sensitive Schedule Key Findings

Generated: 2026-06-02

This Step 5C output is offline schedule selection from the existing closed-loop J/D sweep. No MATLAB/Simulink simulations were run, no Simulink model was modified, and no existing Step 4/5A/5B result file was overwritten.

## Answers

1. Did the new selectors cause gamma to change selected J,D? Yes.
- `gamma_risk_effort_linear`: 12/12 SCR/disturbance groups changed selected J,D across gamma.
- `gamma_effort_budget`: 12/12 SCR/disturbance groups changed selected J,D across gamma.
- `gamma_pareto_preference`: 12/12 SCR/disturbance groups changed selected J,D across gamma.
2. Which selector variants changed action most often? `gamma_risk_effort_linear`, `gamma_effort_budget`, `gamma_pareto_preference` tied with 12/12 changed groups.
3. Did action changes lead to the expected offline trade-off? This can only be judged at the schedule level here. The relevant offline indicators are selected score, proxy safety classification/severity, and normalized J/D effort; dynamic response still requires mapping selected actions to existing sweep metrics.
4. Did safe selection ratio improve or worsen with gamma? Worsened first-to-last.
- gamma=1: safe_selection_ratio=0.666667.
- gamma=1.1: safe_selection_ratio=0.333333.
- gamma=1.25: safe_selection_ratio=0.333333.
- gamma=1.5: safe_selection_ratio=0.333333.
- gamma=2: safe_selection_ratio=0.277778.
5. Did mean performance score worsen with gamma? Yes, worsened first-to-last.
- gamma=1: mean_performance_score=0.108273.
- gamma=1.1: mean_performance_score=0.125648.
- gamma=1.25: mean_performance_score=0.130506.
- gamma=1.5: mean_performance_score=0.146048.
- gamma=2: mean_performance_score=0.155996.
6. Did mean control effort decrease with gamma? Yes, decreased first-to-last.
- gamma=1: mean_normalized_control_effort=0.891975.
- gamma=1.1: mean_normalized_control_effort=0.609788.
- gamma=1.25: mean_normalized_control_effort=0.546737.
- gamma=1.5: mean_normalized_control_effort=0.452381.
- gamma=2: mean_normalized_control_effort=0.428571.
Selected violation severity by gamma:
- gamma=1: mean_violation_severity=0.694267.
- gamma=1.1: mean_violation_severity=2.03189.
- gamma=1.25: mean_violation_severity=2.51517.
- gamma=1.5: mean_violation_severity=3.47333.
- gamma=2: mean_violation_severity=4.88881.
7. SCR/disturbance groups with action-level sensitivity:
- selector=gamma_effort_budget, SCR=2, disturbance_mag=0.02.
- selector=gamma_effort_budget, SCR=2, disturbance_mag=0.05.
- selector=gamma_effort_budget, SCR=2, disturbance_mag=0.1.
- selector=gamma_effort_budget, SCR=3, disturbance_mag=0.02.
- selector=gamma_effort_budget, SCR=3, disturbance_mag=0.05.
- selector=gamma_effort_budget, SCR=3, disturbance_mag=0.1.
- selector=gamma_effort_budget, SCR=5, disturbance_mag=0.02.
- selector=gamma_effort_budget, SCR=5, disturbance_mag=0.05.
- selector=gamma_effort_budget, SCR=5, disturbance_mag=0.1.
- selector=gamma_effort_budget, SCR=10, disturbance_mag=0.02.
- selector=gamma_effort_budget, SCR=10, disturbance_mag=0.05.
- selector=gamma_effort_budget, SCR=10, disturbance_mag=0.1.
- selector=gamma_pareto_preference, SCR=2, disturbance_mag=0.02.
- selector=gamma_pareto_preference, SCR=2, disturbance_mag=0.05.
- selector=gamma_pareto_preference, SCR=2, disturbance_mag=0.1.
- selector=gamma_pareto_preference, SCR=3, disturbance_mag=0.02.
- selector=gamma_pareto_preference, SCR=3, disturbance_mag=0.05.
- selector=gamma_pareto_preference, SCR=3, disturbance_mag=0.1.
- selector=gamma_pareto_preference, SCR=5, disturbance_mag=0.02.
- selector=gamma_pareto_preference, SCR=5, disturbance_mag=0.05.
- selector=gamma_pareto_preference, SCR=5, disturbance_mag=0.1.
- selector=gamma_pareto_preference, SCR=10, disturbance_mag=0.02.
- selector=gamma_pareto_preference, SCR=10, disturbance_mag=0.05.
- selector=gamma_pareto_preference, SCR=10, disturbance_mag=0.1.
- selector=gamma_risk_effort_linear, SCR=2, disturbance_mag=0.02.
- selector=gamma_risk_effort_linear, SCR=2, disturbance_mag=0.05.
- selector=gamma_risk_effort_linear, SCR=2, disturbance_mag=0.1.
- selector=gamma_risk_effort_linear, SCR=3, disturbance_mag=0.02.
- selector=gamma_risk_effort_linear, SCR=3, disturbance_mag=0.05.
- selector=gamma_risk_effort_linear, SCR=3, disturbance_mag=0.1.
- selector=gamma_risk_effort_linear, SCR=5, disturbance_mag=0.02.
- selector=gamma_risk_effort_linear, SCR=5, disturbance_mag=0.05.
- selector=gamma_risk_effort_linear, SCR=5, disturbance_mag=0.1.
- selector=gamma_risk_effort_linear, SCR=10, disturbance_mag=0.02.
- selector=gamma_risk_effort_linear, SCR=10, disturbance_mag=0.05.
- selector=gamma_risk_effort_linear, SCR=10, disturbance_mag=0.1.
8. SCR/disturbance groups that still selected identical actions across gamma:
- None.
9. Should these schedules be materialized using existing closed-loop sweep results in the next step? Yes, if the goal is to evaluate dynamic metrics without new simulations. Every selected action is drawn from the existing candidate grid, so materialization should be an exact join to existing sweep rows rather than a MATLAB rerun.
10. What cannot be claimed yet? These tables do not prove hardware/grid-code safety, formal safety guarantees, online safety-aware control, or new dynamic performance. They also do not prove a performance-safety trade-off in time-domain response until selected actions are mapped to dynamic metrics.

Proxy safety limits and normalized risk are study diagnostics only. No weights were tuned here to force action changes.
