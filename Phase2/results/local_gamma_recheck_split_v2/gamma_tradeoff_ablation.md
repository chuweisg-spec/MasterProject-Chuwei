# Gamma Trade-Off Ablation

Generated: 2026-06-02

## Purpose of Step 5D

Step 5D tests whether the Step 5C gamma-sensitive selectors create a material action-level performance, safety-satisfaction, and conservativeness trade-off after selected J,D actions are mapped to dynamic metrics.

## Why This Was Needed After Step 5B and Step 5C

Step 5B showed that post-hoc gamma evaluation could change safety labels and violation severity without changing dynamic response when selected J,D were duplicated. Step 5C redesigned selectors so gamma enters action selection. Step 5D materializes those selected actions against existing dynamics to test whether the action changes matter.

## Data Source Used

- `gamma_sensitive_schedules.csv`: role=step5c_selected_gamma_sensitive_schedules, rows=180, compatible=yes.
- `gamma_sensitive_schedule_candidates.csv`: role=step5c_gamma_sensitive_schedule_candidates, rows=2880, compatible=yes.
- `gamma_sensitive_action_sensitivity_summary.csv`: role=step5c_action_sensitivity_summary, rows=36, compatible=yes.
- `closed_loop_jd_sweep_summary.csv`: role=existing_reduced_order_closed_loop_sweep_metrics, rows=192, compatible=yes.

This step uses existing reduced-order closed-loop sweep results only. This step does not run MATLAB/Simulink.

## Materialization Logic

Each row of `gamma_sensitive_schedules.csv` is preserved as one evaluated row. The selected action is joined to `closed_loop_jd_sweep_summary.csv` by exact `SCR`, `disturbance_mag`, `J=selected_J`, and `D=selected_D`. If no exact row exists, the output marks missing dynamic metrics instead of fabricating performance values.

## Ablation Definitions

- `constraint_only`: uses the gamma=1 action for the same selector and scenario, evaluates safety under the current gamma, and therefore isolates constraint tightening with fixed dynamics.
- `policy_only`: uses the current-gamma action, evaluates safety under gamma=1, and therefore isolates the effect of conservative policy/action selection without tightened safety boundaries.
- `coupled_gamma`: uses the current-gamma action and current-gamma safety evaluation, matching the coupled Step 5C behavior.

## Policy Gamma Versus Evaluation Gamma

`policy_gamma` identifies which gamma selected the action. `evaluation_gamma` identifies which gamma tightened the safety constraints. The same selected action can therefore be evaluated under different safety boundaries.

## Metrics

Performance metrics are performance score, RoCoF, nadir, nadir deviation, frequency peak, frequency and voltage settling time, voltage deviation, and steady-state errors when present. Safety metrics are overall safe status, violation count, total normalized violation severity, worst violation, and enabled constraint count. Conservativeness metrics are selected J,D, normalized J/D grid position, normalized control effort, and action/dynamic-response change versus gamma=1.

## Interpretation of Possible Outcomes

If gamma changes selected actions but not safety satisfaction, the result is still informative: it means the tightened constraint boundary may dominate over conservative policy movement. If conservative action worsens performance while reducing control effort, that supports a conservativeness-performance trade-off. If gamma-induced conservative action does not improve safety satisfaction under tightened constraints, that is a valid feasibility finding, not a failure.

## Limitations

- This step uses existing reduced-order closed-loop sweep results.
- This step does not validate hardware safety or grid-code compliance.
- This step does not prove a fully online safety-aware controller.
- Proxy constraints are study diagnostics, not certified limits.
- No interpolation or new dynamic simulation is performed.

## What This Step Can Claim

- It materializes gamma-sensitive offline schedules against existing dynamic metrics.
- It quantifies dynamic performance, proxy safety satisfaction, and controller conservativeness for those actions.
- It separates constraint tightening, policy conservativeness, and coupled gamma effects through ablation.

## What This Step Cannot Claim

- It cannot claim hardware-safe converter operation.
- It cannot claim grid-code compliance or formal safety guarantees.
- It cannot claim advanced AI control.
- It cannot claim fully online safety-aware controller validation.

## Recommendation for Next Step

Use the generated tables for paper figure and claim synthesis. Do not tune selector weights to force a more favorable result; the honest result is the performance-safety-conservativeness trade-off shown by the materialized and ablated data.
