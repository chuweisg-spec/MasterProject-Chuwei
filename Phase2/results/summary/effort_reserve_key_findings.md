# Effort Reserve Robustness Key Findings

Generated: 2026-05-29

This Step 5F analysis uses existing reduced-order result tables only. No MATLAB/Simulink simulations were run.

## A. Data Scope

1. Candidate-surface rows evaluated: 3072.
2. Selected-action surface rows evaluated: 2880.
3. Pareto SCR/disturbance groups evaluated: 12.

## B. Direct Answers

1. Why was this robustness check needed? Step 5E used absolute J/D action-effort limits; because `proxy_D_effort` has base_limit=8.0 and the current D grid stops at 4.0, D was not binding up to gamma_effort=2.0. That made the effort-safety interpretation depend too much on J.
2. Does the normalized effort definition make D effort binding? Yes, within this proxy definition: D enters `normalized_control_effort` directly. Candidate rows where D position alone exceeded the active limit: 576; unsafe rows where J position was within the limit but D pushed the mean effort over the limit: 144.
3. Does lower normalized effort still worsen RoCoF? Yes; corr(normalized effort, RoCoF)=-0.442297, corr(normalized effort, score)=-0.770201.
4. Do all SCR/disturbance groups still show Pareto conflict? Yes: 12/12 groups are flagged.
5. Does the Step 5E conclusion hold under normalized effort reserve? Yes; Step 5E conflict flags match the normalized-effort conflict flags for every group: yes.
6. Does this strengthen the final paper claim? Yes, but only within the reduced-order proxy-analysis boundary.
7. Is further model/selector complexity needed now? Further selector/model complexity is not needed for the current paper goal; proceed to claim-evidence and figure synthesis.

## C. Normalized Effort Axis

- gamma_effort=1: mean_normalized_effort_safe_ratio=1.
- gamma_effort=1.25: mean_normalized_effort_safe_ratio=0.822222.
- gamma_effort=1.5: mean_normalized_effort_safe_ratio=0.644444.
- gamma_effort=2: mean_normalized_effort_safe_ratio=0.644444.

## D. Joint Safety Axis

- gamma_effort=1: mean_joint_safe_ratio_normalized_effort=0.391667.
- gamma_effort=1.25: mean_joint_safe_ratio_normalized_effort=0.330556.
- gamma_effort=1.5: mean_joint_safe_ratio_normalized_effort=0.241667.
- gamma_effort=2: mean_joint_safe_ratio_normalized_effort=0.241667.

## E. Claim Boundary

This is a proxy effort-reserve robustness check over a finite candidate grid. It is not a hardware limit, not a grid-code safety claim, and not validation of a real online controller.
