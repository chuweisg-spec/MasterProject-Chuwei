# Gamma Decomposition Key Findings

Generated: 2026-05-29

This Step 5E analysis uses existing reduced-order closed-loop sweep and Step 5C/5D result tables only. No MATLAB/Simulink simulations were run.

## A. Data Scope

1. Candidate-surface rows evaluated: 3072.
2. Selected-action surface rows evaluated: 2880.
3. Pairwise scalar-gamma comparison rows: 144 for scalar gamma values present in the 2D grid; scalar/decomposed joint-safe agreement ratio=1.

## B. Direct Answers

1. Dynamic safety and action-effort safety are conflicting in this grid. Pareto conflict appears in 12/12 SCR/disturbance groups.
2. Lower control effort worsens RoCoF on average; corr(effort, RoCoF)=-0.442297, corr(effort, score)=-0.770201.
3. The dominant dynamic violation metric is `proxy_rocof_abs_max` among selected-action unsafe rows.
4. Does RoCoF worsen when D is reduced? Yes within fixed SCR/disturbance/J groups: 48/48 D-RoCoF correlations are negative and 48/48 groups are monotonic nonincreasing as D rises; mean conditional corr=-0.999512 (global corr(D, RoCoF)=-0.0534693).
5. `gamma_effort` does not improve action-effort safe ratio by itself; it tightens action-effort limits, so satisfaction can only stay flat or fall for fixed selected actions.
6. `gamma_dynamic` reduces or preserves dynamic safe ratio because it tightens dynamic limits; the observed axis summaries are:
- gamma_dynamic=1: mean_dynamic_safe_ratio=0.455556.
- gamma_dynamic=1.25: mean_dynamic_safe_ratio=0.455556.
- gamma_dynamic=1.5: mean_dynamic_safe_ratio=0.333333.
- gamma_dynamic=2: mean_dynamic_safe_ratio=0.322222.
7. At gamma_dynamic=2 and gamma_effort=2, joint safety is not fully infeasible, but more restrictive: joint_safe_ratio=0.322222.
8. Strongest conflict groups:
- SCR=2, disturbance_mag=0.02, corr(effort, RoCoF)=-0.670289, corr(effort, score)=-0.775786.
- SCR=3, disturbance_mag=0.02, corr(effort, RoCoF)=-0.669977, corr(effort, score)=-0.844594.
- SCR=5, disturbance_mag=0.02, corr(effort, RoCoF)=-0.66951, corr(effort, score)=-0.824982.
- SCR=10, disturbance_mag=0.02, corr(effort, RoCoF)=-0.668822, corr(effort, score)=-0.828187.
- SCR=2, disturbance_mag=0.05, corr(effort, RoCoF)=-0.640774, corr(effort, score)=-0.751397.
9. The decomposed analysis supports a more valuable claim than scalar gamma alone because it separates dynamic-margin tightening from action-reserve conservativeness.
10. The final paper should describe both: scalar gamma as the Step 5D baseline, and decomposed gamma as the clearer interpretation of the conflict.
11. Further selector/model complexity is not needed for the current paper goal. The next step should be claim-evidence and figure synthesis, unless the goal changes to controller improvement.

## C. Gamma Effort Axis

- gamma_effort=1: mean_action_effort_safe_ratio=1.
- gamma_effort=1.25: mean_action_effort_safe_ratio=0.822222.
- gamma_effort=1.5: mean_action_effort_safe_ratio=0.822222.
- gamma_effort=2: mean_action_effort_safe_ratio=0.822222.

## D. Claim Boundary

These are proxy constraints inside a reduced-order retrospective analysis. They are not official grid-code limits, hardware limits, or a certified online safety-aware controller validation.
