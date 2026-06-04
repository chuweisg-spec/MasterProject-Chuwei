# Safety Campaign Plan Key Findings

Generated: 2026-05-29

This is campaign planning only. No MATLAB/Simulink simulations were run, no Simulink model was modified, and no safety-aware closed-loop control has been validated.

## Answers

1. Planned schedule/baseline rows: 480.
2. Unique dynamic simulations after deduplication: 36.
3. Reusable from `closed_loop_jd_sweep_summary.csv`: 36.
4. New MATLAB/Simulink simulations needed: 0.
5. Duplicate action rows removed by the unique simulation key: 444.

## Duplicate Actions by Controller

- `hard_min_violation`: 60 planned rows, 12 unique simulations, 48 duplicate rows; no SCR/disturbance groups changed J,D across gamma.
- `hard_best_performance`: 60 planned rows, 12 unique simulations, 48 duplicate rows; no SCR/disturbance groups changed J,D across gamma.
- `soft_penalty_1`: 60 planned rows, 12 unique simulations, 48 duplicate rows; no SCR/disturbance groups changed J,D across gamma.
- `nominal_fixed`: 60 planned rows, 12 unique simulations, 48 duplicate rows; no SCR/disturbance groups changed J,D across gamma.
- `best_fixed_performance`: 60 planned rows, 12 unique simulations, 48 duplicate rows; no SCR/disturbance groups changed J,D across gamma.
- `best_fixed_safe`: 60 planned rows, 24 unique simulations, 36 duplicate rows; 12 SCR/disturbance groups changed J,D across gamma.
- `oracle_safe_per_case`: 60 planned rows, 12 unique simulations, 48 duplicate rows; no SCR/disturbance groups changed J,D across gamma.
- `unconstrained_oracle_per_case`: 60 planned rows, 12 unique simulations, 48 duplicate rows; no SCR/disturbance groups changed J,D across gamma.

## Gamma Action Sensitivity

Gamma changed selected J,D actions for at least one controller.

- `hard_min_violation`: 0/12 SCR/disturbance groups changed selected J,D across gamma.
- `hard_best_performance`: 0/12 SCR/disturbance groups changed selected J,D across gamma.
- `soft_penalty_1`: 0/12 SCR/disturbance groups changed selected J,D across gamma.
- `nominal_fixed`: 0/12 SCR/disturbance groups changed selected J,D across gamma.
- `best_fixed_performance`: 0/12 SCR/disturbance groups changed selected J,D across gamma.
- `best_fixed_safe`: 12/12 SCR/disturbance groups changed selected J,D across gamma.
- `oracle_safe_per_case`: 0/12 SCR/disturbance groups changed selected J,D across gamma.
- `unconstrained_oracle_per_case`: 0/12 SCR/disturbance groups changed selected J,D across gamma.

When gamma does not change J,D or controller behavior, the dynamic performance trace is the same simulation. In those duplicate cases, gamma can change safety classification, violation severity, fallback labels, and conservativeness interpretation, but it cannot by itself create a different closed-loop transient response.

## Future Campaign Priorities

No new MATLAB/Simulink runs are required by this reuse plan; analyze the reusable reduced-order sweep rows first.
For future closed-loop campaign design, focus on fallback/no-safe groups:
- SCR=2, disturbance_mag=0.1, deployable unsafe rows=30.
- SCR=3, disturbance_mag=0.1, deployable unsafe rows=30.
- SCR=5, disturbance_mag=0.1, deployable unsafe rows=30.
- SCR=10, disturbance_mag=0.1, deployable unsafe rows=30.
- SCR=2, disturbance_mag=0.05, deployable unsafe rows=25.

## Oracle Boundary

Exclude these oracle baselines from deployable-controller claims: `oracle_safe_per_case`, `unconstrained_oracle_per_case`.

Oracle rows are offline upper bounds or performance references. They use per-case knowledge and are not realistic deployable controllers.

## Cannot Claim Yet

- Safety-aware closed-loop control has been validated.
- The reduced-order sweep rows are hardware validation.
- The proxy safety limits are grid-code or converter protection limits.
- Oracle baselines are deployable controllers.
- Dynamic performance differs across gamma when the selected action is duplicated.
