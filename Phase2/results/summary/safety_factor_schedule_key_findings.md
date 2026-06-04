# Safety-Factor Schedule Key Findings

Generated: 2026-05-29

This is offline schedule generation from existing sweep data. It does not validate a safety-aware controller, run new simulations, or prove real-grid or hardware safety.

## Scope

- Main selector for directional findings: `hard_min_violation`.
- Gamma values: 1, 1.1, 1.25, 1.5, 2.
- Candidate diagnostic rows: 2880.
- Baselines generated: best_fixed_performance, best_fixed_safe, nominal_fixed, oracle_safe_per_case, unconstrained_oracle_per_case.

## Answers

1. Did gamma change selected J,D? No; 0/12 SCR/disturbance groups changed at least one selected J,D pair across gamma for the main selector.
2. Did safe_candidate_count shrink as gamma increased? Yes for the main selector.
- gamma=1 mean safe_candidate_count=4.
- gamma=1.1 mean safe_candidate_count=1.33333.
- gamma=1.25 mean safe_candidate_count=1.33333.
- gamma=1.5 mean safe_candidate_count=1.33333.
- gamma=2 mean safe_candidate_count=0.666667.
3. How often was fallback needed by gamma?
- gamma=1 fallback_rate: hard_best_performance=0.333333, hard_min_violation=0.333333, soft_penalty_1=0.
- gamma=1.1 fallback_rate: hard_best_performance=0.666667, hard_min_violation=0.666667, soft_penalty_1=0.
- gamma=1.25 fallback_rate: hard_best_performance=0.666667, hard_min_violation=0.666667, soft_penalty_1=0.
- gamma=1.5 fallback_rate: hard_best_performance=0.666667, hard_min_violation=0.666667, soft_penalty_1=0.
- gamma=2 fallback_rate: hard_best_performance=0.666667, hard_min_violation=0.666667, soft_penalty_1=0.
4. Which selector type was most conservative? `hard_min_violation` by highest selected safe ratio and lowest mean violation severity (safe_ratio=0.4, mean_severity=1.15071, mean_score=0.108308).
5. Which SCR/disturbance groups had no safe candidate?
- SCR=2, disturbance_mag=0.05, gamma=1.1.
- SCR=2, disturbance_mag=0.05, gamma=1.25.
- SCR=2, disturbance_mag=0.05, gamma=1.5.
- SCR=2, disturbance_mag=0.05, gamma=2.
- SCR=2, disturbance_mag=0.1, gamma=1.
- SCR=2, disturbance_mag=0.1, gamma=1.1.
- SCR=2, disturbance_mag=0.1, gamma=1.25.
- SCR=2, disturbance_mag=0.1, gamma=1.5.
- SCR=2, disturbance_mag=0.1, gamma=2.
- SCR=3, disturbance_mag=0.05, gamma=1.1.
- SCR=3, disturbance_mag=0.05, gamma=1.25.
- SCR=3, disturbance_mag=0.05, gamma=1.5.
- SCR=3, disturbance_mag=0.05, gamma=2.
- SCR=3, disturbance_mag=0.1, gamma=1.
- SCR=3, disturbance_mag=0.1, gamma=1.1.
- SCR=3, disturbance_mag=0.1, gamma=1.25.
- SCR=3, disturbance_mag=0.1, gamma=1.5.
- SCR=3, disturbance_mag=0.1, gamma=2.
- SCR=5, disturbance_mag=0.05, gamma=1.1.
- SCR=5, disturbance_mag=0.05, gamma=1.25.
- SCR=5, disturbance_mag=0.05, gamma=1.5.
- SCR=5, disturbance_mag=0.05, gamma=2.
- SCR=5, disturbance_mag=0.1, gamma=1.
- SCR=5, disturbance_mag=0.1, gamma=1.1.
- SCR=5, disturbance_mag=0.1, gamma=1.25.
- SCR=5, disturbance_mag=0.1, gamma=1.5.
- SCR=5, disturbance_mag=0.1, gamma=2.
- SCR=10, disturbance_mag=0.05, gamma=1.1.
- SCR=10, disturbance_mag=0.05, gamma=1.25.
- SCR=10, disturbance_mag=0.05, gamma=1.5.
- SCR=10, disturbance_mag=0.05, gamma=2.
- SCR=10, disturbance_mag=0.1, gamma=1.
- SCR=10, disturbance_mag=0.1, gamma=1.1.
- SCR=10, disturbance_mag=0.1, gamma=1.25.
- SCR=10, disturbance_mag=0.1, gamma=1.5.
- SCR=10, disturbance_mag=0.1, gamma=2.
6. Did selected performance worsen as gamma increased? No for the main selector based on first-to-last mean score.
- gamma=1 mean selected performance score=0.108308.
- gamma=1.1 mean selected performance score=0.108308.
- gamma=1.25 mean selected performance score=0.108308.
- gamma=1.5 mean selected performance score=0.108308.
- gamma=2 mean selected performance score=0.108308.
7. Did selected violation severity decrease as gamma increased? No for the main selector based on first-to-last mean severity.
- gamma=1 mean selected violation severity=0.541484.
- gamma=1.1 mean selected violation severity=0.695632.
- gamma=1.25 mean selected violation severity=0.926855.
- gamma=1.5 mean selected violation severity=1.34792.
- gamma=2 mean selected violation severity=2.24168.
8. What does this suggest for the next closed-loop campaign? Use the generated schedules as offline candidates, prioritize the gamma values and SCR/disturbance groups where fallback appears, and keep a minimal campaign that compares performance-only, hard-min-violation, hard-best-performance, and soft-penalty schedules without changing model equations.
9. What cannot be claimed yet? These tables do not show closed-loop safety-factor-aware control, formal safety guarantees, grid-code compliance, hardware safety, or superiority of any deployable controller.

Proxy limits remain study diagnostics only. No thresholds were tuned here to force a desired result.
