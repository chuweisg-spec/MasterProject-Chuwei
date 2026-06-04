# Closed-Loop Policy Refinement Key Findings

- One-shot-derived gain scheduling failed to transfer to closed-loop.
  Evidence: one-shot and closed-loop best params match in 0/12 cases; one_shot_policy_transfer_failed appears in 11/12 cases.
- Closed-loop-derived scheduling is the appropriate next comparison because it uses the same segmented closed-loop evaluation surface as the campaign.
- Under the current performance-heavy objective, D=4 is selected in 12/12 scenarios.
- Objective sensitivity changes the interpretation: when J/D effort penalties are increased, the fixed baseline becomes near-optimal in more scenarios.
  balanced_effort: baseline near-optimal in 8/12 cases; D=4 selected in 6/12 cases.
  high_effort: baseline near-optimal in 10/12 cases; D=4 selected in 0/12 cases.
  d_effort_high: baseline near-optimal in 9/12 cases; D=4 selected in 3/12 cases.
- Therefore any improvement claim must state the objective weights and control-effort assumptions. Without that, the claim is underspecified.

Next real-world test: run the closed-loop-derived gain-scheduled campaign and compare it against the fixed baseline using the same objective definition.
