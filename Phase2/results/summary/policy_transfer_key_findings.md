# Policy Transfer Diagnostics

- Cases analyzed: 12
- One-shot and closed-loop best parameters match: 0
- Baseline near closed-loop optimal: 1
- baseline_near_closed_loop_optimal: 1
- one_shot_policy_transfer_failed: 11
- adaptive_policy_improved: 0
- inconclusive: 0

Interpretation rule:
- Baseline near-optimal uses the Step 16D closed-loop fixed sweep regret threshold: absolute regret <= 0.01, or relative regret <= 5% when the oracle score is positive.
- Static-policy transfer is read from the fixed J,D sweep when the one-shot policy-recommended J,D exists there; this analysis does not rerun MATLAB.
