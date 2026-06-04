# Final Result Analysis

## Modelling pipeline summary

- The project progressed from fixed-parameter VSM simulation to one-shot J/D sweeps, closed-loop segmented evaluation, policy-transfer diagnostics, closed-loop-derived gain scheduling, objective sensitivity, and a focused D-boundary check.
- Step 17 does not rerun MATLAB. It consolidates existing CSV and raw JSON artifacts into final tables, figures, and interpretation.

## Validation summary

- Original closed-loop campaign successful rows: 36/36.
- Refined closed-loop-derived campaign successful rows: 24/24.
- Canonical signals remain freq, voltage, P, and Q; this analysis only reads existing outputs.

## Campaign integrity status

- original_closed_loop_campaign: pass; summary rows 36, success rows 36, aggregate action rows 360/360, per-case logs 36/36. OK: aggregate and per-case action logs match summary action_count.
- refined_closed_loop_campaign: pass; summary rows 24, success rows 24, aggregate action rows 240/240, per-case logs 24/24. OK: aggregate and per-case action logs match summary action_count.

## One-shot transfer failure

- One-shot and closed-loop best parameters matched in 0/12 transfer-diagnostic cases.
- The transfer-failure label appeared in 11/12 cases.
- This means the one-shot optimum should not be treated as a reliable closed-loop schedule.

## Original campaign result

- Original one-shot gain schedule: RoCoF improved in 0/12 cases, nadir deviation improved in 0/12 cases, and at least one metric worsened in 5 cases.
- AI surrogate: RoCoF improved in 5/12 cases, nadir deviation improved in 5/12 cases, and at least one metric worsened in 3 cases.
- No-overclaim statement for AI surrogate: the AI result is evidence about this score surrogate and this grid only; it is not proof of adaptive-control superiority, online learning, or real-time AI control.

## Refined closed-loop-derived policy result

- Closed-loop-derived gain schedule: RoCoF improved in 12/12 cases, nadir deviation improved in 12/12 cases, and at least one metric worsened in 3 cases.
- No-overclaim statement for closed-loop-derived gain schedule: it is derived from the closed-loop sweep and is not independent generalization.

## Objective sensitivity result

- Objective weights and near-optimal threshold are reported explicitly below; baseline near-optimal means regret <= absolute threshold or relative threshold.
- current: w_rocof=0.3, w_nadir=0.25, w_settling=0.2, w_voltage=0.15, w_J=0.05, w_D=0.05; near-optimal thresholds abs<=0.01, rel<=0.05.
- no_effort: w_rocof=0.35, w_nadir=0.3, w_settling=0.2, w_voltage=0.15, w_J=0, w_D=0; near-optimal thresholds abs<=0.01, rel<=0.05.
- balanced_effort: w_rocof=0.25, w_nadir=0.25, w_settling=0.15, w_voltage=0.15, w_J=0.1, w_D=0.1; near-optimal thresholds abs<=0.01, rel<=0.05.
- high_effort: w_rocof=0.2, w_nadir=0.2, w_settling=0.15, w_voltage=0.15, w_J=0.15, w_D=0.15; near-optimal thresholds abs<=0.01, rel<=0.05.
- d_effort_high: w_rocof=0.25, w_nadir=0.25, w_settling=0.15, w_voltage=0.15, w_J=0.05, w_D=0.15; near-optimal thresholds abs<=0.01, rel<=0.05.
- Current/performance-heavy objective: baseline near-optimal in 1/12 cases; dominant best D = 4.0.
- High-effort objective: baseline near-optimal in 10/12 cases; dominant best D = 2.0.
- Objective sensitivity changes the conclusion: performance-heavy objectives favor high D, while high-effort objectives make the fixed baseline near-optimal in most cases.

## D-boundary result

- D=8 was the upper-boundary winner in 6/6 focused-grid groups.
- This shows D=4 was not saturated in the tested focused grid.
- The D-boundary check covered only focused cases, not all possible operating points.
- D=8 being best in the focused tests means physical constraints are missing from the objective; it is not evidence that D=8 is a real engineering optimum.
- Without physical converter current, energy, delay, and saturation constraints, further increasing D is not a meaningful engineering optimum.

## Final answer: Is more optimization justified?

Adaptive VSM parameter scheduling can improve transient metrics when the schedule is optimized for the same closed-loop objective and when control effort is weakly penalized. However, the improvement is not universal and is highly dependent on damping/control-effort assumptions. In the absence of converter current, energy, delay, and saturation constraints, further increasing damping is not a physically meaningful optimization direction.

Therefore more offline numerical optimization is not justified as the next thesis step. The next useful work is to add missing physical constraints or validate the schedule on a genuinely independent operating set.

## Limitations

- The refined schedule is evaluated on the same closed-loop objective surface from which it was derived.
- The AI surrogate is not a demonstrated real-time adaptive controller.
- Converter current limits, energy limits, delays, saturation, and measurement noise are not represented in the optimization objective.
- The D-boundary check is focused, not an unlimited proof that D=8 is physically optimal.

## Recommended future work

- Add converter current, energy, delay, and saturation constraints before extending damping searches.
- Test the final schedule on withheld SCR/disturbance combinations and changed operating points.
- Report objective weights next to every optimization claim.
- Keep the fixed baseline in all comparisons because high-effort objectives can make it near-optimal.

## Source continuity check

- The Step 16E refinement findings were consumed as prior context; Step 17 restates the conclusion using the final consolidated tables.
