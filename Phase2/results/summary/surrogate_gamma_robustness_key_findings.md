# Surrogate Gamma Scheduling Robustness Key Findings

Generated: 2026-05-31

This Step 5I-C artifact uses learned surrogate predictions for offline action selection and existing true sweep metrics for final evaluation. No MATLAB/Simulink simulations were run.

## Direct Answers

1. How many surrogate-driven schedule rows were generated? 2700 rows.
2. Was selection based only on surrogate predictions? Yes. Candidate dynamic and physical metrics were passed to the selector only through `predicted_*` values.
3. Was final evaluation based only on true sweep metrics? Yes. Selected J,D actions were rejoined to `surrogate_training_dataset.csv` true metrics by SCR, disturbance, J, and D.
4. Which model_config is primary evidence? `random_forest__base_features`.
5. Does `random_forest__base_features` reproduce gamma-induced action changes? Yes, in 36/36 selector-scenario groups.
6. Does it reproduce the performance-effort trade-off direction? Yes, preserved in 12/12 non-baseline selector-gamma summaries.
7. Does it reproduce the Step 5H physical proxy conclusion? Mixed: 10/12 support Step 5H, 2/12 weaken it.
8. Does ExtraTrees agree or differ? ExtraTrees broadly agrees: preserved-rate=1 versus primary=1.
9. Does KNN differ from learned surrogates? KNN broadly agrees: preserved-rate=1 versus primary=1.
10. Does base_plus_effort change the conclusion? It weakens with effort features: base=1, base_plus_effort=0.833333.
11. Does leave-one-scenario-out support surrogate robustness? leave-one-scenario-out: supports bounded surrogate robustness; preserved-rate=1.
12. Does leave-one-SCR-out support or weaken it? leave-one-SCR-out: supports bounded surrogate robustness; preserved-rate=0.833333.
13. Does leave-one-disturbance-out fail or only weaken the claim? leave-one-disturbance-out: does not fail the trend, but remains a hard stress-test limitation; preserved-rate=1.
14. Should the final paper claim surrogate-robustness, partial surrogate-robustness, or lookup-only robustness? partial learned-surrogate robustness.
15. What claims must be avoided? Avoid deployment-ready AI control, online adaptive control, formal safety guarantees, hardware/grid-code safety, and any claim that surrogate predictions were used for final performance evaluation.

## Additional Audit Notes

- Evaluated rows generated: 2700.
- Primary lookup comparison: mean action_match_rate=0.783333, mean performance regret=0.00324047.
- Random split was not used for scheduling robustness.
- `leave_one_disturbance_out` remains a hard extrapolation stress test, not a strong-evidence protocol.
