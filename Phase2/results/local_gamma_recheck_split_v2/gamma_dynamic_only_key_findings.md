# Dynamic-only gamma sensitivity key findings

## Formula-defined relationships

- Each dynamic metric is min-max normalized within its own (SCR, disturbance_mag) group using all candidate J/D sweep rows in the candidate CSV.
- If a metric has zero range inside a group, its normalized value is set to 0.0 and the corresponding zero-range flag is recorded.
- dynamic_only_score = mean(norm_rocof_abs_max, norm_nadir_deviation, norm_settling_time_freq, norm_max_voltage_dev).
- frequency_only_score = mean(norm_rocof_abs_max, norm_nadir_deviation).
- selected_J, selected_D, and normalized_control_effort are reported as context but are not score terms.

## Data-supported dynamic-only findings

- Evaluated gamma-selected rows: 180.
- Pairwise non-baseline rows compared against gamma=1.0: 144.
- Zero-range normalized metric flags observed: 0.

Gamma=1.0 to gamma=2.0 mean score changes by selector:
- gamma_effort_budget: delta mean_dynamic_only_score=0.0942335, delta mean_frequency_only_score=0.127537.
- gamma_pareto_preference: delta mean_dynamic_only_score=0.104155, delta mean_frequency_only_score=0.129127.
- gamma_risk_effort_linear: delta mean_dynamic_only_score=0.104155, delta mean_frequency_only_score=0.129127.

Slope direction counts across selector/scenario groups:
- gamma_effort_budget: dynamic_only +/12, -/0, flat/0; frequency_only +/12, -/0, flat/0.
- gamma_pareto_preference: dynamic_only +/12, -/0, flat/0; frequency_only +/12, -/0, flat/0.
- gamma_risk_effort_linear: dynamic_only +/12, -/0, flat/0; frequency_only +/12, -/0, flat/0.
- ALL: dynamic_only +/36, -/0, flat/0; frequency_only +/36, -/0, flat/0.

## Limitations

- This is an analysis-only diagnostic over existing local reproduction CSVs; it did not rerun MATLAB or Simulink.
- The normalized dynamic-only scores are relative within each physical scenario, so absolute magnitudes are not directly comparable across SCR/disturbance groups.
- The analysis does not prove hardware safety, grid-code safety, or direct plant effects of gamma.
- Any observed gamma relationship is mediated by selected J/D actions already present in the input result table; gamma is not treated as a physical plant parameter here.
