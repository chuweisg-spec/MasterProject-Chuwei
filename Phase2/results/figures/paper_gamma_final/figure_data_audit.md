# Final Gamma Figure Data Audit

Generated: 2026-06-02

Canonical evidence directory: `Phase2/results/summary/gamma_final`

No MATLAB/Simulink runs are performed. Input CSV files are read-only.

The dynamic-only main figure uses `gamma_dynamic_only_summary_by_selector_gamma.csv` for trend lines and does not use `performance_score` as a dynamic-only metric.

`gamma_tradeoff_evaluated_results.csv` preserves the original `raw_json_path`; `raw_json_path_for_waveform` is a separate project-relative trace-access column for the representative waveform figure. Numerical metrics and selected-action values are not changed by figure generation.

## `fig1_framework_gamma_selector_not_plant.png`

- Placement: main
- Status: generated
- Source CSVs: conceptual; no CSV source
- Required columns: not applicable
- Filters used: None.
- Derived calculations: None.
- Panel definitions: Conceptual blocks: finite J/D grid, offline selector/evaluation, selected action, plant dynamics, direct metrics/proxies.
- Direction interpretation: No numeric direction; it defines the evidence chain.
- Claim type: formula-driven conceptual
- Supported claim: Gamma is a proxy-safety/conservativeness factor in offline selection, not a plant dynamics parameter.
- Must not be used to claim: Do not claim gamma is a plant input, hardware safety factor, online AI safety mechanism, or proof of safety.
- Caveat: Conceptual map only; no numerical result is reported.

## `fig2_gamma_action_mediation_ablation.png`

- Placement: main
- Status: generated
- Source CSVs: `gamma_tradeoff_pairwise_vs_gamma1.csv`
- Required columns: `selector_type`, `SCR`, `disturbance_mag`, `gamma`, `ablation_mode`, `baseline_gamma`, `delta_performance_score`, `delta_rocof_abs_max`, `delta_nadir_deviation`, `delta_settling_time_freq`, `delta_max_voltage_dev`, `delta_total_violation_severity`, `delta_normalized_control_effort`, `action_changed`, `dynamic_response_changed`
- Filters used: gamma=2 versus baseline_gamma=1; ablation_mode in constraint_only, policy_only, coupled_gamma.
- Derived calculations: Mean and min/max endpoint deltas by ablation_mode; action_changed and dynamic_response_changed fractions; bars average over the three gamma-sensitive selectors and tested SCR/disturbance scenarios.
- Panel definitions: Changed-row fraction plus delta_rocof_abs_max, delta_nadir_deviation, delta_normalized_control_effort, delta_total_violation_severity.
- Direction interpretation: Positive RoCoF/nadir/violation deltas are worse; negative normalized-effort delta means lower effort.
- Claim type: experiment-supported diagnostic
- Supported claim: Gamma-related dynamic changes appear when gamma changes selected actions; ablation panels separate action-mediated deltas from label-only changes.
- Must not be used to claim: Do not claim formal causal mediation, direct gamma physics, hardware safety, grid-code safety, or physical thresholds.
- Caveat: Diagnostic ablation only; not a formal causal mediation proof.

## `fig3_dynamic_only_gamma_trends.png`

- Placement: main
- Status: generated
- Source CSVs: `gamma_dynamic_only_summary_by_selector_gamma.csv`, `gamma_dynamic_only_evaluated_results.csv`
- Required columns: `selector_type`, `gamma`, `row_count`, `mean_dynamic_only_score`, `mean_frequency_only_score`, `mean_rocof_abs_max`, `mean_nadir_deviation`, `mean_settling_time_freq`, `mean_max_voltage_dev`, `mean_selected_J`, `mean_selected_D`, `mean_normalized_control_effort`, `SCR`, `disturbance_mag`, `selected_J`, `selected_D`, `normalized_control_effort`, `rocof_abs_max`, `nadir_deviation`, `settling_time_freq`, `max_voltage_dev`, `dynamic_only_score`, `frequency_only_score`, `candidate_count_for_scenario`, `dynamic_result_id`, `status`
- Filters used: All gamma values and all gamma-sensitive selectors; evaluated overlays use status=success rows.
- Derived calculations: Trend lines use precomputed selector/gamma means; shaded ranges use scenario-level min/max from evaluated rows.
- Panel definitions: 2x3 panels: mean_selected_D, mean_normalized_control_effort, mean_dynamic_only_score, mean_frequency_only_score, mean_rocof_abs_max, mean_nadir_deviation.
- Direction interpretation: Lower D/effort means lower selected action/effort proxy; higher dynamic-only, frequency-only, RoCoF, and nadir-deviation values are worse.
- Claim type: experiment-supported
- Supported claim: Increasing gamma shifts selected damping and normalized effort downward while dynamic-only, frequency-only, RoCoF, and nadir-deviation trends worsen.
- Must not be used to claim: Do not claim performance_score-only evidence, direct gamma physics, universal behavior, or hardware/grid-code safety.
- Caveat: Dynamic-only and frequency-only scores exclude selected J/D effort terms and normalized effort.

## `fig4_proxy_category_support_matrix.png`

- Placement: main
- Status: generated
- Source CSVs: `gamma_proxy_category_relationship_summary.csv`, `physical_proxy_tradeoff_support_matrix.csv`
- Required columns: `proxy_category`, `number_of_proxies`, `number_strong_support`, `number_partial_support`, `number_no_support`, `number_uninformative`, `recommended_paper_role`, `safe_wording`, `unsafe_wording_to_avoid`, `proxy_name`, `category`, `support_ratio`, `final_support_level`, `recommended_paper_usage`
- Filters used: All proxy categories and all proxy names.
- Derived calculations: Uses precomputed category support counts and proxy support ratios.
- Panel definitions: Category support-count panel and proxy-level support-ratio panel.
- Direction interpretation: Strong support means support for the reduced-order trade-off pattern only; peak magnitude proxies are caveats.
- Claim type: experiment-supported with formula-defined proxy categories
- Supported claim: RMS/energy proxies support the effort-side trade-off; peak magnitude proxies are caveats.
- Must not be used to claim: Do not claim all proxies improve or reduced-order proxies prove hardware safety.
- Caveat: Reduced-order proxies do not establish hardware safety or grid-code safety.

## `fig5_regime_direct_delta_heatmaps.png`

- Placement: main
- Status: generated
- Source CSVs: `gamma_dynamic_only_pairwise_vs_gamma1.csv`
- Required columns: `selector_type`, `SCR`, `disturbance_mag`, `gamma`, `baseline_gamma`, `delta_dynamic_only_score`, `delta_frequency_only_score`, `delta_rocof_abs_max`, `delta_nadir_deviation`, `delta_settling_time_freq`, `delta_max_voltage_dev`, `delta_selected_J`, `delta_selected_D`, `delta_normalized_control_effort`
- Filters used: gamma=2 versus baseline_gamma=1 across all gamma-sensitive selectors.
- Derived calculations: Mean endpoint deltas by SCR and disturbance magnitude across selectors.
- Panel definitions: Heatmaps for delta_selected_D, delta_normalized_control_effort, delta_rocof_abs_max, delta_nadir_deviation.
- Direction interpretation: Negative D/effort deltas mean lower selected damping/effort; positive RoCoF/nadir deltas are worse.
- Claim type: experiment-supported
- Supported claim: SCR/disturbance regimes change direct endpoint deltas in selected D, normalized effort, RoCoF, and nadir deviation.
- Must not be used to claim: Do not claim composite risk, weak-grid universality, physical risk probabilities, or universal thresholds.
- Caveat: Heatmaps show endpoint deltas, not physical risk probabilities or universal thresholds; proxy evidence is handled in Figure 4.

## `app_fig_selected_action_transition_heatmap.png`

- Placement: appendix
- Status: generated
- Source CSVs: `gamma_action_transition_by_selector_scenario.csv`
- Required columns: `selector_type`, `SCR`, `disturbance_mag`, `gamma_sequence`, `selected_J_by_gamma`, `selected_D_by_gamma`, `selected_action_tuple_by_gamma`, `action_changed_between_adjacent_gamma`, `action_changed_vs_gamma_1_by_gamma`, `number_of_unique_actions`, `first_gamma_where_action_changes`, `largest_action_jump_interval`
- Filters used: All selector/scenario transition rows.
- Derived calculations: Pipe-separated gamma and selected-D sequences are parsed into heatmap cells.
- Panel definitions: One selected-D heatmap per selector; x marks action changes versus gamma=1.
- Direction interpretation: Lower cell values are lower selected damping; x marks action transition only.
- Claim type: diagnostic
- Supported claim: Scenario-level selected action transitions across gamma.
- Must not be used to claim: Do not claim transition intervals are physical thresholds or action changes alone prove performance.
- Caveat: Transition locations are sampled-grid diagnostics only.

## `app_fig_representative_gamma_selected_frequency_response.png`

- Placement: appendix
- Status: generated
- Source CSVs: `gamma_tradeoff_evaluated_results.csv`
- Required columns: `selector_type`, `SCR`, `disturbance_mag`, `gamma`, `selected_J`, `selected_D`, `selected_action_tuple`, `normalized_control_effort`, `rocof_abs_max`, `nadir`, `nadir_deviation`, `dynamic_result_id`, `status`, `raw_json_path`, `raw_json_path_for_waveform`
- Filters used: First deterministic selector/SCR/disturbance pair with unique gamma=1 and gamma=2 rows, changed action, and JSON/CSV metric consistency.
- Derived calculations: Frequency deviation is freq - 50.0; JSON metrics are checked against selected CSV row where available.
- Panel definitions: Overlay of gamma=1 and gamma=2 frequency-deviation traces with selected J/D, RoCoF, and nadir-deviation annotations.
- Direction interpretation: More negative frequency deviation and larger RoCoF/nadir deviation are worse.
- Claim type: diagnostic example
- Supported claim: For one deterministic representative scenario, the frequency trace changes with the selected J/D action.
- Must not be used to claim: Do not claim a representative trace proves aggregate behavior or grid-code safety.
- Caveat: Representative trace only; aggregate evidence comes from direct deltas.

## `app_fig_surrogate_relationship_consistency.png`

- Placement: appendix
- Status: generated
- Source CSVs: `gamma_surrogate_relationship_consistency.csv`
- Required columns: `data_available`, `validation_protocol`, `model_config_id`, `model_name`, `feature_set_name`, `model_role`, `evidence_role`, `selector_type`, `tradeoff_direction_preserved`, `proxy_support_preserved`, `limitation_note`
- Filters used: data_available=true.
- Derived calculations: Preserved-rate diagnostics by model for trade-off direction and proxy support.
- Panel definitions: Grouped bars by model configuration.
- Direction interpretation: Higher preserved rate means offline relationship direction matched lookup evidence more often.
- Claim type: diagnostic robustness
- Supported claim: Offline surrogate checks preserve the relationship structure in bounded protocols.
- Must not be used to claim: Do not claim advanced AI, online AI safety, deployment-ready control, or physical validation.
- Caveat: Offline robustness only; not online AI control or deployment validation.

## `app_fig_proxy_slopes_by_proxy.png`

- Placement: appendix
- Status: generated
- Source CSVs: `gamma_proxy_slope_summary.csv`, `physical_proxy_tradeoff_support_matrix.csv`
- Required columns: `selector_type`, `SCR`, `disturbance_mag`, `proxy_name`, `proxy_category`, `slope_vs_gamma`, `endpoint_delta_vs_gamma_1`, `monotonicity`, `supports_tradeoff_direction`, `note`, `category`, `support_ratio`, `final_support_level`, `recommended_paper_usage`
- Filters used: All proxy slope rows and proxy support rows.
- Derived calculations: Mean endpoint delta versus gamma=1 by proxy; color by final support level.
- Panel definitions: Horizontal proxy-level endpoint-delta bars.
- Direction interpretation: Negative deltas support the claim only for RMS/energy-type proxies classified as support.
- Claim type: diagnostic
- Supported claim: Proxy-level slopes identify supporting proxies and caveats.
- Must not be used to claim: Do not claim sign alone proves support or hardware stress reduction.
- Caveat: Interpret support by proxy category and support level, not sign alone.

## `app_fig_dynamic_only_slope_summary.png`

- Placement: appendix
- Status: generated
- Source CSVs: `gamma_dynamic_only_slope_summary.csv`
- Required columns: `row_type`, `selector_type`, `row_count`, `dynamic_only_positive_slope_count`, `dynamic_only_negative_slope_count`, `dynamic_only_flat_slope_count`, `frequency_only_positive_slope_count`, `frequency_only_negative_slope_count`, `frequency_only_flat_slope_count`
- Filters used: row_type=selector_aggregate.
- Derived calculations: Uses precomputed positive/negative/flat slope counts.
- Panel definitions: Dynamic-only score and frequency-only score slope-count panels.
- Direction interpretation: Positive slope count indicates worsening score over sampled gamma values.
- Claim type: diagnostic
- Supported claim: Dynamic-only and frequency-only trend directions summarized across selector-scenario groups.
- Must not be used to claim: Do not claim slope classes are physical laws or replace direct RoCoF/nadir evidence.
- Caveat: Slope classes are sampled-grid diagnostics only.

## `app_fig_threshold_knee_diagnostic.png`

- Placement: appendix
- Status: generated
- Source CSVs: `gamma_threshold_knee_summary.csv`
- Required columns: `selector_type`, `SCR`, `disturbance_mag`, `metric`, `adjacent_gamma_intervals`, `absolute_change_by_interval`, `largest_change_interval`, `threshold_like`, `diagnostic_rule`, `note`
- Filters used: Selected action, dynamic, effort, and RMS/energy proxy metrics only.
- Derived calculations: Threshold-like fraction and most common largest-change interval by metric.
- Panel definitions: Horizontal diagnostic-rate bars with dominant interval labels.
- Direction interpretation: Higher rate means changes concentrate under the fixed diagnostic rule.
- Claim type: diagnostic
- Supported claim: Some sampled gamma changes concentrate in adjacent intervals under a fixed rule.
- Must not be used to claim: Do not claim physical gamma thresholds, hardware thresholds, or grid-code transition points.
- Caveat: Threshold-like labels are not physical gamma thresholds.
