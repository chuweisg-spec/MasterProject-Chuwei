# Final Gamma-Performance Figure Plan

Generated: 2026-06-02

Scope: paper figure plan only. This plan is based on existing Python figure code, tests, and CSV/JSON artifacts. It does not request new MATLAB/Simulink runs, selector changes, Simulink model edits, source CSV value edits, or figure generation.

Final claim to support: in a reduced-order offline VSM scheduling study over a finite J/D candidate grid, increasing the proxy-safety/conservativeness factor gamma changes the selected inertia-damping action, shifts the selected action toward lower damping and lower normalized control effort, and this action-mediated shift worsens frequency dynamic performance, especially RoCoF and nadir deviation, while reducing RMS/energy-type effort proxies. The trade-off is proxy-dependent and does not imply hardware safety, grid-code safety, online AI safety, advanced AI control, or universal physical thresholds.

Important separation:

- Formula-driven relationship: gamma enters selector/evaluation formulas and candidate admissibility or preference logic. Gamma is not a Simulink plant parameter.
- Experiment-supported relationship: selected J/D actions and resulting dynamic/proxy metrics are observed from existing reduced-order simulation outputs and offline analysis CSVs.
- Diagnostic relationship: ablation, mediation, threshold/knee, surrogate, and regime summaries help interpret the evidence but must not be treated as causal proof or physical law.

Existing figure-code audit:

- `Phase2/experiments/generate_paper_figures.py` currently makes `fig6_surrogate_relationship_consistency.png` a main figure. For the final claim, this should move to appendix or table unless the manuscript explicitly needs a surrogate robustness figure.
- The current `fig5_regime_tradeoff_heatmap.png` uses `gamma_regime_summary_by_scr_disturbance.csv` and the composite `tradeoff_strength_score`. The final main figure should instead use direct metric deltas from pairwise CSVs.
- The current `fig3_action_performance_tradeoff.png` includes `performance_score`. The final dynamic-performance main figure should use dynamic-only outputs and direct metrics, not `performance_score` alone.
- The current `fig1_framework_schematic.png` says "gamma safety factor". The final schematic should say proxy-safety/conservativeness factor and explicitly show gamma outside the plant dynamics.

Canonical evidence decision:

- The final paper plotting pipeline must default to `Phase2/results/summary/gamma_final/`.
- Deprecated local recheck folders are not plotting sources and must not be the silent default source folder for manuscript figures.
- The dedicated plotting script should accept `--gamma-evidence-dir` and default it to `Phase2/results/summary/gamma_final/`.
- The canonical `gamma_final` CSVs are copied evidence artifacts with values preserved; source result CSV values must not be modified.
- For `gamma_tradeoff_evaluated_results.csv`, the canonical copy preserves the original `raw_json_path` and adds `raw_json_path_for_waveform` as a separate project-relative trace-access column. This column is for waveform plotting only and does not change metric or selected-action values.

## Main Figure 1

1. Figure filename: `fig1_framework_gamma_selector_not_plant.png`
2. Placement: main paper
3. Exact claim supported: gamma is a proxy-safety/conservativeness factor used by the offline selector/evaluation layer; gamma changes dynamic performance only if it changes the selected J/D action. Gamma does not directly enter the Simulink plant dynamics.
4. Claim type: formula-driven/conceptual. It is not empirical evidence.
5. Exact source CSV paths: none required for the schematic. Optional audit references are `Phase2/results/summary/gamma_final/gamma_tradeoff_evaluated_results.csv` and `Phase2/results/summary/gamma_final/gamma_action_transition_by_selector_scenario.csv` only to name the observed action-selection outputs.
6. Exact required columns: none for drawing. Optional audit columns: `gamma`, `selector_type`, `selected_J`, `selected_D`, `dynamic_result_id`, `raw_json_path`, `raw_json_path_for_waveform`.
7. Filters used: none.
8. Derived calculations: none.
9. X-axis, y-axis, panel definitions: no numeric axes. Suggested blocks: candidate grid and plant output metrics -> offline selector/evaluation with gamma -> selected action `(J,D)` -> Simulink/reduced-order plant dynamics using selected `(J,D)` only -> direct dynamic metrics and proxy metrics. Add an explicit "not a plant input" marker from gamma to plant.
10. Direction interpretation: no direction interpretation. The figure defines the evidence chain only.
11. Must not be used to claim: gamma directly affects plant physics; gamma is a hardware safety factor; gamma is an online AI safety mechanism; the framework proves safety.
12. Caption caveats: "Conceptual schematic only. Gamma is applied in offline selector/evaluation logic and affects dynamic metrics only through the selected J/D action in this reduced-order finite-grid study."

## Main Figure 2

1. Figure filename: `fig2_gamma_action_mediation_ablation.png`
2. Placement: main paper
3. Exact claim supported: dynamic metric changes are action-mediated. When gamma changes only an evaluation/constraint label without changing the selected action, dynamic deltas should not be interpreted as direct gamma physics; when the coupled gamma selection changes action, direct dynamic and effort deltas appear.
4. Claim type: experiment-supported diagnostic. The "gamma is not a plant parameter" part is formula-driven, but the ablation deltas are data-supported diagnostics.
5. Exact source CSV paths: `Phase2/results/summary/gamma_final/gamma_tradeoff_pairwise_vs_gamma1.csv`
6. Exact required columns: `selector_type`, `SCR`, `disturbance_mag`, `gamma`, `ablation_mode`, `baseline_gamma`, `delta_performance_score`, `delta_rocof_abs_max`, `delta_nadir_deviation`, `delta_settling_time_freq`, `delta_max_voltage_dev`, `delta_total_violation_severity`, `delta_normalized_control_effort`, `action_changed`, `dynamic_response_changed`
7. Filters used: compare `gamma=2` to `baseline_gamma=1`; include `ablation_mode in {"constraint_only", "policy_only", "coupled_gamma"}`; include all three gamma-sensitive selectors unless the caption states a selector-specific panel. If page space is tight, aggregate over `selector_type`, `SCR`, and `disturbance_mag` by ablation mode with uncertainty/range markers.
8. Derived calculations: `delta = gamma2 - gamma1` values are already materialized in the CSV. For plotting, summarize by `ablation_mode` and optionally `selector_type`: mean/median `delta_rocof_abs_max`, mean/median `delta_nadir_deviation`, mean/median `delta_normalized_control_effort`, mean/median `delta_total_violation_severity`, and fraction of rows where `action_changed=true` or `dynamic_response_changed=true`.
9. X-axis, y-axis, panel definitions: x-axis `ablation_mode`; y-axis direct delta or fraction. Recommended panels: action-changed/dynamic-response-changed fraction, `delta_rocof_abs_max`, `delta_nadir_deviation`, `delta_normalized_control_effort`, and `delta_total_violation_severity`. If five panels are too dense, use action-changed/dynamic-response-changed as a top annotation strip and keep the four metric panels.
10. Direction interpretation: positive `delta_rocof_abs_max` is worse; positive `delta_nadir_deviation` is worse; positive `delta_settling_time_freq` is worse; positive `delta_max_voltage_dev` is worse; positive `delta_total_violation_severity` means larger selector/evaluation violation severity; negative `delta_normalized_control_effort` means lower normalized control effort. Larger action-change fraction means gamma changed the selected candidate more often.
11. Must not be used to claim: causal proof of mediation; direct gamma physics; hardware safety; grid-code compliance; universal thresholds.
12. Caption caveats: "Pairwise deltas are relative to gamma=1 over the tested finite J/D grid. The ablation is a diagnostic consistency check, not a formal causal mediation proof."

## Main Figure 3

1. Figure filename: `fig3_dynamic_only_gamma_trends.png`
2. Placement: main paper
3. Exact claim supported: increasing gamma shifts selected actions toward lower damping/lower normalized effort and worsens direct dynamic performance, especially RoCoF and nadir deviation, when evaluated with dynamic-only outputs rather than `performance_score` alone.
4. Claim type: experiment-supported.
5. Exact source CSV paths: primary trend lines from `Phase2/results/summary/gamma_final/gamma_dynamic_only_summary_by_selector_gamma.csv`; scatter/range overlays from `Phase2/results/summary/gamma_final/gamma_dynamic_only_evaluated_results.csv`; optional endpoint annotations from `Phase2/results/summary/gamma_final/gamma_dynamic_only_pairwise_vs_gamma1.csv`
6. Exact required columns: from summary by selector/gamma: `selector_type`, `gamma`, `row_count`, `mean_dynamic_only_score`, `mean_frequency_only_score`, `mean_rocof_abs_max`, `mean_nadir_deviation`, `mean_settling_time_freq`, `mean_max_voltage_dev`, `mean_selected_J`, `mean_selected_D`, `mean_normalized_control_effort`. From evaluated overlays: `selector_type`, `SCR`, `disturbance_mag`, `gamma`, `selected_J`, `selected_D`, `normalized_control_effort`, `rocof_abs_max`, `nadir_deviation`, `settling_time_freq`, `max_voltage_dev`, `dynamic_only_score`, `frequency_only_score`, `candidate_count_for_scenario`, `dynamic_result_id`, `status`. From pairwise overlay: `baseline_gamma`, `delta_dynamic_only_score`, `delta_frequency_only_score`, `delta_rocof_abs_max`, `delta_nadir_deviation`, `delta_selected_J`, `delta_selected_D`, `delta_normalized_control_effort`.
7. Filters used: `status="success"`; all tested gamma values for trend lines; all three gamma-sensitive selectors. For endpoint annotations, use `gamma=2` vs `baseline_gamma=1`. Do not filter to only scenarios with action changes unless clearly labeled as an action-changed subset.
8. Derived calculations: trend lines use the precomputed summary means by `selector_type` and `gamma`; overlay ranges may compute min/max or quantile bands from evaluated rows by `selector_type` and `gamma`; optional endpoint `delta = gamma2 - gamma1`. Dynamic-only and frequency-only scores are already derived from direct metric normalizations over each scenario's candidate grid and exclude selected J/D effort terms and normalized control effort.
9. X-axis, y-axis, panel definitions: x-axis `gamma`. Suggested panels: mean selected `D`, mean `normalized_control_effort`, mean `rocof_abs_max`, mean `nadir_deviation`, and mean `frequency_only_score` or `dynamic_only_score`. Use selector as color/line style. If five panels are too dense, make four panels: selected `D`, normalized effort, RoCoF, nadir deviation; keep score in appendix/table.
10. Direction interpretation: lower selected `D` means lower damping candidate; lower `normalized_control_effort` means lower normalized J/D effort proxy; larger `rocof_abs_max` is worse; larger `nadir_deviation` is worse; larger `dynamic_only_score` or `frequency_only_score` is worse because it aggregates normalized direct dynamic metrics.
11. Must not be used to claim: gamma directly worsens plant dynamics; `performance_score` alone proves dynamic degradation; lower control effort is safer in hardware; all grids/disturbances/controllers would behave this way.
12. Caption caveats: "Dynamic-only and frequency-only scores are finite-grid normalized diagnostics computed from direct dynamic metrics and exclude selected J/D effort terms and normalized control effort. Gamma enters offline selection only, so trend changes are interpreted through selected action changes."

## Main Figure 4

1. Figure filename: `fig4_proxy_category_support_matrix.png`
2. Placement: main paper
3. Exact claim supported: the effort-side trade-off is proxy-dependent. RMS and energy-type post-disturbance proxies support the lower-effort side of the claim, while peak current/apparent-power magnitude proxies are caveats and do not support a blanket "higher gamma improves safety" statement.
4. Claim type: experiment-supported with formula-driven proxy category definitions.
5. Exact source CSV paths: `Phase2/results/summary/gamma_final/gamma_proxy_category_relationship_summary.csv`; `Phase2/results/summary/gamma_final/physical_proxy_tradeoff_support_matrix.csv`; optional category/formula audit from `Phase2/results/summary/gamma_final/physical_proxy_taxonomy.csv`
6. Exact required columns: from category summary: `proxy_category`, `number_of_proxies`, `number_strong_support`, `number_partial_support`, `number_no_support`, `number_uninformative`, `mean_slope_vs_gamma`, `mean_endpoint_delta_vs_gamma_1`, `recommended_paper_role`, `safe_wording`, `unsafe_wording_to_avoid`. From support matrix: `proxy_name`, `category`, `support_ratio`, `final_support_level`, `recommended_paper_usage`. From taxonomy if used: `formula_or_meaning`, `lower_is_lower_proxy_effort`, `limitation`, `paper_usage_boundary`.
7. Filters used: include all proxy categories and all proxy names. If adding trend dots, filter `policy_gamma=2` vs `baseline_gamma=1` in `Phase2/results/summary/gamma_final/physical_proxy_selected_action_trends_by_gamma.csv` using `selector_type` facets.
8. Derived calculations: category-level support counts are already materialized. Optional derived display: `support_share = number_strong_support / number_of_proxies`; proxy-level support uses existing `support_ratio` and `final_support_level`.
9. X-axis, y-axis, panel definitions: panel A: stacked support counts by `proxy_category`. Panel B: proxy-level support ratio by `proxy_name`, grouped by `category` and colored by `final_support_level`. Optional panel C/table note: safe wording vs unsafe wording by category.
10. Direction interpretation: lower RMS/energy proxy values mean lower reduced-order effort proxy only; lower peak magnitude proxy values do not automatically mean hardware safety. `strong_support` means the proxy supports the specific performance-effort trade-off pattern in the tested data, not a safety guarantee.
11. Must not be used to claim: all proxies improve; peak current or apparent-power proxies prove safety; proxy reductions imply converter thermal/current limits; hardware safety or grid-code compliance.
12. Caption caveats: "Proxy categories are reduced-order trace-derived diagnostics. RMS/energy proxies support the trade-off; peak magnitude proxies are caveats and should not be described as positive safety evidence."

## Main Figure 5

1. Figure filename: `fig5_regime_direct_delta_heatmaps.png`
2. Placement: main paper
3. Exact claim supported: SCR/disturbance regimes change the strength and direction of the action-mediated trade-off when measured with direct metric deltas, not only with a composite trade-off score.
4. Claim type: experiment-supported.
5. Exact source CSV paths: `Phase2/results/summary/gamma_final/gamma_dynamic_only_pairwise_vs_gamma1.csv`
6. Exact required columns: from dynamic-only pairwise: `selector_type`, `SCR`, `disturbance_mag`, `gamma`, `baseline_gamma`, `delta_dynamic_only_score`, `delta_frequency_only_score`, `delta_rocof_abs_max`, `delta_nadir_deviation`, `delta_settling_time_freq`, `delta_max_voltage_dev`, `delta_selected_J`, `delta_selected_D`, `delta_normalized_control_effort`.
7. Filters used: `gamma=2` vs `baseline_gamma=1`; include all three gamma-sensitive selectors. Main display should aggregate by `SCR` and `disturbance_mag` across selectors unless separate selector panels are selected for space. Do not use only `tradeoff_strength_score` as the plotted quantity.
8. Derived calculations: for each `(SCR, disturbance_mag)` cell, compute mean/median endpoint deltas across `selector_type`: `delta_selected_D`, `delta_normalized_control_effort`, `delta_rocof_abs_max`, and `delta_nadir_deviation`. Optional sign consistency: fraction of selectors with `delta_selected_D < 0`, `delta_normalized_control_effort < 0`, `delta_rocof_abs_max > 0`, `delta_nadir_deviation > 0`.
9. X-axis, y-axis, panel definitions: x-axis `disturbance_mag`; y-axis `SCR`; panels: `delta_selected_D`, `delta_normalized_control_effort`, `delta_rocof_abs_max`, `delta_nadir_deviation`. Use diverging colormaps centered at zero for deltas. Do not include a composite trade-off score. Do not include an RMS/energy proxy delta panel in this main figure; proxy evidence is handled by Main Figure 4.
10. Direction interpretation: negative `delta_selected_D` indicates lower damping action; negative `delta_normalized_control_effort` indicates lower normalized control effort; positive `delta_rocof_abs_max` is worse; positive `delta_nadir_deviation` is worse. Heatmap magnitude is endpoint change within the tested gamma range, not risk probability.
11. Must not be used to claim: weak grids always dominate; high disturbance universally dominates; the composite score is a physical risk measure; these deltas define universal operating thresholds.
12. Caption caveats: "Cells show gamma=2 minus gamma=1 endpoint deltas over the finite J/D candidate grid. These direct deltas are regime diagnostics, not universal physical thresholds or risk probabilities."

## Appendix Figure A1

1. Figure filename: `app_fig_selected_action_transition_heatmap.png`
2. Placement: appendix
3. Exact claim supported: gamma changes selected action at scenario level; transitions often occur at specific adjacent gamma intervals, but these are sampled-grid diagnostics.
4. Claim type: experiment-supported diagnostic.
5. Exact source CSV paths: `Phase2/results/summary/gamma_final/gamma_action_transition_by_selector_scenario.csv`; optional aggregate summary from `Phase2/results/summary/gamma_final/gamma_action_transition_summary.csv`
6. Exact required columns: scenario table: `selector_type`, `SCR`, `disturbance_mag`, `gamma_sequence`, `selected_J_by_gamma`, `selected_D_by_gamma`, `selected_action_tuple_by_gamma`, `delta_J_between_adjacent_gamma`, `delta_D_between_adjacent_gamma`, `action_changed_between_adjacent_gamma`, `action_changed_vs_gamma_1_by_gamma`, `number_of_unique_actions`, `first_gamma_where_action_changes`, `largest_action_jump_interval`, `total_abs_delta_J`, `total_abs_delta_D`. Summary table: `scenario_count`, `action_change_rate`, `mean_unique_actions`, `most_common_first_action_change_gamma`, `dominant_action_jump_interval`, `interpretation`.
7. Filters used: include all `selector_type`, `SCR`, `disturbance_mag`; optionally facet by `selector_type`. Do not collapse away selector identity if the heatmap is used to discuss selector dependence.
8. Derived calculations: parse pipe-separated sequences into per-gamma selected `J`, `D`, and action tuple values; compute transition category per adjacent interval from `action_changed_between_adjacent_gamma`; optional display of `number_of_unique_actions`.
9. X-axis, y-axis, panel definitions: x-axis gamma interval or gamma value; y-axis scenario ordered by `(selector_type, SCR, disturbance_mag)`; color selected `D`, selected action tuple, or transition/no-transition. Panels by `selector_type`.
10. Direction interpretation: darker/lower `D` cells indicate lower damping candidates; transition markers indicate selected action changes, not plant response changes by themselves.
11. Must not be used to claim: gamma universally changes every action beyond the tested grid; transition intervals are physical thresholds; action changes alone prove better or worse dynamics.
12. Caption caveats: "Scenario-level action transitions are sampled over a finite gamma grid and finite J/D candidate grid. Transition locations are descriptive, not physical thresholds."

## Appendix Figure A2

1. Figure filename: `app_fig_representative_gamma_selected_frequency_response.png`
2. Placement: appendix
3. Exact claim supported: for a representative scenario where gamma selection changes the action, the frequency trace changes because the selected J/D action changes, not because gamma enters plant dynamics.
4. Claim type: diagnostic example.
5. Exact source CSV paths: `Phase2/results/summary/gamma_final/gamma_tradeoff_evaluated_results.csv`; optional dynamic-only audit from `Phase2/results/summary/gamma_final/gamma_dynamic_only_evaluated_results.csv`. Waveform data comes from `raw_json_path_for_waveform`; `raw_json_path` is preserved as the original provenance path.
6. Exact required columns: `selector_type`, `SCR`, `disturbance_mag`, `gamma`, `selected_J`, `selected_D`, `selected_action_tuple`, `rocof_abs_max`, `nadir`, `nadir_deviation`, `freq_peak`, `settling_time_freq`, `dynamic_result_id`, `status`, `raw_json_path`, `raw_json_path_for_waveform`. Required JSON keys from `raw_json_path_for_waveform`: `t`, `signals.freq`, and metrics such as `metrics.rocof_abs_max`, `metrics.nadir`, `metrics.nadir_time`.
7. Filters used: `status="success"`; choose one explicitly declared representative scenario, preferably with `gamma=1` and `gamma=2` rows for the same `selector_type`, `SCR`, and `disturbance_mag`, where `selected_action_tuple` differs and direct dynamic deltas are nonzero. The selection rule must be documented and not tuned to exaggerate the claim.
8. Derived calculations: pair selected rows by `(selector_type, SCR, disturbance_mag)` and compare `gamma=1` vs `gamma=2`; normalize each waveform JSON path before reading with `raw_path = Path(str(row["raw_json_path_for_waveform"]).replace("\\", "/"))` and `if not raw_path.is_absolute(): raw_path = project_root / raw_path`; load `t` and `signals.freq`; plot `freq_dev = freq - 50.0`; verify JSON metrics match CSV `rocof_abs_max`, `nadir`, and `nadir_deviation` within tolerance where available; annotate selected `(J,D)`, `rocof_abs_max`, and `nadir_deviation`. Do not generate the waveform figure if raw JSON files cannot be matched unambiguously.
9. X-axis, y-axis, panel definitions: x-axis time `t`; y-axis `Frequency deviation Δf (Hz)`. Overlay gamma=1 and gamma=2 frequency-deviation traces for the same scenario. Annotation: selected `J`, selected `D`, `rocof_abs_max`, `nadir_deviation`.
10. Direction interpretation: more negative frequency deviation or larger `nadir_deviation` is worse; larger `rocof_abs_max` is worse. The visual response difference is tied to selected action difference.
11. Must not be used to claim: a single trace proves the population trend; gamma directly changes the plant; selected trace proves grid-code compliance or violation.
12. Caption caveats: "Representative trace only. The aggregate claim is supported by pairwise/direct-delta CSVs; this trace illustrates the action-mediated mechanism for one documented scenario."

## Appendix Figure A3

1. Figure filename: `app_fig_surrogate_relationship_consistency.png`
2. Placement: appendix, or convert to appendix table if page space is limited
3. Exact claim supported: offline surrogate-based scheduling checks preserve the same relationship structure in bounded validation protocols; this is robustness/context evidence, not main physical evidence.
4. Claim type: diagnostic robustness evidence.
5. Exact source CSV paths: `Phase2/results/summary/gamma_final/gamma_surrogate_relationship_consistency.csv`
6. Exact required columns: `data_available`, `validation_protocol`, `model_config_id`, `model_name`, `feature_set_name`, `model_role`, `evidence_role`, `selector_type`, `row_count`, `scenario_count`, `action_change_rate`, `gamma_increases_selected_D_decreases`, `gamma_increases_normalized_effort_decreases`, `gamma_increases_rocof_worsens`, `gamma_increases_performance_score_worsens`, `gamma_increases_rms_energy_proxy_decreases`, `peak_current_apparent_power_non_supportive`, `selected_D_direction_matches_lookup`, `effort_direction_matches_lookup`, `rocof_direction_matches_lookup`, `performance_direction_matches_lookup`, `rms_energy_proxy_direction_matches_lookup`, `peak_proxy_conclusion_matches_lookup`, `tradeoff_direction_preserved`, `proxy_support_preserved`, `limitation_note`
7. Filters used: `data_available=true`; show all `validation_protocol`, all `model_config_id`, and all `selector_type`. If a compact version is needed, emphasize rows with `model_role="primary_evidence"` and keep others in a stress-test appendix panel.
8. Derived calculations: preserved-rate summaries by `model_config_id` and `validation_protocol`: mean of boolean `tradeoff_direction_preserved` and `proxy_support_preserved` across selectors; optional action-change-rate summary.
9. X-axis, y-axis, panel definitions: x-axis model/protocol; y-axis selector or preserved-rate metric. Panels: `tradeoff_direction_preserved`, `proxy_support_preserved`, and optionally action-change rate.
10. Direction interpretation: `true` means the offline surrogate schedule preserved the lookup relationship direction for the tested rows. It does not mean the surrogate is physically validated or deployable.
11. Must not be used to claim: advanced AI control; online AI safety; deployment-ready control; universal model reliability; physical safety.
12. Caption caveats: "Offline surrogate consistency only. The final physical/dynamic claim is based on existing true reduced-order metrics and finite-grid lookup outputs, not online AI control."

## Appendix Figure A4

1. Figure filename: `app_fig_threshold_knee_diagnostic.png`
2. Placement: appendix
3. Exact claim supported: some gamma-related changes concentrate in particular sampled adjacent gamma intervals under a fixed diagnostic rule.
4. Claim type: diagnostic.
5. Exact source CSV paths: `Phase2/results/summary/gamma_final/gamma_threshold_knee_summary.csv`
6. Exact required columns: `selector_type`, `SCR`, `disturbance_mag`, `metric`, `adjacent_gamma_intervals`, `absolute_change_by_interval`, `largest_change_interval`, `fraction_of_total_change_in_largest_interval`, `fraction_of_total_change_from_1_to_1p1`, `threshold_like`, `diagnostic_rule`, `note`
7. Filters used: include action, dynamic, effort, and RMS/energy proxy metrics. If space is limited, use `metric in {"selected_D", "normalized_control_effort", "rocof_abs_max", "nadir_deviation", "rms_post_disturbance_current_proxy", "rms_post_disturbance_apparent_power_proxy", "post_disturbance_effort_energy_proxy"}`.
8. Derived calculations: count or fraction of `threshold_like=true` by `metric`; distribution of `largest_change_interval` by metric; no new threshold inference.
9. X-axis, y-axis, panel definitions: x-axis metric; y-axis fraction of rows or count. Use stacked bars by `largest_change_interval`, with marker/annotation for `threshold_like` fraction.
10. Direction interpretation: a higher threshold-like fraction means changes are concentrated under the diagnostic rule. It does not mean a physical threshold exists.
11. Must not be used to claim: gamma knee is universal; gamma=1.1 or any interval is a physical threshold; hardware/grid-code transition points exist.
12. Caption caveats: "Threshold-like labels follow a fixed diagnostic rule over sampled gamma values. They are descriptive analysis artifacts, not physical thresholds."

## Appendix Figure A5

1. Figure filename: `app_fig_proxy_slopes_by_proxy.png`
2. Placement: appendix
3. Exact claim supported: proxy-level trends show which reduced-order proxies support the lower-effort trade-off and which remain caveats.
4. Claim type: experiment-supported diagnostic.
5. Exact source CSV paths: `Phase2/results/summary/gamma_final/gamma_proxy_slope_summary.csv`; `Phase2/results/summary/gamma_final/physical_proxy_tradeoff_support_matrix.csv`; optional trend table `Phase2/results/summary/gamma_final/physical_proxy_selected_action_trends_by_gamma.csv`
6. Exact required columns: slope summary: `selector_type`, `SCR`, `disturbance_mag`, `proxy_name`, `proxy_category`, `slope_vs_gamma`, `endpoint_delta_vs_gamma_1`, `percent_change_vs_gamma_1`, `monotonicity`, `supports_tradeoff_direction`, `note`. Support matrix: `proxy_name`, `category`, `support_ratio`, `final_support_level`, `recommended_paper_usage`. Optional trend table: `policy_gamma`, `delta_proxy_vs_gamma_1`, `delta_normalized_control_effort_vs_gamma_1`, `delta_rocof_vs_gamma_1`, `gamma_induced_lower_jd_effort`, `gamma_induced_lower_jd_effort_also_lowers_proxy`, `gamma_induced_lower_jd_effort_worsens_rocof`.
7. Filters used: include all proxies; optional endpoint focus `policy_gamma=2` vs `baseline_gamma=1`; facet by `proxy_category` and/or `selector_type`.
8. Derived calculations: summarize `endpoint_delta_vs_gamma_1` by proxy and selector; color by `final_support_level`; optional sign-consistency counts.
9. X-axis, y-axis, panel definitions: x-axis proxy name; y-axis endpoint delta or slope vs gamma. Panels by proxy category. Use color for support level.
10. Direction interpretation: negative RMS/energy endpoint deltas support reduced effort proxy; peak magnitude signs are caveats unless the support matrix classifies them as support. Smaller proxy value does not equal hardware-safe operation.
11. Must not be used to claim: all proxies support the final claim; any proxy proves hardware stress reduction; peak current/apparent power is positive safety evidence.
12. Caption caveats: "Proxy slopes are reduced-order diagnostics. Interpret support by category and support level, not by sign alone."

## Appendix Figure A6

1. Figure filename: `app_fig_dynamic_only_slope_summary.png`
2. Placement: appendix
3. Exact claim supported: dynamic-only gamma trends are directionally summarized across selector-scenario groups without using `performance_score`.
4. Claim type: diagnostic summary.
5. Exact source CSV paths: `Phase2/results/summary/gamma_final/gamma_dynamic_only_slope_summary.csv`; optional evaluated source `Phase2/results/summary/gamma_final/gamma_dynamic_only_evaluated_results.csv`
6. Exact required columns: `row_type`, `selector_type`, `SCR`, `disturbance_mag`, `row_count`, `gamma_count`, `dynamic_only_score_slope`, `dynamic_only_score_slope_direction`, `frequency_only_score_slope`, `frequency_only_score_slope_direction`, `dynamic_only_positive_slope_count`, `dynamic_only_negative_slope_count`, `dynamic_only_flat_slope_count`, `frequency_only_positive_slope_count`, `frequency_only_negative_slope_count`, `frequency_only_flat_slope_count`
7. Filters used: primary table rows where `row_type="selector_aggregate"`; appendix detail rows where `row_type="selector_scenario"`.
8. Derived calculations: no new calculations required for aggregate rows. Optional percent positive/negative/flat = count divided by scenario count.
9. X-axis, y-axis, panel definitions: x-axis selector; y-axis count or percentage; panels for dynamic-only and frequency-only score slope direction.
10. Direction interpretation: positive slope in dynamic-only/frequency-only score is worse because scores aggregate normalized direct dynamic metrics where larger is worse.
11. Must not be used to claim: slope classification is a physical law; score alone replaces direct RoCoF/nadir evidence; gamma directly enters plant physics.
12. Caption caveats: "Slope directions are diagnostics over the sampled gamma grid. Direct RoCoF and nadir panels remain the main dynamic evidence."

## Source And Column Audit

Checked source files and required columns:

- OK: `Phase2/results/summary/gamma_final/gamma_tradeoff_pairwise_vs_gamma1.csv`
- OK: `Phase2/results/summary/gamma_final/gamma_dynamic_only_summary_by_selector_gamma.csv`
- OK: `Phase2/results/summary/gamma_final/gamma_dynamic_only_evaluated_results.csv`
- OK: `Phase2/results/summary/gamma_final/gamma_dynamic_only_pairwise_vs_gamma1.csv`
- OK: `Phase2/results/summary/gamma_final/gamma_action_transition_by_selector_scenario.csv`
- OK: `Phase2/results/summary/gamma_final/gamma_action_transition_summary.csv`
- OK: `Phase2/results/summary/gamma_final/gamma_proxy_category_relationship_summary.csv`
- OK: `Phase2/results/summary/gamma_final/physical_proxy_tradeoff_support_matrix.csv`
- OK: `Phase2/results/summary/gamma_final/physical_proxy_selected_action_trends_by_gamma.csv`
- OK: `Phase2/results/summary/gamma_final/physical_proxy_taxonomy.csv`
- OK: `Phase2/results/summary/gamma_final/gamma_surrogate_relationship_consistency.csv`
- OK: `Phase2/results/summary/gamma_final/gamma_threshold_knee_summary.csv`
- OK: `Phase2/results/summary/gamma_final/gamma_tradeoff_evaluated_results.csv`

Waveform caveat: representative frequency-response plotting needs `raw_json_path_for_waveform` files referenced by `gamma_tradeoff_evaluated_results.csv`. The CSV contains the trace path and selected action metadata; the actual time series are in JSON keys `t` and `signals.freq`. The implementation must normalize Windows-style backslashes before reading.

## Open Decisions Checklist

- Decide whether the main paper should have five main figures or reserve a sixth slot for a compact boundary/evidence table. Current recommendation: five main figures; move surrogate consistency to appendix/table.
- Decide whether `fig5_regime_direct_delta_heatmaps.png` aggregates across selectors or facets by selector. Current implementation recommendation: aggregate for main figure, selector-faceted detail in appendix if needed.
- Decide the representative scenario selection rule for Appendix A2 before generating it. Current recommendation: document a deterministic rule, such as first or median-ranked scenario with action change and nonzero direct dynamic deltas, rather than hand-picking a visually extreme trace.
- Decide whether to keep `performance_score` anywhere in main figures. Current recommendation: only as secondary/appendix context; main dynamic claim should use direct metrics and dynamic-only outputs.
- RMS/energy proxy delta is not included in Main Figure 5; Main Figure 4 carries proxy evidence to avoid mixing regime direct-dynamic deltas with proxy-category support.
- No required CSV files or required columns were missing during this audit.
