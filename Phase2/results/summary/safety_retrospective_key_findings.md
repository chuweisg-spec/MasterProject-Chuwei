# Retrospective Safety Key Findings

Generated: 2026-05-29

This is a post-hoc diagnostic over existing result tables. It does not mean controller behavior was changed by safety factor.

## Scope

- Candidate CSV files scanned: 32.
- Compatible source files: 13.
- Skipped source files: 19.
- Gamma values: 1, 1.1, 1.25, 1.5, 2.
- Compatible sources: batch_sweep_scored.csv, batch_sweep_summary.csv, closed_loop_campaign_summary.csv, closed_loop_comparison.csv, closed_loop_jd_sweep_summary.csv, closed_loop_policy_comparison.csv, closed_loop_refined_policy_campaign_summary.csv, closed_loop_refined_policy_comparison.csv, closed_loop_validation_piecewise_comparison.csv, d_boundary_check_summary.csv, grid_search_best_params.csv, independent_validation_policy_comparison.csv, independent_validation_summary.csv
- Aggregate SCR, disturbance, and controller summaries retain all compatible source rows; overlapping result tables are not deduplicated.

## Gamma Sensitivity

- All evaluated cases safe for all gamma values: no.
- All evaluated cases unsafe for all gamma values: no.
- Gamma changed at least one case classification: yes.
- gamma=1: safe_case_ratio=0.629581, violation_rate=0.370419, evaluated_cases=764.
- gamma=1.1: safe_case_ratio=0.438482, violation_rate=0.561518, evaluated_cases=764.
- gamma=1.25: safe_case_ratio=0.425393, violation_rate=0.574607, evaluated_cases=764.
- gamma=1.5: safe_case_ratio=0.400524, violation_rate=0.599476, evaluated_cases=764.
- gamma=2: safe_case_ratio=0.36911, violation_rate=0.63089, evaluated_cases=764.

## Violation Structure

- Dominant violated constraints: proxy_rocof_abs_max (1576), proxy_J_effort (716), proxy_D_effort (72), proxy_frequency_settling_time (17).
- Grid-strength pressure: no clear concentration; highest mean violation_rate at SCR=7.5 (1), lowest at SCR=3 (0.491228).
- Disturbance pressure: no clear concentration; highest mean violation_rate at disturbance_mag=0.075 (1), lowest at disturbance_mag=0.02 (0.348472).
- Controller/policy pressure: lowest mean violation_rate for `closed_loop_gain_scheduled` (0.533333); highest for `one_shot_gain_scheduled` (1).

## Threshold Diagnostic

- Current proxy-threshold interpretation: diagnostically useful: classifications are nontrivial and gamma-sensitive
- Step 3 readiness: ready to proceed to Step 3, with proxy-limit caveats kept explicit

Do not tune thresholds from this file alone. If the classification is all-safe, all-unsafe, or insensitive to gamma, Step 2B threshold calibration is needed before implementing a safety-aware selector/filter.
