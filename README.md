# MasterProject-Chuwei

Reduced-order, offline, proxy-safety-factor-aware Virtual Synchronous Machine (VSM) inertia–damping scheduling study for low-inertia grid dynamics.

This repository supports the master project report:

> **Action-Mediated Performance–Effort Trade-offs in γ-Aware VSM Inertia–Damping Scheduling: A Reduced-Order Offline Proxy-Audited Study**

## Project scope

This repository contains MATLAB/Simulink and Python code for evaluating finite-grid VSM inertia-like (`J`) and damping (`D`) candidates under weak-grid and disturbance scenarios. The project then studies how an explicit proxy-safety / conservativeness factor (`gamma`) changes offline action selection and the resulting frequency-performance / effort-proxy trade-off.

The framing is deliberately narrow:

- this is a reduced-order simulation and analysis framework;
- `gamma` is used in offline candidate selection and proxy evaluation;
- `gamma` is **not** a physical plant input;
- the work studies proxy-dependent performance–effort trade-offs, not certified hardware safety;
- the surrogate models are offline robustness checks, not deployment-ready AI controllers.

## Research question

How does an explicit proxy-safety / conservativeness factor `gamma` affect offline VSM `J/D` scheduling, and what trade-off appears between frequency-dynamic performance and reduced-order effort/proxy metrics?

## Submission source-of-truth

For the submitted report version, use the following paths as the source of truth.

| Role | Path | Notes |
|---|---|---|
| Reduced-order Simulink model | `Phase2/phase2_min_vsm.slx` | Minimal VSM plant used for the fixed-`J/D` sweep. |
| MATLAB setup/build scripts | `Phase2/Phase2_01_init.m`, `Phase2/phase2_02_build.m` | Initialise parameters and build/refresh the Simulink model. |
| Full local recheck output | `Phase2/results/local_gamma_recheck_split_v2/` | Output of `rerun_gamma_recheck_split.ps1`; includes the 192-case fixed-`J/D` sweep and downstream gamma analysis artifacts. |
| Paper-facing canonical CSV evidence | `Phase2/results/summary/gamma_final/` | Default input folder used by the final paper-figure generation script. Treat this as the frozen paper-facing CSV evidence unless intentionally freezing a newer result set. |
| Final paper figures and figure audit | `Phase2/results/figures/paper_gamma_final/` | Contains final figures, `figure_manifest.csv`, `figure_data_audit.md`, and caption notes. |
| Claim/evidence boundary files | `Phase2/results/local_gamma_recheck_split_v2/final_claim_evidence_matrix.md`, `Phase2/results/local_gamma_recheck_split_v2/result_boundaries.md` | Used to keep report claims tied to generated evidence and explicit limitations. |
| Main paper materials | `paper/manuscript/` | LaTeX manuscript materials, tables, and report-facing assets where present. |
| Cleanup audit helper | `tools/cleanup_for_paper.py` | Dry-run cleanup helper for identifying deprecated or non-paper-facing artifacts. |

Important distinction: `Phase2/results/local_gamma_recheck_split_v2/` is the reproducible local recheck output folder, while `Phase2/results/summary/gamma_final/` is the default paper-facing evidence folder used by the final figure-generation script. Do not overwrite either folder unless the intention is to rerun and refreeze the report evidence.

## Repository structure

```text
MasterProject-Chuwei/
├── Phase2/
│   ├── Phase2_01_init.m
│   ├── phase2_02_build.m
│   ├── phase2_min_vsm.slx
│   ├── experiments/
│   │   ├── run_closed_loop_jd_sweep.py
│   │   ├── generate_gamma_sensitive_schedules.py
│   │   ├── evaluate_gamma_sensitive_tradeoff.py
│   │   ├── analyze_gamma_relationships.py
│   │   └── generate_gamma_paper_figures.py
│   ├── vsm_sim/
│   │   ├── api.py
│   │   ├── metrics.py
│   │   ├── safety.py
│   │   ├── gamma_sensitive_selector.py
│   │   ├── gamma_tradeoff_analysis.py
│   │   ├── gamma_relationship_analysis.py
│   │   ├── surrogate_dataset.py
│   │   ├── surrogate_models.py
│   │   └── surrogate_gamma_scheduling.py
│   ├── tests/
│   └── results/
│       ├── local_gamma_recheck_split_v2/
│       ├── summary/gamma_final/
│       └── figures/paper_gamma_final/
├── paper/
│   └── manuscript/
├── tools/
│   └── cleanup_for_paper.py
├── pytest.ini
└── rerun_gamma_recheck_split.ps1
```

## Reduced-order VSM model

The Simulink model is a simplified VSM dynamic block coupled to an algebraic reactance-based network. The canonical top-level outputs are:

- `freq`
- `voltage`
- `P`
- `Q`

The dynamic block uses the frequency-deviation and internal-angle states:

```text
d(Delta f)/dt = (P_ref - P_e,total - D * Delta f) / J
d(delta)/dt   = 2*pi*Delta f
f             = f0 + Delta f
```

Grid strength enters the reduced-order network through the grid reactance `Xg`. When short-circuit ratio (`SCR`) is used as the external grid-strength input, the internal mapping is:

```text
Xg = Vg^2 / SCR
```

The default initialization script also recomputes the initial angle from the current operating point:

```text
delta0 = asin(P_ref * (Xf + Xg) / (E0 * Vg))
```

The model does **not** include converter switching, inner current-control loops, DC-link dynamics, PLL dynamics, current saturation, thermal limits, or protection logic. Results from this model should therefore be interpreted as reduced-order dynamic/proxy evidence only.

## Scenario and candidate grid

The default finite evaluation grid is:

```text
SCR values:             2, 3, 5, 10
Disturbance magnitudes: 0.02, 0.05, 0.10 p.u.
J candidates:           0.02, 0.05, 0.10, 0.20
D candidates:           0.5, 1.0, 2.0, 4.0
```

This gives:

```text
4 SCR values x 3 disturbance magnitudes = 12 operating scenarios
4 J values x 4 D values                  = 16 candidate actions per scenario
12 scenarios x 16 candidates             = 192 fixed-J/D simulation cases
```

## Gamma-sensitive offline selection

The default sampled `gamma` values are:

```text
1.0, 1.1, 1.25, 1.5, 2.0
```

`gamma = 1.0` represents no additional tightening in the gamma-dependent components of each selector. Higher `gamma` values tighten internal proxy constraints or shift selector preference toward lower-risk/lower-effort candidates, depending on the selector variant.

The default selector variants are:

- `gamma_risk_effort_linear`
- `gamma_effort_budget`
- `gamma_pareto_preference`

Important interpretation boundary: `gamma` affects dynamic response only when it changes the selected `J/D` action.

## Main evidence boundary

The current evidence supports this bounded storyline:

- `gamma`-sensitive selection changes selected `J/D` actions in the tested candidate grid.
- Increasing `gamma` is generally associated with lower selected damping (`D`) and lower normalized effort.
- Lower selected `D` / lower effort is associated with worse RoCoF and worse frequency-performance diagnostics.
- RMS and energy-type effort proxies support a proxy-dependent effort/performance trade-off.
- Peak current and peak apparent-power proxies are caveats; they should not be used to claim general safety improvement.
- Offline surrogate scheduling checks whether lightweight learned models preserve the lookup-table relationship structure.
- The project does not prove hardware safety, grid-code compliance, formal safety guarantees, or online safe AI control.

## Environment

### Required for full simulation

- MATLAB with Simulink
- MATLAB Engine for Python
- Python 3.x
- PowerShell, if using `rerun_gamma_recheck_split.ps1`

### Required for Python analysis and tests

The code imports common scientific Python packages, including:

- `numpy`
- `pandas`
- `pytest`
- `matplotlib`
- `scikit-learn`

A pinned `requirements.txt` is not included. Create a local virtual environment and install the packages required by the scripts you plan to run.

Example:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib scikit-learn pytest
```

MATLAB Engine installation depends on the local MATLAB installation. Configure it according to your installed MATLAB version before running scripts that start MATLAB from Python.

## Reproduction steps

### Mode A: full local simulation and gamma recheck

Use this mode when you want to rebuild the model, rerun the fixed-`J/D` sweep, and regenerate the main gamma-analysis artifacts locally.

1. Clone the repository.

```powershell
git clone https://github.com/chuweisg-spec/MasterProject-Chuwei.git
cd MasterProject-Chuwei
```

2. Create a Python environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib scikit-learn pytest
```

3. Build or refresh the Simulink model.

From MATLAB:

```matlab
cd Phase2
Phase2_01_init
phase2_02_build
```

Or from a terminal with MATLAB available on the path:

```powershell
matlab -batch "cd('Phase2'); Phase2_01_init; phase2_02_build"
```

This creates or refreshes `Phase2/phase2_min_vsm.slx`.

4. Run tests.

```powershell
python -m pytest -q
```

Some tests or workflows may require MATLAB/Simulink and MATLAB Engine. Pure-Python analysis tests can be run without MATLAB if they only use existing CSV artifacts.

5. Dry-run the fixed-`J/D` sweep plan.

```powershell
python Phase2\experiments\run_closed_loop_jd_sweep.py --dry-run
```

This prints the planned simulation cases without starting MATLAB.

6. Run the full local gamma recheck workflow.

```powershell
.\rerun_gamma_recheck_split.ps1
```

By default, this writes to:

```text
Phase2/results/local_gamma_recheck_split_v2/
```

The workflow:

1. compiles the Python code;
2. runs targeted Python tests;
3. runs two preflight closed-loop cases;
4. runs the 192 fixed-`J/D` cases in SCR/disturbance batches;
5. hard-stops if any case fails;
6. combines the 12 batch CSV files;
7. regenerates gamma-sensitive schedules;
8. evaluates gamma trade-offs and ablations;
9. runs gamma relationship analysis;
10. prints the final sanity summary.

Warning: the PowerShell workflow removes the existing output folder before writing fresh results. Copy important outputs elsewhere before rerunning it.

### Mode B: regenerate paper-facing figures from frozen CSV evidence only

Use this mode when the required CSV artifacts already exist and you only want to regenerate the paper-facing figures, figure manifest, and figure audit. This mode is Python-only and should not run MATLAB/Simulink.

```powershell
python Phase2\experiments\generate_gamma_paper_figures.py `
  --evidence-dir Phase2\results\summary\gamma_final `
  --figures-dir Phase2\results\figures\paper_gamma_final
```

If no arguments are provided, the script defaults to:

```text
Evidence input: Phase2/results/summary/gamma_final/
Figure output:  Phase2/results/figures/paper_gamma_final/
```

## Analysis scripts and generated artifacts

Several scripts are pure Python and use existing result tables. These do **not** rerun MATLAB/Simulink when the required CSV inputs are already present.

```powershell
python Phase2\experiments\generate_gamma_sensitive_schedules.py
python Phase2\experiments\evaluate_gamma_sensitive_tradeoff.py
python Phase2\experiments\analyze_gamma_relationships.py
python Phase2\experiments\generate_gamma_paper_figures.py
```

These scripts regenerate paper-facing schedules, relationship diagnostics, tables, figures, manifests, and audit files from existing CSV evidence.

## Figure and table generation map

| Paper artifact or evidence output | Generation script | Main input evidence | Main output location |
|---|---|---|---|
| Fixed-`J/D` sweep summary and best-parameter tables | `Phase2/experiments/run_closed_loop_jd_sweep.py` or `rerun_gamma_recheck_split.ps1` | Simulink model and SCR/disturbance/`J/D` grid | `Phase2/results/local_gamma_recheck_split_v2/closed_loop_jd_sweep_summary.csv`, `closed_loop_jd_sweep_best_params.csv` |
| Gamma-sensitive schedule tables | `Phase2/experiments/generate_gamma_sensitive_schedules.py` | `closed_loop_jd_sweep_summary.csv` | `gamma_sensitive_schedules.csv`, `gamma_sensitive_schedule_candidates.csv`, schedule summary CSVs |
| Gamma trade-off and ablation tables | `Phase2/experiments/evaluate_gamma_sensitive_tradeoff.py` | Gamma schedules, candidates, fixed-sweep summary | `gamma_tradeoff_evaluated_results.csv`, `gamma_tradeoff_pairwise_vs_gamma1.csv`, selector/gamma summary CSVs |
| Relationship, proxy, regime, threshold, and claim-boundary diagnostics | `Phase2/experiments/analyze_gamma_relationships.py` | Trade-off outputs and existing physical/surrogate evidence | `gamma_relationship_key_findings.md`, `final_claim_evidence_matrix.md`, `final_storyline.md`, `result_boundaries.md` |
| Main and appendix figures | `Phase2/experiments/generate_gamma_paper_figures.py` | `Phase2/results/summary/gamma_final/*.csv` by default | `Phase2/results/figures/paper_gamma_final/*.png` |
| Figure manifest and figure data audit | `Phase2/experiments/generate_gamma_paper_figures.py` | Same as figure generation | `figure_manifest.csv`, `figure_data_audit.md`, `figure_caption_notes.md` |

The final figure-generation script maps the main report figures to the following source CSVs:

| Figure file | Source CSV evidence | Claim boundary |
|---|---|---|
| `fig1_framework_gamma_selector_not_plant.png` | Conceptual schematic; no numeric CSV source | `gamma` is selector/evaluation-layer logic, not plant dynamics. |
| `fig2_gamma_action_mediation_ablation.png` | `gamma_tradeoff_pairwise_vs_gamma1.csv` | Action-mediated dynamic changes, not formal causal proof or hardware safety. |
| `fig3_dynamic_only_gamma_trends.png` | `gamma_dynamic_only_summary_by_selector_gamma.csv`, `gamma_dynamic_only_evaluated_results.csv` | Dynamic-only/frequency-only worsening under sampled gamma schedules; no hardware claim. |
| `fig4_proxy_category_support_matrix.png` | `gamma_proxy_category_relationship_summary.csv`, `physical_proxy_tradeoff_support_matrix.csv` | RMS/energy proxies support the effort-side pattern; peak proxies are caveats. |
| `fig5_regime_direct_delta_heatmaps.png` | `gamma_dynamic_only_pairwise_vs_gamma1.csv` | SCR/disturbance endpoint sensitivity, not physical risk probability. |

Appendix figures are generated by the same figure script from the source CSVs documented in `Phase2/results/figures/paper_gamma_final/figure_data_audit.md`.

## Important output files

The most important generated artifacts are:

```text
Phase2/results/local_gamma_recheck_split_v2/closed_loop_jd_sweep_summary.csv
Phase2/results/local_gamma_recheck_split_v2/closed_loop_jd_sweep_best_params.csv
Phase2/results/local_gamma_recheck_split_v2/gamma_tradeoff_summary_by_selector_gamma.csv
Phase2/results/local_gamma_recheck_split_v2/gamma_tradeoff_pairwise_vs_gamma1.csv
Phase2/results/local_gamma_recheck_split_v2/gamma_relationship_key_findings.md
Phase2/results/local_gamma_recheck_split_v2/final_claim_evidence_matrix.md
Phase2/results/local_gamma_recheck_split_v2/final_storyline.md
Phase2/results/local_gamma_recheck_split_v2/result_boundaries.md
Phase2/results/figures/paper_gamma_final/figure_manifest.csv
Phase2/results/figures/paper_gamma_final/figure_data_audit.md
```

## Paper-facing figures

The final figure-generation script writes figures into:

```text
Phase2/results/figures/paper_gamma_final/
```

Main figures include:

```text
fig1_framework_gamma_selector_not_plant.png
fig2_gamma_action_mediation_ablation.png
fig3_dynamic_only_gamma_trends.png
fig4_proxy_category_support_matrix.png
fig5_regime_direct_delta_heatmaps.png
```

Appendix figures include selected-action transition, representative frequency response, surrogate consistency, proxy slopes, dynamic-only slopes, and threshold/knee diagnostics.

## Cleanup workflow

The repository includes a paper-facing cleanup helper:

```powershell
python tools\cleanup_for_paper.py --dry-run
```

The default mode is a dry run. It writes a cleanup manifest and report but does not delete files. Use `--execute` only after reviewing the manifest.

## Submission version marker

The intended submission snapshot should be marked with the Git tag:

```text
submitted-report-v1
```

Recommended local commands after the final README/report evidence is frozen:

```powershell
git status
git tag -a submitted-report-v1 -m "Submitted report evidence snapshot"
git push origin submitted-report-v1
```

If the tag already exists and should be moved, do not force-update it without recording why the submitted evidence snapshot changed.

## Reproducibility notes

- Full simulation requires a local MATLAB/Simulink installation and MATLAB Engine for Python.
- The Python-only analysis scripts are designed to work from existing CSV/JSON evidence and should not mutate input CSV files.
- Simulation results can depend on local MATLAB/Simulink version, solver settings, and MATLAB Engine configuration.
- The reduced-order model is intended for diagnostic comparison of finite `J/D` candidates, not hardware-level deployment validation.
- Do not use the proxy evidence to claim converter-current safety, thermal safety, DC-link safety, grid-code compliance, or online certified control.

## Suggested repository description

Use the following GitHub repository description:

```text
Reduced-order offline proxy-audited VSM inertia–damping scheduling study for gamma-aware performance–effort trade-offs.
```

## License

No license text is included in this repository. Add a `LICENSE` file before distributing or reusing the repository beyond the project context.
