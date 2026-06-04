# MasterProject-Chuwei

Reduced-order, offline, proxy-safety-factor-aware VSM inertia–damping scheduling study for low-inertia grid dynamics.

## Overview

This repository contains MATLAB/Simulink and Python code for a master project on Virtual Synchronous Machine (VSM) parameter scheduling under weak-grid and disturbance scenarios. The project evaluates a finite set of virtual inertia-like (`J`) and damping (`D`) candidates in a reduced-order VSM model, then studies how a proxy-safety or conservativeness factor (`gamma`) changes offline action selection and the resulting frequency-performance / effort-proxy trade-off.

The intended framing is deliberately narrow:

- this is a reduced-order simulation and analysis framework;
- `gamma` is used in offline candidate selection and proxy evaluation;
- the work studies proxy-dependent trade-offs, not certified hardware safety;
- the surrogate models are offline robustness checks, not deployment-ready AI controllers.

## Research question

How does an explicit proxy-safety / conservativeness factor `gamma` affect offline VSM `J/D` scheduling, and what trade-off appears between frequency-dynamic performance and reduced-order effort/proxy metrics?

## What this repository does

The project pipeline is organized around seven tasks:

1. Build or use a minimal reduced-order VSM Simulink model.
2. Run closed-loop fixed-`J/D` sweeps across grid-strength and disturbance scenarios.
3. Compute dynamic metrics such as RoCoF, frequency nadir, settling time, voltage deviation, and steady-state error.
4. Apply `gamma`-sensitive offline selectors to already-computed `J/D` candidates.
5. Evaluate action-mediated trade-offs and gamma ablations using existing sweep metrics.
6. Run bounded offline surrogate checks with lightweight scikit-learn models.
7. Generate paper-facing figures and audit artifacts from canonical CSV/JSON evidence.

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
│       ├── summary/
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

`gamma = 1.0` represents no additional tightening. Higher `gamma` values tighten internal proxy constraints or shift selector preference toward lower-risk/lower-effort candidates, depending on the selector variant.

The default selector variants are:

- `gamma_risk_effort_linear`
- `gamma_effort_budget`
- `gamma_pareto_preference`

Important interpretation boundary: `gamma` is **not** a physical plant input. It affects dynamic response only when it changes the selected `J/D` action.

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

A pinned `requirements.txt` is not assumed here. Create a local virtual environment and install the packages required by the scripts you plan to run.

Example:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib scikit-learn pytest
```

MATLAB Engine installation depends on the local MATLAB installation. Configure it according to your installed MATLAB version before running scripts that start MATLAB from Python.

## Quick start

### 1. Clone the repository

```powershell
git clone https://github.com/chuweisg-spec/MasterProject-Chuwei.git
cd MasterProject-Chuwei
```

### 2. Create a Python environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib scikit-learn pytest
```

### 3. Build or refresh the Simulink model

From MATLAB, run:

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

### 4. Run Python tests

```powershell
python -m pytest -q
```

Some tests or workflows may require MATLAB/Simulink and MATLAB Engine. Pure-Python analysis tests can be run without MATLAB if they only use existing CSV artifacts.

### 5. Dry-run the fixed-J/D sweep plan

```powershell
python Phase2\experiments\run_closed_loop_jd_sweep.py --dry-run
```

This prints the planned simulation cases without starting MATLAB.

### 6. Run the full local gamma recheck workflow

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

## Running analysis from existing CSV evidence only

Several scripts are pure Python and use existing result tables. These do **not** rerun MATLAB/Simulink when the required CSV inputs are already present.

```powershell
python Phase2\experiments\generate_gamma_sensitive_schedules.py
python Phase2\experiments\evaluate_gamma_sensitive_tradeoff.py
python Phase2\experiments\analyze_gamma_relationships.py
python Phase2\experiments\generate_gamma_paper_figures.py
```

These scripts are useful for regenerating paper-facing tables, relationship diagnostics, and figures from canonical evidence.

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

## Reproducibility notes

- Full simulation requires a local MATLAB/Simulink installation and MATLAB Engine for Python.
- The Python-only analysis scripts are designed to work from existing CSV/JSON evidence and should not mutate input CSV files.
- Simulation results can depend on local MATLAB/Simulink version, solver settings, and MATLAB Engine configuration.
- The project conclusions should be read together with `result_boundaries.md` and `final_claim_evidence_matrix.md`.

## Claims to avoid

Do not describe this repository as proving any of the following:

- certified hardware-level converter safety;
- grid-code compliance;
- formal safety guarantees;
- fully online safety-aware control;
- advanced AI / RL / neural / MPC controller deployment;
- universal superiority of adaptive or data-driven scheduling;
- monotonic safety improvement as `gamma` increases.

The safer wording is:

> This repository studies how a proxy-safety/conservativeness factor changes offline VSM `J/D` selection in a reduced-order model, revealing a proxy-dependent trade-off between frequency-dynamic performance and effort-related proxy metrics.

## Suggested report title

A suitable descriptive title for the project is:

**Proxy-Safety-Factor-Aware Offline VSM Inertia–Damping Scheduling in a Reduced-Order Low-Inertia Grid Model**

## License

No license text is included in this README. Add a `LICENSE` file before distributing or reusing the repository beyond the project context.
