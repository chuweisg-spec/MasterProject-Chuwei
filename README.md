# MasterProject-Chuwei

Reduced-order, offline, proxy-safety-factor-aware Virtual Synchronous Machine (VSM) inertia-damping scheduling study for low-inertia grid dynamics.

Report title:

> **Action-Mediated Performance-Effort Trade-offs in gamma-Aware VSM Inertia-Damping Scheduling: A Reduced-Order Offline Proxy-Audited Study**

## 1. Project scope

This repository supports a master project report on finite-grid VSM inertia-like (`J`) and damping (`D`) scheduling. The project studies how an explicit proxy-safety / conservativeness factor (`gamma`) changes offline action selection and the resulting trade-off between frequency-response diagnostics and reduced-order effort proxies.

The intended claim boundary is narrow:

- reduced-order simulation and offline analysis only;
- `gamma` is applied in selector/evaluation logic, not in the plant equations;
- selected actions are finite-grid `J/D` candidates, not continuous online controller outputs;
- the surrogate models are offline ranking robustness checks, not learned feedback controllers;
- the evidence does not prove converter hardware safety, grid-code compliance, or online safe AI control.

## 2. Research question

How does an explicit proxy-safety / conservativeness factor `gamma` affect offline VSM `J/D` scheduling, and what trade-off appears between frequency-dynamic performance and reduced-order effort/proxy metrics?

## 3. Submission source-of-truth

Use the following paths as the source of truth for the submitted report evidence.

| Role | Path | Notes |
|---|---|---|
| Reduced-order Simulink model | `Phase2/phase2_min_vsm.slx` | Minimal VSM plant used for the fixed-`J/D` sweep. |
| MATLAB setup/build scripts | `Phase2/Phase2_01_init.m`, `Phase2/phase2_02_build.m` | Initialise parameters and build or refresh the Simulink model. |
| Full local recheck output | `Phase2/results/local_gamma_recheck_split_v2/` | Output of `rerun_gamma_recheck_split.ps1`; includes fixed-`J/D` sweep and downstream gamma artifacts. |
| Paper-facing canonical CSV evidence | `Phase2/results/summary/gamma_final/` | Default input folder used by the final figure-generation script. |
| Final paper figures and figure audit | `Phase2/results/figures/paper_gamma_final/` | Contains final paper figures, manifest, figure-data audit, and caption notes. |
| Claim/evidence boundary files | `Phase2/results/local_gamma_recheck_split_v2/final_claim_evidence_matrix.md`, `Phase2/results/local_gamma_recheck_split_v2/result_boundaries.md` | Keeps paper claims tied to evidence and explicit limitations. |
| Main manuscript materials | `paper/manuscript/` | LaTeX manuscript materials and report-facing assets where present. |
| Cleanup audit helper | `tools/cleanup_for_paper.py` | Dry-run helper for identifying deprecated or non-paper-facing artifacts. |

Important distinction: `Phase2/results/local_gamma_recheck_split_v2/` is the reproducible local recheck output folder, while `Phase2/results/summary/gamma_final/` is the paper-facing frozen CSV evidence folder used by the final figure-generation script. Do not overwrite either folder unless intentionally rerunning and refreezing the report evidence.

## 4. Repository structure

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
│   ├── tests/
│   └── results/
│       ├── local_gamma_recheck_split_v2/
│       ├── summary/gamma_final/
│       └── figures/paper_gamma_final/
├── paper/manuscript/
├── tools/cleanup_for_paper.py
├── pytest.ini
└── rerun_gamma_recheck_split.ps1
```

## 5. Reduced-order model boundary

The Simulink model is a simplified VSM dynamic block coupled to an algebraic reactance-based network. It does not include converter switching, inner current-control loops, DC-link dynamics, PLL dynamics, current saturation, thermal limits, or protection logic. Therefore, all results should be interpreted as reduced-order dynamic/proxy evidence only.

Default scenario grid:

```text
SCR values:             2, 3, 5, 10
Disturbance magnitudes: 0.02, 0.05, 0.10 p.u.
J candidates:           0.02, 0.05, 0.10, 0.20
D candidates:           0.5, 1.0, 2.0, 4.0
```

This gives 12 operating scenarios, 16 candidate actions per scenario, and 192 fixed-`J/D` simulation cases.

Default sampled `gamma` values:

```text
1.0, 1.1, 1.25, 1.5, 2.0
```

Default selector variants:

```text
gamma_risk_effort_linear
gamma_effort_budget
gamma_pareto_preference
```

## 6. Environment

Full simulation requires:

- MATLAB with Simulink;
- MATLAB Engine for Python;
- Python 3.x;
- PowerShell, if using `rerun_gamma_recheck_split.ps1`.

Python analysis requires common scientific packages:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib scikit-learn pytest
```

A pinned `requirements.txt` is not included. MATLAB Engine setup depends on the local MATLAB installation.

## 7. Reproduction steps

### Mode A: full local simulation and gamma recheck

Use this mode to rebuild the model, rerun the fixed-`J/D` sweep, and regenerate the main gamma-analysis artifacts.

```powershell
git clone https://github.com/chuweisg-spec/MasterProject-Chuwei.git
cd MasterProject-Chuwei
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib scikit-learn pytest
```

Build or refresh the Simulink model from MATLAB:

```matlab
cd Phase2
Phase2_01_init
phase2_02_build
```

Run tests and the full recheck workflow:

```powershell
python -m pytest -q
python Phase2\experiments\run_closed_loop_jd_sweep.py --dry-run
.\rerun_gamma_recheck_split.ps1
```

By default, the full workflow writes to:

```text
Phase2/results/local_gamma_recheck_split_v2/
```

Warning: the PowerShell workflow removes the existing output folder before writing fresh results. Copy important outputs before rerunning it.

### Mode B: regenerate paper-facing figures from frozen CSV evidence only

Use this mode when the CSV evidence already exists and only the paper figures, manifest, and figure audit need to be regenerated. This is Python-only and should not run MATLAB/Simulink.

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

## 8. Figure and table generation map

| Artifact or evidence output | Generation script | Main input | Main output location |
|---|---|---|---|
| Fixed-`J/D` sweep summary and best-parameter tables | `run_closed_loop_jd_sweep.py` or `rerun_gamma_recheck_split.ps1` | Simulink model and finite scenario/action grid | `Phase2/results/local_gamma_recheck_split_v2/closed_loop_jd_sweep_summary.csv`, `closed_loop_jd_sweep_best_params.csv` |
| Gamma-sensitive schedule tables | `generate_gamma_sensitive_schedules.py` | Fixed-sweep summary CSV | `gamma_sensitive_schedules.csv`, schedule summary CSVs |
| Gamma trade-off and ablation tables | `evaluate_gamma_sensitive_tradeoff.py` | Gamma schedules and fixed-sweep summary | `gamma_tradeoff_evaluated_results.csv`, `gamma_tradeoff_pairwise_vs_gamma1.csv`, selector/gamma summary CSVs |
| Relationship, proxy, threshold, and claim-boundary diagnostics | `analyze_gamma_relationships.py` | Trade-off outputs and proxy/surrogate evidence | `gamma_relationship_key_findings.md`, `final_claim_evidence_matrix.md`, `final_storyline.md`, `result_boundaries.md` |
| Main and appendix paper figures | `generate_gamma_paper_figures.py` | `Phase2/results/summary/gamma_final/*.csv` | `Phase2/results/figures/paper_gamma_final/*.png`, `figure_manifest.csv`, `figure_data_audit.md` |

Main paper figure mapping:

| Figure file | Source evidence | Boundary |
|---|---|---|
| `fig1_framework_gamma_selector_not_plant.png` | Conceptual schematic | `gamma` is selector/evaluation-layer logic, not plant dynamics. |
| `fig2_gamma_action_mediation_ablation.png` | `gamma_tradeoff_pairwise_vs_gamma1.csv` | Action-mediated dynamic changes, not hardware safety proof. |
| `fig3_dynamic_only_gamma_trends.png` | `gamma_dynamic_only_summary_by_selector_gamma.csv`, `gamma_dynamic_only_evaluated_results.csv` | Dynamic/frequency worsening under sampled gamma schedules. |
| `fig4_proxy_category_support_matrix.png` | `gamma_proxy_category_relationship_summary.csv`, `physical_proxy_tradeoff_support_matrix.csv` | RMS/energy proxies support the effort-side pattern; peak proxies are caveats. |
| `fig5_regime_direct_delta_heatmaps.png` | `gamma_dynamic_only_pairwise_vs_gamma1.csv` | SCR/disturbance endpoint sensitivity, not physical risk probability. |

## 9. Important output files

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

## 10. Submission version marker

The intended submission snapshot should be marked with the Git tag:

```text
submitted-report-v1
```

Recommended local commands after the final README/report evidence is frozen:

```powershell
git status
git log -1 --oneline
git tag -a submitted-report-v1 -m "Submitted report evidence snapshot"
git push origin submitted-report-v1
```

If the tag already exists and needs to move, do not force-update it without recording why the submitted evidence snapshot changed.

## 11. Suggested GitHub repository description

Use the following repository description in the GitHub About panel:

```text
Reduced-order offline proxy-audited VSM inertia-damping scheduling study for gamma-aware performance-effort trade-offs.
```

## 12. Cleanup workflow

The paper-facing cleanup helper is dry-run by default:

```powershell
python tools\cleanup_for_paper.py --dry-run
```

Use `--execute` only after reviewing the generated cleanup manifest.

## 13. License

No license text is included in this repository. Add a `LICENSE` file before distributing or reusing the repository beyond the project context.
