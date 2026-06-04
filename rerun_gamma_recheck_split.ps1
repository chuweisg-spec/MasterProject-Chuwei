# rerun_gamma_recheck_split.ps1
# Purpose:
# 1. Run closed-loop J/D sweep in small SCR/disturbance batches.
# 2. Combine the 12 batch CSV files.
# 3. Hard-stop if any simulation failed.
# 4. Only if 192/192 cases succeeded, regenerate gamma schedules and gamma tradeoff results.
#
# Save this file in the project root folder:
# Master-Project-Chuwei/
#   Phase2/
#   rerun_gamma_recheck_split.ps1

param(
    [string] $Out = "Phase2\results\local_gamma_recheck_split_v2"
)

$ErrorActionPreference = "Stop"

# If python is not recognized on your machine, change this to:
# $PythonExe = "py"
# $PythonBaseArgs = @("-3")
$PythonExe = "python"
$PythonBaseArgs = @()

function Invoke-PythonChecked {
    param(
        [Parameter(Mandatory = $true)]
        [string[]] $Args
    )

    Write-Host ""
    Write-Host ">>> $PythonExe $($PythonBaseArgs -join ' ') $($Args -join ' ')" -ForegroundColor Cyan

    & $PythonExe @PythonBaseArgs @Args

    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed with exit code $LASTEXITCODE"
    }
}

function Invoke-PythonStdinChecked {
    param(
        [Parameter(Mandatory = $true)]
        [string] $Code,

        [Parameter(Mandatory = $false)]
        [string] $StepName = "Embedded Python"
    )

    Write-Host ""
    Write-Host ">>> $StepName" -ForegroundColor Cyan

    $Code | & $PythonExe @PythonBaseArgs -

    if ($LASTEXITCODE -ne 0) {
        throw "$StepName failed with exit code $LASTEXITCODE"
    }
}

function Write-FailedCasesCsv {
    param(
        [Parameter(Mandatory = $true)]
        [string] $SummaryCsv,

        [Parameter(Mandatory = $true)]
        [string] $FailedCsv
    )

    if (-not (Test-Path $SummaryCsv)) {
        return 0
    }

    $Rows = Import-Csv $SummaryCsv
    $Failed = @($Rows | Where-Object { $_.status -ne "success" })
    if ($Failed.Count -gt 0) {
        $Failed | Export-Csv -NoTypeInformation -Encoding UTF8 -Path $FailedCsv
    }
    return $Failed.Count
}

# Move to the folder where this script is located.
# This assumes the script is saved in the project root.
if ($PSScriptRoot -and $PSScriptRoot.Trim().Length -gt 0) {
    Set-Location $PSScriptRoot
}

if (-not (Test-Path "Phase2\experiments\run_closed_loop_jd_sweep.py")) {
    throw "Cannot find Phase2\experiments\run_closed_loop_jd_sweep.py. Put this script in the project root folder."
}

$OutFull = [System.IO.Path]::GetFullPath((Join-Path (Get-Location) $Out))
$ProtectedSummaryFull = [System.IO.Path]::GetFullPath((Join-Path (Get-Location) "Phase2\results\summary"))
$ProtectedRawFull = [System.IO.Path]::GetFullPath((Join-Path (Get-Location) "Phase2\results\raw"))
foreach ($Protected in @($ProtectedSummaryFull, $ProtectedRawFull)) {
    if (
        $OutFull.Equals($Protected, [System.StringComparison]::OrdinalIgnoreCase) -or
        $OutFull.StartsWith($Protected + [System.IO.Path]::DirectorySeparatorChar, [System.StringComparison]::OrdinalIgnoreCase)
    ) {
        throw "Refusing to use protected canonical output path: $Out"
    }
}

$Parts = Join-Path $Out "parts"
$Raw = Join-Path $Out "raw_jd_sweep"
$Preflight = Join-Path $Out "preflight"
$FailedCases = Join-Path $Out "failed_cases.csv"

if (Test-Path $Out) {
    Write-Host "Removing existing output folder: $Out" -ForegroundColor Yellow
    Remove-Item -Recurse -Force $Out
}

New-Item -ItemType Directory -Force -Path $Out | Out-Null
New-Item -ItemType Directory -Force -Path $Parts | Out-Null
New-Item -ItemType Directory -Force -Path $Raw | Out-Null
New-Item -ItemType Directory -Force -Path $Preflight | Out-Null

Write-Host ""
Write-Host "== 1. Compile Python ==" -ForegroundColor Green

Invoke-PythonChecked @(
    "-m",
    "compileall",
    "-q",
    "Phase2"
)

Write-Host ""
Write-Host "== 2. Optional targeted Python tests ==" -ForegroundColor Green

Invoke-PythonChecked @(
    "-m",
    "pytest",
    "-q",
    "Phase2\tests\test_gamma_sensitive_selector.py",
    "Phase2\tests\test_gamma_tradeoff_analysis.py",
    "Phase2\tests\test_gamma_relationship_analysis.py",
    "Phase2\tests\test_gamma_decomposition_analysis.py"
)

Write-Host ""
Write-Host "== 3. Preflight two single closed-loop J/D cases ==" -ForegroundColor Green
Write-Host "Full 192-case sweep will not start unless both debug cases succeed." -ForegroundColor Yellow

Invoke-PythonChecked @(
    "Phase2\experiments\debug_closed_loop_jd_case.py",
    "--SCR", "2",
    "--disturbance-mag", "0.05",
    "--J", "0.02",
    "--D", "0.5",
    "--segment-duration", "0.5",
    "--sim-time", "5.0",
    "--disturbance-time", "1.0",
    "--max-step", "0.01",
    "--out-dir", (Join-Path $Preflight "known_success_like")
)

Invoke-PythonChecked @(
    "Phase2\experiments\debug_closed_loop_jd_case.py",
    "--SCR", "10",
    "--disturbance-mag", "0.02",
    "--J", "0.02",
    "--D", "0.5",
    "--segment-duration", "0.5",
    "--sim-time", "5.0",
    "--disturbance-time", "1.0",
    "--max-step", "0.01",
    "--out-dir", (Join-Path $Preflight "historically_failing")
)

Write-Host ""
Write-Host "== 4. Run closed-loop J/D sweep in small batches ==" -ForegroundColor Green
Write-Host "This starts a fresh Python process for each SCR/disturbance batch." -ForegroundColor Yellow
Write-Host "Each process reuses one MATLAB runner across its 16 J/D cases." -ForegroundColor Yellow
Write-Host "Output folder: $Out" -ForegroundColor Yellow

$ScrValues = @("2", "3", "5", "10")
$DmagValues = @("0.02", "0.05", "0.10")

foreach ($SCR in $ScrValues) {
    foreach ($DMAG in $DmagValues) {
        $SafeSCR = $SCR.Replace(".", "p")
        $SafeDMAG = $DMAG.Replace(".", "p")

        $PartSummary = Join-Path $Parts "closed_loop_jd_sweep_summary__SCR_${SafeSCR}__dmag_${SafeDMAG}.csv"
        $PartBest = Join-Path $Parts "closed_loop_jd_sweep_best__SCR_${SafeSCR}__dmag_${SafeDMAG}.csv"

        Write-Host ""
        Write-Host "---- Running SCR=$SCR disturbance_mag=$DMAG ----" -ForegroundColor Magenta

        $BatchArgs = @(
            "Phase2\experiments\run_closed_loop_jd_sweep.py",
            "--resume",
            "--SCR-list", $SCR,
            "--disturbance-mag-list", $DMAG,
            "--summary-csv", $PartSummary,
            "--best-csv", $PartBest,
            "--raw-dir", $Raw,
            "--reuse-matlab-per-process",
            "--case-retries", "2",
            "--retry-delay-sec", "5",
            "--fail-on-case-failure"
        )

        Write-Host ""
        Write-Host ">>> $PythonExe $($PythonBaseArgs -join ' ') $($BatchArgs -join ' ')" -ForegroundColor Cyan

        & $PythonExe @PythonBaseArgs @BatchArgs
        $BatchExitCode = $LASTEXITCODE
        $FailedCount = Write-FailedCasesCsv -SummaryCsv $PartSummary -FailedCsv $FailedCases

        if ($BatchExitCode -ne 0) {
            throw "Batch SCR=$SCR disturbance_mag=$DMAG failed with exit code $BatchExitCode. Failed rows written to $FailedCases when available."
        }
        if ($FailedCount -gt 0) {
            throw "Batch SCR=$SCR disturbance_mag=$DMAG produced $FailedCount failed rows. Failed rows written to $FailedCases."
        }
    }
}

Write-Host ""
Write-Host "== 5. Combine batch summaries and recompute global grouped scores ==" -ForegroundColor Green

$CombinePython = @'
from pathlib import Path
import csv
import os
import sys
import pandas as pd

project = Path.cwd()
sys.path.insert(0, str((project / "Phase2").resolve()))

from vsm_sim.closed_loop_diagnostics import (
    score_closed_loop_jd_sweep_rows,
    select_closed_loop_jd_best_params,
    write_jd_sweep_summary_csv,
    write_jd_sweep_best_params_csv,
)

out = Path(os.environ["LOCAL_GAMMA_RECHECK_OUT"])
parts_dir = out / "parts"
parts = sorted(parts_dir.glob("closed_loop_jd_sweep_summary__SCR_*__dmag_*.csv"))

if len(parts) != 12:
    raise SystemExit(f"Expected 12 part summaries, found {len(parts)} in {parts_dir}")

rows = []
for path in parts:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        file_rows = [dict(row) for row in reader]
        if len(file_rows) != 16:
            raise SystemExit(f"{path} should contain 16 rows, found {len(file_rows)}")
        rows.extend(file_rows)

if len(rows) != 192:
    raise SystemExit(f"Expected 192 combined rows, found {len(rows)}")

scored_rows = score_closed_loop_jd_sweep_rows(rows)
expected_group_size = 16
best_rows = select_closed_loop_jd_best_params(
    scored_rows,
    expected_group_size=expected_group_size,
)

summary_csv = out / "closed_loop_jd_sweep_summary.csv"
best_csv = out / "closed_loop_jd_sweep_best_params.csv"
failed_cases_csv = out / "failed_cases.csv"

write_jd_sweep_summary_csv(summary_csv, scored_rows)
write_jd_sweep_best_params_csv(best_csv, best_rows)

df = pd.read_csv(summary_csv)

print("")
print("Combined summary:", summary_csv)
print("Best params:", best_csv)
print("")
print("Status counts:")
print(df["status"].value_counts(dropna=False).to_string())

failed = df[df["status"] != "success"]
if not failed.empty:
    failed.to_csv(failed_cases_csv, index=False)
    print("")
    print("Failed rows:")
    print(failed[["SCR", "disturbance_mag", "J", "D", "status", "error_message"]].to_string(index=False))
    print(f"Failed cases CSV: {failed_cases_csv}")
    raise SystemExit("Combined sweep still has failed rows. Do not run gamma analysis yet.")

score_na = int(df["score"].isna().sum())
if score_na:
    raise SystemExit(f"Combined sweep still has {score_na} NaN scores.")

expected_group_size = 16
group_sizes = df.groupby(["SCR", "disturbance_mag"]).size()
bad_groups = group_sizes[group_sizes != expected_group_size]
if not bad_groups.empty:
    print("")
    print("Bad group sizes:")
    print(bad_groups.to_string())
    raise SystemExit("Some SCR/disturbance groups are incomplete.")

print("")
print("All 192 J/D sweep cases succeeded and all scores are finite.")
print("")
print("Group sizes:")
print(group_sizes.to_string())
'@

$env:LOCAL_GAMMA_RECHECK_OUT = $Out
Invoke-PythonStdinChecked -Code $CombinePython -StepName "Combine local J/D sweep summaries"

Write-Host ""
Write-Host "== 6. Re-run gamma-sensitive schedules on complete local split sweep ==" -ForegroundColor Green

Invoke-PythonChecked @(
    "Phase2\experiments\generate_gamma_sensitive_schedules.py",
    "--source-csv", "$Out\closed_loop_jd_sweep_summary.csv",
    "--source-manifest-csv", "$Out\gamma_sensitive_schedule_source_manifest.csv",
    "--candidates-csv", "$Out\gamma_sensitive_schedule_candidates.csv",
    "--schedules-csv", "$Out\gamma_sensitive_schedules.csv",
    "--constraint-details-csv", "$Out\gamma_sensitive_schedule_constraint_details.csv",
    "--summary-by-gamma-csv", "$Out\gamma_sensitive_schedule_summary_by_gamma.csv",
    "--summary-by-scr-gamma-csv", "$Out\gamma_sensitive_schedule_summary_by_scr_gamma.csv",
    "--summary-by-disturbance-gamma-csv", "$Out\gamma_sensitive_schedule_summary_by_disturbance_gamma.csv",
    "--action-sensitivity-csv", "$Out\gamma_sensitive_action_sensitivity_summary.csv",
    "--key-findings-md", "$Out\gamma_sensitive_schedule_key_findings.md"
)

Write-Host ""
Write-Host "== 7. Re-run gamma tradeoff evaluation ==" -ForegroundColor Green

Invoke-PythonChecked @(
    "Phase2\experiments\evaluate_gamma_sensitive_tradeoff.py",
    "--schedules-csv", "$Out\gamma_sensitive_schedules.csv",
    "--candidates-csv", "$Out\gamma_sensitive_schedule_candidates.csv",
    "--action-sensitivity-input-csv", "$Out\gamma_sensitive_action_sensitivity_summary.csv",
    "--closed-loop-jd-sweep-summary-csv", "$Out\closed_loop_jd_sweep_summary.csv",
    "--source-manifest-csv", "$Out\gamma_tradeoff_source_manifest.csv",
    "--evaluated-results-csv", "$Out\gamma_tradeoff_evaluated_results.csv",
    "--constraint-details-csv", "$Out\gamma_tradeoff_constraint_details.csv",
    "--ablation-results-csv", "$Out\gamma_tradeoff_ablation_results.csv",
    "--summary-by-selector-gamma-csv", "$Out\gamma_tradeoff_summary_by_selector_gamma.csv",
    "--summary-by-selector-gamma-ablation-csv", "$Out\gamma_tradeoff_summary_by_selector_gamma_ablation.csv",
    "--summary-by-scr-gamma-ablation-csv", "$Out\gamma_tradeoff_summary_by_scr_gamma_ablation.csv",
    "--summary-by-disturbance-gamma-ablation-csv", "$Out\gamma_tradeoff_summary_by_disturbance_gamma_ablation.csv",
    "--pairwise-vs-gamma1-csv", "$Out\gamma_tradeoff_pairwise_vs_gamma1.csv",
    "--action-sensitivity-summary-csv", "$Out\gamma_tradeoff_action_sensitivity_summary.csv",
    "--selector-comparison-csv", "$Out\gamma_tradeoff_selector_comparison.csv",
    "--key-findings-md", "$Out\gamma_tradeoff_key_findings.md",
    "--ablation-doc-md", "$Out\gamma_tradeoff_ablation.md"
)

Write-Host ""
Write-Host "== 8. Re-run gamma relationship analysis ==" -ForegroundColor Green
Write-Host "This uses the local split gamma outputs plus existing canonical physical/surrogate evidence files." -ForegroundColor Yellow

Invoke-PythonChecked @(
    "Phase2\experiments\analyze_gamma_relationships.py",
    "--gamma-sensitive-schedules-csv", "$Out\gamma_sensitive_schedules.csv",
    "--gamma-tradeoff-evaluated-results-csv", "$Out\gamma_tradeoff_evaluated_results.csv",
    "--gamma-tradeoff-pairwise-vs-gamma1-csv", "$Out\gamma_tradeoff_pairwise_vs_gamma1.csv",
    "--gamma-tradeoff-action-sensitivity-summary-csv", "$Out\gamma_tradeoff_action_sensitivity_summary.csv",
    "--source-manifest-csv", "$Out\gamma_relationship_source_manifest.csv",
    "--action-transition-summary-csv", "$Out\gamma_action_transition_summary.csv",
    "--action-transition-by-selector-scenario-csv", "$Out\gamma_action_transition_by_selector_scenario.csv",
    "--action-monotonicity-summary-csv", "$Out\gamma_action_monotonicity_summary.csv",
    "--performance-slope-summary-csv", "$Out\gamma_performance_slope_summary.csv",
    "--proxy-slope-summary-csv", "$Out\gamma_proxy_slope_summary.csv",
    "--threshold-knee-summary-csv", "$Out\gamma_threshold_knee_summary.csv",
    "--mediation-summary-csv", "$Out\gamma_mediation_summary.csv",
    "--regime-summary-by-scr-disturbance-csv", "$Out\gamma_regime_summary_by_scr_disturbance.csv",
    "--proxy-category-relationship-summary-csv", "$Out\gamma_proxy_category_relationship_summary.csv",
    "--surrogate-relationship-consistency-csv", "$Out\gamma_surrogate_relationship_consistency.csv",
    "--key-findings-md", "$Out\gamma_relationship_key_findings.md",
    "--gamma-relationship-analysis-md", "$Out\gamma_relationship_analysis.md",
    "--final-claim-evidence-matrix-md", "$Out\final_claim_evidence_matrix.md",
    "--final-storyline-md", "$Out\final_storyline.md",
    "--result-boundaries-md", "$Out\result_boundaries.md",
    "--surrogate-evidence-audit-md", "$Out\surrogate_evidence_audit.md",
    "--decision-log-md", "$Out\decision_log.md"
)

Write-Host ""
Write-Host "== 9. Final sanity summary ==" -ForegroundColor Green

$SummaryPython = @'
from pathlib import Path
import os
import pandas as pd

out = Path(os.environ["LOCAL_GAMMA_RECHECK_OUT"])

jd = pd.read_csv(out / "closed_loop_jd_sweep_summary.csv")
gamma = pd.read_csv(out / "gamma_tradeoff_summary_by_selector_gamma.csv")
pair = pd.read_csv(out / "gamma_tradeoff_pairwise_vs_gamma1.csv")

print("")
print("J/D sweep status:")
print(jd["status"].value_counts(dropna=False).to_string())

failed = jd[jd["status"] != "success"]
if not failed.empty:
    raise SystemExit("Final check failed: J/D sweep still has failed rows.")

print("")
print("J/D group sizes:")
print(jd.groupby(["SCR", "disturbance_mag"]).size().to_string())

print("")
print("Gamma summary:")
cols = [
    "selector_type",
    "gamma",
    "row_count",
    "mean_performance_score",
    "mean_rocof_abs_max",
    "mean_nadir_deviation",
    "safe_case_ratio",
    "mean_selected_J",
    "mean_selected_D",
    "mean_normalized_control_effort",
    "action_change_rate_vs_gamma_1",
    "dynamic_response_change_rate_vs_gamma_1",
]
existing_cols = [c for c in cols if c in gamma.columns]
print(gamma[existing_cols].to_string(index=False))

print("")
print("Ablation gamma=2 vs gamma=1:")
rows = pair[pair["gamma"] == 2.0]
agg = rows.groupby(["ablation_mode", "selector_type"]).agg(
    delta_performance_score=("delta_performance_score", "mean"),
    delta_rocof_abs_max=("delta_rocof_abs_max", "mean"),
    delta_nadir_deviation=("delta_nadir_deviation", "mean"),
    delta_total_violation_severity=("delta_total_violation_severity", "mean"),
    delta_normalized_control_effort=("delta_normalized_control_effort", "mean"),
    action_change_rate=("action_changed", "mean"),
    dynamic_response_change_rate=("dynamic_response_changed", "mean"),
)
print(agg.to_string())

print("")
print("Key output files:")
for name in [
    "closed_loop_jd_sweep_summary.csv",
    "closed_loop_jd_sweep_best_params.csv",
    "gamma_tradeoff_summary_by_selector_gamma.csv",
    "gamma_tradeoff_pairwise_vs_gamma1.csv",
    "gamma_relationship_key_findings.md",
    "final_claim_evidence_matrix.md",
    "result_boundaries.md",
]:
    path = out / name
    print(f"- {path} exists={path.exists()}")

print("")
print("Local split gamma recheck complete.")
'@

Invoke-PythonStdinChecked -Code $SummaryPython -StepName "Final local gamma sanity summary"

Write-Host ""
Write-Host "== Complete ==" -ForegroundColor Green
Write-Host "Main outputs are in: $Out" -ForegroundColor Green
Write-Host ""
Write-Host "Most important files to send back:" -ForegroundColor Yellow
Write-Host "1. $Out\closed_loop_jd_sweep_summary.csv"
Write-Host "2. $Out\gamma_tradeoff_summary_by_selector_gamma.csv"
Write-Host "3. $Out\gamma_tradeoff_pairwise_vs_gamma1.csv"
Write-Host "4. $Out\gamma_relationship_key_findings.md"
Write-Host "5. $Out\final_claim_evidence_matrix.md"
Write-Host "6. $Out\result_boundaries.md"
