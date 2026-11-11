# Run the PhenoFirst pipeline end to end on the real datasets.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_pipeline.ps1 -Budgets "8000,20000,45000"
#   powershell -ExecutionPolicy Bypass -File scripts\run_pipeline.ps1                 # no menu yet
#   powershell -ExecutionPolicy Bypass -File scripts\run_pipeline.ps1 -SkipDownload -Budgets "..."
#
# Steps: 01 download -> 02 build knowledge base -> 03 tune likelihood on real cases
#        -> 04 calibrate against published yields -> 05 validate on held-out real cases.
#
# -Budgets  per-child budgets in the currency of your test menu (your real figures).
# Pathway validation needs config\test_menu.yaml with real prices. Without it, or without -Budgets,
# step 5 runs the phenotype-ranking validation only and tells you what is missing.
# The optional simulation (08) is never run from here.

param(
    [string]$Budgets = "",
    [string]$Menu = "config\test_menu.yaml",
    [switch]$SkipDownload
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "No .venv found. Run scripts\setup_venv.ps1 first." }

function Invoke-Step {
    param([string]$Title, [string[]]$StepArgs)
    Write-Host ""
    Write-Host "==== $Title ====" -ForegroundColor Cyan
    & $python @StepArgs
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $Title" }
}

if (-not $SkipDownload) {
    Invoke-Step "1/5 Download source datasets" @("scripts\01_download_data.py")
}
Invoke-Step "2/5 Build knowledge base" @("scripts\02_build_knowledge_base.py")
Invoke-Step "3/5 Tune phenotype likelihood on real cases" @("scripts\03_tune_likelihood.py")
Invoke-Step "4/5 Calibrate yields against published figures" @("scripts\04_calibrate_yields.py")

$haveMenu = Test-Path $Menu
if ($haveMenu -and $Budgets -ne "") {
    Invoke-Step "5/5 Validate on held-out real cases (ranking + pathways)" @("scripts\05_validate_real_cases.py", "--menu", $Menu, "--budgets", $Budgets)
} else {
    Invoke-Step "5/5 Validate on held-out real cases (ranking only)" @("scripts\05_validate_real_cases.py", "--ranking-only")
    Write-Host ""
    if (-not $haveMenu) {
        Write-Host "Pathway validation skipped: $Menu not found." -ForegroundColor Yellow
        Write-Host "Copy config\test_menu.template.yaml to config\test_menu.yaml and enter your centre's real tests and prices."
    }
    if ($Budgets -eq "") {
        Write-Host "Pathway validation skipped: no -Budgets given (per-child budgets in the menu currency)." -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "Pipeline finished. Per-patient use:" -ForegroundColor Green
Write-Host "  python scripts\06_recommend.py --patient patients\<id>.yaml --budget <amount>"
