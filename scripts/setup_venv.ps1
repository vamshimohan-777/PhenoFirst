# Create the project virtual environment in .venv and install PhenoFirst into it.
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup_venv.ps1          # runtime dependencies
#   powershell -ExecutionPolicy Bypass -File scripts\setup_venv.ps1 -Dev     # plus ruff and mypy
#   powershell -ExecutionPolicy Bypass -File scripts\setup_venv.ps1 -PythonVersion 3.11
#
# Downloads nothing but Python packages and runs no pipeline step.

param(
    [string]$PythonVersion = "3.12",
    [switch]$Dev
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$venvPython = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "Creating .venv with Python $PythonVersion ..."
    & py "-$PythonVersion" -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Could not create the virtual environment (is Python $PythonVersion installed? try -PythonVersion 3.11)" }
} else {
    Write-Host ".venv already exists - reusing it."
}

$requirements = "requirements.txt"
if ($Dev) { $requirements = "requirements-dev.txt" }

& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }
& $venvPython -m pip install -r $requirements
if ($LASTEXITCODE -ne 0) { throw "dependency installation failed" }
& $venvPython -m pip install --no-deps -e .
if ($LASTEXITCODE -ne 0) { throw "installing phenofirst failed" }

Write-Host ""
& $venvPython scripts\check_environment.py
if ($LASTEXITCODE -ne 0) { throw "Environment check failed - see the messages above" }

Write-Host ""
Write-Host "Environment ready. Activate it with:  .\.venv\Scripts\Activate.ps1"
Write-Host "Then start with:                     python scripts\01_download_data.py"
