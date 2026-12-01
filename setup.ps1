# One-time setup: creates a virtual environment, installs packages, trains the model.
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$venvPython = ".\venv\Scripts\python.exe"

if (-not (Test-Path $venvPython)) {
    Write-Host "Creating virtual environment (venv)..." -ForegroundColor Cyan
    $created = $false
    foreach ($v in @("-3.10", "-3.11", "-3.12")) {
        try { & py $v -m venv venv 2>$null; if ($LASTEXITCODE -eq 0) { $created = $true; break } } catch { }
    }
    if (-not $created) {
        try { & python -m venv venv; if ($LASTEXITCODE -eq 0) { $created = $true } } catch { }
    }
    if (-not $created) {
        Write-Host "Python 3.10-3.12 was not found. Install it from python.org (tick 'Add Python to PATH') and run again." -ForegroundColor Red
        exit 1
    }
}

Write-Host "Installing packages (needs internet, takes a few minutes)..." -ForegroundColor Cyan
& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { Write-Host "Package installation failed. Read the error above." -ForegroundColor Red; exit 1 }

if (-not (Test-Path ".\data\loan_data.csv")) {
    & $venvPython scripts\generate_dataset.py
}

Write-Host "Training the models (about 2-5 minutes)..." -ForegroundColor Cyan
& $venvPython -m ml.train
if ($LASTEXITCODE -ne 0) { Write-Host "Training failed. Read the error above." -ForegroundColor Red; exit 1 }

Write-Host "`nSetup finished. Start the app with:  .\run.ps1" -ForegroundColor Green
