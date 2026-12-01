# Starts the LoanGuard AI web app at http://127.0.0.1:8000
Set-Location $PSScriptRoot
$venvPython = ".\venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) { Write-Host "Run .\setup.ps1 first." -ForegroundColor Red; exit 1 }
if (-not (Test-Path ".\ml\artifacts\loanguard_model.joblib")) {
    Write-Host "No trained model found - training now..." -ForegroundColor Cyan
    & $venvPython -m ml.train
}
Write-Host "Open http://127.0.0.1:8000 in your browser (press Ctrl+C here to stop)." -ForegroundColor Green
& $venvPython -m uvicorn app.main:app --host 127.0.0.1 --port 8000
