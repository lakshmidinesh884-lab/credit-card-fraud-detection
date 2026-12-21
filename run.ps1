# Windows PowerShell helper for the Credit Card Fraud Detection System
# Usage:
#   .\run.ps1 pipeline
#   .\run.ps1 api
#   .\run.ps1 simulator
#   .\run.ps1 dashboard

param(
    [Parameter(Position = 0)]
    [ValidateSet("pipeline", "eda", "train", "api", "simulator", "dashboard", "help")]
    [string]$Command = "help"
)

$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectDir

$Python = Join-Path $ProjectDir ".venv\Scripts\python.exe"
$Uvicorn = Join-Path $ProjectDir ".venv\Scripts\uvicorn.exe"
$Streamlit = Join-Path $ProjectDir ".venv\Scripts\streamlit.exe"

if (-not (Test-Path $Python)) { $Python = "python" }
if (-not (Test-Path $Uvicorn)) { $Uvicorn = "uvicorn" }
if (-not (Test-Path $Streamlit)) { $Streamlit = "streamlit" }

switch ($Command) {
    "pipeline" {
        & $Python -m src.eda
        & $Python -m src.train
    }
    "eda"       { & $Python -m src.eda }
    "train"     { & $Python -m src.train }
    "api"       { & $Uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload }
    "simulator" { & $Python -m src.simulator --api-url http://127.0.0.1:8000 --interval 1.0 --fraud-rate 0.02 }
    "dashboard" { & $Streamlit run dashboard/app.py --server.port 8501 }
    default {
        Write-Host "Usage: .\run.ps1 {pipeline|eda|train|api|simulator|dashboard}"
    }
}
