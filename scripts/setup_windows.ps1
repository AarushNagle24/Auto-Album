$ErrorActionPreference = "Stop"

param(
    [switch]$SkipModelDownload
)

$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Push-Location $Root
try {
    if (-not (Test-Path ".venv")) {
        python -m venv .venv
    }

    $Python = Join-Path $Root ".venv\Scripts\python.exe"
    & $Python -m pip install --upgrade pip
    & $Python -m pip install -e ".[dev]"

    if (-not $SkipModelDownload) {
        & $Python .\scripts\prefetch_model.py --device cpu
    }

    Write-Host ""
    Write-Host "Setup complete."
    Write-Host "Run the app with:"
    Write-Host ".\.venv\Scripts\python.exe -m image_sorter.main"
}
finally {
    Pop-Location
}

