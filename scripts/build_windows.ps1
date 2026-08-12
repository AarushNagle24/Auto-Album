$ErrorActionPreference = "Stop"

$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Push-Location $Root
try {
    if (-not (Test-Path ".venv")) {
        python -m venv .venv
    }

    $Python = Join-Path $Root ".venv\Scripts\python.exe"
    & $Python -m pip install --upgrade pip
    & $Python -m pip install -e ".[dev]"
    & $Python -m PyInstaller .\scripts\ImageSorter.spec --noconfirm --distpath .\dist --workpath .\build

    Write-Host ""
    Write-Host "Build complete:"
    Write-Host (Join-Path $Root "dist\ImageSorter\ImageSorter.exe")
}
finally {
    Pop-Location
}

