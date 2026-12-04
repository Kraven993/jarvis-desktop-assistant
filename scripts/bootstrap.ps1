<#
.SYNOPSIS
    Create the virtual environment and install JARVIS.

.DESCRIPTION
    Run from the repository root:

        .\scripts\bootstrap.ps1

    Pins the interpreter to Python 3.12 and fails loudly otherwise. That is not
    fussiness: onnxruntime and ctranslate2 -- the CPU engines behind the wake word and
    speech-to-text -- publish no wheels for 3.13 or 3.14, and on this machine `py`
    defaults to 3.14. Installing under the default interpreter produces a confusing
    build failure several minutes in, so it is better to stop here with a clear reason.

.PARAMETER Minimal
    Install only the text-only stack (no audio, no models). Useful on a machine where
    you only want `jarvis chat`.
#>
[CmdletBinding()]
param(
    [switch]$Minimal
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

Write-Host "JARVIS bootstrap" -ForegroundColor Cyan
Write-Host "  repository: $repoRoot"

# --- locate a 3.12 interpreter --------------------------------------------
$python = $null
$candidates = @(
    "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
    "$env:ProgramFiles\Python312\python.exe"
)
foreach ($candidate in $candidates) {
    if (Test-Path $candidate) { $python = $candidate; break }
}
if (-not $python) {
    # `py -3.12` is the launcher's way of asking for a specific version.
    try {
        $probe = & py -3.12 -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $probe) { $python = $probe.Trim() }
    } catch { }
}
if (-not $python) {
    Write-Host ""
    Write-Host "Python 3.12 was not found." -ForegroundColor Red
    Write-Host "  onnxruntime and ctranslate2 have no wheels for 3.13 or 3.14, so 3.12 is required."
    Write-Host "  Install it from https://www.python.org/downloads/release/python-3129/"
    Write-Host "  then re-run this script."
    exit 1
}
Write-Host "  interpreter: $python"

# --- virtual environment ---------------------------------------------------
if (-not (Test-Path ".venv")) {
    Write-Host "  creating .venv…"
    & $python -m venv .venv
    if ($LASTEXITCODE -ne 0) { Write-Host "venv creation failed" -ForegroundColor Red; exit 1 }
} else {
    Write-Host "  .venv already exists"
}

$venvPython = Join-Path $repoRoot ".venv\Scripts\python.exe"
& $venvPython -m pip install --upgrade pip --quiet

# --- dependencies ----------------------------------------------------------
if ($Minimal) {
    $extras = ".[dev]"
    Write-Host "  installing (minimal: text only)…"
} else {
    $extras = ".[voice,gemini,windows,dev]"
    Write-Host "  installing (full: voice, Gemini, Windows, dev)…"
}
& $venvPython -m pip install -e $extras
if ($LASTEXITCODE -ne 0) { Write-Host "install failed" -ForegroundColor Red; exit 1 }

# Record exactly what was installed. The pyproject declares lower bounds so it keeps
# working over time; this file is what makes a broken upgrade reproducible.
& $venvPython -m pip freeze | Out-File -FilePath "requirements.lock.txt" -Encoding utf8
Write-Host "  wrote requirements.lock.txt"

# --- .env ------------------------------------------------------------------
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "  created .env from .env.example" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "Done." -ForegroundColor Green
Write-Host "Next:"
Write-Host "  .\.venv\Scripts\python.exe -m pytest                        # should be all green"
Write-Host "  .\.venv\Scripts\python.exe -m jarvis doctor                 # what is still missing"
Write-Host "  .\.venv\Scripts\python.exe -m jarvis chat --llm scripted    # talk to it, no key needed"
if (-not $Minimal) {
    Write-Host "  .\.venv\Scripts\python.exe scripts\fetch_models.py --all   # ~1 GB of models"
}
