<#
.SYNOPSIS
    Put JARVIS on the Desktop and in the Start Menu, so it launches like any other app.

.DESCRIPTION
    Run once, from the repository root:

        .\scripts\install_shortcuts.ps1

    After this, JARVIS is a normal Windows application: press Start, type "jarvis",
    press Enter. No terminal, ever.

    The shortcuts point at .venv\Scripts\jarvis-gui.exe, which pip builds against
    pythonw.exe -- so launching it never flashes a console window.

.PARAMETER Remove
    Delete the shortcuts again.

.PARAMETER NoPin
    Skip the reminder about pinning to the taskbar.

.PARAMETER Demo
    Instead, create (or with -Remove, delete) a Desktop shortcut "JARVIS Offline Demo" that
    starts the offline demonstration mode (jarvis-gui --demo): no internet needed, reasoning
    simulated and labelled as such on screen, Google switched off.
#>
[CmdletBinding()]
param(
    [switch]$Remove,
    [switch]$NoPin,
    [switch]$Demo
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

$desktop   = [Environment]::GetFolderPath("Desktop")
$startMenu = Join-Path ([Environment]::GetFolderPath("StartMenu")) "Programs"
$targets   = @(
    (Join-Path $desktop   "JARVIS.lnk"),
    (Join-Path $startMenu "JARVIS.lnk")
)
$arguments   = ""
$description = "JARVIS - voice assistant"
if ($Demo) {
    $targets     = @((Join-Path $desktop "JARVIS Offline Demo.lnk"))
    $arguments   = "--demo"
    $description = "JARVIS - offline demonstration mode (simulated reasoning, no Google)"
}

if ($Remove) {
    foreach ($path in $targets) {
        if (Test-Path $path) { Remove-Item $path -Force; Write-Host "  removed $path" }
    }
    Write-Host "Shortcuts removed." -ForegroundColor Green
    exit 0
}

# --- checks ----------------------------------------------------------------
$launcher = Join-Path $repoRoot ".venv\Scripts\jarvis-gui.exe"
if (-not (Test-Path $launcher)) {
    Write-Host "jarvis-gui.exe was not found." -ForegroundColor Red
    Write-Host "  Install the desktop interface first:"
    Write-Host '    .\.venv\Scripts\python.exe -m pip install -e ".[gui]"'
    exit 1
}

# --- icon ------------------------------------------------------------------
# Drawn rather than shipped, so it always matches the interface.
$venvPython = Join-Path $repoRoot ".venv\Scripts\python.exe"
& $venvPython (Join-Path $repoRoot "scripts\make_icon.py") | Out-Null
$icon = Join-Path $env:USERPROFILE ".jarvis\jarvis.ico"
if (-not (Test-Path $icon)) {
    Write-Host "  (could not draw an icon; using the default)" -ForegroundColor Yellow
    $icon = $launcher
}

# --- shortcuts -------------------------------------------------------------
$shell = New-Object -ComObject WScript.Shell
foreach ($path in $targets) {
    $parent = Split-Path -Parent $path
    if (-not (Test-Path $parent)) { New-Item -ItemType Directory -Force $parent | Out-Null }

    $link = $shell.CreateShortcut($path)
    $link.TargetPath       = $launcher
    $link.Arguments        = $arguments
    # Working directory matters: JARVIS reads .env from wherever it starts.
    $link.WorkingDirectory = $repoRoot
    $link.IconLocation     = $icon
    $link.Description      = $description
    $link.WindowStyle      = 1
    $link.Save()
    Write-Host "  created $path"
}

Write-Host ""
Write-Host "Done." -ForegroundColor Green
Write-Host "JARVIS is now on your Desktop and in the Start Menu."
if (-not $NoPin) {
    Write-Host ""
    Write-Host "To pin it to the taskbar: right-click the Desktop icon -> Show more options"
    Write-Host "  -> Pin to taskbar. Windows does not allow scripts to do this for you."
}
