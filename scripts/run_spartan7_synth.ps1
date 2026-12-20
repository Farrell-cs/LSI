<#
.SYNOPSIS
    Verifies AMD Spartan-7 (xc7s25csga225-1) availability in Vivado, runs standalone
    synthesis & implementation (vivado/synth_spartan7.tcl), and copies signoff reports
    into submission/.
#>
[CmdletBinding()]
param(
    [string]$VivadoBin = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

function Resolve-VivadoBat {
    param([string]$Hint)
    if ($Hint -and (Test-Path $Hint)) { return $Hint }
    $candidates = @(
        "C:\AMDDesignTools\2026.1\Vivado\bin\vivado.bat",
        "C:\Xilinx\Vivado\2025.2\bin\vivado.bat",
        "C:\Xilinx\Vivado\2025.1\bin\vivado.bat",
        "C:\Xilinx\Vivado\2024.2\bin\vivado.bat"
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { return $c }
    }
    $cmd = Get-Command vivado.bat -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $cmd2 = Get-Command vivado -ErrorAction SilentlyContinue
    if ($cmd2) { return $cmd2.Source }
    return $null
}

$VivadoBat = Resolve-VivadoBat -Hint $VivadoBin
if (-not $VivadoBat) {
    Write-Host "ERROR: Vivado executable not found. Pass -VivadoBin <path\to\vivado.bat>." -ForegroundColor Red
    exit 1
}

$VivadoRoot = Split-Path (Split-Path $VivadoBat -Parent) -Parent
$Spartan7Dir = Join-Path $VivadoRoot "data\parts\xilinx\spartan7"

Write-Host "Using Vivado: $VivadoBat" -ForegroundColor Cyan

if (-not (Test-Path $Spartan7Dir)) {
    Write-Host ""
    Write-Host "Spartan-7 device files (xc7s25csga225-1) are NOT installed in this Vivado instance." -ForegroundColor Yellow
    Write-Host "Checked: $Spartan7Dir" -ForegroundColor DarkGray
    Write-Host ""
    Write-Host "To install Spartan-7 support (takes ~5 min, requires your AMD account login):" -ForegroundColor White
    Write-Host "  1. Launch AMD Installer / Information Center:"
    if (Test-Path "C:\AMDDesignTools\.xinstall\2026.1\bin\xsetup.bat") {
        Write-Host "       C:\AMDDesignTools\.xinstall\2026.1\bin\xsetup.bat  (or C:\AMDDesignTools\xic\xic.exe -> Add Design Tools or Devices 2026.1)"
    } elseif (Test-Path "C:\AMDDesignTools\xic\xic.exe") {
        Write-Host "       C:\AMDDesignTools\xic\xic.exe  (or Start Menu -> AMD -> Add Design Tools or Devices 2026.1)"
    } else {
        Write-Host "       Start Menu -> AMD / Xilinx -> Add Design Tools or Devices"
    }
    Write-Host "  2. Sign in with your AMD account and select 'Add Design Tools or Devices'."
    Write-Host "  3. Under 'Devices -> 7 Series', check 'Spartan-7' and complete installation."
    Write-Host "  4. Re-run this script:"
    Write-Host "       powershell -ExecutionPolicy Bypass -File scripts\run_spartan7_synth.ps1" -ForegroundColor Green
    Write-Host ""
    exit 2
}

Write-Host "Spartan-7 device pack detected. Running vivado/synth_spartan7.tcl..." -ForegroundColor Green
Push-Location $RepoRoot
try {
    & $VivadoBat -mode batch -nojournal -nolog -source "vivado/synth_spartan7.tcl"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: Vivado Spartan-7 synthesis exited with code $LASTEXITCODE." -ForegroundColor Red
        exit $LASTEXITCODE
    }

    $SubDir = Join-Path $RepoRoot "submission"
    New-Item -ItemType Directory -Force -Path $SubDir | Out-Null

    $Reports = @(
        "vivado\util_xc7s25csga225.rpt",
        "vivado\util_hier_xc7s25csga225.rpt",
        "vivado\timing_xc7s25csga225.rpt",
        "vivado\power_xc7s25csga225.rpt"
    )
    foreach ($rel in $Reports) {
        $src = Join-Path $RepoRoot $rel
        if (Test-Path $src) {
            Copy-Item -Path $src -Destination $SubDir -Force
            Write-Host "Copied $rel -> submission\" -ForegroundColor Green
        }
    }
    Write-Host ""
    Write-Host "DONE: Official Spartan-7 (xc7s25csga225-1) reports saved to vivado\ and submission\." -ForegroundColor Cyan
} finally {
    Pop-Location
}
