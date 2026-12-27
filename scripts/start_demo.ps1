<#
.SYNOPSIS
    Starts the WebSerial X-Ray CAM Dashboard on http://localhost:8080/dashboard/
    and optionally flashes the Zybo Z7-10 bitstream via Vivado JTAG (-Program).
#>
[CmdletBinding()]
param(
    [switch]$Program,
    [int]$Port = 8080,
    [switch]$NoBrowser,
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
    return $null
}

function Resolve-PythonExe {
    $venvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (Test-Path $venvPy) { return $venvPy }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

if ($Program) {
    $VivadoBat = Resolve-VivadoBat -Hint $VivadoBin
    if (-not $VivadoBat) {
        Write-Host "ERROR: Vivado executable not found for -Program. Pass -VivadoBin <path\to\vivado.bat>." -ForegroundColor Red
        exit 1
    }
    $BitFile = Join-Path $RepoRoot "vivado\fpga_board_top_zybo_z7.bit"
    if (-not (Test-Path $BitFile)) {
        Write-Host "ERROR: Bitstream not found at $BitFile" -ForegroundColor Red
        exit 1
    }
    Write-Host "Programming Digilent Zybo Z7-10 via JTAG ($BitFile)..." -ForegroundColor Cyan
    Push-Location $RepoRoot
    try {
        & $VivadoBat -mode batch -nojournal -nolog -source "vivado/program_zybo.tcl"
        if ($LASTEXITCODE -ne 0) {
            Write-Host "ERROR: JTAG programming failed (exit code $LASTEXITCODE)." -ForegroundColor Red
            exit $LASTEXITCODE
        }
    } finally {
        Pop-Location
    }
    Write-Host "Zybo Z7-10 programmed! Ensure SW1 (P15 rst_n) is UP (run) and SW0 (G15 ee_enable) is UP." -ForegroundColor Green
}

$PythonExe = Resolve-PythonExe
if (-not $PythonExe) {
    Write-Host "ERROR: Python executable not found (.venv\Scripts\python.exe or PATH)." -ForegroundColor Red
    exit 1
}

$DashUrl = "http://localhost:$Port/dashboard/"
Write-Host ""
Write-Host "Starting local HTTP server for WebSerial X-Ray Dashboard..." -ForegroundColor Cyan
Write-Host "  URL        : $DashUrl" -ForegroundColor White
Write-Host "  Board UART : Pmod JE Pin 2 (W16, FPGA TX -> Adapter RX) / Pin 3 (J15, FPGA RX <- Adapter TX) / GND" -ForegroundColor White
Write-Host "  Baud       : 115,200 bps 8N1 (100 MHz Zybo Z7-10)" -ForegroundColor White
Write-Host "  Press Ctrl+C to stop the server." -ForegroundColor DarkGray
Write-Host ""

if (-not $NoBrowser) {
    Start-Job -ScriptBlock {
        param($Url)
        Start-Sleep -Milliseconds 900
        Start-Process $Url
    } -ArgumentList $DashUrl | Out-Null
}

Push-Location $RepoRoot
try {
    & $PythonExe -m http.server $Port --bind 127.0.0.1
} finally {
    Pop-Location
}
