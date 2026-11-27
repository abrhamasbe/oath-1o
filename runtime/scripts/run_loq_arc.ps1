<#
.SYNOPSIS
    Single-command Windows 11 Lenovo LOQ build & launch script for `oath-runtime`.
    Target: Intel Core i5-12450HX + 16 GB RAM + Intel Arc A530M (4 GB Dedicated VRAM via Vulkan).
#>
param(
    [string]$ModelPath = ".\artifacts\oath-1o-q4_k_m.oath",
    [ValidateSet("none", "low", "high")]
    [string]$ThinkingMode = "low",
    [int]$CtxSize = 524288,
    [int]$HotVramTokens = 49152,
    [int]$MaxTokens = 131072,
    [int]$MtpDraft = 2,
    [int]$Port = 8081,
    [switch]$AllowIgpuFallback
)

$ErrorActionPreference = "Stop"
Write-Host "=== Octanon Labs :: Oath 1.o Local Runtime Launcher (Lenovo LOQ / Intel Arc A530M) ===" -ForegroundColor Cyan

# 1. Inspect Windows GPU adapters and verify Intel Arc discrete GPU presence
$gpus = Get-CimInstance Win32_VideoController | Select-Object Name, AdapterRAM, DriverVersion
Write-Host "[1/3] Detected Windows Display Adapters:"
foreach ($g in $gpus) {
    $vramMb = [math]::Round(($g.AdapterRAM / 1MB), 0)
    Write-Host ("  - {0} | Driver={1} | ReportedRAM={2} MB" -f $g.Name, $g.DriverVersion, $vramMb)
}

$arcGpu = $gpus | Where-Object { $_.Name -match "A530M" }
if (-not $arcGpu -and -not $AllowIgpuFallback) {
    throw "GUARDRAIL: Intel Arc A530M adapter not detected in Win32_VideoController. Refusing silent fallback to Intel UHD Graphics unless -AllowIgpuFallback is passed."
}

# 2. Build `oath-runtime.exe` in Release mode if binary does not exist yet
$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$RuntimeDir = Join-Path $RepoRoot "runtime"
$BuildDir = Join-Path $RuntimeDir "build-win-x64"
$ExePath = Join-Path $BuildDir "Release\oath-runtime.exe"
if (-not (Test-Path $ExePath)) {
    $ExePathAlt = Join-Path $BuildDir "oath-runtime.exe"
    if (Test-Path $ExePathAlt) { $ExePath = $ExePathAlt }
}

if (-not (Test-Path $ExePath)) {
    Write-Host "[2/3] Compiling C++20 Vulkan `oath-runtime` (Release AVX2)..." -ForegroundColor Yellow
    cmake -S $RuntimeDir -B $BuildDir -DCMAKE_BUILD_TYPE=Release
    if ($LASTEXITCODE -ne 0) { throw "CMake configure failed ($LASTEXITCODE)." }
    cmake --build $BuildDir --config Release --parallel
    if ($LASTEXITCODE -ne 0) { throw "CMake build failed ($LASTEXITCODE)." }
    if (-not (Test-Path $ExePath)) {
        $ExePath = Join-Path $BuildDir "oath-runtime.exe"
    }
} else {
    Write-Host "[2/3] Using compiled binary: $ExePath" -ForegroundColor Green
}

# 3. Launch `oath-runtime` locked to Intel Arc Vulkan device with 2-tier 512K paging + MTP self-drafting
$ArgsList = @(
    "--model", $ModelPath,
    "--device", "A530M",
    "--thinking", $ThinkingMode,
    "--ctx-size", "$CtxSize",
    "--hot-vram-tokens", "$HotVramTokens",
    "--max-tokens", "$MaxTokens",
    "--mtp-draft", "$MtpDraft",
    "--port", "$Port"
)
if ($AllowIgpuFallback) {
    $ArgsList += "--allow-igpu-fallback"
}

Write-Host "[3/3] Launching OpenAI-compatible Oath 1.o server on http://127.0.0.1:$Port ..." -ForegroundColor Cyan
& $ExePath @ArgsList
exit $LASTEXITCODE
