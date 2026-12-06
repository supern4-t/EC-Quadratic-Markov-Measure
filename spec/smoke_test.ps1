# Smoke Test for Optimizer Framework V1
# Build Release|x64 in Visual Studio before running this script.

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$ExePath = Join-Path $RepoRoot "x64\Release\EC Quadratic Markov Measure.exe"

if (-not (Test-Path $ExePath)) {
    Write-Host "ERROR: Executable not found at $ExePath" -ForegroundColor Red
    Write-Host "Please build Release|x64 in Visual Studio first." -ForegroundColor Yellow
    exit 1
}

$Failures = 0

function Run-Check {
    param(
        [string]$Name,
        [string[]]$Arguments,
        [int]$ExpectedExitCode = 0,
        [string]$StdinInput = $null
    )

    Write-Host "=== $Name ===" -ForegroundColor Cyan
    if ($null -ne $StdinInput) {
        $StdinInput | & $ExePath @Arguments
    } else {
        & $ExePath @Arguments
    }
    $ActualCode = $LASTEXITCODE
    if ($ActualCode -ne $ExpectedExitCode) {
        Write-Host "FAIL: Expected exit code $ExpectedExitCode, got $ActualCode" -ForegroundColor Red
        $script:Failures++
    } else {
        Write-Host "PASS (exit $ActualCode)" -ForegroundColor Green
    }
    Write-Host ""
}

# 1. Help check
Run-Check -Name "CLI --help" -Arguments @("--help") -ExpectedExitCode 0

# 2. All 6 optimizers on laplace
$LaplaceInput = "200 50 200 50 200 50 200 50 true"
$Optimizers = @(
    "gauss-seidel-seq",
    "jacobi-seq",
    "gauss-seidel-rb-cuda",
    "jacobi-cuda",
    "gauss-seidel-omp",
    "jacobi-omp"
)

foreach ($opt in $Optimizers) {
    Run-Check -Name "Laplace + $opt (500 iters)" `
        -Arguments @("--problem", "laplace", "--optimizer", $opt, "--max-iter", "500", "--no-display") `
        -ExpectedExitCode 0 `
        -StdinInput $LaplaceInput
}

# 3. ECQuadraticMarkov with CPU optimizers (generate a 64x64 noisy PGM image)
$TestImgPath = Join-Path $env:TEMP "ec_test_noisy.pgm"
$W = 64
$H = 64
$rng = New-Object System.Random(42)
$pgmLines = New-Object System.Collections.Generic.List[string]
$pgmLines.Add("P2")
$pgmLines.Add("$W $H")
$pgmLines.Add("255")
for ($y = 0; $y -lt $H; $y++) {
    $rowVals = for ($x = 0; $x -lt $W; $x++) {
        $base = if (($x -ge 16 -and $x -lt 48) -and ($y -ge 16 -and $y -lt 48)) { 200 } else { 50 }
        $noise = $rng.Next(-30, 31)
        [Math]::Max(0, [Math]::Min(255, $base + $noise))
    }
    $pgmLines.Add(($rowVals -join " "))
}
[System.IO.File]::WriteAllLines($TestImgPath, $pgmLines)

$CpuOptimizers = @(
    "gauss-seidel-seq",
    "jacobi-seq",
    "gauss-seidel-omp",
    "jacobi-omp"
)
$EcInput4 = "$TestImgPath`n1.0 4"
foreach ($opt in $CpuOptimizers) {
    Run-Check -Name "ECQuadraticMarkov (4-vecindad) + $opt (100 iters)" `
        -Arguments @("--problem", "ec-quadratic-markov", "--optimizer", $opt, "--max-iter", "100", "--no-display") `
        -ExpectedExitCode 0 `
        -StdinInput $EcInput4
}

$EcInput8 = "$TestImgPath`n1.0 8"
Run-Check -Name "ECQuadraticMarkov (8-vecindad) + gauss-seidel-seq (100 iters)" `
    -Arguments @("--problem", "ec-quadratic-markov", "--optimizer", "gauss-seidel-seq", "--max-iter", "100", "--no-display") `
    -ExpectedExitCode 0 `
    -StdinInput $EcInput8

Remove-Item $TestImgPath -Force -ErrorAction SilentlyContinue

# 4. Unknown optimizer error path
Run-Check -Name "Unknown optimizer error" `
    -Arguments @("--problem", "laplace", "--optimizer", "unknown-strategy") `
    -ExpectedExitCode 1

if ($Failures -gt 0) {
    Write-Host "SMOKE TEST FAILED: $Failures failure(s)." -ForegroundColor Red
    exit 1
}

Write-Host "ALL SMOKE TESTS PASSED!" -ForegroundColor Green
exit 0
