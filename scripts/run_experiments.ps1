<#
.SYNOPSIS
Ejecuta una matriz inteligente de restauraciones EC-QMMF y anexa tiempos a un CSV.
#>
param(
    [string[]]$ImagesDir = @(),
    [string]$OutputDir = "",
    [string]$Executable = "",
    [string]$Lambdas = "0.5,1.0,2.0",
    [string]$Epsilons = "0.01,0.001,0.0001",
    [string]$Iterations = "20,40,80",
    [ValidateSet(4, 8)]
    [int]$Neighborhood = 4,
    [string]$Algorithms = "jacobi,gauss-seidel,red-black",
    [string]$OmpThreads = "auto",
    [string]$CudaBlocks = "8x8,16x16,32x8",
    [int]$Repeats = 1,
    [switch]$Recursive,
    [switch]$NoRecursive,
    [switch]$OverwriteCsv,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$SupportedExtensions = @(".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".pgm", ".ppm")

if ($Repeats -le 0) {
    throw "--Repeats debe ser positivo."
}

$UsingDefaultRoot = ($ImagesDir.Count -eq 0)
if ($UsingDefaultRoot) {
    $InputRoots = @((Join-Path $RepoRoot "images"))
} else {
    $InputRoots = $ImagesDir | ForEach-Object { (Resolve-Path $_).Path }
}

foreach ($r in $InputRoots) {
    if (-not (Test-Path $r -PathType Container)) {
        throw "No existe el directorio de imágenes: $r"
    }
}

if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    $OutputRoot = Join-Path $RepoRoot "images\.ecqmmf_runs"
} else {
    $OutputRoot = $OutputDir
}

$ScanRecursive = $Recursive.IsPresent -or ($UsingDefaultRoot -and -not $NoRecursive.IsPresent)

function Discover-Executable([string]$Explicit) {
    $candidates = @()
    if (-not [string]::IsNullOrWhiteSpace($Explicit)) {
        $candidates += $Explicit
    }
    $candidates += (Join-Path $RepoRoot "x64\Release\EC Quadratic Markov Measure.exe")
    $candidates += (Join-Path $RepoRoot "x64\Debug\EC Quadratic Markov Measure.exe")
    foreach ($c in $candidates) {
        if (Test-Path $c -PathType Leaf) {
            return (Resolve-Path $c).Path
        }
    }
    throw "No se encontró EC Quadratic Markov Measure.exe. Compila Release/Debug en VS o usa -Executable RUTA."
}

function Get-Capabilities([string]$ExePath) {
    $out = & $ExePath --list-capabilities 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "No se pudieron consultar capacidades: $out"
    }
    $map = @{}
    foreach ($line in $out) {
        if ($line -match "^([^:]+):(.*)$") {
            $map[$Matches[1].Trim()] = $Matches[2].Trim()
        }
    }
    return $map
}

function Get-SmartCpuThreads([int]$Logical) {
    $res = @(1)
    $v = 2
    while ($v -lt $Logical) {
        $res += $v
        $v *= 2
    }
    $res += [Math]::Max(1, $Logical)
    return ($res | Sort-Object -Unique)
}

function Parse-Blocks([string]$Text, [int]$MaxThreads) {
    $blocks = @()
    foreach ($item in $Text.Split(",")) {
        $parts = $item.Trim().ToLower().Split("x")
        if ($parts.Count -ne 2) { throw "Bloque CUDA inválido: $item" }
        $bx = [int]$parts[0]
        $by = [int]$parts[1]
        if ($bx -le 0 -or $by -le 0) { throw "Bloque CUDA inválido: $item" }
        if ($MaxThreads -gt 0 -and ($bx * $by) -gt $MaxThreads) {
            Write-Host "Omitiendo bloque ${bx}x${by}: supera $MaxThreads hilos por bloque." -ForegroundColor Yellow
            continue
        }
        $blocks += ,@($bx, $by)
    }
    if ($blocks.Count -eq 0) { throw "Ningún bloque CUDA es válido para la GPU." }
    return $blocks
}

function Choose-Baseline($Values, $Preferred) {
    if ($Values -contains $Preferred) { return $Preferred }
    return $Values[[int][Math]::Floor($Values.Count / 2)]
}

function Slug-Number([double]$Val) {
    return ($Val.ToString("G", [System.Globalization.CultureInfo]::InvariantCulture)).Replace("-", "m").Replace(".", "p")
}

function Map-Optimizer([string]$Alg, [string]$BackendName) {
    switch ("$Alg|$BackendName") {
        "jacobi|cpu"       { return "jacobi-seq" }
        "jacobi|openmp"    { return "jacobi-omp" }
        "jacobi|cuda"      { return "jacobi-cuda" }
        "gauss-seidel|cpu" { return "gauss-seidel-seq" }
        "red-black|openmp" { return "gauss-seidel-omp" }
        "red-black|cuda"   { return "gauss-seidel-rb-cuda" }
        default            { throw "Combinación no soportada: $Alg / $BackendName" }
    }
}

function Append-RunnerLog([string]$Path, [string]$Message) {
    $ts = [DateTime]::UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ")
    Add-Content -Path $Path -Value "$ts [RUNNER] $Message" -Encoding UTF8
}

$ExePath = Discover-Executable $Executable
$Caps = Get-Capabilities $ExePath

$LambdaList = $Lambdas.Split(",") | ForEach-Object { [double]$_.Trim() }
$EpsilonList = $Epsilons.Split(",") | ForEach-Object { [double]$_.Trim() }
$IterList = $Iterations.Split(",") | ForEach-Object { [int]$_.Trim() }
$AlgList = $Algorithms.Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" }

$LogicalCores = [Math]::Max(1, [Environment]::ProcessorCount)
if ($OmpThreads -eq "auto") {
    $OmpThreadList = Get-SmartCpuThreads $LogicalCores
} else {
    $OmpThreadList = $OmpThreads.Split(",") | ForEach-Object { [int]$_.Trim() } | Where-Object { $_ -gt 0 -and $_ -le $LogicalCores } | Sort-Object -Unique
}

$HaveOpenMP = ($Caps["OpenMP"] -in @("yes", "si", "sí"))
$HaveCUDA = ($Caps["CUDA"] -in @("yes", "si", "sí"))
$CudaMax = if ($Caps.ContainsKey("CUDA max threads/block")) { [int]$Caps["CUDA max threads/block"] } else { 0 }
$CudaBlockList = if ($HaveCUDA) { Parse-Blocks $CudaBlocks $CudaMax } else { @(,@(16, 16)) }

$BaseLambda = Choose-Baseline $LambdaList 1.0
$BaseEpsilon = Choose-Baseline $EpsilonList 1e-4
$BaseIter = Choose-Baseline $IterList 40
$MaxIterVal = ($IterList | Measure-Object -Maximum).Maximum

$ParamMap = @{}
foreach ($l in $LambdaList) {
    $k = "0|$l|$BaseIter|$BaseEpsilon"
    $ParamMap[$k] = @{ Smoothing = $l; Iterations = $BaseIter; Epsilon = $BaseEpsilon; Convergence = $false }
}
foreach ($it in $IterList) {
    $k = "0|$BaseLambda|$it|$BaseEpsilon"
    $ParamMap[$k] = @{ Smoothing = $BaseLambda; Iterations = $it; Epsilon = $BaseEpsilon; Convergence = $false }
}
foreach ($ep in $EpsilonList) {
    $k = "1|$BaseLambda|$MaxIterVal|$ep"
    $ParamMap[$k] = @{ Smoothing = $BaseLambda; Iterations = $MaxIterVal; Epsilon = $ep; Convergence = $true }
}
$Baseline = @{ Smoothing = $BaseLambda; Iterations = $BaseIter; Epsilon = $BaseEpsilon; Convergence = $false }

$ExpMap = @{}
function Add-Exp($Alg, $BName, $Threads, $BX, $BY, $P) {
    $key = "$Alg|$BName|$Threads|$BX|$BY|$($P.Convergence)|$($P.Smoothing)|$($P.Iterations)|$($P.Epsilon)"
    if (-not $ExpMap.ContainsKey($key)) {
        $ExpMap[$key] = @{
            Algorithm = $Alg
            Backend   = @{ Name = $BName; Threads = $Threads; BlockX = $BX; BlockY = $BY }
            Params    = $P
        }
    }
}

foreach ($alg in $AlgList) {
    $bName = "cpu"; $bThreads = 1; $bX = 16; $bY = 16
    if ($alg -ne "gauss-seidel") {
        if ($HaveCUDA) {
            $bName = "cuda"
            $bX = $CudaBlockList[0][0]; $bY = $CudaBlockList[0][1]
        } elseif ($HaveOpenMP) {
            $bName = "openmp"
            $bThreads = ($OmpThreadList | Measure-Object -Maximum).Maximum
        }
    }
    foreach ($p in $ParamMap.Values) {
        Add-Exp $alg $bName $bThreads $bX $bY $p
    }
}

foreach ($alg in $AlgList) {
    if ($alg -eq "red-black") { continue }
    Add-Exp $alg "cpu" 1 16 16 $Baseline
}
if ($HaveOpenMP) {
    foreach ($alg in $AlgList) {
        if ($alg -eq "gauss-seidel") { continue }
        foreach ($t in $OmpThreadList) {
            Add-Exp $alg "openmp" $t 16 16 $Baseline
        }
    }
}
if ($HaveCUDA) {
    foreach ($alg in $AlgList) {
        if ($alg -eq "gauss-seidel") { continue }
        foreach ($blk in $CudaBlockList) {
            Add-Exp $alg "cuda" 1 $blk[0] $blk[1] $Baseline
        }
    }
}

$Experiments = $ExpMap.Values | Sort-Object { $_.Algorithm }, { $_.Backend.Name }, { $_.Backend.Threads }, { $_.Backend.BlockX }, { $_.Backend.BlockY }

$Images = @()
foreach ($root in $InputRoots) {
    $found = if ($ScanRecursive) {
        Get-ChildItem -Path $root -Recurse -File
    } else {
        Get-ChildItem -Path $root -File
    }
    foreach ($f in $found) {
        if ($SupportedExtensions -contains $f.Extension.ToLower() -and -not $f.FullName.StartsWith($OutputRoot)) {
            $Images += @{ Root = $root; File = $f }
        }
    }
}

if ($Images.Count -eq 0) {
    Write-Error "No se encontraron imágenes compatibles."
    exit 2
}

$Total = $Images.Count * $Experiments.Count * $Repeats
Write-Host "Ejecutable: $ExePath"
Write-Host "Imágenes: $($Images.Count)"
Write-Host "OpenMP utilizable: $(if ($HaveOpenMP) { 'sí' } else { 'no' })"
Write-Host "CUDA utilizable: $(if ($HaveCUDA) { 'sí' } else { 'no' })"
Write-Host "Vecindad: $Neighborhood"
Write-Host "Configuraciones: $($Experiments.Count)"
Write-Host "Ejecuciones planeadas: $Total"

$RunId = [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssZ") + "-$PID"
$RunDir = Join-Path $OutputRoot "images\$RunId"
$CsvPath = Join-Path $OutputRoot "timings.csv"
$LogPath = Join-Path $OutputRoot "experiments.log"

if ($DryRun) {
    Write-Host "CSV: $CsvPath"
    Write-Host "Log: $LogPath"
    Write-Host "Imágenes de salida: $RunDir"
    exit 0
}

New-Item -ItemType Directory -Force -Path $RunDir | Out-Null
Append-RunnerLog $LogPath "Inicio $RunId; $Total ejecuciones planeadas"

$Failures = 0
$Completed = 0
$First = $true

for ($r = 0; $r -lt $Repeats; $r++) {
    foreach ($exp in $Experiments) {
        $p = $exp.Params
        $b = $exp.Backend
        $bLabel = $b.Name
        if ($b.Name -eq "openmp") { $bLabel += "-t$($b.Threads)" }
        elseif ($b.Name -eq "cuda") { $bLabel += "-b$($b.BlockX)x$($b.BlockY)" }
        $expId = "$($exp.Algorithm)__${bLabel}__l$(Slug-Number $p.Smoothing)__n$($p.Iterations)__e$(Slug-Number $p.Epsilon)__conv$([int]$p.Convergence)"
        $label = "${expId}__r${r}"
        $optName = Map-Optimizer $exp.Algorithm $b.Name

        foreach ($img in $Images) {
            $outFile = Join-Path $RunDir "$($img.File.BaseName)__${label}$($img.File.Extension)"
            $cmdArgs = @(
                "--problem", "ec-quadratic-markov",
                "--optimizer", $optName,
                "--input", $img.File.FullName,
                "--output", $outFile,
                "--lambda", "$($p.Smoothing)",
                "--neighborhood", "$Neighborhood",
                "--max-iter", "$($p.Iterations)",
                "--tol", "$($p.Epsilon)",
                "--threads", "$($b.Threads)",
                "--csv", $CsvPath,
                "--log", $LogPath,
                "--run-id", $RunId,
                "--experiment-id", $expId,
                "--repeat-index", "$r",
                "--no-display"
            )
            $cmdArgs += if ($p.Convergence) { "--stop-when-converged" } else { "--fixed-iterations" }
            if ($b.Name -eq "cuda") {
                $cmdArgs += @("--cuda-block-x", "$($b.BlockX)", "--cuda-block-y", "$($b.BlockY)")
            }
            if ($First -and $OverwriteCsv) {
                $cmdArgs += "--overwrite-csv"
            }
            $First = $false

            & $ExePath @cmdArgs | Out-Null
            $Completed++
            if ($LASTEXITCODE -ne 0) {
                $Failures++
                Append-RunnerLog $LogPath "Fallo ($LASTEXITCODE) $($img.File.FullName) / $label"
            }
            if ($Completed % 10 -eq 0 -or $Completed -eq $Total) {
                Write-Host "Progreso: $Completed/$Total; fallos: $Failures"
            }
        }
    }
}

Append-RunnerLog $LogPath "Fin $RunId; completadas=$Completed; fallos=$Failures"
Write-Host "CSV: $CsvPath"
Write-Host "Log: $LogPath"
Write-Host "Salidas: $RunDir"
if ($Failures -gt 0) { exit 1 } else { exit 0 }
