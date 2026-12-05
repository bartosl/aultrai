# Builds the Windows x86_64 portable package: one static-runtime aultrai.exe
# (+ optional docs zip). The engine embeds shaders and the web UI; models are
# never bundled. Version comes from project(aultrai VERSION ...) in CMakeLists.
[CmdletBinding()]
param(
    [ValidateSet("legacy", "cmake")]
    [string]$BuildMethod = "legacy",
    [string]$BuildDir = "build/windows-msvc",
    [string]$Configuration = "Release",
    [string]$OutputDir = "dist",
    [string]$ExePath = "",
    [switch]$SkipBuild,
    [switch]$NoVCRuntime,   # kept for compatibility; static build never bundles DLLs
    [switch]$Smoke
)

$ErrorActionPreference = "Stop"
$PackageName = "aultrai-windows-x86_64"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not [System.IO.Path]::IsPathRooted($OutputDir)) {
    $OutputDir = Join-Path $RepoRoot $OutputDir
}
$OutputDir = [System.IO.Path]::GetFullPath($OutputDir)

function Get-AultraiVersion {
    $cmake = Get-Content -Raw -LiteralPath (Join-Path $RepoRoot "CMakeLists.txt")
    $m = [regex]::Match($cmake, 'project\s*\(\s*aultrai\s+VERSION\s+([0-9]+\.[0-9]+\.[0-9]+)')
    if (-not $m.Success) {
        throw "Cannot parse project(aultrai VERSION ...) from CMakeLists.txt"
    }
    return $m.Groups[1].Value
}

function Copy-PackageItem {
    param([string]$Source, [string]$Destination)
    if (-not (Test-Path -LiteralPath $Source)) {
        throw "Missing packaging input: $Source"
    }
    $parent = Split-Path -Parent $Destination
    if ($parent -and -not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }
    Copy-Item -LiteralPath $Source -Destination $Destination -Force
}

function Invoke-LegacyBuild {
    Write-Host "[pkg] building with build.bat"
    Push-Location $RepoRoot
    try {
        & cmd.exe /c build.bat 2>&1 | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "build.bat failed with exit code $LASTEXITCODE" }
    } finally {
        Pop-Location
    }
    $exe = Join-Path $RepoRoot "aultrai.exe"
    if (-not (Test-Path -LiteralPath $exe)) { throw "build.bat did not produce $exe" }
    return $exe
}

function Invoke-CMakeBuild {
    Write-Host "[pkg] building with CMake preset windows-msvc"
    Push-Location $RepoRoot
    try {
        & cmake --preset windows-msvc 2>&1 | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "cmake configure failed with exit code $LASTEXITCODE" }
        & cmake --build --preset windows-msvc --target aultrai 2>&1 | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "cmake build failed with exit code $LASTEXITCODE" }
    } finally {
        Pop-Location
    }
    $exe = Join-Path $RepoRoot (Join-Path $BuildDir (Join-Path $Configuration "aultrai.exe"))
    if (-not (Test-Path -LiteralPath $exe)) { throw "CMake did not produce $exe" }
    return $exe
}

$version = Get-AultraiVersion
Write-Host "[pkg] Aultrai Engine $version, output: $OutputDir"

# ---------------------------------------------------------------- binary
if ($ExePath) {
    $exe = (Resolve-Path -LiteralPath $ExePath).Path
} elseif ($SkipBuild) {
    $candidates = @(
        (Join-Path $RepoRoot "aultrai.exe"),
        (Join-Path $RepoRoot (Join-Path $BuildDir (Join-Path $Configuration "aultrai.exe")))
    )
    $exe = $candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if (-not $exe) { throw "-SkipBuild: no aultrai.exe found; build it or pass -ExePath" }
} elseif ($BuildMethod -eq "cmake") {
    $exe = Invoke-CMakeBuild
} else {
    $exe = Invoke-LegacyBuild
}
$exe = [System.IO.Path]::GetFullPath($exe)
Write-Host "[pkg] using $exe"

# ---------------------------------------------------------------- stage
$stageRoot = Join-Path $OutputDir "stage"
if (Test-Path -LiteralPath $stageRoot) {
    Remove-Item -LiteralPath $stageRoot -Recurse -Force
}
$stage = Join-Path $stageRoot $PackageName
New-Item -ItemType Directory -Force -Path $stage | Out-Null

Copy-PackageItem $exe (Join-Path $stage "aultrai.exe")

foreach ($name in @("LICENSE", "PERFORMANCE.md", "THIRD_PARTY.md", "DISCLAIMER.md")) {
    Copy-PackageItem (Join-Path $RepoRoot $name) (Join-Path $stage $name)
}

# Portable quick start becomes README.md; the dev README stays as a reference.
Copy-PackageItem (Join-Path $RepoRoot "packaging\windows\README-PORTABLE.md") `
    (Join-Path $stage "README.md")
Copy-PackageItem (Join-Path $RepoRoot "README.md") (Join-Path $stage "README-ENGINE.md")
Copy-PackageItem (Join-Path $RepoRoot "banner.svg") (Join-Path $stage "banner.svg")

# Web UI and SPIR-V shaders are embedded in aultrai.exe (PKG-004). No web/
# directory and no internal docs are shipped.


# models/ is a placeholder directory only: never ship weights.
$modelsOut = Join-Path $stage "models"
New-Item -ItemType Directory -Force -Path $modelsOut | Out-Null
Copy-PackageItem (Join-Path $RepoRoot "models\README.md") (Join-Path $modelsOut "README.md")

# ---------------------------------------------------------------- notes/version
$date = Get-Date -Format "yyyy-MM-dd"
$notesTemplate = Get-Content -Raw -LiteralPath (Join-Path $RepoRoot "packaging\windows\RELEASE_NOTES.md")
$notes = $notesTemplate.Replace("@VERSION@", $version).Replace("@DATE@", $date)
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText((Join-Path $stage "RELEASE_NOTES.md"), $notes.TrimEnd() + "`n", $utf8NoBom)
[System.IO.File]::WriteAllText((Join-Path $stage "VERSION.txt"), "$version`n", $utf8NoBom)

# ---------------------------------------------------------------- static runtime
# /MT: never bundle msvcp140.dll/vcruntime140.dll (or libcurl) next to the exe.
$dlls = Get-ChildItem -LiteralPath $stage -Recurse -File -Filter *.dll
if ($dlls) {
    throw ("DLLs must not be bundled in the single-file package: " + (($dlls | ForEach-Object { $_.Name }) -join ", "))
}
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText((Join-Path $stage "STATIC_RUNTIME.txt"),
    "aultrai.exe is built with the static MSVC runtime (/MT).`n" +
    "No msvcp140.dll or vcruntime140.dll is bundled.`n" +
    "Requirement: a Vulkan 1.3+ loader/driver on the system (vulkan-1.dll).`n" +
    "Models are separate GGUF files and are never included.`n", $utf8NoBom)

# ---------------------------------------------------------------- safety check
$forbidden = Get-ChildItem -LiteralPath $stage -Recurse -File | Where-Object {
    $_.Extension -in @(".gguf", ".jns", ".aultrai", ".safetensors", ".onnx")
}
if ($forbidden) {
    throw ("Model/weight files leaked into the package: " + (($forbidden | ForEach-Object { $_.FullName }) -join ", "))
}

# ---------------------------------------------------------------- zip + sha256
if (-not (Test-Path -LiteralPath $OutputDir)) {
    New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
}
$zip = Join-Path $OutputDir "$PackageName.zip"
if (Test-Path -LiteralPath $zip) { Remove-Item -LiteralPath $zip -Force }
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory(
    $stage, $zip, [System.IO.Compression.CompressionLevel]::Optimal, $true)

$hash = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant()
$sumFile = "$zip.sha256"
[System.IO.File]::WriteAllText($sumFile, "$hash  $PackageName.zip`n", $utf8NoBom)

# The primary deliverable is the single executable; the zip is optional docs.
$singleExe = Join-Path $OutputDir "aultrai.exe"
Copy-Item -LiteralPath (Join-Path $stage "aultrai.exe") -Destination $singleExe -Force
$exeHash = (Get-FileHash -LiteralPath $singleExe -Algorithm SHA256).Hash.ToLowerInvariant()
$exeSumFile = "$singleExe.sha256"
[System.IO.File]::WriteAllText($exeSumFile, "$exeHash  aultrai.exe`n", $utf8NoBom)

# Refuse to publish a dynamic-CRT/libcurl build by accident (dumpbin optional).
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path -LiteralPath $vswhere) {
    $install = (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath) | Select-Object -First 1
    if ($install) {
        $dumpbin = Get-ChildItem -LiteralPath (Join-Path $install "VC\Tools\MSVC") -Recurse -Filter dumpbin.exe -File -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -like "*Hostx64\x64\dumpbin.exe" } |
            Sort-Object FullName -Descending | Select-Object -First 1
        if ($dumpbin) {
            $deps = (& $dumpbin.FullName /nologo /dependents $singleExe 2>&1 | Out-String)
            if ($deps -match 'msvcp140|vcruntime140|libcurl') {
                throw "aultrai.exe still depends on a forbidden DLL:`n$deps"
            }
            Write-Host "[pkg] dumpbin: no msvcp140/vcruntime140/libcurl dependency"
        }
    }
}

# ---------------------------------------------------------------- optional smoke
if ($Smoke) {
    $stagedExe = Join-Path $stage "aultrai.exe"
    Write-Host "[pkg] smoke: --help"
    & $stagedExe --help | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "--help failed with exit code $LASTEXITCODE" }
    Write-Host "[pkg] smoke: --list-models"
    & $stagedExe --list-models | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "--list-models failed with exit code $LASTEXITCODE" }
}

$sizeMb = [math]::Round((Get-Item -LiteralPath $zip).Length / 1MB, 2)
Write-Host ""
Write-Host "[pkg] version : $version"
Write-Host "[pkg] exe     : $singleExe"
Write-Host "[pkg] exe sha : $exeHash"
Write-Host "[pkg] exe sum : $exeSumFile"
Write-Host "[pkg] zip     : $zip ($sizeMb MB)"
Write-Host "[pkg] sha256  : $hash"
Write-Host "[pkg] checksum: $sumFile"
Write-Host "[pkg] models  : none (models/README.md only)"
Write-Host "[pkg] OK"
