# Check the host mmproj loader: config, F16 weight element count, F32 side table.
# Usage: pwsh tests\test_mmproj_load.ps1 [-Mmproj <mmproj.gguf>]
param(
    [string]$Mmproj = 'C:\aultrai-engine\llm\mmproj-Qwen4-35B-A3B-BF16.gguf'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $root 'aultrai.exe'
if (-not (Test-Path $exe)) { Write-Host 'MMPROJ-LOAD: FAIL (aultrai.exe missing; run build.bat)' -ForegroundColor Red; exit 1 }
if (-not (Test-Path $Mmproj)) { Write-Host "MMPROJ-LOAD: SKIP (mmproj not found: $Mmproj)"; exit 2 }

$out = & $exe --mmproj-load-test $Mmproj 2>&1
$code = $LASTEXITCODE
$text = ($out | Out-String) -replace "`r", ""
$fail = 0
function Check([string]$name, [string]$pattern) {
    if ($text -match $pattern) { Write-Host "[ OK ] $name" }
    else { Write-Host "[FAIL] $name (missing: $pattern)" -ForegroundColor Red; $script:fail = 1 }
}
Check 'geometry' '(?m)^vision-load-test: OK$'
Check 'tokens'   '768px patch16 hidden1152 27 blocks -> 576 tokens/image'
Check 'f16 size' 'f16 weights: 442626048 elements \(844\.2 MB\)'
Check 'f32 side' 'f32 side:\s+3060500 floats \(11\.67 MB\)'
Check 'merger'   'mm\.0 411955200 mm\.2 433188864'
if ($code -ne 0) { Write-Host "MMPROJ-LOAD: FAIL (exit $code)" -ForegroundColor Red; $fail = 1 }
if ($fail) { Write-Host 'MMPROJ-LOAD: FAIL' -ForegroundColor Red; exit 1 }
Write-Host 'MMPROJ-LOAD: PASS' -ForegroundColor Green
exit 0
