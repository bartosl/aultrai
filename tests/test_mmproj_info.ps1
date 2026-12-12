# Check --mmproj-info: opens a projector GGUF without a tokenizer and reproduces
# the format analysis (26 KVs, 334 tensors, clip/qwen3vl_merger).
# Usage: pwsh tests\test_mmproj_info.ps1 [-Mmproj <mmproj.gguf>]
param(
    [string]$Mmproj = 'C:\aultrai-engine\llm\mmproj-Qwen4-35B-A3B-BF16.gguf'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $root 'aultrai.exe'
if (-not (Test-Path $exe)) { Write-Host 'MMPROJ-INFO: FAIL (aultrai.exe missing; run build.bat)' -ForegroundColor Red; exit 1 }
if (-not (Test-Path $Mmproj)) { Write-Host "MMPROJ-INFO: SKIP (mmproj not found: $Mmproj)"; exit 2 }

$out = & $exe --mmproj-info $Mmproj 2>&1
$code = $LASTEXITCODE
$text = ($out | Out-String) -replace "`r", ""
$fail = 0
function Check([string]$name, [string]$pattern) {
    if ($text -match $pattern) { Write-Host "[ OK ] $name" }
    else { Write-Host "[FAIL] $name (missing: $pattern)" -ForegroundColor Red; $script:fail = 1 }
}
Check 'arch'     '(?m)^arch\s+: clip$'
Check 'type'     '(?m)^type\s+: mmproj$'
Check 'kv count' '(?m)^kvs\s+: 26$'
Check 'tensor count' '(?m)^tensors\s+: 334$'
Check 'projector' 'qwen3vl_merger'
Check 'patch embed sum' '(?m)^T v\.patch_embd\.weight\.1\s+F32'
Check 'merger mm.2' '(?m)^T mm\.2\.weight\s+BF16\s+\[4608,2048\]'
if ($code -ne 0) { Write-Host "MMPROJ-INFO: FAIL (exit $code)" -ForegroundColor Red; $fail = 1 }
if ($fail) { Write-Host 'MMPROJ-INFO: FAIL' -ForegroundColor Red; exit 1 }
Write-Host 'MMPROJ-INFO: PASS' -ForegroundColor Green
exit 0
