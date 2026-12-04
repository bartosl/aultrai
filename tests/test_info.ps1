# INK-003: check the --info display for Inkling-2 and regression-check another arch.
# Usage: pwsh tests\test_info.ps1 [-Model <inkling.gguf>] [-OtherModel <other.gguf>]
param(
    [string]$Model = 'C:\RSI\llm\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf',
    [string]$OtherModel = 'C:\RSI\llm\Qwen.Qwen4-35B-A3B.f16.gguf.Q3_K_M.gguf'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $root 'aultrai.exe'
if (-not (Test-Path $exe)) { Write-Host 'INFO-TEST: FAIL (aultrai.exe missing; run build.bat)' -ForegroundColor Red; exit 1 }
if (-not (Test-Path $Model)) { Write-Host "INFO-TEST: SKIP (model not found: $Model)"; exit 2 }

$out = & $exe --info --model $Model 2>&1
$code = $LASTEXITCODE
$text = ($out | Out-String) -replace "`r", ""
$fail = 0

function Check([string]$name, [string]$pattern) {
    if ($text -match $pattern) {
        Write-Host "[ OK ] $name"
    } else {
        Write-Host "[FAIL] $name (missing: $pattern)" -ForegroundColor Red
        $script:fail = 1
    }
}

Check 'arch'      '(?m)^arch\s+: inkling2_loop$'
Check 'layers'    '(?m)^layers\s+: 24 \(24 attention'
Check 'heads'     '(?m)^heads\s+: 24 / kv 8$'
Check 'experts'   '(?m)^moe\s+: 128 experts top-8$'
Check 'SWA'       '(?m)^SWA\s+: 20 / full 4$'
Check 'loop'      '(?m)^loop\s+: 6\.\.18 x3$'
Check 'relative'  '(?m)^relative\s+: 16 / 1024$'
Check 'vocab'     '(?m)^vocab\s+: 200058 \(padded 201024\)$'
Check 'shortconv' '(?m)^shortconv\s+: l_cache 4$'
Check 'no-rope'   '(?m)^rope\s+: none'
if ($text -match '\[not supported by the engine\]') {
    Write-Host '[FAIL] unsupported marker is present' -ForegroundColor Red
    $fail = 1
}
if ($code -ne 0) {
    Write-Host "INFO-TEST: FAIL (aultrai.exe --info exited $code)" -ForegroundColor Red
    $fail = 1
}

if ($OtherModel -and (Test-Path $OtherModel)) {
    $other = & $exe --info --model $OtherModel 2>&1
    if ($LASTEXITCODE -ne 0) { Write-Host "[FAIL] other model --info exited $LASTEXITCODE" -ForegroundColor Red; $fail = 1 }
    elseif (($other | Out-String) -match 'inkling2_loop') {
        Write-Host '[FAIL] other model output mentions inkling2_loop' -ForegroundColor Red
        $fail = 1
    } else {
        Write-Host '[ OK ] other architecture unchanged (no inkling lines)'
    }
} else {
    Write-Host '[SKIP] other model not available; regression check skipped'
}

if ($fail) { Write-Host 'INFO-TEST: FAIL' -ForegroundColor Red; exit 1 }
Write-Host 'INFO-TEST: PASS' -ForegroundColor Green
exit 0
