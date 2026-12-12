# MiniCPM5-2B dense: check --info on the `llama` GGUF (minicpm5 tokenizer pre).
# Usage: pwsh tests\test_minicpm5_dense_info.ps1 [-Model <MiniCPM5-2B-Q4_K_M.gguf>]
param(
    [string]$Model = 'llm\MiniCPM5-2B-Q4_K_M.gguf'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $root 'aultrai.exe'
if (-not (Test-Path $exe)) { Write-Host 'INFO-TEST: FAIL (aultrai.exe missing; run build.bat)' -ForegroundColor Red; exit 1 }
if (-not [System.IO.Path]::IsPathRooted($Model)) { $Model = Join-Path $root $Model }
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

Check 'arch'      '(?m)^arch\s+: llama$'
Check 'tensors'   '(?m)^tensors\s+: 381$'
Check 'layers'    '(?m)^layers\s+: 42 \(42 attention, 0 ssm, 0 conv, 0 moe\)$'
Check 'hidden'    '(?m)^hidden\s+: 2048$'
Check 'ffn'       '(?m)^ffn\s+: 6144$'
Check 'heads'     '(?m)^heads\s+: 16 / kv 2$'
Check 'head_dim'  '(?m)^head_dim\s+: 128 \(rope 128\)$'
Check 'rope'      '(?m)^rope theta\s+: 5000000\.0$'
Check 'vocab'     '(?m)^vocab\s+: 130560$'
Check 'im_end'    '(?m)^im_start/end: 130072 / 130073$'
if ($text -match '\[not supported by the engine\]') {
    Write-Host '[FAIL] unsupported marker is present (llama+minicpm5 gate)' -ForegroundColor Red
    $fail = 1
}
if ($code -ne 0) {
    Write-Host "INFO-TEST: FAIL (aultrai.exe --info exited $code)" -ForegroundColor Red
    $fail = 1
}

if ($fail) { Write-Host 'INFO-TEST: FAIL' -ForegroundColor Red; exit 1 }
Write-Host 'INFO-TEST: PASS' -ForegroundColor Green
exit 0
