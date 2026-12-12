# Qwen4 image placeholder rendering: --chat-image must emit vision_start(248053),
# image_pad(248056), vision_end(248054) in request order.
# Usage: pwsh tests\test_vision_prompt.ps1 [-Model <qwen4.gguf>] [-Ple <engram.gguf>]
param(
    [string]$Model = 'C:\aultrai-engine\llm\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf',
    [string]$Ple = 'C:\aultrai-engine\llm\Qwen4-35B-A3B-engram-IQ4_NL.gguf'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $root 'aultrai.exe'
if (-not (Test-Path $exe)) { Write-Host 'VISION-PROMPT: FAIL (aultrai.exe missing)' -ForegroundColor Red; exit 1 }
if (-not (Test-Path $Model)) { Write-Host "VISION-PROMPT: SKIP (model not found: $Model)"; exit 2 }
$args = @('--chat-image', 'describe', '--model', $Model)
if (Test-Path $Ple) { $args += @('--ple', $Ple) }
$out = & $exe @args 2>&1
$code = $LASTEXITCODE
$text = ($out | Out-String) -replace "`r", ""
$fail = 0
function Check([string]$name, [string]$pattern) {
    if ($text -match $pattern) { Write-Host "[ OK ] $name" }
    else { Write-Host "[FAIL] $name (missing: $pattern)" -ForegroundColor Red; $script:fail = 1 }
}
Check 'markers' '<\|vision_start\|><\|image_pad\|><\|vision_end\|>'
Check 'ids'     '248053 248056 248054'
Check 'order'   '(?s)describe<\|vision_start\|><\|image_pad\|><\|vision_end\|><\|im_end\|>'
if ($code -ne 0) { Write-Host "VISION-PROMPT: FAIL (exit $code)" -ForegroundColor Red; $fail = 1 }
if ($fail) { Write-Host 'VISION-PROMPT: FAIL' -ForegroundColor Red; exit 1 }
Write-Host 'VISION-PROMPT: PASS' -ForegroundColor Green
exit 0
