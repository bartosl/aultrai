# Standalone vision encoder probe: no text model and no server. Checks the
# projector runs and reports per-image time plus output value/norm sanity.
# Usage: pwsh tests\test_vision_bench.ps1 [-Mmproj <mmproj.gguf>]
param(
    [string]$Mmproj = 'C:\aultrai-engine\llm\mmproj-Qwen4-35B-A3B-BF16.gguf'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $root 'aultrai.exe'
if (-not (Test-Path $exe)) { Write-Host 'VISION-BENCH: FAIL (aultrai.exe missing)' -ForegroundColor Red; exit 1 }
if (-not (Test-Path $Mmproj)) { Write-Host "VISION-BENCH: SKIP (mmproj not found: $Mmproj)"; exit 2 }
$out = & $exe --vision-bench $Mmproj 2>&1
$code = $LASTEXITCODE
$text = ($out | Out-String) -replace "`r", ""
Write-Host $text
$fail = 0
if ($text -notmatch 'vision-bench: warmup') { Write-Host '[FAIL] no timing line' -ForegroundColor Red; $fail = 1 }
if ($text -notmatch 'vectors=576 dim=2048') { Write-Host '[FAIL] wrong output shape' -ForegroundColor Red; $fail = 1 }
if ($code -ne 0) { Write-Host "VISION-BENCH: FAIL (exit $code)" -ForegroundColor Red; $fail = 1 }
if ($fail) { Write-Host 'VISION-BENCH: FAIL' -ForegroundColor Red; exit 1 }
Write-Host 'VISION-BENCH: PASS' -ForegroundColor Green
exit 0
