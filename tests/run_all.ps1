# aultrai test suite entry point. See docs/ENGINEERING.md §5.
param([switch]$Full)

$ErrorActionPreference = 'Continue'
$fail = 0

Write-Host "== T0: file sizes (600-line rule) =="
python tools/check_sizes.py
if ($LASTEXITCODE -ne 0) { $fail = 1 }

Write-Host "== T0: kernel coverage audit (register/dispatch/bench/selftest) =="
python tools/check_kernel_coverage.py
if ($LASTEXITCODE -ne 0) { $fail = 1 }

Write-Host "== T1: chat-quality probes (server on :1234 must be running) =="
python tools/regression_probes.py
if ($LASTEXITCODE -ne 0) { $fail = 1 }

if ($Full) {
    Write-Host "== T2: GPU selftests (dequant/quant/gemv vs CPU reference) =="
    $env:AULTRAI_MOE_BATCH = ''
    .\aultrai_dbg.exe --model models\Qwen3.8-35B-A3B-Distill.Q4_K_M.gguf --ctx 4096 --no-mtp --selftest *>&1 | Tee-Object -Variable st | Out-Null
    if (($st | Select-String 'FAIL' -Quiet) -or ($LASTEXITCODE -ne 0)) { $fail = 1; Write-Host "selftest FAILED" }
    else { Write-Host "selftest OK" }

    Write-Host "== T3: reference parity (starts the external server; kills aultrai first) =="
    taskkill /f /im aultrai.exe 2>$null | Out-Null
    taskkill /f /im aultrai_dbg.exe 2>$null | Out-Null
    python tools/t071_tail.py
    if ($LASTEXITCODE -ne 0) { $fail = 1 }
}

if ($fail) { Write-Host "SUITE: FAIL"; exit 1 }
Write-Host "SUITE: ALL GREEN"; exit 0
