# T-fmt22: numeric differential for the compact IQ3_S (fmt 22) f16 coopmat
# expert-DOWN experiment (AULTRAI_MOE_CM_IQ3S=1) against the int8 g22 down.
#
# The prompt must tokenize to >= 64 tokens: the new branch is gated on M >= 64,
# so a short --test-prefill prompt never exercises it. --prefill-logits runs one
# batched chunk (M = prompt tokens) and dumps the full logits vector.
#
# Checks:
#   * the ON arm really dispatches "pre moe iq3s cm down" and the OFF arm
#     dispatches "pre moe g22 down" (profile labels; --no-mtp avoids the
#     pre-existing profile+MTP-prime query-pool reset hang)
#   * top-1 logit id is identical ON vs OFF
#   * rel = max|d| / max|ref| <= MaxRel
#
# Usage: pwsh tests\test_prefill_fmt22_cm.ps1 [-Model ..] [-Ple ..] [-MaxRel 0.10]
param(
    [string]$Model = 'C:\aultrai-engine\llm\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf',
    [string]$Ple   = 'C:\aultrai-engine\llm\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file',
    [double]$MaxRel = 0.10,
    [int]$Ctx = 4096
)
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $root 'aultrai.exe'
if (-not (Test-Path $exe)) { Write-Host 'FMT22-TEST: FAIL (aultrai.exe missing; run build.bat)' -ForegroundColor Red; exit 1 }
if (-not (Test-Path $Model)) { Write-Host "FMT22-TEST: SKIP (model not found: $Model)"; exit 2 }
if (-not (Test-Path $Ple)) { Write-Host "FMT22-TEST: SKIP (PLE shard not found: $Ple)"; exit 2 }

# >= 64 tokens; 16 sentences ~ 150 tokens.
$prompt = (('The quick brown fox jumps over the lazy dog. ' * 16)).Trim()
$dir = Join-Path $env:TEMP 'aultrai-fmt22-test'
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$offBin = Join-Path $dir 'off.f32'
$onBin = Join-Path $dir 'on.f32'

function Run-Arm([bool]$On, [string]$Bin) {
    if ($On) { $env:AULTRAI_MOE_CM_IQ3S = '1' } else { Remove-Item Env:AULTRAI_MOE_CM_IQ3S -ErrorAction SilentlyContinue }
    Remove-Item Env:AULTRAI_MOE_NO_CM_IQ3S -ErrorAction SilentlyContinue
    $env:AULTRAI_PROF_MIN = '0.02'
    $a = @('--prefill-logits', $prompt, '--logits-bin', $Bin, '--profile', '--no-mtp',
           '--ctx', "$Ctx", '--ple', $Ple, '--model', $Model)
    $out = (& $exe @a 2>&1 | Out-String)
    if ($On) { Remove-Item Env:AULTRAI_MOE_CM_IQ3S -ErrorAction SilentlyContinue }
    return $out
}

function Read-F32([string]$Path) {
    $b = [System.IO.File]::ReadAllBytes($Path)
    $n = [int]($b.Length / 4)
    $v = New-Object 'single[]' $n
    for ($i = 0; $i -lt $n; $i++) { $v[$i] = [BitConverter]::ToSingle($b, $i * 4) }
    return ,$v
}

$fail = 0
Write-Host '== OFF (int8 g22 down) =='
$offOut = Run-Arm $false $offBin
Write-Host '== ON  (AULTRAI_MOE_CM_IQ3S=1) =='
$onOut = Run-Arm $true $onBin

$m = [regex]::Match($offOut, 'prefill-logits: (\d+) tokens')
if (-not $m.Success) { Write-Host '[FAIL] OFF arm did not reach prefill-logits' -ForegroundColor Red; $fail = 1 }
elseif ([int]$m.Groups[1].Value -lt 64) {
    Write-Host ("[FAIL] prompt is only {0} tokens; the M>=64 branch is not exercised" -f $m.Groups[1].Value) -ForegroundColor Red
    $fail = 1
} else { Write-Host ("[ OK ] prompt {0} tokens (M>=64 branch exercised)" -f $m.Groups[1].Value) }

if ($offOut -match 'pre moe g22 down') { Write-Host '[ OK ] OFF dispatched "pre moe g22 down"' }
else { Write-Host '[FAIL] OFF did not log "pre moe g22 down"' -ForegroundColor Red; $fail = 1 }
if ($onOut -match 'pre moe iq3s cm down') { Write-Host '[ OK ] ON dispatched "pre moe iq3s cm down"' }
else { Write-Host '[FAIL] ON did not log "pre moe iq3s cm down"' -ForegroundColor Red; $fail = 1 }

if ((Test-Path $offBin) -and (Test-Path $onBin)) {
    $ref = Read-F32 $offBin
    $cur = Read-F32 $onBin
    if ($ref.Length -ne $cur.Length -or $ref.Length -eq 0) {
        Write-Host '[FAIL] logits vector sizes differ' -ForegroundColor Red; $fail = 1
    } else {
        $mx = 0.0; $sum = 0.0; $mxv = 0.0
        $argr = 0; $argc = 0
        for ($i = 0; $i -lt $ref.Length; $i++) {
            $d = [Math]::Abs([double]$ref[$i] - [double]$cur[$i])
            if ($d -gt $mx) { $mx = $d }
            $sum += $d
            if ([Math]::Abs([double]$ref[$i]) -gt $mxv) { $mxv = [Math]::Abs([double]$ref[$i]) }
            if ($ref[$i] -gt $ref[$argr]) { $argr = $i }
            if ($cur[$i] -gt $cur[$argc]) { $argc = $i }
        }
        $rel = $mx / [Math]::Max($mxv, 1e-9)
        Write-Host ("logits: top1 ref={0} on={1}; max|d|={2:G3} mean|d|={3:G3} rel={4:P2}" -f $argr, $argc, $mx, ($sum / $ref.Length), $rel)
        if ($argr -eq $argc) { Write-Host '[ OK ] top-1 id identical' }
        else { Write-Host '[FAIL] top-1 id changed' -ForegroundColor Red; $fail = 1 }
        if ($rel -le $MaxRel) { Write-Host ("[ OK ] rel {0:P2} <= {1:P2}" -f $rel, $MaxRel) }
        else { Write-Host ("[FAIL] rel {0:P2} > {1:P2}" -f $rel, $MaxRel) -ForegroundColor Red; $fail = 1 }
    }
} else {
    Write-Host '[FAIL] logits dump missing' -ForegroundColor Red; $fail = 1
}

if ($fail) { Write-Host 'FMT22-TEST: FAIL'; exit 1 }
Write-Host 'FMT22-TEST: PASS'
exit 0
