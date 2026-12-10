# DSPARK-HEAD-COMPAT: the DSpark draft reads the target lm_head through a batched
# GEMV that supports Q8_0 (fmt 0) and Q6_K (fmt 4). An auto-discovered draft on a
# target with any other head must skip with a log line and keep serving; an
# explicit --draft is a user instruction and must fail loudly.
#
# Usage:
#   pwsh tests\test_dspark_head_compat.ps1
#   pwsh tests\test_dspark_head_compat.ps1 -Official <q6k-head.gguf> -Model <q8-head.gguf> -Draft <draft.gguf>
# Missing model or draft makes every case SKIP (exit 2), never a false pass.
param(
  [string]$Exe = "",
  [string]$Official = "llm\minicpm5-15b-a2.5b-q4_k_m-official.gguf",
  [string]$Model = "llm\minicpm5-15b-a2.5b-q4_k_m.gguf",
  [string]$Draft = "llm\minicpm5-dspark-draft.gguf"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
if ($Exe -eq "") { $Exe = Join-Path $root "aultrai.exe" }
if (-not (Test-Path $Exe)) { Write-Host "[dspark-compat] missing exe: $Exe" -ForegroundColor Red; exit 1 }

function Resolve-Model([string]$p) {
  if ([System.IO.Path]::IsPathRooted($p)) { return $p }
  return (Join-Path $root $p)
}
$Official = Resolve-Model $Official
$Model = Resolve-Model $Model
$Draft = Resolve-Model $Draft
foreach ($p in @($Official, $Model, $Draft)) {
  if (-not (Test-Path $p)) { Write-Host "[dspark-compat] SKIP (missing file: $p)"; exit 2 }
}

$failed = 0
function Exec([string[]]$argv, [hashtable]$env) {
  $saved = @{}
  if ($env) { foreach ($k in $env.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $env[$k]) } }
  try {
    $out = (& $Exe @argv 2>&1 | Out-String)
    $code = $LASTEXITCODE
  } finally {
    if ($env) { foreach ($k in $env.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) } }
  }
  return @{ code = $code; out = $out }
}
function Check([string]$name, $r, [scriptblock]$test) {
  $ok = & $test $r.code $r.out
  if ($ok) { Write-Host "[dspark-compat] PASS $name" }
  else {
    Write-Host "[dspark-compat] FAIL $name (exit $($r.code))" -ForegroundColor Red
    Write-Host $r.out
    $script:failed++
  }
}
function Ids([string]$s) {
  $m = [regex]::Match($s, 'genids:\s*([0-9 ]+)')
  if ($m.Success) { return @($m.Groups[1].Value.Trim() -split ' ' | Where-Object { $_ -ne '' }) }
  return @()
}

$bench = @("--bench", "-n", "8", "--runs", "1", "--ctx", "512")

# 1. auto + Q6_K head: supported now. The draft must attach and verify.
Check "auto+Q6_K" (Exec (@("--model", $Official) + $bench) $null) {
  param($code, $out)
  $code -eq 0 -and
    $out -match '\[dspark\] auto-attached' -and
    $out -match '\[dspark\] verify graphs built' -and
    $out -notmatch 'FATAL' -and $out -notmatch 'auto-attach skipped'
}

# 2. explicit --draft + Q6_K head: also supported, and it stays explicit.
Check "explicit+Q6_K" (Exec (@("--model", $Official, "--draft", $Draft) + $bench) $null) {
  param($code, $out)
  $code -eq 0 -and
    $out -match '\[dspark\] draft .*draft' -and
    $out -match '\[dspark\] verify graphs built' -and
    $out -notmatch 'FATAL'
}

# 3. auto + Q8_0 head (our file): regression - the gate must not skip a head the
#    draft already supported.
Check "auto+Q8_0" (Exec (@("--model", $Model) + $bench) $null) {
  param($code, $out)
  $code -eq 0 -and $out -match '\[dspark\] auto-attached' -and $out -notmatch 'FATAL'
}

# 4. discovery off: no draft lookup at all, plain decode.
Check "discovery-off" (Exec (@("--model", $Official) + $bench) @{ AULTRAI_NO_AUTO_DRAFT = "1" }) {
  param($code, $out)
  $code -eq 0 -and $out -notmatch '\[dspark\] auto-attach'
}

# 5. Exactness: the Q6_K batched verify head (gemm_q6k) must sample the same
#    greedy ids as the plain decode head on a fixed prompt. Force the long block
#    so the long head is the only verify path in play. Acceptance must be > 0.
$gen = @("--gen", "ahoj ako sa mas ?", "-n", "16", "--ctx", "4096")
$plain = Exec (@("--model", $Official) + $gen) @{ AULTRAI_DSPARK = "0"; AU_GEN_IDS = "1" }
$long = Exec (@("--model", $Official, "--draft", $Draft) + $gen) @{ AULTRAI_DSPARK = "1"; AU_GEN_IDS = "1" }
$script:pi = Ids $plain.out
$script:li = Ids $long.out
Check "exact-id-parity" @{ code = $long.code; out = $long.out } {
  param($code, $out)
  $pairs = $script:pi.Count -ge 8 -and $script:pi.Count -eq $script:li.Count
  $same = $false
  if ($pairs) { $same = ($script:pi -join ',') -eq ($script:li -join ',') }
  $acc = [regex]::Match($out, 'drafts accepted ([\d.]+)%')
  $acc_ok = $acc.Success -and [double]$acc.Groups[1].Value -gt 0.0
  $code -eq 0 -and $pairs -and $same -and $acc_ok
}

if ($failed -ne 0) { Write-Host "[dspark-compat] $failed case(s) failed" -ForegroundColor Red; exit 1 }
Write-Host "[dspark-compat] all cases passed"
exit 0
