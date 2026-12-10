# DSPARK-HEAD-COMPAT: a target whose lm_head is not Q8_0 must not abort the
# process when the DSpark draft is only auto-discovered. An explicit --draft is
# still a user instruction and must fail loudly.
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
function Run-Case([string]$name, [string[]]$argv, [hashtable]$env, [scriptblock]$check) {
  $saved = @{}
  if ($env) { foreach ($k in $env.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $env[$k]) } }
  try {
    $out = (& $Exe @argv 2>&1 | Out-String)
    $code = $LASTEXITCODE
  } finally {
    if ($env) { foreach ($k in $env.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) } }
  }
  $ok = & $check $code $out
  if ($ok) { Write-Host "[dspark-compat] PASS $name" }
  else {
    Write-Host "[dspark-compat] FAIL $name (exit $code)" -ForegroundColor Red
    Write-Host $out
    $script:failed++
  }
}

# 1. auto + Q6_K head: the draft is discoverable next to the file but cannot run
#    with this head, so auto-attach declines and the engine keeps serving.
Run-Case "auto+Q6_K" @("--model", $Official, "--bench", "-n", "8", "--runs", "1", "--ctx", "512") $null {
  param($code, $out)
  $code -eq 0 -and
    $out -match '\[dspark\] auto-attach skipped: target lm_head is fmt 4, the draft needs Q8_0' -and
    $out -notmatch 'FATAL' -and
    $out -notmatch 'must be Q8_0 \(head_fmt_' -and
    $out -notmatch '\[dspark\] graph:'
}

# 2. explicit --draft + Q6_K head: loud, actionable failure before allocation.
Run-Case "explicit+Q6_K" @("--model", $Official, "--draft", $Draft, "--bench", "-n", "8", "--runs", "1", "--ctx", "512") $null {
  param($code, $out)
  $code -ne 0 -and
    $out -match 'target lm_head is Q6_K' -and
    $out -match 'needs a Q8_0 lm_head'
}

# 3. auto + Q8_0 head (our file): regression - the gate must not skip a head the
#    draft supports.
Run-Case "auto+Q8_0" @("--model", $Model, "--bench", "-n", "8", "--runs", "1", "--ctx", "512") $null {
  param($code, $out)
  $code -eq 0 -and $out -match '\[dspark\] auto-attached'
}

# 4. discovery off: no draft lookup at all, plain decode.
Run-Case "discovery-off" @("--model", $Official, "--bench", "-n", "8", "--runs", "1", "--ctx", "512") @{ AULTRAI_NO_AUTO_DRAFT = "1" } {
  param($code, $out)
  $code -eq 0 -and $out -notmatch '\[dspark\] auto-attach'
}

if ($failed -ne 0) { Write-Host "[dspark-compat] $failed case(s) failed" -ForegroundColor Red; exit 1 }
Write-Host "[dspark-compat] all cases passed"
exit 0
