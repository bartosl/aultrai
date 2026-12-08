# PORT-3 manual/scripted OOM-recovery check (needs the GPU, one server at a time).
#
# Scenario A (default): AULTRAI_MAX_DEVICE_MB=4096 caps the budget; the first
# load fails with a structured error, /api/info still answers, and a second load
# in the SAME process succeeds (the cap removes itself after one failed load).
#
# Scenario B (retry guard): AULTRAI_OOM_FAILS=2 makes two loads fail; the third
# load succeeds in the same process, proving the failed engines were released.
#
# Usage:
#   pwsh tests\server\oom_recovery.ps1
#   pwsh tests\server\oom_recovery.ps1 -Model C:\llm\model.gguf -DeviceMb 4096
param(
  [string]$Exe = "",
  [string]$Model = "C:\aultrai-engine\llm\minicpm5-15b-a2.5b-q4_k_m.gguf",
  [int]$DeviceMb = 4096,
  [int]$Port = 8791
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if ($Exe -eq "") { $Exe = Join-Path $root "aultrai.exe" }
if (-not (Test-Path $Exe)) { Write-Host "[oom] missing exe: $Exe"; exit 1 }
if (-not (Test-Path $Model)) { Write-Host "[oom] missing model: $Model"; exit 1 }

function Wait-Server([string]$url) {
  for ($i = 0; $i -lt 160; $i++) {
    try {
      $r = Invoke-RestMethod -Uri "$url/api/info" -TimeoutSec 2
      if ($r) { return $r }
    } catch {}
    Start-Sleep -Milliseconds 250
  }
  throw "[oom] server did not answer $url/api/info"
}

function Wait-Load([string]$url) {
  for ($i = 0; $i -lt 2400; $i++) { # ~10 min ceiling; a real load is seconds
    $s = Invoke-RestMethod -Uri "$url/api/load/status" -TimeoutSec 5
    if ($s.state -ne "loading") { return $s }
    Start-Sleep -Milliseconds 250
  }
  throw "[oom] loader stayed in 'loading' (endpoint hung)"
}

function Start-Srv([int]$fails, [string]$tag) {
  $log = Join-Path $env:TEMP "oom_recovery_${tag}_$Port.log"
  Remove-Item $log, "$log.err" -ErrorAction SilentlyContinue
  $env:AULTRAI_MAX_DEVICE_MB = "$DeviceMb"
  if ($fails -gt 0) { $env:AULTRAI_OOM_FAILS = "$fails" }
  else { Remove-Item Env:AULTRAI_OOM_FAILS -ErrorAction SilentlyContinue }
  $p = Start-Process -FilePath $Exe -ArgumentList @("--serve", "--no-open", "--defer-load", "--port", "$Port") `
       -RedirectStandardOutput $log -RedirectStandardError "$log.err" -PassThru -WindowStyle Hidden
  Remove-Item Env:AULTRAI_MAX_DEVICE_MB -ErrorAction SilentlyContinue
  Remove-Item Env:AULTRAI_OOM_FAILS -ErrorAction SilentlyContinue
  $url = "http://127.0.0.1:$Port"
  for ($i = 0; $i -lt 120; $i++) {
    $found = $false
    foreach ($f in @($log, "$log.err")) {
      if (Test-Path $f) {
        $m = Select-String -Path $f -Pattern 'http://127\.0\.0\.1:\d+' | Select-Object -First 1
        if ($m) { $url = $m.Matches[0].Value; $found = $true; break }
      }
    }
    if ($found) { break }
    Start-Sleep -Milliseconds 250
  }
  Wait-Server $url | Out-Null
  return @{ Proc = $p; Url = $url; Log = $log }
}

function Stop-Srv($srv) {
  try { Stop-Process -Id $srv.Proc.Id -Force -ErrorAction SilentlyContinue } catch {}
  try { Wait-Process -Id $srv.Proc.Id -Timeout 15 -ErrorAction SilentlyContinue } catch {}
  # Let the process-scoped singleton mutex be released before the next launch.
  for ($i = 0; $i -lt 40; $i++) {
    $alive = Get-Process -Id $srv.Proc.Id -ErrorAction SilentlyContinue
    if (-not $alive) { break }
    Start-Sleep -Milliseconds 250
  }
  Start-Sleep -Milliseconds 1000
}

function Load-Model([string]$url, [string]$model) {
  $body = @{ model = $model; ctx = 4096 } | ConvertTo-Json
  return Invoke-RestMethod -Uri "$url/api/load" -Method Post -ContentType "application/json" `
         -Body $body -TimeoutSec 30
}

function Assert-Error([object]$st, [string]$tag) {
  if ($st.state -ne "error") {
    throw "[oom] $tag expected state=error, got '$($st.state)': $($st | ConvertTo-Json -Compress)"
  }
  foreach ($k in @("error", "stage", "needed_bytes", "budget_bytes", "code")) {
    if ($null -eq $st.$k) {
      throw "[oom] $tag missing '$k': $($st | ConvertTo-Json -Compress)"
    }
  }
  if ([string]::IsNullOrEmpty($st.stage)) { throw "[oom] $tag empty stage" }
  if ($st.needed_bytes -le $st.budget_bytes) { throw "[oom] $tag needed_bytes <= budget_bytes" }
  Write-Host "[oom] $tag error JSON: $($st | ConvertTo-Json -Compress)"
}

# ---- Scenario A: cap -> one failure -> reload succeeds in the same process ----
$srv = Start-Srv 0 "A"
try {
  Load-Model $srv.Url $Model | Out-Null
  $st = Wait-Load $srv.Url
  Assert-Error $st "A/load1"
  $info = Invoke-RestMethod -Uri "$($srv.Url)/api/info" -TimeoutSec 5
  if ($null -eq $info.load) { throw "[oom] A /api/info has no load object" }
  Write-Host "[oom] A /api/info answered: state=$($info.load.state) model='$($info.model)'"
  $gl = Invoke-RestMethod -Uri "$($srv.Url)/api/load" -TimeoutSec 5
  Assert-Error $gl "A/get-load"

  Load-Model $srv.Url $Model | Out-Null
  $st2 = Wait-Load $srv.Url
  if ($st2.state -ne "idle") {
    throw "[oom] A reload did not return to idle: $($st2 | ConvertTo-Json -Compress)"
  }
  if ([string]::IsNullOrEmpty($st2.current)) { throw "[oom] A reload did not publish a model" }
  Write-Host "[oom] A reload OK: current=$($st2.current) ctx=$($st2.ctx)"
} finally { Stop-Srv $srv }

# ---- Scenario B: two failures -> third load succeeds in the same process ----
$srv = Start-Srv 2 "B"
try {
  Load-Model $srv.Url $Model | Out-Null
  Assert-Error (Wait-Load $srv.Url) "B/load1"
  Load-Model $srv.Url $Model | Out-Null
  Assert-Error (Wait-Load $srv.Url) "B/load2"
  Load-Model $srv.Url $Model | Out-Null
  $st3 = Wait-Load $srv.Url
  if ($st3.state -ne "idle" -or [string]::IsNullOrEmpty($st3.current)) {
    throw "[oom] B third load did not succeed: $($st3 | ConvertTo-Json -Compress)"
  }
  Write-Host "[oom] B third reload OK: current=$($st3.current) ctx=$($st3.ctx)"
} finally { Stop-Srv $srv }

Write-Host "[oom] PASS"
exit 0
