# PORT-4 auto-fit check (needs the GPU, one server at a time).
#
# Scenario: AULTRAI_MAX_DEVICE_MB caps the device budget. The first honest load
# fails with the PORT-3 structured error; a second POST with auto_fit:true must
# either return an applied plan that actually loads, or a clean Refuse with the
# same error keys. No crash, no retry loop.
#
# Usage:
#   pwsh tests\server\autofit.ps1
#   pwsh tests\server\autofit.ps1 -Model C:\llm\model.gguf -DeviceMb 4096
param(
  [string]$Exe = "",
  [string]$Model = "C:\aultrai-engine\llm\minicpm5-15b-a2.5b-q4_k_m.gguf",
  [int]$DeviceMb = 4096,
  [int]$Port = 8792
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if ($Exe -eq "") { $Exe = Join-Path $root "aultrai.exe" }
if (-not (Test-Path $Exe)) { Write-Host "[autofit] missing exe: $Exe"; exit 1 }
if (-not (Test-Path $Model)) { Write-Host "[autofit] missing model: $Model"; exit 1 }

function Wait-Server([string]$url) {
  for ($i = 0; $i -lt 160; $i++) {
    try {
      $r = Invoke-RestMethod -Uri "$url/api/info" -TimeoutSec 2
      if ($r) { return $r }
    } catch {}
    Start-Sleep -Milliseconds 250
  }
  throw "[autofit] server did not answer $url/api/info"
}

function Wait-Load([string]$url) {
  for ($i = 0; $i -lt 2400; $i++) { # ~10 min ceiling; a streamed load is slow
    $s = Invoke-RestMethod -Uri "$url/api/load/status" -TimeoutSec 5
    if ($s.state -ne "loading") { return $s }
    Start-Sleep -Milliseconds 250
  }
  throw "[autofit] loader stayed in 'loading'"
}

function Start-Srv {
  $log = Join-Path $env:TEMP "autofit_$Port.log"
  Remove-Item $log, "$log.err" -ErrorAction SilentlyContinue
  $env:AULTRAI_MAX_DEVICE_MB = "$DeviceMb"
  Remove-Item Env:AULTRAI_OOM_FAILS -ErrorAction SilentlyContinue
  $p = Start-Process -FilePath $Exe -ArgumentList @("--serve", "--no-open", "--defer-load", "--port", "$Port") `
       -RedirectStandardOutput $log -RedirectStandardError "$log.err" -PassThru -WindowStyle Hidden
  Remove-Item Env:AULTRAI_MAX_DEVICE_MB -ErrorAction SilentlyContinue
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
  for ($i = 0; $i -lt 40; $i++) {
    $alive = Get-Process -Id $srv.Proc.Id -ErrorAction SilentlyContinue
    if (-not $alive) { break }
    Start-Sleep -Milliseconds 250
  }
  Start-Sleep -Milliseconds 1000
}

function Load-Body([hashtable]$extra) {
  return (@{ model = $Model; ctx = 4096 } + $extra) | ConvertTo-Json
}

function Assert-Error([object]$st, [string]$tag) {
  foreach ($k in @("error", "stage", "needed_bytes", "budget_bytes", "code")) {
    if ($null -eq $st.$k) {
      throw "[autofit] $tag missing '$k': $($st | ConvertTo-Json -Compress)"
    }
  }
  Write-Host "[autofit] $tag error JSON: $($st | ConvertTo-Json -Compress)"
}

$srv = Start-Srv
try {
  # 1. Honest load first: the cap makes it fail with the structured error.
  Invoke-RestMethod -Uri "$($srv.Url)/api/load" -Method Post -ContentType "application/json" `
      -Body (Load-Body @{}) -TimeoutSec 30 | Out-Null
  $st = Wait-Load $($srv.Url)
  if ($st.state -ne "error") {
    throw "[autofit] the capped load did not fail: $($st | ConvertTo-Json -Compress)"
  }
  Assert-Error $st "plain"

  # 2. Apply the recommended plan. Request ctx=4096 wins over the plan's ctx.
  # A Refuse is HTTP 409 with a JSON body: keep it instead of throwing.
  $r = Invoke-RestMethod -Uri "$($srv.Url)/api/load" -Method Post -ContentType "application/json" `
       -Body (Load-Body @{ auto_fit = $true }) -TimeoutSec 60 -SkipHttpErrorCheck
  if ($r.ok -eq $false) {
    # Clean refusal: same keys as the PORT-3 load error.
    Assert-Error $r "auto-fit/refuse"
    if ($r.code -ne "autofit_refuse") {
      throw "[autofit] refusal code '$($r.code)' != autofit_refuse"
    }
    Write-Host "[autofit] REFUSE: $($r.error)"
  } else {
    if ($null -eq $r.applied) { throw "[autofit] applied plan missing" }
    foreach ($k in @("ctx", "layers", "placement", "weights_ram", "changes", "warnings")) {
      if ($null -eq $r.applied.$k) {
        throw "[autofit] applied missing '$k': $($r.applied | ConvertTo-Json -Compress)"
      }
    }
    Write-Host "[autofit] plan: $($r.applied | ConvertTo-Json -Compress)"
    Write-Host "[autofit] $($r.autofit)"
    $st2 = Wait-Load $($srv.Url)
    if ($st2.state -ne "idle" -or [string]::IsNullOrEmpty($st2.current)) {
      Assert-Error $st2 "auto-fit/load"
      throw "[autofit] the applied plan did not load"
    }
    Write-Host "[autofit] plan loaded: current=$($st2.current) ctx=$($st2.ctx) weights_ram=$($st2.weights_ram)"
  }

  # 3. The server is still usable and logs one [autofit] line.
  $info = Invoke-RestMethod -Uri "$($srv.Url)/api/info" -TimeoutSec 5
  if ($null -eq $info.load) { throw "[autofit] /api/info has no load object" }
  $line = Select-String -Path @($srv.Log, "$($srv.Log).err") -Pattern '\[autofit\]' -ErrorAction SilentlyContinue |
          Select-Object -First 1
  if (-not $line) { throw "[autofit] no [autofit] line in the server log" }
  Write-Host "[autofit] log: $($line.Line)"
} finally { Stop-Srv $srv }

Write-Host "[autofit] PASS"
exit 0
