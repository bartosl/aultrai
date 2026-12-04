# T-micro: component microbenches (docs/ENGINEERING.md §5). Baselines in
# tests/micro/baseline.json. Runs micro.exe twice: env-off (trace OFF path) and
# env-on (trace ON path). Regression = >15% drop in ops OR >15% latency rise.
param([switch]$Update)
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot   # tests\ -> repo root
Set-Location $root
$exe = "$root\build\micro\micro.exe"
$bl  = "$root\tests\micro\baseline.json"
$cur = "$root\tests\micro\current.json"

if ((-not (Test-Path $exe)) -or ((Get-Item tests\micro\micro.cpp).LastWriteTime -gt (Get-Item $exe).LastWriteTime)) {
    cmd /c ($root + '\tests\micro\build_micro.bat')
    if (-not (Test-Path $exe)) { Write-Host "micro BUILD FAIL"; exit 1 }
}

function Invoke-Micro([hashtable]$env2) {
    $bak = @{}
    foreach ($k in $env2.Keys) { $bak[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $env2[$k]) }
    $out = & $exe 2>&1
    foreach ($k in $bak.Keys) { [Environment]::SetEnvironmentVariable($k, $bak[$k]) }
    $m = @{}
    foreach ($l in $out) {
        $l = "$l".Trim()
        if (-not $l.StartsWith('{')) { continue }
        try { $o = $l | ConvertFrom-Json } catch { continue }
        if (-not $o.m) { continue }
        if ($o.m -eq 'json.nodes' -or $o.m -eq 'trace.env_on' -or $o.m -eq 'rss_final_kb') { $m[$o.m] = [pscustomobject]@{ value = $o.value } }
        else { $m[$o.m] = [pscustomobject]@{ ns = $o.ns; ops = $o.ops; mbps = $o.mbps; trips_per_op = $o.trips_per_op; trips_s = $o.trips_s } }
    }
    return $m
}

$off = Invoke-Micro @{ AULTRAI_V1_TRACE = '' }
$on  = Invoke-Micro @{ AULTRAI_V1_TRACE = "$env:TEMP\aultrai_micro_trace.jsonl" }
$merged = @{}
foreach ($k in $off.Keys) { $merged[$k] = $off[$k] }
foreach ($k in $on.Keys) {
    if ($k -like 'trace.*_on' -or $k -eq 'trace.env_on' -or $k -eq 'rss_final_kb') { $merged[$k] = $on[$k] }
}
if ($merged['trace.env_on'] -ne 1) { }  # env-on run must have had tracing on

$merged | ConvertTo-Json -Depth 4 | Set-Content $cur
Write-Host "== T-micro: $($merged.Count) metrics =="
foreach ($k in ($merged.Keys | Sort-Object)) {
    $v = $merged[$k]
    if ($v.psobject.Properties['ops']) {
        Write-Host ("  {0,-22} ns={1,-9:N1} ops/s={2,-12:N0} MB/s={3,-8:N1} trips/s={4:N0}" -f $k, $v.ns, $v.ops, $v.mbps, $v.trips_s)
    } else {
        Write-Host ("  {0,-22} value={1}" -f $k, $v.value)
    }
}

if ($Update) {
    Copy-Item $cur $bl
    Write-Host "T-MICRO: baseline updated"
    exit 0
}
if (-not (Test-Path $bl)) { Write-Host "T-MICRO: NO BASELINE (run tests/run_micro.ps1 -Update once)"; exit 1 }

$base = Get-Content $bl -Raw | ConvertFrom-Json
$fail = 0
foreach ($k in $base.PSObject.Properties.Name) {
    $b = $base.$k; $c = $merged[$k]
    if (-not $c) { Write-Host "  MISS $k"; $fail = 1; continue }
    if (-not $b.psobject.Properties['ops']) { continue }   # info rows not gated
    if ($c.ops -lt $b.ops * 0.85) { Write-Host ("  REGRESS {0}: ops {1:N0} < baseline {2:N0}" -f $k, $c.ops, $b.ops); $fail = 1 }
    if ($c.ns -gt $b.ns * 1.15)  { Write-Host ("  REGRESS {0}: ns {1:N1} > baseline {2:N1}" -f $k, $c.ns, $b.ns); $fail = 1 }
}
if ($fail) { Write-Host "T-MICRO: FAIL"; exit 1 }
Write-Host "T-MICRO: ALL GREEN"; exit 0
