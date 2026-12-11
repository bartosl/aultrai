# NODE-SAMPLES gate: capture a node from the live M=1 decode graph, replay it
# against the captured bytes, and prove the unset-env path is unchanged.
#
#   tests/vk_node_samples.ps1                 # moe_down only (fast gate)
#   tests/vk_node_samples.ps1 -AllNodes       # all 10 nodes (~2 GB of samples)
#   tests/vk_node_samples.ps1 -Keep           # keep .agents/samples
#
# GPU: this opens the real engine; take %TEMP%\aultrai-gpu.lock first.
param(
  [string]$Model = "C:\aultrai-engine\llm\minicpm5-15b-a2.5b-q4_k_m.gguf",
  [string]$Prompt = "Write one short sentence about the sea:",
  [int]$N = 8,
  [int]$Iterations = 200,
  [switch]$AllNodes,
  [switch]$Keep,
  [switch]$HotSwap = $true,
  [switch]$Calibrate = $true
)
$ErrorActionPreference = "Stop"
[System.Threading.Thread]::CurrentThread.CurrentCulture = [System.Globalization.CultureInfo]::InvariantCulture
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
$fail = 0
$nodes = if ($AllNodes) {
  @("moe_down", "moe_up", "moe_gate", "qkv", "wo", "attn_gate", "shexp", "router", "head", "dense_ff")
} else { @("moe_down") }
try {
  if (-not (Test-Path $Model)) { throw "model not found: $Model" }
  $exe = Join-Path $root "aultrai.exe"
  $bench = Join-Path $root "build\vk\node_bench.exe"
  if (-not (Test-Path $bench)) { throw "missing $bench - run tests\vk\build_node_bench.bat" }
  $samples = Join-Path $root ".agents\samples"
  New-Item -ItemType Directory -Force $samples | Out-Null

  $env:AULTRAI_NO_AUTO_DRAFT = "1"
  $env:AU_GEN_IDS = "1"

  function Gen-Ids([string]$dumpNode) {
    if ($dumpNode) {
      $env:AULTRAI_DUMP_NODE = $dumpNode
      $env:AULTRAI_DUMP_DIR = $samples
    } else {
      Remove-Item Env:AULTRAI_DUMP_NODE -ErrorAction SilentlyContinue
      Remove-Item Env:AULTRAI_DUMP_DIR -ErrorAction SilentlyContinue
    }
    $old = $ErrorActionPreference
    $ErrorActionPreference = "SilentlyContinue"
    $tmp = Join-Path $env:TEMP ("ns_ids_" + [guid]::NewGuid().ToString("N") + ".txt")
    $p = Start-Process -FilePath $exe -NoNewWindow -Wait -PassThru `
      -RedirectStandardOutput (Join-Path $env:TEMP "ns_out.txt") -RedirectStandardError $tmp `
      -ArgumentList ("--model `"$Model`" --no-mtp --gen `"$Prompt`" -n $N")
    $ErrorActionPreference = $old
    $ids = Get-Content $tmp -ErrorAction SilentlyContinue |
      ForEach-Object { if ($_ -match 'genid (\d+)') { $matches[1] } }
    if (-not $ids) {
      Write-Host "[node-samples] debug: stderr file $tmp has $((Get-Item $tmp -ErrorAction SilentlyContinue).Length) bytes, exit $($p.ExitCode)"
      Get-Content $tmp -ErrorAction SilentlyContinue | Select-Object -Last 6 | ForEach-Object { Write-Host "  > $_" }
    }
    Remove-Item $tmp -ErrorAction SilentlyContinue
    Remove-Item (Join-Path $env:TEMP "ns_out.txt") -ErrorAction SilentlyContinue
    return ($ids -join ",")
  }

  Write-Host "[node-samples] baseline (env unset) ..."
  $baseIds = Gen-Ids ""
  if (-not $baseIds) { throw "AU_GEN_IDS produced no ids - the identity check would be vacuous" }
  Write-Host "[node-samples] baseline ids: $baseIds"

  foreach ($node in $nodes) {
    Write-Host "[node-samples] capture $node ..."
    $capIds = Gen-Ids $node
    if ($capIds -ne $baseIds) {
      Write-Host "[node-samples] FAIL ${node}: capture-on greedy ids differ from baseline"
      Write-Host "  base: $baseIds"
      Write-Host "  cap : $capIds"
      $fail = 1
      continue
    }
    $sample = Join-Path $samples "$node.nsample"
    if (-not (Test-Path $sample)) { Write-Host "[node-samples] FAIL ${node}: no sample"; $fail = 1; continue }
    Remove-Item Env:AULTRAI_DUMP_NODE -ErrorAction SilentlyContinue
    Remove-Item Env:AULTRAI_DUMP_DIR -ErrorAction SilentlyContinue

    Write-Host "[node-samples] replay $node ..."
    $old = $ErrorActionPreference
    $ErrorActionPreference = "SilentlyContinue"
    $lines = & $bench $samples $node $Iterations 2>$null
    $ErrorActionPreference = $old
    $json = $lines | Where-Object { $_ -match '^\s*\{\s*"m"\s*:\s*"node_bench"' } | Select-Object -Last 1
    if (-not $json) { Write-Host "[node-samples] FAIL ${node}: no replay JSON"; $fail = 1; continue }
    $r = $json | ConvertFrom-Json
    Write-Host ("  {0}: {1:N2} GB/s {2:N3} ms/token bytes {3} exact {4}/{5} mismatch {6}" -f `
      $r.node, $r.gbps, $r.ms_per_token, $r.weight_bytes, ($r.checked - $r.mismatch), $r.checked, $r.mismatch)
    if ($r.mismatch -ne 0) { Write-Host "[node-samples] FAIL ${node}: output mismatch"; $fail = 1 }
    if (-not $r.l2_ok) { Write-Host "[node-samples] FAIL ${node}: working set below L2 guard"; $fail = 1 }
    if ($Calibrate -and $node -eq "moe_down") {
      $lo = 51.5 * 0.92; $hi = 51.5 * 1.08
      if ($r.gbps -lt $lo -or $r.gbps -gt $hi) {
        Write-Host ("[node-samples] CALIBRATION OFF: moe_down {0:N2} GB/s, expected 51.5 +/-8% - harness is wrong, fix it before use" -f $r.gbps)
        $fail = 1
      } else {
        Write-Host ("[node-samples] calibration OK: moe_down {0:N2} GB/s vs 51.5 (measured 5.24 ms / 52.6 GB/s at capture time)" -f $r.gbps)
      }
    }
    if ($HotSwap -and $node -eq "moe_down") {
      Write-Host "[node-samples] hot-swap on/off identity + 60 s attempt budget ..."
      $t0 = Get-Date
      & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "tests\node_attempt.ps1") -Node $node -Kernel "moe_gemm_q4k_m8wdf" -Iterations $Iterations
      $rc = $LASTEXITCODE
      $sec = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
      Write-Host ("[node-samples] attempt wall {0} s (budget 60 s), exit {1}" -f $sec, $rc)
      if ($rc -ne 0) { $fail = 1 }
    }
  }
  Write-Host "[node-samples] `$fail=$fail"
} finally {
  Remove-Item Env:AULTRAI_DUMP_NODE -ErrorAction SilentlyContinue
  Remove-Item Env:AULTRAI_DUMP_DIR -ErrorAction SilentlyContinue
  Remove-Item Env:AU_GEN_IDS -ErrorAction SilentlyContinue
  Remove-Item Env:AULTRAI_NO_AUTO_DRAFT -ErrorAction SilentlyContinue
  if (-not $Keep) {
    Remove-Item -Recurse -Force (Join-Path $root ".agents\samples") -ErrorAction SilentlyContinue
  }
  Pop-Location
}
exit $fail

