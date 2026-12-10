# NODE-SAMPLES attempt loop: compile ONE kernel, replay the captured sample with
# the hot-swapped SPIR-V, and report baseline vs new GB/s + exactness.
#
#   tests/node_attempt.ps1 -Node moe_down -Kernel moe_gemm_q4k_m8wdf -Iterations 200
#
# Budget: the whole attempt must finish in < 60 s (one glslc + two replays).
# Only accepted nodes get the slower end-to-end A/B.
param(
  [string]$Node = "moe_down",
  [Parameter(Mandatory = $true)][string]$Kernel,
  [int]$Iterations = 200,
  [string]$SampleDir = ".agents/samples"
)
$ErrorActionPreference = "Stop"
[System.Threading.Thread]::CurrentThread.CurrentCulture = [System.Globalization.CultureInfo]::InvariantCulture
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
  $bench = Join-Path $root "build\vk\node_bench.exe"
  if (-not (Test-Path $bench)) { throw "missing $bench - run tests\vk\build_node_bench.bat" }
  $sample = Join-Path $SampleDir "$Node.nsample"
  if (-not (Test-Path $sample)) { throw "missing sample $sample (run capture first)" }

  $comp = Join-Path $root "src\vk\kernels\$Kernel.comp"
  if (-not (Test-Path $comp)) { throw "missing kernel $comp" }
  $vulkan = $env:VULKAN_SDK
  if (-not $vulkan) { $vulkan = "C:\VulkanSDK\1.4.363.0" }
  $glslc = Join-Path $vulkan "Bin\glslc.exe"
  if (-not (Test-Path $glslc)) { throw "missing glslc at $glslc (set VULKAN_SDK)" }
  $spvdir = Join-Path $root ".agents\spv"
  New-Item -ItemType Directory -Force $spvdir | Out-Null
  $spv = Join-Path $spvdir "$Kernel.spv"
  & $glslc --target-env=vulkan1.3 -O $comp -o $spv
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path $spv)) { throw "glslc failed for $Kernel" }

  function Run-Bench([bool]$hot) {
    if ($hot) { $env:AULTRAI_SPV_DIR = $spvdir } else { Remove-Item Env:AULTRAI_SPV_DIR -ErrorAction SilentlyContinue }
    $old = $ErrorActionPreference
    $ErrorActionPreference = "SilentlyContinue"
    $lines = & $bench $SampleDir $Node $Iterations 2>$null
    $ErrorActionPreference = $old
    $json = $lines | Where-Object { $_ -match '^\s*\{\s*"m"\s*:\s*"node_bench"' } | Select-Object -Last 1
    if (-not $json) { throw "node_bench produced no JSON ($Node, hot=$hot)" }
    return $json | ConvertFrom-Json
  }

  $base = Run-Bench $false
  $new = Run-Bench $true
  $elapsed = [math]::Round($sw.Elapsed.TotalSeconds, 1)

  $exact = ($new.mismatch -eq 0)
  Write-Host ("node       : {0}  kernel {1}" -f $Node, $Kernel)
  Write-Host ("baseline   : {0:N2} GB/s  ({1:N3} ms/token, {2}/{3} exact)" -f $base.gbps, $base.ms_per_token, ($base.checked - $base.mismatch), $base.checked)
  Write-Host ("new        : {0:N2} GB/s  ({1:N3} ms/token, {2}/{3} exact, max_abs {4})" -f $new.gbps, $new.ms_per_token, ($new.checked - $new.mismatch), $new.checked, $new.max_abs_diff)
  Write-Host ("verdict    : {0}  |  wall {1} s" -f $(if ($exact) { "EXACT" } else { "MISMATCH" }), $elapsed)
  if ($elapsed -ge 60) { Write-Warning "attempt budget exceeded: $elapsed s (target < 60 s)" }
  if (-not $exact) { exit 1 }
  exit 0
} finally {
  Remove-Item Env:AULTRAI_SPV_DIR -ErrorAction SilentlyContinue
  Pop-Location
}
