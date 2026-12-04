# T-vk: VK kernel microtests (tests/vk). Diffs against tests/vk/baseline.json.
# Regression = kernel got >12% slower at same shape OR a correctness row failed.
# Usage:  tests/run_vk.ps1 [-Update] [-Only <name-filter>]
param([switch]$Update, [string]$Only = '')
$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$exe = "$root\build\vk\vk_main.exe"

$srcNew = (Get-ChildItem tests\vk\*.cpp | Sort-Object LastWriteTime -Descending | Select-Object -First 1).LastWriteTime
$spvNew = (Get-ChildItem src\vk\kernels\*.comp | Sort-Object LastWriteTime -Descending | Select-Object -First 1).LastWriteTime
if (-not (Test-Path $exe) -or ($srcNew -gt (Get-Item $exe).LastWriteTime) -or
    ($spvNew -gt (Get-Item "build\shaders_spv.h").LastWriteTime)) {
    Write-Host '[vk] rebuilding (sources/shaders newer than artifacts)'
    if ($spvNew -gt (Get-Item "build\shaders_spv.h").LastWriteTime) {
        $glslc = 'C:\VulkanSDK\1.4.363.0\Bin\glslc.exe'
        if (-not (Test-Path $glslc)) { $glslc = "$env:VULKAN_SDK\Bin\glslc.exe" }
        Get-ChildItem src\vk\kernels\*.comp | ForEach-Object {
            & $glslc --target-env=vulkan1.3 -O $_.FullName -o "build\spv\$($_.BaseName).spv"
        }
        python tools\embed_spv.py build\spv build\shaders_spv.h | Out-Null
    }
    cmd /c tests\vk\build_vk.bat | Out-Null
}
if (-not (Test-Path $exe)) { Write-Host 'vk BUILD FAIL'; exit 1 }

# NOTE: needs the GPU quiet - kill the server first for meaningful ns values.
$out = if ($Only) { & $exe $Only 2>&1 } else { & $exe 2>&1 }
$exitCode = if ($null -eq $LASTEXITCODE) { 1 } else { [int]$LASTEXITCODE }
$cur = @{}
foreach ($l in $out) {
    $l = "$l".Trim()
    if (-not $l.StartsWith('{')) { if ($l -match 'error|Error') { Write-Host "  $l" }; continue }
    try { $o = $l | ConvertFrom-Json } catch { continue }
    if (-not $o.m) { continue }
    if ($o.m -like '*.MISMATCH*' -or $o.m -like '*SETUP_FAIL*') {
        Write-Host "  FAILROW $l" -ForegroundColor Red
    }
    if ($o.m -eq 'vk.summary') { continue }
    if ($o.PSObject.Properties['bytes']) {
        $cur[$o.m] = [pscustomobject]@{ ok = $o.ok; ns = $o.ns; gbs = $o.gbs }
    }
}
$bl = "$root\tests\vk\baseline.json"
if ($Update) {
    if ($exitCode -ne 0) {
        Write-Host "T-VK: refusing baseline update: vk_main.exe exited $exitCode (correctness failure)" -ForegroundColor Red
        exit 1
    }
    $cur | ConvertTo-Json -Depth 4 | Set-Content $bl
    Write-Host "T-VK: baseline updated ($($cur.Count) kernels)"
    exit 0
}
if (-not (Test-Path $bl)) { Write-Host 'T-VK: NO BASELINE (run tests/run_vk.ps1 -Update)'; exit 1 }
$base = Get-Content $bl -Raw | ConvertFrom-Json
$fail = 0
if ($exitCode -ne 0) {
    Write-Host "  EXIT vk_main.exe=$exitCode (correctness failure)" -ForegroundColor Red
    $fail = 1
}
foreach ($k in $base.PSObject.Properties.Name) {
    $b = $base.$k; $c = $cur[$k]
    if (-not $c) { Write-Host "  MISS $k"; $fail = 1; continue }
    if ($c.ok -ne 1) { Write-Host "  FAIL $k (correctness)"; $fail = 1; continue }
    if ($c.ns -gt $b.ns * 1.12) {
        Write-Host ('  REGRESS {0}: {1:N0} ns > baseline {2:N0} ns (+{3:N0}%)' -f $k, $c.ns, $b.ns, (100*($c.ns/$b.ns-1))) -ForegroundColor Yellow
        $fail = 1
    }
}
Write-Host ("T-VK: {0} kernels, fails={1}" -f $cur.Count, $fail)
exit $fail
