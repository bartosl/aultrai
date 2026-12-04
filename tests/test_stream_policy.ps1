# INK-012: build and run the deterministic Inkling decode_stream policy test.
# Usage: pwsh tests\test_stream_policy.ps1 [-Model <inkling.gguf>]
param(
    [string]$Model = 'C:\RSI\llm\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf',
    [string]$OtherModel = 'C:\RSI\llm\Qwen.Qwen4-35B-A3B.f16.gguf.Q3_K_M.gguf'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not (Test-Path (Join-Path $root 'build\tokenizer.obj'))) {
    Write-Host 'STREAM-POLICY: FAIL (build\tokenizer.obj missing; run build.bat first)' -ForegroundColor Red
    exit 1
}
if (-not (Test-Path $Model)) { Write-Host "STREAM-POLICY: SKIP (model not found: $Model)"; exit 2 }

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { Write-Host 'STREAM-POLICY: FAIL (VS C++ tools not found)' -ForegroundColor Red; exit 1 }
$vulkan = if ($env:VULKAN_SDK) { $env:VULKAN_SDK } else { 'C:\VulkanSDK\1.4.363.0' }

$objs = (Get-ChildItem (Join-Path $root 'build\*.obj') |
    Where-Object { $_.Name -ne 'main.obj' -and $_.Name -ne 'test_stream_policy.obj' } |
    ForEach-Object { '"' + $_.FullName + '"' }) -join ' '
$out = Join-Path $root 'build\test_stream_policy.exe'
$cmd = "call `"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && cd /d `"$root`" && " +
       "cl /nologo /std:c++20 /O2 /EHsc /W3 /utf-8 /I`"$root\src`" /I`"$root\third_party`" /I`"$root\build`" " +
       "/Fo`"$root\build\test_stream_policy.obj`" `"$root\tests\test_stream_policy.cpp`" $objs " +
       "/Fe`"$out`" /link /LTCG `"$vulkan\Lib\vulkan-1.lib`" ws2_32.lib winhttp.lib psapi.lib shell32.lib"
cmd /c $cmd | Out-Host
if ($LASTEXITCODE -ne 0) { Write-Host 'STREAM-POLICY: FAIL (test build)' -ForegroundColor Red; exit 1 }

if ($OtherModel -and (Test-Path $OtherModel)) {
    & $out $Model $OtherModel
} else {
    Write-Host '[SKIP] other model not available; non-Inkling regression check skipped'
    & $out $Model
}
exit $LASTEXITCODE
