# Builds and runs the DSpark draft loader test (MCP5-P4.1).
# Usage:
#   pwsh tests\gguf\run_dspark.ps1
#   pwsh tests\gguf\run_dspark.ps1 -Draft <draft.gguf> -Target <target.gguf>
# A missing draft makes the test exit 2 (SKIP).
param(
  [string]$Draft = "llm\minicpm5-dspark-draft.gguf",
  [string]$Target = "llm\minicpm5-15b-a2.5b-q4_k_m.gguf"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$vcvars = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) {
  $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
  $vsdir = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
  $vcvars = Join-Path $vsdir "VC\Auxiliary\Build\vcvars64.bat"
}
$vulkan = if ($env:VULKAN_SDK) { $env:VULKAN_SDK } else { "C:\VulkanSDK\1.4.363.0" }
$out = Join-Path $root "build\gguf"
New-Item -ItemType Directory -Force -Path $out | Out-Null

cmd /c "call `"$vcvars`" >nul && cl /nologo /std:c++20 /O2 /EHsc /W3 /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /utf-8 /I `"$root\src`" /I `"$root\third_party`" /I `"$vulkan\Include`" `"$root\tests\gguf\test_dspark_load.cpp`" `"$root\src\model\dspark_load.cpp`" `"$root\src\gguf.cpp`" `"$root\src\platform_win.cpp`" /Fo:`"$out\\`" /Fe:`"$out\dspark_load_test.exe`" /link /SUBSYSTEM:CONSOLE winhttp.lib psapi.lib shell32.lib user32.lib comdlg32.lib ole32.lib uuid.lib"
if ($LASTEXITCODE -ne 0) { throw "dspark_load_test build failed" }

$binArgs = @()
if ($Draft) { $binArgs += $Draft }
if ($Target) { $binArgs += $Target }
& "$out\dspark_load_test.exe" @binArgs
exit $LASTEXITCODE
