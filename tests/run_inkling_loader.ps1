# Builds and runs the INK-002 loader/manifest check (no Vulkan, no weights).
# Usage: powershell -File tests\run_inkling_loader.ps1 [-Model <path>]
param([string]$Model = "C:\RSI\llm\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf")
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$vcvars = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
$vulkan = if ($env:VULKAN_SDK) { $env:VULKAN_SDK } else { "C:\VulkanSDK\1.4.363.0" }
$out = Join-Path $root "build\inkling"
New-Item -ItemType Directory -Force -Path $out | Out-Null
cmd /c "call `"$vcvars`" >nul && cl /nologo /std:c++20 /O2 /EHsc /W3 /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /utf-8 /I `"$root\src`" /I `"$root\third_party`" /I `"$vulkan\Include`" `"$root\tests\inkling\loader_check.cpp`" `"$root\src\gguf.cpp`" `"$root\src\tokenizer.cpp`" `"$root\src\server\json.cpp`" /Fo:`"$out\\`" /Fe:`"$out\loader_check.exe`""
if ($LASTEXITCODE -ne 0) { throw "loader_check build failed" }
& "$out\loader_check.exe" $Model
exit $LASTEXITCODE
