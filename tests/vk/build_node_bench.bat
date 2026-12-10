@echo off
rem NODE-SAMPLES replay bench build. Standalone: real VkCtx + embedded SPIR-V
rem + the sample parser; no engine/model link.
setlocal enabledelayedexpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%"
set "BUILD=%ROOT%\build"

for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR ( echo [nodebench] VS with VC tools not found & exit /b 1 )
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul

if "%VULKAN_SDK%"=="" set "VULKAN_SDK=C:\VulkanSDK"
for /d %%d in ("%VULKAN_SDK%*") do set "VSDK=%%d"
where cl >nul 2>&1 || ( echo [nodebench] cl missing after vcvars & exit /b 1 )
if not exist "%BUILD%\vk" mkdir "%BUILD%\vk"
if not exist "%BUILD%\shaders_spv.h" ( echo [nodebench] shaders_spv.h missing - run build.bat first & exit /b 1 )

cl /nologo /std:c++20 /O2 /Ob3 /Oi /Ot /EHsc /W3 /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /utf-8 ^
  /I"%ROOT%\src" /I"%ROOT%\third_party" /I"%VSDK%\Include" /I"%BUILD%" ^
  /Fo"%BUILD%\vk\\" ^
  "%ROOT%\tests\vk\node_bench_main.cpp" "%ROOT%\src\vk\vk_ctx.cpp" ^
  /link /LIBPATH:"%VSDK%\Lib" vulkan-1.lib psapi.lib winhttp.lib shell32.lib user32.lib comdlg32.lib ole32.lib uuid.lib /OUT:"%BUILD%\vk\node_bench.exe" >"%BUILD%\vk\node_bench_build.log" 2>&1
if errorlevel 1 (
  echo [nodebench] BUILD FAILED:
  findstr /C:"error" "%BUILD%\vk\node_bench_build.log"
  exit /b 1
)
echo [nodebench] OK - %BUILD%\vk\node_bench.exe
