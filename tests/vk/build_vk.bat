@echo off
rem VK microtest build: harness + case files + the REAL vk_ctx.cpp and CPU
rem codecs. No engine/model - the harness creates its own tiny VkCtx.
setlocal enabledelayedexpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%"
set "BUILD=%ROOT%\build"

for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR ( echo [vk] VS with VC tools not found & exit /b 1 )
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul

if "%VULKAN_SDK%"=="" set "VULKAN_SDK=C:\VulkanSDK"
for /d %%d in ("%VULKAN_SDK%*") do set "VSDK=%%d"

where cl >nul 2>&1 || ( echo [vk] cl missing after vcvars & exit /b 1 )
if not exist "%BUILD%\vk" mkdir "%BUILD%\vk"
if not exist "%BUILD%\shaders_spv.h" ( echo [vk] shaders_spv.h missing - run build.bat first & exit /b 1 )

rem Glob every kernel case file: a new tests\vk\vk_cases_*.cpp needs no edit
rem here or in vk_main.cpp (it self-registers via VK_REGISTER_CASE).
set "CASES="
for /f "usebackq delims=" %%f in (`dir /b /s "%ROOT%\tests\vk\vk_cases_*.cpp"`) do set "CASES=!CASES! "%%f""
if not defined CASES ( echo [vk] no tests\vk\vk_cases_*.cpp found & exit /b 1 )

cl /nologo /std:c++20 /O2 /Ob3 /Oi /Ot /EHsc /W3 /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /utf-8 ^
  /I"%ROOT%\src" /I"%ROOT%\third_party" /I"%VSDK%\Include" /I"%BUILD%" ^
  /Fo"%BUILD%\vk\\" ^
  "%ROOT%\tests\vk\vk_main.cpp" "%ROOT%\tests\vk\vk_harness.cpp" !CASES! ^
  "%ROOT%\src\vk\vk_ctx.cpp" "%ROOT%\src\model\quant.cpp" "%ROOT%\src\model\autotune.cpp" "%ROOT%\src\gguf.cpp" "%ROOT%\src\platform_win.cpp" ^
  /link /LIBPATH:"%VSDK%\Lib" vulkan-1.lib psapi.lib winhttp.lib shell32.lib user32.lib comdlg32.lib ole32.lib uuid.lib /OUT:"%BUILD%\vk\vk_main.exe" >"%BUILD%\vk\build.log" 2>&1
if errorlevel 1 (
  echo [vk] BUILD FAILED:
  findstr /C:"error" "%BUILD%\vk\build.log"
  exit /b 1
)
echo [vk] OK - %BUILD%\vk\vk_main.exe
