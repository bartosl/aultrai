@echo off
rem Quant codec test build: links only gguf + quant + the test (no GPU/server).
setlocal enabledelayedexpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%"
set "BUILD=%ROOT%\build"

for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR ( echo [quant] VS with VC tools not found & exit /b 1 )
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
where cl >nul 2>&1 || ( echo [quant] cl missing after vcvars & exit /b 1 )

if "%VULKAN_SDK%"=="" set "VULKAN_SDK=C:\VulkanSDK"
for /d %%d in ("%VULKAN_SDK%*") do set "VSDK=%%d"

if not exist "%BUILD%\quant" mkdir "%BUILD%\quant"

cl /nologo /std:c++20 /O2 /Ob3 /Oi /Ot /EHsc /W3 /MP /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /utf-8 ^
  /I"%ROOT%\src" /I"%ROOT%\third_party" /I"%VSDK%\Include" /I"%BUILD%" ^
  /Fo"%BUILD%\quant\\" ^
  "%ROOT%\tests\quant\quant_test.cpp" "%ROOT%\src\model\quant.cpp" "%ROOT%\src\gguf.cpp" ^
  /link /OUT:"%BUILD%\quant\quant_test.exe" >"%BUILD%\quant\build.log" 2>&1
if errorlevel 1 (
  echo [quant] BUILD FAILED:
  findstr /C:"error" "%BUILD%\quant\build.log"
  exit /b 1
)
echo [quant] OK - %BUILD%\quant\quant_test.exe
