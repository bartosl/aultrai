@echo off
rem Microbench build: links only the CPU-side components (json, tools, utf8,
rem quant codecs, v1_trace) - no Vulkan loader needed, no GPU, no server.
setlocal enabledelayedexpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%"
set "BUILD=%ROOT%\build"

for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR ( echo [micro] VS with VC tools not found & exit /b 1 )
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul

if "%VULKAN_SDK%"=="" set "VULKAN_SDK=C:\VulkanSDK"
for /d %%d in ("%VULKAN_SDK%*") do set "VSDK=%%d"

where cl >nul 2>&1 || ( echo [micro] cl missing after vcvars & exit /b 1 )
if not exist "%BUILD%\micro" mkdir "%BUILD%\micro"

cl /nologo /std:c++20 /O2 /Ob3 /Oi /Ot /EHsc /W3 /MP /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /utf-8 ^
  /I"%ROOT%\src" /I"%ROOT%\third_party" /I"%VSDK%\Include" /I"%BUILD%" ^
  /Fo"%BUILD%\micro\\" ^
  "%ROOT%\tests\micro\micro.cpp" "%ROOT%\src\server\json.cpp" "%ROOT%\src\server\tools.cpp" ^
  "%ROOT%\src\server\v1_trace.cpp" "%ROOT%\src\model\quant.cpp" "%ROOT%\src\gguf.cpp" ^
  /link /OUT:"%BUILD%\micro\micro.exe" >"%BUILD%\micro\build.log" 2>&1
if errorlevel 1 (
  echo [micro] BUILD FAILED:
  findstr /C:"error" "%BUILD%\micro\build.log"
  exit /b 1
)
echo [micro] OK - %BUILD%\micro\micro.exe
