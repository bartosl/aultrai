@echo off
setlocal enabledelayedexpansion
set ROOT=%~dp0
cd /d "%ROOT%"
set BUILD=%ROOT%build
rem optional output path: build.bat [path\to\aultrai.exe]
set "OUT=%ROOT%aultrai.exe"
if not "%~1"=="" set "OUT=%~f1"

set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" (
  for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
  if defined VSDIR set "VCVARS=!VSDIR!\VC\Auxiliary\Build\vcvars64.bat"
)
if not exist "%VCVARS%" ( echo [build] vcvars64.bat not found & exit /b 1 )

call "%VCVARS%" >nul 2>&1
if errorlevel 1 ( echo [build] vcvars failed & exit /b 1 )

if "%VULKAN_SDK%"=="" set "VULKAN_SDK=C:\VulkanSDK\1.4.363.0"
set "GLSLC=%VULKAN_SDK%\Bin\glslc.exe"

if not exist "%BUILD%" mkdir "%BUILD%"

rem ---- fail fast if a previous server is running: the link cannot replace it ----
tasklist /FI "IMAGENAME eq aultrai.exe" 2>nul | find /I "aultrai.exe" >nul
if not errorlevel 1 (
  echo [build] aultrai.exe is running - close the server first
  exit /b 1
)

rem ---- clean stale outputs: a failed build must not leave a runnable old binary ----
if exist "%OUT%" del /f /q "%OUT%" >nul 2>&1
if exist "%ROOT%dist" rmdir /s /q "%ROOT%dist"
if exist "%BUILD%\spv" rmdir /s /q "%BUILD%\spv"
del /f /q "%BUILD%\shaders_spv.h" >nul 2>&1
del /f /q "%BUILD%\*.obj" >nul 2>&1
del /f /q "%BUILD%\aultrai.pdb" >nul 2>&1
for %%d in ("%OUT%") do if not exist "%%~dpd" mkdir "%%~dpd" >nul 2>&1
echo [build] cleaned stale outputs (exe, dist/, build objects)

rem ---- build stamp: number + date/time ----
set "BUILD_NO=0"
for /f "usebackq delims=" %%i in (`git rev-list --count HEAD 2^>nul`) do set "BUILD_NO=%%i"
set "BUILD_STAMP="
for /f "usebackq delims=" %%i in (`powershell -NoProfile -Command "Get-Date -Format 'yyyy-MM-dd HH:mm:ss'"`) do set "BUILD_STAMP=%%i"
if not defined BUILD_STAMP set "BUILD_STAMP=%DATE% %TIME%"
set "BUILD_VER="
for /f "usebackq delims=" %%i in (`git describe --tags --match "v*" --always --dirty 2^>nul`) do set "BUILD_VER=%%i"
if not defined BUILD_VER set "BUILD_VER=dev"
> "%BUILD%\build_id.h" echo #pragma once
>> "%BUILD%\build_id.h" echo #define AULTRAI_BUILD_NO %BUILD_NO%
>> "%BUILD%\build_id.h" echo #define AULTRAI_BUILD_STAMP "%BUILD_STAMP%"
>> "%BUILD%\build_id.h" echo #define AULTRAI_VERSION "%BUILD_VER%"
echo [build] build %BUILD_NO% - %BUILD_STAMP% - %BUILD_VER%

rem ---- shaders: compile .comp -> .spv -> embedded header ----
rem A crashed glslc exits with a negative NTSTATUS (e.g. 0xC00000FD for a shader
rem that overflows its inliner stack), which `if errorlevel 1` does NOT catch -
rem that silently produced an exe with the shader missing (2026-12-06). Compare
rem the delayed-expanded exit code against 0 and require the .spv to exist.
if exist "%ROOT%src\vk\kernels\*.comp" (
  if not exist "%BUILD%\spv" mkdir "%BUILD%\spv"
  set "SHADERS_FAILED="
  for %%f in ("%ROOT%src\vk\kernels\*.comp") do (
    "%GLSLC%" --target-env=vulkan1.3 -O "%%~f" -o "%BUILD%\spv\%%~nf.spv"
    if not "!ERRORLEVEL!"=="0" (
      echo [build] shader failed: %%~nf - glslc exit !ERRORLEVEL!
      set "SHADERS_FAILED=1"
    ) else if not exist "%BUILD%\spv\%%~nf.spv" (
      echo [build] shader failed: %%~nf - no spv written
      set "SHADERS_FAILED=1"
    )
  )
  if defined SHADERS_FAILED exit /b 1
  python "%ROOT%tools\embed_spv.py" "%BUILD%\spv" "%BUILD%\shaders_spv.h"
  if errorlevel 1 ( echo [build] embed_spv failed & exit /b 1 )
)

rem ---- web UI: bundle web/ -> src/server/webui_html.h ----
if exist "%ROOT%web\index.html" (
  python "%ROOT%tools\build_webui.py"
  if errorlevel 1 ( echo [build] build_webui failed & exit /b 1 )
)

rem ---- C++ ----
rem Pass source list via response file to stay under cmd.exe's 8191-char limit.
set "RSP=%BUILD%\sources.rsp"
if exist "%RSP%" del /f /q "%RSP%"
for %%f in ("%ROOT%src\*.cpp") do echo "%%~f">>"%RSP%"
for %%f in ("%ROOT%src\model\*.cpp") do if exist "%%~f" echo "%%~f">>"%RSP%"
for %%f in ("%ROOT%src\server\*.cpp") do if exist "%%~f" echo "%%~f">>"%RSP%"
for %%f in ("%ROOT%src\vk\*.cpp") do if exist "%%~f" echo "%%~f">>"%RSP%"

cl /nologo /std:c++20 /O2 /Ob3 /Oi /Ot /GL /EHsc /MT /W3 /MP /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /utf-8 ^
  /I"%ROOT%src" /I"%ROOT%third_party" /I"%VULKAN_SDK%\Include" /I"%BUILD%" ^
  /Fo:"%BUILD%\\" /Fd:"%BUILD%\aultrai.pdb" ^
  @"%RSP%" /Fe:"%OUT%" ^
  /link /LTCG /LIBPATH:"%VULKAN_SDK%\Lib" vulkan-1.lib ws2_32.lib winhttp.lib windowscodecs.lib mfplat.lib mfreadwrite.lib mfuuid.lib psapi.lib shell32.lib user32.lib comdlg32.lib ole32.lib uuid.lib pdh.lib dxgi.lib advapi32.lib gdi32.lib /SUBSYSTEM:CONSOLE

if errorlevel 1 ( echo [build] FAILED & exit /b 1 )
echo [build] OK - %OUT%

rem ---- release folder: one exe + an optional loader fallback + checksums ----
rem The exe loads vulkan-1.dll at start. Windows searches the application
rem directory first, so shipping "vulkan-1.dll" here would SHADOW the newer
rem loader installed by the graphics driver. Ship it as
rem "vulkan-1-fallback.dll" instead: the driver's loader is used normally, and
rem the fallback is renamed by hand only on a machine that has none. The loader
rem is not the performance layer - the driver (ICD) does the work.
if not exist "%ROOT%release" mkdir "%ROOT%release"
del /f /q "%ROOT%release\aultrai.exe" "%ROOT%release\VERSION.txt" "%ROOT%release\SHA256SUMS.txt" >nul 2>&1
copy /y "%OUT%" "%ROOT%release\aultrai.exe" >nul
set "VK_DLL="
if exist "%VULKAN_SDK%\Bin\vulkan-1.dll" set "VK_DLL=%VULKAN_SDK%\Bin\vulkan-1.dll"
if not defined VK_DLL if exist "%SystemRoot%\System32\vulkan-1.dll" set "VK_DLL=%SystemRoot%\System32\vulkan-1.dll"
if defined VK_DLL (
  copy /y "%VK_DLL%" "%ROOT%release\vulkan-1-fallback.dll" >nul
  echo [build] release: loader fallback from %VK_DLL% (driver loader preferred)
) else (
  echo [build] release: no vulkan-1.dll found - the exe will use the driver's loader
)
> "%ROOT%release\VERSION.txt" echo aultrai %BUILD_VER%
>> "%ROOT%release\VERSION.txt" echo build %BUILD_NO%
>> "%ROOT%release\VERSION.txt" echo %BUILD_STAMP%
rem Pin PSModulePath: an inherited PowerShell 7 module path makes Windows
rem PowerShell 5.1 unable to autoload Microsoft.PowerShell.Utility (Get-FileHash).
powershell -NoProfile -Command "$env:PSModulePath='%SystemRoot%\System32\WindowsPowerShell\v1.0\Modules'; (Get-FileHash '%ROOT%release\aultrai.exe' -Algorithm SHA256).Hash.ToLower() + '  aultrai.exe' | Out-File -Encoding ascii '%ROOT%release\SHA256SUMS.txt'"
echo [build] release folder: %ROOT%release
rem ---- optional local sandbox folder: update exe only if folder already exists ----
set "SANDBOX=%ROOT%sandbox"
if exist "%SANDBOX%" (
  if exist "%SANDBOX%\aultrai.exe" (
    del /f /q "%SANDBOX%\aultrai.exe"
    if exist "%SANDBOX%\aultrai.exe" (
      echo [build] sandbox: failed to delete %SANDBOX%\aultrai.exe (is it running?)
      exit /b 1
    )
  )
  copy /y "%ROOT%release\aultrai.exe" "%SANDBOX%\aultrai.exe" >nul
  if errorlevel 1 ( echo [build] sandbox copy FAILED & exit /b 1 )
  echo [build] sandbox exe updated: %SANDBOX%\aultrai.exe
)
