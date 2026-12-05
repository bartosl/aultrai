@echo off
setlocal enabledelayedexpansion
set ROOT=%~dp0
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

rem ---- shaders: compile .comp -> .spv -> embedded header ----
if exist "%ROOT%src\vk\kernels\*.comp" (
  if not exist "%BUILD%\spv" mkdir "%BUILD%\spv"
  for %%f in ("%ROOT%src\vk\kernels\*.comp") do (
    "%GLSLC%" --target-env=vulkan1.3 -O "%%~f" -o "%BUILD%\spv\%%~nf.spv"
    if errorlevel 1 ( echo [build] shader failed: %%~nf & exit /b 1 )
  )
  python "%ROOT%tools\embed_spv.py" "%BUILD%\spv" "%BUILD%\shaders_spv.h"
  if errorlevel 1 ( echo [build] embed_spv failed & exit /b 1 )
)

rem ---- web UI: bundle web/ -> src/server/webui_html.h ----
if exist "%ROOT%web\index.html" (
  python "%ROOT%tools\build_webui.py"
  if errorlevel 1 ( echo [build] build_webui failed & exit /b 1 )
)

rem ---- C++ ----
set "SRCS="
for %%f in ("%ROOT%src\*.cpp") do set "SRCS=!SRCS! "%%~f""
for %%f in ("%ROOT%src\model\*.cpp") do if exist "%%~f" set "SRCS=!SRCS! "%%~f""
for %%f in ("%ROOT%src\server\*.cpp") do if exist "%%~f" set "SRCS=!SRCS! "%%~f""
for %%f in ("%ROOT%src\vk\*.cpp") do if exist "%%~f" set "SRCS=!SRCS! "%%~f""

cl /nologo /std:c++20 /O2 /Ob3 /Oi /Ot /GL /EHsc /MT /W3 /MP /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /utf-8 ^
  /I"%ROOT%src" /I"%ROOT%third_party" /I"%VULKAN_SDK%\Include" /I"%BUILD%" ^
  /Fo:"%BUILD%\\" /Fd:"%BUILD%\aultrai.pdb" ^
  %SRCS% /Fe:"%OUT%" ^
  /link /LTCG /LIBPATH:"%VULKAN_SDK%\Lib" vulkan-1.lib ws2_32.lib winhttp.lib psapi.lib shell32.lib user32.lib comdlg32.lib ole32.lib uuid.lib /SUBSYSTEM:CONSOLE

if errorlevel 1 ( echo [build] FAILED & exit /b 1 )
echo [build] OK - %OUT%

