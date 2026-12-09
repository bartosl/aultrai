@echo off
rem Incremental iteration build (CMake + Visual Studio generator).
rem For release artifacts use build.bat (LTCG + static CRT + embedded assets are
rem the same, but build.bat also cleans everything and takes 3-4 minutes).
rem
rem   build_inc.bat            -> build and copy to .\aultrai.exe
rem   build_inc.bat --no-copy   -> build only
setlocal enabledelayedexpansion
set ROOT=%~dp0
cd /d "%ROOT%"
if "%VULKAN_SDK%"=="" set "VULKAN_SDK=C:\VulkanSDK\1.4.363.0"
where cmake >nul 2>&1 || ( echo [inc] cmake not found & exit /b 1 )

rem ---- version stamp, same fields as build.bat ----------------------------
set "BUILD_NO=0"
for /f "usebackq delims=" %%i in (`git rev-list --count HEAD 2^>nul`) do set "BUILD_NO=%%i"
set "BUILD_STAMP="
for /f "usebackq delims=" %%i in (`powershell -NoProfile -Command "Get-Date -Format 'yyyy-MM-dd HH:mm:ss'"`) do set "BUILD_STAMP=%%i"
if not defined BUILD_STAMP set "BUILD_STAMP=%DATE% %TIME%"
set "BUILD_VER="
for /f "usebackq delims=" %%i in (`git describe --tags --match "v*" --always --dirty 2^>nul`) do set "BUILD_VER=%%i"
if not defined BUILD_VER set "BUILD_VER=dev"

set "BIN=%ROOT%build\windows-msvc"
if not exist "%BIN%" mkdir "%BIN%"
> "%BIN%\build_id.h" echo #pragma once
>> "%BIN%\build_id.h" echo #define AULTRAI_BUILD_NO %BUILD_NO%
>> "%BIN%\build_id.h" echo #define AULTRAI_BUILD_STAMP "%BUILD_STAMP%"
>> "%BIN%\build_id.h" echo #define AULTRAI_VERSION "%BUILD_VER%"

rem ---- configure once, then incremental build ------------------------------
if not exist "%BIN%\CMakeCache.txt" (
  echo [inc] configuring windows-msvc
  cmake --preset windows-msvc || ( echo [inc] configure failed & exit /b 1 )
)
cmake --build "%BIN%" --config Release --parallel
if errorlevel 1 ( echo [inc] BUILD FAILED & exit /b 1 )

if /i "%~1"=="--no-copy" (
  echo [inc] OK - %BIN%\Release\aultrai.exe
  exit /b 0
)
copy /y "%BIN%\Release\aultrai.exe" "%ROOT%aultrai.exe" >nul
if errorlevel 1 ( echo [inc] copy failed & exit /b 1 )
echo [inc] OK - %ROOT%aultrai.exe
