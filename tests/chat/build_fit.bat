@echo off
rem Fit planner test build: pure C++, no Vulkan/GPU/model.
rem Run: tests\chat\build_fit.bat && build\chat\fit_plan_test.exe
setlocal enabledelayedexpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%"
set "BUILD=%ROOT%\build"

for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR ( echo [fit] VS with VC tools not found & exit /b 1 )
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
where cl >nul 2>&1 || ( echo [fit] cl missing after vcvars & exit /b 1 )

if not exist "%BUILD%\chat" mkdir "%BUILD%\chat"

cl /nologo /std:c++20 /O2 /EHsc /W3 /MP /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /utf-8 ^
  /I"%ROOT%\src" ^
  /Fo"%BUILD%\chat\\" ^
  "%ROOT%\tests\chat\fit_plan_test.cpp" "%ROOT%\src\model\fit_plan.cpp" ^
  /link /OUT:"%BUILD%\chat\fit_plan_test.exe" >"%BUILD%\chat\fit_build.log" 2>&1
if errorlevel 1 (
  echo [fit] BUILD FAILED:
  findstr /C:"error" "%BUILD%\chat\fit_build.log"
  exit /b 1
)
echo [fit] OK - %BUILD%\chat\fit_plan_test.exe
