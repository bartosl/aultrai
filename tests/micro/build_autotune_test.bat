@echo off
rem PERF-AUTOTUNE CPU unit test: pure selection + cache, no Vulkan.
setlocal enabledelayedexpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%"
set "BUILD=%ROOT%\build"

for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR ( echo [autotune] VS with VC tools not found & exit /b 1 )
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
where cl >nul 2>&1 || ( echo [autotune] cl missing after vcvars & exit /b 1 )

if not exist "%BUILD%\micro" mkdir "%BUILD%\micro"
cl /nologo /std:c++20 /O2 /EHsc /W3 /MP /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /utf-8 ^
  /I"%ROOT%\src" /Fo"%BUILD%\micro\\" ^
  "%ROOT%\tests\micro\autotune_test.cpp" "%ROOT%\src\model\autotune.cpp" ^
  /link /OUT:"%BUILD%\micro\autotune_test.exe" >"%BUILD%\micro\autotune_build.log" 2>&1
if errorlevel 1 (
  echo [autotune] BUILD FAILED:
  findstr /C:"error" "%BUILD%\micro\autotune_build.log"
  exit /b 1
)
echo [autotune] OK - %BUILD%\micro\autotune_test.exe
