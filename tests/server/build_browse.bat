@echo off
rem Build the /api/browse unit tests. No Vulkan/GPU/engine.
setlocal
cd /d "%~dp0..\.."
set "ROOT=%CD%"
set "BUILD=%ROOT%\build"

for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR ( echo [browse] VS with VC tools not found & exit /b 1 )
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
where cl >nul 2>&1 || ( echo [browse] cl missing after vcvars & exit /b 1 )

if not exist "%BUILD%\server" mkdir "%BUILD%\server"

cl /nologo /std:c++20 /O2 /EHsc /W3 /MP /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /utf-8 ^
  /I"%ROOT%\src" ^
  /Fo"%BUILD%\server\\" ^
  "%ROOT%\tests\server\browse_test.cpp" "%ROOT%\src\server\browse.cpp" "%ROOT%\src\server\json.cpp" ^
  /link /OUT:"%BUILD%\server\browse_test.exe" >"%BUILD%\server\browse_build.log" 2>&1
if errorlevel 1 (
  echo [browse] BUILD FAILED:
  findstr /C:"error" "%BUILD%\server\browse_build.log"
  exit /b 1
)
echo [browse] OK - %BUILD%\server\browse_test.exe
