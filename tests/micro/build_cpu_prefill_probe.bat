@echo off
rem Standalone CPU prefill probe: AVX-512 Q4_K/Q6_K dot throughput on the real
rem MoE expert shapes. No engine, no Vulkan, no GPU. Builds one exe.
setlocal
cd /d "%~dp0..\.."
set "ROOT=%CD%"
set "BUILD=%ROOT%\build"

for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR ( echo [cpu-probe] VS with VC tools not found & exit /b 1 )
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
where cl >nul 2>&1 || ( echo [cpu-probe] cl missing after vcvars & exit /b 1 )
if not exist "%BUILD%\micro" mkdir "%BUILD%\micro"

cl /nologo /std:c++20 /O2 /Ob3 /Oi /Ot /EHsc /W3 /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /utf-8 /arch:AVX512 ^
  /Fo"%BUILD%\micro\\" ^
  "%ROOT%\tests\micro\cpu_prefill_probe.cpp" ^
  /link /OUT:"%BUILD%\micro\cpu_prefill_probe.exe" >"%BUILD%\micro\cpu_probe_build.log" 2>&1
if errorlevel 1 (
  echo [cpu-probe] BUILD FAILED:
  findstr /C:"error" "%BUILD%\micro\cpu_probe_build.log"
  exit /b 1
)
echo [cpu-probe] OK - %BUILD%\micro\cpu_prefill_probe.exe
