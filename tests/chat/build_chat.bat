@echo off
rem Chat-template render test build: links tokenizer + GGUF + JSON only.
rem No Vulkan/GPU/server. Run via tests\chat\run_chat.ps1 or directly.
setlocal enabledelayedexpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%"
set "BUILD=%ROOT%\build"

for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR ( echo [chat] VS with VC tools not found & exit /b 1 )
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
where cl >nul 2>&1 || ( echo [chat] cl missing after vcvars & exit /b 1 )

if not exist "%BUILD%\chat" mkdir "%BUILD%\chat"

cl /nologo /std:c++20 /O2 /Ob3 /Oi /Ot /EHsc /W3 /MP /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /utf-8 ^
  /I"%ROOT%\src" /I"%ROOT%\third_party" ^
  /Fo"%BUILD%\chat\\" ^
  "%ROOT%\tests\chat\chat_render_test.cpp" "%ROOT%\src\tokenizer.cpp" ^
  "%ROOT%\src\gguf.cpp" "%ROOT%\src\server\json.cpp" "%ROOT%\src\server\tools.cpp" ^
  /link /OUT:"%BUILD%\chat\chat_render_test.exe" >"%BUILD%\chat\build.log" 2>&1
if errorlevel 1 (
  echo [chat] BUILD FAILED:
  findstr /C:"error" "%BUILD%\chat\build.log"
  exit /b 1
)
echo [chat] OK - %BUILD%\chat\chat_render_test.exe
