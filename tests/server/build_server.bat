@echo off
rem Server chat integration test build (INK-040): tokenizer + JSON + parser + SSE
rem chunk only. No Vulkan/GPU/engine. Run via tests\server\run_server.ps1.
setlocal enabledelayedexpansion
cd /d "%~dp0..\.."
set "ROOT=%CD%"
set "BUILD=%ROOT%\build"

for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR ( echo [server] VS with VC tools not found & exit /b 1 )
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
where cl >nul 2>&1 || ( echo [server] cl missing after vcvars & exit /b 1 )

if not exist "%BUILD%\server" mkdir "%BUILD%\server"

cl /nologo /std:c++20 /O2 /Ob3 /Oi /Ot /EHsc /W3 /MP /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /utf-8 ^
  /I"%ROOT%\src" /I"%ROOT%\third_party" ^
  /Fo"%BUILD%\server\\" ^
  "%ROOT%\tests\server\server_chat_test.cpp" "%ROOT%\tests\server\sampling_defaults_test.cpp" ^
  "%ROOT%\tests\server\prefix_reuse_test.cpp" "%ROOT%\tests\server\ctx_budget_test.cpp" ^
  "%ROOT%\tests\server\sched_test.cpp" "%ROOT%\tests\server\reason_budget_test.cpp" ^
  "%ROOT%\src\tokenizer.cpp" ^
  "%ROOT%\src\gguf.cpp" "%ROOT%\src\platform_win.cpp" "%ROOT%\src\server\json.cpp" "%ROOT%\src\server\tools.cpp" ^
  "%ROOT%\src\server\chat_msg.cpp" "%ROOT%\src\server\oai_chunk.cpp" ^
  "%ROOT%\src\server\prefix_reuse.cpp" "%ROOT%\src\server\schedule.cpp" "%ROOT%\src\server\schedule_cron.cpp" "%ROOT%\src\server\profile.cpp" ^
  "%ROOT%\src\model\sampling_defaults.cpp" "%ROOT%\src\model\fit_plan.cpp" ^
  /link /OUT:"%BUILD%\server\server_chat_test.exe" winhttp.lib shell32.lib ole32.lib comdlg32.lib user32.lib gdi32.lib >"%BUILD%\server\build.log" 2>&1
if errorlevel 1 (
  echo [server] BUILD FAILED:
  findstr /C:"error" "%BUILD%\server\build.log"
  exit /b 1
)
echo [server] OK - %BUILD%\server\server_chat_test.exe
