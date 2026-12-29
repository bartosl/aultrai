@echo off
setlocal enabledelayedexpansion
set ROOT=%~dp0
cd /d "%ROOT%"
set BUILD=%ROOT%build
if not exist "%BUILD%" mkdir "%BUILD%"

set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VCVARS%" (
  for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
  if defined VSDIR set "VCVARS=!VSDIR!\VC\Auxiliary\Build\vcvars64.bat"
)
if not exist "%VCVARS%" ( echo [test] vcvars64.bat not found & exit /b 1 )
call "%VCVARS%" >nul 2>&1
if errorlevel 1 ( echo [test] vcvars failed & exit /b 1 )

set "SRCS=%ROOT%tests\test_tool_runtime.cpp %ROOT%src\server\tool_runtime.cpp %ROOT%src\server\tools.cpp %ROOT%src\server\chat_msg.cpp %ROOT%src\server\model_caps.cpp %ROOT%src\server\image_input.cpp %ROOT%src\server\json.cpp %ROOT%src\tokenizer.cpp"
if exist "%ROOT%src\common.cpp" set "SRCS=%SRCS% %ROOT%src\common.cpp"
if exist "%ROOT%src\gguf.cpp" set "SRCS=%SRCS% %ROOT%src\gguf.cpp"
if exist "%ROOT%src\platform_win.cpp" set "SRCS=%SRCS% %ROOT%src\platform_win.cpp"

cl /nologo /std:c++20 /O2 /EHsc /MT /W3 /D_CRT_SECURE_NO_WARNINGS /utf-8 ^
  /I"%ROOT%src" /I"%ROOT%third_party" /I"%BUILD%" ^
  /Fo:"%BUILD%\test_" ^
  %SRCS% /Fe:"%BUILD%\test_tool_runtime.exe" ^
  /link winhttp.lib windowscodecs.lib mfplat.lib mfreadwrite.lib mfuuid.lib ole32.lib uuid.lib psapi.lib shell32.lib user32.lib comdlg32.lib pdh.lib dxgi.lib advapi32.lib gdi32.lib

if errorlevel 1 ( echo [test] COMPILE FAILED & exit /b 1 )
"%BUILD%\test_tool_runtime.exe"
if errorlevel 1 ( echo [test] TESTS FAILED & exit /b 1 )
echo [test] ALL PASSED!
