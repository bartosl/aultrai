@echo off
setlocal
cd /d "%~dp0"
REM MiniCPM5-15B-A2.5B + DSpark draft (llm\mini\).
REM The draft file is auto-discovered NEXT TO THE MODEL when --draft is omitted;
REM keep the draft in the same folder as the model (here: llm\mini\).
if not defined MINI_MODEL set "MINI_MODEL=llm\mini\minicpm5-15b-a2.5b-q4_k_m.gguf"
if not defined MINI_DRAFT set "MINI_DRAFT=llm\mini\minicpm5-dspark-draft.gguf"
if not defined MINI_EXE set "MINI_EXE=%~dp0aultrai.exe"
if not defined MINI_CTX set "MINI_CTX=16384"
if not defined MINI_PORT set "MINI_PORT=8080"

if not exist "%MINI_EXE%" if exist "%~dp0release\aultrai.exe" set "MINI_EXE=%~dp0release\aultrai.exe"
if not exist "%MINI_EXE%" (
    echo Engine not found: "%MINI_EXE%"
    exit /b 1
)
if not exist "%MINI_MODEL%" (
    echo Model not found: "%MINI_MODEL%"
    echo Set MINI_MODEL=full\path\minicpm5-15b-a2.5b-q4_k_m.gguf
    exit /b 1
)
if not exist "%MINI_DRAFT%" (
    echo Draft not found: "%MINI_DRAFT%"
    echo Set MINI_DRAFT=full\path\minicpm5-dspark-draft.gguf
    exit /b 1
)

echo model: %MINI_MODEL%
echo draft: %MINI_DRAFT%
echo ctx:   %MINI_CTX%   ui/api: http://127.0.0.1:%MINI_PORT%/
"%MINI_EXE%" --model "%MINI_MODEL%" --draft "%MINI_DRAFT%" --ctx %MINI_CTX% --serve --port %MINI_PORT% %*
