@echo off
setlocal
cd /d "%~dp0"
REM Qwen4-35B-A3B (ISTA-DASLab GSQ-RCO) + Engram/PLE shard.
REM The mmproj-*.gguf is auto-discovered NEXT TO THE MODEL, so keep the model,
REM the engram shard and mmproj-*.gguf in the same folder (here: llm\).
REM Only one Aultrai server can run at a time: stop the other one first.
if not defined QWEN4_MODEL set "QWEN4_MODEL=llm\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
if not defined QWEN4_PLE set "QWEN4_PLE=llm\Qwen4-35B-A3B-engram-IQ4_NL.gguf"
if not defined QWEN4_EXE set "QWEN4_EXE=%~dp0aultrai.exe"
if not defined QWEN4_CTX set "QWEN4_CTX=64000"
if not defined QWEN4_PORT set "QWEN4_PORT=8080"

if not exist "%QWEN4_EXE%" if exist "%~dp0release\aultrai.exe" set "QWEN4_EXE=%~dp0release\aultrai.exe"
if not exist "%QWEN4_EXE%" (
    echo Engine not found: "%QWEN4_EXE%"
    exit /b 1
)
if not exist "%QWEN4_MODEL%" (
    echo Model not found: "%QWEN4_MODEL%"
    echo Set QWEN4_MODEL=full\path\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
    exit /b 1
)
if not exist "%QWEN4_PLE%" (
    echo Engram shard not found: "%QWEN4_PLE%"
    echo Set QWEN4_PLE=full\path\Qwen4-35B-A3B-engram-IQ4_NL.gguf
    exit /b 1
)

echo model: %QWEN4_MODEL%
echo ple:   %QWEN4_PLE%
echo ctx:   %QWEN4_CTX%   ui/api: http://127.0.0.1:%QWEN4_PORT%/
"%QWEN4_EXE%" --model "%QWEN4_MODEL%" --ple "%QWEN4_PLE%" --ctx %QWEN4_CTX% --temp 0.3 --serve --port %QWEN4_PORT% %*
