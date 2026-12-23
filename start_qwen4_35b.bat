@echo off
setlocal
cd /d "%~dp0"
REM Qwen4-35B-A3B (ISTA-DASLab GSQ-RCO) + Engram/PLE shard.
REM The mmproj-*.gguf is auto-discovered NEXT TO THE MODEL, so keep the model,
REM the engram shard and mmproj-*.gguf in the same folder (here: llm\).
REM Only one Aultrai server can run at a time: stop the other one first.
if not defined QWEN4_MODEL set "QWEN4_MODEL=c:\llm\qwen4\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
if not defined QWEN4_PLE set "QWEN4_PLE=c:\llm\qwen4\Qwen4-35B-A3B-engram-IQ4_NL.gguf"
if not defined QWEN4_EXE set "QWEN4_EXE=%~dp0aultrai.exe"
if not defined QWEN4_CTX set "QWEN4_CTX=64000"
if not defined QWEN4_PORT set "QWEN4_PORT=8080"
rem HNL path for qwen4 is opt-in in the engine (AULTRAI_QWEN4_HNL, default off);
rem the perf experiments run with it on, so the server does too.
if not defined AULTRAI_QWEN4_HNL set "AULTRAI_QWEN4_HNL=1"

if not exist "%QWEN4_EXE%" if exist "%~dp0release\aultrai.exe" set "QWEN4_EXE=%~dp0release\aultrai.exe"
if not exist "%QWEN4_EXE%" (
    echo Engine not found: "%QWEN4_EXE%"
    exit /b 1
)
if not exist "%QWEN4_MODEL%" (
    echo [Qwen4-35B-A3B] Model GGUF not found: "%QWEN4_MODEL%"
    echo Download a Qwen4-35B-A3B GGUF - pick the quantization you want:
    echo   https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF
    echo   https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
    echo Download ALL split parts -00001-of-00002 and -00002-of-00002 into the same folder.
    echo Save the first shard as llm\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf or set QWEN4_MODEL=full\path\model-00001-of-00002.gguf
    exit /b 1
)
if not exist "%QWEN4_PLE%" (
    echo [Qwen4-35B-A3B] Engram/PLE shard not found: "%QWEN4_PLE%"
    echo Download Qwen4-35B-A3B-engram-IQ4_NL.gguf_file from:
    echo   https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/engram
    echo Save it as llm\Qwen4-35B-A3B-engram-IQ4_NL.gguf or set QWEN4_PLE=full\path\engram.gguf
    exit /b 1
)

echo model: %QWEN4_MODEL%
echo ple:   %QWEN4_PLE%
echo ctx:   %QWEN4_CTX%   ui/api: http://127.0.0.1:%QWEN4_PORT%/
"%QWEN4_EXE%" --model "%QWEN4_MODEL%" --ple "%QWEN4_PLE%" --ctx %QWEN4_CTX% --temp 0.3 --serve --port %QWEN4_PORT% %*
