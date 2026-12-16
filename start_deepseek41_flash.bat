@echo off
setlocal
cd /d "%~dp0"
REM Launch DeepSeek-V4.1-Flash (182.7 GB GGUF, 6 shards + the Engram shard).
REM The resident weights stay in RAM; the 192 experts stream from the SSD.
REM Override through the environment, e.g.: set DS41_CTX=4096
if not defined DS41_MODEL set "DS41_MODEL=llm\deepseekV4.1-flash\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf"
if not defined DS41_EXE set "DS41_EXE=%~dp0aultrai.exe"
if not defined DS41_CTX set "DS41_CTX=60000"
if not defined DS41_PORT set "DS41_PORT=8080"

if not exist "%DS41_EXE%" if exist "%~dp0release\aultrai.exe" set "DS41_EXE=%~dp0release\aultrai.exe"
if not exist "%DS41_EXE%" (
    echo Engine not found: "%DS41_EXE%"
    echo Put aultrai.exe next to this script or set DS41_EXE=full\path\aultrai.exe
    exit /b 1
)
if not exist "%DS41_MODEL%" (
    echo [DeepSeek-V4.1-Flash] Model GGUF not found: "%DS41_MODEL%"
    echo Download a DeepSeek-V4.1-Flash-1017 GGUF - pick the quantization you want:
    echo   https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF
    echo   https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF
    echo Download ALL split shards and the Engram shard into the same folder - the Engram part auto-attaches.
    echo Save the first shard as llm\deepseekV4.1-flash\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf or set DS41_MODEL=full\path\model-00001-of-00006.gguf
    exit /b 1
)

echo model: %DS41_MODEL%
echo ctx:   %DS41_CTX%   ui/api: http://127.0.0.1:%DS41_PORT%/
"%DS41_EXE%" --model "%DS41_MODEL%" --ctx %DS41_CTX% --serve --port %DS41_PORT% %*
