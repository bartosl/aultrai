@echo off
setlocal
cd /d "%~dp0"
REM Muse Glimmer 30B + DFlash draft (llm\muse-glimmer\).
REM The draft file is auto-discovered NEXT TO THE MODEL when --draft is omitted;
REM keep the draft in the same folder as the model (here: llm\muse-glimmer\).
if not defined MUSE_MODEL set "MUSE_MODEL=llm\muse-glimmer\Muse-Glimmer-30B-IQ2_XXS.gguf"
if not defined MUSE_DRAFT set "MUSE_DRAFT=llm\muse-glimmer\dflash-Muse-Glimmer-30B-Q4_0.gguf"
if not defined MUSE_EXE set "MUSE_EXE=%~dp0aultrai.exe"
if not defined MUSE_CTX set "MUSE_CTX=16384"
if not defined MUSE_PORT set "MUSE_PORT=8080"

if not exist "%MUSE_EXE%" if exist "%~dp0release\aultrai.exe" set "MUSE_EXE=%~dp0release\aultrai.exe"
if not exist "%MUSE_EXE%" (
    echo Engine not found: "%MUSE_EXE%"
    echo Put aultrai.exe next to this script or set MUSE_EXE=full\path\aultrai.exe
    exit /b 1
)
if not exist "%MUSE_MODEL%" (
    echo [Muse Glimmer 30B] Model GGUF not found: "%MUSE_MODEL%"
    echo Download a Muse Glimmer 30B GGUF - pick the quantization you want:
    echo   https://huggingface.co/bartowski/Muse-Glimmer-30B-GGUF
    echo Save it as llm\muse-glimmer\Muse-Glimmer-30B-IQ2_XXS.gguf or set MUSE_MODEL=full\path\model.gguf
    exit /b 1
)
if not exist "%MUSE_DRAFT%" (
    echo [Muse Glimmer 30B] DFlash draft not found: "%MUSE_DRAFT%"
    echo Optional DFlash draft - download dflash-Muse-Glimmer-30B-Q4_0.gguf from:
    echo   https://huggingface.co/bartowski/Muse-Glimmer-30B-GGUF
    echo Save it as llm\muse-glimmer\dflash-Muse-Glimmer-30B-Q4_0.gguf or set MUSE_DRAFT=full\path\draft.gguf
    echo Launching without DFlash speculation.
    echo model: %MUSE_MODEL%
    echo ctx:   %MUSE_CTX%   ui/api: http://127.0.0.1:%MUSE_PORT%/
    "%MUSE_EXE%" --model "%MUSE_MODEL%" --ctx %MUSE_CTX% --serve --port %MUSE_PORT% %*
    exit /b %ERRORLEVEL%
)

echo model: %MUSE_MODEL%
echo draft: %MUSE_DRAFT%
echo ctx:   %MUSE_CTX%   ui/api: http://127.0.0.1:%MUSE_PORT%/
"%MUSE_EXE%" --model "%MUSE_MODEL%" --draft "%MUSE_DRAFT%" --ctx %MUSE_CTX% --serve --port %MUSE_PORT% %*
