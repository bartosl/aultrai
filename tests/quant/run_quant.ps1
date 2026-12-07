# Builds and runs the INK-005 quant codec test (IQ4_NL known blocks, Q2_0
# regression, and the 15-type Inkling GGUF audit with no external dequantizer).
param(
  [string]$Model = "C:\RSI\llm\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)

& (Join-Path $PSScriptRoot "build_quant.bat")
if ($LASTEXITCODE -ne 0) { exit 1 }

$exe = Join-Path $root "build\quant\quant_test.exe"
& $exe $Model
exit $LASTEXITCODE
