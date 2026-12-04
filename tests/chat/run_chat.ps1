# Builds and runs the Inkling chat-template render test (C1-C6 + edge cases).
# Usage:
#   pwsh tests\chat\run_chat.ps1
#   pwsh tests\chat\run_chat.ps1 -Model C:\path\to\Inkling.gguf
param(
  [string]$Model = "C:\RSI\llm\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
  [string]$Cases = ""
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)

& (Join-Path $PSScriptRoot "build_chat.bat")
if ($LASTEXITCODE -ne 0) { exit 1 }

if ($Cases -eq "") { $Cases = Join-Path $root "tests\reference\inkling\chat-cases.json" }
$exe = Join-Path $root "build\chat\chat_render_test.exe"
& $exe $Model $Cases
exit $LASTEXITCODE
