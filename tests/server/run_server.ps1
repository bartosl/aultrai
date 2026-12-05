# Builds and runs the server chat integration tests (INK-040).
# Usage:
#   pwsh tests\server\run_server.ps1
#   pwsh tests\server\run_server.ps1 -Model C:\path\to\Inkling.gguf
param(
  [string]$Model = "C:\RSI\llm\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
  [string]$Cases = ""
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)

& (Join-Path $PSScriptRoot "build_server.bat")
if ($LASTEXITCODE -ne 0) { exit 1 }

if ($Cases -eq "") { $Cases = Join-Path $root "tests\reference\inkling\chat-cases.json" }
$exe = Join-Path $root "build\server\server_chat_test.exe"
& $exe $Model $Cases
exit $LASTEXITCODE
