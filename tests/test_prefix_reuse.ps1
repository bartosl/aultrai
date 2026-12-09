# MCP5-PX1 server-level check: two identical chat requests must produce the same
# answer text, and with AULTRAI_PREFIX_REUSE=1 the second prompt may skip the
# shared prefix. Needs the GPU and a real model; NOT part of the cheap per-change
# gate (the pure LCP/floor logic is covered by tests\server --unit-only).
#
# Usage:
#   pwsh tests\test_prefix_reuse.ps1 -Model C:\llm\qwen2.5-coder-1.7b-q4_k_m.gguf
#   pwsh tests\test_prefix_reuse.ps1 -Exe .\aultrai.exe -Model <gguf> -Port 8795
param(
  [string]$Exe = "",
  [string]$Model = "",
  [int]$Port = 8795
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
if ($Exe -eq "") { $Exe = Join-Path $root "aultrai.exe" }
if (-not (Test-Path $Exe)) { Write-Host "[prefix] missing exe: $Exe"; exit 1 }
if ($Model -eq "" -or -not (Test-Path $Model)) {
  Write-Host "[prefix] missing model (pass -Model); skipped"
  exit 2
}

$url = "http://127.0.0.1:$Port"
$log = Join-Path $env:TEMP "prefix_reuse_$Port.log"
Remove-Item $log, "$log.err" -ErrorAction SilentlyContinue
$env:AULTRAI_PREFIX_REUSE = "1"
$proc = Start-Process -FilePath $Exe `
  -ArgumentList @("--serve", "--no-open", "--model", $Model, "--ctx", "4096", "--port", "$Port") `
  -RedirectStandardOutput $log -RedirectStandardError "$log.err" -PassThru -WindowStyle Hidden
Remove-Item Env:AULTRAI_PREFIX_REUSE -ErrorAction SilentlyContinue

try {
  $info = $null
  for ($i = 0; $i -lt 2400; $i++) { # ~10 min ceiling for a real load
    try { $info = Invoke-RestMethod -Uri "$url/api/info" -TimeoutSec 5 } catch { $info = $null }
    if ($info -and $info.model) { break }
    Start-Sleep -Milliseconds 250
  }
  if (-not $info -or -not $info.model) { throw "[prefix] server/model did not come up" }

  # ~540 words, comfortably above the 512-token prefill chunk on most tokenizers.
  $filler = ("The quick brown fox jumps over the lazy dog. " * 60)
  $messages = @(@{ role = "user"; content = "$filler Reply with the single word OK." })
  $body = @{
    messages    = $messages
    temperature = 0
    max_tokens  = 8
    stream      = $false
    seed        = 1234
  } | ConvertTo-Json -Depth 8

  $r1 = Invoke-RestMethod -Uri "$url/v1/chat/completions" -Method Post `
        -ContentType "application/json" -Body $body -TimeoutSec 600
  $r2 = Invoke-RestMethod -Uri "$url/v1/chat/completions" -Method Post `
        -ContentType "application/json" -Body $body -TimeoutSec 600

  $t1 = $r1.choices[0].message.content
  $t2 = $r2.choices[0].message.content
  # aultrai.prompt_tokens is the tokens actually prefilled (the suffix on a hit);
  # usage.prompt_tokens is the full prompt length.
  $p1 = $r1.aultrai.prompt_tokens
  $p2 = $r2.aultrai.prompt_tokens
  Write-Host "[prefix] turn1 prompt=$($r1.usage.prompt_tokens) prefill=$p1 text='$t1'"
  Write-Host "[prefix] turn2 prompt=$($r2.usage.prompt_tokens) prefill=$p2 text='$t2'"

  if ($t1 -ne $t2) { throw "[prefix] identical prompts produced different text" }
  if ($r1.usage.prompt_tokens -ne $r2.usage.prompt_tokens) {
    throw "[prefix] prompt token count changed between identical requests"
  }
  $hit = Select-String -Path $log, "$log.err" -Pattern '\[prefix\] reuse' -ErrorAction SilentlyContinue |
         Select-Object -First 1
  if ($hit) {
    Write-Host "[prefix] cache hit: $($hit.Line.Trim())"
    if ($p2 -ge $p1) { throw "[prefix] reused prefix did not lower the second prefill" }
  } else {
    Write-Host "[prefix] no cache line (prompt < one chunk or ineligible arch); text equality still proven"
  }
  Write-Host "[prefix] PASS"
  exit 0
} finally {
  try { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue } catch {}
  try { Wait-Process -Id $proc.Id -Timeout 15 -ErrorAction SilentlyContinue } catch {}
}
