# Compares our tokenizer against llama-tokenize for a set of tricky strings.
# Prompts live in prompts.json (UTF-8) to keep this script pure ASCII.
$ErrorActionPreference = "SilentlyContinue"
$root = Split-Path -Parent $PSScriptRoot
$model = Join-Path $root "models\Qwen3-0.6B-Q8_0.gguf"
$ours = Join-Path $root "aultrai.exe"
$llama = Join-Path $root "bench\llamacpp\llama-tokenize.exe"

$json = [IO.File]::ReadAllText((Join-Path $PSScriptRoot "prompts.json"), [Text.Encoding]::UTF8)
$prompts = $json | ConvertFrom-Json

function Get-LlamaIds([string]$text) {
  $out = & $llama -m $model -p $text 2>$null
  $ids = @()
  foreach ($line in $out) {
    if ($line -match '^\s*(\d+)\s*->') { $ids += [int]$Matches[1] }
  }
  return ,$ids
}

function Get-OursIds([string]$text) {
  $out = & $ours --tokenize $text 2>$null
  foreach ($line in $out) {
    if ($line -match '^ids:(.*)$') {
      $parts = $Matches[1].Trim()
      if ($parts -eq "") { return ,@() }
      return ,($parts -split '\s+' | ForEach-Object { [int]$_ })
    }
  }
  return ,@()
}

$fail = 0
$i = 0
foreach ($p in $prompts) {
  $i++
  $a = Get-LlamaIds $p
  $b = Get-OursIds $p
  $ok = ($a.Count -eq $b.Count)
  if ($ok) { for ($k = 0; $k -lt $a.Count; $k++) { if ($a[$k] -ne $b[$k]) { $ok = $false; break } } }
  $label = $p -replace "`n", "\n"
  if ($label.Length -gt 42) { $label = $label.Substring(0, 42) }
  if ($ok) {
    Write-Host ("[ OK ] #{0,-2} n={1,-3} {2}" -f $i, $a.Count, $label)
  } else {
    $fail++
    Write-Host ("[FAIL] #{0} llama({1})={2}" -f $i, $a.Count, ($a -join ","))
    Write-Host ("           ours({0})={1}" -f $b.Count, ($b -join ","))
    Write-Host ("           prompt: {0}" -f $label)
  }
}
Write-Host ""
if ($fail -eq 0) { Write-Host "TOKENIZER: ALL $i PROMPTS MATCH" -ForegroundColor Green; exit 0 }
Write-Host "TOKENIZER: $fail/$i MISMATCH" -ForegroundColor Red
exit 1
