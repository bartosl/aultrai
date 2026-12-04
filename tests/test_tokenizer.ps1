#requires -Version 7.5
# Compares our tokenizer against llama-tokenize for a set of tricky strings.
# Prompts live in prompts.json (UTF-8) to keep this script pure ASCII.
#
# Default mode (no switches): Qwen model vs llama-tokenize (unchanged).
# Inkling mode: `pwsh tests\test_tokenizer.ps1 -Inkling -Model <Inkling gguf> -Exe <exe>`
#   * runs the deterministic vectors in tokenizer-inkling-vectors.json
#   * smoke-compares all 20 prompts in tests\reference\inkling\tokenizer-prompts.json
#   * asserts the GGUF has no BOS (eos/bos/pad line of --info)
param(
  [string]$Model = "",
  [string]$Exe = "",
  [switch]$Inkling,
  [switch]$SkipFixtures
)

$ErrorActionPreference = "SilentlyContinue"
$root = Split-Path -Parent $PSScriptRoot
if ($Exe -eq "") { $Exe = Join-Path $root "aultrai.exe" }
$ours = $Exe
$llama = Join-Path $root "bench\llamacpp\llama-tokenize.exe"

function Get-OursIds([string]$text) {
  $out = & $ours --model $Model --tokenize $text 2>$null
  foreach ($line in $out) {
    if ($line -match '^ids:(.*)$') {
      $parts = $Matches[1].Trim()
      if ($parts -eq "") { return ,@() }
      return ,($parts -split '\s+' | ForEach-Object { [int]$_ })
    }
  }
  return ,@()
}

function Get-OursIdsFile([string]$path) {
  $out = & $ours --model $Model --tokenize-file $path 2>$null
  foreach ($line in $out) {
    if ($line -match '^ids:(.*)$') {
      $parts = $Matches[1].Trim()
      if ($parts -eq "") { return ,@() }
      return ,($parts -split '\s+' | ForEach-Object { [int]$_ })
    }
  }
  return ,@()
}

function Test-IdsEqual($a, $b) {
  if ($a.Count -ne $b.Count) { return $false }
  for ($k = 0; $k -lt $a.Count; $k++) { if ($a[$k] -ne $b[$k]) { return $false } }
  return $true
}

function Show-IdsMismatch([string]$label, $ref, $oursIds) {
  Write-Host ("[FAIL] {0}" -f $label)
  Write-Host ("           ref ({0})={1}" -f $ref.Count, ($ref -join ","))
  Write-Host ("           ours({0})={1}" -f $oursIds.Count, ($oursIds -join ","))
}

# ---------------------------------------------------------------------------
# Inkling: deterministic vectors + llama.cpp fixture smoke comparison
# ---------------------------------------------------------------------------
if ($Inkling) {
  if ($Model -eq "") {
    Write-Host "TOKENIZER: -Inkling needs -Model <Inkling gguf>" -ForegroundColor Red
    exit 1
  }
  if (-not (Test-Path $ours)) {
    Write-Host "TOKENIZER: exe not found: $ours" -ForegroundColor Red
    exit 1
  }

  $fail = 0
  $pass = 0
  $ErrorActionPreference = "Stop" # surface parse/path errors instead of silently skipping
  $tmp = [IO.Path]::GetTempFileName()
  try {
    # --info: Inkling has no BOS (llama.cpp forces special_bos_id = NULL).
    $info = & $ours --model $Model --info 2>$null
    $bos = $null
    foreach ($line in $info) {
      if ($line -match '^eos/bos/pad\s*:\s*-?\d+\s*/\s*(-?\d+)\s*/') { $bos = [int]$Matches[1] }
    }
    if ($bos -ne -1) {
      $fail++
      Write-Host ("[FAIL] info: expected bos=-1, got {0}" -f $bos)
    } else {
      Write-Host "[ OK ] info: eos/bos/pad has bos=-1 (no BOS)"
      $pass++
    }

    # Deterministic unit vectors (ASCII, Slovak, emoji, code, spaces, specials,
    # long merges, ignore_merges). Expected ids are generated from the pinned
    # llama.cpp fixtures / the independent GGUF reconstruction; never hand-edited.
    $vpath = Join-Path $PSScriptRoot "tokenizer-inkling-vectors.json"
    if (Test-Path $vpath) {
      $vjson = [IO.File]::ReadAllText($vpath, [Text.Encoding]::UTF8) | ConvertFrom-Json -DateKind String
      foreach ($v in $vjson.vectors) {
        [IO.File]::WriteAllBytes($tmp, [Text.Encoding]::UTF8.GetBytes($v.text))
        $got = Get-OursIdsFile $tmp
        if (Test-IdsEqual $v.ids $got) {
          Write-Host ("[ OK ] vec {0,-24} n={1}" -f $v.id, $v.ids.Count)
          $pass++
        } else {
          $fail++
          Show-IdsMismatch ("vec " + $v.id + " [" + $v.purpose + "]") $v.ids $got
        }
      }
    } else {
      $fail++
      Write-Host ("[FAIL] missing vector file: {0}" -f $vpath)
    }

    # Reference fixtures from INK-050: 20/20 tokenizer parity smoke test.
    $fxpath = Join-Path $PSScriptRoot "reference\inkling\tokenizer-prompts.json"
    if ($SkipFixtures) {
      Write-Host "[SKIP] INK-050 tokenizer fixtures (-SkipFixtures)"
    } elseif (-not (Test-Path $fxpath)) {
      Write-Host ("[SKIP] INK-050 tokenizer fixtures not found: {0}" -f $fxpath)
    } else {
      $fjson = [IO.File]::ReadAllText($fxpath, [Text.Encoding]::UTF8) | ConvertFrom-Json -DateKind String
      foreach ($p in $fjson.prompts) {
        [IO.File]::WriteAllBytes($tmp, [Text.Encoding]::UTF8.GetBytes($p.text))
        $got = Get-OursIdsFile $tmp
        if (Test-IdsEqual $p.ids $got) {
          Write-Host ("[ OK ] {0,-3} n={1,-3} {2}" -f $p.id, $p.ids.Count, $p.purpose)
          $pass++
        } else {
          $fail++
          Show-IdsMismatch ($p.id + " " + $p.purpose) $p.ids $got
        }
      }
    }
  } finally {
    Remove-Item -Force $tmp -ErrorAction SilentlyContinue
  }

  Write-Host ""
  if ($fail -eq 0) {
    Write-Host "TOKENIZER (inkling2): ALL $pass CHECKS PASS" -ForegroundColor Green
    exit 0
  }
  Write-Host "TOKENIZER (inkling2): $fail/$($fail + $pass) FAILED" -ForegroundColor Red
  exit 1
}

# ---------------------------------------------------------------------------
# Default: our Qwen tokenizer vs llama-tokenize
# ---------------------------------------------------------------------------
if ($Model -eq "") { $Model = Join-Path $root "models\Qwen3-0.6B-Q8_0.gguf" }

$json = [IO.File]::ReadAllText((Join-Path $PSScriptRoot "prompts.json"), [Text.Encoding]::UTF8)
$prompts = $json | ConvertFrom-Json

function Get-LlamaIds([string]$text) {
  $out = & $llama -m $Model -p $text 2>$null
  $ids = @()
  foreach ($line in $out) {
    if ($line -match '^\s*(\d+)\s*->') { $ids += [int]$Matches[1] }
  }
  return ,$ids
}

$fail = 0
$i = 0
foreach ($p in $prompts) {
  $i++
  $a = Get-LlamaIds $p
  $b = Get-OursIds $p
  $ok = Test-IdsEqual $a $b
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
