# DeepSeek-R1-Distill-Llama-8B dense: check --info on the `llama` GGUF
# (llama-bpe tokenizer pre) plus the model-picker gate via --list-models.
# Usage: pwsh tests\test_llama_dense_info.ps1 [-Model <DeepSeek-R1-Distill-Llama-8B-Q5_K_M.gguf>]
param(
    [string]$Model = 'llm\DeepSeek-R1-Distill-Llama-8B-Q5_K_M.gguf'
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $root 'aultrai.exe'
if (-not (Test-Path $exe)) { Write-Host 'INFO-TEST: FAIL (aultrai.exe missing; run build.bat)' -ForegroundColor Red; exit 1 }
if (-not [System.IO.Path]::IsPathRooted($Model)) { $Model = Join-Path $root $Model }
if (-not (Test-Path $Model)) { Write-Host "INFO-TEST: SKIP (model not found: $Model)"; exit 2 }

$out = & $exe --info --model $Model 2>&1
$code = $LASTEXITCODE
$text = ($out | Out-String) -replace "`r", ""
$fail = 0

function Check([string]$name, [string]$pattern) {
    if ($text -match $pattern) {
        Write-Host "[ OK ] $name"
    } else {
        Write-Host "[FAIL] $name (missing: $pattern)" -ForegroundColor Red
        $script:fail = 1
    }
}

Check 'arch'      '(?m)^arch\s+: llama$'
Check 'name'      '(?m)^name\s+: DeepSeek R1 Distill Llama 8B$'
Check 'tensors'   '(?m)^tensors\s+: 292$'
Check 'layers'    '(?m)^layers\s+: 32 \(32 attention, 0 ssm, 0 conv, 0 moe\)$'
Check 'hidden'    '(?m)^hidden\s+: 4096$'
Check 'ffn'       '(?m)^ffn\s+: 14336$'
Check 'heads'     '(?m)^heads\s+: 32 / kv 8$'
Check 'head_dim'  '(?m)^head_dim\s+: 128 \(rope 128\)$'
Check 'rope'      '(?m)^rope theta\s+: 500000\.0$'
Check 'vocab'     '(?m)^vocab\s+: 128256$'
Check 'eos/bos'   '(?m)^eos/bos/pad : 128001 / 128000 / 128001$'
if ($text -match '\[not supported by the engine\]') {
    Write-Host '[FAIL] unsupported marker is present (llama+llama-bpe gate)' -ForegroundColor Red
    $fail = 1
}
if ($code -ne 0) {
    Write-Host "INFO-TEST: FAIL (aultrai.exe --info exited $code)" -ForegroundColor Red
    $fail = 1
}

# ---- picker gate (server/models.cpp via --list-models, CWD models/): ----
# llama+llama-bpe must list as supported (note: this file omits
# attention.key_length, so the picker must derive head_dim from attn_q rows);
# plain llama (pre=gpt2) must not.
$tmp = Join-Path $env:TEMP ("aultrai-picker-" + [guid]::NewGuid().ToString('N'))
try {
    $mdir = Join-Path $tmp 'models'
    New-Item -ItemType Directory -Force $mdir | Out-Null
    New-Item -ItemType HardLink -Path (Join-Path $mdir 'DeepSeek-R1-Distill-Llama-8B-Q5_K_M.gguf') -Target $Model | Out-Null
    $plain = Join-Path $mdir 'plain-llama-test.gguf'
    $fs = [System.IO.File]::Create($plain)
    $script:bw = New-Object System.IO.BinaryWriter($fs)
    function WStr([string]$s) {
        $b = [System.Text.Encoding]::UTF8.GetBytes($s)
        $script:bw.Write([uint64]$b.Length); $script:bw.Write($b)
    }
    $script:bw.Write([uint32]0x46554747); $script:bw.Write([uint32]3)
    $script:bw.Write([uint64]1); $script:bw.Write([uint64]2)
    WStr 'general.architecture'; $script:bw.Write([uint32]8); WStr 'llama'
    WStr 'tokenizer.ggml.pre';   $script:bw.Write([uint32]8); WStr 'gpt2'
    WStr 'token_embd.weight';    $script:bw.Write([uint32]2)
    $script:bw.Write([uint64]2048); $script:bw.Write([uint64]10)
    $script:bw.Write([uint32]0); $script:bw.Write([uint64]0)
    $script:bw.Flush()
    $rem = (32 - ($fs.Position % 32)) % 32
    if ($rem) { $script:bw.Write([byte[]]::new($rem)) }
    $script:bw.Write([byte[]]::new(2048 * 10 * 4))
    $script:bw.Close(); $fs.Close()
    Push-Location $tmp
    $list = (& $exe --list-models 2>&1 | Out-String) -replace "`r", ""
    Pop-Location
    $dsLine = ($list -split "`n" | Where-Object { $_ -match 'DeepSeek-R1-Distill-Llama-8B' } | Select-Object -First 1)
    $plainLine = ($list -split "`n" | Where-Object { $_ -match 'plain-llama-test' } | Select-Object -First 1)
    if (-not $dsLine -or $dsLine -match 'NENACITA') {
        Write-Host "[FAIL] picker: DeepSeek must be supported, line: $dsLine" -ForegroundColor Red; $fail = 1
    } else { Write-Host '[ OK ] picker: llama+llama-bpe supported' }
    if ($plainLine -match 'NENACITA') {
        Write-Host '[ OK ] picker: plain llama unsupported'
    } else {
        Write-Host "[FAIL] picker: plain llama must be unsupported, line: $plainLine" -ForegroundColor Red; $fail = 1
    }
} finally {
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}

if ($fail) { Write-Host 'INFO-TEST: FAIL' -ForegroundColor Red; exit 1 }
Write-Host 'INFO-TEST: PASS' -ForegroundColor Green
exit 0
