# Qwen2 dense: check --info on the DeepSeek-R1-Distill-Qwen GGUF (arch qwen2,
# tokenizer pre deepseek-r1-qwen) and the UI picker gate via --list-models.
# Usage: pwsh tests\test_qwen2_info.ps1 [-Model <DeepSeek-R1-Distill-Qwen-1.5B.i1-Q6_K.gguf>]
param(
    [string]$Model = 'llm\DeepSeek-R1-Distill-Qwen-1.5B.i1-Q6_K.gguf'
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

Check 'arch'      '(?m)^arch\s+: qwen2$'
Check 'tensors'   '(?m)^tensors\s+: 339$'
Check 'layers'    '(?m)^layers\s+: 28 \(28 attention, 0 ssm, 0 conv, 0 moe\)$'
Check 'hidden'    '(?m)^hidden\s+: 1536$'
Check 'ffn'       '(?m)^ffn\s+: 8960$'
Check 'heads'     '(?m)^heads\s+: 12 / kv 2$'
Check 'head_dim'  '(?m)^head_dim\s+: 128 \(rope 128\)$'
Check 'rope'      '(?m)^rope theta\s+: 10000\.0$'
Check 'vocab'     '(?m)^vocab\s+: 151936$'
Check 'eos/bos'   '(?m)^eos/bos/pad : 151643 / 151646 / 151643$'
if ($text -match '\[not supported by the engine\]') {
    Write-Host '[FAIL] unsupported marker is present (qwen2 gate)' -ForegroundColor Red
    $fail = 1
}
if ($code -ne 0) {
    Write-Host "INFO-TEST: FAIL (aultrai.exe --info exited $code)" -ForegroundColor Red
    $fail = 1
}

# ---- picker gate (server/models.cpp via --list-models, CWD models/): ----
# qwen2 + deepseek-r1-qwen pre must list as supported (head_dim is derived
# from attn_q rows: this file has no attention.key_length KV); a crafted
# qwen2 file with an unknown tokenizer pre and a crafted qwen2moe must not.
$tmp = Join-Path $env:TEMP ("aultrai-picker-" + [guid]::NewGuid().ToString('N'))
try {
    $mdir = Join-Path $tmp 'models'
    New-Item -ItemType Directory -Force $mdir | Out-Null
    New-Item -ItemType HardLink -Path (Join-Path $mdir 'DeepSeek-R1-Distill-Qwen-1.5B.i1-Q6_K.gguf') -Target $Model | Out-Null
    function Make-Crafted([string]$file, [string]$arch, [string]$pre) {
        $fs = [System.IO.File]::Create($file)
        $bw = New-Object System.IO.BinaryWriter($fs)
        function WStr([string]$s) {
            $b = [System.Text.Encoding]::UTF8.GetBytes($s)
            $bw.Write([uint64]$b.Length); $bw.Write($b)
        }
        $bw.Write([uint32]0x46554747); $bw.Write([uint32]3)
        $bw.Write([uint64]1); $bw.Write([uint64]2)
        WStr 'general.architecture'; $bw.Write([uint32]8); WStr $arch
        WStr 'tokenizer.ggml.pre';   $bw.Write([uint32]8); WStr $pre
        WStr 'token_embd.weight';    $bw.Write([uint32]2)
        $bw.Write([uint64]1536); $bw.Write([uint64]10)
        $bw.Write([uint32]0); $bw.Write([uint64]0)
        $bw.Flush()
        $rem = (32 - ($fs.Position % 32)) % 32
        if ($rem) { $bw.Write([byte[]]::new($rem)) }
        $bw.Write([byte[]]::new(1536 * 10 * 4))
        $bw.Close(); $fs.Close()
    }
    Make-Crafted (Join-Path $mdir 'fake-qwen2-boguspre.gguf') 'qwen2' 'bogus-pre'
    Make-Crafted (Join-Path $mdir 'fake-qwen2moe.gguf') 'qwen2moe' 'qwen2'
    Push-Location $tmp
    $list = (& $exe --list-models 2>&1 | Out-String) -replace "`r", ""
    Pop-Location
    $realLine = ($list -split "`n" | Where-Object { $_ -match 'DeepSeek-R1-Distill-Qwen' } | Select-Object -First 1)
    $bogusLine = ($list -split "`n" | Where-Object { $_ -match 'fake-qwen2-boguspre' } | Select-Object -First 1)
    $moeLine = ($list -split "`n" | Where-Object { $_ -match 'fake-qwen2moe' } | Select-Object -First 1)
    if (-not $realLine -or $realLine -match 'NENACITA') {
        Write-Host "[FAIL] picker: R1-Distill-Qwen must be supported, line: $realLine" -ForegroundColor Red; $fail = 1
    } else { Write-Host '[ OK ] picker: qwen2+deepseek-r1-qwen supported' }
    if ($bogusLine -match 'NENACITA') {
        Write-Host '[ OK ] picker: qwen2 with unknown pre unsupported'
    } else {
        Write-Host "[FAIL] picker: qwen2/bogus-pre must be unsupported, line: $bogusLine" -ForegroundColor Red; $fail = 1
    }
    if ($moeLine -match 'NENACITA') {
        Write-Host '[ OK ] picker: qwen2moe unsupported'
    } else {
        Write-Host "[FAIL] picker: qwen2moe must be unsupported, line: $moeLine" -ForegroundColor Red; $fail = 1
    }
} finally {
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}

if ($fail) { Write-Host 'INFO-TEST: FAIL' -ForegroundColor Red; exit 1 }
Write-Host 'INFO-TEST: PASS' -ForegroundColor Green
exit 0
