# INK-030 pass-0 probe against the INK-058 llama.cpp reference.
#
# Stages (all little-endian f32, last prompt token):
#   ours_x_l1 / ours_x_l2       X after output mix + output_norm with only
#                               layers 0..0 / 0..1 (--layers 1/2)
#   ours_bank0                  block bank 0 = rmsnorm(inpSA of layer 0)
#   ours_logits.f32             first-step logits (post-softcap)
# Reference: tests/reference/inkling/pass0/P*/ (INK-058) with ref_x_l1/l2,
# ref_layer_00 (layer-0 input; bank0 is compared to its rmsnorm), and
# ref_logits_pre. Missing reference is NOT a pass: exit 2.
param(
    [string]$Model = "C:\RSI\llm\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
    [string]$Prompt = "The capital of France is",
    [string]$Out = (Join-Path $PSScriptRoot "pass0_out"),
    [string]$ReferenceDir = "",
    [string]$Aultrai = "",
    [ValidateSet("q8", "strict")]
    [string]$Gate = "q8"
)
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not $Aultrai) { $Aultrai = Join-Path $root "aultrai.exe" }
if (-not (Test-Path $Aultrai)) { $Aultrai = Join-Path $root "build\aultrai.exe" }
New-Item -ItemType Directory -Force -Path $Out | Out-Null

# The INK-058/059 pass-0 fixtures are the 1-pass reference; force one loop
# pass so this probe stays a pass-0 regression test after INK-031.
$oldInkPasses = $env:AULTRAI_INK_PASSES
$env:AULTRAI_INK_PASSES = "1"

$ref = $ReferenceDir
if (-not $ref) {
    $candidates = @(
        (Join-Path $root "tests\reference\inkling\pass0\P1"),
        "C:\Users\barto\.local\share\opencode\worktree\6f105c\w7-ref\tests\reference\inkling\pass0\P1"
    )
    foreach ($c in $candidates) {
        if (Test-Path (Join-Path $c "ref_x_l1.f32")) { $ref = $c; break }
    }
}
if (-not $ref -or -not (Test-Path (Join-Path $ref "ref_x_l1.f32"))) {
    Write-Host "REFERENCE PENDING: no INK-058 pass0 reference found."
    Write-Host "Generate it (see tests/reference/inkling/pass0/README.md) then run:"
    Write-Host "  pwsh tests\inkling\pass0_probe.ps1 -ReferenceDir <abs path to ...\pass0\P1>"
    exit 2
}

# X after output_norm for --layers 1/2 (full prompt, last token).
foreach ($n in 1, 2) {
    $env:AULTRAI_TRACE_OUT = Join-Path $Out "ours_x_l$n.f32"
    & $Aultrai --logits-raw $Prompt -n 1 --layers $n --model $Model 2>&1 |
        Select-String -Pattern 'dump|FATAL' | ForEach-Object { $_.Line }
    Remove-Item Env:AULTRAI_TRACE_OUT
}
# Raw residual X after N layers (no output mix) -> ref_layer_0N.
foreach ($n in 1, 2) {
    $env:AULTRAI_INK_DUMP_RAW_X = "1"
    $env:AULTRAI_TRACE_OUT = Join-Path $Out "ours_raw_x$n.f32"
    & $Aultrai --logits-raw $Prompt -n 1 --layers $n --model $Model 2>&1 |
        Select-String -Pattern 'dump|FATAL' | ForEach-Object { $_.Line }
    Remove-Item Env:AULTRAI_TRACE_OUT
    Remove-Item Env:AULTRAI_INK_DUMP_RAW_X
}
# bank 0 via the graph probe hook (overwrites the dumped "X").
$env:AULTRAI_INK_DUMP_BANK0 = "1"
$env:AULTRAI_TRACE_OUT = Join-Path $Out "ours_bank0.f32"
& $Aultrai --logits-raw $Prompt -n 1 --layers 1 --model $Model 2>&1 |
    Select-String -Pattern 'dump|FATAL' | ForEach-Object { $_.Line }
Remove-Item Env:AULTRAI_TRACE_OUT
Remove-Item Env:AULTRAI_INK_DUMP_BANK0
# first-step logits (post-softcap; comparator inverts cap 30)
& $Aultrai --logits-raw $Prompt -n 1 --temp 0 --logits-bin (Join-Path $Out "ours_logits.f32") `
    --model $Model 2>&1 | Select-String -Pattern 'logits\]|FATAL' | ForEach-Object { $_.Line }

python (Join-Path $PSScriptRoot "pass0_compare.py") $Out $ref "--gate=$Gate"
$rc = $LASTEXITCODE
if ($null -eq $oldInkPasses) { Remove-Item Env:AULTRAI_INK_PASSES -ErrorAction SilentlyContinue }
else { $env:AULTRAI_INK_PASSES = $oldInkPasses }
exit $rc
