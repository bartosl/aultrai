# INK-033: Inkling CLI/engine wiring checks.
#
#   pwsh tests\cli_inkling_pass0.ps1                 # core checks
#   pwsh tests\cli_inkling_pass0.ps1 -Full           # + bench/layers
#   pwsh tests\cli_inkling_pass0.ps1 -QwenModel ... -QwenGolden ...
#
# Core: --gen-raw 8 tokens twice (deterministic, no control markers),
# --gen 8 tokens, --prefill-logits top-10 vs pass0 P1 ref_logits_post.f32,
# --test-prefill exact (max|d| == 0). -Full adds --layers 12 and bench.
# Exit 0 PASS, 1 FAIL, 2 SKIP (model missing).
param(
    [string]$Model = "C:\RSI\llm\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
    [string]$Exe = "",
    [string]$Pass0 = "",
    [string]$QwenModel = "",
    [string]$QwenGolden = "",
    [switch]$Full
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
if ($Exe -eq "") { $Exe = Join-Path $root "aultrai.exe" }
if ($Pass0 -eq "") { $Pass0 = Join-Path $root "tests\reference\inkling\pass0" }
if ($QwenGolden -eq "") { $QwenGolden = Join-Path $root "tests\reference\qwen\qwen4-chat-hello.txt" }
$fail = 0
function Check($ok, $name, $detail = "") {
    if ($ok) { Write-Host "[ OK ] $name" }
    else { Write-Host "[FAIL] $name $detail" -ForegroundColor Red; $script:fail = 1 }
}
function Invoke-Cli([string[]]$CliArgs) {
    $err = [IO.Path]::GetTempFileName()
    $out = & $Exe @CliArgs 2> $err
    $code = $LASTEXITCODE
    $stderr = if (Test-Path $err) { Get-Content -Raw -LiteralPath $err } else { "" }
    Remove-Item -LiteralPath $err -Force -ErrorAction SilentlyContinue
    return @{ out = ($out -join "`n"); err = $stderr; code = $code }
}
if (-not (Test-Path $Exe)) { Write-Host "CLI-INK: SKIP (exe missing)"; exit 2 }
if (-not (Test-Path $Model)) { Write-Host "CLI-INK: SKIP (model missing)"; exit 2 }

# 1) deterministic 8-token raw generation, no control markers
$r1 = Invoke-Cli @("--gen-raw", "The capital of France is", "-n", "8", "--temp", "0",
                   "--top-k", "1", "--top-p", "1", "--model", $Model)
$r2 = Invoke-Cli @("--gen-raw", "The capital of France is", "-n", "8", "--temp", "0",
                   "--top-k", "1", "--top-p", "1", "--model", $Model)
Check ($r1.code -eq 0 -and $r2.code -eq 0) "gen-raw exit 0"
Check ($r1.out -eq $r2.out -and $r1.out.Length -gt 0) "gen-raw 8 tokens deterministic" $r1.out
Check ($r1.out -notmatch '<\|') "gen-raw leaks no control markers" $r1.out
Check ($r1.err -match 'gen=8') "gen-raw reports gen=8" $r1.err

# 2) chat path
$g = Invoke-Cli @("--gen", "Hello", "-n", "8", "--temp", "0", "--model", $Model)
Check ($g.code -eq 0 -and $g.out -notmatch '<\|') "gen chat path 8 tokens" $g.out

# 2b) info + chat render (no weight load)
$inf = Invoke-Cli @("--info", "--model", $Model)
Check ($inf.code -eq 0 -and $inf.out -match 'arch\s+: inkling2_loop' -and
       $inf.out -notmatch '\[not supported') "info shows inkling2_loop" $inf.out
$ch = Invoke-Cli @("--chat", "Hello", "--model", $Model)
Check ($ch.code -eq 0 -and $ch.out -match '<\|message_user\|>' -and
       $ch.out -match '<\|content_text\|>') "chat render" $ch.out

# 3) pass-0 logits top-10 (engine prefill == token-by-token ingest for Inkling)
$bin = [IO.Path]::GetTempFileName()
$pl = Invoke-Cli @("--prefill-logits", "The capital of France is", "--logits-bin", $bin,
                   "--model", $Model)
Check ($pl.code -eq 0 -and $pl.out -match 'top10:') "prefill-logits ran" $pl.out
$gotTop = @([regex]::Matches($pl.out, '(\d+)=-') | ForEach-Object { [int]$_.Groups[1].Value })
$refFile = Join-Path $Pass0 "P1\ref_logits_post.f32"
if ((Test-Path $refFile) -and (Test-Path $bin)) {
    $py = @"
import struct
p = r'$($refFile -replace '\\','/')'
y = struct.unpack('<200058f', open(p,'rb').read()[:200058*4])
t = sorted(range(len(y)), key=lambda i: y[i], reverse=True)[:10]
print(' '.join(map(str, t)))
"@
    $wantTop = @((& python -c $py).Trim() -split '\s+' | ForEach-Object { [int]$_ })
    $gotSet = @($gotTop[0..9] | Sort-Object)
    $wantSet = @($wantTop | Sort-Object)
    Check (($gotTop.Count -ge 10) -and ($gotTop[0] -eq $wantTop[0]) -and
           (($gotSet -join ',') -eq ($wantSet -join ','))) `
        "prefill-logits top-1 + top-10 set matches pass0 P1" `
        ("got=" + ($gotTop -join ',') + " want=" + ($wantTop -join ','))
} else {
    Check $false "prefill-logits pass0 fixture missing" $refFile
}
Remove-Item -LiteralPath $bin -Force -ErrorAction SilentlyContinue

# 4) prefill fallback exactness
$tp = Invoke-Cli @("--test-prefill", "The capital of France is", "--model", $Model)
Check ($tp.code -eq 0 -and $tp.err -notmatch 'MISMATCH' -and
       (($tp.out + $tp.err) -match 'max\|d\|=0\.000e\+00')) "test-prefill exact (M1 ingest)" ($tp.out + $tp.err)

if ($Full) {
    # 5) partial graph: layers 0..11, no loop passes
    $lay = Invoke-Cli @("--layers", "12", "--gen-raw", "The capital of France is", "-n", "2",
                        "--temp", "0", "--model", $Model)
    Check ($lay.code -eq 0 -and $lay.err -match 'partial debug graph 12/24') "layers 12 partial graph" $lay.err

    # 6) benches complete and report t/s
    $bp = Invoke-Cli @("--bench-prefill", "--pp", "512", "--runs", "1", "--model", $Model)
    Check ($bp.code -eq 0 -and $bp.out -match 'prefill .*t/s') "bench-prefill pp512" $bp.out
    $bb = Invoke-Cli @("--bench", "-n", "8", "--runs", "1", "--temp", "0", "--model", $Model)
    Check ($bb.code -eq 0 -and $bb.out -match 'decode .*t/s') "bench decode" $bb.out
}

# 7) optional Qwen chat regression against a pre-change golden
if ($QwenModel -and (Test-Path $QwenModel)) {
    $q = Invoke-Cli @("--chat", "Hello", "--model", $QwenModel)
    if ($QwenGolden -and (Test-Path $QwenGolden)) {
        $want = Get-Content -Raw -LiteralPath $QwenGolden
        $gotNorm = ($q.out -replace "`r", "").TrimEnd()
        $wantNorm = ($want -replace "`r", "").TrimEnd()
        Check ($q.code -eq 0 -and $gotNorm -eq $wantNorm) "Qwen chat byte-identical"
    } else {
        Check ($q.code -eq 0) "Qwen chat ran (no golden supplied)"
    }
} else {
    Write-Host "[SKIP] Qwen model not supplied (-QwenModel)"
}

if ($fail) { Write-Host "CLI-INK: FAIL" -ForegroundColor Red; exit 1 }
Write-Host "CLI-INK: PASS" -ForegroundColor Green
exit 0
