# INK-060 — llama.cpp loop pass-1/2 + per-step greedy reference
#
# Generates tests/reference/inkling/loops/**:
#   P*/loop/<stage>.f32  true snapshots of loop internals at layers 6/11/17,
#                        passes 1 and 2 (msg_query, bank_in/out, ctrl Q/K/V/FFN)
#   P*/greedy.json       16 greedy ids + top-10 ids/logprob/prob per step,
#                        projected from the pinned llama-server fixtures
#
# The model is run with its real 3 passes (no LLAMA_INKLING_FORCE_PASSES). The
# pass0 patch is reused; the dump is the INK-059 true-copy (`ggml_dup`) path.
#
#   pwsh tests\inkling_loops_reference.ps1 -Generate -Twice
#   pwsh tests\inkling_loops_reference.ps1 -Check
#
# Exit: 0 PASS, 1 FAIL, 2 SKIP.

param(
    [switch]$Check,
    [switch]$Generate,
    [switch]$Twice,
    [string]$Model = "C:\RSI\llm\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
    [string]$LlamaDir = "$env:TEMP\inkling-llama-017c3a785bf2",
    [string]$Out = (Join-Path $PSScriptRoot "reference\inkling\loops")
)

$ErrorActionPreference = "Stop"
$Commit = "017c3a785bf2118947b3593f5f7696d4225f0306"
$NLayer = 24
$BlockSize = 6
$TargetLayers = @(6, 11, 17)
$Passes = @(1, 2)
$Prompts = @(
    [ordered]@{ id = "P1"; text = "The capital of France is" },
    [ordered]@{ id = "P2"; text = "def fib(n):`n    if n < 2: return n`n    return" },
    [ordered]@{ id = "P3"; text = "Príliš žltý kôň úpěl ďábelské ódy." }
)

function Fail($msg) { Write-Host "FAIL: $msg"; exit 1 }
function Skip($msg) { Write-Host "SKIP: $msg"; exit 2 }
function Sha256($path) { (Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash.ToLowerInvariant() }
function Write-Json($path, $obj) {
    $json = ($obj | ConvertTo-Json -Depth 12) -replace "`r`n", "`n"
    [IO.File]::WriteAllText($path, $json + "`n", (New-Object Text.UTF8Encoding($false)))
}
function Read-Json($path) { Get-Content -LiteralPath $path -Raw | ConvertFrom-Json }

if (-not $Check -and -not $Generate) { $Check = $true }
if (-not (Test-Path -LiteralPath $Out)) { New-Item -ItemType Directory -Force -Path $Out | Out-Null }

# ---------------------------------------------------------------- -Check
if ($Check) {
    $mp = Join-Path $Out "manifest.json"
    if (-not (Test-Path -LiteralPath $mp)) { Skip "loops fixtures not generated yet ($mp missing)" }
    $m = Read-Json $mp
    if ($m.schema_version -ne 1 -or $m.kind -ne "inkling-loop-reference") { Fail "bad manifest header" }
    if ($m.llama_commit -ne $Commit) { Fail "manifest commit != $Commit" }
    if (-not (Test-Path -LiteralPath $Model)) { Skip "model not found: $Model" }
    $modelSha = Sha256 $Model
    if ($m.model.sha256 -ne $modelSha) { Fail "model SHA256 mismatch" }
    $checked = 0
    foreach ($p in $m.prompts) {
        foreach ($f in $p.files) {
            $fp = Join-Path (Join-Path $Out $p.id) $f.path
            if (-not (Test-Path -LiteralPath $fp)) { Fail "missing $($p.id)/$($f.path)" }
            if ((Get-Item -LiteralPath $fp).Length -ne $f.size_bytes) { Fail "size $($p.id)/$($f.path)" }
            if ((Sha256 $fp) -ne $f.sha256) { Fail "sha256 $($p.id)/$($f.path)" }
            $checked++
        }
        # per-step greedy schema
        $g = Read-Json (Join-Path (Join-Path $Out $p.id) "greedy.json")
        if ($g.kind -ne "inkling-loop-greedy-steps") { Fail "$($p.id): bad greedy kind" }
        if (@($g.tokens).Count -ne 16) { Fail "$($p.id): expected 16 ids, got $(@($g.tokens).Count)" }
        if (@($g.steps).Count -ne 16) { Fail "$($p.id): expected 16 steps" }
        for ($i = 0; $i -lt 16; $i++) {
            $st = $g.steps[$i]
            if ([int]$st.index -ne $i) { Fail "$($p.id) step ${i}: bad index" }
            if ([int]$st.chosen -ne [int]$g.tokens[$i]) { Fail "$($p.id) step ${i}: chosen != tokens" }
            if (@($st.top).Count -ne 10) { Fail "$($p.id) step ${i}: expected top-10" }
            foreach ($t in $st.top) {
                if ($t.prob -lt 0 -or $t.prob -gt 1.000001) { Fail "$($p.id) step ${i}: prob out of range" }
                $want = [Math]::Exp([double]$t.logprob)
                if ([Math]::Abs([double]$t.prob - $want) -gt 1e-6) { Fail "$($p.id) step ${i}: prob != exp(logprob)" }
            }
        }
        if (@($p.loop_stages).Count -eq 0) { Fail "$($p.id): no loop stages" }
        # aliasing: only the pass-global bank entries may repeat across layers
        $byHash = @{}
        foreach ($f in $p.files) {
            if ($f.path -notlike "loop/*.f32") { continue }
            $n = [IO.Path]::GetFileNameWithoutExtension($f.path)
            if (-not $byHash.ContainsKey($f.sha256)) {
                $byHash[$f.sha256] = New-Object System.Collections.ArrayList
            }
            [void]$byHash[$f.sha256].Add($n)
        }
        foreach ($h in $byHash.Keys) {
            $grp = @($byHash[$h] | Sort-Object)
            if ($grp.Count -lt 2) { continue }
            $norm = @($grp | ForEach-Object { $_ -replace '_l(6|11|17)_', '_l*_' } | Select-Object -Unique)
            $layers = @($grp | ForEach-Object { if ($_ -match '_l(6|11|17)_') { $Matches[1] } } | Select-Object -Unique)
            $isBank = ($grp[0] -match '_bank_out$') -or ($grp[0] -match '_bank_in_\d+$')
            if (-not ($isBank -and $norm.Count -eq 1 -and $layers.Count -gt 1)) {
                Fail "loop aliasing: $(($grp -join ', '))"
            }
        }
    }
    Write-Host "LOOPS REFERENCE: INTEGRITY PASS ($checked files, model $($modelSha.Substring(0,12))..., commit $($Commit.Substring(0,10)))"
    exit 0
}

# ---------------------------------------------------------------- -Generate
if (-not (Test-Path -LiteralPath $LlamaDir)) { Skip "llama.cpp tree not found: $LlamaDir" }
if (-not (Test-Path -LiteralPath $Model)) { Skip "model not found: $Model" }
$head = (& git -C $LlamaDir rev-parse HEAD 2>$null)
if ($LASTEXITCODE -ne 0) { Fail "not a git checkout: $LlamaDir" }
if ($head.Trim() -ne $Commit) { Fail "llama.cpp HEAD $head != pinned $Commit" }

$patch = Join-Path $PSScriptRoot "reference\inkling\pass0\llama-inkling-pass0.patch"
$tools = Join-Path $PSScriptRoot "reference\inkling\pass0\tools"
& git -C $LlamaDir apply --reverse --check $patch 2>$null
if ($LASTEXITCODE -ne 0) {
    & git -C $LlamaDir apply $patch
    if ($LASTEXITCODE -ne 0) { Fail "cannot apply $patch" }
}
$ex = Join-Path $LlamaDir "examples\pass0-dump"
New-Item -ItemType Directory -Force -Path $ex | Out-Null
Copy-Item (Join-Path $tools "pass0_dump.cpp") (Join-Path $ex "pass0_dump.cpp") -Force
Copy-Item (Join-Path $tools "CMakeLists.txt") (Join-Path $ex "CMakeLists.txt") -Force
$build = Join-Path $LlamaDir "build"
& cmake -S $LlamaDir -B $build -DLLAMA_BUILD_EXAMPLES=ON | Out-Null
if ($LASTEXITCODE -ne 0) { Fail "cmake configure failed" }
& cmake --build $build --config Release --target llama-pass0-dump -- /m | Out-Null
if ($LASTEXITCODE -ne 0) { Fail "build failed" }
$bin = Join-Path $build "bin\Release\llama-pass0-dump.exe"
if (-not (Test-Path -LiteralPath $bin)) { Fail "binary not found: $bin" }

$modelSha = Sha256 $Model
$srcDir = Join-Path $PSScriptRoot "reference\inkling"
$greedy = Read-Json (Join-Path $srcDir "greedy-prompts.json")
if ($greedy.llama_commit -ne $Commit) { Fail "greedy fixture commit mismatch" }
if ($greedy.model.sha256 -ne $modelSha) { Fail "greedy fixture model mismatch" }

function Invoke-LoopDump($text, $dest, $dumpDir) {
    New-Item -ItemType Directory -Force -Path $dest | Out-Null
    New-Item -ItemType Directory -Force -Path $dumpDir | Out-Null
    Remove-Item Env:LLAMA_INKLING_FORCE_PASSES -ErrorAction SilentlyContinue
    Remove-Item Env:LLAMA_INKLING_STOP_AFTER -ErrorAction SilentlyContinue
    $env:LLAMA_INKLING_DUMP_DIR = $dumpDir
    & $bin -m $Model -p $text -o $dest *> $null
    $rc = $LASTEXITCODE
    Remove-Item Env:LLAMA_INKLING_DUMP_DIR -ErrorAction SilentlyContinue
    if ($rc -ne 0) { Fail "loop dump failed for '$text'" }
}

function Build-Dir($root) {
    Remove-Item $root -Recurse -Force -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force -Path $root | Out-Null
    foreach ($p in $Prompts) {
        $id = $p.id
        $work = Join-Path $env:TEMP ("inkling-loop-work-" + $PID)
        Remove-Item $work -Recurse -Force -ErrorAction SilentlyContinue
        New-Item -ItemType Directory -Force -Path $work | Out-Null
        Invoke-LoopDump $p.text (Join-Path $work "out") (Join-Path $work "dump")

        $dst = Join-Path $root $id
        New-Item -ItemType Directory -Force -Path (Join-Path $dst "loop") | Out-Null
        $idx = @()
        foreach ($line in (Get-Content -LiteralPath (Join-Path $work "dump\index.txt"))) {
            $name = ($line -split '\s+')[0]
            if ($name -match '^loop_') {
                Copy-Item (Join-Path $work ("dump\$name.f32")) (Join-Path $dst ("loop\$name.f32")) -Force
                $idx += $line
            }
        }
        if ($idx.Count -eq 0) { Fail "${id}: no loop stages dumped" }
        [IO.File]::WriteAllText((Join-Path $dst "loop\index.txt"), (($idx -join "`n") + "`n"),
                                (New-Object Text.UTF8Encoding($false)))

        # per-step greedy from the authoritative pinned-server fixtures
        $g = $greedy.results | Where-Object { $_.id -eq $id } | Select-Object -First 1
        if (-not $g) { Fail "${id}: no greedy fixture" }
        $lg = Read-Json (Join-Path $srcDir ("logits\$id.json"))
        if ($lg.llama_commit -ne $Commit -or $lg.model.sha256 -ne $modelSha) { Fail "${id}: logits provenance" }
        if (@($lg.steps).Count -ne 16 -or @($g.tokens).Count -ne 16) { Fail "${id}: expected 16 steps/tokens" }
        $steps = @()
        for ($i = 0; $i -lt 16; $i++) {
            $st = $lg.steps[$i]
            $top = @()
            foreach ($t in $st.top) {
                $top += [ordered]@{
                    id = [int]$t.id
                    logprob = [double]$t.logprob
                    prob = [Math]::Exp([double]$t.logprob)
                }
            }
            if (@($top).Count -ne 10) { Fail "$id step ${i}: top count" }
            if ([int]$st.chosen.id -ne [int]$g.tokens[$i]) { Fail "$id step ${i}: chosen != greedy" }
            $steps += [ordered]@{
                index = $i
                chosen = [int]$st.chosen.id
                top = $top
            }
        }
        $greedyOut = [ordered]@{
            schema_version = 1
            kind = "inkling-loop-greedy-steps"
            llama_commit = $Commit
            model = [ordered]@{
                file = (Split-Path -Leaf $Model)
                size_bytes = (Get-Item -LiteralPath $Model).Length
                sha256 = $modelSha
            }
            source = "llama.cpp/llama-server /completion (projected from ../greedy-prompts.json + ../logits/$id.json)"
            id = $id
            prompt = $p.text
            prompt_ids = @($g.prompt_ids)
            settings = $greedy.settings
            tokens = @($g.tokens)
            steps = $steps
        }
        Write-Json (Join-Path $dst "greedy.json") $greedyOut
        Remove-Item $work -Recurse -Force -ErrorAction SilentlyContinue
    }
}

function Make-Manifest($root) {
    $promptList = @()
    foreach ($p in $Prompts) {
        $dir = Join-Path $root $p.id
        $files = @()
        foreach ($f in (Get-ChildItem -LiteralPath $dir -Recurse -File | Sort-Object FullName)) {
            $rel = $f.FullName.Substring($dir.Length + 1) -replace '\\', '/'
            $files += [ordered]@{
                path = $rel
                size_bytes = $f.Length
                sha256 = (Sha256 $f.FullName)
            }
        }
        $stages = @()
        foreach ($line in (Get-Content -LiteralPath (Join-Path $dir "loop\index.txt"))) {
            if ($line.Trim()) { $stages += (($line -split '\s+')[0]) }
        }
        $g = Read-Json (Join-Path $dir "greedy.json")
        $promptList += [ordered]@{
            id = $p.id
            text = $p.text
            prompt_ids = @($g.prompt_ids)
            tokens = @($g.tokens)
            loop_stages = $stages
            files = $files
        }
    }
    return [ordered]@{
        schema_version = 1
        kind = "inkling-loop-reference"
        llama_commit = $Commit
        passes = @($Passes)
        target_layers = @($TargetLayers)
        block_size = $BlockSize
        settings = [ordered]@{
            n_predict = 16
            temperature = 0.0
            top_k = 1
            top_p = 1.0
            seed = 0
            n_probs = 10
        }
        model = [ordered]@{
            file = (Split-Path -Leaf $Model)
            size_bytes = (Get-Item -LiteralPath $Model).Length
            sha256 = $modelSha
        }
        prompts = $promptList
        note = "Generated by tests/inkling_loops_reference.ps1; see README.md."
    }
}

Build-Dir $Out
$manifest = Make-Manifest $Out
Write-Json (Join-Path $Out "manifest.json") $manifest

if ($Twice) {
    $again = Join-Path $env:TEMP ("inkling-loops-regen-" + $PID)
    Build-Dir $again
    foreach ($p in $Prompts) {
        foreach ($n in @("greedy.json", "loop/index.txt")) {
            $a = Join-Path (Join-Path $Out $p.id) $n
            $b = Join-Path (Join-Path $again $p.id) $n
            if ((Sha256 $a) -ne (Sha256 $b)) { Fail "non-deterministic: $($p.id)/$n" }
        }
        $fa = Get-ChildItem (Join-Path (Join-Path $Out $p.id) "loop") -Filter "*.f32"
        foreach ($f in $fa) {
            $b = Join-Path (Join-Path $again $p.id) ("loop\" + $f.Name)
            if ((Sha256 $f.FullName) -ne (Sha256 $b)) { Fail "non-deterministic: $($p.id)/loop/$($f.Name)" }
        }
    }
    Remove-Item $again -Recurse -Force -ErrorAction SilentlyContinue
    Write-Host "determinism: second run byte-identical"
}

$n = ($manifest.prompts | ForEach-Object { $_.files.Count } | Measure-Object -Sum).Sum
Write-Host "LOOPS REFERENCE: GENERATED ($($Prompts.Count) prompts, $n files, model $($modelSha.Substring(0,12))..., commit $($Commit.Substring(0,10)))"
exit 0
