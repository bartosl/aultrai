# INK-058 - external reference pass-0 fixtures (generate / check)
#
# Produces the deterministic pass-0 reference used by INK-030 / INK-053.
# The reference toolchain is private; the public tree ships only the resulting
# fixtures. The dump front-end lives in $RefDir/pass0_tools (AULTRAI_REF_PASS0_DUMP).
#
#   pwsh tests\inkling_pass0_reference.ps1 -Check
#   pwsh tests\inkling_pass0_reference.ps1 -Generate `
#       -RefDir $env:AULTRAI_REF_DIR -DumpTool <pass0-dump.exe> `
#       -EnvPrefix <EXTERNAL_PREFIX_>
#
# -Check verifies the committed manifest, model SHA256 and every fixture hash.
# -Generate dumps P1-P3 with the configured external tool and rewrites the
# fixtures + manifest. A public checkout without the private tool skips.
#
# Exit codes: 0 PASS, 1 FAIL, 2 SKIP (external tool/model/fixtures missing).

param(
    [switch]$Check,
    [switch]$Generate,
    [switch]$Twice,
    [switch]$ManifestOnly,
    [string]$Model = $(if ($env:INKLING_MODEL) { $env:INKLING_MODEL } else { 'C:\RSI\llm\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf' }),
    [string]$RefDir = $(if ($env:AULTRAI_REF_DIR) { $env:AULTRAI_REF_DIR } else { '.agents/reference/inkling' }),
    [string]$DumpTool = $env:AULTRAI_REF_PASS0_DUMP,
    [string]$EnvPrefix = $env:AULTRAI_REF_ENV_PREFIX,
    [string]$Out = (Join-Path $PSScriptRoot "reference\inkling\pass0")
)

$ErrorActionPreference = "Stop"
$Softcap = 30.0
$NEmbd = 2304
$NLayer = 24
$NVocab = 200058
$BlockSize = 6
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

if (-not $Check -and -not $Generate -and -not $ManifestOnly) { $Check = $true }
if ($Check -or $ManifestOnly) {
    if (-not (Test-Path -LiteralPath $Out)) { New-Item -ItemType Directory -Force -Path $Out | Out-Null }
}

# ---------------------------------------------------------------- -Check
if ($Check) {
    $manifestPath = Join-Path $Out "manifest.json"
    if (-not (Test-Path -LiteralPath $manifestPath)) {
        Skip "pass0 fixtures not generated yet ($manifestPath missing)"
    }
    $m = Read-Json $manifestPath
    if ($m.schema_version -ne 1 -or $m.kind -ne "inkling-pass0-reference") { Fail "bad manifest header" }
    if (-not (Test-Path -LiteralPath $Model)) { Skip "model not found: $Model" }
    $modelSha = Sha256 $Model
    if ($m.model.sha256 -ne $modelSha) { Fail "model SHA256 mismatch (re-baseline needed)" }
    $checked = 0
    foreach ($p in $m.prompts) {
        foreach ($f in $p.files) {
            $fp = Join-Path (Join-Path $Out $p.id) $f.path
            if (-not (Test-Path -LiteralPath $fp)) { Fail "missing fixture $($p.id)/$($f.path)" }
            if ((Get-Item -LiteralPath $fp).Length -ne $f.size_bytes) { Fail "size mismatch $($p.id)/$($f.path)" }
            if ((Sha256 $fp) -ne $f.sha256) { Fail "sha256 mismatch $($p.id)/$($f.path)" }
            $checked++
        }
    }
    # INK-059: layer-0 aliasing check. Byte-identical stages are only allowed for
    # the graph-construction groups in layer0_aliases.json.
    $p1 = $m.prompts | Where-Object { $_.id -eq "P1" } | Select-Object -First 1
    if ($p1 -and @($p1.layer0_stages).Count -gt 0) {
        $aliasesPath = Join-Path $Out "layer0_aliases.json"
        if (-not (Test-Path -LiteralPath $aliasesPath)) { Fail "missing layer0_aliases.json" }
        $aliases = Read-Json $aliasesPath
        $expected = @()
        foreach ($g in $aliases.expected_equal) {
            $expected += (@($g | Sort-Object) -join "|")
        }
        $byHash = @{}
        foreach ($f in $p1.files) {
            if ($f.path -notlike "layer0/*.f32") { continue }
            $n = [IO.Path]::GetFileNameWithoutExtension($f.path)
            if (-not $byHash.ContainsKey($f.sha256)) {
                $byHash[$f.sha256] = New-Object System.Collections.ArrayList
            }
            [void]$byHash[$f.sha256].Add($n)
        }
        foreach ($h in $byHash.Keys) {
            $grp = @($byHash[$h] | Sort-Object)
            if ($grp.Count -lt 2) { continue }
            $key = ($grp -join "|")
            if ($expected -notcontains $key) {
                Fail ("layer0 aliasing: {0} are byte-identical but not an expected-equal group" -f ($grp -join ", "))
            }
        }
        foreach ($g in $aliases.expected_equal) {
            $names = @($g)
            $hashes = @()
            foreach ($n in $names) {
                $f = $p1.files | Where-Object {
                    $_.path -like "layer0/*.f32" -and
                    [IO.Path]::GetFileNameWithoutExtension($_.path) -eq $n
                } | Select-Object -First 1
                if (-not $f) { Fail "layer0 aliasing: missing stage $n" }
                $hashes += $f.sha256
            }
            if (($hashes | Select-Object -Unique).Count -ne 1) {
                Fail ("layer0 aliasing: expected-equal group {0} differs" -f ($names -join ", "))
            }
        }
    }
    Write-Host "PASS0 REFERENCE: INTEGRITY PASS ($checked files, model $($modelSha.Substring(0,12))...)"
    exit 0
}

# ---------------------------------------------------------------- -Generate
if ($Generate) {
    if (-not (Test-Path -LiteralPath $Model)) { Skip "model not found: $Model" }
    if (-not $DumpTool) {
        $candidate = $null
        if (Test-Path -LiteralPath $RefDir -PathType Container) {
            $candidate = Get-ChildItem -LiteralPath $RefDir -Recurse -File -ErrorAction SilentlyContinue |
                Where-Object { $_.Name -like '*pass0*dump*.exe' } |
                Select-Object -First 1
        }
        if ($candidate) { $DumpTool = $candidate.FullName }
    }
    if (-not $DumpTool -or -not (Test-Path -LiteralPath $DumpTool)) {
        Skip "external pass-0 dump tool not configured (set AULTRAI_REF_PASS0_DUMP, -DumpTool, or $RefDir)"
    }
    if (-not $EnvPrefix) {
        Skip "external pass-0 environment prefix not configured (set AULTRAI_REF_ENV_PREFIX or -EnvPrefix)"
    }
    $bin = (Resolve-Path -LiteralPath $DumpTool).Path
    $modelSha = Sha256 $Model
}

function Invoke-Dump($text, $dest, $stop, $dumpDir = $null) {
        New-Item -ItemType Directory -Force -Path $dest | Out-Null
        Set-Item -Path ("Env:" + $EnvPrefix + "FORCE_PASSES") -Value "1"
        if ($stop -gt 0) { Set-Item -Path ("Env:" + $EnvPrefix + "STOP_AFTER") -Value "$stop" }
        else { Remove-Item -Path ("Env:" + $EnvPrefix + "STOP_AFTER") -ErrorAction SilentlyContinue }
        if ($dumpDir) {
            New-Item -ItemType Directory -Force -Path $dumpDir | Out-Null
            Set-Item -Path ("Env:" + $EnvPrefix + "DUMP_DIR") -Value $dumpDir
        } else {
            Remove-Item -Path ("Env:" + $EnvPrefix + "DUMP_DIR") -ErrorAction SilentlyContinue
        }
        & $bin -m $Model -p $text -o $dest *> $null
        if ($LASTEXITCODE -ne 0) { Fail "dump failed (stop=$stop) for '$text'" }
        Remove-Item -Path ("Env:" + $EnvPrefix + "DUMP_DIR") -ErrorAction SilentlyContinue
    }

    function Build-Dir($root) {
        $work = Join-Path $root ".work"
        Remove-Item $work -Recurse -Force -ErrorAction SilentlyContinue
        New-Item -ItemType Directory -Force -Path $work | Out-Null
        foreach ($p in $Prompts) {
            $id = $p.id
            $full = Join-Path $work "$id-full"
            $s1 = Join-Path $work "$id-s1"
            $s2 = Join-Path $work "$id-s2"
            # true immediate snapshots: layer inputs, out_norm and layer-0 substages
            $dfull = Join-Path $work "$id-dump-full"
            $d1 = Join-Path $work "$id-dump-s1"
            $d2 = Join-Path $work "$id-dump-s2"
            Invoke-Dump $p.text $full 0 $dfull
            Invoke-Dump $p.text $s1 1 $d1
            Invoke-Dump $p.text $s2 2 $d2

            $dst = Join-Path $root $id
            Remove-Item $dst -Recurse -Force -ErrorAction SilentlyContinue
            New-Item -ItemType Directory -Force -Path $dst | Out-Null
            Copy-Item (Join-Path $d1 "out_norm.f32") (Join-Path $dst "ref_x_l1.f32") -Force
            Copy-Item (Join-Path $d2 "out_norm.f32") (Join-Path $dst "ref_x_l2.f32") -Force
            for ($i = 0; $i -lt $NLayer; $i++) {
                $n = "ref_layer_{0:D2}.f32" -f $i
                Copy-Item (Join-Path $dfull ("l_inp-{0}.f32" -f $i)) (Join-Path $dst $n) -Force
            }
            Copy-Item (Join-Path $dfull "out_norm.f32") (Join-Path $dst "ref_out_norm.f32") -Force
            Copy-Item (Join-Path $full "logits_pre.f32") (Join-Path $dst "ref_logits_pre.f32") -Force
            Copy-Item (Join-Path $full "logits_post.f32") (Join-Path $dst "ref_logits_post.f32") -Force
            Copy-Item (Join-Path $full "dump.json") (Join-Path $dst "dump.json") -Force

            if ($id -eq "P1") {
                $l0dst = Join-Path $dst "layer0"
                New-Item -ItemType Directory -Force -Path $l0dst | Out-Null
                $idx = @()
                foreach ($line in (Get-Content -LiteralPath (Join-Path $dfull "index.txt"))) {
                    $name = ($line -split '\s+')[0]
                    if ($name -match '-0$') {
                        Copy-Item (Join-Path $dfull ($name + ".f32")) (Join-Path $l0dst ($name + ".f32")) -Force
                        $idx += $line
                    }
                }
                $idxPath = Join-Path $l0dst "index.txt"
                $txt = (($idx -join "`n") + "`n")
                [IO.File]::WriteAllText($idxPath, $txt, (New-Object Text.UTF8Encoding($false)))
            }
        }
        Remove-Item $work -Recurse -Force -ErrorAction SilentlyContinue
    }

    function Make-Manifest($root) {
        $promptList = @()
        foreach ($p in $Prompts) {
            $dir = Join-Path $root $p.id
            $files = @()
            $rels = @("ref_x_l1.f32", "ref_x_l2.f32", "ref_out_norm.f32",
                      "ref_logits_pre.f32", "ref_logits_post.f32", "dump.json")
            for ($i = 0; $i -lt $NLayer; $i++) { $rels += ("ref_layer_{0:D2}.f32" -f $i) }
            $l0 = Join-Path $dir "layer0"
            $stages = @()
            if (Test-Path -LiteralPath (Join-Path $l0 "index.txt")) {
                foreach ($line in (Get-Content -LiteralPath (Join-Path $l0 "index.txt"))) {
                    if ($line.Trim()) { $stages += (($line -split '\s+')[0]) }
                }
                foreach ($f in (Get-ChildItem -LiteralPath $l0 -File | Sort-Object Name)) {
                    $rels += ("layer0/" + $f.Name)
                }
            }
            foreach ($n in ($rels | Sort-Object)) {
                $fp = Join-Path $dir ($n -replace '/', '\')
                if (-not (Test-Path -LiteralPath $fp)) { Fail "missing generated file $fp" }
                $files += [ordered]@{
                    path = $n
                    size_bytes = (Get-Item -LiteralPath $fp).Length
                    sha256 = (Sha256 $fp)
                }
            }
            $dump = Read-Json (Join-Path $dir "dump.json")
            $bank = @()
            for ($i = 0; $i -lt $NLayer; $i += $BlockSize) { $bank += ("ref_layer_{0:D2}.f32" -f $i) }
            $promptList += [ordered]@{
                id = $p.id
                text = $p.text
                ids = @($dump.ids)
                n_tokens = [int]$dump.n_tokens
                bank_files = $bank
                layer0_stages = $stages
                files = $files
            }
        }
        return [ordered]@{
            schema_version = 1
            kind = "inkling-pass0-reference"
            loop_count_forced = 1
            loop_count_original = 3
            softcap = $Softcap
            n_embd = $NEmbd
            n_layer = $NLayer
            n_vocab = $NVocab
            block_size = $BlockSize
            model = [ordered]@{
                file = (Split-Path -Leaf $Model)
                size_bytes = (Get-Item -LiteralPath $Model).Length
                sha256 = $modelSha
            }
            prompts = $promptList
            note = "Generated by tests/inkling_pass0_reference.ps1; see README.md for the recipe."
        }
    }

if ($ManifestOnly) {
    if (-not (Test-Path -LiteralPath $Model)) { Skip "model not found: $Model" }
    $modelSha = Sha256 $Model
    $manifest = Make-Manifest $Out
    Write-Json (Join-Path $Out "manifest.json") $manifest
    $n = ($manifest.prompts | ForEach-Object { $_.files.Count } | Measure-Object -Sum).Sum
    Write-Host "PASS0 REFERENCE: MANIFEST REBUILT ($n files, model $($modelSha.Substring(0,12))...)"
    exit 0
}

if ($Generate) {
    Build-Dir $Out
    $manifest = Make-Manifest $Out
    Write-Json (Join-Path $Out "manifest.json") $manifest

    if ($Twice) {
        $again = Join-Path $env:TEMP ("inkling-pass0-regen-" + $PID)
        Remove-Item $again -Recurse -Force -ErrorAction SilentlyContinue
        New-Item -ItemType Directory -Force -Path $again | Out-Null
        Build-Dir $again
        foreach ($p in $Prompts) {
            foreach ($n in @("ref_x_l1.f32", "ref_x_l2.f32", "ref_out_norm.f32",
                             "ref_logits_pre.f32", "ref_logits_post.f32")) {
                $a = Join-Path (Join-Path $Out $p.id) $n
                $b = Join-Path (Join-Path $again $p.id) $n
                if ((Sha256 $a) -ne (Sha256 $b)) { Fail "non-deterministic: $($p.id)/$n" }
            }
        }
        $l0a = Join-Path (Join-Path $Out "P1") "layer0"
        $l0b = Join-Path (Join-Path $again "P1") "layer0"
        if (Test-Path -LiteralPath $l0a) {
            foreach ($f in (Get-ChildItem -LiteralPath $l0a -Filter *.f32)) {
                if ((Sha256 $f.FullName) -ne (Sha256 (Join-Path $l0b $f.Name))) {
                    Fail "non-deterministic: P1/layer0/$($f.Name)"
                }
            }
        }
        Remove-Item $again -Recurse -Force -ErrorAction SilentlyContinue
        Write-Host "determinism: second run byte-identical"
    }

    $n = ($manifest.prompts | ForEach-Object { $_.files.Count } | Measure-Object -Sum).Sum
    Write-Host "PASS0 REFERENCE: GENERATED ($($Prompts.Count) prompts, $n files, model $($modelSha.Substring(0,12))...)"
    exit 0
}
