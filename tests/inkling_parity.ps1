#requires -Version 7.0
<#
.SYNOPSIS
    End-to-end Inkling-2 parity harness (INK-053).

.DESCRIPTION
    Runs the five parity stages against the pinned llama.cpp fixtures in
    tests/reference/inkling and prints a per-case PASS/FAIL/SKIP result with
    the first differing token/index.

    Stages and gates (test matrix section 5):

      fixtures   manifest hashes + counts + pinned commit (never edits them)
      tokenizer  INK-013 runner: 20/20 tokenizer prompts, U-T1 In+kling, no BOS
      chat       INK-013 runner: C1-C6 exact render (6/6)
      greedy     teacher-forced q8 on P1-P3: every step |dlogprob(chosen)| <= 0.6
                 and chosen in engine top-10; argmax agreement >= 14/16 per
                 prompt (optional with -SkipGreedy). Generated 16/16 is
                 diagnostic only; strict 16/16 moves to INK-061/M2.
      logits     step 0: argmax exact, top-10 >= 8/10, max abs(dlogprob) <= 1.0
                 (q8 envelope; CAP=30, inverted post-softcap logits)
      prefill    max abs(d) <= 1e-5 and top1 OK on both prefill reports

    Modes:
      -Check                 offline: validate fixtures only. Runtime stages
                             are SKIP, so the overall result is SKIP (exit 2).
      -Engine <exe>          run the runtime stages against this binary.
      -ReferenceDir <dir>    fixture root (default tests/reference/inkling).
      -SkipGreedy            pre-INK-030: greedy is optional (not required).
      -Pass0                 pre-INK-030: fetch first-step logits with
                             AULTRAI_INK_PASSES=1 and gate against
                             pass0/P*/ref_logits_pre.f32: top1 exact,
                             top-10 >= 9/10, max abs(dlogit) <= 1.0.
      -Only tokenizer|chat|greedy|logits|prefill|fixtures
      -Model <gguf>          defaults to the fixture model.path / INKLING_MODEL.
      -Json                  one deterministic JSON object on stdout, progress
                             on stderr. -Report <path> writes the same report.

    Exit codes: 0 = PASS, 1 = FAIL, 2 = SKIP. SKIP is never counted as PASS.

    INK-030 gate (pass 0 only):
        pwsh tests\inkling_parity.ps1 -Engine <exe> -SkipGreedy -Pass0
      tokenizer/chat pass, the forced 1-pass first-step logits match
      pass0 ref_logits_pre (top1 exact, top-10 >= 9/10, max abs(dlogit) <= 1.0),
      prefill passes. Greedy is intentionally not required. The companion
      tests\inkling\pass0_probe.ps1 + pass0_compare.py (INK-030) must also PASS
      for the full substage proof.

    INK-031 gate (loop passes complete):
        pwsh tests\inkling_parity.ps1 -Engine <exe>
      tokenizer 20/20, chat 6/6, teacher-forced greedy q8 on P1-P3,
      end-to-end logits step 0 and prefill. No SKIP allowed; exit 0 only.
      Generated greedy text is reported but does not gate M1.

    Determinism: the report contains no timestamps or durations. Two runs at
    temp 0 on the same binary produce byte-identical -Json/-Report output.

.NOTES
    Fixtures are read-only. Re-baseline with
    pwsh tests\inkling_reference.ps1 -Generate -LlamaDir <dir> (reviewed), or
    pwsh tests\inkling_pass0_reference.ps1 -Generate -LlamaDir <dir> for pass 0.
#>
[CmdletBinding()]
param(
    [switch]$Check,
    [string]$Engine = "",
    [string]$Model = $(if ($env:INKLING_MODEL) { $env:INKLING_MODEL } else { "" }),
    [string]$ReferenceDir = "",
    [switch]$SkipGreedy,
    [switch]$Pass0,
    [string[]]$Only = @(),
    [switch]$Json,
    [string]$Report = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$OutputEncoding = [Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)

$script:Root = Split-Path -Parent $PSScriptRoot
$script:Ref = if ($ReferenceDir) { [IO.Path]::GetFullPath($ReferenceDir) } else { Join-Path $PSScriptRoot 'reference\inkling' }
$script:Work = Join-Path ([IO.Path]::GetTempPath()) ('inkling-parity-' + [Guid]::NewGuid().ToString('N'))
$script:LogitsCache = @{}
$script:TokenChat = $null
$script:InputErrors = [System.Collections.Generic.List[string]]::new()
$script:ModelExplicit = ($Model -ne "")

# Gate constants (test matrix section 5, pass0_compare.py, INK-053 review).
$script:TopK = 10
$script:TopOverlapMin = 8          # end-to-end step-0 top-10
$script:MaxDLogprobStep0 = 1.0     # end-to-end step-0 q8 envelope
$script:TeacherForcedTol = 0.6     # per-step |dlogprob| of the reference choice
$script:TeacherForcedArgmaxMin = 14
$script:Pass0Tol = 1.0             # max |dlogit| against pass0 ref
$script:Pass0TopOverlapMin = 9
$script:Softcap = 30.0
$script:PrefillTol = 1e-5
$script:GreedyN = 16

New-Item -ItemType Directory -Force -Path $script:Work | Out-Null
if ($Engine -and (Test-Path -LiteralPath $Engine -PathType Leaf)) {
    $Engine = [IO.Path]::GetFullPath($Engine)
}

# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

function Read-Json([string]$Path) {
    $enc = [Text.UTF8Encoding]::new($false)
    return ([IO.File]::ReadAllText($Path, $enc) | ConvertFrom-Json -DateKind String)
}

function Read-Text([string]$Path) {
    $enc = [Text.UTF8Encoding]::new($false)
    return [IO.File]::ReadAllText($Path, $enc)
}

function Write-TextFile([string]$Path, [string]$Text) {
    [IO.File]::WriteAllText($Path, $Text, [Text.UTF8Encoding]::new($false))
}

function Get-Sha([string]$Path) {
    (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Say([string]$Message) {
    if ($Json) { [Console]::Error.WriteLine($Message) } else { Write-Host $Message }
}

function Fmt([double]$Value) {
    return $Value.ToString('0.######', [Globalization.CultureInfo]::InvariantCulture)
}

function First-Line([string]$Text) {
    if (-not $Text) { return "" }
    foreach ($line in ($Text -split "`r?`n")) {
        if ($line.Trim() -ne "") { return $line.Trim() }
    }
    return ""
}

function New-Stage([string]$Name) {
    return [ordered]@{
        name           = $Name
        selected       = $true
        required       = $true
        result         = 'SKIP'
        reason         = ''
        total          = 0
        passed         = 0
        failed         = 0
        skipped        = 0
        first_mismatch = $null
        cases          = @()
    }
}

function Set-Result([System.Collections.IDictionary]$Stage, [string[]]$Values) {
    if ($Values -contains 'FAIL') { $Stage.result = 'FAIL' }
    elseif ($Values -contains 'SKIP') { $Stage.result = 'SKIP' }
    elseif ($Values.Count -eq 0) { $Stage.result = 'SKIP' }
    else { $Stage.result = 'PASS' }
}

function Test-Unavailable($Run) {
    if ($null -eq $Run -or $Run.exit -eq 0) { return $false }
    $all = "$($Run.stdout)`n$($Run.stderr)"
    return ($all -match '(?i)(unknown option|unknown argument|unrecognized|invalid option|not supported|unsupported|not implemented|no (decode|prefill) graph|no such option|failed to (load|open|build|create)|FATAL|ERROR:)')
}

function Invoke-Engine([string[]]$Arguments, [hashtable]$Environment = @{}) {
    $psi = [Diagnostics.ProcessStartInfo]::new($Engine)
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.StandardOutputEncoding = [Text.UTF8Encoding]::new($false)
    $psi.StandardErrorEncoding = [Text.UTF8Encoding]::new($false)
    $psi.WorkingDirectory = $script:Work
    foreach ($key in $Environment.Keys) { $psi.Environment[[string]$key] = [string]$Environment[$key] }
    foreach ($a in $Arguments) { [void]$psi.ArgumentList.Add([string]$a) }
    $p = [Diagnostics.Process]::Start($psi)
    $outTask = $p.StandardOutput.ReadToEndAsync()
    $errTask = $p.StandardError.ReadToEndAsync()
    $p.WaitForExit()
    return [ordered]@{
        exit   = $p.ExitCode
        stdout = $outTask.Result
        stderr = $errTask.Result
    }
}

function Read-F32([string]$Path) {
    $bytes = [IO.File]::ReadAllBytes($Path)
    if ($bytes.Length -lt 4 -or ($bytes.Length % 4) -ne 0) { return ,@() }
    $n = [int]($bytes.Length / 4)
    $values = New-Object 'double[]' $n
    for ($i = 0; $i -lt $n; $i++) {
        $values[$i] = [double][BitConverter]::ToSingle($bytes, $i * 4)
    }
    return ,$values
}

function Get-Argmax([double[]]$Values) {
    if ($Values.Length -eq 0) { return -1 }
    $best = 0
    $value = $Values[0]
    for ($i = 1; $i -lt $Values.Length; $i++) {
        if ($Values[$i] -gt $value) { $value = $Values[$i]; $best = $i }
    }
    return $best
}

function Get-TopK([double[]]$Values, [int]$K) {
    if ($Values.Length -eq 0) { return ,@() }
    $count = [Math]::Min($K, $Values.Length)
    $idx = [int[]](0..($Values.Length - 1))
    [Array]::Sort($idx, [System.Comparison[int]] {
            param($a, $b)
            if ($Values[$a] -lt $Values[$b]) { return 1 }
            elseif ($Values[$a] -gt $Values[$b]) { return -1 }
            else { return $a.CompareTo($b) }
        })
    return $idx[0..($count - 1)]
}

function Get-LogProbs([double[]]$Values) {
    if ($Values.Length -eq 0) { return ,@() }
    $max = [double]::NegativeInfinity
    foreach ($v in $Values) { if ($v -gt $max) { $max = $v } }
    $sum = 0.0
    foreach ($v in $Values) { $sum += [Math]::Exp($v - $max) }
    $lse = $max + [Math]::Log($sum)
    $out = New-Object 'double[]' $Values.Length
    for ($i = 0; $i -lt $Values.Length; $i++) { $out[$i] = $Values[$i] - $lse }
    return ,$out
}

function Get-PreSoftcap([double[]]$Values) {
    $out = New-Object 'double[]' $Values.Length
    for ($i = 0; $i -lt $Values.Length; $i++) {
        $z = $Values[$i] / $script:Softcap
        if ($z -gt 0.999999) { $z = 0.999999 }
        if ($z -lt -0.999999) { $z = -0.999999 }
        $out[$i] = $script:Softcap * 0.5 * [Math]::Log((1.0 + $z) / (1.0 - $z))
    }
    return ,$out
}

function Compare-Vector([double[]]$Ours, [double[]]$Reference, [double]$Tolerance) {
    if ($Ours.Length -ne $Reference.Length) {
        return [ordered]@{ result = 'FAIL'; max_abs = [double]::PositiveInfinity; bad = -1; first = -1; reason = "length $($Ours.Length) != $($Reference.Length)" }
    }
    $max = 0.0
    $bad = 0
    $first = -1
    for ($i = 0; $i -lt $Ours.Length; $i++) {
        $d = [Math]::Abs($Ours[$i] - $Reference[$i])
        if ($d -gt $max) { $max = $d }
        if (-not [double]::IsFinite($Ours[$i]) -or -not [double]::IsFinite($Reference[$i]) -or $d -gt $Tolerance) {
            $bad++
            if ($first -lt 0) { $first = $i }
        }
    }
    return [ordered]@{
        result   = $(if ($bad -eq 0) { 'PASS' } else { 'FAIL' })
        max_abs  = $max
        bad      = $bad
        first    = $first
        reason   = ""
    }
}

function Compare-TextOrdinal([string]$Reference, [string]$Ours) {
    $n = [Math]::Min($Reference.Length, $Ours.Length)
    for ($i = 0; $i -lt $n; $i++) {
        if ($Reference[$i] -ne $Ours[$i]) { return $i }
    }
    if ($Reference.Length -ne $Ours.Length) { return $n }
    return -1
}

# ---------------------------------------------------------------------------
# fixtures: manifest + schema + counts (read-only)
# ---------------------------------------------------------------------------

function Test-Fixtures {
    $stage = [ordered]@{
        name           = 'fixtures'
        selected       = $true
        required       = $true
        result         = 'SKIP'
        reason         = ''
        commit         = $null
        model_sha256   = $null
        checked        = 0
        failed         = 0
        errors         = @()
        warnings       = @()
        counts         = [ordered]@{}
        pass0_checked  = 0
    }
    $errors = [System.Collections.Generic.List[string]]::new()
    $warnings = [System.Collections.Generic.List[string]]::new()
    # Provenance files are recorded in fixtures.manifest.json but are not used
    # to decide any gate. A hash mismatch there is a warning; a data fixture
    # mismatch (tokenizer/chat/greedy/logits/pass0) is a hard failure.
    $provenanceOnly = @('llama-version.txt', 'llama-binary.sha256')

    if (-not (Test-Path -LiteralPath $script:Ref -PathType Container)) {
        $stage.reason = "reference directory not found: $($script:Ref)"
        $stage.errors = @($stage.reason)
        return $stage
    }
    $manifestPath = Join-Path $script:Ref 'fixtures.manifest.json'
    if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
        $stage.reason = "missing fixtures.manifest.json in $($script:Ref)"
        $stage.errors = @($stage.reason)
        return $stage
    }

    try {
        $manifest = Read-Json $manifestPath
    } catch {
        $stage.result = 'FAIL'
        $stage.errors = @("invalid fixtures.manifest.json: $($_.Exception.Message)")
        $stage.failed = 1
        return $stage
    }

    if ($manifest.schema_version -ne 1 -or $manifest.kind -ne 'inkling-reference-manifest') {
        $errors.Add('fixtures.manifest.json: bad schema_version/kind')
    }

    $commitPath = Join-Path $script:Ref 'llama-commit.txt'
    if (-not (Test-Path -LiteralPath $commitPath -PathType Leaf)) {
        $errors.Add('missing llama-commit.txt')
        $commit = $null
    } else {
        $commit = (Read-Text $commitPath).Trim()
        if ($commit -notmatch '^[0-9a-f]{40}$') { $errors.Add("llama-commit.txt is not a 40-char SHA: '$commit'") }
    }
    $stage.commit = $commit
    if ($commit -and $manifest.llama_commit -ne $commit) {
        $errors.Add("manifest llama_commit $($manifest.llama_commit) != llama-commit.txt $commit")
    }

    foreach ($file in @($manifest.files)) {
        $rel = ([string]$file.path).Replace('/', '\')
        $path = Join-Path $script:Ref $rel
        $isProvenance = ($provenanceOnly -contains [string]$file.path)
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            if ($isProvenance) { $warnings.Add("provenance file missing: $($file.path)") }
            else { $errors.Add("missing fixture: $($file.path)") }
            continue
        }
        if ((Get-Item -LiteralPath $path).Length -ne [int64]$file.size_bytes) {
            if ($isProvenance) { $warnings.Add("provenance size mismatch: $($file.path)") }
            else { $errors.Add("size mismatch: $($file.path)") }
            continue
        }
        if ((Get-Sha $path) -ne [string]$file.sha256) {
            if ($isProvenance) { $warnings.Add("provenance sha256 mismatch: $($file.path)") }
            else { $errors.Add("sha256 mismatch: $($file.path)") }
            continue
        }
        $stage.checked++
    }

    $tok = $null
    $chat = $null
    $greedy = $null
    $logits = @()
    try {
        $tok = Read-Json (Join-Path $script:Ref 'tokenizer-prompts.json')
        if ($tok.schema_version -ne 1 -or $tok.kind -ne 'inkling-tokenizer-reference') { $errors.Add('tokenizer-prompts.json: bad schema_version/kind') }
        if (@($tok.prompts).Count -ne 20) { $errors.Add("tokenizer-prompts.json: expected 20 prompts, found $(@($tok.prompts).Count)") }
        if ([string]$tok.source -notlike 'llama.cpp*') { $errors.Add("tokenizer-prompts.json: source '$($tok.source)' is not authoritative") }
        if ($commit -and $tok.llama_commit -ne $commit) { $errors.Add('tokenizer-prompts.json: commit mismatch') }
        $stage.counts['tokenizer_prompts'] = @($tok.prompts).Count
    } catch { $errors.Add("invalid tokenizer-prompts.json: $($_.Exception.Message)") }

    try {
        $chat = Read-Json (Join-Path $script:Ref 'chat-cases.json')
        if ($chat.schema_version -ne 1 -or $chat.kind -ne 'inkling-chat-reference') { $errors.Add('chat-cases.json: bad schema_version/kind') }
        if (@($chat.cases).Count -ne 6) { $errors.Add("chat-cases.json: expected 6 cases, found $(@($chat.cases).Count)") }
        if ([string]$chat.source -notlike 'llama.cpp*') { $errors.Add("chat-cases.json: source '$($chat.source)' is not authoritative") }
        if ($commit -and $chat.llama_commit -ne $commit) { $errors.Add('chat-cases.json: commit mismatch') }
        $stage.counts['chat_cases'] = @($chat.cases).Count
    } catch { $errors.Add("invalid chat-cases.json: $($_.Exception.Message)") }

    try {
        $greedy = Read-Json (Join-Path $script:Ref 'greedy-prompts.json')
        if ($greedy.schema_version -ne 1 -or $greedy.kind -ne 'inkling-greedy-reference') { $errors.Add('greedy-prompts.json: bad schema_version/kind') }
        if (@($greedy.results).Count -ne 3) { $errors.Add("greedy-prompts.json: expected 3 results, found $(@($greedy.results).Count)") }
        foreach ($r in @($greedy.results)) {
            if (@($r.tokens).Count -ne $script:GreedyN) { $errors.Add("greedy-prompts.json: $($r.id) has $(@($r.tokens).Count) tokens, expected $($script:GreedyN)") }
        }
        if ([string]$greedy.source -notlike 'llama.cpp*') { $errors.Add("greedy-prompts.json: source '$($greedy.source)' is not authoritative") }
        if ($commit -and $greedy.llama_commit -ne $commit) { $errors.Add('greedy-prompts.json: commit mismatch') }
        $stage.counts['greedy_prompts'] = @($greedy.results).Count
    } catch { $errors.Add("invalid greedy-prompts.json: $($_.Exception.Message)") }

    foreach ($id in @('P1', 'P2', 'P3')) {
        $path = Join-Path $script:Ref "logits\$id.json"
        try {
            $doc = Read-Json $path
            if ($doc.schema_version -ne 1 -or $doc.kind -ne 'inkling-logits-reference') { $errors.Add("logits/$id.json: bad schema_version/kind") }
            if (@($doc.steps).Count -ne $script:GreedyN) { $errors.Add("logits/$id.json: expected $($script:GreedyN) steps, found $(@($doc.steps).Count)") }
            $first = @($doc.steps)[0]
            if (@($first.top).Count -lt $script:TopK) { $errors.Add("logits/$id.json: step 0 has fewer than $($script:TopK) top entries") }
            if ([string]$doc.source -notlike 'llama.cpp*') { $errors.Add("logits/$id.json: source '$($doc.source)' is not authoritative") }
            if ($commit -and $doc.llama_commit -ne $commit) { $errors.Add("logits/$id.json: commit mismatch") }
            $logits += $doc
        } catch { $errors.Add("invalid logits/$id.json: $($_.Exception.Message)") }
    }
    $stage.counts['logits_prompts'] = $logits.Count

    # Pass-0 reference (INK-058), optional for the end-to-end gate but required
    # by -Pass0. Verify every hash when the manifest is present.
    $pass0ManifestPath = Join-Path $script:Ref 'pass0\manifest.json'
    if (Test-Path -LiteralPath $pass0ManifestPath -PathType Leaf) {
        try {
            $p0 = Read-Json $pass0ManifestPath
            if ($p0.schema_version -ne 1 -or $p0.kind -ne 'inkling-pass0-reference') { $errors.Add('pass0/manifest.json: bad schema_version/kind') }
            if ($commit -and $p0.llama_commit -ne $commit) { $errors.Add('pass0/manifest.json: commit mismatch') }
            if ([double]$p0.softcap -ne $script:Softcap) { $errors.Add("pass0/manifest.json: softcap $($p0.softcap) != $($script:Softcap)") }
            foreach ($prompt in @($p0.prompts)) {
                foreach ($file in @($prompt.files)) {
                    $rel = ([string]$file.path).Replace('/', '\')
                    $path = Join-Path (Join-Path $script:Ref 'pass0') (Join-Path $prompt.id $rel)
                    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
                        $errors.Add("missing pass0 fixture: $($prompt.id)/$($file.path)")
                        continue
                    }
                    if ((Get-Item -LiteralPath $path).Length -ne [int64]$file.size_bytes) {
                        $errors.Add("size mismatch: pass0/$($prompt.id)/$($file.path)")
                        continue
                    }
                    if ((Get-Sha $path) -ne [string]$file.sha256) {
                        $errors.Add("sha256 mismatch: pass0/$($prompt.id)/$($file.path)")
                        continue
                    }
                    $stage.pass0_checked++
                }
            }
            $stage.counts['pass0_prompts'] = @($p0.prompts).Count
        } catch {
            $errors.Add("invalid pass0/manifest.json: $($_.Exception.Message)")
        }
    } else {
        $warnings.Add('pass0/manifest.json missing (INK-030 -Pass0 gate will SKIP)')
    }

    # Model identity: verify only when a model was explicitly supplied (or the
    # caller is running the engine). -Check stays fast without -Model.
    $fixtureModelSha = $null
    if ($null -ne $tok -and $null -ne $tok.model) { $fixtureModelSha = [string]$tok.model.sha256 }
    $stage.model_sha256 = $fixtureModelSha

    $stage.failed = $errors.Count
    $stage.errors = @($errors)
    $stage.warnings = @($warnings)
    if ($stage.failed -gt 0) { $stage.result = 'FAIL' }
    elseif ($stage.checked -eq 0) { $stage.result = 'SKIP' }
    else { $stage.result = 'PASS' }
    return $stage
}

# ---------------------------------------------------------------------------
# engine invocation helpers
# ---------------------------------------------------------------------------

function Get-TokenChatResult {
    if ($null -ne $script:TokenChat) { return $script:TokenChat }
    $errFile = Join-Path $script:Work 'test_tokenizer.err'
    $runner = Join-Path $PSScriptRoot 'test_tokenizer.ps1'
    $lines = @()
    $exit = 0
    try {
        $lines = @(& (Get-Command pwsh).Source -NoProfile -File $runner -Model $Model -Exe $Engine -Inkling -Json 2> $errFile)
        $exit = $LASTEXITCODE
    } catch {
        $script:TokenChat = [ordered]@{ exit = 1; doc = $null; reason = "failed to run test_tokenizer.ps1: $($_.Exception.Message)" }
        return $script:TokenChat
    }
    $jsonLine = $lines | ForEach-Object { "$_" } | Where-Object { $_ -match '^\s*\{' } | Select-Object -Last 1
    if (-not $jsonLine) {
        $reason = First-Line (Get-Content -LiteralPath $errFile -Raw -ErrorAction SilentlyContinue)
        if (-not $reason) { $reason = 'test_tokenizer.ps1 produced no JSON' }
        $script:TokenChat = [ordered]@{ exit = $exit; doc = $null; reason = $reason }
        return $script:TokenChat
    }
    try {
        $doc = $jsonLine | ConvertFrom-Json -DateKind String
    } catch {
        $script:TokenChat = [ordered]@{ exit = $exit; doc = $null; reason = "invalid JSON from test_tokenizer.ps1: $($_.Exception.Message)" }
        return $script:TokenChat
    }
    $script:TokenChat = [ordered]@{ exit = $exit; doc = $doc; reason = '' }
    return $script:TokenChat
}

function Get-TokenizerInvariants {
    $result = [ordered]@{ u_t1 = $false; u_t1_tokens = $null; no_bos = $false; bos = $null; reason = '' }
    $tokPath = Join-Path $script:Ref 'tokenizer-prompts.json'
    if (Test-Path -LiteralPath $tokPath -PathType Leaf) {
        try {
            $doc = Read-Json $tokPath
            $p9 = @($doc.prompts | Where-Object { $_.id -eq 'P9' })
            if ($p9.Count -eq 1) {
                $result.u_t1_tokens = (@($p9[0].tokens) -join '|')
                $result.u_t1 = ($result.u_t1_tokens -eq 'In|kling')
            }
        } catch { $result.reason = "cannot read tokenizer-prompts.json: $($_.Exception.Message)" }
    }
    if ($Engine) {
        $run = Invoke-Engine @('--model', $Model, '--info')
        if ($run.exit -ne 0) {
            $result.reason = "engine --info failed: $(First-Line $run.stderr)"
        } else {
            foreach ($line in ($run.stdout -split "`r?`n")) {
                if ($line -match '^eos/bos/pad\s*:\s*-?\d+\s*/\s*(-?\d+)\s*/') {
                    $result.bos = [int]$Matches[1]
                }
            }
            if ($null -eq $result.bos) {
                $result.reason = 'engine --info did not report eos/bos/pad'
            } else {
                $result.no_bos = ($result.bos -eq -1)
            }
        }
    } else {
        $result.reason = 'no -Engine'
    }
    return $result
}

# ---------------------------------------------------------------------------
# stage: tokenizer
# ---------------------------------------------------------------------------

function Invoke-TokenizerStage {
    $stage = New-Stage 'tokenizer'
    if (-not (OnlySelected 'tokenizer')) { $stage.selected = $false; $stage.required = $false; $stage.reason = 'not requested'; return $stage }
    if (-not $Engine) { $stage.reason = 'no -Engine (offline -Check)'; return $stage }

    $run = Get-TokenChatResult
    $inv = Get-TokenizerInvariants
    $stage['u_t1'] = $inv.u_t1
    $stage['u_t1_tokens'] = $inv.u_t1_tokens
    $stage['no_bos'] = $inv.no_bos
    $stage['bos'] = $inv.bos

    if ($null -eq $run.doc) {
        $stage.result = 'FAIL'
        $stage.reason = $run.reason
        return $stage
    }
    $section = $run.doc.tokenizer
    $stage.total = [int]$section.total
    $stage.passed = [int]$section.passed
    $stage.failed = [int]$section.failed
    $stage.skipped = [int]$section.skipped
    $stage.first_mismatch = $section.first_mismatch
    $stage['source'] = [string]$section.source

    if ($stage.failed -gt 0) { $stage.result = 'FAIL'; $stage.reason = 'tokenizer mismatch' }
    elseif ($stage.total -eq 0) { $stage.result = 'SKIP'; $stage.reason = 'tokenizer runner skipped all cases' }
    elseif ($stage.passed -ne 20 -or $stage.total -ne 20) { $stage.result = 'FAIL'; $stage.reason = "expected 20/20, got $($stage.passed)/$($stage.total)" }
    elseif ([string]$section.source -notlike 'llama.cpp*') { $stage.result = 'SKIP'; $stage.reason = "fixture source '$($section.source)' is not authoritative" }
    else { $stage.result = 'PASS' }

    if ($stage.result -eq 'PASS' -and -not $inv.u_t1) {        $stage.result = 'FAIL'
        $stage.reason = "U-T1: expected In|kling, got '$($inv.u_t1_tokens)'"
    }
    if ($stage.result -eq 'PASS' -and -not $inv.no_bos) {
        $stage.result = 'FAIL'
        $stage.reason = $inv.reason
        if ($null -ne $inv.bos) { $stage.reason = "no-BOS: expected bos=-1, got $($inv.bos)" }
    }
    return $stage
}

# ---------------------------------------------------------------------------
# stage: chat
# ---------------------------------------------------------------------------

function Invoke-ChatStage {
    $stage = New-Stage 'chat'
    if (-not (OnlySelected 'chat')) { $stage.selected = $false; $stage.required = $false; $stage.reason = 'not requested'; return $stage }
    if (-not $Engine) { $stage.reason = 'no -Engine (offline -Check)'; return $stage }

    $run = Get-TokenChatResult
    if ($null -eq $run.doc) { $stage.result = 'FAIL'; $stage.reason = $run.reason; return $stage }
    $section = $run.doc.chat
    $stage.total = [int]$section.total
    $stage.passed = [int]$section.passed
    $stage.failed = [int]$section.failed
    $stage.skipped = [int]$section.skipped
    $stage.first_mismatch = $section.first_mismatch
    $stage['harness'] = [string]$section.harness
    $stage['source'] = [string]$section.source

    if ($stage.failed -gt 0) { $stage.result = 'FAIL'; $stage.reason = 'chat render mismatch' }
    elseif ($stage.total -eq 0) { $stage.result = 'SKIP'; $stage.reason = 'chat runner skipped all cases' }
    elseif ($stage.passed -ne 6 -or $stage.total -ne 6) { $stage.result = 'FAIL'; $stage.reason = "expected 6/6, got $($stage.passed)/$($stage.total)" }
    elseif ([string]$section.source -notlike 'llama.cpp*') { $stage.result = 'SKIP'; $stage.reason = "fixture source '$($section.source)' is not authoritative" }
    else { $stage.result = 'PASS' }
    return $stage
}

# ---------------------------------------------------------------------------
# stage: greedy
# ---------------------------------------------------------------------------

function Get-IdsFromText([string]$Text) {
    $file = Join-Path $script:Work ('tokens-' + [Guid]::NewGuid().ToString('N') + '.txt')
    try {
        Write-TextFile $file $Text
        $run = Invoke-Engine @('--tokenize-file', $file, '--model', $Model)
        if ($run.exit -ne 0) { return $null }
        foreach ($line in ($run.stdout -split "`r?`n")) {
            if ($line -match '^ids:(.*)$') {
                $parts = $Matches[1].Trim()
                if ($parts -eq '') { return ,@() }
                return ,@($parts -split '\s+' | ForEach-Object { [int]$_ })
            }
        }
        return $null
    } finally {
        Remove-Item -LiteralPath $file -Force -ErrorAction SilentlyContinue
    }
}

function Compare-GeneratedGreedy($Reference) {
    # Diagnostic only: generated 16/16 is not an M1 gate (INK-061/M2).
    $result = [ordered]@{
        result         = 'SKIP'
        reason         = ''
        tokens_matched = 0
        tokens_total   = @($Reference.tokens).Count
        text_match     = $false
        first_mismatch = $null
    }
    $run = Invoke-Engine @('--gen-raw', [string]$Reference.prompt, '-n', "$($script:GreedyN)", '--temp', '0', '--top-k', '1', '--top-p', '1', '--model', $Model)
    if (Test-Unavailable $run) {
        $result.reason = "generation unavailable: $(First-Line $run.stderr)"
        return $result
    }
    if ($run.exit -ne 0) {
        $result.reason = "engine exited $($run.exit): $(First-Line $run.stderr)"
        return $result
    }
    $gotText = ($run.stdout -replace "`r`n", "`n")
    if ($gotText.Length -eq 0) { $result.reason = 'engine produced no tokens'; return $result }
    $result['text'] = $gotText

    $refText = [string]$Reference.text
    $refIds = @($Reference.tokens)
    $textIndex = Compare-TextOrdinal $refText $gotText
    if ($textIndex -lt 0) {
        $result.result = 'PASS'
        $result.text_match = $true
        $result.tokens_matched = $refIds.Count
        return $result
    }

    $gotIds = Get-IdsFromText $gotText
    $matched = 0
    if ($null -ne $gotIds) {
        $n = [Math]::Min($refIds.Count, $gotIds.Count)
        while ($matched -lt $n -and [int]$refIds[$matched] -eq [int]$gotIds[$matched]) { $matched++ }
        $gotId = if ($matched -lt $gotIds.Count) { [int]$gotIds[$matched] } else { $null }
    } else {
        $gotId = $null
    }
    $refId = if ($matched -lt $refIds.Count) { [int]$refIds[$matched] } else { $null }
    $result.result = 'FAIL'
    $result.tokens_matched = $matched
    $result.first_mismatch = [ordered]@{
        index      = $matched
        ref        = $refId
        got        = $gotId
        text_index = $textIndex
        ref_char   = ('U+{0:X4}' -f [int][char]$refText[$textIndex])
        got_char   = ('U+{0:X4}' -f [int][char]$gotText[$textIndex])
    }
    return $result
}

function Get-TeacherForcedSteps($Reference, $ReferenceLogits) {
    $result = [ordered]@{
        result                  = 'SKIP'
        reason                  = ''
        steps                   = @()
        argmax_agreement        = 0
        max_abs_dlogprob_chosen = $null
        first_mismatch          = $null
    }
    $promptIds = @($Reference.prompt_ids)
    $chosenIds = @($Reference.tokens)
    if ($promptIds.Count -eq 0 -or $chosenIds.Count -eq 0) {
        $result.reason = 'fixture has no prompt_ids/tokens'
        return $result
    }
    $ids = @($promptIds) + @($chosenIds)
    $dir = Join-Path $script:Work ("teacher-" + [string]$Reference.id)
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $run = Invoke-Engine @('--logits-ids', ($ids -join ','), '--logits-prompt', "$($promptIds.Count)", '--logits-dir', $dir, '--model', $Model)
    if (Test-Unavailable $run) {
        $result.reason = "teacher-forced logits unavailable: $(First-Line $run.stderr)"
        return $result
    }
    if ($run.exit -ne 0) {
        $result.result = 'FAIL'
        $result.reason = "engine exited $($run.exit): $(First-Line $run.stderr)"
        return $result
    }

    $steps = @()
    $argmaxMatches = 0
    $maxDelta = 0.0
    for ($k = 0; $k -lt $script:GreedyN; $k++) {
        $path = Join-Path $dir ('step_{0:D2}.f32' -f $k)
        $chosen = [int]$chosenIds[$k]
        $referenceStep = @($ReferenceLogits.steps)[$k]
        $refLogprob = [double]$referenceStep.chosen.logprob
        if ([int]$referenceStep.chosen.id -ne $chosen) {
            $result.result = 'FAIL'
            $result.reason = "fixture mismatch at step ${k}: greedy token $chosen != logits chosen $($referenceStep.chosen.id)"
            $result.first_mismatch = [ordered]@{ index = $k; kind = 'fixture'; ref = $chosen; got = [int]$referenceStep.chosen.id }
            return $result
        }
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            $result.result = 'FAIL'
            $result.reason = "missing teacher-forced step file step_$('{0:D2}' -f $k).f32"
            $result.first_mismatch = [ordered]@{ index = $k; kind = 'missing-step'; ref = $chosen; got = $null }
            return $result
        }
        $vector = Read-F32 $path
        if ($vector.Length -lt 1024) {
            $result.result = 'FAIL'
            $result.reason = "short teacher-forced step vector at $k"
            $result.first_mismatch = [ordered]@{ index = $k; kind = 'short-vector'; ref = $chosen; got = $vector.Length }
            return $result
        }
        $logProbs = Get-LogProbs $vector
        $ourLogprob = [double]$logProbs[$chosen]
        $delta = [Math]::Abs($ourLogprob - $refLogprob)
        $ourArgmax = Get-Argmax $vector
        $ourTop = @(Get-TopK $vector $script:TopK)
        $inTop = ($ourTop -contains $chosen)
        $argmaxMatch = ($ourArgmax -eq $chosen)
        if ($argmaxMatch) { $argmaxMatches++ }
        if ($delta -gt $maxDelta) { $maxDelta = $delta }
        $ok = ($delta -le $script:TeacherForcedTol) -and $inTop
        $step = [ordered]@{
            index           = $k
            chosen          = $chosen
            argmax_ours     = $ourArgmax
            argmax_match    = $argmaxMatch
            chosen_in_top10 = $inTop
            ref_logprob     = $refLogprob
            our_logprob     = $ourLogprob
            dlogprob        = $delta
            result          = $(if ($ok) { 'PASS' } else { 'FAIL' })
        }
        $steps += $step
        if (-not $ok -and $null -eq $result.first_mismatch) {
            $result.first_mismatch = [ordered]@{
                index       = $k
                kind        = $(if (-not $inTop) { 'chosen-not-in-top10' } else { 'dlogprob' })
                ref         = $chosen
                got         = $ourLogprob
                ref_logprob = $refLogprob
                dlogprob    = $delta
                in_top10    = $inTop
            }
        }
    }

    $result.steps = @($steps)
    $result.argmax_agreement = $argmaxMatches
    $result.max_abs_dlogprob_chosen = $maxDelta
    $stepFailures = @($steps | Where-Object { $_.result -ne 'PASS' })
    if ($stepFailures.Count -gt 0) {
        $result.result = 'FAIL'
        $result.reason = "$($stepFailures.Count)/$($script:GreedyN) teacher-forced steps out of contract"
        return $result
    }
    if ($argmaxMatches -lt $script:TeacherForcedArgmaxMin) {
        $result.result = 'FAIL'
        $result.reason = "teacher-forced argmax $argmaxMatches/$($script:GreedyN) < $($script:TeacherForcedArgmaxMin)"
        if ($null -eq $result.first_mismatch) {
            $firstArg = @($steps | Where-Object { -not $_.argmax_match })[0]
            $result.first_mismatch = [ordered]@{ index = $firstArg.index; kind = 'argmax'; ref = $firstArg.chosen; got = $firstArg.argmax_ours }
        }
        return $result
    }
    $result.result = 'PASS'
    return $result
}

function Invoke-GreedyStage {
    $stage = New-Stage 'greedy'
    if (-not (OnlySelected 'greedy')) { $stage.selected = $false; $stage.required = $false; $stage.reason = 'not requested'; return $stage }
    if ($SkipGreedy) { $stage.required = $false; $stage.reason = 'disabled by -SkipGreedy (pre-INK-030)'; return $stage }
    if (-not $Engine) { $stage.reason = 'no -Engine (offline -Check)'; return $stage }

    $doc = Read-Json (Join-Path $script:Ref 'greedy-prompts.json')
    foreach ($reference in @($doc.results)) {
        $stage.total++
        $id = [string]$reference.id
        $referenceLogits = Read-Json (Join-Path $script:Ref "logits\$id.json")
        $teacher = Get-TeacherForcedSteps $reference $referenceLogits
        $case = [ordered]@{
            id                      = $id
            result                  = $teacher.result
            gate                    = 'teacher-forced-q8'
            argmax_agreement        = $teacher.argmax_agreement
            max_abs_dlogprob_chosen = $teacher.max_abs_dlogprob_chosen
            steps                   = $teacher.steps
            generated               = $null
            first_mismatch          = $teacher.first_mismatch
        }
        if ($teacher.result -eq 'SKIP') {
            $stage.result = 'SKIP'
            $stage.reason = $teacher.reason
            $stage.skipped++
            $stage.cases += @($case)
            return $stage
        }

        # Generated 16/16 is diagnostic only. It never changes the stage gate.
        $generated = Compare-GeneratedGreedy $reference
        $case.generated = $generated
        if ($teacher.result -eq 'FAIL') {
            $stage.failed++
            if ($null -eq $stage.first_mismatch) {
                $stage.first_mismatch = "$id@" + $(if ($teacher.first_mismatch) { $teacher.first_mismatch.index } else { 0 })
            }
        } else {
            $stage.passed++
        }
        $stage.cases += @($case)
    }

    if ($stage.failed -gt 0) { $stage.result = 'FAIL'; $stage.reason = 'teacher-forced greedy gate failed' }
    elseif ($stage.total -eq 0) { $stage.result = 'SKIP'; $stage.reason = 'no greedy fixtures' }
    else { $stage.result = 'PASS' }
    return $stage
}

# ---------------------------------------------------------------------------
# stage: logits (step 0, end-to-end + optional pass-0)
# ---------------------------------------------------------------------------

function Get-FirstStepLogits([string]$Id, [string]$Prompt) {
    if ($script:LogitsCache.ContainsKey($Id)) { return $script:LogitsCache[$Id] }
    $bin = Join-Path $script:Work ("logits-$Id.f32")
    $run = Invoke-Engine @('--logits-raw', $Prompt, '-n', '1', '--temp', '0', '--logits-bin', $bin, '--model', $Model)
    if (Test-Unavailable $run) {
        $result = [ordered]@{ result = 'SKIP'; reason = "engine logits unavailable: $(First-Line $run.stderr)"; vector = $null }
        $script:LogitsCache[$Id] = $result
        return $result
    }
    if ($run.exit -ne 0) {
        $result = [ordered]@{ result = 'FAIL'; reason = "engine exited $($run.exit): $(First-Line $run.stderr)"; vector = $null }
        $script:LogitsCache[$Id] = $result
        return $result
    }
    if (-not (Test-Path -LiteralPath $bin -PathType Leaf)) {
        $result = [ordered]@{ result = 'SKIP'; reason = 'engine did not write --logits-bin'; vector = $null }
        $script:LogitsCache[$Id] = $result
        return $result
    }
    $vector = Read-F32 $bin
    if ($vector.Length -lt 1024) {
        $result = [ordered]@{ result = 'FAIL'; reason = "logits vector too short: $($vector.Length) floats"; vector = $null }
        $script:LogitsCache[$Id] = $result
        return $result
    }
    $result = [ordered]@{ result = 'PASS'; reason = ''; vector = $vector }
    $script:LogitsCache[$Id] = $result
    return $result
}

function Get-Pass0Logits([string]$Id, [string]$Prompt) {
    # Pass-0 comparison must force exactly one loop pass; comparing the merged
    # 3-pass graph to the 1-pass INK-058 reference is meaningless.
    $key = "pass0:$Id"
    if ($script:LogitsCache.ContainsKey($key)) { return $script:LogitsCache[$key] }
    $bin = Join-Path $script:Work ("pass0-$Id.f32")
    $run = Invoke-Engine -Arguments @('--logits-raw', $Prompt, '-n', '1', '--temp', '0', '--logits-bin', $bin, '--model', $Model) -Environment @{ AULTRAI_INK_PASSES = '1' }
    if (Test-Unavailable $run) {
        $result = [ordered]@{ result = 'SKIP'; reason = "engine pass-0 logits unavailable: $(First-Line $run.stderr)"; vector = $null }
        $script:LogitsCache[$key] = $result
        return $result
    }
    if ($run.exit -ne 0) {
        $result = [ordered]@{ result = 'FAIL'; reason = "engine exited $($run.exit): $(First-Line $run.stderr)"; vector = $null }
        $script:LogitsCache[$key] = $result
        return $result
    }
    if (-not (Test-Path -LiteralPath $bin -PathType Leaf)) {
        $result = [ordered]@{ result = 'SKIP'; reason = 'engine did not write --logits-bin with AULTRAI_INK_PASSES=1'; vector = $null }
        $script:LogitsCache[$key] = $result
        return $result
    }
    $vector = Read-F32 $bin
    if ($vector.Length -lt 1024) {
        $result = [ordered]@{ result = 'FAIL'; reason = "pass-0 logits vector too short: $($vector.Length) floats"; vector = $null }
        $script:LogitsCache[$key] = $result
        return $result
    }
    $result = [ordered]@{ result = 'PASS'; reason = ''; vector = $vector }
    $script:LogitsCache[$key] = $result
    return $result
}

function Compare-EndToEndLogits([string]$Id, [double[]]$Vector, $Reference) {
    $case = [ordered]@{
        id                 = $Id
        result             = 'FAIL'
        argmax_ref         = $null
        argmax_ours        = $null
        top10_overlap      = 0
        max_abs_dlogprob   = $null
        first_mismatch     = $null
    }
    $step = @($Reference.steps)[0]
    $refTop = @($step.top)
    $refArg = [int]$step.chosen.id
    $case.argmax_ref = $refArg
    $oursArg = Get-Argmax $Vector
    $case.argmax_ours = $oursArg

    $logProbs = Get-LogProbs $Vector
    $ourTop = @(Get-TopK $Vector $script:TopK)
    $refSet = @{}
    foreach ($t in $refTop) { $refSet[[int]$t.id] = $true }
    $overlap = 0
    foreach ($id in $ourTop) { if ($refSet.ContainsKey([int]$id)) { $overlap++ } }
    $case.top10_overlap = $overlap

    $maxDelta = 0.0
    $worstId = -1
    foreach ($t in $refTop) {
        $rid = [int]$t.id
        $delta = if ($rid -ge 0 -and $rid -lt $logProbs.Length) { [Math]::Abs($logProbs[$rid] - [double]$t.logprob) } else { [double]::PositiveInfinity }
        if ($delta -gt $maxDelta) { $maxDelta = $delta; $worstId = $rid }
    }
    $case.max_abs_dlogprob = $maxDelta

    $argOk = ($oursArg -eq $refArg)
    $overlapOk = ($overlap -ge $script:TopOverlapMin)
    $deltaOk = ($maxDelta -le $script:MaxDLogprobStep0)
    if ($argOk -and $overlapOk -and $deltaOk) {
        $case.result = 'PASS'
    } else {
        if (-not $argOk) {
            $case.first_mismatch = [ordered]@{ index = 0; kind = 'argmax'; ref = $refArg; got = $oursArg }
        } elseif (-not $overlapOk) {
            $missing = @($refTop | ForEach-Object { [int]$_.id } | Where-Object { $ourTop -notcontains $_ })
            $case.first_mismatch = [ordered]@{ index = 0; kind = 'top10'; ref = ">= $($script:TopOverlapMin)/$($script:TopK)"; got = "$overlap/$($script:TopK)"; missing = $missing }
        } else {
            $case.first_mismatch = [ordered]@{ index = 0; kind = 'dlogprob'; ref = "< $($script:MaxDLogprobStep0)"; got = $maxDelta; token = $worstId }
        }
    }
    return $case
}

function Compare-Pass0Logits([string]$Id, [double[]]$Vector) {
    $case = [ordered]@{
        id               = $Id
        result           = 'FAIL'
        argmax_ref       = $null
        argmax_ours      = $null
        max_abs_logit    = $null
        top10_overlap    = 0
        first_mismatch   = $null
    }
    $refPath = Join-Path (Join-Path $script:Ref 'pass0') (Join-Path $Id 'ref_logits_pre.f32')
    if (-not (Test-Path -LiteralPath $refPath -PathType Leaf)) {
        $case.result = 'SKIP'
        $case.first_mismatch = [ordered]@{ index = 0; kind = 'reference'; ref = $refPath; got = 'missing' }
        return $case
    }
    $reference = Read-F32 $refPath
    $ours = Get-PreSoftcap $Vector
    $cmp = Compare-Vector $ours $reference $script:Pass0Tol
    $refArg = Get-Argmax $reference
    $ourArg = Get-Argmax $ours
    $case.argmax_ref = $refArg
    $case.argmax_ours = $ourArg
    $case.max_abs_logit = $cmp.max_abs
    $refTop = @(Get-TopK $reference $script:TopK)
    $ourTop = @(Get-TopK $ours $script:TopK)
    $case.top10_overlap = @($ourTop | Where-Object { $refTop -contains $_ }).Count

    $argOk = ($ourArg -eq $refArg)
    $topOk = ($case.top10_overlap -ge $script:Pass0TopOverlapMin)
    $maxOk = ($cmp.max_abs -le $script:Pass0Tol)
    if ($argOk -and $topOk -and $maxOk) {
        $case.result = 'PASS'
    } elseif (-not $argOk) {
        $case.first_mismatch = [ordered]@{ index = 0; kind = 'argmax'; ref = $refArg; got = $ourArg }
    } elseif (-not $topOk) {
        $case.first_mismatch = [ordered]@{ index = 0; kind = 'top10'; ref = ">= $($script:Pass0TopOverlapMin)/$($script:TopK)"; got = "$($case.top10_overlap)/$($script:TopK)" }
    } else {
        $case.first_mismatch = [ordered]@{ index = $cmp.first; kind = 'max_abs'; ref = "<= $($script:Pass0Tol)"; got = $cmp.max_abs }
    }
    return $case
}

function Invoke-LogitsStage {
    $stage = New-Stage 'logits'
    if (-not (OnlySelected 'logits')) { $stage.selected = $false; $stage.required = $false; $stage.reason = 'not requested'; return $stage }
    if (-not $Engine) { $stage.reason = 'no -Engine (offline -Check)'; return $stage }

    $greedy = Read-Json (Join-Path $script:Ref 'greedy-prompts.json')
    $caseResults = @()
    $pass0Required = [bool]$Pass0
    $pass0Cases = @()
    foreach ($reference in @($greedy.results)) {
        $id = [string]$reference.id
        $stage.total++
        $got = Get-FirstStepLogits $id ([string]$reference.prompt)
        if ($got.result -eq 'SKIP') {
            $stage.result = 'SKIP'
            $stage.reason = $got.reason
            $stage.skipped++
            return $stage
        }
        if ($got.result -eq 'FAIL') {
            $case = [ordered]@{ id = $id; result = 'FAIL'; first_mismatch = [ordered]@{ index = 0; kind = 'engine'; ref = 'logits'; got = $got.reason } }
            $caseResults += $case
            $stage.failed++
            if ($null -eq $stage.first_mismatch) { $stage.first_mismatch = "$id@0" }
        } else {
            $doc = Read-Json (Join-Path $script:Ref "logits\$id.json")
            $case = Compare-EndToEndLogits $id $got.vector $doc
            $caseResults += $case
            if ($case.result -eq 'PASS') { $stage.passed++ }
            else {
                $stage.failed++
                if ($null -eq $stage.first_mismatch) { $stage.first_mismatch = "$id@0" }
            }
        }
        if ($pass0Required) {
            $p0got = Get-Pass0Logits $id ([string]$reference.prompt)
            if ($p0got.result -eq 'SKIP') {
                $pass0Cases += [ordered]@{ id = $id; result = 'SKIP'; first_mismatch = [ordered]@{ index = 0; kind = 'engine'; ref = 'pass0 logits'; got = $p0got.reason } }
            } elseif ($p0got.result -eq 'FAIL') {
                $pass0Cases += [ordered]@{ id = $id; result = 'FAIL'; first_mismatch = [ordered]@{ index = 0; kind = 'engine'; ref = 'pass0 logits'; got = $p0got.reason } }
            } else {
                $pass0Cases += Compare-Pass0Logits $id $p0got.vector
            }
        }
    }
    $stage.cases = @($caseResults)

    if ($pass0Required) {
        $p0 = [ordered]@{ result = 'SKIP'; reason = ''; cases = @($pass0Cases); passed = 0; failed = 0; skipped = 0 }
        foreach ($c in $pass0Cases) {
            if ($c.result -eq 'PASS') { $p0.passed++ }
            elseif ($c.result -eq 'SKIP') { $p0.skipped++ }
            else { $p0.failed++ }
        }
        if ($p0.failed -gt 0) { $p0.result = 'FAIL' }
        elseif ($p0.passed -eq $pass0Cases.Count -and $pass0Cases.Count -gt 0) { $p0.result = 'PASS' }
        else { $p0.result = 'SKIP'; $p0.reason = 'pass-0 reference incomplete' }
        $stage['pass0'] = $p0
    }

    $parts = @()
    if ($stage.failed -gt 0) { $parts += 'FAIL' }
    if ($pass0Required -and $stage['pass0'].result -eq 'FAIL') { $parts += 'FAIL' }
    if ($parts -contains 'FAIL') { $stage.result = 'FAIL'; $stage.reason = 'logits gate failed' }
    elseif ($pass0Required -and $stage['pass0'].result -eq 'SKIP') { $stage.result = 'SKIP'; $stage.reason = 'pass-0 reference incomplete' }
    elseif ($stage.failed -gt 0) { $stage.result = 'FAIL' }
    elseif ($stage.passed -eq $stage.total -and $stage.total -gt 0) { $stage.result = 'PASS' }
    else { $stage.result = 'SKIP'; if (-not $stage.reason) { $stage.reason = 'no logits cases' } }
    return $stage
}

# ---------------------------------------------------------------------------
# stage: prefill (decode vs token-by-token)
# ---------------------------------------------------------------------------

function Invoke-PrefillStage {
    $stage = New-Stage 'prefill'
    if (-not (OnlySelected 'prefill')) { $stage.selected = $false; $stage.required = $false; $stage.reason = 'not requested'; return $stage }
    if (-not $Engine) { $stage.reason = 'no -Engine (offline -Check)'; return $stage }

    $greedy = Read-Json (Join-Path $script:Ref 'greedy-prompts.json')
    $prompt = [string](@($greedy.results)[0].prompt)
    $run = Invoke-Engine @('--test-prefill', $prompt, '--model', $Model)
    if (Test-Unavailable $run) {
        $stage.result = 'SKIP'
        $stage.reason = "engine prefill report unavailable: $(First-Line $run.stderr)"
        return $stage
    }
    if ($run.exit -ne 0) {
        $stage.result = 'FAIL'
        $stage.reason = "engine exited $($run.exit): $(First-Line $run.stderr)"
        return $stage
    }

    $cases = @()
    foreach ($line in ($run.stdout -split "`r?`n")) {
        if ($line -match '^logits \((.+?)\)\s+max\|d\|=([0-9eE+\-.]+)\s+mean\|d\|=[0-9eE+\-.]+\s+rel=[0-9eE+\-.]+\s+top1 (\d+)/(\d+) (OK|MISMATCH)') {
            $label = $Matches[1]
            $maxAbs = [double]::Parse($Matches[2], [Globalization.CultureInfo]::InvariantCulture)
            $top1Ok = ($Matches[5] -eq 'OK')
            $case = [ordered]@{
                id             = $label
                result         = 'FAIL'
                max_abs        = $maxAbs
                top1_ref       = [int]$Matches[3]
                top1_ours      = [int]$Matches[4]
                first_mismatch = $null
            }
            if ($top1Ok -and $maxAbs -le $script:PrefillTol) { $case.result = 'PASS' }
            elseif (-not $top1Ok) { $case.first_mismatch = [ordered]@{ index = 0; kind = 'top1'; ref = $case.top1_ref; got = $case.top1_ours } }
            else { $case.first_mismatch = [ordered]@{ index = 0; kind = 'max_abs'; ref = "<= $($script:PrefillTol)"; got = $maxAbs } }
            $cases += $case
        }
    }
    if ($cases.Count -lt 2) {
        $stage.result = 'SKIP'
        $stage.reason = 'engine --test-prefill produced no parsable report'
        return $stage
    }
    $stage.cases = @($cases)
    $stage.total = $cases.Count
    foreach ($c in $cases) {
        if ($c.result -eq 'PASS') { $stage.passed++ } else { $stage.failed++ }
    }
    if ($stage.failed -gt 0) { $stage.result = 'FAIL'; $stage.reason = 'prefill mismatch'; $stage.first_mismatch = '0' }
    else { $stage.result = 'PASS' }
    return $stage
}

# ---------------------------------------------------------------------------
# selection / report
# ---------------------------------------------------------------------------

function OnlySelected([string]$Name) {
    return ($script:OnlySet.Count -eq 0 -or $script:OnlySet.ContainsKey($Name))
}

$script:OnlySet = @{}
foreach ($entry in $Only) {
    foreach ($part in ($entry -split '[,\s]+')) {
        if ($part -eq '') { continue }
        $name = $part.ToLowerInvariant()
        if (@('fixtures', 'tokenizer', 'chat', 'greedy', 'logits', 'prefill') -notcontains $name) {
            $script:InputErrors.Add("unknown -Only stage '$part'")
        } else {
            $script:OnlySet[$name] = $true
        }
    }
}

$runMode = (-not $Check) -and ($Engine -ne '')
if (-not $Check -and $Engine -eq '') { $Check = $true }

$fixtureStage = Test-Fixtures
if (-not $Model -and $null -ne $fixtureStage -and $fixtureStage.commit) {
    try {
        $tokDoc = Read-Json (Join-Path $script:Ref 'tokenizer-prompts.json')
        if ($tokDoc.model -and $tokDoc.model.path) { $Model = [string]$tokDoc.model.path }
    } catch { }
}

# The fixture model is only hashed when a run was requested or -Model was
# explicit; -Check without -Model stays fast. A mismatch is a hard failure:
# parity against a different model file is meaningless.
$modelShaSource = 'fixture'
if ($Model -and (Test-Path -LiteralPath $Model -PathType Leaf)) {
    $Model = [IO.Path]::GetFullPath($Model)
}
if ($Model -and (Test-Path -LiteralPath $Model -PathType Leaf) -and ($runMode -or $script:ModelExplicit)) {
    $expectedSha = $fixtureStage.model_sha256
    $actualSha = Get-Sha $Model
    $fixtureStage.model_sha256 = $actualSha
    $modelShaSource = 'computed'
    if ($expectedSha -and $actualSha -ne $expectedSha) {
        $fixtureStage.result = 'FAIL'
        $fixtureStage.failed = [int]$fixtureStage.failed + 1
        $fixtureStage.errors = @($fixtureStage.errors) + @("model SHA256 $actualSha != fixture $expectedSha")
    }
} elseif ($script:ModelExplicit -and -not (Test-Path -LiteralPath $Model -PathType Leaf)) {
    $fixtureStage.result = 'FAIL'
    $fixtureStage.failed = [int]$fixtureStage.failed + 1
    $fixtureStage.errors = @($fixtureStage.errors) + @("model not found: $Model")
}

if ($Engine -and -not (Test-Path -LiteralPath $Engine -PathType Leaf)) {
    $script:InputErrors.Add("engine executable not found: $Engine")
}
$engineReady = ($Engine -ne '') -and (Test-Path -LiteralPath $Engine -PathType Leaf)
$modelReady = ($Model -ne '') -and (Test-Path -LiteralPath $Model -PathType Leaf)

$stages = [ordered]@{}
$stages['fixtures'] = $fixtureStage

if ($runMode -and -not $engineReady) {
    foreach ($name in @('tokenizer', 'chat', 'greedy', 'logits', 'prefill')) {
        $s = New-Stage $name
        $s.selected = OnlySelected $name
        $s.required = $s.selected -and -not ($name -eq 'greedy' -and $SkipGreedy)
        if (-not $s.selected) { $s.reason = 'not requested' }
        else { $s.reason = 'engine not ready (no -Engine executable)' }
        $stages[$name] = $s
    }
} else {
    $stages['tokenizer'] = Invoke-TokenizerStage
    $stages['chat'] = Invoke-ChatStage
    $stages['greedy'] = Invoke-GreedyStage
    if ($runMode -and -not $modelReady) {
        $s = New-Stage 'logits'
        $s.selected = OnlySelected 'logits'
        $s.required = $s.selected
        if ($s.selected) { $s.reason = "model not found: $Model" } else { $s.reason = 'not requested'; $s.required = $false }
        $stages['logits'] = $s
        $p = New-Stage 'prefill'
        $p.selected = OnlySelected 'prefill'
        $p.required = $p.selected
        if ($p.selected) { $p.reason = "model not found: $Model" } else { $p.reason = 'not requested'; $p.required = $false }
        $stages['prefill'] = $p
    } else {
        $stages['logits'] = Invoke-LogitsStage
        $stages['prefill'] = Invoke-PrefillStage
    }
}

# Overall verdict only counts required, selected stages.
$requiredResults = @()
foreach ($s in $stages.Values) {
    if ($s['selected'] -and $s['required']) { $requiredResults += [string]$s.result }
}
$overall = if ($requiredResults -contains 'FAIL') { 'FAIL' }
elseif ($script:InputErrors.Count -gt 0) { 'FAIL' }
elseif ($requiredResults -contains 'SKIP') { 'SKIP' }
elseif ($requiredResults.Count -eq 0) { 'SKIP' }
else { 'PASS' }
$exitCode = if ($overall -eq 'PASS') { 0 } elseif ($overall -eq 'FAIL') { 1 } else { 2 }

$engineCommit = 'unknown'
try {
    $rev = & git -C $script:Root rev-parse HEAD 2>$null
    if ($LASTEXITCODE -eq 0 -and $rev) { $engineCommit = ([string]($rev | Select-Object -First 1)).Trim() }
} catch { }
$engineSha = if ($engineReady) { Get-Sha $Engine } else { $null }

$reportDoc = [ordered]@{
    schema_version = 1
    kind           = 'aultrai-inkling-parity'
    mode           = $(if ($runMode) { 'run' } else { 'check' })
    inputs         = [ordered]@{
        engine        = $(if ($Engine) { $Engine } else { $null })
        model         = $(if ($Model) { $Model } else { $null })
        reference_dir = $script:Ref
        skip_greedy   = [bool]$SkipGreedy
        pass0         = [bool]$Pass0
        only          = @($Only)
    }
    provenance     = [ordered]@{
        engine_commit        = $engineCommit
        engine_sha256        = $engineSha
        llama_commit         = $fixtureStage.commit
        model_sha256         = $fixtureStage.model_sha256
        model_sha256_source  = $modelShaSource
    }
    gates          = [ordered]@{
        tokenizer_prompts             = 20
        chat_cases                    = 6
        greedy_tokens                 = $script:GreedyN
        greedy_teacher_forced_steps   = $script:GreedyN
        teacher_forced_max_abs_dlogprob = $script:TeacherForcedTol
        teacher_forced_argmax_min     = $script:TeacherForcedArgmaxMin
        generated_greedy_is_diagnostic = $true
        logits_steps                  = 1
        top_k                         = $script:TopK
        top_overlap_min               = $script:TopOverlapMin
        end2end_max_abs_dlogprob      = $script:MaxDLogprobStep0
        pass0_max_abs_logit           = $script:Pass0Tol
        pass0_top_overlap_min         = $script:Pass0TopOverlapMin
        prefill_max_abs               = $script:PrefillTol
    }
    stages         = $stages
    input_errors   = @($script:InputErrors)
    result         = $overall
    exit_code      = $exitCode
}

# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------

foreach ($s in $stages.Values) {
    $tag = switch ($s.result) { 'PASS' { '[ OK ]' } 'FAIL' { '[FAIL]' } default { '[SKIP]' } }
    $extra = ''
    if ($s.name -eq 'fixtures') {
        $extra = " ($($s.checked) files, pass0 $($s.pass0_checked))"
    } elseif ($s.Contains('total')) {
        $extra = " ($($s.passed)/$($s.total))"
    }
    $line = "{0} {1,-9} {2}{3}" -f $tag, $s.name, $s.result, $extra
    if ($s.reason) { $line += " - $($s.reason)" }
    Say $line

    if ($s.name -eq 'fixtures' -and @($s.errors).Count -gt 0) {
        foreach ($err in @($s.errors)) { Say "       $err" }
    }
    if ($s.name -eq 'fixtures' -and $s.Contains('warnings') -and @($s.warnings).Count -gt 0) {
        foreach ($warn in @($s.warnings)) { Say "       [warn] $warn" }
    }
    if ($s.Contains('cases')) {
        foreach ($c in @($s.cases)) {
            $ctag = switch ($c.result) { 'PASS' { '[ OK ]' } 'FAIL' { '[FAIL]' } default { '[SKIP]' } }
            $detail = ''
            if ($c.Contains('argmax_agreement')) {
                $detail += " argmax=$($c.argmax_agreement)/$($script:GreedyN)"
            }
            if ($c.Contains('max_abs_dlogprob_chosen') -and $null -ne $c.max_abs_dlogprob_chosen) {
                $detail += " max|dlogprob|=$(Fmt $c.max_abs_dlogprob_chosen)"
            }
            if ($c.Contains('generated') -and $c.generated) {
                $detail += " gen=$($c.generated.tokens_matched)/$($c.generated.tokens_total)"
            }
            if ($c.Contains('tokens_matched')) { $detail += " tokens=$($c.tokens_matched)/$($c.tokens_total)" }
            if ($c.Contains('top10_overlap')) { $detail += " top10=$($c.top10_overlap)/$($script:TopK)" }
            if ($c.Contains('max_abs_dlogprob') -and $null -ne $c.max_abs_dlogprob) { $detail += " max|dlogprob|=$(Fmt $c.max_abs_dlogprob)" }
            if ($c.Contains('max_abs_logit') -and $null -ne $c.max_abs_logit) { $detail += " max|dlogit|=$(Fmt $c.max_abs_logit)" }
            if ($c.Contains('max_abs')) { $detail += " max|d|=$(Fmt $c.max_abs)" }
            Say ("       {0} {1}: {2}{3}" -f $ctag, $c.id, $c.result, $detail)
            if ($c.first_mismatch) {
                Say ("         first: " + ($c.first_mismatch | ConvertTo-Json -Compress -Depth 4))
            }
        }
    }
    if ($s.Contains('pass0') -and $s.pass0) {
        $p = $s.pass0
        Say ("       {0} pass0: {1} ({2}/{3})" -f $(switch ($p.result) { 'PASS' { '[ OK ]' } 'FAIL' { '[FAIL]' } default { '[SKIP]' } }), $p.result, $p.passed, ($p.passed + $p.failed + $p.skipped))
        foreach ($c in @($p.cases)) {
            $ctag = switch ($c.result) { 'PASS' { '[ OK ]' } 'FAIL' { '[FAIL]' } default { '[SKIP]' } }
            $detail = ''
            if ($c.Contains('max_abs_logit') -and $null -ne $c.max_abs_logit) { $detail += " max|dlogit|=$(Fmt $c.max_abs_logit)" }
            if ($c.Contains('top10_overlap')) { $detail += " top10=$($c.top10_overlap)/$($script:TopK)" }
            Say ("         {0} {1}: {2}{3}" -f $ctag, $c.id, $c.result, $detail)
            if ($c.first_mismatch) { Say ("           first: " + ($c.first_mismatch | ConvertTo-Json -Compress -Depth 4)) }
        }
    }
}
if ($script:InputErrors.Count -gt 0) {
    foreach ($err in $script:InputErrors) { Say "[FAIL] input: $err" }
}
Say ""
Say ("INKLING PARITY: {0} (exit {1})" -f $overall, $exitCode)

if ($Report) {
    $pretty = ($reportDoc | ConvertTo-Json -Depth 20) -replace "`r`n", "`n"
    $parent = Split-Path -Parent ([IO.Path]::GetFullPath($Report))
    if ($parent) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
    Write-TextFile ([IO.Path]::GetFullPath($Report)) ($pretty + "`n")
}
if ($Json) {
    Write-Output (($reportDoc | ConvertTo-Json -Depth 20 -Compress))
}

Remove-Item -LiteralPath $script:Work -Recurse -Force -ErrorAction SilentlyContinue
exit $exitCode
