#requires -Version 7.0
<#
.SYNOPSIS
    Reproducible llama.cpp reference harness for Inkling-2 parity fixtures.

.DESCRIPTION
    Modes (pick exactly one; default is -Check):

      -Check            Validate the pinned commit, fixture schema and manifest
                        hashes. Never needs llama.cpp.
      -GenerateMetadata Generate tokenizer + chat fixtures from GGUF tokenizer
                        metadata (stdlib Python + optional jinja2). This is an
                        independent baseline, not a llama.cpp parity baseline.
                        It refuses to overwrite a source=llama.cpp baseline
                        unless -Force is passed.
      -Generate         Start a pinned llama-server, capture /tokenize,
                        /apply-template and /completion responses, and write the
                        authoritative tokenizer/chat/greedy/logits fixtures.
      -Build            Shallow-clone the pinned llama.cpp commit into a temp
                        worktree and build llama-server + llama-cli.

    Exit codes: 0 = PASS, 1 = FAIL, 2 = SKIP (reference unavailable / incomplete).
    SKIP is always printed and never counts as PASS.

.EXAMPLE
    pwsh tests\inkling_reference.ps1 -Check

.EXAMPLE
    pwsh tests\inkling_reference.ps1 -GenerateMetadata -Model C:\RSI\llm\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf

.EXAMPLE
    pwsh tests\inkling_reference.ps1 -Build
    pwsh tests\inkling_reference.ps1 -Generate -LlamaDir <worktree>\build\bin\Release

.EXAMPLE
    pwsh tests\inkling_reference.ps1 -Generate -SkipIfMissing
#>
[CmdletBinding()]
param(
    [switch]$Check,
    [switch]$Generate,
    [switch]$GenerateMetadata,
    [switch]$Build,

    [switch]$SkipIfMissing,
    [switch]$Force,

    [string]$Model = $(if ($env:INKLING_MODEL) { $env:INKLING_MODEL } else { 'C:\RSI\llm\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf' }),

    # Directory containing llama-server.exe, or a llama.cpp checkout/build.
    # Falls back to LLAMA_CPP_DIR, then common in-repo locations.
    [string]$LlamaDir = $env:LLAMA_CPP_DIR,

    [string]$WorkDir = '',
    [int]$Port = 8231,
    [int]$CtxSize = 4096,
    [string]$Python = 'python'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$script:ReferenceDir = Join-Path $PSScriptRoot 'reference\inkling'
$script:PinnedCommit = '017c3a785bf2118947b3593f5f7696d4225f0306'
$script:Failures = 0
$script:Skips = 0

# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

function Write-Ok([string]$Message) {
    Write-Host "[ OK ] $Message" -ForegroundColor Green
}

function Write-Info([string]$Message) {
    Write-Host "[INFO] $Message"
}

function Write-Warn([string]$Message) {
    Write-Host "[WARN] $Message" -ForegroundColor Yellow
}

function Write-Skip([string]$Message) {
    $script:Skips++
    Write-Host "[SKIP] $Message" -ForegroundColor Yellow
}

function Write-Fail([string]$Message) {
    $script:Failures++
    Write-Host "[FAIL] $Message" -ForegroundColor Red
}

function Stop-Fail([string]$Message) {
    Write-Host "FAIL: $Message" -ForegroundColor Red
    exit 1
}

function Stop-Skip([string]$Message) {
    Write-Host "SKIP: $Message" -ForegroundColor Yellow
    exit 2
}

function Read-JsonFile([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "missing JSON file: $Path"
    }
    Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json
}

function Write-Utf8File([string]$Path, [string]$Text) {
    $encoding = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($Path, $Text, $encoding)
}

function Get-FileSha256([string]$Path) {
    (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Get-Commit {
    $path = Join-Path $script:ReferenceDir 'llama-commit.txt'
    if (-not (Test-Path -LiteralPath $path)) {
        Stop-Fail "missing $path"
    }
    $commit = (Get-Content -LiteralPath $path -Raw -Encoding UTF8).Trim()
    if ($commit -notmatch '^[0-9a-f]{40}$') {
        Stop-Fail "llama-commit.txt must contain exactly one 40-character SHA, got '$commit'"
    }
    if ($commit -ne $script:PinnedCommit) {
        Stop-Fail "pinned commit is $script:PinnedCommit but llama-commit.txt says $commit"
    }
    return $commit
}

function Resolve-Python {
    $command = Get-Command $Python -ErrorAction SilentlyContinue
    if (-not $command) {
        Stop-Skip "Python '$Python' not found; tokenizer/chat metadata generation needs Python 3.10+"
    }
    return $command.Source
}

function Resolve-LlamaServer {
    $candidates = @()
    if ($LlamaDir) {
        $candidates += @(
            (Join-Path $LlamaDir 'llama-server.exe'),
            (Join-Path $LlamaDir 'bin\llama-server.exe'),
            (Join-Path $LlamaDir 'build\bin\Release\llama-server.exe'),
            (Join-Path $LlamaDir 'build\bin\llama-server.exe')
        )
    }
    $candidates += @(
        (Join-Path $script:ReferenceDir '.llama\llama-server.exe'),
        (Join-Path $PSScriptRoot '..\bench\llamacpp\llama-server.exe'),
        (Join-Path $PSScriptRoot '..\build\llamacpp\llama-server.exe'),
        'C:\llama.cpp\build\bin\Release\llama-server.exe'
    )

    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path -LiteralPath $candidate -PathType Leaf)) {
            return (Resolve-Path -LiteralPath $candidate).Path
        }
    }

    foreach ($directory in @($LlamaDir, (Join-Path $script:ReferenceDir '.llama'))) {
        if (-not $directory -or -not (Test-Path -LiteralPath $directory -PathType Container)) {
            continue
        }
        $found = Get-ChildItem -LiteralPath $directory -Recurse -Filter 'llama-server.exe' -File -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($found) {
            return $found.FullName
        }
    }
    return $null
}

function Get-LlamaVersion([string]$ServerPath) {
    try {
        $output = & $ServerPath --version 2>&1 | Out-String
        return $output.Trim()
    } catch {
        return "unknown ($($_.Exception.Message))"
    }
}

function Write-ReferenceBinaryMetadata([string]$ServerPath) {
    $version = Get-LlamaVersion $ServerPath
    Write-Utf8File (Join-Path $script:ReferenceDir 'llama-version.txt') ($version + "`n")

    $lines = @("$(Get-FileSha256 $ServerPath)  llama-server.exe")
    $binDir = Split-Path -Parent $ServerPath
    foreach ($name in @('llama-cli.exe', 'llama-tokenize.exe')) {
        $path = Join-Path $binDir $name
        if (Test-Path -LiteralPath $path -PathType Leaf) {
            $lines += "$(Get-FileSha256 $path)  $name"
        }
    }
    Write-Utf8File (Join-Path $script:ReferenceDir 'llama-binary.sha256') (($lines -join "`n") + "`n")
    Write-Ok "wrote llama-version.txt and llama-binary.sha256"
}

# ---------------------------------------------------------------------------
# -Check
# ---------------------------------------------------------------------------

function Test-FixtureJson([string]$Name, [scriptblock]$Validator) {
    $path = Join-Path $script:ReferenceDir $Name
    try {
        $document = Read-JsonFile $path
        & $Validator $document
        Write-Ok "$Name (schema ok)"
    } catch {
        Write-Fail "$Name : $($_.Exception.Message)"
    }
}

function Invoke-Check {
    $commit = Get-Commit
    Write-Ok "llama-commit.txt = $commit"

    $manifestPath = Join-Path $script:ReferenceDir 'fixtures.manifest.json'
    if (Test-Path -LiteralPath $manifestPath) {
        try {
            $manifest = Read-JsonFile $manifestPath
            if ($manifest.llama_commit -ne $commit) {
                Write-Fail "manifest commit $($manifest.llama_commit) != $commit"
            }
            $hashesOk = $true
            foreach ($entry in @($manifest.files)) {
                $path = Join-Path $script:ReferenceDir $entry.path
                if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
                    Write-Fail "manifest lists missing file: $($entry.path)"
                    $hashesOk = $false
                    continue
                }
                $actual = Get-FileSha256 $path
                if ($actual -ne $entry.sha256) {
                    Write-Fail "hash mismatch for $($entry.path): $actual != $($entry.sha256)"
                    $hashesOk = $false
                }
            }
            if ($hashesOk) {
                Write-Ok "manifest hashes ($(@($manifest.files).Count) files, mode=$($manifest.mode))"
            }
            if ($manifest.mode -ne 'llama.cpp') {
                Write-Skip "fixtures are '$($manifest.mode)'-generated; run -Generate for a llama.cpp parity baseline"
            }
        } catch {
            Write-Fail "fixtures.manifest.json : $($_.Exception.Message)"
        }
    } else {
        Write-Skip "fixtures.manifest.json missing; run -GenerateMetadata or -Generate"
    }

    Test-FixtureJson 'prompts.json' {
        param($document)
        if (@($document.prompts).Count -ne 20) { throw "expected 20 prompts, got $(@($document.prompts).Count)" }
        foreach ($expected in 1..20) {
            $id = "P$expected"
            if (-not ($document.prompts | Where-Object { $_.id -eq $id })) { throw "missing prompt $id" }
        }
    }

    Test-FixtureJson 'tokenizer-prompts.json' {
        param($document)
        if ($document.source -notin @('llama.cpp', 'gguf-metadata')) { throw "unknown source '$($document.source)'" }
        if (@($document.prompts).Count -ne 20) { throw "expected 20 tokenizer prompts, got $(@($document.prompts).Count)" }
        foreach ($prompt in @($document.prompts)) {
            if (@($prompt.ids).Count -eq 0) { throw "$($prompt.id) has no ids" }
            if (@($prompt.ids).Count -ne @($prompt.tokens).Count) { throw "$($prompt.id) id/token count mismatch" }
            if ($prompt.count -ne @($prompt.ids).Count) { throw "$($prompt.id) count mismatch" }
        }
    }

    Test-FixtureJson 'chat-cases.json' {
        param($document)
        if (@($document.cases).Count -ne 6) { throw "expected 6 chat cases, got $(@($document.cases).Count)" }
        foreach ($expected in 1..6) {
            if (-not ($document.cases | Where-Object { $_.id -eq "C$expected" })) { throw "missing C$expected" }
        }
        $missing = @($document.cases | Where-Object { -not $_.render })
        if ($missing.Count -gt 0) {
            Write-Skip "chat renders missing for $($missing.id -join ', ')"
        }
    }

    $tokenizerPath = Join-Path $script:ReferenceDir 'tokenizer-prompts.json'
    if (Test-Path -LiteralPath $tokenizerPath -PathType Leaf) {
        try {
            $tokenizer = Read-JsonFile $tokenizerPath
            if (Test-Path -LiteralPath $Model -PathType Leaf) {
                $actualModelHash = Get-FileSha256 $Model
                if ($actualModelHash -ne $tokenizer.model.sha256) {
                    Write-Fail "model sha256 $actualModelHash != fixture $($tokenizer.model.sha256)"
                } else {
                    Write-Ok "model sha256 = $actualModelHash"
                }
            } else {
                Write-Skip "model not found ($Model); model sha256 not re-verified"
            }
        } catch {
            Write-Fail "tokenizer-prompts.json model block : $($_.Exception.Message)"
        }
    }

    foreach ($name in @('llama-version.txt', 'llama-binary.sha256')) {
        if (-not (Test-Path -LiteralPath (Join-Path $script:ReferenceDir $name))) {
            Write-Skip "$name missing; run -Build/-Generate"
        }
    }

    $versionPath = Join-Path $script:ReferenceDir 'llama-version.txt'
    if (Test-Path -LiteralPath $versionPath -PathType Leaf) {
        $version = Get-Content -LiteralPath $versionPath -Raw -Encoding UTF8
        if ($version -notmatch '017c3a7') {
            Write-Warn "llama-version.txt does not mention the pinned short commit 017c3a7"
        }
    }

    $binaryShaPath = Join-Path $script:ReferenceDir 'llama-binary.sha256'
    $server = Resolve-LlamaServer
    if ($server -and (Test-Path -LiteralPath $binaryShaPath -PathType Leaf)) {
        $expectedLine = Get-Content -LiteralPath $binaryShaPath -Encoding UTF8 |
            Where-Object { $_ -match 'llama-server\.exe$' } |
            Select-Object -First 1
        if ($expectedLine) {
            $expected = ($expectedLine -split '\s+')[0].ToLowerInvariant()
            $actual = Get-FileSha256 $server
            if ($actual -ne $expected) {
                Write-Fail "llama-server.exe sha256 $actual != llama-binary.sha256 $expected"
            } else {
                Write-Ok "llama-server.exe sha256 matches llama-binary.sha256"
            }
        }
    } elseif ($server) {
        Write-Info "llama-server found but llama-binary.sha256 is missing; run -Generate"
    }

    $greedyPath = Join-Path $script:ReferenceDir 'greedy-prompts.json'
    if (Test-Path -LiteralPath $greedyPath) {
        Test-FixtureJson 'greedy-prompts.json' {
            param($document)
            foreach ($result in @($document.results)) {
                if (@($result.tokens).Count -ne 16) { throw "$($result.id) has $(@($result.tokens).Count) tokens, expected 16" }
            }
        }
    } else {
        Write-Skip "greedy-prompts.json missing; run -Generate"
    }

    $logits = @(Get-ChildItem -LiteralPath (Join-Path $script:ReferenceDir 'logits') -Filter '*.json' -File -ErrorAction SilentlyContinue)
    if ($logits.Count -eq 0) {
        Write-Skip "logits/*.json missing; run -Generate"
    } else {
        foreach ($file in $logits) {
            try {
                $document = Read-JsonFile $file.FullName
                foreach ($step in @($document.steps)) {
                    if (@($step.top).Count -lt 10) { throw "$($file.Name) step $($step.index) has $(@($step.top).Count) top logprobs" }
                }
            } catch {
                Write-Fail "logits/$($file.Name) : $($_.Exception.Message)"
            }
        }
        if ($script:Failures -eq 0) { Write-Ok "logits/*.json ($($logits.Count) files, top-10)" }
    }

    # INK-060: loop pass-1/2 + per-step greedy fixtures (separate generator)
    $loopsScript = Join-Path $PSScriptRoot 'inkling_loops_reference.ps1'
    $loopsManifest = Join-Path $script:ReferenceDir 'loops\manifest.json'
    if (Test-Path -LiteralPath $loopsScript) {
        if (Test-Path -LiteralPath $loopsManifest) {
            & $loopsScript -Check -Model $Model
            $loopsRc = $LASTEXITCODE
            if ($loopsRc -eq 0) {
                Write-Ok "loops/ (INK-060 manifest + per-step greedy schema)"
            } elseif ($loopsRc -eq 2) {
                Write-Skip "loops/ not generated"
            } else {
                Write-Fail "loops/ check failed (exit $loopsRc)"
            }
        } else {
            Write-Skip "loops/manifest.json missing; run tests\inkling_loops_reference.ps1 -Generate"
        }
    }

    if ($script:Failures -gt 0) {
        Write-Host "CHECK: FAIL ($script:Failures failure(s))" -ForegroundColor Red
        exit 1
    }
    if ($script:Skips -gt 0) {
        Write-Host "CHECK: INTEGRITY PASS; reference baseline INCOMPLETE ($script:Skips SKIP, none are PASS)" -ForegroundColor Yellow
    } else {
        Write-Host "CHECK: PASS (fixture integrity + llama.cpp baseline)" -ForegroundColor Green
    }
    exit 0
}

# ---------------------------------------------------------------------------
# -GenerateMetadata
# ---------------------------------------------------------------------------

function Invoke-GenerateMetadata {
    Get-Commit | Out-Null
    if (-not (Test-Path -LiteralPath $Model -PathType Leaf)) {
        Stop-Skip "model not found: $Model (set -Model or INKLING_MODEL)"
    }

    $tokenizerPath = Join-Path $script:ReferenceDir 'tokenizer-prompts.json'
    if (-not $Force -and (Test-Path -LiteralPath $tokenizerPath -PathType Leaf)) {
        $existing = Read-JsonFile $tokenizerPath
        if ($existing.source -eq 'llama.cpp') {
            Stop-Fail "refusing to overwrite a llama.cpp baseline with metadata; pass -Force to downgrade intentionally"
        }
    }

    $pythonPath = Resolve-Python
    $helper = Join-Path $script:ReferenceDir 'tools\gguf_fixtures.py'
    if (-not (Test-Path -LiteralPath $helper -PathType Leaf)) {
        Stop-Fail "missing helper: $helper"
    }

    Write-Info "generating metadata fixtures from $Model"
    & $pythonPath $helper metadata --root $script:ReferenceDir --model $Model
    if ($LASTEXITCODE -ne 0) {
        Stop-Fail "gguf_fixtures.py metadata failed with exit code $LASTEXITCODE"
    }
    Write-Host "GENERATE: metadata fixtures written (source=gguf-metadata)" -ForegroundColor Green
    Write-Host "NOTE: run -Generate on a pinned llama.cpp build for the parity baseline." -ForegroundColor Yellow
    exit 0
}

# ---------------------------------------------------------------------------
# -Build
# ---------------------------------------------------------------------------

function Invoke-Build {
    $commit = Get-Commit
    if (-not $WorkDir) {
        $WorkDir = Join-Path ([System.IO.Path]::GetTempPath()) "inkling-llama-$($commit.Substring(0, 12))"
    }
    Write-Info "llama.cpp worktree: $WorkDir"

    $git = Get-Command git -ErrorAction SilentlyContinue
    if (-not $git) { Stop-Fail 'git not found on PATH' }
    $cmake = Get-Command cmake -ErrorAction SilentlyContinue
    if (-not $cmake) { Stop-Fail 'cmake not found on PATH' }

    if (-not (Test-Path -LiteralPath (Join-Path $WorkDir '.git'))) {
        New-Item -ItemType Directory -Path $WorkDir -Force | Out-Null
        & $git.Source -C $WorkDir init --quiet
        if ($LASTEXITCODE -ne 0) { Stop-Fail 'git init failed' }
        & $git.Source -C $WorkDir remote add origin https://github.com/ggml-org/llama.cpp.git
        if ($LASTEXITCODE -ne 0) { Stop-Fail 'git remote add failed' }
        Write-Info "fetching $commit (shallow)"
        & $git.Source -C $WorkDir fetch --depth 1 origin $commit
        if ($LASTEXITCODE -ne 0) {
            Write-Warn "direct SHA fetch failed; trying master then checkout"
            & $git.Source -C $WorkDir fetch --depth 1 origin master
            if ($LASTEXITCODE -ne 0) { Stop-Fail 'git fetch failed' }
            & $git.Source -C $WorkDir checkout --detach $commit
            if ($LASTEXITCODE -ne 0) { Stop-Fail "commit $commit is not reachable from master" }
        } else {
            & $git.Source -C $WorkDir checkout --detach FETCH_HEAD
            if ($LASTEXITCODE -ne 0) { Stop-Fail 'git checkout failed' }
        }
    }

    $head = (& $git.Source -C $WorkDir rev-parse HEAD).Trim()
    if ($head -ne $commit) {
        Stop-Fail "worktree HEAD is $head, expected $commit"
    }
    Write-Ok "worktree HEAD = $commit"

    $build = Join-Path $WorkDir 'build'
    Write-Info "configuring CMake (CPU-only reference build)"
    & $cmake.Source -S $WorkDir -B $build `
        -DCMAKE_BUILD_TYPE=Release `
        -DLLAMA_CURL=OFF `
        -DGGML_VULKAN=OFF `
        -DLLAMA_BUILD_TESTS=OFF `
        -DLLAMA_BUILD_EXAMPLES=OFF
    if ($LASTEXITCODE -ne 0) { Stop-Fail 'cmake configure failed' }

    $jobs = [Math]::Max(1, [Environment]::ProcessorCount)
    Write-Info "building llama-server and llama-cli (--parallel $jobs)"
    & $cmake.Source --build $build --config Release --target llama-server llama-cli --parallel $jobs
    if ($LASTEXITCODE -ne 0) { Stop-Fail 'cmake build failed' }

    $server = Get-ChildItem -LiteralPath $build -Recurse -Filter 'llama-server.exe' -File |
        Select-Object -First 1
    if (-not $server) { Stop-Fail 'build finished but llama-server.exe was not found' }
    Write-Host "BUILD: PASS" -ForegroundColor Green
    Write-Host "llama-server: $($server.FullName)"
    Write-Host "Use: pwsh tests\inkling_reference.ps1 -Generate -LlamaDir `"$(Split-Path -Parent $server.FullName)`""
    exit 0
}

# ---------------------------------------------------------------------------
# -Generate (llama.cpp reference)
# ---------------------------------------------------------------------------

function Invoke-JsonPost([string]$Uri, [hashtable]$Payload) {
    $json = $Payload | ConvertTo-Json -Depth 100 -Compress
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($json)
    $response = Invoke-WebRequest -Uri $Uri -Method Post -ContentType 'application/json; charset=utf-8' `
        -Body $bytes -TimeoutSec 900 -UseBasicParsing
    return [string]$response.Content
}

function Wait-LlamaServer([System.Diagnostics.Process]$Process, [string]$HealthUri, [string]$LogPath, [string]$ErrorPath) {
    $deadline = (Get-Date).AddMinutes(15)
    while ((Get-Date) -lt $deadline) {
        if ($Process.HasExited) {
            $tail = ''
            foreach ($path in @($LogPath, $ErrorPath)) {
                if (Test-Path -LiteralPath $path) {
                    $tail += (Get-Content -LiteralPath $path -Tail 40 -ErrorAction SilentlyContinue) -join "`n"
                }
            }
            Stop-Fail "llama-server exited with code $($Process.ExitCode) before becoming healthy`n$tail"
        }
        try {
            $response = Invoke-WebRequest -Uri $HealthUri -TimeoutSec 3 -UseBasicParsing
            if ($response.StatusCode -eq 200) { return }
        } catch {
            Start-Sleep -Milliseconds 750
        }
    }
    Stop-Fail 'llama-server did not become healthy within 15 minutes'
}

function Invoke-Generate {
    $commit = Get-Commit
    if (-not (Test-Path -LiteralPath $Model -PathType Leaf)) {
        Stop-Skip "model not found: $Model (set -Model or INKLING_MODEL)"
    }
    $server = Resolve-LlamaServer
    if (-not $server) {
        $hint = 'run: pwsh tests\inkling_reference.ps1 -Build, then -Generate -LlamaDir <build\bin\Release>'
        if ($SkipIfMissing) {
            Stop-Skip "llama-server.exe not found; $hint"
        }
        Stop-Skip "llama-server.exe not found (pinned reference unavailable); $hint"
    }
    $pythonPath = Resolve-Python
    $helper = Join-Path $script:ReferenceDir 'tools\gguf_fixtures.py'
    if (-not (Test-Path -LiteralPath $helper -PathType Leaf)) {
        Stop-Fail "missing helper: $helper"
    }

    Write-Ok "llama-server: $server"
    Write-ReferenceBinaryMetadata $server

    $rawDir = Join-Path ([System.IO.Path]::GetTempPath()) "inkling-ref-raw-$PID"
    if (Test-Path -LiteralPath $rawDir) { Remove-Item -LiteralPath $rawDir -Recurse -Force }
    foreach ($sub in @('tokenize', 'apply-template', 'completion')) {
        New-Item -ItemType Directory -Path (Join-Path $rawDir $sub) -Force | Out-Null
    }
    $logPath = Join-Path $rawDir 'llama-server.log'
    $errorPath = Join-Path $rawDir 'llama-server.err.log'

    $arguments = @(
        '-m', $Model,
        '--host', '127.0.0.1',
        '--port', "$Port",
        '--ctx-size', "$CtxSize",
        '--n-gpu-layers', '0'
    )
    Write-Info "starting llama-server on 127.0.0.1:$Port (CPU, log: $logPath)"
    $process = Start-Process -FilePath $server -ArgumentList $arguments -PassThru `
        -RedirectStandardOutput $logPath -RedirectStandardError $errorPath -WindowStyle Hidden
    try {
        Wait-LlamaServer $process "http://127.0.0.1:$Port/health" $logPath $errorPath
        Write-Ok 'llama-server is healthy'

        $prompts = (Read-JsonFile (Join-Path $script:ReferenceDir 'prompts.json')).prompts
        foreach ($prompt in $prompts) {
            $body = @{
                content = $prompt.text
                add_special = $false
                parse_special = $false
            }
            $content = Invoke-JsonPost "http://127.0.0.1:$Port/tokenize" $body
            Write-Utf8File (Join-Path $rawDir "tokenize\$($prompt.id).json") $content
        }
        Write-Ok "captured /tokenize for $($prompts.Count) prompts"

        $chat = Read-JsonFile (Join-Path $script:ReferenceDir 'chat-cases.json')
        foreach ($case in $chat.cases) {
            $body = @{
                messages = @($case.messages)
                add_generation_prompt = $false
            }
            if ($case.PSObject.Properties.Name -contains 'tools') {
                $body.tools = @($case.tools)
            }
            $content = Invoke-JsonPost "http://127.0.0.1:$Port/apply-template" $body
            Write-Utf8File (Join-Path $rawDir "apply-template\$($case.id).json") $content
        }
        Write-Ok "captured /apply-template for $($chat.cases.Count) cases"

        foreach ($prompt in @($prompts | Select-Object -First 3)) {
            $body = @{
                prompt = $prompt.text
                n_predict = 16
                temperature = 0.0
                top_k = 1
                top_p = 1.0
                seed = 0
                n_probs = 10
                stream = $false
                cache_prompt = $false
                return_tokens = $true
                samplers = @('top_k')
            }
            $content = Invoke-JsonPost "http://127.0.0.1:$Port/completion" $body
            Write-Utf8File (Join-Path $rawDir "completion\$($prompt.id).json") $content
        }
        Write-Ok 'captured /completion for P1-P3 (16 tokens, top-10)'
    } finally {
        if ($process -and -not $process.HasExited) {
            Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
            Wait-Process -Id $process.Id -Timeout 30 -ErrorAction SilentlyContinue
        }
    }

    Write-Info "assembling deterministic fixtures"
    & $pythonPath $helper assemble --root $script:ReferenceDir --model $Model --raw-dir $rawDir
    if ($LASTEXITCODE -ne 0) {
        Stop-Fail "gguf_fixtures.py assemble failed with exit code $LASTEXITCODE (raw responses kept in $rawDir)"
    }
    Write-Host "GENERATE: PASS (source=llama.cpp, commit=$commit)" -ForegroundColor Green
    Write-Host "Raw responses: $rawDir"
    exit 0
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

$modes = @(@($Check, $Generate, $GenerateMetadata, $Build) | Where-Object { $_ })
if ($modes.Count -gt 1) {
    Stop-Fail 'choose exactly one of -Check, -Generate, -GenerateMetadata, -Build'
}
if ($modes.Count -eq 0) {
    $Check = $true
}

if (-not (Test-Path -LiteralPath $script:ReferenceDir -PathType Container)) {
    Stop-Fail "missing reference directory: $script:ReferenceDir"
}

if ($Check) { Invoke-Check }
if ($GenerateMetadata) { Invoke-GenerateMetadata }
if ($Build) { Invoke-Build }
if ($Generate) { Invoke-Generate }
