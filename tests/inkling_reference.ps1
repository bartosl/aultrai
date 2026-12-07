#requires -Version 7.0
<#
.SYNOPSIS
    Reproducible external-reference harness for Inkling-2 parity fixtures.

.DESCRIPTION
    Modes (pick exactly one; default is -Check):

      -Check            Validate fixture schema and manifest hashes. Never needs
                        the private external reference toolchain.
      -GenerateMetadata Generate tokenizer + chat fixtures from GGUF tokenizer
                        metadata (stdlib Python + optional jinja2). This is an
                        independent baseline, not an external parity baseline.
                        It refuses to overwrite a source=external-reference
                        baseline unless -Force is passed.
      -Generate         Start the external reference server, capture /tokenize,
                        /apply-template and /completion responses, and write the
                        authoritative tokenizer/chat/greedy/logits fixtures.

    The external reference toolchain is private and optional. Its directory is
    AULTRAI_REF_DIR (default .agents/reference/inkling, gitignored). A public
    checkout without it passes -Check and skips generation modes cleanly.

    Exit codes: 0 = PASS, 1 = FAIL, 2 = SKIP (reference unavailable / incomplete).
    SKIP is always printed and never counts as PASS.

.EXAMPLE
    pwsh tests\inkling_reference.ps1 -Check

.EXAMPLE
    pwsh tests\inkling_reference.ps1 -GenerateMetadata -Model C:\RSI\llm\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf

.EXAMPLE
    pwsh tests\inkling_reference.ps1 -Generate -RefServer <reference-server.exe>
#>
[CmdletBinding()]
param(
    [switch]$Check,
    [switch]$Generate,
    [switch]$GenerateMetadata,

    [switch]$Force,

    [string]$Model = $(if ($env:INKLING_MODEL) { $env:INKLING_MODEL } else { 'C:\RSI\llm\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf' }),

    # Private reference toolchain directory. Default: .agents/reference/inkling.
    [string]$RefDir = $(if ($env:AULTRAI_REF_DIR) { $env:AULTRAI_REF_DIR } else { '.agents/reference/inkling' }),

    # Server executable from the private toolchain. If empty, search RefDir.
    [string]$RefServer = $env:AULTRAI_REF_SERVER,

    [string]$WorkDir = '',
    [int]$Port = 8231,
    [int]$CtxSize = 4096,
    [string]$Python = 'python'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$script:Root = Split-Path -Parent $PSScriptRoot
$script:ReferenceDir = Join-Path $PSScriptRoot 'reference\inkling'
$script:Failures = 0
$script:Skips = 0

if (-not [IO.Path]::IsPathRooted($RefDir)) {
    $RefDir = Join-Path $script:Root $RefDir
}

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

function Resolve-Python {
    $command = Get-Command $Python -ErrorAction SilentlyContinue
    if (-not $command) {
        Stop-Skip "Python '$Python' not found; tokenizer/chat metadata generation needs Python 3.10+"
    }
    return $command.Source
}

function Resolve-ReferenceServer {
    if ($RefServer) {
        if (Test-Path -LiteralPath $RefServer -PathType Leaf) {
            return (Resolve-Path -LiteralPath $RefServer).Path
        }
        return $null
    }
    if (-not (Test-Path -LiteralPath $RefDir -PathType Container)) {
        return $null
    }
    $found = Get-ChildItem -LiteralPath $RefDir -Recurse -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -like '*server*.exe' } |
        Select-Object -First 1
    if ($found) { return $found.FullName }
    return $null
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

function Test-Source([string]$Name, [string]$Source) {
    if ($Source -like 'external-reference*') { return }
    if ($Source -in @('gguf-metadata', 'gguf-chat-template', 'unavailable')) {
        Write-Skip "$Name is '$Source'-generated; run -Generate for an external parity baseline"
        return
    }
    throw "unknown source '$Source'"
}

function Invoke-Check {
    if (-not (Test-Path -LiteralPath $RefDir -PathType Container)) {
        Write-Info "private reference directory not present ($RefDir); checking committed fixtures only"
    }

    $manifestPath = Join-Path $script:ReferenceDir 'fixtures.manifest.json'
    if (Test-Path -LiteralPath $manifestPath) {
        try {
            $manifest = Read-JsonFile $manifestPath
            if ($manifest.kind -ne 'inkling-reference-manifest') {
                Write-Fail "manifest kind is '$($manifest.kind)'"
            }
            $hashesOk = $true
            foreach ($entry in @($manifest.files)) {
                $path = Join-Path $script:ReferenceDir $entry.path
                if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
                    Write-Fail "manifest lists missing file: $($entry.path)"
                    $hashesOk = $false
                    continue
                }
                if ((Get-Item -LiteralPath $path).Length -ne $entry.size_bytes) {
                    Write-Fail "size mismatch for $($entry.path)"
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
                Write-Ok "manifest hashes ($(@($manifest.files).Count) files)"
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
        Test-Source 'tokenizer-prompts.json' ([string]$document.source)
        if (@($document.prompts).Count -ne 20) { throw "expected 20 tokenizer prompts, got $(@($document.prompts).Count)" }
        foreach ($prompt in @($document.prompts)) {
            if (@($prompt.ids).Count -eq 0) { throw "$($prompt.id) has no ids" }
            if (@($prompt.ids).Count -ne @($prompt.tokens).Count) { throw "$($prompt.id) id/token count mismatch" }
            if ($prompt.count -ne @($prompt.ids).Count) { throw "$($prompt.id) count mismatch" }
        }
    }

    Test-FixtureJson 'chat-cases.json' {
        param($document)
        Test-Source 'chat-cases.json' ([string]$document.source)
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
            & $loopsScript -Check -Model $Model -RefDir $RefDir
            $loopsRc = $LASTEXITCODE
            if ($loopsRc -eq 0) {
                Write-Ok "loops/ (INK-060 manifest + per-step greedy schema)"
            } elseif ($loopsRc -eq 2) {
                Write-Skip "loops/ not fully verifiable"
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
        Write-Host "CHECK: PASS (fixture integrity + external baseline)" -ForegroundColor Green
    }
    exit 0
}

# ---------------------------------------------------------------------------
# -GenerateMetadata
# ---------------------------------------------------------------------------

function Invoke-GenerateMetadata {
    if (-not (Test-Path -LiteralPath $Model -PathType Leaf)) {
        Stop-Skip "model not found: $Model (set -Model or INKLING_MODEL)"
    }

    $tokenizerPath = Join-Path $script:ReferenceDir 'tokenizer-prompts.json'
    if (-not $Force -and (Test-Path -LiteralPath $tokenizerPath -PathType Leaf)) {
        $existing = Read-JsonFile $tokenizerPath
        if ($existing.source -like 'external-reference*') {
            Stop-Fail "refusing to overwrite an external-reference baseline with metadata; pass -Force to downgrade intentionally"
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
    Write-Host "NOTE: run -Generate with the external reference server for the parity baseline." -ForegroundColor Yellow
    exit 0
}

# ---------------------------------------------------------------------------
# -Generate (external reference server)
# ---------------------------------------------------------------------------

function Invoke-JsonPost([string]$Uri, [hashtable]$Payload) {
    $json = $Payload | ConvertTo-Json -Depth 100 -Compress
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($json)
    $response = Invoke-WebRequest -Uri $Uri -Method Post -ContentType 'application/json; charset=utf-8' `
        -Body $bytes -TimeoutSec 900 -UseBasicParsing
    return [string]$response.Content
}

function Wait-ReferenceServer([System.Diagnostics.Process]$Process, [string]$HealthUri, [string]$LogPath, [string]$ErrorPath) {
    $deadline = (Get-Date).AddMinutes(15)
    while ((Get-Date) -lt $deadline) {
        if ($Process.HasExited) {
            $tail = ''
            foreach ($path in @($LogPath, $ErrorPath)) {
                if (Test-Path -LiteralPath $path) {
                    $tail += (Get-Content -LiteralPath $path -Tail 40 -ErrorAction SilentlyContinue) -join "`n"
                }
            }
            Stop-Fail "reference server exited with code $($Process.ExitCode) before becoming healthy`n$tail"
        }
        try {
            $response = Invoke-WebRequest -Uri $HealthUri -TimeoutSec 3 -UseBasicParsing
            if ($response.StatusCode -eq 200) { return }
        } catch {
            Start-Sleep -Milliseconds 750
        }
    }
    Stop-Fail 'reference server did not become healthy within 15 minutes'
}

function Invoke-Generate {
    if (-not (Test-Path -LiteralPath $Model -PathType Leaf)) {
        Stop-Skip "model not found: $Model (set -Model or INKLING_MODEL)"
    }
    $server = Resolve-ReferenceServer
    if (-not $server) {
        Stop-Skip "external reference server not found (set AULTRAI_REF_SERVER, pass -RefServer, or populate $RefDir)"
    }
    $pythonPath = Resolve-Python
    $helper = Join-Path $script:ReferenceDir 'tools\gguf_fixtures.py'
    if (-not (Test-Path -LiteralPath $helper -PathType Leaf)) {
        Stop-Fail "missing helper: $helper"
    }

    Write-Ok "reference server: $server"

    $rawDir = Join-Path ([System.IO.Path]::GetTempPath()) "inkling-ref-raw-$PID"
    if (Test-Path -LiteralPath $rawDir) { Remove-Item -LiteralPath $rawDir -Recurse -Force }
    foreach ($sub in @('tokenize', 'apply-template', 'completion')) {
        New-Item -ItemType Directory -Path (Join-Path $rawDir $sub) -Force | Out-Null
    }
    $logPath = Join-Path $rawDir 'reference-server.log'
    $errorPath = Join-Path $rawDir 'reference-server.err.log'

    $arguments = @(
        '-m', $Model,
        '--host', '127.0.0.1',
        '--port', "$Port",
        '--ctx-size', "$CtxSize",
        '--n-gpu-layers', '0'
    )
    Write-Info "starting reference server on 127.0.0.1:$Port (CPU, log: $logPath)"
    $process = Start-Process -FilePath $server -ArgumentList $arguments -PassThru `
        -RedirectStandardOutput $logPath -RedirectStandardError $errorPath -WindowStyle Hidden
    try {
        Wait-ReferenceServer $process "http://127.0.0.1:$Port/health" $logPath $errorPath
        Write-Ok 'reference server is healthy'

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
    Write-Host "GENERATE: PASS (source=external-reference)" -ForegroundColor Green
    Write-Host "Raw responses: $rawDir"
    exit 0
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

$modes = @(@($Check, $Generate, $GenerateMetadata) | Where-Object { $_ })
if ($modes.Count -gt 1) {
    Stop-Fail 'choose exactly one of -Check, -Generate, -GenerateMetadata'
}
if ($modes.Count -eq 0) {
    $Check = $true
}

if (-not (Test-Path -LiteralPath $script:ReferenceDir -PathType Container)) {
    Stop-Fail "missing reference directory: $script:ReferenceDir"
}

if ($Check) { Invoke-Check }
if ($GenerateMetadata) { Invoke-GenerateMetadata }
if ($Generate) { Invoke-Generate }
