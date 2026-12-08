# Model matrix: proves a change did not damage another model
#
# Every supported model gets one greedy 16-token generation with a fixed raw
# prompt. The ids are compared against tests/golden/model_matrix.golden.json.
#
#   pwsh tests\golden\model_matrix.ps1            # verify
#   pwsh tests\golden\model_matrix.ps1 -Update    # regenerate (say why in the commit)
#   pwsh tests\golden\model_matrix.ps1 -Only qwen4
#
# Model paths live in tests\golden\model_matrix.models.json (relative to the repo
# root). A missing file is reported as SKIP, not as a failure, so a fresh clone
# can run the script without every GGUF.

param(
  [switch]$Update,
  [string]$Only = "",
  [string]$Config = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$exe = Join-Path $root "aultrai.exe"
if (-not (Test-Path $exe)) { Write-Output "aultrai.exe not found - run build.bat first"; exit 1 }
if ($Config -eq "") { $Config = Join-Path $PSScriptRoot "model_matrix.models.json" }
$goldenPath = Join-Path $PSScriptRoot "model_matrix.golden.json"

$models = Get-Content $Config -Raw | ConvertFrom-Json
$golden = @{}
if (Test-Path $goldenPath) {
    $g = Get-Content $goldenPath -Raw | ConvertFrom-Json
    foreach ($p in $g.PSObject.Properties) { $golden[$p.Name] = @($p.Value) }
}

$results = @()
$failed = 0
$updated = 0
foreach ($m in $models) {
    if ($Only -ne "" -and $m.name -ne $Only) { continue }
    $path = Join-Path $root $m.model
    if (-not (Test-Path $path)) {
        $results += [pscustomobject]@{ model = $m.name; status = "SKIP"; detail = "file missing" }
        continue
    }
    $env:AU_GEN_IDS = "1"
    $argv = @("--gen-raw", $m.prompt, "-n", "$($m.n)", "--temp", "0", "--ctx", "4096", "--model", $path)
    if ($m.args) { $argv += @($m.args) }
    $out = & $exe @argv 2>&1
    $line = ($out | Select-String -Pattern 'genids:' | Select-Object -Last 1)
    if (-not $line) {
        $results += [pscustomobject]@{ model = $m.name; status = "FAIL"; detail = "no genids line" }
        $failed++
        continue
    }
    # The generated text is printed without a trailing newline, so the marker can
    # share a line with it: take everything after "genids:".
    $text = [string]$line.Line
    $at = $text.IndexOf('genids:')
    $ids = @(($text.Substring($at + 7)) -split '\s+' | Where-Object { $_ -ne "" } | ForEach-Object { [int]$_ })
    if ($Update) {
        $golden[$m.name] = $ids
        $updated++
        $results += [pscustomobject]@{ model = $m.name; status = "UPDATED"; detail = "$($ids.Count) ids" }
        continue
    }
    if (-not $golden.ContainsKey($m.name)) {
        $results += [pscustomobject]@{ model = $m.name; status = "FAIL"; detail = "no golden entry (run -Update)" }
        $failed++
        continue
    }
    $want = @($golden[$m.name])
    if ($ids.Count -eq $want.Count -and (Compare-Object $ids $want -SyncWindow 0).Count -eq 0) {
        $results += [pscustomobject]@{ model = $m.name; status = "PASS"; detail = "$($ids.Count) ids" }
    } else {
        $first = 0
        while ($first -lt [Math]::Min($ids.Count, $want.Count) -and $ids[$first] -eq $want[$first]) { $first++ }
        $results += [pscustomobject]@{ model = $m.name; status = "FAIL"; detail = "first difference at index $first" }
        $failed++
    }
}
Remove-Item Env:AU_GEN_IDS -ErrorAction SilentlyContinue

$results | Format-Table -AutoSize | Out-String | Write-Output

if ($Update) {
    $obj = [ordered]@{}
    foreach ($k in ($golden.Keys | Sort-Object)) { $obj[$k] = @($golden[$k]) }
    $obj | ConvertTo-Json -Depth 4 | Out-File -Encoding ascii $goldenPath
    Write-Output "golden updated ($updated models) -> $goldenPath"
    exit 0
}

if ($failed -gt 0) { Write-Output "MODEL MATRIX FAIL: $failed model(s) changed"; exit 1 }
Write-Output "MODEL MATRIX PASS"
exit 0
