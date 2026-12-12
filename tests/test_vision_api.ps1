# End-to-end vision check: POST three generated images to /v1/chat/completions
# and print the answers. Requires a running aultrai --serve with the vision
# projector loaded.
# Usage: pwsh tests\test_vision_api.ps1 [-BaseUrl http://127.0.0.1:8080] [-Model aultrai]
param(
    [string]$BaseUrl = 'http://127.0.0.1:8080',
    [string]$Model = 'aultrai'
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$dir = Join-Path $env:TEMP 'aultrai-vision-test'
New-Item -ItemType Directory -Force -Path $dir | Out-Null

function Save-Png([string]$path, [int]$w, [int]$h, [scriptblock]$draw) {
    $bmp = New-Object System.Drawing.Bitmap($w, $h)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.Clear([System.Drawing.Color]::White)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    & $draw $g
    $bmp.Save($path, [System.Drawing.Imaging.ImageFormat]::Png)
    $g.Dispose(); $bmp.Dispose()
}

Save-Png (Join-Path $dir 'red.png') 512 512 {
    param($g)
    $b = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::Red)
    $g.FillRectangle($b, 96, 96, 320, 320)
    $b.Dispose()
}
Save-Png (Join-Path $dir 'number.png') 640 240 {
    param($g)
    $f = New-Object System.Drawing.Font('Arial', 120, [System.Drawing.FontStyle]::Bold)
    $b = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::Black)
    $g.DrawString('42', $f, $b, 40, 20)
    $f.Dispose(); $b.Dispose()
}
Save-Png (Join-Path $dir 'screenshot.png') 640 420 {
    param($g)
    $g.Clear([System.Drawing.Color]::FromArgb(245,245,245))
    $bar = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(40,70,120))
    $g.FillRectangle($bar, 0, 0, 640, 56)
    $bar.Dispose()
    $wf = New-Object System.Drawing.Font('Segoe UI', 22, [System.Drawing.FontStyle]::Bold)
    $bf = New-Object System.Drawing.Font('Segoe UI', 20)
    $wb = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::White)
    $bb = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::Black)
    $g.DrawString('AULTRAI Vision Test', $wf, $wb, 16, 10)
    $g.DrawString('Settings', $bf, $bb, 40, 120)
    $g.DrawString('Save', $bf, $bb, 40, 180)
    $g.DrawString('Cancel', $bf, $bb, 40, 240)
    $wf.Dispose(); $bf.Dispose(); $wb.Dispose(); $bb.Dispose()
}

function Ask([string]$image, [string]$question) {
    $b64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes($image))
    $body = @{
        model = $Model
        temperature = 0
        max_tokens = 64
        messages = @(@{
            role = 'user'
            content = @(
                @{ type = 'text'; text = $question },
                @{ type = 'image_url'; image_url = @{ url = "data:image/png;base64,$b64" } }
            )
        })
    } | ConvertTo-Json -Depth 12
    $res = Invoke-RestMethod -Uri "$BaseUrl/v1/chat/completions" -Method Post `
        -ContentType 'application/json' -Body $body -TimeoutSec 600
    return $res.choices[0].message.content
}

$fail = 0
$cases = @(
    @{ file = 'red.png';        q = 'What colour is the square? Answer with one word.'; want = 'red' },
    @{ file = 'number.png';     q = 'What number is written in the image? Answer with digits only.'; want = '42' },
    @{ file = 'screenshot.png'; q = 'What is the title in the blue title bar?'; want = 'aultrai' }
)
foreach ($c in $cases) {
    $ans = Ask (Join-Path $dir $c.file) $c.q
    Write-Host ("[{0}] {1}" -f $c.file, ($ans -replace "`r?`n", ' '))
    if ($ans.ToLower().Contains($c.want)) { Write-Host '  [ OK ]' -ForegroundColor Green }
    else { Write-Host "  [FAIL] expected '$($c.want)'" -ForegroundColor Red; $fail = 1 }
}
if ($fail) { Write-Host 'VISION-API: FAIL' -ForegroundColor Red; exit 1 }
Write-Host 'VISION-API: PASS' -ForegroundColor Green
exit 0
