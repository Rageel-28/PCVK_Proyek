# Generates the Android and iOS launcher icons from the splash screen's
# _LogoMark (lib/screens/splash_screen.dart):
#
#   rounded square, diagonal gradient #141A34 -> #232A46,
#   MaterialIcons "document_scanner_outlined" glyph (#FEA619, 48/104 of the
#   mark), and an accent dot (#FEA619, 14/104, 18/104 from the right/bottom).
#
# The glyph is rendered from the MaterialIcons font that ships with the
# Flutter SDK, so the icon matches the splash mark exactly and no package or
# network access is needed. Re-run after changing the proportions in the
# splash screen:
#
#   powershell -ExecutionPolicy Bypass -File tool/generate_icon.ps1

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing

$resRoot = Join-Path $PSScriptRoot '..\android\app\src\main\res'
$iosIconSet = Join-Path $PSScriptRoot '..\ios\Runner\Assets.xcassets\AppIcon.appiconset'
$flutterRoot = (Get-Command flutter).Source | Split-Path | Split-Path
$iconFont = Join-Path $flutterRoot 'bin\cache\artifacts\material_fonts\materialicons-regular.otf'

if (-not (Test-Path $iconFont)) {
    throw "MaterialIcons font not found at $iconFont"
}

# Proportions copied from _LogoMark in splash_screen.dart.
$GlyphRatio = 48.0 / 104.0
$DotRatio = 14.0 / 104.0
$DotInsetRatio = 18.0 / 104.0
$CornerRatio = 30.0 / 104.0
$GlyphCodePoint = 0xEFE1  # Icons.document_scanner_outlined

$GradientTopLeft = [System.Drawing.Color]::FromArgb(255, 0x14, 0x1A, 0x34)
$GradientBottomRight = [System.Drawing.Color]::FromArgb(255, 0x23, 0x2A, 0x46)
$Accent = [System.Drawing.Color]::FromArgb(255, 0xFE, 0xA6, 0x19)

$fonts = New-Object System.Drawing.Text.PrivateFontCollection
$fonts.AddFontFile($iconFont)
$iconFamily = $fonts.Families | Where-Object { $_.Name -eq 'Material Icons' } | Select-Object -First 1
if ($null -eq $iconFamily) {
    throw 'Material Icons font family not found in the Flutter SDK font.'
}

function New-Canvas([int]$size, [bool]$opaque) {
    $format = if ($opaque) {
        [System.Drawing.Imaging.PixelFormat]::Format32bppPArgb
    } else {
        [System.Drawing.Imaging.PixelFormat]::Format32bppArgb
    }
    $bmp = New-Object System.Drawing.Bitmap($size, $size, $format)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.PixelOffsetMode = [System.Drawing.Drawing2D.PixelOffsetMode]::HighQuality
    $g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
    $g.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAlias
    if (-not $opaque) {
        $g.Clear([System.Drawing.Color]::Transparent)
    }
    return @{ Bitmap = $bmp; Graphics = $g }
}

function New-RoundedRectPath([float]$x, [float]$y, [float]$w, [float]$h, [float]$r) {
    $path = New-Object System.Drawing.Drawing2D.GraphicsPath
    $d = $r * 2
    $path.AddArc($x, $y, $d, $d, 180, 90)
    $path.AddArc($x + $w - $d, $y, $d, $d, 270, 90)
    $path.AddArc($x + $w - $d, $y + $h - $d, $d, $d, 0, 90)
    $path.AddArc($x, $y + $h - $d, $d, $d, 90, 90)
    $path.CloseFigure()
    return $path
}

function Fill-GradientSquare([System.Drawing.Graphics]$g, [float]$x, [float]$y, [float]$size) {
    $rect = New-Object System.Drawing.RectangleF($x, $y, $size, $size)
    $brush = New-Object System.Drawing.Drawing2D.LinearGradientBrush($rect, $GradientTopLeft, $GradientBottomRight, [float]45)
    $g.FillRectangle($brush, $rect)
    $brush.Dispose()
}

function Draw-GlyphPath([System.Drawing.Graphics]$g, [float]$centerX, [float]$centerY, [float]$glyphSize, [System.Drawing.Color]$color) {
    $path = New-Object System.Drawing.Drawing2D.GraphicsPath
    $format = [System.Drawing.StringFormat]::GenericTypographic.Clone()
    $path.AddString([string][char]$GlyphCodePoint, $iconFamily, 0, [float]$glyphSize, [System.Drawing.PointF]::new(0, 0), $format)
    $bounds = $path.GetBounds()
    $dx = $centerX - ($bounds.X + $bounds.Width / 2)
    $dy = $centerY - ($bounds.Y + $bounds.Height / 2)
    $matrix = New-Object System.Drawing.Drawing2D.Matrix
    $matrix.Translate([float]$dx, [float]$dy)
    $path.Transform($matrix)
    $brush = New-Object System.Drawing.SolidBrush($color)
    $g.FillPath($brush, $path)
    $brush.Dispose()
    $matrix.Dispose()
    $path.Dispose()
}

function Draw-Dot([System.Drawing.Graphics]$g, [float]$markX, [float]$markY, [float]$markSize, [System.Drawing.Color]$color) {
    $dotSize = $markSize * $DotRatio
    $inset = $markSize * $DotInsetRatio
    $dotX = $markX + $markSize - $inset - $dotSize
    $dotY = $markY + $markSize - $inset - $dotSize
    $brush = New-Object System.Drawing.SolidBrush($color)
    $g.FillEllipse($brush, $dotX, $dotY, $dotSize, $dotSize)
    $brush.Dispose()
}

function New-LegacyMaster([int]$size) {
    $c = New-Canvas $size $false
    $radius = $size * $CornerRatio
    $path = New-RoundedRectPath 0 0 $size $size $radius
    $c.Graphics.SetClip($path)
    Fill-GradientSquare $c.Graphics 0 0 $size
    $c.Graphics.ResetClip()
    Draw-GlyphPath $c.Graphics ($size / 2) ($size / 2) ($size * $GlyphRatio) $Accent
    Draw-Dot $c.Graphics 0 0 $size $Accent
    $path.Dispose()
    return $c
}

function New-IosMaster([int]$size) {
    $c = New-Canvas $size $true
    Fill-GradientSquare $c.Graphics 0 0 $size
    Draw-GlyphPath $c.Graphics ($size / 2) ($size / 2) ($size * $GlyphRatio) $Accent
    Draw-Dot $c.Graphics 0 0 $size $Accent
    return $c
}

function New-AdaptiveBackgroundMaster([int]$size) {
    $c = New-Canvas $size $true
    Fill-GradientSquare $c.Graphics 0 0 $size
    return $c
}

# The launcher crops adaptive icons to a mask; the mark sits at 72% of the
# 108dp canvas so the glyph and dot stay inside the 66dp safe zone.
function New-AdaptiveForegroundMaster([int]$size, [System.Drawing.Color]$color) {
    $c = New-Canvas $size $false
    $mark = $size * 0.72
    $offset = ($size - $mark) / 2
    Draw-GlyphPath $c.Graphics ($size / 2) ($size / 2) ($mark * $GlyphRatio) $color
    Draw-Dot $c.Graphics $offset $offset $mark $color
    return $c
}

function Save-Resized($masterBitmap, [int]$size, [string]$outPath, [bool]$opaque) {
    $format = if ($opaque) {
        [System.Drawing.Imaging.PixelFormat]::Format24bppRgb
    } else {
        [System.Drawing.Imaging.PixelFormat]::Format32bppArgb
    }
    $out = New-Object System.Drawing.Bitmap($size, $size, $format)
    $g = [System.Drawing.Graphics]::FromImage($out)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.PixelOffsetMode = [System.Drawing.Drawing2D.PixelOffsetMode]::HighQuality
    $g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
    $attr = New-Object System.Drawing.Imaging.ImageAttributes
    $attr.SetWrapMode([System.Drawing.Drawing2D.WrapMode]::TileFlipXY)
    $dest = New-Object System.Drawing.Rectangle(0, 0, $size, $size)
    $g.DrawImage($masterBitmap, $dest, 0, 0, $masterBitmap.Width, $masterBitmap.Height, [System.Drawing.GraphicsUnit]::Pixel, $attr)
    $attr.Dispose()
    $g.Dispose()
    $dir = Split-Path $outPath -Parent
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Path $dir -Force | Out-Null
    }
    $out.Save($outPath, [System.Drawing.Imaging.ImageFormat]::Png)
    $out.Dispose()
}

$masterSize = 1024

# Android legacy launcher icons (rounded square, transparent outside).
$legacy = New-LegacyMaster $masterSize
$legacyDensities = @{ 'mdpi' = 48; 'hdpi' = 72; 'xhdpi' = 96; 'xxhdpi' = 144; 'xxxhdpi' = 192 }
foreach ($d in $legacyDensities.GetEnumerator()) {
    $path = Join-Path $resRoot "mipmap-$($d.Key)\ic_launcher.png"
    Save-Resized $legacy.Bitmap $d.Value $path $false
    Write-Host "wrote $path ($($d.Value)x$($d.Value))"
}
$legacy.Graphics.Dispose()
$legacy.Bitmap.Dispose()

# Android adaptive icon layers (108dp canvas).
$adaptiveBg = New-AdaptiveBackgroundMaster $masterSize
$adaptiveFg = New-AdaptiveForegroundMaster $masterSize $Accent
$adaptiveMono = New-AdaptiveForegroundMaster $masterSize ([System.Drawing.Color]::White)
$adaptiveDensities = @{ 'mdpi' = 108; 'hdpi' = 162; 'xhdpi' = 216; 'xxhdpi' = 324; 'xxxhdpi' = 432 }
foreach ($d in $adaptiveDensities.GetEnumerator()) {
    $dir = Join-Path $resRoot "mipmap-$($d.Key)"
    Save-Resized $adaptiveBg.Bitmap $d.Value (Join-Path $dir 'ic_launcher_background.png') $false
    Save-Resized $adaptiveFg.Bitmap $d.Value (Join-Path $dir 'ic_launcher_foreground.png') $false
    Save-Resized $adaptiveMono.Bitmap $d.Value (Join-Path $dir 'ic_launcher_monochrome.png') $false
    Write-Host "wrote adaptive layers in mipmap-$($d.Key) ($($d.Value)x$($d.Value))"
}
$adaptiveBg.Graphics.Dispose(); $adaptiveBg.Bitmap.Dispose()
$adaptiveFg.Graphics.Dispose(); $adaptiveFg.Bitmap.Dispose()
$adaptiveMono.Graphics.Dispose(); $adaptiveMono.Bitmap.Dispose()

$anyDpi = Join-Path $resRoot 'mipmap-anydpi-v26'
New-Item -ItemType Directory -Path $anyDpi -Force | Out-Null
$adaptiveXml = @'
<?xml version="1.0" encoding="utf-8"?>
<adaptive-icon xmlns:android="http://schemas.android.com/apk/res/android">
    <background android:drawable="@mipmap/ic_launcher_background" />
    <foreground android:drawable="@mipmap/ic_launcher_foreground" />
    <monochrome android:drawable="@mipmap/ic_launcher_monochrome" />
</adaptive-icon>
'@
Set-Content -Path (Join-Path $anyDpi 'ic_launcher.xml') -Value $adaptiveXml -Encoding ascii
Write-Host "wrote $(Join-Path $anyDpi 'ic_launcher.xml')"

# iOS app icons (full square, no alpha; iOS applies the corner mask itself).
$ios = New-IosMaster $masterSize
$contents = Get-Content (Join-Path $iosIconSet 'Contents.json') -Raw | ConvertFrom-Json
foreach ($img in $contents.images) {
    if (-not $img.filename) { continue }
    $base = [double]($img.size.Split('x')[0])
    $scale = [double]($img.scale -replace 'x$', '')
    $px = [int]($base * $scale)
    $path = Join-Path $iosIconSet $img.filename
    Save-Resized $ios.Bitmap $px $path $true
    Write-Host "wrote $($img.filename) ($($px)x$($px))"
}
$ios.Graphics.Dispose()
$ios.Bitmap.Dispose()

Write-Host 'Done.'
