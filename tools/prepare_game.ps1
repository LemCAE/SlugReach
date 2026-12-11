param(
    [Parameter(Mandatory)][string]$GameDirectory,
    [string]$Runtime = 'outputs/game',
    [switch]$EnableSlugcatModule
)
$ErrorActionPreference = 'Stop'
$source = (Resolve-Path -LiteralPath $GameDirectory).Path
$root = Split-Path $PSScriptRoot -Parent
$runtime = [IO.Path]::GetFullPath($Runtime, $root)
$private = [IO.Path]::GetFullPath((Join-Path $root 'outputs')) + [IO.Path]::DirectorySeparatorChar
if (!$runtime.StartsWith($private, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Runtime must be a dedicated subdirectory of SlugReach/outputs.'
}
if (!(Test-Path (Join-Path $source 'RainWorld.exe'))) { throw 'RainWorld.exe is missing.' }
if ($runtime.Equals($source, [StringComparison]::OrdinalIgnoreCase) -or
    $runtime.StartsWith($source + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Choose a separate game source directory.'
}
if ((Test-Path $runtime) -and ((Get-Item $runtime).Attributes -band [IO.FileAttributes]::ReparsePoint)) {
    throw 'Runtime must be a regular directory.'
}
$assembly = Join-Path $root 'simulator/mod/bin/Release/netstandard2.1/SlugReach.dll'
dotnet build (Join-Path $root 'simulator/mod') -c Release "-p:RainWorldDir=$source"
if ($LASTEXITCODE) { throw 'Mod build failed.' }

$gameRunning = Get-Process RainWorld -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq (Join-Path $runtime 'RainWorld.exe') }
if ($gameRunning) { throw 'Close the private game instance before updating it.' }
$stamp = Join-Path $runtime '.slugreach-runtime'
if ((Test-Path -LiteralPath $stamp) -and [IO.Path]::GetFullPath((Get-Content -LiteralPath $stamp -Raw).Trim()) -ne $source) {
    throw 'This copy uses another game source. Choose a new private runtime directory.'
}
if (!(Test-Path -LiteralPath $stamp)) {
    robocopy $source $runtime /E /MT:12 /XD mergedmods mods reshade-shaders cache /XF enabledMods.txt enabledModsVersion.txt LogOutput.log consoleLog.txt RW.ini ReShadePreset.ini version.dll dxgi.dll /NFL /NDL /NP
    if ($LASTEXITCODE -ge 8) { throw "Game copy failed ($LASTEXITCODE)." }
}
$stream = Join-Path $runtime 'RainWorld_Data/StreamingAssets'
$mods = Join-Path $stream 'mods'
New-Item -ItemType Directory -Force $mods | Out-Null
$enabled = Join-Path $stream 'enabledMods.txt'
if ($EnableSlugcatModule) {
    $dlc = Join-Path $source 'RainWorld_Data/StreamingAssets/mods/moreslugcats'
    if (!(Test-Path -LiteralPath $dlc)) { throw 'The installed More Slugcats module was not found.' }
    robocopy $dlc (Join-Path $mods 'moreslugcats') /E /MT:12 /NFL /NDL /NP
    if ($LASTEXITCODE -ge 8) { throw "Module copy failed ($LASTEXITCODE)." }
}
$lab = Join-Path $mods 'slugreach'
New-Item -ItemType Directory -Force (Join-Path $lab 'plugins') | Out-Null
Copy-Item -LiteralPath $assembly -Destination (Join-Path $lab 'plugins/SlugReach.dll') -Force
Copy-Item -LiteralPath (Join-Path $root 'simulator/mod/modinfo.json') -Destination $lab -Force
@('slugreach'; if ($EnableSlugcatModule) { 'moreslugcats' }) | Set-Content -LiteralPath $enabled -Encoding ascii
Copy-Item -LiteralPath (Join-Path $stream 'GameVersion.txt') -Destination (Join-Path $stream 'enabledModsVersion.txt') -Force
Set-Content -LiteralPath $stamp -Value $source
Write-Host "Prepared private game at $runtime"
