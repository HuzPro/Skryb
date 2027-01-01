# Builds Skryb's window (Tauri + WebView2) in ui\ and prints where it landed: skryb-ui.exe, which a checkout of Skryb
# finds there on its own, or with -DllOnly skryb_ui.dll, the same window as an installed Skryb.exe loads it.
param([switch]$DllOnly)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$Ui = (Resolve-Path (Join-Path $PSScriptRoot "..\ui")).Path
$Manifest = Join-Path $Ui "src-tauri\Cargo.toml"
[string[]]$What = if ($DllOnly) { "--lib" } else { "--bin", "skryb-ui" }
$File = if ($DllOnly) { "skryb_ui.dll" } else { "skryb-ui.exe" }
Push-Location $Ui
try {
    # Out-Host: only the path is this script's answer.
    pnpm install --frozen-lockfile | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "pnpm install failed with exit code $LASTEXITCODE." }
    pnpm build | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "pnpm build failed with exit code $LASTEXITCODE." }
    cargo build --release --locked @What --features custom-protocol --manifest-path $Manifest | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "cargo build of $File failed with exit code $LASTEXITCODE." }
    $about = cargo metadata --no-deps --format-version 1 --manifest-path $Manifest | ConvertFrom-Json
}
finally {
    Pop-Location
}
$Built = Join-Path $about.target_directory "release\$File"
if (-not (Test-Path $Built -PathType Leaf)) { throw "The build finished but $Built is missing." }
Write-Output ([IO.Path]::GetFullPath($Built))
