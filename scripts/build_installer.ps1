# Builds Skryb-Setup-<version>.exe and latest.json into dist\.
#
# It stages one whole version (what installer\Skryb.iss ships) and compiles that with Inno Setup 6:
#   version\                     skryb_host.dll, skryb-check.exe, the native engines, licences and notices
#   version\programs\            Skryb.exe and skryb-cli.exe, which start the version in use (native\host)
#   version\Lib\...\skryb_ui.dll  the window, where those two look for it
#   bin\skryb.cmd               the `skryb` command
# What isn't given is built here, the engines aside: native\README.md says how to build those.
param(
    [string]$Version = "",      # of this release. Another one only tries out an update
    [string]$OutputDir = "",
    [string]$PayloadDir = "",
    [string]$EnginesDir = "",   # with every native engine in it
    [string]$WindowDll = "",    # skryb_ui.dll
    [string]$Features = "",     # "stand-in" for trying it without a microphone
    [string]$Iscc = "",
    [switch]$Fast,              # a bigger installer in less time
    [switch]$StageOnly
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Releases = "https://github.com/HuzPro/Skryb/releases"

$RequiredNativeDlls = @(
    "qasr.dll",
    "qasr_cuda.dll",
    "npk.dll",
    "npk_cuda.dll",
    "nd.dll",
    "nd_cuda.dll",
    "tdt_cpu.dll",
    "ct_cpu_sse41.dll",
    "ct_cpu_avx2.dll",
    "ct_cpu_avxvnni.dll",
    "ct_cpu_avx512.dll",
    "npk_cpu_sse41.dll",
    "npk_cpu_avx2.dll",
    "npk_cpu_avxvnni.dll",
    "npk_cpu_avx512.dll",
    "qasr_cpu_avx2.dll",
    "qasr_cpu_avxvnni.dll",
    "qasr_cpu_avx512.dll",
    "nd_cpu_avx2.dll",
    "nd_cpu_avxvnni.dll",
    "nd_cpu_avx512.dll"
)

$AllowedLicenses = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
foreach ($id in @(
    "MIT",
    "MIT-0",
    "MIT-CMU",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "BSD-2-Clause-Patent",
    "ISC",
    "Zlib",
    "0BSD",
    "Unlicense",
    "BSL-1.0",
    "Unicode-3.0",
    "Unicode-DFS-2016",
    "CDLA-Permissive-2.0",
    "CC0-1.0",
    "FTL"
)) {
    [void]$AllowedLicenses.Add($id)
}

$AllowedSpdxExceptions = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
foreach ($exc in @(
    "LLVM-exception",
    "Unicode-3.0"
)) {
    [void]$AllowedSpdxExceptions.Add($exc)
}

# Upstream Tauri transitive MPL-2.0 crates allowed only inside ui\src-tauri (never in the root workspace).
$AllowedTauriMplCrates = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::Ordinal)
foreach ($name in @(
    "cssparser",
    "cssparser-macros",
    "dtoa-short",
    "option-ext",
    "selectors"
)) {
    [void]$AllowedTauriMplCrates.Add($name)
}

function Read-WorkspaceVersion {
    $toml = Get-Content (Join-Path $RepoRoot "Cargo.toml") -Raw
    if ($toml -match '(?ms)\[workspace\.package\].*?^\s*version\s*=\s*"([^"]+)"') {
        return $Matches[1]
    }
    throw "Could not read workspace.package.version from Cargo.toml."
}

function Resolve-Iscc([string]$Explicit) {
    if ($Explicit) {
        if (-not (Test-Path $Explicit)) { throw "ISCC.exe not found at $Explicit." }
        return (Resolve-Path $Explicit).Path
    }
    $onPath = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    if ($onPath) { return $onPath.Source }
    foreach ($candidate in @(
        (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe"),
        (Join-Path ${env:ProgramFiles(x86)} "Inno Setup 6\ISCC.exe"),
        (Join-Path $env:ProgramFiles "Inno Setup 6\ISCC.exe")
    )) {
        if ($candidate -and (Test-Path $candidate)) { return $candidate }
    }
    throw "Inno Setup compiler (ISCC.exe) not found. Install Inno Setup 6 or pass -Iscc."
}

# Where cargo puts what it builds: CARGO_TARGET_DIR, this PC's .cargo\local.toml, or target\ beside the manifest.
function Get-TargetDir([string]$Manifest) {
    Push-Location (Split-Path -Parent $Manifest)
    try {
        $about = cargo metadata --no-deps --format-version 1 --manifest-path $Manifest
        if ($LASTEXITCODE -ne 0) { throw "cargo metadata failed with exit code $LASTEXITCODE for $Manifest." }
    }
    finally {
        Pop-Location
    }
    return [IO.Path]::GetFullPath(($about | ConvertFrom-Json).target_directory)
}

function Get-SpdxTokens([string]$Expression) {
    $tokens = [System.Collections.Generic.List[string]]::new()
    $matches = [regex]::Matches($Expression, '\(|\)|/|[^\s()/]+')
    foreach ($m in $matches) {
        $tokens.Add($m.Value)
    }
    return ,$tokens
}

# Precedence (loosest to tightest): OR < AND < legacy '/' (OR) < WITH.
function Parse-SpdxOr([System.Collections.Generic.List[string]]$Tokens, [ref]$Pos, [bool]$AllowMpl2) {
    $value = Parse-SpdxAnd $Tokens $Pos $AllowMpl2
    while ($Pos.Value -lt $Tokens.Count -and $Tokens[$Pos.Value] -ieq "OR") {
        $Pos.Value++
        $right = Parse-SpdxAnd $Tokens $Pos $AllowMpl2
        $value = $value -or $right
    }
    return $value
}

function Parse-SpdxAnd([System.Collections.Generic.List[string]]$Tokens, [ref]$Pos, [bool]$AllowMpl2) {
    $value = Parse-SpdxSlash $Tokens $Pos $AllowMpl2
    while ($Pos.Value -lt $Tokens.Count -and $Tokens[$Pos.Value] -ieq "AND") {
        $Pos.Value++
        $right = Parse-SpdxSlash $Tokens $Pos $AllowMpl2
        $value = $value -and $right
    }
    return $value
}

function Parse-SpdxSlash([System.Collections.Generic.List[string]]$Tokens, [ref]$Pos, [bool]$AllowMpl2) {
    $value = Parse-SpdxAtom $Tokens $Pos $AllowMpl2
    while ($Pos.Value -lt $Tokens.Count -and $Tokens[$Pos.Value] -eq "/") {
        $Pos.Value++
        $right = Parse-SpdxAtom $Tokens $Pos $AllowMpl2
        $value = $value -or $right
    }
    return $value
}

function Parse-SpdxAtom([System.Collections.Generic.List[string]]$Tokens, [ref]$Pos, [bool]$AllowMpl2) {
    if ($Pos.Value -ge $Tokens.Count) { return $false }
    $tok = $Tokens[$Pos.Value]
    if ($tok -eq "(") {
        $Pos.Value++
        $inner = Parse-SpdxOr $Tokens $Pos $AllowMpl2
        if ($Pos.Value -ge $Tokens.Count -or $Tokens[$Pos.Value] -ne ")") { return $false }
        $Pos.Value++
        return $inner
    }
    if ($tok -eq ")" -or $tok -eq "/" -or $tok -ieq "AND" -or $tok -ieq "OR" -or $tok -ieq "WITH") {
        return $false
    }
    $Pos.Value++
    if ($Pos.Value -lt $Tokens.Count -and $Tokens[$Pos.Value] -ieq "WITH") {
        $Pos.Value++
        if ($Pos.Value -ge $Tokens.Count) { return $false }
        $exception = $Tokens[$Pos.Value]
        $Pos.Value++
        if (-not $AllowedSpdxExceptions.Contains($exception)) {
            return $false
        }
    }
    if ($AllowedLicenses.Contains($tok)) { return $true }
    if ($AllowMpl2 -and $tok -ieq "MPL-2.0") { return $true }
    return $false
}

function Test-AllowedLicenseExpression([string]$Expression, [switch]$AllowMpl2) {
    if ([string]::IsNullOrWhiteSpace($Expression)) { return $false }
    $tokens = Get-SpdxTokens $Expression
    if ($tokens.Count -eq 0) { return $false }
    $pos = 0
    $allowed = Parse-SpdxOr $tokens ([ref]$pos) ([bool]$AllowMpl2)
    return $allowed -and ($pos -eq $tokens.Count)
}

function Assert-NoForbiddenNoticeText([string]$Path, [string]$Text) {
    if ($Text -match '(?i)\b(A?GPL|LGPL|MPL)(?:-[0-9.]+)?\b') {
        throw "Forbidden copyleft licence reference '$($Matches[0])' found in $Path."
    }
}

function Read-CargoLockPackageKeys([string]$LockPath) {
    $keys = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::Ordinal)
    $currentName = ""
    $currentVersion = ""
    $hasSource = $false
    foreach ($line in (Get-Content $LockPath)) {
        if ($line -eq "[[package]]") {
            if ($currentName -and $currentVersion -and $hasSource) {
                [void]$keys.Add("$currentName@$currentVersion")
            }
            $currentName = ""
            $currentVersion = ""
            $hasSource = $false
        }
        elseif ($line -match '^name\s*=\s*"([^"]+)"') {
            $currentName = $Matches[1]
        }
        elseif ($line -match '^version\s*=\s*"([^"]+)"') {
            $currentVersion = $Matches[1]
        }
        elseif ($line -match '^source\s*=\s*"([^"]+)"') {
            $hasSource = $true
        }
    }
    if ($currentName -and $currentVersion -and $hasSource) {
        [void]$keys.Add("$currentName@$currentVersion")
    }
    return ,$keys
}

function Get-CrateLicenseFiles([string]$ManifestPath, [string]$LicenseFile) {
    $dir = Split-Path -Parent $ManifestPath
    $files = [System.Collections.Generic.List[object]]::new()
    if (-not $dir -or -not (Test-Path $dir)) { return ,$files }
    $seen = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    $candidates = [System.Collections.Generic.List[string]]::new()
    if ($LicenseFile) {
        $explicit = Join-Path $dir $LicenseFile
        if ((Test-Path $explicit -PathType Leaf) -and $seen.Add($explicit)) {
            $candidates.Add($explicit)
        }
    }
    $found = @(Get-ChildItem -Path $dir -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match '(?i)(license|licence|copying|notice|copyright)' } |
        Sort-Object Name)
    $hasPermissiveFile = (@($found | Where-Object { $_.Name -match '(?i)(mit|apache|bsd|isc|zlib|unlicense|0bsd)' }).Count -gt 0)
    foreach ($file in $found) {
        if ($hasPermissiveFile -and ($file.Name -match '(?i)(^|[-_.])(a?gpl|lgpl|mpl)')) {
            continue
        }
        if ($seen.Add($file.FullName)) {
            $candidates.Add($file.FullName)
        }
    }
    foreach ($filePath in $candidates) {
        try {
            $content = [System.IO.File]::ReadAllText($filePath, [System.Text.Encoding]::UTF8).Replace("`r`n", "`n").Trim()
            if ($content) {
                $files.Add([pscustomobject]@{
                    Name    = (Split-Path -Leaf $filePath)
                    Content = $content
                })
            }
        }
        catch {
            # Unreadable or non-UTF8 files are skipped; the SPDX licence ID is still recorded.
        }
    }
    return ,$files
}

function Get-TextSha256([string]$Text) {
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $bytes = [System.Text.Encoding]::UTF8.GetBytes($Text)
        return ([System.BitConverter]::ToString($sha.ComputeHash($bytes))).Replace("-", "").ToLowerInvariant()
    }
    finally {
        $sha.Dispose()
    }
}

function Read-ExternalCrateMetadata(
    [string]$Label,
    [string]$ManifestPath,
    [string]$LockPath,
    [System.Collections.Generic.HashSet[string]]$AllowedMplCrates
) {
    if (-not (Test-Path $ManifestPath -PathType Leaf)) { throw "$Label manifest not found at $ManifestPath." }
    if (-not (Test-Path $LockPath -PathType Leaf)) { throw "$Label lockfile not found at $LockPath." }
    $lockKeys = Read-CargoLockPackageKeys $LockPath

    Push-Location $RepoRoot
    try {
        $metaJson = & cargo metadata --manifest-path $ManifestPath --format-version 1 --locked --offline 2>$null
        if ($LASTEXITCODE -ne 0) {
            $metaJson = & cargo metadata --manifest-path $ManifestPath --format-version 1 --locked
            if ($LASTEXITCODE -ne 0) {
                throw "cargo metadata failed for $Label ($ManifestPath) with exit code $LASTEXITCODE."
            }
        }
    }
    finally {
        Pop-Location
    }

    $meta = $metaJson | ConvertFrom-Json
    $workspaceIds = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::Ordinal)
    foreach ($member in @($meta.workspace_members)) {
        [void]$workspaceIds.Add([string]$member)
    }

    $external = @($meta.packages |
        Where-Object { -not $workspaceIds.Contains([string]$_.id) } |
        Sort-Object name, version)

    $resolvedKeys = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::Ordinal)
    $disallowed = [System.Collections.Generic.List[string]]::new()
    foreach ($pkg in $external) {
        [void]$resolvedKeys.Add("$($pkg.name)@$($pkg.version)")
        $expr = if ($null -ne $pkg.license) { [string]$pkg.license } else { "" }
        $ok = Test-AllowedLicenseExpression $expr
        if (-not $ok -and $null -ne $AllowedMplCrates -and $AllowedMplCrates.Contains([string]$pkg.name)) {
            $ok = Test-AllowedLicenseExpression $expr -AllowMpl2
        }
        if (-not $ok) {
            $shown = if ($expr) { $expr } else { "<missing>" }
            $disallowed.Add("$($pkg.name) $($pkg.version): $shown")
        }
    }

    $missingFromMeta = @($lockKeys | Where-Object { -not $resolvedKeys.Contains($_) } | Sort-Object)
    if ($missingFromMeta.Count -gt 0) {
        throw ("$Label lockfile entries missing from cargo metadata licence audit: " + ($missingFromMeta -join ", "))
    }
    if ($disallowed.Count -gt 0) {
        throw ("Disallowed or unverified crate licences detected in ${Label}:`n  - " + ($disallowed -join "`n  - "))
    }
    return ,$external
}

function New-ThirdPartyNotices([string]$OutputPath, [string]$AppVersion) {
    $rootExternal = Read-ExternalCrateMetadata `
        -Label "Rust workspace" `
        -ManifestPath (Join-Path $RepoRoot "Cargo.toml") `
        -LockPath (Join-Path $RepoRoot "Cargo.lock") `
        -AllowedMplCrates $null

    $tauriExternal = Read-ExternalCrateMetadata `
        -Label "UI shell (ui/src-tauri)" `
        -ManifestPath (Join-Path $RepoRoot "ui\src-tauri\Cargo.toml") `
        -LockPath (Join-Path $RepoRoot "ui\src-tauri\Cargo.lock") `
        -AllowedMplCrates $AllowedTauriMplCrates

    $crateNotices = @(Get-ChildItem -Path (Join-Path $RepoRoot "crates") -Recurse -File -Filter "THIRD-PARTY.txt" -ErrorAction SilentlyContinue |
        Sort-Object FullName)
    $nativeDir = Join-Path $RepoRoot "native"
    $nativeNotices = @()
    if (Test-Path $nativeDir) {
        $nativeRoot = (Resolve-Path $nativeDir).Path
        $nativeNotices = @(Get-ChildItem -Path $nativeRoot -Recurse -File -ErrorAction SilentlyContinue |
            Where-Object {
                $relNative = $_.FullName.Substring($nativeRoot.Length).TrimStart('\', '/')
                $parts = $relNative -split '[\\/]'
                (-not ($parts -contains 'build')) -and
                $_.Name -match '(?i)^(license|licence|notice|copying|third-party)'
            } |
            Sort-Object FullName)
    }

    foreach ($noticeFile in @($crateNotices) + @($nativeNotices)) {
        $rel = $noticeFile.FullName.Substring($RepoRoot.Length + 1)
        $text = [System.IO.File]::ReadAllText($noticeFile.FullName, [System.Text.Encoding]::UTF8)
        Assert-NoForbiddenNoticeText $rel $text
    }

    # Combine unique crate@version entries across workspace and ui/src-tauri for full licence texts.
    $uniqueCrates = [System.Collections.Generic.Dictionary[string, object]]::new([System.StringComparer]::Ordinal)
    foreach ($pkg in @($rootExternal) + @($tauriExternal)) {
        $key = "$($pkg.name)@$($pkg.version)"
        if (-not $uniqueCrates.ContainsKey($key)) {
            $uniqueCrates[$key] = $pkg
        }
    }
    $allExternal = @($uniqueCrates.Values | Sort-Object name, version)

    $rule = "=" * 70
    $sb = [System.Text.StringBuilder]::new()
    [void]$sb.AppendLine("Skryb ${AppVersion}: Third-Party Software Notices")
    [void]$sb.AppendLine($rule)
    [void]$sb.AppendLine("")
    [void]$sb.AppendLine("This distribution of Skryb incorporates the third-party open-source")
    [void]$sb.AppendLine("components listed below. Each component remains the property of its")
    [void]$sb.AppendLine("respective authors and is provided under the licence terms reproduced here.")
    [void]$sb.AppendLine("")
    [void]$sb.AppendLine("Rust workspace dependencies ($($rootExternal.Count)):")
    foreach ($pkg in $rootExternal) {
        [void]$sb.AppendLine("  - $($pkg.name) $($pkg.version) ($($pkg.license))")
    }
    [void]$sb.AppendLine("")
    [void]$sb.AppendLine("Settings window dependencies ($($tauriExternal.Count)):")
    foreach ($pkg in $tauriExternal) {
        [void]$sb.AppendLine("  - $($pkg.name) $($pkg.version) ($($pkg.license))")
    }
    [void]$sb.AppendLine("")

    if ($crateNotices.Count -gt 0) {
        [void]$sb.AppendLine("Embedded crate attributions ($($crateNotices.Count)):")
        foreach ($file in $crateNotices) {
            $rel = $file.FullName.Substring($RepoRoot.Length + 1).Replace('\', '/')
            [void]$sb.AppendLine("  - $rel")
        }
        [void]$sb.AppendLine("")
    }

    if ($nativeNotices.Count -gt 0) {
        [void]$sb.AppendLine("Native component notices ($($nativeNotices.Count)):")
        foreach ($file in $nativeNotices) {
            $rel = $file.FullName.Substring($RepoRoot.Length + 1).Replace('\', '/')
            [void]$sb.AppendLine("  - $rel")
        }
        [void]$sb.AppendLine("")
    }

    foreach ($file in @($crateNotices) + @($nativeNotices)) {
        $rel = $file.FullName.Substring($RepoRoot.Length + 1).Replace('\', '/')
        $text = [System.IO.File]::ReadAllText($file.FullName, [System.Text.Encoding]::UTF8).Trim()
        [void]$sb.AppendLine($rule)
        [void]$sb.AppendLine($rel)
        [void]$sb.AppendLine($rule)
        [void]$sb.AppendLine("")
        [void]$sb.AppendLine($text)
        [void]$sb.AppendLine("")
    }

    # Deduplicate verbatim-identical licence files (e.g. hundreds of identical LICENSE-APACHE copies)
    # while keeping every crate-specific copyright, NOTICE, and unique licence file verbatim.
    $pkgFiles = [System.Collections.Generic.Dictionary[string, object]]::new([System.StringComparer]::Ordinal)
    $hashCounts = [System.Collections.Generic.Dictionary[string, int]]::new([System.StringComparer]::Ordinal)
    $hashSample = [System.Collections.Generic.Dictionary[string, object]]::new([System.StringComparer]::Ordinal)
    foreach ($pkg in $allExternal) {
        $key = "$($pkg.name)@$($pkg.version)"
        $licFile = if ($null -ne $pkg.license_file) { [string]$pkg.license_file } else { "" }
        $entries = Get-CrateLicenseFiles ([string]$pkg.manifest_path) $licFile
        $tagged = [System.Collections.Generic.List[object]]::new()
        foreach ($entry in $entries) {
            $hash = Get-TextSha256 $entry.Content
            if ($hashCounts.ContainsKey($hash)) {
                $hashCounts[$hash] = $hashCounts[$hash] + 1
            }
            else {
                $hashCounts[$hash] = 1
                $hashSample[$hash] = $entry
            }
            $tagged.Add([pscustomobject]@{ Name = $entry.Name; Hash = $hash; Content = $entry.Content })
        }
        $pkgFiles[$key] = $tagged
    }

    $sharedIds = [System.Collections.Generic.Dictionary[string, int]]::new([System.StringComparer]::Ordinal)
    $sharedOrder = [System.Collections.Generic.List[string]]::new()
    foreach ($pkg in $allExternal) {
        $key = "$($pkg.name)@$($pkg.version)"
        foreach ($entry in $pkgFiles[$key]) {
            if ($hashCounts[$entry.Hash] -ge 2 -and -not $sharedIds.ContainsKey($entry.Hash)) {
                $sharedOrder.Add($entry.Hash)
                $sharedIds[$entry.Hash] = $sharedOrder.Count
            }
        }
    }

    foreach ($pkg in $allExternal) {
        $key = "$($pkg.name)@$($pkg.version)"
        [void]$sb.AppendLine($rule)
        [void]$sb.AppendLine("$($pkg.name) $($pkg.version)")
        [void]$sb.AppendLine("License: $($pkg.license)")
        if ($pkg.repository) {
            [void]$sb.AppendLine("Repository: $($pkg.repository)")
        }
        [void]$sb.AppendLine($rule)
        [void]$sb.AppendLine("")
        $entries = $pkgFiles[$key]
        if ($entries.Count -eq 0) {
            [void]$sb.AppendLine("Licensed under $($pkg.license).")
            [void]$sb.AppendLine("")
        }
        else {
            foreach ($entry in $entries) {
                if ($sharedIds.ContainsKey($entry.Hash)) {
                    $id = $sharedIds[$entry.Hash]
                    [void]$sb.AppendLine("--- $($entry.Name) --- (full verbatim text in Shared License #$id below)")
                }
                else {
                    [void]$sb.AppendLine("--- $($entry.Name) ---")
                    [void]$sb.AppendLine($entry.Content)
                }
                [void]$sb.AppendLine("")
            }
        }
    }

    if ($sharedOrder.Count -gt 0) {
        [void]$sb.AppendLine($rule)
        [void]$sb.AppendLine("Shared License Texts ($($sharedOrder.Count) deduplicated verbatim texts)")
        [void]$sb.AppendLine($rule)
        [void]$sb.AppendLine("")
        foreach ($hash in $sharedOrder) {
            $id = $sharedIds[$hash]
            $count = $hashCounts[$hash]
            $sample = $hashSample[$hash]
            [void]$sb.AppendLine($rule)
            [void]$sb.AppendLine("Shared License #$id ($($sample.Name), referenced by $count files)")
            [void]$sb.AppendLine($rule)
            [void]$sb.AppendLine("")
            [void]$sb.AppendLine($sample.Content)
            [void]$sb.AppendLine("")
        }
    }

    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($OutputPath, $sb.ToString(), $utf8NoBom)
}

$ReleaseVersion = Read-WorkspaceVersion
if (-not $Version) { $Version = $ReleaseVersion }
if ($Version -notmatch '^[0-9]+\.[0-9]+\.[0-9]+$') {
    throw "Version must be three ASCII-digit numbers like 0.43.0, got '$Version'."
}
if (-not $OutputDir) { $OutputDir = Join-Path $RepoRoot "dist" }
if (-not $PayloadDir) { $PayloadDir = Join-Path $RepoRoot "build\installer-payload" }
if (-not $EnginesDir) { $EnginesDir = Join-Path $RepoRoot "build\engines" }
$IsccPath = if (-not $StageOnly) { Resolve-Iscc $Iscc } else { "" }

if (-not (Test-Path $EnginesDir -PathType Container)) {
    throw "Engines directory not found at $EnginesDir. Pass -EnginesDir with the folder holding all $($RequiredNativeDlls.Count) native DLLs."
}
$EnginesDir = (Resolve-Path $EnginesDir).Path
$MissingDlls = @($RequiredNativeDlls | Where-Object { -not (Test-Path (Join-Path $EnginesDir $_) -PathType Leaf) })
if ($MissingDlls.Count -gt 0) {
    throw ("Missing $($MissingDlls.Count) required native DLL(s) in ${EnginesDir}:`n  - " + ($MissingDlls -join "`n  - "))
}
# An older one loads just as well, and then no live line has its word times.
$TdtDll = [IO.File]::ReadAllBytes((Join-Path $EnginesDir "tdt_cpu.dll"))
if (-not [Text.Encoding]::ASCII.GetString($TdtDll).Contains("tdt_decode_timed")) {
    throw "tdt_cpu.dll in $EnginesDir is too old: it doesn't export tdt_decode_timed. Build it with native\tdt\build.py."
}

$env:SKRYB_VERSION = if ($Version -ne $ReleaseVersion) { $Version } else { $null }
Push-Location $RepoRoot
try {
    $more = if ($Features) { @("--features", $Features) } else { @() }
    cargo build --release --locked -p skryb-host @more | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE." }
}
finally {
    Pop-Location
    $env:SKRYB_VERSION = $null
}
$Built = Join-Path (Get-TargetDir (Join-Path $RepoRoot "Cargo.toml")) "release"
if (-not $WindowDll) { $WindowDll = & (Join-Path $PSScriptRoot "build_ui.ps1") -DllOnly }

if (Test-Path $PayloadDir) { Remove-Item -Recurse -Force $PayloadDir }
$VersionStage = Join-Path $PayloadDir "version"
$WindowStage = Join-Path $VersionStage "Lib\site-packages\skryb\ui-bin"
$BinStage = Join-Path $PayloadDir "bin"
New-Item -ItemType Directory -Force -Path $VersionStage, $WindowStage, $BinStage | Out-Null
$PayloadDir = (Resolve-Path $PayloadDir).Path
$VersionStage = Join-Path $PayloadDir "version"

foreach ($file in @("skryb_host.dll", "skryb-check.exe")) {
    Copy-Item (Join-Path $Built $file) $VersionStage
}
foreach ($dll in $RequiredNativeDlls) {
    Copy-Item (Join-Path $EnginesDir $dll) $VersionStage
}
Copy-Item $WindowDll (Join-Path $WindowStage "skryb_ui.dll")
python (Join-Path $RepoRoot "native\host\build.py") (Join-Path $VersionStage "programs") | Out-Host
if ($LASTEXITCODE -ne 0) { throw "Skryb.exe couldn't be built: Python ended with $LASTEXITCODE." }
Copy-Item (Join-Path $RepoRoot "LICENSE.txt") $VersionStage
Copy-Item (Join-Path $RepoRoot "NOTICE") (Join-Path $VersionStage "NOTICE.txt")
New-ThirdPartyNotices (Join-Path $VersionStage "THIRD-PARTY-NOTICES.txt") $Version
[IO.File]::WriteAllText((Join-Path $BinStage "skryb.cmd"), "@echo off`r`n`"%~dp0..\python\skryb-cli.exe`" %*`r`n")

# Nothing that can't start leaves this script: the same question that setup asks, and then a command.
$trial = Join-Path ([IO.Path]::GetTempPath()) "skryb-trial-$PID"
try {
    Copy-Item -Recurse $VersionStage (Join-Path $trial $Version)
    Copy-Item -Recurse $BinStage (Join-Path $trial "bin")
    foreach ($step in @("check", "take-over")) {
        $asked = Start-Process (Join-Path $trial "$Version\skryb-check.exe") $step -Wait -PassThru -WindowStyle Hidden
        if ($asked.ExitCode -ne 0) { throw "The staged version fails setup's '$step' with $($asked.ExitCode)." }
    }
    $help = (& (Join-Path $trial "bin\skryb.cmd") --help) -join "`n"
    if ($LASTEXITCODE -ne 0 -or $help -notmatch "transcribe") { throw "The staged 'skryb' command doesn't answer: $help" }
}
finally {
    if (Test-Path $trial) { Remove-Item -Recurse -Force $trial }
}

# Disk space needed: 4 KiB blocks + 10% headroom, rounded up to MB.
$block = 4096L
$blocks = 0L
foreach ($file in Get-ChildItem -Recurse -File $PayloadDir) {
    $blocks += [long][Math]::Ceiling($file.Length / [double]$block)
}
$neededMB = [Math]::Max(1, [int][Math]::Ceiling(($blocks * $block * 1.1) / 1000000.0))

if ($StageOnly) {
    Write-Output $PayloadDir
    Write-Output "NeededMB=$neededMB"
    exit 0
}

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$OutputDir = (Resolve-Path $OutputDir).Path
$BaseName = "Skryb-Setup-$Version"
$IssPath = Join-Path $RepoRoot "installer\Skryb.iss"
$defines = @("/DAppVersion=$Version", "/DPayloadDir=$PayloadDir", "/DNeededMB=$neededMB")
if ($Fast) { $defines += @("/DCompression=lzma2/fast", "/DSolidCompression=no") }

& $IsccPath @defines "/O$OutputDir" "/F$BaseName" $IssPath | Out-Host
if ($LASTEXITCODE -ne 0) { throw "ISCC failed with exit code $LASTEXITCODE." }

$InstallerPath = Join-Path $OutputDir "$BaseName.exe"
if (-not (Test-Path $InstallerPath)) { throw "Installer was not created at $InstallerPath." }

# What the installed app reads to find this release (crates\update\src\release.rs).
$Hash = (Get-FileHash -Algorithm SHA256 $InstallerPath).Hash.ToLowerInvariant()
$Size = (Get-Item $InstallerPath).Length
$Manifest = [ordered]@{
    tag_name = "v$Version"
    assets   = @(
        [ordered]@{
            name                 = "$BaseName.exe"
            size                 = $Size
            digest               = "sha256:$Hash"
            browser_download_url = "$Releases/download/v$Version/$BaseName.exe"
        }
    )
}
$ManifestPath = Join-Path $OutputDir "latest.json"
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[System.IO.File]::WriteAllText($ManifestPath, ($Manifest | ConvertTo-Json -Depth 4) + "`n", $Utf8NoBom)

Write-Output $InstallerPath
Write-Output $ManifestPath
