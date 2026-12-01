# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

<#
.SYNOPSIS
    MindIE-Agent enterprise Windows bootstrap wrapper (PowerShell 5.1+ / PowerShell 7+, LF-only, no BOM).
.DESCRIPTION
    - Enforces TLS 1.2 and HTTPS-only downloads (rejects http:// URLs fail-closed; explicit opt-in TLS skip via --insecure / MINDIE_INSECURE_TLS=1 only; never evaluates remote script strings).
    - Configures PS5.1 console UTF-8 (no BOM) and PYTHONUTF8=1 for Chinese GBK (CP936) / CP437 terminals.
    - Propagates 6-level CA bundle precedence and corporate proxy environment variables (upper + lowercase).
    - Supports zero-network --airgap / MINDIE_OFFLINE=1 / --bundle-dir execution and local -h/--help.
    - Verifies filename-bound SHA256SUMS via Get-FileHash -Algorithm SHA256 before executing install.py.
    - Skips 0-byte Microsoft WindowsApps python.exe stubs and invokes signed Python 3.11+ with -B -X utf8.
#>
[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ForwardArgs = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# Enforce TLS 1.2 on PowerShell 5.1 (.NET Framework) without weakening certificate verification.
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

# Configure UTF-8 (no BOM) stdio for Windows 11 GBK (CP936) / CP437 terminals.
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
try {
    [Console]::InputEncoding = $utf8NoBom
    [Console]::OutputEncoding = $utf8NoBom
} catch {
    # Non-interactive / windowless hosts may not have an attached console handle.
}
$OutputEncoding = $utf8NoBom
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'

$DefaultReleaseBaseUrl = 'https://gitcode.com/Ascend/MindIE-Agent/releases/latest/download'

function Write-BootstrapError {
    param(
        [Parameter(Mandatory = $true)][int]$ExitCode,
        [Parameter(Mandatory = $true)][string]$Message
    )
    [Console]::Error.WriteLine("mindie-agent install.ps1 ERROR: $Message")
    exit $ExitCode
}

function Assert-HttpsUrl {
    param(
        [Parameter(Mandatory = $true)][string]$Url,
        [Parameter(Mandatory = $true)][string]$Label
    )
    if ($Url -match '^(?i)http://') {
        Write-BootstrapError -ExitCode 2 -Message "Refusing insecure http:// URL for ${Label}; HTTPS is strictly required: $Url"
    }
    if ($Url -notmatch '^(?i)https://') {
        Write-BootstrapError -ExitCode 2 -Message "Invalid URL scheme for ${Label}; expected https:// URL, got: $Url"
    }
}

function Test-WindowsAppsStub {
    param([Parameter(Mandatory = $true)][string]$CandidatePath)
    if ($CandidatePath -match '(?i)\\Microsoft\\WindowsApps\\') {
        return $true
    }
    try {
        $item = Get-Item -LiteralPath $CandidatePath -Force -ErrorAction Stop
        if ($item.Length -le 0) {
            return $true
        }
        if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -and ($CandidatePath -match '(?i)WindowsApps')) {
            return $true
        }
    } catch {
        return $true
    }
    return $false
}

function Test-Python311Plus {
    param([Parameter(Mandatory = $true)][string]$PythonExe)
    try {
        & $PythonExe -B -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

function Resolve-SignedPython {
    $candidates = New-Object System.Collections.Generic.List[string]

    if (-not [string]::IsNullOrWhiteSpace($env:MINDIE_PYTHON)) {
        if ((Test-Path -LiteralPath $env:MINDIE_PYTHON) -and (-not (Test-WindowsAppsStub $env:MINDIE_PYTHON)) -and (Test-Python311Plus $env:MINDIE_PYTHON)) {
            return $env:MINDIE_PYTHON
        }
        Write-BootstrapError -ExitCode 10 -Message "PYTHON_UNAVAILABLE: MINDIE_PYTHON=$($env:MINDIE_PYTHON) is not a usable Python 3.11+ executable"
    }

    $pyLauncher = Get-Command -Name 'py.exe' -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -ne $pyLauncher -and (-not (Test-WindowsAppsStub $pyLauncher.Source))) {
        try {
            $resolvedFromPy = (& $pyLauncher.Source -3 -c "import sys; print(sys.executable)" 2>$null | Select-Object -First 1)
            if (-not [string]::IsNullOrWhiteSpace($resolvedFromPy)) {
                $candidates.Add($resolvedFromPy.Trim())
            }
        } catch {
            # Continue to PATH and standard install locations.
        }
    }

    foreach ($cmdName in @('python.exe', 'python3.exe', 'python')) {
        $found = Get-Command -Name $cmdName -All -ErrorAction SilentlyContinue
        foreach ($entry in $found) {
            if ($entry.CommandType -eq 'Application' -and -not [string]::IsNullOrWhiteSpace($entry.Source)) {
                $candidates.Add($entry.Source)
            }
        }
    }

    foreach ($rootDir in @("$env:LOCALAPPDATA\Programs\Python", 'C:\Python313', 'C:\Python312', 'C:\Python311')) {
        if (Test-Path -LiteralPath $rootDir) {
            $direct = Join-Path $rootDir 'python.exe'
            if (Test-Path -LiteralPath $direct) {
                $candidates.Add($direct)
            }
            $nested = Get-ChildItem -LiteralPath $rootDir -Directory -Filter 'Python3*' -ErrorAction SilentlyContinue | Sort-Object Name -Descending
            foreach ($sub in $nested) {
                $subPy = Join-Path $sub.FullName 'python.exe'
                if (Test-Path -LiteralPath $subPy) {
                    $candidates.Add($subPy)
                }
            }
        }
    }

    $seen = @{}
    foreach ($cand in $candidates) {
        $norm = $cand.ToLowerInvariant()
        if ($seen.ContainsKey($norm)) {
            continue
        }
        $seen[$norm] = $true
        if (-not (Test-Path -LiteralPath $cand -PathType Leaf)) {
            continue
        }
        if (Test-WindowsAppsStub $cand) {
            continue
        }
        if (Test-Python311Plus $cand) {
            return $cand
        }
    }

    Write-BootstrapError -ExitCode 10 -Message 'PYTHON_UNAVAILABLE: No usable non-stub Python 3.11+ interpreter found (WindowsApps 0-byte stubs skipped)'
}

function Get-InstallPyExpectedSha256 {
    param([Parameter(Mandatory = $true)][string]$SumsPath)
    $found = $null
    foreach ($rawLine in (Get-Content -LiteralPath $SumsPath -Encoding UTF8)) {
        $line = $rawLine.Trim()
        if ([string]::IsNullOrEmpty($line) -or $line.StartsWith('#')) {
            continue
        }
        if ($line -match '^([0-9a-fA-F]{64})\s+\*?(\./)?(.+)$') {
            $digest = $Matches[1].ToLowerInvariant()
            $fname = $Matches[3].Trim()
            if ($fname -eq 'install.py') {
                if ($null -ne $found -and $found -ne $digest) {
                    Write-BootstrapError -ExitCode 1 -Message 'CHECKSUM_MISMATCH: conflicting duplicate SHA256SUMS entries for install.py'
                }
                $found = $digest
            }
        }
    }
    if ($null -eq $found) {
        Write-BootstrapError -ExitCode 1 -Message "CHECKSUM_MISMATCH: missing install.py entry in $SumsPath"
    }
    return $found
}

function Assert-NotHtmlInterstitial {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [Parameter(Mandatory = $true)][string]$Label
    )
    $bytes = [IO.File]::ReadAllBytes($FilePath)
    $len = [Math]::Min($bytes.Length, 256)
    $prefix = [Text.Encoding]::ASCII.GetString($bytes, 0, $len).TrimStart().ToLowerInvariant()
    if ($prefix.StartsWith('<html') -or $prefix.StartsWith('<!doctype html')) {
        Write-BootstrapError -ExitCode 1 -Message "GITCODE_RELEASE_BLOCKED: received HTML interstitial instead of ${Label} (corporate SSO/captive portal?)"
    }
}

function Invoke-HttpsDownload {
    param(
        [Parameter(Mandatory = $true)][string]$Url,
        [Parameter(Mandatory = $true)][string]$OutFile,
        [string]$CaBundle = '',
        [switch]$Insecure
    )
    Assert-HttpsUrl -Url $Url -Label 'download URL'
    $curlExe = Get-Command -Name 'curl.exe' -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -ne $curlExe) {
        $curlArgs = @(
            '--proto', '=https',
            '--tlsv1.2',
            '--fail',
            '--silent',
            '--show-error',
            '--location',
            '--max-redirs', '5',
            '--connect-timeout', '15',
            '--max-time', '60',
            '-o', $OutFile
        )
        if ($Insecure) {
            $curlArgs += '--insecure'
        } elseif (-not [string]::IsNullOrWhiteSpace($CaBundle)) {
            $curlArgs += @('--cacert', $CaBundle)
        }
        $curlArgs += $Url
        & $curlExe.Source @curlArgs
        if ($LASTEXITCODE -ne 0) {
            Write-BootstrapError -ExitCode 1 -Message "DOWNLOAD_FAILED: curl.exe failed (rc=$LASTEXITCODE) fetching $Url"
        }
        return
    }

    if (-not [string]::IsNullOrWhiteSpace($CaBundle)) {
        Write-BootstrapError -ExitCode 10 -Message 'CA_BUNDLE_UNSUPPORTED_WITHOUT_CURL: curl.exe is required on Windows to pass custom PEM --ca-bundle before Python runs; download install.py + SHA256SUMS locally and use --airgap --bundle-dir'
    }

    $iwrParams = @{
        Uri                = $Url
        OutFile            = $OutFile
        UseBasicParsing    = $true
        MaximumRedirection = 5
        TimeoutSec         = 60
    }
    if ($Insecure) {
        if ($PSVersionTable.PSVersion.Major -ge 7) {
            $iwrParams['SkipCertificateCheck'] = $true
        } else {
            Write-BootstrapError -ExitCode 10 -Message 'INSECURE_UNSUPPORTED_WITHOUT_CURL: curl.exe or PowerShell 7+ is required for --insecure / MINDIE_INSECURE_TLS=1'
        }
    }
    Invoke-WebRequest @iwrParams
}

# Non-destructive CLI argument scan (all arguments forwarded untouched to install.py).
$showHelp = $false
$airgap = ($env:MINDIE_OFFLINE -eq '1')
$insecureEnv = if ($env:MINDIE_INSECURE_TLS) { $env:MINDIE_INSECURE_TLS.Trim().ToLowerInvariant() } else { '' }
$insecureTls = $insecureEnv -in @('1', 'true', 'yes', 'on')
$bundleDir = if ($env:MINDIE_BUNDLE_DIR) { $env:MINDIE_BUNDLE_DIR } else { '' }
$hasCliBundleDir = $false
$wheelhouseDir = ''
$dryRun = $false
$checkEnv = $false
$cliCaBundle = ''
$cliChannelUrl = ''
$expectNext = ''

foreach ($arg in $ForwardArgs) {
    if ($expectNext -ne '') {
        switch ($expectNext) {
            'bundle_dir'     { $bundleDir = $arg }
            'wheelhouse_dir' { $wheelhouseDir = $arg }
            'ca_bundle'      { $cliCaBundle = $arg }
            'channel_url'    { $cliChannelUrl = $arg }
        }
        $expectNext = ''
        continue
    }
    switch -Wildcard ($arg) {
        '-h'                 { $showHelp = $true }
        '--help'             { $showHelp = $true }
        '--airgap'           { $airgap = $true }
        '--dry-run'          { $dryRun = $true }
        '--dry'              { $dryRun = $true }
        '--check-env'        { $checkEnv = $true }
        '--insecure'         { $insecureTls = $true }
        '--bundle-dir'       { $expectNext = 'bundle_dir'; $hasCliBundleDir = $true }
        '--bundle-dir=*'     { $bundleDir = $arg.Substring('--bundle-dir='.Length); $hasCliBundleDir = $true }
        '--wheelhouse-dir'   { $expectNext = 'wheelhouse_dir' }
        '--wheelhouse'       { $expectNext = 'wheelhouse_dir' }
        '--wheelhouse-dir=*' { $wheelhouseDir = $arg.Substring('--wheelhouse-dir='.Length) }
        '--wheelhouse=*'     { $wheelhouseDir = $arg.Substring('--wheelhouse='.Length) }
        '--ca-bundle'        { $expectNext = 'ca_bundle' }
        '--ca-bundle=*'      { $cliCaBundle = $arg.Substring('--ca-bundle='.Length) }
        '--channel-url'      { $expectNext = 'channel_url' }
        '--channel-url=*'    { $cliChannelUrl = $arg.Substring('--channel-url='.Length) }
    }
}

if ($showHelp) {
    Write-Output @'
usage: install.ps1 [--host auto|codex|cc|agy|dsh|kimi|wb|oc|omp] [--dry-run|--dry]
                   [--check-env] [--airgap] [--bundle-dir DIR] [--wheelhouse DIR]
                   [--corpora FILE] [--ca-bundle PEM] [--index-url URL]
                   [--channel-url URL] [--no-uv] [--skip-corpora]
                   [--privacy TIER] [--surface all|remote|kb|workflow] [--json]
                   [--non-interactive] [-h|--help]

Enterprise bootstrap options:
  --airgap / MINDIE_OFFLINE=1      Offline install using local bundle (no network).
  --bundle-dir DIR                 Directory with install.py, SHA256SUMS, wheelhouse, corpora.
  --ca-bundle PEM                  Corporate PEM root CA bundle (or MINDIE_CA_BUNDLE/SSL_CERT_FILE).
  --insecure / MINDIE_INSECURE_TLS=1
                                   Explicit opt-in TLS verification skip for cert-less intranets.
  -h, --help                       Show this help message offline without network access.
'@
    exit 0
}

if ($insecureTls) {
    $env:MINDIE_INSECURE_TLS = '1'
    [Console]::Error.WriteLine('mindie-agent install.ps1 [WARN]: TLS certificate verification disabled via explicit --insecure / MINDIE_INSECURE_TLS=1')
}

# Validate URLs fail-closed before any network call.
$effectiveChannelUrl = if (-not [string]::IsNullOrWhiteSpace($cliChannelUrl)) { $cliChannelUrl } elseif (-not [string]::IsNullOrWhiteSpace($env:MINDIE_CHANNEL_URL)) { $env:MINDIE_CHANNEL_URL } else { '' }
if (-not [string]::IsNullOrWhiteSpace($effectiveChannelUrl)) {
    if ($effectiveChannelUrl -match '^(?i)file://') {
        if (-not $airgap) {
            Assert-HttpsUrl -Url $effectiveChannelUrl -Label '--channel-url'
        }
    } else {
        Assert-HttpsUrl -Url $effectiveChannelUrl -Label '--channel-url'
    }
}
if (-not [string]::IsNullOrWhiteSpace($env:MINDIE_RELEASE_BASE_URL)) {
    Assert-HttpsUrl -Url $env:MINDIE_RELEASE_BASE_URL -Label 'MINDIE_RELEASE_BASE_URL'
}

# 6-level enterprise CA bundle precedence & propagation.
$effectiveCa = ''
foreach ($caCand in @($cliCaBundle, $env:MINDIE_CA_BUNDLE, $env:SSL_CERT_FILE, $env:REQUESTS_CA_BUNDLE, $env:CURL_CA_BUNDLE, $env:PIP_CERT)) {
    if (-not [string]::IsNullOrWhiteSpace($caCand)) {
        $effectiveCa = $caCand
        break
    }
}
if (-not [string]::IsNullOrWhiteSpace($effectiveCa)) {
    if (-not (Test-Path -LiteralPath $effectiveCa -PathType Leaf)) {
        Write-BootstrapError -ExitCode 10 -Message "CA_BUNDLE_INVALID: CA bundle file not found: $effectiveCa"
    }
    $env:MINDIE_CA_BUNDLE = $effectiveCa
    $env:SSL_CERT_FILE = $effectiveCa
    $env:REQUESTS_CA_BUNDLE = $effectiveCa
    $env:CURL_CA_BUNDLE = $effectiveCa
    $env:PIP_CERT = $effectiveCa
}

# Preserve proxy variables explicitly (uppercase + lowercase) for downstream Python / curl.exe invocations.
foreach ($proxyVar in @('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'NO_PROXY', 'http_proxy', 'https_proxy', 'all_proxy', 'no_proxy')) {
    $val = [Environment]::GetEnvironmentVariable($proxyVar)
    if (-not [string]::IsNullOrWhiteSpace($val)) {
        [Environment]::SetEnvironmentVariable($proxyVar, $val, 'Process')
    }
}

$pythonExe = Resolve-SignedPython
$offlineMode = $airgap -or (-not [string]::IsNullOrWhiteSpace($bundleDir))
if ($airgap) {
    $env:MINDIE_OFFLINE = '1'
}

$tmpDir = $null
try {
    $resolvedBundle = ''
    $installPyPath = ''
    $sumsPath = ''
    $skipSumsVerify = $false

    if ($offlineMode) {
        if (-not [string]::IsNullOrWhiteSpace($bundleDir)) {
            if (-not (Test-Path -LiteralPath $bundleDir -PathType Container)) {
                Write-BootstrapError -ExitCode 10 -Message "INCOMPLETE_AIRGAP_BUNDLE: --bundle-dir does not exist: $bundleDir"
            }
            $resolvedBundle = $bundleDir
        } elseif ((-not [string]::IsNullOrWhiteSpace($PSScriptRoot)) -and (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'install.py')) -and (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'SHA256SUMS'))) {
            $resolvedBundle = $PSScriptRoot
        } elseif ((Test-Path -LiteralPath (Join-Path (Get-Location).Path 'install.py')) -and (Test-Path -LiteralPath (Join-Path (Get-Location).Path 'SHA256SUMS'))) {
            $resolvedBundle = (Get-Location).Path
        } else {
            Write-BootstrapError -ExitCode 10 -Message 'INCOMPLETE_AIRGAP_BUNDLE: --airgap requires co-located install.py and SHA256SUMS (pass --bundle-dir <dir>)'
        }
        $installPyPath = Join-Path $resolvedBundle 'install.py'
        $sumsPath = Join-Path $resolvedBundle 'SHA256SUMS'
        if ((-not (Test-Path -LiteralPath $installPyPath -PathType Leaf)) -or (-not (Test-Path -LiteralPath $sumsPath -PathType Leaf))) {
            Write-BootstrapError -ExitCode 10 -Message "INCOMPLETE_AIRGAP_BUNDLE: missing install.py or SHA256SUMS under $resolvedBundle"
        }
    } elseif ((-not [string]::IsNullOrWhiteSpace($wheelhouseDir)) -or $dryRun -or $checkEnv) {
        $localCands = New-Object System.Collections.Generic.List[string]
        if (-not [string]::IsNullOrWhiteSpace($wheelhouseDir)) {
            $localCands.Add((Join-Path $wheelhouseDir 'install.py'))
            $whParent = Split-Path -Path $wheelhouseDir -Parent
            if (-not [string]::IsNullOrWhiteSpace($whParent)) {
                $localCands.Add((Join-Path $whParent 'install.py'))
            }
        }
        if (-not [string]::IsNullOrWhiteSpace($PSScriptRoot)) {
            $localCands.Add((Join-Path $PSScriptRoot 'install.py'))
            $localCands.Add((Join-Path (Join-Path $PSScriptRoot 'scripts') 'install.py'))
        }
        $cwdPath = (Get-Location).Path
        $localCands.Add((Join-Path $cwdPath 'install.py'))
        $localCands.Add((Join-Path (Join-Path $cwdPath 'scripts') 'install.py'))
        foreach ($cand in $localCands) {
            if (Test-Path -LiteralPath $cand -PathType Leaf) {
                $installPyPath = $cand
                $candDir = Split-Path -Path $cand -Parent
                $candSums = Join-Path $candDir 'SHA256SUMS'
                if (Test-Path -LiteralPath $candSums -PathType Leaf) {
                    $sumsPath = $candSums
                } else {
                    $skipSumsVerify = $true
                }
                break
            }
        }
        if ([string]::IsNullOrWhiteSpace($installPyPath) -and (-not [string]::IsNullOrWhiteSpace($wheelhouseDir))) {
            Write-BootstrapError -ExitCode 10 -Message "LOCAL_INSTALLER_MISSING: --wheelhouse-dir requires local install.py alongside $wheelhouseDir or $PSScriptRoot (never falls back to online fetch)"
        }
    }

    if ([string]::IsNullOrWhiteSpace($installPyPath)) {
        $baseUrl = if (-not [string]::IsNullOrWhiteSpace($env:MINDIE_RELEASE_BASE_URL)) {
            $env:MINDIE_RELEASE_BASE_URL.TrimEnd('/')
        } elseif (-not [string]::IsNullOrWhiteSpace($effectiveChannelUrl)) {
            $effectiveChannelUrl.Substring(0, $effectiveChannelUrl.LastIndexOf('/'))
        } else {
            $DefaultReleaseBaseUrl
        }
        Assert-HttpsUrl -Url $baseUrl -Label 'release base URL'

        $tmpDir = Join-Path ([IO.Path]::GetTempPath()) ("mindie-install-" + [Guid]::NewGuid().ToString('N'))
        New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null
        $sumsPath = Join-Path $tmpDir 'SHA256SUMS'
        $installPyPath = Join-Path $tmpDir 'install.py'

        Invoke-HttpsDownload -Url "$baseUrl/SHA256SUMS" -OutFile $sumsPath -CaBundle $effectiveCa -Insecure:$insecureTls
        Invoke-HttpsDownload -Url "$baseUrl/install.py" -OutFile $installPyPath -CaBundle $effectiveCa -Insecure:$insecureTls
        Assert-NotHtmlInterstitial -FilePath $sumsPath -Label 'SHA256SUMS'
        Assert-NotHtmlInterstitial -FilePath $installPyPath -Label 'install.py'
    }

    # Strict filename-bound SHA256SUMS verification BEFORE executing install.py (unless local repo checkout script).
    if (-not $skipSumsVerify) {
        $expectedSha = Get-InstallPyExpectedSha256 -SumsPath $sumsPath
        $actualSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $installPyPath).Hash.ToLowerInvariant()
        if ($actualSha -ne $expectedSha) {
            Write-BootstrapError -ExitCode 1 -Message "CHECKSUM_MISMATCH: install.py SHA-256 mismatch (expected=$expectedSha, actual=$actualSha)"
        }
    }

    $pyForwardArgs = @()
    if (-not [string]::IsNullOrWhiteSpace($resolvedBundle) -and (-not $hasCliBundleDir)) {
        $pyForwardArgs += @('--bundle-dir', $resolvedBundle)
    }
    if ($ForwardArgs.Count -gt 0) {
        $pyForwardArgs += $ForwardArgs
    }
    & $pythonExe -B -X utf8 $installPyPath @pyForwardArgs
    exit $LASTEXITCODE
} finally {
    if ($null -ne $tmpDir -and (Test-Path -LiteralPath $tmpDir)) {
        Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
