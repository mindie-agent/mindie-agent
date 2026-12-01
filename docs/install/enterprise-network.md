# Enterprise Network Installation & Troubleshooting (`v0.2.0`)

MindIE-Agent enforces strict enterprise network hygiene across `install.sh`, `install.ps1`, `scripts/install.py`, and `mindie_agent.core.net`:

- **Zero TLS verification bypasses**: Never sets `CERT_NONE`, `verify=False`, `--insecure`, `curl -k`, `-SkipCertificateCheck`, or `http.sslVerify=false`, and never forces `http.sslBackend=schannel`.
- **HTTPS-only transport**: Rejects plaintext `http://` URLs (except explicit loopback targets) and blocks HTTPS-to-HTTP downgrade redirects.
- **Credential protection**: Strips `Authorization` and `Proxy-Authorization` headers on cross-origin redirects; diagnostic errors (`mindie-enterprise-net-error/1`) record only environment variable names (`detected_env`), never values, and strictly set `reportable: false`.
- **Single-source GitCode releases**: Default channel points to `https://gitcode.com/Ascend/MindIE-Agent/releases/latest/download/release-channel.json`.

See [Installation, Atomic Updates & 8-Host Integrations](../install-and-update.md) for general runtime layout and 8-host registration details.

## Topology Decision Tree

Start with a zero-write environment probe before modifying any host files:

```bash
# Before installation (0 disk writes, <10s)
python3 scripts/install.py --check-env --json

# After installation (0 disk writes, <=10s enterprise network probe)
mindie-agent doctor --network --json
```

Choose the installation profile matching your corporate network topology:

| Observed Symptom / Error Code | Network Topology | Recommended Profile |
| --- | --- | --- |
| `CORP_CA_UNTRUSTED` / `CA_BUNDLE_INVALID` | Corporate HTTPS proxy performing TLS inspection with an internal Root CA | [Profile A: Proxy MITM CA](#profile-a-proxy-mitm-ca) |
| `PROXY_AUTH_REQUIRED` (HTTP `407`) | Corporate proxy requiring NTLM/Kerberos/Basic authentication | [Profile B: Auth Proxy](#profile-b-auth-proxy) |
| `PYPI_INDEX_BLOCKED` | Outbound PyPI blocked; internal Artifactory / Nexus / devpi mirror available | [Profile C: Internal Mirror](#profile-c-internal-mirror) |
| `INCOMPLETE_AIRGAP_BUNDLE` / `GITCODE_RELEASE_BLOCKED` / `DNS_OR_FIREWALL_BLOCKED` | No direct GitCode/PyPI access, SSO captive portal, or air-gapped enclave | [Profile D: Airgap](#profile-d-airgap) |
| `UV_DOWNLOAD_BLOCKED` | `uv` binary or `python-build-standalone` blocked by firewall/AppLocker | [uv Blocked](#uv-blocked) |
| `LONG_PATH_EXCEEDED` | Windows `MAX_PATH=260` limit with `LongPathsEnabled=0` | [Windows Long Paths](#windows-long-paths) |
| `CHECKSUM_MISMATCH` | Downloaded or staged file failed filename-bound SHA-256 verification | [Checksum Verification](#checksum-verification) |

### Supported Proxy & Bypass Variables

`core.net.resolve_proxies_for_url()` honors standard `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, and `NO_PROXY` (case-insensitive) with full domain-suffix, wildcard (`*`), and CIDR (`192.0.2.0/24`, `198.51.100.0/24`) matching. Loopback hosts (`localhost`, `127.0.0.0/8`, `::1`) unconditionally bypass proxies. Only `http://` and `https://` proxy schemes are supported by stdlib transport; for SOCKS proxies, use a local HTTP proxy forwarder or [Profile D: Airgap](#profile-d-airgap).

## Profile A: Proxy MITM CA

Use Profile A when your corporate gateway terminates TLS with an IT-managed Root CA certificate (`CORP_CA_UNTRUSTED`, `CERTIFICATE_VERIFY_FAILED`, `UnknownIssuer`, or `CRYPT_E_NO_REVOCATION_CHECK`).

### 6-Level CA Bundle Precedence

MindIE-Agent resolves PEM Root CA bundles in strict priority order (failing fast with `CA_BUNDLE_INVALID` / exit `10` if an explicit file is missing, unreadable, or lacks a `-----BEGIN CERTIFICATE-----` block):

1. `--ca-bundle <path-to-pem>` (CLI flag — highest priority)
2. `MINDIE_CA_BUNDLE`
3. `SSL_CERT_FILE`
4. `REQUESTS_CA_BUNDLE`
5. `CURL_CA_BUNDLE`
6. `PIP_CERT`
7. OS system trust store (default when none of the above are set)

### POSIX (Linux / macOS / WSL2)

```bash
# 1. Verify your corporate Root CA PEM directly with curl
curl --proto '=https' --tlsv1.2 --cacert ~/.mindie/corp-ca.pem -I \
  https://gitcode.com/Ascend/MindIE-Agent/releases/latest/download/release-channel.json

# 2. Install using --ca-bundle (propagated to curl, Python urllib, pip, uv, and git)
export HTTPS_PROXY="http://proxy.corp.example:8080"
export NO_PROXY="localhost,127.0.0.1,::1,.corp.example,192.0.2.0/24"
sh install.sh --host auto --ca-bundle ~/.mindie/corp-ca.pem
```

### Windows (PowerShell 5.1 / 7+)

```powershell
# Ensure curl.exe is available on Windows when passing a custom PEM --ca-bundle
$env:HTTPS_PROXY = "http://proxy.corp.example:8080"
$env:NO_PROXY = "localhost,127.0.0.1,::1,.corp.example,192.0.2.0/24"
$env:MINDIE_CA_BUNDLE = "C:\certs\corp-ca.pem"
.\install.ps1 --host auto --ca-bundle C:\certs\corp-ca.pem
```

> **Git transport note**: `core.net.git_transport_environment()` forwards resolved CA bundles via `GIT_SSL_CAINFO` and preserves safe `http.proxy` / `http.sslcainfo` / `http.schannelcheckrevoke` keys without ever disabling `http.sslVerify` or forcing `http.sslBackend=schannel`.

## Profile B: Auth Proxy

Use Profile B when the corporate proxy rejects requests with `HTTP 407 Proxy Authentication Required` (`PROXY_AUTH_REQUIRED`).

**Security rule**: Never paste proxy usernames, passwords, or NTLM tokens into AI chat prompts or persisted configuration files.

### Recommended Pattern: Local Proxy Forwarder (Px / CNTLM)

Run an IT-approved local loopback proxy forwarder (such as `Px` on Windows/macOS using OS SSPI/Kerberos or `CNTLM` on Linux) that handles NTLM/Negotiate authentication outside MindIE-Agent and exposes an unauthenticated loopback HTTP proxy:

```bash
# Point MindIE-Agent only at the local forwarder (no credentials in URLs or logs)
export HTTP_PROXY="http://127.0.0.1:3128"
export HTTPS_PROXY="http://127.0.0.1:3128"
export NO_PROXY="localhost,127.0.0.1,::1"

sh install.sh --host auto --ca-bundle ~/.mindie/corp-ca.pem
```

If an authenticated proxy blocks CLI clients entirely or requires interactive browser SSO, download the release artifacts in an authenticated browser session and switch to [Profile D: Airgap](#profile-d-airgap).

## Profile C: Internal Mirror

Use Profile C when public PyPI is unreachable or returns an HTML portal (`PYPI_INDEX_BLOCKED`), but your organization hosts an internal PyPI mirror and/or internal GitCode release mirror.

### Required Core Wheels

MindIE-Agent strictly depends on only **two** core runtime packages (never `torch` or `torch_npu`):

- `PyYAML>=6.0,<7`
- `packaging>=24.0`

### Installing Against an Internal Mirror

```bash
# Use internal PyPI index + internal release channel mirror over HTTPS
python3 scripts/install.py \
  --host auto \
  --channel-url https://mirror.corp.example/mindie-agent/release-channel.json \
  --index-url https://pypi.corp.example/simple \
  --ca-bundle ~/.mindie/corp-ca.pem
```

You may also configure `PIP_INDEX_URL`, `UV_DEFAULT_INDEX`, or `UV_INDEX_URL` in your shell environment; `install.py` and `mindie-agent doctor --network` detect these variables automatically (logging names only).

## Profile D: Airgap

Use Profile D for air-gapped networks, strict egress firewalls (`DNS_OR_FIREWALL_BLOCKED`), or SSO/captive-portal interception on GitCode releases (`GITCODE_RELEASE_BLOCKED`).

### Required 5-File Offline Release Drop

Transfer the following files from a connected workstation or authenticated browser session into a single local bundle directory (for example, `/opt/mindie-airgap/` or `C:\mindie-airgap\`):

1. `install.py` — standalone zero-dependency PEP 723 installer
2. `SHA256SUMS` — filename-bound SHA-256 manifest covering every release artifact
3. `release-channel.json` — `<30`-line `mindie-release-channel/1` metadata
4. `mindie-agent-<version>-wheelhouse.tar.gz` — offline wheelhouse containing `mindie-agent`, `PyYAML`, `packaging`, and `requirements.txt`
5. `mindie-corpora-<version>.tar.gz` — Ascend domain knowledge corpus archive (optional only if passing `--skip-corpora`)

### Zero-Network Installation

Setting `--airgap` or `MINDIE_OFFLINE=1` enforces **strictly 0 outbound network requests** (any attempted outbound request fails fast with `INCOMPLETE_AIRGAP_BUNDLE` / exit `10`).

```bash
# POSIX (zero-network install from staged bundle directory)
python3 /opt/mindie-airgap/install.py \
  --airgap \
  --bundle-dir /opt/mindie-airgap \
  --host auto \
  --privacy local-only \
  --no-uv
```

```powershell
# Windows PowerShell (zero-network install from staged bundle directory)
python C:\mindie-airgap\install.py --airgap --bundle-dir C:\mindie-airgap --host auto --privacy local-only --no-uv
```

If you prefer to use `install.sh` or `install.ps1`, transfer the corresponding wrapper alongside the release files.

If deploying on a machine where corpora will be synced separately later, add `--skip-corpora` (or pass `--corpora /opt/mindie-airgap/mindie-corpora-<version>.tar.gz` explicitly).

## uv Blocked

Use `--no-uv` when endpoint security policy (AppLocker, WDAC, SELinux, or firewall rules) blocks `uv` execution or `python-build-standalone` downloads (`UV_DOWNLOAD_BLOCKED`).

MindIE-Agent never silently falls back between package managers; pass `--no-uv` explicitly to create the isolated slot `.venv` using your local signed Python 3.11+ `venv` and `pip`:

```bash
# Online or internal mirror without uv
python3 scripts/install.py --host auto --no-uv --index-url https://pypi.corp.example/simple

# Air-gap offline wheelhouse without uv
python3 scripts/install.py --host auto --airgap --bundle-dir /opt/mindie-airgap --no-uv
```

Verify your signed Python 3.11+ interpreter beforehand if needed (`MINDIE_PYTHON=/usr/bin/python3.11`). On Windows, `install.ps1` and `install.py` automatically skip 0-byte Microsoft `WindowsApps` Python stubs.

## Windows Long Paths

Windows enforces a `260`-character `MAX_PATH` limit unless `LongPathsEnabled` is enabled (`LONG_PATH_EXCEEDED`, `WinError 3` / `WinError 206`, `ENAMETOOLONG`).

### Option 1: Short Data Directory (No Admin Rights Required)

Point `MINDIE_DATA_HOME` and `MINDIE_CONFIG_HOME` at short root paths before installing:

```powershell
$env:MINDIE_DATA_HOME = "C:\ma"
$env:MINDIE_CONFIG_HOME = "C:\mc"
.\install.ps1 --host auto --airgap --bundle-dir C:\ma-drop
```

Persist them for future terminal sessions with `setx MINDIE_DATA_HOME "C:\ma"` and `setx MINDIE_CONFIG_HOME "C:\mc"`.

### Option 2: Enable Windows Long Paths (Administrator)

```powershell
# Requires an elevated PowerShell prompt; restart shell after updating
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" `
  -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
```

> **WSL2 note**: Never set `MINDIE_DATA_HOME` to a Windows DrvFS mount (`/mnt/c/...`). MindIE-Agent rejects WSL2 DrvFS targets upfront (`DrvFSUnsupportedError`, exit `10`) because SQLite WAL locking is unsafe over 9p/DrvFS; keep `MINDIE_DATA_HOME` on the native Linux ext4 filesystem (`~/.local/share/mindie-agent`).

## Checksum Verification

Every bootstrap wrapper (`install.sh`, `install.ps1`) and installer/updater path verifies downloaded and staged files against filename-bound `SHA256SUMS` before executing code or extracting archives (`CHECKSUM_MISMATCH`). Never bypass checksum verification.

### Manual Verification Before Installation

```bash
# Linux (GNU coreutils)
cd /opt/mindie-airgap
sha256sum -c SHA256SUMS --ignore-missing

# macOS (BSD shasum)
cd /opt/mindie-airgap
shasum -a 256 -c SHA256SUMS
```

```powershell
# Windows PowerShell
Get-FileHash -Algorithm SHA256 C:\mindie-airgap\install.py
Get-FileHash -Algorithm SHA256 C:\mindie-airgap\mindie-agent-*-wheelhouse.tar.gz
Get-Content C:\mindie-airgap\SHA256SUMS
```

### Troubleshooting `CHECKSUM_MISMATCH`

1. **Captive portal / SSO HTML**: Check whether the downloaded file starts with `<!DOCTYPE html>` or `<html>` (`head -n 5 install.py`); if so, see [Profile D: Airgap](#profile-d-airgap).
2. **Stale proxy cache**: Re-download both `SHA256SUMS` and the target archive from the exact same release tag URL (`.../releases/download/v<version>/...`) rather than mixing `latest` and pinned tags.
3. **Partial or corrupted transfer**: Re-transfer the archive over a clean binary channel and confirm byte sizes match `release-channel.json`.
