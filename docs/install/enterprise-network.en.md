# Enterprise Network, Custom CA & Air-Gap Deployment Guide

[简体中文](./enterprise-network.md) | **English** · [Docs Home](../README.en.md) · [Install & Update](../install-and-update.en.md) · [Privacy & Security](../privacy-and-security.en.md) · [Glossary](../glossary.en.md)

> [!TIP]
> **Built for Restricted R&D Environments**: Whether your workstation sits behind a TLS-inspecting corporate proxy, an NTLM/Kerberos gateway, an internal Artifactory/Nexus/devpi mirror, or a completely disconnected air-gapped lab, MindIE-Agent installs cleanly with **zero git clones, zero global Git config mutations, and zero credential leaks**.

### Core Transport Security Principles

- **Strict TLS >= 1.2 & Scheme Allowlist by Default**: Enforces full certificate chain validation, restricts loopback and outbound openers strictly to `http`/`https` (blocking `file://`, `data:`, and `ftp://`), rejects plaintext `http://` downloads and HTTPS-to-HTTP downgrade redirects, and never forces `http.sslBackend=schannel` (skipping TLS verification only when explicitly authorized for cert-less intranets via `--insecure` or `MINDIE_INSECURE_TLS=1`, which emits an explicit `[WARN]` notice).
- **Redirect & Channel-URL Credential Scrubbing**: Strips `Authorization` and `Proxy-Authorization` headers across cross-origin redirects; scrubs Basic Auth userinfo and sensitive query tokens from `--channel-url` before persisting `update-state.json` and on readback; network diagnostics record only environment variable **names** (never values or tokens) and mark all enterprise-network errors `reportable: false`.
- **Single Authoritative Release Channel**: Online installs default to `https://gitcode.com/Ascend/MindIE-Agent/releases/latest/download/release-channel.json`.

---

<a id="topology-decision-tree"></a>
## Topology Decision Tree

Run a **strictly zero-disk-write** environment probe first to pinpoint your network topology in seconds:

```bash
# Before installation (0 disk writes, < 10s)
python3 scripts/install.py --check-env --json

# Anytime after installation (0 disk writes, <= 10s proxy/CA/channel probe)
mindie doctor --network --json
```

Match the reported code or symptom to the recommended deployment profile below:

| Error Code / Symptom | Network Topology | Recommended Profile |
| --- | --- | --- |
| `CORP_CA_UNTRUSTED` / `CA_BUNDLE_INVALID` | Corporate HTTPS gateway performs TLS inspection using an internal Root CA | [Profile A: TLS-Inspecting Proxy & Custom CA](#profile-a-proxy-mitm-ca) |
| `PROXY_AUTH_REQUIRED` (HTTP `407`) | Corporate proxy requires NTLM, Kerberos, or Basic authentication | [Profile B: Authenticated Corporate Proxy](#profile-b-auth-proxy) |
| `PYPI_INDEX_BLOCKED` | Public PyPI is blocked, with an internal Artifactory / Nexus / devpi mirror available | [Profile C: Internal PyPI & Release Mirror](#profile-c-internal-mirror) |
| `INCOMPLETE_AIRGAP_BUNDLE` / `GITCODE_RELEASE_BLOCKED` / `DNS_OR_FIREWALL_BLOCKED` | No direct GitCode/PyPI access, SSO captive portal interception, or air-gapped enclave | [Profile D: Five-File Air-Gapped Bundle](#profile-d-airgap) |
| `UV_DOWNLOAD_BLOCKED` | Endpoint policy (AppLocker, WDAC, SELinux, firewall) blocks `uv` execution or downloads | [Bypassing uv with Standard venv + pip](#uv-blocked) |
| `LONG_PATH_EXCEEDED` | Windows `LongPathsEnabled=0` with a deep user profile exceeding `MAX_PATH=260` | [Windows Long Paths](#windows-long-paths) |
| `CHECKSUM_MISMATCH` | Captive-portal HTML substitution, stale proxy cache, or truncated transfer failed SHA-256 verification | [SHA-256 Checksum Verification](#checksum-verification) |

> **Proxy & `NO_PROXY` Matching**: Honors case-insensitive `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, and `NO_PROXY` with domain suffixes (`.corp.example`), wildcards (`*`), and CIDR blocks (`192.0.2.0/24`). Loopback addresses (`localhost`, `127.0.0.0/8`, `::1`) unconditionally bypass proxies.

---

<a id="profile-a-proxy-mitm-ca"></a>
## Profile A: TLS-Inspecting Proxy & Custom CA

Use Profile A when your corporate gateway terminates TLS with an IT-managed Root CA certificate (`CORP_CA_UNTRUSTED`, `CERTIFICATE_VERIFY_FAILED`, or `UnknownIssuer`).

### 6-Level CA Bundle Precedence

MindIE-Agent resolves PEM Root CA bundles in strict priority order (failing fast with `CA_BUNDLE_INVALID` / exit `10` if an explicit file is missing, unreadable, or lacks a `-----BEGIN CERTIFICATE-----` block):

1. `--ca-bundle <path-to-pem>` *(CLI flag — highest priority)*
2. `MINDIE_CA_BUNDLE`
3. `SSL_CERT_FILE`
4. `REQUESTS_CA_BUNDLE`
5. `CURL_CA_BUNDLE`
6. `PIP_CERT`
7. OS system trust store *(default when none of the above are set)*

### Linux / macOS / WSL2

```bash
# 1. Verify your corporate Root CA PEM directly with curl
curl --proto '=https' --tlsv1.2 --cacert ~/.mindie/corp-ca.pem -I \
  https://gitcode.com/Ascend/MindIE-Agent/releases/latest/download/release-channel.json

# 2. Install with --ca-bundle (automatically forwarded to curl, Python urllib, pip, uv, and git)
export HTTPS_PROXY="http://proxy.corp.example:8080"
export NO_PROXY="localhost,127.0.0.1,::1,.corp.example,192.0.2.0/24"
sh install.sh --host auto --ca-bundle ~/.mindie/corp-ca.pem
```

### Windows 11 PowerShell

```powershell
$env:HTTPS_PROXY = "http://proxy.corp.example:8080"
$env:NO_PROXY = "localhost,127.0.0.1,::1,.corp.example,192.0.2.0/24"
$env:MINDIE_CA_BUNDLE = "C:\certs\corp-ca.pem"
.\install.ps1 --host auto --ca-bundle C:\certs\corp-ca.pem
```

---

<a id="profile-b-auth-proxy"></a>
## Profile B: Authenticated Corporate Proxy

Use Profile B when your proxy rejects requests with `HTTP 407 Proxy Authentication Required` (`PROXY_AUTH_REQUIRED`).

> [!IMPORTANT]
> **Zero Plaintext Credentials**: Never paste proxy usernames, passwords, or NTLM tokens into AI chat prompts, shell history, or plain configuration files.

### Recommended Pattern: Local Loopback Proxy Forwarder (Px / CNTLM)

Run an IT-approved local proxy forwarder (such as `Px` on Windows/macOS using OS SSPI/Kerberos credentials, or `CNTLM` on Linux) and point MindIE-Agent only at the unauthenticated loopback port:

```bash
export HTTP_PROXY="http://127.0.0.1:3128"
export HTTPS_PROXY="http://127.0.0.1:3128"
export NO_PROXY="localhost,127.0.0.1,::1"

sh install.sh --host auto --ca-bundle ~/.mindie/corp-ca.pem
```

If your gateway blocks non-browser clients or enforces interactive browser SSO, download the release files in an authenticated browser session and use [Profile D: Five-File Air-Gapped Bundle](#profile-d-airgap).

---

<a id="profile-c-internal-mirror"></a>
## Profile C: Internal PyPI & Release Mirror

Use Profile C when public PyPI is blocked (`PYPI_INDEX_BLOCKED`) and your organization provides an internal PyPI index (Artifactory / Nexus / devpi) and/or an internal release channel mirror.

### Minimal Core Wheel Footprint

MindIE-Agent requires strictly **two** lightweight runtime packages (never `torch` or `torch_npu`), making internal mirror approval straightforward:

- `PyYAML>=6.0,<7`
- `packaging>=24.0`

### Installing Against Internal Mirrors

```bash
python3 scripts/install.py \
  --host auto \
  --channel-url https://mirror.corp.example/mindie-agent/release-channel.json \
  --index-url https://pypi.corp.example/simple \
  --ca-bundle ~/.mindie/corp-ca.pem
```

You can also export `PIP_INDEX_URL`, `UV_DEFAULT_INDEX`, or `UV_INDEX_URL` in your shell; both `install.py` and `mindie doctor --network` honor them automatically.

---

<a id="profile-d-airgap"></a>
## Profile D: Five-File Air-Gapped Bundle

Use Profile D for disconnected enclaves, strict egress firewalls (`DNS_OR_FIREWALL_BLOCKED`), or SSO captive portals intercepting release downloads (`GITCODE_RELEASE_BLOCKED`).

### Required 5-File Offline Release Bundle

Download the following 5 files from the same release tag on a connected workstation and copy them into a single local folder (such as `/opt/mindie-airgap/` or `C:\mindie-airgap\`):

1. `install.py` — zero-dependency single-file Python bootstrapper
2. `SHA256SUMS` — filename-bound SHA-256 manifest covering every release artifact
3. `release-channel.json` — compact channel & 8-host compatibility manifest
4. `mindie-agent-<version>-wheelhouse.tar.gz` — offline wheelhouse containing `mindie-agent`, `PyYAML`, `packaging`, and pinned `requirements.txt`
5. `mindie-corpora-<version>.tar.gz` — Four-Tier Graded Knowledge corpus archive *(optional only with `--skip-corpora`)*

### Zero-Network Installation

Passing `--airgap` (or setting `MINDIE_OFFLINE=1`) enforces **strictly 0 outbound network requests** — any missing file fails fast with `INCOMPLETE_AIRGAP_BUNDLE` (exit `10`), and offline updates preserve your previously configured `channel_url`:

```bash
# Linux / macOS / WSL2 zero-network install
python3 /opt/mindie-airgap/install.py \
  --airgap \
  --bundle-dir /opt/mindie-airgap \
  --host auto \
  --privacy local-only \
  --no-uv
```

```powershell
# Windows 11 PowerShell zero-network install
python C:\mindie-airgap\install.py --airgap --bundle-dir C:\mindie-airgap --host auto --privacy local-only --no-uv
```

---

<a id="uv-blocked"></a>
## Bypassing uv with Standard venv + pip

When endpoint security rules (AppLocker, WDAC, SELinux, or firewall policies) block `uv` execution or standalone Python downloads (`UV_DOWNLOAD_BLOCKED`), MindIE-Agent enforces **Fail-Closed Execution (Zero Silent Fallback)** rather than silently switching package managers. Pass `--no-uv` explicitly to create the runtime slot with your local signed Python 3.11+ `venv` and `pip`:

```bash
# Internal mirror install without uv
python3 scripts/install.py --host auto --no-uv --index-url https://pypi.corp.example/simple

# Air-gapped bundle install without uv
python3 scripts/install.py --host auto --airgap --bundle-dir /opt/mindie-airgap --no-uv
```

Set `MINDIE_PYTHON=/usr/bin/python3.11` if you need to select a specific signed Python 3.11+ interpreter.

---

<a id="windows-long-paths"></a>
## Windows Long Paths

Windows enforces a `260`-character `MAX_PATH` ceiling unless `LongPathsEnabled` is enabled (`LONG_PATH_EXCEEDED`).

### Option 1: Short Data Root (No Administrator Rights Required)

```powershell
$env:MINDIE_DATA_HOME = "C:\ma"
$env:MINDIE_CONFIG_HOME = "C:\mc"
.\install.ps1 --host auto --airgap --bundle-dir C:\ma-drop
```

Persist them across future shells with `setx MINDIE_DATA_HOME "C:\ma"` and `setx MINDIE_CONFIG_HOME "C:\mc"`.

### Option 2: Enable System Long Paths (Administrator)

```powershell
# Run in an elevated PowerShell prompt, then restart your terminal
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" `
  -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force
```

> **WSL2 Note**: Never point `MINDIE_DATA_HOME` at a Windows DrvFS mount (`/mnt/c/...`); keep it on native Linux `ext4` (`~/.local/share/mindie-agent`).

---

<a id="checksum-verification"></a>
## SHA-256 Checksum Verification

Every bootstrap wrapper (`install.sh`, `install.ps1`) and `mindie update apply` path verifies staged artifacts against filename-bound `SHA256SUMS` before executing code or unpacking archives.

### Manual Pre-Install Verification

```bash
# Linux (GNU coreutils)
cd /opt/mindie-airgap && sha256sum -c SHA256SUMS --ignore-missing

# macOS (BSD shasum)
cd /opt/mindie-airgap && shasum -a 256 -c SHA256SUMS
```

```powershell
# Windows PowerShell
Get-FileHash -Algorithm SHA256 C:\mindie-airgap\install.py
Get-FileHash -Algorithm SHA256 C:\mindie-airgap\mindie-agent-*-wheelhouse.tar.gz
Get-Content C:\mindie-airgap\SHA256SUMS
```

### Resolving `CHECKSUM_MISMATCH`

1. **Captive portal / SSO HTML page**: Inspect `head -n 5 install.py` — if the file begins with `<!DOCTYPE html>` or `<html>`, a gateway intercepted the download; switch to [Profile D: Five-File Air-Gapped Bundle](#profile-d-airgap).
2. **Stale proxy cache**: Re-download `SHA256SUMS` and all archives from the exact same pinned tag URL (`.../releases/download/v<version>/...`) rather than mixing `latest` and pinned URLs.
3. **Truncated transfer**: Confirm file byte lengths match `release-channel.json` and re-copy over a clean binary transfer channel.
