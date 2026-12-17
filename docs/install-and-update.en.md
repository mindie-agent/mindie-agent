# Installation, Nine-Host Setup & Atomic Updates

[简体中文](./install-and-update.md) | **English** · [Docs Home](./README.en.md) · [Architecture](./architecture.en.md) · [CLI & MCP](./cli-and-mcp.en.md) · [Enterprise & Air-Gap](./install/enterprise-network.en.md) · [Glossary](./glossary.en.md)

> [!TIP]
> **Zero Host Pollution, Zero Login Gate, Instant Rollback**: MindIE-Agent installs into a self-contained directory without touching system Python or project virtual environments, carries zero `torch` / `torch_npu` control-plane dependencies, and requires no `gh` or forge login. A single install registers one permanent **Stable Entry Shim** across **9 AI coding hosts**, enabling **Dual-Slot Atomic Upgrade & Rollback** without ever rewriting host config files.

Deploying behind a corporate TLS-inspecting proxy, custom Root CA, internal PyPI mirror, or fully air-gapped enclave? Jump straight to the [Enterprise Network & Air-Gap Deployment Guide](./install/enterprise-network.en.md).

---

## Quick Install: Let Your AI Agent Do It or Run One Command

### Prerequisites

- **Operating System**: macOS (Apple Silicon / Intel), Linux (x86_64 / ARM64), Windows 11 (PowerShell 5.1+ / 7+), or WSL2 (native Linux ext4 filesystem).
- **Python**: `Python >= 3.11` (runtime depends strictly on `PyYAML` and `packaging`).
- **Disk Space**: At least `256 MiB` free under `$MINDIE_DATA_HOME`.

### Option 1: Ask Your AI Coding Agent

Paste this prompt into your active AI coding client so the agent previews the zero-write install plan first, installs MindIE-Agent, and verifies health automatically:

```text
Preview the install plan with `python3 scripts/install.py --host auto --dry-run --json`, then install MindIE-Agent for my active host and run `mindie doctor` to confirm everything is ready.
```

### Option 2: One-Line Terminal Bootstrap (macOS / Linux / WSL2 / Windows 11)

The repository wrappers `install.sh` (POSIX `sh`) and `install.ps1` (Windows PowerShell) enforce HTTPS/TLS 1.2 downloads, verify filename-bound `SHA256SUMS`, propagate corporate proxy/CA settings, and invoke the zero-dependency bootstrapper `scripts/install.py`:

```bash
# 1. Preview the exact install plan with strictly 0 disk writes
python3 scripts/install.py --host auto --dry-run --json

# 2. Online one-step isolated install (auto-detects installed AI coding hosts)
sh install.sh --host auto
# Or directly from a local checkout:
python3 scripts/install.py --host auto

# 3. Offline / air-gapped bundle install (strictly 0 outbound network requests)
sh install.sh --airgap --bundle-dir ./mindie-bundle --host auto
```

Windows 11 PowerShell (automatically configures UTF-8 without BOM and skips 0-byte `WindowsApps` Python stubs):

```powershell
# Online install with automatic host detection
.\install.ps1 --host auto

# Air-gapped offline bundle install
.\install.ps1 --airgap --bundle-dir .\mindie-bundle --host auto
```

Once installed, add `$MINDIE_DATA_HOME/bin` to `PATH` if prompted by the install receipt, and adjust host or MCP surface selections anytime via `mindie`:

```bash
# Register or refresh auto-detected hosts or an explicit CSV list
mindie install --host auto
mindie install --host codex,cc,agy --surface all,workflow
```

---

## Nine-Host Auto-Detection & Silent Integration

MindIE-Agent compiles a single source-of-truth manifest (`plugins/ssot.yaml`) into deterministic integrations for **9 AI coding hosts**:

- **Stable Entry Shim (`current/mindie_shim.py`)**: Every host configuration points permanently to `$MINDIE_DATA_HOME/current/mindie_shim.py` — never to versioned slot paths — so runtime upgrades and rollbacks never rewrite host configuration files.
- **Silent Default-On Progressive Disclosure**: Compiled host skill routing stays compact (`<= 20` lines, `<= 600` tokens) with zero slash-command activation hurdles — automatically engaging on Ascend tasks while staying completely out of the way in non-Ascend workspaces.
- **Zero-Overhead Hook Posture**: Eight hosts register **0 hooks** (`0 ms` idle turn overhead); only `codex` registers a single native 3-second `Interrupt` hook to cascade user cancellations to active remote commands.

| Host ID | Host Name | Supported SemVer | MCP Registration | Hooks | Platform & Integration Highlights |
| --- | --- | --- | --- | --- | --- |
| `codex` | **OpenAI Codex CLI** | `>=0.100.0,<2.0.0` | `static_json` | **1** (`Interrupt`) | Forwards 39 common proxy/CA/Git env vars + 14 Codex extras; 3s turn cancellation |
| `cc` | **Claude Code** | `>=1.0.0,<4.0.0` | `static_json` | `0` | Generates `.claude-plugin/{plugin,marketplace}.json` with silent model routing |
| `agy` | **Google Antigravity** | `>=0.5.0,<5.0.0` | `static_json_abs_path` | `0` | Absolute-path shim; detects `PATH` binaries and macOS `/Applications/Antigravity.app` |
| `dsh` | **DeepSeek Shell (DSH)** | `>=0.2.0-rc.1,<5.0.0` | `cordis_dynamic_js` | `0` | Powered by zero-dep `@mindie-agent/host-js`; strips `CLAUDE_` / `CODEX_` env prefixes |
| `kimi` | **Kimi CLI** | `>=0.5.0,<5.0.0` | `static_json_abs_path` | `0` | Registers static MCP JSON & skills via `kimi_mcp_json_and_skills` (`<= 467 B` prompt) |
| `wb` | **Tencent WorkBuddy** | `>=5.0.0,<9.0.0` | `static_multi_manifest` | `0` | Transactional multi-account backup & rollback; detects `/Applications/WorkBuddy.app` |
| `oc` | **OpenCode** | `>=2.0.0,<5.0.0` | `programmatic_esm` | `0` | Uses `@mindie-agent/host-js` windowless spawning and `mtimeMs` context caching |
| `omp` | **Oh-My-Pi (OMP)** | `>=0.1.0,<30.0.0` | `static_json_abs_path` | `0` | Absolute-path JSON + `./index.ts` linked windowlessly via `omp plugin link` |
| `zcode` | **ZCode** | `>=0.1.0,<10.0.0` | `static_json_abs_path` | `0` | Atomically merges `mcp.servers` in `~/.zcode/cli/config.json` + `~/.zcode/skills/`; auto-detects `zcode` CLI and macOS `/Applications/ZCode.app` |

---

## Isolated Runtime Layout & Dual-Slot Atomic Upgrades

### Self-Contained Directory Tree

MindIE-Agent stores runtime generations under `$MINDIE_DATA_HOME` (`~/.local/share/mindie-agent` on POSIX; `%LOCALAPPDATA%\mindie-agent` on Windows) and user settings under `$MINDIE_CONFIG_HOME` (`~/.mindie` by default):

```text
$MINDIE_CONFIG_HOME/                    # Default: ~/.mindie
├── privacy.json                        # Sharing consent (initialized once to local-only; never overwritten on upgrade)
├── machines.json                       # Registered remote Ascend hosts & default container bindings
└── ssh/                                # Managed Ed25519 keys & SSH auth profiles

$MINDIE_DATA_HOME/                      # POSIX: ~/.local/share/mindie-agent | Win: %LOCALAPPDATA%\mindie-agent
├── current/mindie_shim.py              # Permanent cross-platform entry shim referenced by all 9 hosts
├── bin/mindie-agent, bin/mindie        # CLI wrappers (+ .cmd on Windows)
├── cache/update-state.json             # Throttled 24h async update-check state
└── runtime/
    ├── pointers.json                   # Atomic slot pointers (current and previous slots)
    ├── runtimes/<slot>/.venv/          # Immutable isolated Python venv + .inuse process lease lock
    └── .trash/                         # Retired unlocked slots awaiting background cleanup
```

> **Consent Preservation Guarantee**: `privacy.json` is initialized to `local-only` only when absent. Existing or unreadable consent files are never silently overwritten during upgrades or repairs.

### Upgrade, Repair, Rollback & Clean Uninstall

```bash
# Inspect loaded version, active/previous slots, and update channel status (0 disk writes)
mindie update status --json

# Check the release channel immediately (--force bypasses the 24h throttle cache)
mindie update check --force

# Build, probe, and atomically switch to a new runtime slot
mindie update apply
# Or upgrade from an air-gapped bundle / repair host shims in place:
mindie update apply --airgap --bundle-dir ./mindie-bundle
mindie update apply --repair

# Instantly switch pointers.json back to the previous verified slot
mindie update rollback

# Preview uninstall with 0 writes, or remove host registrations and purge local data
mindie uninstall --dry-run
mindie uninstall --host all --purge-data
```

If uninstall defers runtime slots that are still in use, wait for their processes to exit, then run the cleanup command printed by uninstall before reinstalling. With `--json`, the command is in `deferred_cleanup_command`.

---

## Cross-Platform Notes (macOS / Linux / WSL2 / Windows 11)

| Platform | Key Behavior & Operational Guidance |
| --- | --- |
| **macOS**<br/>*(Apple Silicon / Intel)* | Discovers CLI hosts on `PATH` plus desktop bundles under `/Applications/Antigravity.app`, `/Applications/WorkBuddy.app`, and `/Applications/ZCode.app`. Connects over SSH to remote Ascend clusters and runs `mindie sim` locally on CPU. |
| **Linux**<br/>*(x86_64 / ARM64)* | Runs cleanly in user space on laptops, jump hosts, Ascend bare-metal servers, or containers — zero `systemd` services, zero background daemons, and zero root privileges required. |
| **WSL2**<br/>*(Ubuntu / Linux)* | **Keep `MINDIE_DATA_HOME` on native Linux `ext4`** (such as `~/.local/share/mindie-agent`). Because SQLite WAL locking is unsafe over 9p/DrvFS mounts, MindIE-Agent proactively rejects `/mnt/c/...` targets (`DRVFS_UNSUPPORTED`, exit `10`) and filters out Windows `.exe`/`.cmd` shims on `/mnt/*`. |
| **Windows 11**<br/>*(PowerShell 5.1+ / 7+)* | Skips 0-byte Microsoft Store `WindowsApps` Python stubs, launches signed `python.exe -B -X utf8` with `CREATE_NO_WINDOW` (zero console popups), tolerates PowerShell 5.1 UTF-8 BOM configs alongside GBK/CP936 consoles, and applies bounded jittered retries for transient NTFS `WinError 5/32/33` and `_wopen EACCES` on atomic replace/read. If `LongPathsEnabled=0` and your user profile path is long, set a short `$env:MINDIE_DATA_HOME = "C:\ma"` before installing (see [Windows Long Paths](./install/enterprise-network.en.md#windows-long-paths)). |

---

## Health Verification & Troubleshooting

Whenever you want to verify local slot integrity, host registrations, SSH reachability, or corporate proxy/CA trust, run the **strictly read-only** `mindie doctor` command:

```bash
# 1. Audit local runtime slots, 9-host shims, KB index, and diagnostics health
mindie doctor

# 2. Probe registered remote Ascend hosts via parallel BatchMode SSH (<= 15s budget)
mindie doctor --remote

# 3. Probe corporate proxies, custom Root CAs, and release channel connectivity (<= 10s budget)
mindie doctor --network --json
```

Maintainers validating release wheels across platforms can also run the zero-pollution sandbox harness `scripts/verify_host_surface.py`; see [Multi-Platform & Live Cluster Verification](./verification.en.md).

### Common Issues & One-Line Fixes

| Error Code / Symptom | Cause | Resolution |
| --- | --- | --- |
| `DRVFS_UNSUPPORTED` (exit `10`) | `MINDIE_DATA_HOME` or a SQLite path points to a WSL2 Windows mount (`/mnt/c/...`) | Unset `MINDIE_DATA_HOME` or move it onto native Linux `ext4` (`~/.local/share/mindie-agent`) |
| `PYTHON_UNAVAILABLE` (exit `10`) | No `Python >= 3.11` found, or Windows resolved only a 0-byte `WindowsApps` stub | Install signed Python 3.11+ or pass `MINDIE_PYTHON=/path/to/python3.11` |
| `CORP_CA_UNTRUSTED` / `PROXY_AUTH_REQUIRED` | Corporate HTTPS proxy terminates TLS with an internal CA or requires proxy auth | Pass `--ca-bundle <corp-ca.pem>` or use a local proxy forwarder — see [Enterprise Network Guide](./install/enterprise-network.en.md) |
| `UV_DOWNLOAD_BLOCKED` | Endpoint policy blocks `uv` execution or downloads | Pass `--no-uv` to build the runtime slot with stdlib `venv` + `pip` |
| `LOCK_DEFERRED` (exit `11`) | Another process is currently running `mindie update apply` (`update.lock` busy) | Wait a few seconds for the active update to finish and retry |
| `mindie: command not found` | `$MINDIE_DATA_HOME/bin` is not yet on your shell `PATH` | Add `export PATH="$HOME/.local/share/mindie-agent/bin:$PATH"` to `~/.zshrc` or `~/.bashrc` |

---

## Atomic Slot Mechanics & Host Compatibility Safeguards

<details>
<summary><b>Expand dual-slot CAS switching, <code>.inuse</code> session leases, and <code>@mindie-agent/host-js</code> internals</b></summary>

### 1. Dual-Slot Atomic Promotion & `.inuse` Garbage Collection

1. **Singleflight Non-Blocking Lock**: Acquires `runtime/update.lock`; concurrent update attempts exit cleanly with `LOCK_DEFERRED` (exit `11`) instead of racing on disk.
2. **Isolated Candidate Build**: Unpacks the `SHA256SUMS`-verified wheelhouse into a fresh `runtime/runtimes/<new-slot>/.venv` while leaving the active slot untouched.
3. **Sub-Second Two-Stage Candidate Probe (`< 1 s`)**:
   - **Probe A**: Confirms `mindie_agent.__version__` matches the target and verifies neither `torch` nor `torch_npu` is imported on startup;
   - **Probe B**: Exercises the runtime entrypoint before promotion. Failed candidates are discarded without modifying `pointers.json`.
4. **Atomic Pointer Switch, URL Scrubbing & Automatic Fallback**: Under `pointers.lock`, `pointers.json` switches `current` to the new slot and `previous` to the prior slot via atomic `os.replace()`. `--channel-url` Basic Auth credentials and sensitive query tokens are scrubbed before persisting `update-state.json` and when reading legacy files, and canonical path-identity checks accept legitimate ancestor symlinks (such as macOS `/tmp -> /private/tmp` or symlinked `/home`) while still rejecting redirected shim symlinks. If `current` ever fails on launch, `current/mindie_shim.py` transparently falls back to `previous` with a single `mindie-startup-error/1` line on `stderr`; even with a corrupt `pointers.json`, `mindie doctor` records structured failure entries and finishes all remaining checks with zero disk writes.
5. **Session-Safe Slot Retirement & Flag Preservation**: Active CLI and MCP processes hold a shared OS lock (`fcntl.flock` on POSIX, `LockFileEx` on Windows) on `<slot>/.inuse`. At most two slots (`current` + `previous`) are retained; older slots move to `runtime/.trash/` only when no live process holds `.inuse`. Parent `--data-home` / `--cache-home` / `--config-home` flags on `mindie update` and `mindie sharing` use `argparse.SUPPRESS` so subparsers never clobber explicit home overrides.

### 2. Zero-Dependency `@mindie-agent/host-js` Helper Library

For Node.js / TypeScript plugin hosts (`dsh`, `oc`, `omp`), the Python wheel bundles `@mindie-agent/host-js` (`Node >= 18.0.0`, `MulanPSL-2.0`, **0 runtime dependencies**) providing:

- Windowless child-process spawning (`spawnWindowless` with `windowsHide` and cross-host env-prefix cleanup);
- Non-generational entrypoint resolution (`resolveStableEntry`, `resolveDataDirs`);
- Stub filtering (`filterFakeBinaries` for WindowsApps 0-byte stubs and WSL2 `/mnt` PE shims);
- Throttled background update checks (`maybeTriggerAsyncUpdate`).

</details>
