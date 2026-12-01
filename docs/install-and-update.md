# Installation, Atomic Updates & 8-Host Integrations

MindIE-Agent installs into an isolated, self-managed runtime tree under `$MINDIE_DATA_HOME` (`~/.local/share/mindie-agent` on POSIX; `%LOCALAPPDATA%\mindie-agent` on Windows), exposes one non-generational `< 50`-line stable entry shim (`current/mindie_shim.py`) to all 8 AI coding hosts, and upgrades atomically via `.inuse`-guarded `<= 2`-generation slot switching.

For corporate proxies, custom CA bundles, and fully air-gapped environments, also see [Enterprise Network & Air-Gap Guide](install/enterprise-network.md).

## 1. One-Step Isolated Install (`install.sh`, `install.ps1`, `scripts/install.py` & `mindie-agent install`)

`scripts/install.py` is a single-file, zero-dependency PEP 723 bootstrapper (`requires-python = ">=3.11"`, `dependencies = []`). Repository root wrappers `install.sh` (POSIX `sh`) and `install.ps1` (Windows PowerShell 5.1+ / 7+) enforce HTTPS/TLS 1.2 downloads, filename-bound `SHA256SUMS` verification, proxy/CA propagation, and offline `--airgap` staging before invoking `install.py`.

```bash
# 1. Zero-write audit plan (< 30 ms, strictly 0 disk writes / 0 mkdirs)
python3 scripts/install.py --host auto --dry-run --json

# 2. Online 1-step isolated install (HTTPS release-channel.json + SHA256SUMS)
sh install.sh --host auto
# Or directly: python3 scripts/install.py --host auto

# 3. Air-gapped / offline wheelhouse + corpora install (never overwrites saved channel_url)
sh install.sh --airgap --bundle-dir ./mindie-bundle --host auto
# Or: python3 scripts/install.py --host codex,cc,omp --wheelhouse-dir ./wheelhouse --corpora ./corpora --privacy local-only
```

Windows 11 PowerShell:

```powershell
.\install.ps1 --host auto
# Air-gapped bundle:
.\install.ps1 --airgap --bundle-dir .\mindie-bundle --host auto
```

Once installed, lifecycle management is available directly through the CLI:

```bash
mindie-agent install --host auto|all|codex,cc,agy,dsh,kimi,wb,oc,omp [--dry-run] [--upgrade] [--surface all|remote|kb|workflow]
mindie-agent uninstall [--host all|<csv>] [--purge-data] [--dry-run]
```

### Pre-Flight & Runtime Layout Invariants
- **Strict Environment Guards**:
  - Rejects WSL2 DrvFS (`/mnt/<drive>` / `9p` / `drvfs`) targets upfront with `DrvFSUnsupportedError` (exit `10`).
  - Requires `>= 256 MiB` free disk space (`MIN_FREE_DISK_BYTES`).
  - Filters WindowsApps 0-byte Python stubs and WSL2 Windows MZ/PE binaries via `which_native()`.
  - Detects macOS desktop hosts via both CLI binaries on `PATH` and `/Applications/Antigravity.app` / `/Applications/WorkBuddy.app` `Info.plist` (`CFBundleExecutable`) inspection (`scripts/install.py` and `mindie_agent/install/hosts.py`).
  - Enforces HTTPS-only `release-channel.json` (`<= 256 KiB` manifest cap) and `SHA256SUMS`-verified wheelhouse downloads (`<= 128 MiB` artifact cap), refusing HTTP downgrade redirects.
- **Consent Preservation**: Initializes `$MINDIE_CONFIG_HOME/privacy.json` to `local-only` when absent and never overwrites an existing or corrupt (`UNAVAILABLE`) consent file unless explicitly requested.
- **Receipt Honesty**: If local install-receipt bookkeeping fails after runtime and host registration succeed, the installer keeps `OutcomeState.SUCCEEDED` (exit `0`) with `receipt_unconfirmed=True` and `receipt_warning`.
- **Isolated Directory Layout**:
  ```text
  $MINDIE_DATA_HOME/
  ├── current/mindie_shim.py          # Non-generational <50L stable entry shim (0 stdout noise)
  ├── bin/mindie-agent[.cmd]          # PATH-stable CLI wrapper -> current/mindie_shim.py
  ├── cache/
  │   └── update-state.json           # JS host plugin (omp/dsh/oc) async update throttle state ($MINDIE_CACHE_HOME)
  └── runtime/
      ├── pointers.json               # Atomic CAS pointers (`mindie-runtime-pointers/1`: current, previous)
      ├── update.lock                 # Singleflight non-blocking update lock (never unlinked)
      ├── pointers.lock               # Short CAS critical-section lock (never unlinked)
      ├── update-check-state.json     # 24h async update check & 1h->2h->4h->6h backoff state
      ├── release-channel.json        # 6h cached release channel metadata
      ├── runtimes/<slot>/.venv/      # Immutable isolated Python virtual environment + `.inuse`
      └── .trash/                     # Retired unlocked slots awaiting opportunistic sweep
  ```

## 2. Non-Generational `< 50`-Line Stable Entry Shim (`mindie_agent/install/shim.py`)

Every host configuration points permanently to `$MINDIE_DATA_HOME/current/mindie_shim.py` — **never** to `/runtimes/<slot>` or `/generations/<slot>` — so runtime upgrades never rewrite host configs.

- **Size & Purity**: Strictly `< 50` lines (`MAX_SHIM_LINES = 50`), pure Python stdlib, LF-only, emitting **0 stdout bytes** so MCP stdio first-byte framing stays pristine.
- **Cross-Platform Execution & `.inuse` Lease**:
  - **POSIX (Linux / macOS / WSL2)**: Acquires a non-blocking shared `fcntl.flock(LOCK_SH | LOCK_NB)` on `<slot>/.inuse`, marks the FD inheritable (`MINDIE_INUSE_FD`), and execs `<slot>/.venv/bin/python -B -X utf8 -m mindie_agent ...`.
  - **Windows 11 SAC**: Invokes signed `python.exe -B -X utf8` (never bare `python3`, never unsigned `.exe` wrappers, never `os.execv` on Windows), acquires a Win32 `LockFileEx` shared read lock on `<slot>/.inuse`, and spawns with `CREATE_NO_WINDOW` (`0x08000000`) when no console window is attached.
- **Automatic Slot Fallback**: If `current` is missing or broken, the shim transparently falls back to `previous` while emitting one compact `mindie-startup-error/1` JSON line on `stderr`. If both `current` and `previous` fail, it emits `mindie-startup-error/1` and exits `10`.

## 3. Atomic CAS Updates, `.inuse` Leases & `<= 2`-Generation GC

`mindie_agent/install/updater.py` drives immutable `n -> n+1 -> n+2` slot transitions through `mindie-agent update {status,check,apply,rollback}` (and `mindie-agent install --upgrade`):

1. **Singleflight Lock**: Acquires non-blocking `update.lock`; concurrent updates defer cleanly with `LockContentionError` (`LOCK_DEFERRED`, exit `11`) rather than corrupting slots.
2. **Isolated Candidate Build**: Installs the verified wheelhouse into a fresh `runtime/runtimes/<new-slot>/.venv` without touching the active slot.
3. **`< 1 s` Two-Stage Candidate Probe**:
   - **Probe A (`0.3 s` budget)**: Verifies `mindie_agent.__version__` matches expected target and asserts both `"torch" not in sys.modules` and `"torch_npu" not in sys.modules`.
   - **Probe B (`0.6 s` budget)**: Verifies runtime entrypoint health before promotion. Corrupt candidates are rejected cleanly without mutating `pointers.json`.
4. **Atomic CAS Pointer Switch**: Under short `pointers.lock`, atomically writes `pointers.json` (`current = <new-slot>`, `previous = <old-current>`) via `os.replace()`.
5. **`.inuse`-Guarded `<= 2`-Generation GC**: Retains at most `current` + `previous` (`<= 2` generations). Any older slot whose `.inuse` lock is not held by a live process is retired to `runtime/.trash/` and swept opportunistically; in-use slots stay untouched until active sessions exit.
6. **24h Non-Blocking Update Check**: `MCPStdioServer` checks `release-channel.json` at most once per 24 hours (`6h` channel cache TTL; `1h -> 2h -> 4h -> 6h` failure backoff) on its 1-worker `maint_pool` and attaches a single `_notice` prompt when a newer slot is ready on disk.

## 4. Eight-Host SSOT Integrations (`plugins/ssot.yaml`)

`mindie_agent/install/plugins_gen.py` compiles `plugins/ssot.yaml` (`mindie-plugins-ssot/1`) and `plugins/templates/SKILL.md.tmpl` into deterministic, non-generational bundles for all **8 hosts** (`plugins/generated/<host>/`), synchronized directly against `mindie_agent.mcp.schemas.build_tool_schemas()`.

- **7 Zero-Hook Hosts + Codex 1 Interrupt Hook**: Seven hosts (`cc`, `agy`, `dsh`, `kimi`, `wb`, `oc`, `omp`) strictly register `hooks_count == 0`. Only `codex` configures 1 native 3-second `mcp_tool` `Interrupt` hook pointing at inline `mindie_interrupt`.
- **Silent Default-On `SKILL.md`**: Every compiled `SKILL.md` is strictly `<= 20` lines and `<= 600` tokens, has zero `disable-model-invocation` directives, zero install/enterprise-network prose, and zero `/runtimes/` or `/generations/` paths.
- **Common MCP Defaults**: `server_name: "mindie-agent"`, `tool_timeout_ms: 660000` (`660 s`), `surface: "all"`, static UTF-8/non-interactive env (`PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8`, `PYTHONDONTWRITEBYTECODE=1`, `GIT_TERMINAL_PROMPT=0`, `GCM_INTERACTIVE=never`), and 29 enterprise proxy/CA/git/MindIE passthrough env vars (52 total on Codex via `codex_extra_env_vars`).

| Host ID | Tier | Adapter Family | SemVer Range | MCP Transport | Hooks | Host-Specific Registration Invariants |
| --- | --- | --- | --- | --- | --- | --- |
| `codex` | 1 | `codex` | `>=0.100.0,<2.0.0` | `static_json` | **1** (`Interrupt`, 3 s) | `openai.yaml` + 52 passthrough env vars (`codex_52_env_vars`) |
| `cc` | 1 | `claude_wb` | `>=1.0.0,<4.0.0` | `static_json` | `0` | `user-invocable: false`, cache keys, `.claude-plugin/{plugin,marketplace}.json` |
| `agy` | 1 | `agy` | `>=0.5.0,<3.0.0` | `static_json_abs_path` | `0` | `disable-slash-command: true`, absolute shim path, macOS `/Applications/Antigravity.app` detection |
| `dsh` | 1 | `canonical` | `>=0.2.0-rc.1,<3.0.0` | `cordis_dynamic_js` | `0` | `cordis.patch.yml` (`cordis_watch: false`), void `apply()` for Cordis `safeCollect()`, strips `CLAUDE_`/`CODEX_` env prefixes, uses `@mindie-agent/host-js` |
| `kimi` | 2 | `kimi` | `>=0.5.0,<3.0.0` | `static_json` | `0` | Loopback `kimi web` HTTP API with `ProxyHandler({})` proxy bypass, no redirects, `<= 3 s` cleanup, `<= 467 B` system prompt (never edits `installed.json`) |
| `wb` | 2 | `claude_wb` | `>=5.0.0,<9.0.0` | `static_multi_manifest` | `0` | `min_workbuddy_version: 5.0.0`, multi-account consistent manifests with transactional backup & rollback, macOS `/Applications/WorkBuddy.app` detection |
| `oc` | 2 | `canonical` | `>=0.10.0,<3.0.0` | `programmatic_esm` | `0` | ESM plugin (`index.mjs`) with `mtimeMs` context-hook cache, uses `@mindie-agent/host-js` |
| `omp` | 2 | `canonical` | `>=0.1.0,<3.0.0` | `static_json` | `0` | `./index.ts` extension via `omp plugin link`, `cache/update-state.json`, strict `G1–G4` gates, uses `@mindie-agent/host-js` |

## 5. OMP Hard Gates (`G1–G4`) & Zero-Dep `@mindie-agent/host-js`

### OMP Hard Gates (`tests/install/test_omp_gates.py`)
- **`G1` (Zero Windows Blockers & Win32 Signed Plan)**: Bans `os.execve`, bare `"python3"`/`'python3'`, hardcoded `.local/share`, `SIGTERM`, and `systemd` across `plugins/generated/omp/` and `mindie_agent/install/hosts.py`; bans `/generations/` and `/runtimes/` across all 8 generated plugin trees; verifies Win32 plans emit `<signed-python.exe> -B -X utf8 <current/mindie_shim.py> mcp serve --host omp`.
- **`G2` (`.mcp.json` Timeout, UTF-8 & Enterprise TLS)**: Enforces `mcpServers["mindie-agent"].timeout == 660000`, `--host omp`, non-bare executable, UTF-8/non-interactive static env, and enterprise proxy/CA `envVars` passthrough (`HTTP_PROXY`, `HTTPS_PROXY`, `NO_PROXY`, `SSL_CERT_FILE`, `SSL_CERT_DIR`, `REQUESTS_CA_BUNDLE`, `CURL_CA_BUNDLE`, `NODE_EXTRA_CA_CERTS`, `UV_SYSTEM_CERTS`, `UV_NATIVE_TLS`).
- **`G3` (Zero Dual-Track Relics)**: Bans `bun:sqlite`, `/mindie-capture`, `mindie_local_search`, `experience.py`, and `omp_transcript.py` across `mindie_agent/` and `plugins/`; requires zero `hooks.json` and `package.json` `omp.extensions == ["./index.ts"]`.
- **`G4` (Fast Local Detect, Zero-Write Dry-Run & Rollback)**: Verifies all-8-host `detect()` median `< 10 ms` (0 disk writes, 0 subprocesses, 0 network), `mindie-agent install --host omp --dry-run --json` `< 30 ms` with 0 writes, and windowless `omp plugin link` execution via `core.process.run_owned` with JSON readback and transactional rollback on error.

### Zero-Dependency `@mindie-agent/host-js` (`packages/mindie-host-js/`)

Shared cross-platform ESM helper library (`Node >=18.0.0`, `MulanPSL-2.0`, **0 runtime dependencies**) bundled into the Python wheel under `mindie_agent/install/_bundled/mindie-host-js/` and consumed by DSH, OpenCode, and OMP plugins:

| Exported Function (`index.d.ts`) | Purpose |
| --- | --- |
| `buildSpawnOptions` / `spawnWindowless` | Cross-platform hidden child-process spawning (Windows `windowsHide`, zero console popups) with optional env-prefix stripping |
| `normalizeEnvPath` / `normalizeWinPath` / `isSubpath` | Safe Windows/POSIX path & `PATH` normalization and containment checks |
| `resolveDataDirs` | Resolves `configHome`, `dataHome`, `runtimeDir`, `stablePython`, `stableShim`, `stableBin`, and `updateStateFile` (`$MINDIE_CACHE_HOME/update-state.json`, defaulting to `$MINDIE_DATA_HOME/cache/update-state.json`) |
| `filterFakeBinaries` | Filters WindowsApps 0-byte stubs and WSL2 Windows PE binaries from candidate paths |
| `resolveStableEntry` | Resolves the non-generational `current/mindie_shim.py` command and args |
| `maybeTriggerAsyncUpdate` | Throttled, active-work-aware non-blocking background update trigger |

## 6. Multi-Platform Verification & Release Notes

- Use [verify_host_surface.py](../scripts/verify_host_surface.py) (`--profile mac|wsl2|win11|ascend --wheel <path>`) and follow the [Multi-Platform & Eight-Host Verification Runbook](verification-4machines.md) to verify isolated installs, cold-start latency, MCP handshakes, OMP `G1–G4`, WSL2 DrvFS refusal, Win11 SAC `< 50`-line shims, and Ascend cluster readiness without mutating host configs.
- See [Release Notes (`v0.2.0-rc1`)](release-notes-v0.2.0-rc1.md) for the capability summary and upgrade commands.
