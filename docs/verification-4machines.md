# Multi-Platform & Eight-Host Verification Runbook

Copy-paste-ready operator runbook for verifying a MindIE-Agent wheel across all **4 target operator platforms** (`mac`, `wsl2`, `win11`, `ascend`) and all **8 supported AI coding host surfaces** (`codex`, `cc`, `agy`, `dsh`, `kimi`, `wb`, `oc`, `omp`) with **zero host configuration pollution**.

- **Automated Verifier**: [verify_host_surface.py](../scripts/verify_host_surface.py) (pure Python 3.11+ stdlib, zero third-party deps, isolated temp `HOME`/`XDG_*`/`MINDIE_*` with unconditional cleanup)
- **Offline Unit Suite**: [test_verify_host_surface.py](../tests/release/test_verify_host_surface.py)
- **Host SSOT & Release Gates**: [Install & Update](install-and-update.md) | [Release Process](release-process.md) | [Release Notes (`v0.2.0-rc1`)](release-notes-v0.2.0-rc1.md)

## 1. Platform-to-Host Coverage Matrix

| Platform Profile (`--profile`) | Target Environment | Verified Host IDs (`--host`) | Platform & Surface Guardrails |
| --- | --- | --- | --- |
| `mac` | **macOS Apple Silicon (ARM64)** | `codex`, `dsh`, `cc` (Claude Code), `agy`, `oc` (OpenCode), `kimi` | `< 25 ms` cold start, 11-tool MCP handshake, macOS `.app` bundle detection (`Antigravity.app`, `WorkBuddy.app`), DSH void `apply()` Cordis ESM check |
| `wsl2` | **WSL2 Ubuntu Linux (x86_64)** | `codex`, `cc`, `oc`, `kimi`, `omp`, `dsh`, `agy` | `< 25 ms` cold start, **OMP `G1–G4`** hard gates, **WSL2 DrvFS `/mnt/c` SQLite refusal** (`DrvFSUnsupportedError`, exit `10`), PE stub filtering |
| `win11` | **Windows 11 Native (x86_64, PowerShell)** | `wb` (WorkBuddy), `codex`, `cc`, `omp`, `agy` | `< 50 ms` cold start, **Win11 SAC `< 50`-line shim** (`signed python.exe -B -X utf8`, `LockFileEx`), nested Job Object + `CREATE_NO_WINDOW`, WorkBuddy `>= 5.0.0` |
| `ascend` | **Ascend 910B (A2) / 910C (A3) / 950DT (A5) Cluster** | `codex`, `dsh`, `cc`, `oc` + Ascend remote ops | SSH `npu-smi` probe (A2 / A3 dual-Die / A5), container inspect/bind, isolated `HostQueue` leases, remote `check env`/`checkpoint`/`dbg triage`/`dbg slim-moe`, `535`-unit offline KB |

> **Isolation Rule**: Never point `--host-state-dir` at shared `/tmp/mindie-hostqueue` or `/var/tmp/mindie-coord/v2` during verification. Always export `TMPDIR` to a scratch directory with ample free space before running wheel builds or isolated venv smoke checks.

---

## 2. Prerequisites & Dry-Run Preview (Zero Disk Writes)

Stage the release wheel (`mindie_agent-0.2.0-py3-none-any.whl`), optional offline wheelhouse (`PyYAML` + `packaging`), and optional unified corpus (`corpora/`, `535` units). Preview any platform profile with strictly **0 disk writes**:

```bash
python3 scripts/verify_host_surface.py \
  --profile mac \
  --wheel <release_dir>/mindie_agent-0.2.0-py3-none-any.whl \
  --dry-run --json
```

---

## 3. Platform 1: macOS Apple Silicon (ARM64)

Target surfaces: **`codex`**, **`dsh`**, **`cc`** (Claude Code), **`agy`** (Antigravity), **`oc`** (OpenCode), **`kimi`** (Kimi CLI).

### 3.1 Automated Isolated Wheel & Surface Verification

```bash
export TMPDIR="<scratch_dir>/mindie-verify-mac"
mkdir -p "$TMPDIR"

python3 scripts/verify_host_surface.py \
  --profile mac \
  --wheel <release_dir>/mindie_agent-0.2.0-py3-none-any.whl \
  --wheelhouse-dir <release_dir>/wheelhouse \
  --json
```

Expected passing checks:
- `wheel_install`: `<= 12 MiB` compressed / `<= 45 MiB` unpacked wheel installed cleanly into an isolated venv, 0 stdout bytes on import, `"torch"`/`"torch_npu"` absent, read-only `doctor` writes 0 SQLite files.
- `cold_start`: `mindie-agent --version` median `< 25 ms`.
- `mcp_handshake`: `initialize` + `tools/list` (`11` tools, `<= 6,500 B` / `<= 1,800` tokens, KB SSOT `952 B`) + zero-`_meta` cold `kb_query`.
- `host_dry_run:{codex,dsh,cc,agy,oc,kimi}`: 0 disk writes, non-generational `current/mindie_shim.py`, `hooks_count == 1` for `codex` and `0` for the other 5 hosts.
- `mac_dsh_void_apply`: Node ESM probe confirms compiled DSH `index.mjs` `apply()` returns `undefined` (zero Cordis `TypeError: Invalid effect`).

### 3.2 Optional Live Host Smoke (Zero Config Mutation)

```bash
# 1. Read-only health check (stock ~/.dsh without mindie-agent reports not_installed, rc=0)
mindie-agent doctor --json

# 2. Preview all 6 macOS hosts with strictly 0 disk writes (< 30 ms)
mindie-agent install --host codex,dsh,cc,agy,oc,kimi --dry-run --json

# 3. Isolated Codex CLI smoke (does not edit $HOME/.codex/config.toml)
codex exec \
  "Call kb_query with query='HCCL timeout' and navigation_only=true, then summarize the top unit ID."

# 4. Isolated DSH headless smoke (verify 0 'TypeError: Invalid effect' & 11 tools)
dsh headless --json \
  "List mounted mindie-agent MCP tools and call kb_query(query='aclgraph', navigation_only=true)."
```

---

## 4. Platform 2: WSL2 Ubuntu Linux (x86_64)

Target surfaces: **`codex`**, **`cc`** (Claude Code), **`oc`** (OpenCode), **`kimi`**, **`omp`** (**OMP `G1–G4`**), **`dsh`**, **`agy`**, plus the **WSL2 DrvFS SQLite guard**.

> Always store `$MINDIE_DATA_HOME` and `$TMPDIR` on the native WSL2 Linux ext4 filesystem (`$HOME/.local/share/mindie-agent`, `/tmp/...`) — **never** under `/mnt/c/...`.

### 4.1 Automated WSL2, OMP `G1–G4` & DrvFS Verification

```bash
export TMPDIR="/tmp/mindie-verify-wsl2"
mkdir -p "$TMPDIR"

python3 scripts/verify_host_surface.py \
  --profile wsl2 \
  --wheel <release_dir>/mindie_agent-0.2.0-py3-none-any.whl \
  --wheelhouse-dir <release_dir>/wheelhouse \
  --json
```

Expected passing checks:
- `host_dry_run:{codex,cc,oc,kimi,omp,dsh,agy}`: all 7 WSL2 surfaces pass with 0 disk writes and non-generational shim paths.
- `wsl2_omp_gates_g1_g4`:
  - `G1`: Zero Windows blockers (`os.execve`, bare `python3`, `.local/share`, `SIGTERM`, `systemd`, `/runtimes/`, `/generations/`).
  - `G2`: `.mcp.json` enforces `timeout == 660000`, `--host omp`, UTF-8 static env, and enterprise proxy/CA `envVars`.
  - `G3`: Zero dual-track relics (`bun:sqlite`, `/mindie-capture`, `mindie_local_search`, `experience.py`, `omp_transcript.py`), zero `hooks.json`, `package.json` `omp.extensions == ["./index.ts"]`.
  - `G4`: Fast local detect, zero-write dry-run, and windowless `omp plugin link` contract.
- `wsl2_drvfs_sqlite_guard`: Confirms `core.sqlite.open_database` raises `DrvFSUnsupportedError` (exit `10`) on `/mnt/c` DrvFS/9p mounts without silently downgrading WAL to `DELETE`.

### 4.2 Direct CLI Spot Checks on WSL2

```bash
# 1. Confirm installer rejects a DrvFS target cleanly with exit code 10 (0 writes)
MINDIE_DATA_HOME=/mnt/c/mindie-drvfs-check mindie-agent install --host omp --dry-run --json
echo "Expected exit code 10, observed: $?"

# 2. Confirm native Linux ext4 target passes cleanly with exit code 0
mindie-agent install --host codex,cc,oc,kimi,omp,dsh,agy --dry-run --json

# 3. Run offline OMP G1-G4 pytest suite inside a source checkout
pytest -q tests/install/test_omp_gates.py
```

---

## 5. Platform 3: Windows 11 Native (x86_64, PowerShell)

Target surfaces: **`wb`** (WorkBuddy `>= 5.0.0`), **`codex`**, **`cc`** (Claude Code), **`omp`**, **`agy`**, plus **Win11 Smart App Control (SAC) `< 50`-line shim** and **windowless nested Job Object** checks.

### 5.1 Automated Win11 Verification (PowerShell 5.1 / 7+)

```powershell
$env:TMPDIR = Join-Path $env:TEMP "mindie-verify-win11"
New-Item -ItemType Directory -Force -Path $env:TMPDIR | Out-Null

# Use signed python.exe (never WindowsApps 0-byte stub)
py -3.12 scripts/verify_host_surface.py `
  --profile win11 `
  --wheel <release_dir>\mindie_agent-0.2.0-py3-none-any.whl `
  --wheelhouse-dir <release_dir>\wheelhouse `
  --json
```

Expected passing checks:
- `cold_start`: `mindie-agent --version` median `< 50 ms` on Windows.
- `host_dry_run:{wb,codex,cc,omp,agy}`: all 5 Windows surfaces pass with 0 disk writes and non-generational `%LOCALAPPDATA%\mindie-agent\current\mindie_shim.py`.
- `win11_sac_shim_lt50l`: Rendered `mindie_shim.py` is strictly `< 50` lines, pure stdlib, uses `LockFileEx` + `CREATE_NO_WINDOW` (`0x08000000`), avoids `os.execv` on Windows, and emits `<signed-python.exe> -B -X utf8 <current\mindie_shim.py> mcp serve --host <id>` (zero unsigned `.exe` wrappers).
- `win11_nested_job_no_window`: Verifies `CreateProcessW(CREATE_NO_WINDOW | CREATE_SUSPENDED)` + `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` (`0x00002000`) constants and windowless `run_owned` execution (zero console window flashes).
- `win11_workbuddy_manifest`: Verifies WorkBuddy (`wb`) zero-hook multi-account manifest bundle (`min_workbuddy_version == "5.0.0"`).

### 5.2 Direct PowerShell Spot Checks

```powershell
# Zero-write preview for all 5 Win11 hosts
mindie-agent install --host wb,codex,cc,omp,agy --dry-run --json

# Read-only doctor check (0 disk writes, UTF-8 safe in PowerShell 5.1)
mindie-agent doctor --json
```

---

## 6. Platform 4: Ascend 910B (A2) / 910C (A3) / 950DT (A5) Cluster

Target scope: remote SSH `npu-smi` probe (A2 / A3 dual-Die / A5), container inspection & binding, isolated `HostQueue` NPU leases, remote zero-NPU preflight (`check env`, `check checkpoint`), remote zero-context debugging (`dbg triage`, `dbg slim-moe`), and `535`-unit offline KB query.

### 6.1 Register Target Alias (Example Using RFC 5737 Documentation IP)

```bash
# Add a cluster node (or migrate legacy endpoints.json read-only first)
mindie-agent host add <ascend-host> --host 192.0.2.10 --port 22 --user <ssh_user> --machine-type A3 --json
mindie-agent host list --json
mindie-agent host migrate --dry-run --json
```

### 6.2 Automated Ascend Profile + Offline KB Verification

```bash
export TMPDIR="<scratch_dir>/mindie-verify-ascend"
mkdir -p "$TMPDIR"

python3 scripts/verify_host_surface.py \
  --profile ascend \
  --wheel <release_dir>/mindie_agent-0.2.0-py3-none-any.whl \
  --wheelhouse-dir <release_dir>/wheelhouse \
  --corpora <corpora_dir> \
  --machines-file "$HOME/.mindie/machines.json" \
  --remote-host <ascend-host> \
  --host-state-dir /tmp/mindie-verify/hq \
  --json
```

Expected passing checks:
- Offline KB check: Verifies `corpus-manifest.json` (`mindie-corpus/3`, `535` graded units / `117` evidence files) and `mindie-agent kb query "HCCL timeout" --navigation-only --feeds-root <corpora_dir> --json` returns ranked cards cleanly offline.
- `ascend_remote_preflight_and_dbg`: Confirms `build_remote_slim_moe_script()` contains **zero** `mindie_agent` imports (100% pure-stdlib remote Python payload) and all 4 CLI surfaces (`check env`, `check checkpoint`, `dbg triage`, `dbg slim-moe`) are wired.
- `ascend_remote_probe`: Live SSH `npu-smi` probe detects Ascend A2, A3 dual-Die, and A5 (`npu-smi 25.6.rc3` & `26.2.0+`) inventory cleanly.
- `ascend_container_readiness`: Read-only `mindie-agent container inspect <ascend-host> --json` succeeds.
- `ascend_hostqueue_lease_isolation`: Isolated `acquire --count 1` -> `status` -> `release` completes cleanly in `/tmp/mindie-verify/hq` with guaranteed `finally` release and 0 writes to shared `/tmp/mindie-hostqueue`.
- `ascend_remote_check_env`: Read-only remote `check env <ascend-host> --check-shm --json` completes with `executed_remotely=true`.

### 6.3 Manual End-to-End Cluster & Offline KB Commands

```bash
# 1. Probe Ascend A3 dual-Die (or A2 / A5) host
mindie-agent probe <ascend-host> --json

# 2. Inspect and bind an existing Ascend dev container (1-RTT reuse)
mindie-agent container inspect <ascend-host> --json
mindie-agent container bind <ascend-host> <container_name> --mode docker_exec --json

# 3. Isolated HostQueue lease lifecycle (ALWAYS pass --host-state-dir for test runs)
HQ_DIR="/tmp/mindie-verify-manual/hq"
mindie-agent lease acquire <ascend-host> --count 1 --ttl 60 --host-state-dir "$HQ_DIR" --json
mindie-agent lease status <ascend-host> --lease-id <lease_id> --host-state-dir "$HQ_DIR" --json
mindie-agent lease release <ascend-host> <lease_id> --fence-token <fence_token> --host-state-dir "$HQ_DIR" --json

# 4. Remote zero-NPU preflight & pure-stdlib debugger commands (zero local weight download)
mindie-agent check env <ascend-host> --check-shm --json
mindie-agent check checkpoint <ascend-host>:<remote_model_dir> --tp 8 --per-die-hbm-gb 64 --json
mindie-agent dbg triage <ascend-host>:<remote_plog_dir> --json
mindie-agent dbg slim-moe --experts 1 <ascend-host>:<remote_moe_dir> /tmp/mindie-slim-out --json

# 5. Offline 535-unit KB query & pinned reference explanation (zero network, zero manual kb sync)
MINDIE_KB_FEEDS_ROOT=<corpora_dir> \
  mindie-agent kb query "FusedInferAttentionScore aclgraph" --navigation-only --json
MINDIE_KB_FEEDS_ROOT=<corpora_dir> \
  mindie-agent kb explain "<ref_from_query>@<rev>" --intent reference --json
```

---

## 7. Verification Pass Criteria & Sign-Off Checklist

Before signing off a release build on any platform:
1. `scripts/verify_host_surface.py --profile <p> --json` exits `0` with `"ok": true`, `"failed": 0`, and `"temp_cleaned": true`.
2. `mindie-agent doctor --json` exits `0` with zero unexpected `misconfigured` host entries and zero created SQLite files.
3. All remote verification runs leave `0` orphan processes and `0` leftover `/tmp/mindie-verify-*` directories on Ascend cluster nodes.
4. No user configuration files (`$HOME/.codex/config.toml`, `$HOME/.dsh/profiles/*`, `$HOME/.mindie/endpoints.json`) were modified during isolated verification.
