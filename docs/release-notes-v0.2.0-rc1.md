# MindIE-Agent `v0.2.0-rc1` Release Notes

`v0.2.0-rc1` consolidates MindIE-Agent into a single-package, zero-daemon, zero-control-plane-`torch` Ascend NPU AI engineering platform (`Python >=3.11`, `MulanPSL-2.0`) supporting **Ascend 910B (A2)**, **Ascend 910C (A3 dual-Die)**, and **Ascend 950DT (A5)** across **4 operator platforms** and **8 AI coding hosts**.

- **Architecture & Contracts**: [Architecture](architecture.md) | [CLI & MCP Reference](cli-and-mcp.md)
- **Install & 8-Host SSOT**: [Install & Update](install-and-update.md) | [Enterprise Network Guide](install/enterprise-network.md) | [Multi-Platform Verification Runbook](verification-4machines.md)
- **Security & Gates**: [Privacy & Security](privacy-and-security.md) | [Release Process](release-process.md) | [Live Patrol Matrix](patrol-matrix.md)

---

## 1. Highlights & Core Capabilities

- **Single-Package Pure-Python Wheel & 2-Dependency Ceiling**: `<= 12 MiB` compressed / `<= 45 MiB` unpacked `py3-none-any` wheel with strictly two runtime dependencies (`PyYAML>=6.0,<7`, `packaging>=24.0`), bundling `plugins/ssot.yaml`, `SKILL.md.tmpl`, zero-dep `@mindie-agent/host-js`, and on-demand skills.
- **Aggregated 11-Tool Zero-Binding MCP Server**: Zero pre-call session-binding gates, 5 pure-function host-dialect adapter families (`canonical`, `claude_wb`, `agy`, `codex`, `kimi`), compact `tools/list` (`4,916–5,331 B`, strictly `<= 6,500 B`), opt-in `--surface workflow` (`mindie_workflow`, `439 B`), dual LSP/NDJSON framing, lane-isolated `read_pool`/`mut_pool` workers, and cascading cancellation.
- **Ultra-Thin 22-Subcommand Lazy CLI (`mindie-agent` / `mindie`)**: Cold starts in `< 25 ms` on POSIX (`< 50 ms` on Windows, `< 18 MiB` RSS) with top-level imports restricted strictly to `importlib`, `os`, and `sys`.
- **Remote NPU Ops & Daemonless Cluster Coordination**: SSH/MDRP v2 file/edit/patch/search/exec/job primitives, streaming `remote artifact`, `< 0.2 ms` pre-SSH destructive command guard (including protected filesystem root `rm`), `mindie-machines/2` registry with read-only `host migrate`, Ascend A2 / A3 dual-Die / A5 (`npu-smi 25.6.rc3` & `26.2.0+`) probing, 1-RTT container bind/reuse, and daemonless `HostQueue` NPU/compile/gang leases with monotonic fence tokens.
- **Unified `mindie-corpus/3` Knowledge Engine (`535` Units / `117` Evidence Files)**: Sub-millisecond local `kb_query` and `kb_explain`, direct offline `MINDIE_KB_FEEDS_ROOT` lookup, active `kb distill`, and fail-closed 2-layer redaction (`redact_local` + `gitleaks >= 8.30.1`).
- **Profiler, Unified ABI IR & Performance Modeling**: Controlled `msprof` and fork-safe CANN 9.3 capture shim, Zero-Raw-Pull in-place SQLite `export-raw` / `analyze` (with DP>1 disambiguation), zero-CANN-header `inspect-op-abi --version <V> --list` over the `181`-entry `mindie-op-abi-registry/3`, `repro-op --from-trace` with hardware-aware cold-L2 flushing (incl. A5 `128 MiB` L2), shared `AbiInvocationSpec` IR (`154` templates across `10` ecosystems), and pure-CPU `sim` modeling.
- **Zero-Daemon Diagnostics, Preflight & Precision Debugger**: Write-time-redacted `4 × 1 MiB` JSONL fault ring, lazy 2-table outbox (`7d` untouched pending TTL), `<= 1 MiB` redacted offline bundles, 0-write `doctor`, `dfx status`, 8-byte `safetensors` checkpoint preflight, `O(1)` zero-`torch` `decode-code` (`28` CANN incl. `EI0006`/`ERR99999` + `14` RTS), `StorageGraph`, `ACLGraph` guard, `fp32_reference` + `LockstepDiffer`, `MemoryWatchpoint`, pure-stdlib remote `slim-moe`, and zero-pickle Safe Capsule v2 (`mindie-capsule/2`).
- **Resumable Workflows, Scientific Experiment Ledger & Atomic Lifecycle**: Crash-recoverable SQLite-backed `workflow` campaigns (`profile-capture`, `calibrate-stack`, `model-advisor`, `model-ceiling`), 5-table SQLite AB/BA `exp` ledger, `< 50`-line stable shim (`current/mindie_shim.py`), atomic CAS `pointers.json`, `.inuse`-guarded `<= 2`-generation GC, and macOS `.app` bundle detection for Antigravity and WorkBuddy.

---

## 2. Live Patrol Hardening Summary (`W2-PATROL-001..013`, `W3-PATROL-001..004`)

Live cross-generation patrols verified clean wheel venvs across Codex CLI and DSH against live Ascend clusters (`18` atomic cases `M01..M18` + `6` end-to-end scenarios `S01..S06`), closing all discovered product defects with permanent offline regression tests in `tests/live_patrol/test_patrol_regressions.py`:

- **Cluster & Remote Ops**: Aligned `mindie-machines/2` across host, container, and bound targets; wired pure-stdlib remote payloads across `check env`, `check checkpoint`, `dbg triage`, and `dbg slim-moe`; kept `host list` strictly read-only while adding `host migrate --dry-run`; exposed `--host-state-dir` across all `lease` subcommands.
- **Host Integrations & Doctor**: Fixed DSH `cordis.patch.yml` array schema, expanded `dsh` SemVer range, updated compiled `plugins/generated/dsh/index.mjs` `apply()` to return `void` for Cordis `safeCollect()`, and ensured stock `~/.dsh` profiles without a MindIE-Agent block report `not_installed` (`doctor` exits `0`).
- **Knowledge & MCP Hygiene**: Honored `MINDIE_KB_FEEDS_ROOT` without manual `kb sync`, tightened `token_budget.minimum: 256` and `intent="reference"` `@REV` guidance, and normalized invalid `node_prefix` values to return structured `invalid_argument` / `not_sent` / `failed` + `input_repair`.

---

## 3. Multi-Platform & Eight-Host Support Matrix

All 8 AI coding host surfaces (`7` zero-hook hosts + `codex` with 1 native 3 s `Interrupt` hook) are verified by [verify_host_surface.py](../scripts/verify_host_surface.py) and documented in [Multi-Platform Verification Runbook](verification-4machines.md):

- **macOS Apple Silicon (ARM64)**: `codex`, `dsh`, `cc`, `agy` (incl. `/Applications/Antigravity.app`), `wb` (incl. `/Applications/WorkBuddy.app`), `oc`, `kimi` + Node ESM DSH void `apply()` check.
- **WSL2 Ubuntu Linux (x86_64)**: `codex`, `cc`, `oc`, `kimi`, `omp` (OMP `G1–G4` hard gates), `dsh`, `agy` + WSL2 DrvFS `/mnt/c` SQLite `DrvFSUnsupportedError` (exit `10`) guard.
- **Windows 11 Native (x86_64, PowerShell)**: `wb` (WorkBuddy `>= 5.0.0`), `codex`, `cc`, `omp`, `agy` + Win11 SAC `< 50`-line signed-Python shim (`LockFileEx`) + nested Job Object (`KILL_ON_JOB_CLOSE` + `CREATE_NO_WINDOW`).
- **Ascend 910B (A2) / 910C (A3) / 950DT (A5) Cluster**: Remote SSH `npu-smi` probe, container inspect/bind, isolated `HostQueue` leases, remote zero-NPU preflight & debugging, and `535`-unit offline KB query.

---

## 4. Install, Upgrade & Verification Commands

### Fresh Install or Air-Gapped Bundle Install

```bash
# Preview install plan with 0 disk writes (< 30 ms)
python3 scripts/install.py --host auto --dry-run --json

# Online isolated install (or offline via --airgap --bundle-dir / --wheelhouse-dir)
sh install.sh --host auto
# sh install.sh --airgap --bundle-dir <bundle_dir> --host auto
```

### Atomic Upgrade, Rollback & Clean Uninstall

```bash
mindie-agent install --upgrade
mindie-agent update status --json
mindie-agent update rollback --json
mindie-agent uninstall --dry-run
```

### Isolated Wheel Verification & Release Gates

```bash
# Verify a built wheel on mac | wsl2 | win11 | ascend with zero host config writes
python3 scripts/verify_host_surface.py \
  --profile mac \
  --wheel <release_dir>/mindie_agent-0.2.0-py3-none-any.whl \
  --json

# Run R3 consumer gate, R7 isolated wheel smoke, and static CI gates
python3 scripts/release/check_r3_consumer.py --release-dir <release_dir>
python3 scripts/release/check_r7_wheel_smoke.py --wheel <release_dir>/mindie_agent-0.2.0-py3-none-any.whl
python3 scripts/ci/check_docs_and_agents.py && python3 scripts/ci/check_lf_eol.py
python3 scripts/ci/check_monorepo_isolation.py && python3 scripts/ci/check_enterprise_net_invariants.py
python3 scripts/ci/check_no_raw_kill0.py && python3 scripts/ci/check_win_no_window.py
```
