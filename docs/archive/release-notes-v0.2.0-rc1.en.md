> **Status**: Archived
> **Superseded-By**: [`docs/releases/v0.2.0.en.md`](../releases/v0.2.0.en.md)
> **Archived-At**: `2026-12-02`
> **Context**: Historical pre-release milestone notes for `v0.2.0-rc1`, superseded by the finalized `v0.2.0` release notes with locked Ascend silicon verification results.

# MindIE-Agent `v0.2.0-rc1` Release Notes (Archived)

[简体中文](./release-notes-v0.2.0-rc1.md) | **English** · [Final `v0.2.0` Notes](../releases/v0.2.0.en.md) · [Docs Home](../README.en.md) · [Architecture](../architecture.en.md) · [CLI & MCP](../cli-and-mcp.en.md) · [Install & Update](../install-and-update.en.md) · [Verification](../verification.en.md)

`v0.2.0-rc1` unifies MindIE-Agent into a **single-package, zero-daemon, zero-control-plane-`torch`** Agent-Native AI Infrastructure Platform for Huawei Ascend (`Python >= 3.11`, `MulanPSL-2.0`), supporting **Ascend 910B (A2)**, **Ascend 910C (A3 dual-Die)**, and **Ascend 950DT (A5)** across **4 workstation operating systems** and **8 AI coding hosts**.

- **Core Guides**: [System Architecture](../architecture.en.md) · [CLI & MCP Reference](../cli-and-mcp.en.md) · [Glossary](../glossary.en.md)
- **Deployment & Security**: [Install & Update](../install-and-update.en.md) · [Enterprise & Air-Gap Guide](../install/enterprise-network.en.md) · [Privacy & Security](../privacy-and-security.en.md)
- **Verification & Releases**: [Verification Methodology](../verification.en.md) · [Release Process & Gates](../release-process.en.md)

---

## Architectural Evolution & Capability Highlights

- **Single-Package Wheel & Two-Dependency Ceiling**: Consolidates the entire platform into one `py3-none-any` wheel (`<= 12 MiB` compressed) with strictly two runtime dependencies (`PyYAML>=6.0,<7` and `packaging>=24.0`), bundling `plugins/ssot.yaml`, zero-dependency `@mindie-agent/host-js`, and on-demand engineering skills.
- **Zero-Binding 11-Tool MCP Gateway & Bounded Sim Workflow**: Works on the first turn with zero activation commands or session-binding hooks, featuring 5 pure-function host-dialect adapter families (`canonical`, `claude_wb`, `agy`, `codex`, `kimi`) within `tools/list <= 6,500 B`. Opt-in `--surface workflow` (`mindie_workflow`, `445 B`) supports bounded causal simulation (`budget_s <= 610 s` watchdog, `<= 8,192 B` JSON-RPC cap, SHA-256 verified `4,096 B` Base64 `read_artifact` chunking, and optional `notifications/progress` heartbeats). A bounded daemon-thread pool and `5 s` channel-check deadline guarantee instant, hang-free `stdin` EOF exit.
- **Instant 22-Subcommand Lazy CLI (`mindie` / `mindie-agent`)**: Cold-starts in `< 25 ms` on POSIX (`< 50 ms` on Windows) with minimal top-level stdlib imports, unified `mindie.result/1` envelopes (`<= 16,384 B` spill threshold / `--stdout-only` read-only zero-spill), unified exit codes (`0/1/2/3/4/10/11/130`), and `--schema` introspection.
- **One-Sentence Remote NPU Ops & Daemonless Cluster Coordination**: Provides SSH file/edit/patch (strict `realpath` sandbox containment), search, split-stream subreaper background jobs, streaming `remote artifact` transfers blocking Zip-Slip backslashes, Windows drive paths, symlinks, and **Windows 11 NTFS junctions**, plus a `< 0.2 ms` pre-SSH command guard. Supports A2 / A3 dual-Die / A5 topology probing, colon-delimited `cann:<version>` image recognition, 1-RTT container reuse, and `HostQueue` leases enforcing **3-tier NPU health admission (`OK > Warning > Alarm` admissible, `Critical/Fault/Error/Offline` hard-rejected)** and fail-closed TTL checks.
- **Four-Tier Graded Knowledge Engine (`535` Units / `117` Evidence Files)**: Covers 9 Ascend domains (`vllm-ascend`, `operators`, distributed inference, and more) with sub-millisecond local `kb_query` / `kb_explain`, direct read-only `MINDIE_KB_FEEDS_ROOT` lookup, private `kb distill`, and fail-closed dual-layer redaction (`redact_local` + `gitleaks >= 8.30.1`).
- **Five-Layer Causal Simulator, Host Safety & In-Place Streaming Profiler**: Pure-CPU `mindie sim` (46 model configs + 5 workload profiles; structured prefix-cache profiles replacing retired scalar `--prefix-hit-rate`) provides default bilingual exports (`--lang both|en|zh` -> `*_en.xlsx`, `*_zh.xlsx`, zero-CDN interactive `.html`, 2-Tier `trace_view.json`, `< 8 KB` `agent_brief.json` published atomically via `.runs/<run_id>/`), **Pre-Flight ETA Admission** (`local_compute_insufficient` / `offload_recommended`, exit `3`, `--allow-slow-local` / `--budget-s` / `MINDIE_SIM_BUDGET_S`), **`BoundedMapPool` v2** (`<= 16 GiB`/swap caps + `<= 2 s` zero-orphan cleanup via macOS `kqueue` / Win32 Job / Linux `PR_SET_PDEATHSIG`+`pidfd`), and `stderr`-only `mindie-sim-heartbeat/1` frames (`0` stdout contamination). `mindie profiler` delivers clean MSPTI teardown before `aclFinalize`, strictly read-only single-statement `sql` guards, macOS `/var` verified symlink safe-anchoring, UTF-8 BOM/CRLF tolerance, headerless ABI lookup, and cold-L2 repro generation.
- **Zero-Context Preflight, Fault Triage & Safe Capsule v2**: Combines 8-byte `safetensors` checkpoint preflight (`mindie check`), `O(1)` CANN/RTS error decoding and streaming remote `plog` triage (`mindie dbg`), **Zero-Pickle Debug Capsule (`mindie-capsule/2`)**, and a write-redacted `4 × 1 MiB` local fault ring with 7-day `pending` expiry (`mindie diag`).
- **Resumable Workflows, Experiment Ledger & Dual-Slot Atomic Lifecycle**: `workflow model-ceiling` supports `--budget-s` / `--allow-slow-local` and partial resume receipts; `model-advisor` runs zero-NPU checkpoint sizing and launch bundle publishing; `exp` maps missing IDs to structured `EXPERIMENT_NOT_FOUND`. Installer/updater hardening includes `.inuse` GC + CAS slot switching, `--channel-url` credential/token scrubbing, `http`/`https`-only openers, corrupt `pointers.json` resilience in read-only `mindie doctor`, and Win32 NTFS transient atomic I/O retries.

---

## Multi-Platform & Live Cluster Hardening

End-to-end **Multi-Platform & Live Cluster Verification** across clean virtual environments, AI coding hosts, and live Ascend servers hardened key operational workflows, with permanent offline regression coverage:

- **Cluster Routing & Remote Primitives**: Unified host, container, and bound-target addressing in `machines.json`; wired pure-stdlib remote execution across `check env`, `check checkpoint`, `dbg triage`, and `dbg slim-moe`; kept `host list` strictly read-only alongside `host migrate --dry-run`; exposed `--host-state-dir` across all `lease` subcommands.
- **Eight-Host Registration & Read-Only Health Checks**: Hardened DSH Cordis plugin compatibility, Kimi CLI static MCP JSON & skills registration, and macOS `.app` bundle discovery while ensuring clean hosts without MindIE-Agent report `not_installed` (`mindie doctor` exits `0`).
- **Knowledge Lookup & Self-Repair Hints**: Enabled direct `MINDIE_KB_FEEDS_ROOT` lookup without manual `kb sync`, enforced `token_budget >= 256` and `@REV` pinning guidance on `intent="reference"`, and standardized `input_repair` hints on invalid inputs.

---

## Cross-Platform & Eight-Host Support Matrix

All 8 AI coding host integrations (`7` zero-hook hosts + `codex` with 1 native 3s `Interrupt` hook) are verified by [verify_host_surface.py](../../scripts/verify_host_surface.py) and documented in [Multi-Platform & Live Cluster Verification](../verification.en.md):

- **macOS (Apple Silicon ARM64 / Intel)**: `codex`, `dsh`, `cc`, `agy` (including `/Applications/Antigravity.app`), `wb` (including `/Applications/WorkBuddy.app`), `oc`, and `kimi`, with `kqueue` `<= 2 s` zero-orphan cleanup and `/var`/`/tmp`/`/etc` verified symlink safe-anchoring.
- **WSL2 Ubuntu Linux (x86_64)**: `codex`, `cc`, `oc`, `kimi`, `omp`, `dsh`, and `agy`, including proactive WSL2 DrvFS `/mnt/c` refusal (`DRVFS_UNSUPPORTED`, exit `10`) and `PR_SET_PDEATHSIG` + `pidfd` process supervision.
- **Windows 11 Native (x86_64 PowerShell)**: `wb` (`>= 5.0.0`), `codex`, `cc`, `omp`, and `agy`, backed by signed-Python resolution, `LockFileEx` slot leases, nested Win32 Job Objects, NTFS junction confinement, and NTFS transient retries.
- **Ascend 910B (A2) / 910C (A3) / 950DT (A5) Clusters**: Parallel SSH `npu-smi` probing, 3-tier health admission (`OK > Warning > Alarm`), container inspect/bind, isolated `HostQueue` leases, remote zero-NPU preflight & fault triage, and offline `535`-unit KB retrieval.

---

## Live Ascend Accuracy, Physical Lower-Bound & Multi-Topology Ranking Summary

> Final locked Ascend A2 / A3 / A5 real-silicon accuracy, `L*` physical lower-bound, four-layer reconciliation, and multi-topology ranking tables are published in **[`docs/releases/v0.2.0.en.md`](../releases/v0.2.0.en.md)** and **[`docs/verification.en.md`](../verification.en.md)**.

---

## Quick Install, Upgrade & Verification Commands

### Fresh Install or Air-Gapped Bundle Install

```bash
# 1. Preview install plan with 0 disk writes
python3 scripts/install.py --host auto --dry-run --json

# 2. Online isolated install (or offline via --airgap --bundle-dir)
sh install.sh --host auto
# sh install.sh --airgap --bundle-dir <bundle_dir> --host auto
```

### Atomic Upgrade, Rollback & Clean Uninstall

```bash
mindie update status --json
mindie update apply
mindie update rollback --json
mindie uninstall --dry-run
```

### Isolated Wheel Verification & Pre-Release Gates

```bash
# Verify a built wheel on mac | wsl2 | win11 | ascend with 0 writes to real host configs
python3 scripts/verify_host_surface.py \
  --profile mac \
  --wheel <release_dir>/wheelhouse/mindie_agent-0.2.0-py3-none-any.whl \
  --json

# Run Consumer Contract Gate, Isolated Wheel Smoke Gate, and unified static CI gates
python3 scripts/release/check_r3_consumer.py --release-dir <release_dir>
python3 scripts/release/check_r7_wheel_smoke.py \
  --wheel <release_dir>/wheelhouse/mindie_agent-0.2.0-py3-none-any.whl
python3 scripts/ci/pre_gate_check.py
```
