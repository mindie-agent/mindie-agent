# MindIE-Agent

MindIE-Agent is a single-package, zero-daemon AI engineering platform for **Huawei Ascend NPU** development, optimization, and operations (`Python >=3.11`, `MulanPSL-2.0`). It gives AI coding assistants and engineers a unified CLI and Model Context Protocol (MCP) gateway across **Ascend 910B (A2)**, **Ascend 910C (A3 dual-Die)**, and **Ascend 950DT (A5)** clusters.

- **Lightweight & Self-Contained**: Pure-Python `py3-none-any` wheel (`<= 12 MiB` compressed / `<= 45 MiB` unpacked) with only two runtime dependencies (`PyYAML>=6.0,<7`, `packaging>=24.0`) and `< 25 ms` CLI cold start.
- **Zero Local Daemons & Zero Control-Plane `torch`**: No background resident services, no OS cron/systemd units, and zero `torch`/`torch_npu` imports in the control plane.
- **8 Native AI Coding Host Integrations**: Silent, default-on progressive disclosure with zero pre-call session-binding gates across Codex CLI, Claude Code, Antigravity, Kimi CLI, OpenCode, DSH, WorkBuddy, and OMP—keeping MCP `tools/list` compact (`4.9–5.3 KiB`, `<= 6,500 B`) with zero intrusion on non-Ascend workspaces.
- **Local-First, Fail-Closed Security**: Defaults to `local-only` privacy, applies write-time redaction to local diagnostic rings, blocks destructive remote commands pre-SSH, and enforces fail-closed dual-layer redaction before any opt-in outbound sharing.

---

## Quickstart

### One-Step Isolated Install (Recommended)

The bootstrap installers create an isolated `.venv` slot under `$MINDIE_DATA_HOME`, write a non-generational `< 50`-line stable entry shim (`current/mindie_shim.py`), and register detected coding hosts without touching project environments.

**macOS / Linux / WSL2:**

```bash
# Preview the installation plan with strictly 0 disk writes (< 30 ms)
python3 scripts/install.py --host auto --dry-run

# Run the isolated installer directly from source or via install.sh
sh install.sh --host auto
# Or: python3 scripts/install.py --host auto
```

**Windows 11 (PowerShell 5.1+ / 7+):**

```powershell
# Preview plan with 0 disk writes
py -3.12 scripts/install.py --host auto --dry-run

# Run the isolated installer (signed python.exe, UTF-8 safe, zero console popups)
.\install.ps1 --host auto
```

### Offline & Air-Gapped Install

Use a pre-staged bundle or local wheelhouse and knowledge corpus with zero network access (see [Enterprise Network & Air-Gap Guide](docs/install/enterprise-network.md)):

```bash
# Offline install from a staged release bundle directory
sh install.sh --airgap --bundle-dir ./mindie-bundle --host auto

# Or pass wheelhouse and corpora paths explicitly
python3 scripts/install.py \
  --host auto \
  --wheelhouse-dir ./wheelhouse \
  --corpora ./corpora \
  --privacy local-only
```

### Standard Package Install & Lifecycle Management

```bash
# Install the wheel and configure detected hosts
pip install mindie-agent
mindie-agent install --host auto

# Read-only health audit (0 disk writes) and version check
mindie --version
mindie doctor

# Atomic slot upgrades, instant rollback, and clean removal
mindie install --upgrade
mindie update status
mindie update rollback
mindie uninstall
```

Both `mindie-agent` and the short alias `mindie` invoke the same lazy CLI router.

---

## 8 Native AI Coding Host Integrations

MindIE-Agent serves **11 resident MCP tools** (`kb_query`, `kb_explain`, and 9 remote NPU file/search/exec/job tools) from a single stdio server (`mindie-agent mcp serve`), automatically adapting tool names and schemas to each host's native dialect while keeping `tools/list` between `4,916 B` and `5,331 B` (`<= 6,500 B`). Standard `tools/call` requests succeed on the first call with zero prior hooks, zero `_meta` ceremony, and zero activation slash commands.

| Host | ID | Dialect Family | Hooks | Platform & Integration Highlights |
| --- | --- | --- | :---: | --- |
| **Codex CLI** | `codex` | `codex` | `1` (`Interrupt`, 3 s) | Native `openai.yaml` + enterprise env passthrough (`4,916 B` `tools/list`) |
| **Claude Code** | `cc` | `claude_wb` | `0` | `.claude-plugin` manifest + zero-hook silent `SKILL.md` (`5,056 B`) |
| **Antigravity** | `agy` | `agy` | `0` | Absolute shim path + macOS `/Applications/Antigravity.app` bundle detection (`5,060 B`) |
| **Kimi CLI** | `kimi` | `kimi` | `0` | Proxy-bypass loopback registration without mutating `installed.json` (`5,071 B`) |
| **OpenCode** | `oc` | `canonical` | `0` | ESM plugin (`index.mjs`) powered by zero-dep `@mindie-agent/host-js` (`5,331 B`) |
| **DSH** | `dsh` | `canonical` | `0` | Cordis YAML array patch + void `apply()` ESM loader (`5,331 B`) |
| **WorkBuddy** | `wb` | `claude_wb` | `0` | Multi-account transactional manifests + macOS `/Applications/WorkBuddy.app` detection (`5,056 B`) |
| **OMP** | `omp` | `canonical` | `0` | `./index.ts` extension via `omp plugin link`, `cache/update-state.json`, Win/POSIX safety gates (`5,331 B`) |

An optional `--surface workflow` MCP surface exposes one compact `mindie_workflow` tool (`439 B`) when explicit workflow orchestration over MCP is desired.

---

## Capabilities & CLI Matrix

| Component | CLI / MCP Surface | Key Capabilities |
| --- | --- | --- |
| **Remote NPU Ops** | `mindie remote` + 9 MCP tools | Atomic SSH/MDRP v2 file `read`/`write`/`edit`/`apply-patch`, `glob`/`grep`/`ls`, remote image readback, streaming `remote artifact` pull/push, handle-addressed background `job`s, and `< 0.2 ms` pre-SSH command safety guard blocking destructive root `rm`, `npu_reset`, `shutdown`, `reboot`, and `disk_format`. |
| **Cluster & Leases** | `mindie {host,probe,container,lease}` | Shared `~/.mindie/machines.json` registry (`host migrate` from legacy configs), Ascend A2 / A3 dual-Die / A5 (`npu-smi 25.6.rc3` & `26.2.0+`) hardware probing, 1-RTT container create/bind/reuse, and daemonless `HostQueue` HBM/compile/gang leases with monotonic fence tokens and isolated `--host-state-dir`. |
| **Profiler & ABI** | `mindie profiler` (`prof`) | Controlled `msprof` and fork-safe CANN 9.3 capture shim, Zero-Raw-Pull in-place SQLite `export-raw` / `analyze` with DP>1 rank disambiguation, zero-CANN-header ABI inspection (`inspect-op-abi --version <V> --list` over the 181-entry `mindie-op-abi-registry/3` across CANN `8.0–9.3`), `repro-op --from-trace` with hardware-aware L2 cache flushing (incl. A5 128 MiB L2), and unified `AbiInvocationSpec` shape/dtype/format/attribute derivation. |
| **Debugger & Preflight** | `mindie dbg` (`debug`), `mindie check` | `O(1)` zero-`torch` `decode-code` (28 CANN codes incl. `EI0006`/`ERR99999` + 14 RTS codes), streaming CANN/`plog` `triage`, `StorageGraph`, `ACLGraph` capture/replay guard, `fp32_reference` + `LockstepDiffer`, `MemoryWatchpoint`, zero-pickle `Safe Capsule v2` (`mindie-capsule/2`), `slim-moe`, and zero-NPU 8-byte `safetensors` checkpoint & HCCL/SHM preflight (`check`). |
| **Graded Knowledge** | `mindie kb` + `kb_query`, `kb_explain` | Unified `mindie-corpus/3` (**535** L1–L4 graded Ascend engineering units, **117** evidence files), sub-millisecond local retrieval with `known_refs` deduplication and `token_budget`, offline bundle `kb sync`, active `kb distill`, and fail-closed 2-layer redaction (`redact_local` + `gitleaks >= 8.30.1`). |
| **Performance Modeling** | `mindie sim` | Pure-CPU, zero-device-context Ascend performance modeling, hardware/model catalog, SLA and PD-disaggregation deployment solver, 4D efficiency decomposition, and candidate screening. |
| **Workflows & Experiments** | `mindie workflow` (`wf`), `mindie exp` | Crash-recoverable SQLite-backed engineering campaigns (`profile-capture`, `calibrate-stack`, `model-advisor`, `model-ceiling`, `status`/`list`/`inspect`/`resume`/`reconcile`/`abort`), scientific `exp` AB/BA experiment ledger with stagnation detection, and POSIX `/bin/sh` workload offloading (`T0–T3`). |
| **Diagnostics & DFX** | `mindie diag`, `mindie dfx` | Write-time-redacted `4 × 1 MiB` non-blocking JSONL fault ring, `<= 1 MiB` redacted offline support bundles (`diag bundle`), orphan-FD-safe `diag prune`, read-only phase waterfall (`diag trace`/`slow`), live progress inspection (`dfx status`), and opt-in `diag report` (`local-only` by default). |
| **Shared Contracts** | `mindie_agent.contracts` | Stdlib-only frozen contracts shared across domains: unified `AbiInvocationSpec` IR (`154` templates across `10` Ascend operator ecosystems), `ascend_smi`, `calibration_custody`, and `HostQueue` wire schemas. |

---

## Security & Privacy Posture

- **Privacy by Default**: Initializes `$MINDIE_CONFIG_HOME/privacy.json` to `local-only`; outbound diagnostic reporting and knowledge publishing require explicit opt-in via `mindie sharing set`.
- **Write-Time & Outbound Redaction**: Every local fault-ring record is sanitized before disk write via `core.redact.redact_local` (covering private keys, JWTs, SSH IPv4 addresses, cloud tokens, and CJK credential markers), and outbound exports pass through a fail-closed dual-layer gate requiring `gitleaks >= 8.30.1`.
- **Pre-SSH Safety Guard**: Blocks unconfirmed destructive operations (`npu_reset`, `shutdown`, `reboot`, `disk_format`, and protected root `rm` targets) in `< 0.2 ms` before any SSH command is sent.

See [Privacy & Security Architecture](docs/privacy-and-security.md) for the complete threat model and guarantees.

---

## Documentation

- [Architecture & Package Boundaries](docs/architecture.md) — Single-package acyclic layering, stdlib-only `contracts/`, lazy engine `integrations/`, ABI registry, and workflows.
- [CLI, MCP Gateway & Knowledge Reference](docs/cli-and-mcp.md) — 11 resident MCP tools, 5 dialect adapter families, all 22 canonical CLI subcommands, exit codes, and the 535-unit corpus.
- [Install, Atomic Updates & 8-Host Integrations](docs/install-and-update.md) — Bootstrap installers, `< 50`-line stable shim, atomic CAS slot switching, `.inuse` GC, and 8-host integration details.
- [Enterprise Network & Air-Gap Guide](docs/install/enterprise-network.md) — Corporate proxies, custom CA bundles, TLS verification policy, and fully offline bundles.
- [Multi-Platform & Eight-Host Verification Runbook](docs/verification-4machines.md) — Isolated verification across macOS Apple Silicon, WSL2 Ubuntu, Windows 11 PowerShell, and Ascend clusters.
- [Privacy & Security Architecture](docs/privacy-and-security.md) — Consent tiers, write-time & dual-layer redaction, Safe Capsule v2, SQLite WAL/DrvFS protection, and SSH safety policy.
- [Release Process & CI Gates](docs/release-process.md) — Wheel ceilings, `build_release.py`, `R3`/`R7` gates, static CI checks, and contribution discipline.
- [Cross-Generation Live Patrol Matrix](docs/patrol-matrix.md) — Atomic and end-to-end live host verification cases and regression ledger.
- [Release Notes (`v0.2.0-rc1`)](docs/release-notes-v0.2.0-rc1.md) — Feature summary, patrol closure, and upgrade commands.
- [AI-Agent Operating Charter](AGENTS.md) — Contributor and agent invariants.

---

## 🛠️ 贡献指南

欢迎提交 Issue、PR 或补充新的领域 Skills。完整流程、开发自检与各类贡献指引见 《[贡献指南](docs/zh/contributing/contributing.md)》。

## ⚖️ 相关说明

🔹 《[版本说明](docs/zh/release_notes.md)》<br>
🔹 《[许可证声明](docs/zh/legal/license_notice.md)》<br>
🔹 《[安全声明](docs/zh/legal/SECURITY.md)》<br>
🔹 《[免责声明](docs/zh/legal/disclaimer.md)》

---

## License

MindIE-Agent is licensed under the [Mulan Permissive Software License, Version 2 (MulanPSL-2.0)](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party license attributions.
