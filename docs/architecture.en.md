# MindIE-Agent System Architecture

[简体中文](./architecture.md) · [Documentation Hub](./README.en.md) · [Agent Integration](./architecture/agent-integration.en.md) · [Causal Simulator Architecture](./architecture/mindie-sim.en.md) · [CLI & MCP Reference](./cli-and-mcp.en.md) · [Glossary](./glossary.en.md)

**MindIE-Agent** is the **Agent-Native AI Infrastructure Platform for Huawei Ascend NPUs**. It connects nine mainstream AI coding hosts (**Claude Code**, **OpenAI Codex CLI**, **Google Antigravity**, **Kimi CLI**, **OpenCode**, **DSH**, **WorkBuddy**, **OMP**, and **ZCode**) alongside human developer terminals to a unified Ascend systems engineering substrate—built for **0-day model bring-up, full-stack performance simulation & live tuning, and zero-contamination fault & precision root-cause diagnosis**.

Packaged as a single pure-Python distribution (`mindie_agent/`, `Python >= 3.11`, licensed under `MulanPSL-2.0`) with zero resident background daemons and zero control-plane `torch` / `torch_npu` dependencies, the platform combines three foundational capabilities:
1. **Collective Ascend Engineering Memory**: **Four-Tier Graded Knowledge Units** capture hardware axioms, troubleshooting SOPs, end-to-end workflows, and verified optimization patterns so coding agents reason from Ascend-native constraints by default;
2. **One-Sentence Remote NPU Operations**: **Zero-Binding MCP Invocation** and the **Daemonless Device Lease Queue (`HostQueue`)** unify cluster discovery, container reuse, remote file patching, managed long-running jobs, and multi-device exclusivity;
3. **Full-Loop Performance & Reliability Intelligence**: Evaluate parallel topologies and latency SLAs on pure CPU via the **Five-Layer Causal Modeling Pipeline** before spending a single NPU hour, then transition seamlessly to **Remote In-Place Streaming Analysis** over live `msprof` captures and zero-context fault/precision diagnosis.

---

## 1. Platform Vision & End-to-End Ascend Engineering Loop

In day-to-day Ascend inference and operator development, engineering velocity breaks down when domain knowledge is tribal, remote cluster workflows require manual context-switching, and every tuning hypothesis burns expensive multi-node NPU time. MindIE-Agent turns fragmented manual steps—searching docs, SSH-ing into containers, coordinating NPU cards, running benchmarks, inspecting `msprof` traces, and triaging CANN logs—into one closed, reproducible loop:

```mermaid
flowchart LR
    DEV["Developer / 9 AI Coding Hosts"] --> GW["Zero-Binding MCP Gateway & Lazy CLI"]
    GW --> KB["1. Engineering Memory Lookup (kb_query / kb_explain)"]
    KB --> SIM["2. Pre-Silicon Causal Simulation & Sizing (sim / check checkpoint)"]
    SIM --> COORD["3. Cluster Probing & Device Leases (coord / HostQueue)"]
    COORD --> REM["4. Remote Patching & Managed Jobs (remote)"]
    REM --> PROF["5. In-Place Streaming Profiling & Triage (profiler / debugger)"]
    PROF --> EXP["6. Experiment Ledger & Knowledge Distillation (exp / kb distill)"]
    EXP -. "Distill verified patterns" .-> KB
```

| Engineering Scenario | Traditional Bottleneck | MindIE-Agent Closed-Loop Architecture |
| --- | --- | --- |
| **0-Day Model Bring-Up** | Coding agents hallucinate CUDA-specific APIs; tensor sharding, RoPE/MLA operator constraints, and `safetensors` memory footprint are discovered via slow trial-and-error crashes | Query Hardware & Software Axioms (`L1`) via `kb_query`, run zero-NPU 8-byte header validation via `check checkpoint`, and isolate the exact first divergent layer using **Zero-Pickle Debug Capsules (Safe Capsule v2)** and lockstep trace comparison |
| **Performance Tuning & Capacity Sizing** | Blindly sweeping TP/DP/EP or speculative decoding flags ties up multi-node NPU clusters for hours without separating straggler cards, fabric contention, or compute/memory bottlenecks | Screen parallel topologies and Prefill-Decode (`PD`) disaggregation ratios on pure CPU via the **Unified Prediction Spine** (`sim`); block duplicate or infeasible trials upfront via `exp gate`; analyze live `msprof` databases in place via `profiler` and record paired AB/BA verdicts in `exp` |
| **Runtime Fault & Hang Diagnosis** | Thousands of CANN `plog` lines and cascading HCCL timeouts obscure the root cause, while ad-hoc SSH debugging risks polluting device state or leaving orphan processes | Decode CANN/RTS error codes and stream-triage remote logs in constant memory via `debugger` with zero device context; reclaim process trees and device leases deterministically on cancellation or disconnect |

---

## 2. Single-Package Acyclic Architecture & Module Boundaries

MindIE-Agent ships as a single pure-Python wheel whose runtime third-party dependencies are strictly bounded to `PyYAML>=6.0,<7` and `packaging>=24.0`. Inside `mindie_agent/`, modules form a strict **Single-Package Acyclic Architecture**, mechanically enforced on every commit by `scripts/ci/check_monorepo_isolation.py` for both import directionality and production-entrypoint reachability:

```mermaid
flowchart TD
    subgraph SURFACES["Client & Protocol Surfaces"]
        CLI["cli (22 canonical subcommands, sub-25ms lazy router, mindie-agent / mindie)"]
        MCP["mcp (single stdio concurrent gateway, 11 default tools + opt-in workflow surface)"]
        INS["install + plugins/ssot.yaml + mindie-host-js (9-host single-source integration)"]
    end

    subgraph ORCH["Orchestration & Cross-Engine Integration"]
        WFL["workflows (resumable stack calibration: calibrate-stack)"]
        EXP["exp (SQLite scientific experiment ledger & 4-stage AB/BA verification gates)"]
        INT["integrations (sole cross-engine bridge, lazy call-site imports only)"]
    end

    subgraph ENGINES["Isolated Engines"]
        PROF["profiler (controlled capture, remote in-place streaming analysis, op-ABI registry, repro-op)"]
        SIM["sim (five-layer causal modeling pipeline, hardware/model catalogs, SLA solvers, read-only export)"]
        KRN["kernel (MegaKernel scaffold/motifs/build/diagnose/ablate/sanitize/verify/overlay & target_kit)"]
    end

    subgraph SERVICES["Domain Services"]
        REM["remote (SSH pool, MDRP v2 RPC, remote file/patch/job ops, destructive command guard)"]
        CRD["coord (machines.json inventory, A2/A3/A5 topology probe, container reuse, HostQueue leases)"]
        KB["knowledge (four-tier graded knowledge index, condition matching, token budgeting, distill & sync)"]
        DIAG["diagnostics (4x1 MiB write-redacted fault ring, opt-in outbox, redacted offline bundle)"]
        CHK["check (zero-NPU safetensors header preflight & HCCL/SHM runtime checks)"]
        DBG["debugger (zero-context error decode & streaming triage, ACLGraph guard, Safe Capsule v2)"]
        OFF["offload (four-tier adaptive workload router, local RAM circuit breaker, remote POSIX runner)"]
    end

    subgraph FOUNDATION["Shared Foundation"]
        CORE["core (owned subprocesses, SQLite WAL gatekeeper, enterprise TLS/proxy, atomic I/O, redaction, consent)"]
        CT["contracts (stdlib-only frozen contracts: AbiInvocationSpec, silicon topology, sim & calibration IR)"]
    end

    CLI --> SERVICES
    CLI --> ORCH
    CLI --> INS
    MCP --> REM
    MCP --> KB
    MCP -. "opt-in --surface workflow" .-> WFL
    INS --> MCP
    INS --> CORE

    WFL --> SERVICES
    WFL --> EXP
    WFL --> INT
    EXP --> SERVICES
    EXP --> INT
    INT --> SERVICES
    INT -. "lazy inside call site" .-> PROF
    INT -. "lazy inside call site" .-> SIM
    INT -. "lazy inside call site" .-> KRN

    CRD --> REM
    DIAG --> REM
    CHK --> REM
    DBG --> REM
    OFF --> REM
    OFF --> CRD

    SERVICES --> CORE
    SERVICES --> CT
    PROF --> CORE
    PROF --> CT
    SIM --> CORE
    SIM --> CT
    KRN --> CORE
    KRN --> CT
    CORE --> CT
```

### Layer Responsibilities & Architectural Invariants

| Layer | Subpackages (`mindie_agent/<pkg>`) | Owned Scope & Hard Boundary Rules |
| --- | --- | --- |
| **Shared Foundation** | `contracts/`, `core/` | `contracts/` imports **Python stdlib only**, defining the unified operator C-ABI invocation IR (`AbiInvocationSpec` across 10 Ascend operator ecosystems and 423 signature templates, including `contracts/abi_registry/cann_extended_ops.py` and `symbols.py`), `Ascend 910B (A2)` / `Ascend 910C (A3)` dual-Die / `Ascend 950DT (A5)` topology models, and immutable cross-module schemas. `core/` owns the sole subprocess supervisor (`core.process` with cross-OS zero-orphan teardown, Linux `/proc` exit-race safety, and `SYS_pidfd_open=434` fallback), SQLite gatekeeper (`core.sqlite` with lock-free WAL check & `SQLITE_BUSY` retry), atomic I/O (`core.io` with bounded Win32 NTFS transient retries), strict `http/https`-only enterprise proxy/CA/TLS policy (`core.net`), dual-layer redaction (`core.redact`), and consent engine (`core.consent`), with zero upward imports. |
| **Domain Services** | `remote/`, `coord/`, `knowledge/`, `diagnostics/`, `check/`, `debugger/`, `offload/` | Import only the foundation and declared horizontal edges (`coord` / `diagnostics` / `check` / `debugger` -> `remote`; `offload` -> `remote, coord`). Own SSH transport & path/command safety, daemonless cluster coordination, **Four-Tier Graded Knowledge Units**, self-diagnostics, zero-NPU preflight checks, target-workload debugging, and adaptive workload routing. |
| **Isolated Engines** | `profiler/`, `sim/`, `kernel/` | Import only `contracts/`, `core/`, and themselves—**zero direct imports across engines**. `profiler/` and `sim/` align cleanly through shared stdlib contracts (`AbiInvocationSpec`, model structure schemas, and calibration custody receipts); `kernel/` provides model/trace-driven MegaKernel work orders (`scaffold`), clean-room starter motifs (`init`), Direct-ELF/shared/5-PIPE ablation builds (`build`), fault-PC & BIU diagnostics (`diagnose`), timeout-isolated `mssanitizer` (`sanitize`), universal/ELF verification gates (`verify`), zero-invasion symlink overlays (`overlay`), and packaged target-side harnesses `target_kit/` + `native/` (lazily importing `torch`/`torch_npu` strictly inside target NPU entrypoints). Inside `sim/`, `ir/stack_protocol.py` decouples core causal physics (including `L1_WORKLOAD` and `PlacedRecurrentLeaf`) from outer serving-stack adapters, verified mechanically by `scripts/ci/sim/check_arch_governance.py` (`AG015`) and `scripts/ci/check_release_host_safety.py`. For simulator internals, see [Causal Performance Simulator Architecture](./architecture/mindie-sim.en.md). |
| **Orchestration & Integration** | `integrations/`, `exp/`, `workflows/` | `integrations/` is the sole cross-engine bridge and MUST import `profiler` and `sim` lazily inside function bodies so everyday CLI/MCP startup never loads heavy analytical modules; `exp/` enforces `.so` SHA-256 provenance and 4-stage AB/BA statistical gates; `workflows/` provides crash-recoverable `SQLite WAL` resumption and SHA-256 bundle sealing specifically for long-running hardware stack calibration (`calibrate-stack`), while stateless multi-SKU / PD-vs-colocated Pareto sizing (`sim ceiling`) and zero-NPU checkpoint sizing (`check checkpoint`) live directly on composable atomic commands. |
| **Client & Protocol Surfaces** | `cli/`, `mcp/`, `install/` (with `plugins/ssot.yaml` & `packages/mindie-host-js/`) | `cli/main.py` imports only `importlib`, `os`, and `sys` at top level (`< 25 ms` cold start); `mcp/` runs a concurrent stdio server with daemon pools for instant EOF exit, five pure-function host-dialect adapters, and bounded `mindie_workflow` Sim & `read_artifact` support; `install/` compiles host manifests and the stable entry shim from a single source of truth. For host details, see [AI-Agent Integration Architecture](./architecture/agent-integration.en.md). |

---

## 3. Core Control Flows, Data Flows & Adaptive Offloading

### 3.1 Remote NPU Coordination & Daemonless Device Leases

When an AI agent or developer runs remote verification, trace capture, or multi-card benchmarks, `mcp`/`cli`, `coord`, `remote`, and target Ascend servers coordinate hardware exclusivity and process supervision **without installing any resident daemon on remote nodes**:

```mermaid
sequenceDiagram
    participant User as "AI Agent / Developer CLI"
    participant Entry as "MCP Gateway / mindie-agent CLI"
    participant Coord as "coord (Cluster Probe & Leases)"
    participant Guard as "remote (SSH Pool & Safety Guard)"
    participant Host as "Remote Ascend Host / Container (HostQueue)"

    User->>Entry: Probe idle NPUs and launch benchmark workload
    Entry->>Coord: Resolve machines.json & cached topology (A2 / A3 dual-Die / A5)
    Coord->>Guard: Open managed SSH channel
    Guard->>Host: Acquire atomic HostQueue lease (issue lease_id + monotonic fence_token)
    Host-->>Coord: Return isolated physical NPU/Die mapping & port lease
    Entry->>Guard: Dispatch remote command (screened by <0.2ms lexical safety guard)
    Guard->>Host: Spawn subreaper-managed background job + incremental log stream
    Host-->>Entry: Stream compact progress/summaries (large traces analyzed in place)
    Entry->>Host: Release lease & process tree via lease_id + fence_token on exit/cancel
```

- **Topology-Aware Placement & 3-Tier NPU Health Policy**: `coord` natively models `Ascend 910B (A2)`, `Ascend 910C (A3)` dual-Die sibling affinity, `Ascend 950DT (A5)` topologies, and colon-delimited official `cann:<version>` image references. Device admission follows a **3-tier health policy (`OK > Warning > Alarm`)**—preferring `OK` dies, admitting `Warning` and non-fatal `Alarm` dies (e.g., benign optical/sensor alerts) with non-blocking `health_warnings`, and rejecting `Critical` / `Fault` / `Error` / `Offline` / `Fail` dies fail-closed (`lease_devices_unhealthy`).
- **Daemonless Device Lease Queue (`HostQueue`)**: Remote hosts coordinate NPU cards, HBM budgets, concurrent compile slots, and port leases through a self-contained transactional payload guarded by a **Monotonic Fence Token**, rejecting non-positive/non-finite TTLs and unsatisfiable HBM/device requests before insertion—preventing stale clients from clobbering reassigned hardware after network reconnects.
- **Remote In-Place Streaming Analysis**: Multi-gigabyte `msprof` SQLite/CSV trace directories and hundred-gigabyte model checkpoints stay on the remote server. `profiler` (enforcing single read-only `SELECT/WITH/EXPLAIN/VALUES` statements under `mode=ro` + `PRAGMA query_only=ON`, UTF-8 BOM/CRLF tolerance, verified macOS `/var`/`/tmp`/`/etc -> /private/*` symlink safe-anchoring in `atomic_io`, and clean MSPTI disarm before `aclFinalize`) and `check` (8-byte `safetensors` header streaming) compute findings in place, returning compact KB-scale structured summaries.

### 3.2 Four-Tier Adaptive Workload Offloading (`T0–T3`) & Host Safety Guardrails

Developers frequently run AI coding agents on lightweight macOS, Windows 11, or WSL2 laptops while heavy compute resides on remote Linux Ascend servers. `mindie_agent/offload/` and the simulator pre-flight advisor combine workload profiles, cgroup-aware RAM/swap telemetry, and C11 readiness to route tasks deterministically across **Four-Tier Adaptive Workload Offloading (`T0–T3`)**:
- **`T0` Local Instant CPU**: Schema inspection, knowledge snapshot queries (`< 1.5 ms`), CANN error-code decoding, and lightweight single-step checks execute immediately in local memory;
- **`T1` Compiled CPU Acceleration & Pre-Flight Host Safety**: Large parallel-grid sweeps, discrete-event causal simulation, and Pareto sizing leverage the C11 arena accelerator (`engine-arena/2`) locally or on remote CPU servers. Before heavy sweeps, **Pre-Flight ETA Admission** halts slow unaccelerated/constrained local runs (`> 120 s` or `critical` memory pressure) with exit code `3` (`local_compute_insufficient` / `offload_recommended`, overrideable via `--allow-slow-local` / `--budget-s`), while **`BoundedMapPool` v2** enforces `<= 16 GiB`/swap worker caps and **`<= 2 s` deterministic zero-orphan cleanup** via macOS `kqueue`, Win32 Job Objects, and Linux `PR_SET_PDEATHSIG` + `pidfd`, emitting progress frames (`mindie-sim-heartbeat/1`) strictly to `stderr` (`0` stdout contamination);
- **`T2` Remote In-Place Streaming**: Checkpoint header audits, `plog` log triage, and `msprof` trace aggregation dispatch over a 1-RTT POSIX `/bin/sh` channel to stream data directly where it lives;
- **`T3` Remote Leased NPU Execution**: Standalone operator reproduction (`repro-op`), live `msprof` capture, silicon calibration (`calibrate-stack`), and paired AB/BA benchmarks require an active `HostQueue` lease before touching physical NPUs.

---

## 4. Zero-Daemon Lifecycle & Dual-Slot Atomic Upgrades

MindIE-Agent enforces a **strictly zero-daemon local footprint**: installation registers zero `systemd` units, zero macOS `launchd` agents, zero Windows Scheduled Tasks, and zero background polling processes. Processes exist strictly for the duration of a CLI command or an active host-spawned `mcp serve` stdio session.

### 4.1 Non-Generational Stable Entry Shim & Dual-Slot CAS Switching

To ensure runtime upgrades never rewrite configuration files across eight coding hosts or disrupt active agent sessions, `mindie_agent/install/` decouples the **host-facing entry path** from **immutable versioned runtime slots**:

```mermaid
flowchart LR
    HOSTS["9 Host MCP Configs & PATH CLI Wrappers"] --> SHIM["Stable Entry Shim ($MINDIE_DATA_HOME/current/mindie_shim.py, <50L stdlib)"]
    SHIM --> PTR["Atomic Pointer File (runtime/pointers.json: current / previous)"]
    PTR --> CUR["Active Runtime Slot (runtimes/<slot-B>/.venv + .inuse shared lock)"]
    PTR -. "Transparent fallback if active slot fails" .-> PREV["Rollback Slot (runtimes/<slot-A>/.venv + .inuse shared lock)"]
    UPD["Atomic Updater (mindie-agent update)"] -. "Stage candidate slot & CAS-flip pointers" .-> PTR
    UPD -. "Retire unlocked old slots" .-> TRASH["Retirement Staging (runtime/.trash/)"]
```

1. **Stable Entry Shim**: Every host configuration permanently targets `$MINDIE_DATA_HOME/current/mindie_shim.py` (`< 50` lines of pure Python stdlib emitting **zero `stdout` bytes** to keep MCP stdio framing clean). On POSIX, it acquires an inheritable shared `flock` on `<slot>/.inuse` and `os.execv`s into the slot's Python interpreter; on Windows 11 Smart App Control (SAC), it invokes signed `python.exe -B -X utf8` with a Win32 `LockFileEx` shared lock and `CREATE_NO_WINDOW`.
2. **Dual-Slot Atomic Upgrade & Rollback**: `mindie-agent update` builds and verifies the new wheelhouse inside a fresh candidate directory before atomically flipping `current` and `previous` in `pointers.json`. In-flight MCP sessions retain their `.inuse` shared lock on the prior slot until exit; at most two runtime generations (`current` + `previous`) remain retained while unlocked older slots move to `.trash/` for opportunistic cleanup. If `current` ever fails to launch, the shim automatically falls back to `previous`.

### 4.2 Strict Separation of User Deliverables vs. Ephemeral Maintenance State

Storage hygiene distinguishes immutable engineering outputs from bounded internal telemetry:
- **Immutable User Deliverables (Never Auto-Deleted or Truncated)**: Simulation workbooks and HTML/trace exports (`.xlsx`, `.html`, `trace_view.json`), `msprof` captures, remote job `stdout`/`stderr` logs, generated launch scripts, Safe Capsule v2 archives, and experiment ledgers belong unconditionally to the user and are never touched by background cleanup.
- **Bounded Ephemeral Maintenance State**: Self-diagnostic fault rings cap strictly at `4 × 1 MiB` write-redacted slots per component; untouched `pending` outbox records expire after `7 days`; temporary payload spills and `.trash/` retired runtime slots obey bounded quotas. Furthermore, read-only inspection commands (`--version`, `--help`, `--schema`, `doctor`, `diag status|trace|slow`, `workflow status|list|inspect`, `--dry-run`) guarantee **zero disk writes**—never creating directories or initializing empty SQLite databases.

---

## 5. Reliability Contracts: Tri-State Outcomes, Receipt Honesty & Timeout Arithmetic

In distributed systems and AI-agent toolchains, silently masking timeouts or partial failures as `{}` or `exit 0` causes catastrophic agent loops. `mindie_agent/core/` enforces **Fail-Closed Execution (Zero Silent Fallback)** and a canonical 15-key result envelope (`mindie.result/1`):

| Reliability Contract | Architectural Guarantee |
| --- | --- |
| **Tri-State Outcomes & Submission Tracking** | Every operation tracks `OutcomeState` (`succeeded` / `failed` / `unknown`), `SubmissionState` (`not_sent` / `in_flight` / `committed` / `uncertain`), and `EffectState`. If an external write or remote dispatch loses its connection post-send, it halts as `unknown` (exit code `11`, `retryable=False`) with an explicit read-only `reconcile_command`—preventing blind duplicate retries. |
| **Receipt Honesty** | Once a primary remote action or external state transition succeeds, any subsequent local bookkeeping or receipt-write failure preserves `OutcomeState.SUCCEEDED` (`is_error=False`, exit code `0`) and attaches `receipt_unconfirmed=True` plus a redacted `receipt_warning`, ensuring agents never re-execute completed side effects. |
| **Unified Exit Codes** | CLI commands and workflows share one 8-code contract: `0` (OK), `1` (internal runtime error), `2` (usage/validation error with structured `InputRepairHint`), `3` (domain gate stop: Sim pre-flight `local_compute_insufficient`, `partial_budget_exceeded`, infeasible SLA, screened-out candidate, or failure cap), `4` (terminal failure), `10` (precondition unmet, e.g., WSL2 `DrvFS` or missing engine), `11` (`LOCK_DEFERRED` busy lock or `UNKNOWN_EXTERNAL` awaiting reconciliation), and `130` (`SIGINT`/`SIGTERM` clean checkpoint with `<= 2 s` worker teardown). |
| **Monotonic Timeout Arithmetic** | Nested operations propagate a monotonic `Deadline` enforcing `outer_timeout >= sum(inner_budgets) + cleanup_grace` (e.g., MCP `660s >= 600s + 60s`), and every I/O handler places `except TimeoutError: raise` ahead of `except OSError:` so timeouts are never swallowed as generic I/O errors. |

---

## 6. Local-First Security, Dual-Layer Redaction & Privacy Boundaries

MindIE-Agent defaults to strict local-only operation, routing all sensitive boundaries through single-owner gatekeepers in `core/` and `remote/` (see [Privacy & Security Architecture](./privacy-and-security.en.md) and [Enterprise Network & Air-Gap Guide](./install/enterprise-network.en.md)):

1. **Five-Tier Explicit Consent Model (`mindie-consent/1`)**: `$MINDIE_CONFIG_HOME/privacy.json` initializes to **`local-only`** by default (zero outbound telemetry, zero diagnostic uploads, zero knowledge PRs). Users explicitly manage `local-only`, `local-assist`, `diag-only`, `contribute-kb`, and `contribute-all` plus `authorized_project_roots` via `mindie-agent sharing`. Corrupt consent files fail closed (`ConsentState.UNAVAILABLE`), blocking all outbound traffic without overwriting user state.
2. **Write-Time Redaction + Fail-Closed Outbound Gate (`core.redact`)**:
   - **Layer 1 (`redact_local`)**: Pure-stdlib in-memory scanner (`< 5 ms` per 16 KiB) scrubbing multi-line PEM private keys, JWT/API tokens, URL credentials, private IPv4 addresses, and English/Chinese secret markers **before** any record touches the local `4 × 1 MiB` diagnostic ring or experiment ledger;
   - **Layer 2 (`redact_outbound`)**: Every outbound report or knowledge publication runs Layer 1 followed by `gitleaks >= 8.30.1` under `core.process.run_owned`. Missing binary, outdated version, timeout, or any match sets `blocked=True`—never downgrading to regex-only checks.
3. **Pre-SSH Destructive Command Guard (`< 0.2 ms`) & Path Confinement**: `remote/command_policy.py` runs a single-pass $O(N)$ lexical shell analyzer before SSH transmission, blocking NPU resets (`npu-smi set -t reset`), host reboot/shutdown, disk formatting, and recursive `rm` against `/` or protected system roots unless `confirm=True` is explicitly supplied. `remote/artifact_stream.py` and `remote/ops_patch.py` block Zip-Slip backslashes, Windows drive paths, symlinks, and Windows 11 NTFS junctions across pre-request and wire checks while enforcing strict `realpath` ancestor containment for local patches.
4. **Channel URL Scrubbing, Zero-Pickle Safe Capsule v2 & SQLite WAL Guard**: `install/channel.py` strips Basic Auth userinfo and sensitive query tokens from `--channel-url` on both write and readback, and `core.net` restricts openers strictly to `http`/`https` (blocking `file://`, `data:`, and `ftp://`). `debugger` captures tensor/call state via pure-stdlib `safetensors` streaming compression, a 12-type JSON codec, and verify-first `SHA256SUMS` checks (zero `pickle` or `torch.load`). All SQLite databases open solely via `core.sqlite.open_database()` (`SQLite WAL` + `busy_timeout=5000`, skipping redundant WAL write-locks and retrying `SQLITE_BUSY`) and fail closed on WSL2 `DrvFS` (`/mnt/*`).

---

## Further Reading

- [AI-Agent Integration Architecture (AI-Agent-as-a-User)](./architecture/agent-integration.en.md): 9-host SSOT integration, silent progressive disclosure, zero-binding MCP gateway, and context-window token budgeting.
- [Causal Performance Simulator Architecture (MindIE-Sim)](./architecture/mindie-sim.en.md): Five-layer causal modeling pipeline, DaVinci hardware primitives, C11 engine acceleration, SLA/PD solvers, and the machine-checked `AG015` architecture manifest.
- [CLI, MCP Gateway & Knowledge Reference](./cli-and-mcp.en.md): Full command schemas, host-dialect tool matrix, and structured output envelopes.
- [Installation, Atomic Updates & Host Integrations](./install-and-update.en.md) · [Privacy & Security Architecture](./privacy-and-security.en.md) · [Multi-Platform & Live Cluster Verification](./verification.en.md)
