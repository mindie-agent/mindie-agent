# MindIE-Agent Architecture

MindIE-Agent ships as a single pure-Python wheel (`mindie_agent-0.2.0-py3-none-any.whl`, `<= 12 MiB` compressed, runtime dependencies strictly `PyYAML>=6.0,<7` and `packaging>=24.0`). The `mindie_agent/` package organizes its stdlib-only contracts, core substrate, vertical services, isolated `profiler/` and `sim/` engines, lazy cross-engine `integrations/`, resumable `workflows/`, and CLI/MCP surfaces into a strict acyclic dependency graph verified statically by `scripts/ci/check_monorepo_isolation.py`.

## 1. Single-Package Acyclic Layering

```mermaid
flowchart TD
    subgraph L3["Outer Surfaces (mindie_agent/)"]
        CLI["cli (22 canonical subcommands, <25ms lazy router, mindie-agent/mindie)"]
        MCP["mcp (1 stdio server, 11 default tools + opt-in --surface workflow)"]
        INS["install + plugins/ssot.yaml + mindie-host-js (8 hosts)"]
    end

    subgraph ORCH["Orchestration & Cross-Engine Integration"]
        WFL["workflows (CampaignKernel: profile-capture, calibrate-stack, model-advisor, model-ceiling)"]
        EXP["exp (5-table SQLite scientific ledger & AB/BA gates)"]
        INT["integrations (lazy engine adapters, ABI catalog, calibration worker)"]
    end

    subgraph ENGINES["Isolated Engines"]
        PROF["profiler (capture, analyze, export-raw, abi, repro-op, bench, fabric-probe)"]
        SIM["sim (causal modeling, catalog, solver, 4D efficiency, immutable _data/)"]
    end

    subgraph L2["Vertical Services"]
        REM["remote (SSH/MDRP v2, jobs, artifact stream, command safety guard)"]
        CRD["coord (machines.json, A2/A3/A5 probe, containers, HostQueue leases)"]
        KB["knowledge (535 L1-L4 units, 117 evidence files, snapshot & distill)"]
        DIAG["diagnostics (4x1 MiB write-redacted ring, 2-table outbox, bundle, trace)"]
        CHK["check (zero-NPU safetensors checkpoint & HCCL/SHM preflight)"]
        DBG["debugger (zero-ctx decode/triage, StorageGraph, ACLGraph, Lockstep, Safe Capsule v2)"]
        OFF["offload (T0-T3 router, RAM breaker, POSIX /bin/sh executor)"]
    end

    subgraph SHARED["Shared Foundation"]
        CORE["core (20 modules + core/api.py: process, sqlite, net, io, redact, consent, locks, dfx)"]
        CT["contracts (stdlib-only frozen contracts: AbiInvocationSpec, ascend_smi, ir/*, wire)"]
    end

    CLI --> L2
    CLI --> ORCH
    CLI --> INS
    MCP --> REM
    MCP --> KB
    MCP -. "opt-in --surface workflow" .-> WFL
    INS --> MCP
    INS --> CORE

    WFL --> L2
    WFL --> EXP
    WFL --> INT
    EXP --> L2
    EXP --> INT
    INT --> L2
    INT -. "lazy inside call site" .-> PROF
    INT -. "lazy inside call site" .-> SIM

    CRD --> REM
    DIAG --> REM
    CHK --> REM
    DBG --> REM
    OFF --> REM
    OFF --> CRD

    L2 --> CORE
    L2 --> CT
    PROF --> CORE
    PROF --> CT
    SIM --> CORE
    SIM --> CT
    CORE --> CT
```

### Core Architectural Invariants
- **Strict Import Isolation (`scripts/ci/check_monorepo_isolation.py`)**:
  - `contracts/` imports Python stdlib only (zero third-party or internal non-contract imports).
  - `core/` imports only `contracts/` and `core/`.
  - Vertical services (`remote`, `coord`, `knowledge`, `diagnostics`, `check`, `debugger`, `offload`) import only `contracts/`, `core/`, themselves, and declared horizontal edges (`coord/diagnostics/check/debugger -> remote`; `offload -> remote, coord`).
  - `profiler/` and `sim/` import only `contracts/`, `core/`, and themselves—zero direct cross-import between `profiler` and `sim`.
  - `integrations/` is the sole cross-engine layer and MUST import `sim/` and `profiler/` lazily inside function bodies.
  - Every production module must be reachable from declared production entrypoints (`mindie_agent`, CLI, MCP, remote workers, `profiler`, `sim`).
- **Zero Local Daemons & Zero Control-Plane `torch`**: No background resident service, systemd unit, or cron job is installed. Control-plane layers (`contracts`, `core`, services, `integrations`, `exp`, `workflows`, `cli`, `mcp`, `install`) never import `torch` or `torch_npu`.
- **Frozen Boundary Contracts**: Cross-package interfaces are declared in `contracts/` and `<pkg>/api.py` using `@dataclass(frozen=True, slots=True)` and `Literal`/`Enum` fields.
- **Single Subprocess, SQLite & Network Gatekeepers**: `core.process` owns subprocess execution and PID liveness checks; `core.sqlite.open_database` owns SQLite WAL + `busy_timeout=5000` and rejects WSL2 DrvFS; `core.net` owns enterprise proxy/CA/TLS policy.
- **Honest Tri-State Outcomes & Receipt Honesty**: Terminal outcomes distinguish `OutcomeState` (`succeeded`, `failed`, `unknown`) and `SubmissionState` (`not_sent`, `in_flight`, `committed`, `uncertain`) with unified exit codes `{0, 1, 2, 3, 4, 10, 11, 130}`. Local bookkeeping failures after a primary remote operation succeeds preserve `OutcomeState.SUCCEEDED` with `receipt_unconfirmed=True` and `receipt_warning`.
- **Timeout Arithmetic**: Monotonic `Deadline` enforces `outer_timeout >= sum(inner_budgets) + cleanup_grace`, and every I/O error handler places `except TimeoutError: raise` before `except OSError:`.

## 2. Shared Foundation: `contracts/` & `core/`

### Stdlib-Only Contracts (`mindie_agent/contracts/`)
`mindie_agent/contracts/` publishes pure-stdlib immutable contracts shared across control-plane services, `profiler/`, and `sim/`:
- **Unified ABI Invocation IR**:
  - `abi_invocation.py` (`mindie.abi_invocation/1`): `AbiInvocationSpec`, `AbiTensorArg`, and `AbiAttrArg` binding named C-ABI input/output tensors (logical + physical shapes, dtypes, storage formats) and provenance-tagged scalar/array attributes (`observed`, `derived_from_callsite_source`, `unobserved`) with fail-closed `status="complete"` validation.
  - `abi_signatures.py` (`AbiSignatureRegistry`): **`154`** signature templates across **`10` Ascend operator ecosystems** (`cann_aclnn`, `torch_npu`, `vllm_ascend_csrc`, `triton`, `tilelang`, `pto`, `catlass`, `fla_npu`, `hccl`, `ascendc`).
  - `abi_derivation.py`: 2-stage zero-fabrication derivation engine resolving required tensor/attribute slots from observed runtime/trace metadata and callsite rules.
- **Hardware, Runtime & Custody Contracts**: `ascend_smi.py` (Ascend A2, A3 dual-Die, A5 `npu-smi 25.6.rc3` & `26.2.0+`, and 310P parser), `ascend_env.py`, `ascend_identity.py`, `ascend_topology.py`, `cann_abi.py`, `calibration_custody.py`, `ir/` (`hardware`, `model`, `spine`, `trace`, `calibration`, `types`), `wire.py`, `codec.py`, and `digest.py`.

### Core Substrate (`mindie_agent/core/`)
`mindie_agent/core/api.py` exposes the Layer-1 substrate across 20 internal modules:

| Area | Modules (`mindie_agent/core/`) | Responsibility |
| --- | --- | --- |
| **Outcomes & Results** | `outcome.py`, `result.py`, `cli_kit.py` | `OutcomeState`, `SubmissionState`, `ExitCode`, monotonic `Deadline`, `mindie.result/1` `ToolResult`, `InputRepairHint`, unified CLI schema/JSON helpers |
| **Platform & Hardware** | `platform.py`, `host_spec.py`, `ascend_env.py`, `runtime.py` | XDG/AppData paths, WSL2 DrvFS/PE detection, WindowsApps 0-byte stub filtering (`which_native`), RAM circuit breaker, zero-subprocess host introspection, loaded vs on-disk version introspection |
| **I/O, Streaming & Storage** | `io.py`, `artifacts.py`, `json_stream.py`, `safetensors_header.py`, `locks.py`, `sqlite.py` | Atomic `os.replace` writes, bounded streaming reads & JSON streaming (`> 50 MiB` guard), safe archive extraction, pure-stdlib 8-byte `safetensors` header reader, non-unlinked OS `FileLock`/`.inuse` leases, authoritative SQLite WAL + DrvFS guard |
| **Process & Network** | `process.py`, `net.py` | Sole subprocess owner (`run_owned`, `spawn_owned`, Windows `CREATE_NO_WINDOW`), start-signature `pid_is_alive`, enterprise TLS/CA/proxy HTTP policy |
| **Security & Observability** | `consent.py`, `redact.py`, `observability.py`, `dfx_progress.py`, `dfx_trace.py` | `mindie-consent/1` (`privacy.json`), `< 5 ms` local scanner + fail-closed `gitleaks >= 8.30.1` outbound gate, stdio FD isolation, live DFX progress & trace records |

## 3. Vertical Services & Orchestration

| Package (`mindie_agent/<pkg>`) | Allowed Dependencies | Owned Scope |
| --- | --- | --- |
| `remote` | `contracts`, `core` | SSH connection pool, MDRP v2 RPC worker, 9 file/search/exec/job ops, image readback, streaming `remote artifact`, `< 0.2 ms` destructive command policy (incl. protected root `rm`), remote subreaper |
| `coord` | `contracts`, `core`, `remote` | `~/.mindie/machines.json` registry (`host migrate`), Ascend A2/A3 dual-Die/A5 probing, 1-RTT container create/bind/reuse, daemonless `HostQueue` NPU/compile/gang leases with monotonic fence tokens, SSH mesh |
| `knowledge` | `contracts`, `core` | `mindie-graded-unit/1` L1–L4 parser, `mindie-corpus/3` (**535** units, **117** evidence files), `mindie-graded-index/3` snapshot, sub-ms query/explain, C6 `distill`, `feeds/`/`local/` sync, opt-in PR publish |
| `diagnostics` | `contracts`, `core`, `remote` | Write-time-redacted `4 × 1 MiB` JSONL fault ring, lazy 2-table SQLite outbox (`7d` untouched pending TTL), `<= 1 MiB` redacted offline bundle, orphan-FD-safe `prune`, read-only `trace`/`slow` |
| `check` | `contracts`, `core`, `remote` | Zero-NPU 8-byte `safetensors` checkpoint preflight, HCCL/SHM & Ascend runtime environment checks |
| `debugger` | `contracts`, `core`, `remote` | Zero-`torch` `decode-code` (`28` CANN incl. `EI0006`/`ERR99999` + `14` RTS), streaming `triage`, `StorageGraph`, `ACLGraph` capture/replay guard, `fp32_reference` + `LockstepDiffer`, `MemoryWatchpoint`, zero-pickle Safe Capsule v2 (`mindie-capsule/2`), pure-stdlib remote `slim-moe` |
| `offload` | `contracts`, `core`, `remote`, `coord` | Deterministic `T0–T3` workload tier router, local RAM circuit breaker, POSIX `/bin/sh` 1-RTT discovery & execution, candidate scoring, lease injection |
| `integrations` | `contracts`, `core`, services, lazy `profiler`/`sim` | Sole cross-engine integration layer: `profiler_adapter.py`, `sim_adapter.py`, `abi_catalog.py`, `calibration_worker.py`, `profile_analysis.py`, `runner.py`, `context.py` |
| `exp` | `contracts`, `core`, services, `integrations` | 5-table SQLite scientific experiment ledger (`exp-ledger.sqlite3`), native `.so` SHA-256 provenance, anti-speedup-multiplication guard, 4-stage AB/BA funnel, stagnation detection, KB promotion |
| `workflows` | `contracts`, `core`, services, `exp`, `integrations` | Crash-recoverable SQLite WAL `CampaignKernel`, SHA-256 `receipts.jsonl` sealing, monotone OOM pruning, zero-write `status`/`list`/`inspect`, `resume`/`reconcile`/`abort` across `profile-capture`, `calibrate-stack`, `model-advisor`, `model-ceiling` |

## 4. Profiler Engine, Unified ABI Registry & Simulator Architecture

### Profiler Engine (`mindie_agent/profiler/`)
- **Capture & Zero-Raw-Pull Analysis**: Supports controlled `msprof`, framework `torch_npu`, HTTP `/start_profile`/`/stop_profile` single-shot capture, and a fork-safe (`pthread_atfork`) CANN 9.3 capture shim. `export-raw`, `analyze` (with DP>1 rank disambiguation), `correlate`, and `sql` run in place on target hosts over read-only SQLite (`mode=ro`, `PRAGMA query_only=ON`, authorizer) without pulling raw trace databases to local disk.
- **Unified ABI Enrichment & `repro-op`**:
  - `mindie_agent/profiler/abi/abi_enrichment.py` wires `contracts.abi_invocation.AbiInvocationSpec` and `contracts.abi_derivation` directly across captured trace sources, `analyze`, `export-sim-case`, and `repro-op --from-trace`, auto-deriving named C-ABI tensor shapes, dtypes, storage formats, and provenance-tagged attributes without fabricating unobserved values.
  - `mindie_agent/profiler/abi/op_api_registry.py` serves **`mindie-op-abi-registry/3`** unifying **`53`** C-API operators and **`128`** builders (**`181`** total entries; `107` canonical builders; `25` pinned signatures) across **7 CANN versions** (`8.0`–`9.3`) and **4 surfaces** (`aclnn_c_api`: `88`, `vllm_ascend_op`: `37`, `hccl_collective`: `31`, `torch_npu_op`: `25`). `inspect-op-abi --version <V> --list` enforces exact version-qualified bijection (default `--page-size 25`, entry cards capped at `<= 250` tokens).
  - `repro-op --from-trace` generates deterministic standalone steady-state repro scripts with hardware-aware cold-L2 flushing (including Ascend A5 `128 MiB` L2 cache sizing) and `--python` / active `torch_npu` discovery.

### Simulator Engine (`mindie_agent/sim/`)
- Pure-CPU, zero-device-context Ascend performance simulator with immutable `_data/` presets, hardware/model catalogs, deployment/SLA/PD-disaggregation solvers, 4D efficiency decomposition, and candidate screening.
- The complete governed Sim UML and module ownership manifest live in [MindIE-Sim Architecture](architecture/mindie-sim.md).

## 5. Outer Surfaces (`cli/`, `mcp/`, `install/`)

- **`cli/` (`mindie_agent/cli/main.py`)**: Ultra-thin lazy dispatcher (`mindie-agent` and `mindie`) importing only `importlib`, `os`, and `sys` at top level (`< 25 ms` cold start, `< 18 MiB` RSS) across **22 canonical subcommands** (+ 6 aliases). Read-only inspection commands (`--version`, `--help`, `--schema`, `doctor`, `dfx`, `diag status|trace|slow`, `workflow status|list|inspect`, `--dry-run`) never initialize the diagnostics ring or create files.
- **`mcp/` (`mindie_agent/mcp/`)**: Single stdio JSON-RPC 2.0 server exposing **11 resident tools** by default (`<= 6,500 B` across all 5 dialect families) plus opt-in `--surface workflow` (`mindie_workflow`, `439 B`), with dual LSP/NDJSON framing, lane-isolated lazy worker pools (`read_pool`/`mut_pool`/`maint_pool`), and zero pre-call session binding. See [CLI & MCP Reference](cli-and-mcp.md).
- **`install/` + `plugins/ssot.yaml` + `packages/mindie-host-js/`**: One-step isolated installer (`install.sh`, `install.ps1`, `scripts/install.py`), `< 50`-line non-generational entry shim, atomic CAS slot updater with `.inuse`-guarded `<= 2`-generation GC, read-only `doctor`, and 8-host SSOT integration drivers. See [Install & Update](install-and-update.md).
