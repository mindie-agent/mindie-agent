# CLI, MCP Gateway & Unified Knowledge Reference

MindIE-Agent exposes two complementary surfaces over the same engine:
1. **1 Aggregated MCP Server (`mindie-agent mcp serve`)** exposing **11 resident tools** (`kb_query`, `kb_explain`, and 9 remote NPU operations) adapted to each host's native tool dialect with zero pre-call session-binding gates, plus an opt-in `--surface workflow` surface (`mindie_workflow`).
2. **1 Lazy CLI (`mindie-agent` / `mindie`)** dispatching **22 canonical subcommands** (+ 6 short aliases, `< 25 ms` cold start) for fleet management, knowledge governance, diagnostics, preflight checks, zero-context debugging, profiling, simulation, experiments, workflows, and installation lifecycle.

## 1. Aggregated MCP Server (`mindie-agent mcp serve`)

```bash
mindie-agent mcp serve [--host <codex|cc|agy|dsh|kimi|wb|oc|omp>] [--surface <all|remote|kb|workflow>]
```

Combine multiple surfaces with commas when needed (for example, `--surface all,workflow`).

### Zero-Binding & Protocol Invariants
- **Zero Pre-Call Session-Binding Gates**: Standard MCP `tools/call` succeeds on the very first request with zero `_meta`, zero prior hooks, and zero synthetic nonces or bind IDs.
- **Strict Input Hygiene**: Undeclared `_mindie_*` keys and `FORBIDDEN_HOST_CONTROLS` (`dangerouslyDisableSandbox`, `sandbox_permissions`, `additional_permissions`, `prefix_rule`, `justification`, `password`, `ssh_password`) are rejected in `< 0.1 ms` with structured `InputRepairHint`. Every tool schema sets `additionalProperties: false`.
- **Compact `tools/list` Budget**: Default `--surface all` stays strictly `<= 6,500 B` and `<= 1,800` tokens across all 5 adapter families:
  - `codex`: `4,916 B` (`11` tools)
  - `claude_wb` (`cc`, `wb`): `5,056 B` (`11` tools)
  - `agy`: `5,060 B` (`11` tools)
  - `kimi`: `5,071 B` (`11` tools)
  - `canonical` (`dsh`, `oc`, `omp`, fallback): `5,331 B` (`11` tools)
  - Knowledge-only (`--surface kb`): `952 B` (`kb_query` + `kb_explain`, generated from `mindie_agent.knowledge.api.generate_mcp_tool_schemas()`)
  - Opt-in workflow surface (`--surface workflow`): `439 B` (`mindie_workflow`)
- **No `resources/*` Surface**: `resources/*` methods return standard JSON-RPC `-32601`.
- **Optional & Internal Handlers**:
  - `remote_admin` (`probe`, `auth_status`, `artifact_pull`, `artifact_push`) is hidden by default and exposed only when `MINDIE_MCP_EXPOSE_ADMIN=1`.
  - `mindie_interrupt` is a 0-token inline control handler (omitted from `tools/list`) backing Codex CLI's single 3-second native `Interrupt` hook.

### 5 Pure-Function Host-Dialect Adapter Families

`mindie_agent/mcp/adapters.py` implements 5 pure-function `HarnessAdapter` families (zero I/O, zero subprocesses, zero network, zero disk locks, zero mutable state). Host identity is resolved and frozen once during `initialize` via 3 deterministic steps: (1) CLI `--host <id>`, (2) `initialize.params.clientInfo.name`, (3) `canonical` fallback (`protocolVersion` negotiated across `2024-11-05`, `2025-03-26`, `2025-06-18`, `2025-11-25`).

| Canonical Op | `canonical` (`dsh`, `oc`, `omp`) | `claude_wb` (`cc`, `wb`) | `agy` (`agy`) | `codex` (`codex`) | `kimi` (`kimi`) |
| --- | --- | --- | --- | --- | --- |
| `kb_query` | `kb_query` | `kb_query` | `kb_query` | `kb_query` | `kb_query` |
| `kb_explain` | `kb_explain` | `kb_explain` | `kb_explain` | `kb_explain` | `kb_explain` |
| `read` | `remote_read` | `remote_Read` | `remote_read_file` | `remote_read` | `remote_Read` |
| `write` | `remote_write` | `remote_Write` | `remote_write_file` | `remote_write` | `remote_Write` |
| `edit` | `remote_edit` | `remote_Edit` | `remote_edit_file` | `remote_edit` | `remote_Edit` |
| `apply_patch` | `remote_apply_patch` | `remote_ApplyPatch` | `remote_apply_patch` | `remote_apply_patch` | `remote_ApplyPatch` |
| `glob` | `remote_glob` | `remote_Glob` | `remote_find_by_name` | `remote_glob` | `remote_Glob` |
| `grep` | `remote_grep` | `remote_Grep` | `remote_grep_search` | `remote_grep` | `remote_Grep` |
| `ls` | `remote_ls` | `remote_Ls` | `remote_list_dir` | `remote_ls` | `remote_Ls` |
| `bash` | `remote_bash` | `remote_Bash` | `remote_run_command` | `remote_exec_command` | `remote_Bash` |
| `job` | `remote_job` | `remote_Task` | `remote_manage_task` | `remote_write_stdin` | `remote_Task` |
| **Job ID Output Key** | `job_id` | `task_id` | `TaskId` | `session_id` | `task_id` |

### Dual Framing, Lane-Isolated Worker Pools & Cancellation

`MCPStdioServer` (`mindie_agent/mcp/server.py`) keeps idle RSS `<= 40 MiB` (0 worker threads spawned until the first tool call):

- **Dual Framing**: Auto-detects both LSP `Content-Length` headers (`<= 32` header lines, `<= 8,192 B`/line) and NDJSON (`jsonl`) lines with `utf-8-sig` decoding and a `32 MiB` (`MAX_FRAME_BYTES`) frame ceiling. Malformed or oversized frames return JSON-RPC `-32700` cleanly.
- **Inline Control Fast Path (`< 2 ms`)**: `initialize`, `ping`, `tools/list`, and `mindie_interrupt` execute inline without touching worker pools.
- **Lane-Isolated Lazy Thread Pools**:
  - `read_pool` (`MINDIE_MCP_READ_WORKERS`, default `6`, clamped `4..8`): serves `kb_*`, `read`, `glob`, `grep`, `ls`, and read-only job queries (`status`, `output`, `list`, plus Codex `remote_write_stdin` when `chars` is empty).
  - `mut_pool` (`MINDIE_MCP_MUT_WORKERS`, default `4`, clamped `2..4`): serves mutating operations (`write`, `edit`, `apply_patch`, `bash`, `stdin`, `stop`).
  - `maint_pool` (1 worker): handles throttled 24-hour update checks and opportunistic `.trash/` sweeps.
- **Cascading Cancellation & `.inuse` Lease**: `notifications/cancelled` (`requestId`) and inline `mindie_interrupt` (`request_id` or `turn_id`) cancel matching inflight `CancellationToken` instances. Per-op deadlines enforce `outer >= inner + grace` (`kb` 45 s, `remote` file/search 180 s, `bash`/`job` up to `660 s = 600 s + 60 s`). On startup, `serve()` holds a non-inheritable `.inuse` generation lease and drains inflight calls within `<= 5 s` on stdio EOF.

## 2. Lazy 22-Subcommand CLI (`mindie-agent` / `mindie`)

`mindie_agent/cli/main.py` imports **only** `importlib`, `os`, and `sys` at top level and dispatches **22 canonical subcommands** plus **6 aliases** (`prof -> profiler`, `wf -> workflow`, `debug`/`debugger -> dbg`, `diagnostics -> diag`, `knowledge -> kb`). Cold start for `--version` / `--help` / `--schema` stays `< 25 ms` on POSIX (`< 50 ms` on Windows) and `< 18 MiB` RSS. Console scripts also expose `mindie-askpass` for non-interactive SSH credential helpers.

| Subsystem | Subcommand | Sub-Actions / Key Flags | Route Target |
| --- | --- | --- | --- |
| **Lifecycle** | `install` | `--host auto\|all\|<csv>`, `--dry-run`, `--upgrade`, `--airgap`, `--bundle-dir`, `--wheelhouse-dir`, `--corpora`, `--ca-bundle`, `--privacy`, `--surface` | `mindie_agent.install.cli:run_install` |
| **Lifecycle** | `uninstall` | `--host all\|<csv>`, `--purge-data`, `--dry-run` | `mindie_agent.install.cli:run_uninstall_cli` |
| **Lifecycle** | `update` | `status \| check \| apply \| rollback` | `mindie_agent.install.cli:run_update` |
| **Lifecycle** | `doctor` | Strictly 0-disk-write local/remote health audit (`--json`) | `mindie_agent.install.doctor:run_doctor` |
| **Lifecycle** | `sharing` | `status \| set \| allow-root \| revoke-root \| revoke` | `mindie_agent.install.cli:run_sharing` |
| **Lifecycle** | `version` | `--version`, `-V`, `--json`, `--schema` (zero heavy imports) | `mindie_agent.cli.main:run_version` |
| **Lifecycle** | `help` | `--help`, `-h`, `help <subcommand>` | `mindie_agent.cli.main:run_help` |
| **MCP Gateway** | `mcp` | `serve [--host <id>] [--surface all\|remote\|kb\|workflow]` | `mindie_agent.mcp.__main__:main` |
| **Remote Ops** | `remote` | `auth \| probe \| artifact (manifest\|pull\|push) \| validate \| read \| write \| edit \| apply-patch \| glob \| grep \| ls \| bash \| job` | `mindie_agent.remote.cli:run` |
| **Cluster** | `host` | `add \| list \| show \| remove \| set-default \| auth \| mesh \| migrate` | `mindie_agent.coord.cli:main` |
| **Cluster** | `probe` | `[alias] [--all] [--refresh] [--timeout] [--json] [--input-file]` | `mindie_agent.coord.cli:main` |
| **Cluster** | `container` | `create \| bind \| inspect \| remove` | `mindie_agent.coord.cli:main` |
| **Cluster** | `lease` | `acquire \| status \| list \| heartbeat \| release \| run \| compile \| gang \| reclaim` (`--host-state-dir`) | `mindie_agent.coord.cli:main` |
| **Knowledge** | `kb` *(alias: `knowledge`)* | `query \| explain \| distill \| sync \| publish \| redact \| lint \| publication-check \| doctor \| index` | `mindie_agent.knowledge.cli:main` |
| **Diagnostics** | `diag` *(alias: `diagnostics`)* | `status \| bundle \| report \| prune \| trace \| slow` | `mindie_agent.diagnostics.cli:run_diag_cli` |
| **DFX** | `dfx` | `status` (live progress, heartbeat, and stall diagnosis) | `mindie_agent.cli.dfx_cmd:run` |
| **Preflight** | `check` | `checkpoint \| env \| preflight` (zero-NPU preflight) | `mindie_agent.check.cli:main` |
| **Debugger** | `dbg` *(aliases: `debug`, `debugger`)* | `decode-code \| triage \| slim-moe \| compare-traces \| watch` | `mindie_agent.cli.workflows:run_dbg_cli` |
| **Profiler** | `profiler` *(alias: `prof`)* | Primary: `capture \| analyze \| compare \| inventory \| export-sim-case \| doctor`; Advanced: `correlate \| sql \| memory \| kernels \| export-raw \| inspect-op \| inspect-op-abi \| repro-op \| fabric-probe \| aclgraph \| version \| bench \| camodel` | `mindie_agent.integrations.profiler_adapter:run_cli` |
| **Simulator** | `sim` | `quickstart \| catalog \| inspect \| extensions \| profile \| build-accel \| report \| solve \| screen \| optimize \| export \| predict \| compose \| graph \| operators \| efficiency \| matrix \| sweep \| sla \| compare \| feature-tracks \| obs \| calibrate \| onboard-sku \| onboard-operator` | `mindie_agent.integrations.sim_adapter:run_cli` |
| **Experiments** | `exp` | `init \| propose \| screen-import \| gate \| record \| status \| export \| verify \| promote-to-kb` | `mindie_agent.cli.workflows:run_exp_cli` |
| **Workflows** | `workflow` *(alias: `wf`)* | `profile-capture \| calibrate-stack \| model-advisor \| model-ceiling \| status \| list \| inspect \| resume \| reconcile \| abort` | `mindie_agent.workflows.cli:main` |

### Common High-Frequency CLI Examples

```bash
# Inspect version-qualified Ascend operator ABIs with zero CANN headers (default 25/page)
mindie profiler inspect-op-abi --version 9.3 --list --page-size 25
mindie profiler inspect-op-abi aclnnFusedInferAttentionScoreV2 --version 9.3 --json

# Generate & optionally run a cold-L2 standalone repro directly from a captured trace
mindie profiler repro-op --from-trace ./trace_dir --op-name FlashAttentionScore --python /path/to/python --dry-run

# Inspect live DFX progress or resume an interrupted workflow campaign
mindie dfx status
mindie workflow list --json
mindie workflow resume <campaign_id>
mindie workflow abort <campaign_id>

# Migrate legacy endpoint config (read-only preview first) & transfer streaming artifacts
mindie host migrate --dry-run --json
mindie remote artifact pull <target> --remote-path /tmp/report.tar.gz --local-path ./report.tar.gz

# Inspect and manage privacy sharing consent
mindie sharing status --json
mindie sharing revoke
```

### Unified CLI Exit Codes (`mindie_agent/core/outcome.py`)

| Code | Constant | Meaning |
| --- | --- | --- |
| `0` | `OK` | Operation succeeded (including Receipt Honesty warnings) |
| `1` | `RUNTIME_ERROR` | Runtime or unhandled execution failure |
| `2` | `USAGE_ERROR` | Invalid CLI usage, unrecognized subcommand, or fail-fast input validation error |
| `3` | `DOMAIN_GATE_3` | Domain rejection (e.g., `profiler compare` incomparable signature, `exp gate` duplicate/screened_out/budget_exhausted) |
| `4` | `DOMAIN_GATE_4` | Domain integrity contradiction (e.g., `profiler compare` consistency violation) |
| `10` | `PRECONDITION_DENIED` | Environment precondition denied (e.g., WSL2 DrvFS blocked, broken runtime shim) |
| `11` | `UNCERTAIN` / `LOCK_DEFERRED` | Uncertain external side effect (single-shot HTTP capture drop) or `update.lock` contention |
| `130` | `CANCELLED` | Interrupted (`KeyboardInterrupt` / `SIGINT`) |

## 3. Unified Knowledge Engine (`mindie-corpus/3`: `535` Units / `117` Evidence Files)

MindIE-Agent bundles its unified Ascend engineering knowledge engine over `mindie-corpus/3` (**`535`** L1–L4 graded units and **`117`** structured evidence files under `corpora/`):

- **Graded Unit Model (`mindie-graded-unit/1`) & Snapshot (`mindie-graded-index/3`)**:
  - **4 Tiers**: `L1` (`axiom` / `measurement`: hardware specs, software contracts, and reproduced empirical measurements), `L2` (`sop`), `L3` (`workflow`), `L4` (`mutator`).
  - **Two-Layer Identity**: `mindie://<node_path>/<unit_id>@<revision>` decouples logical `unit_id@revision` from directory layout reorganization.
  - **Sub-Millisecond Local Retrieval**: Compact `mindie-graded-index/3` snapshot supports sub-ms warm `kb_query` across all `535` units with `navigation_only=true`, `known_refs` deduplication, `token_budget >= 256`, and `intent="apply"|"reference"` (`intent="reference"` requires pinned `@<rev>` refs on `kb_explain`).
- **Feed vs Local Isolation**: `mindie-agent kb sync` atomically updates public `feeds/` (including offline bundles) without touching user-distilled `local/` units created by `mindie-agent kb distill`. Setting `MINDIE_KB_FEEDS_ROOT` enables direct read-only lookup from an unpacked corpus directory without running `kb sync`.
- **Safe Outbound Publishing**: `mindie-agent kb publish` performs explicit outbound PR staging gated by user consent (`mindie sharing`) and fail-closed dual-layer redaction (`redact_local` + `gitleaks >= 8.30.1`).
