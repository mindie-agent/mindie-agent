# CLI & MCP Reference Guide

[简体中文](./cli-and-mcp.md) | **English** · [Docs Home](./README.en.md) · [Architecture](./architecture.en.md) · [Install & Update](./install-and-update.en.md) · [Glossary](./glossary.en.md)

> [!TIP]
> **10-Second Summary**: MindIE-Agent pairs a **lean resident MCP gateway** with a **full-featured lazy CLI**. During day-to-day coding, talk to your AI coding agent in plain language — it invokes **11 resident zero-binding MCP tools** for Ascend knowledge lookup and remote NPU file/command execution without bloating your context window. When you or your agent need cluster leases, causal performance simulation, remote in-place `msprof` profiling, or statistical AB/BA experiment gates, reach for the **`mindie` (`mindie-agent`) CLI**.

---

## Why Both MCP and CLI?

Exposing over a hundred infrastructure subcommands inside MCP `tools/list` would burn tens of thousands of prompt tokens on every turn and degrade tool-selection accuracy. MindIE-Agent splits its surface into two complementary layers backed by the same engine:

```mermaid
flowchart LR
  User["Developer / AI Coding Host"]
  MCP["Resident MCP Gateway<br/>mindie-agent mcp serve<br/>(11 Core Tools · Zero-Binding)"]
  CLI["On-Demand Lazy CLI<br/>mindie / mindie-agent<br/>(22 Subcommand Groups · Fast Cold Start)"]
  KB["Four-Tier Graded Knowledge<br/>(535 Units · 9 Domains)"]
  Remote["Remote Ascend Fleet & Containers<br/>(SSH Files / Patches / Jobs / Leases)"]
  Engines["Performance & Diagnostic Engines<br/>(sim · profiler · dbg · check · exp)"]

  User -- "Natural Language" --> MCP
  User -- "Terminal / Agent Shell" --> CLI
  MCP --> KB & Remote
  CLI --> KB & Remote & Engines
```

| Surface | Design Role | When to Use |
| --- | --- | --- |
| **Aggregated MCP Gateway** (`mindie-agent mcp serve`) | **Zero-Binding MCP Invocation** + **Silent Default-On Progressive Disclosure** | Query Ascend engineering memory and read, edit, patch, search, or execute background jobs on remote NPU servers and containers across all 8 supported AI coding hosts |
| **Unified Lazy CLI** (`mindie` / `mindie-agent`) | 22 canonical subcommands + 6 short aliases with universal `--json` and `--schema` introspection | Provision hosts/containers, acquire conflict-free NPU leases via `HostQueue`, run the Five-Layer Causal Modeling Pipeline (`sim`), analyze `msprof` traces in place (`profiler`), triage faults (`dbg`), and record experiments (`exp`) |

---

## Natural-Language Recipes: What to Ask Your AI Agent

No slash commands or activation prompts are required after installation. Open **Claude Code, OpenAI Codex CLI, Google Antigravity, Kimi CLI, OpenCode, DSH, WorkBuddy, or OMP** and ask naturally:

| What You Ask Your Agent | What Happens Under the Hood | What You Get Back |
| --- | --- | --- |
| *"Connect to `dev@192.0.2.10`, check the NPU models and running containers, and set it as my default target."* | Guides secure credential setup via `mindie host auth` / `mindie probe` → inspects Ascend 910B (A2), 910C (A3), or 950DT (A5) topology and Docker containers | Passwordless SSH key registered, default target alias saved, and a per-device HBM capacity & container summary |
| *"Before we allocate real NPUs, simulate 128K-context serving on 32 Ascend 910C (A3) dies — what Prefill/Decode split meets TPOT <= 30 ms?"* | Runs `mindie sim report` / `mindie sim solve` through the pure-CPU Five-Layer Causal Modeling Pipeline | HBM capacity ledger, Pareto-optimal parallel & PD disaggregation config, MFU/MBU roofline breakdown, plus an `.xlsx` workbook and MindStudio Insight `trace_view.json` |
| *"Our `vllm-ascend` graph capture inside the remote container failed with `EZ9999` and `507015` — find the root cause and patch it."* | Calls `kb_query` with chip/framework conditions → streams `mindie dbg decode-code` and `mindie dbg triage` remotely → applies and tests the fix via `remote_*` tools | Instant error-code explanation, root-cause stack frame without downloading multi-GB `plog` trees, matched Troubleshooting SOP (`L2`), and a verified patch |
| *"Analyze the `msprof` capture under `/data/prof_run1` on the remote server and tell me whether Decode is compute-, memory-, or HCCL-bound."* | Runs `mindie profiler analyze --root /data/prof_run1 --auto-step` via **Remote In-Place Streaming Analysis** | Multi-GB raw SQLite/trace files stay on the server; you receive a compact JSON/summary breakdown of top kernels, communication share, and pipeline bubbles |
| *"This 8-NPU dev box is shared with teammates — lease 2 free dies and run our operator smoke suite safely."* | Executes `mindie lease run default --count 2 -- <cmd>` through the **Daemonless Device Lease Queue (`HostQueue`)** | Verifies free per-die HBM, binds isolated `ASCEND_RT_VISIBLE_DEVICES` under a **Monotonic Fence Token**, and releases the lease automatically on exit |

---

## MCP Tool Catalog & Eight-Host Dialect Mapping

Host integrations launch the MCP gateway automatically through the Stable Entry Shim, and custom MCP clients can invoke it directly:

```bash
mindie-agent mcp serve [--host <codex|cc|agy|dsh|kimi|wb|oc|omp>] [--surface <all|remote|kb|workflow>]
# Inspect the CLI option schema with zero side effects
mindie-agent mcp --schema
```

### Selecting Tool Surfaces (`--surface`)

Combine multiple surfaces with commas when needed (for example, `--surface all,workflow`):

- `all` *(default)*: Exposes **2 Four-Tier Graded Knowledge tools** + **9 remote NPU development tools** (**11** resident tools total).
- `kb`: Exposes only `kb_query` and `kb_explain` for lightweight local Ascend Q&A.
- `remote`: Exposes only the 9 remote file, search, shell, and background-job primitives.
- `workflow` *(opt-in, `445 B` schema)*: Adds `mindie_workflow` to start, inspect, resume, reconcile, or abort resumable campaigns (`profile-capture`, `calibrate-stack`, `model-ceiling`, `model-advisor`), and to invoke bounded causal simulation and chunked artifact reads (`workflow: "sim"`).
- **Admin & Interrupt Channels**: Setting `MINDIE_MCP_EXPOSE_ADMIN=1` exposes `remote_admin` (`probe`, `auth_status`, `artifact_pull`, `artifact_push` — passwords strictly prohibited). Codex CLI's native 3-second `Interrupt` hook invokes the inline `mindie_interrupt` control handler without adding entries to `tools/list`.

### Invoking Causal Simulation (`sim`) & Bounded Artifact Reads via `mindie_workflow`

With `--surface workflow` or `--surface all,workflow` enabled, agents invoke the causal simulator directly through `mindie_workflow` (`action: "start"`, `workflow: "sim"`, omitting `campaign_id`). Supported `params.subcommand` values are `solve`, `report`, `export`, `reconcile`, `diff-trace`, `structure` (`params.case`, optional integer array `params.replicas`), `catalog` (optional `params.name`), and `read_artifact`. CLI options map cleanly to `snake_case` scalar keys in `params` (set boolean switches to `true`).

```json
{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mindie_workflow","arguments":{"action":"start","workflow":"sim","params":{"subcommand":"solve","model":"qwen3-8b","hardware":"a3","budget_s":60,"allow_slow_local":true}}}}
```

- **Watchdog & Execution Budgets**: `budget_s` must be a positive finite number at most **`610 s`** (hard MCP watchdog `630 s`, default `300 s`, reserving `>= 10 s` cleanup grace after child budget expiry); `allow_slow_local` must be a boolean. When pre-flight ETA admission advises offload, the tool returns `isError: true` with `status: "local_compute_insufficient"`, `decision: "offload_recommended"`, host RAM/swap telemetry, and concise `recommended_actions`.
- **Zero-`_meta` Default + Optional Progress Streaming**: Standard calls require zero `_meta`, zero nonces, and zero prior hooks. Optionally pass standard MCP `tools/call.params._meta.progressToken` to stream `notifications/progress` frames carrying structured `mindie-sim-heartbeat/1` telemetry (`completed`, `total`, `elapsed_s`, `eta_s`, `active_workers`, `rss_mb`, `c11_active`).
- **Bounded Replies (`<= 8,192 B`) & SHA-256 Verified `read_artifact`**: Complete serialized Sim JSON-RPC replies are capped at **`8,192 B`**. Oversized results spill atomically into the managed store `$MINDIE_DATA_HOME/sim/.runs/<run_id>/` behind an opaque `artifact://<run_id>/<role>` descriptor (`stdout_only: true` disables MCP result spills; `report` publishes under this store by default while an explicit `out_dir` still controls deliverable destinations). Read chunks safely via `read_artifact`:

```json
{"action":"start","workflow":"sim","params":{"subcommand":"read_artifact","artifact_id":"artifact://<run_id>/<role>","offset":0,"length":4096,"expected_sha256":"<64-hex-digest>"}}
```

Each `read_artifact` call verifies the full-file `SHA-256` before returning up to **`4,096 B`** of Base64-encoded `data` along with `next_offset` and `eof` (rejecting symlinks, directory escapes, and digest mismatches) on the read-only `read_pool` lane.

### Five-Family Host Dialect Mapping

Each AI coding host uses its own naming and casing conventions for native local tools. During `initialize`, MindIE-Agent resolves the active host and binds a pure-function dialect adapter so remote NPU tools feel **identical to the host's built-in local tools**:

| Operation | `canonical`<br/>(`dsh`, `oc`, `omp`) | `claude_wb`<br/>(`cc`, `wb`) | `agy`<br/>(`agy`) | `codex`<br/>(`codex`) | `kimi`<br/>(`kimi`) | Purpose |
| --- | --- | --- | --- | --- | --- | --- |
| **KB Search** | `kb_query` | `kb_query` | `kb_query` | `kb_query` | `kb_query` | Search Four-Tier Graded Knowledge cards by SoC, CANN, or framework conditions |
| **KB Read** | `kb_explain` | `kb_explain` | `kb_explain` | `kb_explain` | `kb_explain` | Read full knowledge unit bodies and prerequisite `L1` axiom closures by ref |
| **Remote Read** | `remote_read` | `remote_Read` | `remote_read_file` | `remote_read` | `remote_Read` | Read remote text line ranges (negative offsets read tail) or images |
| **Remote Write** | `remote_write` | `remote_Write` | `remote_write_file` | `remote_write` | `remote_Write` | Atomically write remote files (`overwrite`, `create_only`, `append`) |
| **Remote Edit** | `remote_edit` | `remote_Edit` | `remote_edit_file` | `remote_edit` | `remote_Edit` | Perform exact string replacements or atomic multi-hunk `edits[]` |
| **Remote Patch** | `remote_apply_patch` | `remote_ApplyPatch` | `remote_apply_patch` | `remote_apply_patch` | `remote_ApplyPatch` | Apply patches atomically per file; inspect `changed_paths` on timeout |
| **Remote Glob** | `remote_glob` | `remote_Glob` | `remote_find_by_name` | `remote_glob` | `remote_Glob` | Find remote host or container files matching glob patterns |
| **Remote Grep** | `remote_grep` | `remote_Grep` | `remote_grep_search` | `remote_grep` | `remote_Grep` | Search remote code and logs by regex or literal string |
| **Remote List** | `remote_ls` | `remote_Ls` | `remote_list_dir` | `remote_ls` | `remote_Ls` | List remote directory entries with configurable depth |
| **Remote Shell** | `remote_bash` | `remote_Bash` | `remote_run_command` | `remote_exec_command` | `remote_Bash` | Execute remote commands; auto-backgrounds seamlessly when yield window elapses |
| **Remote Job** | `remote_job` | `remote_Task` | `remote_manage_task` | `remote_write_stdin` | `remote_Task` | Check status, stream incremental output, send `stdin`, or stop background jobs |
| **Job Handle Key** | `job_id` | `task_id` | `TaskId` | `session_id` | `task_id` | Dialect-native handle field returned for background jobs |

> **Unified `target` Addressing**: `target` is optional on every remote tool (defaulting to your active registered host/container) and accepts either a registered alias (`a3-dev`) or an inline spec `[user@]host:port[/container][:cwd]` (for example, `root@192.0.2.10:22/vllm-dev:/workspace`).

---

## Complete CLI Reference (`mindie` / `mindie-agent`)

The package installs two identical entrypoints — `mindie-agent` and its shorthand `mindie` — alongside `mindie-askpass` for non-interactive SSH authentication. Top-level routing lazy-loads only the requested subsystem so `--version`, `--help`, and `--schema` stay instant and side-effect-free.

### 1. Lifecycle, Host Setup & Health Checks

| Command | Subcommands & Key Flags | Purpose |
| --- | --- | --- |
| `mindie install` | `--host auto\|all\|<csv>`, `--dry-run`, `--upgrade`, `--airgap`, `--bundle-dir`, `--wheelhouse-dir`, `--corpora`, `--ca-bundle`, `--index-url`, `--no-uv`, `--skip-corpora`, `--privacy`, `--surface`, `--json` | Install or repair the isolated runtime slot and all 8 AI coding host integrations |
| `mindie uninstall` | `--host all\|<csv>`, `--purge-data`, `--dry-run`, `--json` | Cleanly unregister host shims and optionally remove local config/corpora |
| `mindie update` | `status \| check \| apply \| rollback` (`--airgap`, `--bundle-dir`, `--repair`, `--force`, `--json`) | Manage **Dual-Slot Atomic Upgrade & Rollback**, channel checks, and in-place repairs |
| `mindie doctor` | `--remote`, `--network`, `--json` | **Zero-disk-write** health audit for local runtime slots, remote SSH targets, and corporate proxies/CAs |
| `mindie sharing` | `status \| set <tier> \| allow-root <path> \| revoke-root <path> \| revoke` (`--json`) | Inspect or configure the 5 privacy consent tiers and authorized project root allowlists |
| `mindie mcp` | `serve [--host <id>] [--surface <csv>]`, `--schema` | Run the aggregated stdio MCP gateway |
| `mindie version` | `--version`, `-V`, `--json`, `--schema` | Print the package version or a structured `mindie.result/1` envelope |
| `mindie help` | `help [subcommand]`, `--help`, `-h` | Display global or subcommand help |

### 2. Remote Operations & Daemonless Cluster Coordination

| Command | Subcommands & Key Flags | Purpose |
| --- | --- | --- |
| `mindie remote` | `auth (setup\|status\|forget)`, `probe`, `artifact (manifest\|pull\|push)`, `validate`, `read`, `write`, `edit`, `apply-patch`, `glob`, `grep`, `ls`, `bash`, `job` | Manage SSH key profiles, stream large artifacts, and invoke remote file/shell/job primitives |
| `mindie host` | `add \| list \| show \| remove \| set-default \| auth \| mesh \| migrate` | Manage the `machines.json` fleet registry, build parallel N-node SSH meshes, and migrate legacy configs |
| `mindie probe` | `[alias]`, `--all`, `--refresh`, `--timeout`, `--json` | Concurrently probe Ascend 910B (A2), 910C (A3 dual-Die), and 950DT (A5) topology and free HBM |
| `mindie container` | `create \| bind \| inspect \| remove` (`--framework vllm-ascend\|mindie\|mindie-sd\|xllm\|generic`, `--device-ids`, `--shm-size`) | Provision, fast-reuse, or bind Ascend development containers in 1 SSH round-trip |
| `mindie lease` | `acquire \| status \| list \| heartbeat \| release \| run \| compile \| gang \| reclaim` (`--host-state-dir`) | Acquire single-host NPU dies, 0-NPU compile slots, or multi-host gang leases via `HostQueue`; enforces 3-tier health admission (`OK > Warning > Alarm` admissible with tier priority, `Critical/Fault/Error/Offline` hard-rejected) and fail-closed TTL validation |

### 3. Knowledge Base, Preflight & Zero-Context Diagnostics

| Command *(Aliases)* | Subcommands & Key Flags | Purpose |
| --- | --- | --- |
| `mindie kb`<br/>*(`knowledge`)* | `query \| explain \| distill \| sync \| publish \| redact \| lint \| publication-check \| doctor \| index` | Query, read, distill, sync, lint, redact, and publish Ascend engineering knowledge units |
| `mindie check` | `checkpoint \| env \| preflight` (`--json`, `--schema`) | **Zero-NPU preflight**: 8-byte `safetensors` header scan (missing shards, HBM fit, fake-quant MoE OOM, 32B alignment) and runtime env/`/dev/shm/hccl*` checks |
| `mindie dbg`<br/>*(`debug`, `debugger`)* | `decode-code \| triage \| slim-moe \| compare-traces \| watch` | Decode CANN/RTS error codes in `O(1)` time, stream-triage remote `plog` files in `O(1)` memory, slim MoE models, and diff traces |
| `mindie diag`<br/>*(`diagnostics`)* | `status \| bundle \| report \| prune \| trace \| slow` | Inspect local fault rings & outbox state, export `<= 1 MiB` redacted bundles, drain opt-in issue reports, and inspect slow traces |
| `mindie dfx` | `status` | Inspect live progress, heartbeats, and stall diagnostics for running simulation or profiling tasks |

### 4. Causal Performance Simulator, Profiler & Experiment Workflows

| Domain | Command *(Aliases)* | Subcommands & Key Flags | Purpose |
| --- | --- | --- | --- |
| **Simulator** | `mindie sim` | `report \| solve \| export \| export-trace \| export-xlsx \| matrix \| quickstart \| catalog \| onboard-sku \| onboard-operator \| reconcile \| diff-trace \| obs \| calibrate \| accuracy \| validate \| sweep \| sla \| efficiency \| feature-tracks \| compare \| optimize \| compose \| predict \| graph \| operators \| inspect \| build-accel \| doctor \| remote-guide \| extensions` | Pure-CPU **Five-Layer Causal Modeling Pipeline** (56 built-in catalog models + 5 workload profiles): topology solving, bilingual exports (`--lang both\|en\|zh`), zero-spill read-only mode (`--stdout-only`), host pre-flight admission (`--budget-s` / `--allow-slow-local`), `doctor --no-compile`, and 4-layer reconciliation |
| **Profiler** | `mindie profiler` (`prof`) | `capture \| analyze \| compare \| inventory \| export-sim-case \| doctor \| correlate \| comm \| advisor \| sql \| kernels \| export-raw \| inspect-op \| inspect-op-abi \| fabric-probe \| aclgraph \| version \| bench` | Controlled `msprof` / `torch_npu` steady-state capture, **Remote In-Place Streaming Analysis** (strictly read-only single-statement `sql` guard with fail-closed limit overflow), full 56-model `export-sim-case`, P15/P18 and L0 operator microbenchmarks, and headerless operator C-ABI lookup |
| **Experiment** | `mindie exp` | `init \| propose \| screen-import \| gate \| record \| status \| export \| verify \| promote-to-kb` | Scientific optimization ledger with source fingerprinting, simulation pre-screening, 4-stage AB/BA gates, structured `EXPERIMENT_NOT_FOUND` responses, and one-command KB promotion |
| **Workflow** | `mindie workflow` (`wf`) | `profile-capture \| calibrate-stack \| model-advisor \| model-ceiling` (`--budget-s`, `--allow-slow-local`, `--resume`) and `status \| list \| inspect \| resume \| reconcile \| abort` | Crash-recoverable SQLite-backed campaigns: `model-ceiling` supports budgeted sweeps with partial resume receipts, and `model-advisor` performs zero-NPU checkpoint scans to publish canonical serving plans and launch bundles |

> **Canonical Nested Routes & Compatibility Aliases**: Prefer canonical nested `mindie sim` subcommands in everyday usage: `predict (service|step|tiers|call)`, `inspect (case|structure)`, `compare (skus|study|cohorts)`, `obs (inventory|index|find|rows|validate|accuracy|scoreboard|subgraph-parity|bench-packets|diff-campaigns)`, `calibrate (record|bind-profiler)`, and `doctor` / `remote-guide` (`mindie sim doctor --no-compile` checks readiness without compiling). Flat aliases (`predict-step`, `predict-service`, `predict-tiers`, `compare-skus`, `compare-cohorts`, `study`, `structure`, `observations`) remain supported for script compatibility. `mindie sim report --from-script` normalizes `vllm-ascend` `FULL_DECODE_ONLY` wire configs via `STACK_HOOKS` and resolves local user-home HuggingFace checkpoints while emitting `<redacted>` across all outputs and error paths. Both `mindie doctor` and `mindie diag status` inspect GitHub CLI `hosts.yml` purely read-only (zero `gh` subprocesses, zero disk writes).

### `mindie sim` & Workflow Execution Contracts (Bilingual Export, Zero-Spill & Host Safety)

- **Bilingual Atomic Exports (`--lang both|en|zh`, default `both`)**: `report`, `export`, and `export-xlsx` emit paired English and Chinese workbooks (`*_en.xlsx` and `*_zh.xlsx`), a zero-CDN offline interactive `.html` workbench, a 2-Tier `trace_view.json` (`< 25 MB`), and a `< 8 KB` `agent_brief.json` by default. Deliverables are staged, `fsync`-ed, SHA-256 verified, and published atomically under `.runs/<run_id>/` with an `artifact_manifest.json` generation pointer.
- **Read-Only Zero-Spill Mode & Retired Flags**: `solve`, `sweep`, `sla`, `matrix`, `export`, `compose`, and `report` all accept `--stdout-only` to emit an inline `mindie.result/1` envelope (`<= 16,384 B`) with zero artifact writes, zero spills, and zero bytecode/DFX directory writes. The legacy scalar `--prefix-hit-rate` flag is retired in favor of structured workload and prefix-cache session profiles (`--workload`, `--prefix-cache-mode`, `--prefix-read-mode`, `--prefix-cache-key`).
- **Pre-Flight ETA Admission & Process Safety**: Before launching heavy sweeps (`solve`, `sweep`, `sla`, `matrix`, `export`, `compare-skus`, and `workflow model-ceiling`), the runtime probes cgroup-aware CPU, available RAM, swap/commit pressure, and C11 acceleration readiness. When estimated local ETA exceeds `120 s` on a constrained or unaccelerated host (or host memory pressure is `critical`), it fails fast with exit code `3` (`status: "local_compute_insufficient"`, `decision: "offload_recommended"`) and four actionable remedies: remote offload (`--target auto`), local C11 build (`mindie sim build-accel`), search-space narrowing, or explicit override via `--allow-slow-local` / `--budget-s <seconds>` / `MINDIE_SIM_BUDGET_S`.
- **`stderr`-Only Heartbeats & Partial Resume Receipts**: Progress frames (`mindie-sim-heartbeat/1`) emit strictly to `stderr` (disable with `--quiet` or `MINDIE_DFX_HEARTBEAT=0`), guaranteeing `0` stdout contamination under `--json` or `--stdout-only`. On `SIGINT`/`SIGTERM` (exit code `130`), worker trees terminate cleanly within **`<= 2 s`** with `0` orphan processes. Passing `--budget-s <seconds>` and `--allow-slow-local` to `mindie workflow model-ceiling` (including `--resume <campaign_id>`) preserves completed grid cells and emits structured partial receipts (`partial_budget_exceeded` / `domain_outcome: "partial"`) for exact resumption.

### High-Frequency CLI Examples

```bash
# 1. Register a remote Ascend host, configure SSH keys, and probe NPUs & containers
mindie host add a3-dev --host 192.0.2.10 --user root --machine-type A3 --default
mindie host auth a3-dev --prompt --discover
mindie probe a3-dev --refresh

# 2. Run zero-NPU checkpoint header and environment preflight checks before launch
mindie check preflight --json

# 3. Decode Ascend error codes and stream-triage remote CANN plogs in place
mindie dbg decode-code EZ9999
mindie dbg triage a3-dev --root /root/ascend/log --window-sec 600 --json

# 4. Solve optimal serving topology on pure CPU and export Excel + MindStudio Insight trace
mindie sim quickstart
mindie sim report --model qwen3-32b --hardware a3 --num-devices 8 --context 32k --deployment-mode colocated --tpot-ms 25 --out-dir ./sim_out

# 5. Inspect versioned Ascend operator ABIs without CANN headers or build a cold-L2 standalone repro
mindie profiler inspect-op-abi --version 9.3 --list
mindie profiler inspect-op-abi aclnnFusedInferAttentionScoreV2 --version 9.3 --json
mindie profiler fabric-probe --world-sizes 2 --aicpu --fit-p18 --dry-run

# 6. Run a 4-die benchmark under a conflict-free HostQueue lease or resume an interrupted workflow
mindie lease run a3-dev --count 4 --per-die-hbm-mb 40000 -- pytest tests/npu_smoke.py
mindie workflow list --json
mindie workflow resume <campaign_id>
```

---

## Four-Tier Graded Knowledge Retrieval & Distillation

MindIE-Agent ships with a structured Ascend engineering corpus (`535` units and `117` empirical evidence files across 9 domains: `vllm-ascend`, `operators`, `infer-core`, `infer-distributed`, `infer-observability`, `infer-ops-compat`, `mindie-sd`, `xllm`, and `agent-engineering`). See the [Glossary](./glossary.en.md) for formal definitions.

### Four-Tier Graded Knowledge Units

1. **Hardware & Software Axioms (`L1`)**: Physical chip specifications, alignment invariants, CANN/framework compatibility rules, and reproduced baseline measurements.
2. **Troubleshooting SOPs (`L2`)**: Step-by-step diagnostic playbooks keyed to specific CANN/RTS error signatures, HCCL hangs, graph-capture failures, or precision drift.
3. **Engineering Workflows (`L3`)**: End-to-end procedures for 0-day model bring-up, distributed feature integration, and profiling loops.
4. **Verified Optimization Patterns (`L4`)**: Battle-tested code and configuration optimizations backed by before/after hardware evidence, explicit applicability preconditions, and `rejected_history` so agents never repeat dead ends.

### Querying, Local Distillation & Safe Publishing

```bash
# Search navigation cards matched against your hardware and framework conditions
mindie kb query "ACLGraph capture stream mismatch" \
  --conditions '{"soc":"Ascend910C","framework":"vllm-ascend"}' \
  --token-budget 1200 --json

# Read full unit bodies and prerequisite L1 axioms (pin @<rev> when intent="reference")
mindie kb explain mindie://vllm-ascend/aclgraph/<unit_id>@1 --intent reference --json

# Distill a verified fix into local/ (isolated from public feeds/, never overwritten on sync)
mindie kb distill \
  --title "Fix HCCL timeout under uneven DP batch padding" \
  --domain infer-distributed \
  --observation "Rank 0 stalls in AllReduce when decode batch=1" \
  --root-cause "Uncoordinated dummy forward graph path across DP ranks" \
  --fix "Align dummy forward token count across all DP ranks before graph replay" \
  --dry-run --json

# Sync public feeds/ atomically (or set MINDIE_KB_FEEDS_ROOT for direct read-only lookup)
mindie kb sync --json
```

> **Outbound Publishing Gate**: `mindie kb publish` requires explicit opt-in consent (`contribute-kb` or `contribute-all` for an authorized project root via `mindie sharing`) and passes every staged file through fail-closed dual-layer redaction (`redact_local` + `gitleaks >= 8.30.1`). See [Privacy & Security](./privacy-and-security.en.md).

---

## Structured JSON Output Contracts & Exit Codes

Every core CLI command supports `--json` (or `MINDIE_OUTPUT_FORMAT=json`) to emit a deterministic `mindie.result/1` JSON envelope, and `--schema` to emit a zero-I/O `mindie-cli-schema/1` specification for automated agent discovery:

```bash
mindie --schema
mindie remote --schema
mindie --version --json
```

### `mindie.result/1` Tri-State Outcome & Receipt Honesty Fields

| Field | Type / Values | Meaning |
| --- | --- | --- |
| `outcome` | `"succeeded" \| "failed" \| "unknown"` | **Tri-State Outcome**: cleanly separates verified success, deterministic failure, and uncertain external writes — never masking failures as empty success |
| `effect_state` | `"not_applied" \| "completed" \| "failed" \| "unknown"` | Tracks whether external state changed; `"unknown"` enforces `retryable: false` and attaches an explicit `reconcile_command` |
| `payload` / `spill` | `object \| null` | Structured command output; payloads exceeding the CLI inline threshold (`16,384 B` default) spill cleanly to disk with a SHA-256 `spill` pointer (`--stdout-only` disables spills) |
| `input_repair` | `InputRepairHint[]` | Deterministic one-step self-repair hints (`field`, `expected`, `example`) on invalid arguments so agents self-correct in one turn |
| `degraded` / `degraded_reasons` | `bool` / `DegradedReason[]` | **Fail-Closed Execution (Zero Silent Fallback)**: any explicit degraded path surfaces structured reason codes and impact |
| `receipt_unconfirmed` / `receipt_warning` | `bool` / `string \| null` | **Receipt Honesty**: if a primary operation succeeded but local receipt bookkeeping failed, `exit_code` remains `0` (`is_error: false`) with an explicit warning |

### Profiler trace structure

`mindie profiler analyze` reports the primary backbone depth in `layer_count` and measured scopes in `components`, including draft and vision scopes when present. `step_source` is `native_marker` for exported step markers, `inferred_forwards` for complete primary forwards, or `none` when neither is available. `complete_forward_count` counts complete forwards across all components. When a count is unavailable, `unsliceable_reason` carries one reason code.

The full report records each measured forward's nanosecond bounds, 0-based CSV data row indices, graph/model IDs, and endpoint. CANN `step_trace_time.csv` exports with a blank `Step` and no start column retain their metrics in `step_accounting.cann_summary_by_rank`.

### Unified Exit Codes (`ExitCode`)

| Code | Constant | Meaning & Recommended Action |
| --- | --- | --- |
| `0` | `OK` | Operation succeeded (including primary success with `receipt_warning`) |
| `1` | `RUNTIME_ERROR` | Runtime execution failure or corrupt state file (inspect `error_code` and `remediation`) |
| `2` | `USAGE_ERROR` | Invalid CLI arguments, unknown subcommand, or validation error (check `input_repair` or run `--schema`) |
| `3` | `DOMAIN_GATE_3` | Domain gate stop (for example, `sim` pre-flight ETA admission `local_compute_insufficient` / `offload_recommended`, `partial_budget_exceeded`, infeasible SLA, incomparable `profiler compare` signatures, or `exp gate` duplicate/screened-out rejections) |
| `4` | `DOMAIN_GATE_4` | Domain consistency violation (for example, trace conservation or timing contradiction) |
| `10` | `PRECONDITION_DENIED` | Environment precondition denied (for example, WSL2 DrvFS `/mnt/c` target, missing signed Python 3.11+, or invalid corporate CA bundle) |
| `11` | `UNCERTAIN` / `LOCK_DEFERRED` | Uncertain external side effect (run `reconcile_command` before retrying) or concurrent `update.lock` contention |
| `130` | `CANCELLED` | Interrupted by user (`SIGINT` / `SIGTERM` / `Ctrl+C`, with `<= 2 s` zero-orphan child cleanup) |

---

## Protocol Safeguards & Environment Variables

<details>
<summary><b>Expand MCP concurrency lanes, input hygiene rules, and environment variable reference</b></summary>

### MCP Framing, Concurrency & Input Hygiene

- **Dual Wire Framing**: `MCPStdioServer` auto-detects both LSP `Content-Length` headers and NDJSON (`jsonl`) lines up to `32 MiB` per frame while guaranteeing zero stray bytes on `stdout` before handshake.
- **Lane-Isolated Daemon Pools & Clean EOF Exit**: Spawns `0` worker threads until the first tool call (idle RSS `<= 40 MiB`), then isolates read-only calls (`kb_*`, `read`, `glob`, `grep`, `ls`, read-only job queries, and `sim read_artifact`) on `read_pool` from mutating/compute calls (`write`, `edit`, `apply_patch`, `bash`, `stdin`, `stop`, and Sim sweeps) on `mut_pool`. Backed by a bounded daemon-thread pool and a `5 s` release-channel check deadline (`10 s` fetch timeout) so `mindie mcp serve` exits immediately on `stdin` EOF without hanging.
- **Strict Input Hygiene & Zero Plaintext Passwords**: Every tool schema enforces `additionalProperties: false` and rejects `password`, `ssh_password`, undeclared `_mindie_*` keys, and sandbox-bypass controls (`dangerouslyDisableSandbox`, `sandbox_permissions`) in `< 0.1 ms`. SSH credentials are managed exclusively via `mindie remote auth setup` or `~/.mindie/ssh/id_ed25519`.
- **Timeout Arithmetic & Cascading Cancellation**: Enforces `outer_timeout >= sum(inner_budgets) + cleanup_grace` (`660 s >= 600 s + 60 s` default host budget; `budget_s <= 610 s` inside the `630 s` hard watchdog with `>= 10 s` grace for `mindie_workflow` Sim calls) and propagates MCP `notifications/cancelled` and Codex `mindie_interrupt` signals to active local and remote child processes.

### Core Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `MINDIE_DATA_HOME` | POSIX: `~/.local/share/mindie-agent`<br/>Windows: `%LOCALAPPDATA%\mindie-agent` | Root directory for isolated runtime slots, `current/mindie_shim.py`, managed Sim `.runs/` store, experiment ledgers, and corpora |
| `MINDIE_CONFIG_HOME` | `~/.mindie` | Configuration directory for `privacy.json`, `machines.json`, and SSH key profiles |
| `MINDIE_CACHE_HOME` | `$MINDIE_DATA_HOME/cache` | Same-volume cache directory for throttled update-check state and compiled C11 accelerator binaries |
| `MINDIE_DIAGNOSTICS_ROOT` | `$MINDIE_DATA_HOME/diagnostics` | Root directory for the `4 × 1 MiB` write-redacted fault ring and lazy SQLite outbox |
| `MINDIE_OUTPUT_FORMAT` | Unset (human-readable text) | Set to `json` to emit `mindie.result/1` JSON across CLI commands by default |
| `MINDIE_SIM_BUDGET_S` | Unset (per-command default) | Global wall-clock budget in positive finite seconds for `mindie sim` sweeps and `workflow model-ceiling` (equivalent to `--budget-s`) |
| `MINDIE_DFX_HEARTBEAT` | `1` (enabled) | Set to `0` to suppress `stderr` `mindie-sim-heartbeat/1` progress frames (equivalent to `--quiet`) |
| `MINDIE_KB_FEEDS_ROOT` | Unset | Point directly at an unpacked read-only corpus tree without running `kb sync` |
| `MINDIE_COORD_HOST_STATE_DIR` | `/var/tmp/mindie-coord/v2` | Remote state directory for the `HostQueue` daemonless lease engine |
| `MINDIE_MCP_READ_WORKERS` / `MINDIE_MCP_MUT_WORKERS` | `6` (`4..8`) / `4` (`2..4`) | Tune read-only and mutating worker pool concurrency in `MCPStdioServer` |
| `MINDIE_MCP_EXPOSE_ADMIN` | `0` | Set to `1` to expose the restricted `remote_admin` MCP tool |

</details>
