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
  CLI["On-Demand Lazy CLI<br/>mindie / mindie-agent<br/>(24 Subcommand Groups · Fast Cold Start)"]
  KB["Four-Tier Graded Knowledge<br/>(542 Units · 9 Domains)"]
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
| **Unified Lazy CLI** (`mindie` / `mindie-agent`) | 24 canonical subcommands + 6 short aliases with universal `--json` and `--schema` introspection | Provision hosts/containers, acquire conflict-free NPU leases via `HostQueue`, run the Five-Layer Causal Modeling Pipeline (`sim`), analyze `msprof` traces in place (`profiler`), triage faults (`dbg`), record experiments (`exp`), and load worker tool guides progressively (`guide`) |

---

## Natural-Language Recipes: What to Ask Your AI Agent

No slash commands or activation prompts are required after installation. Open **Claude Code, OpenAI Codex CLI, Google Antigravity, Kimi CLI, OpenCode, DSH, WorkBuddy, OMP, or ZCode** and ask naturally:

| What You Ask Your Agent | What Happens Under the Hood | What You Get Back |
| --- | --- | --- |
| *"Connect to `dev@192.0.2.10`, check the NPU models and running containers, and set it as my default target."* | Guides secure credential setup via `mindie host auth` / `mindie probe` → inspects Ascend 910B (A2), 910C (A3), or 950DT (A5) topology and Docker containers | Passwordless SSH key registered, default target alias saved, and a per-device HBM capacity & container summary |
| *"Before we allocate real NPUs, simulate 128K-context serving on 32 Ascend 910C (A3) dies — which parallel & Prefill/Decode layout meets TPOT <= 30 ms?"* | Runs `mindie sim sweep` / `mindie sim predict --service` / `mindie sim compare` through the pure-CPU single-graph sovereign simulator | Per-die HBM memory receipt, ranked feasible parallel/PD candidates, counterfactual intervention deltas (`ModelingComparison`), and bidirectional bottleneck attribution (`CausalExplainMap`) |
| *"Our `vllm-ascend` graph capture inside the remote container failed with `EZ9999` and `507015` — find the root cause and patch it."* | Calls `kb_query` with chip/framework conditions → streams `mindie dbg decode-code` and `mindie dbg triage` remotely → applies and tests the fix via `remote_*` tools | Instant error-code explanation, root-cause stack frame without downloading multi-GB `plog` trees, matched Troubleshooting SOP (`L2`), and a verified patch |
| *"Analyze the `msprof` capture under `/data/prof_run1` on the remote server and tell me whether Decode is compute-, memory-, or HCCL-bound."* | Runs `mindie profiler analyze --root /data/prof_run1 --auto-step` via **Remote In-Place Streaming Analysis** | Multi-GB raw SQLite/trace files stay on the server; you receive a compact JSON/summary breakdown of top kernels, communication share, and pipeline bubbles |
| *"This 8-NPU dev box is shared with teammates — lease 2 free dies and run our operator smoke suite safely."* | Executes `mindie lease run default --count 2 -- <cmd>` through the **Daemonless Device Lease Queue (`HostQueue`)** | Verifies free per-die HBM, binds isolated `ASCEND_RT_VISIBLE_DEVICES` under a **Monotonic Fence Token**, and releases the lease automatically on exit |

---

## MCP Tool Catalog & Nine-Host Dialect Mapping

Host integrations launch the MCP gateway automatically through the Stable Entry Shim, and custom MCP clients can invoke it directly:

```bash
mindie-agent mcp serve [--host <codex|cc|agy|dsh|kimi|wb|oc|omp|zcode>] [--surface <all|remote|kb|workflow>]
# Inspect the CLI option schema with zero side effects
mindie-agent mcp --schema
```

### Selecting Tool Surfaces (`--surface`)

Combine multiple surfaces with commas when needed (for example, `--surface all,workflow`):

- `all` *(default)*: Exposes **2 Four-Tier Graded Knowledge tools** + **9 remote NPU development tools** (**11** resident tools total).
- `kb`: Exposes only `kb_query` and `kb_explain` for lightweight local Ascend Q&A.
- `remote`: Exposes only the 9 remote file, search, shell, and background-job primitives.
- `workflow` *(opt-in, `< 450 B` schema)*: Adds `mindie_workflow` to start, inspect, resume, reconcile, or abort resumable hardware stack calibration (`calibrate-stack`), and to invoke bounded causal simulation and chunked artifact reads (`workflow: "sim"`).
- **Admin & Interrupt Channels**: Setting `MINDIE_MCP_EXPOSE_ADMIN=1` exposes `remote_admin` (`probe`, `auth_status`, `artifact_pull`, `artifact_push` — passwords strictly prohibited). Codex CLI's native 3-second `Interrupt` hook invokes the inline `mindie_interrupt` control handler without adding entries to `tools/list`.

### Invoking Causal Simulation (`sim`) & Bounded Artifact Reads via `mindie_workflow`

With `--surface workflow` or `--surface all,workflow` enabled, agents invoke the causal simulator directly through `mindie_workflow` (`action: "start"`, `workflow: "sim"`, omitting `campaign_id`). Supported `params.subcommand` values map 1:1 to the 8 canonical CLI subcommands — `explain`, `predict`, `compare`, `reconcile`, `sweep`, `catalog` (optional positional `params.name`), `calibrate`, `ceiling` — plus read-only chunked artifact retrieval `read_artifact`. Remaining CLI options map to `snake_case` scalar keys in `params` (boolean switches set to `true`; repeatable parameters `arm`, `combine`, `override`, and `fit` accept non-empty string arrays). The server injects `--json` automatically and blocks host-side output/control keys (`out`, `output`, `receipt`, `schema`, `help`).

```json
{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"mindie_workflow","arguments":{"action":"start","workflow":"sim","params":{"subcommand":"sweep","model":"qwen3-8b","hardware":"a3","num_devices":8,"tp_grid":"1,2,4","mode":"step","admission_tier":"structural_probe","budget_s":60,"allow_slow_local":true}}}}
```

This example selects `structural_probe` via `params.admission_tier` (choices: `certified_shipping`, `structural_probe`, `counterfactual_hypothesis`). The default `certified_shipping` tier enforces the sealed five-tuple ledger and rejects uncertified combinations; pass `structural_probe` or `counterfactual_hypothesis` explicitly for uncertified structural analysis or counterfactual exploration (probe outputs cannot serve as certified performance evidence). Invalid keys or retired historical aliases fail closed with structured `SimDiagnosticError` diagnostics and one-step repair hints.

- **Watchdog & Execution Budgets**: `budget_s` must be a positive finite number at most **`610 s`** (hard MCP watchdog `630 s`, default `300 s`, reserving `>= 10 s` cleanup grace after child budget expiry); `allow_slow_local` must be a boolean. When pre-flight ETA admission advises offload, the tool returns `isError: true` with `status: "local_compute_insufficient"`, `decision: "offload_recommended"`, host RAM/swap telemetry, and concise `recommended_actions`.
- **Zero-`_meta` Default + Optional Progress Streaming**: Standard calls require zero `_meta`, zero nonces, and zero prior hooks. Optionally pass standard MCP `tools/call.params._meta.progressToken` to stream `notifications/progress` frames carrying structured `mindie-sim-heartbeat/1` telemetry (`completed`, `total`, `elapsed_s`, `eta_s`, `active_workers`, `rss_mb`, `c11_active`).
- **Bounded Replies (`<= 8,192 B`) & SHA-256 Verified `read_artifact`**: Complete serialized Sim JSON-RPC replies are capped at **`8,192 B`**. Oversized results spill atomically into the managed store `$MINDIE_DATA_HOME/sim/.runs/<run_id>/` behind an opaque `artifact://<run_id>/<role>` descriptor (`stdout_only: true` forwards `--stdout-only` on non-`catalog` subcommands and disables MCP spill writes). Read chunks safely via `read_artifact`:

```json
{"action":"start","workflow":"sim","params":{"subcommand":"read_artifact","artifact_id":"artifact://<run_id>/<role>","offset":0,"length":4096,"expected_sha256":"<64-hex-digest>"}}
```

Each `read_artifact` call verifies the full-file `SHA-256` before returning up to **`4,096 B`** of Base64-encoded `data` along with `next_offset` and `eof` (rejecting symlinks, directory escapes, and digest mismatches) on the read-only `read_pool` lane.

### Five-Family Host Dialect Mapping

Each AI coding host uses its own naming and casing conventions for native local tools. During `initialize`, MindIE-Agent resolves the active host and binds a pure-function dialect adapter so remote NPU tools feel **identical to the host's built-in local tools**:

| Operation | `canonical`<br/>(`dsh`, `oc`, `omp`) | `claude_wb`<br/>(`cc`, `wb`, `zcode`) | `agy`<br/>(`agy`) | `codex`<br/>(`codex`) | `kimi`<br/>(`kimi`) | Purpose |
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

> **Unified `target` Addressing**: `target` is optional on every remote tool (defaulting to your active registered host/container) and accepts a registered alias (`a3-dev`), a bare-host override (`a3-dev-host`, bypassing any default container bound to the alias), a container override (`a3-dev/<container>`), or an inline spec `[user@]host:port[/container][:cwd]` (for example, `root@192.0.2.10:22/vllm-dev:/workspace`).

Omit `target` only when a default is configured. Otherwise supply an authorized alias or an explicit host and port. Use local tools for local files.

On Linux, MCP requests can reuse the same connection. Finishing a request leaves the connection available to other requests. Check operation status before acting on a disconnect.

For `kb_explain`, place one versioned reference returned by `kb_query` in the
`refs` array. When the unit and its prerequisites exceed a single reply, read
the complete prerequisites in `requires` first. Follow `continuation_hint`
and retry in the same session with the same conditions and intent. Increase
`token_budget` if requested. Wait for the target body in `units` and check
applicability before acting.
If a batch exceeds the budget, compare the delivered bodies with the original
`refs` and request each missing ref separately. The `budget_excluded` list
can be incomplete. A file pointer alone does not confirm delivery.

---

## Complete CLI Reference (`mindie` / `mindie-agent`)

The package installs two identical entrypoints — `mindie-agent` and its shorthand `mindie` — alongside `mindie-askpass` for non-interactive SSH authentication. Top-level routing lazy-loads only the requested subsystem so `--version`, `--help`, and `--schema` stay instant and side-effect-free.

### 1. Lifecycle, Host Setup & Health Checks

| Command | Subcommands & Key Flags | Purpose |
| --- | --- | --- |
| `mindie install` | `--host auto\|all\|<csv>`, `--dry-run`, `--upgrade`, `--airgap`, `--bundle-dir`, `--wheelhouse-dir`, `--corpora`, `--ca-bundle`, `--index-url`, `--no-uv`, `--skip-corpora`, `--privacy`, `--surface`, `--json` | Install or repair the isolated runtime slot and all 9 AI coding host integrations |
| `mindie uninstall` | `--host all\|<csv>`, `--purge-data`, `--dry-run`, `--json` | Cleanly unregister host shims and optionally remove local config/corpora |
| `mindie update` | `status \| check \| apply \| rollback` (`--airgap`, `--bundle-dir`, `--repair`, `--force`, `--json`) | Manage **Dual-Slot Atomic Upgrade & Rollback**, channel checks, and in-place repairs |
| `mindie doctor` | `--remote`, `--network`, `--json` | **Zero-disk-write** health audit for local runtime slots, remote SSH targets, and corporate proxies/CAs |
| `mindie sharing` | `status \| set <tier> \| allow-root <path> \| revoke-root <path> \| revoke` (`--json`) | Inspect or configure the 5 privacy consent tiers and authorized project root allowlists |
| `mindie mcp` | `serve [--host <id>] [--surface <csv>]`, `--schema` | Run the aggregated stdio MCP gateway |
| `mindie guide` | `list \| show <topic>` (`bootstrap \| profile \| model \| stack \| replay \| verify`, `--json`, `--schema`) | **Zero-disk-write** progressive loader for autonomous bootstrap, profiling, roofline modeling, full-stack open-source CANN/HCCL/IR discovery, replay, and verification guides (identical across all 9 hosts) |
| `mindie version` | `--version`, `-V`, `--json`, `--schema` | Print the package version or a structured `mindie.result/1` envelope |
| `mindie help` | `help [subcommand]`, `--help`, `-h` | Display global or subcommand help |

### 2. Remote Operations & Daemonless Cluster Coordination

| Command | Subcommands & Key Flags | Purpose |
| --- | --- | --- |
| `mindie remote` | `auth (setup\|status\|forget)`, `probe`, `artifact (manifest\|pull\|push)`, `validate`, `read`, `write`, `edit`, `apply-patch`, `glob`, `grep`, `ls`, `bash`, `job` (`--host-only` / `--container <name>`) | Manage SSH key profiles, stream large artifacts, and invoke remote file/shell/job primitives with explicit bare-host or container overrides |
| `mindie host` | `add \| list \| show \| remove \| set-default \| auth \| mesh \| migrate` | Manage the `machines.json` fleet registry, build parallel N-node SSH meshes, and migrate legacy configs |
| `mindie probe` | `[alias]`, `--all`, `--refresh`, `--timeout`, `--json` | Concurrently probe Ascend 910B (A2), 910C (A3 dual-Die), and 950DT (A5) topology and free HBM |
| `mindie container` | `list \| create \| bind \| unbind \| inspect \| remove` (`--framework vllm-ascend\|mindie\|mindie-sd\|xllm\|generic`, `--mount/-v`, `--no-bind`, `--device-ids`, `--shm-size`) | List, provision (default `--privileged` with automatic Ascend driver/firmware/toolchain mounts), fast-reuse, bind, or unbind Ascend development containers (`--no-bind` preserves default routing) |
| `mindie lease` | `acquire \| status [--all] \| list [--host H] [--all\|--include-expired\|--active-only] \| heartbeat \| renew \| release \| run [--service-port auto[:N] --wait S] \| compile \| gang \| reclaim` (`--host-state-dir`) | Acquire single-host NPU dies (anti-fragmentation buddy placement + multi-port `--service-port auto[:N]`), 0-NPU compile slots, or multi-host gang leases via `HostQueue`; `status` and `list` hide released/expired history by default (`--all` for full history, `list --include-expired` to include expired entries honestly marked `expired`); enforces 3-tier health admission (`OK > Warning > Alarm` admissible with tier priority, `Critical/Fault/Error/Offline` hard-rejected) and fail-closed TTL validation |

### 3. Knowledge Base, Preflight & Zero-Context Diagnostics

| Command *(Aliases)* | Subcommands & Key Flags | Purpose |
| --- | --- | --- |
| `mindie kb`<br/>*(`knowledge`)* | `query \| explain \| distill \| sync \| publish \| redact \| lint \| publication-check \| doctor \| index` | Query, read, distill, sync, lint, redact, and publish Ascend engineering knowledge units |
| `mindie check` | `checkpoint \| env \| comm \| fabric \| preflight` (`--json`, `--schema`) | **Zero-NPU preflight**: 8-byte `safetensors` header scan (missing shards, HBM fit, fake-quant MoE OOM, 32B alignment), runtime env/`/dev/shm/hccl*`, communication, and Ascend 950 physical fabric checks |
| `mindie dbg`<br/>*(`debug`, `debugger`)* | `decode-code \| triage \| exception \| sanitize \| slim-moe \| precision \| compare-traces \| aclgraph \| capsule \| memory \| watchpoint \| watch` | Decode CANN/RTS error codes in `O(1)` time, stream-triage remote `plog` files in `O(1)` memory, symbolize `507015`/`507035` device fault PCs (`exception`), run timeout-isolated `mssanitizer`/`npu-check` checks emitting canonical reports (`sanitize`), slim MoE models, diff tensor precision & storage aliases, guard ACLGraph replay, and package Safe Capsules |
| `mindie diag`<br/>*(`diagnostics`)* | `status \| outbox \| bundle \| report \| prune \| trace \| slow` | Inspect local fault rings & outbox state, export `<= 1 MiB` redacted bundles, drain opt-in issue reports, and inspect slow traces |
| `mindie dfx` | `status` | Inspect live progress, heartbeats, and stall diagnostics for running simulation or profiling tasks |

### 4. Causal Performance Simulator, Profiler & Experiment Workflows

| Domain | Command *(Aliases)* | Subcommands & Key Flags | Purpose |
| --- | --- | --- | --- |
| **Simulator** | `mindie sim` | `explain \| predict \| compare \| reconcile \| sweep \| catalog \| calibrate \| ceiling \| formula-score` | Pure-CPU **single-graph sovereign causal simulator** (51 model configs + 90 curated checkpoints + 5 workload profiles): unified `--from-script` (`from_launch()`), `--format text\|md\|json`, atomic `--out`, `--json`, `--stdout-only`, `--schema`, structured `SimDiagnosticError`, ordered trace reconciliation, and stateless multi-SKU/PD Pareto `ceiling` solver |
| **MegaKernel** | `mindie kernel` | `scaffold \| init \| tile-solve \| check \| build \| jit \| comm-fusion \| verify \| overlay` | Model- and trace-driven MegaKernel work orders, clean-room starter motifs (including `TileLang` GEMM template), pure-Python AISS-style SRAM/sync/Split-K tile solver (`tile-solve`), explicit canonical SKU and `purpose`-isolated Direct-ELF/shared/5-PIPE ablation builds & offline compile-log explanation (`build --explain-log`), bounded in-process `A -> B -> A` JIT hot-swap sessions & capability probes (`jit`), dual-die `UBMEM`/`URMA`/`HCOMM` capability probes, `U(s,r)` route conservation, slot/credit FSM & overlap benchmarking (`comm-fusion`), universal/ELF verification gates (with cross-image `--sanitizer-report` / `--require-sanitizer` binding), and zero-invasion symlink overlays |
| **Profiler** | `mindie profiler` (`prof`) | `capture \| analyze \| compare \| reconcile \| inventory \| export-sim-case \| doctor \| correlate \| comm \| advisor \| sql \| kernels \| op-pipe \| export-raw \| build-shim \| inspect-op \| inspect-op-abi \| fabric-probe \| aclgraph \| version \| bench` | Controlled `msprof` / `torch_npu` steady-state capture, **Remote In-Place Streaming Analysis** (including `op-pipe` BIU/`.npu-rep`/24B&32B CycleRing/signed 5-PIPE ablation analysis & isolated collection, plus strictly read-only single-statement `sql` guard with fail-closed limit overflow), full 56-model `export-sim-case`, P15/P18 and L0 operator microbenchmarks, and headerless operator C-ABI lookup |
| **Experiment** | `mindie exp` | `init \| task (plan\|add\|next\|claim\|renew\|requeue\|submit\|list\|recover) \| journal (add\|update\|list\|invalidate\|frontier\|critic) \| factor-contrast (factors\|record\|list\|show\|serving-accept) \| propose \| screen-import \| gate \| record \| list \| evaluate \| compare \| promote \| rollback \| status \| campaign \| export \| verify \| promote-to-kb` | Scientific optimization ledger with multi-island hypothesis search journal (`journal` typed metric units/directions/workloads, `compile_only` + 3-decision promotion & `fast_track`/`core_codesign` role tracking, premise invalidation/re-opening, and fail-closed Critic gate with `--expected-journal-rev` optimistic locking and `stop_interrupted`), strict 3-category experiment isolation (`record` requires explicit `--build-purpose` and `--experiment-class`, keeping `pipe_drop`/`debug_trace` diagnostics blocked from promotion; `factor-contrast` exposes all five leaf commands `factors`/`record`/`list`/`show`/`serving-accept` atomically binding single-factor `F` vs `F-i` ablations and serving AB/BA + rollback acceptance via `--expected-journal-rev` before `promote` binds comparison identity via `--promotion-scope unit_op\|serving`, `--require-serving-acceptance`, `--baseline`/`--baseline-exp-id`, `--launch-cmd-sha256`, `--workload-digest`, `--overlay-sha256`, and `--evidence-rev`), recomputable same-source JIT fingerprinting, simulation pre-screening, 4-stage AB/BA gates, and one-command KB promotion |
| **Workflow** | `mindie workflow` (`wf`) | `calibrate-stack` and `status \| list \| inspect \| resume \| reconcile \| abort` | Crash-recoverable SQLite-backed stack calibration (`calibrate-stack`) with stage resume, reconciliation, SHA-256 bundle sealing, and cooperative abort; capture and deployment planning live directly on composable primitives (`profiler`, `check checkpoint`, `sim ceiling`) |

> **9 Canonical `mindie sim` Subcommands**: `explain` (bidirectional `Spec -> Policy -> Op -> Kernel -> Bottleneck` causal attribution with `--spec-field`, `--kernel-id`, `--bottleneck`, and `--against-trace`), `predict` (single-step `--step` default or `--service` TTFT/TPOT/throughput prediction), `compare` (controlled counterfactual `--arm` / `--combine` / `--interventions` comparison), `reconcile` (predicted kernels vs. observed `--trace` CSV/JSON or 4-layer `--case`/`--capture`/`--kernel-csv` captures), `sweep` (`--tp-grid`..`--graph-capture-grid`, `--override-grid`, `--mode step|service`, `--rank-by`, `--budget-s`, `--allow-slow-local`, preserving OOM & failure records), `catalog` (`[name]`, `--models`, `--hardware`, `--presets`, `--quant`, `--search`), `calibrate` (`--sku`, `--bundle`, `--fit`, `--campaign-id`), `ceiling` (stateless multi-SKU / colocated-vs-PD Pareto frontier solver, 4D efficiency decomposition, and `< 8 KB` `agent_brief`), and `formula-score` (per-kernel resource floors, calibrated projections and measurement gates). Both `mindie doctor` and `mindie diag status` inspect GitHub CLI `hosts.yml` purely read-only (zero `gh` subprocesses, zero disk writes).

### Offline MegaKernel work orders and promotion

Repeat `--model-config` (accepts checkpoint directories directly with automatic sibling `quant_model_description.json` loading, disableable via `--no-quant-desc`; `--sku` accepts aliases such as `A5`, `Ascend950DT`, and `A3`) to plan several checkpoints in one command. Passing a real profiler `--trace "$kernel_csv"` (`kernel_details.csv` or `op_summary.csv`) also generates `trace_hotspots.md` ranking recoverable microseconds and recommended DSL tiers. Each batch `--quant-desc` must share a directory with exactly one supplied config. The root `scaffold_plan.json` indexes the per-model directories, and `--force` atomically replaces an existing output directory. Name collisions and invalid inputs stop the batch before publication.

```bash
mindie-agent kernel scaffold --model-config "$model" --sku A5 \
  --trace "$kernel_csv" --out "$orders" --force --json
# Use separate output directories for Direct-ELF vs TileLang starters so TileLang never overwrites kernel.asc
mindie-agent kernel init --motif mix_1c2v_gemm_epilogue --sku Ascend950DT_9582 --out "$elf_starter" --force --json
mindie-agent kernel init --motif mix_1c2v_gemm_epilogue --backend tilelang --sku Ascend950DT_9582 --out "$tilelang_starter" --force --json
mindie-agent kernel tile-solve --problem "$problem" --top-k 4 --emit-resource-plan "$out" --json
mindie-agent kernel build --source "$elf_starter/kernel.asc" --sku Ascend950DT_9582 --syntax-only --json
mindie-agent kernel build --explain-log "$compile_log" --json
mindie-agent kernel build --kind shared --source "$elf_starter/kernel.asc" --output "$out" --sku Ascend950DT_9582 --debug-trace --json
# --ablate-all applies ONLY to a genuinely 5-pipe-capable Direct-ELF source (scalar MIX starters reject MINDIE_DROP_PIPE_*)
mindie-agent kernel build --kind elf --source "$five_pipe_src" --entry "$entry" --abi "$abi" --output "$out" --sku Ascend950DT_9582 --ablate-all --json
mindie-agent kernel jit --plan "$plan_file" --dry-run --json
mindie-agent kernel jit --plan "$plan_file" --launcher-so "$LAUNCHER_SO" --json
mindie-agent kernel jit --plan "$plan_file" --no-graph-capture --json
mindie-agent kernel jit --probe-capabilities --json
mindie-agent kernel comm-fusion --probe-capabilities --offline --sku Ascend950DT_9582 --json
mindie-agent kernel comm-fusion --plan "$plan_file" --dry-run --json
mindie-agent kernel comm-fusion --verify-overlap "$TRACE" --json
mindie-agent kernel comm-fusion --bench-2die --backend HCOMM --low-bit-dtype int8 --num-chunks 4 --chunk-rows 64 --hidden-dim 256 --ffn-dim 512 --credit-depth 2 --warmup 2 --iters 5 --out "$out/comm_fusion_bench.json" --json
mindie-agent profiler op-pipe --ablation-json "$ABLATION" --json
mindie-agent profiler op-pipe --biu-db "$BIU_DB" --expected-lane 0:aic --expected-lane 0:aiv0 --window-ns 1000:2000 --json
mindie-agent profiler op-pipe --npu-rep "$rep" --run-id "$run_id" --expected-sku Ascend950DT_9582 --json
mindie-agent profiler op-pipe --cycle-ring "$CYCLE_RING" --cycle-format timer_24b --cycle-meta "$CYCLE_META" --json
mindie-agent profiler op-pipe --collect npu-compute --lease-file lease.json --output-dir "$out/op_pipe_collect" --run-id "$run_id" --expected-sku Ascend950DT_9582 --json -- python3 "$bench"
mindie-agent dbg exception --fault-log "$plog" --binary "$bin" --product Ascend950DT_9582 --json
mindie-agent dbg sanitize --backend mssanitizer --tool memcheck --execution-mode direct_elf \
  --sku Ascend950DT_9582 --variant candidate --entry "$entry" --target-kernel "$entry" \
  --case-id default --worker-id "$WORKER_ID" --run-id "$run_id" --binary "$bin" \
  --artifact-sha256 "$artifact_sha" --release-artifact-sha256 "$release_artifact_sha" \
  --source-sha256 "$source_sha" --headers-sha256 "$headers_sha" \
  --gen-params-sha256 "$gen_params_sha" --abi-sha256 "$abi_sha" \
  --toolchain "$toolchain" --numeric-layout-policy "$layout_policy" \
  --min-hits 1 --expected-calls 1 --timeout 120 \
  --log-dir "$out/sanitizer_logs" --report-out "$out/sanitizer_report.json" --json -- python3 "$bench"
mindie-agent kernel verify --universal-bench "$bench_json" \
  --min-speedup 1.15 --tier deepseek_strict --min-overlap 0.35 \
  --sanitizer-report "$out/sanitizer_report.json" \
  --require-sanitizer-check "candidate:kernel_main:mssanitizer:memcheck:default" --json
mindie-agent kernel verify --bundle "$bundle" --bench-mode steady \
  --timings "$timings" --physics "$bundle/physics.json" --json
mindie-agent kernel overlay --base-package "$base_pkg" --layer "moe:ops/moe.py=$patch" --out "$overlay_dir" --force --json
mindie-agent kernel overlay --verify-receipt "$receipt" --require-kernel "$kernel_id" --min-hits 1 --run-id "$run_id" --expect-rank 0 --json
mindie-agent exp factor-contrast factors --verify-corpus --json
mindie-agent exp factor-contrast record --campaign "$campaign" --spec-file "$spec" --node "$node" --idempotency-key "$idem" --expected-journal-rev 1 --json
mindie-agent exp factor-contrast list --campaign "$campaign" --json
mindie-agent exp factor-contrast show --campaign "$campaign" --contrast-id "$contrast_id" --json
mindie-agent exp factor-contrast serving-accept --campaign "$campaign" --spec-file "$spec" --node "$node" --idempotency-key "$idem" --expected-journal-rev 1 --json
mindie-agent exp record --campaign "$campaign" --exp-id "$exp_id" --evidence-file "$evidence" --build-purpose release --experiment-class single_factor_contrast --json
mindie-agent exp promote --campaign "$campaign" --exp-id "$exp_id" --promotion-scope serving --require-serving-acceptance --baseline-exp-id "$baseline_exp_id" --launch-cmd-sha256 "$launch_sha" --workload-digest "$workload_digest" --overlay-sha256 "$overlay_sha" --evidence-rev 1 --json
```

**9 `mindie kernel` subcommands, companion debug/pipe commands & packaged target-side kits (`target_kit` / `native`)**:
- `scaffold`: generate per-layer $L^*$, `sim Proj`, candidate schedules (keeping near-tied schedules as `candidate` rather than prematurely pruning), and non-overlapping wall-occupancy trace hotspot rankings with distinct `step_wall_span_us`, `kernel_union_us`, `uncovered_gap_us`, and boundary-matched-only $L^*$ subtraction (`--quant-desc`, `--trace`, `--phase decode|prefill`, `--tokens`, `--context`, `--sequences`, `--state-dtype`, `--state-writes-per-step`, `--role main|draft`, `--runtime-spec`, `--force`). Choose `Ascend950DT_9582`, `Ascend910_9362`, `Ascend910_9382`, or `A5`/`A3` aliases. Decode defaults to 96 independent queries with 4096 cached tokens each; speculative/multi-token workloads should pass matching `--tokens`, `--sequences`, and `--state-writes-per-step`.
- `init`: materialize clean-room compilable starter projects from the 9-motif orthogonal `(motif, backend, sku)` capability table (`--backend direct_elf|tilelang|triton|...`): `mix_1c2v_gemm_epilogue` (block-32 scaled GEMM+epilogue; default `direct_elf` emits `.asc`/`build.sh`/`verify_ref.py`/`ParameterABI`, and `--backend tilelang` on `Ascend950DT_9582` emits a minimal `TileLang` GEMM `.py`/`verify_ref.py`/`bench.py` with zero control-plane dependency), `paged_gather_attn` (ABI v2 paged QK+online-softmax+Split-KV with fixed/dynamic ACLGraph tiling metadata and per-lane exclusive OR status reduction), `stateful_recurrence` (ABI v2 multi-candidate speculative recurrence + conv rollback + shadow batch commit guard + per-lane OR status reduction), `triton_vector_fusion` (Triton `.py` and `bench.py`), `a5_regbase_vector` (A5 `dav-3510` RegBase `.asc`, `build.sh`, and `ParameterABI`), plus 4 general Direct-ELF/RegBase templates `fused_transform` (RMSNorm+RoPE+group quant), `multi_stream_residual` (standard residual vs asymmetric mHC mixing + alias guard), `moe_route_permute` (MoE routing/capacity/permute/unpermute), and `streaming_topk` (cross-block total-order tie-breaking streaming Top-K; all 4 support `--backend direct_elf` across all 3 canonical SKUs).
- `tile-solve`: pure-Python offline AISS-style tile solver (`--problem` JSON, `--top-k`, `--emit-resource-plan`) projected from the canonical SKU hardware SSOT (`contracts/kernel.py`) for dense GEMM (never conflated with Attention Split-KV), enforcing 64-bit `byte_range`, packed low-bit per-row rounding, half-open `[first, release)` capacity checks across `L1`/`L0A`/`L0B`/`L0C`/`UB`, separated cross-core vs intra-core sync lifecycle verification, Split-K budget checks, diverse dataflow Top-K preservation, and post-compile actual-resource cross-checks.
- `check` / `build`: `check` validates `ParameterABI`, static resource plans, and linked `ET_EXEC` device ELFs; `build` requires an explicit canonical SKU (`--sku Ascend950DT_9582|Ascend910_9362|Ascend910_9382` or sibling motif manifest cross-check, refusing silent A3-as-A5 compilation), tags artifact `purpose` (`--purpose release|debug_trace|pipe_drop|sanitizer|cycle_trace` plus the `--debug-trace` flag injecting `-DMINDIE_DEBUG_TRACE=1` with bounded `MDBG` trace inspection while preventing non-release builds from entering serving selection or promotion), and hashes transitive included headers into `build_key`; supports `<2s` syntax prechecks (`--syntax-only`, rejecting `.py` DSL files for `bisheng` and attaching A5 RegBase/Direct-ELF remediation hints), offline compile-log explanation (`--explain-log`), `bisheng -fPIC -shared` shared libs (`--kind shared`), Direct-ELF (`--kind elf`, with optional `--lease-host` + `--checkout` remote compile slots), and 5-PIPE hardware ablation matrices (`--ablate mte2|cube|fixpipe|vec|mte3` / `--ablate-all`).
- Companion debug, sanitizer & pipe analysis: strictly read-only device fault PC symbolization and versioned product/register decoding live on `mindie dbg exception` (`--fault-log` + `--binary`, supporting fat `.so` disambiguation, `--expected-sha256`, `--product`/`--sku`, `--tool-version`, and `--tool-exit-code`, refusing A3->910B Stars force-binding and flagging `symbolization_incomplete` without fabricated file:line numbers); `mindie dbg triage` writes only a sanitized incident ID and bounded redacted summary to the diagnostics ring while `mindie diag bundle` refuses raw business/device dumps; timeout-isolated `mssanitizer` / `npu-check` runs live on `mindie dbg sanitize` (emitting canonical `mindie.sanitizer-run-report/2` reports with zero silent backend fallback, 3-tier OOB boundary classification, `rc=0` sync pairing hazard rejection, mandatory raw-log re-parsing, `verified_kernel_hits >= --min-hits`, and independently frozen `--expected-calls` and `--worker-id` identity checks); signed 5-PIPE ablation, BIU DB (`biu_perf.db`), versioned `.npu-rep` (with anti-stale `--run-id` / `--expected-sku` / `--expected-binary-sha256` / `--provenance` verification and strict multi-key PMU coherence), 24B/32B CycleRing analysis (`--cycle-ring` + `--cycle-meta`), and lease-verified active `npu-compute` collection (`--collect npu-compute --lease-file ... -- <cmd>`) live on `mindie profiler op-pipe`.
- `jit`: runs a bounded single-worker in-process `A -> B -> A` JIT hot-swap session (`--plan`, `--launcher-so`, `--dry-run`, `--no-graph-capture`, `--benchmark-samples`, `--timeout`) or read-only target-SDK launcher capability probe (`--probe-capabilities` checking `aclmdlRICaptureGetInfo` and `aclmdlRIDestroyRegisterCallback`; ACLGraph capture is enabled by default while `--no-graph-capture` is restricted to eager diagnostics), enforcing unique physical symbols `<entry>_v_<variant_digest>`, 4-tier caching, dual-residency HBM peak checks, isolated shadow-copy validation, step-boundary CAS publish, async drain before unload, and strictly separated cold-start / warm-hit / uncompiled new-tile latency summaries; serving overlays invoke the exact same `mindie_agent.kernel.target_kit.jit_runtime` API in-worker.
- `comm-fusion`: dual-die compute-communication fusion protocol surface that independently probes `UBMEM` / `URMA` / `HCOMM` capabilities by exact canonical SKU and local runtime (`--probe-capabilities` / `--offline`), validates per-token per-destination-rank deduplicated packet counts `U(s,r)`, pre-launch `send_counts == transpose(recv_counts)` handshakes, and per-direction per-peer slot/credit state machines offline (`--plan` + `--dry-run`), computes exact unified-device-clock causal intersections `|union(comm) ∩ union(compute)|` (`--verify-overlap`), and runs the 2-die vertical slice strictly separating BF16 sync baseline -> BF16 overlap -> independent low-bit cutover (`--bench-2die`, `--low-bit-dtype int8|fp8|none`, `--credit-depth`).
- `verify`: validates either format-agnostic universal benchmark receipts (`--universal-bench`, `mindie-universal-bench/1` covering Triton/TileLang/`.so`/aclnn/Direct-ELF, including `--capture-operations` `ACLGraphCaptureGuard` hazard checks and `--baseline-trace` / `--candidate-trace` / `--baseline-steps` / `--candidate-steps` / `--target-op-pattern` / `--candidate-hit-receipt` / `--require-service-trace` per-step workload-multiset matched service-trace attribution evaluated independently of Gate-1 receipts and separating `unit_op_only`, `service_trace_verified`, and `service_trace_failed`) or Direct-ELF bundles (`--bundle` + `--bench-mode profile|steady|flush` + independent AB/BA `--timings` + `--physics`); both paths accept `--sanitizer-report` / `--require-sanitizer` / `--require-sanitizer-check` for cross-image identity-bound sanitizer verification.
- `overlay`: composes zero-invasion symlink-shadow trees over a read-only base package (`--base-package` + repeatable `--layer LAYER_ID:REL_PATH=SRC` with per-layer toggle flags and SHA-256 manifest) and verifies anti-stale multi-rank `KernelHitTracker` receipts (`--verify-receipt`, `--run-id`, `--overlay-sha256`, `--expect-rank`).
- Target-side harnesses live in `mindie_agent.kernel.target_kit` (`stride_diagnostic`, `capture_replay`, `direct_elf_harness`, `hw_probe`, `jit_runtime`, `linearity_sweeper`, `stateful_verify`, `overlay_stacker`, `distributed_bench`, `comm_fusion_bench`) alongside clean-room native headers in `mindie_agent/kernel/native/` (`sku_constants.hpp`, `a5_tile_primitives.hpp`, `a5_tiling_meta.hpp`, `a5_cube_coroutine.hpp`, `a5_resident_scheduler.hpp`, `a5_epilogue_handoff.hpp`, `a5_comm_fusion.hpp`, `schedule_skeletons.hpp`, `cycle_timer.hpp`, `acl_graph_elf_launcher.hpp`, `acl_graph_elf_launcher.cpp`), where `hw_probe` provides standalone `npu-compute`/`msprof`/`npu-smi` counter readers and 5-PIPE ablation/hardware-path verification strictly isolated from `profiler/`, `sku_constants.hpp` is generated from the single `contracts/kernel.py` hardware SSOT under CI drift verification, `a5_comm_fusion.hpp` provides clean-room dual-die slot/credit/message-key FSM descriptors with zero proprietary CANN headers, and `acl_graph_elf_launcher.cpp` queues via `at_npu::native::OpCommand::RunOpApiV2` with explicit `not_capturing | pinned | pin_failed` rollback and deferred destroy-callback reclaim queue for PyTorch/`torch_npu` async-queue and ACLGraph hot-swap safety.

#### Complete Command-Scoped Flag Reference

The table below is mechanically verified 1:1 against the live `argparse` definitions per command (every command additionally accepts global `--json`, `--schema`, and `--help`):

| Command Path | Complete Command-Scoped Flags |
| --- | --- |
| `mindie kernel scaffold` | `--model-config`, `--quant-desc`, `--no-quant-desc`, `--sku`, `--out`, `--force`, `--overwrite`, `--role`, `--phase`, `--tokens`, `--context`, `--sequences`, `--state-dtype`, `--state-writes-per-step`, `--runtime-spec`, `--trace` |
| `mindie kernel init` | `--motif`, `--sku`, `--backend`, `--out`, `--force`, `--overwrite` |
| `mindie kernel tile-solve` | `--problem`, `--top-k`, `--emit-resource-plan` |
| `mindie kernel check` | `--elf`, `--entry`, `--abi`, `--resources` |
| `mindie kernel build` | `--source`, `--explain-log`, `--kind`, `--entry`, `--abi`, `--sdk`, `--output`, `--mode`, `--sku`, `--purpose`, `--debug-trace`, `--define`, `--include`, `--flag`, `--ablate`, `--ablate-all`, `--syntax-only`, `--lease-host`, `--checkout` |
| `mindie kernel jit` | `--plan`, `--probe-capabilities`, `--out`, `--launcher-so`, `--benchmark-samples`, `--dry-run`, `--no-graph-capture`, `--timeout` |
| `mindie kernel comm-fusion` | `--probe-capabilities`, `--offline`, `--plan`, `--dry-run`, `--verify-overlap`, `--bench-2die`, `--sku`, `--backend`, `--low-bit-dtype`, `--num-chunks`, `--chunk-rows`, `--hidden-dim`, `--ffn-dim`, `--credit-depth`, `--warmup`, `--iters`, `--timeout`, `--out` |
| `mindie kernel verify` | `--bundle`, `--universal-bench`, `--min-speedup`, `--baseline-trace`, `--candidate-trace`, `--target-op-pattern`, `--baseline-steps`, `--candidate-steps`, `--candidate-hit-receipt`, `--artifact-sha256`, `--service-run-id`, `--service-overlay-sha256`, `--require-service-trace`, `--bench-mode`, `--timings`, `--physics`, `--tier`, `--min-overlap`, `--quality`, `--capture-operations`, `--sanitizer-report`, `--require-sanitizer`, `--require-sanitizer-check` |
| `mindie kernel overlay` | `--base-package`, `--layer`, `--out`, `--force`, `--overwrite`, `--verify-receipt`, `--require-kernel`, `--min-hits`, `--run-id`, `--overlay-sha256`, `--expect-rank` |
| `mindie dbg exception` | `--fault-log`, `--binary`, `--pc-start`, `--core-type`, `--entry`, `--expected-sha256`, `--product`, `--sku`, `--tool-version`, `--tool-exit-code`, `--symbolizer`, `--objdump`, `--timeout` |
| `mindie dbg sanitize` | `--backend`, `--tool`, `--target-kernel`, `--min-hits`, `--expected-calls`, `--timeout`, `--binary`, `--cwd`, `--log-dir`, `--report-out`, `--execution-mode`, `--sku`, `--variant`, `--entry`, `--artifact-sha256`, `--release-artifact-sha256`, `--source-sha256`, `--headers-sha256`, `--gen-params-sha256`, `--abi-sha256`, `--toolchain`, `--numeric-layout-policy`, `--instrumentation-flag`, `--case-id`, `--worker-id`, `--run-id`, `--backend-kind`, `--env`, `--sanitizer-bin`, `--symbolizer-bin`, `--objdump-bin` |
| `mindie profiler op-pipe` | `--biu-db`, `--profile-dir`, `--biu-timeline`, `--npu-rep`, `--run-id`, `--expected-sku`, `--expected-artifact-sha256`, `--expected-binary-sha256`, `--provenance`, `--binary`, `--ablation-json`, `--cycle-ring`, `--cycle-format`, `--cycle-meta`, `--expected-lane`, `--window-ns`, `--hwts-freq-mhz`, `--device`, `--overlap`, `--pmu-join-key`, `--max-rows`, `--collect`, `--set`, `--section`, `--output-dir`, `--lease-file`, `--lease-json`, `--devices`, `--allowed-phy-ids`, `--fence-token`, `--timeout-s`, `--output`, `--summary-only`, `--full-report`, `--target` |
| `mindie exp factor-contrast factors` | `--ledger`, `--db`, `--progress`, `--data-home`, `--verify-corpus` |
| `mindie exp factor-contrast record` | `--ledger`, `--db`, `--progress`, `--data-home`, `--campaign`, `--input-file`, `--spec-file`, `--node`, `--idempotency-key`, `--expected-journal-rev`, `--contrast-id` |
| `mindie exp factor-contrast list` | `--ledger`, `--db`, `--progress`, `--data-home`, `--campaign`, `--factor`, `--node` |
| `mindie exp factor-contrast show` | `--ledger`, `--db`, `--progress`, `--data-home`, `--campaign`, `--contrast-id` |
| `mindie exp factor-contrast serving-accept` | `--ledger`, `--db`, `--progress`, `--data-home`, `--campaign`, `--input-file`, `--spec-file`, `--node`, `--idempotency-key`, `--expected-journal-rev`, `--acceptance-id` |
| `mindie exp record` | `--ledger`, `--db`, `--progress`, `--data-home`, `--input-file`, `--campaign`, `--exp-id`, `--evidence-file`, `--pr-ab-file`, `--compare-file`, `--loaded-so`, `--native-lib`, `--repo`, `--require-loaded-so`, `--worker-load-receipt`, `--build-purpose`, `--experiment-class` |
| `mindie exp promote` | `--ledger`, `--db`, `--progress`, `--data-home`, `--campaign`, `--exp`, `--exp-id`, `--require-serving-acceptance`, `--promotion-scope`, `--baseline`, `--baseline-exp-id`, `--launch-cmd-sha256`, `--workload-digest`, `--overlay-sha256`, `--evidence-rev` |

Read the per-layer contraction and byte counts, calibration, assumptions and three proposed schedules in `scaffold_plan.json`. Assign `tracks/*_brief.md` independently. The drop-in manifest schema pins the config, scope, layers and candidate identities. Projection uses one unsharded die, cold weights and balanced routing. Check the listed terms against actual routing and cache ownership before benchmarking. Shared assets are references only.

Use `pipeline.next_step` to assign the first probe. If ideal pipelining at calibrated p50 rates misses 25% overlap, check the fusion boundary (`review_fusion_boundary`). If the fastest candidate still misses a bar, check tiling and the last partial wave (`review_tile_schedule`). Otherwise benchmark individual tiles (`benchmark_tiles`). Copy `tracks/*_physics.template.json`, fill the empty fields with observations and confirm the selected schedule. If Fixpipe or Vector changes the bound, recompute L*, the dominant pipe and each projection.

Direct-ELF `--bundle` promotion requires a separate uninstrumented AB/BA timing run. Choose `flush` for a post-flush run. A bare `profile` checks structure only. Verification reads `physics.json` from the bundle by default. Replace every example measurement and identifier below. Supply one row for each planned (role, phase, region, bucket) in each candidate run.

Write `--timings` with `KERNEL_CODEC.dumps`. A single target can use `TimingRun`. For multiple targets use `MultiRegionTimingRun` with the whole-step comparison in `overall` and one `RegionTiming` per target in `regions`. Each `candidate_us` series follows AB/BA window order. Durations must be positive and fit their enclosing windows. Each scorecard's `measured_us` must equal that target's uninstrumented median.

```json
{
  "schema": "mindie-kernel-physics/1",
  "run": "candidate",
  "source_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "regions": [{
    "role": "main", "phase": "decode", "region": "moe", "bucket": 96,
    "scorecard": {
      "regime": "hbm_bound", "l_star_us": 60, "measured_us": 100,
      "cube_floor_us": 30, "hbm_floor_us": 60, "fixpipe_floor_us": 10, "vector_floor_us": 20,
      "total_flops": 12000000000, "compulsory_hbm_bytes": 240000000, "ridge_point_flops_per_byte": 100
    },
    "stage_timings_us": [{"name": "gather", "stage_us": 85}, {"name": "cube", "stage_us": 65}],
    "global_barrier_count": 0, "total_measured_us": 100,
    "microkernel": {"benchmark_id": "gather-96", "kind": "gather", "floor_us": 48, "measured_us": 75},
    "schedules": [
      {"schedule_id": "tile", "strategy_kind": "tile_producer_consumer", "predicted_l_star_us": 60,
       "predicted_projected_us": 95, "predicted_overlap_ratio": 0.34, "status": "selected",
       "reason": "Local tile flags keep the next gather in flight"},
      {"schedule_id": "queue", "strategy_kind": "persistent_work_stealing", "predicted_l_star_us": 60,
       "predicted_projected_us": 110, "predicted_overlap_ratio": 0.27, "status": "benchmarked_loser",
       "reason": "Queue contention exceeded the fill time saved"}
    ]
  }]
}
```

Use a measured Sim `mindie-sim.formula-score/1` scorecard or the raw coordinates above. At L* < 15 µs use `launch_bound` and supply `projected_us`. The limit is 1.5 times that projection. Else the default `deepseek_strict` tier requires compute MFU ≥ 85%, HBM MBU ≥ 55%, or Fixpipe/Vector utilization ≥ 70%. `--tier standard` changes the first two bars to 80% and 50%. The experiment ledger uses the strict default.

Stage times cover one instrumented window. A complete `cycle_ring` JSON object may replace `stage_timings_us`. Same-stage lane spans are unioned. Require ≥ 99% coverage, `1 − total_measured_us / sum(stage_us) >= 0.35` by default (`--min-overlap`), and zero global barriers at producer-consumer handoffs. More than one barrier and > 25% exposed non-dominant time independently fail. Benchmark standalone Cube MFU ≥ 80% or gather MBU ≥ 60% before fusion. Model at least two distinct schedules, select one non-serial candidate and record each reason. Inspect `physics_failures` even when relative speed improves.

### Checks before hardware optimization

- `mindie check checkpoint` reads shard headers. QSA layers with matching index projections and configured dimensions store the gate alongside Q. An expert weight is deliberately floating point only when its full tensor name has an explicit `FLOAT` entry in the quantization description. Its actual storage counts toward capacity. Allow extra space for the KV cache and workspace.
- In containers, `mindie check env` and `mindie check comm` check the runtime mask against logical device IDs. If only physical device 2 is mounted, request the lease for device 2 and use logical device 0 in the container. A single host can use a loopback `VLLM_HOST_IP`. Multiple hosts still need a routable address.
- For a live process, `mindie check env --pid` recognizes an executable mapping of the exact vendor's `op_api/lib/libcust_opapi.so` even when the directory is absent from `LD_LIBRARY_PATH`. This evidence applies only to that process. Restart and verify after changing the environment.

### Handing optimization tasks between hosts

Load `mindie-swarm` only on explicit user invocation (such as `/mindie-swarm` or `$mindie-swarm`). Handle one hypothesis directly. With an existing diagnosis, inspect traces and code or prepare a patch without initializing a campaign or registering tasks. When authorized, use native workers for independent hypotheses. Keep coupled changes to kernels, scheduling and settings with one worker. The parent owns priorities, device budget, leases and acceptance.

**Reuse a working baseline.** Start with the trace of an existing launch that meets the target constraints. Otherwise look for measurements on the same model, then check the matching vLLM-Ascend revision under `docs/source/tutorials/models/`, `recipes/models/` or `recipes/overlays/`. Read an overlay with its base recipe and hardware variant. When borrowing from another model, choose one reference by hardware, software stack, topology, serving mode, traffic and executed paths. Preserve target weights, precision and model-specific settings. Check memory, active paths and a representative request. Reference measurements apply only to the original workload.

For example, adapting a four-device MoE recipe to one device can preserve compatible graph and cache settings while dropping distributed expert and communication options. Record the source, differences and effective settings. Keep this baseline fixed unless new evidence warrants another configuration. If speculative decoding is costly, check useful tokens per step and step time before comparing MTP depths. Evaluate a change of quantized checkpoint separately for quality. When calibrated simulation covers the workload, `exp screen-import` can import a shortlist. Keep unsupported cases open and measure gains before accepting them.

Before requesting devices, consider what decision the measurement could change and which conditions must hold. Options include existing traces, weights from selected layers, a subgraph replay or expert reduction with `mindie dbg slim-moe` for supported models. For expert imbalance, try a shorter replay that preserves routing distribution and communication groups. If the original behavior disappears in the smaller baseline, revisit the test. Direct calls may bypass dispatch, so check that the target workload selects the new path. Limit local claims to the measured scope. When service interactions are essential, a bounded service comparison can be the first test.

Use forced balance only as a timing reference for MoE. Compare grouped matmul at fixed deployment placement and per-expert row counts under typical and tail loads. For communication also preserve source-to-destination assignments. For changes before routing, check downstream logical Top-K expert IDs and weights. Disable forced routing for service validation and use the target deployment's EPLB policy.

A short message is enough. For example, “Check whether the 16-row and 64-row cases reach the new implementation using the R0 trace. Return evidence and a recommendation. If you need hardware, identify the open question and estimate card-seconds.” Verify and save each result before filling the slot. Reuse a worker for a dependent follow-up. Compare alternatives over the same boundary. Isolate writers or parallelize reads and serialize edits.

**Optional task board.** Use `exp task` for handoffs across sessions, competing claims or persistent dependencies. Respect existing claims. Hardware measurements still require a budget and lease. They can run without task registration.

Use `plan` to preview observations ranked by duration without `exp init` or `--campaign`. Generated briefs assume fixed launch settings and ask for a patch or evidence to stop. Use `exp task add` to hand off coupled changes, shared experiments or tasks with custom priorities.

**Place computation on the task server.** Each worker runs `export MINDIE_TASK_TARGET="$data_host"` on the coordinator with its registered host alias or `alias/container`. For supported commands, an omitted or `auto` target inherits that assignment. An explicit remote target overrides it. Bound tasks reject explicit `local`. Run commands without placement support inside the server checkout. Verify the actual host on retries. Unbound commands retain their defaults and `auto` can select local execution.

Set the variable before starting the host. The Codex installer registers only its name so each launch can inherit a different value. A running MCP server cannot see a later shell export. When switching servers, pass an explicit target or use the CLI in the bound shell. Avoid pinning a single value across tasks.

Remote commands and file tools in both the CLI and MCP honor the task binding. For an omitted `target` or `default`, the task target takes precedence over `default_alias` in `machines.json`. Set the variable before starting the MCP server. When switching tasks, restart the server or supply the new target explicitly. Existing jobs resume at their saved endpoints.

**Analyze on the data host.** Use absolute paths there for both trace and output. Remote T2 jobs run on the host CPU and stage the runtime as needed. The raw trace and full C7 report stay there. The coordinator receives bounded results and owns the task ledger.

Start a small test when a hotspot and representative inputs are known. Refine boundaries only if they could change ranking, reproduction or acceptance. Use either entry point independently.

**Read a whole capture in place.** For an existing DB or capture directory, the first command below is sufficient. `--phases` queries SQLite per rank without exporting CSV, a trace file or a full analysis report. `workload` identifies prefill, decode, mixed PD or unknown work. `load` describes ramp-up, stable load, drain or a transition. The reader prefers context and generation counts from one scheduler invocation. Otherwise it infers candidates from executed operators in a single primary forward and projection shapes. Inspect `basis` and `evidence`. Padded rows cannot establish request count. `steady_decode_candidate` is a diagnostic hint. Host scheduling annotations cannot establish device boundaries. Keep clocks rank-local. During a whole run, pure prefill after generation starts a fresh load trend. For long traces use `--output "$phases"` to keep the complete intervals on the data host. The receipt includes `phase_preview` with the most consecutive batches for each workload and load combination. `steady_decode_intervals` counts all candidate intervals.

**Export only when starting from raw files.** If the server supports deferred parsing, let torch_npu write raw data and release the device. Run `mindie profiler export-raw --target "$cpu_host" --root "$raw" --db-only --cpu-only` on a CPU host or container that can see those files. Use an absolute path on that host. Targets can use `host-alias/container-name`. The worker needs a matching torch_npu and the CANN toolkit with devlib. Vendor tools write DBs in place and skip directories with existing DBs. Some vLLM-Ascend versions export text synchronously by default. Configure the serving adapter to select DB output and defer parsing. Client iteration limits do not change server export behavior.

**Capture during active decoding.** Warm a dedicated service with profiling enabled. In this example `stream_concurrently_and_join` represents the existing client. It calls `on_chunk(response_id)` for each token-bearing chunk and joins all clients before returning. Use a fresh `timings` directory on the trace host. Once every request has started streaming, another chunk from each triggers a background start. This example requests a two-iteration delay and a 12-iteration cap. Verify actual coverage in the DB.

```python
from mindie_agent.profiler import capture_decode_requests

with capture_decode_requests(
    timings, endpoint=url, profile_dir=trace, expected_requests=len(requests),
    delay_iterations=2, max_iterations=12,
) as on_chunk:
    stream_concurrently_and_join(requests, on_chunk)
```

When the client knows the exact number of new tokens in every chunk, use `on_chunk(response_id, token_count=len(new_token_ids))` throughout the wave. Never pass cumulative counts, character counts or one per chunk by assumption. Otherwise supply just the ID. Only anonymous ordinals, timestamps and optional chunk counts are saved.

`request_overlap.client_overlap` in `inventory --phases` and `decode.client_overlap` in `analyze` use the same client clock. They count `delivered_tokens` after the latest first chunk through the earliest last chunk and return `overlap_ns` and `tokens_per_s`. Counts and rates are null when any stream lacks timed counts. Profiled rates are diagnostic only. Never divide `wave_output_tokens` for the entire wave by `span_ms` for complete device intervals.

With existing steady traffic, run `mindie profiler capture http start --endpoint "$url" --delay-iterations 2 --max-iterations 12 --receipt "$control"` on a host that can reach the service. Close with `mindie profiler capture http stop --endpoint "$url" --receipt "$control"` after the workload. Workflows accept `capture.online_http.delay_iterations` and `capture.online_http.max_iterations`. These options require server support. An acknowledgement confirms receipt only. Some servers block streaming during synchronous export. Measure service latency in separate unprofiled trials. Reconcile unknown actions before retrying.

**Measure client throughput.** For an unprofiled single-host request log use `mindie profiler inventory --target "$data_host" --root "$requests" --request-kind "$kind" --json`. Use one JSON object per line, filtered by exact `kind` and grouped by a nonnegative integer `group`. Each wave needs unique `response_id` values, `prompt_tokens`, `first_ns`, `last_ns` and ordered `chunks` of [arrival time in ns, delivered tokens]. Count output after the latest first chunk through the earliest final chunk, excluding the left boundary. A median requires identical concurrency and input/output length distributions. Check `wave_count` and use `--output` to keep all waves when the receipt is truncated. Device intervals cannot establish client throughput or SLO compliance. Check `compare_hint.missing_fields` after the first run to fix missing comparison fields early. An empty list only indicates presence. The comparison validates values and cross-run alignment.

`service_metrics` uses the same common throughput, whole-wave throughput, P95 TTFT and P95 TPOT as `compare`. TPOT divides each request's first-to-last chunk duration by its output token count minus one. Missing timestamps leave the affected metrics null. With inconsistent optional clocks, the report retains valid chunk observations, omits `service_metrics` and includes `service_metrics_error`.

Each wave reports `delivered_chunks`, `chunks_per_s` and `tokens_per_chunk` on the same common interval. The last two multiply to the wave's `tokens_per_s`. Compare both factors when changing speculation depth or streaming policy. Clients can coalesce chunks. Use engine records for forward counts and draft acceptance.

**Compare two service runs.** Start with two unprofiled runs of the same deployment and load to check A/A variability. Then compare the baseline and candidate with the same command. Each log uses its own client clock. Stable request keys allow response order and `response_id` to change.

```bash
mindie profiler compare --target "$data_host" "$before" "$after" \
  --request-kind mixed --guard-kind qa --guard-reference "$labels" --output "$comparison"
```

- In addition to the single-log fields, selected records need a unique `key` per workload, lowercase hexadecimal `prompt_sha256`, nonempty integer `token_ids` and a successful `finish_reason` (`stop` or `length`). If recorded, `echoed_prompt_sha256` must agree with the input. Different requests, groups, prompt hashes or input/output lengths return `not_comparable`, exit 3 and a null `observed_ratio`. Invalid records and failed requests exit 2.
- For a matched load, `observed_ratio` divides the candidate median throughput by the baseline median. Differences in output tokens, text or termination retain that ratio and set `accuracy=review_required`. The receipt includes the number of differences and the first zero-based position. Both reports and receipts omit keys, texts and token IDs. One comparison cannot establish an end-to-end speedup.
- The receipt and report include `baseline_metrics` and `candidate_metrics`. Each contains the median common-window rate `common_tok_s` and the whole-wave rate `e2e_tok_s`. The latter divides all output tokens by the sum of wave durations, from the earliest `start_ns` to the latest `end_ns` in each wave. Every timed request must supply both timestamps for this metric.
- `p95_ttft_ms` uses the time from `start_ns` to `first_ns` per request. `p95_tpot_ms` uses the time from `first_ns` to `last_ns` divided by the output token count minus one. Each percentile takes the value at one-based rank `ceil(0.95 × N)` across all timed requests in milliseconds. Multi-token chunks make TPOT a streaming estimate. Missing timestamps yield `null` only for affected metrics. Inconsistent clocks fail validation. No SLO threshold is assumed.
- Checks are optional. Use `--guard-kind qa` for untimed requests that need no common streaming interval. For separate files, add `--guard-logs "$qa_before" "$qa_after"`. Only `qa` records from that JSONL pair are scored, even if the timed logs contain the same kind. The report identifies the two inputs by `guard.baseline_log_sha256` and `guard.candidate_log_sha256`. Use absolute paths on a remote host.
- With `--guard-reference` also specify `--guard-kind`. Provide independent JSONL labels with `key`, `prompt_sha256` and a string `answer` covering every guard request in both logs. The tool uses `text.strip() == answer` to count `guard.baseline_correct`, `guard.candidate_correct` and `guard.both_wrong`. The `guard.same_wrong` count isolates identical wrong answers. Without labels it reports output agreement only. Scores apply solely to the selected examples.
- Even when scores tie, check `guard.lost` for previously correct answers that regressed and `guard.gained` for previous errors corrected. The lists `lost_label_lines` and `gained_label_lines` each give up to 16 line numbers in the label file, counting from one and including blank lines. The receipt omits prompts, answers and request keys.

**Analyze and dispatch when useful.** Start with the first command. The per-DB deadline defaults to 20 seconds for `inventory --phases` and 5 seconds for ordinary inventory. Adjust it with `--timeout-s`. Use `record_decode_requests` to log arrivals in a custom streaming client. If timing records are invalid, omit `--decode-requests` to inspect the device evidence alone.

For one rank with device-derived phases, a change in embedding rows splits the interval even if the logit projection size stays constant. `variant_window` prefers the steady decode candidate with the most consecutive batches. Without request timings or workload markers, matching primary embedding and projection rows can still provide a stable shape preview. It retains `workload=unknown` and `steady_decode_candidate=false`. Use it to choose small tests. It cannot establish pure decode.

`top_variants` groups complete device calls by kernel name, input shape, dtype and layout. It returns up to eight groups ranked by cumulative duration, with call counts. Dispatch independent small tests as soon as the inputs are representative. Callers can share input signatures and durations can overlap. This preview is omitted for scheduler markers and multiple ranks.

Check the operator type for HCOM tasks named `AivKernel` to avoid counting the same task as both compute and communication. `exposed_comm_ms` measures distinct communication intervals outside other computation. `DispatchFFNCombine` and its W4A8 and BF16 variants also execute expert computation. Their duration alone cannot isolate internal communication.

In the same window, `repeated_sequences` lists up to four runs of short compute calls that repeat across cycles. It matches kernel names in order on one stream. Use the first time interval and stream ID to locate the caller. `total_ms` sums compute durations. Copies or synchronization can intervene. Check dependencies and critical path exposure before estimating savings. The list is empty without reliable stream IDs.

With `--request-kind`, `inventory` and `compare` accept client JSONL files or run directories containing `requests.jsonl`. Pass the timing directory or either of its files, `profile-requests.json` or `clock-pairs.json`, to `--decode-requests`. Both files must be in the same directory. The data host resolves the paths without searching other runs.

Use the next two commands to verify cycles, distinguish callers or prepare resumable tasks. Set `$source_digest` to the baseline source fingerprint in `sha256:<64 lowercase hex digits>` form. Keep the small `$receipt` on the coordinator and the full C7 `$report` on the data host.

```bash
export MINDIE_TASK_TARGET="$data_host"
mindie profiler inventory --root "$trace" --phases --json
mindie profiler analyze --root "$trace" --decode-requests "$timings" --source db --skip-db-pmu --hash --group-by kernel --top 80 --output "$report" > "$receipt"
mindie exp task plan --from-analysis "$receipt" --baseline "$source_digest" --config-key "$key" --top 4 --json
```

Both `profiler analyze` and `profiler advisor` accept `--skip-db-pmu` to skip the DB's `TASK_PMU_INFO` table and keep timings, counts and shapes. If the PMU row budget is exceeded and only timings and shapes are needed, rerun the same window with this option. Check `db_pmu_skipped` in the result. For a hypothesis that needs counters, omit the option and select a short representative interval. `--max-rows` cannot raise the independent PMU cap.

For a single rank you can also add `--decode-requests "$timings"` to the first command. This directory contains two JSON arrays. In `profile-requests.json` give each stream a unique `response_id` and the first and last token-bearing chunk times `first_ns` and `last_ns` on the monotonic clock. In `clock-pairs.json` record `lo_mono_ns`, `realtime_ns` and `hi_mono_ns` at least before and after the wave. Only anonymous IDs and timestamps are needed. `analyze` verifies complete primary and draft cycles inside the shared interval, section costs and hotspot totals. `--from-analysis` checks the host and report hash. You can also use `--profile "$report"`. A primary forward alone cannot establish a scheduler step. Without request timings, use `--auto-step` to discover native markers or complete forwards. Use `--unit ns --window "$begin_ns:$end_ns"` for measured boundaries and `--full-range` for isolated replays. `--phase` describes the scene only.

For one DB interval use `profiler correlate --target "$data_host" --root "$trace" --unit ns --window "$begin_ns:$end_ns" --kernel-name "$kernel" --output "$calls"` to check device tasks against host calls. Check `selected_task_count`, `matched_task_count` and ambiguous IDs. Use `profiler sql --target "$data_host" --db "$db" --query "$query" --output "$rows"` to check a specific pattern. Both remote commands require output paths. Stacks and query rows stay on the data host. The receipt counts result rows in `row_count`. A `SELECT COUNT(*)` normally returns one row.

Write a separate report and rerun the preview. `hotspot_count` counts rows retained under `--top`. The receipt's `top_kernels` previews a subset. Use `--group-by variant` for input shapes in the same window. Use `profiler kernels --target "$data_host" --root "$trace" --output-dir "$catalog"` for a capture-wide catalogue. Use `profiler advisor` for rule suggestions in the selected window. Run `profiler compare --target "$data_host" "$before" "$after" --diff-mode strict --output "$comparison"` to check comparability. Remote advice and comparison both require output paths. When the status is `not_comparable`, resolve the evidence gap in `first_reason`.

Use `kernels --root` to look up capture-wide shapes. To reuse observed timings, switch to `--manifest "$manifest"`. Give absolute data-host paths in `roots`. Each entry in `contexts` matches a path `prefix` and supplies the recorded `hardware_key`, `environment_key`, `capture_group` and `split` under `context`. Preserve the `heldout` split. Review `cost_variants` and `gap_reasons`. These samples cover captured device execution only.

Optionally pass the same non-secret `--config-key` as the baseline `exp propose`. It becomes part of each brief and the task and plan IDs. The same implementation still shares a writer scope. Send the matching launch record with the assignment. Omit this option if only a trace is available. To share this queue across sessions, repeat the same arguments and enqueue the batch in an existing campaign. Set `$plan` from the returned `payload.plan_id`.

```bash
mindie exp task plan --campaign decode --target "$data_host" --from-analysis "$receipt" --baseline "$source_digest" --config-key "$key" --top 4 --pick 3 --pick 1 --enqueue --json
mindie exp task next --campaign decode --plan "$plan" --owner worker-1 --max-active 2 --ttl 900 --json
mindie exp task list --campaign decode --plan "$plan" --json
```

- `--pick` selects one-based preview positions in dispatch order. The example selects only 3 and 1. Use the `plan_id` returned when enqueuing that selection. Omit `--pick` to keep all positions. Merge observations of one cause into a single custom task. Have the coordinator supply a hypothesis, a minimal test case and a stop condition.
- For `--decode-requests --group-by kernel`, each previewed hotspot has a `leading_variant` with the shape, type, format, call count and original `variant_inputs` index of its costliest input by device time. Workers can start from this input. The brief includes the report location and up to two inputs with the highest device time. Divide each section's calls by its primary interval count to compare frequency. Clipped calls suppress per-call means. The report retains shapes, types, layouts, section counts and durations of every input under `variant_inputs` so workers can select a small replay.
- Preview a replay with `mindie profiler bench run-plan --plan "$plan_file" --campaign-dir "$store" --dry-run`. For A5 FP8 × MXFP4 `grouped_matmul`, set `dtypes.input=fp8_e4m3`, `dtypes.weight=mxfp4`, `dtypes.output=bf16`, `layouts.input=ND` and `layouts.weight=FRACTAL_NZ` separately in the `mindie-bench-plan/2` case's `canonical_key`. K must be a multiple of 64. Include zeros in `per_expert_token_counts` in expert order, with sum M. To compare skew, hold M and the set of nonempty experts fixed. Forced balance can change how many experts run. Verify the actual layout and output on the device after the preview.
- `--enqueue` registers the batch atomically. Reimporting the same report at the same location with the same baseline and dependencies preserves claims and submissions. Repeat `--depends-on` for required handoffs. Keep the report and trace. Their hashes check content consistency only.
- `plan` sorts by observed milliseconds. It combines retained shapes for one kernel name and semantic block on the most exposed rank. Confirmed false wait hotspots are excluded. It also includes the largest individual internal gap. Nearby kernels offer leads only. This ordering cannot predict end-to-end gains. Group observations of the same delay and assign work separately by impact and cost of verification. Report measured gains for the bundle. Individual attribution requires a separate control.
- `next` skips unmet dependencies and scope conflicts and claims work in one transaction. Only `payload.state=claimed` starts a new member. Read `task_id` and `attempt` from `payload.task`. On `resume`, check the existing member for this owner. `capacity` means all slots are held, `blocked` means no remaining item is eligible, `reconcile` requires investigation and `complete` means all items have been delivered. Use a consistent `--max-active` within each plan. Expired assignments hold slots. The coordinator manages direct claims and aggregate concurrency across plans.
- Call `next` again after each submission and verified recovery. The CLI selects and claims work. The native host starts members. After context loss, recover the plan from `plan_ids` in `list --compact` and use `list --plan` to see the original order.

| Host | Dispatch |
| --- | --- |
| [Codex](https://learn.chatgpt.com/docs/agent-configuration/subagents) | Explicitly delegate when authorized. Keep a persistent parent session for parallel CLI runs and check for a child ID after each spawn. Start a fresh subagent for each independent point. Reuse a thread only for a closely related follow-up. |
| [DSH](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/subagent/tool-subagent/README.md) | Use the current profile's native tools. When using the ledger, associate each child ID with its task and attempt. In headless mode use bounded waits and status checks to collect results. A parent can exit successfully with tasks outstanding. |
| [Antigravity Swarm](https://antigravity.google/docs/swarm/) | Launch from the [CLI](https://antigravity.google/docs/cli/headless/) with `agy --output-format stream-json --print "/swarm …"`. Verify expansion and member events, then assign named tasks on the board. Check access to scripts and imports. Use absolute paths in multi-directory projects. Save the parent ID. Verify each deliverable even on a successful exit. After a timeout, use `--conversation` to inspect the same board. Waiting members can resume. Removing one can delete its working copy. |

Use batches when individual completions are unavailable and run serially without delegation. After a host switch or context compaction, check existing workers, files, live jobs and leases. If using a ledger, point `MINDIE_EXP_LEDGER` at the same file on the same control machine and check `exp task list` and `exp status`. This example saves a patch in an existing campaign. Use `payload.attempt` from the current claim for `--attempt`, shown here as 1.

```bash
mindie exp task add --campaign decode --task pack --scope layout --brief "Inspect the R0 layout conversion and submit a patch" --json
mindie exp task claim --campaign decode --task pack --owner worker-1 --ttl 900 --json
mindie exp task submit --campaign decode --task pack --owner worker-1 --attempt 1 --file candidate.patch --json
mindie exp task list --campaign decode --compact --json
mindie exp task list --campaign decode --task pack --json
mindie exp task recover --campaign decode --task pack --output recovered.patch --json
```

- `--compact` groups IDs under `ready`, `blocked`, `claimed`, `reconcile` and `submitted`. Inspect a single assignment with `--task`. Readiness reflects dependencies and scopes at one instant. Claim successfully before dispatch. If `truncated=true`, verify `spill.path` against `spill.sha256` and read the full result or narrow the query. Never schedule from a preview.
- `--scope` is an exact exclusion label within a campaign. `--depends-on pack` waits only for delivery. Check measured verdicts separately for performance dependencies. Recover the artifact to a new path outside the working copy and verify its digest and contents before removing the worker.
- Use `renew` before expiry. Only after confirming the previous attempt and any associated jobs have stopped, use the same `--owner` and `--attempt` with `requeue --confirmed-stopped`. Expiration never redispatches automatically. Late submissions cannot overwrite a newer attempt.
- Before acquiring devices, pass the proposal's `--exp-id`, actual `--slots` and maximum total `--duration-seconds` to `exp gate`. Proceed only on `submit`. The workload's measurement program supplies real paired results to `exp record` through inline `trials` or a separate `--pr-ab-file`. Board messages and patch digests cannot establish performance gains.

### `mindie sim` & Workflow Execution Contracts (Uniform I/O, Diagnostics & Host Safety)

- **Sole Zero-Execution Launch Importer (`--from-script` / `from_launch()`) & Orthogonal Overrides**: `explain`, `predict`, `compare`, `reconcile`, and `sweep` share one orthogonal input surface — either `--from-script <path|->` parsed statically by `from_launch()` (supporting `vllm serve` / `vllm-ascend`, `sglang`, `mindie-service`, `serve.sh`, JSON/YAML manifests, and Profiler `capture_meta` with zero shell execution and explicit disposition of every unconsumed flag) or `--model` + `--hardware` combined with parallel, runtime, optimization, speculation, workload flags, and repeatable `--override KEY=VALUE` canonical overrides.
- **Uniform Output Rendering & Read-Only Zero-Spill Mode**: All 9 subcommands support `--format text|md|json` (one-screen text, Markdown, or JSON), atomic file output via `--out <path>`, canonical `mindie.result/1` envelopes via `--json`, strict zero-write/zero-spill execution via `--stdout-only` (suppressing `--out` and spill files), and zero-I/O `mindie-cli-schema/1` introspection via `--schema`.
- `mindie sim formula-score --formula-json kernel.json --hardware Ascend950DT_9582 --measured-us 330 --tier deepseek_strict --format json` reads [a symbolic kernel or explicit work ledger](architecture/mindie-sim.en.md#scoring-a-single-kernel-from-mathematics) on the execution host. Omit `--measured-us` for a projection. A failed gate returns the scorecard with exit code 3.
- **Structured `SimDiagnosticError` (Exit Code `2`)**: Unknown fields, retired historical aliases (e.g., `deployment_mode` -> `workload.role`, `tpot_ms` -> `workload.tpot_slo_ms`, `tensor_parallel_size` -> `parallel.tp`), invalid values, and admission violations fail closed with exact canonical names and close-match fix guidance; under `--json`, errors map directly into `InputRepairHint` records for single-turn agent self-correction.
- **Pre-Flight ETA Admission, `stderr`-Only Heartbeats & Clean Interruption**: Before launching multi-candidate grids (`mindie sim sweep` and `mindie sim ceiling`), the runtime probes cgroup-aware CPU, available RAM, swap/commit pressure, and C11 readiness, failing fast with exit code `3` (`status: "local_compute_insufficient"`, `decision: "offload_recommended"`) when local ETA exceeds `120 s` on constrained/unaccelerated hosts or memory pressure is `critical`, honoring `--budget-s <seconds>`, `--allow-slow-local`, and `MINDIE_SIM_BUDGET_S`. Progress frames (`mindie-sim-heartbeat/1`) emit strictly to `stderr` (disable via `MINDIE_DFX_HEARTBEAT=0`) with `0` stdout contamination and `<= 2 s` zero-orphan child cleanup on `SIGINT`/`SIGTERM` (exit code `130`). `mindie workflow calibrate-stack` persists per-stage progress in `SQLite WAL` for crash-resumable hardware calibration.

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

# 4. Pure-CPU causal prediction, counterfactual comparison, causal explanation, and grid sweeps (zero NPU lease)
mindie sim catalog --hardware
mindie sim predict --model qwen3-32b --hardware a3 --num-devices 8 --tp 4 --dp 2 --service --tpot-slo-ms 25 --format md
mindie sim explain --from-script ./serve.sh --hardware a3 --against-trace ./kernel_details.csv --out ./explain.md
mindie sim compare --model deepseek-v3.2 --hardware a3 --num-devices 16 --tp 2 --dp 8 --ep 16 --arm mc2:opt.fused_mc2=1 --format text
mindie sim sweep --model qwen3-32b --hardware a3 --num-devices 8 --tp-grid 2,4,8 --batch-grid 8,16 --budget-s 60 --stdout-only --json

# 5. Inspect versioned Ascend operator ABIs without CANN headers or build a cold-L2 standalone repro
mindie profiler inspect-op-abi --version 9.3 --list
mindie profiler inspect-op-abi aclnnFusedInferAttentionScoreV2 --version 9.3 --json
mindie profiler fabric-probe --world-sizes 2 --aicpu --fit-p18 --dry-run

# 6. Run a 4-die benchmark under a conflict-free HostQueue lease or resume an interrupted workflow
mindie lease run a3-dev --count 4 --per-die-hbm-mb 40000 -- pytest tests/npu_smoke.py
mindie workflow list --json
mindie workflow resume <campaign_id>
```

For disaggregated serving, inspect the first event from `triage`. An explicit EP window assertion preserves the required and configured bytes and rounds the minimum up to whole MiB. Check each rank’s `HCCL_BUFFSIZE_EP`, maximum dispatch batch and free device memory before resizing. An unpack error directly after a generated kernel frame calls for checking signatures and isolated cache directories. The exception alone cannot establish a cache collision.

---

## Four-Tier Graded Knowledge Retrieval & Distillation

MindIE-Agent ships with a structured Ascend engineering corpus (`542` units and `117` empirical evidence files across 9 domains: `vllm-ascend`, `operators`, `infer-core`, `infer-distributed`, `infer-observability`, `infer-ops-compat`, `mindie-sd`, `xllm`, and `agent-engineering`). See the [Glossary](./glossary.en.md) for formal definitions.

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

Quick distillation derives an ID from the title. Submitting the same content again leaves the revision unchanged. If that ID already holds different content, the command preserves it and returns `duplicate_detected`. Pass `--update <ref>@<revision>` to revise the original or `--force-new` to keep both. The flags are mutually exclusive. Use `--dry-run` to preview either operation.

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
| `2` | `USAGE_ERROR` | Invalid CLI arguments, unknown subcommand, validation error, or `SimDiagnosticError` (check `input_repair` or run `--schema`) |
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
| `MINDIE_SIM_BUDGET_S` | Unset (per-command default) | Global wall-clock budget in positive finite seconds for `mindie sim sweep` and related grids (equivalent to `--budget-s`) |
| `MINDIE_DFX_HEARTBEAT` | `1` (enabled) | Set to `0` to suppress `stderr` `mindie-sim-heartbeat/1` progress frames (equivalent to `--quiet`) |
| `MINDIE_KB_FEEDS_ROOT` | Unset | Point directly at an unpacked read-only corpus tree without running `kb sync` |
| `MINDIE_COORD_HOST_STATE_DIR` | `/var/tmp/mindie-coord/v2` | Remote state directory for the `HostQueue` daemonless lease engine |
| `MINDIE_MCP_READ_WORKERS` / `MINDIE_MCP_MUT_WORKERS` | `6` (`4..8`) / `4` (`2..4`) | Tune read-only and mutating worker pool concurrency in `MCPStdioServer` |
| `MINDIE_MCP_EXPOSE_ADMIN` | `0` | Set to `1` to expose the restricted `remote_admin` MCP tool |

</details>
