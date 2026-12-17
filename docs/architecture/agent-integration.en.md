# AI-Agent Integration Architecture (AI-Agent-as-a-User)

[简体中文](./agent-integration.md) · [System Architecture](../architecture.en.md) · [Causal Simulator Architecture](./mindie-sim.en.md) · [CLI & MCP Reference](../cli-and-mcp.en.md) · [Install & Update](../install-and-update.en.md) · [Glossary](../glossary.en.md)

Most infrastructure tools are built exclusively around a human developer reading unbounded terminal output. When an AI coding agent invokes those tools, failure modes multiply rapidly: bloated tool schemas crowd out reasoning context, brittle pre-call handshake tokens break subagents, multi-hundred-megabyte logs truncate JSON streams, and a single helper error stalls the entire task.

MindIE-Agent is architected from first principles around **AI-Agent-as-a-User**. Instead of trapping users inside another closed chat wrapper, it integrates natively into **Claude Code**, **OpenAI Codex CLI**, **Google Antigravity**, **Kimi CLI**, **OpenCode**, **DSH**, **WorkBuddy**, **OMP**, and **ZCode** through **single-source multi-host compilation**, **Silent Default-On Progressive Disclosure**, **Zero-Binding MCP Invocation**, **token-budgeted responses**, and **honest native escape routes**.

---

## 1. Design Philosophy: Treating AI Coding Agents as First-Class Users

When a developer asks their coding agent in plain language—*"Connect to our remote Ascend cluster, find the best parallel config for Qwen3 on 8 A3 cards under TPOT <= 25ms, and verify it with a live benchmark"*—the underlying substrate must optimize simultaneously for **minimal context tax, zero brittle session state, and deterministic self-recovery**:

| Traditional Tooling Friction for AI Agents | MindIE-Agent's Agent-Native Architecture |
| --- | --- |
| **Resident Prompt & Schema Bloat**: Exposing dozens of verbose MCP tools and multi-thousand-token instructions burns context budget before the agent reads a single line of user code | **Dual-Surface Split (Resident MCP + Lazy CLI)**: Default MCP exposes strictly **11 high-frequency tools** (`tools/list <= 6.5 KiB` across all dialects) paired with a `<= 20`-line / `<= 600`-token `SKILL.md`; heavy simulation, profiling, and workflows run via `< 25 ms` lazy CLI subcommands and `0`-token on-demand skills |
| **Mismatched Host Tool Idioms**: Each coding agent is trained on distinct native tool conventions (`Read/Bash`, `read_file/run_command`, `exec_command/write_stdin`), causing parameter hallucinations on unfamiliar schemas | **5 Pure-Function Host-Dialect Families**: During MCP `initialize`, the gateway resolves the host identity once and projects canonical operations into the exact tool names and job-handle keys native to that host |
| **Fragile Pre-Call Session Binding**: Requiring `PreToolUse` hook nonces, private `_meta` headers, or session bind files breaks forked subagents and concurrent tool batches | **Zero-Binding MCP Invocation**: Standard `tools/call` works on packet one with zero `_meta`, zero prior hooks, and zero synthetic nonces; 8 of 9 hosts run with **zero lifecycle hooks** (`0 ms` per-turn overhead) |
| **Context-Flooding Raw Dumps**: Dumping thousands of `plog` lines or raw `msprof` tables straight to `stdout` blows up context windows or corrupts JSON parsing | **Navigation-First Retrieval + Bounded Spill Pointers**: Knowledge queries return compact navigation cards and deduplicated deltas first; oversized payloads atomically spill to disk behind a valid JSON `SpillPointer` with SHA-256 and preview fields |
| **Dead-End Tool Errors**: Cryptic tracebacks cause blind retry loops or duplicate remote mutations after a network hiccup | **1-Step Input Repair + Tri-State Honesty & Escape Routes**: Invalid arguments return actionable `InputRepairHint` examples; ambiguous remote writes halt for read-only reconciliation; helper failures hand off cleanly to native shell/SSH |

---

## 2. Single-Source Integration Across 9 Hosts & 5 Tool-Dialect Families

Maintaining nine separate host plugins by hand inevitably leads to schema drift and broken upgrades. MindIE-Agent compiles every host integration from a single declarative manifest (`plugins/ssot.yaml`, paired with `packages/mindie-host-js/` and `mindie_agent/install/_ssot_compiled.py`), routing all nine hosts to one non-generational entry path (`$MINDIE_DATA_HOME/current/mindie_shim.py`):

```mermaid
flowchart LR
    SSOT["Single Source of Truth (plugins/ssot.yaml + SKILL.md.tmpl)"] --> GEN["Installer & Manifest Compiler (mindie_agent/install/)"]
    GEN --> H1["Claude Code / WorkBuddy / ZCode (claude_wb dialect)"]
    GEN --> H2["Google Antigravity (agy dialect)"]
    GEN --> H3["OpenAI Codex CLI (codex dialect + 3s Interrupt hook)"]
    GEN --> H4["Kimi CLI (kimi dialect)"]
    GEN --> H5["DSH / OpenCode / OMP (canonical dialect)"]

    H1 --> SHIM["Stable Entry Shim (current/mindie_shim.py)"]
    H2 --> SHIM
    H3 --> SHIM
    H4 --> SHIM
    H5 --> SHIM
    SHIM --> MCP["Concurrent Zero-Binding MCP Gateway (mindie_agent/mcp/)"]
```

### 2.1 Nine-Host Integration Matrix

| Coding Host | Host ID (`--host`) | Dialect Family (`AdapterFamily`) | Native Registration Mechanism | Lifecycle Hook Footprint |
| --- | --- | --- | --- | --- |
| **Claude Code** | `cc` | `claude_wb` | Static JSON MCP config exposing `remote_Read` / `remote_Bash` / `remote_Task` | **0 hooks** (`0 ms` per-turn latency) |
| **OpenAI Codex CLI** | `codex` | `codex` | Static JSON MCP config + curated env passthrough exposing `remote_exec_command` / `remote_write_stdin` | **1 `Interrupt` hook** (`3 s` cap for in-flight cancellation) |
| **Google Antigravity** | `agy` | `agy` | Absolute-path static JSON config exposing `remote_read_file` / `remote_run_command` / `remote_manage_task` | **0 hooks** (slash-command disabled, pure semantic routing) |
| **DSH** | `dsh` | `canonical` | Dynamic Cordis JS module stripping cross-host env variable leakage | **0 hooks** |
| **Kimi CLI** | `kimi` | `kimi` | MCP JSON registration + compact system prompt (`<= 467 B`) exposing `remote_Read` / `remote_Bash` | **0 hooks** |
| **WorkBuddy** | `wb` | `claude_wb` | Multi-manifest static bundle with multi-account backup & rollback | **0 hooks** |
| **OpenCode** | `oc` | `canonical` | Programmatic ESM plugin aligned with XDG config paths | **0 hooks** |
| **OMP** | `omp` | `canonical` | TypeScript extension link + static JSON MCP registration | **0 hooks** |
| **ZCode** | `zcode` | `claude_wb` | Atomic `~/.zcode/cli/config.json` (`mcp.servers`) & `~/.zcode/skills/` registration; detects CLI & macOS `/Applications/ZCode.app` | **0 hooks** |

### 2.2 Pure-Function Host-Dialect Adapters (`mindie_agent/mcp/adapters.py`)

Coding agents internalize distinct tool signatures and job-handle identifiers during training (`task_id` in Claude/WorkBuddy/Kimi, `TaskId` in Antigravity, `session_id` + empty-input `remote_write_stdin` polling in Codex, and `job_id` in canonical MCP clients).

`mindie_agent/mcp/adapters.py` bridges these dialects through **five pure-function `HarnessAdapter` families** (zero disk I/O, zero subprocesses, zero mutable globals):
1. During `initialize`, the gateway resolves and freezes `ResolvedHostSession` once via **`--host` CLI flag -> `clientInfo.name` -> `canonical` fallback**;
2. Incoming tool arguments are validated and translated into immutable `KernelOp` dataclasses (`KbQueryOp`, `RemoteEditOp`, `RemoteBashOp`, etc.), making invalid flag combinations (such as simultaneous `overwrite` + `append`) unrepresentable;
3. Outgoing `KernelResult` records are projected back into the host's native key names and text/image content blocks.

---

## 3. Silent Default-On Progressive Disclosure & Non-Ascend Isolation

Developer tooling should **activate effortlessly on Ascend tasks and disappear completely in unrelated repositories**. MindIE-Agent achieves **Silent Default-On Progressive Disclosure** through a three-tier context hierarchy:

```mermaid
flowchart TD
    TURN["New Agent Session / User Prompt"] --> CHECK{"Involves Ascend NPU / Remote Cluster / Inference Tuning?"}
    CHECK -- "No (Web / Backend / General Coding Workspace)" --> IDLE["Zero-Intrusion Idle State: 0ms Hook Cost · 0 SQLite/Ring Writes · 0 Capture"]
    CHECK -- "Yes (Matches Ascend Engineering Semantics)" --> T1["Tier 1 (Resident <=600 tok): Compact SKILL.md + 11 Core MCP Tools"]
    T1 --> NEED{"Needs Closed-Loop Tuning or Multi-Stage Workflows?"}
    NEED -- "Everyday Remote Ops & Knowledge Lookup" --> EXEC1["Call kb_query / remote_* or mindie-agent <cmd> --schema"]
    NEED -- "Explicit /mindie-swarm Closed-Loop Tuning" --> T2["Tier 2 (0 Resident Tokens, Manual-Only): mindie-swarm + On-Demand guide show"]
    T2 --> EXEC2["Run Structured CLI Loop (exp / workflow / sim / profiler --json)"]
```

1. **Tier 1 — Ultra-Compact Resident Routing (Zero Wake-Up Slash Commands)**
   - Users never need to type `/mindie-agent` to unlock capabilities; primary agents, forked subagents, and background automations route semantically out of the box.
   - CI gates enforce a strict **`<= 20`-line, `<= 600`-token** ceiling on `plugins/templates/SKILL.md.tmpl` and ban installation, proxy, or `SHA256SUMS` boilerplate from runtime skills (all onboarding and enterprise network docs live strictly under `docs/install/`).
2. **Tier 2 — Zero-Resident-Cost Specialist Skills & Schema Self-Discovery**
   - Closed-loop swarm experimentation (`skills/mindie-swarm/SKILL.md`) carries **0 resident tokens** and is **manual-invocation only** (loaded only when the user explicitly invokes `/mindie-swarm` or `$mindie-swarm`); focused progressive guides (`bootstrap`, `model`, `profile`, `stack`, `replay`, `verify`) load on demand via `mindie-agent guide show <topic>`, while long-running stack calibration runs through `mindie-agent workflow calibrate-stack`, keeping extra workflow shells out of resident context.
   - Before guessing CLI flags on any subcommand, agents invoke `mindie-agent <subcmd> --schema` to retrieve the exact `mindie-cli-schema/1` JSON contract in milliseconds with zero disk or network side effects.
3. **100% Non-Intrusion in Non-Ascend Workspaces**
   - **Zero Idle Threads or Disk Writes**: Until a tool is actually called, `MCPStdioServer` spawns **0 worker threads** (`<= 40 MiB` idle RSS) and writes **0 files**;
   - **Zero Workspace Clutter**: No hidden dot-directories or unsolicited state files are dropped into user git repositories;
   - **Strict Consent & Scope Isolation**: Privacy defaults to `local-only`, and any opt-in sharing is gated strictly by explicit `authorized_project_roots` in `$MINDIE_CONFIG_HOME/privacy.json`.

---

## 4. Zero-Binding Concurrent MCP Gateway Architecture

`mindie_agent/mcp/server.py` and `router.py` implement a single-process concurrent JSON-RPC 2.0 stdio gateway engineered for zero handshake friction and non-blocking parallelism:

```mermaid
sequenceDiagram
    participant Host as "Coding Host (LSP Content-Length or NDJSON)"
    participant Server as "MCPStdioServer (Dual Framing + Single Write Lock)"
    participant Router as "MCPRouter (<0.1ms Input Hygiene Guard)"
    participant ReadPool as "read_pool (Fast Read Lane, 4..8 Lazy Threads)"
    participant MutPool as "mut_pool (Mutation & Exec Lane, 2..4 Lazy Threads)"

    Host->>Server: initialize (negotiate 2024-11-05..2025-11-25)
    Server-->>Host: <2ms inline capabilities & frozen dialect session
    Host->>Server: tools/call (standard JSON args, zero _meta / zero prior nonce)
    Server->>Router: Validate schema + reject forbidden host-control keys
    alt Read-only call (kb_query / kb_explain / remote_read / glob / grep / ls / read job)
        Router->>ReadPool: Dispatch with monotonic Deadline & CancellationToken
        ReadPool-->>Server: Return structured payload (never blocked by slow builds)
    else Mutating or execution call (remote_write / edit / apply_patch / bash / job stop)
        Router->>MutPool: Execute within bounded budget (up to 600s + 30s..60s grace)
        MutPool-->>Server: Return result & receipt metadata
    end
    Server-->>Host: Serialize response under single write lock
```

- **Zero Pre-Call Session Binding**: Standard MCP `tools/call` succeeds immediately on the first call for all 11 resident tools (plus the compact `445 B` `mindie_workflow` handle when `--surface workflow` is opted in)—requiring zero `_meta` envelopes, zero hook-injected nonces, and zero local bind files. Invoking simulation via `mindie_workflow` (`workflow: "sim"`) likewise requires zero `_meta`, enforces `budget_s <= 610 s` (inside the `630 s` hard watchdog with `>= 10 s` cleanup grace), caps serialized JSON-RPC replies at `8,192 B` with SHA-256 verified `4,096 B` Base64 `read_artifact` chunking, and optionally streams `mindie-sim-heartbeat/1` via `notifications/progress` when `_meta.progressToken` is supplied. Physical NPU and port exclusivity is enforced cleanly on target clusters via `HostQueue` `lease_id` + `fence_token`.
- **Automatic Dual Framing**: Transparently negotiates both LSP `Content-Length` headers and newline-delimited JSON (`jsonl`) with `utf-8-sig` decoding and a `32 MiB` frame ceiling; malformed or oversized frames return JSON-RPC `-32700` without crashing the server.
- **Sub-0.1ms Input Hygiene Guard**: `MCPRouter` enforces `additionalProperties: false` and rejects undeclared `_mindie_*` keys alongside `FORBIDDEN_HOST_CONTROLS` (`dangerouslyDisableSandbox`, `sandbox_permissions`, `password`, `ssh_password`) in `< 0.1 ms` before execution.
- **Lane-Isolated Daemon Pools & Cascading Cancellation**: Separating `read_pool` (default 6 workers, including `sim read_artifact`) from `mut_pool` (default 4 workers) inside bounded daemon-thread pools with a `5 s` release-channel check deadline guarantees `kb_query` and `remote_read` stay snappy during long remote builds and `mindie mcp serve` exits cleanly on `stdin` EOF without hanging. Incoming `notifications/cancelled` events or Codex's inline `mindie_interrupt` (`< 5 ms`) cancel the matching `CancellationToken` without killing detached persistent background jobs.

---

## 5. Context-Window Token Budgeting & Spill-Pointer Mechanics

Every high-frequency surface in MindIE-Agent enforces deterministic bounds so agent context windows stay focused on high-signal evidence:

| Surface / Subsystem | Context-Budgeting & Anti-Flooding Mechanism |
| --- | --- |
| **Two-Step Graded Knowledge Retrieval (`kb_query` -> `kb_explain`)** | `kb_query` defaults to `navigation_only=true`, returning lightweight navigation summaries and applicability conditions first; `known_refs` deduplicates `(unit_id, rev)` entries already in context; an $O(N)$ `< 0.5 ms` packer enforces `token_budget` while **never truncating Hardware & Software Axioms (`L1`)** (setting `budget_met=False` honestly if tight). |
| **Bounded JSON Spill Pointers (`SpillPointer`) & Zero-Spill Mode** | Whenever a serialized CLI `--json` payload exceeds its inline threshold (`16,384 B` default), the framework atomically writes the full artifact and returns a valid JSON `SpillPointer` (`path`, `bytes`, `sha256`, `preview_fields`); passing `--stdout-only` to Sim commands disables all disk writes and spills. Over MCP, Sim replies cap at `8,192 B` and spill cleanly under `.runs/<run_id>/` behind SHA-256 verified `4,096 B` Base64 `read_artifact` reads. |
| **Remote In-Place Streaming Profiling & Compact ABI Cards** | `profiler` aggregates multi-gigabyte `msprof` SQLite traces directly on remote hosts and returns concise bottleneck summaries; `inspect-op-abi` paginates results (`25` per page by default) with each operator ABI card capped at `<= 250` tokens. |
| **Agent-Ready Simulation Brief (`agent_brief.json`)** | Alongside atomically published bilingual workbooks (`*_en.xlsx`, `*_zh.xlsx` via default `--lang both`), offline interactive `.html`, and 2-Tier `trace_view.json`, `mindie sim report` emits a `< 8 KB` `agent_brief.json` digest so agents can read winning parallel placements, Roofline bottlenecks, and ranked optimization actions in one lightweight read. |

---

## 6. Tri-State Receipt Honesty & Native Escape Routes

MindIE-Agent treats every helper tool as **an accelerator, never a roadblock**:

1. **Deterministic One-Step Self-Repair (`InputRepairHint`)**
   - Missing or mistyped flags return exit code `2` with structured `input_repair` hints (`field`, `problem`, `expected`, `suggestion`, and copy-pasteable `example`), enabling agents to self-correct on the very next tool call without guesswork.
2. **Mandatory Reconciliation on `unknown` Writes & Receipt Honesty**
   - When a network drop occurs *after* an external mutation is dispatched, the result halts with `outcome="unknown"`, `effect_state="unknown"`, `retryable=false` (exit code `11`), and an explicit read-only `reconcile_command` (`workflow reconcile` or `remote job status`) so agents verify remote reality before retrying.
   - Conversely, if a remote action succeeded and only local receipt bookkeeping failed, `attach_receipt_warning` preserves `is_error=False` (`OutcomeState.SUCCEEDED`) with `receipt_unconfirmed=True` and `receipt_warning`, preventing destructive duplicate re-runs.
3. **Explicit Degradation Telemetry & Native Escape Routes**
   - Controlled fallbacks (such as running pure-Python simulation when no C compiler is present) attach `degraded=True` and a structured `DegradedReason` rather than failing silently.
   - Whenever a high-level wrapper encounters an unsupported custom environment, the error envelope preserves `original_error`, confirmed endpoint/job handles, and a `native_escape_hint`—guiding the agent to continue smoothly via native shell, standard `ssh`, or task-local scripts within the user's authorization while respecting active `HostQueue` device leases.

---

## Further Reading

- [MindIE-Agent System Architecture](../architecture.en.md): Single-package acyclic layering, dual-slot atomic upgrades, and local-first security overview.
- [CLI, MCP Gateway & Knowledge Reference](../cli-and-mcp.en.md): Full 5-family tool dialect table, 22 CLI subcommands, and JSON schema contracts.
- [Causal Performance Simulator Architecture (MindIE-Sim)](./mindie-sim.en.md): Five-layer causal modeling pipeline and read-only `agent_brief.json` export architecture.
- [Installation, Atomic Updates & Host Integrations](../install-and-update.en.md) · [Privacy & Security Architecture](../privacy-and-security.en.md)
