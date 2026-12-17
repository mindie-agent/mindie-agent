# Glossary & Core Concepts Reference

[简体中文](./glossary.md) · **English** · [Back to Home](../README.en.md) · [Docs Portal](./README.en.md) · [System Architecture](./architecture.en.md) · [Documentation Governance](./doc-governance.en.md)

This reference defines the official bilingual vocabulary of the **MindIE-Agent** open-source project. MindIE-Agent bridges **AI coding agent protocols**, **Huawei Ascend NPU systems engineering**, and **first-principles performance modeling**. Establishing crisp, self-explanatory terminology—free of opaque internal lab shorthand—keeps human engineers, open-source contributors, and AI coding agents aligned on exact technical meaning.

> [!TIP]
> **Terminology Principle**: User- and contributor-facing prose always leads with clear, descriptive open-source concept names. Industry-standard systems and AI hardware terms (`MCP`, `CANN`, `NPU`, `HBM`, `TP/EP`, `TTFT/TPOT`, `Roofline`) stay in standard English across both Chinese and English docs.

---

## 1. Platform Vision & Host Integration Concepts

| English Term | Chinese Term (`简体中文`) | Code / Wire Identifier | Definition & Design Intent |
| --- | --- | --- | --- |
| **Agent-Native AI Infrastructure Platform for Ascend** | **面向 AI Agent 的昇腾基础设施平台** | `mindie-agent` | MindIE-Agent's core identity: equipping everyday AI coding agents with collective Ascend engineering memory, one-sentence remote NPU execution, live profiling, causal performance simulation, and zero-contamination fault diagnosis. |
| **Host Coding Agent** | **宿主 AI 编程客户端** | `codex`, `cc`, `agy`, `kimi`, `oc`, `dsh`, `wb`, `omp`, `zcode` | The terminal or desktop AI coding assistant where a developer works natively—supporting OpenAI Codex CLI, Claude Code, Google Antigravity, Kimi CLI, OpenCode, DSH, WorkBuddy, OMP, and ZCode. |
| **Host-Dialect Adapter** | **宿主方言适配器** | `HarnessAdapter` (`canonical`, `claude_wb`, `agy`, `codex`, `kimi`) | Pure-function adapter layer in `mindie_agent/mcp/adapters.py` that maps MindIE-Agent's 11 resident MCP tools to each host's native naming conventions and argument schemas while keeping `tools/list` compact (`<= 6,500 B`). |
| **Silent Default-On Progressive Disclosure** | **静默按需挂载（零唤醒口令）** | `SKILL.md` (`<= 20` lines) | Once installed, capabilities are ready immediately with zero activation slash commands. Non-Ascend workspaces experience zero prompt clutter; domain guidance loads only when Ascend tasks arise. |
| **Zero-Binding MCP Invocation** | **零前置绑定 MCP 调用** | `MCPStdioServer` | Standard MCP `tools/call` requests succeed on the very first call without prior lifecycle hooks, session nonces, or custom `_meta` handshakes. |
| **Non-Generational Stable Entry Shim** | **无代际稳定入口垫片** | `current/mindie_shim.py` | A `< 50`-line pure-stdlib launcher permanently located at `$MINDIE_DATA_HOME/current/mindie_shim.py`. Host configurations point exclusively to this stable path so runtime upgrades never rewrite host config files. |
| **Dual-Slot Atomic Upgrade & Rollback** | **双槽位原子升级与回滚** | `pointers.json` + `.inuse` | Self-managed runtime layout retaining `current` and `previous` isolated virtual-environment slots. Upgrades validate candidate health via two-stage probes before atomic pointer cutover, protecting active sessions via `.inuse` file locks and enabling instant rollback. |

---

## 2. Ascend Knowledge & Privacy Governance Concepts

MindIE-Agent ships a curated Ascend engineering corpus (`mindie-corpus/3`) organized by evidence strength so AI agents never confuse unverified Folklore with hard silicon or software contracts.

| English Term | Chinese Term (`简体中文`) | Schema / Values | Definition & Design Intent |
| --- | --- | --- | --- |
| **Four-Tier Graded Knowledge Units** | **四级工程知识单元** | `mindie-graded-unit/1` | Structured domain knowledge categorized into four explicit evidence tiers (always spell out the tier role on first mention rather than writing bare `L1–L4`):<br>• **Hardware & Software Axioms (`L1`)**: Silicon specifications, CANN/framework invariants, and reproducible empirical baselines;<br>• **Troubleshooting SOPs (`L2`)**: Condition-matched diagnostic checklists for faults and hangs;<br>• **Engineering Workflows (`L3`)**: End-to-end playbooks for 0-day model bring-up, accuracy alignment, and tuning;<br>• **Verified Optimization Patterns (`L4`)**: Proven kernel or serving optimizations complete with preconditions, source provenance, and `rejected_history` records of failed attempts. |
| **Two-Layer Knowledge URI** | **双层解耦知识标识** | `mindie://<node_path>/<unit_id>@<revision>` | Decouples logical unit identity (`unit_id@revision`) from directory hierarchy (`node_path`), ensuring repository layout reorganizations (`git mv`) never break pinned references. |
| **Public Feeds vs. Private Local Store** | **公共知识源与本地私有库隔离** | `feeds/` vs. `local/` | `mindie kb sync` atomically updates read-only public knowledge (`feeds/`) without touching private troubleshooting units distilled locally via `mindie kb distill` (`local/`). |
| **Privacy Consent Tiers** | **五档隐私与共享授权级别** | `mindie-consent/1` (`privacy.json`) | Explicit opt-in consent state governed by `mindie sharing`:<br>• `local-only` (**default**): 100% local execution and retrieval with zero outbound uploads;<br>• `local-assist`: Local experience distillation enabled, zero outbound traffic;<br>• `diag-only`: Opt-in outbound reporting for dual-layer-redacted diagnostic records only;<br>• `contribute-kb`: Opt-in community knowledge PR staging within authorized project roots;<br>• `contribute-all`: Both community knowledge PRs and redacted diagnostic reporting enabled. |
| **Fail-Closed Dual-Layer Redaction** | **拒绝静默降级的双层脱敏管线** | `redact_local` + `redact_outbound` | Layer 1 (`redact_local`) sanitizes secrets, tokens, credentials, and private IPv4 addresses in `< 5 ms` before local disk writes. Layer 2 (`redact_outbound`) enforces `gitleaks >= 8.30.1` prior to any outbound export—blocking immediately if `gitleaks` is absent, times out, or flags any pattern. |

---

## 3. Remote Engineering, Cluster Coordination & Offloading Concepts

| English Term | Chinese Term (`简体中文`) | Code / CLI Surface | Definition & Design Intent |
| --- | --- | --- | --- |
| **Ascend Hardware Generation Profiles** | **昇腾硬件代际画像** | `A2`, `A3`, `A5`, `310P` | First-class hardware generations modeled and probed across the platform, including **Ascend 910B (A2)**, **Ascend 910C (A3 Dual-Die)**, **Ascend 950DT (A5)**, and inference accelerators. |
| **Pre-SSH Destructive Command Guard** | **SSH 发送前高危命令拦截守卫** | `remote/command_policy.py` | Single-pass `< 0.2 ms` lexical shell analyzer that blocks unconfirmed NPU resets (`npu-smi set -t reset`), host shutdowns/reboots, disk formatting, and root-filesystem `rm` operations before any SSH packet leaves the client. |
| **Daemonless Device Lease Queue** | **无守护进程设备租约队列** | `HostQueue` (`mindie lease`) | Multi-agent NPU coordination protocol requiring zero resident daemons on remote servers—arbitrating per-Die HBM budgets, concurrent compile slots, and multi-card gang allocations over SSH. |
| **Three-Tier Ascend NPU Health Policy** | **昇腾 NPU 三级健康准入策略** | `OK > Warning > Alarm` | Tiered device admission rule for `HostQueue`: prefers `OK` dies, admits `Warning` and non-fatal `Alarm` dies with non-blocking `health_warnings`, and hard-rejects `Critical`/`Fault`/`Error`/`Offline`/`Fail` dies fail-closed. |
| **Monotonic Fence Token** | **单调围栏令牌** | `fence_token` | Strictly increasing integer token issued with every `HostQueue` lease acquisition so stale or timed-out workers can never release or clobber a newer holder's active NPU lease. |
| **Four-Tier Adaptive Workload Offloading** | **四级算力自适应卸载** | `T0–T3` (`mindie_agent/offload/`) | Deterministic routing across compute footprints:<br>• **`T0` Local Instant CPU**: Sub-second lightweight local logic;<br>• **`T1` Compiled CPU Acceleration**: Runs native C11 simulation engines locally or auto-offloads large sweeps to multi-core remote Linux `/dev/shm` without consuming NPU leases;<br>• **`T2` Remote In-Place Streaming**: Streams multi-GB `msprof` databases directly on remote hosts and returns compact KB-scale JSON summaries;<br>• **`T3` Remote Leased NPU Execution**: Runs live NPU benchmarks and captures bound to `HostQueue` device IDs and fence tokens. |
| **Tri-State Outcome & Receipt Honesty** | **三态执行结果与回执诚实性** | `OutcomeState` (`succeeded`, `failed`, `unknown`) | Separates confirmed success, confirmed failure, and uncertain external side effects (`unknown`). When a primary remote operation succeeds but local receipt persistence fails, the tool preserves `succeeded` (exit `0`) with `receipt_unconfirmed=True` rather than triggering unsafe blind retries. |

---

## 4. Profiling, Causal Simulation & Precision Debugging Concepts

| English Term | Chinese Term (`简体中文`) | Code / CLI Surface | Definition & Design Intent |
| --- | --- | --- | --- |
| **Remote In-Place Streaming Analysis** | **远端原地只读流式剖析（零原始大文件回传）** | `mindie profiler analyze` | Queries `msprof` SQLite and trace artifacts in place on remote hosts in strict read-only mode (`mode=ro`, `PRAGMA query_only=ON`) within `<= 512 MiB` RSS, eliminating multi-GB trace downloads. |
| **Unified Operator ABI Invocation IR** | **统一算子 ABI 调用中间表示** | `AbiInvocationSpec` (`mindie-op-abi-registry/3`) | Pure-stdlib immutable contract describing named input/output tensor logical/physical shapes, storage layouts, and provenance-tagged attributes across CANN `8.0–9.3` and 10 operator ecosystems (`aclnn`, `torch_npu`, `vllm_ascend`, `Triton`, `TileLang`, `AscendC`, `HCCL`, etc.) without fabricating unobserved values. |
| **Five-Layer Causal Performance Modeling Pipeline** | **五层因果性能仿真管线** | `mindie sim` (`PredictionSpine`) | Pure-CPU, zero-device-context causal simulator spanning: (1) Scenario & Precision Contracts, (2) Hardware Primitives & Model Catalog, (3) Discrete-Event Execution, Collectives & Memory Engine, (4) Operator Families, Sharding & Serving Scheduler, and (5) Runtime Stack Adapter, Graph Rewrite & SLA/PD Deployment Solver. |
| **Four-Dimensional (4D) Efficiency Decomposition** | **四维硬件效率拆解** | `mindie sim efficiency` | Decomposes step time into Matrix Compute Utilization (`Cube_MFU`), Vector Compute Utilization (`Vec_MFU`), HBM Bandwidth Utilization (`MBU`), and Interconnect Utilization / Compute-Communication Overlap (`Link_Util` / `CV_Overlap`). |
| **Prefill-Decode (PD) Disaggregation & SLA Pareto Solver** | **预填充-解码分离与 SLA 帕累托求解** | `mindie sim ceiling` | Evaluates `DP × TP × EP × PP × CP` sharding topologies and Prefill/Decode pool ratios completely offline to find Pareto-optimal hardware deployments meeting `TTFT` and `TPOT` service-level objectives. |
| **Pre-Flight ETA Admission & BoundedMapPool v2** | **预检耗时准入与有界并发池** | `local_compute_insufficient` / `BoundedMapPool` | Probes cgroup CPU, available RAM, swap pressure, and C11 readiness before heavy sweeps—halting slow constrained/unaccelerated runs (`> 120 s`) with exit code `3` and offload guidance—while a single flat bounded pool enforces `<= 2 s` cross-OS zero-orphan worker cleanup. |
| **2-Tier Trace & Atomic Generation Publish** | **双层时间线与原子代际发布** | `.runs/<run_id>/` + `artifact_manifest.json` | `msprof` / Perfetto-compatible two-tier timeline (`< 25 MB`: Tier-A host/hardware/HCCL/counters + Tier-B intra-kernel DaVinci pipe lanes) published atomically with bilingual `.xlsx`, offline `.html`, and `agent_brief.json` after `fsync` and SHA-256 verification. |
| **Zero-Device-Context Fault Triage** | **零设备上下文故障分诊** | `mindie dbg decode-code` / `triage` | Decodes CANN/RTS error codes and streams `plog` logs without importing `torch`/`torch_npu` or initializing wedged NPU contexts—cleanly isolating faulty ranks, slow links, and operator errors. |
| **Zero-Pickle Debug Capsule** | **零反序列化安全调试胶囊** | `Safe Capsule v2` (`mindie-capsule/2`) | Operator state snapshot format built on `safetensors` binary blocks, a strict 12-type JSON allowlist codec, and verify-first `SHA256SUMS` digests—completely free of `pickle` or `torch.load` arbitrary code execution risks. |
| **Crash-Recoverable Engineering Campaigns** | **可恢复工程战役工作流** | `mindie workflow` (`CampaignKernel`) | Multi-stage SQLite WAL state machines with SHA-256 sealed receipts (`calibrate-stack`) supporting safe interruption, `resume`, and `reconcile` for long-running stack calibration campaigns. |
| **Scientific AB/BA Experiment Ledger** | **科学双盲对照实验账本** | `mindie exp` | Five-table SQLite ledger recording `.so` binary digests, environment fingerprints, and alternating AB/BA benchmark trials—preventing compounded speedup claims and promoting validated wins into knowledge units (`promote-to-kb`). |

---

## 5. Industry-Standard Technical Terms Kept in English

The following industry-standard terms remain in standard English across both `.md` and `.en.md` documentation:

| Category | Standard English Terms | Scope Summary |
| --- | --- | --- |
| **Protocols & Host Runtime** | `MCP`, `CLI`, `JSON-RPC 2.0`, `SSH`, `SQLite WAL`, `WSL2`, `DrvFS`, `PyYAML`, `gitleaks` | Model Context Protocol, command-line tooling, write-ahead-logged SQLite concurrency, Windows Subsystem for Linux, and cross-platform filesystem mounts. |
| **Ascend Silicon & System Stack** | `NPU`, `CANN`, `AscendC`, `ACLGraph`, `HBM`, `UB` (Unified Buffer), `L2 Cache`, `Cube`, `Vector`, `MTE`, `HCCS`, `SIO`, `RoCE`, `HCCL`, `msprof`, `npu-smi`, `plog`, `safetensors` | Ascend AI Core compute/memory engines (`Cube`, `Vector`, `MTE`, on-chip `UB`), scale-up/scale-out interconnects (`HCCS`, `RoCE`), collective communications (`HCCL`), graph capture (`ACLGraph`), and profiling/diagnostic tooling. |
| **Distributed Serving & Metrics** | `TP`, `DP`, `PP`, `EP`, `CP`, `SP`, `PD`, `MoE`, `MLA`, `GDN`, `KV Cache`, `TTFT`, `TPOT`, `ITL`, `MFU`, `MBU`, `SLA`, `SLO`, `Roofline`, `Pareto` | Tensor/Data/Pipeline/Expert/Context/Sequence parallelism, Mixture-of-Experts, Multi-head Latent Attention, Gated DeltaNet, Time To First Token, Time Per Output Token, Inter-Token Latency, and roofline efficiency metrics. |

---

<a id="retired-shorthand"></a>

## 6. Retired Internal Shorthand & Canonical Replacements

Internal sprint labels, postmortem numbers, and lab runbook nicknames are retired from public documentation. Contributors and AI agents should apply the canonical replacements below:

| Retired / Restricted Shorthand | Canonical Open-Source Replacement | Permitted Narrow Scope |
| --- | --- | --- |
| Unqualified `L0 / L1 / L2 / L3 / L4` | Spell out **Four-Tier Graded Knowledge Units (`L1–L4`)**, **Single-Package Acyclic Architecture**, or **Five-Layer Causal Modeling Pipeline** | Keep `L1–L4` only as schema tier values; keep `L0_SCHEMA..L5B_*` only inside the machine-parsed `mindie-sim` `AG015` manifest and paired Mermaid diagram. Never call live hardware benchmarks `L4`. |
| `P1–P8`, `P2.7`, `P2.8` | State the explicit architectural guarantee: **Zero-Binding MCP Invocation**, **Silent Default-On Progressive Disclosure**, or **Dual-Slot Atomic Upgrade & Bounded Storage** | Never used in public prose. |
| `Wave 0..3`, `Wave A/B`, `B0..B4`, `RTA-11`, `MR-3`, `HAR-30`, `W2/W3-PATROL-*` | Describe the active invariant, capability, or regression test coverage directly | Never used in active public docs. |
| `SFG` / `SFG-001` | **Fail-Closed Execution (Zero Silent Fallback)** / **Anti-Silent-Fallback Static Gate** | Mentioned only when referencing `scripts/ci/check_no_silent_fallback.py`. |
| `DFX` / `DFX001` | **Runtime Observability & Self-Diagnostics** | Keep literal `mindie dfx status` only when documenting the CLI subcommand. |
| `verification-4machines` / `patrol-matrix` / `4machines` | **[Multi-Platform & Live Cluster Verification](./verification.en.md)** | Former internal lab runbooks are retired and removed. |
| `AG001–AG020`, `ENT001–006`, `R3`, `R7`, `OMP G1–G4` | Lead with descriptive names: **Architecture-Doc Bijection Gate (`AG015`)**, **Enterprise Network & TLS Gate**, **Release Consumer Contract Gate**, **Isolated Wheel Smoke Gate**, **Cross-Platform Host Compatibility Checks** | Rule IDs appear only in [Documentation Governance](./doc-governance.en.md), [Contributing Guide](../CONTRIBUTING.en.md), and [Release Process](./release-process.en.md) alongside exact CI scripts—never on the homepage hero or quickstart. |
