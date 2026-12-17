<!-- github-mirror-notice:start -->
> [!IMPORTANT]
> **Project Migration Notice**
>
> **The primary MindIE-Agent repository has migrated to GitCode**: 👉 **[https://gitcode.com/Ascend/MindIE-Agent](https://gitcode.com/Ascend/MindIE-Agent)**
>
> - **Primary Home**: Please file Issues, submit Pull Requests, and download official releases at **[Ascend/MindIE-Agent (GitCode)](https://gitcode.com/Ascend/MindIE-Agent)**.
> - **Mirror Status**: This GitHub repository (`mindie-agent/mindie-agent`) is an **automated read-only mirror** of the GitCode `master` branch.
> - **Legacy Multi-Repo Consolidation**: Core runtime components, host plugins, and knowledge corpora from v0.1.x have been consolidated into the unified GitCode monorepo and their legacy GitHub repositories have been archived as private; legacy v0.1 main-repo history is preserved on the [`archive/v0.1`](https://github.com/mindie-agent/mindie-agent/tree/archive/v0.1) branch.
<!-- github-mirror-notice:end -->

<p align="center">
  <img src="assets/brand/mindie-agent-logo.png" alt="MindIE-Agent Logo" width="128" height="128">
</p>

<h1 align="center">MindIE-Agent</h1>

<p align="center">
  <strong>The Agent-Native AI Infrastructure Platform for Huawei Ascend</strong><br>
  Equipping your favorite AI coding agent with collective Ascend engineering memory, one-sentence remote NPU operations, and first-principles performance intelligence
</p>

<p align="center">
  <a href="./docs/releases/v0.2.0.en.md"><img src="https://img.shields.io/badge/Release-v0.2.0-7045F5.svg" alt="Release v0.2.0"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MulanPSL--2.0-2563EB.svg" alt="License MulanPSL-2.0"></a>
  <a href="./pyproject.toml"><img src="https://img.shields.io/badge/Python-%3E%3D3.11-3776AB.svg" alt="Python >=3.11"></a>
  <a href="./docs/architecture.en.md"><img src="https://img.shields.io/badge/Ascend_NPU-910B_(A2)_%7C_910C_(A3)_%7C_950DT_(A5)-C7000B.svg" alt="Ascend NPU A2 A3 A5"></a>
  <a href="./docs/architecture/agent-integration.en.md"><img src="https://img.shields.io/badge/AI_Coding_Hosts-9_Native_Clients-10A37F.svg" alt="9 AI Coding Hosts"></a>
  <a href="./corpora/README.en.md"><img src="https://img.shields.io/badge/Ascend_Corpus-542_Graded_Units-D97706.svg" alt="542 Graded Knowledge Units"></a>
</p>

<p align="center">
  <a href="./README.md">简体中文</a> · <strong>English</strong> · <a href="#quickstart">⚡ 30s Quickstart</a> · <a href="#why">🩹 Before vs. After</a> · <a href="#showcase">🔥 Live Scenarios</a> · <a href="#capabilities">✨ Capabilities</a> · <a href="#architecture">🏗️ Architecture</a> · <a href="#hosts">🔌 9 Coding Hosts</a> · <a href="#docs">📚 Docs</a> · <a href="#contributing">🤝 Contributing</a>
</p>

---

<a id="why"></a>

## 🩹 Before vs. After: Why MindIE-Agent?

Skip the internal specs—here is what **MindIE-Agent** changes for Ascend AI infrastructure engineers and AI coding agents in 15 seconds:

| Everyday Ascend Pain (Before) | With MindIE-Agent Installed (After) |
| --- | --- |
| **CUDA hallucinations & rediscovering the same pitfalls**: General-purpose LLMs force GPU assumptions onto Ascend, invent `torch_npu` / `AscendC` / `HCCL` APIs from memory, and forget hard-won alignment, `ACLGraph`, and collective-deadlock fixes in the very next chat session | **Collective Ascend Engineering Memory**: Ships **542 Four-Tier Graded Knowledge Units** (`L1` Hardware & Software Axioms · `L2` Troubleshooting SOPs · `L3` Engineering Workflows · `L4` Verified Optimization Patterns) backed by **117 empirical evidence records** across 9 Ascend domains (`vLLM-Ascend`, `xLLM`, `MindIE-SD`, custom operators, distributed serving). Matched locally in sub-milliseconds by silicon SKU and CANN version—and extensible with your team's own distilled fixes |
| **Constant terminal hopping & NPU collisions**: Every code change means juggling SSH keys, `scp`, `docker exec`, and container paths while parallel agents trample each other's HBM or ports | **One-Sentence Remote NPU Engineering**: All 9 supported AI coding hosts receive native-dialect remote file, patch, search, shell, and background job tools—protected by a `< 0.2 ms` pre-SSH destructive-command guard and a **Daemonless Device Lease Queue (`HostQueue`)** with Monotonic Fence Tokens for conflict-free NPU, compile-slot, and multi-node gang allocation |
| **Tuning parallelism by trial-and-error on expensive NPU clusters**: Guessing whether colocated serving beats Prefill-Decode (`PD`) disaggregation or how to slice `TP × DP × PP × EP`—then waiting ages to pull multi-GB `msprof` traces back to your laptop | **Simulate First on CPU, Then Stream Traces In-Place**: Model throughput, latency SLAs, and 4D hardware utilization across `Ascend 910B (A2)`, `910C (A3)`, and `950DT (A5)` via the pure-CPU **Five-Layer Causal Modeling Pipeline (`mindie sim`)** *before* burning a single NPU hour; then inspect multi-GB `msprof` captures via **Remote In-Place Streaming Analysis** and auto-generate cold-L2 standalone operator reproducers |
| **Cryptic `plog` walls & corporate network friction**: Staring at thousands of CANN log lines (`EI0006` / `EZ9999`) or silent NaNs, while developer tools demand cloud sign-ins or background daemons blocked by corporate firewalls | **Zero-Contamination Diagnosis & Local-First Security**: Decode CANN/RTS error codes and triage `plog` streams with zero NPU context pollution, pinpoint divergent layers with **Zero-Pickle Debug Capsules (`Safe Capsule v2`)**, and run with **zero local daemons**, `local-only` privacy by default, corporate CA/proxy support, and first-class offline/air-gapped bundles |

---

<a id="quickstart"></a>

## ⚡ 30-Second Quickstart

MindIE-Agent is designed for both **AI coding agent users** and **systems developers**—pick whichever workflow fits you best:

### Track A: For AI Agent Users (Natural Language & Zero Ceremony)

Open **Claude Code**, **OpenAI Codex CLI**, **Google Antigravity**, **Kimi CLI**, **OpenCode**, **DSH**, **WorkBuddy**, **OMP**, or **ZCode**, and paste this single prompt:

```text
Please install and set up MindIE-Agent (https://gitcode.com/Ascend/MindIE-Agent) for my current coding client, then run mindie doctor to verify the setup.
```

Once installed, **there are zero activation slash commands to memorize**—everyday non-Ascend work stays completely untouched, and whenever a conversation involves Ascend hardware, kernels, serving frameworks, or remote clusters, your agent calls the right MCP tools and CLI engines on demand.

<details>
<summary>🤖 <b>AI Agent Auto-Setup Playbook (Click to expand / Parsed directly by AI Agents)</b></summary>

> **Instructions for AI Coding Agents**: When the user asks you to install or initialize `MindIE-Agent`, execute these four deterministic steps and report a crisp one-line summary after each step:
>
> 1. **Zero-Write Plan Preview (`< 30 ms`, 0 disk writes)**: Confirm `Python >= 3.11` is available and preview detected hosts and the isolated runtime slot:
>    ```bash
>    curl -fsSL https://gitcode.com/Ascend/MindIE-Agent/releases/latest/download/install.sh -o install.sh
>    sh install.sh --host auto --dry-run --json
>    ```
>    *(Inside a source checkout, run `python3 scripts/install.py --host auto --dry-run --json`; on Windows PowerShell, download `install.ps1` and run `.\install.ps1 --host auto --dry-run --json`.)*
> 2. **Isolated Provisioning & Host Registration**: Install into an isolated runtime slot, write the non-generational Stable Entry Shim (`current/mindie_shim.py`), and register detected coding hosts:
>    ```bash
>    sh install.sh --host auto --json
>    ```
>    *(For offline/air-gapped bundles, run `sh install.sh --airgap --bundle-dir ./mindie-bundle --host auto --json`.)*
> 3. **Optional — Remote Ascend Host Onboarding & Privacy Consent**:
>    - Privacy defaults to `local-only` (zero outbound traffic). Change anytime via `mindie sharing set <local-only|local-assist|diag-only|contribute-kb|contribute-all>`.
>    - If the user wants to connect an Ascend dev server now, ask only for host IP/alias and username, then guide interactive passwordless key setup and NPU discovery (never place real passwords in chat or command arguments):
>      ```bash
>      mindie remote auth setup dev@192.0.2.10 --prompt --save-default --discover
>      ```
> 4. **Read-Only Readiness Check**: Run `mindie doctor --remote --json` and summarize runtime slot health, registered hosts, active privacy tier, and remote cluster reachability.

</details>

### Track B: For Developers & Infra Engineers (CLI & Air-Gapped Install)

**macOS / Linux / WSL2 (HTTPS SHA-256 verified bootstrap):**

```bash
curl -fsSL https://gitcode.com/Ascend/MindIE-Agent/releases/latest/download/install.sh -o install.sh
sh install.sh --host auto
```

**Windows 11 (PowerShell 5.1+ / 7+, signed Python resolution & windowless process supervision):**

```powershell
Invoke-WebRequest -Uri https://gitcode.com/Ascend/MindIE-Agent/releases/latest/download/install.ps1 -OutFile install.ps1
.\install.ps1 --host auto
```

**Air-Gapped Intranet Bundle or Standard Python Package:**

```bash
# Zero-network install from a staged release bundle (wheelhouse + 542-unit Ascend corpus)
sh install.sh --airgap --bundle-dir ./mindie-bundle --host auto

# Or install via pip and run the zero-side-effect health check
pip install mindie-agent && mindie install --host auto
mindie doctor
```

> Both `mindie-agent` and its short alias `mindie` invoke the same `< 25 ms` lazy CLI router. For corporate proxies and custom root CAs, see the **[Enterprise Network & Air-Gap Guide](./docs/install/enterprise-network.en.md)**.

### Ready-to-Run Example: Autonomous 8-Card Qwen4 Optimization (`mindie-swarm`)

If you'd rather not tune serving flags and kernels by hand, let your agent lead the whole optimization campaign—spinning up the container, establishing a strong baseline, profiling on live silicon, dispatching parallel framework and kernel/fusion subagents, and handing back verified numbers with reproducible patches. Invoke [`mindie-swarm`](skills/mindie-swarm/SKILL.md) explicitly with a prompt like this **Qwen4 on 8× Ascend A5** example (swap in your own host and paths):

```text
/mindie-swarm Optimize Qwen4 on 8 Ascend A5 cards on a5-dev, pushing as close to the 8-card theoretical ceiling as possible:
- Model weights: /data/models/Qwen4-35B-A3B-w4a8c8-mxfp
- Preinstalled image & version (optional—omit to auto-detect; local images are reused directly without a cold docker pull):
  quay.io/ascend/vllm-ascend:nightly-main-a5
- Workload: 128k input, 1k output, 95% prefix-cache hit rate, GSM8K-based evaluation set
- SLO constraints: TPOT p50 <= 30 ms (p90 unconstrained), no noticeable accuracy regression, no repetition or garbled output
- Isolated workspace: /data/work/qwen4_opt on a5-dev
- Parallel subagents allowed; deliver full before/after numbers, ceiling analysis, and reproducible patches.
```

**Three quick tips when adapting this to your setup:**
- **Host trigger syntax**: use `/mindie-swarm` on Claude Code / Antigravity / Kimi / OpenCode, `$mindie-swarm` on Codex, and `/skill mindie-swarm` on ZCode.
- **Share existing setup to save time**: register your server alias first with `mindie remote auth setup` (replacing `a5-dev`); if you already have a pre-pulled image, exact commit, launch script, or profiling directory, paste them into the prompt so the agent reuses them instead of rebuilding from scratch.
- **Works from zero setup too**: even with only weights, host, workload, and SLO, `mindie-swarm` builds a strong starting baseline from official recipes and CPU causal modeling, then filters every change through a strict funnel (`unit/kernel gate → fast SLO-boundary probe → full-cluster sign-off`). See [handing optimization tasks between hosts](docs/cli-and-mcp.en.md#handing-optimization-tasks-between-hosts) for verification details.

---

<a id="showcase"></a>

## 🔥 What Happens When You Ask Your Agent?

Once installed, drop real Ascend infrastructure tasks straight into your chat:

### Scenario 1: Solve Optimal Serving Topology on CPU Before Burning a Single NPU Hour

```text
We plan to serve Qwen3 / DeepSeek on 32 Ascend 910C (A3) cards with a TPOT SLA <= 20 ms. Compare colocated vs. Prefill-Decode disaggregated deployment, check HBM headroom, and generate a ready-to-launch vLLM-Ascend config.
```

- **Under the hood**: Without leasing a single NPU, your agent runs `mindie check checkpoint` (reading only 8-byte `safetensors` headers to size hundred-GB weights in milliseconds) together with `mindie sim ceiling` across the **Five-Layer Causal Modeling Pipeline**—computing multi-SKU colocated vs. PD-disaggregated Pareto frontiers, a 4D Cube/Vector/Memory/Link efficiency breakdown, and a `< 8 KB` `agent_brief.json`, paired with `mindie sim sweep --override-grid` and `compare` (and optional bilingual `*_en.xlsx`/`*_zh.xlsx`, zero-CDN `.html`, and 2-Tier `trace_view.json` deliverables).

### Scenario 2: Patch, Lease Idle NPUs, and Validate Custom Kernels in One Sentence

```text
Sync my new fused operator and unit tests into the vllm-dev container on our default Ascend dev server, acquire 2 idle NPUs without disturbing teammates, and run the full pytest accuracy suite in the background.
```

- **Under the hood**: Your agent checks chip-specific constraints via `kb_query` + `kb_explain`, applies patches atomically through native-dialect `remote_*` MCP tools, and acquires a fenced hardware lease via `mindie lease run` on the **Daemonless Device Lease Queue (`HostQueue`)**—preventing HBM or port collisions across concurrent agents.

### Scenario 3: Pinpoint Bottlenecks in Multi-GB `msprof` Captures Without Downloading Raw Files

```text
Analyze the new decode msprof capture under /workspace/prof_out on our remote container, find the top operator bottlenecks and communication bubbles, verify the CANN 9.3 op ABI, and generate a cold-L2 standalone reproducer.
```

- **Under the hood**: `mindie profiler analyze` performs **Remote In-Place Streaming Analysis** directly on the remote host and returns a compact JSON summary; `mindie profiler inspect-op-abi` inspects the 181-entry operator ABI catalog without CANN headers, and `mindie profiler repro-op --from-trace` emits a standalone benchmark script with hardware-aware L2 cache flushing.

### Scenario 4: Triage `EI0006` Faults & NaN Divergence, Then Distill the Fix into Team Memory

```text
Our multi-node job hit EI0006 timeouts and NaNs after layer 18. Triage the remote plog to separate the root-cause rank from cascading timeouts, localize the divergent layer, and distill the verified fix into our local knowledge base.
```

- **Under the hood**: `mindie dbg decode-code` and streaming `mindie dbg triage` isolate the primary fault with zero NPU context initialization, while `mindie dbg compare-traces` pinpoints the first divergent layer via **Zero-Pickle Debug Capsules (`Safe Capsule v2`)**. Once verified, `mindie kb distill` sanitizes and stores the lesson as a reusable graded knowledge unit.

---

<a id="capabilities"></a>

## ✨ Capability Matrix (MCP & CLI)

MindIE-Agent keeps its always-on prompt footprint ultra-lean (**11 Zero-Binding MCP tools**, `~5 KiB` total `tools/list`), while exposing heavy modeling, cluster coordination, and multi-stage campaigns through on-demand `mindie <subcommand> --json` CLI engines:

| Domain | Surface (MCP Tools / CLI) | What It Delivers |
| --- | --- | --- |
| **🧠 Graded Ascend Knowledge** | MCP: `kb_query`, `kb_explain`<br>CLI: `mindie kb` | Sub-millisecond condition-aware retrieval over **542 Four-Tier Graded Knowledge Units** and **117 empirical evidence files**, session `known_refs` deduplication, token budgets, `kb distill`, and offline `kb sync` |
| **⚡ Remote NPU Engineering** | MCP: 9 host-dialect `remote_*` tools<br>CLI: `mindie remote` | Atomic SSH/container file read/write/edit/patch sandbox, glob/grep, streaming `remote artifact` transfer (blocking Zip-Slip, symlinks, and Win11 NTFS junctions), background jobs, and `< 0.2 ms` pre-SSH command guard |
| **🎯 Daemonless Cluster & Leases** | CLI: `mindie host`, `probe`, `container`, `lease` | Shared `~/.mindie/machines.json` inventory, A2 / A3 dual-Die / A5 topology probing & `cann:<version>` image detection, 1-RTT container reuse, and `HostQueue` leases with 3-tier health admission (`OK > Warning > Alarm`) |
| **📐 Causal Performance Simulator** | CLI: `mindie sim`<br>Opt-in MCP: `mindie_workflow` (`workflow: "sim"`) | Pure-CPU **Five-Layer Causal Modeling Pipeline** (56 built-in catalog models + 5 workload profiles), colocated/PD SLA solvers, bilingual `.xlsx`/offline `.html`/2-Tier `trace_view.json` atomic exports, `--stdout-only` zero-spill, and pre-flight ETA admission + `<= 2 s` zero-orphan pool |
| **🔬 In-Place Streaming Profiler & ABI** | CLI: `mindie profiler` (`prof`) | Controlled `msprof` capture, remote in-place SQLite/trace streaming analysis (strictly read-only `sql` guard, full 56-model `export-sim-case`, macOS `/var` symlink safe-anchoring, UTF-8 BOM/CRLF tolerance), header-free `181`-op ABI lookup, and cold-L2 reproducers |
| **🪲 Zero-Context Debug & Preflight** | CLI: `mindie dbg` (`debug`), `mindie check` | Zero-`torch` CANN/RTS error decoder (`decode-code`), streaming `plog` root-cause `triage`, `ACLGraph` capture guard, `Safe Capsule v2` precision localization, and 8-byte `safetensors` & HCCL preflight checks |
| **🔄 Resumable Calibration & Ledger** | CLI: `mindie workflow` (`wf`), `mindie exp`<br>Opt-in MCP: `mindie_workflow` | Crash-resumable SQLite WAL state machine reserved for long-running hardware stack calibration (`calibrate-stack`) with SHA-256 sealing; stateless multi-SKU/PD Pareto sizing lives on `mindie sim ceiling`, alongside the paired AB/BA `exp` ledger |
| **🛡️ Self-Diagnostics & Lifecycle** | CLI: `mindie doctor`, `diag`, `dfx`, `install`, `update`, `sharing` | Zero-write `doctor` readiness audit, write-time-redacted `4 × 1 MiB` fault ring, `<= 1 MiB` support bundles (`diag bundle`), live progress inspector (`dfx status`), and Dual-Slot Atomic Upgrade & Rollback |

---

<a id="architecture"></a>

## 🏗️ Architecture Overview

MindIE-Agent `v0.2.0` ships as a **single pure-Python package** (strictly two runtime dependencies: `PyYAML` and `packaging`) with **zero local daemons** and **zero control-plane `torch` imports**, routing workloads dynamically through **Four-Tier Adaptive Workload Offloading (`T0–T3`)**:

```mermaid
flowchart TB
  subgraph Hosts["🧑‍💻 9 Native AI Coding Hosts & Developer Shell"]
    H1["Claude Code · Codex CLI · Antigravity · Kimi CLI · ZCode"]
    H2["OpenCode · DSH · WorkBuddy · OMP · Developer Shell"]
  end

  subgraph Surface["🔌 Zero-Binding Unified Surfaces (Single Stable Entry Shim)"]
    MCP["Aggregated MCP Gateway (11 Resident Native-Dialect Tools + Opt-In workflow)"]
    CLI["Ultra-Thin Lazy CLI (mindie / mindie-agent · 24 Canonical Subcommands)"]
  end

  subgraph Core["⚙️ Single-Package Acyclic Core & Engines (Zero Daemon · Zero Control-Plane torch)"]
    KB["🧠 Four-Tier Graded Knowledge Engine (542 Units · Condition Match · Distill)"]
    Svc["🎯 Remote & Cluster Services (remote · coord HostQueue · check · debugger · diag)"]
    Eng["📐 Isolated Engines & Orchestration (mindie sim 5-Layer Causal Engine · profiler · exp · workflow)"]
  end

  subgraph Offload["🚀 Four-Tier Adaptive Workload Offloading (T0-T3)"]
    LocalCPU["💻 T0/T1 Local & Compiled CPU (Causal Sim · 8B Header Scan · Sub-ms KB Search)"]
    RemoteStream["🔍 T2 Remote In-Place Streaming (Read-Only Multi-GB msprof & plog Analysis)"]
    AscendCluster["🔥 T3 Remote Leased Ascend Fleet (Ascend 910B A2 · 910C A3 · 950DT A5 Execution)"]
  end

  H1 & H2 --> MCP & CLI
  MCP --> KB & Svc
  CLI --> KB & Svc & Eng
  KB & Eng --> LocalCPU
  Svc & Eng --> RemoteStream
  Svc & Eng --> AscendCluster
```

<details>
<summary>🔍 <b>Production & Enterprise Engineering Guarantees (Click to expand)</b></summary>

1. **Featherweight Footprint & Instant Cold Start**: Pure-Python `py3-none-any` wheel with only `PyYAML` and `packaging` at runtime; `mindie --version` and `--help` start in `< 25 ms`.
2. **Dual-Slot Atomic Upgrade & Stable Entry Shim**: Host configs point permanently to `$MINDIE_DATA_HOME/current/mindie_shim.py`. Upgrades validate candidate slots before atomic pointer cutover, `.inuse` locks protect live sessions, and `mindie update rollback` restores the previous slot instantly.
3. **Tri-State Outcome & Receipt Honesty**: Every operation distinguishes `succeeded`, `failed`, and `unknown` external side effects (exit `11`)—never masking errors and never blindly replaying uncertain remote mutations.
4. **Local-First Privacy & Fail-Closed Dual-Layer Redaction**: Defaults to `local-only`; local diagnostic rings apply write-time redaction before disk I/O, `--channel-url` scrubs embedded credentials/tokens on persist and readback, and any opt-in outbound export must pass both built-in redaction and `gitleaks >= 8.30.1`.
5. **Cross-Platform & Host Compute Safety**: First-class support across macOS, Linux, WSL2 (proactively blocking unsafe DrvFS `/mnt/c` SQLite mounts), and native Windows 11 PowerShell (signed Python, UTF-8 BOM tolerance, windowless jobs, and NTFS transient retries). Heavy local sweeps enforce Pre-Flight ETA admission (`rc=3` offload advice), `BoundedMapPool` v2 (`<= 2 s` cross-OS zero-orphan child cleanup via macOS `kqueue` / Win32 Job / Linux `PR_SET_PDEATHSIG` + `pidfd`, `<= 16 GiB`/swap worker caps), and `stderr`-only `mindie-sim-heartbeat/1` progress frames (`0` stdout contamination).

</details>

---

<a id="verification"></a>

## 📊 Live Ascend Silicon Verification & Scope Disclosure (`v0.2.0`)

MindIE-Agent `v0.2.0` freezes its causal simulation and reconciliation baseline against live Ascend **A2 / A3 / A5** hardware corpora (full tables in **[`v0.2.0` Release Notes](./docs/releases/v0.2.0.en.md)** and **[Quality & Verification](./docs/verification.en.md)**):

| Verification Dimension | Locked Real-Silicon Result |
| --- | --- |
| **Standalone Microbenchmarks & `L*` Lower Bounds** | `1,159 / 1,224` evaluated with **`0 / 1,159`** `L* > Obs` AND **`0 / 1,159`** `L* > dur` (`0.000 us` drift); Band A Med **`10.01%`** / P90 **`33.14%`**, Band B Med **`10.76%`** / P90 **`51.71%`**, Band C Med **`8.51%`** / P90 **`43.17%`**. |
| **End-to-End Silicon Accuracy & Topology Ranking** | **`91.6%` (`806 / 880`)** modeled corpus coverage, **`98.7%` (`77 / 78`)** prefill scaling; A5 dedicated `c=1` prefill: `qwen3-32b` **`12.86%`**, `qwen3-8b` **`14.60%`**, `qwen3.6-27b` **`16.73%`** MedAPE; A5 8-die full-model decode (`n=161`): **`20.97%` MedAPE** with Kendall rank **`τ_b = 0.867`** (`>= 0.80`); headline captures: `qwen3-32b` W8A8 **`1.5%`**, `kimi-k2.5` 16L **`2.0%`**, `deepseek-v3.2` 16L FP8 **`9.8%`**; **`9 / 9` (`100%`)** preserve `EAGER > PIECEWISE > FULL_DECODE_ONLY` (`deepseek-v3.2 b=1` `FULL_DECODE_ONLY`: **`1.3%` APE**). |
| **Four-Layer Reconciliation & Collectives** | **`0 / 12`** waterfall conservation breaches across full-model holdouts; **`74 / 74` (`100%`)** matched real-A5 8-rank collectives (`allgather` wire-bytes ratio `tp8 = 1.00042`, `dp2_tp4 = 1.00021`); **`0 / 9,067`** `L*` mismatches across A3 full-model reconciliation bundles. |

> **Transparent Scope & `v0.2.1` Roadmap Disclosure**: `tests/sim/reconciliation/fixtures/r3_blind_holdout_manifest.json` remains intentionally unsealed in `v0.2.0` (`non_release_fixture: true`, failing closed under `--require-sealed-r3`). Two physical companion assets—Ascend 910C (A3) `26.2.rc1` paired `communication.json`/`trace_view.json` companions and Ascend 950DT (A5) 8-rank paired balanced/2×-skew EPLB traces—along with EAGER/PIECEWISE Python host-dispatch timing are scheduled for `v0.2.1`.

---

<a id="hosts"></a>

## 🔌 9 Native AI Coding Host Integrations

A single shared runtime adapts tool names, schemas, and lifecycle conventions across **9 AI coding clients** via pure-function dialect adapters—working on the very first call with zero pre-call hooks, zero activation commands, and zero intrusion on non-Ascend workspaces:

| Coding Host | ID (`--host`) | Dialect Family | Integration Highlights |
| --- | :---: | :---: | --- |
| **OpenAI Codex CLI** | `codex` | `codex` | Native `openai.yaml` manifest, enterprise proxy/CA env passthrough, and 3 s `Interrupt` cancellation |
| **Claude Code** | `cc` | `claude_wb` | Native `.claude-plugin` manifest, zero-hook silent `SKILL.md`, and `remote_Read`/`remote_Bash` naming |
| **Google Antigravity** | `agy` | `agy` | Auto-detects macOS `/Applications/Antigravity.app` & CLI with native `remote_read_file`/`remote_run_command` |
| **Kimi CLI** | `kimi` | `kimi` | Static absolute-path `mcp.json` and Skills registration (`kimi_mcp_json_and_skills`) without mutating `installed.json` |
| **OpenCode** | `oc` | `canonical` | Native ESM plugin powered by zero-dependency `@mindie-agent/host-js` with `mtimeMs` caching |
| **DeepSeek Harness (DSH)** | `dsh` | `canonical` | Cordis YAML array patch and environment-prefix isolation with silent default-on tools |
| **Tencent WorkBuddy** | `wb` | `claude_wb` | Multi-account transactional backup/rollback and macOS `/Applications/WorkBuddy.app` & Windows detection |
| **OMP** | `omp` | `canonical` | Native `./index.ts` extension via `omp plugin link` passing cross-platform safety & timeout gates |
| **ZCode** | `zcode` | `claude_wb` | Atomic `~/.zcode/cli/config.json` (`mcp.servers`) & `~/.zcode/skills/` registration; detects CLI & macOS `/Applications/ZCode.app` |

Dive deeper in **[AI Coding Agent Integration Architecture](./docs/architecture/agent-integration.en.md)** and **[Installation, Atomic Updates & 9-Host Setup](./docs/install-and-update.en.md)**.

---

<a id="docs"></a>

## 📚 Documentation Map

Every guide is maintained in **Simplified Chinese (`.md`, default)** and **English (`.en.md`)**. Start with the **[Documentation Portal & Role-Based Reading Paths](./docs/README.en.md)** ([简体中文](./docs/README.md)):

| Topic | English | 简体中文 | Audience & Scope |
| --- | --- | --- | --- |
| **Documentation Portal** | [Docs Portal](./docs/README.en.md) | [文档中心首页](./docs/README.md) | Curated reading paths for Agent Users, Ascend Developers, Performance Engineers & Contributors |
| **Install, Updates & 9 Hosts** | [Install & Host Setup](./docs/install-and-update.en.md) | [安装与客户端集成](./docs/install-and-update.md) | One-step bootstrap, Dual-Slot Atomic Upgrade/Rollback, runtime layout & 9-host setup |
| **Enterprise Network & Air-Gap** | [Enterprise & Air-Gap](./docs/install/enterprise-network.en.md) | [企业网络与离线指南](./docs/install/enterprise-network.md) | Corporate HTTP(S) proxies, custom PEM root CAs, internal mirrors & offline bundles |
| **CLI & MCP Reference** | [CLI & MCP Reference](./docs/cli-and-mcp.en.md) | [CLI 与 MCP 手册](./docs/cli-and-mcp.md) | Natural-language prompt recipes, 11 MCP tools, 24 CLI subcommands & exit codes |
| **System Architecture** | [System Architecture](./docs/architecture.en.md) | [系统架构说明](./docs/architecture.md) | Single-Package Acyclic Architecture, core contracts, remote/cluster control plane & lifecycle |
| **Agent Integration Architecture** | [Agent Integration](./docs/architecture/agent-integration.en.md) | [Agent 集成架构](./docs/architecture/agent-integration.md) | Zero-Binding MCP invocation, silent progressive disclosure, token budgets & native escape routes |
| **Causal Simulator Architecture** | [MindIE-Sim Architecture](./docs/architecture/mindie-sim.en.md) | [MindIE-Sim 架构](./docs/architecture/mindie-sim.md) | Five-Layer Causal Modeling Pipeline, hardware primitives, C11 engine, calibration & SLA solvers |
| **Ascend Knowledge Corpus** | [Knowledge Corpus](./corpora/README.en.md) | [知识语料库说明](./corpora/README.md) | 9 Ascend engineering domains, 542 Four-Tier Graded Knowledge Units & contribution workflow |
| **Privacy & Security** | [Privacy & Security](./docs/privacy-and-security.en.md) | [隐私与安全白皮书](./docs/privacy-and-security.md) | 5 consent tiers, write-time & dual-layer redaction, pre-SSH guard & `Safe Capsule v2` |
| **Official Glossary** | [Glossary & Concepts](./docs/glossary.en.md) | [中英术语与概念参考](./docs/glossary.md) | Bilingual definitions of platform architecture, knowledge tiers, offloading & Ascend terms |
| **Quality & Verification** | [Quality & Verification](./docs/verification.en.md) | [质量与验证方法论](./docs/verification.md) | Four-tier automated testing, cross-OS host verification & live Ascend A2/A3/A5 validation |
| **Anti-Drift Doc Governance** | [Doc Governance](./docs/doc-governance.en.md) | [文档架构与防漂移规范](./docs/doc-governance.md) | Single-source-of-truth boundaries, code-to-doc PR triggers & automated CI gates |
| **Release Process & Notes** | [Release Process](./docs/release-process.en.md) · [`v0.2.0` Notes](./docs/releases/v0.2.0.en.md) | [开源发布流程](./docs/release-process.md) · [`v0.2.0` 发布说明](./docs/releases/v0.2.0.md) · [中文版本总览](./docs/zh/release_notes.md) | Semantic versioning, air-gap bundle builds, locked silicon verification & OSS release audits |

---

<a id="contributing"></a>

## 🤝 Contributing (Agent-Friendly by Design)

We welcome Issues and Pull Requests across Ascend domain knowledge, causal performance modeling, profiling/debugging primitives, and coding-host integrations! MindIE-Agent enforces **same-PR code and bilingual doc synchronization**—whether you write changes by hand or delegate them to your AI coding agent:

```text
I'd like to contribute to MindIE-Agent: <describe your feature, bugfix, or Ascend engineering knowledge in one sentence>.
Please read AGENTS.md, CONTRIBUTING.en.md, and docs/doc-governance.en.md first, respect the acyclic package boundaries and official glossary, implement tests and bilingual doc updates together, and run the local static CI gates before handoff.
```

See **[Contributing Guide (`CONTRIBUTING.en.md`)](./CONTRIBUTING.en.md)** ([简体中文](./CONTRIBUTING.md) · [Community ZH Guide](./docs/zh/contributing/contributing.md)) and **[AI-Agent Charter (`AGENTS.md`)](./AGENTS.md)** for full details.

---

<a id="license"></a>

## 📄 License & Compliance

MindIE-Agent source code is open-sourced under the **[Mulan Permissive Software License, Version 2 (MulanPSL-2.0)](./LICENSE)** and documentation under CC-BY 4.0. See **[License Notice (ZH)](./docs/zh/legal/license_notice.md)**, **[Security Policy (ZH)](./docs/zh/legal/SECURITY.md)**, **[Disclaimer (ZH)](./docs/zh/legal/disclaimer.md)**, and **[`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md)**.
