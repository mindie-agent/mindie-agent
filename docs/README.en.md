# MindIE-Agent Documentation Portal

[简体中文](./README.md) · **English** · [Back to Project Home](../README.en.md)

Welcome to the official **MindIE-Agent** documentation portal. MindIE-Agent is the **Agent-Native AI Infrastructure Platform for Huawei Ascend**—uniting **542 Four-Tier Graded Knowledge Units**, **one-sentence remote NPU operations**, and **first-principles causal performance intelligence** across 9 native AI coding hosts and a fast, zero-daemon CLI.

Every core guide is maintained in **Simplified Chinese (`.md`, default)** and **English (`.en.md`)**. Pick the reading path that matches your role:

---

## 🧭 Role-Based Reading Paths

```mermaid
flowchart LR
  Start["👋 Pick Your Role"] --> R1["🤖 AI Agent User"]
  Start --> R2["⚡ Ascend Systems & Kernel Dev"]
  Start --> R3["📐 Performance & Sim Engineer"]
  Start --> R4["🛠️ Open-Source Contributor"]

  R1 --> D1["Install & Host Setup -> CLI & MCP Prompt Recipes"]
  R2 --> D2["CLI & MCP Reference -> Ascend Corpus -> Enterprise & Security"]
  R3 --> D3["MindIE-Sim Architecture -> Profiling & Experiment Ledger"]
  R4 --> D4["Contributing Guide -> System Architecture -> Doc Governance"]
```

| Role | What You Want to Accomplish | Recommended 15-Minute Path |
| --- | --- | --- |
| **🤖 AI Agent User**<br>*(Claude Code / Codex / Antigravity / Kimi / OpenCode / DSH / WorkBuddy / OMP / ZCode)* | Wire MindIE-Agent into my daily AI coding client in one command, ask Ascend questions in plain language, and keep non-Ascend projects untouched | 1. [30-Second Quickstart](../README.en.md#quickstart)<br>2. [Installation, Updates & 9-Host Setup](./install-and-update.en.md)<br>3. [CLI & MCP Reference (Agent Recipes)](./cli-and-mcp.en.md)<br>4. [AI Coding Agent Integration Architecture](./architecture/agent-integration.en.md) |
| **⚡ Ascend Systems & Kernel Developer**<br>*(`vLLM-Ascend` / `xLLM` / `MindIE-SD` / `AscendC` / `Triton`)* | Patch and test inside remote Ascend containers without HBM collisions, triage CANN `plog` errors and NaN divergence, and reuse verified engineering fixes | 1. [CLI & MCP Reference](./cli-and-mcp.en.md)<br>2. [Ascend Graded Knowledge Corpus](../corpora/README.en.md)<br>3. [Enterprise Network & Air-Gap Guide](./install/enterprise-network.en.md)<br>4. [Privacy & Security Architecture](./privacy-and-security.en.md) |
| **📐 Performance & Simulation Engineer**<br>*(Cluster Sizing / SLA Solving / `msprof` Profiling / Kernel Tuning)* | Predict throughput, latency SLAs, and colocated vs. PD-disaggregated topologies on pure CPU before leasing NPUs; analyze multi-GB `msprof` traces in place | 1. [MindIE-Sim Causal Simulator Architecture](./architecture/mindie-sim.en.md)<br>2. [CLI & MCP Reference (`sim` / `profiler` / `workflow` / `exp`)](./cli-and-mcp.en.md)<br>3. [Official Glossary & Concepts](./glossary.en.md) |
| **🛠️ Open-Source Contributor & Maintainer**<br>*(Domain Knowledge / Simulator Models / Core Subsystems)* | Understand acyclic package boundaries, keep code and bilingual living docs in sync within every PR, and pass all automated CI gates | 1. [Contributing Guide](../CONTRIBUTING.en.md) & [`AGENTS.md`](../AGENTS.md)<br>2. [System Architecture](./architecture.en.md)<br>3. [Anti-Drift Documentation Governance](./doc-governance.en.md)<br>4. [Quality & Verification](./verification.en.md) · [Release Process](./release-process.en.md) |

---

## 🚀 User & Operations Guides

Hands-on guides and reference manuals for installation, corporate networks, daily CLI/MCP workflows, and data privacy:

| Guide (English) | 简体中文 | Scope & Highlights |
| --- | --- | --- |
| **[Installation, Atomic Updates & 9-Host Setup](./install-and-update.en.md)** | [安装、原子升级与 9 大客户端集成](./install-and-update.md) | One-step isolated bootstrap (`install.sh` / `install.ps1` / `scripts/install.py`), Stable Entry Shim (`current/mindie_shim.py`), Dual-Slot Atomic Upgrade & Rollback, and 9-host setup |
| **[Enterprise Network & Air-Gap Deployment](./install/enterprise-network.en.md)** | [企业网络、自定义根证书与离线部署](./install/enterprise-network.md) | Corporate HTTP(S) proxies, custom PEM root CA bundles, internal artifact mirrors, and zero-network air-gapped bundle deployment |
| **[CLI & MCP Reference](./cli-and-mcp.en.md)** | [CLI 与 MCP 完整参考手册](./cli-and-mcp.md) | Natural-language agent prompt recipes, 11 Zero-Binding MCP tools across 5 host dialects, 22 lazy CLI subcommands, JSON envelopes, and exit codes |
| **[Ascend Graded Knowledge Corpus](../corpora/README.en.md)** | [昇腾分级工程知识语料库](../corpora/README.md) | Structure, retrieval model, local distillation, and contribution workflow across 9 Ascend domains, 542 Four-Tier Graded Knowledge Units, and 117 evidence files |
| **[Privacy & Security Architecture](./privacy-and-security.en.md)** | [隐私模式与安全架构](./privacy-and-security.md) | Five consent tiers (`local-only` default), write-time diagnostic ring sanitization, fail-closed dual-layer outbound redaction, pre-SSH guard, and `Safe Capsule v2` |

---

## 🏗️ Architecture & Core Engines

Deep dives into the single-package acyclic runtime, AI-agent integration design, and causal performance simulation engine:

| Specification (English) | 简体中文 | Scope & Highlights |
| --- | --- | --- |
| **[System Architecture](./architecture.en.md)** | [系统总体架构说明](./architecture.md) | Single-Package Acyclic Architecture, stdlib-only contracts, remote operations, Daemonless Device Lease Queue (`HostQueue`), Four-Tier Adaptive Workload Offloading (`T0–T3`), and storage lifecycle |
| **[AI Coding Agent Integration Architecture](./architecture/agent-integration.en.md)** | [AI 编程助手原生集成架构](./architecture/agent-integration.md) | AI-Agent-as-a-User architecture: 9-host dialect adaptation, Silent Default-On Progressive Disclosure, token-budgeted responses, non-Ascend workspace isolation, native escape routes, and Receipt Honesty |
| **[MindIE-Sim Causal Simulator Architecture](./architecture/mindie-sim.en.md)** | [MindIE-Sim 因果性能仿真架构](./architecture/mindie-sim.md) | Five-Layer Causal Modeling Pipeline, hardware primitives, operator catalog, C11 acceleration kernel, profiling reconciliation, SLA/PD solvers, and export pipeline |
| **[Official Glossary & Concepts](./glossary.en.md)** | [官方中英术语与核心概念参考](./glossary.md) | Canonical bilingual definitions of Ascend hardware/software concepts and MindIE-Agent architectural terminology |

---

## 🛡️ Governance, Verification & Releases

Engineering standards that keep code, multi-platform host integrations, and bilingual living documentation reliable over time:

| Document (English) | 简体中文 | Scope & Highlights |
| --- | --- | --- |
| **[Contributing Guide](../CONTRIBUTING.en.md)** | [开源参与贡献指南](../CONTRIBUTING.md) · [中文社区贡献指南](./zh/contributing/contributing.md) | Issue/PR workflow, acyclic boundary rules, same-PR bilingual doc sync checklist, terminology rules, and fast local gate commands |
| **[Anti-Drift Documentation Governance](./doc-governance.en.md)** | [文档架构与防漂移治理规范](./doc-governance.md) | Document taxonomy, single-source-of-truth map, code-to-doc PR triggers, automated CI drift gates, and retirement/archive lifecycle |
| **[Quality & Verification Methodology](./verification.en.md)** | [多平台与实机端到端验证体系](./verification.md) | Four-tier test pyramid, cross-OS verification across macOS / Linux / WSL2 / Windows 11, and locked live Ascend A2/A3/A5 validation results |
| **[Open-Source Release Process](./release-process.en.md)** | [开源版本发布流程与门禁](./release-process.md) | Semantic versioning, wheel & dependency ceilings, air-gapped bundle packaging, consumer contract gates, and OSS release red-team checks |
| **[`v0.2.0` Release Notes](./releases/v0.2.0.en.md)** | [`v0.2.0` 版本发布说明](./releases/v0.2.0.md) · [中文版本总览](./zh/release_notes.md) | Finalized `v0.2.0` capabilities, locked Ascend real-silicon accuracy & topology ranking results, 9-host matrix, and upgrade commands |
| **[Licensing & Legal Notices (ZH)](./zh/legal/license_notice.md)** | [安全声明](./zh/legal/SECURITY.md) · [免责声明](./zh/legal/disclaimer.md) | MulanPSL-2.0 source license, CC-BY 4.0 docs license, security disclosure policy, and disclaimer |
| **[AI-Agent Charter (`AGENTS.md`)](../AGENTS.md)** | [AI 代理与贡献者研发宪章（`AGENTS.md`）](../AGENTS.md) | Compact `<= 40`-line operating charter for coding agents working inside this repository |

---

## 💡 Tips for AI Agents Reading These Docs

If you are an AI coding agent assisting a user with MindIE-Agent—or contributing directly to this repository—follow these shortcuts for maximum accuracy and minimal context cost:

1. **Inspect CLI flags via `--schema` instead of guessing**: Every subcommand supports zero-write `mindie <subcommand> --schema`, emitting an exact machine-readable `mindie-cli-schema/1` JSON specification.
2. **Use `kb_query` + `kb_explain` for Ascend domain questions**: For `vLLM-Ascend`, `xLLM`, `MindIE-SD`, `AscendC`, or `HCCL` engineering tasks, run `kb_query(navigation_only=true)` first, then fetch exact unit bodies via `kb_explain`.
3. **Check invariants before editing code or docs**: Read [`../AGENTS.md`](../AGENTS.md) and [`./architecture.en.md`](./architecture.en.md) before modifying `mindie_agent/`, and align with [`./glossary.en.md`](./glossary.en.md) and [`./doc-governance.en.md`](./doc-governance.en.md) so every `.md` / `.en.md` pair preserves 1:1 `##` H2 section parity.
