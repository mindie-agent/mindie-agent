# MindIE-Agent 文档中心

**简体中文** · [English](./README.en.md) · [返回项目首页](../README.md)

欢迎来到 **MindIE-Agent** 官方文档中心。MindIE-Agent 是面向华为昇腾 NPU 的 **Agent 原生 AI 基础设施工程平台**——将 **542 个昇腾四级工程知识单元**、**一句话远端集群协同研发**与**第一性原理因果性能推演**统一融入 9 款主流 AI 编程客户端与轻量命令行工具。

全站核心文档均维护**默认简体中文（`.md`）**与**英文（`.en.md`）**双语版本。请根据你的角色选择最适合的起步路线：

---

## 🧭 按角色选择阅读路径

```mermaid
flowchart LR
  Start["👋 选择你的角色"] --> R1["🤖 AI 编程助手用户"]
  Start --> R2["⚡ 昇腾算子与推理开发者"]
  Start --> R3["📐 性能调优与容量规划工程师"]
  Start --> R4["🛠️ 开源贡献者与维护者"]

  R1 --> D1["安装与客户端集成 -> CLI 与 MCP 自然语言配方"]
  R2 --> D2["CLI 与 MCP 手册 -> 昇腾知识语料库 -> 企业内网与隐私安全"]
  R3 --> D3["MindIE-Sim 因果仿真架构 -> Profiling 与科学实验账本"]
  R4 --> D4["参与贡献指南 -> 系统架构 -> 防漂移文档治理与验证体系"]
```

| 你的角色 | 你最关心的问题 | 推荐阅读顺序（15 分钟跑通闭环） |
| --- | --- | --- |
| **🤖 AI 编程助手日常用户**<br>*(Claude Code / Codex / Antigravity / Kimi / OpenCode / DSH / WorkBuddy / OMP / ZCode)* | 怎么把 MindIE-Agent 一键接入我的 AI 客户端？日常直接怎么提问最高效？为什么不会拖慢非昇腾项目？ | 1. [首页 30 秒快速上手](../README.md#quickstart)<br>2. [安装、原子升级与 9 大客户端集成](./install-and-update.md)<br>3. [CLI 与 MCP 手册（自然语言配方）](./cli-and-mcp.md)<br>4. [AI 编程助手原生集成架构](./architecture/agent-integration.md) |
| **⚡ 昇腾算子与推理研发工程师**<br>*(`vLLM-Ascend` / `xLLM` / `MindIE-SD` / `AscendC` / `Triton`)* | 怎么免密直连远端容器、防抢卡跑单测、秒级分诊 CANN `plog` 报错与精度发散、沉淀排障经验？ | 1. [CLI 与 MCP 完整参考手册](./cli-and-mcp.md)<br>2. [昇腾四级工程知识语料库](../corpora/README.md)<br>3. [企业内网、代理与离线部署指南](./install/enterprise-network.md)<br>4. [隐私模式与安全白皮书](./privacy-and-security.md) |
| **📐 性能调优与容量规划工程师**<br>*(硬件选型 / SLA 配比 / `msprof` 剖析 / 算子调优)* | 怎么在占卡前用纯 CPU 推演 A2/A3/A5 上的混部与 PD 分离上限？GB 级 `msprof` 怎么原地流式分析并与仿真对账？ | 1. [MindIE-Sim 因果性能仿真架构](./architecture/mindie-sim.md)<br>2. [CLI 与 MCP 手册（`sim` / `profiler` / `workflow` / `exp`）](./cli-and-mcp.md)<br>3. [中英术语与核心概念参考](./glossary.md) |
| **🛠️ 开源贡献者与平台维护者**<br>*(新增知识单元 / 仿真算子 / 核心模块开发)* | 单包无环分层边界怎么划定？提交 PR 时怎么保证代码、测试与中英双语活文档零漂移？ | 1. [开源参与贡献指南](../CONTRIBUTING.md) 与 [`AGENTS.md`](../AGENTS.md)<br>2. [系统总体架构说明](./architecture.md)<br>3. [文档架构与防漂移治理规范](./doc-governance.md)<br>4. [多平台与实机验证体系](./verification.md) · [开源发布流程](./release-process.md) |

---

## 🚀 快速上手、部署与日常使用

面向日常使用者、集群管理员与企业内网环境的操作指南与命令速查手册：

| 文档（简体中文） | English | 核心内容摘要 |
| --- | --- | --- |
| **[安装、原子升级与 9 大客户端集成](./install-and-update.md)** | [Install, Updates & 9-Host Setup](./install-and-update.en.md) | `install.sh` / `install.ps1` / `scripts/install.py` 一键隔离安装、无代际稳定入口垫片（`current/mindie_shim.py`）、双槽位原子升级与秒级回滚，以及 9 款 AI 客户端挂载清单 |
| **[企业网络、自定义根证书与离线部署](./install/enterprise-network.md)** | [Enterprise Network & Air-Gap Guide](./install/enterprise-network.en.md) | 企业 HTTP(S) 代理、MITM 自定义 PEM 根证书、内网制品镜像与零外网访问（Air-Gap）离线发布包部署方案 |
| **[CLI 与 MCP 完整参考手册](./cli-and-mcp.md)** | [CLI & MCP Reference](./cli-and-mcp.en.md) | AI 自然语言提示词配方、11 个零前置绑定常驻 MCP 工具（5 套宿主方言映射）、22 个懒加载 CLI 子命令、JSON 输出契约与统一退出码 |
| **[昇腾分级工程知识语料库](../corpora/README.md)** | [Ascend Graded Knowledge Corpus](../corpora/README.en.md) | 9 大昇腾核心技术领域、542 个四级工程知识单元与 117 份实证记录的组织结构、检索机制、本地蒸馏与社区共建方式 |
| **[隐私模式与安全架构](./privacy-and-security.md)** | [Privacy & Security Architecture](./privacy-and-security.en.md) | 五档共享授权（默认 `local-only`）、本地故障环写时脱敏、外发双层失效关闭脱敏门禁、SSH 高危命令前置守卫与零反序列化安全调试胶囊（`Safe Capsule v2`） |

---

## 🏗️ 架构设计与核心机理

深入解析 MindIE-Agent 单包零守护架构、AI 助手交互协议与因果性能仿真引擎的设计原理：

| 文档（简体中文） | English | 核心内容摘要 |
| --- | --- | --- |
| **[系统总体架构说明](./architecture.md)** | [System Architecture](./architecture.en.md) | 单包无环分层架构、标准库纯契约层、远端执行与无守护设备租约队列（`HostQueue`）、四级算力自适应卸载（`T0–T3`）及存储生命周期 |
| **[AI 编程助手原生集成架构](./architecture/agent-integration.md)** | [AI Coding Agent Integration](./architecture/agent-integration.en.md) | “AI Agent 即一等用户”设计规格：9 宿主方言适配、静默按需挂载（零唤醒口令）、Token 预算控制、非昇腾项目零打扰隔离、原生逃生通道与三态回执诚实性 |
| **[MindIE-Sim 因果性能仿真架构](./architecture/mindie-sim.md)** | [MindIE-Sim Architecture](./architecture/mindie-sim.en.md) | 五层因果性能仿真管线、硬件原语目录、算子族建模、C11 编译加速内核、`msprof` 实测对账校准、SLA / PD 分离配比求解与多格式导出管线 |
| **[官方中英术语与核心概念参考](./glossary.md)** | [Official Glossary & Concepts](./glossary.en.md) | 昇腾硬件/软件栈术语与 MindIE-Agent 平台核心概念（四级工程知识单元、四级算力自适应卸载、双槽位原子升级等）的权威双语定义 |

---

## 🛡️ 开源治理、质量验证与版本发布

保障代码质量、跨平台兼容性与双语文档长期演进不漂移的工程规范：

| 文档（简体中文） | English | 核心内容摘要 |
| --- | --- | --- |
| **[开源参与贡献指南](../CONTRIBUTING.md)** · [中文社区贡献指南](./zh/contributing/contributing.md) | [Contributing Guide](../CONTRIBUTING.en.md) | Issue / PR 提交流程、分层边界自检、代码与双语文档同提交规范、统一术语检查表与本地静态门禁一键验证 |
| **[文档架构与防漂移治理规范](./doc-governance.md)** | [Anti-Drift Doc Governance](./doc-governance.en.md) | 文档分类与单一真值源（SSOT）映射、代码变更对应的文档联动触发器、自动化 CI 防漂移门禁及历史文档归档机制 |
| **[多平台与实机端到端验证体系](./verification.md)** | [Quality & Verification Methodology](./verification.en.md) | 四级自动化测试金字塔、macOS / Linux / WSL2 / Windows 11 跨平台客户端验证，以及昇腾 910B (A2) / 910C (A3) / 950DT (A5) 真机验证方法与锁定实测结果 |
| **[开源版本发布流程与门禁](./release-process.md)** | [Open-Source Release Process](./release-process.en.md) | 语义化版本规则、单包体积与双依赖红线、离线包构建、发布消费端契约门禁与开源合规扫描流程 |
| **[`v0.2.0` 版本发布说明](./releases/v0.2.0.md)** · [中文版本总览](./zh/release_notes.md) | [`v0.2.0` Release Notes](./releases/v0.2.0.en.md) | `v0.2.0` 正式发版能力清单、锁定昇腾真机精度与拓扑排序结果、多平台 8 客户端支持矩阵与升级校验命令 |
| **[开源合规与法律声明](./zh/legal/license_notice.md)** | [Security](./zh/legal/SECURITY.md) · [Disclaimer](./zh/legal/disclaimer.md) | MulanPSL-2.0 源码许可、CC-BY 4.0 文档许可、安全披露策略与免责声明 |
| **[AI 代理与贡献者研发宪章（`AGENTS.md`）](../AGENTS.md)** | [AI-Agent Charter (`AGENTS.md`)](../AGENTS.md) | 面向仓库内研发 AI 代理的精简硬约束清单（`<= 40` 行无环依赖、类型契约与必跑 CI 门禁） |

---

## 💡 给 AI 编程助手的文档检索建议

如果你是正在协助用户使用或开发 MindIE-Agent 的 AI 编程助手，遵循以下按需检索路径可以用最少的上下文开销拿到最准确的事实：

1. **查询命令行参数时优先调 `--schema` 而非盲猜**：任何子命令均支持零磁盘写入的 `mindie <subcommand> --schema`，瞬间返回机器可读的 `mindie-cli-schema/1` 参数定义。
2. **查昇腾技术细节时优先调 `kb_query` + `kb_explain`**：面对 `vLLM-Ascend`、`xLLM`、`MindIE-SD`、`AscendC` 或 `HCCL` 问题，先用 `kb_query(navigation_only=true)` 定位候选单元，再按 `refs` 精读。
3. **修改仓库源码或文档前先读契约**：改动 `mindie_agent/` 前先读 [`../AGENTS.md`](../AGENTS.md) 与 [`./architecture.md`](./architecture.md)；新增或更新文档前先对齐 [`./glossary.md`](./glossary.md) 与 [`./doc-governance.md`](./doc-governance.md)，确保中英文 `##` 二级标题数量严格一致。
