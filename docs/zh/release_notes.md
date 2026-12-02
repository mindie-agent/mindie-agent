# 版本说明

本文档概述 **MindIE-Agent** 的核心能力、支持矩阵与版本演进路线。

- **项目首页**：[README](../../README.md)
- **架构与接口**：[系统架构与包边界](../architecture.md) ｜ [CLI、MCP 与知识库参考](../cli-and-mcp.md)
- **安装与运维**：[安装、原子升级与多宿主集成](../install-and-update.md) ｜ [企业网络与离线部署](../install/enterprise-network.md)
- **安全与合规**：[隐私与安全架构](../privacy-and-security.md) ｜ [许可证声明](./legal/license_notice.md) ｜ [安全声明](./legal/SECURITY.md) ｜ [免责声明](./legal/disclaimer.md)

---

## 核心能力概览

MindIE-Agent 是面向 **华为昇腾（Ascend）NPU** 研发、性能调优与集群运维的单包、无守护进程 AI 工程平台（`Python >= 3.11`，基于 `MulanPSL-2.0` 许可证开源），为 AI 编程助手与昇腾工程师提供统一的 CLI 与 Model Context Protocol（MCP）能力入口。

### 1. 轻量单包架构与多宿主原生集成

- **零本地守护进程、零控制面 `torch` 依赖**：纯 Python 单包分发，核心运行时仅依赖 `PyYAML` 与 `packaging`，无需后台常驻服务或系统级定时任务，不污染用户业务环境。
- **8 大 AI 编程宿主原生接入**：通过单一 `stdio` MCP 服务（`mindie-agent mcp serve`）对外提供 11 个常驻零前置绑定 MCP 工具与可选工作流入口，自动适配 Codex CLI、Claude Code、Antigravity、Kimi CLI、OpenCode、DSH、WorkBuddy 与 OMP 宿主协议。
- **隔离安装与原子升级**：通过隔离虚拟环境槽位与稳定入口垫片支持在线安装、离线/内网（Air-Gap）部署、原子升级、快速回滚与干净卸载。

### 2. 昇腾全链路工程工具集

| 能力域 | 核心入口 | 关键特性 |
| --- | --- | --- |
| **远端 NPU 运维** | `mindie remote` 与远端 MCP 工具 | 原子化远程文件读写/编辑/补丁、目录与内容检索、流式产物拉取/推送、句柄化后台任务管理，以及发送前高危命令安全防护。 |
| **集群探测与租约协调** | `mindie host` / `probe` / `container` / `lease` | 统一主机清单管理、昇腾硬件拓扑探测、容器创建与复用，以及无守护进程的 `HostQueue` 显存/编译/多卡租约协调。 |
| **性能剖析与算子 ABI** | `mindie profiler`（`prof`） | 受控 `msprof` 采集、原地 SQLite 解析与分析、跨 CANN 版本的算子 ABI 注册表查询、基于 trace 的算子复现，以及统一 `AbiInvocationSpec` 调用契约。 |
| **故障排障与精度调试** | `mindie dbg`（`debug`）、`mindie check` | 零 `torch` 依赖的 CANN/RTS 错误码解码、流式日志归因分析、ACLGraph 捕获/回放守卫、精度比对与内存观察点、安全胶囊封装及模型权重与通信环境预检。 |
| **分级工程知识库** | `mindie kb` 与 `kb_query` / `kb_explain` | 内置 L1–L4 分级昇腾工程知识语料，支持本地快速检索、预算与引用去重、离线知识同步、经验蒸馏及外发前双层脱敏门禁。 |
| **因果性能建模与仿真** | `mindie sim` | 纯 CPU、零设备上下文的昇腾性能建模、硬件与模型目录管理、SLA 与 PD 分离部署求解、效率分解及候选配置筛选。 |
| **可恢复工作流与诊断** | `mindie workflow`（`wf`）、`mindie exp`、`mindie diag`、`mindie dfx` | 基于 SQLite 的断点续跑工程编排、对照实验台账、写入即脱敏的本地诊断日志环、离线支持包导出与只读健康巡检（`mindie doctor`）。 |

### 3. 本地优先的隐私与安全设计

- 默认初始化为 `local-only` 隐私策略，任何诊断上报或知识外发均需用户显式授权。
- 本地诊断日志写入前即执行脱敏，外发内容强制通过双层脱敏校验。
- 远端 SSH 执行前拦截未显式确认的破坏性系统或设备操作。

---

## 支持矩阵

### 芯片与运行环境

- **昇腾芯片代际**：Ascend 910B（A2）、Ascend 910C（A3 双 Die）、Ascend 950DT（A5）
- **操作系统与客户端平台**：macOS（Apple Silicon）、Linux / WSL2（Ubuntu）、Windows 11（PowerShell），以及远程昇腾计算节点
- **Python 版本**：`Python >= 3.11`

### 已支持 AI 编程宿主

Codex CLI、Claude Code、Antigravity、Kimi CLI、OpenCode、DSH、WorkBuddy、OMP。

---

## 版本演进与规划

### 当前版本（`v0.2.0` 预发布系列）

- 整合单包无环分层架构、22 个懒加载 CLI 子命令与 11 个常驻零前置绑定 MCP 工具。
- 完成 8 大 AI 编程宿主统一接入、隔离安装与原子槽位升级回滚体系。
- 提供远端 NPU 运维、集群探测与无守护进程租约、性能剖析与算子 ABI、故障诊断与精度调试、分级知识语料、纯 CPU 性能仿真及可恢复工作流能力。
- 详细英文技术变更记录可参阅 [v0.2.0-rc1 技术发布说明](../release-notes-v0.2.0-rc1.md)。

### 后续演进方向

- **持续扩展昇腾硬件与 CANN 生态适配**：跟进新版本 CANN、推理框架与主流大模型算子 ABI 契约及知识语料沉淀。
- **深化剖析与仿真闭环**：进一步增强实机剖析数据与因果性能建模之间的自动校准、瓶颈定位与部署寻优体验。
- **完善社区文档与 Skills 生态**：持续丰富中文文档、常见场景最佳实践以及可扩展的社区领域 Skills。
