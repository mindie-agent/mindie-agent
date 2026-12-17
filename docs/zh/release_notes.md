# 版本说明

本文档概述 **MindIE-Agent `v0.2.0`** 的核心能力、支持矩阵、昇腾真机验证结果与后续演进路线。

- **项目首页**：[README](../../README.md) ｜ [完整 `v0.2.0` 发布说明](../releases/v0.2.0.md)
- **架构与接口**：[系统架构与包边界](../architecture.md) ｜ [MindIE-Sim 仿真架构](../architecture/mindie-sim.md) ｜ [CLI、MCP 与知识库参考](../cli-and-mcp.md)
- **安装与运维**：[安装、原子升级与多宿主集成](../install-and-update.md) ｜ [企业网络与离线部署](../install/enterprise-network.md)
- **安全与合规**：[隐私与安全架构](../privacy-and-security.md) ｜ [许可证声明](./legal/license_notice.md) ｜ [安全声明](./legal/SECURITY.md) ｜ [免责声明](./legal/disclaimer.md) ｜ [中文贡献指南](./contributing/contributing.md)

---

## 核心能力概览

MindIE-Agent 是面向 **华为昇腾（Ascend）NPU** 研发、性能调优与集群运维的单包、无守护进程 AI 工程平台（`Python >= 3.11`，基于 `MulanPSL-2.0` 许可证开源），为 AI 编程助手与昇腾工程师提供统一的 CLI 与 Model Context Protocol（MCP）能力入口。

### 1. 轻量单包架构与多宿主原生集成

- **零本地守护进程、零控制面 `torch` 依赖**：纯 Python 单包分发（压缩态 `<= 50 MiB`），核心运行时仅依赖 `PyYAML` 与 `packaging`，无需后台常驻服务或系统级定时任务，不污染用户业务环境。
- **9 大 AI 编程宿主原生接入**：通过单一 `stdio` MCP 服务（`mindie-agent mcp serve`）对外提供 11 个常驻零前置绑定 MCP 工具与可选工作流入口（`--surface workflow`，含 `mindie_workflow` 有界仿真与 SHA-256 校验 `read_artifact`），自动适配 Codex CLI、Claude Code、Antigravity、Kimi CLI、OpenCode、DSH、WorkBuddy、OMP 与 ZCode 宿主协议。
- **隔离安装与原子升级**：通过隔离虚拟环境槽位、`.inuse` 代际锁与稳定入口垫片支持在线安装、离线/内网（Air-Gap）部署、双槽位原子升级、一键回滚与干净卸载。

### 2. 昇腾全链路工程工具集

| 能力域 | 核心入口 | 关键特性 |
| --- | --- | --- |
| **远端 NPU 运维** | `mindie remote` 与远端 MCP 工具 | 原子化远程文件读写/编辑/补丁、目录与内容检索、流式产物拉取/推送（阻断 Zip-Slip、符号链接与 Win11 NTFS 联接点越界）、句柄化后台任务管理，以及 `< 0.2 ms` 发送前高危命令拦截守卫。 |
| **集群探测与租约协调** | `mindie host` / `probe` / `container` / `lease` | 统一 `machines.json` 主机清单、A2 / A3 双 Die / A5 硬件拓扑探测、容器 1-RTT 复用，以及实行三级健康准入（`OK > Warning > Alarm`）的无守护进程 `HostQueue` 显存/编译/多卡租约协调。 |
| **性能剖析与算子 ABI** | `mindie profiler`（`prof`） | 受控 `msprof` 采集、远端原地只读流式剖析（强制单条只读 `sql` 守卫）、全量 `56/56` 模型 `export-sim-case`、跨 CANN 版本的免头文件算子 ABI 注册表查询与冷 L2 独立算子复现生成。 |
| **故障排障与精度调试** | `mindie dbg`（`debug`）、`mindie check` | 零 `torch` 依赖的 CANN/RTS 错误码解码、远端流式 `plog` 归因分析、ACLGraph 捕获/回放守卫、零 `pickle` 安全调试胶囊（`Safe Capsule v2`）及 8 字节 `safetensors` 头与通信环境预检。 |
| **分级工程知识库** | `mindie kb` 与 `kb_query` / `kb_explain` | 内置 535 个 L1–L4 分级昇腾工程知识单元与 117 份实证记录，支持本地毫秒级检索、预算与引用去重、离线知识同步、经验蒸馏及外发前双层脱敏门禁。 |
| **因果性能建模与仿真** | `mindie sim` | 纯 CPU、零设备上下文的五层因果性能仿真管线（56 个内置模型 + 5 类工作负载画像），支持 A2/A3/A5 混部与 PD 分离寻优、双语 `.xlsx`/离线 `.html`/2-Tier `trace_view.json` 原子导出、`--stdout-only` 零落盘、Pre-Flight ETA 预检准入（退出码 `3`）及 `<= 2 s` 零孤儿并发池。 |
| **可恢复工作流与诊断** | `mindie workflow`（`wf`）、`mindie exp`、`mindie diag`、`mindie dfx` | 基于 SQLite 的断点续跑工程编排（`model-ceiling` 支持 `--budget-s` 与部分续跑回执、`model-advisor` 零 NPU 权重头分析与启动包发布）、AB/BA 对照实验台账、写入即脱敏的 `4 × 1 MiB` 诊断故障环与只读健康巡检（`mindie doctor` 零写入检查 `gh` `hosts.yml`）。 |

### 3. 本地优先的隐私与安全设计

- 默认初始化为 `local-only` 隐私策略，任何诊断上报或知识外发均需用户显式授权。
- 本地诊断日志写入前即执行脱敏，外发内容强制通过 `redact_local` + `gitleaks >= 8.30.1` 双层脱敏校验；`--from-script` 在读取本地权重配置时自动脱敏私有目录路径（`<redacted>`）。
- 远端 SSH 执行前拦截未显式确认的破坏性系统或设备操作；`--channel-url` 在持久化与回读时自动清洗内嵌凭据与令牌。

---

## 支持矩阵

### 芯片与运行环境

- **昇腾芯片代际**：Ascend 910B（A2）、Ascend 910C（A3 双 Die）、Ascend 950DT（A5）
- **操作系统与客户端平台**：macOS（Apple Silicon / Intel）、Linux / WSL2（Ubuntu，主动阻断不安全 `/mnt/c` DrvFS 挂载）、Windows 11（原生 PowerShell），以及远程昇腾计算节点
- **Python 版本**：`Python >= 3.11`

### 已支持 AI 编程宿主

Codex CLI、Claude Code、Antigravity、Kimi CLI、OpenCode、DSH、WorkBuddy、OMP、ZCode。

---

## `v0.2.0` 昇腾真机验证结果与边界声明

| 验证维度 | 实测结果摘要 |
| --- | --- |
| **独立算子微基准与 `L*` 物理下界** | `1,159 / 1,224` 有效用例实现 **`0 / 1,159`** `L* > Obs` 与 **`0 / 1,159`** `L* > dur`（`0.000 us` 漂移）；Band A 中位 `10.01%` / P90 `33.14%`，Band B 中位 `10.76%` / P90 `51.71%`，Band C 中位 `8.51%` / P90 `43.17%`。 |
| **端到端真机精度与多拓扑排序** | 建模范围覆盖 **`91.6%`（`806 / 880`）**，Prefill 缩放 **`98.7%`（`77 / 78`）**；A5 单并发 Prefill：`qwen3-32b` **`12.86%`**、`qwen3-8b` **`14.60%`**、`qwen3.6-27b` **`16.73%`** MedAPE；A5 8-Die 整网 Decode（`n=161`）**`20.97%` MedAPE**，多拓扑 Kendall 排序相关性 **`τ_b = 0.867`**（`>= 0.80`）；**`9 / 9`（`100%`）** 满足 `EAGER > PIECEWISE > FULL_DECODE_ONLY`（`deepseek-v3.2 b=1` `FULL_DECODE_ONLY` 误差 `1.3%`）。 |
| **四层对账与集合通信守恒** | 全量 12 组保留用例 **`0 / 12`** 瀑布守恒违背；真机 A5 8-Rank 集合通信 **`74 / 74`（`100%`）** 匹配（`allgather` 线缆字节比 `tp8 = 1.00042`、`dp2_tp4 = 1.00021`）；A3 整网对账包 **`0 / 9,067`** `L*` 不一致项。 |

> **仿真验证范围。** `tests/sim/reconciliation/fixtures/r3_blind_holdout_manifest.json` 在 `v0.2.0` 中保持未封存（`non_release_fixture: true`，传入 `--require-sealed-r3` 时严格失效关闭）。详见 **[`v0.2.0` 完整发布说明](../releases/v0.2.0.md)** 与 **[多平台与实机验证体系](../verification.md)**。

---

## 版本演进与规划

### 当前版本（`v0.2.0`）

- 整合单包无环分层架构、22 个懒加载 CLI 子命令与 11 个常驻零前置绑定 MCP 工具。
- 完成 9 大 AI 编程宿主统一接入、隔离安装与原子槽位升级回滚体系，以及 Pre-Flight ETA 与 `BoundedMapPool` v2 主机算力安全防护。
- 提供 56 模型纯 CPU 因果性能仿真、双语原子导出、远端原地只读剖析、无守护 `HostQueue` 租约、零上下文故障分诊与 535 单元四级知识语料。
- 完整双语技术发布说明请参阅 **[`v0.2.0` 正式发布说明](../releases/v0.2.0.md)**（[English](../releases/v0.2.0.en.md)）。

### `v0.2.1` 及后续演进方向

- **补齐真机实测配套语料并封存 R3 盲测清单。** 完成 Ascend 910C (A3) `26.2.rc1` 配套 `communication.json`/`trace_view.json` 采集与 Ascend 950DT (A5) 8-Rank EPLB 成对均衡/2×偏斜轨迹采集。
- **细化主机下发开销建模。** 完善 EAGER / PIECEWISE 模式下的 Python 主机下发开销建模。
- **持续扩展昇腾生态与社区 Skills**：跟进新版本 CANN、主流大模型架构、算子 ABI 契约与社区领域知识语料沉淀。
