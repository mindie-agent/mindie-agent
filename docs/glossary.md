# 术语表与核心概念参考

**简体中文** · [English](./glossary.en.md) · [返回首页](../README.md) · [文档中心](./README.md) · [系统架构](./architecture.md) · [文档防漂移治理](./doc-governance.md)

本文档定义 **MindIE-Agent** 开源社区的中英双语标准术语体系。MindIE-Agent 横跨 **AI 编程智能体协议**、**昇腾（Ascend）NPU 系统工程**与**第一性原理性能建模**三大领域；统一、清晰、无内部黑话的术语规范能够让外部开发者、贡献者与 AI 编程助手在同一语义坐标系下高效协作。

> [!TIP]
> **术语使用总原则**：面向用户与开发者的正文优先使用直觉清晰的正式概念名称；行业通用的底层软硬件缩写（如 `MCP`、`CANN`、`NPU`、`HBM`、`TP/EP`、`TTFT/TPOT`）在中文与英文文档中统一保持英文原型，避免生硬意译。

---

## 1. 平台定位与宿主集成概念

| 标准中文术语 | 标准英文术语 | 代码/协议标识 | 定义与设计意图 |
| --- | --- | --- | --- |
| **面向 AI Agent 的昇腾基础设施平台** | **Agent-Native AI Infrastructure Platform for Ascend** | `mindie-agent` | MindIE-Agent 的核心定位：将昇腾工程经验、远端 NPU 集群操控、性能剖析、因果仿真与精度排障注入主流 AI 编程助手，使其具备资深昇腾系统工程师的实战能力。 |
| **宿主 AI 编程客户端** | **Host Coding Agent** | `codex`, `cc`, `agy`, `kimi`, `oc`, `dsh`, `wb`, `omp` | 开发者日常使用的终端或桌面 AI 编程环境，当前原生支持 OpenAI Codex CLI、Claude Code、Google Antigravity、Kimi CLI、OpenCode、DSH、WorkBuddy 与 OMP 八大宿主。 |
| **宿主方言适配器** | **Host-Dialect Adapter** | `HarnessAdapter` (`canonical`, `claude_wb`, `agy`, `codex`, `kimi`) | 位于 `mindie_agent/mcp/adapters.py` 的纯函数适配层，将统一的 11 个常驻工具自动映射为各宿主最习惯的工具命名风格与参数契约，同时严格控制工具列表体积（`<= 6,500 B`）。 |
| **静默按需挂载（零唤醒口令）** | **Silent Default-On Progressive Disclosure** | `SKILL.md` (`<= 20` 行) | 插件注册后无需输入斜杠唤醒命令即可自动就绪；在非昇腾普通代码项目中保持零干扰，仅在识别到昇腾研发、调优或排障意图时按需展开上下文。 |
| **零前置绑定 MCP 调用** | **Zero-Binding MCP Invocation** | `MCPStdioServer` | 标准 MCP `tools/call` 请求在首次调用时即可直接执行，无需前置生命周期钩子（Hook）、会话令牌（Nonce）或自定义 `_meta` 握手字段。 |
| **无代际稳定入口垫片** | **Non-Generational Stable Entry Shim** | `current/mindie_shim.py` | 永久固定在 `$MINDIE_DATA_HOME/current/mindie_shim.py` 的纯标准库轻量启动入口（`< 50` 行）。所有宿主配置仅指向该稳定路径，底层运行时升级时永不改写用户的宿主配置文件。 |
| **双槽位原子升级与回滚** | **Dual-Slot Atomic Upgrade & Rollback** | `pointers.json` + `.inuse` | 运行时采用“当前活跃槽位（`current`）+ 上一可用槽位（`previous`）”双代隔离布局。新版本经两阶段健康探针验证后通过原子指针切换生效；活跃会话通过文件锁租约（`.inuse`）免受清理干扰，支持一键秒级回滚。 |

---

## 2. 昇腾工程知识与隐私治理概念

MindIE-Agent 内置结构化昇腾工程知识语料库（`mindie-corpus/3`），通过严谨的分级模型避免把未经验证的猜测当作硬约束。

| 标准中文术语 | 标准英文术语 | Schema / 取值 | 定义与设计意图 |
| --- | --- | --- | --- |
| **四级工程知识单元** | **Four-Tier Graded Knowledge Units** | `mindie-graded-unit/1` | 按证据强度与工程角色划分的四类结构化知识条目（正文首次提及时须写出分级含义，不可裸写 `L1–L4`）：<br>• **硬件与软件公理契约（`L1` Axiom & Measurement）**：芯片物理规格、CANN/框架版本硬契约与可复现实测基线；<br>• **标准排障规程（`L2` Troubleshooting SOP）**：按报错特征与环境条件触发的分步诊断流程；<br>• **端到端研发工作流（`L3` Engineering Workflow）**：新模型 0-day 适配、精度对齐与性能调优闭环指南；<br>• **实证代码与配置调优模式（`L4` Verified Optimization Pattern）**：附带适用前提、源码证据及已排除负向尝试（`rejected_history`）的算子或服务调优方案。 |
| **双层解耦知识标识** | **Two-Layer Knowledge URI** | `mindie://<node_path>/<unit_id>@<revision>` | 将逻辑条目身份（`unit_id@revision`）与语料目录树路径（`node_path`）解耦，目录重构（`git mv`）不会破坏历史引用。 |
| **公共知识源与本地私有库隔离** | **Public Feeds vs. Private Local Store** | `feeds/` vs. `local/` | `mindie kb sync` 仅原子更新只读公共语料（`feeds/`），绝不覆盖开发者通过 `mindie kb distill` 在本地沉淀的私有排障经验（`local/`）。 |
| **五档隐私与共享授权级别** | **Privacy Consent Tiers** | `mindie-consent/1` (`privacy.json`) | 由 `mindie sharing` 管理的显式授权状态机：<br>• `local-only`（**默认**）：纯本地运行与检索，零外网数据上传；<br>• `local-assist`：允许本地辅助经验提炼，不出站上传；<br>• `diag-only`：仅允许经双层脱敏的故障诊断上报；<br>• `contribute-kb`：仅允许在授权项目目录范围内发起公开知识库 PR；<br>• `contribute-all`：同时开启公开知识贡献与脱敏诊断上报。 |
| **拒绝静默降级的双层脱敏管线** | **Fail-Closed Dual-Layer Redaction** | `redact_local` + `redact_outbound` | 第一层为写入时内存脱敏扫描器（`< 5 ms` 过滤私钥、凭据、令牌与私有 IPv4）；第二层为出站门禁，强制串联 `gitleaks >= 8.30.1`，若扫描器缺失、超时或命中任何敏感信息则立即阻断外发，绝不静默降级为单层放行。 |

---

## 3. 远端开发、集群协同与算力卸载概念

| 标准中文术语 | 标准英文术语 | 代码/CLI 入口 | 定义与设计意图 |
| --- | --- | --- | --- |
| **昇腾硬件代际画像** | **Ascend Hardware Generation Profiles** | `A2`, `A3`, `A5`, `310P` | 平台原生识别与建模的昇腾 NPU 代际，涵盖 **Ascend 910B（A2）**、**Ascend 910C（A3 双 Die 架构）**、**Ascend 950DT（A5）** 及推理卡型号。 |
| **SSH 发送前高危命令拦截守卫** | **Pre-SSH Destructive Command Guard** | `remote/command_policy.py` | 在本地发起 SSH 请求前以 `< 0.2 ms` 完成词法级 Shell 解析，默认拦截未确认的 NPU 复位（`npu-smi set -t reset`）、关机重启、磁盘格式化以及针对系统根目录（`/`、`/etc`、`/usr` 等）的破坏性删除。 |
| **无守护进程设备租约队列** | **Daemonless Device Lease Queue** | `HostQueue` (`mindie lease`) | 无需在远端服务器部署常驻守护进程的多智能体/多用户协调机制，按单 Die 显存预算、并发编译槽位或分布式 Gang 拓扑分配互斥/共享租约。 |
| **昇腾 NPU 三级健康准入策略** | **Three-Tier Ascend NPU Health Policy** | `OK > Warning > Alarm` | 设备租约的层次化健康排序准则：优先分配 `OK` 卡，其次准入 `Warning` 与非致命 `Alarm` 卡并附带非阻塞 `health_warnings`；对 `Critical`/`Fault`/`Error`/`Offline`/`Fail` 严格失效关闭拒收。 |
| **单调围栏令牌** | **Monotonic Fence Token** | `fence_token` | 每次成功获取 `HostQueue` 租约时签发的严格递增整数令牌，防止过期任务或超时会话越权释放、篡改当前活跃持有者的设备租约。 |
| **四级算力自适应卸载** | **Four-Tier Adaptive Workload Offloading** | `T0–T3` (`mindie_agent/offload/`) | 按计算与数据规模自动分流执行位置：<br>• **`T0` 本地瞬时计算**：`< 1 s` 纯本地轻量逻辑；<br>• **`T1` 编译加速 CPU 计算**：优先使用本地 C11 加速内核，缺失编译器或大规模扫描时自动卸载至远端多核 Linux `/dev/shm`（不占用 NPU 租约）；<br>• **`T2` 远端原地只读流式解析**：GB 级 `msprof` 数据库留在远端原地流式分析，仅回传 KB 级结构化摘要；<br>• **`T3` 远端受控 NPU 租约作业**：自动注入 `HostQueue` 物理卡号与围栏令牌的真机评测与采集任务。 |
| **三态执行结果与回执诚实性** | **Tri-State Outcome & Receipt Honesty** | `OutcomeState` (`succeeded`, `failed`, `unknown`) | 严格区分“执行成功”、“确定失败”与“外部副作用状态未知（`unknown`）”。若远端主操作已成功而本地回执记账失败，保持主操作成功状态并附加 `receipt_unconfirmed=True` 告警，绝不谎报失败导致重复执行破坏性重试。 |

---

## 4. 性能剖析、因果仿真与调试诊断概念

| 标准中文术语 | 标准英文术语 | 代码/CLI 入口 | 定义与设计意图 |
| --- | --- | --- | --- |
| **远端原地只读流式剖析（零原始大文件回传）** | **Remote In-Place Streaming Analysis** | `mindie profiler analyze` | 以只读模式（`mode=ro`、`PRAGMA query_only=ON`）直接在远端主机解析大规模 `msprof` SQLite 与追踪文件，常量内存占用（`<= 512 MiB`），免去数 GB 原始 Trace 跨网拉取。 |
| **统一算子 ABI 调用中间表示** | **Unified Operator ABI Invocation IR** | `AbiInvocationSpec` (`mindie-op-abi-registry/3`) | 纯标准库冻结契约，跨越 CANN `8.0–9.3` 统一描述 10 大算子生态（`aclnn`、`torch_npu`、`vllm_ascend`、`Triton`、`TileLang`、`AscendC`、`HCCL` 等）的输入输出张量逻辑/物理形状、排布格式与属性溯源（严禁伪造未观测属性）。 |
| **五层因果性能仿真管线** | **Five-Layer Causal Performance Modeling Pipeline** | `mindie sim` (`PredictionSpine`) | 纯 CPU、零设备上下文的第一性原理性能仿真体系，依次贯穿：(1) 场景与精度契约层、(2) 硬件原语与模型目录层、(3) 离散事件与通信访存引擎层、(4) 算子族/分片与服务调度层、(5) 推理栈适配、图改写与 SLA/PD 部署求解层。 |
| **四维硬件效率拆解** | **Four-Dimensional (4D) Efficiency Decomposition** | `mindie sim efficiency` | 将端到端步耗时拆解为矩阵计算利用率（`Cube_MFU`）、向量计算利用率（`Vec_MFU`）、高带宽显存带宽利用率（`MBU`）以及互联通信利用率与计算通信掩盖度（`Link_Util` / `CV_Overlap`）。 |
| **预填充-解码分离与 SLA 帕累托求解** | **Prefill-Decode (PD) Disaggregation & SLA Pareto Solver** | `mindie sim solve` / `sla` | 在不消耗真机 NPU 卡时的前提下，联合搜索 `DP × TP × EP × PP × CP` 并行策略与 Prefill/Decode 实例配比，输出满足首字延迟（`TTFT`）与吐字间隔（`TPOT`）约束的帕累托最优硬件配置。 |
| **预检耗时准入与有界并发池** | **Pre-Flight ETA Admission & BoundedMapPool v2** | `local_compute_insufficient` / `BoundedMapPool` | 大规模仿真网格启动前探测 cgroup CPU、可用内存、Swap 压力与 C11 加速状态，对预估超 `120 s` 的受限/未加速运行快速返回退出码 `3` 与远端卸载建议；执行期通过单层有界进程池与跨三端父进程退出监控保证 `<= 2 s` 零孤儿清理。 |
| **双层时间线与原子代际发布** | **2-Tier Trace & Atomic Generation Publish** | `.runs/<run_id>/` + `artifact_manifest.json` | 兼容 `msprof` / Perfetto 的双层因果时间线（Tier-A 全局执行/通信/计数器 + Tier-B 达芬奇核内流水轨，`< 25 MB`），与双语 `.xlsx`、离线 `.html` 及 `agent_brief.json` 一同经 `fsync` 与 SHA-256 校验后原子推进代际指针。 |
| **零设备上下文故障分诊** | **Zero-Device-Context Fault Triage** | `mindie dbg decode-code` / `triage` | 不导入 `torch`/`torch_npu`、不初始化异常 NPU 上下文，直接流式解析 CANN `plog` 日志与错误码（如 `EZ9999`、`EI0006`、HCCL 超时），分离慢卡、慢链路与算子报错根因。 |
| **零反序列化安全调试胶囊** | **Zero-Pickle Debug Capsule** | `Safe Capsule v2` (`mindie-capsule/2`) | 完全摒弃 `pickle`/`torch.load` 的算子现场快照格式，采用 `safetensors` 二进制张量分块、12 类 JSON 白名单结构编解码与前置 `SHA256SUMS` 完整性校验，彻底杜绝反序列化代码执行风险。 |
| **可恢复工程战役工作流** | **Crash-Recoverable Engineering Campaigns** | `mindie workflow` (`CampaignKernel`) | 基于 SQLite WAL 与 SHA-256 回执链的多阶段自动化工程流（如 `profile-capture`、`calibrate-stack`、`model-advisor`、`model-ceiling`），支持中断后精确断点续跑（`resume`）与对账（`reconcile`）。 |
| **科学双盲对照实验账本** | **Scientific AB/BA Experiment Ledger** | `mindie exp` | 记录算子或配置优化前后原生 `.so` 摘要、硬件环境与 AB/BA 交替复测结果的 SQLite 实验账本，自动拦截累乘虚报加速比与优化停滞，支持验证通过后晋升为知识单元（`promote-to-kb`）。 |

---

## 5. 保留英文原型的行业标准技术术语

以下业界通用术语在中文（`.md`）与英文（`.en.md`）文档中**统一保留英文缩写或专有名词**，不在正文中强行翻译：

| 类别 | 保留英文术语 | 简要说明 |
| --- | --- | --- |
| **AI 协议与工程环境** | `MCP`, `CLI`, `JSON-RPC 2.0`, `SSH`, `SQLite WAL`, `WSL2`, `DrvFS`, `PyYAML`, `gitleaks` | 模型上下文协议（Model Context Protocol）、命令行界面、预写式日志并发数据库、Windows Linux 子系统及跨平台挂载文件系统等通用基础设施标准。 |
| **昇腾硬件与基础软件** | `NPU`, `CANN`, `AscendC`, `ACLGraph`, `HBM`, `UB` (Unified Buffer), `L2 Cache`, `Cube`, `Vector`, `MTE`, `HCCS`, `SIO`, `RoCE`, `HCCL`, `msprof`, `npu-smi`, `plog`, `safetensors` | 昇腾神经网络处理器核心单元（矩阵 `Cube` / 向量 `Vector` / 搬运引擎 `MTE` / 片上 `UB`）、片间/节点间高速互联（`HCCS` / `RoCE`）、集合通信库（`HCCL`）、图捕获机制（`ACLGraph`）与官方性能/设备工具。 |
| **分布式推理与性能指标** | `TP`, `DP`, `PP`, `EP`, `CP`, `SP`, `PD`, `MoE`, `MLA`, `GDN`, `KV Cache`, `TTFT`, `TPOT`, `ITL`, `MFU`, `MBU`, `SLA`, `SLO`, `Roofline`, `Pareto` | 张量/数据/流水线/专家/上下文/序列并行、混合专家模型、多头潜在注意力、首 Token 延迟（Time To First Token）、每输出 Token 耗时（Time Per Output Token）及理论算力/带宽包络模型。 |

---

<a id="retired-shorthand"></a>

## 6. 已退役内部代号与标准术语对照表

为消除外部读者的阅读门槛，早期内部研发迭代、事后复盘编号与实验室脚本代号已在公开文档中全面退役。编写或审阅文档时请严格按以下映射替换：

| 禁用/受限的内部代号 | 替换后的公开标准表述 | 例外保留边界 |
| --- | --- | --- |
| 裸写的 `L0 / L1 / L2 / L3 / L4` | 按上下文明确写为 **四级工程知识单元（`L1–L4`）**、**单包无环分层架构** 或 **五层因果性能仿真管线** | 仅知识 Schema 字面量保留 `L1–L4`；仅 `mindie-sim` 架构清单块保留 `L0_SCHEMA..L5B_*` 子系统 ID。严禁把实机硬件基准测试简称为 `L4`。 |
| `P1–P8`, `P2.7`, `P2.8` | 写明具体架构保证：**零前置绑定 MCP 调用**、**静默按需挂载**、**双槽位原子升级与有界存储** | 正文中全面禁用代号。 |
| `Wave 0..3`, `Wave A/B`, `B0..B4`, `RTA-11`, `MR-3`, `HAR-30`, `W2/W3-PATROL-*` | 直接描述当前生效的架构行为、回归测试覆盖或功能特性 | 活跃公开文档中全面禁用内部冲刺批次与缺陷单号。 |
| `SFG` / `SFG-001` | **拒绝静默降级（Fail-Closed）** / **反静默回退静态门禁** | 仅在引用 `scripts/ci/check_no_silent_fallback.py` 时说明门禁职责。 |
| `DFX` / `DFX001` | 正文统一写 **运行可观测性与自诊断** | 仅在说明命令行用法时保留真实子命令字面量 `mindie dfx status`。 |
| `verification-4machines` / `patrol-matrix` / `4machines` | 统一收口为 **[多平台与实机验证体系](./verification.md)** | 旧内部实验手册文件已退役移除。 |
| `AG001–AG020`, `ENT001–006`, `R3`, `R7`, `OMP G1–G4` | 在工程治理与发布文档中优先使用可读名称：**架构与文档双向同构门禁（`AG015`）**、**企业网络与证书不变式门禁**、**发布消费端契约门禁**、**隔离 Wheel 冒烟门禁**、**跨平台宿主兼容检查** | 仅在 [文档防漂移治理](./doc-governance.md)、[参与贡献指南](../CONTRIBUTING.md) 与 [发布流程](./release-process.md) 中关联具体 CI 脚本时附注规则编号，绝不出现在首页首屏与快速开始中。 |
