# MindIE-Agent 系统架构

[English](./architecture.en.md) · [文档中心](./README.md) · [Agent 集成架构](./architecture/agent-integration.md) · [因果性能模拟器架构](./architecture/mindie-sim.md) · [CLI 与 MCP 参考](./cli-and-mcp.md) · [术语表](./glossary.md)

**MindIE-Agent** 是面向华为昇腾（Ascend NPU）生态的 **Agent 原生 AI 基础设施研发平台**。它将 **Claude Code**、**OpenAI Codex CLI**、**Google Antigravity**、**Kimi CLI**、**OpenCode**、**DSH**、**WorkBuddy**、**OMP** 与 **ZCode** 九大主流编程智能体以及开发者的本地终端连接至统一的昇腾工程能力底座，覆盖 **新模型 0-day 适配（Bring-up）、全栈性能仿真与实测调优、零污染故障与精度根因诊断** 三大核心研发场景。

平台采用轻量化单包架构（`mindie_agent/`，`Python >= 3.11`，`MulanPSL-2.0` 开源许可），在保持零本地常驻守护进程与控制面零 `torch` / `torch_npu` 依赖的前提下，提供三大核心工程支柱：
1. **可演进的昇腾工程记忆**：通过**四级工程知识单元**沉淀硬件公理、标准排障规程、研发工作流与实证调优模式，让智能体默认具备昇腾软硬件直觉；
2. **一句话远端 NPU 协同开发**：通过**零前置绑定 MCP 调用**与**无守护进程设备租约队列（`HostQueue`）**，无缝贯通远端集群探测、容器管理、代码补丁、长时作业与多卡互斥锁；
3. **全链路性能与可靠性智能**：在占用真实 NPU 算力前通过**五层因果性能仿真管线**完成拓扑与 SLA 寻优，在真机运行中执行**远端原地只读流式剖析（零原始大文件回传）**与零上下文故障/精度定界。

---

## 1. 平台愿景与端到端昇腾研发闭环

在真实的昇腾推理与算子工程中，开发者与 AI 编程智能体面临的核心挑战并非缺少单一脚本，而是**领域经验断层、跨机交互割裂与盲目试错成本高昂**。MindIE-Agent 将原本分散的查文档、连服务器、抢卡、跑压测、抓 `msprof`、查 `plog` 与记笔记串联为一条可复现、可审计的工程闭环：

```mermaid
flowchart LR
    DEV["开发者 / 9 大 AI 编程宿主"] --> GW["零前置绑定 MCP 网关 & 懒加载 CLI"]
    GW --> KB["1. 工程记忆检索 (kb_query / kb_explain)"]
    KB --> SIM["2. 上卡前因果仿真与配比寻优 (sim / check checkpoint)"]
    SIM --> COORD["3. 远端集群探测与设备租约 (coord / HostQueue)"]
    COORD --> REM["4. 远端代码修改与受管作业 (remote)"]
    REM --> PROF["5. 原地只读流式剖析与故障定界 (profiler / debugger)"]
    PROF --> EXP["6. 科学实验台账与经验反哺 (exp / kb distill)"]
    EXP -. "沉淀实证调优模式" .-> KB
```

| 研发场景 | 传统研发痛点 | MindIE-Agent 闭环协同机制 |
| --- | --- | --- |
| **新模型 0-day 适配** | 智能体误套 GPU/CUDA 接口，权重分片、RoPE/MLA 算子约束与 `safetensors` 显存占用靠反复报错试错 | 先通过 `kb_query` 挂载目标芯片与框架的硬件与软件公理契约（`L1`），再用 `check checkpoint` 仅读取 8 字节头部完成零 NPU 显存与分片预检，最后通过**零反序列化安全调试胶囊（Safe Capsule v2）**与逐层比对定位首个精度发散点 |
| **全栈性能调优与容量规划** | 盲目修改 TP/DP/EP 或投机解码参数，每轮实验动辄占用多机多卡数十分钟，且难以区分慢卡、慢链路与算子瓶颈 | 先由 `sim` **统一因果预测主干（Prediction Spine）** 在纯 CPU 上完成 Roofline 四维效率拆解与 PD 分离/混部 SLA 寻优；上卡前经 `exp gate` 去重拦截无效候选；实测时由 `profiler` 在远端原地解析 `msprof` 数据库并回填实验台账 |
| **运行时故障与挂死排查** | 数千行 CANN 日志（`plog`）与 HCCL 超时报错混杂，手动登录多节点逐个排查极易破坏现场或遗留孤儿进程 | `debugger` 在零设备上下文下直接解码 CANN/RTS 错误码并以固定小内存流式分诊远端日志，区分根因故障与级联超时；任务取消或断连时按进程树与单调围栏令牌安全回收资源 |

---

## 2. 单包无环分层架构与模块边界

整个代码库打包为单一纯 Python Wheel（运行时第三方依赖严格收敛为 `PyYAML>=6.0,<7` 与 `packaging>=24.0`）。`mindie_agent/` 内部遵循严格的**单包无环分层架构**，由静态架构隔离门禁（`scripts/ci/check_monorepo_isolation.py`）在每次提交时强制校验跨层导入方向与生产入口可达性：

```mermaid
flowchart TD
    subgraph SURFACES["统一交互入口层 (Client & Protocol Surfaces)"]
        CLI["cli (22 个标准子命令, 毫秒级懒加载路由, mindie-agent / mindie)"]
        MCP["mcp (单 stdio 并发网关, 11 个默认常驻工具 + 按需 workflow 扩展面)"]
        INS["install + plugins/ssot.yaml + mindie-host-js (9 端宿主单一真源集成)"]
    end

    subgraph ORCH["协同编排与跨引擎桥接层 (Orchestration & Integration)"]
        WFL["workflows (可恢复硬件栈标定工作流: calibrate-stack)"]
        EXP["exp (SQLite 科学实验台账与四阶 AB/BA 验证门禁)"]
        INT["integrations (唯一跨引擎桥接层, 函数体内按需懒导入双引擎)"]
    end

    subgraph ENGINES["隔离引擎层 (Isolated Engines)"]
        PROF["profiler (受控采集, 远端原地只读流式解析, 算子 ABI 注册表, 独立复现生成)"]
        SIM["sim (五层因果性能仿真管线, 硬件/模型目录, 部署与 SLA 求解, 纯只读报表导出)"]
        KRN["kernel (MegaKernel 工单/模板/构建/诊断/消融/Sanitizer/通用门禁/Overlay 与 target_kit)"]
    end

    subgraph SERVICES["领域服务层 (Domain Services)"]
        REM["remote (SSH 连接池, MDRP v2 协议, 远端文件/补丁/作业, 破坏性命令拦截门禁)"]
        CRD["coord (machines.json 台账, A2/A3/A5 拓扑探测, 容器复用, HostQueue 设备租约)"]
        KB["knowledge (四级工程知识单元索引, 条件匹配检索, Token 预算裁剪, 经验提炼与同步)"]
        DIAG["diagnostics (4x1 MiB 写入即脱敏故障环, 按需上报发件箱, 离线脱敏诊断包)"]
        CHK["check (零 NPU safetensors 权重预检与 HCCL/SHM 运行环境检查)"]
        DBG["debugger (零上下文错误码解码与日志流式分诊, ACLGraph 守卫, Safe Capsule v2)"]
        OFF["offload (四级算力自适应卸载路由, 本地内存熔断保护, 远端 POSIX 执行器)"]
    end

    subgraph FOUNDATION["共享契约与核心底座 (Shared Foundation)"]
        CORE["core (受管子进程, SQLite WAL 门禁, 企业网络/TLS, 原子 I/O, 双层脱敏, 隐私授权)"]
        CT["contracts (纯 Python 标准库冻结契约: AbiInvocationSpec, 芯片拓扑, 仿真与校准契约)"]
    end

    CLI --> SERVICES
    CLI --> ORCH
    CLI --> INS
    MCP --> REM
    MCP --> KB
    MCP -. "按需开启 --surface workflow" .-> WFL
    INS --> MCP
    INS --> CORE

    WFL --> SERVICES
    WFL --> EXP
    WFL --> INT
    EXP --> SERVICES
    EXP --> INT
    INT --> SERVICES
    INT -. "函数内懒导入" .-> PROF
    INT -. "函数内懒导入" .-> SIM
    INT -. "函数内懒导入" .-> KRN

    CRD --> REM
    DIAG --> REM
    CHK --> REM
    DBG --> REM
    OFF --> REM
    OFF --> CRD

    SERVICES --> CORE
    SERVICES --> CT
    PROF --> CORE
    PROF --> CT
    SIM --> CORE
    SIM --> CT
    KRN --> CORE
    KRN --> CT
    CORE --> CT
```

### 各层核心职责与架构铁律

| 分层 | 包含子包（`mindie_agent/<pkg>`） | 核心职责与依赖约束 |
| --- | --- | --- |
| **共享契约与核心底座** | `contracts/`、`core/` | `contracts/` **仅允许导入 Python 标准库**，定义算子 C-ABI 调用规格（`AbiInvocationSpec`，覆盖 `cann_aclnn`、`torch_npu`、`triton`、`tilelang`、`ascendc`、`hccl` 等 10 类昇腾算子生态、423 条签名模板，含规范模块 `contracts/abi_registry/cann_extended_ops.py` 与 `symbols.py`）、`Ascend 910B (A2)` / `Ascend 910C (A3)` 双 Die / `Ascend 950DT (A5)` 拓扑与跨模块不可变契约；`core/` 封装全仓唯一的子进程监管（`core.process`，含跨三端零孤儿清理、Linux `/proc` 退出竞态安全与 `SYS_pidfd_open=434` 兜底）、SQLite 打开门禁（`core.sqlite`，跳过冗余 WAL 写锁并带 `SQLITE_BUSY` 重试）、原子 I/O（`core.io`，含 Win32 NTFS 瞬态错误有界重试）、企业代理与严格 `http/https` 网络层（`core.net`）、双层脱敏（`core.redact`）及隐私授权（`core.consent`），严禁向上反向导入。 |
| **领域服务层** | `remote/`、`coord/`、`knowledge/`、`diagnostics/`、`check/`、`debugger/`、`offload/` | 仅依赖底座与显式声明的横向协同边（`coord` / `diagnostics` / `check` / `debugger` -> `remote`；`offload` -> `remote, coord`）。负责远端 SSH 与路径/命令安全门禁、无守护进程集群协调、**四级工程知识单元**检索与提炼、自诊断环、零 NPU 权重/环境预检、目标负载故障与精度定位，以及自适应算力卸载。 |
| **隔离引擎层** | `profiler/`、`sim/`、`kernel/` | 仅依赖 `contracts/`、`core/` 与引擎自身，**引擎之间严禁直接相互导入**。`profiler/` 与 `sim/` 通过 `contracts/` 中的共享算子 ABI 契约、模型结构描述与实测观测契约实现数据级解耦对齐；`kernel/` 提供离线/Trace 驱动 MegaKernel 工单（`scaffold`）、洁净室算子范式（`init`）、Direct-ELF/共享库/5-PIPE 消融构建（`build`）、PC 符号化与 BIU 诊断（`diagnose`）、超时隔离 `mssanitizer`（`sanitize`）、通用/ELF 晋级门禁（`verify`）、零侵入符号链接 Overlay（`overlay`）及封装目标侧套件 `target_kit/` + `native/`（仅在目标 NPU 执行入口懒导入 `torch`/`torch_npu`）。`sim/` 经 `ir/stack_protocol.py` 将核心仿真物理（含 `L1_WORKLOAD` 与 `PlacedRecurrentLeaf`）与外层推理栈适配器彻底解耦，并由 `scripts/ci/sim/check_arch_governance.py`（`AG015`）与 `scripts/ci/check_release_host_safety.py` 强制守护。仿真引擎内部架构详见[因果性能模拟器架构](./architecture/mindie-sim.md)。 |
| **协同编排与桥接层** | `integrations/`、`exp/`、`workflows/` | `integrations/` 是全仓唯一的双引擎桥接层，且必须在调用点函数体内懒导入 `profiler` 与 `sim`，确保常规 CLI/MCP 启动零重型模块开销；`exp/` 维护防伪造 SHA-256 证据链与四阶 AB/BA 统计门禁；`workflows/` 基于 SQLite WAL 为长耗时实机硬件栈标定（`calibrate-stack`）提供断电可恢复与 SHA-256 封签流水线，而无状态多卡型 / PD-vs-混部上限求解（`ceiling`）与零 NPU 权重检查（`check checkpoint`）已解耦为可自由组合的原子命令。 |
| **统一交互入口层** | `cli/`、`mcp/`、`install/`（含 `plugins/ssot.yaml` 与 `packages/mindie-host-js/`） | `cli/main.py` 顶层仅导入 `importlib`、`os`、`sys`，实现 `< 25 ms` 冷启动；`mcp/` 提供单进程多通道并发 stdio 服务（守护线程池保证 EOF 瞬时退出）、五族宿主方言纯函数适配及 `mindie_workflow` 有界仿真与 `read_artifact` 通道；`install/` 从单一真源清单渲染 9 大编程宿主的原生配置与稳定入口垫片。宿主协同细节详见[Agent 集成架构](./architecture/agent-integration.md)。 |

---

## 3. 核心控制流、数据流与自适应算力卸载

### 3.1 远端 NPU 协同与无守护进程设备租约流

当智能体或开发者执行远端代码验证、性能采集或分布式基准测试时，`mcp`/`cli`、`coord`、`remote` 与远端昇腾节点之间无需部署任何常驻 Agent 服务即可完成并发互斥与受管执行：

```mermaid
sequenceDiagram
    participant User as "AI Agent / 开发者终端"
    participant Entry as "MCP 网关 / mindie-agent CLI"
    participant Coord as "coord (集群探测与租约)"
    participant Guard as "remote (SSH 连接池 & 安全门禁)"
    participant Host as "远端昇腾主机 / 容器 (HostQueue)"

    User->>Entry: 请求探测空闲 NPU 并运行压测作业
    Entry->>Coord: 查询 machines.json 与拓扑缓存 (A2 / A3 双 Die / A5)
    Coord->>Guard: 发起受控 SSH 会话
    Guard->>Host: 原子事务申请 HostQueue 租约 (分配 lease_id + 单调 fence_token)
    Host-->>Coord: 返回物理隔离的卡号/Die 映射与端口租约
    Entry->>Guard: 提交远端命令 (先经 <0.2ms 破坏性命令词法门禁校验)
    Guard->>Host: 拉起受管后台作业 (子进程组监管 + 增量日志流)
    Host-->>Entry: 流式返回进度/产物摘要 (大文件走原地只读解析)
    Entry->>Host: 任务结束或中断时凭 lease_id + fence_token 释放设备与子进程树
```

- **物理拓扑精确感知与三级健康准入**：`coord` 原生解析 `Ascend 910B (A2)`、`Ascend 910C (A3)` 单卡双 Die 物理亲和关系、`Ascend 950DT (A5)` 拓扑与官方冒号分隔 `cann:<version>` 镜像标签；设备准入采用**三级健康排序策略（`OK > Warning > Alarm`）**——优先分配 `OK` 卡，其次准入 `Warning` 与非致命 `Alarm`（如良性光模块/传感器告警，附带非阻塞 `health_warnings`），对 `Critical` / `Fault` / `Error` / `Offline` / `Fail` 严格失效关闭拒收（`lease_devices_unhealthy`）。
- **无守护进程设备租约队列（`HostQueue`）**：远端节点通过轻量级自包含事务载荷与**单调围栏令牌（Fence Token）**维护 NPU 卡、HBM 预算、并发编译槽位与端口租约，并在入队前强制拒收非正/非有限 TTL 及不可满足的显存/卡数请求；即使客户端断网重连，过期令牌也无法误操作已被重新分配的设备。
- **远端原地只读流式剖析（零原始大文件回传）**：面对数 GB 的 `msprof` SQLite/CSV 追踪数据或数百 GB 的大模型权重目录，`profiler` 与 `check` 直接在远端主机上以只读模式（`profiler sql` 强制单条只读 `SELECT/WITH/EXPLAIN/VALUES` + SQLite `mode=ro` + `query_only=ON`，`check` 流式读取 `safetensors` 8 字节头）完成聚合计算，兼容 UTF-8 BOM/CRLF，在 `atomic_io` 中安全锚定已验证的 macOS 系统符号链接（`/var`、`/tmp`、`/etc` -> `/private/*`），并在 `aclFinalize` 前有序停用 MSPTI 采集活动，仅将 KB 级结构化诊断结论回传至本地。

### 3.2 四级算力自适应卸载（`T0–T3`）与主机算力安全防护

开发者的本地环境往往是轻薄本（macOS / Windows 11 / WSL2），而重负载位于远端 Linux 昇腾服务器。`mindie_agent/offload/` 与仿真预检器结合任务资源画像、本机 cgroup/RAM/Swap 压力与 C11 加速状态执行确定性的**四级算力自适应卸载**与主机安全护栏：
- **`T0` 本地瞬时 CPU 执行**：元数据查询、语法/契约校验、知识库检索（`< 1.5 ms` 快照读取）、错误码解码与轻量单步评估直接在本地内存完成；
- **`T1` 编译加速 CPU 执行与预检耗时准入**：大规模拓扑网格寻优、离散事件因果仿真与多方案 Pareto 求解自动启用本地或远端 C11 原生加速引擎（`engine-arena/2`）。大规模网格执行前先运行 **Pre-Flight ETA 准入**（未加速或受限主机预估 `> 120 s` 或内存压力达 `critical` 时快速返回退出码 `3`、`local_compute_insufficient` / `offload_recommended` 及 `--allow-slow-local` / `--budget-s` 选项），并由 **`BoundedMapPool` v2** 结合 `<= 16 GiB` 内存/Swap 限流与三端原生父进程死亡监控（macOS `kqueue`、Win32 Job Object、Linux `PR_SET_PDEATHSIG` + `pidfd`）保证 **`<= 2 s` 零孤儿清理**，进度帧（`mindie-sim-heartbeat/1`）严格仅输出至 `stderr`（`0` stdout 污染）；
- **`T2` 远端原地流式解析**：面向远端大型 Checkpoint、`plog` 日志簇与 `msprof` 原始目录的分析任务，通过 1-RTT POSIX `/bin/sh` 通道下发至数据所在主机原地流式处理；
- **`T3` 远端受控 NPU 租约作业**：算子实机复现（`repro-op`）、`msprof` 真机采集、校准套件（`calibrate-stack`）与成对 AB/BA 压测强制绑定 `HostQueue` 物理设备租约后在目标昇腾环境受控运行。

---

## 4. 零守护进程生命周期与双槽位原子升级

MindIE-Agent 严格践行**零本地常驻守护进程**与**无状态控制面**设计：安装过程不注册任何 `systemd` 服务、macOS `launchd` 任务、Windows 计划任务或后台轮询守护进程；所有资源仅在 CLI 命令执行期或宿主拉起 `mcp serve` 会话期间按需存在。

### 4.1 无代际稳定入口垫片与双槽位原子切换

为彻底消除“每次插件升级都要重写 9 个编程客户端配置文件、甚至打断正在运行的智能体会话”的运维痛点，`mindie_agent/install/` 将**宿主入口路径**与**底层运行时代际目录**物理分离：

```mermaid
flowchart LR
    HOSTS["9 大宿主 MCP 配置 & PATH 命令 wrapper"] --> SHIM["无代际稳定入口垫片 ($MINDIE_DATA_HOME/current/mindie_shim.py, <50 行纯标准库)"]
    SHIM --> PTR["原子指针文件 (runtime/pointers.json: current / previous)"]
    PTR --> CUR["当前激活槽位 (runtimes/<slot-B>/.venv + .inuse 共享文件锁)"]
    PTR -. "激活槽位异常时自动回退" .-> PREV["回滚备份槽位 (runtimes/<slot-A>/.venv + .inuse 共享文件锁)"]
    UPD["原子更新器 (mindie-agent update)"] -. "后台构建新槽位后 CAS 切换指针" .-> PTR
    UPD -. "无锁旧槽位异步移入回收区" .-> TRASH["待清理区 (runtime/.trash/)"]
```

1. **无代际稳定入口垫片（Stable Entry Shim）**：所有宿主配置永久指向 `$MINDIE_DATA_HOME/current/mindie_shim.py`（严格 `< 50` 行纯标准库代码，零 `stdout` 字节污染以保护 MCP 首字节帧协议）。在 POSIX 上通过继承式 `flock` 共享锁执行 `os.execv`；在 Windows 11 智能应用控制（SAC）环境下调用受信任签名的 `python.exe -B -X utf8` 配合 `LockFileEx` 共享锁与 `CREATE_NO_WINDOW` 无窗启动。
2. **双槽位原子升级与回滚（Dual-Slot Atomic Upgrade & Rollback）**：升级时先在独立新目录构建并校验候选虚拟环境，随后在毫秒级锁保护下通过原子重命名切换 `pointers.json` 中的 `current` 与 `previous` 指针。正在运行的会话持有旧槽位的 `.inuse` 共享锁，可无感知继续运行直至自然退出；系统最多保留激活与回滚两个运行时代际（`<= 2`），无锁退役槽位移入 `.trash/` 异步回收。若激活槽位意外损坏，入口垫片自动透明回退至 `previous` 槽位。

### 4.2 用户交付产物与临时维护状态的严格分离

系统在存储生命周期上严格区分两类资产，杜绝自动清理机制误删研发数据：
- **不可变用户业务产物（永不自动删除或截断）**：用户导出的性能仿真报表（`.xlsx` / `.html` / `trace_view.json`）、`msprof` 采集结果、远端作业标准输出/错误日志、生成的启动脚本、安全调试胶囊与实验台账数据，完全归用户所有，任何后台维护逻辑均不得自动清理或覆写。
- **有界临时维护状态（定量封顶与按期回收）**：内部自诊断故障环严格限制为每组件 `4 × 1 MiB` 固定槽轮转；可选故障上报发件箱对超过 `7 天` 未发送的待处理记录自动过期；溢出缓存（Spill）与 `.trash/` 退役运行时槽位遵循定量上限与空闲回收策略。此外，`--version`、`--help`、`--schema`、`doctor`、`diag status|trace|slow`、`workflow status|list|inspect` 与 `--dry-run` 等只读观测命令保证 **100% 零磁盘写入**（绝不创建空目录或初始化 SQLite 文件）。

---

## 5. 可靠性契约：三态结果、回执诚实性与超时算术

分布式远端操作与跨工具链编排中最危险的缺陷，是将网络超时或半途失败伪装成空字典 `{}` 或静默降级。MindIE-Agent 在 `mindie_agent/core/` 中强制执行**拒绝静默降级（Fail-Closed）**与统一结果契约（`mindie.result/1`）：

| 可靠性机制 | 架构契约与行为保证 |
| --- | --- |
| **三态执行结果与提交状态** | 每个操作显式区分 `OutcomeState`（`succeeded` / `failed` / `unknown`）、`SubmissionState`（`not_sent` / `in_flight` / `committed` / `uncertain`）与 `EffectState`。当远端写入或 HTTP 请求已发出但因网络抖动丢失响应时，状态必须标记为 `unknown`（退出码 `11`，`retryable=False`）并附带只读对账命令（`reconcile_command`），严禁盲目重放造成重复提交或状态破坏。 |
| **回执诚实性（Receipt Honesty）** | 一旦远端主操作或核心外部变更已确认成功，即使本地回执落盘、游标更新或统计记账出现异常，系统仍保持 `OutcomeState.SUCCEEDED`（`is_error=False`，退出码 `0`），同时附加 `receipt_unconfirmed=True` 与脱敏后的 `receipt_warning`，避免智能体误判失败而重复执行具有副作用的远端动作。 |
| **统一退出码语义** | CLI 与工作流全线统一 8 个退出码：`0`（成功）、`1`（内部运行时异常）、`2`（参数/校验错误，附带 `InputRepairHint` 单步修复建议）、`3`（领域门禁未通过，如 `sim` 预检耗时准入 `local_compute_insufficient`、`partial_budget_exceeded`、SLA 不可行、实验被筛除或达到失败上限）、`4`（终态业务失败）、`10`（前置环境不满足，如 WSL2 `DrvFS` 挂载点或引擎缺失）、`11`（锁忙延后 `LOCK_DEFERRED` 或外部状态未知待对账 `UNKNOWN_EXTERNAL`）、`130`（收到 `SIGINT`/`SIGTERM` 并在 `<= 2 s` 内完成子进程清理与检查点保存）。 |
| **单调时钟超时算术** | 所有跨进程/网络调用通过单调时钟 `Deadline` 传递预算，严格满足 `外层总超时 >= 内部执行预算之和 + 清理宽限期`（例如 MCP 远端长作业看门狗上限 `660s >= 600s 作业等待 + 60s 回收宽限`）；全仓异常处理强制要求 `except TimeoutError: raise` 先于 `except OSError:`，防止超时信号被普通 I/O 异常分支吞没。 |

---

## 6. 本地优先安全、双层脱敏与隐私边界

MindIE-Agent 默认采用最严格的本地隐私保护姿态，所有安全检查均在控制面单点收敛并遵循失败即阻断原则（详见[隐私与安全架构](./privacy-and-security.md)与[企业网络与离线部署指南](./install/enterprise-network.md)）：

1. **五档显式隐私授权模型（`mindie-consent/1`）**：`$MINDIE_CONFIG_HOME/privacy.json` 默认初始化为 **`local-only`**（纯本地运行，零外部故障上报、零知识库外发）。用户可通过 `mindie-agent sharing` 在 `local-only`、`local-assist`、`diag-only`、`contribute-kb`、`contribute-all` 五档之间显式切换，并通过 `allow-root` / `revoke-root` 精确限定授权项目目录；若授权文件损坏，系统立即进入不可用阻断态（`UNAVAILABLE`），拒绝一切外发且绝不静默重置用户配置。
2. **写入即脱敏 + 出站双层门禁（`core.redact`）**：
   - **第一层（本地内存扫描器 `redact_local`）**：纯标准库实现（16 KiB 载荷 `< 5 ms`），在写入本地 `4 × 1 MiB` 自诊断故障环、实验环境变量记录或生成诊断摘要**之前**，实时抹除跨块 PEM 私钥、JWT/API 令牌、URL 凭据、内网 IPv4 地址与中英文敏感口令标记；
   - **第二层（出站硬门禁 `redact_outbound`）**：任何出站知识发布或故障上报在完成第一层脱敏后，必须继续通过受管 `gitleaks >= 8.30.1` 扫描；缺失扫描器、版本过低、超时或命中任何疑似凭据均直接阻断外发（`blocked=True`）。
3. **SSH 发送前破坏性命令拦截（`< 0.2 ms`）与路径沙盒约束**：`remote/command_policy.py` 通过单遍 $O(N)$ 词法解析器在本地拦截 NPU 硬件重置（`npu-smi set -t reset`）、整机重启/关机、磁盘格式化及针对 `/`、`/etc`、`/usr` 等受保护根目录的危险 `rm` 操作（除非显式确认 `confirm=True`）；`remote/artifact_stream.py` 与 `remote/ops_patch.py` 双向阻断 Zip-Slip 反斜杠、Windows 盘符、符号链接与 Windows 11 NTFS 联接点（Junction）越界，并强制局部补丁路径真实祖先包含检查。
4. **凭据清洗、零反序列化安全调试胶囊与 SQLite WAL 防护**：`install/channel.py` 在持久化与回读 `--channel-url` 时自动剥离 Basic Auth 与敏感查询令牌，`core.net` 仅放行 `http`/`https` 协议（阻断 `file://`/`data:`/`ftp://`）；`debugger` 的 Safe Capsule v2 采用纯标准库 `safetensors` 流式分块压缩 + 12 类白名单 JSON 树 + 解包前 `SHA256SUMS` 强校验（零 `pickle`/`torch.load`）；所有本地数据库统一经 `core.sqlite.open_database()` 启用 `SQLite WAL` 与 `busy_timeout=5000`，跳过已有 WAL 库的冗余写锁并重试 `SQLITE_BUSY`，且在挂载于 WSL2 `DrvFS`（`/mnt/*`）时直接报错阻断。

---

## 延伸阅读

- [AI Agent 集成架构（AI-Agent-as-a-User）](./architecture/agent-integration.md)：9 大编程宿主适配、静默渐进式披露、零绑定 MCP 网关与 Token 预算控制。
- [因果性能模拟器架构（MindIE-Sim）](./architecture/mindie-sim.md)：五层因果性能仿真管线、DaVinci 硬件原语、C11 加速引擎、SLA/PD 求解与架构双向同构清单。
- [CLI、MCP 网关与知识检索参考](./cli-and-mcp.md)：完整命令行参数、工具方言对照表与结构化输出契约。
- [安装、原子更新与多宿主接入](./install-and-update.md) · [隐私与安全架构](./privacy-and-security.md) · [多平台与实机端到端巡检验证](./verification.md)
