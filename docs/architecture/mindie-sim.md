# 因果性能模拟器架构（MindIE-Sim）

[English](./mindie-sim.en.md) · [系统架构](../architecture.md) · [Agent 集成架构](./agent-integration.md) · [CLI 与 MCP 参考](../cli-and-mcp.md) · [术语表](../glossary.md)

在大规模昇腾集群上部署千亿参数 MoE、多模态（VLM）或视频生成（Diffusion/DiT）模型前，研发团队最常遇到三个高成本问题：**显存到底够不够放？哪种并行切分与 Prefill-Decode（`PD`）分离配比能满足 TTFT / TPOT 延迟约束？当前端到端耗时究竟卡在 Cube 算力、HBM 访存、HCCS/RoCE 通信还是 Host 下发气泡，距离芯片物理极限还有多大优化空间？**

`mindie_agent.sim`（CLI 入口 `mindie sim` / `mindie-agent sim`）是面向 AI 编程智能体与系统性能工程师的**运行时无关、第一性原理单主干因果性能模拟器**。它在**纯 CPU、零 `torch`/`torch_npu` 设备上下文、零真实权重加载、零物理 NPU 租约**的条件下，基于同一套离散事件引擎（`Engine`）与密封硬件原语表（`PrimitiveTable`），对算子、子图、整网前向、四阶段优化瀑布与全网格 SLA/PD 寻优进行确定性因果仿真。

---

## 1. 设计目标与五层因果性能仿真管线

`mindie_agent.sim` 摒弃按模型名称硬编码经验系数或用端到端延迟反向拟合算子参数的黑盒做法，将性能建模严格拆分为三个正交维度：
1. **结构保真（Structural Fidelity）**：完整保留原生模型层序 `0..L-1`（含投机解码 Draft 层与异构混合层）、张量逻辑与物理形状/步长/存储格式、实际控制流拷贝、算子 C-ABI 绑定、多流事件依赖以及片上存储容量（`L1 Buffer` / `L0A` / `L0B` / `L0C` / `UB` / `L2 Cache`）。
2. **因果时序（Causal Timing）**：所有硬件执行单元、访存通道与跨卡链路在同一离散事件时钟上按真实前驱依赖与资源争用推进，支持在快速筛选与细粒度分核流水（`OwnerScheduleSpec`）之间按需切换。
3. **校准与盲测解耦（Calibration vs. Blind Generalization）**：无实测数据时直接按硬件标称规格运行机理模型；接入经过托管验签的实测校准包时仅更新声明域内的硬件原语服务速率，并在独立盲测集上检验跨形状与跨拓扑泛化精度。

Stage E 提供三个准入平面。平面 1 默认为 `CERTIFIED_SHIPPING`。封存的五元组账本绑定模型家族与检查点指纹、生效的量化类别、硬件 SKU、推理栈与 CANN 版本，以及经过验证的工作负载范围。显式使用 `UNCERTIFIED_STRUCTURAL_PROBE` 时，结果带有独立的溯源标记。已归档的 A2 不参与交付认证。

平面 2 通过 `ideal-target` 建模硬件原语包络，输出 `THEORETICAL_UPPER_BOUND`。使用 `mindie sim headroom` 可比较同一工作负载在交付栈和理想目标上的耗时，并查看屋顶线理论下界。交付证据尚未齐备时，可传入 `--admission-mode uncertified_structural_probe` 进行结构探测对比。

平面 3 将接入缺口记录为 `DIAGNOSTIC_UNSEALED`。执行和导出入口均拒绝该溯源类型。开发者闭环技能说明了如何采集指定范围内的证据并审计拟发布的账本。

### 1.1 五层因果性能仿真管线与推理栈防火墙

所有 CLI 子命令（`report`、`solve`、`export`、`matrix`）与 Python SDK 入口均通过**统一因果预测主干（Prediction Spine）**一次性冻结不可变场景契约，随后沿自底向上的**五层因果性能仿真管线**单向推进：

```mermaid
flowchart LR
    subgraph L_IN["输入与推理栈适配层"]
        CFG["模型架构与流式量化描述 (56 个内置模型 + 5 类工作负载画像 + safetensors / ModelSlim)"]
        HW["昇腾硬件规格与密封原语表 (A2 / A3 双 Die / A5 + 自定义派生 SKU)"]
        STK["可插拔推理引擎栈 (RuntimeStackAdapter: vllm-ascend / diffusion-native / ideal-target / raw-eager)"]
    end

    SPINE["统一因果预测主干 (Prediction Spine: 冻结场景契约与物理执行计划)"]

    subgraph PIPELINE["五层因果性能仿真管线"]
        STAGE1["第 1 层: 硬件原语与四级互联 (Cube / Vector / MTE / HBM / SIO / HCCS / RoCE)"]
        STAGE2["第 2 层: Track A 算子降阶 (前端逻辑图、Hub ABI 解析与 L3 叶子算子)"]
        STAGE3["第 3 层: 子图融合与并行切分 (TP / DP / EP / PP / CP / SP 与多流重叠)"]
        STAGE4["第 4 层: 整网前向与逐 Die 显存账本 (0..L-1 原生层 + ResidentMemoryReceipt)"]
        STAGE5["第 5 层: 服务负载与 SLA/PD 寻优 (混部 / PD 分离队列 + 四阶优化瀑布 + L* 下界)"]
        STAGE1 --> STAGE2 --> STAGE3 --> STAGE4 --> STAGE5
    end

    subgraph OUT["纯只读多格式交付物 (零二次计算)"]
        XLSX["双语对账工作簿 (.xlsx) & 离线交互式看板 (.html)"]
        TRC["msprof 兼容时间线 (trace_view.json) & 基准测试计划"]
        BRF["智能体紧凑决策简报 (agent_brief.json)"]
    end

    CFG --> SPINE
    HW --> SPINE
    STK --> SPINE
    SPINE --> STAGE1
    STAGE5 --> XLSX
    STAGE5 --> TRC
    STAGE5 --> BRF
```

- **核心物理层与外部推理栈严格隔离（控制反转防火墙）**：核心仿真层仅表达通用计算图、张量切分代数与达芬奇硬件机理，绝不硬编码特定推理框架的环境变量或参数互斥逻辑；所有框架专属行为全部封装在 `mindie_agent/sim/stacks/` 的 `RuntimeStackAdapter` 插件中。

---

## 2. 达芬奇硬件原语、片上存储与四级互联建模

### 2.1 单一硬件原语速率真源（`PrimitiveTable`）

全模拟器仅维护唯一一份硬件原语容量与速率真源 `mindie_agent/sim/primitives/schema.py:PrimitiveTable`（由架构门禁禁止在外部定义平行的硬件速率表结构），随包内置 `Ascend 910B (A2)`、`Ascend 910C (A3)`（含双 Die 封装变体）与 `Ascend 950DT (A5)` 密封原语资产（`_data/primitives/*.json` 与 `_data/profiles/ascend.json`），同时支持通过 `custom_hardware.py` 与 `--aic-count` / `--aiv-count` / `--hardware-derivation` 从架构模板按核数协同缩放 HBM 频带与 AIC 算力峰值派生新型硬件规格：

- **多流水线并发与共享约束**：精细建模 `Cube`（矩阵乘）、`Vector`（向量计算）、`MTE1` / `MTE2` / `MTE3`（各级搬运单元）、`Fixpipe`（累加器量化回写）、`Scalar`、`AICPU`、`SDMA` 以及 `STARS` 硬件描述符发射队列（首包唤醒开销与最小执行下限分离）。通过 `Device.service_modes` 将寄存器发射槽位或片上拷贝归并至真实物理单元，防止把共享向量单元误算作无限并行资源。
- **片上存储与方向感知 L2 驻留模型**：完整追踪 `L1 Buffer`、`L0A`、`L0B`、`L0C`、`UB` 容量上界与尾块面板（Tail Panel）利用率；在 `prediction/runtime/{memory_physics,l2_residency,engine_submit}.py` 中按 `(die, allocation, version, sector_interval)` 区间集合精确结算读写方向的 `L2 Cache` 命中与驱逐，仅在前驱完成且证实发生暴露冷读缺失时计入首行 HBM 往返延迟（RTT）。
- **主机侧 PCIe / Root Complex 卸载建模**：针对权重预取、KV 池化卸载与 `Engram` 词表访存，`offload/policy.py` 独立追踪单 Die 主机 DMA 速率与共享 `RootComplexKey` 总线带宽上限，区分双工 `H2D` / `D2H` 物理峰值与校准服务速率。

### 2.2 四级物理互联与精确分片集合通信

分布式通信建模覆盖昇腾集群完整的四级物理拓扑：封装内双 Die 互联（`SIO`）、节点内高速互联（`HCCS` / `HCCS_SW` / PCIe）、超节点直连网络（`SuperPoD` / UB-Direct）以及跨机 RDMA 网络（`RoCE`）：
1. **精确商余分片与单次封包（`schema/parallel.py`）**：`AxisPartition` 与 `TensorShardingSpec` 将切分轴精确绑定到张量逻辑维度，`derive_reshard` 基于整除商余区间（`divmod`）与二维转置矩形交集计算每个 Rank 的真实字节载荷，支持专家并行（`EP`）非对称路由流量。
2. **多算法轮次级因果通信（`prediction/collectives/`）**：支持 `ring`、双向 `double_ring`、`halving_doubling`、`tree`、`hierarchical_2d` 与 `direct` 等通信算法，保留有序通信域 Rank 排列与选定网卡轨道（`rail_id`），输出统一的物理通信传输回执，严格区分物理链路峰值容量与实测有效吞吐。

---

## 3. 模型与算子目录、量化契约与可插拔推理栈

### 3.1 56 个内置模型架构、工作负载会话画像与流式量化解析

`mindie_agent/sim/catalog/` 与 `_data/model_configs/*.json` 原生覆盖 **56 个内置目录模型**（`46` 份随包 JSON 架构配置 + `10` 个精选权重档案，涵盖 `53` 个自回归 LLM/VLM、`1` 个 DiT 扩散模型与 `2` 个独立 Draft 模型，包括 `DeepSeek-V3.2`、`Qwen3/3.5/3.6/3.8`、`Kimi-K2.5`、`GLM-4.5`、`Llama-3.1`、`MiniMax-M2` 等），并配套 `_data/workloads/*.json` 中的 **5 类真实会话工作负载画像**（`agentx`、`code_agent`、`long_context_rag`、`reasoning_r1`、`sharegpt`）与结构化前缀缓存会话建模（替代已退役的标量 `--prefix-hit-rate` 参数），无需加载模型权重即可从 `config.json` 与量化描述文件构建完整计算图：
- **注意力与序列状态机制**：标准 MHA / GQA / 滑动窗口注意力、多头潜在注意力（`MLA` 与吸收态 Paged-MLA）、动态稀疏闪电索引器（`DSA` Lightning Indexer）、线性注意力与循环状态机（`GDN` / `KDA`）、预填充上下文并行（`PCP`，`--pcp`）以及 `mHC` 超连接残差；
- **前馈、稀疏与多模态组件**：稠密 MLP、细粒度路由 `MoE`（含共享专家重叠与专家负载均衡映射）、`Engram` 记忆模块、多词元预测投机头（`MTP` `--mtp-tokens`、EAGLE / N-gram，含 A5 投机解码支持）以及视觉编码塔（ViT）与扩散去噪时间步（DiT）；
- **有界内存流式量化契约（`CheckpointQuantMap`）**：流式读取超过 `50 MiB` 的 ModelSlim `quant_model_description*.json` 与 HuggingFace 原生 `quantization_config`（支持 `BF16`、`FP16`、`W8A8`、`FP8`、`MXFP8`、`MXFP4`、`W4A8`、`FlatQuant`、`AWQ`、`GPTQ` 等及逐层/逐专家精度例外）；遇到未知量化标签立即显式报错（`ModelingError`），严禁静默回退至浮点精度。

### 3.2 算子目录、CANN ABI 矩阵与推理栈插件

- **昇腾原生算子族与源码溯源**：`prediction/operators/` 下辖 20 余个治理算子族（`attention`、`mla`、`paged_mla`、`mla_prolog`、`sparse_indexer`、`linear_attention`、`kda`、`recurrent`、`matrix`、`mx_quant_matrix`、`grouped_moe`、`moe_routing`、`moe_transport`、`mc2`、`collectives`、`hyper_connections`、`diffusion`、`rotary`、`causal_conv`、`sharedkv`、`vector`）及 `templates/`（CATLASS 周期波折叠、TileLang / AscendC 核函数公式模板）。每个算子绑定三代密封 CANN ABI 矩阵（`_data/abi/cann_abi_matrix_{a2,a3,a5}.json`）与上游源码引用（`SourceRef`）；对尚未建模的硬件特性显式返回结构化能力缺口（`CapabilityGap` / `UnmodeledCapabilityError`），绝不编造虚假耗时。
- **四款内置可插拔推理栈（`stacks/`）**：
  - **`vllm-ascend`**：LLM / VLM 默认生产推理栈，封装算子融合、投机解码、`ACLGraph` 捕获分桶规则（`CaptureBucketRule`）、逐层索引页大小（`CacheStateABI.kernel_block_size` 与分配器 `kv_block_size` 解耦）以及启动脚本解析/生成编解码器（`--from-script`，经 `STACK_HOOKS` 规范化 `FULL_DECODE_ONLY` 配置并安全加载用户主目录下的本地 HuggingFace 权重，同时在全部输出与错误路径中将私有路径脱敏为 `<redacted>`）；
  - **`diffusion-native`**：扩散生成模型（DiT）默认推理栈，建模去噪时间步、VAE 编解码与条件分支，绝不混入自回归 KV Cache 假设；
  - **`ideal-target`**：遵守盘上量化精度边界的硬件可实现理想融合参考栈；
  - **`raw-eager`**：无算子融合、无图捕获的逐算子 Eager 基线栈。

### 3.3 Track A 单一执行核心

`prediction/frontend/` 中的前端构建器组装逻辑图（`LogicalModelGraph`）。`hub/lowering.py` 生成物理算子执行计划，`hub/abi_resolver.py` 解析 CANN ABI，`hub/leaf_registry.py` 将计划绑定到 L3 叶子算子实现。`prediction/operators/` 下的叶子包包含 51 个 Python 模块，其设计职责是根据类型化输入进行纯算子建模。`hub/evaluator.py` 将降阶后的叶子程序提交给 `prediction/runtime/engine.py` 中的离散事件引擎 `Engine`。

Wave 4B 退役了 Track B 算子外壳和三个旧注册表（`prediction/operators/registry.py`、`prediction/operators/diffusion/registry.py` 和 `prediction/physical_recipe_registry.py`），并将 `prediction/program/implementation_registry.py` 重构为 L4 前端绑定表 `prediction/frontend/software_bindings.py`。`prediction/execution/` 下的五个文件中，`runner.py`、`lazy_submit.py`、`lazy_dag.py` 和 `state.py` 已退役，`split_barrier.py` 已迁至 `prediction/runtime/split_barrier.py`。`AG015-B` 以 `hub/leaf_registry.py:_DEFAULT_DESCRIPTORS` 为叶子算子可达性校验的见证根。

---

## 4. 离散事件因果引擎与 C11 原生加速（`engine-arena/2`）

### 4.1 有限窗口离散事件引擎与逐 Die 显存账本

Track A 求值器将降阶后的程序提交给 `mindie_agent/sim/prediction/runtime/engine.py`。引擎在保持 $O(\text{活跃任务} + \text{活跃流水窗口} + \text{在途请求})$ 有界内存的前提下执行高精度离散事件推进：
- **延迟展开与窗口流控**：待执行算子仅保留图级前驱依赖，直至输入就绪且满足发射条件时才展开核内多阶段流水（`PipelineProgram`），休眠模型层不占用冗余流水状态；
- **逐 Die 驻留显存峰值账本（`ResidentMemoryLedger`）**：从矩阵维度、量化格式与并行归属精确推导权重显存，结合逐层异构 KV / 循环状态缓存、图捕获池、通信缓冲与瞬态算子工作区，生成带确定性 `allocation_digest` 的 `ResidentMemoryReceipt`（区分 `usable`、`current_live`、`reclaimable` 与同时并存峰值 `historical_peak`），在任何网格寻优前先行拦截 OOM 不可行方案。

### 4.2 零外部依赖 C11 竞技场加速器（ABI v2）

在进行跨并行度全网格扫描、长序列队列回放或多目标 Pareto 寻优时，纯解释器循环容易成为吞吐瓶颈。`prediction/runtime/` 内置了纯标准 C11 原生加速库（`_engine_accel.c` 与 `_engine_accel_{abi,core,coupled,rates,submit,terms}.h`，ABI 契约版本 `ABI_VERSION = 2` / `engine-arena/2`）：
- **二进制浮点一致性校验**：加载时执行 `msim_abi_probe` 黄金探针校验结构体布局与 IEEE-754 `binary64` 精度，确保 C11 加速路径与纯 Python 参考引擎保持严格数值一致；
- **20–60× 网格寻优加速与受控优雅回退**：可通过 `mindie sim build-accel` 或按需自动编译启用（`mindie sim doctor --no-compile` 可执行零编译只读就绪检查）；若目标主机未安装 C 编译器，系统自动回退至纯 Python 引擎并在结果回执中显式记录结构化 `DegradedReason`，功能 100% 可用且绝不静默掩盖运行模式差异。

### 4.3 主机算力预检准入、有界并发池（`BoundedMapPool` v2）与零污染心跳

为防止大规模拓扑寻优在轻薄开发机（如 16 GiB 内存笔记本或未编译 C11 加速的终端）上耗尽内存、触发 Swap 抖动或中断后遗留孤儿进程，仿真执行层强制贯彻三道主机安全防护：

1. **预检耗时准入（Pre-Flight ETA Admission，`runtime_advisor.py`）**：派发多候选网格（`solve`、`sweep`、`sla`、`matrix`、`export`、`compare-skus` 与 `workflow model-ceiling`）前，纯标准库实时探测 cgroup v1/v2 可用核数、空闲物理内存、Swap / Windows 提交负载压力（`ok` / `elevated` / `critical`）以及 C11 原生步探针状态（`c11_active`）。当未启用 C11 或受限主机预估本地耗时超过 `120 s`（或压力进入 `critical` 态且候选数 `> 1`）时，快速阻断并返回退出码 `3`、`status: "local_compute_insufficient"`、`decision: "offload_recommended"` 及四条可执行指引（`--target auto` 远端卸载、`mindie sim build-accel` 编译加速、收窄搜索空间、或显式传入 `--allow-slow-local` / `--budget-s <秒>` / `MINDIE_SIM_BUDGET_S`）。
2. **`BoundedMapPool` v2 有界内存与跨三端 `<= 2 s` 零孤儿清理（`sweep/mapreduce.py`）**：每个工作流严格维护单个扁平工作进程池（零嵌套子池），并发数受 `min(cpu, ram_budget_workers, tasks, 32)` 约束——`<= 16 GiB` 内存主机自动封顶至 `<= 2` 并发并按 `16` 任务/子进程周期回收内存（大内存主机 `32`），Swap 利用率达 `>= 80%` 或 `>= 4 GiB` 时自动限流。借助三端原生父进程退出监控机制——**macOS `kqueue`（`KQ_FILTER_PROC` / `NOTE_EXIT`）**、**Windows 嵌套 Win32 Job Object（`KILL_ON_JOB_CLOSE`）+ `OpenProcess`/`WaitForSingleObject`** 与 **Linux `PR_SET_PDEATHSIG(SIGKILL)` + `pidfd_open`（含 `SYS_pidfd_open=434` 原生系统调用兜底）**——收到 `SIGINT`/`SIGTERM` 或父进程异常终止后 **`<= 2 s`** 内彻底清理全部子进程，确保 **`0` 孤儿进程残留**。
3. **纯 `stderr` 进度心跳帧（`mindie-sim-heartbeat/1`）**：执行期按固定节拍仅向 `stderr` 输出结构化心跳帧（含 `stage`、`completed`、`total`、`elapsed_s`、`eta_s`、`active_workers`、`rss_mb`、`c11_active`；可用 `--quiet` 或 `MINDIE_DFX_HEARTBEAT=0` 关闭），严格保证 `stdout` 在 `--json` / `--stdout-only` 模式下保持 **`0` 杂散字节污染**；通过 MCP `mindie_workflow` 调用且传入 `_meta.progressToken` 时自动桥接为标准 `notifications/progress`。

---

## 5. 实测校准、五桶暴露归因与 Profiling 对账闭环

`mindie_agent.sim` 与 `mindie_agent.profiler` 虽然在代码包层面严格物理隔离，但通过共享契约形成了完整的**仿真 <-> 实测对账飞轮**：

1. **受托管验签的用户空间校准包（`calibration/` & `contracts/calibration_custody.py`）**：通过 `mindie workflow calibrate-stack` 采集目标芯片与软件栈的微基准与通信曲线后，校准产物保存在用户数据目录（`$MINDIE_DATA_HOME/calibrations/`，绝不篡改安装包内只读 `_data/` 密封表）。加载时严格校验目标芯片架构、文件哈希与互联资质；跨芯片误套校准包默认直接阻断（退出码 `2`）。
2. **统一实测对账与五桶暴露份额评估（`reconciliation/`）**：集成桥接层调用 profiler 的算子、层、通信和 Host 气泡对账引擎，将 `EvaluatedOriginReceipt` 与实测 `msprof` 采集证据在同一时钟与采样窗口下逐项比对：
   - **五桶暴露时间份额对齐（`FiveBucketShareParity`）**：同时核验 `cube`（矩阵计算）、`vector`（向量计算）、`hbm`（显存带宽暴露）、`comm`（跨卡通信暴露）与 `host`（主机侧调度气泡）五类暴露耗时占比偏差；
   - **有符号反事实增量检验（`CounterfactualDeltaVerdict`）**：检验开启某项融合、量化或并行改动前后，仿真预测增益方向与幅度是否同真机 AB 对照实验一致；
   - **拓扑排序一致性（`TopologyRankVerdict`）**：验证多组候选并行配置在仿真器中的优劣排序与实机压测排序高度一致，确保容量规划决策可靠。

---

## 6. 显式四形态部署、SLA/PD 帕累托寻优与理论下界证明

### 6.1 显式四形态部署契约（拒绝模糊猜测）

为彻底根除将分离解码池误当混部评估或把缺省 TTFT 静默替换成任意常数的隐患，`schema/scenario.py` 强制要求每次容量求解或出表显式绑定以下四种部署形态之一：

| `--deployment-mode` | 物理资源池形态 | `tpot_slo_ms`（Decode 约束） | `ttft_slo_ms`（Prefill 约束） | 形态专属校验规则 |
| --- | --- | --- | --- | --- |
| **`colocated`** | 单池混部（同池处理 Prefill 与 Decode） | **必填** | 可选（省略则保持显式无约束） | 拒绝传入分离态专用的 KV 传输或预热状态假设 |
| **`pd_disaggregated`** | 独立 Prefill 池 + 独立 Decode 池联合寻优 | **必填** | 可选（省略则保持显式无约束） | 建模跨池物理 `PDConnector` 传输、目标池缓存预留与并发反压，自动搜索最优 P:D 卡数配比 |
| **`pd_prefill`** | 纯 Prefill 实例池 | **禁止传入**（显式报错拦截） | **必填** | 仅评估首词延迟与吞吐边界，不伪造 Decode 指标 |
| **`pd_decode`** | 纯 Decode 实例池 | **必填** | **禁止传入**（显式报错拦截） | 必须显式声明 `ReadyStateAssumption`（HBM 预置或 DRAM/SSD 池化恢复带宽） |

### 6.2 四阶段优化瀑布、原始对偶物理下界（`L*`）与软硬协同建议

- **四阶段三归属因果优化瀑布（`optimization/ladder.py`）**：在同一引擎上沿 `基线图 (Before) -> 配置调优图 (ops_config) -> 框架改写图 (framework_python) -> 算子精调图 (kernel_dev_tune)` 逐步归因每项改动的真实端到端收益，并在每次内存布局变化时重新计算 `ResidentMemoryReceipt` 摘要。
- **独立理论物理下界证明（`rewrite/dual_cert.py` & `optimization/dual_bound.py`）**：严格基于 `PrimitiveTable` 计算算子级（`current_op`）与降维前全局级（`global_pre_lowering`）理论物理下界 `L*`（涵盖方向感知必选 HBM 扇区并集、主机 `HostStaging` 必选传输与不可避免的跨卡通信割集）。`DualTrackBoundSummary` 清晰拆分“当前仿真耗时与理论物理极限的差距”以及“融合/算子调优可回收的空间”。
- **可执行软硬协同机会卡（`optimization/codesign.py`）**：自动识别超大子图融合（`MegaFusionBound`）、空间换时间策略（循环状态快照环、吸收态投影、激活重计算）与跨层卸载机会，生成面向 `TileLang / AscendC / Catlass` 算子研发的结构化优化建议。

---

## 7. 纯只读多格式导出管线与 CLI / SDK 入口

`mindie_agent/sim/export/` 严格遵守**纯只读投影铁律**（由静态架构门禁强制禁止在导出层进行二次物理重算、Roofline 补算或隐藏重跑），仅消费已密封的计算回执生成面向人类专家与 AI 智能体的多维交付物：

| 交付产物 / 接口 | 目标受众 | 内容与工程特性 |
| --- | --- | --- |
| **双语对比工作簿（`*_en.xlsx` & `*_zh.xlsx`）** | 性能与容量架构师 | 通过 `--lang both\|en\|zh`（默认 `both`）生成的零依赖 ECMA-376 多工作表工作簿，覆盖 7 张标准工作表（`Summary & Ceiling`、`Kernel Breakdown & Regions`、`HBM & KV Memory`、`Pending & Provenance`、`Reconciliation_msprof`、`SLA Concurrency Ramp`、`Per-Op Trajectory & ABI`），所有公式单元格均预填确定性缓存值，离线打开零报错 |
| **零外网依赖交互式看板（`.html`）** | 研发团队评审 | 单文件离线可视化工作台，内置 7 大交互视图（L1/L2 暴露耗时、5 级性能上限瀑布、昇腾对数 Roofline、逐 Die 显存与并发墙、多流调度与子图区、SLA 并发爬坡曲线与算子轨迹），零外部 CDN 脚本请求，完美适配企业内网 |
| **双层时间线追踪（2-Tier `trace_view.json`）** | 算子与调度调优工程师 | 兼容 `msprof` / Perfetto 的双层因果时间线（严格 `< 25 MB`）：**Tier-A** 呈现 Host/CANN 下发、Ascend 硬件计算、HCCL/SDMA/AICPU 服务、Subgraph MSTX 掩盖与硬件计数器；**Tier-B** 细粒度展开达芬奇核内流水轨（`AICube` / `AIVec` / `MTE1–3` / `Fixpipe` / `Scalar`） |
| **智能体决策简报（`agent_brief.json`）** | **AI 编程智能体** | 紧凑结构化 JSON 摘要（`< 8 KB`），直出最优并行方案、四维效率指标（`Cube_MFU / Vec_MFU / MBU / Link_Util`）与优先级调优动作；MCP 侧超 `8,192 B` 回复自动落盘并可通过 `read_artifact` 按 `4,096 B` 分片经 SHA-256 校验读取 |
| **原子代际发布与零落盘模式** | 自动化流水线与只读调用 | 默认先在临时目录渲染、验证完整性并 `fsync`，再经 `.runs/<run_id>/` 与 `artifact_manifest.json`（`mindie-sim.artifact-set/1`）原子推进指针；显式传入 `--stdout-only` 时严禁任何落盘或溢出写入，仅向 `stdout` 输出 `<= 16,384 B` 的 `mindie.result/1` 信封 |
| **多模型算子矩阵与基准包（`matrix`）** | 算子库与评测团队 | 跨模型算子覆盖矩阵与去重后的 `bench-plan/2` 标准微基准测试规格 |

### 常用 CLI 与 Python SDK 入口速查

```bash
# 1. 查看快速上手示例与内置硬件/模型/量化目录
mindie sim quickstart
mindie sim catalog --hardware

# 2. 一键完成部署配比求解并双语原子导出 *_en.xlsx + *_zh.xlsx + .html + 2-Tier trace_view.json + agent_brief.json
mindie sim report --model qwen3-32b --hardware a3 --num-devices 8 --context 32k --deployment-mode colocated --tpot-ms 25 --lang both --out-dir ./sim_out

# 3. 只读零落盘求解并设定耗时预算（stdout 保持纯 JSON，心跳仅输出至 stderr）
mindie sim solve --model qwen3-8b --hardware a3 --deployment-mode colocated --tpot-slo-ms 25 --budget-s 60 --stdout-only

# 4. 直接解析现有推理启动脚本进行瓶颈诊断与优化推演
mindie sim report --from-script ./serve.sh --hardware a3 --deployment-mode colocated --out-dir ./sim_from_script
```

在 Python 代码中可直接通过 `mindie_agent.sim.api` 调用强类型接口（如 `compose_case`、`evaluate_step`、`evaluate_service`、`optimize_ladder`、`solve_deployment`、`solve_sla`、`sweep_topology`、`certify_global_pre_lowering_bound` 与 `build_export_bundle`）。

---

## 8. 架构与文档双向同构清单（`AG015-A`）

`scripts/ci/sim/check_arch_governance.py` 中的 `AG015-A` 要求每个受管仿真文件（`.py`、`.c`、`.h` 或 `.json`）归属唯一子系统。清单中的 16 个子系统 ID 和允许依赖边（`allowed_edges`）须与图中的实线节点和箭头一致。箭头从导入方指向被导入方，每条跨子系统的运行时导入都须由清单授权。中英文版共用同一份 JSON 清单与依赖图。

Sim 预门禁检查完整的模块导入有向无环图（DAG），并强制执行 L3 叶子模块的严格纯度约束。门禁要求 Hub 组和叶子组的成环强连通分量（SCC）均为零。运行 `python3 scripts/ci/check_sim_hub_dag.py --phase all --strict-leaf-purity` 可独立执行同一检查。

### L0 IR 与全量类型化

- `ir/op_semantics.py` 将 `OpAlgebraicSemantics` 定义为包含 12 个分支的封闭联合类型。`ir/leaf_specs.py` 中的 `AicpuCommKernelSpec` 是封闭联合类型 `LeafKernelSpec` 的第 12 个独立变体。
- `ir/window_lag.py` 定义 `TransferOffloadSemantics` 和 `PositiveLagWindowSpec`，用四条公理规定正滞后窗口的信用额度与切割约束。
- `ir/bindings.py` 定义带 `$slot`、`$f64`、`$tuple` 和 `$type` 标签的双射线格式编解码器 `sim.canonical_wire/2`。静态门禁 `TT09_CODEC_BIJECTION` 检查线格式标记，并要求 `canonical_fields()` 无条件输出数据类声明及继承的字段。`ir/` 禁止使用 `compare=False`，`schema/` 则要求覆盖参与相等性比较的字段。
- `ir/comm_group_algebra.py` 定义按 `("tp", "pcp", "pp", "dp")` 排列的混合进制 Rank 格有序纤维。细粒度 TP 校验会拒绝跨流水线阶段的通信组。
- `ir/subgraph_conservation.py` 定义 L0 的 `SemanticWorkItem`、`SubgraphDemandLedger` 和 `SubgraphConservationReceipt` 契约。计算工作量和缩放字节的正需求必须由内核声明与叶级执行供给共同满足。
- `catalog/subgraph_obligations.py` 遵循 D1 隔离约束，独立推导子图需求。MXFP `E8M0` 使用分片前的全局缩放盒计量，每个缩放盒覆盖到的缩放对均按完整的一对计入。
- `ir/graph_rewriter.py` 提供面向 `LogicalOpNode` 与 `LogicalModelGraph` 的受控 def-use SSA 改写原语（`replace_all_uses_with`、`replace_subgraph`、`rewire_port_contract`），在前端变换与融合见证中保持拓扑序、端口与状态归属不变式。

<!-- ag015:architecture-manifest:start -->
```json
{
  "schema": "mindie-sim.ag015-architecture-manifest/1",
  "bilingual_mirror_required": true,
  "subsystems": [
    {
      "id": "L0_SCHEMA",
      "layer": "L0",
      "interface": "ir/stack_protocol.py declares stack hooks. ir/total_values.py owns total values. schema/json_wire.py and schema/overrides.py own JSON and overrides at ingress.",
      "selectors": [
        "mindie_agent/sim/schema/**",
        "mindie_agent/sim/_data/certification/*.json",
        "mindie_agent/sim/coverage/**",
        "mindie_agent/sim/ir/**"
      ],
      "allowed_edges": []
    },
    {
      "id": "L1_WORKLOAD",
      "layer": "L1",
      "selectors": [
        "mindie_agent/sim/workload/**",
        "mindie_agent/sim/_data/workloads/*.json"
      ],
      "allowed_edges": [
        "L0_SCHEMA"
      ]
    },
    {
      "id": "L1_HW_PRIM_ABI",
      "layer": "L1",
      "selectors": [
        "mindie_agent/sim/backends/**",
        "mindie_agent/sim/primitives/**",
        "mindie_agent/sim/hardware_derivation.py",
        "mindie_agent/sim/_data/abi/*.json",
        "mindie_agent/sim/_data/primitives/*.json",
        "mindie_agent/sim/_data/profiles/*.json"
      ],
      "allowed_edges": [
        "L0_SCHEMA"
      ]
    },
    {
      "id": "L1_CATALOG",
      "layer": "L1",
      "selectors": [
        "mindie_agent/sim/catalog/**",
        "mindie_agent/sim/model_catalog.py",
        "mindie_agent/sim/_data/model_configs/*.json",
        "mindie_agent/sim/_data/checkpoints/*.json"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI"
      ]
    },
    {
      "id": "L3_TEMPLATES",
      "layer": "L3",
      "selectors": [
        "mindie_agent/sim/templates/**"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L2_ENGINE_RUNTIME",
        "L2_PROGRAM_SCHED"
      ]
    },
    {
      "id": "L2_ENGINE_RUNTIME",
      "layer": "L2",
      "selectors": [
        "mindie_agent/sim/prediction/runtime/**",
        "mindie_agent/sim/prediction/engine_periodic/**",
        "mindie_agent/sim/prediction/execution/capture_barriers.py",
        "mindie_agent/sim/prediction/engine.py",
        "mindie_agent/sim/prediction/graph.py",
        "mindie_agent/sim/prediction/network/exposed_breakdown.py",
        "mindie_agent/sim/prediction/network/exposed_program.py",
        "mindie_agent/sim/prediction/network/metrics.py",
        "mindie_agent/sim/prediction/network/resource_attribution.py",
        "mindie_agent/sim/prediction/network/step_metrics.py",
        "mindie_agent/sim/prediction/network/unmodeled_gate.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L2_PROGRAM_SCHED",
        "L5A_COMPOSE_REWRITE",
        "L3_OPERATORS_SHARDING"
      ]
    },
    {
      "id": "L2_PROGRAM_SCHED",
      "layer": "L2",
      "selectors": [
        "mindie_agent/sim/prediction/program/**",
        "mindie_agent/sim/prediction/scheduling/**",
        "mindie_agent/sim/prediction/values/**",
        "mindie_agent/sim/prediction/mechanism.py",
        "mindie_agent/sim/prediction/native_binding.py",
        "mindie_agent/sim/prediction/physical_recipe_base.py",
        "mindie_agent/sim/prediction/results.py",
        "mindie_agent/sim/prediction/streams.py",
        "mindie_agent/sim/prediction/tensors.py",
        "mindie_agent/sim/prediction/lowering.py",
        "mindie_agent/sim/prediction/ssa_builder.py",
        "mindie_agent/sim/prediction/structure_groups.py",
        "mindie_agent/sim/prediction/fusion_regions.py",
        "mindie_agent/sim/prediction/ownership.py",
        "mindie_agent/sim/prediction/projections.py",
        "mindie_agent/sim/prediction/rewrite_mhc_rules.py",
        "mindie_agent/sim/prediction/transactions.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L2_ENGINE_RUNTIME",
        "L2_COLLECTIVES",
        "L2_HUB_RESOLVERS",
        "L4_HUB_SPINE"
      ]
    },
    {
      "id": "L2_COLLECTIVES",
      "layer": "L2",
      "selectors": [
        "mindie_agent/sim/prediction/collectives/**",
        "mindie_agent/sim/prediction/communication.py",
        "mindie_agent/sim/prediction/topology.py",
        "mindie_agent/sim/prediction/sharding/local_tp.py",
        "mindie_agent/sim/prediction/sharding/routing.py",
        "mindie_agent/sim/prediction/sharding/sequence_parallel.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L2_ENGINE_RUNTIME",
        "L2_PROGRAM_SCHED"
      ]
    },
    {
      "id": "L2_CAPACITY_OFFLOAD",
      "layer": "L2",
      "selectors": [
        "mindie_agent/sim/prediction/capacity/**",
        "mindie_agent/sim/prediction/cache_path/**",
        "mindie_agent/sim/prediction/cache_execution/**",
        "mindie_agent/sim/prediction/offload/**",
        "mindie_agent/sim/prediction/cache_representation.py",
        "mindie_agent/sim/prediction/memory_traffic.py",
        "mindie_agent/sim/prediction/prefix_reads.py",
        "mindie_agent/sim/prediction/memory_accounting.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_CATALOG",
        "L2_ENGINE_RUNTIME",
        "L2_PROGRAM_SCHED",
        "L2_COLLECTIVES",
        "L3_OPERATORS_SHARDING"
      ]
    },
    {
      "id": "L3_OPERATORS_SHARDING",
      "layer": "L3",
      "ep_transport": ["frontend/expert_parallelism.py", "frontend/expert_overlap.py", "frontend/moe_transport_builders.py"],
      "selectors": [
        "mindie_agent/sim/prediction/operators/**",
        "mindie_agent/sim/prediction/execution/__init__.py",
        "mindie_agent/sim/prediction/execution/cohort.py",
        "mindie_agent/sim/prediction/execution/cohort_launch.py",
        "mindie_agent/sim/prediction/execution/cohort_native.py",
        "mindie_agent/sim/prediction/execution/cohort_reuse.py",
        "mindie_agent/sim/prediction/execution/cohort_traffic.py",
        "mindie_agent/sim/prediction/execution/context.py",
        "mindie_agent/sim/prediction/execution/decode_probe.py",
        "mindie_agent/sim/prediction/execution/dispatch.py",
        "mindie_agent/sim/prediction/execution/layer_runs.py",
        "mindie_agent/sim/prediction/execution/operator_replay.py",
        "mindie_agent/sim/prediction/execution/rank_ledger.py",
        "mindie_agent/sim/prediction/execution/serving_io.py",
        "mindie_agent/sim/prediction/execution/streams.py",
        "mindie_agent/sim/prediction/execution/submission.py",
        "mindie_agent/sim/prediction/execution/weight_prefetch.py",
        "mindie_agent/sim/prediction/scheduler/**",
        "mindie_agent/sim/prediction/fusion/__init__.py",
        "mindie_agent/sim/prediction/fusion/bridge.py",
        "mindie_agent/sim/prediction/fusion/control_rewrite.py",
        "mindie_agent/sim/prediction/fusion/graph.py",
        "mindie_agent/sim/prediction/fusion/pool.py",
        "mindie_agent/sim/prediction/sharding/__init__.py",
        "mindie_agent/sim/prediction/sharding/context_parallel.py",
        "mindie_agent/sim/prediction/sharding/ffn_rules.py",
        "mindie_agent/sim/prediction/frontend/**",
        "mindie_agent/sim/prediction/disaggregated/**",
        "mindie_agent/sim/prediction/pd_connector/**",
        "mindie_agent/sim/prediction/__init__.py",
        "mindie_agent/sim/prediction/api.py",
        "mindie_agent/sim/prediction/body_defaults.py",
        "mindie_agent/sim/prediction/call_builders.py",
        "mindie_agent/sim/prediction/evaluation.py",
        "mindie_agent/sim/prediction/feedforward.py",
        "mindie_agent/sim/prediction/graph_analysis.py",
        "mindie_agent/sim/prediction/implementation_selection.py",
        "mindie_agent/sim/prediction/operator_analysis.py",
        "mindie_agent/sim/prediction/rewrite.py",
        "mindie_agent/sim/prediction/structure.py",
        "mindie_agent/sim/prediction/transforms.py",
        "mindie_agent/sim/prediction/network/__init__.py",
        "mindie_agent/sim/prediction/network/analysis.py",
        "mindie_agent/sim/prediction/network/attribution.py",
        "mindie_agent/sim/prediction/network/capacity_window.py",
        "mindie_agent/sim/prediction/network/cost.py",
        "mindie_agent/sim/prediction/network/peaks.py",
        "mindie_agent/sim/prediction/network/sla.py",
        "mindie_agent/sim/compose/operator_defaults.py",
        "mindie_agent/sim/prediction/body_evaluation.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L3_TEMPLATES",
        "L2_ENGINE_RUNTIME",
        "L2_PROGRAM_SCHED",
        "L2_COLLECTIVES",
        "L2_CAPACITY_OFFLOAD",
        "L5A_COMPOSE_REWRITE",
        "L2_HUB_RESOLVERS",
        "L4_HUB_SPINE"
      ]
    },
    {
      "id": "L4_STACKS",
      "layer": "L4",
      "bootstrap": "registry.py:register_stack_hooks owns discovery and wire.py owns legacy names",
      "selectors": [
        "mindie_agent/sim/stacks/**",
        "mindie_agent/sim/_data/stacks/*.json"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L5A_COMPOSE_REWRITE",
        "L2_HUB_RESOLVERS"
      ]
    },
    {
      "id": "L5A_COMPOSE_REWRITE",
      "layer": "L5a",
      "selectors": [
        "mindie_agent/sim/compose/__init__.py",
        "mindie_agent/sim/compose/inputs.py",
        "mindie_agent/sim/compose/runtime.py",
        "mindie_agent/sim/rewrite/**",
        "mindie_agent/sim/feature_mechanisms.py",
        "mindie_agent/sim/runtime_advisor.py",
        "mindie_agent/sim/sku_comparison.py",
        "mindie_agent/sim/custom_hardware.py",
        "mindie_agent/sim/compose/bindings.py",
        "mindie_agent/sim/compose/case.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L3_TEMPLATES",
        "L2_ENGINE_RUNTIME",
        "L2_PROGRAM_SCHED",
        "L2_CAPACITY_OFFLOAD",
        "L3_OPERATORS_SHARDING",
        "L5B_OPT_SOLVE_EXPORT_CLI",
        "L2_HUB_RESOLVERS",
        "L4_HUB_SPINE"
      ]
    },
    {
      "id": "L5B_OPT_SOLVE_EXPORT_CLI",
      "layer": "L5b",
      "selectors": [
        "mindie_agent/sim/optimization/**",
        "mindie_agent/sim/sweep/**",
        "mindie_agent/sim/solve.py",
        "mindie_agent/sim/reporting.py",
        "mindie_agent/sim/export/**",
        "mindie_agent/sim/cli/**",
        "mindie_agent/sim/public/**",
        "mindie_agent/sim/onboarding/**",
        "mindie_agent/sim/prediction/spine.py",
        "mindie_agent/sim/api.py",
        "mindie_agent/sim/dfx_trace.py",
        "mindie_agent/sim/__init__.py",
        "mindie_agent/sim/__main__.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_WORKLOAD",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L3_TEMPLATES",
        "L2_ENGINE_RUNTIME",
        "L2_PROGRAM_SCHED",
        "L2_COLLECTIVES",
        "L2_CAPACITY_OFFLOAD",
        "L3_OPERATORS_SHARDING",
        "L5A_COMPOSE_REWRITE",
        "L5_OBSERVATIONS_SSOT",
        "L2_HUB_RESOLVERS",
        "L4_HUB_SPINE"
      ]
    },
    {
      "id": "L5_OBSERVATIONS_SSOT",
      "layer": "L5b",
      "selectors": [
        "mindie_agent/sim/observations/**",
        "mindie_agent/sim/structure/**",
        "mindie_agent/sim/cohort_accuracy.py",
        "mindie_agent/sim/study.py",
        "mindie_agent/sim/calibration/**",
        "mindie_agent/sim/reconciliation/**",
        "mindie_agent/sim/compose/structure_subgraphs.py",
        "mindie_agent/sim/prediction/structure_graph.py",
        "mindie_agent/sim/prediction/structure_inputs.py",
        "mindie_agent/sim/prediction/structure_physical.py",
        "mindie_agent/sim/prediction/structure_scan.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L2_ENGINE_RUNTIME",
        "L2_PROGRAM_SCHED",
        "L2_COLLECTIVES",
        "L3_OPERATORS_SHARDING",
        "L5A_COMPOSE_REWRITE",
        "L5B_OPT_SOLVE_EXPORT_CLI",
        "L2_HUB_RESOLVERS",
        "L4_HUB_SPINE"
      ]
    },
    {
      "id": "L2_HUB_RESOLVERS",
      "layer": "L2",
      "selectors": [
        "mindie_agent/sim/hub/__init__.py",
        "mindie_agent/sim/hub/abi_resolver.py",
        "mindie_agent/sim/hub/feature_resolver.py",
        "mindie_agent/sim/hub/hardware_env.py",
        "mindie_agent/sim/hub/quant_resolver.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L5A_COMPOSE_REWRITE"
      ]
    },
    {
      "id": "L4_HUB_SPINE",
      "layer": "L4",
      "selectors": [
        "mindie_agent/sim/hub/evaluator.py",
        "mindie_agent/sim/hub/graph_rewrite.py",
        "mindie_agent/sim/hub/leaf_registry.py",
        "mindie_agent/sim/hub/lowering.py",
        "mindie_agent/sim/hub/roofline.py",
        "mindie_agent/sim/hub/spine.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L2_HUB_RESOLVERS",
        "L2_ENGINE_RUNTIME",
        "L2_PROGRAM_SCHED",
        "L2_COLLECTIVES",
        "L2_CAPACITY_OFFLOAD",
        "L3_OPERATORS_SHARDING",
        "L5B_OPT_SOLVE_EXPORT_CLI",
        "L5A_COMPOSE_REWRITE"
      ]
    }
  ]
}
```
<!-- ag015:architecture-manifest:end -->

### 分层子系统依赖图

```mermaid
flowchart TD
    L0_SCHEMA["L0_SCHEMA (L0)\nir/** (incl. ir/graph_rewriter.py), schema/** (incl. bench_matrix.py: CampaignCaseRecord cold_coverage_verified=False fail-closed default, CanonicalKernelKey, ReverseIndexEntry.occurrence_key), coverage/**\nServingStackAdapter and stack hooks (ir/stack_protocol.py), HardwareIngress, PhysicalRankMap, TensorPrecisionABI, CacheStateABI (kv_block_size + kernel_block_size), CaptureBucketRule (canonical mode/full/piecewise projection), StateSlotRef,\nSemanticRegion, ShardingIR (axis-bound AxisPartition/TensorShardingSpec, ReshardAction exact elems/packed width/per-axis intervals & transpose rect intersections + derive_reshard), commit_tokens_for_view (workload.py),\nDualTrackBoundSummary, PhysicalFeasibilityVerdict, ResolvedLayerGeometry, CANN 9.3"]

    L1_WORKLOAD["L1_WORKLOAD (L1)\nworkload/**, _data/workloads/*.json\nJoint session profiles and bounded token-count dataset ingress"]
    L1_HW_PRIM_ABI["L1_HW_PRIM_ABI (L1)\nbackends/**, primitives/**, hardware_derivation.py,\n_data/abi/*.json, _data/primitives/*.json, _data/profiles/*.json\nAscend + Neutral Primitives ONLY (0 NVIDIA/CUDA), Single PrimitiveTable SSOT (AG019), OperatorAbiValidator,\nprimitives/loader.py:resolve_gather_cold_bw (sealed P01_datacopy gather_v2_cold_surface), ascend_channels.py physical ceiling preserved separate from service overrides"]
    L1_CATALOG["L1_CATALOG (L1)\ncatalog/**, _data/model_configs/*.json, _data/checkpoints/*.json, model_catalog.py\nStreaming CheckpointQuantMap, curated_checkpoints.json, CacheStateABI Delegate, engram.py explicit transfer-mode binding (UVA vs pinned HostStaging),\npaired_sfa.py manager-block minimum, kernel-page divisibility & physical kernel-page ID expansion"]
    L3_TEMPLATES["L3_TEMPLATES (L3)\ntemplates/**\nFormulaKernelSpec, CATLASS/DSL Live+Static Periodic & Streaming Oracle, 216K/248K UB,\nCompact Row-Aligned Wave Repetition (fuse_region.py), dsl_catalog -> L0 commit_tokens_for_view (AG010)"]

    L2_ENGINE_RUNTIME["L2_ENGINE_RUNTIME (L2)\nprediction/{runtime,engine_periodic}/**, execution/capture_barriers.py, engine.py, graph.py + L2 metrics\nTrack A discrete-event Engine (Python and C11 ABI v2), EngineObserver,\nAdmissionMemoryView.{max,commit}_folded_read_periods, directional (die, alloc, ver, sector interval) admission preservation (retiring scalar ByteLedger ambiguity),\nAdmission-time exposed blocking cold read-miss first-line HBM RTT strictly in engine_submit.py (never warm hit/writeback), Exposed Metrics"]
    L2_PROGRAM_SCHED["L2_PROGRAM_SCHED (L2)\nprediction/program/**, scheduling, values, ssa_builder.py\nStreamOwners, LiveBufferSpec, RefillPipeline, PipelineProgram, Mechanism\nprediction/program/primitive_lowering.py lowers primitives including Sort32 and MrgSort4"]
    L2_COLLECTIVES["L2_COLLECTIVES (L2)\nprediction/collectives/**, sharding/{local_tp,routing,sequence_parallel}.py\nPhysical Directional Ports (host_solo:dir:dR), RootComplexKey, Uncapped Issuance,\nExact shard packing once, (owner, round) clockwise/reverse ring chunks, explicit rank-shard hierarchical_2d & selected-rail lookup,\nSingle JSON-safe physical invocation receipt (ordered communicator ranks in groups & invocation_id; sorted participants for set ops only; deduplicated per-source TX/RX/switch demands preserving pair-only traffic; dual physical directional ceiling vs matched service rate, zero P18 link-capacity overwrite/cross-scope fallback/unproven 280 GB/s cut; single boundary-matched startup publisher; ledger total_wire_bytes)"]
    L2_CAPACITY_OFFLOAD["L2_CAPACITY_OFFLOAD (L2)\nprediction/{capacity,cache_path,cache_execution,offload}/**\nResidentMemoryReceipt (current/reclaimable/peak + allocation_digest), Full-Duplex H2D/D2H,\noffload/policy.py:resolve_sku_host_dma_rates calibrated service rate & provenance separate from 64 GB/s physical die & RootComplexKey cuts"]

    L3_OPERATORS_SHARDING["L3_OPERATORS_SHARDING (L3)\nprediction/operators/** owns 51 leaf-package Python modules (incl. collectives/fabric_physics.py, mc2/{ep_dispatch_combine,megamoe,tp_mc2}.py) for kernel modeling.\nprediction/frontend/** builds the LogicalModelGraph and projects native operand ports.\nSharding, fusion, and scheduling include EP volume and exchange, Paged-MLA ABI, request-bound FIA, and source-selected owner tiles.\nexecution/submission.py owns STARS launch eligibility. execution/operator_replay.py returns evaluated fabric receipts and durations.\nnetwork/peaks.py deduplicates receipt demands by invocation, source, and resource before aggregating directional ceilings."]

    L4_STACKS["L4_STACKS (L4 — Core Firewall)\nstacks/**, _data/stacks/*.json (incl. checkpoint_registry.py)\nRuntimeStackAdapter, registry.py bootstraps stack hooks, vllm_ascend/wire.py translates legacy fields, diffusion-native, ideal-target, raw-eager,\nSource ABI selection, CaptureBucketRule and StarsSubmitPolicy per occurrence or captured segment,\nvllm_ascend/{adapter,quant_policy}.py publishes backend index kernel page in per-layer CacheStateABI.kernel_block_size"]

    L5A_COMPOSE_REWRITE["L5A_COMPOSE_REWRITE (L5a)\ncompose/{__init__,inputs,runtime}.py, rewrite/**, feature_mechanisms.py, custom_hardware.py\nProcess-Cache-Safe Compose (manager block divisibility + physical kernel-page ID expansion; compose/runtime.py unconditional CaptureBucketRule projection normalizing graph_buckets & compilation_config),\nPure Forward K2/K3 catalog_replay, Directional Interval-Union Compulsory HBM (rewrite/reload_bounds.py:compute_compulsory_hbm_cut),\nSingle Semantic-Origin Specialization DualCert (dual_cert.py: current_op + global_pre_lowering; HostStaging H2D + per-die/RootComplexKey compulsory cuts; route-specific global cuts only when unavoidable), Zero Reverse Pattern-Guessing (AG020),\nOne-way physical invocation receipt & clock-precision bound check (dual_cert.py, verify.py); ReshardAction semantic cut from one origin"]
    L5B_OPT_SOLVE_EXPORT_CLI["L5B_OPT_SOLVE_EXPORT_CLI (L5b)\noptimization/**, sweep/**, solve.py, reporting.py, export/{models,bundle,operator_matrix,matrix_writer,ooxml,*.py}, cli/{matrix,*.py}, public/**, onboarding/**, spine.py\nNeutral Spine (zero dup transport serializer; unconditional CaptureBucketRule projection normalizing graph_buckets & compilation_config), DualTrackBoundSummary,\nPlaced Per-Die ResidentGrantEntry Workspaces (fusion_witness/ladder), One-Way abi_attribution & framework_solver <- L3 Native Port Projectors (AG020), AG018-Pure Export,\nspine.py, reporting.py & export/{models,bundle}.py consume evaluated transport receipt, directional compute_compulsory_hbm_cut (no MTE proration) & HostStaging H2D/RootComplexKey cuts (retiring 5-slot fabric-last zeroing); operator_matrix.py exports BUILDER_TO_CANONICAL_FAMILY_MAP & structured geometry/ABI builder routing (inference/MLA attention, lightning_indexer, legal kv_kernel_block_size vs allocator, 2D vocab_embedding; no hardcoded ring/range(gsize))"]
    L5_OBSERVATIONS_SSOT["L5_OBSERVATIONS_SSOT (L5b)\nL5 observations/**, structure/**, calibration/**, reconciliation/** (incl. campaign_integrity.py), prediction/structure_*.py, study.py\nCANN 9.3 Profiler SSOT, Packaged mindie sim obs {scoreboard,subgraph-parity,bench-packets,reconcile-campaign,diff-campaigns},\ncampaign_reconcile.py sealed cache-alias resolution & CasePredictionReference binding (retiring replay_step_dag_us/L1-median step) consumed by verify_law5_silicon_bands.py with candidate-independent frozen M1/M2/M3b boundaries, cold L1 + same-Engine L2 + transitive Spine DAG check & witnessed ACTIVE=268/268 gate"]

    L2_HUB_RESOLVERS["L2_HUB_RESOLVERS (L2)\nhub/abi_resolver.py resolves CANN ABIs.\nHardware, feature, and checkpoint quantization resolution"]
    L4_HUB_SPINE["L4_HUB_SPINE (L4)\nTrack A: hub/lowering.py builds physical plans, leaf_registry.py binds L3 leaves,\nand evaluator.py submits programs to the Engine. AG015-B roots leaf reachability at _DEFAULT_DESCRIPTORS.\nGraph rewrites and roofline estimates"]

    subgraph RETIRED["Retired Shims & Legacy Modules (Excluded from AG015-A Runtime Graph)"]
        W0_RET["Wave 4B retired the Track B operator shell and three legacy registries.\nprediction/program/implementation_registry.py became the L4 binding table prediction/frontend/software_bindings.py.\nFive prediction/execution/ files retired or moved. runner.py, lazy_submit.py, lazy_dag.py, and state.py retired. split_barrier.py moved to prediction/runtime/split_barrier.py."]
    end

    L1_HW_PRIM_ABI --> L0_SCHEMA
    L1_CATALOG --> L0_SCHEMA
    L1_CATALOG --> L1_HW_PRIM_ABI
    L3_TEMPLATES --> L0_SCHEMA
    L3_TEMPLATES --> L2_ENGINE_RUNTIME
    L3_TEMPLATES --> L2_PROGRAM_SCHED

    L2_ENGINE_RUNTIME --> L0_SCHEMA
    L2_ENGINE_RUNTIME --> L2_PROGRAM_SCHED

    L2_PROGRAM_SCHED --> L0_SCHEMA
    L2_PROGRAM_SCHED --> L1_HW_PRIM_ABI
    L2_PROGRAM_SCHED --> L1_CATALOG
    L2_PROGRAM_SCHED --> L2_ENGINE_RUNTIME
    L2_PROGRAM_SCHED --> L2_COLLECTIVES
    L2_PROGRAM_SCHED --> L2_HUB_RESOLVERS

    L2_COLLECTIVES --> L0_SCHEMA
    L2_COLLECTIVES --> L1_HW_PRIM_ABI
    L2_COLLECTIVES --> L1_CATALOG
    L2_COLLECTIVES --> L2_ENGINE_RUNTIME
    L2_COLLECTIVES --> L2_PROGRAM_SCHED

    L2_CAPACITY_OFFLOAD --> L0_SCHEMA
    L2_CAPACITY_OFFLOAD --> L1_CATALOG
    L2_CAPACITY_OFFLOAD --> L2_ENGINE_RUNTIME
    L2_CAPACITY_OFFLOAD --> L2_PROGRAM_SCHED
    L2_CAPACITY_OFFLOAD --> L2_COLLECTIVES

    L3_OPERATORS_SHARDING --> L0_SCHEMA
    L3_OPERATORS_SHARDING --> L1_HW_PRIM_ABI
    L3_OPERATORS_SHARDING --> L1_CATALOG
    L3_OPERATORS_SHARDING --> L3_TEMPLATES
    L3_OPERATORS_SHARDING --> L2_ENGINE_RUNTIME
    L3_OPERATORS_SHARDING --> L2_PROGRAM_SCHED
    L3_OPERATORS_SHARDING --> L2_COLLECTIVES
    L3_OPERATORS_SHARDING --> L2_CAPACITY_OFFLOAD

    L4_STACKS --> L0_SCHEMA
    L4_STACKS --> L1_HW_PRIM_ABI
    L4_STACKS --> L1_CATALOG

    L5A_COMPOSE_REWRITE --> L0_SCHEMA
    L5A_COMPOSE_REWRITE --> L1_HW_PRIM_ABI
    L5A_COMPOSE_REWRITE --> L1_CATALOG
    L5A_COMPOSE_REWRITE --> L3_TEMPLATES
    L5A_COMPOSE_REWRITE --> L2_ENGINE_RUNTIME
    L5A_COMPOSE_REWRITE --> L2_PROGRAM_SCHED
    L5A_COMPOSE_REWRITE --> L2_CAPACITY_OFFLOAD
    L5A_COMPOSE_REWRITE --> L3_OPERATORS_SHARDING
    L5A_COMPOSE_REWRITE --> L5B_OPT_SOLVE_EXPORT_CLI

    L1_WORKLOAD --> L0_SCHEMA
    L5B_OPT_SOLVE_EXPORT_CLI --> L1_WORKLOAD
    L5B_OPT_SOLVE_EXPORT_CLI --> L0_SCHEMA
    L5B_OPT_SOLVE_EXPORT_CLI --> L1_HW_PRIM_ABI
    L5B_OPT_SOLVE_EXPORT_CLI --> L1_CATALOG
    L5B_OPT_SOLVE_EXPORT_CLI --> L3_TEMPLATES
    L5B_OPT_SOLVE_EXPORT_CLI --> L2_ENGINE_RUNTIME
    L5B_OPT_SOLVE_EXPORT_CLI --> L2_PROGRAM_SCHED
    L5B_OPT_SOLVE_EXPORT_CLI --> L2_COLLECTIVES
    L5B_OPT_SOLVE_EXPORT_CLI --> L2_CAPACITY_OFFLOAD
    L5B_OPT_SOLVE_EXPORT_CLI --> L3_OPERATORS_SHARDING
    L5B_OPT_SOLVE_EXPORT_CLI --> L5A_COMPOSE_REWRITE
    L5B_OPT_SOLVE_EXPORT_CLI --> L5_OBSERVATIONS_SSOT

    L5_OBSERVATIONS_SSOT --> L0_SCHEMA
    L5_OBSERVATIONS_SSOT --> L1_HW_PRIM_ABI
    L5_OBSERVATIONS_SSOT --> L1_CATALOG
    L5_OBSERVATIONS_SSOT --> L2_ENGINE_RUNTIME
    L5_OBSERVATIONS_SSOT --> L2_PROGRAM_SCHED
    L5_OBSERVATIONS_SSOT --> L2_COLLECTIVES
    L5_OBSERVATIONS_SSOT --> L3_OPERATORS_SHARDING
    L5_OBSERVATIONS_SSOT --> L5A_COMPOSE_REWRITE
    L5_OBSERVATIONS_SSOT --> L5B_OPT_SOLVE_EXPORT_CLI

    W0_RET -. "physically removed" .-> L3_OPERATORS_SHARDING

    style RETIRED fill:#fff0f0,stroke:#c00,stroke-dasharray: 5 5
    style W0_RET fill:#ffe0e0,stroke:#c00,stroke-dasharray: 5 5
    L5A_COMPOSE_REWRITE --> L2_HUB_RESOLVERS
    L5B_OPT_SOLVE_EXPORT_CLI --> L2_HUB_RESOLVERS
    L5B_OPT_SOLVE_EXPORT_CLI --> L4_HUB_SPINE
    L5_OBSERVATIONS_SSOT --> L2_HUB_RESOLVERS
    L2_HUB_RESOLVERS --> L0_SCHEMA
    L2_HUB_RESOLVERS --> L1_HW_PRIM_ABI
    L2_HUB_RESOLVERS --> L1_CATALOG
    L4_HUB_SPINE --> L0_SCHEMA
    L4_HUB_SPINE --> L1_HW_PRIM_ABI
    L4_HUB_SPINE --> L1_CATALOG
    L4_HUB_SPINE --> L2_HUB_RESOLVERS
    L4_HUB_SPINE --> L2_ENGINE_RUNTIME
    L4_HUB_SPINE --> L2_PROGRAM_SCHED
    L4_HUB_SPINE --> L2_COLLECTIVES
    L4_HUB_SPINE --> L2_CAPACITY_OFFLOAD
    L4_HUB_SPINE --> L3_OPERATORS_SHARDING
    L2_CAPACITY_OFFLOAD --> L3_OPERATORS_SHARDING
    L2_ENGINE_RUNTIME --> L3_OPERATORS_SHARDING
    L2_ENGINE_RUNTIME --> L5A_COMPOSE_REWRITE
    L2_HUB_RESOLVERS --> L5A_COMPOSE_REWRITE
    L2_PROGRAM_SCHED --> L4_HUB_SPINE
    L3_OPERATORS_SHARDING --> L2_HUB_RESOLVERS
    L3_OPERATORS_SHARDING --> L4_HUB_SPINE
    L3_OPERATORS_SHARDING --> L5A_COMPOSE_REWRITE
    L4_HUB_SPINE --> L5A_COMPOSE_REWRITE
    L4_HUB_SPINE --> L5B_OPT_SOLVE_EXPORT_CLI
    L4_STACKS --> L2_HUB_RESOLVERS
    L4_STACKS --> L5A_COMPOSE_REWRITE
    L5A_COMPOSE_REWRITE --> L4_HUB_SPINE
    L5_OBSERVATIONS_SSOT --> L4_HUB_SPINE
```

---

## 延伸阅读

- [MindIE-Agent 系统架构](../architecture.md)：单包分层全景、无守护进程集群协调与跨引擎懒加载桥接。
- [AI Agent 集成架构（AI-Agent-as-a-User）](./agent-integration.md)：8 大编程宿主适配与 `agent_brief.json` 智能体消费闭环。
- [CLI、MCP 网关与知识检索参考](../cli-and-mcp.md) · [多平台与实机端到端巡检验证](../verification.md) · [文档防漂移治理规范](../doc-governance.md)
