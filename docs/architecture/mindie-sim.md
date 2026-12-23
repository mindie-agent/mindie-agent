# 因果性能模拟器架构（MindIE-Sim）

**简体中文** · [English](./mindie-sim.en.md) · [系统架构](../architecture.md) · [Agent 集成架构](./agent-integration.md) · [CLI 与 MCP 参考](../cli-and-mcp.md) · [术语表](../glossary.md)

在大规模昇腾集群上部署千亿参数 MoE、多模态（VLM）或视频生成（Diffusion/DiT）模型前，研发团队最常遇到三个高成本问题：**显存到底够不够放？哪种并行切分与 Prefill-Decode（`PD`）分离配比能满足 TTFT / TPOT 延迟约束？当前端到端耗时究竟卡在 Cube 算力、HBM 访存、HCCS/RoCE 通信还是 Host 下发气泡，哪一项配置改动能在真机上带来最大收益？**

`mindie_agent.sim`（CLI 入口 `mindie sim` / `mindie-agent sim`）是面向 AI 编程智能体与系统性能工程师的**运行时无关、第一性原理单图主权因果性能模拟器**。它在**纯 CPU、零 `torch`/`torch_npu` 设备上下文、零真实权重加载、零物理 NPU 租约**的条件下，基于单图编译链、同一套离散事件引擎（`Engine`）与密封硬件原语表（`PrimitiveTable`），完成单步与服务级预测、反事实干预对比、有序 Trace 对账、拓扑网格扫描与双向因果归因。

---

## 1. 设计目标与单图主权编译链

`mindie_agent.sim` 摒弃按模型名称硬编码经验系数或用端到端延迟反向拟合算子参数的黑盒做法，将性能建模严格拆分为三个正交维度：
1. **结构保真（Structural Fidelity）**：完整保留原生模型层序 `0..L-1`（含投机解码 Draft 层与异构混合层）、四类正交张量几何、实际控制流与搬运开销、算子 C-ABI 绑定、多流事件依赖以及片上存储容量（`L1 Buffer` / `L0A` / `L0B` / `L0C` / `UB` / `L2 Cache`）。
2. **因果时序（Causal Timing）**：所有硬件执行单元、访存通道与跨卡链路在同一离散事件时钟上按真实前驱依赖与资源争用推进，并在编译前后独立校验步边界源义务守恒。
3. **校准与盲测解耦（Calibration vs. Blind Generalization）**：无实测数据时直接按硬件标称规格运行机理模型；接入经过托管验签的实测校准包时仅更新声明域内的硬件原语服务速率，并在独立盲测集上检验跨形状与跨拓扑泛化精度。

Stage E 准入契约提供三档显式准入级别（`AdmissionTier`）：`certified_shipping`（默认，绑定密封五元组账本 `_data/certification/five_tuple_ledger.json` 中的模型家族、量化、硬件 SKU、推理栈/CANN 版本与验证范围；已归档 A2 不参与交付认证）、`structural_probe`（显式结构探测，结果携带独立溯源标记）与 `counterfactual_hypothesis`（用于反事实干预探索与理论包络分析）。未封存的接入缺口统一记为 `DIAGNOSTIC_UNSEALED`，执行与导出入口均拒绝该溯源类型。

### 1.1 单图主权编译链与 `DAG-FE-WALL` 隔离防火墙

模型与平台命令（`explain`、`predict`、`compare`、`reconcile`、`sweep`、`catalog`、`calibrate`、`ceiling`）与高层 Python SDK 均流经同一条单向、不可变的**单图主权编译链**：

```mermaid
flowchart LR
    SPEC["L0 意图规格<br/>sim/spec/ SimulationSpec<br/>6 正交组 + ExpertOverrides + UNSET<br/>from_launch() 零执行静态导入"]
    RES["L2 静态与动态解析<br/>sim/resolve/<br/>ResolvedScenario + ResidentMemoryReceipt<br/>ResolvedStep + _data/stacks/*.json"]
    FE["L5a 机制微胶囊前端<br/>sim/frontend/ (DAG-FE-WALL 隔离)<br/>纯 SSA LogicalModelGraph<br/>+ 四类正交张量几何"]
    OBL["独立源义务守恒验证<br/>catalog/obligation_deriver.py (SIM-PURITY-01)<br/>+ ir/conservation.py<br/>-> VerifiedLogicalProgram"]
    BE["物理后端与离散事件引擎<br/>ir/affine_legalize + hub/abi + hub/lowering<br/>-> hub/leaf_registry + prediction/operators<br/>-> prediction/runtime Engine (C11 ABI v2)"]
    CMP["反事实探索与服务预测<br/>ir/comparison ModelingComparison<br/>sim/agent/ + sim/modeling/<br/>sim/export/ 纯只读交付物"]
    EXP["独立因果解释侧表<br/>sim/explain/ CausalExplainMap<br/>1:N / N:1 双向归因<br/>+ --against-trace 首个分歧定位"]

    SPEC --> RES --> FE --> OBL --> BE
    BE --> CMP
    BE --> EXP
```

- **单图前端隔离防火墙（`DAG-FE-WALL`）**：由 `scripts/ci/check_sim_hub_dag.py` 静态强制执行（`BACKEND_FRONTEND_IMPORT_FORBIDDEN`）——`ir/`、`schema/`、`catalog/`、`resolve/`、`hub/`、`prediction/`、`modeling/` 与 `observations/` 严禁以任何方式反向导入 `sim/frontend/`；前端处于后端与解析层之上的单向消费位，彻底杜绝前端概念向物理后端渗漏。
- **独立义务守恒校验（`SIM-PURITY-01`）**：`catalog/obligation_deriver.py` 仅依据目录事实与声明的步边界（`StepBoundary`）独立推导 `SourceObligationLedger`，严禁导入 `sim/frontend/`，再由 `ir/conservation.py:admit_logical_graph` 核验前端生成的逻辑图是否满足计算量、参数访问、状态更新与事件守恒，绝不允许前端自我认证。
- **四类正交张量几何（`ir/tensor_geometry.py`）**：将数学计算维度、驻留存储池、CANN ABI 物理视图与单步索引访问足迹彻底解耦为四个不可变平面数据类：
  1. `LogicalTensorGeom`：硬件与 ABI 无关的数学逻辑维度、`DTypeCode` 与有效 Token 计数；
  2. `AllocatedStorageGeom`：承载张量或分页缓存的驻留存储池维度、布局、`block_size`/`num_blocks` 与作用域；
  3. `AbiPhysicalViewGeom`：跨 CANN `aclnn` ABI 边界呈现的精确物理视图维度、步长、偏移与整池别名标记；
  4. `StepAccessFootprint`：单步实际触达的逻辑元素、活跃 Token、分页块/状态槽与索引方式（严禁将全池别名按稠密全池计费，零预烘焙成本标量）。

---

## 2. 达芬奇硬件原语、片上存储与四级互联建模

### 2.1 单一硬件原语速率真源（`PrimitiveTable`）

全模拟器仅维护唯一一份硬件原语容量与速率真源 `mindie_agent/sim/primitives/schema.py:PrimitiveTable`（由 `AG019` 静态禁止在外部定义平行硬件速率表结构），随包内置 `Ascend 910B (A2)`、`Ascend 910C (A3)`（双 Die 变体 `9362`/`9382`）与 `Ascend 950DT / 950PR (A5)` 密封原语资产（`_data/primitives/*.json` 与 `_data/profiles/ascend.json`），同时支持通过 `custom_hardware.py` 与 `hardware_derivation.py` 从架构模板按核数协同缩放 HBM 频带与 AIC 算力峰值派生自定义硬件规格：

- **多流水线并发与共享约束**：精细建模 `Cube`（矩阵乘）、`Vector`（向量计算）、`MTE1` / `MTE2` / `MTE3`（各级搬运单元）、`Fixpipe`（累加器量化回写）、`Scalar`、`AICPU`、`SDMA` 以及 `STARS` 硬件描述符发射队列（首包唤醒开销与最小执行下限分离）。通过 `Device.service_modes` 将寄存器发射槽位或片上拷贝归并至真实物理单元，防止把共享向量单元误算作无限并行资源。
- **片上存储与方向感知 L2 驻留模型**：完整追踪 `L1 Buffer`、`L0A`、`L0B`、`L0C`、`UB` 容量上界与尾块面板（Tail Panel）利用率；在 `prediction/runtime/{memory_physics,l2_residency,engine_submit}.py` 中按 `(die, allocation, version, sector_interval)` 区间集合精确结算读写方向的 `L2 Cache` 命中与驱逐，仅在前驱完成且证实发生暴露冷读缺失时计入首行 HBM 往返延迟（RTT）。
- **主机侧 PCIe / Root Complex 卸载建模**：针对权重预取、KV 池化卸载与 `Engram` 词表访存，`prediction/offload/policy.py` 独立追踪单 Die 主机 DMA 速率与共享 `RootComplexKey` 总线带宽上限，区分双工 `H2D` / `D2H` 物理峰值与校准服务速率。
- **Engram 与 PLE 表的驻留位置**由 `opt.engram_cpu_offload` 统一决定。显式 `true` 将表和配套尺度放在主机内存，`false` 将它们放在设备 HBM。门控和投影始终保留在设备上。省略时，Sim 对 BF16 表和主机 FP8 表沿用主机查表，对设备 INT8 和 MXFP8 表沿用设备查表。`predict` 和 `sweep` 用同一策略核算每卡权重及 HBM 余量。

使用 `Ascend950DT_9572` 指定 28 个 AIC、56 个 AIV、7 个 AI CPU、96 GiB HBM 和 128 MiB L2 的设备。通用别名 `950dt` 仍指向 `Ascend950DT_9582`。`_data/profiles/ascend.json` 保存标称规格，部分带宽和时延假设沿用 9582。`_data/primitives/manifest.json` 将 9572 单独映射到 `arch35_a5_950dt_9572.json`。查看 `provenance.fitted_metrics` 可核对通过校验的实测指标。20 类原语均有通过校验的指标。覆盖范围按类别统计，具体精度模式和消息规模需分别核对。P15 区分预排队的小算子和图内任务。P17 采用图内 4×4 FP32 SVD 作为 AI CPU 开销的代理。P18 使用同机双卡 BF16 AllGather 的 1 至 32 MiB 样本拟合，小消息不在适用范围内。八卡 AllToAll 单独测量，未参与拟合。

在仓库根目录运行 `python3 -m pytest -q tests/sim/test_9572.py`，即可用 `tests/sim/fixtures/ascend950dt_9572/` 中的脱敏样本复算 43 个直接测量指标和 2 个通信拟合参数。双卡 AllGather 采用每个消息尺寸 24 轮计时的中位数拟合。独立验证使用 1.5、3、6、12、24 MiB 五个尺寸，仅验证该通信路径。

### 2.2 四级物理互联与精确分片集合通信

分布式通信建模覆盖昇腾集群完整的四级物理拓扑：封装内双 Die 互联（`SIO`）、节点内高速互联（`HCCS` / `HCCS_SW` / PCIe）、超节点直连网络（`SuperPoD` / UB-Direct）以及跨机 RDMA 网络（`RoCE`）：
1. **精确商余分片与单次封包（`schema/parallel.py`、`ir/linear_sharding.py`、`prediction/sharding/ports_{helpers,projection}.py`）**：`AxisPartition` 与 `TensorShardingSpec` 将切分轴精确绑定到张量逻辑维度，`derive_reshard` 基于整除商余区间（`divmod`）与二维转置矩形交集计算每个 Rank 的真实字节载荷，支持专家并行（`EP`）非对称路由流量。
2. **多算法轮次级因果通信（`prediction/collectives/`，含 `directed_obligations.py` 与 `moe_transport.py`）**：支持 `ring`、双向 `double_ring`、`halving_doubling`、`tree`、`hierarchical_2d` 与 `direct` 等通信算法，保留有序通信域 Rank 排列与选定网卡轨道（`rail_id`），输出统一的物理通信传输回执，严格区分物理链路峰值容量与实测有效吞吐。

---

## 3. 模型目录、量化契约、声明式解析与机制微胶囊前端

### 3.1 内置模型目录、工作负载会话画像与流式量化解析

`mindie_agent/sim/catalog/` 与 `_data/model_configs/*.json` 随包内置 **51 份模型架构 JSON 配置**与 `_data/checkpoints/curated_checkpoints.json` 中的 **90 条精选权重档案**（涵盖 `DeepSeek-V3/V3.2/V4`、`Qwen3/3.5/3.6/3.8/4`、`Kimi-K2/K2.5/K3`、`GLM-4.5/5.1/5.3`、`Gemma-4`、`Llama-3.1`、`MiniMax-M2/M3`、`HunyuanVideo DiT` 与独立 Draft 模型），并配套 `_data/workloads/*.json` 中的 **5 类真实会话工作负载画像**（`agentx`、`code_agent`、`long_context_rag`、`reasoning_r1`、`sharegpt`），无需加载权重即可从 `config.json` 与量化描述文件构建完整计算图：
- **注意力与序列状态机制**：标准 MHA / GQA / 滑动窗口注意力、多头潜在注意力（`MLA` 与吸收态 Paged-MLA）、动态稀疏闪电索引器（`DSA` Lightning Indexer）、线性注意力与循环状态机（`GDN` / `KDA`）、预填充/解码上下文并行（`PCP` / `DCP`）以及 `mHC` 超连接残差；
- **前馈、稀疏与多模态组件**：稠密 MLP、细粒度路由 `MoE`（含共享专家多流重叠与 EPLB 专家负载均衡映射）、`Engram` 记忆模块、投机解码（`MTP` / `EAGLE` / `EAGLE3` / `DFlash` / `DFlash2` / `DSpark`）以及视觉编码塔（ViT）与扩散去噪时间步（DiT）；
- **有界内存流式量化契约（`CheckpointQuantMap`）**：流式读取超过 `50 MiB` 的 ModelSlim `quant_model_description*.json` 与 HuggingFace 原生 `quantization_config`（支持 `BF16`、`FP16`、`W8A8`、`W8A8_DYNAMIC`、`FP8`、`MXFP8`、`MXFP4`、`W4A8`、`HIF8` 等及逐层/逐专家精度例外）；遇到未知量化标签立即显式报错，严禁静默回退至浮点精度。

### 3.2 声明式配置解析（`sim/spec/` 与 `sim/resolve/`）

旧版命令式栈适配器壳与组合封装层已整体退役，由两层声明式纯函数模块替代：
- **`sim/spec/`（L0 意图入口）**：`SimulationSpec` 按 6 个正交子结构（`HardwareTarget`、`ParallelSpec`、`RuntimeEnv`、`OptimizationSpec`、`SpeculationSpec`、`WorkloadSpec`）加显式 `ExpertOverrides` 与三态 `UNSET` 哨兵建模用户意图。`spec/launch.py:from_launch()` 是唯一的 6 合 1 零执行静态启动脚本导入器（支持 `vllm serve` / `vllm-ascend`、`sglang`、`mindie-service`、`serve.sh`、argv 列表、JSON/YAML 与 Profiler `capture_meta`），输出 `(SimulationSpec, CompositionReceipt)` 并显式分类所有未消费参数（绝不静默丢弃），对未知字段、历史旧别名与越界取值抛出带精确修复建议的 `SimDiagnosticError`。
- **`sim/resolve/`（L2 静态和动态解析）**使用 `_data/stacks/*.json` 的声明式栈画像和 `stack_rules*.py` 规则矩阵。`resolve_scenario()` 冻结 `ResolvedScenario`，`compute_resident_memory()` 在 Stage 1 生成逐 die 的 `ResidentMemoryReceipt`。`resolve_deployment()` 为同一场景一次绑定软件栈、权重布局和缓存 ABI。`resolve_step()` 与 `resolve_step_request()` 按步绑定有序请求、DP 放置、捕获尺寸和状态版本。源码和安装包共用 `stack_hooks.py` 注册入口。

### 3.3 机制微胶囊前端（`sim/frontend/`）与单 SSA 物理降阶核心

`mindie_agent/sim/frontend/` 由 21 个职责单一的机制微胶囊与驱动模块组成（`attn_gqa.py`、`attn_linear.py`、`attn_mla.py`、`attn_mla_cache.py`、`attn_mla_indexer.py`、`ffn_moe.py`、`ffn_moe_comm.py`、`ffn_quant.py`、`norm_residual.py`、`quantization.py`、`speculation.py`、`speculation_cache.py`、`speculation_verify.py`、`spmd.py`、`spmd_cp.py`、`diffusion.py`、`step_boundary.py`、`common.py`、`modes.py`、`driver.py`、`__init__.py`），严守零模型名分支（`AG014`）与 `DAG-FE-WALL` 单向边界：
- **草稿模型的状态和行数**由 `DraftSpec`、`LayerPlan` 和 `SpmdPlan` 的类型化谓词决定。`speculation_verify.py` 解析验证策略，`speculation_cache.py` 在共享压缩 KV 模式下投影一次上下文，各层依次完成归一化、可选旋转和写入。最后一次写入通过控制边约束嵌入入口。参与 FlashComm1 序列并行的 DSpark 层在注意力前收集行，在输出投影后分散归约，FFN 和共享专家只处理本地行。草稿输出在收集并去掉填充行后发布。
- **单图组装与后置图捕获审计**：`frontend/driver.py` 跨 `prefill`/`decode`/`verify`/`denoise` 阶段与多副本 `DP` 组装纯 SSA `LogicalModelGraph`（`LogicalOpNode` 全链路统一强类型 `DTypeCode` 精度枚举，零裸 `Slot.of("<dtype>")`），并附带独立四阶段解释轨迹；完成 ABI 解析与物理降阶后执行图捕获分段边界审计（`PostLoweringCaptureAudit`）。
- **物理降阶与 22 个治理算子族**：经 `catalog/obligation_deriver.py` + `ir/conservation.py` 准入验证后，由 `ir/affine_legalize.py` 与 `ir/graph_rewriter.py` 完成仿射合法化与 SSA 改写；`hub/abi/`（9 个表驱动模块，软上限 `<= 12`、零同级私有导入，由 `_data/abi/abi_schema_manifest.json` 与三代 `cann_abi_matrix_{a2,a3,a5}.json` 驱动）解析 CANN ABI；`hub/lowering/`（15 个纯 SSA 模块，软上限 `<= 16`、零同级私有导入，含 `contraction_operands.py` 与 `ssa_ops.py`）生成 `PhysicalKernelPlan`；`hub/leaf_registry.py` 将计划绑定至 `prediction/operators/` 下 22 个算子族（共 66 个模块，含 `triton` 与 `templates/`）的纯物理叶子实现；`hub/evaluator.py` 将 `LeafExecutionProgram` 提交给离散事件引擎 `Engine`。永久零容忍棘轮 `AG026` 与 `AG027` 持续锁定单 SSA 闭环与强类型契约，防止任何旧壳回潮。分组矩阵乘法由 `prediction/operators/grouped_moe/panels.py` 按专家计算每个 Cube 核的分块、数据搬运与缩放因子流量，`grouped_moe/leaf.py` 负责描述符、解包和结果写回。

---

## 4. 离散事件因果引擎与 C11 原生加速（`engine-arena/2`）

### 4.1 有限窗口离散事件引擎与逐 Die 显存账本

`hub/evaluator.py` 将降阶后的叶子程序提交给 `mindie_agent/sim/prediction/runtime/engine.py`。引擎在保持 $O(\text{活跃任务} + \text{活跃流水窗口} + \text{在途请求})$ 有界内存的前提下执行高精度离散事件推进：
- **延迟展开与窗口流控**：待执行算子仅保留图级前驱依赖，直至输入就绪且满足发射条件时才展开核内多阶段流水（`PipelineProgram`），休眠模型层不占用冗余流水状态；
- **逐 Die 驻留显存峰值账本（`ResidentMemoryLedger` / `resolve/memory.py`）**：在 Stage 1 从矩阵维度、量化格式与并行归属精确推导权重显存，结合逐层异构 KV / 循环状态缓存、图捕获池、通信缓冲与瞬态算子工作区，生成带确定性 `allocation_digest` 的 `ResidentMemoryReceipt`（区分 `usable`、`current_live`、`reclaimable` 与同时并存峰值 `historical_peak`），在任何网格寻优前先行拦截 OOM 不可行方案并完整保留失败记录。

### 4.2 零外部依赖 C11 竞技场加速器（ABI v2）

在进行跨并行度全网格扫描、长序列队列回放或反事实批量对比时，`prediction/runtime/` 内置纯标准 C11 原生加速库（`_engine_accel.c` 与 `_engine_accel_{abi,core,coupled,rates,submit,terms}.h`，ABI 契约版本 `ABI_VERSION = 2` / `engine-arena/2`）：
- **二进制浮点一致性校验**：加载时执行 `msim_abi_probe` 黄金探针校验结构体布局与 IEEE-754 `binary64` 精度，确保 C11 加速路径与纯 Python 参考引擎保持严格数值一致；
- **20–60× 网格寻优加速与受控优雅回退**：首次运行按需编译缓存至 `$MINDIE_CACHE_HOME`；若目标主机未安装 C 编译器，系统自动回退至纯 Python 引擎并在结果回执中显式记录结构化 `DegradedReason`，功能 100% 可用且绝不静默掩盖运行模式差异。

### 4.3 主机算力预检准入、有界并发池（`BoundedMapPool` v2）与零污染心跳

为防止大规模拓扑扫描在轻薄开发机（如 16 GiB 内存笔记本或未编译 C11 加速的终端）上耗尽内存、触发 Swap 抖动或中断后遗留孤儿进程，仿真执行层强制贯彻三道主机安全防护：

1. **预检耗时准入（Pre-Flight ETA Admission，`runtime_advisor.py`）**：派发多候选网格（`mindie sim sweep` 与 `mindie sim ceiling`）前，纯标准库实时探测 cgroup v1/v2 可用核数、空闲物理内存、Swap / Windows 提交负载压力（`ok` / `elevated` / `critical`）以及 C11 原生步探针状态（`c11_active`）。当未启用 C11 或受限主机预估本地耗时超过 `120 s`（或压力进入 `critical` 态且候选数 `> 1`）时，快速阻断并返回退出码 `3`、`status: "local_compute_insufficient"`、`decision: "offload_recommended"` 及可执行处置建议（远端卸载、收窄网格、或显式传入 `--allow-slow-local` / `--budget-s <秒>` / `MINDIE_SIM_BUDGET_S`）。
2. **`BoundedMapPool` v2 有界内存与跨三端 `<= 2 s` 零孤儿清理（`sweep/mapreduce.py`）**：每个工作流严格维护单个扁平工作进程池（零嵌套子池），并发数受 `min(cpu, ram_budget_workers, tasks, 32)` 约束——`<= 16 GiB` 内存主机自动封顶至 `<= 2` 并发并按 `16` 任务/子进程周期回收内存（大内存主机 `32`），Swap 利用率达 `>= 80%` 或 `>= 4 GiB` 时自动限流。借助三端原生父进程退出监控机制——**macOS `kqueue`（`KQ_FILTER_PROC` / `NOTE_EXIT`）**、**Windows 嵌套 Win32 Job Object（`KILL_ON_JOB_CLOSE`）+ `OpenProcess`/`WaitForSingleObject`** 与 **Linux `PR_SET_PDEATHSIG(SIGKILL)` + `pidfd_open`（含 `SYS_pidfd_open=434` 原生系统调用兜底）**——收到 `SIGINT`/`SIGTERM` 或父进程异常终止后 **`<= 2 s`** 内彻底清理全部子进程，确保 **`0` 孤儿进程残留**。
3. **纯 `stderr` 进度心跳帧（`mindie-sim-heartbeat/1`）**：执行期按固定节拍仅向 `stderr` 输出结构化心跳帧（含 `stage`、`completed`、`total`、`elapsed_s`、`eta_s`、`active_workers`、`rss_mb`、`c11_active`；可用 `MINDIE_DFX_HEARTBEAT=0` 关闭），严格保证 `stdout` 在 `--json` / `--stdout-only` 模式下保持 **`0` 杂散字节污染**；通过 MCP `mindie_workflow` 调用且传入 `_meta.progressToken` 时自动桥接为标准 `notifications/progress`。

---

## 5. 实测校准、五桶暴露归因与 Profiling 对账闭环

`mindie_agent.sim` 与 `mindie_agent.profiler` 在代码包层面严格物理隔离，通过共享契约形成了完整的**仿真 <-> 实测对账飞轮**：

1. **受托管验签的用户空间校准包（`calibration/` & `contracts/calibration_custody.py`）**：通过 `mindie sim calibrate --fit <capture.json> --out <dir>` 或 `mindie workflow calibrate-stack` 拟合与封存硬件原语校准包，产物保存在用户数据目录（`$MINDIE_DATA_HOME/calibrations/`，绝不篡改安装包内只读 `_data/` 密封表）。加载与核验（`mindie sim calibrate --bundle <dir>`）严格校验目标芯片架构、文件哈希与互联资质；跨芯片误套校准包默认直接阻断（退出码 `2`）。
2. **有序内核发射与四层实测对账（`reconciliation/` & `explain/diff_trace.py`）**：通过 `mindie sim reconcile --trace <kernel_details.csv>`（或带 `--case` / `--capture` / `--kernel-csv` 的四层对账）以及 `mindie sim explain --against-trace <csv>`，在同一时钟与采样窗口下比对预测与实测证据：
   - **有序发射首个分歧归因（`TraceDiffReport`）**：严格按序对齐预测内核与实测 `kernel_details.csv`，精确定位首个结构、顺序、几何、流号或签名分歧，并反查至触发它的 `SimulationSpec` 字段；
   - **五桶暴露时间份额对齐（`FiveBucketShareParity`）**：同时核验 `cube`、`vector`、`hbm`、`comm` 与 `host` 五类暴露耗时占比偏差；
   - **有符号反事实增量与拓扑排序检验（`CounterfactualDeltaVerdict` / `TopologyRankVerdict`）**：验证优化改动的预测增益方向及多拓扑优劣排序与真机实测一致。

Profiler 通过 `integrations/profiler_adapter.py` 延迟装配导出服务。`sim.agent.read_profiler_case` 读取已声明的 SKU、并行放置和推测解码信息，`resolve_profiler_step` 在编译前校验准入条件。部署容量检查选用输入与输出总长度最大的真实请求，步骤回放保留各请求的上下文与副本分配。回放结构探针时使用 `mindie sim predict --step --from-script case.json --admission-tier structural_probe`。诊断用例不能用于生产预测。

`sim.agent.project_profile_structure` 使用 Profiler 提供的摘要函数密封图身份。`expand_calls=False` 只生成逻辑图。展开内核调用后，结构图才包含执行摘要，也才能用于耗时比较。`compare_profile_cohorts` 先核对图摘要和步骤几何，再按完整执行键对齐物理计划和回执。若同组成员的执行成本不同，该组会报告预测失败。

留出验证复用同一份已准入的物理计划，仅替换原语表绑定。校准前后必须匹配每个内核的副本、流水级、设备、算子身份和家族。拟合数据与留出数据不能共享测量来源。

---

## 6. 反事实对比（`ModelingComparison`）、独立因果解释图与理论下界

### 6.1 受控反事实探索（`ModelingComparison` 与 `sim/agent/`）

`mindie_agent/sim/ir/comparison.py`、`modeling/comparison.py` 与 `agent/{compare,intervene,evaluator,analysis,api,expert,efficiency}.py` 提供面向 AI Agent 与系统工程师的受控反事实探索能力：
- **单引擎重放对比（`ModelingComparison`）**：围绕基线 `SimulationSpec` 定义多项单变量干预（`--arm name:field=val`）及组合干预（`--combine combo:arm1+arm2`），每个候选分支在相同硬件原语与工作负载下经完整单图编译链与同一 `Engine` 重新求值，保留边际收益矩阵（`IncrementalMatrixEntry`）、收益拆解（`IncrementalGainBreakdown`）、剪枝审计（`PruningAuditEntry`）与最小真机验证实验建议（`MinimalNpuExperiment`），拒绝线性叠加虚报加速比。
- **显式部署角色契约（`schema/scenario_contracts.py` 与 `WorkloadSpec.role`）**：支持 `colocated`、`prefill`、`decode`、`pd_prefill`、`pd_decode`、`pd_disaggregated` 显式角色绑定，严格校验 `ttft_slo_ms` 与 `tpot_slo_ms` 的合法组合，在 `pd_disaggregated` 下建模跨池 `PDConnector` KV 传输、缓存预留与反压。

求解器通过 `sim.calibration` 公开接口读取校准参数。`load_calibration_bundle` 校验清单，`load_bound_primitives` 校验绑定的原语表，`calibrated_solver_hardware` 应用声明的硬件覆盖项。选中步骤的效率由 `sim.agent.project_efficiency` 直接从求值回执投影。调用方显式改变步骤几何时，`sim.agent.evaluate_efficiency` 使用已绑定的模型和硬件重新求值。

`sim.agent.inspect_checkpoint` 可直接读取已解析的 `ModelSpec`，也接受目录、模型标识或内联配置。模型顾问据此读取参数量与驻留字节。效率分析保留已绑定场景的硬件和运行时配置，单独传入模型对象时须指定 SKU。

生成 P/D 启动脚本前，集成层核对获选配置、分池部署绑定和可行性回执，再用 `from_launch` 独立解析脚本并核对并行轴、角色和运行参数。包含检查点占位符或依赖外部代理的脚本标记为 `template`，部署前需提供实际路径、代理程序及服务端点。

### 6.2 独立双向因果解释图（`CausalExplainMap`）与资源理论下界

- **与 IR 哈希完全解耦的 `CausalExplainMap`（`sim/explain/trace_map.py`）**：以纯只读侧表维护 `spec_field -> policy_decision -> logical_op -> physical_kernel -> engine_event -> bottleneck` 六级有向图（支持 `1:N` 展开与 `N:1` 融合且前向累加绝不重复计费），**完全独立于 `LogicalOpNode.provenance`**，确保修改人类可读解释文案绝不扰动规范 IR 哈希。支持从配置字段前向追踪影响面（`--spec-field`），也支持从内核或瓶颈资源反向追根溯源（`--kernel-id`、`--bottleneck`）。
- **单次执行推导的资源理论下界（`modeling/bounds.py`、`modeling/linear_program.py`、`ir/modeling_contracts.py`）**：从同一次 `Engine` 执行回执推导硬件下界与关键路径约束，由 `check_bound_certificate` / `check_farkas_dual` 逐项验证对偶证书与路径见证；已命中 L2 的读取不计入必经 HBM 流量，严格区分硬件理论下界、实际复测改变量与未验证候选空间。

---

## 7. 纯只读导出管线、9 个规范 CLI 子命令与 Python SDK

`mindie_agent/sim/export/` 严格遵守**纯只读投影铁律**（`AG018` 静态禁止导出层二次物理重算、Roofline 补算或隐藏重跑），仅消费已密封的计算回执生成多维交付物：

| 交付产物 / 接口 | 目标受众 | 内容与工程特性 |
| --- | --- | --- |
| **双语对比工作簿（`*_en.xlsx` & `*_zh.xlsx`）** | 性能与容量架构师 | 零依赖 ECMA-376 多工作表工作簿，覆盖 7 张标准工作表（`Summary & Ceiling`、`Kernel Breakdown & Regions`、`HBM & KV Memory`、`Pending & Provenance`、`Reconciliation_msprof`、`SLA Concurrency Ramp`、`Per-Op Trajectory & ABI`），公式单元格预填确定性缓存值 |
| **零外网依赖交互式看板（`.html`）** | 研发团队评审 | 单文件离线可视化工作台，内置 7 大交互视图（暴露耗时、上限瀑布、昇腾对数 Roofline、逐 Die 显存墙、多流调度、SLA 并发爬坡与算子轨迹），零外部 CDN 请求 |
| **双层时间线追踪（2-Tier `trace_view.json`）** | 算子与调度工程师 | 兼容 `msprof` / Perfetto 的双层因果时间线（`< 25 MB`）：**Tier-A** 呈现 Host/CANN 下发、Ascend 计算、HCCL/SDMA/AICPU 与计数器；**Tier-B** 展开达芬奇核内流水轨（`AICube`/`AIVec`/`MTE1–3`/`Fixpipe`/`Scalar`） |
| **智能体决策简报（`agent_brief.json`）** | **AI 编程智能体** | 紧凑结构化 JSON 摘要（`< 8 KB`）；MCP 侧超 `8,192 B` 回复自动原子落盘至 `.runs/<run_id>/` 并可通过 `read_artifact` 按 `4,096 B` 分片经 SHA-256 校验读取 |
| **9 个规范 CLI 与统一输出协议（`sim/cli/`）** | 开发者与自动化脚本 | 场景命令通过 `from_launch()` 接受 `--from-script`。全部命令支持 `--format text\|md\|json`、`--out` 原子落盘、`--json`（`mindie.result/1`）、`--stdout-only` 零落盘与 `--schema`（`mindie-cli-schema/1`）；非法字段与旧别名统一抛出退出码 `2` 的结构化 `SimDiagnosticError` |

独立回放以 `PhysicalKernelPlan`、原始 `StepRequest` 和 `EvaluatedOriginReceipt` 为输入。`project_sealed_winner` 校验计划、部署和工作负载摘要，核对请求作用域、准入模式、几何及显式副本分配，再以完整的 `occurrence_key` 关联端口、ABI 与耗时。重复、缺失或跨计划的执行证据会触发错误。读出报告无需重建 `Case` 或重新求值。

已安装的 wheel 通过 `mindie_agent.sim.bootstrap` 入口组公开 `builtin`。安装门禁在隔离环境加载 `register_stack_hooks` 并调用工厂，验证返回的 `StackHooks`、默认栈和硬件后端。

### 9 个规范 CLI 子命令与 Python SDK 速查

```bash
# 1. 双向因果归因与有序 Trace 首个分歧定位
mindie sim explain --from-script ./serve.sh --hardware a3 --phase decode --bs 16 --ctx 4096 --spec-field opt.fused_mc2
mindie sim explain --model qwen3-32b --hardware a3 --tp 4 --against-trace ./kernel_details.csv --format md --out ./explain.md

# 2. 单步时延/瓶颈预测（--step，默认）与服务级 TTFT/TPOT/吞吐预测（--service）
mindie sim predict --model qwen3-32b --hardware a3 --tp 4 --step --phase decode --bs 32 --ctx 8192 --format json
mindie sim predict --model qwen3-32b --hardware a3 --num-devices 8 --tp 4 --dp 2 --service --tpot-slo-ms 25 --stdout-only --json

# 3. 受控反事实多臂对比与组合干预（ModelingComparison）
mindie sim compare --model deepseek-v3.2 --hardware a3 --num-devices 16 --tp 2 --dp 8 --ep 16 \
  --arm mc2:opt.fused_mc2=1 --arm eplb:opt.force_eplb=true --combine both:mc2+eplb --format md

# 4. 预测内核与实测 Trace / 四层 Profiler 采集对账
mindie sim reconcile --model qwen3-32b --hardware a3 --tp 4 --trace ./kernel_details.csv --json

# 5. 并行/批大小/量化网格扫描（保留 OOM 与失败记录，支持 --budget-s 与主机安全预检）
mindie sim sweep --model qwen3-32b --hardware a3 --num-devices 8 --tp-grid 2,4,8 --batch-grid 8,16,32 --mode step --budget-s 60

# 6. 查询内置模型、昇腾硬件 SKU、架构预设与量化配方目录；检视或拟合硬件校准包
mindie sim catalog --hardware
mindie sim catalog qwen3-32b --format json
mindie sim calibrate --sku Ascend910_9362

# 7. 无状态多 SKU / 混部与 PD 分离 Pareto 上限求解、4D 效率拆解与 < 8 KB agent_brief
mindie sim ceiling --model qwen3-32b --skus Ascend910B4,Ascend910_9392 --devices-grid 4,8 \
  --deployment-mode compare_colocated_vs_pd --format json --stdout-only
```

在 Python 代码中可直接从顶层 `mindie_agent.sim` 导入强类型 clean-sheet 接口：`SimulationSpec`、`from_launch`、`UNSET`、`resolve_scenario`、`resolve_step`、`compute_resident_memory`、`compile_step`、`predict`、`analyze`、`compare`、`explain`、`reconcile`、`sweep`、`intervene`、`expert`、`CausalExplainMap`、`SimDiagnosticError` 与 `CanonicalOriginSpine`。

### 用数学表达式评估单个内核

`formula-score` 只需要硬件 SKU 和公式，在 CPU 上运行，无需模型权重、Trace 或 NPU。可传入执行主机上的 UTF-8 文件，或直接传入 JSON 对象。下面用 330 µs 作为 BF16 矩阵乘的示例实测耗时。

```bash
mindie sim formula-score --hardware Ascend950DT_9582 --measured-us 330 --format json \
  --formula-json '{"name":"projection","inputs":[{"name":"x","shape":[4096,4096],"dtype":"bf16"}],"weights":[{"name":"w","shape":[4096,4096],"dtype":"bf16"}],"outputs":[{"name":"y","shape":[4096,4096],"dtype":"bf16"}],"stages":[{"inputs":["x","w"],"einsum":"mk,nk->mn","output":"y","tile_m":128,"tile_n":128}]}'
```

Python 调用方可从 `mindie_agent.sim.api` 导入 `FormulaTensorSpec`、`ContractionStage`、`VectorStage`、`FormulaKernelSpec`、`evaluate_formula_kernel` 和 `score_measured_kernel`。`FormulaKernelSpec.from_math` 与 `build_formula_kernel_from_math` 构造相同的不可变工作量记录。按执行顺序声明各阶段，每个结果张量只能有一个生产者。也可显式提供 `equations`、形如 `[["bf16",137438953472]]` 的 `matrix_flops`、`vector_ops_fp32` 和 `fixpipe_bytes`。同一份输入不能混用手工算术计数和数学阶段。

- `modeling/formula_math.py` 将二元收缩的自由轴和归约轴长度相乘，再乘以二。`precision` 指定 Cube 模式，目标张量的 dtype 决定 FIX 写回字节。`mk,enk->mn` 为每个紧凑行选一个专家，`emk,enk->emn` 允许补齐。用 `expert_token_distribution` 声明有效行数，或用 `active_groups` 指定均匀分配的活跃组数。最忙活跃专家与平均活跃专家的行数之比用于估计负载偏斜。低比特尾部独立按行补齐，MX 每 32 个元素计入一份缩放因子。
- 向量阶段按算法统计标量操作，比较和超越函数各计一次。例如，top-k 默认重复选取，设置 `topk_method` 为 `tournament` 可改用补齐后的二叉树，并在每轮只更新胜出路径。加权求和为每个元素做一次乘法，每行做比元素数少一次的加法。`elementwise` 超过一次操作时用 `ops_per_element` 指定次数。
- 默认 `sram_verified=true` 表示调用方确认分块后的 `intermediates` 可驻留片上。已知分块大小时传入 `sram_working_set_bytes`，或设 `sram_verified=false` 以同时存活的中间张量峰值核算。显式容量进一步限制参与核的 UB 和 L1 预算。溢出时每个溢出张量各计一次 HBM 写入和读取，并记录诊断。设置 `spill_on_sram_overflow=false` 可直接拒绝溢出。
- `modeling/formula_supply.py` 解析单 Die 标称峰值与内置原语表。单独传入 Python `Device` 时，物理总线保留声明值，显式提供原语表时采用该表。`modeling/formula.py` 对 Cube、FIX、向量、方向性 HBM 及显式 MTE2/MTE3、L2、链路取物理服务时间的最大值。共享 Cube 的多种精度串行累计。`l_star_us` 等于 `resource_limit_us`。标定服务时间、P01 冷传输、整数波次、负载偏斜、启动下限和 P13 屏障只影响 `projected_us`。投影依赖声明的执行条件，只有汇总 FIX 标定时可能高估片上传输耗时。
- `modeling/formula_scorecard.py` 给出算术强度、Cube 与 HBM 的分界点、各流水线下界、实测速率和实测耗时相对物理下界的倍数。向量操作计入总工作量。MFU 按 Cube FLOPs 和主导精度峰值计算，纯向量内核的 MFU 为零。MBU 使用必需流量的实际读写比例。缺实测时，相关指标序列化为 `null`。`headroom_x` 只表示潜在加速比的上界。

`schema/roofline.py` 和 CLI 共享两档门槛。物理下界超过实测耗时的 102% 时优先判定为倒挂。物理下界小于 15 µs 时，实测不超过投影的 1.5 倍即通过，超过 1.5 倍且不超过 2 倍时警告，再高则失败。其他内核按下表判定。

| 主导资源 | 指标 | `deepseek_strict` | `standard` | 低于门槛的警告区间 |
| --- | --- | --- | --- | --- |
| Cube | MFU | 0.90 | 0.85 | 0.05 |
| HBM | MBU | 0.55 | 0.50 | 0.07 |
| FIX、向量、链路、显式搬运或 L2 | 物理下界 / 实测耗时 | 0.70 | 0.60 | 无 |

`fail_below_bar` 和 `fail_physics_inversion` 返回退出码 3，并保留完整评分卡。`pass`、`warn_headroom` 和 `unmeasured` 返回 0。

---

## 8. 架构与文档双向同构清单（`AG015-A`）

`scripts/ci/sim/check_arch_governance.py` 中的 `AG015-A` 要求 `mindie_agent/sim/` 下的每个受管文件（`.py`、`.c`、`.h` 或 `.json`）归属唯一子系统。清单中的 17 个子系统 ID 和允许依赖边（`allowed_edges`）须与紧随其后的 Mermaid 流程图中的实线节点和箭头精确 1:1 一致。箭头从导入方指向被导入方，每条跨子系统的运行时导入都须由清单授权。中英文版共用同一份字节级一致的 JSON 清单与依赖图。

Sim 预门禁同时通过 `scripts/ci/check_sim_hub_dag.py --phase all --strict-leaf-purity` 检查完整的模块导入 DAG、L3 叶子纯度、`DAG-FE-WALL`（禁止后端导入 `sim/frontend/`）与 `SIM-PURITY-01`（禁止 `catalog/obligation_deriver.py` 导入 `sim/frontend/`），要求 Hub 组和叶子组的成环强连通分量（SCC）均为零。

### L0 IR、四类张量几何与全量类型化

- `ir/tensor_geometry.py` 定义四类正交张量几何契约（`LogicalTensorGeom`、`AllocatedStorageGeom`、`AbiPhysicalViewGeom`、`StepAccessFootprint`），彻底隔离数学维度、驻留池、ABI 视图与单步访存足迹。
- `ir/conservation.py` 与 `catalog/obligation_deriver.py` 定义步边界独立源义务账本（`SourceObligationLedger`、`StepBoundary`、`admit_logical_graph`、`VerifiedLogicalProgram`），在物理降阶前独立守恒验证前端输出。
- `ir/comparison.py` 与 `modeling/comparison.py` 定义受控单引擎反事实对比契约（`ModelingComparison`、`IncrementalMatrixEntry`、`MinimalNpuExperiment`）；`explain/trace_map.py` 定义与 IR 哈希隔离的 `CausalExplainMap`。
- `ir/op_semantics.py` 将 `OpAlgebraicSemantics` 定义为包含 12 个分支的封闭联合类型；`ir/leaf_specs.py` 中的 `AicpuCommKernelSpec` 是封闭联合类型 `LeafKernelSpec` 的第 12 个独立变体。
- `ir/window_lag.py` 定义 `TransferOffloadSemantics` 和 `PositiveLagWindowSpec`，用四条公理规定正滞后窗口的信用额度与切割约束。
- `ir/bindings.py` 定义带 `$slot`、`$f64`、`$tuple` 和 `$type` 标签的双射线格式编解码器 `sim.canonical_wire/2`，静态门禁 `TT09_CODEC_BIJECTION` 要求 `canonical_fields()` 无条件输出数据类声明及继承字段，`ir/` 禁止 `compare=False`。
- `ir/comm_group_algebra.py` 定义按 `("tp", "pcp", "pp", "dp")` 排列的混合进制 Rank 格有序纤维；`ir/subgraph_conservation.py` 定义 `SemanticWorkItem` 与 `SubgraphConservationReceipt`；`ir/graph_rewriter.py` 提供保持拓扑序与状态归属不变式的受控 def-use SSA 改写原语。

<!-- ag015:architecture-manifest:start -->
```json
{
  "schema": "mindie-sim.ag015-architecture-manifest/1",
  "bilingual_mirror_required": true,
  "subsystems": [
    {
      "id": "L0_SCHEMA",
      "layer": "L0",
      "interface": "ir/tensor_geometry.py defines the four orthogonal tensor geometries; ir/conservation.py defines independent step-boundary obligations; ir/comparison.py and ir/modeling_contracts.py define read-only comparison and execution reports; schema/{runtime,scenario,stack}_*.py own decomposed typed contracts.",
      "selectors": [
        "mindie_agent/sim/schema/**",
        "mindie_agent/sim/_data/certification/*.json",
        "mindie_agent/sim/coverage/**",
        "mindie_agent/sim/ir/**"
      ],
      "allowed_edges": []
    },
    {
      "id": "L0_SPEC",
      "layer": "L0",
      "interface": "spec/types.py owns pure-intent SimulationSpec (6 orthogonal groups + ExpertOverrides + UNSET); spec/launch.py owns unified 6-in-1 zero-execution from_launch(); spec/diagnostics.py owns structured SimDiagnosticError.",
      "selectors": [
        "mindie_agent/sim/spec/**"
      ],
      "allowed_edges": [
        "L0_SCHEMA"
      ]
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
      "interface": "The sealed ABI matrices distinguish scale-free BF16 Engram gathers from INT8 and MXFP8 gathers with a scale plane.",
      "selectors": [
        "mindie_agent/sim/backends/**",
        "mindie_agent/sim/primitives/**",
        "mindie_agent/sim/hardware_derivation.py",
        "mindie_agent/sim/custom_hardware.py",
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
      "interface": "catalog/obligation_deriver.py derives step obligations independently under SIM-PURITY-01 without importing sim/frontend/.",
      "selectors": [
        "mindie_agent/sim/catalog/**",
        "mindie_agent/sim/model_catalog.py",
        "mindie_agent/sim/feature_mechanisms.py",
        "mindie_agent/sim/_data/model_configs/*.json",
        "mindie_agent/sim/_data/checkpoints/*.json"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI"
      ]
    },
    {
      "id": "L2_RESOLVE",
      "layer": "L2",
      "interface": "resolve/{scenario,step,memory,stack_rules,stack_solvers,quantization,deployment,stack_hooks}.py lower SimulationSpec into static ResolvedScenario, Stage-1 ResidentMemoryReceipt, and dynamic ResolvedStep using declarative _data/stacks/*.json profiles.",
      "selectors": [
        "mindie_agent/sim/resolve/**",
        "mindie_agent/sim/_data/stacks/*.json"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L0_SPEC",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG"
      ]
    },
    {
      "id": "L2_HUB_RESOLVERS",
      "layer": "L2",
      "selectors": [
        "mindie_agent/sim/hub/__init__.py",
        "mindie_agent/sim/hub/abi/__init__.py",
        "mindie_agent/sim/hub/abi/port_projection.py",
        "mindie_agent/sim/hub/abi/query_attention.py",
        "mindie_agent/sim/hub/abi/query_indexer.py",
        "mindie_agent/sim/hub/abi/resolver.py",
        "mindie_agent/sim/hub/abi/rule_engine.py",
        "mindie_agent/sim/hub/abi/signatures.py",
        "mindie_agent/sim/hub/abi/spec_loader.py",
        "mindie_agent/sim/hub/abi/types.py",
        "mindie_agent/sim/hub/abi_resolver.py",
        "mindie_agent/sim/hub/feature_resolver.py",
        "mindie_agent/sim/hub/hardware_env.py",
        "mindie_agent/sim/hub/quant_resolver.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG"
      ]
    },
    {
      "id": "L2_ENGINE_RUNTIME",
      "layer": "L2",
      "selectors": [
        "mindie_agent/sim/prediction/runtime/**",
        "mindie_agent/sim/prediction/engine_periodic/**",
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
        "L2_PROGRAM_SCHED"
      ]
    },
    {
      "id": "L2_PROGRAM_SCHED",
      "layer": "L2",
      "selectors": [
        "mindie_agent/sim/prediction/program/**",
        "mindie_agent/sim/prediction/scheduling/**",
        "mindie_agent/sim/prediction/values/**",
        "mindie_agent/sim/prediction/binding_provenance.py",
        "mindie_agent/sim/prediction/mechanism.py",
        "mindie_agent/sim/prediction/native_binding.py",
        "mindie_agent/sim/prediction/physical_recipe_base.py",
        "mindie_agent/sim/prediction/results.py",
        "mindie_agent/sim/prediction/streams.py",
        "mindie_agent/sim/prediction/tensors.py",
        "mindie_agent/sim/prediction/lowering.py",
        "mindie_agent/sim/prediction/ssa/**",
        "mindie_agent/sim/prediction/ssa_builder.py",
        "mindie_agent/sim/prediction/structure_groups.py",
        "mindie_agent/sim/prediction/structure_types.py",
        "mindie_agent/sim/prediction/fusion_regions.py",
        "mindie_agent/sim/prediction/superkernel_fusion.py",
        "mindie_agent/sim/prediction/ownership.py",
        "mindie_agent/sim/prediction/projections.py",
        "mindie_agent/sim/prediction/rewrite_mhc_rules.py",
        "mindie_agent/sim/prediction/transactions.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L2_HUB_RESOLVERS",
        "L2_ENGINE_RUNTIME",
        "L2_COLLECTIVES",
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
        "mindie_agent/sim/prediction/sharding/ports_geometry.py",
        "mindie_agent/sim/prediction/sharding/ports_projection.py",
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
        "mindie_agent/sim/prediction/execution/leaf_replay.py",
        "mindie_agent/sim/prediction/execution/matrix_replay.py",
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
        "mindie_agent/sim/prediction/disaggregated/**",
        "mindie_agent/sim/prediction/pd_connector/**",
        "mindie_agent/sim/prediction/__init__.py",
        "mindie_agent/sim/prediction/api.py",
        "mindie_agent/sim/prediction/body_evaluation.py",
        "mindie_agent/sim/prediction/call_builders.py",
        "mindie_agent/sim/prediction/evaluation.py",
        "mindie_agent/sim/prediction/feedforward.py",
        "mindie_agent/sim/prediction/graph_analysis.py",
        "mindie_agent/sim/prediction/implementation_selection.py",
        "mindie_agent/sim/prediction/operator_analysis.py",
        "mindie_agent/sim/prediction/rewrite.py",
        "mindie_agent/sim/prediction/semantic_regions.py",
        "mindie_agent/sim/prediction/structure.py",
        "mindie_agent/sim/prediction/transforms.py",
        "mindie_agent/sim/prediction/network/__init__.py",
        "mindie_agent/sim/prediction/network/analysis.py",
        "mindie_agent/sim/prediction/network/attribution.py",
        "mindie_agent/sim/prediction/network/capacity_window.py",
        "mindie_agent/sim/prediction/network/cost.py",
        "mindie_agent/sim/prediction/network/peaks.py",
        "mindie_agent/sim/prediction/network/sla.py"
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
        "L4_HUB_SPINE"
      ]
    },
    {
      "id": "L4_HUB_SPINE",
      "layer": "L4",
      "selectors": [
        "mindie_agent/sim/hub/evaluator.py",
        "mindie_agent/sim/hub/graph_rewrite.py",
        "mindie_agent/sim/hub/leaf_registry.py",
        "mindie_agent/sim/hub/lowering/__init__.py",
        "mindie_agent/sim/hub/lowering/abi_ports.py",
        "mindie_agent/sim/hub/lowering/abi_query.py",
        "mindie_agent/sim/hub/lowering/compile.py",
        "mindie_agent/sim/hub/lowering/contraction_operands.py",
        "mindie_agent/sim/hub/lowering/contractions.py",
        "mindie_agent/sim/hub/lowering/kernel_spec.py",
        "mindie_agent/sim/hub/lowering/physical_inputs.py",
        "mindie_agent/sim/hub/lowering/seal.py",
        "mindie_agent/sim/hub/lowering/semantics.py",
        "mindie_agent/sim/hub/lowering/specs_domain.py",
        "mindie_agent/sim/hub/lowering/specs_matrix_attn.py",
        "mindie_agent/sim/hub/lowering/ssa_ops.py",
        "mindie_agent/sim/hub/lowering/types.py",
        "mindie_agent/sim/hub/lowering/values.py",
        "mindie_agent/sim/hub/roofline.py",
        "mindie_agent/sim/hub/spine.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L2_RESOLVE",
        "L2_HUB_RESOLVERS",
        "L2_ENGINE_RUNTIME",
        "L2_PROGRAM_SCHED",
        "L2_COLLECTIVES",
        "L2_CAPACITY_OFFLOAD",
        "L3_OPERATORS_SHARDING",
        "L5B_MODELING_SOLVE_EXPORT_CLI"
      ]
    },
    {
      "id": "L5A_FRONTEND",
      "layer": "L5a",
      "interface": "Clean-sheet mechanism micro-capsules and driver isolated behind DAG-FE-WALL (zero incoming edges from L0..L4); emits pure-SSA LogicalModelGraph with 4 orthogonal tensor geometries.",
      "selectors": [
        "mindie_agent/sim/frontend/**"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L0_SPEC",
        "L1_CATALOG",
        "L2_RESOLVE",
        "L2_ENGINE_RUNTIME",
        "L2_PROGRAM_SCHED",
        "L2_COLLECTIVES",
        "L4_HUB_SPINE"
      ]
    },
    {
      "id": "L5B_EXPLAIN",
      "layer": "L5b",
      "interface": "Detached 1:N / N:1 CausalExplainMap and --against-trace first-divergence attribution; imports L0_SCHEMA only so explanation prose never perturbs IR hashes.",
      "selectors": [
        "mindie_agent/sim/explain/**"
      ],
      "allowed_edges": [
        "L0_SCHEMA"
      ]
    },
    {
      "id": "L5B_MODELING_SOLVE_EXPORT_CLI",
      "layer": "L5b",
      "interface": "Counterfactual ModelingComparison, Agent API (agent/**), canonical 9-subcommand CLI (cli/**), sweeps, modeling bounds, and zero-math read-only export/**.",
      "selectors": [
        "mindie_agent/sim/modeling/**",
        "mindie_agent/sim/sweep/**",
        "mindie_agent/sim/solve.py",
        "mindie_agent/sim/reporting.py",
        "mindie_agent/sim/runtime_advisor.py",
        "mindie_agent/sim/sku_comparison.py",
        "mindie_agent/sim/export/**",
        "mindie_agent/sim/agent/**",
        "mindie_agent/sim/cli/**",
        "mindie_agent/sim/onboarding/**",
        "mindie_agent/sim/prediction/spine.py",
        "mindie_agent/sim/api.py",
        "mindie_agent/sim/dfx_trace.py",
        "mindie_agent/sim/__init__.py",
        "mindie_agent/sim/__main__.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L0_SPEC",
        "L1_WORKLOAD",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L2_RESOLVE",
        "L2_HUB_RESOLVERS",
        "L2_ENGINE_RUNTIME",
        "L2_PROGRAM_SCHED",
        "L2_COLLECTIVES",
        "L2_CAPACITY_OFFLOAD",
        "L3_OPERATORS_SHARDING",
        "L4_HUB_SPINE",
        "L5A_FRONTEND",
        "L5B_EXPLAIN",
        "L5_OBSERVATIONS_SSOT"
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
        "mindie_agent/sim/prediction/structure_graph.py",
        "mindie_agent/sim/prediction/structure_inputs.py",
        "mindie_agent/sim/prediction/structure_physical.py",
        "mindie_agent/sim/prediction/structure_scan.py",
        "mindie_agent/sim/prediction/structure_subgraph_abi.py",
        "mindie_agent/sim/prediction/structure_subgraphs.py"
      ],
      "allowed_edges": [
        "L0_SCHEMA",
        "L0_SPEC",
        "L1_HW_PRIM_ABI",
        "L1_CATALOG",
        "L2_RESOLVE",
        "L2_HUB_RESOLVERS",
        "L2_ENGINE_RUNTIME",
        "L2_PROGRAM_SCHED",
        "L2_COLLECTIVES",
        "L3_OPERATORS_SHARDING",
        "L4_HUB_SPINE",
        "L5A_FRONTEND",
        "L5B_MODELING_SOLVE_EXPORT_CLI"
      ]
    }
  ]
}
```
<!-- ag015:architecture-manifest:end -->

### 分层子系统依赖图

```mermaid
flowchart TD
    L0_SCHEMA["L0_SCHEMA (L0)<br/>ir/** (tensor_geometry, conservation, comparison, modeling_contracts, graph_rewriter, unified DTypeCode), schema/** (runtime_*, scenario_*, stack_*, parallel, bench_matrix), coverage/**, _data/certification/*.json"]
    L0_SPEC["L0_SPEC (L0)<br/>spec/** (SimulationSpec 6 groups + ExpertOverrides + UNSET, unified 6-in-1 zero-execution from_launch, SimDiagnosticError, CompositionReceipt)"]
    L1_WORKLOAD["L1_WORKLOAD (L1)<br/>workload/**, _data/workloads/*.json<br/>Session workload profiles and bounded token-count ingress"]
    L1_HW_PRIM_ABI["L1_HW_PRIM_ABI (L1)<br/>backends/**, primitives/**, hardware_derivation.py, custom_hardware.py, _data/{abi,primitives,profiles}/*.json<br/>Ascend + Neutral Primitives ONLY (AG015-C), Single PrimitiveTable SSOT (AG019)"]
    L1_CATALOG["L1_CATALOG (L1)<br/>catalog/** (incl. obligation_deriver.py under SIM-PURITY-01), model_catalog.py, feature_mechanisms.py, _data/{model_configs,checkpoints}/*.json"]
    L2_RESOLVE["L2_RESOLVE (L2)<br/>resolve/** (scenario, step, memory, stack_rules*, stack_solvers, quantization, deployment, stack_hooks), _data/stacks/*.json<br/>Static ResolvedScenario, Stage-1 ResidentMemoryReceipt, dynamic ResolvedStep"]
    L2_HUB_RESOLVERS["L2_HUB_RESOLVERS (L2)<br/>hub/abi/** (9 table-driven modules, zero sibling private imports), hub/{abi_resolver,feature_resolver,hardware_env,quant_resolver}.py"]
    L2_ENGINE_RUNTIME["L2_ENGINE_RUNTIME (L2)<br/>prediction/{runtime,engine_periodic}/**, engine.py, graph.py, network/{exposed_*,metrics,resource_attribution,step_metrics,unmodeled_gate}.py<br/>Discrete-event Engine (Python + C11 ABI v2), directional L2 residency"]
    L2_PROGRAM_SCHED["L2_PROGRAM_SCHED (L2)<br/>prediction/{program,scheduling,values,ssa}/**, ssa_builder.py, binding_provenance.py, structure_types.py, structure_groups.py, fusion_regions.py"]
    L2_COLLECTIVES["L2_COLLECTIVES (L2)<br/>prediction/collectives/** (incl. directed_obligations.py, port_geometry.py, reshard_projection.py, moe_transport.py), sharding/{local_tp,ports_geometry,ports_projection,routing,sequence_parallel}.py, communication.py, topology.py"]
    L2_CAPACITY_OFFLOAD["L2_CAPACITY_OFFLOAD (L2)<br/>prediction/{capacity,cache_path,cache_execution,offload}/**, cache_representation.py, memory_traffic.py, prefix_reads.py, memory_accounting.py"]
    L3_OPERATORS_SHARDING["L3_OPERATORS_SHARDING (L3)<br/>prediction/operators/** (22 families, 66 modules), prediction/execution/** (incl. leaf_replay.py, matrix_replay.py), scheduler/**, fusion/**, disaggregated/**, pd_connector/**, semantic_regions.py"]
    L4_HUB_SPINE["L4_HUB_SPINE (L4)<br/>hub/lowering/** (15 pure-SSA modules incl. contraction_operands.py & ssa_ops.py), hub/{evaluator,graph_rewrite,leaf_registry,roofline,spine}.py"]
    L5A_FRONTEND["L5A_FRONTEND (L5a — DAG-FE-WALL)<br/>frontend/** (21 mechanism micro-capsule & driver modules; zero incoming edges from L0..L4)<br/>Pure-SSA LogicalModelGraph + 4 orthogonal tensor geometries"]
    L5B_EXPLAIN["L5B_EXPLAIN (L5b — Detached Explain Side-Table)<br/>explain/** (CausalExplainMap, --against-trace diff_trace.py, render.py)<br/>Imports L0_SCHEMA only; zero IR hash perturbation"]
    L5B_MODELING_SOLVE_EXPORT_CLI["L5B_MODELING_SOLVE_EXPORT_CLI (L5b)<br/>agent/**, cli/** (9 canonical commands), modeling/** (ModelingComparison & dual bounds), export/** (read-only AG018), sweep/**, solve.py, reporting.py, runtime_advisor.py, sku_comparison.py, onboarding/**"]
    L5_OBSERVATIONS_SSOT["L5_OBSERVATIONS_SSOT (L5b)<br/>observations/**, structure/**, calibration/**, reconciliation/**, prediction/structure_{graph,inputs,physical,scan,subgraph_abi,subgraphs}.py, cohort_accuracy.py, study.py"]

    subgraph RETIRED["Retired Pre-Rewrite Shells (Excluded from AG015-A Runtime Graph)"]
        W0_RET["Legacy dual-track operator shells, monolithic schema records, and pre-rewrite frontend/compose/stack/public wrappers were physically removed and locked out by AG026, AG027, and DAG-FE-WALL."]
    end

    L0_SPEC --> L0_SCHEMA
    L1_WORKLOAD --> L0_SCHEMA
    L1_HW_PRIM_ABI --> L0_SCHEMA
    L1_CATALOG --> L0_SCHEMA
    L1_CATALOG --> L1_HW_PRIM_ABI

    L2_RESOLVE --> L0_SCHEMA
    L2_RESOLVE --> L0_SPEC
    L2_RESOLVE --> L1_HW_PRIM_ABI
    L2_RESOLVE --> L1_CATALOG

    L2_HUB_RESOLVERS --> L0_SCHEMA
    L2_HUB_RESOLVERS --> L1_HW_PRIM_ABI
    L2_HUB_RESOLVERS --> L1_CATALOG

    L2_ENGINE_RUNTIME --> L0_SCHEMA
    L2_ENGINE_RUNTIME --> L2_PROGRAM_SCHED

    L2_PROGRAM_SCHED --> L0_SCHEMA
    L2_PROGRAM_SCHED --> L1_HW_PRIM_ABI
    L2_PROGRAM_SCHED --> L1_CATALOG
    L2_PROGRAM_SCHED --> L2_HUB_RESOLVERS
    L2_PROGRAM_SCHED --> L2_ENGINE_RUNTIME
    L2_PROGRAM_SCHED --> L2_COLLECTIVES
    L2_PROGRAM_SCHED --> L4_HUB_SPINE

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
    L2_CAPACITY_OFFLOAD --> L3_OPERATORS_SHARDING

    L3_OPERATORS_SHARDING --> L0_SCHEMA
    L3_OPERATORS_SHARDING --> L1_HW_PRIM_ABI
    L3_OPERATORS_SHARDING --> L1_CATALOG
    L3_OPERATORS_SHARDING --> L2_HUB_RESOLVERS
    L3_OPERATORS_SHARDING --> L2_ENGINE_RUNTIME
    L3_OPERATORS_SHARDING --> L2_PROGRAM_SCHED
    L3_OPERATORS_SHARDING --> L2_COLLECTIVES
    L3_OPERATORS_SHARDING --> L2_CAPACITY_OFFLOAD
    L3_OPERATORS_SHARDING --> L4_HUB_SPINE

    L4_HUB_SPINE --> L0_SCHEMA
    L4_HUB_SPINE --> L1_HW_PRIM_ABI
    L4_HUB_SPINE --> L1_CATALOG
    L4_HUB_SPINE --> L2_RESOLVE
    L4_HUB_SPINE --> L2_HUB_RESOLVERS
    L4_HUB_SPINE --> L2_ENGINE_RUNTIME
    L4_HUB_SPINE --> L2_PROGRAM_SCHED
    L4_HUB_SPINE --> L2_COLLECTIVES
    L4_HUB_SPINE --> L2_CAPACITY_OFFLOAD
    L4_HUB_SPINE --> L3_OPERATORS_SHARDING
    L4_HUB_SPINE --> L5B_MODELING_SOLVE_EXPORT_CLI

    L5A_FRONTEND --> L0_SCHEMA
    L5A_FRONTEND --> L0_SPEC
    L5A_FRONTEND --> L1_CATALOG
    L5A_FRONTEND --> L2_RESOLVE
    L5A_FRONTEND --> L2_ENGINE_RUNTIME
    L5A_FRONTEND --> L2_PROGRAM_SCHED
    L5A_FRONTEND --> L2_COLLECTIVES
    L5A_FRONTEND --> L4_HUB_SPINE

    L5B_EXPLAIN --> L0_SCHEMA

    L5B_MODELING_SOLVE_EXPORT_CLI --> L0_SCHEMA
    L5B_MODELING_SOLVE_EXPORT_CLI --> L0_SPEC
    L5B_MODELING_SOLVE_EXPORT_CLI --> L1_WORKLOAD
    L5B_MODELING_SOLVE_EXPORT_CLI --> L1_HW_PRIM_ABI
    L5B_MODELING_SOLVE_EXPORT_CLI --> L1_CATALOG
    L5B_MODELING_SOLVE_EXPORT_CLI --> L2_RESOLVE
    L5B_MODELING_SOLVE_EXPORT_CLI --> L2_HUB_RESOLVERS
    L5B_MODELING_SOLVE_EXPORT_CLI --> L2_ENGINE_RUNTIME
    L5B_MODELING_SOLVE_EXPORT_CLI --> L2_PROGRAM_SCHED
    L5B_MODELING_SOLVE_EXPORT_CLI --> L2_COLLECTIVES
    L5B_MODELING_SOLVE_EXPORT_CLI --> L2_CAPACITY_OFFLOAD
    L5B_MODELING_SOLVE_EXPORT_CLI --> L3_OPERATORS_SHARDING
    L5B_MODELING_SOLVE_EXPORT_CLI --> L4_HUB_SPINE
    L5B_MODELING_SOLVE_EXPORT_CLI --> L5A_FRONTEND
    L5B_MODELING_SOLVE_EXPORT_CLI --> L5B_EXPLAIN
    L5B_MODELING_SOLVE_EXPORT_CLI --> L5_OBSERVATIONS_SSOT

    L5_OBSERVATIONS_SSOT --> L0_SCHEMA
    L5_OBSERVATIONS_SSOT --> L0_SPEC
    L5_OBSERVATIONS_SSOT --> L1_HW_PRIM_ABI
    L5_OBSERVATIONS_SSOT --> L1_CATALOG
    L5_OBSERVATIONS_SSOT --> L2_RESOLVE
    L5_OBSERVATIONS_SSOT --> L2_HUB_RESOLVERS
    L5_OBSERVATIONS_SSOT --> L2_ENGINE_RUNTIME
    L5_OBSERVATIONS_SSOT --> L2_PROGRAM_SCHED
    L5_OBSERVATIONS_SSOT --> L2_COLLECTIVES
    L5_OBSERVATIONS_SSOT --> L3_OPERATORS_SHARDING
    L5_OBSERVATIONS_SSOT --> L4_HUB_SPINE
    L5_OBSERVATIONS_SSOT --> L5A_FRONTEND
    L5_OBSERVATIONS_SSOT --> L5B_MODELING_SOLVE_EXPORT_CLI

    W0_RET -. "physically removed" .-> L5A_FRONTEND

    style RETIRED fill:#fff0f0,stroke:#c00,stroke-dasharray: 5 5
    style W0_RET fill:#ffe0e0,stroke:#c00,stroke-dasharray: 5 5
```

---

## 延伸阅读

- [MindIE-Agent 系统架构](../architecture.md)：单包分层全景、无守护进程集群协调与跨引擎懒加载桥接。
- [AI Agent 集成架构（AI-Agent-as-a-User）](./agent-integration.md)：9 大编程宿主适配与 `agent_brief.json` 智能体消费闭环。
- [CLI、MCP 网关与知识检索参考](../cli-and-mcp.md) · [多平台与实机端到端巡检验证](../verification.md) · [文档防漂移治理规范](../doc-governance.md)
