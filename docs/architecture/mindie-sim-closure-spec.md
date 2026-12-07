# MindIE-Sim 闭环规范与形式化契约

[English](./mindie-sim-closure-spec.en.md) · [MindIE-Sim 架构](./mindie-sim.md) · [系统架构](../architecture.md) · [验证体系](../verification.md) · [术语表](../glossary.md)

本规范为 `mindie_agent/sim` 与 `mindie_agent/profiler/reconcile` 提供唯一跨四端（Lean 4 定理、双语规范、Python 生产契约、独立 Oracle 与门禁测试）的机械闭环契约。全部 `34` 项受管不变量均以 `INV-*` 作为共同主键。

---

## 1. 单根因果流水线与反“第二张皮”六项定理

令原始输入为 `X = (ModelSpec, RawCheckpointHeader, Hardware, Stack, StepRequest)`，运行态确定性上下文为 `z`。全仓仿真被约束为唯一无旁路的复合映射：

1. **定理 1（类型代数封闭性）**：`mindie_agent/sim` 全包受 `LOCKED_TOTAL_TYPED_DIRS` 强类型与 `TT01–TT08` 静态门禁约束；禁止未登记弱类型字典袋（如算子 `.metadata` 键值对）与 `field(compare=False)` 隐藏侧车。
2. **定理 2（源义务守恒与生产者端口闭合）**：独立于 `frontend/` 节点生成器，直接由 `(X, z, E)` 构造源参数与状态效果义务账本 `Lambda`，强制验证 `obligations(G0) == Lambda`（含逐层 `bias`/`scale`、持久化权重/KV 缓冲与未读 KV 写），并拒绝悬空生产者端口。
3. **定理 3（单步唯一写者）**：每个 `(scope, layer, projection_or_expert, port, feature)` 坐标全仓仅由 `ResolvedStepEnvironment` 写入一次，下游仅允许只读投影与一致性核验。
4. **定理 4（唯一类型化逻辑图与变换见证）**：所有图改写与 `legalize_physical_plan` 必须通过外部带角色端口双射、算子代数律（含转置与归约序）、仿射地址合法性与 ABI 连续性/strided 校验。
5. **定理 5（计划密封契约与跨进程纯字节重放）**：完整执行输入、静态驻留与真实 `LeafExecutionProgram` 封入 `PhysicalKernelPlan`；`evaluator` 不读取未封存外部状态 `Z`，并在跨进程纯声明字段/纯字节重放中产生全等 `receipt_sha256`，同时由独立 Oracle 锚定算术正确性。
6. **定理 6（唯一收据构造器与观测不变性）**：`EvaluatedOriginReceipt` 仅允许在唯一评估咽喉构造，所有 SDK/CLI/Export 视图均为其只读投影；替换任意实测 `Obs` 行时，预测侧 nominal 图、ABI 判决与 `(P.sha256, R.sha256)` 必须严格不变。

---

## 2. 四端机械联动规范（INV-* 唯一主键）

每个 `INV-*` 主键必须在以下四端同时登记且互相等价：

- **Lean 形式化层**包含原有的 73 条闭环定理及 Wave 5C2 新增的 210 条。两个模块共 283 条闭环定理。公理检查目标汇集这 283 项和 37 项核心检查。固定工具链为 Lean 4.14.0，要求零 `sorryAx` 和零自定义公理。 [公理检查](../../formal/AxiomCheck.lean)
- **双语规范层**：本文档与英文配对文档 `docs/architecture/mindie-sim-closure-spec.en.md` 保持 1:1 `##` 二级标题数与完全一致的 `34` 项 `### INV-*` 顺序，严禁出现本机绝对路径，示例地址与主机名仅使用 RFC 5737 网段与 `.example` 域名。
- **Python 生产契约层**：由真实生产模块与限定符号所有权承载，在 `tests/sim/spec_oracle/closure_manifest.json` 登记目标关闭波次 `closes_in`；已关闭波次必须在生产所有者源码中显式携带对应 `INV-*` 契约标签，且所属波次文件全部纳入强类型锁定。
- **独立 Oracle 与测试层**：`tests/sim/spec_oracle/oracles.py` 仅使用 Python 标准库提供零生产耦合参考实现，`tests/sim/runtime/test_formal_lean_locks.py` 强制校验四端双射、Oracle 真实调用及同构字典红转绿单调棘轮。

---

## 3. 三十四项形式化闭环不变量（INV-*）

### INV-SCALE-SPAN

- **输入与单位**：全局一维张量半开区间 `[lo, hi)`（元素索引，`Nat`）与全局预分组宽度 `g`（元素/组，`Nat`）。
- **数学规则**：当 `lo < hi` 且 `0 < g` 时，区间覆盖的全局量化组集合双射对应闭区间 `[lo / g, (hi - 1) / g]`，基数为 `(hi - 1) / g - lo / g + 1`；非对齐平移会改变跨组个数，严禁退化为仅由宽度 `hi - lo` 计算。
- **Lean 定理**：`quotient_image_interval`、`scale_group_enumeration`、`scale_group_cardinality`、`globalScaleGroups_empty`、`scale_group_translation`、`unaligned_translation_changes_count`。
- **生产所有者与测试**：`mindie_agent.sim.ir.linear_sharding:derive_reshard` · `oracle_global_scale_groups` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_scale_span`。
- **实测基线与关闭波次**：`[3, 7)`（`g = 4`）跨两组应计 `6 B`，当前基线漏掉起始偏移计 `5 B`；目标波次 `5B2`。

### INV-POINTWISE-GATE

- **输入与单位**：阈值百分比 `limit_pct` 与原始未舍入 `(predicted, observed)` 序列。
- **数学规则**：逐点上界蕴含总和上界，但均值达标不能反推逐点达标；全部入口对 `(0, 0)` 统一采用可测 `0.0%` 语义。
- **Lean 定理**：`pointwise_implies_sum_bound`、`aggregate_converse_fails`。
- **生产所有者与测试**：`mindie_agent.profiler.reconcile.law5_and_waterfall:grade_accuracy` · `oracle_pointwise_gate` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_pointwise_gate`。
- **实测基线与关闭波次**：`9` 个 `0%` 点加 `1` 个 `7%` 越界点在 `6%` 档位下被均值 `0.7%` 放行，且 `effective_ape_pct(0.0, 0.0)` 抛异常分歧；目标波次 `5A`。

### INV-WINDOW-GROUP

- **输入与单位**：带流/步窗口键的时间有序观测记录序列。
- **数学规则**：前缀连续计数恒不大于全序列按键聚合计数，且在目标键被异流记录打断后严格小于后者；窗口完整性当且仅当步元数据非空且边界全真。
- **Lean 定理**：`prefix_count_le_full`、`prefix_count_strict_iff_reappearance`、`window_complete_iff`。
- **生产所有者与测试**：`mindie_agent.profiler.reconcile.layers:select_scoped_window` · `oracle_select_window` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_window_group`。
- **实测基线与关闭波次**：`A1, B1, A2` 被相邻分组截成 `1` 条，空步元数据被空集全称量词误判为 `complete`；目标波次 `5A`。

### INV-PLAN-IDENTITY

- **输入与单位**：逐层带角色量化与偏置义务集合 `{(layer_idx, role)}`。
- **数学规则**：层索引映射具有单射性，将同一参数义务从层 `l0` 迁移至 `l1 != l0` 必然改变规范义务账本与权重摘要。
- **Lean 定理**：`layer_indexed_injectivity`、`moving_layer_obligation_changes_ledger`。
- **生产所有者与测试**：`mindie_agent.sim.catalog.checkpoint_reader:read_modelslim_description_mapping` · `oracle_layer_obligation_ledger` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_plan_identity`。
- **实测基线与关闭波次**：`input_layernorm.bias` 从第 `0` 层移到第 `1` 层仍生成相等映射（`bias_layer0_eq_layer1 = true`）；目标波次 `5A`。

### INV-CONSERVATION-PHANTOM

- **输入与单位**：`PhysicalKernelPlan` 的持久化缓冲表、算子输入端口契约与源模型参数义务账本。
- **数学规则**：每个输入端口的 `producer_op_id` 必须闭合于前序算子或已声明持久化缓冲，且计划承载的源义务集合必须与源模型参数/KV 状态效果构成重排双射；任何幽灵输入或缺失驻留均必须被拒绝。
- **Lean 定理**：`producer_port_closure`、`phantom_port_rejected`、`conservation_iff_permutation`、`phantom_obligation_rejected`。
- **生产所有者与测试**：`mindie_agent.sim.ir.physical_plan:PhysicalKernelPlan.validate_executable_abis` · `oracle_conservation_phantom` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_conservation_phantom`。
- **实测基线与关闭波次**：`Qwen3-32B` 计划持久化缓冲为空、`embedding`/`cache_store` 输入端口数为 `0/1`、`rmsnorm` 缺 `gamma`，且注入 `nonexistent_producer_op` 悬空端口仍通过校验并算出正耗时；目标波次 `5B2`。

### INV-PURE-BYTES-REPLAY

- **输入与单位**：纯声明字段构造的 `PhysicalKernelPlan` 及其规范序列化摘要 `physical_plan_sha256`。
- **数学规则**：评估函数仅能依赖已封入规范字节的计划字段：纯 `PhysicalKernelPlan` 必须可直接重放出全等收据；若两次评估收据不同（如修改 `requests_by_replica` 改变吞吐），规范计划摘要必须随之改变。
- **Lean 定理**：`canonical_bytes_determine_receipt`、`distinct_receipts_require_distinct_bytes`。
- **生产所有者与测试**：`mindie_agent.sim.hub.spine:CanonicalOriginSpine.evaluate` · `oracle_pure_bytes_replay` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_pure_bytes_replay`。
- **实测基线与关闭波次**：剥离隐藏侧车的纯 `PhysicalKernelPlan` 报 `physical_plan_replay_bindings_required`，且清空 `requests_by_replica` 使 goodput 归零却保持同一 `physical_plan_sha256`；目标波次 `5B2`。

### INV-SINGLE-RECEIPT-SURFACE

- **输入与单位**：同一 `(Case, StepRequest)` 在公共 SDK/CLI 效率入口与 `CanonicalOriginSpine` 上的步耗时输出。
- **数学规则**：所有对外性能分析表面必须是同一 `EvaluatedOriginReceipt` 的纯投影，同一步耗时差恒为 `0 ns`。
- **Lean 定理**：`surface_projection_consistency`。
- **生产所有者与测试**：`mindie_agent.sim.prediction.network.analysis:analyze_network_efficiency` · `oracle_single_receipt_surface` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_single_receipt_surface`。
- **实测基线与关闭波次**：同一 `Qwen3-32B` 用例上 Spine 正常返回收据，而 `analyze_network_efficiency` 旁路直接抛 `unmodeled_operator_mechanism:embedding:embedding`；目标波次 `5C1`。

### INV-OBS-INVARIANCE

- **输入与单位**：对齐输入 `(Case, StepRequest)` 与不同实测 `ObservedStepBundle` 核序列。
- **数学规则**：预测侧图编译与 ABI 合法性判决对实测 `Obs` 严格常值不变，任何观测核名变化不得增删预测侧算子或改变 ABI 结果。
- **Lean 定理**：`nominal_observation_independence`。
- **生产所有者与测试**：`mindie_agent.sim.reconciliation.ruler:compile_reconciliation_step` · `oracle_observation_invariance` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_obs_invariance`。
- **实测基线与关闭波次**：`DeepSeek-v3.2` A2 `DCP2` 下将观测核名改为 `_remap_sort` 会使预测侧名义图直接减少 `9` 个算子并改变 ABI 报错结果；目标波次 `5A`。

### INV-CERT-PUBLISHED-FIELD

- **输入与单位**：Farkas 下界证明 `l_star_lean_ns`、对外发布字段 `l_global_ns` 与已命中 L2 的热读字节。
- **数学规则**：最优性证书校验当且仅当内部证明成立且 `l_global_ns == l_star_lean_ns` 时通过；已在 L2 命中的热读字节对应的必经 HBM 冷读下界工作量必须为 `0 B`。
- **Lean 定理**：`published_field_sound`。
- **生产所有者与测试**：`mindie_agent.sim.rewrite.dual_cert:check_optimality_certificate` · `oracle_certificate_published_field` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_cert_published_field`。
- **实测基线与关闭波次**：篡改 `l_global_ns = 1000`（`l_star_lean_ns = 10`）仍返回 `True`，且完全驻留 L2 的 `1,024 B` 热读仍被计入必经 HBM 下界；目标波次 `5C1`。

### INV-ROOFLINE-UPPER-SUPPLY

- **输入与单位**：必经工作量 `work_bytes`、物理硬件峰值速率 `u_upper` 与校准回放速率 `u_eff`。
- **数学规则**：当 `0 < u_eff <= u_upper` 时 `work / u_upper <= work / u_eff`；合法物理下界分母仅允许使用覆盖全部合法实现的 `u_upper`，禁止将慢速校准 `overlay` 代入守恒下界分母误杀合法高速实现。
- **Lean 定理**：`effective_rate_inflates_lower_bound`、`compulsory_work_division_monotone`、`compulsory_cut_monotone`。
- **生产所有者与测试**：`mindie_agent.sim.hub.roofline:kernel_roofline` · `oracle_roofline_upper_supply` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_roofline_upper_supply`。
- **实测基线与关闭波次**：`1,000 B` `FIXPIPE` 在 `50 GB/s` overlay 下被算出 `20,000 ps` 伪下界（真实架构下界仅 `148–181 ps`），导致合法 `10 ns` 执行触发 `law1_kernel_conservation_violated`；目标波次 `5D1`。

### INV-L2-IDENTITY

- **输入与单位**：精确物理驻留键 `(die, alloc, lo, hi, ver)` 与突发对齐粒度 `burst_bytes`（`64 B`）。
- **数学规则**：L2 命中当且仅当完整五元组键相等；向上取整对齐满足次可加性 `alignUp(x + y) <= alignUp(x) + alignUp(y)`，串行阶段 `(64 B 命中, 64 B 未命中)` 不得按比例均摊为两段 `32 B` 未命中而使对齐后 HBM 流量翻倍。
- **Lean 定理**：`exact_l2_key_iff`、`different_key_rejects_hit`、`alignUp_subadditive`、`serial_half_bursts_double`。
- **生产所有者与测试**：`mindie_agent.sim.hub.evaluator:_bind_l2_reads` · `oracle_l2_access_sequence` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_l2_identity`。
- **实测基线与关闭波次**：两个不同已驻留 `1,024 B` 输入因同尺寸跳过得 `0 B` 命中、无关 `1,024 B` scratch 误得 `1,024 B` 假命中、串行半段均摊将 `64 B` HBM 突发放大至 `128 B`；目标波次 `5D1`。

### INV-FOLD-FIXEDPOINT

- **输入与单位**：重复块状态转移算子 `step : State -> State * Nat` 与状态同构关系 `sim`。
- **数学规则**：仅当存在保持 `sim` 与单块耗时不变的边界状态同构见证时，后缀块序列耗时才满足精确仿射递推；仅凭有限前 `3` 点采样无法确定第 `5` 块及后续真实耗时。
- **Lean 定理**：`simulation_preserves_duration`、`runBlocks_suffix_composition`、`witnessed_affine_suffix`、`three_points_do_not_identify_future`。
- **生产所有者与测试**：`mindie_agent.sim.hub.spine:CanonicalOriginSpine` · `oracle_fold_fixedpoint` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_fold_fixedpoint`。
- **实测基线与关闭波次**：`14` 层 `PP2` 模型在无任何边界状态同构见证的情况下直接凭短深度采样放行周期折叠（`admitted_from_short_samples_alone = true`）；目标波次 `5B2`。

### INV-COMM-ALGEBRA

- **输入与单位**：集合通信原语类别、Rank 数 `p`、每卡载荷 `payload_bytes` 与输出别名见证。
- **数学规则**：`p >= 2` 非空 `AllReduce` 必须产生正归约算子工作量 `(p - 1) * elems`；有向载荷满足 `wire_bytes + local_diag = payload_bytes`，异址输出 `AllToAll` 必须对本地对角块计入读写内存流量（含单卡退化情形）。
- **Lean 定理**：`allreduce_reduction_work_positive`、`directed_payload_partition`、`nonaliased_diagonal_read_write`。
- **生产所有者与测试**：`mindie_agent.sim.prediction.operators.collectives.leaf:CollectiveLeaf.build_program` · `oracle_collective_work` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_comm_algebra`。
- **实测基线与关闭波次**：`2` 卡 `64 B` 矩阵 `AllReduce` 归约算子数为 `0.0`；异址 `AllToAll` 单卡读写为 `0/0 B`、双卡仅为 `32/32 B`（漏计本地对角块至 `64/64 B`）；目标波次 `5D2`。

### INV-PD-RESOURCE

- **输入与单位**：跨请求跨物理 Die 资源需求矩阵 `w_{q,d}` 与 PD 传输流拓扑。
- **数学规则**：共享同一物理 Die 的并发流满足加性争用下界（单流峰值严格小于总需求），而独立物理 Die 上的并发流必须绑定各自独立资源实例且保持每流真实字节量不变（`max_d sum_q w_{q,d} <= sum_q max_d w_{q,d}`）。
- **Lean 定理**：`finite_max_upper_bound`、`max_of_sums_le_sum_of_max`、`shared_die_contention_strict`、`single_die_peak_le_total`、`single_die_peak_strict`。
- **生产所有者与测试**：`mindie_agent.sim.prediction.disaggregated.serving:_handoff_memory_work` · `oracle_pd_resource` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_pd_resource`。
- **实测基线与关闭波次**：共享 Die 隔离步丢失物理读争用（低于必经 DRAM 读下界 `344,922 ns`），而独立 Die 双 `100 B` 流被合并到单一资源并折半为 `50 B`；目标波次 `5C2`。

### INV-PD-DECODE-SUM

- **输入与单位**：变长上下文多步 Decode 真实逐 token 步耗时序列（长度 `N > 32`）。
- **数学规则**：随 KV 上下文递增的非恒定步耗时之和严格不等于首尾端点线性/尾步替代公式；具有相同首尾端点的两条序列可拥有不同真实总和。
- **Lean 定理**：`endpoint_sum_strict`、`equal_endpoints_different_sums`。
- **生产所有者与测试**：`mindie_agent.sim.sweep.pd:_isolated_decode_evaluator` · `oracle_pd_decode_sum` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_pd_decode_sum`。
- **实测基线与关闭波次**：`Qwen3-8B` 上下文 `4095..4128` 的 `34` 步 Decode 真实逐求和为 `16,296,007 ns`，首尾替代路径算为 `16,297,430 ns`；目标波次 `5C2`。

### INV-CAUSAL-DVFS-WATERFALL

- **输入与单位**：有序固定/频敏工作段、频率分段函数 `f(t)`、因果独立算子区间与瀑布对齐行。
- **数学规则**：分段频率积分对段序敏感（固定段在前与频敏段在前跨频率断点耗时不同，均匀混合比会高估耗时）；因果图中不依赖被拉长前驱的独立核起止时刻保持不变；瀑布归因中 `extra_in_silicon` 未匹配状态严格优先于 `communication` 类别。
- **Lean 定理**：`ordered_program_composition`、`crossing_frequency_breakpoint`、`fixed_sensitive_order_changes_finish`、`uniform_ratio_overstates_fixed_then_sensitive`、`independent_frontier_stable`、`independent_dag_timestamps`、`waterfall_unmatched_precedes_service_class`。
- **生产所有者与测试**：`mindie_agent.profiler.reconcile.dvfs:integrate_clock_work_ratio` · `oracle_causal_dvfs_and_waterfall` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_causal_dvfs_waterfall`。
- **实测基线与关闭波次**：`10 ns` 固定加 `10 ns` 频敏算成 `25.0 ns`（真值 `20.0 ns`）、独立核 `[12, 14)` 被推移至 `[22, 24)`、未匹配 HCCL 落入 `communication` 而非 `extra`；目标波次 `5A`。

### INV-SUPERKERNEL-FEASIBILITY

- **输入与单位**：候选执行方案耗时列表与融合子集包含关系 `S_pruned subseteq S_full`。
- **数学规则**：有限候选集取极小值关于集合包含单调递减，当合法 `SuperKernel` 候选严格快于未融合最小值时，按名称裁剪可行域会严格劣化最优时延并导致真卡对齐拒绝。
- **Lean 定理**：`feasible_min_monotone`、`feasible_min_strict_iff`、`fold_min_lower_iff`、`fold_min_inclusion`、`fold_min_extension_strict`。
- **生产所有者与测试**：`mindie_agent.profiler.reconcile.engine:_guard_superkernel` · `oracle_superkernel_min` · `tests/sim/spec_oracle/test_closure_oracles.py::test_inv_superkernel_feasibility`。
- **实测基线与关闭波次**：观测到合法 `MixSuperKernel_op` 时 `_guard_superkernel` 一刀切抛出 `ReconciliationCapabilityGap:reconciliation_superkernel_unmodeled`；目标波次 `5C2`。

### INV-SEMANTIC-FACTORIZATION

- **输入与单位**包括算子语义投影 `semProj`、不透明的溯源信息 `prov` 与可接受的运行态输入 `z`。
- **数学规则**要求 `evalOp` 通过 `semProj` 分解。语义投影相同的算子在任意可接受的 `z` 上产生相同的可观测结果。修改 `transposeB` 或 `gammaOffset` 会改变语义投影。
- **Lean 定理**有 `op_algebraic_semantics_factorizes_obs` 和 `semantic_field_flip_changes_projection`。
- **Oracle 与测试**使用 `oracle_semantic_factorization` 和 `test_inv_semantic_factorization`。
- **反例与关闭波次**分别检验只修改溯源信息和逐项修改语义字段的情形。目标波次为 `5R2a`。

### INV-POSITIVE-LAG-CREDIT-CUT

- **输入与单位**包括 `B` 个环形缓冲槽、整数写入步 `i`、读取正距 `1 <= L <= B` 与有限步窗口 `[0, T)`。
- **数学规则**将覆盖信用距离设为 `B - L`，使写者等待旧驻留版本在 `(i - B) + L = i - (B - L) <= i` 的读取。窗口切点的待读版本恰满足 `T - L <= i < T`，当 `T < L` 时包含负索引入口种子。
- **Lean 定理**有 `positive_lag_credit_and_window_cut_sound` 和 `naive_credit_lag_overwrites_seed`。
- **Oracle 与测试**使用 `oracle_positive_lag_credit_cut` 和 `test_inv_positive_lag_credit_cut`。
- **反例与关闭波次**检验 `B = L = 1` 时必须先执行 `v[0]` 再执行 `u[0]`，信用距离误取 `B` 会放行相反的顺序。当 `T = 1`、`L = 3` 时，切点保留版本 `-2`、`-1`、`0`。目标波次为 `5R0`。

### INV-LEDGER-PORT-BIJECTION

- **输入与单位**包括有向绑定 `(consumerOp, consumerPort, sourceId, bitOffset)` 与带类型边 `(u, pOut, v, pIn, dtype)`。
- **数学规则**要求每条边解析到已存在且 `dtype` 相同的输出端口，并要求各消费者端口的活切片绑定与账本绑定逐项对应。
- **Lean 定理**为 `admitted_graph_port_obligations_bijective`。
- **Oracle 与测试**使用 `oracle_ledger_port_bijection` 和 `test_inv_ledger_port_bijection`。
- **反例与关闭波次**覆盖幽灵输出端口、不同消费者端口间的 KV 来源互换，以及活切片之外的死节点。目标波次为 `5R1`。

### INV-AFFINE-BIT-LEGALIZATION

- **输入与单位**包括元素数 `extent`、位坐标 `strideBits`、`elemBits`、`baseBits`、`authStart`、`authEnd` 与以位计的 ABI 对齐粒度。
- **数学规则**规定 `extent <= 1` 或 `strideBits = elemBits` 时视图为稠密，其实际占用位构成 `[baseBits, baseBits + extent * elemBits)`。授权区间覆盖该范围时，每个有效索引的元素均在授权内。Oracle 另检查右端点为 `baseBits + max(0, extent - 1) * strideBits + elemBits` 的仿射地址包络，以及基址与步长能否被 ABI 对齐粒度整除。
- **Lean 定理**有 `affine_bit_view_legalization_sound` 和 `strided_bit_view_requires_materialization`。
- **Oracle 与测试**使用 `oracle_affine_bit_legalization` 和 `test_inv_affine_bit_legalization`。
- **反例与关闭波次**要求在 `extent >= 2` 且 `strideBits != elemBits` 时物化视图。目标波次为 `5R2b`。

### INV-ANCHORED-ALIGNMENT-ENTAILMENT

- **输入与单位**包括可接受的匹配历史族 `M` 与待检验的索引对。
- **数学规则**规定当且仅当 `M` 非空且每条可接受历史均含该索引对时，方可认证此锚点。
- **Lean 定理**有 `anchor_certified_iff_entailed_all_histories`、`empty_histories_certify_no_anchor` 和 `disagreeing_histories_uncertified`。
- **Oracle 与测试**使用 `oracle_anchored_alignment_entailment` 和 `test_inv_anchored_alignment_entailment`。
- **反例与关闭波次**将空 `M` 判为证据不一致，并拒绝认证存在历史分歧的索引对。目标波次为 `5R2b`。

### INV-CASE-FREE-REPLAY

- **输入与单位**包括密封计划字节、外部用例与评估收据。
- **数学规则**要求评估函数仅通过计划字节分解。固定字节进行重放时，改变外部用例须保持收据和计划摘要不变。
- **Lean 定理**有 `evaluate_physical_plan_ambient_case_free` 和 `ambient_receipt_difference_refutes_case_free_replay`。
- **Oracle 与测试**使用 `oracle_case_free_replay` 和 `test_inv_case_free_replay`。
- **反例与关闭波次**拒绝在不同外部用例下对同一计划字节生成不同收据的评估函数。目标波次为 `5R1`。

### INV-CANONICAL-WIRE-BIJECTION

- **输入与单位**包括递归域值与带标签的 `sim.canonical_wire/2` 值。Lean 域值承载零值归一化后的规范 f64 位模式。
- **数学规则**要求域值编码具有单射性，保留构造标签、递归载荷、记录名与字段顺序。
- **Lean 定理**有 `canonical_wire_v2_injective` 和 `slot_empty_ne_nested_slot_wire`。
- **Oracle 与测试**使用 `oracle_canonical_wire_bijection` 和 `test_inv_canonical_wire_bijection`。
- **反例与关闭波次**检验空槽与嵌套空槽的区分、带符号零的归一、bool/int/f64 与 tuple/list 的标签区分，以及修改 `aicpu_transfers` 对计划摘要的影响。目标波次为 `5R0`。

### INV-TOTAL-STRUCTURAL-EQ

- **输入与单位**包括具备完整结构字段的 Sim 值，以及规范字节编码等纯观察函数。
- **数学规则**要求结构相等保持所有纯观察结果。如果一个观察函数能区分两个值，将其判等的等价关系即违反外延性。
- **Lean 定理**有 `sim_value_structural_equality_extensional` 和 `distinct_observations_refute_structural_extensionality`。
- **Oracle 与测试**使用 `oracle_total_structural_eq` 和 `test_inv_total_structural_eq`。
- **反例与关闭波次**覆盖 CE-6，并要求相等的扇区覆盖值产生相同字节。目标波次为 `5R1`。

### INV-SOUND-GLOBAL-BOUND-AND-SURFACE

- **输入与单位**包括可行计划空间、以纳秒计的成本与发布的全局下界、收据及其对外投影。
- **数学规则**要求下界覆盖每个可行计划，各对外接口从同一收据重建的同一字段保持一致，胜出计划成本不大于竞争计划的成本。
- **Lean 定理**有 `global_bound_and_surface_projection_sound` 和 `feasible_counterexample_refutes_global_bound`。
- **Oracle 与测试**使用 `oracle_sound_global_bound_and_surface` 和 `test_inv_sound_global_bound_and_surface`。
- **反例与关闭波次**覆盖成本低于发布下界的可行计划（CE-3a/3b）、被篡改的投影标量与严格更慢的胜出计划（CE-7a/7b/CE-8）。目标波次为 `5R1`。

Wave 5C2 在规范修订版 12 中关闭 34 项不变量中的 31 项。本节新增项的完整定理清单见闭环清单，配套测试包含 12 组修复路径和针对性反例。 [闭环清单](../../tests/sim/spec_oracle/closure_manifest.json) · [公开路径测试](../../tests/sim/spec_oracle/test_wave5c2_12case_public_positives.py)

### INV-STRUCT-FEATURE-COMP

`INV-27` · `5C2` · `spec_revision=12`

组合特性时保留唯一交付及完整的前驱清单。先逐步验证有理数上界，再换算到正整数网格。打包的半字节写入以前一步的字节为输入，诊断顺序必须确定。

见证验证上界 `8/18`、打包字节 `33` 及两项诊断。拒绝负增益、零网格、重复交付、遗漏的前驱和过期的打包写入。

代表性 Lean 定理 · `delivery_bijection`, `rational_to_scaled`, `packed_serial`, `combined_failure`. [Lean 模块](../../formal/MindIESimSpec/Wave5C2Invariants.lean) · [闭环测试 `test_inv_struct_feature_comp`](../../tests/sim/spec_oracle/test_closure_oracles.py)

### INV-REDUCED-HOMOMORPHISM

`INV-28` · `5C2` · `spec_revision=12`

严格递增的出现位置映射保留流水级、层基元及所有者的联合标识。缩减后的序列覆盖源序列的全部接缝类型，保留接缝端点，并为每次逻辑出现绑定物理分块。路由须保留对应的分块及派发区间。

验证五种模型和流水线配置。拒绝端点缺失及 Qwen PP2 的八层缩减方案。

代表性 Lean 定理 · `seam_embedding`, `physical_refinement`, `model_words`, `qwen_pp2_eight_rejected`. [Lean 模块](../../formal/MindIESimSpec/Wave5C2Invariants.lean) · [闭环测试 `test_inv_reduced_homomorphism`](../../tests/sim/spec_oracle/test_closure_oracles.py)

### INV-FUSION-EQUIV

`INV-29` · `5C2` · `spec_revision=12`

凸区域融合保留可达状态下的检查点值、有序效果和每条存活边的操作数。常量折叠或别名须为每个输出绑定其到达定义，包括端口和版本。消除事务须证明驻留位置和生命周期，并计入替代路径的溢出开销。

验证有见证的折叠，保留写入八字节并计入溢出四字节。拒绝缺少消除见证或篡改折叠常量的方案。

代表性 Lean 定理 · `convex_dag`, `fusion_zero_budget_exact`, `fusion_trace_and_elimination`, `wrong_fold_literal_rejected`. [Lean 模块](../../formal/MindIESimSpec/Wave5C2Invariants.lean) · [闭环测试 `test_inv_fusion_equiv`](../../tests/sim/spec_oracle/test_closure_oracles.py)

### INV-KHOP-OFFLOAD-CONSERVATION

`INV-30` · `5C2` · `spec_revision=12`

每跳的成功区间须完整铺满有效载荷。每次尝试按实际端点计费，并且须等待所需的全部上游字节就绪。末跳向声明的目的地发布一次。租约、滞后种子和重启状态须覆盖所有使用点。

验证一至三跳、遵循因果关系的重试及末端重组。公开路径测试核对 SSD 中转及其 DDR、PCIe RC 和中转缓冲区租约开销，并验证 Qwen4Exp 稳态复制与等待、初始化独立记录下的合规跳过，以及 P-22 拒绝。

代表性 Lean 定理 · `khop`, `hop_service`, `publication_bijection`, `lease_full_lifetime`, `seeded_restart`. [Lean 模块](../../formal/MindIESimSpec/Wave5C2Invariants.lean) · [闭环测试 `test_inv_khop_offload_conservation`](../../tests/sim/spec_oracle/test_closure_oracles.py)

### INV-DISAGG-RESOURCE-CONSERVATION

`INV-31` · `5C2` · `spec_revision=12`

每条流按全量字节向已声明的独立物理端点计费。并发任务在共享芯片或根复合体上的工作量相加，在独立资源上可以重叠。重放须包含实际物理工作量，并保留 PD 与 EPD 交接的先后关系。

独立芯片上的两条 100 B 流使用四个不同的 HBM 端口。拒绝端口缺失和重复绑定，公开路径测试同时检查共享资源服务和纯定时器对照。

代表性 Lean 定理 · `common_peak`, `exclusive_replay`, `independent_attainment`, `serial_handoff`, `disagg_resource_conservation`. [Lean 模块](../../formal/MindIESimSpec/Wave5C2Invariants.lean) · [闭环测试 `test_inv_disagg_resource_conservation`](../../tests/sim/spec_oracle/test_closure_oracles.py)

### INV-PD-DECODE-SUM-STATEFUL

`INV-32` · `5C2` · `spec_revision=12`

本条在 `INV-PD-DECODE-SUM` 基础上为每个上下文前缀绑定耗时、资源总量及结束状态。仿射块允许有符号斜率，并在执行区间变化处截断。

验证 0、1、128 和 512 的输出长度、冷状态与驻留状态的后缀，以及工作量和状态变更的反例。输入 512、输出 128 时上下文之和为 73,025，重复末端上下文则得 80,900。

代表性 Lean 定理 · `decode_stateful`, `horizons`, `affine_prefix_iff`, `affine_reducer`, `resident_suffix`. [Lean 模块](../../formal/MindIESimSpec/Wave5C2Invariants.lean) · [闭环测试 `test_inv_pd_decode_sum_stateful`](../../tests/sim/spec_oracle/test_closure_oracles.py)

### INV-DVFS-CAUSAL-WATERFALL

`INV-33` · `5C2` · `spec_revision=12`

重定时以绝对释放时间、因果前驱、FIFO 及仲裁前沿的最大值作为起点。校准后的时钟累计供给工作量，直至第一个可达时刻。导入瀑布分解时，先验证有符号端点和所有者标签，再进行解码。

检查释放与依赖次序、从 HBM 瓶颈到计算瓶颈的转换、整数完工时刻及精确的暴露耗时分桶。拒绝负值或逆序边界及未知所有者。

代表性 Lean 定理 · `finish_frequency_monotone`, `release_controls`, `endpoints_preserved`, `waterfall`, `sub_tick`. [Lean 模块](../../formal/MindIESimSpec/Wave5C2Invariants.lean) · [闭环测试 `test_inv_dvfs_causal_waterfall`](../../tests/sim/spec_oracle/test_closure_oracles.py)

### INV-FORCE-EPLB-AND-SPEC-COMMIT

`INV-34` · `5C2` · `spec_revision=12`

Force-EPLB 按已分配行数旋转游标，仅对每个源 rank 的有效前缀分配专家，并绑定通信组、传输方式和正的路由宽度。活动推测提交保留根锚点，并按槽位、实例代次和版本解析父节点。显式树退役使作用域内的树失效，同时保留作用域外的槽位。

验证三种旋转载荷、期望峰值 3/2、活动提交与退役的补集，以及六个冻结 eager 样例的两种写法。分别验证缺失通信组、零路由宽度及空路径活动提交的拒绝结果。

代表性 Lean 定理 · `force_bijection`, `destination_row`, `small_pgf`, `active_commit_preserves_anchor`, `explicit_retire_tree_control`. [Lean 模块](../../formal/MindIESimSpec/Wave5C2Invariants.lean) · [闭环测试 `test_inv_force_eplb_and_spec_commit`](../../tests/sim/spec_oracle/test_closure_oracles.py)

---

## 4. 池化、KV 卸载与多硬件异构扩展四层契约

为保证后续引入 CPU tokenizer/sampler、CXL/UB 内存池、NVMe P2P 直达与 Host DRAM 暂存、RDMA/DPU 引擎时零架构返工，锁定四层扩展契约：

1. **去 NPU 硬编码枚举**：将 `soc_arch`、资源实例、存储池与 pipe 类别收敛为可注册强类型键，昇腾专有枚举收敛至 Ascend adapter。
2. **有向传输链路与分层物理池**：在 `PhysicalKernelPlan` 显式区分 1 跳直达（`SSD -> HBM`，DDR payload 为 `0`）与 2 跳暂存（`SSD -> pinned DRAM -> HBM`，双跳租约与共享 RC 争用）。
3. **跨迭代正距离同步边（`SyncEdge` `lag > 0`）**：支持带初值与缓冲额度的周期依赖，原生表达跨步 KV/Expert/Engram 预取与“计算 + 通信 + 卸载”三路流水重叠。
4. **全图统一仲裁**：`Engine` 按全局物理资源 ID 唯一仲裁，按 `(allocation, generation, event)` 结算驻留与释放。

---

## 5. 真卡留出集血统、全集去向与 36 条件差分实验协议

1. **全血统追溯与泄露隔离**：L1/L2 离线真值库必须记录每条单元的完整父采集集合（`parent_captures`、`parent_source_groups`、`parent_csv_sha256s`），禁止仅导出单一 `sample_bundle` 掩盖多源归并或跨 L1/L2 split 重叠。
2. **全集去向审计**：全仓硅片测试集（含 `1,843` 激活代表项与全部隔离项）必须按真实 disposition 逐项登记完整 CSV 摘要；全集差分比较器强制拦截校正项超时、非有限指标、重复代表项与未登记漂移。
3. **36 条件正交补采与盲测封存**：补采实验按父采集 SHA 严格划分 `fit` / `holdout` / `blind`，仅当 `fit` 与 `holdout` 的支撑采集 SHA 交集为空时方可签收 `disjoint_from_fit_lineage`。

---

## 6. 白盒 1:1 实机对齐边界与八会话验收门槛

1. **确定性 1:1 对齐闭包**：在固定模型配置、权重头摘要、上游推理栈版本、SKU 与显式 `StepBoundary` 内，各流算子发射序列、`AbiLaunchPart` 多重性、张量布局、capture 分段、shipping tiling 与因果 DAG 严格对齐。
2. **客观科学边界**：运行值依赖轨迹 `z`（如 MoE `group_list`、MTP 接受数、前缀命中）需随请求传入才对应单次运行 1:1 对齐；未登记新算子或优先级特例必须显式报 `CapabilityGap`；异步微交错连续耗时按留出单算子 `<= 2%`、clean 步 `<= 6%`、blind `<= 12%` 且 Kendall `tau_b >= 0.80` 验收。
3. **八会话实机推进节奏**：`Stage 5.0` → `Wave 5A` → `Wave 5B1` → `Wave 5B2` → `Wave 5C1` → `Wave 5C2` → `Wave 5D1` → `Wave 5D2`（按 `tests/sim/spec_oracle/wave_schedule.py` 全量无遗漏分区同步扩锁，至 `5D2` 将 `LOCKED_TOTAL_TYPED_DIRS` 切换至 `("mindie_agent/sim",)` 全包零豁免）。
