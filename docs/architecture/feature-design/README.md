# 面向调优 Agent 的特性组合与组网决策

[English](README.en.md) · [Python 接口](../../../mindie_agent/feature_design/api.py) · [输入契约](../../../mindie_agent/feature_design/domain.py) · [Lean 核验器](../../../formal/FeatureDesign/Checker.lean)

先固定问题与候选域，再读 `joint.can` 和每个 `fixed[i].must`。例如下方请求的 Engram 本地完整副本超过单卡容量。存活方案可把表放在 Host，或在 DP 组内分片。只有确认共享专家能独立服务，才能把多流方案计入确定的 Pareto 前沿。

## 从一个请求开始

把下方内容保存为 `request.json`。省略 `--input` 或 `--output` 时分别使用标准输入或输出。`--verify` 将核验结果写到标准错误，失败返回非零退出码。核验默认限时 900 秒，大域可通过 `--lean-timeout` 或 Python 的 `timeout` 参数调整。只求解时无需安装 Lean、推理框架或设备运行时。

```json
{
  "schema": "feature-design/2",
  "model": "deepseek-v4.1-flash",
  "hardware": {
    "devices": 32, "hbm_bytes": 68719476736, "host_bytes": 1099511627776,
    "mac_per_s": 240000000000000, "hbm_bytes_per_s": 1600000000000,
    "fabric_bytes_per_s": 392000000000, "ingress_bytes_per_s": 32000000000,
    "collective_round_ns": 100
  },
  "precision": {
    "linear": {"bits": 8, "group_size": 128, "scale_bits": 16, "alignment_bytes": 16},
    "expert": {"bits": 4, "group_size": 128, "scale_bits": 16, "alignment_bytes": 16},
    "lookup": {"bits": 8, "group_size": 128, "scale_bits": 16, "alignment_bytes": 16}
  },
  "workload": {
    "batch": 16, "input_tokens": 32768, "output_tokens": 129,
    "accepted_per_mille": 750, "draft_step_ns": 300000, "draft_weight_bytes": 268435456
  },
  "slo": {"ttft_ns": 12000000000, "tpot_ns": 4000000, "prefill_tps": 48000, "decode_tps": 4000},
  "features": {
    "chunk": [2048], "output_tp": [4], "shared_tp": [4], "local_tp": [4], "vocab_tp": [4],
    "overlap": [false, true], "drafts": [0, 2], "lookup": ["hbm", "host", "shard"]
  },
  "search": {
    "mesh": {"tp": [1], "pcp": [1], "pp": [1], "ep": [32], "etp": [1]},
    "bandwidths": ["ingress", "fabric"]
  }
}
```

```bash
python3 -m mindie_agent.feature_design --input request.json --output report.json --certificate Replay.lean --verify
python3 -m mindie_agent.feature_design --catalog --output controls.json
```

```python
import json
from pathlib import Path
from mindie_agent.feature_design.api import solve, emit_lean_certificate, verify_with_lean

report = solve(json.loads(Path("request.json").read_text(encoding="utf-8")))
print(report["joint"]["can"], report["joint"]["must"]["minimal_feature_sets"])
Path("Replay.lean").write_text(emit_lean_certificate(report), encoding="utf-8")
print(verify_with_lean(report))
```

## 描述模型、负载和预算

- `model` 可以是模型配置文件名去掉 `.json` 后的标识、`{"catalog":"…","routed":4}` 或匿名图。适配器只读 [model_configs](../../../mindie_agent/sim/_data/model_configs)，按需取语言主干。无法唯一还原的异构结构需要显式图。带零专家时，有效非零激活数在 `[max(0,k-z), min(k,E)]` 内，缺失时保留下界并要求补充 `model.routed`。
- [结构图](../../../mindie_agent/feature_design/graph.py) 的 `hidden` 是隐藏宽度，`residual` 默认为一条隐藏流，多流按完整宽度计。`layers` 按执行顺序排列，编号从 0 开始。`matrices` 记录 `role, rows, cols, copies`。`edges` 以 `(owner, kind)` 指定物理张量，生产层也要声明同一条边。`width` 按元素计，`stride` 是每个完整行需要的 token 数，`limit` 是窗口、稀疏选择或查表上限，`mac` 是每次访问的乘加数。`owners` 可列出其他可能的生产层。`mla` 给出头数、非旋转/旋转维、值维、KV 秩、查询秩和门控。下例演示两个消费层复用同一 KV 和选择结果。

```json
{
  "hidden": 2048,
  "layers": [
    {"matrices": [{"role": "attention", "rows": 256, "cols": 2048}],
     "edges": [{"kind": "kv", "owner": 0, "width": 256, "limit": 512, "mac": 4096},
               {"kind": "selection", "owner": 0, "width": 512}]},
    {"matrices": [{"role": "output", "rows": 2048, "cols": 2048}],
     "edges": [{"kind": "kv", "owner": 0, "width": 256, "limit": 512, "mac": 4096},
               {"kind": "selection", "owner": 0, "width": 512}]}
  ]
}
```

- `devices` 按 die 计。`hbm_bytes` 为单 die 容量，`host_bytes` 为两池合计上限。`mac_per_s` 计乘加，`hbm_bytes_per_s` 计读写合量，`fabric_bytes_per_s` 计单 die 出向有效带宽，`ingress_bytes_per_s` 为分摊到单 die 的共享主机通道双向合量。集合通信每轮固定成本用 `collective_round_ns`。缺省的可选通道只按已知下界排除，在用到时列入 `missing`。已知零轮延迟须显式写 0。
- `precision` 的 `linear, expert, lookup, kv, index, c1, c2` 可分别填写 `BF16, W8, W4, FP8, MXFP4` 或显式行格式。每行按组数上取整，载荷、scale、zero 各自补整字节，再按 `alignment_bytes` 对齐。缺省 C1、C2 分别为 8、16 位，`activation_bytes` 默认为 2。`expert_bits` 和 `kv_bits` 只替换位宽，保留该面的分组和对齐。
- `batch` 是全池请求数，`input_tokens` 是逻辑提示词长度。输出首 token 计入 TTFT，`output_tokens=1` 只求 Prefill。Decode 在最长上下文核算一个验证块。`query_tile` 默认 128。`reusable_prefix` 仅在 `reuse` 开启后扣除。`hot_jobs` 按每批命中热点的请求数给出，与 `hot_per_mille` 二选一。
- SLO 时间单位为 ns，吞吐单位为 token/s。默认 `simultaneous=true`。同池采用一批次依序完成的服务模型，要求 `P时间 × P目标 / P逻辑token + D时间 × D目标 / D提交token ≤ 1秒`。独立池各占一秒，交接按两端最忙流水段的提示词状态较大值，计入 Prefill。`false` 单独比较两相。该口径不包含排队、持续流水填充或操作系统抖动。

## 选择 SKU 和真实权重

下面固定 32 die、TP1、PP1、DP32、EP32，只让两个 checkpoint 竞争。复现跨代比较时仅替换 `sku`。

```json
{
  "model": "deepseek-v4-pro-0813",
  "hardware": {"devices": 32, "sku": "Ascend950DT"},
  "workload": {"batch": 2, "input_tokens": 1024, "output_tokens": 32, "accepted_per_mille": 750},
  "slo": {"ttft_ns": 1000000000000, "tpot_ns": 1000000000},
  "checkpoints": ["Eco-Tech/DeepSeek-V4-Pro-0813-w4a8", "deepseek-ai/DeepSeek-V4-Pro-0813"],
  "features": {},
  "search": {"mesh": {"tp": [1], "pp": [1], "ep": [32], "etp": [1], "pcp": [1], "dcp": [1]}}
}
```

| SKU | W4A8 | FP8 主干与 MXFP4 专家 | 结论 |
|---|---|---|---|
| `Ascend910B4` | 55.26 GiB 超出单 die 容量 | 原生模式不支持 | 本域无见证 |
| `Ascend910_9362` | TPOT 21.215131 ms | 原生模式不支持 | W4A8 必选 |
| `Ascend950DT` | TPOT 8.881887 ms | TPOT 6.951356 ms，48.89 GiB | 后者同时降低 TTFT、TPOT 和 HBM |

以上数值基于硬件上限和指定 DAG。跨配方的 `joint.worth.quality_equivalence_assumed` 提醒调用方单独做精度验收。若比较的是按位宽重打包的实验，需另外确认 `equivalent_precision`。

[硬件适配器](../../../mindie_agent/feature_design/hardware.py) 根据 [原语清单](../../../mindie_agent/sim/_data/primitives/manifest.json) 校验摘要，用 [芯片档案](../../../mindie_agent/sim/_data/profiles/ascend.json) 的 die 容量与 AIC、AIV 数换算。还可用 `Ascend910_9382`、`Ascend950PR` 和兼容的 `Ascend950PR_958b`。DT、PR 短名分别指向 9582、9579。P01–P04 约束 HBM 与片上搬运，P06 提供各模式的 K 和算力，P07–P09 提供 Vector 能力，P18 和 P20 约束互联与主机 DMA。表内启动延迟下界为 0。可单项覆写速率、延迟或容量，例如 `"cube_ops_per_s":{"bf16":320000000000000}`。报告保留 `certified`、`overrides` 与 `counterfactual`。

- [量化适配器](../../../mindie_agent/feature_design/quantization.py) 按[目录](../../../mindie_agent/sim/_data/checkpoints/curated_checkpoints.json)的实际键读取 90 个描述符。省略精度或使用 `"checkpoint":"default"` 按模型与代际选默认值，无匹配时显式报告 `selection_source=standard_bf16`。描述符覆盖与模型配对分别核算。目录中有些权重缺少结构图，有些图只有标准配方。
- 单选用 `checkpoint` 或 `precision`。联合搜索用 `checkpoints` 和 `quant_recipes` 数组。`"checkpoints":"all"` 在没有单独指定配方集时纳入全部关联权重和 `BF16, W8A8_DYNAMIC, W4A8_DYNAMIC, W4A16, FP8_MXFP4`。指定 `"quant_recipes":"all"` 可单独比较五种标准配方。真实权重禁止用 `kv_bits` 或 `expert_bits` 修改。
- 查 `quantization[i].target` 与 `.draft` 中的层号索引，再读 `.layouts`。规则组、层例外、辅助缓冲、FAQuant 闭区间、索引与 KV 独立精度、HF 一维和二维块缩放、UE8M0、FP4 专家及原生浮点豁免分别保留。几何不符的投影保留 `assume.project_checkpoint_geometry` 前提，未声明模块和缓冲宽度假设见 `notes`。
- `layout=NZ` 对参与分形存储的矩阵先计算 `align(rows,256/bits) × align(cols,16)`。发射时对每次局部矩阵乘计算 `2 × align(M,16) × align(N,16) × align(K,cube_k)`。每个活跃专家和尾块分别补齐。各精度共用一个 Cube，按各自操作数除以峰值再相加。原生模式不支持时直接排除。单独指定 `"execution":"weight_only"` 或给候选名追加 `:weight_only` 可按 BF16 发射，同时计入 Vector Cast 和片上流量。W4A8 还要支付向 INT8 解包的成本。

## 推导草稿与双向迭代

51 份结构图按字段组合。滑窗与全注意力层可独立设置头数、KV 组、头维和门控。逐层掩码决定专家、哈希路由、压缩倍率、块选择、区域压缩和辅助输入。选择后的读窗口和实际保留的历史分开计费。宽度为 0 的层输入表不分配权重。配置不能确定的结构请提供匿名图。

```json
{
  "model": {"catalog": "kimi-k3.1", "draft": "kimi-k3-dspark-block5"},
  "hardware": {"devices": 128, "sku": "Ascend950DT"},
  "workload": {"batch": 2, "input_tokens": 1024, "output_tokens": 8, "accepted_per_mille": 750},
  "slo": {"ttft_ns": 1000000000000, "tpot_ns": 1000000000},
  "checkpoint": "default",
  "features": {"drafts": [5]},
  "search": {"mesh": {"tp": [2], "pp": [2], "cuts": [48], "ep": [64], "etp": [1], "pcp": [1], "dcp": [1]}}
}
```

省略草稿耗时与外部 MAC 时，`derived_draft` 表示按目标内置 NextN、DSpark 或显式子图推导。账单包括草稿权重、每步状态与通信、目标层特征跨段传递及验证。DSpark 一次生成并行块，连续 NextN 逐步串行。单独传入草稿目录标识可核算子图。接受率仍由负载给出。

```json
{
  "model": "hunyuan-video-dit",
  "hardware": {"devices": 8, "sku": "Ascend950DT"},
  "workload": {"batch": 2, "video_tokens": 1024, "text_tokens": 16, "steps": 3, "cfg_branches": 2},
  "slo": {"ttft_ns": 1000000000000},
  "checkpoint": "default",
  "features": {"context": ["ring", "ulysses"]},
  "search": {"mesh": {"tp": [1], "pp": [2], "cuts": [20], "ep": [1], "etp": [1], "pcp": [4], "dcp": [2]}}
}
```

`bidirectional_iterative` 对双流和单流层按完整序列平方计费。可传 `video_tokens` 或 `image_tokens` 加 `text_tokens`，也可直接传总长 `input_tokens`。每步有 `cfg_branches` 个分支，`steps` 次迭代串行并计跨段反馈。上例在第 20 层后切段。Ring 和 Ulysses 的整次迭代任务分别需要约 227.89 和 186.81 ms。TTFT 约束整个任务，TPOT 为零，无 Decode、前缀复用或拆池。

## 定义候选域与叠加条件

省略 `search` 会自动穷举同池网格。每个池满足 `TP × DP × PCP × PP = die数`，DCP 整除 TP × PCP。MoE 的 EP × ETP 专家组整除阶段宽度，容纳完整 TP 组，且与 TP × DP 平面嵌套。任一因子可用数组限制。`cuts` 仅用于锁定已有部署，元素是切口前的层数。动态规划先满足容量，再最小化切口总字节，平局选较小峰值。容量不足时先求最小可达峰值。共置 P/D 使用同一组切口。下列对象可替换请求中的 `search`，省略 `prefill_devices` 会枚举所有非空拆分。两个子网格取笛卡尔积，大预算可先限制因子。

```json
{
  "deployments": ["colocated", "disaggregated"],
  "mesh": {"tp": [1], "pp": [1], "pcp": [1], "ep": [32]},
  "prefill_devices": [12],
  "prefill": {"tp": [1], "pp": [1], "pcp": [1], "ep": [12]},
  "decode": {"tp": [1], "pp": [1], "pcp": [1], "ep": [20]}
}
```

同时省略 `features` 和 `space.axes` 时启用自动规划。可用 `"space":{"auto":true,"axes":{"chunk":[0,256]}}` 固定一个轴并自动补齐其余轴。显式 `"features":{}` 只取默认策略。自动域是目录定义的有限取值。局部切分比较基准与 die 数、隐藏宽度及对应矩阵行数的最大公约数，分块比较基准与 `query_tile`，草稿比较关闭与输出长度允许的头部上限。其余宽度和步数可显式枚举。自动 Host 方案需要给出正的主机容量与 DMA 带宽。

[规划器](../../../mindie_agent/feature_design/planner.py) 的统计位于 `space.statistics`。先按图、工作负载和设备折叠无关轴，再以剩余取值的乐观边界对整段候选检查权重加状态、必读字节及有序通信轮数。默认随自动规划开启，可用 `space.prune` 单独控制。每段 `multiplicity` 给出覆盖大小。`structurally_folded` 等于 `illegal + hardware_excluded + lower_bound_pruned + exact_candidates`。精确阶段复用等价子问题。最后按四个目标删除被严格支配的见证，同成本方案全部保留。支配计数发生在计费之后，所有存活行仍参与 Must。`certificate_rows` 是待核验行数。大网格、长序列和大量自定义轴会增加求解与核验时间。

对于有大量网格的请求，可用 `solve_summary()` 分网格求解。传入调用方管理的 CPU 进程池即可并行执行，省略 `executor` 时顺序处理。每个网格在原有轴上完整求解，按网格顺序合并含待确认方案的必选项、最小修改集和全部并列前沿。

```python
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from mindie_agent.feature_design.api import solve_summary, verify_with_lean

if __name__ == "__main__":
    request = json.loads(Path("request.json").read_text(encoding="utf-8"))
    with ProcessPoolExecutor(max_workers=8) as pool:
        result = solve_summary(request, executor=pool)
    print(result["can"], result["must"], result["worth"]["pareto"])
    if result["selected"]:
        print(verify_with_lean(result["selected"]["report"]))
```

`feature-design/summary/1` 的 `can.counts` 按压缩后记录数统计，`statistics` 另列各阶段覆盖的组合数。优先选择见证，再依次最小化 TPOT、TTFT、HBM、Host 和方案号。只有待确认方案时，`selected` 保留首选点的未决条件。全部排除时它为空。外层 `plan` 仍是原域方案号，`selected.report` 重建该点的完整账本，内层方案号为 0。上面的 Lean 调用只核验入选点。要审计整个域、查看各行缺口或求切换阈值，请用 `solve()`。

显式 `features` 是各轴候选值的笛卡尔积，首值和第一种部署构成修改基线。未给出的轴采用 [Policy](../../../mindie_agent/feature_design/domain.py) 默认值。`space` 保留枚举顺序。下面列出常用轴和映射，完整规则见 [声明目录](../../../mindie_agent/feature_design/_data/controls.json)。

| 轴 | 数学作用与工程映射 |
|---|---|
| `local_tp, output_tp, shared_tp, vocab_tp` | 分别切输入、O、共享专家和词表投影。前三项对应 `additional_config.finegrained_tp_config` 下的 `qkv_iproj_tensor_parallel_size, oproj_tensor_parallel_size, shared_expert_tensor_parallel_size`。词表拆分需同时处理 embedding 和 lmhead。局部输入、输出和词表宽度 0 表示继承全局 TP。 |
| `lookup=hbm/host/shard, lookup_tp` | 本地表、Host 按行查表、DP 分片。参考 `additional_config.engram_config.cpu_offload` 和 `embedding_across_dp`。分片宽度默认取整个 DP 组，PLE 需适配。 |
| `kv=resident/offload/hisparse, weight_offload` | KV 常驻、整块回填或选择后回填。选择器和索引留在设备，主机流量合计权重、查表、KV 回填及写回。HiSparse 需适配 `--attention-config` 和 `--kv-transfer-config`。 |
| `mla=expand/decode/absorb` | 展开、仅 Decode 吸收或两相吸收。混合模式在同池保留两套变体。参考 `additional_config.enable_mlapo`，需验证实际矩阵布局和生命期。 |
| `prepare=resident/online, chunk, reuse` | 常驻准备矩阵或按块转换。分块用 `--enable-chunked-prefill` 与 `--max-num-batched-tokens`，按每请求块长推算实际全批上限。缓存命中可减少后缀计算。 |
| `eplb, hot_copies` | 热专家及冷负载的峰值和副本槽位，参考 `--enable-eplb` 与 `--eplb-config`。 |
| `overlap, comm_overlap, dual_batch, mega_moe` | 共享专家多流、分块通信掩盖、双微批、融合所有权。`additional_config.multistream_overlap_shared_expert` 和融合共享输出的 MegaMoE 互斥。`VLLM_DISABLE_SHARED_EXPERTS_STREAM=0` 是替代入口。 |
| `drafts`、跨池 | `--speculative-config` 声明 MTP 草稿数。P/D 需要匹配的 `--kv-transfer-config` 生产和消费端。 |
| 权重、缓存与芯片 | `--model`、`--quantization ascend` 和 `--quantization-config` 给出权重和逐层规则。统一 C8 用 `--kv-cache-dtype int8`，混布用 `auto` 和按所有者列出的适配表。另列 `additional_config.fp8_mode`、NZ、Vector、SKU 验证项。 |
| 草稿、块稀疏与上下文 | `--speculative-config` 携带模型、块长和目标层号。`--attention-config` 携带每组层号、候选块和局部窗口。Ring 与 Ulysses 需适配。 |

目录按 [来源版本](../../../THIRD_PARTY_NOTICES.md) 保存 5,750 条站点记录，其中 1,861 条是声明。环境变量、CLI、`additional_config`、配置字段和扩展引用分别有 686、992、237、3,438 和 397 条。70 个原语及其条件描述作用、资源、前提和互斥。`generic` 是通用入口，`needs_adapter` 需要工程验证，`implementation.*` 是实现任务。`bind` 提示待填参数，`alternative` 表示替代路径。引用、诊断和已退役项保留来源信息。求解不读取版本支持表。

## 读账单与决策

[代数内核](../../../mindie_agent/feature_design/algebra.py) 对矩阵块、工作节点和层账单去重存储。`ledger.term_columns` 与 `ledger.work_columns` 分别定义 `terms` 与节点 `work` 的列序。用 `raw_mac` 对账原始乘加，用 `effective_cube_ops`、`cube_ticks`、`dequant_bytes` 和各搬运字节定位分形浪费及瓶颈。`ledger.storage` 按层保留权重和状态。`ledger.layers` 依次为设备权重、缓存、主机权重、主机缓存、临时空间、末端状态、提示词状态、节点编号。`ledger.routing` 按微批保存路由参数、峰值、活跃槽数和包大小。阶段层区间为左闭右开。

- 默认依次执行投影、选择、回填、注意力、归约、分发、路由计算、合并。单个算子允许 MAC 和 HBM 并用。并发取分支时长和各物理通路总工作时长的最大值。需要确认的独立服务条件为 `independent_shared, independent_tiles, dual_batch_service`。PCP 在查询条带之间交换新增历史，递归层还要传递块边界状态。双微批共用不可变查找表。通路按组内最忙 die 计，Ring AllReduce 为 `2(w−1)` 轮，每次 All-to-All 为 `w−1` 轮。路由采用均衡源/目的关联、每个远端作业一份向量，热点按副本均摊，未建模交换网络拥塞。
- MLA 对每对位置的工作从 `heads × (rope + nope + value)` 变为 `heads × (rope + 2 × rank)`。同时改写 Q、KV 展开和 O 的矩阵、激活读写与常驻空间。门控在 V 和 O 之间时保留单独的 V 映射。KPool 尾部与完整池分开。投机验证并集用 `sparse_union_per_mille` 控制新访问比例。外部计费时草稿每步取 `draft_step_ns` 和已声明 MAC、权重流量时长的较大值。`accepted_per_mille` 是每个草稿位置的平均提交率。正收益要求验证总时长严格小于基准步时长乘以有效提交数。
- [流水切分](../../../mindie_agent/feature_design/topology.py) 按 `(producer,kind,cut)` 计一次跨段传输。只知道完整写层集合时，最近写层给出存在界，反向为读层分配最早未用写层给出最坏界。任意受限来源集合使用保守包络，`exact_source_bounds=false`。`source_bounds` 含稳健切分和缺口。仅在确认最近生产层规则后加入 `assume=["nearest_full_index"]`。
- **Can** 在 `plans[id]` 给出 `witness`、`open` 或 `excluded`。分别表示满足声明的数学约束、有未决条件、结构冲突或违反必要不等式。`missing` 指出需要确认的前提。`reduce_by=[分子,分母]` 表示 `(需求−上限)/需求`。`tps_upper` 是逻辑 token 速率分数，`window_capacity_tps` 固定另一相目标，仅核算服务时间预算。
- **Must** 在 `fixed` 固定网格，在 `joint` 合并整个声明域。保留 open 行推导共同值、最低门槛和按集合包含关系最小的修改。`forced_mechanisms` 只列搜索过不同值的轴。没有存活行时输出共同缺口与最小最大削减比，不作空集必选推断。`vllm_feature_mapping` 和 `operator_and_system_targets` 引用具体方案。
- **Worth** 对确定见证按单 die HBM、Host 总量、TTFT、有效 TPOT 做严格非支配筛选。同一负载下后两者也确定吞吐上界。容量曲线给出固定切分集上最快 Decode 首次可用和严格改善的位置。`search.bandwidths` 可选 `hbm, fabric, ingress`。速率和轮延迟阈值固定其余条件，按整数相邻点检查时限和共享窗口。`-1` 表示单独放宽该量也无法达到时间目标。`mtp` 给出严格收益所需的最小接受数和千分率。

## 复现与证书边界

```bash
(cd formal && lake build && lake env lean AxiomCheck.lean)
lean -s131072 Replay.lean
MINDIE_REQUIRE_LEAN=1 python3 -m pytest -q tests/test_feature_design.py
```

[测试基准](../../../tests/test_feature_design.py) 使用上面的工程预算。GLM-5.3 用 64 die，其余为 32 die。Qwen 提示词为 128 Ki，TTFT 48 秒，其余为 32 Ki 和 12 秒。TPOT 均为 4 ms，同时要求 48k Prefill 和 4k Decode token/s。硬件峰值、草稿服务、命中率和已确认的并发前提都是输入假设。下表只指测试中 TP1、DP=EP、PP1 的特性域。

| 模型 | 见证 / 未决 / 排除 | 决策 |
|---|---|---|
| DeepSeek V4.1 Flash | 4 / 4 / 4 | Engram 需要分片或 Host。Host 配 MTP2 的正收益门槛为 539‰。 |
| Kimi K3.1 | 0 / 0 / 16 | 所有组合都超出 Decode HBM 预算，公共削减下界约 69.92%。 |
| GLM-5.3 | 0 / 0 / 32 | 最优共享窗口仍需削减约 2.60%。单独测试 44k 时两个见证都要求吸收、O16、共享重叠与 MTP4。 |
| GLM-5.3 Flash | 2 / 2 / 8 | Decode 吸收与 MTP2 必选。两相吸收进入确定前沿。 |
| Qwen4-35B-A3B | 6 / 6 / 0 | PLE 可常驻、分片或放在 Host。另测 Host PLE 无草稿时，HiSparse 与常驻 KV 的容量切换点约为 1.59 和 4.09 GiB。 |

自动拆池对照沿用 DeepSeek 预算，将 Prefill 目标提高到 100k，固定 Host 查表、无草稿和独立共享专家。令 `mesh`、`prefill`、`decode` 均只限制 TP、PCP、ETP、PP 为 1，同时允许共置与拆池，省略 `prefill_devices`。所有 31 种非空拆分与共置共 439 个候选，6 个见证都要求 12P/20D。P 侧 EP 可取 6、12，D 侧 EP 可取 5、10、20。

[导出器](../../../mindie_agent/feature_design/certificate.py) 生成独立的 Lean 4.14.0 源码。内核用 `by decide` 重算网格、候选覆盖、打包和矩阵成本、专家负载、串并行账单、跨段计费、最优连续切分、交接、SLO、削减分数、必选项、最小修改集、前沿及阈值。内核还核验模式准入、分形与末块、共享 Cube 的有理时间、Vector 解包、逐层绑定与缓存、混合进制后缀的下界排除及分组 Pareto 合并。每条定理的 `#print axioms` 只允许 `propext`、`Classical.choice`、`Quot.sound`。测试包括篡改模式、峰值、豁免、缓存、补齐、Cast、剪枝和统计，均须由内核拒绝。

证书的输入前提包括模型提取、结构适用性、原始张量形状、非矩阵访问量、算子依赖和服务假设。它不证明后端已经实现这些调度，也不保证实测时延或精度。改变量化位宽时需独立验证 `equivalent_precision`。只在有证据时把对应条件加入 `assume`。

## 硬件分位数与随机负载

旧单点请求继续使用 `feature-design/2`。指定 `feature-design/3`、传入 `envelope` 或分布字段即可启用区间。已有 SKU 单点请求也可用 `solve_envelope` 或 CLI `--envelope`。手填峰值不能借用其他硬件的分位数。

```python
from mindie_agent.feature_design.api import solve, verify_with_lean

q = dict(
    schema="feature-design/3", model="glm-5.3",
    hardware=dict(sku="Ascend910_9382", devices=32),
    search=dict(mesh=dict(tp=[1], dp=[32], ep=[32], pp=[1])),
    envelope=dict(rate_quantile="p05", latency_quantile="p95", tail_risk="1e-2"),
    workload=dict(batch=32, input_tokens=8192, output_tokens=128,
                  routing=dict(model="hotspot", hot_per_mille=180),
                  accepted_per_mille=[800, 950], prefix_hit_per_mille=[100, 700],
                  sparse_union_per_mille=[50, 800]),
    features=dict(reuse=[True], eplb=[True], hot_copies=[4], drafts=[2]),
    slo=dict(ttft_ns=3000000000, tpot_ns=100000000),
)
report = solve(q)
print(report["joint"]["can"], report["plans"][0]["thresholds"])
print(verify_with_lean(report))
```

[硬件适配器](../../../mindie_agent/feature_design/hardware.py) 读取经 SHA256 核对的原语表。服务档按同一切分重算串行和并行账本。每个有序通信轮计一次 P18 启动，每个 Cube 叶计一次 P06 屏障，每个 D2H 叶计一次 P20 同步。三者是可检验的服务假设。速率取下整、延迟取上整，物理档沿用已认证的整数峰值和延迟下界。速率档可选 p05 或 p50，延迟档可选 p50、p95 或 p99。默认使用表级 P18，可用 `fabric_scope` 指定 `d2d_intra_node` 或 `d2d_intra_package`。指定模式缺失启动分布时保持缺测。`active_cast_aivs` 默认整片 AIV，限制活跃数时结论仅适用于该假设。

[概率界](../../../mindie_agent/feature_design/tails.py) 只用整数和有理数。默认单步风险 10‰，也可提供 `tail_risk_per_mille`，或用字符串 `tail_risk` 精确表示小数和分数。路由与接受率同时声明时各分一半预算，每相独立核算。

- `routing.model=uniform` 或 `hotspot` 假定各次分配独立。令 h 为热点混合权重，c 为副本数，e 为 EP 宽度。最忙 Rank 的单次概率上界为 h/c+(1−h)/e。EPLB 能再分配冷流时取 max(1/e,h/c)。对 n 次分配和阈值 k，用下降阶乘 (n)ₘ pᵐ/(k)ₘ 约束至少 k 次命中的概率，m 最多 256。按层次、微批、分块、专家组和 Rank 做并集分摊，并与确定性 n 取交。中心档取最忙 Rank 的向上取整期望。有关联的 top-k 或突发流量需重新确认概率模型。
- 整数 `accepted_per_mille` 保持旧平均提交率语义。区间表示逐位置条件接受率，首拒即停。位置 j 的成功概率为 pʲ，跨请求独立。每位置对失败次数求上界，求和得到批均提交下界。中心档取区间中点的几何和，乐观物理档保留所有可能提交的位置。期望两端单独保存在 `commits.expected`。
- 并集比例与前缀命中率用千分数闭区间。启用 `reuse` 后至少保留最后一个提示词位置。分块与查询条带可能打破端点单调性，按区间内整数千分点及中心点求相应极值。

## 读取区间决策与证书

`plans[i].points` 按 `optimistic / median / conservative` 列出根节点、容量、提交量和时间。缺失有效通道时，经验档 `timing=null`，仅在 `conditional_at_missing_floors` 展示缺测项取物理界的条件计算。只含 p50、未封存的高 CV、未测通道均不能产生完整经验档。硬件分位数是边际统计量，稳健性以相关通道同时满足所列服务水平为条件。工作量风险预算不覆盖硬件失约，中心档和保守档均不能直接解释成实测端到端分位数。

| 方案状态 | 判定 |
|---|---|
| `excluded` | 物理档已违反 SLO 或容量，条件违约概率为 1。结构冲突、模式不支持及剪枝另列原因。 |
| `open` | 物理档通过，存在未确认前提或使用了缺测通道。 |
| `quantile_sensitive` | 物理档通过，保守档超标。 |
| `robust_witness` | 前提与用到的分位数齐全，保守档达标。 |

固定域与联合域分别给出所有存活方案和稳健子集的 Must，Worth 输出乐观和稳健两条前沿。`thresholds.single_lane` 固定其他保守值，给出最小整数速率、峰值百分比或最大延迟。`joint_recovery_per_mille` 表示从保守档向物理档共同恢复的最小比例。仅能联合修复时，`joint_lanes` 给出一组撤回任一成员都会超标的目标。MTP 的严格收益和达标门槛分别为 `minimum_per_mille` 与 `minimum_slo_per_mille`，1001 表示区间内无解。

[区间证明](../../../formal/FeatureDesign/Interval.lean) 在工作量、轮数和延迟非降且正速率非升时，对任意串行与并行组合证明三档时间有序。[尾界](../../../formal/FeatureDesign/Tails.lean)、[路由](../../../formal/FeatureDesign/Routing.lean)和[选择](../../../formal/FeatureDesign/Selection.lean)核验矩、风险、分组补齐、流量、候选覆盖、时间、分类和阈值相邻点。原始负载、图结构、未声明前提及校准的适用性仍由调用者提供。

## 真机窗口对账与补测工单

[集成桥](../../../mindie_agent/integrations/feature_trace_reconcile.py) 复用 Profiler 读表、事件识别与集合通信去重。窗口 `rows` 以零起算数据行，`time_ns` 以设备时间，`steps` 要求原生数字步号。窗口及层号均左闭右开。每次只选择一台设备。以下只取 16K 的独立采集行，SKU 后缀、PP3 及层位置为条件投影。

```python
from pathlib import Path
from mindie_agent.integrations.api import TraceWindow, reconcile_feature_trace, verify_feature_trace
from mindie_agent.feature_design.api import calibration_workorders, workorders_markdown

csv = Path("tests/profiler/fixtures/attention_cache_contracts/a5_kimi_mla31.csv")
q = dict(model="kimi-k3", checkpoint="Eco-Tech/Kimi-K3-w4a8",
         hardware=dict(sku="Ascend950DT_9582", devices=24),
         search=dict(mesh=dict(tp=[8], pp=[3], dp=[1], ep=[8], etp=[1], pcp=[1], dcp=[1])),
         workload=dict(batch=1, input_tokens=16384, output_tokens=2),
         features=dict(mla=["decode"]), slo=dict(ttft_ns=1200000000000, tpot_ns=5000000000))
window = TraceWindow("decode", "rows", 1, 2, "excerpt", 3, 4)
trace = reconcile_feature_trace(csv, q, window, plan_id=0)
print(verify_feature_trace(csv, q, window, trace))
orders = calibration_workorders([trace], inventory_skus=["Ascend950DT_9582"])
print(workorders_markdown(orders))
```

`excerpt` 仅比较已匹配片段，空白时间列入未观测。完整连续的 `layers` 或 `phase` 才能计入内部断流候选。单个 kernel 用完整时长比较，重叠部分在墙钟上只归最早开始的事件。裁剪行、部分匹配和无法分离的组合超额不会触发单原语退化。断流仅能提示 Host 同步或下发问题，判因还需主机时间轴。

[对账证明](../../../formal/FeatureDesign/Residual.lean) 核验窗口裁剪、独占时长、分类和守恒。墙钟等于未观测、内部空泡、碎算子及额外搬运税、暴露的单核超额和其余忙时之和。快过物理界的缺口独立报警，不从忙时扣除。Kimi 样例实测 23,872 ns，吸收假设的保守档为 5,203 ns。改为展开后乐观档为 55,058 ns，优先复核布局、历史长度和驻留前提。`verify_feature_trace` 会先重读原始采集和请求。

`mindie-calibration-workorder/1` 按 SKU、原语、指标和界类型合并。P21 至 P24 分别提议补测跨步稀疏读取、多流争用、消息分段与不齐专家组。保留形状、步长、消息字节、并发通路、统计单位和决策 ID。CLI 的 `--workorders workorders.json --workorders-md workorders.md` 导出方案和 SKU 库存缺口。每个测点保留原始样本及对照，独立确认物理界，再重放所关联的方案。工单不会改写原语表。

## 校准叠加与跨分段保序

默认按 SKU 自动发现 `mindie_agent/feature_design/_data/calibration_overlays/*.json`。使用 `envelope.calibration_overlay` 指定单个文件，或传入 `base` 重放原表。显式文件必须与请求 SKU 相同。加载器核验 `mindie-calibration-overlay/1`、UTC 时间、来源与两个 SHA-256 字段的格式、单位、样本数、分位顺序和原语几何，拒绝重复键、重复分段和非有限数。证书保存原始 JSON 与文件摘要。原始样本及租约的真实性仍需从采集方核对。

```python
from pathlib import Path
from mindie_agent.feature_design.api import quantile_envelope

sku = "Ascend910_9362"
original = quantile_envelope(sku, overlay="base")
table = quantile_envelope(sku, overlay=Path("samples.json"))
assert all(a.optimistic == b.optimistic for a, b in zip(original.lanes, table.lanes, strict=True))
```

补测只填入缺失的经验分位带。已测通道、物理峰值和 `excluded` 集合保持原值。P21 只折减选中行的读带宽。P22 按并行分支的通路组合和独立耗时匹配，放大最长分支并保留共享资源上界。P23 匹配集合通信类型、秩数、链路与包长，已含启动的整包时间与基础成本取较大值。P24 只向不均匀专家组收取相对均匀对照的非负调度开销。中位与尾部工作量落在不同分段时，用保守服务参数分别计价后取较大值。超出测量范围的形状不会借用另一分段的观测。

[校准证明](../../../formal/FeatureDesign/Calibration.lean) 证明双界保序、硬界不变、最后一个缺测前提的消除、工单收缩和未解释残差非增。`closure` 给出前后状态计数、已解方案和待测指标。结构假设未确认时方案仍为 `open`。对账逐项保留 `baseline_theory` 与 `theory`。缺测时未解释时间取超出物理界的暴露部分，已测单核取超出保守档的暴露部分。`resolved_ns` 为前后差值，不重复计入墙钟。补齐指标和已覆盖的测量工单消去，未覆盖的几何继续待测。

[语料矩阵](../../../tests/feature_design/trace_matrix.py) 以互不重叠的行窗覆盖 44 份设备 CSV，共 112 窗。另一个步级汇总文件无算子行。匿名样本的模型、SKU 后缀和部署均为条件投影。每窗重新读表，检查摘要、归一化、事件分区与墙钟守恒，再用 Lean 4.14.0 验证。`controls.json` 的第 3 版用列字典与共享 DEFLATE 表保存控制项。回归按 5,750 项全部字段的规范化摘要核对解码结果。
