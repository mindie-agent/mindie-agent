---
category: sop
conditions:
  cann_versions:
  - '>=8.5.0'
  soc:
  - Ascend910B
  - Ascend910B1
  - Ascend910B2
  - Ascend910B3
  - Ascend910B4
  - Ascend910_93
  - Ascend950
  - Ascend950DT
  - Ascend950PR
  dtype:
  - bfloat16
  - float16
  - float32
  - int8
  - fp8_e4m3fn
  - float8_e4m3fn
  - fp8_e5m2
  - float8_e5m2
  - float8_e8m0fnu
  - hifloat8
  workloads:
  - MC2
  - MoeDistributeDispatchV2
  - MoeDistributeCombineV2
  - Large-EP MoE collective-compute fusion via MC2 DispatchV2 and CombineV2
domain_path: operators/transformer-fused/moe-mc2-gmm-and-rope
evidence_strength: software_contract
id: unit-ops-transformer-mc2-moe-distribute-dispatch-and-combine-v2-contract
inherits_from: []
provenance:
  evidence_refs:
  - https://gitcode.com/cann/ops-transformer/blob/4891cf6a210bf08a4a9bb26f7c1e2277ed43c860/mc2/moe_distribute_dispatch_v2/docs/aclnnMoeDistributeDispatchV2.md
  - https://gitcode.com/cann/ops-transformer/blob/4891cf6a210bf08a4a9bb26f7c1e2277ed43c860/mc2/moe_distribute_combine_v2/docs/aclnnMoeDistributeCombineV2.md
  - https://www.hiascend.com/en-sg/document/detail/en/Pytorch/2620/apiref/customapi/docs/en/custom_APIs/torch_npu/torch_npu-npu_moe_distribute_dispatch_v2.md
  - https://github.com/vllm-project/vllm-ascend/blob/fd7574116d21e21361acc0de0d2aca777e0bc564/requirements.txt
  - https://github.com/vllm-project/vllm-ascend/blob/fd7574116d21e21361acc0de0d2aca777e0bc564/vllm_ascend/ops/fused_moe/token_dispatcher.py
  - https://github.com/vllm-project/vllm-ascend/blob/fd7574116d21e21361acc0de0d2aca777e0bc564/vllm_ascend/ops/fused_moe/moe_utils.py
  - https://github.com/vllm-project/vllm-ascend/blob/fd7574116d21e21361acc0de0d2aca777e0bc564/vllm_ascend/quantization/utils.py
  - https://github.com/vllm-project/vllm-ascend/blob/fd7574116d21e21361acc0de0d2aca777e0bc564/tests/ut/ops/test_token_dispatcher.py
  source_digest: aa39922b50f2ae0762cf97f4e450dc08d50681e2dd1ae9ddd78e84dc84bfa81e
  source_locator: vllm-project/vllm-ascend@fd7574116d21e21361acc0de0d2aca777e0bc564:vllm_ascend/ops/fused_moe/token_dispatcher.py
  source_type: code
  supersedes: []
revision: 2
schema: mindie-graded-unit/1
summary: Trace MC2 token routing, INT8 or MXFP8 dispatch, expert scale layout and
  weighted combine. Check the active quantization policy and HCCL window size.
tier: L2
title: MC2 MoeDistributeDispatchV2 and MoeDistributeCombineV2 routing and quantization
triggers:
  error_signatures:
  - MC2 expert input differs after token dispatch
  - MC2 路由后精度下降或量化尺度错位
  keywords:
  - aclnnMoeDistributeDispatchV2
  - aclnnMoeDistributeCombineV2
  - npu_moe_distribute_dispatch_v2
  - npu_moe_distribute_combine_v2
  - ep_world_size
  - quant_mode
  - comm_quant_mode
  - combine_quant_mode
  - dynamic_scales
  - expert_scales
  - y_dtype
  - MXFP8
  - E8M0
  - scale_alg
  - MC2
  - ops-transformer
  - HCCL_BUFFSIZE
---
## Fused Collective-Compute Contract

`aclnnMoeDistributeDispatchV2` groups top-k token copies by destination expert. Across ranks, match the EP/TP groups and check `moe_expert_num % (ep_world_size - shared_expert_rank_num) == 0`.

Save `assist_info_for_combine` and EP/TP receive counts for the matching `aclnnMoeDistributeCombineV2`. Combine restores token order and sums the expert outputs with router weights (`expert_scales`). Keep those weights separate from activation scales.

## Identify the payload

Use the observed `dtype` to investigate the token, scale or expert output. Check device support for each conversion. `quant_mode` specifies conversion **inside Dispatch**. Mode 0 forwards the input. Record `x.dtype`, `scales`, `y_dtype`, `expand_x.dtype` and valid `dynamic_scales` together.

- TorchNPU 26.2 lists BF16/FP16 pass-through and mode 2 dynamic INT8 for A2/A3.
- Its Ascend 950DT table distinguishes static (1), per-token dynamic (2), per-group (3), MX (4) and clipped MXFP8 (5). Mode 4 takes no input scales and emits E8M0 scales, one per 32 features with an even group count.

## Trace the framework policy

In vLLM-Ascend `fd7574116` (torch-npu 2.10.0.post7), trace `comm_quant_mode` and `get_dynamic_mx_quant_scale_alg` separately. An explicit zero differs from an unset mode. `scale_alg=0` uses the block maximum exponent and may saturate large values. CEIL (`scale_alg=1`) rounds the scale up to cover the FP8 range.

For W8A8MXFP with CEIL scaling and MX communication, the dispatcher calls `npu_dynamic_mx_quant` before routing. It requests mode 0 with E4M3FN values and a `[tokens, blocks]` E8M0 scale view to avoid requantization. TorchNPU 26.2's 950DT mode-0 table omits E4M3FN. Verify this framework call against the installed operator and device before enabling it.

## Verify each stage

1. Track each token and its scale bytes through expert sorting. For A5 MXFP grouped matmul, check the scale layout `[rows, blocks // 2, 2]`. Match `expert_token_nums_type` to prefix sums (0) or counts (1).
2. Compare the router-weighted sum with the actual Combine output. This framework gives a nonzero `combine_quant_mode` priority over explicit `comm_quant_mode`, then uses the model default. The CEIL path defaults to BF16 return.
3. For capacity faults, check the effective HCCL window per domain. Size `HCCL_BUFFSIZE` by device and `comm_alg` using peak batch, hidden width, top-k, local experts and EP size.
