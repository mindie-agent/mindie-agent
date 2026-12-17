---
schema: mindie-graded-unit/1
id: unit-moe-post-weight-dual-quant
revision: 2
status: active
tier: L1
category: measurement
domain_path: operators/ascendc-patterns
evidence_strength: reproduced_empirical
title: Ascend A5 MXFP MoE post-GMM2 weighting and dual activation quantizer parity
conditions:
  soc: [Ascend950DT]
  npu_model: [Ascend950DT_9582]
  cann: [9.3.0.P253]
  dtype: [bfloat16, fp8_e4m3fn, fp4_e2m1, fp8_e8m0]
  op_family: [moe, grouped_matmul, swiglu]
inherits_from: []
provenance:
  source_type: reproduced_empirical
  source_locator: "Ascend 950DT paired MXFP MoE quantizer and routing-weight ordering invariant tests, 2026-12-16"
  supersedes: []
triggers:
  keywords: [MXFP, MoE, post-weighting, SwiGLU, quant_mode, scale_alg, UE8M0, 反排, 双量化, routing_v2]
  error_signatures:
  - Expert IDs match but moving probabilities into SwiGLU changes every routed row
  - Two activation quantizers disagree on a constant MXFP block
---

# Preserve post-GMM2 weighting and exact activation quantizer semantics in MXFP MoE fusions

When fusing routed MXFP MoE chains on Ascend 950DT (entry routing + dynamic MX quant → GMM1 → SwiGLU + middle MX quant → GMM2 → weighted unpermute + shared expert), verify **both** where routing probabilities multiply AND which UE8M0 scale rounding algorithm each quantizer stage uses before benchmarking performance.

## 1. Two cheap numerical rejection tests before fusing

| Controlled probe | Expected invariant | Bug caught |
| --- | --- | --- |
| Unit gate/up with non-power-of-two routing probability `w` | Weighting after GMM2 (`w * D(Q2(BF16(SiLU(g) * u)))`) reconstructs `w` | Folding `w` before middle quantizer `Q2` shifts MX block exponent and perturbs every routed row |
| Constant finite BF16 activation block (for example `1.875`) | Entry quantizer `Q1` (`npu_moe_init_routing_v2(quant_mode=3)` / `scale_alg=1`) and middle quantizer `Q2` (`npu_swiglu_group_quant(quant_mode=2)` / `scale_alg=0`) choose distinct `(E4M3FN code, UE8M0 scale)` pairs | Substituting one quantizer formula for both stages silently injects systematic ~1–5% L2 drift |

## 2. Exact UE8M0 scale and rounding-site boundaries

- For finite BF16 blocks (group size 32) with max-abs biased exponent `e` and 7-bit mantissa `f`:
  - `npu_moe_init_routing_v2(quant_mode=3)` (`Q1`, `scale_alg=1`) returns scale byte `0` for an all-zero block and `max(1, e - 8 + [f > 96])` for nonzero blocks.
  - `npu_swiglu_group_quant(quant_mode=2)` (`Q2`, `scale_alg=0`) computes `max(0, e - 8)` on the **BF16-rounded** SwiGLU product `BF16(SiLU(g) * u)`.
  - Clip scaled finite values to `±448` before rounding to `E4M3FN`. Scale byte `0` still participates in scaling (`code * 2^(scale_byte - 127)`).
- Check the subnormal lower boundary (`0x0001`) against the exact baseline producer: `npu_moe_init_routing_v2` and standalone `npu_dynamic_mx_quant(scale_alg=1)` can emit different `(data, scale)` byte pairs that reconstruct the same mathematical value.
- **Rounding site matters**: keeping `SiLU(g) * u` in FP32 prior to `Q2`, or rounding only `SiLU(g)` before multiplying by `u`, diverges from `npu_swiglu_group_quant` across thousands of data and scale bytes. Round the product to BF16 before `Q2` if matching the native operator byte-for-byte.

## 3. Reduction, shared expert, and anti-serial pipeline rules

- Assign **one writer per `(token, hidden_tile)`** during unpermute reduction: read routed expert outputs in original Top-K order, multiply by routing probabilities in FP32, accumulate sequentially, and round the sum to BF16.
- Test routed and shared expert branches independently before checking their sum so shared-expert scale or gate-sigmoid mismatches cannot mask routed-branch drift.
- **Never fuse MoE stages with global `grid_barrier()` barriers between routing, GMM1, SwiGLU, GMM2, and unpermute**: global barriers serialize AIC and AIV pipes (collapsing MFU/MBU below 35%). Use tile-local producer-consumer flags (`mindie_agent/kernel/native/a5_tile_primitives.hpp` and `schedule_skeletons.hpp`) so SwiGLU/quantization and shared-expert work hide behind Cube/HBM weight loading.
