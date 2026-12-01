---
schema: mindie-graded-unit/1
revision: 1
id: unit-deepinfer-abi-probe-and-primitive-replay-workflow
tier: L3
category: workflow
domain_path: model-recipes/deepseek-v4-guides
evidence_strength: software_contract
title: DeepInfer ABI probe and primitive replay workflow
conditions:
  op_family:
  - deepseek_v4
  - attention
  - moe
  - kv_cache
  soc:
  - Ascend950
  dtype:
  - bfloat16
  - fp8_e4m3fn
  - fp4_e2m1
inherits_from:
- unit-deepinfer-tilelang-ascendc-persistent-pipeline-sop
provenance:
  source_type: source_audit
  source_locator: https://github.com/deepseek-ai/DeepInfer/blob/HEAD/README.md
  source_digest: sha256:b55624158ada4dc21b882d24ded06bf82f65350b44d170877b68395712cd670d
  source_version: 0.1.0
triggers:
  error_signatures:
  - A provider probe misses expected launches or mixes rank clocks
  keywords:
  - DeepInfer
  - ds-deep-04
  - kernel details.csv
  - sim bridge.py
---

# DeepInfer ABI probe and primitive replay workflow

1. Pin the A5 SKU and exact bundle for each CANN 9.1/9.2/9.3 case, including torch/torch_npu, TileLang, BiSheng, provider sources, dependency revisions and wheel hashes. `ds-deep-04` designs the A5 harness. The 9.1.0 five-provider build is unverified. FlashMLA's documented minimum is 9.2.0, DeepEP's validated stack is 9.2.0, and the audited DeepGEMM/TileKernels builds require 9.3.0. Record install, import, first-launch and oracle outcomes independently. Retain unavailable ABI rows until a device probe seals their signature and actual kernel expansion.
2. Run the harness on a reserved A5 target with fixed shape, dtype, strides, stream and cache state. Capture native `kernel_details.csv` and join `sim_bridge.py` observations to the annotated rows by case, rank, source CSV and source row. Match symbols and expected launch multiplicity for `sparse_attn_fwd_kernel`, `fp8_gemm_impl` plus any `transform_sf`, `topk_select_kernel`, and EP issue/epilogue pairs. Keep unexpected rows visible and EP ranks in their own clock domains. Treat missing required rows as case failures. Separate unprofiled timing and profiler attribution.
3. Lower each matched port into `LeafExecutionProgram`. Bind P01/P05 to actual directional memory and residency, P02/P03/P04 to operand/Fixpipe/store routes, P06 to issued Cube modes, and P07–P11 to emitted Vector operations. Use P12–P14 for actual local, cross-core and mutex edges, P15 for actual launches, P16/P17 for stream and AICPU events, P18/P19 for evidenced collective/peer service, and P20 for actual host movement. Preserve owner and group scopes, peak slot liveness and drained publication. **[ARCH-ESCALATION]** Exact UBMEM/URMA replay requires typed heterogeneous events and protocol-specific service evidence. Keep the structural counts and applicable certified cuts until then.
4. Compare CANN and DeepInfer graphs with identical observable outputs, initial residency, valid selection and ordering. Trace extra score, selector, remap, scale conversion and epilogue occurrences. Report useful versus issued work, physical bytes, paired overlap and graph wall time. Require `l_star_us <= duration_us` using the same admitted directional bytes, placed owner demand, readiness and link cuts as the executable schedule. Probe results from 9.3.0 alone do not verify version-sensitive 9.1/9.2 launch or transport paths.

## Source references

- [DeepInfer `README.md`](https://github.com/deepseek-ai/DeepInfer/blob/HEAD/README.md) · SHA-256 `b55624158ada4dc21b882d24ded06bf82f65350b44d170877b68395712cd670d`
- [DeepInfer `scripts/build_vendor.sh`](https://github.com/deepseek-ai/DeepInfer/blob/HEAD/scripts/build_vendor.sh) · SHA-256 `2256ec58231a8e5267ff2403a7c4915d450083c2c731a4480b4d4485705e7571`
- [DeepInfer `deepinfer/model_executor/models/v4_modules/index_attn.py`](https://github.com/deepseek-ai/DeepInfer/blob/HEAD/deepinfer/model_executor/models/v4_modules/index_attn.py) · SHA-256 `e269196c3c8d2db7041f7f1073597b8023dc4ecd58b40303ebf392171c02d462`
- [DeepInfer `deepinfer/model_executor/models/v4_modules/mlp.py`](https://github.com/deepseek-ai/DeepInfer/blob/HEAD/deepinfer/model_executor/models/v4_modules/mlp.py) · SHA-256 `2541bcc83b178a9e2f18b387b301d60111d6d603e18e2d31df38196b03d290dd`
