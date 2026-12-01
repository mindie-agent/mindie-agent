---
schema: mindie-graded-unit/1
revision: 1
id: unit-deepinfer-ascend-a5-kernel-abi-and-layout-axioms
tier: L1
category: axiom
domain_path: model-recipes/deepseek-v4-guides
evidence_strength: software_contract
title: DeepInfer Ascend A5 kernel ABI and layout invariants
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
- unit-deepgemm-ascend-mx-scale-and-tile-axioms
- unit-deepseek-flashmla-ascend-abi-and-kv-record-contract
- unit-deepep-ascend-registered-memory-and-route-conservation-axioms
- unit-deepselect-ascend-topk-abi-and-ub-axioms
- unit-tilekernels-ascend-aiv-bytes-and-ownership-axioms
- unit-deepjit-ascend-cache-key-and-launch-abi-contract
provenance:
  source_type: source_audit
  source_locator: https://github.com/deepseek-ai/DeepInfer/blob/HEAD/.gitmodules
  source_digest: sha256:abaec302b842bd11753e114cc02af43925c7216f9673983090b879e46b9fc157
  source_version: 0.1.0
triggers:
  error_signatures:
  - NPU domain predicate admits an unverified peer topology
  keywords:
  - DeepInfer
  - DeepInfer
  - V4
  - KV layout
  - MegaMoE
---

# DeepInfer Ascend A5 kernel ABI and layout invariants

The audited Ascend integration has 42 public TileLang `_tl` factories and 43 device entry bodies. The six sibling dependencies are DeepGEMM-Ascend, DeepEP-Ascend, FlashMLA, DeepSelect, DeepJIT and TileKernels. Treat each sibling package or JIT header snapshot and the generated specialization as independent pins. The export's empty dependency directories do not establish the versions installed on a target. The DeepInfer Ascend README names CANN 9.2.0. Sibling build requirements can select a different bundle.

| Boundary | Layout and ownership contract |
| --- | --- |
| Main KV commit → FlashMLA | BF16 has 1,024 B/row at `D=512`. MXFP8 is 512 value bytes plus 16 UE8M0, with 528 B GM stride and 544 B UB pitch. FP4 has 256 E2M1 value bytes plus 32 E4M3 scale bytes, for 288 B/row. This FP4 format differs from the native MXFP4 GEMM scale contract. |
| Index cache → MQA scorer → selector | The index cache uses split value and scale regions within a page. Preserve their separate offsets and strides. Scorer emits logits with actual lengths. BF16 DeepSelect consumes INT32 index mode and may emit index-only. Decode remaps the resulting indices once to the attention page-slot namespace. |
| Expert route → GEMM | DeepEP standalone dispatch produces EP-aligned expert rows and a handle. DeepGEMM grouped consumes exact valid ends and matching payload/scale layout. Combine uses the inverse slot mapping and actual completion order. |
| MegaMoE | The `fp8xfp4` fused NPU branch uses symmetric storage and may include shared expert weights. `PG.is_within_nvl_domain()` returns `True` unconditionally on NPU in the reviewed snapshot. Verify actual registration and peer topology. The single fused occurrence owns its dispatch, GEMMs, intermediate ring and combine. |

Record each leaf's final output and side outputs, pointers, byte strides, dtype, valid extent, ownership, and launch stream. Keep A5 provider admission separate from semantic comparison against stock CANN A3. A shape match alone cannot establish a record layout, quantization or peer contract.

## Source references

- [DeepInfer `.gitmodules`](https://github.com/deepseek-ai/DeepInfer/blob/HEAD/.gitmodules) · SHA-256 `abaec302b842bd11753e114cc02af43925c7216f9673983090b879e46b9fc157`
- [DeepInfer `deepinfer/model_executor/parallel_utils/parallel_state.py`](https://github.com/deepseek-ai/DeepInfer/blob/HEAD/deepinfer/model_executor/parallel_utils/parallel_state.py) · SHA-256 `3565b2449abff4df0df2f979061a73364886c93602218b43c2f86c70f2629801`
- [DeepInfer `deepinfer/model_executor/models/v4_modules/mlp.py`](https://github.com/deepseek-ai/DeepInfer/blob/HEAD/deepinfer/model_executor/models/v4_modules/mlp.py) · SHA-256 `2541bcc83b178a9e2f18b387b301d60111d6d603e18e2d31df38196b03d290dd`
- [DeepInfer `deepinfer/model_executor/models/v4_modules/index_attn.py`](https://github.com/deepseek-ai/DeepInfer/blob/HEAD/deepinfer/model_executor/models/v4_modules/index_attn.py) · SHA-256 `e269196c3c8d2db7041f7f1073597b8023dc4ecd58b40303ebf392171c02d462`
