---
schema: mindie-graded-unit/1
revision: 1
id: unit-deepseek-flashmla-paired-gather-and-fused-epilogue-sop
tier: L2
category: sop
domain_path: attention/flashmla-ascend
evidence_strength: software_contract
title: FlashMLA paired gather and fused epilogue SOP
conditions:
  op_family:
  - attention
  - sparse_attention
  - paged_mla
  soc:
  - Ascend950
  dtype:
  - bfloat16
  - fp8_e4m3fn
  - fp4_e2m1
inherits_from:
- unit-deepseek-flashmla-ascend-abi-and-kv-record-contract
provenance:
  source_type: source_audit
  source_locator: https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/ascend_kernels/prefill/sparse/config.h
  source_digest: sha256:3bf9a449a665021838f278831b226c1311005ece6e6ca56e91479d4aa33361a3
  source_revision: bfba1fdfafc28fd9eb9b8e91319033976339940c
triggers:
  error_signatures:
  - O release is blocked by a younger rotated Q wait
  keywords:
  - FlashMLA
  - paired gather
  - online softmax
  - ND to NZ
---

# FlashMLA paired gather and fused epilogue SOP

1. Pair adjacent selection positions into one physical copy descriptor, with lower physical address, stride and two validity bits. Each AIV has 16 descriptor positions per tile. For valid counts `v_p` of 0, 1 or 2, request `B_req=2*R_b*sum(1[v_p>0])` B. A singleton duplicates its valid row for the copy and masks the other score. With all keys valid, the owner uses 32 descriptors in place of 64 single-row commands. Logical sort order gives no guarantee about physical adjacency.
2. Load payload and scales as one record. Keep FP8 and FP4 raw slots distinct and expand inline during ND→NZ. FP4 saves 240 nominal GM B per selected secondary row relative to FP8. A stale reinterpretation of FP4 as FP8 can inject NaNs. Respect the 528 B GM / 544 B UB split for FP8.
3. Give the converted NZ buffer one extra BF16 row, costing 1,024 B/AIV. Publish 32,768 B from each AIV to one shared 65,536 B L1 tile. Feed both QK and transposed V from that tile. Avoid a strided GM→L1 scatter or a second independent V gather.
4. Size rings by release edge. Use two raw UB prefill slots and three decode slots. Dropping one BF16 raw slot frees 32,768 B/AIV. L1 has two Q, four KV and one P slot, 392 KiB used within 512 KiB. Four slots fill each 64 KiB L0 operand pool, and L0C uses 144 KiB. Use distinct paired events, and retire older O fragments before waiting for younger rotated Q. With sink, plain/fused BF16 use 213,696/242,880 B UB, FP8 decode 201,408/230,592 B, and FP4 mixed decode 230,080/259,264 B. The last specialization requires proof of the `--cce-disable-vf-stack-reserved-ubuf` build and its 262,144 B cap. The 253,952 B default is 5,312 B short.
5. Keep PV O in L0C while `max_h a_h*(m_h-u_h)<=6` on both AIVs. Here `m,u` are true and working maxima and `a` includes the optional RMS multiplier. OR the two predicates through SSBuffer. For `n` tiles and `r` triggered later tiles, the Fixpipe destination payload is `16,384*n+131,072*(1+r)` B. Avoiding seven intermediate flushes saves 917,504 B for an eight-tile job. Preserve the basis change `exp(a_h*(u_old-u_new))` and final flush.
6. Wait for rotated Q only at the fourth QK K fragment. Emit O and packed scales through the fragment pipeline. A materialized BF16 O store/reload costs 2,048 B/head, and fused scale scratch adds 32 B/head store/reload. The net logical saving across that boundary is 2,016 B/head. Fence scale publication before transposing to the final strided view.
7. Stream selection in bounded score pages if selection is materialized upstream. A three-slot 32 KiB input ring contributes 98,304 B of scratch after its last consumer. FP32 DeepSelect `K=512` fits in 210,272 B planned UB. Charge rebuilds from actual survivor counts and overlay final sort only after drain.
8. Emit the index representation the consuming ABI needs. DeepInfer's BF16 index-only selector writes 4 B/slot. Decode remap reads and writes 4 B/slot plus valid page-table accesses. Run that mapping once before head fan-out and reuse scorer metadata only for the caller's valid generation.

## Source references

- [FlashMLA `csrc/ascend_kernels/prefill/sparse/config.h`](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/ascend_kernels/prefill/sparse/config.h) · SHA-256 `3bf9a449a665021838f278831b226c1311005ece6e6ca56e91479d4aa33361a3`
- [FlashMLA `csrc/ascend_kernels/prefill/sparse/kernel_body.h`](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/ascend_kernels/prefill/sparse/kernel_body.h) · SHA-256 `ed9eba714e12b2e7f5f1bdeef12f7eff432e257d8c1e48ce10c14d96066c79e8`
- [FlashMLA `docs/20260930-ascend-prefill-deep-dive.md`](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/docs/20260930-ascend-prefill-deep-dive.md) · SHA-256 `f5d08304b62f71b646b851c1251f44ffeca44c7b072140ef6bfae88d64eeba8e`
- [DeepSelect `csrc/ascend_kernels/fp32/config.h`](https://github.com/deepseek-ai/DeepSelect/blob/HEAD/csrc/ascend_kernels/fp32/config.h) · SHA-256 `3d14915b8f8581d8f0d02c2ffa8a4f76a7dda0702580a7fbdb57f0f387732a4d`
- [DeepInfer `deepinfer/model_executor/layers/tilelang_ops/asc/flash_mla_utils.py`](https://github.com/deepseek-ai/DeepInfer/blob/HEAD/deepinfer/model_executor/layers/tilelang_ops/asc/flash_mla_utils.py) · SHA-256 `2c6f6b2151790f68f60eb1937020e6aac495ed555c714feee4a0cb4668836e41`
- [DeepInfer `deepinfer/model_executor/models/v4_modules/index_attn.py`](https://github.com/deepseek-ai/DeepInfer/blob/HEAD/deepinfer/model_executor/models/v4_modules/index_attn.py) · SHA-256 `e269196c3c8d2db7041f7f1073597b8023dc4ecd58b40303ebf392171c02d462`
