---
schema: mindie-graded-unit/1
revision: 1
id: unit-deepgemm-ascend-cube-vector-and-ubmem-modeling-workflow
tier: L3
category: workflow
domain_path: fusion/deepgemm-ascend
evidence_strength: software_contract
title: DeepGEMM Ascend Cube–Vector and UBMEM modeling workflow
conditions:
  op_family:
  - matmul
  - grouped_gemm
  - sparse_mqa
  soc:
  - Ascend950
  dtype:
  - bfloat16
  - fp8_e4m3fn
  - fp4_e2m1
inherits_from:
- unit-deepgemm-ascend-resident-gemm-and-fp4-supply-sop
- unit-deepgemm-ascend-sparse-mqa-snapshot-sop
provenance:
  source_type: source_audit
  source_locator: https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/HEAD/deep_gemm/tilelang_ops/hc_prenorm.py
  source_digest: sha256:c2f24f1761754f845ba8761a0ac48f7f704994dfe3c2a26a02a9016a983a96b9
  source_version: 0.1.6
triggers:
  error_signatures:
  - Cube and peer replay omit a refill or retirement edge
  keywords:
  - DeepGEMM-Ascend
  - MegaMoE
  - UBMEM
  - Fixpipe
---

# DeepGEMM Ascend Cube–Vector and UBMEM modeling workflow

1. Freeze the provider version, CANN build, target, concrete symbol, typed ports and tiling. Resolve matrix or sparse-indexer parameters from actual group ends, page spans and scale strides. Materialized scale transforms and score selection have their own occurrences. Replay the owner list and phases in `LeafExecutionProgram` with `TileWaveSpec`, live `BufferAllocation`, fill/drain, and fragment release edges. For equal tile costs, `Q/(C*ceil(Q/C))` is occupancy. For ragged groups, use the actual busiest owner.
2. Bind P01/P05 to addressed MTE2 and admitted HBM, P02 to separate operand and scale feeds, P06 to issued precision, and P03/P04 to exact source/destination drains and UB→L1/GM. P07–P11 cover emitted decoder, casts, reductions and any real metadata SIMT. P12–P14 place flags, paired events and mutexes at actual ownership transitions. P15 is per physical launch. Bind P16/P17/P20 to evidenced stream, AICPU and host movement, respectively. For an HC split-K producer, write `4*S*M*(N+1)` B of FP32 projection and square-sum partials. Its consumer reads those bytes and an ordered fold costs `(S-1)*M*(N+1)` additions.
3. For MegaMoE schedule `256×256×256` panels with three A/B L1 slots, four scale slots per operand, two L0 operand slots and two epilogue credits. Trace count publication → pull → gate/up → weighted SwiGLU/requant → down → push → progress → reduction → retirement. A route contributes `6*H*I` useful contraction FLOPs. At `H=7168` each remote route pulls 7,392 B and pushes 14,336 B before metadata. Count 8 B route records, 4 B count publications and 8 B ready prefixes as issued. Run P19 over evidenced UBMEM edges and P18 for an actual collective comparator. P19's 56 GB/s bound only applies to the specified `a5_ub_shmem_mte` route.
4. Match stock `aclnnGroupedMatmulV4` and `aclnnQuantMatmulV5` by resolved ABI, group lengths, scale granularity, strides, accumulation, padding and final output. Include descriptor conversion and any temporary `c` accumulation casts/copies actually called. Attribute bubbles to refill, MTE1 scales, Fixpipe, AIV store release or peer arrival/drain. For Law 1 take the maximum certified resource, mandatory-path and launch cut using the same memory and peer events as the schedule.

For an MX8 ledger test, set `M=128,N=8192,K=256`, panel `128×256×256`, MMAD `128×256×128` and 32 owners. Four operand slots and two one-panel scale slots reserve 399,360 B L1 per owner. L0A/B reserve 32/64 KiB and one FP32 accumulator takes 128 KiB. Unique scale planes contain 66,560 B, while owner L1 requests total 98,304 B as A scales recur. One wave issues 536,870,912 useful FLOPs and drains 4,194,304 B from L0C to 2,097,152 B BF16 output. Its Cube-only floor is 0.621 µs at 865.0752 TFLOP/s.

**[ARCH-ESCALATION]** A uniform 64-chunk peer contract cannot express the heterogeneous UBMEM route/control events and retirement. Keep the exact structural ledger and applicable certified bounds until an approved typed binder exists.

## Source references

- [DeepGEMM-Ascend `deep_gemm/tilelang_ops/hc_prenorm.py`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/HEAD/deep_gemm/tilelang_ops/hc_prenorm.py) · SHA-256 `c2f24f1761754f845ba8761a0ac48f7f704994dfe3c2a26a02a9016a983a96b9`
- [DeepGEMM-Ascend `deep_gemm/include/deep_gemm/mega_moe.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/HEAD/deep_gemm/include/deep_gemm/mega_moe.hpp) · SHA-256 `839a5c5cc3a9947e7ab6eadcb53723dbb310218e1eb4efd1eb9d1f63b29c5429`
- [DeepGEMM-Ascend `deep_gemm/include/deep_gemm/layout/mega_moe.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/HEAD/deep_gemm/include/deep_gemm/layout/mega_moe.hpp) · SHA-256 `e82d3d71272ca7b86fc076c4c85ff5e1416342cd92a743a80cd887f3c04e44f3`
- [DeepGEMM-Ascend `csrc/apis/aclnn.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/HEAD/csrc/apis/aclnn.hpp) · SHA-256 `4997079cef82cff6995df69bffed32c7bc04159443146a71aeaa2668d0df08dc`
