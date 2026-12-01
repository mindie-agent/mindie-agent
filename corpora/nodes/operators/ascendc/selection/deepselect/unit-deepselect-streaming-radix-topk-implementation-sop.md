---
schema: mindie-graded-unit/1
revision: 1
id: unit-deepselect-streaming-radix-topk-implementation-sop
tier: L2
category: sop
domain_path: ascendc/selection/deepselect
evidence_strength: software_contract
title: DeepSelect streaming radix TopK implementation SOP
conditions:
  op_family:
  - topk
  - sparse_indexer
  soc:
  - Ascend950
  dtype:
  - bfloat16
  - float32
  - int32
  - int64
inherits_from:
- unit-deepselect-ascend-topk-abi-and-ub-axioms
provenance:
  source_type: source_audit
  source_locator: https://github.com/deepseek-ai/DeepSelect/blob/HEAD/csrc/ascend_kernels/bf16/kernel_body.h
  source_digest: sha256:cccf8b68b9ed152f4f6441e81f265ee7f3f0de4d840cfa75fd28142b201803e0
  source_version: 1.1.0
triggers:
  error_signatures:
  - Candidate backlog overruns UB before the next rebuild
  keywords:
  - DeepSelect
  - radix
  - pivot
  - page map
---

# DeepSelect streaming radix TopK implementation SOP

For `N<=k`, read the valid prefix once, perform NaN detection, and fill the suffix. Enter radix selection at `N>k`, using the compiled short/long variant selected by the BF16 length guard. Form 2,048-element pages and replay the input-seeded shuffle. Take `W'=min(W,ceil(N/2048))` warmup pages. When there are more pages than `W`, split the last partial page at a 128-element boundary and route its unaligned tail through warmup. Fit three 32 KiB input slots with independent MTE2 full/free events and publish the scalar page map before Vector uses it.

Warmup determines the first radix pivot. Let `g=16` BF16 or `8` FP32, `c_0=align_up(k,g)` and `a_j` be the appended count satisfying `!(x<=pivot)` in streaming block `j`, including the NaN detection path. Recompute `u_j=align_up(c_(j-1)+a_j,g)`. When `u_j>K+F` or the last block finishes, rebuild and reset capacity usage to `align_up(k,g)`. Otherwise carry `u_j`. The candidate layout fits `K+F+B+256`, including tail safety lanes. Maintain the first-byte cumulative histogram, clamp counts at `k+1`, and charge subsequent byte refinements on the resident candidates (one BF16 or three FP32 lower digits). Select all above-pivot items plus the required equals in source scan order. A full-row sort per block loses the bounded-window property.

BF16 carries split halfword virtual positions and reconstructs final indices from the page map. FP32 carries UINT32 page-mapped indices while filtering. After the last ring reader, reuse the drained 98,304 B staging area for `512+23*K` B index-sort scratch or `20*K` B FP32 value-sort scratch, with widening borrowing dead sort space. Apply index offset only on valid slots and restore fill after any short value sort. For NaN recovery, drain earlier stores before writing the entire index sentinel row. Exercise empty, short, exact full, tail and equal-pivot inputs before profiling.

## Source references

- [DeepSelect `csrc/ascend_kernels/bf16/kernel_body.h`](https://github.com/deepseek-ai/DeepSelect/blob/HEAD/csrc/ascend_kernels/bf16/kernel_body.h) · SHA-256 `cccf8b68b9ed152f4f6441e81f265ee7f3f0de4d840cfa75fd28142b201803e0`
- [DeepSelect `csrc/ascend_kernels/fp32/kernel_body.h`](https://github.com/deepseek-ai/DeepSelect/blob/HEAD/csrc/ascend_kernels/fp32/kernel_body.h) · SHA-256 `24c391086848913cd734237767c8a425b7885269ace67b0e4f1c5c08a530af0e`
