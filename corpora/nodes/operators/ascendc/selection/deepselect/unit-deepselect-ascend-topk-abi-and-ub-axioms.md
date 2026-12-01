---
schema: mindie-graded-unit/1
revision: 1
id: unit-deepselect-ascend-topk-abi-and-ub-axioms
tier: L1
category: axiom
domain_path: ascendc/selection/deepselect
evidence_strength: software_contract
title: DeepSelect Ascend TopK ABI and UB invariants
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
- unit-ascend-a5-950-ub-l1-cube-vector-architecture-axioms
- unit-ascend-operator-roofline-and-four-view-measurement
provenance:
  source_type: source_audit
  source_locator: https://github.com/deepseek-ai/DeepSelect/blob/HEAD/csrc/ascend_kernels/bf16/kernel.asc
  source_digest: sha256:3ac3fd9303c2e8d8f0defb975496463354aaaaf1a4ad3cf6ea329f4102b288f2
  source_version: 1.1.0
triggers:
  error_signatures:
  - BF16 TopK receives the default INT64 index type
  keywords:
  - DeepSelect
  - DeepSelect
  - TopK
  - INT32
  - regbase
---

# DeepSelect Ascend TopK ABI and UB invariants

Use rank-2 ND scores, contiguous last axis, 32 B input and output row-stride alignment, `1<=k<=4096`, and `V<2^21`. Optional contiguous `int32` `end` and `output_idx_offset` vectors define a valid prefix `0<=N<=V` and offset valid indices only. The `k-min(N,k)` suffix uses caller fill. Keep `begin` and `hint` absent. For BF16 request INT32 explicitly because the Python default INT64 is rejected. FP32 can widen final indices with sign extension from the internal INT32 result. Value-descending mode requires values. The abort NaN policy traps. Recovery rewrites the whole index row to `0x3F3F3F3F`.

The smallest `K` in `{512,1024,4096}` covering requested `k` selects the compiled tier. There are 24 AOT launch specializations, six BF16 (`K × unsorted/index ascending`) and 18 FP32 (`K × unsorted/index ascending/value descending × INT32/INT64`). BF16 short and long variants have different candidate budgets. One SIMD AIV owns a row. Cube, L1, L0A/B/C, Fixpipe and peer work are zero.

For streaming block size `B`, filtered backlog `F`, warmup pages `W`, and `C=K+B+F+256`, the planned UB is:

- BF16 `98,304+max(131,072,6*C+1,344+2*K+2*align_up(1024-W+8,16))` B. `B=16384`, `W=2/3/4` and short/long `F=4096/1536, 3072/2560, 2560/3072` for increasing `K`. The short/long boundary lengths are 32,832, 36,800 and 10,432 by tier.
- FP32 `98,304+8*C+1,344+4*K+4*align_up(1024-W+4,8)` B. `B=8192`, `W=2/3/4`, `F=4096/4096/3072`.

The smallest plan is 210,272 B (FP32 `K=512`). The largest is 252,768 B (BF16 long `K=4096`), leaving 1,184 B below the 253,952 B launch reservation. Input staging aliases final-sort scratch after drain. A3's 196,608 B UB and missing applicable masked histogram preclude using this provider there.

## Source references

- [DeepSelect `csrc/ascend_kernels/bf16/kernel.asc`](https://github.com/deepseek-ai/DeepSelect/blob/HEAD/csrc/ascend_kernels/bf16/kernel.asc) · SHA-256 `3ac3fd9303c2e8d8f0defb975496463354aaaaf1a4ad3cf6ea329f4102b288f2`
- [DeepSelect `csrc/ascend_kernels/fp32/kernel.asc`](https://github.com/deepseek-ai/DeepSelect/blob/HEAD/csrc/ascend_kernels/fp32/kernel.asc) · SHA-256 `1d43349146ffe735475f164e1ff0a57b3c400c0d55eb384223bf662dc56531e0`
- [DeepSelect `csrc/ascend_kernels/bf16/config.h`](https://github.com/deepseek-ai/DeepSelect/blob/HEAD/csrc/ascend_kernels/bf16/config.h) · SHA-256 `236ff868da7514d3c64443642c53caa7d314cf29b71f1486921cde27ae8ab8b2`
- [DeepSelect `csrc/ascend_kernels/fp32/config.h`](https://github.com/deepseek-ai/DeepSelect/blob/HEAD/csrc/ascend_kernels/fp32/config.h) · SHA-256 `3d14915b8f8581d8f0d02c2ffa8a4f76a7dda0702580a7fbdb57f0f387732a4d`
