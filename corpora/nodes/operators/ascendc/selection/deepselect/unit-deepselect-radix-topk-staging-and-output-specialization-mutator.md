---
schema: mindie-graded-unit/1
revision: 1
id: unit-deepselect-radix-topk-staging-and-output-specialization-mutator
tier: L4
category: mutator
domain_path: ascendc/selection/deepselect
evidence_strength: hypothesis
title: DeepSelect radix staging and output specialization mutator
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
- unit-deepselect-topk-primitive-accounting-and-parity-workflow
provenance:
  source_type: ablation_design
  source_locator: https://github.com/deepseek-ai/DeepSelect/blob/HEAD/csrc/ascend_kernels/bf16/kernel_body.h
  source_digest: sha256:cccf8b68b9ed152f4f6441e81f265ee7f3f0de4d840cfa75fd28142b201803e0
  source_version: 1.1.0
  experiment_status: not_run_source_only
triggers:
  error_signatures:
  - A smaller staging ring cannot hold the final sort scratch
  keywords:
  - DeepSelect
  - radix slot depth
  - index only
  - sort alias
---

# DeepSelect radix staging and output specialization mutator

Use a frozen score matrix and identical `end`/offset controls per paired run. Stratify by short rows, long ragged pages, clustered ties, monotonic scores and NaN recovery. Capture shuffled page order, per-block survivors and live slot deaths. Run three single-factor campaigns.

1. Compare two and three 32 KiB input slots. Moving from three to two frees 32,768 B before overhead. Preserve event credit ordering, and prove the remaining 65,536 B can cover final sort and widening or charge a separate backing region. FP32 value sort at `K=4096` needs `20*K=81,920` B. Deleting a slot without revisiting the alias is illegal. Falsify the gain if the paired P50 shows added input starvation or no net benefit.
2. Within one dtype and output contract, compare early physical positions against deferred page-map reconstruction. Measure candidate stores, mapping loads, widening and final gathers. Reject stale page-map reads, changed tie sets, or a live UB overflow. Changing BF16 to FP32 also changes vector width and digit count and confounds the result.
3. For consumers needing only indices, compare elimination of the FP32 descending-value/INT64 path's `12*k` B output with INT32 index-only `4*k` B. Compare canonicalized valid index sets where ordering is irrelevant and charge any downstream order restoration or conversion. Keep the value path when the consumer uses values. Verify all ABI fills and NaN recovery before timing.

Use the streamed score/aliased final-sort boundary from FlashMLA coding idiom 7. Require byte and tie-set conservation, launch/UB legality and Law 1 for each matched scope. Record paired P50/P95 and separate structural savings from measured timing. This mutation design is source-only.

## Source references

- [DeepSelect `csrc/ascend_kernels/bf16/kernel_body.h`](https://github.com/deepseek-ai/DeepSelect/blob/HEAD/csrc/ascend_kernels/bf16/kernel_body.h) · SHA-256 `cccf8b68b9ed152f4f6441e81f265ee7f3f0de4d840cfa75fd28142b201803e0`
- [DeepSelect `csrc/ascend_kernels/fp32/config.h`](https://github.com/deepseek-ai/DeepSelect/blob/HEAD/csrc/ascend_kernels/fp32/config.h) · SHA-256 `3d14915b8f8581d8f0d02c2ffa8a4f76a7dda0702580a7fbdb57f0f387732a4d`
- [DeepSelect `csrc/ascend_kernels/fp32/kernel_body.h`](https://github.com/deepseek-ai/DeepSelect/blob/HEAD/csrc/ascend_kernels/fp32/kernel_body.h) · SHA-256 `24c391086848913cd734237767c8a425b7885269ace67b0e4f1c5c08a530af0e`
