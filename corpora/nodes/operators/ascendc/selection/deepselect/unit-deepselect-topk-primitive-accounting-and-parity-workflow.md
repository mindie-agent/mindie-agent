---
schema: mindie-graded-unit/1
revision: 1
id: unit-deepselect-topk-primitive-accounting-and-parity-workflow
tier: L3
category: workflow
domain_path: ascendc/selection/deepselect
evidence_strength: software_contract
title: DeepSelect TopK primitive accounting and parity workflow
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
- unit-deepselect-streaming-radix-topk-implementation-sop
provenance:
  source_type: source_audit
  source_locator: https://github.com/deepseek-ai/DeepSelect/blob/HEAD/csrc/ascend_kernels/fp32/config.h
  source_digest: sha256:3d14915b8f8581d8f0d02c2ffa8a4f76a7dda0702580a7fbdb57f0f387732a4d
  source_version: 1.1.0
triggers:
  error_signatures:
  - TopK ties or whole-row NaN recovery disagree with the oracle
  keywords:
  - DeepSelect
  - masked hist256
  - NaN
  - TopkV2
---

# DeepSelect TopK primitive accounting and parity workflow

Run the oracle through the actual `end`, pair ordering, offsets, optional value and NaN policies. For ties without an externally prescribed order, verify every strict winner is present once and the remaining slots come from the cutoff tie set. For requested index order, test monotonic indices and corresponding values. For value-descending, check order and payload pairing. Exercise `N=0,k,k+1`, ragged pages, each AOT tier boundary, valid offsets/sign extension, both NaN policies and sentinel overwrite at every index position.

Build one AIV row program per row with load→consumer, threshold sequence and `vector[j-3]→load[j]` reuse edges. P01/P05 price addressed pages, seeds/controls and actual admitted HBM. P07 covers compare/predicate/compaction, P09 reductions/casts, P10 hist/sort, P12 full/free edges, P04 output and P15 dispatch. Each histogram call issues two cumulative-bin instructions per `ceil(m/256)` rounds for the input count `m`. Cost the lower-digit rebuild scans and exact survivor counts. The P10 `masked_hist256` capacity is a ceiling with no sealed P50. Use a matching measured service mode before claiming elapsed time. A `sort32_mrgsort4` calibration cannot stand in for a histogram or every library sort implementation.

For FP32 `R=6,N=129280,k=512`, value-descending with INT64 indices, expect 64 page copies and 16 streaming blocks per row, 3,102,720 logical score B, 48 seed B, 36,864 output B, and 210,272 B planned UB/AIV. `3,102,720/4 TB/s` gives a 0.776 µs cold score-read floor before ancillary bytes, owner and launch cuts. For a BF16 index-only caller, output is `4*k` B/row versus `10*k` B/row on the values-plus-INT64 `aclnnTopkV2` contract. Include any producer score materialization and consumer index conversion in the graph comparison.

Use the same admitted directional bytes in the scheduler and Law 1. Compare its owner, bus, launch and mandatory-path cuts with the actual duration. Where the histogram trace or service is missing, publish explicit bounds on `0<=a_j<=n_j` or a structural ledger. Avoid inferring survivors from an independently uniform shuffle because the source seed depends on the input.

## Source references

- [DeepSelect `csrc/ascend_kernels/fp32/config.h`](https://github.com/deepseek-ai/DeepSelect/blob/HEAD/csrc/ascend_kernels/fp32/config.h) · SHA-256 `3d14915b8f8581d8f0d02c2ffa8a4f76a7dda0702580a7fbdb57f0f387732a4d`
- [DeepSelect `csrc/ascend_kernels/fp32/kernel_body.h`](https://github.com/deepseek-ai/DeepSelect/blob/HEAD/csrc/ascend_kernels/fp32/kernel_body.h) · SHA-256 `24c391086848913cd734237767c8a425b7885269ace67b0e4f1c5c08a530af0e`
