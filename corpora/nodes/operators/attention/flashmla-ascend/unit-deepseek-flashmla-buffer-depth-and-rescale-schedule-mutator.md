---
schema: mindie-graded-unit/1
revision: 1
id: unit-deepseek-flashmla-buffer-depth-and-rescale-schedule-mutator
tier: L4
category: mutator
domain_path: attention/flashmla-ascend
evidence_strength: hypothesis
title: FlashMLA buffer-depth and rescale schedule mutator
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
- unit-deepseek-flashmla-primitive-ledger-and-law-one-verification-workflow
provenance:
  source_type: ablation_design
  source_locator: https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/ascend_kernels/prefill/sparse/config.h
  source_digest: sha256:3bf9a449a665021838f278831b226c1311005ece6e6ca56e91479d4aa33361a3
  source_revision: bfba1fdfafc28fd9eb9b8e91319033976339940c
  experiment_status: not_run_source_only
triggers:
  error_signatures:
  - Changing raw slot depth or rescale threshold breaks LSE or output parity
  keywords:
  - FlashMLA
  - rescale threshold
  - KV ring
  - FP4
---

# FlashMLA buffer-depth and rescale schedule mutator

Compare two versus three raw KV slots per AIV within each prefill or decode specialization. For BF16 prefill, a slot costs 32 KiB/AIV. Derive decode slot bytes from the actual bank pitches and allocated arrays. Hold the L1 Q/KV/P depths and query assignment fixed. Record producer-blocked and consumer-starved intervals, full/free events and drain. The extra slot is useful only if the exposed gather wait shrinks with the same output contract. Falsify the gain when the paired drained P50 is flat or slower. Reject any variant exceeding the binary's effective UB cap, including the 259,264 B mixed FP4 fused guard.

With depth fixed, bracket the source threshold of six with scaled-delta thresholds four and eight. Record both AIV predicates and the OR at each tile, the final flush, and P03 source and destination bytes. For `n` tiles, allow `0<=r<n` extra flushes and check the exact destination byte ledger against the trigger trace. At `n=8`, the possible total is 262,144 to 1,179,648 B. A decrease in flushes must preserve the basis updates and probability-cast error budget. Check O and LSE against the FP32 oracle and the pinned source comparator with tolerances frozen before timing. Include one-AIV-only triggers, logits near the pivot threshold, all-masked rows, sinks, and each output format.

For every arm, replay query transitions and tail slots with O release before Q wait. Any unretired credit, non-finite valid output, LSE or output mismatch, or Law 1 breach rejects the arm. Report the reallocation, rescale trace and paired P50/P95 at the same launch and completion boundary. These are source-only hypotheses.

## Source references

- [FlashMLA `csrc/ascend_kernels/prefill/sparse/config.h`](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/ascend_kernels/prefill/sparse/config.h) · SHA-256 `3bf9a449a665021838f278831b226c1311005ece6e6ca56e91479d4aa33361a3`
- [FlashMLA `csrc/ascend_kernels/prefill/sparse/kernel_body.h`](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/ascend_kernels/prefill/sparse/kernel_body.h) · SHA-256 `ed9eba714e12b2e7f5f1bdeef12f7eff432e257d8c1e48ce10c14d96066c79e8`
