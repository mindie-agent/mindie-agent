---
schema: mindie-graded-unit/1
revision: 1
id: unit-deepgemm-ascend-sparse-mqa-snapshot-sop
tier: L2
category: sop
domain_path: attention/deepgemm-mqa
evidence_strength: software_contract
title: DeepGEMM Ascend sparse MQA snapshot SOP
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
- unit-deepgemm-ascend-mx-scale-and-tile-axioms
provenance:
  source_type: source_audit
  source_locator: https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/HEAD/deep_gemm/include/deep_gemm/layout/sparse_mqa_logits.hpp
  source_digest: sha256:fa4f8f23250395a33e66bf0f55f49af6be45461787cc2fc930c11824365ce5f5
  source_version: 0.1.6
triggers:
  error_signatures:
  - Paged sparse MQA reads a stale compact snapshot
  keywords:
  - DeepGEMM-Ascend
  - sparse MQA
  - FIRST
  - REUSE
---

# DeepGEMM Ascend sparse MQA snapshot SOP

## Build the score task and snapshot

For selected key `j` compute `sum_h w[q,h]*max(0,dot(Q[q,h],K[j]))`. This path emits scores for a downstream selector. Use `D=128`, 4–32 heads in multiples of four, selected blocks of 8 or 16 and source groups of four queries, with two queries per MMAD. Keep the per-query membership mask when taking the group union of ordered selected blocks. Honor the caller's sort, uniqueness and request grouping contract. Resolve each selected physical page span from the page table, block size and valid sequence bounds. Enforce the paged output-token limit of 16,384, and retain 512 B-aligned logit row strides.

FIRST builds the compact KV payload and scales from the selected pages and emits scores. REUSE consumes that compact data and emits scores again. Key the snapshot by page/sequence generation, block union, order, dtype and scale geometry. A physical page rewrite or changed membership invalidates it. For `U` actual compact rows, MX8 publishes `U*(128+4)` B and MX4 `U*(64+4)` B before the separate 512 B-aligned reservation. Account for the FIRST writes and REUSE reads even when P05 admits a warm hit. Skipping the caller's metadata launch or treating reserved unused rows as valid keys skews both ledgers.

## Execute the Cube–Vector handoff

Use 512-row KV splits and a 216 KiB UB budget on the contiguous sparse path. For paged sparse, use 256/512-row splits for MX8/MX4, six L1 KV stages and one/two score slots for FIRST/REUSE. With `v` issued score cells, Fixpipe reads `4*v` B from FP32 L0C and delivers `2*v` B BF16 to UB. AIV applies ReLU, widens and weights the per-head score, reduces and masks invalid cells before storing logits. Release each score slot after the Vector consumer. Report `2*D*H*sum(L_q)` useful Cube FLOPs for valid per-query lengths `L_q`, and count padded issued rectangles separately.

Compare FIRST and REUSE against the same logits and a BF16-handoff reference, including empty selections, shared blocks, boundary spans, and page invalidation. Include selector traffic only at the separate materialized-score boundary. Confirm that snapshot reads replace page gathers on a verified replay and that the complete consumer still runs.

## Source references

- [DeepGEMM-Ascend `deep_gemm/include/deep_gemm/layout/sparse_mqa_logits.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/HEAD/deep_gemm/include/deep_gemm/layout/sparse_mqa_logits.hpp) · SHA-256 `fa4f8f23250395a33e66bf0f55f49af6be45461787cc2fc930c11824365ce5f5`
- [DeepGEMM-Ascend `deep_gemm/include/deep_gemm/paged_sparse_mqa_logits.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/HEAD/deep_gemm/include/deep_gemm/paged_sparse_mqa_logits.hpp) · SHA-256 `fabb2f98bbc697b11d73c2c7b1c4de6229d7e51dee2beb90accbb2d72b589ac2`
- [DeepGEMM-Ascend `csrc/jit_kernels/paged_sparse_mqa_logits.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/HEAD/csrc/jit_kernels/paged_sparse_mqa_logits.hpp) · SHA-256 `1492daa04843690d7061e698ec0a9803743b1aaa5de08897d8c2c5cd54c60c25`
