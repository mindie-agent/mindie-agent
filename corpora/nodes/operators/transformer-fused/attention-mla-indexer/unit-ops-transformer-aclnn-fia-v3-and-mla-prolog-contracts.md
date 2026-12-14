---
category: sop
conditions:
  cann_versions:
  - '>=8.5.0'
  hardware:
  - Ascend 910B (Atlas A2)
  - Ascend 910C (Atlas A3)
  - Ascend 950PR/DT
  workloads:
  - aclnnFusedInferAttentionScoreV3 and aclnnMlaPrologV2WeightNz/aclnnMlaPrologV3WeightNz in cann/ops-transformer
domain_path: operators/transformer-fused/attention-mla-indexer
evidence_strength: software_contract
id: unit-ops-transformer-aclnn-fia-v3-and-mla-prolog-contracts
inherits_from:
- unit-ascend-910b-a3-memory-alignment-and-tiling-axioms
- unit-ascend-platform-alignment-pipeline-and-execution-constraints-axioms
provenance:
  evidence_refs:
  - https://gitcode.com/cann/ops-transformer/blob/4891cf6a210bf08a4a9bb26f7c1e2277ed43c860/attention/fused_infer_attention_score/docs/aclnnFusedInferAttentionScoreV3.md
  - https://gitcode.com/cann/ops-transformer/blob/4891cf6a210bf08a4a9bb26f7c1e2277ed43c860/attention/mla_prolog_v3/docs/aclnnMlaPrologV3WeightNz.md
  - https://gitcode.com/cann/ops-transformer/blob/4891cf6a210bf08a4a9bb26f7c1e2277ed43c860/attention/mla_prolog_v3/docs/torchapi_mla_prolog.md
  source_digest: cbfc50be1e2eef6c7f9b366a780b1bf7937c1e38eb38f7979c060a5baa05a598
  source_locator: cann/ops-transformer@4891cf6a210bf08a4a9bb26f7c1e2277ed43c860:attention/fused_infer_attention_score/docs/aclnnFusedInferAttentionScoreV3.md
  source_type: code
  supersedes: []
revision: 3
schema: mindie-graded-unit/1
summary: Software contract and parameter constraints for `aclnnFusedInferAttentionScoreV3`
  (`FIA V3`) and `aclnnMlaPrologV2WeightNz` / `aclnnMlaPrologV3WeightNz` in `cann/ops-transformer` across
  Prefill, Decode, PagedAttention, and MLA. Distinguish packed query ends from per-request paged KV lengths.
tier: L2
title: 'cann/ops-transformer Contract: aclnnFusedInferAttentionScoreV3 and aclnnMlaPrologV2WeightNz/V3WeightNz'
triggers:
  error_signatures:
  - aclnnFusedInferAttentionScoreV3 contract
  - aclnnMlaPrologV2WeightNz aclnnMlaPrologV3WeightNz
  keywords:
  - aclnnFusedInferAttentionScoreV3 contract
  - aclnnMlaPrologV2WeightNz aclnnMlaPrologV3WeightNz
  - fia v3 sparse_mode actual_seq_lengths_kv
  - mla prolog fused qkv down up projection rope
  - ops-transformer
  - fia-v3
  - mla-prolog
  - mla-preprocess
  - paged-attention
  - tnd-layout
  - weight-nz
---
## 1. `aclnnFusedInferAttentionScoreV3` (FIA V3)

The pinned V3 support table lists Atlas A2 and A3. Check the installed operator revision and SoC before transferring layouts, masks or quantization settings. In particular, support for MLA Prolog on Ascend 950 does not imply support for this FIA entry point.

### Sequence lengths

Choose the representation for each input independently. A packed query can attend to a paged KV cache.

| Storage | Length array | Meaning |
| --- | --- | --- |
| Packed TND query | `actualSeqLengths` | One cumulative end per request, ending at the total query token count |
| Packed, non-paged TND key/value | `actualSeqLengthsKv` | Cumulative KV ends, ending at the total packed KV token count |
| Paged key/value | `actualSeqLengthsKv` | Required valid KV length for each request, even with a TND query. Entries may decrease |
| Padded BSH, BSND or BNSD | Corresponding length array | Valid lengths along the sequence axis of that input |

For two requests with query lengths 2 and 1 and KV lengths 17 and 8, the TND query ends are `[2, 3]`. Use `[17, 8]` for paged KV and `[17, 25]` for packed KV. Check the `int64` arrays against their own buffers. Keep the paged `blockTable` two-dimensional with one row per request and enough columns for the longest KV sequence. Validate cache layout and block size against the selected kernel.

### Mask and MLA checks

- Select `sparseMode` from the supported combinations for the layout, head dimensions and sequence lengths. Mode 0 uses the default window, 1 a full mask, 2 upper-left causal alignment, 3 lower-right causal alignment and 4 a band.
- When each query ends at the current KV tail, use lower-right alignment for a supported multi-token causal path. Modes 2, 3 and 4 require a compressed mask with trailing dimensions `2048 x 2048`. Check the single-token decode path separately. For example, the documented 512-wide MLA path with one query token uses mode 0 without a mask.
- In the split MLA path with content width 512 and rotary width 64, check the content and rotary inputs separately (`query`, `key`, `queryRope`, `keyRope`). Verify the legal KV layout for the actual device and head grouping.

## 2. `aclnnMlaPrologV2WeightNz` and `aclnnMlaPrologV3WeightNz`

MLA Prolog prepares the content and rotary tensors ahead of attention. Check the low-rank projections, RMS normalization, rotary positions and the two cache destinations. V3 adds query and key scale corrections and options for quantization and normalized query output. Verify the selected precision path and the required weight formats before converting weights to `FRACTAL_NZ`.

For paged writes, check the cache indices supplied to the selected interface. The V3 C API calls the parameter `cacheIndexOptional`. The torch API requires `cache_index` for its paged cache modes. Ensure that the subsequent attention read addresses the same cache rows.
