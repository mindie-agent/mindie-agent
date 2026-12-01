---
schema: mindie-graded-unit/1
revision: 1
id: unit-deepgemm-ascend-residency-epilogue-and-peer-overlap-mutator
tier: L4
category: mutator
domain_path: fusion/deepgemm-ascend
evidence_strength: hypothesis
title: DeepGEMM Ascend residency, epilogue and peer overlap ablations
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
- unit-deepgemm-ascend-cube-vector-and-ubmem-modeling-workflow
provenance:
  source_type: ablation_design_receipt
  source_locator: evidence/operators/l4-deepgemm-ascend-residency-epilogue-and-peer-overlap-ablation.json
  source_digest: sha256:dd288c998ee3c4c364fcb9f6d8d3283f998d00207f16d30e4c7c966cc91eb1c1
  source_version: 0.1.6
  experiment_status: not_run_source_only
  evidence_refs:
  - evidence/operators/l4-deepgemm-ascend-residency-epilogue-and-peer-overlap-ablation.json
  ablation_receipt:
    path: evidence/operators/l4-deepgemm-ascend-residency-epilogue-and-peer-overlap-ablation.json
    schema: mindie-l4-ablation-design/1
    experiment_status: not_run_source_only
triggers:
  error_signatures:
  - A fused GEMM claim lacks matched transfer and latency evidence
  keywords:
  - DeepGEMM-Ascend
  - resident panel
  - sparse snapshot
  - MegaMoE
---

# DeepGEMM Ascend residency, epilogue and peer overlap ablations

## Controlled arms and falsifiers

Pair each candidate with a baseline that exposes the same logical outputs. Hold typed ports, valid group ends, ordered route lanes, dtype/scale semantics, numerical order, physical topology, software versions and timing boundary fixed. Run cold and explicitly seeded warm memory states as separate strata. Use a single change per arm.

| Factor | Hypothesis and observable witness | Falsifier |
| --- | --- | --- |
| `resident_panel` | Retaining an eligible A or B panel lowers executed refill bytes at the corresponding boundary. Measure L1 refills, P05 traffic and worst-owner waits. A complete equal-panel 4×8 cold rectangle has a retention limit of 64 requests over 12 distinct panels. | Eligible repeated work shows no refill-byte reduction, an owner exceeds L1/flags, or output parity fails. |
| `epilogue_materialization` | Direct eligible handoff to a resident AIV epilogue removes one BF16 GM store and reload, saving `4*M*N` logical B for a dense intermediate. Count P03 on both sides, MTE3 and terminal scale/output writes. | The paired ledger fails the `4*M*N` delta, an observable intermediate was removed, or output/padding parity fails. |
| `sparse_snapshot_reuse` | FIRST then REUSE replaces repeated selected-page gathers with compact `U*(128+4)` or `U*(64+4)` B reads. Report the break-even number of reuses with FIRST publication charged. | Reuse retains page-gather demand, stale generations pass admission, or matched logits differ. |
| `megamoe_peer_overlap` | The legal peer window hides part of pull/push service behind independent local work at fixed route payload. Confirm real paired intervals and ring credit retirement. | No peer/compute intersection is exposed, ordered completion or payload conservation fails, or paired drained graph P50 shows no improvement. |

Record paired P50 latency and P95, useful versus issued Cube work, live allocation peaks, and MTE/P05/P19 counters. Require completed output parity, exact traffic obligations and `l_star_us <= duration_us` before using a timing result. A byte reduction and a latency gain are separate hypotheses. The companion receipt registers these arms with `not_run_source_only` status.

## Source references

- [DeepGEMM-Ascend `deep_gemm/include/deep_gemm/scheduler.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/HEAD/deep_gemm/include/deep_gemm/scheduler.hpp) · SHA-256 `641703344aff7b29e6beda6f949976fd45473b38ef77c88329248b22ed218391`
- [DeepGEMM-Ascend `deep_gemm/include/deep_gemm/epilogue.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/HEAD/deep_gemm/include/deep_gemm/epilogue.hpp) · SHA-256 `11a590647b6aee76effc87a29b43129d6bd85b62d5f9ba69bd50d4ee0618d74e`
- [DeepGEMM-Ascend `deep_gemm/include/deep_gemm/paged_sparse_mqa_logits.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/HEAD/deep_gemm/include/deep_gemm/paged_sparse_mqa_logits.hpp) · SHA-256 `fabb2f98bbc697b11d73c2c7b1c4de6229d7e51dee2beb90accbb2d72b589ac2`
- [DeepGEMM-Ascend `deep_gemm/include/deep_gemm/mega_moe.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/HEAD/deep_gemm/include/deep_gemm/mega_moe.hpp) · SHA-256 `839a5c5cc3a9947e7ab6eadcb53723dbb310218e1eb4efd1eb9d1f63b29c5429`
