---
schema: mindie-graded-unit/1
revision: 1
id: unit-deepinfer-kv-gemm-and-peer-overlap-ablation-mutator
tier: L4
category: mutator
domain_path: model-recipes/deepseek-v4-guides
evidence_strength: hypothesis
title: DeepInfer KV, GEMM and peer overlap mutator
conditions:
  op_family:
  - deepseek_v4
  - attention
  - moe
  - kv_cache
  soc:
  - Ascend950
  dtype:
  - bfloat16
  - fp8_e4m3fn
  - fp4_e2m1
inherits_from:
- unit-deepinfer-abi-probe-and-primitive-replay-workflow
provenance:
  source_type: ablation_design
  source_locator: https://github.com/deepseek-ai/DeepInfer/blob/HEAD/deepinfer/model_executor/layers/tilelang_ops/asc/store_kv_cache.py
  source_digest: sha256:6c862a60fdf432492f89e3cae49b686fd88289f518b7c295da0a45d03b7dca82
  source_version: 0.1.0
  experiment_status: not_run_source_only
triggers:
  error_signatures:
  - Graph improvement is confounded by changed KV or routing semantics
  keywords:
  - DeepInfer
  - FIRST
  - REUSE
  - epilogue
  - peer overlap
---

# DeepInfer KV, GEMM and peer overlap mutator

Match dtype, final ports, request lengths, route lanes and accumulation order across each pair. Freeze compile keys, target and version within each timing stratum. Change one boundary at a time.

| Ablation | Measure and falsify |
| --- | --- |
| Contiguous KV commit | Compare the grouped copy against per-slot stores on the same valid addresses. Count physical spans, copy-sector expansion and per-page writes while preserving 528/288 B record semantics and the split-plane index cache. Reject if invalid slots change, record bytes differ, or the paired ledger shows no reduction in copy issue or service. |
| Sparse MQA snapshot | Vary FIRST/REUSE depth within a fixed metadata generation. Charge FIRST writes and each `132*U` or `68*U` B logical compact read. Compare retired page gathers against the same key union and logits. Reject reuse after page/sequence change or a mismatch of numerical scores or declared traffic. |
| Mixed GEMM | Compare legal MX8×MX4 decoder/epilogue staging depths without changing dtype, group ends or useful contractions. Track UB against the 247,296 B five-slot witness, L1 ring occupancy, Fixpipe drains and Vector/MTE waits. Reject a spill or stalled credit and require paired drained P50 improvement for a speed claim. |
| Deferred DeepEP | Compare immediate wait with `dispatch → independent shared expert → wait`. Measure actual peer/computation interval intersection and complete epilogue publication. Retain source until drain and grouped GEMM after `consumer_ready`. Reject early expert-row consumption, changed output order, nonconserved routes, or flat/slower paired graph P50. |

Collect oracle parity, per-stage and per-graph P50/P95, and P01–P20 counters where applicable. Keep cold and seeded warm results separate, and require valid UB/queue/peer ownership and Law 1 for promotion. These four arms are source-only and require a matched A5 execution receipt to claim a measured outcome.

## Source references

- [DeepInfer `deepinfer/model_executor/layers/tilelang_ops/asc/store_kv_cache.py`](https://github.com/deepseek-ai/DeepInfer/blob/HEAD/deepinfer/model_executor/layers/tilelang_ops/asc/store_kv_cache.py) · SHA-256 `6c862a60fdf432492f89e3cae49b686fd88289f518b7c295da0a45d03b7dca82`
- [DeepInfer `deepinfer/model_executor/models/v4_modules/index_attn.py`](https://github.com/deepseek-ai/DeepInfer/blob/HEAD/deepinfer/model_executor/models/v4_modules/index_attn.py) · SHA-256 `e269196c3c8d2db7041f7f1073597b8023dc4ecd58b40303ebf392171c02d462`
- [DeepInfer `deepinfer/model_executor/models/v4_modules/mlp.py`](https://github.com/deepseek-ai/DeepInfer/blob/HEAD/deepinfer/model_executor/models/v4_modules/mlp.py) · SHA-256 `2541bcc83b178a9e2f18b387b301d60111d6d603e18e2d31df38196b03d290dd`
