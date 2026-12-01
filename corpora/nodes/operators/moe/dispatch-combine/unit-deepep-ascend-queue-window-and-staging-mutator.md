---
schema: mindie-graded-unit/1
revision: 1
id: unit-deepep-ascend-queue-window-and-staging-mutator
tier: L4
category: mutator
domain_path: moe/dispatch-combine
evidence_strength: hypothesis
title: DeepEP queue-window and staging mutator
conditions:
  op_family:
  - moe
  - dispatch_combine
  - collective
  soc:
  - Ascend950
  dtype:
  - bfloat16
  - fp8_e4m3fn
inherits_from:
- unit-deepep-ascend-urma-collective-and-remote-gather-workflow
provenance:
  source_type: ablation_design
  source_locator: https://github.com/deepseek-ai/DeepEP-Ascend/blob/HEAD/README.md
  source_digest: sha256:a42ca14330e05886e4395bafcdbac0f21234334f44340ad3a375b392b041c7a2
  experiment_status: not_run_source_only
triggers:
  error_signatures:
  - Registered output or overlap changes the publication boundary
  keywords:
  - DeepEP-Ascend
  - doorbell
  - CQ drain
  - deferred epilogue
---

# DeepEP queue-window and staging mutator

Capture routes and handle identity once per case. Stratify by no remote routes, repeated experts on one peer, balanced peers and a hot peer. Preserve accumulation order, source address lifetime, output bytes and scale strides. Keep group membership and release semantics fixed. Each arm changes one lever.

| Lever | Expected witness and rejection |
| --- | --- |
| SQ packing and doorbell cadence | Compare legal one/three/six-row dispatch descriptors and per-batch versus coalesced doorbells. For packing `m`, recompute `ceil(N_cr/m)` and `ceil((48+32*m)/64)` data WQEBBs per descriptor using actual tails and padded SQ reservations. Measure descriptor traffic, first-arrival lag and CQ drain. Reject if occupancy violates the 32,768-WQEBB cap or smaller control volume fails to reduce the paired bottleneck. |
| Receive slots and registered output | Compare legal depth 1/2/3 for the chosen staging pool with fixed records. Separately compare an aliased registered shard with external input needing a session copy. Credit a saved local read and write only when pointer range and publication match. Reject live overlap, stale data, or a missing CQ retirement. |
| Deferred EP overlap | Compare `dispatch → wait → shared expert` with `dispatch → shared expert → wait`, where the shared branch depends only on the original local input. Downstream grouped GEMM waits for the same epilogue publication. Require overlap between peer service and independent work on real intervals. Reject a dependency change, premature output consumption or unchanged/slower drained P50. |

Record P50/P95 from issue through epilogue, per-peer payload and framed/control counters, live UB and queue peaks. Repeat with host-count synchronization fixed within each prefill/decode pair. Verify `U_sr`, expanded rows, ordered sums and `l_star_us <= duration_us`. The arms are source-only, including any predicted benefit from registered aliasing.

## Source references

- [DeepEP-Ascend `README.md`](https://github.com/deepseek-ai/DeepEP-Ascend/blob/HEAD/README.md) · SHA-256 `a42ca14330e05886e4395bafcdbac0f21234334f44340ad3a375b392b041c7a2`
- [DeepEP-Ascend `csrc/buffers/ep.hpp`](https://github.com/deepseek-ai/DeepEP-Ascend/blob/HEAD/csrc/buffers/ep.hpp) · SHA-256 `3c11f2138f66dbe08cb329788de4af77f7cbaa4b9a2f45a53db902bbebab0700`
- [DeepEP-Ascend `deep_ep/include/deep_ep/impls/ep/dispatch.hpp`](https://github.com/deepseek-ai/DeepEP-Ascend/blob/HEAD/deep_ep/include/deep_ep/impls/ep/dispatch.hpp) · SHA-256 `6c378a970ed1b519b9dac157bd94fafc22d299de34c5139349a73751e1ee1f4e`
- [DeepEP-Ascend `csrc/runtime/jit.hpp`](https://github.com/deepseek-ai/DeepEP-Ascend/blob/HEAD/csrc/runtime/jit.hpp) · SHA-256 `27e229337ce11fe52aeea0a35c167cceb085bc7cbf240f5d578f6165faa70bda`
