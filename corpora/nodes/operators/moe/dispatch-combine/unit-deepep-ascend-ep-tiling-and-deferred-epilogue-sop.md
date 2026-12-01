---
schema: mindie-graded-unit/1
revision: 1
id: unit-deepep-ascend-ep-tiling-and-deferred-epilogue-sop
tier: L2
category: sop
domain_path: moe/dispatch-combine
evidence_strength: software_contract
title: DeepEP EP tiling and deferred epilogue SOP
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
- unit-deepep-ascend-registered-memory-and-route-conservation-axioms
- unit-moe-dispatch-gmm-combine-and-alltoallv-routing-sop
provenance:
  source_type: source_audit
  source_locator: https://github.com/deepseek-ai/DeepEP-Ascend/blob/HEAD/deep_ep/buffers/ep.py
  source_digest: sha256:1addee18ee30d8fb59ef30d7e41afd0f1039a076c521b2edbcb2f3c0e0456ada
triggers:
  error_signatures:
  - Cached dispatch writes stale slots or releases source before CQ drain
  keywords:
  - DeepEP-Ascend
  - EPBuffer
  - cached handle
  - do zero padding
---

# DeepEP EP tiling and deferred epilogue SOP

1. Validate `E%R==0`, `E<=512` for the 512-thread dispatch specialization, power-of-two expert alignment, `0<=T<=T_c`, legal scale-up membership and packed count/arrival limits. Cold dispatch deduplicates by token/rank, computes expert counts and prefixes, expands to assigned slots, and saves inverse source metadata. With alignment `a`, active rows are `sum_e N_e` and the allocated rows are `sum_e align_up(N_e,a)`. Charge padding writes when `do_zero_padding` is active. Deterministic cold mode sorts and rewrites slots in the additional metadata subgraph. Cached mode consumes that rewritten mapping only for identical route generation, geometry, group and alignment.
2. Validate the FP8 row-major scale strides. A materializing reorder reads and writes `2*p*N_alloc` B each for `p` halfword packs across `N_alloc` rows. Keep optional weight and source metadata traffic, including `4*(k+2)` B metadata per received cold record. With `q=ceil(T_c/C)` for `C` active AIVs, dispatch control UB is `A(4*(E+9*R+4*q*k+q+4)+88+48*R)`. Reserve control plus aligned hidden row, then fit at least four metadata records. Fit the chosen 4 or 64 records per metadata tile and one to eight hidden stages from remaining UB. For copy tile size `Q=max(1,floor(65536/P_dispatch))`, reserve two `A(4*Q*(k+2))` metadata slots. Budget four 32 KiB histogram slots in their phase and up to six record-copy slots in the other. Use peak liveness across phases where storage aliases.
3. Issue combine in eight-token tasks with two task stages, doorbells every eight remote tasks and an ordered completion NOP. Check `16*(R-1)*ceil(q/8)+4<=65536` at launch and actual padded occupancy against 32,768 WQEBBs. Hidden width is a multiple of 128. Direct remote `n=1` reads the original row. Remote `n>1` adds one partial-row store and one URMA read. Final reduction preserves bias-first and master-slot order and writes 2 or 4 B/hidden lane as configured. Its UB slots must fit at least `min(R,k)+2+1[FP32]` records.
4. Retain `x`, metadata and staging references through CQ drain. At the consumer's `.wait()`, queue the epilogue that joins communication completion with the caller dependency. Include optional `do_cpu_sync` count publication and host wait in the control ledger. Confirm route, slot, zero-padding and scale parity on cold/cached, repeated destination, self-only and capacity-tail cases. Publishing a partial view at issue time violates the consumer contract.

## Source references

- [DeepEP-Ascend `deep_ep/buffers/ep.py`](https://github.com/deepseek-ai/DeepEP-Ascend/blob/HEAD/deep_ep/buffers/ep.py) · SHA-256 `1addee18ee30d8fb59ef30d7e41afd0f1039a076c521b2edbcb2f3c0e0456ada`
- [DeepEP-Ascend `deep_ep/utils/event.py`](https://github.com/deepseek-ai/DeepEP-Ascend/blob/HEAD/deep_ep/utils/event.py) · SHA-256 `0dd37d9a5c249d1d0d78f5601d3fcd68f8c91b2494edf73aa491ab673f5deded`
- [DeepEP-Ascend `deep_ep/include/deep_ep/impls/ep/dispatch_copy_epilogue.hpp`](https://github.com/deepseek-ai/DeepEP-Ascend/blob/HEAD/deep_ep/include/deep_ep/impls/ep/dispatch_copy_epilogue.hpp) · SHA-256 `9f5a637641ddfa6224c99dfd76a9e1a4007a6671a59e7968c816965db807fe9e`
- [DeepEP-Ascend `deep_ep/include/deep_ep/impls/ep/combine_reduce_epilogue.hpp`](https://github.com/deepseek-ai/DeepEP-Ascend/blob/HEAD/deep_ep/include/deep_ep/impls/ep/combine_reduce_epilogue.hpp) · SHA-256 `9b7792a6167e1046380a34887ee49736d5de4badf7074e07319e38c27b14900e`
