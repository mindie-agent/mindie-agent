---
schema: mindie-graded-unit/1
revision: 1
id: unit-deepep-ascend-urma-collective-and-remote-gather-workflow
tier: L3
category: workflow
domain_path: moe/dispatch-combine
evidence_strength: software_contract
title: DeepEP URMA collective and remote gather workflow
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
- unit-deepep-ascend-ep-tiling-and-deferred-epilogue-sop
provenance:
  source_type: source_audit
  source_locator: https://github.com/deepseek-ai/DeepEP-Ascend/blob/HEAD/csrc/comm/topology.cpp
  source_digest: sha256:5769ac6149c4a3ead92c6e666e5d0682a533bc1c348a0715d273ade902a08f30
triggers:
  error_signatures:
  - Wrong endpoint or transport rates are used for direct peer traffic
  keywords:
  - DeepEP-Ascend
  - URMA
  - READ REDUCE
  - Engram
---

# DeepEP URMA collective and remote gather workflow

Trace physical edges from rank placement. Use `d2d_intra_node` for validated local edges and `d2d_superpod` for the supported UB scale-up route. Record the endpoint protocol, rails and shared ports. Hybrid Bucket support does not extend EP dispatch/combine to multiple scale-up instances. Preserve issue, arrival, drain and publication and keep count, SQ/CQ, reverse credit and destination RMW traffic addressable.

| Operation | Trace and check |
| --- | --- |
| Bucket all-gather | For one `B`-byte shard per rank, each rank sends and receives `(R-1)*B` remote bytes in a pure group. Across `V` scale-up domains of `U` ranks, forward `V*(U-1)*B` scale-up bytes and originate `(V-1)*B` scale-out bytes per rank. Forward only landed prefixes. Charge an extra local staging write/read when the source differs from the registered shard. |
| Bucket reduce-scatter and all-reduce | For an output shard of `B` bytes, READ REDUCE brings `(R-1)*B` bytes and executes `(R-1)*B/4` FP32 additions in URMA with destination RMW. Preserve cyclic order. Hybrid all-reduce composes scale-up RS, scale-out RS/AG, then scale-up AG with an eight-chunk window per stream. Replay selected chunk sizes and tails. P07/P04 post-scaling uses two 32 KiB slots when enabled. |
| Pipeline send/recv | Wait for `release>=send_count-inflight+1` before send and `arrival>=recv_count+1` before receive. Transfer `B` with ordered notify, then copy `B` out locally before returning the 8 B release credit. Reserve `align_2MiB(4*align_32(max_tensor_bytes)*inflight)` B. |
| Engram gather | For nonnegative IDs, resolve the owner and row by shard. Negative IDs skip payload reads and writes. Distinguish local and remote owner accesses. Fit `min(8,floor(U/slot_bytes))` slots where `slot_bytes=A(H*b)+A(2*p)` and `U` is usable UB. Fetch reads at the owner and output writes at the requester. |

Bind P01/P04/P05 to local and remote-owner memory service. Use P07–P11 for actual vector work and histogram/SIMT, P12–P14 for flags, cross-AIV edges and locks, P15/P16 for launches/stream edges and P17/P20 for evidenced AICPU/host events. P18 is for matching collective measurements. P19 supplies direct-peer demand but the unmeasured `a5_ub_shmem_mte` cell's 56 GB/s and 480/512 framing cannot calibrate URMA. **[ARCH-ESCALATION]** Keep URMA structural or bound-only if the selected typed queue and peer binder or calibrated rate is missing. Law 1 includes `max_e(B_wire_e/C_e)` over directed and shared cuts, coupled HBM and the mandatory readiness chain. Verify against the drained publication interval.

## Source references

- [DeepEP-Ascend `csrc/comm/topology.cpp`](https://github.com/deepseek-ai/DeepEP-Ascend/blob/HEAD/csrc/comm/topology.cpp) · SHA-256 `5769ac6149c4a3ead92c6e666e5d0682a533bc1c348a0715d273ade902a08f30`
- [DeepEP-Ascend `deep_ep/include/deep_ep/impls/bucket/all_gather/urma.hpp`](https://github.com/deepseek-ai/DeepEP-Ascend/blob/HEAD/deep_ep/include/deep_ep/impls/bucket/all_gather/urma.hpp) · SHA-256 `6a0dbb17bf8ab46b369e1ac507a5434414a7e8f23d285cb5614a124aaa16f14c`
