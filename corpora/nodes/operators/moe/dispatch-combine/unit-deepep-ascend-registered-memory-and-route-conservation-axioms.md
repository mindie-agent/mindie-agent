---
schema: mindie-graded-unit/1
revision: 1
id: unit-deepep-ascend-registered-memory-and-route-conservation-axioms
tier: L1
category: axiom
domain_path: moe/dispatch-combine
evidence_strength: software_contract
title: DeepEP Ascend registered memory and route conservation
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
- unit-ascend-a5-950-ub-l1-cube-vector-architecture-axioms
- unit-ascend-operator-roofline-and-four-view-measurement
provenance:
  source_type: source_audit
  source_locator: https://github.com/deepseek-ai/DeepEP-Ascend/blob/HEAD/csrc/buffers/ep.hpp
  source_digest: sha256:3c11f2138f66dbe08cb329788de4af77f7cbaa4b9a2f45a53db902bbebab0700
triggers:
  error_signatures:
  - Multiple experts on one peer double the transport row count
  keywords:
  - DeepEP-Ascend
  - token rank dedup
  - WQEBB
  - scale up
---

# DeepEP Ascend registered memory and route conservation

A valid dispatch group lies in one supported scale-up instance. Preserve ordered top-k lanes after expert remap and the last matching lane per rank. If token `t` on source rank `s` has `n_str` expert lanes for rank `r`, define `I_str=1[n_str>0]` and `U_sr=sum_t I_str`. Dispatch moves `U_sr` records for `s!=r`. The receiver expands `sum_t n_str` useful expert rows. Combine reduces repeated local assignments to one partial per token–rank and returns `U_sr` records in the reverse direction. Expert totals lose token–rank collisions and cannot recover wire payload.

Let `A(x)=align_up(x,32)`, `H` be hidden width, `k` route width and `p` the number of 16-bit scale packs. The records are:

| Phase | Payload per remote token–rank | Witness at `H=7168,k=6` |
| --- | --- | ---: |
| Cold dispatch | `H*b_act+A(2*p)+A(A(8*k)+4*k+4)` | 7,488 B FP8 at `p=112`, 14,432 B BF16 at `p=0` |
| Cached dispatch | `H*b_act+A(2*p)+A(4*k)` | 7,424 B FP8, 14,368 B BF16 |
| Combine | `2*H+A(4*k)` | 14,368 B |

Two expert lanes on one remote rank therefore cause one cold send, two useful expanded rows, and one return after `H` local additions. Self traffic consumes local copy/reduction service and zero fabric. Attribute the source read to the source die, the endpoint write to its owner die, and expansion/rereads to the actual consumer. Keep aligned MTE, admitted DRAM, queue storage, payload, control and framed bytes in their own ledgers.

Dispatch sends `ceil(N_cr/6)` SQEs for `N_cr` rows assigned from AIV `c` to peer `r`. A descriptor with `m` rows uses `ceil((48+32*m)/64)` data WQEBBs and reserves four 64 B WQEBBs with padding. Preserve the 32,768-WQEBB SQ limit and order doorbells after descriptor and source writes. Issue return, peer arrival, CQ drain and output publication are distinct. A registered source can still be read after issue returns. No expert GEMM may access expert rows until the copy epilogue has published them. This provider's exchange contributes zero Cube or Fixpipe work.

## Source references

- [DeepEP-Ascend `csrc/buffers/ep.hpp`](https://github.com/deepseek-ai/DeepEP-Ascend/blob/HEAD/csrc/buffers/ep.hpp) · SHA-256 `3c11f2138f66dbe08cb329788de4af77f7cbaa4b9a2f45a53db902bbebab0700`
- [DeepEP-Ascend `deep_ep/include/deep_ep/impls/ep/dispatch.hpp`](https://github.com/deepseek-ai/DeepEP-Ascend/blob/HEAD/deep_ep/include/deep_ep/impls/ep/dispatch.hpp) · SHA-256 `6c378a970ed1b519b9dac157bd94fafc22d299de34c5139349a73751e1ee1f4e`
- [DeepEP-Ascend `deep_ep/include/deep_ep/impls/ep/combine.hpp`](https://github.com/deepseek-ai/DeepEP-Ascend/blob/HEAD/deep_ep/include/deep_ep/impls/ep/combine.hpp) · SHA-256 `190d53306a6096ef5ecba0a54adf1557d0bcfe665019321617a2f2bc70fbaebf`
