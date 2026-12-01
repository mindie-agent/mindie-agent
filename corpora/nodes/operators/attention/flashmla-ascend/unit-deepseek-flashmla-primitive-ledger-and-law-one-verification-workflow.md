---
schema: mindie-graded-unit/1
revision: 1
id: unit-deepseek-flashmla-primitive-ledger-and-law-one-verification-workflow
tier: L3
category: workflow
domain_path: attention/flashmla-ascend
evidence_strength: software_contract
title: FlashMLA primitive ledger and Law 1 verification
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
- unit-deepseek-flashmla-paired-gather-and-fused-epilogue-sop
- unit-ascend-operator-roofline-and-four-view-measurement
provenance:
  source_type: source_audit
  source_locator: https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/ascend_kernels/prefill/sparse/kernel_body.h
  source_digest: sha256:ed9eba714e12b2e7f5f1bdeef12f7eff432e257d8c1e48ce10c14d96066c79e8
  source_revision: bfba1fdfafc28fd9eb9b8e91319033976339940c
triggers:
  error_signatures:
  - Singleton MTE bytes are billed as DRAM or one owner exceeds its service floor
  keywords:
  - FlashMLA
  - Law 1
  - Fixpipe
  - MBU
---

# FlashMLA primitive ledger and Law 1 verification

## Reconstruct one physical occurrence

Use actual sparse indices, per-bank tails, slot addresses, launch identity and residency. Record logical payload, MTE copy bytes, L2 sectors/hits and admitted directional DRAM service separately. A singleton FP8 pair requests 1,056 B payload and copies 1,088 B when the two 528 B rows are rounded to 544 B each at a 32 B copy granule. Both lanes reference one physical row. The deduplicated 32 B address coverage is 544 B for an aligned singleton witness, with L2 sector and HBM burst expansion applied afterward. Do not book either 1,088 B or 544 B as universal DRAM service.

For 64 consecutive FP8 slots in one evidenced coalescible interval, 33,792 B of requested payload covers 33,792 B at 32 B sector granularity. The same payload in 64 even-numbered slots covers 34,816 B at that granularity. Classify at the actual copy/cache coalescing scope, then apply the 128 B L2 and 256 B HBM geometry and any evidenced row-open service. Both witnesses still require the original pair descriptors when replaying issue.

| Bindings | Ledger rows |
| --- | --- |
| P01/P05 | Per-AIV MTE2 gather (16 outstanding descriptors), Q and index reads, L2 admission and directional/coupled HBM. Both AIVs fetch the index group, up to 2,560 B each. |
| P02/P03/P04/P06 | Q/K MTE1 at 65,536 B each per tile, transposed V at 65,536 B and P at 8,192 B. Dual-target Fixpipe and UB→L1/GM use actual events. Use 13.5168 TFLOP/s/AIC BF16 certified P06 for the floor. |
| P07/P08/P09 | Register ALU, exp/log/div, reductions, casts and UB service. Per AIV softmax reads 16,384 B scores over two passes and emits 4,096 B BF16 P. |
| P12–P15 | Local flags, mode-4 paired handoffs, mutex/release and one physical launch. Track fused scale publication and seven final pipeline shifts. |
| P10/P11/P16–P20 | Zero inside the ordinary FlashMLA leaf. Attribute selection, any remap SIMT, graph stream control, AICPU, collectives/peer and host DMA to the evidenced occurrence. |

## Check waves, overlap and published bounds

Let `S=Hq/64`. Assign job `(q,s)` to `(q*S+s)%32` on the full 950DT profile. For `Hq=64,K0=512,K1=0`, test Q=1/32/33. Owner tile counts peak at 8/8/16, so the Cube-only floors are 4.965/4.965/9.930 µs. `F_issued=8,388,608*sum_c n_c` and `F_useful=2*(512+512)*sum_q(Hq_logical*Kvalid_q)`. A forced two-tile all-masked case has zero useful work. Explain paired compute overlap from per-triplet interval unions `C_c,V_c`, using `sum(|C_c∩V_c|)/sum(min(|C_c|,|V_c|))`, with zero for an empty denominator. Keep DMA intervals independent.

For admitted service times `x=D_R/BW_R` and `y=D_W/BW_W`, include the bus cut `max(x+alpha*y,y+alpha*x)`. Take the maximum with occupied owner/pipe, dependency and launch cuts, and require `l_star_us <= duration_us`. Compare CANN under the same causal keys, sink, output ports, precision and cache history. Include the actual score/selection/remap graph and any CANN split-KV spill and merge under their own scopes.

## Source references

- [FlashMLA `csrc/ascend_kernels/prefill/sparse/kernel_body.h`](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/ascend_kernels/prefill/sparse/kernel_body.h) · SHA-256 `ed9eba714e12b2e7f5f1bdeef12f7eff432e257d8c1e48ce10c14d96066c79e8`
- [FlashMLA `csrc/api/sparse_decode.cpp`](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/api/sparse_decode.cpp) · SHA-256 `539904ee987867f2e2cf5c86d28aa9dd4e8152f3f15acfcfbb864420995ab743`
