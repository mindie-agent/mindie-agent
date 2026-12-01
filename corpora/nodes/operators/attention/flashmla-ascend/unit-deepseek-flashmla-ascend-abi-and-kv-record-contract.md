---
schema: mindie-graded-unit/1
revision: 1
id: unit-deepseek-flashmla-ascend-abi-and-kv-record-contract
tier: L1
category: axiom
domain_path: attention/flashmla-ascend
evidence_strength: software_contract
title: FlashMLA Ascend ABI and KV record contract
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
- unit-ascend-a5-950-ub-l1-cube-vector-architecture-axioms
- unit-ascend-operator-roofline-and-four-view-measurement
provenance:
  source_type: source_audit
  source_locator: https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/api/sparse_decode.cpp
  source_digest: sha256:539904ee987867f2e2cf5c86d28aa9dd4e8152f3f15acfcfbb864420995ab743
  source_revision: bfba1fdfafc28fd9eb9b8e91319033976339940c
triggers:
  error_signatures:
  - FP8 GM row uses UB pitch or sink changes the reported LSE
  keywords:
  - FlashMLA
  - KV record
  - FlashMLA
  - UE8M0
---

# FlashMLA Ascend ABI and KV record contract

The A5 AscendC sparse prefill, sparse decode and fused norm/RoPE/attention/RoPE/cast variants share a mixed kernel. One owner has one AIC and two AIVs for a `64 heads × 64 keys` tile, with one shared KV head and `D_QK=D_V=512`. Each AIV gathers 32 key records, then runs softmax for 32 heads across all 64 keys. QK and PV both issue BF16 MMAD even for compressed KV. QK has four `64×64×128` contractions and PV four `64×128×64`, giving 8,388,608 issued FLOPs per tile. The primary bank executes `max(2,ceil(K0/64))` tiles, even for an empty or short selection. Add `ceil(K1/64)` for the secondary bank. There is one KV partition per query/head job and zero split-KV merging.

| Layout | GM bytes per record | UB pitch | Payload and inline scales |
| --- | ---: | ---: | --- |
| BF16 prefill | 1,024 | 1,024 | 512 BF16 values |
| E4M3 decode | 528 | 544 | 512 B values and 16 UE8M0 bytes, one per 32 values |
| E2M1 secondary decode | 288 | 288 | 256 B packed values and 32 E4M3 scale bytes, one per 16 values |

For bank `b` and physical slot `i`, compute `base_b+(i//P_b)*page_stride_b+(i%P_b)*record_bytes_b`. Carry per-bank lengths, format, page stride and exact indices into the ABI. Avoid substituting UB pitch for GM record stride. The primary decode bank is E4M3. KV layout and the workspace are distinct from CANN MQSMLA's records.

Plain O emits 1,024 BF16 B/head. Fused O rotates the last 64 dimensions with conjugate RoPE and emits 512 E4M3 B/head with 16 UE8M0 bytes. The physical `int16` scale view has shape `[Q,G,(Hq/G)*8]`, unit token stride and storage `16*Hq*align_up(Q,16)` B. Both paths emit FP32 LSE, with a separate FP32 max in prefill. The sink contributes only to the O denominator. For a fully masked row, O is zero, LSE is `+inf` and the exposed max is `-inf`.

## Source references

- [FlashMLA `csrc/api/sparse_decode.cpp`](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/api/sparse_decode.cpp) · SHA-256 `539904ee987867f2e2cf5c86d28aa9dd4e8152f3f15acfcfbb864420995ab743`
- [FlashMLA `csrc/cuda_kernels/kv_cache_format.h`](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/cuda_kernels/kv_cache_format.h) · SHA-256 `c0261db900fc6e88dac66e5e63c3cbf357c7d02d9e7aaf1bffac9b027e5f03cd`
- [FlashMLA `csrc/ascend_kernels/prefill/sparse/config.h`](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/ascend_kernels/prefill/sparse/config.h) · SHA-256 `3bf9a449a665021838f278831b226c1311005ece6e6ca56e91479d4aa33361a3`
