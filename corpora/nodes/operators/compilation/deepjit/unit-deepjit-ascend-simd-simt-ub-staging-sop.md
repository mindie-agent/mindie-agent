---
schema: mindie-graded-unit/1
revision: 1
id: unit-deepjit-ascend-simd-simt-ub-staging-sop
tier: L2
category: sop
domain_path: compilation/deepjit
evidence_strength: software_contract
title: DeepJIT Ascend SIMD and SIMT UB staging SOP
conditions:
  op_family:
  - jit
  - elementwise
  soc:
  - Ascend950
  dtype:
  - float32
  - uint8
  - int32
  - int64
inherits_from:
- unit-deepjit-ascend-cache-key-and-launch-abi-contract
provenance:
  source_type: source_audit
  source_locator: https://github.com/deepseek-ai/DeepJIT/blob/HEAD/tests/test_ascend_proj/kernels/simd_vector_add.hpp
  source_digest: sha256:91e0144e4e52706a7416774c38c478d3d859ed11633a6c2497bcab6ad2820f5d
triggers:
  error_signatures:
  - UB staging yields incorrect SIMD or SIMT fixture output
  keywords:
  - DeepJIT
  - PIPE ALL
  - dynamic UB
  - AICPU
---

# DeepJIT Ascend SIMD and SIMT UB staging SOP

| Fixture | Stage order and expected work |
| --- | --- |
| 64-element FP32 SIMD add | Two 256 B MTE2 loads → `PIPE_ALL` → two register loads, 64 FP32 adds and one 256 B register store → `PIPE_ALL` → 256 B MTE3 store. Logical GM read/write 512/256 B, peak UB 768 B, one AIV. |
| SIMT sequence | Issue two 32-lane warps. Each lane writes `float(thread_id+1)` to a disjoint UB lane. Charge integer add and conversion, then `PIPE_ALL` and one 256 B store. Logical GM read/write 0/256 B. |
| 64 KiB static UB round trip | One 65,536 B read, barrier and one 65,536 B write with zero arithmetic. The serial P01/P04 body floor at 165/132 GB/s per AIV is `65536/165000 + 65536/132000 = 0.894 µs`, before launch or barrier service. |
| Dynamic UB checksum | Request `D` dynamic bytes and require `0<=N<=D` plus static/dynamic fit under the selected binary cap. Write bytes `i%256` and accumulate the unsigned checksum. For `N=256*q+r`, expect `(32640*q+r*(r-1)/2)%2^32`. The two scalar outputs total 8 B. Verify zero, partial and full 256-byte cycles. |
| AICPU bootstrap | Load/unload exchanges a 176 B request and 272 B result with stream sync/readback. A warm `store` sends a 16 B invoke header plus a 32 B packed argument area and writes 24 B tensor output. Verify loader status and separate lifecycle from warm invocation. |

Derive UB from aligned distinct buffers, and use 248 KiB SIMD or 216 KiB SIMT for the audited A5 profile subject to compiled reservation. A3 rejects the SIMT fixture. A host timing loop can complete before the device consumes output. Read back or drain before checking values and before retiring payload storage. Keep `PIPE_ALL` as an ordering constraint wherever emitted, with exact timing admitted only for a matching calibration.

## Source references

- [DeepJIT `tests/test_ascend_proj/kernels/simd_vector_add.hpp`](https://github.com/deepseek-ai/DeepJIT/blob/HEAD/tests/test_ascend_proj/kernels/simd_vector_add.hpp) · SHA-256 `91e0144e4e52706a7416774c38c478d3d859ed11633a6c2497bcab6ad2820f5d`
- [DeepJIT `tests/test_ascend_proj/kernels/simt_sequence.hpp`](https://github.com/deepseek-ai/DeepJIT/blob/HEAD/tests/test_ascend_proj/kernels/simt_sequence.hpp) · SHA-256 `5d7b980eda1b544d66b91704c24aa057be4a306e13e2b00ce4367334ef491474`
- [DeepJIT `tests/test_ascend_proj/kernels/static_ubuf_round_trip.hpp`](https://github.com/deepseek-ai/DeepJIT/blob/HEAD/tests/test_ascend_proj/kernels/static_ubuf_round_trip.hpp) · SHA-256 `3dc738e7f2352265643be91a814f45acd0bd5593d273f03d27a42b02d6aa5b93`
- [DeepJIT `tests/test_ascend_proj/kernels/dynamic_ubuf_checksum.hpp`](https://github.com/deepseek-ai/DeepJIT/blob/HEAD/tests/test_ascend_proj/kernels/dynamic_ubuf_checksum.hpp) · SHA-256 `60268af3ffe446e14cd32b8075844806cc84558c418992f36d4d2df91fbfd274`
- [DeepJIT `include/deep_jit/backend/ascend/aicpu/bootstrap_abi.hpp`](https://github.com/deepseek-ai/DeepJIT/blob/HEAD/include/deep_jit/backend/ascend/aicpu/bootstrap_abi.hpp) · SHA-256 `a9d78e4cf526cd0c2881b841257b12d094679cf3d97bb31e96801d1d2503f211`
