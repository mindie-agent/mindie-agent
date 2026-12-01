---
schema: mindie-graded-unit/1
revision: 1
id: unit-tilekernels-ascend-abi-precision-and-pipeline-verification-workflow
tier: L3
category: workflow
domain_path: compilation/tilelang
evidence_strength: software_contract
title: TileKernels ABI, precision and pipeline verification workflow
conditions:
  op_family:
  - quantization
  - normalization
  - moe_routing
  - hyper_connection
  soc:
  - Ascend950
  dtype:
  - bfloat16
  - float32
  - fp8_e4m3fn
inherits_from:
- unit-tilekernels-ascend-reduction-epilogue-and-routing-sop
provenance:
  source_type: source_audit
  source_locator: https://github.com/deepseek-ai/TileKernels/blob/HEAD/tile_kernels/quant/per_token_cast_asc.py
  source_digest: sha256:9f307237e6a4c6afca0f39acd3c1f8ca2d31bbd2bd3807b174835bc8396ad4aa
triggers:
  error_signatures:
  - Generated UB allocation disagrees with source liveness
  keywords:
  - TileKernels
  - SwiGLU
  - UB allocation
  - packed scale
---

# TileKernels ABI, precision and pipeline verification workflow

1. Freeze SKU, CANN and TileLang builds, generated binary, dtype, shape, strides, aliases and requested side outputs. Capture emitted launch count and owner mapping. Inspect actual lowered SIMD/SIMT regions and effective UB. Compare compiler usage against the maximum aligned distinct live bytes, including fixed state and hidden-loop versions. Probe the 216/248 KiB usable boundaries with 32 B-aligned requests immediately below, at and above the applicable cap. The source audit records a failing dynamic-UB request of 259,072 B. Make an allocation failure a failed case.
2. Verify packed scale bytes and view strides, dequantized outputs, rstd and returned BF16, stable routing ties (`E=384/385`, `k=1/32`), empty/tail tiles, and mHC split chunk and Sinkhorn order. Count SwiGLU certificate retries from realized rows, and check clamp-count atomic values from the actual enabled branches. Price P07/P08/P09 ALU, SFU and cast/reduce, P10 only for an evidenced sort/special mode, P11 SIMT, P12/P13 flags/barriers, and P14 only for emitted mutexes. Bind P04 atomics separately, with certified bounds if service remains unmeasured.
3. Run cold and explicitly resident-warm traffic ledgers against the same outputs. `T=H=4096` packed FP8 cast reads 33,554,432 B BF16 and writes 17,301,504 B including scales. Under the 4 TB/s shared cold-HBM ceiling this gives `(33,554,432+17,301,504)/4e6=12.714 µs` before extras. Use actual directional P01/P05 admissions and the versioned bus on a timed replay. Schedule P15 once per physical launch and P16/P17/P20 only where the trace exposes stream, AICPU or host service. Standalone AIV definitions have zero P02/P03/P06/P18/P19 demand.
4. Match actual CANN branch, dtype, scale contract and observable output planes before timing. Measure launch-to-completion and graph-wall scopes separately. Require `l_star_us <= duration_us` from executed per-owner work, physical bus cuts and prerequisites. Vector utilization based on issued lanes and physical capacity uses the owning AIVs and the same clock domain. Any uncalibrated dynamic instruction path limits the result to the structural counts and certified cuts.

## Source references

- [TileKernels `tile_kernels/quant/per_token_cast_asc.py`](https://github.com/deepseek-ai/TileKernels/blob/HEAD/tile_kernels/quant/per_token_cast_asc.py) · SHA-256 `9f307237e6a4c6afca0f39acd3c1f8ca2d31bbd2bd3807b174835bc8396ad4aa`
- [TileKernels `tile_kernels/quant/swiglu_forward_asc.py`](https://github.com/deepseek-ai/TileKernels/blob/HEAD/tile_kernels/quant/swiglu_forward_asc.py) · SHA-256 `435ea9d9b97e939e947280f35d32bb2646c2d53a836979fd863d49ac492fdf7c`
- [TileKernels `tile_kernels/mhc/pre_big_fuse_asc.py`](https://github.com/deepseek-ai/TileKernels/blob/HEAD/tile_kernels/mhc/pre_big_fuse_asc.py) · SHA-256 `65ab4144cf0b44d125ea15d0b9fe3e67a0d6dc5af133859b2365ea9b9ba7d99c`
