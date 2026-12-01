---
schema: mindie-graded-unit/1
revision: 1
id: unit-tilekernels-ascend-reduction-epilogue-and-routing-sop
tier: L2
category: sop
domain_path: compilation/tilelang
evidence_strength: software_contract
title: TileKernels Ascend reduction, epilogue and routing SOP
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
- unit-tilekernels-ascend-aiv-bytes-and-ownership-axioms
provenance:
  source_type: source_audit
  source_locator: https://github.com/deepseek-ai/TileKernels/blob/HEAD/tile_kernels/quant/norm_forward_asc.py
  source_digest: sha256:e17704c40b63287ac0c889940e3989fbfee7c00c132c488c430310131ce2ac88
triggers:
  error_signatures:
  - Reduction or routing ties change after epilogue fusion
  keywords:
  - TileKernels
  - pre big fuse
  - topk gate
  - RoPE
  - RMSNorm
---

# TileKernels Ascend reduction, epilogue and routing SOP

| Template | Implement and check |
| --- | --- |
| Resident norm and quantization | Own a complete reduction group on one AIV. Stage `u=x+residual` if enabled and compute `r=rsqrt(mean(u*u)+eps)`, `y=u*r*gamma` with the source's dtype and compensated reciprocal. Retain `y` through per-token `1×32` MX quantization. Packed UE8M0 uses an `H%128==0` guard. Use absmax and the format cap (448 E4M3, 6 E2M1), minimum scale and the selected power-of-two rounding. Emit data and scale planes at exact strides and retain any requested BF16, residual or rstd store. |
| Stable TopK and routing | For `E<=384` FP32 expert scores, the standalone `topk_gate` scans one register grouping. Wider rows require ordered UB rescans after winner masking. Read `4*T*E` B and emit `8*T*K` B INT64 IDs. The fused gate instead computes `sqrt(softplus(logit))` with SIMD, then uses a SIMT warp/token for rank selection and normalization. Add bias in the selection view and gather weights from the unadjusted score view. Preserve ties, fixed/shared routes, masking, scaling and remap. Count valid routes separately from allocated rows `sum_e align_up(n_e,a)`. |
| mHC4 pre-fuse | Consume `[S,T,24]` FP32 mix and `[S,T]` FP32 square sum partials (`100*S*T` B). Reduce splits, derive inverse RMS, compute the compact mixes and Sinkhorn, and apply the 4-way pre-mix to hidden tiles. Emit `80*T+T*H*b_x` B. Use `B_T=16` and `B_H=min(gcd(H,512),256)` for BF16 (cap 128 for FP32). Test split chunks in `16,8,4,2,1` with divisibility, four outer versions, two partial versions and a two-stage hidden loop. At `H=4096,S=16` BF16, chunk 8 gives 201,312 B live payload. |
| RoPE | Fuse the register transform over even/odd pairs with the selected interleave and conjugation. Six operations per pair give `3*T*N*D` FLOPs for `N` heads. Read/write `T*N*D*b_x` B per direction and read `4*T*D` B coefficients plus positions if supplied. Per-row UB is `N*D*b_x+4*D` B before tiling and versions. Reject zero fitting rows before choosing a positive power-of-two tile. |

Bind `T.Persistent` and `T.annotate_buffer_versions` to explicit load→use→store→reuse lifetimes. Tail masks preserve reduction domains and prevent out-of-range stores. Split across owners only with a defined partial publication and ordered fold. An alias across phases needs a last-reader edge in the lowered binary.

## Source references

- [TileKernels `tile_kernels/quant/norm_forward_asc.py`](https://github.com/deepseek-ai/TileKernels/blob/HEAD/tile_kernels/quant/norm_forward_asc.py) · SHA-256 `e17704c40b63287ac0c889940e3989fbfee7c00c132c488c430310131ce2ac88`
- [TileKernels `tile_kernels/quant/per_token_cast_asc.py`](https://github.com/deepseek-ai/TileKernels/blob/HEAD/tile_kernels/quant/per_token_cast_asc.py) · SHA-256 `9f307237e6a4c6afca0f39acd3c1f8ca2d31bbd2bd3807b174835bc8396ad4aa`
- [TileKernels `tile_kernels/moe/topk_gate_asc.py`](https://github.com/deepseek-ai/TileKernels/blob/HEAD/tile_kernels/moe/topk_gate_asc.py) · SHA-256 `8cd03a8175dcb79b08caad7fe95648b421cfff9648ad9aa0114db2c1400fbd7a`
- [TileKernels `tile_kernels/moe/moe_topk_gate_forward_asc.py`](https://github.com/deepseek-ai/TileKernels/blob/HEAD/tile_kernels/moe/moe_topk_gate_forward_asc.py) · SHA-256 `eae19566ee6aba16d08d7b6eaaa19013f57791ebc7d7910e1f8bab345cdf92b2`
- [TileKernels `tile_kernels/mhc/pre_big_fuse_asc.py`](https://github.com/deepseek-ai/TileKernels/blob/HEAD/tile_kernels/mhc/pre_big_fuse_asc.py) · SHA-256 `65ab4144cf0b44d125ea15d0b9fe3e67a0d6dc5af133859b2365ea9b9ba7d99c`
- [TileKernels `tile_kernels/transform/rope_asc.py`](https://github.com/deepseek-ai/TileKernels/blob/HEAD/tile_kernels/transform/rope_asc.py) · SHA-256 `b3cb36044b2dd27f34c97af5d4309e2eb2b34cc27bea84af74213b2c815622f0`
