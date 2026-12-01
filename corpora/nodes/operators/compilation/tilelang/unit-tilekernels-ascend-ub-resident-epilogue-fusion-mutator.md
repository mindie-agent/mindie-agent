---
schema: mindie-graded-unit/1
revision: 1
id: unit-tilekernels-ascend-ub-resident-epilogue-fusion-mutator
tier: L4
category: mutator
domain_path: compilation/tilelang
evidence_strength: hypothesis
title: TileKernels UB-resident epilogue fusion mutator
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
- unit-tilekernels-ascend-abi-precision-and-pipeline-verification-workflow
provenance:
  source_type: ablation_design
  source_locator: https://github.com/deepseek-ai/TileKernels/blob/HEAD/tile_kernels/quant/norm_forward_asc.py
  source_digest: sha256:e17704c40b63287ac0c889940e3989fbfee7c00c132c488c430310131ce2ac88
  experiment_status: not_run_source_only
triggers:
  error_signatures:
  - Fusion savings include an output still used by a caller
  keywords:
  - TileKernels
  - mHC4
  - norm quant
  - UB fusion
---

# TileKernels UB-resident epilogue fusion mutator

Run two single-factor pairs against decompositions with identical typed outputs. On AddRMSNorm→MX cast, remove one BF16 activation round-trip if no observer needs the intermediate. At `T=H=4096`, the cut is `4*T*H=67,108,864` logical B, about 67.1 MB. Keep residual, returned normalized BF16, scale planes and rstd when requested. A CANN fused AddRMSNorm+MX comparator may already remove the same cut. Match the actual baseline and operand alias contract.

On mHC4, ablate only the materialized normalized 24-way mix, 4-way pre-mix and 16-way pre-Sinkhorn affinity cuts that the baseline writes and rereads. Removing all three avoids `2*4*(24+4+16)=352` logical B/token. Preserve the upstream `100*S*T` B partial reads when they cross GM, reduction order, output mixes and final activation. Repeat on split chunks adjacent to the UB fit boundary. Require unchanged numerical behavior against the paired oracle for RMS, quantization and ordered Sinkhorn under predeclared tolerances.

Before timing, prove common ownership or schedule the required boundary, preserve last-reader release, and compare compiler UB to the applicable 216/248 KiB cap. Falsify the byte claim if a store/reload remains or the cut was absent. Falsify the latency hypothesis if a legal, byte-conserving candidate loses paired drained P50 parity. Report P50/P95, P04 writeback and admitted DRAM deltas for separate cold/warm strata, and check Law 1. The hypotheses have source-only status.

## Source references

- [TileKernels `tile_kernels/quant/norm_forward_asc.py`](https://github.com/deepseek-ai/TileKernels/blob/HEAD/tile_kernels/quant/norm_forward_asc.py) · SHA-256 `e17704c40b63287ac0c889940e3989fbfee7c00c132c488c430310131ce2ac88`
- [TileKernels `tile_kernels/mhc/pre_big_fuse_asc.py`](https://github.com/deepseek-ai/TileKernels/blob/HEAD/tile_kernels/mhc/pre_big_fuse_asc.py) · SHA-256 `65ab4144cf0b44d125ea15d0b9fe3e67a0d6dc5af133859b2365ea9b9ba7d99c`
- [TileKernels `tile_kernels/mhc/sinkhorn_asc.py`](https://github.com/deepseek-ai/TileKernels/blob/HEAD/tile_kernels/mhc/sinkhorn_asc.py) · SHA-256 `d820140532211c7403529abdcd2bcfa289ff4643445243f10fb054083d0c436e`
