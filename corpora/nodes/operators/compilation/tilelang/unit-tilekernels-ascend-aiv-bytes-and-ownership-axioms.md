---
schema: mindie-graded-unit/1
revision: 1
id: unit-tilekernels-ascend-aiv-bytes-and-ownership-axioms
tier: L1
category: axiom
domain_path: compilation/tilelang
evidence_strength: software_contract
title: TileKernels Ascend AIV bytes and ownership invariants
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
- unit-ascend-a5-950-ub-l1-cube-vector-architecture-axioms
- unit-ascend-operator-roofline-and-four-view-measurement
provenance:
  source_type: source_audit
  source_locator: https://github.com/deepseek-ai/TileKernels/blob/HEAD/README.md
  source_digest: sha256:bfea5b391cd7febb3ec071b57c424d33b30bbb33e7f410cf542e26736b73f08d
triggers:
  error_signatures:
  - ACL 107000 or miscounted live buffer versions
  keywords:
  - TileKernels
  - TileLang
  - UB
  - SIMD
  - SIMT
---

# TileKernels Ascend AIV bytes and ownership invariants

The audited Ascend TileLang snapshot has 46 AIV JIT definitions, including two alternate mHC definitions outside public dispatch. These definitions contribute zero Cube FLOPs, P02 operand traffic, Fixpipe and fabric bytes. mHC pre-fuse receives GEMM partials as inputs. Attribute the contraction to the producer. The source targets Ascend 950 with CANN 9.3.0 or newer. Bind the selected built form before using hardware timing.

## UB and lane contracts on 950DT/9582

Peak UB is the largest per-phase sum of aligned distinct live allocations on an AIV. Include fixed weights, padding, co-live versions, scratch and compiler temporaries. Overlaid phases share backing only after the final reader. Physical UB is 262,144 B. The audited TileLang budgets are 253,952 B (248 KiB) SIMD, 221,184 B (216 KiB) SIMT and a recommended SIMT user budget of 212,992 B (208 KiB). A mixed binary inherits the selected SIMT contract. The modeled ACL 107000 warning window is `(221184,253952]` for SIMT. Reject above the selected cap, including sizes beyond that warning window. Match the actual compiler reserve and allocation report.

A 256 B SIMD register has 64 FP32 or 128 BF16 lanes. For `n` contiguous elements use `ceil(n/L)` issued vectors of `L` lanes and efficiency `n/(L*ceil(n/L))` when `n>0`. For `n=129` this gives 3 FP32 instructions versus 2 BF16 for an equivalent width operation. SIMT uses issued 32-lane warps and active-lane counts. P11 projects 105.6613 Gop/s/AIV for register FMA and 13.0979 Gop/s/AIV for UB-fed FMA on this preset. Apply those rates to the matching work class.

Count requested logical port bytes, aligned copy bytes, P05 residency and directional P01 DRAM service separately. A warm read still consumes its actual copy engine. For `J` equal row tiles and `C` active owners the slot-fill fraction is `J/(C*ceil(J/C))`. Track ragged work on the busiest actual owner. Law 1 combines these occupied service cuts, the coupled bus and evidenced launch/control scope.

## Source references

- [TileKernels `README.md`](https://github.com/deepseek-ai/TileKernels/blob/HEAD/README.md) · SHA-256 `bfea5b391cd7febb3ec071b57c424d33b30bbb33e7f410cf542e26736b73f08d`
- [TileKernels `tile_kernels/config.py`](https://github.com/deepseek-ai/TileKernels/blob/HEAD/tile_kernels/config.py) · SHA-256 `d081ab35dec0d1e949425405ffbacb9ca4797bc07062011f664a64ef7f03920f`
- [TileKernels `tile_kernels/mhc/pre_big_fuse_asc.py`](https://github.com/deepseek-ai/TileKernels/blob/HEAD/tile_kernels/mhc/pre_big_fuse_asc.py) · SHA-256 `65ab4144cf0b44d125ea15d0b9fe3e67a0d6dc5af133859b2365ea9b9ba7d99c`
