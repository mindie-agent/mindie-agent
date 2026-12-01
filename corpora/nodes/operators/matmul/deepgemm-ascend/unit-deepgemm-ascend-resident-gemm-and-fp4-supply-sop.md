---
schema: mindie-graded-unit/1
revision: 1
id: unit-deepgemm-ascend-resident-gemm-and-fp4-supply-sop
tier: L2
category: sop
domain_path: matmul/deepgemm-ascend
evidence_strength: software_contract
title: DeepGEMM Ascend resident GEMM and FP4 weight supply
conditions:
  op_family:
  - matmul
  - grouped_gemm
  - sparse_mqa
  soc:
  - Ascend950
  dtype:
  - bfloat16
  - fp8_e4m3fn
  - fp4_e2m1
inherits_from:
- unit-deepgemm-ascend-mx-scale-and-tile-axioms
provenance:
  source_type: source_audit
  source_locator: https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/HEAD/deep_gemm/include/deep_gemm/scheduler.hpp
  source_digest: sha256:641703344aff7b29e6beda6f949976fd45473b38ef77c88329248b22ed218391
  source_version: 0.1.6
triggers:
  error_signatures:
  - Grouped padding is wrong or AIC waits for mixed B supply
  keywords:
  - DeepGEMM-Ascend
  - resident GEMM
  - FP4 decode
  - XOR swizzle
---

# DeepGEMM Ascend resident GEMM and FP4 weight supply

## Form the persistent work list

For cumulative valid ends `p_e`, set `s_0=0` and `s_e=align_up(p_(e-1),256)` thereafter. Use `r_e=p_e-s_e` on the grouped axis, validate nonnegative intervals, and skip empty contractions. On M grouping distribute `ceil(r_e/16)` fractals across `ceil(r_e/256)` tiles, then subtract padding from the final valid tile. A 257-row expert has 144 and 113 valid rows. Assign output zero-fill through the next 256-row boundary to its epilogue. On K grouping use the aligned K start for both payload and scale addressing, preserve separate output planes, and honor the wrapper's empty-plane zero/accumulate behavior.

Give owner `c` linear tasks `c+j*C`, where `C` is the launched AIC count. In each complete 4×8 rectangle map local task `j` to `m=j%4`, `n=(j//4) XOR m`. Reverse complete N groups in odd complete M superrows. Interleave residual N groups without XOR and use row-major for the residual M rows. With equal-sized panels and complete cold retention, 64 requests for 12 distinct panels give `1-12/64=81.25%` ideal hits. Generate actual addressed requests after applying residency guards and replay against P05, including evictions and bypass.

For a cold expert and K divisible by 64, the weight and scale planes require `N*K*(b_w+1/32)` B with packed weight width `b_w` bytes per element. Equating this read-only service to useful Cube time gives `r_star=P_cube*(b_w+1/32)/(2*B_hbm)`. At 865.0752 TFLOP/s MX8 and 4 TB/s HBM, the ideal reference points are 111.51 rows for MX8 and 57.45 rows for mixed MX8×MX4. Recompute the cuts for actual wave occupancy, warm panels, decoder and drain service.

## Supply and retire mixed tiles

For MX8×MX4, stage packed B via MTE2 to AIV UB. Decode low/high nibbles with the FP4 lookup and interleave directly into E4M3 NZ. Each 256 packed bytes issues one register load, one shift, two gathers, one interleave and two 256 B stores. For a half-panel of `r×c`, reserve `r*c/2+(r+1)*c` B per UB slot. At `r=128,c=256`, five slots plus 256 B lookup backing total 247,296 B. Publish only valid rows through P04 UB→L1, keep scale movement separate and consume the expanded B with MX8 Cube. A second decoder requires the selected dual-AIV guard and shared MTE3 accounting.

Select direct Fixpipe→GM for the legal identity store. Use Fixpipe→assigned AIV→MTE3 otherwise, with backward credit after the final reader. For `v` drain cells charge `4*v` input and `b_dst*v` output bytes on one P03 event. Hold dtype, alpha, bias, accumulate semantics, zero-fill and quantized scales fixed when comparing paths. Test tight UB fit, residual groups and repeated use of each ring slot.

## Source references

- [DeepGEMM-Ascend `deep_gemm/include/deep_gemm/scheduler.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/HEAD/deep_gemm/include/deep_gemm/scheduler.hpp) · SHA-256 `641703344aff7b29e6beda6f949976fd45473b38ef77c88329248b22ed218391`
- [DeepGEMM-Ascend `deep_gemm/include/deep_gemm/fp8_dequant_gemm.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/HEAD/deep_gemm/include/deep_gemm/fp8_dequant_gemm.hpp) · SHA-256 `727235988245211bcd0927e9699cb22aea249cebf61b0775ee8becfb0dc599ae`
- [DeepGEMM-Ascend `deep_gemm/include/deep_gemm/epilogue.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/HEAD/deep_gemm/include/deep_gemm/epilogue.hpp) · SHA-256 `11a590647b6aee76effc87a29b43129d6bd85b62d5f9ba69bd50d4ee0618d74e`
