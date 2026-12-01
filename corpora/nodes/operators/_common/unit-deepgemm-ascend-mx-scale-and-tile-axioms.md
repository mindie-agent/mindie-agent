---
schema: mindie-graded-unit/1
revision: 1
id: unit-deepgemm-ascend-mx-scale-and-tile-axioms
tier: L1
category: axiom
domain_path: _common
evidence_strength: software_contract
title: DeepGEMM Ascend MX scales and tile invariants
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
- unit-ascend-a5-950-ub-l1-cube-vector-architecture-axioms
- unit-ascend-operator-roofline-and-four-view-measurement
provenance:
  source_type: source_audit
  source_locator: https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/HEAD/csrc/apis/layout.hpp
  source_digest: sha256:6f0de50e035764fb5a0f4ee3beadf9c423b5d724a0f53c1b0ab897f59b58308d
  source_version: 0.1.6
triggers:
  error_signatures:
  - Packed FP4 or scale bytes give incorrect tile work
  keywords:
  - DeepGEMM-Ascend
  - MXFP4
  - UE8M0
  - P02
---

# DeepGEMM Ascend MX scales and tile invariants

## Operand and accumulator contract

Native MX8×MX8 and MX4×MX4 use `asc_mmad_mx` with FP32 accumulation. E2M1 nibbles encode floating-point values, including signed zero. Decode them with the format table when expanding to E4M3. Integer sign extension or multiplying the raw nibble changes the operation. The MX scale granularity is 32 K elements. Two adjacent UE8M0 exponent bytes occupy one `int16` in the normalized MN-major scale plane. For `u` operand rows the plane contains `2*u*ceil(K/64)` B before stride padding. An already-packed view passes through only if the row stride and outer strides satisfy the layout guard. Charge the separate transform launch and the original/staged planes when packing is required.

P02 serves operands and scale copies with different shapes and rates. The source heuristic budgets 32 B/cycle for the scale feed and 256 B/cycle for ordinary operand traffic. These are selector assumptions to validate against the selected P02 mode. Native MX has zero standalone Vector scale multiplies and zero scale-related per-K Fixpipe drains. A CANN per-tile FP8 path with `1×128` activation and `128×128` weight scales uses a different contract. A path spilling FP32 K partials over a tile of `m*n` cells charges `4*m*n` B on each side of each spill before Vector scale/fold.

## Capacity and conservation

For `sAB` operand slots, `sSF` scale slots, and `w` K panels per scale chunk, account for `sAB*(A_panel+B_panel) + sSF*w*(Bm+Bn)*2*Bk/64` B of L1 for 64-aligned `Bk`, including actual alignment and reuse. Cap L1 at 512 KiB, L0A/B each at 64 KiB including both source operand slots, and L0C at 256 KiB including `4*Mmad*Nmad` B per live FP32 accumulator. A slot is free only after its last MTE1, MMAD, or Fixpipe reader. Apply the kernel-specific usable UB and flag capacities to mixed schedules.

A valid M-grouped expert contributes `2*M_g*N*K` useful FLOPs. Issued P06 work sums `2*m_i*n_i*k_i` over actual MMADs, including padded tails. Derive P01/P05 service from executed addresses. Test Law 1 with issued work, admitted directional DRAM bytes and the worst placed owner, so `l_star_us <= duration_us` at the same occurrence boundary.

## Source references

- [DeepGEMM-Ascend `csrc/apis/layout.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/HEAD/csrc/apis/layout.hpp) · SHA-256 `6f0de50e035764fb5a0f4ee3beadf9c423b5d724a0f53c1b0ab897f59b58308d`
- [DeepGEMM-Ascend `deep_gemm/include/deep_gemm/fp8_gemm.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/HEAD/deep_gemm/include/deep_gemm/fp8_gemm.hpp) · SHA-256 `a72e3607bc0c3681e488014f72f0e45ebad45041111bc1a3efad5224749a35af`
- [DeepGEMM-Ascend `csrc/jit_kernels/heuristics.hpp`](https://github.com/deepseek-ai/DeepGEMM-Ascend/blob/HEAD/csrc/jit_kernels/heuristics.hpp) · SHA-256 `6b57a4a4d978a437e27196ef9f3a60cba8f0d0e6bc4512a2a2c5f014175da2e4`
