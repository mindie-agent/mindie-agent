/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MindIE is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

/* Clean-room Ascend A5 Cube / MX8 / MX4 tile pipeline primitive header.
 *
 * [Role]
 *   Express deterministic, zero-heap Cube tile pipelines (explicit FSM lowering
 *   for device compiler compatibility without C++20 coroutine heap frames)
 *   spanning:
 *     1) Single-tile BF16 MMA
 *     2) Multi-K FP32 L0C accumulation
 *     3) M / N / K unaligned tail blocks with zero-padded out-of-bounds lanes
 *     4) MXFP8 (E4M3FN + per-row per-group-32 UE8M0) and
 *        MXFP4 (E2M1 packed low-nibble-first + per-row per-group-32 UE8M0)
 *   with explicit FRACTAL_ZN / FRACTAL_NZ coordinate transforms verifiable via
 *   unit basis vectors and per-row per-group distinct scales.
 * [Invariants]
 *   - Reuses a5_tile_primitives.hpp SramBudget, PipeEventRing, Layout3Tuple,
 *     mx_e2m1_bias_scale_byte, and DroppablePipeGuard (zero proprietary CANN headers).
 *   - Zero dynamic allocation; compiles cleanly on host g++/clang++ and bisheng.
 */

#ifndef MINDIE_KERNEL_NATIVE_A5_CUBE_COROUTINE_HPP_
#define MINDIE_KERNEL_NATIVE_A5_CUBE_COROUTINE_HPP_

#include <stddef.h>
#include <stdint.h>

#include "a5_tile_primitives.hpp"
#include "schedule_skeletons.hpp"

namespace mindie_kernel {
namespace a5 {

// Explicit FSM is used instead of C++20 heap-allocated coroutine frames so
// bare-metal --cce-aicore-only bisheng compiles deterministically with zero heap.
inline constexpr bool kCubeUsesExplicitFsm = true;

// Explicitly distinguishes deterministic scalar/FSM arithmetic reference paths
// from target-native AIC Cube MMA + Fixpipe hardware execution paths (R40).
enum class ExecutionPathKind : uint8_t {
    SCALAR_FSM_REFERENCE = 0,
    TARGET_NATIVE_AIC_CUBE = 1,
};

struct CubePathDescriptor {
    ExecutionPathKind path_kind = ExecutionPathKind::SCALAR_FSM_REFERENCE;
    bool issues_hardware_aic_mma = false;
    bool issues_hardware_fixpipe = false;
};

inline constexpr CubePathDescriptor kScalarCubeReferenceDescriptor{
    ExecutionPathKind::SCALAR_FSM_REFERENCE,
    false,
    false,
};

enum class CubeDType : uint8_t {
    BF16 = 0,
    MXFP8_E4M3 = 1,
    MXFP4_E2M1 = 2,
};

enum class FractalFormat : uint8_t {
    FRACTAL_ZN = 0,  // (K/c0, M/16, 16, c0) -> A operand in L0A
    FRACTAL_NZ = 1,  // (N/16, K/c0, 16, c0) or (N/16, M/16, 16, 16)
};

enum class NibbleOrder : uint8_t {
    LOW_NIBBLE_FIRST = 0,  // bits[3:0] = even k, bits[7:4] = odd k
};

enum class CubeRoundingPoint : uint8_t {
    FP32_ACCUM_ROUND_AT_EPILOGUE = 0,
};

struct CubeTileContract {
    CubeDType dtype = CubeDType::BF16;
    FractalFormat layout_a = FractalFormat::FRACTAL_ZN;
    FractalFormat layout_b = FractalFormat::FRACTAL_NZ;
    bool trans_a = false;
    bool trans_b = true;
    uint32_t m_tile = 16U;
    uint32_t n_tile = 16U;
    uint32_t k_tile = 16U;
    uint32_t c0_elems = 16U;
    uint32_t group_size = 32U;
    uint32_t l1_stages = 2U;
    uint32_t l0_stages = 2U;
    NibbleOrder nibble_order = NibbleOrder::LOW_NIBBLE_FIRST;
    CubeRoundingPoint rounding_point = CubeRoundingPoint::FP32_ACCUM_ROUND_AT_EPILOGUE;

    MINDIE_DEVICE_INLINE constexpr uint64_t l1_bytes_required() const {
        const uint64_t bits = (dtype == CubeDType::BF16) ? 16ULL
                              : (dtype == CubeDType::MXFP8_E4M3 ? 8ULL : 4ULL);
        const uint64_t a_bytes = ceil_div_u64(static_cast<uint64_t>(m_tile) * k_tile * bits, 8ULL);
        const uint64_t b_bytes = ceil_div_u64(static_cast<uint64_t>(n_tile) * k_tile * bits, 8ULL);
        const uint64_t scale_bytes =
            (dtype == CubeDType::BF16)
                ? 0ULL
                : (static_cast<uint64_t>(m_tile) + static_cast<uint64_t>(n_tile)) *
                      mx_scale_groups(k_tile, group_size);
        return (a_bytes + b_bytes + scale_bytes) * static_cast<uint64_t>(l1_stages);
    }

    MINDIE_DEVICE_INLINE constexpr uint64_t l0a_bytes_required() const {
        const uint64_t bits = (dtype == CubeDType::BF16) ? 16ULL
                              : (dtype == CubeDType::MXFP8_E4M3 ? 8ULL : 4ULL);
        return ceil_div_u64(static_cast<uint64_t>(m_tile) * k_tile * bits, 8ULL) *
               static_cast<uint64_t>(l0_stages);
    }

    MINDIE_DEVICE_INLINE constexpr uint64_t l0b_bytes_required() const {
        const uint64_t bits = (dtype == CubeDType::BF16) ? 16ULL
                              : (dtype == CubeDType::MXFP8_E4M3 ? 8ULL : 4ULL);
        return ceil_div_u64(static_cast<uint64_t>(n_tile) * k_tile * bits, 8ULL) *
               static_cast<uint64_t>(l0_stages);
    }

    MINDIE_DEVICE_INLINE constexpr uint64_t l0c_bytes_required() const {
        return static_cast<uint64_t>(m_tile) * static_cast<uint64_t>(n_tile) * sizeof(float);
    }

    MINDIE_DEVICE_INLINE constexpr bool fits_profile(const ArchProfile& prof) const {
        return sram_budget_fits(
            prof,
            0ULL,
            l1_bytes_required(),
            l0a_bytes_required(),
            l0b_bytes_required(),
            l0c_bytes_required()
        );
    }
};

// ---------------------------------------------------------------------------
// Deterministic Numeric Decoders (Zero Host <cmath>, Bit-Exact Across Host/Device)
// ---------------------------------------------------------------------------
MINDIE_DEVICE_INLINE float u32_bits_to_f32(uint32_t bits) {
    float out = 0.0F;
    const uint8_t* src = reinterpret_cast<const uint8_t*>(&bits);
    uint8_t* dst = reinterpret_cast<uint8_t*>(&out);
    for (uint32_t i = 0U; i < 4U; ++i) {
        dst[i] = src[i];
    }
    return out;
}

MINDIE_DEVICE_INLINE uint32_t f32_to_u32_bits(float v) {
    uint32_t out = 0U;
    const uint8_t* src = reinterpret_cast<const uint8_t*>(&v);
    uint8_t* dst = reinterpret_cast<uint8_t*>(&out);
    for (uint32_t i = 0U; i < 4U; ++i) {
        dst[i] = src[i];
    }
    return out;
}

MINDIE_DEVICE_INLINE uint16_t f32_to_bf16_rne(float v) {
    const uint32_t bits = f32_to_u32_bits(v);
    if ((bits & 0x7FFFFFFFU) > 0x7F800000U) {
        // Canonical quiet NaN
        return static_cast<uint16_t>((bits >> 16U) | 0x0040U);
    }
    const uint32_t lsb = (bits >> 16U) & 1U;
    const uint32_t rounded = bits + (0x7FFFU + lsb);
    return static_cast<uint16_t>(rounded >> 16U);
}

MINDIE_DEVICE_INLINE float bf16_to_f32(uint16_t bf16) {
    return u32_bits_to_f32(static_cast<uint32_t>(bf16) << 16U);
}

// UE8M0 microscaling exponent byte -> float power of two (2^(e - 127), 255 -> NaN).
MINDIE_DEVICE_INLINE float ue8m0_to_f32(uint8_t exp_byte) {
    if (exp_byte == 255U) {
        return u32_bits_to_f32(0x7FC00000U);
    }
    if (exp_byte == 0U) {
        // Subnormal 2^-127 = 2^-126 * 0.5 -> FP32 bit pattern 0x00400000
        return u32_bits_to_f32(0x00400000U);
    }
    return u32_bits_to_f32(static_cast<uint32_t>(exp_byte) << 23U);
}

// OCP FP8 E4M3FN decoder (1 sign, 4 exp bias=7, 3 mantissa; 0x7F/0xFF -> NaN, no Inf).
MINDIE_DEVICE_INLINE float fp8_e4m3fn_to_f32(uint8_t code) {
    const uint32_t sign = (static_cast<uint32_t>(code) >> 7U) & 1U;
    const uint32_t exp = (static_cast<uint32_t>(code) >> 3U) & 0xFU;
    const uint32_t mant = static_cast<uint32_t>(code) & 0x7U;
    if (exp == 0xFU && mant == 0x7U) {
        return u32_bits_to_f32(0x7FC00000U);
    }
    float mag = 0.0F;
    if (exp == 0U) {
        // Subnormal: mant * 2^-9
        mag = static_cast<float>(mant) * u32_bits_to_f32(static_cast<uint32_t>(127U - 9U) << 23U);
    } else {
        const uint32_t f32_exp = (exp + (127U - 7U)) & 0xFFU;
        const uint32_t f32_mant = mant << 20U;
        mag = u32_bits_to_f32((f32_exp << 23U) | f32_mant);
    }
    return sign ? -mag : mag;
}

// OCP FP4 E2M1 decoder (4-bit nibble: 1 sign, 2 exp bias=1, 1 mantissa).
MINDIE_DEVICE_INLINE constexpr float fp4_e2m1_to_f32(uint8_t nibble) {
    constexpr float kLut[8] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
    const uint8_t code = nibble & 0xFU;
    const float mag = kLut[code & 0x7U];
    return (code & 0x8U) != 0U ? -mag : mag;
}

MINDIE_DEVICE_INLINE constexpr uint8_t pack_mxfp4_pair(uint8_t even_nib, uint8_t odd_nib) {
    return static_cast<uint8_t>((even_nib & 0xFU) | ((odd_nib & 0xFU) << 4U));
}

MINDIE_DEVICE_INLINE constexpr void unpack_mxfp4_pair(uint8_t packed, uint8_t* out_even, uint8_t* out_odd) {
    if (out_even) {
        *out_even = static_cast<uint8_t>(packed & 0xFU);
    }
    if (out_odd) {
        *out_odd = static_cast<uint8_t>((packed >> 4U) & 0xFU);
    }
}

// ---------------------------------------------------------------------------
// Fractal Layout Coordinate Mapping (ZN for L0A, NZ for L0B/L0C)
// ---------------------------------------------------------------------------
// FRACTAL_ZN: logical [m, k] in [M_pad, K_pad] -> (k/c0, m/16, m%16, k%c0)
MINDIE_DEVICE_INLINE constexpr uint64_t fractal_zn_index(
    uint32_t m,
    uint32_t k,
    uint32_t m_pad,
    uint32_t c0 = 16U
) {
    const uint64_t m_blocks = static_cast<uint64_t>(m_pad / 16U);
    const uint64_t k1 = static_cast<uint64_t>(k / c0);
    const uint64_t k0 = static_cast<uint64_t>(k % c0);
    const uint64_t m1 = static_cast<uint64_t>(m / 16U);
    const uint64_t m0 = static_cast<uint64_t>(m % 16U);
    return ((k1 * m_blocks + m1) * 16ULL + m0) * static_cast<uint64_t>(c0) + k0;
}

// FRACTAL_NZ (for B[n, k] transposed as [k, n] or C[m, n]):
// logical [row, col] -> (col/c0, row/16, row%16, col%c0)
MINDIE_DEVICE_INLINE constexpr uint64_t fractal_nz_index(
    uint32_t row,
    uint32_t col,
    uint32_t row_pad,
    uint32_t c0 = 16U
) {
    const uint64_t r_blocks = static_cast<uint64_t>(row_pad / 16U);
    const uint64_t c1 = static_cast<uint64_t>(col / c0);
    const uint64_t c0_idx = static_cast<uint64_t>(col % c0);
    const uint64_t r1 = static_cast<uint64_t>(row / 16U);
    const uint64_t r0 = static_cast<uint64_t>(row % 16U);
    return ((c1 * r_blocks + r1) * 16ULL + r0) * static_cast<uint64_t>(c0) + c0_idx;
}

// Pack logical row-major BF16 A[m_valid, k_valid] into zero-padded FRACTAL_ZN [m_pad, k_pad].
MINDIE_DEVICE_INLINE void pack_bf16_to_fractal_zn(
    const uint16_t* src_row_major,
    uint32_t src_ld_k,
    uint32_t m_valid,
    uint32_t k_valid,
    uint32_t m_pad,
    uint32_t k_pad,
    uint16_t* dst_zn,
    uint32_t c0 = 16U
) {
    const uint64_t total = static_cast<uint64_t>(m_pad) * static_cast<uint64_t>(k_pad);
    for (uint64_t i = 0ULL; i < total; ++i) {
        dst_zn[i] = 0U;
    }
    for (uint32_t m = 0U; m < m_valid && m < m_pad; ++m) {
        for (uint32_t k = 0U; k < k_valid && k < k_pad; ++k) {
            dst_zn[fractal_zn_index(m, k, m_pad, c0)] =
                src_row_major[static_cast<uint64_t>(m) * src_ld_k + k];
        }
    }
}

// Pack logical B[n_valid, k_valid] (RHS row-major per output column n) into FRACTAL_NZ [k_pad, n_pad].
MINDIE_DEVICE_INLINE void pack_bf16_rhs_to_fractal_nz(
    const uint16_t* src_nk_row_major,
    uint32_t src_ld_k,
    uint32_t n_valid,
    uint32_t k_valid,
    uint32_t n_pad,
    uint32_t k_pad,
    uint16_t* dst_nz,
    uint32_t c0 = 16U
) {
    const uint64_t total = static_cast<uint64_t>(k_pad) * static_cast<uint64_t>(n_pad);
    for (uint64_t i = 0ULL; i < total; ++i) {
        dst_nz[i] = 0U;
    }
    for (uint32_t n = 0U; n < n_valid && n < n_pad; ++n) {
        for (uint32_t k = 0U; k < k_valid && k < k_pad; ++k) {
            dst_nz[fractal_nz_index(k, n, k_pad, c0)] =
                src_nk_row_major[static_cast<uint64_t>(n) * src_ld_k + k];
        }
    }
}

// ---------------------------------------------------------------------------
// Explicit Zero-Heap Cube Pipeline FSM (Replaces Heap C++20 Coroutines)
// ---------------------------------------------------------------------------
enum class CubeFsmState : uint8_t {
    IDLE = 0,
    PROLOGUE_L1 = 1,
    STEADY_L0_MMA = 2,
    EPILOGUE_FIXPIPE = 3,
    DONE = 4,
};

struct CubePipelineFsm {
    static constexpr bool kExplicitFsm = kCubeUsesExplicitFsm;

    CubeFsmState state = CubeFsmState::IDLE;
    ExecutionPathKind execution_path = ExecutionPathKind::SCALAR_FSM_REFERENCE;
    uint32_t total_k_steps = 0U;
    uint32_t k_loaded = 0U;
    uint32_t k_computed = 0U;
    PipeEventRing<2U> l1_ring{};
    PipeEventRing<2U> l0_ring{};
    uint32_t mte2_ops = 0U;
    uint32_t cube_ops = 0U;
    uint32_t fixpipe_ops = 0U;

    MINDIE_DEVICE_INLINE constexpr void reset(
        uint32_t k_steps,
        ExecutionPathKind path = ExecutionPathKind::SCALAR_FSM_REFERENCE
    ) {
        state = (k_steps == 0U) ? CubeFsmState::DONE : CubeFsmState::PROLOGUE_L1;
        execution_path = path;
        total_k_steps = k_steps;
        k_loaded = 0U;
        k_computed = 0U;
        l1_ring = PipeEventRing<2U>{};
        l0_ring = PipeEventRing<2U>{};
        mte2_ops = 0U;
        cube_ops = 0U;
        fixpipe_ops = 0U;
    }

    MINDIE_DEVICE_INLINE constexpr bool finished() const {
        return state == CubeFsmState::DONE;
    }

    // Never allow scalar/FSM reference execution to claim native hardware AIC Cube MMA!
    MINDIE_DEVICE_INLINE constexpr bool can_claim_hardware_aic_mma() const {
        return execution_path == ExecutionPathKind::TARGET_NATIVE_AIC_CUBE &&
               finished() && cube_ops > 0U && fixpipe_ops > 0U;
    }

    template <typename LoadL1Fn, typename MmaStepFn, typename FixpipeFn>
    MINDIE_DEVICE_INLINE void step(
        [[maybe_unused]] LoadL1Fn&& load_l1_step,
        [[maybe_unused]] MmaStepFn&& mma_step,
        [[maybe_unused]] FixpipeFn&& fixpipe_epilogue
    ) {
        if (state == CubeFsmState::DONE || state == CubeFsmState::IDLE) {
            return;
        }
        if (state == CubeFsmState::PROLOGUE_L1) {
            [[maybe_unused]] const uint32_t slot = l1_ring.produce_slot();
            MINDIE_IF_PIPE_MTE2(load_l1_step(0U, slot); ++mte2_ops);
            l1_ring.advance_produce();
            k_loaded = 1U;
            state = CubeFsmState::STEADY_L0_MMA;
            return;
        }
        if (state == CubeFsmState::STEADY_L0_MMA) {
            // Prefetch next K tile into alternate L1 double-buffer slot while computing current K tile.
            if (k_loaded < total_k_steps) {
                [[maybe_unused]] const uint32_t next_slot = l1_ring.produce_slot();
                MINDIE_IF_PIPE_MTE2(load_l1_step(k_loaded, next_slot); ++mte2_ops);
                l1_ring.advance_produce();
                ++k_loaded;
            }
            [[maybe_unused]] const uint32_t consume_l1_slot = l1_ring.consume_slot();
            [[maybe_unused]] const uint32_t l0_slot = l0_ring.produce_slot();
            l0_ring.advance_produce();
            [[maybe_unused]] const bool init_acc = (k_computed == 0U);
            MINDIE_IF_PIPE_CUBE(mma_step(k_computed, consume_l1_slot, l0_slot, init_acc); ++cube_ops);
            l0_ring.advance_consume();
            l1_ring.advance_consume();
            ++k_computed;
            if (k_computed >= total_k_steps) {
                state = CubeFsmState::EPILOGUE_FIXPIPE;
            }
            return;
        }
        if (state == CubeFsmState::EPILOGUE_FIXPIPE) {
            MINDIE_IF_PIPE_FIXPIPE(fixpipe_epilogue(); ++fixpipe_ops);
            state = CubeFsmState::DONE;
        }
    }

    template <typename LoadL1Fn, typename MmaStepFn, typename FixpipeFn>
    MINDIE_DEVICE_INLINE void run_to_completion(
        uint32_t k_steps,
        LoadL1Fn&& load_l1_step,
        MmaStepFn&& mma_step,
        FixpipeFn&& fixpipe_epilogue
    ) {
        reset(k_steps);
        while (!finished()) {
            step(load_l1_step, mma_step, fixpipe_epilogue);
        }
    }
};

// ---------------------------------------------------------------------------
// Arithmetic & FSM Reference MMA Primitives (ExecutionPathKind::SCALAR_FSM_REFERENCE)
// NOTE (R40): These functions implement deterministic scalar reference arithmetic
// over FRACTAL_ZN / FRACTAL_NZ layouts, tail padding, and UE8M0 microscaling.
// They validate mathematical parity and FSM scheduling; they do NOT issue native
// Ascend AIC Cube MMA or Fixpipe hardware instructions (target-native Cube
// hardware verification uses compiled TileLang / AscendC Cube kernels with real
// PipeUtilization aic_mac_ratio & aic_fixpipe_ratio counters).
// ---------------------------------------------------------------------------
MINDIE_DEVICE_INLINE void cube_mma_fractal_bf16_tile(
    const uint16_t* a_zn,
    const uint16_t* b_nz,
    float* c_l0c_row_major,
    uint32_t m_pad,
    uint32_t n_pad,
    uint32_t k_pad,
    bool init_acc,
    uint32_t c0 = 16U
) {
    for (uint32_t m = 0U; m < m_pad; ++m) {
        for (uint32_t n = 0U; n < n_pad; ++n) {
            float acc = init_acc ? 0.0F : c_l0c_row_major[static_cast<uint64_t>(m) * n_pad + n];
            for (uint32_t k = 0U; k < k_pad; ++k) {
                const float av = bf16_to_f32(a_zn[fractal_zn_index(m, k, m_pad, c0)]);
                const float bv = bf16_to_f32(b_nz[fractal_nz_index(k, n, k_pad, c0)]);
                acc += av * bv;
            }
            c_l0c_row_major[static_cast<uint64_t>(m) * n_pad + n] = acc;
        }
    }
}

// Multi-K BF16 GEMM with M/N/K tail handling via CubePipelineFsm.
// A is [m_dim, k_dim] BF16 row-major; B is [n_dim, k_dim] BF16 row-major (trans_b=true).
// Scratch l1_a[2] has m_pad*k_tile elems per slot; l1_b[2] has k_tile*n_pad elems per slot;
// c_l0c has m_pad*n_pad FP32 elems.
MINDIE_DEVICE_INLINE CubePipelineFsm run_cube_bf16_tile_fsm(
    const uint16_t* a_gm,
    const uint16_t* b_gm,
    float* out_gm,
    uint16_t* l1_a_slot0,
    uint16_t* l1_a_slot1,
    uint16_t* l1_b_slot0,
    uint16_t* l1_b_slot1,
    float* c_l0c,
    uint32_t m0,
    uint32_t n0,
    uint32_t m_dim,
    uint32_t n_dim,
    uint32_t k_dim,
    uint32_t bm,
    uint32_t bn,
    uint32_t bk
) {
    CubePipelineFsm fsm;
    if (m0 >= m_dim || n0 >= n_dim || k_dim == 0U || bm == 0U || bn == 0U || bk == 0U) {
        fsm.reset(0U);
        return fsm;
    }
    const uint32_t m_valid = (m_dim - m0) < bm ? (m_dim - m0) : bm;
    const uint32_t n_valid = (n_dim - n0) < bn ? (n_dim - n0) : bn;
    const uint32_t k_steps = static_cast<uint32_t>(ceil_div_u64(k_dim, bk));
    uint16_t* l1_a[2] = {l1_a_slot0, l1_a_slot1};
    uint16_t* l1_b[2] = {l1_b_slot0, l1_b_slot1};

    // Pre-zero L0C when CUBE pipe is dropped so Fixpipe never reads uninitialized L0C!
    if constexpr (!kPipeEnabledCube) {
        const uint64_t c_elems = static_cast<uint64_t>(bm) * static_cast<uint64_t>(bn);
        for (uint64_t i = 0ULL; i < c_elems; ++i) {
            c_l0c[i] = 0.0F;
        }
    }
    // Pre-zero L1 slots when MTE2 pipe is dropped so Cube never reads uninitialized L1!
    if constexpr (!kPipeEnabledMte2) {
        const uint64_t a_elems = static_cast<uint64_t>(bm) * static_cast<uint64_t>(bk);
        const uint64_t b_elems = static_cast<uint64_t>(bk) * static_cast<uint64_t>(bn);
        for (uint32_t s = 0U; s < 2U; ++s) {
            for (uint64_t i = 0ULL; i < a_elems; ++i) {
                l1_a[s][i] = 0U;
            }
            for (uint64_t i = 0ULL; i < b_elems; ++i) {
                l1_b[s][i] = 0U;
            }
        }
    }

    struct Bf16StageLoadFn {
        const uint16_t* a_gm;
        const uint16_t* b_gm;
        uint16_t* l1_a0;
        uint16_t* l1_a1;
        uint16_t* l1_b0;
        uint16_t* l1_b1;
        uint32_t m0;
        uint32_t n0;
        uint32_t m_valid;
        uint32_t n_valid;
        uint32_t k_dim;
        uint32_t bm;
        uint32_t bn;
        uint32_t bk;

        MINDIE_DEVICE_INLINE void operator()(uint32_t k_idx, uint32_t l1_slot) const {
            const uint32_t k0 = k_idx * bk;
            const uint32_t k_valid = (k_dim - k0) < bk ? (k_dim - k0) : bk;
            uint16_t* dst_a = (l1_slot == 0U) ? l1_a0 : l1_a1;
            uint16_t* dst_b = (l1_slot == 0U) ? l1_b0 : l1_b1;
            pack_bf16_to_fractal_zn(
                a_gm + static_cast<uint64_t>(m0) * k_dim + k0,
                k_dim,
                m_valid,
                k_valid,
                bm,
                bk,
                dst_a
            );
            pack_bf16_rhs_to_fractal_nz(
                b_gm + static_cast<uint64_t>(n0) * k_dim + k0,
                k_dim,
                n_valid,
                k_valid,
                bn,
                bk,
                dst_b
            );
        }
    };

    struct Bf16StageMmaFn {
        uint16_t* l1_a0;
        uint16_t* l1_a1;
        uint16_t* l1_b0;
        uint16_t* l1_b1;
        float* c_l0c;
        uint32_t bm;
        uint32_t bn;
        uint32_t bk;

        MINDIE_DEVICE_INLINE void operator()(
            uint32_t /*k_idx*/,
            uint32_t l1_slot,
            uint32_t /*l0_slot*/,
            bool init_acc
        ) const {
            const uint16_t* src_a = (l1_slot == 0U) ? l1_a0 : l1_a1;
            const uint16_t* src_b = (l1_slot == 0U) ? l1_b0 : l1_b1;
            cube_mma_fractal_bf16_tile(src_a, src_b, c_l0c, bm, bn, bk, init_acc);
        }
    };

    struct Bf16StageFixpipeFn {
        const float* c_l0c;
        float* out_gm;
        uint32_t m0;
        uint32_t n0;
        uint32_t m_valid;
        uint32_t n_valid;
        uint32_t n_dim;
        uint32_t bn;

        MINDIE_DEVICE_INLINE void operator()() const {
            for (uint32_t m = 0U; m < m_valid; ++m) {
                for (uint32_t n = 0U; n < n_valid; ++n) {
                    out_gm[static_cast<uint64_t>(m0 + m) * n_dim + (n0 + n)] =
                        c_l0c[static_cast<uint64_t>(m) * bn + n];
                }
            }
        }
    };

    const Bf16StageLoadFn stage_load{
        a_gm, b_gm, l1_a[0], l1_a[1], l1_b[0], l1_b[1], m0, n0, m_valid, n_valid, k_dim, bm, bn, bk
    };
    const Bf16StageMmaFn stage_mma{l1_a[0], l1_a[1], l1_b[0], l1_b[1], c_l0c, bm, bn, bk};
    const Bf16StageFixpipeFn stage_fixpipe{c_l0c, out_gm, m0, n0, m_valid, n_valid, n_dim, bn};
    fsm.run_to_completion(k_steps, stage_load, stage_mma, stage_fixpipe);
    fsm.execution_path = ExecutionPathKind::SCALAR_FSM_REFERENCE;
    return fsm;
}

// Explicit reference-path aliases clarifying scalar/FSM verification semantics (R40).
MINDIE_DEVICE_INLINE void cube_mma_fractal_bf16_reference(
    const uint16_t* a_zn,
    const uint16_t* b_nz,
    float* c_l0c_row_major,
    uint32_t m_pad,
    uint32_t n_pad,
    uint32_t k_pad,
    bool init_acc,
    uint32_t c0 = 16U
) {
    cube_mma_fractal_bf16_tile(a_zn, b_nz, c_l0c_row_major, m_pad, n_pad, k_pad, init_acc, c0);
}

MINDIE_DEVICE_INLINE CubePipelineFsm run_cube_bf16_fsm_reference(
    const uint16_t* a_gm,
    const uint16_t* b_gm,
    float* out_gm,
    uint16_t* l1_a_slot0,
    uint16_t* l1_a_slot1,
    uint16_t* l1_b_slot0,
    uint16_t* l1_b_slot1,
    float* c_l0c,
    uint32_t m0,
    uint32_t n0,
    uint32_t m_dim,
    uint32_t n_dim,
    uint32_t k_dim,
    uint32_t bm,
    uint32_t bn,
    uint32_t bk
) {
    return run_cube_bf16_tile_fsm(
        a_gm, b_gm, out_gm, l1_a_slot0, l1_a_slot1, l1_b_slot0, l1_b_slot1, c_l0c,
        m0, n0, m_dim, n_dim, k_dim, bm, bn, bk
    );
}

// MXFP8 (E4M3FN + per-row per-group-32 UE8M0) MMA with strict M/N/K tail-group guards.
MINDIE_DEVICE_INLINE bool cube_mma_mx8_tile(
    const uint8_t* a_fp8,
    const uint8_t* scale_a_ue8m0,
    const uint8_t* b_fp8,
    const uint8_t* scale_b_ue8m0,
    float* out_fp32,
    uint32_t m_dim,
    uint32_t n_dim,
    uint32_t k_dim,
    uint32_t group_size = 32U
) {
    if (!a_fp8 || !scale_a_ue8m0 || !b_fp8 || !scale_b_ue8m0 || !out_fp32 || group_size == 0U) {
        return false;
    }
    const uint32_t num_groups = static_cast<uint32_t>(mx_scale_groups(k_dim, group_size));
    for (uint32_t m = 0U; m < m_dim; ++m) {
        for (uint32_t n = 0U; n < n_dim; ++n) {
            float acc = 0.0F;
            for (uint32_t g = 0U; g < num_groups; ++g) {
                const uint32_t k_start = g * group_size;
                const uint32_t k_rem = k_dim - k_start;
                const uint32_t k_span = k_rem < group_size ? k_rem : group_size;
                const float sa = ue8m0_to_f32(scale_a_ue8m0[static_cast<uint64_t>(m) * num_groups + g]);
                const float sb = ue8m0_to_f32(scale_b_ue8m0[static_cast<uint64_t>(n) * num_groups + g]);
                float gdot = 0.0F;
                for (uint32_t dk = 0U; dk < k_span; ++dk) {
                    const uint32_t k = k_start + dk;
                    const float av = fp8_e4m3fn_to_f32(a_fp8[static_cast<uint64_t>(m) * k_dim + k]);
                    const float bv = fp8_e4m3fn_to_f32(b_fp8[static_cast<uint64_t>(n) * k_dim + k]);
                    gdot += av * bv;
                }
                acc += gdot * (sa * sb);
            }
            out_fp32[static_cast<uint64_t>(m) * n_dim + n] = acc;
        }
    }
    return true;
}

// MXFP4 (E2M1 packed 2-per-byte low-nibble-first + per-row per-group-32 UE8M0) MMA.
// Row stride in bytes is ceil_div(k_dim, 2) (odd K safely ignores high nibble of final byte!).
MINDIE_DEVICE_INLINE bool cube_mma_mx4_tile(
    const uint8_t* a_packed_fp4,
    const uint8_t* scale_a_ue8m0,
    const uint8_t* b_packed_fp4,
    const uint8_t* scale_b_ue8m0,
    float* out_fp32,
    uint32_t m_dim,
    uint32_t n_dim,
    uint32_t k_dim,
    uint32_t group_size = 32U
) {
    if (!a_packed_fp4 || !scale_a_ue8m0 || !b_packed_fp4 || !scale_b_ue8m0 || !out_fp32 || group_size == 0U) {
        return false;
    }
    const uint32_t num_groups = static_cast<uint32_t>(mx_scale_groups(k_dim, group_size));
    const uint64_t k_packed_bytes = ceil_div_u64(k_dim, 2ULL);
    for (uint32_t m = 0U; m < m_dim; ++m) {
        for (uint32_t n = 0U; n < n_dim; ++n) {
            float acc = 0.0F;
            for (uint32_t g = 0U; g < num_groups; ++g) {
                const uint32_t k_start = g * group_size;
                const uint32_t k_rem = k_dim - k_start;
                const uint32_t k_span = k_rem < group_size ? k_rem : group_size;
                uint8_t sa_checked = 0U;
                uint8_t sb_checked = 0U;
                if (!mx_e2m1_bias_scale_byte(scale_a_ue8m0[static_cast<uint64_t>(m) * num_groups + g], &sa_checked) ||
                    !mx_e2m1_bias_scale_byte(scale_b_ue8m0[static_cast<uint64_t>(n) * num_groups + g], &sb_checked)) {
                    return false;
                }
                const float sa = ue8m0_to_f32(scale_a_ue8m0[static_cast<uint64_t>(m) * num_groups + g]);
                const float sb = ue8m0_to_f32(scale_b_ue8m0[static_cast<uint64_t>(n) * num_groups + g]);
                float gdot = 0.0F;
                for (uint32_t dk = 0U; dk < k_span; ++dk) {
                    const uint32_t k = k_start + dk;
                    const uint64_t byte_idx = static_cast<uint64_t>(k >> 1U);
                    const uint8_t a_byte = a_packed_fp4[static_cast<uint64_t>(m) * k_packed_bytes + byte_idx];
                    const uint8_t b_byte = b_packed_fp4[static_cast<uint64_t>(n) * k_packed_bytes + byte_idx];
                    const uint8_t a_nib = (k & 1U) == 0U ? (a_byte & 0xFU) : ((a_byte >> 4U) & 0xFU);
                    const uint8_t b_nib = (k & 1U) == 0U ? (b_byte & 0xFU) : ((b_byte >> 4U) & 0xFU);
                    gdot += fp4_e2m1_to_f32(a_nib) * fp4_e2m1_to_f32(b_nib);
                }
                acc += gdot * (sa * sb);
            }
            out_fp32[static_cast<uint64_t>(m) * n_dim + n] = acc;
        }
    }
    return true;
}

MINDIE_DEVICE_INLINE bool cube_mma_mx8_reference(
    const uint8_t* a_fp8,
    const uint8_t* scale_a_ue8m0,
    const uint8_t* b_fp8,
    const uint8_t* scale_b_ue8m0,
    float* out_fp32,
    uint32_t m_dim,
    uint32_t n_dim,
    uint32_t k_dim,
    uint32_t group_size = 32U
) {
    return cube_mma_mx8_tile(a_fp8, scale_a_ue8m0, b_fp8, scale_b_ue8m0, out_fp32, m_dim, n_dim, k_dim, group_size);
}

MINDIE_DEVICE_INLINE bool cube_mma_mx4_reference(
    const uint8_t* a_packed_fp4,
    const uint8_t* scale_a_ue8m0,
    const uint8_t* b_packed_fp4,
    const uint8_t* scale_b_ue8m0,
    float* out_fp32,
    uint32_t m_dim,
    uint32_t n_dim,
    uint32_t k_dim,
    uint32_t group_size = 32U
) {
    return cube_mma_mx4_tile(
        a_packed_fp4, scale_a_ue8m0, b_packed_fp4, scale_b_ue8m0, out_fp32, m_dim, n_dim, k_dim, group_size
    );
}

}  // namespace a5
}  // namespace mindie_kernel

#endif  // MINDIE_KERNEL_NATIVE_A5_CUBE_COROUTINE_HPP_
