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

/* Clean-room Ascend A5 (950DT) / A3 (910C) hardware profiles, SRAM guards,
 * 5-pipe ablation macros, tile addressing, MIX/FFTS sync, and MX scale primitives.
 *
 * [Role] Provide hardware-checked 64-bit byte-offset math, constexpr arch
 *   descriptors (dav-3510 / dav-c220), compile-time SRAM overflow guards,
 *   5-pipe ablation macros, ping-pong local event rings, FFTS reverse-bounded
 *   cross-core flags, Layout3Tuple, address-space-typed TileView, and UE8M0
 *   microscaling helpers reusable across any model and target.
 * [Invariants] Clean-room header-only C++17/C++20 with zero vendored SDK
 *   bodies and zero model-specific geometry constants. Compiles cleanly on
 *   host g++/clang++ and device bisheng (__CCE_AICORE__).
 */

#ifndef MINDIE_KERNEL_NATIVE_A5_TILE_PRIMITIVES_HPP_
#define MINDIE_KERNEL_NATIVE_A5_TILE_PRIMITIVES_HPP_

#include <stddef.h>
#include <stdint.h>

#ifndef MINDIE_DEVICE_INLINE
#if defined(__CCE_AICORE__) || defined(__DAV_C310__) || defined(__DAV_M300__) || defined(__DAV_C220__)
#define MINDIE_DEVICE_INLINE __aicore__ inline
#define MINDIE_DEVICE_FORCE_INLINE __aicore__ __attribute__((always_inline)) inline
#define MINDIE_DEVICE_LAMBDA __aicore__
#define MINDIE_IS_DEVICE_COMPILE 1
#define MINDIE_GM_PTR __gm__
#else
#define MINDIE_DEVICE_INLINE inline
#define MINDIE_DEVICE_FORCE_INLINE inline
#define MINDIE_DEVICE_LAMBDA
#define MINDIE_IS_DEVICE_COMPILE 0
#define MINDIE_GM_PTR
#endif
#endif

#if MINDIE_IS_DEVICE_COMPILE && defined(MINDIE_USE_ASC_SIMD) && MINDIE_USE_ASC_SIMD
#include <c_api/asc_simd.h>
#endif

// ---------------------------------------------------------------------------
// 5-PIPE Compile-Time Hardware Ablation Macros (default 0 = all pipes active)
// Setting -DMINDIE_DROP_PIPE_<X>=1 skips ONLY the targeted hardware pipe work
// while keeping loop trip counts and synchronization intact for causal profiling.
// ---------------------------------------------------------------------------
#ifndef MINDIE_DROP_PIPE_MTE2
#define MINDIE_DROP_PIPE_MTE2 0
#endif
#ifndef MINDIE_DROP_PIPE_CUBE
#define MINDIE_DROP_PIPE_CUBE 0
#endif
#ifndef MINDIE_DROP_PIPE_FIXPIPE
#define MINDIE_DROP_PIPE_FIXPIPE 0
#endif
#ifndef MINDIE_DROP_PIPE_VEC
#define MINDIE_DROP_PIPE_VEC 0
#endif
#ifndef MINDIE_DROP_PIPE_MTE3
#define MINDIE_DROP_PIPE_MTE3 0
#endif

#if MINDIE_DROP_PIPE_MTE2
#define MINDIE_IF_PIPE_MTE2(...) do { } while (0)
#else
#define MINDIE_IF_PIPE_MTE2(...) do { __VA_ARGS__; } while (0)
#endif

#if MINDIE_DROP_PIPE_CUBE
#define MINDIE_IF_PIPE_CUBE(...) do { } while (0)
#else
#define MINDIE_IF_PIPE_CUBE(...) do { __VA_ARGS__; } while (0)
#endif

#if MINDIE_DROP_PIPE_FIXPIPE
#define MINDIE_IF_PIPE_FIXPIPE(...) do { } while (0)
#else
#define MINDIE_IF_PIPE_FIXPIPE(...) do { __VA_ARGS__; } while (0)
#endif

#if MINDIE_DROP_PIPE_VEC
#define MINDIE_IF_PIPE_VEC(...) do { } while (0)
#else
#define MINDIE_IF_PIPE_VEC(...) do { __VA_ARGS__; } while (0)
#endif

#if MINDIE_DROP_PIPE_MTE3
#define MINDIE_IF_PIPE_MTE3(...) do { } while (0)
#else
#define MINDIE_IF_PIPE_MTE3(...) do { __VA_ARGS__; } while (0)
#endif

namespace mindie_kernel {
namespace a5 {

// Compile-time pipe enable predicates for `if constexpr` callers.
inline constexpr bool kPipeEnabledMte2 = (MINDIE_DROP_PIPE_MTE2 == 0);
inline constexpr bool kPipeEnabledCube = (MINDIE_DROP_PIPE_CUBE == 0);
inline constexpr bool kPipeEnabledFixpipe = (MINDIE_DROP_PIPE_FIXPIPE == 0);
inline constexpr bool kPipeEnabledVec = (MINDIE_DROP_PIPE_VEC == 0);
inline constexpr bool kPipeEnabledMte3 = (MINDIE_DROP_PIPE_MTE3 == 0);

// ---------------------------------------------------------------------------
// Hardware Architecture Profiles (Ascend 950DT / dav-3510 & Ascend 910C / dav-c220)
// Calibrated against mindie_agent/sim/_data/primitives/{arch35_a5_950dt,arch22_a3_9362,arch22_a3_9382}.json
// ---------------------------------------------------------------------------
struct ArchProfile {
    uint32_t aic;
    uint32_t aiv;
    uint64_t ub_bytes;           // Usable UB capacity (248 KiB on A5, 192 KiB on A3)
    uint64_t ub_physical_bytes;  // Physical UB SRAM capacity (256 KiB on A5, 192 KiB on A3)
    uint64_t l1_bytes;
    uint64_t l0a_bytes;
    uint64_t l0b_bytes;
    uint64_t l0c_bytes;
    uint64_t l2_bytes;
    bool has_l0c2ub;
    bool has_ub2l1;
    bool has_mx_mma;
    bool has_simt;
    bool has_buf_mutex;
    uint32_t max_buf_mutex;
    uint32_t max_pipe_events;
    uint32_t cube_vec_ratio;
    uint32_t arch_id;
};

struct Ascend950DT {
    static constexpr ArchProfile kProfile = {
        32U,                        // aic
        64U,                        // aiv
        248ULL * 1024ULL,           // ub_bytes (248 KiB usable)
        256ULL * 1024ULL,           // ub_physical_bytes (256 KiB physical)
        512ULL * 1024ULL,           // l1_bytes (512 KiB)
        64ULL * 1024ULL,            // l0a_bytes (64 KiB)
        64ULL * 1024ULL,            // l0b_bytes (64 KiB)
        256ULL * 1024ULL,           // l0c_bytes (256 KiB)
        128ULL * 1024ULL * 1024ULL, // l2_bytes (128 MiB)
        true,                       // has_l0c2ub
        true,                       // has_ub2l1
        true,                       // has_mx_mma
        true,                       // has_simt
        true,                       // has_buf_mutex
        32U,                        // max_buf_mutex
        8U,                         // max_pipe_events
        2U,                         // cube_vec_ratio (1C2V)
        3510U,                      // dav-3510
    };
    static constexpr uint32_t aic = kProfile.aic;
    static constexpr uint32_t aiv = kProfile.aiv;
    static constexpr uint64_t ub_bytes = kProfile.ub_bytes;
    static constexpr uint64_t ub_physical_bytes = kProfile.ub_physical_bytes;
    static constexpr uint64_t l1_bytes = kProfile.l1_bytes;
    static constexpr uint64_t l0a_bytes = kProfile.l0a_bytes;
    static constexpr uint64_t l0b_bytes = kProfile.l0b_bytes;
    static constexpr uint64_t l0c_bytes = kProfile.l0c_bytes;
    static constexpr uint64_t l2_bytes = kProfile.l2_bytes;
    static constexpr bool has_l0c2ub = kProfile.has_l0c2ub;
    static constexpr bool has_ub2l1 = kProfile.has_ub2l1;
    static constexpr bool has_mx_mma = kProfile.has_mx_mma;
    static constexpr bool has_simt = kProfile.has_simt;
    static constexpr bool has_buf_mutex = kProfile.has_buf_mutex;
    static constexpr uint32_t max_buf_mutex = kProfile.max_buf_mutex;
};

struct Ascend910_9382 {
    static constexpr ArchProfile kProfile = {
        24U,                        // aic
        48U,                        // aiv
        192ULL * 1024ULL,           // ub_bytes (192 KiB usable)
        192ULL * 1024ULL,           // ub_physical_bytes (192 KiB physical)
        512ULL * 1024ULL,           // l1_bytes (512 KiB)
        64ULL * 1024ULL,            // l0a_bytes (64 KiB)
        64ULL * 1024ULL,            // l0b_bytes (64 KiB)
        128ULL * 1024ULL,           // l0c_bytes (128 KiB)
        192ULL * 1024ULL * 1024ULL, // l2_bytes (192 MiB)
        false,                      // has_l0c2ub
        false,                      // has_ub2l1
        false,                      // has_mx_mma
        false,                      // has_simt
        false,                      // has_buf_mutex
        0U,                         // max_buf_mutex
        8U,                         // max_pipe_events
        2U,                         // cube_vec_ratio (1C2V)
        2201U,                      // dav-c220
    };
    static constexpr uint32_t aic = kProfile.aic;
    static constexpr uint32_t aiv = kProfile.aiv;
    static constexpr uint64_t ub_bytes = kProfile.ub_bytes;
    static constexpr uint64_t ub_physical_bytes = kProfile.ub_physical_bytes;
    static constexpr uint64_t l1_bytes = kProfile.l1_bytes;
    static constexpr uint64_t l0a_bytes = kProfile.l0a_bytes;
    static constexpr uint64_t l0b_bytes = kProfile.l0b_bytes;
    static constexpr uint64_t l0c_bytes = kProfile.l0c_bytes;
    static constexpr uint64_t l2_bytes = kProfile.l2_bytes;
    static constexpr bool has_l0c2ub = kProfile.has_l0c2ub;
    static constexpr bool has_ub2l1 = kProfile.has_ub2l1;
    static constexpr bool has_mx_mma = kProfile.has_mx_mma;
    static constexpr bool has_simt = kProfile.has_simt;
    static constexpr bool has_buf_mutex = kProfile.has_buf_mutex;
    static constexpr uint32_t max_buf_mutex = kProfile.max_buf_mutex;
};

struct Ascend910_9362 {
    static constexpr ArchProfile kProfile = {
        20U,                        // aic
        40U,                        // aiv
        192ULL * 1024ULL,           // ub_bytes (192 KiB usable)
        192ULL * 1024ULL,           // ub_physical_bytes (192 KiB physical)
        512ULL * 1024ULL,           // l1_bytes (512 KiB)
        64ULL * 1024ULL,            // l0a_bytes (64 KiB)
        64ULL * 1024ULL,            // l0b_bytes (64 KiB)
        128ULL * 1024ULL,           // l0c_bytes (128 KiB)
        168ULL * 1024ULL * 1024ULL, // l2_bytes (168 MiB)
        false,                      // has_l0c2ub
        false,                      // has_ub2l1
        false,                      // has_mx_mma
        false,                      // has_simt
        false,                      // has_buf_mutex
        0U,                         // max_buf_mutex
        8U,                         // max_pipe_events
        2U,                         // cube_vec_ratio (1C2V)
        2201U,                      // dav-c220
    };
    static constexpr uint32_t aic = kProfile.aic;
    static constexpr uint32_t aiv = kProfile.aiv;
    static constexpr uint64_t ub_bytes = kProfile.ub_bytes;
    static constexpr uint64_t ub_physical_bytes = kProfile.ub_physical_bytes;
    static constexpr uint64_t l1_bytes = kProfile.l1_bytes;
    static constexpr uint64_t l0a_bytes = kProfile.l0a_bytes;
    static constexpr uint64_t l0b_bytes = kProfile.l0b_bytes;
    static constexpr uint64_t l0c_bytes = kProfile.l0c_bytes;
    static constexpr uint64_t l2_bytes = kProfile.l2_bytes;
    static constexpr bool has_l0c2ub = kProfile.has_l0c2ub;
    static constexpr bool has_ub2l1 = kProfile.has_ub2l1;
    static constexpr bool has_mx_mma = kProfile.has_mx_mma;
    static constexpr bool has_simt = kProfile.has_simt;
    static constexpr bool has_buf_mutex = kProfile.has_buf_mutex;
    static constexpr uint32_t max_buf_mutex = kProfile.max_buf_mutex;
};

using Ascend910C = Ascend910_9382;
using A5Profile = Ascend950DT;
using A3Profile = Ascend910_9382;
using A3_9382Profile = Ascend910_9382;
using A3_9362Profile = Ascend910_9362;
using Dav3510Profile = Ascend950DT;
using DavC220Profile = Ascend910_9382;

inline constexpr ArchProfile kAscend950DT = Ascend950DT::kProfile;
inline constexpr ArchProfile kAscend910C = Ascend910_9382::kProfile;
inline constexpr ArchProfile kAscend910_9382 = Ascend910_9382::kProfile;
inline constexpr ArchProfile kAscend910_9362 = Ascend910_9362::kProfile;

#if defined(MINDIE_TARGET_ARCH_A3_9362) && MINDIE_TARGET_ARCH_A3_9362
using ActiveArch = Ascend910_9362;
#elif defined(__DAV_C220__) || defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__) || \
    (defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220))
using ActiveArch = Ascend910_9382;
#elif defined(__DAV_C310__) || defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__) || \
      defined(__DAV_M300__) || (defined(__NPU_ARCH__) && (__NPU_ARCH__ >= 3500)) || \
      (defined(__CCE_AICORE__) && (__CCE_AICORE__ >= 300))
using ActiveArch = Ascend950DT;
#elif defined(MINDIE_TARGET_ARCH_A3) && MINDIE_TARGET_ARCH_A3
using ActiveArch = Ascend910_9382;
#else
using ActiveArch = Ascend950DT;
#endif

inline constexpr ArchProfile kActiveArch = ActiveArch::kProfile;

// Compile-time SRAM capacity guard failing fast before link if UB/L1/L0 overflows.
template <
    typename Profile,
    uint64_t UbUsed,
    uint64_t L1Used = 0ULL,
    uint64_t L0AUsed = 0ULL,
    uint64_t L0BUsed = 0ULL,
    uint64_t L0CUsed = 0ULL,
    uint64_t UbReserve = 0ULL
>
struct SramBudget {
    static constexpr uint64_t ub_limit = Profile::kProfile.ub_bytes;
    static constexpr uint64_t l1_limit = Profile::kProfile.l1_bytes;
    static constexpr uint64_t l0a_limit = Profile::kProfile.l0a_bytes;
    static constexpr uint64_t l0b_limit = Profile::kProfile.l0b_bytes;
    static constexpr uint64_t l0c_limit = Profile::kProfile.l0c_bytes;
    static constexpr uint64_t ub_used = UbUsed;
    static constexpr uint64_t ub_reserve = UbReserve;
    static constexpr uint64_t l1_used = L1Used;
    static constexpr uint64_t l0a_used = L0AUsed;
    static constexpr uint64_t l0b_used = L0BUsed;
    static constexpr uint64_t l0c_used = L0CUsed;

    static_assert(UbReserve <= ub_limit && UbUsed <= ub_limit - UbReserve,
                  "SRAM overflow: UB usage exceeds target architecture UB capacity");
    static_assert(L1Used <= l1_limit,
                  "SRAM overflow: L1 usage exceeds target architecture L1 capacity");
    static_assert(L0AUsed <= l0a_limit,
                  "SRAM overflow: L0A usage exceeds target architecture L0A capacity");
    static_assert(L0BUsed <= l0b_limit,
                  "SRAM overflow: L0B usage exceeds target architecture L0B capacity");
    static_assert(L0CUsed <= l0c_limit,
                  "SRAM overflow: L0C usage exceeds target architecture L0C capacity");

    static constexpr uint64_t ub_free = ub_limit - UbReserve - UbUsed;
    static constexpr uint64_t l1_free = l1_limit - L1Used;
    static constexpr bool ok = true;
};

MINDIE_DEVICE_INLINE constexpr bool sram_budget_fits(
    const ArchProfile& profile,
    uint64_t ub_used,
    uint64_t l1_used = 0ULL,
    uint64_t l0a_used = 0ULL,
    uint64_t l0b_used = 0ULL,
    uint64_t l0c_used = 0ULL,
    uint64_t ub_reserve = 0ULL
) {
    return ub_reserve <= profile.ub_bytes &&
           ub_used <= (profile.ub_bytes - ub_reserve) &&
           l1_used <= profile.l1_bytes &&
           l0a_used <= profile.l0a_bytes &&
           l0b_used <= profile.l0b_bytes &&
           l0c_used <= profile.l0c_bytes;
}

// ---------------------------------------------------------------------------
// Core Addressing, Ping-Pong Event Rings, MIX Tags, and MX Scale Helpers
// ---------------------------------------------------------------------------

// Widened 64-bit byte-offset addressing preventing signed-32 wrap across 2^31.
MINDIE_DEVICE_INLINE constexpr bool checked_byte_offset_u64(
    uint64_t base_offset,
    uint64_t index,
    uint64_t stride_bytes,
    uint64_t payload_bytes,
    uint64_t allocation_bytes,
    uint64_t* out_offset
) {
    if (!out_offset || payload_bytes == 0) {
        return false;
    }
    if (stride_bytes != 0 && index > (UINT64_MAX - base_offset) / stride_bytes) {
        return false;
    }
    const uint64_t start = base_offset + index * stride_bytes;
    if (payload_bytes > allocation_bytes || start > allocation_bytes - payload_bytes) {
        return false;
    }
    *out_offset = start;
    return true;
}

// MIX 1C2V tag mapping: AIC uses (16 * subblock + local_tag), AIV uses local_tag.
MINDIE_DEVICE_INLINE constexpr uint32_t mix_aic_tag(uint32_t subblock_id, uint32_t local_tag) {
    return (subblock_id << 4U) | (local_tag & 0xFU);
}

// Local ping-pong slot ring for producer-consumer handoff without global barriers.
template <uint32_t Depth>
struct PipeEventRing {
    static_assert(Depth >= 2 && (Depth & (Depth - 1)) == 0, "Depth must be power-of-two >= 2");

    uint32_t produce_seq = 0;
    uint32_t consume_seq = 0;

    MINDIE_DEVICE_INLINE constexpr uint32_t produce_slot() const {
        return produce_seq & (Depth - 1U);
    }

    MINDIE_DEVICE_INLINE constexpr uint32_t consume_slot() const {
        return consume_seq & (Depth - 1U);
    }

    MINDIE_DEVICE_INLINE constexpr bool full() const {
        return (produce_seq - consume_seq) >= Depth;
    }

    MINDIE_DEVICE_INLINE constexpr bool empty() const {
        return produce_seq == consume_seq;
    }

    MINDIE_DEVICE_INLINE constexpr void advance_produce() {
        ++produce_seq;
    }

    MINDIE_DEVICE_INLINE constexpr void advance_consume() {
        ++consume_seq;
    }
};

// Overflow-safe ceiling division with explicit zero-divisor guard.
MINDIE_DEVICE_INLINE constexpr uint64_t ceil_div_u64(uint64_t n, uint64_t d) {
    if (d == 0ULL) {
        return 0ULL;
    }
    const uint64_t q = n / d;
    return q + ((n % d) != 0ULL ? 1ULL : 0ULL);
}

MINDIE_DEVICE_INLINE constexpr uint64_t mx_scale_groups(uint64_t k_elems, uint64_t group_size = 32U) {
    return ceil_div_u64(k_elems, group_size);
}

// Scale bank offset in bytes for a packed data bank at byte_offset (data/16 for 2-byte/group pairs).
MINDIE_DEVICE_INLINE constexpr uint64_t mx_scale_bank_offset(
    uint64_t data_byte_offset,
    uint32_t data_to_scale_ratio = 16U
) {
    return data_to_scale_ratio == 0U ? 0ULL : (data_byte_offset / data_to_scale_ratio);
}

// Checked UE8M0 +6 bias compensation for E2M1->E4M3FN expansion:
// accepts [0, 248], rejects [249, 254] (overflow), preserves 255 (NaN).
MINDIE_DEVICE_INLINE constexpr bool mx_e2m1_bias_scale_byte(uint8_t raw_scale, uint8_t* out_scale) {
    if (!out_scale) {
        return false;
    }
    if (raw_scale == 255U) {
        *out_scale = 255U;
        return true;
    }
    if (raw_scale >= 249U) {
        return false;
    }
    *out_scale = static_cast<uint8_t>(raw_scale + 6U);
    return true;
}

// ---------------------------------------------------------------------------
// Device-Side Conditional Hardware Hooks (Real BiSheng Built-Ins on NPU)
// ---------------------------------------------------------------------------
MINDIE_DEVICE_INLINE uint32_t device_block_idx() {
#if MINDIE_IS_DEVICE_COMPILE
    return static_cast<uint32_t>(get_block_idx());
#else
    return 0U;
#endif
}

MINDIE_DEVICE_INLINE uint32_t device_block_num() {
#if MINDIE_IS_DEVICE_COMPILE
    return static_cast<uint32_t>(get_block_num());
#else
    return 1U;
#endif
}

MINDIE_DEVICE_INLINE uint32_t device_subblock_id() {
#if MINDIE_IS_DEVICE_COMPILE
    return static_cast<uint32_t>(get_subblockid());
#else
    return 0U;
#endif
}

MINDIE_DEVICE_INLINE void device_pipe_barrier_all() {
#if MINDIE_IS_DEVICE_COMPILE
    pipe_barrier(PIPE_ALL);
#endif
}

MINDIE_DEVICE_INLINE void device_pipe_barrier_v() {
#if MINDIE_IS_DEVICE_COMPILE
    pipe_barrier(PIPE_V);
#endif
}

MINDIE_DEVICE_INLINE void device_pipe_barrier_mte2() {
#if MINDIE_IS_DEVICE_COMPILE
    pipe_barrier(PIPE_MTE2);
#endif
}

MINDIE_DEVICE_INLINE void device_pipe_barrier_mte3() {
#if MINDIE_IS_DEVICE_COMPILE
    pipe_barrier(PIPE_MTE3);
#endif
}

// FFTS cross-core sync word: [11:8] flag_id (0..15), [5:4] mode (0=all, 2=intra-group), [0] enable.
MINDIE_DEVICE_INLINE constexpr uint64_t ffts_sync_config(uint16_t flag_id, uint32_t mode = 2U) {
    return (static_cast<uint64_t>(flag_id & 0xFU) << 8U) |
           (static_cast<uint64_t>(mode & 0x3U) << 4U) | 0x1ULL;
}

// ---------------------------------------------------------------------------
// CrossCoreFlagWithReverse: Prevents FFTS 4-bit counter silent lockup (>15)
// and enforces double-buffered credit acquisition BEFORE touching buffer slots.
// ---------------------------------------------------------------------------
struct CrossCoreFlagWithReverse {
    static constexpr uint32_t MAX_REVERSE_DEPTH = 15U;
    static constexpr uint32_t DOUBLE_BUFFER_CREDITS = 2U;

    uint16_t forward_flag_id = 0U;
    uint16_t reverse_flag_id = 1U;
    uint32_t max_in_flight = DOUBLE_BUFFER_CREDITS;
    uint32_t sent = 0U;
    uint32_t acked = 0U;

    MINDIE_DEVICE_INLINE constexpr CrossCoreFlagWithReverse(
        uint16_t fwd_flag = 0U,
        uint16_t rev_flag = 1U,
        uint32_t depth = DOUBLE_BUFFER_CREDITS
    )
        : forward_flag_id(static_cast<uint16_t>(fwd_flag & 0xFU)),
          reverse_flag_id(static_cast<uint16_t>(rev_flag & 0xFU)),
          max_in_flight(depth == 0U ? 1U : (depth > MAX_REVERSE_DEPTH ? MAX_REVERSE_DEPTH : depth)),
          sent(0U),
          acked(0U) {}

    // Local iteration ping-pong slot selector (never collides when blk_num is even).
    MINDIE_DEVICE_INLINE constexpr uint32_t local_slot(uint32_t num_slots = DOUBLE_BUFFER_CREDITS) const {
        return num_slots == 0U ? 0U : (sent % num_slots);
    }

    MINDIE_DEVICE_INLINE constexpr uint32_t in_flight() const {
        return sent - acked;
    }

    MINDIE_DEVICE_INLINE constexpr bool can_send() const {
        return in_flight() < max_in_flight;
    }

    MINDIE_DEVICE_INLINE constexpr bool needs_reverse_wait() const {
        return in_flight() >= max_in_flight;
    }

    MINDIE_DEVICE_INLINE constexpr bool record_send() {
        if (!can_send()) {
            return false;
        }
        ++sent;
        return true;
    }

    MINDIE_DEVICE_INLINE constexpr bool record_ack() {
        if (acked >= sent) {
            return false;
        }
        ++acked;
        return true;
    }

    // Producer step 1: acquire reverse reuse credit BEFORE touching the shared buffer slot.
    MINDIE_DEVICE_INLINE void produce_acquire() {
        if (needs_reverse_wait()) {
#if MINDIE_IS_DEVICE_COMPILE
            wait_flag_dev(static_cast<int64_t>(reverse_flag_id));
#endif
            ++acked;
        }
    }

    // Producer step 2: emit forward flag AFTER populating the buffer slot.
    MINDIE_DEVICE_INLINE void produce_commit(uint32_t mode = 2U) {
#if MINDIE_IS_DEVICE_COMPILE
        ffts_cross_core_sync(PIPE_MTE3, ffts_sync_config(forward_flag_id, mode));
#else
        (void)mode;
#endif
        ++sent;
    }

    // Combined helper preserving credit bound for callers that do not split acquire/commit.
    MINDIE_DEVICE_INLINE void produce_signal(uint32_t mode = 2U) {
        produce_acquire();
        produce_commit(mode);
    }

    // Consumer side: waits on forward flag and immediately emits reverse credit after consumption.
    MINDIE_DEVICE_INLINE void consume_wait() const {
#if MINDIE_IS_DEVICE_COMPILE
        wait_flag_dev(static_cast<int64_t>(forward_flag_id));
#endif
    }

    MINDIE_DEVICE_INLINE void consume_ack(uint32_t mode = 2U) const {
#if MINDIE_IS_DEVICE_COMPILE
        ffts_cross_core_sync(PIPE_V, ffts_sync_config(reverse_flag_id, mode));
#else
        (void)mode;
#endif
    }

    // Producer drain of all remaining outstanding reverse credits at loop epilogue.
    MINDIE_DEVICE_INLINE void drain_reverse_acks() {
        while (acked < sent) {
#if MINDIE_IS_DEVICE_COMPILE
            wait_flag_dev(static_cast<int64_t>(reverse_flag_id));
#endif
            ++acked;
        }
    }
};

// ---------------------------------------------------------------------------
// Layout3Tuple<Shape, Stride, OriginShape>: Decouples physical fractal layout
// from logical unpadded tail bounds.
// ---------------------------------------------------------------------------
template <uint32_t Rank>
struct DimTuple {
    static_assert(Rank >= 1U && Rank <= 8U, "DimTuple rank must be in [1, 8]");
    static constexpr uint32_t kRank = Rank;
    uint64_t dims[Rank] = {};

    MINDIE_DEVICE_INLINE constexpr uint64_t operator[](uint32_t idx) const {
        return dims[idx];
    }

    MINDIE_DEVICE_INLINE constexpr uint64_t& operator[](uint32_t idx) {
        return dims[idx];
    }

    MINDIE_DEVICE_INLINE constexpr uint64_t volume() const {
        uint64_t prod = 1ULL;
        for (uint32_t i = 0U; i < Rank; ++i) {
            prod *= dims[i];
        }
        return prod;
    }
};

template <typename ShapeT, typename StrideT = ShapeT, typename OriginShapeT = ShapeT>
struct Layout3Tuple {
    static constexpr uint32_t kRank = ShapeT::kRank;
    static_assert(StrideT::kRank == kRank && OriginShapeT::kRank == kRank,
                  "Layout3Tuple Shape, Stride, and OriginShape must share the same rank");

    ShapeT shape;
    StrideT stride;
    OriginShapeT origin_shape;

    MINDIE_DEVICE_INLINE constexpr bool in_physical_bounds(const DimTuple<kRank>& coords) const {
        for (uint32_t d = 0U; d < kRank; ++d) {
            if (coords[d] >= shape[d]) {
                return false;
            }
        }
        return true;
    }

    MINDIE_DEVICE_INLINE constexpr bool in_logical_bounds(const DimTuple<kRank>& coords) const {
        for (uint32_t d = 0U; d < kRank; ++d) {
            if (coords[d] >= origin_shape[d]) {
                return false;
            }
        }
        return true;
    }

    MINDIE_DEVICE_INLINE constexpr uint64_t valid_tile_extent(
        uint32_t dim,
        uint64_t tile_start,
        uint64_t tile_len
    ) const {
        if (dim >= kRank || tile_start >= origin_shape[dim]) {
            return 0ULL;
        }
        const uint64_t rem = origin_shape[dim] - tile_start;
        return tile_len < rem ? tile_len : rem;
    }

    MINDIE_DEVICE_INLINE constexpr bool checked_linear_offset(
        const DimTuple<kRank>& coords,
        uint64_t* out_offset
    ) const {
        if (!out_offset || !in_physical_bounds(coords)) {
            return false;
        }
        uint64_t total = 0ULL;
        for (uint32_t d = 0U; d < kRank; ++d) {
            const uint64_t s = stride[d];
            const uint64_t c = coords[d];
            if (s != 0ULL && c > (UINT64_MAX - total) / s) {
                return false;
            }
            total += c * s;
        }
        *out_offset = total;
        return true;
    }
};

template <uint32_t Rank>
using CompactLayout3Tuple = Layout3Tuple<DimTuple<Rank>, DimTuple<Rank>, DimTuple<Rank>>;

// ---------------------------------------------------------------------------
// TileView<AddrSpace, T>: Strongly-typed address-space pointer + extent wrapper
// ---------------------------------------------------------------------------
enum class AddrSpace : uint8_t {
    GM = 0,
    L1 = 1,
    L0A = 2,
    L0B = 3,
    L0C = 4,
    UB = 5,
    FBUF = 6,
};

template <AddrSpace Space, typename T>
struct AddrSpacePtr {
    using type = T*;
};

#if MINDIE_IS_DEVICE_COMPILE
template <typename T> struct AddrSpacePtr<AddrSpace::GM, T> { using type = __gm__ T*; };
template <typename T> struct AddrSpacePtr<AddrSpace::L1, T> { using type = __cbuf__ T*; };
template <typename T> struct AddrSpacePtr<AddrSpace::L0A, T> { using type = __ca__ T*; };
template <typename T> struct AddrSpacePtr<AddrSpace::L0B, T> { using type = __cb__ T*; };
template <typename T> struct AddrSpacePtr<AddrSpace::L0C, T> { using type = __cc__ T*; };
template <typename T> struct AddrSpacePtr<AddrSpace::UB, T> { using type = __ubuf__ T*; };
template <typename T> struct AddrSpacePtr<AddrSpace::FBUF, T> { using type = __fbuf__ T*; };
#endif

template <AddrSpace Space, typename T>
struct TileView {
    static constexpr AddrSpace kSpace = Space;
    using element_type = T;
    using pointer = typename AddrSpacePtr<Space, T>::type;

    pointer ptr = nullptr;
    uint64_t count = 0ULL;
    uint64_t stride_elems = 1ULL;

    MINDIE_DEVICE_INLINE constexpr TileView() = default;

    MINDIE_DEVICE_INLINE constexpr TileView(pointer p, uint64_t elem_count, uint64_t elem_stride = 1ULL)
        : ptr(p), count(elem_count), stride_elems(elem_stride) {}

    MINDIE_DEVICE_INLINE constexpr pointer data() const {
        return ptr;
    }

    MINDIE_DEVICE_INLINE constexpr uint64_t size() const {
        return count;
    }

    MINDIE_DEVICE_INLINE constexpr uint64_t byte_size() const {
        return count * sizeof(T);
    }

    MINDIE_DEVICE_INLINE constexpr bool empty() const {
        return ptr == nullptr || count == 0ULL;
    }

    MINDIE_DEVICE_INLINE constexpr bool in_bounds(uint64_t elem_offset, uint64_t elem_len = 1ULL) const {
        return elem_offset <= count && elem_len <= (count - elem_offset);
    }

    MINDIE_DEVICE_INLINE constexpr pointer at(uint64_t elem_offset) const {
        return ptr + elem_offset * stride_elems;
    }

    MINDIE_DEVICE_INLINE constexpr TileView subtile(uint64_t elem_offset, uint64_t elem_len) const {
        if (!in_bounds(elem_offset, elem_len)) {
            return TileView(nullptr, 0ULL, stride_elems);
        }
        return TileView(at(elem_offset), elem_len, stride_elems);
    }
};

}  // namespace a5
}  // namespace mindie_kernel

#endif  // MINDIE_KERNEL_NATIVE_A5_TILE_PRIMITIVES_HPP_
