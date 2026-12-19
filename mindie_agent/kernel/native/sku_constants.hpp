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

/* AUTO-GENERATED FILE — DO NOT EDIT BY HAND.
 * Source of truth: mindie_agent/contracts/kernel.py (CANONICAL_SKU_PROFILES, sku-ssot/1)
 * Regenerate via:  python3 scripts/ci/check_native_sku_constants.py --write
 * CI verified by:  python3 scripts/ci/check_native_sku_constants.py --check
 */

#ifndef MINDIE_KERNEL_NATIVE_SKU_CONSTANTS_HPP_
#define MINDIE_KERNEL_NATIVE_SKU_CONSTANTS_HPP_

#include <stdint.h>

namespace mindie_kernel {
namespace a5 {

inline constexpr const char* kSkuTableVersion = "sku-ssot/1";

struct ArchProfile {
    uint32_t aic;
    uint32_t aiv;
    uint64_t ub_bytes;                  // Usable UB capacity (after system reserve)
    uint64_t ub_physical_bytes;         // Physical UB SRAM capacity
    uint64_t ub_system_reserve_bytes;   // System-deducted UB reserve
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
    uint32_t max_ffts_cross_core_flags;
    uint32_t max_ffts_reverse_depth;
    uint32_t cube_vec_ratio;
    uint32_t arch_id;
    uint32_t dma_alignment_bytes;
    uint32_t fractal_alignment_bytes;
    uint32_t bank_granularity_bytes;
};

struct Ascend950DT_9582 {
    static constexpr ArchProfile kProfile = {
        32U,  // aic
        64U,  // aiv
        253952ULL,  // ub_bytes (248 KiB usable)
        262144ULL,  // ub_physical_bytes (256 KiB physical)
        8192ULL,  // ub_system_reserve_bytes
        524288ULL,  // l1_bytes (512 KiB)
        65536ULL,  // l0a_bytes (64 KiB)
        65536ULL,  // l0b_bytes (64 KiB)
        262144ULL,  // l0c_bytes (256 KiB)
        134217728ULL,  // l2_bytes (128 MiB)
        true,  // has_l0c2ub
        true,  // has_ub2l1
        true,  // has_mx_mma
        true,  // has_simt
        true,  // has_buf_mutex
        32U,  // max_buf_mutex
        8U,  // max_pipe_events
        16U,  // max_ffts_cross_core_flags
        15U,  // max_ffts_reverse_depth
        2U,  // cube_vec_ratio
        3510U,  // arch_id (dav-3510)
        32U,  // dma_alignment_bytes
        512U,  // fractal_alignment_bytes
        32U,  // bank_granularity_bytes
    };
    static constexpr const char* kSkuName = "Ascend950DT_9582";
    static constexpr const char* kNpuArch = "dav-3510";
    static constexpr uint32_t aic = kProfile.aic;
    static constexpr uint32_t aiv = kProfile.aiv;
    static constexpr uint64_t ub_bytes = kProfile.ub_bytes;
    static constexpr uint64_t ub_physical_bytes = kProfile.ub_physical_bytes;
    static constexpr uint64_t ub_system_reserve_bytes = kProfile.ub_system_reserve_bytes;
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
    static constexpr uint32_t max_pipe_events = kProfile.max_pipe_events;
    static constexpr uint32_t max_ffts_cross_core_flags = kProfile.max_ffts_cross_core_flags;
    static constexpr uint32_t max_ffts_reverse_depth = kProfile.max_ffts_reverse_depth;
    static constexpr uint32_t cube_vec_ratio = kProfile.cube_vec_ratio;
    static constexpr uint32_t arch_id = kProfile.arch_id;
    static constexpr uint32_t dma_alignment_bytes = kProfile.dma_alignment_bytes;
    static constexpr uint32_t fractal_alignment_bytes = kProfile.fractal_alignment_bytes;
    static constexpr uint32_t bank_granularity_bytes = kProfile.bank_granularity_bytes;
};

struct Ascend910_9382 {
    static constexpr ArchProfile kProfile = {
        24U,  // aic
        48U,  // aiv
        196608ULL,  // ub_bytes (192 KiB usable)
        196608ULL,  // ub_physical_bytes (192 KiB physical)
        0ULL,  // ub_system_reserve_bytes
        524288ULL,  // l1_bytes (512 KiB)
        65536ULL,  // l0a_bytes (64 KiB)
        65536ULL,  // l0b_bytes (64 KiB)
        131072ULL,  // l0c_bytes (128 KiB)
        201326592ULL,  // l2_bytes (192 MiB)
        false,  // has_l0c2ub
        false,  // has_ub2l1
        false,  // has_mx_mma
        false,  // has_simt
        false,  // has_buf_mutex
        0U,  // max_buf_mutex
        8U,  // max_pipe_events
        16U,  // max_ffts_cross_core_flags
        15U,  // max_ffts_reverse_depth
        2U,  // cube_vec_ratio
        2201U,  // arch_id (dav-c220)
        32U,  // dma_alignment_bytes
        512U,  // fractal_alignment_bytes
        32U,  // bank_granularity_bytes
    };
    static constexpr const char* kSkuName = "Ascend910_9382";
    static constexpr const char* kNpuArch = "dav-c220";
    static constexpr uint32_t aic = kProfile.aic;
    static constexpr uint32_t aiv = kProfile.aiv;
    static constexpr uint64_t ub_bytes = kProfile.ub_bytes;
    static constexpr uint64_t ub_physical_bytes = kProfile.ub_physical_bytes;
    static constexpr uint64_t ub_system_reserve_bytes = kProfile.ub_system_reserve_bytes;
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
    static constexpr uint32_t max_pipe_events = kProfile.max_pipe_events;
    static constexpr uint32_t max_ffts_cross_core_flags = kProfile.max_ffts_cross_core_flags;
    static constexpr uint32_t max_ffts_reverse_depth = kProfile.max_ffts_reverse_depth;
    static constexpr uint32_t cube_vec_ratio = kProfile.cube_vec_ratio;
    static constexpr uint32_t arch_id = kProfile.arch_id;
    static constexpr uint32_t dma_alignment_bytes = kProfile.dma_alignment_bytes;
    static constexpr uint32_t fractal_alignment_bytes = kProfile.fractal_alignment_bytes;
    static constexpr uint32_t bank_granularity_bytes = kProfile.bank_granularity_bytes;
};

struct Ascend910_9362 {
    static constexpr ArchProfile kProfile = {
        20U,  // aic
        40U,  // aiv
        196608ULL,  // ub_bytes (192 KiB usable)
        196608ULL,  // ub_physical_bytes (192 KiB physical)
        0ULL,  // ub_system_reserve_bytes
        524288ULL,  // l1_bytes (512 KiB)
        65536ULL,  // l0a_bytes (64 KiB)
        65536ULL,  // l0b_bytes (64 KiB)
        131072ULL,  // l0c_bytes (128 KiB)
        176160768ULL,  // l2_bytes (168 MiB)
        false,  // has_l0c2ub
        false,  // has_ub2l1
        false,  // has_mx_mma
        false,  // has_simt
        false,  // has_buf_mutex
        0U,  // max_buf_mutex
        8U,  // max_pipe_events
        16U,  // max_ffts_cross_core_flags
        15U,  // max_ffts_reverse_depth
        2U,  // cube_vec_ratio
        2201U,  // arch_id (dav-c220)
        32U,  // dma_alignment_bytes
        512U,  // fractal_alignment_bytes
        32U,  // bank_granularity_bytes
    };
    static constexpr const char* kSkuName = "Ascend910_9362";
    static constexpr const char* kNpuArch = "dav-c220";
    static constexpr uint32_t aic = kProfile.aic;
    static constexpr uint32_t aiv = kProfile.aiv;
    static constexpr uint64_t ub_bytes = kProfile.ub_bytes;
    static constexpr uint64_t ub_physical_bytes = kProfile.ub_physical_bytes;
    static constexpr uint64_t ub_system_reserve_bytes = kProfile.ub_system_reserve_bytes;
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
    static constexpr uint32_t max_pipe_events = kProfile.max_pipe_events;
    static constexpr uint32_t max_ffts_cross_core_flags = kProfile.max_ffts_cross_core_flags;
    static constexpr uint32_t max_ffts_reverse_depth = kProfile.max_ffts_reverse_depth;
    static constexpr uint32_t cube_vec_ratio = kProfile.cube_vec_ratio;
    static constexpr uint32_t arch_id = kProfile.arch_id;
    static constexpr uint32_t dma_alignment_bytes = kProfile.dma_alignment_bytes;
    static constexpr uint32_t fractal_alignment_bytes = kProfile.fractal_alignment_bytes;
    static constexpr uint32_t bank_granularity_bytes = kProfile.bank_granularity_bytes;
};

using Ascend950DT = Ascend950DT_9582;
using Ascend910C = Ascend910_9382;
using A5Profile = Ascend950DT_9582;
using A3Profile = Ascend910_9382;
using A3_9382Profile = Ascend910_9382;
using A3_9362Profile = Ascend910_9362;
using Dav3510Profile = Ascend950DT_9582;
using DavC220Profile = Ascend910_9382;

inline constexpr ArchProfile kAscend950DT = Ascend950DT_9582::kProfile;
inline constexpr ArchProfile kAscend950DT_9582 = Ascend950DT_9582::kProfile;
inline constexpr ArchProfile kAscend910C = Ascend910_9382::kProfile;
inline constexpr ArchProfile kAscend910_9382 = Ascend910_9382::kProfile;
inline constexpr ArchProfile kAscend910_9362 = Ascend910_9362::kProfile;

// Compile-time conflict guards: reject mutually exclusive target SKU macros and
// compiler/macro architecture mismatches so A3 selection can NEVER compile as A5.
#if (defined(MINDIE_TARGET_ARCH_A5_9582) && MINDIE_TARGET_ARCH_A5_9582) &&     ((defined(MINDIE_TARGET_ARCH_A3_9362) && MINDIE_TARGET_ARCH_A3_9362) ||      (defined(MINDIE_TARGET_ARCH_A3_9382) && MINDIE_TARGET_ARCH_A3_9382) ||      (defined(MINDIE_TARGET_ARCH_A3) && MINDIE_TARGET_ARCH_A3))
#error "Conflicting MindIE target SKU macros: A5 (9582) and A3 (9362/9382) cannot both be selected"
#endif

#if (defined(MINDIE_TARGET_ARCH_A3_9362) && MINDIE_TARGET_ARCH_A3_9362) &&     (defined(MINDIE_TARGET_ARCH_A3_9382) && MINDIE_TARGET_ARCH_A3_9382)
#error "Conflicting MindIE target SKU macros: A3 9362 and A3 9382 cannot both be selected"
#endif

#if ((defined(MINDIE_TARGET_ARCH_A3_9362) && MINDIE_TARGET_ARCH_A3_9362) ||      (defined(MINDIE_TARGET_ARCH_A3_9382) && MINDIE_TARGET_ARCH_A3_9382) ||      (defined(MINDIE_TARGET_ARCH_A3) && MINDIE_TARGET_ARCH_A3)) &&     (defined(__DAV_C310__) || defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__) ||      defined(__DAV_M300__) || (defined(__NPU_ARCH__) && (__NPU_ARCH__ >= 3500)) ||      (defined(__CCE_AICORE__) && (__CCE_AICORE__ >= 300)))
#error "Conflicting MindIE target SKU: A3 macro selected under dav-3510 (A5) device compiler"
#endif

#if (defined(MINDIE_TARGET_ARCH_A5_9582) && MINDIE_TARGET_ARCH_A5_9582) &&     (defined(__DAV_C220__) || defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__) ||      (defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220)))
#error "Conflicting MindIE target SKU: A5 9582 macro selected under dav-c220 (A3) device compiler"
#endif

#if defined(MINDIE_TARGET_ARCH_A3_9362) && MINDIE_TARGET_ARCH_A3_9362
using ActiveArch = Ascend910_9362;
#elif defined(MINDIE_TARGET_ARCH_A3_9382) && MINDIE_TARGET_ARCH_A3_9382
using ActiveArch = Ascend910_9382;
#elif defined(MINDIE_TARGET_ARCH_A5_9582) && MINDIE_TARGET_ARCH_A5_9582
using ActiveArch = Ascend950DT_9582;
#elif defined(__DAV_C220__) || defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__) ||     (defined(__CCE_AICORE__) && (__CCE_AICORE__ == 220))
using ActiveArch = Ascend910_9382;
#elif defined(__DAV_C310__) || defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__) ||       defined(__DAV_M300__) || (defined(__NPU_ARCH__) && (__NPU_ARCH__ >= 3500)) ||       (defined(__CCE_AICORE__) && (__CCE_AICORE__ >= 300))
using ActiveArch = Ascend950DT_9582;
#elif defined(MINDIE_TARGET_ARCH_A3) && MINDIE_TARGET_ARCH_A3
using ActiveArch = Ascend910_9382;
#else
using ActiveArch = Ascend950DT_9582;
#endif

inline constexpr ArchProfile kActiveArch = ActiveArch::kProfile;

}  // namespace a5
}  // namespace mindie_kernel

#endif  // MINDIE_KERNEL_NATIVE_SKU_CONSTANTS_HPP_
