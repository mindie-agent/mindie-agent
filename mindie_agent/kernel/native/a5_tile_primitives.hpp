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

/* Clean-room Ascend 950DT (A5) tile addressing, MIX sync and MX scale primitives.
 *
 * [Role] Provide hardware-checked 64-bit byte-offset math, ping-pong local
 *   event rings (zero producer-consumer global barriers), MIX AIC/AIV tag
 *   derivation, and UE8M0 microscaling helpers reusable across any model.
 * [Invariants] Pure header-only freestanding C++ with zero CANN SDK header
 *   dependencies and zero model-specific geometry constants.
 */

#ifndef MINDIE_KERNEL_NATIVE_A5_TILE_PRIMITIVES_HPP_
#define MINDIE_KERNEL_NATIVE_A5_TILE_PRIMITIVES_HPP_

#include <stddef.h>
#include <stdint.h>

namespace mindie_kernel {
namespace a5 {

// Widened 64-bit byte-offset addressing preventing signed-32 wrap across 2^31.
constexpr bool checked_byte_offset_u64(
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
constexpr uint32_t mix_aic_tag(uint32_t subblock_id, uint32_t local_tag) {
    return (subblock_id << 4U) | (local_tag & 0xFU);
}

// Local ping-pong slot ring for producer-consumer handoff without global barriers.
template <uint32_t Depth>
struct PipeEventRing {
    static_assert(Depth >= 2 && (Depth & (Depth - 1)) == 0, "Depth must be power-of-two >= 2");

    uint32_t produce_seq = 0;
    uint32_t consume_seq = 0;

    constexpr uint32_t produce_slot() const {
        return produce_seq & (Depth - 1U);
    }

    constexpr uint32_t consume_slot() const {
        return consume_seq & (Depth - 1U);
    }

    constexpr bool full() const {
        return (produce_seq - consume_seq) >= Depth;
    }

    constexpr bool empty() const {
        return produce_seq == consume_seq;
    }

    constexpr void advance_produce() {
        ++produce_seq;
    }

    constexpr void advance_consume() {
        ++consume_seq;
    }
};

// Microscaling (MX) group-of-32 scale payload helpers (E4M3FN / E2M1 + UE8M0).
constexpr uint64_t ceil_div_u64(uint64_t n, uint64_t d) {
    return (n + d - 1U) / d;
}

constexpr uint64_t mx_scale_groups(uint64_t k_elems, uint64_t group_size = 32U) {
    return ceil_div_u64(k_elems, group_size);
}

// Scale bank offset in bytes for a packed data bank at byte_offset (data/16 for 2-byte/group pairs).
constexpr uint64_t mx_scale_bank_offset(uint64_t data_byte_offset, uint32_t data_to_scale_ratio = 16U) {
    return data_byte_offset / data_to_scale_ratio;
}

// Checked UE8M0 +6 bias compensation for E2M1->E4M3FN expansion:
// accepts [0, 248], rejects [249, 254] (overflow), preserves 255 (NaN).
constexpr bool mx_e2m1_bias_scale_byte(uint8_t raw_scale, uint8_t* out_scale) {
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

}  // namespace a5
}  // namespace mindie_kernel

#endif  // MINDIE_KERNEL_NATIVE_A5_TILE_PRIMITIVES_HPP_
