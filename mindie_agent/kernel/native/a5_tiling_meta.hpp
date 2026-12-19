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

/* Clean-room Ascend A5/A3 device-side tiling metadata, per-lane exclusive status
 * OR reduction, paired sparse snapshot FIRST/REUSE, Split-KV merge, and stateful
 * shadow write-set commit guards (zero proprietary CANN headers).
 *
 * [Role]
 *   Provide ACLGraph-safe fixed/dynamic metadata ABI v2 separation so dynamic
 *   shapes, splits, and invalid tails execute without recapturing graphs,
 *   without inheriting stale tail outputs, and without multi-core status races.
 * [Invariants]
 *   - Fixed descriptor bounds and address generations lock at ACLGraph capture.
 *   - Producer clears ALL max_rows * max_splits dynamic output slots every step
 *     before publishing active splits; split overflow rejects without truncation.
 *   - Status area gives every lane an exclusive 32B-strided slot (8 x uint32),
 *     eliminating cross-core write races and D-cache false sharing; OR reduction
 *     merges all lanes deterministically and verifies same-epoch completion.
 *   - Sparse FIRST/REUSE key covers content/scale generations (invalidating on
 *     in-place overwrite) and enables ONLY when T_first + r*T_reuse < (r+1)*T_direct.
 *   - Split-KV reuses schedules::PartialOLseAccumulator normalized (O_i, LSE_i).
 */

#ifndef MINDIE_KERNEL_NATIVE_A5_TILING_META_HPP_
#define MINDIE_KERNEL_NATIVE_A5_TILING_META_HPP_

#include <stddef.h>
#include <stdint.h>

#include "a5_tile_primitives.hpp"
#include "schedule_skeletons.hpp"

namespace mindie_kernel {
namespace tiling_meta {

inline constexpr uint32_t kPagedTilingAbiVersion = 2U;
inline constexpr uint32_t kStatusLaneStrideU32 = 8U;   // 32 bytes per lane -> zero false sharing
inline constexpr uint32_t kTilingSlotFieldsU32 = 16U;  // 64 bytes per dynamic output split slot (32B DMA + 64B cacheline)
inline constexpr uint32_t kTilingSlotBytes = 64U;
inline constexpr uint32_t kDynHeaderWordsU64 = 6U;     // 48 bytes dynamic header (6 x uint64)
inline constexpr uint32_t kDynRowFieldsI32 = 5U;       // 20 bytes per dynamic row input (5 x int32)

// Unified non-zero error bitmasks shared between device kernels and host reducers.
inline constexpr uint32_t kStatusOk = 0U;
inline constexpr uint32_t kErrInvalidArgs = 1U << 0U;
inline constexpr uint32_t kErrPageTooLarge = 1U << 1U;
inline constexpr uint32_t kErrInvalidPageId = 1U << 2U;
inline constexpr uint32_t kErrScaleOutOfBounds = 1U << 3U;
inline constexpr uint32_t kErrActiveRowsOverflow = 1U << 4U;
inline constexpr uint32_t kErrSplitOverflow = 1U << 5U;
inline constexpr uint32_t kErrEpochMismatch = 1U << 6U;
inline constexpr uint32_t kErrLaneCapacityTooSmall = 1U << 7U;
inline constexpr uint32_t kErrShadowBatchAborted = 1U << 8U;

// ---------------------------------------------------------------------------
// 1. Fixed Descriptor (locked at ACLGraph capture)
// ---------------------------------------------------------------------------
struct alignas(8) PagedAttnFixedDescriptor {
    uint32_t abi_version = kPagedTilingAbiVersion;
    uint32_t slot_id = 0U;
    uint32_t max_rows = 0U;
    uint32_t max_splits = 1U;
    uint32_t max_pages_per_row = 0U;
    uint32_t page_size = 0U;
    uint32_t head_dim_elems = 0U;
    uint32_t page_payload_bytes = 0U;
    uint32_t kv_v_offset_bytes = 0U;
    uint32_t status_lane_capacity = 0U;
    uint32_t causal_mask_enable = 1U;
    uint32_t emit_partial_lse = 1U;
    uint64_t kv_page_stride_bytes = 0ULL;
    uint64_t kv_alloc_bytes = 0ULL;
    uint64_t kv_scale_alloc_bytes = 0ULL;
    uint64_t q_addr_gen = 0ULL;
    uint64_t kv_addr_gen = 0ULL;
    uint64_t scale_addr_gen = 0ULL;
    uint64_t out_addr_gen = 0ULL;
    uint64_t status_addr_gen = 0ULL;

    MINDIE_DEVICE_INLINE constexpr uint64_t total_split_slots() const {
        return static_cast<uint64_t>(max_rows) * static_cast<uint64_t>(max_splits);
    }

    MINDIE_DEVICE_INLINE constexpr bool checked_split_slots_bytes(uint64_t* out_bytes) const {
        if (!out_bytes) {
            return false;
        }
        const uint64_t total = total_split_slots();
        if (total == 0ULL || total > UINT64_MAX / static_cast<uint64_t>(kTilingSlotBytes)) {
            return false;
        }
        *out_bytes = total * static_cast<uint64_t>(kTilingSlotBytes);
        return true;
    }

    MINDIE_DEVICE_INLINE constexpr uint32_t validate(uint32_t active_lanes) const {
        uint32_t err = kStatusOk;
        uint64_t split_bytes = 0ULL;
        if (abi_version != kPagedTilingAbiVersion || max_rows == 0U || max_splits == 0U ||
            max_pages_per_row == 0U || page_size == 0U || head_dim_elems == 0U ||
            page_payload_bytes == 0U || (page_payload_bytes & 31U) != 0U ||
            static_cast<uint64_t>(page_payload_bytes) > kv_page_stride_bytes ||
            !checked_split_slots_bytes(&split_bytes)) {
            err |= kErrInvalidArgs;
        }
        const uint64_t row_bytes = static_cast<uint64_t>(head_dim_elems) * sizeof(float);
        const uint64_t plane_bytes = static_cast<uint64_t>(page_size) * row_bytes;
        if ((row_bytes & 31ULL) != 0ULL || (kv_v_offset_bytes & 3U) != 0U ||
            static_cast<uint64_t>(kv_v_offset_bytes) < plane_bytes ||
            static_cast<uint64_t>(kv_v_offset_bytes) > static_cast<uint64_t>(page_payload_bytes) ||
            plane_bytes > static_cast<uint64_t>(page_payload_bytes) - static_cast<uint64_t>(kv_v_offset_bytes)) {
            err |= kErrInvalidArgs;
        }
        if (page_payload_bytes > 32U * 1024U) {
            err |= kErrPageTooLarge;
        }
        if (active_lanes == 0U || status_lane_capacity < active_lanes ||
            static_cast<uint64_t>(status_lane_capacity) >
                UINT64_MAX / (static_cast<uint64_t>(kStatusLaneStrideU32) * sizeof(uint32_t))) {
            err |= kErrLaneCapacityTooSmall;
        }
        return err;
    }
};

// ---------------------------------------------------------------------------
// 2. Dynamic Inputs & Dynamic Outputs (Single ABI v2 Wire-Layout SSOT)
// Matches mindie_agent/contracts/kernel.py:TILING_ABI_V2_LAYOUTS byte-for-byte.
// ---------------------------------------------------------------------------
struct alignas(8) PagedAttnDynamicInputHeader {
    uint64_t epoch = 0ULL;
    uint64_t active_rows = 0ULL;
    uint64_t kv_content_gen = 0ULL;
    uint64_t scale_content_gen = 0ULL;
    uint64_t ready_event_seq = 0ULL;
    uint64_t slot_id = 0ULL;
};

static_assert(sizeof(PagedAttnDynamicInputHeader) == 48U,
              "PagedAttnDynamicInputHeader ABI v2 wire size must be 48 bytes");
static_assert(offsetof(PagedAttnDynamicInputHeader, epoch) == 0U, "epoch offset must be 0");
static_assert(offsetof(PagedAttnDynamicInputHeader, active_rows) == 8U, "active_rows offset must be 8");
static_assert(offsetof(PagedAttnDynamicInputHeader, kv_content_gen) == 16U, "kv_content_gen offset must be 16");
static_assert(offsetof(PagedAttnDynamicInputHeader, scale_content_gen) == 24U, "scale_content_gen offset must be 24");
static_assert(offsetof(PagedAttnDynamicInputHeader, ready_event_seq) == 32U, "ready_event_seq offset must be 32");
static_assert(offsetof(PagedAttnDynamicInputHeader, slot_id) == 40U, "slot_id offset must be 40");

struct alignas(4) PagedAttnDynamicRowInput {
    int32_t q_len = 0;
    int32_t kv_len = 0;
    int32_t page_offset = 0;
    int32_t causal_tail_len = 0;
    int32_t requested_splits = 1;
};

static_assert(sizeof(PagedAttnDynamicRowInput) == 20U,
              "PagedAttnDynamicRowInput ABI v2 wire size must be 20 bytes");
static_assert(offsetof(PagedAttnDynamicRowInput, q_len) == 0U, "q_len offset must be 0");
static_assert(offsetof(PagedAttnDynamicRowInput, kv_len) == 4U, "kv_len offset must be 4");
static_assert(offsetof(PagedAttnDynamicRowInput, page_offset) == 8U, "page_offset offset must be 8");
static_assert(offsetof(PagedAttnDynamicRowInput, causal_tail_len) == 12U, "causal_tail_len offset must be 12");
static_assert(offsetof(PagedAttnDynamicRowInput, requested_splits) == 16U, "requested_splits offset must be 16");

#if MINDIE_IS_DEVICE_COMPILE
// On Ascend A5 (dav-3510), bisheng miscompiles private/stack member addressing for
// over-aligned alignas(32) structs (collapsing offset bits [4:3] within 32B slots).
// Natural 8B alignment keeps exact 64B/32B ABI v2 wire layout and offsets while
// GM/UB DMA buffers preserve 32B/256B alignment at allocation boundaries.
#define MINDIE_TILING_SLOT_ALIGN alignas(8)
#else
#define MINDIE_TILING_SLOT_ALIGN alignas(32)
#endif

struct MINDIE_TILING_SLOT_ALIGN PagedAttnSplitSlot {
    uint32_t valid = 0U;
    uint32_t row_idx = 0U;
    uint32_t split_idx = 0U;
    uint32_t split_count = 0U;
    uint32_t page_begin = 0U;
    uint32_t page_end = 0U;
    uint32_t tok_begin = 0U;
    uint32_t tok_end = 0U;
    uint64_t published_epoch = 0ULL;
    uint64_t kv_content_gen = 0ULL;
    uint64_t scale_content_gen = 0ULL;
    uint64_t ready_event_seq = 0ULL;

    MINDIE_DEVICE_INLINE constexpr void invalidate() {
        valid = 0U;
        row_idx = 0U;
        split_idx = 0U;
        split_count = 0U;
        page_begin = 0U;
        page_end = 0U;
        tok_begin = 0U;
        tok_end = 0U;
        published_epoch = 0ULL;
        kv_content_gen = 0ULL;
        scale_content_gen = 0ULL;
        ready_event_seq = 0ULL;
    }

    MINDIE_DEVICE_INLINE constexpr bool consumable_for_epoch(uint64_t expected_epoch) const {
        return valid != 0U && published_epoch == expected_epoch && page_end >= page_begin && tok_end > tok_begin;
    }

    MINDIE_DEVICE_INLINE constexpr bool consumable_for_snapshot(
        uint64_t expected_epoch,
        uint64_t expected_kv_gen,
        uint64_t expected_scale_gen
    ) const {
        return consumable_for_epoch(expected_epoch) &&
               kv_content_gen == expected_kv_gen &&
               scale_content_gen == expected_scale_gen &&
               ready_event_seq > 0ULL;
    }
};

static_assert(sizeof(PagedAttnSplitSlot) == 64U,
              "PagedAttnSplitSlot ABI v2 wire size must be 64 bytes (32B DMA + 64B cacheline aligned)");
static_assert(offsetof(PagedAttnSplitSlot, valid) == 0U, "valid offset must be 0");
static_assert(offsetof(PagedAttnSplitSlot, row_idx) == 4U, "row_idx offset must be 4");
static_assert(offsetof(PagedAttnSplitSlot, split_idx) == 8U, "split_idx offset must be 8");
static_assert(offsetof(PagedAttnSplitSlot, split_count) == 12U, "split_count offset must be 12");
static_assert(offsetof(PagedAttnSplitSlot, page_begin) == 16U, "page_begin offset must be 16");
static_assert(offsetof(PagedAttnSplitSlot, page_end) == 20U, "page_end offset must be 20");
static_assert(offsetof(PagedAttnSplitSlot, tok_begin) == 24U, "tok_begin offset must be 24");
static_assert(offsetof(PagedAttnSplitSlot, tok_end) == 28U, "tok_end offset must be 28");
static_assert(offsetof(PagedAttnSplitSlot, published_epoch) == 32U, "published_epoch offset must be 32");
static_assert(offsetof(PagedAttnSplitSlot, kv_content_gen) == 40U, "kv_content_gen offset must be 40");
static_assert(offsetof(PagedAttnSplitSlot, scale_content_gen) == 48U, "scale_content_gen offset must be 48");
static_assert(offsetof(PagedAttnSplitSlot, ready_event_seq) == 56U, "ready_event_seq offset must be 56");

// ---------------------------------------------------------------------------
// 3. Per-Lane Exclusive Status Area & Multi-Core OR Reduction (Zero Race)
// ---------------------------------------------------------------------------
struct MINDIE_TILING_SLOT_ALIGN PerLaneStatusSlot {
    uint32_t err_mask = 0U;
    uint32_t first_error_pos = 0xFFFFFFFFU;
    uint64_t completed_epoch = 0ULL;
    uint32_t lane_id = 0U;
    uint32_t valid_flag = 0U;
    uint32_t reserved[2] = {0U, 0U};

    MINDIE_DEVICE_INLINE constexpr void clear_for_lane(uint32_t lane) {
        err_mask = 0U;
        first_error_pos = 0xFFFFFFFFU;
        completed_epoch = 0ULL;
        lane_id = lane;
        valid_flag = 0U;
        reserved[0] = 0U;
        reserved[1] = 0U;
    }

    MINDIE_DEVICE_INLINE constexpr void commit(uint32_t lane, uint32_t mask, uint32_t err_pos, uint64_t epoch) {
        lane_id = lane;
        err_mask = mask;
        first_error_pos = (mask != 0U) ? err_pos : 0xFFFFFFFFU;
        completed_epoch = epoch;
        valid_flag = 1U;
    }
};

static_assert(sizeof(PerLaneStatusSlot) == 32U, "PerLaneStatusSlot must occupy exactly one 32B aligned slot");
static_assert(offsetof(PerLaneStatusSlot, err_mask) == 0U, "err_mask offset must be 0");
static_assert(offsetof(PerLaneStatusSlot, first_error_pos) == 4U, "first_error_pos offset must be 4");
static_assert(offsetof(PerLaneStatusSlot, completed_epoch) == 8U, "completed_epoch offset must be 8");
static_assert(offsetof(PerLaneStatusSlot, lane_id) == 16U, "lane_id offset must be 16");
static_assert(offsetof(PerLaneStatusSlot, valid_flag) == 20U, "valid_flag offset must be 20");
static_assert(offsetof(PerLaneStatusSlot, reserved) == 24U, "reserved offset must be 24");

struct ReducedStatusSummary {
    uint32_t or_err_mask = 0U;
    uint32_t first_error_lane = 0xFFFFFFFFU;
    uint32_t first_error_pos = 0xFFFFFFFFU;
    uint32_t lanes_checked = 0U;
    uint32_t epoch_mismatch_lanes = 0U;
    uint64_t expected_epoch = 0ULL;

    MINDIE_DEVICE_INLINE constexpr bool ok() const {
        return or_err_mask == 0U && epoch_mismatch_lanes == 0U && lanes_checked > 0U;
    }
};

MINDIE_DEVICE_INLINE constexpr ReducedStatusSummary reduce_per_lane_status_or(
    const PerLaneStatusSlot* lanes,
    uint32_t num_lanes,
    uint64_t expected_epoch
) {
    ReducedStatusSummary out{};
    out.expected_epoch = expected_epoch;
    if (lanes == nullptr || num_lanes == 0U) {
        out.or_err_mask = kErrInvalidArgs;
        return out;
    }
    for (uint32_t lane = 0U; lane < num_lanes; ++lane) {
        const PerLaneStatusSlot& s = lanes[lane];
        ++out.lanes_checked;
        if (s.valid_flag == 0U || s.completed_epoch != expected_epoch || s.lane_id != lane) {
            ++out.epoch_mismatch_lanes;
            out.or_err_mask |= kErrEpochMismatch;
            if (out.first_error_lane == 0xFFFFFFFFU) {
                out.first_error_lane = lane;
                out.first_error_pos = s.first_error_pos;
            }
        }
        if (s.err_mask != 0U) {
            out.or_err_mask |= s.err_mask;
            if (out.first_error_lane == 0xFFFFFFFFU) {
                out.first_error_lane = lane;
                out.first_error_pos = s.first_error_pos;
            }
        }
    }
    return out;
}

// Device/host deterministic metadata producer for one step:
// 1) Requires explicit split_slots_capacity (NO default!) and validates fixed.validate(num_lanes),
//    status_lane_capacity, and checked byte extents BEFORE clearing or publishing ANY split slot.
// 2) Assigns BOTH clearing and publication of each row r exclusively to lane (r % num_lanes),
//    eliminating cross-lane write races under arbitrary lane ordering or concurrent execution.
// 3) Rejects active_rows > max_rows, unready headers, or req_splits > max_splits BEFORE publication.
// 4) Publishes per-row valid splits tagged with full 64-bit epoch & snapshot generations.
MINDIE_DEVICE_INLINE uint32_t produce_paged_tiling_metadata(
    const PagedAttnFixedDescriptor& fixed,
    const PagedAttnDynamicInputHeader& header,
    const PagedAttnDynamicRowInput* row_inputs,
    PagedAttnSplitSlot* split_slots_out,
    PerLaneStatusSlot* lane_status,
    uint32_t lane_id,
    uint32_t num_lanes,
    uint64_t split_slots_capacity
) {
    if (split_slots_out == nullptr || lane_status == nullptr || num_lanes == 0U || lane_id >= num_lanes) {
        return kErrInvalidArgs;
    }
    // Validate status_lane_capacity and byte extent BEFORE ANY write to lane_status[lane_id] (prevents OOB write!).
    if (fixed.status_lane_capacity < num_lanes || lane_id >= fixed.status_lane_capacity ||
        static_cast<uint64_t>(fixed.status_lane_capacity) >
            UINT64_MAX / static_cast<uint64_t>(sizeof(PerLaneStatusSlot))) {
        return kErrLaneCapacityTooSmall;
    }
    lane_status[lane_id].clear_for_lane(lane_id);

    // R2-05: Validate fixed descriptor AND checked split-slot capacity/byte extent BEFORE touching split_slots_out!
    uint32_t lane_err = fixed.validate(num_lanes);
    uint32_t first_err_pos = 0xFFFFFFFFU;
    if (lane_err != kStatusOk) {
        lane_status[lane_id].commit(lane_id, lane_err, 0U, header.epoch);
        return lane_err;
    }

    const uint64_t total_slots = fixed.total_split_slots();
    uint64_t required_split_bytes = 0ULL;
    if (total_slots == 0ULL ||
        !fixed.checked_split_slots_bytes(&required_split_bytes) ||
        split_slots_capacity < total_slots ||
        split_slots_capacity > UINT64_MAX / static_cast<uint64_t>(sizeof(PagedAttnSplitSlot)) ||
        required_split_bytes > split_slots_capacity * static_cast<uint64_t>(sizeof(PagedAttnSplitSlot))) {
        lane_status[lane_id].commit(lane_id, kErrInvalidArgs, 0U, header.epoch);
        return kErrInvalidArgs;
    }

    // Step 1: Every lane clears ALL max_splits slots for ITS OWN rows (r = lane_id; r < max_rows; r += num_lanes).
    // Clearing and publication share the exact same per-row lane ownership, guaranteeing zero cross-lane race!
    for (uint32_t r = lane_id; r < fixed.max_rows; r += num_lanes) {
        const uint64_t row_base = static_cast<uint64_t>(r) * static_cast<uint64_t>(fixed.max_splits);
        for (uint32_t s = 0U; s < fixed.max_splits; ++s) {
            split_slots_out[row_base + s].invalidate();
        }
    }
    if (header.slot_id != static_cast<uint64_t>(fixed.slot_id) || header.kv_content_gen == 0ULL) {
        lane_err |= kErrInvalidArgs;
        lane_status[lane_id].commit(lane_id, lane_err, 0U, header.epoch);
        return lane_err;
    }
    if (header.ready_event_seq == 0ULL) {
        lane_err |= kErrEpochMismatch;
        lane_status[lane_id].commit(lane_id, lane_err, 0U, header.epoch);
        return lane_err;
    }
    if (header.active_rows > static_cast<uint64_t>(fixed.max_rows)) {
        lane_err |= kErrActiveRowsOverflow;
        lane_status[lane_id].commit(lane_id, lane_err, static_cast<uint32_t>(header.active_rows), header.epoch);
        return lane_err;
    }
    const uint32_t active_rows_u32 = static_cast<uint32_t>(header.active_rows);
    if (active_rows_u32 > 0U && row_inputs == nullptr) {
        lane_err |= kErrInvalidArgs;
        lane_status[lane_id].commit(lane_id, lane_err, 0U, header.epoch);
        return lane_err;
    }

    // Step 2: Validate and publish active rows exclusively owned by this lane.
    for (uint32_t r = lane_id; r < active_rows_u32; r += num_lanes) {
        const PagedAttnDynamicRowInput& row = row_inputs[r];
        if (row.requested_splits <= 0 || static_cast<uint32_t>(row.requested_splits) > fixed.max_splits) {
            lane_err |= kErrSplitOverflow;
            if (first_err_pos == 0xFFFFFFFFU) {
                first_err_pos = r;
            }
            continue;
        }
        if (row.q_len < 0 || row.kv_len < 0 || row.page_offset < 0 || row.causal_tail_len < 0) {
            lane_err |= kErrInvalidArgs;
            if (first_err_pos == 0xFFFFFFFFU) {
                first_err_pos = r;
            }
            continue;
        }
        uint32_t eff_kv_len = 0U;
        if (row.q_len > 0 && row.kv_len > 0) {
            if (fixed.causal_mask_enable != 0U) {
                eff_kv_len = row.kv_len > row.causal_tail_len
                                 ? static_cast<uint32_t>(row.kv_len - row.causal_tail_len)
                                 : 0U;
            } else {
                eff_kv_len = static_cast<uint32_t>(row.kv_len);
            }
        }
        if (eff_kv_len == 0U) {
            // Valid empty/masked row -> zero active split slots (already invalidated above).
            continue;
        }
        const uint32_t start_page = static_cast<uint32_t>(row.page_offset);
        if (start_page >= fixed.max_pages_per_row) {
            // Fail closed BEFORE any KV read/write (never silently drop non-empty KV range!).
            lane_err |= kErrSplitOverflow;
            if (first_err_pos == 0xFFFFFFFFU) {
                first_err_pos = r;
            }
            continue;
        }
        const uint64_t avail_pages = static_cast<uint64_t>(fixed.max_pages_per_row - start_page);
        const uint64_t max_toks = avail_pages * static_cast<uint64_t>(fixed.page_size);
        if (static_cast<uint64_t>(eff_kv_len) > max_toks) {
            // Fail closed on KV/page capacity overflow (Supplement §6.1: reject, never silently truncate!).
            lane_err |= kErrSplitOverflow;
            if (first_err_pos == 0xFFFFFFFFU) {
                first_err_pos = r;
            }
            continue;
        }
        const uint32_t needed_pages = static_cast<uint32_t>(a5::ceil_div_u64(eff_kv_len, fixed.page_size));
        const uint32_t req_splits = static_cast<uint32_t>(row.requested_splits);
        const uint32_t actual_splits = req_splits < needed_pages ? req_splits : needed_pages;
        const uint32_t base_pages = needed_pages / actual_splits;
        const uint32_t rem_pages = needed_pages % actual_splits;

        uint32_t cur_page_rel = 0U;
        for (uint32_t s = 0U; s < actual_splits; ++s) {
            const uint32_t span_pages = base_pages + (s < rem_pages ? 1U : 0U);
            const uint32_t tok_beg = cur_page_rel * fixed.page_size;
            const uint32_t tok_raw_end = (cur_page_rel + span_pages) * fixed.page_size;
            const uint32_t tok_end = tok_raw_end < eff_kv_len ? tok_raw_end : eff_kv_len;
            PagedAttnSplitSlot& dst =
                split_slots_out[static_cast<uint64_t>(r) * static_cast<uint64_t>(fixed.max_splits) + s];
            dst.valid = (tok_end > tok_beg) ? 1U : 0U;
            dst.row_idx = r;
            dst.split_idx = s;
            dst.split_count = actual_splits;
            dst.page_begin = start_page + cur_page_rel;
            dst.page_end = start_page + cur_page_rel + span_pages;
            dst.tok_begin = tok_beg;
            dst.tok_end = tok_end;
            dst.published_epoch = (dst.valid != 0U) ? header.epoch : 0ULL;
            dst.kv_content_gen = (dst.valid != 0U) ? header.kv_content_gen : 0ULL;
            dst.scale_content_gen = (dst.valid != 0U) ? header.scale_content_gen : 0ULL;
            dst.ready_event_seq = (dst.valid != 0U) ? header.ready_event_seq : 0ULL;
            cur_page_rel += span_pages;
        }
    }
    lane_status[lane_id].commit(lane_id, lane_err, first_err_pos, header.epoch);
    return lane_err;
}

// ---------------------------------------------------------------------------
// 4. Paired Sparse Gather, FIRST/REUSE Snapshot Key, & Split-KV Reducer
// ---------------------------------------------------------------------------
struct PairedGatherEntry {
    int32_t phys_page_0 = -1;
    int32_t phys_page_1 = -1;
    uint8_t valid_0 = 0U;
    uint8_t valid_1 = 0U;
    uint32_t logical_order = 0U;
};

struct PairedGatherSummary {
    bool ok = false;
    uint32_t valid_entries = 0U;
    uint64_t physical_bytes_loaded = 0ULL;
    uint32_t invalid_page_errors = 0U;
};

MINDIE_DEVICE_INLINE PairedGatherSummary validate_paired_gather(
    const PairedGatherEntry* entries,
    uint32_t count,
    uint64_t kv_page_stride_bytes,
    uint64_t page_payload_bytes,
    uint64_t kv_alloc_bytes
) {
    PairedGatherSummary out{};
    if (entries == nullptr && count > 0U) {
        return out;
    }
    for (uint32_t i = 0U; i < count; ++i) {
        const PairedGatherEntry& e = entries[i];
        // Enforce monotonic logical order preservation.
        if (i > 0U && e.logical_order <= entries[i - 1U].logical_order) {
            return out;
        }
        bool side0_ok = false;
        bool side1_ok = false;
        if (e.valid_0 != 0U) {
            uint64_t off0 = 0ULL;
            if (e.phys_page_0 < 0 ||
                !a5::checked_byte_offset_u64(
                    0ULL,
                    static_cast<uint64_t>(e.phys_page_0),
                    kv_page_stride_bytes,
                    page_payload_bytes,
                    kv_alloc_bytes,
                    &off0
                )) {
                ++out.invalid_page_errors;
                continue;
            }
            side0_ok = true;
            ++out.valid_entries;
        }
        if (e.valid_1 != 0U) {
            uint64_t off1 = 0ULL;
            if (e.phys_page_1 < 0 ||
                !a5::checked_byte_offset_u64(
                    0ULL,
                    static_cast<uint64_t>(e.phys_page_1),
                    kv_page_stride_bytes,
                    page_payload_bytes,
                    kv_alloc_bytes,
                    &off1
                )) {
                ++out.invalid_page_errors;
                continue;
            }
            side1_ok = true;
            ++out.valid_entries;
        }
        // Physical bytes deduplicated when both valid sides point to the same physical page.
        if (side0_ok && side1_ok && e.phys_page_0 == e.phys_page_1) {
            out.physical_bytes_loaded += page_payload_bytes;
        } else {
            if (side0_ok) {
                out.physical_bytes_loaded += page_payload_bytes;
            }
            if (side1_ok) {
                out.physical_bytes_loaded += page_payload_bytes;
            }
        }
    }
    out.ok = (out.invalid_page_errors == 0U);
    return out;
}

struct SparseSnapshotKey {
    uint64_t request_or_prefix_id = 0ULL;
    uint64_t seq_generation = 0ULL;
    uint64_t page_table_hash = 0ULL;
    uint64_t kv_content_generation = 0ULL;
    uint64_t scale_generation = 0ULL;
    uint64_t selection_order_hash = 0ULL;
    uint32_t effective_len = 0U;
    uint32_t layout_id = 0U;
    uint32_t dtype_id = 0U;
    uint32_t device_id = 0U;
    uint32_t slot_id = 0U;

    MINDIE_DEVICE_INLINE constexpr bool equals(const SparseSnapshotKey& other) const {
        return request_or_prefix_id == other.request_or_prefix_id &&
               seq_generation == other.seq_generation &&
               page_table_hash == other.page_table_hash &&
               kv_content_generation == other.kv_content_generation &&
               scale_generation == other.scale_generation &&
               selection_order_hash == other.selection_order_hash &&
               effective_len == other.effective_len &&
               layout_id == other.layout_id &&
               dtype_id == other.dtype_id &&
               device_id == other.device_id &&
               slot_id == other.slot_id;
    }
};

// Strictly enables FIRST/REUSE snapshot ONLY when T_first + r*T_reuse < (r+1)*T_direct
// AND T_reuse < T_direct (if T_reuse >= T_direct, increasing r can NEVER amortize).
// Uses FP32 (float) because Ascend A5 AI Core scalar units forbid FP64 (double).
MINDIE_DEVICE_INLINE constexpr bool should_enable_sparse_reuse(
    float t_first_us,
    float t_reuse_us,
    float t_direct_us,
    uint32_t reuse_count
) {
    if (reuse_count == 0U || t_first_us <= 0.0F || t_reuse_us <= 0.0F || t_direct_us <= 0.0F) {
        return false;
    }
    if (t_reuse_us >= t_direct_us) {
        return false;
    }
    const float lhs = t_first_us + static_cast<float>(reuse_count) * t_reuse_us;
    const float rhs = static_cast<float>(reuse_count + 1U) * t_direct_us;
    return lhs < rhs;
}

// Split-KV normalized (O_i, LSE_i) reducer strictly delegating to schedules::PartialOLseAccumulator.
template <typename ExpFn, typename LogFn>
MINDIE_DEVICE_INLINE float reduce_split_kv_normalized(
    const float* split_o_rows,
    const float* split_lse,
    uint32_t num_splits,
    uint32_t head_dim,
    float* out_o,
    ExpFn&& exp_fn,
    LogFn&& log_fn
) {
    schedules::PartialOLseAccumulator acc;
    for (uint32_t s = 0U; s < num_splits; ++s) {
        const float* src_o = split_o_rows + static_cast<uint64_t>(s) * static_cast<uint64_t>(head_dim);
        acc.merge_partial(out_o, src_o, split_lse[s], head_dim, exp_fn, log_fn);
    }
    acc.finalize_empty(out_o, head_dim);
    return acc.lse;
}

// ---------------------------------------------------------------------------
// 5. Shadow Write-Set Commit Guard for Stateful Batch Operations
// ---------------------------------------------------------------------------
// Validates ALL request slots in the batch BEFORE committing any live slot.
// Any error anywhere in the batch aborts ALL live commits (zero partial commits).
MINDIE_DEVICE_INLINE uint32_t validate_stateful_batch_slots(
    const int32_t* slot_ids,
    const uint32_t* accept_lens,
    uint32_t num_requests,
    uint32_t num_heads,
    uint32_t num_candidates,
    uint64_t state_slot_stride_bytes,
    uint64_t state_alloc_bytes,
    bool use_conv,
    uint64_t conv_total_bytes,
    uint64_t conv_alloc_bytes,
    uint32_t* out_first_bad_req
) {
    uint32_t batch_err = kStatusOk;
    uint32_t first_bad = 0xFFFFFFFFU;
    if (slot_ids == nullptr || num_requests == 0U || num_heads == 0U) {
        if (out_first_bad_req) {
            *out_first_bad_req = 0U;
        }
        return kErrInvalidArgs;
    }
    for (uint32_t r = 0U; r < num_requests; ++r) {
        if (accept_lens != nullptr) {
            const uint32_t raw_acc = accept_lens[r];
            if (static_cast<int32_t>(raw_acc) < 0 || raw_acc > num_candidates) {
                batch_err |= kErrInvalidArgs;
                if (first_bad == 0xFFFFFFFFU) {
                    first_bad = r;
                }
            }
        }
        const int32_t sid = slot_ids[r];
        if (sid < 0) {
            continue;
        }
        // Check uniqueness against all other positive slots in batch.
        for (uint32_t other = r + 1U; other < num_requests; ++other) {
            if (slot_ids[other] == sid) {
                batch_err |= kErrInvalidPageId;  // kErrDuplicateSlot bit = 1<<2
                if (first_bad == 0xFFFFFFFFU) {
                    first_bad = other;
                }
            }
        }
        uint64_t slot_off = 0ULL;
        if (!a5::checked_byte_offset_u64(
                0ULL,
                static_cast<uint64_t>(sid),
                state_slot_stride_bytes,
                state_slot_stride_bytes,
                state_alloc_bytes,
                &slot_off
            )) {
            batch_err |= kErrScaleOutOfBounds;  // kErrSlotOutOfBounds bit = 1<<3
            if (first_bad == 0xFFFFFFFFU) {
                first_bad = r;
            }
        }
        if (use_conv) {
            const uint64_t conv_slot_head = static_cast<uint64_t>(sid) * static_cast<uint64_t>(num_heads);
            uint64_t conv_off = 0ULL;
            if (!a5::checked_byte_offset_u64(
                    0ULL,
                    conv_slot_head + static_cast<uint64_t>(num_heads - 1U),
                    conv_total_bytes,
                    conv_total_bytes,
                    conv_alloc_bytes,
                    &conv_off
                )) {
                batch_err |= kErrActiveRowsOverflow;  // kErrConvOutOfBounds bit = 1<<4
                if (first_bad == 0xFFFFFFFFU) {
                    first_bad = r;
                }
            }
        }
    }
    if (out_first_bad_req) {
        *out_first_bad_req = first_bad;
    }
    return batch_err;
}

}  // namespace tiling_meta
}  // namespace mindie_kernel

#endif  // MINDIE_KERNEL_NATIVE_A5_TILING_META_HPP_
