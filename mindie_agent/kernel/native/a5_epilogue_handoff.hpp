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

/* Clean-room Ascend A5 Fixpipe -> AIV Zero-HBM-Spill Epilogue Handoff Header.
 *
 * [Role]
 *   Enforce the complete 1C2V epilogue slot lifecycle:
 *     IDLE -> AIC_PRODUCING -> HANDOFF_VISIBLE -> AIV_CONSUMING -> IDLE (reusable)
 *   including mandatory zero-valid-row tail AIV release (preventing tail-block
 *   deadlock or premature AIC overwrite) and strictly separating logical saved
 *   bytes (net of added scale/metadata/tail overhead) from measured HBM/latency.
 * [Invariants]
 *   - Reuses a5_tile_primitives.hpp CrossCoreFlagWithReverse, PipeEventRing,
 *     and mix_aic_tag (zero proprietary CANN headers).
 *   - AIC cannot reuse a slot until ALL NumAivConsumers (default 2) have
 *     explicitly confirmed consumption (including zero-valid-row tail AIVs!).
 *   - Logical byte savings NEVER auto-convert into claimed HBM or latency gains.
 */

#ifndef MINDIE_KERNEL_NATIVE_A5_EPILOGUE_HANDOFF_HPP_
#define MINDIE_KERNEL_NATIVE_A5_EPILOGUE_HANDOFF_HPP_

#include <stddef.h>
#include <stdint.h>

#include "a5_tile_primitives.hpp"

namespace mindie_kernel {
namespace a5 {

enum class EpilogueSlotState : uint8_t {
    IDLE = 0,
    AIC_PRODUCING = 1,
    HANDOFF_VISIBLE = 2,
    AIV_CONSUMING = 3,
};

enum class HandoffStatus : uint8_t {
    OK = 0,
    ERR_INVALID_SLOT = 1,
    ERR_INVALID_CONSUMER = 2,
    ERR_SLOT_NOT_IDLE = 3,
    ERR_MISSING_TAIL_RELEASE = 4,
    ERR_NOT_VISIBLE = 5,
    ERR_DUPLICATE_ACK = 6,
    ERR_GENERATION_MISMATCH = 7,
};

enum class HandoffExecutionKind : uint8_t {
    FSM_PROTOCOL_MODEL = 0,
    NATIVE_MIX_FFTS_HARDWARE = 1,
};

struct EpilogueSlotMeta {
    EpilogueSlotState state = EpilogueSlotState::IDLE;
    uint64_t tile_generation = 0ULL;
    uint32_t valid_rows = 0U;
    uint32_t valid_cols = 0U;
    uint32_t aiv_started_mask = 0U;
    uint32_t aiv_acked_mask = 0U;
    uint32_t zero_valid_tail_releases = 0U;
    bool external_output_preserved = true;
};

template <uint32_t Depth = 2U, uint32_t NumAivConsumers = 2U, bool EmitHardwareSync = false>
struct EpilogueHandoffRing {
    static_assert(Depth >= 2U && (Depth & (Depth - 1U)) == 0U, "Depth must be power-of-two >= 2");
    static_assert(NumAivConsumers >= 1U && NumAivConsumers <= 8U, "NumAivConsumers must be in [1, 8]");

    static constexpr uint32_t kFullConsumerMask = (1U << NumAivConsumers) - 1U;
    static constexpr HandoffExecutionKind kExecutionKind =
        (EmitHardwareSync && (MINDIE_IS_DEVICE_COMPILE != 0))
            ? HandoffExecutionKind::NATIVE_MIX_FFTS_HARDWARE
            : HandoffExecutionKind::FSM_PROTOCOL_MODEL;

    PipeEventRing<Depth> ring{};
    CrossCoreFlagWithReverse sync_flags{0U, 1U, Depth};
    EpilogueSlotMeta slots[Depth]{};
    uint64_t next_generation = 1ULL;
    uint64_t completed_tiles = 0ULL;
    uint64_t payload_rows_consumed = 0ULL;
    uint64_t zero_valid_tail_releases_total = 0ULL;
    uint64_t missing_release_faults = 0ULL;

    MINDIE_DEVICE_INLINE constexpr void reset(uint16_t fwd_flag = 0U, uint16_t rev_flag = 1U) {
        ring = PipeEventRing<Depth>{};
        sync_flags = CrossCoreFlagWithReverse(fwd_flag, rev_flag, Depth);
        for (uint32_t i = 0U; i < Depth; ++i) {
            slots[i] = EpilogueSlotMeta{};
        }
        next_generation = 1ULL;
        completed_tiles = 0ULL;
        payload_rows_consumed = 0ULL;
        zero_valid_tail_releases_total = 0ULL;
        missing_release_faults = 0ULL;
    }

    // Explicitly refuses claiming native 1C2V MIX hardware Fixpipe handoff from host/AIV FSM probes (R40/R2-26).
    MINDIE_DEVICE_INLINE constexpr bool can_claim_native_mix_handoff() const {
        return kExecutionKind == HandoffExecutionKind::NATIVE_MIX_FFTS_HARDWARE &&
               completed_tiles > 0ULL &&
               (payload_rows_consumed > 0ULL || zero_valid_tail_releases_total > 0ULL) &&
               !has_unreleased_consumers();
    }

    MINDIE_DEVICE_INLINE constexpr bool slot_reusable(uint32_t slot_idx) const {
        return slot_idx < Depth && slots[slot_idx].state == EpilogueSlotState::IDLE;
    }

    // Step 1 (AIC): acquire IDLE slot and begin Fixpipe production.
    // Fails closed with ERR_MISSING_TAIL_RELEASE if any consumer failed to ack prior tile!
    MINDIE_DEVICE_INLINE HandoffStatus aic_begin_produce(
        uint32_t valid_rows,
        uint32_t valid_cols,
        uint32_t* out_slot_idx,
        uint64_t* out_generation
    ) {
        const uint32_t slot_idx = ring.produce_slot();
        EpilogueSlotMeta& slot = slots[slot_idx];
        if (slot.state != EpilogueSlotState::IDLE) {
            if ((slot.state == EpilogueSlotState::HANDOFF_VISIBLE ||
                 slot.state == EpilogueSlotState::AIV_CONSUMING) &&
                slot.aiv_acked_mask != kFullConsumerMask) {
                ++missing_release_faults;
                return HandoffStatus::ERR_MISSING_TAIL_RELEASE;
            }
            return HandoffStatus::ERR_SLOT_NOT_IDLE;
        }
        if constexpr (EmitHardwareSync) {
            sync_flags.produce_acquire_multi(NumAivConsumers);
        }
        slot.state = EpilogueSlotState::AIC_PRODUCING;
        slot.tile_generation = next_generation++;
        slot.valid_rows = valid_rows;
        slot.valid_cols = valid_cols;
        slot.aiv_started_mask = 0U;
        slot.aiv_acked_mask = 0U;
        slot.zero_valid_tail_releases = 0U;
        if (out_slot_idx) {
            *out_slot_idx = slot_idx;
        }
        if (out_generation) {
            *out_generation = slot.tile_generation;
        }
        return HandoffStatus::OK;
    }

    // Step 2 (AIC): publish Fixpipe handoff visible to ALL AIV consumers.
    MINDIE_DEVICE_INLINE HandoffStatus aic_publish_handoff(uint32_t slot_idx, uint64_t expected_gen) {
        if (slot_idx >= Depth) {
            return HandoffStatus::ERR_INVALID_SLOT;
        }
        EpilogueSlotMeta& slot = slots[slot_idx];
        if (slot.state != EpilogueSlotState::AIC_PRODUCING) {
            return HandoffStatus::ERR_SLOT_NOT_IDLE;
        }
        if (slot.tile_generation != expected_gen) {
            return HandoffStatus::ERR_GENERATION_MISMATCH;
        }
        slot.state = EpilogueSlotState::HANDOFF_VISIBLE;
        if constexpr (EmitHardwareSync) {
            sync_flags.produce_commit(2U);
        } else {
            sync_flags.record_send();
        }
        ring.advance_produce();
        return HandoffStatus::OK;
    }

    // Compute per-AIV row slice [row_begin, row_end) for a tile with valid_rows.
    // On small tail tiles (e.g. valid_rows <= split), AIV1 gets an empty slice [valid_rows, valid_rows)!
    MINDIE_DEVICE_INLINE static constexpr void partition_rows_for_aiv(
        uint32_t tile_m,
        uint32_t valid_rows,
        uint32_t aiv_id,
        uint32_t* out_row_begin,
        uint32_t* out_row_end
    ) {
        const uint32_t base = (tile_m + NumAivConsumers - 1U) / NumAivConsumers;
        const uint32_t raw_beg = aiv_id * base;
        const uint32_t raw_end = raw_beg + base;
        const uint32_t beg = raw_beg < valid_rows ? raw_beg : valid_rows;
        const uint32_t end = raw_end < valid_rows ? raw_end : valid_rows;
        if (out_row_begin) {
            *out_row_begin = beg;
        }
        if (out_row_end) {
            *out_row_end = end;
        }
    }

    // Step 3 (AIV): consume valid rows OR execute mandatory zero-valid-row tail release.
    // Every AIV subblock MUST invoke this for every tile so reverse credits never stall!
    template <typename ConsumePayloadFn>
    MINDIE_DEVICE_INLINE HandoffStatus aiv_consume_and_release(
        uint32_t slot_idx,
        uint32_t aiv_id,
        uint64_t expected_gen,
        uint32_t tile_m,
        ConsumePayloadFn&& consume_rows_fn
    ) {
        if (slot_idx >= Depth) {
            return HandoffStatus::ERR_INVALID_SLOT;
        }
        if (aiv_id >= NumAivConsumers) {
            return HandoffStatus::ERR_INVALID_CONSUMER;
        }
        EpilogueSlotMeta& slot = slots[slot_idx];
        if (slot.state != EpilogueSlotState::HANDOFF_VISIBLE &&
            slot.state != EpilogueSlotState::AIV_CONSUMING) {
            return HandoffStatus::ERR_NOT_VISIBLE;
        }
        if (slot.tile_generation != expected_gen) {
            return HandoffStatus::ERR_GENERATION_MISMATCH;
        }
        const uint32_t bit = 1U << aiv_id;
        if ((slot.aiv_acked_mask & bit) != 0U) {
            return HandoffStatus::ERR_DUPLICATE_ACK;
        }

        if constexpr (EmitHardwareSync) {
            sync_flags.consume_wait();
        }
        slot.state = EpilogueSlotState::AIV_CONSUMING;
        slot.aiv_started_mask |= bit;

        uint32_t row_beg = 0U;
        uint32_t row_end = 0U;
        partition_rows_for_aiv(tile_m, slot.valid_rows, aiv_id, &row_beg, &row_end);
        if (row_end > row_beg && slot.valid_cols > 0U) {
            consume_rows_fn(slot_idx, row_beg, row_end, slot.valid_cols);
            payload_rows_consumed += static_cast<uint64_t>(row_end - row_beg);
        } else {
            // Mandatory zero-valid-row tail release: touches ZERO payload bytes while releasing credit!
            ++slot.zero_valid_tail_releases;
            ++zero_valid_tail_releases_total;
        }

        if constexpr (EmitHardwareSync) {
            sync_flags.consume_ack_consumer(aiv_id, 2U);
        }
        slot.aiv_acked_mask |= bit;
        if (slot.aiv_acked_mask == kFullConsumerMask) {
            slot.state = EpilogueSlotState::IDLE;
            ring.advance_consume();
            ++completed_tiles;
            if constexpr (!EmitHardwareSync) {
                sync_flags.record_ack();
            }
        }
        return HandoffStatus::OK;
    }

    // Split-core 1C2V MIX hardware producer acquire (runs exclusively on AIC core with EmitHardwareSync=true).
    // On dav-3510 1C2V MIX, reverse_flag_id is a hardware 1C2V group barrier releasing AIC only after ALL
    // NumAivConsumers have executed consume_ack() on reverse_flag_id.
    MINDIE_DEVICE_INLINE HandoffStatus aic_mix_begin_slot(
        uint32_t valid_rows,
        uint32_t valid_cols,
        uint32_t* out_slot_idx,
        uint64_t* out_generation
    ) {
        const uint32_t slot_idx = ring.produce_slot();
        if constexpr (EmitHardwareSync) {
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310__) || defined(__DAV_C310_VEC__)
            sync_flags.produce_acquire();
#else
            sync_flags.produce_acquire_multi(NumAivConsumers);
#endif
        } else if (sync_flags.needs_reverse_wait()) {
            return HandoffStatus::ERR_MISSING_TAIL_RELEASE;
        }
        EpilogueSlotMeta& slot = slots[slot_idx];
        slot.state = EpilogueSlotState::AIC_PRODUCING;
        slot.tile_generation = next_generation++;
        slot.valid_rows = valid_rows;
        slot.valid_cols = valid_cols;
        slot.aiv_started_mask = 0U;
        slot.aiv_acked_mask = 0U;
        slot.zero_valid_tail_releases = 0U;
        if (out_slot_idx) {
            *out_slot_idx = slot_idx;
        }
        if (out_generation) {
            *out_generation = slot.tile_generation;
        }
        return HandoffStatus::OK;
    }

    // Split-core 1C2V MIX hardware producer publish (runs exclusively on AIC core after writing slot payload).
    MINDIE_DEVICE_INLINE HandoffStatus aic_mix_publish_slot(uint32_t slot_idx, uint64_t expected_gen) {
        if (slot_idx >= Depth) {
            return HandoffStatus::ERR_INVALID_SLOT;
        }
        EpilogueSlotMeta& slot = slots[slot_idx];
        if (slot.state != EpilogueSlotState::AIC_PRODUCING) {
            return HandoffStatus::ERR_SLOT_NOT_IDLE;
        }
        if (slot.tile_generation != expected_gen) {
            return HandoffStatus::ERR_GENERATION_MISMATCH;
        }
        slot.state = EpilogueSlotState::HANDOFF_VISIBLE;
        if constexpr (EmitHardwareSync) {
            sync_flags.produce_commit(2U);
        } else {
            sync_flags.record_send();
        }
        payload_rows_consumed += static_cast<uint64_t>(slot.valid_rows);
        ring.advance_produce();
        return HandoffStatus::OK;
    }

    // Split-core 1C2V MIX hardware consumer step (runs independently on each AIV subblock 0..NumAivConsumers-1).
    // Waits on forward FFTS flag, processes its row partition OR records a zero-valid-row tail release, and
    // ALWAYS emits its dedicated reverse FFTS ack flag (reverse_flag_id + aiv_id) so AIC never deadlocks.
    template <typename ConsumePayloadFn>
    MINDIE_DEVICE_INLINE HandoffStatus aiv_mix_consume_and_release(
        uint32_t aiv_id,
        uint32_t tile_m,
        uint32_t valid_rows,
        uint32_t valid_cols,
        ConsumePayloadFn&& consume_rows_fn
    ) {
        if (aiv_id >= NumAivConsumers) {
            return HandoffStatus::ERR_INVALID_CONSUMER;
        }
        const uint32_t slot_idx = ring.consume_slot();
        if constexpr (EmitHardwareSync) {
            sync_flags.consume_wait();
        }
        uint32_t row_beg = 0U;
        uint32_t row_end = 0U;
        partition_rows_for_aiv(tile_m, valid_rows, aiv_id, &row_beg, &row_end);
        if (row_end > row_beg && valid_cols > 0U) {
            consume_rows_fn(slot_idx, row_beg, row_end, valid_cols);
            payload_rows_consumed += static_cast<uint64_t>(row_end - row_beg);
        } else {
            ++slots[slot_idx].zero_valid_tail_releases;
            ++zero_valid_tail_releases_total;
        }
        if constexpr (EmitHardwareSync) {
#if defined(__DAV_C310_VEC__) || defined(__DAV_C310__) || defined(__DAV_C310_CUBE__)
            sync_flags.consume_ack(2U);
#else
            sync_flags.consume_ack_consumer(aiv_id, 2U);
#endif
        }
        slots[slot_idx].state = EpilogueSlotState::IDLE;
        ring.advance_consume();
        ++completed_tiles;
        return HandoffStatus::OK;
    }

    MINDIE_DEVICE_INLINE void aic_drain_reverse_acks() {
        if constexpr (EmitHardwareSync) {
#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310__) || defined(__DAV_C310_VEC__)
            sync_flags.drain_reverse_acks(1U);
#else
            sync_flags.drain_reverse_acks(NumAivConsumers);
#endif
            completed_tiles = sync_flags.acked;
            for (uint32_t i = 0U; i < Depth; ++i) {
                slots[i].state = EpilogueSlotState::IDLE;
            }
        }
    }

    MINDIE_DEVICE_INLINE constexpr bool has_unreleased_consumers() const {
        for (uint32_t i = 0U; i < Depth; ++i) {
            if (slots[i].state != EpilogueSlotState::IDLE) {
                return true;
            }
        }
        return false;
    }
};

// ---------------------------------------------------------------------------
// Strict Separation of Logical Saved Bytes vs Measured HBM / Latency
// ---------------------------------------------------------------------------
struct EpilogueByteAccounting {
    uint64_t logical_eliminated_intermediate_bytes = 0ULL;
    uint64_t added_scale_bytes = 0ULL;
    uint64_t added_metadata_bytes = 0ULL;
    uint64_t added_tail_padding_bytes = 0ULL;
    uint64_t materialized_output_bytes = 0ULL;

    bool has_measured_hbm = false;
    uint64_t measured_hbm_bytes_baseline = 0ULL;
    uint64_t measured_hbm_bytes_fused = 0ULL;

    bool has_measured_latency = false;
    float measured_latency_us_baseline = 0.0F;
    float measured_latency_us_fused = 0.0F;

    MINDIE_DEVICE_INLINE constexpr uint64_t total_added_overhead_bytes() const {
        return added_scale_bytes + added_metadata_bytes + added_tail_padding_bytes;
    }

    MINDIE_DEVICE_INLINE constexpr uint64_t net_logical_saved_bytes() const {
        const uint64_t overhead = total_added_overhead_bytes();
        return logical_eliminated_intermediate_bytes > overhead
                   ? (logical_eliminated_intermediate_bytes - overhead)
                   : 0ULL;
    }

    // Explicitly refuse fabricating measured HBM savings from logical 4*M*N estimates!
    MINDIE_DEVICE_INLINE constexpr bool can_claim_hbm_reduction() const {
        return has_measured_hbm && measured_hbm_bytes_fused < measured_hbm_bytes_baseline;
    }

    MINDIE_DEVICE_INLINE constexpr bool can_claim_latency_speedup() const {
        return has_measured_latency && measured_latency_us_baseline > 0.0F &&
               measured_latency_us_fused > 0.0F &&
               measured_latency_us_fused < measured_latency_us_baseline;
    }

    MINDIE_DEVICE_INLINE static constexpr EpilogueByteAccounting for_dense_bf16_intermediate(
        uint64_t m_dim,
        uint64_t n_dim,
        uint64_t added_scale,
        uint64_t added_meta,
        uint64_t added_tail,
        uint64_t materialized_out
    ) {
        EpilogueByteAccounting acc{};
        // 1 write + 1 reread of [M, N] BF16 (2 B/elem) = 2 * M * N * 2 = 4 * M * N bytes
        acc.logical_eliminated_intermediate_bytes = 2ULL * m_dim * n_dim * 2ULL;
        acc.added_scale_bytes = added_scale;
        acc.added_metadata_bytes = added_meta;
        acc.added_tail_padding_bytes = added_tail;
        acc.materialized_output_bytes = materialized_out;
        return acc;
    }
};

}  // namespace a5
}  // namespace mindie_kernel

#endif  // MINDIE_KERNEL_NATIVE_A5_EPILOGUE_HANDOFF_HPP_
