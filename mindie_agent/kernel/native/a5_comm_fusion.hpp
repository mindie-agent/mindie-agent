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

/* Clean-room dual-die compute-communication fusion descriptors, DeepEP route
 * record framing, pre-launch transpose validation, and per-direction per-peer
 * slot & credit state machine with a disjoint reserved control ring.
 *
 * [Role] Provide deterministic host/device-compilable C++17/C++20 structures
 *   and invariants synchronized with mindie_agent/contracts/comm_fusion.py and
 *   mindie_agent/kernel/comm_fusion.py (Slice 07).
 * [Invariants]
 *   - Clean-room header-only C++17/C++20 using ONLY <stddef.h> and <stdint.h>
 *     (zero proprietary CANN/ACL/HCCL SDK headers).
 *   - Every data-slot transition enforces sum(slot_counts_by_state) == Depth.
 *   - Strict message key (epoch, src_rank, dst_rank, direction, sequence)
 *     rejects cross-epoch packets, wrong peer/direction, and stale/duplicate ACKs.
 *   - Reserved control ring buffer is disjoint from data slots so credit return,
 *     empty-peer completion, and epoch aborts never deadlock under full saturation.
 */

#ifndef MINDIE_KERNEL_NATIVE_A5_COMM_FUSION_HPP_
#define MINDIE_KERNEL_NATIVE_A5_COMM_FUSION_HPP_

#include <stddef.h>
#include <stdint.h>

#ifndef MINDIE_COMM_DEVICE_INLINE
#if defined(__CCE_AICORE__) || defined(__DAV_C310__) || defined(__DAV_M300__) || defined(__DAV_C220__)
#define MINDIE_COMM_DEVICE_INLINE __aicore__ inline
#define MINDIE_COMM_IS_DEVICE_COMPILE 1
#else
#define MINDIE_COMM_DEVICE_INLINE inline
#define MINDIE_COMM_IS_DEVICE_COMPILE 0
#endif
#endif

namespace mindie_kernel {
namespace comm_fusion {

inline constexpr uint32_t kProtocolVersion = 1U;
inline constexpr uint32_t kDeepEpRowsPerSqe = 6U;
inline constexpr uint32_t kDeepEpSqWqebbLimit = 32768U;

enum class FabricBackend : uint32_t {
    kUbmem = 0U,
    kUrma = 1U,
    kHcomm = 2U,
};

enum class TransferDirection : uint32_t {
    kDispatch = 0U,
    kCombine = 1U,
    kUnidirectional = 2U,
};

enum class SlotState : uint32_t {
    kFree = 0U,
    kReserved = 1U,
    kInFlight = 2U,
    kReady = 3U,
    kConsuming = 4U,
};

enum class ControlOp : uint32_t {
    kCreditReturn = 1U,
    kEmptyPeerDone = 2U,
    kEpochAbort = 3U,
    kDrainAck = 4U,
};

enum class ProtocolStatus : uint32_t {
    kOk = 0U,
    kErrCrossEpoch = 1U,
    kErrWrongPeerOrDir = 2U,
    kErrInvalidSeq = 3U,
    kErrStaleAck = 4U,
    kErrNoCredit = 5U,
    kErrSlotState = 6U,
    kErrTransposeMismatch = 7U,
    kErrCapacityExceeded = 8U,
    kErrControlQueueFull = 9U,
    kErrAborted = 10U,
    kErrEmptyPeerViolation = 11U,
    kErrNotInitialized = 12U,
};

// DMA-aligned 32-byte canonical message key: (epoch, src, dst, direction, sequence).
struct alignas(8) MessageKey {
    uint64_t epoch;
    uint32_t src_rank;
    uint32_t dst_rank;
    uint32_t direction;
    uint32_t reserved0;
    uint64_t sequence;

    MINDIE_COMM_DEVICE_INLINE constexpr bool equals(const MessageKey& other) const {
        return epoch == other.epoch &&
               src_rank == other.src_rank &&
               dst_rank == other.dst_rank &&
               direction == other.direction &&
               sequence == other.sequence;
    }
};
static_assert(sizeof(MessageKey) == 32U, "MessageKey must be exactly 32 bytes");
static_assert(alignof(MessageKey) == 8U, "MessageKey must be 8-byte aligned");

// Fixed-width 32-byte control-plane message transmitted on the reserved control ring.
struct alignas(8) ControlMessage {
    uint64_t epoch;
    uint32_t src_rank;
    uint32_t dst_rank;
    uint32_t direction;
    uint32_t op;
    uint64_t sequence;
};
static_assert(sizeof(ControlMessage) == 32U, "ControlMessage must be exactly 32 bytes");
static_assert(alignof(ControlMessage) == 8U, "ControlMessage must be 8-byte aligned");

// Fixed-width 64-byte slot descriptor tracking source reuse vs destination readability separately.
struct alignas(8) SlotDescriptor {
    MessageKey key;
    uint32_t state;
    uint32_t payload_bytes;
    uint32_t src_reusable;
    uint32_t dst_readable;
    uint64_t reserved_flags;
    uint64_t reserved_pad;
};
static_assert(sizeof(SlotDescriptor) == 64U, "SlotDescriptor must be exactly 64 bytes");
static_assert(alignof(SlotDescriptor) == 8U, "SlotDescriptor must be 8-byte aligned");

struct SlotStateCounts {
    uint32_t free;
    uint32_t reserved;
    uint32_t in_flight;
    uint32_t ready;
    uint32_t consuming;

    MINDIE_COMM_DEVICE_INLINE constexpr uint32_t total() const {
        return free + reserved + in_flight + ready + consuming;
    }

    MINDIE_COMM_DEVICE_INLINE constexpr bool matches_depth(uint32_t depth) const {
        return total() == depth;
    }
};

// ---------------------------------------------------------------------------
// DeepEP-Ascend Record Framing & Pre-Launch Transpose Validation Helpers
// ---------------------------------------------------------------------------

MINDIE_COMM_DEVICE_INLINE constexpr uint64_t align_up_u64(uint64_t value, uint64_t alignment) {
    if (alignment == 0ULL || (alignment & (alignment - 1ULL)) != 0ULL) {
        return 0ULL;
    }
    const uint64_t mask = alignment - 1ULL;
    if (value > (UINT64_MAX - mask)) {
        return 0ULL;
    }
    return (value + mask) & ~mask;
}

MINDIE_COMM_DEVICE_INLINE constexpr uint64_t deepep_cold_dispatch_record_bytes(
    uint64_t hidden_dim,
    uint64_t elem_bytes,
    uint64_t top_k,
    uint64_t scale_packs_16b
) {
    const uint64_t payload = hidden_dim * elem_bytes;
    const uint64_t scale_aligned = align_up_u64(2ULL * scale_packs_16b, 32ULL);
    const uint64_t ctrl_inner = align_up_u64(8ULL * top_k, 32ULL) + 4ULL * top_k + 4ULL;
    const uint64_t ctrl_aligned = align_up_u64(ctrl_inner, 32ULL);
    return payload + scale_aligned + ctrl_aligned;
}

MINDIE_COMM_DEVICE_INLINE constexpr uint64_t deepep_cached_dispatch_record_bytes(
    uint64_t hidden_dim,
    uint64_t elem_bytes,
    uint64_t top_k,
    uint64_t scale_packs_16b
) {
    const uint64_t payload = hidden_dim * elem_bytes;
    const uint64_t scale_aligned = align_up_u64(2ULL * scale_packs_16b, 32ULL);
    const uint64_t ctrl_aligned = align_up_u64(4ULL * top_k, 32ULL);
    return payload + scale_aligned + ctrl_aligned;
}

MINDIE_COMM_DEVICE_INLINE constexpr uint64_t deepep_combine_record_bytes(
    uint64_t hidden_dim,
    uint64_t top_k
) {
    return 2ULL * hidden_dim + align_up_u64(4ULL * top_k, 32ULL);
}

MINDIE_COMM_DEVICE_INLINE constexpr uint32_t deepep_sqe_count(uint32_t remote_rows) {
    if (remote_rows == 0U) {
        return 0U;
    }
    return (remote_rows + kDeepEpRowsPerSqe - 1U) / kDeepEpRowsPerSqe;
}

MINDIE_COMM_DEVICE_INLINE constexpr uint32_t deepep_wqebb_count(uint32_t remote_rows) {
    uint32_t remaining = remote_rows;
    uint32_t total = 0U;
    while (remaining > 0U) {
        const uint32_t m = (remaining < kDeepEpRowsPerSqe) ? remaining : kDeepEpRowsPerSqe;
        const uint32_t data_wqebbs = (48U + 32U * m + 63U) / 64U;
        total += data_wqebbs + 4U;
        remaining -= m;
    }
    return total;
}

// Verify diagonal == 0 and send_counts[s * W + r] == recv_counts[r * W + s] for all s, r.
MINDIE_COMM_DEVICE_INLINE constexpr bool validate_transpose_counts(
    uint32_t world_size,
    const uint32_t* send_counts_flat,
    const uint32_t* recv_counts_flat
) {
    if (world_size < 2U || send_counts_flat == nullptr || recv_counts_flat == nullptr) {
        return false;
    }
    for (uint32_t s = 0U; s < world_size; ++s) {
        if (send_counts_flat[s * world_size + s] != 0U || recv_counts_flat[s * world_size + s] != 0U) {
            return false;
        }
        for (uint32_t r = 0U; r < world_size; ++r) {
            if (send_counts_flat[s * world_size + r] != recv_counts_flat[r * world_size + s]) {
                return false;
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Per-Direction Per-Peer Independent Slot & Credit State Machine
// ---------------------------------------------------------------------------

template <uint32_t Depth, uint32_t ControlDepth = 4U>
struct PeerChannelFsm {
    static_assert(Depth >= 1U, "PeerChannelFsm Depth must be >= 1");
    static_assert(ControlDepth >= 1U, "PeerChannelFsm ControlDepth must be >= 1 to prevent credit deadlock");

    uint64_t epoch = 0ULL;
    uint32_t src_rank = 0U;
    uint32_t dst_rank = 0U;
    uint32_t direction = 0U;
    uint32_t slot_capacity_bytes = 0U;
    uint64_t expected_packets = 0ULL;

    uint32_t available_credits = Depth;
    uint64_t next_reserve_seq = 0ULL;
    uint64_t next_arrival_seq = 0ULL;
    uint64_t sent_count = 0ULL;
    uint64_t arrived_count = 0ULL;
    uint64_t consumed_count = 0ULL;
    uint64_t returned_credit_count = 0ULL;

    uint32_t rejected_stale_acks = 0U;
    uint32_t rejected_cross_epoch = 0U;
    uint32_t rejected_invalid_seq = 0U;

    bool initialized = false;
    bool empty_peer_completed = false;
    bool aborted = false;

    SlotDescriptor slots[Depth] = {};

    // Disjoint reserved control ring buffer (never competes with data credits) plus a
    // dedicated emergency abort slot so EPOCH_ABORT is never dropped under control saturation.
    ControlMessage control_ring[ControlDepth] = {};
    uint32_t control_head = 0U;
    uint32_t control_tail = 0U;
    uint32_t control_count = 0U;
    ControlMessage abort_msg = {};
    bool has_abort_msg = false;
    uint64_t control_delivered = 0ULL;

    MINDIE_COMM_DEVICE_INLINE bool init(
        uint64_t init_epoch,
        uint32_t init_src,
        uint32_t init_dst,
        TransferDirection init_direction,
        uint32_t init_slot_capacity_bytes,
        uint64_t init_expected_packets
    ) {
        const uint32_t dir_val = static_cast<uint32_t>(init_direction);
        if (init_epoch == 0ULL ||
            init_src == init_dst ||
            init_slot_capacity_bytes == 0U ||
            dir_val > static_cast<uint32_t>(TransferDirection::kUnidirectional)) {
            initialized = false;
            return false;
        }
        epoch = init_epoch;
        src_rank = init_src;
        dst_rank = init_dst;
        direction = dir_val;
        slot_capacity_bytes = init_slot_capacity_bytes;
        expected_packets = init_expected_packets;

        available_credits = Depth;
        next_reserve_seq = 0ULL;
        next_arrival_seq = 0ULL;
        sent_count = 0ULL;
        arrived_count = 0ULL;
        consumed_count = 0ULL;
        returned_credit_count = 0ULL;
        rejected_stale_acks = 0U;
        rejected_cross_epoch = 0U;
        rejected_invalid_seq = 0U;
        empty_peer_completed = false;
        aborted = false;

        for (uint32_t i = 0U; i < Depth; ++i) {
            slots[i] = SlotDescriptor{};
            slots[i].state = static_cast<uint32_t>(SlotState::kFree);
            slots[i].src_reusable = 1U;
            slots[i].dst_readable = 0U;
        }
        control_head = 0U;
        control_tail = 0U;
        control_count = 0U;
        abort_msg = ControlMessage{};
        has_abort_msg = false;
        control_delivered = 0ULL;
        initialized = true;
        return true;
    }

    MINDIE_COMM_DEVICE_INLINE SlotStateCounts counts() const {
        SlotStateCounts out{0U, 0U, 0U, 0U, 0U};
        for (uint32_t i = 0U; i < Depth; ++i) {
            const SlotState st = static_cast<SlotState>(slots[i].state);
            if (st == SlotState::kFree) {
                ++out.free;
            } else if (st == SlotState::kReserved) {
                ++out.reserved;
            } else if (st == SlotState::kInFlight) {
                ++out.in_flight;
            } else if (st == SlotState::kReady) {
                ++out.ready;
            } else if (st == SlotState::kConsuming) {
                ++out.consuming;
            }
        }
        return out;
    }

    MINDIE_COMM_DEVICE_INLINE bool invariant_holds() const {
        const SlotStateCounts c = counts();
        return c.matches_depth(Depth) && (c.free == available_credits);
    }

    MINDIE_COMM_DEVICE_INLINE ProtocolStatus validate_key(const MessageKey& key, bool is_ack) {
        if (!initialized) {
            return ProtocolStatus::kErrNotInitialized;
        }
        if (key.epoch != epoch) {
            ++rejected_cross_epoch;
            return ProtocolStatus::kErrCrossEpoch;
        }
        if (key.src_rank != src_rank || key.dst_rank != dst_rank || key.direction != direction) {
            if (is_ack) {
                ++rejected_stale_acks;
            } else {
                ++rejected_invalid_seq;
            }
            return ProtocolStatus::kErrWrongPeerOrDir;
        }
        return ProtocolStatus::kOk;
    }

    MINDIE_COMM_DEVICE_INLINE ProtocolStatus acquire_credit(const MessageKey& key, uint32_t payload_bytes) {
        const ProtocolStatus id_st = validate_key(key, false);
        if (id_st != ProtocolStatus::kOk) {
            return id_st;
        }
        if (aborted) {
            return ProtocolStatus::kErrAborted;
        }
        if (expected_packets == 0ULL) {
            ++rejected_invalid_seq;
            return ProtocolStatus::kErrEmptyPeerViolation;
        }
        if (payload_bytes == 0U || payload_bytes > slot_capacity_bytes) {
            return ProtocolStatus::kErrCapacityExceeded;
        }
        if (key.sequence != next_reserve_seq || key.sequence >= expected_packets) {
            ++rejected_invalid_seq;
            return ProtocolStatus::kErrInvalidSeq;
        }
        if (available_credits == 0U) {
            return ProtocolStatus::kErrNoCredit;
        }
        const uint32_t idx = static_cast<uint32_t>(key.sequence % Depth);
        if (slots[idx].state != static_cast<uint32_t>(SlotState::kFree)) {
            return ProtocolStatus::kErrSlotState;
        }
        slots[idx].key = key;
        slots[idx].state = static_cast<uint32_t>(SlotState::kReserved);
        slots[idx].payload_bytes = payload_bytes;
        slots[idx].src_reusable = 0U;
        slots[idx].dst_readable = 0U;
        --available_credits;
        ++next_reserve_seq;
        return ProtocolStatus::kOk;
    }

    MINDIE_COMM_DEVICE_INLINE ProtocolStatus post_send(const MessageKey& key) {
        const ProtocolStatus id_st = validate_key(key, false);
        if (id_st != ProtocolStatus::kOk) {
            return id_st;
        }
        if (aborted) {
            return ProtocolStatus::kErrAborted;
        }
        const uint32_t idx = static_cast<uint32_t>(key.sequence % Depth);
        if (slots[idx].state != static_cast<uint32_t>(SlotState::kReserved) || !slots[idx].key.equals(key)) {
            ++rejected_invalid_seq;
            return ProtocolStatus::kErrSlotState;
        }
        slots[idx].state = static_cast<uint32_t>(SlotState::kInFlight);
        ++sent_count;
        return ProtocolStatus::kOk;
    }

    MINDIE_COMM_DEVICE_INLINE ProtocolStatus mark_source_reusable(const MessageKey& key) {
        const ProtocolStatus id_st = validate_key(key, false);
        if (id_st != ProtocolStatus::kOk) {
            return id_st;
        }
        const uint32_t idx = static_cast<uint32_t>(key.sequence % Depth);
        const SlotState st = static_cast<SlotState>(slots[idx].state);
        if (!slots[idx].key.equals(key) || (st != SlotState::kInFlight && st != SlotState::kReady)) {
            ++rejected_invalid_seq;
            return ProtocolStatus::kErrSlotState;
        }
        slots[idx].src_reusable = 1U;
        return ProtocolStatus::kOk;
    }

    MINDIE_COMM_DEVICE_INLINE ProtocolStatus deliver_arrival(const MessageKey& key) {
        const ProtocolStatus id_st = validate_key(key, false);
        if (id_st != ProtocolStatus::kOk) {
            return id_st;
        }
        if (key.sequence != next_arrival_seq) {
            ++rejected_invalid_seq;
            return ProtocolStatus::kErrInvalidSeq;
        }
        const uint32_t idx = static_cast<uint32_t>(key.sequence % Depth);
        if (slots[idx].state != static_cast<uint32_t>(SlotState::kInFlight) || !slots[idx].key.equals(key)) {
            ++rejected_invalid_seq;
            return ProtocolStatus::kErrSlotState;
        }
        slots[idx].state = static_cast<uint32_t>(SlotState::kReady);
        slots[idx].src_reusable = 1U;
        slots[idx].dst_readable = 1U;
        ++arrived_count;
        ++next_arrival_seq;
        return ProtocolStatus::kOk;
    }

    MINDIE_COMM_DEVICE_INLINE ProtocolStatus begin_consume(const MessageKey& key) {
        const ProtocolStatus id_st = validate_key(key, false);
        if (id_st != ProtocolStatus::kOk) {
            return id_st;
        }
        const uint32_t idx = static_cast<uint32_t>(key.sequence % Depth);
        if (slots[idx].state != static_cast<uint32_t>(SlotState::kReady) ||
            !slots[idx].key.equals(key) ||
            slots[idx].dst_readable == 0U) {
            ++rejected_invalid_seq;
            return ProtocolStatus::kErrSlotState;
        }
        slots[idx].state = static_cast<uint32_t>(SlotState::kConsuming);
        return ProtocolStatus::kOk;
    }

    MINDIE_COMM_DEVICE_INLINE ProtocolStatus enqueue_control(const ControlMessage& msg) {
        if (!initialized) {
            return ProtocolStatus::kErrNotInitialized;
        }
        if (msg.epoch != epoch) {
            ++rejected_cross_epoch;
            return ProtocolStatus::kErrCrossEpoch;
        }
        if (msg.src_rank != src_rank || msg.dst_rank != dst_rank || msg.direction != direction) {
            ++rejected_invalid_seq;
            return ProtocolStatus::kErrWrongPeerOrDir;
        }
        if (control_count >= ControlDepth) {
            return ProtocolStatus::kErrControlQueueFull;
        }
        control_ring[control_tail] = msg;
        control_tail = (control_tail + 1U) % ControlDepth;
        ++control_count;
        return ProtocolStatus::kOk;
    }

    MINDIE_COMM_DEVICE_INLINE uint32_t pending_control_messages() const {
        return control_count + (has_abort_msg ? 1U : 0U);
    }

    MINDIE_COMM_DEVICE_INLINE bool pop_control(ControlMessage* out_msg) {
        if (control_count > 0U) {
            if (out_msg != nullptr) {
                *out_msg = control_ring[control_head];
            }
            control_head = (control_head + 1U) % ControlDepth;
            --control_count;
            ++control_delivered;
            return true;
        }
        if (has_abort_msg) {
            if (out_msg != nullptr) {
                *out_msg = abort_msg;
            }
            abort_msg = ControlMessage{};
            has_abort_msg = false;
            ++control_delivered;
            return true;
        }
        return false;
    }

    MINDIE_COMM_DEVICE_INLINE uint32_t drain_control() {
        uint32_t count = 0U;
        ControlMessage msg{};
        while (pop_control(&msg)) {
            ++count;
        }
        return count;
    }

    MINDIE_COMM_DEVICE_INLINE ProtocolStatus complete_and_return_credit(const MessageKey& key) {
        const ProtocolStatus id_st = validate_key(key, true);
        if (id_st != ProtocolStatus::kOk) {
            return id_st;
        }
        const uint32_t idx = static_cast<uint32_t>(key.sequence % Depth);
        if (slots[idx].state != static_cast<uint32_t>(SlotState::kConsuming) || !slots[idx].key.equals(key)) {
            ++rejected_stale_acks;
            return ProtocolStatus::kErrStaleAck;
        }
        const ControlMessage ctrl{
            epoch,
            src_rank,
            dst_rank,
            direction,
            static_cast<uint32_t>(ControlOp::kCreditReturn),
            key.sequence,
        };
        const ProtocolStatus ctrl_st = enqueue_control(ctrl);
        if (ctrl_st != ProtocolStatus::kOk) {
            return ctrl_st;
        }

        slots[idx] = SlotDescriptor{};
        slots[idx].state = static_cast<uint32_t>(SlotState::kFree);
        slots[idx].src_reusable = 1U;
        slots[idx].dst_readable = 0U;
        ++available_credits;
        ++consumed_count;
        ++returned_credit_count;
        return ProtocolStatus::kOk;
    }

    MINDIE_COMM_DEVICE_INLINE ProtocolStatus complete_empty_peer(uint64_t req_epoch) {
        if (!initialized) {
            return ProtocolStatus::kErrNotInitialized;
        }
        if (req_epoch != epoch) {
            ++rejected_cross_epoch;
            return ProtocolStatus::kErrCrossEpoch;
        }
        if (expected_packets != 0ULL) {
            ++rejected_invalid_seq;
            return ProtocolStatus::kErrEmptyPeerViolation;
        }
        if (empty_peer_completed) {
            ++rejected_stale_acks;
            return ProtocolStatus::kErrStaleAck;
        }
        const ControlMessage ctrl{
            epoch,
            src_rank,
            dst_rank,
            direction,
            static_cast<uint32_t>(ControlOp::kEmptyPeerDone),
            0ULL,
        };
        const ProtocolStatus ctrl_st = enqueue_control(ctrl);
        if (ctrl_st != ProtocolStatus::kOk) {
            return ctrl_st;
        }
        empty_peer_completed = true;
        return ProtocolStatus::kOk;
    }

    MINDIE_COMM_DEVICE_INLINE ProtocolStatus abort_epoch() {
        if (!initialized) {
            return ProtocolStatus::kErrNotInitialized;
        }
        aborted = true;
        abort_msg = ControlMessage{
            epoch,
            src_rank,
            dst_rank,
            direction,
            static_cast<uint32_t>(ControlOp::kEpochAbort),
            next_reserve_seq,
        };
        has_abort_msg = true;
        return ProtocolStatus::kOk;
    }

    MINDIE_COMM_DEVICE_INLINE bool memory_safe_to_deregister() const {
        if (!initialized) {
            return false;
        }
        const SlotStateCounts c = counts();
        const bool counts_conserved =
            sent_count == expected_packets &&
            arrived_count == expected_packets &&
            consumed_count == expected_packets &&
            returned_credit_count == expected_packets;
        const bool empty_ok = (expected_packets > 0ULL) || empty_peer_completed;
        return !aborted &&
               c.free == Depth &&
               c.matches_depth(Depth) &&
               available_credits == Depth &&
               control_count == 0U &&
               !has_abort_msg &&
               counts_conserved &&
               empty_ok;
    }

    MINDIE_COMM_DEVICE_INLINE bool drained_clean() const {
        return memory_safe_to_deregister();
    }
};

}  // namespace comm_fusion
}  // namespace mindie_kernel

#endif  // MINDIE_KERNEL_NATIVE_A5_COMM_FUSION_HPP_
