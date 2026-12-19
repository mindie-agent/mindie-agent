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

/* Clean-room Ascend A5 L1 Resident Panel Scheduler (keep-A / keep-B / no-keep).
 *
 * [Role]
 *   Manage L1 resident panel ownership, content/scale-generation invalidation,
 *   consumer-release eviction guards, and exact refill-byte accounting for real
 *   tile owners comparing NO_KEEP vs KEEP_A vs KEEP_B policies.
 * [Invariants]
 *   - Resident key covers (tensor_id, content_generation, scale_generation,
 *     panel_coord, k_slice, layout_id, dtype_id): any source or scale mutation
 *     immediately invalidates cached L1 residency (zero stale reuse!).
 *   - A slot cannot be evicted or refilled until active_consumers == 0.
 *   - Zero dynamic allocation and zero proprietary CANN headers.
 */

#ifndef MINDIE_KERNEL_NATIVE_A5_RESIDENT_SCHEDULER_HPP_
#define MINDIE_KERNEL_NATIVE_A5_RESIDENT_SCHEDULER_HPP_

#include <stddef.h>
#include <stdint.h>

#include "a5_tile_primitives.hpp"

namespace mindie_kernel {
namespace a5 {

enum class ResidencyPolicy : uint8_t {
    NO_KEEP = 0,
    KEEP_A = 1,  // Keep A[m_tile, k_slice] resident across N tiles
    KEEP_B = 2,  // Keep B[n_tile, k_slice] resident across M tiles
};

enum class PanelOperand : uint8_t {
    OPERAND_A = 0,
    OPERAND_B = 1,
};

enum class AcquireStatus : uint8_t {
    HIT = 0,
    MISS_LOADED = 1,
    MISS_INVALIDATED_MUTATION = 2,
    REJECTED_ALL_SLOTS_IN_USE = 3,
    REJECTED_OVER_BUDGET = 4,
};

struct ResidentPanelKey {
    uint64_t tensor_id = 0ULL;
    uint64_t content_generation = 0ULL;
    uint64_t scale_generation = 0ULL;
    uint32_t panel_coord = 0U;
    uint32_t k_slice = 0U;
    uint32_t layout_id = 0U;
    uint32_t dtype_id = 0U;

    MINDIE_DEVICE_INLINE constexpr bool equals(const ResidentPanelKey& other) const {
        return tensor_id == other.tensor_id &&
               content_generation == other.content_generation &&
               scale_generation == other.scale_generation &&
               panel_coord == other.panel_coord &&
               k_slice == other.k_slice &&
               layout_id == other.layout_id &&
               dtype_id == other.dtype_id;
    }

    MINDIE_DEVICE_INLINE constexpr bool same_location_mutated(const ResidentPanelKey& other) const {
        return tensor_id == other.tensor_id &&
               panel_coord == other.panel_coord &&
               k_slice == other.k_slice &&
               layout_id == other.layout_id &&
               dtype_id == other.dtype_id &&
               (content_generation != other.content_generation ||
                scale_generation != other.scale_generation);
    }
};

struct ResidentSlot {
    bool valid = false;
    PanelOperand operand = PanelOperand::OPERAND_A;
    ResidentPanelKey key{};
    uint64_t panel_bytes = 0ULL;
    uint32_t active_consumers = 0U;
    uint64_t last_used_seq = 0ULL;
};

enum class ResidencyEvidenceKind : uint8_t {
    MODELED_FSM_POLICY = 0,
    MEASURED_HW_COUNTERS = 1,
};

struct ResidencyStats {
    ResidencyEvidenceKind evidence_kind = ResidencyEvidenceKind::MODELED_FSM_POLICY;
    uint64_t hits_a = 0ULL;
    uint64_t misses_a = 0ULL;
    uint64_t hits_b = 0ULL;
    uint64_t misses_b = 0ULL;
    uint64_t refill_bytes_a = 0ULL;
    uint64_t refill_bytes_b = 0ULL;
    uint64_t invalidations_on_mutation = 0ULL;
    uint64_t evict_blocked_in_use = 0ULL;
    bool has_measured_hw_counters = false;
    float measured_mte2_ratio_baseline = 0.0F;
    float measured_mte2_ratio_policy = 0.0F;

    MINDIE_DEVICE_INLINE constexpr uint64_t total_refill_bytes() const {
        return refill_bytes_a + refill_bytes_b;
    }

    // Attach verified hardware MTE2 / refill counter measurements (e.g. from msprof / npu-compute
    // comparing compiled NO_KEEP vs KEEP_A/KEEP_B kernels on Ascend A5 silicon).
    MINDIE_DEVICE_INLINE constexpr bool attach_measured_hw_counters(
        float baseline_mte2_ratio,
        float policy_mte2_ratio
    ) {
        if (baseline_mte2_ratio <= 0.0F || policy_mte2_ratio < 0.0F) {
            return false;
        }
        evidence_kind = ResidencyEvidenceKind::MEASURED_HW_COUNTERS;
        has_measured_hw_counters = true;
        measured_mte2_ratio_baseline = baseline_mte2_ratio;
        measured_mte2_ratio_policy = policy_mte2_ratio;
        return true;
    }

    // Modeled FSM refill counts NEVER certify actual hardware L1/MTE2 traffic savings (R40/R2-26).
    MINDIE_DEVICE_INLINE constexpr bool can_claim_measured_hw_refill_reduction() const {
        return evidence_kind == ResidencyEvidenceKind::MEASURED_HW_COUNTERS &&
               has_measured_hw_counters &&
               measured_mte2_ratio_baseline > 0.0F &&
               measured_mte2_ratio_policy >= 0.0F &&
               measured_mte2_ratio_policy < measured_mte2_ratio_baseline;
    }
};

template <uint32_t MaxSlots = 8U>
struct ResidentPanelScheduler {
    static_assert(MaxSlots >= 2U && MaxSlots <= 32U, "MaxSlots must be in [2, 32]");

    ResidencyPolicy policy = ResidencyPolicy::NO_KEEP;
    uint64_t l1_budget_bytes = ActiveArch::l1_bytes;
    uint64_t used_l1_bytes = 0ULL;
    uint64_t clock_seq = 0ULL;
    ResidentSlot slots[MaxSlots]{};
    ResidencyStats stats{};

    MINDIE_DEVICE_INLINE constexpr explicit ResidentPanelScheduler(
        ResidencyPolicy pol = ResidencyPolicy::NO_KEEP,
        uint64_t budget_bytes = ActiveArch::l1_bytes
    )
        : policy(pol), l1_budget_bytes(budget_bytes) {}

    MINDIE_DEVICE_INLINE constexpr void reset(ResidencyPolicy pol, uint64_t budget_bytes) {
        policy = pol;
        l1_budget_bytes = budget_bytes;
        used_l1_bytes = 0ULL;
        clock_seq = 0ULL;
        stats = ResidencyStats{};
        for (uint32_t i = 0U; i < MaxSlots; ++i) {
            slots[i] = ResidentSlot{};
        }
    }

    MINDIE_DEVICE_INLINE constexpr bool should_retain(PanelOperand op) const {
        return (policy == ResidencyPolicy::KEEP_A && op == PanelOperand::OPERAND_A) ||
               (policy == ResidencyPolicy::KEEP_B && op == PanelOperand::OPERAND_B);
    }

    MINDIE_DEVICE_INLINE AcquireStatus acquire(
        PanelOperand op,
        const ResidentPanelKey& key,
        uint64_t panel_bytes,
        uint32_t* out_slot_idx
    ) {
        if (panel_bytes == 0ULL || panel_bytes > l1_budget_bytes) {
            return AcquireStatus::REJECTED_OVER_BUDGET;
        }
        ++clock_seq;

        // 1. Check for exact key match (hit) OR mutated source at same coordinates (invalidation).
        bool invalidated_mut = false;
        for (uint32_t i = 0U; i < MaxSlots; ++i) {
            if (!slots[i].valid || slots[i].operand != op) {
                continue;
            }
            if (slots[i].key.equals(key)) {
                ++slots[i].active_consumers;
                slots[i].last_used_seq = clock_seq;
                if (op == PanelOperand::OPERAND_A) {
                    ++stats.hits_a;
                } else {
                    ++stats.hits_b;
                }
                if (out_slot_idx) {
                    *out_slot_idx = i;
                }
                return AcquireStatus::HIT;
            }
            if (slots[i].key.same_location_mutated(key)) {
                if (slots[i].active_consumers > 0U) {
                    ++stats.evict_blocked_in_use;
                    return AcquireStatus::REJECTED_ALL_SLOTS_IN_USE;
                }
                used_l1_bytes -= slots[i].panel_bytes;
                slots[i] = ResidentSlot{};
                ++stats.invalidations_on_mutation;
                invalidated_mut = true;
            }
        }

        // 2. Evict idle LRU slots until free slot AND L1 budget are satisfied.
        uint32_t free_idx = MaxSlots;
        while (true) {
            free_idx = MaxSlots;
            for (uint32_t i = 0U; i < MaxSlots; ++i) {
                if (!slots[i].valid) {
                    free_idx = i;
                    break;
                }
            }
            if (free_idx < MaxSlots && used_l1_bytes + panel_bytes <= l1_budget_bytes) {
                break;
            }
            // Pick oldest idle slot (prefer evicting non-retained operand first).
            uint32_t victim = MaxSlots;
            uint64_t best_seq = UINT64_MAX;
            bool victim_retained = true;
            for (uint32_t i = 0U; i < MaxSlots; ++i) {
                if (!slots[i].valid || slots[i].active_consumers > 0U) {
                    continue;
                }
                const bool slot_retained = should_retain(slots[i].operand);
                if (victim == MaxSlots || (!slot_retained && victim_retained) ||
                    (slot_retained == victim_retained && slots[i].last_used_seq < best_seq)) {
                    victim = i;
                    best_seq = slots[i].last_used_seq;
                    victim_retained = slot_retained;
                }
            }
            if (victim == MaxSlots) {
                ++stats.evict_blocked_in_use;
                return AcquireStatus::REJECTED_ALL_SLOTS_IN_USE;
            }
            used_l1_bytes -= slots[victim].panel_bytes;
            slots[victim] = ResidentSlot{};
        }

        // 3. Populate slot & charge refill bytes.
        slots[free_idx].valid = true;
        slots[free_idx].operand = op;
        slots[free_idx].key = key;
        slots[free_idx].panel_bytes = panel_bytes;
        slots[free_idx].active_consumers = 1U;
        slots[free_idx].last_used_seq = clock_seq;
        used_l1_bytes += panel_bytes;

        if (op == PanelOperand::OPERAND_A) {
            ++stats.misses_a;
            stats.refill_bytes_a += panel_bytes;
        } else {
            ++stats.misses_b;
            stats.refill_bytes_b += panel_bytes;
        }
        if (out_slot_idx) {
            *out_slot_idx = free_idx;
        }
        return invalidated_mut ? AcquireStatus::MISS_INVALIDATED_MUTATION : AcquireStatus::MISS_LOADED;
    }

    MINDIE_DEVICE_INLINE bool release_consumer(uint32_t slot_idx) {
        if (slot_idx >= MaxSlots || !slots[slot_idx].valid || slots[slot_idx].active_consumers == 0U) {
            return false;
        }
        --slots[slot_idx].active_consumers;
        // Under NO_KEEP or non-retained operand, release immediately drops residency on last consumer.
        if (slots[slot_idx].active_consumers == 0U && !should_retain(slots[slot_idx].operand)) {
            used_l1_bytes -= slots[slot_idx].panel_bytes;
            slots[slot_idx] = ResidentSlot{};
        }
        return true;
    }

    MINDIE_DEVICE_INLINE uint32_t invalidate_tensor(uint64_t tensor_id) {
        uint32_t cleared = 0U;
        for (uint32_t i = 0U; i < MaxSlots; ++i) {
            if (slots[i].valid && slots[i].key.tensor_id == tensor_id && slots[i].active_consumers == 0U) {
                used_l1_bytes -= slots[i].panel_bytes;
                slots[i] = ResidentSlot{};
                ++cleared;
                ++stats.invalidations_on_mutation;
            }
        }
        return cleared;
    }
};

template <uint32_t MaxSlots>
MINDIE_DEVICE_INLINE void run_owner_residency_pair_step(
    ResidentPanelScheduler<MaxSlots>& sched,
    uint32_t mt,
    uint32_t nt,
    uint32_t kt,
    uint64_t a_panel_bytes,
    uint64_t b_panel_bytes,
    uint64_t a_content_gen,
    uint64_t b_content_gen,
    uint64_t scale_gen
) {
    const ResidentPanelKey ka{1ULL, a_content_gen, scale_gen, mt, kt, 0U, 0U};
    const ResidentPanelKey kb{2ULL, b_content_gen, scale_gen, nt, kt, 1U, 0U};
    uint32_t slot_a = 0U;
    uint32_t slot_b = 0U;
    if (sched.acquire(PanelOperand::OPERAND_A, ka, a_panel_bytes, &slot_a) <=
        AcquireStatus::MISS_INVALIDATED_MUTATION) {
        if (sched.acquire(PanelOperand::OPERAND_B, kb, b_panel_bytes, &slot_b) <=
            AcquireStatus::MISS_INVALIDATED_MUTATION) {
            sched.release_consumer(slot_b);
        }
        sched.release_consumer(slot_a);
    }
}

// Modeled FSM residency policy comparison (ResidencyEvidenceKind::MODELED_FSM_POLICY):
// simulates one tile owner traversing (m_tiles, n_tiles, k_tiles) under NO_KEEP vs KEEP_A
// vs KEEP_B to compare modeled refill bytes on identical geometry and L1 capacity.
// Does NOT claim measured hardware L1/MTE2 savings without hardware counter evidence (R40).
template <uint32_t MaxSlots = 8U>
MINDIE_DEVICE_INLINE ResidencyStats run_owner_residency_comparison(
    ResidencyPolicy policy,
    uint32_t m_tiles,
    uint32_t n_tiles,
    uint32_t k_tiles,
    uint64_t a_panel_bytes,
    uint64_t b_panel_bytes,
    uint64_t l1_budget_bytes = ActiveArch::l1_bytes,
    uint64_t a_content_gen = 1ULL,
    uint64_t b_content_gen = 1ULL,
    uint64_t scale_gen = 1ULL
) {
    ResidentPanelScheduler<MaxSlots> sched(policy, l1_budget_bytes);
    if (policy == ResidencyPolicy::KEEP_A) {
        // Outer m, inner n -> keeps A[m, k] resident across all n tiles when k_tiles fit in L1.
        for (uint32_t m = 0U; m < m_tiles; ++m) {
            for (uint32_t k = 0U; k < k_tiles; ++k) {
                for (uint32_t n = 0U; n < n_tiles; ++n) {
                    run_owner_residency_pair_step(
                        sched, m, n, k, a_panel_bytes, b_panel_bytes, a_content_gen, b_content_gen, scale_gen
                    );
                }
            }
        }
    } else if (policy == ResidencyPolicy::KEEP_B) {
        // Outer n, inner m -> keeps B[n, k] resident across all m tiles.
        for (uint32_t n = 0U; n < n_tiles; ++n) {
            for (uint32_t k = 0U; k < k_tiles; ++k) {
                for (uint32_t m = 0U; m < m_tiles; ++m) {
                    run_owner_residency_pair_step(
                        sched, m, n, k, a_panel_bytes, b_panel_bytes, a_content_gen, b_content_gen, scale_gen
                    );
                }
            }
        }
    } else {
        for (uint32_t m = 0U; m < m_tiles; ++m) {
            for (uint32_t n = 0U; n < n_tiles; ++n) {
                for (uint32_t k = 0U; k < k_tiles; ++k) {
                    run_owner_residency_pair_step(
                        sched, m, n, k, a_panel_bytes, b_panel_bytes, a_content_gen, b_content_gen, scale_gen
                    );
                }
            }
        }
    }
    return sched.stats;
}

}  // namespace a5
}  // namespace mindie_kernel

#endif  // MINDIE_KERNEL_NATIVE_A5_RESIDENT_SCHEDULER_HPP_
