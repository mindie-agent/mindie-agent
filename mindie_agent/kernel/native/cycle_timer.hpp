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

/* Compile-time-gated hardware system-cycle ring recorder for Ascend MIX kernels.
 *
 * [Role] Capture per-stage work/wait cycle spans via the real hardware system
 *   cycle counter (get_sys_cnt() on __CCE_AICORE__) in instrumentation builds
 *   while compiling to zero instructions and zero storage in release builds
 *   (MINDIE_CYCLE_TIMER_ENABLE=0), guaranteeing byte-identical release ELFs.
 * [Invariants] Record layout matches mindie_agent/profiler/analyze/cycle_ring.py
 *   (start_tick, end_tick, phase_id, kind_id, lane_id). Device writes flush
 *   scalar D-cache (dcci) so GM ring buffers are visible to host/PyTorch reads.
 */

#ifndef MINDIE_KERNEL_NATIVE_CYCLE_TIMER_HPP_
#define MINDIE_KERNEL_NATIVE_CYCLE_TIMER_HPP_

#include <stdint.h>

#ifndef MINDIE_CYCLE_TIMER_ENABLE
#define MINDIE_CYCLE_TIMER_ENABLE 0
#endif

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

namespace mindie_kernel {

enum class CycleSpanKind : uint16_t {
    WORK = 0,
    WAIT = 1,
    ASYNC = 2,
};

struct alignas(8) CycleRingRecord {
    uint64_t start_tick;
    uint64_t end_tick;
    uint16_t phase_id;
    uint16_t kind_id;
    uint32_t lane_id;
};

static_assert(sizeof(CycleRingRecord) == 24U, "CycleRingRecord ABI size must stay 24 bytes");

// Physical lane mapping: partitions concurrent cores and MIX AIC/AIV subblocks cleanly.
MINDIE_DEVICE_INLINE constexpr uint32_t physical_lane_id(
    uint32_t core_id,
    uint32_t subblock_id = 0U,
    uint32_t subblocks_per_core = 1U
) {
    const uint32_t stride = subblocks_per_core == 0U ? 1U : subblocks_per_core;
    return core_id * stride + subblock_id;
}

// MIX 1C2V canonical lane mapping: AIC -> core*3+0, AIV0 -> core*3+1, AIV1 -> core*3+2.
MINDIE_DEVICE_INLINE constexpr uint32_t mix_1c2v_lane_id(
    uint32_t core_id,
    bool is_vec,
    uint32_t subblock_id = 0U
) {
    return physical_lane_id(core_id, is_vec ? (1U + (subblock_id & 1U)) : 0U, 3U);
}

MINDIE_DEVICE_INLINE constexpr uint64_t lane_ring_record_offset(
    uint32_t lane_id,
    uint32_t records_per_lane
) {
    return static_cast<uint64_t>(lane_id) * static_cast<uint64_t>(records_per_lane);
}

// Hardware system-cycle reader: binds to real Ascend get_sys_cnt() on AICore.
MINDIE_DEVICE_INLINE uint64_t read_device_cycle() {
#if MINDIE_IS_DEVICE_COMPILE
    return static_cast<uint64_t>(get_sys_cnt());
#else
    return 0ULL;
#endif
}

#if MINDIE_CYCLE_TIMER_ENABLE

template <typename ReadTickFn>
struct CycleRingWriter {
    CycleRingRecord* base;
    uint32_t records_per_lane;
    uint32_t cursor;
    uint32_t lane_id;
    ReadTickFn read_tick;

    MINDIE_DEVICE_INLINE CycleRingWriter(
        CycleRingRecord* ring_base,
        uint32_t capacity_records_per_lane,
        uint32_t lane,
        ReadTickFn tick_fn
    )
        : base(ring_base && capacity_records_per_lane > 0U
                   ? (ring_base + lane_ring_record_offset(lane, capacity_records_per_lane))
                   : nullptr),
          records_per_lane(capacity_records_per_lane),
          cursor(0U),
          lane_id(lane),
          read_tick(tick_fn) {}

    MINDIE_DEVICE_INLINE uint64_t begin() const {
        return static_cast<uint64_t>(read_tick());
    }

    MINDIE_DEVICE_INLINE void emit(uint16_t phase_id, CycleSpanKind kind, uint64_t start_tick) {
        if (!base || cursor >= records_per_lane) {
            return;
        }
        const uint64_t end_tick = static_cast<uint64_t>(read_tick());
        base[cursor++] = CycleRingRecord{
            start_tick,
            end_tick,
            phase_id,
            static_cast<uint16_t>(kind),
            lane_id,
        };
    }
};

// Device-native cycle recorder defaulting to read_device_cycle() (get_sys_cnt()).
// Partitions GM ring storage by lane_id * records_per_lane (capacity strictly in records)
// so concurrent AIC/AIV cores and MIX subblocks never overwrite each other.
struct DeviceCycleRecorder {
    MINDIE_GM_PTR CycleRingRecord* base;
    uint32_t records_per_lane;
    uint32_t cursor;
    uint32_t lane_id;

    MINDIE_DEVICE_INLINE DeviceCycleRecorder(
        MINDIE_GM_PTR CycleRingRecord* ring_base = nullptr,
        uint32_t capacity_records_per_lane = 0U,
        uint32_t lane = 0U
    )
        : base(ring_base && capacity_records_per_lane > 0U
                   ? (ring_base + lane_ring_record_offset(lane, capacity_records_per_lane))
                   : nullptr),
          records_per_lane(capacity_records_per_lane),
          cursor(0U),
          lane_id(lane) {}

    MINDIE_DEVICE_INLINE DeviceCycleRecorder(
        MINDIE_GM_PTR CycleRingRecord* ring_base,
        uint32_t capacity_records_per_lane,
        uint32_t core_id,
        uint32_t subblock_id,
        uint32_t subblocks_per_core
    )
        : DeviceCycleRecorder(
              ring_base,
              capacity_records_per_lane,
              physical_lane_id(core_id, subblock_id, subblocks_per_core)
          ) {}

    MINDIE_DEVICE_INLINE ~DeviceCycleRecorder() {
        flush();
    }

    MINDIE_DEVICE_INLINE uint64_t begin() const {
        return read_device_cycle();
    }

    MINDIE_DEVICE_INLINE void emit(uint16_t phase_id, CycleSpanKind kind, uint64_t start_tick) {
        if (!base || cursor >= records_per_lane) {
            return;
        }
        const uint64_t end_tick = read_device_cycle();
        MINDIE_GM_PTR CycleRingRecord* slot = base + cursor;
        slot->start_tick = start_tick;
        slot->end_tick = end_tick;
        slot->phase_id = phase_id;
        slot->kind_id = static_cast<uint16_t>(kind);
        slot->lane_id = lane_id;
        ++cursor;
    }

    MINDIE_DEVICE_INLINE void flush() const {
#if MINDIE_IS_DEVICE_COMPILE
        if (base && cursor > 0U) {
            pipe_barrier(PIPE_ALL);
            dcci(static_cast<__gm__ void*>(base), ENTIRE_DATA_CACHE, CACHELINE_OUT);
        }
#endif
    }

    MINDIE_DEVICE_INLINE uint32_t count() const {
        return cursor;
    }

    MINDIE_DEVICE_INLINE uint32_t capacity() const {
        return records_per_lane;
    }
};

template <typename RecorderT>
struct [[maybe_unused]] ScopedCycleSpan {
    RecorderT& recorder;
    uint16_t phase_id;
    CycleSpanKind kind;
    uint64_t start_tick;

    MINDIE_DEVICE_INLINE ScopedCycleSpan(RecorderT& rec, uint16_t phase, CycleSpanKind span_kind)
        : recorder(rec), phase_id(phase), kind(span_kind), start_tick(rec.begin()) {}

    MINDIE_DEVICE_INLINE ~ScopedCycleSpan() {
        recorder.emit(phase_id, kind, start_tick);
    }
};

#else

template <typename ReadTickFn>
struct CycleRingWriter {
    MINDIE_DEVICE_INLINE constexpr CycleRingWriter(
        CycleRingRecord* = nullptr,
        uint32_t = 0U,
        uint32_t = 0U,
        ReadTickFn = ReadTickFn{}
    ) {}

    MINDIE_DEVICE_INLINE uint64_t begin() const {
        return 0ULL;
    }

    MINDIE_DEVICE_INLINE void emit(uint16_t, CycleSpanKind, uint64_t) const {
    }
};

// Release mode: empty state, trivially destructible, 0 instructions emitted.
struct DeviceCycleRecorder {
    MINDIE_DEVICE_INLINE constexpr DeviceCycleRecorder(
        MINDIE_GM_PTR CycleRingRecord* = nullptr,
        uint32_t = 0U,
        uint32_t = 0U
    ) {}

    MINDIE_DEVICE_INLINE constexpr DeviceCycleRecorder(
        MINDIE_GM_PTR CycleRingRecord*,
        uint32_t,
        uint32_t,
        uint32_t,
        uint32_t
    ) {}

    MINDIE_DEVICE_INLINE constexpr uint64_t begin() const {
        return 0ULL;
    }

    MINDIE_DEVICE_INLINE constexpr void emit(uint16_t, CycleSpanKind, uint64_t) const {
    }

    MINDIE_DEVICE_INLINE constexpr void flush() const {
    }

    MINDIE_DEVICE_INLINE constexpr uint32_t count() const {
        return 0U;
    }

    MINDIE_DEVICE_INLINE constexpr uint32_t capacity() const {
        return 0U;
    }
};

template <typename RecorderT>
struct [[maybe_unused]] ScopedCycleSpan {
    MINDIE_DEVICE_INLINE constexpr ScopedCycleSpan(RecorderT&, uint16_t, CycleSpanKind) {}
};

#endif

}  // namespace mindie_kernel

#endif  // MINDIE_KERNEL_NATIVE_CYCLE_TIMER_HPP_
