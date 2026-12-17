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

/* Compile-time-gated system-cycle ring recorder for Ascend MIX kernels.
 *
 * [Role] Capture per-stage work/wait cycle spans in instrumentation builds
 *   while compiling to zero instructions and zero storage in release builds
 *   (MINDIE_CYCLE_TIMER_ENABLE=0), guaranteeing byte-identical release ELFs.
 * [Invariants] Record layout matches mindie_agent/profiler/analyze/cycle_ring.py
 *   (start_tick, end_tick, phase_id, kind_id).
 */

#ifndef MINDIE_KERNEL_NATIVE_CYCLE_TIMER_HPP_
#define MINDIE_KERNEL_NATIVE_CYCLE_TIMER_HPP_

#include <stdint.h>

#ifndef MINDIE_CYCLE_TIMER_ENABLE
#define MINDIE_CYCLE_TIMER_ENABLE 0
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

#if MINDIE_CYCLE_TIMER_ENABLE

template <typename ReadTickFn>
struct CycleRingWriter {
    CycleRingRecord* base;
    uint32_t capacity;
    uint32_t cursor;
    uint32_t lane_id;
    ReadTickFn read_tick;

    inline uint64_t begin() const {
        return static_cast<uint64_t>(read_tick());
    }

    inline void emit(uint16_t phase_id, CycleSpanKind kind, uint64_t start_tick) {
        if (!base || cursor >= capacity) {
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

#else

template <typename ReadTickFn>
struct CycleRingWriter {
    inline uint64_t begin() const {
        return 0;
    }

    inline void emit(uint16_t, CycleSpanKind, uint64_t) const {
    }
};

#endif

}  // namespace mindie_kernel

#endif  // MINDIE_KERNEL_NATIVE_CYCLE_TIMER_HPP_
