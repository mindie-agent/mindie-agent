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

/* Clean-room parameterized 4-Op x 5-Schedule MegaKernel control skeletons.
 *
 * [Role] Express the 5 state-ownership-aligned schedule bodies (Score/Select,
 *   Paged-Attn with switchable final-only vs Partial(O, LSE) epilogue for
 *   CP/DCP co-design, Recurrence with single-owner 64-bit state commits,
 *   MoE-Small HBM streaming, and MoE-Large 1C2V ping-pong) without 2^N
 *   feature-matrix template explosion.
 * [Invariants] Zero producer-consumer global barriers; explicit outer/page
 *   strides prevent hidden contiguous copies; zero model-specific constants.
 */

#ifndef MINDIE_KERNEL_NATIVE_SCHEDULE_SKELETONS_HPP_
#define MINDIE_KERNEL_NATIVE_SCHEDULE_SKELETONS_HPP_

#include <stdint.h>

#include "a5_tile_primitives.hpp"

namespace mindie_kernel {
namespace schedules {

// 1. Score / Top-K Select schedule descriptor (decoupled from paged gather).
struct ScoreSelectSchedule {
    uint32_t num_queries;
    uint32_t num_index_blocks;
    uint32_t select_topk;
    uint32_t block_tile;
    uint64_t index_page_stride_bytes;
};

// 2. Paged Attention schedule descriptor with native outer-stride support and
//    compile-time switchable epilogue:
//    - EmitPartialLSE=false: single-card/DP final-only output (no 2x FP32 LSE write)
//    - EmitPartialLSE=true : emits Partial(O, LSE) for framework CP/DCP combine co-design
template <bool EmitPartialLSE>
struct PagedAttnSchedule {
    static constexpr bool kEmitPartialLSE = EmitPartialLSE;
    uint32_t num_queries;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim_k;
    uint32_t head_dim_v;
    uint32_t page_tokens;
    uint32_t kv_block_tile;
    uint64_t k_page_stride_bytes;
    uint64_t v_page_stride_bytes;

    template <typename PrefetchFn, typename ScoreAccumFn, typename EpilogueFn>
    static inline void run_blocks(
        uint32_t num_blocks,
        PrefetchFn&& prefetch_block,
        ScoreAccumFn&& score_and_accum,
        EpilogueFn&& write_epilogue
    ) {
        a5::PipeEventRing<2> ring;
        if (num_blocks > 0) {
            prefetch_block(0U, ring.produce_slot());
            ring.advance_produce();
        }
        for (uint32_t b = 0; b < num_blocks; ++b) {
            if (b + 1U < num_blocks) {
                prefetch_block(b + 1U, ring.produce_slot());
                ring.advance_produce();
            }
            score_and_accum(b, ring.consume_slot());
            ring.advance_consume();
        }
        write_epilogue(kEmitPartialLSE);
    }
};

// 3. Recurrence (GDN / KDA / SSM) schedule descriptor:
//    Each work item exclusively owns (request, key_head -> value_head_group)
//    with 64-bit slot pitch and a single post-update state commit.
struct RecurrenceSchedule {
    uint32_t num_requests;
    uint32_t tokens_per_request;
    uint32_t num_v_heads;
    uint32_t state_dim_k;
    uint32_t state_dim_v;
    uint64_t state_slot_stride_bytes;
    uint64_t state_allocation_bytes;
    uint64_t conv_slot_stride_bytes;
    uint64_t conv_allocation_bytes;

    inline bool resolve_state_offset(uint64_t slot_index, uint64_t payload_bytes, uint64_t* out) const {
        return a5::checked_byte_offset_u64(0U, slot_index, state_slot_stride_bytes, payload_bytes,
                                           state_allocation_bytes, out);
    }
};

// 4. MoE-Small (HBM-bound decode) schedule: persistent/pipelined weight stream,
//    hiding activation/quantization behind GMM weight loads (0 global barriers).
struct MoESmallSchedule {
    uint32_t num_tokens;
    uint32_t top_k;
    uint32_t num_active_experts;
    uint32_t tile_n;
    uint32_t tile_k;
    uint32_t aic_count;

    template <typename ClaimTileFn, typename StreamTileFn>
    static inline void run_persistent(
        uint32_t total_tiles,
        uint32_t worker_id,
        uint32_t worker_count,
        ClaimTileFn&& claim_tile,
        StreamTileFn&& stream_tile
    ) {
        for (uint32_t tile = worker_id; tile < total_tiles; tile += worker_count) {
            if (claim_tile(tile)) {
                stream_tile(tile);
            }
        }
    }
};

// 5. MoE-Large (Cube-bound prefill/large-batch) schedule: 1C2V double-buffered
//    tile producer-consumer pipeline via local flags (0 global barriers).
struct MoELargeSchedule {
    uint32_t num_tokens;
    uint32_t top_k;
    uint32_t tile_m;
    uint32_t tile_n;
    uint32_t tile_k;

    template <typename LoadCubeFn, typename VectorEpilogueFn>
    static inline void run_ping_pong(
        uint32_t num_tiles,
        LoadCubeFn&& run_cube_tile,
        VectorEpilogueFn&& run_vector_tile
    ) {
        a5::PipeEventRing<2> ring;
        for (uint32_t t = 0; t < num_tiles; ++t) {
            run_cube_tile(t, ring.produce_slot());
            ring.advance_produce();
            run_vector_tile(t, ring.consume_slot());
            ring.advance_consume();
        }
    }
};

}  // namespace schedules
}  // namespace mindie_kernel

#endif  // MINDIE_KERNEL_NATIVE_SCHEDULE_SKELETONS_HPP_
