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

/* Clean-room parameterized device/host MegaKernel schedule skeletons.
 *
 * [Role] Express state-ownership-aligned, __aicore__-compilable schedule bodies:
 *   - Legacy-compatible 5 schedule descriptors (ScoreSelect, PagedAttn,
 *     Recurrence, MoESmall, MoELarge)
 *   - DoubleBufferPipeSkeleton (producer-consumer local-event pipeline)
 *   - TripletUbResidentSkeleton (zero-barrier 3-stage UB-resident fusion)
 *   - PersistentTileQueueSkeleton (static strided + dynamic work-stealing)
 *   - ControlledSplitKSchedule (small-M tall-K 32-core saturation + partial reduce)
 *   - PartialOLseAccumulator (online-softmax (O, LSE) epilogue merge for DCP/PCP/Split-KV)
 * [Invariants] Zero producer-consumer global barriers; explicit outer/page
 *   strides prevent hidden contiguous copies; zero model-specific constants;
 *   all methods carry MINDIE_DEVICE_INLINE (__aicore__ inline on bisheng).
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
    MINDIE_DEVICE_INLINE static void run_blocks(
        uint32_t num_blocks,
        PrefetchFn&& prefetch_block,
        ScoreAccumFn&& score_and_accum,
        EpilogueFn&& write_epilogue
    ) {
        a5::PipeEventRing<2> ring;
        if (num_blocks > 0U) {
            prefetch_block(0U, ring.produce_slot());
            ring.advance_produce();
        }
        for (uint32_t b = 0U; b < num_blocks; ++b) {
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

    MINDIE_DEVICE_INLINE bool resolve_state_offset(
        uint64_t slot_index,
        uint64_t payload_bytes,
        uint64_t* out
    ) const {
        return a5::checked_byte_offset_u64(
            0U,
            slot_index,
            state_slot_stride_bytes,
            payload_bytes,
            state_allocation_bytes,
            out
        );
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
    MINDIE_DEVICE_INLINE static void run_persistent(
        uint32_t total_tiles,
        uint32_t worker_id,
        uint32_t worker_count,
        ClaimTileFn&& claim_tile,
        StreamTileFn&& stream_tile
    ) {
        if (worker_count == 0U) {
            return;
        }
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
    MINDIE_DEVICE_INLINE static void run_ping_pong(
        uint32_t num_tiles,
        LoadCubeFn&& run_cube_tile,
        VectorEpilogueFn&& run_vector_tile
    ) {
        a5::PipeEventRing<2> ring;
        for (uint32_t t = 0U; t < num_tiles; ++t) {
            run_cube_tile(t, ring.produce_slot());
            ring.advance_produce();
            run_vector_tile(t, ring.consume_slot());
            ring.advance_consume();
        }
    }
};

// ---------------------------------------------------------------------------
// 6. Double-Buffered Producer-Consumer Pipe Skeleton (Zero Global Barriers)
// ---------------------------------------------------------------------------
template <uint32_t Depth = 2U>
struct DoubleBufferPipeSkeleton {
    static_assert(Depth >= 2U && (Depth & (Depth - 1U)) == 0U, "Depth must be power-of-two >= 2");

    template <typename ProduceFn, typename ConsumeFn>
    MINDIE_DEVICE_INLINE static void run(
        uint32_t num_steps,
        ProduceFn&& produce_step,
        ConsumeFn&& consume_step
    ) {
        if (num_steps == 0U) {
            return;
        }
        a5::PipeEventRing<Depth> ring;
        const uint32_t prime = (Depth - 1U) < num_steps ? (Depth - 1U) : num_steps;
        for (uint32_t p = 0U; p < prime; ++p) {
            produce_step(p, ring.produce_slot());
            ring.advance_produce();
        }
        for (uint32_t step = 0U; step < num_steps; ++step) {
            const uint32_t next_prod = step + prime;
            if (next_prod < num_steps) {
                produce_step(next_prod, ring.produce_slot());
                ring.advance_produce();
            }
            consume_step(step, ring.consume_slot());
            ring.advance_consume();
        }
    }

    template <typename LoadFn, typename ComputeFn, typename StoreFn>
    MINDIE_DEVICE_INLINE static void run_staged(
        uint32_t num_steps,
        LoadFn&& load_step,
        ComputeFn&& compute_step,
        StoreFn&& store_step
    ) {
        if (num_steps == 0U) {
            return;
        }
        a5::PipeEventRing<Depth> ring;
        load_step(0U, ring.produce_slot());
        ring.advance_produce();
        for (uint32_t step = 0U; step < num_steps; ++step) {
            if (step + 1U < num_steps) {
                load_step(step + 1U, ring.produce_slot());
                ring.advance_produce();
            }
            const uint32_t slot = ring.consume_slot();
            compute_step(step, slot);
            store_step(step, slot);
            ring.advance_consume();
        }
    }
};

// ---------------------------------------------------------------------------
// 7. Triplet UB-Resident Zero-Barrier Skeleton
//    Fuses Load -> MidCompute -> EpilogueStore directly inside UB ping-pong
//    slots with zero intermediate HBM round-trips and zero global barriers.
// ---------------------------------------------------------------------------
template <
    typename Profile,
    uint64_t Stage0UbBytes,
    uint64_t Stage1UbBytes,
    uint64_t Stage2UbBytes,
    uint32_t PingPongCopies = 2U,
    uint64_t UbReserveBytes = 0ULL
>
struct TripletUbBudget {
    static constexpr uint64_t per_copy_ub = Stage0UbBytes + Stage1UbBytes + Stage2UbBytes;
    static constexpr uint64_t total_ub = per_copy_ub * PingPongCopies;
    using Guard = a5::SramBudget<Profile, total_ub, 0ULL, 0ULL, 0ULL, 0ULL, UbReserveBytes>;
    static constexpr bool ok = Guard::ok;
};

struct TripletUbResidentSkeleton {
    template <typename Stage0LoadFn, typename Stage1MidFn, typename Stage2StoreFn>
    MINDIE_DEVICE_INLINE static void run(
        uint32_t num_tiles,
        Stage0LoadFn&& stage0_load_to_ub,
        Stage1MidFn&& stage1_ub_compute,
        Stage2StoreFn&& stage2_ub_epilogue_store
    ) {
        if (num_tiles == 0U) {
            return;
        }
        a5::PipeEventRing<2U> ring;
        stage0_load_to_ub(0U, ring.produce_slot());
        ring.advance_produce();
        for (uint32_t t = 0U; t < num_tiles; ++t) {
            if (t + 1U < num_tiles) {
                stage0_load_to_ub(t + 1U, ring.produce_slot());
                ring.advance_produce();
            }
            const uint32_t slot = ring.consume_slot();
            stage1_ub_compute(t, slot);
            stage2_ub_epilogue_store(t, slot);
            ring.advance_consume();
        }
    }
};

// ---------------------------------------------------------------------------
// 8. Persistent Work-Stealing Tile Queue Skeleton
//    Supports static strided, dynamic single-tile stealing, and chunk stealing.
// ---------------------------------------------------------------------------
struct TileChunk {
    uint32_t begin;
    uint32_t end;

    MINDIE_DEVICE_INLINE constexpr bool empty() const {
        return begin >= end;
    }

    MINDIE_DEVICE_INLINE constexpr uint32_t size() const {
        return empty() ? 0U : (end - begin);
    }
};

struct PersistentTileQueueSkeleton {
    template <typename WorkFn>
    MINDIE_DEVICE_INLINE static void run_strided(
        uint32_t total_tiles,
        uint32_t worker_id,
        uint32_t worker_count,
        WorkFn&& execute_tile
    ) {
        if (worker_count == 0U) {
            return;
        }
        for (uint32_t tile = worker_id; tile < total_tiles; tile += worker_count) {
            execute_tile(tile);
        }
    }

    // Dynamic work-stealing: claim_next_tile() atomically returns the next tile
    // index and returns >= total_tiles once the queue is exhausted.
    template <typename ClaimNextFn, typename WorkFn>
    MINDIE_DEVICE_INLINE static uint32_t run_dynamic(
        uint32_t total_tiles,
        ClaimNextFn&& claim_next_tile,
        WorkFn&& execute_tile
    ) {
        uint32_t processed = 0U;
        while (true) {
            const uint32_t tile = claim_next_tile();
            if (tile >= total_tiles) {
                break;
            }
            execute_tile(tile);
            ++processed;
        }
        return processed;
    }

    // Dynamic chunk stealing: amortizes atomic contention across chunk_size tiles.
    template <typename ClaimChunkFn, typename WorkFn>
    MINDIE_DEVICE_INLINE static uint32_t run_chunked(
        uint32_t total_tiles,
        uint32_t chunk_size,
        ClaimChunkFn&& claim_chunk_start,
        WorkFn&& execute_tile
    ) {
        if (total_tiles == 0U || chunk_size == 0U) {
            return 0U;
        }
        uint32_t processed = 0U;
        while (true) {
            const uint32_t start = claim_chunk_start(chunk_size);
            if (start >= total_tiles) {
                break;
            }
            const uint32_t rem = total_tiles - start;
            const uint32_t stop = start + (chunk_size < rem ? chunk_size : rem);
            for (uint32_t tile = start; tile < stop; ++tile) {
                execute_tile(tile);
                ++processed;
            }
        }
        return processed;
    }
};

// ---------------------------------------------------------------------------
// 9. Controlled Split-K Partial-Reduce Skeleton
//    Addresses small-M tall-K 32-AIC-core saturation without over-splitting.
// ---------------------------------------------------------------------------
struct SplitKSlice {
    uint64_t mn_tile;
    uint32_t m_tile;
    uint32_t n_tile;
    uint32_t split_idx;
    uint32_t split_count;
    uint32_t k_begin;
    uint32_t k_end;
    bool needs_reduce;
};

struct ControlledSplitKSchedule {
    uint32_t m_tiles;
    uint32_t n_tiles;
    uint32_t k_total;
    uint32_t k_tile;
    uint32_t target_cores;
    uint32_t max_split_k;
    uint32_t min_k_tiles_per_slice;

    MINDIE_DEVICE_INLINE constexpr ControlledSplitKSchedule(
        uint32_t m_t,
        uint32_t n_t,
        uint32_t k_tot,
        uint32_t k_t,
        uint32_t cores = a5::ActiveArch::aic,
        uint32_t max_splits = 16U,
        uint32_t min_k_tiles = 2U
    )
        : m_tiles(m_t),
          n_tiles(n_t),
          k_total(k_tot),
          k_tile(k_t),
          target_cores(cores),
          max_split_k(max_splits),
          min_k_tiles_per_slice(min_k_tiles == 0U ? 1U : min_k_tiles) {}

    MINDIE_DEVICE_INLINE constexpr uint64_t mn_tile_count() const {
        return static_cast<uint64_t>(m_tiles) * static_cast<uint64_t>(n_tiles);
    }

    MINDIE_DEVICE_INLINE constexpr uint32_t compute_split_k() const {
        const uint64_t mn = mn_tile_count();
        if (mn == 0ULL || k_total == 0U || k_tile == 0U || target_cores == 0U) {
            return 1U;
        }
        if (mn >= static_cast<uint64_t>(target_cores)) {
            return 1U;
        }
        const uint64_t k_iters = a5::ceil_div_u64(k_total, k_tile);
        const uint64_t max_by_k = k_iters / static_cast<uint64_t>(min_k_tiles_per_slice);
        if (max_by_k <= 1ULL) {
            return 1U;
        }
        uint64_t desired = a5::ceil_div_u64(static_cast<uint64_t>(target_cores), mn);
        if (max_split_k > 0U && desired > static_cast<uint64_t>(max_split_k)) {
            desired = static_cast<uint64_t>(max_split_k);
        }
        if (desired > max_by_k) {
            desired = max_by_k;
        }
        if (desired > static_cast<uint64_t>(UINT32_MAX)) {
            desired = static_cast<uint64_t>(UINT32_MAX);
        }
        return desired == 0ULL ? 1U : static_cast<uint32_t>(desired);
    }

    // Single source of truth resolving requested split_k (0 = auto-split).
    MINDIE_DEVICE_INLINE constexpr uint32_t resolve_split_k(uint32_t split_k) const {
        return split_k == 0U ? compute_split_k() : split_k;
    }

    MINDIE_DEVICE_INLINE constexpr uint64_t total_partial_tasks(uint32_t split_k = 0U) const {
        const uint32_t splits = resolve_split_k(split_k);
        return mn_tile_count() * static_cast<uint64_t>(splits);
    }

    MINDIE_DEVICE_INLINE constexpr SplitKSlice resolve_slice(
        uint64_t linear_task_id,
        uint32_t split_k = 0U
    ) const {
        const uint32_t splits = resolve_split_k(split_k);
        const uint64_t splits_u64 = static_cast<uint64_t>(splits);
        const uint64_t mn_tile = linear_task_id / splits_u64;
        const uint32_t split_idx = static_cast<uint32_t>(linear_task_id % splits_u64);
        const uint32_t m_idx = n_tiles > 0U ? static_cast<uint32_t>(mn_tile / n_tiles) : 0U;
        const uint32_t n_idx = n_tiles > 0U ? static_cast<uint32_t>(mn_tile % n_tiles) : 0U;
        const uint64_t k_iters = k_tile > 0U ? a5::ceil_div_u64(k_total, k_tile) : 0ULL;
        const uint64_t base_iters = k_iters / splits_u64;
        const uint64_t rem_iters = k_iters % splits_u64;
        const uint64_t split_u64 = static_cast<uint64_t>(split_idx);
        const uint64_t start_iter = split_u64 * base_iters + (split_u64 < rem_iters ? split_u64 : rem_iters);
        const uint64_t slice_iters = base_iters + (split_u64 < rem_iters ? 1ULL : 0ULL);
        const uint64_t k_beg_u64 = start_iter * static_cast<uint64_t>(k_tile);
        const uint64_t k_raw_end = (start_iter + slice_iters) * static_cast<uint64_t>(k_tile);
        const uint32_t k_beg = k_beg_u64 > k_total ? k_total : static_cast<uint32_t>(k_beg_u64);
        const uint32_t k_end = k_raw_end > k_total ? k_total : static_cast<uint32_t>(k_raw_end);
        return SplitKSlice{
            mn_tile, m_idx, n_idx, split_idx, splits, k_beg, k_end, splits > 1U,
        };
    }

    template <typename PartialGemmFn>
    MINDIE_DEVICE_INLINE void run_partial(
        uint32_t worker_id,
        uint32_t worker_count,
        uint32_t split_k,
        PartialGemmFn&& execute_slice
    ) const {
        if (worker_count == 0U) {
            return;
        }
        const uint32_t splits = resolve_split_k(split_k);
        const uint64_t tasks = total_partial_tasks(splits);
        for (uint64_t task_id = worker_id; task_id < tasks; task_id += worker_count) {
            execute_slice(resolve_slice(task_id, splits));
        }
    }

    template <typename ReduceTileFn>
    MINDIE_DEVICE_INLINE void run_reduce(
        uint32_t worker_id,
        uint32_t worker_count,
        uint32_t split_k,
        ReduceTileFn&& reduce_mn_tile
    ) const {
        if (worker_count == 0U) {
            return;
        }
        const uint32_t splits = resolve_split_k(split_k);
        if (splits <= 1U) {
            return;
        }
        const uint64_t total = mn_tile_count();
        for (uint64_t mn_tile = worker_id; mn_tile < total; mn_tile += worker_count) {
            reduce_mn_tile(mn_tile, splits);
        }
    }
};

// ---------------------------------------------------------------------------
// 10. PartialOLseAccumulator: Sequence-Core Epilogue Struct
//     Supports numerically-stable online-softmax (O, LSE) partial updates and
//     multi-shard combine for DCP / PCP / Split-KV without host round-trips.
// ---------------------------------------------------------------------------
struct PartialOLseAccumulator {
    static constexpr float kNegInfSentinel = -3.402823466e+38F;

    float max_logit = kNegInfSentinel;
    float sum_exp = 0.0F;
    float lse = kNegInfSentinel;
    bool initialized = false;

    MINDIE_DEVICE_INLINE static constexpr bool is_empty_lse(float v) {
        return v <= kNegInfSentinel;
    }

    MINDIE_DEVICE_INLINE constexpr void reset() {
        max_logit = kNegInfSentinel;
        sum_exp = 0.0F;
        lse = kNegInfSentinel;
        initialized = false;
    }

    MINDIE_DEVICE_INLINE constexpr void seed_lse(float initial_lse) {
        if (is_empty_lse(initial_lse)) {
            reset();
            return;
        }
        lse = initial_lse;
        max_logit = initial_lse;
        sum_exp = 1.0F;
        initialized = true;
    }

    // Online-softmax block update: computes rescaling factors for running
    // unnormalized accumulator `acc_o = acc_o * rescale_prev + block_o * rescale_curr`.
    template <typename ExpFn>
    MINDIE_DEVICE_INLINE void update_block_stats(
        float block_max,
        float block_sum,
        float* out_rescale_prev,
        float* out_rescale_curr,
        ExpFn&& exp_fn
    ) {
        if (block_sum <= 0.0F || is_empty_lse(block_max)) {
            if (out_rescale_prev) {
                *out_rescale_prev = initialized ? 1.0F : 0.0F;
            }
            if (out_rescale_curr) {
                *out_rescale_curr = 0.0F;
            }
            return;
        }
        if (!initialized) {
            max_logit = block_max;
            sum_exp = block_sum;
            initialized = true;
            if (out_rescale_prev) {
                *out_rescale_prev = 0.0F;
            }
            if (out_rescale_curr) {
                *out_rescale_curr = 1.0F;
            }
            return;
        }
        const float m_new = block_max > max_logit ? block_max : max_logit;
        const float r_prev = static_cast<float>(exp_fn(max_logit - m_new));
        const float r_curr = static_cast<float>(exp_fn(block_max - m_new));
        sum_exp = sum_exp * r_prev + block_sum * r_curr;
        max_logit = m_new;
        if (out_rescale_prev) {
            *out_rescale_prev = r_prev;
        }
        if (out_rescale_curr) {
            *out_rescale_curr = r_curr;
        }
    }

    template <typename LogFn>
    MINDIE_DEVICE_INLINE float finalize_lse(LogFn&& log_fn) {
        if (!initialized || sum_exp <= 0.0F) {
            lse = kNegInfSentinel;
            return lse;
        }
        lse = max_logit + static_cast<float>(log_fn(sum_exp));
        return lse;
    }

    // Normalized (O, LSE) pair merge for DCP/PCP/Split-KV combine:
    //   O_merged = alpha_self * O_self + alpha_other * O_other
    //   LSE_merged = m + log(exp(lse_self - m) + exp(lse_other - m))
    template <typename ExpFn, typename LogFn>
    MINDIE_DEVICE_INLINE void merge_lse_weights(
        float other_lse,
        float* out_alpha_self,
        float* out_alpha_other,
        ExpFn&& exp_fn,
        LogFn&& log_fn
    ) {
        if (is_empty_lse(other_lse)) {
            if (out_alpha_self) {
                *out_alpha_self = initialized ? 1.0F : 0.0F;
            }
            if (out_alpha_other) {
                *out_alpha_other = 0.0F;
            }
            return;
        }
        if (!initialized) {
            seed_lse(other_lse);
            if (out_alpha_self) {
                *out_alpha_self = 0.0F;
            }
            if (out_alpha_other) {
                *out_alpha_other = 1.0F;
            }
            return;
        }
        const float m_new = other_lse > lse ? other_lse : lse;
        const float w_self = static_cast<float>(exp_fn(lse - m_new));
        const float w_other = static_cast<float>(exp_fn(other_lse - m_new));
        const float denom = w_self + w_other;
        if (denom <= 0.0F) {
            if (out_alpha_self) {
                *out_alpha_self = 0.0F;
            }
            if (out_alpha_other) {
                *out_alpha_other = 0.0F;
            }
            return;
        }
        const float inv_denom = 1.0F / denom;
        if (out_alpha_self) {
            *out_alpha_self = w_self * inv_denom;
        }
        if (out_alpha_other) {
            *out_alpha_other = w_other * inv_denom;
        }
        lse = m_new + static_cast<float>(log_fn(denom));
        max_logit = lse;
        sum_exp = 1.0F;
    }

    template <typename DstPtr>
    MINDIE_DEVICE_INLINE void finalize_empty(DstPtr dst_o, uint32_t head_dim) {
        if (!initialized) {
            for (uint32_t d = 0U; d < head_dim; ++d) {
                dst_o[d] = 0.0F;
            }
            lse = kNegInfSentinel;
        }
    }

    template <typename DstPtr, typename SrcPtr, typename ExpFn, typename LogFn>
    MINDIE_DEVICE_INLINE void merge_partial(
        DstPtr dst_o,
        SrcPtr src_o,
        float src_lse,
        uint32_t head_dim,
        ExpFn&& exp_fn,
        LogFn&& log_fn
    ) {
        if (is_empty_lse(src_lse)) {
            finalize_empty(dst_o, head_dim);
            return;
        }
        if (!initialized) {
            // Direct copy avoids 0.0F * NaN contamination on uninitialized/poisoned outputs.
            seed_lse(src_lse);
            for (uint32_t d = 0U; d < head_dim; ++d) {
                dst_o[d] = src_o[d];
            }
            return;
        }
        float alpha_self = 0.0F;
        float alpha_other = 0.0F;
        merge_lse_weights(src_lse, &alpha_self, &alpha_other, exp_fn, log_fn);
        for (uint32_t d = 0U; d < head_dim; ++d) {
            dst_o[d] = alpha_self * dst_o[d] + alpha_other * src_o[d];
        }
    }
};

}  // namespace schedules
}  // namespace mindie_kernel

#endif  // MINDIE_KERNEL_NATIVE_SCHEDULE_SKELETONS_HPP_
