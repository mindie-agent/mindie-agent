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

#ifndef MSIM_ENGINE_ACCEL_MATRIX_H
#define MSIM_ENGINE_ACCEL_MATRIX_H
#ifndef msim_abi_version

#ifdef _MSC_VER
#include <intrin.h>
#endif

static bool msim_mul_u64(uint64_t a, uint64_t b, uint64_t *out)
{
#if defined(__SIZEOF_INT128__)
    __uint128_t wide = (__uint128_t)a * b;
    if (wide > UINT64_MAX) return false;
    *out = (uint64_t)wide;
#elif defined(_MSC_VER) && defined(_M_X64)
    uint64_t high;
    *out = _umul128(a, b, &high);
    if (high != 0) return false;
#else
    if (b != 0 && a > UINT64_MAX / b) return false;
    *out = a * b;
#endif
    return true;
}

static bool msim_add_u64(uint64_t *total, uint64_t value)
{
    if (value > UINT64_MAX - *total) return false;
    *total += value;
    return true;
}

static uint64_t msim_ceil_u64(uint64_t n, uint64_t d)
{
    return n / d + (n % d != 0);
}

static uint64_t msim_owner_count(uint64_t n, uint32_t owner, uint32_t cores)
{
    return n / cores + (owner < n % cores);
}

/* Each row returns count, summed M, summed N and area, followed by the four
 * full/M-tail/N-tail/corner tile counts. Rows are in physical owner order. */
MSIM_EXPORT int32_t msim_grouped_owner_rectangles(
    const int64_t *rows, size_t groups, uint64_t n, uint64_t tm, uint64_t tn,
    uint32_t cores, uint64_t *out, size_t out_cells)
{
    uint32_t offset = 0;
    uint64_t nn, g;
    if ((groups && rows == NULL) || out == NULL || cores == 0 || cores > MSIM_MAX_U
        || tm == 0 || tn == 0 || out_cells < (size_t)cores * 8u) return MSIM_E_RANGE;
    memset(out, 0, (size_t)cores * 8u * sizeof(uint64_t));
    if (n == 0) return 0;
    nn = msim_ceil_u64(n, tn);
    for (g = 0; g < groups; g++) {
        uint64_t nm, tiles, last_row, m_tail, n_tail = n % tn;
        uint64_t last_n[MSIM_MAX_U] = {0};
        uint32_t core;
        if (rows[g] < 0) return MSIM_E_VALUE;
        if (rows[g] == 0) continue;
        nm = msim_ceil_u64((uint64_t)rows[g], tm);
        m_tail = (uint64_t)rows[g] % tm;
        if (!msim_mul_u64(nm, nn, &tiles)) return MSIM_E_RANGE;
        last_row = tiles - nn;
        if (n_tail != 0) {
            uint32_t a = cores, b = (uint32_t)(nn % cores), period;
            while (b != 0) { uint32_t rem = a % b; a = b; b = rem; }
            period = cores / a;
            for (core = 0; core < period && core < nm; core++) {
                uint32_t pos = (uint32_t)(((core + 1u) * (nn % cores) + cores - 1u) % cores);
                last_n[pos] = msim_owner_count(nm, core, period);
            }
        }
        for (core = 0; core < cores; core++) {
            uint64_t count = msim_owner_count(tiles, core, cores);
            uint64_t mt = m_tail ? count - msim_owner_count(last_row, core, cores) : 0;
            uint64_t nt = last_n[core];
            uint64_t both = m_tail && n_tail && (tiles - 1) % cores == core;
            uint64_t counts[4] = {count - mt - (nt - both), mt - both, nt - both, both};
            uint64_t *dst = out + (size_t)((offset + core) % cores) * 8u;
            uint32_t kind;
            if (!msim_add_u64(&dst[0], count)) return MSIM_E_RANGE;
            for (kind = 0; kind < 4; kind++) {
                uint64_t m_extent, n_extent, sum_m, sum_n, area;
                if (counts[kind] == 0) continue;
                m_extent = (kind & 1u) ? m_tail : tm;
                n_extent = (kind & 2u) ? n_tail : tn;
                if (!msim_mul_u64(counts[kind], m_extent, &sum_m)
                    || !msim_mul_u64(counts[kind], n_extent, &sum_n)
                    || !msim_mul_u64(sum_m, n_extent, &area)
                    || !msim_add_u64(&dst[1], sum_m) || !msim_add_u64(&dst[2], sum_n)
                    || !msim_add_u64(&dst[3], area) || !msim_add_u64(&dst[4 + kind], counts[kind]))
                    return MSIM_E_RANGE;
            }
        }
        offset = (uint32_t)((offset + tiles % cores) % cores);
    }
    return 0;
}

typedef struct {
    uint64_t tm, tn, tk, split_k;
    uint64_t footprint[5];  /* L1, L0A, L0B, L0C, UB */
    double bound_ms;       /* calibrated bound of the selected Split-K mode */
} msim_matrix_candidate;
_Static_assert(sizeof(msim_matrix_candidate) == 80, "matrix candidate ABI");

static bool msim_matrix_less(const msim_matrix_candidate *a, uint64_t aw, uint64_t ab,
                            const msim_matrix_candidate *b, uint64_t bw, uint64_t bb)
{
    if (a->bound_ms != b->bound_ms) return a->bound_ms < b->bound_ms;
    if (aw != bw) return aw < bw;
    if (a->split_k != b->split_k) return a->split_k > b->split_k;
    if (a->tk != b->tk) return a->tk > b->tk;
    if (ab != bb) return ab < bb;
    if (a->tm != b->tm) return a->tm < b->tm;
    return a->tn < b->tn;
}

/* Primary candidates retain precedence over the capacity-subtile retry. */
MSIM_EXPORT int32_t msim_select_matrix_mapping(
    const int64_t *rows, size_t groups, uint64_t n, uint32_t cores,
    const uint64_t *capacities, const msim_matrix_candidate *candidates,
    size_t primary, size_t total, size_t *out_index)
{
    size_t i, best = SIZE_MAX;
    uint64_t best_waves = 0, best_bytes = 0;
    if ((groups && rows == NULL) || capacities == NULL || candidates == NULL
        || out_index == NULL || primary > total || cores == 0) return MSIM_E_RANGE;
    for (i = 0; i < total; i++) {
        const msim_matrix_candidate *candidate = &candidates[i];
        uint64_t tiles_m = 0, tiles, waves, bytes = 0;
        size_t j;
        if (i == primary && best != SIZE_MAX) break;
        if (candidate->tm == 0 || candidate->tn == 0 || candidate->tk == 0
            || candidate->split_k == 0) return MSIM_E_VALUE;
        for (j = 0; j < 5; j++) {
            if (candidate->footprint[j] > capacities[j]) break;
            if (!msim_add_u64(&bytes, candidate->footprint[j])) return MSIM_E_RANGE;
        }
        if (j != 5 || !isfinite(candidate->bound_ms) || candidate->bound_ms < 0.0) continue;
        for (j = 0; j < groups; j++) {
            if (rows[j] < 0) return MSIM_E_VALUE;
            if (!msim_add_u64(&tiles_m, msim_ceil_u64((uint64_t)rows[j], candidate->tm)))
                return MSIM_E_RANGE;
        }
        if (!msim_mul_u64(tiles_m, msim_ceil_u64(n, candidate->tn), &tiles)) return MSIM_E_RANGE;
        waves = msim_ceil_u64(tiles, cores);
        if (best == SIZE_MAX || msim_matrix_less(candidate, waves, bytes, &candidates[best],
                                                best_waves, best_bytes)) {
            best = i;
            best_waves = waves;
            best_bytes = bytes;
        }
    }
    *out_index = best;
    return 0;
}
#endif /* production symbols */
#endif /* MSIM_ENGINE_ACCEL_MATRIX_H */
