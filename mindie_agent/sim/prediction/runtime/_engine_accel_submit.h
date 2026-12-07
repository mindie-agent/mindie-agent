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

/* Incremental pure-DAG submission for the C11 arena kernel (engine-arena/2).
 *
 * [Role] Validate and mirror one batch of task/link rows plus placement units
 *   into the owning context, appending to the existing incremental frontier.
 * [Invariants] Every span, ownership slice, aggregate demand and dependency is
 *   checked before the first table mutation.  Link slices must be disjoint:
 *   a task's ``nlink`` rows are owned exactly once, so ``sum(nlink) <= nlinks``
 *   and no two tasks may cite the same link cell.  Placement slices are bounded
 *   per link and rebased into the growable context pool; ``c->nu`` advances by
 *   exactly the new placement count.  The pool is not a lifetime quota: it
 *   grows geometrically up to the signed 32-bit offset domain, and the Python
 *   bridge reclaims it at a safe empty boundary.
 * [Timeouts & Locks] No threads, locks, I/O or unbounded loops; every loop is
 *   bounded by the caller's row/link/dep counts.
 * [Side-Effect Policy] Writes only the owning context and the caller-provided
 *   slot/status outputs, and only after the complete preflight succeeds.
 */
#ifndef MSIM_ENGINE_ACCEL_SUBMIT_H
#define MSIM_ENGINE_ACCEL_SUBMIT_H

#include "_engine_accel_core.h"

static int32_t submit_reject(int32_t *st, size_t nst, int32_t code,
                             size_t row, int32_t reason)
{
    if (st != NULL && nst >= 4) {
        st[2] = (int32_t)row;
        st[3] = reason;
    }
    return reject(st, nst, code);
}

/* Read-only ownership and scalar-bounds preflight for submitted task rows. */
static int32_t submit_rows_check(msim_ctx *c, const uint64_t *rows, size_t nrows,
                                 size_t row_stride, size_t nlinks,
                                 size_t *sum_nlink, int32_t *st, size_t nst)
{
    size_t i, total = 0;
    if (nlinks > 0) memset(c->gid, 0, nlinks * sizeof(int32_t));
    for (i = 0; i < nrows; i++) {
        const uint64_t *row = rows + i * row_stride;
        int64_t waiting = (int64_t)row[4];
        int64_t nlink = (int64_t)row[9], lstart = (int64_t)row[10];
        double start = msim_from_bits(row[6]);
        double latency = msim_from_bits(row[7]);
        double release = msim_from_bits(row[8]);
        if (row[1] & ~(uint64_t)MSIM_TASK_FLAGS)
            return submit_reject(st, nst, MSIM_E_RANGE, i, 6);
        if ((row[1] & MSIM_F_FIRST_SERVICE) && isinf(msim_from_bits(row[5])))
            return submit_reject(st, nst, MSIM_E_VALUE, i, 1);
        if (row[2] > (uint64_t)INT64_MAX) return reject(st, nst, MSIM_E_RANGE);
        if (row[3] < 1u || row[3] == UINT64_MAX)
            return reject(st, nst, MSIM_E_RANGE);
        if (waiting < 0) return reject(st, nst, MSIM_E_RANGE);
        if (nlink < 0 || lstart < 0) return reject(st, nst, MSIM_E_RANGE);
        if ((uint64_t)lstart > (uint64_t)nlinks
            || (uint64_t)nlink > (uint64_t)nlinks - (uint64_t)lstart)
            return reject(st, nst, MSIM_E_RANGE);
        if (!isfinite(start) || !isfinite(latency) || latency < 0.0 || !isfinite(release))
            return submit_reject(st, nst, MSIM_E_VALUE, i, 1);
        if (row[11] > 1u) return reject(st, nst, MSIM_E_RANGE);
        if ((size_t)nlink > SIZE_MAX - total)
            return reject(st, nst, MSIM_E_RANGE);
        total += (size_t)nlink;
        if (total > nlinks) return reject(st, nst, MSIM_E_RANGE);
        {
            int64_t k;
            for (k = 0; k < nlink; k++) {
                size_t cell = (size_t)lstart + (size_t)k;
                if (c->gid[cell] != 0) return reject(st, nst, MSIM_E_RANGE);
                c->gid[cell] = 1;
            }
        }
    }
    *sum_nlink = total;
    return 0;
}

/* Per-link preflight: owner/resource/remaining/capacity and bounded units. */
static int32_t submit_links_check(msim_ctx *c, const uint64_t *links,
                                  size_t nlinks, size_t link_stride,
                                  const uint32_t *place, size_t nplace,
                                  size_t nrows, int32_t *st, size_t nst)
{
    size_t i;
    for (i = 0; i < nlinks; i++) {
        const uint64_t *row = links + i * link_stride;
        uint64_t lflags = row[5] >> 32;
        int64_t owner = (int64_t)row[0], res = (int64_t)row[1];
        int64_t ps = (int64_t)row[4], pl = (int64_t)(row[5] & 0xFFFFFFFFULL);
        double rem = msim_from_bits(row[2]), cap = msim_from_bits(row[3]);
        if (lflags > 1u) return reject(st, nst, MSIM_E_RANGE);
        if (owner < 0 || (uint64_t)owner >= (uint64_t)nrows)
            return reject(st, nst, MSIM_E_RANGE);
        if (res < 0 || res >= c->nres) return submit_reject(st, nst, MSIM_E_RANGE, (size_t)owner, 5);
        if (!isfinite(rem) || rem <= 0.0) return submit_reject(st, nst, MSIM_E_VALUE, (size_t)owner, 2);
        if (isnan(cap) || cap <= 0.0) return submit_reject(st, nst, MSIM_E_VALUE, (size_t)owner, 3);
        if (ps < 0 || pl < 0 || pl > MSIM_MAX_U)
            return reject(st, nst, MSIM_E_RANGE);
        if ((uint64_t)ps > (uint64_t)nplace
            || (uint64_t)pl > (uint64_t)nplace - (uint64_t)ps)
            return reject(st, nst, MSIM_E_RANGE);
        {
            int64_t k;
            for (k = 0; k < pl; k++)
                if ((int64_t)place[ps + k] >= (int64_t)c->res[res].units)
                    return submit_reject(st, nst, MSIM_E_VALUE, (size_t)owner, 4);
        }
    }
    return 0;
}

/* Dependencies must cite this batch and an already-live predecessor slot. */
static int32_t submit_deps_check(msim_ctx *c, const int32_t *dep_task,
                                 const int32_t *dep_pred, size_t ndeps,
                                 size_t nrows, int32_t *st, size_t nst)
{
    size_t i;
    for (i = 0; i < ndeps; i++) {
        if (dep_task[i] < 0 || (size_t)dep_task[i] >= nrows)
            return reject(st, nst, MSIM_E_RANGE);
        if (!slot_ok(c, dep_pred[i])) return reject(st, nst, MSIM_E_RANGE);
    }
    return 0;
}

/* Incremental submission: every row/link/placement cell is validated before the
 * first table mutation.  On success ``out_slots`` receives each assigned slot. */
MSIM_EXPORT int32_t msim_ctx_submit(void *ctx, const uint64_t *rows, size_t nrows,
                        size_t row_stride, const uint64_t *links, size_t nlinks,
                        size_t link_stride, const uint32_t *place, size_t nplace,
                        const int32_t *dep_task, const int32_t *dep_pred,
                        size_t ndeps, int32_t *out_slots, size_t nslots,
                        int32_t *st, size_t nst)
{
    msim_ctx *c = (msim_ctx *)ctx;
    size_t i, sum_nlink = 0, need_l, base, ready_cnt = 0;
    if (st != NULL && nst >= 2) { st[0] = 0; st[1] = 0; }
    if (st != NULL && nst >= 4) { st[2] = 0; st[3] = 0; }
    if (!ctx_ok(c)) return reject(st, nst, MSIM_E_STATE);
    if (nrows == 0) {
        if (nlinks != 0 || nplace != 0 || ndeps != 0)
            return reject(st, nst, MSIM_E_RANGE);
        return 0;
    }
    if (out_slots == NULL || nslots < nrows) return reject(st, nst, MSIM_E_RANGE);
    if (ndeps > 0 && (dep_task == NULL || dep_pred == NULL))
        return reject(st, nst, MSIM_E_RANGE);
    {
        size_t live_edges = (c->sn > c->sfree_n) ? (size_t)(c->sn - c->sfree_n) : 0;
        if (!msim_fits(live_edges, ndeps, (size_t)MSIM_MAX_OWN))
            return reject(st, nst, MSIM_E_RANGE);
    }
    if (rows == NULL) return reject(st, nst, MSIM_E_RANGE);
    if (links == NULL && nlinks > 0) return reject(st, nst, MSIM_E_RANGE);
    if (place == NULL && nplace > 0) return reject(st, nst, MSIM_E_RANGE);
    if (row_stride < (size_t)MSIM_TASK_STRIDE) return reject(st, nst, MSIM_E_RANGE);
    if (nlinks > 0 && link_stride < (size_t)MSIM_LINK_STRIDE)
        return reject(st, nst, MSIM_E_RANGE);
    if (row_stride > SIZE_MAX / nrows) return reject(st, nst, MSIM_E_RANGE);
    if (nlinks > 0 && link_stride > SIZE_MAX / nlinks)
        return reject(st, nst, MSIM_E_RANGE);
    if (!msim_fits((size_t)c->live_n, nrows, MSIM_MAX_T))
        return reject(st, nst, MSIM_E_FULL);
    if (nlinks > (size_t)MSIM_MAX_L) return reject(st, nst, MSIM_E_FULL);
    if (!msim_fits((size_t)c->nu, nplace, (size_t)INT32_MAX))
        return reject(st, nst, MSIM_E_RANGE);
    if (!msim_index_reserve(c, (int32_t)(nrows > nlinks ? nrows : nlinks)))
        return reject(st, nst, MSIM_E_RANGE);
    if (submit_rows_check(c, rows, nrows, row_stride, nlinks, &sum_nlink, st, nst))
        return -1;
    if (submit_links_check(c, links, nlinks, link_stride, place, nplace,
                           nrows, st, nst))
        return -1;
    for (i = 0; i < nrows; i++) {
        const uint64_t *row = rows + i * row_stride;
        uint64_t cohort = row[3];
        int64_t k, nlink = (int64_t)row[9], lstart = (int64_t)row[10];
        for (k = 0; k < nlink; k++) {
            const uint64_t *lrow = links + (size_t)(lstart + k) * link_stride;
            uint64_t lw = (lrow[5] >> 32) & 1u;
            if (lrow[0] != i) return reject(st, nst, MSIM_E_RANGE);
            if (lw) {
                int64_t pl = (int64_t)(lrow[5] & 0xFFFFFFFFULL);
                if (cohort <= 1u || pl <= 0 || (uint64_t)pl < cohort
                    || ((uint64_t)pl % cohort) != 0u)
                    return reject(st, nst, MSIM_E_RANGE);
            }
        }
    }
    if (submit_deps_check(c, dep_task, dep_pred, ndeps, nrows, st, nst))
        return -1;
    if (!msim_tasks_reserve(c, c->live_n + (int32_t)nrows))
        return reject(st, nst, MSIM_E_RANGE);
    /* Reserve exact new link cells (accounting for reused slot blocks) before mutation. */
    {
        size_t new_l = 0;
        for (i = 0; i < nrows; i++) {
            int32_t slot = c->free[c->free_n - 1 - (int32_t)i];
            int64_t nlink = (int64_t)(rows + i * row_stride)[9];
            if (c->task[slot].link_block < 0 || c->task[slot].link_block_len < (int32_t)nlink)
                new_l += (size_t)nlink;
        }
        need_l = (size_t)c->nl + new_l;
        if (!msim_fits((size_t)c->nl, new_l, (size_t)MSIM_MAX_L))
            return reject(st, nst, MSIM_E_FULL);
    }
    if (!msim_grow(&c->link, &c->link_cap, (int32_t)need_l,
                   sizeof(msim_link)))
        return reject(st, nst, MSIM_E_RANGE);
    if (!msim_edge_reserve(c, ndeps))
        return reject(st, nst, MSIM_E_RANGE);
    for (i = 0; i < nrows; i++) {
        if ((int64_t)(rows + i * row_stride)[4] == 0) ready_cnt++;
    }
    if (ready_cnt > 0 && !msim_grow(&c->new_ready, &c->new_ready_cap,
                                    c->new_ready_n + (int32_t)ready_cnt,
                                    sizeof(int32_t)))
        return reject(st, nst, MSIM_E_RANGE);
    if (nplace > 0 && !msim_grow(&c->units, &c->units_cap,
                                 (int32_t)(c->nu + nplace), sizeof(uint32_t)))
        return reject(st, nst, MSIM_E_RANGE);
    base = (size_t)c->nu;
    if (nplace > 0) memcpy(c->units + base, place, nplace * sizeof(uint32_t));
    for (i = 0; i < nrows; i++) {
        const uint64_t *row = rows + i * row_stride;
        int32_t slot = c->free[--c->free_n];
        msim_task *t = &c->task[slot];
        int64_t nlink = (int64_t)row[9];
        int32_t block = t->link_block, block_len = t->link_block_len;
        if (block < 0 || block_len < (int32_t)nlink) {
            block = c->nl;
            block_len = (int32_t)nlink;
            c->nl += (int32_t)nlink;
        }
        memset(t, 0, sizeof *t);
        t->seq = row[0];
        t->flags = (int32_t)row[1];
        t->prio = (int64_t)row[2];
        t->cohort = row[3];
        t->waiting = (int64_t)row[4];
        t->first_service = (t->flags & MSIM_F_FIRST_SERVICE) ? msim_from_bits(row[5]) : NAN;
        t->start = msim_from_bits(row[6]);
        t->latency = msim_from_bits(row[7]);
        t->release = msim_from_bits(row[8]);
        t->nlink = nlink;
        t->ext_waiters = (int32_t)row[11];
        t->state = 0;
        t->act_slot = -1;
        t->link_block = block;
        t->link_block_len = block_len;
        t->lstart = block;
        t->ready = 0;
        t->compl = 0;
        t->first_succ = -1;
        c->idx[i] = slot;
        out_slots[i] = slot;
        if (t->waiting == 0) c->new_ready[c->new_ready_n++] = slot;
        c->live_n++;
    }
    for (i = 0; i < nrows; i++) {
        const uint64_t *row = rows + i * row_stride;
        int32_t slot = c->idx[i];
        msim_task *t = &c->task[slot];
        int64_t k, lstart = (int64_t)row[10];
        for (k = 0; k < t->nlink; k++) {
            const uint64_t *lrow = links + (size_t)(lstart + k) * link_stride;
            msim_link *l = &c->link[t->lstart + k];
            memset(l, 0, sizeof *l);
            l->task = slot;
            l->res = (int32_t)(int64_t)lrow[1];
            l->rem = msim_from_bits(lrow[2]);
            l->cap = msim_from_bits(lrow[3]);
            l->pstart = (int32_t)(base + (size_t)lrow[4]);
            l->plen = (int32_t)(lrow[5] & 0xFFFFFFFFULL);
            l->mode = -1;
            l->widened = (uint8_t)(lrow[5] >> 32);
        }
    }
    c->nu = (int32_t)(base + nplace);
    for (i = 0; i < ndeps; i++) {
        int32_t succ = c->idx[dep_task[i]];
        int32_t ei = msim_edge_alloc(c);
        c->sidx[ei] = succ;
        c->sseq[ei] = c->task[succ].seq;
        c->snext[ei] = c->task[dep_pred[i]].first_succ;
        c->task[dep_pred[i]].first_succ = ei;
    }
    return 0;
}

#endif /* MSIM_ENGINE_ACCEL_SUBMIT_H */
