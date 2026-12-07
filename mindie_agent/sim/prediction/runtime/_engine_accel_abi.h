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

/* Exported ABI surface of the client-compiled C11 arena kernel (engine-arena/2).
 *
 * [Role] Context lifecycle, incremental submission, epoch execution and the
 *   bounded counter/export accessors for one Engine.
 * [Invariants] Every writable span and every table length is validated before
 *   the first mutation; a full buffer is reported, never truncated; 64-bit
 *   sequences are preserved end to end.  All state is reachable only through
 *   the caller's ``msim_ctx``.
 * [Timeouts & Locks] No threads, locks, sleeps or I/O; every loop is bounded by
 *   a table, a structural guard or the caller's step budget.
 * [Side-Effect Policy] Writes only the context and the caller-provided output
 *   buffers.
 */
#ifndef MSIM_ENGINE_ACCEL_ABI_H
#define MSIM_ENGINE_ACCEL_ABI_H

/* -- ABI ----------------------------------------------------------------- */
MSIM_EXPORT uint32_t msim_abi_version(void) { return (uint32_t)MSIM_ABI_VERSION; }

MSIM_EXPORT int32_t msim_abi_probe(uint64_t *out, size_t nout)
{
    static const double one = 1.0;
    int64_t negative = -1;
    if (out == NULL || nout < 16) return -1;
    out[0] = (uint64_t)MSIM_ABI_VERSION;
    out[1] = (uint64_t)sizeof(double);
    out[2] = (uint64_t)sizeof(int32_t);
    out[3] = (uint64_t)sizeof(uint64_t);
    out[4] = (uint64_t)sizeof(void *);
    out[5] = (uint64_t)MSIM_HDR_CELLS;
    out[6] = (uint64_t)MSIM_TASK_STRIDE;
    out[7] = (uint64_t)MSIM_LINK_STRIDE;
    out[8] = (uint64_t)MSIM_COMP_STRIDE;
    out[9] = (uint64_t)MSIM_SVC_STRIDE;
    out[10] = msim_to_bits(msim_ulp(1.0));
    out[11] = msim_to_bits(0x1p-1074);
    out[12] = msim_to_bits(nextafter(one, 2.0) - one);
    out[13] = msim_to_bits(one / 3.0);
    out[14] = (uint64_t)(negative == -1 ? 1 : 0);
    out[15] = (uint64_t)MSIM_MAX_R;
    return 0;
}

/* Values whose unfused product rounds to 1.0 but whose FMA is nonzero. */
#ifndef msim_abi_version
MSIM_EXPORT int32_t msim_fp_probe(uint64_t *out, size_t n)
{
    volatile double a = 0x1.0000002p0, b = 0x1.ffffffcp-1, c = -1.0;
    if (out == NULL || n < 2) return MSIM_E_RANGE;
    out[0] = msim_to_bits(a * b + c);
    out[1] = FLT_EVAL_METHOD;
    return 0;
}
#endif

MSIM_EXPORT void *msim_ctx_create(void)
{
    msim_ctx *c = (msim_ctx *)calloc(1, sizeof(msim_ctx));
    if (c == NULL) return NULL;
    msim_ctx_zero(c);
    if (!msim_ctx_scratch(c)) { msim_ctx_release(c); return NULL; }
    if (msim_ctx_reset(c) != 0) { msim_ctx_release(c); return NULL; }
    return c;
}

MSIM_EXPORT void msim_ctx_free(void *ctx)
{
    msim_ctx *c = (msim_ctx *)ctx;
    if (!ctx_ok(c)) return;
    c->alive = 0;
    msim_ctx_release(c);
}

MSIM_EXPORT int32_t msim_ctx_reset(void *ctx)
{
    msim_ctx *c = (msim_ctx *)ctx;
    int32_t i;
    if (!ctx_ok(c)) return -1;
    c->interval_open = false;
    c->nl = 0; c->nu = 0; c->live_n = 0; c->free_n = 0; c->sn = 0; c->sfree_n = 0;
    c->heap_n = 0; c->rheap_n = 0; c->cheap_n = 0; c->act_n = 0;
    c->new_ready_n = 0;
    c->resume_compl = 0;
    c->pending_hold = 0;
    c->obs_count = c->obs_overflow = c->obs_emitted = 0;
    c->obs_pending_count = c->obs_cursor = 0;
    c->pt_nprogs = 0; c->pt_nterms = 0; c->pt_ndels = 0; c->pt_nctrs = 0;
    for (i = 0; i < c->task_cap; i++) {
        c->task[i].state = 2;
        c->task[i].link_block = -1;
        c->task[i].link_block_len = 0;
        c->task[i].act_slot = -1;
        c->free[i] = i;
    }
    c->free_n = c->task_cap;
    msim_reset_epochs(c);
    for (i = 0; i < c->nres; i++) { c->busy[i] = 0.0; c->serv[i] = 0.0; }
    return 0;
}

MSIM_EXPORT int32_t msim_ctx_config(void *ctx, const double *rates, const int32_t *units,
                        const int32_t *policy, size_t nres, int32_t *st, size_t nst)
{
    msim_ctx *c = (msim_ctx *)ctx;
    size_t i;
    if (st != NULL && nst >= 2) { st[0] = 0; st[1] = 0; }
    if (!ctx_ok(c)) return reject(st, nst, MSIM_E_STATE);
    if (nres < 1 || nres > (size_t)MSIM_MAX_RES) return reject(st, nst, MSIM_E_RANGE);
    if (rates == NULL || units == NULL || policy == NULL) return reject(st, nst, MSIM_E_RANGE);
    for (i = 0; i < nres; i++) {
        if (!isfinite(rates[i]) || rates[i] <= 0.0) return reject(st, nst, MSIM_E_VALUE);
        if (policy[i] != 0 && policy[i] != 1) return reject(st, nst, MSIM_E_VALUE);
        if (units[i] < 1 || units[i] > MSIM_MAX_U) return reject(st, nst, MSIM_E_VALUE);
    }
    if (!msim_res_reserve(c, (int32_t)nres))
        return reject(st, nst, MSIM_E_RANGE);
    c->interval_open = false;
    msim_reset_epochs(c);
    for (i = 0; i < nres; i++) {
        c->res[i].rate = rates[i];
        c->res[i].units = units[i];
        c->res[i].policy = policy[i];
        c->res[i].mode = -1;
        c->busy[i] = 0.0;
        c->serv[i] = 0.0;
    }
    c->nres = (int32_t)nres;
    return 0;
}

MSIM_EXPORT int32_t msim_ctx_seed(void *ctx, const double *busy, const double *serv, size_t nres)
{
    msim_ctx *c = (msim_ctx *)ctx;
    size_t i;
    if (!ctx_ok(c) || nres != (size_t)c->nres) return -1;
    if (busy == NULL || serv == NULL) return -1;
    for (i = 0; i < nres; i++) {
        if (!isfinite(busy[i]) || !isfinite(serv[i])) return -1;
        c->busy[i] = busy[i];
        c->serv[i] = serv[i];
    }
    return 0;
}

MSIM_EXPORT int32_t msim_ctx_counters(void *ctx, double *busy, double *serv, size_t nres)
{
    msim_ctx *c = (msim_ctx *)ctx;
    size_t i;
    if (!ctx_ok(c) || nres != (size_t)c->nres) return -1;
    if (busy == NULL || serv == NULL) return -1;
    for (i = 0; i < nres; i++) { busy[i] = c->busy[i]; serv[i] = c->serv[i]; }
    return 0;
}

/* Admit a task the Python reference started (allocation admission owner). */
MSIM_EXPORT int32_t msim_ctx_activate(void *ctx, const int32_t *slots, size_t n, double now,
                          int32_t *st, size_t nst)
{
    msim_ctx *c = (msim_ctx *)ctx;
    size_t i;
    if (st != NULL && nst >= 2) { st[0] = 0; st[1] = 0; }
    if (!ctx_ok(c)) return reject(st, nst, MSIM_E_STATE);
    if (!isfinite(now)) return reject(st, nst, MSIM_E_VALUE);
    if (n > 0 && slots == NULL) return reject(st, nst, MSIM_E_RANGE);
    if (!msim_fits((size_t)c->act_n, n, INT32_MAX)
        || !msim_grow(&c->act, &c->act_cap, c->act_n + (int32_t)n, sizeof(int32_t)))
        return reject(st, nst, MSIM_E_RANGE);
    for (i = 0; i < n; i++) {
        msim_task *t;
        if (!slot_ok(c, slots[i])) continue;
        t = &c->task[slots[i]];
        if (t->state != 0) continue;
        c->interval_open = false;
        t->state = 1;
        t->start = now;
        if ((t->flags & MSIM_F_FIRST_SERVICE) && t->nlink == 0 && isnan(t->first_service))
            t->first_service = now;
        t->act_slot = c->act_n;
        c->act[c->act_n++] = slots[i];
    }
    return 0;
}

/* Post-submission edge registration: the flush assigns slots first, then wires
 * every mirrored predecessor -> successor pair in one bounded call.
 *
 * Strict two-phase commit:  Phase 1 validates every tuple,
 * pointer, capacity and sequence with zero graph mutation; phase 2 commits the
 * whole batch only after phase 1 accepted it.  A rejected suffix therefore
 * leaves the context byte-equivalent to one that never saw the batch. */
MSIM_EXPORT int32_t msim_ctx_link(void *ctx, const int32_t *pred, const int32_t *succ,
                      const uint64_t *sseq, size_t n, int32_t *st, size_t nst)
{
    msim_ctx *c = (msim_ctx *)ctx;
    size_t i;
    if (st != NULL && nst >= 2) { st[0] = 0; st[1] = 0; }
    if (!ctx_ok(c)) return reject(st, nst, MSIM_E_STATE);
    if (n == 0) return 0;
    if (pred == NULL || succ == NULL || sseq == NULL)
        return reject(st, nst, MSIM_E_RANGE);
    if (n > (size_t)INT32_MAX) return reject(st, nst, MSIM_E_RANGE);
    {
        size_t live_edges = (c->sn > c->sfree_n) ? (size_t)(c->sn - c->sfree_n) : 0;
        if (!msim_fits(live_edges, n, (size_t)MSIM_MAX_OWN))
            return reject(st, nst, MSIM_E_RANGE);
    }
    /* Phase 1: read-only preflight of the entire batch. */
    for (i = 0; i < n; i++) {
        if (!slot_ok(c, pred[i]) || !slot_ok(c, succ[i]))
            return reject(st, nst, MSIM_E_RANGE);
        if (pred[i] == succ[i]) return reject(st, nst, MSIM_E_RANGE);
        if (c->task[succ[i]].seq != sseq[i])
            return reject(st, nst, MSIM_E_RANGE);
    }
    /* Phase 2: commit.  Capacity growth is scratch-only; no graph cell is
     * written until every realloc below has succeeded. */
    if (!msim_edge_reserve(c, n))
        return reject(st, nst, MSIM_E_RANGE);
    for (i = 0; i < n; i++) {
        int32_t ei = msim_edge_alloc(c);
        c->sidx[ei] = succ[i];
        c->sseq[ei] = sseq[i];
        c->snext[ei] = c->task[pred[i]].first_succ;
        c->task[pred[i]].first_succ = ei;
    }
    return 0;
}

MSIM_EXPORT int32_t msim_ctx_deliver(void *ctx, const int32_t *slots, size_t n, int32_t *st, size_t nst)
{
    msim_ctx *c = (msim_ctx *)ctx;
    size_t i;
    if (st != NULL && nst >= 2) { st[0] = 0; st[1] = 0; }
    if (!ctx_ok(c)) return reject(st, nst, MSIM_E_STATE);
    if (n > 0 && slots == NULL) return reject(st, nst, MSIM_E_RANGE);
    for (i = 0; i < n; i++) {
        msim_task *t;
        if (!slot_ok(c, slots[i])) continue;
        t = &c->task[slots[i]];
        if (t->state != 0) continue;
        if (t->waiting > 0) t->waiting--;
        if (t->waiting == 0 && !t->ready) {
            t->ready = 1;
            if (!heap_push(c, HEAP_READY, slots[i]))
                return reject(st, nst, MSIM_E_RANGE);
        }
    }
    return 0;
}

MSIM_EXPORT int32_t msim_ctx_drop(void *ctx, const int32_t *slots, size_t n, int32_t *st, size_t nst)
{
    msim_ctx *c = (msim_ctx *)ctx;
    size_t i;
    if (st != NULL && nst >= 2) { st[0] = 0; st[1] = 0; }
    if (!ctx_ok(c)) return reject(st, nst, MSIM_E_STATE);
    if (n > 0 && slots == NULL) return reject(st, nst, MSIM_E_RANGE);
    for (i = 0; i < n; i++) {
        msim_task *t;
        int32_t slot = slots[i];
        if (!slot_ok(c, slot)) continue;
        t = &c->task[slot];
        remove_active(c, t);
        {
            int32_t ek = t->first_succ;
            while (ek >= 0) {
                int32_t nxt = c->snext[ek];
                if (!msim_edge_push_free(c, ek))
                    return reject(st, nst, MSIM_E_RANGE);
                ek = nxt;
            }
            t->first_succ = -1;
        }
        t->state = 2;
        t->ready = 0;
        t->compl = 0;
        if (c->live_n > 0) c->live_n--;
        if (!msim_grow(&c->free, &c->free_cap, c->free_n + 1, sizeof(int32_t)))
            return reject(st, nst, MSIM_E_RANGE);
        c->free[c->free_n++] = slot;
    }
    return 0;
}

MSIM_EXPORT int32_t msim_ctx_mark_external(void *ctx, const int32_t *slots, size_t n,
                               int32_t *st, size_t nst)
{
    msim_ctx *c = (msim_ctx *)ctx;
    size_t i;
    if (st != NULL && nst >= 2) { st[0] = 0; st[1] = 0; }
    if (!ctx_ok(c)) return reject(st, nst, MSIM_E_STATE);
    if (n > 0 && slots == NULL) return reject(st, nst, MSIM_E_RANGE);
    for (i = 0; i < n; i++)
        if (slot_ok(c, slots[i])) c->task[slots[i]].ext_waiters = 1;
    return 0;
}

#ifndef msim_abi_version
MSIM_EXPORT int32_t msim_ctx_mark_callback(void *ctx, const int32_t *slots, size_t n,
                               int32_t *st, size_t nst)
{
    msim_ctx *c = (msim_ctx *)ctx;
    size_t i;
    if (st != NULL && nst >= 2) { st[0] = 0; st[1] = 0; }
    if (!ctx_ok(c)) return reject(st, nst, MSIM_E_STATE);
    if (n > 0 && slots == NULL) return reject(st, nst, MSIM_E_RANGE);
    for (i = 0; i < n; i++)
        if (slot_ok(c, slots[i])) c->task[slots[i]].flags |= MSIM_F_CALLBACK;
    return 0;
}
#endif

MSIM_EXPORT int32_t msim_ctx_export(void *ctx, int32_t slot, double *out, size_t nout)
{
    msim_ctx *c = (msim_ctx *)ctx;
    int32_t k;
    if (!ctx_ok(c) || !slot_ok(c, slot) || out == NULL) return -1;
    {
        msim_task *t = &c->task[slot];
        if (!msim_fits(0, (size_t)t->nlink * 2, nout)) return -1;
        for (k = 0; k < (int32_t)t->nlink; k++) {
            out[k] = c->link[t->lstart + k].rem;
            out[(size_t)t->nlink + k] = c->link[t->lstart + k].svc;
        }
        return (int32_t)t->nlink;
    }
}

/* A completion publication can still read the retired slot until the next
 * submission. Match its sequence so a recycled slot cannot supply its anchor. */
#ifndef msim_abi_version
MSIM_EXPORT double msim_ctx_first_service(void *ctx, int32_t slot, uint64_t seq)
{
    const msim_ctx *c = (const msim_ctx *)ctx;
    const msim_task *t;
    if (!ctx_ok(c) || slot < 0 || slot >= c->task_cap) return NAN;
    t = &c->task[slot];
    if (t->seq != seq || !(t->flags & MSIM_F_FIRST_SERVICE)) return NAN;
    return t->first_service;
}
#endif

static double task_latency_end(const msim_task *t)
{
    double anchor = (t->flags & MSIM_F_FIRST_SERVICE) ? t->first_service : t->start;
    return anchor + t->latency;
}

static bool task_completable(const msim_ctx *c, const msim_task *t, double now)
{
    int32_t k;
    if (t->state != 1) return false;
    for (k = 0; k < (int32_t)t->nlink; k++)
        if (c->link[t->lstart + k].rem != 0.0) return false;
    return task_latency_end(t) <= now;
}

static bool emit_completion(msim_ctx *c, int32_t idx, double now,
                            uint64_t *comp, size_t comp_cap,
                            double *svc, size_t svc_cap,
                            int32_t *ncomp_out, int32_t *nsvc_out)
{
    msim_task *t = &c->task[idx];
    size_t need = (size_t)t->nlink, k;
    if (!msim_fits((size_t)(*ncomp_out), (size_t)1, comp_cap)) return false;
    if (!msim_fits((size_t)(*nsvc_out), need, svc_cap)) return false;
    comp[(size_t)(*ncomp_out) * MSIM_COMP_STRIDE + 0] = (uint64_t)t->seq;
    comp[(size_t)(*ncomp_out) * MSIM_COMP_STRIDE + 1] = msim_to_bits(now);
    comp[(size_t)(*ncomp_out) * MSIM_COMP_STRIDE + 2] = (uint64_t)(*nsvc_out);
    for (k = 0; k < need; k++) {
        msim_link *l = &c->link[t->lstart + k];
        svc[((size_t)(*nsvc_out) + k) * MSIM_SVC_STRIDE + 0] = (double)l->res;
        svc[((size_t)(*nsvc_out) + k) * MSIM_SVC_STRIDE + 1] = l->svc;
        svc[((size_t)(*nsvc_out) + k) * MSIM_SVC_STRIDE + 2] = l->rem;
    }
    (*ncomp_out)++;
    (*nsvc_out) += (int32_t)need;
    return true;
}

static void remove_active(msim_ctx *c, msim_task *t)
{
    int32_t slot = t->act_slot, last;
    if (slot < 0) return;
    c->interval_open = false;
    last = c->act_n - 1;
    if (slot != last) {
        int32_t moved = c->act[last];
        c->act[slot] = moved;
        c->task[moved].act_slot = slot;
    }
    c->act_n = last;
    t->act_slot = -1;
}

/* One Engine.advance epoch: settle the mirrored frontier, then integrate.
 *
 * Status word (``st[0]``): 0 on success; ``MSIM_ST_FAILED`` on every
 * failure; additionally ``MSIM_ST_PREFIX`` exactly when this failing call
 * published ``io[0]``, ``st[2..7]`` (counts, records, fault resource) and
 * ``hdr[15]`` as one coherent accepted prefix.  A call with no accepted clock
 * advance, start, completion or step never sets ``MSIM_ST_PREFIX``.
 *
 * Step budget: ``hdr[2]`` counts positive-dt integration steps only.  The
 * whole zero-time settlement at the current instant (admissions, completed
 * tasks and their completions/service records) is always finished before the
 * boundary is decided.  ``MSIM_B_OUTPUT`` reports an output wire buffer that
 * filled mid-settlement; ``MSIM_B_BUDGET`` is reserved for a fully settled
 * instant whose next interval would exceed the caller's step budget.  A call
 * with ``hdr[2] == 0`` therefore drains every same-instant record without
 * integrating and never advances the clock. */
MSIM_EXPORT int32_t msim_ctx_run(void *ctx, uint64_t *hdr, size_t nhdr, int32_t *st, size_t nst,
                     double *io, size_t nio, uint64_t *comp, size_t ncomp,
                     double *svc, size_t nsvc, uint64_t *started, size_t nstarted)
{
    msim_ctx *c = (msim_ctx *)ctx;
    int32_t steps = 0, ncomp_out = 0, nsvc_out = 0, nstart = 0, boundary = MSIM_B_NONE;
    int32_t i, round, rc = 0, fault_res = 0, accepted, hold = 0;
    double now, horizon, next_rel, initial_now;
    int64_t budget;
    size_t comp_cap, svc_cap, start_cap;

    /* Clear every caller-visible status cell before validation
     * check, so a rejected call can never expose stale buffers as a prefix. */
    if (st != NULL) {
        for (i = 0; i < (int32_t)nst && i < (int32_t)MSIM_ST_CELLS; i++) st[i] = 0;
    }
    if (st == NULL || nst < (size_t)MSIM_ST_CELLS || hdr == NULL
            || nhdr < (size_t)MSIM_HDR_CELLS) return -1;
    if (!ctx_ok(c)) return reject(st, nst, MSIM_E_STATE);
    if (hdr[0] != (uint64_t)MSIM_ABI_VERSION) return reject(st, nst, MSIM_E_ABI);
    if (hdr[1] != 0) return reject(st, nst, MSIM_E_VALUE);
    if (io == NULL || nio < (size_t)MSIM_IO_CELLS) return reject(st, nst, MSIM_E_RANGE);
    if (comp == NULL || svc == NULL || started == NULL)
        return reject(st, nst, MSIM_E_RANGE);
    /* Validate every writable output span before the first mutation. */
    comp_cap = ncomp / MSIM_COMP_STRIDE;
    svc_cap = nsvc / MSIM_SVC_STRIDE;
    start_cap = nstarted / 2;
    if (comp_cap < 1 || svc_cap < 1 || start_cap < 1)
        return reject(st, nst, MSIM_E_FULL);
    /* Carry forward any admission hold latched before an output-buffer split;
     * still in force on this continuation call.  ``pending_hold`` is cleared
     * only once the interrupted completion snapshot has fully drained below. */
    hold = c->pending_hold;
    now = io[0]; horizon = io[1]; next_rel = io[3];
    initial_now = now;
    if (c->interval_last != now) c->interval_open = false;
    budget = (int64_t)hdr[2];
    if (!isfinite(now) || isnan(horizon) || isnan(next_rel))
        return reject(st, nst, MSIM_E_VALUE);
    if (next_rel < now) next_rel = now;
    if (budget < 0) budget = 0;
    if (budget > 1000000) budget = 1000000;
    if (!msim_flush_obs_pending(c)) { boundary = MSIM_B_OUTPUT; goto done; }
    for (i = 0; i < c->new_ready_n; i++) {
        int32_t slot = c->new_ready[i];
        msim_task *t = &c->task[slot];
        if (t->state != 0 || t->waiting != 0 || t->ready) continue;
        t->ready = 1;
        if (t->release <= now) {
            if (!heap_push(c, HEAP_READY, slot)) { rc = MSIM_E_RANGE; goto fail; }
        } else {
            if (!heap_push(c, HEAP_RELEASE, slot)) { rc = MSIM_E_RANGE; goto fail; }
        }
    }
    c->new_ready_n = 0;
    for (;;) {
        for (round = 0; round < 100000; round++) {
            int32_t idx;
            /* Output buffer filled mid-snapshot: resume draining that exact
             * snapshot.  Resume that exact batch before release/ready scanning
             * can admit a zero-work successor and merge it into HEAP_COMPL
             * ahead of an unpublished predecessor. */
            if (c->resume_compl) {
                c->resume_compl = 0;
                goto drain_compl_snapshot;
            }
            while ((idx = heap_pop(c, HEAP_RELEASE)) >= 0) {
                msim_task *t = &c->task[idx];
                if (t->state != 0) { t->ready = 0; continue; }
                if (t->waiting != 0) { t->ready = 0; continue; }
                if (t->release > now) { heap_push(c, HEAP_RELEASE, idx); break; }
                t->ready = 1;
                if (!heap_push(c, HEAP_READY, idx)) { rc = MSIM_E_RANGE; goto fail; }
            }
            while ((idx = heap_pop(c, HEAP_READY)) >= 0) {
                msim_task *t = &c->task[idx];
                if (t->state != 0) { t->ready = 0; continue; }
                if (t->waiting != 0) { t->ready = 0; continue; }
                if (t->release > now) {
                    if (!heap_push(c, HEAP_RELEASE, idx))
                        { rc = MSIM_E_RANGE; goto fail; }
                    continue;
                }
                if (!msim_fits((size_t)nstart, (size_t)1, start_cap)) {
                    /* Output-buffer continuation rather than a step-budget stop.
                     * Preserve the pending record: the task is not activated,
                     * so the next call emits its start event exactly once. */
                    if (!heap_push(c, HEAP_READY, idx))
                        { rc = MSIM_E_RANGE; goto fail; }
                    boundary = MSIM_B_OUTPUT;
                    goto done;
                }
                if (!msim_grow(&c->act, &c->act_cap, c->act_n + 1, sizeof(int32_t))) {
                    if (!heap_push(c, HEAP_READY, idx))
                        { rc = MSIM_E_RANGE; goto fail; }
                    { rc = MSIM_E_RANGE; goto fail; }
                }
                c->interval_open = false;
                t->state = 1;
                t->start = now;
                if ((t->flags & MSIM_F_FIRST_SERVICE) && t->nlink == 0)
                    t->first_service = now;
                t->act_slot = c->act_n;
                c->act[c->act_n++] = idx;
                started[(size_t)nstart * 2 + 0] = t->seq;
                started[(size_t)nstart * 2 + 1] = msim_to_bits(now);
                nstart++;
            }
            for (i = 0; i < c->act_n; i++) {
                int32_t ai = c->act[i];
                msim_task *t = &c->task[ai];
                if (t->compl || !task_completable(c, t, now)) continue;
                t->compl = 1;
                if (!heap_push(c, HEAP_COMPL, ai)) { rc = MSIM_E_RANGE; goto fail; }
            }
            if (c->cheap_n == 0) break;
drain_compl_snapshot:
            while (c->cheap_n > 0) {
                int32_t ci = heap_pop(c, HEAP_COMPL);
                msim_task *t = &c->task[ci];
                int32_t k, emit;
                if (t->compl == 0) continue;
                t->compl = 0;
                if (t->state != 1 || !task_completable(c, t, now)) continue;
                if (!emit_completion(c, ci, now, comp, comp_cap, svc, svc_cap,
                                     &ncomp_out, &nsvc_out)) {
                    /* Completion or per-link service buffer full.
                     * The completion was not published; re-mark and restore its
                     * heap cell so a budget-0 drain emits the rest of this
                     * snapshot in sequence order before any awakened successor
                     * can start. */
                    t->compl = 1;
                    if (!heap_push(c, HEAP_COMPL, ci)) { rc = MSIM_E_RANGE; goto fail; }
                    c->resume_compl = 1;
                    /* Keep the admission hold latched across the wire split while
                     * admission prohibition must survive the wire split.  The
                     * continuation call starts with ``hold`` already set. */
                    c->pending_hold = hold;
                    boundary = MSIM_B_OUTPUT;
                    goto done;
                }
                emit = (t->flags & (MSIM_F_CALLBACK | MSIM_F_STOP)) != 0
                       || t->ext_waiters != 0;
                /* A callback-capable completion halts further admission at this
                 * instant.  The awakened successors stay ready in the C heaps
                 * but are not started until Python has published this
                 * completion and released its ``_Task`` reference, so a
                 * finalizer/callback observes exactly the reference order. */
                if ((t->flags & MSIM_F_CALLBACK) != 0) hold = 1;
                remove_active(c, t);
                t->state = 2;
                if (!msim_grow(&c->free, &c->free_cap, c->free_n + 1,
                               sizeof(int32_t)))
                    { rc = MSIM_E_RANGE; goto fail; }
                c->free[c->free_n++] = ci;
                if (c->live_n > 0) c->live_n--;
                for (k = 0; k < (int32_t)t->nlink; k++) {
                    msim_link *l = &c->link[t->lstart + k];
                    l->rate = 0.0;
                    l->rem = 0.0;
                }
                for (k = t->first_succ; k >= 0; ) {
                    int32_t nxt_k = c->snext[k];
                    int32_t succ = c->sidx[k];
                    uint64_t expected_seq = c->sseq[k];
                    if (!msim_edge_push_free(c, k)) { rc = MSIM_E_RANGE; goto fail; }
                    k = nxt_k;
                    {
                        msim_task *s2 = &c->task[succ];
                        if (s2->state != 0 || s2->seq != expected_seq) continue;
                        if (s2->waiting > 0) s2->waiting--;
                        if (s2->waiting == 0 && !s2->ready) {
                            s2->ready = 1;
                            if (!heap_push(c, HEAP_READY, succ))
                                { rc = MSIM_E_RANGE; goto fail; }
                        }
                    }
                }
                t->first_succ = -1;
                if (emit)
                    boundary = (t->flags & MSIM_F_STOP) ? MSIM_B_STOP
                                                        : MSIM_B_CALLBACK;
            }
            /* Hand back before the next admission round when this
             * instant published a callback-capable completion.  Python
             * publishes the whole completion snapshot and drops those task
             * references first, then performs same-instant ready admission.
             * A non-callback boundary settles the full instant: every
             * start/completion woken at ``now`` is published in this call. */
            if (hold) break;
        }
        /* The interrupted completion snapshot has now fully drained.
         * The next call may admit the rows awakened by it; this call still
         * replies with the hold set so Python publishes every record first. */
        if (hold) {
            c->pending_hold = 0;
            if (boundary == MSIM_B_NONE) boundary = MSIM_B_CALLBACK;
            break;
        }
        if (boundary != MSIM_B_NONE) break;
        /* Inner rounds return early only on output continuations;
         * reaching here means ``now`` is fully settled.  Decide the public
         * boundary first, so a settled horizon/idle state is never reported as
         * a step-budget stop, then reserve ``MSIM_B_BUDGET`` for the case where
         * one more positive-dt interval really is required. */
        if (now >= horizon) { boundary = MSIM_B_HORIZON; break; }
        if (c->act_n == 0) {
            /* Nothing is running yet, but a future release may still promote a
             * task: advance the clock exactly as the reference does.  An empty
             * context is idle immediately; the Python Engine stops at the last
             * completion rather than reporting the caller's horizon. */
            double rel = next_rel;
            int32_t j;
            if (c->live_n == 0) { boundary = MSIM_B_IDLE; break; }
            for (j = 0; j < c->rheap_n; j++) {
                msim_task *t = &c->task[c->rheap[j]];
                if (t->state != 0 || t->waiting != 0) continue;
                if (t->release < rel) rel = t->release;
            }
            /* ``INFINITY > INFINITY`` is false: an exhausted graph must be idle.
             * A release beyond a finite horizon still advances to that horizon. */
            if (!(rel > now) || (!isfinite(rel) && !isfinite(horizon))) {
                boundary = MSIM_B_IDLE; break;
            }
        }
        if (steps >= (int32_t)budget) { boundary = MSIM_B_BUDGET; break; }
        if (!c->interval_open) {
            rc = compute_rates(c);
            if (rc != 0) goto fail;
        }
        {
            bool continuing = c->interval_open, clipped;
            double base = continuing ? c->interval_t0 : now;
            double dt = INFINITY, rel = next_rel, next_time;
            int32_t a, k, n_act_res = 0, bad_li = -1, bad_res = 0;
            for (i = 0; i < c->rheap_n; i++) {
                msim_task *t = &c->task[c->rheap[i]];
                if (t->waiting == 0 && t->state == 0 && t->release < rel) rel = t->release;
            }
            if (rel - base < dt) dt = rel - base;
            for (a = 0; a < c->act_n; a++) {
                msim_task *t = &c->task[c->act[a]];
                if (t->state != 1) continue;
                for (k = 0; k < (int32_t)t->nlink; k++) {
                    msim_link *l = &c->link[t->lstart + k];
                    if (l->rate > 0.0 && l->rem > 0.0) {
                        double b = (continuing ? l->interval_rem : l->rem) / l->rate;
                        if (b < dt) dt = b;
                    }
                }
                if (t->flags & MSIM_F_LATENCY) {
                    double end = task_latency_end(t);
                    if (end > now && end - base < dt) dt = end - base;
                }
            }
            /* Python's representability rule is checked per consumer, never as a
             * per-resource aggregate.  Pick the lowest link index on tie so
             * ``fault_res`` matches the ascending link scan bit-for-bit. */
            for (a = 0; a < c->act_n; a++) {
                msim_task *t = &c->task[c->act[a]];
                if (t->state != 1) continue;
                for (k = 0; k < (int32_t)t->nlink; k++) {
                    int32_t li = (int32_t)t->lstart + k;
                    msim_link *l = &c->link[li];
                    if (l->rem <= 0.0 || l->rate > 0.0) continue;
                    if (l->coupled_comp) {
                        if (l->mode != 1) continue;
                    } else if (c->res[l->res].policy == 1) {
                        continue;
                    }
                    if (bad_li < 0 || li < bad_li) {
                        bad_li = li;
                        bad_res = l->res + 1;
                    }
                }
            }
            if (bad_li >= 0) {
                fault_res = bad_res;
                rc = MSIM_E_ARITH;
                goto fail;
            }
            clipped = horizon - base < dt;
            if (clipped) dt = horizon - base;
            if (!isfinite(dt)) { rc = MSIM_E_STALL; goto fail; }
            next_time = clipped ? horizon : base + dt;
            if (dt > 0.0 && next_time == now) next_time = nextafter(now, INFINITY);
            if (!(next_time > now)) { rc = MSIM_E_STALL; goto fail; }
            if (c->nl > 0 && !msim_grow(&c->link_rnext, &c->link_rnext_cap,
                                        c->nl, sizeof(int32_t))) {
                rc = MSIM_E_RANGE;
                goto fail;
            }
            msim_next_epoch(&c->seen_epoch, c->res_seen_ep, c->nres);
            msim_next_epoch(&c->ord_epoch, c->res_ord_ep, c->nres);
            for (a = 0; a < c->act_n; a++) {
                msim_task *t = &c->task[c->act[a]];
                if (t->state != 1) continue;
                for (k = 0; k < (int32_t)t->nlink; k++) {
                    int32_t li = (int32_t)t->lstart + k;
                    msim_link *l = &c->link[li];
                    int32_t r;
                    if (!is_consumer(c, l)) continue;
                    r = l->res;
                    if (c->res_seen_ep[r] != c->seen_epoch) {
                        c->res_seen_ep[r] = c->seen_epoch;
                        if (continuing) {
                            c->busy[r] = c->res[r].interval_busy;
                            c->serv[r] = c->res[r].interval_serv;
                        } else if (clipped) {
                            c->res[r].interval_busy = c->busy[r];
                            c->res[r].interval_serv = c->serv[r];
                        }
                        c->busy[r] += dt;
                        c->act_res[n_act_res++] = r;
                    }
                    c->link_rnext[li] = -1;
                    if (c->res_ord_ep[r] != c->ord_epoch) {
                        c->res_ord_ep[r] = c->ord_epoch;
                        c->res_lhead[r] = li;
                        c->res_ltail[r] = li;
                    } else {
                        c->link_rnext[c->res_ltail[r]] = li;
                        c->res_ltail[r] = li;
                    }
                }
            }
            msim_heapsort_i32(c->act_res, n_act_res);
            for (i = 0; i < n_act_res; i++) {
                int32_t r = c->act_res[i], n = 0, k2;
                rc = build_order(c, r, &n);
                if (rc != 0) goto fail;
                for (k2 = 0; k2 < n; k2++) {
                    msim_link *l = &c->link[c->idx[k2]];
                    double remaining, scaled, used, residual, svc_before = l->svc;
                    if (l->rate <= 0.0 || l->rem <= 0.0) continue;
                    if (clipped && !continuing) {
                        l->interval_rem = l->rem;
                        l->interval_svc = l->svc;
                    }
                    remaining = continuing ? l->interval_rem : l->rem;
                    scaled = dt * l->rate;
                    if (scaled >= remaining) { used = remaining; residual = 0.0; }
                    else {
                        residual = remaining - scaled;
                        if (!clipped && residual <= 4.0 * msim_ulp(remaining)) {
                            used = remaining; residual = 0.0;
                        } else used = scaled;
                    }
                    if (used > 0.0) {
                        msim_task *t = &c->task[l->task];
                        if ((t->flags & MSIM_F_FIRST_SERVICE) && isnan(t->first_service))
                            t->first_service = now;
                    }
                    l->svc = (continuing ? l->interval_svc : svc_before) + used;
                    c->serv[l->res] += used;
                    l->rem = residual;
                    if (c->obs_buf != NULL && dt > 0.0)
                        msim_emit_link_service(c, l, now, next_time, continuing ? l->svc - svc_before : used);
                }
            }
            c->interval_open = clipped;
            c->interval_t0 = base;
            c->interval_last = next_time;
            io[2] = continuing ? next_time - now : dt;
            now = next_time;
            steps++;
            if (c->obs_pending_count > 0) {
                boundary = MSIM_B_OUTPUT;
                goto done;
            }
        }
    }
done:
    io[0] = now;
    st[2] = boundary;
    st[3] = steps;
    st[4] = ncomp_out;
    st[5] = nsvc_out;
    st[6] = nstart;
    st[7] = 0;
    /* hdr[3] carries the one-bit "same-instant admission held" reply.  It is
     * set only when a callback-capable completion ended this call before the
     * ready heaps were admitted; Python then publishes the completions and
     * runs a zero-time settlement for the awakened rows. */
    hdr[3] = (uint64_t)hold;
    hdr[15] = (uint64_t)c->live_n;
    return 0;
fail:
    /* Unified publication epilogue for post-validation failures.  The
     * accepted flag is explicit: no clock advance, start, completion or step
     * means no prefix exists, so no stale buffer can be mistaken for one. */
    rc = rc != 0 ? rc : MSIM_E_STATE;
    accepted = steps > 0 || nstart > 0 || ncomp_out > 0 || now != initial_now;
    if (accepted) {
        io[0] = now;
        st[2] = boundary;
        st[3] = steps;
        st[4] = ncomp_out;
        st[5] = nsvc_out;
        st[6] = nstart;
        st[7] = fault_res;
        st[1] = rc;
        hdr[3] = (uint64_t)hold;
        hdr[15] = (uint64_t)c->live_n;
        st[0] = MSIM_ST_FAILED | MSIM_ST_PREFIX;
        return -1;
    }
    /* No prefix exists, but the failing resource is still fault detail. */
    st[7] = fault_res;
    return reject(st, nst, rc);
}

/* -- native static periodic CATLASS wave executor --------------------------- */
typedef struct {
    int32_t n_cores;
    int32_t n_waves;
    int32_t n_wsigs;
    int32_t n_phases;
    int32_t n_stages;
    int32_t n_name_ids;
    int32_t n_counters;
    int32_t slots_depth;
    int32_t max_steps;
    int32_t n_pruns;
    int32_t n_phase_stages;
    int32_t n_plinks;
    int32_t n_pafter;
    int32_t n_pprev;
    int32_t n_pdelivs;
    int32_t n_core_units;
    const int32_t *wave_wsig;
    const int32_t *core_res_off;
    const int32_t *core_res_units;
    const int32_t *wsig_prun_off;
    const int32_t *wsig_prun_len;
    const int32_t *wsig_drain_phase;
    const int32_t *prun_phase;
    const int32_t *prun_count;
    const int32_t *phase_stage_off;
    const int32_t *phase_stage_len;
    const int32_t *phase_stages;
    const int32_t *st_name_id;
    const uint8_t *st_coupled;
    const double *st_latency;
    const int32_t *st_link_off;
    const int32_t *st_link_len;
    const int32_t *st_after_off;
    const int32_t *st_after_len;
    const int32_t *st_prev_off;
    const int32_t *st_prev_len;
    const int32_t *st_deliv_off;
    const int32_t *st_deliv_len;
    const int32_t *lnk_res;
    const double *lnk_work;
    const double *lnk_cap;
    const uint8_t *lnk_placed;
    const int32_t *after_local;
    const int32_t *prev_name_id;
    const int32_t *deliv_ctr;
    const double *deliv_amt;
} msim_wave_plan;
_Static_assert(sizeof(void *) != 8 || sizeof(msim_wave_plan) == 304, "wave plan ABI");

typedef struct {
    uint8_t active;
    int32_t wave_idx;
    int32_t wsig_id;
    int32_t k;
    int32_t cores[MSIM_MAX_U];
    int32_t next_tile;
    int32_t finished_tiles;
    int32_t total_tiles;
    int32_t prun_cur;
    int32_t prun_end;
    int32_t n_last;
    int32_t *pstart;
    int32_t *plen;
    int32_t *tail_slot;
    uint64_t *tail_seq;
    int32_t *last_slot;
    uint64_t *last_seq;
} msim_wave_cohort;

typedef struct {
    msim_ctx *c;
    const msim_wave_plan *plan;
    msim_wave_cohort *cohorts;
    int32_t *slot_proto;
    int32_t *slot_k;
    uint8_t *slot_hook;
    int32_t *slot_coh;
    double *slot_deliv_acc;
    int32_t *deliv_touched;
    uint32_t *slot_deliv_ep;
    uint32_t deliv_ep;
    int32_t max_delivs;
    int32_t *prev_slot;
    uint64_t *prev_seq;
    int32_t *local_slot;
    uint64_t *local_seq;
    int32_t *dep_buf;
    int32_t dep_cap;
    int32_t max_ps;
    int32_t *core_next_wave;
    int32_t *ready_cores;
    int32_t n_ready_cores;
    uint64_t next_seq;
} msim_wave_rt;

static int32_t msim_wave_add_dep(msim_wave_rt *rt, int32_t n_deps, int32_t dep_slot, uint64_t dep_seq)
{
    int32_t j;
    if (dep_slot < 0) return n_deps;
    if (rt->c->task[dep_slot].state == 2 || rt->c->task[dep_slot].seq != dep_seq) return n_deps;
    for (j = 0; j < n_deps; j++) {
        if (rt->dep_buf[j] == dep_slot) return n_deps;
    }
    if (n_deps >= rt->dep_cap) return -1;
    rt->dep_buf[n_deps] = dep_slot;
    return n_deps + 1;
}

static int32_t msim_wave_submit_task(
    msim_wave_rt *rt,
    const msim_wave_cohort *coh,
    int32_t proto_id,
    int32_t n_deps,
    uint8_t hook_kind,
    int32_t coh_idx,
    int32_t *out_slot,
    uint64_t *out_seq
)
{
    msim_ctx *c = rt->c;
    const msim_wave_plan *p = rt->plan;
    int32_t slot, nlink = 0, block, block_len, i;
    msim_task *t;
    uint64_t seq;
    int32_t k = coh != NULL ? coh->k : 1;

    if (c->free_n <= 0) return -1;
    if (proto_id >= 0) nlink = p->st_link_len[proto_id];
    slot = c->free[c->free_n - 1];
    t = &c->task[slot];
    block = t->link_block;
    block_len = t->link_block_len;
    if (nlink > 0 && (block < 0 || block_len < nlink)) {
        int32_t alloc_len = nlink < 4 ? 4 : nlink;
        if (!msim_fits((size_t)c->nl, (size_t)alloc_len, (size_t)MSIM_MAX_L)) return -1;
        if (!msim_grow(&c->link, &c->link_cap, c->nl + alloc_len, sizeof(msim_link)))
            return -1;
        block = c->nl;
        block_len = alloc_len;
        c->nl += alloc_len;
    }
    if (n_deps > 0 && !msim_edge_reserve(c, (size_t)n_deps)) return -1;
    c->free_n--;
    seq = rt->next_seq++;
    memset(t, 0, sizeof *t);
    t->seq = seq;
    t->prio = 0;
    t->cohort = (uint64_t)(k > 0 ? k : 1);
    t->waiting = (int64_t)n_deps;
    t->nlink = (int64_t)nlink;
    t->link_block = block;
    t->link_block_len = block_len;
    t->lstart = nlink > 0 ? block : 0;
    t->start = 0.0;
    t->latency = proto_id >= 0 ? p->st_latency[proto_id] : 0.0;
    t->release = 0.0;
    t->flags = 0;
    if (proto_id >= 0) {
        if (p->st_coupled[proto_id]) t->flags |= MSIM_F_COUPLED;
        if (t->latency > 0.0) t->flags |= MSIM_F_LATENCY;
    }
    t->state = 0;
    t->act_slot = -1;
    t->first_succ = -1;
    c->live_n++;
    if (proto_id >= 0 && nlink > 0) {
        int32_t loff = p->st_link_off[proto_id];
        double kd = (double)k;
        for (i = 0; i < nlink; i++) {
            int32_t li = loff + i;
            int32_t r = p->lnk_res[li];
            double w1 = p->lnk_work[li];
            double cap1 = p->lnk_cap[li];
            uint8_t placed = p->lnk_placed[li];
            msim_link *l = &c->link[t->lstart + i];
            memset(l, 0, sizeof *l);
            l->task = slot;
            l->res = r;
            l->rem = (k > 1) ? (w1 * kd) : w1;
            l->cap = (isinf(cap1) || k <= 1) ? cap1 : (cap1 * kd);
            l->mode = -1;
            if (placed && coh != NULL && coh->plen[r] > 0) {
                l->pstart = coh->pstart[r];
                l->plen = coh->plen[r];
                l->widened = (k > 1) ? 1u : 0u;
            } else {
                l->pstart = 0;
                l->plen = 0;
                l->widened = 0u;
            }
        }
    }
    for (i = 0; i < n_deps; i++) {
        int32_t pred = rt->dep_buf[i];
        int32_t ei = msim_edge_alloc(c);
        c->sidx[ei] = slot;
        c->sseq[ei] = seq;
        c->snext[ei] = c->task[pred].first_succ;
        c->task[pred].first_succ = ei;
    }
    if (n_deps == 0) {
        t->ready = 1;
        if (!heap_push(c, HEAP_READY, slot)) return -1;
    }
    rt->slot_proto[slot] = proto_id;
    rt->slot_k[slot] = k;
    rt->slot_hook[slot] = hook_kind;
    rt->slot_coh[slot] = coh_idx;
    if (rt->slot_deliv_acc != NULL && proto_id >= 0) {
        int32_t dlen = p->st_deliv_len[proto_id];
        if (dlen > 0) {
            double *acc = &rt->slot_deliv_acc[(size_t)slot * (size_t)rt->max_delivs];
            for (i = 0; i < dlen; i++) acc[i] = 0.0;
        }
    }
    if (out_slot != NULL) *out_slot = slot;
    if (out_seq != NULL) *out_seq = seq;
    return 0;
}

static int32_t msim_wave_issue_tile(msim_wave_rt *rt, int32_t coh_idx)
{
    const msim_wave_plan *p = rt->plan;
    msim_wave_cohort *coh = &rt->cohorts[coh_idx];
    int32_t tile, prun_base, prun_len, ph_id, st_off, st_len, i, j;

    if (coh->next_tile >= coh->total_tiles) return 0;
    tile = coh->next_tile++;
    prun_base = p->wsig_prun_off[coh->wsig_id];
    prun_len = p->wsig_prun_len[coh->wsig_id];
    while (coh->prun_cur + 1 < prun_len && tile >= coh->prun_end) {
        coh->prun_cur++;
        coh->prun_end += p->prun_count[prun_base + coh->prun_cur];
    }
    ph_id = p->prun_phase[prun_base + coh->prun_cur];
    st_off = p->phase_stage_off[ph_id];
    st_len = p->phase_stage_len[ph_id];
    memcpy(rt->prev_slot, coh->tail_slot, (size_t)p->n_name_ids * sizeof(int32_t));
    memcpy(rt->prev_seq, coh->tail_seq, (size_t)p->n_name_ids * sizeof(uint64_t));
    for (i = 0; i < st_len; i++) {
        int32_t pid = p->phase_stages[st_off + i];
        int32_t nid = p->st_name_id[pid];
        int32_t n_deps = 0, s_slot = -1;
        uint64_t s_seq = 0;
        int32_t aoff = p->st_after_off[pid], alen = p->st_after_len[pid];
        int32_t poff = p->st_prev_off[pid], plen = p->st_prev_len[pid];
        for (j = 0; j < alen; j++) {
            int32_t loc = p->after_local[aoff + j];
            n_deps = msim_wave_add_dep(rt, n_deps, rt->local_slot[loc], rt->local_seq[loc]);
            if (n_deps < 0) return -1;
        }
        for (j = 0; j < plen; j++) {
            int32_t pn = p->prev_name_id[poff + j];
            n_deps = msim_wave_add_dep(rt, n_deps, rt->prev_slot[pn], rt->prev_seq[pn]);
            if (n_deps < 0) return -1;
        }
        if (rt->prev_slot[nid] >= 0) {
            n_deps = msim_wave_add_dep(rt, n_deps, rt->prev_slot[nid], rt->prev_seq[nid]);
            if (n_deps < 0) return -1;
        }
        if (msim_wave_submit_task(rt, coh, pid, n_deps, 0u, coh_idx, &s_slot, &s_seq) != 0)
            return -1;
        rt->local_slot[i] = s_slot;
        rt->local_seq[i] = s_seq;
        coh->tail_slot[nid] = s_slot;
        coh->tail_seq[nid] = s_seq;
    }
    coh->n_last = st_len;
    for (i = 0; i < st_len; i++) {
        coh->last_slot[i] = rt->local_slot[i];
        coh->last_seq[i] = rt->local_seq[i];
    }
    {
        int32_t n_deps = 0;
        for (i = 0; i < st_len; i++) {
            n_deps = msim_wave_add_dep(rt, n_deps, rt->local_slot[i], rt->local_seq[i]);
            if (n_deps < 0) return -1;
        }
        if (msim_wave_submit_task(rt, coh, -1, n_deps, 1u, coh_idx, NULL, NULL) != 0)
            return -1;
    }
    return 0;
}

static int32_t msim_wave_issue_drain(msim_wave_rt *rt, int32_t coh_idx)
{
    const msim_wave_plan *p = rt->plan;
    msim_wave_cohort *coh = &rt->cohorts[coh_idx];
    int32_t dph = p->wsig_drain_phase[coh->wsig_id];
    int32_t st_off, st_len, i, j;

    if (dph < 0 || p->phase_stage_len[dph] <= 0) {
        coh->active = 0;
        for (i = 0; i < coh->k; i++) {
            int32_t core = coh->cores[i];
            int32_t nw = rt->core_next_wave[core] + 1;
            while (nw < p->n_waves && p->wave_wsig[nw * p->n_cores + core] < 0) nw++;
            rt->core_next_wave[core] = nw;
            if (nw < p->n_waves)
                rt->ready_cores[rt->n_ready_cores++] = core;
        }
        return 0;
    }
    st_off = p->phase_stage_off[dph];
    st_len = p->phase_stage_len[dph];
    for (i = 0; i < st_len; i++) {
        int32_t pid = p->phase_stages[st_off + i];
        int32_t n_deps = 0, s_slot = -1;
        uint64_t s_seq = 0;
        int32_t aoff = p->st_after_off[pid], alen = p->st_after_len[pid];
        int32_t poff = p->st_prev_off[pid], plen = p->st_prev_len[pid];
        for (j = 0; j < alen; j++) {
            int32_t loc = p->after_local[aoff + j];
            n_deps = msim_wave_add_dep(rt, n_deps, rt->local_slot[loc], rt->local_seq[loc]);
            if (n_deps < 0) return -1;
        }
        for (j = 0; j < plen; j++) {
            int32_t pn = p->prev_name_id[poff + j];
            n_deps = msim_wave_add_dep(rt, n_deps, coh->tail_slot[pn], coh->tail_seq[pn]);
            if (n_deps < 0) return -1;
        }
        if (alen == 0 && plen == 0) {
            for (j = 0; j < coh->n_last; j++) {
                n_deps = msim_wave_add_dep(rt, n_deps, coh->last_slot[j], coh->last_seq[j]);
                if (n_deps < 0) return -1;
            }
        }
        if (msim_wave_submit_task(rt, coh, pid, n_deps, 0u, coh_idx, &s_slot, &s_seq) != 0)
            return -1;
        rt->local_slot[i] = s_slot;
        rt->local_seq[i] = s_seq;
    }
    {
        int32_t n_deps = 0;
        for (i = 0; i < st_len; i++) {
            n_deps = msim_wave_add_dep(rt, n_deps, rt->local_slot[i], rt->local_seq[i]);
            if (n_deps < 0) return -1;
        }
        if (msim_wave_submit_task(rt, coh, -1, n_deps, 2u, coh_idx, NULL, NULL) != 0)
            return -1;
    }
    return 0;
}

static int32_t msim_wave_launch_cohort(
    msim_wave_rt *rt, int32_t w_idx, int32_t wsig_id, const int32_t *cores, int32_t k
)
{
    msim_ctx *c = rt->c;
    const msim_wave_plan *p = rt->plan;
    int32_t coh_idx = -1, i, r, ci, init_tiles, prun_base, prun_len, tot = 0;
    msim_wave_cohort *coh;

    for (i = 0; i < p->n_cores; i++) {
        if (!rt->cohorts[i].active) { coh_idx = i; break; }
    }
    if (coh_idx < 0) return -1;
    coh = &rt->cohorts[coh_idx];
    coh->active = 1;
    coh->wave_idx = w_idx;
    coh->wsig_id = wsig_id;
    coh->k = k;
    for (i = 0; i < k; i++) coh->cores[i] = cores[i];
    prun_base = p->wsig_prun_off[wsig_id];
    prun_len = p->wsig_prun_len[wsig_id];
    for (i = 0; i < prun_len; i++) tot += p->prun_count[prun_base + i];
    coh->next_tile = 0;
    coh->finished_tiles = 0;
    coh->total_tiles = tot;
    coh->prun_cur = 0;
    coh->prun_end = prun_len > 0 ? p->prun_count[prun_base] : 0;
    coh->n_last = 0;
    for (i = 0; i < p->n_name_ids; i++) { coh->tail_slot[i] = -1; coh->tail_seq[i] = 0; }
    for (r = 0; r < c->nres; r++) {
        int32_t base_nu = c->nu;
        int32_t cnt = 0;
        msim_ubits seen;
        msim_ubits_clear(&seen);
        for (ci = 0; ci < k; ci++) {
            int32_t core = cores[ci];
            int32_t u0 = p->core_res_off[core * c->nres + r];
            int32_t u1 = p->core_res_off[core * c->nres + r + 1];
            int32_t ui;
            for (ui = u0; ui < u1; ui++) {
                int32_t u = p->core_res_units[ui];
                if (!msim_ubits_test(&seen, u)) {
                    msim_ubits_set(&seen, u);
                    if (!msim_fits((size_t)c->nu, (size_t)1, (size_t)INT32_MAX)) return -1;
                    if (!msim_grow(&c->units, &c->units_cap, c->nu + 1, sizeof(uint32_t)))
                        return -1;
                    c->units[c->nu++] = (uint32_t)u;
                    cnt++;
                }
            }
        }
        if (cnt > MSIM_MAX_U || (k > 1 && cnt > 0 && (cnt % k) != 0)) return -1;
        coh->pstart[r] = base_nu;
        coh->plen[r] = cnt;
    }
    if (tot <= 0) return msim_wave_issue_drain(rt, coh_idx);
    init_tiles = p->slots_depth < tot ? p->slots_depth : tot;
    for (i = 0; i < init_tiles; i++) {
        if (msim_wave_issue_tile(rt, coh_idx) != 0) return -1;
    }
    return 0;
}

static bool msim_wave_cores_collide(
    const msim_ctx *c, const msim_wave_plan *p, const int32_t *cores, int32_t k
)
{
    int32_t r, ci, ui;
    if (k <= 1) return false;
    for (r = 0; r < c->nres; r++) {
        msim_ubits seen;
        msim_ubits_clear(&seen);
        for (ci = 0; ci < k; ci++) {
            int32_t core = cores[ci];
            int32_t u0 = p->core_res_off[core * c->nres + r];
            int32_t u1 = p->core_res_off[core * c->nres + r + 1];
            for (ui = u0; ui < u1; ui++) {
                int32_t u = p->core_res_units[ui];
                if (msim_ubits_test(&seen, u)) return true;
                msim_ubits_set(&seen, u);
            }
        }
    }
    return false;
}

static int32_t msim_wave_spawn_ready(msim_wave_rt *rt)
{
    const msim_wave_plan *p = rt->plan;
    int32_t n = rt->n_ready_cores, i, j;
    int32_t rc_copy[MSIM_MAX_U];
    uint8_t used[MSIM_MAX_U];

    if (n <= 0) return 0;
    if (rt->c->live_n == 0) rt->c->nu = 0;
    for (i = 0; i < n; i++) { rc_copy[i] = rt->ready_cores[i]; used[i] = 0; }
    rt->n_ready_cores = 0;
    msim_heapsort_i32(rc_copy, n);
    for (i = 0; i < n; i++) {
        int32_t c0, w0, ws0, gcnt = 0;
        int32_t grp[MSIM_MAX_U];
        if (used[i]) continue;
        c0 = rc_copy[i];
        w0 = rt->core_next_wave[c0];
        if (w0 >= p->n_waves) continue;
        ws0 = p->wave_wsig[w0 * p->n_cores + c0];
        if (ws0 < 0) continue;
        for (j = i; j < n; j++) {
            int32_t cj = rc_copy[j];
            if (used[j]) continue;
            if (rt->core_next_wave[cj] == w0 && p->wave_wsig[w0 * p->n_cores + cj] == ws0) {
                used[j] = 1;
                grp[gcnt++] = cj;
            }
        }
        if (msim_wave_cores_collide(rt->c, p, grp, gcnt)) {
            for (j = 0; j < gcnt; j++) {
                if (msim_wave_launch_cohort(rt, w0, ws0, &grp[j], 1) != 0) return -1;
            }
        } else {
            if (msim_wave_launch_cohort(rt, w0, ws0, grp, gcnt) != 0) return -1;
        }
    }
    return 0;
}

static void msim_wave_sort_partition_order(msim_ctx *c, int32_t n)
{
    int32_t *order = c->idx, i, j;
    uint64_t gmin[MSIM_MAX_U];
    for (i = 0; i < MSIM_MAX_U; i++) gmin[i] = UINT64_MAX;
    for (i = 0; i < n; i++) {
        const msim_link *pl = &c->link[order[i]];
        int32_t g = pl->mode >= 0 ? pl->mode : 0;
        if (g >= 0 && g < MSIM_MAX_U) {
            uint64_t s = c->task[pl->task].seq;
            if (s < gmin[g]) gmin[g] = s;
        }
    }
    for (i = 1; i < n; i++) {
        int32_t key = order[i];
        const msim_link *pk = &c->link[key];
        int32_t gk = pk->mode >= 0 ? pk->mode : 0;
        uint64_t gsk = (gk >= 0 && gk < MSIM_MAX_U) ? gmin[gk] : UINT64_MAX;
        uint64_t sk = c->task[pk->task].seq;
        j = i - 1;
        while (j >= 0) {
            const msim_link *pj = &c->link[order[j]];
            int32_t gj = pj->mode >= 0 ? pj->mode : 0;
            uint64_t gsj = (gj >= 0 && gj < MSIM_MAX_U) ? gmin[gj] : UINT64_MAX;
            uint64_t sj = c->task[pj->task].seq;
            bool gt;
            if (gsj != gsk) gt = gsj > gsk;
            else if (gj != gk) gt = gj > gk;
            else if (pj->cap != pk->cap) gt = pj->cap > pk->cap;
            else if (sj != sk) gt = sj > sk;
            else gt = order[j] > key;
            if (!gt) break;
            order[j + 1] = order[j];
            j--;
        }
        order[j + 1] = key;
    }
}

static bool msim_wave_plan_valid(const msim_ctx *c, const msim_wave_plan *p)
{
    int32_t i, j;
    if (p == NULL) return false;
    if (p->n_cores < 1 || p->n_cores > MSIM_MAX_U || p->n_waves < 0) return false;
    if (p->n_wsigs < 0 || p->n_phases < 0 || p->n_stages < 0) return false;
    if (p->n_name_ids < 1 || p->n_counters < 0 || p->slots_depth < 1 || p->max_steps < 1) return false;
    if (p->n_pruns < 0 || p->n_phase_stages < 0 || p->n_plinks < 0) return false;
    if (p->n_pafter < 0 || p->n_pprev < 0 || p->n_pdelivs < 0 || p->n_core_units < 0) return false;
    if (p->n_waves > 0 && p->wave_wsig == NULL) return false;
    if ((size_t)p->n_name_ids > SIZE_MAX / sizeof(uint64_t)) return false;
    if (p->core_res_off == NULL || (p->n_core_units > 0 && p->core_res_units == NULL)) return false;
    if (p->n_wsigs > 0 && (!p->wsig_prun_off || !p->wsig_prun_len || !p->wsig_drain_phase)) return false;
    if (p->n_pruns > 0 && (!p->prun_phase || !p->prun_count)) return false;
    if (p->n_phases > 0 && (!p->phase_stage_off || !p->phase_stage_len)) return false;
    if (p->n_phase_stages > 0 && !p->phase_stages) return false;
    if (p->n_stages > 0 && (!p->st_name_id || !p->st_coupled || !p->st_latency
            || !p->st_link_off || !p->st_link_len || !p->st_after_off || !p->st_after_len
            || !p->st_prev_off || !p->st_prev_len || !p->st_deliv_off || !p->st_deliv_len))
        return false;
    if (p->n_plinks > 0 && (!p->lnk_res || !p->lnk_work || !p->lnk_cap || !p->lnk_placed)) return false;
    if (p->n_pafter > 0 && !p->after_local) return false;
    if (p->n_pprev > 0 && !p->prev_name_id) return false;
    if (p->n_pdelivs > 0 && (!p->deliv_ctr || !p->deliv_amt)) return false;
    if ((size_t)p->n_waves > INT32_MAX / (size_t)p->n_cores) return false;
    for (i = 0; i < p->n_cores * c->nres; i++) {
        if (p->core_res_off[i] < 0 || p->core_res_off[i] > p->core_res_off[i + 1]
                || p->core_res_off[i + 1] > p->n_core_units)
            return false;
    }
    for (i = 0; i < p->n_core_units; i++) {
        if (p->core_res_units[i] < 0 || p->core_res_units[i] >= MSIM_MAX_U) return false;
    }
    for (i = 0; i < p->n_waves * p->n_cores; i++) {
        int32_t ws = p->wave_wsig[i];
        if (ws < -1 || ws >= p->n_wsigs) return false;
    }
    for (i = 0; i < p->n_wsigs; i++) {
        size_t tiles = 0;
        if (p->wsig_prun_off[i] < 0 || p->wsig_prun_len[i] < 0
                || !msim_fits((size_t)p->wsig_prun_off[i], (size_t)p->wsig_prun_len[i], (size_t)p->n_pruns))
            return false;
        for (j = 0; j < p->wsig_prun_len[i]; j++) {
            int32_t count = p->prun_count[p->wsig_prun_off[i] + j];
            if (count < 0 || !msim_fits(tiles, (size_t)count, INT32_MAX)) return false;
            tiles += (size_t)count;
        }
        if (p->wsig_drain_phase[i] < -1 || p->wsig_drain_phase[i] >= p->n_phases) return false;
    }
    for (i = 0; i < p->n_pruns; i++) {
        if (p->prun_phase[i] < 0 || p->prun_phase[i] >= p->n_phases || p->prun_count[i] < 0)
            return false;
    }
    for (i = 0; i < p->n_phases; i++) {
        if (p->phase_stage_off[i] < 0 || p->phase_stage_len[i] < 0
                || !msim_fits((size_t)p->phase_stage_off[i], (size_t)p->phase_stage_len[i], (size_t)p->n_phase_stages))
            return false;
        for (j = 0; j < p->phase_stage_len[i]; j++) {
            int32_t sid = p->phase_stages[p->phase_stage_off[i] + j];
            int32_t aoff, alen, ak;
            if (sid < 0 || sid >= p->n_stages) return false;
            aoff = p->st_after_off[sid];
            alen = p->st_after_len[sid];
            if (aoff < 0 || alen < 0 || !msim_fits((size_t)aoff, (size_t)alen, (size_t)p->n_pafter)) return false;
            for (ak = 0; ak < alen; ak++) {
                if (p->after_local[aoff + ak] < 0 || p->after_local[aoff + ak] >= j) return false;
            }
        }
    }
    for (i = 0; i < p->n_stages; i++) {
        if (p->st_name_id[i] < 0 || p->st_name_id[i] >= p->n_name_ids) return false;
        if (!isfinite(p->st_latency[i]) || p->st_latency[i] < 0.0) return false;
        if (p->st_link_off[i] < 0 || p->st_link_len[i] < 0
                || !msim_fits((size_t)p->st_link_off[i], (size_t)p->st_link_len[i], (size_t)p->n_plinks))
            return false;
        if (p->st_prev_off[i] < 0 || p->st_prev_len[i] < 0
                || !msim_fits((size_t)p->st_prev_off[i], (size_t)p->st_prev_len[i], (size_t)p->n_pprev))
            return false;
        if (p->st_deliv_off[i] < 0 || p->st_deliv_len[i] < 0
                || !msim_fits((size_t)p->st_deliv_off[i], (size_t)p->st_deliv_len[i], (size_t)p->n_pdelivs))
            return false;
    }
    for (i = 0; i < p->n_plinks; i++) {
        if (p->lnk_res[i] < 0 || p->lnk_res[i] >= c->nres) return false;
        if (!isfinite(p->lnk_work[i]) || p->lnk_work[i] <= 0.0) return false;
        if (isnan(p->lnk_cap[i]) || p->lnk_cap[i] <= 0.0) return false;
    }
    for (i = 0; i < p->n_pprev; i++) {
        if (p->prev_name_id[i] < 0 || p->prev_name_id[i] >= p->n_name_ids) return false;
    }
    for (i = 0; i < p->n_pdelivs; i++) {
        if (p->deliv_ctr[i] < 0 || p->deliv_ctr[i] >= p->n_counters) return false;
        if (!isfinite(p->deliv_amt[i])) return false;
    }
    return true;
}

MSIM_EXPORT int32_t msim_ctx_run_periodic_waves(
    void *ctx,
    const msim_wave_plan *plan,
    double *io,
    uint64_t *counters,
    double *deliv_totals
)
{
    msim_ctx *c = (msim_ctx *)ctx;
    msim_wave_rt rt;
    int32_t rc = -1, i, round, max_ps = 1, max_deps = 1, n_lat_act = 0;
    double now, horizon, break_t, first_svc = 0.0, last_svc = 0.0;
    uint64_t steps = 0, completed = 0, svc_seen = 0;

    memset(&rt, 0, sizeof rt);
    if (!ctx_ok(c) || c->nres < 1 || c->live_n != 0) return -1;
    if (io == NULL || counters == NULL) return -1;
    if (!msim_wave_plan_valid(c, plan)) return MSIM_E_RANGE;
    if (plan->n_counters > 0 && deliv_totals == NULL) return -1;
    now = io[0];
    horizon = io[1];
    break_t = io[4];
    if (!isfinite(now) || isnan(horizon) || horizon < now || isnan(break_t)) return -1;
    if (plan->n_waves == 0) {
        io[2] = now; io[3] = now;
        counters[1] = 0; counters[2] = 0; counters[3] = 0;
        return 0;
    }
    for (i = 0; i < plan->n_phases; i++) {
        if (plan->phase_stage_len[i] > max_ps) max_ps = plan->phase_stage_len[i];
    }
    {
        size_t tiles = (size_t)plan->slots_depth + 1u;
        size_t per_tile;
        if ((size_t)max_ps > MSIM_MAX_T / (size_t)plan->n_cores) return MSIM_E_RANGE;
        per_tile = (size_t)max_ps * (size_t)plan->n_cores;
        if (tiles > MSIM_MAX_T / per_tile) return MSIM_E_RANGE;
        if (!msim_tasks_reserve(c, (int32_t)(tiles * per_tile))) return MSIM_E_ARITH;
    }
    for (i = 0; i < plan->n_stages; i++) {
        if (plan->st_deliv_len[i] > rt.max_delivs) rt.max_delivs = plan->st_deliv_len[i];
    }
    if (!msim_fits((size_t)max_ps, (size_t)plan->n_name_ids, INT32_MAX - 16u))
        return MSIM_E_RANGE;
    max_deps = max_ps + plan->n_name_ids + 16;
    rt.c = c;
    rt.plan = plan;
    rt.max_ps = max_ps;
    rt.dep_cap = max_deps;
    rt.next_seq = counters[0];
    rt.cohorts = (msim_wave_cohort *)calloc((size_t)plan->n_cores, sizeof(msim_wave_cohort));
    rt.slot_proto = (int32_t *)malloc((size_t)c->task_cap * sizeof(int32_t));
    rt.slot_k = (int32_t *)malloc((size_t)c->task_cap * sizeof(int32_t));
    rt.slot_hook = (uint8_t *)calloc((size_t)c->task_cap, sizeof(uint8_t));
    rt.slot_coh = (int32_t *)calloc((size_t)c->task_cap, sizeof(int32_t));
    if (rt.max_delivs > 0) {
        if ((size_t)rt.max_delivs > SIZE_MAX / sizeof(double) / (size_t)c->task_cap) {
            rc = MSIM_E_RANGE;
            goto cleanup;
        }
        rt.slot_deliv_acc = msim_zalloc((size_t)c->task_cap * (size_t)rt.max_delivs, sizeof(double));
        rt.deliv_touched = (int32_t *)malloc((size_t)c->task_cap * sizeof(int32_t));
        rt.slot_deliv_ep = (uint32_t *)calloc((size_t)c->task_cap, sizeof(uint32_t));
        if (!rt.slot_deliv_acc || !rt.deliv_touched || !rt.slot_deliv_ep) goto cleanup;
    }
    rt.prev_slot = (int32_t *)malloc((size_t)plan->n_name_ids * sizeof(int32_t));
    rt.prev_seq = (uint64_t *)malloc((size_t)plan->n_name_ids * sizeof(uint64_t));
    rt.local_slot = (int32_t *)malloc((size_t)max_ps * sizeof(int32_t));
    rt.local_seq = (uint64_t *)malloc((size_t)max_ps * sizeof(uint64_t));
    rt.dep_buf = (int32_t *)malloc((size_t)max_deps * sizeof(int32_t));
    rt.core_next_wave = (int32_t *)calloc((size_t)plan->n_cores, sizeof(int32_t));
    rt.ready_cores = (int32_t *)malloc((size_t)plan->n_cores * sizeof(int32_t));
    if (!rt.cohorts || !rt.slot_proto || !rt.slot_k || !rt.slot_hook || !rt.slot_coh
            || !rt.prev_slot || !rt.prev_seq || !rt.local_slot || !rt.local_seq
            || !rt.dep_buf || !rt.core_next_wave || !rt.ready_cores)
        goto cleanup;
    for (i = 0; i < plan->n_cores; i++) {
        msim_wave_cohort *coh = &rt.cohorts[i];
        coh->pstart = (int32_t *)calloc((size_t)c->nres, sizeof(int32_t));
        coh->plen = (int32_t *)calloc((size_t)c->nres, sizeof(int32_t));
        coh->tail_slot = (int32_t *)malloc((size_t)plan->n_name_ids * sizeof(int32_t));
        coh->tail_seq = (uint64_t *)malloc((size_t)plan->n_name_ids * sizeof(uint64_t));
        coh->last_slot = (int32_t *)malloc((size_t)max_ps * sizeof(int32_t));
        coh->last_seq = (uint64_t *)malloc((size_t)max_ps * sizeof(uint64_t));
        if (!coh->pstart || !coh->plen || !coh->tail_slot || !coh->tail_seq
                || !coh->last_slot || !coh->last_seq)
            goto cleanup;
    }
    for (i = 0; i < plan->n_cores; i++) {
        int32_t nw = 0;
        while (nw < plan->n_waves && plan->wave_wsig[nw * plan->n_cores + i] < 0) nw++;
        rt.core_next_wave[i] = nw;
        if (nw < plan->n_waves) rt.ready_cores[rt.n_ready_cores++] = i;
    }
    if (msim_wave_spawn_ready(&rt) != 0) goto cleanup;

    for (;;) {
        for (round = 0; round < 100000; round++) {
            int32_t idx;
            while ((idx = heap_pop(c, HEAP_READY)) >= 0) {
                msim_task *t = &c->task[idx];
                if (t->state != 0 || t->waiting != 0) { t->ready = 0; continue; }
                if (!msim_grow(&c->act, &c->act_cap, c->act_n + 1, sizeof(int32_t)))
                    goto cleanup;
                t->state = 1;
                t->start = now;
                t->act_slot = c->act_n;
                c->act[c->act_n++] = idx;
                if (t->flags & MSIM_F_LATENCY) {
                    n_lat_act++;
                } else if (t->nlink == 0) {
                    t->compl = 1;
                    if (!heap_push(c, HEAP_COMPL, idx)) goto cleanup;
                }
            }
            if (n_lat_act > 0) {
                for (i = 0; i < c->act_n; i++) {
                    int32_t ai = c->act[i];
                    msim_task *t = &c->task[ai];
                    if (t->compl || !task_completable(c, t, now)) continue;
                    t->compl = 1;
                    if (!heap_push(c, HEAP_COMPL, ai)) goto cleanup;
                }
            }
            if (c->cheap_n == 0) {
                if (rt.n_ready_cores > 0) {
                    if (msim_wave_spawn_ready(&rt) != 0) goto cleanup;
                    continue;
                }
                break;
            }
            while (c->cheap_n > 0) {
                int32_t ci = heap_pop(c, HEAP_COMPL);
                msim_task *t = &c->task[ci];
                int32_t k, pid, coh_k, coh_idx;
                uint8_t hook;
                if (t->compl == 0) continue;
                t->compl = 0;
                if (t->state != 1 || !task_completable(c, t, now)) continue;
                if ((t->flags & MSIM_F_LATENCY) && n_lat_act > 0) n_lat_act--;
                pid = rt.slot_proto[ci];
                coh_k = rt.slot_k[ci];
                hook = rt.slot_hook[ci];
                coh_idx = rt.slot_coh[ci];
                if (pid >= 0 && plan->st_deliv_len[pid] > 0) {
                    int32_t doff = plan->st_deliv_off[pid], dlen = plan->st_deliv_len[pid], di;
                    double kd = (double)coh_k;
                    double *acc = rt.slot_deliv_acc != NULL
                        ? &rt.slot_deliv_acc[(size_t)ci * (size_t)rt.max_delivs]
                        : NULL;
                    for (di = 0; di < dlen; di++) {
                        int32_t ctr = plan->deliv_ctr[doff + di];
                        double amt1 = plan->deliv_amt[doff + di];
                        double total_amt = (coh_k > 1) ? (amt1 * kd) : amt1;
                        double prev = acc != NULL ? acc[di] : 0.0;
                        double delta = total_amt - prev;
                        if (delta > 0.0) {
                            deliv_totals[ctr] += delta;
                            if (acc != NULL) acc[di] = total_amt;
                        }
                    }
                }
                remove_active(c, t);
                t->state = 2;
                if (!msim_grow(&c->free, &c->free_cap, c->free_n + 1, sizeof(int32_t)))
                    goto cleanup;
                c->free[c->free_n++] = ci;
                if (c->live_n > 0) c->live_n--;
                completed++;
                for (k = 0; k < (int32_t)t->nlink; k++) {
                    msim_link *l = &c->link[t->lstart + k];
                    l->rate = 0.0;
                    l->rem = 0.0;
                }
                for (k = t->first_succ; k >= 0; ) {
                    int32_t nxt_k = c->snext[k];
                    int32_t succ = c->sidx[k];
                    uint64_t expected_seq = c->sseq[k];
                    if (!msim_edge_push_free(c, k)) goto cleanup;
                    k = nxt_k;
                    {
                        msim_task *s2 = &c->task[succ];
                        if (s2->state != 0 || s2->seq != expected_seq) continue;
                        if (s2->waiting > 0) s2->waiting--;
                        if (s2->waiting == 0 && !s2->ready) {
                            s2->ready = 1;
                            if (!heap_push(c, HEAP_READY, succ)) goto cleanup;
                        }
                    }
                }
                t->first_succ = -1;
                if (hook == 1u) {
                    msim_wave_cohort *coh = &rt.cohorts[coh_idx];
                    coh->finished_tiles++;
                    if (coh->finished_tiles == coh->total_tiles) {
                        if (msim_wave_issue_drain(&rt, coh_idx) != 0) goto cleanup;
                    } else if (coh->next_tile < coh->total_tiles) {
                        if (msim_wave_issue_tile(&rt, coh_idx) != 0) goto cleanup;
                    }
                } else if (hook == 2u) {
                    msim_wave_cohort *coh = &rt.cohorts[coh_idx];
                    int32_t ci2;
                    coh->active = 0;
                    for (ci2 = 0; ci2 < coh->k; ci2++) {
                        int32_t core = coh->cores[ci2];
                        int32_t nw = rt.core_next_wave[core] + 1;
                        while (nw < plan->n_waves && plan->wave_wsig[nw * plan->n_cores + core] < 0) nw++;
                        rt.core_next_wave[core] = nw;
                        if (nw < plan->n_waves)
                            rt.ready_cores[rt.n_ready_cores++] = core;
                    }
                }
            }
        }
        if (round >= 100000) goto cleanup;
        if (c->live_n == 0 && rt.n_ready_cores == 0) { rc = 0; break; }
        if (now >= horizon || steps >= (uint64_t)plan->max_steps) goto cleanup;
        if (c->act_n == 0) goto cleanup;
        if (compute_rates(c) != 0) goto cleanup;
        {
            double dt = horizon - now, next_time;
            int32_t a, k, n_act_res = 0, bad_li = -1;
            if (break_t > now && break_t - now < dt) dt = break_t - now;
            for (a = 0; a < c->act_n; a++) {
                msim_task *t = &c->task[c->act[a]];
                if (t->state != 1) continue;
                for (k = 0; k < (int32_t)t->nlink; k++) {
                    int32_t li = (int32_t)t->lstart + k;
                    msim_link *l = &c->link[li];
                    if (l->rem > 0.0) {
                        if (l->rate > 0.0) {
                            double b = l->rem / l->rate;
                            if (b < dt) dt = b;
                        } else if (l->coupled_comp ? (l->mode == 1) : (c->res[l->res].policy != 1)) {
                            bad_li = li;
                            break;
                        }
                    }
                }
                if (bad_li >= 0) break;
                if ((t->flags & MSIM_F_LATENCY) && t->start + t->latency > now) {
                    double b = t->start + t->latency - now;
                    if (b < dt) dt = b;
                }
            }
            if (bad_li >= 0 || !isfinite(dt)) goto cleanup;
            next_time = now + dt;
            if (dt > 0.0 && next_time == now) next_time = nextafter(now, INFINITY);
            if (!(next_time > now)) goto cleanup;
            if (c->nl > 0 && !msim_grow(&c->link_rnext, &c->link_rnext_cap,
                                        c->nl, sizeof(int32_t)))
                goto cleanup;
            msim_next_epoch(&c->seen_epoch, c->res_seen_ep, c->nres);
            msim_next_epoch(&c->ord_epoch, c->res_ord_ep, c->nres);
            for (a = 0; a < c->act_n; a++) {
                msim_task *t = &c->task[c->act[a]];
                if (t->state != 1) continue;
                for (k = 0; k < (int32_t)t->nlink; k++) {
                    int32_t li = (int32_t)t->lstart + k;
                    msim_link *l = &c->link[li];
                    int32_t r;
                    if (!is_consumer(c, l)) continue;
                    r = l->res;
                    if (c->res_seen_ep[r] != c->seen_epoch) {
                        c->res_seen_ep[r] = c->seen_epoch;
                        c->busy[r] += dt;
                        c->act_res[n_act_res++] = r;
                    }
                    c->link_rnext[li] = -1;
                    if (c->res_ord_ep[r] != c->ord_epoch) {
                        c->res_ord_ep[r] = c->ord_epoch;
                        c->res_lhead[r] = li;
                        c->res_ltail[r] = li;
                    } else {
                        c->link_rnext[c->res_ltail[r]] = li;
                        c->res_ltail[r] = li;
                    }
                }
            }
            if (n_act_res > 0 && dt > 0.0) {
                if (!svc_seen) { first_svc = now; svc_seen = 1; }
                last_svc = next_time;
            }
            msim_heapsort_i32(c->act_res, n_act_res);
            {
                int32_t n_deliv_touched = 0;
                if (rt.max_delivs > 0) {
                    rt.deliv_ep++;
                    if (rt.deliv_ep == 0u) {
                        memset(rt.slot_deliv_ep, 0, (size_t)c->task_cap * sizeof(uint32_t));
                        rt.deliv_ep = 1u;
                    }
                }
                for (i = 0; i < n_act_res; i++) {
                    int32_t r = c->act_res[i], n = 0, k2;
                    if (build_order(c, r, &n) != 0) goto cleanup;
                    if (n > 1 && msim_res_mode_get(c, r) == 2) {
                        msim_wave_sort_partition_order(c, n);
                    }
                    for (k2 = 0; k2 < n; k2++) {
                        msim_link *l = &c->link[c->idx[k2]];
                        double remaining, scaled, used, residual;
                        if (l->rate <= 0.0 || l->rem <= 0.0) continue;
                        remaining = l->rem;
                        scaled = dt * l->rate;
                        if (scaled >= remaining) { used = remaining; residual = 0.0; }
                        else {
                            residual = remaining - scaled;
                            if (residual <= 4.0 * msim_ulp(remaining)) {
                                used = remaining; residual = 0.0;
                            } else used = scaled;
                        }
                        l->svc += used;
                        c->serv[l->res] += used;
                        l->rem = residual;
                        if (c->obs_buf != NULL && dt > 0.0)
                            msim_emit_link_service(c, l, now, next_time, used);
                        if (residual == 0.0) {
                            int32_t ti2 = l->task;
                            msim_task *t2 = &c->task[ti2];
                            if (!t2->compl && task_completable(c, t2, next_time)) {
                                t2->compl = 1;
                                if (!heap_push(c, HEAP_COMPL, ti2)) goto cleanup;
                            }
                        }
                        if (rt.max_delivs > 0) {
                            int32_t ti2 = l->task;
                            int32_t pid2 = rt.slot_proto[ti2];
                            if (pid2 >= 0 && plan->st_deliv_len[pid2] > 0
                                    && rt.slot_deliv_ep[ti2] != rt.deliv_ep) {
                                rt.slot_deliv_ep[ti2] = rt.deliv_ep;
                                rt.deliv_touched[n_deliv_touched++] = ti2;
                            }
                        }
                    }
                }
                for (i = 0; i < n_deliv_touched; i++) {
                    int32_t ti2 = rt.deliv_touched[i];
                    msim_task *t2 = &c->task[ti2];
                    int32_t pid2 = rt.slot_proto[ti2];
                    int32_t coh_k2 = rt.slot_k[ti2];
                    int32_t doff = plan->st_deliv_off[pid2], dlen = plan->st_deliv_len[pid2], di;
                    double kd = (double)coh_k2;
                    double frac = 1.0;
                    double *acc = &rt.slot_deliv_acc[(size_t)ti2 * (size_t)rt.max_delivs];
                    if (t2->nlink > 0) {
                        int32_t loff = plan->st_link_off[pid2];
                        double w0 = plan->lnk_work[loff];
                        double ref_d = (coh_k2 > 1) ? (w0 * kd) : w0;
                        if (ref_d > 0.0) {
                            double ratio = c->link[t2->lstart].svc / ref_d;
                            frac = ratio < 1.0 ? ratio : 1.0;
                        }
                    }
                    for (di = 0; di < dlen; di++) {
                        int32_t ctr = plan->deliv_ctr[doff + di];
                        double amt1 = plan->deliv_amt[doff + di];
                        double total_amt = (coh_k2 > 1) ? (amt1 * kd) : amt1;
                        double target = total_amt * frac;
                        double delta = target - acc[di];
                        if (delta > 0.0) {
                            deliv_totals[ctr] += delta;
                            acc[di] = target;
                        }
                    }
                }
            }
            now = next_time;
            steps++;
        }
    }
    io[0] = now;
    io[2] = first_svc;
    io[3] = last_svc;
    counters[0] = rt.next_seq;
    counters[1] = steps;
    counters[2] = completed;
    counters[3] = svc_seen;
cleanup:
    if (rt.cohorts != NULL) {
        for (i = 0; i < plan->n_cores; i++) {
            free(rt.cohorts[i].pstart);
            free(rt.cohorts[i].plen);
            free(rt.cohorts[i].tail_slot);
            free(rt.cohorts[i].tail_seq);
            free(rt.cohorts[i].last_slot);
            free(rt.cohorts[i].last_seq);
        }
        free(rt.cohorts);
    }
    free(rt.slot_proto);
    free(rt.slot_k);
    free(rt.slot_hook);
    free(rt.slot_coh);
    free(rt.slot_deliv_acc);
    free(rt.deliv_touched);
    free(rt.slot_deliv_ep);
    free(rt.prev_slot);
    free(rt.prev_seq);
    free(rt.local_slot);
    free(rt.local_seq);
    free(rt.dep_buf);
    free(rt.core_next_wave);
    free(rt.ready_cores);
    return rc;
}
#endif /* MSIM_ENGINE_ACCEL_ABI_H */
