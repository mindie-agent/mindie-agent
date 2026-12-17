# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed work construction shared by AscendC KDA variants."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import DieMicroarchSpec
from mindie_agent.sim.ir.hbm import hbm_row_times
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    LeafStageSpec,
    PipeCapTerm,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import KdaParams
from mindie_agent.sim.ir.op_enums import TransferPipe
from mindie_agent.sim.ir.total_values import Slot

# ApplyGateInKernel consumes an add for dt_bias, then either a seven-step
# safe sigmoid or exp/add/log/mul. ReadExpFloat prepares A_log per head.
_SAFE_GATE_STEPS = 7
_SOFTPLUS_STEPS = 4
_LOG_PARAMETER_STEPS = 3
_CALIB_SAMPLE_TASKS = 8
_CALIB_FIRST_STEADY_TASK = 2
_CALIB_DRAIN_MARGIN = 2
_CALIB_EPS = 1e-12
_CALIB_ACTIVE_EPS = 1e-15
_MS_PER_S = 1000.0
ELEMENT_BYTES = {"bf16": 2, "bfloat16": 2, "fp16": 2, "float16": 2, "fp32": 4, "float32": 4}
_T = TypeVar("_T")


def recurrent_cube_caps(
    work: ResourceWorkTerms, hw: ResolvedHardwareEnv, arch: DieMicroarchSpec, owners: int,
) -> tuple[PipeCapTerm, ...]:
    """Bind the MTE1 and Fixpipe ceilings for aggregate recurrent cube stages."""
    caps = []
    if work.mte1_bytes:
        rate = arch.chip_pipe_rate("mte1", active_units=Slot.of(owners))
        for metric in ("l1_to_l0a_bytes_per_s_per_aic", "l1_to_l0b_bytes_per_s_per_aic"):
            measured_band = hw.primitive_band("P02_load_data", metric)
            measured = measured_band.value if measured_band.found else None
            if measured is not None:
                cap = PipeCapTerm("mte1", measured, rate_scope="per_aic")
                rate = min(rate, cap.resolved_chip_rate(arch, active_units=owners))
        caps.append(PipeCapTerm("mte1", rate / 1000, rate_scope="chip_total"))
    if work.fixpipe_bytes:
        rate = arch.chip_pipe_rate("fixpipe", active_units=Slot.of(owners))
        measured_band = hw.primitive_band("P03_fixpipe", "fixpipe_out_bytes_per_s_per_aic")
        measured = measured_band.value if measured_band.found else None
        if measured is not None:
            cap = PipeCapTerm("fixpipe", measured, rate_scope="per_aic")
            rate = min(rate, cap.resolved_chip_rate(arch, active_units=owners))
        caps.append(PipeCapTerm("fixpipe", rate / 1000, rate_scope="chip_total"))
    return tuple(caps)


def work_terms(
    *, read: int = 0, write: int = 0, vector: int = 0, cube: int = 0,
    dtype: ComputePrecision = "bf16", mte1: int = 0, fixpipe: int = 0,
) -> ResourceWorkTerms:
    return ResourceWorkTerms(
        aic_flops=((dtype, cube),) if cube else (),
        aiv_ops=vector, aiv_ops_by_dtype=(("fp32", vector),) if vector else (),
        mte1_bytes=mte1, mte2_aic_bytes=read if cube else 0,
        mte2_aiv_bytes=0 if cube else read, mte3_bytes=write,
        fixpipe_bytes=fixpipe, hbm_read_bytes=read, hbm_write_bytes=write,
    )


def gate_work(p: KdaParams, rows: int, tasks: int) -> tuple[int, int]:
    """The fused gate applies bias, sigmoid/softplus and A-log transformation."""
    if not p.use_gate_in_kernel:
        return 0, 0
    aux = tasks * ELEMENT_BYTES["fp32"] * (p.has_a_log + p.dk * p.has_dt_bias)
    ops = rows * p.dk * ((_SAFE_GATE_STEPS if p.safe_gate else _SOFTPLUS_STEPS) + p.has_dt_bias)
    return aux, ops + _LOG_PARAMETER_STEPS * tasks * p.has_a_log


def simulate_recurrent_sample_dag(
    stages: list[LeafStageSpec], edges: list[SyncEdge], hw: ResolvedHardwareEnv,
) -> dict[str, float]:
    """Compute exact fair-share completion timestamps on a bounded calibration DAG."""
    arch = hw.microarch.value
    r_bpms = arch.hbm_read_gbps * 1e6
    w_bpms = arch.hbm_write_gbps * 1e6
    alpha = arch.hbm_rw_alpha
    if hw.rate_overlay.present:
        overlay = hw.rate_overlay.value
        if overlay.hbm_read_rate.status == "present":
            r_bpms = overlay.hbm_read_rate.value / _MS_PER_S
        if overlay.hbm_write_rate.status == "present":
            w_bpms = overlay.hbm_write_rate.value / _MS_PER_S
        if overlay.hbm_interleave_alpha.status == "present":
            alpha = overlay.hbm_interleave_alpha.value

    pipe_rates: dict[str, float] = {
        pipe: arch.chip_pipe_rate(pipe) / _MS_PER_S for pipe, rate in arch.pipe_rates_per_s if rate > 0
    }
    if hw.rate_overlay.present:
        for pipe_name, rate_val in hw.rate_overlay.value.rates:
            pipe_rates[pipe_name] = rate_val / _MS_PER_S

    by_id = {stage.stage_id: idx for idx, stage in enumerate(stages)}
    preds: list[list[int]] = [[] for _ in stages]
    succs: list[list[int]] = [[] for _ in stages]
    for edge in edges:
        src = by_id.get(edge.src_stage)
        dst = by_id.get(edge.dst_stage)
        if src is not None and dst is not None:
            preds[dst].append(src)
            succs[src].append(dst)

    demands: list[dict[str, float]] = []
    caps_list: list[dict[str, float]] = []
    latencies: list[float] = []
    for stage in stages:
        cohort = stage.stage_id.split(".", 1)[0]
        work_map: dict[str, float] = {}
        cap_map: dict[str, float] = {}
        if stage.placement:
            pl = stage.placement[0]
            pipe, n_own = pl.pipe, len(pl.units)
            if pipe == "aiv":
                aiv_rate = pipe_rates["aiv"] if "aiv" in pipe_rates else float("inf")
                base_rate = aiv_rate * n_own / arch.aiv_count
                for cap in stage.caps:
                    if cap.pipe_name == "aiv":
                        base_rate = min(base_rate, cap.resolved_chip_rate(arch, active_units=n_own))
                if stage.work.aiv_ops > 0 and base_rate > 0:
                    work_map[f"{cohort}:aiv"] = stage.work.aiv_ops / base_rate
            elif pipe == "mte2_aiv":
                mte2_rate = pipe_rates["mte2_aiv"] if "mte2_aiv" in pipe_rates else float("inf")
                base_rate = mte2_rate * n_own / arch.aiv_count
                for cap in stage.caps:
                    if cap.pipe_name == "mte2_aiv":
                        base_rate = min(base_rate, cap.resolved_chip_rate(arch, active_units=n_own))
                if stage.work.mte2_aiv_bytes > 0 and base_rate > 0:
                    work_map[f"{cohort}:mte2_aiv"] = stage.work.mte2_aiv_bytes / base_rate
                if stage.work.hbm_read_bytes > 0:
                    rr, rw = hbm_row_times(stage.work.hbm_read_bytes / r_bpms, 0.0, alpha)
                    if rr > 0:
                        work_map["hbm_r"] = rr
                    if rw > 0:
                        work_map["hbm_w"] = rw
                    for cap in stage.caps:
                        if cap.pipe_name == "hbm_r":
                            cap_map["hbm_r"] = cap.max_rate / r_bpms
            elif pipe == "mte3":
                mte3_rate = pipe_rates["mte3"] if "mte3" in pipe_rates else float("inf")
                base_rate = mte3_rate * n_own / arch.aiv_count
                for cap in stage.caps:
                    if cap.pipe_name == "mte3":
                        base_rate = min(base_rate, cap.resolved_chip_rate(arch, active_units=n_own))
                if stage.work.mte3_bytes > 0 and base_rate > 0:
                    work_map[f"{cohort}:mte3"] = stage.work.mte3_bytes / base_rate
                if stage.work.hbm_write_bytes > 0:
                    rr, rw = hbm_row_times(0.0, stage.work.hbm_write_bytes / w_bpms, alpha)
                    if rr > 0:
                        work_map["hbm_r"] = rr
                    if rw > 0:
                        work_map["hbm_w"] = rw
                    for cap in stage.caps:
                        if cap.pipe_name == TransferPipe.HBM_W.value:
                            cap_map["hbm_w"] = cap.max_rate / w_bpms
        demands.append(work_map)
        caps_list.append(cap_map)
        latencies.append(stage.latency_ms)

    rem_preds = [len(p) for p in preds]
    active = {idx for idx, rp in enumerate(rem_preds) if rp == 0}
    started = {idx: 0.0 for idx in active}
    finished: dict[str, float] = {}
    rem = [dict(d) for d in demands]
    now = 0.0
    while active:
        by_res: dict[str, list[int]] = {}
        for idx in active:
            for rname, val in rem[idx].items():
                if val > _CALIB_ACTIVE_EPS:
                    by_res.setdefault(rname, []).append(idx)
        res_rates: dict[str, dict[int, float]] = {}
        for rname, tasks in by_res.items():
            remaining_bw = 1.0
            unbounded = list(tasks)
            assigned: dict[int, float] = {}
            while unbounded:
                share = remaining_bw / len(unbounded)
                capped = [t for t in unbounded if rname in caps_list[t] and caps_list[t][rname] < share]
                if not capped:
                    for t in unbounded:
                        assigned[t] = share
                    break
                for t in capped:
                    cr = caps_list[t][rname]
                    assigned[t] = cr
                    remaining_bw -= cr
                unbounded = [t for t in unbounded if t not in assigned]
            res_rates[rname] = assigned
        dt = float("inf")
        for idx in active:
            t_work = max((val / res_rates[rname][idx] for rname, val in rem[idx].items() if val > _CALIB_ACTIVE_EPS),
                         default=0.0)
            t_lat = max(0.0, started[idx] + latencies[idx] - now)
            dt = min(dt, max(t_work, t_lat))
        now += dt
        done_now: list[int] = []
        for idx in active:
            all_zero = True
            for rname in list(rem[idx]):
                val = rem[idx][rname]
                if val > _CALIB_ACTIVE_EPS:
                    nv = val - res_rates[rname][idx] * dt
                    if nv <= _CALIB_EPS:
                        rem[idx][rname] = 0.0
                    else:
                        rem[idx][rname] = nv
                        all_zero = False
            if all_zero and now + _CALIB_EPS >= started[idx] + latencies[idx]:
                done_now.append(idx)
        for idx in done_now:
            active.remove(idx)
            finished[stages[idx].stage_id] = now
            for dst in succs[idx]:
                rem_preds[dst] -= 1
                if rem_preds[dst] == 0:
                    active.add(dst)
                    started[dst] = now
    return finished


def _extract_task_ends(
    active_jobs: dict[int, tuple[_T, ...]], finished: dict[str, float],
) -> dict[int, list[float]]:
    task_ends: dict[int, list[float]] = {}
    for ordinal, sample_jobs in active_jobs.items():
        prefix = f"c{ordinal}."
        ends = [0.0] * len(sample_jobs)
        for sid, ts in finished.items():
            if not sid.startswith(prefix):
                continue
            rest = sid[len(prefix):]
            if rest.startswith("task"):
                dot = rest.find(".")
                if dot > len("task"):
                    t_idx = int(rest[len("task"):dot])
                    if ts > ends[t_idx]:
                        ends[t_idx] = ts
        task_ends[ordinal] = ends
    return task_ends


def calibrate_cohort_paces(
    jobs_by_cohort: dict[int, tuple[_T, ...]],
    segments_by_cohort: dict[int, list[tuple[_T, int]]],
    build_sample: Callable[[dict[int, tuple[_T, ...]]], tuple[list[LeafStageSpec], list[SyncEdge]]],
    hw: ResolvedHardwareEnv,
) -> dict[int, float]:
    """Derive exact per-cohort makespan from t=0 via bounded calibration samples."""
    def sample_ends(active_jobs: dict[int, tuple[_T, ...]]) -> dict[int, list[float]]:
        stages, edges = build_sample(active_jobs)
        return _extract_task_ends(active_jobs, simulate_recurrent_sample_dag(stages, edges, hw))

    if all(len(jobs) <= _CALIB_SAMPLE_TASKS for jobs in jobs_by_cohort.values()):
        exact_ends = sample_ends(jobs_by_cohort)
        return {ordinal: ends[-1] for ordinal, ends in exact_ends.items()}

    init_samples = {ordinal: jobs[:_CALIB_SAMPLE_TASKS] for ordinal, jobs in jobs_by_cohort.items()}
    init_ends = sample_ends(init_samples)
    paces: dict[int, float] = {}
    cursor: dict[int, int] = {}
    remaining: dict[int, float] = {}

    long_ordinals = [ordinal for ordinal, jobs in jobs_by_cohort.items() if len(jobs) > _CALIB_SAMPLE_TASKS]
    t_cutoff = min(init_ends[ordinal][len(init_samples[ordinal]) - _CALIB_DRAIN_MARGIN] for ordinal in long_ordinals)
    for ordinal, jobs in jobs_by_cohort.items():
        ends = init_ends[ordinal]
        if len(jobs) <= _CALIB_SAMPLE_TASKS:
            paces[ordinal] = ends[-1]
            continue
        last_steady = len(ends) - _CALIB_DRAIN_MARGIN
        while last_steady > _CALIB_FIRST_STEADY_TASK + 1 and ends[last_steady] > t_cutoff + _CALIB_EPS:
            last_steady -= 1
        period0 = max(
            _CALIB_EPS,
            (ends[last_steady] - ends[_CALIB_FIRST_STEADY_TASK]) / (last_steady - _CALIB_FIRST_STEADY_TASK),
        )
        done_at_cutoff = (last_steady + 1) + (t_cutoff - ends[last_steady]) / period0
        segs = segments_by_cohort[ordinal]
        consumed = done_at_cutoff
        seg_idx = 0
        while seg_idx < len(segs) and consumed >= segs[seg_idx][1] - _CALIB_EPS:
            consumed -= segs[seg_idx][1]
            seg_idx += 1
        if seg_idx >= len(segs):
            paces[ordinal] = ends[-1]
            continue
        rem_in_seg = segs[seg_idx][1] - consumed
        if seg_idx == len(segs) - 1:
            rem_in_seg -= 1.0
        cursor[ordinal] = seg_idx
        remaining[ordinal] = max(0.0, rem_in_seg)

    clock = t_cutoff
    period_cache: dict[tuple[tuple[int, _T], ...], tuple[dict[int, float], dict[int, float]]] = {}
    while cursor:
        active_key = tuple(
            (ordinal, segments_by_cohort[ordinal][seg_idx][0]) for ordinal, seg_idx in sorted(cursor.items())
        )
        cached = period_cache.get(active_key)
        if cached is None:
            task_ends = sample_ends({ordinal: (task,) * _CALIB_SAMPLE_TASKS for ordinal, task in active_key})
            cut = min(ends[_CALIB_SAMPLE_TASKS - _CALIB_DRAIN_MARGIN] for ends in task_ends.values())
            periods: dict[int, float] = {}
            drains: dict[int, float] = {}
            for ordinal, ends in task_ends.items():
                last_s = _CALIB_SAMPLE_TASKS - _CALIB_DRAIN_MARGIN
                while last_s > _CALIB_FIRST_STEADY_TASK + 1 and ends[last_s] > cut + _CALIB_EPS:
                    last_s -= 1
                periods[ordinal] = max(0.0, (ends[last_s] - ends[_CALIB_FIRST_STEADY_TASK]) / (last_s - _CALIB_FIRST_STEADY_TASK))
                drains[ordinal] = max(0.0, ends[_CALIB_SAMPLE_TASKS - 1] - ends[_CALIB_SAMPLE_TASKS - _CALIB_DRAIN_MARGIN])
            cached = (periods, drains)
            period_cache[active_key] = cached
        periods, drains = cached

        dt_phase = min(
            remaining[ordinal] * periods[ordinal]
            for ordinal in cursor if periods[ordinal] > 0.0
        ) if any(periods[ordinal] > 0.0 for ordinal in cursor) else 0.0
        clock += dt_phase

        completed: list[int] = []
        for ordinal, seg_idx in list(cursor.items()):
            period = periods[ordinal]
            if period > 0.0:
                remaining[ordinal] -= dt_phase / period
            if remaining[ordinal] <= _CALIB_EPS:
                next_idx = seg_idx + 1
                segs = segments_by_cohort[ordinal]
                if next_idx < len(segs):
                    cursor[ordinal] = next_idx
                    next_rem = float(segs[next_idx][1]) - (1.0 if next_idx == len(segs) - 1 else 0.0)
                    remaining[ordinal] = max(0.0, next_rem)
                else:
                    paces[ordinal] = clock + drains[ordinal]
                    completed.append(ordinal)
        for ordinal in completed:
            del cursor[ordinal]
            del remaining[ordinal]
    return paces
