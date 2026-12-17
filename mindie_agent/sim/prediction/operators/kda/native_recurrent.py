# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""AscendC RecurrentKda task ownership, on-chip slices and indexed checkpoints.

Geometry follows ops-transformer/attention/recurrent_kda/{op_host/
recurrent_kda_tiling_processor.h,op_kernel/arch{22,35}/recurrent_kda_arch*.h}.
The caller in vllm_ascend/ops/kda.py submits a single recurrent kernel.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from math import ceil
from typing import Literal

from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.bindings import PortName
from mindie_agent.sim.ir.leaf_linkage import StreamOverlapContract
from mindie_agent.sim.ir.leaf_program import (
    DirectionalHbmAccess,
    LeafStageSpec,
    PipeCapTerm,
    PipePlacement,
    ResourceWorkTerms,
    StageRole,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import KdaParams, RecurrentKernelSpec
from mindie_agent.sim.ir.op_enums import OperandName, StepRole
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalPort
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.kda.native_work import calibrate_cohort_paces
from mindie_agent.sim.schema.common import dtype_bytes

# RecurrentKdaTilingProcessor::CalcWorkingUbBytes / FinalizeVStepFromUb.
_DIM = 128
_BLOCK = 32
_FP32 = 4
_B16 = 2
_SCALAR_AND_GUARD = 64 + 2048
_A3_WINDOW = 8
_V_FIRST_ALIGNMENT = 8
_K_FIRST_ALIGNMENT = 16
_INPUT_QUEUES = 2
_OUTPUT_PROFILES = ((1, 1), (1, 2), (2, 2))
# Arch35::PlanA5Ub allocates for the widest specialization, including FP32
# state, a double-buffered input/output tile and one prediction scratch row.
_A5_WINDOW = 4
_A5_STATE_BANKS = 3
_A5_INPUT_BANKS = 2
_A5_PARAMETER_BANKS = 2
_A5_QKVO = 4
_KDA_INPUT_PLANES = 3  # Q, K, gate in FP32 scratch.
_A3_STATE_BARRIERS = 8  # Compute, plus one internal AddFold barrier per dot.
_DOTS = 2
_A3_SAFE_BARRIERS = 7  # ApplyGateInKernel, safe sigmoid branch.
_A3_SOFTPLUS_BARRIERS = 4
_A3_NORM_BARRIERS = 7 + _DOTS  # Q and K squares and reductions, epsilon, sqrt, scale, AddFold.
_A5_COEFF_BARRIERS = 2
_A5_NORM_BARRIERS = _A3_NORM_BARRIERS
_A5_GATE_BARRIERS = _A3_SOFTPLUS_BARRIERS
_A5_STATE_BARRIERS = _A3_STATE_BARRIERS + _DOTS
_SIGMOID_OPS = 4
# Two prologue tasks fill input/output queues before bulk steady-state folding;
# one epilogue task drains the pipeline cleanly.
_PROLOGUE_REPS = 2
_EPILOGUE_REPS = 1
_BOUNDARY_REPS = _PROLOGUE_REPS + _EPILOGUE_REPS
_MIN_FOLD_RUN = _BOUNDARY_REPS + 1
_MIN_WINDOW_FOLD_RUN = 3
_WINDOW_BOUNDARY_REPS = 2
_MIN_OVERLAP_DEPTH = 2
_MS_PER_S = 1000.0


@dataclass(frozen=True, slots=True)
class _Profile:
    step: int
    ub: int
    state_depth: int
    attn_depth: int


def _profile(p: KdaParams, state_bytes: int, ub: int, arch35: bool) -> _Profile:
    if arch35:
        rows = _A5_INPUT_BANKS * _A5_WINDOW
        tensors = rows * (_DIM * (_A5_QKVO * _B16 + _FP32) + _BLOCK)
        working = (_A5_PARAMETER_BANKS + 1) * _DIM * _FP32
        size = _A5_STATE_BANKS * _DIM * _DIM * _FP32 + tensors + working
        if size > ub:
            raise ValueError(f"kda_arch35_ub_insufficient:{size}:{ub}")
        return _Profile(_DIM, size, _A5_STATE_BANKS, _A5_INPUT_BANKS)

    # Packed activation buffers hold two B16 rows and one FP32 gate per K.
    k, v = p.dk, p.dv
    raw = _A3_WINDOW * ((2 * _B16 + _FP32) * k + _B16 * v)
    scratch = _FP32 * (v + _KDA_INPUT_PLANES * k + 2 * p.heads)
    fixed = _INPUT_QUEUES * raw + _A3_WINDOW * scratch + _SCALAR_AND_GUARD
    alignment = _V_FIRST_ALIGNMENT if p.state_v_first else _K_FIRST_ALIGNMENT
    candidates: list[tuple[tuple[int, int, int], _Profile]] = []
    for state_out, attn_out in _OUTPUT_PROFILES:
        banks = _INPUT_QUEUES + int(not p.state_v_first) + state_out
        stride = banks * k * state_bytes + attn_out * _B16 + 2 * _FP32 * (k + 1)
        capacity = (ub - fixed) // stride // alignment * alignment
        if capacity < _A3_WINDOW:
            continue
        repeats = ceil(v / capacity)
        step = ceil(v / (repeats * alignment)) * alignment
        profile = _Profile(step, fixed + stride * step, state_out, attn_out)
        candidates.append(((repeats, -state_out - attn_out, -step), profile))
    if not candidates:
        raise ValueError(f"kda_arch22_ub_insufficient:{fixed}:{ub}")
    def priority(pair: tuple[tuple[int, int, int], _Profile]) -> tuple[int, int, int]:
        return pair[0]

    return min(candidates, key=priority)[1]


@dataclass(frozen=True, slots=True)
class _Task:
    length: int
    seeded: bool
    first_head_on_core: bool


def _canonicalize_jobs(jobs: list[_Task]) -> tuple[_Task, ...]:
    """Order identical-geometry runs so AIV cores with equal beta-pack counts share one cohort."""
    result: list[_Task] = []
    index = 0
    total = len(jobs)
    while index < total:
        length = jobs[index].length
        seeded = jobs[index].seeded
        end = index + 1
        while end < total and jobs[end].length == length and jobs[end].seeded == seeded:
            end += 1
        firsts = sum(task.first_head_on_core for task in jobs[index:end])
        if firsts:
            result.extend((_Task(length, seeded, True),) * firsts)
        rest = end - index - firsts
        if rest:
            result.extend((_Task(length, seeded, False),) * rest)
        index = end
    return tuple(result)


def _cohorts(
    spec: RecurrentKernelSpec, p: KdaParams, units: tuple[int, ...], arch35: bool,
) -> dict[tuple[_Task, ...], tuple[int, ...]]:
    # Task ids include empty requests. Arch22 balances contiguous intervals
    # after UpdateDynamicBlockDimByTaskUnits, Arch35 walks the grid cyclically.
    tasks = len(spec.lengths) * p.heads
    blocks = min(len(units), tasks) if arch35 else ceil(tasks / ceil(tasks / len(units)))
    width, extra = divmod(tasks, blocks)
    initial = spec.has_initial_state or (p.has_initial_state,) * len(spec.lengths)
    grouped: defaultdict[tuple[_Task, ...], list[int]] = defaultdict(list)
    for block, unit in enumerate(units[:blocks]):
        start = block * width + min(block, extra)
        assigned = range(block, tasks, blocks) if arch35 else range(start, start + width + (block < extra))
        jobs: list[_Task] = []
        previous = -1
        for task in assigned:
            req = task // p.heads
            length = spec.lengths[req]
            if not length:
                continue
            if spec.cache_indices and spec.cache_indices[req].value_or(-1) < 0:
                raise ValueError(f"kda_invalid_active_state_slot:{req}")
            needs_beta_pack = arch35 or length > _A3_WINDOW or previous != req
            jobs.append(_Task(length, initial[req], needs_beta_pack))
            previous = req
        if jobs:
            grouped[_canonicalize_jobs(jobs)].append(unit)
    return {jobs: tuple(owners) for jobs, owners in grouped.items()}


@dataclass(frozen=True, slots=True)
class _Services:
    load: float
    store: float
    alu: float
    reduce: float
    special: float
    load_ms: float
    store_ms: float
    barrier_ms: float

    @classmethod
    def bind(cls, hw: ResolvedHardwareEnv, arch35: bool) -> _Services:
        mutex = hw.primitive_band("P14_mutex_block_mmad", "mutex_xpipe_handoff_ns")
        load = hw.primitive_band("P12_intracore_flag", "flag_mte2_v_ns")
        store = hw.primitive_band("P12_intracore_flag", "flag_v_mte3_ns")
        barrier = hw.primitive_band("P12_intracore_flag", "pipe_v_barrier_ns")
        if not barrier.found:
            barrier = hw.primitive_band("P12_intracore_flag", "flag_ns")
        return cls(
            hw.primitive_band("P01_datacopy", "mte2_aiv_hit_bytes_per_s_per_core").value_or(0),
            hw.primitive_band("P04_mte3_store", "mte3_store_bytes_per_s_per_aiv").value_or(0),
            hw.primitive_band("P07_vec_alu", "vec_alu_ops_per_s_per_aiv").value_or(0),
            hw.primitive_band("P09_vec_reduce_cast", "vec_reduce_ops_per_s_per_aiv").value_or(0),
            hw.primitive_band("P08_vec_sfu", "vec_sfu_ops_per_s_per_aiv").value_or(0),
            (mutex if arch35 else load).value_or(0) / 1e6,
            (mutex if arch35 else store).value_or(0) / 1e6,
            barrier.value_or(0) / 1e6,
        )


@dataclass(frozen=True, slots=True)
class _Operand:
    name: str
    size: int
    count: int = 1
    indexed: bool = False


@dataclass(slots=True)
class _Lane:
    """One set of AIVs with identical request lengths, offsets and queue hazards."""

    op: PhysicalKernelOp
    owners: tuple[int, ...]
    active_aivs: int
    prefix: str
    rates: _Services
    hw: ResolvedHardwareEnv
    burst: int
    sector: int
    stages: list[LeafStageSpec] = field(default_factory=list)
    edges: list[SyncEdge] = field(default_factory=list)
    last: dict[str, LeafStageSpec] = field(default_factory=dict)

    def _put(self, pipe: str, stage: LeafStageSpec, predecessors: tuple[LeafStageSpec, ...]) -> LeafStageSpec:
        dependencies = (*predecessors, self.last[pipe]) if pipe in self.last else predecessors
        parents = {p.stage_id: p for p in dependencies}
        self.edges.extend(SyncEdge(parent, stage.stage_id) for parent in parents)
        self.stages.append(stage)
        self.last[pipe] = stage
        return stage

    def transfer(
        self, label: str, direction: Literal["read", "write"], operands: tuple[_Operand, ...],
        predecessors: tuple[LeafStageSpec, ...] = (), *, repeats: int = 1,
    ) -> LeafStageSpec:
        read = direction == "read"
        ports = self.op.input_ports if read else self.op.output_ports
        rate = self.rates.load if read else self.rates.store
        pipe: Literal["mte2_aiv", "mte3"] = "mte2_aiv" if read else "mte3"
        accesses: list[DirectionalHbmAccess] = []
        copied = 0
        traffic = 0
        for operand in operands:
            count = operand.count * len(self.owners) * repeats
            logical = operand.size * count
            copied += ceil(operand.size / _BLOCK) * _BLOCK * count
            # One independently addressed block per stride, e.g. scalar beta.
            aligned = ceil(operand.size / self.sector) * self.sector * count
            dram = ceil(operand.size / self.burst) * self.burst * count
            traffic += dram
            port: Slot[PortName] = (Slot.of(PortName(operand.name))
                                    if any(p.port_name == operand.name for p in ports) else EMPTY_SLOT)
            accesses.append(DirectionalHbmAccess(
                self.op.occurrence_key[2], direction, logical, aligned, 0, aligned, self.sector, dram, pipe,
                operand_port=port,
            ))
        caps: tuple[PipeCapTerm, ...] = (PipeCapTerm(pipe, rate / _MS_PER_S, "per_aiv"),) if rate else ()
        if operands[0].name == PhysicalPort.STATE.value:
            arch = self.hw.microarch.value
            metric = "hbm_read_bytes_per_s" if read else "hbm_write_bytes_per_s"
            peak = (arch.hbm_read_gbps if read else arch.hbm_write_gbps) * 1e9
            p01 = self.hw.primitive_band("P01_datacopy", metric).value_or(peak)
            indexed = self.hw.gather_cold_bw(operands[0].size, scatter=operands[0].indexed)
            peak_bps = min(peak, p01, indexed.value_or(peak))
            scale = min(1.0, self.active_aivs / arch.aiv_count)
            caps += (PipeCapTerm("hbm_r" if read else "hbm_w", peak_bps * scale / _MS_PER_S),)
        work = (ResourceWorkTerms(mte2_aiv_bytes=copied, hbm_read_bytes=traffic) if read else
                ResourceWorkTerms(mte3_bytes=copied, hbm_write_bytes=traffic))
        return self._put(pipe, LeafStageSpec(
            self.prefix + label, work, stream_id=self.op.stream_id,
            stage_role=StageRole.DMA_READ if read else StageRole.DMA_WRITE,
            caps=caps, latency_ms=0.0 if read else self.rates.store_ms * repeats,
            placement=(PipePlacement(pipe, self.owners),), hbm_accesses=tuple(accesses),
        ), predecessors)

    def vector(
        self, label: str, ops: int, *, reductions: int, special: int = 0, barriers: int = 0,
        predecessors: tuple[LeafStageSpec, ...] = (), recurrence: bool = False, loaded: bool = False,
        repeats: int = 1,
    ) -> LeafStageSpec:
        rates = self.rates
        if ops < reductions + special:
            raise ValueError("kda_vector_step_invalid_decomposition")
        # ALU, reductions and SFUs issue serially on each dependent chain.
        amounts = ((ops - reductions - special, rates.alu), (reductions, rates.reduce), (special, rates.special))
        service_s = sum(count / rate for count, rate in amounts if count and rate)
        caps = (PipeCapTerm("aiv", ops / service_s / 1000, "per_aiv"),) if service_s else ()
        total = ops * len(self.owners) * repeats
        return self._put("aiv", LeafStageSpec(
            self.prefix + label, ResourceWorkTerms(aiv_ops=total, aiv_ops_by_dtype=(("fp32", total),)),
            stream_id=self.op.stream_id, caps=caps, placement=(PipePlacement("aiv", self.owners),),
            latency_ms=(barriers * rates.barrier_ms + (rates.load_ms if loaded else 0.0)) * repeats,
            stage_role=StageRole.RECURRENT_STEP if recurrence else StageRole.WORK,
        ), predecessors)


def _coefficients(
    p: KdaParams, rows: int, arch35: bool,
) -> tuple[int, int, int, int]:
    """Gate conversion, Q/K normalization and beta transform per window."""
    ops, _, _ = p.native_decode_step_work()
    special = p.dk  # exp of the decay, also for an externally prepared gate.
    reductions = p.dk if p.use_qk_l2norm_in_kernel else 0
    barriers = 0
    if p.use_qk_l2norm_in_kernel:
        special += 2  # Q/K inverse roots
    if p.use_beta_sigmoid:
        special += 1
    if p.use_gate_in_kernel:
        special += p.dk * (1 if p.safe_gate else 2)
    if arch35:
        barriers = _A5_COEFF_BARRIERS + _A5_NORM_BARRIERS * p.use_qk_l2norm_in_kernel
        if p.use_gate_in_kernel:
            barriers += _A5_GATE_BARRIERS + rows * p.has_dt_bias
    else:
        # Arch22 uses exp/add/ln/mul instead of the stable Arch35 softplus.
        gate = 1
        barriers = 2 + _A3_NORM_BARRIERS * p.use_qk_l2norm_in_kernel
        if p.use_gate_in_kernel:
            branch = _A3_SAFE_BARRIERS if p.safe_gate else _A3_SOFTPLUS_BARRIERS
            gate = branch + 1 + p.has_dt_bias
            barriers += branch + rows * p.has_dt_bias
        # One scale for Q. A norm squares, reduces and scales each K row.
        ops = p.dk * (1 + gate + 2 * _KDA_INPUT_PLANES * p.use_qk_l2norm_in_kernel)
        ops += (_SIGMOID_OPS + p.allow_neg_eigval) * p.use_beta_sigmoid
    return rows * ops, rows * reductions, rows * special, barriers


@dataclass(frozen=True, slots=True)
class _Run:
    geometry: KdaParams
    state_bytes: int
    arch35: bool
    indexed: bool
    profile: _Profile

    def operands(self, task: _Task, rows: int, first: bool) -> tuple[_Operand, ...]:
        p = self.geometry
        activate = p.dk * _B16
        operands: tuple[_Operand, ...] = (
            _Operand("q", activate, rows), _Operand("k", activate, rows),
            _Operand("v", activate if self.arch35 else p.dv * _B16, rows),
            _Operand("raw_g", int(p.dk * dtype_bytes(p.gate_dtype)), rows),
        )
        beta = int(dtype_bytes(p.beta_dtype))
        if self.arch35:
            operands += (_Operand("raw_beta", beta, rows),)
        elif task.first_head_on_core or task.length > _A3_WINDOW:
            # CopyInBetaTyped is once per owner/request for the short fast path.
            operands += (_Operand("raw_beta", rows * p.heads * beta),)
        if p.use_gate_in_kernel and (first or not self.arch35):
            if p.has_a_log:
                operands += (_Operand("a_log", _FP32),)
            if p.has_dt_bias:
                operands += (_Operand("dt_bias", p.dk * _FP32),)
        return operands

    def _state_operand(self, width: int) -> _Operand:
        p = self.geometry
        if p.state_v_first:
            return _Operand("state", width * p.dk * self.state_bytes, indexed=self.indexed)
        return _Operand("state", width * self.state_bytes, p.dk, indexed=self.indexed)

    def _can_overlap_stores(self) -> bool:
        return (self.profile.state_depth >= _MIN_OVERLAP_DEPTH
                and self.profile.attn_depth >= _MIN_OVERLAP_DEPTH)

    def _emit_window(
        self, lane: _Lane, task: _Task, prefix: str, offset: int, width: int, state: _Operand,
        start: int, rows: int, window: int, ready: tuple[LeafStageSpec, ...],
        snapshots: list[LeafStageSpec], outputs: list[LeafStageSpec],
        released: list[LeafStageSpec], state_banks: list[LeafStageSpec],
    ) -> tuple[LeafStageSpec, ...]:
        p, profile = self.geometry, self.profile
        name = prefix + f"window{start}."
        # Arch22 short sequences keep the FP32 coefficients and the
        # complete V vector resident across all state slices.
        if self.arch35 or task.length > window or offset == 0:
            inputs = self.operands(task, rows, offset == start == 0)
            pending = released[-_INPUT_QUEUES:-_INPUT_QUEUES + 1]
            tile = lane.transfer(name + "input", "read", inputs, tuple(pending))
            ops, reductions, special, barriers = _coefficients(p, rows, self.arch35)
            prepared = lane.vector(
                name + "coefficients", ops, reductions=reductions, special=special,
                barriers=barriers, predecessors=(tile,), loaded=True,
            )
            released.append(prepared)
        dot_lanes = p.dk // 2 if p.state_v_first or not self.arch35 else 0
        _, predict, update = p.native_decode_step_work()
        update_ops = (predict + update) * width // p.dv
        update_reductions = _DOTS * dot_lanes * width
        update_barriers = _A5_STATE_BARRIERS if self.arch35 else _A3_STATE_BARRIERS + _DOTS
        for token in range(start, start + rows):
            label = prefix + f"t{token}."
            step_preds = list(ready)
            if len(snapshots) >= profile.state_depth:
                step_preds.append(snapshots[-profile.state_depth])
            if len(outputs) >= profile.attn_depth:
                step_preds.append(outputs[-profile.attn_depth])
            step = lane.vector(
                label + "update", update_ops, reductions=update_reductions,
                barriers=update_barriers, predecessors=tuple(step_preds),
                loaded=bool(ready), recurrence=True,
            )
            if token == 0:
                state_banks.append(step)
            ready = ()
            last = token + 1 == task.length
            if self.indexed or not self.arch35 or last:
                snapshots.append(lane.transfer(label + "checkpoint", "write", (state,), (step,)))
            if not self.arch35 or token + 1 == start + rows:
                count = rows if self.arch35 else 1
                outputs.append(lane.transfer(
                    label + "out", "write", (_Operand("out", width * _B16, count),), (step,),
                ))
        return ready

    def _emit_bulk_windows(
        self, lane: _Lane, task: _Task, prefix: str, width: int, state: _Operand,
        window: int, mid_windows: int,
        snapshots: list[LeafStageSpec], outputs: list[LeafStageSpec],
        released: list[LeafStageSpec],
    ) -> None:
        p, profile = self.geometry, self.profile
        name = prefix + f"windows_bulk{mid_windows}."
        inputs = self.operands(task, window, False)
        input_preds = tuple(released[-_INPUT_QUEUES:-_INPUT_QUEUES + 1])
        lane.transfer(name + "input", "read", inputs, input_preds, repeats=mid_windows)

        aiv_preds: list[LeafStageSpec] = []
        if len(snapshots) >= profile.state_depth:
            aiv_preds.append(snapshots[-profile.state_depth])
        if len(outputs) >= profile.attn_depth:
            aiv_preds.append(outputs[-profile.attn_depth])
        ops, reductions, special, barriers = _coefficients(p, window, self.arch35)
        prepared = lane.vector(
            name + "coefficients", ops, reductions=reductions, special=special,
            barriers=barriers, predecessors=tuple(aiv_preds), loaded=True, repeats=mid_windows,
        )
        released.append(prepared)
        dot_lanes = p.dk // 2 if p.state_v_first or not self.arch35 else 0
        _, predict, update = p.native_decode_step_work()
        step = lane.vector(
            name + "update", (predict + update) * width // p.dv,
            reductions=_DOTS * dot_lanes * width,
            barriers=_A5_STATE_BARRIERS if self.arch35 else _A3_STATE_BARRIERS + _DOTS,
            recurrence=True, repeats=mid_windows * window,
        )

        mte3_preds: tuple[LeafStageSpec, ...] = () if self._can_overlap_stores() else (step,)
        if self.indexed or not self.arch35:
            snapshots.append(lane.transfer(
                name + "checkpoint", "write", (state,), mte3_preds, repeats=mid_windows * window,
            ))
            mte3_preds = ()
        out_count = window if self.arch35 else 1
        out_repeats = mid_windows if self.arch35 else mid_windows * window
        outputs.append(lane.transfer(
            name + "out", "write", (_Operand("out", width * _B16, out_count),), mte3_preds, repeats=out_repeats,
        ))

    def _emit_task(
        self, lane: _Lane, index: int, task: _Task, window: int,
        snapshots: list[LeafStageSpec], outputs: list[LeafStageSpec],
        released: list[LeafStageSpec], state_banks: list[LeafStageSpec],
    ) -> None:
        p, profile = self.geometry, self.profile
        num_windows = ceil(task.length / window)
        for offset in range(0, p.dv, profile.step):
            prefix = f"task{index}.v{offset}."
            width = min(profile.step, p.dv - offset)
            state = self._state_operand(width)
            ready: tuple[LeafStageSpec, ...] = ()
            if task.seeded:
                # State queue fronts can be prefetched. A VF cannot release
                # its current source until the next updated bank is ready.
                pending = state_banks[-_INPUT_QUEUES:-_INPUT_QUEUES + 1]
                loaded = lane.transfer(prefix + "state_load", "read", (state,), tuple(pending))
                ready = (loaded,)
            if num_windows < _MIN_WINDOW_FOLD_RUN:
                for start in range(0, task.length, window):
                    rows = min(window, task.length - start)
                    ready = self._emit_window(
                        lane, task, prefix, offset, width, state, start, rows, window,
                        ready, snapshots, outputs, released, state_banks,
                    )
            else:
                ready = self._emit_window(
                    lane, task, prefix, offset, width, state, 0, window, window,
                    ready, snapshots, outputs, released, state_banks,
                )
                self._emit_bulk_windows(
                    lane, task, prefix, width, state, window, num_windows - _WINDOW_BOUNDARY_REPS,
                    snapshots, outputs, released,
                )
                last_start = (num_windows - 1) * window
                self._emit_window(
                    lane, task, prefix, offset, width, state, last_start, task.length - last_start, window,
                    ready, snapshots, outputs, released, state_banks,
                )

    def _slice_groups(
        self, task: _Task, slices: tuple[tuple[int, int], ...], window: int,
    ) -> tuple[dict[int, int], dict[tuple[int, tuple[_Operand, ...]], int], dict[int, int]]:
        full_windows, tail_rows = divmod(task.length, window)
        width_counts: dict[int, int] = {}
        input_groups: dict[tuple[int, tuple[_Operand, ...]], int] = {}
        coeff_groups: dict[int, int] = {}
        for offset, width in slices:
            width_counts[width] = width_counts.get(width, 0) + 1
            if not (self.arch35 or task.length > window or offset == 0):
                continue
            first_rows = window if full_windows else tail_rows
            first_key = (first_rows, self.operands(task, first_rows, offset == 0))
            input_groups[first_key] = input_groups.get(first_key, 0) + 1
            coeff_groups[first_rows] = coeff_groups.get(first_rows, 0) + 1
            rem_full = full_windows - int(full_windows > 0)
            if rem_full:
                full_key = (window, self.operands(task, window, False))
                input_groups[full_key] = input_groups.get(full_key, 0) + rem_full
                coeff_groups[window] = coeff_groups.get(window, 0) + rem_full
            if full_windows and tail_rows:
                tail_key = (tail_rows, self.operands(task, tail_rows, False))
                input_groups[tail_key] = input_groups.get(tail_key, 0) + 1
                coeff_groups[tail_rows] = coeff_groups.get(tail_rows, 0) + 1
        return width_counts, input_groups, coeff_groups

    def _emit_bulk_mte2(
        self, lane: _Lane, prefix: str, task: _Task, count: int,
        width_counts: dict[int, int], input_groups: dict[tuple[int, tuple[_Operand, ...]], int],
        preds: tuple[LeafStageSpec, ...],
    ) -> LeafStageSpec | None:
        last_stage: LeafStageSpec | None = None
        if task.seeded:
            for width, slice_count in width_counts.items():
                last_stage = lane.transfer(
                    f"{prefix}w{width}.state_load", "read", (self._state_operand(width),),
                    preds, repeats=count * slice_count,
                )
                preds = ()
        for ordinal, ((rows, inputs), win_count) in enumerate(input_groups.items()):
            last_stage = lane.transfer(
                f"{prefix}r{rows}_{ordinal}.input", "read", inputs,
                preds, repeats=count * win_count,
            )
            preds = ()
        return last_stage

    def _emit_bulk_aiv(
        self, lane: _Lane, prefix: str, task: _Task, count: int,
        width_counts: dict[int, int], coeff_groups: dict[int, int],
        preds: tuple[LeafStageSpec, ...],
    ) -> tuple[LeafStageSpec | None, LeafStageSpec | None]:
        p = self.geometry
        last_coeff: LeafStageSpec | None = None
        for rows, win_count in coeff_groups.items():
            ops, reductions, special, barriers = _coefficients(p, rows, self.arch35)
            last_coeff = lane.vector(
                f"{prefix}r{rows}.coefficients", ops, reductions=reductions, special=special,
                barriers=barriers, predecessors=preds, loaded=True, repeats=count * win_count,
            )
            preds = ()
        dot_lanes = p.dk // 2 if p.state_v_first or not self.arch35 else 0
        _, predict, update = p.native_decode_step_work()
        update_barriers = _A5_STATE_BARRIERS if self.arch35 else _A3_STATE_BARRIERS + _DOTS
        last_update: LeafStageSpec | None = None
        for width, slice_count in width_counts.items():
            update_ops = (predict + update) * width // p.dv
            update_reductions = _DOTS * dot_lanes * width
            if task.seeded and task.length > 1:
                lane.vector(
                    f"{prefix}w{width}.t0.update", update_ops, reductions=update_reductions,
                    barriers=update_barriers, predecessors=preds,
                    loaded=True, recurrence=True, repeats=count * slice_count,
                )
                preds = ()
                last_update = lane.vector(
                    f"{prefix}w{width}.tn.update", update_ops, reductions=update_reductions,
                    barriers=update_barriers, loaded=False, recurrence=True,
                    repeats=count * slice_count * (task.length - 1),
                )
            else:
                last_update = lane.vector(
                    f"{prefix}w{width}.update", update_ops, reductions=update_reductions,
                    barriers=update_barriers, predecessors=preds,
                    loaded=task.seeded, recurrence=True, repeats=count * slice_count * task.length,
                )
                preds = ()
        return last_coeff, last_update

    def _emit_bulk_tasks(
        self, lane: _Lane, start_index: int, task: _Task, count: int, window: int,
        snapshots: list[LeafStageSpec], outputs: list[LeafStageSpec],
        released: list[LeafStageSpec], state_banks: list[LeafStageSpec],
    ) -> None:
        p, profile = self.geometry, self.profile
        prefix = f"task{start_index}_bulk{count}."
        slices = tuple((offset, min(profile.step, p.dv - offset)) for offset in range(0, p.dv, profile.step))
        all_widths, all_inputs, all_coeffs = self._slice_groups(task, slices, window)
        mte2_preds = tuple((
            *state_banks[-_INPUT_QUEUES:-_INPUT_QUEUES + 1],
            *released[-_INPUT_QUEUES:-_INPUT_QUEUES + 1],
        ))
        aiv_init: list[LeafStageSpec] = []
        if len(snapshots) >= profile.state_depth:
            aiv_init.append(snapshots[-profile.state_depth])
        if len(outputs) >= profile.attn_depth:
            aiv_init.append(outputs[-profile.attn_depth])

        self._emit_bulk_mte2(lane, prefix, task, count, all_widths, all_inputs, mte2_preds)
        last_coeff, last_update = self._emit_bulk_aiv(
            lane, prefix, task, count, all_widths, all_coeffs, tuple(aiv_init),
        )
        if last_coeff is not None:
            released.append(last_coeff)
        if last_update is not None:
            state_banks.append(last_update)

        # Steady-state MTE3 stores (state checkpoints + outputs).
        mte3_preds: tuple[LeafStageSpec, ...] = (
            () if self._can_overlap_stores() or last_update is None else (last_update,)
        )
        full_windows, tail_rows = divmod(task.length, window)
        ckpts_per_slice = task.length if self.indexed or not self.arch35 else 1
        last_ckpt: LeafStageSpec | None = None
        for width, slice_count in all_widths.items():
            last_ckpt = lane.transfer(
                f"{prefix}w{width}.checkpoint", "write", (self._state_operand(width),),
                mte3_preds, repeats=count * slice_count * ckpts_per_slice,
            )
            mte3_preds = ()
        if last_ckpt is not None:
            snapshots.append(last_ckpt)

        last_out: LeafStageSpec | None = None
        for width, slice_count in all_widths.items():
            if not self.arch35:
                last_out = lane.transfer(
                    f"{prefix}w{width}.out", "write", (_Operand("out", width * _B16, 1),),
                    mte3_preds, repeats=count * slice_count * task.length,
                )
                mte3_preds = ()
            else:
                if full_windows:
                    last_out = lane.transfer(
                        f"{prefix}w{width}.full.out", "write", (_Operand("out", width * _B16, window),),
                        mte3_preds, repeats=count * slice_count * full_windows,
                    )
                    mte3_preds = ()
                if tail_rows:
                    last_out = lane.transfer(
                        f"{prefix}w{width}.tail.out", "write", (_Operand("out", width * _B16, tail_rows),),
                        mte3_preds, repeats=count * slice_count,
                    )
                    mte3_preds = ()
        if last_out is not None:
            outputs.append(last_out)

    def scan(
        self, lane: _Lane, jobs: tuple[_Task, ...], *,
        pace_ms: float = 0.0, allow_task_fold: bool = True,
    ) -> None:
        window = _A5_WINDOW if self.arch35 else _A3_WINDOW
        snapshots: list[LeafStageSpec] = []
        outputs: list[LeafStageSpec] = []
        released: list[LeafStageSpec] = []
        state_banks: list[LeafStageSpec] = []

        index = 0
        total = len(jobs)
        while index < total:
            task = jobs[index]
            end = index + 1
            while end < total and jobs[end] == task:
                end += 1
            run_len = end - index
            if not allow_task_fold or run_len < _MIN_FOLD_RUN:
                for pos in range(index, end):
                    self._emit_task(lane, pos, task, window, snapshots, outputs, released, state_banks)
            else:
                for pos in range(index, index + _PROLOGUE_REPS):
                    self._emit_task(lane, pos, task, window, snapshots, outputs, released, state_banks)
                self._emit_bulk_tasks(
                    lane, index + _PROLOGUE_REPS, task, run_len - _BOUNDARY_REPS, window,
                    snapshots, outputs, released, state_banks,
                )
                self._emit_task(lane, end - 1, task, window, snapshots, outputs, released, state_banks)
            index = end
        if pace_ms > 0.0:
            lane.stages.append(LeafStageSpec(
                lane.prefix + "recurrence_pace", stream_id=lane.op.stream_id,
                latency_ms=pace_ms, keep_empty=True, stage_role=StageRole.SYNC,
            ))


def _foldable_runs(jobs: tuple[_Task, ...]) -> list[tuple[int, _Task, int]]:
    runs: list[tuple[int, _Task, int]] = []
    index = 0
    total = len(jobs)
    while index < total:
        task = jobs[index]
        end = index + 1
        while end < total and jobs[end] == task:
            end += 1
        run_len = end - index
        if run_len >= _MIN_FOLD_RUN:
            runs.append((index, task, run_len - _BOUNDARY_REPS))
        index = end
    return runs


def _geometry_segments(jobs: tuple[_Task, ...]) -> list[tuple[_Task, int]]:
    """Collapse beta-pack flags within identical (length, seeded) runs for timing calibration."""
    segments: list[tuple[_Task, int]] = []
    index = 0
    total = len(jobs)
    while index < total:
        length = jobs[index].length
        seeded = jobs[index].seeded
        end = index + 1
        while end < total and jobs[end].length == length and jobs[end].seeded == seeded:
            end += 1
        # Use the steady-state task descriptor (last in the canonicalized segment).
        segments.append((jobs[end - 1], end - index))
        index = end
    return segments


def _calibrate_paces(
    cohorts: tuple[tuple[tuple[_Task, ...], tuple[int, ...]], ...],
    op: PhysicalKernelOp, run: _Run, rates: _Services, hw: ResolvedHardwareEnv,
    active_aivs: int,
) -> dict[int, float]:
    """Derive exact per-cohort makespan from t=0 via bounded calibration samples."""
    if not any(_foldable_runs(jobs) for jobs, _ in cohorts):
        return {}
    arch = hw.microarch.value
    owners_by_cohort = {ordinal: owners for ordinal, (_, owners) in enumerate(cohorts)}
    jobs_by_cohort = {ordinal: jobs for ordinal, (jobs, _) in enumerate(cohorts)}
    segments_by_cohort = {ordinal: _geometry_segments(jobs) for ordinal, (jobs, _) in enumerate(cohorts)}

    def build_sample(active_jobs: dict[int, tuple[_Task, ...]]) -> tuple[list[LeafStageSpec], list[SyncEdge]]:
        sample_stages: list[LeafStageSpec] = []
        sample_edges: list[SyncEdge] = []
        for ordinal, sample_jobs in active_jobs.items():
            lane = _Lane(
                op, owners_by_cohort[ordinal], active_aivs, f"c{ordinal}.", rates, hw,
                arch.hbm_burst_granule_bytes, arch.l2_sector_bytes,
            )
            run.scan(lane, sample_jobs, allow_task_fold=False)
            sample_stages.extend(lane.stages)
            sample_edges.extend(lane.edges)
        return sample_stages, sample_edges

    return calibrate_cohort_paces(jobs_by_cohort, segments_by_cohort, build_sample, hw)


def recurrent_schedule(
    op: PhysicalKernelOp, spec: RecurrentKernelSpec, hw: ResolvedHardwareEnv, stream: StreamOverlapContract,
    params: KdaParams,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...], int]:
    """Build independent per-owner dependency chains for a native KDA invocation."""
    arch = hw.microarch.value
    units = stream.aiv_core_partition or tuple(range(arch.aiv_count))
    arch35 = hw.soc_arch == "A5"
    state_bytes = int(dtype_bytes(spec.state_dtype))
    profile = _profile(params, state_bytes, arch.ub_bytes, arch35)
    rates = _Services.bind(hw, arch35)
    # A target verification without RecoverSSM uses a transient slot for
    # every candidate, even before the packed index port is projected.
    verify = (spec.speculative.present and spec.speculative.value.step_role == StepRole.TARGET_VERIFY.value
              and not spec.speculative.value.recover_ssm_enabled)
    indexed = verify or bool(spec.cache_indices) or any(p.port_name == OperandName.SSM_STATE_INDICES.value for p in op.input_ports)
    run = _Run(params, state_bytes, arch35, indexed, profile)
    cohorts = tuple(_cohorts(spec, params, units, arch35).items())
    active_aivs = sum(len(owners) for _, owners in cohorts)
    paces = _calibrate_paces(cohorts, op, run, rates, hw, active_aivs)
    stages: list[LeafStageSpec] = []
    edges: list[SyncEdge] = []
    for ordinal, (jobs, owners) in enumerate(cohorts):
        lane = _Lane(
            op, owners, active_aivs, f"grid{ordinal}.", rates, hw,
            arch.hbm_burst_granule_bytes, arch.l2_sector_bytes,
        )
        pace_ms = 0.0
        if ordinal in paces:
            pace_ms = paces[ordinal]
        run.scan(lane, jobs, pace_ms=pace_ms)
        stages.extend(lane.stages)
        edges.extend(lane.edges)
    return tuple(stages), tuple(edges), profile.ub
