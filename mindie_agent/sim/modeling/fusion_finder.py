# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Find and replay exclusive, physically identified inter-kernel transfers.

[Role] Intersect logical SSA use, physical port identity and exact leaf traffic.
[Invariants] Rewriting a transfer cannot change compute, scale planes, persistent
  state or collective edges. A saved byte must also disappear from settled DRAM.
[Timeouts & Locks] Linear candidate discovery with a user-bounded replay count.
[Side-Effect Policy] Original kernels and programs remain frozen.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import ceil
from typing import Literal, TypeVar

from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import (
    DieMicroarchSpec,
    DTypeCode,
    KernelId,
    OccurrenceKey,
    PortName,
)
from mindie_agent.sim.ir.comparison import ResidentEdge, ResidentReplay
from mindie_agent.sim.ir.leaf_linkage import StorageFormat, TensorPortContract
from mindie_agent.sim.ir.leaf_program import (
    DirectionalHbmAccess,
    LeafExecutionProgram,
    LeafStageSpec,
    PipeWorkTerm,
    ResourceWorkTerms,
)
from mindie_agent.sim.ir.modeling_contracts import FusedLeafProgram
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.operators.matrix.dense_leaf import l0c_to_ub_legal
from mindie_agent.sim.prediction.runtime.execution_trace import RecordedLeaf
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.sweep.mapreduce import (
    MIN_GRANTED_WORKERS,
    map_ordered,
    resolve_parallel_workers,
)

from .contracts import FusionOpportunity, MegaKernelFeasibilityProof, ModelingExecution
from .opportunity_engine import ModelingReplay, kernel_id

_Direction = Literal["read", "write"]
_Peaks = tuple[tuple[str, int, int], ...]


@dataclass(frozen=True, slots=True)
class FusionSearch:
    opportunities: tuple[FusionOpportunity, ...]
    candidates: int
    evaluated: int


@dataclass(frozen=True, slots=True)
class _Transfer:
    port: str
    direction: _Direction
    pipe: str
    owners: tuple[int, ...]
    dram: int
    aligned: int
    hits: int
    misses: int
    logical: int
    explicit_owners: bool


@dataclass(frozen=True, slots=True)
class _Pair:
    program: FusedLeafProgram
    ids: tuple[KernelId, KernelId]
    peaks: _Peaks
    layout: StorageFormat
    route: Literal["ub", "fixpipe_ub", "ub_l1"]
    traffic: int
    consumer_port: str
    dtype: DTypeCode
    logical_shape: tuple[int, ...]


def _matches(access: DirectionalHbmAccess, direction: _Direction, name: str) -> bool:
    if access.direction != direction:
        return False
    if access.access_identity.present:
        return access.access_identity.value.port_name.value == name
    return access.operand_port.present and access.operand_port.value.value == name


def _transfer(
    leaf: LeafExecutionProgram, port: TensorPortContract, direction: _Direction, arch: DieMicroarchSpec,
) -> _Transfer | None:
    hits: list[tuple[DirectionalHbmAccess, int]] = []
    explicit = True
    routes: set[tuple[str, tuple[int, ...]]] = set()
    for stage, count in leaf.stage_runs():
        for access in stage.hbm_accesses:
            if not _matches(access, direction, port.port_name):
                continue
            if access.die != leaf.occurrence_key[2] or access.l2_bypass or stage.cohort.present:
                return None
            if stage.deliveries or any(term.pipe in {
                "mte3_ub_gm", "mte2_aic_l2", "mte2_aic_dram", "mte2_aiv_l2", "mte2_aiv_dram",
            } for term in stage.work.extended):
                return None
            owners = tuple(sorted({i for term in stage.placement if term.pipe == access.copy_pipe for i in term.units}))
            capacity = arch.aic_count if access.copy_pipe in {"fixpipe", "mte2_aic"} else arch.aiv_count
            explicit &= bool(owners)
            routes.add((access.copy_pipe, owners or tuple(range(capacity))))
            hits.append((access, count))
    if len(routes) != 1:
        return None
    pipe, units = routes.pop()
    logical = sum(a.logical_bytes * count for a, count in hits)
    if logical != port.physical_bytes or not logical:
        # A repeated panel broadcast needs a mapping from each tile to its
        # consumer cores. Byte counts alone cannot establish that mapping.
        return None
    return _Transfer(
        port.port_name, direction, pipe, units,
        round(sum(a.dram_service_bytes * count for a, count in hits)),
        sum(a.aligned_bytes * count for a, count in hits),
        sum(a.hit_bytes * count for a, count in hits),
        sum(a.miss_bytes * count for a, count in hits), logical, explicit,
    )


_Amount = TypeVar("_Amount", int, float)


def _subtract(amount: _Amount, part: int) -> _Amount:
    # Some leaves express the entire copy in DirectionalHbmAccess. Their
    # scalar work is empty, so there is no second debit to remove.
    return amount - min(amount, part)


def _remove_work(
    work: ResourceWorkTerms, transfer: _Transfer, aligned: int, dram: int, *, bridge: bool, stage: bool,
) -> ResourceWorkTerms:
    terms = work.extended
    if bridge:
        terms = (*terms, PipeWorkTerm("mte3_ub_l1", aligned, "bytes"))
    # Fixpipe is still required to deliver a matrix output to UB.
    fixpipe = work.fixpipe_bytes
    if transfer.pipe == "fixpipe" and stage and not fixpipe:
        fixpipe = aligned
    return replace(
        work, extended=terms, fixpipe_bytes=fixpipe,
        hbm_read_bytes=_subtract(work.hbm_read_bytes, dram) if transfer.direction == "read" else work.hbm_read_bytes,
        hbm_write_bytes=_subtract(work.hbm_write_bytes, dram) if transfer.direction == "write" else work.hbm_write_bytes,
        mte2_aic_bytes=_subtract(work.mte2_aic_bytes, aligned) if transfer.pipe == "mte2_aic" else work.mte2_aic_bytes,
        mte2_aiv_bytes=_subtract(work.mte2_aiv_bytes, aligned) if transfer.pipe == "mte2_aiv" else work.mte2_aiv_bytes,
        mte3_bytes=_subtract(work.mte3_bytes, aligned) if transfer.pipe == "mte3" else work.mte3_bytes,
    )


def _resident_leaf(leaf: LeafExecutionProgram, transfer: _Transfer, *, bridge: bool = False) -> LeafExecutionProgram:
    def project(stage: LeafStageSpec) -> LeafStageSpec:
        removed = tuple(a for a in stage.hbm_accesses if _matches(a, transfer.direction, transfer.port))
        if not removed:
            return stage
        residual = tuple(a for a in stage.hbm_accesses if not _matches(a, transfer.direction, transfer.port))
        aligned = sum(a.aligned_bytes for a in removed)
        dram = round(sum(a.dram_service_bytes for a in removed))
        work = _remove_work(stage.work, transfer, aligned, dram, bridge=bridge, stage=True)
        return replace(stage, work=work, hbm_accesses=residual, keep_empty=True)

    memory = leaf.memory_delta
    adjusted = replace(
        memory,
        hbm_read_bytes=_subtract(memory.hbm_read_bytes, transfer.dram) if transfer.direction == "read"
        else memory.hbm_read_bytes,
        hbm_write_bytes=_subtract(memory.hbm_write_bytes, transfer.dram) if transfer.direction == "write"
        else memory.hbm_write_bytes,
        l2_hit_bytes=_subtract(memory.l2_hit_bytes, transfer.hits),
        l2_miss_bytes=_subtract(memory.l2_miss_bytes, transfer.misses),
    )
    work = _remove_work(leaf.total_work, transfer, transfer.aligned, transfer.dram, bridge=bridge, stage=False)
    return replace(CanonicalOriginSpine.map_leaf_stages(leaf, project), memory_delta=adjusted, total_work=work)


def _peaks(
    execution: ModelingExecution, arch: DieMicroarchSpec, program: FusedLeafProgram,
) -> _Peaks:
    limits = {
        "ub": arch.ub_bytes, "l1": arch.l1_bytes, "l0a": arch.l0a_bytes,
        "l0b": arch.l0b_bytes, "l0c": arch.l0c_bytes,
    }
    used: Counter[str] = Counter()
    simt = False
    for phase in (program.producer, program.consumer):
        delta = phase.memory_delta
        peak = {
            "ub": delta.ub_peak_bytes, "l1": delta.l1_peak_bytes, "l0a": delta.l0a_peak_bytes,
            "l0b": delta.l0b_peak_bytes, "l0c": delta.l0c_peak_bytes,
        }
        acquisitions: Counter[tuple[str, int]] = Counter()
        for stage, count in phase.stage_runs():
            simt |= any(t.pipe == "simt_ops" and t.amount > 0 for t in stage.work.extended)
            for allocation in stage.allocations:
                if allocation.action == "acquire" and allocation.pool in limits:
                    for unit in allocation.units:
                        acquisitions[allocation.pool, unit] += count * allocation.size_bytes
        for (pool, _), size in acquisitions.items():
            peak[pool] = max(peak[pool], size)
        for pool in limits:
            used[pool] = max(used[pool], peak[pool])
    if simt:
        carveout = execution.primitive_table.cell("P11_simt").parameters.get("simt_ub_carveout_bytes")
        if not arch.simt_supported or type(carveout) is not int or carveout < 0:
            return ()
        limits["ub"] -= carveout
    used["ub"] += program.resident_bytes
    if program.l1_units:
        used["l1"] += program.resident_bytes
    if any(used[pool] > limit for pool, limit in limits.items()):
        return ()
    return tuple((pool, used[pool], limit) for pool, limit in limits.items())


def _fixpipe_handoff(
    writer: PhysicalKernelOp, producer: LeafExecutionProgram, reader: LeafExecutionProgram,
    store: _Transfer, load: _Transfer, arch: DieMicroarchSpec,
) -> bool:
    """Validate the same NZ2DN and paired-owner contract as the matrix provider.

    The scalar gate of a shared expert is a useful counterexample. A single
    Cube owner alongside a single AIV is insufficient for this transfer.
    """
    spec = writer.spec
    if (not arch.has_l0c_to_ub or store.pipe != "fixpipe" or load.pipe != "mte2_aiv"
            or not store.explicit_owners or not load.explicit_owners
            or spec.kind != "matrix" or spec.variant != "dense_gemm" or spec.grouped.present
            or spec.mx_quant.present or spec.batch_groups != 1 or spec.split_k != 1
            or not producer.shipping_tiling.present or producer.family != "matrix"
            or reader.family != "vector"):
        return False
    tiling = producer.shipping_tiling.value
    # No implicit tail redistribution, cross-core gather or silent conversion
    # of a standalone CUBE launch into a mixed kernel.
    if (not tiling.evidence_ref or tiling.active_cores != len(store.owners)
            or max(store.owners) >= arch.aic_count or max(load.owners) >= arch.aiv_count
            or min(tiling.tile_m, tiling.tile_n) <= 0 or spec.m % tiling.tile_m or spec.n % tiling.tile_n):
        return False
    paired = tuple(unit for owner in store.owners for unit in (2 * owner, 2 * owner + 1))
    return l0c_to_ub_legal(
        tile_m=tiling.tile_m, tile_n=tiling.tile_n, output_dtype=spec.output_dtype,
        output_tile_ub_bytes=ceil(tiling.tile_m * tiling.tile_n * dtype_bytes(spec.output_dtype)),
        available_ub_bytes=arch.ub_bytes - arch.simt_ub_carveout_bytes - max(
            producer.memory_delta.ub_peak_bytes, reader.memory_delta.ub_peak_bytes,
        ),
        split_k=tiling.split_k,
        paired_mix=paired == load.owners and "paired_mix" in writer.abi_binding.active_feature_flags,
        inline_gm_post_ops=int(spec.has_bias),
    )


def _pair(
    execution: ModelingExecution, arch: DieMicroarchSpec, recorded: Mapping[OccurrenceKey, RecordedLeaf],
    writer: PhysicalKernelOp, reader: PhysicalKernelOp, output: TensorPortContract, operand: TensorPortContract,
) -> _Pair | None:
    left, right = recorded[writer.occurrence_key], recorded[reader.occurrence_key]
    if (output.physical_bytes != operand.physical_bytes or output.logical_shape != operand.logical_shape
            or output.physical_shape != operand.physical_shape or output.storage_format != operand.storage_format
            or output.dtype != operand.dtype or output.scale_bytes or operand.scale_bytes
            or operand.onchip_ub_resident or output.onchip_ub_resident):
        return None
    for leaf in (left.program, right.program):
        capture = leaf.lineage.capture
        if (leaf.native_peer.present or leaf.total_work.aicpu_ms or capture.requires_d2h_sync
                or capture.requires_mutable_task_update or capture.mutates_host_visible_state):
            return None
    store = _transfer(left.program, output, "write", arch)
    load = _transfer(right.program, operand, "read", arch)
    if not store or not load:
        return None
    route: Literal["ub", "fixpipe_ub", "ub_l1"]
    l1_units: tuple[int, ...] = ()
    if store.pipe == "mte3" and load.pipe == "mte2_aiv" and store.owners == load.owners:
        route, units = "ub", store.owners
    elif _fixpipe_handoff(writer, left.program, right.program, store, load, arch):
        route, units = "fixpipe_ub", load.owners
    elif (store.pipe == "mte3" and load.pipe == "mte2_aic" and arch.has_ub_to_l1
          and arch.pipe_rate_contract("mte3_ub_l1").present
          and store.owners == tuple(range(arch.aiv_count)) and load.owners == tuple(range(arch.aic_count))):
        route, units, l1_units = "ub_l1", store.owners, load.owners
    else:
        return None
    phases = FusedLeafProgram(
        _resident_leaf(left.program, store, bridge=route == "ub_l1"), _resident_leaf(right.program, load),
        PortName(output.port_name), max(store.aligned, load.aligned), units, l1_units,
    )
    peaks = _peaks(execution, arch, phases)
    traffic = min(left.dram_write_bytes, store.dram) + min(right.dram_read_bytes, load.dram)
    if not peaks or not traffic:
        return None
    return _Pair(
        phases, (kernel_id(writer), kernel_id(reader)), peaks, output.storage_format, route, traffic,
        operand.port_name, output.dtype, output.logical_shape,
    )


def _priority(pair: _Pair) -> tuple[int, str, str]:
    return -pair.traffic, pair.ids[0].value, pair.ids[1].value


def _discover(execution: ModelingExecution, replay: ModelingReplay) -> tuple[_Pair, ...]:
    replay.validate(execution)
    plan, graph = replay.plan, replay.logical_graph
    if not plan.hardware_env.microarch.present:
        return ()
    arch = plan.hardware_env.microarch.value
    records = {leaf.program.occurrence_key: leaf for leaf in execution.trace.leaves}
    boundaries = set(graph.boundary_roots)
    consumers: defaultdict[tuple[int, str], set[str]] = defaultdict(set)
    for replica, nodes in graph.nodes_by_rank:
        for node in nodes:
            for source in node.data_deps:
                consumers[replica, source].add(node.op_id)
            for _, source, _ in node.input_producers:
                consumers[replica, source].add(node.op_id)
    segments = dict(plan.capture_segments)
    declarations = dict(plan.capture_declarations)
    contracted = {key for key, _ in plan.sealed_region_programs}
    directed = {key for key, cut in plan.directed_wire_cuts_us if cut}
    candidates: list[_Pair] = []
    for _, rank in plan.kernels_by_rank:
        uses = Counter(
            (p.producer_op_id, p.producer_port_name) for op in rank for p in op.input_ports if p.producer_op_id
        )
        for writer, reader in zip(rank, rank[1:], strict=False):
            first, second = writer.occurrence_key, reader.occurrence_key
            replica, _, _, producer_id = first
            if (replica != second[0] or first[1] != second[1] or first[2] != second[2]
                    or writer.stream_id != reader.stream_id
                    or first in contracted or second in contracted
                    or writer.hccl_group.present or reader.hccl_group.present
                    or writer.capture_mode != reader.capture_mode or segments.get(first) != segments.get(second)
                    or producer_id not in reader.data_deps or first not in records or second not in records):
                continue
            keys = ((replica, first[3]), (replica, second[3]))
            if any(k in directed or (k in declarations and declarations[k].synchronizes_host) for k in keys):
                continue
            # A physical edge must also be an exclusive logical use. Public
            # results and state publications remain live beyond this pair.
            producer_ids = set(writer.source_logical_ids)
            reader_ids = set(reader.source_logical_ids)
            if not producer_ids or not reader_ids or any((replica, i) in boundaries for i in producer_ids):
                continue
            logical_users = {dst for i in producer_ids for dst in consumers[replica, i]} - producer_ids
            if not logical_users or not logical_users <= reader_ids:
                continue
            for operand in reader.input_ports:
                if (operand.producer_op_id != producer_id or uses[producer_id, operand.producer_port_name] != 1
                        or sum(p.port_name == operand.port_name for p in reader.input_ports) != 1):
                    continue
                output = next((p for p in writer.output_ports if p.port_name == operand.producer_port_name), None)
                if output is None:
                    continue
                pair = _pair(execution, arch, records, writer, reader, output, operand)
                if pair is not None:
                    candidates.append(pair)
    return tuple(sorted(candidates, key=_priority))


def _proof(
    replay: ModelingReplay, pair: _Pair, saved: int,
) -> MegaKernelFeasibilityProof:
    topology = replay.logical_graph.parallel
    active = f"tp={topology.tp},pp={topology.pp},ep={topology.ep}"
    pools = {name: (used, limit) for name, used, limit in pair.peaks}
    buffered = any(
        phase.double_buffer.present and phase.double_buffer.value.buffer_slots >= 2
        for phase in (pair.program.producer, pair.program.consumer)
    )
    return MegaKernelFeasibilityProof(
        pipeline_sram_fits=True, l1_peak_bytes=pools["l1"][0], l1_budget_bytes=pools["l1"][1],
        ub_peak_bytes=pools["ub"][0], ub_budget_bytes=pools["ub"][1],
        double_buffered=buffered, parallelism_safe=True, active_parallelism=active,
        respected_collective_boundaries=(), varlen_seqlen_safe=True, supported_layouts=(pair.layout,),
        eliminated_intermediate_hbm_bytes=saved, blocking_reasons=(), pool_peaks=pair.peaks,
    )


def _total_dram(leaves: tuple[RecordedLeaf, ...]) -> int:
    return sum(item.dram_read_bytes + item.dram_write_bytes for item in leaves)


def _settled_port_dram(
    plan: PhysicalKernelPlan,
) -> Mapping[tuple[OccurrenceKey, _Direction, str], int]:
    captured: list[Mapping[tuple[OccurrenceKey, _Direction, str], int]] = []
    CanonicalOriginSpine.replay_resident_phases(
        plan, (), settled_ports_observer=Slot.of(captured.append),
    )
    return captured[0]


def _settled_edge_dram(
    settled: Mapping[tuple[OccurrenceKey, _Direction, str], int],
    occurrence: OccurrenceKey,
    direction: _Direction,
    port: str,
) -> int:
    key = (occurrence, direction, port)
    if key not in settled:
        return 0
    return settled[key]


def replay_disjoint_fusions(execution: ModelingExecution, replay: ModelingReplay) -> Slot[ResidentReplay]:
    """Replay one jointly executable set. Preserve the sign including cache displacement."""
    picked: list[_Pair] = []
    used: set[KernelId] = set()
    for pair in _discover(execution, replay):
        if used.isdisjoint(pair.ids):
            picked.append(pair)
            used.update(pair.ids)
    if not picked:
        return Slot.empty()
    def producer_id(pair: _Pair) -> str:
        return pair.ids[0].value

    picked.sort(key=producer_id)
    span, leaves = CanonicalOriginSpine.replay_resident_phases(replay.plan, tuple(pair.program for pair in picked))
    before = {leaf.program.occurrence_key: leaf for leaf in execution.trace.leaves}
    after = {leaf.program.occurrence_key: leaf for leaf in leaves}
    edges: list[ResidentEdge] = []
    private = 0
    settled: Mapping[tuple[OccurrenceKey, _Direction, str], int] | None = None
    for pair in picked:
        first, last = pair.program.producer.occurrence_key, pair.program.consumer.occurrence_key
        write_drop = max(0, before[first].dram_write_bytes - after[first].dram_write_bytes)
        read_drop = max(0, before[last].dram_read_bytes - after[last].dram_read_bytes)
        if write_drop or read_drop:
            if settled is None:
                settled = _settled_port_dram(replay.plan)
            write_cap = _settled_edge_dram(settled, first, "write", pair.program.producer_port.value)
            read_cap = _settled_edge_dram(settled, last, "read", pair.consumer_port)
            private += min(pair.traffic, min(write_cap, write_drop) + min(read_cap, read_drop))
        edges.append(ResidentEdge(
            pair.ids[0].value, pair.ids[1].value, pair.program.producer_port.value,
            pair.route, pair.layout, pair.program.resident_bytes,
            pair.program.units, pair.program.l1_units, Slot.of(pair.dtype), Slot.of(pair.logical_shape),
        ))

    def peak(pool: str) -> int:
        return max((size for pair in picked for name, size, _ in pair.peaks if name == pool), default=0)

    return Slot.of(ResidentReplay(
        execution.trace.span_ns, span, tuple(edges), _total_dram(execution.trace.leaves) - _total_dram(leaves),
        private, peak("ub"), peak("l1"),
    ))


def _replay_fusion_pair(
    task: tuple[PhysicalKernelPlan, FusedLeafProgram],
) -> tuple[int, tuple[RecordedLeaf, ...]]:
    plan, program = task
    return CanonicalOriginSpine.replay_resident_phases(plan, (program,))


def search_fusions(execution: ModelingExecution, replay: ModelingReplay) -> FusionSearch:
    candidates = _discover(execution, replay) if replay.discover else ()
    selected = candidates if replay.max_trials == "unlimited" else candidates[:replay.max_trials]
    baseline = execution.trace.leaves
    before = {leaf.program.occurrence_key: leaf for leaf in baseline}
    total = _total_dram(baseline)
    hits: list[FusionOpportunity] = []
    settled: Mapping[tuple[OccurrenceKey, _Direction, str], int] | None = None
    workers = resolve_parallel_workers(replay.jobs, task_count=len(selected)) if len(selected) > 1 else MIN_GRANTED_WORKERS
    if workers > MIN_GRANTED_WORKERS:
        replayed = map_ordered(
            _replay_fusion_pair,
            tuple((replay.plan, pair.program) for pair in selected),
            granted_workers=workers,
        )
    else:
        replayed = [_replay_fusion_pair((replay.plan, pair.program)) for pair in selected]
    for pair, (span, leaves) in zip(selected, replayed, strict=True):
        if span >= execution.trace.span_ns:
            continue
        after = {leaf.program.occurrence_key: leaf for leaf in leaves}
        writer = pair.program.producer.occurrence_key
        reader = pair.program.consumer.occurrence_key
        write_delta = before[writer].dram_write_bytes - after[writer].dram_write_bytes
        read_delta = before[reader].dram_read_bytes - after[reader].dram_read_bytes
        raw_local = write_delta + read_delta
        total_drop = total - _total_dram(leaves)
        if total_drop <= 0 or raw_local <= 0:
            continue
        if settled is None:
            settled = _settled_port_dram(replay.plan)
        write_cap = _settled_edge_dram(settled, writer, "write", pair.program.producer_port.value)
        read_cap = _settled_edge_dram(settled, reader, "read", pair.consumer_port)
        # Elimination may free cache space for another request. Do not
        # attribute its improvement to the private tensor's own transfer.
        edge_local = min(write_cap, max(0, write_delta)) + min(read_cap, max(0, read_delta))
        saved = min(pair.traffic, raw_local, edge_local, total_drop)
        if saved <= 0:
            continue
        hits.append(FusionOpportunity(
            pair.ids, execution.trace.span_ns, span, 1,
            "K1" if pair.route == "ub" else "K2" if pair.route == "fixpipe_ub" else "K3",
            _proof(replay, pair, saved),
        ))

    def cost(item: FusionOpportunity) -> int:
        return item.after_ns

    return FusionSearch(tuple(sorted(hits, key=cost)), len(candidates), len(selected))
