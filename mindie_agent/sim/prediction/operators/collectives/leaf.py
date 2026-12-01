# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.


"""Typed collective schedules and directional resource accounting."""

from dataclasses import dataclass
from itertools import accumulate
from math import isfinite

from mindie_agent.sim.ir import FabricTierSpec, ResolvedHardwareEnv
from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.ir.leaf_linkage import (
    CaptureAndCalibrationLineage,
    CaptureEligibility,
    StreamOverlapContract,
    TheoreticalLowerBound,
)
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    DeliveryTerm,
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    MemoryFootprintDelta,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, PhysicalKernelOp
from mindie_agent.sim.schema.common import dtype_bytes

_P18 = "P18_hccl_collective_band"


@dataclass(frozen=True, slots=True)
class _Round:
    sent: int
    received: int
    reduced: int
    busiest_pair: int
    busiest_endpoint: int
    wire: int

    def cut(self, tier: FabricTierSpec, rate: float) -> float:
        rate *= tier.rails
        demand = (self.busiest_pair if tier.semantics == "per_pair" else
                  self.wire if tier.semantics == "shared" else self.busiest_endpoint)
        time = demand / (rate * 1_000)
        if tier.switch_capacity_gbps is not None:
            time = max(time, self.wire / (tier.switch_capacity_gbps * 1_000))
        return time


def _element_geometry(dtype: str) -> tuple[int, int, ComputePrecision]:
    width = dtype_bytes(dtype)
    if width == 17 / 32:
        return 17, 32, "fp32"
    if width == 33 / 32:
        return 33, 32, "fp32"
    if width == 0.5:
        return 1, 2, "fp32"
    if dtype in {"bf16", "bfloat16"}:
        return 2, 1, "bf16"
    if dtype in {"fp16", "float16"}:
        return 2, 1, "fp16"
    return int(width), 1, "int8" if dtype in {"int8", "w8a8"} else "fp32"


def _split(size: int, count: int, block: int) -> tuple[int, ...]:
    blocks, tail = divmod(size // block, count)
    return tuple((blocks + (i < tail)) * block for i in range(count))


def _exchange(rows, count: int, rank: int, *, reduce: bool = False) -> _Round:
    send, recv = [0] * count, [0] * count
    pair = 0
    for src, dst, size in rows:
        send[src] += size
        recv[dst] += size
        pair = max(pair, size)
    return _Round(send[rank], recv[rank], recv[rank] if reduce else 0,
                  pair, max(max(send), max(recv)), sum(send))


def _tree(payload: int, count: int, rank: int, *, reduce: bool):
    steps = tuple(1 << bit for bit in range((count - 1).bit_length()))
    for step in steps if reduce else reversed(steps):
        pairs = ((i, i + step) for i in range(0, count - step, 2 * step))
        yield _exchange(((b, a, payload) if reduce else (a, b, payload) for a, b in pairs),
                        count, rank, reduce=reduce)


def _scatter_gather(spec: CollectiveKernelSpec, shards: tuple[int, ...], rank: int, algorithm: str):
    count = len(shards)
    scatter = spec.collective != "allgather"
    gather = spec.collective != "reduce_scatter"
    if algorithm == "ring":
        peak, wire = max(shards), sum(shards)
        if scatter:
            for step in range(count - 1):
                received = shards[(rank - step - 2) % count]
                yield _Round(shards[(rank - step - 1) % count], received, received, peak, peak, wire)
        if gather:
            for step in range(count - 1):
                owner = (rank - step) % count
                yield _Round(shards[owner], shards[(owner - 1) % count], 0, peak, peak, wire)
    elif algorithm == "hd":
        if count & (count - 1):
            raise ValueError("collective_hd_requires_power_of_two")
        offsets = tuple(accumulate(shards, initial=0))
        steps = tuple(1 << bit for bit in range(count.bit_length() - 1))
        for reduce in (True, False):
            if not (scatter if reduce else gather):
                continue
            for step in reversed(steps) if reduce else steps:
                peers = tuple(src ^ step for src in range(count))
                owners = peers if reduce else range(count)
                starts = ((owner // step) * step for owner in owners)
                sizes = (offsets[start + step] - offsets[start] for start in starts)
                rows = ((src, dst, size) for src, (dst, size) in enumerate(zip(peers, sizes, strict=True)))
                yield _exchange(rows, count, rank, reduce=reduce)
    elif algorithm in {"fullmesh", "direct"}:
        peak, total = max(shards), sum(shards)
        own = shards[rank]
        wire = (count - 1) * total
        endpoint = max(total - min(shards), (count - 1) * peak)
        if scatter:
            yield _Round(total - own, (count - 1) * own, (count - 1) * own, peak, endpoint, wire)
        if gather:
            yield _Round((count - 1) * own, total - own, 0, peak, endpoint, wire)
    else:
        raise ValueError(f"collective_algorithm_requires_topology_binding:{algorithm}")


def _rounds(spec: CollectiveKernelSpec, count: int, rank: int, block: int, algorithm: str):
    payload = spec.payload_bytes
    matrix = spec.payload_matrix_bytes
    if matrix:
        if len(matrix) != count or any(len(row) != count for row in matrix):
            raise ValueError("collective_matrix_group_shape_mismatch")
        if any(not isfinite(n) or n < 0 or n != int(n) for row in matrix for n in row):
            raise ValueError("collective_matrix_requires_nonnegative_integer_bytes")
        if any(matrix[i][i] for i in range(count)):
            raise ValueError("collective_matrix_requires_zero_diagonal")
        yield _exchange(((i, j, int(n)) for i, row in enumerate(matrix) for j, n in enumerate(row)), count, rank)
        return
    if spec.collective in {"send", "recv", "direct_peer"}:
        if count != 2:
            raise ValueError("collective_direct_peer_requires_two_endpoints")
        send = payload if spec.collective != "recv" else 0
        recv = payload if spec.collective != "send" else 0
        yield _Round(send, recv, 0, payload, payload, send + recv)
        return
    if spec.collective in {"alltoall", "alltoallv"}:
        if spec.collective == "alltoallv":
            raise ValueError("collective_alltoallv_requires_directed_payload_matrix")
        shards = _split(payload, count, block)
        sent = payload - shards[0]
        yield _Round(sent, sent, 0, max(shards[1:]), sent, count * sent)
        return
    if spec.collective == "broadcast" or algorithm == "nbtree":
        if spec.collective not in {"broadcast", "allreduce"}:
            raise ValueError("collective_tree_requires_broadcast_or_allreduce")
        if spec.collective == "allreduce":
            yield from _tree(payload, count, rank, reduce=True)
        yield from _tree(payload, count, rank, reduce=False)
        return
    shards = (payload,) * count if spec.collective == "allgather" else _split(payload, count, block)
    yield from _scatter_gather(spec, shards, rank, algorithm)


def _fabric(hw: ResolvedHardwareEnv, group: HcclCommGroup) -> FabricTierSpec:
    if hw.fabric is None or group.fabric_tier is None:
        raise ValueError("collective_fabric_tier_required")
    tier = hw.fabric.tier(group.fabric_tier)
    if tier is None:
        raise ValueError(f"collective_fabric_tier_undeclared:{group.fabric_tier}")
    return tier


def _hbm_floor(hw: ResolvedHardwareEnv, read: int, write: int) -> float:
    arch = hw.microarch
    if arch is None:
        return (read + write) / (hw.hbm_peak_gbps * 1_000)
    r, w = read / (arch.hbm_read_gbps * 1_000), write / (arch.hbm_write_gbps * 1_000)
    return max(r + arch.hbm_rw_alpha * w, w + arch.hbm_rw_alpha * r)


@dataclass(frozen=True, slots=True)
class CollectiveLeaf:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        spec: CollectiveKernelSpec = op.spec
        abi, env, group = op.abi_binding, hw.runtime_env, op.hccl_group
        mode = abi.hccl_expansion_mode or (env.hccl_op_expansion_mode if env else
                                           "CCU_SCHED" if hw.soc_arch == "A5" else "AIV")
        if mode in {"CCU_MS", "CCU_SCHED"} and hw.soc_arch != "A5":
            raise ValueError(f"collective_ccu_unsupported:{hw.soc_arch}")
        capture = op.capture_eligibility or CaptureEligibility(
            op.capture_mode != "eager", op.capture_mode, "hccl_collective_call",
        )
        stream = op.stream_overlap or StreamOverlapContract(op.stream_id, "comm_hccl_tp_sp")
        stages, edges = [], []
        link_floor = startup = 0.0
        sent = read = write = vector = 0
        block, elements, precision = _element_geometry(spec.dtype.strip().lower())
        if spec.payload_bytes < 0 or spec.payload_bytes % block:
            raise ValueError("collective_payload_requires_whole_storage_blocks")
        if group is None and (spec.payload_bytes or spec.payload_matrix_bytes or spec.remote_signal_enabled):
            raise ValueError("collective_communicator_required")
        if group is not None and len(group.ranks) > 1:
            tier = _fabric(hw, group)
            rank = group.ranks.index(op.occurrence_key[2])
            service_rate = tier.service_bw_gbps
            if tier.node_rc_ceiling_gbps is not None:
                service_rate = min(service_rate, tier.node_rc_ceiling_gbps / len(group.ranks))
            endpoint_peak = group.effective_rank_peak_gbps or tier.physical_peak_gbps
            endpoint_service = endpoint_peak * service_rate / tier.physical_peak_gbps
            startup = (hw.primitive_band(_P18, "startup_ns", mode=tier.tier) or 0.0) / 1_000
            hop = spec.hop_startup_us or (tier.latency_us + tier.switch_hops * tier.switch_hop_latency_us)
            window = env.effective_buffsize_bytes(spec.comm_axis) if env else spec.chunk_bytes
            if spec.chunk_bytes:
                window = min(window, spec.chunk_bytes) if window else spec.chunk_bytes
            algorithm = spec.algorithm
            if algorithm == "auto":
                algorithm = "fullmesh" if tier.semantics == "per_pair" else "ring"
            for step, phase in enumerate(_rounds(spec, len(group.ranks), rank, block, algorithm)):
                if not phase.wire and not spec.remote_signal_enabled:
                    continue
                chunks = (phase.busiest_pair + window - 1) // window if window else 1
                endpoint_time = max(phase.sent, phase.received) / (endpoint_service * 1_000)
                transit = max(phase.cut(tier, service_rate), endpoint_time) + max(1, chunks) * hop
                link_floor += phase.cut(tier, tier.physical_peak_gbps)
                # Transfers stream through the selected executor. Reduction reads
                # one resident operand per arriving element and writes the result.
                rd, wr = phase.sent + phase.reduced, phase.received
                ops = phase.reduced // block * elements if mode == "AIV" else 0
                work = ResourceWorkTerms(
                    aiv_ops_by_dtype=((precision, ops),) if ops else (),
                    mte2_aiv_bytes=rd if mode == "AIV" else 0,
                    mte3_bytes=wr if mode == "AIV" else 0,
                    hbm_read_bytes=rd, hbm_write_bytes=wr,
                )
                name = f"exchange.{step}"
                if stages:
                    edges.append(SyncEdge(stages[-1].stage_id, name))
                deliveries = tuple(DeliveryTerm(counter, amount) for counter, amount in (
                    ("hccl_tx_bytes", phase.sent), ("hccl_rx_bytes", phase.received),
                ) if amount)
                stages.append(LeafStageSpec(name, work, latency_ms=transit / 1_000,
                                            latency_from_first_service=True, keep_empty=True,
                                            deliveries=deliveries))
                sent += phase.sent or (phase.received if spec.collective == "recv" else 0)
                read += rd
                write += wr
                vector += ops
            if not stages and spec.remote_signal_enabled:
                stages.append(LeafStageSpec("notify", latency_ms=hop / 1_000, keep_empty=True))
        total = ResourceWorkTerms(
            aiv_ops_by_dtype=((precision, vector),) if vector else (),
            mte2_aiv_bytes=read if mode == "AIV" else 0,
            mte3_bytes=write if mode == "AIV" else 0,
            hbm_read_bytes=read, hbm_write_bytes=write, hccl_bytes=sent,
        )
        compute = total.vector_time_us(dict(hw.vector_peaks_tflops)) if vector else 0.0
        hbm = _hbm_floor(hw, read, write)
        bound = TheoreticalLowerBound(compute, hbm, link_floor, startup,
                                      l_star_us=max(compute, hbm, link_floor, startup))
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
            "AIV" if mode == "AIV" else "HCCL" if mode.startswith("CCU_") else "AICPU", capture, bound,
            upstream_source_ref=abi.upstream_source_ref,
        )
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "dag", total, lineage, stream,
            emitted_ports=op.output_ports, stages=tuple(stages), sync_edges=tuple(edges),
            floor=LowerBoundFloor(minimum_ms=link_floor / 1_000, setup_ms=startup / 1_000,
                                  provenance="hccl_startup"),
            memory_delta=MemoryFootprintDelta(workspace_peak_bytes=op.workspace_bytes,
                                              l2_miss_bytes=read + write,
                                              hbm_read_bytes=read, hbm_write_bytes=write),
        )


COLLECTIVES_DESCRIPTOR = LeafKernelDescriptor(
    "collectives", frozenset({"collective"}),
    frozenset({"allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv", "broadcast",
               "send", "recv", "direct_peer"}),
    CollectiveLeaf(),
    frozenset({"quantized_allreduce", "pcp_w8a8_quantized_allgather",
               "aclgraph_decode_capture", "async_scheduling", "enable_chunked_prefill"}),
    upstream_sources=("hicann/hccl/src/ops/op_common/selector/selector_engine.cc",),
)
