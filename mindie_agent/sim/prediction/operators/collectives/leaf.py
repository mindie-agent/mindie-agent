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

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from itertools import accumulate
from math import ceil, isfinite
from typing import Literal

from mindie_agent.sim.ir import FabricPortKey, FabricTierSpec, ResolvedHardwareEnv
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
    FabricPipeWork,
    LeafExecutionProgram,
    LeafStageSpec,
    LowerBoundFloor,
    MemoryFootprintDelta,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec, VectorNormKernelSpec
from mindie_agent.sim.ir.physical_plan import HcclCommGroup, PhysicalKernelOp
from mindie_agent.sim.schema.common import dtype_bytes

_ABI_COLLECTIVES = {
    "engram_broadcast": "broadcast",
    "HcclBroadcast": "broadcast",
    "hcom_send_": "send",
    "hcom_receive_": "recv",
    "hcom_recv_": "recv",
}
_HCCL_SYMBOLS = {
    "broadcast": frozenset({"HcclBroadcast"}),
    "allreduce": frozenset({"HcclAllreduce", "HcclAllReduce"}),
    "allgather": frozenset({"HcclAllGather"}),
    "reduce_scatter": frozenset({"HcclReduceScatter"}),
    "send": frozenset({"HcclSend"}),
    "recv": frozenset({"HcclRecv"}),
}
_REDUCING_COLLECTIVES = frozenset({"allreduce", "reduce_scatter"})
_P2P = frozenset({"send", "recv", "direct_peer"})
_CCU_MESH_COLLECTIVES = frozenset({"allgather", "allreduce", "reduce_scatter", "alltoall", "alltoallv"})
_CCU_MESH_EXTRA_BUFFER_RECORD = frozenset({"allreduce", "reduce_scatter"})
# hccl/src/ops/op_common/selector/cost_model.cc:634-643 gives the CCU
# control-task latency. On a full mesh, the first peer sets the latency
# of each control task and the other peers share its propagation window.
_CCU_CONTROL_TASK_US = 2.0
# The standalone all-to-all-v kernel loads five addresses/offsets and four
# loop words, then eight words per rank (including self).
_CCU_A2AV_COMMON_ARGS = 9
_CCU_A2AV_PEER_ARGS = 8
_CCU_SQE_ARGS = 13
# The mesh exchanges address/token and completion notifications across UB.
_CCU_MESH_PUBLISH_FLIGHTS = 3
# ccu_kernel_alg_base.h and ccu_temp_all_reduce_mesh_1D_mem2mem.cc:
# a mesh Mem2Mem loop group has sixteen 4 KiB CCU memory slices and
# GroupReduce handles at most eight local and peer operands.
_CCU_MS_BYTES = 4096
_CCU_MEM2MEM_LOOP_BYTES = 16 * _CCU_MS_BYTES
_CCU_GROUP_REDUCE_RANKS = 8
_UB_TRANSPORT_LIMIT_BYTES = 256 * 1024 * 1024
_HCCL_UB_LIMIT_BYTES = 190 * 1024
_AIV_CONTROL_TASK_US = 1.0
_AIV_MAX_SHARD_BYTES = 8 * 1024 * 1024
# hccl/all_reduce_auto_selector.cc:53-54,690-699 (single-board mesh).
_AIV_ONESHOT_BOARD_BYTES = 128 * 1024
_AIV_ONESHOT_BOARD_RANKS = 8
# hcomm/ascend910/.../aiv_all_reduce_91093.h::ProcessSmall.
_ARCH22_A3_ONESHOT_BYTES = 190 * 1024
# The AIV mesh all-reduce flag path gates entry, data readiness, and completion.
_AIV_MESH_FLAG_ROUNDS = 3


@dataclass(frozen=True, slots=True)
class _Round:
    outgoing: tuple[tuple[int, int], ...]
    incoming: tuple[tuple[int, int], ...]
    reduced: int
    busiest_pair: int
    busiest_endpoint: int
    wire: int
    active_fanout: int = 0

    @property
    def sent(self) -> int:
        return sum(size for _, size in self.outgoing)

    @property
    def received(self) -> int:
        return sum(size for _, size in self.incoming)

    def cut(self, tier: FabricTierSpec, rate: float) -> float:
        rate *= tier.rails
        demand = (self.busiest_pair if tier.semantics == "per_pair" else
                  self.wire if tier.semantics == "shared" else self.busiest_endpoint)
        time = demand / (rate * 1_000)
        if tier.switch_capacity_gbps.present:
            time = max(time, self.wire / (tier.switch_capacity_gbps.value * 1_000))
        return time

    def physical_cut(self, tier: FabricTierSpec, endpoint_peak: float) -> float:
        cut = self.cut(tier, tier.physical_peak_gbps)
        if tier.semantics == "per_pair":
            cut = max(cut, self.busiest_endpoint / (endpoint_peak * 1_000))
        return cut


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


def _exchange(rows: Iterable[tuple[int, int, int]], count: int, rank: int, *, reduce: bool = False) -> _Round:
    send, recv = [0] * count, [0] * count
    fanout = [0] * count
    outgoing, incoming = [], []
    pair = 0
    for src, dst, size in rows:
        send[src] += size
        recv[dst] += size
        fanout[src] += bool(size)
        pair = max(pair, size)
        if size and src == rank:
            outgoing.append((dst, size))
        if size and dst == rank:
            incoming.append((src, size))
    return _Round(tuple(outgoing), tuple(incoming), recv[rank] if reduce else 0,
                  pair, max(max(send), max(recv)), sum(send), max(fanout))


def _tree(payload: int, count: int, rank: int, *, reduce: bool) -> Iterator[_Round]:
    steps = tuple(1 << bit for bit in range((count - 1).bit_length()))
    for step in steps if reduce else reversed(steps):
        pairs = ((i, i + step) for i in range(0, count - step, 2 * step))
        yield _exchange(((b, a, payload) if reduce else (a, b, payload) for a, b in pairs),
                        count, rank, reduce=reduce)


def _scatter_gather(
    spec: CollectiveKernelSpec, shards: tuple[int, ...], rank: int, algorithm: str,
) -> Iterator[_Round]:
    count = len(shards)
    scatter = spec.collective != "allgather"
    gather = spec.collective != "reduce_scatter"
    if algorithm == "ring":
        peak, wire = max(shards), sum(shards)
        peer = (rank + 1) % count
        prev = (rank - 1) % count
        if scatter:
            for step in range(count - 1):
                received = shards[(rank - step - 2) % count]
                yield _Round(((peer, shards[(rank - step - 1) % count]),), ((prev, received),),
                             received, peak, peak, wire)
        if gather:
            for step in range(count - 1):
                owner = (rank - step) % count
                yield _Round(((peer, shards[owner]),), ((prev, shards[(owner - 1) % count]),),
                             0, peak, peak, wire)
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
        own_shards = tuple((peer, own) for peer in range(count) if peer != rank)
        peer_shards = tuple((peer, size) for peer, size in enumerate(shards) if peer != rank)
        wire = (count - 1) * total
        endpoint = max(total - min(shards), (count - 1) * peak)
        if scatter:
            yield _Round(peer_shards, own_shards, (count - 1) * own, peak, endpoint, wire)
        if gather:
            yield _Round(own_shards, peer_shards, 0, peak, endpoint, wire)
    else:
        raise ValueError(f"collective_algorithm_requires_topology_binding:{algorithm}")


def _local_copy_bytes(spec: CollectiveKernelSpec, count: int, rank: int, block: int) -> int:
    matrix = spec.payload_matrix_bytes
    if matrix:
        if len(matrix) != count or any(len(row) != count for row in matrix):
            raise ValueError("collective_matrix_group_shape_mismatch")
        if any(not isfinite(n) or n < 0 or n != int(n) for row in matrix for n in row):
            raise ValueError("collective_matrix_requires_nonnegative_integer_bytes")
        if any(int(n) % block for row in matrix for n in row):
            raise ValueError("collective_payload_requires_whole_storage_blocks")
        if spec.collective != "alltoallv" and any(matrix[i][i] for i in range(count)):
            raise ValueError("collective_matrix_requires_zero_diagonal")
        return 0 if spec.in_place_alias_witness else int(matrix[rank][rank])
    if spec.collective == "alltoallv":
        raise ValueError("collective_alltoallv_requires_directed_payload_matrix")
    if spec.collective == "alltoall" and not spec.in_place_alias_witness:
        return _split(spec.payload_bytes, count, block)[rank]
    return 0


def _allgather_shard_bytes(op: PhysicalKernelOp, payload: int, count: int, block: int) -> int:
    """Resolve the local input size sent to every peer by HcclAllGather."""
    if len(op.inputs) == len(op.outputs) == 1:
        shard = op.inputs[0].payload_bytes
        gathered = op.outputs[0].payload_bytes
        # The plan may carry local input, gathered output, or directional wire bytes.
        if (gathered == shard * count and shard % block == 0
                and payload in {shard, gathered, gathered - shard}):
            return shard
    if (not (op.inputs or op.outputs) and op.abi_binding.launch_path == "hccl"
            and op.abi_binding.binding_origin == "caller"):
        # Shape-free standalone calls carry the full collective buffer.
        # hccl/include/hccl.h:112-124 takes the local input count.
        shard, tail = divmod(payload, count * block)
        if tail:
            raise ValueError("collective_allgather_output_requires_equal_rank_shards")
        return shard * block
    return payload


def _ccu_mesh_sync_us(
    event_us: float, peers: int, collective: str, hop_us: float, blocked_us: float, *, captured: bool,
) -> tuple[float, float]:
    # The CCU mesh kernels publish address/token and wait before data movement.
    # ReduceScatter also publishes the slice size. AllReduce publishes both
    # buffer addresses. Each channel then records and waits for completion.
    # AllReduce pipelines the address and completion records across peers.
    # The last channel starts after the preceding channels have been issued.
    issue_tail_us = (peers - 1) * event_us
    buffer_records = 2 + (collective in _CCU_MESH_EXTRA_BUFFER_RECORD)
    if collective == "allreduce":
        # Both paths wait for peer readiness. Capture reuses the control
        # task and overlaps the final transfer flight with completion.
        readiness_us = blocked_us or hop_us
        extra_issue_us = 0.0 if captured else _CCU_CONTROL_TASK_US
        extra_completion_us = 0.0 if captured else blocked_us
        return (buffer_records * _CCU_CONTROL_TASK_US + issue_tail_us + readiness_us + extra_issue_us,
                2 * _CCU_CONTROL_TASK_US + extra_completion_us)
    control_us = _CCU_CONTROL_TASK_US + issue_tail_us
    return (buffer_records + 1) * control_us + _CCU_MESH_PUBLISH_FLIGHTS * hop_us, 2 * control_us + hop_us


def _use_default_aiv(op: PhysicalKernelOp, spec: CollectiveKernelSpec, hw: ResolvedHardwareEnv,
                     group: HcclCommGroup, tier: FabricTierSpec) -> bool:
    env, abi = hw.runtime_env, op.abi_binding
    if (hw.soc_arch != "A5" or abi.launch_path != "hccl" or not env.present
            or env.value.hccl_op_expansion_origin == "env_explicit"
            or group.transport != "HCCS" or tier.scope != "node" or tier.semantics != "per_pair"
            or spec.algorithm != "auto"):
        return False
    # The selector takes the communicator's execution config as input.
    # Caller bindings retain their executor for standalone replay. A stack
    # binding can carry the environment's implicit CCU default.
    expansion = abi.hccl_expansion_mode
    if abi.binding_origin == "caller" or (expansion.present and expansion.value != env.value.hccl_op_expansion_mode):
        return False
    if spec.collective == "alltoallv":
        return True
    if spec.collective == "allgather":
        return 0 < spec.payload_bytes < _AIV_MAX_SHARD_BYTES
    # Under CCU_SCHED, CANN HCCL selector_engine never selects AIV for AllReduce.
    return False


def _reduces(spec: CollectiveKernelSpec) -> bool:
    reducing = spec.collective in _REDUCING_COLLECTIVES
    if reducing and spec.reduction_op_kind == "none":
        raise ValueError("collective_requires_reduction_op")
    return reducing


def _rounds(
    spec: CollectiveKernelSpec, count: int, rank: int, block: int, algorithm: str,
) -> Iterator[_Round]:
    payload = spec.payload_bytes
    if matrix := spec.payload_matrix_bytes:
        yield _exchange(((i, j, int(n)) for i, row in enumerate(matrix) for j, n in enumerate(row) if i != j),
                        count, rank, reduce=_reduces(spec))
        return
    if spec.collective in _P2P:
        if count != 2:
            raise ValueError("collective_direct_peer_requires_two_endpoints")
        send = payload if spec.collective != "recv" else 0
        recv = payload if spec.collective != "send" else 0
        peer = 1 - rank
        yield _Round(((peer, send),), ((peer, recv),), 0, payload, payload, send + recv)
        return
    if spec.collective == "alltoall":
        shards = _split(payload, count, block)
        peer_shards = tuple((peer, size) for peer, size in enumerate(shards) if peer != rank)
        own_shards = tuple((peer, shards[rank]) for peer in range(count) if peer != rank)
        endpoint = max(payload - min(shards), (count - 1) * max(shards))
        yield _Round(peer_shards, own_shards, 0, max(shards), endpoint, (count - 1) * payload)
        return
    if algorithm == "recursive_doubling":
        # Each XOR partner holds a disjoint partial sum from the previous round.
        for bit in range(count.bit_length() - 1):
            step = 1 << bit
            yield _exchange(((src, src ^ step, payload) for src in range(count)), count, rank, reduce=True)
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


def _peer_windows(
    spec: CollectiveKernelSpec, count: int, rank: int, window: int, phase: _Round,
) -> Iterator[_Round]:
    if phase.busiest_pair <= window:
        yield phase
        return
    if not spec.payload_matrix_bytes:
        for offset in range(0, phase.busiest_pair, window):
            size = min(window, phase.busiest_pair - offset)
            yield next(_rounds(replace(spec, payload_bytes=size), count, rank, 1, "direct"))
        return
    peer_bytes = tuple((src, dst, int(size)) for src, row in enumerate(spec.payload_matrix_bytes)
                       for dst, size in enumerate(row) if src != dst and size)
    for offset in range(0, phase.busiest_pair, window):
        yield _exchange(((src, dst, min(window, max(0, size - offset))) for src, dst, size in peer_bytes),
                        count, rank, reduce=_reduces(spec))


def _fabric(hw: ResolvedHardwareEnv, group: HcclCommGroup) -> FabricTierSpec:
    if not hw.fabric.present or group.fabric_tier == "infer":
        raise ValueError("collective_fabric_tier_required")
    tier = hw.fabric.value.tier(group.fabric_tier)
    if not tier.found:
        raise ValueError(f"collective_fabric_tier_undeclared:{group.fabric_tier}")
    return tier.value


def _port_key(
    tier: FabricTierSpec, die: int, peer: int, ranks_per_node: int, direction: Literal["tx", "rx"],
) -> FabricPortKey:
    protocol = tier.protocol.upper()
    node = die // ranks_per_node
    endpoint = str(die)
    kind: Literal["sio_link", "nic_port", "pcie_rc", "switch_rail", "hccs_port"]
    if protocol.startswith("SIO"):
        kind = "sio_link"
        endpoint = f"{die}->{peer}"
    elif protocol.startswith(("ROCE", "URMA")):
        kind = "nic_port"
        endpoint = str(node)
    elif protocol.startswith("PCIE"):
        kind = "pcie_rc"
    elif tier.semantics == "shared":
        kind = "switch_rail"
        domain = die // tier.domain_max_ranks
        node = domain * tier.domain_max_ranks // ranks_per_node
        endpoint = str(domain)
    else:
        kind = "hccs_port" if protocol.startswith("HCCS") else "switch_rail"
        if tier.semantics == "per_pair":
            endpoint = f"{die}->{peer}"
    return FabricPortKey(kind, node, f"{tier.tier}:{endpoint}", direction)


def _port_work(
    tier: FabricTierSpec, ranks: tuple[int, ...], rank: int, ranks_per_node: int, phase: _Round,
) -> tuple[FabricPipeWork, ...]:
    tx: defaultdict[FabricPortKey, int] = defaultdict(int)
    rx: defaultdict[FabricPortKey, int] = defaultdict(int)
    for peer, size in phase.outgoing:
        if size:
            tx[_port_key(tier, ranks[rank], ranks[peer], ranks_per_node, "tx")] += size
    for peer, size in phase.incoming:
        if size:
            rx[_port_key(tier, ranks[rank], ranks[peer], ranks_per_node, "rx")] += size
    return (
        *(FabricPipeWork("hccl_tx", size, "bytes", port) for port, size in tx.items()),
        *(FabricPipeWork("hccl_rx", size, "bytes", port) for port, size in rx.items()),
    )


def _memory_work(mode: str, read: int, write: int) -> ResourceWorkTerms:
    return ResourceWorkTerms(
        mte2_aiv_bytes=read if mode == "AIV" else 0,
        mte3_bytes=write if mode == "AIV" else 0,
        hbm_read_bytes=read, hbm_write_bytes=write,
    )


def _hbm_floor(hw: ResolvedHardwareEnv, read: int, write: int) -> float:
    if not hw.microarch.present:
        return (read + write) / (hw.hbm_peak_gbps * 1_000)
    arch = hw.microarch.value
    r, w = read / (arch.hbm_read_gbps * 1_000), write / (arch.hbm_write_gbps * 1_000)
    return max(r + arch.hbm_rw_alpha * w, w + arch.hbm_rw_alpha * r)


@dataclass(frozen=True, slots=True)
class CollectiveLeaf:
    def build_program(self, op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> LeafExecutionProgram:
        """Schedule physical work and enforce INV-COMM-ALGEBRA."""
        abi = op.validate_executable_abi()
        spec = op.spec
        if isinstance(spec, VectorNormKernelSpec) and abi.implementation_id == "allreduce":
            # PLE emits TP allreduce with the local tensor shape in the vector spec.
            spec = CollectiveKernelSpec(
                collective="allreduce", comm_axis="tp", dtype=spec.input_dtype,
                payload_bytes=ceil(spec.rows * spec.width * dtype_bytes(spec.input_dtype)),
            )
        collective = _ABI_COLLECTIVES.get(abi.implementation_id, abi.implementation_id)
        if (isinstance(spec, CollectiveKernelSpec) and spec.comm_axis == "pp"
                and spec.collective == "direct_peer" and collective in ("send", "recv")):
            spec = replace(spec, collective="send" if collective == "send" else "recv")
        if spec.kind != "collective" or collective != spec.collective:
            raise ValueError(f"collective_unsupported_binding:{abi.implementation_id}:{op.spec.kind}")
        if (abi.launch_path == "hccl" and (symbols := _HCCL_SYMBOLS.get(collective))
                and abi.aclnn_symbol not in symbols):
            raise ValueError(f"collective_hccl_symbol_mismatch:{collective}:{abi.aclnn_symbol}")
        env = hw.runtime_env.value if hw.runtime_env.present else None
        group = op.hccl_group.value if op.hccl_group.present else None
        expansion = abi.hccl_expansion_mode
        mode = expansion.value if expansion.present else None
        if mode is None and env is not None:
            mode = env.hccl_op_expansion_mode
        if mode is None:
            raise ValueError("collective_requires_hccl_expansion_mode")
        if mode not in {"AIV", "AI_CPU", "HOST", "HOST_TS", "SDMA", "CCU_SCHED"}:
            raise ValueError(f"collective_expansion_unsupported:{mode}")
        if mode == "CCU_SCHED" and hw.soc_arch != "A5":
            raise ValueError(f"collective_ccu_unsupported:{hw.soc_arch}")
        # The Send/Recv selectors implement AIV and AI CPU. The CCU selector
        # falls through to AI CPU for these commands.
        if collective in _P2P and not spec.transfer.present and abi.launch_path == "hccl" and mode == "CCU_SCHED":
            mode = "AI_CPU"
        capture = op.capture_eligibility.value_or(CaptureEligibility(
            op.capture_mode != "eager", op.capture_mode, "hccl_collective_call",
        ))
        stream = op.stream_overlap.value_or(StreamOverlapContract(
            op.stream_id, "comm_hccl_pp" if spec.comm_axis == "pp" else "comm_hccl_tp_sp",
        ))
        stages, edges = [], []
        link_floor = startup = 0.0
        sent = read = write = vector = 0
        block, elements, precision = _element_geometry(spec.dtype.strip().lower())
        if spec.payload_bytes < 0 or spec.payload_bytes % block:
            raise ValueError("collective_payload_requires_whole_storage_blocks")
        if group is None and (spec.payload_bytes or spec.payload_matrix_bytes or spec.remote_signal_enabled):
            raise ValueError("collective_communicator_required")
        ranks = group.ranks if group else (op.occurrence_key[2],)
        count = len(ranks)
        rank = ranks.index(op.occurrence_key[2])
        local = _local_copy_bytes(spec, count, rank, block)
        reducing = _reduces(spec)
        skew_ns = spec.ready_time_skew_ns
        if not isfinite(skew_ns) or skew_ns < 0 or (skew_ns and count < 2):
            raise ValueError("collective_ready_time_skew_invalid")
        tier = _fabric(hw, group) if group is not None and count > 1 else None
        if tier is not None and collective == "allgather" and spec.payload_bytes and not spec.payload_matrix_bytes:
            spec = replace(spec, payload_bytes=_allgather_shard_bytes(op, spec.payload_bytes, count, block))
        default_aiv = group is not None and tier is not None and mode == "CCU_SCHED" and _use_default_aiv(op, spec, hw, group, tier)
        if default_aiv:
            mode = "AIV"
        aiv_mesh_reduce = (group is not None and tier is not None and mode == "AIV" and collective == "allreduce" and spec.payload_bytes > 0
                           and reducing and not spec.payload_matrix_bytes
                           and spec.algorithm == "auto" and group.transport == "HCCS"
                           and tier.semantics == "per_pair" and tier.scope == "node")
        a3_mesh_pull = aiv_mesh_reduce and hw.soc_arch == "A3" and spec.payload_bytes <= _ARCH22_A3_ONESHOT_BYTES
        aiv_oneshot = a3_mesh_pull or (
            aiv_mesh_reduce and hw.soc_arch == "A5" and count <= _AIV_ONESHOT_BOARD_RANKS
            and spec.payload_bytes < _AIV_ONESHOT_BOARD_BYTES
        )
        aiv_a2av = (group is not None and tier is not None and mode == "AIV" and collective == "alltoallv"
                    and tier.semantics == "per_pair" and group.transport == "HCCS")
        aiv_mesh_slots = aiv_a2av and hw.soc_arch == "A5"
        if local and not aiv_mesh_slots:
            read = write = local
            stages.append(LeafStageSpec("self_copy", _memory_work(mode, read, write)))
        if spec.collective in _P2P and spec.payload_bytes and count != 2:
            raise ValueError("collective_direct_peer_requires_two_endpoints")
        if group is not None and tier is not None:
            fabric = hw.fabric.value
            service_rate = tier.service_bw_gbps
            if tier.node_rc_ceiling_gbps.present:
                service_rate = min(service_rate, tier.node_rc_ceiling_gbps.value / count)
            endpoint_peak = group.effective_rank_peak_gbps or tier.aggregate_physical_peak_gbps(count)
            endpoint_service = endpoint_peak * service_rate / tier.physical_peak_gbps
            physical_hop = tier.latency_us + tier.switch_hops * tier.switch_hop_latency_us
            hop = spec.hop_startup_us or physical_hop
            window = env.effective_buffsize_bytes(spec.comm_axis) if env else spec.chunk_bytes
            if spec.chunk_bytes:
                window = min(window, spec.chunk_bytes) if window else spec.chunk_bytes
            # The profile's switched fabric resolves to per-endpoint port
            # accounting. HCCS_SW retains the crossbar routing capability.
            switched_reduce = (
                spec.algorithm == "auto" and collective == "allreduce"
                and 0 < spec.payload_bytes <= _ARCH22_A3_ONESHOT_BYTES
                and not spec.payload_matrix_bytes and (count & (count - 1)) == 0 and tier.scope == "node"
                and tier.protocol == "HCCS_SW"
            )
            algorithm: str = spec.algorithm
            if switched_reduce:
                algorithm = "recursive_doubling"
            elif algorithm == "auto":
                algorithm = "fullmesh" if tier.semantics == "per_pair" else "ring"
            ccu_mesh = (
                mode == "CCU_SCHED" and collective in _CCU_MESH_COLLECTIVES
                and algorithm in {"fullmesh", "direct"} and not spec.hop_startup_us
                and tier.scope == "node" and tier.semantics == "per_pair"
                and tier.protocol.upper().startswith(("UB", "HCCS"))
            )
            event_us = (hw.primitive_band("P16_multistream_core_control", "stream_event_ns").value_or(0.0)) / 1_000
            captured = op.capture_mode == "aclgraph_full"
            blocked_us = hw.primitive_band(
                "P18_hccl_collective_band", "startup_blocked_ns", mode=tier.tier,
            ).value_or(0.0) / 1_000
            pre, post = _ccu_mesh_sync_us(
                event_us, count - 1, collective, hop, blocked_us, captured=captured,
            ) if ccu_mesh else (0.0, 0.0)
            ccu_single_loop = (
                ccu_mesh and captured and reducing and collective == "allreduce"
                and tier.protocol.upper().startswith("UB") and not spec.payload_matrix_bytes
                and count <= _CCU_GROUP_REDUCE_RANKS
                and 0 < spec.payload_bytes <= count * _CCU_MEM2MEM_LOOP_BYTES
                and (not window or spec.payload_bytes <= count * window)
            )
            ccu_reduce_us = 0.0
            if ccu_single_loop:
                # Mem2Mem PreSync publishes the address/token fields together
                # before waiting. The template's startup model counts three
                # fabric flights and one local reduce event per tree level.
                pre, post = (count - 2) * event_us + hop, hop
                shard = max(_split(spec.payload_bytes, count, block))
                slices = ceil(shard / _CCU_MS_BYTES)
                # Each additional memory slice issues and waits for its local combine.
                ccu_reduce_us = ((count.bit_length() - 1) * _CCU_CONTROL_TASK_US
                                 + (slices - 1) * (event_us + _CCU_CONTROL_TASK_US))
            ccu_a2av = ccu_mesh and collective == "alltoallv"
            p2p = (collective in _P2P and not spec.transfer.present and abi.launch_path == "hccl" and op.capture_mode == "eager"
                   and mode in {"AIV", "AI_CPU"} and tier.scope in {"node", "package"} and group.transport == "HCCS")
            batch = p2p and collective == "direct_peer"
            if p2p and mode == "AI_CPU":
                # Slot handshakes follow blocked HCCL startup. The exchange
                # accounts for the physical hop separately.
                signal = blocked_us or _CCU_CONTROL_TASK_US
            else:
                signal = max(_AIV_CONTROL_TASK_US, hop)
            packetized = ccu_a2av or aiv_a2av or p2p
            packets = _rounds(spec, count, rank, block, algorithm)
            aiv_hccs_mesh = aiv_mesh_reduce and tier.protocol == "HCCS_DIRECT_K8_MESH"
            aiv_rendezvous = (
                mode == "AIV" and collective in {"allreduce", "allgather"}
                and (spec.payload_bytes or spec.payload_matrix_bytes) and not spec.hop_startup_us
                and tier.scope in {"node", "package"} and not aiv_hccs_mesh
            )
            barrier_ns = 0.0
            if aiv_mesh_slots or aiv_oneshot or aiv_hccs_mesh or switched_reduce or aiv_rendezvous:
                barrier_ns = hw.primitive_band("P13_crosscore_sync", "mode0_aiv_barrier_ns").value_or(0.0)
            if aiv_oneshot:
                # Each peer contributes its whole operand. Arch22 pulls from
                # a published local CCL slot, while Arch35 pushes to peer slots.
                packets = iter((_exchange(
                    ((src, dst, spec.payload_bytes) for src in range(count) for dst in range(count) if src != dst),
                    count, rank, reduce=True,
                ),))
            if packetized:
                phase = next(packets)
                if ccu_a2av:
                    packet_bytes = min(_UB_TRANSPORT_LIMIT_BYTES, spec.chunk_bytes or _UB_TRANSPORT_LIMIT_BYTES)
                elif aiv_a2av:
                    # The executor slices global CCL scratch across peers.
                    # The 190 KiB UB copy queue tiles inside each such slot.
                    limit = _UB_TRANSPORT_LIMIT_BYTES if aiv_mesh_slots else _HCCL_UB_LIMIT_BYTES
                    buffer_bytes = env.effective_buffsize_bytes(spec.comm_axis) if env else 0
                    packet_bytes = min(buffer_bytes or limit, limit) // count
                    if spec.chunk_bytes:
                        packet_bytes = min(packet_bytes, spec.chunk_bytes)
                elif batch and abi.aclnn_symbol == abi.implementation_id:
                    # A generic duplex binding declares a CCL window. The UB
                    # slice limit applies to named HCCL send/receive executors.
                    packet_bytes = window or phase.busiest_pair
                else:
                    packet_bytes = min(_HCCL_UB_LIMIT_BYTES, window or _HCCL_UB_LIMIT_BYTES)
                packet_bytes = max(block, packet_bytes // block * block)
                packet_count = (phase.busiest_pair + packet_bytes - 1) // packet_bytes
                # Retain the cut on total physical bytes across each direction.
                # Per-window contention and completion waits belong to service time.
                link_floor = phase.physical_cut(tier, endpoint_peak)
                packets = _peer_windows(spec, count, rank, packet_bytes, phase)
            previous = None
            local_tail = local if aiv_mesh_slots else 0
            control_ms = _AIV_CONTROL_TASK_US / 1_000
            gather_sync_us = 0.0
            if aiv_rendezvous:
                sync_us = blocked_us
                if not sync_us:
                    # Entry, data-ready and completion each rendezvous local
                    # AIVs. SIO exchanges both readiness and completion with
                    # its peer. The switched exchange carries data-ready.
                    flights = 2 if tier.scope == "package" else 1
                    # AllGather already orders data readiness in the exchange.
                    flag_rounds = _AIV_MESH_FLAG_ROUNDS - (collective == "allgather")
                    sync_us = flag_rounds * (event_us + barrier_ns / 1_000) + flights * hop
                    if tier.scope == "package" and collective == "allreduce":
                        # Issue both ends of the SIO rendezvous before the first exchange.
                        issue_ns = hw.primitive_band("P15_rts_stars", "issue_interval_ns").value_or(0.0)
                        sync_us += count * issue_ns / 1_000
                if collective == "allgather":
                    gather_sync_us = sync_us
                else:
                    previous = "aiv_collective_rendezvous"
                    stages.append(LeafStageSpec(previous, latency_ms=sync_us / 1_000))
            elif aiv_hccs_mesh:
                # STARS issues the local and peer work. The AIV flag
                # rendezvous also crosses HCCS and syncs local vector cores.
                issue_ns = hw.primitive_band("P15_rts_stars", "issue_interval_ns").value_or(0.0)
                flag_us = hop + event_us + barrier_ns / 1_000
                sync_us = count * issue_ns / 1_000 + _AIV_MESH_FLAG_ROUNDS * flag_us
                previous = "aiv_mesh_rendezvous"
                stages.append(LeafStageSpec(previous, latency_ms=sync_us / 1_000))
            elif switched_reduce and mode == "AIV":
                previous = "aiv_rank_barrier"
                stages.append(LeafStageSpec(previous, latency_ms=barrier_ns / 1e6, keep_empty=True))
            if aiv_oneshot:
                if a3_mesh_pull:
                    payload, name = spec.payload_bytes, "publish_operand"
                    stages.append(LeafStageSpec(name, _memory_work(mode, payload, 2 * payload)))
                    if previous is not None:
                        edges.append(SyncEdge(previous, name))
                    previous = name
                    read += payload
                    write += 2 * payload
                stages.append(LeafStageSpec("wait_rank_flags", latency_ms=max(hop, event_us) / 1_000,
                                            keep_empty=True))
                if previous is not None:
                    edges.append(SyncEdge(previous, "wait_rank_flags"))
                previous = "wait_rank_flags"
            for step, phase in enumerate(packets):
                if not (phase.wire or spec.remote_signal_enabled):
                    continue
                self_slot = 0
                if aiv_mesh_slots:
                    if previous is None:
                        previous = "initialize_ccl_slots"
                        # The consumer slot must be armed before its owner
                        # can initialize the producer's acknowledgment slot.
                        init_us = _AIV_CONTROL_TASK_US + event_us + 2 * hop
                        stages.append(LeafStageSpec(previous, latency_ms=init_us / 1_000))
                    self_slot = min(packet_bytes, local_tail)
                    local_tail -= self_slot
                if pre and previous is None:
                    previous = "publish_peer_buffers"
                    stages.insert(0, LeafStageSpec(previous, latency_ms=pre / 1_000, keep_empty=True))
                    if local:
                        edges.append(SyncEdge(previous, "self_copy"))
                if ccu_a2av and step == 0:
                    args = _CCU_A2AV_COMMON_ARGS + _CCU_A2AV_PEER_ARGS * count
                    # The first SQE is the launch. Subsequent SQEs load the
                    # remaining peer descriptors on the same stream.
                    extra_sqes = (args - 1) // _CCU_SQE_ARGS
                    name = "load_peer_descriptors"
                    stages.insert(0, LeafStageSpec(name, latency_ms=extra_sqes * _CCU_CONTROL_TASK_US / 1_000))
                    edges.append(SyncEdge(name, "publish_peer_buffers"))
                tx, rx = phase.sent, phase.received
                if p2p or (aiv_a2av and not aiv_mesh_slots):
                    # A slice takes the receive slot only after the previous
                    # data-ready and consumed signals have released it.
                    ready = signal + (event_us if batch and step == 0 else 0.0)
                    if p2p and mode == "AIV" and step:
                        ready += (hw.primitive_band("P15_rts_stars", "aiv_first_issue_ns").value_or(0.0)) / 1_000
                    name = f"wait_receive_slot.{step}"
                    stages.append(LeafStageSpec(name, latency_ms=ready / 1_000))
                    if previous is not None:
                        edges.append(SyncEdge(previous, name))
                    previous = name
                if (p2p or aiv_a2av) and mode == "AIV":
                    name = f"pack_send_slot.{step}"
                    packed = tx + self_slot
                    assert previous is not None
                    stages.append(LeafStageSpec(name, _memory_work(mode, packed, packed), keep_empty=True))
                    edges.append(SyncEdge(previous, name))
                    previous = name
                    read += packed
                    write += packed
                if aiv_mesh_slots:
                    name = f"publish_data_ready.{step}"
                    assert previous is not None
                    stages.append(LeafStageSpec(name, latency_ms=control_ms + hop / 1_000))
                    edges.append(SyncEdge(previous, name))
                    previous = name
                chunks = (phase.busiest_pair + window - 1) // window if window and not packetized else 1
                endpoint_time = phase.busiest_endpoint / (endpoint_service * 1_000)
                transit = max(phase.cut(tier, service_rate), endpoint_time) + max(1, chunks) * hop
                # AllGather can publish its local shard while its receive
                # slots rendezvous for the first exchange.
                transit = max(transit, gather_sync_us)
                gather_sync_us = 0.0
                if switched_reduce and not aiv_rendezvous:
                    # Each dependent exchange starts with a peer-ready flag.
                    transit += hop
                if ccu_mesh and collective == "allreduce" and step == 1:
                    # The completion wait includes the last shard's flight.
                    transit -= min(hop, post)
                if ccu_a2av and phase.active_fanout:
                    # Writes are issued one channel at a time before WaitAll.
                    transit += (phase.active_fanout - 1) * event_us
                if not packetized:
                    link_floor += phase.physical_cut(tier, endpoint_peak)
                startup = min(hop, physical_hop)
                reduced = phase.reduced if reducing else 0
                ops = reduced // block * elements
                exchange_read = tx + self_slot + (spec.payload_bytes if aiv_oneshot and not a3_mesh_pull else 0)
                exchange_write = rx + self_slot - reduced
                if aiv_oneshot and not a3_mesh_pull:
                    exchange_write = rx + spec.payload_bytes
                work = replace(
                    _memory_work(mode, exchange_read, exchange_write),
                    extended=_port_work(tier, ranks, rank, fabric.ranks_per_node, phase),
                )
                name = f"exchange.{step}"
                if previous is not None:
                    edges.append(SyncEdge(previous, name))
                deliveries = tuple(DeliveryTerm(counter, amount) for counter, amount in (
                    ("hccl_tx_bytes", tx), ("hccl_rx_bytes", rx),
                ) if amount)
                stages.append(LeafStageSpec(name, work, latency_ms=transit / 1_000,
                                            latency_from_first_service=True, keep_empty=True,
                                            deliveries=deliveries))
                previous = name
                if p2p or (aiv_a2av and not aiv_mesh_slots):
                    staged_rx = rx if p2p and mode == "AI_CPU" else 0
                    name = f"wait_data_ready.{step}"
                    stages.append(LeafStageSpec(name, latency_ms=signal / 1_000))
                    edges.append(SyncEdge(previous, name))
                    previous = name
                    name = f"signal_slot_consumed.{step}"
                    stages.append(LeafStageSpec(name, _memory_work(mode, staged_rx, staged_rx), latency_ms=signal / 1_000))
                    edges.append(SyncEdge(previous, name))
                    previous = name
                    read += staged_rx
                    write += staged_rx
                elif aiv_mesh_slots:
                    # Releasing this slot also gates packing the next window.
                    name = f"release_ccl_slot.{step}"
                    stages.append(LeafStageSpec(name, latency_ms=control_ms + hop / 1_000))
                    edges.append(SyncEdge(previous, name))
                    previous = name
                elif ccu_a2av:
                    name = f"wait_window_writes.{step}"
                    # Earlier windows wait before reuse. Invocation
                    # completion covers the final window's flight.
                    wait_us = _CCU_CONTROL_TASK_US + (hop if step + 1 < packet_count else 0.0)
                    stages.append(LeafStageSpec(name, latency_ms=wait_us / 1_000))
                    edges.append(SyncEdge(previous, name))
                    previous = name
                reduction_bytes = 0
                if reduced:
                    # A dependent round can forward its shard once the arriving
                    # values have been combined with the resident operand.
                    previous = f"reduce.{step}"
                    # One-shot also moves the initial slot to the output.
                    reduction_bytes = reduced + (spec.payload_bytes if aiv_oneshot and not a3_mesh_pull else 0)
                    work = replace(
                        _memory_work(mode, reduction_bytes, reduction_bytes),
                        aiv_ops_by_dtype=((precision, ops),) if ops and mode == "AIV" else (),
                    )
                    stages.append(LeafStageSpec(previous, work, latency_ms=barrier_ns / 1e6 if aiv_oneshot else 0.0))
                    edges.append(SyncEdge(name, previous))
                    if ccu_reduce_us:
                        wait = f"wait_ccu_reduction.{step}"
                        stages.append(LeafStageSpec(wait, latency_ms=ccu_reduce_us / 1_000))
                        edges.append(SyncEdge(previous, wait, "control"))
                        previous = wait
                sent += rx if spec.collective == "recv" else tx
                read += exchange_read + reduction_bytes
                write += exchange_write + reduction_bytes
                vector += ops
            if batch and previous is not None and event_us:
                name = "join_send_recv_streams"
                stages.append(LeafStageSpec(name, latency_ms=event_us / 1_000))
                edges.append(SyncEdge(previous, name))
            if aiv_mesh_slots and previous is not None:
                name = "aiv_peer_barrier"
                # The mesh's local cross-core barrier shares the flag wait.
                barrier_ms = max(control_ms, barrier_ns / 1e6)
                stages.append(LeafStageSpec(name, latency_ms=barrier_ms))
                edges.append(SyncEdge(previous, name))
            if local_tail:
                stages.append(LeafStageSpec("self_copy", _memory_work(mode, local_tail, local_tail)))
                if previous is not None:
                    edges.append(SyncEdge("aiv_peer_barrier", "self_copy"))
                read += local_tail
                write += local_tail
            if post and previous is not None:
                name = "wait_peer_completion"
                stages.append(LeafStageSpec(name, latency_ms=post / 1_000, keep_empty=True))
                edges.append(SyncEdge(previous, name))
                if local:
                    edges.append(SyncEdge("self_copy", name))
            if collective == "allreduce" and not spec.payload_matrix_bytes:
                # Reduce-scatter and allgather reach the minimum aggregate
                # wire volume. Extra schedule rounds remain in issued work.
                minimum_wire = 2 * (count - 1) * spec.payload_bytes / count
                link_floor = min(link_floor, minimum_wire / (endpoint_peak * 1_000))
        total = ResourceWorkTerms(
            aiv_ops_by_dtype=((precision, vector),) if vector else (),
            mte2_aiv_bytes=read if mode == "AIV" else 0,
            mte3_bytes=write if mode == "AIV" else 0,
            hbm_read_bytes=read, hbm_write_bytes=write, hccl_bytes=sent,
        )
        # CCU and other non-AIV executors reduce on the transport path. Their
        # operation counts belong in the work ledger, with no AIV throughput cut.
        compute = total.vector_time_us(dict(hw.vector_peaks_tflops)) if vector and mode == "AIV" else 0.0
        if skew_ns:
            arrival = "wait_rank_ready_skew"
            successors = {edge.dst_stage for edge in edges}
            edges.extend(SyncEdge(arrival, stage.stage_id, "control")
                         for stage in stages if stage.stage_id not in successors)
            stages.insert(0, LeafStageSpec(arrival, latency_ms=skew_ns / 1e6))
        # Each allreduce input and output needs at most one DRAM pass for the
        # compulsory cut. Staging and intermediate reductions are scheduled.
        hbm = (_hbm_floor(hw, min(read, spec.payload_bytes), min(write, spec.payload_bytes))
               if collective == "allreduce" and not spec.payload_matrix_bytes else _hbm_floor(hw, read, write))
        bound = TheoreticalLowerBound(compute, hbm, link_floor, startup,
                                      l_star_us=max(compute, hbm, link_floor, startup))
        lineage = CaptureAndCalibrationLineage(
            op.occurrence_key, op.source_logical_ids, op.family, abi.implementation_id, abi.aclnn_symbol,
            "AIV" if mode == "AIV" else "HCCL", capture, bound,
            upstream_source_ref=abi.upstream_source_ref,
        )
        return LeafExecutionProgram(
            op.occurrence_key, op.family, abi.implementation_id, "dag", total, lineage, stream,
            emitted_ports=op.output_ports, stages=tuple(stages), sync_edges=tuple(edges),
            floor=LowerBoundFloor(minimum_ms=link_floor / 1_000),
            memory_delta=MemoryFootprintDelta(workspace_peak_bytes=op.workspace_bytes,
                                              l2_miss_bytes=read + write,
                                              hbm_read_bytes=read, hbm_write_bytes=write),
        )


COLLECTIVES_DESCRIPTOR = LeafKernelDescriptor(
    "collectives", frozenset({"collective", "vector_norm"}),
    frozenset({"allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv", "broadcast",
               "send", "recv", "direct_peer", *_ABI_COLLECTIVES}),
    CollectiveLeaf(),
    frozenset({"quantized_allreduce", "pcp_w8a8_quantized_allgather",
               "aclgraph_decode_capture", "async_scheduling", "enable_chunked_prefill"}),
    upstream_sources=("hicann/hccl/src/ops/op_common/selector/selector_engine.cc",),
)
