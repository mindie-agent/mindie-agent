# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unified L3 Ascend fabric, HCCL executor/CCU/AICPU, and pipelined MC2 DAG physics.

Anchored to public ``cann/hccl @ dc9c317bfc0edc2d0bd5f00fb7b49d0617121f65``.
Pure L0 imports only; blind physics derived strictly from ``FabricTierSpec``,
``hw.primitive_band``, and ``hw.dispatch_envelope``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from math import ceil, isfinite, log2
from typing import Literal

from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    FabricPortKey,
    HcclOpExpansionMode,
    ModelingError,
    ResolvedHardwareEnv,
)
from mindie_agent.sim.ir.leaf_program import (
    DeliveryTerm,
    LeafStageSpec,
    PipeCapTerm,
    PipePlacement,
    PipeWorkTerm,
    ResourceWorkTerms,
    StageRole,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec, MoeDispatchKernelSpec
from mindie_agent.sim.ir.op_enums import (
    BindingOrigin,
    DeviceArch,
    ExecutorMode,
    FabricTransport,
    LaunchInterface,
)
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.common import dtype_bytes

from .fabric_routes import (
    _A3_GRAPH_PER_RANK_BYTES,
    _A3_HD_BYTES_PER_RANK,
    _A3_HD_SCRATCH_FACTOR,
    _A5_AICPU_PRIMARY_KERNELS,
    _A5_AIV_TWOSHOT_BUFFERS,
    _A5_CONTROL_BUFFER_BYTES,
    _AIV_BOUNDED_COLLECTIVES,
    _AIV_REJECTED_DTYPES,
    _ARCH22_AICPU_COMPANION_KERNELS,
    _CCU_ELIGIBLE_COLLECTIVES,
    _CCU_MS_REJECTED_DTYPES,
    _CCU_NON_AR_BOUNDED_COLLECTIVES,
    _CCU_SCHED_REJECTED_DTYPES,
    _COLLECTIVE_PHYSICAL_FAMILIES,
    _HALF_DIVISOR,
    _MC2_COLLECTIVES,
    _MC2_PEER_RENDEZVOUS_ROUNDS,
    _MIB,
    _MIN_SLICE_BLOCK_BYTES,
    _MX_BLOCK_ELEMENTS,
    _MXFP4_BLOCK_STORAGE_BYTES,
    _MXFP8_BLOCK_STORAGE_BYTES,
    _P2P_COLLECTIVES,
    _REDUCING_COLLECTIVES,
    _ROLLBACK_AIV_COLLECTIVES,
    _SUB_BYTE_HALF_WIDTH,
    _TREE_TWO_PHASE_MULTIPLIER,
    _US_PER_MS,
    A5_AICPU_LAUNCH_COMPANION_KERNEL,
    A5_AIV_MAX_PER_RANK_BYTES,
    AIV_MAX_CCL_LOOP_NUM,
    AIV_MESH_CLOS_MAX_BYTES,
    AIV_NON_AR_MAX_PER_RANK_BYTES,
    AIV_ONESHOT_BOARD_MAX_RANKS,
    AIV_ONESHOT_LARGE_MESH_BYTES,
    AIV_ONESHOT_MESH_MAX_BYTES,
    AIV_ONESHOT_PCIE_MAX_BYTES,
    AIV_PLACEMENT_PIPES,
    ARCH22_A3_BIG_EAGER_BYTES,
    ARCH22_A3_ONESHOT_BYTES,
    CCU_GROUP_REDUCE_MAX_PIECES,
    CCU_M2M_LOOP_SLICE_COUNT,
    CCU_MEMORY_SLICE_BYTES,
    CCU_MESH_SELECTOR,
    CCU_MULTISTREAM_LOOP_SLICE_COUNT,
    CCU_MULTISTREAM_TWO_RANK_SWITCH_BYTES,
    CCU_MULTISTREAM_UBX_MIN_BYTES,
    CCU_NON_AR_MAX_TOTAL_BYTES,
    CCU_PEERS_PER_CKE_MASK,
    CCU_POSTSYNC_SYNC_TASKS_PER_PEER,
    CCU_POSTSYNC_TRANS_TASKS_PER_PEER,
    CCU_PRESYNC_VARS_GATHER,
    CCU_PRESYNC_VARS_REDUCE,
    CCU_SCHED_ALLREDUCE_LARGE_MAX_BYTES,
    CCU_SCHED_MAX_RANKS,
    DEFAULT_HCCL_BUFFSIZE_BYTES,
    HCCL_AIV_TOPO_LEVEL_LIMIT,
    HCCL_UB_LIMIT_BYTES,
    MC2_FRAME_ALIGNMENT_BYTES,
    MC2_FRAME_PAYLOAD_BYTES,
    MC2_FRAME_WIRE_BYTES,
    MC2_MEGAMOE_RING_DEPTH,
    MC2_TP_RING_DEPTH,
    UB_MAX_DATA_SIZE_BYTES,
    AicpuKernelExpansionPlan,
    AivGridCurveBinding,
    CollectiveKind,
    CollectiveSliceSchedule,
    CollectiveThreeStageBudget,
    DirectedPeerFlow,
    ExchangeDirection,
    FabricRouteBinding,
    Mc2PipelineConfig,
    Mc2WaveSpec,
    PipelinedMc2Dag,
    ReduceOpKind,
    SelectorCostDecision,
    SelectorCostSegment,
    WireCollectiveKind,
    WireExchangeEmission,
    WireExchangeOptions,
    WireExecutor,
    WireRoundTraffic,
    _make_fabric_pipe_term,
    _round_cut_us,
    _SyncKind,
    aiv_grid_round_cut_us,
    bind_collective_service,
    compute_aicpu_launch_ms,
    compute_slice_schedule,
    evaluate_selector_cost,
    lookup_aiv_grid_curve,
    plan_aiv_three_stage_budget,
    query_ub_util,
    resolve_aicpu_launch_floor_ms,
    resolve_aiv_grid_msg_bytes,
    resolve_fabric_route,
    resolve_port_key,
    resolve_stream_event_us,
    select_a5_ub_collective_algorithm,
    tier_port_key,
    ub_small_message_util,
)

__all__ = (
    "A5_AICPU_LAUNCH_COMPANION_KERNEL", "A5_AIV_MAX_PER_RANK_BYTES", "AIV_MAX_CCL_LOOP_NUM",
    "AIV_MESH_CLOS_MAX_BYTES", "AIV_NON_AR_MAX_PER_RANK_BYTES", "AIV_ONESHOT_BOARD_MAX_RANKS",
    "AIV_ONESHOT_LARGE_MESH_BYTES", "AIV_ONESHOT_MESH_MAX_BYTES", "AIV_ONESHOT_PCIE_MAX_BYTES",
    "AIV_PLACEMENT_PIPES", "ARCH22_A3_BIG_EAGER_BYTES", "ARCH22_A3_ONESHOT_BYTES",
    "AicpuKernelExpansionPlan", "AivGridCurveBinding", "CCU_GROUP_REDUCE_MAX_PIECES", "CCU_M2M_LOOP_SLICE_COUNT",
    "CCU_MEMORY_SLICE_BYTES", "CCU_MULTISTREAM_LOOP_SLICE_COUNT",
    "CCU_MULTISTREAM_TWO_RANK_SWITCH_BYTES", "CCU_MULTISTREAM_UBX_MIN_BYTES",
    "CCU_NON_AR_MAX_TOTAL_BYTES", "CCU_PEERS_PER_CKE_MASK", "CCU_POSTSYNC_SYNC_TASKS_PER_PEER",
    "CCU_POSTSYNC_TRANS_TASKS_PER_PEER", "CCU_PRESYNC_VARS_GATHER", "CCU_PRESYNC_VARS_REDUCE",
    "CCU_SCHED_ALLREDUCE_LARGE_MAX_BYTES", "CCU_SCHED_MAX_RANKS", "CollectiveKind",
    "CollectiveSliceSchedule", "CollectiveThreeStageBudget",
    "DEFAULT_HCCL_BUFFSIZE_BYTES", "DirectedPeerFlow", "ExchangeDirection", "FabricRouteBinding",
    "HCCL_AIV_TOPO_LEVEL_LIMIT", "HCCL_UB_LIMIT_BYTES", "MC2_FRAME_ALIGNMENT_BYTES",
    "MC2_FRAME_PAYLOAD_BYTES", "MC2_FRAME_WIRE_BYTES", "MC2_MEGAMOE_RING_DEPTH", "MC2_TP_RING_DEPTH",
    "Mc2PipelineConfig", "Mc2WaveSpec", "PipelinedMc2Dag", "ReduceOpKind",
    "SelectorCostDecision", "SelectorCostSegment", "UB_MAX_DATA_SIZE_BYTES",
    "WireCollectiveKind", "WireExchangeEmission", "WireExchangeOptions", "WireExecutor",
    "WireRoundTraffic", "allreduce_loop_bytes", "bind_collective_service", "build_pipelined_mc2_dag",
    "collective_buffer_bytes", "compute_aicpu_launch_ms", "compute_ccu_max_slice_bytes", "compute_slice_schedule",
    "emit_wire_exchange_stages", "evaluate_selector_cost", "is_aiv_oneshot_allreduce", "lookup_aiv_grid_curve",
    "plan_aiv_three_stage_budget", "query_ub_util", "resolve_aicpu_kernel_expansion",
    "resolve_aicpu_launch_floor_ms", "resolve_allgather_shard_bytes", "resolve_collective_algorithm",
    "resolve_collective_kind", "resolve_effective_hccl_expansion_mode", "resolve_fabric_route",
    "resolve_hccl_executor", "resolve_port_key", "resolve_stream_event_us", "select_a5_ub_collective_algorithm",
    "tier_port_key",
)

def is_aiv_oneshot_allreduce(route: FabricRouteBinding, payload_bytes: int, *, pcie_mix: bool = False) -> bool:
    """Mirror AllReduceAutoSelector's UB CostTable, HCCS mesh and PCIe-mix branches."""
    if payload_bytes <= 0 or route.transport == "ROCE":
        return False
    if pcie_mix or route.transport == "PCIE":
        return payload_bytes <= AIV_ONESHOT_PCIE_MAX_BYTES
    if route.tier.semantics != "per_pair":
        return False
    if route.transport == "UB":
        return select_a5_ub_collective_algorithm(route, "allreduce", payload_bytes).algorithm_name == "AivAllReduceSoleMeshOneShot"
    limit = AIV_ONESHOT_MESH_MAX_BYTES if len(route.ranks) <= AIV_ONESHOT_BOARD_MAX_RANKS else AIV_ONESHOT_LARGE_MESH_BYTES
    return payload_bytes < limit


def compute_ccu_max_slice_bytes(ccl_mem_bytes: int, rank_count: int, *, mesh_mem2mem: bool = True) -> int:
    """Compute outer CCL loop max data size per loop aligned to 4 KiB CCU memory slices."""
    if ccl_mem_bytes <= 0 or rank_count < 1:
        raise ModelingError("ccu_slice_window_inputs_invalid")
    per_loop = (ccl_mem_bytes // (rank_count if mesh_mem2mem else 1)) // CCU_MEMORY_SLICE_BYTES * CCU_MEMORY_SLICE_BYTES
    return max(CCU_MEMORY_SLICE_BYTES, min(UB_MAX_DATA_SIZE_BYTES, per_loop))


def resolve_effective_hccl_expansion_mode(op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> HcclOpExpansionMode:
    """Resolve effective HCCL expansion mode from op ABI binding, runtime_env, or SoC default."""
    if op.abi_binding.hccl_expansion_mode.present:
        return op.abi_binding.hccl_expansion_mode.value
    if hw.runtime_env.present:
        return hw.runtime_env.value.hccl_op_expansion_mode
    return "CCU_MS" if hw.soc_arch == "A5" else ("AI_CPU" if hw.soc_arch == "A3" else "HOST")


def resolve_collective_kind(spec: CollectiveKernelSpec, impl_id: str) -> WireCollectiveKind:
    """Normalize PP direct_peer send/recv bindings to their directional wire collective."""
    if spec.comm_axis == "pp" and spec.collective == "direct_peer":
        return "send" if impl_id in ("hcom_send_", "send") else ("recv" if impl_id in ("hcom_receive_", "hcom_recv_", "recv") else "direct_peer")
    return spec.collective


def resolve_allgather_shard_bytes(op: PhysicalKernelOp, payload: int, count: int, block: int = _MIN_SLICE_BLOCK_BYTES, *, strict: bool = False) -> int:
    """Resolve the local per-rank input shard sent to every peer by HcclAllGather."""
    if len(op.inputs) == len(op.outputs) == 1:
        shard, gathered = op.inputs[0].payload_bytes, op.outputs[0].payload_bytes
        if gathered == shard * count and shard % block == 0 and payload in {shard, gathered, gathered - shard}:
            return shard
    if not (op.inputs or op.outputs) and op.abi_binding.launch_path == LaunchInterface.HCCL.value and op.abi_binding.binding_origin == BindingOrigin.CALLER.value:
        shard, tail = divmod(payload, count * block)
        if tail:
            if strict:
                raise ValueError("collective_allgather_output_requires_equal_rank_shards")
            return payload
        return shard * block
    return payload


def _storage_block_bytes(dtype: str) -> int:
    width = dtype_bytes(dtype.strip().lower())
    if width == _MXFP4_BLOCK_STORAGE_BYTES / _MX_BLOCK_ELEMENTS:
        return _MXFP4_BLOCK_STORAGE_BYTES
    if width == _MXFP8_BLOCK_STORAGE_BYTES / _MX_BLOCK_ELEMENTS:
        return _MXFP8_BLOCK_STORAGE_BYTES
    return _MIN_SLICE_BLOCK_BYTES if width == _SUB_BYTE_HALF_WIDTH else max(_MIN_SLICE_BLOCK_BYTES, int(width))


def collective_buffer_bytes(hw: ResolvedHardwareEnv, axis: str) -> int:
    """A5 reserves 1 MiB of the selected communicator's buffer for control state."""
    size = (hw.runtime_env.value.effective_buffsize_bytes(axis)
            if hw.runtime_env.present else DEFAULT_HCCL_BUFFSIZE_BYTES)
    if hw.soc_arch == "A5":
        size -= _A5_CONTROL_BUFFER_BYTES
    if size <= 0:
        raise ModelingError(f"hccl_data_buffer_exhausted:{axis}:{size}")
    return size


def resolve_collective_algorithm(
    spec: CollectiveKernelSpec, route: FabricRouteBinding, hw: ResolvedHardwareEnv, executor: WireExecutor,
) -> str:
    if spec.algorithm != "auto":
        return spec.algorithm
    count = len(route.ranks)
    if (spec.collective == "allreduce" and spec.payload_bytes and not spec.payload_matrix_bytes
            and hw.soc_arch == "A3" and route.tier.scope == "node" and route.tier.protocol == "HCCS_SW"):
        if executor == "aiv":
            return "fullmesh"
        if executor == "aicpu_sdma" and count > 2:
            # hcomm AllReduceOperator::SelectAlgfor91093 requires room for
            # all four HD scratch regions and a supported inline reduction.
            if (not count & (count - 1) and spec.payload_bytes <= _A3_HD_BYTES_PER_RANK * count
                    and spec.payload_bytes <= collective_buffer_bytes(hw, spec.comm_axis) // _A3_HD_SCRATCH_FACTOR
                    and spec.reduction_op_kind != "prod"
                    and spec.dtype in {"bf16", "fp16", "fp32", "int8", "int16", "int32"}):
                return "recursive_doubling"
            return "double_ring"
    return "fullmesh" if route.tier.semantics == "per_pair" else "ring"


def allreduce_loop_bytes(
    spec: CollectiveKernelSpec, route: FabricRouteBinding, hw: ResolvedHardwareEnv, executor: WireExecutor,
) -> int:
    """AllReduce windows are whole-input sizes, not single-peer shard sizes."""
    window = collective_buffer_bytes(hw, spec.comm_axis)
    if hw.soc_arch == "A5":
        if executor == "aiv":
            factor = len(route.ranks) if is_aiv_oneshot_allreduce(route, spec.payload_bytes) else _A5_AIV_TWOSHOT_BUFFERS
            window //= factor
        elif executor in {"aicpu_sdma", "aicpu_rdma"}:
            window //= 2
    if spec.chunk_bytes:
        window = min(window, spec.chunk_bytes)
    block = _storage_block_bytes(spec.dtype)
    if window < block:
        raise ModelingError(f"hccl_window_smaller_than_element:{window}:{block}")
    return window // block * block


def _estimate_aicpu_unfold_events(
    spec: CollectiveKernelSpec, collective: WireCollectiveKind, payload_bytes: int,
    route: FabricRouteBinding, hw: ResolvedHardwareEnv, executor: WireExecutor,
) -> int:
    count, block = len(route.ranks), _storage_block_bytes(spec.dtype)
    algo = resolve_collective_algorithm(spec, route, hw, executor)

    if matrix := spec.payload_matrix_bytes:
        max_pair = round(max((matrix[i][j] for i in range(count) for j in range(count) if i != j), default=0.0))
        total_links = max((sum(1 for j in range(count) if j != i and matrix[i][j] > 0) for i in range(count)), default=0)
    elif collective in _P2P_COLLECTIVES:
        max_pair, total_links = payload_bytes, (1 if (collective != "recv" and payload_bytes > 0) else 0)
    elif collective == "alltoall":
        blocks, tail = divmod(payload_bytes // block, count)
        max_pair, total_links = (blocks + int(tail > 0)) * block, ((count - 1) if payload_bytes > 0 else 0)
    elif algo == "recursive_doubling":
        max_pair, total_links = payload_bytes, ((count.bit_length() - 1) if payload_bytes > 0 else 0)
    elif collective == "broadcast" or algo == "nbtree":
        steps = (count - 1).bit_length()
        max_pair = payload_bytes
        total_links = (_TREE_TWO_PHASE_MULTIPLIER * steps if collective == "allreduce" else steps) if payload_bytes > 0 else 0
    else:
        blocks, tail = divmod(payload_bytes // block, count)
        shards = (payload_bytes,) * count if collective == "allgather" else tuple((blocks + int(i < tail)) * block for i in range(count))
        phases = int(collective != "allgather") + int(collective != "reduce_scatter")
        if algo == "hd":
            half = count // _HALF_DIVISOR
            max_pair = max(sum(shards[:half]), sum(shards[half:]))
            total_links = phases * (count.bit_length() - 1) if payload_bytes > 0 else 0
        else:
            max_pair, total_links = (max(shards) if shards else 0), (phases * (count - 1) if payload_bytes > 0 else 0)

    window = collective_buffer_bytes(hw, spec.comm_axis)
    if spec.chunk_bytes:
        window = min(window, spec.chunk_bytes)
    if collective == "allreduce" and not spec.payload_matrix_bytes:
        if algo == "double_ring":
            total_links *= 2
        max_pair = payload_bytes
        window = allreduce_loop_bytes(spec, route, hw, executor)
    if collective in _P2P_COLLECTIVES:
        packet = min(HCCL_UB_LIMIT_BYTES, window or HCCL_UB_LIMIT_BYTES)
        window = max(block, (packet // block) * block)
    outer_slices = max(1, ceil(max_pair / window)) if (window > 0 and max_pair > 0) else 1
    return count + total_links + outer_slices


def resolve_aicpu_kernel_expansion(op: PhysicalKernelOp, hw: ResolvedHardwareEnv) -> AicpuKernelExpansionPlan:
    """Resolve companion AICPU launch kernel and A5 primary kernel substitution for an HCCL collective."""
    spec, abi = op.spec, op.abi_binding
    if op.family not in _COLLECTIVE_PHYSICAL_FAMILIES or not isinstance(spec, CollectiveKernelSpec) or abi.launch_path != LaunchInterface.HCCL.value or not op.hccl_group.present or not hw.fabric.present:
        return AicpuKernelExpansionPlan("", "", "", "")
    collective, group, local_die = resolve_collective_kind(spec, abi.implementation_id), op.hccl_group.value, op.occurrence_key[2]
    if collective == "direct_peer" or len(group.ranks) <= 1 or local_die not in group.ranks:
        return AicpuKernelExpansionPlan("", "", "", "")
    route, mode, block = resolve_fabric_route(hw, group, local_die=local_die), resolve_effective_hccl_expansion_mode(op, hw), _storage_block_bytes(spec.dtype)
    payload_bytes = (
        round(max((sum(row) for row in spec.payload_matrix_bytes), default=0.0))
        if spec.payload_matrix_bytes
        else resolve_allgather_shard_bytes(op, spec.payload_bytes, len(group.ranks), block)
        if collective == "allgather" and spec.payload_bytes
        else spec.payload_bytes
    )
    has_wire_traffic = (
        any(row[j] > 0 for i, row in enumerate(spec.payload_matrix_bytes) for j in range(len(row)) if i != j)
        if spec.payload_matrix_bytes else bool(payload_bytes)
    )
    executor = resolve_hccl_executor(op, hw, route, collective=collective, payload_bytes=payload_bytes, dtype=spec.dtype, reduce_op=spec.reduction_op_kind)
    if (mode in ("HOST", "HOST_TS") or executor not in ("aicpu_sdma", "aicpu_rdma")
            or (hw.soc_arch == "A2" and mode == "AI_CPU" and collective == "allreduce")
            or not (has_wire_traffic or spec.remote_signal_enabled)):
        return AicpuKernelExpansionPlan(executor, mode, "", "")
    unfold_events = _estimate_aicpu_unfold_events(spec, collective, payload_bytes, route, hw, executor)
    if hw.soc_arch == "A5":
        return AicpuKernelExpansionPlan(executor, mode, _A5_AICPU_PRIMARY_KERNELS[collective], A5_AICPU_LAUNCH_COMPANION_KERNEL, collective, unfold_events) if collective in _A5_AICPU_PRIMARY_KERNELS else AicpuKernelExpansionPlan(executor, mode, "", "")
    return AicpuKernelExpansionPlan(executor, mode, "", _ARCH22_AICPU_COMPANION_KERNELS[collective], collective, unfold_events) if collective in _ARCH22_AICPU_COMPANION_KERNELS else AicpuKernelExpansionPlan(executor, mode, "", "")


def resolve_hccl_executor(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, route: FabricRouteBinding, *,
    collective: CollectiveKind, payload_bytes: int, dtype: str, reduce_op: ReduceOpKind = "sum",
    deterministic: bool = False, strict_only: bool = False, ccu_exhausted: bool = False,
    topo_level_count: int = 1, is_2die_full_mesh: bool = False, ubx_clos_mesh_aligned: bool = False,
    pcie_mix_big_clos: bool = False, level2_ub_rtp: bool = False,
) -> WireExecutor:
    """Resolve physical HCCL/MC2 wire executor via SelectorEngine priority & rejection rules."""
    if payload_bytes < 0 or topo_level_count < 1:
        raise ModelingError("hccl_executor_inputs_invalid")
    norm_dtype, norm_reduce = dtype.strip().lower(), reduce_op.strip().lower()
    rank_count, is_rdma = len(route.ranks), route.transport == "ROCE" or level2_ub_rtp
    aicpu_exec: WireExecutor = "aicpu_rdma" if is_rdma else "aicpu_sdma"
    mode = resolve_effective_hccl_expansion_mode(op, hw)
    total_bytes = payload_bytes * rank_count if collective == "allgather" else payload_bytes
    if mode in ("CCU_MS", "CCU_SCHED") and hw.soc_arch != "A5":
        raise ModelingError(f"hccl_ccu_unsupported:{hw.soc_arch}:{mode}")
    if collective in ("mc2_dispatch", "mc2_combine"):
        if is_rdma:
            return "rdma_urma"
        if mode == ExecutorMode.SDMA.value:
            return "sdma"
        # A5 MoeDistribute V3 handles the dedicated MC2 group on device.
        # Ordinary HCCL expansion is independent of this kernel. MegaMoE
        # and generic AllToAll transports have their own launch contracts.
        if (hw.soc_arch == DeviceArch.A5.value and op.abi_binding.launch_path == LaunchInterface.CANN.value
                and isinstance(op.spec, MoeDispatchKernelSpec) and op.spec.variant == collective):
            return "aiv"
        return aicpu_exec if mode in (ExecutorMode.AI_CPU.value, ExecutorMode.HOST.value, ExecutorMode.HOST_TS.value) else "aiv"
    if collective == "state_transfer":
        return "rdma_urma" if is_rdma else ("aiv" if mode == "AIV" else "sdma")

    ccu_base = hw.soc_arch == "A5" and not ccu_exhausted and route.transport in ("UB", "HCCS") and collective in _CCU_ELIGIBLE_COLLECTIVES and norm_reduce != "prod"

    mesh_1d = topo_level_count == 1 and route.tier.semantics == "per_pair"

    def _eligible(cand: WireExecutor) -> bool:
        if cand == "ccu_ms":
            if not ccu_base or norm_dtype in _CCU_MS_REJECTED_DTYPES or collective in {"alltoall", "alltoallv"}:
                return False
            if not mesh_1d and collective in _CCU_NON_AR_BOUNDED_COLLECTIVES and total_bytes > CCU_NON_AR_MAX_TOTAL_BYTES:
                return False
            if collective == "allreduce" and rank_count > CCU_SCHED_MAX_RANKS and payload_bytes > CCU_SCHED_ALLREDUCE_LARGE_MAX_BYTES:
                return False
            if deterministic:
                return collective != "allreduce" and (collective != "reduce_scatter" or (rank_count <= CCU_GROUP_REDUCE_MAX_PIECES and route.tier.semantics == "per_pair"))
            return collective != "allreduce" or not ((rank_count == 2 and payload_bytes >= CCU_MULTISTREAM_TWO_RANK_SWITCH_BYTES) or (ubx_clos_mesh_aligned and payload_bytes < CCU_MULTISTREAM_UBX_MIN_BYTES))
        if cand == "ccu_sched":
            if not ccu_base or norm_dtype in _CCU_SCHED_REJECTED_DTYPES:
                return False
            if not mesh_1d and collective in _CCU_NON_AR_BOUNDED_COLLECTIVES and total_bytes > CCU_NON_AR_MAX_TOTAL_BYTES:
                return False
            # SelectCcuScheduleLevel0AlgoMesh1D rejects INT8 for the
            # reducer regardless of op. Gather has no such restriction.
            if (collective in _REDUCING_COLLECTIVES and norm_dtype == "int8"
                    and (norm_reduce in {"sum", "auto"} or (mesh_1d and collective == "allreduce"))):
                return False
            ar_cap = rank_count * rank_count * _MIB
            if collective == "allreduce" and payload_bytes > ar_cap:
                return False
            if (collective == "allreduce" and (deterministic or is_2die_full_mesh)) or (collective in ("allreduce", "alltoallv") and rank_count > CCU_SCHED_MAX_RANKS):
                return False
            return not (collective == "alltoallv" and ((norm_dtype == "int8" and topo_level_count > 1) or route.tier.semantics in ("per_port", "shared")))
        if cand == "aiv":
            if norm_dtype in _AIV_REJECTED_DTYPES or norm_reduce == "prod" or is_rdma or topo_level_count >= HCCL_AIV_TOPO_LEVEL_LIMIT or (deterministic and collective == "allreduce"):
                return False
            if collective in ("send", "recv") and not pcie_mix_big_clos:
                return False
            if (hw.soc_arch == "A5" and collective in _AIV_BOUNDED_COLLECTIVES
                    and not pcie_mix_big_clos and not strict_only):
                if collective == "allreduce" and ubx_clos_mesh_aligned and rank_count <= AIV_ONESHOT_BOARD_MAX_RANKS:
                    if total_bytes > AIV_MESH_CLOS_MAX_BYTES:
                        return False
                elif total_bytes >= A5_AIV_MAX_PER_RANK_BYTES * rank_count:
                    return False
            if (hw.soc_arch != "A5" and collective in {"allgather", "reduce_scatter", "alltoallv"}
                    and not pcie_mix_big_clos and total_bytes > AIV_NON_AR_MAX_PER_RANK_BYTES * rank_count):
                return False
            if collective not in ("allreduce", "alltoall"):
                return True
            comm_axis = op.spec.comm_axis if isinstance(op.spec, CollectiveKernelSpec) else "tp"
            ccl_buf = collective_buffer_bytes(hw, comm_axis)
            if (hw.soc_arch == "A3" and collective == "allreduce" and route.tier.scope == "node"
                    and not strict_only and route.tier.protocol == "HCCS_SW"):
                # hccl_aiv.h sizes the A3 entry limit per rank. This gate
                # precedes selection of the small/large AIV implementation.
                per_rank = _MIB if op.capture_mode == "eager" else _A3_GRAPH_PER_RANK_BYTES
                if payload_bytes // rank_count > per_rank:
                    return False
            return payload_bytes <= ccl_buf * AIV_MAX_CCL_LOOP_NUM
        return True

    if pcie_mix_big_clos and collective in _ROLLBACK_AIV_COLLECTIVES:
        if _eligible("aiv"):
            return "aiv"
        raise ModelingError(f"hccl_rollback_aiv_ineligible:{collective}:{norm_dtype}")
    if mode == "SDMA":
        return "rdma_urma" if is_rdma else "sdma"
    if mode in ("AI_CPU", "HOST", "HOST_TS"):
        return aicpu_exec

    # SelectorEngine priority chains: CCU_SCHED NEVER falls back to AIV.
    candidates: tuple[WireExecutor, ...] = (
        (("ccu_ms",) if strict_only else ("ccu_ms", "ccu_sched", aicpu_exec)) if mode == "CCU_MS"
        else (("ccu_sched",) if strict_only else ("ccu_sched", aicpu_exec)) if mode == "CCU_SCHED"
        else (("aiv",) if strict_only else ("aiv", aicpu_exec))
    )
    for cand in candidates:
        if _eligible(cand):
            if (cand == "aiv" and not strict_only and not pcie_mix_big_clos and hw.soc_arch == "A5"
                    and route.transport == "UB" and mesh_1d and payload_bytes > 0
                    and collective in {"allgather", "reduce_scatter"}):
                return select_a5_ub_collective_algorithm(route, collective, payload_bytes, strict_only=False).executor
            return cand
    raise ModelingError(f"hccl_executor_strict_only_rejected:{mode}:{collective}")


def _partition_int(total: int, slices: int, index: int) -> int:
    base, rem = divmod(total, slices)
    return base + (1 if index < rem else 0)


def _ccu_slice_sync_us(
    route: FabricRouteBinding, executor: Literal["ccu_ms", "ccu_sched"], options: WireExchangeOptions,
    *, slice_shard_bytes: int, fast_single_loop: bool,
) -> tuple[float, float, float]:
    rank_count, peers = len(route.ranks), max(1, len(route.ranks) - 1)
    n_cke = max(1, ceil(peers / CCU_PEERS_PER_CKE_MASK))
    d_reduce = 1 if rank_count <= CCU_GROUP_REDUCE_MAX_PIECES else ceil(log2(rank_count))
    b_pre = CCU_PRESYNC_VARS_REDUCE if options.collective in _REDUCING_COLLECTIVES else CCU_PRESYNC_VARS_GATHER
    ctrl_us, hop_us = route.event_us, route.physical_hop_us
    if executor == "ccu_sched" and options.collective in _REDUCING_COLLECTIVES:
        # HCCL cost_table.cc computes (A / util + B) * bytes + C. Only
        # the Mem2Mem template has the three-RTT constant. Other algorithms
        # pay their propagation when each directional exchange is emitted.
        m2m = options.ccu_m2m_shard_bytes.present
        mesh = (route.tier.semantics == "per_pair" if options.collective == "allreduce"
                else rank_count <= CCU_GROUP_REDUCE_MAX_PIECES)
        rate = CCU_MESH_SELECTOR.mesh_bytes_per_us if mesh else CCU_MESH_SELECTOR.circle_bytes_per_us
        # A mesh group reduction consumes all its inputs together. The
        # circle reducer makes P-1 pair reductions per shard (not per hop).
        work = slice_shard_bytes * (peers if m2m and not mesh else 1)
        if not m2m:
            return hop_us + (b_pre * peers + n_cke) * ctrl_us, work / rate, hop_us + peers * ctrl_us
        # The selector's 2 us RTT is internal to C, not twice the generic
        # tier alpha. Keep the independent one-way bound for each data
        # transfer. A P18 graph observation includes all these phases.
        flight = CCU_MESH_SELECTOR.round_trip_count * CCU_MESH_SELECTOR.round_trip_us
        if options.collective == "allreduce":
            # ccu_temp_all_reduce_mesh_1D_mem2mem.cc:30-42. Split the
            # readiness/read and write/completion halves around service.
            side = max(flight / 2, hop_us)
            pre = CCU_MESH_SELECTOR.rank_setup_us * rank_count + side
            post = (rank_count.bit_length() - 1) * CCU_MESH_SELECTOR.level_us + side
        else:
            # CcuTempReduceScatterMesh1DMem2Mem::CalcCostCoeff rounds
            # rank overhead and the task count down. One Read leg.
            rank_us = int(CCU_MESH_SELECTOR.rank_setup_us * rank_count)
            task_us = CCU_MESH_SELECTOR.level_us
            tasks = int((rank_us + flight + log2(rank_count) * task_us) / task_us)
            post = (rank_count.bit_length() - 1) * task_us
            pre = tasks * task_us - post + max(hop_us - flight, 0.0)
        return pre, work / rate, post
    if fast_single_loop:
        exposed = min(max(1, ceil(max(1, slice_shard_bytes) / CCU_MEMORY_SLICE_BYTES)), CCU_M2M_LOOP_SLICE_COUNT)
        return float(max(0, peers - 1)) * ctrl_us + hop_us, float(d_reduce + exposed - 1) * ctrl_us, hop_us
    if executor == "ccu_ms":
        pre_us = float(b_pre + n_cke + peers - 1) * ctrl_us + float(n_cke) * hop_us
        post_us = float(CCU_POSTSYNC_SYNC_TASKS_PER_PEER * peers) * ctrl_us + hop_us
    else:
        pre_us = float(b_pre * peers + n_cke) * ctrl_us + float(n_cke) * hop_us
        post_per = CCU_POSTSYNC_SYNC_TASKS_PER_PEER if options.captured else CCU_POSTSYNC_TRANS_TASKS_PER_PEER
        post_us = float(post_per * peers) * ctrl_us + hop_us
    return pre_us, (float(d_reduce) * ctrl_us if options.collective in _REDUCING_COLLECTIVES else 0.0), post_us


def _aggregate_port_bytes(route: FabricRouteBinding, flows: tuple[DirectedPeerFlow, ...], direction: ExchangeDirection) -> dict[FabricPortKey, int]:
    totals: defaultdict[FabricPortKey, int] = defaultdict(int)
    for flow in flows:
        if not flow.byte_count:
            continue
        if flow.explicit_port.present:
            port = flow.explicit_port.value
            if port.direction != direction:
                raise ModelingError(f"wire_exchange_explicit_port_direction_mismatch:{port.direction}:{direction}")
        elif flow.peer_rank_index >= len(route.ranks):
            raise ModelingError(f"wire_exchange_peer_rank_out_of_bounds:{flow.peer_rank_index}")
        else:
            port = resolve_port_key(route, route.ranks[flow.peer_rank_index], direction)
        totals[port] += flow.byte_count
    return totals


def _slice_port_terms(
    ports: dict[FabricPortKey, int], pipe: Literal["hccl_tx", "hccl_rx"], slices: int, idx: int,
) -> tuple[list[PipeWorkTerm], int]:
    terms: list[PipeWorkTerm] = []
    total = 0
    for port, total_bytes in ports.items():
        if (part := _partition_int(total_bytes, slices, idx)) > 0:
            terms.append(_make_fabric_pipe_term(pipe, float(part), port, 0.0))
            total += part
    return terms, total


class _WireEngine(StrEnum):
    CCU_MS = "ccu_ms"
    CCU_SCHED = "ccu_sched"
    AICPU_SDMA = "aicpu_sdma"
    AICPU_RDMA = "aicpu_rdma"
    AIV = "aiv"
    SDMA = "sdma"
    RDMA_URMA = "rdma_urma"


@dataclass(frozen=True, slots=True)
class _RoundDemand:
    rounds: tuple[tuple[int, WireRoundTraffic, int, int, int], ...]
    max_pair: int
    total_tx: int
    total_rx: int
    links: int
    any_status: bool
    link_floor_us: float


def _round_demand(route: FabricRouteBinding, rounds: Sequence[WireRoundTraffic]) -> _RoundDemand:
    """Compute endpoint, pair and wire cuts before partitioning into slices."""
    active_rounds: list[tuple[int, WireRoundTraffic, int, int, int]] = []
    max_pair = total_tx = total_rx = total_links = 0
    any_status, link_floor_us = False, 0.0
    for idx, rd in enumerate(rounds):
        rd_tx, rd_rx = sum(f.byte_count for f in rd.outgoing), sum(f.byte_count for f in rd.incoming)
        rd_pair = rd.busiest_pair_bytes or max((f.byte_count for f in (*rd.outgoing, *rd.incoming)), default=0)
        rd_end, rd_wire = rd.busiest_endpoint_bytes or max(rd_tx, rd_rx), rd.wire_bytes or (rd_tx + rd_rx)
        if not (rd_tx or rd_rx or rd_wire or rd.reduced_bytes or rd.status_bytes_per_peer):
            continue
        leg = rd.route.value_or(route)
        if leg.ranks != route.ranks or leg.local_die != route.local_die:
            raise ModelingError("wire_round_route_rank_mismatch")
        phys = _round_cut_us(leg.tier, rd_pair, rd_end, rd_wire, leg.tier.physical_peak_gbps)
        link_floor_us += max(phys, float(rd_end) / (leg.endpoint_peak_gbps * 1_000.0))
        max_pair, total_tx, total_rx = max(max_pair, rd_pair), total_tx + rd_tx, total_rx + rd_rx
        total_links += rd.active_fanout or sum(1 for f in rd.outgoing if f.byte_count > 0)
        any_status = any_status or rd.status_bytes_per_peer > 0
        active_rounds.append((idx, rd, rd_pair, rd_end, rd_wire))
    return _RoundDemand(tuple(active_rounds), max_pair, total_tx, total_rx, total_links, any_status, link_floor_us)


def _wire_window(
    route: FabricRouteBinding, executor: WireExecutor, options: WireExchangeOptions, demand: _RoundDemand, *, is_ccu: bool,
) -> tuple[bool, int, bool, float]:
    """Validate CCU peer shards and derive the shared slice and startup policy."""
    m2m = options.ccu_m2m_shard_bytes.present
    if m2m and (executor != _WireEngine.CCU_SCHED.value or
                sum(r.reduced_bytes for _, r, _, _, _ in demand.rounds) != options.ccu_m2m_shard_bytes.value * (len(route.ranks) - 1)):
        raise ModelingError("ccu_m2m_shard_work_mismatch")
    eff_win = min(UB_MAX_DATA_SIZE_BYTES, options.slice_window_bytes) if is_ccu else options.slice_window_bytes
    # For AllReduce the scratch contract is expressed in bytes of the
    # whole input, not a single peer's P-way shard.
    window_demand = options.payload_bytes or demand.max_pair
    outer_slices = max(1, ceil(window_demand / eff_win)) if eff_win else 1
    fast_single = is_ccu and options.ccu_single_loop and options.captured and outer_slices == 1
    mc2_peer_sync_us = max(
        route.startup_blocked_us,
        _MC2_PEER_RENDEZVOUS_ROUNDS * (route.status_sync_us + route.aiv_barrier_us + route.event_us),
    )
    startup_us = (
        0.0 if not options.charge_startup else route.physical_hop_us if is_ccu
        else (route.status_sync_us if demand.any_status else route.physical_hop_us) if executor in (_WireEngine.SDMA.value, _WireEngine.RDMA_URMA.value)
        else mc2_peer_sync_us if options.collective in _MC2_COLLECTIVES
        else (route.startup_blocked_us if options.captured else route.startup_eager_us)
    )
    return m2m, outer_slices, fast_single, startup_us


def _aiv_masks(
    route: FabricRouteBinding, options: WireExchangeOptions, *, is_aiv: bool,
) -> tuple[tuple[PipePlacement, ...], tuple[PipePlacement, ...]]:
    aiv_placement: tuple[PipePlacement, ...] = ()
    if is_aiv and options.active_aiv_units > 0:
        active = min(options.active_aiv_units, route.total_aiv_units) if route.total_aiv_units > 0 else options.active_aiv_units
        aiv_placement = tuple(PipePlacement(pipe, tuple(range(active))) for pipe in AIV_PLACEMENT_PIPES)
    reduce_placement = aiv_placement
    if is_aiv and options.reduce_aiv_units:
        active = min(options.reduce_aiv_units, route.total_aiv_units or options.reduce_aiv_units)
        first = min(options.active_aiv_units, max(0, route.total_aiv_units - active)) if options.staged_reduction else 0
        reduce_placement = tuple(PipePlacement(pipe, tuple(range(first, first + active))) for pipe in AIV_PLACEMENT_PIPES)
    return aiv_placement, reduce_placement


def emit_wire_exchange_stages(
    route: FabricRouteBinding, executor: WireExecutor, rounds: Sequence[WireRoundTraffic], options: WireExchangeOptions,
) -> WireExchangeEmission:
    """Emit directional wire-exchange stages, CCU/AICPU control sync, and 3-pipe AIV masks."""
    if not rounds:
        return WireExchangeEmission((), (), 0.0, 0.0, 0, 0, 1)
    demand = _round_demand(route, rounds)
    active_rounds = demand.rounds
    if not active_rounds:
        return WireExchangeEmission((), (), 0.0, 0.0, 0, 0, 1)
    is_ccu = executor in (_WireEngine.CCU_MS.value, _WireEngine.CCU_SCHED.value)
    is_aicpu = executor in (_WireEngine.AICPU_SDMA.value, _WireEngine.AICPU_RDMA.value)
    is_aiv = executor == _WireEngine.AIV.value
    aiv_placement, reduce_placement = _aiv_masks(route, options, is_aiv=is_aiv)
    sdma = executor in {_WireEngine.SDMA.value, _WireEngine.AICPU_SDMA.value}
    atomic = (options.atomic_reduction and (is_aiv or (sdma and route.transport in {FabricTransport.SIO.value, FabricTransport.HCCS.value}))
              and options.reduce_precision in {DTypeCode.FP32, DTypeCode.FP16, DTypeCode.BF16, DTypeCode.INT8, DTypeCode.INT32}
              and route.atomic_bytes_per_ms > 0.0)

    m2m, outer_slices, fast_single, startup_us = _wire_window(route, executor, options, demand, is_ccu=is_ccu)
    stages: list[LeafStageSpec] = []
    edges: list[SyncEdge] = []
    previous: str | None = None

    def _emit(stage: LeafStageSpec, kind: Literal["data", "control"] = "control") -> None:
        nonlocal previous
        stages.append(stage)
        if previous is not None:
            edges.append(SyncEdge(previous, stage.stage_id, kind))
        previous = stage.stage_id

    grid_msg_bytes = resolve_aiv_grid_msg_bytes(route, options, demand.total_tx) if is_aiv else 0
    aiv_budget: CollectiveThreeStageBudget | None = None
    if is_aiv and route.aiv_grid_curve.present and grid_msg_bytes > 0:
        total_phys_us = sum(
            max(_round_cut_us((lg := rd.route.value_or(route)).tier, rp, re_, rw, lg.service_bw_gbps),
                re_ / (lg.endpoint_service_gbps * _US_PER_MS))
            for _, rd, rp, re_, rw in active_rounds if re_
        )
        aiv_budget = plan_aiv_three_stage_budget(route, options.collective, grid_msg_bytes, total_phys_us)
        compute_slice_schedule((0.0,) * len(route.ranks), (aiv_budget.transport_reduce_us / outer_slices,) * outer_slices,
                               prepare_us=aiv_budget.prepare_us, publish_confirm_us=aiv_budget.publish_confirm_us)
        startup_us = aiv_budget.prepare_us
    if is_aicpu and options.charge_aicpu_launch:
        base_ms = options.aicpu_launch_floor_ms if options.aicpu_launch_floor_ms > 0.0 else route.aicpu_launch_floor_ms
        launch_ms = compute_aicpu_launch_ms(base_ms, options.captured, len(route.ranks), demand.links, outer_slices, route.event_us)
        _emit(LeafStageSpec("aicpu_p2p_launch" if options.collective in _P2P_COLLECTIVES else "aicpu_launch", ResourceWorkTerms(aicpu_ms=launch_ms), keep_empty=True, stage_role=StageRole.WIRE_LAUNCH))
    if not is_ccu and options.charge_startup:
        aiv_pre_us = aiv_budget.prepare_us if aiv_budget is not None else (startup_us + route.aiv_barrier_us)
        if is_aiv and aiv_pre_us > 0.0:
            _emit(LeafStageSpec("aiv_rank_barrier" if options.collective_stage_labels else "aiv_rendezvous", latency_ms=aiv_pre_us / 1_000.0, keep_empty=True, stage_role=StageRole.RANK_BARRIER))
        elif not is_aiv and startup_us > 0.0:
            _emit(LeafStageSpec("wire_startup", latency_ms=startup_us / 1_000.0, keep_empty=True, stage_role=StageRole.WIRE_STARTUP))

    dup_prefix = len({rd.stage_prefix for _, rd, _, _, _ in active_rounds}) != len(active_rounds)
    last_red_r = max((ri for ri, r, _, _, _ in active_rounds if r.reduced_bytes > 0), default=-1)
    grid_exchanges = len(active_rounds) * outer_slices
    round_ports = [
        (_aggregate_port_bytes(rd.route.value_or(route), rd.outgoing, "tx"),
         _aggregate_port_bytes(rd.route.value_or(route), rd.incoming, "rx"))
        for _, rd, _, _, _ in active_rounds
    ]

    for s_idx in range(outer_slices):
        s_tag = f".s{s_idx}" if outer_slices > 1 else ""
        ccu_red_us = ccu_post_us = 0.0
        ccu_shard = _partition_int(options.ccu_m2m_shard_bytes.value_or(demand.max_pair), outer_slices, s_idx)
        sync = is_ccu and (options.charge_startup or outer_slices > 1)
        if is_ccu:
            ccu_exec: Literal["ccu_ms", "ccu_sched"] = "ccu_ms" if executor == _WireEngine.CCU_MS.value else "ccu_sched"
            pre_us, ccu_red_us, ccu_post_us = _ccu_slice_sync_us(route, ccu_exec, options, slice_shard_bytes=ccu_shard, fast_single_loop=fast_single)
            if s_idx == 0 and options.captured and route.npugraph_startup_us > pre_us + ccu_post_us:
                pre_us += route.npugraph_startup_us - (pre_us + ccu_post_us)
            if sync:
                _emit(LeafStageSpec("publish_peer_buffers" if (options.collective_stage_labels and s_idx == 0) else f"ccu_presync{s_tag}", latency_ms=pre_us / 1_000.0, keep_empty=True, stage_role=StageRole.CCU_PRESYNC))
        copy_n = _partition_int(options.local_copy_bytes, outer_slices, s_idx)
        scratch = ResourceWorkTerms(hbm_read_bytes=copy_n, hbm_write_bytes=copy_n, extended=(PipeWorkTerm("sdma", float(copy_n), "bytes"),) if copy_n else ())
        if copy_n and options.local_copy_mode == "ring":
            _emit(LeafStageSpec(f"double_ring_in{s_tag}", scratch, coupled=True), kind="data")
        for (r_idx, rd, rd_pair, rd_end, rd_wire), (tx_ports, rx_ports) in zip(active_rounds, round_ports, strict=True):
            tag = f"{rd.stage_prefix}.r{r_idx}{s_tag}" if dup_prefix else f"{rd.stage_prefix}{s_tag}"
            if copy_n and options.local_copy_mode == "hd":
                _emit(LeafStageSpec(f"hd_scratch.{r_idx}{s_tag}", scratch, coupled=True), kind="data")
            tx_terms, s_tx = _slice_port_terms(tx_ports, "hccl_tx", outer_slices, s_idx)
            rx_terms, s_rx = _slice_port_terms(rx_ports, "hccl_rx", outer_slices, s_idx)
            s_pair, s_end = _partition_int(rd_pair, outer_slices, s_idx), _partition_int(rd_end, outer_slices, s_idx)
            s_wire, s_red = _partition_int(rd_wire, outer_slices, s_idx), _partition_int(rd.reduced_bytes, outer_slices, s_idx)
            leg = rd.route.value_or(route)
            aiv_grid = is_aiv and leg.aiv_grid_curve.present and aiv_budget is not None
            # Mem2Mem control stages and matched full-protocol AIV curves already include propagation hops.
            transit_us = 0.0 if (sync and m2m) or aiv_grid else leg.physical_hop_us
            if rd.status_bytes_per_peer and not (aiv_grid and (s_tx or s_rx)):
                transit_us += leg.status_sync_us
            staged_rx = s_rx if options.staged_reduction or m2m else max(0, s_rx - s_red)
            hbm_r, hbm_w = (float(s_tx), float(staged_rx)) if options.charge_memory_copy else (0.0, 0.0)
            if m2m and rd.reduced_bytes:
                s_red = ccu_shard * (len(route.ranks) - 1)
                if options.charge_memory_copy and len(route.ranks) > CCU_GROUP_REDUCE_MAX_PIECES:
                    hbm_r += ccu_shard
                    hbm_w += ccu_shard
            own = _partition_int(options.payload_bytes, outer_slices, s_idx) if (is_aiv and options.staged_reduction and options.charge_memory_copy) else 0
            hbm_r += own
            hbm_w += own
            extended = [*tx_terms, *rx_terms]
            caps: list[PipeCapTerm] = []
            if s_end and (s_tx or s_rx):
                if aiv_grid and aiv_budget is not None:
                    cut_us = aiv_grid_round_cut_us(leg, options.collective, grid_msg_bytes, grid_exchanges, s_pair, s_end, s_wire, deduct_prefix_us=aiv_budget.non_overlappable_prefix_us)
                else:
                    cut_us = max(_round_cut_us(leg.tier, s_pair, s_end, s_wire, leg.service_bw_gbps), s_end / (leg.endpoint_service_gbps * _US_PER_MS))
                    if leg.transport == "UB" and s_pair > 0:
                        cut_us /= ub_small_message_util(leg.tier, executor, options.collective, s_pair)
                if cut_us and (busiest := max((t.amount for t in extended), default=0.0)):
                    caps.append(PipeCapTerm("hccl", busiest * _US_PER_MS / cut_us))
                if sdma:
                    extended.append(PipeWorkTerm("sdma", float(max(s_tx, s_rx)), "bytes"))
                    caps.append(PipeCapTerm("sdma", leg.endpoint_service_gbps * 1e6))
            work = ResourceWorkTerms(mte2_aiv_bytes=hbm_r if is_aiv else 0.0, mte3_bytes=hbm_w if is_aiv else 0.0, hbm_read_bytes=hbm_r, hbm_write_bytes=hbm_w, extended=tuple(extended))
            deliveries = tuple(DeliveryTerm(k, float(v)) for k, v in (("hccl_tx_bytes", s_tx), ("hccl_rx_bytes", s_rx)) if v > 0)
            _emit(LeafStageSpec(tag if options.collective_stage_labels else f"{tag}.exchange", work, latency_ms=transit_us / 1_000.0, coupled=True, caps=tuple(caps), keep_empty=True, placement=aiv_placement, deliveries=deliveries, stage_role=StageRole.WIRE_EXCHANGE), kind="data")
            if own:
                _emit(LeafStageSpec(f"{tag}.local_copy", ResourceWorkTerms(mte2_aiv_bytes=own, mte3_bytes=own, hbm_read_bytes=own, hbm_write_bytes=own), coupled=True, placement=reduce_placement), kind="data")
            if s_red > 0:
                red_ops = (s_red // options.reduce_block_bytes) * options.reduce_elements_per_block
                rb = float(s_red) if options.charge_memory_copy else 0.0
                read_source, write_result = (rb if not atomic or options.staged_reduction else 0.0), rb
                if m2m and options.charge_memory_copy:
                    read_source, write_result = (rb + ccu_shard, float(ccu_shard)) if len(route.ranks) <= CCU_GROUP_REDUCE_MAX_PIECES else (2 * rb + ccu_shard, rb + ccu_shard)
                red_work = ResourceWorkTerms(
                    aiv_ops_by_dtype=((options.reduce_precision, float(red_ops)),) if is_aiv and not atomic and red_ops else (),
                    mte2_aiv_bytes=read_source if is_aiv else 0.0, mte3_bytes=rb if is_aiv else 0.0, hbm_read_bytes=read_source, hbm_write_bytes=write_result,
                )
                red_caps = (PipeCapTerm("hbm_w", route.atomic_bytes_per_ms),) if atomic and rb else ()
                if aiv_grid and aiv_budget is not None:
                    red_ms = (aiv_budget.publish_confirm_us / 1_000.0) if (s_idx == outer_slices - 1 and r_idx == last_red_r) else 0.0
                else:
                    red_ms = ccu_red_us / 1_000.0 if is_ccu else (route.aiv_barrier_us / 1_000.0 if is_aiv else 0.0)
                red_id = f"{rd.reduce_prefix}{f'.r{r_idx}' if dup_prefix else ''}{s_tag}" if (options.collective_stage_labels and rd.reduce_prefix) else f"{tag}.reduce"
                _emit(LeafStageSpec(red_id, red_work, latency_ms=red_ms, coupled=True, caps=red_caps, keep_empty=True, placement=reduce_placement, stage_role=StageRole.WIRE_REDUCE, deliveries=(DeliveryTerm("hccl_reduce_elements", float(red_ops)),)), kind="data")
        if copy_n and options.local_copy_mode == "ring":
            _emit(LeafStageSpec(f"double_ring_out{s_tag}", scratch, coupled=True), kind="data")
        if sync:
            _emit(LeafStageSpec(f"ccu_postsync{s_tag}", latency_ms=ccu_post_us / 1_000.0, keep_empty=True, stage_role=StageRole.CCU_POSTSYNC))
    if aiv_budget is not None and last_red_r < 0 and aiv_budget.publish_confirm_us > 0.0:
        _emit(LeafStageSpec("aiv_publish_confirm", latency_ms=aiv_budget.publish_confirm_us / 1_000.0, keep_empty=True, stage_role=StageRole.RANK_BARRIER))
    return WireExchangeEmission(tuple(stages), tuple(edges), demand.link_floor_us, startup_us, demand.total_tx, demand.total_rx, outer_slices)


def build_pipelined_mc2_dag(
    route: FabricRouteBinding, waves: Sequence[Mc2WaveSpec], config: Mc2PipelineConfig, *, link_floor_us: float,
) -> PipelinedMc2Dag:
    """Assemble a crash-safe pipelined MC2 DAG with exact lag clamping and AIC tail drain."""
    del route
    if not waves or not isfinite(link_floor_us) or link_floor_us < 0.0:
        raise ModelingError("mc2_dag_inputs_invalid")

    wave_count = len(waves)
    stages: list[LeafStageSpec] = []
    seen_ids: set[str] = set()
    edges: list[SyncEdge] = []
    seen_edges: set[tuple[str, str, str]] = set()

    def _add(stage: LeafStageSpec) -> str:
        if stage.stage_id in seen_ids:
            raise ModelingError(f"mc2_dag_duplicate_stage_id:{stage.stage_id}")
        seen_ids.add(stage.stage_id)
        stages.append(stage)
        return stage.stage_id

    def _add_opt(slot: Slot[LeafStageSpec]) -> str | None:
        return _add(slot.value) if slot.present else None

    def _edge(src: str, dst: str, kind: _SyncKind = "data") -> None:
        if (key := (src, dst, kind)) not in seen_edges:
            seen_edges.add(key)
            edges.append(SyncEdge(src, dst, kind))

    def _chain(seq: Sequence[LeafStageSpec], kind: Literal["data", "control"] = "control") -> tuple[str, ...]:
        ids = tuple(_add(s) for s in seq)
        for i in range(len(ids) - 1):
            _edge(ids[i], ids[i + 1], kind)
        return ids

    pro_ids, shared_ids = _chain(config.prologue_stages, "control"), _chain(config.shared_expert_stages, "control")
    if config.pattern == "megamoe_wave":
        effective_lag = 1 if (config.gmm2_lag == 1 and wave_count >= 2) else 0
        m_waves: list[tuple[str | None, str, str, str, str | None]] = []
        for wave in waves:
            if len(wave.compute_stages) != 3:
                raise ModelingError(f"mc2_megamoe_wave_requires_three_compute_stages:{wave.wave_index}")
            d_id = _add_opt(wave.dispatch_stage)
            g1, act, g2 = (_add(s) for s in wave.compute_stages)
            c_id = _add_opt(wave.combine_stage)
            m_waves.append((d_id, g1, act, g2, c_id))
            if d_id is not None:
                _edge(d_id, g1, "paired_ffts")
            _edge(g1, act, "paired_ffts")
            _edge(act, g2, "paired_ffts")
            if c_id is not None:
                _edge(g2, c_id, "paired_ffts")
            if wave.aic_barrier_after_gmm1:
                _edge(g1, g2, "barrier_aic")
        for w in range(wave_count - 1):
            if (d_cur := m_waves[w][0]) is not None and (d_nxt := m_waves[w + 1][0]) is not None:
                _edge(d_cur, d_nxt, "control")
        if effective_lag == 0:
            for w in range(wave_count):
                _edge(m_waves[w][1], m_waves[w][3], "barrier_aic")
                if w + 1 < wave_count:
                    _edge(m_waves[w][3], m_waves[w + 1][1], "barrier_aic")
        else:
            _edge(m_waves[0][1], m_waves[1][1], "barrier_aic")
            for w in range(1, wave_count):
                _edge(m_waves[w][1], m_waves[w - 1][3], "barrier_aic")
                if w + 1 < wave_count:
                    _edge(m_waves[w - 1][3], m_waves[w + 1][1], "barrier_aic")
            _edge(m_waves[wave_count - 2][3], m_waves[wave_count - 1][3], "barrier_aic")
        for w in range(config.ring_depth, wave_count):
            if (d_cur := m_waves[w][0]) is not None:
                _edge(m_waves[w - config.ring_depth][1], d_cur, "control")
            _edge(m_waves[w - config.ring_depth][3], m_waves[w][2], "control")
        if config.shared_brackets_routed and shared_ids:
            # Arch35 mega_moe_arch35.h:1432-1452. Shared GMM1 and
            # GMM2 bracket routed Cube work. AIV may overlap dispatch.
            _edge(shared_ids[0], m_waves[0][1], "barrier_aic")
            _edge(m_waves[-1][3], shared_ids[-1], "barrier_aic")
        entry_id = m_waves[0][0] if m_waves[0][0] is not None else m_waves[0][1]
        terminals = tuple(c if c is not None else g2 for _, _, _, g2, c in m_waves)
    else:
        comm_first = config.pattern == "tp_comm_then_matmul"
        tp_waves: list[tuple[str, str, str | None]] = []
        for wave in waves:
            if not wave.compute_stages:
                raise ModelingError(f"mc2_tp_wave_requires_compute_stage:{wave.wave_index}")
            if comm_first:
                cid = _add_opt(wave.dispatch_stage if wave.dispatch_stage.present else wave.combine_stage)
                cids = _chain(wave.compute_stages, "data")
                if cid is not None:
                    _edge(cid, cids[0], "data")
            else:
                cids = _chain(wave.compute_stages, "data")
                cid = _add_opt(wave.combine_stage if wave.combine_stage.present else wave.dispatch_stage)
                if cid is not None:
                    _edge(cids[-1], cid, "barrier_aic")
            tp_waves.append((cids[0], cids[-1], cid))
        for w in range(wave_count - 1):
            _edge(tp_waves[w][1], tp_waves[w + 1][0], "barrier_aic")
            if (c_cur := tp_waves[w][2]) is not None and (c_nxt := tp_waves[w + 1][2]) is not None:
                _edge(c_cur, c_nxt, "control")
        for w in range(config.ring_depth, wave_count):
            if comm_first:
                if (c_cur := tp_waves[w][2]) is not None:
                    _edge(tp_waves[w - config.ring_depth][1], c_cur, "control")
            elif (c_prev := tp_waves[w - config.ring_depth][2]) is not None:
                _edge(c_prev, tp_waves[w][0], "control")
        entry_id = tp_waves[0][0]  # In tp_comm_then_matmul, comm_0 overlaps prologue_stages.
        terminals = tuple(last_c if (comm_first or cid is None) else cid for _, last_c, cid in tp_waves)

    if pro_ids:
        _edge(pro_ids[-1], entry_id, "control")
        if shared_ids:
            _edge(pro_ids[-1], shared_ids[0], "control")
    if epi_ids := _chain(config.epilogue_stages, "control"):
        for term_id in terminals:
            _edge(term_id, epi_ids[0], "control")
        if shared_ids:
            _edge(shared_ids[-1], epi_ids[0], "control")
    return PipelinedMc2Dag(tuple(stages), tuple(edges), link_floor_us)
