# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""TP MC2 physical derivation (MatmulAllReduce, AllGatherMatmulV2, MatmulReduceScatterV2).

[Role] Derive TP MC2 compute, memory, L2 weight reuse, and directional collective wire
  work strictly from ``TensorPortContract.logical_shape`` and ``MoeDispatchKernelSpec``,
  assembling double-buffered comm-compute overlap DAGs via ``fabric_physics.py``.
[Invariants] Zero reads of ``op.declared_work``; fail closed when required typed ports
  are absent; strictly directional tx/rx FabricPortKeys.
[Timeouts & Locks] Pure in-memory geometry and DAG construction; no locks.
[Side-Effect Policy] Returns immutable LeafStageSpec tuples, SyncEdges, and floors.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, prod
from typing import Final, Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.ir import ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_program import (
    ComputePrecision,
    LeafStageSpec,
    ResourceWorkTerms,
    SyncEdge,
)
from mindie_agent.sim.ir.leaf_specs import MoeDispatchKernelSpec
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.operators.collectives.fabric_physics import (
    MC2_TP_RING_DEPTH,
    CollectiveKind,
    DirectedPeerFlow,
    FabricRouteBinding,
    Mc2PipelineConfig,
    Mc2WaveSpec,
    WireExchangeOptions,
    WireRoundTraffic,
    build_pipelined_mc2_dag,
    emit_wire_exchange_stages,
    resolve_fabric_route,
    resolve_hccl_executor,
)
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef

from .ep_dispatch_combine import (
    COMM_QUANT_MODE_INT8,
    FP32_SCALE_BYTES,
    merge_wire_emission,
    precision,
    row_format,
)

TARGET_BACKEND: Final[str] = "ascend"

# Verified cann/ops-transformer provenance (AG015-C pinned commit).
_OPS_TRANSFORMER_REPO: Final[str] = "cann/ops-transformer"
_OPS_TRANSFORMER_REV: Final[str] = "db1f92d4c8e678068b6ab546a7179606caafcabf"
MATMUL_ALL_REDUCE_SOURCE: Final[SourceRef] = SourceRef(
    _OPS_TRANSFORMER_REPO,
    _OPS_TRANSFORMER_REV,
    "mc2/matmul_all_reduce/op_kernel/arch35/matmul_all_reduce_based_all_reduce.h",
    "2af6e2f75f0fdf99778730665c5ad0d217b8f9910358fa324c25171500879c6e",
)
ALL_GATHER_MATMUL_V2_SOURCE: Final[SourceRef] = SourceRef(
    _OPS_TRANSFORMER_REPO,
    _OPS_TRANSFORMER_REV,
    "mc2/all_gather_matmul_v2/op_kernel/arch35/all_gather_matmul_fp16_bf16.h",
    "fe27d0c153368f57396c14bcab681e7a12c8a8b5f732bc45be4c393eb74d82a7",
)
MATMUL_REDUCE_SCATTER_V2_SOURCE: Final[SourceRef] = SourceRef(
    _OPS_TRANSFORMER_REPO,
    _OPS_TRANSFORMER_REV,
    "mc2/matmul_reduce_scatter_v2/op_kernel/arch35/matmul_reduce_scatter_fp16_bf16.h",
    "c46baaa37aef70137222467f6dd5cdc29bbd19c4397e373b693be67e7b11df1e",
)
SOURCE_REFS: Final[tuple[SourceRef, ...]] = (
    MATMUL_ALL_REDUCE_SOURCE,
    ALL_GATHER_MATMUL_V2_SOURCE,
    MATMUL_REDUCE_SCATTER_V2_SOURCE,
)

# Architectural tiling and HCCL handle limits.
CUBE_FRACTAL_ROWS: Final[int] = 16
MAX_MC2_INTERNAL_CHUNKS: Final[int] = 1024
MAX_HCCL_HANDLES: Final[int] = 63
HCCL_SLICE_CAP_BYTES: Final[int] = 256 * 1024 * 1024
TP_A5_M_TILE_ALIGN: Final[int] = 256
TP_L1_TILE_M: Final[int] = 256
TP_L1_TILE_N: Final[int] = 256
_QUANTIZED_WEIGHT_FORMATS: Final[frozenset[str]] = frozenset({
    "int8", "int4", "fp8_e4m3", "fp8_e5m2", "mxfp8", "mxfp4", "fp4_e2m1",
})
_X1_PORT_NAMES: Final[frozenset[str]] = frozenset({"x1", "x", "input", "activation"})
_X2_PORT_NAMES: Final[frozenset[str]] = frozenset({"x2", "weight", "w"})
_Y_PORT_NAMES: Final[frozenset[str]] = frozenset({"y", "output", "out"})
_AUXILIARY_PORT_TOKENS: Final[tuple[str, ...]] = ("scale", "bias", "offset")

TP_GATHER_IMPLS: Final[frozenset[str]] = frozenset({
    "mc2_all_gather_matmul",
    cann_symbols.AllGatherMatmulV2,
})
TP_ALL_REDUCE_IMPLS: Final[frozenset[str]] = frozenset({
    "mc2_matmul_all_reduce",
    "matmul_all_reduce_arch35",
})
TP_REDUCE_SCATTER_IMPLS: Final[frozenset[str]] = frozenset({
    "mc2_matmul_reduce_scatter",
    cann_symbols.MatmulReduceScatterV2,
})
TP_MC2_IMPLS: Final[frozenset[str]] = TP_GATHER_IMPLS | TP_ALL_REDUCE_IMPLS | TP_REDUCE_SCATTER_IMPLS


def column_shard_elements(rows: int, columns: int, world: int, owner_index: int) -> int:
    width, remainder = divmod(columns, world)
    return rows * (width + (owner_index < remainder))


def tp_auto_tiling(local_rows: int, aic_count: int) -> tuple[int, int]:
    rows_per_wave = CUBE_FRACTAL_ROWS * max(1, aic_count)
    waves = (local_rows + rows_per_wave - 1) // rows_per_wave
    return max(1, min(MAX_MC2_INTERNAL_CHUNKS, waves)), rows_per_wave


@dataclass(frozen=True, slots=True)
class _TpGeometry:
    kind: Literal["all_reduce", "all_gather_matmul", "matmul_reduce_scatter"]
    m_local: int
    m_full: int
    k_eff: int
    n_eff: int
    compute_prec: ComputePrecision
    a_elem_bytes: float
    y_elem_bytes: float
    comm_dtype: str
    comm_elem_bytes: float
    comm_quant_int8: bool
    weight_bytes: int
    weight_l2_resident: int
    weight_hbm_spill: int


def _pick_2d_port(
    ports: tuple[TensorPortContract, ...],
    preferred: frozenset[str],
    *,
    exclude: TensorPortContract | None = None,
    avoid: frozenset[str] = frozenset(),
) -> TensorPortContract | None:
    for port in ports:
        if port is not exclude and port.port_name in preferred and len(port.logical_shape) >= 2:
            return port
    for port in ports:
        if (
            port is not exclude
            and len(port.logical_shape) >= 2
            and port.port_name not in avoid
            and not any(tok in port.port_name for tok in _AUXILIARY_PORT_TOKENS)
        ):
            return port
    return None


def _matrix_dims(port: TensorPortContract) -> tuple[int, int]:
    rows = prod(port.logical_shape[:-1])
    cols = port.logical_shape[-1]
    if rows < 1 or cols < 1:
        raise ModelingError(f"mc2_tp_invalid_port_shape:{port.port_name}:{port.logical_shape}")
    return rows, cols


def _resolve_x1_dims(
    x1_port: TensorPortContract,
    x2_port: TensorPortContract | None,
    m_out: int,
    n_out: int,
    kind: Literal["all_reduce", "all_gather_matmul", "matmul_reduce_scatter"],
    world: int,
) -> tuple[int, int]:
    """Derive ``(m_in, k_eff)`` cleanly for 2D, 3D, or head-reshaped ``x1_port``."""
    x1_elems = prod(x1_port.logical_shape)
    if x1_elems < 1:
        raise ModelingError(f"mc2_tp_invalid_port_shape:{x1_port.port_name}:{x1_port.logical_shape}")
    if x2_port is not None:
        x2_elems = prod(x2_port.logical_shape)
        if x2_elems > 0 and x2_elems % n_out == 0:
            k_from_x2 = x2_elems // n_out
            if k_from_x2 > 0 and x1_elems % k_from_x2 == 0:
                return x1_elems // k_from_x2, k_from_x2
        return _matrix_dims(x1_port)
    expected_m = (
        m_out if kind == "all_reduce"
        else m_out * world if kind == "matmul_reduce_scatter"
        else (m_out // world if world > 0 and m_out % world == 0 else 0)
    )
    if expected_m > 0 and x1_elems % expected_m == 0:
        return expected_m, x1_elems // expected_m
    return _matrix_dims(x1_port)


def _resolve_tp_geometry(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: MoeDispatchKernelSpec, impl: str,
) -> _TpGeometry:
    x1_port = _pick_2d_port(op.input_ports, _X1_PORT_NAMES, avoid=_X2_PORT_NAMES)
    x2_port = _pick_2d_port(op.input_ports, _X2_PORT_NAMES, exclude=x1_port, avoid=_X1_PORT_NAMES)
    y_port = _pick_2d_port(op.output_ports, _Y_PORT_NAMES)
    if x1_port is None or y_port is None:
        raise ModelingError("mc2_tp_requires_typed_tensor_ports")
    m_out, n_out = _matrix_dims(y_port)
    world = len(op.hccl_group.value.ranks) if op.hccl_group.present and op.hccl_group.value.ranks else 1
    kind: Literal["all_reduce", "all_gather_matmul", "matmul_reduce_scatter"] = (
        "all_gather_matmul" if impl in TP_GATHER_IMPLS
        else "all_reduce" if impl in TP_ALL_REDUCE_IMPLS
        else "matmul_reduce_scatter"
    )
    m_in, k_in = _resolve_x1_dims(x1_port, x2_port, m_out, n_out, kind, world)
    if kind == "all_gather_matmul":
        if m_out < m_in:
            raise ModelingError(f"mc2_agmm_output_rows_lt_input:{m_out}<{m_in}")
        m_local, m_full = m_in, m_out
    elif kind == "all_reduce":
        if m_in != m_out:
            raise ModelingError(f"mc2_mmar_row_mismatch:{m_in}!={m_out}")
        m_local, m_full = m_in, m_in
    else:
        if m_in < m_out:
            raise ModelingError(f"mc2_mmrs_input_rows_lt_output:{m_in}<{m_out}")
        m_local, m_full = m_out, m_in

    x1_fmt = row_format(x1_port.dtype)
    y_fmt = row_format(y_port.dtype)
    if x2_port is not None and row_format(x2_port.dtype) in _QUANTIZED_WEIGHT_FORMATS:
        compute_prec = precision(x2_port.dtype)
    else:
        compute_prec = precision(x1_port.dtype)
    a_elem_bytes = dtype_bytes(x1_fmt)
    y_elem_bytes = dtype_bytes(y_fmt)
    comm_quant_mode = op.abi_binding.comm_quant_mode.value if op.abi_binding.comm_quant_mode.present else spec.comm_quant_mode
    comm_quant_int8 = kind == "all_reduce" and comm_quant_mode == COMM_QUANT_MODE_INT8
    if kind == "all_gather_matmul":
        comm_dtype, comm_elem_bytes = x1_fmt, a_elem_bytes
    elif comm_quant_int8:
        comm_dtype, comm_elem_bytes = "int8", dtype_bytes("int8")
    else:
        comm_dtype, comm_elem_bytes = y_fmt, y_elem_bytes

    if x2_port is not None:
        weight_bytes = x2_port.physical_bytes + x2_port.scale_bytes
    else:
        weight_bytes = ceil(k_in * n_out * dtype_bytes(row_format(spec.dispatch_dtype)))
    l2_cap = hw.microarch.value.l2_bytes if hw.microarch.present else 0
    weight_l2 = min(weight_bytes, l2_cap)
    weight_spill = max(0, weight_bytes - weight_l2)
    return _TpGeometry(
        kind, m_local, m_full, k_in, n_out, compute_prec, a_elem_bytes, y_elem_bytes,
        comm_dtype, comm_elem_bytes, comm_quant_int8, weight_bytes, weight_l2, weight_spill,
    )


def _compute_wave_slices(
    total_rows: int,
    wire_bytes_total: int,
    spec: MoeDispatchKernelSpec,
    hw: ResolvedHardwareEnv,
) -> tuple[int, ...]:
    if total_rows < 1:
        return ()
    aic_count = hw.microarch.value.aic_count if hw.microarch.present else 1
    if spec.internal_chunks > 0:
        chunks = spec.internal_chunks
    elif hw.soc_arch == "A5":
        chunks = max(1, ceil(total_rows / TP_A5_M_TILE_ALIGN))
    else:
        chunks, _ = tp_auto_tiling(total_rows, aic_count)
    min_handle_slices = max(1, ceil(wire_bytes_total / HCCL_SLICE_CAP_BYTES)) if wire_bytes_total > 0 else 1
    chunks = max(chunks, min_handle_slices)
    chunks = max(1, min(chunks, total_rows, MAX_HCCL_HANDLES))
    base, rem = divmod(total_rows, chunks)
    return tuple(base + (1 if idx < rem else 0) for idx in range(chunks))


def _matmul_stage(
    stage_id: str,
    tile_m: int,
    geo: _TpGeometry,
    *,
    cold_weight: bool,
    aic_barrier_ms: float,
    write_workspace: bool,
) -> LeafStageSpec:
    a_tile_bytes = ceil(tile_m * geo.k_eff * geo.a_elem_bytes)
    tiles_m = max(1, ceil(tile_m / TP_L1_TILE_M))
    tiles_n = max(1, ceil(geo.n_eff / TP_L1_TILE_N))
    mte1_bytes = a_tile_bytes * tiles_n + geo.weight_bytes * tiles_m
    fixpipe_bytes = ceil(tile_m * geo.n_eff * geo.y_elem_bytes)
    wt_hbm = geo.weight_bytes if cold_weight else geo.weight_hbm_spill
    wt_l2 = 0 if cold_weight else geo.weight_l2_resident
    work = ResourceWorkTerms(
        aic_flops=((geo.compute_prec, 2.0 * tile_m * geo.n_eff * geo.k_eff),),
        mte1_bytes=mte1_bytes,
        mte2_aic_bytes=a_tile_bytes + geo.weight_bytes,
        hbm_read_bytes=a_tile_bytes + wt_hbm,
        hbm_write_bytes=fixpipe_bytes if write_workspace else 0,
        l2_bytes=wt_l2,
        fixpipe_bytes=fixpipe_bytes,
    )
    return LeafStageSpec(stage_id, work, latency_ms=aic_barrier_ms)


def _allreduce_rounds(
    stage_prefix: str, tile_m: int, geo: _TpGeometry, route: FabricRouteBinding,
) -> tuple[WireRoundTraffic, WireRoundTraffic]:
    world = len(route.ranks)
    local = route.local_rank_index
    owned = column_shard_elements(tile_m, geo.n_eff, world, local)
    scale_extra = tile_m * FP32_SCALE_BYTES if geo.comm_quant_int8 else 0
    rs_out: list[DirectedPeerFlow] = []
    rs_in: list[DirectedPeerFlow] = []
    ag_out: list[DirectedPeerFlow] = []
    ag_in: list[DirectedPeerFlow] = []
    owned_bytes = ceil(owned * geo.comm_elem_bytes) + (scale_extra // world)
    for peer in range(world):
        if peer == local:
            continue
        peer_owned = column_shard_elements(tile_m, geo.n_eff, world, peer)
        peer_bytes = ceil(peer_owned * geo.comm_elem_bytes) + (scale_extra // world)
        if peer_bytes > 0:
            rs_out.append(DirectedPeerFlow(peer, peer_bytes))
            ag_in.append(DirectedPeerFlow(peer, peer_bytes))
        if owned_bytes > 0:
            rs_in.append(DirectedPeerFlow(peer, owned_bytes))
            ag_out.append(DirectedPeerFlow(peer, owned_bytes))
    rs_reduced = (world - 1) * ceil(owned * geo.comm_elem_bytes)
    return (
        WireRoundTraffic(f"{stage_prefix}_rs", tuple(rs_out), tuple(rs_in), reduced_bytes=rs_reduced),
        WireRoundTraffic(f"{stage_prefix}_ag", tuple(ag_out), tuple(ag_in), reduced_bytes=0),
    )


def _reduce_scatter_round(
    stage_prefix: str, tile_m: int, geo: _TpGeometry, route: FabricRouteBinding,
) -> WireRoundTraffic:
    world = len(route.ranks)
    local = route.local_rank_index
    recv_rows_base, recv_rows_rem = divmod(tile_m, world)
    local_rows = recv_rows_base + (1 if local < recv_rows_rem else 0)
    local_bytes = ceil(local_rows * geo.n_eff * geo.comm_elem_bytes)
    outgoing: list[DirectedPeerFlow] = []
    incoming: list[DirectedPeerFlow] = []
    for peer in range(world):
        if peer == local:
            continue
        peer_rows = recv_rows_base + (1 if peer < recv_rows_rem else 0)
        peer_bytes = ceil(peer_rows * geo.n_eff * geo.comm_elem_bytes)
        if peer_bytes > 0:
            outgoing.append(DirectedPeerFlow(peer, peer_bytes))
        if local_bytes > 0:
            incoming.append(DirectedPeerFlow(peer, local_bytes))
    return WireRoundTraffic(
        stage_prefix, tuple(outgoing), tuple(incoming), reduced_bytes=(world - 1) * local_bytes,
    )


def _allgather_round(
    stage_prefix: str, remote_tile_m: int, geo: _TpGeometry, route: FabricRouteBinding,
) -> WireRoundTraffic:
    world = len(route.ranks)
    local = route.local_rank_index
    peers = max(1, world - 1)
    total_bytes = ceil(remote_tile_m * geo.k_eff * geo.comm_elem_bytes)
    base, rem = divmod(total_bytes, peers)
    outgoing: list[DirectedPeerFlow] = []
    incoming: list[DirectedPeerFlow] = []
    peer_pos = 0
    for peer in range(world):
        if peer == local:
            continue
        share = base + (1 if peer_pos < rem else 0)
        peer_pos += 1
        if share > 0:
            outgoing.append(DirectedPeerFlow(peer, share))
            incoming.append(DirectedPeerFlow(peer, share))
    return WireRoundTraffic(stage_prefix, tuple(outgoing), tuple(incoming), reduced_bytes=0)


def build_tp_mc2_pipeline(
    op: PhysicalKernelOp, hw: ResolvedHardwareEnv, spec: MoeDispatchKernelSpec, impl: str,
) -> tuple[tuple[LeafStageSpec, ...], tuple[SyncEdge, ...], float]:
    """Build pipelined TP MC2 DAG strictly from typed tensor ports & fabric physics."""
    geo = _resolve_tp_geometry(op, hw, spec, impl)
    if spec.internal_chunks < 0:
        raise ValueError("mc2_tp_invalid_tiling")
    group = op.hccl_group.value if op.hccl_group.present else None
    if group is None or len(group.ranks) < 2:
        solo = _matmul_stage(
            "matmul_0", geo.m_full, geo, cold_weight=True, aic_barrier_ms=0.0, write_workspace=True,
        )
        return (solo,), (), 0.0
    if group.fabric_tier == "infer":
        raise ValueError("mc2_communication_requires_fabric_tier")
    route = resolve_fabric_route(hw, group, local_die=op.occurrence_key[2])
    aic_bar_ms = route.aic_barrier_us / 1_000.0
    captured = op.capture_mode == "aclgraph_full"
    comm_prec = precision(geo.comm_dtype)
    elem_block = max(1, int(ceil(geo.comm_elem_bytes)))
    ring_depth = MC2_TP_RING_DEPTH if (spec.independent_buffers or geo.kind == "all_reduce" or spec.internal_chunks == 0) else 1

    if geo.kind == "all_gather_matmul":
        local_mm = _matmul_stage(
            "local_matmul", geo.m_local, geo, cold_weight=True, aic_barrier_ms=0.0, write_workspace=True,
        )
        remote_rows = geo.m_full - geo.m_local
        if remote_rows <= 0:
            return (local_mm,), (), 0.0
        wire_total = ceil(remote_rows * geo.k_eff * geo.comm_elem_bytes)
        shard_bytes = ceil(geo.m_local * geo.k_eff * geo.comm_elem_bytes)
        tile_ms = _compute_wave_slices(remote_rows, wire_total, spec, hw)
        executor = resolve_hccl_executor(
            op, hw, route, collective="allgather", payload_bytes=shard_bytes, dtype=geo.comm_dtype, reduce_op="none",
        )
        waves: list[Mc2WaveSpec] = []
        link_floor_us = 0.0
        aicpu_gate: LeafStageSpec | None = None
        for idx, tile_m in enumerate(tile_ms):
            rd = _allgather_round(f"ag_{idx}", tile_m, geo, route)
            em = emit_wire_exchange_stages(
                route, executor, (rd,),
                WireExchangeOptions(
                    collective="allgather", captured=captured, charge_startup=(idx == 0),
                    charge_memory_copy=True, reduce_precision=comm_prec, reduce_block_bytes=elem_block,
                ),
            )
            comm_stage, aicpu_st = merge_wire_emission(f"comm_{idx}", em)
            if idx == 0 and aicpu_st is not None and comm_stage is not None:
                aicpu_gate = aicpu_st
            link_floor_us += em.link_floor_us
            mm_stage = _matmul_stage(
                f"matmul_{idx}", tile_m, geo, cold_weight=False, aic_barrier_ms=0.0, write_workspace=True,
            )
            waves.append(Mc2WaveSpec(
                idx, Slot.of(comm_stage) if comm_stage is not None else EMPTY_SLOT, (mm_stage,), EMPTY_SLOT,
            ))
        config = Mc2PipelineConfig(
            pattern="tp_comm_then_matmul",
            ring_depth=ring_depth,
            prologue_stages=(local_mm,),
        )
        dag = build_pipelined_mc2_dag(route, waves, config, link_floor_us=link_floor_us)
        if aicpu_gate is not None:
            # Gate comm_0 behind aicpu_launch without blocking local_matmul overlap.
            return (
                (aicpu_gate, *dag.stages),
                (SyncEdge(aicpu_gate.stage_id, "comm_0", "control"), *dag.sync_edges),
                dag.link_floor_us,
            )
        return dag.stages, dag.sync_edges, dag.link_floor_us

    # MatmulAllReduce / MatmulReduceScatterV2 (tp_matmul_then_comm).
    collective: CollectiveKind = "allreduce" if geo.kind == "all_reduce" else "reduce_scatter"
    wire_total = ceil(geo.m_full * geo.n_eff * geo.comm_elem_bytes)
    tile_ms = _compute_wave_slices(geo.m_full, wire_total, spec, hw)
    executor = resolve_hccl_executor(
        op, hw, route, collective=collective, payload_bytes=wire_total, dtype=geo.comm_dtype, reduce_op="sum",
    )
    waves = []
    link_floor_us = 0.0
    aicpu_gate = None
    for idx, tile_m in enumerate(tile_ms):
        mm_stage = _matmul_stage(
            f"matmul_{idx}", tile_m, geo, cold_weight=(idx == 0), aic_barrier_ms=aic_bar_ms, write_workspace=True,
        )
        rounds = (
            _allreduce_rounds(f"comm_{idx}", tile_m, geo, route)
            if geo.kind == "all_reduce"
            else (_reduce_scatter_round(f"comm_{idx}", tile_m, geo, route),)
        )
        em = emit_wire_exchange_stages(
            route, executor, rounds,
            WireExchangeOptions(
                collective=collective, captured=captured, charge_startup=(idx == 0),
                charge_memory_copy=True, reduce_precision=comm_prec, reduce_block_bytes=elem_block,
            ),
        )
        comm_stage, aicpu_st = merge_wire_emission(f"comm_{idx}", em)
        if idx == 0 and aicpu_st is not None and comm_stage is not None:
            aicpu_gate = aicpu_st
        link_floor_us += em.link_floor_us
        waves.append(Mc2WaveSpec(
            idx, EMPTY_SLOT, (mm_stage,), Slot.of(comm_stage) if comm_stage is not None else EMPTY_SLOT,
        ))
    config = Mc2PipelineConfig(pattern="tp_matmul_then_comm", ring_depth=ring_depth)
    dag = build_pipelined_mc2_dag(route, waves, config, link_floor_us=link_floor_us)
    if aicpu_gate is not None:
        return (
            (aicpu_gate, *dag.stages),
            (SyncEdge(aicpu_gate.stage_id, "comm_0", "control"), *dag.sync_edges),
            dag.link_floor_us,
        )
    return dag.stages, dag.sync_edges, dag.link_floor_us
