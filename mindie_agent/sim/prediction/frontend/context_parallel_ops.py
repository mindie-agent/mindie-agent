# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit context-parallel graph operations via pure SSA LogicalOpNode cores."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Literal

from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.sim.catalog.context_parallel import pcp_rank_chunk_ranges
from mindie_agent.sim.ir import op_contracts, op_enums, op_execution_contracts
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_specs import DcpLseMergeParams, vector_cast
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.fusion_regions import node_primary_shape
from mindie_agent.sim.prediction.ssa_builder import (
    LogicalGraphBuilder,
    SsaCollectiveKind,
)
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.workload import RequestView

from . import context_parallel_geometry as _geo


def _ssa_role(phase: str) -> LogicalRole:
    if phase == "draft_prefill":
        return "draft"
    if phase == "denoise_step":
        return "denoise"
    match phase:
        case "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify":
            return phase
        case _:
            raise ModelingError(f"unsupported_ssa_logical_role:{phase}")


def _norm_peers(peer_rows: Sequence[int] | None, rows: int, dp_width: int) -> tuple[int, ...]:
    return tuple(max(0, int(r)) for r in peer_rows) if peer_rows is not None else (max(0, int(rows)),) * max(1, int(dp_width))


def _with_kernel_symbol_node(node: LogicalOpNode, kernel: str) -> LogicalOpNode:
    sym = SymbolName(kernel)
    return replace(node, execution=replace(node.execution, lowering=replace(node.execution.lowering, kernel=Slot.of(sym), native_kinds=(sym,))))


def _with_source_node(node: LogicalOpNode, source: str) -> LogicalOpNode:
    return replace(node, execution=replace(node.execution, lowering=replace(node.execution.lowering, source=Slot.of(DeclarationSource(source)))))


def _declare_pcp_allgather_node(node: LogicalOpNode, pcp: int, source: str) -> LogicalOpNode:
    axis = Slot.of(AxisName("pcp"))
    node = replace(
        node,
        sharding=replace(node.sharding, group_axis=axis, comm_axis=axis, comm_group_size=Slot.of(pcp), collective=Slot.of("allgather")),
        semantics=Slot.of(CollectiveSemantics(collective_kind="allgather", comm_domain="pcp", ordered_group_ranks=())),
    )
    return _with_source_node(node, source)


def _emit_vector_node(
    *, prefix: str, name: str, stage: int, layer: int, requests: tuple[str, ...], mode: str, deps: tuple[str, ...],
    shape: tuple[int, ...], in_dtype: DTypeCode, out_dtype: DTypeCode | None = None, family: str = "elementwise",
    sharding: op_contracts.OpShardingContract = op_contracts.EMPTY_OP_SHARDING_CONTRACT,
    quant: op_contracts.OpQuantContract = op_contracts.EMPTY_OP_QUANT_CONTRACT,
    execution: op_execution_contracts.OpExecutionContract = op_execution_contracts.EMPTY_OP_EXECUTION_CONTRACT,
    stream: str = "", clear_ports: bool = False,
    input_specs: Sequence[TensorSpec] = (), bind_deps: bool = False,
) -> LogicalOpNode:
    builder = LogicalGraphBuilder(prefix=prefix, layer_idx=layer, role=_ssa_role(mode), stage=stage, requests=requests)
    eff_out = out_dtype if out_dtype is not None else in_dtype
    if bind_deps and deps:
        if len(input_specs) == len(deps):
            named_inputs = tuple(
                (
                    PortName(f"x{idx}" if idx else "x"),
                    builder.input(
                        f"x{idx}" if idx else "x", spec.shape, spec.dtype,
                        producer=NodeId(dep), port=PortName(spec.name),
                    ),
                )
                for idx, (dep, spec) in enumerate(zip(deps, input_specs, strict=True))
            )
        else:
            named_inputs = tuple(
                (
                    PortName(f"x{idx}" if idx else "x"),
                    builder.input(f"x{idx}" if idx else "x", shape, in_dtype, producer=NodeId(dep)),
                )
                for idx, dep in enumerate(deps)
            )
        out_call = Slot.of(NativeCallDeclaration(outputs=(TensorGeometry(PortName("output"), Slot.of(eff_out), Slot.of(shape)),)))
    else:
        named_inputs = ((PortName("x"), builder.input("x", shape, in_dtype)),)
        out_call = EMPTY_SLOT
    builder.native_vector(
        named_inputs, family=OpFamilyId(family), output_dtype=Slot.of(eff_out), native_call=out_call,
        extra_deps=tuple(NodeId(d) for d in deps), name=name, stream=stream,
    )
    (node,) = builder.emit_logical_nodes()
    eff_quant = replace(quant, input_format=quant.input_format if quant.input_format.present else Slot.of(op_enums.parse_numeric_format(in_dtype.value)), output_format=quant.output_format if quant.output_format.present else Slot.of(op_enums.parse_numeric_format(eff_out.value)))
    eff_exec = replace(execution, lowering=replace(execution.lowering, semantic_family=Slot.of(OpFamilyId(family))))
    eff_ports = op_contracts.EMPTY_OP_PORT_CONTRACT if clear_ports else replace(node.ports, input_bindings=EMPTY_SLOT)
    return replace(node, data_deps=deps, sharding=sharding, quant=eff_quant, execution=eff_exec, ports=eff_ports)


def _emit_comm_node(
    *, prefix: str, name: str, stage: int, layer: int, requests: tuple[str, ...], mode: str, deps: tuple[str, ...],
    kind: SsaCollectiveKind, axis: MeshAxisName, group_size: int, in_shape: tuple[int, ...], dtype: DTypeCode, dim: int = 0,
    received_extent: Slot[int] = EMPTY_SLOT, padded_extent: Slot[int] = EMPTY_SLOT, out_shape_override: tuple[int, ...] | None = None,
    sharding: op_contracts.OpShardingContract = op_contracts.EMPTY_OP_SHARDING_CONTRACT,
    execution: op_execution_contracts.OpExecutionContract = op_execution_contracts.EMPTY_OP_EXECUTION_CONTRACT,
    stream: str = "", clear_ports: bool = False,
) -> LogicalOpNode:
    builder = LogicalGraphBuilder(prefix=prefix, layer_idx=layer, role=_ssa_role(mode), stage=stage, requests=requests)
    x_in = builder.input("x", in_shape, dtype, producer=NodeId(deps[0]) if deps else None)
    builder.collective(x_in, kind=kind, axis=axis, group_size=group_size, dim=dim, received_extent=received_extent, padded_extent=padded_extent, name=name, stream=stream)
    (node,) = builder.emit_logical_nodes()
    eff_outs = node.logical_outputs
    if out_shape_override is not None and eff_outs and eff_outs[0].shape != out_shape_override:
        eff_outs = (TensorSpec(eff_outs[0].name, out_shape_override, dtype, round(math.prod(out_shape_override) * dtype_bytes(dtype.value))),)
    eff_ports = op_contracts.EMPTY_OP_PORT_CONTRACT if clear_ports else replace(node.ports, input_bindings=EMPTY_SLOT)
    return replace(node, data_deps=deps, logical_outputs=eff_outs, sharding=sharding, execution=execution, ports=eff_ports)


def emit_dcp_query_gather_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], mode: str, deps: tuple[str, ...],
    rows: int, local_heads: int, head_width: int, act_dtype: str, tp_gather: int, dp_width: int,
    pack_inputs: bool = False, q_replicate: bool = False, stream: str = "",
    peer_rows: Sequence[int] | None = None, local_dp_pos: int = 0, pcp_factor: int = 1,
    pack_input_specs: Sequence[TensorSpec] = (),
) -> tuple[tuple[LogicalOpNode, ...], str, int, int]:
    """Emit universal Q gather SSA nodes across ``dcp_tp`` (heads) and ``dcp_dp`` (tokens)."""
    del local_dp_pos, pcp_factor
    last, peers = deps[0], _norm_peers(peer_rows, rows, dp_width)
    total_rows, max_peer_rows = sum(peers), max(peers, default=0)
    if q_replicate:
        return (), last, local_heads * tp_gather, total_rows
    if tp_gather <= 1 and dp_width <= 1:
        return (), last, local_heads, max(0, int(rows))
    act_code, eff_heads, eff_rows, cur_deps = parse_dtype_code(act_dtype), local_heads, max(0, int(rows)), deps
    emitted: list[LogicalOpNode] = []
    if tp_gather > 1:
        if rows > 0:
            if pack_inputs:
                pack_node = _with_kernel_symbol_node(_emit_vector_node(
                    prefix=prefix, name="dcp_query_pack", stage=stage, layer=layer, requests=requests, mode=mode,
                    deps=cur_deps, shape=(rows, local_heads, head_width), in_dtype=act_code, family="elementwise",
                    input_specs=pack_input_specs, bind_deps=True,
                ), "_q_gather_prep_head_major_kernel")
                emitted.append(pack_node)
                cur_deps = (pack_node.op_id,)
            eff_heads = local_heads * tp_gather
            ag_node = _emit_comm_node(
                prefix=prefix, name="dcp_query_allgather", stage=stage, layer=layer, requests=requests, mode=mode, deps=cur_deps,
                kind="allgather", axis="dcp", group_size=tp_gather, dim=1, in_shape=(rows, local_heads, head_width), dtype=act_code,
                sharding=op_contracts.OpShardingContract(group_axis=Slot.of(AxisName("dcp_tp")), collective=Slot.of("allgather"), tp=Slot.of(tp_gather), comm_axis=Slot.of(AxisName("dcp")), comm_group_size=Slot.of(int(tp_gather))),
                stream=stream, clear_ports=True,
            )
            emitted.append(ag_node)
            last, cur_deps = ag_node.op_id, (ag_node.op_id,)
        else:
            eff_heads = local_heads * tp_gather
    if dp_width > 1:
        eff_rows, padded_rows = total_rows, max_peer_rows * dp_width
        local_in_rows = eff_rows // dp_width if eff_rows % dp_width == 0 else max_peer_rows
        dp_node = _emit_comm_node(
            prefix=prefix, name="dcp_dp_query_allgather", stage=stage, layer=layer, requests=requests, mode=mode, deps=cur_deps,
            kind="allgather", axis="dp", group_size=dp_width, dim=0, in_shape=(local_in_rows, eff_heads, head_width), dtype=act_code,
            padded_extent=Slot.of(padded_rows) if eff_rows % dp_width == 0 else EMPTY_SLOT,
            sharding=op_contracts.OpShardingContract(group_axis=Slot.of(AxisName("dcp_dp")), collective=Slot.of("allgather"), dp=Slot.of(dp_width), comm_axis=Slot.of(AxisName("dcp")), comm_group_size=Slot.of(int(dp_width))),
            stream=stream,
        )
        emitted.append(dp_node)
        last = dp_node.op_id
    return tuple(emitted), last, eff_heads, eff_rows


def emit_sfa_index_remap_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], mode: str, topk_dep: str,
    rows: int, topk: int, layer_dcp: int, interleave: int,
) -> LogicalOpNode:
    """Emit pure SSA Triton ``sparse_index_remap`` translating global Top-K indices to local DCP slots."""
    return _with_kernel_symbol_node(_emit_vector_node(
        prefix=prefix, name="sparse_index_remap", stage=stage, layer=layer, requests=requests, mode=mode,
        deps=(topk_dep,), shape=(rows, topk), in_dtype=DTypeCode.INT32, family="elementwise",
        sharding=op_contracts.OpShardingContract(dcp_degree=Slot.of(int(layer_dcp)), cp_interleave=Slot.of(int(interleave))),
        clear_ports=True,
    ), "_remap_sort")


def emit_sfa_prefill_kv_gather_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], mode: str, store_dep: str,
    prefill_context_rows: int, kv_row_bytes: float, layer_dcp: int, kv_dtype: str,
    name: str = "sfa_dcp_prefill_kv_gather", compact: bool = True,
) -> LogicalOpNode | None:
    """Emit pure SSA async compact/history KV block AllGather for chunked MLA or replicated SFA prefill."""
    if prefill_context_rows <= 0 or layer_dcp <= 1:
        return None
    kv_dt = str(kv_dtype or "").strip()
    if not kv_dt:
        raise ModelingError("sfa_prefill_kv_gather_dtype_required")
    row_width = int(round(kv_row_bytes if compact else kv_row_bytes / dtype_bytes(kv_dt)))
    return _emit_comm_node(
        prefix=prefix, name=name, stage=stage, layer=layer, requests=requests, mode=mode, deps=(store_dep,),
        kind="allgather", axis="dcp", group_size=layer_dcp, dim=0,
        in_shape=(max(1, prefill_context_rows // layer_dcp), row_width), dtype=parse_dtype_code(kv_dt),
        out_shape_override=(prefill_context_rows, row_width),
        sharding=op_contracts.OpShardingContract(
            group_axis=Slot.of(AxisName("cp")), comm_axis=Slot.of(AxisName("dcp")),
            collective=Slot.of("allgather"), comm_group_size=Slot.of(layer_dcp), dcp_degree=Slot.of(layer_dcp),
            dcp_row_shard=EMPTY_SLOT if compact else Slot.of(prefill_context_rows // layer_dcp),
        ),
        stream=_geo.CP_DECODE_COMM_STREAM, clear_ports=True,
    )


def _mtp_current_pairs(views: Sequence[RequestView], *, allow_q1: bool, window: int) -> tuple[int, float, tuple[op_contracts.SequenceLengthPair, ...]]:
    min_q, q_tokens, tri_pairs = (1 if allow_q1 else 2), 0, 0.0
    sequences: list[op_contracts.SequenceLengthPair] = []
    for v in views:
        qv = int(v.logical_q_len)
        if v.padding or qv < min_q or int(v.context) <= 0:
            continue
        q_tokens += qv
        sequences.append(op_contracts.SequenceLengthPair(qv, qv))
        ranges = tuple(v.query_ranges or ())
        if ranges and allow_q1:
            for lo_q, hi_q in ranges:
                for pos in range(int(lo_q), int(hi_q)):
                    tri_pairs += float(min(pos + 1, window) if window > 0 else pos + 1)
        elif window > 0 and window < qv:
            tri_pairs += float(window * (window + 1) // 2 + (qv - window) * window)
        else:
            tri_pairs += float(qv * (qv + 1) / 2.0)
    return q_tokens, tri_pairs, tuple(sequences)


def emit_mtp_current_attention_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], mode: str, deps: tuple[str, ...],
    views: Sequence[RequestView], local_heads: int, qk_dim: int, v_dim: int, act_dtype: str,
    stream: str = _geo.CP_DECODE_COMM_STREAM, allow_q1: bool = False, window: int = 0,
) -> LogicalOpNode:
    """Emit pure SSA CURRENT FIA ``LogicalOpNode`` on ``stream``."""
    q_tokens, tri_pairs, sequences = _mtp_current_pairs(views, allow_q1=allow_q1, window=window)
    act_code = parse_dtype_code(act_dtype)
    builder = LogicalGraphBuilder(prefix=prefix, layer_idx=layer, role=_ssa_role(mode), stage=stage, requests=requests)
    builder.attention(
        builder.input("q", (q_tokens, local_heads, qk_dim), act_code),
        builder.input("k", (q_tokens, local_heads, qk_dim), act_code),
        builder.input("v", (q_tokens, local_heads, v_dim), act_code),
        kind="attention", v_head_dim=v_dim, output_dtype=Slot.of(act_code), name="dcp_mtp_current_attention", stream=stream,
    )
    (node,) = builder.emit_logical_nodes()
    return replace(
        node, data_deps=deps,
        execution=op_execution_contracts.OpExecutionContract(attention=op_execution_contracts.OpAttentionContract(
            heads=Slot.of(local_heads), head_dim=Slot.of(qk_dim), v_head_dim=Slot.of(v_dim),
            sparse_mode=Slot.of(_geo.CAUSAL_SPARSE_MODE), sequences=sequences,
            logical_pairs=Slot.of(float(tri_pairs)), current_chunk_non_mla=Slot.of(True),
        )),
        sharding=op_contracts.OpShardingContract(local_heads=Slot.of(int(local_heads))),
        ports=replace(node.ports, input_bindings=EMPTY_SLOT),
    )


def _emit_dcp_lse_merge_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], mode: str, merge_deps: tuple[str, ...],
    out_rows: int, local_heads: int, v_dim: int, act_dtype: str, dcp_total: int, fast: bool,
    current_rows: int, cp_interleave: Slot[int],
) -> tuple[tuple[LogicalOpNode, ...], str]:
    merge_out_dtype = "fp32" if fast else act_dtype
    merge_kernel = "_fused_merge_kernel" if fast else "_fused_dcp_lse_combine_kernel"
    merge, merge_shape = DcpLseMergeParams(dcp_total, local_heads, current_rows, fast), (out_rows, local_heads, v_dim)
    builder = LogicalGraphBuilder(prefix=prefix, layer_idx=layer, role=_ssa_role(mode), stage=stage, requests=requests)
    (merge_val,) = builder.native_vector(
        ((PortName("x"), builder.input("x", merge_shape, parse_dtype_code(act_dtype))),),
        family=OpFamilyId("attention_merge"), output_dtype=Slot.of(parse_dtype_code(merge_out_dtype)),
        extra_deps=tuple(NodeId(d) for d in merge_deps), name="dcp_lse_merge",
    )
    need_cast = fast and str(act_dtype).strip().lower() not in {"fp32", "float32"}
    if need_cast:
        builder.vector_ssa(
            (vector_cast("y", "x", merge_shape, DTypeCode.FP32, parse_dtype_code(act_dtype)),),
            {PortName("x"): merge_val}, name="dcp_lse_merge_cast", family=OpFamilyId("cast"),
        )
    emitted = builder.emit_logical_nodes()
    merge_sharding = op_contracts.OpShardingContract(cp=Slot.of(dcp_total), cp_interleave=cp_interleave)
    merge_node = _with_kernel_symbol_node(replace(
        emitted[0], data_deps=merge_deps, sharding=merge_sharding,
        quant=op_contracts.OpQuantContract(output_format=Slot.of(op_enums.parse_numeric_format(merge_out_dtype))),
        execution=op_execution_contracts.OpExecutionContract(kernels=Slot.of(KernelExecutionDeclarations(dcp_lse_merge=Slot.of(merge)))),
        ports=replace(emitted[0].ports, input_bindings=EMPTY_SLOT),
    ), merge_kernel)
    if not need_cast:
        return (merge_node,), merge_node.op_id
    cast_node = replace(
        emitted[1], sharding=merge_sharding,
        quant=op_contracts.OpQuantContract(input_format=Slot.of(DTypeCode.FP32), output_format=Slot.of(op_enums.parse_numeric_format(act_dtype))),
        execution=op_execution_contracts.OpExecutionContract(lowering=op_execution_contracts.OpLoweringContract(native_kinds=(SymbolName("Cast"),))),
        ports=replace(emitted[1].ports, input_bindings=EMPTY_SLOT),
    )
    return (merge_node, cast_node), cast_node.op_id


def emit_dcp_output_exchange_combine_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], mode: str, deps: tuple[str, ...],
    rows: int, local_heads: int, v_dim: int, act_dtype: str, pcp_factor: int, tp_gather: int, dp_width: int,
    local_current_dep: str | None = None,
    meta_extra: Sequence[tuple[Literal["cp_interleave", "gqa_chunked_prefill_dcp"], int]] = (),
    cp_interleave: Slot[int] = EMPTY_SLOT, peer_rows: Sequence[int] | None = None, local_dp_pos: int = 0,
    stream: str = "", merge_rows: int | None = None, prior_nodes: Sequence[LogicalOpNode] = (),
    current_rows_override: int | None = None,
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Emit pure SSA pack -> AllToAll (tp*dp) -> AllGather (pcp) -> fused LSE combine nodes."""
    dcp_total = max(1, int(pcp_factor) * int(tp_gather) * int(dp_width))
    if dcp_total <= 1:
        return (), deps[0]
    a2a_degree, peers = max(1, int(tp_gather) * int(dp_width)), _norm_peers(peer_rows, rows, dp_width)
    local_rows = peers[local_dp_pos] if 0 <= int(local_dp_pos) < len(peers) else max(0, int(rows))
    ragged_dp, elem_bytes = (int(dp_width) > 1 and len(set(peers)) > 1), dtype_bytes(act_dtype)
    fast = _geo.is_fast_sfa_dcp_exchange(
        pcp_factor=pcp_factor, dp_width=dp_width, tp_gather=tp_gather,
        local_heads=local_heads, v_dim=v_dim, act_dtype=act_dtype, defer_combine=local_current_dep is not None,
    )
    lse_wire = _geo.FAST_LSE_WIRE_BYTES if (fast or int(elem_bytes) == _geo.FP32_BYTES) else _geo.GENERIC_LSE_WIRE_BYTES
    row_packed_bytes = float(v_dim) * elem_bytes + float(lse_wire)
    packed_rows, packed_heads = max(1, sum(peers)), max(1, int(local_heads)) * max(1, int(tp_gather))
    pack_kernel = "_pack_t1_peer" if (fast and packed_rows == 1) else "_pack_token_peer" if fast else "_pack_dcp_output_lse_kernel"
    act_code = parse_dtype_code(act_dtype)
    pack_node = _with_kernel_symbol_node(_emit_vector_node(
        prefix=prefix, name="dcp_output_pack", stage=stage, layer=layer, requests=requests, mode=mode,
        deps=deps, shape=(packed_rows, packed_heads, v_dim), in_dtype=act_code, family="elementwise", stream=stream,
    ), pack_kernel)
    emitted: list[LogicalOpNode] = [pack_node]
    cur_dep = pack_node.op_id
    if a2a_degree > 1:
        a2a_family: Literal["alltoall", "alltoallv"] = "alltoallv" if ragged_dp else "alltoall"
        peer_traffic = (
            Slot.of(op_contracts.PeerTraffic(
                rows=tuple(op_contracts.PeerTrafficRow(src, tuple(
                    0.0 if src == dst else float(peers[dst // max(1, int(tp_gather))] * local_heads) * row_packed_bytes
                    for dst in range(a2a_degree)
                )) for src in range(a2a_degree)),
                model=Slot.of("matrix"),
            )) if ragged_dp else EMPTY_SLOT
        )
        a2a_node = _emit_comm_node(
            prefix=prefix, name="dcp_output_alltoall", stage=stage, layer=layer, requests=requests, mode=mode, deps=(cur_dep,),
            kind=a2a_family, axis="dcp", group_size=a2a_degree, dim=0, in_shape=(max(0, local_rows), local_heads, v_dim),
            dtype=act_code, received_extent=Slot.of(max(0, local_rows)),
            sharding=op_contracts.OpShardingContract(group_axis=Slot.of(AxisName("dcp_a2a")), comm_axis=Slot.of(AxisName("dcp")), comm_group_size=Slot.of(int(a2a_degree)), peer_traffic=peer_traffic, tp=Slot.of(tp_gather), dp=Slot.of(dp_width), pcp=Slot.of(pcp_factor), collective=Slot.of(a2a_family)),
            execution=op_execution_contracts.OpExecutionContract(lowering=op_execution_contracts.OpLoweringContract(source=Slot.of(DeclarationSource("sfa_dcp_exchange" if fast else "dcp_a2a_fused"))), memory=op_execution_contracts.OpMemoryContract(row_bytes=Slot.of(row_packed_bytes))),
            stream=stream, clear_ports=True,
        )
        emitted.append(a2a_node)
        cur_dep = a2a_node.op_id
    if pcp_factor > 1:
        pcp_batch = (1, a2a_degree) if a2a_degree > 1 else (1,)
        pcp_in = pcp_batch + (max(0, local_rows), local_heads, v_dim)
        pcp_node = _emit_comm_node(
            prefix=prefix, name="dcp_pcp_allgather", stage=stage, layer=layer, requests=requests, mode=mode, deps=(cur_dep,),
            kind="allgather", axis="pcp", group_size=pcp_factor, dim=0, in_shape=pcp_in, dtype=act_code,
            sharding=op_contracts.OpShardingContract(group_axis=Slot.of(AxisName("dcp_pcp")), collective=Slot.of("allgather"), pcp=Slot.of(pcp_factor), comm_axis=Slot.of(AxisName("dcp")), comm_group_size=Slot.of(int(pcp_factor))),
            stream=stream, clear_ports=True,
        )
        emitted.append(pcp_node)
        cur_dep = pcp_node.op_id
    out_rows = local_rows if merge_rows is None else max(0, int(merge_rows))
    if out_rows <= 0:
        return tuple(emitted), cur_dep
    merge_deps = (cur_dep, local_current_dep) if local_current_dep is not None else (cur_dep,)
    if not cp_interleave.present:
        cp_interleave = next((Slot.of(value) for key, value in meta_extra if key == "cp_interleave"), EMPTY_SLOT)
    if current_rows_override is not None:
        current_rows = current_rows_override
    elif local_current_dep is not None:
        curr_n = next((n for n in reversed(prior_nodes) if n.op_id == local_current_dep), None)
        curr_shape = node_primary_shape(curr_n) if curr_n is not None else ()
        current_rows = min(out_rows, max(0, int(curr_shape[0]))) if curr_shape else out_rows
    else:
        current_rows = 0
    merge_nodes, last_id = _emit_dcp_lse_merge_logical(
        prefix=prefix, stage=stage, layer=layer, requests=requests, mode=mode, merge_deps=merge_deps,
        out_rows=out_rows, local_heads=local_heads, v_dim=v_dim, act_dtype=act_dtype,
        dcp_total=dcp_total, fast=fast, current_rows=current_rows, cp_interleave=cp_interleave,
    )
    emitted.extend(merge_nodes)
    return tuple(emitted), last_id


def emit_v41_pcp_c2_ring_gather_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], mode: str, deps: tuple[str, ...],
    views: Sequence[RequestView], pcp: int, compressor_width: int, head_dim: int, min_send_rows: int = 0,
) -> LogicalOpNode | None:
    """Emit pure SSA ``V41PCPC2Metadata`` per-peer deduplicated segment-end + 32-row tail gather."""
    if pcp <= 1 or not any(v.phase == "prefill" for v in views):
        return None
    peer_counts = [0] * pcp
    for v in views:
        gq = int(v.global_q_len or v.q_len)
        if gq <= 0:
            continue
        if v.phase == "prefill":
            tail_start = max(0, gq - _geo.V41_STATE_RING_ROWS)
            for r in range(pcp):
                unique_rows: set[int] = set()
                for start, stop in pcp_rank_chunk_ranges(gq, pcp, r):
                    if stop > start:
                        unique_rows.update(range(max(start, tail_start), stop))
                        unique_rows.add(stop - 1)
                peer_counts[r] += len(unique_rows)
        else:
            for r in range(pcp):
                peer_counts[r] += min(gq, _geo.V41_STATE_RING_ROWS)
    send_rows = max(1, max(peer_counts, default=0), max(0, int(min_send_rows)))
    row_elems = 2 * max(1, int(compressor_width)) * max(1, int(head_dim))
    ag_node = _declare_pcp_allgather_node(_emit_comm_node(
        prefix=prefix, name="pcp_c2_ring_tail_gather", stage=stage, layer=layer, requests=requests, mode=mode,
        deps=deps, kind="allgather", axis="pcp", group_size=pcp, dim=0, in_shape=(send_rows, row_elems), dtype=DTypeCode.FP32, clear_ports=True,
    ), pcp, "dsa_v41_cp.V41PCPC2Metadata")
    return replace(ag_node, sharding=replace(
        ag_node.sharding, pcp_c2_ring_rows=Slot.of(_geo.V41_STATE_RING_ROWS),
        pcp_c2_peer_send_counts=tuple(peer_counts), pcp_c2_send_rows=Slot.of(int(send_rows)),
    ))


def emit_v41_pcp_c2_ring_write_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], mode: str, deps: tuple[str, ...],
    views: Sequence[RequestView], compressor_width: int, head_dim: int, num_ring_rows: int = 0,
) -> LogicalOpNode | None:
    """Emit pure SSA post-pool persistent ring update over global request tails."""
    genuine = sum(min(max(0, int(v.global_q_len or v.q_len)), _geo.V41_STATE_RING_ROWS) for v in views)
    ring_rows = max(0, int(num_ring_rows)) or genuine
    if ring_rows <= 0:
        return None
    row_elems = 2 * max(1, int(compressor_width)) * max(1, int(head_dim))
    return _with_source_node(_emit_vector_node(
        prefix=prefix, name="pcp_c2_ring_write", stage=stage, layer=layer, requests=requests, mode=mode,
        deps=deps, shape=(ring_rows, row_elems), in_dtype=DTypeCode.FP32, family="elementwise",
        sharding=op_contracts.OpShardingContract(pcp_c2_ring_write_rows=Slot.of(int(ring_rows)), pcp_c2_genuine_ring_writes=Slot.of(int(genuine))),
        clear_ports=True,
    ), "dsa_v41_cp.write_pcp_ring_rows")


def emit_pcp_restore_unpermute_logical(
    *, prefix: str, name: str, stage: int, layer: int, requests: tuple[str, ...], mode: str, dep: str,
    global_rows: int, row_bytes: float, dtype: str, stream: str = "",
    meta_extra: Sequence[tuple[Literal["pcp_zero_mask_padding"], bool]] = (),
) -> LogicalOpNode | None:
    """Emit pure SSA ``index_select(hidden_restore_idx)`` after PCP DualChunkSwap AllGather."""
    del meta_extra
    if global_rows <= 0:
        return None
    dt = str(dtype or "").strip()
    if not dt:
        raise ModelingError(f"pcp_restore_dtype_required:{name}")
    width = max(1, int(round(row_bytes / max(1.0, dtype_bytes(dt)))))
    return _emit_vector_node(
        prefix=prefix, name=name, stage=stage, layer=layer, requests=requests, mode=mode, deps=(dep,),
        shape=(global_rows, width), in_dtype=parse_dtype_code(dt), family="elementwise",
        sharding=op_contracts.OpShardingContract(pcp_restore=Slot.of(True)), stream=stream, clear_ports=True,
    )


def emit_pcp_kv_allgather_logical(
    *, op_id: str, source: str, stage: int, layer: int, requests: tuple[str, ...],
    phase: str, rows: int, width: int, pcp: int, dtype: str,
) -> LogicalOpNode:
    """Emit pure SSA PCP KV AllGather ``LogicalOpNode``."""
    node = _declare_pcp_allgather_node(_emit_comm_node(
        prefix="", name=op_id, stage=stage, layer=layer, requests=requests, mode=phase, deps=(source,),
        kind="allgather", axis="pcp", group_size=pcp, dim=0, in_shape=(rows, width), dtype=parse_dtype_code(dtype),
    ), pcp, "attention_cp.gather_kv")
    return replace(node, sharding=replace(node.sharding, pcp_peer_rows=Slot.of(rows)))


def emit_pcp_hidden_gather_restore_logical(
    *, prefix: str, gather_name: str, restore_name: str, stage: int, layer: int,
    requests: tuple[str, ...], mode: str, dep: str, local_rows: int, global_rows: int, hidden: int,
    pcp: int, act_dtype: str, runtime: Software | None = None, source: str = "", stream: str = "",
    restore: bool = True, per_peer_rows: int | None = None,
    restore_meta: Sequence[tuple[Literal["pcp_zero_mask_padding"], bool]] = (),
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Emit pure SSA PCP hidden-state AllGather + optional INT8 quant/dequant + restore."""
    if pcp <= 1 or global_rows <= 0:
        return (), dep
    per_peer = max(1, int(per_peer_rows)) if per_peer_rows is not None else max(int(local_rows), (int(global_rows) + int(pcp) - 1) // int(pcp))
    eb = dtype_bytes(act_dtype)
    quantized = _geo.pcp_quantized_allgather_enabled(runtime) and eb >= 2
    emitted, cur = list[LogicalOpNode](), dep
    if quantized:
        q_node = _emit_vector_node(
            prefix=prefix, name=f"{gather_name}_quant", stage=stage, layer=layer, requests=requests, mode=mode,
            deps=(cur,), shape=(per_peer, hidden), in_dtype=parse_dtype_code(act_dtype), out_dtype=DTypeCode.INT8, family="quantize",
            quant=op_contracts.OpQuantContract(
                input_format=Slot.of(op_enums.parse_numeric_format(act_dtype)),
                output_format=Slot.of(DTypeCode.INT8),
                scale_dtype=Slot.of(DTypeCode.FP32),
                activation_scale_bytes=Slot.of(float(per_peer * _geo.FP32_BYTES)),
            ),
            stream=stream, clear_ports=True,
        )
        emitted.append(q_node)
        cur, wire_dt = q_node.op_id, DTypeCode.INT8
    else:
        if not str(act_dtype or "").strip():
            raise ModelingError(f"pcp_hidden_gather_dtype_required:{gather_name}")
        wire_dt = parse_dtype_code(str(act_dtype).strip())
    ag_node = _declare_pcp_allgather_node(_emit_comm_node(prefix=prefix, name=gather_name, stage=stage, layer=layer, requests=requests, mode=mode, deps=(cur,), kind="allgather", axis="pcp", group_size=pcp, dim=0, in_shape=(per_peer, hidden), dtype=wire_dt, stream=stream, clear_ports=True), pcp, source)
    ag_node = replace(ag_node, sharding=replace(ag_node.sharding, pcp_peer_rows=Slot.of(per_peer)))
    emitted.append(ag_node)
    cur = ag_node.op_id
    if quantized:
        if not str(act_dtype or "").strip():
            raise ModelingError(f"pcp_hidden_dequant_dtype_required:{gather_name}")
        act_dt = str(act_dtype).strip()
        dq_node = _emit_vector_node(
            prefix=prefix, name=f"{gather_name}_dequant", stage=stage, layer=layer, requests=requests, mode=mode,
            deps=(cur,), shape=(per_peer * pcp, hidden), in_dtype=DTypeCode.INT8, out_dtype=parse_dtype_code(act_dt), family="vector",
            quant=op_contracts.OpQuantContract(
                input_format=Slot.of(DTypeCode.INT8),
                output_format=Slot.of(op_enums.parse_numeric_format(act_dt)),
                scale_dtype=Slot.of(DTypeCode.FP32),
            ),
            stream=stream, clear_ports=True,
        )
        emitted.append(dq_node)
        cur = dq_node.op_id
    if restore:
        rest_node = emit_pcp_restore_unpermute_logical(
            prefix=prefix, name=restore_name, stage=stage, layer=layer, requests=requests, mode=mode, dep=cur,
            global_rows=global_rows, row_bytes=float(hidden) * eb, dtype=act_dtype, stream=stream, meta_extra=restore_meta,
        )
        if rest_node is not None:
            emitted.append(rest_node)
            cur = rest_node.op_id
    return tuple(emitted), cur


def emit_pcp_o_proj_weight_allgather_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], mode: str, deps: tuple[str, ...],
    weight_bytes: float, pcp: int, weight_dtype: str,
) -> LogicalOpNode:
    """Emit pure SSA overlapped PCP o_proj weight AllGather in prefill."""
    wt_dt = str(weight_dtype or "").strip()
    if not wt_dt:
        raise ModelingError("pcp_o_proj_weight_dtype_required")
    total_b = max(1, int(round(weight_bytes)))
    ag_node = _emit_comm_node(
        prefix=prefix, name="pcp_o_proj_weight_allgather", stage=stage, layer=layer, requests=requests,
        mode=mode, deps=deps, kind="allgather", axis="pcp", group_size=pcp, dim=0,
        in_shape=(max(1, total_b // max(1, pcp)),), dtype=parse_dtype_code(wt_dt),
        out_shape_override=(total_b,), stream=_geo.CP_WEIGHT_STREAM, clear_ports=True,
    )
    return _declare_pcp_allgather_node(ag_node, pcp, "weight_switch/o_proj.py")
