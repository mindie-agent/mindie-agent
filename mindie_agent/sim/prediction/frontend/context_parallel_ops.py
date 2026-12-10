# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit context-parallel graph operations."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Literal

from mindie_agent.sim.catalog.attention_common import comm_op
from mindie_agent.sim.catalog.context_parallel import (
    pcp_rank_chunk_ranges,
)
from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_specs import DcpLseMergeParams, vector_cast
from mindie_agent.sim.ir.logical_graph import LogicalRole
from mindie_agent.sim.ir.op_contracts import (
    OpQuantContract,
    OpShardingContract,
    PeerTraffic,
    PeerTrafficRow,
    SequenceLengthPair,
)
from mindie_agent.sim.ir.op_domain_contracts import DeclarationSource
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.context_parallel_builders import (
    pcp_uniform_peer_rows as pcp_uniform_peer_rows,
)
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.workload import RequestView

from .context_parallel_geometry import (
    CAUSAL_SPARSE_MODE,
    CP_DECODE_COMM_STREAM,
    CP_WEIGHT_STREAM,
    DEQUANT_VECTOR_OPS,
    FAST_LSE_WIRE_BYTES,
    FP32_BYTES,
    GENERIC_LSE_WIRE_BYTES,
    INT8_BYTES,
    INT32_BYTES,
    PACK_LSE_OPS,
    QUANT_VECTOR_OPS,
    REMAP_VECTOR_OPS,
    RING_WRITE_VECTOR_OPS,
    SOFTMAX_VECTOR_OPS_PER_PAIR,
    UNPERMUTE_VECTOR_OPS,
    V41_STATE_RING_ROWS,
    is_fast_sfa_dcp_exchange,
    pcp_quantized_allgather_enabled,
)


def _ssa_role(phase: str) -> LogicalRole:
    match phase:
        case (
            "prefill" | "decode" | "mixed" | "denoise"
            | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify"
        ):
            return phase
        case "draft_prefill":
            return "draft"
        case _:
            raise ModelingError(f"unsupported_ssa_logical_role:{phase}")


def emit_dcp_query_gather(
    ops: list[OpSpec], *, prefix: str, stage: int, layer: int,
    requests: tuple[str, ...], mode: str, deps: tuple[str, ...],
    rows: int, local_heads: int, head_width: int, act_dtype: str,
    tp_gather: int, dp_width: int, pack_inputs: bool = False,
    q_replicate: bool = False, stream: str = "",
    peer_rows: Sequence[int] | None = None,
    local_dp_pos: int = 0, pcp_factor: int = 1,
) -> tuple[str, int, int]:
    """Emit universal Q gather across ``dcp_tp`` (heads) and ``dcp_dp`` (tokens)."""
    last = deps[0]
    norm_peers = (tuple(max(0, int(r)) for r in peer_rows)
                  if peer_rows is not None else (max(0, int(rows)),) * max(1, int(dp_width)))
    total_rows = sum(norm_peers)
    max_peer_rows = max(norm_peers, default=0)
    if q_replicate:
        return last, local_heads * tp_gather, total_rows
    if tp_gather <= 1 and dp_width <= 1:
        return last, local_heads, max(0, int(rows))
    elem_bytes = dtype_bytes(act_dtype)
    eff_heads = local_heads
    eff_rows = max(0, int(rows))
    cur_deps = deps
    if tp_gather > 1:
        if rows > 0:
            if pack_inputs:
                size = float(rows * local_heads * head_width) * elem_bytes
                pack_op = OpSpec(
                    op_id=f"{prefix}.dcp_query_pack", deps=cur_deps,
                    stage=stage, layer=layer, requests=requests, phase=mode,
                    family="elementwise", recipe="dcp_query_pack",
                    semantic_shape=(rows, local_heads, head_width),
                    local_shape=(rows, local_heads, head_width),
                    padded_shape=(rows, local_heads, head_width),
                    launch_shape=(rows, local_heads, head_width),
                    hbm_bytes=2.0 * size, mte2_bytes=size, mte3_bytes=size,
                    dtype=act_dtype, stream=stream, precision_abi=EMPTY_SLOT,
                )
                pack_op = _with_kernel_symbol(pack_op, "_q_gather_prep_head_major_kernel")
                ops.append(pack_op)
                cur_deps = (pack_op.op_id,)
            wire = float(rows * local_heads * head_width) * elem_bytes * float(tp_gather - 1)
            eff_heads = local_heads * tp_gather
            ag = replace(
                comm_op(
                    op_id=f"{prefix}.dcp_query_allgather",
                    deps=cur_deps, stage=stage, layer=layer, requests=requests,
                    family="allgather", phase=mode, recipe="dcp_query_allgather",
                    link_bytes=wire, dtype=act_dtype, shape=(rows, eff_heads, head_width),
                    sharding=OpShardingContract(
                        group_axis=Slot.of(AxisName("dcp_tp")), collective=Slot.of("allgather"),
                        tp=Slot.of(tp_gather), comm_axis=Slot.of(AxisName("dcp")),
                        comm_group_size=Slot.of(int(tp_gather)),
                    ),
                ),
                stream=stream,
            )
            ops.append(ag)
            last = ag.op_id
            cur_deps = (last,)
        else:
            eff_heads = local_heads * tp_gather
    if dp_width > 1:
        wire = float(max_peer_rows * eff_heads * head_width) * elem_bytes * float(dp_width - 1)
        eff_rows = total_rows
        padded_rows = max_peer_rows * dp_width
        dp_ag = replace(
            comm_op(
                op_id=f"{prefix}.dcp_dp_query_allgather",
                deps=cur_deps, stage=stage, layer=layer, requests=requests,
                family="allgather", phase=mode, recipe="dcp_dp_query_allgather",
                link_bytes=wire, dtype=act_dtype, shape=(eff_rows, eff_heads, head_width),
                sharding=OpShardingContract(
                    group_axis=Slot.of(AxisName("dcp_dp")), collective=Slot.of("allgather"),
                    dp=Slot.of(dp_width), comm_axis=Slot.of(AxisName("dcp")),
                    comm_group_size=Slot.of(int(dp_width)),
                ),
            ),
            stream=stream,
            padded_shape=(padded_rows, eff_heads, head_width),
            launch_shape=(padded_rows, eff_heads, head_width),
        )
        ops.append(dp_ag)
        last = dp_ag.op_id
    return last, eff_heads, eff_rows


def emit_sfa_index_remap(
    ops: list[OpSpec], *, prefix: str, stage: int, layer: int,
    requests: tuple[str, ...], mode: str, topk_dep: str,
    rows: int, topk: int, layer_dcp: int, interleave: int,
) -> str:
    """Triton ``sparse_index_remap`` translating global Top-K indices to local DCP slots."""
    elems = max(1, int(rows)) * max(1, int(topk))
    nbytes = float(elems * INT32_BYTES)
    remap = vector_op(
        op_id=f"{prefix}.sparse_index_remap", deps=(topk_dep,),
        stage=stage, layer=layer, requests=requests, elements=elems,
        ops_per_element=REMAP_VECTOR_OPS, dtype="int32", family="elementwise",
        phase=mode, recipe="sparse_index_remap", shape=Slot.of((rows, topk)),
        read_bytes_override=Slot.of(nbytes) if nbytes is not None else EMPTY_SLOT, write_bytes_override=Slot.of(nbytes) if nbytes is not None else EMPTY_SLOT,
    )
    remap = _with_kernel_symbol(remap.with_sharding(replace(
        remap.sharding, dcp_degree=Slot.of(int(layer_dcp)), cp_interleave=Slot.of(int(interleave)),
    )), "_remap_sort")
    ops.append(remap)
    return remap.op_id


def emit_sfa_prefill_kv_gather(
    ops: list[OpSpec], *, prefix: str, stage: int, layer: int,
    requests: tuple[str, ...], mode: str, store_dep: str,
    prefill_context_rows: int, kv_row_bytes: float, layer_dcp: int,
    kv_dtype: str, recipe: str = "sfa_dcp_prefill_kv_gather",
) -> str:
    """Async compact/history KV block AllGather for dense chunked MLA or replicated SFA prefill."""
    if prefill_context_rows <= 0 or layer_dcp <= 1:
        return store_dep
    kv_dt = str(kv_dtype or "").strip()
    if not kv_dt:
        raise ModelingError("sfa_prefill_kv_gather_dtype_required")
    wire = float(prefill_context_rows) * float(kv_row_bytes) * float(layer_dcp - 1) / float(layer_dcp)
    compact = recipe == "sfa_dcp_prefill_kv_gather"
    row_width = int(round(kv_row_bytes if compact else kv_row_bytes / dtype_bytes(kv_dt)))
    gather = comm_op(
        op_id=f"{prefix}.{recipe}", deps=(store_dep,),
        stage=stage, layer=layer, requests=requests, family="allgather",
        phase=mode, recipe=recipe, link_bytes=wire,
        dtype=kv_dt,
        shape=(prefill_context_rows, row_width),
    )
    gather = replace(
        gather, stream=CP_DECODE_COMM_STREAM,
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("cp")), comm_axis=Slot.of(AxisName("dcp")), collective=Slot.of("allgather"),
            comm_group_size=Slot.of(layer_dcp), dcp_degree=Slot.of(layer_dcp),
            dcp_row_shard=EMPTY_SLOT if compact else Slot.of(prefill_context_rows // layer_dcp),
        ),
    )
    ops.append(gather)
    return gather.op_id


def emit_mtp_current_attention(
    ops: list[OpSpec], *, prefix: str, stage: int, layer: int,
    requests: tuple[str, ...], mode: str, deps: tuple[str, ...],
    views: Sequence[RequestView], local_heads: int, qk_dim: int, v_dim: int,
    kv_row_bytes: float, act_dtype: str,
    stream: str = CP_DECODE_COMM_STREAM, allow_q1: bool = False, window: int = 0,
) -> str:
    """CURRENT FIA on ``stream`` (local heads, disjoint causal current-token pairs)."""
    min_q = 1 if allow_q1 else 2
    q_tokens = 0
    tri_pairs = 0.0
    sequences = []
    for v in views:
        if v.padding:
            continue
        qv = int(v.logical_q_len)
        if qv < min_q or int(v.context) <= 0:
            continue
        q_tokens += qv
        sequences.append((qv, qv))
        ranges = tuple(v.query_ranges or ())
        if ranges and allow_q1:
            for lo_q, hi_q in ranges:
                for pos in range(int(lo_q), int(hi_q)):
                    attend = pos + 1
                    tri_pairs += float(min(attend, window) if window > 0 else attend)
        elif window > 0 and window < qv:
            tri_pairs += float(window * (window + 1) // 2 + (qv - window) * window)
        else:
            tri_pairs += float(qv * (qv + 1) / 2.0)
    elem_bytes = dtype_bytes(act_dtype)
    q_read = float(q_tokens * local_heads * qk_dim) * elem_bytes
    kv_read = float(q_tokens) * float(kv_row_bytes)
    out_write = float(q_tokens * local_heads) * (float(v_dim) * elem_bytes + float(FP32_BYTES))
    current = OpSpec(
        op_id=f"{prefix}.dcp_mtp_current_attention",
        deps=deps,
        stage=stage,
        layer=layer,
        requests=requests,
        phase=mode,
        family="attention",
        recipe="dcp_mtp_current_attention",
        semantic_shape=(q_tokens, q_tokens, local_heads, qk_dim, v_dim),
        local_shape=(q_tokens, q_tokens, local_heads, qk_dim, v_dim),
        padded_shape=(q_tokens, q_tokens, local_heads, qk_dim, v_dim),
        launch_shape=(q_tokens, q_tokens, local_heads, qk_dim, v_dim),
        flops=float(2.0 * tri_pairs * local_heads * (qk_dim + v_dim)),
        vector_ops=float(SOFTMAX_VECTOR_OPS_PER_PAIR * tri_pairs * local_heads),
        hbm_bytes=q_read + kv_read + out_write,
        mte2_bytes=q_read + kv_read,
        mte3_bytes=out_write,
        dtype=act_dtype,
        stream=stream,
        execution=OpExecutionContract(
            attention=OpAttentionContract(
                sparse_mode=Slot.of(CAUSAL_SPARSE_MODE),
                sequences=tuple(
                    SequenceLengthPair(query, context) for query, context in tuple(sequences)
                ),
                logical_pairs=Slot.of(float(tri_pairs)),
            )
        ),
        sharding=OpShardingContract(local_heads=Slot.of(int(local_heads))),
        precision_abi=EMPTY_SLOT,
    )
    ops.append(current)
    return current.op_id


DCP_BATCHED_ROW_CORE_RATIO = 4


DCP_BATCHED_BLOCK_ROWS = 8


DCP_BATCHED_MAX_HEAD_DIM = 512


DCP_FAST_MERGE_MAX_BLOCK_D = 512


def _emit_dcp_lse_merge(
    ops: list[OpSpec], *, prefix: str, stage: int, layer: int,
    requests: tuple[str, ...], mode: str, merge_deps: tuple[str, ...],
    out_rows: int, local_heads: int, v_dim: int, act_dtype: str,
    dcp_total: int, row_packed_bytes: float,
    elem_bytes: float, fast: bool, lse_wire: int,
    local_current_dep: str | None, cp_interleave: Slot[int],
) -> str:
    elements = float(out_rows * local_heads * v_dim)
    if fast and v_dim > 0:
        pow2_d = 1 << (int(v_dim) - 1).bit_length()
        block_d = min(pow2_d, DCP_FAST_MERGE_MAX_BLOCK_D)
        d_tiles = max(1, math.ceil(int(v_dim) / block_d))
        merge_read = float(dcp_total * out_rows * local_heads) * (
            float(v_dim) * elem_bytes + float(d_tiles * lse_wire)
        )
    else:
        merge_read = float(dcp_total * out_rows * local_heads) * row_packed_bytes
    current_rows = 0
    if local_current_dep is not None:
        curr_op = next((op for op in reversed(ops) if op.op_id == local_current_dep), None)
        if curr_op is not None and curr_op.local_shape:
            current_rows = min(out_rows, max(0, int(curr_op.local_shape[0])))
        else:
            current_rows = out_rows
    if current_rows > 0:
        merge_read += float(current_rows * local_heads) * (float(v_dim) * elem_bytes + float(FP32_BYTES))
    merge_out_dtype = "fp32" if fast else act_dtype
    merge_write = elements * (float(FP32_BYTES) if fast else elem_bytes)
    merge_kernel = "_fused_merge_kernel" if fast else "_fused_dcp_lse_combine_kernel"
    merge = DcpLseMergeParams(dcp_total, local_heads, current_rows, fast)
    merge_shape = (out_rows, local_heads, v_dim)
    merge_op = OpSpec(
        op_id=f"{prefix}.dcp_lse_merge", deps=merge_deps,
        stage=stage, layer=layer, requests=requests, phase=mode,
        family="attention_merge", recipe="dcp_lse_merge",
        semantic_shape=merge_shape, local_shape=merge_shape,
        padded_shape=merge_shape, launch_shape=merge_shape,
        vector_ops=merge.arithmetic(out_rows * local_heads, v_dim),
        hbm_bytes=merge_read + merge_write, mte2_bytes=merge_read, mte3_bytes=merge_write,
        dtype=merge_out_dtype,
        sharding=OpShardingContract(cp=Slot.of(dcp_total), cp_interleave=cp_interleave),
        quant=OpQuantContract(output_format=Slot.of(op_enums.parse_numeric_format(merge_out_dtype))),
        execution=OpExecutionContract(kernels=Slot.of(KernelExecutionDeclarations(dcp_lse_merge=Slot.of(merge)))),
        precision_abi=EMPTY_SLOT,
    )
    merge_op = _with_kernel_symbol(merge_op, merge_kernel)
    ops.append(merge_op)
    if fast and str(act_dtype).strip().lower() not in {"fp32", "float32"}:
        dst_dtype = parse_dtype_code(act_dtype)
        cast_builder = LogicalGraphBuilder(
            prefix=prefix, layer_idx=layer, role=_ssa_role(mode), stage=stage, requests=requests,
        )
        src_val = cast_builder.input("x", merge_shape, DTypeCode.FP32, producer=NodeId(merge_op.op_id))
        cast_term = vector_cast("y", "x", merge_shape, DTypeCode.FP32, dst_dtype)
        cast_builder.vector_ssa(
            (cast_term,), {PortName("x"): src_val},
            name="dcp_lse_merge_cast", recipe="dcp_lse_merge_cast", family=OpFamilyId("cast"),
        )
        (bridged_cast,) = cast_builder.emit_op_spec_bridge()
        cast_op = replace(
            bridged_cast,
            phase=mode,
            dtype=act_dtype,
            sharding=merge_op.sharding,
            quant=OpQuantContract(
                input_format=Slot.of("fp32"),
                output_format=Slot.of(op_enums.parse_numeric_format(act_dtype)),
            ),
            execution=OpExecutionContract(lowering=OpLoweringContract(native_kinds=(SymbolName("Cast"),))),
            ports=replace(bridged_cast.ports, input_bindings=EMPTY_SLOT),
        )
        ops.append(cast_op)
        return cast_op.op_id
    return merge_op.op_id


def emit_dcp_output_exchange_combine(
    ops: list[OpSpec], *, prefix: str, stage: int, layer: int,
    requests: tuple[str, ...], mode: str, deps: tuple[str, ...],
    rows: int, local_heads: int, v_dim: int, act_dtype: str,
    pcp_factor: int, tp_gather: int, dp_width: int,
    local_current_dep: str | None = None,
    lse_in_bytes: int = FP32_BYTES,
    meta_extra: Sequence[tuple[Literal["cp_interleave", "gqa_chunked_prefill_dcp"], int]] = (),
    cp_interleave: Slot[int] = EMPTY_SLOT,
    peer_rows: Sequence[int] | None = None,
    local_dp_pos: int = 0,
    stream: str = "",
    merge_rows: int | None = None,
) -> str:
    """Emit pack -> AllToAll (tp*dp) -> AllGather (pcp) -> fused LSE combine."""
    dcp_total = max(1, int(pcp_factor) * int(tp_gather) * int(dp_width))
    if dcp_total <= 1:
        return deps[0]
    a2a_degree = max(1, int(tp_gather) * int(dp_width))
    norm_peers = (tuple(max(0, int(r)) for r in peer_rows)
                  if peer_rows is not None
                  else (max(0, int(rows)),) * max(1, int(dp_width)))
    local_rows = (norm_peers[local_dp_pos]
                  if 0 <= int(local_dp_pos) < len(norm_peers) else max(0, int(rows)))
    total_rows = sum(norm_peers)
    ragged_dp = int(dp_width) > 1 and len(set(norm_peers)) > 1
    elem_bytes = dtype_bytes(act_dtype)
    defer_combine = local_current_dep is not None
    fast = is_fast_sfa_dcp_exchange(
        pcp_factor=pcp_factor, dp_width=dp_width, tp_gather=tp_gather,
        local_heads=local_heads, v_dim=v_dim, act_dtype=act_dtype,
        defer_combine=defer_combine,
    )
    lse_wire = FAST_LSE_WIRE_BYTES if (fast or int(elem_bytes) == FP32_BYTES) else GENERIC_LSE_WIRE_BYTES
    row_packed_bytes = float(v_dim) * elem_bytes + float(lse_wire)
    packed_rows = max(1, total_rows)
    packed_heads = max(1, int(local_heads)) * max(1, int(tp_gather))
    pack_read = float(packed_rows * packed_heads) * (float(v_dim) * elem_bytes + float(lse_in_bytes))
    pack_write = float(packed_rows * packed_heads) * row_packed_bytes
    pack_kernel = (
        "_pack_t1_peer" if (fast and packed_rows == 1)
        else "_pack_token_peer" if fast
        else "_pack_dcp_output_lse_kernel"
    )
    pack_op = OpSpec(
        op_id=f"{prefix}.dcp_output_pack",
        deps=deps,
        stage=stage,
        layer=layer,
        requests=requests,
        phase=mode,
        family="elementwise",
        recipe="dcp_output_pack",
        semantic_shape=(packed_rows, packed_heads, v_dim),
        local_shape=(packed_rows, packed_heads, v_dim),
        padded_shape=(packed_rows, packed_heads, v_dim),
        launch_shape=(packed_rows, packed_heads, v_dim),
        vector_ops=float(packed_rows * packed_heads * PACK_LSE_OPS),
        hbm_bytes=pack_read + pack_write,
        mte2_bytes=pack_read,
        mte3_bytes=pack_write,
        dtype=act_dtype,
        stream=stream,
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                kernel=Slot.of(SymbolName(pack_kernel)), native_kinds=(SymbolName(pack_kernel),)
            )
        ),
        precision_abi=EMPTY_SLOT,
    )
    ops.append(pack_op)
    cur_dep = pack_op.op_id
    if a2a_degree > 1:
        a2a_family: Literal["alltoall", "alltoallv"]
        if ragged_dp:
            matrix = [
                [
                    0.0 if src == dst
                    else float(norm_peers[dst // max(1, int(tp_gather))] * local_heads) * row_packed_bytes
                    for dst in range(a2a_degree)
                ]
                for src in range(a2a_degree)
            ]
            src_idx = int(local_dp_pos) * max(1, int(tp_gather))
            a2a_wire = float(sum(matrix[src_idx]))
            a2a_family = "alltoallv"
            peer_traffic = Slot.of(PeerTraffic(
                rows=tuple(PeerTrafficRow(rank, tuple(row)) for rank, row in enumerate(matrix)),
                model=Slot.of("matrix"),
            ))
        else:
            a2a_wire = float(local_rows * local_heads) * row_packed_bytes * float(a2a_degree - 1)
            a2a_family = "alltoall"
            peer_traffic = EMPTY_SLOT
        a2a_op = replace(
            comm_op(
                op_id=f"{prefix}.dcp_output_alltoall",
                deps=(cur_dep,),
                stage=stage,
                layer=layer,
                requests=requests,
                family=a2a_family,
                phase=mode,
                recipe="dcp_output_alltoall",
                link_bytes=a2a_wire,
                dtype=act_dtype,
                shape=(max(0, local_rows), local_heads, v_dim),
            ),
            sharding=OpShardingContract(
                group_axis=Slot.of(AxisName("dcp_a2a")),
                comm_axis=Slot.of(AxisName("dcp")),
                comm_group_size=Slot.of(int(a2a_degree)),
                peer_traffic=peer_traffic,
                tp=Slot.of(tp_gather),
                dp=Slot.of(dp_width),
                pcp=Slot.of(pcp_factor),
                collective=Slot.of(a2a_family),
            ),
            execution=OpExecutionContract(
                lowering=OpLoweringContract(
                    source=Slot.of(
                        DeclarationSource("sfa_dcp_exchange" if fast else "dcp_a2a_fused")
                    )
                ),
                memory=OpMemoryContract(row_bytes=Slot.of(row_packed_bytes)),
            ),
            stream=stream,
        )
        a2a_op = replace(a2a_op, stream=stream)
        ops.append(a2a_op)
        cur_dep = a2a_op.op_id
    if pcp_factor > 1:
        pcp_wire = float(local_rows * local_heads * a2a_degree) * row_packed_bytes * float(pcp_factor - 1)
        pcp_ag = replace(
            comm_op(
                op_id=f"{prefix}.dcp_pcp_allgather",
                deps=(cur_dep,),
                stage=stage,
                layer=layer,
                requests=requests,
                family="allgather",
                phase=mode,
                recipe="dcp_pcp_allgather",
                link_bytes=pcp_wire,
                dtype=act_dtype,
                shape=(
                    pcp_factor,
                    *((a2a_degree,) if a2a_degree > 1 else ()),
                    max(0, local_rows),
                    local_heads,
                    v_dim,
                ),
            ),
            sharding=OpShardingContract(
                group_axis=Slot.of(AxisName("dcp_pcp")),
                collective=Slot.of("allgather"),
                pcp=Slot.of(pcp_factor),
                comm_axis=Slot.of(AxisName("dcp")),
                comm_group_size=Slot.of(int(pcp_factor)),
            ),
            stream=stream,
        )
        pcp_ag = replace(pcp_ag, stream=stream)
        ops.append(pcp_ag)
        cur_dep = pcp_ag.op_id
    out_rows = local_rows if merge_rows is None else max(0, int(merge_rows))
    if out_rows <= 0:
        return cur_dep
    merge_deps = (cur_dep, local_current_dep) if local_current_dep is not None else (cur_dep,)
    if not cp_interleave.present:
        cp_interleave = next((Slot.of(value) for key, value in meta_extra if key == "cp_interleave"), EMPTY_SLOT)
    return _emit_dcp_lse_merge(
        ops, prefix=prefix, stage=stage, layer=layer, requests=requests, mode=mode,
        merge_deps=merge_deps, out_rows=out_rows, local_heads=local_heads, v_dim=v_dim,
        act_dtype=act_dtype, dcp_total=dcp_total,
        row_packed_bytes=row_packed_bytes, elem_bytes=elem_bytes, fast=fast,
        lse_wire=lse_wire, local_current_dep=local_current_dep, cp_interleave=cp_interleave,
    )


def emit_v41_pcp_c2_ring_gather(
    ops: list[OpSpec], *, prefix: str, stage: int, layer: int,
    requests: tuple[str, ...], mode: str, deps: tuple[str, ...],
    views: Sequence[RequestView], pcp: int, compressor_width: int, head_dim: int,
    min_send_rows: int = 0,
) -> str:
    """``dsa_v41_cp.py`` V41PCPC2Metadata per-peer deduplicated segment-end + 32-row tail gather."""
    if pcp <= 1 or not any(v.phase == "prefill" for v in views):
        return deps[0]
    peer_counts = [0] * pcp
    for v in views:
        gq = int(v.global_q_len or v.q_len)
        if gq <= 0:
            continue
        if v.phase == "prefill":
            tail_start = max(0, gq - V41_STATE_RING_ROWS)
            for r in range(pcp):
                ranges = pcp_rank_chunk_ranges(gq, pcp, r)
                unique_rows: set[int] = set()
                for start, stop in ranges:
                    if stop > start:
                        unique_rows.update(range(max(start, tail_start), stop))
                        unique_rows.add(stop - 1)
                peer_counts[r] += len(unique_rows)
        else:
            # Replicated decode rows participate on every PCP peer (dsa_v41_cp.py:160-166).
            decode_tail = min(gq, V41_STATE_RING_ROWS)
            for r in range(pcp):
                peer_counts[r] += decode_tail
    send_rows = max(1, max(peer_counts, default=0), max(0, int(min_send_rows)))
    row_elems = 2 * max(1, int(compressor_width)) * max(1, int(head_dim))
    wire = float(send_rows * row_elems * FP32_BYTES) * float(pcp - 1)
    ag = comm_op(
        op_id=f"{prefix}.pcp_c2_ring_tail_gather", deps=deps,
        stage=stage, layer=layer, requests=requests, family="allgather",
        phase=mode, recipe="pcp_c2_ring_tail_gather", link_bytes=wire,
        dtype="fp32",
        shape=(send_rows * pcp, row_elems),
    )
    ag = _declare_pcp_allgather(ag, pcp, "dsa_v41_cp.V41PCPC2Metadata")
    ag = ag.with_sharding(replace(
        ag.sharding,
        pcp_c2_ring_rows=Slot.of(V41_STATE_RING_ROWS),
        pcp_c2_peer_send_counts=tuple(peer_counts),
        pcp_c2_send_rows=Slot.of(int(send_rows)),
    ))
    ops.append(ag)
    return ag.op_id


def emit_v41_pcp_c2_ring_write(
    ops: list[OpSpec], *, prefix: str, stage: int, layer: int,
    requests: tuple[str, ...], mode: str, deps: tuple[str, ...],
    views: Sequence[RequestView], compressor_width: int, head_dim: int,
    num_ring_rows: int = 0,
) -> str:
    """``dsa_v41_cp.py:698`` post-pool persistent ring update over global request tails."""
    genuine_writes = sum(
        min(max(0, int(v.global_q_len or v.q_len)), V41_STATE_RING_ROWS)
        for v in views
    )
    ring_rows = max(0, int(num_ring_rows)) or genuine_writes
    if ring_rows <= 0:
        return deps[-1]
    row_elems = 2 * max(1, int(compressor_width)) * max(1, int(head_dim))
    ring_write = vector_op(
        op_id=f"{prefix}.pcp_c2_ring_write", deps=deps,
        stage=stage, layer=layer, requests=requests,
        elements=ring_rows * row_elems, ops_per_element=RING_WRITE_VECTOR_OPS,
        dtype="fp32", family="elementwise", phase=mode,
        recipe="pcp_c2_ring_write", shape=Slot.of((ring_rows, row_elems)),
    )
    ring_write = _with_source(ring_write.with_sharding(replace(
        ring_write.sharding,
        pcp_c2_ring_write_rows=Slot.of(int(ring_rows)),
        pcp_c2_genuine_ring_writes=Slot.of(int(genuine_writes)),
    )), "dsa_v41_cp.write_pcp_ring_rows")
    ops.append(ring_write)
    return ring_write.op_id


def emit_pcp_restore_unpermute(
    ops: list[OpSpec], *, prefix: str, name: str, stage: int, layer: int,
    requests: tuple[str, ...], mode: str, dep: str,
    global_rows: int, row_bytes: float, dtype: str, stream: str = "",
    meta_extra: Sequence[tuple[Literal["pcp_zero_mask_padding"], bool]] = (),
) -> str:
    """``index_select(hidden_restore_idx)`` after PCP DualChunkSwap AllGather."""
    if global_rows <= 0:
        return dep
    eb = max(1.0, dtype_bytes(dtype))
    elems = max(1, int(round(float(global_rows) * float(row_bytes) / eb)))
    nbytes = float(global_rows) * float(row_bytes)
    if not str(dtype or "").strip():
        raise ModelingError(f"pcp_restore_dtype_required:{name}")
    restore = vector_op(
        op_id=f"{prefix}.{name}", deps=(dep,), stage=stage, layer=layer,
        requests=requests, elements=elems, ops_per_element=UNPERMUTE_VECTOR_OPS,
        dtype=str(dtype).strip(), family="elementwise", phase=mode,
        recipe=name, shape=Slot.of((global_rows, max(1, int(round(row_bytes / eb))))),
        read_bytes_override=Slot.of(nbytes) if nbytes is not None else EMPTY_SLOT, write_bytes_override=Slot.of(nbytes) if nbytes is not None else EMPTY_SLOT,
    )
    ops.append(replace(restore, stream=stream))
    return restore.op_id


def emit_pcp_kv_allgather(
    *, op_id: str, source: str, stage: int, layer: int, requests: tuple[str, ...],
    phase: str, rows: int, width: int, pcp: int, dtype: str,
) -> OpSpec:
    builder = LogicalGraphBuilder(
        layer_idx=layer, role=_ssa_role(phase), stage=stage, requests=requests,
    )
    src_val = builder.input("x", (rows, width), parse_dtype_code(dtype), producer=NodeId(source))
    builder.collective(
        src_val, kind="allgather", axis="pcp", group_size=pcp, dim=0,
        name=op_id, recipe="pcp_kv_gather",
    )
    (bridged,) = builder.emit_op_spec_bridge()
    gather = replace(
        bridged, phase=phase, dtype=dtype,
        ports=replace(bridged.ports, input_bindings=EMPTY_SLOT),
    )
    gather = _declare_pcp_allgather(gather, pcp, "attention_cp.gather_kv")
    return replace(gather, sharding=replace(gather.sharding, pcp_peer_rows=Slot.of(rows)))


def emit_pcp_hidden_gather_restore(
    ops: list[OpSpec], *, prefix: str, gather_name: str, restore_name: str,
    stage: int, layer: int, requests: tuple[str, ...], mode: str, dep: str,
    local_rows: int, global_rows: int, hidden: int, pcp: int, act_dtype: str,
    runtime: Software | None = None, source: str = "", stream: str = "",
    restore: bool = True, per_peer_rows: int | None = None,
    restore_meta: Sequence[tuple[Literal["pcp_zero_mask_padding"], bool]] = (),
) -> str:
    """PCP hidden-state AllGather + optional restore, with explicit INT8 quant/dequant if enabled."""
    if pcp <= 1 or global_rows <= 0:
        return dep
    per_peer = (max(1, int(per_peer_rows)) if per_peer_rows is not None
                else max(int(local_rows), (int(global_rows) + int(pcp) - 1) // int(pcp)))
    elem_bytes = dtype_bytes(act_dtype)
    quantized = (pcp_quantized_allgather_enabled(runtime) and elem_bytes >= 2)
    cur = dep
    if quantized:
        in_b = float(per_peer * hidden) * elem_bytes
        out_b = float(per_peer * hidden * INT8_BYTES + per_peer * FP32_BYTES)
        q_op = replace(
            vector_op(
                op_id=f"{prefix}.{gather_name}_quant",
                deps=(cur,),
                stage=stage,
                layer=layer,
                requests=requests,
                elements=per_peer * hidden,
                ops_per_element=QUANT_VECTOR_OPS,
                dtype="int8",
                family="quantize",
                phase=mode,
                recipe=f"{gather_name}_quant",
                shape=Slot.of((per_peer, hidden)),
                read_bytes_override=Slot.of(in_b) if in_b is not None else EMPTY_SLOT,
                write_bytes_override=Slot.of(out_b) if out_b is not None else EMPTY_SLOT,
            ),
            quant=OpQuantContract(
                input_format=Slot.of(op_enums.parse_numeric_format(act_dtype)),
                output_format=Slot.of("int8"),
                scale_dtype=Slot.of(DTypeCode.FP32),
                activation_scale_bytes=Slot.of(float(per_peer * FP32_BYTES)),
            ),
            stream=stream,
        )
        ops.append(replace(q_op, stream=stream))
        cur = q_op.op_id
        shard_bytes = out_b
        wire_dtype = "int8"
    else:
        if not str(act_dtype or "").strip():
            raise ModelingError(f"pcp_hidden_gather_dtype_required:{gather_name}")
        shard_bytes = float(per_peer * hidden) * elem_bytes
        wire_dtype = str(act_dtype).strip()
    ag = comm_op(
        op_id=f"{prefix}.{gather_name}", deps=(cur,), stage=stage, layer=layer,
        requests=requests, family="allgather", phase=mode, recipe=gather_name,
        link_bytes=shard_bytes * (pcp - 1), shape=(per_peer * pcp, hidden), dtype=wire_dtype,
    )
    ag = _declare_pcp_allgather(ag, pcp, source)
    ag = replace(ag, stream=stream, sharding=replace(ag.sharding, pcp_peer_rows=Slot.of(per_peer)))
    ops.append(ag)
    cur = ag.op_id
    if quantized:
        if not str(act_dtype or "").strip():
            raise ModelingError(f"pcp_hidden_dequant_dtype_required:{gather_name}")
        g_in = float(per_peer * pcp * hidden * INT8_BYTES + per_peer * pcp * FP32_BYTES)
        g_out = float(per_peer * pcp * hidden) * elem_bytes
        dq_op = replace(
            vector_op(
                op_id=f"{prefix}.{gather_name}_dequant",
                deps=(cur,),
                stage=stage,
                layer=layer,
                requests=requests,
                elements=per_peer * pcp * hidden,
                ops_per_element=DEQUANT_VECTOR_OPS,
                dtype=str(act_dtype).strip(),
                family="vector",
                phase=mode,
                recipe=f"{gather_name}_dequant",
                shape=Slot.of((per_peer * pcp, hidden)),
                read_bytes_override=Slot.of(g_in) if g_in is not None else EMPTY_SLOT,
                write_bytes_override=Slot.of(g_out) if g_out is not None else EMPTY_SLOT,
            ),
            quant=OpQuantContract(
                input_format=Slot.of("int8"),
                output_format=Slot.of(op_enums.parse_numeric_format(act_dtype)),
                scale_dtype=Slot.of(DTypeCode("fp32")),
            ),
            stream=stream,
        )
        ops.append(replace(dq_op, stream=stream))
        cur = dq_op.op_id
    if restore:
        cur = emit_pcp_restore_unpermute(
            ops, prefix=prefix, name=restore_name, stage=stage, layer=layer,
            requests=requests, mode=mode, dep=cur, global_rows=global_rows,
            row_bytes=float(hidden) * elem_bytes, dtype=act_dtype, stream=stream,
            meta_extra=restore_meta,
        )
    return cur


def emit_pcp_o_proj_weight_allgather(
    ops: list[OpSpec], *, prefix: str, stage: int, layer: int,
    requests: tuple[str, ...], mode: str, deps: tuple[str, ...],
    weight_bytes: float, pcp: int, weight_dtype: str,
) -> str:
    """``weight_switch/o_proj.py`` overlapped PCP weight AllGather in prefill."""
    wt_dt = str(weight_dtype or "").strip()
    if not wt_dt:
        raise ModelingError("pcp_o_proj_weight_dtype_required")
    wire = float(weight_bytes) * float(pcp - 1) / float(pcp)
    ag = comm_op(
        op_id=f"{prefix}.pcp_o_proj_weight_allgather", deps=deps,
        stage=stage, layer=layer, requests=requests, family="allgather",
        phase=mode, recipe="pcp_o_proj_weight_allgather", link_bytes=wire,
        dtype=wt_dt,
        shape=(max(1, int(round(weight_bytes))),),
    )
    ag = _declare_pcp_allgather(replace(ag, stream=CP_WEIGHT_STREAM), pcp, "weight_switch/o_proj.py")
    ops.append(ag)
    return ag.op_id


def _with_kernel_symbol(op: OpSpec, kernel: str) -> OpSpec:
    symbol = SymbolName(kernel)
    return op.with_execution(replace(
        op.execution,
        lowering=replace(op.execution.lowering, kernel=Slot.of(symbol), native_kinds=(symbol,)),
    ))


def _with_source(op: OpSpec, source: str) -> OpSpec:
    return op.with_execution(replace(
        op.execution,
        lowering=replace(op.execution.lowering, source=Slot.of(DeclarationSource(source))),
    ))


def _declare_pcp_allgather(op: OpSpec, pcp: int, source: str) -> OpSpec:
    axis = Slot.of(AxisName("pcp"))
    op = op.with_sharding(replace(
        op.sharding, group_axis=axis, comm_axis=axis,
        comm_group_size=Slot.of(pcp), collective=Slot.of("allgather"),
    )).with_semantics(CollectiveSemantics(collective_kind="allgather", comm_domain="pcp", ordered_group_ranks=()))
    return _with_source(op, source)
