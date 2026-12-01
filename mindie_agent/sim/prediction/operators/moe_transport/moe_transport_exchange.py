# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Payload collectives for explicitly selected MoE transport.

[Role] Build forward payload and scale exchanges and the reverse BF16 combine
  from the selected row format and optional exact peer ledger.
[Invariants] Peer traffic excludes local copies. Return traffic transposes
  the forward assignment ledger before applying the return row width.
[Timeouts & Locks] Ledger work is bounded by the supplied peer matrix.
  Construction uses no I/O or locks.
[Side-Effect Policy] Builds operator specifications and their local metadata
  without mutating the inputs or starting device work.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import math
from typing import Any, Literal

from mindie_agent.sim.catalog.ops import comm_op, vector_op
from mindie_agent.sim.schema.abi import OperandPortSig, SOC_ARCHS, SocArch
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import (
    AxisPartition,
    ParallelSpec,
    ReshardAction,
    TensorShardingSpec,
    derive_reshard,
)
from mindie_agent.sim.schema.scenario import ResolvedLayerGeometry

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
_VLLM_ASCEND_REVISION = "175ef4d49c2072f9233619636f0309f4f88b4e2c"
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="vllm-ascend",
        revision=_VLLM_ASCEND_REVISION,
        relative_path="vllm_ascend/ops/fused_moe/token_dispatcher.py",
        source_sha256="6126304014959e8c52d87284ccac078f7622a6d72c7a7fc8be25929dfe644cfb",
    ),
    SourceRef(
        repository="vllm-ascend",
        revision=_VLLM_ASCEND_REVISION,
        relative_path="vllm_ascend/ops/fused_moe/moe_comm_method.py",
        source_sha256="b785ade12a81349d01d4806c95ab17d37537db9548b3aae492135c8f4318fe39",
    ),
)

_EXPERT_ROW_FORMAT = "peer_traffic_row_format"
_INDEX_BYTES = int(dtype_bytes("int32"))
_MX_GROUP_SIZE = 32
_MX_SCALE_PACK = 2
_DISPATCH_QUANT_PASSTHROUGH = 0
_DISPATCH_QUANT_INT8 = 2
_DISPATCH_QUANT_MXFP8 = 4
_INT_ROW_TOL = 1e-9
_CEIL_EPS = 1e-12
_COMPOSITE_MX_PAYLOAD_BYTES: Mapping[str, float] = {
    "mxfp8": 1.0,
    "mx_fp8": 1.0,
    "mxfp8_e4m3": 1.0,
    "mxfp4": 0.5,
    "mx_fp4": 0.5,
    "mxfp4_e2m1": 0.5,
}
_STATISTICAL_TRAFFIC_MODELS = frozenset({
    "probability_moments",
    "declared_peer_expectation",
    "conditional_source_destination_marginals",
    "conditional_uniform_destination",
})
_REALIZED_ROUTING_BASES = frozenset({
    "explicit_token_routing_integer",
    "source_force_eplb_masked_integer_counts",
    "exact_local",
    "explicit_peer_counts",
})
_ABI_DTYPE_ALIASES: Mapping[str, str] = {
    "bfloat16": "bf16",
    "float16": "fp16",
    "float32": "fp32",
    "fp8": "fp8_e4m3fn",
    "fp8_e4m3": "fp8_e4m3fn",
    "fp8_e4m3fn": "fp8_e4m3fn",
    "mxfp8": "fp8_e4m3fn",
    "mx_fp8": "fp8_e4m3fn",
    "mxfp8_e4m3": "fp8_e4m3fn",
    "e8m0": "fp8_e8m0",
    "fp8_e8m0": "fp8_e8m0",
}
_DENSE_FLOAT_DTYPES = frozenset({"bf16", "fp16"})
_MX_QUANT_TOKENS = frozenset({"mx", "mx_fp8", "mxfp8", "dynamic_mx32", "4"})
_INT8_QUANT_TOKENS = frozenset({"per_token", "per_token_int8", "dynamic_per_token", "int8", "2"})


def _ceil_rows(rows):
    return int(math.ceil(rows - 1e-12))


def _scale_shape(rows: int, width: int, *, group: int, pack: int) -> tuple[int, ...]:
    groups = max(1, math.ceil(width / max(1, int(group))))
    pack_width = max(1, int(pack))
    if pack_width > 1:
        return (int(rows), math.ceil(groups / pack_width), pack_width)
    if groups > 1:
        return (int(rows), groups)
    return (int(rows),)


def _token_route_from_op(op):
    """Extract compact exact token-level route when explicitly declared."""
    metadata = dict(getattr(op, "metadata", ()) or ())
    direct = metadata.get("moe_token_route")
    if isinstance(direct, Mapping):
        return dict(direct)
    raw = metadata.get("routing_realization")
    if not isinstance(raw, Mapping):
        return None
    owners = raw.get("source_owners")
    topk = raw.get("topk_ids")
    placement = raw.get("expert_placement")
    if owners is None or topk is None or placement is None:
        return None
    return {
        "source_owners": tuple(int(v) for v in owners),
        "topk_ids": tuple(tuple(int(e) for e in row) for row in topk),
        "expert_placement": tuple((int(r), int(b)) for r, b in placement),
    }


def _resolve_receive_rows(quantized, routing, fallback_send_rows: float,
                          receive_rows: int | None = None) -> int:
    """Resolve destination rank received rows (including diagonal local rows)."""
    if receive_rows is not None:
        return max(0, int(receive_rows))
    if routing is not None:
        cells, rank, _basis = routing
        return sum(int(cells[src][rank]) for src in range(len(cells)))
    metadata = dict(getattr(quantized, "metadata", ()) or ())
    raw = metadata.get("routing_realization")
    if isinstance(raw, Mapping):
        rank_rows = raw.get("rank_assignment_rows")
        rep = int(raw.get("representative_rank", 0) or 0)
        if rank_rows is not None and 0 <= rep < len(rank_rows):
            return int(rank_rows[rep])
        local = raw.get("local_expert_rows")
        if local is not None:
            return sum(int(v) for v in local)
    return _ceil_rows(fallback_send_rows)


def _routing_peer_counts(op):
    """Compact integer source->destination assignment matrix from one op.

    The peer matrix is deliberately kept separate from the full routing
    realization (which may carry every token identity).  Only a route with an
    explicit source/destination ledger publishes it; expected moments keep
    their existing uniform declaration.
    """
    metadata = dict(getattr(op, "metadata", ()) or ())
    cells = metadata.get("moe_peer_counts")
    rank = metadata.get("moe_peer_rank")
    basis = metadata.get("moe_peer_basis", metadata.get("routing_basis", ""))
    if cells is None:
        raw = metadata.get("routing_realization")
        if not isinstance(raw, Mapping):
            return None
        cells = raw.get("peer_assignments", raw.get("peer_assignment_rows"))
        rank = raw.get("representative_rank")
        basis = raw.get("basis", metadata.get("routing_basis", ""))
        if cells is None:
            return None
    try:
        matrix = tuple(tuple(int(value) for value in row) for row in cells)
    except (TypeError, ValueError) as exc:
        raise ModelingError("moe_transport_peer_counts_must_be_integer_matrix") from exc
    size = len(matrix)
    if (size < 1 or any(len(row) != size for row in matrix)
            or any(type(value) is bool or value < 0 for row in matrix for value in row)):
        raise ModelingError("moe_transport_peer_counts_must_be_nonnegative_square_matrix")
    if type(rank) is not int or not 0 <= rank < size:
        raise ModelingError("moe_transport_peer_counts_require_valid_representative_rank")
    return matrix, rank, str(basis)


def _peer_payload(cells, row_bytes):
    """Directed bytes for one representative source and its group mean."""
    size = len(cells)
    matrix = tuple(tuple(0 if source == destination else
                         float(row_bytes) * cells[source][destination]
                         for destination in range(size))
                   for source in range(size))
    total = math.fsum(value for row in matrix for value in row)
    return matrix, total / size


def _peer_metadata(op, row_bytes):
    routing = _routing_peer_counts(op)
    if routing is None:
        return (), None
    cells, rank, basis = routing
    matrix, link_bytes = _peer_payload(cells, row_bytes)
    return (
        ("peer_volume_basis", "group_mean"),
        ("peer_traffic", {"kind": "matrix", "payload_bytes": matrix}),
        ("routing_basis", basis),
        ("traffic_model", basis),
        ("peer_source_rank", rank),
    ), link_bytes


class _PeerRouteId(str):
    """Payload id carrying the compact route ledger to its inverse operator.

    The ordinary builder passes only op ids across the dispatch/combine
    boundary.  An explicit source route already owns the exact integer matrix,
    so that pairing carries it as an immutable attribute of the same string
    identity.  No global registry, history or module-level mutable state is
    involved; a caller that constructs combine directly still receives the
    old id-only contract.
    """

    def __new__(cls, op_id, cells=None, rank=0, basis="", *,
                token_route=None, dispatch_op_id=None, reorder_op_id=None,
                recv_rows=None):
        value = super().__new__(cls, op_id)
        value.cells = cells
        value.rank = rank
        value.basis = basis
        value.token_route = token_route
        value.dispatch_op_id = dispatch_op_id or op_id
        value.reorder_op_id = reorder_op_id
        value.recv_rows = recv_rows
        return value


def receive_reorder(
    *, prefix, plan, stage, requests, deps, payload_id: str, width: int,
    recv_rows: int, local_experts: int, payload_dtype: str,
    payload_row_bytes: float, mode: str, scale_id: str | None = None,
    scale_dtype: str = "", scale_shape: tuple[int, ...] = (),
    scale_bytes_total: float = 0.0, scale_group: int = 0,
):
    """Post-dispatch local-expert reorder retaining the inverse map (and scales)."""
    from .deepep import declare_received_value

    reorder_payload_bytes = float(recv_rows) * width * dtype_bytes(payload_dtype)
    reorder_scale_bytes = float(scale_bytes_total) if scale_id is not None else 0.0
    reorder_index_bytes = float(recv_rows * _INDEX_BYTES)
    reorder_io = reorder_payload_bytes + reorder_scale_bytes + reorder_index_bytes
    returns = (
        ("inverse_reorder_map", "activation_scales")
        if scale_id is not None else ("inverse_reorder_map",)
    )
    scale_meta = (
        (("activation_scale_format", scale_dtype),
         ("activation_scale_shape", scale_shape),
         ("activation_scale_bytes", reorder_scale_bytes),
         ("activation_group_size", scale_group or width))
        if scale_id is not None else ()
    )
    reorder = vector_op(
        op_id=prefix + ".moe_receive_reorder",
        deps=tuple(dict.fromkeys(deps)),
        stage=stage, layer=plan.index, requests=requests,
        elements=recv_rows, ops_per_element=0, vector_ops_override=recv_rows,
        dtype=payload_dtype, family="routing", phase=mode,
        recipe="moe_receive_reorder", shape=(recv_rows, width),
        read_bytes_override=reorder_io, write_bytes_override=reorder_io,
        returns=returns,
        metadata=(("payload_producer", payload_id),
                  ("scale_producer", scale_id),
                  ("payload_dtype", payload_dtype),
                  ("payload_rows", recv_rows),
                  ("row_elements", width),
                  ("local_experts", local_experts),
                  ("inverse_reorder_map_dtype", "int32"),
                  ("inverse_reorder_map_shape", (recv_rows,)),
                  ("inverse_reorder_map_bytes", reorder_index_bytes)) + scale_meta,
    )
    return declare_received_value(
        reorder, dtype=payload_dtype, shape=(recv_rows, width),
        row_bytes=payload_row_bytes,
        storage=f"moe.reorder:{prefix}.moe_receive_reorder",
        binding="static", binding_name=f"{prefix}.moe_receive_reorder.rx")


def _masked_collective(op, source_traffic, row_bytes, ep, *, reverse=False):
    """Apply exact source-token traffic matrix when explicit peer routing is present."""
    if source_traffic is None:
        return op
    matrix = source_traffic.payload_matrix(row_bytes, reverse=reverse)
    meta = {k: v for k, v in op.metadata if k != "reverse_of_collective"}
    meta.update(peer_volume_basis="group_mean", peer_traffic={"kind": "matrix", "payload_bytes": matrix},
                traffic_model=source_traffic.basis, source_token_mask=source_traffic.to_dict(),
                row_bytes=float(row_bytes))
    link_bytes = 0.0 if int(ep) <= 1 else max(0.0, sum(map(sum, matrix)) / ep)
    return replace(op, family="alltoallv", link_bytes=link_bytes, metadata=tuple(meta.items()))


def plain_dispatch(
    *, prefix: str, plan, stage: int, requests, deps: tuple[str, ...], mode: str, tokens: int, latent: int, ep: int,
    collective_meta: tuple[tuple[str, object], ...], dispatch_row_bytes: float, dispatch_exchange_bytes: float,
    dispatch_quant_meta: tuple[tuple[str, object], ...], mask_meta: tuple[tuple[str, object], ...],
    source_traffic, exchange_options: Mapping[str, object], exchange_factor: float, receive_rows: int,
    gate_row_cut: int | None, received_dtype: str, received_row_bytes: float, needs_reorder: bool, phys_local_experts: int,
):
    """Canonical default (unselected-transport) MoE EP dispatch exchange."""
    from . import deepep
    from .deepep_exchange import scale_exchange_stages, split_deepep_dispatch_overlap

    dispatch_id = prefix + ".dispatch"
    dispatch_shape = (int(tokens) * int(plan.top_k), latent)
    dispatch_link_bytes = 0.0 if int(ep) <= 1 else max(0.0, float(dispatch_exchange_bytes))
    op = _masked_collective(comm_op(
        op_id=dispatch_id, deps=deps, stage=stage, layer=plan.index, requests=requests,
        family="alltoall", phase=mode, recipe="expert_dispatch", link_bytes=dispatch_link_bytes,
        shape=dispatch_shape,
        metadata=collective_meta + (
            ("collective_id", dispatch_id), ("moe_num_experts", int(plan.num_experts)),
            ("moe_ep_size", int(ep)), ("semantic_effects", ("moe_dispatch",)), ("moe_transport_kind", "alltoall"),
        ) + dispatch_quant_meta + mask_meta,
    ), source_traffic, dispatch_row_bytes, ep)
    stages = scale_exchange_stages(op, exchange_factor * exchange_options["eplb"], exchange_options, ep=ep, top_k=plan.top_k, num_experts=plan.num_experts)
    ops = list(stages[:-1])
    rx = deepep.declare_received_value(stages[-1], dtype=str(received_dtype), shape=(receive_rows, latent), row_bytes=received_row_bytes, storage=f"moe.rx:{prefix}.dispatch", binding="static", binding_name=f"{prefix}.dispatch.rx")
    dispatch_source = deepep.received_value_contract(rx)
    split_ops, dispatch_overlap_id = split_deepep_dispatch_overlap(rx, exchange_options, row_cut=gate_row_cut)
    ops.extend(split_ops)
    last, default_reorder_id = split_ops[0].op_id, None
    if needs_reorder:
        reorder_deps = (last, dispatch_overlap_id) if dispatch_overlap_id is not None else (last,)
        reorder = receive_reorder(prefix=prefix, plan=plan, stage=stage, requests=requests, deps=reorder_deps, payload_id=last, width=latent, recv_rows=int(receive_rows), local_experts=phys_local_experts, payload_dtype=str(received_dtype), payload_row_bytes=received_row_bytes, mode=mode)
        ops.append(reorder)
        last = default_reorder_id = reorder.op_id
        dispatch_source = deepep.received_value_contract(reorder)
    return ops, last, dispatch_overlap_id, dispatch_source, default_reorder_id


def plain_combine(
    *, prefix: str, plan, stage: int, requests, deps: str, mode: str, tokens: int, latent: int, ep: int,
    collective_meta: tuple[tuple[str, object], ...], combine_row_bytes: float, combine_exchange_bytes: float,
    combine_quant_meta: tuple[tuple[str, object], ...], source_traffic, activation_dtype: str,
):
    """Canonical default (unselected-transport) MoE EP combine exchange."""
    combine_id = prefix + ".combine"
    combine_shape = (tokens * plan.top_k, latent)
    combine_link_bytes = 0.0 if int(ep) <= 1 else max(0.0, float(combine_exchange_bytes))
    op = replace(comm_op(
        op_id=combine_id, deps=(deps,), stage=stage, layer=plan.index, requests=requests,
        family="alltoall", phase=mode, recipe="expert_combine", link_bytes=combine_link_bytes,
        shape=combine_shape,
        metadata=collective_meta + (
            ("collective_id", combine_id), ("reverse_of_collective", prefix + ".dispatch"),
            ("semantic_effects", ("moe_reverse_transport",)), ("moe_transport_kind", "alltoall"),
        ) + combine_quant_meta,
    ), dtype=activation_dtype)
    return _masked_collective(op, source_traffic, combine_row_bytes, ep, reverse=True)


def dispatch(*, prefix, plan, stage, requests, quantized, transport, rows, width, ep,
             partitions, mode, hist_gather=None, receive_rows: int | None = None,
             local_experts: int | None = None):
    """[Cohesive-Pipeline] Block/row payload exchange, with scale exchange and multi-expert reorder."""
    ops = []
    if ep <= 1:
        return ops, None, None
    routing = _routing_peer_counts(quantized)
    token_route = _token_route_from_op(quantized)
    recv_rows = _resolve_receive_rows(
        quantized, routing, rows, receive_rows=receive_rows)
    token_route_meta = ((("moe_token_route", token_route),)
                        if token_route is not None else ())
    realized_remote_fraction = (ep - 1) / ep
    if routing is not None:
        cells_r, _, _ = routing
        total_cells = sum(sum(r) for r in cells_r)
        remote_cells = sum(
            cells_r[src_r][dst_r]
            for src_r in range(len(cells_r))
            for dst_r in range(len(cells_r))
            if src_r != dst_r
        )
        realized_remote_fraction = (remote_cells / total_cells) if total_cells > 0 else 0.0
    common = (("group_axis", "ep"),
              ("source_assignment_partitions", partitions),
              ("remote_fraction", realized_remote_fraction),
              ("traffic_model", "uniform_peer_payload"),
              ("source_rows", rows),
              ("scale_dtype", transport.scale_dtype),
              ("eplb_peak_to_avg", transport.eplb_peak_to_avg),
              ("dispatch_dtype", transport.dispatch_dtype))
    scale = None
    recv_scale_shape: tuple[int, ...] = ()
    scale_row_bytes = 0.0
    if transport.quantized and not transport.inline_scales:
        scale_row_bytes = transport.scale_bytes(width)
        scale_group = transport.scale_group or width
        send_scale_shape = _scale_shape(
            _ceil_rows(rows), width, group=scale_group, pack=transport.scale_pack)
        recv_scale_shape = _scale_shape(
            recv_rows, width, group=scale_group, pack=transport.scale_pack)
        scale_peer, scale_link = _peer_metadata(quantized, scale_row_bytes)
        scale_id = prefix + ".moe_scale_dispatch"
        raw_scale_bytes = (
            scale_link if scale_link is not None
            else rows * scale_row_bytes * (ep - 1) / ep
        )
        scale_link_bytes = (
            0.0 if (routing is not None and realized_remote_fraction == 0.0)
            else max(0.0, float(raw_scale_bytes))
        )
        scale = comm_op(
            op_id=scale_id,
            deps=tuple(dict.fromkeys((quantized.op_id,) + ((hist_gather,) if hist_gather else ()))),
            stage=stage, layer=plan.index, requests=requests,
            family="alltoall", phase=mode, recipe="expert_scale_dispatch",
            link_bytes=scale_link_bytes,
            shape=send_scale_shape,
            metadata=common + (("collective_id", scale_id),
                               ("payload_kind", "block_scale" if transport.mxfp8 else "row_scale"),
                               ("payload_dtype", transport.scale_dtype),
                               ("row_bytes", scale_row_bytes),
                               ("scale_group", transport.scale_group),
                               ("scale_pack", transport.scale_pack),
                               ("semantic_effects", ("moe_dispatch",)),
                               ("moe_transport_kind", transport.kind),
                               *scale_peer,
                               *token_route_meta),
        )
        ops.append(scale)
    payload_row_bytes = transport.row_bytes(width)
    if transport.inline_scales:
        row_format = {"forward_bytes": int(payload_row_bytes),
                      "reverse_bytes": int(width * transport.return_bytes)}
    else:
        row_format = {"elements": width,
                      "forward_dtype": transport.payload_dtype,
                      "reverse_dtype": "bf16"}
    payload_peer, payload_link = _peer_metadata(quantized, payload_row_bytes)
    payload_op_id = prefix + ".moe_payload_dispatch"
    payload_shape = (_ceil_rows(rows), width)
    raw_payload_bytes = (
        payload_link if payload_link is not None
        else rows * payload_row_bytes * (ep - 1) / ep
    )
    payload_link_bytes = (
        0.0 if (routing is not None and realized_remote_fraction == 0.0)
        else max(0.0, float(raw_payload_bytes))
    )
    payload = comm_op(
        op_id=payload_op_id,
        deps=tuple(dict.fromkeys((quantized.op_id,)
                                 + ((scale.op_id,) if scale else ())
                                 + ((hist_gather,) if hist_gather else ()))),
        stage=stage, layer=plan.index, requests=requests,
        family="alltoall", phase=mode, recipe="expert_quantized_dispatch",
        link_bytes=payload_link_bytes,
        shape=payload_shape,
        metadata=common + (("collective_id", payload_op_id),
                           ("payload_kind", "quantized_rows" if transport.quantized else "payload_rows"),
                           ("payload_dtype", transport.payload_dtype),
                           ("row_elements", width),
                           ("row_bytes", payload_row_bytes),
                           ("payload_bytes", width * transport.payload_bytes),
                           ("inline_scale_bytes",
                            transport.scale_bytes(width) if transport.inline_scales else 0.0),
                           ("scale_group", transport.scale_group),
                           ("semantic_effects", ("moe_dispatch",)),
                           ("moe_transport_kind", transport.kind),
                           (_EXPERT_ROW_FORMAT, row_format),
                           *payload_peer,
                           *token_route_meta),
    )
    ops.append(payload)
    # The received quantities are real output slots of this collective, sized
    # by destination received rows (including diagonal local assignments).
    from .deepep import declare_received_value
    if scale is not None:
        replaced = declare_received_value(
            scale, dtype=transport.scale_dtype, shape=recv_scale_shape,
            row_bytes=scale_row_bytes,
            storage=f"moe.rx:{prefix}.moe_scale_dispatch",
            binding="static", binding_name=f"{prefix}.moe_scale_dispatch.rx")
        ops = [replaced if op.op_id == scale.op_id else op for op in ops]
        scale = replaced
    replaced = declare_received_value(
        payload, dtype=transport.payload_dtype, shape=(recv_rows, width),
        row_bytes=payload_row_bytes,
        storage=f"moe.rx:{prefix}.moe_payload_dispatch",
        binding="static", binding_name=f"{prefix}.moe_payload_dispatch.rx")
    ops = [replaced if op.op_id == payload.op_id else op for op in ops]
    payload = replaced
    eff_local_experts = (
        int(local_experts) if local_experts is not None
        else math.ceil(int(plan.num_experts) / ep)
    )
    reorder_id = None
    out_payload_id = payload.op_id
    out_scale_id = scale.op_id if scale is not None else None
    if eff_local_experts > 1:
        # Upstream vllm-ascend TokenDispatcherWithAlltoAll reorders received
        # rows from rank-contiguous to expert-contiguous layout and retains
        # the inverse map for combine whenever num_local_experts > 1.
        reorder = receive_reorder(
            prefix=prefix, plan=plan, stage=stage, requests=requests,
            deps=(payload.op_id,) + ((scale.op_id,) if scale else ()),
            payload_id=payload.op_id, width=width, recv_rows=recv_rows,
            local_experts=eff_local_experts, payload_dtype=transport.payload_dtype,
            payload_row_bytes=payload_row_bytes, mode=mode,
            scale_id=(scale.op_id if scale is not None else None),
            scale_dtype=transport.scale_dtype, scale_shape=recv_scale_shape,
            scale_bytes_total=float(recv_rows) * scale_row_bytes,
            scale_group=transport.scale_group or width,
        )
        ops.append(reorder)
        reorder_id = reorder.op_id
        out_payload_id = reorder.op_id
        if scale is not None:
            out_scale_id = reorder.op_id
    cells, rank, basis = routing if routing is not None else (None, 0, "")
    payload_id = _PeerRouteId(
        out_payload_id, cells, rank, basis,
        token_route=token_route, dispatch_op_id=payload.op_id,
        reorder_op_id=reorder_id, recv_rows=recv_rows,
    )
    return ops, out_scale_id, payload_id


def combine_unorder(*, prefix, plan, stage, requests, deps, transport, rows,
                    width, ep, mode, payload_dispatch, receive_rows=None,
                    local_experts: int | None = None,
                    reorder_op_id: str | None = None,
                    return_dtype: str = "bf16"):
    """Inverse local-expert reorder before combine when num_local_experts > 1."""
    eff_local_experts = (
        int(local_experts) if local_experts is not None
        else math.ceil(int(plan.num_experts) / ep)
    )
    if ep <= 1 or eff_local_experts <= 1:
        return None
    recorded = getattr(payload_dispatch, "recv_rows", None)
    if receive_rows is not None:
        recv_rows = int(receive_rows)
    elif recorded is not None:
        recv_rows = int(recorded)
    else:
        recv_rows = _ceil_rows(rows)
    reorder_id = (
        reorder_op_id if reorder_op_id is not None
        else getattr(payload_dispatch, "reorder_op_id", None)
    )
    unorder_deps = tuple(dict.fromkeys(
        (deps,) + ((reorder_id,) if reorder_id else ())
    ))
    elem_bytes = (
        transport.return_bytes if transport is not None
        else dtype_bytes(return_dtype)
    )
    payload_bytes = float(recv_rows) * width * elem_bytes
    index_bytes = float(recv_rows * _INDEX_BYTES)
    return vector_op(
        op_id=prefix + ".moe_combine_unorder",
        deps=unorder_deps, stage=stage, layer=plan.index, requests=requests,
        elements=recv_rows, ops_per_element=0, vector_ops_override=recv_rows,
        dtype=return_dtype, family="routing", phase=mode,
        recipe="moe_combine_unorder", shape=(recv_rows, width),
        read_bytes_override=payload_bytes + index_bytes,
        write_bytes_override=payload_bytes,
        metadata=(("payload_producer", deps),
                  ("inverse_reorder_map_producer", reorder_id),
                  ("payload_dtype", return_dtype),
                  ("payload_rows", recv_rows),
                  ("row_elements", width),
                  ("local_experts", eff_local_experts),
                  ("inverse_reorder_map_dtype", "int32"),
                  ("inverse_reorder_map_shape", (recv_rows,)),
                  ("inverse_reorder_map_bytes", index_bytes)),
    )


def combine(*, prefix, plan, stage, requests, deps, transport, rows, width, ep,
            partitions, mode, payload_dispatch):
    """BF16 return with dispatch source rows transposed before dtype conversion."""
    if ep <= 1:
        return None
    return_bytes = width * transport.return_bytes
    cells = getattr(payload_dispatch, "cells", None)
    token_route = getattr(payload_dispatch, "token_route", None)
    token_route_meta = ((("moe_token_route", token_route),)
                        if token_route is not None else ())
    dispatch_collective_id = (
        getattr(payload_dispatch, "dispatch_op_id", None) or str(payload_dispatch)
    )
    if cells is None:
        link_bytes = rows * return_bytes * (ep - 1) / ep
        reverse = (("reverse_of_collective", dispatch_collective_id),)
        peer_metadata = ()
    else:
        # The dispatch id carried the exact assignment matrix.  Transpose it at
        # the return row width here, so the inverse op keeps real per-source
        # traffic instead of a group-mean scalar.  Its counterpart is already
        # an explicit forward declaration, so a second inverse binding would
        # only re-check numbers derivable from this same ledger.
        size = len(cells)
        matrix = tuple(tuple(0 if source == destination else
                             float(return_bytes) * cells[destination][source]
                             for destination in range(size))
                       for source in range(size))
        link_bytes = math.fsum(value for row in matrix for value in row) / size
        reverse = ()
        peer_metadata = (
            ("peer_volume_basis", "group_mean"),
            ("peer_traffic", {"kind": "matrix", "payload_bytes": matrix}),
            ("routing_basis", getattr(payload_dispatch, "basis", "")),
            ("traffic_model", getattr(payload_dispatch, "basis", "")),
            ("peer_source_rank", getattr(payload_dispatch, "rank", 0)),
        )
    combine_id = prefix + ".expert_combine"
    combine_shape = (_ceil_rows(rows), width)
    derived_link_bytes = max(0.0, float(link_bytes))
    return replace(
        comm_op(
            op_id=combine_id, deps=(deps,), stage=stage,
            layer=plan.index, requests=requests, family="alltoall", phase=mode,
            recipe="expert_combine",
            link_bytes=derived_link_bytes,
            shape=combine_shape,
            metadata=(("group_axis", "ep"),
                      ("source_assignment_partitions", partitions),
                      ("traffic_model", "transpose_dispatch_peer_rows"),
                      ("collective_id", combine_id),
                      *reverse,
                      ("payload_kind", "bf16_return_rows"),
                      ("payload_dtype", "bf16"),
                      ("combine_dtype", "bf16"),
                      ("row_elements", width),
                      ("row_bytes", width * transport.return_bytes),
                      ("dispatch_dtype", transport.dispatch_dtype),
                      ("eplb_peak_to_avg", transport.eplb_peak_to_avg),
                      ("semantic_effects", ("moe_reverse_transport",)),
                      ("moe_transport_kind", transport.kind),
                      (_EXPERT_ROW_FORMAT, (
                          {"forward_bytes": int(transport.row_bytes(width)),
                           "reverse_bytes": int(width * transport.return_bytes)}
                          if transport.inline_scales else
                          {"elements": width,
                           "forward_dtype": transport.payload_dtype,
                           "reverse_dtype": "bf16"})),
                      *peer_metadata,
                      *token_route_meta),
        ),
        dtype="bf16",
    )


def _resolve_ep_width(op: OpSpec, meta: Mapping[str, Any], parallel: ParallelSpec) -> int:
    """Resolve effective EP group width from finalized op metadata or parallel spec."""
    mc2_phase = meta.get("mc2_phase")
    candidates = (
        meta.get("moe_ep_size"),
        meta.get("comm_group_size"),
        mc2_phase.get("ep") if isinstance(mc2_phase, Mapping) else None,
        getattr(parallel, "ep", 1),
    )
    for cand in candidates:
        if type(cand) is int and cand > 0:
            return cand
    return max(1, int(getattr(parallel, "ep", 1)))


def _resolve_ep_payload_spec(
    op: OpSpec,
    meta: Mapping[str, Any],
    *,
    shape: tuple[int, ...],
    is_combine: bool,
) -> tuple[float, int, float, int, int]:
    """Return ``(payload_eb, elems_per_row, scale_eb, scale_elems_per_row, framed_row_bytes)``."""
    mc2_phase = meta.get("mc2_phase")
    has_mc2_phase = isinstance(mc2_phase, Mapping)
    row_fmt = meta.get(_EXPERT_ROW_FORMAT)
    framed_row_bytes = 0
    if has_mc2_phase and isinstance(row_fmt, Mapping):
        fmt_key = "reverse_bytes" if is_combine else "forward_bytes"
        raw_framed = row_fmt.get(fmt_key)
        if isinstance(raw_framed, (int, float)) and not isinstance(raw_framed, bool) and raw_framed > 0:
            framed_row_bytes = int(round(float(raw_framed)))
    is_scale_op = (
        op.recipe == "expert_scale_dispatch"
        or str(meta.get("payload_kind") or "") in {"block_scale", "row_scale"}
    )
    if is_scale_op:
        raw_dt = str(meta.get("payload_dtype") or meta.get("scale_dtype") or op.dtype or "fp32")
        elems_per_row = math.prod(shape[1:]) if len(shape) > 1 else 1
        return float(dtype_bytes(raw_dt)), max(1, int(elems_per_row)), 0.0, 0, framed_row_bytes
    if is_combine:
        raw_dt = str(meta.get("combine_dtype") or meta.get("payload_dtype") or op.dtype or "bf16")
        elems_per_row = int(meta.get("row_elements") or (shape[-1] if shape else 0))
    else:
        raw_dt = str(
            meta.get("payload_dtype")
            or (mc2_phase.get("payload_dtype") if has_mc2_phase else "")
            or op.dtype
            or meta.get("dispatch_dtype")
            or "bf16"
        )
        elems_per_row = int(
            meta.get("row_elements")
            or (mc2_phase.get("width") if has_mc2_phase else 0)
            or (shape[-1] if shape else 0)
        )
    norm_dt = raw_dt.strip().lower()
    mx_payload_eb = _COMPOSITE_MX_PAYLOAD_BYTES.get(norm_dt)
    if mx_payload_eb is not None:
        s_group = max(1, int(meta.get("scale_group") or _MX_GROUP_SIZE))
        s_elems = math.ceil(elems_per_row / s_group) if elems_per_row > 0 else 0
        return mx_payload_eb, max(0, elems_per_row), 1.0, s_elems, framed_row_bytes
    payload_eb = float(dtype_bytes(raw_dt))
    inline_sb = float(meta.get("inline_scale_bytes", 0.0) or 0.0)
    if inline_sb > 0.0 and not is_combine:
        scale_dt = str(meta.get("scale_dtype") or "fp8_e8m0")
        scale_eb = float(dtype_bytes(scale_dt))
        scale_elems = max(1, int(round(inline_sb / scale_eb)))
        return payload_eb, max(0, elems_per_row), scale_eb, scale_elems, framed_row_bytes
    return payload_eb, max(0, elems_per_row), 0.0, 0, framed_row_bytes


def _peer_counts_from_token_route(
    route: Mapping[str, Any], *, size: int, is_combine: bool,
) -> tuple[tuple[int, ...], ...] | None:
    owners = route.get("source_owners")
    topk = route.get("topk_ids")
    placement = route.get("expert_placement")
    if owners is None or topk is None or placement is None or size < 1:
        return None
    cells = [[0] * size for _ in range(size)]
    for src_raw, expert_row in zip(owners, topk):
        src_r = int(src_raw)
        if not 0 <= src_r < size:
            continue
        for expert in expert_row:
            dst_r = int(placement[int(expert)][0])
            if 0 <= dst_r < size:
                cells[src_r][dst_r] += 1
    if is_combine:
        return tuple(tuple(cells[d][s] for d in range(size)) for s in range(size))
    return tuple(tuple(row) for row in cells)


def _uniform_peers_outgoing_evidence(
    traffic: Mapping[str, Any],
    *,
    source_rank: int,
    is_stat: bool,
    row_bytes: float,
) -> tuple[str, tuple[int, ...] | tuple[float, ...] | None] | None:
    """Extract per-peer outgoing bytes from a ``uniform_peers`` peer_traffic ledger."""
    raw_src = traffic.get("source_bytes")
    if not isinstance(raw_src, (tuple, list)) or len(raw_src) < 2:
        return None
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_src):
        return None
    vals = tuple(float(v) for v in raw_src)
    size = len(vals)
    eff_rank = source_rank if source_rank < size else (source_rank % size)
    is_transpose = str(traffic.get("direction") or "forward").strip().lower() == "transpose"
    denom = float(size - 1)
    off_diag = tuple(
        (vals[d] / denom) if is_transpose else (vals[eff_rank] / denom)
        for d in range(size)
        if d != eff_rank
    )
    if all(val <= 0.0 for val in off_diag):
        return "zero", ()
    is_uniform = all(math.isclose(v, vals[0], rel_tol=1e-9, abs_tol=_INT_ROW_TOL) for v in vals)
    if is_uniform and not is_stat:
        return "uniform_source_bytes", (vals[eff_rank],)
    if is_stat:
        return "expected_bytes", off_diag
    if row_bytes > 0.0 and all(
        math.isclose(val / row_bytes, float(round(val / row_bytes)), rel_tol=0.0, abs_tol=_INT_ROW_TOL)
        for val in off_diag if val > 0.0
    ):
        return "exact_rows", tuple(int(round(val / row_bytes)) for val in off_diag if val > 0.0)
    if all(
        math.isclose(val, float(round(val)), rel_tol=0.0, abs_tol=_INT_ROW_TOL)
        for val in off_diag if val > 0.0
    ):
        return "exact_bytes", tuple(int(round(val)) for val in off_diag if val > 0.0)
    return "expected_bytes", off_diag


def _extract_peer_route_evidence(
    op: OpSpec,
    meta: Mapping[str, Any],
    *,
    ep_width: int,
    source_rank: int,
    is_combine: bool,
    row_bytes: float,
) -> tuple[str, tuple[int, ...] | tuple[float, ...] | None]:
    """Extract finalized per-peer outgoing traffic for ``source_rank``."""
    routing_basis = str(meta.get("routing_basis") or "").strip().lower()
    traffic_model = str(meta.get("traffic_model") or "").strip().lower()
    has_explicit_route = (
        routing_basis in _REALIZED_ROUTING_BASES
        or traffic_model in _REALIZED_ROUTING_BASES
        or _token_route_from_op(op) is not None
        or isinstance(meta.get("source_token_mask"), Mapping)
        or _routing_peer_counts(op) is not None
    )
    is_stat = (
        routing_basis in _STATISTICAL_TRAFFIC_MODELS
        or traffic_model in _STATISTICAL_TRAFFIC_MODELS
        or (bool(meta.get("deepep_mode")) and not has_explicit_route)
    )
    traffic = meta.get("peer_traffic")
    if isinstance(traffic, Mapping) and traffic.get("kind") == "matrix":
        matrix = traffic.get("payload_bytes")
        if isinstance(matrix, (tuple, list)) and matrix:
            eff_rank = source_rank if source_rank < len(matrix) else (source_rank % len(matrix))
            row = matrix[eff_rank]
            off_diag = tuple(float(row[d]) for d in range(len(row)) if d != eff_rank)
            if all(val <= 0.0 for val in off_diag):
                return "zero", ()
            if is_stat:
                return "expected_bytes", off_diag
            if row_bytes > 0.0 and all(
                math.isclose(val / row_bytes, float(round(val / row_bytes)), rel_tol=0.0, abs_tol=_INT_ROW_TOL)
                for val in off_diag if val > 0.0
            ):
                return "exact_rows", tuple(int(round(val / row_bytes)) for val in off_diag if val > 0.0)
            return "exact_bytes", tuple(int(math.ceil(val - _CEIL_EPS)) for val in off_diag if val > 0.0)
    if isinstance(traffic, Mapping) and traffic.get("kind") == "uniform_peers":
        resolved_up = _uniform_peers_outgoing_evidence(
            traffic, source_rank=source_rank, is_stat=is_stat, row_bytes=row_bytes,
        )
        if resolved_up is not None:
            return resolved_up

    mc2_phase = meta.get("mc2_phase")
    int_cells: tuple[tuple[int, ...], ...] | None = None
    if isinstance(mc2_phase, Mapping) and mc2_phase.get("route_matrix") is not None:
        raw_m = tuple(tuple(int(v) for v in row) for row in mc2_phase["route_matrix"])
        reverse_m = bool(mc2_phase.get("route_reverse")) or is_combine
        int_cells = (
            tuple(tuple(raw_m[d][s] for d in range(len(raw_m))) for s in range(len(raw_m)))
            if reverse_m else raw_m
        )
    else:
        routing = _routing_peer_counts(op)
        if routing is not None:
            raw_m = routing[0]
            int_cells = (
                tuple(tuple(raw_m[d][s] for d in range(len(raw_m))) for s in range(len(raw_m)))
                if is_combine else raw_m
            )
        else:
            token_route = _token_route_from_op(op)
            if token_route is None and isinstance(meta.get("source_token_mask"), Mapping):
                token_route = meta["source_token_mask"]
            if isinstance(token_route, Mapping):
                int_cells = _peer_counts_from_token_route(token_route, size=ep_width, is_combine=is_combine)
    if int_cells:
        eff_rank = source_rank if source_rank < len(int_cells) else (source_rank % len(int_cells))
        counts = tuple(int(int_cells[eff_rank][d]) for d in range(len(int_cells)) if d != eff_rank and int_cells[eff_rank][d] > 0)
        return ("exact_rows", counts) if counts else ("zero", ())
    if isinstance(mc2_phase, Mapping) and mc2_phase.get("route_matrix_bytes") is not None:
        raw_bm = mc2_phase["route_matrix_bytes"]
        if isinstance(raw_bm, (tuple, list)) and raw_bm:
            eff_rank = source_rank if source_rank < len(raw_bm) else (source_rank % len(raw_bm))
            off_diag = tuple(float(raw_bm[eff_rank][d]) for d in range(len(raw_bm[eff_rank])) if d != eff_rank)
            return ("zero", ()) if all(val <= 0.0 for val in off_diag) else ("expected_bytes", off_diag)
    return "none", None


def _reshard_from_active_uniform_bytes(
    *,
    tensor_role: str,
    shape: tuple[int, ...],
    ep_width: int,
    target_dir_bytes: float,
    payload_eb: float,
    row_bytes: float,
    op_id: str,
) -> ReshardAction:
    """Derive exact uniform EP ReshardAction for active routed bytes without padded-shape inflation."""
    uniform_rf = (ep_width - 1) / float(ep_width)
    token_dim = 0 if shape else None
    if target_dir_bytes <= 0.0:
        src0 = TensorShardingSpec(tensor_role, shape, (AxisPartition("token", "dp", ep_width, dim=token_dim),))
        dst0 = TensorShardingSpec(tensor_role, shape, (AxisPartition("expert", "ep", ep_width, dim=token_dim),))
        return derive_reshard(src0, dst0, elem_bytes=payload_eb, ep_remote_fraction=0.0, op_id=op_id)
    if row_bytes > 0.0 and uniform_rf > 0.0:
        active_rows_f = target_dir_bytes / (row_bytes * uniform_rf)
        active_rows_i = int(round(active_rows_f))
        if (
            active_rows_i > 0
            and math.isclose(active_rows_f, float(active_rows_i), rel_tol=1e-9, abs_tol=_INT_ROW_TOL)
            and shape
        ):
            active_shape = (active_rows_i, *shape[1:])
            a_src = TensorShardingSpec(tensor_role, active_shape, (AxisPartition("token", "dp", ep_width, dim=0),))
            a_dst = TensorShardingSpec(tensor_role, active_shape, (AxisPartition("expert", "ep", ep_width, dim=0),))
            return derive_reshard(a_src, a_dst, elem_bytes=payload_eb, op_id=op_id)
    src = TensorShardingSpec(tensor_role, shape, (AxisPartition("token", "dp", ep_width, dim=token_dim),))
    dst = TensorShardingSpec(tensor_role, shape, (AxisPartition("expert", "ep", ep_width, dim=token_dim),))
    full_bytes = (float(shape[0]) * row_bytes) if (shape and row_bytes > 0.0) else 0.0
    if full_bytes > 0.0 and 0.0 < (target_dir_bytes / full_bytes) < 1.0:
        return derive_reshard(
            src, dst, elem_bytes=payload_eb,
            ep_remote_fraction=target_dir_bytes / full_bytes,
            op_id=op_id,
        )
    dir_int = int(round(target_dir_bytes))
    return ReshardAction("alltoall", "ep", ep_width, dir_int, False, "ep_active_uniform_traffic", op_id=op_id)


def _pack_exact_peer_rows(
    src: TensorShardingSpec,
    dst: TensorShardingSpec,
    counts: tuple[int, ...],
    *,
    payload_eb: float,
    elems_per_row: int,
    scale_eb: float,
    scale_elems_per_row: int,
    framed_row_bytes: int,
    op_id: str,
) -> ReshardAction:
    """Pack exact realized per-peer row counts through L0 ``derive_reshard``."""
    if framed_row_bytes > 0:
        return derive_reshard(
            src, dst, elem_bytes=1,
            peer_slices=tuple(c * framed_row_bytes for c in counts),
            op_id=op_id,
        )
    if scale_elems_per_row > 0 and scale_eb > 0.0:
        peer_bytes: list[int] = []
        for count in counts:
            p_b = derive_reshard(
                src, dst, elem_bytes=payload_eb,
                remote_slice_shape=(count * elems_per_row,),
                op_id=op_id,
            ).directional_bytes_per_rank
            s_b = derive_reshard(
                src, dst, elem_bytes=scale_eb,
                remote_slice_shape=(count * scale_elems_per_row,),
                op_id=op_id,
            ).directional_bytes_per_rank
            peer_bytes.append(p_b + s_b)
        return derive_reshard(src, dst, elem_bytes=1, peer_slices=tuple(peer_bytes), op_id=op_id)
    return derive_reshard(
        src, dst, elem_bytes=payload_eb,
        peer_slices=tuple(c * elems_per_row for c in counts),
        op_id=op_id,
    )


def project_ep_exchange_action(
    op: OpSpec,
    parallel: ParallelSpec,
    *,
    source_rank: int = 0,
) -> ReshardAction:
    """[Cohesive-Pipeline] Single-source L3 publisher of exact per-occurrence EP ``ReshardAction``."""
    if isinstance(source_rank, bool) or not isinstance(source_rank, int) or source_rank < 0:
        raise ModelingError(f"ep_exchange_source_rank_invalid:{source_rank!r}")
    meta = dict(op.metadata)
    ep_width = _resolve_ep_width(op, meta, parallel)
    if ep_width <= 1:
        return ReshardAction("none", "replicated", 1, 0, False, "ep_single_rank", op_id=op.op_id)
    shape = tuple(max(0, int(d)) for d in (op.local_shape or op.semantic_shape or ()))
    effects = set(meta.get("semantic_effects") or ())
    mc2_phase = meta.get("mc2_phase")
    is_combine = (
        "moe_reverse_transport" in effects
        or "combine" in str(op.recipe or "").lower()
        or (isinstance(mc2_phase, Mapping) and bool(mc2_phase.get("route_reverse")))
        or bool(meta.get("transpose_of_source_assignments"))
    )
    payload_eb, elems_per_row, scale_eb, scale_elems_per_row, framed_row_bytes = _resolve_ep_payload_spec(
        op, meta, shape=shape, is_combine=is_combine,
    )
    row_bytes = float(meta.get("row_bytes", meta.get("payload_row_bytes", 0.0)) or 0.0)
    if row_bytes <= 0.0:
        row_bytes = (
            float(framed_row_bytes)
            if framed_row_bytes > 0
            else (float(elems_per_row) * payload_eb + float(scale_elems_per_row) * scale_eb)
        )
    tensor_role = op.family or "alltoall"
    token_dim = 0 if shape else None
    src = TensorShardingSpec(tensor_role, shape, (AxisPartition("token", "dp", ep_width, dim=token_dim),))
    dst = TensorShardingSpec(tensor_role, shape, (AxisPartition("expert", "ep", ep_width, dim=token_dim),))
    kind, evidence = _extract_peer_route_evidence(
        op, meta, ep_width=ep_width, source_rank=source_rank,
        is_combine=is_combine, row_bytes=row_bytes,
    )
    if kind == "zero":
        return derive_reshard(src, dst, elem_bytes=payload_eb, ep_remote_fraction=0.0, op_id=op.op_id)
    if kind == "uniform_source_bytes":
        src_b = float((evidence or (0.0,))[0])  # type: ignore[index]
        uniform_rf_up = (ep_width - 1) / float(ep_width)
        shape_matches = (
            bool(shape)
            and row_bytes > 0.0
            and math.isclose(float(shape[0]) * row_bytes * uniform_rf_up, src_b, rel_tol=1e-9, abs_tol=_INT_ROW_TOL)
        )
        if not shape_matches:
            return _reshard_from_active_uniform_bytes(
                tensor_role=tensor_role, shape=shape, ep_width=ep_width,
                target_dir_bytes=src_b, payload_eb=payload_eb, row_bytes=row_bytes,
                op_id=op.op_id,
            )
    if kind == "exact_rows":
        return _pack_exact_peer_rows(
            src, dst, evidence,  # type: ignore[arg-type]
            payload_eb=payload_eb, elems_per_row=elems_per_row,
            scale_eb=scale_eb, scale_elems_per_row=scale_elems_per_row,
            framed_row_bytes=framed_row_bytes, op_id=op.op_id,
        )
    if kind == "exact_bytes":
        return derive_reshard(src, dst, elem_bytes=1, peer_slices=evidence, op_id=op.op_id)  # type: ignore[arg-type]
    if kind == "expected_bytes":
        exp_total = max(0.0, math.fsum(evidence or ()))  # type: ignore[arg-type]
        full_bytes = (float(shape[0]) * row_bytes) if (shape and row_bytes > 0.0) else 0.0
        if exp_total <= 0.0:
            return derive_reshard(src, dst, elem_bytes=payload_eb, ep_remote_fraction=0.0, op_id=op.op_id)
        if full_bytes > 0.0 and 0.0 < (exp_total / full_bytes) < 1.0:
            return derive_reshard(
                src, dst, elem_bytes=payload_eb, ep_remote_fraction=exp_total / full_bytes, op_id=op.op_id,
            )
        return ReshardAction("alltoall", "ep", ep_width, int(exp_total), False, "ep_expected_traffic", op_id=op.op_id)

    raw_rf = meta.get("remote_fraction")
    rf = float(raw_rf) if (raw_rf is not None and not isinstance(raw_rf, bool)) else None
    link_raw = float(op.link_bytes or 0.0)
    if rf == 0.0 or link_raw <= 0.0:
        return derive_reshard(src, dst, elem_bytes=payload_eb, ep_remote_fraction=0.0, op_id=op.op_id)
    uniform_rf = (ep_width - 1) / float(ep_width)
    if (
        isinstance(meta.get("mc2_v2_caller"), Mapping)
        and shape
        and row_bytes > 0.0
        and not math.isclose(float(shape[0]) * row_bytes * uniform_rf, link_raw, rel_tol=1e-6, abs_tol=_INT_ROW_TOL)
    ):
        return _reshard_from_active_uniform_bytes(
            tensor_role=tensor_role, shape=shape, ep_width=ep_width,
            target_dir_bytes=link_raw, payload_eb=payload_eb, row_bytes=row_bytes,
            op_id=op.op_id,
        )
    routing_basis = str(meta.get("routing_basis") or "").strip().lower()
    traffic_model = str(meta.get("traffic_model") or "").strip().lower()
    eplb = float(meta.get("eplb_peak_to_avg", 1.0) or 1.0)
    raw_src_rows = meta.get("source_rows")
    fractional_rows = (
        isinstance(raw_src_rows, float)
        and not math.isclose(raw_src_rows, float(round(raw_src_rows)), rel_tol=0.0, abs_tol=_INT_ROW_TOL)
    )
    non_uniform_rf = (
        rf is not None
        and 0.0 < rf < 1.0
        and not math.isclose(rf, uniform_rf, rel_tol=0.0, abs_tol=_INT_ROW_TOL)
    )
    is_expected_only = (
        routing_basis in _STATISTICAL_TRAFFIC_MODELS
        or traffic_model in _STATISTICAL_TRAFFIC_MODELS
        or bool(meta.get("deepep_mode"))
        or bool(meta.get("deepep_overlap_branch"))
        or not math.isclose(eplb, 1.0, rel_tol=0.0, abs_tol=_INT_ROW_TOL)
        or fractional_rows
        or non_uniform_rf
    )
    if is_expected_only:
        full_bytes = (float(shape[0]) * row_bytes) if (shape and row_bytes > 0.0) else 0.0
        if non_uniform_rf and rf is not None:
            eff_rf = rf
        elif full_bytes > 0.0 and 0.0 < (link_raw / full_bytes) < 1.0:
            eff_rf = link_raw / full_bytes
        else:
            eff_rf = uniform_rf
        return derive_reshard(src, dst, elem_bytes=payload_eb, ep_remote_fraction=eff_rf, op_id=op.op_id)
    if rf == 1.0:
        if framed_row_bytes > 0 and shape:
            return derive_reshard(src, dst, elem_bytes=1, remote_slice_shape=(shape[0] * framed_row_bytes,), op_id=op.op_id)
        if scale_elems_per_row > 0 and shape:
            return _pack_exact_peer_rows(
                src, dst, (shape[0],),
                payload_eb=payload_eb, elems_per_row=elems_per_row,
                scale_eb=scale_eb, scale_elems_per_row=scale_elems_per_row,
                framed_row_bytes=0, op_id=op.op_id,
            )
        return derive_reshard(src, dst, elem_bytes=payload_eb, ep_remote_fraction=1.0, op_id=op.op_id)
    if framed_row_bytes > 0 and shape:
        if shape[0] % ep_width == 0:
            per_peer = (shape[0] // ep_width) * framed_row_bytes
            return derive_reshard(
                src, dst, elem_bytes=1, peer_slices=(per_peer,) * (ep_width - 1), op_id=op.op_id,
            )
        return derive_reshard(src, dst, elem_bytes=payload_eb, ep_remote_fraction=uniform_rf, op_id=op.op_id)
    if scale_elems_per_row > 0 and scale_eb > 0.0 and shape:
        p_act = derive_reshard(src, dst, elem_bytes=payload_eb, op_id=op.op_id)
        s_shape = (shape[0], scale_elems_per_row)
        s_src = TensorShardingSpec(tensor_role, s_shape, (AxisPartition("token", "dp", ep_width, dim=0),))
        s_dst = TensorShardingSpec(tensor_role, s_shape, (AxisPartition("expert", "ep", ep_width, dim=0),))
        s_act = derive_reshard(s_src, s_dst, elem_bytes=scale_eb, op_id=op.op_id)
        total_b = p_act.directional_bytes_per_rank + s_act.directional_bytes_per_rank
        if p_act.irreducible and s_act.irreducible:
            return derive_reshard(src, dst, elem_bytes=1, remote_slice_shape=(total_b,), op_id=op.op_id)
        return ReshardAction("alltoall", "ep", ep_width, total_b, False, "ep_alltoall_reshard", op_id=op.op_id)
    return derive_reshard(src, dst, elem_bytes=payload_eb, op_id=op.op_id)


def _norm_abi_dtype(raw: object, default: str = "") -> str:
    tok = str(raw or "").strip().lower().replace("-", "_")
    if not tok:
        return default
    return _ABI_DTYPE_ALIASES.get(tok, tok)


def _layout_attr(layout: Any, name: str, default: Any = None) -> Any:
    if isinstance(layout, Mapping):
        return layout.get(name, default)
    return getattr(layout, name, default)


def _resolve_dispatch_quant_inputs(
    op: OpSpec,
    meta: Mapping[str, Any],
) -> tuple[str, str, str, bool, str, int, int]:
    """Resolve ``(in_dt, out_dt, qmode_tok, has_in_scales, in_scale_dt, mx_group, mx_pack)``."""
    mc2_phase = meta.get("mc2_phase") if isinstance(meta.get("mc2_phase"), Mapping) else {}
    mc2_contract = meta.get("mc2_contract") if isinstance(meta.get("mc2_contract"), Mapping) else {}
    row_layout = meta.get("row_layout") or mc2_contract.get("row_layout")
    p_abi = getattr(op, "precision_abi", None)

    raw_in = (
        _layout_attr(row_layout, "input_dtype")
        or meta.get("input_format")
        or meta.get("input_dtype")
        or meta.get("source_dtype")
        or mc2_phase.get("input_dtype")
        or mc2_phase.get("dtype")
        or (p_abi.input_dtype if p_abi is not None else "")
        or meta.get("activation_format")
        or op.dtype
        or "bf16"
    )
    in_dt = _norm_abi_dtype(raw_in, "bf16")
    raw_out = (
        _layout_attr(row_layout, "payload_dtype")
        or mc2_phase.get("payload_dtype")
        or meta.get("output_format")
        or meta.get("payload_dtype")
        or meta.get("dispatch_dtype")
        or (p_abi.output_dtype if p_abi is not None else "")
        or in_dt
    )
    out_dt = _norm_abi_dtype(raw_out, in_dt)
    raw_qmode = (
        _layout_attr(row_layout, "quant_mode")
        if _layout_attr(row_layout, "quant_mode") not in (None, "")
        else meta.get(
            "dispatch_quant_mode",
            mc2_phase.get(
                "dispatch_quant",
                meta.get("dispatch_quant", meta.get("quant_mode", "none")),
            ),
        )
    )
    qmode_tok = str(raw_qmode if raw_qmode is not None else "none").strip().lower()
    mx_group = max(1, int(meta.get("activation_group_size") or meta.get("scale_group") or _MX_GROUP_SIZE))
    mx_pack = max(1, int(meta.get("scale_pack") or _MX_SCALE_PACK))

    explicit_scale_flag = meta.get("has_input_scales")
    layout_in_scale_b = _layout_attr(row_layout, "input_scale_bytes")
    raw_in_scale_dt = (
        meta.get("input_scale_format")
        or meta.get("input_scale_dtype")
        or (
            meta.get("activation_scale_format")
            if in_dt == "fp8_e4m3fn" else ""
        )
        or (
            meta.get("scale_dtype")
            if in_dt == "fp8_e4m3fn" else ""
        )
        or (
            p_abi.act_scale_dtype
            if (p_abi is not None and in_dt == "fp8_e4m3fn") else ""
        )
    )
    norm_in_scale_dt = _norm_abi_dtype(raw_in_scale_dt, "")
    if norm_in_scale_dt == "none":
        norm_in_scale_dt = ""
    if explicit_scale_flag is False:
        has_in_scales = False
        in_scale_dt = ""
    elif layout_in_scale_b is not None:
        has_in_scales = int(layout_in_scale_b) > 0 or bool(norm_in_scale_dt)
        in_scale_dt = norm_in_scale_dt or ("fp8_e8m0" if has_in_scales else "")
    elif norm_in_scale_dt:
        has_in_scales = True
        in_scale_dt = norm_in_scale_dt
    elif explicit_scale_flag is True:
        has_in_scales = True
        in_scale_dt = "fp8_e8m0"
    else:
        has_in_scales = False
        in_scale_dt = ""
    return in_dt, out_dt, qmode_tok, has_in_scales, in_scale_dt, mx_group, mx_pack


def project_native_dispatch_ports(
    op: OpSpec,
    *,
    geom: ResolvedLayerGeometry,
    world_size: int,
    soc_arch: SocArch,
) -> tuple[tuple[OperandPortSig, ...], tuple[OperandPortSig, ...], int]:
    """Forward L3 native DispatchV2/V3 operand/output port projector for ABI verification."""
    if soc_arch not in SOC_ARCHS:
        raise ModelingError(f"dispatch_ports_soc_arch_invalid:{soc_arch!r}")
    ws = max(1, int(world_size))
    meta = dict(op.metadata)
    mc2_phase = meta.get("mc2_phase") if isinstance(meta.get("mc2_phase"), Mapping) else {}
    mc2_contract = meta.get("mc2_contract") if isinstance(meta.get("mc2_contract"), Mapping) else {}
    row_layout = meta.get("row_layout") or mc2_contract.get("row_layout")

    raw_hidden = (
        _layout_attr(row_layout, "width")
        or mc2_phase.get("width")
        or meta.get("row_elements")
        or (op.local_shape[-1] if len(op.local_shape) >= 2 and op.local_shape[-1] > 0 else 0)
        or geom.hidden_size
    )
    hidden = max(1, int(raw_hidden))
    raw_m = (
        mc2_phase.get("source_tokens")
        or meta.get("source_tokens")
        or (op.local_shape[0] if len(op.local_shape) >= 1 and op.local_shape[0] > 0 else 1)
    )
    m = max(1, int(math.ceil(float(raw_m))))
    experts = max(0, int(mc2_phase.get("experts") or meta.get("moe_num_experts") or geom.num_routed_experts))
    top_k = max(1, int(mc2_phase.get("top_k") or geom.num_experts_per_tok or 1))
    per_rank = max(1, (experts + ws - 1) // ws) if experts > 0 else 1
    min_cap = m * ws * min(per_rank, top_k)
    declared_cap = int(meta.get("capacity_rows") or 0)
    act_payload_shape = meta.get("activation_payload_shape")
    if isinstance(act_payload_shape, (tuple, list)) and act_payload_shape:
        declared_cap = max(declared_cap, int(act_payload_shape[0]))
    cap = max(min_cap, declared_cap)

    in_dt, out_dt, qmode_tok, has_in_scales, in_scale_dt, mx_group, mx_pack = _resolve_dispatch_quant_inputs(
        op, meta,
    )
    raw_in_scale_shape = meta.get("input_scale_shape")
    in_scale_shape = (
        tuple(int(d) for d in raw_in_scale_shape)
        if isinstance(raw_in_scale_shape, (tuple, list)) and raw_in_scale_shape
        else _scale_shape(m, hidden, group=mx_group, pack=mx_pack)
    )
    out_mx_scale_shape = _scale_shape(cap, hidden, group=mx_group, pack=mx_pack)

    if in_dt == "fp8_e4m3fn":
        dispatch_quant_mode = _DISPATCH_QUANT_PASSTHROUGH
        eff_out_dt = out_dt or "fp8_e4m3fn"
        dyn_scale_dt = in_scale_dt if has_in_scales else "fp8_e8m0"
        x_port = OperandPortSig(
            role="x",
            dtype="fp8_e4m3fn",
            layout="ND",
            transposed=False,
            shape=(m, hidden),
            quant_mode="mx_fp8",
            group_shape=(mx_group,),
            scale_dtype=in_scale_dt if has_in_scales else "none",
            scale_shape=in_scale_shape if has_in_scales else (),
        )
        expert_ids_port = OperandPortSig(
            role="expert_ids", dtype="int32", layout="ND", transposed=False,
            shape=(m, top_k), quant_mode="none", group_shape=(), scale_dtype="none", scale_shape=(),
        )
        if has_in_scales:
            scales_port = OperandPortSig(
                role="scales", dtype=in_scale_dt, layout="ND", transposed=False,
                shape=in_scale_shape, quant_mode="none", group_shape=(), scale_dtype="none", scale_shape=(),
            )
            inputs: tuple[OperandPortSig, ...] = (x_port, expert_ids_port, scales_port)
        else:
            inputs = (x_port, expert_ids_port)
        expand_x_port = OperandPortSig(
            role="expand_x", dtype=eff_out_dt, layout="ND", transposed=False,
            shape=(cap, hidden), quant_mode="mx_fp8", group_shape=(mx_group,),
            scale_dtype=dyn_scale_dt, scale_shape=out_mx_scale_shape,
        )
        dyn_scales_shape = out_mx_scale_shape
    elif qmode_tok in _MX_QUANT_TOKENS or (in_dt in _DENSE_FLOAT_DTYPES and out_dt == "fp8_e4m3fn"):
        dispatch_quant_mode = _DISPATCH_QUANT_MXFP8
        dyn_scale_dt = "fp8_e8m0"
        inputs = (
            OperandPortSig(
                role="x", dtype=in_dt, layout="ND", transposed=False,
                shape=(m, hidden), quant_mode="dense", group_shape=(), scale_dtype="none", scale_shape=(),
            ),
            OperandPortSig(
                role="expert_ids", dtype="int32", layout="ND", transposed=False,
                shape=(m, top_k), quant_mode="none", group_shape=(), scale_dtype="none", scale_shape=(),
            ),
        )
        expand_x_port = OperandPortSig(
            role="expand_x", dtype="fp8_e4m3fn", layout="ND", transposed=False,
            shape=(cap, hidden), quant_mode="mx_fp8", group_shape=(mx_group,),
            scale_dtype="fp8_e8m0", scale_shape=out_mx_scale_shape,
        )
        dyn_scales_shape = out_mx_scale_shape
    elif qmode_tok in _INT8_QUANT_TOKENS or out_dt == "int8":
        dispatch_quant_mode = _DISPATCH_QUANT_INT8
        dyn_scale_dt = "fp32"
        inputs = (
            OperandPortSig(
                role="x", dtype=in_dt, layout="ND", transposed=False,
                shape=(m, hidden), quant_mode="dense", group_shape=(), scale_dtype="none", scale_shape=(),
            ),
            OperandPortSig(
                role="expert_ids", dtype="int32", layout="ND", transposed=False,
                shape=(m, top_k), quant_mode="none", group_shape=(), scale_dtype="none", scale_shape=(),
            ),
        )
        expand_x_port = OperandPortSig(
            role="expand_x", dtype="int8", layout="ND", transposed=False,
            shape=(cap, hidden), quant_mode="per_token", group_shape=(),
            scale_dtype="fp32", scale_shape=(cap,),
        )
        dyn_scales_shape = (cap,)
    else:
        dispatch_quant_mode = _DISPATCH_QUANT_PASSTHROUGH
        eff_out_dt = out_dt or in_dt
        dyn_scale_dt = "fp32"
        inputs = (
            OperandPortSig(
                role="x", dtype=in_dt, layout="ND", transposed=False,
                shape=(m, hidden), quant_mode="dense", group_shape=(), scale_dtype="none", scale_shape=(),
            ),
            OperandPortSig(
                role="expert_ids", dtype="int32", layout="ND", transposed=False,
                shape=(m, top_k), quant_mode="none", group_shape=(), scale_dtype="none", scale_shape=(),
            ),
        )
        expand_x_port = OperandPortSig(
            role="expand_x", dtype=eff_out_dt, layout="ND", transposed=False,
            shape=(cap, hidden), quant_mode="dense", group_shape=(),
            scale_dtype="none", scale_shape=(),
        )
        dyn_scales_shape = (cap,)

    outputs: tuple[OperandPortSig, ...] = (
        expand_x_port,
        OperandPortSig(
            role="dynamic_scales", dtype=dyn_scale_dt, layout="ND", transposed=False,
            shape=dyn_scales_shape, quant_mode="none", group_shape=(), scale_dtype="none", scale_shape=(),
        ),
        OperandPortSig(
            role="assist_info_for_combine", dtype="int32", layout="ND", transposed=False,
            shape=(cap,), quant_mode="none", group_shape=(), scale_dtype="none", scale_shape=(),
        ),
        OperandPortSig(
            role="expert_token_nums", dtype="int64", layout="ND", transposed=False,
            shape=(per_rank,), quant_mode="none", group_shape=(), scale_dtype="none", scale_shape=(),
        ),
        OperandPortSig(
            role="ep_recv_counts", dtype="int32", layout="ND", transposed=False,
            shape=(ws,), quant_mode="none", group_shape=(), scale_dtype="none", scale_shape=(),
        ),
        OperandPortSig(
            role="tp_recv_counts", dtype="int32", layout="ND", transposed=False,
            shape=(1,), quant_mode="none", group_shape=(), scale_dtype="none", scale_shape=(),
        ),
        OperandPortSig(
            role="expand_scales", dtype="fp32", layout="ND", transposed=False,
            shape=(cap,), quant_mode="none", group_shape=(), scale_dtype="none", scale_shape=(),
        ),
    )
    return inputs, outputs, dispatch_quant_mode
