# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""SSA edge ordering, value production, input resolution, stream overlap, and affine legalization."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from math import ceil, prod
from types import MappingProxyType
from typing import Final, Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.checkpoint_reader import bits_per_elem
from mindie_agent.sim.hub import graph_rewrite as _gr
from mindie_agent.sim.ir import affine_legalize as _af
from mindie_agent.sim.ir import bindings as _b
from mindie_agent.sim.ir import conservation as _cs
from mindie_agent.sim.ir import leaf_linkage as _ll
from mindie_agent.sim.ir import logical_graph as _lg
from mindie_agent.sim.ir import op_domain_contracts as _od
from mindie_agent.sim.ir import op_extended_contracts as _oe
from mindie_agent.sim.ir import physical_plan as _pp
from mindie_agent.sim.ir import subgraph_conservation as _sc
from mindie_agent.sim.ir.total_values import EMPTY_SLOT as _ES
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.topology import Topology
from mindie_agent.sim.prediction.values import typed as _tv
from mindie_agent.sim.prediction.values.contracts import (
    CacheStore,
    LoweringRole,
    LoweringValue,
    RoutingUse,
    ValueOperation,
    ValuePort,
)
from mindie_agent.sim.prediction.values.uses import (
    cached_zero_inputs,
    explicit_producers,
    native_output_values,
    override_primary_output,
    producer_input_values_logical,
    routing_input_values,
    vision_operand,
    vision_slice_input,
    with_input_ports,
)
from mindie_agent.sim.prediction.values.uses import ordered_edges as ordered_edges
from mindie_agent.sim.schema.abi import OperandPortSig
from mindie_agent.sim.schema.common import ModelingError as _ME
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.tensors import TensorLayout

from . import types as _t
from .ssa_ops import QLI_V2_OPERANDS
from .types import RANK_2, Edges, Node, Shape, Values, abi_dtype, slot_text, unslot


class _Materialization(StrEnum):
    CAT_ZEROS = "cat_zeros"
    CALLER_OWNED_OUTPUT = "caller_owned_output"
    CONCATENATE = "concatenate"


class _StateContract(StrEnum):
    STATE_PUBLISH = "state_publish"


class _Indexer(StrEnum):
    QSA_LIGHTNING_INDEXER_V2 = "qsa_lightning_indexer_v2"


class _CommAxis(StrEnum):
    EP = "ep"


class _Direction(StrEnum):
    D2H = "d2h"


class _Layout(StrEnum):
    STRIDED = "strided"


class _Protocol(StrEnum):
    URMA = "URMA"
    ROCE = "ROCE"


AFFINE_VIEW_FAMILIES: Final[frozenset[str]] = frozenset({"slice_view", "tensor_view"})
_AFFINE_COPY_REASONS = frozenset({"layout_conversion", "token_slice", "split_qkv_native_output"})
_SHARED_STREAMS = frozenset({"shared_expert", "compute_shared_expert", "aux", "shared_stream"})

_SPARSE_REMAP_KERNEL = "_remap_sort"
_QUANT_DTYPES = frozenset({"int8", "int4", "fp8_e4m3fn", "fp8_e5m2", "fp4_e2m1"})
_STREAM_DOM_BY_AXIS: Final[Mapping[str, _ll.StreamDomain]] = MappingProxyType({
    "ep": "comm_hccl_ep_mc2", "pcp": "comm_hccl_cp_ring", "dcp": "comm_hccl_dcp",
    "pp": "comm_hccl_pp", "ulysses": "comm_hccl_ulysses",
})
_ABI_LAY_REMAP = MappingProxyType({"NZ": "FRACTAL_NZ", "PA_BSND": "PA_BBND"})


def _tval(
    producer: str, dtype: str, shape: Sequence[int], output: str | int, source: str, *,
    role: LoweringRole = "input", materialized: bool = True, layout: TensorLayout | None = None, layout_kind: str = "strided",
) -> LoweringValue:
    return _tv.typed_value(producer=producer, dtype=dtype, shape=shape, output=output, role=role,
        source=source, materialized=materialized, layout=layout, layout_kind=layout_kind,)


def produced_values_for(node: Node, by_id: _t.NodesById) -> Values:
    ex, pt, q = node.execution, node.ports, node.quant
    kd, sh, deps = _t.kernels(node), _t.node_shape(node), _t.node_deps(node)
    topk = ex.attention.sel_topk.value_or(kd.sel_topk.value_or(0))
    si = unslot(kd.sparse_indexer)
    match True:
        case _ if kd.indexer_kind.text_or("") == _Indexer.QSA_LIGHTNING_INDEXER_V2 and topk:
            rows = si.query_tokens if si is not None else (sum(s.query for s in ex.attention.sequences) or (sh[0] if sh else 0))
            node = override_primary_output(node, (rows, topk), dtype=Slot.of(_b.DTypeCode.INT32))
        case _ if (node.semantic_kind in _t.INDEXER_FAMILIES and si is not None and si.fused_topk
            and q.selection_output_dtype == Slot.of(_b.DTypeCode.INT32) and not pt.tensor_outputs):
            node = override_primary_output(node, (si.query_tokens, si.topk_items), dtype=Slot.of(_b.DTypeCode.INT32))
        case _ if node.semantic_kind in _t.AGMM_KINDS and all(mnk := _t.typed_matrix_mnk(node, node.semantic_kind)):
            node = override_primary_output(node, (mnk[0], mnk[1]))
        case _ if (
            ((node.semantic_kind == ValueOperation.ALLREDUCE.value and len(sh) == 1 and sh[0] == _t.node_link_bytes(node))
             or (ex.attention.inverse.value_or(False) and _t.native_kind(node) == _pp.OperatorSymbol.INPLACE_PARTIAL_ROTARY_MUL
                 and not pt.native_tensor_view.present)) and len(deps) == 1 and deps[0] in by_id
            and (node.semantic_kind != ValueOperation.ALLREDUCE.value or by_id[deps[0]].semantic_kind != ValueOperation.ALLREDUCE.value)
            and (vals := _tv.produced_values_logical(by_id[deps[0]]))):
            node = override_primary_output(node, vals[0].logical_shape)
        case _ if (_t.is_route_pack_op(node) and pt.payload_producer.present and (pid := pt.payload_producer.value.value) in by_id
            and (pl := _tv.produced_values_logical(by_id[pid])) and pl[0].logical_shape):
            w = ex.pointwise.hidden_size.value_or(pl[0].logical_shape[-1])
            node = replace(node, execution=replace(ex, pointwise=replace(ex.pointwise, hidden_size=Slot.of(w))))
            decl_sh = pt.output_layout.value.shape.value if pt.output_layout.present and pt.output_layout.value.shape.present else ()
            match True:
                case _ if bool(decl_sh):
                    node = override_primary_output(node, decl_sh)
                case _ if bool(node.logical_outputs) and len(node.logical_outputs[0].shape) == RANK_2 and node.logical_outputs[0].shape[1] != w:
                    node = override_primary_output(node, (prod(node.logical_outputs[0].shape), w))
    has_out = bool(node.logical_outputs or pt.tensor_outputs or pt.retained_ports.present or q.output_format.present or q.output_dtype.present)
    if ex.recurrent.state_contract.text_or("") == _StateContract.STATE_PUBLISH or not has_out:
        return ()
    return native_output_values(node, route_pack=_t.is_route_pack_op(node))


def tensors(values: Values) -> tuple[_lg.TensorSpec, ...]:
    return tuple(_lg.TensorSpec(v.value_id, v.logical_shape, v.dtype, ceil(v.bytes)) for v in values)


def _post_adjust_inputs(node: Node, ins: Values) -> Values:
    if _t.is_moe_receive_reorder(node):
        ids, = node.ports.tensor_inputs
        return (*ins, _gr.bound_operand(ids.port.value, ids.dtype.value.value, ids.shape.value))
    nk, sh = _t.native_kind(node), _t.node_shape(node)
    if nk == _t.QSA_MASK_PREP_NATIVE_KIND:
        c, c_sh = ins[0], node.ports.compact_indices_shape.value_or(())
        return (replace(c, logical_shape=c_sh, bytes=prod(c_sh) * dtype_bytes(c.dtype)), _tval("", "int32", (sh[0],), "visible_lens", "qsa_fia_caller"),)
    if nk == _t.QSA_MASK_SCATTER_NATIVE_KIND:
        dst, *upds = ins
        return (replace(dst, logical_shape=dst.storage_shape, bytes=dst.storage_bytes), *upds)
    if nk == _t.QSA_MASK_COPY_NATIVE_KIND and node.semantic_kind == ValueOperation.COPY.value:
        src, = ins
        lay = TensorLayout.contiguous(src.storage_shape).narrow(-1, 0, sh[-1])
        return (_tval(src.producer, src.dtype, sh, src.output, "qsa_fia_mask_copy", layout=lay),)
    if node.semantic_kind == ValueOperation.O_PROJECTION.value and _t.operands(node).activation_concat_axis.present:
        act, *params = ins
        rows, _, w = _t.typed_matrix_mnk(node, "o_projection")
        return (replace(act, logical_shape=(rows, w), storage_shape=(rows, w)), *params)
    return ins


def _sparse_meta_inputs(node: Node, values: _t.ValuesById, by_id: _t.NodesById, dt: str, sparse_meta: bool) -> Values:
    out: list[LoweringValue] = []
    for v in producer_input_values_logical(node, values, dt):
        if v.producer not in by_id:
            out.append(v)
            continue
        src = by_id[v.producer]
        if v.dtype is _b.DTypeCode.INT32 and (
            src.semantic_kind in _t.INDEXER_FAMILIES | {ValueOperation.TOPK.value} or _t.kernels(src).candidate_merge.present
            or _t.operands(src).selection_capacity.present or slot_text(src.execution.lowering.kernel) == _SPARSE_REMAP_KERNEL):
            v = replace(v, consumer_field="sparse_indices")
        elif sparse_meta and src.semantic_kind in {ValueOperation.CACHE_STORE.value, ValueOperation.KV_CACHE_WRITE.value}:
            v = replace(v, consumer_field="ori_kv")
        out.append(v)
    return tuple(out)


def resolve_inputs(node: Node, data_deps: tuple[str, ...], values: _t.ValuesById, by_id: _t.NodesById) -> Values:
    pt, ex = node.ports, node.execution
    if data_deps != node.data_deps or (pt.source_output.present and node.input_producers):
        node = replace(node, data_deps=data_deps, input_producers=() if pt.source_output.present else node.input_producers)
    dt, sh = _t.node_dtype(node), _t.node_shape(node)
    if node.semantic_kind == ValueOperation.TENSOR_MATERIALIZATION.value and pt.materialization.text_or("") == _Materialization.CAT_ZEROS.value:
        return cached_zero_inputs(node, values, dt)
    if slot_text(ex.lowering.semantic_family) == ValueOperation.VISION_POSITION_EMBEDDING.value:
        rows, w = sh[:RANK_2]
        return (vision_operand("self", dt, (ex.token_work.pos_embed_tokens.value_or(0), w)), vision_operand("indices", "int32", (rows,)))
    if sl_sh := pt.vision_slice_shape.value_or(()):
        return (vision_slice_input(node, values, sl_sh),)
    if w := _t.kernels(node).vision_bias_width.value_or(0):
        act, = producer_input_values_logical(node, values, dt)
        return act, vision_operand("bias", dt, (w,))
    sp_meta = any(b.port.value == ValuePort.METADATA for b in pt.input_bindings.value_or(()))
    if _t.kernels(node).paired_float_sfa.value_or(False) or _t.sparse_mla_prefill(node) or sp_meta:
        return _sparse_meta_inputs(node, values, by_id, dt, sp_meta)
    if node.semantic_kind == ValueOperation.ELEMENTWISE.value and ValuePort.CANDIDATE_LENGTHS.value in _t.node_output_names(node) and len(data_deps) == 1:
        sel, = data_deps
        return producer_input_values_logical(node, {sel: (_tv.index_selection_value_logical(by_id[sel], values[sel][0]),)}, dt)
    if _t.is_route_pack_op(node):
        return routing_input_values(node, values, dt, RoutingUse.PACK)
    if _t.is_router_weight_gather(node):
        return routing_input_values(node, values, dt, RoutingUse.GATHER)
    if _t.is_route_unpack_op(node):
        return routing_input_values(node, values, dt, RoutingUse.UNPACK)
    if (
        node.role == _pp.AnalysisPhase.DRAFT.value and node.layer_idx == -1 and node.semantic_kind == ValueOperation.GEMM.value
        and not ex.lowering.context_projection_mode.present and not (len(data_deps) == 1 and data_deps[0] in by_id
                 and (dep := by_id[data_deps[0]]).semantic_kind in {ValueOperation.RMSNORM.value, ValueOperation.ALLGATHER.value}
                 and not dep.execution.lowering.native_implementation.present)
    ):
        return producer_input_values_logical(replace(node, data_deps=()), values, node.quant.input_format.text_or(""))
    match True:
        case _ if _t.native_kind(node) == cann_symbols.QuantSparseLightningIndexer and bool(data_deps):
            node = with_input_ports(node, ((data_deps[0], "payload"), (data_deps[0], "index_scales")))
        case _ if node.semantic_kind == ValueOperation.CAST.value and len(data_deps) == 1 and data_deps[0] in values and not pt.source_output.present and not explicit_producers(node):
            src_dt = slot_text(node.quant.input_dtype, node.quant.input_format.text_or(""))
            hits = tuple(str(v.output) for v in values[data_deps[0]] if src_dt and abi_dtype(v.dtype) == abi_dtype(src_dt) and v.logical_shape == sh)
            if len(hits) == 1:
                node = replace(node, ports=replace(pt, source_output=Slot.of(_cs.PortName(hits[0]))), input_producers=())
        case _ if node.semantic_kind == ValueOperation.ADD_RMSNORM.value:
            exp, n_dt = explicit_producers(node), abi_dtype(dt)
            extra = [
                (d, "residual") for d in data_deps
                if d not in exp and d in values and (p := values[d]) and p[0].output == ValuePort.PAYLOAD
                and abi_dtype(p[0].dtype) != n_dt and any(v.output == ValuePort.RESIDUAL and abi_dtype(v.dtype) == n_dt for v in p)
            ]
            node = with_input_ports(node, extra)
    ins = producer_input_values_logical(node, values, dt)
    ix = _t.kernels(node).sparse_indexer
    if (ix.present and ix.value.quant_v2_reduction.present and ix.value.s2_splits == 1 and not pt.source_views
            and tuple(p.port.value for p in pt.tensor_inputs) == QLI_V2_OPERANDS):
        # Bind the caller's three operands by SSA origin, independent of
        # dependency order. The device binder expands the two scale planes.
        by_port = {v.port_key: v for v in ins}
        q, k, weights, qs, ks = (by_port[p.producer.value.value, p.producer_port.value.value] for p in pt.tensor_inputs)
        if (qs.producer != q.producer or qs.output not in {ValuePort.ACTIVATION_SCALES, ValuePort.INDEX_SCALES}
                or ks.producer not in by_id[k.producer].control_deps or by_id[ks.producer].execution.attention.cache_kind != Slot.of(CacheStore.INDEX_SCALE_STORE.value)):
            raise _ME(f"quant_indexer_v2_descale_source:{node.op_id}")
        return q, weights, k
    return _post_adjust_inputs(node, ins)


def caller_output_port(node: Node) -> str:
    opnds = unslot(node.execution.operands)
    is_own = node.semantic_kind == ValueOperation.TENSOR_COPY.value and node.ports.materialization_reason.text_or("") == _Materialization.CALLER_OWNED_OUTPUT.value
    tgt = opnds.target_output if (is_own and opnds) else _ES
    cands = (
        node.published_call_output_port.value_or(""), slot_text(node.ports.published_call_output),
        tgt.value.value.removeprefix("caller:") if tgt.present and tgt.value.value.startswith("caller:") else "",
    )
    return next((p for p in cands if p), "")


def physical_layouts(values: Values) -> tuple[_pp.PhysicalTensorLayout, ...]:
    return tuple(_pp.PhysicalTensorLayout(
        v.value_id, v.logical_shape, v.storage_shape,
        _pp.parse_physical_storage_format(v.layout_name or v.layout_kind),
        v.dtype, ceil(v.bytes), ceil(v.storage_bytes),
        ceil(v.storage_bytes) if v.role == ValuePort.SCALE.value else 0,
    ) for v in values)


def tensor_ports(values: Values, *, inputs: bool = False) -> Iterator[_ll.TensorPortContract]:
    scales = {v.producer: v for v in values if v.output in _t.SCALE_OUTPUTS}
    # Only the paired MX writer has a separate E8M0 cache result. Keep
    # that binding even for an empty target, without treating unrelated
    # cache inputs (e.g. INT8 + FP16) as attached activation scales.
    mx_cache = (
        not inputs and len(values) == RANK_2 and values[1].output in {ValuePort.SCALE_CACHE, ValuePort.INDEX_SCALES}
        and values[0].producer == values[1].producer
        and abi_dtype(values[0].dtype) == _b.DTypeCode.FP4_E2M1 and abi_dtype(values[1].dtype) == _b.DTypeCode.FP8_E8M0
    )
    pl_prods = {v.producer for v in values if v.output not in _t.SCALE_OUTPUTS and v.producer}
    detached = tuple(v for v in values if inputs and v.output in _t.SCALE_OUTPUTS and v.producer not in pl_prods)
    for v, lay in zip(values, physical_layouts(values), strict=True):
        pid, nm, q = v.producer, str(v.output), v.quant
        live = bool(lay.logical_shape) and min(lay.logical_shape) > 0
        quant = live and bool(pid) and nm not in _t.SCALE_OUTPUTS and (bool(q) or abi_dtype(lay.dtype) in _QUANT_DTYPES)
        sc, is_det = (scales[pid] if quant and pid in scales else None), False
        match mx_cache and nm not in {ValuePort.SCALE_CACHE, ValuePort.INDEX_SCALES}:
            case True:
                sc = values[1]
        if sc is None and inputs and detached and quant and nm != ValuePort.WEIGHT and v.consumer_field != ValuePort.WEIGHT:
            ms = tuple(c for c in detached if c.logical_shape and c.logical_shape[:1] == lay.logical_shape[:1])
            sc, is_det = (ms[0], True) if len(ms) == 1 else (None, False)
        plane = _t.scale_kind(lay.dtype, q, _t.slot_opt(sc))
        sc_p = (sc.input_name if inputs else str(sc.output)) if sc and not is_det else ""
        if plane == _pp.ScaleFormat.E8M0_BLOCK1X32.value and sc is not None:
            sc_e = prod(sc.logical_shape)
            ext, rem = divmod(prod(lay.logical_shape), sc_e) if sc_e else (0, 0)
            grp = ext if ext >= _t.MX_SCALE_DEFAULT_GROUP and not rem else _t.MX_SCALE_DEFAULT_GROUP
        elif sc is not None and len(sc.logical_shape) == RANK_2 and lay.logical_shape:
            gs = sc.logical_shape[-1]
            grp = lay.logical_shape[-1] // gs if gs > 0 and lay.logical_shape[-1] % gs == 0 else 0
        else:
            grp = 0
        p_sh, p_b = lay.physical_shape, lay.physical_bytes
        if nm in _t.SCALE_OUTPUTS and live and abi_dtype(lay.dtype) == _b.DTypeCode.FP8_E8M0 and (pk := _t.pair_packed_e8m0_shape(p_sh)) != p_sh:
            p_sh, p_b = pk, ceil(prod(pk) * dtype_bytes(lay.dtype))
        if sc is not None:
            raw_sc = sc.storage_shape
            sc_sh = _t.pair_packed_e8m0_shape(raw_sc) if plane == _pp.ScaleFormat.E8M0_BLOCK1X32.value else raw_sc
            sc_b = ceil(prod(sc_sh) * dtype_bytes(sc.dtype)) if sc_sh != raw_sc else ceil(sc.storage_bytes)
        else:
            sc_sh, sc_b = (), (p_b if nm in _t.SCALE_OUTPUTS and live and p_sh != lay.physical_shape else (lay.scale_bytes if live else 0))
        yield _ll.TensorPortContract(
            v.input_name if inputs else nm, _t.storage_format(lay.storage_format), lay.dtype,
            lay.logical_shape, p_sh, lay.payload_bytes, p_b,
            scales=_ll.ScalePlane(plane, sc.dtype if sc else "", "", sc_sh, sc_b, grp, sc_p),
            producer_op_id=pid if inputs else "", producer_port_name=nm if inputs else "", quant_already_materialized=bool(q and v.materialized),
        )


def abi_ports(values: Values, ports: _t.Ports, *, matrix_inputs: bool = False, launch_rows: int = 0, launch_cols: int = 0) -> Iterator[_t.PortSig]:
    for v, pt in zip(values, ports, strict=True):
        if matrix_inputs and v.output in _t.SCALE_OUTPUTS:
            continue
        lay = (v.layout_name or v.layout_kind).upper()
        if lay in _ABI_LAY_REMAP:
            lay = _ABI_LAY_REMAP[lay]
        abi_l = lay if _t.is_operand_layout(lay) else (pt.storage_format if _t.is_operand_layout(pt.storage_format) else "ND")
        sh, acc = pt.logical_shape, v.access_shape.value_or(())
        if (
            (matrix_inputs and v.role == ValuePort.ACTIVATION.value and acc and sh and pt.physical_shape and sh[0] < pt.physical_shape[0] and prod(acc) == prod(pt.physical_shape))
            or (launch_rows and pt.port_name == ValuePort.ACTIVATION_SCALES and len(sh) == 1 and sh[0] < launch_rows and pt.physical_shape == (launch_rows,))
        ):
            sh = pt.physical_shape
        if len(sh) == len(pt.physical_shape) >= RANK_2:
            rp = bool(launch_rows and sh[0] < launch_rows == pt.physical_shape[0])
            cp = bool(launch_cols and sh[-1] < launch_cols == pt.physical_shape[-1])
            if (rp and sh[1:] == pt.physical_shape[1:]) or (cp and (sh[:-1] == pt.physical_shape[:-1] or (rp and sh[1:-1] == pt.physical_shape[1:-1]))):
                sh = pt.physical_shape
        yield OperandPortSig.create(
            pt.port_name, abi_dtype(pt.dtype), abi_l, v.transposed, sh, v.quant or "none",
            (pt.scale_group_size,) if pt.scale_group_size else (), abi_dtype(pt.scale_dtype) if pt.scale_dtype else "none", pt.scale_shape,
        )


def ideal_input_ports(inputs: Values, ports: _t.Ports) -> _t.AbiPorts:
    cnts = Counter(p.port_name for p in ports)
    return tuple(replace(p, role=f"{i}:{p.role}") if cnts[p.role] > 1 else p for i, p in enumerate(abi_ports(inputs, ports)))


def materialization_inputs(node: Node, ins: _t.AbiPorts, output: _t.PortSig) -> _t.AbiPorts:
    if node.semantic_kind != ValueOperation.TENSOR_COPY.value:
        return ins
    pt, reason = node.ports, node.ports.materialization_reason.text_or("")
    if reason == _Materialization.CONCATENATE:
        lays = tuple(v.layout.value for v in pt.source_views if v.layout.present)
        shs = tuple(lay.shape.value_or(()) for lay in lays)
        if shs and sum(prod(s) for s in shs) == prod(output.shape):
            s_in = ins * len(shs) if (len(ins) == 1 and all(lay.storage_shape.value_or(()) == ins[0].shape for lay in lays)) else ins
            return tuple(replace(p, shape=s) for p, s in zip(s_in, shs, strict=True)) if len(s_in) == len(shs) else ins
        return ins
    src_sh = _t.layout_shape(pt.source_layout)
    if not src_sh:
        return ins
    if not ins:
        return (_t.port("src", dt, src_sh),) if pt.source_input.present and (dt := node.quant.input_format.text_or("")) else ins
    if prod(src_sh) > prod(ins[0].shape):
        return ins
    src = replace(ins[0], shape=src_sh)
    dst_sh = _t.layout_shape(pt.target_layout) if len(ins) == RANK_2 and reason == _Materialization.CALLER_OWNED_OUTPUT else ()
    return (src, replace(ins[1], shape=dst_sh)) if dst_sh and prod(dst_sh) <= prod(ins[1].shape) else (src, *ins[1:])


def _uses_collective(node: Node) -> bool:
    return bool(_t.node_link_bytes(node)) or (node.execution.moe.moe_transport_kind.present and _t.axis(node) == _CommAxis.EP)


def _stream_domain(node: Node) -> _ll.StreamDomain:
    axis = _t.axis(node)
    collective: _ll.StreamDomain = "comm_hccl_tp_sp"
    if axis in _STREAM_DOM_BY_AXIS:
        collective = _STREAM_DOM_BY_AXIS[axis]
    rules: tuple[tuple[bool, _ll.StreamDomain], ...] = (
        (node.stream in _SHARED_STREAMS, "compute_shared_expert"),
        (_uses_collective(node), collective),
        (node.semantic_kind in _t.OFFLOAD_DIRECTIONS, "dma_cache_offload"),
        (node.semantic_kind == ValueOperation.ATTENTION_METADATA.value, "aicpu_metadata"),
    )
    return next((dom for ok, dom in rules if ok), "compute_main")


def _stream_links(nodes: tuple[Node, ...], edges: Mapping[str, Edges], s_ids: Mapping[str, int], replica: int) -> dict[str, _ll.StreamOverlapContract]:
    doms, strms = {n.op_id: _stream_domain(n) for n in nodes}, {n.op_id: s_ids[n.stream or "main"] for n in nodes}
    sigs, waits = dict[str, _ll.StreamEventHandle](), defaultdict[str, list[_ll.StreamWaitHandle]](list)
    for cons, (data, ctrls) in edges.items():
        for pid in _t.dedupe_str((*data, *ctrls)):
            if pid in strms and strms[pid] != strms[cons]:
                sig = sigs.setdefault(pid, _ll.StreamEventHandle(f"r{replica}:{pid}", pid, strms[pid], doms[pid]))
                waits[cons].append(_ll.StreamWaitHandle(sig.event_id, strms[cons], doms[cons]))
    return {n.op_id: _ll.StreamOverlapContract(strms[n.op_id], doms[n.op_id], wait_events=tuple(waits[n.op_id]),
            signal_events=(sigs[n.op_id],) if n.op_id in sigs else (),) for n in nodes}


def communication_group(topology: Topology, replica: int, node: Node, hw: _t.HwEnv, *, owner_rank: int, comm_axis: str = "") -> _t.CommSlot:
    if node.semantic_kind in _t.OFFLOAD_DIRECTIONS:
        d = _t.OFFLOAD_DIRECTIONS[node.semantic_kind]
        tn: Literal["host_d2h", "host_h2d"] = "host_d2h" if d == _Direction.D2H.value else "host_h2d"
        if not hw.fabric.present or not (ht := hw.fabric.value.tier(tn)).found:
            raise _ME(f"cache_offload_host_tier_missing:{node.op_id}:{tn}")
        if owner_rank not in topology.ranks(replica, node.stage):
            raise _ME(f"communication_group_owner_missing:{node.op_id}:{tn}:rank={owner_rank}")
        return Slot.of(_pp.HcclCommGroup(
            f"{tn}:{owner_rank}", (owner_rank,), "PCIe_D2H" if d == _Direction.D2H.value else "PCIe_H2D",
            fabric_tier=tn, link_semantics=ht.value.semantics, effective_rank_peak_gbps=ht.value.aggregate_physical_peak_gbps(1),))
    if not _uses_collective(node) and not comm_axis:
        return _ES
    ax = comm_axis or _t.axis(node) or ("pp" if node.semantic_kind == ValueOperation.CACHE_TRANSFER.value else "tp")
    stg = node.sharding.source_stage.value_or(node.stage)
    if (ranks := next((g for g in topology.groups(ax, replica, stg, sharding=node.sharding) if owner_rank in g), None)) is None:
        raise _ME(f"communication_group_owner_missing:{node.op_id}:{ax}:rank={owner_rank}")
    fab, gid = unslot(hw.fabric), f"{ax}:{','.join(map(str, ranks))}"
    if fab is None:
        return Slot.of(_pp.HcclCommGroup(gid, ranks, "HCCS"))
    tk: Literal["HCCS", "RoCE", "URMA", "PCIe_H2D", "PCIe_D2H"]
    if node.semantic_kind == ValueOperation.ENGRAM_RH2D.value:
        tier, tk = (tr.value if (tr := fab.tier("host_h2d")).found else None), "PCIe_H2D"
    else:
        pw = unslot(fab.superpod_size) or fab.ranks_per_node
        tier = fab.resolve_tier_for_group(
            len(ranks), spans_packages=len({r // fab.dies_per_package for r in ranks}) > 1,
            spans_nodes=len({r // fab.ranks_per_node for r in ranks}) > 1,
            spans_pods=len({r // pw for r in ranks}) > 1,
        )
        tk = "URMA" if _Protocol.URMA in tier.protocol else ("RoCE" if _Protocol.ROCE in tier.protocol.upper() else "HCCS")
    if tier is None:
        return Slot.of(_pp.HcclCommGroup(gid, ranks, tk))
    return Slot.of(_pp.HcclCommGroup(gid, ranks, tk, fabric_tier=tier.tier, link_semantics=tier.semantics,
        effective_rank_peak_gbps=tier.aggregate_physical_peak_gbps(len(ranks)),))


@dataclass(frozen=True, slots=True)
class _AffineAbsorber:
    op_id: str
    abi_symbol: str


def _affine_glue(node: Node, ins: Values, outs: Values, *, absorber: _AffineAbsorber | None = None) -> _af.LegalizationVerdict | None:
    pt = node.ports
    view = node.semantic_kind in AFFINE_VIEW_FAMILIES
    copy = node.semantic_kind == ValueOperation.TENSOR_COPY.value and pt.materialization_reason.text_or("") in _AFFINE_COPY_REASONS
    src_l = unslot(_t.first_slot(pt.source_layout, pt.output_layout if view and pt.alias_of.present else _ES))
    if not (view or copy or node.semantic_kind == ValueOperation.CAST.value) or len(ins) != 1 or len(outs) != 1:
        return None
    strided, (par,) = _t.node_layout(node).strip().lower() == _Layout.STRIDED, ins
    s_dt, d_dt = _t.dt_code(abi_dtype(par.dtype)), _t.dt_code(abi_dtype(outs[0].dtype))
    if src_l is None and view:
        return _af.MaterializeGlueOpWitness("Slice" if s_dt == d_dt else "Cast", s_dt, d_dt, "declared_strided_view") if strided else None
    p_lay = par.layout
    if src_l is None and s_dt == d_dt:
        return None
    bits = int(_t.BITS_PER_BYTE * dtype_bytes(s_dt))
    align = max(_t.BITS_PER_BYTE, bits)
    sh, off, strides = ((src_l.shape.value_or(_t.node_shape(node)), src_l.offset, src_l.strides) if src_l else (p_lay.shape, p_lay.offset, p_lay.strides))
    if not strides and sh:
        if strided:
            return _af.MaterializeGlueOpWitness("Slice", s_dt, d_dt, "declared_strided_view")
        strides = TensorLayout.contiguous(sh).strides
    cap_b, decl_b = prod(p_lay.storage_shape) * bits, par.storage_bytes
    alloc_b = min(cap_b, int(decl_b * _t.BITS_PER_BYTE)) if par.materialized else cap_b
    if par.materialized and p_lay.offset == 0 and p_lay.storage_shape and par.write_bytes == Slot.of(par.storage_bytes):
        start, end = 0, alloc_b
    else:
        p_off = p_lay.offset * bits
        deltas = tuple((e - 1) * s * bits for e, s in zip(p_lay.shape, p_lay.strides, strict=True)) if 0 not in p_lay.shape else ()
        start, end = p_off + sum(min(0, d) for d in deltas), p_off + sum(max(0, d) for d in deltas) + (bits if 0 not in p_lay.shape else 0)
    conv: Literal["Slice", "Cast"] = "Slice" if s_dt == d_dt else "Cast"
    owner = absorber.op_id if absorber and absorber.abi_symbol in (_gr.QKV_AFFINE_ABIS if conv == _pp.OperatorSymbol.SLICE.value else _gr.CAST_ABSORBING_ABIS) else ""
    return _af.legalize_affine_edge(
        _af.BitAffineLayout(par.value_id, alloc_b, align, off * bits, sh, tuple(s * bits for s in strides), bits, s_dt),
        _af.AuthorizedBitRegion(par.producer, str(par.output), par.state_version.value_or(0), start, end),
        _af.ConsumerPortContract(node.op_id, "src", d_dt, align, absorbed_by_fused_op_id=owner, absorbed_conversion=conv if owner else ""),
    )


def _affine_fusion_owners(nodes: tuple[Node, ...], edges: Mapping[str, Edges]) -> dict[str, _AffineAbsorber]:
    owners, used, valid = dict[str, _AffineAbsorber](), {d for data, _ in edges.values() for d in data}, _gr.QKV_AFFINE_ABIS | _gr.CAST_ABSORBING_ABIS
    for node in nodes:
        opnds = frozenset(edges[node.op_id][0])
        for b in (*node.execution.fusion.fusion_boundary.entries, *node.execution.fusion.transform_boundary.entries):
            if (nat := _b.domain_id_text(b.native)) in valid:
                for src in b.replaced_occurrences:
                    if src in edges and src != node.op_id and src not in used and edges[src][0] and opnds.issuperset(edges[src][0]):
                        owners[src] = _AffineAbsorber(node.op_id, nat)
    return owners


def _rank_affine_edges(
    nodes: tuple[Node, ...], by_id: _t.NodesById, values: dict[str, Values], edges: Mapping[str, Edges]
) -> tuple[frozenset[str], dict[str, _af.MaterializeGlueOpWitness], dict[str, tuple[_af.AbsorbedByFusedKernelWitness, ...]]]:
    aliases, glue = set[str](), dict[str, _af.MaterializeGlueOpWitness]()
    absorbed, owners = defaultdict[str, list[_af.AbsorbedByFusedKernelWitness]](list), _affine_fusion_owners(nodes, edges)
    for node in nodes:
        fam = node.semantic_kind
        if (
            fam not in AFFINE_VIEW_FAMILIES | {ValueOperation.CAST.value, ValueOperation.TENSOR_COPY.value}
            or (fam != ValueOperation.CAST.value and not node.ports.source_layout.present and _t.node_layout(node).strip().lower() != _Layout.STRIDED)
        ):
            continue
        absorber = None
        if node.op_id in owners:
            absorber = owners[node.op_id]
        match _affine_glue(node, resolve_inputs(node, edges[node.op_id][0], values, by_id), values[node.op_id], absorber=absorber):
            case _af.ExplicitCapabilityGap() as gap:
                raise _ME(f"affine_legalization:{node.op_id}:{gap.reason}")
            case _af.AbsorbedByFusedKernelWitness() as abs_w:
                aliases.add(node.op_id)
                absorbed[abs_w.fused_op_id].append(abs_w)
            case _af.AliasZeroCopyWitness() if fam in AFFINE_VIEW_FAMILIES and not node.ports.materialized.value_or(False):
                aliases.add(node.op_id)
            case _af.MaterializeGlueOpWitness() as mat_w:
                glue[node.op_id] = mat_w
                if fam in AFFINE_VIEW_FAMILIES:
                    old, = values[node.op_id]
                    values[node.op_id] = (_tval(
                        node.op_id, old.dtype, old.logical_shape, old.output, "affine_materialization",
                        role=old.role, layout_kind="ND",
                    ),)
    return frozenset(aliases), glue, {o: tuple(ws) for o, ws in absorbed.items()}


@dataclass(frozen=True, slots=True)
class RankInputs:
    values: _t.ValuesById
    edges: Mapping[str, Edges]
    executable_edges: Mapping[str, Edges]
    stream_ids: Mapping[str, int]
    overlaps: Mapping[str, _ll.StreamOverlapContract]
    replay_scope: str
    affine_glue: Mapping[str, _af.MaterializeGlueOpWitness]
    absorbed_conversions: Mapping[str, tuple[_af.AbsorbedByFusedKernelWitness, ...]]
    affine: _gr.AffineLogicalRankRewrite


def prepare_rank_inputs(replica: int, nodes: tuple[Node, ...]) -> RankInputs:
    by_id = {n.op_id: n for n in nodes}
    values = {n.op_id: produced_values_for(n, by_id) for n in nodes}
    for n in nodes:
        if _t.is_paired_mla_pool_anchor(n):
            primary, *other = values[n.op_id]
            values[n.op_id] = (replace(primary, alias_of=n.ports.alias_of.value.value), *other)
    s_ids = {s: i for i, s in enumerate(_t.dedupe_str(("main", *(n.stream or "main" for n in nodes))))}
    edges = {n.op_id: ordered_edges(n, by_id) for n in nodes}
    aliases, glue, absorbed = _rank_affine_edges(nodes, by_id, values, edges)
    affine = _gr.prepare_affine_ports_logical(nodes, replica, by_id, values, edges, resolve_inputs, aliases, glue)
    executable = _gr.executable_edges_logical(affine.nodes, edges, aliases, glue)
    overlaps = _stream_links(tuple(n for n in affine.nodes if n.op_id in executable), executable, s_ids, replica)
    scope = next((s for n in affine.nodes if (s := _t.node_capture(n).graph_replay_scope.text_or(""))), "none")
    return RankInputs(values, edges, executable, s_ids, overlaps, scope, glue, absorbed, affine)


def operand_box(name: str, shape: Shape, views: Sequence[_od.TensorGeometry]) -> tuple[tuple[tuple[int, int], ...], Shape]:
    for v in views:
        if v.port.value != name or not v.layout.present:
            continue
        lay = v.layout.value
        full = lay.storage_shape.value_or(())
        strides = tuple(prod(full[i + 1:]) for i in range(len(shape))) if full and len(full) == len(shape) and min(full) > 0 else ()
        if not strides or (lay.strides and lay.strides != strides) or not 0 <= lay.offset < prod(full):
            continue
        bounds = tuple((s, s + e) for s, e in zip((lay.offset // st % ext for st, ext in zip(strides, full, strict=True)), shape, strict=True))
        if all(end <= ext for (_, end), ext in zip(bounds, full, strict=True)):
            return bounds, full
    return (), ()


def node_output_address_runs(node: Node, name: str, shape: Shape, dt: str, payload_bytes: int) -> tuple[_oe.RegionAddressRun, ...]:
    box, full_sh = operand_box(name, shape, (*node.ports.tensor_outputs, *node.ports.source_views))
    return _sc.tensor_address_runs(bits_per_elem(dt), payload_bytes, box, full_sh)


def structural_aliases(replica: int, nodes: tuple[Node, ...], prepared: RankInputs, topology: Topology) -> Iterator[_pp.StructuralAliasWitness]:
    by_id = {n.op_id: n for n in prepared.affine.nodes}
    for node in nodes:
        if node.op_id in prepared.executable_edges or node.ports.materialized.value_or(False):
            continue
        if node.op_id in prepared.affine.inputs:
            ins = prepared.affine.inputs[node.op_id]
        else:
            ins = resolve_inputs(node, prepared.edges[node.op_id][0], prepared.values, by_id)
        owner = topology.ranks(replica, node.stage)[0]
        if slot_text(node.ports.alias_of) == _pp.ProducerKind.ANALYSIS_INPUT:
            bindings = node.ports.input_bindings.value_or(())
            if (len(node.logical_inputs) != 1 or len(bindings) != 1 or bindings[0].producer != node.ports.alias_of.value
                or bindings[0].port.value != node.logical_inputs[0].name
                or node.data_deps != (_pp.ProducerKind.ANALYSIS_INPUT,) or node.input_producers
                or not any(
                    edge.binding.consumer_role == _pp.BoundaryRole.ENTRY.value and edge.binding.source_kind == _pp.BoundaryRole.STEP_INPUT.value
                    and edge.binding.consumer_replica == replica and edge.binding.consumer_stage == node.stage
                    and edge.binding.composed_bit_map.domain_shape == node.logical_inputs[0].shape
                    and edge.binding.composed_bit_map.elem_bits == bits_per_elem(node.logical_inputs[0].dtype.value) for edge in node.source_bindings)
            ):
                raise _ME(f"invalid_structural_alias_boundary_input:{replica}:{node.op_id}")
            src = replica, node.stage, owner, bindings[0].producer.value
            name, boundary = bindings[0].port.value, Slot.of(node.logical_inputs[0])
        elif len(ins) == 1 and ins[0].producer in by_id:
            par = by_id[ins[0].producer]
            src = replica, par.stage, topology.ranks(replica, par.stage)[0], par.op_id
            name, boundary = str(ins[0].output), _ES
        else:
            continue
        for pt in tensor_ports(prepared.values[node.op_id]):
            yield _pp.StructuralAliasWitness(
                (replica, node.stage, owner, node.op_id), src, name, pt.port_name, pt.payload_bytes,
                node_output_address_runs(node, pt.port_name, pt.logical_shape, pt.dtype, pt.payload_bytes),
                _t.dt_code(pt.dtype), pt.logical_shape, boundary,
            )


def seal_affine_inputs(kernel: _pp.PhysicalKernelOp, rewrite: _gr.AffineLogicalRankRewrite) -> _pp.PhysicalKernelOp:
    op_id = kernel.occurrence_key[-1]
    if op_id in rewrite.transfers:
        tr = rewrite.transfers[op_id]
        return replace(
            kernel,
            inputs=(replace(kernel.inputs[0], affine_view=Slot.of(tr.source), affine_version=Slot.of(tr.source_version)),),
            outputs=(replace(kernel.outputs[0], affine_view=Slot.of(tr.destination), affine_version=Slot.of(tr.destination_version)),),
            output_address_runs=(_pp.OutputAddressRunBinding(_cs.PortName("output"), _pp.affine_output_runs(tr.destination)),),
        )
    if op_id not in rewrite.inputs:
        return kernel
    lays = list(kernel.inputs)
    for idx, pt in enumerate(kernel.input_ports):
        key = op_id, pt.port_name
        if key in rewrite.verdicts and isinstance(ver := rewrite.verdicts[key], _af.AliasZeroCopyWitness):
            lays[idx] = replace(lays[idx], affine_view=Slot.of(ver.layout), affine_version=Slot.of(ver.auth.version))
        elif pt.producer_op_id in rewrite.transfers:
            cp = rewrite.transfers[pt.producer_op_id]
            lays[idx] = replace(lays[idx], affine_view=Slot.of(cp.destination), affine_version=Slot.of(cp.destination_version))
    return replace(kernel, inputs=tuple(lays))


def affine_transfer_demands(replica: int, rewrite: _gr.AffineLogicalRankRewrite, topology: Topology) -> Iterator[_sc.SubgraphDemandEntry]:
    for node in rewrite.nodes:
        if node.op_id not in rewrite.transfers:
            continue
        tr = rewrite.transfers[node.op_id]
        tgt, owner = tr.destination, (replica, node.stage, topology.ranks(replica, node.stage)[0])
        casts = prod(tgt.shape) if tr.kind == _pp.TransferKind.CAST.value else 0
        work = (
            (_sc.SemanticWorkItem(
                f"{node.op_id}:cast", "vector_alu", tr.source.dtype, casts, ("aiv_simd", "aiv_simt"),
                replica=owner[0], pp_stage=owner[1], die=owner[2],
            ),) if casts else ()
        )
        yield _sc.SubgraphDemandEntry(
            *owner, node.op_id, f"{node.op_id}:affine:output", required_aiv_ops=casts, required_payload_bytes=tgt.payload_bytes,
            address_runs=_pp.affine_output_runs(tgt), semantic_work=work,
            precision_transitions=(_sc.PrecisionTransition(tr.source.dtype, tgt.dtype),) if casts else (),
            payload_dtype=tgt.dtype, payload_shape=Slot.of(tgt.shape), bound_output_port="output",
        )
