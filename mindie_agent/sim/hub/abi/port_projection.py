# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Declarative caller port-projection interpreter and unified symbol dispatcher.

[Role]
  Execute sealed JSON ``port_specs`` (role maps, arity overrides, activation
  normalizations, control-port synthesis, layout/motif rewrites) and dispatch
  domain projectors across norms, vector ops, attention/recurrent, and
  indexer/collective operators via a single flat dispatch table.
[Invariants]
  Pure value transformations returning updated ``AbiQueryKey`` instances; zero
  ``if symbol ==`` chains; strictly Layer 3 acyclic.
[Timeouts & Locks]
  In-memory dict lookup and dataclass transforms only; no I/O or locks.
[Side-Effect Policy]
  Strictly read-only; never mutates input queries or nodes.
"""

from collections.abc import Callable, Mapping
from dataclasses import replace
from math import prod
from types import MappingProxyType

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.schema.abi import AbiQueryKey, OperandPortSig
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format

from .query_attention import ATTENTION_PROJECTORS
from .query_indexer import INDEXER_COMM_PROJECTORS, normalize_indexer_operands
from .spec_loader import SPEC, PortRoleSpec
from .types import MXFP8_DTYPES, AbiCallContext, AbiDescriptor, dense_port, project_ports

ProjectorFn = Callable[[AbiCallContext, AbiDescriptor, AbiQueryKey], AbiQueryKey | None]
PreRoleHook = Callable[[AbiCallContext, AbiQueryKey, tuple[str, ...], tuple[str, ...]], tuple[AbiQueryKey, tuple[str, ...], tuple[str, ...]] | None]

_MX_BLOCK = 32
_RANK_2D = 2
_RANK_3D = 3


def _norm_query(call: AbiCallContext, symbol: str, query: AbiQueryKey) -> AbiQueryKey:
    input_roles = SPEC.norm_input_roles.get(symbol)
    if input_roles is None or not query.operands or not query.outputs:
        return query
    output, act = query.outputs[0], query.operands[0]
    shape = act.shape
    flat_padded = (
        symbol in {cann_symbols.AddRmsNormDynamicQuant, cann_symbols.AddRmsNormDynamicMxQuant}
        and len(shape) == 1 and len(query.operands) >= _RANK_2D and bool(output.shape)
        and (query.operands[1].shape == output.shape or (len(query.operands[1].shape) == 1 and query.operands[1].shape[0] == prod(output.shape, start=1)))
        and output.shape[-1] > 0 and shape[0] >= prod(output.shape, start=1) and shape[0] % output.shape[-1] == 0
    )
    native_rms = symbol in {"torch_npu.npu_rms_norm", "torch_npu.npu_add_rms_norm", "_C_ascend.add_rms_norm_bias"}
    add_rms = symbol == cann_symbols.AddRmsNorm
    if ((native_rms or add_rms) and output.shape) or flat_padded or (len(shape) == 1 and output.shape and prod(output.shape, start=1) == shape[0]):
        shape = output.shape
    width = call.source.reduction_width.value_or(call.op.logical_attrs.hidden_size.value_or(shape[-1] if shape else 0))
    unit_offset = add_rms and call.op.semantic_kind == "rmsnorm"
    if width <= 0 or not shape:
        return query
    if shape[-1] != width:
        if not (native_rms or unit_offset) or prod(shape, start=1) % width:
            return query
        shape = (prod(shape, start=1) // width, width)
        output = replace(output, shape=shape)
    operands, gamma_roles = query.operands, {"gamma", "weight"}
    count = len(input_roles)
    if unit_offset and sum(p.role not in gamma_roles for p in operands) == 1:
        act = replace(act, role="x1")
        operands = (act, replace(act, role="x2"), *operands[1:])
    if len(operands) == count and (call.abi.norm_has_weight.value_or(native_rms or add_rms) or unit_offset) and not any(p.role in gamma_roles for p in operands):
        attrs = call.op.logical_attrs
        fmt = attrs.norm_gamma_runtime_format.text_or("") or (attrs.norm_weight_dtype.value.value if attrs.norm_weight_dtype.present else "")
        gamma_dt = canonical_format(fmt.strip().lower()) if isinstance(fmt, str) and fmt.strip() else act.dtype
        operands = (*operands, OperandPortSig.create("gamma", gamma_dt, "ND", False, (width,), "dense", (), "none", ()))
    if len(operands) != count + 1 or operands[-1].shape != (width,) or any(p.role in {*input_roles, *gamma_roles} and p.role != r for p, r in zip(operands[:-1], input_roles, strict=True)):
        return query
    inputs = (
        *(replace(dense_port(p, r), shape=shape) if native_rms or add_rms or flat_padded or p.shape == act.shape else dense_port(p, r)
          for p, r in zip(operands[:-1], input_roles, strict=True)),
        dense_port(operands[-1], "gamma"),
    )
    outputs = query.outputs
    if symbol in SPEC.norm_stat_symbols and output.shape == shape and len(outputs) in {1, count}:
        y = replace(output, role="y")
        rstd = OperandPortSig.create("rstd", "fp32", "ND", False, (*shape[:-1], 1), "none", (), "none", ())
        outputs = (
            (y, rstd) if count == 1
            else (y, rstd, replace(outputs[1], role="x_out")) if len(outputs) == _RANK_2D and outputs[1].role != "rstd"
            else (y, outputs[1] if len(outputs) == _RANK_2D else rstd, replace(y, role="x_out", dtype=operands[0].dtype)) if native_rms or add_rms
            else outputs
        )
    return replace(query, operands=inputs, outputs=outputs)


def _norm_quant_query(call: AbiCallContext, abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey:
    symbol = abi.symbol
    if symbol == "torch_npu.npu_dynamic_quant" and len(query.operands) == 1 and len(query.outputs) == _RANK_2D:
        return project_ports(query, ("x",), ("y", "scale"))
    if not query.operands or not query.outputs:
        return query
    if tuple(p.role for p in query.outputs) in {("y", "scale"), ("y1", "y2", "x", "scale1", "scale2"), ("y", "x_out", "scale")}:
        return _norm_query(call, symbol, query) if symbol in SPEC.norm_input_roles else (
            replace(query, operands=(dense_port(query.operands[0], "x"),)) if len(query.operands) == 1 else query
        )
    payload, act = query.outputs[0], query.operands[0]
    if not payload.shape:
        return query
    payload = replace(payload, dtype="fp8_e4m3fn") if payload.dtype in MXFP8_DTYPES | {"fp8_e4m3", "fp8_e4m3fn", "float8_e4m3fn"} else payload
    sc = next((p for p in query.outputs if p.role in {"activation_scales", "scale"}), None)
    if symbol == cann_symbols.AddRmsNormDynamicMxQuant:
        sc = (OperandPortSig.create("scale", "fp8_e8m0", "ND", False, (*payload.shape[:-1], (payload.shape[-1] + _MX_BLOCK - 1) // _MX_BLOCK), "none", (), "none", ())
              if sc is None else replace(sc, dtype="fp8_e8m0") if sc.dtype in {"e8m0", "ue8m0"} else sc)
        outs: tuple[OperandPortSig, ...] = (replace(payload, role="y"), replace(act, role="x_out"), replace(sc, role="scale"))
    else:
        sc = sc or OperandPortSig.create("scale", "fp32", "ND", False, payload.shape[:-1], "none", (), "none", ())
        outs = ((replace(payload, role="y1"), replace(payload, role="y2"), replace(act, role="x"), replace(sc, role="scale1"), replace(sc, role="scale2"))
                if symbol == cann_symbols.AddRmsNormDynamicQuant else (replace(payload, role="y"), replace(sc, role="scale")))
    if symbol in SPEC.norm_input_roles:
        return _norm_query(call, symbol, replace(query, outputs=outs))
    ins = tuple(p for p in query.operands if p.role not in {"gamma", "weight"})
    return replace(query, operands=(dense_port(ins[0], "x"),), outputs=outs) if len(ins) == 1 else query


def _layernorm_query(call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey:
    if not query.operands or not query.operands[0].shape or not query.outputs:
        return query
    act, *params = query.operands
    width = call.source.reduction_width.value_or(query.outputs[0].shape[-1] if query.outputs[0].shape else 0)
    ins, param_dt = [dense_port(act, "x")], canonical_format(call.abi.norm_parameter_dtype.text_or(act.dtype).lower())
    for role, aliases, decl in (("gamma", {"gamma", "weight"}, call.abi.norm_has_weight), ("beta", {"beta", "bias"}, call.source.norm_has_bias)):
        hit = next((p for p in params if p.role in aliases), None)
        if hit is not None:
            params.remove(hit)
            ins.append(dense_port(hit, role))
        elif width > 0 and decl.value_or(False):
            ins.append(OperandPortSig.create(role, param_dt, "ND", False, (width,), "dense", (), "none", ()))
    return query if params and not (call.op.op_id.startswith("dit.") and len(ins) == 1 and len(params) == 1) else replace(
        query, operands=tuple(ins), outputs=(replace(query.outputs[0], role="y"), *query.outputs[1:]),
    )


def _mrope_query(call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey:
    if len(query.operands) != 1:
        return query
    qkv, ports = query.operands[0], {p.role: p for p in query.outputs}
    q, k, v = ports.get("query"), ports.get("key"), ports.get("value")
    width = call.op.logical_attrs.head_dim.value_or(call.source.reduction_width.value_or(0))
    rotary = call.abi.rotary_dim.value_or(width)
    if q is None or k is None or not qkv.shape or width <= 0 or rotary <= 0:
        return query
    if v is None:
        rem = qkv.shape[-1] - q.shape[-1] - k.shape[-1]
        if len(qkv.shape) < _RANK_2D or len(q.shape) != len(qkv.shape) or len(k.shape) != len(qkv.shape) or rem <= 0:
            return query
        v = replace(qkv, shape=(*qkv.shape[:-1], rem))
    wt = OperandPortSig.create("q_weight", qkv.dtype, "ND", False, (width,), "dense", (), "none", ())
    return replace(query, operands=(dense_port(qkv, "in_qkv"), wt, replace(wt, role="k_weight"), replace(wt, role="cos_sin", shape=(*qkv.shape[:-1], rotary))),
                   outputs=(replace(q, role="out_q"), replace(k, role="out_k"), replace(v, role="out_v")))


def _triton_rope_siso_query(call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey | None:
    if not query.operands or len(query.outputs) != 1:
        return None
    if len(query.operands) == _RANK_3D and query.operands[2].dtype == "int64":
        return project_ports(query, ("qk", "cos_sin", "-pos"), ("qk_out",))
    qk = dense_port(query.operands[0], "qk")
    rows, rope_dim = qk.shape[0] if qk.shape else 1, call.abi.rotary_dim.value_or(query.qk_rope_head_dim or (qk.shape[-1] if qk.shape else 1))
    cos_sin = dense_port(query.operands[1], "cos_sin") if len(query.operands) >= _RANK_2D else OperandPortSig.create("cos_sin", qk.dtype, "ND", False, (rows, rope_dim), "dense", (), "none", ())
    return replace(query, operands=(qk, cos_sin, OperandPortSig.create("pos", "int64", "ND", False, (rows,), "none", (), "none", ())), outputs=(replace(query.outputs[0], role="qk_out"),))


def _copy_query(call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey:
    if len(query.outputs) != 1 or len(query.operands) not in {1, _RANK_2D}:
        return query
    if tuple(p.role for p in query.operands) == ("self", "src"):
        dest, src = query.operands
    else:
        src, *dests = query.operands
        if dests and call.op.logical_attrs.materialization_reason.text_or("") != "caller_owned_output":
            return query
        dest = dests[0] if dests else query.outputs[0]
    return replace(query, operands=(dense_port(dest, "self"), dense_port(src, "src")), outputs=(replace(query.outputs[0], role="self"),))


def _gating_topk_query(_call: AbiCallContext, abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey | None:
    if abi.symbol == cann_symbols.MoeGatingTopKHash and len(query.operands) > _RANK_2D:
        return None
    if query.operands and len(query.outputs) in {1, _RANK_2D}:
        scores, *indices = query.outputs
        query = replace(query, outputs=(scores, indices[0] if indices else replace(scores, dtype="int32"), replace(scores, dtype="fp32", shape=query.operands[0].shape)))
    return project_ports(query, ("x", "bias") if len(query.operands) == _RANK_2D else ("x",), ("y", "expert_idx", "out"))


def _rms_norm_mx_query(_call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey | None:
    if len(query.operands) == len(query.outputs) == _RANK_2D and query.operands[1].role in {"gamma", "weight"} and query.outputs[1].role in {"activation_scales", "mxscale", "scale"}:
        (src, gamma), (payload, sc) = query.operands, query.outputs
        return replace(query, operands=(dense_port(src, "x"), dense_port(gamma, "gamma")),
                       outputs=(replace(payload, role="y"), replace(sc, role="mxscale"), OperandPortSig.create("rstd", "fp32", "ND", False, (0,), "none", (), "none", ())))
    return None


def _swiglu_group_quant_query(_call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey | None:
    if len(query.operands) == 1 and len(query.outputs) == _RANK_2D and query.outputs[1].role in {"activation_scales", "mxscale", "scale"}:
        src, (payload, sc) = query.operands[0], query.outputs
        return replace(query, graph_motif="swiglu_group_quant", operands=(dense_port(src, "x"),),
                       outputs=(replace(payload, role="y"), replace(sc, role="scale"), OperandPortSig.create("y_origin", src.dtype, "ND", False, (0,), "none", (), "none", ())))
    return None


def _route_normalize_query(_call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey:
    if len(query.operands) == _RANK_2D:
        return project_ports(query, ("x1", "x2"), ("y",))
    if len(query.operands) == len(query.outputs) == 1 and query.operands[0].shape:
        sc = replace(query.operands[0], role="x1", quant_mode="none")
        return replace(query, operands=(sc, replace(sc, role="x2", shape=(*sc.shape[:-1], 1))), outputs=(replace(query.outputs[0], role="y"),))
    return query


def _masked_fill_query(_call: AbiCallContext, _abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey | None:
    if len(query.operands) != _RANK_2D or len(query.outputs) != 1:
        return None
    first, second = query.operands
    out = query.outputs[0]
    if first.shape[:-1] == second.shape[:-1] and out.shape == second.shape and first.shape != out.shape and first.dtype != "bool":
        return replace(query, operands=(dense_port(second, "self"), replace(dense_port(first, "mask"), dtype="bool", shape=second.shape)), outputs=(replace(out, role="self"),))
    return project_ports(query, ("self", "mask"), ("self",))


def _pre_mul(_call: AbiCallContext, query: AbiQueryKey, ins: tuple[str, ...], outs: tuple[str, ...]) -> tuple[AbiQueryKey, tuple[str, ...], tuple[str, ...]]:
    if len(query.operands) == len(query.outputs) == 1:
        val, out = query.operands[0], query.outputs[0]
        match2d = len(out.shape) == _RANK_2D and val.dtype == out.dtype and val.layout == out.layout == "ND" and prod(val.shape) == prod(out.shape)
        x1 = replace(val, shape=out.shape) if match2d else val
        query = replace(query, operands=(x1, OperandPortSig.create("x2", val.dtype, "ND", False, (1,), "dense", (), "none", ())))
    return query, ins, outs


def _pre_matmul(call: AbiCallContext, query: AbiQueryKey, ins: tuple[str, ...], outs: tuple[str, ...]) -> tuple[AbiQueryKey, tuple[str, ...], tuple[str, ...]]:
    if len(query.operands) == _RANK_2D:
        x, wt = query.operands
        query = replace(query, operands=(x, replace(wt, layout="FRACTAL_NZ"))) if str(wt.layout) == "NZ" else query
        active, phys = call.abi.graph_active_query_rows.value_or(0), call.source.graph_physical_query_rows.value_or(0)
        if call.abi.graph_captured.value_or(False) and len(query.outputs) == 1 and 0 < active < phys and len(x.shape) == len(query.outputs[0].shape) == _RANK_2D and x.shape[0] == phys and query.outputs[0].shape[0] == active:
            query = replace(query, outputs=(replace(query.outputs[0], shape=(phys, query.outputs[0].shape[1])),))
    return query, ins, outs


def _pre_topk(_call: AbiCallContext, query: AbiQueryKey, ins: tuple[str, ...], outs: tuple[str, ...]) -> tuple[AbiQueryKey, tuple[str, ...], tuple[str, ...]]:
    if len(query.operands) == len(query.outputs) == 1:
        out, in_dt = query.outputs[0], query.operands[0].dtype
        if out.dtype in {"int64", in_dt} or (out.dtype == "int32" and in_dt != out.dtype):
            query = replace(query, outputs=(out if out.dtype == in_dt else replace(out, dtype=in_dt), replace(out, dtype="int64")))
    return query, ins, outs


def _pre_moe_routing(_call: AbiCallContext, query: AbiQueryKey, ins: tuple[str, ...], outs: tuple[str, ...]) -> tuple[AbiQueryKey, tuple[str, ...], tuple[str, ...]] | None:
    # Keep both dynamic and prequantized routes in the declared CANN order.
    # A scale and expert counts are separate planes when both are requested.
    aliases = {"output": "expanded_x", "inverse_indices": "expanded_row_idx", "activation_scales": "expanded_scale"}
    ports = {p.role: p for p in query.outputs}
    for name, slot in aliases.items():
        if name in ports:
            ports[slot] = ports.pop(name)
    if ports.keys() == {"expanded_x", "expanded_scale", "expanded_row_idx"}:
        ordered = (ports["expanded_x"], ports["expanded_scale"], ports["expanded_row_idx"])
        return replace(query, outputs=ordered), ins, ("output", "activation_scales", "inverse_indices")
    if len(ports) == len(query.outputs) and ports.keys() == set(outs):
        return replace(query, outputs=tuple(ports[r] for r in outs)), ins, outs
    return query, ins, outs


def _pre_qli_v2(_call: AbiCallContext, query: AbiQueryKey, ins: tuple[str, ...], outs: tuple[str, ...]) -> tuple[AbiQueryKey, tuple[str, ...], tuple[str, ...]]:
    if len(query.operands) == len(ins):
        ins = ("q", "k", "w", "-q_descale", "-k_descale") if query.operands[0].scale_dtype == "fp8_e8m0" else ins
        if len(query.outputs) == 1:
            out = query.outputs[0]
            if out.dtype == "bf16":
                query = replace(query, outputs=(replace(out, dtype="int32", shape=out.shape[:-1]), out))
            elif out.dtype == "int32" and query.operands[0].dtype != "int8":
                query = replace(query, outputs=(out, replace(out, dtype="bf16")))
            elif out.dtype == "int32":
                outs = ("sparse_indices",)
    return query, ins, outs


_PRE_ROLE_HOOKS: Mapping[str, PreRoleHook] = MappingProxyType({
    cann_symbols.Add: lambda c, q, ins, outs: (
        replace(q, operands=(*q.operands, OperandPortSig.create("x2", "fp32", "ND", False, (exp,), "dense", (), "none", ())))
        if len(q.operands) == 1 and (exp := c.abi.correction_bias_elements.value_or(0)) > 0 and q.operands[0].shape[-1:] == (exp,) else q,
        ins, outs,
    ),
    cann_symbols.Mul: _pre_mul,
    cann_symbols.Matmul: _pre_matmul,
    cann_symbols.MatmulWeightNz: _pre_matmul,
    cann_symbols.Mm: _pre_matmul,
    cann_symbols.Topk: _pre_topk,
    cann_symbols.MoeInitRoutingV3: _pre_moe_routing,
    "_prepare_local_sort_inputs": lambda _c, q, ins, outs: (
        replace(
            q,
            operands=(q.operands[1], q.operands[0]) if len(q.operands) == _RANK_2D and q.operands[0].dtype in {"bf16", "fp32"} and q.operands[1].dtype == "int32" else q.operands,
            outputs=(q.outputs[0], q.outputs[0]) if len(q.operands) == _RANK_2D and len(q.outputs) == 1 and q.outputs[0].dtype == "fp32" else q.outputs,
        ), ins, outs,
    ),
    cann_symbols.QuantLightningIndexerV2: _pre_qli_v2,
})

_LOCAL_PROJECTORS: Mapping[str, ProjectorFn] = MappingProxyType({
    "_triton_rope_siso": _triton_rope_siso_query,
    cann_symbols.RmsNormDynamicMxQuant: _rms_norm_mx_query,
    "_C_ascend.npu_swiglu_group_quant": _swiglu_group_quant_query,
    cann_symbols.Div: _route_normalize_query,
    cann_symbols.InplaceMaskedFillScalar: _masked_fill_query,
    cann_symbols.ConstantPadNd: lambda _c, _a, q: project_ports(q, ("-x" if q.operands[0].dtype == "bool" else "x",), ("y",)) if len(q.operands) == len(q.outputs) == 1 else None,
    cann_symbols.MoeGatingTopK: _gating_topk_query,
    cann_symbols.MoeGatingTopKHash: _gating_topk_query,
    "split_qkv_rmsnorm_mrope_kernel": _mrope_query,
    "split_qkv_rmsnorm_rope_kernel": _mrope_query,
    "split_qkv_rmsnorm_rope_simt_kernel": _mrope_query,
    cann_symbols.AddRmsNormDynamicQuant: _norm_quant_query,
    cann_symbols.AddRmsNormDynamicMxQuant: _norm_quant_query,
    cann_symbols.DynamicBlockQuantV2: _norm_quant_query,
    "torch_npu.npu_dynamic_quant": _norm_quant_query,
    cann_symbols.InplaceCopy: _copy_query,
    cann_symbols.LayerNorm: _layernorm_query,
    cann_symbols.Cat: lambda _c, _a, q: replace(
        q, operands=tuple(dense_port(p, r) for p, r in zip(q.operands, roles, strict=True)),
        outputs=(replace(q.outputs[0], role="out" if q.outputs[0].dtype == "int8" else "y"),),
    ) if len(q.outputs) == 1 and (roles := {_RANK_2D: ("x", "z"), _RANK_3D: ("q", "k", "v")}.get(len(q.operands))) is not None else None,
})

_ALL_PROJECTORS: Mapping[str, ProjectorFn] = MappingProxyType({
    **_LOCAL_PROJECTORS, **INDEXER_COMM_PROJECTORS, **ATTENTION_PROJECTORS,
})
_SHAPE_REFS: Mapping[str, Callable[[AbiQueryKey], tuple[int, ...]]] = MappingProxyType({
    "empty": lambda _q: (),
    "out1": lambda q: q.outputs[1].shape,
    "out0_prefix2": lambda q: q.outputs[0].shape[:2],
})


def _apply_port_spec(call: AbiCallContext, spec: PortRoleSpec, query: AbiQueryKey) -> AbiQueryKey:
    if spec.if_semantic_kind and call.op.semantic_kind != spec.if_semantic_kind:
        return query
    if spec.self_from_out0:
        return replace(query, operands=(d := dense_port(query.outputs[0], "self"),), outputs=(d,)) if len(query.outputs) == 1 else query
    if (spec.if_arity is not None and (len(query.operands), len(query.outputs)) != spec.if_arity) or (
        spec.if_in0_layout and (not query.operands or query.operands[0].layout not in spec.if_in0_layout)
    ):
        return query
    if spec.force_nd:
        query = replace(query, operands=tuple(replace(p, layout="ND") for p in query.operands), outputs=tuple(replace(p, layout="ND") for p in query.outputs))
    if spec.motif:
        query = replace(query, graph_motif=spec.motif)
    if spec.act_map and query.activation_kind in spec.act_map:
        query = replace(query, activation_kind=spec.act_map[query.activation_kind])
    if spec.quant_none_roles:
        query = replace(query, operands=tuple(replace(p, quant_mode="none") if p.role in spec.quant_none_roles else p for p in query.operands))
    if spec.dup_out0_if_1 and len(query.outputs) == 1:
        query = replace(query, outputs=(query.outputs[0], query.outputs[0]))
    if spec.append_out_if_1 and len(query.outputs) == 1 and query.outputs[0].dtype == spec.append_out_if_1[0]:
        query = replace(query, outputs=(query.outputs[0], replace(query.outputs[0], dtype=spec.append_out_if_1[1])))
    if spec.append_in_ctrls:
        query = replace(query, operands=(*query.operands, *(
            OperandPortSig.create(c.role, c.dtype, "ND", False, _SHAPE_REFS[c.shape](query), c.quant, (), "none", ())
            for c in spec.append_in_ctrls
        )))
    if not spec.inputs and not spec.outputs:
        return query
    ins = ar_in if (ar_in := spec.arity_in.get(len(query.operands))) is not None else spec.inputs
    outs = spec.outputs
    if (out_ov := spec.arity_out.get(len(query.outputs))) is not None:
        ins, outs = out_ov[0] if out_ov[0] is not None else ins, out_ov[1]
    if (hook := _PRE_ROLE_HOOKS.get(spec.symbol)) is not None:
        if (res := hook(call, query, ins, outs)) is None:
            return query
        query, ins, outs = res
    return project_ports(query, ins, outs)


def project_caller_query(call: AbiCallContext, abi: AbiDescriptor, query: AbiQueryKey) -> AbiQueryKey:
    """Project caller-specific tensor ports onto a resolved ABI query via table dispatch."""
    if call.swiglu_boundary.text_or() == "grouped_epilogue":
        return query
    symbol = abi.symbol
    if (proj := _ALL_PROJECTORS.get(symbol)) is not None and (projected := proj(call, abi, query)) is not None:
        return projected
    query = normalize_indexer_operands(call, symbol, query)
    return _apply_port_spec(call, port_spec, query) if (port_spec := SPEC.port_roles.get(symbol)) is not None else _norm_query(call, symbol, query)
