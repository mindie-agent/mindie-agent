# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Export declared fusion groups without adding execution nodes.

[Role] Resolve subgraph membership after ordinary lowering and call expansion.
[Invariants] The final DAG defines inputs and externally visible outputs.
  Quantization nodes remain inside or outside according to actual dependencies.
  A group carries one candidate contract, not a second copy of member work.
[Timeouts & Locks] Linear in exported nodes plus finite group slices; no I/O.
[Side-Effect Policy] Pure dictionaries; no profiler or device imports.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, TypedDict, TypeGuard

from mindie_agent.contracts.abi_registry import resolve_captured_signature
from mindie_agent.contracts.abi_signatures import DEFAULT_ABI_REGISTRY, AbiSignatureRegistry
from mindie_agent.contracts.fusion import (
    MLA_PROLOG_V3_KIND,
    MLA_PROLOG_V4_CANONICAL_KIND,
    MLA_PROLOG_V4_KINDS,
)
from mindie_agent.sim.backends.abi_registry import registered_soc_archs
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.total_values import JsonNull, Slot
from mindie_agent.sim.schema.abi import (
    CANN_PACKAGE_ABI_BACKENDS,
    OPERAND_LAYOUTS,
    RANK_PLACEMENTS,
    AbiQueryKey,
    OperandPortSig,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.structure_native import grouped_situ_contract, mxfp4_reference_coverage

if TYPE_CHECKING:
    from typing import TypeAlias

    from mindie_agent.sim.schema.abi import (
        AbiCatalogSnapshot,
        ModelScope,
        OperandLayout,
        ProbedAbiEntry,
        RankPlacement,
        SocArch,
    )
    from mindie_agent.sim.schema.structure_native import WireValue

    _Wire: TypeAlias = (
        None | JsonNull | bool | int | float | str | Sequence["_Wire"] | Mapping[str, "_Wire"]
    )
    _Fields: TypeAlias = Mapping[str, _Wire]
    _GroupKey: TypeAlias = tuple[int, str]


class _AbiContract(TypedDict):
    role: str
    in_dt: str
    wt_dt: str
    out_dt: str
    state_dt: str
    in_layout: _Wire
    wt_layout: _Wire
    out_layout: _Wire
    in_qmode: str
    in_grp: tuple[int, ...]
    in_sc: str
    wt_qmode: str
    wt_grp: tuple[int, ...]
    wt_sc: str
    out_scale: str
    act_kind: str
    has_bias: bool
    rows: int
    in_w: int
    out_w: int
    experts: int
    top_k: int
    world_size: int
    rank_placement: str
    model_scope: ModelScope
    enabled_passes: frozenset[str]
    sku_id: str
    stack_or_cann_version: str


def _is_dict(value: _Wire) -> TypeGuard[dict[str, _Wire]]:
    return isinstance(value, dict)


def _fields(value: _Wire) -> _Fields:
    if isinstance(value, Mapping):
        return value
    raise AttributeError(f"{type(value).__name__!r} object has no attribute 'get'")


def _items(value: _Wire) -> Iterable[_Wire]:
    if isinstance(value, Iterable):
        return value
    raise TypeError(f"{type(value).__name__!r} object is not iterable")


def _sequence(value: _Wire) -> Sequence[_Wire]:
    if isinstance(value, Sequence):
        return value
    raise TypeError(f"expected a structure sequence, got {type(value).__name__}")


def _number(value: _Wire) -> int | float:
    if isinstance(value, (int, float)):
        return value
    raise TypeError(f"expected a structure number, got {type(value).__name__}")


def _int_value(value: _Wire) -> int:
    if isinstance(value, (str, int, float)):
        return int(value)
    raise TypeError(f"int() argument must be a string or a real number, not {type(value).__name__!r}")


def _layout(value: str) -> OperandLayout:
    if _is_operand_layout(value):
        return value
    raise ModelingError(f"operand_port_layout_invalid:{value!r}")


def _is_operand_layout(value: str) -> TypeGuard[OperandLayout]:
    return value in OPERAND_LAYOUTS


def _rank_placement(value: str) -> RankPlacement:
    for placement in RANK_PLACEMENTS:
        if value == placement:
            return placement
    raise ModelingError(f"abi_query_invalid_rank_placement:{value!r}")


def _native_wire(value: _Wire) -> WireValue:
    if value is None:
        return JsonNull.NULL
    if isinstance(value, (JsonNull, bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {key: _native_wire(item) for key, item in value.items()}
    return tuple(_native_wire(item) for item in value)


VALID_FUSION_STATUSES = frozenset({
    "fused_existing",
    "fused_framework_enable",
    "fused_new_kernel_required",
    "unfused_decomposed",
})
_CANN_SIGNATURES = AbiSignatureRegistry(
    entry for entry in DEFAULT_ABI_REGISTRY.all_templates() if entry.ecosystem in CANN_PACKAGE_ABI_BACKENDS
)


def _cann_abi_id(operator_type: str) -> str:
    signature = resolve_captured_signature(_CANN_SIGNATURES, op_type=operator_type, name=None)
    if signature is None:
        raise ModelingError(f"missing_subgraph_abi_signature:{operator_type}")
    return signature.abi_id


_PROLOG_V3_ABI = _cann_abi_id("MlaPrologV3WeightNz")
_PROLOG_V4_ABI = _cann_abi_id("MlaPrologV4WeightNz")
_NATIVE_KIND_ALIASES: Mapping[str, str] = MappingProxyType({
    MLA_PROLOG_V3_KIND: _PROLOG_V3_ABI,
    "MlaPrologV3WeightNz": _PROLOG_V3_ABI,
    **dict.fromkeys(MLA_PROLOG_V4_KINDS, _PROLOG_V4_ABI),
    "GroupedMatmulSwigluQuant": _cann_abi_id("GroupedMatmulSwigluQuant"),
    "GroupedMatmulSwigluQuantV2": _cann_abi_id("GroupedMatmulSwigluQuantV2"),
    "DequantSituQuant": _cann_abi_id("DequantSituQuant"),
    "HcPre": "hc_pre_sinkhorn",
    "LightningIndexer": _cann_abi_id("LightningIndexer"),
    "MoeGatingTopK": _cann_abi_id("MoeGatingTopK"),
    "MoeGatingTopKSoftmaxV2": _cann_abi_id("MoeGatingTopKSoftmaxV2"),
})
_LOWRANK_HC_TRITON_ABIS: tuple[str, ...] = (
    "_hc_combine_norm_kernel",
    "_hc_gate_mix_kernel",
)
_ROLE_DEFAULT_ABIS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "mla_prolog": (_PROLOG_V3_ABI, _PROLOG_V4_ABI),
    "grouped_gate_up_activation_quant": (
        _NATIVE_KIND_ALIASES["GroupedMatmulSwigluQuantV2"],
        _NATIVE_KIND_ALIASES["GroupedMatmulSwigluQuant"],
    ),
    "grouped_gate_up_situ_quant": ("GroupedMatmulSituQuant",),
    "situ_quant": ("SituMxQuant",),
    "lightning_indexer": (_NATIVE_KIND_ALIASES["LightningIndexer"],),
    "quant_lightning_indexer": (
        "VllmAscendQuantLightningIndexerV2",
        _cann_abi_id("QuantLightningIndexerV2"),
    ),
    "hc_pre": ("hc_pre_sinkhorn",),
    "hc_post": ("HcPost",),
    "router_selection": (_NATIVE_KIND_ALIASES["MoeGatingTopK"], _NATIVE_KIND_ALIASES["MoeGatingTopKSoftmaxV2"]),
    "kda_recurrent": ("RecurrentKda", "ChunkKdaFwd"),
    "gdn_chunk": (_cann_abi_id("ChunkGatedDeltaRule"),),
    "gdn_recurrent": (_cann_abi_id("RecurrentGatedDeltaRule"),),
    "attn_res_prefix_point": ("AttnResFwd",),
})
_MULTI_OP_FUSION_ROLES = frozenset({
    "grouped_gate_up_activation_quant",
    "grouped_gate_up_situ_quant",
    "situ_quant",
    "hc_pre",
    "hc_post",
})


def _subgraph_arch(declaration: _Fields, ordered_nodes: Sequence[_Fields], explicit_arch: str | None) -> str | None:
    candidates: list[_Wire] = [explicit_arch, declaration.get("arch_family")]
    impl = declaration.get("implementation") or {}
    if _is_dict(impl):
        candidates.append(impl.get("arch_family"))
    for node in ordered_nodes:
        operator_fields = _fields(node.get("operator") or {}).get("metadata") or {}
        if _is_dict(operator_fields):
            candidates.append(operator_fields.get("arch_family"))
    for item in candidates:
        raw = str(item or "").strip()
        if raw:
            upper = raw.upper()
            return upper if upper in registered_soc_archs() else raw
    return None


def _candidate_abi_symbols(declaration: _Fields, ordered_nodes: Sequence[_Fields]) -> tuple[str, ...]:
    role = str(declaration.get("role") or "")
    impl = declaration.get("implementation") or {}
    view = declaration.get("tensor_view") or {}
    if role in {"hc_pre", "hc_post"} and "hc_lowrank" in _items(view):
        return _LOWRANK_HC_TRITON_ABIS
    raw: list[str] = []
    if _is_dict(impl):
        if impl.get("native_kind"):
            raw.append(str(impl["native_kind"]))
        for item in _items(impl.get("native_kinds") or ()):
            if item:
                raw.append(str(item))
    if len(ordered_nodes) == 1:
        operator_fields = _fields(ordered_nodes[0].get("operator") or {}).get("metadata") or {}
        if _is_dict(operator_fields):
            if operator_fields.get("native_kind"):
                raw.append(str(operator_fields["native_kind"]))
            native_call = operator_fields.get("native_call") or {}
            api = native_call.get("api") if _is_dict(native_call) else None
            if _is_dict(api):
                for key in ("aclnn_symbol", "entry"):
                    if api.get(key):
                        raw.append(str(api[key]))
    if not raw and role in _ROLE_DEFAULT_ABIS:
        raw.extend(_ROLE_DEFAULT_ABIS[role])
    mapped = [_NATIVE_KIND_ALIASES.get(symbol, symbol) for symbol in raw if symbol]
    return tuple({symbol: None for symbol in mapped})


_SUBGRAPH_DTYPE_ALIASES: Mapping[str, str] = MappingProxyType({
    "e4m3fn": "fp8_e4m3fn",
    "fp8": "fp8_e4m3fn",
    "fp8_e4m3": "fp8_e4m3fn",
    "fp8_e4m3fn": "fp8_e4m3fn",
    "float8_e4m3fn": "fp8_e4m3fn",
    "mxfp8": "fp8_e4m3fn",
    "e8m0": "fp8_e8m0",
    "bfloat16": "bf16",
    "float16": "fp16",
    "float32": "fp32",
    "float": "fp32",
    "fp4": "fp4_e2m1",
    "mxfp4": "fp4_e2m1",
    "fp4_e2m1": "fp4_e2m1",
    "hifp8": "hifloat8",
    "hif8": "hifloat8",
})
_SUBGRAPH_DENSE_DTYPES = frozenset({"bf16", "fp16", "fp32"})
_SUBGRAPH_INPUT_ACT_ROLES = frozenset({
    "x", "token_x", "query", "q", "k", "v", "key", "value", "beta",
    "hidden_states", "residual", "prefix_sum", "block_residual",
})
_SUBGRAPH_WEIGHT_ROLES = frozenset({
    "w", "weight", "weight_dq", "weight_uq_qr", "weight_uk", "weight_dkv_kr",
    "proj_weight",
})
_SUBGRAPH_PRIMARY_OUT_ROLES = frozenset({
    "y", "out", "attn_out", "hidden_states",
})
_SUBGRAPH_SCALE_OUT_ROLES = frozenset({"y_scale", "scale"})
_SUBGRAPH_STATE_ROLES = frozenset({"initial_state", "state", "final_state"})
_SUBGRAPH_ROLE_ACTIVATION: Mapping[str, str] = MappingProxyType({
    "grouped_gate_up_activation_quant": "swiglu",
    "grouped_gate_up_situ_quant": "situ",
    "situ_quant": "situ",
})
_UNCOMPRESSED_RATIO = 0
_SUBGRAPH_MX_GROUP = 32
_SUBGRAPH_DEFAULT_ROWS = 16
_SUBGRAPH_DEFAULT_DIM = 128


def _norm_subgraph_dtype(raw: _Wire) -> str:
    low = str(raw or "").strip().lower()
    return _SUBGRAPH_DTYPE_ALIASES.get(low, low)


def _first_present(*values: _Wire) -> _Wire:
    for val in values:
        if val is not None and val != "":
            return val
    return None


def _derive_port_quant(dtype: str, *, is_weight: bool, group_size: int,
                       scale_dtype: str, explicit_qmode: str | None) -> tuple[str, tuple[int, ...], str]:
    if explicit_qmode:
        grp = (group_size,) if group_size > 0 else ()
        return explicit_qmode, grp, scale_dtype or "none"
    if dtype in _SUBGRAPH_DENSE_DTYPES:
        return "dense", (), "none"
    if dtype == "fp4_e2m1" or (
        dtype == "fp8_e4m3fn"
        and (group_size == _SUBGRAPH_MX_GROUP or scale_dtype in {"fp8_e8m0", "e8m0", "uint8"})
    ):
        return ("mx_fp4" if dtype == "fp4_e2m1" else "mx_fp8"), (group_size or _SUBGRAPH_MX_GROUP,), scale_dtype or "fp8_e8m0"
    if dtype in {"int4", "int8", "fp8_e4m3fn"}:
        if not scale_dtype or scale_dtype == "none":
            operand = "weight" if is_weight else "activation"
            raise ModelingError(f"subgraph_scale_dtype_required:{operand}:{dtype}")
        if dtype == "int4":
            return "w4a8_int", (), scale_dtype
        granularity = "per_channel" if is_weight else "per_token"
        return f"{granularity}_{'int8' if dtype == 'int8' else 'fp8'}", (), scale_dtype
    return "dense", (), scale_dtype or "none"


def _pick(sources: Sequence[_Fields], *keys: str) -> _Wire:
    for src in sources:
        for key in keys:
            if (val := src.get(key)) is not None and val != "":
                return val
    return None


def _wire_node_shape(op_fields: _Fields) -> Sequence[_Wire]:
    for key in ("shape", "local_shape"):
        if (raw := op_fields.get(key)):
            return _sequence(raw)
    outs = op_fields.get("logical_outputs")
    return _sequence(outs[0]["shape"]) if isinstance(outs, Sequence) and outs and _is_dict(outs[0]) and outs[0].get("shape") else ()


def _extract_subgraph_contract(declaration: _Fields, ordered_nodes: Sequence[_Fields]) -> _AbiContract:
    view, impl, role = _fields(declaration.get("tensor_view") or {}), _fields(declaration.get("implementation") or {}), str(declaration.get("role") or "")
    node_ops = [_fields(node.get("operator") or {}) for node in ordered_nodes]
    node_metas = [_fields(op.get("metadata") or {}) for op in node_ops]
    first_meta, last_meta = (node_metas[0], node_metas[-1]) if node_metas else ({}, {})
    decl_sources = (view, declaration, impl)
    in_raw = _first_present(
        _pick(decl_sources, "input_dtype", "activation_dtype", "dtype"),
        _pick((first_meta,), "activation_format", "input_dtype", "input_format", "dtype"),
        node_ops[0].get("dtype") if node_ops else None,
    )
    wt_raw = _first_present(
        _pick(decl_sources, "weight_dtype"),
        *(m.get("weight_format") for m in node_metas), *(m.get("weight_dtype") for m in node_metas),
    )
    out_raw = _first_present(
        _pick(decl_sources, "output_dtype"), view.get("dtype") if role == "router_selection" else None,
        _pick((last_meta,), "output_format", "output_dtype"), node_ops[-1].get("dtype") if node_ops else None, in_raw,
    )
    in_dt, wt_dt, out_dt = _norm_subgraph_dtype(in_raw), _norm_subgraph_dtype(wt_raw if wt_raw is not None else in_raw), _norm_subgraph_dtype(out_raw)
    state_dt = _norm_subgraph_dtype(_pick((view, first_meta), "state_dtype"))
    group_raw = _first_present(
        _pick((view,), "input_scale_group_size", "group_size", "activation_group_size"),
        _pick((declaration, impl), "group_size"), _pick((first_meta,), "activation_group_size", "group_size"),
    )
    group_size = _int_value(group_raw) if group_raw is not None else 0
    in_scale = _norm_subgraph_dtype(_first_present(
        _pick((view,), "input_scale_dtype", "scale_dtype", "activation_scale_format"),
        _pick((declaration, impl), "scale_dtype"), _pick((first_meta,), "activation_scale_format", "scale_dtype"),
    ))
    out_scale = _norm_subgraph_dtype(_first_present(
        _pick((view, declaration), "output_scale_dtype"), _pick((last_meta,), "output_scale_dtype", "activation_scale_format"),
    ))
    qmode_raw = _pick((*decl_sources, first_meta), "quant_mode")
    in_qmode, in_grp, in_sc = _derive_port_quant(
        in_dt, is_weight=False, group_size=group_size, scale_dtype=in_scale, explicit_qmode=str(qmode_raw) if qmode_raw else None,
    )
    wt_group = _int_value(_first_present(
        view.get("weight_scale_group_size"), *(m.get("weight_group_size") for m in node_metas),
        *(m.get("weight_scale_group_size") for m in node_metas), group_size,
    ))
    wt_scale = _norm_subgraph_dtype(_first_present(
        view.get("weight_scale_dtype"), *(m.get("weight_scale_format") for m in node_metas),
        *(m.get("weight_scale_dtype") for m in node_metas), in_scale,
    ))
    wt_qmode, wt_grp, wt_sc = _derive_port_quant(
        wt_dt, is_weight=True, group_size=wt_group, scale_dtype=wt_scale, explicit_qmode=None,
    )
    act_raw = _first_present(
        _pick(decl_sources, "activation", "activation_kind"),
        _pick((first_meta,), "activation", "ffn_activation"), _SUBGRAPH_ROLE_ACTIVATION.get(role),
    )
    if _is_dict(act_raw):
        act_raw = act_raw.get("activation_kind") or act_raw.get("kind")
    act_kind = str(act_raw or "none").strip().lower()
    has_bias = bool(any(src.get("has_bias") for src in (*decl_sources, *node_metas)))
    shape0 = _wire_node_shape(node_ops[0]) if node_ops else ()
    rows_raw = _first_present(view.get("tokens"), shape0[0] if len(shape0) >= 2 else None)
    in_w_raw = _first_present(_pick((view,), "input_width", "hidden", "experts", "width"), shape0[-1] if len(shape0) >= 2 else None)
    out_w_raw = _first_present(_pick((view,), "intermediate_width", "output_width", "topk", "top_k"), in_w_raw)
    rows = _int_value(rows_raw) if rows_raw is not None else _SUBGRAPH_DEFAULT_ROWS
    in_w = _int_value(in_w_raw) if in_w_raw is not None else _SUBGRAPH_DEFAULT_DIM
    out_w = _int_value(out_w_raw) if out_w_raw is not None else in_w
    experts = max(1, _int_value(_first_present(_pick((view, first_meta), "experts", "local_experts"), 1)))
    top_k = max(0, _int_value(_first_present(_pick((view, first_meta), "topk", "top_k"), 0)))
    world_size = max(1, _int_value(_first_present(_pick((view, declaration, first_meta), "world_size"), 1)))
    is_draft = declaration.get("model_scope") == "draft" or any(_is_draft_node(n) for n in ordered_nodes)
    declared_passes = frozenset(_items(declaration.get("enabled_stack_passes") or ()))
    return {
        "role": role, "in_dt": in_dt, "wt_dt": wt_dt, "out_dt": out_dt, "state_dt": state_dt,
        "in_layout": _first_present(view.get("input_layout"), _pick(decl_sources, "layout")),
        "wt_layout": _pick(decl_sources, "weight_layout"),
        "out_layout": _pick((view, declaration), "output_layout"),
        "in_qmode": in_qmode, "in_grp": in_grp, "in_sc": in_sc, "wt_qmode": wt_qmode, "wt_grp": wt_grp, "wt_sc": wt_sc,
        "out_scale": out_scale, "act_kind": act_kind, "has_bias": has_bias,
        "rows": rows, "in_w": in_w, "out_w": out_w, "experts": experts, "top_k": top_k, "world_size": world_size,
        "rank_placement": str(_first_present(_pick((view, declaration), "rank_placement"), "local")),
        "model_scope": "draft" if is_draft else "target",
        "enabled_passes": frozenset(str(item) for item in declared_passes),
        "sku_id": str(_first_present(_pick((declaration, view, first_meta), "sku_id"), "") or "").strip(),
        "stack_or_cann_version": str(_first_present(_pick((declaration, view, first_meta), "stack_or_cann_version"), "") or "").strip(),
    }


def _parse_port_template(token: str) -> tuple[str, str, str, str, tuple[int, ...], str]:
    parts = token.split(":")
    role = parts[0] if len(parts) >= 2 else "x"
    dtype = _norm_subgraph_dtype(parts[1] if len(parts) >= 2 else parts[0])
    layout = parts[2] if len(parts) >= 3 and parts[2] else "ND"
    qmode = parts[3] if len(parts) >= 4 and parts[3] else "dense"
    grp = tuple(int(v) for v in parts[4].split("x") if v) if len(parts) >= 5 and parts[4] else ()
    scale = _norm_subgraph_dtype(parts[5]) if len(parts) >= 6 and parts[5] else "none"
    return role, dtype, layout, qmode, grp, scale


def _build_subgraph_abi_query(
    entry: ProbedAbiEntry, catalog: AbiCatalogSnapshot, contract: _AbiContract, *,
    sku_id: str | None = None, stack_or_cann_version: str | None = None,
) -> AbiQueryKey:
    in_template = entry.dtype_tuple[0] if entry.dtype_tuple else ()
    out_template = entry.allowed_output_tuples[0] if entry.allowed_output_tuples else ()
    rows, in_w, out_w = contract["rows"], contract["in_w"], contract["out_w"]
    operands: list[OperandPortSig] = []
    shape: tuple[int, ...]
    for token in in_template:
        role, tpl_dt, tpl_lay, tpl_qm, tpl_grp, tpl_sc = _parse_port_template(token)
        low_role = role.lower()
        is_weight = low_role in _SUBGRAPH_WEIGHT_ROLES or (
            low_role.startswith("weight") and "scale" not in low_role
        )
        if is_weight:
            dt = contract["wt_dt"] or tpl_dt
            lay = str(contract["wt_layout"] or tpl_lay or "FRACTAL_NZ")
            qm = contract["wt_qmode"] if contract["wt_dt"] else tpl_qm
            grp = contract["wt_grp"] if contract["wt_dt"] else tpl_grp
            sc = contract["wt_sc"] if contract["wt_dt"] else tpl_sc
            columns = 2 * out_w if contract["role"] == "grouped_gate_up_activation_quant" else out_w
            shape = (in_w, columns)
            sc_shape = (columns,) if sc != "none" else ()
        elif low_role in _SUBGRAPH_INPUT_ACT_ROLES:
            dt = contract["in_dt"] or tpl_dt
            lay = str(contract["in_layout"] or tpl_lay or "ND")
            qm = contract["in_qmode"] if contract["in_dt"] else tpl_qm
            grp = contract["in_grp"] if contract["in_dt"] else tpl_grp
            sc = contract["in_sc"] if contract["in_dt"] else tpl_sc
            shape = (rows, in_w)
            sc_shape = (rows,) if sc != "none" else ()
        elif low_role == "weight_scale" and contract["wt_dt"] == "int4":
            dt, lay, qm, grp, sc = "uint64", tpl_lay, "none", (), "none"
            shape, sc_shape = (out_w,), ()
        elif low_role in _SUBGRAPH_STATE_ROLES and contract["state_dt"]:
            dt, lay, qm, grp, sc = contract["state_dt"], tpl_lay, "dense", (), "none"
            shape, sc_shape = (rows, in_w), ()
        else:
            dt, lay, qm, grp, sc = tpl_dt, tpl_lay, tpl_qm, tpl_grp, tpl_sc
            shape = (contract["experts"],) if low_role == "group_list" else (rows,)
            sc_shape = ()
        operands.append(OperandPortSig.create(
            role=role, dtype=dt, layout=_layout(lay), transposed=False, shape=shape,
            quant_mode=qm, group_shape=grp, scale_dtype=sc, scale_shape=sc_shape,
        ))
    outputs: list[OperandPortSig] = []
    has_y_out = any(_parse_port_template(tok)[0].lower() == "y" for tok in out_template)
    for token in out_template:
        role, tpl_dt, tpl_lay, _, _, _ = _parse_port_template(token)
        low_role = role.lower()
        if low_role == "softmax_result" or (low_role == "out" and has_y_out):
            dt, lay, shape = tpl_dt, tpl_lay, (rows, in_w)
        elif low_role in _SUBGRAPH_PRIMARY_OUT_ROLES:
            dt = contract["out_dt"] or tpl_dt
            lay = str(contract["out_layout"] or tpl_lay or "ND")
            shape = (rows, out_w)
        elif low_role == "query_norm_out" and contract["out_dt"]:
            dt, lay, shape = contract["out_dt"], str(contract["out_layout"] or tpl_lay or "ND"), (rows, out_w)
        elif low_role in _SUBGRAPH_SCALE_OUT_ROLES:
            dt = contract["out_scale"] or tpl_dt
            lay, shape = tpl_lay, (rows,)
        elif low_role in _SUBGRAPH_STATE_ROLES and contract["state_dt"]:
            dt, lay, shape = contract["state_dt"], tpl_lay, (rows, in_w)
        else:
            dt, lay, shape = tpl_dt, tpl_lay, (rows, out_w)
        outputs.append(OperandPortSig.create(
            role=role, dtype=dt, layout=_layout(lay), transposed=False, shape=shape,
            quant_mode="dense" if dt in _SUBGRAPH_DENSE_DTYPES else "none",
            group_shape=(), scale_dtype="none", scale_shape=(),
        ))
    act_kind = contract["act_kind"]
    eff_sku = str(sku_id or contract.get("sku_id") or catalog.sku_id).strip()
    eff_ver = str(stack_or_cann_version or contract.get("stack_or_cann_version") or catalog.stack_or_cann_version).strip()
    return AbiQueryKey.create(
        soc_arch=catalog.device_arch, sku_id=eff_sku, abi_id=entry.abi_id,
        graph_motif=contract["role"] or "subgraph", model_scope=contract["model_scope"],
        draft_quant_mode="none", pr_track="shipping", operands=tuple(operands), outputs=tuple(outputs),
        rank_placement=_rank_placement(contract["rank_placement"]), world_size=contract["world_size"],
        comm_group_id="local", comm_domain_width=1, comm_dtype="none", reduction_kind="none",
        activation_kind=act_kind, activation_params=(), has_bias=contract["has_bias"],
        has_active_mask=False, dispatch_quant_mode=0, shared_experts_per_rank=0,
        top_k=contract["top_k"], moe_expert_num=contract["experts"], qk_rope_head_dim=0,
        mla_variant="none", sfa_dcp_active=False, pcp_size=1, kv_cache_dtype="none",
        has_kpool_indexer=False, dcp_size=1, is_act_and_mul=True,
        enabled_stack_passes=contract["enabled_passes"], stack_or_cann_version=eff_ver,
    )


def _probe_subgraph_abi(
    symbols: tuple[str, ...],
    arch: str | None,
    declaration: _Fields | None = None,
    ordered_nodes: Sequence[_Fields] = (),
    *,
    sku_id: str | None = None,
    stack_or_cann_version: str | None = None,
) -> tuple[str, str]:
    """Verify candidate symbols against sealed ``ProbedAbiRegistry.verify()``."""
    if not symbols:
        return "unshipped", ""
    registry = resolve_abi_registry()
    if arch is not None and str(arch).strip():
        norm_arch = str(arch).strip().upper()
        if norm_arch not in registry.archs:
            return "unshipped", f"non_ascend_arch:{str(arch).strip()}"
        archs: tuple[SocArch, ...] = (norm_arch,)
    else:
        legacy_order = ("A5", "A3", "A2")
        archs = (*(arch for arch in legacy_order if arch in registry.archs),
                 *sorted(registry.archs.difference(legacy_order)))
    contract = _extract_subgraph_contract(declaration or {}, ordered_nodes or ())
    last_rejection = ""
    for sym in symbols:
        for target_arch in archs:
            entries = registry.lookup(sym, target_arch, available_only=True)
            for entry in entries:
                if (
                    entry.allowed_activations
                    and contract["act_kind"] not in entry.allowed_activations
                ):
                    last_rejection = f"rejected_dtype:activation={contract['act_kind']}"
                    continue
                query = _build_subgraph_abi_query(
                    entry, registry.get_snapshot(target_arch), contract,
                    sku_id=sku_id, stack_or_cann_version=stack_or_cann_version,
                )
                verdict = registry.verify(query)
                if verdict.status == "admitted_shipping":
                    return "shipping", verdict.matched_entry_id or entry.abi_id
                if verdict.rejection_reason.startswith("rejected_unmerged_pr:"):
                    # Preserve the failure of the legacy proposed-track probe,
                    # which used an unsupported StackTrackSpec keyword.
                    raise TypeError("StackTrackSpec.__init__() got an unexpected keyword argument 'enabled_passes'")
                if verdict.rejection_reason:
                    last_rejection = verdict.rejection_reason
    return "unshipped", last_rejection or symbols[0]


def resolve_subgraph_fusion_status(
    declaration: _Fields, ordered_nodes: Sequence[_Fields], *, resource_bound: bool = False,
    arch: str | None = None, sku_id: str | None = None, stack_or_cann_version: str | None = None,
) -> tuple[str, _Wire]:
    """Return canonical ``(fusion_status, fusion_reason)`` via ``ProbedAbiRegistry``."""
    role = str(declaration.get("role") or "")
    impl = declaration.get("implementation") or {}
    declared_status = declaration.get("fusion_status")
    declared_reason = declaration.get("fusion_reason")
    if resource_bound and declared_status in {
        "fused_existing", "fused_framework_enable", "fused_new_kernel_required",
    }:
        return _text(declared_status), declared_reason or "selected_native_fusion_resource_boundary"
    if not resource_bound and declared_status in VALID_FUSION_STATUSES:
        return _text(declared_status), declared_reason or "declared_subgraph_fusion_status"

    resolved_arch = _subgraph_arch(declaration, ordered_nodes, arch)
    symbols = _candidate_abi_symbols(declaration, ordered_nodes)
    tier, matched = _probe_subgraph_abi(
        symbols, resolved_arch, declaration, ordered_nodes,
        sku_id=sku_id, stack_or_cann_version=stack_or_cann_version,
    )
    single_kernel = (
        len(ordered_nodes) == 1
        and (
            ordered_nodes[0].get("boundary") == "kernel"
            or _fields(_fields(ordered_nodes[0].get("operator") or {}).get("metadata", {})).get("native_kind")
            or _fields(impl).get("fused") is True
        )
    )
    if resource_bound or single_kernel or _fields(impl).get("fused") is True:
        if tier == "shipping":
            return "fused_existing", f"probed_abi_shipping:{matched}"
        if tier == "proposed":
            return "fused_framework_enable", f"probed_abi_proposed:{matched}"
        return "fused_new_kernel_required", f"probed_abi_unshipped:{matched or role}"

    if declaration.get("native_fusion_eligible") is False:
        return "unfused_decomposed", f"native_fusion_ineligible:{role}"
    eligible_prolog = role == "mla_prolog" and bool(_fields(impl).get("selection"))
    if eligible_prolog or role in _MULTI_OP_FUSION_ROLES:
        if tier in {"shipping", "proposed"}:
            return "fused_framework_enable", f"probed_abi_eligible:{matched}"
        return "fused_new_kernel_required", f"probed_abi_unshipped:{matched or role}"
    return "unfused_decomposed", f"decomposed_{len(ordered_nodes)}_member_operators"


def _is_draft_scope_op(op: LogicalOpNode) -> bool:
    rewrite = op.execution.rewrite
    is_draft_rewrite = rewrite.present and rewrite.value.model_scope.text_or("") == "draft"
    if is_draft_rewrite or op.op_id.startswith(("draft", "draft_prefill.")):
        return True
    return op.role == "draft" or op.speculative_role == Slot.of("draft_step")


def _is_draft_node(node: _Fields) -> bool:
    operator_fields = _fields(_fields(node.get("operator") or {}).get("metadata") or {})
    return bool(
        operator_fields.get("layer_scope") == "draft"
        or operator_fields.get("structure_model_scope") == "draft"
        or node.get("phase") in {"draft", "draft_prefill"}
        or str(node.get("op_id") or "").startswith(("draft", "draft_prefill."))
    )


def _draft_plans_from_model(model: _Fields, execution: _Fields | None = None) -> Sequence[_Wire]:
    aux = model.get("auxiliary")
    if not _is_dict(aux):
        return ()
    software = (execution or {}).get("software") if _is_dict(execution) else None
    mode = ""
    if _is_dict(software):
        operator_fields = software.get("metadata")
        if _is_dict(operator_fields):
            mode = str(operator_fields.get("draft_mode") or "")
    candidates = ("dspark", "mtp") if mode in {"dspark", "verify", "draft_verify"} else ("mtp", "dspark")
    for name in candidates:
        spec = aux.get(name)
        if _is_dict(spec) and spec.get("layer_plans"):
            return _sequence(spec["layer_plans"])
    return ()


def layer_structure(
    model: _Fields, layer: int, *, op: LogicalOpNode | None = None, execution: _Fields | None = None,
) -> dict[str, _Wire]:
    if op is not None and _is_draft_scope_op(op):
        plans = _draft_plans_from_model(model, execution)
    else:
        plans = _sequence(model.get("layer_plans", ()))
    if layer < 0 or layer >= len(plans):
        return {}
    plan = _fields(plans[layer])
    return {
        "attention_kind": plan["attention"],
        "attention_architecture": plan.get("architecture"),
        "ffn_kind": plan["ffn"],
        "residual_kind": (
            "mhc" if plan.get("hyper_connections") else
            "attention_residual" if plan.get("residual_block_size") else "residual"),
        "cache_kind": plan.get("cache_kind"),
        "compress_ratio": plan.get("compress_ratio", _UNCOMPRESSED_RATIO),
        "window": plan.get("window", 0),
        "indexer": plan.get("indexer", False),
        "owns_topk": plan.get("owns_topk", False),
        "index_query_per_layer": plan.get("index_query_per_layer", False),
        "topk_owner_layer_id": plan.get("topk_owner_layer_id"),
    }


_SUBGRAPH_CONTRACT_VIEW_KEYS: Mapping[str, frozenset[str]] = MappingProxyType({
    "grouped_gate_up_situ_quant": frozenset({
        "local_experts", "input_width", "intermediate_width", "activation",
        "input_dtype", "weight_dtype", "output_dtype",
    }),
    "situ_quant": frozenset({"rows", "width", "input_dtype", "output_dtype", "scale_dtype", "scale_shape"}),
    "router_selection": frozenset({"tokens", "experts", "topk", "dtype", "native_kind", "selection_mode"}),
    "lightning_indexer": frozenset({
        "tokens", "heads", "width", "query_dtype", "weight_dtype", "cache_dtype", "topk", "selection_output_dtype",
    }),
    "mla_prolog": frozenset({
        "tokens", "hidden", "heads", "query_rank", "latent_rank", "nope_width", "rope_width",
        "projection_weight_dtypes", "norm_dtype", "cache_dtype", "query_norm_dtype",
        "query_norm_output", "token_dtype",
    }),
    "quant_lightning_indexer": frozenset({
        "tokens", "heads", "width", "query_dtype", "weight_dtype", "scale_dtype",
        "cache_dtype", "topk", "selection_output_dtype",
    }),
    "hc_pre": frozenset({"tokens", "hidden", "hc", "dtype"}),
    "hc_post": frozenset({"tokens", "hidden", "hc", "dtype"}),
    "compressor": frozenset({
        "tokens", "hidden", "width", "coff", "weight_dtype", "norm_dtype", "dtype",
        "state_dtype", "rope_width", "rope_dtype",
    }),
})


def subgraph_contract(declaration: _Fields, *, arch: str | None = None) -> tuple[_Wire, ...] | None:
    if _fields(declaration.get("coverage", {})).get("kind") == "multi_launch_stage_unknown":
        return None
    view, role = _fields(declaration["tensor_view"]), declaration["role"]
    if isinstance(role, str) and (req := _SUBGRAPH_CONTRACT_VIEW_KEYS.get(role)) is not None and not req <= view.keys():
        return None
    width: _Wire
    rows: _Wire
    heads: _Wire
    hidden: _Wire
    if role == "grouped_gate_up_situ_quant":
        contract = grouped_situ_contract({key: _native_wire(value) for key, value in view.items()})
        return contract.value if contract.present else None
    if role == "situ_quant":
        rows, situ_width = view["rows"], _number(view["width"])
        if (rows != _int_value(rows) or situ_width % 64 or view["input_dtype"] != "bf16"
                or view["output_dtype"] not in {"fp8_e4m3", "fp8_e5m2"}
                or view["scale_dtype"] != "fp8_e8m0"
                or tuple(_items(view["scale_shape"])) != (rows, situ_width // 64, 2)):
            return None
        return (
            "situ_mxquant_active", "SituMxQuant",
            ((_int_value(rows), 2 * situ_width), view["input_dtype"], "ND"),
            ((_int_value(rows), situ_width), view["output_dtype"], "ND"),
            ((_int_value(rows), situ_width // 64, 2), view["scale_dtype"], "ND"),
        )
    if role == "router_selection":
        rows, experts, topk = (view[key] for key in ("tokens", "experts", "topk"))
        dtype = view["dtype"]
        return (
            "router_selection_active", view["native_kind"], view["selection_mode"],
            ((rows, experts), dtype, "ND"), ((rows, topk), dtype, "ND"),
            ((rows, topk), "int32", "ND"),
        )
    if role == "lightning_indexer":
        rows, heads, width = (view[key] for key in ("tokens", "heads", "width"))
        if view["query_dtype"] not in {"bf16", "fp16"}:
            return None
        return (
            "lightning_indexer_active", "LightningIndexer",
            (((rows, heads, width), view["query_dtype"], "ND"),
             ((rows, heads), view["weight_dtype"], "ND")),
            ((1, width), view["cache_dtype"], "ND"),
            ((rows, 1, view["topk"]), view["selection_output_dtype"], "ND"),
        )
    if role == "mla_prolog":
        if (declaration.get("native_fusion_eligible") is False
                or view.get("absorbed_weight_dtype") is None):
            return None
        rows, prolog_hidden, prolog_heads, qr, latent, nope, rope = (
            _number(view[key]) for key in
            ("tokens", "hidden", "heads", "query_rank", "latent_rank", "nope_width", "rope_width"))
        dq, uq, dkv = _items(view["projection_weight_dtypes"])
        norm, cache = view["norm_dtype"], view["cache_dtype"]
        query_norm = (((rows, qr), view["query_norm_dtype"], "ND")
                      if view["query_norm_output"] else ((), None, None))
        cache_contract: tuple[_Wire, _Wire] = (((1, latent), cache, "ND"), ((1, rope), cache, "ND"))
        if "packed_cache" in view:
            cache_contract = (((1, _fields(view["packed_cache"])["row_bytes"]), "int8", "ND"),
                              ((), None, None))
        implementation = _fields(declaration.get("implementation") or {})
        prolog_kind = (MLA_PROLOG_V4_CANONICAL_KIND
                       if implementation.get("native_kind") in MLA_PROLOG_V4_KINDS
                       else MLA_PROLOG_V3_KIND)
        return (
            "mla_prolog_active", prolog_kind,
            ((rows, prolog_hidden), view["token_dtype"], "ND"),
            (((prolog_hidden, qr), dq), ((qr, prolog_heads * (nope + rope)), uq),
             ((prolog_heads, nope, latent), view["absorbed_weight_dtype"]),
             ((prolog_hidden, latent + rope), dkv), ((qr,), norm), ((latent,), norm)),
            cache_contract,
            (((rows, prolog_heads, latent), norm, "ND"),
             ((rows, prolog_heads, rope), norm, "ND"), query_norm),
        )
    if role == "quant_lightning_indexer" and view["query_dtype"] == "int8":
        rows, heads, width = (view[key] for key in ("tokens", "heads", "width"))
        return (
            "quant_lightning_indexer_active", "VllmAscendQuantLightningIndexerV2",
            (((rows, heads, width), view["query_dtype"], "ND"),
             ((rows, heads), view["weight_dtype"], "ND"),
             ((rows, heads), view["scale_dtype"], "ND")),
            (((1, width), view["cache_dtype"], "ND"),
             ((1,), view["scale_dtype"], "ND")),
            ((rows, 1, view["topk"]), view["selection_output_dtype"], "ND"),
        )
    if role in {"hc_pre", "hc_post"}:
        # Low-rank HC carries ``hc_lowrank`` and keeps its own structural boundary.
        if "hc_lowrank" in view:
            return None
        rows, hidden, hc, dtype = (view[key] for key in ("tokens", "hidden", "hc", "dtype"))
        x, out = ((rows, hc, hidden), dtype, "ND"), ((rows, hidden), dtype, "ND")
        post, comb = ((rows, hc), "fp32", "ND"), ((rows, hc, hc), "fp32", "ND")
        if role == "hc_post":
            return ("hyper_connection_active", "HcPost", (out, x, post, comb), (x,))
        mixed = view.get("mixed")
        if mixed is None:
            # The fused mHC projection slot is required; a low-rank variant
            # without it keeps its own declared boundary.
            return None
        return (
            "hyper_connection_active", "HcPre",
            (x, ((mixed, _number(hc) * _number(hidden)), "fp32", "ND"),
             ((3,), "fp32", "ND"), ((mixed,), "fp32", "ND")),
            (out, post, comb),
        )
    if role == "compressor":
        rows, hidden, compressor_width, expansion = (
            _number(view[key]) for key in ("tokens", "hidden", "width", "coff"))
        def slot(shape: tuple[_Wire, ...], dtype: _Wire) -> tuple[tuple[_Wire, ...], _Wire, str]:
            return (shape, dtype, "ND")
        # A C1 compressor (ratio 1) has no gated pooling: it owns only the
        # projection and norm, not a gate matrix or its APE table.
        weights = [slot((expansion * compressor_width, hidden), view["weight_dtype"])]
        if _int_value(view.get("ratio", _UNCOMPRESSED_RATIO)) > 1:
            weights.extend([
                slot((expansion * compressor_width, hidden), view["weight_dtype"]),
                slot((view["ratio"], expansion * compressor_width), view["ape_dtype"]),
            ])
        weights.append(slot((compressor_width,), view["norm_dtype"]))
        return (
            "compressor_active", "Compressor", slot((rows, hidden), view["dtype"]),
            tuple(weights),
            slot((2 * expansion * compressor_width,), view["state_dtype"]),
            (slot((view["rope_width"],), view["rope_dtype"]),) * 2,
            slot((compressor_width,), view["dtype"]),
        )
    if role == "grouped_gate_up_activation_quant":
        activation, weight, output = (_norm_subgraph_dtype(view.get(key)) for key in
                                      ("input_dtype", "weight_dtype", "output_dtype"))
        if (declaration.get("native_fusion_eligible") is False or not (activation and weight and output)
                or not view.get("input_scale_dtype") or not view.get("output_scale_dtype")):
            return None
        resolved_arch = _subgraph_arch(declaration, (), arch)
        grouped_kind: str | None = None
        if resolved_arch == "A5":
            grouped_kind = "GroupedMatmulSwigluQuantV2"
        elif activation == output == "int8":
            grouped_kind = ("GroupedMatmulSwigluQuantV2" if weight == "int4" else
                            "GroupedMatmulSwigluQuant" if weight == "int8" else None)
        if grouped_kind:
            tier, _ = _probe_subgraph_abi((_NATIVE_KIND_ALIASES[grouped_kind],), resolved_arch, declaration)
            if tier == "shipping":
                return (
                    "grouped_mlp_parameters_active", grouped_kind,
                    (view["local_experts"], view["input_width"], view["intermediate_width"]),
                    (activation, weight, output),
                )
    if role == "kda_recurrent" and view.get("in_kernel_gate_source"):
        rows, heads, width = (view[key] for key in ("tokens", "heads", "value_width"))
        dtype = view["dtype"]
        return (
            "recurrent_kda_parameters_active", "RecurrentKda",
            (((1, rows, heads, width), dtype, "ND"),
             ((1, rows, heads), view["beta_dtype"], "ND"),
             ((heads,), "fp32", "ND"), ((_number(heads) * _number(width),), "fp32", "ND")),
            ((dtype, "ND"),) * 3, (view["state_dtype"], "ND"), (dtype, "ND"),
        )
    return None


_HC_SCOPE = (
    "active_hyper_connection_tensor_descriptors; leading_token_grouping_"
    "epsilon_sinkhorn_scalar_optional_pre_coefficients_not_compared; no_dispatch_or_occurrence_proof"
)
_SUBGRAPH_SCOPES: Mapping[str, str] = MappingProxyType({
    "situ_quant": (
        "active_input_output_MX_scale_shape_dtype_layout; "
        "beta_linear_beta_activate_left_axis_rounding_and_dispatch_not_observed; no_occurrence_proof"),
    "router_selection": (
        "active_logits_selected_weights_and_ids_shape_dtype_layout_and_hash_table_presence; "
        "score_function_renorm_groups_bias_scaling_eps_and_table_values_not_observed; "
        "logits_gemm_excluded; Hash_renorm_external_TopK_declared_renorm_internal; no_dispatch_or_occurrence_proof"),
    "mla_prolog": (
        "active_token_rows_logical_parameters_cache_heads_and_query_outputs; "
        "query_norm_output_uses_actual_lowered_activation_format_and_quantization_boundary; "
        "physical_parameter_storage_leading_axis_grouping_rope_inputs_scales_cache_capacity_"
        "slots_and_scalar_flags_not_compared; no_dispatch_or_occurrence_proof"),
    "lightning_indexer": (
        "active_query_weights_cache_heads_and_selected_index_shape_dtype; "
        "cache_capacity_page_size_sequence_lengths_index_values_scores_scales_"
        "and_scalar_flags_not_compared; no_dispatch_or_occurrence_proof"),
    "quant_lightning_indexer": (
        "quantized_query_weights_scales_cache_head_and_indices_shape_dtype; "
        "cache_capacity_blocksize_sequence_metadata_values_and_scalar_modes_not_compared; no_dispatch_or_occurrence_proof"),
    "hc_pre": _HC_SCOPE,
    "hc_post": _HC_SCOPE,
    "compressor": (
        "active_input_parameters_state_width_rope_width_output_width_dtype; "
        "output_reserved_rows_state_capacity_page_size_slots_rope_values_sequence_"
        "metadata_and_scalar_flags_not_compared; no_dispatch_or_occurrence_proof"),
    "grouped_gate_up_activation_quant": (
        "local_expert_parameter_geometry_and_operand_precision; "
        "routed_rows_group_values_weight_packing_quant_scales_and_native_version_selection_"
        "not_compared; no_dispatch_or_occurrence_proof"),
    "kda_recurrent": (
        "declared_in_kernel_gate_source_parameter_domain; "
        "gate_beta_Alog_dtbias_descriptors_and_QKV_state_output_precision; "
        "QKV_and_output_active_shapes_state_shapes_strides_indices_and_scalar_flags_"
        "not_compared; no_dispatch_or_occurrence_proof"),
})


def subgraph_scope(role: _Wire) -> str | dict[str, _Wire]:
    if role == "grouped_gate_up_situ_quant":
        return {
            "kind": "source_verified_MX_A8W4_expert_bank_and_channel_precision",
            "not_compared": ["routed_rows", "group_list_values", "beta", "linear_beta", "native_dispatch"],
            "work_assumption": "expected_routing_work_is_declared_not_measured",
            "excluded_semantic_work": ["input_quantization", "routing", "down_projection", "combine"],
            "occurrence_identity": False,
            "prediction_coverage": mxfp4_reference_coverage(),
        }
    if isinstance(role, str) and role in _SUBGRAPH_SCOPES:
        return _SUBGRAPH_SCOPES[role]
    return "declared_subgraph; no_observed_contract"


def subgraph_comparison_scope(
    role: _Wire, members: Iterable[_Fields], *, resource: _Fields | None = None,
) -> str | dict[str, _Wire]:
    """Fusion preserves missing physical work unless its selected program supplies it."""
    scope = subgraph_scope(role)
    scopes = [scope, *(member.get("contract_scope") for member in members)]
    partial = []
    msd = (
        role == "grouped_gate_up_activation_quant" and resource is not None
        and _fields(_fields(resource["operator"])["metadata"]).get("fusion_program_profile") == "ascend_w4a8_msd"
    )
    for item in scopes:
        coverage = _fields(item.get("prediction_coverage", {})) if _is_dict(item) else {}
        if coverage.get("kind") != "partial_program":
            continue
        if (msd and coverage.get("reason") == "quantized_epilogue_unmodeled"
                and set(_items(coverage.get("missing_work", ()))) == {
                    "packed_int4_output_rescale", "quantization_offset_correction"}):
            # The MSD pre/matrix/post ledger replaces this incomplete matrix
            # program; unrelated missing work and MXFP4 assumptions still apply.
            continue
        if coverage not in partial:
            partial.append(coverage)
    if not partial:
        return scope
    combined: _Fields = partial[0] if len(partial) == 1 else {
        "kind": "partial_program", "reason": "incomplete_member_programs",
        "missing_work": sorted({_text(work) for item in partial for work in _items(item.get("missing_work", ()))}),
        "components": partial,
    }
    return {**(scope if isinstance(scope, dict) else {"comparison_scope": scope}),
            "prediction_coverage": combined}


def _text(value: _Wire) -> str:
    if isinstance(value, str):
        return value
    raise TypeError(f"expected structure text, got {type(value).__name__}")


def _optional_text(value: _Wire) -> str | None:
    return None if value is None else _text(value)


def _owner_order(
    owner: tuple[int, int | float, int | float, str | None],
) -> tuple[int, int | float, int | float, str]:
    replica, stage, layer, block = owner
    return replica, stage, layer, block or ""


def export_subgraphs(
    nodes: Sequence[_Fields], declarations: Mapping[_GroupKey, _Fields],
    memberships: Mapping[_GroupKey, Collection[str]], entry_dependencies: Mapping[_GroupKey, Collection[str]],
) -> list[dict[str, _Wire]]:
    """Take dependency closure between declared members and their actual inputs."""
    by_id = {_text(node["node_id"]): node for node in nodes}
    position = {_text(node["node_id"]): index for index, node in enumerate(nodes)}
    layer_structures = {
        (_number(node["replica"]), _number(node["stage"]), _is_draft_node(node), _number(node["layer"])): _fields(node["structure"])
        for node in nodes
    }
    users: defaultdict[str, set[str]] = defaultdict(set)
    for node in nodes:
        for dependency in _items(node["deps"]):
            users[_text(dependency)].add(_text(node["node_id"]))
    result: list[dict[str, _Wire]] = []
    for key, declaration in sorted(declarations.items()):
        replica, local_id = key
        seed = memberships[key]
        if not seed:
            raise ValueError(f"structure_subgraph_has_no_members:{local_id}")
        stop = entry_dependencies[key]
        members, pending = set(seed), list(seed)
        while pending:
            current = pending.pop()
            for raw_dependency in _items(by_id[current]["deps"]):
                dependency = _text(raw_dependency)
                if dependency not in stop and dependency in by_id and dependency not in members:
                    members.add(dependency)
                    pending.append(dependency)
        ordered = [by_id[node_id] for node_id in sorted(members, key=position.__getitem__)]
        first = ordered[0]
        phases = {node["phase"] for node in ordered}
        valid_phases = (
            len(phases) <= 1
            or phases <= {"decode", "draft"}
            or phases <= {"prefill", "draft", "draft_prefill"}
            or phases <= {"mixed", "prefill"}
            or phases <= {"mixed", "decode"}
        )
        if any((node["replica"], node["stage"]) != (first["replica"], first["stage"])
               for node in ordered) or not valid_phases:
            raise ValueError(f"structure_subgraph_crosses_placement:{local_id}")
        owners: set[tuple[int, int | float, int | float, str | None]] = set()
        owner_struct_keys = set()
        for node in ordered:
            is_draft = _is_draft_node(node)
            owners.add((replica, _number(node["stage"]), _number(node["layer"]), _optional_text(node["block"])))
            owner_struct_keys.add((replica, _number(node["stage"]), is_draft, _number(node["layer"])))
            fields = _fields(_fields(node["operator"])["metadata"])
            for raw_origin in _items(fields.get("fused_origin_scopes", ())):
                origin = _fields(raw_origin)
                stage, layer = _number(origin["stage"]), _number(origin["layer"])
                owners.add((replica, stage, layer, _optional_text(origin["block"])))
                owner_struct_keys.add((replica, stage, is_draft, layer))
        scopes = [
            {"replica": r, "stage": s, "layer": layer, "block": block}
            for r, s, layer, block in sorted(owners, key=_owner_order)
        ]
        layers = sorted({layer for _, _, layer, _ in owners})
        blocks = {block for _, _, _, block in owners}
        common_structure = {
            key: value for key, value in _fields(first["structure"]).items()
            if all(layer_structures.get(skey, {}).get(key) == value for skey in owner_struct_keys)
        }
        inputs = sorted({_text(dep) for node in ordered for dep in _items(node["deps"]) if dep not in members})
        outputs = [node["node_id"] for node in ordered
                   if users[_text(node["node_id"])] - members or not users[_text(node["node_id"])] & members]
        source_calls = sorted({_text(call_id) for node in ordered
                               if (call_id := _fields(node["lineage"])["source_call_id"])})
        fusion_status, fusion_reason = resolve_subgraph_fusion_status(
            declaration, ordered, resource_bound=False)
        result.append({
            "subgraph_id": f"rank:{replica}/subgraph:{local_id}",
            "node_ids": [node["node_id"] for node in ordered],
            "role": declaration["role"], "family": declaration["family"],
            "replica": replica, "stage": first["stage"],
            "layer": layers[0] if len(layers) == 1 else None,
            "layer_ids": layers, "owner_scopes": scopes,
            "phase": first["phase"], "block": next(iter(blocks)) if len(blocks) == 1 else None,
            "scope_role": first["role"],
            "structure": common_structure, "boundary": "semantic_subgraph",
            "fusion_status": fusion_status,
            "fusion_reason": fusion_reason,
            "external_inputs": inputs, "external_outputs": outputs,
            "contract": subgraph_contract(declaration, arch=_subgraph_arch(declaration, ordered, None)),
            "contract_scope": subgraph_comparison_scope(declaration["role"], ordered),
            "implementation": declaration.get("implementation", {}),
            "coverage": declaration.get("coverage", {
                "kind": "complete_subgraph", "limitations": [],
            }),
            "lineage": {
                "declared_op_ids": declaration["op_ids"],
                "source_call_ids": source_calls,
            },
            "source": declaration.get("source"),
        })
    return result
