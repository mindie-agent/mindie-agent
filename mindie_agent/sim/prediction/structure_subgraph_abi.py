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

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, TypeGuard

from mindie_agent.contracts.abi_registry import resolve_captured_signature
from mindie_agent.contracts.abi_signatures import DEFAULT_ABI_REGISTRY, AbiSignatureRegistry
from mindie_agent.contracts.fusion import (
    MLA_PROLOG_V3_KIND,
    MLA_PROLOG_V4_KINDS,
)
from mindie_agent.sim.backends.abi_registry import registered_soc_archs
from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Slot
from mindie_agent.sim.schema.abi import (
    CANN_PACKAGE_ABI_BACKENDS,
    OPERAND_LAYOUTS,
    RANK_PLACEMENTS,
    AbiQueryKey,
    OperandPortSig,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import (
    JsonTree,
    JsonValue,
    WireFields,
    is_json_object,
    is_json_record,
    is_wire_null,
    wire_array,
    wire_flag,
    wire_mapping,
    wire_text,
)
from mindie_agent.sim.schema.json_wire import is_json_tree_object as _is_dict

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

    _Wire: TypeAlias = JsonTree
    _Fields: TypeAlias = Mapping[str, _Wire]
    _GroupKey: TypeAlias = tuple[int, str]


class StructurePhase(StrEnum):
    PREFILL = "prefill"
    DECODE = "decode"
    MIXED = "mixed"
    IDLE = "idle"
    DRAFT = "draft"
    DRAFT_PREFILL = "draft_prefill"
    DENOISE_STEP = "denoise_step"
    DENOISE = "denoise"
    VISION = "vision_encode"


class StructureScope(StrEnum):
    BODY = "body"
    TARGET = "target"
    DRAFT = "draft"


class SpeculativeRole(StrEnum):
    DRAFT_STEP = "draft_step"
    CACHE_COMMIT = "cache_commit"


class SourceBoundary(StrEnum):
    KERNEL = "kernel"
    CALL = "call"


@dataclass(frozen=True, slots=True)
class _AbiContract:
    role: str
    in_dt: str
    wt_dt: str
    out_dt: str
    state_dt: str
    in_layout: str
    wt_layout: str
    out_layout: str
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


def _fields(value: _Wire) -> _Fields:
    if is_json_record(value):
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
    if isinstance(value, Sequence):
        return tuple(_native_wire(item) for item in value)
    return {key: _native_wire(item) for key, item in value.items()}


class _FusionStatus(StrEnum):
    EXISTING = "fused_existing"
    ENABLE = "fused_framework_enable"
    NEW_KERNEL = "fused_new_kernel_required"
    DECOMPOSED = "unfused_decomposed"


class _Tier(StrEnum):
    SHIPPING = "shipping"
    PROPOSED = "proposed"
    UNSHIPPED = "unshipped"


class _Admission(StrEnum):
    SHIPPING = "admitted_shipping"


class _Role(StrEnum):
    HC_PRE = "hc_pre"
    HC_POST = "hc_post"
    ROUTER = "router_selection"
    PROLOG = "mla_prolog"
    GROUPED_GATE_UP = "grouped_gate_up_activation_quant"


class _Port(StrEnum):
    WEIGHT = "weight"
    SCALE = "scale"
    WEIGHT_SCALE = "weight_scale"
    GROUP_LIST = "group_list"
    Y = "y"
    OUT = "out"
    SOFTMAX = "softmax_result"
    QUERY_NORM = "query_norm_out"


class _AbiDType(StrEnum):
    NONE = "none"
    FP8 = "fp8_e4m3fn"
    E8M0 = "e8m0"


VALID_FUSION_STATUSES = frozenset(item.value for item in _FusionStatus)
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


def _count(value: JsonValue, path: str) -> Slot[int]:
    if is_wire_null(value) or value == "":
        return EMPTY_SLOT
    return Slot.of(_int_value(value))


def _activation(value: JsonValue, path: str) -> str:
    if _is_dict(value):
        row = WireFields.from_tree(value, path)
        return row.optional("activation_kind", wire_text).text_or("") or row.optional("kind", wire_text).text_or("")
    return wire_text(value, path)


def _strings(value: JsonValue, path: str) -> tuple[str, ...]:
    return tuple(wire_text(token, path) for token in wire_array(value, path) if token and not is_wire_null(token))


def _first_count(*values: Slot[int]) -> Slot[int]:
    return next((value for value in values if value.present), EMPTY_SLOT)


@dataclass(frozen=True, slots=True)
class _Ports:
    """One source of ABI declarations. Zero sizes take precedence over later sources."""

    dtype: str
    input_dtype: str
    activation_dtype: str
    activation_format: str
    input_format: str
    weight_dtype: str
    weight_format: str
    output_dtype: str
    output_format: str
    state_dtype: str
    layout: str
    weight_layout: str
    output_layout: str
    scale_dtype: str
    activation_scale_format: str
    weight_scale_format: str
    weight_scale_dtype: str
    output_scale_dtype: str
    quant_mode: str
    activation: str
    activation_kind: str
    ffn_activation: str
    has_bias: bool
    group_size: Slot[int]
    activation_group_size: Slot[int]
    weight_group_size: Slot[int]
    weight_scale_group_size: Slot[int]
    experts: Slot[int]
    local_experts: Slot[int]
    top_k: Slot[int]
    world_size: Slot[int]
    rank_placement: str
    sku_id: str
    stack_or_cann_version: str

    @classmethod
    def decode(cls, row: WireFields) -> _Ports:
        return cls(
            dtype=row.optional("dtype", wire_text).text_or(""),
            input_dtype=row.optional("input_dtype", wire_text).text_or(""),
            activation_dtype=row.optional("activation_dtype", wire_text).text_or(""),
            activation_format=row.optional("activation_format", wire_text).text_or(""),
            input_format=row.optional("input_format", wire_text).text_or(""),
            weight_dtype=row.optional("weight_dtype", wire_text).text_or(""),
            weight_format=row.optional("weight_format", wire_text).text_or(""),
            output_dtype=row.optional("output_dtype", wire_text).text_or(""),
            output_format=row.optional("output_format", wire_text).text_or(""),
            state_dtype=row.optional("state_dtype", wire_text).text_or(""),
            layout=row.optional("layout", wire_text).text_or(""),
            weight_layout=row.optional("weight_layout", wire_text).text_or(""),
            output_layout=row.optional("output_layout", wire_text).text_or(""),
            scale_dtype=row.optional("scale_dtype", wire_text).text_or(""),
            activation_scale_format=row.optional("activation_scale_format", wire_text).text_or(""),
            weight_scale_format=row.optional("weight_scale_format", wire_text).text_or(""),
            weight_scale_dtype=row.optional("weight_scale_dtype", wire_text).text_or(""),
            output_scale_dtype=row.optional("output_scale_dtype", wire_text).text_or(""),
            quant_mode=row.optional("quant_mode", wire_text).text_or(""),
            activation=row.optional("activation", _activation).text_or(""),
            activation_kind=row.optional("activation_kind", wire_text).text_or(""),
            ffn_activation=row.optional("ffn_activation", wire_text).text_or(""),
            has_bias=row.optional("has_bias", wire_flag).value_or(False),
            group_size=row.field("group_size", _count, EMPTY_SLOT),
            activation_group_size=row.field("activation_group_size", _count, EMPTY_SLOT),
            weight_group_size=row.field("weight_group_size", _count, EMPTY_SLOT),
            weight_scale_group_size=row.field("weight_scale_group_size", _count, EMPTY_SLOT),
            experts=row.field("experts", _count, EMPTY_SLOT),
            local_experts=row.field("local_experts", _count, EMPTY_SLOT),
            top_k=_first_count(row.field("topk", _count, EMPTY_SLOT), row.field("top_k", _count, EMPTY_SLOT)),
            world_size=row.field("world_size", _count, EMPTY_SLOT),
            rank_placement=row.optional("rank_placement", wire_text).text_or(""),
            sku_id=row.optional("sku_id", wire_text).text_or(""),
            stack_or_cann_version=row.optional("stack_or_cann_version", wire_text).text_or(""),
        )


def _draft_scope(phase: str, meta: WireFields) -> bool:
    return (phase in {StructurePhase.DRAFT, StructurePhase.DRAFT_PREFILL}
            or any(meta.optional(name, wire_text).text_or("") == StructureScope.DRAFT
                   for name in ("layer_scope", "structure_model_scope", "producer_scope", "model_scope"))
            or meta.optional("speculative_role", wire_text).text_or("") in {SpeculativeRole.DRAFT_STEP, SpeculativeRole.CACHE_COMMIT})


def _operator_rows(node: _Fields) -> tuple[WireFields, WireFields, WireFields]:
    row = WireFields.from_tree(node, "node", fields=("phase", "boundary", "operator"))
    operator = WireFields(row.optional("operator", wire_mapping).value_or({}), "operator")
    meta = WireFields(operator.optional("metadata", wire_mapping).value_or({}), "metadata")
    return row, operator, meta


def _dimensions(value: JsonValue, path: str) -> tuple[int, ...]:
    return tuple(_int_value(item) for item in wire_array(value, path))


def _member_shape(operator: WireFields) -> tuple[int, ...]:
    shape = (operator.optional("shape", _dimensions).value_or(())
             or operator.optional("local_shape", _dimensions).value_or(()))
    if shape:
        return shape
    outputs = operator.optional("logical_outputs", wire_array).value_or(())
    if outputs and is_json_object(first := outputs[0]):
        return WireFields(first, "output").optional("shape", _dimensions).value_or(())
    return ()


@dataclass(frozen=True, slots=True)
class _Member:
    ports: _Ports
    dtype: str
    shape: tuple[int, ...]
    arch: str
    native_kind: str
    symbol: str
    entry: str
    draft: bool
    kernel: bool

    @classmethod
    def decode(cls, node: _Fields) -> _Member:
        row, operator, meta = _operator_rows(node)
        native = WireFields(meta.optional("native_call", wire_mapping).value_or({}), "native_call")
        api = WireFields(native.optional("api", wire_mapping).value_or({}), "api")
        return cls(
            _Ports.decode(meta), operator.optional("dtype", wire_text).text_or(""), _member_shape(operator),
            meta.optional("arch_family", wire_text).text_or(""), meta.optional("native_kind", wire_text).text_or(""),
            api.optional("aclnn_symbol", wire_text).text_or(""), api.optional("entry", wire_text).text_or(""),
            _draft_scope(row.optional("phase", wire_text).text_or(""), meta),
            row.optional("boundary", wire_text).text_or("") == SourceBoundary.KERNEL,
        )


@dataclass(frozen=True, slots=True)
class _Subgraph:
    role: str
    ports: _Ports
    view: _Ports
    implementation: _Ports
    members: tuple[_Member, ...]
    architectures: tuple[str, ...]
    native_kinds: tuple[str, ...]
    low_rank: bool
    fused: bool
    selected: bool
    eligible: bool
    draft: bool
    passes: frozenset[str]
    tokens: Slot[int]
    input_width: Slot[int]
    output_width: Slot[int]
    input_layout: str
    input_scale_dtype: str
    input_group_size: Slot[int]

    @classmethod
    def decode(cls, row: WireFields, ordered_nodes: Sequence[_Fields]) -> _Subgraph:
        view = WireFields(row.optional("tensor_view", wire_mapping).value_or({}), "tensor_view")
        impl = WireFields(row.optional("implementation", wire_mapping).value_or({}), "implementation")
        members = tuple(map(_Member.decode, ordered_nodes))
        view_ports = _Ports.decode(view)
        native = impl.optional("native_kind", wire_text).text_or("")
        kinds = impl.optional("native_kinds", _strings).value_or(())
        return cls(
            role=row.optional("role", wire_text).text_or(""), ports=_Ports.decode(row), view=view_ports,
            implementation=_Ports.decode(impl), members=members,
            architectures=(row.optional("arch_family", wire_text).text_or(""),
                           impl.optional("arch_family", wire_text).text_or(""), *(m.arch for m in members)),
            native_kinds=(native, *kinds) if native else kinds,
            low_rank=view.declared("hc_lowrank").present,
            fused=impl.optional("fused", wire_flag).value_or(False),
            selected=bool(impl.optional("selection", wire_mapping).value_or({})),
            eligible=row.optional("native_fusion_eligible", wire_flag).value_or(True),
            draft=row.optional("model_scope", wire_text).text_or("") == StructureScope.DRAFT or any(m.draft for m in members),
            passes=frozenset(row.optional("enabled_stack_passes", _strings).value_or(())),
            tokens=view.field("tokens", _count, EMPTY_SLOT),
            input_width=_first_count(view.field("input_width", _count, EMPTY_SLOT), view.field("hidden", _count, EMPTY_SLOT),
                                     view_ports.experts, view.field("width", _count, EMPTY_SLOT)),
            output_width=_first_count(view.field("intermediate_width", _count, EMPTY_SLOT),
                                      view.field("output_width", _count, EMPTY_SLOT), view_ports.top_k),
            input_layout=view.optional("input_layout", wire_text).text_or(""),
            input_scale_dtype=view.optional("input_scale_dtype", wire_text).text_or(""),
            input_group_size=view.field("input_scale_group_size", _count, EMPTY_SLOT),
        )

    @property
    def single_kernel(self) -> bool:
        return len(self.members) == 1 and (self.members[0].kernel or bool(self.members[0].native_kind))

    def symbols(self) -> tuple[str, ...]:
        if self.role in {_Role.HC_PRE, _Role.HC_POST} and self.low_rank:
            return _LOWRANK_HC_TRITON_ABIS
        raw = list(self.native_kinds)
        if len(self.members) == 1:
            member = self.members[0]
            raw.extend(name for name in (member.native_kind, member.symbol, member.entry) if name)
        if not raw and self.role in _ROLE_DEFAULT_ABIS:
            raw.extend(_ROLE_DEFAULT_ABIS[self.role])
        mapped = []
        for name in raw:
            if name in _NATIVE_KIND_ALIASES:
                name = _NATIVE_KIND_ALIASES[name]
            mapped.append(name)
        return tuple(dict.fromkeys(mapped, False))


def _architecture(explicit: str | None, candidates: Iterable[str]) -> str | None:
    for item in (explicit or "", *candidates):
        raw = item.strip()
        if raw:
            upper = raw.upper()
            return upper if upper in registered_soc_archs() else raw
    return None


def _subgraph_arch(declaration: _Fields, ordered_nodes: Sequence[_Fields], explicit_arch: str | None) -> str | None:
    row = WireFields.from_tree(declaration, "declaration", fields=("arch_family", "implementation"))
    impl = WireFields(row.optional("implementation", wire_mapping).value_or({}), "implementation")
    return _architecture(explicit_arch, (
        row.optional("arch_family", wire_text).text_or(""), impl.optional("arch_family", wire_text).text_or(""),
        *(_operator_rows(node)[2].optional("arch_family", wire_text).text_or("") for node in ordered_nodes),
    ))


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
    if low in _SUBGRAPH_DTYPE_ALIASES:
        return _SUBGRAPH_DTYPE_ALIASES[low]
    return low


def _derive_port_quant(dtype: str, *, is_weight: bool, group_size: int,
                       scale_dtype: str, explicit_qmode: str) -> tuple[str, tuple[int, ...], str]:
    if explicit_qmode:
        grp = (group_size,) if group_size > 0 else ()
        return explicit_qmode, grp, scale_dtype or "none"
    if dtype in _SUBGRAPH_DENSE_DTYPES:
        return "dense", (), "none"
    if dtype == DTypeCode.FP4_E2M1 or (
        dtype == _AbiDType.FP8
        and (group_size == _SUBGRAPH_MX_GROUP or scale_dtype in {DTypeCode.FP8_E8M0, _AbiDType.E8M0, DTypeCode.UINT8})
    ):
        return ("mx_fp4" if dtype == DTypeCode.FP4_E2M1 else "mx_fp8"), (group_size or _SUBGRAPH_MX_GROUP,), scale_dtype or "fp8_e8m0"
    if dtype in {DTypeCode.INT4, DTypeCode.INT8, _AbiDType.FP8}:
        if not scale_dtype or scale_dtype == _AbiDType.NONE:
            operand = "weight" if is_weight else "activation"
            raise ModelingError(f"subgraph_scale_dtype_required:{operand}:{dtype}")
        if dtype == DTypeCode.INT4:
            return "w4a8_int", (), scale_dtype
        granularity = "per_channel" if is_weight else "per_token"
        if dtype == DTypeCode.INT8:
            return f"{granularity}_int8", (), scale_dtype
        return f"{granularity}_fp8", (), scale_dtype
    return "dense", (), scale_dtype or "none"


def _extract_subgraph_contract(group: _Subgraph) -> _AbiContract:
    view, declaration, impl = group.view, group.ports, group.implementation
    sources = (view, declaration, impl)
    members = group.members
    metas = tuple(m.ports for m in members)
    first = metas[0] if metas else _Ports.decode(WireFields({}, "metadata"))
    last = metas[-1] if metas else first
    first_dtype = members[0].dtype if members else ""
    last_dtype = members[-1].dtype if members else ""
    in_raw = (next((p.input_dtype or p.activation_dtype or p.dtype for p in sources
                    if p.input_dtype or p.activation_dtype or p.dtype), "")
              or first.activation_format or first.input_dtype or first.input_format or first.dtype or first_dtype)
    wt_raw = (next((p.weight_dtype for p in sources if p.weight_dtype), "")
              or next((m.weight_format for m in metas if m.weight_format), "")
              or next((m.weight_dtype for m in metas if m.weight_dtype), "") or in_raw)
    out_raw = (next((p.output_dtype for p in sources if p.output_dtype), "")
               or (view.dtype if group.role == _Role.ROUTER else "")
               or last.output_format or last.output_dtype or last_dtype or in_raw)
    in_dt, wt_dt, out_dt = map(_norm_subgraph_dtype, (in_raw, wt_raw, out_raw))
    group_size = _first_count(group.input_group_size, view.group_size, view.activation_group_size,
                              declaration.group_size, impl.group_size, first.activation_group_size, first.group_size).value_or(0)
    in_scale = _norm_subgraph_dtype(group.input_scale_dtype or view.scale_dtype or view.activation_scale_format
                                    or declaration.scale_dtype or impl.scale_dtype or first.activation_scale_format or first.scale_dtype)
    out_scale = _norm_subgraph_dtype(view.output_scale_dtype or declaration.output_scale_dtype
                                     or last.output_scale_dtype or last.activation_scale_format)
    qmode = next((p.quant_mode for p in (*sources, first) if p.quant_mode), "")
    in_qmode, in_grp, in_sc = _derive_port_quant(
        in_dt, is_weight=False, group_size=group_size, scale_dtype=in_scale, explicit_qmode=qmode,
    )
    wt_group = _first_count(view.weight_scale_group_size, *(m.weight_group_size for m in metas),
                            *(m.weight_scale_group_size for m in metas)).value_or(group_size)
    wt_scale = _norm_subgraph_dtype(view.weight_scale_dtype
                                    or next((m.weight_scale_format for m in metas if m.weight_scale_format), "")
                                    or next((m.weight_scale_dtype for m in metas if m.weight_scale_dtype), "") or in_scale)
    wt_qmode, wt_grp, wt_sc = _derive_port_quant(
        wt_dt, is_weight=True, group_size=wt_group, scale_dtype=wt_scale, explicit_qmode="",
    )
    activation = (next((p.activation or p.activation_kind for p in sources if p.activation or p.activation_kind), "")
                  or first.activation or first.ffn_activation)
    if not activation and group.role in _SUBGRAPH_ROLE_ACTIVATION:
        activation = _SUBGRAPH_ROLE_ACTIVATION[group.role]
    shape = members[0].shape if members else ()
    rows = group.tokens.value_or(shape[0] if len(shape) >= 2 else _SUBGRAPH_DEFAULT_ROWS)
    in_w = group.input_width.value_or(shape[-1] if len(shape) >= 2 else _SUBGRAPH_DEFAULT_DIM)
    experts = _first_count(view.experts, view.local_experts, first.experts, first.local_experts).value_or(1)
    return _AbiContract(
        role=group.role, in_dt=in_dt, wt_dt=wt_dt, out_dt=out_dt,
        state_dt=_norm_subgraph_dtype(view.state_dtype or first.state_dtype),
        in_layout=group.input_layout or view.layout or declaration.layout or impl.layout,
        wt_layout=view.weight_layout or declaration.weight_layout or impl.weight_layout,
        out_layout=view.output_layout or declaration.output_layout,
        in_qmode=in_qmode, in_grp=in_grp, in_sc=in_sc, wt_qmode=wt_qmode, wt_grp=wt_grp, wt_sc=wt_sc,
        out_scale=out_scale, act_kind=(activation or "none").strip().lower(), has_bias=any(p.has_bias for p in (*sources, *metas)),
        rows=rows, in_w=in_w, out_w=group.output_width.value_or(in_w), experts=max(1, experts),
        top_k=max(0, _first_count(view.top_k, first.top_k).value_or(0)),
        world_size=max(1, _first_count(view.world_size, declaration.world_size, first.world_size).value_or(1)),
        rank_placement=view.rank_placement or declaration.rank_placement or "local",
        model_scope=StructureScope.DRAFT.value if group.draft else StructureScope.TARGET.value,
        enabled_passes=group.passes, sku_id=(declaration.sku_id or view.sku_id or first.sku_id).strip(),
        stack_or_cann_version=(declaration.stack_or_cann_version or view.stack_or_cann_version or first.stack_or_cann_version).strip(),
    )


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
    rows, in_w, out_w = contract.rows, contract.in_w, contract.out_w
    operands: list[OperandPortSig] = []
    shape: tuple[int, ...]
    for token in in_template:
        role, tpl_dt, tpl_lay, tpl_qm, tpl_grp, tpl_sc = _parse_port_template(token)
        low_role = role.lower()
        is_weight = low_role in _SUBGRAPH_WEIGHT_ROLES or (
            low_role.startswith(_Port.WEIGHT) and _Port.SCALE not in low_role
        )
        if is_weight:
            dt = contract.wt_dt or tpl_dt
            lay = str(contract.wt_layout or tpl_lay or "FRACTAL_NZ")
            qm = contract.wt_qmode if contract.wt_dt else tpl_qm
            grp = contract.wt_grp if contract.wt_dt else tpl_grp
            sc = contract.wt_sc if contract.wt_dt else tpl_sc
            columns = 2 * out_w if contract.role == _Role.GROUPED_GATE_UP else out_w
            shape = (in_w, columns)
            sc_shape = (columns,) if sc != _AbiDType.NONE else ()
        elif low_role in _SUBGRAPH_INPUT_ACT_ROLES:
            dt = contract.in_dt or tpl_dt
            lay = str(contract.in_layout or tpl_lay or "ND")
            qm = contract.in_qmode if contract.in_dt else tpl_qm
            grp = contract.in_grp if contract.in_dt else tpl_grp
            sc = contract.in_sc if contract.in_dt else tpl_sc
            shape = (rows, in_w)
            sc_shape = (rows,) if sc != _AbiDType.NONE else ()
        elif low_role == _Port.WEIGHT_SCALE and contract.wt_dt == DTypeCode.INT4:
            dt, lay, qm, grp, sc = "uint64", tpl_lay, "none", (), "none"
            shape, sc_shape = (out_w,), ()
        elif low_role in _SUBGRAPH_STATE_ROLES and contract.state_dt:
            dt, lay, qm, grp, sc = contract.state_dt, tpl_lay, "dense", (), "none"
            shape, sc_shape = (rows, in_w), ()
        else:
            dt, lay, qm, grp, sc = tpl_dt, tpl_lay, tpl_qm, tpl_grp, tpl_sc
            shape = (contract.experts,) if low_role == _Port.GROUP_LIST else (rows,)
            sc_shape = ()
        operands.append(OperandPortSig.create(
            role=role, dtype=dt, layout=_layout(lay), transposed=False, shape=shape,
            quant_mode=qm, group_shape=grp, scale_dtype=sc, scale_shape=sc_shape,
        ))
    outputs: list[OperandPortSig] = []
    has_y_out = any(_parse_port_template(tok)[0].lower() == _Port.Y for tok in out_template)
    for token in out_template:
        role, tpl_dt, tpl_lay, _, _, _ = _parse_port_template(token)
        low_role = role.lower()
        if low_role == _Port.SOFTMAX or (low_role == _Port.OUT and has_y_out):
            dt, lay, shape = tpl_dt, tpl_lay, (rows, in_w)
        elif low_role in _SUBGRAPH_PRIMARY_OUT_ROLES:
            dt = contract.out_dt or tpl_dt
            lay = str(contract.out_layout or tpl_lay or "ND")
            shape = (rows, out_w)
        elif low_role == _Port.QUERY_NORM and contract.out_dt:
            dt, lay, shape = contract.out_dt, str(contract.out_layout or tpl_lay or "ND"), (rows, out_w)
        elif low_role in _SUBGRAPH_SCALE_OUT_ROLES:
            dt = contract.out_scale or tpl_dt
            lay, shape = tpl_lay, (rows,)
        elif low_role in _SUBGRAPH_STATE_ROLES and contract.state_dt:
            dt, lay, shape = contract.state_dt, tpl_lay, (rows, in_w)
        else:
            dt, lay, shape = tpl_dt, tpl_lay, (rows, out_w)
        outputs.append(OperandPortSig.create(
            role=role, dtype=dt, layout=_layout(lay), transposed=False, shape=shape,
            quant_mode="dense" if dt in _SUBGRAPH_DENSE_DTYPES else "none",
            group_shape=(), scale_dtype="none", scale_shape=(),
        ))
    act_kind = contract.act_kind
    eff_sku = str(sku_id or contract.sku_id or catalog.sku_id).strip()
    eff_ver = str(stack_or_cann_version or contract.stack_or_cann_version or catalog.stack_or_cann_version).strip()
    return AbiQueryKey.create(
        soc_arch=catalog.device_arch, sku_id=eff_sku, abi_id=entry.abi_id,
        graph_motif=contract.role or "subgraph", model_scope=contract.model_scope,
        draft_quant_mode="none", pr_track="shipping", operands=tuple(operands), outputs=tuple(outputs),
        rank_placement=_rank_placement(contract.rank_placement), world_size=contract.world_size,
        comm_group_id="local", comm_domain_width=1, comm_dtype="none", reduction_kind="none",
        activation_kind=act_kind, activation_params=(), has_bias=contract.has_bias,
        has_active_mask=False, dispatch_quant_mode=0, shared_experts_per_rank=0,
        top_k=contract.top_k, moe_expert_num=contract.experts, qk_rope_head_dim=0,
        mla_variant="none", sfa_dcp_active=False, pcp_size=1, kv_cache_dtype="none",
        has_kpool_indexer=False, dcp_size=1, is_act_and_mul=True,
        enabled_stack_passes=contract.enabled_passes, stack_or_cann_version=eff_ver,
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
    """Verify a standalone wire declaration against the sealed registry."""
    row = WireFields.from_tree(declaration if declaration is not None else {}, "declaration")
    tier, reason = _probe(symbols, arch, _Subgraph.decode(row, ordered_nodes), sku_id, stack_or_cann_version)
    return tier.value, reason


def _probe(
    symbols: tuple[str, ...], arch: str | None, group: _Subgraph,
    sku_id: str | None, stack_or_cann_version: str | None,
) -> tuple[_Tier, str]:
    if not symbols:
        return _Tier.UNSHIPPED, ""
    registry = resolve_abi_registry()
    if arch is not None and str(arch).strip():
        norm_arch = str(arch).strip().upper()
        if norm_arch not in registry.archs:
            return _Tier.UNSHIPPED, f"non_ascend_arch:{str(arch).strip()}"
        archs: tuple[SocArch, ...] = (norm_arch,)
    else:
        legacy_order = ("A5", "A3", "A2")
        archs = (*(arch for arch in legacy_order if arch in registry.archs),
                 *sorted(registry.archs.difference(legacy_order)))
    contract = _extract_subgraph_contract(group)
    last_rejection = ""
    for sym in symbols:
        for target_arch in archs:
            entries = registry.lookup(sym, target_arch, available_only=True)
            for entry in entries:
                if (
                    entry.allowed_activations
                    and contract.act_kind not in entry.allowed_activations
                ):
                    last_rejection = f"rejected_dtype:activation={contract.act_kind}"
                    continue
                query = _build_subgraph_abi_query(
                    entry, registry.get_snapshot(target_arch), contract,
                    sku_id=sku_id, stack_or_cann_version=stack_or_cann_version,
                )
                verdict = registry.verify(query)
                if verdict.status == _Admission.SHIPPING.value:
                    return _Tier.SHIPPING, verdict.matched_entry_id or entry.abi_id
                if verdict.rejection_reason.startswith("rejected_unmerged_pr:"):
                    # Preserve the failure of the legacy proposed-track probe,
                    # which used an unsupported StackTrackSpec keyword.
                    raise TypeError("StackTrackSpec.__init__() got an unexpected keyword argument 'enabled_passes'")
                if verdict.rejection_reason:
                    last_rejection = verdict.rejection_reason
    return _Tier.UNSHIPPED, last_rejection or symbols[0]


def resolve_subgraph_fusion_status(
    declaration: _Fields, ordered_nodes: Sequence[_Fields], *, resource_bound: bool = False,
    arch: str | None = None, sku_id: str | None = None, stack_or_cann_version: str | None = None,
) -> tuple[str, _Wire]:
    """Return canonical ``(fusion_status, fusion_reason)`` via ``ProbedAbiRegistry``."""
    row = WireFields.from_tree(declaration, "declaration")
    status = row.optional("fusion_status", wire_text).text_or("")
    if status in VALID_FUSION_STATUSES:
        declared = _FusionStatus(status)
        if not resource_bound or declared is not _FusionStatus.DECOMPOSED:
            reason = row.declared("fusion_reason").value_or(JsonNull.NULL)
            if is_wire_null(reason) or not reason:
                reason = "selected_native_fusion_resource_boundary" if resource_bound else "declared_subgraph_fusion_status"
            return declared.value, reason
    group = _Subgraph.decode(row, ordered_nodes)
    tier, matched = _probe(group.symbols(), _architecture(arch, group.architectures), group, sku_id, stack_or_cann_version)
    if resource_bound or group.single_kernel or group.fused:
        if tier is _Tier.SHIPPING:
            return _FusionStatus.EXISTING.value, f"probed_abi_shipping:{matched}"
        if tier is _Tier.PROPOSED:
            return _FusionStatus.ENABLE.value, f"probed_abi_proposed:{matched}"
        return _FusionStatus.NEW_KERNEL.value, f"probed_abi_unshipped:{matched or group.role}"
    if not group.eligible:
        return _FusionStatus.DECOMPOSED.value, f"native_fusion_ineligible:{group.role}"
    if (group.role == _Role.PROLOG and group.selected) or group.role in _MULTI_OP_FUSION_ROLES:
        if tier in {_Tier.SHIPPING, _Tier.PROPOSED}:
            return _FusionStatus.ENABLE.value, f"probed_abi_eligible:{matched}"
        return _FusionStatus.NEW_KERNEL.value, f"probed_abi_unshipped:{matched or group.role}"
    return _FusionStatus.DECOMPOSED.value, f"decomposed_{len(group.members)}_member_operators"


def _is_draft_scope_op(op: LogicalOpNode) -> bool:
    rewrite = op.execution.rewrite
    return ((rewrite.present and rewrite.value.model_scope.text_or("") == StructureScope.DRAFT)
            or (op.capture.present and op.capture.value.producer_scope == StructureScope.DRAFT.value)
            or op.role == StructurePhase.DRAFT.value
            or op.speculative_role.text_or("") in {SpeculativeRole.DRAFT_STEP, SpeculativeRole.CACHE_COMMIT})


def _is_draft_node(node: _Fields) -> bool:
    row, _, meta = _operator_rows(node)
    return _draft_scope(row.optional("phase", wire_text).text_or(""), meta)


def _text(value: _Wire) -> str:
    if isinstance(value, str):
        return value
    raise TypeError(f"expected structure text, got {type(value).__name__}")


def _optional_text(value: _Wire) -> str | None:
    return None if value is None else _text(value)
