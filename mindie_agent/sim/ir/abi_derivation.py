# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Project layout-realized simulator operations onto the shared ABI contract."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import prod
from types import MappingProxyType
from typing import NotRequired, TypedDict

from mindie_agent.contracts.abi_derivation import CaptureContext, derive_captured_abi_invocation
from mindie_agent.contracts.abi_invocation import (
    AbiInvocationSpec,
    AbiScalarValue,
    AbiTensorArg,
    normalize_abi_dtype,
)
from mindie_agent.contracts.abi_registry import resolve_captured_signature
from mindie_agent.contracts.abi_signatures import (
    DEFAULT_ABI_REGISTRY,
    AbiSignatureRegistry,
    AbiSignatureTemplate,
    AbiSlotTemplate,
)
from mindie_agent.contracts.cann_op_taxonomy import classify_cann_op
from mindie_agent.contracts.ir.capability import CapabilityGap

from .bindings import ResolvedAbiCapability
from .leaf_linkage import TensorPortContract
from .leaf_specs import LeafKernelSpec
from .logical_graph import SuperKernelRegionSpec
from .op_semantics import (
    AttentionSemantics,
    CollectiveSemantics,
    LinearSemantics,
    NormPointwiseSemantics,
)
from .physical_plan import HcclCommGroup, PhysicalKernelOp, PhysicalTensorLayout
from .total_values import LookupResult, Slot

__all__ = ("ModeledAbiDerivationResult", "SuperKernelRegionSpec", "derive_modeled_abi_invocation")


@dataclass(frozen=True, slots=True)
class ModeledAbiDerivationResult:
    """A timing-free invocation and any independent simulation scope restriction."""

    invocation: AbiInvocationSpec
    capability_gap: Slot[CapabilityGap] = Slot.empty()


class _TensorDescriptor(TypedDict):
    shape: tuple[int, ...]
    dtype: str
    layout: str
    physical_shape: NotRequired[tuple[int, ...]]


def _tensor_descriptor(tensor: PhysicalTensorLayout) -> _TensorDescriptor:
    layout = tensor.storage_format.strip().upper()
    descriptor: _TensorDescriptor = {
        "shape": tensor.logical_shape,
        "dtype": tensor.dtype.value,
        "layout": "FRACTAL_NZ" if layout == "NZ" else layout,
    }
    if tensor.physical_shape != tensor.logical_shape:
        descriptor["physical_shape"] = tensor.physical_shape
    return descriptor


def _slot_names(
    slots: tuple[AbiSlotTemplate, ...],
    tensors: tuple[PhysicalTensorLayout, ...],
    ports: tuple[TensorPortContract, ...],
    names: Sequence[str],
) -> tuple[str, ...]:
    aliases = {slot.c_name: slot.name for slot in slots if slot.c_name}
    aliases.update((slot.name, slot.name) for slot in slots)
    if names:
        if len(names) != len(tensors):
            raise ValueError("explicit ABI names must match the tensor count")
        return tuple(aliases.get(name, name) for name in names)
    if len(ports) == len(tensors) and all(port.port_name in aliases for port in ports):
        return tuple(aliases[port.port_name] for port in ports)
    if all(tensor.name in aliases for tensor in tensors):
        return tuple(aliases[tensor.name] for tensor in tensors)
    return ()


def _modeled_tensor(tensor: AbiTensorArg) -> AbiTensorArg:
    return replace(
        tensor,
        provenance="modeled" if tensor.provenance == "observed" else tensor.provenance,
        list_items=tuple(_modeled_tensor(item) for item in tensor.list_items),
    )


def _typed_abi_attrs(op: PhysicalKernelOp) -> dict[str, AbiScalarValue]:
    logical = op.logical_attrs
    attrs: dict[str, AbiScalarValue] = {
        name: value.value for name, value in (
            ("transpose_a", logical.transpose_a), ("transpose_b", logical.transpose_b),
            ("bias", logical.bias), ("has_bias", logical.has_bias),
            ("out_int32", logical.out_int32), ("count", logical.count), ("group", logical.group),
            ("world_size", logical.world_size), ("sparse_mode", logical.sparse_mode),
            ("norm_weight_offset", logical.norm_weight_offset),
        ) if value.present
    }
    if logical.matrix_geometry.present:
        matrix = logical.matrix_geometry.value
        attrs.update(m=matrix.m, n=matrix.n, k=matrix.k)
    if op.semantics.present:
        match op.semantics.value:
            case LinearSemantics() as linear:
                attrs.update(
                    transpose_a=linear.transpose_a, transpose_b=linear.transpose_b,
                    bias=linear.has_bias, has_bias=linear.has_bias,
                )
            case AttentionSemantics() as attention:
                attrs.update(head_dim_v=attention.v_head_dim, softmax_scale=attention.softmax_scale)
            case NormPointwiseSemantics() as norm:
                attrs.update(
                    gamma_offset=norm.gamma_offset, norm_weight_offset=norm.gamma_offset,
                    has_bias=norm.has_norm_bias, has_weight=norm.has_weight,
                )
                if norm.eps.present:
                    attrs["epsilon"] = norm.eps.value
            case CollectiveSemantics() as collective if collective.ordered_group_ranks:
                attrs["world_size"] = len(collective.ordered_group_ranks)
    return attrs


def _leaf_attrs(
    op: PhysicalKernelOp, template: AbiSignatureTemplate, context: CaptureContext,
) -> dict[str, AbiScalarValue]:
    attrs: dict[str, AbiScalarValue] = {}
    spec = op.spec
    if spec.kind == "matrix" and min(spec.m, spec.n, spec.k) > 0:
        attrs.update(m=spec.m, n=spec.n, k=spec.k, transpose_a=spec.transpose_a,
                     transpose_b=spec.transpose_b)
    elif spec.kind == "attention":
        attrs.update(head_dim_v=spec.v_head_dim, return_softmax_lse=spec.return_lse,
                     softmax_scale=context.softmax_scale, layout_kv=spec.kv_layout)
        if spec.sequences:
            attrs.update(
                max_seqlen_q=max(q for q, _ in spec.sequences),
                max_seqlen_kv=max(kv for _, kv in spec.sequences),
            )
    elif spec.kind == "sparse_indexer":
        attrs.update(layout_query=spec.layout_query, layout_key=spec.layout_key,
                     layout_q=spec.layout_query, layout_k=spec.layout_key,
                     sparse_mode=spec.sparse_mode.value if spec.sparse_mode.present else None)
    elif spec.kind == "vector_norm" and spec.rotary.present:
        attrs.update(head_size=spec.rotary.value.head_dim, is_neox_style=not spec.rotary.value.interleaved)

    if op.hccl_group.present:
        group = op.hccl_group.value
        if group.ranks:
            attrs["world_size"] = len(group.ranks)
        attrs["group"] = group.group_id
    if template.abi_id == "HcclSend" and op.inputs:
        attrs["count"] = prod(op.inputs[0].logical_shape)
    elif template.abi_id == "HcclRecv" and op.outputs:
        attrs["count"] = prod(op.outputs[0].logical_shape)
    if len(op.outputs) == 1:
        dtype = normalize_abi_dtype(op.outputs[0].dtype)
        if dtype in {"int32", "int64"}:
            attrs["out_int32"] = dtype == "int32"

    attrs.update(_typed_abi_attrs(op))
    modeled: dict[str, AbiScalarValue] = {}
    for attr in template.attrs:
        value = attrs.get(attr.name)
        if value is not None:
            if isinstance(value, bool) and attr.name == "return_softmax_lse" and attr.value_kind == "int":
                value = int(value)
            modeled[attr.name] = value
    return modeled


def _modeled_context(op: PhysicalKernelOp, context: CaptureContext) -> CaptureContext:
    if op.semantics.present:
        match op.semantics.value:
            case AttentionSemantics() as attention:
                context = replace(
                    context, softmax_scale=attention.softmax_scale,
                    num_attention_heads=attention.q_heads_local,
                    num_key_value_heads=attention.kv_heads_local,
                    kv_lora_rank=attention.kv_lora_rank.value if attention.kv_lora_rank.present else context.kv_lora_rank,
                    qk_rope_head_dim=attention.qk_rope_dim, qk_nope_head_dim=attention.qk_nope_dim,
                )
            case NormPointwiseSemantics() as norm if norm.eps.present:
                context = replace(context, rms_norm_eps=norm.eps.value)
    spec = op.spec
    if spec.kind == "attention":
        mla = spec.mla.value if spec.mla.present else None
        return replace(
            context,
            num_attention_heads=context.num_attention_heads or spec.num_q_heads,
            num_key_value_heads=context.num_key_value_heads or spec.num_kv_heads,
            head_dim=context.head_dim or spec.head_dim,
            kv_lora_rank=context.kv_lora_rank or (mla.kv_lora_rank if mla else None),
            qk_rope_head_dim=context.qk_rope_head_dim or (mla.qk_rope_head_dim if mla else None),
            block_size=context.block_size or (spec.paged.value.page_size if spec.paged.present else None),
        )
    if spec.kind == "moe_routing":
        return replace(
            context,
            num_routed_experts=context.num_routed_experts or spec.num_experts or None,
            num_experts_per_tok=context.num_experts_per_tok or spec.top_k,
        )
    return context


def _capability_gap(op: PhysicalKernelOp, invocation: AbiInvocationSpec) -> Slot[CapabilityGap]:
    binding = op.abi_binding
    labels = (invocation.symbol, invocation.abi_id, binding.implementation_id, op.family,
              *binding.device_kernel_expansion, *binding.active_feature_flags)
    keys = tuple(re.sub(r"[^a-z0-9]", "", label.lower()) for label in labels)
    if invocation.family == "super_kernel" or any(
        label.lower().startswith("sk_") or key.startswith("superkernel")
        for label, key in zip(labels, keys, strict=True)
    ):
        feature = "SuperKernel"
        gap_id = "super_kernel_deferred_v0_2_1"
    elif any(key.startswith(("updatablegraph", "dcci", "sqcq")) for key in keys):
        feature = "UpdatableGraph/DCCI/SQ-CQ"
        gap_id = "updatable_graph_deferred_v0_2_1"
    elif any(("load3d" in key or "nddma" in key) for key in keys):
        feature = "Load3D/NDDMA"
        gap_id = "load3d_nddma_deferred_v0_2_1"
    else:
        return Slot.empty()
    return Slot.of(CapabilityGap(
        gap_id=gap_id,
        code="SIM_CAPABILITY_GAP_V021",
        gap_scope="simulation",
        stack_id="sim_core",
        stack_revision="0.2.0",
        feature_or_knob=feature,
        reason=f"Unsupported capability: {feature} is not modeled in the current simulator",
    ))


_EMPTY_ATTRS: Mapping[str, AbiScalarValue] = MappingProxyType({})
_NO_LIST_LENGTHS: Mapping[str, int] = MappingProxyType({})


_EMPTY_CONTEXT = CaptureContext()


def derive_modeled_abi_invocation(
    op: PhysicalKernelOp,
    *,
    explicit_attrs: Mapping[str, AbiScalarValue] = _EMPTY_ATTRS,
    context: CaptureContext = _EMPTY_CONTEXT,
    input_names: Sequence[str] = (),
    output_names: Sequence[str] = (),
    input_tensor_list_lengths: Mapping[str, int] | Sequence[int] = _NO_LIST_LENGTHS,
    output_tensor_list_lengths: Mapping[str, int] = _NO_LIST_LENGTHS,
    registry: AbiSignatureRegistry = DEFAULT_ABI_REGISTRY,
) -> ModeledAbiDerivationResult:
    """Bind a physical occurrence using the same registry and derivation path as captures.

    Explicit names describe supplied tensors in order. They can identify sparse slots
    and repeat a slot name for tensor-list members. Explicit attributes override leaf
    facts. Any required argument left unresolved is reported by the shared contract.
    A simulation gap blocks timing even when the ABI is catalogued.
    """
    binding = op.abi_binding
    symbol = binding.aclnn_symbol.strip() or binding.abi_id or binding.implementation_id
    symbol_template = resolve_captured_signature(registry, name=symbol, op_type=symbol)
    template = registry.get(binding.abi_id) or symbol_template
    context = _modeled_context(op, context)
    attrs = _leaf_attrs(op, template, context) if template is not None else {}
    attrs.update((key, value) for key, value in explicit_attrs.items() if value is not None)
    signature = LookupResult.miss() if template is None else LookupResult.hit(template)
    lookup_symbol = template.abi_id if template is not None and template != symbol_template else symbol
    invocation = _derive_invocation(
        op, registry, signature, symbol, lookup_symbol, context, attrs,
        input_names, output_names, input_tensor_list_lengths, output_tensor_list_lengths,
    )
    return ModeledAbiDerivationResult(invocation, _capability_gap(op, invocation))


def _derive_invocation(
    op: PhysicalKernelOp,
    registry: AbiSignatureRegistry,
    signature: LookupResult[AbiSignatureTemplate],
    symbol: str,
    lookup_symbol: str,
    context: CaptureContext,
    attrs: Mapping[str, AbiScalarValue],
    input_names: Sequence[str] = (),
    output_names: Sequence[str] = (),
    input_tensor_list_lengths: Mapping[str, int] | Sequence[int] = _NO_LIST_LENGTHS,
    output_tensor_list_lengths: Mapping[str, int] = _NO_LIST_LENGTHS,
) -> AbiInvocationSpec:
    inputs = tuple(map(_tensor_descriptor, op.inputs))
    outputs = tuple(map(_tensor_descriptor, op.outputs))
    invocation = derive_captured_abi_invocation(
        name=lookup_symbol,
        op_type=lookup_symbol,
        input_shapes=inputs,
        output_shapes=outputs,
        source_origin="modeled_sim",
        explicit_attrs=attrs,
        context=context,
        input_names=_slot_names(signature.value.inputs, op.inputs, op.input_ports, input_names) if signature.found else (),
        output_names=_slot_names(signature.value.outputs, op.outputs, op.output_ports, output_names) if signature.found else (),
        input_tensor_list_lengths=None if input_tensor_list_lengths is _NO_LIST_LENGTHS else input_tensor_list_lengths,
        output_tensor_list_lengths=None if output_tensor_list_lengths is _NO_LIST_LENGTHS else output_tensor_list_lengths,
        registry=registry,
    )
    return replace(
        invocation,
        symbol=symbol,
        family=invocation.family if signature.found else classify_cann_op(symbol, op.family).family or "unknown",
        inputs=tuple(map(_modeled_tensor, invocation.inputs)),
        outputs=tuple(map(_modeled_tensor, invocation.outputs)),
        extra_unmatched_inputs=tuple(map(_modeled_tensor, invocation.extra_unmatched_inputs)),
        extra_unmatched_outputs=tuple(map(_modeled_tensor, invocation.extra_unmatched_outputs)),
        attrs=tuple(
            replace(attr, provenance="modeled", derivation_rule="physical_kernel_op")
            if attr.provenance == "observed" else attr
            for attr in invocation.attrs
        ),
    )


_TensorKey = tuple[str, tuple[int, ...], tuple[int, ...], str, str]
_InvocationKey = tuple[
    tuple[str, str], str, tuple[_TensorKey, ...], tuple[_TensorKey, ...], CaptureContext,
    tuple[str, ...], tuple[str, ...], tuple[tuple[str, type[AbiScalarValue], AbiScalarValue], ...],
]
_Operands = tuple[
    ResolvedAbiCapability, LeafKernelSpec, tuple[PhysicalTensorLayout, ...], tuple[PhysicalTensorLayout, ...],
    tuple[TensorPortContract, ...], tuple[TensorPortContract, ...], tuple[HcclCommGroup, ...],
]


class ModeledAbiInvocationMemo:
    """Reuse timing-free invocation receipts within one replay."""

    def __init__(self) -> None:
        self._symbols: dict[
            tuple[str, str], tuple[LookupResult[AbiSignatureTemplate], str, frozenset[str], frozenset[str]],
        ] = {}
        self._invocations: dict[_InvocationKey, AbiInvocationSpec] = {}
        self._shared_operands: dict[tuple[str, tuple[int, ...]], tuple[_Operands, AbiInvocationSpec]] = {}
        self._context = CaptureContext()

    @staticmethod
    def _tensor_keys(tensors: tuple[PhysicalTensorLayout, ...], aliases: frozenset[str]) -> tuple[_TensorKey, ...]:
        # Tensor identities from unrolled layers are visible only if the ABI
        # itself accepts that name as an argument slot.
        return tuple((tensor.name if tensor.name in aliases else "", tensor.logical_shape,
                      tensor.physical_shape, tensor.dtype, tensor.storage_format) for tensor in tensors)

    def resolve(self, op: PhysicalKernelOp) -> AbiInvocationSpec:
        operands: _Operands = (
            op.abi_binding, op.spec, op.inputs, op.outputs, op.input_ports, op.output_ports, op.hccl_group.entries,
        )
        identity = op.family, (
            id(op.abi_binding), id(op.spec), id(op.inputs), id(op.outputs), id(op.input_ports), id(op.output_ports),
            *(id(group) for group in op.hccl_group.entries),
        )
        if (cached := self._shared_operands.get(identity)) is not None:
            return cached[1]
        binding = op.abi_binding
        symbol = binding.aclnn_symbol.strip() or binding.abi_id or binding.implementation_id
        registry = DEFAULT_ABI_REGISTRY
        signature_key = binding.abi_id, symbol
        if (signature := self._symbols.get(signature_key)) is None:
            symbol_template = resolve_captured_signature(registry, name=symbol, op_type=symbol)
            template = registry.get(binding.abi_id) or symbol_template
            lookup = template.abi_id if template is not None and template != symbol_template else symbol
            inputs = frozenset(name for slot in template.inputs for name in (slot.name, slot.c_name) if name) if template else frozenset()
            outputs = frozenset(name for slot in template.outputs for name in (slot.name, slot.c_name) if name) if template else frozenset()
            match = LookupResult.miss() if template is None else LookupResult.hit(template)
            self._symbols[signature_key] = signature = match, lookup, inputs, outputs
        match, lookup, inputs, outputs = signature
        context = _modeled_context(op, self._context)
        attrs = _leaf_attrs(op, match.value, context) if match.found else {}
        key = (
            signature_key, op.family, self._tensor_keys(op.inputs, inputs), self._tensor_keys(op.outputs, outputs), context,
            tuple(port.port_name for port in op.input_ports), tuple(port.port_name for port in op.output_ports),
            tuple((name, type(value), value.hex() if type(value) is float else value)
                  for name, value in attrs.items()),
        )
        invocation = self._invocations.get(key)
        if invocation is None:
            invocation = self._invocations[key] = _derive_invocation(
                op, registry, match, symbol, lookup, context, attrs,
            )
        self._shared_operands[identity] = operands, invocation
        return invocation
