# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed immutable physical identity for lowered operators.

[Role] Provide the hashable, typed grouping primitive for lowered operators
  with alpha-renamed graph references and on-demand serialization.
[Invariants] Only declared graph-reference leaves are alpha-renamed; every
  tensor shape, stride, layout, dtype, routing, cache, and state field is
  preserved verbatim.  Cross-layer loop-invariant ops hoisted to step prologue
  (e.g., ``s0.pre_forward.<name>`` without ``.l<N>.``) do not match the
  layer-indexed occurrence pattern and therefore stay invariant across all
  consumer layers without generating distinct ``0 - l`` relative offsets.
[Timeouts & Locks] O(op metadata size) pure projection; no I/O or locks.
[Side-Effect Policy] Pure immutable key construction; zero mutation.

Details:
    survive the normalization.
  * Layer-indexed state references (``kda.layer[L]`` / ``gdn.layer[L]``) and the
    integer ``stage``/``layer`` leaves of ``state_accesses`` and
    ``fused_origin_scopes`` are relative to the
    operator that owns them, for the same injective reason.  ``context_kv<L>``
    alias planes use their own declared rule instead of widening the
    occurrence pattern's capture groups.
  * Unknown metadata is retained unchanged.  An unrecognized identity-bearing
    field can only prevent deduplication; it can never cause a false merge.
  * No regular expression is applied to a serialized JSON document; the rewrite
    visits declared values and only their occurrence prefixes.
  * ``physical_key`` returns a tuple and performs no serialization;
    ``physical_signature`` is its deterministic serialization and
    ``physical_id`` its SHA-256 digest.

[Timeouts & Locks]
  Pure value transformation over one operator; no I/O.

[Side-Effect Policy]
  Reads the operator declaration and returns a new immutable value.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence, Set
from dataclasses import replace
from functools import lru_cache
from typing import TYPE_CHECKING, TypeAlias, TypeGuard

from mindie_agent.core.memo_scope import IdentityKey, _bounded_lru_cache
from mindie_agent.sim.ir.bindings import canonical_json_value
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    EMPTY_OP_QUANT_CONTRACT,
    EMPTY_OP_SHARDING_CONTRACT,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
    PhysicalCaptureDeclaration,
)
from mindie_agent.sim.ir.op_domain_contracts import EMPTY_LOGICAL_OP_ATTRIBUTES
from mindie_agent.sim.ir.op_execution_contracts import (
    EMPTY_OP_EXECUTION_CONTRACT,
    OpExecutionContract,
)
from mindie_agent.sim.ir.op_semantics import OpAlgebraicSemantics
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot

#: Version tags of the physical identity projection.
IDENTITY_VERSION = "physical-key/4"
LOGICAL_IDENTITY_VERSION = "physical-key/ssa-1"
KERNEL_IDENTITY_VERSION = "physical-key/phys-1"
#: Canonical stage-level prologue segment for hoisted cross-layer loop-invariant ops
#: (``s<stage>.pre_forward.<name>``, intentionally omitting ``.l<layer>.``).
HOISTED_PROLOGUE_PREFIX = "pre_forward."

#: Metadata keys whose values name other occurrences and must be normalized.
REFERENCE_KEYS = frozenset({
    "absorbed_source_ops", "activation_input_segments", "activation_payload_producer",
    "activation_residual_inputs", "activation_residual_outputs", "audit_trail", "binding_name",
    "collective_id", "composite_shared_subgraphs", "device_kernel_group", "folded_subgraph_key",
    "fused_from", "fused_members", "fused_origin_scopes", "fusion_boundary",
    "fusion_external_outputs", "fusion_group_key", "fusion_semantic_ids", "gdn_state_contract",
    "gdn_state_effects", "input_conversion_subgraphs", "input_ports", "input_state_version",
    "inverse_index_producer", "kda_recurrent_params", "output_port_aliases", "output_state_version",
    "primary_anchor_id", "recover_ssm_geometry", "prefix_cache_reads", "kda_state_contract",
    "kda_state_effects", "memory_accesses", "moe_init_routing", "packed_parent",
    "payload_producer", "quantizer_op", "receive_allocation", "request_input_state_versions",
    "request_output_state_versions", "reverse_of_collective", "semantic_metadata", "storage",
    "synchronization_boundary", "typed_outputs",
})
REFERENCE_PREFIXES = ("state_", "attn_res_", "structure_subgraph")
REFERENCE_SUFFIXES = ("_producer", "_consumer", "_parent")
PAIRING_ONLY_KEYS = frozenset({
    "collective_id", "reverse_of_collective", "attn_res_bank_ids", "attn_res_bank_rows",
})
STATE_ACCESS_KEY = "state_accesses"
STATE_STAGE_FIELD = "stage"
STATE_LAYER_FIELD = "layer"
NONNEGATIVE_ANCHOR_FLOOR = 0
_OCCURRENCE = re.compile(r"(?<![\w.])(?P<draft>draft(?:\d+|_prefill)\.)?s(\d+)\.l(\d+)(?=\.|$)")
_LAYER_REFERENCE = re.compile(r"(?<![\w.])(kda|gdn)\.layer\[(\d+)\]")
_CONTEXT_KV_OCCURRENCE = re.compile(r"(?<![\w])(?P<draft>draft(?:\d+|_prefill)\.)?context_kv(\d+)(?=\.|$)")
_STATE_LAYER_TOKEN = re.compile(r"(?<![\w.])layer(\d+)(?=:|$)")
ASCII = "utf-8"


def is_reference_key(key: str) -> bool:
    """True when this metadata key's value names other graph occurrences."""
    return key in REFERENCE_KEYS or key.startswith(REFERENCE_PREFIXES) or key.endswith(REFERENCE_SUFFIXES)


_REF_CACHE_MAXSIZE = 4096
_ReferenceNormalizer: TypeAlias = Callable[[str, int, int], str]
_reference_cache: Callable[[_ReferenceNormalizer], _ReferenceNormalizer] = lru_cache(maxsize=_REF_CACHE_MAXSIZE)


@_reference_cache
def _normalize_reference_cached(value: str, stage: int, layer: int) -> str:
    def _occ(m: re.Match[str]) -> str:
        draft, stage_s, layer_s = m.groups("")
        return f"{draft}s{int(stage_s) - stage}.l{int(layer_s) - layer}"

    def _lay(m: re.Match[str]) -> str:
        fam, layer_s = m.groups("")
        return f"{fam}.layer[{int(layer_s) - layer}]"

    def _ctx(m: re.Match[str]) -> str:
        draft, layer_s = m.groups("")
        return f"{draft}context_kv{int(layer_s) - layer}"

    def _tok(m: re.Match[str]) -> str:
        (layer_s,) = m.groups("")
        return f"layer{int(layer_s) - layer}"

    renamed = _OCCURRENCE.sub(_occ, value) if ".l" in value else value
    if ".layer[" in renamed:
        renamed = _LAYER_REFERENCE.sub(_lay, renamed)
    if "context_kv" in renamed:
        renamed = _CONTEXT_KV_OCCURRENCE.sub(_ctx, renamed)
    if "layer" in renamed:
        renamed = _STATE_LAYER_TOKEN.sub(_tok, renamed)
    return renamed


def normalize_reference(value: str, stage: int, layer: int) -> str:
    """Rename occurrence prefixes relative to one anchor, preserving offsets."""
    if ".l" not in value and "layer" not in value and "context_kv" not in value:
        return value
    return _normalize_reference_cached(value, int(stage), int(layer))


_GraphValue: TypeAlias = (
    "Hashable | Sequence[_GraphValue] | Mapping[str, _GraphValue] | Set[_GraphValue]"
)
_MetadataInput: TypeAlias = Mapping[str, _GraphValue] | Iterable[tuple[str, _GraphValue]] | None
_PhysicalKey: TypeAlias = tuple[Hashable, ...]
_ABSENT_SLOT_KEY = (("$slot", False),)


def _identity_field_name(item: tuple[str, Hashable]) -> str:
    return item[0]


def _relative_field_name(item: tuple[str, Hashable]) -> str:
    return item[0] if type(item[0]) is str else str(item[0])


def _normalize_mapping_entry(key: Hashable, item: _GraphValue, stage: int,
                             layer: int) -> tuple[str, Hashable]:
    """One mapping leaf: relative anchor for stage/layer ordinals."""
    name = key if type(key) is str else str(key)
    if type(item) is int and item >= NONNEGATIVE_ANCHOR_FLOOR:
        if name == STATE_STAGE_FIELD:
            return name, item - stage
        if name == STATE_LAYER_FIELD or name == "layer_index":
            return name, item - layer
    return name, normalize_graph_value(item, stage, layer)


def _graph_sequence(value: _GraphValue) -> TypeGuard[Sequence[_GraphValue]]:
    return isinstance(value, (tuple, list))


def _graph_mapping(value: _GraphValue) -> TypeGuard[Mapping[str, _GraphValue]]:
    return isinstance(value, Mapping)


def _graph_set(value: _GraphValue) -> TypeGuard[Set[_GraphValue]]:
    return isinstance(value, (set, frozenset))


def normalize_graph_value(value: _GraphValue, stage: int, layer: int) -> Hashable:
    """Recursively normalize declared reference leaves into a hashable value."""
    if type(value) is str:
        if ".l" not in value and "layer" not in value and "context_kv" not in value:
            return value
        return _normalize_reference_cached(value, stage, layer)
    kind: type = type(value)
    if kind in (int, float, bool) or value is None:
        return value
    if kind is tuple or kind is list or _graph_sequence(value):
        if TYPE_CHECKING:
            assert _graph_sequence(value)
        if len(value) == 2:
            return (normalize_graph_value(value[0], stage, layer),
                    normalize_graph_value(value[1], stage, layer))
        return tuple(normalize_graph_value(item, stage, layer) for item in value)
    if kind is dict or _graph_mapping(value):
        if TYPE_CHECKING:
            assert _graph_mapping(value)
        if not value:
            return ()
        if kind is dict and len(value) == 1:
            if value.get("$slot") is False:
                return _ABSENT_SLOT_KEY
            key, item = next(iter(value.items()))
            return (_normalize_mapping_entry(key, item, stage, layer),)
        return tuple(sorted(
            (_normalize_mapping_entry(key, item, stage, layer) for key, item in value.items()),
            key=_identity_field_name,
        ))
    if kind is set or kind is frozenset or _graph_set(value):
        if TYPE_CHECKING:
            assert _graph_set(value)
        return frozenset(normalize_graph_value(item, stage, layer) for item in value)
    if isinstance(value, str):
        return normalize_reference(value, stage, layer)
    if isinstance(value, Hashable):
        return value
    raise TypeError(f"graph_value_not_hashable:{type(value).__name__}")


def _relative_state_accesses(value: _GraphValue, stage: int, layer: int) -> Hashable:
    """Normalize the integer stage/layer leaves of declared state accesses."""
    kind: type = type(value)
    if kind is not tuple and kind is not list and not _graph_sequence(value):
        return normalize_graph_value(value, stage, layer)
    entries: list[Hashable] = []
    if TYPE_CHECKING:
        assert _graph_sequence(value)
    values: Sequence[_GraphValue] = value
    for item in values:
        ikind: type = type(item)
        if ikind is not dict and not isinstance(item, Mapping):
            entries.append(normalize_graph_value(item, stage, layer))
            continue
        pairs: list[tuple[str, Hashable]] = []
        if TYPE_CHECKING:
            assert isinstance(item, Mapping)
        fields: Mapping[str, _GraphValue] = item
        anchors = {STATE_STAGE_FIELD: stage, STATE_LAYER_FIELD: layer}
        for key, leaf in fields.items():
            anchor = anchors.get(key)
            if anchor is not None and isinstance(leaf, int) and not isinstance(leaf, bool):
                pairs.append((key, int(leaf) - anchor))
            else:
                pairs.append((key, normalize_graph_value(leaf, stage, layer)))
        pairs.sort(key=_relative_field_name)
        entries.append(tuple(pairs))
    return tuple(entries)


def _normalized_metadata(declarations: _MetadataInput, stage: int, layer: int) -> _PhysicalKey:
    """Hashable occurrence-relative projection of one operator's metadata."""
    stage_i = int(stage)
    layer_i = int(layer)
    items: Iterable[tuple[str, _GraphValue]]
    if type(declarations) is dict or isinstance(declarations, Mapping):
        items = declarations.items()
    else:
        rows: Iterable[tuple[str, _GraphValue]] = declarations or ()
        items = rows if type(declarations) is tuple else tuple(rows)
    normalized = []
    for key, value in items:
        name = key if type(key) is str else str(key)
        if name in PAIRING_ONLY_KEYS:
            continue
        if name == STATE_ACCESS_KEY or name == "fused_origin_scopes":
            normalized.append((name, _relative_state_accesses(value, stage_i, layer_i)))
        elif is_reference_key(name):
            normalized.append((name, normalize_graph_value(value, stage_i, layer_i)))
        else:
            normalized.append((name, _hashable(value)))
    normalized.sort(key=_identity_field_name)
    return tuple(normalized)


def _hashable(value: _GraphValue) -> Hashable:
    """Non-reference leaf projection; preserves value, only makes it hashable."""
    kind: type = type(value)
    if kind in (str, int, float, bool) or value is None:
        return value
    if kind is tuple or kind is list or _graph_sequence(value):
        if TYPE_CHECKING:
            assert _graph_sequence(value)
        return tuple(_hashable(item) for item in value)
    if kind is dict or _graph_mapping(value):
        if TYPE_CHECKING:
            assert _graph_mapping(value)
        if not value:
            return ()
        return tuple(sorted(
            ((key if type(key) is str else str(key), _hashable(item)) for key, item in value.items()),
            key=_identity_field_name,
        ))
    if kind is set or kind is frozenset or _graph_set(value):
        if TYPE_CHECKING:
            assert _graph_set(value)
        return frozenset(_hashable(item) for item in value)
    if isinstance(value, Hashable):
        return value
    raise TypeError(f"graph_value_not_hashable:{type(value).__name__}")


_METADATA_MEMO_LIMIT = 512


def operator_metadata_key(metadata: _MetadataInput, stage: int, layer: int) -> _PhysicalKey:
    """Canonical hashable projection of one operator's metadata."""
    if isinstance(metadata, tuple):
        return _cached_metadata_key(IdentityKey(metadata), stage, layer)
    return _normalized_metadata(metadata, stage, layer)


@_bounded_lru_cache(maxsize=_METADATA_MEMO_LIMIT)
def _cached_metadata_key(
    metadata: IdentityKey[tuple[tuple[str, _GraphValue], ...]], stage: int, layer: int,
) -> _PhysicalKey:
    return _normalized_metadata(metadata.value, stage, layer)


def _canonical_scalar(value: float) -> float:
    """Normalize integral floats to exact int without losing >53-bit int precision."""
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return value


_PHYSICAL_KEY_MEMO_LIMIT = 512
_ProgramOp: TypeAlias = LogicalOpNode | PhysicalKernelOp
_CACHEABLE_OP_TYPES = (LogicalOpNode, PhysicalKernelOp)


def _contract_key_from_parts(
    stage: int,
    layer: int,
    semantics: Slot[OpAlgebraicSemantics],
    ports: OpPortContract,
    quant: OpQuantContract,
    sharding: OpShardingContract,
    execution: OpExecutionContract,
    capture: Slot[PhysicalCaptureDeclaration],
) -> _PhysicalKey:
    if sharding.collective_id.present or sharding.reverse_of_collective.present:
        sharding = replace(sharding, collective_id=EMPTY_SLOT, reverse_of_collective=EMPTY_SLOT)
    sections = (
        ("semantics", semantics, EMPTY_SLOT),
        ("ports", ports, EMPTY_OP_PORT_CONTRACT),
        ("quant", quant, EMPTY_OP_QUANT_CONTRACT),
        ("sharding", sharding, EMPTY_OP_SHARDING_CONTRACT),
        ("execution", execution, EMPTY_OP_EXECUTION_CONTRACT),
    )
    key = [
        (name, normalize_graph_value(canonical_json_value(value), stage, layer))
        for name, value, empty in sections if value != empty
    ]
    if capture.present:
        declaration = capture.value
        if declaration.layer.present:
            declaration = replace(declaration, layer=Slot.of(declaration.layer.value - layer))
        key.append(("capture", normalize_graph_value(canonical_json_value(declaration), stage, layer)))
    return tuple(key)


def _kernel_contract_key(op: PhysicalKernelOp) -> _PhysicalKey:
    stage = op.occurrence_key[1]
    sections = (
        ("semantics", op.semantics, EMPTY_SLOT),
        ("logical_attrs", op.logical_attrs, EMPTY_LOGICAL_OP_ATTRIBUTES),
        ("hccl_group", op.hccl_group, EMPTY_SLOT),
        ("stream_overlap", op.stream_overlap, EMPTY_SLOT),
        ("capture_eligibility", op.capture_eligibility, EMPTY_SLOT),
        ("fused_expert_geometry", op.fused_expert_geometry, EMPTY_SLOT),
        ("floating_transpose_precision", op.floating_transpose_precision, EMPTY_SLOT),
    )
    return tuple(
        (name, normalize_graph_value(canonical_json_value(value), stage, 0))
        for name, value, empty in sections if value != empty
    )


def operator_contract_key(op: _ProgramOp) -> _PhysicalKey:
    """Occurrence-relative identity of the typed operator contracts."""
    if type(op) in _CACHEABLE_OP_TYPES:
        return _cached_operator_contract_key(IdentityKey(op))
    return _operator_contract_key(op)


@_bounded_lru_cache(maxsize=_PHYSICAL_KEY_MEMO_LIMIT)
def _cached_operator_contract_key(op: IdentityKey[_ProgramOp]) -> _PhysicalKey:
    return _operator_contract_key(op.value)


def _operator_contract_key(op: _ProgramOp) -> _PhysicalKey:
    if isinstance(op, PhysicalKernelOp):
        return _kernel_contract_key(op)
    return _contract_key_from_parts(
        op.stage, op.layer_idx, op.semantics, op.ports, op.quant, op.sharding, op.execution, op.capture,
    )


def physical_key(op: _ProgramOp) -> tuple[Hashable, ...]:
    """Typed immutable physical identity of one operator occurrence."""
    if type(op) in _CACHEABLE_OP_TYPES:
        return _cached_physical_key(IdentityKey(op))
    return _physical_key(op)


@_bounded_lru_cache(maxsize=_PHYSICAL_KEY_MEMO_LIMIT)
def _cached_physical_key(op: IdentityKey[_ProgramOp]) -> _PhysicalKey:
    return _physical_key(op.value)


def _logical_physical_key(node: LogicalOpNode) -> _PhysicalKey:
    key: list[Hashable] = [
        LOGICAL_IDENTITY_VERSION, node.semantic_kind, node.role, node.quant_role,
        tuple((s.name, s.shape, s.dtype.value, s.logical_bytes) for s in node.logical_inputs),
        tuple((s.name, s.shape, s.dtype.value, s.logical_bytes) for s in node.logical_outputs),
    ]
    if node.source_boundary:
        key.append(("source_boundary", node.source_boundary))
    if node.is_component_exit:
        key.append(("is_component_exit", True))
    if node.published_call_output_port.present:
        key.append(("published_call_output_port", node.published_call_output_port.value))
    if node.logical_attrs != EMPTY_LOGICAL_OP_ATTRIBUTES:
        key.append(("logical_attrs", normalize_graph_value(canonical_json_value(node.logical_attrs), node.stage, node.layer_idx)))
    if node.speculative_role.present:
        key.append(("speculative_role", node.speculative_role.value))
    if node.kv_pointwise_kind.present:
        key.append(("kv_pointwise_kind", node.kv_pointwise_kind.value))
    if node.contraction_members:
        key.append(("contraction_members", tuple(_logical_physical_key(m) for m in node.contraction_members)))
    key.extend(_operator_contract_key(node))
    return tuple(key)


def _kernel_physical_key(op: PhysicalKernelOp) -> _PhysicalKey:
    stage = op.occurrence_key[1]
    key: list[Hashable] = [
        KERNEL_IDENTITY_VERSION, op.family, _hashable(canonical_json_value(op.abi_binding)),
        tuple((t.name, t.logical_shape, t.physical_shape, t.storage_format, t.dtype.value,
               t.payload_bytes, t.physical_bytes, t.scale_bytes) for t in op.inputs),
        tuple((t.name, t.logical_shape, t.physical_shape, t.storage_format, t.dtype.value,
               t.payload_bytes, t.physical_bytes, t.scale_bytes) for t in op.outputs),
        normalize_graph_value(canonical_json_value(op.spec), stage, 0),
        op.workspace_bytes, op.capture_mode, op.implicit_weight_scale_bytes,
        op.fused_expert_compute_dtypes, _canonical_scalar(op.matrix_epilogue_ops_per_element),
    ]
    if op.input_ports:
        key.append(("input_ports", normalize_graph_value(canonical_json_value(op.input_ports), stage, 0)))
    if op.output_ports:
        key.append(("output_ports", normalize_graph_value(canonical_json_value(op.output_ports), stage, 0)))
    if op.region_members:
        key.append(("region_members", tuple(_kernel_physical_key(m) for m in op.region_members)))
    key.extend(_kernel_contract_key(op))
    return tuple(key)


def _physical_key(op: _ProgramOp) -> _PhysicalKey:
    return _logical_physical_key(op) if isinstance(op, LogicalOpNode) else _kernel_physical_key(op)


def canonical_json(key: _GraphValue) -> str:
    return json.dumps(key, sort_keys=True, separators=(",", ":"), default=repr, ensure_ascii=False, allow_nan=False)


_SIGNATURE_MEMO_LIMIT = 512


def physical_signature(op: _ProgramOp) -> str:
    """Deterministic serialization of the physical key."""
    return _cached_signature(IdentityKey(op)) if type(op) in _CACHEABLE_OP_TYPES else canonical_json(physical_key(op))


@_bounded_lru_cache(maxsize=_SIGNATURE_MEMO_LIMIT)
def _cached_signature(op: IdentityKey[_ProgramOp]) -> str:
    return canonical_json(_cached_physical_key(op))


def physical_id(op: _ProgramOp) -> str:
    """Stable digest of the serialized physical key."""
    return hashlib.sha256(physical_signature(op).encode(ASCII)).hexdigest()
