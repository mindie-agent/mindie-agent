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
from typing import TYPE_CHECKING, Protocol, TypeAlias, TypeGuard, runtime_checkable

from mindie_agent.core.memo_scope import IdentityKey, _bounded_lru_cache
from mindie_agent.sim.ir.bindings import canonical_json_value
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    EMPTY_OP_QUANT_CONTRACT,
    EMPTY_OP_SHARDING_CONTRACT,
)
from mindie_agent.sim.ir.op_execution_contracts import EMPTY_OP_EXECUTION_CONTRACT
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.operators import OpSpec

#: Version tag of the physical identity projection.
IDENTITY_VERSION = "physical-key/4"
#: Canonical stage-level prologue segment for hoisted cross-layer loop-invariant ops
#: (``s<stage>.pre_forward.<name>``, intentionally omitting ``.l<layer>.``).
HOISTED_PROLOGUE_PREFIX = "pre_forward."

#: Metadata keys whose values name other occurrences and must be normalized.
REFERENCE_KEYS = frozenset({
    "absorbed_source_ops",
    "activation_input_segments",
    "activation_payload_producer",
    "activation_residual_inputs",
    "activation_residual_outputs",
    "audit_trail",
    "binding_name",
    "collective_id",
    "composite_shared_subgraphs",
    "device_kernel_group",
    "folded_subgraph_key",
    "fused_from",
    "fused_members",
    "fused_origin_scopes",
    "fusion_boundary",
    "fusion_external_outputs",
    "fusion_group_key",
    "fusion_semantic_ids",
    "gdn_state_contract",
    "gdn_state_effects",
    "input_conversion_subgraphs",
    "input_ports",
    "input_state_version",
    "inverse_index_producer",
    "kda_recurrent_params",
    "output_port_aliases",
    "output_state_version",
    "primary_anchor_id",
    "recover_ssm_geometry",
    "prefix_cache_reads",
    "kda_state_contract",
    "kda_state_effects",
    "memory_accesses",
    "moe_init_routing",
    "packed_parent",
    "payload_producer",
    "quantizer_op",
    "receive_allocation",
    "request_input_state_versions",
    "request_output_state_versions",
    "reverse_of_collective",
    "semantic_metadata",
    "storage",
    "synchronization_boundary",
    "typed_outputs",
})

#: Prefix families that describe occurrence ownership or state effects.
REFERENCE_PREFIXES = ("state_", "attn_res_", "structure_subgraph")

#: Suffix families whose value names the producer occurrence.
REFERENCE_SUFFIXES = ("_producer", "_consumer", "_parent")

#: Instance pairing ids: they name one collective or bank-slot provenance occurrence, not its work.
PAIRING_ONLY_KEYS = frozenset({
    "collective_id",
    "reverse_of_collective",
    "attn_res_bank_ids",
    "attn_res_bank_rows",
})

#: Metadata leaves carrying an absolute stage/layer pair to be made relative.
STATE_ACCESS_KEY = "state_accesses"
STATE_STAGE_FIELD = "stage"
STATE_LAYER_FIELD = "layer"

#: Reference mappings store absolute non-negative layer/stage anchors (for
#: example ``fused_origin_scopes`` as ``("layer", 15)``).  They are made
#: relative to the owning occurrence so corresponding operators in different
#: layers compare equal instead of producing one recipe per layer.
NONNEGATIVE_ANCHOR_FLOOR = 0

_STAGE_GROUP = 2
_LAYER_GROUP = 3
_LAYER_REFERENCE_GROUP = 2
_STATE_FAMILY_GROUP = 1
_CONTEXT_KV_GROUP = 2
_STATE_LAYER_TOKEN_GROUP = 1
_OCCURRENCE = re.compile(
    r"(?<![\w.])(?P<draft>draft(?:\d+|_prefill)\.)?s(\d+)\.l(\d+)(?=\.|$)")
_LAYER_REFERENCE = re.compile(r"(?<![\w.])(kda|gdn)\.layer\[(\d+)\]")
#: Draft/shared context-KV plane names carry the layer whose cache they alias.
#: They are occurrence-relative like ``s<stage>.l<layer>`` but their ordinal is
#: a bare ``context_kv<layer>`` token, so they need their own rewriting rule
#: (``_OCCURRENCE``'s capture groups stay untouched).
_CONTEXT_KV_OCCURRENCE = re.compile(
    r"(?<![\w])(?P<draft>draft(?:\d+|_prefill)\.)?context_kv(\d+)(?=\.|$)")
_STATE_LAYER_TOKEN = re.compile(r"(?<![\w.])layer(\d+)(?=:|$)")

#: Identity field order.  A stable declaration, not a per-call inspection.
IDENTITY_FIELDS = (
    "family", "phase", "semantic_shape", "local_shape", "padded_shape",
    "launch_shape", "flops", "hbm_bytes", "mte2_bytes", "mte3_bytes",
    "vector_ops", "link_bytes", "link_scope", "recipe", "coverage", "dtype",
    "layout",
)
_SCALAR_WORK_FIELDS = frozenset({
    "flops", "hbm_bytes", "mte2_bytes", "mte3_bytes", "vector_ops", "link_bytes",
})
OPTIONAL_IDENTITY_FIELDS = ("returns", "source_boundary")
OPTIONAL_STRUCTURED_IDENTITY_FIELDS = (
    "precision_abi", "kernel_binding", "owner_schedule",
)
ASCII = "utf-8"


def is_reference_key(key: str) -> bool:
    """True when this metadata key's value names other graph occurrences."""
    if key in REFERENCE_KEYS:
        return True
    if key.startswith(REFERENCE_PREFIXES):
        return True
    return key.endswith(REFERENCE_SUFFIXES)


_REF_CACHE_MAXSIZE = 4096


_ReferenceNormalizer: TypeAlias = Callable[[str, int, int], str]
_reference_cache: Callable[[_ReferenceNormalizer], _ReferenceNormalizer] = lru_cache(
    maxsize=_REF_CACHE_MAXSIZE,
)


@_reference_cache
def _normalize_reference_cached(value: str, stage: int, layer: int) -> str:
    renamed = value
    if ".l" in renamed:
        def occurrence(m: re.Match[str]) -> str:
            return (f"{m.group('draft') or ''}s{int(m.group(_STAGE_GROUP)) - stage}"
                    f".l{int(m.group(_LAYER_GROUP)) - layer}")

        renamed = _OCCURRENCE.sub(occurrence, renamed)
    if ".layer[" in renamed:
        def layer_reference(m: re.Match[str]) -> str:
            return (f"{m.group(_STATE_FAMILY_GROUP)}.layer["
                    f"{int(m.group(_LAYER_REFERENCE_GROUP)) - layer}]")

        renamed = _LAYER_REFERENCE.sub(layer_reference, renamed)
    if "context_kv" in renamed:
        def context_kv(m: re.Match[str]) -> str:
            return (f"{m.group('draft') or ''}context_kv"
                    f"{int(m.group(_CONTEXT_KV_GROUP)) - layer}")

        renamed = _CONTEXT_KV_OCCURRENCE.sub(context_kv, renamed)
    if "layer" in renamed:
        def layer_token(m: re.Match[str]) -> str:
            return f"layer{int(m.group(_STATE_LAYER_TOKEN_GROUP)) - layer}"

        renamed = _STATE_LAYER_TOKEN.sub(layer_token, renamed)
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


@runtime_checkable
class _StructuredIdentity(Protocol):
    def to_dict(self) -> Mapping[str, _GraphValue]: ...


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
    if type(value) is int or type(value) is float or type(value) is bool or value is None:
        return value
    kind: type = type(value)
    if kind is tuple or kind is list:
        if TYPE_CHECKING:
            assert _graph_sequence(value)
        sequence: Sequence[_GraphValue] = value
        if len(sequence) == 2:
            return (normalize_graph_value(sequence[0], stage, layer),
                    normalize_graph_value(sequence[1], stage, layer))
        return tuple(normalize_graph_value(item, stage, layer) for item in sequence)
    if kind is dict:
        if TYPE_CHECKING:
            assert _graph_mapping(value)
        if not value:
            return ()
        if len(value) == 1:
            if value.get("$slot") is False:
                return _ABSENT_SLOT_KEY
            key, item = next(iter(value.items()))
            return (_normalize_mapping_entry(key, item, stage, layer),)
        pairs: Iterable[tuple[str, _GraphValue]] = value.items()
        return tuple(sorted(
            (_normalize_mapping_entry(key, item, stage, layer)
             for key, item in pairs),
            key=_identity_field_name))
    if kind is set or kind is frozenset:
        if TYPE_CHECKING:
            assert _graph_set(value)
        members: Set[_GraphValue] = value
        return frozenset(normalize_graph_value(item, stage, layer)
                         for item in members)
    if isinstance(value, str):
        return normalize_reference(value, stage, layer)
    if _graph_mapping(value):
        mapping_pairs: Iterable[tuple[str, _GraphValue]] = value.items()
        return tuple(sorted(
            (_normalize_mapping_entry(key, item, stage, layer)
             for key, item in mapping_pairs),
            key=_identity_field_name))
    if _graph_sequence(value):
        items: Sequence[_GraphValue] = value
        return tuple(normalize_graph_value(item, stage, layer) for item in items)
    if _graph_set(value):
        elements: Set[_GraphValue] = value
        return frozenset(normalize_graph_value(item, stage, layer)
                         for item in elements)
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
    if type(value) is str or type(value) is int or type(value) is float or type(value) is bool or value is None:
        return value
    kind: type = type(value)
    if kind is tuple or kind is list:
        if TYPE_CHECKING:
            assert _graph_sequence(value)
        sequence: Sequence[_GraphValue] = value
        return tuple(_hashable(item) for item in sequence)
    if kind is dict:
        if TYPE_CHECKING:
            assert _graph_mapping(value)
        if not value:
            return ()
        pairs: Iterable[tuple[str, _GraphValue]] = value.items()
        return tuple(sorted(((key if type(key) is str else str(key), _hashable(item))
                             for key, item in pairs),
                            key=_identity_field_name))
    if kind is set or kind is frozenset:
        if TYPE_CHECKING:
            assert _graph_set(value)
        members: Set[_GraphValue] = value
        return frozenset(_hashable(item) for item in members)
    if _graph_mapping(value):
        return tuple(sorted(((str(key), _hashable(item))
                             for key, item in value.items()),
                            key=_identity_field_name))
    if _graph_sequence(value):
        items: Sequence[_GraphValue] = value
        return tuple(_hashable(item) for item in items)
    if _graph_set(value):
        elements: Set[_GraphValue] = value
        return frozenset(_hashable(item) for item in elements)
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


def operator_contract_key(op: OpSpec) -> _PhysicalKey:
    """Occurrence-relative identity of the typed operator contracts."""
    if type(op) is OpSpec:
        return _cached_operator_contract_key(IdentityKey(op))
    return _operator_contract_key(op)


@_bounded_lru_cache(maxsize=_PHYSICAL_KEY_MEMO_LIMIT)
def _cached_operator_contract_key(op: IdentityKey[OpSpec]) -> _PhysicalKey:
    return _operator_contract_key(op.value)


def _operator_contract_key(op: OpSpec) -> _PhysicalKey:
    capture = op.capture
    sharding = op.sharding
    if sharding.collective_id.present or sharding.reverse_of_collective.present:
        sharding = replace(sharding, collective_id=EMPTY_SLOT, reverse_of_collective=EMPTY_SLOT)
    sections = (
        ("semantics", op.semantics, EMPTY_SLOT),
        ("ports", op.ports, EMPTY_OP_PORT_CONTRACT),
        ("quant", op.quant, EMPTY_OP_QUANT_CONTRACT),
        ("sharding", sharding, EMPTY_OP_SHARDING_CONTRACT),
        ("execution", op.execution, EMPTY_OP_EXECUTION_CONTRACT),
    )
    key = [
        (name, normalize_graph_value(canonical_json_value(value), op.stage, op.layer))
        for name, value, empty in sections if value != empty
    ]
    if capture.present:
        declaration = capture.value
        if declaration.layer.present:
            declaration = replace(declaration, layer=Slot.of(declaration.layer.value - op.layer))
        key.append(("capture", normalize_graph_value(canonical_json_value(declaration), op.stage, op.layer)))
    return tuple(key)


def physical_key(op: OpSpec) -> tuple[Hashable, ...]:
    """Typed immutable physical identity of one operator occurrence.

    ``OpSpec`` is frozen: its declared work and implementation cannot change
    for the lifetime of the instance. A bounded identity memo retains the
    instance alongside its key to prevent hits after object ID reuse.
    """
    if type(op) is OpSpec:
        return _cached_physical_key(IdentityKey(op))
    return _physical_key(op)


@_bounded_lru_cache(maxsize=_PHYSICAL_KEY_MEMO_LIMIT)
def _cached_physical_key(op: IdentityKey[OpSpec]) -> _PhysicalKey:
    return _physical_key(op.value)


def _physical_key(op: OpSpec) -> _PhysicalKey:
    key: list[Hashable] = [
        IDENTITY_VERSION,
        op.family, op.phase, op.semantic_shape, op.local_shape, op.padded_shape,
        op.launch_shape, _canonical_scalar(op.flops), _canonical_scalar(op.hbm_bytes),
        _canonical_scalar(op.mte2_bytes), _canonical_scalar(op.mte3_bytes),
        _canonical_scalar(op.vector_ops), _canonical_scalar(op.link_bytes),
        op.link_scope, op.recipe, op.coverage, op.dtype, op.layout,
    ]
    for field, value in (("returns", op.returns), ("source_boundary", op.source_boundary)):
        if value:
            key.append((field, value))
    matrix = tuple((row.dtype.value, row.flops) for row in op.matrix_flops_typed) or op.matrix_flops
    if matrix:
        key.append(("matrix_flops", tuple(sorted(
            (str(name), _canonical_scalar(value))
            for name, value in matrix))))
    precisions = tuple((row.port.value, row.dtype.value) for row in op.port_precision_reqs)
    if precisions:
        key.append(("logical_precision_reqs", tuple(sorted(
            (str(name), str(value)) for name, value in precisions))))
    for field, structured in (
        ("precision_abi", op.precision_abi),
        ("kernel_binding", op.kernel_binding),
        ("owner_schedule", op.owner_schedule),
    ):
        if structured.present:
            record = structured.value
            payload = record.to_dict() if isinstance(record, _StructuredIdentity) else canonical_json_value(record)
            key.append((field, _hashable(payload)))
    key.extend(operator_contract_key(op))
    return tuple(key)

def canonical_json(key: _GraphValue) -> str:
    return json.dumps(key, sort_keys=True, separators=(",", ":"), default=repr,
                      ensure_ascii=False, allow_nan=False)


_SIGNATURE_MEMO_LIMIT = 512


def physical_signature(op: OpSpec) -> str:
    """Deterministic serialization of the physical key.

    The bounded identity memo retains each occurrence alongside its signature.
    """
    if type(op) is OpSpec:
        return _cached_signature(IdentityKey(op))
    return canonical_json(physical_key(op))


@_bounded_lru_cache(maxsize=_SIGNATURE_MEMO_LIMIT)
def _cached_signature(op: IdentityKey[OpSpec]) -> str:
    return canonical_json(_cached_physical_key(op))


def physical_id(op: OpSpec) -> str:
    """Stable digest of the serialized physical key."""
    return hashlib.sha256(physical_signature(op).encode(ASCII)).hexdigest()
