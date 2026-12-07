# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Declared native correspondences over existing semantic operator groups.

[Role] Retain fusion membership, scope and evidence at the composing builder,
  resolving portable ``SourceRef`` provenance via ``ProbedAbiRegistry``.
[Invariants] Declarations use model/runtime geometry, never captured shapes.
  A group adds no execution node, work or measured duration. Zero hardcoded
  model-name source tables (AG014).
[Timeouts & Locks] Finite layer metadata updates; cached read-only ABI lookup;
  no locks.
[Side-Effect Policy] Replaces records in the caller-owned operator list.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Protocol

from mindie_agent.sim.backends.abi_registry import default_abi_dir
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import CanonicalValueEncoder, NodeId, PortName
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeSelection,
    StructureMembership,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import NativeAttentionContract
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.stack import STACK_HOOKS, StackValue

if TYPE_CHECKING:
    from collections.abc import MutableSequence

    from mindie_agent.sim.schema.operators import OpSpec

_DEFAULT_SOURCE = SourceRef("vllm-project/vllm-ascend", "", "", "")
_ABI_ARCH_SEARCH_ORDER = ("A5", "A3", "A2")



@dataclass(frozen=True, slots=True)
class _PackedCacheDeclaration:
    layout: str
    latent_dtype: str
    rope_dtype: str
    scale_dtype: str
    group_size: int
    payload_bytes: int
    rope_bytes: int
    scale_bytes: int
    row_bytes: int
    cache_mode: str
    kv_cache_quant_mode: int
    ckvkr_repo_mode: int
    quant_scale_repo_mode: int

    @classmethod
    def from_fields(cls, fields: Mapping[str, StackValue]) -> _PackedCacheDeclaration:
        def text(name: str) -> str:
            value = fields.get(name)
            if not isinstance(value, str):
                raise ModelingError(f"native_mla_packed_cache_text_required:{name}")
            return value

        def integer(name: str) -> int:
            value = fields.get(name)
            if type(value) is not int:
                raise ModelingError(f"native_mla_packed_cache_integer_required:{name}")
            return value

        return cls(
            text("layout"), text("latent_dtype"), text("rope_dtype"), text("scale_dtype"),
            integer("group_size"), integer("payload_bytes"), integer("rope_bytes"),
            integer("scale_bytes"), integer("row_bytes"), text("cache_mode"),
            integer("kv_cache_quant_mode"), integer("ckvkr_repo_mode"), integer("quant_scale_repo_mode"),
        )

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "layout": encode(self.layout), "latent_dtype": encode(self.latent_dtype),
            "rope_dtype": encode(self.rope_dtype), "scale_dtype": encode(self.scale_dtype),
            "group_size": encode(self.group_size), "payload_bytes": encode(self.payload_bytes),
            "rope_bytes": encode(self.rope_bytes), "scale_bytes": encode(self.scale_bytes),
            "row_bytes": encode(self.row_bytes), "cache_mode": encode(self.cache_mode),
            "kv_cache_quant_mode": encode(self.kv_cache_quant_mode),
            "ckvkr_repo_mode": encode(self.ckvkr_repo_mode),
            "quant_scale_repo_mode": encode(self.quant_scale_repo_mode),
        }

    def to_dict(self) -> JsonObject:
        return {
            **self.canonical_fields(project_json),
            "component_offsets": {"latent": 0, "rope": self.payload_bytes,
                                  "scales": self.payload_bytes + self.rope_bytes},
        }

@dataclass(frozen=True, slots=True)
class _MlaPrologView:
    latent_rank: int
    rope_width: int
    token_dtype: str
    cache_dtype: str
    projection_weight_dtypes: tuple[str, ...]
    absorbed_weight_dtype: str
    norm_dtype: str
    query_norm_dtype: str
    packed: bool
    call: Slot[NativeAttentionContract] = EMPTY_SLOT
    packed_cache: Slot[_PackedCacheDeclaration] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "latent_rank": encode(self.latent_rank), "rope_width": encode(self.rope_width),
            "token_dtype": encode(self.token_dtype), "cache_dtype": encode(self.cache_dtype),
            "projection_weight_dtypes": encode(self.projection_weight_dtypes),
            "absorbed_weight_dtype": encode(self.absorbed_weight_dtype), "norm_dtype": encode(self.norm_dtype),
            "query_norm_dtype": encode(self.query_norm_dtype), "packed": encode(self.packed),
            "call": encode(self.call), "packed_cache": encode(self.packed_cache),
        }


@dataclass(frozen=True, slots=True)
class _DeclaredSubgraph(StructureMembership):
    entry_ids: tuple[NodeId, ...] = ()
    outputs: tuple[TensorGeometry, ...] = ()
    selection: Slot[NativeSelection] = EMPTY_SLOT
    source: Slot[DeclarationSource] = EMPTY_SLOT
    mla_prolog: Slot[_MlaPrologView] = EMPTY_SLOT
    native_fusion_eligible: bool = True

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            **StructureMembership.canonical_fields(self, encode),
            "entry_ids": encode(self.entry_ids), "outputs": encode(self.outputs),
            "selection": encode(self.selection), "source": encode(self.source),
            "mla_prolog": encode(self.mla_prolog), "native_fusion_eligible": self.native_fusion_eligible,
        }


def group_wire_fields(group: StructureMembership, anchor: OpSpec) -> JsonObject:
    """Render membership and declared group evidence for structure consumers."""
    fields: JsonObject = {
        "key": group.key, "role": group.role.text_or(""), "family": group.kind.text_or(""),
        "anchor": anchor.op_id, "op_ids": [member.value for member in group.member_ids],
        "implementation": {}, "tensor_view": {}, "native_fusion_eligible": False,
    }
    if not isinstance(group, _DeclaredSubgraph):
        return fields
    fields["entry_op_ids"] = [member.value for member in group.entry_ids]
    fields["native_fusion_eligible"] = group.native_fusion_eligible
    if group.selection.present:
        selection = group.selection.value
        fields["implementation"] = {
            "native_kind": selection.implementation, "selection": selection.wire_fields(project_json),
        }
        fields["fusion_status"] = selection.selector_label
        fields["fusion_reason"] = selection.reason
    if group.source.present:
        source = group.source.value
        fields["source"] = {
            "repository": source.repository, "revision": source.revision, "relative_path": source.path,
            "symbol": source.symbol, "source_sha256": source.sha256,
        }
    view: JsonObject = {}
    if group.outputs:
        view["output_shapes"] = {output.port.value: project_json(output.shape) for output in group.outputs}
    if group.mla_prolog.present:
        mla = group.mla_prolog.value
        view.update(mla.canonical_fields(project_json))
        view.pop("packed_cache")
        if mla.packed_cache.present:
            view["packed_cache"] = mla.packed_cache.value.to_dict()
    fields["tensor_view"] = view
    return fields


def declared_group_outputs(group: StructureMembership) -> tuple[TensorGeometry, ...]:
    """Return the tensor geometry owned by the source group."""
    return group.outputs if isinstance(group, _DeclaredSubgraph) else ()


def declared_mla_prolog(group: StructureMembership) -> Slot[_MlaPrologView]:
    return group.mla_prolog if isinstance(group, _DeclaredSubgraph) else EMPTY_SLOT


def _mla_prolog_view(fields: Mapping[str, StackValue], call: Slot[NativeAttentionContract]) -> _MlaPrologView:
    latent = fields.get("latent_rank")
    rope = fields.get("rope_width")
    dtypes = fields.get("projection_weight_dtypes")
    if type(latent) is not int or type(rope) is not int or not isinstance(dtypes, (tuple, list)):
        raise ValueError("native_mla_prolog_group_geometry_required")
    raw_cache = fields.get("packed_cache")
    packed = Slot.of(_PackedCacheDeclaration.from_fields(raw_cache)) if isinstance(raw_cache, Mapping) else EMPTY_SLOT
    return _MlaPrologView(
        latent, rope, str(fields.get("token_dtype") or ""), str(fields.get("cache_dtype") or ""),
        tuple(str(dtype) for dtype in dtypes), str(fields.get("absorbed_weight_dtype") or ""),
        str(fields.get("norm_dtype") or ""), str(fields.get("query_norm_dtype") or ""),
        packed.present, call, packed,
    )


def declare_group(
    ops: MutableSequence[OpSpec], *, key: str, role: str, family: str,
    members: Sequence[str], entries: Sequence[str], anchor: str, view: StackValue | None,
    implementation: StackValue, source: StackValue | None = None,
    block: str | None = "attention", scope_role: str | None = None,
    coverage: StackValue | None = None, fusion_status: str | None = None,
    fusion_reason: str | None = None, native_fusion_eligible: bool = True,
    attention_call: Slot[NativeAttentionContract] = EMPTY_SLOT,
) -> None:
    selected = set(members)
    view_fields = view if isinstance(view, Mapping) else {}
    output_shapes = view_fields.get("output_shapes")
    outputs = tuple(
        TensorGeometry(PortName(name), shape=Slot.of(tuple(dim for dim in dims if type(dim) is int)))
        for name, dims in output_shapes.items() if isinstance(dims, (tuple, list))
    ) if isinstance(output_shapes, Mapping) else ()
    implementation_fields = implementation if isinstance(implementation, Mapping) else {}
    native_kind = implementation_fields.get("native_kind", implementation)
    selection = NativeSelection(
        implementation=native_kind if isinstance(native_kind, str) else "",
        selector_label=(fusion_status or "declared") if native_fusion_eligible else "ineligible",
        reason=fusion_reason or "",
    )
    source_fields = source if isinstance(source, Mapping) else {}
    group_source = (
        Slot.of(DeclarationSource(
            name=key,
            repository=str(source_fields.get("repository") or ""),
            revision=str(source_fields.get("revision") or ""),
            path=str(source_fields.get("relative_path") or ""),
            symbol=str(source_fields.get("symbol") or ""),
            sha256=str(source_fields.get("source_sha256") or ""),
        )) if source_fields else EMPTY_SLOT
    )
    membership = _DeclaredSubgraph(
        key=key, role=Slot.of(op_enums.parse_structure_role(role)), block=Slot.of(op_enums.parse_structure_block(block)) if block is not None else EMPTY_SLOT,
        kind=Slot.of(op_enums.parse_structure_kind(family)), member_ids=tuple(NodeId(member) for member in members),
        output_ports=tuple(output.port for output in outputs),
        entry_ids=tuple(NodeId(entry) for entry in entries), outputs=outputs,
        selection=Slot.of(selection), source=group_source, native_fusion_eligible=native_fusion_eligible,
        mla_prolog=Slot.of(_mla_prolog_view(view_fields, attention_call)) if role == "mla_prolog" and view_fields else EMPTY_SLOT,
    )
    for index, op in enumerate(ops):
        if op.op_id not in selected:
            continue
        execution = op.execution
        lowering = execution.lowering
        lowering = replace(
            lowering,
            structure_block=Slot.of(op_enums.parse_structure_block(block)) if block is not None else lowering.structure_block,
            structure_role=Slot.of(op_enums.parse_structure_role(scope_role)) if scope_role is not None else lowering.structure_role,
            structure_subgraph_memberships=(*lowering.structure_subgraph_memberships, membership),
            structure_subgraph_entries=(*lowering.structure_subgraph_entries, membership)
            if op.op_id in entries else lowering.structure_subgraph_entries,
            structure_subgraphs=(*lowering.structure_subgraphs, membership)
            if op.op_id == anchor else lowering.structure_subgraphs,
        )
        ops[index] = op.with_execution(replace(execution, lowering=lowering))


_SOURCE_REF_CACHE_MAXSIZE = 256


_SourceLookup = Callable[[str, str], tuple[tuple[str, str], ...]]


class _CacheSourceLookup(Protocol):
    def __call__(self, *, maxsize: int) -> Callable[[_SourceLookup], _SourceLookup]: ...


_cache_source_lookup: _CacheSourceLookup = lru_cache


@_cache_source_lookup(maxsize=_SOURCE_REF_CACHE_MAXSIZE)
def _lookup_sealed_source_ref(norm_path: str, norm_symbol: str) -> tuple[tuple[str, str], ...]:
    manifest = STACK_HOOKS.get().source_index()
    if norm_path:
        hit = manifest.get(norm_path)
        if hit is not None:
            return (
                *hit.to_dict().items(),
                ("symbol", norm_symbol),
                ("provenance", "stack_manifest"),
            )
    if (default_abi_dir() / "abi_schema_manifest.json").is_file():
        from mindie_agent.sim.hub.abi_resolver import resolve_abi_registry

        registry = resolve_abi_registry()
        for arch in _ABI_ARCH_SEARCH_ORDER:
            snapshot = registry.get_snapshot(arch)
            for entry in snapshot.entries:
                ref = entry.source_ref
                rel = str(ref.relative_path or "").strip().lstrip("./") if ref is not None else ""
                path_match = bool(norm_path and rel == norm_path)
                sym_match = bool(
                    not norm_path
                    and norm_symbol
                    and (entry.symbol_or_kernel == norm_symbol or entry.abi_id == norm_symbol)
                )
                if (path_match or sym_match) and ref is not None and ref.repository and ref.revision and ref.source_sha256:
                    return (
                        ("repository", ref.repository),
                        ("revision", ref.revision),
                        ("relative_path", rel or norm_path),
                        ("symbol", norm_symbol),
                        ("source_sha256", ref.source_sha256),
                        ("provenance", "abi_registry"),
                    )
    return (
        ("repository", _DEFAULT_SOURCE.repository),
        ("revision", ""),
        ("relative_path", norm_path),
        ("symbol", norm_symbol),
        ("source_sha256", ""),
        ("provenance", "unverified"),
    )


def source_reference(path: str, symbol: str) -> dict[str, str]:
    """Resolve portable ``SourceRef`` metadata from ``ProbedAbiRegistry`` (AG014=0)."""
    norm_path = str(path or "").strip().lstrip("./")
    norm_symbol = str(symbol or "").strip()
    try:
        return dict(_lookup_sealed_source_ref(norm_path, norm_symbol))
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        return {
            "repository": _DEFAULT_SOURCE.repository,
            "revision": "",
            "relative_path": norm_path,
            "symbol": norm_symbol,
            "source_sha256": "",
            "provenance": "unverified",
            "provenance_error": str(exc),
        }
