# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Independent source obligations at a simulation step boundary."""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from math import prod
from types import MappingProxyType
from typing import Literal, TypeAlias

from mindie_agent.contracts.abi_registry import symbols as cann_symbols

from .bindings import (
    BitAffineIndexMap as BitAffineIndexMap,
)
from .bindings import (
    CanonicalBytesEncoder,
    CanonicalValueEncoder,
    DTypeCode,
    ModelingError,
    _require_dtype_code,
    canonical_sha256,
)
from .bindings import (
    CommunicatorId as CommunicatorId,
)
from .bindings import (
    DirectedInputBinding as DirectedInputBinding,
)
from .bindings import (
    DomainId as DomainId,
)
from .bindings import (
    ModelKey as ModelKey,
)
from .bindings import (
    NodeId as NodeId,
)
from .bindings import (
    PortName as PortName,
)
from .bindings import (
    SafetensorsTensorName as SafetensorsTensorName,
)
from .bindings import (
    SourceKind as SourceKind,
)
from .bindings import (
    SourcePlaneKind as SourcePlaneKind,
)
from .bindings import (
    ValidatedDomainId as ValidatedDomainId,
)
from .cache_abi import dtype_bytes
from .domain_types import SymbolName
from .leaf_linkage import SpeculativeStepContract, StorageFormat
from .leaf_specs import (
    TRITON_QK_NORM_ROPE_CACHE_ABI,
    AttentionKernelSpec,
    PagedAttentionParams,
)
from .logical_graph import (
    CrossStreamEventSpec,
    EventId,
    LogicalModelGraph,
    LogicalNodeKey,
    LogicalOpNode,
    StateHandleId,
    TransactionId,
    call_exit_id,
)
from .logical_graph import StateEventVerificationReceipt as StateEventVerificationReceipt
from .logical_graph import StateObligationPlane as StateObligationPlane
from .op_enums import (
    CacheStoreKind,
    ExecutionPhase,
    parse_barrier_role,
    parse_cache_store_kind,
    parse_state_obligation_plane,
)
from .op_semantics import AttentionSemantics, RecurrentSemantics
from .subgraph_conservation import SubgraphDemandLedger
from .tensor_geometry import PortFourLayerGeometry, validate_port_four_layer_geometry
from .total_values import EMPTY_SLOT, JsonObject, Slot

ObligationKind = Literal["weight", "bias", "scale", "kv_state_write", "recurrent_state_write", "commit_output"]
StepBoundaryPhase: TypeAlias = ExecutionPhase | Literal["checkpoint"]
StepBoundaryScope: TypeAlias = Literal["model", "body", "subgraph"]
StepComponent: TypeAlias = Literal["target", "draft_mtp", "draft_eagle3", "vision_encoder", "dit_backbone"]
ObligationScope: TypeAlias = StepComponent | Literal["synthetic_micro_graph", "draft", "vision", "projector", "body", "model"]
CutTensorLayout: TypeAlias = StorageFormat | Literal["nd", "nz"]
_EntryTuple = tuple[str, tuple[int, ...], tuple[int, ...], str, str, ObligationKind, str, tuple[int, int]]


@dataclass(frozen=True, slots=True)
class StepBoundary:
    """Request geometry and declared outputs for the source obligations."""

    phase: StepBoundaryPhase
    tokens: int
    context: int
    sequences: int
    scope: StepBoundaryScope
    commit_outputs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name, text in (("phase", self.phase), ("scope", self.scope)):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"step_boundary_{name}_required")
        for name, count in (("tokens", self.tokens), ("context", self.context), ("sequences", self.sequences)):
            if type(count) is not int or count < 0:
                raise ValueError(f"step_boundary_{name}_invalid:{count!r}")


    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "phase": encode(self.phase),
            "tokens": encode(self.tokens),
            "context": encode(self.context),
            "sequences": encode(self.sequences),
            "scope": encode(self.scope),
            "commit_outputs": encode(self.commit_outputs),
        }


@dataclass(frozen=True, slots=True)
class SourceObligationEntry:
    """A source parameter, state write, or committed output at its native coordinates."""

    scope: ObligationScope
    layer_idx: Slot[int]
    expert_idx: Slot[int]
    role: str
    suffix: str
    kind: ObligationKind
    raw_tag: str
    version_transition: tuple[int, int] = (0, 0)

    def sort_key(self) -> _EntryTuple:
        return self.to_canonical_tuple()

    def to_canonical_tuple(self) -> _EntryTuple:
        return (
            self.scope, self.layer_idx.entries, self.expert_idx.entries, self.role,
            self.suffix, self.kind, self.raw_tag, self.version_transition,
        )


    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "scope": encode(self.scope),
            "layer_idx": encode(self.layer_idx),
            "expert_idx": encode(self.expert_idx),
            "role": encode(self.role),
            "suffix": encode(self.suffix),
            "kind": encode(self.kind),
            "raw_tag": encode(self.raw_tag),
            "version_transition": encode(self.version_transition),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.scope), wire(self.layer_idx), wire(self.expert_idx), wire(self.role),
            wire(self.suffix), wire(self.kind), wire(self.raw_tag), wire(self.version_transition),
        )


@dataclass(frozen=True, slots=True)
class StateTransitionObligation:
    replica: int
    owner_native_layer_id: int
    plane_kind: StateObligationPlane
    resident_capacity_bytes: int
    invocation_write_bytes: int
    version_from: int
    version_to: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "replica": encode(self.replica),
            "owner_native_layer_id": encode(self.owner_native_layer_id),
            "plane_kind": encode(self.plane_kind),
            "resident_capacity_bytes": encode(self.resident_capacity_bytes),
            "invocation_write_bytes": encode(self.invocation_write_bytes),
            "version_from": encode(self.version_from),
            "version_to": encode(self.version_to),
        }


@dataclass(frozen=True, slots=True)
class PublishedExitObligation:
    exit_node_id: NodeId
    exit_port: PortName
    dtype: DTypeCode
    logical_shape: tuple[int, ...]

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "exit_node_id": encode(self.exit_node_id),
            "exit_port": encode(self.exit_port),
            "dtype": encode(self.dtype),
            "logical_shape": encode(self.logical_shape),
        }


@dataclass(frozen=True, slots=True)
class CutTensorContract:
    cut_port: PortName
    dtype: DTypeCode
    shape: tuple[int, ...]
    layout: CutTensorLayout

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cut_port": encode(self.cut_port),
            "dtype": encode(self.dtype),
            "shape": encode(self.shape),
            "layout": encode(self.layout),
        }


@dataclass(frozen=True, slots=True)
class SyntheticSourceDecl:
    source_id: DomainId
    source_kind: SourceKind
    plane_kind: SourcePlaneKind
    dtype: DTypeCode
    shape: tuple[int, ...]

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "source_id": encode(self.source_id),
            "source_kind": encode(self.source_kind),
            "plane_kind": encode(self.plane_kind),
            "dtype": encode(self.dtype),
            "shape": encode(self.shape),
        }


@dataclass(frozen=True, slots=True)
class FullComponentStepBoundary:
    boundary_kind: Literal["full_component"] = "full_component"
    component: StepComponent = "target"
    stage_start: int = 0
    stage_end: int = 1

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "boundary_kind": encode(self.boundary_kind),
            "component": encode(self.component),
            "stage_start": encode(self.stage_start),
            "stage_end": encode(self.stage_end),
        }


@dataclass(frozen=True, slots=True)
class LayerSliceBoundary:
    boundary_kind: Literal["layer_slice"] = "layer_slice"
    component: StepComponent = "target"
    exec_layer_start: int = 0
    exec_layer_end: int = 1
    entry_cut: CutTensorContract = CutTensorContract(PortName("input"), DTypeCode.BF16, (), "nd")
    exit_cut: CutTensorContract = CutTensorContract(PortName("output"), DTypeCode.BF16, (), "nd")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "boundary_kind": encode(self.boundary_kind),
            "component": encode(self.component),
            "exec_layer_start": encode(self.exec_layer_start),
            "exec_layer_end": encode(self.exec_layer_end),
            "entry_cut": encode(self.entry_cut),
            "exit_cut": encode(self.exit_cut),
        }


@dataclass(frozen=True, slots=True)
class SyntheticMicroGraphBoundary:
    boundary_kind: Literal["synthetic_micro_graph"] = "synthetic_micro_graph"
    declared_sources: tuple[SyntheticSourceDecl, ...] = ()
    declared_exits: tuple[PublishedExitObligation, ...] = ()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "boundary_kind": encode(self.boundary_kind),
            "declared_sources": encode(self.declared_sources),
            "declared_exits": encode(self.declared_exits),
        }


StepBoundaryContract: TypeAlias = FullComponentStepBoundary | LayerSliceBoundary | SyntheticMicroGraphBoundary


@dataclass(frozen=True, slots=True)
class SourceObligationLedger:
    """Canonical source obligations and their multiplicities for one boundary."""

    checkpoint_id: str
    boundary: StepBoundary
    entries: tuple[SourceObligationEntry, ...]
    canonical_sha256: str
    input_bindings: tuple[DirectedInputBinding, ...] = ()
    state_transitions: tuple[StateTransitionObligation, ...] = ()
    published_exits: tuple[PublishedExitObligation, ...] = ()
    formal_boundary: Slot[StepBoundaryContract] = EMPTY_SLOT
    subgraph_demand: Slot[SubgraphDemandLedger] = EMPTY_SLOT

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "checkpoint_id": encode(self.checkpoint_id),
            "boundary": encode(self.boundary),
            "entries": encode(self.entries),
            "canonical_sha256": encode(self.canonical_sha256),
            "input_bindings": encode(self.input_bindings),
            "state_transitions": encode(self.state_transitions),
            "published_exits": encode(self.published_exits),
            "formal_boundary": encode(self.formal_boundary),
            "subgraph_demand": encode(self.subgraph_demand),
        }

    def verify_bijection(
        self, graph_obligations: Sequence[SourceObligationEntry],
    ) -> tuple[tuple[SourceObligationEntry, ...], tuple[SourceObligationEntry, ...]]:
        """Return missing source entries and extra graph entries in canonical order."""
        source = Counter(self.entries)
        graph = Counter(graph_obligations)
        missing = tuple(sorted((source - graph).elements(), key=SourceObligationEntry.sort_key))
        extra = tuple(sorted((graph - source).elements(), key=SourceObligationEntry.sort_key))
        return missing, extra

    def is_conserved(self, graph_obligations: Sequence[SourceObligationEntry]) -> bool:
        missing, extra = self.verify_bijection(graph_obligations)
        return missing == () and extra == ()


def derive_source_obligation_ledger(
    checkpoint_id: str,
    boundary: StepBoundary,
    parameter_entries: Sequence[SourceObligationEntry],
    *,
    state_writes: Sequence[SourceObligationEntry] = (),
    subgraph_demand: Slot[SubgraphDemandLedger] = EMPTY_SLOT,
) -> SourceObligationLedger:
    """Hash the boundary and source entries independently of the compiled graph."""
    entries = tuple(sorted((*parameter_entries, *state_writes), key=SourceObligationEntry.sort_key))
    fields = {
        "checkpoint_id": checkpoint_id,
        "boundary": (
            boundary.phase, boundary.tokens, boundary.context, boundary.sequences,
            boundary.scope, boundary.commit_outputs,
        ),
        "entries": tuple(entry.to_canonical_tuple() for entry in entries),
    }
    digest = canonical_sha256({**fields, "subgraph_demand": subgraph_demand} if subgraph_demand.present else fields)
    return SourceObligationLedger(
        checkpoint_id, boundary, entries, digest, subgraph_demand=subgraph_demand,
    )


__all__ = (
    "ObligationKind",
    "SourceObligationEntry",
    "SourceObligationLedger",
    "StateEventVerificationReceipt",
    "StepBoundary",
    "derive_source_obligation_ledger",
    "verify_state_and_event_invariants",
)


@dataclass(frozen=True, slots=True)
class LogicalPortEdge:
    producer_op_id: NodeId
    producer_port: PortName
    consumer_op_id: NodeId
    consumer_port: PortName
    dtype: DTypeCode

    def __post_init__(self) -> None:
        _require_dtype_code(self.dtype, "logical_port_edge_dtype")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "producer_op_id": encode(self.producer_op_id),
            "producer_port": encode(self.producer_port),
            "consumer_op_id": encode(self.consumer_op_id),
            "consumer_port": encode(self.consumer_port),
            "dtype": encode(self.dtype),
        }


class DeadObligationNodeError(ModelingError):
    """A logical node does not contribute to any declared root."""


@dataclass(frozen=True, slots=True, eq=False)
class _AdmissionCapabilityToken:
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {}


_ADMISSION_CAPABILITY = _AdmissionCapabilityToken()


def _compute_program_witness(
    payload_sha256: str,
    ledger: SourceObligationLedger,
    canonical_edges: tuple[LogicalPortEdge, ...],
    root_keys: tuple[LogicalNodeKey, ...],
) -> str:
    return canonical_sha256((
        payload_sha256,
        ledger,
        tuple(sorted(map(canonical_sha256, canonical_edges))),
        tuple(sorted(root_keys)),
    ))


@dataclass(frozen=True, slots=True)
class VerifiedLogicalProgram:
    graph: LogicalModelGraph
    ledger: SourceObligationLedger
    witness_sha256: str
    graph_payload_sha256: str
    _token: _AdmissionCapabilityToken
    admitted_port_edges: tuple[LogicalPortEdge, ...] = ()
    admitted_root_keys: tuple[LogicalNodeKey, ...] = ()
    admitted_root_op_ids: tuple[str, ...] = ()
    materialized_boundary: bool = False

    def verify_self_consistency(self) -> None:
        if self._token is not _ADMISSION_CAPABILITY:
            raise ModelingError("forged_verified_logical_program")
        payload = self.graph.graph_payload_sha256
        if payload != self.graph_payload_sha256:
            raise ModelingError(
                f"verified_logical_program_payload_mismatch:{payload}!={self.graph_payload_sha256}"
            )
        present_keys = {(rank, node.op_id) for rank, nodes in self.graph.nodes_by_rank for node in nodes}
        if any(key not in present_keys for key in self.admitted_root_keys):
            raise ModelingError("verified_logical_program_root_key_missing")
        derived_edges = derive_directed_port_edges(self.graph)
        canonical_edges = (
            derived_edges
            if not self.admitted_port_edges
            else tuple(sorted({*self.admitted_port_edges, *derived_edges}, key=canonical_sha256))
        )
        if self.admitted_port_edges and canonical_edges != self.admitted_port_edges:
            raise ModelingError("verified_logical_program_port_edges_mismatch")
        expected_witness = _compute_program_witness(
            payload, self.ledger, canonical_edges, self.admitted_root_keys
        )
        if expected_witness != self.witness_sha256:
            raise ModelingError(
                f"verified_logical_program_witness_mismatch:{expected_witness}!={self.witness_sha256}"
            )

    def __post_init__(self) -> None:
        self.verify_self_consistency()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "graph": encode(self.graph),
            "ledger": encode(self.ledger),
            "witness_sha256": encode(self.witness_sha256),
            "graph_payload_sha256": encode(self.graph_payload_sha256),
            "_token": encode(self._token),
            "admitted_port_edges": encode(self.admitted_port_edges),
            "admitted_root_keys": encode(self.admitted_root_keys),
            "admitted_root_op_ids": encode(self.admitted_root_op_ids),
            "materialized_boundary": encode(self.materialized_boundary),
        }


_STATE_ROOT_PLANE_BY_KIND: MappingProxyType[str, StateObligationPlane] = MappingProxyType({
    "kv_k_write": "kv_k",
    "kv_v_write": "kv_v",
    "kv_latent_write": "kv_latent",
    "dsa_index_write": "dsa_index",
    "ssm_state_commit": "ssm",
    "state_scatter": "ssm",
    "conv_state_commit": "conv",
    "recover_ssm": "ssm",
    "offload_tier_write": "offload_tier",
})

DSA_INDEX_CARRY: CacheStoreKind = "dsa_index_carry"
_CACHE_STORE_PLANES: MappingProxyType[CacheStoreKind, tuple[StateObligationPlane, ...]] = MappingProxyType({
    "gqa_kv": ("kv_k", "kv_v"),
    "gqa_key": ("kv_k",),
    "gqa_value": ("kv_v",),
    "keypool_dual": ("dsa_index", "conv"),
    "qsa_index_dual": ("dsa_index", "conv"),
    "region_summary_dual": ("dsa_index", "conv"),
})
_KV_PORT_PLANES: MappingProxyType[str, StateObligationPlane] = MappingProxyType({"key": "kv_k", "value": "kv_v"})
_COMPRESSOR_NATIVE_KIND = SymbolName(cann_symbols.Compressor)
_POOL_KERNEL_NAME = SymbolName("_pool_kernel")
_KEYPOOL_WRITE_NATIVE_KIND = SymbolName("_write_keypool_caches_kernel")
_QSA_STORE_NATIVE_KIND = SymbolName("_store_qsa_rows_kernel")


def is_dsa_index_carry(node: LogicalOpNode) -> bool:
    attrs = node.logical_attrs
    return (
        node.semantic_kind == "view"
        and attrs.cache_store_kind.present
        and parse_cache_store_kind(attrs.cache_store_kind.value) == DSA_INDEX_CARRY
        and attrs.cache_kind == Slot.of("index_store")
        and attrs.abi.present and attrs.abi.value.valid_store_rows == Slot.of(0)
    )


def logical_state_planes(node: LogicalOpNode) -> tuple[StateObligationPlane, ...]:
    """Recognize state effects by their typed frontend declaration."""
    attrs = node.logical_attrs
    if attrs.state_obligation_planes:
        return tuple(parse_state_obligation_plane(plane) for plane in attrs.state_obligation_planes)
    if node.state_aliases:
        return tuple(dict.fromkeys((alias.output_state.plane for alias in node.state_aliases), True))
    if (node.semantic_kind == "rotary"
            and attrs.native_kind == Slot.of(SymbolName(TRITON_QK_NORM_ROPE_CACHE_ABI))):
        return ("kv_k", "kv_v", "dsa_index")
    if plane := _STATE_ROOT_PLANE_BY_KIND.get(node.semantic_kind):
        return (plane,)
    cache = attrs.cache_kind.text_or("")
    if node.semantic_kind == "barrier" and attrs.barrier_role.present:
        return ("kv_k", "kv_v") if parse_barrier_role(attrs.barrier_role.value) == "kv_cache_ready" else ()
    if attrs.cache_store_kind.present:
        store_kind = parse_cache_store_kind(attrs.cache_store_kind.value)
        if store_kind == DSA_INDEX_CARRY:
            return ("dsa_index",) if is_dsa_index_carry(node) else ()
        if store_kind in {"gqa_kv", "gqa_key", "gqa_value"}:
            return _CACHE_STORE_PLANES[store_kind] if node.semantic_kind == "cache_store" and cache in {"", "gqa"} else ()
        if store_kind == "keypool_dual":
            return _CACHE_STORE_PLANES[store_kind] if node.semantic_kind == "cache_store" else ()
        if store_kind == "qsa_index_dual":
            return _CACHE_STORE_PLANES[store_kind] if node.semantic_kind == "kv_cache_write" else ()
        if store_kind == "region_summary_dual":
            return _CACHE_STORE_PLANES[store_kind] if node.semantic_kind == "indexer_quant_cache" else ()
    if node.semantic_kind == "cache_store" and cache in {"", "gqa"} and node.ports.kv_ports:
        kv_planes = tuple({
            plane: True for port in node.ports.kv_ports if (plane := _KV_PORT_PLANES.get(port.port.value))
        })
        if kv_planes:
            return kv_planes
    if node.semantic_kind == "cache_store" and cache == "gqa" and (
        attrs.kv_plane_count == Slot.of(2)
        or (not attrs.kv_plane_count.present
            and {"kv_k", "kv_v"} <= {_kv_port_plane(spec.name) for spec in node.logical_inputs})
    ):
        return ("kv_k", "kv_v")
    if node.semantic_kind == "cache_store" and attrs.native_kind == Slot.of(_KEYPOOL_WRITE_NATIVE_KIND):
        return ("dsa_index", "conv")
    if node.semantic_kind == "kv_cache_write" and attrs.native_kind == Slot.of(_QSA_STORE_NATIVE_KIND):
        return ("dsa_index", "conv")
    if (node.semantic_kind == "indexer_quant_cache"
            and not attrs.native_kind.present
            and attrs.abi.present and attrs.abi.value.valid_store_rows.present):
        return ("dsa_index", "conv")
    if node.semantic_kind == "cache_store" and cache == "index_pool_tail":
        return ("conv",)
    if cache in {"mla", "latent", "swa"} or node.semantic_kind == "mla_prolog":
        return ("local_window_kv", "kv_latent")
    if (cache == "index_store" and node.semantic_kind != "view") or node.semantic_kind == "kv_cache_write":
        return ("dsa_index",)
    if (attrs.native_kind == Slot.of(_COMPRESSOR_NATIVE_KIND)
            or node.execution.lowering.kernel == Slot.of(_POOL_KERNEL_NAME)
            or (node.semantic_kind == "elementwise" and attrs.abi.present
                and attrs.abi.value.kernel_width.present and attrs.abi.value.state_history_slots.present)
            or node.semantic_kind in {"short_convolution", "causal_conv1d_fn", "conv1d"}):
        return ("conv",)
    if node.semantic_kind in {"kda", "gdn", "recurrent_scan", "linear_attention"}:
        if (node.semantics.present and isinstance(recurrent := node.semantics.value, RecurrentSemantics)
                and recurrent.mechanism == "short_conv_only"):
            return ("conv",)
        return ("ssm",)
    return ()


def _state_root(rank: int, node: LogicalOpNode, transition: StateTransitionObligation) -> bool:
    native = node.native_layer_id.value_or(node.layer_idx)
    if (rank != transition.replica or native != transition.owner_native_layer_id
            or transition.plane_kind not in logical_state_planes(node)):
        return False
    if not is_dsa_index_carry(node):
        return True
    return transition.invocation_write_bytes == 0 and any(
        row.binding.source_kind == "state_plane"
        and row.binding.plane_kind == "dsa_index"
        and row.binding.source_id.value.endswith(f".replica{rank}.layer{native}.dsa_index")
        and row.binding.read_version == transition.version_from
        for row in node.source_bindings
    )


_KV_ATTENTION_KINDS: frozenset[str] = frozenset({"gqa", "mla", "attention"})
_DIRECTED_KV_ROLES: frozenset[str] = frozenset({"cache_store", "gqa", "mla", "attention"})
_KV_READ_PORT_NAMES: frozenset[str] = frozenset({"kv_cache", "kv_cache_k", "kv_cache_v"})
_KV_DUAL_BANK_PORT_NAMES: frozenset[str] = frozenset({"ori_kv", "cmp_kv"})
_PAGED_VIEW_KINDS: frozenset[str] = frozenset({"paged_gqa", "paged_mla", "indexed_latent", "mqsmla"})
_BITS_PER_BYTE = 8
_KV_STORE_PAIR_COUNT = 2
_PAGED_HEAD_SLICE_RANK = 3


def _kv_port_plane(port: str) -> str:
    if port in {"k", "key", "out_k", "key_cache", "k_proj", "key_proj", "kv_k", "k_norm", "key_norm", "k_embed"}:
        return "kv_k"
    if port in {"v", "value", "out_v", "value_cache", "v_proj", "value_proj", "kv_v", "v_norm", "value_norm", "v_embed"}:
        return "kv_v"
    return ""


def _kv_producer_plane(producer_node: LogicalOpNode, producer_port: str) -> str:
    # A multi-output scatter publishes its planes in the order of the
    # declared KV ports and aliases. An affine *input* view may also have
    # a source named "output", belonging to an entirely different op.
    outputs, kv_ports = producer_node.logical_outputs, producer_node.ports.kv_ports
    if (producer_node.semantic_kind == "cache_store"
            and len(outputs) == len(kv_ports) == len(producer_node.state_aliases) == _KV_STORE_PAIR_COUNT):
        for out, kv, alias in zip(outputs, kv_ports, producer_node.state_aliases, strict=True):
            if out.name != producer_port:
                continue
            planes = {_kv_port_plane(kv.port.value), _kv_port_plane(alias.output_state.plane),
                      _kv_port_plane(out.name)} - {""}
            if len(planes) > 1:
                raise ModelingError(f"conflicting_kv_output_plane:{producer_node.op_id}:{producer_port}")
            if planes:
                return next(iter(planes))
    if plane := _kv_port_plane(producer_port):
        return plane
    for sv in producer_node.logical_attrs.source_views:
        if (
            sv.producer_port.present
            and sv.producer_port.value.value == producer_port
            and (plane := _kv_port_plane(sv.port.value))
        ):
            return plane
    single_out = len(producer_node.logical_outputs) == 1
    for ar in producer_node.ports.affine_realizations:
        if (ar.operand_port == producer_port or single_out) and (plane := _kv_port_plane(ar.port_name)):
            return plane
    for tout in producer_node.ports.tensor_outputs:
        if (tout.port.value == producer_port or single_out) and (plane := _kv_port_plane(tout.port.value)):
            return plane
    for lr in (producer_node.logical_attrs.linear_role, producer_node.execution.lowering.linear_role):
        if lr.present and (plane := _kv_port_plane(lr.value.value.rsplit(".", 1)[-1])):
            return plane
    state_planes = {p for p in producer_node.logical_attrs.state_obligation_planes if p in {"kv_k", "kv_v"}}
    if len(state_planes) == 1:
        return next(iter(state_planes))
    kv_planes = {p for kp in producer_node.ports.kv_ports if (p := _kv_port_plane(kp.port.value))}
    if len(kv_planes) == 1:
        return next(iter(kv_planes))
    return ""


def _node_kv_port_geometries(node: LogicalOpNode) -> tuple[PortFourLayerGeometry, ...]:
    return tuple(pg for pg in node.port_geometries if pg.port.value in _KV_READ_PORT_NAMES)


def node_requires_kv_port_geometries(
    node: LogicalOpNode, *, materialized_boundary: bool = False, has_cache_dep: bool = False,
) -> bool:
    if node.semantic_kind not in _KV_ATTENTION_KINDS:
        return False
    attn = node.execution.attention
    if attn.current_chunk_non_mla.value_or(False):
        return False
    contract = attn.attention_contract.value if attn.attention_contract.present else None
    if contract is not None and contract.geometry.variant == "mla_prolog":
        return False
    if attn.attention_seq_lens and node.semantic_kind == "attention_qk":
        return False
    view_kind = attn.attention_tensor_view.value.kind.text_or("") if attn.attention_tensor_view.present else ""
    has_kv_input = any(t.port.value in _KV_READ_PORT_NAMES for t in node.ports.tensor_inputs)
    if has_cache_dep or has_kv_input or view_kind in _PAGED_VIEW_KINDS:
        return True
    return bool(materialized_boundary and node.semantic_kind in {"gqa", "mla"} and attn.sequences)


def reconcile_attention_node_geometries(node: LogicalOpNode, *, require_kv_ports: bool = False) -> None:
    """Validate four-layer port geometries and reject conflicts across old/new attention contracts."""
    seen_ports: set[str] = set()
    for pg in node.port_geometries:
        if pg.port.value in seen_ports:
            raise ModelingError(f"duplicate_port_geometry:{node.op_id}:{pg.port.value}")
        seen_ports.add(pg.port.value)
        validate_port_four_layer_geometry(pg, node.op_id)
    kv_pgs = _node_kv_port_geometries(node)
    dual_pgs = tuple(pg for pg in node.port_geometries if pg.port.value in _KV_DUAL_BANK_PORT_NAMES)
    if require_kv_ports and not kv_pgs and not dual_pgs:
        raise ModelingError(f"missing_required_kv_port_geometries:{node.op_id}")
    if node.semantic_kind not in _KV_ATTENTION_KINDS:
        return
    attn = node.execution.attention
    sem = node.semantics.value if (node.semantics.present and isinstance(node.semantics.value, AttentionSemantics)) else None
    sem_win = sem.sliding_window.value_or(0) if sem is not None else 0
    if len(kv_pgs) >= _KV_STORE_PAIR_COUNT:
        ref_fp = kv_pgs[0].geometry.step_access_footprint
        ref_blk = kv_pgs[0].geometry.allocated_storage.block_size.value_or(0)
        for other in kv_pgs[1:]:
            if other.geometry.step_access_footprint.per_sequence_tokens != ref_fp.per_sequence_tokens:
                raise ModelingError(f"conflicting_kv_port_footprint_sequences:{node.op_id}")
            if other.geometry.allocated_storage.block_size.value_or(0) != ref_blk:
                raise ModelingError(f"conflicting_kv_port_block_size:{node.op_id}")
    if kv_pgs:
        ref_pg = kv_pgs[0]
        fp = ref_pg.geometry.step_access_footprint
        fp_seqs = fp.per_sequence_tokens
        clamped_sparse_or_swa = sem_win > 0 or attn.sel_topk.present or fp.is_window_clamped
        if attn.sequences and fp_seqs:
            if len(fp_seqs) != len(attn.sequences):
                raise ModelingError(
                    f"attention_kv_sequence_count_mismatch:{node.op_id}:{len(fp_seqs)}!={len(attn.sequences)}"
                )
            for seq_pair, fp_toks in zip(attn.sequences, fp_seqs, strict=True):
                if seq_pair.context != fp_toks and not (
                    clamped_sparse_or_swa and seq_pair.query > fp_toks and seq_pair.context == seq_pair.query
                ):
                    raise ModelingError(
                        f"attention_kv_footprint_sequence_mismatch:{node.op_id}:"
                        f"{tuple(s.context for s in attn.sequences)}!={fp_seqs}"
                    )
        if (
            attn.kv_lens
            and fp_seqs
            and attn.kv_lens != fp_seqs
            and not (
                attn.sequences
                and clamped_sparse_or_swa
                and tuple(s.context for s in attn.sequences) == attn.kv_lens
                and all(
                    s.query > fp_toks and s.context == s.query
                    for s, fp_toks in zip(attn.sequences, fp_seqs, strict=True)
                    if s.context != fp_toks
                )
            )
        ):
            raise ModelingError(f"attention_kv_lens_mismatch:{node.op_id}:{attn.kv_lens}!={fp_seqs}")
        idx_geom = attn.indexed_attention_geometry.value if attn.indexed_attention_geometry.present else None
        if idx_geom is not None and idx_geom.kv_lengths and fp_seqs and idx_geom.kv_lengths != fp_seqs:
            raise ModelingError(
                f"attention_indexed_kv_lengths_mismatch:{node.op_id}:{idx_geom.kv_lengths}!={fp_seqs}"
            )
    if attn.attention_contract.present:
        cg: AttentionKernelSpec = attn.attention_contract.value.geometry
        if cg.variant != "mla_prolog":
            is_sparse_nd_diffusion = bool(
                not kv_pgs and cg.kv_layout == "ND" and attn.kv_block_size.present and attn.sel_topk.present
            )
            clamped_contract = (
                cg.window_size > 0
                or attn.compress_ratio.present
                or attn.sel_topk.present
                or any(pg.geometry.step_access_footprint.is_window_clamped for pg in node.port_geometries)
            )
            if not is_sparse_nd_diffusion and attn.sequences and cg.sequences:
                expected_seqs = tuple((s.query, s.context) for s in attn.sequences)
                if cg.sequences != expected_seqs and not (
                    clamped_contract
                    and cg.sequences == tuple((s.query, max(s.query, s.context)) for s in attn.sequences)
                ):
                    raise ModelingError(
                        f"attention_contract_sequences_mismatch:{node.op_id}:{cg.sequences}!={expected_seqs}"
                    )
            if kv_pgs:
                ref_pg = kv_pgs[0]
                fp_seqs = ref_pg.geometry.step_access_footprint.per_sequence_tokens
                if cg.sequences and fp_seqs:
                    if len(cg.sequences) != len(fp_seqs):
                        raise ModelingError(f"attention_contract_kv_count_mismatch:{node.op_id}")
                    for (q, c), fp_toks in zip(cg.sequences, fp_seqs, strict=True):
                        if c != fp_toks and not (
                            (cg.window_size > 0 or clamped_sparse_or_swa) and q > fp_toks and c == q
                        ):
                            raise ModelingError(
                                f"attention_contract_kv_sequence_mismatch:{node.op_id}:{cg.sequences}!={fp_seqs}"
                            )
                for pg in kv_pgs:
                    dims = pg.geometry.logical.dims
                    if len(dims) != _PAGED_HEAD_SLICE_RANK:
                        continue
                    if pg.port.value == "kv_cache_k" and (cg.num_kv_heads, cg.head_dim) != dims[1:]:
                        raise ModelingError(f"attention_contract_kv_dims_mismatch:{node.op_id}")
                    if pg.port.value == "kv_cache_v" and (cg.num_kv_heads, cg.v_head_dim) != dims[1:]:
                        raise ModelingError(f"attention_contract_v_dims_mismatch:{node.op_id}")
                if (
                    cg.paged.present
                    and ref_pg.geometry.allocated_storage.block_size.present
                    and cg.fa_quant_mode != "mxfp8_qfa"
                    and cg.paged.value.page_size != ref_pg.geometry.allocated_storage.block_size.value
                ):
                    raise ModelingError(
                        f"attention_contract_page_size_mismatch:{node.op_id}:"
                        f"{cg.paged.value.page_size}!={ref_pg.geometry.allocated_storage.block_size.value}"
                    )
                if cg.fa_quant_mode == "none" and cg.kv_dtype != ref_pg.geometry.logical.dtype:
                    raise ModelingError(
                        f"attention_contract_kv_dtype_mismatch:{node.op_id}:"
                        f"{cg.kv_dtype}!={ref_pg.geometry.logical.dtype}"
                    )


def project_kv_paged_params(
    node: LogicalOpNode, *, require_kv_ports: bool | None = None
) -> Slot[PagedAttentionParams]:
    """Validate four-layer port geometries and project deterministic paged KV access semantics."""
    must_have_kv = node_requires_kv_port_geometries(node) if require_kv_ports is None else require_kv_ports
    reconcile_attention_node_geometries(node, require_kv_ports=must_have_kv)
    for entry in node.port_geometries:
        if entry.port.value in _KV_READ_PORT_NAMES:
            fp = entry.geometry.step_access_footprint
            pg_sz = entry.geometry.allocated_storage.block_size.value_or(128)
            sel_lists = fp.selection_lists
            return Slot.of(
                PagedAttentionParams(
                    page_size=pg_sz,
                    selection_lists=sel_lists,
                    selection_identities=fp.selection_identities if sel_lists else (),
                    selection_is_estimated=fp.selection_is_estimated and not bool(sel_lists),
                )
            )
    return EMPTY_SLOT


def reconcile_and_project_attention_contract(
    node: LogicalOpNode,
    seqs: tuple[tuple[int, int], ...],
    kv_port_paged: Slot[PagedAttentionParams],
    speculative: Slot[SpeculativeStepContract],
) -> AttentionKernelSpec:
    """Reconcile a pre-attached AttentionKernelSpec contract against derived graph sequences and KV ports."""
    attn = node.execution.attention
    cg = attn.attention_contract.value.geometry
    is_sparse_nd_diffusion = bool(
        not kv_port_paged.present and cg.kv_layout == "ND" and attn.kv_block_size.present and attn.sel_topk.present
    )
    clamped_contract = (
        cg.window_size > 0
        or attn.compress_ratio.present
        or attn.sel_topk.present
        or any(pg.geometry.step_access_footprint.is_window_clamped for pg in node.port_geometries)
    )
    if (
        cg.variant != "mla_prolog"
        and not is_sparse_nd_diffusion
        and not (attn.indexed_attention_geometry.present and attn.sequences_include_query == Slot.of(False))
        and seqs
        and cg.sequences
        and cg.sequences != seqs
        and not (clamped_contract and cg.sequences == tuple((q, max(q, c)) for q, c in seqs))
    ):
        raise ModelingError(f"conflicting_attention_contract_sequences:{node.op_id}:{cg.sequences}!={seqs}")
    if kv_port_paged.present and cg.paged.present:
        bp, kp = cg.paged.value, kv_port_paged.value
        if bp.selection_lists and kp.selection_lists and bp.selection_lists != kp.selection_lists:
            raise ModelingError(f"conflicting_attention_selection_lists:{node.op_id}")
        sel_lists = bp.selection_lists or kp.selection_lists
        sel_idents = bp.selection_identities or (kp.selection_identities if sel_lists == kp.selection_lists else ())
        sel_est = False if (sel_lists or bp.block_table) else (bp.selection_is_estimated or kp.selection_is_estimated)
        cg = replace(
            cg,
            paged=Slot.of(
                replace(bp, selection_lists=sel_lists, selection_identities=sel_idents, selection_is_estimated=sel_est)
            ),
        )
    elif kv_port_paged.present and cg.variant != "mla_prolog" and cg.kv_layout != "ND":
        kp = kv_port_paged.value
        cg = replace(
            cg,
            paged=Slot.of(
                PagedAttentionParams(
                    page_size=kp.page_size,
                    selection_lists=kp.selection_lists,
                    selection_identities=kp.selection_identities,
                    selection_is_estimated=kp.selection_is_estimated and not bool(kp.selection_lists),
                )
            ),
        )
    return replace(cg, speculative=speculative)


def derive_directed_port_edges(graph: LogicalModelGraph) -> tuple[LogicalPortEdge, ...]:
    """Derive canonical directed LogicalPortEdge records deterministically from graph nodes."""
    nodes: dict[LogicalNodeKey, LogicalOpNode] = {}
    by_id: dict[str, list[LogicalNodeKey]] = defaultdict(list)
    for rank, rank_nodes in graph.nodes_by_rank:
        for node in rank_nodes:
            key = (rank, node.op_id)
            nodes[key] = node
            by_id[node.op_id].append(key)

    def _resolve_prod(op_id: str, rank: int) -> LogicalNodeKey | None:
        key = (rank, op_id)
        if key in nodes:
            return key
        if op_id in by_id:
            matches = by_id[op_id]
            return matches[0] if len(matches) == 1 else None
        return None

    per_consumer_port: dict[tuple[str, str], set[tuple[str, str, DTypeCode]]] = defaultdict(set)
    for (rank, _), node in nodes.items():
        if not node.input_producers:
            continue
        ti_ports = node.ports.tensor_inputs
        ti_unique = len(ti_ports) == len(node.logical_inputs) and len({t.port.value for t in ti_ports}) == len(ti_ports)
        li_unique = len({inp.name for inp in node.logical_inputs}) == len(node.logical_inputs)
        for index, source, output in sorted(node.input_producers):
            if not (0 <= index < len(node.logical_inputs)):
                continue
            prod_key = _resolve_prod(source, rank)
            if prod_key is None:
                continue
            outputs = [port for port in nodes[prod_key].logical_outputs if port.name == output]
            if len(outputs) != 1:
                continue
            if ti_unique and index < len(ti_ports) and ti_ports[index].producer.present:
                consumer_port = ti_ports[index].port
            elif li_unique:
                consumer_port = PortName(node.logical_inputs[index].name)
            else:
                continue
            per_consumer_port[(node.op_id, consumer_port.value)].add((source, output, outputs[0].dtype))
    edges: set[LogicalPortEdge] = {
        LogicalPortEdge(NodeId(src), PortName(out), NodeId(op_id), PortName(c_port), dt)
        for (op_id, c_port), targets in per_consumer_port.items()
        if len(targets) == 1
        for src, out, dt in targets
    }
    return tuple(sorted(edges, key=canonical_sha256))


def _verify_rank_events(
    rank: int, rank_nodes: tuple[LogicalOpNode, ...],
) -> tuple[tuple[LogicalOpNode, ...], list[tuple[LogicalNodeKey, LogicalNodeKey]], int]:
    """Verify cross-stream event pairing, stream disjointness, and deadlock-freedom."""
    recorded: dict[EventId, tuple[str, CrossStreamEventSpec]] = {}
    waits: list[tuple[str, CrossStreamEventSpec]] = []
    event_streams: set[str] = set()
    for node in rank_nodes:
        if node.semantic_kind == "event" and (node.logical_inputs or node.logical_outputs):
            raise ModelingError(f"cross_stream_event_disguised_as_tensor:{rank}:{node.op_id}")
        for ev in node.cross_stream_events:
            if ev.replica != rank:
                raise ModelingError(f"cross_stream_event_replica_mismatch:{rank}:{ev.replica}:{ev.event_id.value}")
            if node.stream and node.stream != ev.stream_id.value:
                raise ModelingError(f"cross_stream_event_stream_mismatch:{node.op_id}:{node.stream}!={ev.stream_id.value}")
            event_streams.add(ev.stream_id.value)
            if ev.op_kind == "record_event":
                if ev.event_id in recorded:
                    raise ModelingError(f"duplicate_record_event:{rank}:{ev.event_id.value}")
                recorded[ev.event_id] = (node.op_id, ev)
            else:
                waits.append((node.op_id, ev))
    if not recorded and not waits:
        return rank_nodes, [], 0
    event_edges: list[tuple[LogicalNodeKey, LogicalNodeKey]] = []
    for wait_op_id, wait_ev in waits:
        if (pair := recorded.get(wait_ev.event_id)) is None:
            raise ModelingError(f"orphan_wait_event:{rank}:{wait_ev.event_id.value}")
        rec_op_id, rec_ev = pair
        if rec_ev.stream_id == wait_ev.stream_id:
            raise ModelingError(f"same_stream_event_not_cross_stream:{rank}:{wait_ev.event_id.value}:{rec_ev.stream_id.value}")
        if (rec_ev.peer_stream_id.present and rec_ev.peer_stream_id.value != wait_ev.stream_id) or (
            wait_ev.peer_stream_id.present and wait_ev.peer_stream_id.value != rec_ev.stream_id
        ):
            raise ModelingError(f"cross_stream_event_peer_mismatch:{rank}:{wait_ev.event_id.value}")
        event_edges.append(((rank, rec_op_id), (rank, wait_op_id)))
    idx_by_id = {node.op_id: i for i, node in enumerate(rank_nodes)}
    adj: list[set[int]] = [set() for _ in rank_nodes]
    indeg, last_on_stream = [0] * len(rank_nodes), dict[str, int]()
    for i, node in enumerate(rank_nodes):
        preds = [idx_by_id[dep] for dep in (*node.data_deps, *node.control_deps) if dep in idx_by_id]
        if node.stream in event_streams:
            if node.stream in last_on_stream:
                preds.append(last_on_stream[node.stream])
            last_on_stream[node.stream] = i
        for src in preds:
            if src != i and i not in adj[src]:
                adj[src].add(i)
                indeg[i] += 1
    for (_, rec_op), (_, wait_op) in event_edges:
        src, dst = idx_by_id[rec_op], idx_by_id[wait_op]
        if src != dst and dst not in adj[src]:
            adj[src].add(dst)
            indeg[dst] += 1
    heap = [i for i, deg in enumerate(indeg) if deg == 0]
    heapq.heapify(heap)
    order: list[LogicalOpNode] = []
    while heap:
        cur = heapq.heappop(heap)
        order.append(rank_nodes[cur])
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                heapq.heappush(heap, nxt)
    if len(order) != len(rank_nodes):
        raise ModelingError(f"cross_stream_event_deadlock:{rank}")
    return tuple(order), event_edges, len(event_edges)


def _verify_rank_state(rank: int, ordered_nodes: tuple[LogicalOpNode, ...]) -> tuple[int, int, int, int]:
    """Verify state version continuity, in-place aliasing, and transaction rollback balance."""
    live_ver: dict[StateHandleId, int] = {}
    planes: dict[StateHandleId, StateObligationPlane] = {}
    open_tx: dict[StateHandleId, tuple[TransactionId, int, StateObligationPlane]] = {}
    closed_tx: set[tuple[TransactionId, StateHandleId]] = set()
    aliases = committed = rolled_back = 0
    for node in ordered_nodes:
        for tx in node.state_transactions:
            if tx.replica != rank:
                raise ModelingError(f"state_transaction_replica_mismatch:{rank}:{tx.replica}:{tx.transaction_id.value}")
            if planes.setdefault(tx.state_id, tx.plane) != tx.plane:
                raise ModelingError(f"state_plane_mismatch:{rank}:{tx.state_id.value}")
            if tx.action == "begin":
                if (tx.transaction_id, tx.state_id) in closed_tx or tx.state_id in open_tx:
                    raise ModelingError(f"duplicate_or_nested_state_transaction:{rank}:{tx.transaction_id.value}:{tx.state_id.value}")
                if tx.state_id in live_ver and live_ver[tx.state_id] != tx.checkpoint_version:
                    raise ModelingError(f"state_transaction_checkpoint_mismatch:{rank}:{tx.transaction_id.value}")
                live_ver[tx.state_id] = tx.checkpoint_version
                open_tx[tx.state_id] = (tx.transaction_id, tx.checkpoint_version, tx.plane)
                continue
            if (tx.transaction_id, tx.state_id) in closed_tx:
                raise ModelingError(f"duplicate_state_transaction_close:{rank}:{tx.transaction_id.value}:{tx.state_id.value}")
            active = open_tx.get(tx.state_id)
            if active is None or active[0] != tx.transaction_id:
                raise ModelingError(f"unpaired_state_transaction_{tx.action}:{rank}:{tx.transaction_id.value}:{tx.state_id.value}")
            if active[1] != tx.checkpoint_version or active[2] != tx.plane:
                raise ModelingError(f"state_transaction_checkpoint_mismatch:{rank}:{tx.transaction_id.value}")
            if live_ver[tx.state_id] != tx.active_version:
                raise ModelingError(f"state_transaction_version_mismatch:{rank}:{tx.transaction_id.value}:{live_ver[tx.state_id]}!={tx.active_version}")
            del open_tx[tx.state_id]
            closed_tx.add((tx.transaction_id, tx.state_id))
            if tx.action == "rollback":
                live_ver[tx.state_id] = tx.checkpoint_version
                rolled_back += 1
            else:
                committed += 1
        for alias in node.state_aliases:
            sid = alias.input_state.state_id
            if alias.input_state.replica != rank:
                raise ModelingError(f"state_alias_replica_mismatch:{rank}:{alias.input_state.replica}:{sid.value}")
            if planes.setdefault(sid, alias.input_state.plane) != alias.input_state.plane:
                raise ModelingError(f"state_plane_mismatch:{rank}:{sid.value}")
            active = open_tx.get(sid)
            if alias.transaction_id.present and (active is None or active[0] != alias.transaction_id.value):
                raise ModelingError(f"state_alias_unopened_transaction:{rank}:{alias.transaction_id.value}:{sid.value}")
            if not alias.transaction_id.present and active is not None:
                raise ModelingError(f"state_alias_missing_active_transaction:{rank}:{active[0].value}:{sid.value}")
            if sid in live_ver and live_ver[sid] != alias.input_state.version:
                raise ModelingError(f"state_version_discontinuity:{rank}:{sid.value}:{live_ver[sid]}!={alias.input_state.version}")
            live_ver[sid] = alias.output_state.version
            aliases += 1
    if open_tx:
        sid, (tx_id, _, _) = next(iter(open_tx.items()))
        raise ModelingError(f"unclosed_state_transaction:{rank}:{tx_id.value}:{sid.value}")
    return len(live_ver), aliases, committed, rolled_back


def _verify_state_and_event_graph(
    graph: LogicalModelGraph,
) -> tuple[StateEventVerificationReceipt, list[tuple[LogicalNodeKey, LogicalNodeKey]]]:
    handles = aliases = committed = rolled_back = pairs = 0
    all_event_edges: list[tuple[LogicalNodeKey, LogicalNodeKey]] = []
    for rank, rank_nodes in graph.nodes_by_rank:
        ordered, event_edges, rank_pairs = _verify_rank_events(rank, rank_nodes)
        all_event_edges.extend(event_edges)
        h, a, c, r = _verify_rank_state(rank, ordered)
        handles, aliases, committed, rolled_back, pairs = handles + h, aliases + a, committed + c, rolled_back + r, pairs + rank_pairs
    return StateEventVerificationReceipt(handles, aliases, committed, rolled_back, pairs), all_event_edges


def verify_state_and_event_invariants(graph: LogicalModelGraph) -> StateEventVerificationReceipt:
    """Independently verify state version continuity, transaction rollback balance, and cross-stream events."""
    return _verify_state_and_event_graph(graph)[0]


def _validate_node_tensor_inputs(
    replica: int,
    node: LogicalOpNode,
    ip_pairs: list[tuple[str, str]],
    nodes: dict[LogicalNodeKey, LogicalOpNode],
    by_id: dict[str, list[LogicalNodeKey]],
    resolve: Callable[[str, int], LogicalNodeKey],
) -> None:
    is_attn_or_store = node.semantic_kind in _DIRECTED_KV_ROLES or bool(node.ports.kv_ports)
    if not is_attn_or_store:
        return
    ti_list = node.ports.tensor_inputs
    ti_internal = [(idx, t) for idx, t in enumerate(ti_list) if t.producer.present]
    for pos_idx, (ti_idx, tensor_in) in enumerate(ti_internal):
        t_src = tensor_in.producer.value.value
        t_port = tensor_in.producer_port.value.value if tensor_in.producer_port.present else ""
        if t_src not in by_id:
            raise ModelingError(
                f"unresolved_tensor_input_producer:{replica}:{node.op_id}:{tensor_in.port.value}:{t_src}"
            )
        expected = (
            ip_pairs[ti_idx]
            if len(ti_list) == len(ip_pairs) and ti_idx < len(ip_pairs)
            else (ip_pairs[pos_idx] if pos_idx < len(ip_pairs) else None)
        )
        if expected is not None and (t_src != expected[0] or (t_port and t_port != expected[1])):
            raise ModelingError(
                f"tensor_input_producer_mismatch:{replica}:{node.op_id}:{tensor_in.port.value}:"
                f"({t_src},{t_port})!=({expected[0]},{expected[1]})"
            )
        prod_key = resolve(t_src, replica)
        p_outs = [o for o in nodes[prod_key].logical_outputs if (o.name == t_port if t_port else True)]
        if t_port and len(p_outs) != 1:
            raise ModelingError(
                f"invalid_tensor_input_producer_port:{replica}:{node.op_id}:{tensor_in.port.value}:{t_src}:{t_port}"
            )
        if t_port and len(p_outs) == 1 and tensor_in.layout.present and tensor_in.shape.present:
            p_out = p_outs[0]
            lay = tensor_in.layout.value
            p_elems, t_elems = prod(p_out.shape), prod(tensor_in.shape.value)
            if lay.offset > 0:
                if lay.offset + t_elems > p_elems:
                    raise ModelingError(
                        f"tensor_input_slice_out_of_bounds:{replica}:{node.op_id}:{tensor_in.port.value}:"
                        f"{lay.offset}+{t_elems}>{p_elems}"
                    )
                if lay.storage_shape.present and lay.storage_shape.value != p_out.shape:
                    raise ModelingError(
                        f"tensor_input_storage_shape_mismatch:{replica}:{node.op_id}:{tensor_in.port.value}:"
                        f"{lay.storage_shape.value}!={p_out.shape}"
                    )
            elif (
                is_attn_or_store
                and lay.storage_shape.present
                and lay.storage_shape.value == tensor_in.shape.value
                and not lay.storage_elements.present
                and p_elems != t_elems
            ):
                raise ModelingError(
                    f"tensor_input_shape_mismatch:{replica}:{node.op_id}:{tensor_in.port.value}:"
                    f"{tensor_in.shape.value}!={p_out.shape}"
                )


def _validate_node_kv_slot_roles(
    replica: int,
    node: LogicalOpNode,
    ip_sorted: list[tuple[int, str, str]],
    nodes: dict[LogicalNodeKey, LogicalOpNode],
    resolve: Callable[[str, int], LogicalNodeKey],
) -> None:
    ti_list = node.ports.tensor_inputs
    kv_ports = node.ports.kv_ports
    aliases = node.state_aliases
    for index, source, output in ip_sorted:
        prod_node = nodes[resolve(source, replica)]
        prod_plane = _kv_producer_plane(prod_node, output)
        consumer_planes: set[str] = set()
        if index < len(ti_list) and (tp := _kv_port_plane(ti_list[index].port.value)):
            consumer_planes.add(tp)
        if (
            node.semantic_kind == "cache_store"
            and len(kv_ports) == len(ip_sorted)
            and index < len(kv_ports)
            and (kp := _kv_port_plane(kv_ports[index].port.value))
        ):
            consumer_planes.add(kp)
        if (
            node.semantic_kind == "cache_store"
            and len(aliases) == len(ip_sorted)
            and index < len(aliases)
            and (sp := _kv_port_plane(aliases[index].input_state.plane))
        ):
            consumer_planes.add(sp)
        if (
            not ti_list
            and index < len(node.logical_inputs)
            and (lp := _kv_port_plane(node.logical_inputs[index].name))
        ):
            consumer_planes.add(lp)
        if prod_plane and consumer_planes and "kv_k" in (consumer_planes | {prod_plane}) and "kv_v" in (
            consumer_planes | {prod_plane}
        ):
            raise ModelingError(
                f"kv_consumer_producer_plane_mismatch:{replica}:{node.op_id}:{index}:{source}:{output}"
            )


def _validate_dcp_exchange(node: LogicalOpNode) -> None:
    """Re-derive directional traffic and preserve the two distinct FP32 softmax roles."""
    shard = node.sharding
    if node.semantic_kind == "alltoall" and shard.comm_axis.present and shard.comm_axis.value.value == "dcp":
        ranks = shard.comm_group_size.value_or(0)
        if ranks < 2 or len(node.logical_inputs) != 1 or len(node.logical_outputs) != 1:
            raise ModelingError(f"dcp_alltoall_geometry:{node.op_id}:{ranks}")
        source, received = node.logical_inputs[0], node.logical_outputs[0]
        size = prod(source.shape) * dtype_bytes(source.dtype)
        memory = node.execution.memory
        if (size <= 0 or size % ranks or source.shape != received.shape or source.dtype != received.dtype
                or size != source.logical_bytes or size != received.logical_bytes
                or memory.api_bytes_per_rank.value_or(0) != size or memory.row_bytes.value_or(0) * ranks != size
                or shard.wire_bytes.value_or(0) * ranks != size * (ranks - 1)):
            raise ModelingError(f"dcp_alltoall_bytes:{node.op_id}:{size}:{ranks}")
    if node.semantic_kind != "elementwise":
        return
    inputs = node.ports.tensor_inputs
    if not any(t.port.value in {"softmax_max", "softmax_sum", "lse"} for t in inputs):
        return
    roles = tuple(t.port.value for t in inputs)
    if roles not in {("x", "softmax_max", "softmax_sum"), ("x", "lse")} or not inputs[0].producer.present:
        raise ModelingError(f"dcp_statistic_binding:{node.op_id}:{roles}")
    producer = inputs[0].producer.value
    outputs = tuple("output" if i == 0 else role for i, role in enumerate(roles))
    if (sorted(node.input_producers) != [(i, producer.value, port) for i, port in enumerate(outputs)]
            or tuple((b.producer, b.port.value) for b in node.ports.input_bindings.value_or(()))
            != tuple((producer, port) for port in outputs)
            or any(t.producer != inputs[0].producer or not t.producer_port.present
                   or t.producer_port.value.value != port for t, port in zip(inputs, outputs, strict=True))):
        raise ModelingError(f"dcp_statistic_binding:{node.op_id}:{roles}")


def _validate_node_directed_edges(
    replica: int,
    node: LogicalOpNode,
    nodes: dict[LogicalNodeKey, LogicalOpNode],
    by_id: dict[str, list[LogicalNodeKey]],
    resolve: Callable[[str, int], LogicalNodeKey],
    external_dependencies: frozenset[str],
    explicit_port_edges: tuple[LogicalPortEdge, ...],
) -> None:
    is_attn_or_store = node.semantic_kind in _DIRECTED_KV_ROLES
    _validate_dcp_exchange(node)
    has_explicit_edges = any(edge.consumer_op_id.value == node.op_id for edge in explicit_port_edges)
    if (is_attn_or_store or bool(node.ports.kv_ports)) and not node.input_producers and not has_explicit_edges:
        has_typed_inputs = (
            (node.ports.input_bindings.present and bool(node.ports.input_bindings.value))
            or any(t.producer.present for t in node.ports.tensor_inputs)
            or any(sv.producer.present for sv in node.logical_attrs.source_views)
            or (is_attn_or_store and bool(node.data_deps) and bool(node.logical_inputs))
        )
        if has_typed_inputs:
            raise ModelingError(f"missing_positional_input_producers:{replica}:{node.op_id}")
    if node.data_deps or (is_attn_or_store and node.ports.tensor_inputs):
        for _, source, _ in node.input_producers:
            if source not in node.data_deps and source not in external_dependencies:
                raise ModelingError(f"missing_data_dep_for_producer:{replica}:{node.op_id}:{source}")
    ip_sorted = sorted(node.input_producers)
    ip_pairs = [(src, out) for _, src, out in ip_sorted]
    if node.ports.input_bindings.present and node.ports.input_bindings.value and (
        is_attn_or_store or bool(node.ports.kv_ports)
    ):
        ib_pairs = [(b.producer.value, b.port.value) for b in node.ports.input_bindings.value]
        all_ib_exist = all(src in by_id for src, _ in ib_pairs)
        if not all_ib_exist:
            raise ModelingError(f"unresolved_typed_input_binding:{replica}:{node.op_id}")
        filtered_ib: list[tuple[str, str]] = [
            (src, port)
            for src, port in ib_pairs
            if not (port == "pool" and nodes[resolve(src, replica)].semantic_kind == "barrier")
        ]
        if len(filtered_ib) > len(ip_pairs) or filtered_ib != ip_pairs[:len(filtered_ib)]:
            raise ModelingError(f"logical_input_binding_mismatch:{replica}:{node.op_id}:{ib_pairs}!={ip_pairs}")
    _validate_node_tensor_inputs(replica, node, ip_pairs, nodes, by_id, resolve)
    ti_by_port = {t.port.value: t for t in node.ports.tensor_inputs}
    if is_attn_or_store or bool(node.ports.kv_ports):
        for sv in node.logical_attrs.source_views:
            if not sv.producer.present:
                continue
            sv_src = sv.producer.value.value
            sv_port = sv.producer_port.value.value if sv.producer_port.present else ""
            matched_ti = ti_by_port.get(sv.port.value)
            if matched_ti is not None and matched_ti.producer.present and (
                matched_ti.producer.value.value != sv_src
                or (sv_port and matched_ti.producer_port.present and matched_ti.producer_port.value.value != sv_port)
            ):
                raise ModelingError(f"source_view_producer_mismatch:{replica}:{node.op_id}:{sv.port.value}")
            if not any(src == sv_src and (not sv_port or out == sv_port) for _, src, out in ip_sorted):
                raise ModelingError(
                    f"source_view_missing_from_input_producers:{replica}:{node.op_id}:{sv.port.value}:{sv_src}"
                )
    for aff in node.ports.affine_realizations:
        matched_ti = ti_by_port.get(aff.port_name)
        if matched_ti is None or not matched_ti.producer.present or not aff.operand_port:
            continue
        if matched_ti.producer_port.present and matched_ti.producer_port.value.value != aff.operand_port:
            raise ModelingError(
                f"affine_realization_port_mismatch:{replica}:{node.op_id}:{aff.port_name}:"
                f"{aff.operand_port}!={matched_ti.producer_port.value.value}"
            )
        if aff.source.present and matched_ti.layout.present:
            elem_bits = int(dtype_bytes(aff.required_dtype) * _BITS_PER_BYTE)
            if elem_bits > 0 and aff.source.value.base_offset_bits != matched_ti.layout.value.offset * elem_bits:
                raise ModelingError(f"affine_realization_offset_mismatch:{replica}:{node.op_id}:{aff.port_name}")
    _validate_node_kv_slot_roles(replica, node, ip_sorted, nodes, resolve)


def _validate_graph_directed_edges(
    nodes: dict[LogicalNodeKey, LogicalOpNode],
    by_id: dict[str, list[LogicalNodeKey]],
    resolve: Callable[[str, int], LogicalNodeKey],
    external_dependencies: frozenset[str],
    explicit_port_edges: tuple[LogicalPortEdge, ...],
) -> None:
    for (replica, _), node in nodes.items():
        _validate_node_directed_edges(
            replica, node, nodes, by_id, resolve, external_dependencies, explicit_port_edges
        )


def admit_logical_graph(
    graph: LogicalModelGraph, ledger: SourceObligationLedger, *,
    port_edges: tuple[LogicalPortEdge, ...] = (),
    graph_input_bindings: tuple[DirectedInputBinding, ...] = (),
    graph_state_transitions: tuple[StateTransitionObligation, ...] = (),
    graph_published_exits: tuple[PublishedExitObligation, ...] = (),
    root_op_ids: tuple[str, ...] = (),
    materialized_boundary: bool = False,
) -> VerifiedLogicalProgram:
    """Enforce PortsClosed and the live slice in INV-LEDGER-PORT-BIJECTION."""
    nodes: dict[LogicalNodeKey, LogicalOpNode] = {}
    by_id: dict[str, list[LogicalNodeKey]] = defaultdict(list)
    for rank, rank_nodes in graph.nodes_by_rank:
        for node in rank_nodes:
            key = (rank, node.op_id)
            if key in nodes:
                raise ModelingError(f"duplicate_logical_op_id:{rank}:{node.op_id}")
            nodes[key] = node
            by_id[node.op_id].append(key)

    extracted = list(graph_input_bindings)
    for (replica, _), node in nodes.items():
        for attached in node.source_bindings:
            binding = attached.binding
            if (binding.consumer_replica != replica or attached.consumer_op_id != node.op_id
                    or (binding.consumer_role != "entry" and binding.consumer_layer_exec_idx.present
                        and binding.consumer_layer_exec_idx.value != node.layer_idx)):
                raise ModelingError("logical_obligation_bijection_mismatch:input_bindings")
            extracted.append(binding)
    if Counter(extracted) != Counter(ledger.input_bindings):
        raise ModelingError("logical_obligation_bijection_mismatch:input_bindings")

    def resolve(op_id: str, rank: int) -> LogicalNodeKey:
        key = (rank, op_id)
        if key in nodes:
            return key
        matches = by_id.get(op_id, ())
        if len(matches) != 1:
            raise ModelingError(f"unresolved_logical_producer:{rank}:{op_id}")
        return matches[0]

    external_dependencies = frozenset({"analysis_input"}) if (
        materialized_boundary and ledger.boundary.scope == "body"
        and any(row.consumer_role == "entry" for row in extracted)
    ) else frozenset()
    parents = {
        key: {resolve(dep, key[0]) for dep in (*node.data_deps, *node.control_deps)
              if dep not in external_dependencies}
        for key, node in nodes.items()
    }
    for key, node in nodes.items():
        used_inputs = set()
        for index, source, output in node.input_producers:
            if index in used_inputs or not 0 <= index < len(node.logical_inputs):
                raise ModelingError(f"invalid_logical_input_binding:{key}:{index}")
            used_inputs.add(index)
            producer = resolve(source, key[0])
            operand = node.logical_inputs[index]
            outputs = [port for port in nodes[producer].logical_outputs if port.name == output]
            if operand.name != output or len(outputs) != 1:
                raise ModelingError(f"invalid_logical_producer_port:{key}:{index}:{source}:{output}")
            if outputs[0].dtype != operand.dtype:
                raise ModelingError(f"logical_port_dtype_mismatch:{key}:{index}:{outputs[0].dtype}!={operand.dtype}")
            parents[key].add(producer)

    _, cross_stream_edges = _verify_state_and_event_graph(graph)
    for rec_key, wait_key in cross_stream_edges:
        parents[wait_key].add(rec_key)

    source_bindings: dict[tuple[int, PortName], list[DirectedInputBinding]] = defaultdict(list)
    if port_edges:
        for binding in extracted:
            source_bindings[binding.consumer_replica, binding.consumer_port].append(binding)
    for edge in port_edges:
        producers = by_id.get(edge.producer_op_id.value, ())
        consumers = by_id.get(edge.consumer_op_id.value, ())
        if not producers or not consumers:
            raise ModelingError(f"dangling_logical_port_edge:{edge}")
        for producer in producers:
            out = [port for port in nodes[producer].logical_outputs if port.name == edge.producer_port.value]
            if len(out) != 1 or out[0].dtype != edge.dtype:
                raise ModelingError(f"invalid_logical_output_port:{producer}:{edge.producer_port.value}:{edge.dtype}")
        for consumer in consumers:
            node = nodes[consumer]
            ti_ports = node.ports.tensor_inputs
            ti_unique = len(ti_ports) == len(node.logical_inputs) and len({t.port.value for t in ti_ports}) == len(ti_ports)
            if ti_unique and any(t.port.value == edge.consumer_port.value for t in ti_ports):
                input_indices = [i for i, t in enumerate(ti_ports) if t.port.value == edge.consumer_port.value]
            else:
                input_indices = [i for i, port in enumerate(node.logical_inputs) if port.name == edge.consumer_port.value]
            if len(input_indices) != 1 or node.logical_inputs[input_indices[0]].dtype != edge.dtype:
                raise ModelingError(f"invalid_logical_input_port:{consumer}:{edge.consumer_port.value}:{edge.dtype}")
            source = edge.producer_op_id.value
            output = edge.producer_port.value
            for index, expected_source, expected_output in node.input_producers:
                if index == input_indices[0] and (source, output) != (expected_source, expected_output):
                    raise ModelingError(f"invalid_logical_producer_port:{consumer}:{index}:{source}:{output}")
            bindings = tuple(
                binding for binding in source_bindings.get((consumer[0], edge.consumer_port), ())
                if binding.consumer_role in (node.op_id, node.role, node.semantic_kind, node.quant_role)
                and binding.consumer_layer_exec_idx.value_or(node.layer_idx) == node.layer_idx
                and binding.consumer_native_layer_id.value_or(node.native_layer_id.value_or(node.layer_idx))
                == node.native_layer_id.value_or(node.layer_idx)
            )
            if bindings and any(binding.source_id.value != source for binding in bindings):
                raise ModelingError(f"invalid_logical_producer_port:{consumer}:{input_indices[0]}:{source}:{output}")
            prod_node = nodes[resolve(source, consumer[0])]
            planes = {
                _kv_port_plane(edge.consumer_port.value), _kv_port_plane(output),
                _kv_producer_plane(prod_node, output),
                *(_kv_port_plane(binding.plane_kind) for binding in bindings),
            }
            if "kv_k" in planes and "kv_v" in planes:
                raise ModelingError(f"invalid_logical_producer_port:{consumer}:{input_indices[0]}:{source}:{output}")
            parents[consumer].add(resolve(source, consumer[0]))

    roots: set[LogicalNodeKey] = set()
    transitions = list(graph_state_transitions)
    exits = list(graph_published_exits)
    for key, native, plane, resident, write, before, after in graph.state_effects:
        transition = StateTransitionObligation(key[0], native, plane, resident, write, before, after)
        if key not in nodes or not _state_root(key[0], nodes[key], transition):
            raise ModelingError(f"invalid_logical_state_owner:{key}:{transition.plane_kind}")
        if nodes[key].semantic_kind == "barrier" and not any(
            parent[0] == key[0] and nodes[parent].layer_idx == nodes[key].layer_idx
            and nodes[parent].semantic_kind == "cache_store" and plane in logical_state_planes(nodes[parent])
            for parent in parents[key]
        ):
            raise ModelingError(f"invalid_logical_state_owner:{key}:{transition.plane_kind}")
        transitions.append(transition)
        # A zero-launch publication binds the physical writers to a layer.
        # Its state ledger entry proves ownership, not component liveness.
        if not materialized_boundary or nodes[key].execution.recurrent.state_contract != Slot.of("state_publish"):
            roots.add(key)
    for key, output, exit_id, port_name, shape in graph.published_outputs:
        if key not in nodes:
            raise ModelingError(f"dangling_published_exit:{key}")
        ports = [port for port in nodes[key].logical_outputs if port.name == output]
        if len(ports) != 1 or prod(ports[0].shape) != prod(shape):
            raise ModelingError(f"invalid_published_exit_port:{key}:{output}")
        if exit_id.startswith(f"replica{key[0]}.call.") and (
            exit_id != call_exit_id(key, port_name) or not nodes[key].publishes_call_output(port_name)
        ):
            raise ModelingError(f"invalid_published_call_exit:{key}:{exit_id}:{port_name}")
        exits.append(PublishedExitObligation(NodeId(exit_id), PortName(port_name), DTypeCode(ports[0].dtype), shape))
        roots.add(key)
    for name, actual, expected in (
        ("state_transitions", transitions, ledger.state_transitions),
        ("published_exits", exits, ledger.published_exits),
    ):
        if Counter(actual) != Counter(expected):
            raise ModelingError(f"logical_obligation_bijection_mismatch:{name}")

    for exit in graph_published_exits:
        matches = by_id.get(exit.exit_node_id.value, ())
        if not matches:
            raise ModelingError(f"dangling_published_exit:{exit.exit_node_id.value}")
        for key in matches:
            outputs = [port for port in nodes[key].logical_outputs if port.name == exit.exit_port.value]
            if len(outputs) != 1 or (outputs[0].dtype, outputs[0].shape) != (exit.dtype, exit.logical_shape):
                raise ModelingError(f"invalid_published_exit_port:{key}:{exit.exit_port.value}")
            roots.add(key)

    if (materialized_boundary and ledger.formal_boundary.present
            and not isinstance(ledger.formal_boundary.value, SyntheticMicroGraphBoundary)):
        roots.update(key for key, node in nodes.items() if node.declares_component_exit)

    if root_op_ids:
        for op_id in root_op_ids:
            if op_id not in by_id:
                raise ModelingError(f"missing_logical_root:{op_id}")
            roots.update(by_id[op_id])
    if graph_state_transitions:
        state_owners: dict[tuple[int, int, StateObligationPlane], list[LogicalNodeKey]] = defaultdict(list)
        for key, node in nodes.items():
            for plane in logical_state_planes(node):
                state_owners[key[0], node.native_layer_id.value_or(node.layer_idx), plane].append(key)
        for transition in graph_state_transitions:
            owners = state_owners.get((transition.replica, transition.owner_native_layer_id, transition.plane_kind))
            valid_owners = tuple(key for key in owners or () if _state_root(key[0], nodes[key], transition))
            if not valid_owners:
                raise ModelingError(f"missing_state_transition_root:{transition}")
            roots.update(
                owner for owner in valid_owners
                if not materialized_boundary or nodes[owner].execution.recurrent.state_contract != Slot.of("state_publish")
            )

    live: set[LogicalNodeKey] = set()
    pending = list(roots)
    while pending:
        key = pending.pop()
        if key not in live:
            live.add(key)
            pending.extend(parents[key] - live)
    dead = {op_id for rank, op_id in nodes.keys() - live}
    if dead:
        raise DeadObligationNodeError(f"dead_obligation_nodes:{sorted(dead)}")

    _validate_graph_directed_edges(nodes, by_id, resolve, external_dependencies, port_edges)
    for key, node in nodes.items():
        has_cache_dep = node.semantic_kind in _KV_ATTENTION_KINDS and any(
            source[1] in node.data_deps and nodes[source].semantic_kind in {"cache_store", "kv_compress_epilog"}
            for source in parents[key]
        )
        reconcile_attention_node_geometries(
            node,
            require_kv_ports=node_requires_kv_port_geometries(
                node, materialized_boundary=materialized_boundary, has_cache_dep=has_cache_dep,
            ),
        )

    payload = graph.graph_payload_sha256
    derived_edges = derive_directed_port_edges(graph)
    canonical_edges = (
        derived_edges
        if not port_edges
        else tuple(sorted({*port_edges, *derived_edges}, key=canonical_sha256))
    )
    sorted_roots = tuple(sorted(roots))
    witness = _compute_program_witness(payload, ledger, canonical_edges, sorted_roots)
    return VerifiedLogicalProgram(
        graph,
        ledger,
        witness,
        payload,
        _ADMISSION_CAPABILITY,
        admitted_port_edges=canonical_edges,
        admitted_root_keys=sorted_roots,
        admitted_root_op_ids=root_op_ids,
        materialized_boundary=materialized_boundary,
    )
