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
from collections.abc import Sequence
from dataclasses import dataclass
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
from .domain_types import SymbolName
from .leaf_linkage import StorageFormat
from .leaf_specs import TRITON_QK_NORM_ROPE_CACHE_ABI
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
from .op_semantics import RecurrentSemantics
from .subgraph_conservation import SubgraphDemandLedger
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


@dataclass(frozen=True, slots=True)
class VerifiedLogicalProgram:
    graph: LogicalModelGraph
    ledger: SourceObligationLedger
    witness_sha256: str
    graph_payload_sha256: str
    _token: _AdmissionCapabilityToken

    def __post_init__(self) -> None:
        if self._token is not _ADMISSION_CAPABILITY:
            raise ModelingError("forged_verified_logical_program")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "graph": encode(self.graph),
            "ledger": encode(self.ledger),
            "witness_sha256": encode(self.witness_sha256),
            "graph_payload_sha256": encode(self.graph_payload_sha256),
            "_token": encode(self._token),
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


def _kv_port_plane(port: str) -> str:
    if port in {"k", "key", "out_k", "key_cache", "k_proj", "key_proj", "kv_k"}:
        return "kv_k"
    if port in {"v", "value", "out_v", "value_cache", "v_proj", "value_proj", "kv_v"}:
        return "kv_v"
    return ""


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
            planes = {
                _kv_port_plane(edge.consumer_port.value), _kv_port_plane(output),
                _kv_port_plane(source.rsplit("/", 1)[-1].rsplit(".", 1)[-1]),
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
            roots.update(valid_owners)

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
    payload = graph.graph_payload_sha256
    witness = canonical_sha256((payload, ledger, tuple(sorted(map(canonical_sha256, port_edges))), tuple(sorted(roots))))
    return VerifiedLogicalProgram(graph, ledger, witness, payload, _ADMISSION_CAPABILITY)
