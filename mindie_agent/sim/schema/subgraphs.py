# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed canonical subgraph vocabulary and tensor/state/event port contracts.

[Role]
  Define the finite semantic subgraph-kind vocabulary and the typed ports
  shared by model, framework and native program fragments.  ``StatePortSpec``
  carries ownership/readiness instead of an untyped owner dictionary;
  ``TensorPortSpec``/``EventPortSpec``/``PortSet`` are the common fragment
  ports.

[Invariants]
  * Port records are immutable; all mappings become tuples.
  * Port names are unique inside one ``PortSet`` so a binding has one target.
    Direction, scope and readiness are explicit; a tensor port never infers a
    dtype or layout from another value.
  * A consumer state port must declare a producer and a readiness contract;
    this module validates records, never device work.
  * Unknown kinds/variants fail loudly.

[Timeouts & Locks]
  Pure immutable record construction and bounded validation.  No waits, I/O,
  locks, device probes or weight loading.

[Side-Effect Policy]
  No filesystem/network/global mutation; only new frozen records are returned.
"""

from __future__ import annotations

import graphlib
import hashlib
import json
from dataclasses import dataclass
from typing import Literal, Protocol, TypeVar

from mindie_agent.sim.ir.linear_sharding import AxisPartition, DirectedTransfer, ReshardStep
from mindie_agent.sim.ir.logical_graph import SuperKernelRegionSpec as SuperKernelRegionSpec
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot

from .common import ModelingError, _int, _text
from .parallel import ReshardAction, TensorShardingSpec

#: The 30 canonical subgraph families under their paper / vLLM / DiT names.
#: Unknown mechanisms must remain an explicit coverage hole rather than being
#: folded into one of these entries.  Attention is split by the mechanism the
#: kernel actually executes (MHA/GQA/MQA versus latent MLA/DSA versus
#: window-compressed SWA/CSA/CSA2/HCA versus linear GDN/KDA), not by a numeric
#: family code.
SUBGRAPH_KINDS: tuple[str, ...] = (
    "vocab_parallel_embedding",
    "layernorm",
    "kv_cache",
    "kv_compressor",
    "indexer_prolog",
    "lightning_indexer",
    "mlp",
    "moe_router",
    "moe_token_dispatcher",
    "routed_experts",
    "shared_experts",
    "hyper_connection",
    "attn_residual",
    "per_layer_embedding",
    "lm_head_sampler",
    "spec_decode",
    "mm_encoder_projector",
    "mha_attention",
    "gqa_attention",
    "mqa_attention",
    "attention",
    "mla_attention",
    "dsa_attention",
    "swa_attention",
    "csa_attention",
    "csa2_attention",
    "hca_attention",
    "gdn_linear_attn",
    "kda_linear_attn",
    "dit_denoise_block",
)

SUBGRAPH_KIND_SET = frozenset(SUBGRAPH_KINDS)

#: Standard (softmax) attention kinds; the ``attention`` member is the
#: shape-free fallback used when a plan declares no head geometry.
STANDARD_ATTENTION_KINDS: frozenset[str] = frozenset({
    "mha_attention", "gqa_attention", "mqa_attention", "attention",
})

#: Latent attention kinds: uncompressed MLA and sparse (DSA) latent MLA.
LATENT_ATTENTION_KINDS: frozenset[str] = frozenset({
    "mla_attention", "dsa_attention",
})

#: Window and compressed-sparse attention kinds (SWA plus the compressed
#: branches that merge a window and a compressed-KV result through LSE).
WINDOW_SPARSE_ATTENTION_KINDS: frozenset[str] = frozenset({
    "swa_attention", "csa_attention", "csa2_attention", "hca_attention",
})

#: Compressed branches only (SWA is a window branch without compression).
COMPRESSED_ATTENTION_KINDS: frozenset[str] = frozenset({
    "csa_attention", "csa2_attention", "hca_attention",
})

#: Linear-attention kinds with a recurrent state instead of a KV cache.
LINEAR_ATTENTION_KINDS: frozenset[str] = frozenset({
    "gdn_linear_attn", "kda_linear_attn",
})

#: Kinds that may execute the standard softmax attention macro (including the
#: window-only SWA schedule, which shares that macro and its qkv_norm_rope
#: fusion).  The window/compressed macro is *not* part of this set even when
#: it emits ``swa_attention`` for a compression-free plan.
SOFTMAX_ATTENTION_KINDS: frozenset[str] = STANDARD_ATTENTION_KINDS | frozenset({
    "swa_attention",
})

#: Every kind that executes an attention (or linear-attention) core.
ALL_ATTENTION_KINDS: frozenset[str] = (
    STANDARD_ATTENTION_KINDS | LATENT_ATTENTION_KINDS
    | WINDOW_SPARSE_ATTENTION_KINDS | LINEAR_ATTENTION_KINDS
)

#: Kinds that read a KV cache; a draft/verify stage needs one of these.
KV_READING_ATTENTION_KINDS: frozenset[str] = frozenset({
    "mha_attention", "gqa_attention", "mqa_attention", "attention",
    "mla_attention", "dsa_attention",
    "swa_attention", "csa_attention", "csa2_attention", "hca_attention",
})

#: MoE kinds that form the routed/shared expert execution chain.
MOE_KINDS: frozenset[str] = frozenset({
    "moe_router", "moe_token_dispatcher", "routed_experts", "shared_experts",
})

_PORT_DIRECTIONS = frozenset({"in", "out", "inout"})
_PORT_SCOPES = frozenset({"operator", "layer", "stage", "request", "cohort"})
_PORT_READINESS = frozenset({
    "producer_complete", "same_invocation", "previous_iteration", "external",
})

#: Event ports name the causality a fragment waits for or publishes.
EVENT_PORT_KINDS = frozenset({
    "ready", "complete", "commit", "release", "grant", "record", "wait",
})


class _Port(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def direction(self) -> str: ...

    @property
    def is_producer(self) -> bool: ...

    @property
    def is_consumer(self) -> bool: ...


P = TypeVar("P", bound=_Port)


def _validate_port_group(ports: tuple[P, ...], cls: type[P], group: str, names: dict[str, str]) -> None:
    reason = f"port_set_{group}_invalid"
    if not isinstance(ports, tuple) or not all(isinstance(port, cls) for port in ports):
        raise ModelingError(reason)
    group_names = [port.name for port in ports]
    if len(set(group_names)) != len(group_names):
        raise ModelingError(f"{reason}:duplicate_port")
    for port in ports:
        if not (port.is_consumer if group.endswith("_in") else port.is_producer):
            raise ModelingError(f"port_set_direction_mismatch:{group}:{port.name}:{port.direction}")
        if port.name in names:
            raise ModelingError(f"port_set_name_duplicate:{port.name}:{names[port.name]}:{group}")
        names[port.name] = group


@dataclass(frozen=True)
class StatePortSpec:
    """One typed state/production port of a subgraph.

    ``owner`` is ``self`` or ``layer:<n>``/``stage:<n>``; ``readiness`` states
    which completion edge a consumer must observe.  A port describes a
    dependency and a representation, not device traffic by itself.
    """

    name: str
    direction: str
    representation: str
    scope: str = "layer"
    owner: str = "self"
    readiness: str = "producer_complete"
    unit: str = ""
    persistent: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ModelingError("state_port_name_invalid")
        if self.direction not in _PORT_DIRECTIONS:
            raise ModelingError(f"state_port_direction_invalid:{self.direction}")
        if self.scope not in _PORT_SCOPES:
            raise ModelingError(f"state_port_scope_invalid:{self.scope}")
        if self.readiness not in _PORT_READINESS:
            raise ModelingError(f"state_port_readiness_invalid:{self.readiness}")
        if not isinstance(self.representation, str) or not self.representation.strip():
            raise ModelingError(f"state_port_representation_invalid:{self.name}")
        if not isinstance(self.owner, str):
            raise ModelingError(f"state_port_owner_invalid:{self.name}")
        if not isinstance(self.unit, str):
            raise ModelingError(f"state_port_unit_invalid:{self.name}")

    @property
    def is_producer(self) -> bool:
        return self.direction in {"out", "inout"}

    @property
    def is_consumer(self) -> bool:
        return self.direction in {"in", "inout"}

    def to_dict(self) -> JsonObject:
        return {
            "name": self.name, "direction": self.direction,
            "representation": self.representation, "scope": self.scope,
            "owner": self.owner, "readiness": self.readiness,
            "unit": self.unit, "persistent": self.persistent,
        }


@dataclass(frozen=True)
class TensorPortSpec:
    """A typed tensor input/output of a fragment or subgraph.

    ``dtype``/``layout_kind`` describe this value's own representation; they
    are never inherited from a model-level activation dtype.  ``optional``
    marks a port that may be absent, not a port whose value may be guessed.
    """

    name: str
    direction: str
    representation: str
    dtype: str = ""
    layout_kind: str = "strided"
    scope: str = "operator"
    owner: str = "self"
    readiness: str = "producer_complete"
    optional: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ModelingError("tensor_port_name_invalid")
        if self.direction not in _PORT_DIRECTIONS:
            raise ModelingError(f"tensor_port_direction_invalid:{self.direction}")
        if self.scope not in _PORT_SCOPES:
            raise ModelingError(f"tensor_port_scope_invalid:{self.scope}")
        if self.readiness not in _PORT_READINESS:
            raise ModelingError(f"tensor_port_readiness_invalid:{self.name}")
        if not isinstance(self.representation, str) or not self.representation.strip():
            raise ModelingError(f"tensor_port_representation_invalid:{self.name}")
        for field, value in (("dtype", self.dtype), ("layout_kind", self.layout_kind), ("owner", self.owner)):
            if not isinstance(value, str):
                raise ModelingError(f"tensor_port_{field}_invalid:{self.name}")
        if not self.layout_kind:
            raise ModelingError(f"tensor_port_layout_kind_invalid:{self.name}")
        if not isinstance(self.optional, bool):
            raise ModelingError(f"tensor_port_optional_invalid:{self.name}")

    @property
    def is_producer(self) -> bool:
        return self.direction in {"out", "inout"}

    @property
    def is_consumer(self) -> bool:
        return self.direction in {"in", "inout"}

    def to_dict(self) -> JsonObject:
        return {
            "name": self.name, "direction": self.direction,
            "representation": self.representation, "dtype": self.dtype,
            "layout_kind": self.layout_kind, "scope": self.scope,
            "owner": self.owner, "readiness": self.readiness,
            "optional": self.optional,
        }


@dataclass(frozen=True)
class EventPortSpec:
    """A typed event dependency or publication.

    ``generation`` identifies the recorded event instance; a consumer waits on
    that record, not on an arbitrary same-named historical event.
    """

    name: str
    direction: str
    event: str
    scope: str = "stage"
    owner: str = "self"
    readiness: str = "producer_complete"
    generation: Slot[int] = EMPTY_SLOT
    optional: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ModelingError("event_port_name_invalid")
        if self.direction not in _PORT_DIRECTIONS:
            raise ModelingError(f"event_port_direction_invalid:{self.direction}")
        if self.event not in EVENT_PORT_KINDS:
            raise ModelingError(f"event_port_kind_unknown:{self.event}")
        if self.scope not in _PORT_SCOPES:
            raise ModelingError(f"event_port_scope_invalid:{self.scope}")
        if self.readiness not in _PORT_READINESS:
            raise ModelingError(f"event_port_readiness_invalid:{self.name}")
        if not isinstance(self.owner, str):
            raise ModelingError(f"event_port_owner_invalid:{self.name}")
        if self.generation.present and (
                not isinstance(self.generation.value, int)
                or isinstance(self.generation.value, bool)
                or self.generation.value < 0):
            raise ModelingError(f"event_port_generation_invalid:{self.name}")
        if not isinstance(self.optional, bool):
            raise ModelingError(f"event_port_optional_invalid:{self.name}")

    @property
    def is_producer(self) -> bool:
        return self.direction in {"out", "inout"}

    @property
    def is_consumer(self) -> bool:
        return self.direction in {"in", "inout"}

    def to_dict(self) -> JsonObject:
        return {
            "name": self.name, "direction": self.direction,
            "event": self.event, "scope": self.scope, "owner": self.owner,
            "readiness": self.readiness, "generation": self.generation.value if self.generation.present else JsonNull.NULL,
            "optional": self.optional,
        }


@dataclass(frozen=True)
class PortSet:
    """The common tensor/state/event ports of one fragment.

    Names are unique across all six groups. Each group is an immutable tuple
    of the declared port type.
    """

    tensor_in: tuple[TensorPortSpec, ...] = ()
    tensor_out: tuple[TensorPortSpec, ...] = ()
    state_in: tuple[StatePortSpec, ...] = ()
    state_out: tuple[StatePortSpec, ...] = ()
    event_in: tuple[EventPortSpec, ...] = ()
    event_out: tuple[EventPortSpec, ...] = ()

    def __post_init__(self) -> None:
        names: dict[str, str] = {}
        _validate_port_group(self.tensor_in, TensorPortSpec, "tensor_in", names)
        _validate_port_group(self.tensor_out, TensorPortSpec, "tensor_out", names)
        _validate_port_group(self.state_in, StatePortSpec, "state_in", names)
        _validate_port_group(self.state_out, StatePortSpec, "state_out", names)
        _validate_port_group(self.event_in, EventPortSpec, "event_in", names)
        _validate_port_group(self.event_out, EventPortSpec, "event_out", names)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(port.name for group in (
            self.tensor_in, self.tensor_out, self.state_in, self.state_out,
            self.event_in, self.event_out) for port in group)

    def to_dict(self) -> JsonObject:
        return {
            "tensor_in": [port.to_dict() for port in self.tensor_in],
            "tensor_out": [port.to_dict() for port in self.tensor_out],
            "state_in": [port.to_dict() for port in self.state_in],
            "state_out": [port.to_dict() for port in self.state_out],
            "event_in": [port.to_dict() for port in self.event_in],
            "event_out": [port.to_dict() for port in self.event_out],
        }


def validate_kind(kind: str) -> str:
    if kind not in SUBGRAPH_KIND_SET:
        raise ModelingError(f"subgraph_kind_unknown:{kind}")
    return kind


StateSlotKind = Literal["standard_kv", "mla_latent_rope", "swa_window", "dsa_sparse_index", "linear_conv_recurrent", "recover_ssm_ring", "engram_ple_table", "stateless_dit"]
STATE_SLOT_KINDS: frozenset[str] = frozenset({
    "standard_kv", "mla_latent_rope", "swa_window", "dsa_sparse_index",
    "linear_conv_recurrent", "recover_ssm_ring", "engram_ple_table", "stateless_dit",
})
_STATE_SLOT_SCOPES = frozenset({"target", "draft", "diffusion"})
_STATE_SLOT_ACTIONS = frozenset({"read", "write", "read_write", "commit", "rollback", "none"})
SemanticRegionKind = Literal["norm_residual", "linear_projection", "softmax_attention", "latent_attention", "linear_attention", "moe_block", "embedding_table", "vision_projector", "dit_denoise", "reshard_collective", "speculative_control"]
SEMANTIC_REGION_KINDS: frozenset[str] = frozenset({
    "norm_residual", "linear_projection", "softmax_attention", "latent_attention", "linear_attention",
    "moe_block", "embedding_table", "vision_projector", "dit_denoise", "reshard_collective", "speculative_control",
})
_REGION_SCOPES = frozenset({"target", "draft", "vision", "diffusion"})
MOE_PHASE_NAMES = ("moe_route", "cross_rank_dispatch", "grouped_expert_gemm_up", "gated_activation", "grouped_expert_gemm_down", "cross_rank_combine")
MOE_PHASE_NAME_SET = frozenset(MOE_PHASE_NAMES)

@dataclass(frozen=True, slots=True)
class StateSlotRef:
    """1:1 foreign-key pointer into RuntimeQuantPlan CacheStateABI (zero duplicate byte math)."""
    slot_id: str
    kind: StateSlotKind
    scope: Literal["target", "draft", "diffusion"]
    native_layer: int
    cache_producer_key: str
    state_action: Literal["read", "write", "read_write", "commit", "rollback", "none"] = "read_write"
    rollback_depth: int = 0
    placement: Slot[TensorShardingSpec] = EMPTY_SLOT
    def __post_init__(self) -> None:
        if self.slot_id != _text(self.slot_id, "state_slot_id_invalid"):
            raise ModelingError("state_slot_id_invalid")
        _int(self.native_layer, "state_slot_layer_invalid", minimum=-1)
        depth = _int(self.rollback_depth, "state_slot_rollback_depth_invalid", minimum=0)
        if self.kind not in STATE_SLOT_KINDS or self.scope not in _STATE_SLOT_SCOPES or self.state_action not in _STATE_SLOT_ACTIONS or not isinstance(self.cache_producer_key, str) or (self.cache_producer_key.strip() == "") != (self.kind == "stateless_dit"):
            raise ModelingError(f"state_slot_invalid:{self.kind!r}:{self.scope!r}:{self.cache_producer_key!r}")
        if (depth > 0) != (self.kind == "recover_ssm_ring") or (self.placement.present and not isinstance(self.placement.value, TensorShardingSpec)):
            raise ModelingError(f"state_slot_rollback_or_placement_invalid:{self.kind!r}:{depth}")
        if self.cache_producer_key != self.cache_producer_key.strip():
            raise ModelingError("state_slot_cache_producer_key_invalid")

    def to_dict(self) -> JsonObject:
        return {
            "slot_id": self.slot_id, "kind": self.kind, "scope": self.scope,
            "native_layer": self.native_layer, "cache_producer_key": self.cache_producer_key,
            "state_action": self.state_action, "rollback_depth": self.rollback_depth,
            "placement": _sharding_fields(self.placement.value) if self.placement.present else JsonNull.NULL,
        }


@dataclass(frozen=True, slots=True)
class SemanticRegion:
    """Single-source pre-lowering semantic boundary over existing LogicalOpNode.op_id entries (ZERO FLOP/byte fields)."""
    region_id: str
    kind: SemanticRegionKind
    subgraph_kind: str
    scope: Literal["target", "draft", "vision", "diffusion"]
    stage: int
    layer: int
    op_ids: tuple[str, ...]
    entry_op_ids: tuple[str, ...] = ()
    exit_op_ids: tuple[str, ...] = ()
    sibling_group_key: str = ""
    state_slots: tuple[StateSlotRef, ...] = ()
    irreducible_reshards: tuple[ReshardAction, ...] = ()
    moe_phase_op_ids: tuple[tuple[str, tuple[str, ...]], ...] = ()
    replica: int = 0
    die: int = 0
    def __post_init__(self) -> None:
        validate_kind(self.subgraph_kind)
        _int(self.stage, "semantic_region_stage_invalid", minimum=0)
        _int(self.layer, "semantic_region_layer_invalid", minimum=-1)
        ops = tuple(_text(x, "semantic_region_op_id_invalid") for x in self.op_ids)
        slots, reshards = tuple(self.state_slots), tuple(self.irreducible_reshards)
        phases = tuple((_text(p, "moe_phase_name_invalid"), tuple(_text(o, "moe_phase_op_invalid") for o in oids)) for p, oids in self.moe_phase_op_ids)
        if self.kind not in SEMANTIC_REGION_KINDS or self.scope not in _REGION_SCOPES or not isinstance(self.sibling_group_key, str) or len(set(ops)) != len(ops):
            raise ModelingError(f"semantic_region_invalid:{self.region_id!r}:{self.kind!r}")
        if any(not isinstance(s, StateSlotRef) for s in slots) or any(not isinstance(r, ReshardAction) for r in reshards):
            raise ModelingError("semantic_region_attachments_invalid")
        if phases and (self.kind != "moe_block" or len({p for p, _ in phases}) != len(phases) or any(p not in MOE_PHASE_NAME_SET for p, _ in phases)):
            raise ModelingError(f"semantic_region_moe_phases_invalid:{self.region_id}")
        if self.region_id != _text(self.region_id, "semantic_region_id_invalid") or self.op_ids != ops:
            raise ModelingError("semantic_region_identity_requires_normalized_text")
        for ids in (self.entry_op_ids, self.exit_op_ids):
            for op_id in ids:
                if op_id != _text(op_id, "semantic_region_boundary_op_invalid"):
                    raise ModelingError("semantic_region_identity_requires_normalized_text")
        if self.moe_phase_op_ids != phases or self.state_slots != slots or self.irreducible_reshards != reshards:
            raise ModelingError("semantic_region_attachments_invalid")

    def to_dict(self) -> JsonObject:
        fields: JsonObject = {
            "region_id": self.region_id, "kind": self.kind, "subgraph_kind": self.subgraph_kind,
            "scope": self.scope, "stage": self.stage, "layer": self.layer,
            "op_ids": list(self.op_ids), "entry_op_ids": list(self.entry_op_ids), "exit_op_ids": list(self.exit_op_ids),
            "sibling_group_key": self.sibling_group_key,
            "state_slots": [slot.to_dict() for slot in self.state_slots],
            "irreducible_reshards": [_reshard_fields(action) for action in self.irreducible_reshards],
            "moe_phase_op_ids": [[phase, list(ids)] for phase, ids in self.moe_phase_op_ids],
        }
        if self.replica or self.die:
            fields.update(replica=self.replica, die=self.die)
        return fields


@dataclass(frozen=True, slots=True)
class SemanticRegionGraph:
    """Validated acyclic container of SemanticRegions for one step/program."""
    graph_id: str
    scope: Literal["target", "draft", "vision", "diffusion"]
    regions: tuple[SemanticRegion, ...]
    state_slots: tuple[StateSlotRef, ...] = ()
    def __post_init__(self) -> None:
        regs, slots = tuple(self.regions), tuple(self.state_slots)
        if self.scope not in _REGION_SCOPES or any(not isinstance(r, SemanticRegion) for r in regs) or any(not isinstance(s, StateSlotRef) for s in slots):
            raise ModelingError(f"semantic_graph_invalid:{self.graph_id!r}")
        if len({r.region_id for r in regs}) != len(regs) or len({s.slot_id for s in slots}) != len(slots):
            raise ModelingError(f"semantic_graph_duplicate_id:{self.graph_id}")
        if (self.graph_id != _text(self.graph_id, "semantic_graph_id_invalid")
                or self.regions != regs or self.state_slots != slots):
            raise ModelingError(f"semantic_graph_invalid:{self.graph_id!r}")
        producers = {oid: r.region_id for r in regs for oid in (r.exit_op_ids or r.op_ids)}
        deps = {r.region_id: {producers[o] for o in r.entry_op_ids if o in producers and producers[o] != r.region_id} for r in regs}
        try:
            tuple(graphlib.TopologicalSorter(deps).static_order())
        except graphlib.CycleError as exc:
            raise ModelingError(f"semantic_region_graph_cycle_detected:{self.graph_id}") from exc
    def canonical_digest(self) -> str:
        payload: JsonObject = {
            "graph_id": self.graph_id, "scope": self.scope,
            "regions": [region.to_dict() for region in self.regions],
            "state_slots": [slot.to_dict() for slot in self.state_slots],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=_wire_null)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _wire_null(value: JsonNull) -> None:
    if value is not JsonNull.NULL:
        raise TypeError(f"semantic_graph_wire_value_invalid:{value!r}")


def _partition_fields(partition: AxisPartition) -> JsonObject:
    width = partition.shard_width
    width_fields: JsonValue
    if isinstance(width, int):
        width_fields = width
    else:
        width_fields = {
            "kind": width.kind, "axis": {"entries": list(width.axis.entries)},
            "divisor": width.divisor, "explicit": width.explicit,
        }
    return {
        "tensor_dim": partition.tensor_dim, "mesh_axis": partition.mesh_axis, "shard_width": width_fields,
        "replication_factor": partition.replication_factor, "is_partial_sum": partition.is_partial_sum,
        "dim": {"entries": list(partition.dim.entries)}, "subgroup_stride": partition.subgroup_stride,
        "participant_groups": [list(group) for group in partition.participant_groups],
        "per_rank_extents": list(partition.per_rank_extents),
    }


def _sharding_fields(spec: TensorShardingSpec) -> JsonObject:
    return {
        "tensor_role": spec.tensor_role, "logical_shape": list(spec.logical_shape),
        "partitions": [_partition_fields(partition) for partition in spec.partitions],
        "group_ranks": list(spec.group_ranks), "mesh_axes": [[axis, width] for axis, width in spec.mesh_axes],
        "replication_groups": [list(group) for group in spec.replication_groups],
    }


def _transfer_fields(transfer: DirectedTransfer) -> JsonObject:
    return {
        "src_rank": transfer.src_rank, "dst_rank": transfer.dst_rank, "logical_bytes": transfer.logical_bytes,
        "wire_bytes": transfer.wire_bytes, "scale_bytes": transfer.scale_bytes,
    }


def _reshard_step_fields(step: ReshardStep) -> JsonObject:
    return {
        "collective": step.collective, "mesh_axis": step.mesh_axis, "participant_ranks": list(step.participant_ranks),
        "tensor_dim": {"entries": list(step.tensor_dim.entries)}, "max_rank_wire_bytes": step.max_rank_wire_bytes,
        "total_wire_bytes": step.total_wire_bytes,
        "directed_transfers": [_transfer_fields(row) for row in step.directed_transfers],
        "local_copy_bytes": step.local_copy_bytes, "link_tier": {"entries": list(step.link_tier.entries)},
        "resolves_partial_sum": step.resolves_partial_sum, "reason": step.reason,
    }


def _reshard_fields(action: ReshardAction) -> JsonObject:
    # Historical graph digests include the slots' physical wire shape.
    return {
        "kind": action.kind, "axis": action.axis, "group_width": action.group_width,
        "directional_bytes_per_rank": action.directional_bytes_per_rank, "irreducible": action.irreducible,
        "reason": action.reason, "op_id": action.op_id, "group_ranks": list(action.group_ranks),
        "directed_peer_bytes": [list(row) for row in action.directed_peer_bytes],
        "source_stage": {"entries": list(action.source_stage.entries)},
        "destination_stage": {"entries": list(action.destination_stage.entries)},
        "transport_rail_id": {"entries": list(action.transport_rail_id.entries)},
        "payload_elements": {"entries": list(action.payload_elements.entries)},
        "element_bits": {"entries": list(action.element_bits.entries)},
        "packed_bytes": {"entries": list(action.packed_bytes.entries)},
        "partition_shards": list(action.partition_shards), "local_copy_bytes": list(action.local_copy_bytes),
        "peer_matrix_bytes": [list(row) for row in action.peer_matrix_bytes],
        "source": {"entries": [_sharding_fields(spec) for spec in action.source.entries]},
        "target": {"entries": [_sharding_fields(spec) for spec in action.target.entries]},
        "steps": [_reshard_step_fields(step) for step in action.steps],
        "status": action.status, "supported": action.supported, "unsupported_reason": action.unsupported_reason,
        "total_wire_bytes_per_rank": action.total_wire_bytes_per_rank,
    }
