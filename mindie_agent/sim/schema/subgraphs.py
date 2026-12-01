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

from dataclasses import asdict, dataclass
import graphlib, hashlib, json
from typing import Any, Literal, get_args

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


def _typed_port_tuple(value: Any, cls: type, reason: str) -> tuple:
    if value is None:
        return ()
    if not isinstance(value, (tuple, list)):
        raise ModelingError(reason)
    result = tuple(value)
    if not all(isinstance(port, cls) for port in result):
        raise ModelingError(reason)
    names = [port.name for port in result]
    if len(set(names)) != len(names):
        raise ModelingError(f"{reason}:duplicate_port")
    return result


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

    def to_dict(self) -> dict[str, Any]:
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
        for field in ("dtype", "layout_kind", "owner"):
            if not isinstance(getattr(self, field), str):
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

    def to_dict(self) -> dict[str, Any]:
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
    generation: int | None = None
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
        if self.generation is not None and (
                not isinstance(self.generation, int)
                or isinstance(self.generation, bool)
                or self.generation < 0):
            raise ModelingError(f"event_port_generation_invalid:{self.name}")
        if not isinstance(self.optional, bool):
            raise ModelingError(f"event_port_optional_invalid:{self.name}")

    @property
    def is_producer(self) -> bool:
        return self.direction in {"out", "inout"}

    @property
    def is_consumer(self) -> bool:
        return self.direction in {"in", "inout"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "direction": self.direction,
            "event": self.event, "scope": self.scope, "owner": self.owner,
            "readiness": self.readiness, "generation": self.generation,
            "optional": self.optional,
        }


@dataclass(frozen=True)
class PortSet:
    """The common tensor/state/event ports of one fragment.

    Names are unique across all six groups.  Each group is normalised to a
    tuple of the declared port type; a plain string or an untyped mapping is
    rejected instead of being guessed.
    """

    tensor_in: tuple[TensorPortSpec, ...] = ()
    tensor_out: tuple[TensorPortSpec, ...] = ()
    state_in: tuple[StatePortSpec, ...] = ()
    state_out: tuple[StatePortSpec, ...] = ()
    event_in: tuple[EventPortSpec, ...] = ()
    event_out: tuple[EventPortSpec, ...] = ()

    def __post_init__(self) -> None:
        groups = (
            ("tensor_in", TensorPortSpec), ("tensor_out", TensorPortSpec),
            ("state_in", StatePortSpec), ("state_out", StatePortSpec),
            ("event_in", EventPortSpec), ("event_out", EventPortSpec),
        )
        names: dict[str, str] = {}
        for group, cls in groups:
            ports = _typed_port_tuple(getattr(self, group), cls,
                                      f"port_set_{group}_invalid")
            object.__setattr__(self, group, ports)
            for port in ports:
                if not (port.is_consumer if group.endswith("_in") else port.is_producer):
                    raise ModelingError(f"port_set_direction_mismatch:{group}:{port.name}:{port.direction}")
                if port.name in names:
                    raise ModelingError(
                        f"port_set_name_duplicate:{port.name}:"
                        f"{names[port.name]}:{group}")
                names[port.name] = group

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(port.name for group in (
            self.tensor_in, self.tensor_out, self.state_in, self.state_out,
            self.event_in, self.event_out) for port in group)

    def to_dict(self) -> dict[str, list[dict[str, Any]]]:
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
STATE_SLOT_KINDS = frozenset(get_args(StateSlotKind))
_STATE_SLOT_SCOPES = frozenset({"target", "draft", "diffusion"})
_STATE_SLOT_ACTIONS = frozenset({"read", "write", "read_write", "commit", "rollback", "none"})
SemanticRegionKind = Literal["norm_residual", "linear_projection", "softmax_attention", "latent_attention", "linear_attention", "moe_block", "embedding_table", "vision_projector", "dit_denoise", "reshard_collective", "speculative_control"]
SEMANTIC_REGION_KINDS = frozenset(get_args(SemanticRegionKind))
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
    placement: TensorShardingSpec | None = None
    def __post_init__(self) -> None:
        object.__setattr__(self, "slot_id", _text(self.slot_id, "state_slot_id_invalid"))
        _int(self.native_layer, "state_slot_layer_invalid", minimum=-1)
        depth = _int(self.rollback_depth, "state_slot_rollback_depth_invalid", minimum=0)
        if self.kind not in STATE_SLOT_KINDS or self.scope not in _STATE_SLOT_SCOPES or self.state_action not in _STATE_SLOT_ACTIONS or not isinstance(self.cache_producer_key, str) or (self.cache_producer_key.strip() == "") != (self.kind == "stateless_dit"):
            raise ModelingError(f"state_slot_invalid:{self.kind!r}:{self.scope!r}:{self.cache_producer_key!r}")
        if (depth > 0) != (self.kind == "recover_ssm_ring") or (self.placement is not None and not isinstance(self.placement, TensorShardingSpec)):
            raise ModelingError(f"state_slot_rollback_or_placement_invalid:{self.kind!r}:{depth}")
        object.__setattr__(self, "cache_producer_key", self.cache_producer_key.strip())

@dataclass(frozen=True, slots=True)
class SemanticRegion:
    """Single-source pre-lowering semantic boundary over existing OpSpec.op_ids (ZERO FLOP/byte fields)."""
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
        for attr, val in (("region_id", _text(self.region_id, "semantic_region_id_invalid")), ("op_ids", ops), ("entry_op_ids", tuple(_text(x, "semantic_region_entry_op_invalid") for x in self.entry_op_ids)), ("exit_op_ids", tuple(_text(x, "semantic_region_exit_op_invalid") for x in self.exit_op_ids)), ("state_slots", slots), ("irreducible_reshards", reshards), ("moe_phase_op_ids", phases)):
            object.__setattr__(self, attr, val)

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
        for attr, val in (("graph_id", _text(self.graph_id, "semantic_graph_id_invalid")), ("regions", regs), ("state_slots", slots)):
            object.__setattr__(self, attr, val)
        producers = {oid: r.region_id for r in regs for oid in (r.exit_op_ids or r.op_ids)}
        deps = {r.region_id: {producers[o] for o in r.entry_op_ids if o in producers and producers[o] != r.region_id} for r in regs}
        try:
            tuple(graphlib.TopologicalSorter(deps).static_order())
        except graphlib.CycleError as exc:
            raise ModelingError(f"semantic_region_graph_cycle_detected:{self.graph_id}") from exc
    def canonical_digest(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
