# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import lru_cache
from itertools import chain, permutations, product
from math import isfinite, prod
from typing import Literal, ParamSpec, Protocol, TypedDict, TypeVar

from mindie_agent.contracts.ir.spine import LinearShardingPlan as LinearShardingPlan
from mindie_agent.contracts.ir.types import LinkTier, MeshAxisName
from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.total_values import JsonObject

from .bindings import DTypeCode, ModelingError, NodeId, _require_dtype_code
from .total_values import EMPTY_SLOT, LookupResult, Slot

EMPTY_LINEAR_SHARDING = LinearShardingPlan()
_EMPTY_TENSOR_SHAPE: tuple[()] = ()
# Keep repeated layer placements resident while bounding retained transfer plans per worker.
_RESHARD_CACHE_MAXSIZE = 128
_Params = ParamSpec("_Params")
_Result = TypeVar("_Result")
_Result_co = TypeVar("_Result_co", covariant=True)


class _Cached(Protocol[_Params, _Result_co]):
    def __call__(self, *args: _Params.args, **kwargs: _Params.kwargs) -> _Result_co: ...
    def cache_clear(self) -> None: ...


class _CacheDecorator(Protocol):
    def __call__(self, fn: Callable[_Params, _Result], /) -> _Cached[_Params, _Result]: ...


class _CacheFactory(Protocol):
    def __call__(self, maxsize: int) -> _CacheDecorator: ...


# Preserve the function signature erased by the stdlib cache stub.
_bounded_lru_cache: _CacheFactory = lru_cache

LinearScope = Literal["body", "draft", "vision", "diffusion", "head", "embed", "engram"]
ParameterKind = Literal[
    "linear", "grouped_linear", "embedding", "norm", "bias",
    "per_head", "conv", "modulation", "router", "state",
]
CollectiveKind = Literal[
    "none",
    "local_slice",
    "local_copy",
    "allreduce",
    "allgather",
    "reduce_scatter",
    "alltoall",
    "alltoallv",
    "p2p",
    "unsupported",
]
StorageLayoutKind = Literal["ND", "FRACTAL_NZ", "FRACTAL_ZN"]
PackFormatKind = Literal["NONE", "INT4PACK", "INT8PACK", "MXFP4_E8M0", "MXFP8_E8M0", "NVFP4_G16"]
SemanticPackingKind = Literal["NONE", "PACKED_LATENT", "TURBOQUANT_V4", "TURBOQUANT_SFA"]
QuantTransformOp = Literal["none", "hadamard", "flatquant_kronecker", "quarot"]
StorageTier = Literal["hbm", "host_ddr", "host_pinned", "ssd_nvme"]


@dataclass(frozen=True, slots=True)
class MeshAxisSpec:
    axis: MeshAxisName
    size: int
    stride: int = 1
    parent: Slot[MeshAxisName] = Slot()
    link_tier: LinkTier = "hccs"
    node_local: bool = True

    def __post_init__(self) -> None:
        if self.size < 1 or self.stride < 1:
            raise ValueError(f"invalid MeshAxisSpec({self.axis}, size={self.size}, stride={self.stride})")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "axis": encode(self.axis),
            "link_tier": encode(self.link_tier),
            "node_local": encode(self.node_local),
            "parent": encode(self.parent),
            "size": encode(self.size),
            "stride": encode(self.stride),
        }


@dataclass(frozen=True, slots=True)
class MeshTopology:
    """Explicit physical rank lattice + per-axis link tiers (closes ambiguous 2D/strided reshard)."""

    axes: tuple[MeshAxisSpec, ...]
    rank_count: int
    node_of_rank: tuple[int, ...] = field(default_factory=tuple)
    axis_bandwidth_gbps: tuple[tuple[MeshAxisName, float], ...] = ()

    def __post_init__(self) -> None:
        if self.rank_count < 1:
            raise ValueError("rank_count must be >= 1")
        if self.node_of_rank and len(self.node_of_rank) != self.rank_count:
            raise ValueError("node_of_rank length must equal rank_count")

    def axis_size(self, axis: MeshAxisName) -> int:
        for spec in self.axes:
            if spec.axis == axis:
                return spec.size
        return 1

    def contains(self, inner: MeshAxisName, outer: MeshAxisName) -> bool:
        cur = Slot.of(inner)
        seen: set[MeshAxisName] = set()
        while cur.present and cur.value not in seen:
            if cur.value == outer:
                return True
            seen.add(cur.value)
            cur = next((spec.parent for spec in self.axes if spec.axis == cur.value), Slot())
        return False

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "axes": encode(self.axes),
            "axis_bandwidth_gbps": encode(self.axis_bandwidth_gbps),
            "node_of_rank": encode(self.node_of_rank),
            "rank_count": encode(self.rank_count),
        }


@dataclass(frozen=True, slots=True)
class WidthExpr:
    """Symbolic shard width so policies stay universal across placement sweeps."""

    kind: Literal["axis", "axis_div", "min_heads_axis", "full", "explicit"]
    axis: Slot[MeshAxisName] = Slot()
    divisor: int = 1
    explicit: int = 1

    def resolve(self, mesh: MeshTopology, *, head_count: Slot[int] = EMPTY_SLOT) -> int:
        if self.kind == "explicit":
            if self.explicit < 1:
                raise ValueError("explicit shard width must be >= 1")
            return self.explicit
        if self.kind == "full":
            return mesh.rank_count
        size = mesh.axis_size(self.axis.value) if self.axis.present else 1
        if self.kind == "axis":
            return size
        if self.kind == "axis_div":
            if self.divisor < 1:
                raise ValueError("axis_div requires a positive divisor")
            return max(1, size // self.divisor)
        if not head_count.present:
            return size
        if head_count.value < 1:
            raise ValueError("head_count must be positive")
        return min(head_count.value, size)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "axis": encode(self.axis),
            "divisor": encode(self.divisor),
            "explicit": encode(self.explicit),
            "kind": encode(self.kind),
        }


@dataclass(frozen=True, slots=True)
class PackedChildSlice:
    """Explicit child slice inside packed projections (supports GQA, GDN qkvzba, MLA, & head interleave)."""

    child_role: str
    output_dim_offset: int
    output_dim_extent: int
    input_dim_offset: int = 0
    input_dim_extent: Slot[int] = Slot()
    head_interleave_stride: int = 1

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "child_role": encode(self.child_role),
            "head_interleave_stride": encode(self.head_interleave_stride),
            "input_dim_extent": encode(self.input_dim_extent),
            "input_dim_offset": encode(self.input_dim_offset),
            "output_dim_extent": encode(self.output_dim_extent),
            "output_dim_offset": encode(self.output_dim_offset),
        }


@dataclass(frozen=True, slots=True)
class ParameterNodeSelector:
    """Universal parameter selector covering linear, grouped-linear, embed, conv, norm, AdaLN, & state."""

    role: str                                       # Exact canonical role or prefix wildcard ("attn.*")
    scope: LinearScope | Literal["*"] = "body"
    block_pattern: str = "*"
    instance: str = "*"
    param_kind: ParameterKind = "linear"
    parameter_id: str = ""                          # Exact match enforced when non-empty!
    alias_id: str = ""                              # Exact match enforced when non-empty!
    packed_child_slices: tuple[PackedChildSlice, ...] = ()

    def matches(self, node: ParameterNodeSelector) -> bool:
        if self.scope != "*" and self.scope != node.scope:
            return False
        if self.param_kind != node.param_kind:
            return False
        if self.parameter_id and self.parameter_id != node.parameter_id:
            return False
        if self.alias_id and self.alias_id != node.alias_id:
            return False
        if self.role != "*" and not (
            node.role == self.role
            or (self.role.endswith(".*") and node.role.startswith(self.role[:-1]))
        ):
            return False
        if self.block_pattern != "*" and self.block_pattern != node.block_pattern:
            return False
        return self.instance == "*" or self.instance == node.instance

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "alias_id": encode(self.alias_id),
            "block_pattern": encode(self.block_pattern),
            "instance": encode(self.instance),
            "packed_child_slices": encode(self.packed_child_slices),
            "param_kind": encode(self.param_kind),
            "parameter_id": encode(self.parameter_id),
            "role": encode(self.role),
            "scope": encode(self.scope),
        }


LinearNodeSelector = ParameterNodeSelector  # Canonical compatibility alias


@dataclass(frozen=True, slots=True)
class AxisPartition:
    """Strict superset of schema/parallel.py:AxisPartition (adds replication_factor, stride, ragged extents)."""

    tensor_dim: int | str                           # int >= 0 (or -1 iff is_partial_sum); str for schema parity
    mesh_axis: MeshAxisName
    shard_width: int | WidthExpr
    replication_factor: int = 1                     # Closes GQA TP > n_kv_heads & MLA latent replication!
    is_partial_sum: bool = False
    dim: Slot[int] = Slot()
    subgroup_stride: int = 1
    participant_groups: tuple[tuple[int, ...], ...] = ()
    per_rank_extents: tuple[int, ...] = ()          # Non-empty for ragged/uneven shards (e.g. T=9, TP=8)

    def __post_init__(self) -> None:
        if isinstance(self.shard_width, int) and self.shard_width < 1:
            raise ValueError(f"shard_width must be >= 1, got {self.shard_width}")
        if self.replication_factor < 1 or self.subgroup_stride < 1:
            raise ValueError("replication_factor and subgroup_stride must be >= 1")
        if isinstance(self.tensor_dim, int):
            if self.is_partial_sum and self.tensor_dim != -1:
                raise ValueError("is_partial_sum=True requires tensor_dim == -1")
            if not self.is_partial_sum and self.tensor_dim < 0:
                raise ValueError("tensor_dim must be >= 0 unless is_partial_sum=True")
        elif not self.tensor_dim or self.tensor_dim != self.tensor_dim.strip():
            raise ModelingError("axis_partition_dim_invalid")
        inferred = self._inferred_dim()
        if self.dim.present and self.dim.value >= 0 and inferred.present and self.dim.value != inferred.value:
            raise ModelingError(f"axis_partition_dim_conflict:{self.tensor_dim}:{self.dim.value}")
        if self.mesh_axis == "replicated" and self.shard_width != 1:
            raise ModelingError("axis_partition_replicated_width_must_be_one")

    def _inferred_dim(self) -> Slot[int]:
        if isinstance(self.tensor_dim, int):
            return Slot() if self.is_partial_sum else Slot.of(self.tensor_dim)
        name = self.tensor_dim.lower()
        token = name.removeprefix("dim")
        return Slot.of(int(token)) if token != name and token.isascii() and token.isdigit() else Slot()

    @property
    def dimension(self) -> Slot[int]:
        return self.dim if self.dim.present else self._inferred_dim()

    @property
    def resolved_width(self) -> int:
        if isinstance(self.shard_width, WidthExpr):
            raise _UnsupportedPlacement(f"unresolved shard width on {self.mesh_axis}")
        return self.shard_width

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "dim": encode(self.dim),
            "is_partial_sum": encode(self.is_partial_sum),
            "mesh_axis": encode(self.mesh_axis),
            "participant_groups": encode(self.participant_groups),
            "per_rank_extents": encode(self.per_rank_extents),
            "replication_factor": encode(self.replication_factor),
            "shard_width": encode(self.shard_width),
            "subgroup_stride": encode(self.subgroup_stride),
            "tensor_dim": encode(self.tensor_dim),
        }


@dataclass(frozen=True, slots=True)
class TensorShardingSpec:
    """Order-sensitive, coordinate-complete sharding state preserving exact live schema/parallel.py
    positional signature (logical_shape/partitions/group_ranks); all new V2 fields are kw_only."""

    tensor_role: str
    logical_shape: tuple[int, ...]
    partitions: tuple[AxisPartition, ...]
    group_ranks: tuple[int, ...] = ()
    mesh_axes: tuple[tuple[MeshAxisName, int], ...] = field(default=(), kw_only=True)
    replication_groups: tuple[tuple[int, ...], ...] = field(default=(), kw_only=True)

    def __post_init__(self) -> None:
        if self.group_ranks and len(set(self.group_ranks)) != len(self.group_ranks):
            raise ValueError("group_ranks must contain unique physical rank IDs")
        if any(d < 0 for d in self.logical_shape):
            raise ValueError("logical_shape dims must be non-negative")
        if self.mesh_axes:
            prod = 1
            for _, sz in self.mesh_axes:
                if sz < 1:
                    raise ValueError("mesh_axes sizes must be >= 1")
                prod *= sz
            if self.group_ranks and prod != len(self.group_ranks):
                raise ValueError(f"prod(mesh_axes)={prod} != len(group_ranks)={len(self.group_ranks)}")
        if not self.tensor_role or self.tensor_role != self.tensor_role.strip():
            raise ModelingError("tensor_sharding_role_invalid")
        if self.logical_shape:
            rank = len(self.logical_shape)
            for part in self.partitions:
                dim = part.dimension
                if dim.present and not -rank <= dim.value < rank:
                    raise ModelingError(f"tensor_sharding_dim_out_of_bounds:{dim.value}:{rank}")

    @property
    def dims(self) -> tuple[int, ...]:
        return self.logical_shape

    @property
    def axis_partitions(self) -> tuple[AxisPartition, ...]:
        rank = len(self.logical_shape)
        if not rank or not any(part.dim.present and part.dim.value < 0 for part in self.partitions):
            return self.partitions
        return tuple(
            replace(part, dim=Slot.of(part.dim.value + rank))
            if part.dim.present and part.dim.value < 0 else part
            for part in self.partitions
        )

    @property
    def ordered_ranks(self) -> tuple[int, ...]:
        return self.group_ranks

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "group_ranks": encode(self.group_ranks),
            "logical_shape": encode(self.logical_shape),
            "mesh_axes": encode(self.mesh_axes),
            "partitions": encode(self.partitions),
            "replication_groups": encode(self.replication_groups),
            "tensor_role": encode(self.tensor_role),
        }


@dataclass(frozen=True, slots=True)
class FusionRoleConstraint:
    """Per-member sharding contract for mixed-width fused ABIs (e.g. mla_prolog_v3: q_a=1, kv_a=1, q_b=TP)."""

    role: str
    width_mode: Literal["replicated", "uniform_group", "sub_replicated", "explicit"]
    expected_axis: Slot[MeshAxisName] = Slot()
    expected_replication_factor: Slot[int] = Slot()

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "expected_axis": encode(self.expected_axis),
            "expected_replication_factor": encode(self.expected_replication_factor),
            "role": encode(self.role),
            "width_mode": encode(self.width_mode),
        }


@dataclass(frozen=True, slots=True)
class AbiFusionGroup:
    """Logical fusion group (ZERO vendor aclnn* symbols in L0 core; outer catalog maps capability_id -> ABI)."""

    group_id: str                                   # e.g. "mla_prolog_v3", "qkv_packed", "gate_up_swiglu"
    member_roles: tuple[str, ...]
    port_constraints: tuple[FusionRoleConstraint, ...] = ()
    selector: Slot[ParameterNodeSelector] = Slot()
    input_sharding: tuple[AxisPartition, ...] = ()
    output_sharding: tuple[AxisPartition, ...] = ()
    child_layout: tuple[PackedChildSlice, ...] = ()
    required_capability_id: str = ""
    unfused_equivalent_roles: tuple[str, ...] = ()
    requires_uniform_layout: bool = False

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "child_layout": encode(self.child_layout),
            "group_id": encode(self.group_id),
            "input_sharding": encode(self.input_sharding),
            "member_roles": encode(self.member_roles),
            "output_sharding": encode(self.output_sharding),
            "port_constraints": encode(self.port_constraints),
            "required_capability_id": encode(self.required_capability_id),
            "requires_uniform_layout": encode(self.requires_uniform_layout),
            "selector": encode(self.selector),
            "unfused_equivalent_roles": encode(self.unfused_equivalent_roles),
        }


@dataclass(frozen=True, slots=True)
class ChildPartitionOverride:
    child: NodeId
    partitions: tuple[AxisPartition, ...] = ()
    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {"child": encode(self.child), "partitions": encode(self.partitions)}


@dataclass(frozen=True, slots=True)
class ParameterShardingRule:
    """Per-parameter placement rule supporting packed children (GQA/GDN) & tied-weight alias contracts."""

    selector: ParameterNodeSelector
    weight_partitions: tuple[AxisPartition, ...]
    input_partitions: tuple[AxisPartition, ...] = ()
    output_partitions: tuple[AxisPartition, ...] = ()
    child_partition_overrides: tuple[ChildPartitionOverride, ...] = ()
    quant_format_id: str = "BF16"
    storage_layout: StorageLayoutKind = "ND"
    alias_policy: Literal["same_spec", "allow_reshard", "forbid"] = "same_spec"
    rank_subgroup_stride: int = 1
    require_exact_divisibility: bool = True

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "alias_policy": encode(self.alias_policy),
            "child_partition_overrides": encode(self.child_partition_overrides),
            "input_partitions": encode(self.input_partitions),
            "output_partitions": encode(self.output_partitions),
            "quant_format_id": encode(self.quant_format_id),
            "rank_subgroup_stride": encode(self.rank_subgroup_stride),
            "require_exact_divisibility": encode(self.require_exact_divisibility),
            "selector": encode(self.selector),
            "storage_layout": encode(self.storage_layout),
            "weight_partitions": encode(self.weight_partitions),
        }


LinearShardingRule = ParameterShardingRule  # Canonical compatibility alias


@dataclass(frozen=True, slots=True)
class PerLinearShardingPolicy:
    rules: tuple[ParameterShardingRule, ...] = ()
    fusion_groups: tuple[AbiFusionGroup, ...] = ()
    strict_total_coverage: bool = True              # Fail-closed on unmatched roles (zero silent replication!)
    schema_version: Literal["sim.linear_sharding/3"] = field(
        init=False, default="sim.linear_sharding/3"
    )

    def resolve_rule(self, node: ParameterNodeSelector) -> LookupResult[ParameterShardingRule]:
        for rule in reversed(self.rules):
            if rule.selector.matches(node):
                return LookupResult.hit(rule)
        return LookupResult.miss()

    def resolve_with_provenance(
        self, node: ParameterNodeSelector
    ) -> tuple[LookupResult[ParameterShardingRule], tuple[int, ...]]:
        matched = tuple(i for i, r in enumerate(self.rules) if r.selector.matches(node))
        return (LookupResult.hit(self.rules[matched[-1]]) if matched else LookupResult.miss()), matched

    def validate_coverage(self, model_nodes: Iterable[ParameterNodeSelector]) -> tuple[str, ...]:
        return tuple(
            f"{n.scope}:{n.role}:{n.parameter_id or n.block_pattern}"
            for n in model_nodes
            if not self.resolve_rule(n).found
        )

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "fusion_groups": encode(self.fusion_groups),
            "rules": encode(self.rules),
            "schema_version": encode(self.schema_version),
            "strict_total_coverage": encode(self.strict_total_coverage),
        }


@dataclass(frozen=True, slots=True)
class DirectedTransfer:
    src_rank: int
    dst_rank: int
    logical_bytes: int
    wire_bytes: int
    scale_bytes: int = 0

    def __post_init__(self) -> None:
        _validate_peer_transfer(self.src_rank, self.dst_rank, self.logical_bytes)
        if min(self.wire_bytes, self.scale_bytes) < 0:
            raise ModelingError("reshard_directed_peer_bytes_invalid")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "dst_rank": encode(self.dst_rank),
            "logical_bytes": encode(self.logical_bytes),
            "scale_bytes": encode(self.scale_bytes),
            "src_rank": encode(self.src_rank),
            "wire_bytes": encode(self.wire_bytes),
        }


def _validate_peer_transfer(src: int, dst: int, size: int) -> None:
    if src == dst:
        raise ModelingError(f"reshard_directed_peer_self_send:{src}")
    if min(src, dst, size) < 0:
        raise ModelingError("reshard_directed_peer_bytes_invalid")


@dataclass(frozen=True, slots=True)
class ReshardStep:
    collective: CollectiveKind
    mesh_axis: MeshAxisName
    participant_ranks: tuple[int, ...]
    tensor_dim: Slot[int]
    max_rank_wire_bytes: int                        # Bottleneck rank bytes (exact for asymmetric alltoallv!)
    total_wire_bytes: int
    directed_transfers: tuple[DirectedTransfer, ...] = ()
    local_copy_bytes: int = 0
    link_tier: Slot[LinkTier] = Slot()
    resolves_partial_sum: bool = False
    reason: str = ""

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "collective": encode(self.collective),
            "directed_transfers": encode(self.directed_transfers),
            "link_tier": encode(self.link_tier),
            "local_copy_bytes": encode(self.local_copy_bytes),
            "max_rank_wire_bytes": encode(self.max_rank_wire_bytes),
            "mesh_axis": encode(self.mesh_axis),
            "participant_ranks": encode(self.participant_ranks),
            "reason": encode(self.reason),
            "resolves_partial_sum": encode(self.resolves_partial_sum),
            "tensor_dim": encode(self.tensor_dim),
            "total_wire_bytes": encode(self.total_wire_bytes),
        }


@dataclass(frozen=True, slots=True)
class ReshardAction:
    """Strict superset preserving EXACT live sim/schema/parallel.py:835 positional field order;
    all new V2 fields are keyword-only with safe defaults (zero breakage on B0b re-export!)."""

    kind: CollectiveKind
    axis: MeshAxisName
    group_width: int
    directional_bytes_per_rank: int
    irreducible: bool
    reason: str
    op_id: str = ""
    group_ranks: tuple[int, ...] = ()
    directed_peer_bytes: tuple[tuple[int, int, int], ...] = ()
    source_stage: Slot[int] = Slot()
    destination_stage: Slot[int] = Slot()
    transport_rail_id: Slot[int | str] = Slot()
    payload_elements: Slot[int] = Slot()
    element_bits: Slot[int] = Slot()
    packed_bytes: Slot[int] = Slot()
    partition_shards: tuple[int, ...] = ()
    local_copy_bytes: tuple[int, ...] = ()
    peer_matrix_bytes: tuple[tuple[int, ...], ...] = ()
    # New V2 fields (strictly keyword-only with safe defaults):
    source: Slot[TensorShardingSpec] = field(default_factory=Slot.empty, kw_only=True)
    target: Slot[TensorShardingSpec] = field(default_factory=Slot.empty, kw_only=True)
    steps: tuple[ReshardStep, ...] = field(default=(), kw_only=True)
    status: Literal["supported", "unsupported", "unknown_symbolic"] = field(default="supported", kw_only=True)
    supported: bool = field(default=True, kw_only=True)
    unsupported_reason: str = field(default="", kw_only=True)
    total_wire_bytes_per_rank: int = field(default=0, kw_only=True)

    def __post_init__(self) -> None:
        if self.group_width < 1 or self.directional_bytes_per_rank < 0:
            raise ModelingError("reshard_action_invalid")
        if self.group_ranks and (
            any(rank < 0 for rank in self.group_ranks) or len(set(self.group_ranks)) != len(self.group_ranks)
        ):
            raise ModelingError("reshard_group_ranks_invalid")
        for src, dst, size in self.directed_peer_bytes:
            _validate_peer_transfer(src, dst, size)
        for i, row in enumerate(self.peer_matrix_bytes):
            if len(row) != len(self.peer_matrix_bytes) or any(size < 0 for size in row):
                raise ModelingError(f"reshard_peer_matrix_row_invalid:{i}")
            if row[i]:
                raise ModelingError(f"reshard_peer_matrix_self_send:{i}:{row[i]}")
        if any(stage.present and stage.value < 0 for stage in (self.source_stage, self.destination_stage)):
            raise ModelingError("reshard_pipeline_stage_invalid")
        rail = self.transport_rail_id.value if self.transport_rail_id.present else None
        if isinstance(rail, str):
            if not rail.strip() or rail != rail.strip():
                raise ModelingError("reshard_transport_rail_id_invalid")
        elif rail is not None and rail < 0:
            raise ModelingError("reshard_transport_rail_id_invalid")
        reason = self.reason.strip()
        if not reason:
            raise ModelingError("reshard_reason_invalid")

    @property
    def group_axis(self) -> MeshAxisName:
        return self.axis

    @property
    def group_size(self) -> int:
        return len(self.group_ranks) if self.group_ranks else self.group_width

    @property
    def total_directed_bytes(self) -> int:
        if self.directed_peer_bytes:
            return sum(size for _, _, size in self.directed_peer_bytes)
        return sum(sum(row) for row in self.peer_matrix_bytes)

    @property
    def total_local_copy_bytes(self) -> int:
        return sum(self.local_copy_bytes)

    def directed_bytes_from(self, rank: int) -> int:
        if self.directed_peer_bytes:
            return sum(size for src, _, size in self.directed_peer_bytes if src == rank)
        if self.group_ranks and rank not in self.group_ranks:
            return 0
        if self.peer_matrix_bytes and (self.group_ranks or 0 <= rank < len(self.peer_matrix_bytes)):
            return sum(self.peer_matrix_bytes[self.group_ranks.index(rank) if self.group_ranks else rank])
        return self.directional_bytes_per_rank

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "axis": encode(self.axis),
            "destination_stage": encode(self.destination_stage),
            "directed_peer_bytes": encode(self.directed_peer_bytes),
            "directional_bytes_per_rank": encode(self.directional_bytes_per_rank),
            "element_bits": encode(self.element_bits),
            "group_ranks": encode(self.group_ranks),
            "group_width": encode(self.group_width),
            "irreducible": encode(self.irreducible),
            "kind": encode(self.kind),
            "local_copy_bytes": encode(self.local_copy_bytes),
            "op_id": encode(self.op_id),
            "packed_bytes": encode(self.packed_bytes),
            "partition_shards": encode(self.partition_shards),
            "payload_elements": encode(self.payload_elements),
            "peer_matrix_bytes": encode(self.peer_matrix_bytes),
            "reason": encode(self.reason),
            "source": encode(self.source),
            "source_stage": encode(self.source_stage),
            "status": encode(self.status),
            "steps": encode(self.steps),
            "supported": encode(self.supported),
            "target": encode(self.target),
            "total_wire_bytes_per_rank": encode(self.total_wire_bytes_per_rank),
            "transport_rail_id": encode(self.transport_rail_id),
            "unsupported_reason": encode(self.unsupported_reason),
        }


@dataclass(frozen=True, slots=True)
class TransformSpec:
    """Explicit rotation and transform buffers (e.g., FlatQuant 64x64 and 80x80 BF16 Kronecker HBM tables)."""

    op: QuantTransformOp = "none"
    kronecker_factor_shapes: tuple[tuple[int, int], ...] = ()
    transform_dtype: DTypeCode = DTypeCode.BF16
    transform_bytes_per_role: int = 0

    def __post_init__(self) -> None:
        _require_dtype_code(self.transform_dtype, "transform_dtype")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "kronecker_factor_shapes": encode(self.kronecker_factor_shapes),
            "op": encode(self.op),
            "transform_bytes_per_role": encode(self.transform_bytes_per_role),
            "transform_dtype": encode(self.transform_dtype),
        }


@dataclass(frozen=True, slots=True)
class QuantFormatSpec:
    """Exact integer-bit byte & packing oracle (INT4 C0=64, MXFP4/NVFP4 2-level scale, FlatQuant)."""

    format_id: str
    payload_bits: int                               # 4, 8, 16, 32
    activation_bits: int                            # 4, 8, 16, 32
    accumulator_bits: int = 32
    scale_dtype: DTypeCode | Literal["none"] = "none"  # "none" | DTypeCode (FP32 / BF16 / FP8_E4M3 / FP8_E8M0)
    scale_elem_bits: int = 0                        # Exact integer bits (0/8/16/32) — zero float hash hazard!
    second_level_scale_bits: int = 0                # e.g. 32 for NVFP4 global FP32 tensor scale
    group_shape: tuple[int, int] = (1, 0)           # (rows, cols); 0 = full dim along group_axis
    group_axis: Literal["k", "n", "tensor"] = "k"
    scale_domain: Literal["global_pre_shard", "shard_local_requant"] = "shard_local_requant"
    scale_pack_multiple: int = 1                    # 2 for A5 E8M0 pair-packed scales
    padding_granule: tuple[int, int] = (16, 16)     # (16,16) BF16; (16,32) INT8/FP8; (16,64) INT4 on 32B fractal
    fractal_c0_elements: int = 16                   # 16 BF16/FP16, 32 INT8/FP8/MXFP8, 64 INT4/FP4/MXFP4
    storage_layout: StorageLayoutKind = "ND"
    pack_format: PackFormatKind = "NONE"
    semantic_packing: SemanticPackingKind = "NONE"
    dynamic_activation_quant: bool = False
    activation_scale_granule: tuple[int, int] = (1, 0)
    zero_point_bits: int = 0
    transform: TransformSpec = field(default_factory=TransformSpec)
    kv_cache_applicable: bool = False

    def __post_init__(self) -> None:
        if not (isinstance(self.scale_dtype, DTypeCode)
                or (type(self.scale_dtype) is str and self.scale_dtype == "none")):
            raise ModelingError(f"quant_format_scale_dtype_requires_dtype_code:{self.scale_dtype!r}")
        if self.payload_bits not in (4, 8, 16, 32):
            raise ValueError(f"unsupported payload_bits={self.payload_bits}")
        if self.scale_elem_bits not in (0, 8, 16, 32) or self.scale_pack_multiple < 1:
            raise ValueError("invalid scale_elem_bits or scale_pack_multiple")

    def physical_bytes(self, shard_shape: tuple[int, ...]) -> tuple[int, int, int]:
        """Return exact (payload_bytes, scale_bytes, transform_bytes) for one rank-local shard."""
        if any(extent < 0 for extent in shard_shape):
            raise ValueError("shard_shape extents must be >= 0")
        if not shard_shape or 0 in shard_shape:
            return (0, 0, self.transform.transform_bytes_per_role)
        elems = 1
        for d in shard_shape:
            elems *= d
        payload_bytes = (elems * self.payload_bits + 7) // 8
        if self.scale_elem_bits == 0:
            scale_bytes = 0
        else:
            # Row-grouped over ALL leading dimensions prod(shard_shape[:-1]) (e.g. (2,3,65) -> 6 rows * 4 = 24 B!)
            rows = 1
            for d in shard_shape[:-1]:
                rows *= d
            cols = shard_shape[-1]
            g_r = self.group_shape[0] if self.group_shape[0] > 0 else rows
            g_c = self.group_shape[1] if self.group_shape[1] > 0 else cols
            groups_r = (rows + g_r - 1) // g_r
            groups_c = (cols + g_c - 1) // g_c
            if self.scale_pack_multiple > 1:
                groups_c = ((groups_c + self.scale_pack_multiple - 1) // self.scale_pack_multiple) * self.scale_pack_multiple
            scale_bytes = (groups_r * groups_c * self.scale_elem_bits + 7) // 8
            if self.second_level_scale_bits > 0:
                scale_bytes += (self.second_level_scale_bits + 7) // 8
        return (payload_bytes, scale_bytes, self.transform.transform_bytes_per_role)

    def physical_bytes_for_box(
        self, box: tuple[tuple[int, int], ...], full_shape: tuple[int, ...] = _EMPTY_TENSOR_SHAPE,
    ) -> tuple[int, int, int]:
        """Count scale groups touched by a transfer in global tensor coordinates."""
        shape = tuple(hi - lo for lo, hi in box)
        if self.scale_domain != "global_pre_shard" or not self.scale_elem_bits or not box or min(shape) <= 0:
            return self.physical_bytes(shape)
        row_group, col_group = self.group_shape
        if row_group <= 0:
            groups_r = 1
        elif row_group == 1:
            groups_r = prod(shape[:-1])
        elif len(box) > 2:
            row_shape = full_shape[:-1] if full_shape else tuple(hi for _, hi in box[:-1])
            groups_r = _flattened_row_groups(box[:-1], row_shape, row_group)
        elif len(box) == 2:
            lo, hi = box[0]
            groups_r = (hi - 1) // row_group - lo // row_group + 1
        else:
            groups_r = 1
        groups_c = self.scale_pack_multiple
        if col_group:
            col_lo, col_hi = box[-1]
            span = col_group * groups_c
            groups_c *= (col_hi - 1) // span - col_lo // span + 1
        payload_bytes = (prod(shape) * self.payload_bits + 7) // 8
        scale_bytes = (groups_r * groups_c * self.scale_elem_bits + 7) // 8
        return payload_bytes, scale_bytes + (max(0, self.second_level_scale_bits) + 7) // 8, self.transform.transform_bytes_per_role

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "accumulator_bits": encode(self.accumulator_bits),
            "activation_bits": encode(self.activation_bits),
            "activation_scale_granule": encode(self.activation_scale_granule),
            "dynamic_activation_quant": encode(self.dynamic_activation_quant),
            "format_id": encode(self.format_id),
            "fractal_c0_elements": encode(self.fractal_c0_elements),
            "group_axis": encode(self.group_axis),
            "group_shape": encode(self.group_shape),
            "kv_cache_applicable": encode(self.kv_cache_applicable),
            "pack_format": encode(self.pack_format),
            "padding_granule": encode(self.padding_granule),
            "payload_bits": encode(self.payload_bits),
            "scale_domain": encode(self.scale_domain),
            "scale_dtype": encode(self.scale_dtype),
            "scale_elem_bits": encode(self.scale_elem_bits),
            "scale_pack_multiple": encode(self.scale_pack_multiple),
            "second_level_scale_bits": encode(self.second_level_scale_bits),
            "semantic_packing": encode(self.semantic_packing),
            "storage_layout": encode(self.storage_layout),
            "transform": encode(self.transform),
            "zero_point_bits": encode(self.zero_point_bits),
        }


_Box = tuple[tuple[int, int], ...]


def _flattened_row_groups(box: _Box, row_shape: tuple[int, ...], group: int) -> int:
    # Full inner dimensions extend each contiguous span of flattened rows.
    last = len(box) - 1
    stride = 1
    while last and box[last] == (0, row_shape[last]):
        stride *= row_shape[last]
        last -= 1
    lo, hi = box[last]
    span_start, span_end = lo * stride, hi * stride
    outer_strides = tuple(prod(row_shape[axis + 1:]) for axis in range(last))
    groups = 0
    previous_end = 0
    for indices in product(*(range(start, end) for start, end in box[:last])):
        offset = sum(index * step for index, step in zip(indices, outer_strides, strict=True))
        start_group = (offset + span_start) // group
        end_group = (offset + span_end - 1) // group + 1
        # Spans arrive in row order and may touch groups already counted.
        groups += end_group - max(start_group, previous_end)
        previous_end = end_group
    return groups


class _UnsupportedPlacement(ValueError):
    """A typed placement cannot be realized by the declared rank lattice."""


def _volume(box: _Box) -> int:
    return prod(hi - lo for lo, hi in box)


def _shard_interval(lo: int, hi: int, width: int, coord: int, extents: tuple[int, ...]) -> tuple[int, int]:
    if extents:
        if len(extents) != width or sum(extents) != hi - lo or any(extent < 0 for extent in extents):
            raise _UnsupportedPlacement("ragged extents do not partition the tensor dimension")
        start = lo + sum(extents[:coord])
        return start, start + extents[coord]
    size, remainder = divmod(hi - lo, width)
    start = lo + coord * size + min(coord, remainder)
    return start, start + size + (coord < remainder)


def _intersect(a: _Box, b: _Box) -> LookupResult[_Box]:
    overlap = tuple((max(lo, other_lo), min(hi, other_hi))
                    for (lo, hi), (other_lo, other_hi) in zip(a, b, strict=True))
    return LookupResult.hit(overlap) if all(lo < hi for lo, hi in overlap) else LookupResult.miss()


def _subtract(box: _Box, overlap: _Box) -> Iterable[_Box]:
    """Cut an intersecting box out of the remaining receive region."""
    for dim, ((lo, hi), (start, end)) in enumerate(zip(box, overlap, strict=True)):
        if lo < start:
            yield (*overlap[:dim], (lo, start), *box[dim + 1:])
        if end < hi:
            yield (*overlap[:dim], (end, hi), *box[dim + 1:])


def _byte_totals(transfers: Iterable[DirectedTransfer]) -> tuple[Counter[int], Counter[int]]:
    sent: Counter[int] = Counter()
    received: Counter[int] = Counter()
    for transfer in transfers:
        sent[transfer.src_rank] += transfer.wire_bytes
        received[transfer.dst_rank] += transfer.wire_bytes
    return sent, received


def _bottleneck(transfers: Iterable[DirectedTransfer]) -> int:
    sent, received = _byte_totals(transfers)
    return max((*sent.values(), *received.values()), default=0)


@dataclass(frozen=True, slots=True)
class _PacketFormat:
    elem_bits: int
    quant: Slot[QuantFormatSpec]
    full_shape: tuple[int, ...]

    def sizes(self, shape: tuple[int, ...]) -> tuple[int, int, int]:
        if not shape or not prod(shape):
            return 0, 0, 0
        logical = (prod(shape) * self.elem_bits + 7) // 8
        if not self.quant.present:
            return logical, logical, 0
        payload, scale, _ = self.quant.value.physical_bytes(shape)
        return logical, payload + scale, scale

    def transfer(self, src: int, dst: int, shape: tuple[int, ...]) -> DirectedTransfer:
        return DirectedTransfer(src, dst, *self.sizes(shape))

    def sizes_for_box(self, box: _Box) -> tuple[int, int, int]:
        volume = _volume(box)
        if not volume:
            return 0, 0, 0
        logical = (volume * self.elem_bits + 7) // 8
        if not self.quant.present:
            return logical, logical, 0
        payload, scale, _ = self.quant.value.physical_bytes_for_box(box, full_shape=self.full_shape)
        return logical, payload + scale, scale

    def transfer_box(self, src: int, dst: int, box: _Box) -> DirectedTransfer:
        return DirectedTransfer(src, dst, *self.sizes_for_box(box))


def _chunk_boxes(
    box: _Box, width: int, dimension: Slot[int], extents: tuple[int, ...] = (),
) -> tuple[_Box, ...]:
    dim = dimension.value_or(0)
    if not dimension.present:
        if extents:
            total_extent = sum(extents)
            axis = next((i for i, (lo, hi) in enumerate(box) if hi - lo == total_extent), None)
        elif len(box) > 1:
            sizes = tuple(hi - lo for lo, hi in box)
            axis = next((i for i, size in enumerate(sizes) if size >= width and size % width == 0), None)
            if axis is None and max(sizes) >= width:
                axis = sizes.index(max(sizes))
        else:
            axis = None
        if axis is None:
            box = ((0, _volume(box)),)
            dim = 0
        else:
            dim = axis
    return tuple(
        (*box[:dim], _shard_interval(*box[dim], width, index, extents), *box[dim + 1:])
        for index in range(width)
    )


def _partition_groups(
    part: AxisPartition, ranks: tuple[int, ...], strides: dict[MeshAxisName, int],
) -> tuple[tuple[int, ...], ...]:
    width = part.resolved_width * part.replication_factor
    if part.participant_groups:
        groups = part.participant_groups
        members = tuple(rank for group in groups for rank in group)
        if len(members) != len(ranks) or set(members) != set(ranks):
            raise _UnsupportedPlacement("participant_groups must cover each placement rank once")
        if any(len(group) != width for group in groups):
            raise _UnsupportedPlacement("participant_groups do not match the partition and replication widths")
        return groups
    stride = strides[part.mesh_axis] * part.subgroup_stride
    if len(ranks) % (width * stride):
        raise _UnsupportedPlacement(f"{part.mesh_axis} width/stride does not divide placement")
    return tuple(
        ranks[base + offset:base + width * stride:stride]
        for base in range(0, len(ranks), width * stride)
        for offset in range(stride)
    )


def _rank_boxes(
    parts: tuple[AxisPartition, ...], ranks: tuple[int, ...], shape: tuple[int, ...],
    strides: dict[MeshAxisName, int],
) -> dict[int, _Box]:
    full = tuple((0, size) for size in shape)
    boxes = dict.fromkeys(ranks, full)
    for part in parts:
        if part.is_partial_sum or part.shard_width == 1:
            continue
        dimension = part.dimension
        if not dimension.present or not shape:
            raise _UnsupportedPlacement(f"unbound tensor dimension {part.tensor_dim}")
        dim = dimension.value
        width = part.resolved_width
        for group in _partition_groups(part, ranks, strides):
            for index, rank in enumerate(group):
                box = boxes[rank]
                interval = _shard_interval(
                    *box[dim], width, index // part.replication_factor, part.per_rank_extents,
                )
                boxes[rank] = (*box[:dim], interval, *box[dim + 1:])
    return boxes


def _payload_transfers(
    before: dict[int, _Box], after: dict[int, _Box], packets: _PacketFormat,
    senders: dict[int, tuple[int, ...]],
) -> tuple[DirectedTransfer, ...]:
    transfers = []
    for dst, wanted in after.items():
        if not _volume(wanted) or before.get(dst) == wanted:
            continue
        local = before.get(dst)
        covered = _intersect(wanted, local) if local is not None else LookupResult.miss()
        missing = list(_subtract(wanted, covered.value)) if covered.found else [wanted]
        for src in senders[dst]:
            if src == dst or not missing:
                continue
            remaining = []
            for box in missing:
                if not (overlap := _intersect(box, before[src])).found:
                    remaining.append(box)
                    continue
                remaining.extend(_subtract(box, overlap.value))
                transfers.append(packets.transfer_box(src, dst, overlap.value))
            missing = remaining
        if missing:
            raise _UnsupportedPlacement(f"rank {dst} cannot obtain its target shard on the declared axis")
    return tuple(transfers)


def _reduction_transfers(
    groups: tuple[tuple[int, ...], ...],
    before: dict[int, _Box],
    after: dict[int, _Box],
    packets: _PacketFormat,
    scatter: bool, dim: Slot[int],
) -> tuple[DirectedTransfer, ...]:
    """Price the ring reduce-scatter and, for allreduce, its allgather."""
    transfers = []
    for group in groups:
        first = before[group[0]]
        if any(before[rank] != first for rank in group):
            raise _UnsupportedPlacement("partial-sum contributors do not cover the same shard")
        if scatter:
            boxes = tuple(after[rank] for rank in group)
            if sum(map(_volume, boxes)) != _volume(first):
                raise _UnsupportedPlacement("reduce-scatter chunks do not conserve the contributor shard")
        else:
            boxes = _chunk_boxes(first, len(group), dim)
        for index, src in enumerate(group):
            dst = group[(index + 1) % len(group)]
            for offset in range(1, len(group)):
                chunk = boxes[(index + offset) % len(group)]
                if _volume(chunk):
                    transfers.append(packets.transfer_box(src, dst, chunk))
            if not scatter:
                for offset in range(len(group) - 1):
                    chunk = boxes[(index - offset) % len(group)]
                    if _volume(chunk):
                        transfers.append(packets.transfer_box(src, dst, chunk))
    return tuple(transfers)


def _axis_step(
    previous: Slot[AxisPartition], successor: Slot[AxisPartition], ranks: tuple[int, ...],
    before: dict[int, _Box], after: dict[int, _Box], packets: _PacketFormat,
    strides: dict[MeshAxisName, int], tiers: dict[MeshAxisName, Slot[LinkTier]],
    asymmetric: bool,
) -> ReshardStep:
    old, new = (previous.value if previous.present else None), successor.value if successor.present else None
    part = old if old is not None else new
    assert part is not None
    axis = part.mesh_axis
    groups = _partition_groups(part, ranks, strides)
    resolves_partial = old is not None and old.is_partial_sum
    if resolves_partial:
        transfers = _reduction_transfers(groups, before, after, packets, new is not None, part.dimension)
        kind: CollectiveKind = "reduce_scatter" if new is not None else "allreduce"
    else:
        if new is not None and old is not None and old.resolved_width < new.resolved_width:
            groups = _partition_groups(new, ranks, strides)
        senders = {rank: group for group in groups for rank in group}
        transfers = _payload_transfers(before, after, packets, senders)
        if not transfers:
            kind = "local_slice"
        elif new is None or new.resolved_width < part.resolved_width:
            kind = "allgather"
        else:
            kind = "alltoallv" if asymmetric or part.per_rank_extents or new.per_rank_extents else "alltoall"
    return ReshardStep(
        kind, axis, ranks, (new if new is not None else part).dimension,
        _bottleneck(transfers), sum(t.wire_bytes for t in transfers), transfers,
        link_tier=tiers.get(axis, Slot()), resolves_partial_sum=resolves_partial,
    )


def _resolve_partitions(
    parts: tuple[AxisPartition, ...], mesh: Slot[MeshTopology], shape: tuple[int, ...],
) -> tuple[AxisPartition, ...]:
    resolved = []
    for part in parts:
        if part.mesh_axis == "replicated":
            continue
        if isinstance(part.shard_width, WidthExpr):
            expr = part.shard_width
            if not mesh.present and expr.kind != "explicit":
                raise _UnsupportedPlacement(f"symbolic width on {part.mesh_axis} requires a mesh topology")
            if expr.kind == "explicit":
                width = expr.explicit
            else:
                width = expr.resolve(mesh.value, head_count=Slot.of(shape[part.dimension.value]) if part.dimension.present else Slot())
            part = replace(part, shard_width=width)
        if part.dimension.present and shape:
            dim = part.dimension.value
            if not -len(shape) <= dim < len(shape):
                raise _UnsupportedPlacement(f"tensor dimension {dim} is outside runtime shape")
            if dim < 0:
                part = replace(part, dim=Slot.of(dim + len(shape)))
        if part.resolved_width > 1:
            resolved.append(part)
    if len({part.mesh_axis for part in resolved}) != len(resolved):
        raise _UnsupportedPlacement("an axis must have a single partition per tensor")
    return tuple(resolved)


def _axis_lattice(
    source_parts: tuple[AxisPartition, ...], target_parts: tuple[AxisPartition, ...],
    source: TensorShardingSpec, target: TensorShardingSpec, mesh: Slot[MeshTopology],
) -> tuple[dict[MeshAxisName, int], dict[MeshAxisName, int]]:
    axes = mesh.value.axes if mesh.present else ()
    sizes = dict(source.mesh_axes)
    for axis, size in target.mesh_axes:
        if axis in sizes and sizes[axis] != size:
            raise _UnsupportedPlacement(f"mesh axis {axis} differs between placements")
        sizes[axis] = size
    sizes.update((spec.axis, spec.size) for spec in axes)
    widths: dict[MeshAxisName, int] = {}
    for part in (*source_parts, *target_parts):
        axis = part.mesh_axis
        width = part.resolved_width * part.replication_factor
        if axis in sizes and sizes[axis] % width:
            raise _UnsupportedPlacement(f"{axis} shard width does not divide its mesh axis")
        widths[axis] = max(widths.get(axis, 1), width)

    subaxes = {spec.axis: spec for spec in axes if spec.parent.present}
    lattice = {axis: size for axis, size in (sizes | {
        axis: width for axis, width in widths.items() if axis not in sizes
    }).items() if axis not in subaxes}
    strides: dict[MeshAxisName, int] = {}
    stride = 1
    for axis, size in reversed(tuple(lattice.items())):
        strides[axis] = stride
        stride *= size
    for spec in axes:
        if spec.stride != 1:
            strides[spec.axis] = spec.stride
    for axis, spec in subaxes.items():
        if axis in strides:
            continue
        parent = spec.parent.value
        seen = set()
        while parent in subaxes and parent not in strides and parent not in seen:
            seen.add(parent)
            parent = subaxes[parent].parent.value
        if parent not in strides:
            raise _UnsupportedPlacement(f"{axis} has no parent in the rank lattice")
        strides[axis] = strides[parent]
    return widths, strides


_AxisChange = tuple[Slot[AxisPartition], Slot[AxisPartition]]


def _axis_changes(
    source: tuple[AxisPartition, ...], target: tuple[AxisPartition, ...], mesh: Slot[MeshTopology],
) -> tuple[_AxisChange, ...]:
    old = {part.mesh_axis: part for part in source}
    new = {part.mesh_axis: part for part in target}
    changes: list[_AxisChange] = []
    for axis, previous in old.items():
        successor = new.pop(axis, None)
        if successor is None and mesh.present and not previous.is_partial_sum:
            for other, part in new.items():
                if other not in old and previous.dimension == part.dimension and mesh.value.contains(other, axis):
                    successor = part
                    break
            if successor is not None:
                del new[successor.mesh_axis]
        if previous != successor and (
            successor is None or not previous.dimension.present or previous.dimension != successor.dimension
            or replace(previous, tensor_dim=successor.tensor_dim) != successor
        ):
            changes.append((Slot.of(previous), Slot.of(successor) if successor is not None else Slot()))
    return (*changes, *((Slot(), Slot.of(part)) for part in new.values()))


def _axis_order(
    order: tuple[_AxisChange, ...], source: tuple[AxisPartition, ...], target: tuple[AxisPartition, ...],
    ranks: tuple[int, ...], shape: tuple[int, ...], packets: _PacketFormat, strides: dict[MeshAxisName, int],
    tiers: dict[MeshAxisName, Slot[LinkTier]], asymmetric: bool,
) -> tuple[ReshardStep, ...]:
    steps = []
    parts = {part.mesh_axis: part for part in source}
    axes = dict.fromkeys(chain((part.mesh_axis for part in target), parts), True)
    boxes = _rank_boxes(source, ranks, shape, strides)
    for old, new in order:
        if old.present:
            del parts[old.value.mesh_axis]
        if new.present:
            parts[new.value.mesh_axis] = new.value
        next_boxes = _rank_boxes(tuple(parts[a] for a in axes if a in parts), ranks, shape, strides)
        steps.append(_axis_step(old, new, ranks, boxes, next_boxes, packets, strides, tiers, asymmetric))
        boxes = next_boxes
    if boxes != _rank_boxes(target, ranks, shape, strides):
        raise _UnsupportedPlacement("axis ordering did not reach target layout")
    return tuple(steps)


def _rank_transfer_step(
    axis: MeshAxisName, before: dict[int, _Box], after: dict[int, _Box], packets: _PacketFormat,
    tier: Slot[LinkTier], packet_shapes: tuple[tuple[int, ...], ...],
    directed_peer_bytes: tuple[tuple[int, int, int], ...], asymmetric: bool, empty_ep: bool,
) -> ReshardStep:
    ranks = tuple({rank: True for rank in (*before, *after)})
    if directed_peer_bytes:
        if any(src not in before or dst not in after for src, dst, _ in directed_peer_bytes):
            raise _UnsupportedPlacement("explicit peer transfer names an undeclared rank")
        transfers = tuple(DirectedTransfer(src, dst, size, size) for src, dst, size in directed_peer_bytes if size)
    elif empty_ep:
        transfers = ()
    elif packet_shapes:
        # Slice-only evidence is exact when it identifies a single directed pair.
        pairs = tuple((src, dst) for src in before for dst in after if src != dst)
        if len(pairs) != 1:
            raise _UnsupportedPlacement("exact remote slices need a single peer pair or directed peer bytes")
        src, dst = pairs[0]
        transfers = tuple(packets.transfer(src, dst, dims) for dims in packet_shapes if dims and prod(dims) != 0)
    else:
        source_ranks = tuple(before)
        senders = {
            dst: (*source_ranks[index:], *source_ranks[:index])
            for index, dst in enumerate(after)
        }
        transfers = _payload_transfers(before, after, packets, senders)
    kind: CollectiveKind = "p2p" if axis == "pp" else "alltoallv" if asymmetric or transfers else "none"
    return ReshardStep(
        kind, axis, ranks, Slot(),
        _bottleneck(transfers), sum(t.wire_bytes for t in transfers), transfers, link_tier=tier,
    )


@dataclass(frozen=True, slots=True)
class _CollectiveVolume:
    directional: int
    irreducible: bool
    packed: Slot[int] = Slot()
    shards: tuple[int, ...] = ()
    local: tuple[int, ...] = field(default_factory=tuple)
    matrix: tuple[tuple[int, ...], ...] = ()


def _collective_volume(
    chunks: tuple[_Box, ...], packets: _PacketFormat, *, phases: int = 1,
) -> _CollectiveVolume:
    width = len(chunks)
    shards = tuple(packets.sizes_for_box(chunk)[1] for chunk in chunks)
    packed = sum(shards)
    total = phases * (width - 1) * packed
    directional = (total + width - 1) // width
    shapes = {tuple(hi - lo for lo, hi in chunk) for chunk in chunks}
    uniform = len(shapes) == len(set(shards)) == 1
    return _CollectiveVolume(directional, directional > 0 and uniform, Slot.of(packed), shards)


def _transpose_volume(
    before: dict[int, _Box], after: dict[int, _Box], ranks: tuple[int, ...],
    packets: _PacketFormat, *, flat_transpose: bool,
) -> tuple[_CollectiveVolume, tuple[DirectedTransfer, ...]]:
    """Account for each source/destination rectangle, including rank-local copies."""
    rectangles: dict[tuple[int, int], _Box]
    if flat_transpose:
        rectangles = {
            (src, dst): (_shard_interval(0, _volume(box), len(after), index, ()),)
            for src, box in before.items()
            for index, dst in enumerate(after)
        }
    else:
        rectangles = {
            (src, dst): overlap.value
            for src, source_box in before.items()
            for dst, target_box in after.items()
            if (overlap := _intersect(source_box, target_box)).found
        }
    packet_sizes = {edge: packets.sizes_for_box(box) for edge, box in rectangles.items()}
    packed = {edge: sizes[1] for edge, sizes in packet_sizes.items()}
    transfers = tuple(
        DirectedTransfer(src, dst, *packet_sizes[src, dst])
        for src in ranks for dst in ranks if src != dst and packed.get((src, dst), 0)
    )
    local = tuple(packed.get((rank, rank), 0) for rank in ranks)
    shapes = {tuple(hi - lo for lo, hi in box) for box in rectangles.values()}
    if (len(rectangles) == len(ranks) ** 2 and len(shapes) == 1
            and len(set(packet_sizes.values())) == 1 and local[0]):
        return _CollectiveVolume((len(ranks) - 1) * local[0], True, Slot.of(sum(local)), local, local), transfers
    matrix = tuple(tuple(0 if src == dst else packed.get((src, dst), 0) for dst in ranks) for src in ranks)
    shards = tuple(copied + sum(row) for copied, row in zip(local, matrix, strict=True))
    total = sum(sum(row) for row in matrix)
    return _CollectiveVolume((total + len(ranks) - 1) // len(ranks), False, Slot.of(sum(shards)), shards, local, matrix), transfers


class _ReshardContext(TypedDict):
    group_ranks: tuple[int, ...]
    source_stage: Slot[int]
    destination_stage: Slot[int]
    transport_rail_id: Slot[int | str]
    source: Slot[TensorShardingSpec]
    target: Slot[TensorShardingSpec]


def derive_reshard(
    source: TensorShardingSpec,
    target: TensorShardingSpec,
    *,
    mesh: Slot[MeshTopology] = EMPTY_SLOT,
    elem_bits: Slot[int] = EMPTY_SLOT,
    elem_bytes: Slot[int | float | Fraction] = EMPTY_SLOT,
    quant_format: Slot[QuantFormatSpec] = EMPTY_SLOT,
    runtime_shape: Slot[tuple[int, ...]] = EMPTY_SLOT,
    ep_remote_fraction: Slot[float] = EMPTY_SLOT,
    pp_stage_delta: int = 0,
    remote_slice_shape: Slot[tuple[int, ...]] = EMPTY_SLOT,
    peer_slices: Slot[Sequence[int]] = EMPTY_SLOT,
    op_id: str = "",
    group_ranks: Sequence[int] = (),
    directed_peer_bytes: Sequence[tuple[int, int, int]] = (),
    source_stage: Slot[int] = EMPTY_SLOT,
    destination_stage: Slot[int] = EMPTY_SLOT,
    transport_rail_id: Slot[int | str] = EMPTY_SLOT,
    asymmetric: bool = False,
    allow_residual_partial_skip: bool = False,
    max_hops: int = 2,
) -> ReshardAction:
    """Plan exact transfers and preserve global scale group boundaries (INV-SCALE-SPAN)."""
    # Freeze the public sequence inputs before hashing. Operation IDs only label the receipt.
    byte_width = elem_bytes.value if elem_bytes.present else None
    # Equal numeric values can have different decimal spellings in the exact byte and cost calculations.
    bandwidths = tuple(
        (axis, rate, str(rate)) for axis, rate in mesh.value.axis_bandwidth_gbps
    ) if mesh.present and mesh.value.axis_bandwidth_gbps else ()
    action = _derive_reshard(
        source, target, mesh, bandwidths, elem_bits,
        str(byte_width) if isinstance(byte_width, float) else byte_width,
        quant_format, runtime_shape, ep_remote_fraction, pp_stage_delta, remote_slice_shape,
        tuple(peer_slices.value) if peer_slices.present else None,
        tuple(group_ranks), tuple(directed_peer_bytes), source_stage, destination_stage,
        transport_rail_id, asymmetric, allow_residual_partial_skip, max_hops,
    )
    op_id = op_id.strip()
    return replace(action, op_id=op_id) if op_id else action


@_bounded_lru_cache(maxsize=_RESHARD_CACHE_MAXSIZE)
def _derive_reshard(
    source: TensorShardingSpec,
    target: TensorShardingSpec,
    mesh: Slot[MeshTopology],
    bandwidths: tuple[tuple[MeshAxisName, float, str], ...],
    elem_bits: Slot[int],
    elem_bytes_value: int | str | Fraction | None,
    quant_format: Slot[QuantFormatSpec],
    runtime_shape: Slot[tuple[int, ...]],
    ep_remote_fraction: Slot[float],
    pp_stage_delta: int,
    remote_slice_shape: Slot[tuple[int, ...]],
    peer_slices_value: tuple[int, ...] | None,
    explicit_ranks: tuple[int, ...],
    directed_peer_bytes: tuple[tuple[int, int, int], ...],
    source_stage: Slot[int],
    destination_stage: Slot[int],
    transport_rail_id: Slot[int | str],
    asymmetric: bool,
    allow_residual_partial_skip: bool,
    max_hops: int,
) -> ReshardAction:
    elem_bits_value = elem_bits.value if elem_bits.present else None
    quant_format_value = quant_format.value if quant_format.present else None
    runtime_shape_value = runtime_shape.value if runtime_shape.present else None
    ep_remote_fraction_value = ep_remote_fraction.value if ep_remote_fraction.present else None
    remote_slice_shape_value = remote_slice_shape.value if remote_slice_shape.present else None
    source_stage_value = source_stage.value if source_stage.present else None
    destination_stage_value = destination_stage.value if destination_stage.present else None
    ranks = source.group_ranks or target.group_ranks
    if explicit_ranks or (source.group_ranks and target.group_ranks and source.group_ranks != target.group_ranks):
        ranks = tuple(dict.fromkeys(chain(explicit_ranks, source.group_ranks, target.group_ranks), True))
    common: _ReshardContext = {
        "group_ranks": ranks,
        "source_stage": source_stage,
        "destination_stage": destination_stage,
        "transport_rail_id": (
            Slot.of(rail.strip()) if isinstance(rail := (transport_rail_id.value if transport_rail_id.present else None), str) else transport_rail_id
        ),
        "source": Slot.of(source),
        "target": Slot.of(target),
    }

    def unavailable(reason: str, *, symbolic: bool = False) -> ReshardAction:
        return ReshardAction(
            "unsupported", "replicated", 1, 0, False, reason, **common,
            status="unknown_symbolic" if symbolic else "unsupported",
            supported=False, unsupported_reason=reason,
        )

    if max_hops < 0:
        raise ModelingError("reshard_max_hops_must_be_nonnegative")
    if remote_slice_shape_value is not None and peer_slices_value is not None:
        raise ModelingError("reshard_slice_spec_conflict")
    if ep_remote_fraction_value is not None and not 0.0 <= ep_remote_fraction_value <= 1.0:
        raise ModelingError("reshard_ep_remote_fraction_invalid")
    if elem_bytes_value is not None:
        bits = Fraction(elem_bytes_value) * 8
        if bits.denominator != 1 or bits.numerator < 1 or (elem_bits_value is not None and elem_bits_value != bits):
            raise ModelingError("reshard_element_width_invalid")
        elem_bits_value = bits.numerator
    if elem_bits_value is not None and elem_bits_value < 1:
        raise ModelingError("reshard_element_width_must_be_positive")
    for src, dst, size in directed_peer_bytes:
        _validate_peer_transfer(src, dst, size)
    shape = runtime_shape_value if runtime_shape_value is not None else source.logical_shape or target.logical_shape
    if any(extent < 0 for extent in shape):
        raise ModelingError("reshard_shape_extents_must_be_nonnegative")
    if runtime_shape_value is None and source.logical_shape and target.logical_shape and source.logical_shape != target.logical_shape:
        return unavailable("source and target logical shapes differ")
    crossing_stage = pp_stage_delta != 0 or (
        source_stage_value is not None and destination_stage_value is not None and source_stage_value != destination_stage_value
    )
    inferred_stage = source_stage_value + pp_stage_delta if source_stage_value is not None and pp_stage_delta else None
    if inferred_stage is not None and (inferred_stage < 0 or destination_stage_value not in (None, inferred_stage)):
        raise ModelingError("reshard_pipeline_stage_mismatch")
    if destination_stage_value is None:
        common["destination_stage"] = Slot.of(inferred_stage) if inferred_stage is not None else Slot()
    same_ranks = (source.group_ranks or explicit_ranks or target.group_ranks) == (
        target.group_ranks or explicit_ranks or source.group_ranks
    )
    source_axes = source.axis_partitions
    if (
        source_axes == target.axis_partitions and same_ranks and not crossing_stage
        and not directed_peer_bytes and ep_remote_fraction_value is None
    ):
        part = next((p for p in source_axes if p.mesh_axis != "replicated"), None)
        width = part.shard_width if part is not None else 1
        return ReshardAction(
            "none", part.mesh_axis if part is not None else "replicated",
            width if isinstance(width, int) else 1, 0, False, "identical_sharding", **common,
        )
    if (
        not shape and remote_slice_shape_value is None and peer_slices_value is None and not directed_peer_bytes
        and ep_remote_fraction_value != 0.0
    ):
        return unavailable("runtime shape is required", symbolic=True)
    if elem_bits_value is None and quant_format_value is None:
        return unavailable("element width is required", symbolic=True)
    bits_per_elem = elem_bits_value if elem_bits_value is not None else quant_format.value.payload_bits
    packets = _PacketFormat(bits_per_elem, quant_format, shape)

    try:
        source_parts = _resolve_partitions(source.partitions, mesh, shape)
        target_parts = _resolve_partitions(target.partitions, mesh, shape)
        old = {part.mesh_axis: part for part in source_parts}
        new = {part.mesh_axis: part for part in target_parts}
        changes = _axis_changes(source_parts, target_parts, mesh)
        if not changes and same_ranks and not crossing_stage and not directed_peer_bytes:
            part = next(iter(old.values()), None)
            return ReshardAction(
                "none", part.mesh_axis if part is not None else "replicated",
                part.resolved_width if part is not None else 1, 0, False, "identical_sharding", **common,
            )

        packet_shapes = (
            (remote_slice_shape_value,) if remote_slice_shape_value is not None else
            tuple((size,) for size in peer_slices_value) if peer_slices_value is not None else ()
        )
        if any(extent < 0 for dims in packet_shapes for extent in dims):
            raise ModelingError("reshard_slice_extents_must_be_nonnegative")
        slice_bytes = sum(packets.sizes(dims)[1] for dims in packet_shapes)
        slice_elements = sum(prod(dims) for dims in packet_shapes if dims)
        has_slices = remote_slice_shape_value is not None or peer_slices_value is not None
        tiers = {spec.axis: Slot.of(spec.link_tier) for spec in mesh.value.axes} if mesh.present else {}
        ep = new.get("ep") or old.get("ep")
        # A pipeline communicator may name the endpoints without describing each stage's placement.
        if crossing_stage and not source_parts and not target_parts and same_ranks and not directed_peer_bytes:
            if max_hops == 0:
                return unavailable("reshard hop cap exceeded")
            payload = slice_bytes if has_slices else packets.sizes(shape)[1]
            pair = ranks if len(ranks) == 2 else (0, 1) if not ranks else ()
            shapes = packet_shapes if has_slices else (shape,)
            transfers = tuple(packets.transfer(pair[0], pair[1], dims) for dims in shapes if dims and prod(dims) != 0) if pair else ()
            step = ReshardStep("p2p", "pp", pair or ranks, Slot(), payload, payload, transfers, link_tier=tiers.get("pp", Slot()))
            return ReshardAction(
                "p2p", "pp", 2, payload, payload > 0, "pp_stage_p2p", **common,
                payload_elements=Slot.of(slice_elements if has_slices else prod(shape) if shape else 0),
                element_bits=Slot.of(bits_per_elem), packed_bytes=Slot.of(payload), steps=(step,), total_wire_bytes_per_rank=payload,
            )
        # Expert routing and explicit slices supply traffic volume independently of tensor ownership.
        if (
            not crossing_stage and not directed_peer_bytes and same_ranks
            and ep is not None and source_parts and target_parts and changes
            and len(source_parts) == len(target_parts) == 1
            and not (source_parts[0].is_partial_sum or target_parts[0].is_partial_sum)
            and (source_parts[0].mesh_axis != target_parts[0].mesh_axis or has_slices or ep_remote_fraction_value is not None)
        ):
            if max_hops == 0:
                return unavailable("reshard hop cap exceeded")
            width = ep.resolved_width
            payload_elements = prod(shape) if shape else 0
            if has_slices:
                volume = _CollectiveVolume(slice_bytes, slice_bytes > 0, Slot.of(slice_bytes))
                payload_elements = slice_elements
            elif ep_remote_fraction_value == 0:
                volume = _CollectiveVolume(0, False, Slot.of(0))
                payload_elements = 0
            elif ep_remote_fraction_value == 1:
                packed = packets.sizes(shape)[1]
                volume = _CollectiveVolume(packed, packed > 0, Slot.of(packed))
            elif ep_remote_fraction_value is not None:
                expected = Fraction(payload_elements * bits_per_elem, 8) * Fraction(str(ep_remote_fraction_value))
                volume = _CollectiveVolume(int(expected), False)
            else:
                dim = source_parts[0].dimension if source_parts[0].dimension.present else ep.dimension
                volume = _collective_volume(_chunk_boxes(tuple((0, extent) for extent in shape), width, dim), packets)
            kind: CollectiveKind = "alltoallv" if asymmetric else "alltoall"
            return ReshardAction(
                kind, "ep", width, volume.directional, volume.irreducible, "ep_alltoall_reshard", **common,
                payload_elements=Slot.of(payload_elements), element_bits=Slot.of(bits_per_elem), packed_bytes=volume.packed,
                partition_shards=volume.shards, total_wire_bytes_per_rank=volume.directional,
            )
        if has_slices and not crossing_stage and not directed_peer_bytes and len(changes) == 1:
            if max_hops == 0:
                return unavailable("reshard hop cap exceeded")
            previous_slot, successor_slot = changes[0]
            previous, successor = (previous_slot.value if previous_slot.present else None), successor_slot.value if successor_slot.present else None
            part = previous if previous is not None else successor
            assert part is not None
            if previous is None:
                kind, reason = "local_slice", "replicated_to_sharded_local_slice"
            elif previous.is_partial_sum:
                kind = "reduce_scatter" if successor is not None else "allreduce"
                reason = f"partial_sum_{kind}"
            elif successor is None:
                kind, reason = "allgather", "sharded_to_replicated_allgather"
            else:
                kind = "alltoallv" if asymmetric else "alltoall"
                reason = "same_axis_dim_transpose_alltoall"
            return ReshardAction(
                kind, part.mesh_axis, part.resolved_width,
                slice_bytes if previous is not None else 0, previous is not None and slice_bytes > 0, reason, **common,
            )
        if directed_peer_bytes:
            if not ranks:
                ranks = tuple({rank: True for src, dst, _ in directed_peer_bytes for rank in (src, dst)})
                common["group_ranks"] = ranks
            # Explicit peer packets already describe the realized exchange.
            if not crossing_stage and ep is not None and not any(part.is_partial_sum for part in source_parts):
                if max_hops == 0:
                    return unavailable("reshard hop cap exceeded")
                if any(src not in ranks or dst not in ranks for src, dst, _ in directed_peer_bytes):
                    return unavailable("explicit peer transfer names an undeclared rank")
                transfers = tuple(DirectedTransfer(src, dst, size, size) for src, dst, size in directed_peer_bytes if size)
                bottleneck = _bottleneck(transfers)
                total = sum(transfer.wire_bytes for transfer in transfers)
                width = max(ep.resolved_width, len(ranks))
                step = ReshardStep("alltoallv", "ep", ranks, ep.dimension, bottleneck, total, transfers,
                                   link_tier=tiers.get("ep", Slot()))
                return ReshardAction(
                    "alltoallv", "ep", width, (total + width - 1) // width, False, "ep_alltoall_reshard", **common,
                    directed_peer_bytes=tuple(edge for edge in directed_peer_bytes if edge[2]), steps=(step,), total_wire_bytes_per_rank=bottleneck,
                )

        flat_transpose = (
            len(changes) == 1 and len(source_parts) == len(target_parts) == 1
            and source_parts[0].mesh_axis == target_parts[0].mesh_axis
            and source_parts[0].shard_width == target_parts[0].shard_width
            and (not source_parts[0].dimension.present or not target_parts[0].dimension.present)
            and (source_parts[0].dimension, source_parts[0].tensor_dim) != (target_parts[0].dimension, target_parts[0].tensor_dim)
            and not (source_parts[0].is_partial_sum or target_parts[0].is_partial_sum)
        )
        if any(not part.dimension.present and not part.is_partial_sum for part in (*source_parts, *target_parts)):
            if not flat_transpose and any(part.dimension.present for part in (*source_parts, *target_parts)):
                return unavailable("bound and flat partitions cannot share a rank layout")
            shape = (prod(shape),)
            source_parts = tuple(replace(part, tensor_dim=0, dim=Slot.of(0)) if not part.is_partial_sum else part for part in source_parts)
            target_parts = tuple(replace(part, tensor_dim=0, dim=Slot.of(0)) if not part.is_partial_sum else part for part in target_parts)
        widths, strides = _axis_lattice(source_parts, target_parts, source, target, mesh)
        if not ranks:
            ranks = tuple(range(mesh.value.rank_count if mesh.present else prod(widths.values())))
        src_ranks = source.group_ranks or explicit_ranks or ranks
        dst_ranks = target.group_ranks or explicit_ranks or ranks
        if (
            not crossing_stage and src_ranks != dst_ranks
            and len(source_parts) == len(target_parts) == 1
            and source_parts[0].shard_width == target_parts[0].shard_width
            and not mesh.present and not (source.mesh_axes or target.mesh_axes)
        ):
            for owners in (src_ranks, dst_ranks):
                width = source_parts[0].resolved_width * source_parts[0].replication_factor
                if len(owners) != width:
                    raise ModelingError(f"reshard_group_ranks_width_mismatch:{len(owners)}:{width}")
        if crossing_stage and not (source.group_ranks or target.group_ranks or explicit_ranks):
            dst_ranks = tuple(rank + len(src_ranks) for rank in src_ranks)
        source_layout = _rank_boxes(source_parts, src_ranks, shape, strides)
        target_layout = _rank_boxes(target_parts, dst_ranks, shape, strides)
        old = {part.mesh_axis: part for part in source_parts}
        new = {part.mesh_axis: part for part in target_parts}
        if (
            not crossing_stage and not has_slices and not directed_peer_bytes
            and len(source_parts) == len(target_parts) == 1
            and source_parts[0].mesh_axis == target_parts[0].mesh_axis
            and len(src_ranks) == len(dst_ranks) == source_parts[0].shard_width == target_parts[0].shard_width
            and not (source_parts[0].is_partial_sum or target_parts[0].is_partial_sum)
            and (flat_transpose or source_layout != target_layout)
        ):
            if max_hops == 0:
                return unavailable("reshard hop cap exceeded")
            axis = source_parts[0].mesh_axis
            volume, transfers = _transpose_volume(source_layout, target_layout, ranks, packets, flat_transpose=flat_transpose)
            kind = "alltoallv" if asymmetric or volume.matrix else "alltoall"
            bottleneck = _bottleneck(transfers)
            step = ReshardStep(
                kind, axis, ranks, target_parts[0].dimension, bottleneck, sum(t.wire_bytes for t in transfers), transfers,
                local_copy_bytes=sum(volume.local), link_tier=tiers.get(axis, Slot()),
            )
            group = common["group_ranks"]
            return ReshardAction(
                kind, axis, len(ranks), volume.directional, volume.irreducible,
                "same_axis_dim_transpose_alltoall" if src_ranks == dst_ranks else "rank_permutation_reshard", **common,
                directed_peer_bytes=tuple((t.src_rank, t.dst_rank, t.wire_bytes) for t in transfers) if group and volume.matrix else (),
                payload_elements=Slot.of(prod(shape)), element_bits=Slot.of(bits_per_elem), packed_bytes=volume.packed,
                partition_shards=volume.shards, local_copy_bytes=volume.local, peer_matrix_bytes=volume.matrix,
                steps=(step,), total_wire_bytes_per_rank=bottleneck,
            )
        if crossing_stage and any(part.is_partial_sum for part in target_parts):
            return unavailable("pipeline send cannot carry unresolved partial sums")
        for axis, part in new.items():
            if part.is_partial_sum and (
                old.get(axis) != part or (source_layout != target_layout and not allow_residual_partial_skip)
            ):
                return unavailable("target partial sum cannot be synthesized or moved")
        if remote_slice_shape_value is not None or peer_slices_value is not None or directed_peer_bytes or ep_remote_fraction_value is not None:
            if not crossing_stage and "ep" not in old.keys() | new.keys() and not directed_peer_bytes:
                return unavailable("remote slice evidence requires a PP or EP transfer")
            if not crossing_stage and any(
                p.is_partial_sum and new.get(p.mesh_axis) != p for p in source_parts
            ):
                return unavailable("remote slice evidence cannot resolve partial sums")
            if ep_remote_fraction_value not in (None, 0.0, 1.0) and (
                remote_slice_shape_value is None and peer_slices_value is None and not directed_peer_bytes
            ):
                return unavailable("fractional EP traffic requires exact remote slices", symbolic=True)
            if not has_slices and ep_remote_fraction_value == 1.0:
                packet_shapes = (shape,)

        direct = (
            crossing_stage or src_ranks != dst_ranks or bool(directed_peer_bytes)
            or remote_slice_shape_value is not None or peer_slices_value is not None or ep_remote_fraction_value is not None
        )
        if any(part.is_partial_sum for part in target_parts) and direct:
            return unavailable("rank transfer cannot carry unresolved partial sums")
        planned_target = (
            tuple(part for part in source_parts if not part.is_partial_sum) if direct else target_parts
        )
        changes = _axis_changes(source_parts, planned_target, mesh)
        if len(changes) > 3 or len(changes) + direct > max_hops:
            return unavailable("reshard hop cap exceeded")
        if not changes and not direct and source_layout != target_layout:
            return unavailable("axis order changes the target rank layout")

        candidates: list[tuple[ReshardStep, ...]] = []
        for order in permutations(changes):
            try:
                candidates.append(_axis_order(
                    order, source_parts, planned_target, src_ranks, shape, packets, strides, tiers, asymmetric,
                ))
            except _UnsupportedPlacement:
                continue
        if not candidates:
            return unavailable("no legal axis ordering reaches the target layout")
        active_axes = {step.mesh_axis for steps in candidates for step in steps if step.total_wire_bytes}
        rates = {axis: (rate, decimal) for axis, rate, decimal in bandwidths}
        if len(candidates) > 1 and len(active_axes) > 1 and active_axes - rates.keys():
            return unavailable("axis bandwidths are required to compare legal orderings", symbolic=True)
        if any(not isfinite(rate) or rate <= 0 for rate, _ in rates.values()):
            raise ModelingError("reshard_axis_bandwidth_must_be_positive")
        def axis_order_cost(candidate: tuple[ReshardStep, ...]) -> Fraction:
            costs = (
                Fraction(step.max_rank_wire_bytes) / Fraction(rates.get(step.mesh_axis, (1, "1"))[1])
                for step in candidate
            )
            return sum(costs, start=Fraction(0))

        steps = min(candidates, key=axis_order_cost)
        if direct:
            before_send = _rank_boxes(planned_target, src_ranks, shape, strides)
            axis = "pp" if crossing_stage else "ep" if "ep" in old.keys() | new.keys() else (
                next(iter(old), next(iter(new), "replicated"))
            )
            steps += (_rank_transfer_step(
                axis, before_send, target_layout, packets, tiers.get(axis, Slot()), packet_shapes,
                directed_peer_bytes, asymmetric, ep_remote_fraction_value == 0.0,
            ),)
    except _UnsupportedPlacement as exc:
        return unavailable(str(exc))

    if not steps:
        return ReshardAction("none", "replicated", 1, 0, False, "identical_rank_layout", **common)
    transfers = tuple(t for step in steps for t in step.directed_transfers)
    primary = next((step for step in reversed(steps) if step.total_wire_bytes), steps[-1])
    kind = primary.collective
    axis = primary.mesh_axis
    rank_bytes = _bottleneck(transfers)
    forward_bytes: Counter[tuple[int, int]] = Counter()
    for transfer in transfers:
        forward_bytes[transfer.src_rank, transfer.dst_rank] += transfer.wire_bytes
    payload_elems = sum(prod(dims) for dims in packet_shapes if dims) if packet_shapes else prod(shape) if shape else 0
    payload = sum(packets.sizes(dims)[1] for dims in packet_shapes) if packet_shapes else packets.sizes(shape)[1]
    width = 2 if axis == "pp" else widths.get(axis, len(primary.participant_ranks))
    volume = _CollectiveVolume(rank_bytes, rank_bytes > 0, Slot.of(payload))
    if len(steps) == 1 and kind in {"allgather", "reduce_scatter", "allreduce"}:
        previous = old[axis]
        successor = new.get(axis)
        partition = successor if kind == "reduce_scatter" else previous
        assert partition is not None
        if len(source_parts) == 1 and len(target_parts) <= 1 and width == partition.shard_width:
            chunks = _chunk_boxes(tuple((0, extent) for extent in shape), width, partition.dimension, partition.per_rank_extents)
            volume = _collective_volume(chunks, packets, phases=2 if kind == "allreduce" else 1)
            if kind == "allgather" and volume.irreducible:
                volume = replace(volume, packed=Slot.of(volume.shards[0]))
    publish_edges = bool(directed_peer_bytes) or (
        bool(common["group_ranks"]) and kind in {"alltoallv", "p2p"} and direct
    )
    return ReshardAction(
        kind, axis, width, volume.directional, volume.irreducible, primary.reason or kind, **common,
        directed_peer_bytes=tuple((src, dst, size) for (src, dst), size in sorted(forward_bytes.items())) if publish_edges else (),
        payload_elements=Slot.of(payload_elems), element_bits=Slot.of(bits_per_elem), packed_bytes=volume.packed, partition_shards=volume.shards,
        steps=steps, total_wire_bytes_per_rank=rank_bytes,
    )


@dataclass(frozen=True, slots=True)
class ParameterBackingAlloc:
    """Physical backing buffer billed ONCE per (backing_alloc_id, rank, tier) or (alloc, numa, host)."""

    backing_alloc_id: str
    rank: int
    tier: StorageTier
    total_backing_bytes: int
    pp_stage: int = 0
    host_numa_owner: Slot[int] = Slot()


@dataclass(frozen=True, slots=True)
class ParameterPlacementEntry:
    parameter_id: str
    slice_id: str
    backing_alloc_id: str
    backing_offset_bytes: int
    backing_extent_bytes: int
    rank: int
    tier: StorageTier
    logical_shape: tuple[int, ...]
    physical_shape: tuple[int, ...]
    quant_format: QuantFormatSpec
    storage_bytes: int                              # Payload bytes (e.g. 16x32 MXFP4 K-4 = 256 B; 16x64 K-2 = 512 B)
    scale_bytes: int                                # Scale bytes (e.g. 16x32 E8M0 = 16 B / 32 B A5 pair-pack; 16x64 = 32 B)
    transform_bytes: int = 0                        # FlatQuant Kronecker P_left/P_right bytes
    alignment_padding_bytes: int = 0
    pp_stage: int = 0
    axis_coords: tuple[tuple[MeshAxisName, int], ...] = ()
    host_numa_owner: Slot[int] = Slot()


@dataclass(frozen=True, slots=True)
class ParameterPlacementTable:
    """Single post-placement weight/scale/transform ledger (packs after placement, prices backing ONCE)."""

    backing_allocs: tuple[ParameterBackingAlloc, ...]
    entries: tuple[ParameterPlacementEntry, ...]
    placement_sha256: str
    schema_version: Literal["sim.parameter_placement/2"] = field(
        init=False, default="sim.parameter_placement/2"
    )

    def hbm_bytes_on_rank(self, rank: int) -> int:
        seen: dict[tuple[str, int, StorageTier], int] = {}
        for alloc in self.backing_allocs:
            if alloc.rank == rank and alloc.tier == "hbm":
                key = (alloc.backing_alloc_id, alloc.rank, alloc.tier)
                seen[key] = max(seen.get(key, 0), alloc.total_backing_bytes)
        return sum(seen.values())

    def host_ddr_bytes_total(self) -> int:
        seen: dict[tuple[str, Slot[int], StorageTier], int] = {}
        for alloc in self.backing_allocs:
            if alloc.tier in ("host_ddr", "host_pinned"):
                key = (alloc.backing_alloc_id, alloc.host_numa_owner, alloc.tier)
                seen[key] = max(seen.get(key, 0), alloc.total_backing_bytes)
        return sum(seen.values())
