# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared dense projection roles, packed slices and per-rank placed shapes.

[Role]
  One registry describes which semantic matrix subgraphs participate in
  node-local tensor parallelism and how their logical extents become physical
  per-rank extents.  Both the graph rewrite and the weight ledger consume it, so
  residency and communication cannot drift apart.

[Invariants]
  * Only declared matrix roles are sharded; recurrent state, convolution
    weights, norms, gates, embeddings, FFN weights and ordinary attention Q/K/V
    projections remain replicated.
  * Column roles shard output features, row roles shard input features and a
    grouped output pair shards whole groups.  Row roles pad the sharded
    dimension to the local width and the declared weight block; a packed
    column projection splits its output features exactly because its block
    scale lives on the input axis, and a replicated term keeps every feature.
  * ``ROLE_LINEAR_GATE`` is a declared role with local width one: the low-rank
    decay/gate matrices run on the token-owning rank without a collective.
  * ``weight_terms`` list the exact semantic terms represented by a placement;
    packed slices preserve semantic boundaries, byte offsets and quant groups.
  * A width of one reproduces every historical shape and byte count.

[Timeouts & Locks]
  Pure metadata arithmetic; no I/O or locks.

[Side-Effect Policy]
  Read-only immutable records.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from hashlib import sha256

from mindie_agent.sim.ir.linear_sharding import (
    ParameterBackingAlloc,
    ParameterNodeSelector,
    ParameterPlacementEntry,
    ParameterPlacementTable,
    PerLinearShardingPolicy,
    QuantFormatSpec,
    StorageTier,
    WidthExpr,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, LookupResult, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.parallel import ParallelSpec

from .projection_roles import (
    _GROUP_PAIR_TERMS as _GROUP_PAIR_TERMS,
)
from .projection_roles import (
    ATTENTION_INPUT_ROLES as ATTENTION_INPUT_ROLES,
)
from .projection_roles import (
    ATTENTION_ROLES as ATTENTION_ROLES,
)
from .projection_roles import (
    DENSE_MLP_ROLES as DENSE_MLP_ROLES,
)
from .projection_roles import (
    LINEAR_ROLES as LINEAR_ROLES,
)
from .projection_roles import (
    LOCAL_LINEAR_ROLES as LOCAL_LINEAR_ROLES,
)
from .projection_roles import (
    LOGIT_ROLES as LOGIT_ROLES,
)
from .projection_roles import (
    ONE as ONE,
)
from .projection_roles import (
    PARTITION_COLUMN as PARTITION_COLUMN,
)
from .projection_roles import (
    PARTITION_GROUP_PAIR as PARTITION_GROUP_PAIR,
)
from .projection_roles import (
    PARTITION_ROW as PARTITION_ROW,
)
from .projection_roles import (
    REPLICATED_SHARD as REPLICATED_SHARD,
)
from .projection_roles import (
    ROLE_ATTENTION_INPUT as ROLE_ATTENTION_INPUT,
)
from .projection_roles import (
    ROLE_ATTENTION_OUTPUT as ROLE_ATTENTION_OUTPUT,
)
from .projection_roles import (
    ROLE_DENSE_MLP_DOWN as ROLE_DENSE_MLP_DOWN,
)
from .projection_roles import (
    ROLE_DENSE_MLP_UP as ROLE_DENSE_MLP_UP,
)
from .projection_roles import (
    ROLE_DRAFT_LOGITS as ROLE_DRAFT_LOGITS,
)
from .projection_roles import (
    ROLE_LINEAR_GATE as ROLE_LINEAR_GATE,
)
from .projection_roles import (
    ROLE_LINEAR_INPUT as ROLE_LINEAR_INPUT,
)
from .projection_roles import (
    ROLE_LINEAR_OUTPUT as ROLE_LINEAR_OUTPUT,
)
from .projection_roles import (
    ROLE_LOGITS as ROLE_LOGITS,
)
from .projection_roles import (
    ROLE_SHARED_EXPERT_DOWN as ROLE_SHARED_EXPERT_DOWN,
)
from .projection_roles import (
    ROLE_SHARED_EXPERT_UP as ROLE_SHARED_EXPERT_UP,
)
from .projection_roles import (
    ROLE_TARGET_HEAD_ALIAS as ROLE_TARGET_HEAD_ALIAS,
)
from .projection_roles import (
    SHARDED_ROLES as SHARDED_ROLES,
)
from .projection_roles import (
    SHARED_EXPERT_ROLES as SHARED_EXPERT_ROLES,
)
from .projection_roles import (
    ZERO as ZERO,
)
from .projection_roles import (
    ZERO_FLOAT as ZERO_FLOAT,
)
from .projection_roles import (
    _padded_local,
    _role_from_name_category,
)
from .projection_roles import (
    projection_role as projection_role,
)
from .projection_roles import (
    role_from_category as role_from_category,
)
from .projection_roles import (
    role_width as role_width,
)
from .weight_terms import WeightTerm, place_weight_term, placement_mesh
from .weight_terms import (
    _term_local_output as _term_local_output,
)
from .weight_terms import (
    placed_weight_shape as placed_weight_shape,
)

#: ``ROLE_LINEAR_GATE`` is a declared role but never a sharded one: the
#: low-rank decay/gate matrices (``f_b_proj`` / ``g_b_proj``) execute locally
#: on the rank that already owns the tokens, so they carry no collective.
#: Declared catalog shard kinds that keep every output feature on each owner.
_PACKED_GRANULE_KEY = "packed_slices"
_PACKED_SLICES_KEY = "packed_slices"


def parameter_placement_table(
    placements: Iterable[tuple[ParameterBackingAlloc, ParameterPlacementEntry]],
) -> ParameterPlacementTable:
    backing: dict[tuple[str, Slot[int], StorageTier], ParameterBackingAlloc] = {}
    entries: list[ParameterPlacementEntry] = []
    for placement in placements:
        alloc, entry = placement
        host = alloc.tier in {"host_ddr", "host_pinned"}
        key = alloc.backing_alloc_id, alloc.host_numa_owner if host else Slot.of(alloc.rank), alloc.tier
        previous = backing.get(key)
        if previous is None or alloc.total_backing_bytes > previous.total_backing_bytes:
            backing[key] = alloc
        entries.append(entry)
    allocs = tuple(backing.values())
    slices = tuple(entries)
    digest = sha256(repr((allocs, slices)).encode()).hexdigest()
    return ParameterPlacementTable(allocs, slices, digest)


def build_parameter_placement_table(
    terms: Iterable[WeightTerm], quant: QuantSpec, parallel: ParallelSpec, *,
    node_ranks: int = 1, ranks: Slot[Iterable[int]] = EMPTY_SLOT, pp_stage: int = 0,
    tier: StorageTier = "hbm", host_numa_owners: Sequence[int] = (),
    policy: Slot[PerLinearShardingPolicy] = EMPTY_SLOT,
    quant_formats: Slot[dict[str, QuantFormatSpec]] = EMPTY_SLOT,
) -> ParameterPlacementTable:
    weights = tuple(terms)
    return parameter_placement_table(
        placement.value
        for rank in ranks.value_or(range(parallel.world_size))
        for term in weights
        if (placement := place_weight_term(
            term, quant, parallel, node_ranks, rank=rank, pp_stage=pp_stage,
            tier=tier, host_numa_owner=Slot.of(host_numa_owners[rank]) if host_numa_owners else EMPTY_SLOT,
            policy=policy, quant_formats=quant_formats,
        )).present
    )


@dataclass(frozen=True)
class ProjectionSlice:
    """One semantic slice of a packed or unfused projection matrix."""

    semantic_role: str
    byte_offset: int
    logical_extent: int
    physical_extent: int
    quant_category: str
    quant_group_boundaries: tuple[int, ...] = ()
    name: str = ""
    #: Replicated slices keep their full logical extent on every owner rank;
    #: no local split and no collective exchange carries their columns.
    replicated: bool = False


@dataclass(frozen=True)
class ProjectionPlacement:
    """Physical placement of one semantic dense projection region."""

    role: str
    width: int
    partition: str
    logical_rows: int
    logical_cols: int
    physical_rows: int
    physical_cols: int
    groups: int
    weight_terms: tuple[WeightTerm, ...] = ()
    input_layout: str = ""
    output_layout: str = ""
    slices: tuple[ProjectionSlice, ...] = field(default=())


def _placement_for_terms(
    role: str, terms: Sequence[WeightTerm], parallel: ParallelSpec,
) -> ProjectionPlacement:
    width = role_width(role, parallel)
    if not terms:
        raise ModelingError(f"projection_role_absent:{role}")
    if role in ATTENTION_ROLES and any(term.name in _GROUP_PAIR_TERMS for term in terms):
        representative = next(term for term in terms if term.name in {"wo_a", "draft_wo_a"})
        groups = int(representative.groups)
        rows = int(representative.rows)
        cols = int(representative.cols)
        if width > ONE:
            if groups <= ZERO or groups % width != ZERO:
                raise ModelingError("local_tp_group_geometry_indivisible")
            physical_rows = rows // width
            physical_cols = cols
        else:
            physical_rows, physical_cols = rows, cols
        return ProjectionPlacement(
            role, width, PARTITION_GROUP_PAIR, rows, cols, physical_rows,
            physical_cols, groups, tuple(terms), "activation_rows",
            "activation_rows")
    if role in {ROLE_ATTENTION_OUTPUT, ROLE_LINEAR_OUTPUT, ROLE_DENSE_MLP_DOWN, ROLE_SHARED_EXPERT_DOWN}:
        representative = terms[ZERO]
        rows, cols = int(representative.rows), int(representative.cols)
        physical_cols = _padded_local(cols, width, representative)
        return ProjectionPlacement(
            role, width, PARTITION_ROW, rows, cols, rows, physical_cols,
            max((int(term.groups) for term in terms), default=ZERO), tuple(terms),
            "input_feature_shard", "activation_rows")
    columns = {int(term.cols) for term in terms}
    if len(columns) != ONE:
        raise ModelingError("local_tp_packed_input_dimension_mismatch")
    logical_rows = sum(int(term.rows) for term in terms)
    cols = columns.pop()
    if role in {ROLE_LINEAR_INPUT, ROLE_ATTENTION_INPUT, ROLE_DENSE_MLP_UP,
                ROLE_SHARED_EXPERT_UP, ROLE_LOGITS, ROLE_DRAFT_LOGITS}:
        # Packed column projections split output features per term, preserving
        # whole KV heads under replication and replicated low-rank factors.
        physical_rows = sum(_term_local_output(term, width, role=role) for term in terms)
    else:
        physical_rows = _padded_local(logical_rows, width, terms[ZERO])
    return ProjectionPlacement(
        role, width, PARTITION_COLUMN, logical_rows, cols, physical_rows,
        cols, sum(max(ZERO, int(term.groups)) for term in terms),
        tuple(terms), "activation_rows", "output_feature_shard")


def projection_placement(
    model: ModelSpec, plan: LayerPlan, parallel: ParallelSpec, *, role: str | ParameterNodeSelector, node_ranks: int,
    scope: str = "target", policy: Slot[PerLinearShardingPolicy] = EMPTY_SLOT, rank: int = 0,
) -> ProjectionPlacement:
    """Resolve a single typed parameter or an existing packed projection group."""
    from mindie_agent.sim.catalog.weight_layer_terms import layer_weight_terms

    if isinstance(role, ParameterNodeSelector):
        terms = tuple(
            replace(term, parameter_instance=f"l{plan.index}", parameter_block=plan.attention,
                    placement_scope=scope)
            for term in layer_weight_terms(plan, model)
        )
        matches = tuple(term for term in terms if role.matches(term.parameter_selector))
        if len(matches) != ONE:
            raise ModelingError(f"projection_selector_match_count:{role.role}:{len(matches)}")
        term, = matches
        rule = policy.value.resolve_rule(term.parameter_selector) if policy.present else LookupResult.miss()
        rows, cols, _ = placed_weight_shape(term, parallel, node_ranks, policy=policy, rank=rank)
        partitions = tuple(part for part in rule.value.weight_partitions
                           if not part.is_partial_sum and part.mesh_axis != "replicated") if rule.found else ()
        if len(partitions) > ONE:
            raise ModelingError(f"projection_requires_single_matrix_partition:{term.parameter_id}")
        if partitions:
            partition, = partitions
            row = (partition.dimension.present and partition.dimension.value == ONE
                   or partition.tensor_dim in {"k", "in"})
            width = partition.shard_width
            if isinstance(width, WidthExpr):
                width = width.resolve(placement_mesh(parallel, node_ranks), head_count=Slot.of(bound_head_count) if (bound_head_count := term.units) else Slot())
        else:
            row = cols != term.cols
            width = ((term.cols + cols - ONE) // cols if row else (term.rows + rows - ONE) // rows)
        return ProjectionPlacement(
            term.linear_role, width, PARTITION_ROW if row else PARTITION_COLUMN,
            term.rows, term.cols, rows, cols, term.groups, matches,
            "input_feature_shard" if row else "activation_rows",
            "activation_rows" if row else "output_feature_shard",
        )
    if role not in SHARDED_ROLES:
        raise ModelingError(f"projection_role_unsupported:{role}")
    terms = tuple(
        term for term in layer_weight_terms(plan, model)
        if _role_from_name_category(term.name, "") == role
    )
    return _placement_for_terms(role, terms, parallel)


def placed_term_bytes(
    term: WeightTerm, quant: QuantSpec, parallel: ParallelSpec, node_ranks: int, *, source: bool = False,
) -> float:
    """Bytes of one term using the same placed shape as the graph rewrite."""
    from mindie_agent.sim.schema.common import dtype_bytes

    if source and not term.source_owned:
        return ZERO_FLOAT
    if not source and not term.runtime_owned:
        return ZERO_FLOAT
    rows, cols, count = placed_weight_shape(term, parallel, node_ranks, source=source)
    if not source and term.runtime_dtype:
        return float(rows * cols * count) * dtype_bytes(term.runtime_dtype)
    representation = (term.runtime_quant.value
                      if not source and term.runtime_quant.present else term.quant.value_or(quant))
    expert_ids = term.expert_ids or ()
    if expert_ids:
        return float(representation.expert_subset_bytes(
            rows, cols, term.category, expert_ids,
            source=source, include_scales=True,
        ))
    return float(representation.matrix_bytes(
        rows, cols, term.category, source=source)) * float(count)


def projection_slices(
    terms: Iterable[WeightTerm], placement: ProjectionPlacement, quant: QuantSpec,
) -> tuple[ProjectionSlice, ...]:
    """Split a packed column placement along its semantic output slices."""
    terms = tuple(terms)
    if placement.partition != PARTITION_COLUMN:
        return ()
    block = quant.weight_block
    granule = max(ONE, int(block[ONE]) if len(block) > ONE else ONE)
    slices: list[ProjectionSlice] = []
    byte_offset = ZERO
    extent_offset = ZERO
    width = max(ONE, placement.width)
    for term in terms:
        logical = int(term.rows)
        shard = str(term.shard)
        local = _term_local_output(term, width, role=placement.role)
        replicated = (
            (placement.role in {ROLE_LINEAR_INPUT, ROLE_DRAFT_LOGITS}
             and shard == REPLICATED_SHARD)
            or (shard == "kv_out" and width > ONE and local == logical)
        )
        boundaries = tuple(range(granule, local + ONE, granule)) if granule > ONE else ()
        bytes_per_row = float(quant.matrix_payload_bytes(ONE, int(term.cols), term.category))
        slices.append(ProjectionSlice(
            semantic_role=role_from_category(str(term.category)) or placement.role,
            byte_offset=int(byte_offset),
            logical_extent=logical,
            physical_extent=local,
            quant_category=str(term.category),
            quant_group_boundaries=boundaries,
            name=str(term.name),
            replicated=replicated,
        ))
        byte_offset += int(round(bytes_per_row * local))
        extent_offset += local
    del extent_offset
    return tuple(slices)
