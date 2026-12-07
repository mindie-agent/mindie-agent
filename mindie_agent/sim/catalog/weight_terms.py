# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Physical weight representation and sharding.

[Role] Convert logical matrix terms into per-rank resident bytes.
[Invariants] Packing, scales and expert ownership are conserved separately.
[Timeouts & Locks] Pure arithmetic.
[Side-Effect Policy] No I/O.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from mindie_agent.sim.ir.linear_sharding import (
    MeshAxisSpec,
    MeshTopology,
    ParameterBackingAlloc,
    ParameterNodeSelector,
    ParameterPlacementEntry,
    ParameterShardingRule,
    PerLinearShardingPolicy,
    QuantFormatSpec,
    StorageTier,
    WidthExpr,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.parallel import ParallelSpec

from .projection_roles import (
    LOGIT_ROLES,
    REPLICATED_SHARD,
    ROLE_ATTENTION_INPUT,
    ROLE_ATTENTION_OUTPUT,
    ROLE_DENSE_MLP_DOWN,
    ROLE_DENSE_MLP_UP,
    ROLE_DRAFT_LOGITS,
    ROLE_LINEAR_GATE,
    ROLE_LINEAR_INPUT,
    ROLE_LINEAR_OUTPUT,
    ROLE_LOGITS,
    ROLE_SHARED_EXPERT_DOWN,
    ROLE_SHARED_EXPERT_UP,
    ROLE_TARGET_HEAD_ALIAS,
    SHARDED_ROLES,
    _output_local,
    _role_from_name_category,
    parameter_node,
    role_width,
)

ZERO = 0
ONE = 1
FIRST = 0
NODE_RANKS_DEFAULT = 1
#: Upstream vLLM / vLLM-Ascend ``DEFAULT_VOCAB_PADDING_SIZE`` for
#: ``VocabParallelEmbedding`` and ``ParallelLMHead``.
VOCAB_PADDING_SIZE = 64


@dataclass(frozen=True, slots=True)
class WeightTerm:
    name: str
    rows: int
    cols: int
    category: str
    shard: str = "replicated"
    count: int = 1
    groups: int = 0
    units: int = 0
    unit_width: int = 0
    shared_owner: bool = False
    source_owned: bool = True
    quant: Slot[QuantSpec] = EMPTY_SLOT
    runtime_dtype: str = ""
    runtime_quant: Slot[QuantSpec] = EMPTY_SLOT
    #: Declared dense-subgraph placement role and ownership scope.
    placement_role: str = ""
    placement_scope: str = "target"
    #: Already-resolved physical per-rank multiplicity (expert slots).  It is
    #: never divided by EP again.
    resident_count: Slot[int] = EMPTY_SLOT
    #: Runtime residency ownership.  A source-only checkpoint tensor is not a
    #: resident copy; a runtime-only prepared copy is not a logical parameter.
    runtime_owned: bool = True
    #: Concrete logical expert IDs resident on this rank (for mixed-quant
    #: per-EP-rank billing via ``QuantSpec.expert_subset_bytes``).
    expert_ids: tuple[int, ...] = ()
    parameter_instance: str = "*"
    parameter_block: str = "*"
    quant_format: Slot[QuantFormatSpec] = EMPTY_SLOT
    backing_alloc_id: str = ""
    backing_offset_bytes: int = 0

    def __post_init__(self) -> None:
        if (self.expert_ids and self.resident_count.present
                and len(self.expert_ids) != self.resident_count.value):
            raise ModelingError(
                f"catalog_expert_ids_count_mismatch:{len(self.expert_ids)}!={self.resident_count.value}"
            )

    @property
    def parameter_selector(self) -> ParameterNodeSelector:
        scope = self.placement_scope
        if scope == "target":
            if self.category in {"vision", "vision_pos", "projector"} or self.name.startswith("vision_"):
                scope = "vision"
            elif self.category == "dit":
                scope = "diffusion"
            elif self.category == "engram_table":
                scope = "engram"
            elif self.name.startswith("draft_"):
                scope = "draft"
            elif self.name in {"lm_head", "vocab_logits"}:
                scope = "head"
            elif "embedding" in self.name:
                scope = "embed"
        return parameter_node(
            self.name, self.category, scope=scope, block=self.parameter_block,
            instance=self.parameter_instance, shard=self.shard,
        )

    @property
    def linear_role(self) -> str:
        return self.parameter_selector.role

    @property
    def parameter_id(self) -> str:
        return self.parameter_selector.parameter_id

    @property
    def logical_parameters(self) -> int:
        return int(self.rows) * int(self.cols) * int(self.count)

    def _padded_local(self, logical: int, width: int) -> int:
        return _padded_local(logical, width, self)

    def _term_role(self) -> str:
        return _term_role(self)


def _padding_granule(width: int, quant: Slot[QuantSpec]) -> int:
    granule = max(ONE, int(width))
    block = quant.value.weight_block if quant.present else (ZERO, ZERO)
    if block and len(block) > ONE:
        columns = max(ONE, int(block[ONE]))
        granule = int(granule * columns // math.gcd(granule, columns))
    return granule


def padded_shard_width(logical: int, width: int, quant: Slot[QuantSpec]) -> int:
    """Compute a local shard's extent with the weight-scale column alignment."""
    if width <= ONE:
        return int(logical)
    local = (int(logical) + width - ONE) // width
    return int(align_up(local, _padding_granule(width, quant)))


def _padded_local(logical: int, width: int, term: WeightTerm) -> int:
    return padded_shard_width(logical, width, term.quant if term.quant.present else term.runtime_quant)


def _kv_out_local_rows(term: WeightTerm, width: int) -> int:
    """Per-rank KV rows preserving whole KV heads (replicating when heads < width)."""
    units = int(term.units or ZERO)
    unit_width = int(term.unit_width or ZERO)
    if units <= ZERO or unit_width <= ZERO:
        raise ModelingError(f"catalog_kv_shard_granularity_missing:{term.name}")
    if width <= ONE:
        return int(term.rows)
    local_units = max(ONE, (units + int(width) - ONE) // int(width))
    return local_units * unit_width


def _term_role(term: WeightTerm) -> str:
    declared = str(term.placement_role or "")
    if declared in SHARDED_ROLES or declared == ROLE_TARGET_HEAD_ALIAS:
        return declared
    return _role_from_name_category(str(term.name), str(term.category))


def _ceil_div(value: int, divisor: int) -> int:
    return (int(value) + int(divisor) - 1) // int(divisor)


def vocab_parallel_rows(rows: int, width: int, *, source: bool = False) -> int:
    """Per-rank vocabulary rows under vocab-parallel sharding.

    Resident shards (``source=False``, ``width > 1``) pad the vocabulary axis
    to ``lcm(VOCAB_PADDING_SIZE, width)`` before dividing by ``width`` so
    non-divisible vocabularies shard cleanly instead of falling back to full
    replication.  Unsharded (``width <= 1``) and checkpoint-source
    (``source=True``) counts never add runtime padding rows.
    """
    rows_i, width_i = int(rows), max(1, int(width))
    if width_i <= 1:
        return rows_i
    if source:
        return _ceil_div(rows_i, width_i)
    alignment = math.lcm(VOCAB_PADDING_SIZE, width_i)
    return int(align_up(rows_i, alignment)) // width_i


def _local_groups(groups: int, tp: int) -> tuple[int, bool]:
    if groups <= 0:
        return 0, False
    if groups % tp == 0:
        return groups // tp, True
    return groups, False


def _base_weight_shape(
    term: WeightTerm, parallel: ParallelSpec, node_ranks: int, count: int, *,
    source: bool,
) -> tuple[int, int, int]:
    rows, cols = int(term.rows), int(term.cols)
    tp, etp = parallel.tp, parallel.etp
    kda_tp = tp * parallel.pcp if term.name.startswith("kda_") else tp
    if term.shard == "replicated":
        return rows, cols, count
    if term.shard == "out_tp":
        if term.category == "lm_head" or _term_role(term) in LOGIT_ROLES:
            return vocab_parallel_rows(rows, tp, source=source), cols, count
        return _ceil_div(rows, kda_tp), cols, count
    if term.shard == "in_tp":
        return rows, _ceil_div(cols, kda_tp), count
    if term.shard == "kv_out":
        if term.units <= 0 or term.unit_width <= 0:
            raise ModelingError(f"catalog_kv_shard_granularity_missing:{term.name}")
        local_units = max(1, _ceil_div(term.units, tp))
        return local_units * term.unit_width, cols, count
    if term.shard == "expert_gate_up":
        return _ceil_div(rows, etp), cols, count
    if term.shard == "expert_down":
        return rows, _ceil_div(cols, etp), count
    if term.shard == "dense_up":
        return _ceil_div(rows, tp), cols, count
    if term.shard == "dense_down":
        return rows, _ceil_div(cols, tp), count
    if term.shard == "embedding":
        return vocab_parallel_rows(rows, tp, source=source), cols, count
    if term.shard == "node":
        return _ceil_div(rows, max(1, node_ranks)), cols, count
    if term.shard == "group_out":
        local, _ = _local_groups(term.groups, tp)
        if term.groups <= 0:
            raise ModelingError("catalog_group_term_missing_groups")
        return max(1, rows * local // term.groups), cols, count
    if term.shard == "group_in":
        local, _ = _local_groups(term.groups, tp)
        if term.groups <= 0:
            raise ModelingError("catalog_group_term_missing_groups")
        return rows, max(1, cols * local // term.groups), count
    raise ModelingError(f"catalog_weight_shard_unsupported:{term.shard}")


def term_bytes(
    term: WeightTerm, quant: QuantSpec, parallel: ParallelSpec,
    node_ranks: int = NODE_RANKS_DEFAULT, *, source: bool = False,
) -> float:
    if source and not term.source_owned:
        return 0.0
    if not source and not term.runtime_owned:
        return 0.0
    rows, cols, count = placed_weight_shape(term, parallel, node_ranks, source=source)
    if not source and term.runtime_dtype:
        return float(rows * cols * count) * dtype_bytes(term.runtime_dtype)
    representation = term.quant.value_or(quant) if source else term.runtime_quant.value_or(term.quant.value_or(quant))
    if term.expert_ids:
        return float(representation.expert_subset_bytes(
            rows, cols, term.category, term.expert_ids,
            source=source, include_scales=True,
        ))
    per_matrix = representation.matrix_bytes(rows, cols, term.category, source=source)
    return float(per_matrix) * float(count)


def term_payload_bytes(
    term: WeightTerm, quant: QuantSpec, parallel: ParallelSpec,
    node_ranks: int = NODE_RANKS_DEFAULT, *, source: bool = False,
) -> float:
    """Packed payload bytes of one term (quant scales/zero-points excluded)."""
    if source and not term.source_owned:
        return 0.0
    if not source and not term.runtime_owned:
        return 0.0
    rows, cols, count = placed_weight_shape(term, parallel, node_ranks, source=source)
    if not source and term.runtime_dtype:
        return float(rows * cols * count) * dtype_bytes(term.runtime_dtype)
    representation = term.quant.value_or(quant) if source else term.runtime_quant.value_or(term.quant.value_or(quant))
    if term.expert_ids:
        return float(representation.expert_subset_bytes(
            rows, cols, term.category, term.expert_ids,
            source=source, include_scales=False,
        ))
    per_matrix = representation.matrix_payload_bytes(
        rows, cols, term.category, source=source,
    )
    return float(per_matrix) * float(count)


def _t(name: str, rows: int, cols: int, category: str, shard: str = "replicated",
       count: int = 1, groups: int = 0, units: int = 0,
       unit_width: int = 0) -> WeightTerm:
    if rows <= 0 or cols <= 0:
        raise ModelingError(f"catalog_weight_term_invalid:{name}:{rows}x{cols}")
    return WeightTerm(name, int(rows), int(cols), category, shard, int(count),
                      int(groups), int(units), int(unit_width))


def _term_local_output(
    term: WeightTerm, width: int, *, role: str = "", source: bool = False,
) -> int:
    """Per-rank output features one packed term contributes on each owner."""
    shard = str(term.shard)
    resolved_role = role or _term_role(term)
    if resolved_role in {ROLE_LINEAR_INPUT, ROLE_DRAFT_LOGITS} and shard == REPLICATED_SHARD:
        return int(term.rows)
    if shard == "kv_out":
        return _kv_out_local_rows(term, width)
    if resolved_role in LOGIT_ROLES:
        return vocab_parallel_rows(int(term.rows), width, source=source)
    return _output_local(int(term.rows), width)


def placed_weight_shape(
    term: WeightTerm, parallel: ParallelSpec, node_ranks: int, *, source: bool = False,
    policy: Slot[PerLinearShardingPolicy] = EMPTY_SLOT, rank: int = 0,
) -> tuple[int, int, int]:
    """Resolve physical matrix dimensions and per-rank multiplicity together."""
    role = _term_role(term)
    width = role_width(role, parallel) if role in SHARDED_ROLES else ONE
    rows, cols, count = int(term.rows), int(term.cols), int(term.count)
    expert_ids = term.expert_ids or ()
    resident = term.resident_count
    if expert_ids:
        count = len(expert_ids)
    elif resident.present:
        count = resident.value
    rule = _placement_rule(term, policy)
    if rule.present:
        return _policy_shape(term, parallel, node_ranks, rule.value, rank, count)
    if not expert_ids and not resident.present and term.shard in {"expert_gate_up", "expert_down"}:
        count = _ceil_div(count, parallel.ep)
    if role == ROLE_LINEAR_GATE:
        # Unsharded local execution: every owner keeps the whole matrix.
        return rows, cols, count
    if width <= ONE:
        return _base_weight_shape(term, parallel, node_ranks, count, source=source)
    tp = max(ONE, int(parallel.tp or ONE))
    pcp = max(ONE, int(parallel.pcp or ONE))
    eff_width = width
    if (role not in LOGIT_ROLES
            and str(term.shard) != REPLICATED_SHARD
            and tp > ONE):
        eff_width = max(width, tp)
    if pcp > ONE and str(term.name).startswith("kda_") and str(
            term.shard) in {"out_tp", "in_tp"}:
        eff_width = max(eff_width, tp * pcp)
    if role == ROLE_ATTENTION_OUTPUT and (term.name in {"wo_a", "wo_b", "draft_wo_a", "draft_wo_b"}):
        groups = int(term.groups)
        if groups <= ZERO or groups % eff_width != ZERO:
            raise ModelingError("local_tp_group_geometry_indivisible")
        if term.name.endswith("_a"):
            return rows // eff_width, cols, count
        return rows, cols // eff_width, count
    if role == ROLE_ATTENTION_INPUT and str(term.shard) == "kv_out":
        return _kv_out_local_rows(term, eff_width), cols, count
    if role in {ROLE_ATTENTION_OUTPUT, ROLE_LINEAR_OUTPUT, ROLE_DENSE_MLP_DOWN, ROLE_SHARED_EXPERT_DOWN}:
        return rows, _padded_local(cols, eff_width, term), count
    if role in {ROLE_LINEAR_INPUT, ROLE_ATTENTION_INPUT, ROLE_DENSE_MLP_UP,
                ROLE_SHARED_EXPERT_UP, ROLE_LOGITS, ROLE_DRAFT_LOGITS}:
        return _term_local_output(term, eff_width, role=role, source=source), cols, count
    return _padded_local(rows, eff_width, term), cols, count


def _placement_rule(
    term: WeightTerm, policy: Slot[PerLinearShardingPolicy],
) -> Slot[ParameterShardingRule]:
    if not policy.present:
        return EMPTY_SLOT
    result = policy.value.resolve_rule(term.parameter_selector)
    if not result.found and policy.value.strict_total_coverage:
        raise ModelingError(f"parameter_sharding_rule_missing:{term.parameter_id}")
    return Slot.of(result.value) if result.found else EMPTY_SLOT


def placement_mesh(parallel: ParallelSpec, node_ranks: int) -> MeshTopology:
    tp, pcp, pp, dp = parallel.tp, parallel.pcp, parallel.pp, parallel.dp
    return MeshTopology((
        MeshAxisSpec("tp", tp), MeshAxisSpec("pcp", pcp, tp),
        MeshAxisSpec("pp", pp, tp * pcp), MeshAxisSpec("dp", dp, tp * pcp * pp),
        MeshAxisSpec("external_dp", parallel.external_dp, tp * pcp * pp * dp),
        MeshAxisSpec("dcp", parallel.cp), MeshAxisSpec("cp", parallel.cp),
        MeshAxisSpec("ep", parallel.ep, parallel.etp), MeshAxisSpec("expert_tp", parallel.etp),
        MeshAxisSpec("local_tp", node_ranks), MeshAxisSpec("world", parallel.world_size),
    ), parallel.world_size)


def _policy_shape(
    term: WeightTerm, parallel: ParallelSpec, node_ranks: int,
    rule: ParameterShardingRule, rank: int, count: int,
) -> tuple[int, int, int]:
    mesh = placement_mesh(parallel, node_ranks)
    shape = [term.rows, term.cols, count]
    for partition in rule.weight_partitions:
        if partition.is_partial_sum or partition.mesh_axis == "replicated":
            continue
        axis = next(axis for axis in mesh.axes if axis.axis == partition.mesh_axis)
        dim = partition.dimension.value if partition.dimension.present else {
            "n": 0, "out": 0, "k": 1, "in": 1, "expert": 2,
        }.get(str(partition.tensor_dim).lower())
        if dim is None or dim not in range(len(shape)):
            raise ModelingError(f"parameter_sharding_dim_unknown:{term.parameter_id}:{partition.tensor_dim}")
        width = partition.shard_width
        if isinstance(width, WidthExpr):
            width = width.resolve(mesh, head_count=Slot.of(bound_head_count) if (bound_head_count := term.units) else Slot())
        stride = axis.stride * partition.subgroup_stride * rule.rank_subgroup_stride
        if partition.participant_groups:
            group = next((group for group in partition.participant_groups if rank in group), ())
            if not group:
                return 0, 0, 0
            index = group.index(rank)
        else:
            index = (rank // stride) % (width * partition.replication_factor)
        coord = index // partition.replication_factor
        extent = shape[dim]
        unit = term.unit_width if dim == 0 and term.shard == "kv_out" else 1
        if partition.per_rank_extents:
            if len(partition.per_rank_extents) != width or sum(partition.per_rank_extents) != extent:
                raise ModelingError(f"parameter_sharding_extents_invalid:{term.parameter_id}:{extent}:{width}")
            shape[dim] = partition.per_rank_extents[coord]
        else:
            quotient, remainder = divmod(extent // unit, width)
            if remainder and rule.require_exact_divisibility:
                raise ModelingError(f"parameter_sharding_indivisible:{term.parameter_id}:{extent}:{width}")
            shape[dim] = (quotient + (coord < remainder)) * unit
    return shape[0], shape[1], shape[2]


def _physical_weight_bytes(
    fmt: QuantFormatSpec, local_shape: tuple[int, int], count: int,
) -> tuple[tuple[int, int], int, int, int, int]:
    rows, cols = local_shape
    payload, scales, transform = fmt.physical_bytes(local_shape)
    physical = local_shape
    if fmt.storage_layout in {"FRACTAL_NZ", "FRACTAL_ZN"}:
        granule_n, granule_k = fmt.padding_granule
        c0 = 512 // fmt.payload_bits if fmt.payload_bits == 32 else 256 // fmt.payload_bits
        physical = (align_up(rows, max(16, granule_n)),
                    align_up(cols, max(c0, fmt.fractal_c0_elements, granule_k)))
    packed_payload, packed_scales, _ = fmt.physical_bytes(physical)
    if fmt.zero_point_bits:
        group_n, group_k = fmt.group_shape
        zero_groups = _ceil_div(physical[0], group_n or physical[0]) * _ceil_div(
            physical[1], group_k or physical[1])
        packed_scales += _ceil_div(zero_groups * fmt.zero_point_bits, 8)
    if fmt.transform.op == "flatquant_kronecker" and not transform:
        transform = int(sum(math.prod(shape) for shape in fmt.transform.kronecker_factor_shapes)
                        * dtype_bytes(fmt.transform.transform_dtype.lower()))
    return physical, payload * count, packed_scales * count, transform, (packed_payload - payload) * count


def place_weight_term(
    term: WeightTerm, quant: QuantSpec, parallel: ParallelSpec, node_ranks: int = 1, *,
    rank: int = 0, pp_stage: int = 0, tier: StorageTier = "hbm",
    host_numa_owner: Slot[int] = EMPTY_SLOT, policy: Slot[PerLinearShardingPolicy] = EMPTY_SLOT,
    quant_formats: Slot[dict[str, QuantFormatSpec]] = EMPTY_SLOT,
) -> Slot[tuple[ParameterBackingAlloc, ParameterPlacementEntry]]:
    if not term.runtime_owned:
        return EMPTY_SLOT
    placement_rule = _placement_rule(term, policy)
    rows, cols, count = placed_weight_shape(term, parallel, node_ranks, policy=policy, rank=rank)
    if min(rows, cols, count) == 0:
        return EMPTY_SLOT
    fmt = term.quant_format.value if term.quant_format.present else None
    if placement_rule.present:
        rule = placement_rule.value
        fmt = quant_formats.value_or({}).get(rule.quant_format_id, fmt)
        if fmt is not None and fmt.format_id.casefold() != rule.quant_format_id.casefold():
            raise ModelingError(f"parameter_quant_format_missing:{rule.quant_format_id}")
        if fmt is None and rule.quant_format_id not in {"BF16", "FP16", "FP32"}:
            raise ModelingError(f"parameter_quant_format_missing:{rule.quant_format_id}")
        if fmt is None:
            bits = int(8 * dtype_bytes(rule.quant_format_id.lower()))
            fmt = QuantFormatSpec(rule.quant_format_id, bits, bits, storage_layout=rule.storage_layout)
        elif rule.storage_layout != "ND":
            fmt = replace(fmt, storage_layout=rule.storage_layout)
    local = (rows, cols)
    if fmt is None:
        legacy = term.runtime_quant.value_or(term.quant.value_or(quant))
        name = term.runtime_dtype or legacy.format_for(term.category)
        bits = 4 if name in {"mxfp4", "fp4", "fp4_e2m1", "int4", "w4a8", "w4a16"} else (
            8 if name in {"fp8", "fp8_e4m3", "fp8_e5m2", "int8", "w8a8"} else int(8 * dtype_bytes(name)))
        fmt = QuantFormatSpec(name.upper(), bits, bits)
        physical, transform, padding = local, 0, 0
        payload = math.ceil(term_payload_bytes(term, quant, parallel, node_ranks))
        scales = math.ceil(term_bytes(term, quant, parallel, node_ranks)) - payload
    else:
        physical, payload, scales, transform, padding = _physical_weight_bytes(fmt, local, count)
    extent = payload + scales + transform + padding
    alloc_id = term.backing_alloc_id or term.parameter_id
    offset = term.backing_offset_bytes
    shape_prefix = (count,) if count > 1 or term.count > 1 else ()
    alloc = ParameterBackingAlloc(alloc_id, rank, tier, offset + extent, pp_stage, host_numa_owner)
    entry = ParameterPlacementEntry(
        term.parameter_id, f"{term.parameter_id}:r{rank}", alloc_id, offset, extent, rank, tier,
        ((term.count,) if shape_prefix else ()) + (term.rows, term.cols), shape_prefix + physical,
        fmt, payload, scales, transform, padding, pp_stage, host_numa_owner=host_numa_owner,
    )
    return Slot.of((alloc, entry))


# Historical import used by the weight catalog.
_sharded_shape = placed_weight_shape
