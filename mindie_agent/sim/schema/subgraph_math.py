# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Fusion-invariant subgraph DAG math and shared efficiency evaluation.

[Role]
  Derive one ``SubgraphMathSummary`` per exported semantic subgraph and one
  ``subgraph_math_by_family`` roll-up, then evaluate Cube/Vector MFU and
  boundary/realized MBU through the single function shared by ``mindie-sim``
  and ``mindie-profiler``.

[Invariants]
  * Fusion never changes algebraic compute. Algebraic counters come from the
    untouched pre-lowering semantic member nodes, so a fused resource boundary
    changes realized bytes but never the semantic Cube/Vector totals; physical
    counters are never renamed into algebraic ones.
  * Boundary HBM bytes are the unfused semantic member bytes minus the internal
    producer/consumer round-trips that a selected fusion keeps on chip. An
    incomplete semantic ledger stays unavailable with an explicit reason instead
    of an invented zero.
  * ``effective_physical_work`` charges every unfused semantic node once and
    every selected native fusion once; a partially selected fusion has unknown
    realized work rather than a proportional invention.
  * Overlapping semantic-family ownership is a hard error: family roll-ups use
    disjoint unions and are never advertised as whole-model totals.
  * Efficiency evaluation preserves a valid observed ``0`` and scales work by
    the number of complete compatible invocations.

[Timeouts & Locks]
  Pure arithmetic over one already-exported structure graph; no Engine run,
  device access, waits or locks.

[Side-Effect Policy]
  Pure functions returning new records; ``attach_subgraph_math`` mutates only
  the caller-owned payload it is explicitly given, before its content digest.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TypedDict

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, Metric, ScalarMetric, Slot
from mindie_agent.sim.schema.structure_native import (
    NULL,
    WireFields,
    WireMap,
    WireValue,
    is_wire_array,
    is_wire_dict,
    wire_array,
    wire_field,
    wire_map,
    wire_number,
    wire_text,
    wire_truth,
)

SEMANTIC_FAMILIES: tuple[str, ...] = (
    "attention", "indexer", "moe_ffn", "dense_ffn", "mhc_residual", "norm_quant",
    "recurrent_gdn_kda",
)
ROLE_FAMILIES: dict[str, str] = {
    "attention_residual": "mhc_residual",
    "attn_res_prefix_point": "mhc_residual",
    "residual": "mhc_residual",
    "hc_pre": "mhc_residual",
    "hc_post": "mhc_residual",
    "compressor": "attention",
    "mla_prolog": "attention",
    "qkv_norm_rope": "attention",
    "key_pool": "indexer",
    "pool_key_indexer": "indexer",
    "lightning_indexer": "indexer",
    "quant_lightning_indexer": "indexer",
    "router_selection": "moe_ffn",
    "grouped_gate_up_situ_quant": "moe_ffn",
    "grouped_gate_up_activation_quant": "moe_ffn",
    "grouped_gate_up_act": "moe_ffn",
    "situ_quant": "norm_quant",
    "gated_rmsnorm": "norm_quant",
    "gdn_chunk": "recurrent_gdn_kda",
    "gdn_recurrent": "recurrent_gdn_kda",
    "kda_recurrent": "recurrent_gdn_kda",
    "kda_chunk": "recurrent_gdn_kda",
}
DECLARATION_FAMILIES: dict[str, str] = {
    "mla": "attention",
    "dsa": "attention",
    "qkv_preprocess": "attention",
    "compressed_attention": "attention",
    "attn_res_prefix": "mhc_residual",
    "pooled_indexer": "indexer",
    "moe": "moe_ffn",
    "situ": "norm_quant",
    "norm_gate": "norm_quant",
    "mhc": "mhc_residual",
    "gdn": "recurrent_gdn_kda",
    "kda": "recurrent_gdn_kda",
}
WORK_FIELDS = ("hbm_bytes", "flops", "vector_ops", "link_bytes")
CANONICAL_DTYPE_FAMILIES = {
    "fp8_e4m3": "fp8",
    "fp8_e5m2": "fp8",
    "fp4_e2m1": "fp4",
    "mxfp4": "fp4",
    "int8_w8a8": "int8",
}
ALGEBRAIC_WORK_UNAVAILABLE = "algebraic_work_unavailable"
BOUNDARY_LEDGER_UNAVAILABLE = "boundary_access_ledger_unavailable"
REALIZED_BELOW_BOUNDARY = "realized_hbm_below_minimal_boundary"
ROLLUP_SCOPE = "declared_semantic_subgraph_union"
COMM_UNATTRIBUTED = "unattributed"
_PERSISTENT_STATE_WRITE_FAMILIES = frozenset({"cache_store", "kv_cache_write"})


class SubgraphEfficiencyReport(TypedDict):
    """Shared efficiency record returned by ``evaluate_subgraph_efficiency``."""

    algebraic_cube_mfu: float | JsonNull
    algebraic_vector_mfu: float | JsonNull
    minimal_boundary_mbu: float | JsonNull
    realized_mbu: float | JsonNull
    fusion_headroom_bytes: float | JsonNull
    byte_accounting_consistent: bool | JsonNull


@dataclass(frozen=True, slots=True)
class SubgraphMathSummary:
    """One exported subgraph instance under active parameterization."""

    subgraph_id: str
    subgraph_kind: str
    semantic_family: Slot[str]
    phase: str
    layer_multiplicity: int
    parameterization: WireMap
    algebraic_cube_flops: ScalarMetric
    algebraic_cube_flops_by_dtype: Metric[Mapping[str, float]]
    algebraic_vector_ops: ScalarMetric
    minimal_boundary_hbm_bytes: ScalarMetric
    realized_hbm_bytes: ScalarMetric
    unavailable_reasons: tuple[str, ...]
    parallel_comm_bytes: ScalarMetric = Metric.unobserved()
    parallel_comm_by_domain: Metric[Mapping[str, float]] = Metric.unobserved()
    boundary_breakdown_bytes: Metric[Mapping[str, float]] = Metric.unobserved()
    fusion_hbm_overhead_bytes: ScalarMetric = Metric.unobserved()
    fusion_byte_efficiency: ScalarMetric = Metric.unobserved()

    def to_dict(self) -> WireFields:
        """Project metrics onto the original nullable wire fields."""
        return {
            "subgraph_id": self.subgraph_id,
            "subgraph_kind": self.subgraph_kind,
            "semantic_family": self.semantic_family.value if self.semantic_family.present else NULL,
            "phase": self.phase,
            "layer_multiplicity": self.layer_multiplicity,
            "parameterization": self.parameterization,
            "algebraic_cube_flops": _metric_wire(self.algebraic_cube_flops),
            "algebraic_cube_flops_by_dtype": _metric_wire(self.algebraic_cube_flops_by_dtype),
            "algebraic_vector_ops": _metric_wire(self.algebraic_vector_ops),
            "minimal_boundary_hbm_bytes": _metric_wire(self.minimal_boundary_hbm_bytes),
            "realized_hbm_bytes": _metric_wire(self.realized_hbm_bytes),
            "fusion_hbm_overhead_bytes": _metric_wire(self.fusion_hbm_overhead_bytes),
            "fusion_byte_efficiency": _metric_wire(self.fusion_byte_efficiency),
            "parallel_comm_bytes": _metric_wire(self.parallel_comm_bytes),
            "parallel_comm_by_domain": _metric_wire(self.parallel_comm_by_domain),
            "boundary_breakdown_bytes": _metric_wire(self.boundary_breakdown_bytes),
            "unavailable_reasons": list(self.unavailable_reasons),
        }


def _metric_wire(metric: Metric[WireValue]) -> WireValue:
    return metric.value if metric.status == "present" else NULL


def _wire_nodes(value: WireValue) -> list[WireMap]:
    return [wire_map(item) for item in wire_array(value)]


def _wire_ids(value: WireValue) -> tuple[str, ...]:
    return tuple(wire_text(item) for item in wire_array(value))


def _report_nodes(report: WireMap, field: str) -> dict[str, WireMap]:
    return {wire_text(node["node_id"]): node for node in _wire_nodes(report[field])}


def _first_text(*values: WireValue) -> str:
    return next((value for value in values if isinstance(value, str) and value), "")


@dataclass(frozen=True, slots=True)
class PhysicalTotals:
    hbm_bytes: float
    flops: float
    vector_ops: float
    link_bytes: float


@dataclass(frozen=True, slots=True)
class SemanticMemberWork:
    hbm_bytes: float
    flops: float
    vector_ops: float
    mte2_bytes: float
    mte3_bytes: float
    matrix_flops: Mapping[str, float]

    @classmethod
    def from_wire(cls, fields: WireMap) -> Slot[SemanticMemberWork]:
        hbm = _finite_count(wire_field(fields, "hbm_bytes"))
        cube = _finite_count(wire_field(fields, "flops"))
        vector = _finite_count(wire_field(fields, "vector_ops"))
        reads = _finite_count(wire_field(fields, "mte2_bytes"))
        writes = _finite_count(wire_field(fields, "mte3_bytes"))
        matrix = wire_field(fields, "matrix_flops")
        if (not all(count.present for count in (hbm, cube, vector, reads, writes))
                or not isinstance(matrix, Mapping)):
            return EMPTY_SLOT
        by_dtype = {}
        for dtype, value in matrix.items():
            count = _finite_count(value)
            if not count.present:
                return EMPTY_SLOT
            if count.value > 0:
                by_dtype[dtype] = count.value
        return Slot.of(cls(hbm.value, cube.value, vector.value, reads.value, writes.value, by_dtype))


def _finite_count(value: WireValue) -> Slot[float]:
    count = wire_number(value)
    return count if count.present and math.isfinite(count.value) and count.value >= 0 else EMPTY_SLOT


@dataclass(frozen=True, slots=True)
class MathNodeDeclaration:
    family: str
    dtype: str
    composite_shared: bool
    persistent_cache: bool
    communication_domain: str

    @classmethod
    def from_wire(cls, node: WireMap) -> MathNodeDeclaration:
        op = wire_map(wire_field(node, "operator"))
        declared = wire_map(wire_field(op, "metadata"))
        return cls(
            family=_first_text(wire_field(node, "family"), wire_field(op, "family")).strip().lower(),
            dtype=wire_text(wire_field(op, "dtype")),
            composite_shared=wire_truth(wire_field(declared, "composite_shared_subgraphs")),
            persistent_cache=(
                wire_truth(wire_field(declared, "cache_visible"))
                or wire_text(wire_field(declared, "state_value_output")).strip().lower() == "persistent_cache"
            ),
            communication_domain=_first_text(
                wire_field(declared, "parallel_domain"), wire_field(declared, "collective_domain"),
            ),
        )


@dataclass(frozen=True, slots=True)
class SemanticLedger:
    algebraic_cube_flops: float
    algebraic_cube_flops_by_dtype: Mapping[str, float]
    algebraic_vector_ops: float
    boundary_hbm: float
    boundary_breakdown_bytes: Mapping[str, float]


def semantic_family_of_group(group: WireMap) -> Slot[str]:
    """Find the declared semantic owner when the group has one."""
    family = ROLE_FAMILIES.get(wire_text(wire_field(group, "role")))
    if family is not None:
        return Slot.of(family)
    declaration = DECLARATION_FAMILIES.get(wire_text(wire_field(group, "family")))
    if declaration is not None:
        return Slot.of(declaration)
    structure = wire_map(wire_field(group, "structure"))
    if wire_truth(wire_field(structure, "attention_kind")):
        return Slot.of("attention")
    ffn = wire_text(wire_field(structure, "ffn_kind"))
    if ffn == "moe":
        return Slot.of("moe_ffn")
    if ffn:
        return Slot.of("dense_ffn")
    return EMPTY_SLOT


def boundary_bytes(
    accesses: Iterable[tuple[Hashable, str, int, int]], *, complete: bool, hbm_cold: bool,
) -> Metric[int]:
    """Union explicit read/write byte intervals for a complete cold-HBM ledger.

    ``accesses`` items are ``(physical_storage_key, "read" | "write", start,
    stop)``. Storage keys include placement and allocation identity. Boundary
    tensor bytes are not an unconditional minimum HBM transfer when data may
    already reside in L2, so ``hbm_cold`` is required.
    """
    if not complete or not hbm_cold:
        return Metric.unobserved()

    spans: dict[tuple[Hashable, str], list[tuple[int, int]]] = defaultdict(list)
    for storage_key, direction, start, stop in accesses:
        if direction not in {"read", "write"} or start < 0 or stop < start:
            raise ValueError("invalid_boundary_access")
        spans[(storage_key, direction)].append((start, stop))

    total = 0
    for ranges in spans.values():
        end = 0
        for start, stop in sorted(ranges):
            total += max(0, stop - max(start, end))
            end = max(end, stop)
    return Metric.present(total)


def effective_physical_work(
    report: WireMap, member_ids: Iterable[str],
) -> tuple[Slot[PhysicalTotals], tuple[str, ...]]:
    """Charge unfused members and selected fusions exactly once.

    ``resource_operators`` contains selected fused operators only, so summing it
    for an unfused graph is zero while adding it to every semantic node charges
    a selected fusion twice. This resolves each selected fusion once and returns
    ``(totals, reasons)`` with an empty totals slot when work is incomplete.
    """
    nodes = _report_nodes(report, "nodes")
    resources = _report_nodes(report, "resource_operators")
    selected = frozenset(member_ids)
    if not selected <= nodes.keys():
        raise ValueError("unknown_subgraph_member")

    owners: dict[str, tuple[str, ...]] = {}
    covered: dict[str, set[str]] = defaultdict(set)
    for node_id, node in nodes.items():
        boundary = wire_map(wire_field(node, "resource_boundary"))
        if boundary.get("kind") != "internal_to_selected_native_fusion":
            continue
        resource_ids = _wire_ids(boundary["operator_ids"])
        if not resource_ids or any(key not in resources for key in resource_ids):
            raise ValueError("dangling_resource_boundary")
        owners[node_id] = resource_ids
        for resource_id in resource_ids:
            covered[resource_id].add(node_id)

    atoms: dict[tuple[str, str], WireMap] = {}
    for node_id in selected:
        if node_id not in owners:
            atoms[("node", node_id)] = nodes[node_id]
            continue
        for resource_id in owners[node_id]:
            if not covered[resource_id] <= selected:
                return EMPTY_SLOT, ("partial_selected_fusion:" + resource_id,)
            atoms[("resource", resource_id)] = resources[resource_id]

    totals = dict.fromkeys(WORK_FIELDS, 0.0)
    for atom in atoms.values():
        work = wire_field(atom, "physical_work")
        if not isinstance(work, Mapping):
            return EMPTY_SLOT, ("physical_work_unavailable:" + wire_text(atom["node_id"]),)
        for field in WORK_FIELDS:
            value = work.get(field)
            if (not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                return EMPTY_SLOT, ("physical_work_incomplete:" + wire_text(atom["node_id"]),)
            totals[field] += value
    return Slot.of(PhysicalTotals(
        hbm_bytes=totals["hbm_bytes"], flops=totals["flops"],
        vector_ops=totals["vector_ops"], link_bytes=totals["link_bytes"],
    )), ()


def _composite_shared_node_ids(groups: Sequence[WireMap], nodes_by_id: Mapping[str, WireMap]) -> set[str]:
    shared: set[str] = set()
    for group in groups:
        coverage = wire_map(wire_field(group, "coverage"))
        if (
            wire_truth(wire_field(coverage, "composite_shared")) or coverage.get("kind") == "composite_shared"
        ):
            shared.update(_wire_ids(wire_field(group, "node_ids")))
    shared.update(node_id for node_id, node in nodes_by_id.items()
                  if MathNodeDeclaration.from_wire(node).composite_shared)
    return shared


def exclusive_family_members(
    groups: Sequence[WireMap], family_for: Callable[[WireMap], Slot[str]], *,
    nodes_by_id: Mapping[str, WireMap],
) -> dict[str, set[str]]:
    """Union members per family and reject unresolved cross-family ownership."""
    composite_shared = _composite_shared_node_ids(groups, nodes_by_id)
    by_family: dict[str, set[str]] = defaultdict(set)
    primary_owner: dict[str, str] = {}
    for group in groups:
        match = family_for(group)
        if not match.present:
            continue
        family = match.value
        for node_id in _wire_ids(group["node_ids"]):
            if node_id in composite_shared:
                owner = primary_owner.setdefault(node_id, family)
                if owner == family:
                    by_family[family].add(node_id)
            else:
                by_family[family].add(node_id)

    assigned: set[str] = set()
    for family, members in sorted(by_family.items()):
        if assigned & members:
            raise ValueError("overlapping_semantic_family_ownership:" + family)
        assigned.update(members)
    return by_family


def _node_input_records(node: WireMap) -> Sequence[WireValue]:
    values = wire_map(wire_field(node, "values"))
    inputs = wire_field(values, "inputs")
    if is_wire_array(inputs):
        return inputs
    return wire_array(wire_field(node, "inputs"))


def _producer_aliases(node_id: str, node: WireMap) -> set[str]:
    aliases = {node_id}
    if "/" in node_id:
        aliases.add(node_id.split("/", 1)[1])
    op = wire_map(wire_field(node, "operator"))
    aliases.update(text for fields in (node, op) if (text := wire_text(wire_field(fields, "op_id"))))
    return aliases


def _typed_edge_bytes(
    consumer_node: WireMap, producer_id: str, producer_node: WireMap,
) -> Slot[float]:
    """Return declared consumer read bytes from ``producer_id`` when typed values resolve them."""
    records = _node_input_records(consumer_node)
    if not records:
        return EMPTY_SLOT
    aliases = _producer_aliases(producer_id, producer_node)
    matched: list[float] = []
    all_resolved = True
    for item in records:
        if not isinstance(item, Mapping):
            all_resolved = False
            continue
        producer = wire_text(wire_field(item, "producer"))
        count = wire_number(wire_field(item, "bytes"))
        if producer in aliases:
            if not count.present:
                return EMPTY_SLOT
            if item.get("materialized") is False:
                continue
            matched.append(count.value)
        elif not producer or not count.present:
            all_resolved = False
    if matched:
        return Slot.of(sum(max(0.0, count) for count in matched))
    if all_resolved:
        return Slot.of(0.0)
    return EMPTY_SLOT


def _shared_external_input_reuse(
    nodes: Mapping[str, WireMap],
    members: Sequence[str],
    member_set: set[str],
    eliminated_reads_by_member: Mapping[str, float],
    work_by_id: Mapping[str, SemanticMemberWork],
) -> float:
    """Eliminate duplicate HBM reads of the same external operand across fused members."""
    member_aliases: set[str] = set()
    for mid in member_set:
        member_aliases.update(_producer_aliases(mid, nodes[mid]))
    seen_external: set[tuple[str, str]] = set()
    saved = 0.0
    for consumer in members:
        records = _node_input_records(nodes[consumer])
        if not records:
            continue
        consumer_mte2 = work_by_id[consumer].mte2_bytes
        remaining = max(0.0, consumer_mte2 - float(eliminated_reads_by_member.get(consumer, 0.0)))
        if remaining <= 0.0:
            continue
        consumer_keys: set[tuple[str, str]] = set()
        for item in records:
            if not isinstance(item, Mapping) or item.get("materialized") is False:
                continue
            prod = wire_text(wire_field(item, "producer"))
            if not prod or prod in member_aliases:
                continue
            nbytes = item.get("bytes")
            if not isinstance(nbytes, (int, float)) or isinstance(nbytes, bool) or nbytes <= 0:
                continue
            out_name = _first_text(wire_field(item, "output"), wire_field(item, "name"))
            key = (prod, out_name)
            if key in consumer_keys:
                continue
            consumer_keys.add(key)
            if key in seen_external:
                credit = min(remaining, float(nbytes))
                saved += credit
                remaining -= credit
            else:
                seen_external.add(key)
    return saved


def semantic_subgraph_ledger(
    report: WireMap, member_ids: Iterable[str], *, external_outputs: Slot[tuple[str, ...]] = EMPTY_SLOT,
) -> Slot[SemanticLedger]:
    """Closed-form semantic Cube/Vector work and minimal boundary HBM bytes.

    The pre-lowering semantic members are the immutable program: a selected
    native fusion replaces their physical boundary, never their algebraic work.
    Internal producer writes and consumer reads disappear from the boundary
    ledger, capped by the consumers' declared MTE2 capacity. An incomplete
    member ledger leaves the result slot empty.
    """
    nodes = _report_nodes(report, "nodes")
    members = tuple(member_ids)
    if not members:
        return EMPTY_SLOT
    work_by_id: dict[str, SemanticMemberWork] = {}
    for member in members:
        node = nodes.get(member)
        if node is None or not is_wire_array(wire_field(node, "deps")):
            return EMPTY_SLOT
        declared_work = SemanticMemberWork.from_wire(wire_map(wire_field(node, "physical_work")))
        if not declared_work.present:
            return EMPTY_SLOT
        work_by_id[member] = declared_work.value

    declarations = {member: MathNodeDeclaration.from_wire(nodes[member]) for member in members}
    algebraic_cube_flops = sum(work_by_id[member].flops for member in members)
    by_dtype: dict[str, float] = defaultdict(float)
    for member in members:
        work = work_by_id[member]
        if work.matrix_flops:
            for dtype, value in work.matrix_flops.items():
                by_dtype[dtype] += value
        elif work.flops > 0 and declarations[member].dtype:
            by_dtype[declarations[member].dtype] += work.flops

    member_set = set(members)
    internal_consumers = {
        member: [consumer for consumer in members
                 if member in _wire_ids(nodes[consumer]["deps"])]
        for member in members
    }
    if external_outputs.present:
        ext_out = set(external_outputs.value)
    else:
        ext_out = {
            member for member in members
            if any(member in _wire_ids(wire_field(node, "deps"))
                   for node_id, node in nodes.items() if node_id not in member_set)
            or not internal_consumers[member]
        }

    persistent_writers = {
        member for member in members
        if (declarations[member].family in _PERSISTENT_STATE_WRITE_FAMILIES
            or declarations[member].persistent_cache)
    }

    unfused_hbm = sum(
        work_by_id[member].hbm_bytes for member in members)
    write_eliminable = {
        member for member in members
        if member not in ext_out
        and member not in persistent_writers
        and internal_consumers[member]
    }
    read_eliminable = {
        member for member in members
        if internal_consumers[member]
    }
    eliminated_writes = sum(
        work_by_id[member].mte3_bytes
        for member in write_eliminable
    )
    eliminated_reads_by_member: dict[str, float] = {}
    for consumer in members:
        producers = [dep for dep in _wire_ids(nodes[consumer]["deps"])
                     if dep in read_eliminable]
        if not producers:
            eliminated_reads_by_member[consumer] = 0.0
            continue
        consumer_mte2 = work_by_id[consumer].mte2_bytes
        edge_bound = 0.0
        for producer in producers:
            typed_edge = _typed_edge_bytes(nodes[consumer], producer, nodes[producer])
            producer_mte3 = work_by_id[producer].mte3_bytes
            if typed_edge.present:
                edge_bound += min(typed_edge.value, producer_mte3, consumer_mte2)
            else:
                edge_bound += min(producer_mte3, consumer_mte2)
        eliminated_reads_by_member[consumer] = min(consumer_mte2, edge_bound)
    shared_ext_reads = _shared_external_input_reuse(
        nodes, members, member_set, eliminated_reads_by_member, work_by_id,
    )
    eliminated_reads = sum(eliminated_reads_by_member.values()) + shared_ext_reads
    eliminated_internal = eliminated_writes + eliminated_reads

    boundary_hbm = max(0.0, unfused_hbm - eliminated_internal)
    return Slot.of(SemanticLedger(
        algebraic_cube_flops=algebraic_cube_flops,
        algebraic_cube_flops_by_dtype=dict(sorted(by_dtype.items())),
        algebraic_vector_ops=sum(work_by_id[member].vector_ops for member in members),
        boundary_hbm=boundary_hbm,
        boundary_breakdown_bytes={
            "unfused_member_hbm_bytes": unfused_hbm,
            "eliminated_internal_roundtrip_bytes": unfused_hbm - boundary_hbm,
            "minimal_boundary_hbm_bytes": boundary_hbm,
        },
    ))


def _parameterization(report: WireMap, group: WireMap) -> WireFields:
    """Project declared parameterization and preserve nulls for unknown values."""
    model = wire_map(wire_field(report, "model"))
    execution = wire_map(wire_field(report, "execution"))
    quant = wire_map(wire_field(model, "quant"))
    software = wire_map(wire_field(execution, "software"))
    parallel = wire_field(software, "parallel")
    selected = wire_map(wire_field(group, "resource_boundary"))
    def precision(primary: str, alternate: str) -> WireValue:
        declared = wire_field(quant, primary)
        return declared if wire_truth(declared) else wire_field(model, alternate)

    return {
        "kv_cache_format": precision("kv_dtype", "kv_dtype"),
        "weight_act_dtype": {
            "weight": precision("weight_format", "weight_dtype"),
            "activation": precision("activation_format", "activation_dtype"),
        },
        "parallel_strategy": dict(parallel) if isinstance(parallel, Mapping) else NULL,
        "fusion_boundary": wire_text(wire_field(selected, "kind")) or "semantic_declared_graph",
    }


def _comm_by_domain(report: WireMap, member_ids: Iterable[str]) -> Metric[Mapping[str, float]]:
    """Attribute declared physical link bytes by explicit parallel domain."""
    nodes = _report_nodes(report, "nodes")
    resources = _report_nodes(report, "resource_operators")
    selected = frozenset(member_ids)
    atoms: dict[tuple[str, str], WireMap] = {}
    for node_id in selected:
        boundary = wire_map(wire_field(nodes[node_id], "resource_boundary"))
        if boundary.get("kind") == "internal_to_selected_native_fusion":
            for resource_id in _wire_ids(boundary["operator_ids"]):
                atoms[("resource", resource_id)] = resources[resource_id]
        else:
            atoms[("node", node_id)] = nodes[node_id]
    totals: dict[str, float] = defaultdict(float)
    for atom in atoms.values():
        work = wire_map(wire_field(atom, "physical_work"))
        link = work.get("link_bytes")
        if not isinstance(link, (int, float)) or link <= 0:
            continue
        domain = MathNodeDeclaration.from_wire(atom).communication_domain
        totals[domain or COMM_UNATTRIBUTED] += float(link)
    return Metric.present(dict(sorted(totals.items()))) if totals else Metric.unobserved()


def _summary(report: WireMap, group: WireMap) -> SubgraphMathSummary:
    members = _wire_ids(group["node_ids"])
    totals, reasons = effective_physical_work(report, members)
    realized: ScalarMetric = Metric.present(totals.value.hbm_bytes) if totals.present else Metric.unobserved()
    raw_outputs = wire_field(group, "external_outputs")
    external = Slot.of(_wire_ids(raw_outputs)) if is_wire_array(raw_outputs) else EMPTY_SLOT
    ledger = semantic_subgraph_ledger(report, members, external_outputs=external)
    cube: ScalarMetric = Metric.unobserved()
    by_dtype: Metric[Mapping[str, float]] = Metric.unobserved()
    vector: ScalarMetric = Metric.unobserved()
    boundary: ScalarMetric = Metric.unobserved()
    breakdown: Metric[Mapping[str, float]] = Metric.unobserved()
    overhead: ScalarMetric = Metric.unobserved()
    efficiency: ScalarMetric = Metric.unobserved()
    if ledger.present:
        cube = Metric.present(ledger.value.algebraic_cube_flops)
        by_dtype = Metric.present(ledger.value.algebraic_cube_flops_by_dtype)
        vector = Metric.present(ledger.value.algebraic_vector_ops)
        boundary = Metric.present(ledger.value.boundary_hbm)
        breakdown = Metric.present(ledger.value.boundary_breakdown_bytes)
    else:
        reasons += (ALGEBRAIC_WORK_UNAVAILABLE, BOUNDARY_LEDGER_UNAVAILABLE)
    if realized.status == "present" and boundary.status == "present":
        if realized.value + 1e-9 < boundary.value:
            reasons += (REALIZED_BELOW_BOUNDARY,)
            overhead = Metric.present(realized.value - boundary.value)
        else:
            overhead = Metric.present(max(0.0, realized.value - boundary.value))
            efficiency = (Metric.present(boundary.value / realized.value)
                          if realized.value > 0 else Metric.not_applicable())
    return SubgraphMathSummary(
        subgraph_id=wire_text(wire_field(group, "subgraph_id")),
        subgraph_kind=_first_text(wire_field(group, "role"), wire_field(group, "family"), "unknown"),
        semantic_family=semantic_family_of_group(group),
        phase=_first_text(wire_field(group, "phase"), wire_field(wire_map(wire_field(report, "execution")), "phase")),
        layer_multiplicity=1,
        parameterization=_parameterization(report, group),
        algebraic_cube_flops=cube,
        algebraic_cube_flops_by_dtype=by_dtype,
        algebraic_vector_ops=vector,
        minimal_boundary_hbm_bytes=boundary,
        realized_hbm_bytes=realized,
        unavailable_reasons=reasons,
        parallel_comm_bytes=Metric.present(totals.value.link_bytes) if totals.present else Metric.unobserved(),
        parallel_comm_by_domain=_comm_by_domain(report, members),
        boundary_breakdown_bytes=breakdown,
        fusion_hbm_overhead_bytes=overhead,
        fusion_byte_efficiency=efficiency,
    )


def compute_subgraph_math_summaries(report: WireMap) -> list[SubgraphMathSummary]:
    """Compute one summary per exported subgraph from the already-exported graph."""
    return [_summary(report, group) for group in _wire_nodes(wire_field(report, "subgraphs"))]


def _family_scopes(
    groups: Sequence[WireMap], allowed_members: Mapping[str, set[str]],
) -> dict[str, dict[tuple[WireValue, WireValue, WireValue], set[str]]]:
    scopes: dict[str, dict[tuple[WireValue, WireValue, WireValue], set[str]]] = defaultdict(lambda: defaultdict(set))
    for group in groups:
        match = semantic_family_of_group(group)
        if not match.present:
            continue
        family = match.value
        key = (wire_field(group, "replica"), wire_field(group, "stage"), wire_field(group, "phase"))
        members = _wire_ids(group["node_ids"])
        allowed = allowed_members.get(family, set())
        scopes[family][key].update(nid for nid in members if nid in allowed)
    return scopes


def build_subgraph_math_rollup(report: WireMap) -> WireFields:
    """Disjoint per-family union totals; never a whole-model total."""
    groups = _wire_nodes(wire_field(report, "subgraphs"))
    nodes_by_id = {wire_text(node["node_id"]): node
                   for node in _wire_nodes(wire_field(report, "nodes"))}
    families = exclusive_family_members(
        groups, semantic_family_of_group, nodes_by_id=nodes_by_id
    )
    scopes = _family_scopes(groups, families)
    rollup: WireFields = {}
    for family in sorted(families):
        realized = 0.0
        link = 0.0
        cube = 0.0
        vector = 0.0
        boundary = 0.0
        complete = True
        reasons: list[str] = []
        for key in sorted(scopes[family], key=str):
            ids = scopes[family][key]
            ordered_ids = tuple(sorted(ids))
            totals, why = effective_physical_work(report, ordered_ids)
            ledger = semantic_subgraph_ledger(report, ordered_ids)
            if not totals.present:
                complete = False
                reasons.extend(why)
                break
            if not ledger.present:
                complete = False
                reasons.extend((ALGEBRAIC_WORK_UNAVAILABLE, BOUNDARY_LEDGER_UNAVAILABLE))
                break
            realized += totals.value.hbm_bytes
            link += totals.value.link_bytes
            cube += ledger.value.algebraic_cube_flops
            vector += ledger.value.algebraic_vector_ops
            boundary += ledger.value.boundary_hbm
        occurrences = sum(1 for group in groups
                          if semantic_family_of_group(group).value_or("") == family)
        rollup[family] = {
            "subgraph_occurrences": occurrences,
            "member_node_count": len(families[family]),
            "realized_hbm_bytes": realized if complete else NULL,
            "parallel_comm_bytes": link if complete else NULL,
            "algebraic_cube_flops": cube if complete else NULL,
            "algebraic_vector_ops": vector if complete else NULL,
            "minimal_boundary_hbm_bytes": boundary if complete else NULL,
            "unavailable_reasons": list(dict.fromkeys(reasons, False)),
        }
    uncovered = sorted({
        node_id for group in groups if not semantic_family_of_group(group).present
        for node_id in _wire_ids(group["node_ids"])
    })
    return {
        "schema": "mindie-subgraph-math-by-family/1",
        "scope": ROLLUP_SCOPE,
        "totals_additive": False,
        "note": ("Inclusive parent and child summaries coexist; per-family unions are "
                 "disjoint and are not whole-model totals."),
        "semantic_families": list(SEMANTIC_FAMILIES),
        "families": rollup,
        "uncovered_node_ids": uncovered,
    }


def attach_subgraph_math(payload: WireFields) -> WireFields:
    """Attach summaries and the family roll-up before the content digest exists."""
    groups = _wire_nodes(wire_field(payload, "subgraphs"))
    summaries = compute_subgraph_math_summaries(payload)
    for group, summary in zip(groups, summaries, strict=True):
        if not is_wire_dict(group):
            raise ValueError("mutable_subgraph_record_required")
        group["math_summary"] = summary.to_dict()
    payload["subgraph_math_by_family"] = build_subgraph_math_rollup(payload)
    return payload


def _dtype_peak(peaks_by_dtype: WireMap, dtype: str) -> Slot[float]:
    """Exact declared peak first, then the canonical dtype-family peak."""
    exact = wire_field(peaks_by_dtype, dtype)
    if exact is not NULL:
        return wire_number(exact)
    family = CANONICAL_DTYPE_FAMILIES.get(dtype)
    return wire_number(wire_field(peaks_by_dtype, family)) if family else EMPTY_SLOT


def evaluate_subgraph_efficiency(
    summary: SubgraphMathSummary, *, duration_s: float, hardware_peaks: WireMap,
    observed_hbm_bytes: Slot[float] = EMPTY_SLOT, invocations: int = 1,
) -> SubgraphEfficiencyReport:
    """Shared MFU/MBU evaluation; observed bytes are already the cohort total."""
    if not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("duration_s_must_be_positive_finite")
    if type(invocations) is not int or invocations <= 0:
        raise ValueError("complete_invocation_count_required")

    def total(value: ScalarMetric) -> Slot[float]:
        return Slot.of(value.value * invocations) if value.status == "present" else EMPTY_SLOT

    def ratio(work: Slot[float], peak: Slot[float]) -> float | JsonNull:
        if not work.present:
            return NULL
        if not math.isfinite(work.value) or work.value < 0:
            raise ValueError("invalid_work")
        if not peak.present or not math.isfinite(peak.value) or peak.value <= 0:
            return NULL
        return work.value / (duration_s * peak.value)

    cube: float | JsonNull = NULL
    by_dtype = summary.algebraic_cube_flops_by_dtype
    if by_dtype.status == "present":
        peaks_by_dtype = wire_map(wire_field(hardware_peaks, "compute_peaks"))
        cube_flops = summary.algebraic_cube_flops
        if not by_dtype.value:
            if cube_flops.status == "present" and cube_flops.value == 0.0:
                # A pure Vector subgraph issues zero Cube work.
                cube = 0.0
        else:
            by_dtype_sum = sum(by_dtype.value.values())
            if by_dtype_sum > 0.0 and (
                cube_flops.status != "present"
                or math.isclose(by_dtype_sum, cube_flops.value, rel_tol=1e-6, abs_tol=1e-9)
            ):
                terms = [
                    ratio(Slot.of(work * invocations), _dtype_peak(peaks_by_dtype, dtype))
                    for dtype, work in by_dtype.value.items()
                ]
                present_terms = [term for term in terms if term is not NULL]
                if present_terms and len(present_terms) == len(terms):
                    cube = sum(present_terms)

    boundary = total(summary.minimal_boundary_hbm_bytes)
    realized = observed_hbm_bytes if observed_hbm_bytes.present else total(summary.realized_hbm_bytes)
    headroom = realized.value - boundary.value if boundary.present and realized.present else NULL
    hbm_peak = wire_number(wire_field(hardware_peaks, "hbm_peak_bytes_per_s"))
    return {
        "algebraic_cube_mfu": cube,
        "algebraic_vector_mfu": ratio(
            total(summary.algebraic_vector_ops),
            wire_number(wire_field(hardware_peaks, "vector_peak_ops_per_s")),
        ),
        "minimal_boundary_mbu": ratio(boundary, hbm_peak),
        "realized_mbu": ratio(realized, hbm_peak),
        "fusion_headroom_bytes": headroom,
        "byte_accounting_consistent": NULL if headroom is NULL else headroom >= 0,
    }


__all__ = [
    "ALGEBRAIC_WORK_UNAVAILABLE", "BOUNDARY_LEDGER_UNAVAILABLE",
    "REALIZED_BELOW_BOUNDARY", "ROLLUP_SCOPE",
    "SEMANTIC_FAMILIES", "SubgraphEfficiencyReport", "SubgraphMathSummary",
    "attach_subgraph_math", "boundary_bytes", "build_subgraph_math_rollup",
    "compute_subgraph_math_summaries", "effective_physical_work",
    "evaluate_subgraph_efficiency", "exclusive_family_members",
    "semantic_family_of_group", "semantic_subgraph_ledger",
]
