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

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, StrEnum
from typing import TypeVar

_CanonicalValue = TypeVar("_CanonicalValue")


class _SpineEnum(StrEnum):
    # Keep the qualified string representation of the original string enums.
    __str__ = Enum.__str__


class DType(_SpineEnum):
    BF16 = "bf16"
    FP16 = "fp16"
    FP32 = "fp32"
    INT8 = "int8"
    INT4 = "int4"
    UINT64 = "uint64"
    INT32 = "int32"
    INT64 = "int64"
    BOOL = "bool"
    FP8_E4M3 = "fp8_e4m3"
    FP8_E5M2 = "fp8_e5m2"
    HIFP8 = "hifp8"
    MXFP8 = "mxfp8"
    MXFP4 = "mxfp4"
    FP4_E2M1 = "fp4_e2m1"
    UINT8 = "uint8"
    E8M0 = "e8m0"


class Phase(_SpineEnum):
    PREFILL = "prefill"
    DECODE = "decode"


class Mode(_SpineEnum):
    COLOCATED = "colocated"
    PD = "pd_disaggregated"
    PREFILL = "pd_prefill"
    DECODE = "pd_decode"


class Presence(_SpineEnum):
    PRESENT = "present"
    ABSENT = "absent"
    UNDEFINED = "undefined"
    MISSING = "missing"
    INVALID = "invalid"


class Boundary(_SpineEnum):
    KERNEL = "device_kernel"
    COMPOSITE = "composite"
    SUBGRAPH = "subgraph"


class Split(_SpineEnum):
    TRAIN = "train"
    HOLDOUT = "heldout"


def require(condition: bool, code: str) -> None:
    if not condition:
        raise ValueError(code)


@dataclass(frozen=True, slots=True, kw_only=True)
class ComputeRateEntry:
    dtype: DType
    rate: int | float

    def __post_init__(self) -> None:
        require(self.rate > 0, "nonpositive_rate")


@dataclass(frozen=True, slots=True, kw_only=True)
class PrecisionSpec:
    weight_dtype: DType | None
    activation_dtype: DType
    compute_dtype: DType
    kv_dtype: DType | None
    output_dtype: DType
    accumulate_dtype: DType
    act_scale_dtype: DType | None
    weight_scale_dtype: DType | None
    draft_dtype: DType | None
    weight_offset_dtype: DType | None
    act_group_size: int | None
    weight_group_size: int | None
    quant_recipe: str
    precision_policy_id: str

    def canonical_fields(self, encode: Callable[[object], _CanonicalValue]) -> dict[str, _CanonicalValue]:
        return {
            "accumulate_dtype": encode(self.accumulate_dtype),
            "act_group_size": encode(self.act_group_size),
            "act_scale_dtype": encode(self.act_scale_dtype),
            "activation_dtype": encode(self.activation_dtype),
            "compute_dtype": encode(self.compute_dtype),
            "draft_dtype": encode(self.draft_dtype),
            "kv_dtype": encode(self.kv_dtype),
            "output_dtype": encode(self.output_dtype),
            "precision_policy_id": encode(self.precision_policy_id),
            "quant_recipe": encode(self.quant_recipe),
            "weight_dtype": encode(self.weight_dtype),
            "weight_group_size": encode(self.weight_group_size),
            "weight_offset_dtype": encode(self.weight_offset_dtype),
            "weight_scale_dtype": encode(self.weight_scale_dtype),
        }


class LinearShardingRole(StrEnum):
    ATTENTION_INPUT = "attention_input"
    ATTENTION_OUTPUT = "attention_output"
    DENSE_MLP = "dense_mlp"
    SHARED_EXPERT = "shared_expert"
    LINEAR_ATTENTION = "linear_attention"
    LOGITS = "logits"


@dataclass(frozen=True, slots=True)
class LinearShardingPlan:
    """Node-local projection widths, keyed by semantic role within the rank mesh."""

    placements: tuple[tuple[LinearShardingRole, int], ...] = ()

    def __post_init__(self) -> None:
        widths: dict[LinearShardingRole, int] = {}
        for name, width in self.placements:
            try:
                role = LinearShardingRole(name)
            except ValueError as exc:
                raise ValueError(f"linear_sharding_role:{name}") from exc
            require(role not in widths, f"linear_sharding_duplicate_role:{role}")
            require(type(width) is int and width > 0, f"linear_sharding_width:{role}:{width}")
            widths[role] = width
        placements = tuple(sorted((role, width) for role, width in widths.items() if width > 1))
        object.__setattr__(self, "placements", placements)

    def width(self, role: str) -> int:
        return next((width for name, width in self.placements if name == role), 1)

    def widths(self, *, include_logits: bool = True) -> tuple[int, ...]:
        return tuple(sorted({width for role, width in self.placements if include_logits or role != "logits"}))

    def with_width(self, role: str, width: int) -> LinearShardingPlan:
        widths = dict(self.placements)
        widths[LinearShardingRole(role)] = width
        return LinearShardingPlan(tuple(widths.items()))

    def to_dict(self) -> dict[str, int]:
        return {role.value: width for role, width in self.placements}

    def canonical_fields(self, encode: Callable[[object], _CanonicalValue]) -> dict[str, _CanonicalValue]:
        return {
            "placements": encode(self.placements),
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class ParallelSpec:
    pp: int
    pcp: int
    dp: int
    tp: int
    dcp: int
    ep: int
    world_size: int
    expert_tp: int
    expert_dp: int
    linear_sharding: LinearShardingPlan = LinearShardingPlan()
    redundant_experts_per_rank: int
    sequence_parallel: bool

    def __post_init__(self) -> None:
        require(min(self.pp, self.pcp, self.dp, self.tp, self.dcp, self.ep) > 0, "axis_nonpositive")
        stage = self.pcp * self.dp * self.tp
        require(self.world_size == self.pp * stage, "world_size")
        require(self.tp % self.dcp == 0, "dcp_must_divide_tp")
        require(stage % self.ep == 0, "ep_must_divide_stage")
        require(
            min(self.expert_tp, self.expert_dp) > 0
            and self.redundant_experts_per_rank >= 0,
            "parallel_overlay",
        )

    def canonical_fields(self, encode: Callable[[object], _CanonicalValue]) -> dict[str, _CanonicalValue]:
        return {
            "dcp": encode(self.dcp),
            "dp": encode(self.dp),
            "ep": encode(self.ep),
            "expert_dp": encode(self.expert_dp),
            "expert_tp": encode(self.expert_tp),
            "linear_sharding": encode(self.linear_sharding),
            "pcp": encode(self.pcp),
            "pp": encode(self.pp),
            "redundant_experts_per_rank": encode(self.redundant_experts_per_rank),
            "sequence_parallel": encode(self.sequence_parallel),
            "tp": encode(self.tp),
            "world_size": encode(self.world_size),
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class RankCoord:
    rank: int
    node: str
    package: str
    die: int
    phy_id: int
    pp: int
    pcp: int
    dp: int
    tp: int
    dcp: int
    ep: int


@dataclass(frozen=True, slots=True, kw_only=True)
class RankPlacement:
    parallel: ParallelSpec
    ranks: tuple[RankCoord, ...]

    def __post_init__(self) -> None:
        p = self.parallel
        require(tuple(x.rank for x in self.ranks) == tuple(range(p.world_size)), "rank_order")
        coordinates = {(x.pp, x.pcp, x.dp, x.tp) for x in self.ranks}
        require(len(coordinates) == p.world_size, "rank_coordinate_collision")
        require(
            all(
                0 <= x.pp < p.pp
                and 0 <= x.pcp < p.pcp
                and 0 <= x.dp < p.dp
                and 0 <= x.tp < p.tp
                and 0 <= x.dcp < p.dcp
                and 0 <= x.ep < p.ep
                for x in self.ranks
            ),
            "rank_coordinate_out_of_range",
        )
        require(
            len({(x.node, x.package, x.die) for x in self.ranks}) == p.world_size,
            "physical_die_collision",
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class Pool:
    phase: Phase
    replicas: tuple[RankPlacement, ...]

    def __post_init__(self) -> None:
        require(bool(self.replicas), "empty_pool")


@dataclass(frozen=True, slots=True, kw_only=True)
class Transfer:
    transport: str
    schedule: str
    readiness: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Deployment:
    mode: Mode
    pools: bool
    colocated: RankPlacement | None
    prefill: Pool | None
    decode: Pool | None
    transfer: Transfer | None
    ttft_slo_ns: int | None
    tpot_slo_ns: int | None

    def __post_init__(self) -> None:
        present = tuple(
            x is not None for x in (self.colocated, self.prefill, self.decode, self.transfer)
        )
        expected = {
            Mode.COLOCATED: (True, False, False, False),
            Mode.PD: (False, True, True, True),
            Mode.PREFILL: (False, True, False, False),
            Mode.DECODE: (False, False, True, False),
        }
        require(present == expected[self.mode], "deployment_roles")
        require(self.pools == (self.mode is Mode.PD), "deployment_pool_policy")
        if self.prefill is not None:
            require(self.prefill.phase is Phase.PREFILL, "prefill_role")
        if self.decode is not None:
            require(self.decode.phase is Phase.DECODE, "decode_role")
        if self.mode is Mode.PREFILL:
            require(self.tpot_slo_ns is None, "off_role_tpot")
        if self.mode is Mode.DECODE:
            require(self.ttft_slo_ns is None, "off_role_ttft")
        require(
            all(s is None or s > 0 for s in (self.ttft_slo_ns, self.tpot_slo_ns)), "slo_nonpositive"
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class TensorDesc:
    logical_shape: tuple[int, ...]
    storage_shape: tuple[int, ...]
    strides: tuple[int, ...]
    offset_elements: int
    dtype: DType
    format_code: int
    storage_bytes: int
    storage_id: str

    def __post_init__(self) -> None:
        require(len(self.logical_shape) == len(self.strides), "logical_stride_rank")
        components = (
            *self.logical_shape,
            *self.storage_shape,
            *self.strides,
            self.offset_elements,
            self.storage_bytes,
        )
        require(all(x >= 0 for x in components), "negative_tensor_descriptor")


@dataclass(frozen=True, slots=True, kw_only=True)
class TensorSlot:
    abi_index: int
    name: str
    role: str
    presence: Presence
    tensors: tuple[TensorDesc, ...] | None
    is_list: bool

    def __post_init__(self) -> None:
        require(self.abi_index >= 0, "abi_index")
        require((self.tensors is not None) == (self.presence is Presence.PRESENT), "slot_presence")
        if self.tensors is not None and not self.is_list:
            require(len(self.tensors) == 1, "single_tensor_slot")


@dataclass(frozen=True, slots=True, kw_only=True)
class AbiAttribute:
    abi_index: int
    name: str
    value: int | float | bool | str | tuple[int, ...] | None


@dataclass(frozen=True, slots=True, kw_only=True)
class KernelBinding:
    provider: str
    build: str
    symbol: str
    boundary: Boundary
    launches: tuple[str, ...]
    source_sha256: str

    def __post_init__(self) -> None:
        if self.boundary is Boundary.KERNEL:
            require(self.launches == (self.symbol,), "device_kernel_one_launch")


@dataclass(frozen=True, slots=True, kw_only=True)
class Group:
    id: str
    members: tuple[int, ...]
    ordered_ranks: tuple[int, ...]
    backend: str

    def __post_init__(self) -> None:
        require(
            bool(self.members)
            and self.members == tuple(sorted(set(self.ordered_ranks)))
            and len(self.members) == len(self.ordered_ranks)
            and self.members[0] >= 0,
            "group_membership",
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class PeerBytes:
    src: int
    dst: int
    payload_bytes: int


@dataclass(frozen=True, slots=True, kw_only=True)
class GroupIntent:
    selection: str
    name: str | None
    ordered_ranks: tuple[int, ...]
    template_axis: str | None

    def __post_init__(self) -> None:
        require(self.selection in ("explicit", "template", "legacy_unnamed"), "group_selection")
        require(len(set(self.ordered_ranks)) == len(self.ordered_ranks), "group_rank_order")


@dataclass(frozen=True, slots=True, kw_only=True)
class CommPayload:
    group_intent: GroupIntent
    kind: str
    convention: str
    logical_link_payload_bytes: int
    send_splits: tuple[PeerBytes, ...]
    recv_splits: tuple[PeerBytes, ...]
    logical_input_bytes: int | None
    logical_output_bytes: int | None


@dataclass(frozen=True, slots=True, kw_only=True)
class NativeGeometry:
    family: str
    padding_contract: str
    dimensions: tuple[tuple[str, int], ...]
    index_vectors: tuple[tuple[str, tuple[int, ...]], ...]
    source_variant: str


@dataclass(frozen=True, slots=True, kw_only=True)
class RaggedGeometry:
    q_lens: tuple[int, ...]
    kv_lens: tuple[int, ...]
    start_positions: tuple[int, ...]
    pooled_rows: int | None
    reserve_block_zero: bool

    def __post_init__(self) -> None:
        require(
            len(self.q_lens) == len(self.kv_lens) == len(self.start_positions), "ragged_lengths"
        )
        require(
            all(
                q >= 0 and s >= 0 and kv >= q + s
                for q, kv, s in zip(self.q_lens, self.kv_lens, self.start_positions, strict=True)
            ),
            "ragged_geometry",
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class SubgraphOpNode:
    op_id: str
    precision: PrecisionSpec
    tensor_slots: tuple[TensorSlot, ...]
    attributes: tuple[AbiAttribute, ...]
    boundary: Boundary
    binding: KernelBinding | None
    capability_gap: str | None
    target_formula_id: str | None
    geometry: NativeGeometry
    ragged: RaggedGeometry | None
    comm: CommPayload | None
    declared_resident_hbm_bytes: int

    def __post_init__(self) -> None:
        require(
            sum(x is not None for x in (self.binding, self.capability_gap, self.target_formula_id))
            == 1,
            "binding_track",
        )
        slots = tuple(x.abi_index for x in self.tensor_slots)
        attrs = tuple(x.abi_index for x in self.attributes)
        require(
            tuple(sorted(slots)) == slots
            and tuple(sorted(attrs)) == attrs
            and len(set(slots + attrs)) == len(slots + attrs),
            "abi_order",
        )
        require(self.declared_resident_hbm_bytes >= 0, "resident_bytes")
        if self.binding is not None:
            require(self.binding.boundary is self.boundary, "binding_boundary")


@dataclass(frozen=True, slots=True, kw_only=True)
class SubgraphEdge:
    producer: str
    consumer: str
    kind: str
    port: str


@dataclass(frozen=True, slots=True, kw_only=True)
class SubgraphSpec:
    nodes: tuple[SubgraphOpNode, ...]
    edges: tuple[SubgraphEdge, ...]
    timed_op_ids: tuple[str, ...]
    boundary: Boundary

    def __post_init__(self) -> None:
        ids = {op.op_id: i for i, op in enumerate(self.nodes)}
        require(
            len(ids) == len(self.nodes)
            and bool(self.timed_op_ids)
            and len(set(self.timed_op_ids)) == len(self.timed_op_ids)
            and all(x in ids for x in self.timed_op_ids),
            "graph_occurrences",
        )
        require(
            all(
                e.producer in ids and e.consumer in ids and ids[e.producer] < ids[e.consumer]
                for e in self.edges
            ),
            "graph_edge_order",
        )
        if self.boundary is Boundary.KERNEL:
            require(
                len(self.nodes) == 1 and self.nodes[0].boundary is Boundary.KERNEL, "kernel_cut"
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class AcquisitionInput:
    seed: int
    input_id: str
    input_sha256: str
    role: str


@dataclass(frozen=True, slots=True, kw_only=True)
class BenchCaseSpec:
    case_id: str
    acquisition_uid: str
    acquisition: AcquisitionInput
    subgraph: SubgraphSpec
    phase: Phase
    split: Split
    capture_mode: str
    residency: str
    placement: RankPlacement
    declared_resident_hbm_bytes: int
    work_flops: int | float
    work_hbm_bytes: int
    work_link_payload_bytes: int

    def __post_init__(self) -> None:
        require(
            min(self.work_flops, self.work_hbm_bytes, self.work_link_payload_bytes) >= 0,
            "declared_work",
        )
        require(
            self.declared_resident_hbm_bytes
            >= max(o.declared_resident_hbm_bytes for o in self.subgraph.nodes),
            "case_residency",
        )
        require(
            all(o.binding is not None for o in self.subgraph.nodes),
            "acquisition_requires_source_bound_ops",
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class SealedBenchCase:
    body: BenchCaseSpec
    sha256: str


@dataclass(frozen=True, slots=True, kw_only=True)
class TimingProtocolSpec:
    protocol_version: str
    timing_modes: tuple[str, ...]
    warmups: int
    trials: int
    repeats_per_trial: int
    burst_repeats_per_arm: int
    require_single_repeat_mode: bool
    l2_ring_multiple: int
    l2_evict_multiple: int
    blocker_target_ns: int
    vram_budget_bytes: int | None

    def __post_init__(self) -> None:
        require(
            self.warmups >= 0
            and min(self.trials, self.repeats_per_trial, self.burst_repeats_per_arm) > 0,
            "protocol_sampling",
        )
        require(self.l2_ring_multiple >= 3 and self.l2_evict_multiple >= 0, "cold_ring")
        require(
            self.blocker_target_ns >= 0
            and (self.vram_budget_bytes is None or self.vram_budget_bytes >= 0),
            "protocol_budget",
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class BenchPlanSpec:
    plan_id: str
    cases: tuple[SealedBenchCase, ...]
    timing: TimingProtocolSpec


@dataclass(frozen=True, slots=True, kw_only=True)
class NodeGroupBinding:
    op_id: str
    group_id: str
    semantic_rank_order: tuple[int, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class TimedLeaf:
    id: str
    member_ranks: tuple[int, ...]
    group_id: str | None
    timed_op_ids: tuple[str, ...]
    rendezvous: str


@dataclass(frozen=True, slots=True, kw_only=True)
class ExecutionPlan:
    case_sha256: str
    world_ranks: tuple[int, ...]
    create_order: tuple[Group, ...]
    case_ranks: tuple[int, ...]
    node_groups: tuple[NodeGroupBinding, ...]
    timed_leaves: tuple[TimedLeaf, ...]
    timing: TimingProtocolSpec

    def __post_init__(self) -> None:
        world, case = set(self.world_ranks), set(self.case_ranks)
        group_ids = {g.id: g for g in self.create_order}
        ranked = tuple(r for leaf in self.timed_leaves for r in leaf.member_ranks)
        require(
            len(group_ids) == len(self.create_order)
            and case <= world
            and all(set(g.members) <= world for g in self.create_order),
            "global_groups",
        )
        require(
            len(set(ranked)) == len(ranked) and set(ranked) <= case and bool(ranked),
            "timed_partition",
        )
        require(
            all(
                n.group_id in group_ids
                and set(n.semantic_rank_order) == set(group_ids[n.group_id].members)
                for n in self.node_groups
            ),
            "node_group_lookup",
        )
        require(
            all(
                leaf.group_id is None
                or (
                    leaf.group_id in group_ids
                    and group_ids[leaf.group_id].members == leaf.member_ranks
                )
                for leaf in self.timed_leaves
            ),
            "leaf_group_lookup",
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class DispatchProof:
    trace_id: str
    loaded_binary_sha256: str
    provider_build: str
    symbols_in_order: tuple[str, ...]
    numerics_passed: bool
    preallocated_outputs: bool
    allocations_inside_boundary: int


@dataclass(frozen=True, slots=True, kw_only=True)
class RealizedBinding:
    op_id: str
    slots: tuple[TensorSlot, ...]
    attributes: tuple[AbiAttribute, ...]
    ragged: RaggedGeometry | None
    proof: DispatchProof
    group: Group | None
    comm: CommPayload | None


@dataclass(frozen=True, slots=True, kw_only=True)
class MeasurementProvenance:
    environment_sha256: str
    wheel_sha256: str
    installed_sdk_sha256: str
    source_build_sha256: str
    lease_receipt_id: str
    physical_rank_ids: tuple[int, ...]
    clock_band: str
    free_hbm_bytes_before: int | None
    capture_mode: str
    cold_verified: bool
    telemetry_receipt_id: str | None


@dataclass(frozen=True, slots=True, kw_only=True)
class OpMeasurement:
    case_sha256: str
    execution_sha256: str
    env_sha256: str
    leaf: TimedLeaf
    realized: tuple[RealizedBinding, ...]
    samples_ns: tuple[int, ...]
    p50_ns: int
    p90_ns: int
    cache_partition: str
    source: str
    timing_protocol_sha256: str
    provenance: MeasurementProvenance
    payload_bytes: int
    observed_hbm_bytes: int | None
    legacy_work_bytes: int | None

    def __post_init__(self) -> None:
        require(
            self.source == "silicon" and bool(self.samples_ns) and min(self.samples_ns) > 0,
            "measured_sample_source",
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class Interval:
    begin_ns: int
    end_ns: int

    def __post_init__(self) -> None:
        require(0 <= self.begin_ns < self.end_ns, "interval_order")


@dataclass(frozen=True, slots=True, kw_only=True)
class FractionMetric:
    numerator: int | float
    denominator: int | float | None
    unit: str
    value: float | None
    unavailable: str | None

    def __post_init__(self) -> None:
        require((self.value is None) == (self.unavailable is not None), "metric_availability")
        if self.value is not None:
            require(self.denominator is not None and self.denominator > 0, "metric_denominator")


@dataclass(frozen=True, slots=True, kw_only=True)
class LinkUtil:
    link_id: str
    src: str
    dst: str
    window: Interval
    wire_bytes: int
    utilization: FractionMetric


@dataclass(frozen=True, slots=True, kw_only=True)
class PhysicalBound:
    graph_sha256: str
    scope: str
    dispatch: str
    unavailable: str | None
    lower_ns: float | None
    feasible_ns: float | None
    gap_ns: float | None
    headroom: float | None
    residual_ns: float | None
    proof_id: str | None

    def __post_init__(self) -> None:
        if self.unavailable is not None:
            require(
                self.lower_ns is self.gap_ns is self.headroom is self.residual_ns is None,
                "nullable_bound",
            )
        else:
            require(self.lower_ns is not None and self.lower_ns >= 0, "bound_lower")


@dataclass(frozen=True, slots=True, kw_only=True)
class MemoryComponent:
    category: str
    bytes: int


@dataclass(frozen=True, slots=True, kw_only=True)
class MemoryPeak:
    phase: str
    die_id: str
    time_ns: int
    event_ordinal: int
    used_bytes: int
    usable_bytes: int
    headroom_bytes: int
    by_component: tuple[MemoryComponent, ...]
    ledger_id: str


@dataclass(frozen=True, slots=True, kw_only=True)
class ServiceMetrics:
    replay_window: Interval
    request_count: int
    useful_tokens: int
    allocated_device_ns: int
    quantile_policy: str
    ttft_ns: tuple[int, ...]
    tpot_ns: tuple[float, ...]
    itl_ns: tuple[int, ...]
    goodput_tokens_s: float | None
    throughput_per_device: float | None


@dataclass(frozen=True, slots=True, kw_only=True)
class OpEvalMetrics:
    occurrence_id: str
    eligible_owners: tuple[str, ...]
    supply_id: str
    evidence_kind: str
    window: Interval
    duration_ns: int
    exposed_ns: int
    hidden_ns: int
    useful_cube_ops: int
    issued_cube_ops: int
    useful_vector_ops: int
    issued_vector_ops: int
    hbm_read_bytes: int
    hbm_write_bytes: int
    cube_mfu: FractionMetric
    vector_util: FractionMetric
    read_mbu: FractionMetric
    write_mbu: FractionMetric
    total_mbu: FractionMetric
    two_row_mbu: FractionMetric
    directed_link_util: tuple[LinkUtil, ...]
    logical_link_payload_bytes: int
    cube_vector_overlap: tuple[Interval, ...]
    overlap_ratio: FractionMetric
    bound: PhysicalBound


@dataclass(frozen=True, slots=True, kw_only=True)
class EvaluationReceipt:
    graph_sha256: str
    cohort_id: str
    occurrence_metrics: tuple[OpEvalMetrics, ...]
    layer_metrics: tuple[OpEvalMetrics, ...]
    phase_metrics: tuple[OpEvalMetrics, ...]
    step_metrics: OpEvalMetrics
    memory_peaks: tuple[MemoryPeak, ...]
    service: ServiceMetrics | None
    bench_case_ids: tuple[str, ...]


IR_TYPES = (
    ComputeRateEntry,
    PrecisionSpec,
    LinearShardingPlan,
    ParallelSpec,
    RankCoord,
    RankPlacement,
    Pool,
    Transfer,
    Deployment,
    TensorDesc,
    TensorSlot,
    AbiAttribute,
    KernelBinding,
    Group,
    PeerBytes,
    GroupIntent,
    CommPayload,
    NativeGeometry,
    RaggedGeometry,
    SubgraphOpNode,
    SubgraphEdge,
    SubgraphSpec,
    AcquisitionInput,
    BenchCaseSpec,
    SealedBenchCase,
    TimingProtocolSpec,
    BenchPlanSpec,
    NodeGroupBinding,
    TimedLeaf,
    ExecutionPlan,
    DispatchProof,
    RealizedBinding,
    MeasurementProvenance,
    OpMeasurement,
    Interval,
    FractionMetric,
    LinkUtil,
    PhysicalBound,
    MemoryComponent,
    MemoryPeak,
    ServiceMetrics,
    OpEvalMetrics,
    EvaluationReceipt,
)
