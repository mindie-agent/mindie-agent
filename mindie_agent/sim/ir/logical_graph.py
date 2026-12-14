# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Hardware-agnostic logical model graph."""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Literal, TypeAlias

from mindie_agent.sim.ir.bindings import CanonicalBytesEncoder, CanonicalValueEncoder
from mindie_agent.sim.ir.total_values import JsonObject

from .affine_legalize import BITS_PER_BYTE, is_dense_bits
from .bindings import (
    DTypeCode,
    LayerQuantBinding,
    LogicalSourceBinding,
    ModelingError,
    ResolvedCheckpointQuant,
    ValidatedDomainId,
    _cache_canonical_defaults,
    _require_dtype_code,
    cached_canonical_sha256,
    canonical_json_value,
    canonical_sha256,
)
from .cache_abi import KvPointwiseKind, dtype_bytes
from .comm_group_algebra import CANONICAL_RANK_GRID_ORDER
from .feature_plan import StepPhase
from .leaf_linkage import SpeculativeMethod, SpeculativeRole
from .leaf_program import ResourceWorkTerms
from .linear_sharding import EMPTY_LINEAR_SHARDING, LinearShardingPlan
from .op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    EMPTY_OP_QUANT_CONTRACT,
    EMPTY_OP_SHARDING_CONTRACT,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
    PhysicalCaptureDeclaration,
)
from .op_domain_contracts import EMPTY_LOGICAL_OP_ATTRIBUTES, LogicalOpAttributes
from .op_enums import KernelFamily, PcpLanePolicy, QuantRole
from .op_enums import StateObligationPlane as StateObligationPlane
from .op_execution_contracts import EMPTY_OP_EXECUTION_CONTRACT, OpExecutionContract
from .op_semantics import CollectiveSemantics, OpAlgebraicSemantics
from .provenance import EMPTY_PROVENANCE, OpaqueProvenance
from .total_values import EMPTY_SLOT, Slot

_SHA256_HEX_LENGTH = 64
CANONICAL_ATTENTION_KINDS = frozenset({"gqa", "mla", "kda", "gdn", "dcp", "linear_attention", "mqsmla"})


def routed_activation_dtype(binding: LayerQuantBinding) -> DTypeCode:
    return binding.routed_activation_dtype.value_or(binding.activation_dtype)


@dataclass(frozen=True, slots=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: DTypeCode
    logical_bytes: int

    def __post_init__(self) -> None:
        _require_dtype_code(self.dtype, "tensor_spec_dtype")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "dtype": encode(self.dtype),
            "logical_bytes": encode(self.logical_bytes),
            "name": encode(self.name),
            "shape": encode(self.shape),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.dtype), wire(self.logical_bytes), wire(self.name), wire(self.shape),
        )


ContextParallelPlan = Literal["none", "dcp", "pcp", "pcp_dcp", "dsa_cp"]
_UNBOUND_LAYER_PARTITION: tuple[()] = ()


def derive_expert_tp(tp: int, ep: int) -> int:
    """Resolve implicit expert TP from the declared TP and EP widths."""
    return tp // ep if ep <= tp and tp % ep == 0 else 1


@dataclass(frozen=True, slots=True)
class _ParallelFields:
    tp: int
    dp: int
    ep: int
    pp: int
    sp: bool
    pcp: int
    dcp: int
    rank_grid_order: tuple[str, ...]
    expert_tp: int
    kvpp_group_size: int
    external_dp: int
    pp_layer_partition: tuple[int, ...]
    expert_dp: int
    rank_table: tuple[tuple[int, ...], ...]
    cp_plan: ContextParallelPlan
    pcp_lane_policy: PcpLanePolicy
    redundant_experts_per_rank: int
    linear_sharding: LinearShardingPlan


@dataclass(frozen=True, slots=True, init=False)
class ParallelTopology(_ParallelFields):
    """Resolved axis widths and placement for a logical execution plan."""

    def __init__(
        self,
        tp: int,
        dp: int,
        ep: int,
        pp: int,
        sp: bool,
        pcp: int = 1,
        dcp: int = 1,
        rank_grid_order: tuple[str, ...] = ("tp", "pcp", "dp", "pp"),
        expert_tp: int | Literal["derive"] = "derive",
        kvpp_group_size: int = 1,
        external_dp: int = 1,
        pp_layer_partition: tuple[int, ...] = _UNBOUND_LAYER_PARTITION,
        *,
        expert_dp: int | Literal["derive"] = "derive",
        rank_table: tuple[tuple[int, ...], ...] = (),
        cp_plan: ContextParallelPlan | Literal["derive"] = "derive",
        pcp_lane_policy: PcpLanePolicy = "park_extra_lanes",
        redundant_experts_per_rank: int = 0,
        linear_sharding: LinearShardingPlan = EMPTY_LINEAR_SHARDING,
    ) -> None:
        if any(type(degree) is not int or degree < 1
               for degree in (tp, dp, ep, pp, pcp, dcp, kvpp_group_size, external_dp)):
            raise ValueError("parallel_degree_must_be_positive")
        if expert_tp == "derive":
            expert_tp = derive_expert_tp(tp, ep)
        if type(expert_tp) is not int or expert_tp < 1 or tp % expert_tp:
            raise ValueError("invalid_expert_tp")
        if pp_layer_partition and (
            len(pp_layer_partition) != pp or any(layers < 0 for layers in pp_layer_partition)
        ):
            raise ValueError("pp_layer_partition_invalid")
        if (len(rank_grid_order) != len(CANONICAL_RANK_GRID_ORDER)
                or set(rank_grid_order) != set(CANONICAL_RANK_GRID_ORDER)):
            raise ValueError("rank_grid_order_invalid")
        flat_ranks = tuple(rank for group in rank_table for rank in group)
        if rank_table and (
            any(len(group) != ep for group in rank_table)
            or len(set(flat_ranks)) != len(flat_ranks)
            or any(type(rank) is not int or rank < 0 for rank in flat_ranks)
            or len(flat_ranks) > tp * pcp * pp * dp * external_dp
        ):
            raise ValueError("rank_table_invalid")
        if expert_dp == "derive":
            if rank_table:
                plane = len(flat_ranks)
                if pp > 1 and plane % pp == 0 and plane // pp >= ep:
                    plane //= pp
            else:
                plane = dp * tp
                if pcp > 1 and ep * expert_tp > plane:
                    plane *= pcp
            expert_dp = plane // (ep * expert_tp)
        if type(expert_dp) is not int or expert_dp < 1:
            raise ValueError("invalid_expert_dp")
        if cp_plan == "derive":
            choices: dict[tuple[bool, bool], ContextParallelPlan] = {
                (False, False): "none", (False, True): "dcp",
                (True, False): "pcp", (True, True): "pcp_dcp",
            }
            cp_plan = choices[pcp > 1, dcp > 1]
        _ParallelFields.__init__(
            self, tp, dp, ep, pp, sp, pcp, dcp, rank_grid_order, expert_tp, kvpp_group_size,
            external_dp, pp_layer_partition, expert_dp, rank_table, cp_plan, pcp_lane_policy,
            redundant_experts_per_rank, linear_sharding,
        )

    @property
    def effective_expert_tp(self) -> int:
        return self.expert_tp

    @property
    def world_size(self) -> int:
        """Count ranks once. DCP, expert TP and KVPP partition existing ranks."""
        return self.tp * self.dp * self.pp * self.pcp * self.external_dp

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cp_plan": encode(self.cp_plan),
            "dcp": encode(self.dcp),
            "dp": encode(self.dp),
            "ep": encode(self.ep),
            "expert_dp": encode(self.expert_dp),
            "expert_tp": encode(self.expert_tp),
            "external_dp": encode(self.external_dp),
            "kvpp_group_size": encode(self.kvpp_group_size),
            "linear_sharding": encode(self.linear_sharding),
            "pcp": encode(self.pcp),
            "pcp_lane_policy": encode(self.pcp_lane_policy),
            "pp": encode(self.pp),
            "pp_layer_partition": encode(self.pp_layer_partition),
            "rank_grid_order": encode(self.rank_grid_order),
            "rank_table": encode(self.rank_table),
            "redundant_experts_per_rank": encode(self.redundant_experts_per_rank),
            "sp": encode(self.sp),
            "tp": encode(self.tp),
        }


@dataclass(frozen=True, slots=True)
class SpeculativeContract:
    method: SpeculativeMethod
    num_speculative_tokens: int
    accepted_tokens_expected: float | Fraction
    draft_model_id: str = ""
    mrv2_aligned_ssm_copy: bool = False

    @property
    def verify_width(self) -> int:
        return 1 + self.num_speculative_tokens

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "accepted_tokens_expected": encode(self.accepted_tokens_expected),
            "draft_model_id": encode(self.draft_model_id),
            "method": encode(self.method),
            "mrv2_aligned_ssm_copy": encode(self.mrv2_aligned_ssm_copy),
            "num_speculative_tokens": encode(self.num_speculative_tokens),
        }


LogicalRole = StepPhase | Literal["draft", "verify"]
SourceBoundaryKind: TypeAlias = Literal["", "kernel", "call"]
LogicalNodeKey: TypeAlias = tuple[int, str]
# State effect fields are owner, native layer, plane, resident bytes, write bytes, and versions.
LogicalStateEffect: TypeAlias = tuple[LogicalNodeKey, int, StateObligationPlane, int, int, int, int]
# A publication names a source node and port, public exit and port, and the logical output view.
LogicalPublishedOutput: TypeAlias = tuple[LogicalNodeKey, str, str, str, tuple[int, ...]]


def call_exit_id(key: LogicalNodeKey, port: str = "") -> str:
    owner = port if port in {"proposals", "draft_ready"} else key[1]
    return f"replica{key[0]}.call.{owner}.exit"


@dataclass(frozen=True, slots=True)
class ElimWitness:
    """Bind an eliminated transaction to available replacement residence and lifetime."""

    transaction_id: str
    replacement_residence_id: str
    life_lo: int
    life_hi: int
    bytes: int
    capacity_bytes: int
    version: int = 0
    producer: Slot[LogicalNodeKey] = EMPTY_SLOT
    consumers: tuple[LogicalNodeKey, ...] = ()
    coherence_domain: Slot[ValidatedDomainId] = EMPTY_SLOT

    def __post_init__(self) -> None:
        ValidatedDomainId(self.transaction_id)
        ValidatedDomainId(self.replacement_residence_id)
        if any(type(n) is not int or n < 0 for n in (
            self.life_lo, self.life_hi, self.bytes, self.capacity_bytes, self.version,
        )):
            raise ModelingError("elim_witness_nonnegative_integer_required")
        if self.life_lo > self.life_hi or self.bytes > self.capacity_bytes:
            raise ModelingError("elim_witness_lifetime_or_capacity_invalid")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "transaction_id": encode(self.transaction_id),
            "replacement_residence_id": encode(self.replacement_residence_id),
            "life_lo": encode(self.life_lo), "life_hi": encode(self.life_hi),
            "bytes": encode(self.bytes), "capacity_bytes": encode(self.capacity_bytes),
            "version": encode(self.version), "producer": encode(self.producer),
            "consumers": encode(self.consumers), "coherence_domain": encode(self.coherence_domain),
        }


@dataclass(frozen=True, slots=True)
class SuperKernelRegionSpec:
    """Ordered logical membership and effective compiler evidence for a SuperKernel."""

    region_id: str
    members: tuple[LogicalNodeKey, ...]
    compiler_revision: str
    abi_symbol: str
    eliminations: tuple[ElimWitness, ...] = ()
    dcci_after_kernel_end: Slot[tuple[str, ...]] = EMPTY_SLOT
    compiler_receipt_sha256: Slot[str] = EMPTY_SLOT

    def __post_init__(self) -> None:
        ValidatedDomainId(self.region_id)
        ValidatedDomainId(self.compiler_revision)
        ValidatedDomainId(self.abi_symbol)
        if not self.members or len(set(self.members)) != len(self.members):
            raise ModelingError("superkernel_requires_distinct_members")
        if len({witness.transaction_id for witness in self.eliminations}) != len(self.eliminations):
            raise ModelingError("superkernel_duplicate_elimination")
        if (self.dcci_after_kernel_end.present and not self.dcci_after_kernel_end.value
                and not self.compiler_receipt_sha256.present):
            raise ModelingError("superkernel_dcci_off_requires_compiler_receipt")
        if self.compiler_receipt_sha256.present:
            digest = self.compiler_receipt_sha256.value
            if len(digest) != _SHA256_HEX_LENGTH or any(c not in "0123456789abcdef" for c in digest):
                raise ModelingError("superkernel_invalid_compiler_receipt_sha256")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "region_id": encode(self.region_id), "members": encode(self.members),
            "compiler_revision": encode(self.compiler_revision), "abi_symbol": encode(self.abi_symbol),
            "eliminations": encode(self.eliminations), "dcci_after_kernel_end": encode(self.dcci_after_kernel_end),
            "compiler_receipt_sha256": encode(self.compiler_receipt_sha256),
        }


@dataclass(frozen=True, slots=True)
class LogicalOpNode:
    """Canonical SSA logical operator node with INV-SEMANTIC-FACTORIZATION."""

    op_id: str
    semantic_kind: KernelFamily
    layer_idx: int
    role: LogicalRole
    logical_inputs: tuple[TensorSpec, ...]
    logical_outputs: tuple[TensorSpec, ...]
    data_deps: tuple[str, ...]
    control_deps: tuple[str, ...]
    quant_role: QuantRole
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT
    input_producers: tuple[tuple[int, str, str], ...] = ()
    native_layer_id: Slot[int] = EMPTY_SLOT
    source_bindings: tuple[LogicalSourceBinding, ...] = ()
    is_component_exit: bool = False
    published_call_output_port: Slot[str] = EMPTY_SLOT
    logical_attrs: LogicalOpAttributes = EMPTY_LOGICAL_OP_ATTRIBUTES
    ports: OpPortContract = EMPTY_OP_PORT_CONTRACT
    quant: OpQuantContract = EMPTY_OP_QUANT_CONTRACT
    sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT
    execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT
    capture: Slot[PhysicalCaptureDeclaration] = EMPTY_SLOT
    provenance: OpaqueProvenance = EMPTY_PROVENANCE
    stage: int = 0
    requests: tuple[str, ...] = ()
    stream: str = ""
    source_boundary: SourceBoundaryKind = ""
    contraction_members: tuple[LogicalOpNode, ...] = ()
    speculative_role: Slot[SpeculativeRole] = EMPTY_SLOT
    kv_pointwise_kind: Slot[KvPointwiseKind] = EMPTY_SLOT

    @property
    def declares_component_exit(self) -> bool:
        return self.is_component_exit

    def publishes_call_output(self, port: str) -> bool:
        return self.published_call_output_port.present and self.published_call_output_port.value == port

    def semantic_projection(self) -> JsonObject:
        """Canonical causal fields for a logical node, omitting opaque provenance recursively."""
        encode = canonical_json_value
        return {
            "control_deps": encode(self.control_deps),
            "data_deps": encode(self.data_deps),
            "layer_idx": encode(self.layer_idx),
            "input_producers": encode(self.input_producers),
            "native_layer_id": encode(self.native_layer_id),
            "logical_inputs": encode(self.logical_inputs),
            "logical_outputs": encode(self.logical_outputs),
            "op_id": encode(self.op_id),
            "quant_role": encode(self.quant_role),
            "role": encode(self.role),
            "semantic_kind": encode(self.semantic_kind),
            "semantics": encode(self.semantics),
            "source_bindings": encode(self.source_bindings),
            "is_component_exit": encode(self.is_component_exit),
            "published_call_output_port": encode(self.published_call_output_port),
            "logical_attrs": encode(self.logical_attrs),
            "ports": encode(self.ports),
            "quant": encode(self.quant),
            "sharding": encode(self.sharding),
            "execution": encode(self.execution),
            "capture": encode(self.capture),
            "stage": encode(self.stage),
            "requests": encode(self.requests),
            "stream": encode(self.stream),
            "source_boundary": encode(self.source_boundary),
            "contraction_members": [member.semantic_projection() for member in self.contraction_members],
            "speculative_role": encode(self.speculative_role),
            "kv_pointwise_kind": encode(self.kv_pointwise_kind),
        }

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "control_deps": encode(self.control_deps),
            "data_deps": encode(self.data_deps),
            "layer_idx": encode(self.layer_idx),
            "input_producers": encode(self.input_producers),
            "native_layer_id": encode(self.native_layer_id),
            "logical_inputs": encode(self.logical_inputs),
            "logical_outputs": encode(self.logical_outputs),
            "op_id": encode(self.op_id),
            "quant_role": encode(self.quant_role),
            "role": encode(self.role),
            "semantic_kind": encode(self.semantic_kind),
            "semantics": encode(self.semantics),
            "source_bindings": encode(self.source_bindings),
            "is_component_exit": encode(self.is_component_exit),
            "published_call_output_port": encode(self.published_call_output_port),
            "logical_attrs": encode(self.logical_attrs),
            "ports": encode(self.ports),
            "quant": encode(self.quant),
            "sharding": encode(self.sharding),
            "execution": encode(self.execution),
            "capture": encode(self.capture),
            "provenance": encode(self.provenance),
            "stage": encode(self.stage),
            "requests": encode(self.requests),
            "stream": encode(self.stream),
            "source_boundary": encode(self.source_boundary),
            "contraction_members": encode(self.contraction_members),
            "speculative_role": encode(self.speculative_role),
            "kv_pointwise_kind": encode(self.kv_pointwise_kind),
        }

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.control_deps), wire(self.data_deps), wire(self.layer_idx), wire(self.input_producers), wire(self.native_layer_id),
            wire(self.logical_inputs), wire(self.logical_outputs), wire(self.op_id), wire(self.quant_role), wire(self.role),
            wire(self.semantic_kind), wire(self.semantics), wire(self.source_bindings), wire(self.is_component_exit),
            wire(self.published_call_output_port), wire(self.logical_attrs), wire(self.ports), wire(self.quant),
            wire(self.sharding), wire(self.execution), wire(self.capture), wire(self.provenance), wire(self.stage),
            wire(self.requests), wire(self.stream), wire(self.source_boundary), wire(self.contraction_members),
            wire(self.speculative_role), wire(self.kv_pointwise_kind),
        )


_cache_canonical_defaults(EMPTY_LOGICAL_OP_ATTRIBUTES)


@dataclass(frozen=True, slots=True)
class LogicalModelGraph:
    model_id: str
    checkpoint_quant: ResolvedCheckpointQuant
    parallel: ParallelTopology
    phase: StepPhase
    role: Literal["colocated", "pd_prefill", "pd_decode"]
    batch_size: int
    prompt_tokens: int
    context_tokens: int
    speculative: SpeculativeContract
    nodes_by_rank: tuple[tuple[int, tuple[LogicalOpNode, ...]], ...]
    lowering_binding_sha256: str = ""
    state_effects: tuple[LogicalStateEffect, ...] = ()
    published_outputs: tuple[LogicalPublishedOutput, ...] = ()
    schema_version: Literal["sim.logical_graph/1"] = field(init=False, default="sim.logical_graph/1")

    @property
    def boundary_roots(self) -> tuple[tuple[int, str], ...]:
        roots = {*(effect[0] for effect in self.state_effects), *(exit[0] for exit in self.published_outputs)}
        structural_parents = {}
        for replica, nodes in self.nodes_by_rank:
            for node in nodes:
                key = replica, node.op_id
                if node.declares_component_exit:
                    roots.add(key)
                if node.semantic_kind == "barrier":
                    structural_parents[key] = tuple((replica, dep) for dep in (*node.data_deps, *node.control_deps))
        # A published structural view has no launch. Commit its producers so
        # replay can trace the same live slice after contracting the view.
        pending = list(roots)
        while pending:
            for parent in structural_parents.get(pending.pop(), ()):
                if parent not in roots:
                    roots.add(parent)
                    pending.append(parent)
        return tuple(sorted(roots))

    @property
    def graph_payload_sha256(self) -> str:
        return cached_canonical_sha256(self)

    @property
    def logical_graph_sha256(self) -> str:
        return logical_boundary_sha256(self.graph_payload_sha256, self.boundary_roots)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        fields = {
            "batch_size": encode(self.batch_size),
            "checkpoint_quant": encode(self.checkpoint_quant),
            "context_tokens": encode(self.context_tokens),
            "model_id": encode(self.model_id),
            "nodes_by_rank": encode(self.nodes_by_rank),
            "parallel": encode(self.parallel),
            "phase": encode(self.phase),
            "prompt_tokens": encode(self.prompt_tokens),
            "role": encode(self.role),
            "schema_version": encode(self.schema_version),
            "speculative": encode(self.speculative),
            "lowering_binding_sha256": encode(self.lowering_binding_sha256),
            "state_effects": encode(self.state_effects),
            "published_outputs": encode(self.published_outputs),
        }
        return fields

    def canonical_slots(self, wire: CanonicalBytesEncoder) -> tuple[bytes, ...]:
        return (
            wire(self.batch_size), wire(self.checkpoint_quant), wire(self.context_tokens), wire(self.model_id), wire(self.nodes_by_rank),
            wire(self.parallel), wire(self.phase), wire(self.prompt_tokens), wire(self.role), wire(self.schema_version),
            wire(self.speculative), wire(self.lowering_binding_sha256), wire(self.state_effects), wire(self.published_outputs),
        )


def logical_boundary_sha256(payload_sha256: str, roots: tuple[tuple[int, str], ...]) -> str:
    """Commit the graph payload and its root interface for independent replay."""
    return canonical_sha256((payload_sha256, roots))


ZERO_KERNEL_VIEW_FAMILIES = frozenset({
    "view", "reshape", "alias", "slice_view", "transpose_view",
    "permute_view", "no_op", "noop", "metadata_only",
})
_NON_STRIDED_VIEW_FAMILIES = frozenset({"barrier", "view"})


def _node_primary_shape(node: LogicalOpNode) -> tuple[int, ...]:
    if node.logical_outputs and node.logical_outputs[0].shape:
        return node.logical_outputs[0].shape
    if node.ports.tensor_outputs and node.ports.tensor_outputs[0].shape.present:
        return node.ports.tensor_outputs[0].shape.value
    if node.ports.output_layout.present and node.ports.output_layout.value.shape.present:
        return node.ports.output_layout.value.shape.value
    return ()


def _node_primary_dtype(node: LogicalOpNode) -> str:
    if node.logical_outputs:
        return node.logical_outputs[0].dtype.value
    if node.ports.tensor_outputs and node.ports.tensor_outputs[0].dtype.present:
        return node.ports.tensor_outputs[0].dtype.value.value
    if node.logical_inputs:
        return node.logical_inputs[0].dtype.value
    return "bf16"


def _resource_work_nonzero(work: ResourceWorkTerms) -> bool:
    return (
        any((work.aiv_ops, work.mte1_bytes, work.mte2_aic_bytes, work.mte2_aiv_bytes,
             work.mte3_bytes, work.fixpipe_bytes, work.hbm_read_bytes, work.hbm_write_bytes,
             work.l2_bytes, work.hccl_bytes, work.aicpu_ms))
        or any(amount for _, amount in (*work.aic_flops, *work.aiv_ops_by_dtype))
        or any(term.amount for term in work.extended)
        or any(term.byte_count for term in work.fabric_work)
    )


def is_zero_kernel_view_node(node: LogicalOpNode) -> bool:
    """True for dense zero-kernel views, aliases, and internal non-kernel stages (INV-AFFINE-BIT-LEGALIZATION)."""
    family = node.semantic_kind
    strided = (
        node.logical_attrs.view.value_or(False) and family not in _NON_STRIDED_VIEW_FAMILIES
        and not node.ports.alias_of.present and node.ports.materialization != Slot.of("view")
    )
    if strided or family in {"slice_view", "tensor_view"}:
        if node.ports.materialized.value_or(False):
            return False
        declared = node.ports.source_layout if node.ports.source_layout.present else (
            node.ports.output_layout if node.ports.alias_of.present else EMPTY_SLOT
        )
        if declared.present:
            source, quant, fallback = declared.value, node.quant, _node_primary_dtype(node)
            shape = source.shape.value_or(_node_primary_shape(node))
            src_dt = quant.input_dtype.value.value if quant.input_dtype.present else quant.input_format.text_or(fallback)
            dst_dt = quant.output_dtype.value.value if quant.output_dtype.present else quant.output_format.text_or(fallback)
            if src_dt.casefold() != dst_dt.casefold():
                return False
            elem_bits = int(BITS_PER_BYTE * dtype_bytes(dst_dt))
            aligned = source.offset * elem_bits % max(BITS_PER_BYTE, elem_bits) == 0
            if source.strides or not shape:
                return aligned and is_dense_bits(shape, tuple(stride * elem_bits for stride in source.strides), elem_bits)
            return not strided and aligned
        if strided:
            return False
    if family in ZERO_KERNEL_VIEW_FAMILIES or node.ports.alias_of.present or node.execution.lowering.launch_count.value_or(-1) == 0:
        return True
    if family != "tensor_view" or node.ports.materialized.value_or(False):
        return False
    if node.execution.lowering.resource_work.present and _resource_work_nonzero(node.execution.lowering.resource_work.value):
        return False
    has_collective = node.sharding.wire_bytes.value_or(0.0) > 0.0 or (
        node.semantics.present and isinstance(node.semantics.value, CollectiveSemantics)
    )
    return not any((node.execution.memory.mte1_bytes.value_or(0.0), node.quant.fixpipe_bytes.value_or(0.0), has_collective))
