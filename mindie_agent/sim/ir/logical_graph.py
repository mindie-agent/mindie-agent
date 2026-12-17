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
    BufferName,
    DTypeCode,
    LayerQuantBinding,
    LogicalSourceBinding,
    ModelingError,
    PortName,
    RegionId,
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
    CaptureMode,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
    PhysicalCaptureDeclaration,
)
from .op_domain_contracts import EMPTY_LOGICAL_OP_ATTRIBUTES, LogicalOpAttributes
from .op_enums import KernelFamily, PcpLanePolicy, QuantRole, parse_state_obligation_plane
from .op_enums import StateObligationPlane as StateObligationPlane
from .op_execution_contracts import EMPTY_OP_EXECUTION_CONTRACT, OpExecutionContract
from .op_semantics import CollectiveSemantics, OpAlgebraicSemantics
from .provenance import EMPTY_PROVENANCE, OpaqueProvenance
from .tensor_geometry import (
    AbiPhysicalViewGeom as AbiPhysicalViewGeom,
)
from .tensor_geometry import (
    AllocatedStorageGeom as AllocatedStorageGeom,
)
from .tensor_geometry import (
    ExplicitPaddingPlan as ExplicitPaddingPlan,
)
from .tensor_geometry import (
    FourLayerTensorGeometry as FourLayerTensorGeometry,
)
from .tensor_geometry import (
    LogicalTensorGeom as LogicalTensorGeom,
)
from .tensor_geometry import (
    PortFourLayerGeometry as PortFourLayerGeometry,
)
from .tensor_geometry import (
    StepAccessFootprint as StepAccessFootprint,
)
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
class StateHandleId(ValidatedDomainId):
    """Validated logical mutable state handle identity."""


@dataclass(frozen=True, slots=True)
class TransactionId(ValidatedDomainId):
    """Validated state transaction scope identity."""


@dataclass(frozen=True, slots=True)
class StreamId(ValidatedDomainId):
    """Validated execution stream identity."""


@dataclass(frozen=True, slots=True)
class EventId(ValidatedDomainId):
    """Validated cross-stream synchronization event identity."""


StateAliasKind: TypeAlias = Literal[
    "inplace_scatter", "inplace_update", "inplace_slice_write", "paged_slot_scatter", "recurrent_slot_update",
]
StateTransactionAction: TypeAlias = Literal["begin", "commit", "rollback"]
CrossStreamEventKind: TypeAlias = Literal["record_event", "wait_event"]
CaptureIntentMode: TypeAlias = CaptureMode | Literal["decode_only_graph_capture", "full_and_piecewise"]
CaptureVerificationState: TypeAlias = Literal["unverified_frontend_intent"]

_STATE_ALIAS_KINDS: frozenset[str] = frozenset({
    "inplace_scatter", "inplace_update", "inplace_slice_write", "paged_slot_scatter", "recurrent_slot_update",
})
_STATE_TX_ACTIONS: frozenset[str] = frozenset({"begin", "commit", "rollback"})
_EVENT_KINDS: frozenset[str] = frozenset({"record_event", "wait_event"})
_CAPTURE_INTENT_MODES: frozenset[str] = frozenset({
    "eager", "aclgraph_full", "aclgraph_piecewise", "decode_only_graph_capture", "full_and_piecewise",
})


@dataclass(frozen=True, slots=True)
class StateVersionRef:
    """Declarative versioned reference to one mutable logical state plane."""

    state_id: StateHandleId
    plane: StateObligationPlane
    version: int
    native_layer_id: Slot[int] = EMPTY_SLOT
    replica: int = 0

    def __post_init__(self) -> None:
        if type(self.state_id) is not StateHandleId:
            raise ModelingError(f"state_version_ref_invalid_state_id:{self.state_id!r}")
        parse_state_obligation_plane(self.plane)
        if type(self.version) is not int or self.version < 0:
            raise ModelingError(f"state_version_ref_invalid_version:{self.version!r}")
        if self.native_layer_id.present and (type(self.native_layer_id.value) is not int or self.native_layer_id.value < 0):
            raise ModelingError(f"state_version_ref_invalid_layer:{self.native_layer_id.value!r}")
        if type(self.replica) is not int or self.replica < 0:
            raise ModelingError(f"state_version_ref_invalid_replica:{self.replica!r}")

    def next_version(self) -> StateVersionRef:
        return StateVersionRef(
            self.state_id, self.plane, self.version + 1,
            native_layer_id=self.native_layer_id, replica=self.replica,
        )

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "state_id": encode(self.state_id), "plane": encode(self.plane), "version": encode(self.version),
            "native_layer_id": encode(self.native_layer_id), "replica": encode(self.replica),
        }


@dataclass(frozen=True, slots=True)
class StateAliasSpec:
    """Declarative in-place state aliasing from consumed version ``v`` to produced ``v + 1``."""

    input_state: StateVersionRef
    output_state: StateVersionRef
    alias_kind: StateAliasKind
    backing_pool_id: Slot[BufferName] = EMPTY_SLOT
    indexed_by_port: Slot[PortName] = EMPTY_SLOT
    transaction_id: Slot[TransactionId] = EMPTY_SLOT

    def __post_init__(self) -> None:
        if self.alias_kind not in _STATE_ALIAS_KINDS:
            raise ModelingError(f"state_alias_invalid_kind:{self.alias_kind!r}")
        if (
            self.input_state.state_id != self.output_state.state_id
            or self.input_state.plane != self.output_state.plane
            or self.input_state.replica != self.output_state.replica
        ):
            raise ModelingError("state_alias_identity_mismatch")
        if self.output_state.version != self.input_state.version + 1:
            raise ModelingError(
                f"state_alias_non_monotonic_version:{self.input_state.version}->{self.output_state.version}"
            )

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "input_state": encode(self.input_state), "output_state": encode(self.output_state),
            "alias_kind": encode(self.alias_kind), "backing_pool_id": encode(self.backing_pool_id),
            "indexed_by_port": encode(self.indexed_by_port), "transaction_id": encode(self.transaction_id),
        }


@dataclass(frozen=True, slots=True)
class StateTransactionOp:
    """Declarative state transaction lifecycle op (``begin`` / ``commit`` / ``rollback``)."""

    transaction_id: TransactionId
    action: StateTransactionAction
    state_id: StateHandleId
    plane: StateObligationPlane
    checkpoint_version: int
    active_version: int
    replica: int = 0
    accepted_tokens: Slot[int] = EMPTY_SLOT

    def __post_init__(self) -> None:
        if type(self.transaction_id) is not TransactionId:
            raise ModelingError(f"state_transaction_invalid_tx_id:{self.transaction_id!r}")
        if self.action not in _STATE_TX_ACTIONS:
            raise ModelingError(f"state_transaction_invalid_action:{self.action!r}")
        if type(self.state_id) is not StateHandleId:
            raise ModelingError(f"state_transaction_invalid_state_id:{self.state_id!r}")
        parse_state_obligation_plane(self.plane)
        if type(self.checkpoint_version) is not int or self.checkpoint_version < 0:
            raise ModelingError(f"state_transaction_invalid_checkpoint:{self.checkpoint_version!r}")
        if type(self.active_version) is not int or self.active_version < self.checkpoint_version:
            raise ModelingError(
                f"state_transaction_active_below_checkpoint:{self.active_version}<{self.checkpoint_version}"
            )
        if self.action == "begin" and self.active_version != self.checkpoint_version:
            raise ModelingError(
                f"state_transaction_begin_version_mismatch:{self.active_version}!={self.checkpoint_version}"
            )
        if type(self.replica) is not int or self.replica < 0:
            raise ModelingError(f"state_transaction_invalid_replica:{self.replica!r}")
        if self.accepted_tokens.present and (type(self.accepted_tokens.value) is not int or self.accepted_tokens.value < 0):
            raise ModelingError(f"state_transaction_invalid_accepted_tokens:{self.accepted_tokens.value!r}")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "transaction_id": encode(self.transaction_id), "action": encode(self.action),
            "state_id": encode(self.state_id), "plane": encode(self.plane),
            "checkpoint_version": encode(self.checkpoint_version), "active_version": encode(self.active_version),
            "replica": encode(self.replica), "accepted_tokens": encode(self.accepted_tokens),
        }


@dataclass(frozen=True, slots=True)
class CrossStreamEventSpec:
    """Explicit cross-stream synchronization event (never disguised as a data tensor)."""

    event_id: EventId
    op_kind: CrossStreamEventKind
    stream_id: StreamId
    peer_stream_id: Slot[StreamId] = EMPTY_SLOT
    replica: int = 0

    def __post_init__(self) -> None:
        if type(self.event_id) is not EventId:
            raise ModelingError(f"cross_stream_event_invalid_event_id:{self.event_id!r}")
        if self.op_kind not in _EVENT_KINDS:
            raise ModelingError(f"cross_stream_event_invalid_kind:{self.op_kind!r}")
        if type(self.stream_id) is not StreamId:
            raise ModelingError(f"cross_stream_event_invalid_stream_id:{self.stream_id!r}")
        if self.peer_stream_id.present:
            if type(self.peer_stream_id.value) is not StreamId:
                raise ModelingError(f"cross_stream_event_invalid_peer_stream:{self.peer_stream_id.value!r}")
            if self.peer_stream_id.value == self.stream_id:
                raise ModelingError(f"cross_stream_event_same_stream:{self.stream_id.value}")
        if type(self.replica) is not int or self.replica < 0:
            raise ModelingError(f"cross_stream_event_invalid_replica:{self.replica!r}")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "event_id": encode(self.event_id), "op_kind": encode(self.op_kind),
            "stream_id": encode(self.stream_id), "peer_stream_id": encode(self.peer_stream_id),
            "replica": encode(self.replica),
        }


@dataclass(frozen=True, slots=True)
class CaptureIntentSpec:
    """Declarative frontend capture intent; final boundary verification runs post-ABI."""

    capture_mode: CaptureIntentMode
    capture_region_id: Slot[RegionId] = EMPTY_SLOT
    allow_fallback_eager: bool = False
    verification_state: CaptureVerificationState = "unverified_frontend_intent"

    def __post_init__(self) -> None:
        if self.capture_mode not in _CAPTURE_INTENT_MODES:
            raise ModelingError(f"capture_intent_invalid_mode:{self.capture_mode!r}")
        if self.capture_region_id.present and type(self.capture_region_id.value) is not RegionId:
            raise ModelingError(f"capture_intent_invalid_region:{self.capture_region_id.value!r}")
        if type(self.allow_fallback_eager) is not bool:
            raise ModelingError("capture_intent_allow_fallback_eager_requires_bool")
        if self.verification_state != "unverified_frontend_intent":
            raise ModelingError(f"capture_intent_cannot_self_verify:{self.verification_state!r}")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "capture_mode": encode(self.capture_mode), "capture_region_id": encode(self.capture_region_id),
            "allow_fallback_eager": encode(self.allow_fallback_eager),
            "verification_state": encode(self.verification_state),
        }


@dataclass(frozen=True, slots=True)
class StateEventVerificationReceipt:
    """Independent verification receipt for state versions, transactions, and cross-stream events."""

    state_handles_verified: int
    state_aliases_verified: int
    transactions_committed: int
    transactions_rolled_back: int
    cross_stream_event_pairs: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "state_handles_verified": encode(self.state_handles_verified), "state_aliases_verified": encode(self.state_aliases_verified),
            "transactions_committed": encode(self.transactions_committed), "transactions_rolled_back": encode(self.transactions_rolled_back),
            "cross_stream_event_pairs": encode(self.cross_stream_event_pairs),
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
    port_geometries: tuple[PortFourLayerGeometry, ...] = ()
    state_aliases: tuple[StateAliasSpec, ...] = ()
    state_transactions: tuple[StateTransactionOp, ...] = ()
    cross_stream_events: tuple[CrossStreamEventSpec, ...] = ()
    padding_plan: Slot[ExplicitPaddingPlan] = EMPTY_SLOT
    capture_intent: Slot[CaptureIntentSpec] = EMPTY_SLOT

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
            "port_geometries": encode(self.port_geometries),
            "state_aliases": encode(self.state_aliases),
            "state_transactions": encode(self.state_transactions),
            "cross_stream_events": encode(self.cross_stream_events),
            "padding_plan": encode(self.padding_plan),
            "capture_intent": encode(self.capture_intent),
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
            "port_geometries": encode(self.port_geometries),
            "state_aliases": encode(self.state_aliases),
            "state_transactions": encode(self.state_transactions),
            "cross_stream_events": encode(self.cross_stream_events),
            "padding_plan": encode(self.padding_plan),
            "capture_intent": encode(self.capture_intent),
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
            wire(self.port_geometries), wire(self.state_aliases), wire(self.state_transactions),
            wire(self.cross_stream_events), wire(self.padding_plan), wire(self.capture_intent),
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
        for replica, nodes in self.nodes_by_rank:
            by_id = {node.op_id: node for node in nodes}
            roots.update((replica, node.op_id) for node in nodes if node.declares_component_exit)
            # An idle replica can finish at a barrier over a narrowed SP
            # AllGather. Neither the barrier nor a dense alias has a launch.
            # Commit only the live chain up to the first executable producer.
            pending = [op_id for rank, op_id in roots if rank == replica]
            while pending:
                node = by_id.get(pending.pop())
                if node is None or (node.semantic_kind != "barrier" and not is_zero_kernel_view_node(node)):
                    continue
                for dep in (*node.data_deps, *node.control_deps):
                    key = replica, dep
                    if dep in by_id and key not in roots:
                        roots.add(key)
                        pending.append(dep)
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
