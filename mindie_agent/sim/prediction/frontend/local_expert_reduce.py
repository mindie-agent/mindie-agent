# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compose the replicated-token, local-expert reduction caller."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

from mindie_agent.sim.catalog.expert_slots import expert_slot_plan
from mindie_agent.sim.catalog.quant import projection_quant
from mindie_agent.sim.ir.bindings import NodeId, PortName
from mindie_agent.sim.ir.domain_types import OpFamilyId
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole
from mindie_agent.sim.ir.op_domain_contracts import TensorLayoutDeclaration
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.fusion_regions import (
    node_primary_dtype,
    node_primary_shape,
)
from mindie_agent.sim.prediction.operators.moe_routing.leaf import (
    EplbSlotLedger,
    RoutingPolicy,
    _apply_zero_expert_share,
    _ExpertSlotLayout,
    _integer_expert_counts,
    _straggler_rank_moments,
    eplb_slot_ledger,
    eplb_slots_active,
    kernel_moe_token_unpermute_work,
)
from mindie_agent.sim.prediction.sharding.routing import (
    BalancedRouting,
    ExplicitTokenRouting,
    LocalRoutingInputs,
    RoutingRealization,
    SourceForceEplb,
)
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.runtime_features import split_routing_features

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.sharding.routing import _RoutingValue
    from mindie_agent.sim.prediction.sharding.sequence_parallel import SequenceParallelPlan
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec

    _RoutingRecord = dict[str, _RoutingValue | None]
    _LocalRoutingFields = tuple[tuple[str, _RoutingValue], ...]

# Caller citations used when projecting source evidence.
_CALLER_ASCEND_CALLER_REPOSITORY = SourceRef('vllm-ascend', '', '', '')
_CALLER_OPS_FUSED_MOE_FUSED_MOE_PY = SourceRef('', '', 'vllm_ascend/ops/fused_moe/fused_moe.py', '')
_CALLER_OPS_FUSED_MOE_FUSED_MOE_PY_185_197 = SourceRef('', '', 'vllm_ascend/ops/fused_moe/fused_moe.py:185-197', '')
_CALLER_OPS_FUSED_MOE_MOE_COMM_METHOD_PY = SourceRef('', '', 'vllm_ascend/ops/fused_moe/moe_comm_method.py', '')
_CALLER_OPS_FUSED_MOE_MOE_MLP_PY = SourceRef('', '', 'vllm_ascend/ops/fused_moe/moe_mlp.py', '')
_CALLER_OPS_FUSED_MOE_PREPARE_FINALIZE_PY = SourceRef('', '', 'vllm_ascend/ops/fused_moe/prepare_finalize.py', '')
_CALLER_OPS_FUSED_MOE_ROUTED_EXPERTS_PY = SourceRef('', '', 'vllm_ascend/ops/fused_moe/routed_experts.py', '')
_CALLER_OPS_FUSED_MOE_SHARED_EXPERTS_PY = SourceRef('', '', 'vllm_ascend/ops/fused_moe/shared_experts.py', '')
_CALLER_OPS_FUSED_MOE_TOKEN_DISPATCHER_PY = SourceRef('', '', 'vllm_ascend/ops/fused_moe/token_dispatcher.py', '')

LOCAL_EXPERT_REDUCE = "local_expert_reduce"
EXPLICIT_TOKEN_ROUTING = "explicit_token_routing_integer"
_DECLARED_LEDGER_BASES = frozenset({
    "forced_balanced_integer_counts", "declared_integer_counts",
    EXPLICIT_TOKEN_ROUTING,
})
_FLOAT_EXPERT_FORMATS = MappingProxyType({
    "bf16": "bf16", "bfloat16": "bf16", "fp16": "fp16", "float16": "fp16",
})
_W8A8_FORMATS = frozenset({"int8", "w8a8"})
_FULL_EAGER_GROUPED = "full_eager_allocation"
_ROUTING_INDEX_BYTES = int(dtype_bytes("int32"))

_RAW_EXPERT_COUNT_BYTES = int(dtype_bytes("int32"))


def ssa_logical_role(phase: str) -> LogicalRole:
    """Map frontend phase tokens onto closed ``LogicalRole`` literals."""
    match phase:
        case (
            "prefill" | "decode" | "mixed" | "denoise"
            | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify"
        ):
            return phase
        case "draft_prefill":
            return "draft"
        case "denoise_step":
            return "denoise"
        case _:
            raise ModelingError(f"unsupported_ssa_logical_role:{phase}")


_CAST_EXPERT_COUNT_BYTES = int(dtype_bytes("int64"))


_RoutingLedger = BalancedRouting | ExplicitTokenRouting | RoutingRealization | SourceForceEplb


def _resolve_slot_plan(
    model: ModelSpec, layer: LayerPlan, parallel: ParallelSpec, runtime: Software | None,
) -> _ExpertSlotLayout:
    _, routing = split_routing_features(runtime.routing if runtime is not None else {})
    if routing.get("expert_slot_map") and "expert_slot_policy" not in routing:
        routing = {**routing, "expert_slot_policy": "explicit"}
    return expert_slot_plan(layer, parallel, routing=routing)

def _zero_expert_count(layer: LayerPlan, model: ModelSpec) -> int:
    """Count zero/identity MoE slots competing in routing."""
    facts = dict(model.catalog_facts)
    count = layer.zero_expert_num or model.zero_expert_num or facts.get("zero_expert_num", 0) or 0
    if isinstance(count, (str, int, float)):
        return max(0, int(count))
    raise TypeError(
        "int() argument must be a string, a bytes-like object or a real number, "
        f"not '{type(count).__name__}'"
    )


def _category_format(quant: QuantSpec, category: str) -> str:
    return quant.for_category(category).format_for(category)


def _expert_path(model: ModelSpec, plan: LayerPlan | None = None) -> Literal["float", "w8a8"]:
    """Float experts stay on the original caller. W8A8 is a separate legal path.

    Routed W8A8 with a floating activation is accepted when any present shared
    expert is that same activation float or W8A8. W8A16, shared W8A8 beside
    floating routed experts, mixed floats, and every other quantized format
    stay rejected. The recipe still has to be selected explicitly.
    """
    activation = _FLOAT_EXPERT_FORMATS.get(str(model.activation_dtype).strip().lower())
    if activation is None:
        raise ModelingError(
            f"local_expert_reduce_requires_floating_activation_dtype:{model.activation_dtype}")
    quant = projection_quant(model.quant.value, plan) if plan is not None else model.quant.value
    has_shared = plan is None or int(plan.num_shared_experts or 0) > 0
    routed_shown = _category_format(quant, "routed_expert")
    routed_f = _FLOAT_EXPERT_FORMATS.get(str(routed_shown).strip().lower())
    routed_w8a8 = quant.linear_method("routed_expert") == "w8a8"
    if not has_shared:
        if routed_f is not None:
            if routed_f != activation:
                raise ModelingError(f"local_expert_reduce_rejects_mixed_expert_format:routed_expert:{routed_f}!={activation}")
            return "float"
        if routed_w8a8:
            return "w8a8"
        raise ModelingError(f"local_expert_reduce_rejects_quantized_expert_format:routed_expert:{routed_shown}")
    shared_shown = _category_format(quant, "shared_expert")
    shared_f = _FLOAT_EXPERT_FORMATS.get(str(shared_shown).strip().lower())
    shared_w8a8 = quant.linear_method("shared_expert") == "w8a8"
    if routed_f is not None and shared_f is not None:
        if routed_f != activation:
            raise ModelingError(f"local_expert_reduce_rejects_mixed_expert_format:routed_expert:{routed_f}!={activation}")
        if shared_f != activation:
            raise ModelingError(f"local_expert_reduce_rejects_mixed_expert_format:shared_expert:{shared_f}!={activation}")
        return "float"
    if routed_w8a8 and (shared_f == activation or shared_w8a8):
        return "w8a8"
    if routed_f is None:
        raise ModelingError(f"local_expert_reduce_rejects_quantized_expert_format:routed_expert:{routed_shown}")
    raise ModelingError(f"local_expert_reduce_rejects_quantized_expert_format:shared_expert:{shared_shown}")


# Source identities describe the selected branch. They are never a timing input.
_SOURCE_REPOSITORY = _CALLER_ASCEND_CALLER_REPOSITORY.repository
_SOURCE_REVISION = "175ef4d49c2072f9233619636f0309f4f88b4e2c"
_SOURCE_FILES = MappingProxyType({
    _CALLER_OPS_FUSED_MOE_TOKEN_DISPATCHER_PY.relative_path: (
        "6126304014959e8c52d87284ccac078f7622a6d72c7a7fc8be25929dfe644cfb",
        (358, 461), "TokenDispatcherWithAllGather"),
    _CALLER_OPS_FUSED_MOE_PREPARE_FINALIZE_PY.relative_path: (
        "88560c839172f5b433753c796d17a5d41278204f33b2e9ca9d4b2af9ccbe16d8",
        (318, 529), "PrepareAndFinalizeWithAllGather"),
    _CALLER_OPS_FUSED_MOE_FUSED_MOE_PY.relative_path: (
        "2def0f6ba0320be66fa8aaac7ea6fe20b2abb00fb1d8a5793d98f407cb996627",
        (109, 200), "AscendMoERunner._fused_output_is_reduced"),
    _CALLER_OPS_FUSED_MOE_ROUTED_EXPERTS_PY.relative_path: (
        "c5d0bce5c8ef7ceebc0711d45d919a21dca7ea5c3a36822a60977a8120a67006",
        (496, 609), "AscendRoutedExperts.forward_impl"),
    _CALLER_OPS_FUSED_MOE_SHARED_EXPERTS_PY.relative_path: (
        "564c010c94e217fba40a1fc8464cd2809c139b678896c89d8f950163cdd78e4e",
        (150, 228), "AscendSharedExperts.parallel_mode"),
    _CALLER_OPS_FUSED_MOE_MOE_COMM_METHOD_PY.relative_path: (
        "b785ade12a81349d01d4806c95ab17d37537db9548b3aae492135c8f4318fe39",
        (165, 218), "AllGatherCommImpl"),
    _CALLER_OPS_FUSED_MOE_MOE_MLP_PY.relative_path: (
        "6b5f4f6d3259cb14e0613a6f7b1c2592331f143a14cf7240dd9d49a0a57dd53b",
        (170, 372), "quant_apply_mlp"),
})
SOURCE = MappingProxyType({
    "repository": _SOURCE_REPOSITORY,
    "revision": _SOURCE_REVISION,
    "source_state": "committed",
    "branch": ("MoECommType.ALLGATHER, dp=1, ep=tp, etp=1, cp=pcp=1, "
               "is_sequence_parallel=False, no routed output transform"),
    "files": _SOURCE_FILES,
    "final_tp_reduce_owner": _CALLER_OPS_FUSED_MOE_FUSED_MOE_PY_185_197.relative_path,
    "scope": "independent_source_semantics; not_capture_binary_identity",
})


SOURCES: tuple[SourceRef, ...] = tuple(
    SourceRef(
        repository=_SOURCE_REPOSITORY,
        revision=_SOURCE_REVISION,
        relative_path=rel_path,
        source_sha256=sha256,
    )
    for rel_path, (sha256, _lines, _symbol) in _SOURCE_FILES.items()
)

@dataclass(frozen=True, slots=True)
class LocalBankRouting:
    """One native contiguous expert bank projected from a full expert ledger.

    ``expert_rows`` is the original global ledger. ``local_expert_rows`` is the
    selected contiguous bank's valid rows. ``local_weight_expert_ids`` address
    the local weight tensor; ``representative_expert_ids`` are the physical
    global ids. These are deliberately distinct: source lowering must not use
    global rows or global weight ids for a local bank.
    """

    expert_rows: tuple[int, ...]
    local_expert_rows: tuple[int, ...]
    rank_rows: tuple[int, ...]
    representative_rank: int
    basis: str
    ep: int
    parent: _RoutingLedger | None
    topk_ids: tuple[tuple[int, ...], ...] | None = None
    slot_ledger: EplbSlotLedger | None = None

    @property
    def rows(self) -> int:
        return sum(self.local_expert_rows)

    @property
    def active(self) -> int:
        return sum(value > 0 for value in self.local_expert_rows)

    @property
    def bank_size(self) -> int:
        return len(self.local_expert_rows)

    @property
    def rank_assignment_rows(self) -> tuple[int, ...]:
        return self.rank_rows

    @property
    def local_weight_expert_ids(self) -> tuple[int, ...]:
        """Indices into the selected contiguous weight bank, never global ids."""
        return tuple(range(self.bank_size))

    @property
    def representative_expert_ids(self) -> tuple[int, ...]:
        """Physical global expert ids represented by this contiguous bank."""
        start = self.representative_rank * self.bank_size
        return tuple(range(start, start + self.bank_size))

    @property
    def valid_local_tokens(self) -> int:
        """Source-owned logical rows retained by the underlying route."""
        if isinstance(self.parent, (BalancedRouting, ExplicitTokenRouting, SourceForceEplb)):
            value = self.parent.valid_local_tokens
            if type(value) is int and value >= 0:
                return value
        return self.rows

    def payload_matrix(self, row_bytes: int, *, reverse: bool = False) -> tuple[tuple[int, ...], ...]:
        """Exact route cells when the parent ledger published them."""
        if not isinstance(self.parent, (ExplicitTokenRouting, SourceForceEplb)):
            raise ModelingError(
                "local_bank_routing_has_no_explicit_peer_assignment_ledger")
        cells = self.parent.peer_assignments
        size = len(cells)
        return tuple(tuple(0 if source == destination else int(row_bytes) * (
            cells[destination][source] if reverse else cells[source][destination])
            for destination in range(size)) for source in range(size))

    def __post_init__(self) -> None:
        bank = len(self.local_expert_rows)
        physical_rows = (
            tuple(count for row in self.slot_ledger.slot_rows for count in row)
            if self.slot_ledger is not None else self.expert_rows
        )
        if bank == 0 or len(physical_rows) != bank * self.ep:
            raise ModelingError(
                "local_bank_routing_global_ledger_must_have_ep_contiguous_banks")
        if len(self.rank_rows) != self.ep:
            raise ModelingError("local_bank_routing_rank_rows_must_match_ep")
        if not 0 <= self.representative_rank < self.ep:
            raise ModelingError("local_bank_routing_representative_rank_out_of_range")
        if any(type(value) is not int or value < 0 for value in self.expert_rows):
            raise ModelingError("local_bank_routing_global_rows_must_be_nonnegative_integers")
        if any(type(value) is not int or value < 0 for value in self.local_expert_rows):
            raise ModelingError("local_bank_routing_local_rows_must_be_nonnegative_integers")
        start = self.representative_rank * bank
        if physical_rows[start:start + bank] != self.local_expert_rows:
            raise ModelingError("local_bank_routing_local_rows_must_be_global_bank_slice")
        if tuple(sum(physical_rows[rank * bank:(rank + 1) * bank])
                 for rank in range(self.ep)) != tuple(self.rank_rows):
            raise ModelingError("local_bank_routing_rank_rows_must_match_global_ledger")

    def to_dict(self) -> _RoutingRecord:
        payload = self.parent.to_dict() if self.parent is not None else {}
        active = [value for value in self.local_expert_rows if value > 0]
        physical_ids = self.representative_expert_ids
        local_weight_ids = self.local_weight_expert_ids
        explicit = self.basis == EXPLICIT_TOKEN_ROUTING
        payload.update(
            basis=self.basis,
            expert_placement="contiguous_ep",
            expert_rows_basis=("explicit_token_route" if explicit
                               else "global_expert_ledger"),
            local_expert_rows_basis=("explicit_physical_bank" if explicit
                                     else "contiguous_ep_bank"),
            physical_expert_ids_basis="global_expert_id",
            expert_rows=self.expert_rows,
            global_expert_rows=self.expert_rows,
            local_expert_rows=self.local_expert_rows,
            rank_assignment_rows=self.rank_rows,
            representative_expert_ids=physical_ids,
            local_weight_expert_ids=local_weight_ids,
            representative_rank=self.representative_rank,
            represented_ep_ranks=((self.representative_rank,) if explicit
                                  else tuple(range(self.ep))),
            rank_timing_assumption=("explicit_physical_rank" if explicit
                                    else "heaviest_contiguous_bank_upper_bound"),
            row_classes=tuple(sorted(Counter(self.local_expert_rows).items())),
            matrix_groups=self.active,
            rows_per_active_expert=(
                active[0] if active and len(set(active)) == 1 else None),
            source_partitions=1,
            communication_assumption="none_local_expert_bank_filtering",
        )
        payload["token_identities"] = (
            "declared" if self.topk_ids is not None else "not_declared")
        if self.topk_ids is not None:
            payload["topk_ids"] = self.topk_ids
        if self.slot_ledger is not None:
            payload["expert_slot_map"] = self.slot_ledger.expert_slot_map
            payload["physical_slot_rows"] = self.slot_ledger.slot_rows
            payload["physical_topk_ids"] = self.slot_ledger.physical_topk_ids
        return payload


@dataclass(frozen=True, slots=True)
class LocalCallerInput:
    """Valid local rows, active experts and the contiguous-bank metadata."""

    local_rows: float
    active: float
    routing_realization: _RoutingLedger | LocalBankRouting | None
    caller: LocalExpertReduce
    basis: str
    expert_rows: tuple[float, ...]
    bank_rows: tuple[float, ...]
    rank_rows: tuple[float, ...]
    rank: int

    @property
    def routing_metadata(self) -> _LocalRoutingFields:
        """Project bank geometry for the caller's existing output format."""
        explicit = self.basis == EXPLICIT_TOKEN_ROUTING
        fields: _RoutingRecord = {
            "moe_caller": LOCAL_EXPERT_REDUCE,
            "moe_caller_branch": "allgather_dp1_ep_tp",
            "local_expert_bank_filtering": True,
            "local_expert_bank_size": self.caller.local_bank,
            "expert_placement": "contiguous_ep",
            "exchange": "none",
            "source_partitions": self.caller.source_partitions,
            "allocated_routing_rows": self.caller.allocated_rows,
            "activation_capacity_rows": self.caller.allocated_rows,
            "routing_weighting": "router_weights_masked_for_nonlocal_experts",
            "payload_read_basis": "defined_valid_local_payload_slots",
            "rank_assignment_rows": self.rank_rows,
            "local_expert_rows": self.bank_rows,
            "representative_rank": self.rank,
            "representative_expert_ids": tuple(
                range(self.rank * self.caller.local_bank, (self.rank + 1) * self.caller.local_bank)),
            "represented_ep_ranks": ((self.rank,) if explicit
                                     else tuple(range(self.caller.ep))),
            "rank_timing_assumption": ("explicit_physical_rank" if explicit
                                       else "heaviest_contiguous_bank_upper_bound"),
            "expert_rows_basis": ("explicit_token_route" if explicit
                                  else "global_expert_ledger"),
            "local_expert_rows_basis": ("explicit_physical_bank" if explicit
                                        else "contiguous_ep_bank"),
        }
        if self.routing_realization is None:
            # Expected fractions are not an observed or invented histogram.
            fields.update(
                routing_basis="probability_moments",
                expected_rows=self.local_rows,
                expected_active_experts=self.active,
                valid_local_rows=self.local_rows,
                expected_expert_rows=self.expert_rows,
                histogram_counts=None,
            )
        else:
            fields.update(
                routing_basis=self.basis,
                routing_realization=self.routing_realization.to_dict(),
                valid_local_rows=self.local_rows,
                active_local_experts=self.active,
                histogram_counts=self.bank_rows,
                global_expert_rows=self.expert_rows,
            )
        if self.caller.full_buffer_grouped:
            # The eager router allocates q*top_k slots, but the native grouped
            # GEMM consumes only the local bank's group-list rows. Keep the
            # active matrix rows and the larger allocation as separate facts;
            # never turn rank totals or the allocation into per-expert counts.
            fields.update(
                grouped_gemm_rows=_FULL_EAGER_GROUPED,
                matrix_active_rows=self.local_rows,
                matrix_capacity_rows=self.caller.allocated_rows,
                matrix_capacity_basis="eager_routing_allocation_not_activated_rows",
            )
        return tuple(fields.items())


@dataclass(frozen=True, slots=True)
class LocalExpertReduce:
    """Replicated full-token input filtered by one local contiguous expert bank."""

    tokens: int
    top_k: int
    experts: int
    ep: int
    source_partitions: int = 1
    exchange: bool = False
    reduce_after_join: bool = True
    #: W8A8 eager allocation is a witness; matrix m stays the local bank rows.
    full_buffer_grouped: bool = False
    #: Exact count of tokens whose slot-0 top-k expert belongs to this local bank.
    slot0_active_tokens: int | None = None
    slot_plan: _ExpertSlotLayout | None = None

    def __post_init__(self) -> None:
        if self.ep < 1 or self.experts % self.ep:
            raise ModelingError("local_expert_reduce_requires_divisible_expert_banks")

    @property
    def allocated_rows(self) -> int:
        # Eager MoeInitRoutingV3 allocates q*top_k rows before local filtering.
        return self.tokens * self.top_k

    @property
    def local_bank(self) -> int:
        return len(self.slot_plan.expert_ids_by_rank[0]) if self.slot_plan else self.experts // self.ep

    def activation_rows(self) -> int:
        # Native SwiGlu consumes the complete allocated output buffer, including
        # local-bank slots that received no valid assignment.
        return self.allocated_rows

    def prepare(
        self, routing: RoutingPolicy, model: ModelSpec, layer: LayerPlan, parallel: ParallelSpec,
        tokens: int, realization: _RoutingLedger | None, *, runtime: Software | None = None,
    ) -> LocalCallerInput:
        bank = self.local_bank
        route = realization.local_routing_inputs() if realization is not None else LocalRoutingInputs()
        if self.slot_plan is not None:
            if realization is None:
                expected, probabilities = routing.expert_moments(model, layer, tokens)
                expected, _ = _apply_zero_expert_share(
                    expected, probabilities, tokens, _zero_expert_count(layer, model),
                )
                rows = _integer_expert_counts(expected, round(math.fsum(expected)))
            else:
                rows = tuple(realization.expert_rows)
            ledger = eplb_slot_ledger(
                self.slot_plan, rows, topk_ids=route.topk_ids, source_owners=route.source_owners,
            )
            rank_rows = ledger.rank_rows
            rank = route.rank
            if rank is None:
                rank = max(range(self.ep), key=rank_rows.__getitem__)
            projected = LocalBankRouting(
                rows, ledger.slot_rows[rank], rank_rows, rank,
                realization.basis if realization is not None else "integer_eplb_projection", self.ep,
                realization, route.topk_ids, ledger,
            )
            return LocalCallerInput(
                projected.rows, projected.active, projected, self, projected.basis,
                rows, projected.local_expert_rows, rank_rows, rank,
            )
        if realization is None:
            if not isinstance(routing, RoutingPolicy):
                raise ModelingError("local_expert_reduce_requires_expert_moment_policy")
            expert_rows, expert_active = routing.expert_moments(model, layer, tokens)
            if len(expert_rows) != self.experts or len(expert_active) != self.experts:
                raise ModelingError("local_expert_reduce_expert_moment_width_mismatch")
            zero_experts = _zero_expert_count(layer, model)
            expert_rows, expert_active = _apply_zero_expert_share(
                expert_rows, expert_active, tokens, zero_experts,
            )
            moment_rank_rows = tuple(math.fsum(expert_rows[rank * bank:(rank + 1) * bank])
                              for rank in range(self.ep))
            representative = max(range(self.ep), key=moment_rank_rows.__getitem__)
            bank_rows = tuple(expert_rows[representative * bank:(representative + 1) * bank])
            bank_active = tuple(
                expert_active[representative * bank:(representative + 1) * bank])
            if tokens > 0 and self.ep > 1:
                local_slot_probs = tuple(
                    min(1.0, max(0.0, value / float(tokens))) for value in bank_rows
                )
                local_rows, active = _straggler_rank_moments(
                    tokens=tokens,
                    top_k=int(layer.top_k),
                    num_experts=self.experts,
                    ep=self.ep,
                    total_rows=math.fsum(expert_rows),
                    total_active=math.fsum(expert_active),
                    mean_rows=moment_rank_rows[representative],
                    local_active=bank_active,
                    local_expert_count=len(bank_active),
                    pool_experts=self.experts + zero_experts,
                    local_slot_probs=local_slot_probs,
                )
            else:
                local_rows = moment_rank_rows[representative]
                active = math.fsum(bank_active)
            if self.allocated_rows > 0 and local_rows <= 0:
                raise ModelingError("local_expert_reduce_requires_nonempty_representative_bank")
            return LocalCallerInput(
                local_rows, active, None, self, "probability_moments",
                tuple(expert_rows), bank_rows, moment_rank_rows, representative,
            )
        rows = realization.expert_rows
        if len(rows) != self.experts:
            raise ModelingError("local_expert_reduce_explicit_ledger_must_match_all_experts")
        if any(type(value) is not int or value < 0 for value in rows):
            raise ModelingError("local_expert_reduce_explicit_ledger_requires_nonnegative_integers")
        assigned_rows = sum(rows) + route.shortcut_rows
        if assigned_rows != self.allocated_rows:
            raise ModelingError("local_expert_reduce_explicit_ledger_must_conserve_topk_assignments")
        topk_ids = route.topk_ids
        if topk_ids is not None and len(topk_ids) != self.tokens:
            raise ModelingError("local_expert_reduce_topk_ids_must_match_tokens")
        rank_rows = tuple(sum(rows[rank * bank:(rank + 1) * bank])
                          for rank in range(self.ep))
        if realization.basis == EXPLICIT_TOKEN_ROUTING:
            # The explicit ledger was bound to this physical rank; its bank is
            # the actual work, not the heaviest bank of a statistical bound.
            explicit_rank = route.rank
            if type(explicit_rank) is not int or not 0 <= explicit_rank < self.ep:
                raise ModelingError(
                    "local_expert_reduce_explicit_representative_rank_invalid")
            representative = explicit_rank
        else:
            representative = max(range(self.ep), key=rank_rows.__getitem__)
        bank_rows = rows[representative * bank:(representative + 1) * bank]
        local_rows = sum(bank_rows)
        active = sum(value > 0 for value in bank_rows)
        explicit = realization.basis == EXPLICIT_TOKEN_ROUTING
        if not explicit and self.allocated_rows > 0 and local_rows <= 0:
            raise ModelingError("local_expert_reduce_requires_nonempty_representative_bank")
        projected = LocalBankRouting(
            expert_rows=rows, local_expert_rows=bank_rows, rank_rows=rank_rows,
            representative_rank=representative, basis=realization.basis,
            ep=self.ep, parent=realization, topk_ids=topk_ids)
        return LocalCallerInput(
            local_rows, active, projected, self, realization.basis,
            rows, bank_rows, rank_rows, representative,
        )

    def pack_work(
        self, *, rows: int, latent: int, local_rows: float, weight_bytes: int, act_bytes: float,
    ) -> tuple[float, float, int]:
        allocation = self.allocated_rows
        bank = self.local_bank
        read = (rows * latent * act_bytes + allocation * (2 * _ROUTING_INDEX_BYTES + weight_bytes)
                + bank * _RAW_EXPERT_COUNT_BYTES)
        write = (local_rows * latent * act_bytes + allocation * _ROUTING_INDEX_BYTES
                 + allocation * weight_bytes + bank * (_RAW_EXPERT_COUNT_BYTES + _CAST_EXPERT_COUNT_BYTES))
        return read, write, 2 * allocation + bank

    def unpack_work(
        self, *, tokens: int, latent: int, local_rows: float, weight_bytes: int, act_bytes: float,
    ) -> tuple[float, float, float]:
        return kernel_moe_token_unpermute_work(
            tokens=tokens,
            top_k=self.top_k,
            latent=latent,
            local_rows=local_rows,
            weight_bytes=weight_bytes,
            act_bytes=act_bytes,
            allocated_rows=self.allocated_rows,
            slot0_active_tokens=self.slot0_active_tokens,
            include_inverse_index=True,
        )

    def tag_activation_logical(self, node: LogicalOpNode, local_rows: float) -> LogicalOpNode:
        """Attach local-expert-reduce caller metadata onto one pure SSA activation node."""
        execution = node.execution
        return replace(node, execution=replace(
            execution, lowering=replace(execution.lowering, caller=Slot.of(LOCAL_EXPERT_REDUCE)),
            token_work=replace(execution.token_work, expected_rows=Slot.of(local_rows)),
            kernels=Slot.of(replace(
                execution.kernels.value_or(KernelExecutionDeclarations()),
                full_allocation_shape=Slot.of((self.allocated_rows, *node_primary_shape(node)[1:])),
            )),
        ))

    def tag_reduce_logical(self, node: LogicalOpNode) -> LogicalOpNode:
        """Attach local-expert-reduce caller metadata onto one pure SSA reduction node."""
        return replace(node, execution=replace(
            node.execution, lowering=replace(node.execution.lowering, caller=Slot.of(LOCAL_EXPERT_REDUCE)),
        ))


@dataclass(frozen=True, slots=True)
class AllGatherExpertCaller(LocalExpertReduce):
    """AllGather already owns token exchange; each rank filters its expert bank."""

    def _gathered_input(self, realization: SourceForceEplb | ExplicitTokenRouting) -> LocalCallerInput:
        return LocalCallerInput(
            realization.rows, realization.active, realization, self, realization.basis,
            realization.expert_rows, realization.local_expert_rows,
            realization.rank_assignment_rows, realization.representative_rank,
        )

    def prepare(
        self, routing: RoutingPolicy, model: ModelSpec, layer: LayerPlan, parallel: ParallelSpec,
        tokens: int, realization: _RoutingLedger | None, *, runtime: Software | None = None,
    ) -> LocalCallerInput:
        if isinstance(realization, (SourceForceEplb, ExplicitTokenRouting)):
            return self._gathered_input(realization)
        return super(AllGatherExpertCaller, self).prepare(
            routing, model, layer, parallel, tokens, realization, runtime=runtime,
        )

    def tag_activation_logical(self, node: LogicalOpNode, local_rows: float) -> LogicalOpNode:
        """Narrow an AllGather-backed activation node to its valid local rows via pure SSA."""
        allocated, width = node_primary_shape(node)
        rows = math.ceil(local_rows)
        if not allocated or rows == allocated:
            return node
        ratio = local_rows / allocated
        scale, scale_bytes = node.quant.activation_scale_shape, node.quant.activation_scale_bytes
        dtype_code = node_primary_dtype(node)
        builder = LogicalGraphBuilder(
            layer_idx=node.layer_idx, role=node.role, stage=node.stage, requests=node.requests,
        )
        src_val = builder.input(
            "x", (allocated, width), dtype_code,
            producer=NodeId(node.data_deps[0]) if node.data_deps else None,
        )
        narrowed = builder.narrow(src_val, axis=0, start=0, length=rows)
        builder.native_vector(
            ((PortName("x"), narrowed),), family=OpFamilyId(node.semantic_kind),
            output_dtype=Slot.of(dtype_code), name=node.op_id,
            accepts_strided=True, stream=node.stream, capture=node.capture,
        )
        (emitted,) = builder.emit_logical_nodes(stage=node.stage, requests=node.requests)
        ports = replace(
            emitted.ports, input_bindings=node.ports.input_bindings, control_edges=node.ports.control_edges,
            activation_producer=node.ports.activation_producer, payload_producer=node.ports.payload_producer,
            primary_output=node.ports.primary_output,
            output_layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of((rows, width))))
            if node.ports.output_layout.present else EMPTY_SLOT,
            tensor_inputs=node.ports.tensor_inputs or emitted.ports.tensor_inputs,
            tensor_outputs=emitted.ports.tensor_outputs if node.ports.tensor_outputs else (),
            affine_realizations=node.ports.affine_realizations,
        )
        return replace(
            emitted, data_deps=node.data_deps, logical_outputs=(emitted.logical_outputs[0], *node.logical_outputs[1:]),
            source_boundary=node.source_boundary, ports=ports, sharding=node.sharding,
            execution=node.execution, semantics=node.semantics, provenance=node.provenance,
            quant=replace(
                node.quant,
                activation_scale_shape=Slot.of((rows, *scale.value[1:])) if scale.present else scale,
                activation_scale_bytes=Slot.of(scale_bytes.value * ratio) if scale_bytes.present else scale_bytes,
            ),
        )

    def tag_reduce_logical(self, node: LogicalOpNode) -> LogicalOpNode:
        return node


def select(
    runtime: Software | None, plan: LayerPlan, parallel: ParallelSpec, model: ModelSpec, tokens: int, *,
    global_tokens: int | None = None, sequence_plan: SequenceParallelPlan | None = None,
    routing_realization: _RoutingLedger | None = None,
) -> LocalExpertReduce:
    if runtime is None or runtime.moe_recipe != LOCAL_EXPERT_REDUCE:
        raise ModelingError("local_expert_reduce_requires_explicit_moe_recipe")
    kernels = runtime.kernels
    if "moe_transport" in kernels:
        raise ModelingError("local_expert_reduce_rejects_transport_declaration")
    if "moe_token_partition" in kernels:
        raise ModelingError("local_expert_reduce_rejects_token_partition_declaration")
    if "native_moe_protocol" in kernels:
        raise ModelingError("local_expert_reduce_rejects_native_mc2_declaration")
    sp = kernels.get("sequence_parallel")
    if sp is not None:
        layout = sp.get("shared_expert_layout") if isinstance(sp, dict) else None
        if layout not in (None, "tp_sharded", "TENSOR_PARALLEL"):
            raise ModelingError("local_expert_reduce_rejects_shared_expert_data_parallel_layout")
        raise ModelingError("local_expert_reduce_rejects_sequence_parallel_declaration")
    if runtime.engine_feature_essence.present and runtime.engine_feature_essence.value.expert_placement.shared_expert_dp:
        raise ModelingError("local_expert_reduce_rejects_shared_expert_data_parallel_layout")
    sharding = runtime.sharding_overrides
    if sharding.enable_shared_expert_dp:
        raise ModelingError("local_expert_reduce_rejects_shared_expert_data_parallel_layout")
    layouts = ("tp_sharded", "tensor_parallel", "TENSOR_PARALLEL")
    for layout_field in (sharding.shared_expert_layout, sharding.shared_expert_parallel_mode):
        if layout_field and layout_field not in layouts:
            raise ModelingError("local_expert_reduce_rejects_shared_expert_data_parallel_layout")
    if sharding.moe_dispatch_quantization:
        raise ModelingError("local_expert_reduce_rejects_dispatch_transport_metadata")
    grouped_rows_slot = sharding.moe_grouped_gemm_rows
    if parallel.dp != 1:
        raise ModelingError(f"local_expert_reduce_requires_dp1:{parallel.dp}")
    if parallel.ep < 2 or parallel.ep != parallel.tp:
        raise ModelingError(f"local_expert_reduce_requires_ep_equals_tp:{parallel.ep}!={parallel.tp}")
    if parallel.etp != 1:
        raise ModelingError(f"local_expert_reduce_requires_etp1:{parallel.etp}")
    if plan.num_experts % parallel.ep:
        raise ModelingError(f"local_expert_reduce_requires_divisible_expert_banks:{plan.num_experts}%{parallel.ep}")
    # CP and PCP shard context/prompt tokens across collectives not emitted by this caller.
    if parallel.cp != 1 or parallel.pcp != 1 or parallel.pp < 1:
        raise ModelingError(f"local_expert_reduce_requires_cp_pcp1:{parallel.cp},{parallel.pcp}")
    if sequence_plan is not None:
        raise ModelingError("local_expert_reduce_rejects_sequence_parallel")
    if plan.expert_latent_size not in (0, None, model.hidden_size):
        raise ModelingError("local_expert_reduce_rejects_routed_output_transform")
    if global_tokens not in (None, tokens):
        raise ModelingError("local_expert_reduce_requires_replicated_dp1_tokens")
    path = _expert_path(model, plan)
    # The full grouped-matmul buffer is an explicit W8A8 witness. A float
    # caller that does not declare it keeps the heaviest contiguous bank.
    full_buffer = (
        path == "w8a8"
        and grouped_rows_slot.present and grouped_rows_slot.value == _FULL_EAGER_GROUPED
    )
    slots = _resolve_slot_plan(model, plan, parallel, runtime) if eplb_slots_active(parallel, runtime) else None
    policy = LocalExpertReduce(tokens=tokens, top_k=plan.top_k,
                               experts=plan.num_experts, ep=parallel.ep,
                               full_buffer_grouped=full_buffer, slot_plan=slots)
    if routing_realization is not None:
        route = routing_realization.local_routing_inputs()
        basis = routing_realization.basis
        if basis == "source_force_eplb_masked_integer_counts":
            raise ModelingError("local_expert_reduce_rejects_source_force_eplb_assignments")
        if basis not in _DECLARED_LEDGER_BASES:
            raise ModelingError("local_expert_reduce_requires_declared_integer_ledger")
        if basis == EXPLICIT_TOKEN_ROUTING and slots is None:
            # The local-expert-reduce caller consumes one contiguous weight
            # bank. An exact route may carry arbitrary source owners, but its
            # logical->physical placement must still be that same bank order;
            # a non-contiguous map belongs to the grouped/exchange path.
            bank = plan.num_experts // parallel.ep
            expected = tuple((rank, slot) for rank in range(parallel.ep)
                             for slot in range(bank))
            if not isinstance(routing_realization, ExplicitTokenRouting) or routing_realization.expert_placement != expected:
                raise ModelingError(
                    "local_expert_reduce_requires_contiguous_physical_bank")
        rows = routing_realization.expert_rows
        if (len(rows) != plan.num_experts
                or any(type(row) is not int or row < 0 for row in rows)):
            raise ModelingError("local_expert_reduce_explicit_ledger_must_match_all_experts")
        assigned_rows = sum(rows) + route.shortcut_rows
        if assigned_rows != policy.allocated_rows:
            raise ModelingError("local_expert_reduce_explicit_ledger_must_conserve_topk_assignments")
        declared_tokens = route.tokens
        if declared_tokens is not None and declared_tokens != tokens:
            raise ModelingError("local_expert_reduce_realization_tokens_must_match_source_rows")
        topk_ids = route.topk_ids
        if topk_ids is not None and len(topk_ids) != tokens:
            raise ModelingError("local_expert_reduce_topk_ids_must_match_tokens")
        if route.ep is not None and route.ep != parallel.ep:
            raise ModelingError("local_expert_reduce_realization_ep_must_match_parallel_ep")
        if topk_ids is not None and slots is not None:
            ledger = eplb_slot_ledger(
                slots, rows, topk_ids=topk_ids,
                source_owners=route.source_owners,
            )
            rank_rows = ledger.rank_rows
            rep = route.rank
            if rep is None:
                rep = max(range(parallel.ep), key=rank_rows.__getitem__)
            low, high = rep * policy.local_bank, (rep + 1) * policy.local_bank
            physical_ids = ledger.physical_topk_ids
            if physical_ids is None:
                raise ModelingError("local_expert_reduce_requires_physical_topk_ids")
            policy = replace(policy, slot0_active_tokens=sum(
                bool(ids) and low <= ids[0] < high for ids in physical_ids
            ))
        elif topk_ids is not None:
            bank = plan.num_experts // parallel.ep
            if basis == EXPLICIT_TOKEN_ROUTING:
                rep = route.rank
                if type(rep) is not int or not 0 <= rep < parallel.ep:
                    return policy
            else:
                rank_totals = tuple(
                    sum(rows[rank * bank:(rank + 1) * bank]) for rank in range(parallel.ep)
                )
                rep = max(range(parallel.ep), key=rank_totals.__getitem__)
            lo, hi = rep * bank, (rep + 1) * bank
            slot0_active = sum(1 for slots in topk_ids if slots and lo <= int(slots[0]) < hi)
            policy = replace(policy, slot0_active_tokens=slot0_active)
    return policy
