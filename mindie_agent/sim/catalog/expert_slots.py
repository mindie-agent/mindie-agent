# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Physical redundant-expert slots and runtime-copy weight terms.

[Role]
  Model ``redundant_experts_per_rank=R`` as extra resident physical slots on
  each EP owner while preserving the logical expert population.  Base slots and
  extra runtime copies get exact per-rank shapes, quantization and ETP rules.

[Invariants]
  * Logical experts remain ``E``; only physical residency grows.
  * ``R <= E - base_owned_experts[rank]`` under the distinct-extra policy, and
    an EP1 rank that already owns every expert cannot add a distinct nonlocal
    expert.
  * Extra terms are ``source_owned=False`` runtime copies; counts are not
    divided by EP again.
  * The pre-existing explicit EPLB cohort-total vector is not reinterpreted as
    per-rank R and its surcharge is not added a second time.

[Timeouts & Locks]
  Pure rank/slot arithmetic; no I/O or locks.

[Side-Effect Policy]
  Returns immutable records.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

from mindie_agent.sim.ir.total_values import JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import is_wire_null, wire_array, wire_integer
from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
from mindie_agent.sim.schema.parallel import ParallelSpec

if TYPE_CHECKING:
    from .weight_terms import WeightTerm

_EMPTY_ROUTING: Mapping[str, JsonValue] = MappingProxyType({})

ZERO = 0
ONE = 1
POLICY_BALANCED = "balanced_expectation"
POLICY_EXPLICIT = "explicit"
POLICIES = frozenset({POLICY_BALANCED, POLICY_EXPLICIT})
SCOPE_ALL = "all"
SCOPE_TARGET = "target"
SCOPES = frozenset({SCOPE_ALL, SCOPE_TARGET})
ROUTED_TERMS = frozenset({"expert_gate", "expert_up", "expert_down",
                          "draft_expert_gate", "draft_expert_up",
                          "draft_expert_down"})


@dataclass(frozen=True)
class ExpertSlotPlan:
    logical_experts: int
    base_slots_by_rank: tuple[int, ...]
    redundant_slots_by_rank: tuple[int, ...]
    expert_ids_by_rank: tuple[tuple[int, ...], ...]
    policy: str
    base_expert_ids_by_rank: tuple[tuple[int, ...], ...] = ()
    redundant_expert_ids_by_rank: tuple[tuple[int, ...], ...] = ()

    @property
    def ranks(self) -> int:
        return len(self.base_slots_by_rank)

    def copies_per_expert(self) -> dict[int, int]:
        copies: dict[int, int] = {}
        for ids in self.expert_ids_by_rank:
            for expert in ids:
                copies[int(expert)] = copies.get(int(expert), ZERO) + ONE
        return copies

    def replica_rank(self, expert: int, source_ep_rank: int, token_row: int) -> int:
        """Select an owner with the rank-aware EPLB replica rotation."""
        owners = tuple(
            rank for rank, ids in enumerate(self.expert_ids_by_rank) for slot in ids if slot == expert
        )
        return owners[(token_row + source_ep_rank + expert) % len(owners)]

    def split_expert_ids(self, ep_rank: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Return exact ``(base_ids, redundant_ids)`` for ``ep_rank``."""
        if (self.base_expert_ids_by_rank
                and len(self.base_expert_ids_by_rank) == self.ranks
                and len(self.redundant_expert_ids_by_rank) == self.ranks):
            return (
                self.base_expert_ids_by_rank[ep_rank],
                self.redundant_expert_ids_by_rank[ep_rank],
            )
        base_count = int(self.base_slots_by_rank[ep_rank])
        ids = self.expert_ids_by_rank[ep_rank]
        return ids[:base_count], ids[base_count:]


def _base_layout(parallel: ParallelSpec, experts: int, *, padded: bool = False) -> tuple[int, ...]:
    ep = max(ONE, int(parallel.ep))
    if experts <= ZERO:
        raise ModelingError("expert_slot_plan_requires_routed_experts")
    if padded:
        # EPLB convention when redundancy is active: uniform ceil(E/EP) base
        # slots per rank so global placement forms a rectangular [EP, slots] map.
        base = (experts + ep - ONE) // ep
        return tuple(base for _ in range(ep))
    # Non-EPLB linear placement (vllm-ascend determine_expert_map): exact
    # quotient/remainder E // EP + (rank < E % EP) with zero padding duplicates.
    quotient, remainder = divmod(int(experts), ep)
    return tuple(quotient + (ONE if rank < remainder else ZERO) for rank in range(ep))


def _base_ids(rank: int, base: int, experts: int, ep: int, *, padded: bool = False) -> list[int]:
    """Logical ids for one rank's contiguous base slot range."""
    if padded:
        start = int(rank) * int(base)
        return [int((start + offset) % experts) for offset in range(int(base))]
    quotient, remainder = divmod(int(experts), max(ONE, int(ep)))
    start = int(rank) * quotient + min(int(rank), remainder)
    return [int(start + offset) for offset in range(int(base))]


def expert_slot_plan(
    layer: LayerPlan, parallel: ParallelSpec, *, routing: Mapping[str, JsonValue] = _EMPTY_ROUTING,
) -> ExpertSlotPlan:
    """Resolve base and extra physical slots for one routed MoE layer."""
    experts = layer.num_experts
    ep = max(ONE, int(parallel.ep))
    policy = str(routing.get("expert_slot_policy", POLICY_BALANCED))
    if policy not in POLICIES:
        raise ModelingError(f"expert_slot_policy_unsupported:{policy}")
    extra_total = parallel.redundant_experts_per_rank
    if extra_total < ZERO:
        raise ModelingError("redundant_experts_per_rank_invalid")
    padded_base = extra_total > ZERO
    base = _base_layout(parallel, experts, padded=padded_base)
    if policy == POLICY_EXPLICIT:
        raw = routing.get("expert_slot_map", JsonNull.NULL)
        if not isinstance(raw, dict):
            raise ModelingError("explicit_expert_slot_policy_requires_map")
        rows = raw.get(str(layer.index), JsonNull.NULL)
        if is_wire_null(rows):
            raise ModelingError(f"explicit_expert_slot_map_missing_layer:{layer.index}")
        groups = wire_array(rows, "explicit_expert_slot_map_rank_count_mismatch")
        if len(groups) != ep:
            raise ModelingError("explicit_expert_slot_map_rank_count_mismatch")
        ids_by_rank = tuple(
            tuple(sorted({
                wire_integer(expert, "explicit_expert_slot_map_expert_invalid")
                for expert in wire_array(group, "explicit_expert_slot_map_group_invalid")
            }))
            for group in groups
        )
        redundant = tuple(len(ids) - base[rank] for rank, ids in enumerate(ids_by_rank))
        if any(value != extra_total for value in redundant):
            raise ModelingError("explicit_expert_slot_map_redundant_count_mismatch")
        base_ids_by_rank: list[tuple[int, ...]] = []
        redundant_ids_by_rank: list[tuple[int, ...]] = []
        for rank, ids in enumerate(ids_by_rank):
            if any(expert < ZERO or expert >= experts for expert in ids):
                raise ModelingError("explicit_expert_slot_map_expert_unknown")
            expected_base = set(_base_ids(rank, base[rank], experts, ep, padded=padded_base))
            if not expected_base <= set(ids):
                raise ModelingError("explicit_expert_slot_map_base_slot_missing")
            base_ids_by_rank.append(tuple(sorted(expected_base)))
            redundant_ids_by_rank.append(tuple(eid for eid in ids if eid not in expected_base))
        return ExpertSlotPlan(
            experts, base, redundant, ids_by_rank, policy,
            tuple(base_ids_by_rank), tuple(redundant_ids_by_rank),
        )
    if not extra_total:
        base_ids = tuple(tuple(_base_ids(rank, count, experts, ep)) for rank, count in enumerate(base))
        return ExpertSlotPlan(experts, base, (0,) * ep, base_ids, policy, base_ids, ((),) * ep)

    # Checkpoint experts occupy the first E physical slots. Redundancy appends
    # the first logical experts in ascending order before slicing the EP ranks.
    slots_per_rank = base[0] + extra_total
    primary_ids: list[tuple[int, ...]] = []
    redundant_ids: list[tuple[int, ...]] = []
    for rank in range(ep):
        start, end = rank * slots_per_rank, (rank + 1) * slots_per_rank
        primary_ids.append(tuple(range(start, min(end, experts))))
        redundant_ids.append(tuple(slot % experts for slot in range(max(start, experts), end)))
    rank_ids = tuple(primary + copies for primary, copies in zip(primary_ids, redundant_ids, strict=True))
    return ExpertSlotPlan(
        experts, tuple(map(len, primary_ids)), tuple(map(len, redundant_ids)), rank_ids, policy,
        tuple(primary_ids), tuple(redundant_ids),
    )


def routed_expert_weight_terms(
    terms: Sequence[WeightTerm], slots: ExpertSlotPlan, *, ep_rank: int,
) -> tuple[WeightTerm, ...]:
    """Attach resolved base counts, exact expert IDs and runtime-copy terms."""
    if ep_rank < ZERO or ep_rank >= slots.ranks:
        raise ModelingError(f"expert_slot_ep_rank_invalid:{ep_rank}")
    base_count = int(slots.base_slots_by_rank[ep_rank])
    extra = int(slots.redundant_slots_by_rank[ep_rank])
    base_ids, extra_ids = slots.split_expert_ids(ep_rank)
    result: list[WeightTerm] = []
    for term in terms:
        if term.name in ROUTED_TERMS:
            result.append(replace(term, resident_count=Slot.of(base_count), expert_ids=base_ids))
            if extra > ZERO:
                result.append(replace(
                    term, name=f"{term.name}_redundant",
                    count=extra, resident_count=Slot.of(extra), expert_ids=extra_ids,
                    source_owned=False, placement_role="", placement_scope="target"))
        else:
            result.append(term)
    return tuple(result)


FUSED_MC2_DISABLED = 0
FUSED_MC2_DISPATCH_FFN_COMBINE = 1
FUSED_MC2_MEGAMOE_ROUTED = 2
FUSED_MC2_MEGAMOE_SHARED = 3
NGP18_REASON = "NGP#18:a5_w8a8_dynamic_megamoe_level3_unsupported"
SP_MOE_PIPELINE_REASON = "MX-03:sequence_parallel_moe_pipeline_unsupported"
_W8A8_DYNAMIC_RECIPES = frozenset({"w8a8", "w8a8_dynamic", "w8a8_int8", "w8a8c8"})
_MEGAMOE_EP_LIMIT = 64
_MEGAMOE_TOP_K_LIMIT = 16
_MEGAMOE_WIDTH_ALIGNMENT = 32
SUPPORTED_FUSED_MC2_LEVELS = frozenset({
    FUSED_MC2_DISABLED,
    FUSED_MC2_DISPATCH_FFN_COMBINE,
    FUSED_MC2_MEGAMOE_ROUTED,
    FUSED_MC2_MEGAMOE_SHARED,
})


def _normalize_arch_family(raw_arch: str) -> str:
    low = str(raw_arch or "").strip().lower()
    if low in {"a5", "arch35", "dav_3510"}:
        return "a5"
    if low in {"a3", "arch22"}:
        return "a3"
    if low in {"a2", "arch20"}:
        return "a2"
    return ""


def a5_w8a8_dynamic_level3(arch: str, level: int, quantization: str) -> bool:
    return (
        _normalize_arch_family(arch) == "a5" and level == FUSED_MC2_MEGAMOE_SHARED
        and quantization.strip().lower() in _W8A8_DYNAMIC_RECIPES
    )


def flashcomm1_pipeline_supported(pp: int, moe: bool, *, kda_with_hyper_connections: bool) -> bool:
    """Follow the dense SP patch and the GLM5Next MoE caller's PP guard."""
    return pp == 1 or (moe and not kda_with_hyper_connections)


def megamoe_routed_geometry_supported(model: ModelSpec, ep: int) -> bool:
    return (
        1 < ep <= _MEGAMOE_EP_LIMIT
        and model.num_experts > 0 and model.num_experts % ep == 0
        and 1 <= model.top_k <= _MEGAMOE_TOP_K_LIMIT
        and model.moe_intermediate_size > 0
        and model.hidden_size % _MEGAMOE_WIDTH_ALIGNMENT == 0
        and model.moe_intermediate_size % _MEGAMOE_WIDTH_ALIGNMENT == 0
    )


def _model_is_latent_moe(model: ModelSpec) -> bool:
    """Literal upstream ``routed_expert_hidden_size is not None`` + latent check."""
    for name, value in reversed(model.catalog_facts):
        if name == "routed_expert_hidden_size":
            if not is_wire_null(value):
                return True
            break
    return any(
        p.expert_latent_size > 0
        for p in model.layer_plans
        if p.ffn == "moe"
    )


def _shared_expert_fusion_block_reason(
    model: ModelSpec, *, tp: int = 1, enable_shared_expert_dp: bool = False,
) -> str:
    """Upstream ``ascend_config.py:1118-1145`` & ``shared_experts.py:216-253`` guards."""
    del tp, enable_shared_expert_dp
    if _model_is_latent_moe(model):
        return "latent_moe_routed_expert_hidden_size"
    moe_plans = [
        p for p in model.layer_plans
        if p.ffn == "moe"
    ]
    if not any(p.num_shared_experts > 0 for p in moe_plans):
        return "no_shared_expert"
    if any(p.shared_expert_gate for p in moe_plans):
        return "shared_expert_gate_unsupported"
    if any(
        p.swiglu_shared_limit
        not in {0.0, p.swiglu_limit}
        for p in moe_plans
    ):
        return "shared_activation_mismatch"
    from mindie_agent.sim.catalog.ops import effective_linear_method
    from mindie_agent.sim.catalog.quant import projection_quant

    if model.quant.present:
        model_quant = model.quant.value
        for p in moe_plans:
            if not p.num_shared_experts:
                continue
            lq = projection_quant(model_quant, p)
            r_method = effective_linear_method(lq, "routed_expert")
            s_method = effective_linear_method(lq, "shared_expert")
            if r_method in {"mx_fp4", "mx_fp8"} and s_method not in {"mx_fp4", "mx_fp8"}:
                return f"shared_expert_precision_mismatch:{r_method}:{s_method}"
            if r_method in {"w8a8", "w4a8"} and s_method not in {"w8a8", "w4a8"}:
                return f"shared_expert_precision_mismatch:{r_method}:{s_method}"
    return ""


def resolve_moe_route_policy(
    *,
    arch: str,
    model: ModelSpec,
    requested_fused_mc2: Slot[int],
    requested_mso: bool,
    tp: int = 1,
    enable_shared_expert_dp: bool = False,
    strict_level3: bool = False,
    mega_moe_requested: bool = False,
) -> JsonObject:
    """Resolve upstream-faithful ``enable_fused_mc2`` vs MSO mutex and level-3 legality."""
    if requested_fused_mc2.present:
        requested_level = requested_fused_mc2.value
        if isinstance(requested_level, bool) or requested_level not in SUPPORTED_FUSED_MC2_LEVELS:
            raise ModelingError(f"invalid_enable_fused_mc2:{requested_level!r}")
        raw_level = requested_level
    else:
        raw_level = None

    arch_norm = _normalize_arch_family(arch)
    fused_requested = (
        (raw_level is not None and raw_level > FUSED_MC2_DISABLED)
        or (raw_level is None and bool(mega_moe_requested) and arch_norm == "a3")
    )
    # Upstream ``ascend_config.py:936-941``: fused MC2 disables MSO unconditionally;
    # any later eligibility downgrade never re-enables MSO implicitly.
    effective_mso = False if fused_requested else bool(requested_mso)
    effective_level = raw_level
    shared_fusion = False
    disabled_reason = ""

    if raw_level == FUSED_MC2_DISPATCH_FFN_COMBINE:
        if arch_norm in {"a2", "a5"}:
            effective_level = FUSED_MC2_DISABLED
            disabled_reason = f"dispatch_ffn_combine_unsupported_on_{arch_norm}"
    elif raw_level == FUSED_MC2_MEGAMOE_ROUTED:
        if arch_norm == "a2":
            effective_level = FUSED_MC2_DISABLED
            disabled_reason = "megamoe_unsupported_on_a2"
    elif raw_level == FUSED_MC2_MEGAMOE_SHARED:
        if arch_norm == "a2":
            if strict_level3:
                raise ModelingError("enable_fused_mc2_level3_requires_a3_or_a5")
            effective_level = FUSED_MC2_DISABLED
            disabled_reason = "megamoe_shared_unsupported_on_a2"
        elif model.quant.present and a5_w8a8_dynamic_level3(arch_norm, raw_level, model.quant.value.name):
            raise ModelingError(NGP18_REASON)
        elif _model_is_latent_moe(model):
            if strict_level3:
                raise ModelingError("enable_fused_mc2_level3_unsupported_latent_moe")
            effective_level = FUSED_MC2_MEGAMOE_ROUTED
            disabled_reason = "latent_moe_routed_expert_hidden_size"
        else:
            block_reason = _shared_expert_fusion_block_reason(
                model, tp=tp, enable_shared_expert_dp=enable_shared_expert_dp,
            )
            if block_reason:
                effective_level = FUSED_MC2_MEGAMOE_ROUTED
                disabled_reason = block_reason
            else:
                effective_level = FUSED_MC2_MEGAMOE_SHARED
                shared_fusion = True

    return {
        "requested_enable_fused_mc2": raw_level if raw_level is not None else JsonNull.NULL,
        "effective_enable_fused_mc2": effective_level if effective_level is not None else JsonNull.NULL,
        "requested_multistream_overlap_shared_expert": bool(requested_mso),
        "effective_multistream_overlap_shared_expert": bool(effective_mso),
        "megamoe_shared_expert_fusion": bool(shared_fusion),
        "shared_fusion_disabled_reason": disabled_reason,
        "mutex_disabled_mso": bool(fused_requested and requested_mso),
    }
