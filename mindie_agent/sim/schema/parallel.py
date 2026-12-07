# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Primitive units and input parsing.

[Role] Common numerical contracts independent of device vendors.
[Invariants] Units and declared precision are explicit.
[Timeouts & Locks] Pure arithmetic and validation.
[Side-Effect Policy] No I/O or mutable global state.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, NewType, Protocol

from mindie_agent.contracts.ir.spine import LinearShardingRole
from mindie_agent.contracts.ir.types import MeshAxis as MeshAxis
from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.sim.ir.bindings import CanonicalValueEncoder
from mindie_agent.sim.ir.linear_sharding import EMPTY_LINEAR_SHARDING, LinearShardingPlan
from mindie_agent.sim.ir.linear_sharding import (
    AxisPartition as AxisPartition,
)
from mindie_agent.sim.ir.linear_sharding import (
    ReshardAction as ReshardAction,
)
from mindie_agent.sim.ir.linear_sharding import (
    TensorShardingSpec as TensorShardingSpec,
)
from mindie_agent.sim.ir.linear_sharding import (
    derive_reshard as derive_reshard,
)
from mindie_agent.sim.ir.logical_graph import ContextParallelPlan, ParallelTopology, derive_expert_tp
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.json_wire import JsonNull, JsonObject, JsonValue, literal_names, normalize_json, project_json
from mindie_agent.sim.schema.common import (
    ModelingError,
    _int,
    _mapping,
    _unknown,
)
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.overrides import Override
from mindie_agent.sim.schema.runtime_features import _feature_int

GlobalRank = NewType("GlobalRank", int)
ReplicaLocalRank = NewType("ReplicaLocalRank", int)
DieIndex = NewType("DieIndex", int)


@dataclass(frozen=True, slots=True)
class RankCoord:
    """Strong-typed multi-axis physical and logical rank coordinate."""

    global_rank: GlobalRank
    die_index: DieIndex
    replica: int
    stage: int
    local_rank: ReplicaLocalRank
    tp_lane: int
    pcp_lane: int
    dcp_lane: int
    ep_rank: int

def right_padded_sequence_parallel(*, enable_expert_parallel: bool = True) -> dict[str, str | bool]:
    """Declare the vLLM Ascend stage-entry layout with right padding to TP."""
    return {
        "implementation": "stack_sequence_parallel",
        "enable_expert_parallel": enable_expert_parallel,
        "padding": "right_to_tp",
        "attention_output": "separate_reduce_scatter",
        "shard_materialization": "view",
        "shared_expert_layout": "tp_sharded",
    }


def validate_right_padded_sequence_parallel(model: ModelSpec) -> None:
    if not model.layer_plans:
        raise ModelingError("sequence_parallel_requires_attn_residual_layer_plans")
    if any(layer.scope not in {"body", "draft"} for layer in model.layer_plans):
        raise ModelingError("sequence_parallel_requires_body_scope")


def factor_dcp_axes(cp: int, *, pcp: int, tp: int, dp: int) -> tuple[int, int, int]:
    """Canonical 3-axis DCP factorization ``(pcp_factor, tp_gather, dp_width)``."""
    cp = max(1, int(cp))
    if cp <= 1:
        return (1, 1, 1)
    pcp = max(1, int(pcp))
    tp = max(1, int(tp))
    pcp_factor = math.gcd(cp, pcp) if pcp > 1 else 1
    rem = cp // pcp_factor
    tp_gather = math.gcd(rem, tp)
    dp_width = rem // tp_gather
    return (pcp_factor, tp_gather, dp_width)


def local_query_heads(num_heads: int, tp: int) -> int:
    """Per-rank query heads; H must be divisible by TP (no padding)."""
    heads, width = int(num_heads), max(1, int(tp))
    if heads <= 0 or heads % width != 0:
        raise ModelingError(f"attention_query_heads_not_divisible:{heads}%{width}")
    return heads // width


def local_kv_heads(num_kv_heads: int, tp: int) -> int:
    """Per-rank KV heads with explicit replication when K < TP."""
    heads, width = int(num_kv_heads), max(1, int(tp))
    if heads <= 0:
        raise ModelingError(f"attention_kv_heads_invalid:{heads}")
    if heads >= width:
        if heads % width != 0:
            raise ModelingError(f"attention_kv_heads_not_divisible:{heads}%{width}")
        return heads // width
    if width % heads != 0:
        raise ModelingError(
            f"attention_kv_head_replication_indivisible:{width}%{heads}")
    return 1



_CP_PLAN_ALIASES: dict[str, ContextParallelPlan | Literal["auto"]] = {
    "auto": "auto",
    "": "auto",
    "dcp": "dcp",
    "decode_context_parallel": "dcp",
    "kv_context_shard_lse_merge": "dcp",
    "pcp": "pcp",
    "prefill_context_parallel": "pcp",
    "pcp_query_split_kv_gather": "pcp",
    "pcp_dcp": "pcp_dcp",
    "pcp+dcp": "pcp_dcp",
    "pcp_and_dcp": "pcp_dcp",
    "dcp+pcp": "pcp_dcp",
    "prefill_pcp_decode_dcp": "pcp_dcp",
    "pcp_prefill_dcp_decode": "pcp_dcp",
    "dsa_cp": "dsa_cp",
    "dsa-cp": "dsa_cp",
    "dsa_cp_query_token_sp": "dsa_cp",
    "dsa_cp_sp_full_kv": "dsa_cp",
    "none": "none",
}

#: Dual-phase plan: PCP owns the prefill query shard and K/V gather, DCP owns
#: the decode KV context shard and LSE merge.  The two degrees are orthogonal
#: (PCP is a rank axis, DCP reuses the TP group), so both can be enabled.
CP_PLAN_PCP_DCP: Literal["pcp_dcp"] = "pcp_dcp"
CP_PLAN_KINDS = ("none", "dcp", "pcp", "pcp_dcp", "dsa_cp")
#: Upstream vLLM / vLLM-Ascend axis spellings accepted beside the short names.
PARALLEL_AXIS_ALIASES = {
    "etp": "expert_tp",
    "tensor_parallel_size": "tp",
    "data_parallel_size": "dp",
    "pipeline_parallel_size": "pp",
    "expert_parallel_size": "ep",
    "decode_context_parallel_size": "cp",
    "prefill_context_parallel_size": "pcp",
}
#: Non-axis parallel switches accepted in the same mapping.
PARALLEL_SWITCHES = frozenset({
    "enable_expert_parallel", "prefill_cp_plan", "decode_cp_plan",
})
_PHASE_PLAN_ALIASES = {
    "": "", "none": "none", "auto": "auto",
    "pcp": "pcp", "prefill_context_parallel": "pcp",
    "dcp": "dcp", "decode_context_parallel": "dcp",
    "dsa_cp": "dsa_cp", "dsa-cp": "dsa_cp",
}

def _normalise_cp_plan(value: JsonValue, cp: int, pcp: int, tp: int) -> ContextParallelPlan:
    """Resolve and validate the declared plan name against the two degrees."""
    raw = str(value if value is not JsonNull.NULL else "auto").strip().lower()
    plan = _CP_PLAN_ALIASES.get(raw)
    if plan is None:
        raise ModelingError(f"cp_plan_unsupported:{raw}")
    if plan == "auto":
        # Both degrees declared: PCP owns prefill, DCP owns decode.  This is
        # the orthogonal dual-phase plan, not a conflict.
        if int(pcp) > 1 and int(cp) > 1:
            plan = CP_PLAN_PCP_DCP
        elif int(pcp) > 1:
            plan = "pcp"
        elif int(cp) > 1:
            plan = "dcp"
        else:
            plan = "none"
    if plan == "dsa_cp":
        # DSA-CP is query-token SP over the TP group; it is neither DCP nor
        # PCP, and both exclusions are reported with their own reason.
        if cp > 1:
            raise ModelingError("dsa_cp_query_token_sp_excludes_dcp")
        if pcp > 1:
            raise ModelingError("dsa_cp_query_token_sp_excludes_pcp")
        if tp <= 1:
            raise ModelingError("dsa_cp_query_token_sp_requires_tp")
        return plan
    if pcp > 1 and plan not in {"pcp", CP_PLAN_PCP_DCP}:
        raise ModelingError(f"pcp_requires_pcp_plan:{plan}")
    if pcp <= 1 and plan in {"pcp", CP_PLAN_PCP_DCP}:
        raise ModelingError("pcp_plan_requires_pcp")
    if cp > 1 and plan not in {"dcp", CP_PLAN_PCP_DCP}:
        raise ModelingError(f"cp_requires_dcp_plan:{plan}")
    if plan == "dcp" and cp <= 1:
        raise ModelingError("dcp_plan_requires_cp")
    if plan == CP_PLAN_PCP_DCP and cp <= 1:
        raise ModelingError("pcp_dcp_plan_requires_cp")
    return plan


_CP_PHASES = {
    "pcp": ("pcp", "none"),
    "dcp": ("none", "dcp"),
    CP_PLAN_PCP_DCP: ("pcp", "dcp"),
    "dsa_cp": ("dsa_cp", "none"),
    "none": ("none", "none"),
}


def _plan_from_phases(prefill: str, decode: str) -> str:
    pair = (prefill or "none", decode or "none")
    for plan, phases in _CP_PHASES.items():
        if phases == pair:
            return plan
    raise ModelingError(f"cp_phase_plans_unsupported:{prefill}+{decode}")


def _normalise_phase_plan(value: JsonValue, field: str) -> str:
    raw = str(value if value is not JsonNull.NULL else "").strip().lower()
    plan = _PHASE_PLAN_ALIASES.get(raw)
    if plan is None or plan == "auto":
        raise ModelingError(f"{field}_unsupported:{raw}")
    return plan


def _axis_int(raw: Mapping[str, JsonValue], name: str, alias: str, prefix: str) -> Override[int]:
    """One axis declared twice must agree."""
    direct = raw.get(name, JsonNull.NULL)
    aliased = raw.get(alias, JsonNull.NULL)
    if direct is not JsonNull.NULL and aliased is not JsonNull.NULL:
        if _int(direct, f"{prefix}.{name}_invalid", minimum=1) != _int(
            aliased, f"{prefix}.{alias}_invalid", minimum=1,
        ):
            raise ModelingError(f"{prefix}.{name}_conflict:{direct}!={aliased}")
    value = direct if direct is not JsonNull.NULL else aliased
    if value is JsonNull.NULL:
        return Override.unspecified()
    return Override.of(_int(value, f"{prefix}.{name}_invalid", minimum=1))


RankTable = tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class _ParallelSpecFields:
    dp: int
    tp: int
    ep: int
    pp: int
    cp: int
    pcp: int
    cp_plan: ContextParallelPlan
    expert_tp: Slot[int]
    expert_dp: Slot[int]
    pcp_lane_policy: str
    enable_dsa_cp: bool
    redundant_experts_per_rank: int
    linear_sharding: LinearShardingPlan
    external_dp: int
    rank_table: Slot[RankTable] = EMPTY_SLOT


@dataclass(frozen=True, slots=True, init=False, weakref_slot=True)
class ParallelSpec(_ParallelSpecFields):
    """Declared parallel decomposition of one serving replica.

    ``cp`` is DCP (upstream vLLM ``decode_context_parallel_size``): it shards
    the contiguous KV context inside the **TP group** and adds no world axis.
    ``dcp`` is the legacy spelling and remains a parse alias for ``cp`` only.

    ``pcp`` is PCP (``prefill_context_parallel_size``): it adds a real rank axis
    (``world_size = dp*pp*tp*pcp``), splits prefill query tokens across the PCP
    group and gathers K/V.  It is not an alias of ``cp``.

    ``cp_plan`` names the execution strategy: ``dcp`` (KV shard + replicated
    indexer + LSE merge), ``pcp`` (prefill query split + K/V gather, replicated
    decode), ``dsa_cp`` (query-token SP over the TP group with a
    full/replicated KV/index cache, local query TopK and a token all-gather
    output) or ``pcp_dcp`` (both degrees declared: PCP owns prefill, DCP owns
    decode).  ``auto`` resolves from the declared degrees and is stored
    resolved; with ``pcp > 1`` **and** ``cp > 1`` it resolves to ``pcp_dcp``.

    ``prefill_cp_plan``/``decode_cp_plan`` expose the resolved phase strategy.
    They may also be declared independently (``pcp`` + ``dcp``), in which case
    they must agree with any explicitly declared ``cp_plan``.
    """

    def __init__(
        self, dp: int = 1, tp: int = 1, ep: int = 1, pp: int = 1,
        cp: Slot[int] = EMPTY_SLOT, dcp: Slot[int] = EMPTY_SLOT, pcp: int = 1,
        cp_plan: str = "auto",
        expert_tp: Slot[int] = EMPTY_SLOT, expert_dp: Slot[int] = EMPTY_SLOT,
        pcp_lane_policy: str = "park_extra_lanes",
        rank_table: Slot[RankTable] = EMPTY_SLOT, enable_dsa_cp: bool = False,
        redundant_experts_per_rank: int = 0, external_dp: int = 1,
        linear_sharding: LinearShardingPlan = EMPTY_LINEAR_SHARDING,
    ) -> None:
        for name, override in (("cp", cp), ("dcp", dcp)):
            if override.present and (type(override.value) is not int or override.value < 1):
                raise ModelingError(f"{name}_invalid:{override.value}")
        if cp.present and dcp.present and cp.value != dcp.value:
            raise ModelingError(f"cp_dcp_conflict:{cp.value}!={dcp.value}")
        resolved_cp = cp.value if cp.present else (dcp.value if dcp.present else 1)
        for name, width in (
            ("dp", dp), ("tp", tp), ("ep", ep), ("pp", pp), ("pcp", pcp), ("external_dp", external_dp),
        ):
            if type(width) is not int or width < 1:
                raise ModelingError(f"{name}_invalid:{width}")
        plan = _normalise_cp_plan(cp_plan, resolved_cp, pcp, tp)
        if enable_dsa_cp:
            if plan not in {"dsa_cp", "none"}:
                raise ModelingError(f"enable_dsa_cp_conflicts_with_plan:{plan}")
            if plan == "none":
                if tp <= 1:
                    raise ModelingError("dsa_cp_query_token_sp_requires_tp")
                plan = "dsa_cp"
        policy = str(pcp_lane_policy or "park_extra_lanes").strip().lower()
        if policy not in {"park_extra_lanes", "replica_lanes", "shard_decode_requests"}:
            raise ModelingError(f"pcp_lane_policy_unsupported:{policy}")
        for name, override in (("expert_tp", expert_tp), ("expert_dp", expert_dp)):
            if override.present and (type(override.value) is not int or override.value < 1):
                raise ModelingError(f"{name}_invalid:{override.value}")
        if not isinstance(linear_sharding, LinearShardingPlan):
            raise ModelingError("linear_sharding_plan_invalid")
        if type(redundant_experts_per_rank) is not int or redundant_experts_per_rank < 0:
            raise ModelingError(f"redundant_experts_per_rank_invalid:{redundant_experts_per_rank}")
        if rank_table.present:
            table = rank_table.value
            if not isinstance(table, tuple) or not table or not all(
                isinstance(group, tuple) and group
                and all(type(rank) is int and rank >= 0 for rank in group)
                for group in table
            ):
                raise ModelingError("rank_table_invalid")
            flat = tuple(rank for group in table for rank in group)
            if len(set(flat)) != len(flat):
                raise ModelingError("rank_table_duplicate_rank")
        _ParallelSpecFields.__init__(
            self, dp, tp, ep, pp, resolved_cp, pcp, plan, expert_tp, expert_dp, policy,
            plan == "dsa_cp", redundant_experts_per_rank, linear_sharding, external_dp, rank_table,
        )

    @property
    def dcp(self) -> int:
        """Decode context parallel width."""
        return self.cp

    @property
    def prefill_cp_plan(self) -> str:
        """Resolved prefill strategy (``pcp``/``dsa_cp``/``none``)."""
        return _CP_PHASES[self.cp_plan][0]

    @property
    def decode_cp_plan(self) -> str:
        """Resolved decode strategy (``dcp``/``none``)."""
        return _CP_PHASES[self.cp_plan][1]

    @classmethod
    def from_mapping(cls, value: JsonValue | Mapping[str, JsonValue], prefix: str = "parallel") -> ParallelSpec:
        from mindie_agent.sim.ir.stack_protocol import stack_wire_codec

        raw = _mapping(normalize_json(value), f"{prefix}_invalid")
        raw = stack_wire_codec().normalize_wire(raw)
        # Upstream vLLM / vLLM-Ascend spellings are first-class aliases; a
        # repeated declaration must agree instead of one value silently
        # winning.
        allowed = {
            "dp", "tp", "ep", "pp", "cp", "dcp", "pcp",
            "prefill_context_parallel_size", "cp_plan",
            "context_parallel_plan", "world_size", "enable_dsa_cp",
            "tensor_parallel_size", "data_parallel_size",
            "pipeline_parallel_size", "expert_parallel_size",
            "decode_context_parallel_size", "enable_expert_parallel",
            "prefill_cp_plan", "decode_cp_plan",
            "expert_tp", "etp", "expert_dp", "pcp_lane_policy", "rank_table",
            "redundant_experts_per_rank", "linear_sharding",
            "external_dp", "external_data_parallel_size",
        }
        # ``prefill_cp_plan``/``decode_cp_plan`` are declaration aliases for
        # ``cp_plan``; they are resolved into the single plan name above and
        # exposed as properties so both values always follow the selected plan.
        _unknown(raw, allowed, prefix)
        tp = _axis_int(raw, "tp", "tensor_parallel_size", prefix).value_or(1)
        dp = _axis_int(raw, "dp", "data_parallel_size", prefix).value_or(1)
        pp = _axis_int(raw, "pp", "pipeline_parallel_size", prefix).value_or(1)
        external_dp = _axis_int(raw, "external_dp", "external_data_parallel_size", prefix).value_or(1)
        pcp = _axis_int(raw, "pcp", "prefill_context_parallel_size", prefix).value_or(1)
        ep_override = _axis_int(raw, "ep", "expert_parallel_size", prefix)
        enable_ep = raw.get("enable_expert_parallel", JsonNull.NULL)
        if enable_ep is not JsonNull.NULL and not isinstance(enable_ep, bool):
            raise ModelingError(f"{prefix}.enable_expert_parallel_invalid")
        if enable_ep is True and ep_override.specified and ep_override.value == 1:
            raise ModelingError(f"{prefix}.expert_parallel_conflict:ep=1,enable_expert_parallel=True")
        if enable_ep is False and ep_override.specified and ep_override.value > 1:
            raise ModelingError(
                f"{prefix}.expert_parallel_conflict:ep={ep_override.value},enable_expert_parallel=False")
        ep = ep_override.value_or(tp * pcp * dp if enable_ep is True else 1)
        cp_override = _axis_int(raw, "cp", "decode_context_parallel_size", prefix)
        raw_dcp = raw.get("dcp", JsonNull.NULL)
        dcp = Override.unspecified() if raw_dcp is JsonNull.NULL else Override.of(
            _int(raw_dcp, f"{prefix}.dcp_invalid", minimum=1))
        if cp_override.specified and dcp.specified and cp_override.value != dcp.value:
            raise ModelingError(f"{prefix}.cp_dcp_conflict:{cp_override.value}!={dcp.value}")
        cp = cp_override.value_or(dcp.value_or(1))
        plan_raw = raw.get("cp_plan", raw.get("context_parallel_plan", "auto"))
        if ("cp_plan" in raw and "context_parallel_plan" in raw
                and _normalise_cp_plan(raw["cp_plan"], cp, pcp, tp)
                != _normalise_cp_plan(raw["context_parallel_plan"], cp, pcp, tp)):
            raise ModelingError(f"{prefix}.cp_plan_conflict")
        declared_prefill = _normalise_phase_plan(
            raw.get("prefill_cp_plan", ""), "prefill_cp_plan")
        declared_decode = _normalise_phase_plan(
            raw.get("decode_cp_plan", ""), "decode_cp_plan")
        if declared_prefill or declared_decode:
            expected = _plan_from_phases(declared_prefill, declared_decode)
            raw_plan = str(plan_raw if plan_raw is not JsonNull.NULL else "auto").strip().lower()
            if (raw_plan not in {"", "auto"}
                    and _CP_PLAN_ALIASES.get(raw_plan) != expected):
                raise ModelingError(
                    f"cp_plan_conflicts_with_phase_plans:{raw_plan}!={expected}")
            plan_raw = expected
        enable_dsa_cp = raw.get("enable_dsa_cp", False)
        if not isinstance(enable_dsa_cp, bool):
            raise ModelingError(f"{prefix}.enable_dsa_cp_invalid")
        rank_table: Slot[RankTable] = EMPTY_SLOT
        raw_table = raw.get("rank_table", JsonNull.NULL)
        if raw_table is not JsonNull.NULL:
            if not isinstance(raw_table, list) or not raw_table:
                raise ModelingError(f"{prefix}.rank_table_invalid")
            groups = []
            for group in raw_table:
                if not isinstance(group, list) or not group:
                    raise ModelingError(f"{prefix}.rank_table_invalid")
                row = []
                for rank in group:
                    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
                        raise ModelingError(f"{prefix}.rank_table_fractional_or_invalid:{rank}")
                    row.append(rank)
                groups.append(tuple(row))
            rank_table = Slot.of(tuple(groups))
        redundant_experts = _feature_int(
            raw.get("redundant_experts_per_rank", 0), "redundant_experts_per_rank",
        )
        expert_tp = raw.get("expert_tp", JsonNull.NULL)
        if "etp" in raw:
            if expert_tp is not JsonNull.NULL and raw["etp"] != expert_tp:
                raise ModelingError(f"{prefix}.expert_tp_conflict:expert_tp:etp")
            expert_tp = raw["etp"]
        expert_dp = raw.get("expert_dp", JsonNull.NULL)
        for name, declared in (("expert_tp", expert_tp), ("expert_dp", expert_dp)):
            if declared is not JsonNull.NULL and (type(declared) is not int or declared < 1):
                raise ModelingError(f"{name}_invalid:{declared}")
        try:
            raw_sharding = _mapping(raw.get("linear_sharding", {}), f"{prefix}.linear_sharding_invalid")
            linear_sharding = LinearShardingPlan(tuple(
                (LinearShardingRole(role), _int(width, f"{prefix}.linear_sharding_width_invalid", minimum=1))
                for role, width in raw_sharding.items()
            ))
        except ValueError as exc:
            raise ModelingError(str(exc)) from exc
        spec = cls(
            dp=dp, tp=tp, ep=ep, pp=pp,
            cp=Slot.of(cp), pcp=pcp, cp_plan="auto" if plan_raw is JsonNull.NULL else str(plan_raw),
            enable_dsa_cp=enable_dsa_cp,
            expert_tp=Slot.of(expert_tp) if type(expert_tp) is int else EMPTY_SLOT,
            expert_dp=Slot.of(expert_dp) if type(expert_dp) is int else EMPTY_SLOT,
            pcp_lane_policy=str(raw.get("pcp_lane_policy", "park_extra_lanes")),
            rank_table=rank_table,
            external_dp=external_dp,
            redundant_experts_per_rank=redundant_experts,
            linear_sharding=linear_sharding,
        )
        # ``world_size`` is derived, but when a source declares it the value
        # must agree with the axes.  Silently dropping it would accept a
        # topology that contradicts its own deployment record.
        if raw.get("world_size", JsonNull.NULL) is not JsonNull.NULL:
            declared = _int(raw["world_size"], f"{prefix}.world_size_invalid", minimum=1)
            if declared != spec.world_size:
                raise ModelingError(
                    f"{prefix}.world_size_conflict:{declared}!={spec.world_size}")
        return spec

    @property
    def world_size(self) -> int:
        # World size = external_dp * dp * pp * pcp * tp. DCP and EP reuse
        # existing ranks and never multiply into world_size.
        return self.external_dp * self.dp * self.pp * self.pcp * self.tp

    @property
    def lane_plane(self) -> int:
        """Ranks inside one ``(pp, pcp_lane)`` coordinate: ``DP * TP``."""
        return self.dp * self.tp

    @property
    def ep_domain(self) -> int:
        if not self.rank_table.present:
            if self.pcp > 1 and self.ep * self.etp > self.lane_plane:
                return self.dp * self.pcp * self.tp
            return self.lane_plane
        total = len({rank for group in self.rank_table.value for rank in group})
        if self.pp > 1 and total % self.pp == 0 and total // self.pp >= self.ep:
            return total // self.pp
        return total

    @property
    def active_pcp_lanes(self) -> int:
        return self.pcp if self.pcp_lane_policy == "replica_lanes" else 1

    @property
    def pcp_shard_decode_requests(self) -> bool:
        return self.pcp_lane_policy == "shard_decode_requests"

    @property
    def parked_pcp_lanes(self) -> int:
        return self.pcp - self.active_pcp_lanes

    @property
    def active_replicas(self) -> int:
        """Independent decode replicas per PP stage."""
        return self.dp * self.active_pcp_lanes

    @property
    def dcp_pcp_factor(self) -> int:
        """DCP factor absorbed along the PCP rank axis."""
        return factor_dcp_axes(self.cp, pcp=self.pcp, tp=self.tp, dp=self.dp)[0]

    @property
    def dcp_tp_gather(self) -> int:
        """DCP factor absorbed across the intra-replica TP group."""
        return factor_dcp_axes(self.cp, pcp=self.pcp, tp=self.tp, dp=self.dp)[1]

    @property
    def dcp_dp_width(self) -> int:
        """DCP factor absorbed across DP replicas when ``cp > tp * pcp``."""
        return factor_dcp_axes(self.cp, pcp=self.pcp, tp=self.tp, dp=self.dp)[2]

    @property
    def cp_spans_dp(self) -> bool:
        return self.dcp_dp_width > 1

    @property
    def ep_spans_pcp(self) -> bool:
        if self.pcp > 1:
            ep_tp_width = max(1, self.tp // self.etp)
            return self.ep > self.dp * ep_tp_width
        return False

    @property
    def ep_spans_dp(self) -> bool:
        ep_tp_width = max(1, self.tp // self.etp)
        return (self.ep > ep_tp_width * self.pcp) if self.ep_spans_pcp else (self.ep > ep_tp_width)

    @property
    def ep_dp_width(self) -> int:
        if not self.ep_spans_dp:
            return 1
        ep_tp_width = max(1, self.tp // self.etp)
        return self.ep // (ep_tp_width * self.pcp) if self.ep_spans_pcp else self.ep // ep_tp_width

    @property
    def etp(self) -> int:
        # Expert tensor-parallel shard width.  An explicit ``expert_tp`` wins;
        # otherwise EP groups live in the DP*TP lane plane and the remaining TP
        # factor may shard each expert.  EP is never another world axis.
        if self.expert_tp.present:
            return self.expert_tp.value
        return derive_expert_tp(self.tp, self.ep)

    def validate_expert_placement(self) -> None:
        """Check that EP groups and tensor shards factor the declared rank plane."""
        if self.rank_table.present:
            flat = tuple(rank for group in self.rank_table.value for rank in group)
            groups = {len(group) for group in self.rank_table.value}
            if max(groups, default=0) > self.world_size:
                raise ModelingError("rank_table_group_exceeds_world")
            if len(flat) > self.world_size:
                raise ModelingError(
                    f"rank_table_ranks_exceed_world:{len(flat)}>{self.world_size}"
                )
            if groups != {self.ep}:
                raise ModelingError(f"rank_table_ep_membership_mismatch:{sorted(groups)}!={self.ep}")
        plane = self.ep_domain
        expert_tp = self.etp
        expert_dp = self.expert_dp.value if self.expert_dp.present else plane // (self.ep * expert_tp)
        if self.ep > plane:
            raise ModelingError(f"ep_exceeds_lane_plane:{self.ep}>{plane}")
        if expert_tp < 1 or expert_dp < 1 or self.ep * expert_tp * expert_dp != plane:
            raise ModelingError(
                f"ep_expert_factorization_invalid:"
                f"ep={self.ep},expert_tp={expert_tp},expert_dp={expert_dp},plane={plane}")
        if self.tp % expert_tp != 0:
            raise ModelingError(f"expert_tp_not_divisor_of_tp:{expert_tp}!|{self.tp}")
        ep_tp_width = max(1, self.tp // self.etp)
        if not self.ep_spans_pcp:
            if self.ep > 1 and self.ep <= ep_tp_width and ep_tp_width % self.ep != 0:
                raise ModelingError(f"ep_not_divisor_of_tp:{self.ep}%{ep_tp_width}")
            if not self.rank_table.present and self.ep > ep_tp_width and self.ep % ep_tp_width != 0:
                raise ModelingError(f"ep_not_multiple_of_tp:{self.ep}%{ep_tp_width}")
        else:
            local_domain = ep_tp_width * self.pcp
            if self.ep <= local_domain and local_domain % self.ep != 0:
                raise ModelingError(f"ep_not_divisor_of_tp_pcp:{local_domain}%{self.ep}")
            if self.ep > local_domain and self.ep % local_domain != 0:
                raise ModelingError(f"ep_not_multiple_of_tp_pcp:{self.ep}%{local_domain}")

    def ep_group_coords(
        self,
        replica: int,
        stage: int = 0,
        lane: ReplicaLocalRank = ReplicaLocalRank(0),
    ) -> tuple[tuple[int, int, ReplicaLocalRank], ...]:
        """Return ``(replica, stage, local_rank)`` coordinates for one EP group."""
        if self.rank_table.present:
            raise ModelingError("ep_group_coords_requires_implicit_placement")
        total_replicas = self.external_dp * self.dp
        width = self.tp * self.pcp
        lane_int = int(lane)
        if not (0 <= replica < total_replicas and 0 <= stage < self.pp):
            raise ModelingError(f"placement_coordinate_unknown:{replica}:{stage}")
        if not 0 <= lane_int < width:
            raise ModelingError(f"placement_lane_unknown:{lane_int}")
        self.validate_expert_placement()
        if not (self.ep_spans_dp or self.ep_spans_pcp):
            start = (lane_int // self.ep) * self.ep
            return tuple(
                (replica, stage, ReplicaLocalRank(idx))
                for idx in range(start, start + self.ep)
            )
        ep_dp_w = max(1, self.ep_dp_width)
        ep_tp_w = max(1, self.tp // self.etp)
        if self.ep_spans_pcp:
            ep_local = self.ep // ep_dp_w
            tp_span = math.gcd(ep_local, ep_tp_w)
            copy_count = ep_local // tp_span
        else:
            tp_span = ep_tp_w
            copy_count = 1
        copy, tp_lane = divmod(lane_int, self.tp)
        offset = (tp_lane // tp_span) * tp_span
        ext_base = (replica // self.dp) * self.dp
        first_rep = ext_base + ((replica - ext_base) // ep_dp_w) * ep_dp_w
        first_copy = (copy // copy_count) * copy_count
        return tuple(
            (rep, stage, ReplicaLocalRank(c * self.tp + t))
            for rep in range(first_rep, first_rep + ep_dp_w)
            for c in range(first_copy, first_copy + copy_count)
            for t in range(offset, offset + tp_span)
        )

    def to_dict(self) -> JsonObject:
        out: JsonObject = {
            "dp": self.dp, "tp": self.tp, "ep": self.ep, "pp": self.pp,
            "cp": self.cp, "pcp": self.pcp, "cp_plan": self.cp_plan,
            "prefill_cp_plan": self.prefill_cp_plan, "decode_cp_plan": self.decode_cp_plan,
            "enable_dsa_cp": self.enable_dsa_cp,
            "expert_tp": self.expert_tp.value if self.expert_tp.present else JsonNull.NULL,
            "expert_dp": self.expert_dp.value if self.expert_dp.present else JsonNull.NULL,
            "pcp_lane_policy": self.pcp_lane_policy,
            "redundant_experts_per_rank": self.redundant_experts_per_rank,
        }
        if self.linear_sharding.placements:
            out["linear_sharding"] = project_json(self.linear_sharding.to_dict())
        if self.external_dp != 1:
            out["external_dp"] = self.external_dp
        if self.rank_table.present:
            out["rank_table"] = [list(group) for group in self.rank_table.value]
        return out

    def wire_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return self.canonical_fields(encode)

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "cp": encode(self.cp),
            "cp_plan": encode(self.cp_plan),
            "dp": encode(self.dp),
            "enable_dsa_cp": encode(self.enable_dsa_cp),
            "ep": encode(self.ep),
            "expert_dp": encode(self.expert_dp),
            "expert_tp": encode(self.expert_tp),
            "external_dp": encode(self.external_dp),
            "linear_sharding": encode(self.linear_sharding),
            "pcp": encode(self.pcp),
            "pcp_lane_policy": encode(self.pcp_lane_policy),
            "pp": encode(self.pp),
            "rank_table": encode(self.rank_table),
            "redundant_experts_per_rank": encode(self.redundant_experts_per_rank),
            "tp": encode(self.tp),
        }


    def resolve_topology(
        self, *, sp: bool, rank_table: RankTable, pp_layer_partition: tuple[int, ...],
    ) -> ParallelTopology:
        """Bind the rank map and layer partition supplied by placement."""
        self.validate_expert_placement()
        expert_dp = self.expert_dp.value if self.expert_dp.present else self.ep_domain // (self.ep * self.etp)
        return ParallelTopology(
            self.tp, self.dp, self.ep, self.pp, sp, self.pcp, self.dcp,
            expert_tp=self.etp, external_dp=self.external_dp, pp_layer_partition=pp_layer_partition,
            expert_dp=expert_dp, rank_table=rank_table, cp_plan=self.cp_plan,
            pcp_lane_policy=self.pcp_lane_policy,
            redundant_experts_per_rank=self.redundant_experts_per_rank,
            linear_sharding=self.linear_sharding,
        )


class _RankTopology(Protocol):
    @property
    def parallel(self) -> ParallelSpec: ...

    def ranks(self, replica: int, stage: int) -> Sequence[int]: ...


class _RankedDie(Protocol):
    @property
    def rank(self) -> int: ...

    @property
    def node(self) -> int: ...


class _MachineRanks(Protocol):
    @property
    def dies(self) -> Sequence[_RankedDie]: ...


MESH_AXES = frozenset(literal_names(MeshAxisName))


def expert_tp_groups(
    topology: _RankTopology, *, replica: int = 0, stage: int = 0,
) -> tuple[tuple[int, ...], ...]:
    """Construct expert-TP rank groups from the resolved ``parallel.etp`` width.

    When an explicit EP ``rank_table`` is declared, ranks inside each ``tp``
    slice are grouped by equal EP position so only ranks owning the same
    experts share an expert-TP group.
    """
    parallel = topology.parallel
    sources = tuple(int(rank) for rank in topology.ranks(replica, stage))
    if not sources:
        raise ModelingError(f"expert_tp_stage_has_no_ranks:{stage}")
    tp = max(1, int(parallel.tp))
    etp = max(1, int(parallel.etp))
    if tp % etp != 0:
        raise ModelingError(f"expert_tp_not_divisor_of_tp:{etp}!|{tp}")
    if etp <= 1:
        return tuple((rank,) for rank in sources)
    table = parallel.rank_table
    if table.present:
        ep_pos = {
            int(rank): pos
            for ep_group in table.value
            for pos, rank in enumerate(ep_group)
        }
        groups: list[tuple[int, ...]] = []
        for base in range(0, len(sources), tp):
            tp_slice = sources[base : base + tp]
            if all(rank in ep_pos for rank in tp_slice):
                by_pos: dict[int, list[int]] = {}
                for rank in tp_slice:
                    by_pos.setdefault(ep_pos[rank], []).append(rank)
                groups.extend(tuple(members) for members in by_pos.values() if members)
                continue
            stride = tp // etp
            groups.extend(
                group
                for offset in range(stride)
                if (group := tp_slice[offset::stride])
            )
        return tuple(groups)
    stride = tp // etp
    return tuple(
        group
        for base in range(0, len(sources), tp)
        for offset in range(stride)
        if (group := sources[base + offset : base + tp : stride])
    )


def local_tp_groups(
    machine: _MachineRanks, parallel: ParallelSpec, *, stage: int, width: int, stride: int = 1,
) -> tuple[tuple[int, ...], ...]:
    """Partition actual external-DP/node/stage/PCP ranks into groups of width."""
    if isinstance(width, bool) or not isinstance(width, int) or width < 1:
        raise ModelingError(f"local_tp_width_invalid:{width}")
    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        raise ModelingError(f"local_tp_stride_invalid:{stride}")
    groups: list[tuple[int, ...]] = []
    buckets = _stage_rank_buckets(machine, parallel, stage=stage, stride=stride)
    for (ext, node, lane, _tp_off), ranks in sorted(buckets.items()):
        del ext
        ordered = tuple(ranks)
        if width > len(ordered):
            raise ModelingError(
                f"local_tp_width_exceeds_node_lane:{width}>{len(ordered)}")
        if len(ordered) % width != 0:
            raise ModelingError(
                f"local_tp_width_not_divisor:{width}!|{len(ordered)}:node{node}:lane{lane}")
        for start in range(0, len(ordered), width):
            groups.append(ordered[start:start + width])
    if not groups:
        raise ModelingError(f"local_tp_stage_has_no_ranks:{stage}")
    return tuple(groups)


def _stage_rank_buckets(
    machine: _MachineRanks, parallel: ParallelSpec, *, stage: int, stride: int = 1,
) -> dict[tuple[int, int, int, int], list[int]]:
    buckets: dict[tuple[int, int, int, int], list[int]] = {}
    ext_dp = parallel.external_dp
    internal_replicas = max(1, int(parallel.dp))
    devices = {int(die.rank): die for die in machine.dies}
    tp = max(1, int(parallel.tp))
    lane_stride = max(1, int(stride))
    for ext in range(ext_dp):
        for local_rep in range(internal_replicas):
            replica = ext * internal_replicas + local_rep
            width = parallel.tp * parallel.pcp
            start = (replica * parallel.pp + stage) * width
            ranks = tuple(die.rank for die in machine.dies[start:start + width])
            if not ranks:
                if ext == 0:
                    continue
                raise ModelingError(f"local_tp_external_replica_missing:{ext}:stage{stage}")
            for position, rank in enumerate(ranks):
                device = devices.get(int(rank))
                if device is None:
                    raise ModelingError(f"local_tp_rank_undeclared:{rank}")
                lane = (position // tp if int(parallel.pcp) > 1 else 0)
                tp_offset = (position % tp) % lane_stride if lane_stride > 1 else 0
                key = (ext, int(device.node), lane, tp_offset)
                buckets.setdefault(key, []).append(int(rank))
    return buckets
