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
from fractions import Fraction
from typing import Any, Literal, NewType, get_args

from mindie_agent.sim.schema.common import (
    ModelingError,
    _int,
    _mapping,
    _positive_float,
    _text,
    _unknown,
)
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.runtime_features import (
    LOCAL_PARALLEL_DEFAULTS,
    LOCAL_TP_AXIS_NAMES,
    PARALLEL_FEATURE_NAMES,
    normalize_parallel_features,
)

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
        "implementation": "vllm_ascend_sequence_parallel",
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



_CP_PLAN_ALIASES = {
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
CP_PLAN_PCP_DCP = "pcp_dcp"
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

def _normalise_cp_plan(value: Any, cp: int, pcp: int, tp: int) -> str:
    """Resolve and validate the declared plan name against the two degrees."""
    raw = str(value if value is not None else "auto").strip().lower()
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


def _normalise_phase_plan(value: Any, field: str) -> str:
    raw = str(value if value is not None else "").strip().lower()
    plan = _PHASE_PLAN_ALIASES.get(raw)
    if plan is None or plan == "auto":
        raise ModelingError(f"{field}_unsupported:{raw}")
    return plan


def _axis_int(raw: Mapping[str, Any], name: str, alias: str,
              prefix: str) -> int | None:
    """One axis declared twice must agree; a silent pick would hide a conflict."""
    direct = raw.get(name)
    aliased = raw.get(alias) if alias else None
    if (direct is not None and aliased is not None
            and _int(direct, f"{prefix}.{name}_invalid", minimum=1) != _int(
                aliased, f"{prefix}.{alias}_invalid", minimum=1)):
        raise ModelingError(f"{prefix}.{name}_conflict:{direct}!={aliased}")
    value = direct if direct is not None else aliased
    if value is None:
        return None
    return _int(value, f"{prefix}.{name}_invalid", minimum=1)


@dataclass(frozen=True)
class ParallelSpec:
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

    dp: int = 1
    tp: int = 1
    ep: int = 1
    pp: int = 1
    cp: int = 1
    dcp: int = 1
    pcp: int = 1
    cp_plan: str = "auto"
    #: Raw vLLM-Ascend ``additional_config.enable_dsa_cp`` declaration.  It is
    #: the source switch; it resolves to the ``dsa_cp`` query-token SP plan.
    expert_tp: int | None = None
    expert_dp: int | None = None
    pcp_lane_policy: str = "park_extra_lanes"
    rank_table: tuple[tuple[int, ...], ...] | None = None
    enable_dsa_cp: bool = False
    #: Node-local dense-subgraph TP widths.  They partition ranks inside one
    #: node/stage/PCP lane without adding a world axis; global ``tp`` remains
    #: the attention tensor-parallel degree.
    q_proj_tp: int = 1
    o_proj_tp: int = 1
    dcp_linear_tp: int = 1
    mlp_tp: int = 1
    shared_expert_tp: int = 1
    linear_proj_tp: int = 1
    lm_head_tp: int = 1
    #: Extra resident physical routed-expert slots per EP owner rank.
    redundant_experts_per_rank: int = 0
    #: External data-parallel replica multiplier outside one serving engine's
    #: internal DP/PP/PCP/TP rank mesh (``world_size = external_dp*dp*pp*pcp*tp``).
    external_dp: int = 1

    def __post_init__(self) -> None:
        for name in ("dp", "tp", "ep", "pp", "cp", "dcp", "pcp", "external_dp"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ModelingError(f"{name}_invalid:{value}")
        cp, dcp = self.cp, self.dcp
        if cp != 1 and dcp != 1 and cp != dcp:
            raise ModelingError(f"cp_dcp_conflict:{cp}!={dcp}")
        value = cp if cp != 1 else dcp
        if cp != value:
            object.__setattr__(self, "cp", value)
        if dcp != value:
            object.__setattr__(self, "dcp", value)
        plan = _normalise_cp_plan(self.cp_plan, value, self.pcp, self.tp)
        enable_dsa_cp = bool(self.enable_dsa_cp)
        if enable_dsa_cp:
            # The source switch is authoritative; auto/none resolves to the
            # query-token SP plan, and a conflicting DCP/PCP plan is refused.
            if plan not in {"dsa_cp", "none"}:
                raise ModelingError(
                    f"enable_dsa_cp_conflicts_with_plan:{plan}")
            if plan == "none":
                if value > 1:
                    raise ModelingError("dsa_cp_query_token_sp_excludes_dcp")
                if int(self.tp) <= 1:
                    raise ModelingError("dsa_cp_query_token_sp_requires_tp")
                plan = "dsa_cp"
        elif plan == "dsa_cp":
            enable_dsa_cp = True
        object.__setattr__(self, "enable_dsa_cp", enable_dsa_cp)
        if plan != self.cp_plan:
            object.__setattr__(self, "cp_plan", plan)
        policy = str(self.pcp_lane_policy or "park_extra_lanes").strip().lower()
        if policy not in {"park_extra_lanes", "replica_lanes", "shard_decode_requests"}:
            raise ModelingError(f"pcp_lane_policy_unsupported:{policy}")
        if policy != self.pcp_lane_policy:
            object.__setattr__(self, "pcp_lane_policy", policy)
        for name in ("expert_tp", "expert_dp"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ModelingError(f"{name}_invalid:{value}")
        for name in (*LOCAL_TP_AXIS_NAMES, "redundant_experts_per_rank"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ModelingError(f"{name}_invalid:{value}")
        if any(getattr(self, name) < 1 for name in LOCAL_TP_AXIS_NAMES):
            raise ModelingError("local_projection_tp_must_be_positive")
        if self.dcp_linear_tp > 1:
            if self.q_proj_tp > 1 and self.q_proj_tp != self.dcp_linear_tp:
                raise ModelingError(
                    f"local_tp_conflict:dcp_linear_tp={self.dcp_linear_tp},q_proj_tp={self.q_proj_tp}"
                )
            if self.o_proj_tp > 1 and self.o_proj_tp != self.dcp_linear_tp:
                raise ModelingError(
                    f"local_tp_conflict:dcp_linear_tp={self.dcp_linear_tp},o_proj_tp={self.o_proj_tp}"
                )
        table = self.rank_table
        if table is not None:
            if not isinstance(table, tuple) or not table or not all(
                isinstance(group, tuple) and group
                and all(isinstance(rank, int) and not isinstance(rank, bool) and rank >= 0 for rank in group)
                for group in table
            ):
                raise ModelingError("rank_table_invalid")
            flat = tuple(rank for group in table for rank in group)
            if len(set(flat)) != len(flat):
                raise ModelingError("rank_table_duplicate_rank")


    @property
    def prefill_cp_plan(self) -> str:
        """Resolved prefill strategy (``pcp``/``dsa_cp``/``none``)."""
        return _CP_PHASES[self.cp_plan][0]

    @property
    def decode_cp_plan(self) -> str:
        """Resolved decode strategy (``dcp``/``none``)."""
        return _CP_PHASES[self.cp_plan][1]

    @classmethod
    def from_mapping(cls, value: Any, prefix: str = "parallel") -> ParallelSpec:
        raw = _mapping(value, f"{prefix}_invalid")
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
            "q_proj_tp", "o_proj_tp", "dcp_linear_tp", "mlp_tp",
            "shared_expert_tp", "linear_proj_tp", "kda_proj_tp", "lm_head_tp",
            "redundant_experts_per_rank",
            "external_dp", "external_data_parallel_size",
        }
        # ``prefill_cp_plan``/``decode_cp_plan`` are declaration aliases for
        # ``cp_plan``; they are resolved into the single plan name above and
        # exposed as properties, so ``replace(spec, cp_plan=...)`` stays sound.
        _unknown(raw, allowed, prefix)
        tp = _axis_int(raw, "tp", "tensor_parallel_size", prefix)
        dp = _axis_int(raw, "dp", "data_parallel_size", prefix)
        pp = _axis_int(raw, "pp", "pipeline_parallel_size", prefix)
        external_dp = _axis_int(raw, "external_dp", "external_data_parallel_size", prefix)
        tp = 1 if tp is None else tp
        dp = 1 if dp is None else dp
        pp = 1 if pp is None else pp
        external_dp = 1 if external_dp is None else external_dp
        pcp = _axis_int(raw, "pcp", "prefill_context_parallel_size", prefix) or 1
        ep = _axis_int(raw, "ep", "expert_parallel_size", prefix)
        enable_ep = raw.get("enable_expert_parallel")
        if enable_ep is not None and not isinstance(enable_ep, bool):
            raise ModelingError(f"{prefix}.enable_expert_parallel_invalid")
        if enable_ep is True:
            if ep is not None and ep == 1:
                raise ModelingError(
                    f"{prefix}.expert_parallel_conflict:ep=1,enable_expert_parallel=True")
            # vLLM enables EP over the attention DP*PCP*TP domain by default.
            ep = ep if ep is not None else tp * pcp * dp
        elif enable_ep is False and ep is not None and ep > 1:
            raise ModelingError(
                f"{prefix}.expert_parallel_conflict:ep={ep},enable_expert_parallel=False")
        ep = 1 if ep is None else ep
        cp = _int(raw["cp"], f"{prefix}.cp_invalid", minimum=1) \
            if raw.get("cp") is not None else None
        cp_alias = raw.get("decode_context_parallel_size")
        if cp_alias is not None:
            alias_value = _int(cp_alias, f"{prefix}.cp_invalid", minimum=1)
            if cp is not None and cp != alias_value:
                raise ModelingError(
                    f"{prefix}.cp_conflict:{cp}!={alias_value}")
            cp = alias_value
        dcp = (
            _int(raw["dcp"], f"{prefix}.dcp_invalid", minimum=1)
            if raw.get("dcp") is not None else None
        )
        if cp is not None and dcp is not None and cp != dcp:
            raise ModelingError(f"{prefix}.cp_dcp_conflict:{cp}!={dcp}")
        cp = cp if cp is not None else (dcp if dcp is not None else 1)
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
            raw_plan = str(plan_raw if plan_raw is not None else "auto").strip().lower()
            if (raw_plan not in {"", "auto"}
                    and _CP_PLAN_ALIASES.get(raw_plan) != expected):
                raise ModelingError(
                    f"cp_plan_conflicts_with_phase_plans:{raw_plan}!={expected}")
            plan_raw = expected
        enable_dsa_cp = raw.get("enable_dsa_cp", False)
        if not isinstance(enable_dsa_cp, bool):
            raise ModelingError(f"{prefix}.enable_dsa_cp_invalid")
        rank_table = None
        if raw.get("rank_table") is not None:
            raw_table = raw["rank_table"]
            if not isinstance(raw_table, (list, tuple)) or not raw_table:
                raise ModelingError(f"{prefix}.rank_table_invalid")
            groups = []
            for group in raw_table:
                if not isinstance(group, (list, tuple)) or not group:
                    raise ModelingError(f"{prefix}.rank_table_invalid")
                row = []
                for rank in group:
                    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
                        raise ModelingError(f"{prefix}.rank_table_fractional_or_invalid:{rank}")
                    row.append(rank)
                groups.append(tuple(row))
            rank_table = tuple(groups)
        features = normalize_parallel_features({
            key: raw[key] for key in PARALLEL_FEATURE_NAMES if key in raw})
        expert_tp = raw.get("expert_tp")
        if "etp" in raw:
            if expert_tp is not None and raw["etp"] != expert_tp:
                raise ModelingError(f"{prefix}.expert_tp_conflict:expert_tp:etp")
            expert_tp = raw["etp"]
        spec = cls(
            dp=dp, tp=tp, ep=ep, pp=pp,
            cp=cp, dcp=cp, pcp=pcp, cp_plan=str(plan_raw),
            enable_dsa_cp=enable_dsa_cp,
            expert_tp=expert_tp, expert_dp=raw.get("expert_dp"),
            pcp_lane_policy=str(raw.get("pcp_lane_policy", "park_extra_lanes")),
            rank_table=rank_table,
            external_dp=external_dp,
            **{key: features[key] for key in LOCAL_PARALLEL_DEFAULTS
               if key in features},
        )
        # ``world_size`` is derived, but when a source declares it the value
        # must agree with the axes.  Silently dropping it would accept a
        # topology that contradicts its own deployment record.
        if raw.get("world_size") is not None:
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
        if self.rank_table is None:
            if self.pcp > 1 and self.ep * self.etp > self.lane_plane:
                return self.dp * self.pcp * self.tp
            return self.lane_plane
        total = len({rank for group in self.rank_table for rank in group})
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
    def effective_q_proj_tp(self) -> int:
        return self.dcp_linear_tp if self.dcp_linear_tp > 1 else self.q_proj_tp

    @property
    def effective_o_proj_tp(self) -> int:
        return self.dcp_linear_tp if self.dcp_linear_tp > 1 else self.o_proj_tp

    @property
    def local_tp_widths(self) -> tuple[int, ...]:
        return tuple(int(getattr(self, name)) for name in LOCAL_TP_AXIS_NAMES)

    @property
    def has_local_tp(self) -> bool:
        return any(width > 1 for width in self.local_tp_widths)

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
        if self.expert_tp is not None:
            return int(self.expert_tp)
        if self.ep <= 1:
            return self.mlp_tp if self.mlp_tp > 1 else self.tp
        if self.ep <= self.tp and self.tp % self.ep == 0:
            return self.tp // self.ep
        return 1

    def validate_expert_placement(self) -> None:
        """Check that EP groups and tensor shards factor the declared rank plane."""
        if self.rank_table is not None:
            flat = tuple(rank for group in self.rank_table for rank in group)
            groups = {len(group) for group in self.rank_table}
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
        expert_dp = self.expert_dp if self.expert_dp is not None else plane // (self.ep * expert_tp)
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
            if self.rank_table is None and self.ep > ep_tp_width and self.ep % ep_tp_width != 0:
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
        if self.rank_table is not None:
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

    def to_dict(self) -> dict[str, Any]:
        out = {key: getattr(self, key) for key in (
            "dp", "tp", "ep", "pp", "cp", "pcp", "cp_plan",
            "prefill_cp_plan", "decode_cp_plan", "enable_dsa_cp",
            "expert_tp", "expert_dp", "pcp_lane_policy",
            "o_proj_tp", "linear_proj_tp", "lm_head_tp",
            "redundant_experts_per_rank")}
        for key in ("q_proj_tp", "dcp_linear_tp", "mlp_tp", "shared_expert_tp"):
            val = getattr(self, key)
            if val != 1:
                out[key] = val
        if self.external_dp != 1:
            out["external_dp"] = self.external_dp
        if self.rank_table is not None:
            out["rank_table"] = [list(group) for group in self.rank_table]
        return out


MeshAxis = Literal["dp", "pp", "tp", "pcp", "dcp", "ep", "local_tp", "replicated"]
MESH_AXES = frozenset(get_args(MeshAxis))
ReshardCollectiveKind = Literal["none", "allreduce", "allgather", "reduce_scatter", "alltoall", "alltoallv", "p2p", "local_slice"]
RESHARD_COLLECTIVE_KINDS = frozenset(get_args(ReshardCollectiveKind))

_DIM_PREFIX = "dim"


def _parse_dim_token(tensor_dim: str) -> int | None:
    """Parse canonical ``dim<k>`` coordinate name into integer index ``k``."""
    low = tensor_dim.strip().lower()
    prefix_len = len(_DIM_PREFIX)
    if low.startswith(_DIM_PREFIX) and len(low) > prefix_len and low[prefix_len:].isascii() and low[prefix_len:].isdigit():
        return int(low[prefix_len:])
    return None


@dataclass(frozen=True, slots=True)
class AxisPartition:
    """One tensor-dimension partition onto a parallel mesh axis."""
    tensor_dim: str
    mesh_axis: MeshAxis
    shard_width: int
    replication_factor: int = 1
    is_partial_sum: bool = False
    dim: int | None = None
    def __post_init__(self) -> None:
        dim_name = _text(self.tensor_dim, "axis_partition_dim_invalid")
        object.__setattr__(self, "tensor_dim", dim_name)
        w = _int(self.shard_width, "axis_partition_width_invalid", minimum=1)
        _int(self.replication_factor, "axis_partition_replication_invalid", minimum=1)
        if self.mesh_axis not in MESH_AXES or not isinstance(self.is_partial_sum, bool) or (self.mesh_axis == "replicated" and w != 1):
            raise ModelingError(f"axis_partition_invalid:{self.mesh_axis!r}:{w}")
        parsed = _parse_dim_token(dim_name)
        raw_dim = self.dim
        if raw_dim is None:
            raw_dim = parsed
        else:
            if isinstance(raw_dim, bool) or not isinstance(raw_dim, int):
                raise ModelingError(f"axis_partition_dim_index_invalid:{raw_dim!r}")
            if parsed is not None and raw_dim >= 0 and raw_dim != parsed:
                raise ModelingError(f"axis_partition_dim_conflict:{dim_name}:{raw_dim}")
        object.__setattr__(self, "dim", raw_dim)

@dataclass(frozen=True, slots=True)
class TensorShardingSpec:
    """Single-source logical tensor sharding placement across mesh axes."""
    tensor_role: str
    logical_shape: tuple[int, ...]
    partitions: tuple[AxisPartition, ...]
    group_ranks: tuple[int, ...] = ()
    def __post_init__(self) -> None:
        parts = tuple(self.partitions)
        if any(not isinstance(p, AxisPartition) for p in parts):
            raise ModelingError("tensor_sharding_partitions_invalid")
        role = _text(self.tensor_role, "tensor_sharding_role_invalid")
        shape = tuple(_int(d, "tensor_sharding_shape_invalid", minimum=0) for d in self.logical_shape)
        ranks = tuple(_int(r, "tensor_sharding_group_ranks_invalid", minimum=0) for r in self.group_ranks)
        ndim = len(shape)
        if ndim > 0:
            norm_parts: list[AxisPartition] = []
            seen_dims: set[int] = set()
            for p in parts:
                if p.dim is None:
                    norm_parts.append(p)
                    continue
                resolved = p.dim + ndim if p.dim < 0 else p.dim
                if resolved < 0 or resolved >= ndim:
                    raise ModelingError(f"tensor_sharding_dim_out_of_bounds:{p.dim}:{ndim}")
                if p.mesh_axis != "replicated" and not p.is_partial_sum:
                    if resolved in seen_dims:
                        raise ModelingError(f"tensor_sharding_duplicate_dim:{resolved}")
                    seen_dims.add(resolved)
                if resolved != p.dim:
                    p = AxisPartition(
                        p.tensor_dim, p.mesh_axis, p.shard_width,
                        p.replication_factor, p.is_partial_sum, dim=resolved,
                    )
                norm_parts.append(p)
            parts = tuple(norm_parts)
        for attr, val in (("tensor_role", role), ("logical_shape", shape), ("partitions", parts), ("group_ranks", ranks)):
            object.__setattr__(self, attr, val)

def _validate_directed_peer_bytes(
    raw: Sequence[tuple[int, int, int]],
) -> tuple[tuple[int, int, int], ...]:
    """Validate directed ``(src, dst, payload_bytes)`` entries with zero self-send."""
    edges: list[tuple[int, int, int]] = []
    for entry in raw:
        if not isinstance(entry, tuple) or len(entry) != 3:
            raise ModelingError(f"reshard_directed_peer_entry_invalid:{entry!r}")
        src = _int(entry[0], "reshard_directed_peer_src_invalid", minimum=0)
        dst = _int(entry[1], "reshard_directed_peer_dst_invalid", minimum=0)
        nbytes = _int(entry[2], "reshard_directed_peer_bytes_invalid", minimum=0)
        if src == dst:
            raise ModelingError(f"reshard_directed_peer_self_send:{src}")
        if nbytes > 0:
            edges.append((src, dst, nbytes))
    return tuple(edges)


def _validate_transport_rail_id(rail_id: int | str | None) -> int | str | None:
    if rail_id is None:
        return None
    if isinstance(rail_id, bool):
        raise ModelingError(f"reshard_transport_rail_id_invalid:{rail_id!r}")
    if isinstance(rail_id, int):
        return _int(rail_id, "reshard_transport_rail_id_invalid", minimum=0)
    if isinstance(rail_id, str):
        return _text(rail_id, "reshard_transport_rail_id_invalid")
    raise ModelingError(f"reshard_transport_rail_id_invalid:{rail_id!r}")


def _validate_peer_matrix_bytes(
    raw: Sequence[Sequence[int]],
) -> tuple[tuple[int, ...], ...]:
    """Validate square off-diagonal peer byte matrix with zero diagonal entries."""
    if not raw:
        return ()
    size = len(raw)
    rows: list[tuple[int, ...]] = []
    for s_idx, row in enumerate(raw):
        if not isinstance(row, (tuple, list)) or len(row) != size:
            raise ModelingError(f"reshard_peer_matrix_row_invalid:{s_idx}")
        vals = tuple(_int(v, "reshard_peer_matrix_bytes_invalid", minimum=0) for v in row)
        if vals[s_idx] != 0:
            raise ModelingError(f"reshard_peer_matrix_self_send:{s_idx}:{vals[s_idx]}")
        rows.append(vals)
    return tuple(rows)


@dataclass(frozen=True, slots=True)
class ReshardAction:
    """Algebraically derived cross-rank resharding collective and directional bytes."""
    kind: ReshardCollectiveKind
    axis: MeshAxis
    group_width: int
    directional_bytes_per_rank: int
    irreducible: bool
    reason: str
    op_id: str = ""
    group_ranks: tuple[int, ...] = ()
    directed_peer_bytes: tuple[tuple[int, int, int], ...] = ()
    source_stage: int | None = None
    destination_stage: int | None = None
    transport_rail_id: int | str | None = None
    payload_elements: int | None = None
    element_bits: int | None = None
    packed_bytes: int | None = None
    partition_shards: tuple[int, ...] = ()
    local_copy_bytes: tuple[int, ...] = ()
    peer_matrix_bytes: tuple[tuple[int, ...], ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in RESHARD_COLLECTIVE_KINDS or self.axis not in MESH_AXES or not isinstance(self.irreducible, bool):
            raise ModelingError(f"reshard_action_invalid:{self.kind!r}:{self.axis!r}")
        if not isinstance(self.op_id, str):
            raise ModelingError(f"reshard_op_id_invalid:{self.op_id!r}")
        _int(self.group_width, "reshard_group_width_invalid", minimum=1)
        _int(self.directional_bytes_per_rank, "reshard_bytes_invalid", minimum=0)
        ranks = tuple(_int(r, "reshard_group_ranks_invalid", minimum=0) for r in self.group_ranks)
        if len(set(ranks)) != len(ranks):
            raise ModelingError("reshard_group_ranks_duplicate")
        edges = _validate_directed_peer_bytes(self.directed_peer_bytes)
        src_stg = None if self.source_stage is None else _int(self.source_stage, "reshard_source_stage_invalid", minimum=0)
        dst_stg = None if self.destination_stage is None else _int(self.destination_stage, "reshard_destination_stage_invalid", minimum=0)
        rail = _validate_transport_rail_id(self.transport_rail_id)
        p_elems = None if self.payload_elements is None else _int(self.payload_elements, "reshard_payload_elements_invalid", minimum=0)
        e_bits = None if self.element_bits is None else _int(self.element_bits, "reshard_element_bits_invalid", minimum=1)
        p_bytes = None if self.packed_bytes is None else _int(self.packed_bytes, "reshard_packed_bytes_invalid", minimum=0)
        shards = tuple(_int(s, "reshard_partition_shards_invalid", minimum=0) for s in self.partition_shards)
        local_copies = tuple(_int(b, "reshard_local_copy_bytes_invalid", minimum=0) for b in self.local_copy_bytes)
        peer_mat = _validate_peer_matrix_bytes(self.peer_matrix_bytes)
        object.__setattr__(self, "reason", _text(self.reason, "reshard_reason_invalid"))
        object.__setattr__(self, "op_id", self.op_id.strip())
        object.__setattr__(self, "group_ranks", ranks)
        object.__setattr__(self, "directed_peer_bytes", edges)
        object.__setattr__(self, "source_stage", src_stg)
        object.__setattr__(self, "destination_stage", dst_stg)
        object.__setattr__(self, "transport_rail_id", rail)
        object.__setattr__(self, "payload_elements", p_elems)
        object.__setattr__(self, "element_bits", e_bits)
        object.__setattr__(self, "packed_bytes", p_bytes)
        object.__setattr__(self, "partition_shards", shards)
        object.__setattr__(self, "local_copy_bytes", local_copies)
        object.__setattr__(self, "peer_matrix_bytes", peer_mat)

    @property
    def group_axis(self) -> MeshAxis:
        """Canonical parallel mesh axis owning this collective group."""
        return self.axis

    @property
    def group_size(self) -> int:
        """Resolved participant count of this collective group."""
        return len(self.group_ranks) if self.group_ranks else self.group_width

    @property
    def total_directed_bytes(self) -> int:
        """Total off-diagonal directed payload bytes declared across peer edges."""
        if self.directed_peer_bytes:
            return sum(nbytes for _, _, nbytes in self.directed_peer_bytes)
        if self.peer_matrix_bytes:
            return sum(nbytes for row in self.peer_matrix_bytes for nbytes in row)
        return 0

    @property
    def total_local_copy_bytes(self) -> int:
        """Total diagonal local-copy bytes retained per rank separately from network transfers."""
        return sum(self.local_copy_bytes)

    def directed_bytes_from(self, rank: int) -> int:
        """Outgoing off-diagonal directed payload bytes for ``rank``."""
        target = int(rank)
        if self.directed_peer_bytes:
            return sum(nbytes for src, _, nbytes in self.directed_peer_bytes if src == target)
        if self.group_ranks and target not in self.group_ranks:
            return 0
        return self.directional_bytes_per_rank

BITS_PER_BYTE = 8


def _resolve_elem_bits(elem_bytes: int | float | Fraction) -> int:
    """Validate positive element byte width and return its exact integral bit width."""
    if isinstance(elem_bytes, bool):
        raise ModelingError(f"reshard_elem_bytes_invalid:{elem_bytes!r}")
    if isinstance(elem_bytes, int):
        return _int(elem_bytes, "reshard_elem_bytes_invalid", minimum=1) * BITS_PER_BYTE
    if isinstance(elem_bytes, Fraction):
        if elem_bytes <= 0:
            raise ModelingError(f"reshard_elem_bytes_invalid:{elem_bytes!r}")
        bits = elem_bytes * BITS_PER_BYTE
    else:
        eb_f = _positive_float(elem_bytes, "reshard_elem_bytes_invalid", allow_zero=False)
        bits = Fraction(str(eb_f)) * BITS_PER_BYTE
    if bits.denominator != 1 or bits.numerator < 1:
        raise ModelingError(f"reshard_elem_bits_non_integral:{elem_bytes!r}")
    return bits.numerator


def _pack_packet_bytes(elems: int, elem_bits: int) -> int:
    """Minimum whole bytes required to transmit one physical packet of ``elems`` elements."""
    if elems <= 0:
        return 0
    return (elems * elem_bits + BITS_PER_BYTE - 1) // BITS_PER_BYTE


def _axis_shard_sizes(dim_size: int, parts: int) -> tuple[int, ...]:
    """Partition one tensor axis of length ``dim_size`` across ``parts`` ranks (quotient+remainder)."""
    if parts <= 0:
        return ()
    if dim_size <= 0:
        return (0,) * parts
    quot, rem = divmod(dim_size, parts)
    return tuple(quot + (1 if idx < rem else 0) for idx in range(parts))


def _exact_collective_shards(
    logical_shape: tuple[int, ...],
    elem_bits: int,
    *,
    phases: int,
    group_width: int,
    dim: int | None = None,
) -> tuple[int, bool, int, tuple[int, ...]]:
    """Derive exact per-rank shards along ``dim`` (or flat elements when unbound), packing each packet once."""
    elems = math.prod(logical_shape) if logical_shape else 0
    if elems <= 0 or group_width <= 1 or phases <= 0:
        zeros = (0,) * max(1, group_width)
        return 0, False, 0, zeros
    if dim is not None and 0 <= dim < len(logical_shape):
        axis_len = logical_shape[dim]
        other_elems = math.prod(size for idx, size in enumerate(logical_shape) if idx != dim)
        shard_elems = tuple(cnt * other_elems for cnt in _axis_shard_sizes(axis_len, group_width))
        exact_uniform = (axis_len % group_width == 0)
    else:
        shard_elems = _axis_shard_sizes(elems, group_width)
        exact_uniform = (elems % group_width == 0)
    shards = tuple(_pack_packet_bytes(cnt, elem_bits) for cnt in shard_elems)
    packed_total = sum(shards)
    if exact_uniform:
        dir_bytes = phases * (group_width - 1) * shards[0]
    else:
        total_group_bytes = phases * (group_width - 1) * packed_total
        dir_bytes = (total_group_bytes + group_width - 1) // group_width
    return dir_bytes, exact_uniform, packed_total, shards


def _axis_intervals(dim_size: int, parts: int) -> tuple[tuple[int, int], ...]:
    """Return half-open ``[start, end)`` coordinate intervals along one tensor axis."""
    intervals: list[tuple[int, int]] = []
    cursor = 0
    for size in _axis_shard_sizes(dim_size, parts):
        intervals.append((cursor, cursor + size))
        cursor += size
    return tuple(intervals)


def _exact_transpose_shards(
    logical_shape: tuple[int, ...],
    elem_bits: int,
    group_width: int,
    resolved_ranks: tuple[int, ...],
    explicit_edges: tuple[tuple[int, int, int], ...],
    *,
    src_dim: int | None = None,
    dst_dim: int | None = None,
    src_ranks: tuple[int, ...] = (),
    dst_ranks: tuple[int, ...] = (),
    same_axis_partition: bool = False,
) -> tuple[
    int,
    bool,
    int,
    tuple[int, ...],
    tuple[tuple[int, int, int], ...],
    tuple[int, ...],
    tuple[tuple[int, ...], ...],
]:
    """Intersect source and destination shard intervals in tensor coordinates by physical rank owner."""
    raw_src_ranks = src_ranks or resolved_ranks
    raw_dst_ranks = dst_ranks or resolved_ranks
    if src_ranks and dst_ranks and src_ranks != dst_ranks:
        if len(raw_src_ranks) != group_width:
            raise ModelingError(f"reshard_group_ranks_width_mismatch:{len(raw_src_ranks)}:{group_width}")
        if len(raw_dst_ranks) != group_width:
            raise ModelingError(f"reshard_group_ranks_width_mismatch:{len(raw_dst_ranks)}:{group_width}")
    has_physical_ranks = len(raw_src_ranks) == group_width and len(raw_dst_ranks) == group_width
    src_owners = raw_src_ranks if has_physical_ranks else tuple(range(group_width))
    dst_owners = raw_dst_ranks if has_physical_ranks else tuple(range(group_width))
    rank_order = (
        tuple(dict.fromkeys((*resolved_ranks, *src_owners, *dst_owners)))
        if has_physical_ranks
        else tuple(range(group_width))
    )
    n_ranks = len(rank_order)
    elems = math.prod(logical_shape) if logical_shape else 0
    if elems <= 0 or group_width <= 1:
        zeros = (0,) * max(1, n_ranks)
        return 0, False, 0, zeros, explicit_edges, zeros, ()
    ndim = len(logical_shape)
    bound_src = src_dim is not None and 0 <= src_dim < ndim
    bound_dst = dst_dim is not None and 0 <= dst_dim < ndim
    if bound_src and bound_dst and src_dim == dst_dim:
        axis_len = logical_shape[src_dim]
        other_elems = math.prod(
            size for idx, size in enumerate(logical_shape) if idx != src_dim
        )
        src_iv = _axis_intervals(axis_len, group_width)
        dst_iv = _axis_intervals(axis_len, group_width)
        rect_elems = tuple(
            tuple(
                max(0, min(s_hi, d_hi) - max(s_lo, d_lo)) * other_elems
                for d_lo, d_hi in dst_iv
            )
            for s_lo, s_hi in src_iv
        )
    elif bound_src and bound_dst and src_dim != dst_dim:
        src_axis_len = logical_shape[src_dim]
        dst_axis_len = logical_shape[dst_dim]
        other_elems = math.prod(
            size for idx, size in enumerate(logical_shape)
            if idx != src_dim and idx != dst_dim
        )
        src_lens = _axis_shard_sizes(src_axis_len, group_width)
        dst_lens = _axis_shard_sizes(dst_axis_len, group_width)
        rect_elems = tuple(
            tuple(s_len * d_len * other_elems for d_len in dst_lens)
            for s_len in src_lens
        )
    elif same_axis_partition:
        src_iv = _axis_intervals(elems, group_width)
        dst_iv = _axis_intervals(elems, group_width)
        rect_elems = tuple(
            tuple(
                max(0, min(s_hi, d_hi) - max(s_lo, d_lo))
                for d_lo, d_hi in dst_iv
            )
            for s_lo, s_hi in src_iv
        )
    else:
        src_elems = _axis_shard_sizes(elems, group_width)
        rect_elems = tuple(_axis_shard_sizes(s_el, group_width) for s_el in src_elems)
    pair_elems: dict[tuple[int, int], int] = {}
    for s_idx, row in enumerate(rect_elems):
        s_rank = src_owners[s_idx]
        for d_idx, cnt in enumerate(row):
            if cnt > 0:
                key = (s_rank, dst_owners[d_idx])
                pair_elems[key] = pair_elems.get(key, 0) + cnt
    local_copies = tuple(
        _pack_packet_bytes(pair_elems.get((r, r), 0), elem_bits)
        for r in rank_order
    )
    peer_matrix = tuple(
        tuple(
            0 if s_r == d_r else _pack_packet_bytes(pair_elems.get((s_r, d_r), 0), elem_bits)
            for d_r in rank_order
        )
        for s_r in rank_order
    )
    first_cell = pair_elems.get((rank_order[0], rank_order[0]), 0)
    exact_uniform = (
        n_ranks == group_width
        and first_cell > 0
        and all(
            pair_elems.get((s_r, d_r), 0) == first_cell
            for s_r in rank_order
            for d_r in rank_order
        )
    )
    if exact_uniform:
        cell_b = local_copies[0]
        shards = (cell_b,) * group_width
        return (group_width - 1) * cell_b, True, group_width * cell_b, shards, explicit_edges, local_copies, ()
    total_off = sum(nbytes for row in peer_matrix for nbytes in row)
    dir_bytes = (total_off + n_ranks - 1) // n_ranks
    edges = explicit_edges
    if not edges and has_physical_ranks:
        edges = tuple(
            (rank_order[s_idx], rank_order[d_idx], peer_matrix[s_idx][d_idx])
            for s_idx in range(n_ranks)
            for d_idx in range(n_ranks)
            if s_idx != d_idx and peer_matrix[s_idx][d_idx] > 0
        )
    rank_shards = tuple(local_copies[i] + sum(peer_matrix[i]) for i in range(n_ranks))
    packed_total = sum(rank_shards)
    return dir_bytes, False, packed_total, rank_shards, edges, local_copies, peer_matrix


def _same_bound_sharding(src_s: tuple[AxisPartition, ...], dst_s: tuple[AxisPartition, ...]) -> bool:
    """Return True when ``src_s`` and ``dst_s`` partition identical bound tensor coordinates on identical mesh axes."""
    if len(src_s) != len(dst_s) or not src_s:
        return False
    return all(
        sp.mesh_axis == dp.mesh_axis
        and sp.shard_width == dp.shard_width
        and sp.replication_factor == dp.replication_factor
        and sp.dim is not None
        and sp.dim == dp.dim
        for sp, dp in zip(src_s, dst_s, strict=False)
    )


def _build_transpose_reshard(
    s0: AxisPartition,
    d0: AxisPartition,
    logical_shape: tuple[int, ...],
    elems: int,
    elem_bits: int,
    resolved_ranks: tuple[int, ...],
    resolved_edges: tuple[tuple[int, int, int], ...],
    src_ranks: tuple[int, ...],
    dst_ranks: tuple[int, ...],
    common_kw: dict[str, Any],
    *,
    remote_bytes: int | None,
    asymmetric: bool,
    same_axis_partition: bool,
    reason: str,
) -> ReshardAction:
    """Derive exact transpose or physical-owner-permutation ReshardAction via coordinate intersection."""
    w = d0.shard_width
    a2a_kw = dict(common_kw)
    a2a_geom: dict[str, Any] = {}
    eff_width = max(w, len(resolved_ranks)) if resolved_ranks else w
    if remote_bytes is not None:
        a2a_b, a2a_irred = remote_bytes, remote_bytes > 0
    else:
        a2a_b, exact_shard, packed_b, shards, a2a_edges, local_copies, peer_mat = _exact_transpose_shards(
            logical_shape, elem_bits, w, resolved_ranks, resolved_edges,
            src_dim=s0.dim, dst_dim=d0.dim,
            src_ranks=src_ranks, dst_ranks=dst_ranks,
            same_axis_partition=same_axis_partition,
        )
        a2a_irred = exact_shard and a2a_b > 0
        a2a_kw["directed_peer_bytes"] = a2a_edges
        a2a_geom = {
            "payload_elements": elems,
            "element_bits": elem_bits,
            "packed_bytes": packed_b,
            "partition_shards": shards,
            "local_copy_bytes": local_copies,
            "peer_matrix_bytes": peer_mat,
        }
    a2a_kind: ReshardCollectiveKind = "alltoallv" if (
        asymmetric or bool(a2a_kw["directed_peer_bytes"]) or bool(a2a_geom.get("peer_matrix_bytes"))
    ) else "alltoall"
    return ReshardAction(a2a_kind, d0.mesh_axis, eff_width, a2a_b, a2a_irred, reason, **a2a_kw, **a2a_geom)


def derive_reshard(
    src: TensorShardingSpec,
    dst: TensorShardingSpec,
    *,
    elem_bytes: int | float | Fraction,
    ep_remote_fraction: float | None = None,
    pp_stage_delta: int = 0,
    remote_slice_shape: tuple[int, ...] | None = None,
    peer_slices: Sequence[int] | None = None,
    op_id: str = "",
    group_ranks: Sequence[int] = (),
    directed_peer_bytes: Sequence[tuple[int, int, int]] = (),
    source_stage: int | None = None,
    destination_stage: int | None = None,
    transport_rail_id: int | str | None = None,
    asymmetric: bool = False,
) -> ReshardAction:
    """[Cohesive-Pipeline] Single-source algebraic derivation of collective kind and directional bytes per rank."""
    if not isinstance(src, TensorShardingSpec) or not isinstance(dst, TensorShardingSpec):
        raise ModelingError("reshard_spec_invalid")
    elem_bits = _resolve_elem_bits(elem_bytes)
    frac: float | None = None
    if ep_remote_fraction is not None:
        frac = _positive_float(ep_remote_fraction, "reshard_ep_remote_fraction_invalid", allow_zero=True)
        if frac > 1.0:
            raise ModelingError(f"reshard_param_invalid:ep={frac}:pp={pp_stage_delta!r}")
    if isinstance(pp_stage_delta, bool) or not isinstance(pp_stage_delta, int):
        raise ModelingError(f"reshard_param_invalid:ep={frac}:pp={pp_stage_delta!r}")
    if remote_slice_shape is not None and peer_slices is not None:
        raise ModelingError("reshard_slice_spec_conflict")
    explicit_ranks = tuple(group_ranks)
    src_ranks = src.group_ranks or explicit_ranks or dst.group_ranks
    dst_ranks = dst.group_ranks or explicit_ranks or src.group_ranks
    resolved_ranks = (
        tuple(dict.fromkeys((*explicit_ranks, *src.group_ranks, *dst.group_ranks)))
        if (explicit_ranks or src.group_ranks or dst.group_ranks)
        else ()
    )
    resolved_edges = tuple(directed_peer_bytes)
    common_kw: dict[str, Any] = {
        "op_id": op_id,
        "group_ranks": resolved_ranks,
        "directed_peer_bytes": resolved_edges,
        "source_stage": source_stage,
        "destination_stage": destination_stage,
        "transport_rail_id": transport_rail_id,
    }
    remote_bytes: int | None = None
    remote_elems: int | None = None
    if remote_slice_shape is not None:
        r_shape = tuple(_int(d, "reshard_remote_slice_shape_invalid", minimum=0) for d in remote_slice_shape)
        remote_elems = math.prod(r_shape) if r_shape else 0
        remote_bytes = _pack_packet_bytes(remote_elems, elem_bits)
    elif peer_slices is not None:
        if isinstance(peer_slices, (str, bytes)) or not isinstance(peer_slices, Sequence):
            raise ModelingError("reshard_peer_slices_invalid")
        counts = tuple(_int(k, "reshard_peer_slices_invalid", minimum=0) for k in peer_slices)
        remote_elems = sum(counts)
        remote_bytes = sum(_pack_packet_bytes(k, elem_bits) for k in counts)
    logical_shape = src.logical_shape
    elems = math.prod(logical_shape) if logical_shape else 0
    if pp_stage_delta != 0:
        pp_bytes = remote_bytes if remote_bytes is not None else _pack_packet_bytes(elems, elem_bits)
        eff_dst = destination_stage
        if eff_dst is None and source_stage is not None and source_stage + pp_stage_delta >= 0:
            eff_dst = source_stage + pp_stage_delta
        return ReshardAction(
            "p2p", "pp", 2, pp_bytes, pp_bytes > 0, "pp_stage_p2p",
            **{
                **common_kw,
                "destination_stage": eff_dst,
                "payload_elements": remote_elems if remote_elems is not None else elems,
                "element_bits": elem_bits,
                "packed_bytes": pp_bytes,
            },
        )
    src_p = next((p for p in src.partitions if p.is_partial_sum), None)
    src_s, dst_s = (tuple(p for p in s.partitions if p.mesh_axis != "replicated" and p.shard_width > 1 and not p.is_partial_sum) for s in (src, dst))
    same_sharding = src_s == dst_s or _same_bound_sharding(src_s, dst_s)
    same_owner_order = src_ranks == dst_ranks
    if same_owner_order and (src.partitions == dst.partitions or (src_p is None and same_sharding)):
        p0 = src_p or (src_s[0] if src_s else None)
        return ReshardAction("none", p0.mesh_axis if p0 else "replicated", p0.shard_width if p0 else 1, 0, False, "identical_sharding", **common_kw)
    if src_p is None and not src_s and not dst_s:
        if not dst_ranks or set(dst_ranks).issubset(src_ranks):
            return ReshardAction("none", "replicated", 1, 0, False, "identical_sharding", **common_kw)
        full_b = remote_bytes if remote_bytes is not None else _pack_packet_bytes(elems, elem_bits)
        src_set = set(src_ranks)
        rep_edges = resolved_edges or tuple(
            (src_ranks[idx % len(src_ranks)], d_r, full_b)
            for idx, d_r in enumerate(dst_ranks)
            if d_r not in src_set and full_b > 0
        )
        rep_local = tuple(full_b if (r in src_set and r in dst_ranks) else 0 for r in resolved_ranks)
        total_off = sum(b for _, _, b in rep_edges)
        n_rep = max(1, len(resolved_ranks))
        dir_b = (total_off + n_rep - 1) // n_rep
        rep_kw = {**common_kw, "directed_peer_bytes": rep_edges}
        return ReshardAction(
            "alltoallv" if rep_edges else "none", "replicated", n_rep, dir_b, False,
            "replicated_rank_transfer",
            **rep_kw,
            payload_elements=remote_elems if remote_elems is not None else elems,
            element_bits=elem_bits,
            packed_bytes=full_b,
            local_copy_bytes=rep_local,
        )
    if src_p is None and src_s and dst_s and same_sharding and not same_owner_order:
        return _build_transpose_reshard(
            src_s[0], dst_s[0], logical_shape, elems, elem_bits,
            resolved_ranks, resolved_edges, src_ranks, dst_ranks, common_kw,
            remote_bytes=remote_bytes, asymmetric=asymmetric,
            same_axis_partition=True, reason="rank_permutation_reshard",
        )
    if src_p is not None:
        dst_match = next((p for p in dst_s if p.mesh_axis == src_p.mesh_axis), None)
        w, axis, is_rs = src_p.shard_width, src_p.mesh_axis, dst_match is not None
        target_dim = dst_match.dim if dst_match is not None else src_p.dim
        geom_kw: dict[str, Any] = {}
        if remote_bytes is not None:
            coll_b, coll_irred = remote_bytes, w > 1 and remote_bytes > 0
        elif w > 1:
            coll_b, exact_shard, packed_b, shards = _exact_collective_shards(
                logical_shape, elem_bits, phases=1 if is_rs else 2, group_width=w, dim=target_dim,
            )
            coll_irred = exact_shard and coll_b > 0
            geom_kw = {
                "payload_elements": elems,
                "element_bits": elem_bits,
                "packed_bytes": packed_b,
                "partition_shards": shards,
            }
        else:
            coll_b, coll_irred = 0, False
            packed_b = _pack_packet_bytes(elems, elem_bits)
            geom_kw = {
                "payload_elements": elems,
                "element_bits": elem_bits,
                "packed_bytes": packed_b,
                "partition_shards": (packed_b,),
            }
        return ReshardAction(
            "reduce_scatter" if is_rs else "allreduce", axis, w, coll_b, coll_irred,
            "partial_sum_reduce_scatter" if is_rs else "partial_sum_allreduce",
            **common_kw, **geom_kw,
        )
    if not src_s:
        return ReshardAction("local_slice", dst_s[0].mesh_axis, dst_s[0].shard_width, 0, False, "replicated_to_sharded_local_slice", **common_kw)
    if not dst_s:
        w = src_s[0].shard_width
        ag_geom: dict[str, Any] = {}
        if remote_bytes is not None:
            ag_b, ag_irred = remote_bytes, remote_bytes > 0
        else:
            ag_b, exact_shard, packed_b, shards = _exact_collective_shards(
                logical_shape, elem_bits, phases=1, group_width=w, dim=src_s[0].dim,
            )
            ag_irred = exact_shard and ag_b > 0
            ag_geom = {
                "payload_elements": elems,
                "element_bits": elem_bits,
                "packed_bytes": shards[0] if exact_shard else packed_b,
                "partition_shards": shards,
            }
        return ReshardAction("allgather", src_s[0].mesh_axis, w, ag_b, ag_irred, "sharded_to_replicated_allgather", **common_kw, **ag_geom)
    if ep := next((p for p in (*dst_s, *src_s) if p.mesh_axis == "ep"), None):
        ep_dim = src_s[0].dim if src_s and src_s[0].dim is not None else ep.dim
        ep_geom: dict[str, Any] = {}
        if remote_bytes is not None:
            ep_b, ep_irred = remote_bytes, remote_bytes > 0
        elif frac is None:
            ep_b, exact_shard, packed_b, shards = _exact_collective_shards(
                logical_shape, elem_bits, phases=1, group_width=ep.shard_width, dim=ep_dim,
            )
            ep_irred = ep.shard_width > 1 and exact_shard and ep_b > 0
            ep_geom = {
                "payload_elements": elems,
                "element_bits": elem_bits,
                "packed_bytes": packed_b,
                "partition_shards": shards,
            }
        elif frac == 0.0:
            ep_b, ep_irred = 0, False
            ep_geom = {"payload_elements": 0, "element_bits": elem_bits, "packed_bytes": 0}
        elif frac == 1.0:
            ep_b = _pack_packet_bytes(elems, elem_bits)
            ep_irred = ep_b > 0
            ep_geom = {"payload_elements": elems, "element_bits": elem_bits, "packed_bytes": ep_b}
        else:
            expected_bytes = Fraction(elems * elem_bits, BITS_PER_BYTE) * Fraction(str(frac))
            ep_b, ep_irred = int(expected_bytes), False
        ep_kind: ReshardCollectiveKind = "alltoallv" if asymmetric else "alltoall"
        return ReshardAction(ep_kind, "ep", ep.shard_width, ep_b, ep_irred, "ep_alltoall_reshard", **common_kw, **ep_geom)
    s0, d0 = src_s[0], dst_s[0]
    if s0.mesh_axis == d0.mesh_axis and s0.shard_width == d0.shard_width:
        return _build_transpose_reshard(
            s0, d0, logical_shape, elems, elem_bits,
            resolved_ranks, resolved_edges, src_ranks, dst_ranks, common_kw,
            remote_bytes=remote_bytes, asymmetric=asymmetric,
            same_axis_partition=False, reason="same_axis_dim_transpose_alltoall",
        )
    w = s0.shard_width
    cross_geom: dict[str, Any] = {}
    if remote_bytes is not None:
        ag_b, ag_irred = remote_bytes, remote_bytes > 0
    else:
        ag_b, exact_shard, packed_b, shards = _exact_collective_shards(
            logical_shape, elem_bits, phases=1, group_width=w, dim=s0.dim,
        )
        ag_irred = exact_shard and ag_b > 0
        cross_geom = {
            "payload_elements": elems,
            "element_bits": elem_bits,
            "packed_bytes": shards[0] if exact_shard else packed_b,
            "partition_shards": shards,
        }
    return ReshardAction("allgather", s0.mesh_axis, w, ag_b, ag_irred, "cross_axis_reshard_allgather", **common_kw, **cross_geom)


def expert_tp_groups(
    topology: Any, *, replica: int = 0, stage: int = 0,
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
    if table:
        ep_pos = {
            int(rank): pos
            for ep_group in table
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
    machine: Any, parallel: Any, *, stage: int, width: int, stride: int = 1,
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
    machine: Any, parallel: Any, *, stage: int, stride: int = 1,
) -> dict[tuple[int, int, int, int], list[int]]:
    buckets: dict[tuple[int, int, int, int], list[int]] = {}
    ext_dp = max(1, int(parallel.external_dp or 1))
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
