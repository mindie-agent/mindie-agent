# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Layer geometry, feasibility verdicts, dual-track bounds, and macro wall triggers.

[Role] Define immutable L0 contracts for engineering attribution, dual-track
  bound summaries, physical feasibility verdicts, resolved layer geometry,
  and macro wall classification.
[Invariants] Strictly frozen dataclasses; zero inference-engine vendor imports.
[Timeouts & Locks] Pure in-memory validation; no I/O or locks.
[Side-Effect Policy] Immutable records.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Metric, Slot

from .common import ModelingError
from .json_wire import WireEncoder, literal_names
from .model import LayerPlan, ModelSpec
from .parallel import ParallelSpec, local_kv_heads, local_query_heads
from .scenario_tradeoffs import (
    NONNEGATIVE,
    POSITIVE,
)
from .scenario_tradeoffs import (
    int_val as _int_val,
)
from .scenario_tradeoffs import (
    req_str as _req_str,
)

if TYPE_CHECKING:
    pass

_UNOBSERVED_INT: Metric[int] = Metric.unobserved()

BoundScope = Literal["current_op", "global_pre_lowering"]
BOUND_SCOPES = frozenset(literal_names(BoundScope))
EngineeringAttributionCategory = Literal["tune", "framework_integration", "extend_abi", "new_op", "unresolved"]
ENGINEERING_ATTRIBUTION_CATEGORIES = frozenset(literal_names(EngineeringAttributionCategory))

@dataclass(frozen=True, slots=True)
class _EngineeringAttributionRecordFields:
    region_id: str
    category: EngineeringAttributionCategory
    attributed_gain_ns: int
    abi_query_key: str = ""
    detail: str = ""


@dataclass(frozen=True, slots=True, init=False)
class EngineeringAttributionRecord(_EngineeringAttributionRecordFields):
    """One-way read-only post-witness ABI engineering attribution entry."""

    def __init__(
        self,
        region_id: str,
        category: EngineeringAttributionCategory,
        attributed_gain_ns: int,
        abi_query_key: str = '',
        detail: str = '',
    ) -> None:
        region_id = _req_str(region_id, "attribution_region_id_required")
        if category not in ENGINEERING_ATTRIBUTION_CATEGORIES or not isinstance(abi_query_key, str) or not isinstance(detail, str):
            raise ModelingError(f"attribution_field_invalid:{category!r}")
        attributed_gain_ns = _int_val(attributed_gain_ns, "attribution_gain_invalid", minimum=NONNEGATIVE)
        _EngineeringAttributionRecordFields.__init__(
            self,
            region_id=region_id,
            category=category,
            attributed_gain_ns=attributed_gain_ns,
            abi_query_key=abi_query_key,
            detail=detail,
        )

@dataclass(frozen=True, slots=True)
class _DualTrackBoundSummaryFields:
    t_sim_ns: int
    l_global_ns: int
    l_cur_ship_ns: int
    l_cur_fused_ns: int
    u_cur_ns: int
    u_fused_ns: int
    t_obs_ns: Metric[int] = Metric.unobserved()
    bound_scope: BoundScope = "global_pre_lowering"
    attributions: tuple[EngineeringAttributionRecord, ...] = ()


@dataclass(frozen=True, slots=True, init=False)
class DualTrackBoundSummary(_DualTrackBoundSummaryFields):
    """Separated pre-lowering, current-op, witness, and observed bounds (zero clamping)."""

    def __init__(
        self,
        t_sim_ns: int,
        l_global_ns: int,
        l_cur_ship_ns: int,
        l_cur_fused_ns: int,
        u_cur_ns: int,
        u_fused_ns: int,
        t_obs_ns: Metric[int] = _UNOBSERVED_INT,
        bound_scope: BoundScope = 'global_pre_lowering',
        attributions: tuple[EngineeringAttributionRecord, ...] = (),
    ) -> None:
        _int_val(t_sim_ns, "dual_track_t_sim_ns_invalid", minimum=NONNEGATIVE)
        _int_val(l_global_ns, "dual_track_l_global_ns_invalid", minimum=NONNEGATIVE)
        _int_val(l_cur_ship_ns, "dual_track_l_cur_ship_ns_invalid", minimum=NONNEGATIVE)
        _int_val(l_cur_fused_ns, "dual_track_l_cur_fused_ns_invalid", minimum=NONNEGATIVE)
        _int_val(u_cur_ns, "dual_track_u_cur_ns_invalid", minimum=NONNEGATIVE)
        _int_val(u_fused_ns, "dual_track_u_fused_ns_invalid", minimum=NONNEGATIVE)
        if t_obs_ns.status == "present":
            _int_val(t_obs_ns.value, "dual_track_t_obs_ns_invalid", minimum=NONNEGATIVE)
        attrs = tuple(attributions)
        if bound_scope not in BOUND_SCOPES or any(not isinstance(item, EngineeringAttributionRecord) for item in attrs):
            raise ModelingError(f"dual_track_contract_invalid:{bound_scope!r}")
        attributions = attrs
        if not (l_global_ns <= l_cur_ship_ns <= u_cur_ns <= t_sim_ns):
            raise ModelingError("dual_track_left_chain_violated")
        if not (l_global_ns <= l_cur_fused_ns <= u_fused_ns <= u_cur_ns):
            raise ModelingError("dual_track_right_chain_violated")
        if sum(item.attributed_gain_ns for item in attrs) != t_sim_ns - u_fused_ns:
            raise ModelingError("dual_track_attribution_conservation_violated")
        _DualTrackBoundSummaryFields.__init__(
            self,
            t_sim_ns=t_sim_ns,
            l_global_ns=l_global_ns,
            l_cur_ship_ns=l_cur_ship_ns,
            l_cur_fused_ns=l_cur_fused_ns,
            u_cur_ns=u_cur_ns,
            u_fused_ns=u_fused_ns,
            t_obs_ns=t_obs_ns,
            bound_scope=bound_scope,
            attributions=attributions,
        )
    @property
    def gap_global_ns(self) -> int: return self.t_sim_ns - self.l_global_ns
    @property
    def gap_cur_op_ns(self) -> int: return self.t_sim_ns - self.l_cur_ship_ns
    @property
    def gap_witness_fused_ns(self) -> int: return self.t_sim_ns - self.u_fused_ns
    @property
    def gap_sim_vs_obs_ns(self) -> Metric[int]:
        if self.t_obs_ns.status == "present":
            return Metric.present(self.t_obs_ns.value - self.t_sim_ns)
        return Metric(self.t_obs_ns.status, ())
    @property
    def fusion_breakthrough_ns(self) -> int: return max(0, self.l_cur_ship_ns - self.u_fused_ns)

    def wire_fields(self, encode: WireEncoder) -> JsonObject:
        return {
            "t_sim_ns": encode(self.t_sim_ns),
            "l_global_ns": encode(self.l_global_ns),
            "l_cur_ship_ns": encode(self.l_cur_ship_ns),
            "l_cur_fused_ns": encode(self.l_cur_fused_ns),
            "u_cur_ns": encode(self.u_cur_ns),
            "u_fused_ns": encode(self.u_fused_ns),
            "t_obs_ns": encode(self.t_obs_ns),
            "bound_scope": encode(self.bound_scope),
            "attributions": encode(self.attributions),
        }


_MLA_ATTENTION_KINDS = frozenset({"mla", "mla_dsa", "dsa"})
_WINDOW_FALLBACK_ATTENTION_KINDS = frozenset({"mla", "mla_dsa", "dsa", "swa"})


@dataclass(frozen=True, slots=True)
class _PhysicalFeasibilityVerdictFields:
    feasible: bool
    reason_code: str = ""
    detail: str = ""
    required_sram_bytes: int = 0
    available_sram_bytes: int = 0


@dataclass(frozen=True, slots=True, init=False)
class PhysicalFeasibilityVerdict(_PhysicalFeasibilityVerdictFields):
    """Pure hardware physical feasibility verdict (zero software-ABI checks, zero SRAM clamping)."""

    def __init__(
        self,
        feasible: bool,
        reason_code: str = '',
        detail: str = '',
        required_sram_bytes: int = 0,
        available_sram_bytes: int = 0,
    ) -> None:
        if not isinstance(feasible, bool):
            raise ValueError(f"physical_feasibility_feasible_must_be_bool:{type(feasible).__name__}")
        if not isinstance(reason_code, str) or not isinstance(detail, str):
            raise ValueError("physical_feasibility_text_fields_must_be_str")
        req = _int_val(required_sram_bytes, "physical_feasibility_required_sram_invalid", minimum=NONNEGATIVE)
        avail = _int_val(available_sram_bytes, "physical_feasibility_available_sram_invalid", minimum=NONNEGATIVE)
        required_sram_bytes = req
        available_sram_bytes = avail
        if avail > 0 and req > avail and feasible:
            raise ValueError("physical_feasibility_sram_overflow_must_be_infeasible")
        _PhysicalFeasibilityVerdictFields.__init__(
            self,
            feasible=feasible,
            reason_code=reason_code,
            detail=detail,
            required_sram_bytes=required_sram_bytes,
            available_sram_bytes=available_sram_bytes,
        )


@dataclass(frozen=True, slots=True)
class _ResolvedLayerGeometryFields:
    layer_index: int
    attention_type: str
    ffn_type: str
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    local_q_heads: int
    local_kv_heads: int
    head_dim: int
    v_head_dim: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_rope_head_dim: int
    qk_nope_head_dim: int
    intermediate_size: int
    moe_intermediate_size: int
    num_routed_experts: int
    num_experts_per_tok: int
    num_shared_experts: int
    shared_expert_intermediate_size: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    sliding_window: int
    tp: int
    ep: int
    dp: int
    pp: int
    dcp: int
    pcp: int


@dataclass(frozen=True, slots=True, init=False)
class ResolvedLayerGeometry(_ResolvedLayerGeometryFields):
    """Single-source normalized layer geometry derived from ``ModelSpec``, ``LayerPlan``, and ``ParallelSpec``."""

    def __init__(
        self,
        layer_index: int,
        attention_type: str,
        ffn_type: str,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        local_q_heads: int,
        local_kv_heads: int,
        head_dim: int,
        v_head_dim: int,
        q_lora_rank: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        qk_nope_head_dim: int,
        intermediate_size: int,
        moe_intermediate_size: int,
        num_routed_experts: int,
        num_experts_per_tok: int,
        num_shared_experts: int,
        shared_expert_intermediate_size: int,
        linear_num_key_heads: int,
        linear_num_value_heads: int,
        linear_key_head_dim: int,
        linear_value_head_dim: int,
        linear_conv_kernel_dim: int,
        index_n_heads: int,
        index_head_dim: int,
        index_topk: int,
        sliding_window: int,
        tp: int,
        ep: int,
        dp: int,
        pp: int,
        dcp: int,
        pcp: int,
    ) -> None:
        attention_type = _req_str(attention_type, "layer_geometry_attention_required")
        ffn_type = _req_str(ffn_type, "layer_geometry_ffn_required")
        _int_val(layer_index, "layer_geometry_layer_index_invalid", minimum=NONNEGATIVE)
        _int_val(hidden_size, "layer_geometry_hidden_size_invalid", minimum=NONNEGATIVE)
        _int_val(num_heads, "layer_geometry_num_heads_invalid", minimum=NONNEGATIVE)
        _int_val(num_kv_heads, "layer_geometry_num_kv_heads_invalid", minimum=NONNEGATIVE)
        _int_val(local_q_heads, "layer_geometry_local_q_heads_invalid", minimum=NONNEGATIVE)
        _int_val(local_kv_heads, "layer_geometry_local_kv_heads_invalid", minimum=NONNEGATIVE)
        _int_val(head_dim, "layer_geometry_head_dim_invalid", minimum=NONNEGATIVE)
        _int_val(v_head_dim, "layer_geometry_v_head_dim_invalid", minimum=NONNEGATIVE)
        _int_val(q_lora_rank, "layer_geometry_q_lora_rank_invalid", minimum=NONNEGATIVE)
        _int_val(kv_lora_rank, "layer_geometry_kv_lora_rank_invalid", minimum=NONNEGATIVE)
        _int_val(qk_rope_head_dim, "layer_geometry_qk_rope_head_dim_invalid", minimum=NONNEGATIVE)
        _int_val(qk_nope_head_dim, "layer_geometry_qk_nope_head_dim_invalid", minimum=NONNEGATIVE)
        _int_val(intermediate_size, "layer_geometry_intermediate_size_invalid", minimum=NONNEGATIVE)
        _int_val(moe_intermediate_size, "layer_geometry_moe_intermediate_size_invalid", minimum=NONNEGATIVE)
        _int_val(num_routed_experts, "layer_geometry_num_routed_experts_invalid", minimum=NONNEGATIVE)
        _int_val(num_experts_per_tok, "layer_geometry_num_experts_per_tok_invalid", minimum=NONNEGATIVE)
        _int_val(num_shared_experts, "layer_geometry_num_shared_experts_invalid", minimum=NONNEGATIVE)
        _int_val(shared_expert_intermediate_size, "layer_geometry_shared_expert_intermediate_size_invalid", minimum=NONNEGATIVE)
        _int_val(linear_num_key_heads, "layer_geometry_linear_num_key_heads_invalid", minimum=NONNEGATIVE)
        _int_val(linear_num_value_heads, "layer_geometry_linear_num_value_heads_invalid", minimum=NONNEGATIVE)
        _int_val(linear_key_head_dim, "layer_geometry_linear_key_head_dim_invalid", minimum=NONNEGATIVE)
        _int_val(linear_value_head_dim, "layer_geometry_linear_value_head_dim_invalid", minimum=NONNEGATIVE)
        _int_val(linear_conv_kernel_dim, "layer_geometry_linear_conv_kernel_dim_invalid", minimum=NONNEGATIVE)
        _int_val(index_n_heads, "layer_geometry_index_n_heads_invalid", minimum=NONNEGATIVE)
        _int_val(index_head_dim, "layer_geometry_index_head_dim_invalid", minimum=NONNEGATIVE)
        _int_val(index_topk, "layer_geometry_index_topk_invalid", minimum=NONNEGATIVE)
        _int_val(sliding_window, "layer_geometry_sliding_window_invalid", minimum=NONNEGATIVE)
        _int_val(tp, "layer_geometry_tp_invalid", minimum=POSITIVE)
        _int_val(ep, "layer_geometry_ep_invalid", minimum=POSITIVE)
        _int_val(dp, "layer_geometry_dp_invalid", minimum=POSITIVE)
        _int_val(pp, "layer_geometry_pp_invalid", minimum=POSITIVE)
        _int_val(dcp, "layer_geometry_dcp_invalid", minimum=POSITIVE)
        _int_val(pcp, "layer_geometry_pcp_invalid", minimum=POSITIVE)
        _ResolvedLayerGeometryFields.__init__(
            self,
            layer_index=layer_index,
            attention_type=attention_type,
            ffn_type=ffn_type,
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            local_q_heads=local_q_heads,
            local_kv_heads=local_kv_heads,
            head_dim=head_dim,
            v_head_dim=v_head_dim,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            qk_nope_head_dim=qk_nope_head_dim,
            intermediate_size=intermediate_size,
            moe_intermediate_size=moe_intermediate_size,
            num_routed_experts=num_routed_experts,
            num_experts_per_tok=num_experts_per_tok,
            num_shared_experts=num_shared_experts,
            shared_expert_intermediate_size=shared_expert_intermediate_size,
            linear_num_key_heads=linear_num_key_heads,
            linear_num_value_heads=linear_num_value_heads,
            linear_key_head_dim=linear_key_head_dim,
            linear_value_head_dim=linear_value_head_dim,
            linear_conv_kernel_dim=linear_conv_kernel_dim,
            index_n_heads=index_n_heads,
            index_head_dim=index_head_dim,
            index_topk=index_topk,
            sliding_window=sliding_window,
            tp=tp,
            ep=ep,
            dp=dp,
            pp=pp,
            dcp=dcp,
            pcp=pcp,
        )


def _find_layer_plan(model: ModelSpec, layer_idx: int) -> Slot[LayerPlan]:
    plans = model.layer_plans
    if not plans:
        if model.layers > 0 and layer_idx >= model.layers:
            raise ModelingError(f"layer_index_out_of_range:{layer_idx}:layers={model.layers}")
        return EMPTY_SLOT
    if layer_idx < len(plans) and plans[layer_idx].index == layer_idx:
        return Slot.of(plans[layer_idx])
    for plan in plans:
        if plan.index == layer_idx:
            return Slot.of(plan)
    raise ModelingError(f"layer_index_out_of_range:{layer_idx}:plans={len(plans)}")


def resolve_layer_geometry(
    model: ModelSpec,
    parallel: ParallelSpec,
    layer_idx: int,
) -> ResolvedLayerGeometry:
    """Resolve authoritative per-layer geometry from ``ModelSpec`` and ``ParallelSpec``."""
    idx = _int_val(layer_idx, "layer_geometry_index_invalid", minimum=NONNEGATIVE)
    lp = layer_slot.value if (layer_slot := _find_layer_plan(model, idx)).present else None
    attention_type = str((lp.attention if lp is not None and lp.attention else model.attention) or "gqa").strip().lower()
    ffn_type = str((lp.ffn if lp is not None and lp.ffn else model.ffn) or "dense").strip().lower()

    tp = max(1, int(parallel.tp))
    ep = max(1, int(parallel.ep))
    dp = max(1, int(parallel.dp))
    pp = max(1, int(parallel.pp))
    dcp = max(1, int(parallel.dcp))
    pcp = max(1, int(parallel.pcp))

    use_mla_fallback = model.mla.present and (lp is None or attention_type in _MLA_ATTENTION_KINDS)
    mla = (model.mla.value if model.mla.present else None) if use_mla_fallback else None
    q_lora_rank = int(lp.q_lora_rank) if (lp is not None and lp.q_lora_rank > 0) else (int(mla.q_lora_rank) if mla is not None else 0)
    kv_lora_rank = int(lp.kv_lora_rank) if (lp is not None and lp.kv_lora_rank > 0) else (int(mla.kv_lora_rank) if mla is not None else 0)
    qk_nope_head_dim = int(lp.qk_nope_head_dim) if (lp is not None and lp.qk_nope_head_dim > 0) else (int(mla.qk_nope_head_dim) if mla is not None else 0)
    qk_rope_head_dim = int(lp.qk_rope_head_dim) if (lp is not None and lp.qk_rope_head_dim > 0) else (int(mla.qk_rope_head_dim) if mla is not None else 0)

    num_heads = int(lp.num_heads) if (lp is not None and lp.num_heads > 0) else int(model.num_heads)
    num_kv_heads = int(lp.num_kv_heads) if (lp is not None and lp.num_kv_heads > 0) else int(model.num_kv_heads or num_heads)
    loc_q_heads = local_query_heads(num_heads, tp) if num_heads > 0 else 0
    loc_kv_heads = local_kv_heads(num_kv_heads, tp) if num_kv_heads > 0 else 0

    lin_kh = int(lp.linear_key_heads or lp.linear_heads or 0) if lp is not None else 0
    lin_vh = int(lp.linear_value_heads or lp.linear_heads or 0) if lp is not None else 0
    lin_vd = int(lp.linear_head_dim or 0) if lp is not None else 0
    lin_kd = int(lp.linear_key_head_dim or lp.linear_head_dim or 0) if lp is not None else 0
    lin_conv = int(lp.conv_kernel or 0) if lp is not None else 0

    head_dim = int(lp.head_dim) if (lp is not None and lp.head_dim > 0) else 0
    if head_dim <= 0:
        if attention_type in _MLA_ATTENTION_KINDS and (qk_nope_head_dim + qk_rope_head_dim) > 0:
            head_dim = qk_nope_head_dim + qk_rope_head_dim
        elif model.head_dim > 0:
            head_dim = int(model.head_dim)
        elif lin_kd > 0:
            head_dim = lin_kd

    if lp is not None and lp.v_head_dim > 0:
        v_head_dim = int(lp.v_head_dim)
    elif mla is not None and mla.v_head_dim > 0:
        v_head_dim = int(mla.v_head_dim)
    else:
        v_head_dim = head_dim

    intermediate_size = int(lp.intermediate_size) if (lp is not None and lp.intermediate_size > 0) else int(model.intermediate_size)
    if ffn_type == "moe":
        moe_inter = int(lp.moe_intermediate_size) if (lp is not None and lp.moe_intermediate_size > 0) else int(model.moe_intermediate_size or model.intermediate_size)
        routed_experts = int(lp.num_experts) if (lp is not None and lp.num_experts > 0) else int(model.num_experts)
        experts_per_tok = int(lp.top_k) if (lp is not None and lp.top_k > 0) else int(model.top_k)
        shared_experts = int(lp.num_shared_experts) if (lp is not None and lp.num_shared_experts > 0) else int(model.num_shared_experts)
        lp_shared_inter = int(lp.shared_intermediate_size) if lp is not None else 0
        if lp_shared_inter > 0:
            shared_inter = lp_shared_inter
        elif shared_experts > 0:
            shared_inter = shared_experts * (moe_inter or intermediate_size)
        else:
            shared_inter = 0
    else:
        moe_inter = 0
        routed_experts = 0
        experts_per_tok = 0
        shared_experts = 0
        shared_inter = 0

    idx_mla = mla if lp is None or lp.indexer else None
    index_n_heads = int(lp.index_heads) if (lp is not None and lp.index_heads > 0) else (int(idx_mla.index_n_heads) if idx_mla is not None else 0)
    index_head_dim = int(lp.index_dim) if (lp is not None and lp.index_dim > 0) else (int(idx_mla.index_head_dim) if idx_mla is not None else 0)
    index_topk = int(lp.index_topk) if (lp is not None and lp.index_topk > 0) else (int(idx_mla.index_topk) if idx_mla is not None else 0)
    sliding_window = int(lp.window) if (lp is not None and lp.window > 0) else (
        int(model.mla.value.sliding_window)
        if (model.mla.present and (lp is None or attention_type in _WINDOW_FALLBACK_ATTENTION_KINDS))
        else 0
    )

    return ResolvedLayerGeometry(
        layer_index=idx,
        attention_type=attention_type,
        ffn_type=ffn_type,
        hidden_size=int(model.hidden_size),
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        local_q_heads=loc_q_heads,
        local_kv_heads=loc_kv_heads,
        head_dim=head_dim,
        v_head_dim=v_head_dim,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        qk_nope_head_dim=qk_nope_head_dim,
        intermediate_size=intermediate_size,
        moe_intermediate_size=moe_inter,
        num_routed_experts=routed_experts,
        num_experts_per_tok=experts_per_tok,
        num_shared_experts=shared_experts,
        shared_expert_intermediate_size=shared_inter,
        linear_num_key_heads=lin_kh,
        linear_num_value_heads=lin_vh,
        linear_key_head_dim=lin_kd,
        linear_value_head_dim=lin_vd,
        linear_conv_kernel_dim=lin_conv,
        index_n_heads=index_n_heads,
        index_head_dim=index_head_dim,
        index_topk=index_topk,
        sliding_window=sliding_window,
        tp=tp,
        ep=ep,
        dp=dp,
        pp=pp,
        dcp=dcp,
        pcp=pcp,
    )



HBM_WALL_UTIL_PCT = 88.0


LATENCY_WALL_FREE_GIB = 8.0


SLA_SLACK_WALL_MS = 3.0


SLA_NEAR_BOUND_RATIO = 0.92


@dataclass(frozen=True, slots=True)
class MacroWallTrigger:
    """Macro deployment wall classification for space-time trade-off guidance."""

    wall_kind: Literal["HBM_CAPACITY_WALL", "LATENCY_WALL", "BALANCED"]
    tpot_ms: float
    tpot_slo_ms: float
    sla_slack_ms: float
    hbm_headroom_gib: float
    hbm_utilization_pct: float
    tradeoff_direction: str
    recommended_actions: tuple[str, ...]

    def to_dict(self) -> JsonObject:
        return {
            "wall_kind": self.wall_kind,
            "tpot_ms": round(float(self.tpot_ms), 3),
            "tpot_slo_ms": round(float(self.tpot_slo_ms), 3),
            "sla_slack_ms": round(float(self.sla_slack_ms), 3),
            "hbm_headroom_gib": round(float(self.hbm_headroom_gib), 2),
            "hbm_utilization_pct": round(float(self.hbm_utilization_pct), 1),
            "tradeoff_direction": self.tradeoff_direction,
            "recommended_actions": [action for action in self.recommended_actions],
        }


def evaluate_macro_wall_trigger(
    *,
    tpot_ms: float,
    tpot_slo_ms: float,
    hbm_used_bytes: float,
    hbm_usable_bytes: float,
    hbm_headroom_bytes: float,
) -> MacroWallTrigger:
    """Classify the active macro deployment wall for space-time trade-off guidance."""
    slo = max(float(tpot_slo_ms), 1e-6)
    slack_ms = slo - float(tpot_ms)
    util_pct = (100.0 * float(hbm_used_bytes) / float(hbm_usable_bytes)) if hbm_usable_bytes > 0.0 else 0.0
    headroom_gib = float(hbm_headroom_bytes) / float(1024 ** 3)

    if slack_ms >= SLA_SLACK_WALL_MS and util_pct >= HBM_WALL_UTIL_PCT:
        return MacroWallTrigger(
            wall_kind="HBM_CAPACITY_WALL",
            tpot_ms=float(tpot_ms),
            tpot_slo_ms=float(tpot_slo_ms),
            sla_slack_ms=slack_ms,
            hbm_headroom_gib=headroom_gib,
            hbm_utilization_pct=util_pct,
            tradeoff_direction="compute_for_memory_and_offload",
            recommended_actions=(
                f"HBM 利用率 {util_pct:.1f}% 且 SLA 余量 {slack_ms:.2f} ms: "
                "优先评估存储换并发（KV 分级池化/状态压缩/并行重分配）",
            ),
        )
    if float(tpot_ms) >= slo * SLA_NEAR_BOUND_RATIO and headroom_gib >= LATENCY_WALL_FREE_GIB:
        return MacroWallTrigger(
            wall_kind="LATENCY_WALL",
            tpot_ms=float(tpot_ms),
            tpot_slo_ms=float(tpot_slo_ms),
            sla_slack_ms=slack_ms,
            hbm_headroom_gib=headroom_gib,
            hbm_utilization_pct=util_pct,
            tradeoff_direction="memory_for_compute",
            recommended_actions=(
                f"TPOT {float(tpot_ms):.2f} ms 逼近 SLA {float(tpot_slo_ms):.2f} ms "
                f"且 HBM 空余 {headroom_gib:.2f} GiB: 优先评估以存换算与片上融合降延迟",
            ),
        )
    return MacroWallTrigger(
        wall_kind="BALANCED",
        tpot_ms=float(tpot_ms),
        tpot_slo_ms=float(tpot_slo_ms),
        sla_slack_ms=slack_ms,
        hbm_headroom_gib=headroom_gib,
        hbm_utilization_pct=util_pct,
        tradeoff_direction="balanced",
        recommended_actions=(
            f"延迟 ({float(tpot_ms):.2f}/{float(tpot_slo_ms):.2f} ms) 与 HBM "
            f"({util_pct:.1f}%, 余量 {headroom_gib:.2f} GiB) 处于均衡区间",
        ),
    )
