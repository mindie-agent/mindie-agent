# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from dataclasses import dataclass
from typing import Literal, Protocol

from .bindings import CanonicalValueEncoder, ModelingError
from .total_values import JsonObject

LadderStageId = Literal[
    "stage0_raw_eager",
    "stage1_shipping",
    "stage2_unmerged_pr",
    "stage3_fused_target",
    "stage4_physical_sol",
]


BoundScope = Literal["current_op", "global_pre_lowering"]


@dataclass(frozen=True, slots=True)
class FarkasCertificate:
    scale_d: int
    lambda_num: tuple[int, ...]
    mu_num: tuple[int, ...]
    lower_bound_ns: int

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "lambda_num": encode(self.lambda_num),
            "lower_bound_ns": encode(self.lower_bound_ns),
            "mu_num": encode(self.mu_num),
            "scale_d": encode(self.scale_d),
        }


@dataclass(frozen=True, slots=True)
class DagEdge:
    src: int
    dst: int
    wire_ns: int


@dataclass(frozen=True, slots=True)
class EventDagSpec:
    node_quantum_ns: tuple[int, ...]
    edges: tuple[DagEdge, ...]


@dataclass(frozen=True, slots=True)
class DualBoundCertificate:
    """Exact live Lean-4 Farkas+DAG certificate (promoted verbatim from rewrite/dual_cert.py:324-335,
    with ONLY additive optional defaults l_global_ns & placement_sha256!)."""

    farkas: FarkasCertificate
    path_edges: tuple[int, ...]
    sink_node_id: int
    l_star_lean_ns: int
    bound_scope: BoundScope = "current_op"
    l_global_ns: int = 0
    placement_sha256: str = ""

    def __post_init__(self) -> None:
        if self.bound_scope not in ("current_op", "global_pre_lowering"):
            raise ModelingError(f"dual_certificate_bound_scope_invalid:{self.bound_scope!r}")

    def canonical_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "bound_scope": encode(self.bound_scope),
            "farkas": encode(self.farkas),
            "l_global_ns": encode(self.l_global_ns),
            "l_star_lean_ns": encode(self.l_star_lean_ns),
            "path_edges": encode(self.path_edges),
            "placement_sha256": encode(self.placement_sha256),
            "sink_node_id": encode(self.sink_node_id),
        }


@dataclass(frozen=True, slots=True)
class StepBoundChainWitness:
    """Conservation & bottleneck provenance complementing schema/scenario.py:DualTrackBoundSummary."""

    dual_track_sha256: str
    dual_cert_sha256: str
    placement_sha256: str
    workload_binding_sha256: str
    conservation_verified: bool
    compulsory_wire_bytes: int
    bottleneck_rank: int


@dataclass(frozen=True, slots=True)
class FiveLevelLadderMetrics:
    """Single canonical 18-field superset (promoted from optimization/ladder.py:137; retires stage2_framework)."""

    l_star_lean_ns: int
    l_star_hw_ns: int
    a_star_dsl_ns: int
    a_star_framework_ns: int
    m_mainline_ns: int
    u_unmerge_ns: int
    delta_shipping_ns: int
    delta_framework_ns: int
    delta_operator_dsl_ns: int
    delta_optimality_gap_ns: int
    certified_gap_pct: float
    l_global_ns: int
    bound_scope: str
    l_cur_ship_ns: int
    l_cur_fused_ns: int
    u_cur_ns: int
    u_fused_ns: int
    fusion_breakthrough_ns: int

    @property
    def stage4_physical_sol_ns(self) -> int:
        return self.l_star_hw_ns

    @property
    def level5_hardware_ceiling_ns(self) -> int:
        return self.l_global_ns

    def wire_fields(self, encode: CanonicalValueEncoder) -> JsonObject:
        return {
            "l_star_lean_ns": encode(self.l_star_lean_ns),
            "l_star_hw_ns": encode(self.l_star_hw_ns),
            "a_star_dsl_ns": encode(self.a_star_dsl_ns),
            "a_star_framework_ns": encode(self.a_star_framework_ns),
            "m_mainline_ns": encode(self.m_mainline_ns),
            "u_unmerge_ns": encode(self.u_unmerge_ns),
            "delta_shipping_ns": encode(self.delta_shipping_ns),
            "delta_framework_ns": encode(self.delta_framework_ns),
            "delta_operator_dsl_ns": encode(self.delta_operator_dsl_ns),
            "delta_optimality_gap_ns": encode(self.delta_optimality_gap_ns),
            "certified_gap_pct": encode(self.certified_gap_pct),
            "l_global_ns": encode(self.l_global_ns),
            "bound_scope": encode(self.bound_scope),
            "l_cur_ship_ns": encode(self.l_cur_ship_ns),
            "l_cur_fused_ns": encode(self.l_cur_fused_ns),
            "u_cur_ns": encode(self.u_cur_ns),
            "u_fused_ns": encode(self.u_fused_ns),
            "fusion_breakthrough_ns": encode(self.fusion_breakthrough_ns),
        }


@dataclass(frozen=True, slots=True)
class CandidateScore:
    expected_step_ns: int
    cvar_p95_ns: int
    hbm_headroom_bytes: int
    hbm_fits: bool
    tail_status: Literal["pass", "fail", "unconstrained", "unresolved_tail"]
    origin_receipt_sha256: str
    passing_output_tps_per_allocated_die: float = 0.0


class PlanOptimizerCallback(Protocol):
    """D1-pure optimizer callback carrying full workload/cache/seed replay identity."""

    def evaluate_candidate(
        self,
        *,
        plan_sha256: str,
        placement_sha256: str,
        workload_binding_sha256: str,
        cache_state_sha256: str,
        concurrency: int,
        seed: int,
    ) -> CandidateScore: ...
