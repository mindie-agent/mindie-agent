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

import math
from dataclasses import dataclass, field
from typing import Literal

from mindie_agent.contracts.ir.types import MeshAxisName

from .total_values import Metric, ScalarMetric

WorkloadMode = Literal["variable_length", "ideal_fixed"]
WorkloadSourceKind = Literal["builtin_profile", "user_dataset", "parametric", "ideal_fixed"]
AdmissionPolicy = Literal["truncate", "reject"]
ProductionViabilityKind = Literal[
    "production_ready", "conditional_variable_length", "fixed_length_benchmark_only"
]
RouterAffinityPolicy = Literal["chain_sticky", "load_aware", "round_robin"]


@dataclass(frozen=True, slots=True)
class PrefixLevelSpec:
    level_id: str
    token_length: int
    cardinality_m: int                              # Working-set cardinality M (1=global sys prompt, 100=RAG docs)
    zipf_s: float = 0.0
    reuse_scope: Literal["global", "tenant", "session"] = "global"


@dataclass(frozen=True, slots=True)
class PrefixWorkingSetSpec:
    """Structural radix prefix tree descriptor (replaces under-determined scalar prefix_hit_input)."""

    tree_levels: tuple[PrefixLevelSpec, ...] = ()
    reuse_assumption: Literal["emergent_lru", "explicit_trace_prefix_tokens"] = "emergent_lru"


@dataclass(frozen=True, slots=True)
class SessionTurnTemplate:
    turn_index: int
    isl_new_tokens: int
    osl_tokens: int
    inter_turn_gap_ms: float = 0.0
    event_kind: Literal["request", "tool_return", "fork", "compact", "cancel", "preempt"] = "request"
    shared_prefix_group: str = ""                   # "" => PRIVATE (NEVER rewritten to "default-prefix"!)


@dataclass(frozen=True, slots=True)
class WorkloadQuantileBucket:
    bucket_id: str
    weight: float                                   # Finite probability mass in (0, 1]; sum == 1.0
    session_turns: tuple[SessionTurnTemplate, ...]
    history_policy: Literal["append", "sliding_window", "reset"] = "append"
    max_history_tokens: int | Literal["unbounded"] = "unbounded"
    prefix_working_set: PrefixWorkingSetSpec = field(default_factory=PrefixWorkingSetSpec)
    arrival_delta_ms: float = 0.0
    arrival_batch_size: int = 1
    arrival_batch_id: str = ""
    speculative_accept_probs: tuple[float, ...] = ()
    expert_load_profile: tuple[float, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not math.isfinite(self.weight) or self.weight <= 0.0:
            raise ValueError(f"bucket weight must be finite and > 0, got {self.weight}")
        if not self.session_turns:
            raise ValueError("session_turns must be non-empty (single-turn == 1 element)")


@dataclass(frozen=True, slots=True)
class PrefixLineage:
    """Block-chained Merkle prefix lineage (H_k = sha256(H_{k-1} || block_k))."""

    block_hashes: tuple[str, ...]
    page_size_tokens: int
    model_adapter_signature: str
    position_encoding_signature: str
    page_aligned_tokens: int
    session_id: str = ""
    turn_index: int = 0
    parent_request_id: str = ""
    generation: int = 0


@dataclass(frozen=True, slots=True)
class RecurrentStateSnapshot:
    snapshot_key: str
    layer_group: str
    parallel_signature: str
    token_boundary: int
    conv_ring_bytes: int
    ssm_state_bytes: int
    checkpoint_policy: Literal["none", "prefix_aligned", "every_chunk"] = "prefix_aligned"
    shard_id: int = 0
    backing_alloc_id: str = ""
    generation: int = 0


@dataclass(frozen=True, slots=True)
class HandoffDemand:
    """Conserved PD handoff demand: delta KV pages + 100% mandatory terminal recurrent state."""

    request_id: str
    kv_missing_page_spans: tuple[tuple[int, int], ...]
    kv_transfer_bytes: int
    mandatory_terminal_state_bytes: int             # 100% of ssm_state + conv_ring (closes 33x undercharge!)
    src_instance_id: int
    dst_instance_id: int
    kv_source_available_spans: tuple[tuple[str, int, int, int], ...] = ()
    kv_dest_materialized_spans: tuple[tuple[str, int, int, int], ...] = ()
    lease_generation: int = 0
    receive_storage: Literal["alias_final", "staging"] = "staging"


@dataclass(frozen=True, slots=True)
class WorkloadDistributionSpec:
    workload_mode: WorkloadMode = "variable_length"
    source_kind: WorkloadSourceKind = "builtin_profile"
    profile_id: str = "agentx"
    buckets: tuple[WorkloadQuantileBucket, ...] = ()
    admission_policy: AdmissionPolicy = "truncate"
    joint_dependence_model: Literal["empirical_joint", "comonotonic", "independent", "degenerate"] = "empirical_joint"
    ordered_trace_ref: str = ""                     # Required for empirical P99 certification
    isl_p50: int = 0
    isl_p90: int = 0
    isl_p99: int = 0
    osl_p50: int = 0
    osl_p90: int = 0
    osl_p99: int = 0
    arrival_scv: float = 1.0
    router_affinity: RouterAffinityPolicy = "chain_sticky"
    dataset_fingerprint_sha256: str = ""
    sampler_version: str = "sim.sampler/2.1"
    seed: int = 0
    badge: Literal["PRODUCTION_VARIABLE_LENGTH", "IDEAL_FIXED_UPPER_BOUND"] = "PRODUCTION_VARIABLE_LENGTH"
    schema_version: Literal["sim.workload_dist/2"] = field(init=False, default="sim.workload_dist/2")

    def __post_init__(self) -> None:
        if not self.buckets:
            raise ValueError("workload_buckets_must_be_nonempty")
        total_w = sum(b.weight for b in self.buckets)
        if not math.isfinite(total_w) or abs(total_w - 1.0) > 1e-6:
            raise ValueError(f"workload_bucket_weights_must_be_finite_and_sum_to_one, got {total_w}")
        if not math.isfinite(self.arrival_scv) or self.arrival_scv < 0.0:
            raise ValueError("arrival_scv must be finite and >= 0")
        if self.workload_mode == "ideal_fixed":
            if len(self.buckets) != 1 or self.badge != "IDEAL_FIXED_UPPER_BOUND":
                raise ValueError("ideal_fixed_requires_single_bucket_and_upper_bound_badge")
        elif self.badge != "PRODUCTION_VARIABLE_LENGTH":
            raise ValueError("variable_length_requires_production_variable_length_badge")
        if self.source_kind != "parametric" and self.joint_dependence_model in ("independent", "comonotonic"):
            raise ValueError("marginal_rebuilds_only_permitted_for_parametric_sources")


@dataclass(frozen=True, slots=True)
class CacheOwnershipSpec:
    """SOLE canonical owner in sim/ir/workload_distribution.py (per-instance custody + recurrent HBM cap)."""

    pool_id: Literal["colocated", "pd_prefill", "pd_decode", "dram_pool", "ssd_pool"]
    instance_id: int
    dp_replica: int
    producer_ranks: tuple[int, ...]
    head_range: tuple[int, int]
    token_ownership_axis: MeshAxisName
    capacity_pages_per_rank: int
    page_size_tokens: int
    max_recurrent_snapshots_per_rank: int = 0
    recurrent_snapshot_hbm_bytes: int = 0           # Billed into MemoryCalculatorLedger!
    eviction_policy: Literal["lru", "fifo"] = "lru"
    receive_storage: Literal["alias_final", "staging"] = "alias_final"


@dataclass(frozen=True, slots=True)
class FeatureProductionViability:
    feature_id: str
    viability: ProductionViabilityKind
    padding_waste_pct: float
    graph_fallback_rate_pct: float
    shape_variance_cv: float
    reason: str
    dcp_topk_recall: ScalarMetric = field(default_factory=Metric.not_applicable)


@dataclass(frozen=True, slots=True)
class VariableLengthTaxReceipt:
    """Production tax vs matched ideal_fixed at (round(E[ISL]), round(E[OSL])) with matched prefix hit."""

    status: Literal["computed", "unavailable"]
    unavailable_reason: str = ""
    reference_isl: int = 0
    reference_osl: int = 0
    matched_prefix_hit_rate: float = 0.0
    ideal_fixed_step_ms: float = 0.0
    variable_length_expected_step_ms: float = 0.0
    variable_length_cvar_p95_ms: float = 0.0
    ideal_fixed_tps_per_die: float = 0.0
    variable_length_tps_per_die: float = 0.0
    variable_length_tax_pct: float = 0.0
    sync_barrier_skew_pct: float = 0.0
    padding_waste_pct: float = 0.0
    pp_bubble_increase_pct: float = 0.0
    matched_placement_sha256: str = ""
    matched_workload_sha256: str = ""
