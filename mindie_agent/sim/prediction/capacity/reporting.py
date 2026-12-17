# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Stage and rank capacity plans and allocation reports.

[Role] Project fixed memory, cache and live holders into capacity reports.
[Invariants] Keep the committed allocation view and physical rank limits distinct.
  Preserve the existing reporting fields and units.
[Timeouts & Locks] Bounded by ranks, stages and live allocation entries. No locks or I/O.
[Side-Effect Policy] Reads the current memory ledger to construct plans and reports.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite
from typing import TYPE_CHECKING, Protocol, TypeVar

from mindie_agent.sim.catalog.cache_pages import Allocation, AllocationPlan
from mindie_agent.sim.catalog.weights import mandatory_checkpoint_hbm_bytes
from mindie_agent.sim.ir.total_values import JsonObject, JsonValue, Slot
from mindie_agent.sim.schema.hardware import PhysicalRankMap
from mindie_agent.sim.schema.json_wire import (
    PlainJsonValue,
    normalize_json_object,
    plain_json_value,
    project_json,
    wire_mapping,
)
from mindie_agent.sim.schema.memory import DieResidentReceipt, ResidentMemoryReceipt
from mindie_agent.sim.schema.parallel import RankCoord
from mindie_agent.sim.schema.runtime_contracts import Case, SparseKvOffloadBudgetSpec
from mindie_agent.sim.schema.runtime_receipt import SparseKvOffloadOptions

from .cache import _MemoryCacheMixin
from .selections import (
    _MemorySelectionsMixin,
    _onchip_report,
    _shared_report,
    _shared_report_sort_key,
)

if TYPE_CHECKING:
    from ..evaluation import Report, ReportValue

# The fresh dictionary defaults to plain JSON and can also serve callers
# that type the result as a prediction Report.
_ReportItem = TypeVar("_ReportItem", PlainJsonValue, "ReportValue")


@dataclass(frozen=True, slots=True)
class FleetWeightCapacityReceipt:
    single_copy_required_bytes: int
    role_copies: int
    installed_hbm_bytes_per_die: int
    usable_hbm_bytes_per_die: int
    min_required_dies_lower_bound: int
    lower_bound_basis: str
    allocated_dies: int

    @property
    def single_role_min_required_dies(self) -> int:
        return self.min_required_dies_lower_bound // self.role_copies

    @property
    def excludes_fleet(self) -> bool:
        return self.min_required_dies_lower_bound > self.allocated_dies


def fleet_weight_capacity(case: Case, *, allocated_dies: int, role_copies: int) -> FleetWeightCapacityReceipt | None:
    """Prove a homogeneous allocation floor without creating a rank or step graph."""
    from .contracts import MemoryPolicy
    from .residency import _resolve_offload_ratios

    if not case.machine.homogeneous:
        return None
    offload = _resolve_offload_ratios(case, MemoryPolicy())
    required, basis = mandatory_checkpoint_hbm_bytes(
        case.model, expert_offload_ratio=offload.expert_ddr_ratio,
        engram_offloaded=case.runtime.engram_cpu_offload,
    )
    installed = int(case.machine.dies[0].memory_bytes)
    usable = int(installed * case.runtime.gpu_memory_utilization)
    return FleetWeightCapacityReceipt(
        required, role_copies, installed, usable, role_copies * ceil(required / usable),
        basis, allocated_dies,
    )


@dataclass(frozen=True, slots=True)
class RankCapacityFailure:
    role: str
    rank: int
    required_bytes: int
    usable_bytes: int
    limiting_component: str


def rank_capacity_failure(receipt: ResidentMemoryReceipt, *, role: str) -> RankCapacityFailure | None:
    """Project the largest load or resident capacity deficit in the admitted role."""
    def deficit(die: DieResidentReceipt) -> int:
        return max(die.load_peak_hbm_bytes, die.simultaneous_peak_hbm_bytes) - die.usable_hbm_bytes

    worst = max(receipt.dies, key=deficit)
    required = max(worst.load_peak_hbm_bytes, worst.simultaneous_peak_hbm_bytes)
    if required <= worst.usable_hbm_bytes:
        return None
    return RankCapacityFailure(
        role, worst.rank, required, worst.usable_hbm_bytes,
        "load_peak" if worst.load_peak_hbm_bytes >= worst.simultaneous_peak_hbm_bytes else "resident_peak",
    )


class _MemoryReportingMixin(_MemoryCacheMixin, _MemorySelectionsMixin, Protocol):
    _cached_placement: PhysicalRankMap | None

    def _rank_coord(self, replica: int, stage: int, local_rank: int) -> RankCoord:
        from mindie_agent.sim.schema.parallel import ReplicaLocalRank

        placement = self._cached_placement
        if placement is None:
            placement = self.case.machine.validate_placement(self.case.runtime.parallel)
            self._cached_placement = placement
        return placement.coord_for(replica, stage, ReplicaLocalRank(local_rank))

    def _physical_cache_rank(self, replica: int, stage: int, local_rank: int) -> int:
        p = self.case.runtime.parallel
        coord = self._rank_coord(replica, stage, local_rank)
        if self.rank_token_owners is not None:
            return int(coord.local_rank)
        if p.cp_spans_dp and p.dcp_dp_width > 1:
            return ((coord.replica % p.dcp_dp_width) * p.pp) * self.width + int(coord.local_rank)
        if p.cp_plan == "dsa_cp" and p.cp > 1 and p.pcp == 1:
            return int(coord.dcp_lane)
        return int(coord.local_rank)

    def _rank_allocations(
        self, replica: int, stage: int, *, tokens: int | None, include_cache: bool,
        rank: int | None = None,
    ) -> tuple[Allocation, ...]:
        if rank is None:
            def rank_used(rank: int) -> float:
                return (
                    self.selected_rank[replica][stage][rank]
                    + self.shared_rank[replica][stage][rank]
                    + self.granted_rank[replica][stage][rank]
                    + self.reader_rank[replica][stage][rank]
                )

            best_rk = max(range(self.width), key=rank_used)
            selected = self.selected_rank[replica][stage][best_rk]
            shared = self.shared_rank[replica][stage][best_rk]
            granted = self.granted_rank[replica][stage][best_rk]
            readers = self.reader_rank[replica][stage][best_rk]
            weight_bytes = self.weights[stage]
            workspace_bytes = self.workspace[stage]
        else:
            rk_idx = int(rank)
            selected = self.selected_rank[replica][stage][rk_idx]
            shared = self.shared_rank[replica][stage][rk_idx]
            granted = self.granted_rank[replica][stage][rk_idx]
            readers = self.reader_rank[replica][stage][rk_idx]
            weight_bytes = self.rank_weights[replica][stage][rk_idx]
            workspace_bytes = self.rank_workspace[replica][stage][rk_idx]
        prep_persist = float(
            self._prepared_persistent_by_stage[stage]
            if stage < len(self._prepared_persistent_by_stage)
            else 0.0
        )
        c8_static = float(
            self.c8_static_channel_scale_by_stage[stage]
            if stage < len(self.c8_static_channel_scale_by_stage)
            else 0.0
        )
        allocations = [
            Allocation("weights", weight_bytes, "weights",
                       note="persistent resident weight bytes"),
        ]
        if prep_persist > 0.0:
            allocations.append(Allocation(
                "prepared_weights", prep_persist, "prepared_weights",
                note="registered persistent prepared weight copies",
            ))
        if c8_static > 0.0:
            allocations.append(Allocation(
                "c8_static_channel_scale", c8_static, "cache",
                note="fixed per-die GQA C8 static channel scales",
            ))
        allocations.extend([
            Allocation("activation_workspace", workspace_bytes, "workspace",
                       note="simultaneous implementation workspace"),
            Allocation("temporary_dequant", self.temporary_dequant[stage], "temporary",
                       note="declared transient representation"),
            Allocation("selected_plan", selected,
                       "workspace", note="selected implementation allocation"),
            Allocation("shared_pages", shared,
                       "shared_page", note="physical prefix/page owner and refs"),
            Allocation("grants", granted, "grant",
                       note="short-lived batch grants"),
            Allocation("grant_readers", readers, "grant_reader",
                       note="last-use readers of released grants"),
            Allocation("reserve.workspace", self.policy.workspace_bytes, "reserve"),
            Allocation("reserve.graph_pool", self.policy.graph_pool_bytes, "reserve"),
            Allocation("reserve.communication", self.policy.communication_buffer_bytes,
                       "reserve"),
            Allocation("reserve.runtime", self.policy.runtime_bytes, "reserve"),
        ])
        if include_cache:
            span = self.case.runtime.max_model_len if tokens is None else tokens
            if rank is None:
                _gross, resident, staging = self._kv_residency(span)
                resident_value = resident[stage]
                staging_value = staging[stage]
            else:
                phys_rk = self._physical_cache_rank(replica, stage, int(rank))
                gross = self._rank_cache_bytes(span, padded=True, rank=phys_rk)
                layer_max = self._rank_max_layer_cache_bytes(span, phys_rk)
                resident_value = (
                    float(gross[stage]) if self.kvc_hbm_ratio == 1.0
                    else float(gross[stage]) * self.kvc_hbm_ratio)
                staging_value = (
                    0.0 if self.kvc_hbm_ratio == 1.0
                    else float(layer_max[stage]) * (1.0 - self.kvc_hbm_ratio))
            if self.kvc_hbm_ratio == 1.0:
                allocations.append(Allocation(
                    "cache_allocation", resident_value, "cache",
                    note="physical pages at declared token span"))
            else:
                allocations.append(Allocation(
                    "kv_hbm_resident", resident_value, "cache",
                    note="declared KVC HBM residency ratio"))
                allocations.append(Allocation(
                    "kv_hbm_staging", staging_value, "staging",
                    note="required staging for the offloaded KV tier"))
        return tuple(allocations)

    def rank_capacity_plan(
        self, replica: int, stage: int, *, tokens: int | None = None,
        include_cache: bool = True, rank: int | None = None,
    ) -> AllocationPlan:
        """Explicit allocation for one replica/stage, optionally one Rank.

        Without ``rank`` this remains the conservative stage view (minimum
        mounted capacity in the TP/CP group).  ``rank_capacity_plans`` exposes
        every physical Rank's own capacity and its own T05 owner rows so
        heterogeneous dies and uneven token partitions are not represented by
        a single minimum or a stage average.
        """
        dies = self._stage_dies(replica, stage)
        if rank is not None:
            if not 0 <= int(rank) < len(dies):
                raise ValueError("memory_rank_index_out_of_range")
            mounted = dies[int(rank)].hbm_bytes * self.case.runtime.gpu_memory_utilization
            basis = f"physical_rank_{int(rank)}_allocations"
        else:
            mounted = min(
                die.hbm_bytes * self.case.runtime.gpu_memory_utilization
                for die in dies)
            basis = "per_rank_stage_physical_allocations"
        return AllocationPlan(
            self._rank_allocations(replica, stage, tokens=tokens,
                                   include_cache=include_cache, rank=rank),
            capacity_bytes=Slot.of(mounted), basis=basis)

    def rank_capacity_plans(
        self, replica: int, stage: int, *, tokens: int | None = None,
        include_cache: bool = True,
    ) -> tuple[AllocationPlan, ...]:
        """One capacity plan per physical Rank/die in this replica/stage."""
        return tuple(
            self.rank_capacity_plan(
                replica, stage, tokens=tokens, include_cache=include_cache, rank=index)
            for index in range(len(self._stage_dies(replica, stage)))
        )

    def allocation_report(self, tokens: int | None = None) -> Report:
        """Public explainable allocation view for one token span."""
        case, p = self.case, self.case.runtime.parallel
        tokens = case.runtime.max_model_len if tokens is None else int(tokens)
        if tokens < 0:
            raise ValueError("memory_allocation_tokens_requires_nonnegative")
        cache = self.cache_allocation(tokens)
        gross_kv, resident_kv, staging_kv = self._kv_residency(tokens)
        hbm_live, _host_live = self._state_usage()
        mounted = [
            [
                min(d.hbm_bytes * case.runtime.gpu_memory_utilization
                    for d in self._stage_dies(replica, stage))
                for stage in range(p.pp)
            ]
            for replica in range(p.dp)
        ]
        rank_divergent = self.rank_token_owners is not None or int(p.cp or 1) > 1
        persistent: list[list[float]] = []
        headroom: list[list[float]] = []
        for replica in range(p.dp):
            rep_pers: list[float] = []
            rep_head: list[float] = []
            for stage in range(p.pp):
                stage_dies = self._stage_dies(replica, stage)
                prep_persist = float(
                    self._prepared_persistent_by_stage[stage]
                    if stage < len(self._prepared_persistent_by_stage)
                    else 0.0
                )
                c8_static = float(
                    self.c8_static_channel_scale_by_stage[stage]
                    if stage < len(self.c8_static_channel_scale_by_stage)
                    else 0.0
                )
                fixed_common = (
                    prep_persist + c8_static + self.policy.reserved
                    + self.temporary_dequant[stage]
                )
                die_residents: list[float] = []
                die_headrooms: list[float] = []
                for rk in range(self.width):
                    non_req = max(
                        0.0,
                        float(hbm_live[replica][stage][rk])
                        - float(self.live_rank[replica][stage][rk])
                        - float(self.staging_rank[replica][stage][rk]),
                    )
                    if rank_divergent:
                        phys_rk = self._physical_cache_rank(replica, stage, rk)
                        rk_gross = self._rank_cache_bytes(tokens, padded=True, rank=phys_rk)
                        rk_lmax = self._rank_max_layer_cache_bytes(tokens, phys_rk)
                        rk_res = (
                            float(rk_gross[stage]) if self.kvc_hbm_ratio == 1.0
                            else float(rk_gross[stage]) * self.kvc_hbm_ratio
                        )
                        rk_stg = (
                            0.0 if self.kvc_hbm_ratio == 1.0
                            else float(rk_lmax[stage]) * (1.0 - self.kvc_hbm_ratio)
                        )
                    else:
                        rk_res = float(resident_kv[stage])
                        rk_stg = float(staging_kv[stage])
                    fixed_rk = (
                        self.rank_weights[replica][stage][rk]
                        + self.rank_workspace[replica][stage][rk]
                        + fixed_common
                    )
                    used_rk = fixed_rk + rk_res + rk_stg + non_req
                    cap_rk = stage_dies[rk].hbm_bytes * case.runtime.gpu_memory_utilization
                    die_residents.append(used_rk)
                    die_headrooms.append(cap_rk - used_rk)
                rep_pers.append(max(die_residents, default=0.0))
                rep_head.append(min(die_headrooms, default=0.0))
            persistent.append(rep_pers)
            headroom.append(rep_head)
        plans = [
            [self.rank_capacity_plan(replica, stage, tokens=tokens).to_dict()
             for stage in range(p.pp)]
            for replica in range(p.dp)
        ]
        physical_plans = [
            [[plan.to_dict() for plan in self.rank_capacity_plans(
                replica, stage, tokens=tokens)]
             for stage in range(p.pp)]
            for replica in range(p.dp)
        ]
        return {
            "basis": "declared_physical_allocations_not_access_traffic",
            "sequence_tokens": tokens,
            "weights": {
                "total_bytes_per_stage_rank": list(self.weights),
                "payload_bytes_per_stage_rank": list(self.weights_payload),
                "quant_metadata_bytes_per_stage_rank": list(self.weights_quant_metadata),
                "gross_bytes_per_stage_rank": list(self.gross_weights),
                "offload_saved_bytes_per_stage_rank": list(self.expert_hbm_saved),
            },
            "reserve": {
                "workspace_bytes": self.policy.workspace_bytes,
                "graph_pool_bytes": self.policy.graph_pool_bytes,
                "communication_buffer_bytes": self.policy.communication_buffer_bytes,
                "runtime_bytes": self.policy.runtime_bytes,
                "total_bytes_per_rank": self.policy.reserved,
            },
            "workspace": {
                "base_bytes_per_stage_rank": list(self.workspace_base),
                "async_bytes_per_stage_rank": list(self.async_workspace),
                "expert_staging_bytes_per_stage_rank": list(self.workspace_expert_staging),
                "static_offload_bytes_per_stage_rank": list(self.workspace_static_offload),
                "concurrent_copies": self.concurrent_workspace_copies,
                "total_bytes_per_stage_rank": list(self.workspace),
            },
            "temporary_dequant": {
                "bytes_per_stage_rank": list(self.temporary_dequant),
                "basis": "explicitly declared transient representation",
            },
            "cache": project_json(cache),
            "grants_bytes_per_replica_stage": self.granted,
            "peak_combined_bytes_per_replica_stage": self.peak_combined,
            "budget_version": self.budget_version,
            "grant_bindings": [
                {"replica": replica, "name": name, **self._binding_report(binding)}
                for (replica, name), binding in sorted(self._grant_records.items())
            ],
            "onchip_effects": [
                {"replica": replica, "stage": stage, "name": name, **_onchip_report(binding)}
                for (replica, stage, name), binding in sorted(self.onchip_effects.items())
            ],
            "selected_plan_bytes_per_replica_stage": self.selected_reserved,
            "shared_page_bytes_per_replica_stage": self.shared_reserved,
            "kv_offload": {
                "kvc_hbm_ratio": self.kvc_hbm_ratio,
                "gross_kv_bytes_per_stage_rank": gross_kv,
                "hbm_resident_kv_bytes_per_stage_rank": resident_kv,
                "staging_bytes_per_stage_rank": staging_kv,
                "basis": "same_residency_and_staging_as_resize",
            },
            "mounted_capacity_bytes_per_replica_stage": mounted,
            "peak_resident_bytes_per_replica_stage": persistent,
            "headroom_bytes_per_replica_stage": headroom,
            "rank_plans": plans,
            "physical_rank_plans": physical_plans,
            "physical_rank_live_bytes_per_replica_stage": self.live_rank,
            "physical_rank_staging_bytes_per_replica_stage": self.staging_rank,
            "physical_rank_selected_bytes_per_replica_stage": self.selected_rank,
            "physical_rank_shared_bytes_per_replica_stage": self.shared_rank,
            "physical_rank_grant_bytes_per_replica_stage": self.granted_rank,
            "physical_rank_reader_bytes_per_replica_stage": self.reader_rank,
            "physical_rank_headroom_bytes_per_replica_stage": [
                [
                    [cap - float(used) for cap, used in zip(
                        self.rank_capacity[replica][stage],
                        hbm_live[replica][stage], strict=True)]
                    for stage in range(p.pp)
                ]
                for replica in range(p.dp)
            ],
            "physical_rank_cache_allocation": (
                [project_json(self.rank_cache_allocation(tokens))]
                if self.rank_token_owners is not None else []
            ),
            "rank_token_owners": list(self.rank_token_owners or ()),
            "fixed_plan": True,
            "fallback": "none",
        }

    def _sparse_offload_wire(self, budget: SparseKvOffloadBudgetSpec) -> JsonObject:
        raw_opts = budget.options.value.to_wire_value() if budget.options.present else {}
        opts_obj = {} if isinstance(raw_opts, bool) else wire_mapping(raw_opts, "memory_sparse_offload_options")
        static_stage: list[JsonValue] = (
            list(budget.static_npu_bytes_per_stage_rank.value)
            if budget.static_npu_bytes_per_stage_rank.present
            else [0.0] * self.case.runtime.parallel.pp
        )
        return {
            "implementation": budget.implementation,
            "options": opts_obj,
            "tp": budget.tp,
            "tp_groups": [list(group) for group in budget.tp_groups],
            "offload_layers": list(budget.offload_layers),
            "offload_layers_by_stage": [list(group) for group in budget.offload_layers_by_stage],
            "full_indexer_layers": list(budget.full_indexer_layers),
            "shared_indexer_layers": list(budget.shared_indexer_layers),
            "kv_row_bytes": budget.kv_row_bytes,
            "index_row_bytes": budget.index_row_bytes,
            "kv_row_bytes_by_layer": {str(e.layer_index): e.value for e in budget.kv_row_bytes_by_layer},
            "index_row_bytes_by_layer": {str(e.layer_index): e.value for e in budget.index_row_bytes_by_layer},
            "block_size": budget.block_size,
            "topk_buffer_size": budget.topk_buffer_size,
            "copy_sfa_pool_capacity": budget.copy_sfa_pool_capacity,
            "topk_buffer_rows": budget.topk_buffer_rows,
            "topk_buffer_width": budget.topk_buffer_width,
            "topk_buffer_bytes_per_layer": budget.topk_buffer_bytes_per_layer,
            "lru_table_bytes_per_layer": budget.lru_table_bytes_per_layer,
            "slot_map_bytes_per_layer": budget.slot_map_bytes_per_layer,
            "static_npu_bytes_per_offload_layer": budget.static_npu_bytes_per_offload_layer,
            "static_npu_bytes_per_stage_rank": static_stage,
            "dram_pool_bytes_per_dp": budget.dram_pool_bytes_per_dp,
            "dram_alignment_reserve_bytes": budget.dram_alignment_reserve_bytes,
            "usable_dram_bytes_per_dp": budget.usable_dram_bytes_per_dp,
            "usable_dram_bytes_per_layer": budget.usable_dram_bytes_per_layer,
            "dram_block_bytes": budget.dram_block_bytes,
            "dram_limit_blocks": budget.dram_limit_blocks,
            "dram_max_tokens_per_dp": budget.dram_max_tokens_per_dp,
            "workload_limit_blocks": budget.workload_limit_blocks,
            "active_npu_kv_layers": budget.active_npu_kv_layers,
            "h2d_effective_bw_gbps": budget.h2d_effective_bw_gbps,
            "d2h_effective_bw_gbps": budget.d2h_effective_bw_gbps,
            "h2d_alpha_us": budget.h2d_alpha_us,
            "d2h_alpha_us": budget.d2h_alpha_us,
        }


    def _max_model_len_report(self) -> Report:
        max_tokens = self.case.runtime.max_model_len
        cache_allocation = self._cache_allocation(max_tokens)
        gross_kv, resident_kv, staging_kv = self._kv_residency(max_tokens)
        section: Report = {
            "cache_allocation_at_max_model_len": project_json(cache_allocation.to_wire(include_components=False)),
            "kv_offload_at_max_model_len": {
                "kvc_hbm_ratio": self.kvc_hbm_ratio,
                "gross_kv_bytes_per_stage_rank": gross_kv,
                "hbm_resident_kv_bytes_per_stage_rank": resident_kv,
                "staging_bytes_per_stage_rank": staging_kv,
                "basis": "same_residency_and_staging_as_resize",
            },
            "allocation_totals_at_max_model_len": {
                "weights_bytes_per_stage_rank": list(self.weights),
                "reserve_bytes_per_rank": self.policy.reserved,
                "workspace_bytes_per_stage_rank": list(self.workspace),
                "temporary_dequant_bytes_per_stage_rank": list(self.temporary_dequant),
                "cache_gross_bytes_per_stage_rank": gross_kv,
                "cache_hbm_resident_bytes_per_stage_rank": resident_kv,
                "cache_staging_bytes_per_stage_rank": staging_kv,
                "cache_unclassified_reserve_bytes_per_stage_rank":
                    [stage.reserve for stage in cache_allocation.stages],
                "cache_allocated_bytes_per_stage_rank": resident_kv,
                "cache_valid_bytes_per_stage_rank":
                    [stage.valid_total for stage in cache_allocation.stages],
                "resident_bytes_per_stage_rank": [
                    weight
                    + (float(self._prepared_persistent_by_stage[idx])
                       if idx < len(self._prepared_persistent_by_stage)
                       else 0.0)
                    + (float(self.c8_static_channel_scale_by_stage[idx])
                       if idx < len(self.c8_static_channel_scale_by_stage)
                       else 0.0)
                    + self.policy.reserved + workspace + temporary + resident + staging
                    for idx, (weight, workspace, temporary, resident, staging) in enumerate(zip(
                        self.weights, self.workspace, self.temporary_dequant,
                        resident_kv, staging_kv, strict=True))
                ],
            },
        }
        engram_host = list(self.engram_host_dram_bytes)
        if any(value > 0.0 for value in engram_host):
            section["engram_host_dram_bytes_per_stage_rank"] = engram_host
        ratios = self.offload_ratios
        if ratios.expert_ddr_ratio or ratios.kvc_ddr_ratio or ratios.kvc_ssd_ratio:
            section["offload"] = {
                **ratios.to_wire(),
                "kvc_hbm_ratio": self.kvc_hbm_ratio,
                "gross_weights_bytes_per_stage_rank": self.gross_weights,
                "routed_expert_bytes_per_stage_rank": self.routed_expert_bytes,
                "expert_hbm_saved_bytes_per_stage_rank": self.expert_hbm_saved,
            }
        if self.sparse_budget.present:
            p = self.case.runtime.parallel
            budget = self.sparse_budget.value
            block_size = budget.block_size
            options = budget.options.value_or(SparseKvOffloadOptions())
            keep_device_kv = options.keep_device_kv_cache.value_or(False)
            if keep_device_kv or self.pages.groups:
                _gross_blk, res_blk, _stg_blk = self._kv_residency(block_size)
                stage_per_block_list = [float(v) for v in res_blk]
            else:
                offload_seq = budget.offload_layers
                num_shared = max(0, options.num_shared_layers.value_or(0))
                if options.layerwise_kv_offload.value_or(False):
                    if budget.offload_layers_by_stage:
                        stage_groups = budget.offload_layers_by_stage
                    else:
                        grouped: list[list[int]] = [[] for _ in range(p.pp)]
                        for lid in offload_seq:
                            st = (
                                self.layer_stage[lid]
                                if 0 <= lid < len(self.layer_stage) else p.pp - 1
                            )
                            grouped[st].append(lid)
                        stage_groups = tuple(tuple(stage_lids) for stage_lids in grouped)
                    def layer_priority(layer: int) -> tuple[int, int]:
                        return -budget.kv_row_bytes_for(layer), layer

                    zero_layers = {
                        lid for stage_lids in stage_groups
                        for lid in sorted(stage_lids, key=layer_priority)[num_shared:]
                    }
                else:
                    zero_layers = set(offload_seq)
                stage_per_block_list = [0.0] * p.pp
                for lid in budget.full_indexer_layers:
                    st = (
                        self.layer_stage[int(lid)]
                        if 0 <= int(lid) < len(self.layer_stage) else p.pp - 1
                    )
                    stage_per_block_list[st] += float(block_size * budget.index_row_bytes)
                if budget.kv_row_bytes > 0 or budget.kv_row_bytes_by_layer:
                    for plan in self.case.model.layer_plans:
                        if int(plan.index) in zero_layers:
                            continue
                        if plan.attention == "mla" and plan.cache_kind == "dense":
                            st = (
                                self.layer_stage[int(plan.index)]
                                if 0 <= int(plan.index) < len(self.layer_stage) else p.pp - 1
                            )
                            row_b = budget.kv_row_bytes_for(plan.index)
                            stage_per_block_list[st] += float(block_size * row_b)
                stage_per_block_list = [v * self.kvc_hbm_ratio for v in stage_per_block_list]
            npu_limits = [
                int(max(0.0, min(self.capacity[rep][st] for rep in range(p.dp))) // per_blk)
                for st, per_blk in enumerate(stage_per_block_list)
                if per_blk > 0.0
            ]
            npu_limit_blocks = min(npu_limits) if npu_limits else 0
            dram_limit_blocks = budget.dram_limit_blocks
            workload_limit_blocks = budget.workload_limit_blocks
            limits = {
                "npu_hbm": npu_limit_blocks,
                "host_dram": dram_limit_blocks,
                "workload": workload_limit_blocks,
            }
            limiting_factor = min(limits, key=limits.__getitem__)
            section["sparse_kv_offload"] = {
                **self._sparse_offload_wire(budget),
                "npu_limit_blocks": npu_limit_blocks,
                "dram_limit_blocks": dram_limit_blocks,
                "workload_limit_blocks": workload_limit_blocks,
                "effective_blocks": limits[limiting_factor],
                "limiting_factor": limiting_factor,
                "host_dram_capacity_bytes_per_replica": self.host_dram_capacity,
                "peak_host_dram_bytes_per_replica": self.host_dram_peak,
                "live_host_dram_bytes_per_replica": self.host_dram_live,
            }
        return section

    def to_dict(self) -> dict[str, _ReportItem]:
        """Return a plain JSON snapshot suitable for the CLI result envelope."""
        hbm_live, _host_live = self._state_usage()
        result: Report = {
            "status": ("feasible" if all(value >= 0 for row in self.capacity for value in row)
                       else "oom"),
            "basis": "declared_geometry_and_live_allocations",
            "allocation_schema": "mindie-sim.memory-allocation/1",
            "weights_bytes_per_stage_rank": self.weights,
            "weights_payload_bytes_per_stage_rank": self.weights_payload,
            "weights_quant_metadata_bytes_per_stage_rank": self.weights_quant_metadata,
            "reserve_bytes_per_rank": self.policy.reserved,
            "reserve_breakdown": {
                "workspace_bytes": self.policy.workspace_bytes,
                "graph_pool_bytes": self.policy.graph_pool_bytes,
                "communication_buffer_bytes": self.policy.communication_buffer_bytes,
                "runtime_bytes": self.policy.runtime_bytes,
            },
            "activation_workspace_bytes_per_stage_rank": self.workspace,
            "workspace_breakdown": {
                "base_bytes_per_stage_rank": self.workspace_base,
                "async_bytes_per_stage_rank": self.async_workspace,
                "expert_staging_bytes_per_stage_rank": self.workspace_expert_staging,
                "static_offload_bytes_per_stage_rank": self.workspace_static_offload,
                "concurrent_copies": self.concurrent_workspace_copies,
            },
            "temporary_dequant_bytes_per_stage_rank": self.temporary_dequant,
            "async_scheduling": bool(self.case.runtime.async_scheduling),
            "async_workspace_overhead_bytes_per_stage_rank": self.async_workspace,
            "async_delayed_release_steps": self.async_delayed_release_steps,
            "async_in_flight_lookahead_steps": self.async_in_flight_lookahead_steps,
            "peak_delayed_release_cache_bytes_per_replica_stage": self.peak_delayed_release,
            "kv_capacity_bytes_per_replica_stage": self.capacity,
            "peak_cache_bytes_per_replica_stage": self.peak,
            "peak_kv_hbm_resident_bytes_per_replica_stage": self.peak_kv_resident,
            "peak_kv_staging_bytes_per_replica_stage": self.peak_kv_staging,
            "peak_combined_bytes_per_replica_stage": self.peak_combined,
            "budget_version": self.budget_version,
            "grant_bindings": [
                {"replica": replica, "name": name, **self._binding_report(binding)}
                for (replica, name), binding in sorted(self._grant_records.items())
            ],
            "onchip_effects": [
                {"replica": replica, "stage": stage, "name": name, **_onchip_report(binding)}
                for (replica, stage, name), binding in sorted(self.onchip_effects.items())
            ],
            "physical_rank_capacity_bytes_per_replica_stage": [
                [[die.hbm_bytes * self.case.runtime.gpu_memory_utilization
                  for die in self._stage_dies(replica, stage)]
                 for stage in range(self.case.runtime.parallel.pp)]
                for replica in range(self.case.runtime.parallel.dp)
            ],
            "physical_rank_live_bytes_per_replica_stage": self.live_rank,
            "physical_rank_staging_bytes_per_replica_stage": self.staging_rank,
            "physical_rank_selected_bytes_per_replica_stage": self.selected_rank,
            "physical_rank_shared_bytes_per_replica_stage": self.shared_rank,
            "physical_rank_grant_bytes_per_replica_stage": self.granted_rank,
            "physical_rank_reader_bytes_per_replica_stage": self.reader_rank,
            "physical_rank_headroom_bytes_per_replica_stage": [
                [
                    [cap - float(used) for cap, used in zip(
                        self.rank_capacity[replica][stage],
                        hbm_live[replica][stage], strict=True)]
                    for stage in range(self.case.runtime.parallel.pp)
                ]
                for replica in range(self.case.runtime.parallel.dp)
            ],
            "rank_token_owners": list(self.rank_token_owners or ()),
            "live_cache_bytes_per_replica_stage": self.live,
            "live_grants_bytes_per_replica_stage": self.granted,
            "selected_plan_bytes_per_replica_stage": self.selected_reserved,
            "shared_page_bytes_per_replica_stage": self.shared_reserved,
            "shared_page_owners": [
                {"replica": key[0], "owner": key[1], **_shared_report(record)}
                for key, record in sorted(
                    self.shared_pages.items(),
                    key=_shared_report_sort_key,
                )
            ],
            "peak_resident_bytes_per_replica_stage": [
                [weight
                 + (float(self._prepared_persistent_by_stage[index])
                    if index < len(self._prepared_persistent_by_stage)
                    else 0.0)
                 + (float(self.c8_static_channel_scale_by_stage[index])
                    if index < len(self.c8_static_channel_scale_by_stage)
                    else 0.0)
                 + self.policy.reserved + workspace + temporary
                 + self.peak_combined[replica][index]
                 for index, (weight, workspace, temporary) in enumerate(zip(
                     self.weights, self.workspace, self.temporary_dequant, strict=True))]
                for replica in range(self.case.runtime.parallel.dp)
            ],
            "layer_partition": self.layers,
            "workspace_basis": "simultaneous_layer_tensors_plus_explicit_reserves",
            "fixed_plan": True,
            "fallback": "none",
        }
        result.update(self._max_model_len_report())
        if self._storage_pool_config or self._bounce_peaks or all(self._memfabric_host_rows):
            result["storage_pool_residency"] = [
                {
                    "pool": row.pool.value, "replica": row.replica,
                    "stage": row.stage, "rank": row.rank,
                    "capacity_bytes": row.capacity_bytes if isfinite(row.capacity_bytes) else None,
                    "alignment_bytes": row.alignment_bytes, "resident_bytes": row.resident_bytes,
                    "bounce_peak_bytes": row.bounce_peak_bytes,
                }
                for row in self.storage_pool_residency()
            ]
        normalized = normalize_json_object(result)
        return {key: plain_json_value(value) for key, value in normalized.items()}
