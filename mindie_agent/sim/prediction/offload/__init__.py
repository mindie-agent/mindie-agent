# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Hierarchical expert and KV cache offload with prefetch masking.

[Role] Expose validated policies, state access records and engine transfer scheduling.
[Invariants] Tier traffic preserves rank ownership, transfer latency and state access identity.
[Timeouts & Locks] Bounded by model layers and active iteration work. No I/O, waits or locks.
[Side-Effect Policy] Analysis is in-memory. Scheduling submits work to the shared engine.
"""
from __future__ import annotations

from mindie_agent.sim.schema.scenario_contracts import missing_scenario_error

from .accesses import (
    StateAccess,
    project_state_tiers,
)
from .accesses import (
    _access_bytes as _access_bytes,
)
from .accesses import (
    _accesses_from_ops as _accesses_from_ops,
)
from .accesses import (
    _as_access as _as_access,
)
from .accesses import (
    _as_accesses as _as_accesses,
)
from .accesses import (
    _normalize_span as _normalize_span,
)
from .accesses import (
    _physical_producer_output as _physical_producer_output,
)
from .accesses import (
    _unique_accesses as _unique_accesses,
)
from .events import (
    _access_registry as _access_registry,
)
from .events import (
    _accesses_for_work as _accesses_for_work,
)
from .events import (
    _event_for_access as _event_for_access,
)
from .events import (
    _event_table as _event_table,
)
from .events import (
    _has_event_bindings as _has_event_bindings,
)
from .events import (
    _merge_event_tables as _merge_event_tables,
)
from .events import (
    _register_access_events as _register_access_events,
)
from .events import (
    _registered_events as _registered_events,
)
from .events import (
    _work_event_table as _work_event_table,
)
from .events import (
    bind_offload_access_events,
    release_offload_access,
)
from .expert import (
    _active_experts_per_rank as _active_experts_per_rank,
)
from .expert import (
    _expected_active_experts as _expected_active_experts,
)
from .expert import (
    _moe_geometry as _moe_geometry,
)
from .expert import (
    _resolve_active_experts_from_op as _resolve_active_experts_from_op,
)
from .expert import (
    is_routed_expert_entry_op as is_routed_expert_entry_op,
)
from .expert import (
    schedule_expert_layer_offload,
)
from .kv import (
    _STATE_WRITER_FAMILIES as _STATE_WRITER_FAMILIES,
)
from .kv import (
    _submit_kv_tier_transfers as _submit_kv_tier_transfers,
)
from .kv import (
    _submit_writeback_groups as _submit_writeback_groups,
)
from .kv import (
    _writeback_groups as _writeback_groups,
)
from .kv import (
    _writer_occurrences as _writer_occurrences,
)
from .kv import (
    is_kv_or_state_entry_op as is_kv_or_state_entry_op,
)
from .kv import (
    schedule_draft_kv_writeback,
    schedule_kv_iteration_offload,
    schedule_kv_layer_offload,
    schedule_kv_layer_writeback,
)
from .policy import _PREFETCH_VERSIONS as _PREFETCH_VERSIONS
from .policy import (
    OffloadPolicy,
    offload_resources,
    resolve_case_offload_policy,
    resolve_sku_host_dma_rates,
)
from .policy import _nonnegative as _nonnegative
from .policy import _offload_memory_for as _offload_memory_for
from .policy import _positive as _positive
from .policy import _ratio as _ratio
from .policy import _resolve_policy as _resolve_policy
from .policy import _submit_offload_transfer as _submit_offload_transfer
from .policy import _utilization as _utilization

__all__ = [
    "OffloadPolicy",
    "missing_scenario_error", "resolve_sku_host_dma_rates",
    "resolve_case_offload_policy", "offload_resources", "schedule_expert_layer_offload",
    "schedule_kv_layer_offload", "schedule_kv_layer_writeback",
    "schedule_draft_kv_writeback", "schedule_kv_iteration_offload",
    "StateAccess", "project_state_tiers", "release_offload_access",
    "bind_offload_access_events",
    "is_kv_or_state_entry_op", "is_routed_expert_entry_op",
]
