# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Static resident HBM memory and Paged KV capacity receipt (Stage 1 fork).

[Role] Compute static per-rank resident HBM breakdown (weights, worst-case
  activations, HCCL comm buffers, O(1) recurrent state pool, Paged KV pool
  capacity and demand) and OOM feasibility directly from ``ResolvedScenario``.
[Invariants] Strictly pure deterministic arithmetic forked directly from
  ``ResolvedScenario``; never requires compiling a dynamic step graph.
  Paged KV block counts always use ``allocator_block_size`` rather than
  ``kernel_block_size``.
[Timeouts & Locks] Pure integer arithmetic; no I/O or locks.
[Side-Effect Policy] None.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

from mindie_agent.sim.spec.diagnostics import invalid_value_error
from mindie_agent.sim.spec.overrides import UNSET, Maybe, is_set

from . import modes
from .scenario import ResolvedScenario

BYTES_PER_MIB: Final[int] = 1024 * 1024
DEFAULT_HCCL_BUFFSIZE_MIB: Final[int] = 200
DEFAULT_HCCL_EP_BUFFSIZE_MIB: Final[int] = 2048
_ACTIVATION_LIVE_BUFFERS: Final[int] = 4
_BF16_ELEMENT_BYTES: Final[int] = 2


@dataclass(frozen=True, slots=True)
class ResidentMemoryReceipt:
    """Static per-rank HBM residency breakdown, KV pool capacity, and OOM verdict."""

    sku: str
    hbm_capacity_bytes: int
    usable_hbm_bytes: int
    weights_bytes: int
    activations_peak_bytes: int
    hccl_comm_buffer_bytes: int
    recurrent_state_pool_bytes: int
    kv_cache_available_bytes: int
    kv_cache_required_bytes: int
    total_resident_bytes: int
    free_hbm_bytes: int
    max_kv_blocks_per_rank: int
    max_kv_tokens_per_rank: int
    allocator_block_size: int
    kernel_block_size: int
    is_oom: bool
    oom_reason: str
    spec_digest: str
    resolved_digest: str
    table_sha256: str
    effective_table_sha256: str


def _resolve_hccl_buffer_bytes(scenario: ResolvedScenario) -> int:
    env = scenario.spec.env
    world = scenario.parallel.world_size
    if is_set(env.hccl_buffsize_mib):
        base_mib = env.hccl_buffsize_mib
    else:
        base_mib = DEFAULT_HCCL_BUFFSIZE_MIB if world > 1 else 0
    if is_set(env.hccl_buffsize_ep_mib):
        ep_mib = env.hccl_buffsize_ep_mib
    else:
        ep_mib = DEFAULT_HCCL_EP_BUFFSIZE_MIB if scenario.parallel.ep > 1 and scenario.model_traits.is_moe else 0
    return (base_mib + ep_mib) * BYTES_PER_MIB


def _resolve_target_kv_tokens(
    scenario: ResolvedScenario,
    target_total_kv_tokens: Maybe[int],
) -> int:
    if is_set(target_total_kv_tokens):
        if type(target_total_kv_tokens) is not int or target_total_kv_tokens < 0:
            raise invalid_value_error(
                "target_total_kv_tokens",
                target_total_kv_tokens,
                reason="target_total_kv_tokens must be a non-negative integer.",
                suggested_fix="Pass an integer >= 0.",
            )
        return target_total_kv_tokens
    wl = scenario.spec.workload
    if scenario.model_traits.is_diffusion:
        return 0
    if is_set(wl.concurrency) and is_set(wl.prompt_tokens):
        out_tokens = (
            0
            if scenario.serving.deployment_role == modes.DeploymentRole.PD_PREFILL.value
            else (wl.output_tokens if is_set(wl.output_tokens) else 0)
        )
        per_dp = math.ceil(wl.concurrency / scenario.parallel.dp)
        return per_dp * (wl.prompt_tokens + out_tokens)
    return 0


def compute_resident_memory(
    scenario: ResolvedScenario,
    *,
    target_total_kv_tokens: Maybe[int] = UNSET,
) -> ResidentMemoryReceipt:
    """Compute static per-rank resident HBM memory, Paged KV capacity, and OOM verdict."""
    cap = scenario.capacity
    hbm_capacity = scenario.hardware.hbm_bytes_per_device
    usable_hbm = int(math.floor(hbm_capacity * cap.gpu_memory_utilization))

    weights_bytes = scenario.weight_layout.max_stage_weight_bytes + scenario.weight_layout.draft_weight_bytes
    act_elem_bytes = _BF16_ELEMENT_BYTES
    activations_peak = (
        cap.max_num_batched_tokens
        * scenario.model_spec.hidden_size
        * act_elem_bytes
        * _ACTIVATION_LIVE_BUFFERS
    )
    hccl_bytes = _resolve_hccl_buffer_bytes(scenario)
    recurrent_pool = cap.recurrent_state_bytes_per_seq_per_rank * cap.max_num_seqs
    fixed_non_kv = weights_bytes + activations_peak + hccl_bytes + recurrent_pool
    kv_available = max(0, usable_hbm - fixed_non_kv)

    alloc_block = cap.allocator_block_size
    bytes_per_block = cap.kv_bytes_per_token_per_rank * alloc_block
    if bytes_per_block > 0:
        max_kv_blocks = kv_available // bytes_per_block
        max_kv_tokens = max_kv_blocks * alloc_block
    else:
        max_kv_blocks = 0
        max_kv_tokens = 0

    req_tokens = _resolve_target_kv_tokens(scenario, target_total_kv_tokens)
    if req_tokens > 0 and bytes_per_block > 0:
        req_blocks = math.ceil(req_tokens / alloc_block)
        kv_required = req_blocks * bytes_per_block
    else:
        kv_required = 0

    total_resident = fixed_non_kv + kv_required
    free_hbm = usable_hbm - total_resident
    if fixed_non_kv > usable_hbm:
        is_oom = True
        oom_reason = (
            f"Fixed non-KV footprint ({fixed_non_kv} B: weights={weights_bytes}, "
            f"activations={activations_peak}, hccl={hccl_bytes}, recurrent={recurrent_pool}) "
            f"exceeds usable HBM ({usable_hbm} B)."
        )
    elif total_resident > usable_hbm:
        is_oom = True
        oom_reason = (
            f"Total resident HBM ({total_resident} B including kv_required={kv_required} B for "
            f"{req_tokens} tokens) exceeds usable HBM ({usable_hbm} B; max_kv_tokens={max_kv_tokens})."
        )
    else:
        is_oom = False
        oom_reason = ""

    return ResidentMemoryReceipt(
        sku=scenario.hardware.sku,
        hbm_capacity_bytes=hbm_capacity,
        usable_hbm_bytes=usable_hbm,
        weights_bytes=weights_bytes,
        activations_peak_bytes=activations_peak,
        hccl_comm_buffer_bytes=hccl_bytes,
        recurrent_state_pool_bytes=recurrent_pool,
        kv_cache_available_bytes=kv_available,
        kv_cache_required_bytes=kv_required,
        total_resident_bytes=total_resident,
        free_hbm_bytes=free_hbm,
        max_kv_blocks_per_rank=max_kv_blocks,
        max_kv_tokens_per_rank=max_kv_tokens,
        allocator_block_size=alloc_block,
        kernel_block_size=cap.kernel_block_size,
        is_oom=is_oom,
        oom_reason=oom_reason,
        spec_digest=scenario.spec_digest,
        resolved_digest=scenario.resolved_digest,
        table_sha256=scenario.table_sha256,
        effective_table_sha256=scenario.effective_table_sha256,
    )


__all__ = [
    "BYTES_PER_MIB",
    "DEFAULT_HCCL_BUFFSIZE_MIB",
    "DEFAULT_HCCL_EP_BUFFSIZE_MIB",
    "ResidentMemoryReceipt",
    "compute_resident_memory",
]
