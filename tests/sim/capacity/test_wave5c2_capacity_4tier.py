# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Exercise extension storage pools and full-lifetime aligned bounce backing."""

import json
from dataclasses import replace

import pytest
from _support.memory_cases import case, sparse_mla_case
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.ir.window_lag import BounceBufferLease, MemoryPoolTier
from mindie_agent.sim.prediction.capacity import (
    HBM,
    HOST_DRAM,
    SSD_NVME,
    Memory,
    MemoryPolicy,
    ScheduledBounceBufferLease,
    StoragePoolId,
    memfabric_shared_host_bytes,
)
from mindie_agent.sim.prediction.runtime.state import RuntimeState
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.schema.memory import ResidentGrantEntry
from mindie_agent.sim.schema.runtime_execution import LayerIntEntry, SparseKvOffloadBudgetSpec
from mindie_agent.sim.schema.runtime_receipt import SparseKvOffloadOptions

pytestmark = pytest.mark.tier0

_CXL = StoragePoolId("CXL_POOL")
_ALIGNMENT = 1 << 21


def _four_tier_memory() -> Memory:
    parsed = parse_case(case())
    machine = replace(parsed.machine, topology_options=(("storage_pools", {
        HOST_DRAM.value: {"capacity_bytes": 2 * _ALIGNMENT, "alignment_bytes": _ALIGNMENT},
        SSD_NVME.value: {"capacity_bytes": 8192, "alignment_bytes": 4096},
        _CXL.value: {"capacity_bytes": 8192, "alignment_bytes": 4096},
    }),))
    return Memory(replace(parsed, machine=machine), MemoryPolicy(
        derive_workspace=False, storage_pools=(HBM, HOST_DRAM, SSD_NVME, _CXL),
    ))


def test_four_tier_grants_are_bounded_and_atomic():
    memory = _four_tier_memory()
    memory.bind_runtime(RuntimeState(resources={}))
    assert memory.grant_batch(0, (
        {"name": "device", "tier": HBM, "bytes": 40},
        {"name": "host", "tier": HOST_DRAM, "bytes": 100},
        {"name": "ssd", "tier": SSD_NVME, "bytes": 1000},
        {"name": "cxl", "tier": _CXL, "bytes": 4096},
        {"name": "cxl-alias", "tier": _CXL, "bytes": 4096, "alias_of": "cxl"},
    ))
    rows = {row.pool: row for row in memory.storage_pool_residency()}
    assert {pool: row.resident_bytes for pool, row in rows.items()} == {
        HBM: 40, HOST_DRAM: 100, SSD_NVME: 1000, _CXL: 4096,
    }
    report = memory.to_dict()
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    grants = memory.resident_memory_receipt().dies[0].grants
    assert any(grant.tier == _CXL.value and grant.allocated_bytes == 4096 for grant in grants)
    version = memory.budget_version
    assert not memory.grant_batch(0, (
        {"name": "fits-ssd", "tier": SSD_NVME, "bytes": 1},
        {"name": "spills-cxl", "tier": _CXL, "bytes": 4097},
    ))
    assert memory.budget_version == version
    assert memory.release_grant(0, "cxl")
    assert not memory.grant_batch(0, ({"name": "spills-cxl", "tier": _CXL, "bytes": 4097},))
    assert memory.release_grant(0, "cxl-alias")
    assert memory.grant_batch(0, ({"name": "now-fits", "tier": _CXL, "bytes": 8192},))


def test_aligned_leases_overlap_through_last_use_and_reuse_at_boundary():
    memory = _four_tier_memory()
    host = BounceBufferLease(MemoryPoolTier.HOST_DRAM, 1, 1)
    cxl = BounceBufferLease(MemoryPoolTier.CXL_MEM, 1, 4097, Slot.of(_CXL))
    assert memory.reserve_bounce_buffer_leases((
        ScheduledBounceBufferLease(host, 0, 10),
        ScheduledBounceBufferLease(host, 2, 8),
        ScheduledBounceBufferLease(cxl, 0, 10),
    ))
    assert memory.reserve_bounce_buffer_leases((ScheduledBounceBufferLease(host, 10, 12),))
    version = memory.budget_version
    assert not memory.reserve_bounce_buffer_leases((
        ScheduledBounceBufferLease(host, 12, 16),
        ScheduledBounceBufferLease(host, 7, 9),
    ))
    assert memory.budget_version == version
    rows = {row.pool: row for row in memory.storage_pool_residency()}
    assert rows[HOST_DRAM].bounce_peak_bytes == 2 * _ALIGNMENT
    assert rows[_CXL].bounce_peak_bytes == 8192
    assert not memory.grant_batch(0, ({"name": "cxl", "tier": _CXL, "bytes": 1},))
    assert not memory.grant_batch(0, ({"name": "host", "tier": HOST_DRAM, "bytes": 1},))
    assert memory.reserve_bounce_buffer_leases((
        ScheduledBounceBufferLease(host, 12, 16),
        ScheduledBounceBufferLease(host, 12, 16),
    ))


def test_policy_bounce_backing_counts_aligned_slots():
    original = _four_tier_memory()
    oversized = BounceBufferLease(MemoryPoolTier.HOST_DRAM, 2, _ALIGNMENT + 1)
    with pytest.raises(ValueError, match="memory_bounce_pool_capacity_exceeded"):
        Memory(original.case, replace(original.policy, bounce_buffer_leases=(oversized,)))


def test_memfabric_bills_one_aligned_shared_backing_per_replica():
    assert memfabric_shared_host_bytes(_ALIGNMENT + 1, 1) == 4 * _ALIGNMENT
    raw = sparse_mla_case(tp=2)
    raw["machine"]["sku"] = "Ascend910_9362"
    parsed = parse_case(raw)
    # Both layers have their own 512 + 64 BF16 latent cache. The second
    # layer shares the first layer's indexer, and TP shares one host pool.
    row_bytes = (512 + 64) * 2
    budget = SparseKvOffloadBudgetSpec(
        options=Slot.of(SparseKvOffloadOptions(use_fused_copy_sfa=Slot.of(True))),
        tp=2, tp_groups=((0, 1),), offload_layers=(0, 1), offload_layers_by_stage=((0, 1),),
        full_indexer_layers=(0,), shared_indexer_layers=(1,),
        kv_row_bytes=row_bytes, kv_row_bytes_by_layer=(LayerIntEntry(0, row_bytes), LayerIntEntry(1, row_bytes)),
        block_size=128, topk_buffer_size=2048, dram_pool_bytes_per_dp=64 * _ALIGNMENT,
    )
    overrides = replace(
        parsed.runtime.execution_overrides, sparse_kv_offload=True, sparse_kv_offload_budget=Slot.of(budget),
    )
    memory = Memory(replace(parsed, runtime=replace(parsed.runtime, execution_overrides=overrides)))
    assert memory.host_dram_cache_bytes(1) == 128 * 2 * row_bytes
    assert memory.resize(0, "r", 1)
    rows = [row for row in memory.storage_pool_residency() if row.pool == HOST_DRAM]
    assert len(rows) == 1
    assert rows[0].alignment_bytes == _ALIGNMENT
    assert rows[0].resident_bytes == 3 * _ALIGNMENT
    assert memory.resize(0, "other", 1)
    assert memory.host_occupied_bytes(0) == 3 * _ALIGNMENT


def test_runtime_policy_decodes_an_extension_pool_and_aligned_lease():
    original = _four_tier_memory()
    runtime = replace(original.case.runtime, memory={
        "derive_workspace": False,
        "storage_pools": [HBM.value, HOST_DRAM.value, SSD_NVME.value, _CXL.value],
        "bounce_buffer_leases": [{
            "pool": MemoryPoolTier.CXL_MEM.value,
            "storage_pool_id": _CXL.value,
            "slot_count": 1,
            "slot_bytes": 4097,
        }],
    })
    memory = Memory(replace(original.case, runtime=runtime))
    row = next(row for row in memory.storage_pool_residency() if row.pool == _CXL)
    assert row.bounce_peak_bytes == row.capacity_bytes == 8192
    assert not memory.grant_batch(0, ({"name": "cxl", "tier": _CXL, "bytes": 1},))


def test_hbm_bounce_and_extra_grants_are_both_charged_at_the_historical_peak():
    memory = _four_tier_memory()
    lease = BounceBufferLease(MemoryPoolTier.HBM, 1, 128)
    assert memory.reserve_bounce_buffer_leases((ScheduledBounceBufferLease(lease, 0, 10),))
    assert memory.grant_batch(0, ({"name": "temporary", "tier": HBM, "bytes": 512},))
    assert memory.release_grant(0, "temporary")
    baseline = memory.resident_memory_receipt().dies[0]
    extra = ResidentGrantEntry("extra", "test", "extra", allocated_bytes=64)
    die = memory.resident_memory_receipt(extra_grants=(extra,)).dies[0]
    assert die.simultaneous_live_hbm_bytes == baseline.simultaneous_live_hbm_bytes + 64
    assert die.simultaneous_peak_hbm_bytes == baseline.simultaneous_peak_hbm_bytes + 64
