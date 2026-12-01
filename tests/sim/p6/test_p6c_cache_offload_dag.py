# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import pytest
from mindie_agent.sim.ir import CacheStateABI, CacheTransferContract
from mindie_agent.sim.prediction.cache_path import CacheGeometry, CacheState, CacheTransfer
from mindie_agent.sim.prediction.cache_path.contracts import cache_access_geometry
from mindie_agent.sim.prediction.runtime.credit_transfer import FiniteTransfer

pytestmark = pytest.mark.tier0


def test_producer_geometry_uses_storage_dtype_and_physical_pages():
    abi = CacheStateABI("bf16", "int8", None, "fp32", "bf16", False, "ND", "none")
    geometry = cache_access_geometry(abi, "gqa_kv", rows=129, width=32)
    assert (geometry.row_bytes, geometry.page_bytes) == (64, 8192)
    state = CacheState(CacheGeometry(capacity_bytes=16384))
    reservation = state.prepare_access("producer", geometry)
    assert reservation.result.logical_bytes == 129 * 64
    reservation.cancel()
    assert state.resident_bytes == 0
    assert state.inflight_identities == 0


def test_offload_transfer_preserves_wire_work_and_credit_limits():
    contract = CacheTransferContract(
        "offload", "gqa_kv", "host_to_hbm", "bf16", "bf16", "ND", "ND", (), (0,),
        ((0, 128),), 128, 0, 256, "PCIe_H2D",
    )
    transfer = CacheTransfer.from_contract(contract, transport_resource="pcie", hbm_resource="hbm", outstanding=2)
    assert transfer.work == (("pcie", 256), ("hbm", 128))
    assert FiniteTransfer(dict(transfer.work), outstanding=transfer.outstanding).outstanding == 2
