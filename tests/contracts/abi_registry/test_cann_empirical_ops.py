# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tests for source-grounded high-frequency A3+A5 empirical ABI templates."""

from __future__ import annotations

import pytest
from mindie_agent.contracts import (
    DEFAULT_ABI_REGISTRY,
    derive_captured_abi_invocation,
    lookup_abi_signature,
)
from mindie_agent.contracts.abi_registry.cann_empirical_ops import TEMPLATES

pytestmark = pytest.mark.tier0


def test_empirical_ops_registered_and_non_colliding() -> None:
    assert len(TEMPLATES) >= 30
    for tmpl in TEMPLATES:
        assert DEFAULT_ABI_REGISTRY.get(tmpl.abi_id) is tmpl
        assert tmpl.notes

    assert lookup_abi_signature(op_type="l2norm_fwd_kernel2").abi_id == "l2norm_fwd_kernel2_loop"
    assert lookup_abi_signature(op_type="allreduceAicpuKernel").abi_id == "HcclAllReduce"
    assert lookup_abi_signature(op_type="allgatherAicpuKernel").abi_id == "HcclAllGather"
    assert lookup_abi_signature(op_type="reduce_scatterAicpuKernel").abi_id == "HcclReduceScatter"

    mx = derive_captured_abi_invocation(
        op_type="DynamicMxQuant",
        input_shapes="16384,17408",
        input_dtypes="DT_BF16",
        input_formats="ND",
        output_shapes="16384,17408;16384,272,2",
        output_dtypes="DT_FLOAT8_E4M3FN;DT_FLOAT8_E8M0",
        output_formats="ND;ND",
    )
    assert mx.status == "complete"
    assert mx.attr_map()["hidden_dim"].value == 17408

    bcast = lookup_abi_signature(op_type="BroadcastTo")
    assert bcast is not None and bcast.abi_id == "aclnnExpand"
    gather_el = lookup_abi_signature(op_type="GatherElements")
    assert gather_el is not None and gather_el.abi_id == "aclnnGather"
    slc = lookup_abi_signature(op_type="Slice")
    assert slc is not None and slc.abi_id == "aclnnSlice"
