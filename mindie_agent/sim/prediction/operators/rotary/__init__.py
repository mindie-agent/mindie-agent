# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Track A descriptor for rotary kernels."""

from mindie_agent.sim.ir.hub_contracts import LeafKernelDescriptor
from mindie_agent.sim.prediction.operators.triton import TRITON_BUFFER_FEATURE_FLAGS

from .common import (
    ABI_IMPLEMENTATION,
    IMPLEMENTATION,
    PARTIAL_SOURCES,
    ROTARY_LEAF_ABIS,
    ROTARY_TRITON_IDS,
    SOURCES,
    RotaryPhysics,
)

ROTARY_DESCRIPTOR = LeafKernelDescriptor(
    "rotary", frozenset({"vector_norm"}),
    ROTARY_LEAF_ABIS | ROTARY_TRITON_IDS | {IMPLEMENTATION, ABI_IMPLEMENTATION},
    RotaryPhysics(),
    declared_feature_flags=TRITON_BUFFER_FEATURE_FLAGS,
    supports_periodic_waves=True,
    upstream_sources=tuple(source.relative_path for source in (*SOURCES, *PARTIAL_SOURCES)),
)

__all__ = ["ROTARY_DESCRIPTOR"]
