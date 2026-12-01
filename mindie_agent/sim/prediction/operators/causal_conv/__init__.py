# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Causal 1D convolution and non-contiguous state-copy operators.

[Role] Governed operator package owning ``causal_conv`` device kernel recipes.
[Invariants] Single-owner operator package; no hardware capability sniffing.
[Timeouts & Locks] Pure namespace package; no I/O or locks.
[Side-Effect Policy] Zero import side effects.
"""
from .family_causal_conv import (
    CONV,
    CONV_SOURCE,
    CONV_SPECULATIVE_WIDTH,
    CONV_SUPPORTED_WIDTHS,
    conv_plan,
    conv_schedule,
    conv_spec_terms,
    conv_task_runs,
    conv_token_ops,
    update_geometry,
)
from .leaf import CAUSAL_CONV_DESCRIPTOR

__all__ = [
    "CAUSAL_CONV_DESCRIPTOR",
    "CONV",
    "CONV_SOURCE",
    "CONV_SPECULATIVE_WIDTH",
    "CONV_SUPPORTED_WIDTHS",
    "conv_plan",
    "conv_schedule",
    "conv_spec_terms",
    "conv_task_runs",
    "conv_token_ops",
    "update_geometry",
]
