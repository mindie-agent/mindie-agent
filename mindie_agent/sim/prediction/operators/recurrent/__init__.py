# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Recurrent state-program and linear-attention pipeline operators.

[Role] Governed operator package owning ``recurrent`` device kernel recipes.
[Invariants] Single-owner operator package; consume sealed ABI and hardware bindings.
[Timeouts & Locks] No I/O or locks.
[Side-Effect Policy] Zero import side effects.
"""

from .leaf import RECURRENT_DESCRIPTOR as RECURRENT_DESCRIPTOR
from .leaf import PlacedRecurrentKernelSpec as PlacedRecurrentKernelSpec
from .leaf import RecurrentStateTransfer as RecurrentStateTransfer
