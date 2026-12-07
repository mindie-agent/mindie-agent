# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Project declared operator records into typed per-value structure facts.

[Role] Preserve existing typed outputs, source/target views, transforms, scale
  associations, semantic attrs and state facts before falling back to the
  compact comparison tuple.
[Invariants] A comparison tuple adds only fields it declares. A lone native
  name is a correspondence, not a selection. Missing layout/shape/ABI becomes a
  named gap; measured shapes never gate recognition.
[Timeouts & Locks] Bounded metadata arithmetic; no I/O, locks or device access.
[Side-Effect Policy] Pure records; no profiler, capture or timing dependency.
"""
import math
import re

from .projection import typed_values

__all__ = (
    "math",
    "re",
    "typed_values",
)
