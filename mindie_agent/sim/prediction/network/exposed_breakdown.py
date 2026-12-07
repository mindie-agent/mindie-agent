# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compatibility exports for causal exposed-time clocks."""

from mindie_agent.sim.schema.json_wire import PlainJsonValue, plain_json_object

from ..runtime.exposed_clocks import (
    ATTRIBUTION_PERCENT_TOLERANCE as ATTRIBUTION_PERCENT_TOLERANCE,
)
from ..runtime.exposed_clocks import (
    BUCKETS as BUCKETS,
)
from ..runtime.exposed_clocks import (
    CLOCK_ABS_TOLERANCE_MS as CLOCK_ABS_TOLERANCE_MS,
)
from ..runtime.exposed_clocks import (
    CLOCK_GAP_ABS_FLOOR_MS as CLOCK_GAP_ABS_FLOOR_MS,
)
from ..runtime.exposed_clocks import (
    CLOCK_GAP_LIMIT_FRACTION as CLOCK_GAP_LIMIT_FRACTION,
)
from ..runtime.exposed_clocks import (
    CLOCK_ULP_MULTIPLIER as CLOCK_ULP_MULTIPLIER,
)
from ..runtime.exposed_clocks import (
    FULL_PERCENT as FULL_PERCENT,
)
from ..runtime.exposed_clocks import (
    METHOD as METHOD,
)
from ..runtime.exposed_clocks import (
    OVERLAP_PRIORITY as OVERLAP_PRIORITY,
)
from ..runtime.exposed_clocks import (
    ExposedClocks as ExposedClocks,
)
from ..runtime.exposed_clocks import (
    advance_clocks as advance_clocks,
)
from ..runtime.exposed_clocks import (
    clock_reconciliation_tolerance as clock_reconciliation_tolerance,
)
from ..runtime.exposed_clocks import (
    communication_clocks as communication_clocks,
)
from ..runtime.exposed_clocks import (
    control_clocks as control_clocks,
)
from ..runtime.exposed_clocks import (
    cube_clocks as cube_clocks,
)
from ..runtime.exposed_clocks import (
    finish_breakdown as finish_breakdown,
)
from ..runtime.exposed_clocks import (
    join_clocks as join_clocks,
)
from ..runtime.exposed_clocks import (
    memory_clocks as memory_clocks,
)
from ..runtime.exposed_clocks import (
    roofline_clocks as roofline_clocks,
)
from ..runtime.exposed_clocks import (
    unavailable_breakdown as _unavailable_breakdown,
)
from ..runtime.exposed_clocks import (
    vector_clocks as vector_clocks,
)
from .exposed_program import StageDescriptor as StageDescriptor


def unavailable_breakdown(reason: str, *, boundary: str) -> dict[str, PlainJsonValue]:
    """Emit the report's existing JSON nulls as Python None values."""
    return plain_json_object(_unavailable_breakdown(reason, boundary=boundary))
