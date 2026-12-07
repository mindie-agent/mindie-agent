# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compatibility imports for :mod:`mindie_agent.sim.prediction.runtime.host_submission`."""

import math as math
from collections.abc import Iterable as Iterable
from collections.abc import Mapping as Mapping
from dataclasses import dataclass as dataclass
from dataclasses import field as field

from mindie_agent.sim.prediction.engine import Allocation as Allocation
from mindie_agent.sim.prediction.engine import Event as Event
from mindie_agent.sim.prediction.engine import Resource as Resource
from mindie_agent.sim.prediction.runtime.host_submission import (
    _P15_OWNER_ALL as _P15_OWNER_ALL,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    _ZERO_META_WORK_KEYS as _ZERO_META_WORK_KEYS,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    _ZERO_WORK_FIELDS as _ZERO_WORK_FIELDS,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    MS_PER_S as MS_PER_S,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    NS_PER_MS as NS_PER_MS,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    NS_PER_US as NS_PER_US,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    P15_PRIMITIVE_ID as P15_PRIMITIVE_ID,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    ZERO_KERNEL_VIEW_FAMILIES as ZERO_KERNEL_VIEW_FAMILIES,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    ScheduledIteration as ScheduledIteration,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    StarsDescriptorId as StarsDescriptorId,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    StarsDescriptorQueue as StarsDescriptorQueue,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    StarsDescriptorRecord as StarsDescriptorRecord,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    StarsLaunchEligibility as StarsLaunchEligibility,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    SubmissionPolicy as SubmissionPolicy,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    _diff_ns_intervals as _diff_ns_intervals,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    _extract_p15_cell as _extract_p15_cell,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    _merge_ns_intervals as _merge_ns_intervals,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    _read_p15_metric_ns as _read_p15_metric_ns,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    _to_ns_intervals as _to_ns_intervals,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    compute_uncovered_stars_ns as compute_uncovered_stars_ns,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    interval_union_ns as interval_union_ns,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    is_zero_kernel_view as is_zero_kernel_view,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    net_stars_pacing as net_stars_pacing,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    p15_first_issue_ms as p15_first_issue_ms,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    p15_issue_interval_ms as p15_issue_interval_ms,
)
from mindie_agent.sim.prediction.runtime.host_submission import (
    resolve_stars_launch_eligibility as resolve_stars_launch_eligibility,
)
from mindie_agent.sim.prediction.runtime.split_barrier import (
    DEFAULT_SPLIT_DTYPE_BYTES as DEFAULT_SPLIT_DTYPE_BYTES,
)
from mindie_agent.sim.prediction.runtime.split_barrier import (
    EagerSplitBarrier as EagerSplitBarrier,
)
from mindie_agent.sim.prediction.runtime.split_barrier import (
    SplitBarrierResult as SplitBarrierResult,
)
from mindie_agent.sim.prediction.runtime.split_barrier import (
    SplitBarrierSpec as SplitBarrierSpec,
)
from mindie_agent.sim.schema.common import ModelingError as ModelingError
from mindie_agent.sim.schema.device_input import StarsSpec as StarsSpec
