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

from mindie_agent.sim.prediction.runtime.host_submission import (
    Allocation as Allocation,
    Any as Any,
    Event as Event,
    Iterable as Iterable,
    MS_PER_S as MS_PER_S,
    Mapping as Mapping,
    ModelingError as ModelingError,
    NS_PER_MS as NS_PER_MS,
    NS_PER_US as NS_PER_US,
    P15_PRIMITIVE_ID as P15_PRIMITIVE_ID,
    Resource as Resource,
    ScheduledIteration as ScheduledIteration,
    StarsDescriptorId as StarsDescriptorId,
    StarsDescriptorQueue as StarsDescriptorQueue,
    StarsDescriptorRecord as StarsDescriptorRecord,
    StarsLaunchEligibility as StarsLaunchEligibility,
    StarsSpec as StarsSpec,
    SubmissionPolicy as SubmissionPolicy,
    ZERO_KERNEL_VIEW_FAMILIES as ZERO_KERNEL_VIEW_FAMILIES,
    _P15_OWNER_ALL as _P15_OWNER_ALL,
    _ZERO_META_WORK_KEYS as _ZERO_META_WORK_KEYS,
    _ZERO_WORK_FIELDS as _ZERO_WORK_FIELDS,
    _diff_ns_intervals as _diff_ns_intervals,
    _extract_p15_cell as _extract_p15_cell,
    _merge_ns_intervals as _merge_ns_intervals,
    _read_p15_metric_ns as _read_p15_metric_ns,
    _to_ns_intervals as _to_ns_intervals,
    compute_uncovered_stars_ns as compute_uncovered_stars_ns,
    dataclass as dataclass,
    field as field,
    interval_union_ns as interval_union_ns,
    is_zero_kernel_view as is_zero_kernel_view,
    p15_first_issue_ms as p15_first_issue_ms,
    p15_issue_interval_ms as p15_issue_interval_ms,
    resolve_stars_launch_eligibility as resolve_stars_launch_eligibility,
)
from mindie_agent.sim.prediction.runtime.split_barrier import (
    DEFAULT_SPLIT_DTYPE_BYTES as DEFAULT_SPLIT_DTYPE_BYTES,
    EagerSplitBarrier as EagerSplitBarrier,
    SplitBarrierResult as SplitBarrierResult,
    SplitBarrierSpec as SplitBarrierSpec,
)
