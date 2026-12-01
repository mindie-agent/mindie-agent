# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compatibility imports for :mod:`mindie_agent.sim.prediction.runtime.split_barrier`."""

from mindie_agent.sim.prediction.runtime.split_barrier import (
    DEFAULT_SPLIT_DTYPE_BYTES as DEFAULT_SPLIT_DTYPE_BYTES,
    EagerSplitBarrier as EagerSplitBarrier,
    Event as Event,
    GBPS_TO_BYTES_PER_MS as GBPS_TO_BYTES_PER_MS,
    Iterable as Iterable,
    MS_PER_S as MS_PER_S,
    ModelingError as ModelingError,
    Resource as Resource,
    SplitBarrierResult as SplitBarrierResult,
    SplitBarrierSpec as SplitBarrierSpec,
    dataclass as dataclass,
    host_solo_resource_name as host_solo_resource_name,
    host_transfer_demand as host_transfer_demand,
    math as math,
    root_complex_resources_for_dies as root_complex_resources_for_dies,
)
