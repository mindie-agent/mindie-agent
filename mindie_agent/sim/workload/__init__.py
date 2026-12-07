# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Workload profile and dataset ingress."""

from .dataset_loader import load_builtin_workload_profile, load_user_workload_dataset

__all__ = ["load_builtin_workload_profile", "load_user_workload_dataset"]
from mindie_agent.sim.workload.prefix_cache import PrefixCacheModel
from mindie_agent.sim.workload.sampler import (
    sample_arrival_stream,
    sample_steady_decode_snapshot,
)
from mindie_agent.sim.workload.viability import evaluate_feature_production_viability

__all__ = [
    *__all__,
    "PrefixCacheModel",
    "evaluate_feature_production_viability",
    "sample_arrival_stream",
    "sample_steady_decode_snapshot",
]
