# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True, slots=True)
class StepPlan:
    """Immutable compiled structural graph header (mirrors C11 ``const msim_step_graph_t``)."""

    structural_sha256: str
    task_count: int
    edge_count: int
    resource_names: tuple[str, ...]
    owner_group_count: int
    wave_template_count: int = 0
    schema_version: Literal["sim.step_plan/1"] = field(init=False, default="sim.step_plan/1")
