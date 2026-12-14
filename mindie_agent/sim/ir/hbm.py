# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Directional HBM service, in the units of the supplied read and write times.

[Role] Separate the convex capacity constraint from observed bidirectional
turnaround. A unidirectional stream never pays for a bus reversal.
"""

from mindie_agent.contracts.ir.hardware import hbm_service_time


def hbm_linear_alpha(alpha: float) -> float:
    """The two-row relaxation must not charge a pure direction above its peak."""
    return min(alpha, 1.0)


def hbm_row_times(read: float, write: float, alpha: float) -> tuple[float, float]:
    """Directional capacity demands for traffic issued together on a single die."""
    if alpha <= 1.0:
        return read + alpha * write, write + alpha * read
    service = hbm_service_time(read, write, alpha)
    return service, service
