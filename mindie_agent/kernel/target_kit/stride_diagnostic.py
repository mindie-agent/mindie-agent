# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""3-Way Sim stride diagnostic harness separating framework layout penalties from kernel headroom."""

from __future__ import annotations

from dataclasses import dataclass

from mindie_agent.contracts.kernel import StrideDiagnosticReport
from mindie_agent.kernel.evaluate import evaluate_stride_diagnostic


@dataclass(frozen=True, slots=True)
class StrideBenchmarkInputs:
    region: str
    real_stride_us: float
    contiguous_us: float
    l_star_us: float
    layout_penalty_threshold: float = 1.25
    kernel_headroom_threshold: float = 1.35


def run_three_way_stride_diagnostic(inputs: StrideBenchmarkInputs) -> StrideDiagnosticReport:
    """Classify Real-Framework-Stride vs Contiguous vs Sim-L* and emit CoDesignOrder when layout-bound."""
    return evaluate_stride_diagnostic(
        inputs.real_stride_us,
        inputs.contiguous_us,
        inputs.l_star_us,
        region=inputs.region,
        layout_penalty_threshold=inputs.layout_penalty_threshold,
        kernel_headroom_threshold=inputs.kernel_headroom_threshold,
    )
