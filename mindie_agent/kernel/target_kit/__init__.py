# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Engine-agnostic target-side harnesses and packaged clean-room native templates."""

from __future__ import annotations

from pathlib import Path

from mindie_agent.kernel.target_kit.direct_elf_harness import (
    NATIVE_SOURCE_NAMES,
    LauncherBuildResult,
    compile_native_launcher,
    native_source_dir,
    packaged_native_sources,
)
from mindie_agent.kernel.target_kit.linearity_sweeper import (
    LinearitySweepSummary,
    build_2d_grid,
    run_linearity_sweep,
)
from mindie_agent.kernel.target_kit.stateful_verify import (
    SlotBoundaryCheck,
    SpeculativeStepCase,
    StatefulParityReport,
    verify_slot_addressing_64bit,
    verify_speculative_state_outcomes,
)
from mindie_agent.kernel.target_kit.stride_diagnostic import (
    StrideBenchmarkInputs,
    run_three_way_stride_diagnostic,
)


def target_kit_dir() -> Path:
    """Return the installed directory containing pure-Python target harnesses."""
    return Path(__file__).resolve().parent


__all__ = (
    "NATIVE_SOURCE_NAMES",
    "LauncherBuildResult",
    "LinearitySweepSummary",
    "SlotBoundaryCheck",
    "SpeculativeStepCase",
    "StatefulParityReport",
    "StrideBenchmarkInputs",
    "build_2d_grid",
    "compile_native_launcher",
    "native_source_dir",
    "packaged_native_sources",
    "run_linearity_sweep",
    "run_three_way_stride_diagnostic",
    "target_kit_dir",
    "verify_slot_addressing_64bit",
    "verify_speculative_state_outcomes",
)
