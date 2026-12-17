# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compile frontend SSA graphs into hub physical IR."""
from __future__ import annotations

from . import contraction_operands
from .compile import (
    compile_logical_program,
    compile_rank,
    logical_program_nodes,
    project_logical_nodes,
    project_logical_ranks,
)
from .kernel_spec import build_kernel_spec, validate_standalone_leaf_family
from .seal import (
    SealedSuperKernelProgram,
    SuperKernelTransaction,
    companion_parent_id,
    seal_die_physics,
    seal_execution,
    seal_request_view,
    seal_superkernel_region,
)
from .types import ROPE_PRECOMPUTE_SYMBOL, PlanAbiResolver
from .values import communication_group, prepare_rank_inputs

__all__ = (
    "PlanAbiResolver", "ROPE_PRECOMPUTE_SYMBOL", "SealedSuperKernelProgram", "SuperKernelTransaction",
    "build_kernel_spec", "communication_group", "companion_parent_id", "compile_logical_program", "compile_rank",
    "contraction_operands", "logical_program_nodes", "prepare_rank_inputs", "project_logical_nodes",
    "project_logical_ranks", "seal_die_physics", "seal_execution", "seal_request_view",
    "seal_superkernel_region", "validate_standalone_leaf_family",
)
