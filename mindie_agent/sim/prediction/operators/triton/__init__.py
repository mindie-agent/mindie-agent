# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unified Triton AIV and mixed Cube/Vector operator physics."""

from .engine import TRITON_AIV_LEAF_DESCRIPTOR, TritonAivLeafDescriptor, evaluate_triton_program
from .profiles import (
    TritonDot,
    TritonKernel,
    TritonKernelProfile,
    TritonKernelSpec,
    TritonProgramSpec,
    TritonProgramWork,
    TritonSharedRead,
    TritonTransfer,
    profile_triton_kernel,
)

__all__ = [
    "TRITON_AIV_LEAF_DESCRIPTOR",
    "TritonAivLeafDescriptor",
    "TritonDot",
    "TritonKernel",
    "TritonKernelProfile",
    "TritonKernelSpec",
    "TritonProgramSpec",
    "TritonProgramWork",
    "TritonSharedRead",
    "TritonTransfer",
    "evaluate_triton_program",
    "profile_triton_kernel",
]
