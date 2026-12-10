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

from .engine import (
    TRITON_BUFFER_FEATURE_FLAGS,
    evaluate_triton_program,
    resolve_triton_buffers,
)
from .profiles import (
    ALL_TRITON_IMPLEMENTATION_IDS,
    ATTENTION_TRITON_KERNELS,
    MOE_ROUTING_TRITON_KERNELS,
    RECURRENT_TRITON_KERNELS,
    ROTARY_TRITON_KERNELS,
    VECTOR_TRITON_KERNELS,
    TritonDot,
    TritonKernel,
    TritonKernelProfile,
    TritonLaunchGeometry,
    TritonProgramSpec,
    TritonProgramWork,
    TritonSharedRead,
    TritonTransfer,
    profile_triton_kernel,
    triton_program_for_op,
)

__all__ = [
    "ALL_TRITON_IMPLEMENTATION_IDS",
    "ATTENTION_TRITON_KERNELS",
    "MOE_ROUTING_TRITON_KERNELS",
    "RECURRENT_TRITON_KERNELS",
    "ROTARY_TRITON_KERNELS",
    "TRITON_BUFFER_FEATURE_FLAGS",
    "TritonDot",
    "TritonKernel",
    "TritonKernelProfile",
    "TritonLaunchGeometry",
    "TritonProgramSpec",
    "TritonProgramWork",
    "TritonSharedRead",
    "TritonTransfer",
    "VECTOR_TRITON_KERNELS",
    "evaluate_triton_program",
    "profile_triton_kernel",
    "resolve_triton_buffers",
    "triton_program_for_op",
]
