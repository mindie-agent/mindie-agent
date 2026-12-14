# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Declarative table-driven Ascend ABI capability resolution package.

[Role]
  Public entry surface for ``mindie_agent.sim.hub.abi`` backed by sealed JSON
  ``resolver_spec`` tables (``types``, ``spec_loader``, ``rule_engine``,
  ``query_attention``, ``query_indexer``, ``port_projection``, ``signatures``,
  ``resolver``).
[Invariants]
  Strictly Layer 3 acyclic; zero intra-package private ``_xxx`` imports.
[Timeouts & Locks]
  Static module re-export only; no I/O, subprocesses, or locks.
[Side-Effect Policy]
  Strictly read-only; no runtime side effects on import.
"""

from .resolver import DefaultAbiCapabilityResolver
from .rule_engine import binding_for, select_candidates
from .signatures import shared_int32_matmul
from .spec_loader import (
    CATALOG_IMPLEMENTATIONS,
    DECLARED_TRITON_ABIS,
    KNOWN_ABIS,
    NEG_ABI_ID,
    OBSERVED_ABIS,
    OFFLOAD_EXCHANGE,
    OFFLOAD_GATHER,
    OFFLOAD_SPARSE_KV,
    OFFLOAD_SPARSE_MOE,
    RECURRENT_ABIS,
    SPEC,
    SWAP_BLOCKS,
    grouped_swiglu_abi,
    load_abi_spec,
)
from .types import (
    DCCI_AFTER_KERNEL_END,
    GROUPED_SWIGLU_RECIPE,
    SHARED_SWIGLU_GATE_RECIPE,
    SHARED_SWIGLU_RECIPE,
    SUPERKERNEL_FAMILY,
    AbiCallContext,
    AbiCompileKey,
    AbiDescriptor,
    ProbedAbiRegistry,
    SourceLogicalAbi,
    SuperKernelAbiBinding,
    SuperKernelCore,
    SwiGluBoundary,
    deferred_primitive,
    gdn_chunk64_supported,
    is_dcci_primitive,
    is_shipping_abi_available,
    is_superkernel_primitive,
    load_cann_abi_snapshot,
    mqsmla_heads_supported,
    release_for,
    resolve_abi_registry,
    shared_swiglu_fused_width,
    superkernel_capability_gap,
    superkernel_dcci_floor,
)

__all__ = (
    "CATALOG_IMPLEMENTATIONS",
    "DCCI_AFTER_KERNEL_END",
    "DECLARED_TRITON_ABIS",
    "GROUPED_SWIGLU_RECIPE",
    "KNOWN_ABIS",
    "NEG_ABI_ID",
    "OBSERVED_ABIS",
    "OFFLOAD_EXCHANGE",
    "OFFLOAD_GATHER",
    "OFFLOAD_SPARSE_KV",
    "OFFLOAD_SPARSE_MOE",
    "RECURRENT_ABIS",
    "SHARED_SWIGLU_GATE_RECIPE",
    "SHARED_SWIGLU_RECIPE",
    "SPEC",
    "SUPERKERNEL_FAMILY",
    "SWAP_BLOCKS",
    "AbiCallContext",
    "AbiCompileKey",
    "AbiDescriptor",
    "DefaultAbiCapabilityResolver",
    "ProbedAbiRegistry",
    "SourceLogicalAbi",
    "SuperKernelAbiBinding",
    "SuperKernelCore",
    "SwiGluBoundary",
    "binding_for",
    "deferred_primitive",
    "gdn_chunk64_supported",
    "grouped_swiglu_abi",
    "is_dcci_primitive",
    "is_shipping_abi_available",
    "is_superkernel_primitive",
    "load_abi_spec",
    "load_cann_abi_snapshot",
    "mqsmla_heads_supported",
    "release_for",
    "resolve_abi_registry",
    "select_candidates",
    "shared_int32_matmul",
    "shared_swiglu_fused_width",
    "superkernel_capability_gap",
    "superkernel_dcci_floor",
)
