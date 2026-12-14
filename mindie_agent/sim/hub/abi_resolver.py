# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Thin compatibility facade for declarative Ascend ABI capability resolution.

[Role]
  Expose clean public contracts from ``mindie_agent.sim.hub.abi`` alongside
  thin backward-compatibility aliases for external callers and ABI leaf-closure
  verification.
[Invariants]
  Strictly Layer 3 acyclic; imports only public names from ``mindie_agent.sim.hub.abi``.
[Timeouts & Locks]
  Static module re-export only; no I/O, subprocesses, or locks.
[Side-Effect Policy]
  Strictly read-only; no runtime side effects on import.
"""

from .abi import (
    CATALOG_IMPLEMENTATIONS,
    DCCI_AFTER_KERNEL_END,
    DECLARED_TRITON_ABIS,
    GROUPED_SWIGLU_RECIPE,
    KNOWN_ABIS,
    NEG_ABI_ID,
    OBSERVED_ABIS,
    OFFLOAD_EXCHANGE,
    OFFLOAD_GATHER,
    OFFLOAD_SPARSE_KV,
    OFFLOAD_SPARSE_MOE,
    RECURRENT_ABIS,
    SHARED_SWIGLU_GATE_RECIPE,
    SHARED_SWIGLU_RECIPE,
    SPEC,
    SUPERKERNEL_FAMILY,
    SWAP_BLOCKS,
    AbiCallContext,
    AbiCompileKey,
    AbiDescriptor,
    DefaultAbiCapabilityResolver,
    ProbedAbiRegistry,
    SourceLogicalAbi,
    SuperKernelAbiBinding,
    SuperKernelCore,
    SwiGluBoundary,
    binding_for,
    deferred_primitive,
    gdn_chunk64_supported,
    grouped_swiglu_abi,
    is_dcci_primitive,
    is_shipping_abi_available,
    is_superkernel_primitive,
    load_abi_spec,
    load_cann_abi_snapshot,
    mqsmla_heads_supported,
    release_for,
    resolve_abi_registry,
    select_candidates,
    shared_int32_matmul,
    shared_swiglu_fused_width,
    superkernel_capability_gap,
    superkernel_dcci_floor,
)

# Thin backward-compatibility aliases for external B2/B4 callers and leaf-closure CI.
_Abi = AbiDescriptor
_Call = AbiCallContext
_CATALOG_IMPLEMENTATIONS = CATALOG_IMPLEMENTATIONS
_DECLARED_TRITON_ABIS = DECLARED_TRITON_ABIS
_GROUPED_SWIGLU_RECIPE = GROUPED_SWIGLU_RECIPE
_KNOWN_ABIS = KNOWN_ABIS
_OBSERVED_ABIS = OBSERVED_ABIS
_OFFLOAD_EXCHANGE = OFFLOAD_EXCHANGE
_OFFLOAD_GATHER = OFFLOAD_GATHER
_OFFLOAD_SPARSE_KV = OFFLOAD_SPARSE_KV
_OFFLOAD_SPARSE_MOE = OFFLOAD_SPARSE_MOE
_RECURRENT_ABIS = RECURRENT_ABIS
_SWAP_BLOCKS = SWAP_BLOCKS
_binding_for = binding_for
_candidates = select_candidates
_deferred_primitive = deferred_primitive
_is_dcci_primitive = is_dcci_primitive
_is_superkernel_primitive = is_superkernel_primitive
_release = release_for
_shared_int32_matmul = shared_int32_matmul

__all__ = (
    "CATALOG_IMPLEMENTATIONS", "DCCI_AFTER_KERNEL_END", "DECLARED_TRITON_ABIS",
    "GROUPED_SWIGLU_RECIPE", "KNOWN_ABIS", "NEG_ABI_ID", "OBSERVED_ABIS",
    "OFFLOAD_EXCHANGE", "OFFLOAD_GATHER", "OFFLOAD_SPARSE_KV", "OFFLOAD_SPARSE_MOE",
    "RECURRENT_ABIS", "SHARED_SWIGLU_GATE_RECIPE", "SHARED_SWIGLU_RECIPE",
    "SPEC", "SUPERKERNEL_FAMILY", "SWAP_BLOCKS",
    "AbiCallContext", "AbiCompileKey", "AbiDescriptor", "DefaultAbiCapabilityResolver",
    "ProbedAbiRegistry", "SourceLogicalAbi", "SuperKernelAbiBinding", "SuperKernelCore",
    "SwiGluBoundary", "binding_for", "deferred_primitive", "gdn_chunk64_supported",
    "grouped_swiglu_abi", "is_dcci_primitive", "is_shipping_abi_available",
    "is_superkernel_primitive", "load_abi_spec", "load_cann_abi_snapshot", "mqsmla_heads_supported",
    "release_for", "resolve_abi_registry", "select_candidates", "shared_int32_matmul",
    "shared_swiglu_fused_width", "superkernel_capability_gap", "superkernel_dcci_floor",
    "_Abi", "_CATALOG_IMPLEMENTATIONS", "_Call", "_DECLARED_TRITON_ABIS",
    "_GROUPED_SWIGLU_RECIPE", "_KNOWN_ABIS", "_OBSERVED_ABIS", "_OFFLOAD_EXCHANGE",
    "_OFFLOAD_GATHER", "_OFFLOAD_SPARSE_KV", "_OFFLOAD_SPARSE_MOE", "_RECURRENT_ABIS",
    "_SWAP_BLOCKS", "_binding_for", "_candidates", "_deferred_primitive",
    "_is_dcci_primitive", "_is_superkernel_primitive", "_release", "_shared_int32_matmul",
)
