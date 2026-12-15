# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Compile frontend SSA graphs into hub physical IR.

[Role] Re-export the Layer-5 hub lowering API from 13 cohesive pure-SSA submodules.
[Invariants] Zero legacy ingress types, zero sibling private imports, zero ast.If, strict acyclic internal DAG.
[Timeouts & Locks] No blocking operations or locks in lowering.
[Side-Effect Policy] Pure module re-exports bound directly to pure-SSA implementations.
"""
from __future__ import annotations

from . import abi_query as _aq
from . import compile as _cp
from . import contraction_operands as contraction_operands
from . import contractions as _ct
from . import kernel_spec as _ks
from . import seal as _sl
from . import semantics as _sm
from . import specs_domain as _sd
from . import specs_matrix_attn as _sma
from . import types as _t
from . import values as _v

PlanAbiResolver = _t.PlanAbiResolver
ROPE_PRECOMPUTE_SYMBOL = _t.ROPE_PRECOMPUTE_SYMBOL
SealedSuperKernelProgram = _sl.SealedSuperKernelProgram
SuperKernelTransaction = _sl.SuperKernelTransaction
build_kernel_spec = _ks.build_kernel_spec
communication_group = _v.communication_group
companion_parent_id = _sl.companion_parent_id
compile_logical_program = _cp.compile_logical_program
compile_rank = _cp.compile_rank
project_logical_nodes = _cp.project_logical_nodes
project_logical_ranks = _cp.project_logical_ranks
logical_program_nodes = _cp.logical_program_nodes
prepare_rank_inputs = _v.prepare_rank_inputs
seal_die_physics = _sl.seal_die_physics
seal_execution = _sl.seal_execution
seal_request_view = _sl.seal_request_view
seal_superkernel_region = _sl.seal_superkernel_region
validate_standalone_leaf_family = _ks.validate_standalone_leaf_family

_abi_dtype = _t.abi_dtype
_abi_ports = _v.abi_ports
_abi_query = _aq.build_abi_query
_attention_sequences = _sma.attention_sequences
_attention_spec = _sma.attention_spec
_bind_situ_mx = _ct.bind_situ_mx
_bind_triton_profile = _ks.bind_triton_profile
_bind_vector_native_abi = _aq.bind_vector_native_abi
_collective_spec = _sd.collective_spec
_communication_group = _v.communication_group
_compile_rank = _cp.compile_rank
_declared_abi_port = _t.port
_kernel_companions = _sl.kernel_companions
_kernel_spec = _ks.build_kernel_spec
_layouts = _v.physical_layouts
_logical_attributes = _sm.logical_attributes
_matrix_spec = _sma.matrix_spec
_matrix_transposes = _t.matrix_transposes
_ordered_edges = _v.ordered_edges
_produced = _v.produced_values_for
_rank_inputs = _v.prepare_rank_inputs
_routing_link = _sma.routing_link
_same_rank_value = _t.same_rank_value
_sparse_indexer_spec = _sma.sparse_indexer_spec
_superkernel_dcci_phase = _sl.superkernel_dcci_phase
_symmetric_receive_buffers = _sl.symmetric_receive_buffers
_typed_attention_geometry_tuple = _t.typed_attention_geometry_tuple
_typed_rows_width = _t.typed_rows_width
_uniform_moe_routing = _sd.uniform_moe_routing
_uses_1d_text_rope = _sl.uses_1d_text_rope

__all__ = (
    "PlanAbiResolver", "ROPE_PRECOMPUTE_SYMBOL", "SealedSuperKernelProgram", "SuperKernelTransaction",
    "_abi_dtype", "_abi_ports", "_abi_query", "_attention_sequences", "_attention_spec", "_bind_situ_mx",
    "_bind_triton_profile", "_bind_vector_native_abi", "_collective_spec", "_communication_group", "_compile_rank",
    "_declared_abi_port", "_kernel_companions", "_kernel_spec", "_layouts", "_logical_attributes", "_matrix_spec",
    "_matrix_transposes", "_ordered_edges", "_produced", "_rank_inputs", "_routing_link", "_same_rank_value",
    "_sparse_indexer_spec", "_superkernel_dcci_phase", "_symmetric_receive_buffers",
    "_typed_attention_geometry_tuple", "_typed_rows_width", "_uniform_moe_routing", "_uses_1d_text_rope",
    "build_kernel_spec", "communication_group", "companion_parent_id", "compile_logical_program", "compile_rank",
    "contraction_operands", "logical_program_nodes", "prepare_rank_inputs", "project_logical_nodes",
    "project_logical_ranks", "seal_die_physics", "seal_execution", "seal_request_view",
    "seal_superkernel_region", "validate_standalone_leaf_family",
)
