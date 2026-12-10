# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed KDA output-writeback and speculative scatter contract helpers.

[Role] Construct non-lossy VectorSemantics and NativeCallDeclaration contracts for KDA writeback ops.
[Invariants] Pure data construction; strictly acyclic below ``recurrent_linear_builders``.
[Timeouts & Locks] Pure computation.
[Side-Effect Policy] No I/O.
"""
from __future__ import annotations

from math import ceil
from typing import Final

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.op_contracts import OpPortContract
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    KernelExecutionDeclarations,
    TritonLaunchDeclaration,
)
from mindie_agent.sim.ir.op_semantics import VectorSemantics, VectorTermBinding
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.recurrent_linear_geometry import (
    BF16_BYTES,
    QK_INPUTS,
)
from mindie_agent.sim.prediction.operators.recurrent.leaf import KDA_RECOVER_SSM_VERIFY
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef

_OUTPUT_WRITEBACK_TILE_BYTES = 16384
_INT32_BYTES = 4
KDA_SPEC_SCATTER_ABI: Final = cann_symbols.InplaceIndexCopy
KDA_SPEC_SCATTER_KERNEL: Final = "ScatterUpdate"
KDA_SPEC_SCATTER_CALLER: Final = "torch.Tensor.index_copy_"
KDA_RECURRENT_ABI: Final = cann_symbols.RecurrentKda

KDA_SPEC_SCATTER_SOURCE: DeclarationSource = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    relative_path="vllm_ascend/models/glm5next/kda.py",
    source_sha256="",
).to_declaration("Glm5NextKDA._forward_core")

KDA_RECOVER_VERIFY_SOURCE: DeclarationSource = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    relative_path="vllm_ascend/ops/triton/kda/recoverssm.py",
    source_sha256="",
).to_declaration(KDA_RECOVER_SSM_VERIFY)

KDA_RECURRENT_SOURCE: DeclarationSource = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    relative_path="vllm_ascend/models/glm5next/ops/kda.py",
    source_sha256="",
).to_declaration("RecurrentKda")


def vector_port(name: str, dtype: str | DTypeCode, shape: tuple[int, ...]) -> TensorPortContract:
    size = ceil(
        (shape[0] if len(shape) == 1 else (
            shape[0] * shape[1] if len(shape) == QK_INPUTS
            else shape[0] * shape[1] * shape[2]
        )) * dtype_bytes(dtype)
    )
    return TensorPortContract(
        port_name=name, dtype=parse_dtype_code(dtype), storage_format="ND",
        logical_shape=shape, physical_shape=shape, payload_bytes=size, physical_bytes=size,
    )


def build_kda_write_output_contract(
    *, source_op_id: str, rows: int, heads: int, dv: int, num_views: int,
) -> tuple[tuple[int, int, int], float, OpPortContract, VectorSemantics, OpExecutionContract]:
    out_shape = (rows, heads, dv)
    ends_shape = (num_views + 1,)
    out_bytes = float(rows * heads * dv * BF16_BYTES)
    row_bytes = max(1, int(heads * dv * BF16_BYTES))
    rows_per_prog = max(1, _OUTPUT_WRITEBACK_TILE_BYTES // row_bytes)
    ports = OpPortContract(
        tensor_inputs=(
            TensorGeometry(PortName("source"), Slot.of(DTypeCode.BF16), Slot.of(out_shape),
                           producer=Slot.of(NodeId(source_op_id))),
            TensorGeometry(PortName("query_ends"), Slot.of(DTypeCode.INT32), Slot.of(ends_shape)),
        ),
        tensor_outputs=(
            TensorGeometry(PortName("output"), Slot.of(DTypeCode.BF16), Slot.of(out_shape)),
        ),
    )
    semantics = VectorSemantics(
        inputs=(
            (PortName("source"), vector_port("source", "bf16", out_shape)),
            (PortName("query_ends"), vector_port("query_ends", "int32", ends_shape)),
        ),
        terms=(VectorTermBinding(
            "output", "indexed_move", "scatter", ("source", "query_ends"),
            out_shape, DTypeCode.BF16,
        ),),
        outputs=((PortName("output"), vector_port("output", "bf16", out_shape)),),
        independent_rows=rows,
    )
    execution = OpExecutionContract(
        lowering=OpLoweringContract(
            native_kind=Slot.of(SymbolName("_write_output")),
            implementation=Slot.of("_write_output"),
            native_implementation=Slot.of(NativeCallDeclaration(
                abi_id=Slot.of("_write_output"), native_kinds=("_write_output",),
                inputs=ports.tensor_inputs, outputs=ports.tensor_outputs,
            )),
        ),
        kernels=Slot.of(KernelExecutionDeclarations(
            triton=Slot.of(TritonLaunchDeclaration(rows_per_program=Slot.of(rows_per_prog))),
        )),
    )
    return out_shape, out_bytes, ports, semantics, execution


def build_kda_spec_scatter_contract(
    *, source_op_id: str, rows: int, heads: int, dv: int,
) -> tuple[tuple[int, int, int], float, float, OpPortContract, VectorSemantics, OpExecutionContract]:
    out_shape = (rows, heads, dv)
    idx_shape = (rows,)
    out_bytes = float(rows * heads * dv * BF16_BYTES)
    idx_bytes = float(rows * _INT32_BYTES)
    scatter_inputs = (
        TensorGeometry(PortName("var"), Slot.of(DTypeCode.BF16), Slot.of(out_shape)),
        TensorGeometry(PortName("indices"), Slot.of(DTypeCode.INT32), Slot.of(idx_shape)),
        TensorGeometry(PortName("updates"), Slot.of(DTypeCode.BF16), Slot.of(out_shape),
                       producer=Slot.of(NodeId(source_op_id))),
    )
    scatter_outputs = (
        TensorGeometry(PortName("var"), Slot.of(DTypeCode.BF16), Slot.of(out_shape)),
    )
    ports = OpPortContract(
        tensor_inputs=scatter_inputs,
        tensor_outputs=scatter_outputs,
    )
    semantics = VectorSemantics(
        inputs=(
            (PortName("var"), vector_port("var", "bf16", out_shape)),
            (PortName("indices"), vector_port("indices", "int32", idx_shape)),
            (PortName("updates"), vector_port("updates", "bf16", out_shape)),
        ),
        terms=(VectorTermBinding(
            "var_scattered", "indexed_move", "scatter", ("updates", "indices"),
            out_shape, DTypeCode.BF16,
        ),),
        outputs=((PortName("var_scattered"), vector_port("var", "bf16", out_shape)),),
        independent_rows=rows,
    )
    scatter_symbol = SymbolName(KDA_SPEC_SCATTER_KERNEL)
    call_decl = NativeCallDeclaration(
        abi_id=Slot.of(KDA_SPEC_SCATTER_ABI),
        caller=Slot.of(KDA_SPEC_SCATTER_CALLER),
        source=Slot.of(KDA_SPEC_SCATTER_SOURCE),
        inputs=scatter_inputs,
        outputs=scatter_outputs,
        native_kinds=(KDA_SPEC_SCATTER_KERNEL,),
    )
    execution = OpExecutionContract(
        lowering=OpLoweringContract(
            native_kind=Slot.of(scatter_symbol),
            native_kinds=(scatter_symbol,),
            native_source=Slot.of(KDA_SPEC_SCATTER_SOURCE),
            native_call=Slot.of(call_decl),
            native_implementation=Slot.of(call_decl),
        ),
    )
    return out_shape, out_bytes + idx_bytes, out_bytes, ports, semantics, execution
