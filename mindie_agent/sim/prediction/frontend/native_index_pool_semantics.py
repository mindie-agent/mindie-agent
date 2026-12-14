# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Typed VectorSemantics and NativeCallDeclaration builders for native KeyPool ops.

[Role] Construct non-lossy SSA VectorSemantics & SparseIndexerSemantics contracts for KeyPool ops.
[Invariants] Pure data construction; strictly acyclic below ``native_index_pool_builders``.
[Timeouts & Locks] Pure computation.
[Side-Effect Policy] No I/O.
"""
from __future__ import annotations

import math

from mindie_agent.sim.ir.bindings import DTypeCode, parse_dtype_code
from mindie_agent.sim.ir.domain_types import NodeId, PortName
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_semantics import (
    ReductionOrderKind,
    ReductionTreeSpec,
    RoundingMode,
    SaturationMode,
    SparseIndexerSemantics,
    VectorSemantics,
    VectorTermBinding,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec

PACK_INDICES_SYMBOL = "_pack_indices_kernel"
PREPARE_NONEMPTY_SYMBOL = "_prepare_nonempty_keypool_inputs_kernel"
KEY_POOL_SYMBOL = "KeyPool"
POOL_KEY_INDEXER_SYMBOL = "PoolKeyIndexer"


def vector_port(name: str, dtype: str | DTypeCode, shape: tuple[int, ...]) -> TensorPortContract:
    size = math.ceil(math.prod(shape) * dtype_bytes(dtype))
    return TensorPortContract(
        port_name=name, dtype=parse_dtype_code(dtype), storage_format="ND",
        logical_shape=shape, physical_shape=shape, payload_bytes=size, physical_bytes=size,
    )


def indexer_semantics(
    *, plan: LayerPlan, quant: QuantSpec, heads: int, width: int, topk: int,
) -> SparseIndexerSemantics:
    return SparseIndexerSemantics(
        indexer_kind="quant_lightning_int8" if quant.index_dtype == "int8" else "lightning_fp16",
        index_heads=heads,
        index_dim=width,
        selected_topk=topk,
        sparse_block_size=plan.index_kpool,
        index_owner_layer_id=plan.index_k_owner_layer_id,
        score_reduction=ReductionTreeSpec(
            (-1,), ReductionOrderKind.FIXED_TILE_TREE, width,
            DTypeCode.FP32, RoundingMode.RNE, SaturationMode.IEEE_OVERFLOW,
        ),
    )


def build_nonempty_inputs_contract(
    *, query: str, prep_shape: tuple[int, int, int], req_shape: tuple[int], source: DeclarationSource,
) -> tuple[tuple[TensorGeometry, ...], tuple[TensorGeometry, ...], VectorSemantics, NativeCallDeclaration]:
    prep_inputs = (
        TensorGeometry(PortName("query"), Slot.of(DTypeCode.BF16), Slot.of(prep_shape),
                       producer=Slot.of(NodeId(query))),
        TensorGeometry(PortName("raw_lengths"), Slot.of(DTypeCode.INT32), Slot.of(req_shape)),
        TensorGeometry(PortName("raw_positions"), Slot.of(DTypeCode.INT32), Slot.of(req_shape)),
    )
    prep_outputs = (
        TensorGeometry(PortName("output"), Slot.of(DTypeCode.BF16), Slot.of(prep_shape)),
        TensorGeometry(PortName("nonempty_indices"), Slot.of(DTypeCode.INT32), Slot.of(req_shape)),
    )
    semantics = VectorSemantics(
        inputs=(
            (PortName("query"), vector_port("query", "bf16", prep_shape)),
            (PortName("raw_lengths"), vector_port("raw_lengths", "int32", req_shape)),
            (PortName("raw_positions"), vector_port("raw_positions", "int32", req_shape)),
        ),
        terms=(
            VectorTermBinding(
                "output", "indexed_move", "copy", ("query",), prep_shape, DTypeCode.BF16,
            ),
            VectorTermBinding(
                "has_tokens", "compare", "gt", ("raw_lengths", 0), req_shape,
                DTypeCode.INT32, result_dtype=Slot.of(DTypeCode.BOOL),
            ),
            VectorTermBinding(
                "nonempty_indices", "select", "where", ("has_tokens", "raw_positions", 0),
                req_shape, DTypeCode.INT32,
            ),
        ),
        outputs=(
            (PortName("output"), vector_port("output", "bf16", prep_shape)),
            (PortName("nonempty_indices"), vector_port("nonempty_indices", "int32", req_shape)),
        ),
        independent_rows=0,
    )
    call = NativeCallDeclaration(
        abi_id=Slot.of(PREPARE_NONEMPTY_SYMBOL),
        caller=Slot.of(PREPARE_NONEMPTY_SYMBOL),
        source=Slot.of(source),
        inputs=(prep_inputs[1], prep_inputs[2]),
        outputs=(prep_outputs[1],),
        native_kinds=(PREPARE_NONEMPTY_SYMBOL,),
    )
    return prep_inputs, prep_outputs, semantics, call


def build_pack_indices_contract(
    *, indices: str, native_rows: int, index_columns: int, local_tokens: int, output_width: int,
    source: DeclarationSource,
) -> tuple[tuple[TensorGeometry, ...], tuple[TensorGeometry, ...], VectorSemantics, NativeCallDeclaration]:
    pack_in_shape = (native_rows, index_columns)
    pack_seq_shape = (local_tokens,)
    pack_out_shape = (local_tokens, output_width)
    pack_inputs = (
        TensorGeometry(PortName("pool_indices"), Slot.of(DTypeCode.INT32), Slot.of(pack_in_shape),
                       producer=Slot.of(NodeId(indices))),
        TensorGeometry(PortName("seq_lens"), Slot.of(DTypeCode.INT32), Slot.of(pack_seq_shape)),
    )
    pack_outputs = (
        TensorGeometry(PortName("token_indices"), Slot.of(DTypeCode.INT32), Slot.of(pack_out_shape)),
    )
    semantics = VectorSemantics(
        inputs=(
            (PortName("pool_indices"), vector_port("pool_indices", "int32", pack_in_shape)),
            (PortName("seq_lens"), vector_port("seq_lens", "int32", pack_seq_shape)),
        ),
        terms=(
            VectorTermBinding(
                "gathered_slots", "indexed_move", "gather", ("pool_indices", "seq_lens"),
                pack_out_shape, DTypeCode.INT32,
            ),
            VectorTermBinding(
                "seq_lens_view", "broadcast", "expand", ("seq_lens",),
                pack_out_shape, DTypeCode.INT32,
            ),
            VectorTermBinding(
                "token_indices", "binary", "min", ("gathered_slots", "seq_lens_view"),
                pack_out_shape, DTypeCode.INT32,
            ),
        ),
        outputs=((PortName("token_indices"), vector_port("token_indices", "int32", pack_out_shape)),),
        independent_rows=0,
    )
    call = NativeCallDeclaration(
        abi_id=Slot.of(PACK_INDICES_SYMBOL),
        caller=Slot.of(PACK_INDICES_SYMBOL),
        source=Slot.of(source),
        inputs=pack_inputs,
        outputs=pack_outputs,
        native_kinds=(PACK_INDICES_SYMBOL,),
    )
    return pack_inputs, pack_outputs, semantics, call
