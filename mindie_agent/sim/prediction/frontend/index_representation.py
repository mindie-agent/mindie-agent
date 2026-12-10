# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve index tensor formats and quantized representations."""
from __future__ import annotations

from dataclasses import replace
from math import ceil, prod
from typing import TYPE_CHECKING, Protocol

from mindie_agent.sim.catalog.cache_format import CacheFormat, _lookup_region_decl, cache_format
from mindie_agent.sim.catalog.ops import cache_store_op
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.op_contracts import (
    CacheRepresentation,
    ControlEdgeRecord,
    KvPortGeometry,
    OpPortContract,
    OpQuantContract,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpMemoryContract,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindie_agent.sim.prediction.lowering import BuilderCoordinates
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.operators import OpSpec

    class _IndexStoreBuilder(Protocol):
        prefix: str
        common: BuilderCoordinates

        def add(self, op: OpSpec, /) -> str: ...


    class _IndexBuilder(Protocol):
        @property
        def model(self) -> ModelSpec: ...
        @property
        def plan(self) -> LayerPlan | None: ...
        @property
        def common(self) -> Mapping[str, str]: ...
        @property
        def ops(self) -> list[OpSpec]: ...

        def matrix(
            self, name: str, deps: tuple[str, ...], m: int, n: int, k: int, /, *, category: str,
        ) -> str: ...

        def vector(
            self, name: str, deps: tuple[str, ...], elements: int, operations: int, /, *,
            family: str, shape: Slot[tuple[int, ...]], dtype: str = ...,
            read_bytes_override: Slot[float] = ..., write_bytes_override: Slot[float] = ...,
            returns: tuple[str, ...] = ...,
        ) -> str: ...

FP4_SCALE_VALUES_PER_BLOCK = 4


MXFP4_GROUP_SIZE = 32


INDEX_QUANTIZATION_OPS_PER_VALUE = 4


def _plan_format(quant: QuantSpec | None, width: int) -> CacheFormat:
    """Query/plain fallback: declared plan quant, not KV cache metadata."""
    dtype = str((quant.index_dtype if quant is not None else "") or
                (quant.kv_dtype if quant is not None else "") or "").strip().lower()
    if not dtype:
        raise ModelingError("indexer_plan_dtype_required")
    scale = str((quant.index_scale_dtype if quant is not None else "") or "none").strip().lower()
    if dtype in {"bf16", "fp16", "fp32"} or scale in {"", "none"}:
        return CacheFormat(dtype)
    return CacheFormat(dtype, int(width), scale)


def index_plane_store(
    builder: _IndexStoreBuilder, *, name: str, payload: TensorGeometry,
    cache: CacheRepresentation, kind: op_enums.CacheKind, control: str = "",
) -> str:
    rows, *row_shape = payload.shape.value
    physical_width = prod(row_shape) // cache.packed_elements.value_or(1)
    slot_dtype = DTypeCode("int64")
    slot_bytes = rows * dtype_bytes(slot_dtype.value)
    source = payload.producer.value.value
    dtype = payload.dtype.value
    row_bytes = physical_width * dtype_bytes(dtype.value)
    op = cache_store_op(
        op_id=f"{builder.prefix}.{name}", deps=(source, control) if control else (source,), recipe=name,
        kind=kind, rows=rows, row_bytes=row_bytes, dtype=dtype.value, **builder.common,
        quant_contract=OpQuantContract(slot_dtype=Slot.of(slot_dtype)),
        ports=OpPortContract(
            tensor_inputs=(payload,),
            tensor_outputs=(TensorGeometry(PortName("output"), Slot.of(dtype), Slot.of((rows, physical_width))),),
            input_bindings=Slot.of((PortBindingRecord(NodeId(source), payload.producer_port.value),)),
            kv_ports=(KvPortGeometry(PortName("key"), 1, physical_width, dtype),),
            control_edges=Slot.of((ControlEdgeRecord(NodeId(control)),)) if control else EMPTY_SLOT,
        ),
        execution=OpExecutionContract(
            attention=OpAttentionContract(kv_plane_count=Slot.of(1), valid_store_rows=Slot.of(rows),
                                          kv_layout=Slot.of("ND"), packed_cache=Slot.of(cache)),
            memory=OpMemoryContract(cache_row_bytes=Slot.of(row_bytes), slot_table_bytes=Slot.of(slot_bytes)),
        ),
    )
    return builder.add(replace(op, mte2_bytes=op.mte2_bytes + slot_bytes, hbm_bytes=op.hbm_bytes + slot_bytes))


def index_representation(
    b: _IndexBuilder, name: str, value: str, rows: int, width: int, *,
    quant: QuantSpec | None, model: ModelSpec, rotate_basis: bool,
) -> str:
    if rows == 0:
        return value
    if rotate_basis:
        rotated = b.matrix(
            name + "_hadamard", (value,), rows, width, width, category="norm")
        value = b.vector(
            name + "_basis_scale", (rotated,), rows * width, 1,
            family="elementwise", shape=Slot.of((rows, width)),
        )
        basis = b.ops[-1]
        b.ops[-1] = replace(basis, execution=replace(
            basis.execution,
            attention=replace(basis.execution.attention, basis=Slot.of("hadamard")),
            pointwise=replace(basis.execution.pointwise, normalization=Slot.of("inverse_sqrt_width")),
        ))
    elements = rows * width
    plan: LayerPlan | None = b.plan
    owner_id = int(plan.index_k_owner_layer_id if plan is not None else -1) if plan is not None else -1
    layer_plans = (model.layer_plans if model is not None else ()) or ()
    fmt_plan = layer_plans[owner_id] if (0 <= owner_id < len(layer_plans)) else plan
    phase = b.common.get("phase")
    fmt_owner = Slot.of(fmt_plan) if fmt_plan is not None else EMPTY_SLOT
    if _lookup_region_decl(model, "index_k", plan=fmt_owner, phase=phase or "").present:
        fmt = cache_format(model, "index_k", plan=fmt_owner, phase=phase or "")
    else:
        # Missing explicit source region restores the original plan logical
        # query/key representation; cache_format's kv fallback is not storage.
        fmt = _plan_format(quant, width)
    producer = next((op for op in reversed(b.ops) if op.op_id == value), None)
    output = producer.ports.tensor_outputs[0] if producer is not None and producer.ports.tensor_outputs else None
    input_dtype = (
        output.dtype.text_or("") if output is not None and output.dtype.present
        else producer.quant.output_format.text_or(producer.dtype) if producer is not None
        else model.activation_dtype
    )
    if (fmt.dtype == input_dtype and fmt.packed_elements == 1
            and not fmt.group_size):
        return value
    # Compute may remain FP8/BF16/MXFP4 while the backing cache row is packed
    # in a byte container (e.g. uint8). Keep logical compute dtype distinct from
    # storage_payload_dtype while preserving physical row bytes.
    if fmt.packed_elements > 1:
        compute_dtype = (
            "mxfp4" if fmt.packed_elements == 2 and fmt.group_size == MXFP4_GROUP_SIZE
            else _plan_format(quant, width).dtype
        )
    else:
        compute_dtype = fmt.dtype
    scale_count = ceil(width / fmt.group_size) if fmt.group_size else 0
    native_scale_shape: tuple[()] | tuple[int, int] | tuple[int, int, int] = ()
    if scale_count:
        native_scale_shape = (rows, scale_count)
        if fmt.packed_elements == 2 and scale_count == FP4_SCALE_VALUES_PER_BLOCK:
            # MXFP4 indexer ABI: scales are [.., 2, 2], not [.., 32].
            native_scale_shape = (rows, 2, 2)
    scaled = bool(fmt.group_size) or compute_dtype not in {"bf16", "fp16", "fp32"}
    quantized = b.vector(
        name + ("_quantize" if scaled else "_cast"), (value,), elements,
        INDEX_QUANTIZATION_OPS_PER_VALUE if scaled else 1,
        family="quantize" if scaled else "cast", dtype=compute_dtype, shape=Slot.of((rows, width)),
        read_bytes_override=Slot.of(elements * dtype_bytes(input_dtype)),
        write_bytes_override=Slot.of(rows * fmt.row_bytes(width)),
        returns=("index_scales",) if fmt.group_size else (),
    )
    op = b.ops[-1]
    row_bytes = fmt.row_bytes(width)
    # The index cache stores exponent-only FP8 scales in a byte container.
    scale_format = op_enums.parse_scale_format(
        "fp8_e8m0" if fmt.scale_dtype == "uint8" else fmt.scale_dtype,
    )
    b.ops[-1] = replace(
        op,
        quant=replace(
            op.quant, input_format=Slot.of(op_enums.parse_numeric_format(input_dtype)), output_format=Slot.of(op_enums.parse_numeric_format(compute_dtype)),
            scale_format=Slot.of(scale_format),
            scale_count=Slot.of(scale_count), scale_shape=Slot.of((rows, scale_count) if scale_count else ()),
            native_scale_shape=Slot.of(native_scale_shape), packed_elements=Slot.of(fmt.packed_elements),
        ),
        execution=replace(
            op.execution,
            attention=replace(op.execution.attention, cache_representation=Slot.of(CacheRepresentation(
                region="index_k", dtype=DTypeCode(fmt.dtype),
                scale_dtype=Slot.of(DTypeCode(fmt.scale_dtype)) if fmt.group_size else EMPTY_SLOT,
                group_size=Slot.of(fmt.group_size), packed_elements=Slot.of(fmt.packed_elements),
            ))),
            memory=replace(op.execution.memory, physical_row_bytes=Slot.of(row_bytes)),
        ),
    )
    return quantized
