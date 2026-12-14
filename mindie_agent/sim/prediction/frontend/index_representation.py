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
from typing import TYPE_CHECKING

from mindie_agent.sim.catalog.cache_format import CacheFormat, _lookup_region_decl, cache_format
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import OpFamilyId
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    CacheRepresentation,
    ControlEdgeRecord,
    KvPortGeometry,
    OpPortContract,
    OpQuantContract,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    MemoryAccessDeclaration,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
    OpPointwiseContract,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.mla_compression_builders import (
    resolve_quant_matmul_contracts_logical,
)
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format

if TYPE_CHECKING:
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec

FP4_SCALE_VALUES_PER_BLOCK = 4


MXFP4_GROUP_SIZE = 32


def _logical_role(phase: str) -> LogicalRole:
    match phase:
        case "draft_prefill":
            return "draft"
        case "denoise_step":
            return "denoise"
        case (
            "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode"
            | "vision_encode" | "draft" | "verify"
        ):
            return phase
        case _:
            raise ModelingError(f"unsupported_ssa_logical_role:{phase}")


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


def index_plane_store_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: str,
    name: str, payload: TensorGeometry, cache: CacheRepresentation,
    kind: op_enums.CacheKind, control: str = "",
) -> tuple[LogicalOpNode, ...]:
    """Emit one pure SSA index-plane ``cache_store`` ``LogicalOpNode``."""
    rows, *row_shape = payload.shape.value
    physical_width = prod(row_shape) // cache.packed_elements.value_or(1)
    slot_dtype = DTypeCode.INT64
    slot_bytes = rows * dtype_bytes(slot_dtype.value)
    source = payload.producer.value.value
    dtype = payload.dtype.value
    row_bytes = physical_width * dtype_bytes(dtype.value)
    deps = (source, control) if control else (source,)
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests,
    )
    x_val = ssa.input(
        "x", (max(1, rows), max(1, int(row_bytes))), dtype,
        producer=NodeId(source), port=payload.producer_port.value,
    )
    ssa.cache_store(
        x_val, kind="cache_store", cache_kind=Slot.of(kind), kv_plane_count=Slot.of(1),
        kv_layout="ND", row_bytes=Slot.of(int(row_bytes)), name=name,
    )
    (emitted,) = ssa.emit_logical_nodes()
    return (replace(
        emitted,
        data_deps=deps,
        control_deps=(control,) if control else (),
        quant=OpQuantContract(slot_dtype=Slot.of(slot_dtype)),
        ports=OpPortContract(
            tensor_inputs=(payload,),
            tensor_outputs=(TensorGeometry(PortName("output"), Slot.of(dtype), Slot.of((rows, physical_width))),),
            input_bindings=Slot.of((PortBindingRecord(NodeId(source), payload.producer_port.value),)),
            kv_ports=(KvPortGeometry(PortName("key"), 1, physical_width, dtype),),
            control_edges=Slot.of((ControlEdgeRecord(NodeId(control)),)) if control else EMPTY_SLOT,
        ),
        execution=OpExecutionContract(
            attention=OpAttentionContract(
                cache_kind=Slot.of(kind), cache_visible=Slot.of(True),
                kv_plane_count=Slot.of(1), valid_store_rows=Slot.of(rows),
                kv_layout=Slot.of("ND"), packed_cache=Slot.of(cache),
            ),
            memory=OpMemoryContract(
                cache_row_bytes=Slot.of(row_bytes), slot_table_bytes=Slot.of(slot_bytes),
                memory_accesses=(MemoryAccessDeclaration(kind, "write", rows * row_bytes, residency=Slot.of("cache")),),
            ),
        ),
    ),)


def index_representation_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: str,
    name: str, value: str, rows: int, width: int,
    quant: QuantSpec | None, model: ModelSpec, plan: LayerPlan | None,
    rotate_basis: bool, producer_node: LogicalOpNode | None = None,
    matmul_quant: QuantSpec | None = None,
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Emit pure SSA Hadamard rotation + quantization/cast ``LogicalOpNode``s."""
    if rows == 0:
        return (), value
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests,
    )
    patches: dict[str, tuple[OpPortContract, OpQuantContract, OpExecutionContract]] = {}
    act_dt = parse_dtype_code(canonical_format(model.activation_dtype))
    act_fmt = op_enums.parse_numeric_format(model.activation_dtype)
    current_id = value
    current_node = producer_node
    if rotate_basis:
        eff_quant = matmul_quant if matmul_quant is not None else quant
        if eff_quant is None:
            raise ModelingError("indexer_hadamard_quant_required")
        mm_act, mm_w, mm_out, mm_comp, mm_quant, mm_exec = resolve_quant_matmul_contracts_logical(
            eff_quant, "norm", rows, width, width,
        )
        src_val = ssa.input("x", (rows, width), mm_act, producer=NodeId(current_id))
        rot_val = ssa.matmul(
            src_val, weight_shape=(width, width), transpose_b=True,
            output_dtype=Slot.of(mm_out), weight_dtype=Slot.of(mm_w),
            compute_dtype=Slot.of(mm_comp), name=name + "_hadamard",
        )
        patches[rot_val.producer] = (EMPTY_OP_PORT_CONTRACT, mm_quant, mm_exec)
        scale_in = ssa.input("x", (rows, width), act_dt, producer=NodeId(rot_val.producer))
        (basis_val,) = ssa.native_vector(
            ((PortName("x"), scale_in),), family=OpFamilyId("elementwise"),
            output_dtype=Slot.of(act_dt), name=name + "_basis_scale",
        )
        patches[basis_val.producer] = (
            EMPTY_OP_PORT_CONTRACT,
            OpQuantContract(input_format=Slot.of(act_fmt), output_format=Slot.of(act_fmt)),
            OpExecutionContract(
                lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("elementwise"))),
                attention=OpAttentionContract(basis=Slot.of("hadamard")),
                pointwise=OpPointwiseContract(normalization=Slot.of("inverse_sqrt_width")),
            ),
        )
        current_id = basis_val.producer
        current_node = None
    owner_id = int(plan.index_k_owner_layer_id if plan is not None else -1) if plan is not None else -1
    layer_plans = (model.layer_plans if model is not None else ()) or ()
    fmt_plan = layer_plans[owner_id] if (0 <= owner_id < len(layer_plans)) else plan
    fmt_owner = Slot.of(fmt_plan) if fmt_plan is not None else EMPTY_SLOT
    if _lookup_region_decl(model, "index_k", plan=fmt_owner, phase=phase or "").present:
        fmt = cache_format(model, "index_k", plan=fmt_owner, phase=phase or "")
    else:
        # Missing explicit source region restores the original plan logical
        # query/key representation; cache_format's kv fallback is not storage.
        fmt = _plan_format(quant, width)
    if rotate_basis:
        input_dtype = model.activation_dtype
    else:
        output = current_node.ports.tensor_outputs[0] if current_node is not None and current_node.ports.tensor_outputs else None
        input_dtype = (
            output.dtype.text_or("") if output is not None and output.dtype.present
            else current_node.quant.output_format.text_or(
                current_node.logical_outputs[0].dtype.value if current_node.logical_outputs else model.activation_dtype
            ) if current_node is not None
            else model.activation_dtype
        )
    if fmt.dtype == input_dtype and fmt.packed_elements == 1 and not fmt.group_size:
        emitted = tuple(
            replace(n, ports=patches[n.op_id][0], quant=patches[n.op_id][1], execution=patches[n.op_id][2])
            if n.op_id in patches else n
            for n in ssa.emit_logical_nodes()
        )
        return emitted, current_id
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
    fam = "quantize" if scaled else "cast"
    in_dt = parse_dtype_code(canonical_format(input_dtype))
    comp_dt = parse_dtype_code(canonical_format(compute_dtype))
    scale_fmt_str = "fp8_e8m0" if fmt.scale_dtype == "uint8" else fmt.scale_dtype
    scale_format = op_enums.parse_scale_format(scale_fmt_str)
    extra_outs = (
        (TensorGeometry(
            PortName("index_scales"),
            Slot.of(parse_dtype_code(canonical_format(scale_fmt_str))),
            Slot.of(native_scale_shape or (rows, scale_count)),
        ),)
        if fmt.group_size else ()
    )
    q_in = ssa.input("x", (rows, width), in_dt, producer=NodeId(current_id))
    q_vals = ssa.native_vector(
        ((PortName("x"), q_in),), family=OpFamilyId(fam), output_dtype=Slot.of(comp_dt),
        native_call=Slot.of(NativeCallDeclaration(outputs=(
            TensorGeometry(PortName("payload" if scaled else "output"), Slot.of(comp_dt), Slot.of((rows, width))),
        ))),
        extra_outputs=extra_outs,
        name=name + ("_quantize" if scaled else "_cast"),
    )
    row_bytes = fmt.row_bytes(width)
    patches[q_vals[0].producer] = (
        EMPTY_OP_PORT_CONTRACT,
        OpQuantContract(
            input_format=Slot.of(op_enums.parse_numeric_format(input_dtype)),
            output_format=Slot.of(op_enums.parse_numeric_format(compute_dtype)),
            scale_format=Slot.of(scale_format),
            scale_count=Slot.of(scale_count),
            scale_shape=Slot.of((rows, scale_count) if scale_count else ()),
            native_scale_shape=Slot.of(native_scale_shape),
            packed_elements=Slot.of(fmt.packed_elements),
        ),
        OpExecutionContract(
            lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId(fam))),
            attention=OpAttentionContract(cache_representation=Slot.of(CacheRepresentation(
                region="index_k", dtype=DTypeCode(fmt.dtype),
                scale_dtype=Slot.of(DTypeCode(fmt.scale_dtype)) if fmt.group_size else EMPTY_SLOT,
                group_size=Slot.of(fmt.group_size), packed_elements=Slot.of(fmt.packed_elements),
            ))),
            memory=OpMemoryContract(physical_row_bytes=Slot.of(row_bytes)),
        ),
    )
    emitted = tuple(
        replace(n, ports=patches[n.op_id][0], quant=patches[n.op_id][1], execution=patches[n.op_id][2])
        if n.op_id in patches else n
        for n in ssa.emit_logical_nodes()
    )
    return emitted, q_vals[0].producer
