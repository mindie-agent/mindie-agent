# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Declare the V4.1 partial rotary call."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

from mindie_agent.contracts.abi_signatures import AbiSignatureTemplate, lookup_abi_signature
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import NodeId, OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_specs import partial_rotary_work
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole
from mindie_agent.sim.ir.op_contracts import EMPTY_OP_PORT_CONTRACT, OpPortContract
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeCallDeclaration,
    NativeSelection,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_semantics import RotaryPositionalSemantics
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.mla_attention_contracts import ROPE_OPS
from mindie_agent.sim.prediction.frontend.mla_head_builders import build_resource_work
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder, SsaBridgePhase
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.tensors import TensorLayout

IMPLEMENTATION = "v41_partial_rotary"


NATIVE_KIND = "InplacePartialRotaryMul"


ABI_IMPLEMENTATION = "inplace_partial_rotary_mul"


def _required_abi(name: str) -> AbiSignatureTemplate:
    signature = lookup_abi_signature(name=name)
    if signature is None:
        raise ModelingError(f"rotary_abi_signature_missing:{name}")
    return signature


ACLNN_SYMBOL = _required_abi(NATIVE_KIND).abi_id


_UPSTREAM_REVISION = "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb"


SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision=_UPSTREAM_REVISION,
        relative_path="csrc/attention/inplace_partial_rotary_mul/op_host/rope_regbase_tiling_a_and_b.cpp",
        source_sha256="c460ce395d075ef4a95a7d16ed855b601cdd77c1bbeefde5d9a135e3b749191a",
    ),
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision=_UPSTREAM_REVISION,
        relative_path="csrc/attention/inplace_partial_rotary_mul/op_kernel/rotary_position_embedding_reg_a_and_b_mixed.h",
        source_sha256="4af72e46cfdfc1be5cf4a55f4e8d10a8725ef3e38966b67b9fb9d27e9fa883ef",
    ),
)


_COS_SIN_TENSORS = 2
_FORWARD_CALLER_LINE = 283
_INVERSE_CALLER_LINE = 596


_CALLER_SOURCE = DeclarationSource(
    name=IMPLEMENTATION,
    repository=SOURCES[0].repository,
    path="attention/dsa_v41.py",
    sha256="56d3ce83098babf585289d3e078d1efff0442547f61fb0955a11f0b42bfc6ba3",
)


def _logical_role(phase: SsaBridgePhase) -> LogicalRole:
    if phase == "draft_prefill":
        return "draft"
    if phase == "denoise_step":
        return "denoise"
    return phase


def text_rotary_logical(node: LogicalOpNode, rotary_width: int, *, fused: bool) -> LogicalOpNode:
    """Bind ordinary text rotary to the standalone Triton caller on a pure SSA ``LogicalOpNode``."""
    updated = replace(
        node,
        semantics=Slot.of(RotaryPositionalSemantics("neox_1d", rotary_width, (), "cached_cos_sin_index")),
    )
    if fused:
        return updated
    is_dual = (
        updated.execution.lowering.mode == Slot.of("unchanged_view")
        or updated.execution.attention.head_dim.present
    )
    native_kind = "_triton_rope" if is_dual else "_triton_rope_siso"
    return replace(
        updated,
        execution=replace(
            updated.execution,
            lowering=replace(
                updated.execution.lowering,
                kernel=Slot.of(SymbolName("_triton_rope")),
                native_kind=Slot.of(SymbolName(native_kind)),
            ),
        ),
    )


def _owner_partition(tokens: int, heads: int, domain: int) -> dict[str, int]:
    """Single owner-partition helper shared by declaration and execution."""
    eff_domain = max(1, int(domain))
    if tokens > 1:
        block = max(1, -(-tokens // eff_domain))
        blocks = -(-tokens // block)
        head_owners = max(1, eff_domain // blocks) if tokens <= eff_domain // 2 else 1
        head_block = -(-heads // head_owners)
        head_blocks = -(-heads // head_block)
    else:
        block = head_block = max(1, -(-(tokens * heads) // eff_domain))
        blocks = 1
        head_blocks = max(1, -(-(tokens * heads) // block))
    return {
        "block_factor": block, "block_num_bs": blocks, "block_factor_n": head_block,
        "block_num_n": head_blocks, "owners": blocks * head_blocks, "coeff_groups": head_blocks,
    }


def validate(plan: LayerPlan, *, fused_prolog: bool) -> None:
    if (plan.mla_variant != "latent_mqa" or plan.cache_kind != "window_compressed"
            or not plan.qk_rope_head_dim or fused_prolog):
        raise ModelingError("partial_rotary_caller_requires_unfused_shared_kv_mqa")


def emit_unfused_mla_rotary_logical(
    *,
    prefix: str,
    stage: int,
    layer: int,
    requests: tuple[str, ...],
    phase: SsaBridgePhase,
    act_dtype: str,
    kv: str,
    q_ready: str,
    q: int,
    cache_q: int,
    post_q_heads: int,
    rotary_width: int,
    split_qk: bool,
    rope_ops: float = float(ROPE_OPS),
) -> tuple[LogicalOpNode, ...]:
    """Emit unfused MLA rotary SSA ``LogicalOpNode``s, splitting Q/K for C8KV interleaved RoPE."""
    dt = DTypeCode(act_dtype)
    elem_bytes = dtype_bytes(act_dtype)
    num_fmt = Slot.of(op_enums.parse_numeric_format(act_dtype))
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase),
        stage=stage, requests=requests,
    )
    if split_qk:
        specs = (("q_rotary", q_ready, q, post_q_heads), ("rotary", kv, cache_q, 1))
        for op_name, dep, rows, heads in specs:
            shape_4d = (rows, heads, 1, rotary_width)
            src = ssa.input(f"{op_name}_src", shape_4d, dt, producer=NodeId(dep))
            view = ssa.materialize_view(src, name=f"{op_name}_pe")
            ssa.native_vector(
                ((PortName("input"), view),),
                family=OpFamilyId("elementwise"),
                output_dtype=Slot.of(dt),
                output_layout=Slot.of(TensorLayout.contiguous(shape_4d)),
                name=op_name,
            )
        emitted = ssa.emit_logical_nodes(stage=stage, requests=requests, phase=phase)
        nodes: list[LogicalOpNode] = []
        zero_rw = Slot.of(build_resource_work())
        for idx, (_op_name, dep, rows, heads) in enumerate(specs):
            shape_4d = (rows, heads, 1, rotary_width)
            layout = TensorLayout.contiguous(shape_4d)
            view_node, rot_node = emitted[idx * 2], emitted[idx * 2 + 1]
            v_geom = TensorGeometry(
                PortName("output"), dtype=Slot.of(dt), shape=Slot.of(shape_4d),
                producer=Slot.of(NodeId(dep)), producer_port=Slot.of(PortName("output")),
                layout=Slot.of(TensorLayoutDeclaration(
                    shape=Slot.of(shape_4d), strides=layout.strides, offset=layout.offset,
                    storage_shape=Slot.of(layout.storage_shape),
                )),
            )
            nodes.append(replace(
                view_node,
                ports=OpPortContract(
                    tensor_outputs=(v_geom,), alias_of=Slot.of(NodeId(dep)),
                    materialized=Slot.of(False), materialization=Slot.of("view"),
                ),
                execution=replace(
                    view_node.execution,
                    lowering=replace(view_node.execution.lowering, resource_work=zero_rw),
                ),
            ))
            t_in = TensorGeometry(PortName("input"), dtype=Slot.of(dt), shape=Slot.of(shape_4d))
            cs = tuple(
                TensorGeometry(PortName(p), dtype=Slot.of(dt), shape=Slot.of((rows, 1, 1, rotary_width)))
                for p in ("cos", "sin")
            )
            rot_elems = max(0, rows * heads * rotary_width)
            rw_bytes = float(rot_elems) * elem_bytes
            rot_rw = build_resource_work(
                aiv_ops=float(rot_elems) * float(rope_ops),
                mte2_aiv_bytes=rw_bytes,
                write_bytes=rw_bytes,
                hbm_read_bytes=rw_bytes,
                hbm_write_bytes=rw_bytes,
            )
            nodes.append(replace(
                rot_node,
                ports=replace(
                    EMPTY_OP_PORT_CONTRACT,
                    tensor_inputs=(t_in, *cs),
                    native_tensor_view=Slot.of(t_in),
                ),
                quant=replace(rot_node.quant, input_format=num_fmt, output_format=num_fmt),
                execution=replace(
                    rot_node.execution,
                    attention=replace(
                        rot_node.execution.attention,
                        prefill_rotary_shape=Slot.of((rows, heads, rotary_width)),
                        rotary_dim=Slot.of(rotary_width),
                    ),
                    lowering=replace(
                        rot_node.execution.lowering,
                        semantic_family=Slot.of(OpFamilyId("elementwise")),
                        resource_work=Slot.of(rot_rw),
                    ),
                ),
            ))
        return tuple(nodes)
    rotary_rows = q * post_q_heads + cache_q
    rotary_shape = (q, post_q_heads + 1, rotary_width) if q == cache_q else (rotary_rows, 1, rotary_width)
    elems = max(0, rotary_rows * rotary_width)
    rw_bytes = float(elems) * elem_bytes
    joint_rw = build_resource_work(
        aiv_ops=float(elems) * float(rope_ops),
        mte2_aiv_bytes=rw_bytes,
        write_bytes=rw_bytes,
        hbm_read_bytes=rw_bytes,
        hbm_write_bytes=rw_bytes,
    )
    ssa.native_vector(
        ((PortName("x"), ssa.input("x", (elems,), dt)),),
        family=OpFamilyId("elementwise"),
        output_dtype=Slot.of(dt),
        output_layout=Slot.of(TensorLayout.contiguous((elems,))),
        extra_deps=(NodeId(kv), NodeId(q_ready)),
        name="rotary",
    )
    (node,) = ssa.emit_logical_nodes(stage=stage, requests=requests, phase=phase)
    return (replace(
        node,
        ports=EMPTY_OP_PORT_CONTRACT,
        quant=replace(node.quant, input_format=num_fmt, output_format=num_fmt),
        execution=replace(
            node.execution,
            attention=replace(
                node.execution.attention,
                prefill_rotary_shape=Slot.of(rotary_shape),
                rotary_dim=Slot.of(rotary_width),
            ),
            lowering=replace(
                node.execution.lowering,
                semantic_family=Slot.of(OpFamilyId("elementwise")),
                resource_work=Slot.of(joint_rw),
            ),
        ),
    ),)


def declare_logical(
    *,
    prefix: str,
    stage: int,
    layer: int,
    requests: tuple[str, ...],
    phase: SsaBridgePhase,
    dtype: str,
    name: str,
    deps: Iterable[str],
    tokens: int,
    heads: int,
    head_dim: int,
    rotary_width: int,
    inverse: bool = False,
    vector_cores: int | None = None,
) -> LogicalOpNode:
    """Emit one BF16/FP32-coefficient in-place partial interleaved rotation as a pure SSA ``LogicalOpNode``."""
    if (dtype != "bf16" or tokens < 0 or heads < 1 or head_dim < 1
            or rotary_width < 2 or rotary_width > head_dim or rotary_width % 2):
        raise ModelingError("partial_rotary_requires_bf16_even_slice_inside_head")
    view = TensorGeometry(
        PortName("input"), dtype=Slot.of(DTypeCode.BF16), shape=Slot.of((tokens, 1, heads, head_dim)),
        layout=Slot.of(TensorLayoutDeclaration(format="ND")),
    )
    coefficient_shape = Slot.of((tokens, 1, 1, rotary_width))
    coefficients = tuple(
        TensorGeometry(PortName(port), dtype=Slot.of(DTypeCode.FP32), shape=coefficient_shape)
        for port in ("cos", "sin")
    )
    caller = replace(_CALLER_SOURCE, line=Slot.of(_INVERSE_CALLER_LINE if inverse else _FORWARD_CALLER_LINE))
    selection = NativeSelection(
        implementation=IMPLEMENTATION, selector_label="one_inplace_partial_rotation", submitted_kernels=Slot.of(1),
    )
    native_call = NativeCallDeclaration(
        abi_id=Slot.of(ACLNN_SYMBOL),
        implementation=Slot.of(IMPLEMENTATION),
        selection=Slot.of(selection),
        source=Slot.of(caller),
        inputs=(view, *coefficients),
        native_kinds=(NATIVE_KIND,),
    )
    dep_ids = tuple(NodeId(dep) for dep in deps)
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase),
        stage=stage, requests=requests,
    )
    x_val = ssa.input("x", (tokens, heads, head_dim), DTypeCode.BF16)
    ssa.native_vector(
        ((PortName("x"), x_val),),
        family=OpFamilyId("rotary"),
        output_dtype=Slot.of(DTypeCode.BF16),
        output_layout=Slot.of(TensorLayout.contiguous((tokens, heads, head_dim))),
        native_call=Slot.of(native_call),
        semantics=Slot.of(RotaryPositionalSemantics("interleaved_1d", rotary_width, (), "cached_cos_sin_index")),
        extra_deps=dep_ids,
        name=name,
    )
    (node,) = ssa.emit_logical_nodes(stage=stage, requests=requests, phase=phase)
    elements = tokens * heads * rotary_width
    tensor_bytes = float(elements * dtype_bytes(dtype))
    groups = (
        _owner_partition(tokens, heads, vector_cores)["coeff_groups"]
        if vector_cores is not None
        else 1
    )
    coefficient_bytes = float(_COS_SIN_TENSORS * tokens * groups * rotary_width * dtype_bytes("fp32"))
    coefficient_once = float(_COS_SIN_TENSORS * tokens * rotary_width * dtype_bytes("fp32"))
    rot_rw = build_resource_work(
        aiv_ops=float(partial_rotary_work(tokens, heads, rotary_width)),
        mte2_aiv_bytes=tensor_bytes + coefficient_bytes,
        write_bytes=tensor_bytes,
        hbm_read_bytes=tensor_bytes + coefficient_once,
        hbm_write_bytes=tensor_bytes,
    )
    return replace(
        node,
        ports=replace(EMPTY_OP_PORT_CONTRACT, native_tensor_view=Slot.of(view)),
        execution=replace(
            node.execution,
            attention=replace(node.execution.attention, rotary_dim=Slot.of(rotary_width), inverse=Slot.of(inverse)),
            fusion=replace(node.execution.fusion, fusion_role=Slot.of(op_enums.parse_fusion_role(ABI_IMPLEMENTATION))),
            lowering=replace(
                node.execution.lowering,
                aclnn_symbol=Slot.of(SymbolName(ACLNN_SYMBOL)),
                native_implementation=Slot.of(native_call),
                native_source=Slot.of(caller),
                resource_work=Slot.of(rot_rw),
            ),
        ),
        source_boundary="kernel",
    )
