# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Declare the mixed KDA input projections and their prepared weights."""

from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, TypedDict

from mindie_agent.sim.catalog.quant import projection_quant
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import OpFamilyId
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    ControlEdgeRecord,
    OpQuantContract,
)
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.projections import _representation, input_projections_logical
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.model_types import PreparedKernelHint, PreparedKernelLayerEntry

from .recurrent_linear_geometry import _placement_from_builder, pipe_work, with_pipe_work

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mindie_agent.sim.prediction.lowering import Builder
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.tensors import TensorLayoutFields, TensorValue


    class _ProjectionViews(TypedDict):
        decay: TensorLayoutFields
        output_gate: TensorLayoutFields


    class _ProjectionResult(TypedDict):
        sources: list[str]
        output_gate: str
        decay: str
        beta: str
        raw_beta: str
        join: str
        beta_preprocessed: bool
        views: _ProjectionViews


    class _ProjectionTensors(Protocol):
        def result(self, producer: str, shape: tuple[int, ...], /) -> TensorValue: ...

        def contiguous(
            self, value: TensorValue, name: str, /, *, reason: str, materialize_as_strided: bool = False,
        ) -> TensorValue: ...

        def materialize(
            self, value: TensorValue, name: str, /, *, reason: str, dtype: str,
        ) -> TensorValue: ...

        def reshape(
            self, value: TensorValue, shape: tuple[int, ...], /, *, name: str,
        ) -> TensorValue: ...

        def require(
            self, value: TensorValue, consumer: str, argument: str, /, *, name: str,
        ) -> TensorValue: ...


_CALLER_ASCEND_CALLER_REPOSITORY = SourceRef('vllm-ascend', '', '', '')
_CALLER_OPS_KIMI_KDA_PY = SourceRef('', '', 'vllm_ascend/ops/kimi_kda.py', '')
BETA_SIGMOID_OPS_PER_HEAD = 4
IMPLEMENTATION = 'ascend_kda_mixed_projection'
SOURCE = MappingProxyType({
    'repository': _CALLER_ASCEND_CALLER_REPOSITORY.repository,
    'revision': '8c30e4f491f73cba737a1dacc522894e437cdf3d',
    'path': _CALLER_OPS_KIMI_KDA_PY.relative_path,
    'sha256': 'b36208b3a9a6fffb05c9437fdecaf62bb2af0e0a5be9edf0bab4f1bd5ab10617',
    'symbols': ('_KDAFusedBFGLinear._maybe_fuse_f_proj',
                'AscendKimiK3DeltaAttention._run_overlapped_qkv_bfg',
                'AscendKimiK3DeltaAttention._postprocess_bfg'),
    'scope': 'source-compatible grouping and caller order; captured binary identity unverified',
})


def _resolve_kda_f_quant(quant: QuantSpec) -> QuantSpec:
    """Derive ``kda.f`` representation from declared ``(kda.f_a, kda.f_b)`` factors.

    When a mixed checkpoint declares ``kda.f_a`` and ``kda.f_b`` as BF16 without
    a raw ``kda.f`` tensor, the load-time composition ``F = F_b @ F_a`` is BF16
    and must not be shadowed by a quantized generic ``kda`` default.
    """
    overrides = dict(quant.category_overrides)
    if "kda.f" in overrides or "kda.f" in quant.exclusions:
        return quant
    fa_fmt = quant.for_category("kda.f_a").format_for("kda.f_a")
    fb_fmt = quant.for_category("kda.f_b").format_for("kda.f_b")
    if fa_fmt == "bf16" and fb_fmt == "bf16":
        exclusions = tuple({category: None for category in (*quant.exclusions, "kda.f")})
        if "kda.f_a" in overrides:
            new_overrides = (*quant.category_overrides, ("kda.f", overrides["kda.f_a"]))
            return replace(quant, exclusions=exclusions, category_overrides=new_overrides)
        return replace(quant, exclusions=exclusions)
    return quant


def _validate(plan: LayerPlan, model: ModelSpec, tp: int) -> dict[str, str | int | tuple[tuple[str, ...], ...]]:
    heads = plan.linear_value_heads or plan.linear_heads
    keys = plan.linear_key_heads or plan.linear_heads
    dk = plan.linear_key_head_dim or plan.linear_head_dim
    if (heads != keys or heads % tp or plan.gate_rank
            or dk != plan.linear_head_dim or model.activation_dtype != 'bf16'):
        raise ModelingError('kda_mixed_projection_requires_integral_equal_heads_and_full_rank_bf16_gate')
    quant = _resolve_kda_f_quant(projection_quant(model.quant.value, plan))
    if len({_representation(quant, 'kda.' + role) for role in ('q', 'k', 'v')}) != 1:
        raise ModelingError('kda_qkv_group_requires_one_operand_representation')
    if any(quant.for_category('kda.' + role).format_for('kda.' + role) != 'bf16'
           for role in ('b', 'f_a', 'f_b', 'f', 'g')):
        raise ModelingError('kda_bfg_group_and_retained_decay_factors_require_bf16_weights')
    if len({_representation(quant, 'kda.' + role) for role in ('b', 'f', 'g')}) != 1:
        raise ModelingError('kda_bfg_group_requires_one_operand_representation')
    return {'dtype': 'bf16', 'decay_rows': heads * dk,
            'resident_policy': 'retain_original_f_a_f_b_and_add_composed_f',
            'offline_composition': 'F_b.float() @ F_a.float(), stored as BF16',
            'groups': (('q', 'k', 'v'), ('b', 'f', 'g'))}


def prepare_model(model: ModelSpec, runtime: Software) -> ModelSpec:
    layer_entries: list[PreparedKernelLayerEntry] = []
    for plan in model.layer_plans:
        if plan.attention != 'kda':
            continue
        _validate(plan, model, runtime.parallel.tp)
        heads = plan.linear_value_heads or plan.linear_heads
        dk = plan.linear_key_head_dim or plan.linear_head_dim
        layer_entries.append(PreparedKernelLayerEntry(
            layer_index=plan.index,
            dtype='bf16',
            decay_rows=heads * dk,
            resident_policy='retain_original_f_a_f_b_and_add_composed_f',
        ))
    hint = PreparedKernelHint(
        implementation=IMPLEMENTATION,
        layer_indices=tuple(sorted(entry.layer_index for entry in layer_entries)),
        layers=tuple(layer_entries),
    )
    updated_hints = replace(model.lowering_hints, kda_input_projection=Slot.of(hint))
    return replace(model, lowering_hints=updated_hints)


def _annotate_bfg_node_logical(node: LogicalOpNode) -> LogicalOpNode:
    return replace(node, stream="kda_bfg", provenance=node.provenance.with_entry("source", str(SOURCE)))


def _annotate_qkv_matrix_logical(node: LogicalOpNode, bfg_id: str) -> LogicalOpNode:
    return replace(
        node,
        data_deps=(*node.data_deps, bfg_id),
        control_deps=tuple(dict.fromkeys((*node.control_deps, bfg_id), True)),
        ports=replace(node.ports, control_edges=Slot.of((
            *node.ports.control_edges.value_or(()), ControlEdgeRecord(NodeId(bfg_id)),
        ))),
        execution=replace(node.execution, kernels=Slot.of(replace(
            node.execution.kernels.value_or(KernelExecutionDeclarations()),
            projection_schedule=Slot.of("quant_parallel_bfg_then_qkv_parallel_beta"),
        ))),
        provenance=node.provenance.with_entry("source", str(SOURCE)),
    )


def _place_nodes_logical(
    nodes: Sequence[LogicalOpNode], *, stream: str, after: Sequence[str] = (),
) -> tuple[LogicalOpNode, ...]:
    """Place SSA nodes onto ``stream``, retaining the first-stage quant join."""
    return tuple(
        replace(node, stream=stream, data_deps=tuple({dep: None for dep in (*node.data_deps, *after)}))
        for node in nodes
    )


def _slice_view_logical(
    nodes: Sequence[LogicalOpNode], producer: str, role: str,
) -> tuple[tuple[int, ...], int, int]:
    node = next(item for item in nodes if item.op_id == producer)
    part, = (item for item in node.ports.packed_projection_slices if item.port.value == role)
    return node.logical_outputs[0].shape[:2], part.columns.start, part.columns.stop - part.columns.start


def build_kda_beta_sigmoid_logical(
    *, prefix: str, layer_idx: int, role: LogicalRole, stage: int, requests: tuple[str, ...],
    cast_producer: str, tokens: int, heads: int,
) -> tuple[LogicalOpNode, ...]:
    """Emit FP32 KDA beta sigmoid via ``LogicalGraphBuilder.emit_logical_nodes``."""
    builder = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer_idx, role=role, stage=stage, requests=requests,
    )
    x_val = builder.input("x", (tokens, heads), DTypeCode.FP32, producer=NodeId(cast_producer))
    builder.native_vector(
        ((PortName("x"), x_val),), family=OpFamilyId("sigmoid"),
        output_dtype=Slot.of(DTypeCode.FP32), name="linear_beta_sigmoid",
    )
    (raw_node,) = builder.emit_logical_nodes()
    fp32_fmt = Slot.of(op_enums.parse_numeric_format("fp32"))
    elems = tokens * heads
    size = elems * dtype_bytes("fp32")
    return (with_pipe_work(replace(
        raw_node,
        ports=EMPTY_OP_PORT_CONTRACT,
        quant=OpQuantContract(input_format=fp32_fmt, output_format=fp32_fmt),
        execution=OpExecutionContract(lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("sigmoid")))),
    ), pipe_work(aiv=float(elems * BETA_SIGMOID_OPS_PER_HEAD), read_aiv=size, write_gm=size)),)


def lower_kda_projections_logical(
    bfg_node: LogicalOpNode,
    qkv_node: LogicalOpNode,
    *,
    source_dtype: str,
    quantize_logical: Callable[[Sequence[LogicalOpNode], str], Sequence[LogicalOpNode]],
) -> tuple[LogicalOpNode, tuple[LogicalOpNode, ...], str]:
    """Serialize quantized QKV against the overlapped BFG stream in pure SSA."""
    annotated_bfg = _annotate_bfg_node_logical(bfg_node)
    lowered = tuple(quantize_logical((qkv_node,), source_dtype))
    conversion = next((node.op_id for node in lowered if node.semantic_kind == "quantize"), None)
    if conversion is None:
        raise ModelingError('kda_mixed_projection_requires_quantized_qkv_group')
    annotated_qkv = _annotate_qkv_matrix_logical(lowered[-1], annotated_bfg.op_id)
    return annotated_bfg, (*lowered[:-1], annotated_qkv), conversion


def _place_slice_logical(nodes: list[LogicalOpNode], start: int, *, stream: str, after: Sequence[str] = ()) -> None:
    nodes[start:] = _place_nodes_logical(nodes[start:], stream=stream, after=after)


def _view_logical(tensors: _ProjectionTensors, nodes: Sequence[LogicalOpNode], producer: str, role: str) -> TensorValue:
    shape, start, width = _slice_view_logical(nodes, producer, role)
    return tensors.result(producer, shape).narrow(1, start, width)


def lower_logical(
    b: Builder, nodes: list[LogicalOpNode], tensors: _ProjectionTensors, *, plan: LayerPlan,
    tokens: int, hidden: int, key_width: int, value_width: int, heads: int, dk: int, deps: str,
    beta_preprocessed: bool = True,
    quantize_logical: Callable[[Sequence[LogicalOpNode], str], Sequence[LogicalOpNode]],
) -> _ProjectionResult:
    """Emit mixed KDA input projections directly onto ``nodes`` in pure SSA."""
    del plan
    saved_quant: QuantSpec = b.quant
    b.quant = _resolve_kda_f_quant(saved_quant)
    try:
        bfg = input_projections_logical(
            b, nodes, name='linear_bfg', deps=deps, tokens=tokens, hidden=hidden,
            roles=(('b', 'linear_beta', heads, 'kda.b'),
                   ('f', 'linear_decay', heads * dk, 'kda.f'),
                   ('g', 'linear_gate', value_width, 'kda.g')), packed=True)
    finally:
        b.quant = saved_quant
    if len({bfg['b'], bfg['f'], bfg['g']}) != 1:
        raise ModelingError('kda_bfg_group_requires_one_operand_representation')
    bfg_id = bfg['b']
    bfg_raw = nodes[-1]
    qkv = input_projections_logical(
        b, nodes, name='linear_qkv', deps=deps, tokens=tokens, hidden=hidden,
        roles=(('q', 'linear_q', key_width, 'kda.q'),
               ('k', 'linear_k', key_width, 'kda.k'),
               ('v', 'linear_v', value_width, 'kda.v')), packed=True)
    if len({qkv['q'], qkv['k'], qkv['v']}) != 1:
        raise ModelingError('kda_qkv_group_requires_one_operand_representation')
    qkv_raw = nodes.pop()
    bfg_node, qkv_nodes, conversion = lower_kda_projections_logical(
        bfg_raw, qkv_raw, source_dtype=b.model.activation_dtype, quantize_logical=quantize_logical,
    )
    nodes[-1] = bfg_node
    nodes.extend(qkv_nodes)

    beta_view = _view_logical(tensors, nodes, bfg_id, 'b')
    start = len(nodes)
    if beta_preprocessed:
        beta_view = tensors.contiguous(beta_view, 'kda_beta_contiguous',
                                       reason='packed_BFG_beta_Cast.AutoContiguous')
        cast = tensors.materialize(beta_view, 'linear_beta_cast',
                                   reason='packed_BFG_beta_float', dtype='fp32')
        place = _placement_from_builder(b)
        sig_nodes = build_kda_beta_sigmoid_logical(
            prefix=place.prefix, layer_idx=place.layer_idx, role=place.role,
            stage=place.stage, requests=place.requests, cast_producer=cast.producer,
            tokens=tokens, heads=heads,
        )
        nodes.extend(sig_nodes)
        beta = sig_nodes[-1].op_id
        raw_beta = beta_view.producer
    else:
        beta = raw_beta = beta_view.producer

    raw_gate = _view_logical(tensors, nodes, bfg_id, 'f')
    raw_gate_start = len(nodes)
    raw_gate = tensors.reshape(raw_gate, (1, tokens, heads, dk), name='kda_decay_reshape')
    raw_gate = tensors.contiguous(raw_gate, 'kda_decay_contiguous',
                                  reason='packed_BFG_raw_gate_contiguous', materialize_as_strided=True)
    if beta_preprocessed and len(nodes) > raw_gate_start:
        _place_slice_logical(nodes, raw_gate_start, stream='kda_bfg', after=(beta,))
    _place_slice_logical(nodes, start, stream='kda_bfg', after=(conversion,))
    join = nodes[-1].op_id if len(nodes) > start else bfg_id

    output_gate = _view_logical(tensors, nodes, bfg_id, 'g')
    output_gate = tensors.reshape(output_gate, (tokens, heads, value_width // heads),
                                  name='kda_output_gate_reshape')
    output_gate = tensors.require(output_gate, 'linear_output_norm_gate', 'gate',
                                  name='kda_output_gate_contiguous')
    return {'sources': [qkv[role] for role in ('q', 'k', 'v')],
            'output_gate': output_gate.producer, 'decay': raw_gate.producer,
            'beta': beta, 'raw_beta': raw_beta, 'join': join,
            'beta_preprocessed': beta_preprocessed,
            'views': {'decay': raw_gate.layout.to_dict(),
                      'output_gate': output_gate.layout.to_dict()}}
