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
from mindie_agent.sim.ir.bindings import NodeId
from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.projections import _representation, input_projections
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_wire import project_json

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mindie_agent.sim.prediction.lowering import Builder
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.operators import OpSpec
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


    class _ProjectionBuilderState(Protocol):
        @property
        def ops(self) -> list[OpSpec]: ...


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


    class _ProjectionVector(Protocol):
        def __call__(
            self, name: str, deps: tuple[str, ...], elements: int, operations: int, /, *,
            dtype: str, family: str, shape: Slot[tuple[int, ...]],
        ) -> str: ...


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
            return replace(
                quant,
                exclusions=exclusions,
                category_overrides=new_overrides,
            )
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
    layers = {str(plan.index): _validate(plan, model, runtime.parallel.tp)
              for plan in model.layer_plans if plan.attention == 'kda'}
    declaration = project_json({
        "implementation": IMPLEMENTATION, "layers": layers, "source": SOURCE,
    })
    entries = ((key, value) for key, value in model.metadata if key != "kda_input_projection")
    return replace(model, metadata=tuple(sorted((*entries, ("kda_input_projection", declaration)))))


def _placement(b: Builder, start: int, *, stream: str, after: Sequence[str] = ()) -> None:
    """Place actual caller operations, retaining the first-stage quant join."""
    ops: list[OpSpec] = b.ops
    for index in range(start, len(ops)):
        op = ops[index]
        ops[index] = replace(op, stream=stream, deps=tuple({dep: None for dep in (*op.deps, *after)}))


def _view(tensors: _ProjectionTensors, b: Builder, producer: str, role: str) -> TensorValue:
    ops: list[OpSpec] = b.ops
    op = next(op for op in ops if op.op_id == producer)
    part, = (part for part in op.ports.packed_projection_slices if part.port.value == role)
    return tensors.result(producer, op.local_shape[:2]).narrow(
        1, part.columns.start, part.columns.stop - part.columns.start,
    )


def lower(
    b: Builder, tensors: _ProjectionTensors, *, plan: LayerPlan, tokens: int, hidden: int,
    key_width: int, value_width: int, heads: int, dk: int, deps: str,
    beta_preprocessed: bool = True, quantize: Callable[[Sequence[OpSpec], str], Sequence[OpSpec]],
) -> _ProjectionResult:
    """Return QKV producers, output gate, beta, raw decay, and join event."""
    # The three hidden-input groups use the same K dimension. Composition is
    # performed on weights at load time, so online F is one hidden->decay GEMM.
    saved_quant: QuantSpec = b.quant
    b.quant = _resolve_kda_f_quant(saved_quant)
    try:
        bfg = input_projections(
            b, name='linear_bfg', deps=deps, tokens=tokens, hidden=hidden,
            roles=(('b', 'linear_beta', heads, 'kda.b'),
                   ('f', 'linear_decay', heads * dk, 'kda.f'),
                   ('g', 'linear_gate', value_width, 'kda.g')), packed=True)
    finally:
        b.quant = saved_quant
    if len({bfg['b'], bfg['f'], bfg['g']}) != 1:
        raise ModelingError('kda_bfg_group_requires_one_operand_representation')
    bfg_id = bfg['b']
    builder_state: _ProjectionBuilderState = b
    bfg_op = builder_state.ops[-1]
    builder_state.ops[-1] = replace(
        bfg_op, stream="kda_bfg",
        provenance=bfg_op.provenance.with_entry("source", str(SOURCE)),
    )
    qkv = input_projections(
        b, name='linear_qkv', deps=deps, tokens=tokens, hidden=hidden,
        roles=(('q', 'linear_q', key_width, 'kda.q'),
               ('k', 'linear_k', key_width, 'kda.k'),
               ('v', 'linear_v', value_width, 'kda.v')), packed=True)
    if len({qkv['q'], qkv['k'], qkv['v']}) != 1:
        raise ModelingError('kda_qkv_group_requires_one_operand_representation')
    matrix = builder_state.ops.pop()
    # Quantize before attaching the BFG join: the input conversion overlaps
    # BFG, while the two matrix kernels are explicitly serialized in source.
    model: ModelSpec = b.model
    lowered = quantize((matrix,), model.activation_dtype)
    conversion = next((op.op_id for op in lowered if op.family == 'quantize'), None)
    if conversion is None:
        raise ModelingError('kda_mixed_projection_requires_quantized_qkv_group')
    builder_state.ops.extend(lowered[:-1])
    matrix = lowered[-1]
    builder_state.ops.append(replace(
        matrix, deps=(*matrix.deps, bfg_id),
        ports=replace(matrix.ports, control_edges=Slot.of((
            *matrix.ports.control_edges.value_or(()), ControlEdgeRecord(NodeId(bfg_id)),
        ))),
        execution=replace(matrix.execution, kernels=Slot.of(replace(
            matrix.execution.kernels.value_or(KernelExecutionDeclarations()),
            projection_schedule=Slot.of("quant_parallel_bfg_then_qkv_parallel_beta"),
        ))),
        provenance=matrix.provenance.with_entry("source", str(SOURCE)),
    ))

    beta_view = _view(tensors, b, bfg_id, 'b')
    start = len(builder_state.ops)
    if beta_preprocessed:
        # A multi-row beta slice has the BFG row stride. Native Cast consumes a
        # compact slice; a one-row view is already compact and has no Slice launch.
        beta_view = tensors.contiguous(beta_view, 'kda_beta_contiguous',
                                       reason='packed_BFG_beta_Cast.AutoContiguous')
        cast = tensors.materialize(beta_view, 'linear_beta_cast',
                                   reason='packed_BFG_beta_float', dtype='fp32')
        vector: _ProjectionVector = b.vector
        beta = vector('linear_beta_sigmoid', (cast.producer,), tokens * heads, BETA_SIGMOID_OPS_PER_HEAD,
                        dtype='fp32', family='sigmoid', shape=Slot.of((tokens, heads)))
        raw_beta = beta_view.producer
    else:
        # RecoverSSM verify consumes raw BF16 beta directly via stride_beta_token
        # and computes sigmoid inside the kernel (kimi_kda.py:445-447, 745-764).
        beta = raw_beta = beta_view.producer

    raw_gate = _view(tensors, b, bfg_id, 'f')
    # kimi_kda.py:450 unconditionally packs raw_gate on kda_bfg before bfg_ready.
    raw_gate_start = len(builder_state.ops)
    raw_gate = tensors.reshape(raw_gate, (1, tokens, heads, dk), name='kda_decay_reshape')
    raw_gate = tensors.contiguous(raw_gate, 'kda_decay_contiguous',
                                  reason='packed_BFG_raw_gate_contiguous', materialize_as_strided=True)
    if beta_preprocessed and len(builder_state.ops) > raw_gate_start:
        # Preserve kda_bfg FIFO order so the stream join waits for both beta and raw_gate.
        _placement(b, raw_gate_start, stream='kda_bfg', after=(beta,))
    _placement(b, start, stream='kda_bfg', after=(conversion,))
    join = builder_state.ops[-1].op_id if len(builder_state.ops) > start else bfg_id

    output_gate = _view(tensors, b, bfg_id, 'g')
    # Default consumers accept the source strided output_gate view. Explicit
    # layout contracts materialize exactly their selected payload, never the BFG bank.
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
