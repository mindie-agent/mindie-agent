# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit GQA projection and query exchange operators."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from mindie_agent.sim.catalog.attention_common import _allreduce, comm_op
from mindie_agent.sim.catalog.context_parallel import layer_dcp_degree
from mindie_agent.sim.catalog.ops import gemm_op, vector_op
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
from mindie_agent.sim.ir.op_contracts import (
    OpPortContract,
    OpShardingContract,
    PackedProjectionSlice,
    SequenceParallelDeclaration,
)
from mindie_agent.sim.ir.op_domain_contracts import IntSpan, TensorGeometry, TensorLayoutDeclaration
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpPointwiseContract,
)
from mindie_agent.sim.ir.op_extended_contracts import OperandExecutionDeclaration
from mindie_agent.sim.ir.op_semantics import (
    ActivationScalarSpec,
    NormPointwiseSemantics,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.context_parallel_builders import (
    pcp_uniform_peer_rows,
)
from mindie_agent.sim.prediction.frontend.context_parallel_geometry import (
    CP_CHUNKED_PREFILL_STREAM,
    pcp_o_proj_weight_sharding_enabled,
)
from mindie_agent.sim.prediction.frontend.context_parallel_ops import (
    emit_dcp_query_gather,
    emit_pcp_o_proj_weight_allgather,
    emit_pcp_restore_unpermute,
)
from mindie_agent.sim.prediction.frontend.gqa_tensor_declarations import (
    _declare_ordinary_qk_norm_rope,
    _declare_qkv_norm_rope,
    _qkv_output_copy,
    _qkv_views,
    uses_mrope_qkv_kernel,
)
from mindie_agent.sim.prediction.frontend.rotary_builders import text_rotary
from mindie_agent.sim.prediction.values.rewrite import add_input_ports
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.tensors import TensorLayout

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView


def _with_input_views(op: OpSpec, views: Mapping[str, TensorLayout]) -> OpSpec:
    return op.with_ports(replace(op.ports, tensor_inputs=tuple(
        TensorGeometry(
            PortName(name), shape=Slot.of(layout.shape),
            layout=Slot.of(TensorLayoutDeclaration(
                shape=Slot.of(layout.shape), strides=layout.strides,
                storage_shape=Slot.of(layout.storage_shape), offset=layout.offset,
            )),
        )
        for name, layout in views.items()
    )))


def _with_norm_view(op: OpSpec, name: str, layout: TensorLayout, width: int) -> OpSpec:
    op = _with_input_views(op, {name: layout})
    return op.with_execution(replace(op.execution, pointwise=replace(
        op.execution.pointwise, reduction_width=Slot.of(width), norm_has_weight=Slot.of(True),
    )))


def _lower_gqa_dcp_query(
    ops: list[OpSpec], *, query_producer: str, views: Sequence[RequestView],
    parallel: ParallelSpec, prefix: str, stage: int, plan: LayerPlan, requests: tuple[str, ...],
    mode: str, model: ModelSpec, heads: int, width: int, padded_tokens: int,
    layer_dcp: int, cacheless: bool, pcp_factor: int, tp_gather: int, dp_width: int,
    cohort_dec_views: Sequence[RequestView], peer_dec_rows: Sequence[int] | None,
    local_dp_pos: int, idle_dcp_owner: bool,
) -> tuple[str, int]:
    has_decode_dcp = layer_dcp > 1 and (
        any(v.phase != "prefill" for v in views) or (dp_width > 1 and bool(cohort_dec_views))
    )
    has_chunked_pf_dcp = (
        layer_dcp > 1 and not cacheless
        and any(v.phase == "prefill" and v.context > 0 for v in views)
    )
    dcp_query_producer = query_producer
    dcp_heads = heads
    chunked_pf_only = has_chunked_pf_dcp and not has_decode_dcp
    gathered_prefill_rows = 0
    if has_chunked_pf_dcp and parallel.pcp > 1:
        # Upstream ``attention_cp.py:695`` slices out decode rows before the PCP
        # history-query AllGather so only prefill tokens are gathered/restored.
        pf_only_views = tuple(v for v in views if v.phase == "prefill")
        pcp_q_local, pf_global_q = pcp_uniform_peer_rows(
            pf_only_views, parallel.pcp, local_rows=0)
        query_width = heads * width
        q_row_bytes = query_width * dtype_bytes(model.activation_dtype)
        input_shape = (pcp_q_local, query_width)
        output_shape = (pcp_q_local * parallel.pcp, query_width)
        pcp_q_ag = comm_op(
            op_id=f"{prefix}.pcp_query_allgather", deps=(query_producer,),
            stage=stage, layer=plan.index, requests=requests, family="allgather",
            phase=mode, recipe="pcp_query_allgather",
            dtype=model.activation_dtype,
            link_bytes=float(pcp_q_local) * q_row_bytes * float(parallel.pcp - 1),
            shape=output_shape,
            sharding=OpShardingContract(group_axis=Slot.of(AxisName("pcp")), sequence_parallel=Slot.of(SequenceParallelDeclaration(True))),
            ports=OpPortContract(input_shape=Slot.of(input_shape), output_shape=Slot.of(output_shape)),
        )
        ops.append(add_input_ports(
            replace(pcp_q_ag, stream=CP_CHUNKED_PREFILL_STREAM),
            ({"op": query_producer, "output": "query"},),
        ))
        dcp_query_producer = emit_pcp_restore_unpermute(
            ops, prefix=prefix, name="pcp_query_restore", stage=stage, layer=plan.index,
            requests=requests, mode=mode, dep=pcp_q_ag.op_id,
            global_rows=pf_global_q, row_bytes=q_row_bytes,
            dtype=model.activation_dtype, stream=CP_CHUNKED_PREFILL_STREAM,
        )
        if chunked_pf_only:
            gathered_prefill_rows = pf_global_q
    if (has_decode_dcp or has_chunked_pf_dcp) and (tp_gather > 1 or dp_width > 1):
        dcp_query_producer, dcp_heads, _ = emit_dcp_query_gather(
            ops, prefix=prefix, stage=stage, layer=plan.index,
            requests=requests, mode=mode, deps=(dcp_query_producer,),
            rows=(0 if idle_dcp_owner else max(1, gathered_prefill_rows or padded_tokens)),
            local_heads=heads, head_width=width,
            act_dtype=model.activation_dtype, tp_gather=tp_gather,
            dp_width=dp_width, pack_inputs=False,
            stream=CP_CHUNKED_PREFILL_STREAM if chunked_pf_only else "",
            peer_rows=(peer_dec_rows if (dp_width > 1 and has_decode_dcp) else None),
            local_dp_pos=local_dp_pos, pcp_factor=pcp_factor,
        )
    return dcp_query_producer, dcp_heads


_QK_STATISTICS_PER_ROW = 2
_SQUARE_AND_SUM_OPS = 2
_RMS_WEIGHTED_SCALE_OPS = 2
_RMS_INVERSE_OPS = 3


def _has_value_norm(plan: LayerPlan, model: ModelSpec) -> bool:
    normalization = declared_field(model.catalog_facts, "normalization").value_or({})
    return plan.v_norm or (isinstance(normalization, dict) and bool(normalization.get("v_norm")))


def _full_hidden_qk_norm(model: ModelSpec) -> bool:
    scope = declared_field(model.catalog_facts, "qk_norm_scope").value_or("")
    if scope:
        return scope == "full_hidden"
    # Older checkpoint imports retain qk_norm_type in the source metadata.
    source = declared_field(model.metadata, "unrecognized_config_fields").value_or({})
    return isinstance(source, dict) and source.get("qk_norm_type") == "per_layer"


def _text_qk_rope_fx(runtime: Software | None) -> bool:
    if runtime is None or "qkv_norm_rope" not in runtime.lowering_passes:
        return False
    mode = declared_field(runtime.metadata, "qkv_norm_rope_mode").value_or("")
    return mode != "fx" or (runtime.enable_torch_compile and runtime.enable_npugraph_ex)


def _text_qk_slice(
    *, prefix: str, name: str, source: str, layout: TensorLayout,
    stage: int, layer: int, requests: tuple[str, ...], mode: str, dtype: str,
) -> OpSpec:
    return vector_op(
        op_id=f"{prefix}.{name}_slice", deps=(source,), stage=stage, layer=layer,
        requests=requests, phase=mode, dtype=dtype, elements=layout.elements, ops_per_element=0,
        family="tensor_copy", recipe="tensor_slice", shape=Slot.of(layout.shape),
        execution=OpExecutionContract(lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("Slice")))),
        ports=OpPortContract(
            source_layout=Slot.of(TensorLayoutDeclaration(
                shape=Slot.of(layout.shape), strides=layout.strides,
                storage_shape=Slot.of(layout.storage_shape), offset=layout.offset,
            )),
            target_layout=Slot.of(TensorLayoutDeclaration(shape=Slot.of(layout.shape))),
            input_shape=Slot.of(layout.storage_shape), output_shape=Slot.of(layout.shape),
        ),
    )


def _emit_ordinary_qk_norm(
    prefix: str, plan: LayerPlan, stage: int, ready: str, model: ModelSpec, mode: str,
    requests: tuple[str, ...], width: int, shared: bool, split_views: Mapping[str, TensorLayout],
    *, materialize: bool, force_slice: bool = False,
) -> tuple[list[OpSpec], tuple[str, ...]]:
    """Emit Q and K normalization with materialization at an unfused boundary."""
    act_bytes = dtype_bytes(model.activation_dtype)
    emitted: list[OpSpec] = []
    normalized: list[str] = []
    for port, suffix in (("query", "q"), ("key", "k")):
        layout = split_views[port]
        if port == "key" and (shared or not layout.elements):
            continue
        source = ready
        contiguous = TensorLayout.contiguous(layout.shape)
        if materialize and (force_slice or any(
            extent > 1 and stride != dense_stride
            for extent, stride, dense_stride in zip(layout.shape, layout.strides, contiguous.strides, strict=True)
        )):
            sliced = _text_qk_slice(
                prefix=prefix, name=suffix, source=ready, layout=layout,
                stage=stage, layer=plan.index, requests=requests, mode=mode, dtype=model.activation_dtype,
            )
            emitted.append(sliced)
            source, layout = sliced.op_id, contiguous
        op = vector_op(
            op_id=f"{prefix}.{suffix}_norm", deps=(source,), stage=stage, layer=plan.index,
            requests=requests, elements=layout.elements,
            ops_per_element=RMS_NORM_OPS_PER_ELEMENT, dtype=model.activation_dtype,
            family="rmsnorm", phase=mode, recipe=f"{suffix}_norm", shape=Slot.of(layout.shape),
            read_bytes_override=Slot.of((layout.elements + width) * act_bytes),
            write_bytes_override=Slot.of(layout.elements * act_bytes),
            execution=OpExecutionContract(
                lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("RmsNorm")) if materialize else EMPTY_SLOT),
                pointwise=OpPointwiseContract(norm_eps=Slot.of(model.norm_eps)),
            ),
        ).with_semantics(NormPointwiseSemantics(
            op_kind="rmsnorm", eps=Slot.of(model.norm_eps), gamma_offset=0.0,
            has_weight=True, has_norm_bias=False, residual_order="none", gated_norm_order="none",
            variance_reduction=EMPTY_SLOT, activation=ActivationScalarSpec("none"), cast_spec=EMPTY_SLOT,
        ))
        emitted.append(_with_norm_view(op, port, layout, width))
        normalized.append(op.op_id)
    return emitted, tuple(normalized)


def _emit_full_hidden_qk_stats(
    qkv: OpSpec, *, prefix: str, model: ModelSpec, views: Mapping[str, TensorLayout], tp: int,
) -> tuple[list[OpSpec], str]:
    """Split QKV and sum the two per-token mean-square statistics over TP."""
    tokens = qkv.local_shape[0]
    stat_shape = (tokens, _QK_STATISTICS_PER_ROW)
    stat_elements = math.prod(stat_shape)
    stat_bytes = stat_elements * dtype_bytes("fp32")
    packed_bytes = math.prod(qkv.local_shape) * dtype_bytes(model.activation_dtype)
    stats = vector_op(
        op_id=prefix + ".qk_local_stats", deps=(qkv.op_id,), stage=qkv.stage, layer=qkv.layer,
        requests=qkv.requests, phase=qkv.phase, dtype="fp32",
        elements=stat_elements, ops_per_element=0,
        vector_ops_override=Slot.of(
            _SQUARE_AND_SUM_OPS * (views["query"].elements + views["key"].elements) + stat_elements
        ),
        family="elementwise", recipe="qk_local_stats", shape=Slot.of(stat_shape),
        read_bytes_override=Slot.of(packed_bytes), write_bytes_override=Slot.of(packed_bytes + stat_bytes),
        ports=OpPortContract(tensor_outputs=(
            TensorGeometry(PortName("output"), dtype=Slot.of(DTypeCode.FP32), shape=Slot.of(stat_shape)),
            *(TensorGeometry(PortName(name), dtype=Slot.of(DTypeCode(model.activation_dtype)),
                             shape=Slot.of(views[name].shape)) for name in ("query", "key", "value")),
        )),
        execution=OpExecutionContract(lowering=OpLoweringContract(
            native_kind=Slot.of(SymbolName("_split_qkv_and_compute_local_qk_var_kernel")),
            kernel=Slot.of(SymbolName("_split_qkv_and_compute_local_qk_var_kernel")),
        )),
    )
    if tp == 1:
        return [stats], stats.op_id
    ring_steps = 2 * (tp - 1)
    reduction = comm_op(
        op_id=prefix + ".qk_stats_allreduce", deps=(stats.op_id,), stage=qkv.stage, layer=qkv.layer,
        requests=qkv.requests, phase=qkv.phase, dtype="fp32", family="allreduce",
        recipe="qk_stats_allreduce", shape=stat_shape, link_bytes=ring_steps * stat_bytes / tp,
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp")), steps=Slot.of(ring_steps)),
    )
    return [stats, reduction], reduction.op_id


def _gqa_projections(
    prefix: str, plan: LayerPlan, stage: int, deps: str, model: ModelSpec, quant: QuantSpec,
    mode: str, padded_tokens: int, requests: tuple[str, ...], heads: int,
    projected_kv_heads: int, projection_planes: int, width: int, shared: bool, gate_separate: bool,
    *, runtime: Software | None = None,
) -> tuple[list[OpSpec], OpSpec, OpSpec, str | None, dict[str, TensorLayout], list[OpSpec], OpSpec | None]:
    v_width = int((plan.v_head_dim if plan is not None else 0) or width)
    q_width = plan.q_projection_width(heads, width)
    kv_width = projected_kv_heads * width
    v_proj_width = projected_kv_heads * v_width
    kv_total_width = (kv_width + v_proj_width) if projection_planes == 2 else (projection_planes * kv_width)
    total_n = q_width + kv_total_width
    rows = IntSpan(0, padded_tokens)
    packed_slices = [PackedProjectionSlice(PortName("q"), rows, IntSpan(0, q_width))]
    if kv_width > 0:
        packed_slices.append(PackedProjectionSlice(PortName("k"), rows, IntSpan(q_width, q_width + kv_width)))
        if projection_planes > 1:
            packed_slices.append(PackedProjectionSlice(
                PortName("v"), rows, IntSpan(q_width + kv_width, q_width + kv_width + v_proj_width),
            ))
    qkv = gemm_op(
        op_id=prefix + ".qkv", deps=(deps,), stage=stage, layer=plan.index,
        requests=requests, m=padded_tokens, n=total_n,
        k=model.hidden_size, quant=quant, category="attn.qkv", phase=mode,
        family="qkv_projection", recipe="qkv_projection",
        ports=OpPortContract(packed_projection_slices=tuple(packed_slices)),
        execution=OpExecutionContract(attention=OpAttentionContract(
            k_eq_v_runtime_cloned_v=Slot.of(True) if plan.k_eq_v else EMPTY_SLOT,
        )),
    )
    ops = [qkv]
    ready = qkv.op_id
    separate_gate = None
    if gate_separate:
        gate_width = (
            heads
            if (plan.q_output_gate_kind if plan is not None else "elementwise") == "headwise"
            else heads * v_width
        )
        gate_proj = gemm_op(
            op_id=prefix + ".g_proj", deps=(deps,), stage=stage, layer=plan.index,
            requests=requests, m=padded_tokens, n=gate_width, k=model.hidden_size,
            quant=quant, category="attn.gate", phase=mode,
            family="gate_projection", recipe="attention_q_gate_projection",
        )
        gate_sigmoid = vector_op(
            op_id=prefix + ".g_sigmoid", deps=(gate_proj.op_id,), stage=stage,
            layer=plan.index, requests=requests, elements=padded_tokens * gate_width,
            ops_per_element=GATE_SIGMOID_OPS_PER_ELEMENT, dtype="fp32",
            family="sigmoid", phase=mode,
            recipe="attention_q_gate_sigmoid",
            shape=Slot.of((padded_tokens, gate_width)),
        )
        ops.extend((gate_proj, gate_sigmoid))
        separate_gate = gate_sigmoid.op_id
    split_views, split_copies = {}, []
    normalized = None
    local_stats = None
    has_v_norm = _has_value_norm(plan, model)
    full_hidden_norm = plan.qk_norm and not shared and _full_hidden_qk_norm(model)
    text_fx = not (has_v_norm or full_hidden_norm) and _text_qk_rope_fx(runtime)
    mrope_active = not (has_v_norm or full_hidden_norm) and uses_mrope_qkv_kernel(model, plan)
    rope_deps: tuple[str, ...] = (ready,)
    if plan.qk_norm:
        split_views = _qkv_views(
            padded_tokens, heads, projected_kv_heads, width,
            plan.q_output_gate and not gate_separate, False, v_width=v_width,
            gate_width=(1 if (plan.q_output_gate_kind if plan is not None else "elementwise") == "headwise" else width))
        if full_hidden_norm:
            statistics, reduced = _emit_full_hidden_qk_stats(
                qkv, prefix=prefix, model=model, views=split_views, tp=plan.num_heads // heads,
            )
            ops.extend(statistics)
            local_stats = statistics[0]
            split_copies = [local_stats]
            local = local_stats.op_id
            rope_deps = (local,) if local == reduced else (local, reduced)
        elif mrope_active:
            normalized = vector_op(
                op_id=prefix + ".qk_norm", deps=(ready,), stage=stage, layer=plan.index,
                requests=requests, elements=padded_tokens * (heads + projected_kv_heads) * width,
                ops_per_element=RMS_NORM_OPS_PER_ELEMENT, dtype=model.activation_dtype, family="rmsnorm",
                phase=mode, recipe="qk_norm", shape=Slot.of((padded_tokens, heads + projected_kv_heads, width)),
            )
            normalized = _with_input_views(normalized, {
                name: split_views[name]
                for name in (("query",) if shared else ("query", "key"))
            })
            ops.append(normalized)
            rope_deps = (normalized.op_id,)
            split_copies = [
                _qkv_output_copy(qkv, split_views[name], name, model.activation_dtype)
                for name in ("value", "gate")
                if name in split_views and (name != "value" or not shared)
            ]
            ops.extend(split_copies)
        else:
            # Ordinary text RoPE invokes Q-norm and K-norm separately and keeps
            # V as a zero-copy view off QKV (no standalone V copy or MRoPE fusion).
            norm_ops, rope_deps = _emit_ordinary_qk_norm(
                prefix, plan, stage, ready, model, mode, requests, width, shared, split_views,
                materialize=not text_fx, force_slice=has_v_norm,
            )
            ops.extend(norm_ops)
    if has_v_norm and not shared and projected_kv_heads > 0:
        act_bytes = dtype_bytes(model.activation_dtype)
        if not split_views:
            split_views = _qkv_views(padded_tokens, heads, projected_kv_heads, width, False, v_width=v_width)
        value_view = split_views["value"]
        v_slice = _text_qk_slice(
            prefix=prefix, name="v", source=qkv.op_id, layout=value_view,
            stage=stage, layer=plan.index, requests=requests, mode=mode, dtype=model.activation_dtype,
        )
        v_norm_elems = value_view.elements
        v_norm = vector_op(
            op_id=prefix + ".v_norm", deps=(v_slice.op_id,), stage=stage, layer=plan.index,
            requests=requests, elements=v_norm_elems,
            ops_per_element=RMS_NORM_OPS_PER_ELEMENT, dtype=model.activation_dtype,
            family="rmsnorm", phase=mode, recipe="v_norm",
            shape=Slot.of((padded_tokens, projected_kv_heads, v_width)),
            read_bytes_override=Slot.of(v_norm_elems * act_bytes),
            write_bytes_override=Slot.of(v_norm_elems * act_bytes),
            execution=OpExecutionContract(
                lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("RmsNorm"))),
                pointwise=OpPointwiseContract(reduction_width=Slot.of(v_width), norm_has_weight=Slot.of(False)),
            ),
        )
        # Cache publication consumes the normalized V ID. Insert the two
        # kernels after rotary when assembling the final GQA graph below.
        split_copies = [v_norm, v_slice, *split_copies]
    # A declared partial-RoPE width rotates only that prefix of each head; the
    # remaining tail is an unchanged view, never a shrunk projection.
    rotary_width = (plan.qk_rope_head_dim
                    if plan.qk_rope_head_dim or plan.qk_nope_head_dim else width)
    rope = vector_op(
        op_id=prefix + ".rope", deps=rope_deps, stage=stage, layer=plan.index,
        requests=requests,
        elements=padded_tokens * (heads + projected_kv_heads) * rotary_width,
        ops_per_element=ROTARY_OPS_PER_ELEMENT, dtype=model.activation_dtype,
        family="rotary", phase=mode,
        recipe="rotary", shape=Slot.of((padded_tokens, heads + projected_kv_heads, rotary_width)),
        execution=OpExecutionContract(attention=OpAttentionContract(rotary_dim=Slot.of(rotary_width), head_dim=Slot.of(width)), lowering=OpLoweringContract(mode=Slot.of("unchanged_view"))),
    )
    if not mrope_active:
        rope = text_rotary(rope, rotary_width, fused=text_fx or full_hidden_norm)
    if local_stats is not None:
        norm_elements = split_views["query"].elements + split_views["key"].elements
        weight_elements = (heads + projected_kv_heads) * width
        act_bytes = dtype_bytes(model.activation_dtype)
        # Cosine and sine each cover half the rotated width.
        coefficient_elements = padded_tokens * rotary_width
        read = (norm_elements + weight_elements + coefficient_elements) * act_bytes + (
            padded_tokens * _QK_STATISTICS_PER_ROW * dtype_bytes("fp32")
        )
        rope = replace(
            rope, family="elementwise", recipe="qk_global_norm_rope",
            vector_ops=rope.vector_ops + _RMS_WEIGHTED_SCALE_OPS * norm_elements
            + _RMS_INVERSE_OPS * padded_tokens * _QK_STATISTICS_PER_ROW,
            mte2_bytes=read, mte3_bytes=norm_elements * act_bytes,
            hbm_bytes=read + norm_elements * act_bytes,
            ports=replace(rope.ports, tensor_outputs=tuple(
                TensorGeometry(PortName(name), dtype=Slot.of(DTypeCode(model.activation_dtype)),
                               shape=Slot.of(split_views[name].shape)) for name in ("query", "key")
            )),

            execution=replace(
                rope.execution,
                pointwise=replace(rope.execution.pointwise, norm_eps=Slot.of(model.norm_eps)),
                lowering=replace(
                    rope.execution.lowering, native_kind=Slot.of(SymbolName("_apply_global_rmsnorm_kernel")),
                    kernel=Slot.of(SymbolName("_apply_global_rmsnorm_kernel")),
                ),
            ),
        )
        rope = add_input_ports(rope, (
            {"op": local_stats.op_id, "output": "query"},
            {"op": local_stats.op_id, "output": "key"},
            {"op": rope_deps[-1], "output": "output"},
        ))
    return ops, qkv, rope, separate_gate, split_views, split_copies, normalized


def _gqa_output(
    ops: list[OpSpec], attention: Sequence[str], prefix: str, separate_gate: str | None, stage: int,
    plan: LayerPlan, requests: tuple[str, ...], padded_tokens: int, heads: int, width: int,
    model: ModelSpec, mode: str, split_copies: Sequence[OpSpec], qkv: OpSpec, quant: QuantSpec,
    parallel: ParallelSpec, shared: bool, normalized: OpSpec | None, rope: OpSpec,
    split_views: Mapping[str, TensorLayout], gate_separate: bool, *, views: Sequence[RequestView] = (),
    runtime: Software | None = None, deps: str = "", qsa_dispatch: bool = False,
) -> str:
    v_width = int((plan.v_head_dim if plan is not None else 0) or width)
    act_bytes = dtype_bytes(model.activation_dtype)
    if split_copies and split_copies[0].recipe == "v_norm":
        offset = ops.index(rope) + 1
        value_norm, value_slice, *_ = split_copies
        ops[offset:offset] = [value_slice, value_norm]
    if len(attention) == 1:
        for index in range(len(ops) - 1, -1, -1):
            producer = ops[index]
            if producer.op_id != attention[0] or producer.family != "attention":
                continue
            active = producer.execution.attention.query_rows.value_or(padded_tokens)
            view = producer.execution.attention.attention_tensor_view
            if active < padded_tokens and (not view.present or view.value.query_layout.value_or("TND") == "TND"):
                layout = TensorLayout.contiguous((padded_tokens, heads, v_width)).narrow(0, 0, active)
                ops[index] = producer.with_ports(replace(producer.ports, output_layout=Slot.of(
                    TensorLayoutDeclaration(shape=Slot.of(layout.shape), strides=layout.strides,
                                            storage_shape=Slot.of(layout.storage_shape)),
                )))
            break
    partitions: Slot[OperandExecutionDeclaration] = EMPTY_SLOT
    qsa_gated = qsa_dispatch and (gate_separate or plan.q_output_gate)
    if len(attention) > 1 and (layer_dcp_degree(plan, parallel) > 1 or qsa_gated):
        partitions = Slot.of(OperandExecutionDeclaration(
            activation_concat_shape=Slot.of((sum(v.logical_q_len for v in views), heads, v_width)),
            activation_concat_inputs=Slot.of(len(attention)),
        ))
    gate_elems = padded_tokens * heads * v_width
    gate_shape = (padded_tokens, heads * v_width) if partitions.present else (gate_elems,)
    is_headwise_gate = (plan.q_output_gate_kind if plan is not None else "elementwise") == "headwise"
    if gate_separate:
        if TYPE_CHECKING:
            assert separate_gate is not None
        sep_gate_in_elems = padded_tokens * heads if is_headwise_gate else gate_elems
        gate = vector_op(
            op_id=prefix + ".output_gate", deps=tuple(attention) + (separate_gate,),
            stage=stage, layer=plan.index, requests=requests,
            elements=gate_elems,
            ops_per_element=GATE_APPLY_OPS_PER_ELEMENT,
            dtype=model.activation_dtype, family="elementwise", phase=mode,
            recipe="attention_gate", shape=Slot.of(gate_shape) if gate_shape is not None else EMPTY_SLOT,
            read_bytes_override=Slot.of(gate_elems * act_bytes + sep_gate_in_elems * dtype_bytes("fp32")),
            write_bytes_override=Slot.of(gate_elems * act_bytes),
            ports=OpPortContract(input_tensor_count=Slot.of(2)),
            execution=OpExecutionContract(operands=partitions),
        )
        ops.append(gate)
        attention = [gate.op_id]
    elif plan.q_output_gate:
        gate_ready = next((
            op.op_id for op in split_copies
            if op.ports.source_output.present and op.ports.source_output.value.value == "gate"
        ), qkv.op_id)
        packed_gate_in_elems = (
            padded_tokens * heads if is_headwise_gate else padded_tokens * heads * width
        )
        gate = vector_op(
            op_id=prefix + ".output_gate", deps=tuple(attention) + (gate_ready,),
            stage=stage, layer=plan.index, requests=requests,
            elements=gate_elems, ops_per_element=OUTPUT_GATE_OPS_PER_ELEMENT,
            dtype=model.activation_dtype, family="elementwise", phase=mode, recipe="attention_gate",
            shape=Slot.of(gate_shape) if gate_shape is not None else EMPTY_SLOT,
            read_bytes_override=Slot.of((gate_elems + packed_gate_in_elems) * act_bytes),
            write_bytes_override=Slot.of(gate_elems * act_bytes),
            ports=OpPortContract(input_tensor_count=Slot.of(2)),
            execution=OpExecutionContract(operands=partitions),
        )
        ops.append(gate)
        attention = [gate.op_id]
    if gate_separate or plan.q_output_gate:
        partitions = EMPTY_SLOT
    pcp_shard_o = (parallel.pcp > 1 and pcp_o_proj_weight_sharding_enabled(runtime))
    pcp_is_prefill = any(v.phase == "prefill" for v in views)
    o_full_width = heads * v_width
    o_in_width = o_full_width
    o_rows = padded_tokens
    if pcp_shard_o:
        if pcp_is_prefill:
            w_bytes = float(quant.matrix_bytes(model.hidden_size, o_full_width, "attn.o"))
            wg = emit_pcp_o_proj_weight_allgather(
                ops, prefix=prefix, stage=stage, layer=plan.index,
                requests=requests, mode=mode, deps=(deps,) if deps else tuple(attention),
                weight_bytes=w_bytes, pcp=parallel.pcp,
                weight_dtype=model.activation_dtype)
            attention = [*attention, wg]
        else:
            o_in_width = max(1, math.ceil(o_full_width / parallel.pcp))
            if parallel.pcp_shard_decode_requests:
                o_rows = padded_tokens * parallel.pcp
                ag = comm_op(
                    op_id=prefix + ".pcp_o_proj_token_allgather",
                    deps=tuple(attention), stage=stage, layer=plan.index,
                    requests=requests, family="allgather", phase=mode,
                    recipe="pcp_o_proj_token_allgather",
                    dtype=model.activation_dtype,
                    link_bytes=padded_tokens * o_full_width * dtype_bytes(model.activation_dtype)
                    * (parallel.pcp - 1),
                    shape=(o_rows, o_full_width),
                    sharding=OpShardingContract(group_axis=Slot.of(AxisName("pcp"))),
                )
                ops.append(ag)
                attention = [ag.op_id]
    output = gemm_op(
        op_id=prefix + ".output", deps=tuple(attention), stage=stage, layer=plan.index,
        requests=requests, m=o_rows, n=model.hidden_size, k=o_in_width,
        quant=quant, category="attn.o", phase=mode, family="output_projection", recipe="attention_output",
        execution=OpExecutionContract(operands=partitions),
    )
    ops.append(output)
    last = output.op_id
    if pcp_shard_o and not pcp_is_prefill:
        if parallel.pcp_shard_decode_requests:
            rs = comm_op(
                op_id=prefix + ".pcp_o_proj_reduce_scatter", deps=(last,),
                stage=stage, layer=plan.index, requests=requests,
                family="reduce_scatter", phase=mode, recipe="pcp_o_proj_reduce_scatter",
                dtype=model.activation_dtype,
                link_bytes=(parallel.pcp - 1) * padded_tokens * model.hidden_size
                * dtype_bytes(model.activation_dtype),
                shape=(padded_tokens, model.hidden_size),
                sharding=OpShardingContract(group_axis=Slot.of(AxisName("pcp"))),
            )
            ops.append(rs)
            last = rs.op_id
        else:
            ar = comm_op(
                op_id=prefix + ".pcp_o_proj_allreduce", deps=(last,),
                stage=stage, layer=plan.index, requests=requests,
                family="allreduce", phase=mode, recipe="pcp_o_proj_allreduce",
                dtype=model.activation_dtype,
                link_bytes=2 * (parallel.pcp - 1) / parallel.pcp * padded_tokens
                * model.hidden_size * dtype_bytes(model.activation_dtype),
                shape=(padded_tokens, model.hidden_size),
                sharding=OpShardingContract(group_axis=Slot.of(AxisName("pcp"))),
            )
            ops.append(ar)
            last = ar.op_id
    if parallel.tp > 1:
        reduction = _allreduce(prefix=prefix, deps=(last,), stage=stage, layer=plan.index,
                               requests=requests, model=model, parallel=parallel,
                               mode=mode, tokens=padded_tokens)
        ops.append(reduction)
        last = reduction.op_id
    if (plan.qk_norm and normalized is not None and not shared
            and not plan.k_eq_v and uses_mrope_qkv_kernel(model, plan)):
        _declare_qkv_norm_rope(
            ops, qkv, normalized, rope, split_copies, split_views, model.activation_dtype)
    elif (plan.qk_norm and normalized is None and not shared and not plan.k_eq_v
          and split_views and not _has_value_norm(plan, model)
          and not _full_hidden_qk_norm(model) and _text_qk_rope_fx(runtime)):
        norm_ids = tuple(
            op.op_id for op in ops if op.op_id in (prefix + ".q_norm", prefix + ".k_norm")
        )
        if norm_ids:
            _declare_ordinary_qk_norm_rope(
                ops, qkv, norm_ids, rope, split_views, model.activation_dtype)
    return last


OUTPUT_GATE_OPS_PER_ELEMENT = 5


RMS_NORM_OPS_PER_ELEMENT = 5


ROTARY_OPS_PER_ELEMENT = 6


GATE_SIGMOID_OPS_PER_ELEMENT = 4


GATE_APPLY_OPS_PER_ELEMENT = 1
