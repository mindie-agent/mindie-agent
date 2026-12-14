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

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.context_parallel import layer_dcp_degree
from mindie_agent.sim.catalog.glm import GQA_WITH_QKV_BIAS
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import NodeId, SymbolName
from mindie_agent.sim.ir.leaf_specs import TRITON_QK_NORM_ROPE_CACHE_ABI
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import (
    OpPortContract,
    PackedProjectionSlice,
    SequenceParallelDeclaration,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    IntSpan,
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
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
    RotaryPositionalSemantics,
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
    emit_dcp_query_gather_logical,
    emit_pcp_o_proj_weight_allgather_logical,
    emit_pcp_restore_unpermute_logical,
)
from mindie_agent.sim.prediction.frontend.gqa_tensor_declarations import (
    _declare_ordinary_qk_norm_rope_logical,
    _declare_qkv_norm_rope_logical,
    _materialize_qkv_output_logical,
    _qkv_affine_realization,
    _qkv_views,
    uses_mrope_qkv_kernel,
)
from mindie_agent.sim.prediction.frontend.indexer_call_geometry import is_block_msa_indexer
from mindie_agent.sim.prediction.frontend.native_norm_builders import uses_gemma_swigluoai_norm
from mindie_agent.sim.prediction.frontend.partial_attention_builders import (
    _collective_node_logical,
    _gemm_node_logical,
    _logical_role,
    _vector_node_logical,
)
from mindie_agent.sim.prediction.fusion_regions import (
    node_matrix_shape,
    node_primary_dtype,
    node_primary_shape,
)
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.prediction.values.rewrite import set_input_ports_logical
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.tensors import TensorLayout

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

_QK_STATISTICS_PER_ROW = 2
_GEMMA_NORM = cann_symbols.GemmaRmsNorm.removeprefix(cann_symbols.CANN_CALL_NAMESPACE)
_GEMMA_NORM_DTYPES = frozenset({"bf16", "fp16", "fp32"})
_GEMMA_NORM_SOURCE = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="f76408ca5744871adfe43a15a31a458d973b45fd",
    relative_path="vllm_ascend/ops/layernorm.py",
    source_sha256="9e4ec2c9700a269e176439046c32a5234edb2d0324ef0dd31a34a77b3709db65",
).to_declaration("AscendGemmaRMSNorm.forward_oot")
_MINIMAX_SPARSE_PREPARE = TRITON_QK_NORM_ROPE_CACHE_ABI
_MINIMAX_SPARSE_PREPARE_MAX_ROWS = 262144
_MINIMAX_SPARSE_HEAD_DIM = 128
_MINIMAX_SPARSE_PREPARE_SOURCE = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="f76408ca5744871adfe43a15a31a458d973b45fd",
    relative_path="vllm_ascend/ops/triton/msa/minimax_qknorm_rope_cache.py",
    source_sha256="4eb04eab6f9aef96d9b4bf28f443d424fe8eda6d3056584e8a88718485d46c70",
).to_declaration(_MINIMAX_SPARSE_PREPARE)


def _with_input_views_logical(node: LogicalOpNode, views: Mapping[str, TensorLayout]) -> LogicalOpNode:
    return replace(
        node,
        ports=replace(
            node.ports,
            tensor_inputs=tuple(
                TensorGeometry(
                    PortName(name), shape=Slot.of(layout.shape),
                    layout=Slot.of(TensorLayoutDeclaration(
                        shape=Slot.of(layout.shape), strides=layout.strides,
                        storage_shape=Slot.of(layout.storage_shape), offset=layout.offset,
                    )),
                )
                for name, layout in views.items()
            ),
        ),
    )


def _with_norm_view_logical(
    node: LogicalOpNode, name: str, layout: TensorLayout, width: int,
) -> LogicalOpNode:
    node = _with_input_views_logical(node, {name: layout})
    return replace(
        node,
        execution=replace(
            node.execution,
            pointwise=replace(
                node.execution.pointwise, reduction_width=Slot.of(width), norm_has_weight=Slot.of(True),
            ),
        ),
    )


def _declare_gemma_rmsnorm_logical(
    node: LogicalOpNode, *, rows: int, width: int, gamma_dtype: str,
) -> LogicalOpNode:
    """Attach GemmaRmsNorm native ABI declaration directly onto ``LogicalOpNode``."""
    out_dt = node_primary_dtype(node).value
    if out_dt != gamma_dtype or out_dt not in _GEMMA_NORM_DTYPES:
        return node
    dtype = Slot.of(DTypeCode(out_dt))
    shape = Slot.of((rows, width))
    call = NativeCallDeclaration(
        abi_id=Slot.of(cann_symbols.GemmaRmsNorm), source=Slot.of(_GEMMA_NORM_SOURCE),
        native_kinds=(_GEMMA_NORM,),
        inputs=(
            TensorGeometry(PortName("x"), dtype=dtype, shape=shape),
            TensorGeometry(PortName("gamma"), dtype=dtype, shape=Slot.of((width,))),
        ),
        outputs=(
            TensorGeometry(PortName("y"), dtype=dtype, shape=shape),
            TensorGeometry(PortName("rstd"), dtype=Slot.of(DTypeCode.FP32), shape=Slot.of((rows, 1))),
        ),
    )
    return replace(
        node,
        execution=replace(
            node.execution,
            lowering=replace(
                node.execution.lowering, native_implementation=Slot.of(call),
                native_kind=Slot.of(SymbolName(_GEMMA_NORM)),
                rms_norm_source_class=Slot.of("GemmaRMSNorm"),
            ),
        ),
    )


def _apply_text_rotary_logical(
    node: LogicalOpNode, rotary_width: int, *, fused: bool,
) -> LogicalOpNode:
    """Attach ordinary text RoPE semantics and standalone Triton lowering on ``LogicalOpNode``."""
    updated = replace(
        node,
        semantics=Slot.of(RotaryPositionalSemantics(
            "neox_1d", rotary_width, (), "cached_cos_sin_index",
        )),
    )
    if fused:
        return updated
    return replace(
        updated,
        execution=replace(
            updated.execution,
            lowering=replace(
                updated.execution.lowering,
                kernel=Slot.of(SymbolName("_triton_rope")),
                native_kind=Slot.of(SymbolName("_triton_rope")),
            ),
        ),
    )


def _lower_gqa_dcp_query_logical(
    nodes: list[LogicalOpNode], *, query_producer: str, views: Sequence[RequestView], parallel: ParallelSpec,
    prefix: str, stage: int, plan: LayerPlan, requests: tuple[str, ...], mode: str, model: ModelSpec,
    heads: int, width: int, padded_tokens: int, layer_dcp: int, cacheless: bool, pcp_factor: int,
    tp_gather: int, dp_width: int, cohort_dec_views: Sequence[RequestView],
    peer_dec_rows: Sequence[int] | None, local_dp_pos: int, idle_dcp_owner: bool,
) -> tuple[str, int]:
    """Emit PCP/DCP query exchange nodes natively as ``LogicalOpNode``."""
    has_decode_dcp = layer_dcp > 1 and (any(v.phase != "prefill" for v in views) or (dp_width > 1 and bool(cohort_dec_views)))
    has_chunked_pf_dcp = layer_dcp > 1 and not cacheless and any(v.phase == "prefill" and v.context > 0 for v in views)
    dcp_query_producer, dcp_heads = query_producer, heads
    chunked_pf_only, gathered_prefill_rows = has_chunked_pf_dcp and not has_decode_dcp, 0
    if has_chunked_pf_dcp and parallel.pcp > 1:
        pf_only_views = tuple(v for v in views if v.phase == "prefill")
        pcp_q_local, pf_global_q = pcp_uniform_peer_rows(pf_only_views, parallel.pcp, local_rows=0)
        query_width = heads * width
        q_row_bytes = query_width * dtype_bytes(model.activation_dtype)
        builder = LogicalGraphBuilder(prefix=prefix, layer_idx=plan.index, role=_logical_role(mode), stage=stage, requests=requests)
        local_query = builder.input("query", (pcp_q_local, query_width), parse_dtype_code(model.activation_dtype), producer=NodeId(query_producer), port=PortName("query"))
        builder.collective(local_query, kind="allgather", axis="pcp", group_size=parallel.pcp, dim=0, name="pcp_query_allgather", stream=CP_CHUNKED_PREFILL_STREAM)
        (pcp_q_ag,) = builder.emit_logical_nodes()
        pcp_q_ag = replace(pcp_q_ag, sharding=replace(pcp_q_ag.sharding, sequence_parallel=Slot.of(SequenceParallelDeclaration(True))))
        nodes.append(pcp_q_ag)
        restore_node = emit_pcp_restore_unpermute_logical(
            prefix=prefix, name="pcp_query_restore", stage=stage, layer=plan.index, requests=requests,
            mode=mode, dep=pcp_q_ag.op_id, global_rows=pf_global_q, row_bytes=q_row_bytes,
            dtype=model.activation_dtype, stream=CP_CHUNKED_PREFILL_STREAM,
        )
        if restore_node is not None:
            nodes.append(restore_node)
            dcp_query_producer = restore_node.op_id
        else:
            dcp_query_producer = pcp_q_ag.op_id
        if chunked_pf_only:
            gathered_prefill_rows = pf_global_q
    if (has_decode_dcp or has_chunked_pf_dcp) and (tp_gather > 1 or dp_width > 1):
        gather_nodes, dcp_query_producer, dcp_heads, _ = emit_dcp_query_gather_logical(
            prefix=prefix, stage=stage, layer=plan.index, requests=requests, mode=mode,
            deps=(dcp_query_producer,), rows=(0 if idle_dcp_owner else max(1, gathered_prefill_rows or padded_tokens)),
            local_heads=heads, head_width=width, act_dtype=model.activation_dtype, tp_gather=tp_gather,
            dp_width=dp_width, pack_inputs=False, stream=CP_CHUNKED_PREFILL_STREAM if chunked_pf_only else "",
            peer_rows=(peer_dec_rows if (dp_width > 1 and has_decode_dcp) else None),
            local_dp_pos=local_dp_pos, pcp_factor=pcp_factor,
        )
        nodes.extend(gather_nodes)
    return dcp_query_producer, dcp_heads


def _has_value_norm(plan: LayerPlan, model: ModelSpec) -> bool:
    if plan.v_norm:
        return True
    for key, value in reversed(model.catalog_facts):
        if key == "normalization":
            return isinstance(value, Mapping) and bool(value.get("v_norm"))
    return False


def _full_hidden_qk_norm(model: ModelSpec) -> bool:
    return model.fact_qk_norm_scope == "full_hidden"


def _text_qk_rope_fx(runtime: Software | None) -> bool:
    return runtime is not None and "qkv_norm_rope" in runtime.lowering_passes


def _emit_ordinary_qk_norm_logical(
    prefix: str, plan: LayerPlan, stage: int, ready: str, model: ModelSpec, mode: str,
    requests: tuple[str, ...], width: int, shared: bool, split_views: Mapping[str, TensorLayout],
    *, materialize: bool, force_slice: bool = False, gemma: bool = False,
) -> tuple[list[LogicalOpNode], tuple[str, ...]]:
    """Emit Q and K normalization ``LogicalOpNode``s with affine view realizations."""
    emitted: list[LogicalOpNode] = []
    normalized: list[str] = []
    for port, suffix in (("query", "q"), ("key", "k")):
        layout = split_views[port]
        if port == "key" and (shared or not layout.elements):
            continue
        realizations = (
            _qkv_affine_realization(
                ready=ready, port=port, suffix=suffix, prefix=prefix, layout=layout,
                dtype=model.activation_dtype, stage=stage, layer=plan.index,
                requests=requests, role=_logical_role(mode), force_slice=force_slice,
            )
            if materialize else ()
        )
        node = _vector_node_logical(
            op_id=f"{prefix}.{suffix}_norm", deps=(ready,), stage=stage, layer=plan.index,
            requests=requests, phase=mode, family="rmsnorm", dtype=model.activation_dtype,
            shape=layout.shape, quant_role="norm",
            ports=OpPortContract(affine_realizations=realizations),
            execution=OpExecutionContract(
                lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("RmsNorm")) if materialize else EMPTY_SLOT),
                pointwise=OpPointwiseContract(
                    norm_eps=Slot.of(model.norm_eps),
                    norm_weight_offset=Slot.of(1.0) if gemma else EMPTY_SLOT,
                ),
            ),
            semantics=Slot.of(NormPointwiseSemantics(
                op_kind="rmsnorm", eps=Slot.of(model.norm_eps), gamma_offset=float(gemma),
                has_weight=True, has_norm_bias=False, residual_order="none", gated_norm_order="none",
                variance_reduction=EMPTY_SLOT, activation=ActivationScalarSpec("none"), cast_spec=EMPTY_SLOT,
            )),
        )
        if gemma:
            node = _declare_gemma_rmsnorm_logical(
                node, rows=layout.elements // width, width=width, gamma_dtype=model.activation_dtype,
            )
        emitted.append(_with_norm_view_logical(node, port, layout, width))
        normalized.append(node.op_id)
    return emitted, tuple(normalized)


def _emit_full_hidden_qk_stats_logical(
    qkv: LogicalOpNode, *, prefix: str, model: ModelSpec, views: Mapping[str, TensorLayout], tp: int,
    phase: str,
) -> tuple[list[LogicalOpNode], str]:
    """Emit split-QKV local QK variance statistics and TP allreduce as pure ``LogicalOpNode``."""
    tokens = node_matrix_shape(qkv)[0]
    stat_shape = (tokens, _QK_STATISTICS_PER_ROW)
    stats = _vector_node_logical(
        op_id=prefix + ".qk_local_stats", deps=(qkv.op_id,), stage=qkv.stage, layer=qkv.layer_idx,
        requests=qkv.requests, phase=phase, family="elementwise", dtype="fp32", shape=stat_shape,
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
    reduction = _collective_node_logical(
        op_id=prefix + ".qk_stats_allreduce", deps=(stats.op_id,), stage=qkv.stage, layer=qkv.layer_idx,
        requests=qkv.requests, phase=phase, kind="allreduce", axis="tp", group_size=tp,
        in_dims=stat_shape, dtype="fp32", steps=Slot.of(2 * (tp - 1)),
    )
    return [stats, reduction], reduction.op_id


def _gqa_projections_logical(
    prefix: str, plan: LayerPlan, stage: int, deps: str, model: ModelSpec, quant: QuantSpec,
    mode: str, padded_tokens: int, requests: tuple[str, ...], heads: int,
    projected_kv_heads: int, projection_planes: int, width: int, shared: bool, gate_separate: bool,
    *, runtime: Software | None = None,
) -> tuple[
    list[LogicalOpNode], LogicalOpNode, LogicalOpNode, str | None,
    dict[str, TensorLayout], list[LogicalOpNode], LogicalOpNode | None,
]:
    """Build QKV, gate, QK/V norm, and RoPE nodes natively in SSA ``LogicalOpNode`` IR."""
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
    qkv = _gemm_node_logical(
        op_id=prefix + ".qkv", deps=(deps,), stage=stage, layer=plan.index,
        requests=requests, m=padded_tokens, n=total_n, k=model.hidden_size,
        quant=quant, category="attn.qkv", phase=mode, family="qkv_projection",
        ports=OpPortContract(packed_projection_slices=tuple(packed_slices)),
        execution=OpExecutionContract(
            attention=OpAttentionContract(k_eq_v_runtime_cloned_v=Slot.of(True) if plan.k_eq_v else EMPTY_SLOT),
            pointwise=OpPointwiseContract(bias=Slot.of(True) if plan.architecture == GQA_WITH_QKV_BIAS else EMPTY_SLOT),
        ),
    )
    nodes: list[LogicalOpNode] = [qkv]
    ready = qkv.op_id
    separate_gate: str | None = None
    if gate_separate:
        gate_width = (
            heads
            if (plan.q_output_gate_kind if plan is not None else "elementwise") == "headwise"
            else heads * v_width
        )
        gate_proj = _gemm_node_logical(
            op_id=prefix + ".g_proj", deps=(deps,), stage=stage, layer=plan.index,
            requests=requests, m=padded_tokens, n=gate_width, k=model.hidden_size,
            quant=quant, category="attn.gate", phase=mode, family="gate_projection",
        )
        gate_sigmoid = _vector_node_logical(
            op_id=prefix + ".g_sigmoid", deps=(gate_proj.op_id,), stage=stage, layer=plan.index,
            requests=requests, phase=mode, family="sigmoid", dtype=model.activation_dtype,
            shape=(padded_tokens, gate_width),
        )
        nodes.extend((gate_proj, gate_sigmoid))
        separate_gate = gate_sigmoid.op_id
    split_views: dict[str, TensorLayout] = {}
    split_copies: list[LogicalOpNode] = []
    normalized: LogicalOpNode | None = None
    local_stats: LogicalOpNode | None = None
    has_v_norm = _has_value_norm(plan, model)
    full_hidden_norm = plan.qk_norm and not shared and _full_hidden_qk_norm(model)
    gemma_qk = uses_gemma_swigluoai_norm(model, plan)
    text_fx = not (has_v_norm or full_hidden_norm or gemma_qk) and _text_qk_rope_fx(runtime)
    mrope_active = not (has_v_norm or full_hidden_norm or gemma_qk) and uses_mrope_qkv_kernel(model, plan)
    rope_deps: tuple[str, ...] = (ready,)
    if plan.qk_norm:
        split_views = _qkv_views(
            padded_tokens, heads, projected_kv_heads, width,
            plan.q_output_gate and not gate_separate, False, v_width=v_width,
            gate_width=(1 if (plan.q_output_gate_kind if plan is not None else "elementwise") == "headwise" else width),
        )
        if full_hidden_norm:
            statistics, reduced = _emit_full_hidden_qk_stats_logical(
                qkv, prefix=prefix, model=model, views=split_views, tp=plan.num_heads // heads, phase=mode,
            )
            nodes.extend(statistics)
            local_stats = statistics[0]
            split_copies = [local_stats]
            local = local_stats.op_id
            rope_deps = (local,) if local == reduced else (local, reduced)
        elif mrope_active:
            normalized = _vector_node_logical(
                op_id=prefix + ".qk_norm", deps=(ready,), stage=stage, layer=plan.index,
                requests=requests, phase=mode, family="rmsnorm", dtype=model.activation_dtype,
                shape=(padded_tokens, heads + projected_kv_heads, width), quant_role="norm",
            )
            normalized = _with_input_views_logical(normalized, {
                name: split_views[name]
                for name in (("query",) if shared else ("query", "key"))
            })
            nodes.append(normalized)
            rope_deps = (normalized.op_id,)
            split_copies = [
                _materialize_qkv_output_logical(qkv, split_views[name], name, model.activation_dtype)
                for name in ("value", "gate")
                if name in split_views and (name != "value" or not shared)
            ]
            nodes.extend(split_copies)
        else:
            norm_nodes, rope_deps = _emit_ordinary_qk_norm_logical(
                prefix, plan, stage, ready, model, mode, requests, width, shared, split_views,
                materialize=not text_fx, force_slice=has_v_norm, gemma=gemma_qk,
            )
            nodes.extend(norm_nodes)
    if has_v_norm and not shared and projected_kv_heads > 0:
        if not split_views:
            split_views = _qkv_views(padded_tokens, heads, projected_kv_heads, width, False, v_width=v_width)
        value_view = split_views["value"]
        v_realizations = _qkv_affine_realization(
            ready=qkv.op_id, port="value", suffix="v", prefix=prefix, layout=value_view,
            dtype=model.activation_dtype, stage=stage, layer=plan.index,
            requests=requests, role=_logical_role(mode), force_slice=True,
        )
        v_norm = _vector_node_logical(
            op_id=prefix + ".v_norm", deps=(qkv.op_id,), stage=stage, layer=plan.index,
            requests=requests, phase=mode, family="rmsnorm", dtype=model.activation_dtype,
            shape=(padded_tokens, projected_kv_heads, v_width), quant_role="norm",
            ports=OpPortContract(affine_realizations=v_realizations),
            execution=OpExecutionContract(
                lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("RmsNorm"))),
                pointwise=OpPointwiseContract(reduction_width=Slot.of(v_width), norm_has_weight=Slot.of(False)),
            ),
        )
        split_copies = [v_norm, *split_copies]
    rotary_width = (plan.qk_rope_head_dim if plan.qk_rope_head_dim or plan.qk_nope_head_dim else width)
    rope = _vector_node_logical(
        op_id=prefix + ".rope", deps=rope_deps, stage=stage, layer=plan.index,
        requests=requests, phase=mode, family="rotary", dtype=model.activation_dtype,
        shape=(padded_tokens, heads + projected_kv_heads, rotary_width),
        execution=OpExecutionContract(
            attention=OpAttentionContract(rotary_dim=Slot.of(rotary_width), head_dim=Slot.of(width)),
            lowering=OpLoweringContract(mode=Slot.of("unchanged_view")),
        ),
    )
    if not mrope_active:
        rope = _apply_text_rotary_logical(rope, rotary_width, fused=text_fx or full_hidden_norm)
        if gemma_qk and rotary_width < width:
            rope = replace(rope, execution=replace(rope.execution, lowering=replace(
                rope.execution.lowering, native_kind=Slot.of(SymbolName("_triton_rope")),
            )))
    elif mode.startswith("draft") and not plan.q_output_gate:
        rope = _apply_text_rotary_logical(rope, rotary_width, fused=False)
    if local_stats is not None:
        rope = replace(
            rope, semantic_kind="elementwise",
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
        rope = set_input_ports_logical(rope, (
            {"op": local_stats.op_id, "output": "query"},
            {"op": local_stats.op_id, "output": "key"},
            {"op": rope_deps[-1], "output": "output"},
        ))
    return nodes, qkv, rope, separate_gate, split_views, split_copies, normalized


def _declare_minimax_sparse_prepare_logical(
    nodes: list[LogicalOpNode], prefix: str, rope: LogicalOpNode, qkv: LogicalOpNode, plan: LayerPlan,
    views: Mapping[str, TensorLayout], arch_family: str,
) -> LogicalOpNode:
    """Contract Q/K norm into the sparse prepare kernel directly on ``LogicalOpNode``."""
    rows, packed_width, _ = node_matrix_shape(qkv)[:3]
    rotary_width = rope.execution.attention.rotary_dim.value_or(0)
    if (arch_family not in {"A3", "A5"} or not plan.qk_norm or plan.q_output_gate
            or plan.index_dim != plan.head_dim or plan.head_dim != _MINIMAX_SPARSE_HEAD_DIM
            or not (0 < rows <= _MINIMAX_SPARSE_PREPARE_MAX_ROWS and 0 < rotary_width <= plan.head_dim and rotary_width % 2 == 0)
            or qkv.quant.output_format != Slot.of(DTypeCode.BF16)):
        return rope
    cache = next((node for node in nodes if node.op_id == prefix + ".cache"), None)
    index = next((node for node in nodes if node.op_id == prefix + ".index_store"), None)
    if cache is None or index is None or node_primary_dtype(index) != DTypeCode.BF16:
        return rope
    cache_ports = cache.ports.kv_ports
    if len(cache_ports) != 2 or any(port.dtype != DTypeCode.BF16 for port in cache_ports):
        return rope

    def tensor(role: str, shape: tuple[int, ...], dtype: DTypeCode = DTypeCode.BF16) -> TensorGeometry:
        return TensorGeometry(PortName(role), dtype=Slot.of(dtype), shape=Slot.of(shape))

    cache_rows = node_primary_shape(cache)[0]
    call = NativeCallDeclaration(
        abi_id=Slot.of(_MINIMAX_SPARSE_PREPARE), source=Slot.of(_MINIMAX_SPARSE_PREPARE_SOURCE),
        native_kinds=(_MINIMAX_SPARSE_PREPARE,), query_rows=Slot.of(rows),
        inputs=(
            replace(tensor("packed", (rows, packed_width)), producer=Slot.of(NodeId(qkv.op_id))),
            tensor("cos_sin", (rows, rotary_width)), tensor("positions", (rows,), DTypeCode.INT64),
            tensor("q_weight", (plan.head_dim,)), tensor("k_weight", (plan.head_dim,)),
        ),
        outputs=(
            tensor("query", views["query"].shape),
            *(tensor(f"{p.port.value}_cache", (cache_rows, p.heads, p.width)) for p in cache_ports),
        ),
    )
    absorbed = tuple(
        node for node in nodes
        if node.op_id in {prefix + ".q_norm", prefix + ".k_norm", cache.op_id, index.op_id}
    )
    absorbed_ids = {node.op_id for node in absorbed}
    index_pos = nodes.index(index)
    if any(d in {rope.op_id, cache.op_id} for node in nodes[:index_pos] if node.op_id not in absorbed_ids for d in node.data_deps):
        return rope
    rope_deps = tuple(dict.fromkeys((qkv.op_id, *(d for d in index.data_deps if d not in absorbed_ids)), True))
    fused_rope = replace(
        rope, data_deps=rope_deps,
        execution=replace(rope.execution, lowering=replace(
            rope.execution.lowering, kernel=Slot.of(SymbolName(_MINIMAX_SPARSE_PREPARE)),
            native_implementation=Slot.of(call), native_kind=Slot.of(SymbolName(_MINIMAX_SPARSE_PREPARE)),
        )),
    )
    skip_ids = (absorbed_ids - {index.op_id}) | {rope.op_id}
    nodes[:] = [
        fused_rope if node.op_id == index.op_id else (
            replace(node, data_deps=tuple(dict.fromkeys((rope.op_id if d in absorbed_ids else d for d in node.data_deps), True)))
            if any(d in absorbed_ids for d in node.data_deps) else node
        )
        for node in nodes if node.op_id not in skip_ids
    ]
    return fused_rope


def _pack_mixed_msa_index_projection_logical(
    nodes: list[LogicalOpNode], prefix: str, qkv: LogicalOpNode, quant: QuantSpec, phase: str,
) -> LogicalOpNode:
    """Fuse same-precision index Q/K into QKV or pack mixed-precision index Q/K on ``LogicalOpNode``."""
    by_id = {node.op_id: position for position, node in enumerate(nodes)}
    query_position, key_position = by_id.get(prefix + ".index_wq"), by_id.get(prefix + ".index_wk")
    if query_position is None or key_position is None:
        return qkv
    query, key = nodes[query_position], nodes[key_position]
    rows, query_width, hidden = node_matrix_shape(query)[:3]
    _, key_width, _ = node_matrix_shape(key)[:3]
    q_sig, k_sig = query.quant.precision_abi_signature, key.quant.precision_abi_signature
    if not q_sig.present or q_sig != k_sig:
        return qkv
    qkv_position = by_id.get(qkv.op_id)
    qkv_m, qkv_n, qkv_k = node_matrix_shape(qkv)[:3]
    same_qkv = (
        qkv_position is not None and qkv.quant.precision_abi_signature.present
        and q_sig == qkv.quant.precision_abi_signature
        and query.data_deps == qkv.data_deps == key.data_deps and query.stage == qkv.stage == key.stage
        and rows == qkv_m and hidden == qkv_k
    )
    if same_qkv:
        assert qkv_position is not None
        base_width, total_width = qkv_n, qkv_n + query_width + key_width
        packed = _gemm_node_logical(
            op_id=qkv.op_id, deps=qkv.data_deps, stage=qkv.stage, layer=qkv.layer_idx, requests=qkv.requests,
            m=rows, n=total_width, k=hidden, quant=quant, category="attn.qkv", phase=phase,
            family=qkv.semantic_kind, execution=qkv.execution,
            ports=OpPortContract(packed_projection_slices=(
                *qkv.ports.packed_projection_slices,
                PackedProjectionSlice(PortName("index_query"), IntSpan(0, rows), IntSpan(base_width, base_width + query_width)),
                PackedProjectionSlice(PortName("index_key"), IntSpan(0, rows), IntSpan(base_width + query_width, total_width)),
            )),
        )
        offsets = ((query_position, query, query_width, base_width), (key_position, key, key_width, base_width + query_width))
        result_qkv = packed
        nodes[qkv_position] = packed
    elif rows == 1:
        total_width = query_width + key_width
        packed = _gemm_node_logical(
            op_id=prefix + ".index_qk", deps=query.data_deps, stage=query.stage, layer=query.layer_idx,
            requests=query.requests, m=rows, n=total_width, k=hidden, quant=quant,
            category="indexer", phase=phase, family="index_projection",
            ports=OpPortContract(packed_projection_slices=(
                PackedProjectionSlice(PortName("index_query"), IntSpan(0, rows), IntSpan(0, query_width)),
                PackedProjectionSlice(PortName("index_key"), IntSpan(0, rows), IntSpan(query_width, total_width)),
            )),
        )
        offsets = ((query_position, query, query_width, 0), (key_position, key, key_width, query_width))
        result_qkv = qkv
    else:
        return qkv
    dtype = packed.quant.output_format.text_or(node_primary_dtype(packed).value)
    for position, source, columns, offset in offsets:
        shape = (rows, columns)
        layout = TensorLayoutDeclaration(
            shape=Slot.of(shape), storage_shape=Slot.of((rows, total_width)),
            strides=(total_width, 1), offset=offset,
        )
        nodes[position] = _vector_node_logical(
            op_id=source.op_id, deps=(packed.op_id,), stage=source.stage, layer=source.layer_idx,
            requests=source.requests, phase=phase, family="tensor_view", dtype=dtype, shape=shape,
            quant_role="view",
            ports=OpPortContract(
                alias_of=Slot.of(NodeId(packed.op_id)), materialized=Slot.of(False),
                source_layout=Slot.of(layout), output_layout=Slot.of(layout),
            ),
        )
    if not same_qkv:
        nodes.insert(min(query_position, key_position), packed)
    return result_qkv


def _gqa_output_logical(
    nodes: list[LogicalOpNode], attention: Sequence[str], prefix: str, separate_gate: str | None, stage: int,
    plan: LayerPlan, requests: tuple[str, ...], padded_tokens: int, heads: int, width: int,
    model: ModelSpec, mode: str, split_copies: Sequence[LogicalOpNode], qkv: LogicalOpNode, quant: QuantSpec,
    parallel: ParallelSpec, shared: bool, normalized: LogicalOpNode | None, rope: LogicalOpNode,
    split_views: Mapping[str, TensorLayout], gate_separate: bool, *, views: Sequence[RequestView] = (),
    runtime: Software | None = None, deps: str = "", qsa_dispatch: bool = False, arch_family: str = "",
) -> str:
    """Emit GQA output gating, O-projection, TP/PCP reductions, and norm/RoPE group declarations on ``LogicalOpNode``."""
    if is_block_msa_indexer(plan):
        qkv = _pack_mixed_msa_index_projection_logical(nodes, prefix, qkv, quant, mode)
        if uses_gemma_swigluoai_norm(model, plan) and not shared and layer_dcp_degree(plan, parallel) == 1 and parallel.pcp == 1:
            rope = _declare_minimax_sparse_prepare_logical(nodes, prefix, rope, qkv, plan, split_views, arch_family)
    v_width = int((plan.v_head_dim if plan is not None else 0) or width)
    if split_copies and split_copies[0].semantic_kind == "rmsnorm":
        offset = nodes.index(rope) + 1
        nodes.insert(offset, split_copies[0])
    if len(attention) == 1:
        for index in range(len(nodes) - 1, -1, -1):
            producer = nodes[index]
            if producer.op_id != attention[0] or producer.semantic_kind != "attention":
                continue
            active = producer.execution.attention.query_rows.value_or(padded_tokens)
            view = producer.execution.attention.attention_tensor_view
            if active < padded_tokens and (not view.present or view.value.query_layout.value_or("TND") == "TND"):
                layout = TensorLayout.contiguous((padded_tokens, heads, v_width)).narrow(0, 0, active)
                nodes[index] = replace(producer, ports=replace(producer.ports, output_layout=Slot.of(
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
    gate_shape = (padded_tokens, heads * v_width)
    is_headwise_gate = (plan.q_output_gate_kind if plan is not None else "elementwise") == "headwise"
    mul_lowering = OpLoweringContract(
        aclnn_symbol=Slot.of(SymbolName(cann_symbols.Mul)), native_kinds=(SymbolName("Mul"),),
    )
    if gate_separate:
        if TYPE_CHECKING:
            assert separate_gate is not None
        act_code = DTypeCode(model.activation_dtype)
        mul_shape = (padded_tokens, heads, v_width) if is_headwise_gate else gate_shape
        gate_in_shape = (padded_tokens, heads, 1) if is_headwise_gate else gate_shape
        sep_call = NativeCallDeclaration(
            abi_id=Slot.of(cann_symbols.Mul), native_kinds=("Mul",),
            inputs=(TensorGeometry(PortName("x1"), Slot.of(act_code), Slot.of(mul_shape)),
                    TensorGeometry(PortName("x2"), Slot.of(act_code), Slot.of(gate_in_shape))),
            outputs=(TensorGeometry(PortName("y"), Slot.of(act_code), Slot.of(mul_shape)),),
        )
        gate = _vector_node_logical(
            op_id=prefix + ".output_gate", deps=(*attention, separate_gate),
            stage=stage, layer=plan.index, requests=requests, phase=mode,
            family="multiply", dtype=model.activation_dtype, shape=gate_shape,
            ports=OpPortContract(input_tensor_count=Slot.of(2)),
            execution=OpExecutionContract(
                operands=partitions, lowering=replace(mul_lowering, native_implementation=Slot.of(sep_call)),
            ),
        )
        nodes.append(gate)
        attention = [gate.op_id]
    elif plan.q_output_gate:
        gate_ready = next((
            node.op_id for node in split_copies
            if node.ports.source_output.present and node.ports.source_output.value.value == "gate"
        ), qkv.op_id)
        external = not is_headwise_gate and width == v_width
        if external:
            sigmoid = _vector_node_logical(
                op_id=prefix + ".output_gate_sigmoid", deps=(gate_ready,), stage=stage, layer=plan.index,
                requests=requests, phase=mode, family="sigmoid", dtype=model.activation_dtype, shape=gate_shape,
                execution=OpExecutionContract(lowering=OpLoweringContract(
                    aclnn_symbol=Slot.of(SymbolName(cann_symbols.Sigmoid)), native_kinds=(SymbolName("Sigmoid"),),
                )),
            )
            nodes.append(sigmoid)
            gate_ready = sigmoid.op_id
        gate = _vector_node_logical(
            op_id=prefix + ".output_gate", deps=(*attention, gate_ready),
            stage=stage, layer=plan.index, requests=requests, phase=mode,
            family="multiply" if external else "elementwise", dtype=model.activation_dtype, shape=gate_shape,
            ports=OpPortContract(input_tensor_count=Slot.of(2)),
            execution=OpExecutionContract(operands=partitions, lowering=mul_lowering if external else OpLoweringContract()),
        )
        nodes.append(gate)
        attention = [gate.op_id]
    if gate_separate or plan.q_output_gate:
        partitions = EMPTY_SLOT
    pcp_shard_o = parallel.pcp > 1 and pcp_o_proj_weight_sharding_enabled(runtime)
    pcp_is_prefill = any(v.phase == "prefill" for v in views)
    o_full_width = o_in_width = heads * v_width
    o_rows = padded_tokens
    if pcp_shard_o:
        if pcp_is_prefill:
            w_bytes = float(quant.matrix_bytes(model.hidden_size, o_full_width, "attn.o"))
            wg_node = emit_pcp_o_proj_weight_allgather_logical(
                prefix=prefix, stage=stage, layer=plan.index, requests=requests, mode=mode,
                deps=(deps,) if deps else tuple(attention), weight_bytes=w_bytes, pcp=parallel.pcp,
                weight_dtype=model.activation_dtype,
            )
            nodes.append(wg_node)
            attention = [*attention, wg_node.op_id]
        else:
            o_in_width = max(1, math.ceil(o_full_width / parallel.pcp))
            if parallel.pcp_shard_decode_requests:
                o_rows = padded_tokens * parallel.pcp
                ag = _collective_node_logical(
                    op_id=prefix + ".pcp_o_proj_token_allgather", deps=tuple(attention), stage=stage,
                    layer=plan.index, requests=requests, phase=mode, kind="allgather", axis="pcp",
                    group_size=parallel.pcp, in_dims=(padded_tokens, o_full_width), dtype=model.activation_dtype,
                )
                nodes.append(ag)
                attention = [ag.op_id]
    output = _gemm_node_logical(
        op_id=prefix + ".output", deps=tuple(attention), stage=stage, layer=plan.index, requests=requests,
        m=o_rows, n=model.hidden_size, k=o_in_width, quant=quant, category="attn.o", phase=mode,
        family="output_projection", execution=OpExecutionContract(operands=partitions),
    )
    nodes.append(output)
    last = output.op_id
    if pcp_shard_o and not pcp_is_prefill:
        if parallel.pcp_shard_decode_requests:
            rs = _collective_node_logical(
                op_id=prefix + ".pcp_o_proj_reduce_scatter", deps=(last,), stage=stage, layer=plan.index,
                requests=requests, phase=mode, kind="reduce_scatter", axis="pcp", group_size=parallel.pcp,
                in_dims=(o_rows, model.hidden_size), dtype=model.activation_dtype,
            )
            nodes.append(rs)
            last = rs.op_id
        else:
            ar = _collective_node_logical(
                op_id=prefix + ".pcp_o_proj_allreduce", deps=(last,), stage=stage, layer=plan.index,
                requests=requests, phase=mode, kind="allreduce", axis="pcp", group_size=parallel.pcp,
                in_dims=(padded_tokens, model.hidden_size), dtype=model.activation_dtype,
            )
            nodes.append(ar)
            last = ar.op_id
    if parallel.tp > 1:
        reduction = _collective_node_logical(
            op_id=f"{prefix}.tp_attn", deps=(last,), stage=stage, layer=plan.index, requests=requests,
            phase=mode, kind="allreduce", axis="tp", group_size=parallel.tp,
            in_dims=(padded_tokens, model.hidden_size), dtype=model.activation_dtype,
            steps=Slot.of(2 * (parallel.tp - 1)),
        )
        nodes.append(reduction)
        last = reduction.op_id
    if plan.qk_norm and normalized is not None and not shared and not plan.k_eq_v and uses_mrope_qkv_kernel(model, plan):
        _declare_qkv_norm_rope_logical(nodes, qkv, normalized, rope, split_copies, split_views)
    elif (plan.qk_norm and normalized is None and not shared and not plan.k_eq_v and split_views
          and not _has_value_norm(plan, model) and not _full_hidden_qk_norm(model)
          and not uses_gemma_swigluoai_norm(model, plan) and _text_qk_rope_fx(runtime)):
        norm_ids = tuple(n.op_id for n in nodes if n.op_id in (prefix + ".q_norm", prefix + ".k_norm"))
        if norm_ids:
            _declare_ordinary_qk_norm_rope_logical(nodes, qkv, norm_ids, rope, split_views)
    return last


OUTPUT_GATE_OPS_PER_ELEMENT = 5
RMS_NORM_OPS_PER_ELEMENT = 5
ROTARY_OPS_PER_ELEMENT = 6
GATE_SIGMOID_OPS_PER_ELEMENT = 4
GATE_APPLY_OPS_PER_ELEMENT = 1
