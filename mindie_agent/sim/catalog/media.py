# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Vision tower, merge/aligner and media-token expansion for catalog models.

[Role]
  Lower every declared vision block plus patch embedding, merge and projector,
  and convert image/video geometry into explicit pre-merge patch tokens and
  post-merge text positions.

[Invariants]
  * Request ``media_tokens`` denotes post-merge text positions; pre-merge patch
    tokens are derived from the declared merge/downsample area.
  * A processed grid supplied in runtime metadata is used when present; raw
    pixels without processor semantics stay visible as an explicit limitation.
  * Text-only requests skip the entire tower (no zero-duration media nodes).
  * Every vision layer contributes QKV, QK/PV, output projection, MLP and
    normalization work; merge/projector layers are actual dependent work.
  * Media positions change the text sequence/cache lengths through the
    orchestrator, not only metadata.

[Timeouts & Locks]
  Pure arithmetic bounded by vision layers; no I/O or locks.

[Side-Effect Policy]
  No filesystem/network/global mutation.
"""
from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import replace
from itertools import groupby

from mindie_agent.sim.catalog.ops import (
    comm_logical,
    dtype_code,
    gemm_logical,
    logical_role,
    tensor_spec,
    vector_logical,
)
from mindie_agent.sim.catalog.projection_roles import tag_parameter_node
from mindie_agent.sim.catalog.vision import image_patch_grids
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import PortName
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    OpPortContract,
    OpShardingContract,
)
from mindie_agent.sim.ir.op_domain_contracts import LogicalOpAttributes, TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import (
    EMPTY_OP_EXECUTION_CONTRACT,
    OpAttentionContract,
    OpExecutionContract,
    OpFusionContract,
    OpLoweringContract,
    OpPointwiseContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE, OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import ModelingError, align_up
from mindie_agent.sim.schema.model import ModelSpec, WorkloadSpec
from mindie_agent.sim.schema.model_types import QuantSpec, VisionSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.runtime_contracts import Software
from mindie_agent.sim.schema.workload import RequestView

VISION_QKV_PROJECTIONS = 3
VISION_FIA_HEAD_ALIGNMENT = 16


def _vision_gemm_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
    requests: tuple[str, ...], m: int, n: int, k: int, quant: QuantSpec,
    category: str, phase: str, family: str, semantic_family: str,
    semantic_shape: Slot[tuple[int, ...]] = EMPTY_SLOT,
    ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
    execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
    provenance: OpaqueProvenance = EMPTY_PROVENANCE,
) -> LogicalOpNode:
    node = gemm_logical(
        op_id=op_id, deps=deps, stage=stage, layer=layer, requests=requests,
        m=m, n=n, k=k, quant=quant, category=category, phase=phase, family=family,
        semantic_family=semantic_family, ports=ports, execution=execution, provenance=provenance,
    )
    if semantic_shape.present:
        node = replace(node, logical_attrs=replace(node.logical_attrs, root_storage_shape=semantic_shape))
    return tag_parameter_node(node, scope="vision", category=category)


def _media_patch_grids(runtime: Software, views: Sequence[RequestView]) -> tuple[tuple[int, int, int], ...]:
    by_request = {entry.request_id: entry.grids for entry in runtime.media_engram.request_media_grids}
    if not by_request:
        return ()
    return tuple(
        (grid.frames, grid.height_patches, grid.width_patches)
        for view in views
        if view.request_id in by_request
        for grid in by_request[view.request_id]
    )


def media_geometry(
    runtime: Software, vision: VisionSpec, media_tokens: int = 0,
) -> tuple[int, int, int, int]:
    """Return ``(patch_tokens, grid_h, grid_w, frames)`` from typed media config."""
    del runtime
    frames = 1
    if not media_tokens:
        return 0, 0, 0, frames
    patch_tokens = vision.patch_tokens_for_media(media_tokens)
    return patch_tokens, 0, 0, frames


def _requests(views: Sequence[RequestView]) -> tuple[str, ...]:
    return tuple(view.request_id for view in views)


def _vision_tp(runtime: Software, parallel: ParallelSpec, vision: VisionSpec) -> int:
    """Resolve effective vision encoder TP width.

    Falls back to ``1`` (encoder data-parallel / replicated execution) when
    ``mm_encoder_tp_mode == "data"`` or when vision attention heads are not
    divisible by ``parallel.tp`` (matching native MoonViT / ViT TP policy).
    """
    if runtime.sharding_overrides.mm_encoder_tp_mode == "data":
        return 1
    tp = max(1, int(parallel.tp or 1))
    if tp > 1 and int(vision.num_heads) % tp != 0:
        return 1
    return tp


def _node_output_dtype(node: LogicalOpNode, fallback: str) -> str:
    """Actual output dtype written by ``node`` (preserving explicit quant overrides)."""
    return node.quant.output_format.text_or(fallback) or fallback


def _uses_spatial_temporal_tpool(vision: VisionSpec) -> bool:
    """Structural predicate for un-biased PatchMergerV2 / MoonViT encoders.

    Matches ``weights.py``'s PatchMergerV2 branch (``aligner_hidden_size > 0``
    and ``bias=False``): full clip spatial-temporal attention followed by
    temporal mean-pooling before spatial merging.
    """
    return vision.uses_replicated_patch_merger or (vision.aligner_hidden_size > 0 and not vision.bias)


def _attention_seq_lens(
    patch_tokens: int, grid_h: int, grid_w: int, frames: int, vision: VisionSpec,
) -> tuple[int, ...]:
    """Per-group sequence lengths matching native encoder attention boundaries.

    Spatial-temporal encoders attend across the full clip; temporal-patch
    encoders partition attention per temporal patch group.
    """
    if _uses_spatial_temporal_tpool(vision):
        return (patch_tokens,)
    temporal = max(1, int(vision.temporal_patch))
    frame_groups = max(1, math.ceil(max(1, int(frames)) / temporal))
    if grid_h > 0 and grid_w > 0:
        return (grid_h * grid_w,) * frame_groups
    if frame_groups <= 1:
        return (patch_tokens,)
    base, rem = divmod(patch_tokens, frame_groups)
    return tuple(
        base + (1 if idx < rem else 0)
        for idx in range(frame_groups)
        if base + (1 if idx < rem else 0) > 0
    )


def _post_merge_positions(
    patch_tokens: int, grid_h: int, grid_w: int, frames: int, vision: VisionSpec,
) -> int:
    """Post-merge language token positions honoring per-axis spatial padding and tpool."""
    if grid_h <= 0 or grid_w <= 0:
        if _uses_spatial_temporal_tpool(vision):
            temporal = max(1, int(vision.temporal_patch))
            frame_groups = max(1, math.ceil(max(1, int(frames)) / temporal))
            return vision.merged_tokens(math.ceil(patch_tokens / frame_groups))
        return vision.merged_tokens(patch_tokens)
    temporal = max(1, int(vision.temporal_patch))
    merged_groups = (
        1 if _uses_spatial_temporal_tpool(vision)
        else max(1, math.ceil(max(1, int(frames)) / temporal))
    )
    area = max(1, int(vision.merge_area))
    stride = int(vision.downsample_ratio) if int(vision.downsample_ratio) > 1 else math.isqrt(area)
    if stride > 1 and stride * stride == area:
        return math.ceil(grid_h / stride) * math.ceil(grid_w / stride) * merged_groups
    per_group = vision.merged_tokens(grid_h * grid_w)
    return per_group * merged_groups


def _vision_allreduce_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int, requests: tuple[str, ...],
    rows: int, cols: int, dtype: str, tp: int, mode: str, semantic_family: str,
) -> LogicalOpNode:
    """Row-parallel TP all-reduce closing a vision attention, MLP, or merger block."""
    return comm_logical(
        op_id=op_id, deps=deps, stage=stage, layer=layer, requests=requests, family="allreduce", phase=mode, shape=(rows, cols), dtype=dtype,
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp")), steps=Slot.of(2 * (tp - 1))),
        execution=OpExecutionContract(lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId(semantic_family)))),
    )


def _vision_add_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int, requests: tuple[str, ...],
    shape: tuple[int, int], dtype: str, phase: str, semantic_family: str = "",
) -> LogicalOpNode:
    return vector_logical(
        op_id=op_id, deps=deps, stage=stage, layer=layer, requests=requests,
        dtype=dtype, family="elementwise", phase=phase, semantic_family=semantic_family, shape=shape,
    )


def _vision_norm_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int, requests: tuple[str, ...],
    rows: int, width: int, dtype: str, phase: str, norm_type: str, norm_eps: float,
) -> LogicalOpNode:
    return vector_logical(
        op_id=op_id, deps=deps, stage=stage, layer=layer, requests=requests, dtype=dtype,
        family="layernorm" if norm_type == "layernorm" else "rmsnorm", phase=phase, shape=(rows, width),
        execution=OpExecutionContract(
            token_work=OpTokenWorkContract(tokens=Slot.of(rows)),
            pointwise=OpPointwiseContract(reduction_width=Slot.of(width), norm_type=Slot.of(op_enums.parse_norm_kind(norm_type)), norm_eps=Slot.of(norm_eps)),
        ),
    )


def _vision_flash_attention_logical(
    *, prefix: str, qkv: str, layer: int, stage: int, requests: tuple[str, ...],
    phase: str, dtype: str, seq_lens: tuple[int, ...], heads: int, head_dim: int,
) -> tuple[list[LogicalOpNode], tuple[str, ...]]:
    """Batch equal-length groups in BSND order into pure SSA ``LogicalOpNode``s."""
    padded_dim, dt_code = align_up(head_dim, VISION_FIA_HEAD_ALIGNMENT), dtype_code(dtype)
    nodes, results, row_start = list[LogicalOpNode](), list[str](), 0
    runs = tuple((length, len(tuple(group))) for length, group in groupby(seq_lens))
    for index, (length, batch) in enumerate(runs):
        rows, group_prefix = length * batch, (prefix if len(runs) == 1 else f"{prefix}.group{index}")
        shape, input_shape, inputs = (batch, length, heads, padded_dim), (batch, length, heads, head_dim), list[str]()
        for lane, name in enumerate(("query", "key", "value")):
            split = vector_logical(
                op_id=f"{group_prefix}.{name}", deps=(qkv,), stage=stage, layer=layer, requests=requests, dtype=dtype, phase=phase,
                family="pad" if padded_dim != head_dim else "tensor_copy", shape=shape,
                ports=OpPortContract(vision_slice_start=Slot.of((row_start, lane * heads * head_dim)), vision_slice_shape=Slot.of(input_shape)),
            )
            nodes.append(split)
            inputs.append(split.op_id)
        output_shape = (rows, heads * head_dim) if len(runs) == 1 else (rows, heads, head_dim)
        out_port_shape = shape if padded_dim != head_dim else output_shape
        attention = LogicalOpNode(
            op_id=f"{group_prefix}.attention", semantic_kind="attention_qk", layer_idx=layer, role=logical_role(phase),
            logical_inputs=(), logical_outputs=(tensor_spec("output", out_port_shape, dt_code),),
            data_deps=tuple(inputs), control_deps=(), quant_role="attention_qk",
            logical_attrs=LogicalOpAttributes(num_tokens=Slot.of(rows), local_q_heads=Slot.of(heads), head_dim=Slot.of(head_dim)),
            ports=OpPortContract(output_shape=Slot.of(out_port_shape)),
            execution=OpExecutionContract(
                fusion=OpFusionContract(fusion_role=Slot.of("attention")),
                attention=OpAttentionContract(attention_seq_lens=(length,) * batch, attention_score_pairs=Slot.of(rows * length), softmax_scale=Slot.of(1.0 / math.sqrt(head_dim))),
            ),
            stage=stage, requests=requests,
        )
        nodes.append(attention)
        result = attention.op_id
        if padded_dim != head_dim:
            trim = vector_logical(
                op_id=f"{group_prefix}.attention_trim", deps=(result,), stage=stage, layer=layer, requests=requests, dtype=dtype,
                family="tensor_copy", phase=phase, shape=output_shape, ports=OpPortContract(vision_slice_shape=Slot.of(input_shape)),
            )
            nodes.append(trim)
            result = trim.op_id
        results.append(result)
        row_start += rows
    return nodes, tuple(results)


def _lower_vision_layer_attention_logical(
    *, prefix: str, layer: int, last: str, vision: VisionSpec, patch_tokens: int, seq_lens: tuple[int, ...],
    head_dim: int, dtype: str, quant: QuantSpec, mode: str, requests: tuple[str, ...], stage: int, vision_tp: int,
) -> tuple[list[LogicalOpNode], str]:
    """Lower norm1 + QKV + per-group FlashAttention + Wo (+ TP all-reduce) + residual1."""
    attn_tp = vision_tp if (vision_tp > 1 and vision.num_heads % vision_tp == 0) else 1
    local_heads = vision.num_heads // attn_tp
    local_query_width = local_heads * head_dim
    local_qkv_width = VISION_QKV_PROJECTIONS * local_query_width
    norm1 = _vision_norm_logical(op_id=f"{prefix}.norm1", deps=(last,), stage=stage, layer=layer, requests=requests, rows=patch_tokens, width=vision.hidden_size, dtype=dtype, phase=mode, norm_type=vision.norm_type, norm_eps=vision.norm_eps)
    qkv = _vision_gemm_logical(
        op_id=f"{prefix}.qkv", deps=(norm1.op_id,), stage=stage, layer=layer, requests=requests,
        m=patch_tokens, n=local_qkv_width, k=vision.hidden_size, quant=quant, category="vision", phase=mode,
        family="qkv_projection", semantic_family="vision_qkv_projection",
        semantic_shape=Slot.of((patch_tokens, vision.qkv_width, vision.hidden_size)),
    )
    ordered: list[LogicalOpNode] = [norm1, qkv]
    qkv_ready, qkv_out_dtype = qkv.op_id, _node_output_dtype(qkv, dtype)
    if vision.bias:
        qkv_bias = _vision_add_logical(op_id=f"{prefix}.qkv_bias", deps=(qkv.op_id,), stage=stage, layer=layer, requests=requests, shape=(patch_tokens, local_qkv_width), dtype=qkv_out_dtype, phase=mode, semantic_family="vision_qkv_bias")
        ordered.append(qkv_bias)
        qkv_ready = qkv_bias.op_id
    attention, attention_results = _vision_flash_attention_logical(prefix=prefix, qkv=qkv_ready, layer=layer, stage=stage, requests=requests, phase=mode, dtype=qkv_out_dtype, seq_lens=seq_lens, heads=local_heads, head_dim=head_dim)
    ordered.extend(attention)
    concat = OpPortContract(native_tensor_view=Slot.of(TensorGeometry(PortName("input"), shape=Slot.of((patch_tokens, local_heads, head_dim))))) if len(attention_results) > 1 else EMPTY_OP_PORT_CONTRACT
    wo = _vision_gemm_logical(
        op_id=f"{prefix}.wo", deps=attention_results, stage=stage, layer=layer, requests=requests,
        m=patch_tokens, n=vision.hidden_size, k=local_query_width, quant=quant, category="vision", phase=mode,
        family="o_projection", semantic_family="vision_output_projection",
        semantic_shape=Slot.of((patch_tokens, vision.hidden_size, vision.query_width)), ports=concat,
    )
    ordered.append(wo)
    wo_ready, wo_out_dtype = wo.op_id, _node_output_dtype(wo, dtype)
    if attn_tp > 1:
        wo_ar = _vision_allreduce_logical(op_id=f"{prefix}.wo_allreduce", deps=(wo_ready,), stage=stage, layer=layer, requests=requests, rows=patch_tokens, cols=vision.hidden_size, dtype=wo_out_dtype, tp=attn_tp, mode=mode, semantic_family="vision_output_allreduce")
        ordered.append(wo_ar)
        wo_ready = wo_ar.op_id
    if vision.bias:
        wo_bias = _vision_add_logical(op_id=f"{prefix}.wo_bias", deps=(wo_ready,), stage=stage, layer=layer, requests=requests, shape=(patch_tokens, vision.hidden_size), dtype=wo_out_dtype, phase=mode, semantic_family="vision_wo_bias")
        ordered.append(wo_bias)
        wo_ready = wo_bias.op_id
    add1 = _vision_add_logical(op_id=f"{prefix}.residual1", deps=(wo_ready, last), stage=stage, layer=layer, requests=requests, shape=(patch_tokens, vision.hidden_size), dtype=dtype, phase=mode)
    ordered.append(add1)
    return ordered, add1.op_id


def _lower_vision_layer_logical(
    *, layer: int, last: str, vision: VisionSpec, patch_tokens: int, seq_lens: tuple[int, ...],
    head_dim: int, dtype: str, quant: QuantSpec, mode: str, requests: tuple[str, ...], stage: int, vision_tp: int,
) -> tuple[list[LogicalOpNode], str]:
    """Lower one vision encoder transformer block (attention + MLP)."""
    prefix = f"vision.l{layer}"
    ordered, add1_id = _lower_vision_layer_attention_logical(prefix=prefix, layer=layer, last=last, vision=vision, patch_tokens=patch_tokens, seq_lens=seq_lens, head_dim=head_dim, dtype=dtype, quant=quant, mode=mode, requests=requests, stage=stage, vision_tp=vision_tp)
    vision_ffn_width = vision_tp if (vision_tp > 1 and vision.intermediate_size % vision_tp == 0) else 1
    local_inter = vision.intermediate_size // vision_ffn_width
    norm2 = _vision_norm_logical(op_id=f"{prefix}.norm2", deps=(add1_id,), stage=stage, layer=layer, requests=requests, rows=patch_tokens, width=vision.hidden_size, dtype=dtype, phase=mode, norm_type=vision.norm_type, norm_eps=vision.norm_eps)
    local_fc0_width = (2 if vision.gated_mlp else 1) * local_inter
    fc0 = _vision_gemm_logical(
        op_id=f"{prefix}.fc0", deps=(norm2.op_id,), stage=stage, layer=layer, requests=requests,
        m=patch_tokens, n=local_fc0_width, k=vision.hidden_size, quant=quant, category="vision", phase=mode,
        family="gate_up_projection", semantic_family="vision_mlp_fc0",
        semantic_shape=Slot.of((patch_tokens, (2 if vision.gated_mlp else 1) * vision.intermediate_size, vision.hidden_size)),
        provenance=OpaqueProvenance.from_pairs((("gated_mlp", str(vision.gated_mlp)),)),
    )
    ordered.extend((norm2, fc0))
    fc0_ready, fc0_out_dtype = fc0.op_id, _node_output_dtype(fc0, dtype)
    if vision.bias:
        fc0_bias = _vision_add_logical(op_id=f"{prefix}.fc0_bias", deps=(fc0.op_id,), stage=stage, layer=layer, requests=requests, shape=(patch_tokens, local_fc0_width), dtype=fc0_out_dtype, phase=mode, semantic_family="vision_fc0_bias")
        ordered.append(fc0_bias)
        fc0_ready = fc0_bias.op_id
    act = vector_logical(
        op_id=f"{prefix}.act", deps=(fc0_ready,), stage=stage, layer=layer, requests=requests, dtype=dtype,
        family="swiglu" if vision.gated_mlp else "gelu", phase=mode, shape=(patch_tokens, local_inter),
        execution=OpExecutionContract(pointwise=OpPointwiseContract(activation=Slot.of(op_enums.parse_activation_kind(vision.activation)))),
    )
    fc1 = _vision_gemm_logical(
        op_id=f"{prefix}.fc1", deps=(act.op_id,), stage=stage, layer=layer, requests=requests,
        m=patch_tokens, n=vision.hidden_size, k=local_inter, quant=quant, category="vision", phase=mode,
        family="down_projection", semantic_family="vision_mlp_fc1",
        semantic_shape=Slot.of((patch_tokens, vision.hidden_size, vision.intermediate_size)),
    )
    ordered.extend((act, fc1))
    fc1_ready, fc1_out_dtype = fc1.op_id, _node_output_dtype(fc1, dtype)
    if vision_ffn_width > 1:
        fc1_ar = _vision_allreduce_logical(op_id=f"{prefix}.fc1_allreduce", deps=(fc1_ready,), stage=stage, layer=layer, requests=requests, rows=patch_tokens, cols=vision.hidden_size, dtype=fc1_out_dtype, tp=vision_ffn_width, mode=mode, semantic_family="vision_mlp_allreduce")
        ordered.append(fc1_ar)
        fc1_ready = fc1_ar.op_id
    if vision.bias:
        fc1_bias = _vision_add_logical(op_id=f"{prefix}.fc1_bias", deps=(fc1_ready,), stage=stage, layer=layer, requests=requests, shape=(patch_tokens, vision.hidden_size), dtype=fc1_out_dtype, phase=mode, semantic_family="vision_fc1_bias")
        ordered.append(fc1_bias)
        fc1_ready = fc1_bias.op_id
    add2 = _vision_add_logical(op_id=f"{prefix}.out", deps=(fc1_ready, add1_id), stage=stage, layer=layer, requests=requests, shape=(patch_tokens, vision.hidden_size), dtype=dtype, phase=mode)
    ordered.append(add2)
    return ordered, add2.op_id


def _lower_biased_aligner_projector_logical(
    *, merge_id: str, vision: VisionSpec, text_positions: int, dtype: str, quant: QuantSpec,
    mode: str, requests: tuple[str, ...], stage: int, vision_tp: int, prefix: str, op_layer: int, use_postshuffle_norm: bool = False,
) -> tuple[list[LogicalOpNode], str]:
    """Lower a biased two-layer aligner projector (``aligner_hidden_size > 0`` and ``bias``)."""
    proj_tp = vision_tp if (vision_tp > 1 and vision.out_hidden_size % vision_tp == 0) else 1
    local_mid, proj_nodes, proj1_dep = vision.out_hidden_size // proj_tp, list[LogicalOpNode](), merge_id
    if use_postshuffle_norm:
        aligner_norm = _vision_norm_logical(op_id=f"{prefix}aligner_norm", deps=(merge_id,), stage=stage, layer=op_layer, requests=requests, rows=text_positions, width=vision.aligner_input_width, dtype=dtype, phase=mode, norm_type=vision.norm_type, norm_eps=vision.norm_eps)
        proj_nodes.append(aligner_norm)
        proj1_dep = aligner_norm.op_id
    proj1 = _vision_gemm_logical(
        op_id=f"{prefix}projector1", deps=(proj1_dep,), stage=stage, layer=op_layer, requests=requests,
        m=text_positions, n=local_mid, k=vision.aligner_input_width, quant=quant, category="projector", phase=mode,
        family="vision_projector", semantic_family="aligner_w1",
        semantic_shape=Slot.of((text_positions, vision.out_hidden_size, vision.aligner_input_width)),
    )
    proj_nodes.append(proj1)
    proj1_ready, proj1_out_dtype = proj1.op_id, _node_output_dtype(proj1, dtype)
    if vision.bias:
        proj1_bias = _vision_add_logical(op_id=f"{prefix}projector1_bias", deps=(proj1.op_id,), stage=stage, layer=op_layer, requests=requests, shape=(text_positions, local_mid), dtype=proj1_out_dtype, phase=mode, semantic_family="aligner_w1_bias")
        proj_nodes.append(proj1_bias)
        proj1_ready = proj1_bias.op_id
    proj1_gelu = vector_logical(
        op_id=f"{prefix}projector1_gelu", deps=(proj1_ready,), stage=stage, layer=op_layer,
        requests=requests, dtype=dtype, shape=(text_positions, local_mid), family="gelu", phase=mode,
    )
    proj2 = _vision_gemm_logical(
        op_id=f"{prefix}projector2", deps=(proj1_gelu.op_id,), stage=stage, layer=op_layer, requests=requests,
        m=text_positions, n=vision.out_hidden_size, k=local_mid, quant=quant, category="projector", phase=mode,
        family="vision_projector", semantic_family="aligner_w2",
        semantic_shape=Slot.of((text_positions, vision.out_hidden_size, vision.out_hidden_size)),
    )
    proj_nodes.extend((proj1_gelu, proj2))
    proj2_ready, proj2_out_dtype = proj2.op_id, _node_output_dtype(proj2, dtype)
    if proj_tp > 1:
        proj2_ar = _vision_allreduce_logical(op_id=f"{prefix}projector2_allreduce", deps=(proj2_ready,), stage=stage, layer=op_layer, requests=requests, rows=text_positions, cols=vision.out_hidden_size, dtype=proj2_out_dtype, tp=proj_tp, mode=mode, semantic_family="vision_projector_allreduce")
        proj_nodes.append(proj2_ar)
        proj2_ready = proj2_ar.op_id
    aligner_bias = _vision_add_logical(op_id=f"{prefix}projector2_bias", deps=(proj2_ready,), stage=stage, layer=op_layer, requests=requests, shape=(text_positions, vision.out_hidden_size), dtype=proj2_out_dtype, phase=mode, semantic_family="aligner_w2_bias")
    proj_nodes.append(aligner_bias)
    return proj_nodes, aligner_bias.op_id


def _lower_unbiased_patch_merger_projector_logical(
    *, merge_id: str, vision: VisionSpec, text_positions: int, dtype: str, quant: QuantSpec,
    mode: str, requests: tuple[str, ...], stage: int, prefix: str, op_layer: int,
) -> tuple[list[LogicalOpNode], str]:
    """Lower an unbiased replicated PatchMergerV2 projector with post-RMSNorm."""
    proj0 = _vision_gemm_logical(op_id=f"{prefix}projector0", deps=(merge_id,), stage=stage, layer=op_layer, requests=requests, m=text_positions, n=vision.aligner_hidden_size, k=vision.aligner_input_width, quant=quant, category="projector", phase=mode, family="vision_projector", semantic_family="patchmergerv2_proj0")
    proj0_gelu = vector_logical(
        op_id=f"{prefix}projector0_gelu", deps=(proj0.op_id,), stage=stage, layer=op_layer,
        requests=requests, dtype=dtype, shape=(text_positions, vision.aligner_hidden_size), family="gelu", phase=mode,
    )
    proj2 = _vision_gemm_logical(op_id=f"{prefix}projector2", deps=(proj0_gelu.op_id,), stage=stage, layer=op_layer, requests=requests, m=text_positions, n=vision.out_hidden_size, k=vision.aligner_hidden_size, quant=quant, category="projector", phase=mode, family="vision_projector", semantic_family="patchmergerv2_proj2")
    post_norm = _vision_norm_logical(op_id=f"{prefix}projector_post_norm", deps=(proj2.op_id,), stage=stage, layer=op_layer, requests=requests, rows=text_positions, width=vision.out_hidden_size, dtype=dtype, phase=mode, norm_type="rmsnorm", norm_eps=vision.norm_eps)
    return [proj0, proj0_gelu, proj2, post_norm], post_norm.op_id


def _lower_spatial_merger_projector_logical(
    *, merge_id: str, vision: VisionSpec, text_positions: int, dtype: str, quant: QuantSpec,
    mode: str, requests: tuple[str, ...], stage: int, vision_tp: int, prefix: str, op_layer: int, use_postshuffle_norm: bool,
) -> tuple[list[LogicalOpNode], str]:
    """Lower a spatial-merge MLP projector (``aligner_hidden_size == 0``)."""
    proj_tp = vision_tp if (vision_tp > 1 and vision.aligner_input_width % vision_tp == 0) else 1
    local_mid, proj_nodes, w1_dep = vision.aligner_input_width // proj_tp, list[LogicalOpNode](), merge_id
    if use_postshuffle_norm:
        merger_norm = _vision_norm_logical(op_id=f"{prefix}merger_norm", deps=(merge_id,), stage=stage, layer=op_layer, requests=requests, rows=text_positions, width=vision.aligner_input_width, dtype=dtype, phase=mode, norm_type="layernorm", norm_eps=vision.norm_eps)
        proj_nodes.append(merger_norm)
        w1_dep = merger_norm.op_id
    merger_w1 = _vision_gemm_logical(
        op_id=f"{prefix}merger_w1", deps=(w1_dep,), stage=stage, layer=op_layer, requests=requests,
        m=text_positions, n=local_mid, k=vision.aligner_input_width, quant=quant, category="projector", phase=mode,
        family="vision_projector", semantic_family="qwen_merger_w1",
        semantic_shape=Slot.of((text_positions, vision.aligner_input_width, vision.aligner_input_width)),
    )
    merger_w1_bias = _vision_add_logical(op_id=f"{prefix}merger_w1_bias", deps=(merger_w1.op_id,), stage=stage, layer=op_layer, requests=requests, shape=(text_positions, local_mid), dtype=_node_output_dtype(merger_w1, dtype), phase=mode, semantic_family="qwen_merger_w1_bias")
    merger_gelu = vector_logical(
        op_id=f"{prefix}merger_gelu", deps=(merger_w1_bias.op_id,), stage=stage, layer=op_layer,
        requests=requests, dtype=dtype, shape=(text_positions, local_mid), family="gelu", phase=mode,
    )
    merger = _vision_gemm_logical(
        op_id=f"{prefix}merger", deps=(merger_gelu.op_id,), stage=stage, layer=op_layer, requests=requests,
        m=text_positions, n=vision.out_hidden_size, k=local_mid, quant=quant, category="projector", phase=mode,
        family="vision_projector", semantic_family="qwen_merger_w2",
        semantic_shape=Slot.of((text_positions, vision.out_hidden_size, vision.aligner_input_width)),
    )
    proj_nodes.extend((merger_w1, merger_w1_bias, merger_gelu, merger))
    merger_ready, merger_out_dtype = merger.op_id, _node_output_dtype(merger, dtype)
    if proj_tp > 1:
        merger_ar = _vision_allreduce_logical(op_id=f"{prefix}merger_allreduce", deps=(merger_ready,), stage=stage, layer=op_layer, requests=requests, rows=text_positions, cols=vision.out_hidden_size, dtype=merger_out_dtype, tp=proj_tp, mode=mode, semantic_family="vision_projector_allreduce")
        proj_nodes.append(merger_ar)
        merger_ready = merger_ar.op_id
    merger_bias = _vision_add_logical(op_id=f"{prefix}merger_bias", deps=(merger_ready,), stage=stage, layer=op_layer, requests=requests, shape=(text_positions, vision.out_hidden_size), dtype=merger_out_dtype, phase=mode)
    proj_nodes.append(merger_bias)
    return proj_nodes, merger_bias.op_id


def _lower_vision_projector_logical(
    *, merge_id: str, vision: VisionSpec, text_positions: int, dtype: str, quant: QuantSpec,
    mode: str, requests: tuple[str, ...], stage: int, vision_tp: int = 1, prefix: str = "vision.",
    layer: Slot[int] = EMPTY_SLOT, use_postshuffle_norm: bool = False,
) -> tuple[list[LogicalOpNode], str]:
    """Lower the multimodal spatial-merge projector into the language width."""
    op_layer = layer.value_or(vision.layers)
    if int(vision.aligner_hidden_size) > 0 and bool(vision.bias):
        return _lower_biased_aligner_projector_logical(merge_id=merge_id, vision=vision, text_positions=text_positions, dtype=dtype, quant=quant, mode=mode, requests=requests, stage=stage, vision_tp=vision_tp, prefix=prefix, op_layer=op_layer, use_postshuffle_norm=use_postshuffle_norm)
    if int(vision.aligner_hidden_size) > 0:
        return _lower_unbiased_patch_merger_projector_logical(merge_id=merge_id, vision=vision, text_positions=text_positions, dtype=dtype, quant=quant, mode=mode, requests=requests, stage=stage, prefix=prefix, op_layer=op_layer)
    return _lower_spatial_merger_projector_logical(merge_id=merge_id, vision=vision, text_positions=text_positions, dtype=dtype, quant=quant, mode=mode, requests=requests, stage=stage, vision_tp=vision_tp, prefix=prefix, op_layer=op_layer, use_postshuffle_norm=use_postshuffle_norm)


def _lower_media_logical(
    *, model: ModelSpec, runtime: Software, parallel: ParallelSpec, quant: QuantSpec, mode: str,
    views: Sequence[RequestView], stage: int = 0, media_tokens_override: Slot[int] = EMPTY_SLOT,
    image_grid_thw: Slot[Sequence[Sequence[int]]] = EMPTY_SLOT, device_do_normalize: bool = False,
) -> tuple[int, int, tuple[int, int, int], list[LogicalOpNode], str, tuple[tuple[int, int, int], ...]]:
    """Lower the vision tower into pure SSA ``LogicalOpNode``s."""
    media_tokens = media_tokens_override.value_or(0)
    grids = _media_patch_grids(runtime, views) if not image_grid_thw.present else image_patch_grids([list(g) for g in image_grid_thw.value])
    if (media_tokens <= 0 and not grids) or ((view_phases := {v.semantic_phase for v in views}) and view_phases <= {"decode"}):
        return 0, 0, (0, 0, 0), [], "", ()
    if not model.vision.present:
        raise ModelingError("multimodal_request_without_vision_config")
    vision = model.vision.value
    vision.validate()
    if grids:
        tp_patch = vision.temporal_patch
        patch_tokens = sum(t * h * w for t, h, w in grids)
        seq_lens = tuple(ln for t, h, w in grids for ln in _attention_seq_lens(t * h * w, h, w, t * tp_patch, vision))
        text_positions = sum(_post_merge_positions(t * h * w, h, w, t * tp_patch, vision) for t, h, w in grids)
        _, grid_h, grid_w = grids[0] if len(grids) == 1 else (0, 0, 0)
        frames = sum(t * tp_patch for t, _, _ in grids)
    else:
        patch_tokens, grid_h, grid_w, frames = media_geometry(runtime, vision, media_tokens=media_tokens)
        text_positions = int(media_tokens) if grid_h == 0 else _post_merge_positions(patch_tokens, grid_h, grid_w, frames, vision)
        seq_lens = _attention_seq_lens(patch_tokens, grid_h, grid_w, frames, vision)
    if patch_tokens <= 0:
        raise ModelingError("media_geometry_empty")
    vision_tp, requests, dtype = _vision_tp(runtime, parallel, vision), _requests(views), model.activation_dtype
    nodes, patch_deps = list[LogicalOpNode](), tuple[str, ...]()
    if vision.supports_pixel_normalization_lut and device_do_normalize:
        lut = vector_logical(
            op_id="vision.pixel_norm_lut", deps=(), stage=stage, layer=0, requests=requests, dtype="bf16",
            family="elementwise", phase=mode, semantic_family="pixel_normalization_lut",
            shape=(patch_tokens * vision.patch_input_width,),
        )
        nodes.append(lut)
        patch_deps = (lut.op_id,)
    patch = _vision_gemm_logical(
        op_id="vision.patch_embed", deps=patch_deps, stage=stage, layer=0, requests=requests,
        m=patch_tokens, n=vision.hidden_size, k=vision.patch_input_width, quant=quant, category="vision", phase=mode,
        family="vision_patch_embed", semantic_family="vision_patch_embedding",
        provenance=OpaqueProvenance.from_pairs((("merge_area", str(vision.merge_area)),)),
        execution=OpExecutionContract(token_work=OpTokenWorkContract(frames=Slot.of(frames), patch_embed_kind=Slot.of("conv3d" if vision.temporal_patch > 1 else "conv2d"))),
    )
    nodes.append(patch)
    last = patch.op_id
    if vision.pos_embed_tokens:
        pos_shape = (patch_tokens, vision.hidden_size)
        pos = vector_logical(
            op_id="vision.pos_embed", deps=(), stage=stage, layer=0, requests=requests, dtype=dtype, family="embedding",
            phase=mode, semantic_family="vision_position_embedding", shape=pos_shape,
            execution=OpExecutionContract(token_work=OpTokenWorkContract(pos_embed_tokens=Slot.of(vision.pos_embed_tokens), embedding_role=Slot.of("position"))),
        )
        pos_add = _vision_add_logical(op_id="vision.pos_add", deps=(last, pos.op_id), stage=stage, layer=0, requests=requests, shape=pos_shape, dtype=dtype, phase=mode)
        nodes.extend((tag_parameter_node(pos, scope="vision"), pos_add))
        last = pos_add.op_id
    head_dim, deepstack_outs = vision.head_dim, list[str]()
    for layer in range(vision.layers):
        layer_nodes, last = _lower_vision_layer_logical(layer=layer, last=last, vision=vision, patch_tokens=patch_tokens, seq_lens=seq_lens, head_dim=head_dim, dtype=dtype, quant=quant, mode=mode, requests=requests, stage=stage, vision_tp=vision_tp)
        nodes.extend(layer_nodes)
        for tap_pos, tap_layer in enumerate(vision.deepstack_visual_indexes):
            if tap_layer != layer:
                continue
            tap_prefix = f"vision.deepstack{tap_pos}."
            tap_merge = vector_logical(
                op_id=f"{tap_prefix}merge", deps=(last,), stage=stage, layer=layer, requests=requests,
                dtype=dtype, family="vision_merge", phase=mode, semantic_family="spatial_merge_concat",
                shape=(text_positions, vision.aligner_input_width),
                provenance=OpaqueProvenance.from_pairs((("merge_area", str(vision.merge_area)),)),
            )
            nodes.append(tap_merge)
            tap_nodes, tap_last = _lower_vision_projector_logical(merge_id=tap_merge.op_id, vision=vision, text_positions=text_positions, dtype=dtype, quant=quant, mode=mode, requests=requests, stage=stage, vision_tp=vision_tp, prefix=tap_prefix, layer=Slot.of(layer), use_postshuffle_norm=True)
            nodes.extend(tap_nodes)
            deepstack_outs.append(tap_last)
    final_norm = _vision_norm_logical(op_id="vision.final_norm", deps=(last,), stage=stage, layer=vision.layers, requests=requests, rows=patch_tokens, width=vision.hidden_size, dtype=dtype, phase=mode, norm_type=vision.norm_type, norm_eps=vision.norm_eps)
    nodes.append(final_norm)
    merge_input = final_norm.op_id
    if vision.uses_replicated_patch_merger:
        pre_norm = _vision_norm_logical(op_id="vision.projector_pre_norm", deps=(merge_input,), stage=stage, layer=vision.layers, requests=requests, rows=patch_tokens, width=vision.hidden_size, dtype=dtype, phase=mode, norm_type="layernorm", norm_eps=vision.norm_eps)
        nodes.append(pre_norm)
        merge_input = pre_norm.op_id
    tpool_reduces = _uses_spatial_temporal_tpool(vision) and max(1, patch_tokens * vision.hidden_size) > max(1, text_positions * vision.aligner_input_width)
    merge = vector_logical(
        op_id="vision.merge", deps=(merge_input,), stage=stage, layer=vision.layers, requests=requests, dtype=dtype,
        family="vision_merge", phase=mode, semantic_family="temporal_pool_spatial_merge" if tpool_reduces else "spatial_merge_concat",
        shape=(text_positions, vision.aligner_input_width), provenance=OpaqueProvenance.from_diagnostic("merge_area", str(vision.merge_area)),
    )
    nodes.append(merge)
    proj_nodes, last = _lower_vision_projector_logical(merge_id=merge.op_id, vision=vision, text_positions=text_positions, dtype=dtype, quant=quant, mode=mode, requests=requests, stage=stage, vision_tp=1 if vision.uses_replicated_patch_merger else vision_tp, prefix="vision.", layer=Slot.of(vision.layers), use_postshuffle_norm=False)
    nodes.extend(proj_nodes)
    if deepstack_outs:
        concat = vector_logical(
            op_id="vision.deepstack_concat", deps=(last, *deepstack_outs), stage=stage, layer=vision.layers, requests=requests,
            dtype=dtype, family="vision_merge", phase=mode, semantic_family="deepstack_feature_concat",
            shape=(text_positions, vision.out_hidden_size * (1 + len(deepstack_outs))),
            provenance=OpaqueProvenance.from_pairs((("deepstack_visual_indexes", str(vision.deepstack_visual_indexes)),)),
            ports=OpPortContract(materialization_reason=Slot.of("concatenate")),
        )
        nodes.append(concat)
        last = concat.op_id
    return text_positions, patch_tokens, (grid_h, grid_w, frames), nodes, last, grids


lower_media_logical = _lower_media_logical

__all__ = ("lower_media_logical", "media_geometry", "media_runtime_metadata")


def media_runtime_metadata(workload: WorkloadSpec) -> dict[str, str]:
    """Build the explicit runtime metadata core should merge for scheduler use.

    RequestSpec expands media positions at parse time; this helper tells graph
    lowering which requests still need tower execution and that positions are
    already budgeted.  Encoded requests are excluded from tower execution.
    """
    mapping: dict[str, int] = {}
    encoded: list[str] = []
    for request in workload.requests:
        tokens = request.media_tokens
        if tokens <= 0:
            continue
        if request.media_encoded:
            encoded.append(request.request_id)
        else:
            mapping[request.request_id] = tokens
    declarations = {
        "media_positions_pre_expanded": "true",
        "media_tokens_by_request": json.dumps(mapping, sort_keys=True),
    }
    if encoded:
        encoded.sort()
        declarations["media_encoded_requests"] = json.dumps(encoded)
    return declarations
