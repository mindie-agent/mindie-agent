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
from dataclasses import dataclass, field
from itertools import groupby

from mindie_agent.sim.catalog.config import entry_value
from mindie_agent.sim.catalog.ops import comm_op, vector_op
from mindie_agent.sim.catalog.ops import gemm_op as _gemm_op
from mindie_agent.sim.catalog.projection_roles import tag_parameter_op
from mindie_agent.sim.catalog.vision import image_patch_grids
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import AxisName, DTypeFlops, OpFamilyId
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    OpPortContract,
    OpShardingContract,
)
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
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
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes
from mindie_agent.sim.schema.json_wire import JsonNull, parse_json, wire_integer
from mindie_agent.sim.schema.model import ModelSpec, WorkloadSpec
from mindie_agent.sim.schema.model_types import QuantSpec, VisionSpec
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.workload import RequestView

VISION_NORM_OPS_PER_ELEMENT = 5.0
_PIXEL_NORMALIZATION_LUT_ENTRIES = 256
VISION_SOFTMAX_OPS_PER_ELEMENT = 5.0
VISION_ACT_OPS_PER_ELEMENT = 4.0
VISION_QKV_PROJECTIONS = 3
VISION_FIA_HEAD_ALIGNMENT = 16


@dataclass
class MediaExpansion:
    text_positions: int = 0
    patch_tokens: int = 0
    grid: tuple[int, int, int] = (0, 0, 0)
    ops: list[OpSpec] = field(default_factory=list)
    last: str = ""
    notes: tuple[str, ...] = ()
    image_grid_thw: tuple[tuple[int, int, int], ...] = ()


def gemm_op(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
    requests: tuple[str, ...], m: int, n: int, k: int, quant: QuantSpec,
    category: str, phase: str, family: str, semantic_family: str,
    semantic_shape: Slot[tuple[int, ...]] = EMPTY_SLOT,
    ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
    execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
    provenance: OpaqueProvenance = EMPTY_PROVENANCE,
) -> OpSpec:
    op = _gemm_op(
        op_id=op_id, deps=deps, stage=stage, layer=layer, requests=requests,
        m=m, n=n, k=k, quant=quant, category=category, phase=phase, family=family,
        semantic_family=semantic_family, semantic_shape=semantic_shape,
        ports=ports, execution=execution, provenance=provenance,
    )
    return tag_parameter_op(op, scope="vision", category=category)


def _media_patch_grids(runtime: Software, views: Sequence[RequestView]) -> tuple[tuple[int, int, int], ...]:
    declared = entry_value(runtime.metadata, "image_grid_thw_by_request").value_or(
        entry_value(runtime.metadata, "image_grid_thw").value_or(JsonNull.NULL)
    )
    if isinstance(declared, str):
        declared = parse_json(declared)
    if declared is JsonNull.NULL:
        return ()
    if isinstance(declared, dict):
        return tuple(grid for view in views for grid in image_patch_grids(declared.get(view.request_id, JsonNull.NULL)))
    return image_patch_grids(declared)


def media_geometry(
    runtime: Software, vision: VisionSpec, media_tokens: int = 0,
) -> tuple[int, int, int, int]:
    """Return (patch_tokens, grid_h, grid_w, frames) from explicit metadata."""
    height = wire_integer(entry_value(runtime.metadata, "media_height").value_or(0) or 0, "media_height")
    width = wire_integer(entry_value(runtime.metadata, "media_width").value_or(0) or 0, "media_width")
    frames = max(1, wire_integer(entry_value(runtime.metadata, "media_frames").value_or(1) or 1, "media_frames"))
    patch = max(1, int(vision.patch_size))
    temporal = max(1, int(vision.temporal_patch))
    frame_groups = max(1, math.ceil(frames / temporal))
    if height > 0 and width > 0:
        grid_h = max(1, height // patch)
        grid_w = max(1, width // patch)
        return grid_h * grid_w * frame_groups, grid_h, grid_w, frames
    if not media_tokens:
        return 0, 0, 0, frames
    patch_tokens = vision.patch_tokens_for_media(media_tokens)
    if _uses_spatial_temporal_tpool(vision):
        patch_tokens *= frame_groups
    return patch_tokens, 0, 0, frames


def _requests(views: Sequence[RequestView]) -> tuple[str, ...]:
    return tuple(view.request_id for view in views)


def _vision_tp(runtime: Software, parallel: ParallelSpec, vision: VisionSpec) -> int:
    """Resolve effective vision encoder TP width.

    Falls back to ``1`` (encoder data-parallel / replicated execution) when
    ``mm_encoder_tp_mode == "data"`` or when vision attention heads are not
    divisible by ``parallel.tp`` (matching native MoonViT / ViT TP policy).
    """
    if str(entry_value(runtime.metadata, "mm_encoder_tp_mode").value_or("") or "").strip().lower() == "data":
        return 1
    tp = max(1, int(parallel.tp or 1))
    if tp > 1 and int(vision.num_heads) % tp != 0:
        return 1
    return tp


def _op_output_dtype(op: OpSpec, fallback: str) -> str:
    """Actual output dtype written by ``op`` (preserving explicit quant overrides)."""
    if op.precision_abi.present and op.precision_abi.value.output_dtype:
        return op.precision_abi.value.output_dtype
    return op.quant.output_format.text_or(fallback) or fallback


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


def _vision_allreduce(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
    requests: tuple[str, ...], rows: int, cols: int, dtype: str,
    tp: int, mode: str, semantic_family: str,
) -> OpSpec:
    """Row-parallel TP all-reduce closing a vision attention, MLP, or merger block."""
    link_bytes = 2.0 * float(tp - 1) / float(tp) * float(rows * cols) * dtype_bytes(dtype)
    return comm_op(
        op_id=op_id, deps=deps, stage=stage, layer=layer, requests=requests,
        family="allreduce", phase=mode, recipe="ring_allreduce",
        link_bytes=link_bytes, shape=(rows, cols), dtype=dtype,
        sharding=OpShardingContract(group_axis=Slot.of(AxisName('tp')), steps=Slot.of(2 * (tp - 1))),
        execution=OpExecutionContract(lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId(semantic_family)))),
    )


def _vision_add(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
    requests: tuple[str, ...], shape: tuple[int, int], dtype: str,
    phase: str, recipe: str, semantic_family: str = "", bias: bool = False,
) -> OpSpec:
    rows, width = shape
    elements = rows * width
    second_operand = width if bias else elements
    return vector_op(
        op_id=op_id, deps=deps, stage=stage, layer=layer, requests=requests,
        elements=elements, ops_per_element=1.0, dtype=dtype, family="elementwise",
        phase=phase, recipe=recipe, semantic_family=semantic_family, shape=Slot.of(shape),
        read_bytes_override=Slot.of((elements + second_operand) * dtype_bytes(dtype)),
    )


def _vision_flash_attention(
    *, prefix: str, qkv: str, layer: int, stage: int, requests: tuple[str, ...],
    phase: str, dtype: str, seq_lens: tuple[int, ...], heads: int, head_dim: int,
) -> tuple[list[OpSpec], tuple[str, ...]]:
    """Batch equal-length groups in BSND order and keep their output rows contiguous."""
    padded_dim = align_up(head_dim, VISION_FIA_HEAD_ALIGNMENT)
    ops: list[OpSpec] = []
    results: list[str] = []
    row_start = 0
    runs = tuple((length, len(tuple(group))) for length, group in groupby(seq_lens))
    for index, (length, batch) in enumerate(runs):
        rows = length * batch
        group_prefix = prefix if len(runs) == 1 else f"{prefix}.group{index}"
        shape = (batch, length, heads, padded_dim)
        input_shape = (batch, length, heads, head_dim)
        elements = rows * heads * head_dim
        padded_elements = rows * heads * padded_dim
        item_bytes = dtype_bytes(dtype)
        inputs = []
        for lane, name in enumerate(("query", "key", "value")):
            split = vector_op(
                op_id=f"{group_prefix}.{name}", deps=(qkv,), stage=stage, layer=layer,
                requests=requests, elements=padded_elements,
                ops_per_element=0.0, dtype=dtype, phase=phase,
                family="pad" if padded_dim != head_dim else "tensor_copy",
                recipe="catalog_vision_qkv_slice", shape=Slot.of(shape),
                read_bytes_override=Slot.of(elements * item_bytes),
                ports=OpPortContract(vision_slice_start=Slot.of((row_start, lane * heads * head_dim)), vision_slice_shape=Slot.of(input_shape)),
            )
            ops.append(split)
            inputs.append(split.op_id)
        output_shape = (rows, heads * head_dim) if len(runs) == 1 else (rows, heads, head_dim)
        # Zero-padding Q/K leaves dot products unchanged. Scaling still uses the
        # original head width, and the padded V columns are dropped before Wo.
        score_pairs = rows * length
        # Keep the catalog's QK geometry role for score-pair inspection.
        # The fused call and its physical leaf own the entire attention block.
        softmax_scale: float = 1.0 / math.sqrt(head_dim)
        matrix_flops = 2.0 * score_pairs * heads * (padded_dim + padded_dim)
        attention = OpSpec(
            op_id=f"{group_prefix}.attention", family="attention_qk", phase=phase,
            stage=stage, layer=layer, requests=requests,
            semantic_shape=(rows, length, heads, head_dim), local_shape=(rows, length, heads, padded_dim),
            padded_shape=(rows, length, heads, padded_dim), launch_shape=(rows, length, heads, padded_dim),
            deps=tuple(inputs), recipe="catalog_vision_attention", dtype=dtype,
            flops=matrix_flops,
            matrix_flops_typed=(DTypeFlops(DTypeCode(dtype), matrix_flops),),
            vector_ops=VISION_SOFTMAX_OPS_PER_ELEMENT * score_pairs * heads,
            hbm_bytes=(len(inputs) + 1) * padded_elements * item_bytes,
            mte2_bytes=len(inputs) * padded_elements * item_bytes,
            mte3_bytes=padded_elements * item_bytes,
            ports=OpPortContract(output_shape=Slot.of(shape if padded_dim != head_dim else output_shape)),
            execution=OpExecutionContract(fusion=OpFusionContract(fusion_role=Slot.of('attention')), attention=OpAttentionContract(attention_seq_lens=(length,) * batch, attention_score_pairs=Slot.of(score_pairs), softmax_scale=Slot.of(softmax_scale))),
        )
        ops.append(attention)
        result = attention.op_id
        if padded_dim != head_dim:
            trim = vector_op(
                op_id=f"{group_prefix}.attention_trim", deps=(result,), stage=stage, layer=layer,
                requests=requests, elements=elements, ops_per_element=0.0, dtype=dtype,
                family="tensor_copy", phase=phase, recipe="catalog_vision_attention_trim",
                shape=Slot.of(output_shape),
                ports=OpPortContract(vision_slice_shape=Slot.of(input_shape)),
            )
            ops.append(trim)
            result = trim.op_id
        results.append(result)
        row_start += rows
    return ops, tuple(results)


def _lower_vision_layer_attention(
    *, prefix: str, layer: int, last: str, vision: VisionSpec, patch_tokens: int,
    seq_lens: tuple[int, ...], head_dim: int, dtype: str, quant: QuantSpec,
    mode: str, requests: tuple[str, ...], stage: int, vision_tp: int,
) -> tuple[list[OpSpec], str]:
    """Lower norm1 + QKV + per-group FlashAttention + Wo (+ TP all-reduce) + residual1."""
    attn_tp = vision_tp if (vision_tp > 1 and vision.num_heads % vision_tp == 0) else 1
    local_heads = vision.num_heads // attn_tp
    local_query_width = local_heads * head_dim
    local_qkv_width = VISION_QKV_PROJECTIONS * local_query_width

    norm1 = vector_op(
        op_id=f"{prefix}.norm1", deps=(last,), stage=stage, layer=layer,
        requests=requests, elements=max(1, patch_tokens * vision.hidden_size),
        ops_per_element=VISION_NORM_OPS_PER_ELEMENT, dtype=dtype,
        family="layernorm" if vision.norm_type == "layernorm" else "rmsnorm",
        phase=mode, recipe="catalog_vision_norm",
        shape=Slot.of((patch_tokens, vision.hidden_size)),
        execution=OpExecutionContract(token_work=OpTokenWorkContract(tokens=Slot.of(patch_tokens)), pointwise=OpPointwiseContract(reduction_width=Slot.of(vision.hidden_size), norm_type=Slot.of(op_enums.parse_norm_kind(vision.norm_type)), norm_eps=Slot.of(vision.norm_eps))),
    )
    qkv = gemm_op(
        op_id=f"{prefix}.qkv", deps=(norm1.op_id,), stage=stage, layer=layer,
        requests=requests, m=patch_tokens, n=local_qkv_width,
        k=vision.hidden_size, quant=quant, category="vision", phase=mode,
        family="qkv_projection", semantic_family="vision_qkv_projection",
        semantic_shape=Slot.of((patch_tokens, vision.qkv_width, vision.hidden_size)),
    )
    ordered: list[OpSpec] = [norm1, qkv]
    qkv_ready = qkv.op_id
    qkv_out_dtype = _op_output_dtype(qkv, dtype)
    if vision.bias:
        qkv_bias = _vision_add(
            op_id=f"{prefix}.qkv_bias", deps=(qkv.op_id,), stage=stage,
            layer=layer, requests=requests,
            shape=(patch_tokens, local_qkv_width),
            dtype=qkv_out_dtype,
            phase=mode, recipe="catalog_vision_bias", bias=True,
            semantic_family="vision_qkv_bias",
        )
        ordered.append(qkv_bias)
        qkv_ready = qkv_bias.op_id
    attention, attention_results = _vision_flash_attention(
        prefix=prefix, qkv=qkv_ready, layer=layer, stage=stage, requests=requests,
        phase=mode, dtype=qkv_out_dtype, seq_lens=seq_lens, heads=local_heads, head_dim=head_dim,
    )
    ordered.extend(attention)
    concat = OpPortContract(native_tensor_view=Slot.of(TensorGeometry(
        PortName("input"), shape=Slot.of((patch_tokens, local_heads, head_dim)),
    ))) if len(attention_results) > 1 else EMPTY_OP_PORT_CONTRACT
    wo = gemm_op(
        op_id=f"{prefix}.wo", deps=attention_results, stage=stage, layer=layer,
        requests=requests, m=patch_tokens, n=vision.hidden_size,
        k=local_query_width, quant=quant, category="vision", phase=mode,
        family="o_projection", semantic_family="vision_output_projection",
        semantic_shape=Slot.of((patch_tokens, vision.hidden_size, vision.query_width)),
        ports=concat,
    )
    ordered.append(wo)
    wo_ready = wo.op_id
    wo_out_dtype = _op_output_dtype(wo, dtype)
    if attn_tp > 1:
        wo_ar = _vision_allreduce(
            op_id=f"{prefix}.wo_allreduce", deps=(wo_ready,), stage=stage,
            layer=layer, requests=requests, rows=patch_tokens,
            cols=vision.hidden_size, dtype=wo_out_dtype, tp=attn_tp, mode=mode,
            semantic_family="vision_output_allreduce",
        )
        ordered.append(wo_ar)
        wo_ready = wo_ar.op_id
    if vision.bias:
        wo_bias = _vision_add(
            op_id=f"{prefix}.wo_bias", deps=(wo_ready,), stage=stage,
            layer=layer, requests=requests,
            shape=(patch_tokens, vision.hidden_size),
            dtype=wo_out_dtype,
            phase=mode, recipe="catalog_vision_bias", bias=True,
            semantic_family="vision_wo_bias",
        )
        ordered.append(wo_bias)
        wo_ready = wo_bias.op_id
    add1 = _vision_add(
        op_id=f"{prefix}.residual1", deps=(wo_ready, last), stage=stage,
        layer=layer, requests=requests,
        shape=(patch_tokens, vision.hidden_size),
        dtype=dtype, phase=mode,
        recipe="catalog_vision_residual",
    )
    ordered.append(add1)
    return ordered, add1.op_id


def _lower_vision_layer(
    *, layer: int, last: str, vision: VisionSpec, patch_tokens: int,
    seq_lens: tuple[int, ...], head_dim: int, dtype: str, quant: QuantSpec,
    mode: str, requests: tuple[str, ...], stage: int, vision_tp: int,
) -> tuple[list[OpSpec], str]:
    """Lower one vision encoder transformer block (attention + MLP)."""
    prefix = f"vision.l{layer}"
    ordered, add1_id = _lower_vision_layer_attention(
        prefix=prefix, layer=layer, last=last, vision=vision,
        patch_tokens=patch_tokens, seq_lens=seq_lens, head_dim=head_dim,
        dtype=dtype, quant=quant, mode=mode, requests=requests, stage=stage,
        vision_tp=vision_tp,
    )
    vision_ffn_width = vision_tp if (vision_tp > 1 and vision.intermediate_size % vision_tp == 0) else 1
    local_inter = vision.intermediate_size // vision_ffn_width
    norm2 = vector_op(
        op_id=f"{prefix}.norm2", deps=(add1_id,), stage=stage, layer=layer,
        requests=requests, elements=max(1, patch_tokens * vision.hidden_size),
        ops_per_element=VISION_NORM_OPS_PER_ELEMENT, dtype=dtype,
        family="layernorm" if vision.norm_type == "layernorm" else "rmsnorm",
        phase=mode, recipe="catalog_vision_norm",
        shape=Slot.of((patch_tokens, vision.hidden_size)),
        execution=OpExecutionContract(token_work=OpTokenWorkContract(tokens=Slot.of(patch_tokens)), pointwise=OpPointwiseContract(reduction_width=Slot.of(vision.hidden_size), norm_type=Slot.of(op_enums.parse_norm_kind(vision.norm_type)), norm_eps=Slot.of(vision.norm_eps))),
    )
    fc0_factor = 2 if vision.gated_mlp else 1
    fc0_width = fc0_factor * vision.intermediate_size
    local_fc0_width = fc0_factor * local_inter
    fc0 = gemm_op(
        op_id=f"{prefix}.fc0", deps=(norm2.op_id,), stage=stage, layer=layer,
        requests=requests, m=patch_tokens, n=local_fc0_width,
        k=vision.hidden_size, quant=quant, category="vision", phase=mode,
        family="gate_up_projection", semantic_family="vision_mlp_fc0",
        semantic_shape=Slot.of((patch_tokens, fc0_width, vision.hidden_size)),
        provenance=OpaqueProvenance.from_pairs((("gated_mlp", str(vision.gated_mlp)),)),
    )
    ordered.extend([norm2, fc0])
    fc0_ready = fc0.op_id
    fc0_out_dtype = _op_output_dtype(fc0, dtype)
    if vision.bias:
        fc0_bias = _vision_add(
            op_id=f"{prefix}.fc0_bias", deps=(fc0.op_id,), stage=stage,
            layer=layer, requests=requests,
            shape=(patch_tokens, local_fc0_width),
            dtype=fc0_out_dtype,
            phase=mode, recipe="catalog_vision_bias", bias=True,
            semantic_family="vision_fc0_bias",
        )
        ordered.append(fc0_bias)
        fc0_ready = fc0_bias.op_id
    act_elements = max(1, patch_tokens * local_inter)
    act_bytes = dtype_bytes(dtype)
    act = vector_op(
        op_id=f"{prefix}.act", deps=(fc0_ready,), stage=stage, layer=layer,
        requests=requests, elements=act_elements,
        ops_per_element=VISION_ACT_OPS_PER_ELEMENT, dtype=dtype,
        family="swiglu" if vision.gated_mlp else "gelu", phase=mode,
        recipe="catalog_vision_activation",
        shape=Slot.of((patch_tokens, local_inter)),
        read_bytes_override=Slot.of(2.0 * act_elements * act_bytes) if vision.gated_mlp else EMPTY_SLOT,
        write_bytes_override=Slot.of(1.0 * act_elements * act_bytes) if vision.gated_mlp else EMPTY_SLOT,
        execution=OpExecutionContract(pointwise=OpPointwiseContract(activation=Slot.of(op_enums.parse_activation_kind(vision.activation)))),
    )
    fc1 = gemm_op(
        op_id=f"{prefix}.fc1", deps=(act.op_id,), stage=stage, layer=layer,
        requests=requests, m=patch_tokens, n=vision.hidden_size,
        k=local_inter, quant=quant, category="vision",
        phase=mode, family="down_projection", semantic_family="vision_mlp_fc1",
        semantic_shape=Slot.of((patch_tokens, vision.hidden_size, vision.intermediate_size)),
    )
    ordered.extend([act, fc1])
    fc1_ready = fc1.op_id
    fc1_out_dtype = _op_output_dtype(fc1, dtype)
    if vision_ffn_width > 1:
        fc1_ar = _vision_allreduce(
            op_id=f"{prefix}.fc1_allreduce", deps=(fc1_ready,), stage=stage,
            layer=layer, requests=requests, rows=patch_tokens,
            cols=vision.hidden_size, dtype=fc1_out_dtype, tp=vision_ffn_width, mode=mode,
            semantic_family="vision_mlp_allreduce",
        )
        ordered.append(fc1_ar)
        fc1_ready = fc1_ar.op_id
    if vision.bias:
        fc1_bias = _vision_add(
            op_id=f"{prefix}.fc1_bias", deps=(fc1_ready,), stage=stage,
            layer=layer, requests=requests,
            shape=(patch_tokens, vision.hidden_size),
            dtype=fc1_out_dtype,
            phase=mode, recipe="catalog_vision_bias", bias=True,
            semantic_family="vision_fc1_bias",
        )
        ordered.append(fc1_bias)
        fc1_ready = fc1_bias.op_id
    add2 = _vision_add(
        op_id=f"{prefix}.out", deps=(fc1_ready, add1_id), stage=stage,
        layer=layer, requests=requests,
        shape=(patch_tokens, vision.hidden_size),
        dtype=dtype, phase=mode,
        recipe="catalog_vision_residual",
    )
    ordered.append(add2)
    return ordered, add2.op_id


def _lower_biased_aligner_projector(
    *, merge_id: str, vision: VisionSpec, text_positions: int,
    dtype: str, quant: QuantSpec, mode: str, requests: tuple[str, ...],
    stage: int, vision_tp: int, prefix: str, op_layer: int,
    use_postshuffle_norm: bool = False,
) -> tuple[list[OpSpec], str]:
    """Lower a biased two-layer aligner projector (``aligner_hidden_size > 0`` and ``bias``)."""
    proj_tp = vision_tp if (vision_tp > 1 and vision.out_hidden_size % vision_tp == 0) else 1
    local_mid = vision.out_hidden_size // proj_tp
    proj_ops: list[OpSpec] = []
    proj1_dep = merge_id
    if use_postshuffle_norm:
        aligner_norm = vector_op(
            op_id=f"{prefix}aligner_norm", deps=(merge_id,), stage=stage,
            layer=op_layer, requests=requests,
            elements=max(1, text_positions * vision.aligner_input_width),
            ops_per_element=VISION_NORM_OPS_PER_ELEMENT, dtype=dtype,
            family="layernorm" if vision.norm_type == "layernorm" else "rmsnorm",
            phase=mode, recipe="catalog_aligner_norm",
            shape=Slot.of((text_positions, vision.aligner_input_width)),
            execution=OpExecutionContract(token_work=OpTokenWorkContract(tokens=Slot.of(text_positions)), pointwise=OpPointwiseContract(reduction_width=Slot.of(vision.aligner_input_width), norm_type=Slot.of(op_enums.parse_norm_kind(vision.norm_type)), norm_eps=Slot.of(vision.norm_eps))),
        )
        proj_ops.append(aligner_norm)
        proj1_dep = aligner_norm.op_id
    proj1 = gemm_op(
        op_id=f"{prefix}projector1", deps=(proj1_dep,), stage=stage,
        layer=op_layer, requests=requests, m=text_positions,
        n=local_mid, k=vision.aligner_input_width,
        quant=quant, category="projector", phase=mode,
        family="vision_projector", semantic_family="aligner_w1",
        semantic_shape=Slot.of((text_positions, vision.out_hidden_size, vision.aligner_input_width)),
    )
    proj_ops.append(proj1)
    proj1_ready = proj1.op_id
    proj1_out_dtype = _op_output_dtype(proj1, dtype)
    if vision.bias:
        proj1_bias = _vision_add(
            op_id=f"{prefix}projector1_bias", deps=(proj1.op_id,), stage=stage,
            layer=op_layer, requests=requests,
            shape=(text_positions, local_mid),
            dtype=proj1_out_dtype,
            phase=mode, recipe="catalog_aligner_bias", bias=True,
            semantic_family="aligner_w1_bias",
        )
        proj_ops.append(proj1_bias)
        proj1_ready = proj1_bias.op_id
    proj1_gelu = vector_op(
        op_id=f"{prefix}projector1_gelu", deps=(proj1_ready,), stage=stage,
        layer=op_layer, requests=requests,
        elements=max(1, text_positions * local_mid),
        ops_per_element=VISION_ACT_OPS_PER_ELEMENT, dtype=dtype,
        shape=Slot.of((text_positions, local_mid)),
        family="gelu", phase=mode, recipe="catalog_aligner_gelu",
    )
    proj2 = gemm_op(
        op_id=f"{prefix}projector2", deps=(proj1_gelu.op_id,), stage=stage,
        layer=op_layer, requests=requests, m=text_positions,
        n=vision.out_hidden_size, k=local_mid,
        quant=quant, category="projector", phase=mode,
        family="vision_projector", semantic_family="aligner_w2",
        semantic_shape=Slot.of((text_positions, vision.out_hidden_size, vision.out_hidden_size)),
    )
    proj_ops.extend([proj1_gelu, proj2])
    proj2_ready = proj2.op_id
    proj2_out_dtype = _op_output_dtype(proj2, dtype)
    if proj_tp > 1:
        proj2_ar = _vision_allreduce(
            op_id=f"{prefix}projector2_allreduce", deps=(proj2_ready,),
            stage=stage, layer=op_layer, requests=requests,
            rows=text_positions, cols=vision.out_hidden_size,
            dtype=proj2_out_dtype, tp=proj_tp, mode=mode,
            semantic_family="vision_projector_allreduce",
        )
        proj_ops.append(proj2_ar)
        proj2_ready = proj2_ar.op_id
    aligner_bias = _vision_add(
        op_id=f"{prefix}projector2_bias", deps=(proj2_ready,), stage=stage,
        layer=op_layer, requests=requests,
        shape=(text_positions, vision.out_hidden_size),
        dtype=proj2_out_dtype,
        phase=mode, recipe="catalog_aligner_bias", bias=True,
        semantic_family="aligner_w2_bias",
    )
    proj_ops.append(aligner_bias)
    return proj_ops, aligner_bias.op_id


def _lower_unbiased_patch_merger_projector(
    *, merge_id: str, vision: VisionSpec, text_positions: int,
    dtype: str, quant: QuantSpec, mode: str, requests: tuple[str, ...],
    stage: int, prefix: str, op_layer: int,
) -> tuple[list[OpSpec], str]:
    """Lower an unbiased replicated PatchMergerV2 projector with post-RMSNorm."""
    proj0 = gemm_op(
        op_id=f"{prefix}projector0", deps=(merge_id,), stage=stage,
        layer=op_layer, requests=requests, m=text_positions,
        n=vision.aligner_hidden_size, k=vision.aligner_input_width,
        quant=quant, category="projector", phase=mode,
        family="vision_projector", semantic_family="patchmergerv2_proj0",
    )
    proj0_gelu = vector_op(
        op_id=f"{prefix}projector0_gelu", deps=(proj0.op_id,), stage=stage,
        layer=op_layer, requests=requests,
        elements=max(1, text_positions * vision.aligner_hidden_size),
        ops_per_element=VISION_ACT_OPS_PER_ELEMENT, dtype=dtype,
        shape=Slot.of((text_positions, vision.aligner_hidden_size)),
        family="gelu", phase=mode, recipe="catalog_kimi_projector_gelu",
    )
    proj2 = gemm_op(
        op_id=f"{prefix}projector2", deps=(proj0_gelu.op_id,), stage=stage,
        layer=op_layer, requests=requests, m=text_positions,
        n=vision.out_hidden_size, k=vision.aligner_hidden_size,
        quant=quant, category="projector", phase=mode,
        family="vision_projector", semantic_family="patchmergerv2_proj2",
    )
    post_norm = vector_op(
        op_id=f"{prefix}projector_post_norm", deps=(proj2.op_id,),
        stage=stage, layer=op_layer, requests=requests,
        elements=max(1, text_positions * vision.out_hidden_size),
        ops_per_element=VISION_NORM_OPS_PER_ELEMENT, dtype=dtype,
        family="rmsnorm", phase=mode,
        recipe="catalog_kimi_projector_post_norm",
        shape=Slot.of((text_positions, vision.out_hidden_size)),
        execution=OpExecutionContract(token_work=OpTokenWorkContract(tokens=Slot.of(text_positions)), pointwise=OpPointwiseContract(reduction_width=Slot.of(vision.out_hidden_size), norm_type=Slot.of('rmsnorm'), norm_eps=Slot.of(vision.norm_eps))),
    )
    return [proj0, proj0_gelu, proj2, post_norm], post_norm.op_id


def _lower_spatial_merger_projector(
    *, merge_id: str, vision: VisionSpec, text_positions: int,
    dtype: str, quant: QuantSpec, mode: str, requests: tuple[str, ...],
    stage: int, vision_tp: int, prefix: str, op_layer: int,
    use_postshuffle_norm: bool,
) -> tuple[list[OpSpec], str]:
    """Lower a spatial-merge MLP projector (``aligner_hidden_size == 0``)."""
    proj_tp = vision_tp if (vision_tp > 1 and vision.aligner_input_width % vision_tp == 0) else 1
    local_mid = vision.aligner_input_width // proj_tp
    proj_ops: list[OpSpec] = []
    w1_dep = merge_id
    if use_postshuffle_norm:
        merger_norm = vector_op(
            op_id=f"{prefix}merger_norm", deps=(merge_id,), stage=stage,
            layer=op_layer, requests=requests,
            elements=max(1, text_positions * vision.aligner_input_width),
            ops_per_element=VISION_NORM_OPS_PER_ELEMENT, dtype=dtype,
            family="layernorm", phase=mode, recipe="catalog_qwen_merger_norm",
            shape=Slot.of((text_positions, vision.aligner_input_width)),
            execution=OpExecutionContract(token_work=OpTokenWorkContract(tokens=Slot.of(text_positions)), pointwise=OpPointwiseContract(reduction_width=Slot.of(vision.aligner_input_width), norm_type=Slot.of('layernorm'), norm_eps=Slot.of(vision.norm_eps))),
        )
        proj_ops.append(merger_norm)
        w1_dep = merger_norm.op_id
    merger_w1 = gemm_op(
        op_id=f"{prefix}merger_w1", deps=(w1_dep,), stage=stage,
        layer=op_layer, requests=requests, m=text_positions,
        n=local_mid, k=vision.aligner_input_width,
        quant=quant, category="projector", phase=mode,
        family="vision_projector", semantic_family="qwen_merger_w1",
        semantic_shape=Slot.of((text_positions, vision.aligner_input_width, vision.aligner_input_width)),
    )
    merger_w1_bias = _vision_add(
        op_id=f"{prefix}merger_w1_bias", deps=(merger_w1.op_id,), stage=stage,
        layer=op_layer, requests=requests,
        shape=(text_positions, local_mid),
        dtype=_op_output_dtype(merger_w1, dtype),
        phase=mode, recipe="catalog_qwen_merger_bias", bias=True,
        semantic_family="qwen_merger_w1_bias",
    )
    merger_gelu = vector_op(
        op_id=f"{prefix}merger_gelu", deps=(merger_w1_bias.op_id,), stage=stage,
        layer=op_layer, requests=requests,
        elements=max(1, text_positions * local_mid),
        ops_per_element=VISION_ACT_OPS_PER_ELEMENT, dtype=dtype,
        shape=Slot.of((text_positions, local_mid)),
        family="gelu", phase=mode, recipe="catalog_qwen_merger_gelu",
    )
    merger = gemm_op(
        op_id=f"{prefix}merger", deps=(merger_gelu.op_id,), stage=stage,
        layer=op_layer, requests=requests, m=text_positions,
        n=vision.out_hidden_size, k=local_mid,
        quant=quant, category="projector", phase=mode,
        family="vision_projector", semantic_family="qwen_merger_w2",
        semantic_shape=Slot.of((text_positions, vision.out_hidden_size, vision.aligner_input_width)),
    )
    proj_ops.extend([merger_w1, merger_w1_bias, merger_gelu, merger])
    merger_ready = merger.op_id
    merger_out_dtype = _op_output_dtype(merger, dtype)
    if proj_tp > 1:
        merger_ar = _vision_allreduce(
            op_id=f"{prefix}merger_allreduce", deps=(merger_ready,),
            stage=stage, layer=op_layer, requests=requests,
            rows=text_positions, cols=vision.out_hidden_size,
            dtype=merger_out_dtype, tp=proj_tp, mode=mode,
            semantic_family="vision_projector_allreduce",
        )
        proj_ops.append(merger_ar)
        merger_ready = merger_ar.op_id
    merger_bias = _vision_add(
        op_id=f"{prefix}merger_bias", deps=(merger_ready,), stage=stage,
        layer=op_layer, requests=requests,
        shape=(text_positions, vision.out_hidden_size),
        dtype=merger_out_dtype,
        phase=mode, recipe="catalog_qwen_merger_bias", bias=True,
    )
    proj_ops.append(merger_bias)
    return proj_ops, merger_bias.op_id


def _lower_vision_projector(
    *, merge_id: str, vision: VisionSpec, text_positions: int,
    dtype: str, quant: QuantSpec, mode: str, requests: tuple[str, ...],
    stage: int, vision_tp: int = 1, prefix: str = "vision.",
    layer: Slot[int] = EMPTY_SLOT, use_postshuffle_norm: bool = False,
) -> tuple[list[OpSpec], str]:
    """Lower the multimodal spatial-merge projector into the language width."""
    op_layer = layer.value_or(vision.layers)
    if int(vision.aligner_hidden_size) > 0 and bool(vision.bias):
        return _lower_biased_aligner_projector(
            merge_id=merge_id, vision=vision, text_positions=text_positions,
            dtype=dtype, quant=quant, mode=mode, requests=requests,
            stage=stage, vision_tp=vision_tp, prefix=prefix, op_layer=op_layer,
            use_postshuffle_norm=use_postshuffle_norm,
        )
    if int(vision.aligner_hidden_size) > 0:
        return _lower_unbiased_patch_merger_projector(
            merge_id=merge_id, vision=vision, text_positions=text_positions,
            dtype=dtype, quant=quant, mode=mode, requests=requests,
            stage=stage, prefix=prefix, op_layer=op_layer,
        )
    return _lower_spatial_merger_projector(
        merge_id=merge_id, vision=vision, text_positions=text_positions,
        dtype=dtype, quant=quant, mode=mode, requests=requests,
        stage=stage, vision_tp=vision_tp, prefix=prefix, op_layer=op_layer,
        use_postshuffle_norm=use_postshuffle_norm,
    )


def lower_media(
    *, model: ModelSpec, runtime: Software, parallel: ParallelSpec,
    quant: QuantSpec, mode: str, views: Sequence[RequestView], stage: int = 0,
    media_tokens_override: Slot[int] = EMPTY_SLOT,
    image_grid_thw: Slot[Sequence[Sequence[int]]] = EMPTY_SLOT,
) -> MediaExpansion:
    media_tokens = media_tokens_override.value_or(0)
    grids = (_media_patch_grids(runtime, views) if not image_grid_thw.present
             else image_patch_grids([list(grid) for grid in image_grid_thw.value]))
    if media_tokens <= 0 and not grids:
        return MediaExpansion()
    view_phases = {view.semantic_phase for view in views}
    if view_phases and view_phases <= {"decode"}:
        # Vision work happens when media is ingested (prefill).  Decode reuses
        # already merged embeddings/positions and must not re-run the tower.
        return MediaExpansion(text_positions=0, patch_tokens=0, ops=[], last="")
    if not model.vision.present:
        raise ModelingError("multimodal_request_without_vision_config")
    vision = model.vision.value
    vision.validate()
    if grids:
        temporal_patch = vision.temporal_patch
        patch_tokens = sum(temporal * height * width for temporal, height, width in grids)
        seq_lens = tuple(
            length for temporal, height, width in grids
            for length in _attention_seq_lens(
                temporal * height * width, height, width, temporal * temporal_patch, vision,
            )
        )
        text_positions = sum(
            _post_merge_positions(temporal * height * width, height, width, temporal * temporal_patch, vision)
            for temporal, height, width in grids
        )
        _, grid_h, grid_w = grids[0] if len(grids) == 1 else (0, 0, 0)
        frames = sum(temporal * temporal_patch for temporal, _, _ in grids)
    else:
        patch_tokens, grid_h, grid_w, frames = media_geometry(runtime, vision, media_tokens=media_tokens)
        post_merge = _post_merge_positions(patch_tokens, grid_h, grid_w, frames, vision)
        text_positions = int(media_tokens) if grid_h == 0 else post_merge
        seq_lens = _attention_seq_lens(patch_tokens, grid_h, grid_w, frames, vision)
    if patch_tokens <= 0:
        raise ModelingError("media_geometry_empty")
    vision_tp = _vision_tp(runtime, parallel, vision)
    requests = _requests(views)
    dtype = model.activation_dtype
    ops: list[OpSpec] = []
    patch_deps: tuple[str, ...] = ()
    if (vision.supports_pixel_normalization_lut and entry_value(runtime.metadata, "mm_device_do_normalize").value_or(False) is True):
        pixels = patch_tokens * vision.patch_input_width
        lut = vector_op(
            op_id="vision.pixel_norm_lut", deps=(), stage=stage, layer=0,
            requests=requests, elements=pixels, ops_per_element=1.0,
            dtype="bf16", family="elementwise", phase=mode, recipe="kimi_pixel_norm_lut",
            semantic_family="pixel_normalization_lut",
            read_bytes_override=Slot.of(pixels + _PIXEL_NORMALIZATION_LUT_ENTRIES * dtype_bytes("bf16")),
            write_bytes_override=Slot.of(pixels * dtype_bytes("bf16")),
        )
        ops.append(lut)
        patch_deps = (lut.op_id,)
    patch = gemm_op(
        op_id="vision.patch_embed", deps=patch_deps, stage=stage, layer=0,
        requests=requests, m=patch_tokens, n=vision.hidden_size,
        k=vision.patch_input_width, quant=quant, category="vision",
        phase=mode, family="vision_patch_embed",
        semantic_family="vision_patch_embedding",
        provenance=OpaqueProvenance.from_pairs((("merge_area", str(vision.merge_area)),)),
        execution=OpExecutionContract(token_work=OpTokenWorkContract(frames=Slot.of(frames), patch_embed_kind=Slot.of('conv3d' if vision.temporal_patch > 1 else 'conv2d'))),
    )
    ops.append(patch)
    last = patch.op_id
    if vision.pos_embed_tokens:
        pos_shape = (patch_tokens, vision.hidden_size)
        pos_elements = math.prod(pos_shape)
        pos = vector_op(
            op_id="vision.pos_embed", deps=(), stage=stage, layer=0,
            requests=requests, elements=pos_elements, ops_per_element=0.0,
            dtype=dtype, family="embedding", phase=mode, recipe="catalog_vision_pos_embed",
            semantic_family="vision_position_embedding", shape=Slot.of(pos_shape),
            read_bytes_override=Slot.of(pos_elements * dtype_bytes(dtype) + patch_tokens * dtype_bytes("int32")),
            execution=OpExecutionContract(token_work=OpTokenWorkContract(pos_embed_tokens=Slot.of(vision.pos_embed_tokens))),
        )
        pos_add = _vision_add(
            op_id="vision.pos_add", deps=(last, pos.op_id), stage=stage, layer=0,
            requests=requests, shape=pos_shape, dtype=dtype, phase=mode,
            recipe="catalog_vision_residual",
        )
        ops.extend((tag_parameter_op(pos, scope="vision"), pos_add))
        last = pos_add.op_id
    head_dim = vision.head_dim
    deepstack_outs: list[str] = []
    for layer in range(vision.layers):
        layer_ops, last = _lower_vision_layer(
            layer=layer, last=last, vision=vision, patch_tokens=patch_tokens,
            seq_lens=seq_lens, head_dim=head_dim, dtype=dtype, quant=quant,
            mode=mode, requests=requests, stage=stage, vision_tp=vision_tp,
        )
        ops.extend(layer_ops)
        for tap_pos, tap_layer in enumerate(vision.deepstack_visual_indexes):
            if tap_layer != layer:
                continue
            tap_prefix = f"vision.deepstack{tap_pos}."
            tap_merge = vector_op(
                op_id=f"{tap_prefix}merge", deps=(last,), stage=stage,
                layer=layer, requests=requests,
                elements=max(1, text_positions * vision.aligner_input_width),
                ops_per_element=0.0, dtype=dtype, family="vision_merge",
                phase=mode, recipe="catalog_vision_merge",
                semantic_family="spatial_merge_concat",
                shape=Slot.of((text_positions, vision.aligner_input_width)),
                provenance=OpaqueProvenance.from_pairs((("merge_area", str(vision.merge_area)),)),
            )
            ops.append(tap_merge)
            tap_ops, tap_last = _lower_vision_projector(
                merge_id=tap_merge.op_id, vision=vision,
                text_positions=text_positions, dtype=dtype, quant=quant,
                mode=mode, requests=requests, stage=stage,
                vision_tp=vision_tp, prefix=tap_prefix, layer=Slot.of(layer),
                use_postshuffle_norm=True,
            )
            ops.extend(tap_ops)
            deepstack_outs.append(tap_last)
    final_norm = vector_op(
        op_id="vision.final_norm", deps=(last,), stage=stage, layer=vision.layers,
        requests=requests, elements=max(1, patch_tokens * vision.hidden_size),
        ops_per_element=VISION_NORM_OPS_PER_ELEMENT, dtype=dtype,
        family="layernorm" if vision.norm_type == "layernorm" else "rmsnorm",
        phase=mode, recipe="catalog_vision_final_norm",
        shape=Slot.of((patch_tokens, vision.hidden_size)),
        execution=OpExecutionContract(token_work=OpTokenWorkContract(tokens=Slot.of(patch_tokens)), pointwise=OpPointwiseContract(reduction_width=Slot.of(vision.hidden_size), norm_type=Slot.of(op_enums.parse_norm_kind(vision.norm_type)), norm_eps=Slot.of(vision.norm_eps))),
    )
    ops.append(final_norm)
    merge_input = final_norm.op_id
    if vision.uses_replicated_patch_merger:
        pre_norm = vector_op(
            op_id="vision.projector_pre_norm", deps=(merge_input,), stage=stage, layer=vision.layers,
            requests=requests, elements=max(1, patch_tokens * vision.hidden_size),
            ops_per_element=VISION_NORM_OPS_PER_ELEMENT, dtype=dtype, family="layernorm",
            phase=mode, recipe="catalog_kimi_projector_pre_norm",
            shape=Slot.of((patch_tokens, vision.hidden_size)),
            execution=OpExecutionContract(token_work=OpTokenWorkContract(tokens=Slot.of(patch_tokens)), pointwise=OpPointwiseContract(reduction_width=Slot.of(vision.hidden_size), norm_type=Slot.of('layernorm'), norm_eps=Slot.of(vision.norm_eps))),
        )
        ops.append(pre_norm)
        merge_input = pre_norm.op_id
    merge_in_elems = max(1, patch_tokens * vision.hidden_size)
    merge_out_elems = max(1, text_positions * vision.aligner_input_width)
    tpool_reduces = _uses_spatial_temporal_tpool(vision) and merge_in_elems > merge_out_elems
    merge_dtype_bytes = dtype_bytes(dtype)
    merge = vector_op(
        op_id="vision.merge", deps=(merge_input,), stage=stage,
        layer=vision.layers, requests=requests,
        elements=max(merge_in_elems, merge_out_elems) if tpool_reduces else merge_out_elems,
        ops_per_element=1.0 if tpool_reduces else 0.0, dtype=dtype, family="vision_merge", phase=mode,
        recipe="catalog_vision_merge",
        semantic_family="temporal_pool_spatial_merge" if tpool_reduces else "spatial_merge_concat",
        shape=Slot.of((text_positions, vision.aligner_input_width)),
        read_bytes_override=Slot.of(float(merge_in_elems) * merge_dtype_bytes) if tpool_reduces else EMPTY_SLOT,
        write_bytes_override=Slot.of(float(merge_out_elems) * merge_dtype_bytes) if tpool_reduces else EMPTY_SLOT,
        provenance=OpaqueProvenance.from_diagnostic("merge_area", str(vision.merge_area)),
    )
    ops.append(merge)
    proj_ops, last = _lower_vision_projector(
        merge_id=merge.op_id, vision=vision, text_positions=text_positions,
        dtype=dtype, quant=quant, mode=mode, requests=requests, stage=stage,
        vision_tp=1 if vision.uses_replicated_patch_merger else vision_tp,
        prefix="vision.", layer=Slot.of(vision.layers),
        use_postshuffle_norm=False,
    )
    ops.extend(proj_ops)
    if deepstack_outs:
        total_streams = 1 + len(deepstack_outs)
        concat = vector_op(
            op_id="vision.deepstack_concat", deps=(last, *deepstack_outs),
            stage=stage, layer=vision.layers, requests=requests,
            elements=max(1, text_positions * vision.out_hidden_size * total_streams),
            ops_per_element=1.0, dtype=dtype, family="vision_merge", phase=mode,
            recipe="catalog_vision_merge",
            semantic_family="deepstack_feature_concat",
            shape=Slot.of((text_positions, vision.out_hidden_size * total_streams)),
            provenance=OpaqueProvenance.from_pairs((("deepstack_visual_indexes", str(vision.deepstack_visual_indexes)),)),
            ports=OpPortContract(materialization_reason=Slot.of('concatenate')),
        )
        ops.append(concat)
        last = concat.op_id
    return MediaExpansion(
        text_positions=text_positions, patch_tokens=patch_tokens,
        grid=(grid_h, grid_w, frames), ops=ops, last=last,
        image_grid_thw=grids,
        notes=("media_text_positions_expand_text_sequence",
               "raw_pixel_processor_semantics_stay_explicit"),
    )


__all__ = ("MediaExpansion", "lower_media", "media_geometry", "media_runtime_metadata")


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
