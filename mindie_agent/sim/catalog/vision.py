# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Vision and Engram specification adapters.

[Role]
  Normalize packed vision QKV widths, merge/aligner geometry, MLP gating and
  Engram table/lookup dimensions.

[Invariants]
  * Vision qkv_width is packed QKV rows; head_dim is query_width/heads.
  * Kimi explicit per-Q width is converted to packed rows once.
  * Engram columns are (max_ngram-1)*heads per table.

[Timeouts & Locks]
  Pure mapping reads.

[Side-Effect Policy]
  No filesystem/network/global mutation.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonValue, Slot
from mindie_agent.sim.schema.json_wire import is_wire_null, normalize_json, wire_array, wire_integer
from mindie_agent.sim.catalog.config import _int
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model_types import (
    EngramSpec,
    EngramTableSpec,
    VisionSpec,
    merge_source,
)

QKV_PROJECTION_COUNT = 3
DEFAULT_IN_CHANNELS = 3


def image_patch_grids(value: JsonValue | Sequence[JsonValue]) -> tuple[tuple[int, int, int], ...]:
    """Normalize the processor's per-item temporal, height and width patch grids."""
    if value is None or value is JsonNull.NULL:
        return ()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ModelingError("image_grid_thw_requires_sequence")
    grids = wire_array(normalize_json(value), "image_grid_thw_requires_sequence")
    if len(grids) == 3 and all(type(extent) is int for extent in grids):
        grids = [list(grids)]
    result: list[tuple[int, int, int]] = []
    for grid in grids:
        parts = wire_array(grid, "image_grid_thw_requires_positive_thw")
        if len(parts) != 3:
            raise ModelingError("image_grid_thw_requires_positive_thw")
        temporal, height, width = parts
        if (type(temporal) is not int or type(height) is not int or type(width) is not int
                or min(temporal, height, width) <= 0):
            raise ModelingError("image_grid_thw_requires_positive_thw")
        result.append((temporal, height, width))
    return tuple(result)


def _token_id(config: Mapping[str, JsonValue], field: str) -> int:
    value = config.get(field, JsonNull.NULL)
    return 0 if not value or is_wire_null(value) else wire_integer(value, f"model_config_invalid:{field}")


def _vision_v41(config: Mapping[str, JsonValue], text: Mapping[str, JsonValue]) -> VisionSpec:
    v = config.get("vision_config")
    if not isinstance(v, Mapping):
        raise ModelingError("model_config_vision_missing")
    hidden = wire_integer(v["hidden_size"], "invalid_hidden_size")
    patch = wire_integer(v["patch_size"], "invalid_patch_size")
    downsample = wire_integer(v.get("downsample_ratio", 1) or 1, "invalid_downsample_ratio")
    return VisionSpec(
        kind="deepseek_v41",
        layers=wire_integer(v["num_hidden_layers"], "invalid_num_hidden_layers"), hidden_size=hidden,
        intermediate_size=wire_integer(v["intermediate_size"], "invalid_intermediate_size"),
        num_heads=wire_integer(v["num_attention_heads"], "invalid_num_attention_heads"), qkv_width=3 * hidden,
        gated_mlp=True, activation="silu", norm_type="layernorm", bias=True,
        patch_size=patch, merge_area=downsample * downsample,
        downsample_ratio=downsample,
        out_hidden_size=wire_integer(text["hidden_size"], "invalid_hidden_size"),
        aligner_hidden_size=wire_integer(text["hidden_size"], "invalid_hidden_size"),
        image_token_id=_token_id(config, "image_token_id"),
        source=merge_source({"vision_config": "deepseek_v41_vision"}),
    )


def _vision_kimi(config: Mapping[str, JsonValue], text: Mapping[str, JsonValue]) -> VisionSpec:
    v = config.get("vision_config")
    if not isinstance(v, Mapping):
        raise ModelingError("model_config_vision_missing")
    merge = wire_array(v.get("merge_kernel_size") or [2, 2], "invalid_merge_kernel_size")
    merge_area = wire_integer(merge[0], "catalog_numeric_value_invalid") * wire_integer(merge[1], "catalog_numeric_value_invalid")
    hidden = wire_integer(v["vt_hidden_size"], "invalid_vt_hidden_size")
    out_h = wire_integer(v.get("text_hidden_size", text["hidden_size"]), "invalid_text_hidden_size")
    return VisionSpec(
        kind="kimi_k3", layers=wire_integer(v["vt_num_hidden_layers"], "invalid_vt_num_hidden_layers"),
        hidden_size=hidden, intermediate_size=wire_integer(v["vt_intermediate_size"], "invalid_vt_intermediate_size"),
        num_heads=wire_integer(v["vt_num_attention_heads"], "invalid_vt_num_attention_heads"),
        qkv_width=3 * wire_integer(v["qkv_hidden_size"], "invalid_qkv_hidden_size"), patch_size=wire_integer(v["patch_size"], "invalid_patch_size"),
        gated_mlp=False, activation="gelu", norm_type="rmsnorm", bias=False,
        merge_area=merge_area, out_hidden_size=out_h,
        aligner_hidden_size=wire_integer(v["vt_intermediate_size"], "invalid_vt_intermediate_size"),
        pos_embed_tokens=wire_integer(v.get("init_pos_emb_height", 0), "invalid_init_pos_emb_height") * wire_integer(v.get("init_pos_emb_width", 0), "invalid_init_pos_emb_width"),
        image_token_id=_token_id(config, "media_placeholder_token_id"),
        source=merge_source({"vision_config": "kimi_k3_vision"}),
    )


def kimi_patch_merger(config: Mapping[str, JsonValue], text: Mapping[str, JsonValue]) -> Slot[VisionSpec]:
    """Read MoonViT geometry from either published K2 vision config layout."""
    vision = config.get("vision_config")
    if not isinstance(vision, dict) or vision.get("mm_projector_type") != "patchmerger":
        return EMPTY_SLOT
    prefix = "vt_" if "vt_hidden_size" in vision else ""
    hidden = wire_integer(vision[f"{prefix}hidden_size"], "catalog_numeric_value_invalid")
    merge_h, merge_w = wire_array(vision["merge_kernel_size"], "invalid_merge_kernel_size")
    return Slot.of(VisionSpec(
        kind="kimi_patch_merger", layers=wire_integer(vision[f"{prefix}num_hidden_layers"], "catalog_numeric_value_invalid"),
        hidden_size=hidden, intermediate_size=wire_integer(vision[f"{prefix}intermediate_size"], "catalog_numeric_value_invalid"),
        num_heads=wire_integer(vision[f"{prefix}num_attention_heads"], "catalog_numeric_value_invalid"),
        qkv_width=QKV_PROJECTION_COUNT * hidden, patch_size=wire_integer(vision["patch_size"], "invalid_patch_size"),
        merge_area=wire_integer(merge_h, "catalog_numeric_value_invalid") * wire_integer(merge_w, "catalog_numeric_value_invalid"), out_hidden_size=wire_integer(text["hidden_size"], "invalid_hidden_size"),
        pos_embed_tokens=wire_integer(vision["init_pos_emb_height"], "invalid_init_pos_emb_height") * wire_integer(vision["init_pos_emb_width"], "invalid_init_pos_emb_width"),
        bias=False, norm_type="layernorm", norm_eps=1e-5,
        image_token_id=_token_id(config, "media_placeholder_token_id"),
        source=merge_source({"vision_config": "moonvit_patchmerger"}),
    ))


def _vision_qwen(config: Mapping[str, JsonValue], text: Mapping[str, JsonValue]) -> VisionSpec:
    v = config.get("vision_config")
    if not isinstance(v, Mapping):
        raise ModelingError("model_config_vision_missing")
    hidden = wire_integer(v["hidden_size"], "invalid_hidden_size")
    merge = wire_integer(v.get("spatial_merge_size", 2) or 2, "invalid_spatial_merge_size")
    out_h = wire_integer(v.get("out_hidden_size", text["hidden_size"]), "invalid_out_hidden_size")
    deepstack_indexes = tuple(wire_integer(idx, "catalog_numeric_value_invalid") for idx in (wire_array(v.get("deepstack_visual_indexes") or [], "invalid_deepstack_visual_indexes")))
    in_channels = wire_integer(v.get("in_channels", v.get("in_chans", DEFAULT_IN_CHANNELS)) or DEFAULT_IN_CHANNELS, "invalid_in_channels")
    return VisionSpec(
        kind="qwen3_5", layers=wire_integer(v["depth"], "invalid_depth"), hidden_size=hidden,
        intermediate_size=wire_integer(v["intermediate_size"], "invalid_intermediate_size"),
        num_heads=wire_integer(v["num_heads"], "invalid_num_heads"), qkv_width=QKV_PROJECTION_COUNT * hidden,
        gated_mlp=False, activation="gelu", norm_type="layernorm", bias=True,
        patch_size=wire_integer(v["patch_size"], "invalid_patch_size"),
        in_channels=in_channels,
        temporal_patch=wire_integer(v.get("temporal_patch_size", 1) or 1, "invalid_temporal_patch_size"),
        merge_area=merge * merge, out_hidden_size=out_h,
        aligner_hidden_size=0,
        pos_embed_tokens=wire_integer(v.get("num_position_embeddings", 0) or 0, "invalid_num_position_embeddings"),
        deepstack=bool(deepstack_indexes),
        deepstack_visual_indexes=deepstack_indexes,
        image_token_id=_token_id(config, "image_token_id"),
        video_token_id=_token_id(config, "video_token_id"),
        source=merge_source({"vision_config": "qwen3_5_vision"}),
    )


def qwen2_5_vision(config: Mapping[str, JsonValue], text: Mapping[str, JsonValue]) -> VisionSpec:
    """Bind the declared Qwen2.5 vision encoder and spatial patch merger."""
    vision = config.get("vision_config")
    if not isinstance(vision, Mapping):
        raise ModelingError("model_config_vision_missing")
    hidden = wire_integer(vision["hidden_size"], "invalid_hidden_size")
    merge = wire_integer(vision["spatial_merge_size"], "invalid_spatial_merge_size")
    out_hidden = wire_integer(vision["out_hidden_size"], "invalid_out_hidden_size")
    if out_hidden != wire_integer(text["hidden_size"], "invalid_hidden_size"):
        raise ModelingError(f"model_config_vision_projector_width_mismatch:{out_hidden}:{text['hidden_size']}")
    spec = VisionSpec(
        kind="qwen2_5_vl", layers=wire_integer(vision["depth"], "invalid_depth"), hidden_size=hidden,
        intermediate_size=wire_integer(vision["intermediate_size"], "invalid_intermediate_size"), num_heads=wire_integer(vision["num_heads"], "invalid_num_heads"),
        qkv_width=QKV_PROJECTION_COUNT * hidden, patch_size=wire_integer(vision["patch_size"], "invalid_patch_size"),
        temporal_patch=wire_integer(vision["temporal_patch_size"], "invalid_temporal_patch_size"),
        in_channels=wire_integer(vision.get("in_channels", vision.get("in_chans", DEFAULT_IN_CHANNELS)), "invalid_in_channels"),
        merge_area=merge * merge, out_hidden_size=out_hidden,
        gated_mlp=True, activation=str(vision["hidden_act"]), norm_type="rmsnorm", bias=True,
        image_token_id=wire_integer(config["image_token_id"], "invalid_image_token_id"), video_token_id=wire_integer(config["video_token_id"], "invalid_video_token_id"),
        source=merge_source({"vision_config": "qwen2_5_vl", "projector": "spatial_patch_merger"}),
    )
    spec.validate()
    return spec


def _engram(c: Mapping[str, JsonValue]) -> Slot[EngramSpec]:
    # Qwen4Exp declares its n-gram memory as per-layer embedding (PLE) ids:
    # 1-based layer ids and 16 prime-sized n-gram heads concatenated per table.
    ple_layers = [wire_integer(v, "catalog_numeric_value_invalid") for v in wire_array(c.get("ple_layer_ids", []) or [], "invalid_ple_layer_ids")]
    if ple_layers:
        from mindie_agent.sim.catalog.qwen4_exp import build_ple_spec
        return Slot.of(build_ple_spec(c))
    layer_ids = [wire_integer(v, "catalog_numeric_value_invalid") for v in wire_array(c.get("engram_layer_ids", []) or [], "invalid_engram_layer_ids")]
    rows = [wire_integer(v, "catalog_numeric_value_invalid") for v in wire_array(c.get("engram_num_embeddings", []) or [], "invalid_engram_num_embeddings")]
    if not layer_ids:
        return EMPTY_SLOT
    if len(layer_ids) != len(rows):
        raise ModelingError("model_config_engram_table_mismatch")
    width = _int(c, "engram_head_dim", 0)
    max_ngram = _int(c, "engram_max_ngram_size", 0)
    heads = _int(c, "engram_n_heads", 0)
    if width <= 0 or max_ngram < 2 or heads <= 0:
        raise ModelingError("model_config_engram_geometry_missing")
    tables = tuple(
        EngramTableSpec(layer_id=layer, table_id=index, rows=row, width=width)
        for index, (layer, row) in enumerate(zip(layer_ids, rows, strict=True))
    )
    return Slot.of(EngramSpec(
        tables=tables, max_ngram=max_ngram, heads=heads, width=width,
        pad_token_id=_int(c, "engram_pad_token_id", 0),
        source=merge_source({"engram_layers": str(len(tables))}),
    ))
