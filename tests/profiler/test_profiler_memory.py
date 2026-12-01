# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Real safetensors headers and P0-P4 memory attribution invariants."""

from __future__ import annotations

import json
import stat
import struct
from pathlib import Path

import pytest

from mindie_agent.profiler.memory.memory_profile import (
    attribute_memory,
    compare_peaks,
    parse_vllm_logs,
    parse_xllm_logs,
    to_bytes,
)
from mindie_agent.profiler.memory.weight_inspector import (
    SafetensorsError,
    UnresolvedShardError,
    classify_shard_strategy,
    classify_tensor,
    compute_per_device_bytes,
    inspect_weights,
    parse_tensor_info,
    read_safetensors_header,
)

GB = 1_000_000_000


def _write_safetensors(path: Path, entries: list[tuple[str, str, list[int], int]]) -> int:
    header: dict[str, object] = {}
    offset = 0
    for name, dtype, shape, size in entries:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\x00" * offset)
    return offset


def _manifest_full() -> dict:
    return {
        "tp": 1,
        "dp": 1,
        "baseline_hbm": {"0": {"used_bytes": 1 * GB, "source_kind": "npu_smi",
                               "measurement_kind": "measured", "is_peak": False}},
        "after_ready_hbm": {"0": {"used_bytes": 4.2 * GB, "source_kind": "npu_smi",
                                  "measurement_kind": "point_observation", "is_peak": False}},
        "after_infer_hbm": {"0": {"used_bytes": 4.25 * GB, "source_kind": "npu_smi",
                                  "measurement_kind": "measured_peak", "is_peak": True}},
        "msprof_components": {
            "APP": {"bytes": 4.3 * GB},
            "HCCL": {"bytes": 100_000_000},
            "RUNTIME": {"bytes": 50_000_000},
            "SLOG": {"bytes": 10_000_000},
        },
        "vllm_info": {
            "weights_bytes": 2 * GB,
            "kv_cache_bytes": 1 * GB,
            "graph_capture_bytes": 100_000_000,
        },
        "weight_manifest": {"status": "ok", "tp": 1, "per_device_bytes": 3 * GB},
        "model_config": {
            "hidden_size": 8,
            "num_hidden_layers": 1,
            "vocab_size": 8,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 4,
            "intermediate_size": 16,
        },
    }


def _components(device: dict) -> dict[str, dict]:
    return {item["key"]: item for item in device["components"]}


def test_safetensors_headers_are_read_only_and_sharded_per_device(tmp_path: Path):
    first = tmp_path / "model-00001.safetensors"
    second = tmp_path / "model-00002.safetensors"
    _write_safetensors(first, [
        ("model.embed_tokens.weight", "F16", [4, 2], 16),
        ("model.layers.0.self_attn.q_proj.weight", "F16", [4, 2], 16),
        ("model.layers.0.mlp.experts.0.w1.weight", "F16", [4, 2], 16),
    ])
    _write_safetensors(second, [("model.norm.weight", "F16", [4], 8)])
    first.chmod(0o444)

    header, header_bytes, payload_bytes = read_safetensors_header(first, with_sizes=True)
    assert header["model.embed_tokens.weight"]["data_offsets"] == [0, 16]
    assert header_bytes > 8
    assert payload_bytes == 48

    result = inspect_weights(tmp_path, tp=2, dp=1, enable_expert_parallel=True)
    assert result["status"] == "ok"
    assert result["source"] == "safetensors_file_headers"
    assert result["read_only"] is True
    assert result["total_tensors"] == 4
    assert result["total_bytes"] == 56
    # embedding 8 + q_proj 8 + expert 8 + replicated norm 8
    assert result["per_device_bytes"] == 32
    assert stat.S_IMODE(first.stat().st_mode) == 0o444
    categories = {item["category"] for item in result["categories"]}
    assert {"embedding", "attn_q", "moe_expert", "norm"} <= categories


def test_safetensors_invalid_ranges_and_truncation_are_explicit(tmp_path: Path):
    overlapping = {
        "a": {"dtype": "F16", "shape": [4], "data_offsets": [0, 8]},
        "b": {"dtype": "F16", "shape": [4], "data_offsets": [4, 12]},
    }
    with pytest.raises(SafetensorsError):
        parse_tensor_info(overlapping, payload_bytes=12)

    with pytest.raises(SafetensorsError):
        parse_tensor_info(
            {"a": {"dtype": "F16", "shape": [4], "data_offsets": [0, 80]}},
            payload_bytes=8,
        )

    truncated = tmp_path / "truncated.safetensors"
    raw = json.dumps({"a": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}).encode()
    truncated.write_bytes(struct.pack("<Q", len(raw) + 10) + raw)
    with pytest.raises(SafetensorsError):
        read_safetensors_header(truncated)

    empty = tmp_path / "empty"
    empty.mkdir()
    assert inspect_weights(empty)["status"] == "error"


def test_unresolved_weight_tensors_do_not_guess_shard_strategy(tmp_path: Path):
    assert classify_tensor("mystery.weight") == "other"
    assert classify_tensor("model.layers.0.self_attn.rotary_emb.inv_freq") == "attn_other"
    assert classify_tensor("model.layers.0.block_sparse_moe.extra.weight") == "moe_other"
    assert classify_tensor("mtp.layers.0.foo.weight") == "mtp_other"
    with pytest.raises(UnresolvedShardError, match="mystery.weight") as caught:
        classify_shard_strategy("mystery.weight", "other")
    assert caught.value.names == ["mystery.weight"]
    with pytest.raises(UnresolvedShardError, match="rotary_emb"):
        classify_shard_strategy("model.layers.0.self_attn.rotary_emb.inv_freq", "attn_other")

    path = tmp_path / "model.safetensors"
    _write_safetensors(path, [
        ("model.embed_tokens.weight", "F16", [4, 2], 16),
        ("model.layers.0.self_attn.rotary_emb.inv_freq", "F32", [2], 8),
        ("mystery.weight", "F16", [4, 2], 16),
    ])
    result = inspect_weights(tmp_path, tp=2)
    assert result["status"] == "error"
    assert "per_device_bytes" not in result
    assert result["unresolved_shard_tensors"] == [
        "model.layers.0.self_attn.rotary_emb.inv_freq",
        "mystery.weight",
    ]
    assert "rotary_emb.inv_freq" in result["error"]
    assert "mystery.weight" in result["error"]

    with pytest.raises(UnresolvedShardError) as compute_caught:
        compute_per_device_bytes(
            [
                {"name": "model.embed_tokens.weight", "byte_size": 16, "category": "embedding"},
                {"name": "mystery.weight", "byte_size": 16},
                {"name": "mtp.layers.0.foo.weight", "byte_size": 8},
            ],
            tp=2,
        )
    assert compute_caught.value.names == ["mystery.weight", "mtp.layers.0.foo.weight"]


def test_wide_mtp_attn_does_not_guess_col_parallel_per_device_bytes(tmp_path: Path):
    rotary = "model.layers.0.mtp.self_attn.rotary_emb.inv_freq"
    assert classify_tensor(rotary) == "mtp_other"
    with pytest.raises(UnresolvedShardError, match="rotary_emb"):
        classify_shard_strategy(rotary, "mtp_attn")
    with pytest.raises(UnresolvedShardError):
        classify_shard_strategy("model.layers.0.linear_attn.mystery", "linear_attn_param")
    with pytest.raises(UnresolvedShardError):
        classify_shard_strategy("model.layers.0.mlp.foo.weight", "ffn")
    with pytest.raises(UnresolvedShardError):
        classify_shard_strategy("model.layers.0.mtp.fc.mystery", "mtp_fc")

    q_proj = "model.layers.0.mtp.self_attn.q_proj.weight"
    assert classify_tensor(q_proj) == "mtp_attn"
    assert classify_shard_strategy(q_proj, "mtp_attn") == "col_parallel"

    path = tmp_path / "model.safetensors"
    _write_safetensors(path, [(rotary, "F16", [8], 16)])
    result = inspect_weights(tmp_path, tp=4)
    assert result["status"] == "error"
    assert "per_device_bytes" not in result
    assert result["unresolved_shard_tensors"] == [rotary]


def test_known_qwen_tensors_keep_explicit_shard_rules(tmp_path: Path):
    q_norm = "model.layers.0.self_attn.q_norm.weight"
    a_log = "model.layers.0.linear_attn.A_log"
    dt_bias = "model.layers.0.linear_attn.dt_bias"
    la_norm = "model.layers.0.linear_attn.norm.weight"
    in_proj_a = "model.layers.0.linear_attn.in_proj_a.weight"
    in_proj_b = "model.layers.0.linear_attn.in_proj_b.weight"
    mtp_fc = "mtp.fc.weight"
    assert classify_tensor(q_norm) == "norm"
    assert classify_shard_strategy(q_norm, "norm") == "replicated"
    assert classify_tensor(a_log) == "linear_attn_param"
    assert classify_shard_strategy(a_log, "linear_attn_param") == "col_parallel"
    assert classify_tensor(dt_bias) == "linear_attn_param"
    assert classify_shard_strategy(dt_bias, "linear_attn_param") == "col_parallel"
    assert classify_tensor(la_norm) == "linear_attn_param"
    assert classify_shard_strategy(la_norm, "linear_attn_param") == "replicated"
    assert classify_tensor(in_proj_a) == "linear_attn_qkv"
    assert classify_shard_strategy(in_proj_a, "linear_attn_qkv") == "col_parallel"
    assert classify_tensor(in_proj_b) == "linear_attn_qkv"
    assert classify_shard_strategy(in_proj_b, "linear_attn_qkv") == "col_parallel"
    assert classify_tensor(mtp_fc) == "mtp_fc"
    assert classify_shard_strategy(mtp_fc, "mtp_fc") == "col_parallel"

    path = tmp_path / "model.safetensors"
    _write_safetensors(path, [
        (q_norm, "F16", [8], 16),
        (a_log, "F32", [4], 16),
        (dt_bias, "F32", [4], 16),
        (la_norm, "F16", [8], 16),
        (in_proj_a, "F16", [4, 2], 16),
        (in_proj_b, "F16", [4, 2], 16),
        (mtp_fc, "F16", [4, 2], 16),
    ])
    result = inspect_weights(tmp_path, tp=4)
    assert result["status"] == "ok"
    # q_norm 16 + linear_attn.norm 16 replicated + A_log/dt_bias/in_proj_a/b/mtp.fc 16/4 each
    assert result["per_device_bytes"] == 52.0


def test_projection_name_boundaries_do_not_forge_per_device_bytes(tmp_path: Path):
    fake = "model.layers.0.self_attn.not_q_proj.weight"
    assert classify_tensor(fake) == "attn_other"
    with pytest.raises(UnresolvedShardError):
        classify_shard_strategy(fake, "attn_q")
    assert classify_tensor("model.layers.0.mlp.not_gate_proj.weight") == "ffn"
    with pytest.raises(UnresolvedShardError):
        classify_shard_strategy("model.layers.0.mlp.not_gate_proj.weight", "ffn")
    assert classify_tensor("model.layers.0.mtp.self_attn.not_q_proj.weight") == "mtp_other"

    path = tmp_path / "model.safetensors"
    _write_safetensors(path, [(fake, "F16", [8], 16)])
    result = inspect_weights(tmp_path, tp=4)
    assert result["status"] == "error"
    assert "per_device_bytes" not in result
    assert result["unresolved_shard_tensors"] == [fake]


def test_vision_projection_names_use_path_segments_not_substrings(tmp_path: Path):
    qkv_buffer = "visual.encoder.mystery_qkv_buffer"
    fake_proj = "visual.encoder.not_q_proj.weight"
    real_qkv = "visual.attn.qkv.weight"
    real_proj = "visual.attn.proj.weight"
    norm1 = "visual.blocks.0.norm1.weight"
    norm2 = "visual.blocks.0.norm2.weight"
    assert classify_tensor(qkv_buffer) == "vision"
    assert classify_tensor(fake_proj) == "vision"
    with pytest.raises(UnresolvedShardError):
        classify_shard_strategy(qkv_buffer, "vision")
    with pytest.raises(UnresolvedShardError):
        classify_shard_strategy(fake_proj, "vision")
    assert classify_shard_strategy(real_qkv, "vision") == "col_parallel"
    assert classify_shard_strategy(real_proj, "vision") == "row_parallel"
    assert classify_shard_strategy(norm1, "vision") == "replicated"
    assert classify_shard_strategy(norm2, "vision") == "replicated"

    path = tmp_path / "forged.safetensors"
    _write_safetensors(path, [
        (qkv_buffer, "F16", [8], 16),
        (fake_proj, "F16", [8], 16),
    ])
    result = inspect_weights(tmp_path, tp=4)
    assert result["status"] == "error"
    assert "per_device_bytes" not in result
    assert result["unresolved_shard_tensors"] == [qkv_buffer, fake_proj]

    ok_dir = tmp_path / "ok"
    ok_dir.mkdir()
    _write_safetensors(ok_dir / "model.safetensors", [
        (norm1, "F16", [8], 16),
        (norm2, "F16", [8], 16),
        (real_qkv, "F16", [4, 2], 16),
    ])
    ok = inspect_weights(ok_dir, tp=4)
    assert ok["status"] == "ok"
    # two ViT norms 16 each replicated + qkv 16/4
    assert ok["per_device_bytes"] == 36.0


def test_clip_vision_qkv_out_proj_and_layer_norm_keep_explicit_shards(tmp_path: Path):
    q_proj = "vision_model.encoder.layers.0.self_attn.q_proj.weight"
    k_proj = "vision_model.encoder.layers.0.self_attn.k_proj.weight"
    v_proj = "vision_model.encoder.layers.0.self_attn.v_proj.weight"
    out_proj = "vision_model.encoder.layers.0.self_attn.out_proj.weight"
    ln1 = "vision_model.encoder.layers.0.layer_norm1.weight"
    ln2 = "vision_model.encoder.layers.0.layer_norm2.weight"
    fake = "visual.encoder.not_q_proj.weight"
    assert classify_tensor(q_proj) == "vision"
    assert classify_shard_strategy(q_proj, "vision") == "col_parallel"
    assert classify_shard_strategy(k_proj, "vision") == "col_parallel"
    assert classify_shard_strategy(v_proj, "vision") == "col_parallel"
    assert classify_shard_strategy(out_proj, "vision") == "row_parallel"
    assert classify_shard_strategy(ln1, "vision") == "replicated"
    assert classify_shard_strategy(ln2, "vision") == "replicated"
    with pytest.raises(UnresolvedShardError):
        classify_shard_strategy(fake, "vision")

    path = tmp_path / "model.safetensors"
    _write_safetensors(path, [
        (q_proj, "F16", [4, 2], 16),
        (k_proj, "F16", [4, 2], 16),
        (v_proj, "F16", [4, 2], 16),
        (out_proj, "F16", [4, 2], 16),
        (ln1, "F16", [8], 16),
        (ln2, "F16", [8], 16),
    ])
    result = inspect_weights(tmp_path, tp=4)
    assert result["status"] == "ok"
    # q/k/v/out 16/4 each + two CLIP layer_norms 16 replicated
    assert result["per_device_bytes"] == 48.0


def test_clip_vision_embeddings_and_pre_post_layernorm_keep_explicit_shards(tmp_path: Path):
    cls = "vision_model.embeddings.class_embedding"
    patch = "vision_model.embeddings.patch_embedding.weight"
    pos = "vision_model.embeddings.position_embedding.weight"
    pre = "vision_model.pre_layrnorm.weight"
    post = "vision_model.post_layernorm.weight"
    fake = "visual.encoder.not_class_embedding.weight"
    assert classify_tensor(cls) == "vision"
    assert classify_shard_strategy(cls, "vision") == "replicated"
    assert classify_shard_strategy(patch, "vision") == "replicated"
    assert classify_shard_strategy(pos, "vision") == "replicated"
    assert classify_shard_strategy(pre, "vision") == "replicated"
    assert classify_shard_strategy(post, "vision") == "replicated"
    with pytest.raises(UnresolvedShardError):
        classify_shard_strategy(fake, "vision")

    path = tmp_path / "model.safetensors"
    _write_safetensors(path, [
        (cls, "F16", [8], 16),
        (patch, "F16", [8], 16),
        (pos, "F16", [8], 16),
        (pre, "F16", [8], 16),
        (post, "F16", [8], 16),
    ])
    result = inspect_weights(tmp_path, tp=4)
    assert result["status"] == "ok"
    assert "per_device_bytes" in result
    # five CLIP embedding/norm tensors 16 each replicated
    assert result["per_device_bytes"] == 80.0


def test_standard_vit_patch_embeddings_and_layernorm_keep_explicit_shards(tmp_path: Path):
    patch_w = "vit.embeddings.patch_embeddings.projection.weight"
    patch_b = "vit.embeddings.patch_embeddings.projection.bias"
    ln_before_w = "vit.encoder.layer.0.layernorm_before.weight"
    ln_before_b = "vit.encoder.layer.0.layernorm_before.bias"
    ln_after_w = "vit.encoder.layer.0.layernorm_after.weight"
    ln_after_b = "vit.encoder.layer.0.layernorm_after.bias"
    query = "vit.encoder.layer.0.attention.attention.query.weight"
    fake = "vit.encoder.not_patch_embeddings.weight"
    assert classify_tensor(patch_w) == "vision"
    assert classify_shard_strategy(patch_w, "vision") == "replicated"
    assert classify_shard_strategy(patch_b, "vision") == "replicated"
    assert classify_shard_strategy(ln_before_w, "vision") == "replicated"
    assert classify_shard_strategy(ln_before_b, "vision") == "replicated"
    assert classify_shard_strategy(ln_after_w, "vision") == "replicated"
    assert classify_shard_strategy(ln_after_b, "vision") == "replicated"
    assert classify_shard_strategy(query, "vision") == "col_parallel"
    with pytest.raises(UnresolvedShardError):
        classify_shard_strategy(fake, "vision")

    path = tmp_path / "model.safetensors"
    _write_safetensors(path, [
        (patch_w, "F16", [8], 16),
        (patch_b, "F16", [8], 16),
        (ln_before_w, "F16", [8], 16),
        (ln_before_b, "F16", [8], 16),
        (ln_after_w, "F16", [8], 16),
        (ln_after_b, "F16", [8], 16),
        (query, "F16", [4, 2], 16),
    ])
    result = inspect_weights(tmp_path, tp=4)
    assert result["status"] == "ok"
    assert "per_device_bytes" in result
    # six ViT embed/norm tensors 16 each replicated + attention.query 16/4
    assert result["per_device_bytes"] == 100.0


def test_standard_vit_attention_ffn_and_tokens_keep_explicit_shards(tmp_path: Path):
    query = "vit.encoder.layer.0.attention.attention.query.weight"
    key = "vit.encoder.layer.0.attention.attention.key.weight"
    value = "vit.encoder.layer.0.attention.attention.value.weight"
    attn_dense = "vit.encoder.layer.0.attention.output.dense.weight"
    ffn_up = "vit.encoder.layer.0.intermediate.dense.weight"
    ffn_down = "vit.encoder.layer.0.output.dense.weight"
    cls_token = "vit.embeddings.cls_token"
    position = "vit.embeddings.position_embeddings"
    fake_query = "vit.encoder.not_query.weight"
    fake_dense = "vit.encoder.not_dense.weight"
    fake_cls = "vit.embeddings.not_cls_token"
    assert classify_tensor(query) == "vision"
    assert classify_shard_strategy(query, "vision") == "col_parallel"
    assert classify_shard_strategy(key, "vision") == "col_parallel"
    assert classify_shard_strategy(value, "vision") == "col_parallel"
    assert classify_shard_strategy(attn_dense, "vision") == "row_parallel"
    assert classify_shard_strategy(ffn_up, "vision") == "col_parallel"
    assert classify_shard_strategy(ffn_down, "vision") == "row_parallel"
    assert classify_shard_strategy(cls_token, "vision") == "replicated"
    assert classify_shard_strategy(position, "vision") == "replicated"
    with pytest.raises(UnresolvedShardError):
        classify_shard_strategy(fake_query, "vision")
    with pytest.raises(UnresolvedShardError):
        classify_shard_strategy(fake_dense, "vision")
    with pytest.raises(UnresolvedShardError):
        classify_shard_strategy(fake_cls, "vision")

    path = tmp_path / "model.safetensors"
    _write_safetensors(path, [
        (cls_token, "F16", [8], 16),
        (position, "F16", [8], 16),
        (query, "F16", [4, 2], 16),
        (key, "F16", [4, 2], 16),
        (value, "F16", [4, 2], 16),
        (attn_dense, "F16", [4, 2], 16),
        (ffn_up, "F16", [4, 2], 16),
        (ffn_down, "F16", [4, 2], 16),
    ])
    result = inspect_weights(tmp_path, tp=4)
    assert result["status"] == "ok"
    assert "per_device_bytes" in result
    # cls_token + position_embeddings 16 each replicated;
    # query/key/value/intermediate.dense col 16/4; attention/FFN dense row 16/4
    assert result["per_device_bytes"] == 56.0


def test_vit_classifier_and_mask_token_keep_explicit_shards(tmp_path: Path):
    query = "vit.encoder.layer.0.attention.attention.query.weight"
    cls_w = "classifier.weight"
    cls_b = "classifier.bias"
    mask = "vit.embeddings.mask_token"
    score = "score.weight"
    fake_cls = "not_classifier.weight"
    fake_mask = "vit.embeddings.not_mask_token"
    assert classify_tensor(cls_w) == "lm_head"
    assert classify_shard_strategy(cls_w, "lm_head") == "replicated"
    assert classify_tensor(cls_b) == "lm_head"
    assert classify_shard_strategy(cls_b, "lm_head") == "replicated"
    assert classify_tensor(score) == "lm_head"
    assert classify_shard_strategy(score, "lm_head") == "replicated"
    assert classify_tensor(mask) == "vision"
    assert classify_shard_strategy(mask, "vision") == "replicated"
    assert classify_tensor(fake_cls) == "other"
    with pytest.raises(UnresolvedShardError):
        classify_shard_strategy(fake_cls, "other")
    with pytest.raises(UnresolvedShardError):
        classify_shard_strategy(fake_mask, "vision")

    path = tmp_path / "model.safetensors"
    _write_safetensors(path, [
        (query, "F16", [4, 2], 16),
        (cls_w, "F16", [3, 8], 48),
        (cls_b, "F16", [3], 6),
        (mask, "F16", [8], 16),
    ])
    result = inspect_weights(tmp_path, tp=4)
    assert result["status"] == "ok"
    assert "per_device_bytes" in result
    # encoder query col 16/4 + classifier F16[3,8]+[3] replicated + mask_token 16
    assert result["per_device_bytes"] == 74.0


def test_llava_multi_modal_projector_linear_keeps_explicit_shards(tmp_path: Path):
    linear_1 = "model.multi_modal_projector.linear_1.weight"
    linear_2 = "model.multi_modal_projector.linear_2.weight"
    fake = "model.not_multi_modal_projector.linear_1.weight"
    assert classify_tensor(linear_1) == "vision"
    assert classify_shard_strategy(linear_1, "vision") == "col_parallel"
    assert classify_tensor(linear_2) == "vision"
    assert classify_shard_strategy(linear_2, "vision") == "row_parallel"
    assert classify_tensor(fake) == "other"
    with pytest.raises(UnresolvedShardError):
        classify_shard_strategy(fake, "other")

    path = tmp_path / "model.safetensors"
    _write_safetensors(path, [
        (linear_1, "F16", [4, 2], 16),
        (linear_2, "F16", [4, 2], 16),
    ])
    result = inspect_weights(tmp_path, tp=4)
    assert result["status"] == "ok"
    assert "per_device_bytes" in result
    # linear_1 col 16/4 + linear_2 row 16/4
    assert result["per_device_bytes"] == 8.0


def test_deepseek_mla_known_tensors_are_not_fatal_unresolved(tmp_path: Path):
    q_a_ln = "model.layers.0.self_attn.q_a_layernorm.weight"
    kv_a_mqa = "model.layers.0.self_attn.kv_a_proj_with_mqa.weight"
    kv_a = "model.layers.0.self_attn.kv_a_proj.weight"
    kv_b = "model.layers.0.self_attn.kv_b_proj.weight"
    q_a = "model.layers.0.self_attn.q_a_proj.weight"
    assert classify_tensor(q_a_ln) == "norm"
    assert classify_shard_strategy(q_a_ln, "norm") == "replicated"
    assert classify_tensor(kv_a_mqa) == "attn_kv_compress"
    assert classify_shard_strategy(kv_a_mqa, "attn_kv_compress") == "col_parallel"
    assert classify_tensor(kv_a) == "attn_kv_compress"
    assert classify_shard_strategy(kv_a, "attn_kv_compress") == "col_parallel"
    assert classify_tensor(kv_b) == "attn_kv_compress"
    assert classify_shard_strategy(kv_b, "attn_kv_compress") == "col_parallel"
    assert classify_shard_strategy(q_a, "attn_q") == "col_parallel"

    path = tmp_path / "model.safetensors"
    _write_safetensors(path, [
        (q_a_ln, "F16", [8], 16),
        (kv_a_mqa, "F16", [4, 2], 16),
        (kv_a, "F16", [4, 2], 16),
    ])
    result = inspect_weights(tmp_path, tp=4)
    assert result["status"] == "ok"
    assert "per_device_bytes" in result
    # q_a_layernorm 16 replicated + two MLA compress 16/4 each
    assert result["per_device_bytes"] == 24.0


def test_qwen3_next_fused_in_proj_and_vision_mlp_merger_keep_explicit_shards(tmp_path: Path):
    qkvz = "model.layers.0.linear_attn.in_proj_qkvz.weight"
    ba = "model.layers.0.linear_attn.in_proj_ba.weight"
    fc1 = "visual.blocks.0.mlp.fc1.weight"
    fc2 = "visual.blocks.0.mlp.fc2.weight"
    gate = "visual.blocks.0.mlp.gate_proj.weight"
    merger0 = "visual.merger.mlp.0.weight"
    merger2 = "visual.merger.mlp.2.weight"
    ln_q = "visual.merger.ln_q.weight"
    fake_fc1 = "visual.encoder.not_fc1.weight"
    assert classify_tensor(qkvz) == "linear_attn_qkv"
    assert classify_shard_strategy(qkvz, "linear_attn_qkv") == "col_parallel"
    assert classify_tensor(ba) == "linear_attn_qkv"
    assert classify_shard_strategy(ba, "linear_attn_qkv") == "col_parallel"
    assert classify_shard_strategy(fc1, "vision") == "col_parallel"
    assert classify_shard_strategy(fc2, "vision") == "row_parallel"
    assert classify_shard_strategy(gate, "vision") == "col_parallel"
    assert classify_shard_strategy(merger0, "vision") == "col_parallel"
    assert classify_shard_strategy(merger2, "vision") == "row_parallel"
    assert classify_shard_strategy(ln_q, "vision") == "replicated"
    with pytest.raises(UnresolvedShardError):
        classify_shard_strategy(fake_fc1, "vision")

    path = tmp_path / "model.safetensors"
    _write_safetensors(path, [
        (qkvz, "F16", [4, 2], 16),
        (ba, "F16", [4, 2], 16),
        (fc1, "F16", [4, 2], 16),
        (fc2, "F16", [4, 2], 16),
        (merger0, "F16", [4, 2], 16),
        (merger2, "F16", [4, 2], 16),
        (ln_q, "F16", [8], 16),
    ])
    result = inspect_weights(tmp_path, tp=4)
    assert result["status"] == "ok"
    # six col/row 16/4 + merger ln_q 16 replicated
    assert result["per_device_bytes"] == 40.0

    forged_dir = tmp_path / "forged"
    forged_dir.mkdir()
    _write_safetensors(forged_dir / "model.safetensors", [(fake_fc1, "F16", [8], 16)])
    forged = inspect_weights(forged_dir, tp=4)
    assert forged["status"] == "error"
    assert "per_device_bytes" not in forged
    assert forged["unresolved_shard_tensors"] == [fake_fc1]


def test_shared_expert_gate_and_dense_mtp_ffn_keep_explicit_shards(tmp_path: Path):
    gate = "model.layers.0.mlp.shared_expert_gate.weight"
    mtp_gate = "model.layers.0.mtp.mlp.shared_expert_gate.weight"
    shared_ffn = "model.layers.0.mlp.shared_expert.gate_proj.weight"
    mtp_g = "mtp.layers.0.mlp.gate_proj.weight"
    mtp_u = "mtp.layers.0.mlp.up_proj.weight"
    mtp_d = "mtp.layers.0.mlp.down_proj.weight"
    mtp_w1 = "model.layers.0.mtp.feed_forward.w1.weight"
    unknown = "mtp.layers.0.mlp.foo.weight"
    assert classify_tensor(gate) == "moe_gate"
    assert classify_shard_strategy(gate, "moe_gate") == "replicated"
    assert classify_tensor(mtp_gate) == "mtp_gate"
    assert classify_shard_strategy(mtp_gate, "mtp_gate") == "replicated"
    assert classify_tensor(shared_ffn) == "moe_shared_expert"
    assert classify_shard_strategy(shared_ffn, "moe_shared_expert") == "col_parallel"
    assert classify_tensor(mtp_g) == "ffn"
    assert classify_shard_strategy(mtp_g, "ffn") == "col_parallel"
    assert classify_tensor(mtp_u) == "ffn"
    assert classify_shard_strategy(mtp_u, "ffn") == "col_parallel"
    assert classify_tensor(mtp_d) == "ffn"
    assert classify_shard_strategy(mtp_d, "ffn") == "row_parallel"
    assert classify_tensor(mtp_w1) == "ffn"
    assert classify_shard_strategy(mtp_w1, "ffn") == "col_parallel"
    assert classify_tensor(unknown) == "mtp_other"
    with pytest.raises(UnresolvedShardError):
        classify_shard_strategy(unknown, "mtp_other")

    path = tmp_path / "model.safetensors"
    _write_safetensors(path, [
        (gate, "F16", [8], 16),
        (mtp_g, "F16", [4, 2], 16),
        (mtp_u, "F16", [4, 2], 16),
        (mtp_d, "F16", [4, 2], 16),
    ])
    result = inspect_weights(tmp_path, tp=4)
    assert result["status"] == "ok"
    # shared_expert_gate 16 replicated + three dense MTP FFN 16/4
    assert result["per_device_bytes"] == 28.0


def test_p0_p4_priority_containers_overlap_and_residual_target():
    result = attribute_memory(_manifest_full(), residual_target_bytes=200 * 1024 * 1024)
    assert result["status"] == "ok"
    assert result["target_met"] is True
    device = result["devices"][0]
    components = _components(device)
    assert set(components) == {
        "baseline_observed", "weights", "kv_cache", "graph", "hccl", "runtime", "slog", "activation",
    }
    assert components["weights"]["source"]["priority"] == "P2"
    assert components["baseline_observed"]["source"]["priority"] == "P1"
    assert components["hccl"]["source"]["priority"] == "P0"
    assert components["kv_cache"]["source"]["priority"] == "P2"
    assert components["activation"]["phase"] == "inference_peak"
    assert components["baseline_observed"]["included_in_sum"] is True
    assert components["hccl"]["included_in_sum"] is False
    assert components["activation"]["included_in_sum"] is False
    assert device["known_sum_bytes"] == 4_100_000_000
    assert device["residual"]["bytes"] == 150_000_000
    assert device["residual"]["status"] == "within_target"
    assert device["residual"]["target_met"] is True
    assert device["residual"]["coverage"] == "complete"
    assert {item["key"] for item in device["references"]} == {"hccl", "runtime", "slog", "activation"}

    # P3/P4 are alternatives for the same logical weights, never added.
    assert [item["key"] for item in device["containers"]] == ["process_total"]
    assert device["containers"][0]["bytes"] == 4_300_000_000
    assert device["containers"][0]["included_in_sum"] is False
    excluded = {(item["key"], item["excluded_priority"]) for item in device["excluded_claims"]}
    assert ("weights", "P3") in excluded
    assert ("weights", "P4") in excluded
    assert device["cross_validation"]["msprof_app_bytes"] == 4_300_000_000
    assert device["cross_validation"]["app_minus_additive_component_sum_bytes"] == 4_300_000_000 - 4_100_000_000

    strict = attribute_memory(_manifest_full(), residual_target_bytes=1)
    strict_device = strict["devices"][0]
    assert strict_device["residual"]["bytes"] == 150_000_000
    assert strict_device["residual"]["status"] == "above_target"
    assert strict_device["residual"]["target_met"] is False
    assert strict["status"] == "partial"


def test_negative_residual_is_reported_not_clamped_or_rounded_to_pass():
    B = 1_000_000_000
    manifest = {
        "baseline_hbm": {"0": {"used_bytes": 1 * B, "source_kind": "npu_smi", "is_peak": False}},
        "after_ready_hbm": {"0": {"used_bytes": 4.0 * B, "source_kind": "npu_smi", "is_peak": False}},
        "after_infer_hbm": {"0": {"used_bytes": 6.0 * B, "source_kind": "npu_smi",
                                  "measurement_kind": "measured_peak", "is_peak": True}},
        "msprof_components": {
            "APP": {"bytes": 4.0 * B},
            "HCCL": {"bytes": 100_000_000},
            "RUNTIME": {"bytes": 50_000_000},
            "SLOG": {"bytes": 10_000_000},
        },
        "vllm_info": {
            "weights_bytes": 6 * B,
            "kv_cache_bytes": 1 * B,
            "graph_capture_bytes": 100_000_000,
        },
    }
    device = attribute_memory(manifest, residual_target_bytes=200 * 1024 * 1024)["devices"][0]
    assert device["known_sum_bytes"] == 8_100_000_000
    assert device["residual"]["bytes"] == -2_100_000_000
    assert device["residual"]["status"] == "negative"
    assert device["residual"]["negative_overage_bytes"] == 2_100_000_000
    assert device["residual"]["target_met"] is False


def test_missing_sources_stay_missing_and_do_not_fill_zero():
    B = 1_000_000_000
    manifest = {
        "after_ready_hbm": {"0": {"used_bytes": 1 * B}},
        "weight_manifest": {"status": "ok", "tp": 1, "per_device_bytes": 500_000_000},
        "vllm_info": {"kv_cache_bytes": 100_000_000},
    }
    device = attribute_memory(manifest, residual_target_bytes=1 * 1024 ** 3)["devices"][0]
    assert "baseline_observed" not in _components(device)
    assert device["residual"]["bytes"] == 400_000_000
    assert device["residual"]["status"] == "within_target"
    assert device["residual"]["coverage"] == "partial"
    assert device["residual"]["target_met"] is False
    codes = {item["code"] for item in device["missing_sources"]}
    assert {"baseline_snapshot_missing", "msprof_components_missing", "target_not_measured_peak"} <= codes
    assert device["components"][0]["bytes"] > 0


def test_p4_config_estimate_is_reference_only_and_cannot_pass():
    B = 1_000_000_000
    manifest = {
        "baseline_hbm": {"0": {"used_bytes": 1 * B}},
        "after_ready_hbm": {"0": {"used_bytes": 1 * B}},
        "vllm_info": {"kv_cache_bytes": 100_000_000},
        "model_config": {
            "hidden_size": 8,
            "num_hidden_layers": 1,
            "vocab_size": 8,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 4,
            "intermediate_size": 16,
        },
    }
    device = attribute_memory(manifest, residual_target_bytes=1 * 1024 ** 3)["devices"][0]
    weights = _components(device)["weights"]
    assert weights["source"]["priority"] == "P4"
    assert weights["peak"]["kind"] == "reference"
    assert "weights_measured_missing" in {item["code"] for item in device["missing_sources"]}
    assert device["residual"]["target_met"] is False


def test_requested_inference_peak_without_inference_snapshot_cannot_pass():
    manifest = _manifest_full()
    manifest.pop("after_infer_hbm")
    device = attribute_memory(manifest, target_phase="inference_peak")["devices"][0]
    assert device["target_phase_requested"] == "inference_peak"
    assert device["target_phase"] == "ready"
    assert device["residual"]["coverage"] == "partial"
    assert device["residual"]["target_met"] is False
    assert "target_phase_unavailable" in {item["code"] for item in device["missing_sources"]}


def test_sampled_peak_is_explicit_and_can_pass_only_with_complete_sources():
    manifest = {
        "baseline_hbm": {"0": {"used_bytes": 1_000_000_000, "source_kind": "torch_npu_runtime_api",
                               "measurement_kind": "point_observation", "is_peak": False}},
        "after_ready_hbm": {"0": {"used_bytes": 1_200_000_000, "source_kind": "torch_npu_runtime_api",
                                  "measurement_kind": "point_observation", "is_peak": False}},
        "sampled_peak_hbm": {"0": {"used_bytes": 1_200_000_000, "source_kind": "torch_npu_runtime_api",
                                   "measurement_kind": "sampled_device_peak", "is_peak": True,
                                   "peak_scope": "sampled", "continuous_peak": False,
                                   "absolute_peak_limited": True, "sample_count": 25,
                                   "sample_window_ns": [10, 20], "coverage_ratio": 1.0,
                                   "cadence_ms": {"target_coverage_complete": True,
                                                  "expected_slots": 25, "completed_slots": 25,
                                                  "missing_slots": 0, "late_slots": 0,
                                                  "failed_samples": 0}}},
        "msprof_components": {"HCCL": {"bytes": 10_000_000}, "RUNTIME": {"bytes": 20_000_000}},
        "weight_manifest": {"status": "ok", "tp": 1, "per_device_bytes": 50_000_000},
    }
    result = attribute_memory(manifest, residual_target_bytes=200 * 1024 * 1024,
                              target_phase="sampled_peak", kv_cache_applicable=False)
    device = result["devices"][0]
    assert device["target_phase"] == "sampled_peak"
    assert device["target_is_peak"] is True
    assert device["target_measurement_kind"] == "sampled_device_peak"
    assert device["target_peak_scope"] == "sampled"
    assert device["target_continuous_peak"] is False
    assert device["target_absolute_peak_limited"] is True
    assert device["target"]["peak"]["is_peak"] is True
    assert device["known_sum_bytes"] == 1_050_000_000
    assert device["residual"]["bytes"] == 150_000_000
    assert device["residual"]["status"] == "within_target"
    assert device["residual"]["coverage"] == "complete"
    assert result["target_met"] is True
    assert "sampled_peak_not_absolute" in {item["code"] for item in device["limitations"]}
    comparison = compare_peaks(device["peak"], device["peak"])
    assert comparison["comparable"] is True


def test_partial_sampled_coverage_keeps_max_but_blocks_target_met():
    manifest = {
        "baseline_hbm": {"0": {"used_bytes": 1_000_000_000, "source_kind": "torch_npu_runtime_api",
                               "measurement_kind": "point_observation", "is_peak": False}},
        "sampled_peak_hbm": {"0": {"used_bytes": 1_200_000_000, "source_kind": "torch_npu_runtime_api",
                                   "measurement_kind": "sampled_device_peak", "is_peak": True,
                                   "peak_scope": "sampled", "continuous_peak": False,
                                   "absolute_peak_limited": True, "sample_count": 3,
                                   "sample_window_ns": [10, 20], "coverage_ratio": 0.2,
                                   "cadence_ms": {"target_coverage_complete": False,
                                                  "expected_slots": 10, "completed_slots": 3,
                                                  "missing_slots": 7, "late_slots": 0,
                                                  "failed_samples": 0}}},
        "msprof_components": {"RUNTIME": {"bytes": 20_000_000}},
        "weight_manifest": {"status": "ok", "tp": 1, "per_device_bytes": 50_000_000},
    }
    result = attribute_memory(manifest, target_phase="sampled_peak", kv_cache_applicable=False)
    device = result["devices"][0]
    assert device["target_is_peak"] is True
    assert device["target_coverage_complete"] is False
    assert device["residual"]["target_met"] is False
    assert device["residual"]["coverage"] == "partial"
    assert "sampled_peak_coverage_incomplete" in {item["code"] for item in device["missing_sources"]}
    assert device["target"]["peak"]["is_peak"] is True
    assert device["target"]["coverage_complete"] is False


def test_peak_comparison_requires_same_phase_and_scope():
    baseline = {"bytes": 100, "phase": "inference_peak", "scope": "device:0", "is_peak": True,
                "observed_at": "2026-01-01T00:00:00Z"}
    candidate = {"bytes": 150, "phase": "inference_peak", "scope": "device:0", "is_peak": True,
                 "observed_at": "2026-01-01T00:00:01Z"}
    same_phase = compare_peaks(baseline, candidate)
    assert same_phase["comparable"] is True
    assert same_phase["delta_bytes"] == 50
    assert same_phase["exact_moment"] is False

    other_phase = dict(candidate, phase="ready")
    mismatch = compare_peaks(baseline, other_phase)
    assert mismatch["comparable"] is False
    assert mismatch["reasons"][0]["code"] == "peak_phase_mismatch"

    important = compare_peaks(baseline, dict(candidate, is_peak=False))
    assert important["comparable"] is False
    assert {item["code"] for item in important["reasons"]} == {"not_a_peak"}


def test_units_and_framework_log_parsing_are_explicit():
    assert to_bytes(1, "MiB") == 1024 ** 2
    assert to_bytes(1, "MB") == 1_000_000
    assert to_bytes(1, "GiB") == 1024 ** 3
    with pytest.raises(ValueError):
        to_bytes(1, "furlong")

    parsed = parse_vllm_logs(
        "Loading model weights took 9.5 GB\n"
        "Available KV cache memory: 13.75 GiB\n"
        "GPU KV cache size: 1,234 tokens\n"
        "Graph capturing finished in 3 secs, took 0.49 GiB\n"
        "gpu_memory_utilization=0.85\n"
    )
    assert parsed["weights_gb"] == 9.5
    assert parsed["kv_cache_available_gib"] == 13.75
    assert parsed["kv_cache_tokens"] == 1234
    assert parsed["graph_capture_gib"] == 0.49
    assert parsed["gpu_memory_utilization"] == 0.85


@pytest.mark.parametrize("residual,accepted", [(199_999_999, True), (200_000_000, False), (205_000_000, False)])
def test_default_residual_target_uses_strict_decimal_megabytes(residual, accepted):
    manifest = _manifest_full()
    manifest["after_infer_hbm"]["0"]["used_bytes"] = 4_100_000_000 + residual
    result = attribute_memory(manifest)
    assert result["devices"][0]["residual"]["bytes"] == residual
    assert result["target_met"] is accepted


def test_parse_xllm_logs_extracts_xtensor_vmm_watermarks_and_profile_manager_steps():
    log_text = (
        "I20261102 12:00:01.000 shared_vmm_allocator.cpp:142] "
        "shared_vmm_allocator: allocated_pages=384, high_watermark_pages=512, total_pages=1024, page_size=2097152\n"
        "I20261102 12:00:02.000 xtensor_kv_cache.cpp:88] "
        "xTensor KV cache: used=12.5 GiB, peak=14.0 GiB, reserved=16.0 GiB\n"
        "I20261102 12:00:03.000 profile_manager.cpp:64] "
        "ProfileManager: step=10 mode=prefill batch_size=4 token_latency_ms=10.5 step_latency_ms=42.5\n"
        "I20261102 12:00:03.100 profile_manager.cpp:64] "
        "ProfileManager: step=11 mode=decode batch_size=4 token_latency_ms=2.8 step_latency_ms=11.25\n"
    )
    parsed = parse_xllm_logs(log_text)
    assert parsed["xtensor_allocated_pages"] == 384
    assert parsed["xtensor_high_watermark_pages"] == 512
    assert parsed["xtensor_total_pages"] == 1024
    assert parsed["xtensor_page_size_bytes"] == 2097152
    assert parsed["xtensor_high_watermark_bytes"] == 512 * 2097152
    assert parsed["xtensor_kv_used_gib"] == 12.5
    assert parsed["xtensor_kv_peak_gib"] == 14.0
    assert parsed["xtensor_kv_reserved_gib"] == 16.0
    assert parsed["profile_manager_steps"] == [
        {"step": 10, "mode": "prefill", "batch_size": 4, "token_latency_ms": 10.5, "step_latency_ms": 42.5},
        {"step": 11, "mode": "decode", "batch_size": 4, "token_latency_ms": 2.8, "step_latency_ms": 11.25},
    ]
    assert parsed["profile_manager_step_count"] == 2
    assert parsed["profile_manager_max_step_latency_ms"] == 42.5

    # Verify attribute_memory with xllm_log attributes xTensor KV cache without reporting kv_cache_missing
    manifest = _manifest_full()
    manifest.pop("vllm_info")
    manifest["xllm_log"] = (
        "Loading model weights took 2.0 GB\n"
        "xTensor KV cache: used=1.0 GB, peak=1.2 GB, reserved=2.0 GB\n"
    )
    attr = attribute_memory(manifest)
    dev0 = attr["devices"][0]
    comps = _components(dev0)
    assert "kv_cache" in comps
    assert comps["kv_cache"]["source"]["kind"] == "xllm_xtensor_log"
    assert comps["kv_cache"]["bytes"] == 1 * GB
    assert "kv_cache_missing" not in {item["code"] for item in dev0["missing_sources"]}


