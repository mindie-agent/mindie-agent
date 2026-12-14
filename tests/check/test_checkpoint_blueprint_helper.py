# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-0/Tier-1 tests for `check/checkpoint.py:scan_checkpoint_headers` (Seam W9 SSOT)."""

from __future__ import annotations

import ast
import builtins
import io
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.check.checkpoint import (
    MAX_REMOTE_CHECKPOINT_SCRIPT_BYTES,
    build_remote_checkpoint_scan_script,
    build_remote_checkpoint_script,
    check_checkpoint,
    scan_checkpoint_headers,
)
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned


def _write_safetensors_shard(
    path: Path,
    tensors: dict[str, tuple[str, list[int], int]],
    *,
    metadata: dict[str, str] | None = None,
    payload_fill: bytes = b"\xab",
) -> tuple[Path, int]:
    """Write a valid .safetensors shard returning (path, header_end_offset)."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = metadata
    offset = 0
    for name, (dtype, shape, nbytes) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    prefix = struct.pack("<Q", len(header_bytes))
    with open(path, "wb") as fh:
        fh.write(prefix)
        fh.write(header_bytes)
        if offset > 0:
            fh.write(payload_fill * offset)
    return path, 8 + len(header_bytes)


@pytest.mark.tier1
def test_checkpoint_preflight_worker_runs_isolated_with_packaged_sources(tmp_path: Path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps({"hidden_size": 64, "num_attention_heads": 1, "torch_dtype": "bfloat16"}),
        encoding="utf-8",
    )
    _write_safetensors_shard(
        model / "model.safetensors",
        {"model.layers.0.self_attn.q_proj.weight": ("BF16", [64, 64], 64 * 64 * 2)},
    )
    worker = tmp_path / "checkpoint.py"
    worker.write_bytes(build_remote_checkpoint_script().encode("utf-8"))
    assert worker.stat().st_size <= MAX_REMOTE_CHECKPOINT_SCRIPT_BYTES
    payload = {
        "model_dir": str(model), "tp_size": 1, "ep_size": 1,
        "dtype": None, "per_die_hbm_gb": 103.079215104,
    }
    proc = run_owned(ProcessSpec(
        (sys.executable, "-I", "-S", str(worker)), Deadline.from_timeout(20),
        stdin_bytes=json.dumps(payload).encode("utf-8"),
    ))
    assert proc.exit_code == 0, proc.stderr.decode("utf-8", errors="replace")
    report = json.loads(proc.stdout)
    assert report["valid"] and report["executed_remotely"]
    assert report["total_weight_bytes"] == 64 * 64 * 2
    assert report["head_dim"] == 64 and report["ub_32b_aligned"]
    assert report["fits_hbm"] and report["hbm_weight_limit_bytes"] == 103_079_215_104 * 95 // 100


def _indexed_checkpoint(
    root: Path, *, projection: str = "q_proj", rows: int = 64,
    index_layer: int = 0, index_rows: int = 48, declare_index: bool = True,
) -> tuple[Path, int]:
    config = {
        "hidden_size": 32, "num_attention_heads": 2, "num_key_value_heads": 1,
        "head_dim": 16, "dtype": "bfloat16", "output_gate_type": "sigmoid",
    }
    if declare_index:
        config.update(indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16)
    (root / "config.json").write_text(json.dumps({"text_config": config}), encoding="utf-8")
    return _write_safetensors_shard(
        root / "model.safetensors",
        {
            f"layers.0.self_attn.{projection}.weight": ("BF16", [rows, 32], rows * 32 * 2),
            f"layers.{index_layer}.self_attn.indexer.index_qk_proj.weight": (
                "BF16", [index_rows, 32], index_rows * 32 * 2,
            ),
        },
        payload_fill=b"\x3d",
    )


@pytest.mark.parametrize(("projection", "rows", "valid"), [
    ("q_proj", 64, True), ("q_proj", 32, False), ("q_proj", 96, False),
    ("qkv_proj", 96, True), ("qkv_proj", 64, False),
    ("k_proj", 16, True), ("v_proj", 32, False),
])
def test_indexed_gate_preserves_projection_checks(tmp_path: Path, projection: str, rows: int, valid: bool) -> None:
    _indexed_checkpoint(tmp_path, projection=projection, rows=rows)
    report = check_checkpoint(tmp_path)
    assert report.valid is valid
    if valid:
        assert report.head_dim == 16 and report.ub_32b_aligned
    else:
        assert any(issue.code == "attention_projection_shape_mismatch" for issue in report.issues)


def test_gate_requires_the_same_layers_index_geometry(tmp_path: Path) -> None:
    _indexed_checkpoint(tmp_path, index_layer=1)
    assert not check_checkpoint(tmp_path).valid
    _indexed_checkpoint(tmp_path, declare_index=False)
    assert not check_checkpoint(tmp_path).valid
    _indexed_checkpoint(tmp_path, index_rows=47)
    report = check_checkpoint(tmp_path)
    assert not report.valid and any(issue.code == "invalid_attention_geometry" for issue in report.issues)


@pytest.mark.parametrize("declaration", ["FLOAT", "float", "W4A8_MXFP", None])
def test_modelslim_float_requires_exact_tensor_declaration(tmp_path: Path, declaration: str | None) -> None:
    floating = "layers.1.mlp.experts.0.gate_proj.weight"
    packed = "layers.0.mlp.experts.0.gate_proj.weight"
    description = {"model_quant_type": "W4A8_MXFP", packed: "W4A8_MXFP", floating + "_scale": "FLOAT"}
    if declaration is not None:
        description[floating] = declaration
    (tmp_path / "quant_model_description.json").write_text(json.dumps(description), encoding="utf-8")
    (tmp_path / "config.json").write_text('{"head_dim": 16, "dtype": "bfloat16"}', encoding="utf-8")
    _write_safetensors_shard(tmp_path / "part1.safetensors", {packed: ("U8", [16, 8], 128)})
    _write_safetensors_shard(tmp_path / "part2.safetensors", {floating: ("BF16", [16, 16], 512)})
    report = check_checkpoint(tmp_path)
    assert report.total_weight_bytes == report.estimated_per_die_weight_bytes == 640
    assert report.valid is (declaration == "FLOAT")
    if declaration == "FLOAT":
        limited = check_checkpoint(tmp_path, per_die_hbm_gb=0.0000005)
        assert limited.fits_hbm is False
        assert [i.code for i in limited.issues] == ["hbm_weight_overflow"]
    else:
        assert [(i.code, i.affected_shards) for i in report.issues] == [
            ("moe_fake_quant_oom_risk", ("part2.safetensors",))
        ]


@pytest.mark.live_npu
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="Set MINDIE_LIVE_NPU=1 on Ascend")
def test_checkpoint_indexed_gate_live_npu(tmp_path: Path) -> None:
    """Execute the accepted projection bytes on the assigned NPU and check measured capacity."""
    shard, header_end = _indexed_checkpoint(tmp_path)
    assert check_checkpoint(tmp_path).valid
    capacity_file = tmp_path / "hbm-bytes"
    program = """
import pathlib, sys, torch, torch_npu
device = torch.device("npu", torch.npu.current_device())
with open(sys.argv[1], "rb") as weights:
    weights.seek(int(sys.argv[2]))
    raw = bytearray(weights.read(64 * 32 * 2))
weight = torch.frombuffer(raw, dtype=torch.bfloat16).view(64, 32)
hidden = torch.ones((1, 32), dtype=torch.bfloat16, device=device)
projected = torch.nn.functional.linear(hidden, weight.to(device))
q, gate = projected.view(1, 2, 32).chunk(2, dim=-1)
result = (q * gate.sigmoid()).float().cpu()
ref = weight.float().sum(dim=1).view(1, 2, 32)
ref_q, ref_gate = ref.chunk(2, dim=-1)
torch.testing.assert_close(result, ref_q * ref_gate.sigmoid(), rtol=0.01, atol=0.001)
pathlib.Path(sys.argv[3]).write_text(str(torch.npu.mem_get_info()[1]))
"""
    proc = run_owned(ProcessSpec(
        (sys.executable, "-c", program, str(shard), str(header_end), str(capacity_file)),
        Deadline.from_timeout(75),
    ))
    assert proc.exit_code == 0, proc.stderr.decode("utf-8", errors="replace")
    hbm_bytes = int(capacity_file.read_text())
    report = check_checkpoint(tmp_path, per_die_hbm_gb=hbm_bytes / 1_000_000_000)
    assert report.valid and report.fits_hbm
    assert report.hbm_weight_limit_bytes == hbm_bytes * 95 // 100


@pytest.mark.tier0
def test_scan_checkpoint_headers_dense_gqa_local(tmp_path: Path) -> None:
    model_dir = tmp_path / "llama_gqa"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "hidden_size": 1024,
                "intermediate_size": 2816,
                "num_hidden_layers": 2,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "vocab_size": 32000,
                "max_position_embeddings": 8192,
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "generation_config.json").write_text(
        json.dumps({"eos_token_id": 2, "max_new_tokens": 512}),
        encoding="utf-8",
    )
    _write_safetensors_shard(
        model_dir / "model-00001-of-00001.safetensors",
        {
            "model.embed_tokens.weight": ("BF16", [128, 64], 128 * 64 * 2),
            "model.layers.0.self_attn.q_proj.weight": ("BF16", [64, 64], 64 * 64 * 2),
            "model.layers.0.self_attn.k_proj.weight": ("BF16", [16, 64], 16 * 64 * 2),
            "model.layers.0.self_attn.v_proj.weight": ("BF16", [16, 64], 16 * 64 * 2),
            "model.layers.0.self_attn.o_proj.weight": ("BF16", [64, 64], 64 * 64 * 2),
            "model.layers.0.mlp.gate_proj.weight": ("BF16", [128, 64], 128 * 64 * 2),
            "model.layers.0.mlp.up_proj.weight": ("BF16", [128, 64], 128 * 64 * 2),
            "model.layers.0.mlp.down_proj.weight": ("BF16", [64, 128], 64 * 128 * 2),
            "model.layers.0.input_layernorm.weight": ("BF16", [64], 64 * 2),
            "lm_head.weight": ("BF16", [128, 64], 128 * 64 * 2),
        },
    )

    scan = scan_checkpoint_headers(model_dir)
    assert scan["schema"] == "mindie-checkpoint-header-scan/1"
    assert scan["executed_remotely"] is False
    assert scan["inspection_mode"] == "safetensors_headers"
    assert scan["shard_count"] == 1
    assert scan["config_json"]["model_type"] == "llama"
    assert scan["generation_config"]["eos_token_id"] == 2
    assert scan["dtype_histogram"]["BF16"] == 10
    assert scan["total_weight_bytes"] > 0
    assert scan["total_params"] == scan["total_weight_bytes"] // 2
    patterns = scan["tensor_name_patterns"]
    assert patterns["attention_kind"] == "gqa"
    assert "gqa" in patterns["detected_features"]
    assert patterns["has_mla"] is False
    assert patterns["has_moe"] is False
    assert len(scan["scan_fingerprint_sha256"]) == 64


@pytest.mark.tier0
def test_scan_checkpoint_headers_mla_moe_shared_and_mtp(tmp_path: Path) -> None:
    model_dir = tmp_path / "deepseek_mla_moe"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v3",
                "hidden_size": 7168,
                "intermediate_size": 18432,
                "moe_intermediate_size": 2048,
                "num_hidden_layers": 4,
                "first_k_dense_replace": 1,
                "num_attention_heads": 128,
                "num_key_value_heads": 128,
                "q_lora_rank": 1536,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "v_head_dim": 128,
                "n_routed_experts": 64,
                "num_experts_per_tok": 8,
                "n_shared_experts": 1,
                "num_nextn_predict_layers": 1,
                "vocab_size": 129280,
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "quant_model_description.json").write_text(
        json.dumps(
            {
                "model_quant_type": "W8A8_DYNAMIC",
                "model.layers.1.mlp.experts.0.gate_proj.weight": "W8A8_DYNAMIC",
            }
        ),
        encoding="utf-8",
    )
    _write_safetensors_shard(
        model_dir / "model-00001-of-00001.safetensors",
        {
            "model.embed_tokens.weight": ("BF16", [64, 64], 64 * 64 * 2),
            "model.layers.0.self_attn.kv_a_proj_with_mqa.weight": ("BF16", [32, 64], 32 * 64 * 2),
            "model.layers.0.self_attn.kv_b_proj.weight": ("BF16", [64, 32], 64 * 32 * 2),
            "model.layers.0.self_attn.q_a_proj.weight": ("BF16", [32, 64], 32 * 64 * 2),
            "model.layers.0.mlp.gate_proj.weight": ("BF16", [64, 64], 64 * 64 * 2),
            "model.layers.1.self_attn.kv_a_proj_with_mqa.weight": ("BF16", [32, 64], 32 * 64 * 2),
            "model.layers.1.mlp.gate.weight": ("BF16", [4, 64], 4 * 64 * 2),
            "model.layers.1.mlp.shared_experts.gate_proj.weight": ("I8", [32, 64], 32 * 64),
            "model.layers.1.mlp.shared_experts.gate_proj.weight_scale": ("F32", [32], 32 * 4),
            "model.layers.1.mlp.experts.0.gate_proj.weight": ("I8", [32, 64], 32 * 64),
            "model.layers.1.mlp.experts.0.gate_proj.weight_scale": ("F32", [32], 32 * 4),
            "model.layers.1.mlp.experts.1.gate_proj.weight": ("I8", [32, 64], 32 * 64),
            "model.layers.4.eh_proj.weight": ("BF16", [64, 64], 64 * 64 * 2),
        },
    )

    scan = scan_checkpoint_headers(model_dir)
    patterns = scan["tensor_name_patterns"]
    assert patterns["has_mla"] is True
    assert patterns["has_moe"] is True
    assert patterns["has_shared_experts"] is True
    assert patterns["has_mtp"] is True
    assert "mla" in patterns["detected_features"]
    assert "moe" in patterns["detected_features"]
    assert "shared_experts" in patterns["detected_features"]
    assert "mtp" in patterns["detected_features"]
    assert any("W8A8" in q for q in patterns["detected_quantization"])
    assert 0 in patterns["dense_layer_ids"]
    assert 1 in patterns["moe_layer_ids"]
    assert patterns["routed_expert_count_observed"] == 2
    assert scan["category_accounting"]["quant_scales"]["bytes"] == 64 * 4


@pytest.mark.tier0
def test_scan_checkpoint_headers_hybrid_ssm_and_quant_recipes(tmp_path: Path) -> None:
    hybrid_dir = tmp_path / "qwen_hybrid"
    hybrid_dir.mkdir()
    (hybrid_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_next",
                "hidden_size": 2048,
                "num_hidden_layers": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "layer_types": [
                    "linear_attention",
                    "linear_attention",
                    "linear_attention",
                    "full_attention",
                ],
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )
    _write_safetensors_shard(
        hybrid_dir / "model.safetensors",
        {
            "model.layers.0.linear_attn.in_proj_qkvz.weight": ("BF16", [64, 32], 64 * 32 * 2),
            "model.layers.0.linear_attn.conv1d.weight": ("BF16", [64, 1, 4], 64 * 4 * 2),
            "model.layers.0.linear_attn.A_log": ("F32", [16], 16 * 4),
            "model.layers.3.self_attn.q_proj.weight": ("BF16", [32, 32], 32 * 32 * 2),
        },
    )
    hybrid_scan = scan_checkpoint_headers(hybrid_dir)
    hp = hybrid_scan["tensor_name_patterns"]
    assert hp["has_hybrid_ssm"] is True
    assert "hybrid_ssm" in hp["detected_features"]
    assert 0 in hp["linear_attn_layer_ids"]
    assert 3 in hp["full_attn_layer_ids"]

    # AWQ packed I32 W4A16 checkpoint
    awq_dir = tmp_path / "awq_model"
    awq_dir.mkdir()
    (awq_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "hidden_size": 1024,
                "num_hidden_layers": 2,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128},
            }
        ),
        encoding="utf-8",
    )
    # 64 x (64 // 8) I32 stores 64 * 64 = 4096 packed 4-bit weights in 2048 bytes
    _write_safetensors_shard(
        awq_dir / "model.safetensors",
        {
            "model.layers.0.self_attn.q_proj.qweight": ("I32", [64, 8], 64 * 8 * 4),
            "model.layers.0.self_attn.q_proj.qzeros": ("I32", [1, 8], 8 * 4),
            "model.layers.0.self_attn.q_proj.scales": ("F16", [1, 64], 64 * 2),
        },
    )
    awq_scan = scan_checkpoint_headers(awq_dir)
    assert "AWQ" in awq_scan["tensor_name_patterns"]["detected_quantization"]
    assert awq_scan["total_params"] == 64 * 64

    # GPTQ + FP8 + W4A8 detection smoke
    gptq_dir = tmp_path / "gptq_model"
    gptq_dir.mkdir()
    (gptq_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "llama",
                "hidden_size": 1024,
                "num_hidden_layers": 2,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128},
            }
        ),
        encoding="utf-8",
    )
    _write_safetensors_shard(
        gptq_dir / "model.safetensors",
        {
            "model.layers.0.mlp.gate_proj.qweight": ("I32", [8, 64], 8 * 64 * 4),
            "model.layers.0.mlp.gate_proj.g_idx": ("I32", [64], 64 * 4),
            "model.layers.0.mlp.gate_proj.scales": ("F16", [1, 64], 64 * 2),
        },
    )
    gptq_scan = scan_checkpoint_headers(gptq_dir)
    assert "GPTQ" in gptq_scan["tensor_name_patterns"]["detected_quantization"]


@pytest.mark.tier0
def test_scan_checkpoint_headers_config_only_and_path_traversal_guard(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config_only_model"
    cfg_dir.mkdir()
    cfg_path = cfg_dir / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "hidden_size": 4096,
                "intermediate_size": 11008,
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "vocab_size": 151936,
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )

    dir_scan = scan_checkpoint_headers(cfg_dir)
    assert dir_scan["inspection_mode"] == "config_only"
    assert dir_scan["shard_count"] == 0
    assert dir_scan["total_weight_bytes"] == 0
    assert dir_scan["config_json"]["hidden_size"] == 4096

    file_scan = scan_checkpoint_headers(cfg_path)
    assert file_scan["inspection_mode"] == "config_only"
    assert file_scan["source_kind"] == "local_config_only"

    bad_dir = tmp_path / "escape_model"
    bad_dir.mkdir()
    (bad_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"w": "../outside.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="escape|traversal|outside"):
        scan_checkpoint_headers(bad_dir)


@pytest.mark.tier1
def test_scan_checkpoint_headers_mocked_163_shard_ssh_under_200kib_and_zero_payload_reads(
    tmp_path: Path,
) -> None:
    """Prove 1-RTT SSH scan over 163 shards transfers < 200 KiB and reads 0 bytes past 8+header_len."""
    model_dir = tmp_path / "moe_671b_163shards"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v3",
                "hidden_size": 7168,
                "intermediate_size": 18432,
                "moe_intermediate_size": 2048,
                "num_hidden_layers": 61,
                "first_k_dense_replace": 3,
                "num_attention_heads": 128,
                "num_key_value_heads": 128,
                "q_lora_rank": 1536,
                "kv_lora_rank": 512,
                "qk_nope_head_dim": 128,
                "qk_rope_head_dim": 64,
                "v_head_dim": 128,
                "n_routed_experts": 256,
                "num_experts_per_tok": 8,
                "n_shared_experts": 1,
                "vocab_size": 129280,
                "torch_dtype": "bfloat16",
            }
        ),
        encoding="utf-8",
    )

    shard_header_bounds: dict[str, int] = {}
    weight_map: dict[str, str] = {}
    expected_total_bytes = 0
    for idx in range(163):
        shard_name = f"model-{idx + 1:05d}-of-00163.safetensors"
        tensors: dict[str, tuple[str, list[int], int]] = {}
        if idx == 0:
            tensors["model.embed_tokens.weight"] = ("BF16", [16, 16], 512)
        if idx < 3:
            tensors[f"model.layers.{idx}.self_attn.kv_a_proj_with_mqa.weight"] = (
                "BF16",
                [16, 16],
                512,
            )
            tensors[f"model.layers.{idx}.mlp.gate_proj.weight"] = ("BF16", [16, 16], 512)
        else:
            moe_layer = 3 + (idx - 3) % 58
            exp_id = idx
            tensors[f"model.layers.{moe_layer}.mlp.experts.{exp_id}.gate_proj.weight"] = (
                "I8",
                [32, 16],
                512,
            )
            tensors[f"model.layers.{moe_layer}.mlp.experts.{exp_id}.gate_proj.weight_scale"] = (
                "F32",
                [32],
                128,
            )
        if idx == 162:
            tensors["lm_head.weight"] = ("BF16", [16, 16], 512)
        for tname, (_, _, nb) in tensors.items():
            weight_map[tname] = shard_name
            expected_total_bytes += nb
        shard_path, hdr_end = _write_safetensors_shard(
            model_dir / shard_name,
            tensors,
            payload_fill=b"\xcd",
        )
        shard_header_bounds[str(shard_path.resolve())] = hdr_end

    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": expected_total_bytes}, "weight_map": weight_map}),
        encoding="utf-8",
    )

    read_audit: dict[str, int] = {}
    rtt_calls: list[str] = []
    wire_bytes: list[int] = []

    class _AuditedFile:
        def __init__(self, inner: io.RawIOBase, key: str) -> None:
            self._inner = inner
            self._key = key
            self._max_pos = 0

        def fileno(self) -> int:
            return self._inner.fileno()

        def read(self, size: int = -1) -> bytes:
            data = self._inner.read(size)
            assert data is not None
            pos = self._inner.tell()
            if pos > self._max_pos:
                self._max_pos = pos
                read_audit[self._key] = max(read_audit.get(self._key, 0), pos)
            return data

        def close(self) -> None:
            self._inner.close()

        def __enter__(self) -> _AuditedFile:
            return self

        def __exit__(self, *exc: Any) -> None:
            self.close()

    real_open = builtins.open

    def _audited_open(file: Any, mode: str = "r", buffering: int = -1, *args: Any, **kwargs: Any) -> Any:
        resolved = str(Path(file).resolve())
        fh = real_open(file, mode, buffering, *args, **kwargs)
        if "b" in mode and resolved in shard_header_bounds:
            assert buffering == 0, f"Remote header reader must use buffering=0 on shard {resolved}"
            assert isinstance(fh, io.RawIOBase)
            return _AuditedFile(fh, resolved)
        return fh

    def _mock_remote_runner(target: str, script: str, payload: dict[str, Any]) -> dict[str, Any]:
        rtt_calls.append(target)
        assert target == "ascend-a3-node"
        script_ast = ast.parse(script)
        for node in ast.walk(script_ast):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in ("torch", "torch_npu", "safetensors")
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in ("torch", "torch_npu", "safetensors")
        ns: dict[str, Any] = {}
        exec(compile(script, "<remote_scan>", "exec"), ns)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(builtins, "open", _audited_open)
            result = ns["run"](payload)
        encoded = json.dumps(result, separators=(",", ":")).encode("utf-8")
        wire_bytes.append(len(encoded))
        return result

    scan = scan_checkpoint_headers(
        str(model_dir),
        host="ascend-a3-node",
        remote_runner=_mock_remote_runner,
    )

    assert len(rtt_calls) == 1, "Remote SSH scan must complete in strictly 1 RTT"
    assert len(wire_bytes) == 1 and wire_bytes[0] < 200 * 1024, (
        f"SSH wire payload {wire_bytes} exceeded 200 KiB hard budget"
    )
    assert scan["executed_remotely"] is True
    assert scan["host"] == "ascend-a3-node"
    assert scan["shard_count"] == 163
    assert scan["total_weight_bytes"] == expected_total_bytes
    assert scan["wire_transfer_bytes"] == wire_bytes[0]
    assert len(read_audit) == 163
    for shard_key, expected_hdr_end in shard_header_bounds.items():
        assert read_audit[shard_key] == expected_hdr_end, (
            f"Shard {shard_key}: read up to {read_audit[shard_key]} bytes, "
            f"expected strictly 8 + header_len = {expected_hdr_end}"
        )

    # Also prove build_remote_checkpoint_scan_script() runs cleanly in isolated `python3 -I -S` stdlib.
    worker_path = tmp_path / "checkpoint_scan.py"
    worker_path.write_text(build_remote_checkpoint_scan_script(), encoding="utf-8")
    proc = run_owned(ProcessSpec(
        (sys.executable, "-I", "-S", str(worker_path)), Deadline.from_timeout(20),
        stdin_bytes=json.dumps({"model_path": str(model_dir), "max_shards": 512}).encode("utf-8"),
        env_unset=tuple(key for key in os.environ if key.upper() not in ("PATH", "SYSTEMROOT")),
    ))
    assert proc.exit_code == 0, proc.stderr.decode("utf-8", errors="replace")
    iso_parsed = json.loads(proc.stdout)
    assert iso_parsed["shard_count"] == 163
    assert len(proc.stdout) < 200 * 1024
