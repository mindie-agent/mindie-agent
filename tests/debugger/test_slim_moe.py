# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression tests for `mindie_agent.debugger.slim_moe` config & tensor slicing."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
from mindie_agent.debugger.cli import cmd_slim_moe
from mindie_agent.debugger.slim_moe import slim_moe_checkpoint


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    offset = 0
    payload = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        end = offset + len(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}
        payload.extend(raw)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        handle.write(payload)


def _read_safetensors_shapes(path: Path) -> dict[str, list[int]]:
    raw = path.read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    return {k: v["shape"] for k, v in header.items() if k != "__metadata__"}


@pytest.mark.tier1
def test_qwen3_moe_slim_rewrites_num_experts_and_moe_num_experts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    src = tmp_path / "qwen3_moe_8e"
    out = tmp_path / "qwen3_moe_2e"
    src.mkdir()
    (src / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3MoeForCausalLM"],
                "model_type": "qwen3_moe",
                "hidden_size": 16,
                "num_experts": 8,
                "moe_num_experts": 8,
                "num_experts_per_tok": 4,
            }
        ),
        encoding="utf-8",
    )
    tensors: dict[str, tuple[str, list[int], bytes]] = {
        "model.layers.0.mlp.gate.weight": ("BF16", [8, 16], bytes(range(256))[: 8 * 16 * 2]),
    }
    for idx in range(8):
        tensors[f"model.layers.0.mlp.experts.{idx}.gate_proj.weight"] = (
            "BF16",
            [4, 16],
            bytes([idx]) * (4 * 16 * 2),
        )
    _write_safetensors(src / "model.safetensors", tensors)

    rc = cmd_slim_moe([str(src), str(out), "--experts", "2", "--json"])
    assert rc == 0
    cli_doc = json.loads(capsys.readouterr().out)
    payload = cli_doc["payload"]
    assert payload["original_routed_experts"] == 8
    assert payload["target_routed_experts"] == 2
    assert payload["tensors_sliced"] == 1
    assert payload["tensors_dropped"] == 6

    out_cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert out_cfg["num_experts"] == 2
    assert out_cfg["moe_num_experts"] == 2
    assert out_cfg["num_experts_per_tok"] == 2

    shapes = _read_safetensors_shapes(out / "model.safetensors")
    assert shapes["model.layers.0.mlp.gate.weight"] == [2, 16]
    assert "model.layers.0.mlp.experts.0.gate_proj.weight" in shapes
    assert "model.layers.0.mlp.experts.1.gate_proj.weight" in shapes
    assert all(f"experts.{idx}." not in name for idx in range(2, 8) for name in shapes)

    out_api = tmp_path / "qwen3_moe_api"
    rep = slim_moe_checkpoint(src, out_api, target_routed_experts=4)
    assert rep.original_routed_experts == 8
    assert json.loads((out_api / "config.json").read_text(encoding="utf-8"))["num_experts"] == 4
