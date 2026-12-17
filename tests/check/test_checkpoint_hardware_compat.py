# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock tests for Ascend hardware <-> INT8/FP8 checkpoint compatibility preflight."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.check.checkpoint import (
    _probe_local_hardware_arch,
    build_remote_checkpoint_script,
    check_checkpoint,
    normalize_hardware_arch,
    parse_npu_smi_chip_family,
)
from mindie_agent.check.cli import main as check_cli_main
from mindie_agent.core.platform import resolve_machines_path


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], int]]) -> None:
    """Write a minimal valid safetensors file with exact header offsets."""
    header: dict[str, Any] = {}
    payload = bytearray()
    for name, (dtype, shape, nbytes) in tensors.items():
        start = len(payload)
        payload.extend(b"\x00" * nbytes)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(payload)]}
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hbytes)) + hbytes + bytes(payload))


def _make_base_config() -> dict[str, Any]:
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "hidden_size": 256,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "torch_dtype": "bfloat16",
    }


def _make_int8_a3_checkpoint(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(_make_base_config()), encoding="utf-8")
    (root / "quant_model_description.json").write_text(
        json.dumps(
            {
                "version": "1.0.0",
                "fa_quant_type": "FAKQuant",
                "model.layers.0.self_attn.q_proj.weight": "W8A8_DYNAMIC",
                "model.layers.0.self_attn.quant_type": "QK_INT8_DYNAMIC_V_INT8_PER_CHANNEL",
                "model.layers.0.indexer.quant_type": "QK_INT8_DYNAMIC",
                "model.layers.0.mlp.experts.0.gate_proj.weight": "W4A8_DYNAMIC",
                "model.layers.0.mlp.experts.0.up_proj.weight": "W4A8_DYNAMIC",
                "model.layers.0.mlp.experts.0.down_proj.weight": "W4A8_DYNAMIC",
            }
        ),
        encoding="utf-8",
    )
    _write_safetensors(
        root / "model.safetensors",
        {
            "model.layers.0.self_attn.q_proj.weight": ("I8", [256, 256], 256 * 256),
            "model.layers.0.mlp.experts.0.gate_proj.weight": ("I8", [256, 128], 256 * 128),
            "model.embed_tokens.weight": ("BF16", [16, 256], 16 * 256 * 2),
        },
    )
    return root


def _make_mxfp_a5_checkpoint(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(_make_base_config()), encoding="utf-8")
    (root / "quant_model_description.json").write_text(
        json.dumps(
            {
                "version": "1.0.0",
                "fa_quant_type": "FAKQuant",
                "group_size": 32,
                "model.layers.0.self_attn.q_proj.weight": "W8A8_MXFP8",
                "model.layers.0.self_attn.quant_type": "QK_MXFP8_DYNAMIC_V_MXFP8_PER_CHANNEL",
                "model.layers.0.indexer.quant_type": "QK_FP8_DYNAMIC",
                "model.layers.0.mlp.experts.0.gate_proj.weight": "W4A8_MXFP",
                "model.layers.0.mlp.experts.0.up_proj.weight": "W4A8_MXFP",
            }
        ),
        encoding="utf-8",
    )
    _write_safetensors(
        root / "model.safetensors",
        {
            "model.layers.0.self_attn.q_proj.weight": ("F8_E4M3", [256, 256], 256 * 256),
            "model.layers.0.mlp.experts.0.gate_proj.weight": ("U8", [256, 128], 256 * 128),
            "model.embed_tokens.weight": ("BF16", [16, 256], 16 * 256 * 2),
        },
    )
    return root


def _make_packed_fp4_i8_a5_checkpoint(root: Path) -> Path:
    """DeepSeek-V4.1 style A5 FP8+MXFP4 checkpoint where FP4 weights sit in I8 storage + F8_E8M0 scales."""
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        **_make_base_config(),
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    _write_safetensors(
        root / "model.safetensors",
        {
            "model.layers.0.self_attn.q_proj.weight": ("F8_E4M3", [256, 256], 256 * 256),
            "model.layers.0.mlp.experts.0.gate_proj.weight": ("I8", [256, 128], 256 * 128),
            "model.layers.0.mlp.experts.0.gate_proj.weight_scale": ("F8_E8M0", [256, 8], 256 * 8),
            "model.embed_tokens.weight": ("BF16", [16, 256], 16 * 256 * 2),
        },
    )
    return root


def _make_bf16_checkpoint(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(_make_base_config()), encoding="utf-8")
    _write_safetensors(
        root / "model.safetensors",
        {
            "model.layers.0.self_attn.q_proj.weight": ("BF16", [256, 256], 256 * 256 * 2),
            "model.embed_tokens.weight": ("BF16", [16, 256], 16 * 256 * 2),
        },
    )
    return root


def test_parse_npu_smi_chip_family_across_ascend_generations() -> None:
    a5_smi = """
+----------------------------------------------------------------------+
| npu-smi 26.3.0.b070                   Version: 26.3.0.b070           |
+--------+------------------+---------------+--------------------------+
| NPU ID | Name             | Health        | Power(W)                 |
+========+==================+===============+==========================+
| 0      | Ascend950DT      | OK            | 404.6                    |
+--------+------------------+---------------+--------------------------+
"""
    assert parse_npu_smi_chip_family(a5_smi) == "A5"

    a3_smi = """
+----------------------------------------------------------------------+
| NPU   Name        | Health   | Power(W)                              |
+===================+==========+=======================================+
| 0     910_9391    | OK       | 176.2                                 |
+-------------------+----------+---------------------------------------+
"""
    assert parse_npu_smi_chip_family(a3_smi) == "A3"

    a3_dual_die_generic = """
+----------------------------------------------------------------------+
| NPU   Name        | Health   | Power(W)                              |
| Chip              | Bus-Id   | AICore(%)                             |
+===================+==========+=======================================+
| 0     Ascend910   | OK       | 180.0                                 |
| 0   0 | 0000:c1:00.0 | 0                                             |
| 0   1 | 0000:c2:00.0 | 0                                             |
+-------------------+----------+---------------------------------------+
"""
    assert parse_npu_smi_chip_family(a3_dual_die_generic) == "A3"

    a2_smi = """
| 0     910B4       | OK       | 98.1                                  |
"""
    assert parse_npu_smi_chip_family(a2_smi) == "A2"

    p310_smi = """
| 0     310P3       | OK       | 22.0                                  |
"""
    assert parse_npu_smi_chip_family(p310_smi) == "310P"

    board_fallback = "\tChip Name                      : Ascend950DT\n\tNPU Name                       : 9582\n"
    assert parse_npu_smi_chip_family("| 0     Ascend910   | OK |", board_output=board_fallback) == "A5"


def test_normalize_hardware_arch_valid_and_invalid() -> None:
    assert normalize_hardware_arch(None) is None
    assert normalize_hardware_arch("a5") == "A5"
    assert normalize_hardware_arch("Ascend950DT_9582") == "A5"
    assert normalize_hardware_arch("910_9391") == "A3"
    assert normalize_hardware_arch("Ascend910B4") == "A2"
    assert normalize_hardware_arch("Ascend310P3") == "310P"
    assert normalize_hardware_arch("A6") == "A6"
    with pytest.raises(ValueError, match="Unsupported Ascend hardware_arch"):
        normalize_hardware_arch("gpu-h100")


def test_int8_vs_fp8_hardware_compatibility_matrix(tmp_path: Path) -> None:
    a3_ckpt = _make_int8_a3_checkpoint(tmp_path / "qwen4_int8")
    a5_ckpt = _make_mxfp_a5_checkpoint(tmp_path / "qwen4_mxfp")
    ds_ckpt = _make_packed_fp4_i8_a5_checkpoint(tmp_path / "dsv41_fp8_fp4")
    bf16_ckpt = _make_bf16_checkpoint(tmp_path / "bf16")

    # A3 INT8 checkpoint: valid on A2/A3, hard error on A5/A6.
    ok_a3 = check_checkpoint(a3_ckpt, hardware_arch="A3")
    assert ok_a3.valid is True
    assert ok_a3.hardware_compatible is True
    assert ok_a3.quantization_family == "int8"
    assert ok_a3.declared_quantization == "W4A8_DYNAMIC"

    bad_a5 = check_checkpoint(a3_ckpt, hardware_arch="Ascend950DT_9582")
    assert bad_a5.valid is False
    assert bad_a5.structurally_valid is True
    assert bad_a5.hardware_compatible is False
    assert bad_a5.hardware_arch == "A5"
    assert any(i.code == "checkpoint_arch_incompatible" and i.severity == "error" for i in bad_a5.issues)

    # A5 MXFP checkpoint: valid on A5/A6, hard error on A2/A3/310P.
    ok_a5 = check_checkpoint(a5_ckpt, hardware_arch="A5")
    assert ok_a5.valid is True
    assert ok_a5.hardware_compatible is True
    assert ok_a5.quantization_family == "fp8"
    assert ok_a5.declared_quantization == "W4A8_MXFP"

    for legacy_arch in ("A2", "A3", "310P"):
        bad_legacy = check_checkpoint(a5_ckpt, hardware_arch=legacy_arch)
        assert bad_legacy.valid is False
        assert bad_legacy.hardware_compatible is False
        assert any(i.code == "checkpoint_arch_incompatible" for i in bad_legacy.issues)

    # DeepSeek-V4.1 packed FP4-in-I8 + F8_E8M0: classified as fp8 (not mixed), valid on A5, rejected on A3.
    ds_a5 = check_checkpoint(ds_ckpt, hardware_arch="A5")
    assert ds_a5.valid is True
    assert ds_a5.quantization_family == "fp8"
    assert ds_a5.hardware_compatible is True

    ds_a3 = check_checkpoint(ds_ckpt, hardware_arch="A3")
    assert ds_a3.valid is False
    assert ds_a3.hardware_compatible is False

    # Unquantized BF16: valid on every Ascend generation.
    for arch in ("A2", "A3", "A5", "310P"):
        bf_rep = check_checkpoint(bf16_ckpt, hardware_arch=arch)
        assert bf_rep.valid is True
        assert bf_rep.quantization_family == "float"
        assert bf_rep.hardware_compatible is True


def test_zero_flag_auto_detection_via_env_machines_json_and_remote_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    a3_ckpt = _make_int8_a3_checkpoint(tmp_path / "qwen4_int8")
    a5_ckpt = _make_mxfp_a5_checkpoint(tmp_path / "qwen4_mxfp")

    # 1) Zero-flag local CLI auto-detects via ASCEND_SOC_VERSION env without --arch.
    monkeypatch.setenv("ASCEND_SOC_VERSION", "Ascend950DT")
    rc = check_cli_main(["checkpoint", str(a3_ckpt), "--json"])
    assert rc == 3
    doc = json.loads(capsys.readouterr().out)
    assert doc["error_code"] == "CHECKPOINT_PREFLIGHT_FAILED"
    assert doc["payload"]["hardware_arch"] == "A5"
    assert doc["payload"]["hardware_arch_source"] == "local_probe"
    assert doc["payload"]["hardware_compatible"] is False
    assert any(i["code"] == "checkpoint_arch_incompatible" for i in doc["payload"]["issues"])

    rc_ok = check_cli_main(["checkpoint", str(a5_ckpt), "--json"])
    assert rc_ok == 0
    doc_ok = json.loads(capsys.readouterr().out)
    assert doc_ok["payload"]["valid"] is True
    assert doc_ok["payload"]["hardware_compatible"] is True
    monkeypatch.delenv("ASCEND_SOC_VERSION")

    # 2) Remote <target>:<dir> auto-reads machine_type from machines.json and runs isolated stdlib worker.
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(tmp_path / "cfg"))
    machines_path = resolve_machines_path()
    machines_path.parent.mkdir(parents=True, exist_ok=True)
    machines_path.write_text(
        json.dumps(
            {
                "schema_version": "mindie-machines/2",
                "machines": {
                    "a3-box": {"ssh_host": "192.0.2.10", "ssh_user": "root", "machine_type": "A3"},
                    "untyped-box": {"ssh_host": "192.0.2.11", "ssh_user": "root"},
                },
            }
        ),
        encoding="utf-8",
    )

    def _run_isolated(target: str, script: str, payload: dict[str, Any]) -> dict[str, Any]:
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
        if target == "untyped-box":
            env["ASCEND_SOC_VERSION"] = "Ascend950DT"
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-c", script],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            env=env,
            timeout=20.0,
            check=False,
        )
        assert proc.returncode == 0, f"isolated worker failed: {proc.stderr}"
        return json.loads(proc.stdout)

    # A5 MXFP checkpoint checked against registered A3 machine -> rejected via machines_json!
    rep_a3 = check_checkpoint(f"a3-box:{a5_ckpt}", remote_runner=_run_isolated)
    assert rep_a3.executed_remotely is True
    assert rep_a3.valid is False
    assert rep_a3.hardware_arch == "A3"
    assert rep_a3.hardware_arch_source == "machines_json"
    assert rep_a3.hardware_compatible is False

    # Unregistered machine_type -> remote worker auto-probes target SoC (local_probe -> A5)!
    rep_remote_probe = check_checkpoint(f"untyped-box:{a3_ckpt}", remote_runner=_run_isolated)
    assert rep_remote_probe.executed_remotely is True
    assert rep_remote_probe.valid is False
    assert rep_remote_probe.hardware_arch == "A5"
    assert rep_remote_probe.hardware_arch_source == "local_probe"
    assert rep_remote_probe.hardware_compatible is False
    assert build_remote_checkpoint_script()


@pytest.mark.live_npu
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="Set MINDIE_LIVE_NPU=1 on an Ascend host")
def test_live_npu_auto_probes_soc_via_npu_smi(tmp_path: Path) -> None:
    """Real Ascend hardware test: zero-flag check_checkpoint auto-detects SoC from live npu-smi info."""
    arch = _probe_local_hardware_arch(allow_under_pytest=True)
    assert arch in {"A2", "A3", "A5", "A6", "310P"}, f"Expected live Ascend arch from npu-smi info, got {arch!r}"
    wrong_ckpt = _make_int8_a3_checkpoint(tmp_path / "int8_ckpt") if arch in {"A5", "A6"} else _make_mxfp_a5_checkpoint(tmp_path / "fp8_ckpt")
    right_ckpt = _make_mxfp_a5_checkpoint(tmp_path / "fp8_ok") if arch in {"A5", "A6"} else _make_int8_a3_checkpoint(tmp_path / "int8_ok")

    bad = check_checkpoint(wrong_ckpt, hardware_arch=arch)
    assert bad.valid is False and bad.hardware_compatible is False
    good = check_checkpoint(right_ckpt, hardware_arch=arch)
    assert good.valid is True and good.hardware_compatible is True
