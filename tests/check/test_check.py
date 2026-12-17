# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tests for `mindie_agent.check` (zero-torch checkpoint, env, hccl_shm, CLI)."""

from __future__ import annotations

import ast
import importlib.abc
import json
import os
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.check import (
    ENV_VALIDATORS,
    check_checkpoint,
    check_env,
    classify_tensor_role,
    cmd_checkpoint,
    cmd_env,
    inspect_stale_hccl_shm,
    parse_target_and_path,
    read_proc_environ,
    validate_vllm_ascend_runtime_env,
)
from mindie_agent.check.checkpoint import (
    MAX_REMOTE_CHECKPOINT_SCRIPT_BYTES,
    build_remote_checkpoint_script,
    scan_checkpoint_headers,
)
from mindie_agent.check.cli import main as check_cli_main
from mindie_agent.check.env_check import build_remote_env_script

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECK_PKG_DIR = REPO_ROOT / "mindie_agent" / "check"


def _write_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, list[int], bytes]],
    *,
    metadata: dict[str, str] | None = None,
    override_offsets: dict[str, list[int]] | None = None,
    truncate_payload_by: int = 0,
) -> Path:
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = metadata
    payload = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(payload)
        payload.extend(raw)
        end = len(payload)
        offsets = override_offsets[name] if override_offsets and name in override_offsets else [start, end]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": offsets}
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    body = bytes(payload[: len(payload) - truncate_payload_by]) if truncate_payload_by else bytes(payload)
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + body)
    return path


class _TorchImportBlocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname == "torch" or fullname.startswith(("torch.", "torch_npu")):
            raise AssertionError(f"Forbidden torch import attempted: {fullname}")
        return None


@pytest.mark.tier0
def test_check_package_zero_torch_ast_and_runtime() -> None:
    forbidden = {"torch", "torch_npu"}
    for py_file in sorted(CHECK_PKG_DIR.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"{py_file}: imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"{py_file}: imports {node.module}"

    blocker = _TorchImportBlocker()
    sys.meta_path.insert(0, blocker)
    try:
        report = check_env(env={})
        assert report.valid is True
        assert "torch" not in sys.modules
        assert "torch_npu" not in sys.modules
    finally:
        sys.meta_path.remove(blocker)


@pytest.mark.tier0
def test_parse_target_and_path_handles_windows_and_remote() -> None:
    assert parse_target_and_path("/data/models/qwen") == (None, "/data/models/qwen")
    assert parse_target_and_path("./models/qwen") == (None, "./models/qwen")
    assert parse_target_and_path(r"C:\models\qwen") == (None, r"C:\models\qwen")
    assert parse_target_and_path("D:/models/qwen") == (None, "D:/models/qwen")
    assert parse_target_and_path("npu-a3:/data/models/qwen") == ("npu-a3", "/data/models/qwen")


@pytest.mark.tier0
def test_checkpoint_valid_and_role_accounting(tmp_path: Path) -> None:
    model_dir = tmp_path / "valid_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"hidden_size": 512, "num_attention_heads": 4, "torch_dtype": "bfloat16"}),
        encoding="utf-8",
    )
    # head_dim = 128, bf16 = 2B => 256B % 32 == 0 (aligned)
    _write_safetensors(
        model_dir / "model-00001-of-00001.safetensors",
        {
            "model.embed_tokens.weight": ("BF16", [16, 16], b"\x00" * (16 * 16 * 2)),
            "model.layers.0.self_attn.q_proj.weight": ("BF16", [512, 512], b"\x00" * (512 * 512 * 2)),
            "model.layers.0.mlp.shared_experts.gate_proj.weight": ("BF16", [16, 16], b"\x00" * (16 * 16 * 2)),
            "model.layers.0.mlp.experts.0.gate_proj.weight": ("BF16", [32, 32], b"\x00" * (32 * 32 * 2)),
            "model.layers.0.input_layernorm.weight": ("BF16", [16], b"\x00" * (16 * 2)),
        },
    )

    assert classify_tensor_role("model.layers.0.mlp.shared_experts.w1") == "shared_expert"
    assert classify_tensor_role("model.layers.0.mlp.experts.3.up_proj.weight") == "routed_expert"

    report = check_checkpoint(model_dir, tp_size=2, ep_size=4, per_die_hbm_gb=64.0)
    assert report.schema == "mindie-checkpoint-preflight/1"
    assert report.valid is True
    assert report.shard_count == 1
    assert report.head_dim == 128
    assert report.head_dim_elem_bytes == 2
    assert report.ub_32b_aligned is True
    assert report.issues == ()

    roles = {item.role: item for item in report.role_breakdown}
    assert roles["routed_expert"].per_die_bytes == (32 * 32 * 2) // 4
    assert roles["attention"].per_die_bytes == (512 * 512 * 2) // 2
    assert roles["other"].per_die_bytes == 16 * 2


@pytest.mark.tier0
def test_checkpoint_check1_missing_truncated_oob_and_size_mismatch(tmp_path: Path) -> None:
    model_dir = tmp_path / "broken_model"
    model_dir.mkdir()
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "a": "shard-missing.safetensors",
                    "b": "shard-trunc.safetensors",
                    "c": "shard-oob.safetensors",
                    "d": "shard-mismatch.safetensors",
                    "e": "../escape.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "shard-trunc.safetensors").write_bytes(b"\x01\x02\x03")
    _write_safetensors(
        model_dir / "shard-oob.safetensors",
        {"c": ("BF16", [4, 4], b"\x00" * 32)},
        truncate_payload_by=10,
    )
    _write_safetensors(
        model_dir / "shard-mismatch.safetensors",
        {"d": ("BF16", [4, 4], b"\x00" * 16)},  # 4*4*2=32 expected, 16 provided
    )

    report = check_checkpoint(model_dir)
    assert report.valid is False
    codes = {issue.code for issue in report.issues}
    assert "missing_shard" in codes
    assert "truncated_shard" in codes
    assert "tensor_offset_out_of_bounds" in codes
    assert "tensor_byte_size_mismatch" in codes
    assert "unsafe_shard_path" in codes
    assert "shard-missing.safetensors" in report.missing_shards
    assert "shard-trunc.safetensors" in report.truncated_shards


@pytest.mark.tier0
def test_checkpoint_check2_hbm_fit_warning_and_error(tmp_path: Path) -> None:
    model_dir = tmp_path / "hbm_model"
    model_dir.mkdir()
    # Synthesize a 16-byte file whose header is valid? No, read_safetensors_header checks file size.
    # Use a 2 MiB sparse-like real file and set per_die_hbm_gb proportionally small (~0.002 GB).
    payload = b"\x00" * (2 * 1024 * 1024)
    _write_safetensors(
        model_dir / "model.safetensors",
        {"model.layers.0.self_attn.q_proj.weight": ("BF16", [1024, 1024], payload)},
    )
    (model_dir / "config.json").write_text(
        json.dumps({"head_dim": 128, "torch_dtype": "bfloat16"}), encoding="utf-8",
    )
    # The 95% limit for 0.0023 GB is 2,185,000 B, slightly above 2 MiB.
    warn_report = check_checkpoint(model_dir, tp_size=1, per_die_hbm_gb=0.0023)
    assert warn_report.valid is True
    assert any(i.code == "hbm_weight_overflow" and i.severity == "warning" for i in warn_report.issues)

    err_report = check_checkpoint(model_dir, tp_size=1, per_die_hbm_gb=0.0015)
    assert err_report.valid is False
    assert any(i.code == "hbm_weight_overflow" and i.severity == "error" for i in err_report.issues)

    ok_report = check_checkpoint(model_dir, tp_size=2, per_die_hbm_gb=0.0015)
    assert ok_report.valid is True


@pytest.mark.tier0
def test_checkpoint_check3_moe_fake_quant_oom_trap_vs_true_quant(tmp_path: Path) -> None:
    fake_dir = tmp_path / "fake_quant_moe"
    fake_dir.mkdir()
    (fake_dir / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "W8A8"}, "head_dim": 128, "torch_dtype": "bfloat16"}),
        encoding="utf-8",
    )
    _write_safetensors(
        fake_dir / "model.safetensors",
        {
            "model.layers.0.mlp.experts.0.gate_proj.weight": ("BF16", [16, 16], b"\x00" * 512),
            "model.layers.0.mlp.experts.1.gate_proj.weight": ("BF16", [16, 16], b"\x00" * 512),
        },
    )
    fake_report = check_checkpoint(fake_dir)
    assert fake_report.valid is False
    assert fake_report.declared_quantization == "W8A8"
    assert any(i.code == "moe_fake_quant_oom_risk" and i.severity == "error" for i in fake_report.issues)

    true_dir = tmp_path / "true_quant_moe"
    true_dir.mkdir()
    (true_dir / "config.json").write_text(
        json.dumps({"head_dim": 128, "torch_dtype": "bfloat16"}),
        encoding="utf-8",
    )
    (true_dir / "quant_model_description.json").write_text(
        json.dumps({"model_quant_type": "W8A8"}),
        encoding="utf-8",
    )
    _write_safetensors(
        true_dir / "model.safetensors",
        {
            "model.layers.0.mlp.experts.0.gate_proj.weight": ("I8", [16, 16], b"\x00" * 256),
            "model.layers.0.mlp.experts.0.gate_proj.weight_scale": ("F32", [16], b"\x00" * 64),
        },
    )
    true_report = check_checkpoint(true_dir)
    assert true_report.valid is True
    assert not any(i.code == "moe_fake_quant_oom_risk" for i in true_report.issues)


@pytest.mark.tier0
def test_checkpoint_check4_ub_32b_alignment(tmp_path: Path) -> None:
    unaligned_dir = tmp_path / "ub_unaligned"
    unaligned_dir.mkdir()
    (unaligned_dir / "config.json").write_text(
        json.dumps({"head_dim": 72, "torch_dtype": "bfloat16"}),
        encoding="utf-8",
    )
    _write_safetensors(
        unaligned_dir / "model.safetensors",
        {"model.layers.0.self_attn.q_proj.weight": ("BF16", [72, 72], b"\x00" * (72 * 72 * 2))},
    )
    # 72 * 2 = 144 B, 144 % 32 == 16 != 0
    report = check_checkpoint(unaligned_dir)
    assert report.valid is False
    assert report.ub_32b_aligned is False
    assert any(i.code == "ascend_ub_32b_unaligned" and i.severity == "error" for i in report.issues)

    # With fp32 override: 72 * 4 = 288 B, 288 % 32 == 0
    fp32_report = check_checkpoint(unaligned_dir, dtype="fp32")
    assert fp32_report.valid is True
    assert fp32_report.ub_32b_aligned is True


@pytest.mark.tier0
def test_checkpoint_remote_inplace_wrapper(tmp_path: Path) -> None:
    model_dir = tmp_path / "remote_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"head_dim": 72, "torch_dtype": "bfloat16"}),
        encoding="utf-8",
    )
    _write_safetensors(
        model_dir / "model.safetensors",
        {"model.layers.0.self_attn.q_proj.weight": ("BF16", [72, 72], b"\x00" * (72 * 72 * 2))},
    )

    def _exec_remote_script(target: str, script: str, payload: dict[str, Any]) -> dict[str, Any]:
        assert target == "ascend-a3"
        ns: dict[str, Any] = {}
        exec(compile(script, "<remote_ckpt>", "exec"), ns)
        result = ns["run"](payload)
        serialized = json.dumps(result).encode("utf-8")
        assert len(serialized) < 4096
        return result

    script = build_remote_checkpoint_script()
    assert len(script.encode("utf-8")) <= MAX_REMOTE_CHECKPOINT_SCRIPT_BYTES
    report = check_checkpoint(
        f"ascend-a3:{model_dir}",
        tp_size=2,
        remote_runner=_exec_remote_script,
    )
    assert report.executed_remotely is True
    assert report.target == "ascend-a3"
    assert report.valid is False
    assert report.ub_32b_aligned is False
    assert any(i.code == "ascend_ub_32b_unaligned" for i in report.issues)


@pytest.mark.tier0
def test_env_check_all_4_vllm_ascend_conflict_rules() -> None:
    assert list(ENV_VALIDATORS) == ["vllm-ascend"]

    # Clean env passes
    ok_rep = check_env(env={"ASCEND_LAUNCH_BLOCKING": "0"})
    assert ok_rep.valid is True
    assert ok_rep.status == "ok"
    assert ok_rep.deletion_authorized is False

    # Rule 1: ACLGraph + ASCEND_LAUNCH_BLOCKING=1 => error; DUMP_GE_GRAPH=2 => warning
    r1 = check_env(env={"ASCEND_LAUNCH_BLOCKING": "1", "DUMP_GE_GRAPH": "2"})
    assert r1.valid is False
    assert r1.status == "invalid"
    assert any(c.code == "aclgraph_launch_blocking_conflict" for c in r1.conflicts)
    assert any(w.code == "aclgraph_launch_blocking_conflict" for w in r1.warnings)
    assert ("ASCEND_LAUNCH_BLOCKING", "0") in r1.recommended_env

    # Rule 1 under enforce_eager has no launch_blocking error
    r1_eager = check_env(env={"ASCEND_LAUNCH_BLOCKING": "1"}, enforce_eager=True)
    assert r1_eager.valid is True

    # Rule 2: Custom ops missing op_api/lib in LD_LIBRARY_PATH
    r2 = check_env(
        env={
            "ASCEND_CUSTOM_OPP_PATH": "/opt/custom/vendor",
            "LD_LIBRARY_PATH": "/usr/local/lib",
        }
    )
    assert r2.valid is False
    assert any(c.code == "missing_custom_op_library_path" for c in r2.conflicts)
    assert any(
        k == "LD_LIBRARY_PATH" and "/opt/custom/vendor/op_api/lib" in v
        for k, v in r2.recommended_env
    )

    # Rule 2 satisfied when op_api/lib is present OR VLLM_BATCH_INVARIANT=1
    assert check_env(
        env={
            "ASCEND_CUSTOM_OPP_PATH": "/opt/custom/vendor",
            "LD_LIBRARY_PATH": "/opt/custom/vendor/op_api/lib:/usr/local/lib",
        }
    ).valid is True
    assert check_env(
        env={"ASCEND_CUSTOM_OPP_PATH": "/opt/custom/vendor", "VLLM_BATCH_INVARIANT": "1"}
    ).valid is True

    # Rule 3: loopback + mismatched ifnames + multi_node missing
    r3_loop = check_env(env={"HCCL_SOCKET_IFNAME": "lo", "VLLM_HOST_IP": "127.0.0.1"})
    assert r3_loop.valid is False
    assert any(c.code == "multinode_socket_ifname_mismatch" for c in r3_loop.conflicts)

    r3_mismatch = check_env(
        env={"HCCL_SOCKET_IFNAME": "eth0", "GLOO_SOCKET_IFNAME": "bond0"}
    )
    assert r3_mismatch.valid is False
    assert any(c.code == "multinode_socket_ifname_mismatch" for c in r3_mismatch.conflicts)

    r3_multi_missing = check_env(env={}, multi_node=True)
    assert r3_multi_missing.valid is False
    assert any(c.code == "multinode_socket_ifname_mismatch" for c in r3_multi_missing.conflicts)

    # Rule 4: sleep + expandable_segments:True => error; dyn/MoE + False => error; unset => warning; mixed legacy => warning
    r4_sleep = check_env(
        env={"PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True"},
        enable_sleep_mode=True,
    )
    assert r4_sleep.valid is False
    assert any(c.code == "npu_allocator_fragmentation_hazard" for c in r4_sleep.conflicts)
    assert ("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:False") in r4_sleep.recommended_env

    r4_moe_err = check_env(
        env={"PYTORCH_NPU_ALLOC_CONF": "expandable_segments:False"},
        dynamic_shape_or_moe=True,
    )
    assert r4_moe_err.valid is False
    assert any(c.code == "npu_allocator_fragmentation_hazard" for c in r4_moe_err.conflicts)

    r4_moe_warn = check_env(env={}, dynamic_shape_or_moe=True)
    assert r4_moe_warn.valid is True
    assert r4_moe_warn.status == "warning"
    assert any(w.code == "npu_allocator_fragmentation_hazard" for w in r4_moe_warn.warnings)

    issues_mix, _ = validate_vllm_ascend_runtime_env(
        {"PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True,max_split_size_mb:128"}
    )
    assert any(
        i.code == "npu_allocator_fragmentation_hazard" and i.severity == "warning"
        for i in issues_mix
    )


@pytest.mark.tier0
def test_hccl_shm_read_only_never_deletes_and_remote_env(tmp_path: Path) -> None:
    shm_dir = tmp_path / "shm"
    shm_dir.mkdir()
    stale = shm_dir / "hccl_rank0_old"
    fresh = shm_dir / "hccl_rank1_fresh"
    other = shm_dir / "not_hccl_file"
    stale.write_bytes(b"stale-data")
    fresh.write_bytes(b"fresh-data")
    other.write_bytes(b"other-data")

    now = time.time()
    os.utime(stale, (now - 3600, now - 3600))
    os.utime(fresh, (now - 10, now - 10))

    scan = inspect_stale_hccl_shm(shm_dir, stale_after_sec=900, max_entries=200, now_epoch=now)
    assert scan.deletion_authorized is False
    assert scan.entries_scanned == 2
    assert scan.truncated is False
    stale_entries = [e for e in scan.entries if e.stale_candidate]
    assert len(stale_entries) == 1
    assert stale_entries[0].deletion_authorized is False
    assert "rm -f --" in stale_entries[0].suggested_cleanup_cmd
    # Files MUST remain completely untouched on disk
    assert stale.exists() and fresh.exists() and other.exists()

    # Truncation cap test
    scan_cap = inspect_stale_hccl_shm(shm_dir, stale_after_sec=900, max_entries=1, now_epoch=now)
    assert scan_cap.entries_scanned == 1
    assert scan_cap.truncated is True

    # Integrate with check_env & /proc/<pid>/environ
    proc_root = tmp_path / "proc"
    pid_dir = proc_root / "4242"
    pid_dir.mkdir(parents=True)
    (pid_dir / "environ").write_bytes(b"ASCEND_LAUNCH_BLOCKING=0\x00HCCL_SOCKET_IFNAME=eth0\x00")
    parsed_env, env_trunc = read_proc_environ(4242, proc_root=proc_root)
    assert env_trunc is False
    assert parsed_env["HCCL_SOCKET_IFNAME"] == "eth0"

    env_rep = check_env(
        pid=4242,
        proc_root=proc_root,
        check_shm=True,
        shm_dir=shm_dir,
    )
    assert env_rep.host_probe is not None
    if not env_rep.host_probe.davinci_devices:
        assert "davinci_devices_missing" in {issue.code for issue in env_rep.conflicts}
    assert env_rep.deletion_authorized is False
    assert any(w.code == "stale_hccl_shm_detected" for w in env_rep.warnings)
    assert stale.exists()

    # Remote env script execution
    def _exec_remote_env(target: str, script: str, payload: dict[str, Any]) -> dict[str, Any]:
        assert target == "npu-node"
        ns: dict[str, Any] = {}
        exec(compile(script, "<remote_env>", "exec"), ns)
        return ns["run"](payload)

    remote_rep = check_env(
        target="npu-node",
        shm_dir=shm_dir,
        remote_runner=_exec_remote_env,
    )
    assert remote_rep.executed_remotely is True
    assert remote_rep.deletion_authorized is False
    assert remote_rep.shm_entries_scanned == 2
    assert build_remote_env_script()


@pytest.mark.tier0
def test_check_cli_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    model_dir = tmp_path / "cli_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"head_dim": 64, "torch_dtype": "bfloat16"}),
        encoding="utf-8",
    )
    _write_safetensors(
        model_dir / "model.safetensors",
        {"model.layers.0.self_attn.q_proj.weight": ("BF16", [64, 64], b"\x00" * (64 * 64 * 2))},
    )

    rc = cmd_checkpoint([str(model_dir), "--tp", "2", "--json"])
    assert rc == 0
    ckpt_env = json.loads(capsys.readouterr().out)
    assert ckpt_env["schema"] == "mindie.result/1"
    out = ckpt_env["payload"]
    assert out["valid"] is True
    assert out["ub_32b_aligned"] is True

    rc_env = cmd_env(["--json"])
    assert rc_env in (0, 3)
    env_envelope = json.loads(capsys.readouterr().out)
    assert env_envelope["schema"] == "mindie.result/1"
    env_out = env_envelope["payload"]
    assert env_out["schema"] == "mindie-env-preflight/1"
    assert env_out["deletion_authorized"] is False

    assert check_cli_main(["--help"]) == 0
    assert check_cli_main(["unknown"]) == 2


def _run_checkpoint_worker(
    _host: str, script: str, payload: dict[str, Any],
) -> dict[str, Any]:
    from mindie_agent.core.outcome import Deadline
    from mindie_agent.core.process import ProcessSpec, run_owned

    with tempfile.TemporaryDirectory() as worker_dir:
        worker_path = Path(worker_dir) / "worker.py"
        worker_path.write_text(script, encoding="utf-8")
        outcome = run_owned(ProcessSpec(
            (sys.executable, "-I", "-S", str(worker_path)), Deadline.from_timeout(10),
            stdin_bytes=json.dumps(payload).encode(),
        ))
    if outcome.exit_code != 0:
        raise ValueError(outcome.stderr.decode())
    return json.loads(outcome.stdout)


@pytest.mark.tier1
@pytest.mark.parametrize("weight_map", [None, {}, {"a": "model.safetensors", "b": 7}])
def test_present_malformed_index_blocks_both_checkpoint_operations(tmp_path, weight_map):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"head_dim": 16, "torch_dtype": "bf16"}', encoding="utf-8")
    _write_safetensors(model / "model.safetensors", {"q_proj.weight": ("BF16", [16], bytes(32))})
    index = model / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
    for path in (model, f"worker.example:{model}"):
        checked = check_checkpoint(path, remote_runner=_run_checkpoint_worker)
        assert checked.valid is False and checked.shard_count == 0
        assert [issue.code for issue in checked.issues] == ["invalid_checkpoint_index"]
        with pytest.raises(ValueError, match="weight_map"):
            scan_checkpoint_headers(path, remote_runner=_run_checkpoint_worker)


@pytest.mark.tier1
def test_checkpoint_checks_geometry_and_dtype_before_reporting_valid(tmp_path):
    shard = _write_safetensors(
        tmp_path / "model.safetensors",
        {"model.layers.0.self_attn.q_proj.weight": ("BF16", [16, 16], bytes(512))},
    )
    for path in (tmp_path, f"worker.example:{tmp_path}"):
        report = check_checkpoint(path, remote_runner=_run_checkpoint_worker)
        assert report.shard_count == 1
        assert report.valid is False and report.ub_32b_aligned is None
        assert "ascend_ub_alignment_unavailable" in {issue.code for issue in report.issues}
        with pytest.raises(ValueError, match=r"Unsupported --dtype"):
            check_checkpoint(path, dtype="unsupported16", remote_runner=_run_checkpoint_worker)

    dispatches = []

    def track_worker(*args):
        dispatches.append(args)
        return _run_checkpoint_worker(*args)

    with pytest.raises(ValueError, match=r"Unsupported --dtype"):
        check_checkpoint(f"worker.example:{tmp_path}", dtype="unsupported16", remote_runner=track_worker)
    assert dispatches == []

    config = tmp_path / "config.json"
    config.write_text('{"head_dim": 16, "torch_dtype": "unsupported16"}', encoding="utf-8")
    local = check_checkpoint(tmp_path)
    remote = check_checkpoint(f"worker.example:{tmp_path}", remote_runner=_run_checkpoint_worker)
    assert local.valid and remote.valid
    assert local.role_breakdown == remote.role_breakdown
    assert local.ub_32b_aligned is remote.ub_32b_aligned is True

    scan = scan_checkpoint_headers(f"worker.example:{tmp_path}", remote_runner=_run_checkpoint_worker)
    assert scan["tensor_name_patterns"]["detected_quantization"] == ["BF16"]
    initial_fingerprint = scan["scan_fingerprint_sha256"]
    _write_safetensors(shard, {"model.layers.0.self_attn.q_proj.weight": ("F16", [16], bytes(32))})
    changed = scan_checkpoint_headers(tmp_path)
    assert changed["scan_fingerprint_sha256"] != initial_fingerprint
    assert changed["tensor_name_patterns"]["detected_quantization"] == ["FP16"]

    for spelling in ("unsupported16", None, "float32"):
        config.write_text(json.dumps({"hidden_size": 32, "torch_dtype": spelling}), encoding="utf-8")
        local = scan_checkpoint_headers(config)
        remote = scan_checkpoint_headers(f"worker.example:{config}", remote_runner=_run_checkpoint_worker)
        for report in (local, remote):
            patterns = report["tensor_name_patterns"]
            assert patterns["detected_quantization"] == (["FP32"] if spelling == "float32" else [])
            assert patterns["dtype_detection_status"] == ("detected" if spelling == "float32" else "unavailable")


@pytest.mark.tier1
def test_check_env_returns_inline_shm_summary_and_recommends_non_loopback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    variables = ("HCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME")
    for var, interface in zip(variables, ("lo", "lo0", "lo"), strict=True):
        monkeypatch.setenv(var, interface)
    for index in range(201):
        (tmp_path / f"hccl-{index:03d}-{'x' * 160}").touch()

    code = cmd_env(["--multi-node", "--check-shm", "--shm-dir", str(tmp_path), "--json"])
    assert code == 3
    result = json.loads(capsys.readouterr().out)
    report = result["payload"]
    assert result["spill"] is None
    assert report["shm_entries_scanned"] == 200 and report["shm_truncated"]
    assert len(report["stale_hccl_shm"]) < 200
    recommendations = dict(report["recommended_env"])
    assert [recommendations[var] for var in variables] == ["<non-loopback-nic>"] * 3

    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "eth0")
    assert cmd_env(["--multi-node", "--json"]) == 3
    report = json.loads(capsys.readouterr().out)["payload"]
    recommendations = dict(report["recommended_env"])
    assert [recommendations[var] for var in variables] == ["eth0"] * 3


@pytest.mark.tier1
def test_remote_env_rejects_malformed_envelope_and_reports_shm_failures(tmp_path):
    def invalid_transport(_host, _script, _payload):
        return {"schema": "mindie-remote-env-probe/1", "env": [], "host_probe": {}}

    host = "worker.example"
    invalid = check_env(target=host, remote_runner=invalid_transport)
    assert invalid.valid is False
    assert {issue.code for issue in invalid.conflicts} >= {
        "remote_env_evidence_unavailable", "remote_host_probe_unavailable",
    }

    observations = []

    def run_probe(*args):
        evidence = _run_checkpoint_worker(*args)
        observations.append(evidence)
        return evidence

    missing = check_env(target=host, shm_dir=tmp_path / "missing", remote_runner=run_probe)
    assert missing.valid is False
    assert observations[-1]["host_probe"]["shm_capacity_status"] == "failed"
    assert observations[-1]["shm_enumeration_status"] == "failed"
    assert {issue.code for issue in missing.conflicts} >= {"shm_capacity_unavailable", "shm_inventory_incomplete"}

    (tmp_path / "hccl-first").touch()
    (tmp_path / "hccl-second").touch()
    capped = check_env(target=host, shm_dir=tmp_path, max_shm_entries=1, remote_runner=run_probe)
    assert capped.valid is False and capped.shm_truncated
    assert observations[-1]["host_probe"]["shm_capacity_status"] == "ok"
    assert observations[-1]["shm_enumeration_status"] == "incomplete"
    codes = {issue.code for issue in capped.conflicts}
    assert "shm_inventory_incomplete" in codes
    assert "shm_capacity_unavailable" not in codes


@pytest.mark.tier0
def test_checkpoint_modelslim_scale_bias_and_quant_params_not_flagged_as_fake_quant(
    tmp_path: Path,
) -> None:
    """2D F32/F16 quant metadata (e.g. ModelSlim W4A8 scale_bias) must not trigger moe_fake_quant_oom_risk."""
    model_dir = tmp_path / "qwen4_w4a8c8"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"head_dim": 128, "torch_dtype": "bfloat16"}),
        encoding="utf-8",
    )
    prefix = "model.language_model.layers.0.mlp.experts.1"
    (model_dir / "quant_model_description.json").write_text(
        json.dumps(
            {
                "model_quant_type": "W4A8_DYNAMIC",
                f"{prefix}.down_proj.weight": "W4A8_DYNAMIC",
                f"{prefix}.down_proj.weight_scale": "W4A8_DYNAMIC",
                f"{prefix}.down_proj.weight_offset": "W4A8_DYNAMIC",
                f"{prefix}.down_proj.scale_bias": "W4A8_DYNAMIC",
                f"{prefix}.gate_proj.weight": "W4A8_DYNAMIC",
                f"{prefix}.gate_proj.weight_scale_second": "W4A8_DYNAMIC",
                f"{prefix}.gate_proj.weight_offset_second": "W4A8_DYNAMIC",
                f"{prefix}.up_proj.weight": "FP8",
                f"{prefix}.up_proj.weight_scale_inv": "FP8",
                f"{prefix}.up_proj.scales": "W4A16_AWQ",
            }
        ),
        encoding="utf-8",
    )
    # Place scale_bias BEFORE weight to verify blueprint shape inference skips quant params.
    tensors = {
        f"{prefix}.down_proj.scale_bias": ("F32", [64, 16], b"\x00" * (64 * 16 * 4)),
        f"{prefix}.down_proj.weight_scale": ("F32", [64, 1], b"\x00" * (64 * 4)),
        f"{prefix}.down_proj.weight_offset": ("F32", [64, 1], b"\x00" * (64 * 4)),
        f"{prefix}.down_proj.weight": ("I8", [32, 64], b"\x00" * (32 * 64)),
        f"{prefix}.gate_proj.weight_scale_second": ("F32", [16, 16], b"\x00" * (16 * 16 * 4)),
        f"{prefix}.gate_proj.weight_offset_second": ("F32", [16, 16], b"\x00" * (16 * 16 * 4)),
        f"{prefix}.gate_proj.weight": ("I8", [32, 64], b"\x00" * (32 * 64)),
        f"{prefix}.up_proj.weight_scale_inv": ("F32", [16, 16], b"\x00" * (16 * 16 * 4)),
        f"{prefix}.up_proj.scales": ("F16", [16, 16], b"\x00" * (16 * 16 * 2)),
        f"{prefix}.up_proj.weight": ("F8_E4M3", [64, 64], b"\x00" * (64 * 64)),
        "model.language_model.layers.0.mlp.experts.w13_scale_bias": (
            "F32", [8, 16], b"\x00" * (8 * 16 * 4),
        ),
        "model.language_model.layers.0.mlp.experts.w13_weight": (
            "I8", [8, 32, 64], b"\x00" * (8 * 32 * 64),
        ),
    }
    _write_safetensors(model_dir / "model.safetensors", tensors)
    expected_total_bytes = sum(len(raw) for _, _, raw in tensors.values())

    for spec in (model_dir, f"worker.example:{model_dir}"):
        report = check_checkpoint(spec, remote_runner=_run_checkpoint_worker)
        assert report.valid is True
        assert report.issues == ()
        assert report.declared_quantization == "W4A8_DYNAMIC"
        assert report.total_weight_bytes == expected_total_bytes

    scan = scan_checkpoint_headers(model_dir)
    quant_scale_bytes = sum(
        len(raw)
        for name, (_, _, raw) in tensors.items()
        if not name.endswith(("weight",))
    )
    assert scan["category_accounting"]["quant_scales"]["bytes"] == quant_scale_bytes
    assert scan["scale_parent_bytes"]["moe_routed_experts"] == quant_scale_bytes
    assert scan["category_accounting"]["quant_scales"]["params"] == 0
    assert scan["tensor_name_patterns"]["inferred_shapes"]["expert_down_proj"] == [32, 64]

    # Adding a real unquantized BF16 MoE projection weight MUST still fail strictly.
    tensors["model.language_model.layers.0.mlp.experts.2.down_proj.weight"] = (
        "BF16", [32, 32], b"\x00" * (32 * 32 * 2),
    )
    _write_safetensors(model_dir / "model.safetensors", tensors)
    for spec in (model_dir, f"worker.example:{model_dir}"):
        bad = check_checkpoint(spec, remote_runner=_run_checkpoint_worker)
        assert bad.valid is False
        assert any(
            issue.code == "moe_fake_quant_oom_risk" and issue.severity == "error"
            for issue in bad.issues
        )
