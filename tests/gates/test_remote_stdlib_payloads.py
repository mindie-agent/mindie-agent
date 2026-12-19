# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Check remote payload syntax and run stdlib payloads and calibration guards under `python3 -I -S`."""

from __future__ import annotations

import ast
import base64
import importlib.util
import json
import os
import stat
import struct
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.check.checkpoint import build_remote_checkpoint_script
from mindie_agent.check.env_check import build_remote_env_script
from mindie_agent.core.io import atomic_write_text
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessOutcome, ProcessSpec, run_owned
from mindie_agent.debugger.slim_moe import build_remote_slim_moe_script
from mindie_agent.debugger.triage import build_remote_triage_script
from mindie_agent.integrations.calibration_worker import stage_script

REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_REMOTE_STDOUT_BYTES = 512 * 1024

ALLOWED_STDLIB_ROOTS: frozenset[str] = frozenset(
    {
        "base64",
        "builtins",
        "collections",
        "concurrent",
        "configparser",
        "dataclasses",
        "datetime",
        "errno",
        "functools",
        "hashlib",
        "heapq",
        "importlib",
        "io",
        "json",
        "lzma",
        "math",
        "os",
        "pathlib",
        "platform",
        "posixpath",
        "re",
        "resource",
        "shlex",
        "shutil",
        "socket",
        "stat",
        "struct",
        "subprocess",
        "sys",
        "tempfile",
        "time",
        "types",
        "urllib",
        "zlib",
    }
)

FORBIDDEN_THIRD_PARTY_ROOTS: frozenset[str] = frozenset(
    {
        "mindie_agent",
        "torch",
        "torch_npu",
        "numpy",
        "yaml",
        "packaging",
        "safetensors",
        "zstandard",
    }
)

REMOTE_PAYLOAD_BUILDERS: tuple[tuple[str, Callable[[], str]], ...] = (
    ("check.env_check", build_remote_env_script),
    ("check.checkpoint", build_remote_checkpoint_script),
    ("debugger.triage", build_remote_triage_script),
    ("debugger.slim_moe", build_remote_slim_moe_script),
)


def _load_timeout_gate_module() -> Any:
    gate_path = REPO_ROOT / "scripts" / "ci" / "check_timeout_before_oserror.py"
    spec = importlib.util.spec_from_file_location("check_timeout_before_oserror_gate", gate_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> Path:
    header: dict[str, Any] = {}
    payload = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(payload)
        payload.extend(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(payload)]}
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hbytes)) + hbytes + bytes(payload))
    return path


def _run_python_isolated_no_site(
    script: str,
    payload: dict[str, Any] | None,
    *,
    cwd: Path,
    env_overrides: dict[str, str] | None = None,
) -> tuple[ProcessOutcome, dict[str, Any]]:
    run_env = {
        key: value for key, value in os.environ.items()
        if key.upper() in {"PATH", "SYSTEMROOT", "WINDIR"}
    }
    run_env.update({"TMPDIR": str(cwd), "TMP": str(cwd), "TEMP": str(cwd)})
    if env_overrides:
        run_env.update(env_overrides)
    # Keep the payload outside the working directory so fixture artifact checks
    # still see only the files created by the payload itself.
    with tempfile.TemporaryDirectory(dir=cwd.parent) as script_dir:
        script_path = Path(script_dir) / "remote_payload.py"
        script_path.write_text(script, encoding="utf-8", newline="\n")
        proc = run_owned(ProcessSpec(
            (sys.executable, "-I", "-B", "-S", str(script_path)),
            Deadline.from_timeout(20.0),
            cwd=cwd,
            env_unset=tuple(os.environ),
            env_overrides=tuple(run_env.items()),
            stdin_bytes=json.dumps(payload).encode("utf-8") if payload is not None else None,
        ))
    assert proc.exit_code == 0, (
        f"python3 -I -S failed (rc={proc.exit_code}): {proc.stderr.decode('utf-8', errors='replace')}"
    )
    assert not proc.stdout_truncated and len(proc.stdout) <= MAX_REMOTE_STDOUT_BYTES, (
        f"Remote payload stdout exceeded {MAX_REMOTE_STDOUT_BYTES} B"
    )
    parsed = json.loads(proc.stdout.splitlines()[-1])
    assert isinstance(parsed, dict)
    if parsed.get("_payload_schema") == "mindie-remote-payload/1":
        assert parsed.get("_payload_ok") is True, f"Remote payload error envelope: {parsed}"
        data = parsed["data"]
        assert isinstance(data, dict)
        return proc, data
    return proc, parsed


def _parse_remote_py38(script: str, name: str) -> ast.Module:
    assert script.strip(), f"{name}: empty remote script"
    tree = ast.parse(script, filename=name, feature_version=(3, 8))
    assert ".removeprefix(" not in script, f"{name}: str.removeprefix requires Python 3.9+"
    assert ".removesuffix(" not in script, f"{name}: str.removesuffix requires Python 3.9+"
    assert "datetime.UTC" not in script, f"{name}: datetime.UTC requires Python 3.11+"
    return tree


@pytest.mark.tier0
def test_remote_stdlib_payloads_ast_allowlist_py38_syntax_and_timeout_rules() -> None:
    """Every remote payload script obeys stdlib allowlist, Python 3.8 syntax, and TimeoutError-before-OSError."""
    timeout_gate = _load_timeout_gate_module()

    for name, builder in REMOTE_PAYLOAD_BUILDERS:
        script_src = builder()
        tree = _parse_remote_py38(script_src, f"<remote:{name}>")

        # 2. Strict stdlib-only import allowlist (0 mindie_agent / torch / third-party)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    assert root not in FORBIDDEN_THIRD_PARTY_ROOTS, f"{name}: forbidden import {alias.name}"
                    assert root in ALLOWED_STDLIB_ROOTS, f"{name}: non-allowlisted import {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".", 1)[0]
                assert root not in FORBIDDEN_THIRD_PARTY_ROOTS, f"{name}: forbidden from-import {node.module}"
                assert root in ALLOWED_STDLIB_ROOTS, f"{name}: non-allowlisted from-import {node.module}"

        # 3. Every except OSError inside the remote script must follow except TimeoutError
        violations = timeout_gate.scan_source(script_src, f"<remote:{name}>")
        assert violations == [], f"{name}: except OSError violations:\n" + "\n".join(violations)


@pytest.mark.tier0
@pytest.mark.parametrize("stage", (1, 2, 3))
def test_calibration_worker_stages_obey_py38_syntax_and_timeout_rules(stage: int) -> None:
    source = stage_script(stage)
    name = f"<remote:integrations.calibration_worker:stage{stage}>"
    _parse_remote_py38(source, name)
    violations = _load_timeout_gate_module().scan_source(source, name)
    assert violations == [], "\n".join(violations)


@pytest.mark.tier1
@pytest.mark.parametrize(
    ("stage", "payload", "expected"),
    (
        pytest.param(
            2,
            {},
            {"status": "torch_npu_unavailable", "reason": "torch_npu is not installed on remote host"},
            id="stage2-no-npu",
        ),
        pytest.param(
            3,
            {"tier": "intra_node", "node_rank": 0},
            {"status": "torch_npu_unavailable", "reason": "torch_npu is not installed on remote host", "node_rank": 0},
            id="stage3-no-npu",
        ),
        pytest.param(
            3,
            {"tier": "inter_node", "nodes": 1, "node_rank": 0},
            {
                "status": "inter_node_unverified",
                "reason": "inter_node_requires_multinode_launcher",
                "nnodes": 1,
                "node_rank": 0,
                "physical_verification": False,
            },
            id="stage3-inter-node-needs-launcher",
        ),
    ),
)
def test_calibration_worker_guards_execute_without_site_packages(
    tmp_path: Path, stage: int, payload: dict[str, Any], expected: dict[str, Any],
) -> None:
    encoded_payload = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
    proc, data = _run_python_isolated_no_site(
        stage_script(stage),
        None,
        cwd=tmp_path,
        env_overrides={"MINDIE_CAL_PAYLOAD_B64": encoded_payload},
    )
    assert len(proc.stdout.splitlines()) == 1, proc.stdout
    assert {key: data[key] for key in expected} == expected, data
    if stage == 3:
        assert data["hostname"], data
    assert not list(tmp_path.iterdir())


@pytest.mark.tier1
def test_remote_env_payload_executes_under_python_is_with_host_probe_and_rt18_filter(
    tmp_path: Path,
) -> None:
    """check.env_check remote payload runs under `python3 -I -S`, emits HostEnvProbe, and blocks secrets."""
    shm_dir = tmp_path / "shm"
    shm_dir.mkdir()
    (shm_dir / "hccl_old").write_bytes(b"stale")
    old_ts = time.time() - 3600
    os.utime(shm_dir / "hccl_old", (old_ts, old_ts))
    cann_home = tmp_path / "toolkit"
    cann_home.mkdir()
    (cann_home / "version.cfg").write_text("Version=8.2.0\n", encoding="utf-8")

    proc, data = _run_python_isolated_no_site(
        build_remote_env_script(),
        {
            "check_shm": True,
            "shm_dir": str(shm_dir),
            "stale_after_sec": 900,
            "collect_stack": True,
            "check_network_probe": True,
        },
        cwd=tmp_path,
        env_overrides={
            "ASCEND_TOOLKIT_HOME": str(cann_home),
            "ASCEND_LAUNCH_BLOCKING": "1",
            "HCCL_SOCKET_IFNAME": "eth0",
            "MINDIE_OFFLINE": "1",
            "PIP_INDEX_URL": "https://user:pip-secret-must-not-leak@mirror.example.org/simple",
            "VLLM_API_KEY": "sk-must-not-leak-vllm",
            "ASCEND_TOKEN": "tok-must-not-leak-ascend",
            "HCCL_SECRET": "sec-must-not-leak-hccl",
            "HF_TOKEN": "hf-must-not-leak",
            "UNRELATED_ENV_KEY": "unrelated-must-not-leak",
        },
    )

    assert data["deletion_authorized"] is False
    assert data["shm_entries_scanned"] == 1
    assert data["env"].get("ASCEND_LAUNCH_BLOCKING") == "1"
    assert data["env"].get("HCCL_SOCKET_IFNAME") == "eth0"

    # RT-18: Zero secrets or non-allowlisted vars may leave the remote host.
    for forbidden_key in ("VLLM_API_KEY", "ASCEND_TOKEN", "HCCL_SECRET", "HF_TOKEN", "UNRELATED_ENV_KEY"):
        assert forbidden_key not in data["env"], f"Leaked forbidden key: {forbidden_key}"
    for forbidden_val in (
        "sk-must-not-leak-vllm",
        "tok-must-not-leak-ascend",
        "sec-must-not-leak-hccl",
        "hf-must-not-leak",
        "pip-secret-must-not-leak",
    ):
        assert forbidden_val.encode("utf-8") not in proc.stdout
    assert data["stack_inventory"]["pip_index_url"] == "https://mirror.example.org/simple"
    assert data["network_probe"]["offline"] is True

    # 1-RTT HostEnvProbe payload present
    probe = data.get("host_probe")
    assert isinstance(probe, dict), "Remote env script must include 1-RTT host_probe dict"
    for field in ("is_container", "cann_env_sourced", "davinci_devices", "ulimit_nofile_soft"):
        assert field in probe, f"host_probe missing field {field!r}"
    assert data["schema"] == "mindie-remote-env-probe/2"
    assert probe["cann_home"] == str(cann_home)
    assert probe["cann_env_sourced"] is True
    assert probe["cann_version_files"][0] == "Version=8.2.0"
    if sys.platform == "win32":
        assert probe["ulimit_nofile_soft"] is None
    else:
        assert type(probe["ulimit_nofile_soft"]) is int


@pytest.mark.tier1
def test_remote_triage_payload_executes_under_python_is_with_parity_and_bounds(
    tmp_path: Path,
) -> None:
    """debugger.triage remote payload runs under `python3 -I -S` with rank/ts/subunit parity & OSError safety."""
    log_dir = tmp_path / "plogs"
    log_dir.mkdir()
    err_file = log_dir / "plog-rank_0.err"
    atomic_write_text(
        err_file,
        "2026-11-29 10:00:01.000 [ERROR] rank_id=0 RTS 507015 AICORE_ERROR err_type=0x10\n",
    )
    stale_file = log_dir / "plog-old.log"
    atomic_write_text(
        stale_file,
        "2026-11-29 06:00:00.000 [ERROR] rank_id=3 EA0000 NPU out of memory\n",
    )
    now = time.time()
    os.utime(err_file, (now - 5, now - 5))
    os.utime(stale_file, (now - 7200, now - 7200))

    unreadable = log_dir / "no_perm"
    unreadable.mkdir()
    chmod_applied = False
    if os.name == "posix" and getattr(os, "geteuid", lambda: 1)() != 0:
        unreadable.chmod(0o000)
        chmod_applied = True

    try:
        _, data = _run_python_isolated_no_site(
            build_remote_triage_script(),
            {"path": str(log_dir), "latest": 32, "window_sec": 300},
            cwd=tmp_path,
        )
    finally:
        if chmod_applied:
            unreadable.chmod(stat.S_IRWXU)

    assert data["schema"] == "mindie-triage/2"
    assert data["status"] == "diagnosed"
    assert data["files_scanned"] == 1
    assert data["root_cause_category"] == "aicore_exception"
    assert data["root_cause_code"] == "507015"
    assert data["root_cause_rank"] == 0
    assert data["root_cause_timestamp"] == "2026-11-29T10:00:01.000"
    assert data["top_events"][0]["aicore_subunit"] == "MTE1"


@pytest.mark.tier1
def test_remote_checkpoint_payload_executes_under_python_is_with_dtype_parity(
    tmp_path: Path,
) -> None:
    """check.checkpoint remote payload runs under `python3 -I -S` with full dtype alias parity."""
    model_dir = tmp_path / "fp8_model"
    model_dir.mkdir()
    atomic_write_text(
        model_dir / "config.json",
        json.dumps({"head_dim": 72, "torch_dtype": "float8_e4m3fn"}),
    )
    _write_safetensors(
        model_dir / "model.safetensors",
        {"model.layers.0.self_attn.q_proj.weight": ("BF16", [72, 16], b"\x00" * (72 * 16 * 2))},
    )

    _, data = _run_python_isolated_no_site(
        build_remote_checkpoint_script(),
        {"model_dir": str(model_dir), "tp_size": 1, "ep_size": 1, "dtype": "float8_e4m3fn", "per_die_hbm_gb": None},
        cwd=tmp_path,
    )
    assert data["schema"] == "mindie-checkpoint-preflight/1"
    assert data["executed_remotely"] is True
    # 72 * 1B (float8_e4m3fn) = 72 B -> 72 % 32 != 0 (unaligned)
    assert data["head_dim_elem_bytes"] == 1
    assert data["ub_32b_aligned"] is False
    assert data["valid"] is False


@pytest.mark.tier1
def test_remote_slim_moe_payload_executes_under_python_is(tmp_path: Path) -> None:
    """debugger.slim_moe remote payload runs cleanly under `python3 -I -S` with zero site-packages."""
    src_dir = tmp_path / "moe_in"
    out_dir = tmp_path / "moe_out"
    src_dir.mkdir()
    atomic_write_text(
        src_dir / "config.json",
        json.dumps({"num_routed_experts": 2, "num_experts_per_tok": 2}),
    )
    _write_safetensors(
        src_dir / "model.safetensors",
        {
            "model.layers.0.mlp.experts.0.w.weight": ("U8", [4], b"\x01" * 4),
            "model.layers.0.mlp.experts.1.w.weight": ("U8", [4], b"\x02" * 4),
            "model.layers.0.mlp.gate.weight": ("U8", [2, 4], b"\x10" * 4 + b"\x20" * 4),
        },
    )

    _, data = _run_python_isolated_no_site(
        build_remote_slim_moe_script(),
        {"input_dir": str(src_dir), "output_dir": str(out_dir), "target_routed_experts": 1},
        cwd=tmp_path,
    )
    assert data["schema"] == "mindie-slim-moe/1"
    assert data["executed_remotely"] is True
    assert data["target_routed_experts"] == 1
    assert (out_dir / "model.safetensors").is_file()
