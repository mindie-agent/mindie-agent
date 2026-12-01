# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""RC3 contract & TRUE-RED guards for `mindie_agent.check` (RT-18, MA-P1-03, PERF-009, cli_kit)."""

from __future__ import annotations

import dataclasses
import json
import os
import stat
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.check import api as check_api
from mindie_agent.check.cli import cmd_checkpoint, cmd_env
from mindie_agent.check.cli import main as check_cli_main
from mindie_agent.check.env_check import build_remote_env_script, check_env
from mindie_agent.check.hccl_shm import inspect_stale_hccl_shm
from mindie_agent.core.ascend_env import filter_allowed_env
from mindie_agent.core.outcome import EffectState, MindieCoreError

REPO_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_ENVELOPE_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "outcome",
        "op_id",
        "submission",
        "is_error",
        "exit_code",
        "payload",
        "spill",
        "error_code",
        "message",
        "remediation",
        "input_repair",
        "reportable",
        "receipt_unconfirmed",
        "receipt_warning",
    }
)


def _write_minimal_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> Path:
    header: dict[str, Any] = {}
    payload = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(payload)
        payload.extend(raw)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(payload)]}
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hbytes)) + hbytes + bytes(payload))
    return path


def _run_script_isolated_stdlib(
    script: str,
    payload: dict[str, Any],
    *,
    env: dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess[str], dict[str, Any]]:
    run_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    if env:
        run_env.update(env)
    proc = subprocess.run(
        [sys.executable, "-I", "-S", "-c", script],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env=run_env,
        timeout=20.0,
        check=False,
    )
    assert proc.returncode == 0, f"python3 -I -S failed (rc={proc.returncode}): {proc.stderr}"
    parsed = json.loads(proc.stdout.strip().splitlines()[-1])
    if isinstance(parsed, dict) and parsed.get("_payload_schema") == "mindie-remote-payload/1":
        assert parsed.get("_payload_ok") is True, f"Remote payload error: {parsed}"
        data = parsed["data"]
        assert isinstance(data, dict)
        return proc, data
    assert isinstance(parsed, dict)
    return proc, parsed


def _isolate_mindie_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MINDIE_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("MINDIE_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("MINDIE_DIAGNOSTICS_ROOT", str(tmp_path / "diag"))


@pytest.mark.tier1
def test_env_check_1rtt_host_env_probe_and_preflight_rules(tmp_path: Path) -> None:
    """1-RTT HostEnvProbe populates container/CANN/shm/ulimit/davinci readiness in a single runner call."""
    assert hasattr(check_api, "HostEnvProbe"), "check.api must define frozen HostEnvProbe DTO"
    probe_cls = check_api.HostEnvProbe
    assert dataclasses.is_dataclass(probe_cls)
    assert probe_cls.__dataclass_params__.frozen is True  # type: ignore[attr-defined]
    assert "__slots__" in probe_cls.__dict__

    shm_dir = tmp_path / "shm"
    shm_dir.mkdir()
    calls: list[tuple[str, dict[str, Any]]] = []

    def _remote_1rtt(target: str, script: str, payload: dict[str, Any]) -> dict[str, Any]:
        calls.append((target, dict(payload)))
        _, data = _run_script_isolated_stdlib(
            script,
            payload,
            env={"ASCEND_LAUNCH_BLOCKING": "0", "HCCL_SOCKET_IFNAME": "eth0"},
        )
        return data

    report = check_env(
        target="npu-a3",
        shm_dir=shm_dir,
        remote_runner=_remote_1rtt,
    )
    assert len(calls) == 1, f"Expected strictly 1-RTT remote call, got {len(calls)}"
    assert report.executed_remotely is True
    assert hasattr(report, "host_probe"), "EnvCheckReport must expose host_probe"
    assert isinstance(report.host_probe, probe_cls)
    assert isinstance(report.host_probe.is_container, bool)
    assert isinstance(report.host_probe.davinci_devices, tuple)

    # Synthetic HostEnvProbe conflict rules: tiny container /dev/shm (<1024 MiB), unsourced CANN,
    # missing /dev/davinci* in container, and out-of-range ASCEND_RT_VISIBLE_DEVICES.
    def _synthetic_host_probe_runner(
        target: str, script: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        return {
            "schema": "mindie-remote-env-probe/1",
            "env": {"ASCEND_RT_VISIBLE_DEVICES": "0,9"},
            "shm_enumeration_status": "ok",
            "env_truncated": False,
            "stale_hccl_shm": [],
            "shm_entries_scanned": 0,
            "shm_truncated": False,
            "deletion_authorized": False,
            "host_probe": {
                "is_container": True,
                "container_status": "ok",
                "cann_home": "/usr/local/Ascend/ascend-toolkit/latest",
                "cann_version": "8.0.RC3",
                "cann_env_sourced": False,
                "driver_version": "24.1.0",
                "davinci_devices": [],
                "davinci_status": "ok",
                "shm_capacity_status": "ok",
                "visible_devices_env": "0,9",
                "shm_total_mb": 64,
                "shm_free_mb": 60,
                "ulimit_nofile_soft": 1024,
                "ulimit_memlock_kb": 64,
            },
        }

    bad_rep = check_env(
        target="npu-a3",
        multi_node=True,
        remote_runner=_synthetic_host_probe_runner,
    )
    all_codes = {i.code for i in (*bad_rep.conflicts, *bad_rep.warnings)}
    assert "cann_env_not_sourced" in all_codes
    assert "shm_size_too_small" in all_codes
    assert "ulimit_too_low" in all_codes
    assert "davinci_devices_missing" in all_codes
    assert "visible_devices_out_of_range" in all_codes
    assert bad_rep.valid is False


@pytest.mark.tier1
def test_env_check_rt18_prefix_allowlist_and_secret_denylist(tmp_path: Path) -> None:
    """RT-18: Remote env collection applies prefix allowlist AND secret-key denylist overriding allowed prefixes."""
    shm_dir = tmp_path / "shm"
    shm_dir.mkdir()

    allowed_env = {
        "ASCEND_LAUNCH_BLOCKING": "1",
        "HCCL_SOCKET_IFNAME": "eth0",
        "VLLM_ENFORCE_EAGER": "0",
        "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
    }
    # Every key below starts with an ALLOWED prefix but MUST be blocked by RT-18 secret denylist!
    secret_allowed_prefix_env = {
        "VLLM_API_KEY": "sk-test-vllm-001",
        "ASCEND_API_TOKEN": "tok-test-ascend-002",
        "HCCL_SHARED_SECRET": "sec-test-hccl-003",
        "NPU_ADMIN_PASSWORD": "pw-test-npu-004",
        "ATB_SERVICE_PASSWD": "pwd-test-atb-005",
        "VLLM_CREDENTIAL_JSON": "cred-vllm-secret-006",
        "ASCEND_AUTH_HEADER": "Bearer-ascend-secret-007",
        "VLLM_SESSION_COOKIE": "cookie-vllm-secret-008",
        "NPU_PRIVATE_PEM": "priv-npu-secret-009",
    }
    non_allowlisted_env = {
        "HF_TOKEN": "hf_non_allowlisted_secret",
        "OPENAI_API_KEY": "sk-test-openai-non-allowlisted",
        "AWS_SECRET_ACCESS_KEY": "aws-non-allowlisted-secret",
        "UNRELATED_USER_SETTING": "should_never_transmit",
    }

    injected = {**allowed_env, **secret_allowed_prefix_env, **non_allowlisted_env}
    proc, data = _run_script_isolated_stdlib(
        build_remote_env_script(),
        {"check_shm": True, "shm_dir": str(shm_dir), "stale_after_sec": 900},
        env=injected,
    )

    raw_stdout = proc.stdout
    collected_env = data.get("env", {})
    assert isinstance(collected_env, dict)

    # All legitimate Ascend/vLLM vars are preserved.
    for key, val in allowed_env.items():
        assert collected_env.get(key) == val, f"Expected allowed env {key} to be collected"

    # Zero secret keys or values matching allowed prefixes may ever appear in raw stdout or env dict.
    for key, val in secret_allowed_prefix_env.items():
        assert key not in collected_env, f"RT-18 secret leak: {key} bypassed denylist"
        assert val not in raw_stdout, f"RT-18 secret value leaked in stdout for {key}"

    # Zero non-allowlisted variables may leave the remote host.
    for key, val in non_allowlisted_env.items():
        assert key not in collected_env, f"Non-allowlisted var {key} bypassed prefix allowlist"
        assert val not in raw_stdout, f"Non-allowlisted value leaked in stdout for {key}"


@pytest.mark.tier0
def test_hccl_shm_ma_p1_03_loud_fail_on_scan_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MA-P1-03: inspect_stale_hccl_shm & check env MUST Loud Fail on scan errors, never return empty healthy."""
    _isolate_mindie_env(monkeypatch, tmp_path)

    missing_dir = tmp_path / "missing_shm"
    with pytest.raises((MindieCoreError, OSError)) as exc_missing:
        inspect_stale_hccl_shm(missing_dir)
    if isinstance(exc_missing.value, MindieCoreError):
        assert exc_missing.value.effect_state in (EffectState.NOT_APPLIED, EffectState.FAILED)
        assert exc_missing.value.retryable is False
        assert exc_missing.value.native_escape_hint

    not_a_dir = tmp_path / "regular_file"
    not_a_dir.write_bytes(b"not a directory")
    with pytest.raises((MindieCoreError, OSError)):
        inspect_stale_hccl_shm(not_a_dir)

    if os.name == "posix" and getattr(os, "geteuid", lambda: 1)() != 0:
        unreadable = tmp_path / "unreadable_shm"
        unreadable.mkdir()
        unreadable.chmod(0o000)
        try:
            with pytest.raises((MindieCoreError, OSError)):
                inspect_stale_hccl_shm(unreadable)
        finally:
            unreadable.chmod(stat.S_IRWXU)

    # CLI must Loud Fail with mindie.result/1 error envelope on stdout and empty stderr.
    rc = cmd_env(["--check-shm", "--shm-dir", str(not_a_dir), "--json"])
    captured = capsys.readouterr()
    assert rc in (1, 10), f"Expected Loud Fail exit code (1 or 10), got {rc}"
    assert captured.err == "", f"Expected zero raw stderr under --json, got: {captured.err!r}"
    env_doc = json.loads(captured.out)
    assert env_doc["schema"] == "mindie.result/1"
    assert env_doc["outcome"] == "failed"
    assert env_doc["is_error"] is True
    assert env_doc["original_error"]


@pytest.mark.tier0
def test_check_cli_migrated_to_cli_kit_envelope_schema_input_file_and_exit_codes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """check/cli.py uses core/cli_kit.py: mindie.result/1, 0 stderr on --json, --schema, --input-file, exit codes."""
    _isolate_mindie_env(monkeypatch, tmp_path)
    for key in filter_allowed_env(os.environ):
        if key.startswith(("ASCEND_", "HCCL_", "VLLM_", "PYTORCH_NPU_", "TORCH_NPU_", "COMPILE_CUSTOM_")):
            monkeypatch.delenv(key)

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"head_dim": 64, "torch_dtype": "bfloat16"}), encoding="utf-8"
    )
    _write_minimal_safetensors(
        model_dir / "model.safetensors",
        {"model.layers.0.self_attn.q_proj.weight": ("BF16", [64, 64], b"\x00" * (64 * 64 * 2))},
    )

    # 1. Success envelope wraps domain payload inside mindie.result/1 with all 15+ required keys.
    rc_ckpt = cmd_checkpoint([str(model_dir), "--tp", "2", "--json"])
    cap_ckpt = capsys.readouterr()
    assert rc_ckpt == 0
    assert cap_ckpt.err == ""
    ckpt_env = json.loads(cap_ckpt.out)
    assert REQUIRED_ENVELOPE_KEYS.issubset(ckpt_env)
    assert ckpt_env["schema"] == "mindie.result/1"
    assert ckpt_env["outcome"] == "succeeded"
    assert ckpt_env["is_error"] is False
    assert ckpt_env["payload"]["schema"] == "mindie-checkpoint-preflight/1"
    assert ckpt_env["payload"]["valid"] is True

    # 2. Leading --json before subcommand works cleanly.
    monkeypatch.setenv("ASCEND_LAUNCH_BLOCKING", "0")
    rc_lead = check_cli_main(["--json", "env"])
    cap_lead = capsys.readouterr()
    assert rc_lead == 0
    assert cap_lead.err == ""
    lead_env = json.loads(cap_lead.out)
    assert lead_env["schema"] == "mindie.result/1"
    assert lead_env["payload"]["schema"] == "mindie-env-preflight/1"

    # 3. Domain conflict maps to unified EXIT_DOMAIN_GATE_3 (3), NOT legacy exit 1.
    monkeypatch.setenv("ASCEND_LAUNCH_BLOCKING", "1")
    rc_conflict = cmd_env(["--json"])
    cap_conflict = capsys.readouterr()
    assert rc_conflict == 3, f"Expected unified exit 3 (DOMAIN_GATE_3) on env conflict, got {rc_conflict}"
    assert cap_conflict.err == ""
    conf_env = json.loads(cap_conflict.out)
    assert conf_env["schema"] == "mindie.result/1"
    assert conf_env["exit_code"] == 3
    assert conf_env["payload"]["valid"] is False

    # 4. Parse error & unknown subcommand under --json emit mindie.result/1 with ZERO raw stderr.
    rc_bad_flag = cmd_env(["--totally-bogus-flag", "--json"])
    cap_bad_flag = capsys.readouterr()
    assert rc_bad_flag == 2
    assert cap_bad_flag.err == "", f"Unexpected raw stderr under --json: {cap_bad_flag.err!r}"
    bad_env = json.loads(cap_bad_flag.out)
    assert bad_env["schema"] == "mindie.result/1"
    assert bad_env["error_code"] == "INVALID_ARGUMENTS"
    assert bad_env["exit_code"] == 2
    assert bad_env["input_repair"]

    rc_unk = check_cli_main(["--json", "nonexistent-subcmd"])
    cap_unk = capsys.readouterr()
    assert rc_unk == 2
    assert cap_unk.err == ""
    unk_env = json.loads(cap_unk.out)
    assert unk_env["schema"] == "mindie.result/1"
    assert unk_env["exit_code"] == 2

    # 5. --schema emits zero-I/O mindie-cli-schema/1 manifest across subcommands.
    for argv in (["--schema"], ["env", "--schema"], ["checkpoint", "--schema"], ["preflight", "--schema"]):
        rc_sch = check_cli_main(argv)
        cap_sch = capsys.readouterr()
        assert rc_sch == 0, f"--schema failed for {argv}: {cap_sch.err}"
        assert cap_sch.err == ""
        sch = json.loads(cap_sch.out)
        assert sch["schema"] == "mindie-cli-schema/1"
        assert sch["exit_codes"] == [0, 1, 2, 3, 4, 10, 11, 130]

    # 6. --input-file (with UTF-8 BOM) applies JSON defaults, CLI flags override, unknown key rejects.
    inp_ok = tmp_path / "env_in.json"
    inp_ok.write_bytes(b"\xef\xbb\xbf" + json.dumps({"enforce_eager": True}).encode("utf-8"))
    rc_inp = cmd_env(["--input-file", str(inp_ok), "--json"])
    cap_inp = capsys.readouterr()
    assert rc_inp == 0, f"enforce_eager=True via --input-file should clear blocking conflict: {cap_inp.out}"
    assert cap_inp.err == ""
    assert json.loads(cap_inp.out)["payload"]["valid"] is True

    inp_bad = tmp_path / "env_bad.json"
    inp_bad.write_text(json.dumps({"not_a_real_field": 1}), encoding="utf-8")
    rc_inp_bad = cmd_env(["--input-file", str(inp_bad), "--json"])
    cap_inp_bad = capsys.readouterr()
    assert rc_inp_bad == 2
    assert cap_inp_bad.err == ""
    assert json.loads(cap_inp_bad.out)["error_code"] == "UNKNOWN_INPUT_FIELD"


@pytest.mark.tier0
def test_check_package_pep562_lazy_imports() -> None:
    """PERF-009: Bare `import mindie_agent.check` keeps heavy submodules unimported via PEP 562."""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    probe = (
        "import sys\n"
        "import mindie_agent.check as chk\n"
        "assert hasattr(chk, '__getattr__'), 'check/__init__.py must implement PEP 562 __getattr__'\n"
        "forbidden = (\n"
        "    'mindie_agent.check.checkpoint',\n"
        "    'mindie_agent.check.env_check',\n"
        "    'mindie_agent.check.hccl_shm',\n"
        "    'mindie_agent.check.cli',\n"
        "    'mindie_agent.check.api',\n"
        "    'mindie_agent.core.cli_kit',\n"
        "    'torch',\n"
        "    'torch_npu',\n"
        ")\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "assert not loaded, f'Eagerly imported check submodules on bare import: {loaded}'\n"
        "fn = chk.check_env\n"
        "assert callable(fn)\n"
        "assert 'mindie_agent.check.env_check' in sys.modules\n"
        "assert 'mindie_agent.check.checkpoint' not in sys.modules\n"
        "try:\n"
        "    getattr(chk, '__definitely_missing_attr__')\n"
        "except AttributeError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('Expected AttributeError for unknown attribute')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        timeout=20.0,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
