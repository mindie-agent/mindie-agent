# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Real-hardware live E2E verification for all critical MindIE-Agent CLI nodes.

Exercises the full control-plane, container lifecycle, remote isolation, MCP stdio
gateway, HostQueue NPU/compile leases, preflight checks, causal simulation, profiler,
debugger, guide, experiment journal, and workflow dry-run surfaces against a live
Ascend host (e.g., 8x Ascend950DT) with zero mocks and guaranteed zero-leak teardown.

Environment contract:
  - MINDIE_LIVE_NPU=1           Master opt-in gate (otherwise cleanly skipped in <0.1s).
  - MINDIE_LIVE_NPU_HOST        Registered host alias in machines.json (e.g. a5-dev).
  - MINDIE_LIVE_MACHINES_JSON   Optional source machines.json path (copied to tmp dir).
  - MINDIE_LIVE_SSH_CONFIG      Optional SSH config override.
  - MINDIE_LIVE_IMAGE           Optional Docker image override (default: local-latest).
  - MINDIE_LIVE_MODEL_DIRS      Optional comma-separated remote checkpoint directories.
  - MINDIE_LIVE_SIM_SKU         Optional Ascend SKU for sim checks (default: Ascend950DT_9582).
  - MINDIE_LIVE_SIM_MODEL       Optional catalog model for sim checks (default: qwen4-35b-a3b).
  - MINDIE_LIVE_SIM_STACK_PIN   Optional --stack-pin override for sim checks.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import select
import shlex
import shutil
import sys
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import OwnedProcess, ProcessSpec, SpawnSpec, run_owned, spawn_owned

# Capture host paths at import time before conftest.py's function-scoped
# isolate_host_environment fixture overwrites HOME/MINDIE_CONFIG_HOME/SSH vars.
_ORIG_HOME: Path = Path.home()
_ORIG_CONFIG_HOME: str = os.environ.get("MINDIE_CONFIG_HOME", "").strip()
_ORIG_SSH_CONFIG: str = (
    os.environ.get("MINDIE_SSH_CONFIG", "").strip()
    or os.environ.get("SSH_CONFIG_FILE", "").strip()
)
_ORIG_REMOTE_DEV_AUTH_DIR: str = os.environ.get("REMOTE_DEV_AUTH_DIR", "").strip()

pytestmark: list[pytest.MarkDecorator] = [pytest.mark.live_npu]
if importlib.util.find_spec("xdist") is not None:
    pytestmark.append(pytest.mark.xdist_group("live_cli_npu"))

_DEFAULT_SIM_SKU = "Ascend950DT_9582"
_DEFAULT_SIM_MODEL = "qwen4-35b-a3b"
_MAX_COMPACT_LEASE_STATUS_BYTES = 2048
_DEFAULT_ENV_UNSET: tuple[str, ...] = ("MINDIE_TASK_TARGET", "MINDIE_COORD_HOST_STATE_DIR")


@dataclass(slots=True)
class _LiveCliEnv:
    host: str
    container_name: str
    remote_hq_dir: str
    remote_tmp_dir: str
    cfg_dir: Path
    machines_path: Path
    data_dir: Path
    base_env: dict[str, str]
    initial_bound_container: dict[str, Any] | None
    image_arg: str
    model_dirs: tuple[str, ...]
    sim_sku: str
    sim_model: str
    sim_stack_pin: str
    create_receipt: dict[str, Any] = field(default_factory=dict)
    removed: bool = False


def _is_live_npu_enabled() -> bool:
    return os.environ.get("MINDIE_LIVE_NPU", "").strip() == "1"


def _run_mindie_cli(
    args: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    timeout_s: float = 60.0,
) -> tuple[int, str, str]:
    merged_env = dict(env or {})
    env_unset = tuple(k for k in _DEFAULT_ENV_UNSET if k not in merged_env)
    outcome = run_owned(
        ProcessSpec(
            argv=(sys.executable, "-B", "-m", "mindie_agent", *args),
            deadline=Deadline.from_timeout(timeout_s),
            env_overrides=tuple(sorted(merged_env.items())),
            env_unset=env_unset,
        )
    )
    rc = -1 if outcome.exit_code is None else int(outcome.exit_code)
    stdout = outcome.stdout.decode("utf-8", errors="replace")
    stderr = outcome.stderr.decode("utf-8", errors="replace")
    return rc, stdout, stderr


def _parse_json_object(raw: str, *, context: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise AssertionError(f"{context}: invalid JSON output ({exc}): {raw[:500]!r}") from exc
    assert isinstance(parsed, dict), f"{context}: expected JSON object, got {type(parsed).__name__}"
    return parsed


def _read_machines_doc(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8-sig")
    return _parse_json_object(raw, context=f"machines.json ({path})")


def _resolve_source_machines_json() -> Path:
    override = os.environ.get("MINDIE_LIVE_MACHINES_JSON", "").strip()
    if override:
        src = Path(override).expanduser()
        assert src.is_file(), f"MINDIE_LIVE_MACHINES_JSON does not exist: {src}"
        return src
    if _ORIG_CONFIG_HOME:
        cand = Path(_ORIG_CONFIG_HOME).expanduser() / "machines.json"
        if cand.is_file():
            return cand
    default_path = _ORIG_HOME / ".mindie" / "machines.json"
    if not default_path.is_file():
        pytest.skip(
            f"No machines.json found at {default_path}; set MINDIE_LIVE_MACHINES_JSON."
        )
    return default_path


def _normalize_tilde_identity_files(machines_path: Path) -> None:
    """Expand leading `~/` identity_file entries against _ORIG_HOME in the isolated copy."""
    doc = _read_machines_doc(machines_path)
    machines = doc.get("machines")
    if not isinstance(machines, dict):
        return
    changed = False
    for entry in machines.values():
        if not isinstance(entry, dict):
            continue
        ident = entry.get("identity_file")
        if isinstance(ident, str) and ident.startswith("~/"):
            entry["identity_file"] = str(_ORIG_HOME / ident[2:])
            changed = True
    if changed:
        machines_path.write_text(
            json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )


def _resolve_ssh_config_path() -> Path | None:
    candidates = (
        os.environ.get("MINDIE_LIVE_SSH_CONFIG", "").strip(),
        _ORIG_SSH_CONFIG,
        str(_ORIG_HOME / ".ssh" / "config"),
    )
    for raw in candidates:
        if not raw:
            continue
        path = Path(raw).expanduser()
        if path.is_file():
            return path
    return None


def _read_ndjson_message(fd: int, buf: bytearray, *, deadline: Deadline) -> dict[str, Any]:
    while True:
        nl = buf.find(b"\n")
        if nl >= 0:
            raw_line = bytes(buf[:nl]).strip()
            del buf[: nl + 1]
            if not raw_line:
                continue
            return _parse_json_object(raw_line.decode("utf-8-sig"), context="mcp stdio")
        rem = deadline.remaining_s()
        if rem <= 0.0:
            raise TimeoutError("Timed out waiting for MCP stdio JSON-RPC message")
        try:
            ready, _, _ = select.select([fd], [], [], min(rem, 0.25))
        except TimeoutError:
            raise
        except OSError as exc:
            raise AssertionError(f"MCP stdio select() failed: {exc}") from exc
        if not ready:
            continue
        try:
            chunk = os.read(fd, 65536)
        except TimeoutError:
            raise
        except OSError as exc:
            raise AssertionError(f"MCP stdio read() failed: {exc}") from exc
        if not chunk:
            raise EOFError("MCP stdio server closed stdout before sending a response")
        buf.extend(chunk)


def _mcp_send_ndjson(proc: OwnedProcess, message: Mapping[str, Any]) -> None:
    assert proc.stdin is not None
    wire = json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
    proc.stdin.write(wire)
    proc.stdin.flush()


def _mcp_request(
    proc: OwnedProcess,
    stdout_fd: int,
    buf: bytearray,
    message: Mapping[str, Any],
    *,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    req_id = message["id"]
    _mcp_send_ndjson(proc, message)
    deadline = Deadline.from_timeout(timeout_s)
    while True:
        resp = _read_ndjson_message(stdout_fd, buf, deadline=deadline)
        if resp.get("id") == req_id:
            return resp


def _build_stage_modelslim_w4a8_cmd(remote_ckpt_dir: str) -> str:
    """Build a pure-stdlib remote Python command staging a tiny ModelSlim W4A8 checkpoint."""
    script = f"""
import json, pathlib, struct
d = pathlib.Path({remote_ckpt_dir!r})
d.mkdir(parents=True, exist_ok=True)
(d / "config.json").write_text(
    json.dumps({{"head_dim": 128, "torch_dtype": "bfloat16"}}), encoding="utf-8"
)
prefix = "model.layers.0.mlp.experts.0.down_proj"
(d / "quant_model_description.json").write_text(
    json.dumps({{
        "model_quant_type": "W4A8_DYNAMIC",
        f"{{prefix}}.weight": "W4A8_DYNAMIC",
        f"{{prefix}}.weight_scale": "W4A8_DYNAMIC",
        f"{{prefix}}.weight_offset": "W4A8_DYNAMIC",
        f"{{prefix}}.scale_bias": "W4A8_DYNAMIC",
    }}),
    encoding="utf-8",
)
# Put 2D F32 scale_bias before I8 weight to verify quant-param exclusion in remote scan.
specs = [
    (f"{{prefix}}.scale_bias", "F32", [16, 4], 16 * 4 * 4),
    (f"{{prefix}}.weight_scale", "F32", [16, 1], 16 * 4),
    (f"{{prefix}}.weight_offset", "F32", [16, 1], 16 * 4),
    (f"{{prefix}}.weight", "I8", [8, 16], 8 * 16),
]
hdr = {{}}
offset = 0
for name, dtype, shape, nbytes in specs:
    hdr[name] = {{"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}}
    offset += nbytes
hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
(d / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"\\x00" * offset)
print("STAGED_CKPT_OK")
""".strip()
    return f"python3 -c {shlex.quote(script)}"


@pytest.fixture(scope="module")
def live_env(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_LiveCliEnv]:
    """Provision one isolated ephemeral container on the live Ascend host with guaranteed cleanup."""
    if not _is_live_npu_enabled():
        pytest.skip("Set MINDIE_LIVE_NPU=1 to run live critical CLI NPU E2E verification.")
    host = os.environ.get("MINDIE_LIVE_NPU_HOST", "").strip()
    if not host:
        pytest.skip("Set MINDIE_LIVE_NPU_HOST=<alias> to run live critical CLI NPU E2E verification.")

    machines_src = _resolve_source_machines_json()
    cfg_dir = tmp_path_factory.mktemp("live_cli_cfg")
    data_dir = tmp_path_factory.mktemp("live_cli_data")
    machines_dst = cfg_dir / "machines.json"
    shutil.copy2(machines_src, machines_dst)
    _normalize_tilde_identity_files(machines_dst)

    machines_doc = _read_machines_doc(machines_dst)
    machines_map = machines_doc.get("machines")
    assert isinstance(machines_map, dict) and host in machines_map, (
        f"Host alias {host!r} not found in {machines_src}"
    )
    initial_bound = copy.deepcopy(machines_map[host].get("container"))

    base_env: dict[str, str] = {
        "MINDIE_CONFIG_HOME": str(cfg_dir),
        "MINDIE_DATA_HOME": str(data_dir),
        "MINDIE_DISABLE_UPDATE_CHECK": "1",
    }
    auth_dir_cand = machines_src.parent / "ssh"
    if auth_dir_cand.is_dir():
        base_env["REMOTE_DEV_AUTH_DIR"] = str(auth_dir_cand)
    elif _ORIG_REMOTE_DEV_AUTH_DIR and Path(_ORIG_REMOTE_DEV_AUTH_DIR).expanduser().is_dir():
        base_env["REMOTE_DEV_AUTH_DIR"] = str(Path(_ORIG_REMOTE_DEV_AUTH_DIR).expanduser())

    ssh_cfg = _resolve_ssh_config_path()
    if ssh_cfg is not None:
        base_env["MINDIE_SSH_CONFIG"] = str(ssh_cfg)
        base_env["SSH_CONFIG_FILE"] = str(ssh_cfg)

    uid = uuid.uuid4().hex[:10]
    container_name = f"mindie-live-cli-{uid}"
    remote_hq_dir = f"/tmp/mindie_live_cli_hq_{uid}"
    remote_tmp_dir = f"/tmp/mindie_live_cli_tmp_{uid}"
    image_arg = os.environ.get("MINDIE_LIVE_IMAGE", "").strip() or "local-latest"
    raw_model_dirs = os.environ.get("MINDIE_LIVE_MODEL_DIRS", "").strip()
    model_dirs = tuple(item.strip() for item in raw_model_dirs.split(",") if item.strip())
    sim_sku = os.environ.get("MINDIE_LIVE_SIM_SKU", "").strip() or _DEFAULT_SIM_SKU
    sim_model = os.environ.get("MINDIE_LIVE_SIM_MODEL", "").strip() or _DEFAULT_SIM_MODEL
    sim_stack_pin = os.environ.get("MINDIE_LIVE_SIM_STACK_PIN", "").strip()

    env = _LiveCliEnv(
        host=host,
        container_name=container_name,
        remote_hq_dir=remote_hq_dir,
        remote_tmp_dir=remote_tmp_dir,
        cfg_dir=cfg_dir,
        machines_path=machines_dst,
        data_dir=data_dir,
        base_env=base_env,
        initial_bound_container=initial_bound,
        image_arg=image_arg,
        model_dirs=model_dirs,
        sim_sku=sim_sku,
        sim_model=sim_model,
        sim_stack_pin=sim_stack_pin,
    )

    try:
        rc, out, err = _run_mindie_cli(
            [
                "container", "create", host,
                "--image", image_arg,
                "--framework", "vllm-ascend",
                "--name", container_name,
                "--no-bind",
                "--mount", "/tmp:/tmp/mindie-live-mnt:ro",
                "--device-test",
                "--json",
            ],
            env=base_env,
            timeout_s=120.0,
        )
        assert rc == 0, f"container create failed (rc={rc}): stdout={out[:500]} stderr={err[:500]}"
        env.create_receipt = _parse_json_object(out, context="container create")
        yield env
    finally:
        if not env.removed:
            _run_mindie_cli(
                ["container", "remove", host, "--name", container_name, "--json"],
                env=base_env,
                timeout_s=30.0,
            )
            _run_mindie_cli(
                [
                    "remote", "bash",
                    "--target", f"{host}-host",
                    "--command", f"docker rm -f {shlex.quote(container_name)} 2>/dev/null || true",
                    "--json",
                ],
                env=base_env,
                timeout_s=20.0,
            )
        _run_mindie_cli(
            [
                "remote", "bash",
                "--target", f"{host}-host",
                "--command", f"rm -rf {shlex.quote(remote_hq_dir)} {shlex.quote(remote_tmp_dir)}",
                "--json",
            ],
            env=base_env,
            timeout_s=20.0,
        )


@pytest.mark.case_timeout(45)
def test_01_host_probe_and_container_lifecycle(live_env: _LiveCliEnv, tmp_path: Path) -> None:
    """Verify host registry, live fleet probe, --no-bind container create, shorthand inspect, and local unbind."""
    rc_list, out_list, err_list = _run_mindie_cli(["host", "list", "--json"], env=live_env.base_env, timeout_s=15.0)
    assert rc_list == 0, f"host list failed: stdout={out_list[:500]} stderr={err_list[:500]}"
    list_doc = _parse_json_object(out_list, context="host list")
    assert list_doc["ok"] is True
    assert any(item.get("alias") == live_env.host for item in list_doc["machines"])

    rc_show, out_show, err_show = _run_mindie_cli(
        ["host", "show", live_env.host, "--json"], env=live_env.base_env, timeout_s=15.0
    )
    assert rc_show == 0, f"host show failed: stdout={out_show[:500]} stderr={err_show[:500]}"
    show_doc = _parse_json_object(out_show, context="host show")
    assert show_doc["ok"] is True
    assert show_doc["alias"] == live_env.host
    assert show_doc["machine"]["ssh_host"]

    rc_probe, out_probe, err_probe = _run_mindie_cli(
        ["probe", live_env.host, "--refresh", "--json"], env=live_env.base_env, timeout_s=30.0
    )
    assert rc_probe == 0, f"probe failed: stdout={out_probe[:500]} stderr={err_probe[:500]}"
    probe_doc = _parse_json_object(out_probe, context="probe")
    assert probe_doc["ok"] is True
    probed_hosts = probe_doc["snapshot"]["hosts"]
    host_row = next(row for row in probed_hosts if row.get("alias") == live_env.host)
    assert host_row["reachable"] is True
    assert len(host_row["devices"]) >= 1

    rc_clist, out_clist, err_clist = _run_mindie_cli(
        ["container", "list", live_env.host, "--json"], env=live_env.base_env, timeout_s=20.0
    )
    assert rc_clist == 0, f"container list failed: stdout={out_clist[:500]} stderr={err_clist[:500]}"
    clist_doc = _parse_json_object(out_clist, context="container list")
    assert clist_doc["ok"] is True
    assert any(c.get("name") == live_env.container_name for c in clist_doc["containers"])

    assert live_env.create_receipt["ok"] is True
    create_rcpt = live_env.create_receipt["receipt"]
    assert create_rcpt["container_name"] == live_env.container_name
    assert create_rcpt["bound"] is False
    after_create_doc = _read_machines_doc(live_env.machines_path)
    assert after_create_doc["machines"][live_env.host].get("container") == live_env.initial_bound_container

    ctr_target = f"{live_env.host}/{live_env.container_name}"
    rc_insp, out_insp, err_insp = _run_mindie_cli(
        ["container", "inspect", ctr_target, "--json"], env=live_env.base_env, timeout_s=20.0
    )
    assert rc_insp == 0, f"container inspect failed: stdout={out_insp[:500]} stderr={err_insp[:500]}"
    insp_doc = _parse_json_object(out_insp, context="container inspect")
    assert insp_doc["ok"] is True
    assert insp_doc["container"]["exists"] is True
    assert insp_doc["container"]["container_name"] == live_env.container_name
    assert insp_doc["container"]["running"] is True
    assert insp_doc["container"]["privileged"] is True

    # Test local-only container unbind on an isolated per-test copy of machines.json.
    unbind_cfg = tmp_path / "unbind_cfg"
    unbind_cfg.mkdir(parents=True, exist_ok=True)
    unbind_machines = unbind_cfg / "machines.json"
    unbind_doc = _read_machines_doc(live_env.machines_path)
    if unbind_doc["machines"][live_env.host].get("container") is None:
        unbind_doc["machines"][live_env.host]["container"] = {
            "mode": "docker_exec",
            "name": live_env.container_name,
            "image": str(create_rcpt.get("image") or live_env.image_arg),
            "privileged": True,
        }
    expected_remote_ctr = str(unbind_doc["machines"][live_env.host]["container"]["name"])
    unbind_machines.write_text(
        json.dumps(unbind_doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    unbind_env = {**live_env.base_env, "MINDIE_CONFIG_HOME": str(unbind_cfg)}
    rc_ub, out_ub, err_ub = _run_mindie_cli(
        ["container", "unbind", live_env.host, "--json"], env=unbind_env, timeout_s=10.0
    )
    assert rc_ub == 0, f"container unbind failed: stdout={out_ub[:500]} stderr={err_ub[:500]}"
    ub_doc = _parse_json_object(out_ub, context="container unbind")
    assert ub_doc["ok"] is True
    assert ub_doc["receipt"]["removed"] is False
    assert ub_doc["receipt"]["binding_cleared"] is True
    assert _read_machines_doc(unbind_machines)["machines"][live_env.host].get("container") is None

    # Confirm the previously bound remote container (when running) was not stopped or removed.
    if any(c.get("name") == expected_remote_ctr for c in clist_doc["containers"]):
        rc_still, out_still, err_still = _run_mindie_cli(
            ["container", "inspect", f"{live_env.host}/{expected_remote_ctr}", "--json"],
            env=live_env.base_env,
            timeout_s=20.0,
        )
        assert rc_still == 0, f"bound container check failed: stdout={out_still[:500]} stderr={err_still[:500]}"
        still_doc = _parse_json_object(out_still, context="container inspect after unbind")
        assert still_doc["ok"] is True
        assert still_doc["container"]["exists"] is True
        assert still_doc["container"]["running"] is True


@pytest.mark.case_timeout(45)
def test_02_remote_isolation_and_mcp_stdio(live_env: _LiveCliEnv) -> None:
    """Verify bare-host vs container remote ops and live NDJSON MCP stdio gateway calls."""
    host_target = f"{live_env.host}-host"
    ctr_target = f"{live_env.host}/{live_env.container_name}"

    rc_bare, out_bare, err_bare = _run_mindie_cli(
        [
            "remote", "bash",
            "--target", host_target,
            "--command", "test ! -f /.dockerenv && echo BARE_OK",
            "--json",
        ],
        env=live_env.base_env,
        timeout_s=25.0,
    )
    assert rc_bare == 0, f"remote bash bare host failed: stdout={out_bare[:500]} stderr={err_bare[:500]}"
    bare_doc = _parse_json_object(out_bare, context="remote bash bare")
    assert bare_doc["outcome"] == "succeeded"
    assert bare_doc["payload"]["exit_code"] == 0
    assert bare_doc["payload"]["target_key"].endswith(":host")
    assert "BARE_OK" in bare_doc["payload"]["stdout"]

    rc_ctr, out_ctr, err_ctr = _run_mindie_cli(
        [
            "remote", "bash",
            "--target", ctr_target,
            "--command", "test -f /.dockerenv && test -d /tmp/mindie-live-mnt && echo CTR_OK",
            "--json",
        ],
        env=live_env.base_env,
        timeout_s=25.0,
    )
    assert rc_ctr == 0, f"remote bash container failed: stdout={out_ctr[:500]} stderr={err_ctr[:500]}"
    ctr_doc = _parse_json_object(out_ctr, context="remote bash container")
    assert ctr_doc["outcome"] == "succeeded"
    assert ctr_doc["payload"]["exit_code"] == 0
    assert ctr_doc["payload"]["target_key"].endswith(f":{live_env.container_name}")
    assert "CTR_OK" in ctr_doc["payload"]["stdout"]

    remote_file = f"{live_env.remote_tmp_dir}/roundtrip.txt"
    sentinel = f"mindie-live-cli-{uuid.uuid4().hex[:8]}\nline-2\n"
    rc_w, out_w, err_w = _run_mindie_cli(
        [
            "remote", "write",
            "--target", ctr_target,
            "--path", remote_file,
            "--content", sentinel,
            "--create-dirs",
            "--json",
        ],
        env=live_env.base_env,
        timeout_s=25.0,
    )
    assert rc_w == 0, f"remote write failed: stdout={out_w[:500]} stderr={err_w[:500]}"
    w_doc = _parse_json_object(out_w, context="remote write")
    assert w_doc["outcome"] == "succeeded"

    rc_r, out_r, err_r = _run_mindie_cli(
        ["remote", "read", "--target", ctr_target, "--path", remote_file, "--json"],
        env=live_env.base_env,
        timeout_s=25.0,
    )
    assert rc_r == 0, f"remote read failed: stdout={out_r[:500]} stderr={err_r[:500]}"
    r_doc = _parse_json_object(out_r, context="remote read")
    assert r_doc["outcome"] == "succeeded"
    assert r_doc["payload"]["content"] == sentinel

    env_overrides = tuple(sorted(live_env.base_env.items()))
    with spawn_owned(
        SpawnSpec(
            argv=(sys.executable, "-B", "-m", "mindie_agent", "mcp", "serve", "--surface", "all"),
            env_overrides=env_overrides,
            env_unset=_DEFAULT_ENV_UNSET,
        )
    ) as proc:
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        out_fd = proc.stdout.fileno()
        buf = bytearray()

        init_resp = _mcp_request(
            proc,
            out_fd,
            buf,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                    "clientInfo": {"name": "mindie-live-cli-e2e", "version": "1.0"},
                },
            },
            timeout_s=15.0,
        )
        assert "result" in init_resp, f"MCP initialize error: {init_resp}"

        _mcp_send_ndjson(
            proc,
            {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        )

        list_resp = _mcp_request(
            proc,
            out_fd,
            buf,
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            timeout_s=15.0,
        )
        tool_names = {tool["name"] for tool in list_resp["result"]["tools"]}
        assert "remote_bash" in tool_names
        assert "kb_query" in tool_names

        kb_resp = _mcp_request(
            proc,
            out_fd,
            buf,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "kb_query",
                    "arguments": {"query": "aclgraph", "navigation_only": True},
                },
            },
            timeout_s=15.0,
        )
        kb_result = kb_resp["result"]
        assert not kb_result.get("isError"), f"MCP kb_query failed: {kb_result}"
        kb_body = _parse_json_object(kb_result["content"][0]["text"], context="mcp kb_query")
        assert isinstance(kb_body, dict)

        rb_resp = _mcp_request(
            proc,
            out_fd,
            buf,
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "remote_bash",
                    "arguments": {
                        "target": host_target,
                        "command": "test ! -f /.dockerenv && echo MCP_BARE_OK",
                    },
                },
            },
            timeout_s=25.0,
        )
        rb_result = rb_resp["result"]
        assert not rb_result.get("isError"), f"MCP remote_bash failed: {rb_result}"
        rb_body = _parse_json_object(rb_result["content"][0]["text"], context="mcp remote_bash")
        assert rb_body["exit_code"] == 0
        assert str(rb_body.get("target_key", "")).endswith(":host")
        assert "MCP_BARE_OK" in str(rb_body.get("stdout", ""))

        proc.stdin.close()
        exit_rc = proc.wait(timeout=10.0)
        stderr_text = proc.stderr.read().decode("utf-8", errors="replace")
        assert exit_rc == 0, f"MCP stdio server exited rc={exit_rc}: stderr={stderr_text[:500]}"


@pytest.mark.case_timeout(60)
def test_03_hostqueue_leases_and_task_target(live_env: _LiveCliEnv) -> None:
    """Verify HostQueue NPU lease (real torch_npu BF16 matmul), bare-host lease, compile slot, and MINDIE_TASK_TARGET."""
    ctr_target = f"{live_env.host}/{live_env.container_name}"
    host_target = f"{live_env.host}-host"
    container_python = (
        str(live_env.create_receipt.get("receipt", {}).get("python_path") or "").strip() or "python3"
    )
    npu_matmul_script = (
        "import os, torch, torch_npu; "
        "assert os.path.exists('/.dockerenv'), 'missing /.dockerenv'; "
        "vis = os.environ.get('ASCEND_RT_VISIBLE_DEVICES', '').strip(); "
        "assert vis, 'missing ASCEND_RT_VISIBLE_DEVICES'; "
        "port = os.environ.get('MINDIE_SERVICE_PORT', '').strip(); "
        "assert port.isdigit() and int(port) > 0, f'invalid MINDIE_SERVICE_PORT={port!r}'; "
        "torch.npu.set_device(0); "
        "a = torch.ones((64, 64), dtype=torch.bfloat16, device='npu'); "
        "b = torch.ones((64, 64), dtype=torch.bfloat16, device='npu'); "
        "c = torch.matmul(a, b); "
        "torch.npu.synchronize(); "
        "val = float(c[0, 0].item()); "
        "assert abs(val - 64.0) < 1.0, f'unexpected matmul result {val}'; "
        "print(f'LIVE_NPU_OK:{vis}:{port}:{val:.1f}')"
    )

    rc_npu, out_npu, err_npu = _run_mindie_cli(
        [
            "lease", "run", ctr_target,
            "--host-state-dir", live_env.remote_hq_dir,
            "--count", "1",
            "--service-port", "auto",
            "--wait", "30",
            "--timeout", "90",
            "--json",
            "--", container_python, "-c", npu_matmul_script,
        ],
        env=live_env.base_env,
        timeout_s=50.0,
    )
    assert rc_npu == 0, f"lease run container NPU failed: stdout={out_npu[:500]} stderr={err_npu[:500]}"
    npu_doc = _parse_json_object(out_npu, context="lease run container")
    assert npu_doc["ok"] is True
    assert npu_doc["released"] is True
    assert "LIVE_NPU_OK:" in str(npu_doc.get("stdout", ""))
    assert len(npu_doc["receipt"]["allowed_phy_ids"]) == 1
    assert len(npu_doc["receipt"]["service_ports"]) == 1

    rc_bare, out_bare, err_bare = _run_mindie_cli(
        [
            "lease", "run", host_target,
            "--host-state-dir", live_env.remote_hq_dir,
            "--count", "1",
            "--wait", "30",
            "--timeout", "60",
            "--json",
            "--", "sh", "-c", "test ! -f /.dockerenv && echo BARE_LEASE_OK:$ASCEND_RT_VISIBLE_DEVICES",
        ],
        env=live_env.base_env,
        timeout_s=35.0,
    )
    assert rc_bare == 0, f"lease run bare host failed: stdout={out_bare[:500]} stderr={err_bare[:500]}"
    bare_doc = _parse_json_object(out_bare, context="lease run bare host")
    assert bare_doc["ok"] is True
    assert bare_doc["released"] is True
    assert "BARE_LEASE_OK:" in str(bare_doc.get("stdout", ""))

    rc_comp, out_comp, err_comp = _run_mindie_cli(
        [
            "lease", "compile", ctr_target,
            "--host-state-dir", live_env.remote_hq_dir,
            "--slots", "1",
            "--wait", "30",
            "--json",
            "--", "sh", "-c", "test -f /.dockerenv && echo MAX_JOBS=$MAX_JOBS",
        ],
        env=live_env.base_env,
        timeout_s=35.0,
    )
    assert rc_comp == 0, f"lease compile failed: stdout={out_comp[:500]} stderr={err_comp[:500]}"
    comp_doc = _parse_json_object(out_comp, context="lease compile")
    assert comp_doc["ok"] is True
    assert int(comp_doc["clamped_jobs"]) > 0
    assert "MAX_JOBS" in comp_doc["compile_env"]
    compile_job_id = str(comp_doc["job_id"])
    assert compile_job_id

    rc_job, out_job, err_job = _run_mindie_cli(
        [
            "remote", "job", "status",
            "--target", host_target,
            "--job-id", compile_job_id,
            "--wait-ms", "15000",
            "--json",
        ],
        env=live_env.base_env,
        timeout_s=25.0,
    )
    assert rc_job == 0, f"remote job status failed: stdout={out_job[:500]} stderr={err_job[:500]}"
    job_doc = _parse_json_object(out_job, context="remote job status")
    assert job_doc["outcome"] == "succeeded"

    task_target_env = {**live_env.base_env, "MINDIE_TASK_TARGET": ctr_target}
    rc_def, out_def, err_def = _run_mindie_cli(
        [
            "lease", "run", "default",
            "--host-state-dir", live_env.remote_hq_dir,
            "--count", "1",
            "--wait", "30",
            "--timeout", "60",
            "--json",
            "--", "sh", "-c", "test -f /.dockerenv && echo DEFAULT_TARGET_OK",
        ],
        env=task_target_env,
        timeout_s=35.0,
    )
    assert rc_def == 0, f"lease run default failed: stdout={out_def[:500]} stderr={err_def[:500]}"
    def_doc = _parse_json_object(out_def, context="lease run default")
    assert def_doc["ok"] is True
    assert def_doc["released"] is True
    assert "DEFAULT_TARGET_OK" in str(def_doc.get("stdout", ""))

    rc_st, out_st, err_st = _run_mindie_cli(
        ["lease", "status", live_env.host, "--host-state-dir", live_env.remote_hq_dir, "--json"],
        env=live_env.base_env,
        timeout_s=20.0,
    )
    assert rc_st == 0, f"lease status failed: stdout={out_st[:500]} stderr={err_st[:500]}"
    assert len(out_st.encode("utf-8")) < _MAX_COMPACT_LEASE_STATUS_BYTES
    st_doc = _parse_json_object(out_st, context="lease status")
    assert st_doc["ok"] is True
    assert st_doc["leases"] == []
    assert st_doc["compile_slots"] == []
    assert int(st_doc["history_count"]) >= 4


@pytest.mark.case_timeout(45)
def test_04_preflights_env_and_checkpoints(live_env: _LiveCliEnv) -> None:
    """Verify container env preflight (including OPP/shm/davinci) and remote safetensors checkpoint checks."""
    ctr_target = f"{live_env.host}/{live_env.container_name}"
    host_target = f"{live_env.host}-host"

    rc_env, out_env, err_env = _run_mindie_cli(
        ["check", "env", "--target", ctr_target, "--check-shm", "--json"],
        env=live_env.base_env,
        timeout_s=25.0,
    )
    assert rc_env == 0, f"check env failed (rc={rc_env}): stdout={out_env[:500]} stderr={err_env[:500]}"
    env_doc = _parse_json_object(out_env, context="check env")
    assert env_doc["outcome"] == "succeeded"
    env_payload = env_doc["payload"]
    assert env_payload["valid"] is True
    assert env_payload["host_probe"]["is_container"] is True
    assert len(env_payload["host_probe"]["davinci_devices"]) >= 1

    # Always exercise remote checkpoint transport via a tiny staged ModelSlim W4A8 checkpoint.
    staged_ckpt_dir = f"{live_env.remote_tmp_dir}/ckpt"
    rc_stage, out_stage, err_stage = _run_mindie_cli(
        [
            "remote", "bash",
            "--target", host_target,
            "--command", _build_stage_modelslim_w4a8_cmd(staged_ckpt_dir),
            "--json",
        ],
        env=live_env.base_env,
        timeout_s=20.0,
    )
    assert rc_stage == 0, f"stage synthetic ckpt failed: stdout={out_stage[:500]} stderr={err_stage[:500]}"
    stage_doc = _parse_json_object(out_stage, context="stage synthetic ckpt")
    assert stage_doc["payload"]["exit_code"] == 0
    assert "STAGED_CKPT_OK" in stage_doc["payload"]["stdout"]

    rc_syn, out_syn, err_syn = _run_mindie_cli(
        ["check", "checkpoint", f"{host_target}:{staged_ckpt_dir}", "--json"],
        env=live_env.base_env,
        timeout_s=25.0,
    )
    assert rc_syn == 0, f"synthetic check checkpoint failed: stdout={out_syn[:500]} stderr={err_syn[:500]}"
    syn_doc = _parse_json_object(out_syn, context="check checkpoint synthetic")
    assert syn_doc["outcome"] == "succeeded"
    syn_payload = syn_doc["payload"]
    assert syn_payload["valid"] is True
    assert syn_payload["structurally_valid"] is True
    assert syn_payload["executed_remotely"] is True
    assert syn_payload["issues"] == []

    for model_dir in live_env.model_dirs:
        rc_m, out_m, err_m = _run_mindie_cli(
            ["check", "checkpoint", f"{host_target}:{model_dir}", "--json"],
            env=live_env.base_env,
            timeout_s=30.0,
        )
        assert rc_m == 0, (
            f"check checkpoint failed for {model_dir!r}: stdout={out_m[:500]} stderr={err_m[:500]}"
        )
        m_doc = _parse_json_object(out_m, context=f"check checkpoint {model_dir}")
        assert m_doc["outcome"] == "succeeded"
        m_payload = m_doc["payload"]
        assert m_payload["valid"] is True
        assert m_payload["structurally_valid"] is True
        assert m_payload["issues"] == []


@pytest.mark.case_timeout(60)
def test_05_modeling_profiler_guide_exp_workflow(live_env: _LiveCliEnv, tmp_path: Path) -> None:
    """Verify sim predict/explain/compare/ceiling, profiler doctor, dbg, guide, exp journal, and workflow dry-run."""
    sim_common = [
        "--model", live_env.sim_model,
        "--hardware", live_env.sim_sku,
        "--layers", "2",
        "--tp", "1", "--dp", "1", "--ep", "1", "--pp", "1",
        "--quant", "w4a8_mxfp",
        "--json",
        "--stdout-only",
    ]
    if live_env.sim_stack_pin:
        sim_common.extend(["--stack-pin", live_env.sim_stack_pin])

    rc_dec, out_dec, err_dec = _run_mindie_cli(
        [
            "sim", "predict", "--step",
            "--phase", "decode", "--bs", "8", "--ctx", "4096",
            "--admission-tier", "structural_probe",
            *sim_common,
        ],
        env=live_env.base_env,
        timeout_s=30.0,
    )
    assert rc_dec == 0, f"sim predict decode failed: stdout={out_dec[:500]} stderr={err_dec[:500]}"
    dec_doc = _parse_json_object(out_dec, context="sim predict decode")
    assert dec_doc["outcome"] == "succeeded"
    assert dec_doc["payload"]["phase"] == "decode"
    assert dec_doc["payload"]["span_ns"] > 0

    rc_pre, out_pre, err_pre = _run_mindie_cli(
        [
            "sim", "predict", "--step",
            "--phase", "prefill", "--bs", "1", "--prompt-len", "2048",
            "--admission-tier", "structural_probe",
            *sim_common,
        ],
        env=live_env.base_env,
        timeout_s=30.0,
    )
    assert rc_pre == 0, f"sim predict prefill failed: stdout={out_pre[:500]} stderr={err_pre[:500]}"
    pre_doc = _parse_json_object(out_pre, context="sim predict prefill")
    assert pre_doc["outcome"] == "succeeded"
    assert pre_doc["payload"]["phase"] == "prefill"
    assert pre_doc["payload"]["span_ns"] > 0

    rc_svc, out_svc, err_svc = _run_mindie_cli(
        [
            "sim", "predict", "--service",
            "--prompt-tokens", "2048", "--output-tokens", "128", "--concurrency", "8",
            "--admission-tier", "structural_probe",
            *sim_common,
        ],
        env=live_env.base_env,
        timeout_s=30.0,
    )
    assert rc_svc == 0, f"sim predict service failed: stdout={out_svc[:500]} stderr={err_svc[:500]}"
    svc_doc = _parse_json_object(out_svc, context="sim predict service")
    assert svc_doc["outcome"] == "succeeded"
    assert svc_doc["payload"]["mode"] == "service"
    assert svc_doc["payload"]["throughput_tokens_per_s"] > 0

    rc_exp, out_exp, err_exp = _run_mindie_cli(
        [
            "sim", "explain", "--opportunities", "--max-trials", "4",
            "--phase", "decode", "--bs", "8", "--ctx", "4096",
            "--admission-tier", "structural_probe",
            *sim_common,
        ],
        env=live_env.base_env,
        timeout_s=30.0,
    )
    assert rc_exp == 0, f"sim explain failed: stdout={out_exp[:500]} stderr={err_exp[:500]}"
    exp_doc = _parse_json_object(out_exp, context="sim explain")
    assert exp_doc["outcome"] == "succeeded"
    assert exp_doc["payload"]["prediction"]["span_ns"] > 0

    rc_cmp, out_cmp, err_cmp = _run_mindie_cli(
        [
            "sim", "compare",
            "--phase", "decode", "--bs", "8", "--ctx", "4096",
            "--admission-tier", "counterfactual_hypothesis",
            "--arm", "graph_full:opt.graph_capture=full",
            "--arm", "mtp2:speculation.method=mtp,speculation.proposal_tokens=2,speculation.acceptance_length=2.4",
            "--combine", "combo:graph_full+mtp2",
            *sim_common,
        ],
        env=live_env.base_env,
        timeout_s=35.0,
    )
    assert rc_cmp == 0, f"sim compare failed: stdout={out_cmp[:500]} stderr={err_cmp[:500]}"
    cmp_doc = _parse_json_object(out_cmp, context="sim compare")
    assert cmp_doc["outcome"] == "succeeded"
    assert cmp_doc["payload"]["baseline_span_ns"] > 0
    assert len(cmp_doc["payload"]["arms"]) == 3

    rc_ceil, out_ceil, err_ceil = _run_mindie_cli(
        [
            "sim", "ceiling",
            "--model", "qwen3-8b",
            "--skus", live_env.sim_sku,
            "--num-devices", "1",
            "--contexts", "1024:128",
            "--layers", "1",
            "--deployment-mode", "colocated",
            "--admission-tier", "structural_probe",
            "--json",
            "--stdout-only",
        ],
        env=live_env.base_env,
        timeout_s=30.0,
    )
    assert rc_ceil == 0, f"sim ceiling failed: stdout={out_ceil[:500]} stderr={err_ceil[:500]}"
    ceil_doc = _parse_json_object(out_ceil, context="sim ceiling")
    assert ceil_doc["outcome"] == "succeeded"
    assert ceil_doc["payload"]["schema"] == "mindie-sim.ceiling/2"
    assert ceil_doc["payload"]["completed_cells"] == 1

    rc_pdoc, out_pdoc, err_pdoc = _run_mindie_cli(
        ["profiler", "doctor", "--json"], env=live_env.base_env, timeout_s=15.0
    )
    assert rc_pdoc == 0, f"profiler doctor failed: stdout={out_pdoc[:500]} stderr={err_pdoc[:500]}"
    pdoc_json = _parse_json_object(out_pdoc, context="profiler doctor")
    assert pdoc_json["outcome"] == "succeeded"
    assert pdoc_json["payload"]["status"] == "ok"

    rc_dbg, out_dbg, err_dbg = _run_mindie_cli(
        ["dbg", "decode-code", "507015", "--json"], env=live_env.base_env, timeout_s=15.0
    )
    assert rc_dbg == 0, f"dbg decode-code failed: stdout={out_dbg[:500]} stderr={err_dbg[:500]}"
    dbg_doc = _parse_json_object(out_dbg, context="dbg decode-code")
    assert dbg_doc["outcome"] == "succeeded"
    assert dbg_doc["payload"]["recognized"] is True
    assert dbg_doc["payload"]["normalized_code"] == "507015"

    rc_gl, out_gl, err_gl = _run_mindie_cli(
        ["guide", "list", "--json"], env=live_env.base_env, timeout_s=15.0
    )
    assert rc_gl == 0, f"guide list failed: stdout={out_gl[:500]} stderr={err_gl[:500]}"
    gl_doc = _parse_json_object(out_gl, context="guide list")
    assert gl_doc["outcome"] == "succeeded"
    assert "bootstrap" in {item["topic"] for item in gl_doc["payload"]["topics"]}

    rc_gs, out_gs, err_gs = _run_mindie_cli(
        ["guide", "show", "bootstrap"], env=live_env.base_env, timeout_s=15.0
    )
    assert rc_gs == 0, f"guide show bootstrap failed: stdout={out_gs[:500]} stderr={err_gs[:500]}"
    assert len(out_gs.strip()) > 100

    exp_data_home = tmp_path / "exp_data"
    exp_env = {**live_env.base_env, "MINDIE_DATA_HOME": str(exp_data_home)}
    rc_ei, out_ei, err_ei = _run_mindie_cli(
        ["exp", "init", "--campaign", "live-cli-camp", "--goal", "critical CLI E2E", "--json"],
        env=exp_env,
        timeout_s=15.0,
    )
    assert rc_ei == 0, f"exp init failed: stdout={out_ei[:500]} stderr={err_ei[:500]}"
    ei_doc = _parse_json_object(out_ei, context="exp init")
    assert ei_doc["outcome"] == "succeeded"
    assert ei_doc["payload"]["created"] is True

    rc_ja, out_ja, err_ja = _run_mindie_cli(
        [
            "exp", "journal", "add",
            "--campaign", "live-cli-camp",
            "--node", "n1",
            "--island", "graph-capture",
            "--layer", "framework",
            "--hypothesis", "Full decode graph capture reduces host dispatch overhead",
            "--json",
        ],
        env=exp_env,
        timeout_s=15.0,
    )
    assert rc_ja == 0, f"exp journal add failed: stdout={out_ja[:500]} stderr={err_ja[:500]}"
    ja_doc = _parse_json_object(out_ja, context="exp journal add")
    assert ja_doc["outcome"] == "succeeded"
    assert ja_doc["payload"]["node_id"] == "n1"

    rc_jf, out_jf, err_jf = _run_mindie_cli(
        ["exp", "journal", "frontier", "--campaign", "live-cli-camp", "--json"],
        env=exp_env,
        timeout_s=15.0,
    )
    assert rc_jf == 0, f"exp journal frontier failed: stdout={out_jf[:500]} stderr={err_jf[:500]}"
    jf_doc = _parse_json_object(out_jf, context="exp journal frontier")
    assert jf_doc["outcome"] == "succeeded"
    assert jf_doc["payload"]["total_nodes"] == 1
    assert len(jf_doc["payload"]["islands"]) == 1

    wf_dry_dir = tmp_path / "wf_dry"
    rc_wf, out_wf, err_wf = _run_mindie_cli(
        [
            "workflow", "calibrate-stack",
            "--framework", "vllm-ascend",
            "--sku", live_env.sim_sku,
            "--host", live_env.host,
            "--state-dir", str(wf_dry_dir),
            "--dry-run",
            "--json",
        ],
        env=live_env.base_env,
        timeout_s=20.0,
    )
    assert rc_wf == 0, f"workflow calibrate-stack dry-run failed: stdout={out_wf[:500]} stderr={err_wf[:500]}"
    wf_doc = _parse_json_object(out_wf, context="workflow calibrate-stack dry-run")
    assert wf_doc["outcome"] == "succeeded"
    assert wf_doc["payload"]["dry_run"] is True
    assert not wf_dry_dir.exists()


@pytest.mark.case_timeout(45)
def test_06_container_remove_and_zero_leak(live_env: _LiveCliEnv) -> None:
    """Verify `<alias>/<ctr>` container remove preserves machines.json binding and leaves zero active leases."""
    ctr_target = f"{live_env.host}/{live_env.container_name}"
    rc_rm, out_rm, err_rm = _run_mindie_cli(
        ["container", "remove", ctr_target, "--json"],
        env=live_env.base_env,
        timeout_s=30.0,
    )
    assert rc_rm == 0, f"container remove failed: stdout={out_rm[:500]} stderr={err_rm[:500]}"
    rm_doc = _parse_json_object(out_rm, context="container remove")
    assert rm_doc["ok"] is True
    assert rm_doc["receipt"]["container_name"] == live_env.container_name
    assert rm_doc["receipt"]["removed"] is True
    assert rm_doc["receipt"]["binding_cleared"] is False
    live_env.removed = True

    after_rm_doc = _read_machines_doc(live_env.machines_path)
    assert after_rm_doc["machines"][live_env.host].get("container") == live_env.initial_bound_container

    rc_insp, out_insp, err_insp = _run_mindie_cli(
        ["container", "inspect", live_env.host, "--name", live_env.container_name, "--json"],
        env=live_env.base_env,
        timeout_s=20.0,
    )
    assert rc_insp == 1, f"expected rc=1 for removed container inspect, got {rc_insp}: stderr={err_insp[:300]}"
    insp_doc = _parse_json_object(out_insp, context="container inspect after remove")
    assert insp_doc["ok"] is False
    assert insp_doc["container"]["exists"] is False

    rc_st, out_st, err_st = _run_mindie_cli(
        ["lease", "status", live_env.host, "--host-state-dir", live_env.remote_hq_dir, "--json"],
        env=live_env.base_env,
        timeout_s=20.0,
    )
    assert rc_st == 0, f"lease status failed: stdout={out_st[:500]} stderr={err_st[:500]}"
    st_doc = _parse_json_object(out_st, context="lease status zero-leak")
    assert st_doc["ok"] is True
    assert st_doc["leases"] == []
    assert st_doc["compile_slots"] == []
