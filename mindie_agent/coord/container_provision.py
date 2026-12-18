# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Offline <10 KiB `docker_exec` container provisioning, 1-RTT fast reuse, and 2-round parallel host mesh.

[Invariants]
- Host preflight script is strictly <8 KiB; default `docker_exec` provision script is strictly <10 KiB.
- Default `docker_exec` mode has ZERO `sshd`, ZERO `46000` port allocation, ZERO `apt/yum`, and ZERO `docker commit`.
- Same-name container creation runs 1-RTT non-root `docker inspect` fast reuse (<0.5s, zero `ss -ltnpH`)
  under a fail-closed matrix (reuses only on exact config match; aborts on conflict or observation error).
- Injects `/etc/profile.d/mindie-ascend-env.sh` with `set +eu` safe CANN/ATB/MindIE sourcing,
  persistent per-user `ccache`/`sccache` & named compile caches, and `PIP_CONSTRAINT` while
  preserving existing `/etc/pip.conf`, `~/.pip/pip.conf`, and `PIP_INDEX_URL` (zero fake `python3`
  wrapper or `sitecustomize.py`).
- Receipt Honesty: local `machines.json` update errors after remote success preserve success with
  `receipt_unconfirmed=True` and `receipt_warning`.
- `setup_host_mesh` establishes N-node SSH trust in strictly 2 parallel RTT rounds (concurrency <=8)
  reusing `mindie_agent.remote.auth.INSTALL_PUBLIC_KEY_SH` with honest partial-failure reporting.
- NEVER calls raw `subprocess.*` or `os.kill(pid, 0)`; all SSH invocations use `core.api.run_owned`.
[Timeouts & Locks] Fast reuse <=8s; preflight <=10s; provision <=120s; mesh <=30s/round.
[Side-Effect Policy] Executes docker/SSH provisioning on target hosts and atomically updates machines.json.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import re
import shlex
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from mindie_agent.contracts.ascend_identity import detect_chip_family
from mindie_agent.contracts.cann_abi import extract_cann_version_from_text
from mindie_agent.coord.api import (
    ChipFamily,
    ContainerBinding,
    ContainerMode,
    ContainerProvisionReceipt,
    ContainerProvisionSpec,
    MachineRecord,
    RunningContainer,
)
from mindie_agent.coord.continuation import project_continuation
from mindie_agent.coord.fleet_probe import DOCKER_PS_COMMAND, parse_docker_ps
from mindie_agent.coord.identity import default_container_name, resolve_owner
from mindie_agent.coord.image_resolver import (
    LocalImageEntry,
    parse_docker_images_output,
    resolve_image,
)
from mindie_agent.coord.machines import (
    MachinesRegistry,
    MachinesRegistryError,
    load_machines,
    set_container_binding,
    upsert_machine,
)
from mindie_agent.coord.npu_smi_parser import parse_npu_smi
from mindie_agent.coord.python_selector import render_remote_python_selector_snippet
from mindie_agent.core.api import (
    CancellationToken,
    Deadline,
    ExitCode,
    LockContentionError,
    MindieCoreError,
    OutcomeState,
    new_cancellation_token,
    record_degraded,
)
from mindie_agent.core.ascend_env import match_davinci_device
from mindie_agent.remote.api import RemoteError
from mindie_agent.remote.auth import INSTALL_PUBLIC_KEY_SH
from mindie_agent.remote.ssh_pool import run_machine_ssh_command

__all__ = (
    "ASCEND_ENV_PROFILE_PATH",
    "DEFAULT_CCACHE_CONTAINER_DIR",
    "DEFAULT_COMPILE_CACHE_CONTAINER_DIR",
    "PIP_CONSTRAINT_PATH",
    "PREFLIGHT_SCRIPT_MAX_BYTES",
    "PROVISION_SCRIPT_MAX_BYTES",
    "CommandRunner",
    "ContainerInspectResult",
    "ContainerProvisionError",
    "ContainerRemoveReceipt",
    "FastReuseDecision",
    "HostMeshNodeResult",
    "HostMeshResult",
    "HostPreflightResult",
    "bind_container",
    "build_fast_reuse_probe_script",
    "build_host_preflight_script",
    "build_provision_script",
    "evaluate_fast_reuse",
    "inspect_container",
    "parse_host_preflight_output",
    "provision_container",
    "remove_container",
    "render_ascend_env_profile",
    "run_remote_sh_via_ssh",
    "setup_host_mesh",
    "unbind_container",
)

PREFLIGHT_SCRIPT_MAX_BYTES: int = 8192
PROVISION_SCRIPT_MAX_BYTES: int = 10240
FAST_REUSE_TIMEOUT_S: float = 8.0
PREFLIGHT_TIMEOUT_S: float = 10.0
MESH_MAX_CONCURRENCY: int = 8

ASCEND_ENV_PROFILE_PATH: str = "/etc/profile.d/mindie-ascend-env.sh"
PIP_CONSTRAINT_PATH: str = "/etc/mindie-pip-constraints.txt"
_PROVISION_READY_PATH = "/etc/mindie-container-ready"
DEFAULT_CCACHE_CONTAINER_DIR: str = "/var/cache/mindie-ccache"
DEFAULT_COMPILE_CACHE_CONTAINER_DIR: str = "/var/cache/mindie-compile"

_JSON_SENTINEL = "__MINDIE_JSON__="
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SOC_LINE_RE = re.compile(r"(?i)chip\s+name\s*:\s*(\S+)")
_SAFE_MOUNT_PATH_RE = re.compile(r"^/[A-Za-z0-9._/@+-]+$")


_OPT_MINDIE_FINGERPRINT_PARTS: tuple[tuple[str, ...], ...] = (
    ("coord", "container_provision.py"),
    ("remote", "api.py"),
    ("_guides", "replay.md"),
)


def _local_mindie_fingerprint() -> str:
    """Compute a deterministic 12-hex content digest of key coordinator package files."""
    pkg_dir = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for parts in _OPT_MINDIE_FINGERPRINT_PARTS:
        rel = "/".join(parts)
        fp = pkg_dir.joinpath(*parts)
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        try:
            if fp.is_file():
                h.update(fp.read_bytes())
        except TimeoutError:
            raise
        except OSError as exc:
            record_degraded("local_mindie_fingerprint_read_failed", f"{rel}: {type(exc).__name__}")
        h.update(b"\x00")
    return h.hexdigest()[:12]


def _validate_extra_mounts(mounts: Sequence[str]) -> tuple[str, ...]:
    """Validate repeatable HOST:CONTAINER[:ro|rw] bind mount specs (fail-closed)."""
    validated: list[str] = []
    for raw in mounts:
        item = raw.strip()
        parts = item.split(":")
        if len(parts) not in (2, 3):
            raise ContainerProvisionError(
                "invalid_mount_spec",
                f"Invalid --mount specification {raw!r}: expected HOST:CONTAINER[:ro|rw].",
                "Pass absolute paths such as `--mount /srv/work:/srv/work:rw`.",
                exit_code=ExitCode.USAGE_ERROR,
            )
        host_path, cont_path = parts[0], parts[1]
        if not _SAFE_MOUNT_PATH_RE.match(host_path) or not _SAFE_MOUNT_PATH_RE.match(cont_path):
            raise ContainerProvisionError(
                "invalid_mount_spec",
                f"Invalid --mount path in {raw!r}: host and container paths must be safe absolute paths.",
                "Use absolute paths without whitespace or shell metacharacters.",
                exit_code=ExitCode.USAGE_ERROR,
            )
        if len(parts) == 3:
            mode = parts[2].lower()
            if mode not in ("ro", "rw"):
                raise ContainerProvisionError(
                    "invalid_mount_spec",
                    f"Invalid --mount mode {parts[2]!r} in {raw!r}: expected 'ro' or 'rw'.",
                    "Use `:ro`, `:rw`, or omit the mode suffix.",
                    exit_code=ExitCode.USAGE_ERROR,
                )
            validated.append(f"{host_path}:{cont_path}:{mode}")
        else:
            validated.append(f"{host_path}:{cont_path}")
    return tuple(validated)


def _mounts_digest(mounts: Sequence[str]) -> str:
    """Return deterministic 16-hex digest for requested extra_mounts, or empty string if none."""
    if not mounts:
        return ""
    canonical = "\n".join(sorted(mounts))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

# Signature: (machine, script, timeout_s, cancel_token) -> (exit_code, stdout, stderr)
CommandRunner = Callable[[MachineRecord, str, float, CancellationToken], tuple[int, str, str]]


class ContainerProvisionError(MindieCoreError):
    """Structured error raised during container provisioning, fast reuse, or mesh setup."""

    def __init__(
        self,
        error_code: str,
        message: str,
        remediation: str = "",
        *,
        exit_code: ExitCode = ExitCode.RUNTIME_ERROR,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message,
            error_code=error_code,
            remediation=remediation,
            reportable=False,
            exit_code=exit_code,
        )
        self.details = details or {}


@dataclass(frozen=True, slots=True)
class HostPreflightResult:
    """Parsed summary of the <8 KiB 1-trip read-only host preflight script."""

    docker_version: str
    driver_ready: bool
    davinci_devices: tuple[int, ...]
    machine_type: ChipFamily
    soc_name: str
    host_cann: str | None
    local_images: tuple[LocalImageEntry, ...]


@dataclass(frozen=True, slots=True)
class FastReuseDecision:
    """Fail-closed evaluation of 1-RTT non-root `docker inspect` fast reuse probe."""

    action: Literal["reuse", "create", "conflict", "error"]
    container_id: str = ""
    running: bool = False
    image: str = ""
    privileged: bool = False
    mode: str = ""
    machine_type: str = ""
    owner: str = ""
    exec_ok: bool = False
    reason: str = ""


@dataclass(frozen=True, slots=True)
class ContainerInspectResult:
    """Read-only inspection summary of a remote container."""

    host_alias: str
    container_name: str
    exists: bool
    container_id: str
    running: bool
    image: str
    privileged: bool
    mode: str
    machine_type: str
    owner: str
    exec_ok: bool


@dataclass(frozen=True, slots=True)
class ContainerRemoveReceipt:
    """Receipt Honesty result of `container remove`."""

    host_alias: str
    container_name: str
    removed: bool
    binding_cleared: bool
    receipt_unconfirmed: bool = False
    receipt_warning: str | None = None


@dataclass(frozen=True, slots=True)
class HostMeshNodeResult:
    """Per-node status for N-node 2-round parallel `host mesh`."""

    alias: str
    round1_ok: bool
    round2_ok: bool
    public_key_present: bool
    peers_installed: int
    error: str | None = None


@dataclass(frozen=True, slots=True)
class HostMeshResult:
    """Aggregate result of N-node 2-round parallel SSH mesh establishment."""

    ok: bool
    rounds: int
    mode: Literal["container", "host"]
    nodes: tuple[HostMeshNodeResult, ...]
    retryable_aliases: tuple[str, ...]


def run_remote_sh_via_ssh(
    machine: MachineRecord,
    script: str,
    timeout_s: float,
    cancel_token: CancellationToken,
) -> tuple[int, str, str]:
    """Execute a POSIX shell script on `machine` via unified SSOT SSH through `run_owned`."""
    connect_timeout = max(1, min(int(timeout_s), 8))
    try:
        outcome = run_machine_ssh_command(
            machine,
            "sh -s",
            connect_timeout_s=float(connect_timeout),
            deadline=Deadline.from_timeout(max(0.5, timeout_s), cleanup_grace_s=0.0),
            stdin_bytes=script.encode("utf-8"),
            max_capture_bytes=2 * 1024 * 1024,
            cancel_token=cancel_token,
        )
    except RemoteError as exc:
        return (127 if exc.code == "ssh_not_found" else 255, "", str(exc))
    stdout = outcome.stdout.decode("utf-8", errors="replace")
    stderr = outcome.stderr.decode("utf-8", errors="replace")
    if outcome.timed_out:
        return (124, stdout, stderr or "ssh command timed out")
    if outcome.cancelled:
        return (130, stdout, stderr or "ssh command cancelled")
    rc = 0 if outcome.outcome is OutcomeState.SUCCEEDED else (outcome.exit_code or 1)
    if outcome.stdout_truncated:
        return (1, stdout, "SSH command output exceeded the capture limit")
    return (rc, stdout, stderr)


def render_ascend_env_profile() -> str:
    """Return canonical `/etc/profile.d/mindie-ascend-env.sh` content (zero fake python3)."""
    return (
        "# /etc/profile.d/mindie-ascend-env.sh — MindIE-Agent (zero fake python3, zero sitecustomize.py)\n"
        "# 1. set +eu safe CANN / ATB / MindIE toolkit sourcing\n"
        '_mindie_prev_opts="$-"\n'
        "set +eu\n"
        "for _mindie_env in \\\n"
        "  /usr/local/Ascend/cann/set_env.sh \\\n"
        "  /usr/local/Ascend/ascend-toolkit/set_env.sh \\\n"
        "  /usr/local/Ascend/nnal/atb/set_env.sh \\\n"
        "  /usr/local/Ascend/atb-models/set_env.sh \\\n"
        "  /usr/local/Ascend/mindie/set_env.sh; do\n"
        '  [ -r "$_mindie_env" ] && . "$_mindie_env" >/dev/null 2>&1 || true\n'
        "done\n"
        'case "$_mindie_prev_opts" in *e*) set -e ;; esac\n'
        'case "$_mindie_prev_opts" in *u*) set -u ;; esac\n'
        "unset _mindie_prev_opts _mindie_env\n"
        "\n"
        "# 2. Persistent per-user ccache / sccache & reusable named compile caches\n"
        f'export CCACHE_DIR="{DEFAULT_CCACHE_CONTAINER_DIR}/ccache"\n'
        f'export SCCACHE_DIR="{DEFAULT_CCACHE_CONTAINER_DIR}/sccache"\n'
        f'export ASCEND_CACHE_PATH="{DEFAULT_COMPILE_CACHE_CONTAINER_DIR}/ascend"\n'
        f'export TORCHINDUCTOR_CACHE_DIR="{DEFAULT_COMPILE_CACHE_CONTAINER_DIR}/inductor"\n'
        f'export TRITON_CACHE_DIR="{DEFAULT_COMPILE_CACHE_CONTAINER_DIR}/triton"\n'
        'mkdir -p "$CCACHE_DIR" "$SCCACHE_DIR" "$ASCEND_CACHE_PATH" '
        '"$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" 2>/dev/null || true\n'
        "\n"
        "# 3. PIP_CONSTRAINT lock for preinstalled torch/torch_npu/triton\n"
        "# Preserves existing /etc/pip.conf, ~/.pip/pip.conf, and PIP_INDEX_URL untouched.\n"
        f'export PIP_CONSTRAINT="{PIP_CONSTRAINT_PATH}"\n'
    )


def build_host_preflight_script() -> str:
    """Build the single-trip read-only Docker and Ascend host preflight."""
    script = (
        "#!/bin/sh\n"
        "# MindIE Host Preflight (<8 KiB, 1-2 npu-smi calls, read-only)\n"
        "set +e\n"
        'echo "===DOCKER_VER==="\n'
        "docker info --format '{{.ServerVersion}}' 2>&1\n"
        'echo "===DRIVER==="\n'
        '[ -e /dev/davinci_manager ] && echo "DAVINCI_MANAGER=1" || echo "DAVINCI_MANAGER=0"\n'
        '[ -d /usr/local/Ascend/driver/lib64 ] && echo "DRIVER_LIB64=1" || echo "DRIVER_LIB64=0"\n'
        "ls /dev/davinci[0-9]* 2>/dev/null\n"
        'echo "===CANN_INFO==="\n'
        "for f in /usr/local/Ascend/cann/version.cfg "
        "/usr/local/Ascend/ascend-toolkit/latest/version.cfg "
        "/usr/local/Ascend/ascend-toolkit/latest/ascend_toolkit_install.info "
        "/etc/ascend_install.info; do\n"
        '  [ -r "$f" ] && head -n 5 "$f" && break\n'
        "done\n"
        'echo "===NPU_SMI==="\n'
        "NPU_OUT=$(timeout 5 npu-smi info 2>&1)\n"
        'printf "%s\\n" "$NPU_OUT"\n'
        'echo "===NPU_BOARD==="\n'
        'if ! printf "%s\\n" "$NPU_OUT" | grep -qiE "910|950|310P|Ascend"; then\n'
        "  timeout 3 npu-smi info -t board -i 0 2>&1\n"
        "fi\n"
        'echo "===DOCKER_IMAGES==="\n'
        "docker images --format '{{.Repository}}:{{.Tag}}|{{.Digest}}|{{.ID}}|{{.CreatedAt}}' 2>/dev/null\n"
    )
    encoded_len = len(script.encode("utf-8"))
    if encoded_len >= PREFLIGHT_SCRIPT_MAX_BYTES:
        raise ContainerProvisionError(
            "preflight_script_too_large",
            f"Preflight script size {encoded_len} bytes exceeds {PREFLIGHT_SCRIPT_MAX_BYTES} bytes.",
        )
    return script


def parse_host_preflight_output(stdout: str) -> HostPreflightResult:
    """Parse structured sections emitted by `build_host_preflight_script`."""
    sections: dict[str, list[str]] = {}
    current = ""
    for line in stdout.splitlines():
        m = re.match(r"^===([A-Z0-9_]+)===$", line.strip())
        if m:
            current = m.group(1)
            sections.setdefault(current, [])
        elif current:
            sections[current].append(line)

    docker_lines = [ln.strip() for ln in sections.get("DOCKER_VER", []) if ln.strip()]
    docker_version = docker_lines[0] if docker_lines else ""

    davinci_manager = False
    driver_lib64 = False
    davinci_ids: list[int] = []
    for ln in sections.get("DRIVER", []):
        s = ln.strip()
        if s == "DAVINCI_MANAGER=1":
            davinci_manager = True
        elif s == "DRIVER_LIB64=1":
            driver_lib64 = True
        elif (phy_id := match_davinci_device(s)) is not None:
            davinci_ids.append(phy_id)

    npu_text = "\n".join(sections.get("NPU_SMI", []))
    devices = parse_npu_smi(npu_text) if npu_text.strip() else ()
    machine_type: ChipFamily = "unknown"
    soc_name = ""
    if devices:
        machine_type = devices[0].chip_family
        soc_name = devices[0].soc_name
    else:
        board_text = "\n".join(sections.get("NPU_BOARD", []))
        sm = _SOC_LINE_RE.search(board_text)
        if sm:
            soc_name = sm.group(1)
            machine_type = detect_chip_family(soc_name)

    host_cann = extract_cann_version_from_text("\n".join(sections.get("CANN_INFO", [])))

    images_text = "\n".join(sections.get("DOCKER_IMAGES", []))
    local_images = parse_docker_images_output(images_text)

    return HostPreflightResult(
        docker_version=docker_version,
        driver_ready=davinci_manager and driver_lib64,
        davinci_devices=tuple(sorted(set(davinci_ids))),
        machine_type=machine_type,
        soc_name=soc_name,
        host_cann=host_cann,
        local_images=local_images,
    )


def build_fast_reuse_probe_script(
    container_name: str,
    *,
    probe_python: bool = False,
    python_path: str | None = None,
    require_provision_ready: bool = False,
) -> str:
    """Build the ~0.6 KiB 1-RTT non-root `docker inspect` fast reuse probe (zero `ss -ltnpH`)."""
    quoted = shlex.quote(container_name)
    exec_probe = (
        'CID=${INSPECT_OUT%%|*}\n'
        f'READY=$(docker exec "$CID" cat {_PROVISION_READY_PATH} 2>&1) && [ "$READY" = "$CID" ]\n'
        if require_provision_ready
        else 'docker exec "$CNAME" true 2>&1\n'
    )
    script = (
        "#!/bin/sh\n"
        "# 1-RTT Non-Root Fast Reuse Probe (~0.6 KiB, zero `ss -ltnpH`)\n"
        f"CNAME={quoted}\n"
        "INSPECT_OUT=$(docker inspect --format "
        "'{{.Id}}|{{.State.Running}}|{{.Config.Image}}|{{.HostConfig.Privileged}}|"
        '{{index .Config.Labels "com.mindie.mode"}}|'
        '{{index .Config.Labels "com.mindie.machine_type"}}|'
        '{{index .Config.Labels "com.mindie.owner"}}|'
        '{{index .Config.Labels "com.mindie.mounts_sha"}}\' "$CNAME" 2>&1)\n'
        "RC=$?\n"
        'if [ "$RC" -ne 0 ]; then\n'
        '  case "$INSPECT_OUT" in\n'
        '    *"No such object"*|*"No such container"*) echo "STATUS=UNUSABLE_MISSING"; exit 0 ;;\n'
        '    *) echo "STATUS=OBSERVATION_ERROR"; printf "%s\\n" "$INSPECT_OUT"; exit 1 ;;\n'
        "  esac\n"
        "fi\n"
        'echo "INSPECT=$INSPECT_OUT"\n'
        f"{exec_probe}"
        'EXEC_CODE=$?\n'
        'echo "EXEC_RC=$EXEC_CODE"\n'
    )
    if probe_python:
        if python_path:
            q_py = shlex.quote(python_path)
            script += (
                'if [ "$EXEC_CODE" -eq 0 ]; then\n'
                f'  PY_OUT=$(docker exec "$CNAME" {q_py} -c "import sys; print(sys.executable)" 2>/dev/null)\n'
                '  if [ "$?" -eq 0 ] && [ -n "$PY_OUT" ]; then\n'
                '    echo "PYTHON_OK=1"\n'
                '    printf "PYTHON_PATH=%s\\n" "$PY_OUT"\n'
                "  else\n"
                '    echo "PYTHON_OK=0"\n'
                f'    printf "PYTHON_ATTEMPTED=%s\\n" {q_py}\n'
                "  fi\n"
                "fi\n"
            )
        else:
            py_discover = (
                "for p in $(command -v python3 2>/dev/null) $(command -v python 2>/dev/null) "
                "/usr/local/python3.11/bin/python3 /usr/local/python3.10/bin/python3 "
                "/opt/conda/bin/python3 /usr/local/bin/python3 /usr/bin/python3; do "
                '[ -n "$p" ] && [ -x "$p" ] && "$p" -c "import sys; print(sys.executable)" 2>/dev/null && exit 0; '
                "done; exit 1"
            )
            script += (
                'if [ "$EXEC_CODE" -eq 0 ]; then\n'
                f'  PY_OUT=$(docker exec "$CNAME" sh -c {shlex.quote(py_discover)} 2>/dev/null)\n'
                '  if [ "$?" -eq 0 ] && [ -n "$PY_OUT" ]; then\n'
                '    echo "PYTHON_OK=1"\n'
                '    printf "PYTHON_PATH=%s\\n" "$PY_OUT"\n'
                "  else\n"
                '    echo "PYTHON_OK=0"\n'
                '    echo "PYTHON_ATTEMPTED=auto"\n'
                "  fi\n"
                "fi\n"
            )
    return script


def _parse_inspect_probe_output(
    probe_rc: int,
    stdout: str,
    stderr: str,
) -> tuple[str, dict[str, Any]]:
    """Parse stdout/rc from `build_fast_reuse_probe_script`."""
    status_line = ""
    inspect_line = ""
    exec_rc: int | None = None
    python_ok: bool | None = None
    python_path_val = ""
    python_attempted = ""

    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if line.startswith("STATUS="):
            status_line = line.split("=", 1)[1].strip()
        elif line.startswith("INSPECT="):
            inspect_line = line.split("=", 1)[1].strip()
        elif line.startswith("EXEC_RC="):
            val = line.split("=", 1)[1].strip()
            if val.lstrip("-").isdigit():
                exec_rc = int(val)
        elif line.startswith("PYTHON_OK="):
            python_ok = line.split("=", 1)[1].strip() == "1"
        elif line.startswith("PYTHON_PATH="):
            python_path_val = line.split("=", 1)[1].strip()
        elif line.startswith("PYTHON_ATTEMPTED="):
            python_attempted = line.split("=", 1)[1].strip()

    if status_line == "UNUSABLE_MISSING":
        return ("missing", {})
    if probe_rc == 124 or status_line == "OBSERVATION_ERROR" or not inspect_line:
        detail = stderr.strip() or stdout.strip() or f"probe exited with rc={probe_rc}"
        return ("error", {"reason": detail})

    parts = inspect_line.split("|")
    if len(parts) < 7:
        return ("error", {"reason": f"malformed docker inspect output: {inspect_line!r}"})

    cid, running_s, image, priv_s, mode, mtype, owner = (p.strip() for p in parts[:7])
    mounts_sha = parts[7].strip() if len(parts) >= 8 else ""
    return (
        "present",
        {
            "container_id": cid,
            "running": running_s.lower() == "true",
            "image": image,
            "privileged": priv_s.lower() == "true",
            "mode": mode,
            "machine_type": mtype,
            "owner": owner,
            "mounts_sha": mounts_sha,
            "exec_ok": exec_rc == 0,
            "python_ok": python_ok,
            "python_path": python_path_val,
            "python_attempted": python_attempted,
        },
    )


def evaluate_fast_reuse(
    probe_rc: int,
    stdout: str,
    stderr: str,
    *,
    expected_image: str,
    expected_mode: ContainerMode,
    expected_privileged: bool,
    expected_machine_type: ChipFamily,
    expected_mounts_sha: str = "",
) -> FastReuseDecision:
    """Apply the fail-closed decision matrix to 1-RTT `docker inspect` fast reuse output."""
    kind, info = _parse_inspect_probe_output(probe_rc, stdout, stderr)
    if kind == "missing":
        return FastReuseDecision(action="create", reason="container does not exist")
    if kind == "error":
        return FastReuseDecision(action="error", reason=str(info.get("reason", "observation error")))

    running = bool(info["running"])
    image = str(info["image"])
    privileged = bool(info["privileged"])
    mode = str(info["mode"])
    machine_type = str(info["machine_type"])
    owner = str(info["owner"])
    mounts_sha = str(info.get("mounts_sha", ""))
    exec_ok = bool(info["exec_ok"])
    cid = str(info["container_id"])

    mismatches: list[str] = []
    if not running:
        mismatches.append("container is stopped (Running=false)")
    if image != expected_image:
        mismatches.append(f"image={image!r} != expected={expected_image!r}")
    if privileged != expected_privileged:
        mismatches.append(f"privileged={privileged} != expected={expected_privileged}")
    if mode and mode != expected_mode:
        mismatches.append(f"mode={mode!r} != expected={expected_mode!r}")
    elif not mode:
        mismatches.append(f"missing com.mindie.mode label (expected {expected_mode!r})")
    if (
        expected_machine_type != "unknown"
        and machine_type
        and machine_type != "unknown"
        and machine_type != expected_machine_type
    ):
        mismatches.append(f"machine_type={machine_type!r} != expected={expected_machine_type!r}")
    if expected_mounts_sha and mounts_sha != expected_mounts_sha:
        mismatches.append(f"mounts_sha={mounts_sha!r} != expected={expected_mounts_sha!r}")
    if running and not exec_ok:
        mismatches.append("container provisioning readiness probe failed (EXEC_RC != 0)")

    if mismatches:
        return FastReuseDecision(
            action="conflict",
            container_id=cid,
            running=running,
            image=image,
            privileged=privileged,
            mode=mode,
            machine_type=machine_type,
            owner=owner,
            exec_ok=exec_ok,
            reason="; ".join(mismatches),
        )

    return FastReuseDecision(
        action="reuse",
        container_id=cid,
        running=running,
        image=image,
        privileged=privileged,
        mode=mode,
        machine_type=machine_type,
        owner=owner,
        exec_ok=exec_ok,
        reason="exact match verified in 1 RTT",
    )


def _require_docker_provisioning(spec: ContainerProvisionSpec) -> None:
    if spec.mode != "docker_exec":
        raise ContainerProvisionError(
            "container_provision_transport_unsupported",
            "Container creation requires docker_exec. Bind an existing SSH container with container bind.",
            exit_code=ExitCode.USAGE_ERROR,
        )


def build_provision_script(
    spec: ContainerProvisionSpec,
    *,
    resolved_image: str,
    owner: str,
    machine_type: ChipFamily,
    container_name: str,
) -> str:
    """Build the offline docker_exec container provisioning script."""
    _require_docker_provisioning(spec)
    host_ccache = spec.ccache_host_dir or f"/var/tmp/mindie-ccache/{owner}"
    host_compile_cache = f"/var/tmp/mindie-compile-cache/{owner}"
    profile_content = render_ascend_env_profile()
    py_snippet = render_remote_python_selector_snippet(spec.framework)

    # Device / privilege flags
    if spec.privileged:
        priv_flags = "--privileged=true"
    else:
        dev_flags = [
            "--device /dev/davinci_manager",
            "--device /dev/devmm_svm",
            "--device /dev/hisi_hdc",
        ]
        if spec.device_ids:
            for dev_id in spec.device_ids:
                dev_flags.append(f"--device /dev/davinci{int(dev_id)}")
        else:
            dev_flags.append("--device /dev/davinci0")
        priv_flags = " ".join(dev_flags)

    validated_mounts = _validate_extra_mounts(spec.extra_mounts)
    mounts_sha = _mounts_digest(validated_mounts)
    extra_mount_lines = ""
    for mnt in validated_mounts:
        extra_mount_lines += f'MOUNT_ARGS="$MOUNT_ARGS -v {mnt}"\n'

    fresh_cache_line = (
        f'rm -rf {shlex.quote(host_compile_cache)}/* 2>/dev/null || true\n'
        if spec.fresh_cache
        else ""
    )

    device_smoke = (
        'docker exec "$CNAME" timeout 15 "$PY_PATH" -c "import torch,torch_npu;print(torch_npu.npu.device_count())" >/dev/null 2>&1 || SMOKE_OK=0\n'
        if spec.device_test else ""
    )

    local_digest = _local_mindie_fingerprint()
    # Check remote /opt/mindie-agent presence & fingerprint parity against coordinator
    mindie_drift_snippet = (
        'REMOTE_MINDIE_STATUS="missing"; REMOTE_MINDIE_DIGEST=""\n'
        'if [ -d /opt/mindie-agent/mindie_agent ]; then\n'
        '  REMOTE_MINDIE_DIGEST=$(python3 -I - <<\'MINDIE_DIG_EOF\' 2>/dev/null || true\n'
        "import hashlib,os\n"
        "h=hashlib.sha256()\n"
        f"for parts in {_OPT_MINDIE_FINGERPRINT_PARTS!r}:\n"
        " r='/'.join(parts); p='/opt/mindie-agent/mindie_agent/'+r; h.update(r.encode()+b'\\0')\n"
        " if os.path.isfile(p): h.update(open(p,'rb').read())\n"
        " h.update(b'\\0')\n"
        "print(h.hexdigest()[:12])\n"
        "MINDIE_DIG_EOF\n"
        "  )\n"
        f'  if [ "$REMOTE_MINDIE_DIGEST" = {shlex.quote(local_digest)} ]; then REMOTE_MINDIE_STATUS="matched"; else REMOTE_MINDIE_STATUS="stale"; fi\n'
        "fi\n"
    )
    script = (
        "#!/bin/sh\n"
        "# MindIE Offline Container Provision (<10 KiB, default docker_exec: 0 sshd, 0 apt/yum)\n"
        "set -eu\n"
        f"CNAME={shlex.quote(container_name)}\n"
        f"IMAGE={shlex.quote(resolved_image)}\n"
        f"OWNER={shlex.quote(owner)}\n"
        f"MODE={shlex.quote(spec.mode)}\n"
        f"CHIP={shlex.quote(machine_type)}\n"
        f"SHM={shlex.quote(spec.shm_size)}\n"
        f"MOUNTS_SHA={shlex.quote(mounts_sha)}\n"
        f"HOST_CCACHE={shlex.quote(host_ccache)}\n"
        f"HOST_CCOMP={shlex.quote(host_compile_cache)}\n"
        'mkdir -p "$HOST_CCACHE" "$HOST_CCOMP"\n'
        'chmod 0755 "$HOST_CCACHE" "$HOST_CCOMP" 2>/dev/null || true\n'
        f"{fresh_cache_line}"
        'MOUNT_ARGS=""\n'
        "for p in /usr/local/Ascend/driver /usr/local/Ascend/firmware /usr/local/dcmi"
        " /usr/local/sbin/npu-smi /usr/local/bin/npu-smi /etc/ascend_install.info"
        " /etc/ascend_driver.conf /etc/ascend_mode /etc/ascend_ub_mode /etc/hccn.conf"
        " /etc/hccl_rootinfo.json /etc/hixlep;"
        ' do [ -e "$p" ] && MOUNT_ARGS="$MOUNT_ARGS -v $p:$p:ro"; done\n'
        '[ -d /opt/mindie-agent/mindie_agent ] && MOUNT_ARGS="$MOUNT_ARGS -v /opt/mindie-agent:/opt/mindie-agent:ro"\n'
        f"{mindie_drift_snippet}"
        f"{extra_mount_lines}"
        # shellcheck: intentional word splitting on MOUNT_ARGS / priv_flags
        'CID=$(docker run --name "$CNAME" --detach --network host --shm-size "$SHM" '
        f"{priv_flags} $MOUNT_ARGS "
        f'-v "$HOST_CCACHE":{DEFAULT_CCACHE_CONTAINER_DIR} '
        f'-v "$HOST_CCOMP":{DEFAULT_COMPILE_CACHE_CONTAINER_DIR} '
        "--label com.mindie.managed=true "
        '--label "com.mindie.mode=$MODE" '
        '--label "com.mindie.owner=$OWNER" '
        '--label "com.mindie.machine_type=$CHIP" '
        '--label "com.mindie.image=$IMAGE" '
        '--label "com.mindie.mounts_sha=$MOUNTS_SHA" '
        '"$IMAGE" tail -f /dev/null)\n'
        'trap \'docker rm -f "$CID" >/dev/null\' 0\n'
        "trap 'exit 1' HUP INT TERM\n"
        # Inject /etc/profile.d/mindie-ascend-env.sh (preserves pip.conf & PIP_INDEX_URL)
        f'docker exec -i "$CNAME" sh -c \'cat > {ASCEND_ENV_PROFILE_PATH} && chmod 0644 {ASCEND_ENV_PROFILE_PATH}\' <<\'MINDIE_ENV_EOF\'\n'
        f"{profile_content}"
        "MINDIE_ENV_EOF\n"
        # Select deterministic <10ms Python without importing torch/torch_npu
        'PY_PATH=$(docker exec -i "$CNAME" python3 -I - <<\'MINDIE_PYSEL_EOF\'\n'
        f"{py_snippet}"
        "MINDIE_PYSEL_EOF\n"
        ")\n"
        # Generate /etc/mindie-pip-constraints.txt via importlib.metadata (zero import torch)
        # and install /usr/local/bin/mindie-agent wrapper when host /opt/mindie-agent is mounted.
        'docker exec -i "$CNAME" "$PY_PATH" -I - <<\'MINDIE_PIP_EOF\'\n'
        "import importlib.metadata as m,os,shlex,sys\n"
        "lines=['# Auto-generated by mindie-agent container create to protect preinstalled Ascend stack']\n"
        "for p in ('torch','torch-npu','triton-ascend','triton'):\n"
        " try: lines.append(f'{p}=={m.version(p)}')\n"
        " except m.PackageNotFoundError: pass\n"
        f"open({PIP_CONSTRAINT_PATH!r},'w',encoding='utf-8').write('\\n'.join(lines)+'\\n')\n"
        "if os.path.isdir('/opt/mindie-agent/mindie_agent') and not os.path.exists('/usr/local/bin/mindie-agent'):\n"
        " os.makedirs('/usr/local/bin',exist_ok=True)\n"
        " shim='#!/bin/sh\\nset -eu\\nexport PYTHONPATH=\"/opt/mindie-agent${PYTHONPATH:+:$PYTHONPATH}\"\\n'+f'exec {shlex.quote(sys.executable)} -B -P -m mindie_agent \"$@\"\\n'\n"
        " open('/usr/local/bin/mindie-agent','w',encoding='utf-8').write(shim)\n"
        " os.chmod('/usr/local/bin/mindie-agent',0o755)\n"
        "MINDIE_PIP_EOF\n"
        # Zero-NPU metadata smoke test (optional controlled device_test only when explicitly requested)
        f'SMOKE_OK=$(docker exec "$CNAME" "$PY_PATH" -I -c '
        "'import importlib.metadata as m,os;"
        "drv=os.path.isdir(\"/usr/local/Ascend/driver\");"
        "pkgs={d.metadata.get(\"Name\",\"\").lower() for d in m.distributions() if d.metadata};"
        "print(1 if (drv or bool(pkgs)) else 0)' 2>/dev/null || echo 0)\n"
        f"{device_smoke}"
        # Stamp the running container ID only after setup has finished.
        f'printf \'%s\\n\' "$CID" | docker exec -i "$CID" sh -c \'cat > {_PROVISION_READY_PATH}\'\n'
        # Emit structured JSON sentinel
        'printf \'%s{"success":true,"container_id":"%s","container_name":"%s","python_path":"%s",'
        '"smoke_verified":%s,"ssh_port":%s,"ccache_dir":"%s","compile_cache_root":"%s",'
        '"pip_constraint_file":"%s","remote_mindie_status":"%s","remote_mindie_digest":"%s"}\\n\' '
        f"'{_JSON_SENTINEL}' \"$CID\" \"$CNAME\" \"$PY_PATH\" "
        '"$([ "$SMOKE_OK" = "1" ] && echo true || echo false)" '
        "null "
        f'"{DEFAULT_CCACHE_CONTAINER_DIR}" "{DEFAULT_COMPILE_CACHE_CONTAINER_DIR}" '
        f'"{PIP_CONSTRAINT_PATH}" "$REMOTE_MINDIE_STATUS" "$REMOTE_MINDIE_DIGEST"\n'
        "trap - 0 HUP INT TERM\n"
    )

    encoded_len = len(script.encode("utf-8"))
    if encoded_len >= PROVISION_SCRIPT_MAX_BYTES:
        raise ContainerProvisionError(
            "provision_script_too_large",
            f"Provision script size {encoded_len} bytes exceeds {PROVISION_SCRIPT_MAX_BYTES} bytes.",
        )
    return script


def _extract_json_sentinel(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith(_JSON_SENTINEL):
            raw = stripped[len(_JSON_SENTINEL) :]
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError as exc:
                record_degraded("container_provision_sentinel_invalid_json", f"{type(exc).__name__}: {exc}")
                return None
    return None


def _resolve_machine_for_container(
    host_alias: str,
    *,
    registry: MachinesRegistry | None,
    machines_path: Path | None,
    config_home: Path | None,
) -> tuple[MachineRecord, MachinesRegistry]:
    reg = (
        registry
        if registry is not None
        else load_machines(path=machines_path, config_home=config_home)
    )
    rec = reg.get(host_alias)
    if rec is None:
        empty_reg = not reg.path.exists() or not reg.machines
        remote_hint = (
            " If you ran this inside `remote_Bash` on a target server, run `mindie-agent container create` "
            "on the local coordinator workstation where `~/.mindie/machines.json` lives instead."
            if empty_reg
            else ""
        )
        raise ContainerProvisionError(
            "MACHINE_NOT_FOUND",
            f"Host alias {host_alias!r} is not registered in {reg.path}.",
            f"Register it first with `mindie-agent host add {host_alias} --host <ip>`.{remote_hint}",
            exit_code=ExitCode.USAGE_ERROR,
        )
    return (rec, reg)


def _persist_binding_honestly(
    alias: str,
    binding: ContainerBinding | None,
    *,
    machines_path: Path | None,
    config_home: Path | None,
) -> tuple[bool, str | None]:
    """Update machines.json under Receipt Honesty: return (receipt_unconfirmed, warning)."""
    try:
        set_container_binding(
            alias,
            binding,
            path=machines_path,
            config_home=config_home,
        )
        return (False, None)
    except Exception as exc:
        return (
            True,
            f"Remote container operation succeeded, but failed to persist machines.json: {exc}",
        )


def _persist_preflight_metadata_honestly(
    alias: str,
    preflight: HostPreflightResult | None,
    *,
    machines_path: Path | None,
    config_home: Path | None,
) -> None:
    """Best-effort persistence of observed preflight CANN/driver/local_images onto MachineRecord."""
    if preflight is None:
        return
    if machines_path is not None and not machines_path.is_file():
        return
    patch: dict[str, Any] = {"driver_ready": preflight.driver_ready}
    if preflight.host_cann is not None:
        patch["cann_version"] = preflight.host_cann
    if preflight.local_images:
        imgs: list[str] = []
        for entry in preflight.local_images:
            ref = entry.reference
            if ref and ref not in imgs and len(imgs) < 32:
                imgs.append(ref)
        if imgs:
            patch["local_images"] = imgs
    try:
        upsert_machine(alias=alias, patch=patch, path=machines_path, config_home=config_home)
    except TimeoutError:
        raise
    except (OSError, LockContentionError, MachinesRegistryError) as exc:
        record_degraded("container_preflight_persist_failed", f"alias={alias}: {exc}")


def provision_container(
    spec: ContainerProvisionSpec,
    *,
    registry: MachinesRegistry | None = None,
    runner: CommandRunner | None = None,
    machines_path: Path | None = None,
    config_home: Path | None = None,
    host_cann: str | None = None,
    timeout_s: float = 120.0,
) -> ContainerProvisionReceipt:
    """[Cohesive-Pipeline] Provision or 1-RTT fast-reuse an Ascend container (default `docker_exec`, offline)."""
    _require_docker_provisioning(spec)
    validated_mounts = _validate_extra_mounts(spec.extra_mounts)
    mounts_sha = _mounts_digest(validated_mounts)
    rec, reg = _resolve_machine_for_container(
        spec.host_alias,
        registry=registry,
        machines_path=machines_path,
        config_home=config_home,
    )
    owner = resolve_owner(spec.owner or None, config_home=config_home)
    container_name = spec.name or default_container_name(owner=owner, config_home=config_home)
    exec_runner = runner if runner is not None else run_remote_sh_via_ssh
    cancel_token = new_cancellation_token()
    effective_path = machines_path if machines_path is not None else reg.path

    preflight: HostPreflightResult | None = None
    effective_chip: ChipFamily = rec.machine_type
    effective_cann: str | None = host_cann if host_cann is not None else rec.cann_version

    # Fast local validation of explicit image refs before touching SSH.
    if spec.image.strip().lower() != "local-latest":
        resolved = resolve_image(
            spec.image,
            host_chip=effective_chip,
            host_cann=effective_cann,
            framework=spec.framework,
        )
    else:
        # `local-latest` requires 1-trip host preflight to fetch local `docker images`.
        pf_rc, pf_out, pf_err = exec_runner(
            rec,
            build_host_preflight_script(),
            min(PREFLIGHT_TIMEOUT_S, timeout_s),
            cancel_token,
        )
        if pf_rc != 0:
            raise ContainerProvisionError(
                "host_preflight_failed",
                f"Host preflight failed on {rec.alias} (rc={pf_rc}): {pf_err or pf_out}",
                "Verify SSH connectivity and Docker daemon status on the target host.",
                exit_code=ExitCode.RUNTIME_ERROR,
            )
        preflight = parse_host_preflight_output(pf_out)
        if preflight.machine_type != "unknown":
            effective_chip = preflight.machine_type
        if preflight.host_cann is not None:
            effective_cann = preflight.host_cann
        resolved = resolve_image(
            "local-latest",
            host_chip=effective_chip,
            host_cann=effective_cann,
            framework=spec.framework,
            local_images=preflight.local_images,
        )

    # 1-RTT Non-Root Fast Reuse Probe (<0.5s typical, <=8s hard budget).
    t_reuse_start = time.perf_counter()
    reuse_rc, reuse_out, reuse_err = exec_runner(
        rec,
        build_fast_reuse_probe_script(container_name, require_provision_ready=True),
        min(FAST_REUSE_TIMEOUT_S, timeout_s),
        cancel_token,
    )
    reuse_elapsed_ms = int(round((time.perf_counter() - t_reuse_start) * 1000.0))
    decision = evaluate_fast_reuse(
        reuse_rc,
        reuse_out,
        reuse_err,
        expected_image=resolved.image,
        expected_mode=spec.mode,
        expected_privileged=spec.privileged,
        expected_machine_type=effective_chip,
        expected_mounts_sha=mounts_sha,
    )

    if decision.action == "error":
        raise ContainerProvisionError(
            "container_observation_error",
            f"Fail-closed abort inspecting container {container_name!r} on {rec.alias}: {decision.reason}",
            "Inspect Docker daemon and SSH access before retrying; never force duplicate creation.",
            exit_code=ExitCode.RUNTIME_ERROR,
        )

    if decision.action == "conflict":
        raise ContainerProvisionError(
            "container_config_conflict",
            (
                f"Existing container {container_name!r} on {rec.alias} conflicts with requested "
                f"configuration: {decision.reason}"
            ),
            f"Run `mindie-agent container remove {rec.alias} --name {container_name}` or pass a different `--name`.",
            exit_code=ExitCode.USAGE_ERROR,
        )

    if decision.action == "reuse":
        reuse_chip: ChipFamily = (
            effective_chip
            if effective_chip != "unknown"
            else (
                decision.machine_type
                if decision.machine_type in ("A2", "A3", "A5", "310P")
                else "unknown"
            )
        )
        python_path = (
            rec.container.python
            if (rec.container is not None and rec.container.name == container_name and rec.container.python)
            else "/usr/bin/python3"
        )
        if spec.bind:
            binding = ContainerBinding(
                mode=spec.mode,
                name=container_name,
                image=resolved.image,
                python=python_path,
                privileged=spec.privileged,
                ssh_port=None,
                container_id=decision.container_id if _HEX64_RE.match(decision.container_id) else None,
            )
            unconfirmed, warning = _persist_binding_honestly(
                rec.alias, binding, machines_path=effective_path, config_home=config_home
            )
        else:
            unconfirmed, warning = (False, None)
        _persist_preflight_metadata_honestly(
            rec.alias, preflight, machines_path=effective_path, config_home=config_home
        )
        return ContainerProvisionReceipt(
            host_alias=rec.alias,
            container_name=container_name,
            container_id=decision.container_id,
            mode=spec.mode,
            image=resolved.image,
            machine_type=reuse_chip,
            reused=True,
            fast_reuse_ms=reuse_elapsed_ms,
            python_path=python_path,
            ssh_port=None,
            ccache_dir=DEFAULT_CCACHE_CONTAINER_DIR,
            compile_cache_root=DEFAULT_COMPILE_CACHE_CONTAINER_DIR,
            pip_constraint_file=PIP_CONSTRAINT_PATH,
            smoke_verified=decision.exec_ok,
            timeout_recovered_after_payload=False,
            receipt_unconfirmed=unconfirmed,
            receipt_warning=warning,
            next=None,
            bound=spec.bind,
        )

    if preflight is None and effective_chip == "unknown":
        pf_rc, pf_out, pf_err = exec_runner(
            rec,
            build_host_preflight_script(),
            min(PREFLIGHT_TIMEOUT_S, timeout_s),
            cancel_token,
        )
        if pf_rc != 0:
            raise ContainerProvisionError(
                "host_preflight_failed",
                f"Host preflight failed on {rec.alias} (rc={pf_rc}): {pf_err or pf_out}",
                "Verify SSH connectivity and Docker daemon status on the target host.",
                exit_code=ExitCode.RUNTIME_ERROR,
            )
        preflight = parse_host_preflight_output(pf_out)
        if preflight.machine_type != "unknown":
            effective_chip = preflight.machine_type
        if preflight.host_cann is not None:
            effective_cann = preflight.host_cann
        # Re-validate image against freshly observed host chip & CANN!
        resolved = resolve_image(
            resolved.image,
            host_chip=effective_chip,
            host_cann=effective_cann,
            framework=spec.framework,
        )

    provision_script = build_provision_script(
        spec,
        resolved_image=resolved.image,
        owner=owner,
        machine_type=effective_chip,
        container_name=container_name,
    )
    prov_rc, prov_out, prov_err = exec_runner(
        rec,
        provision_script,
        timeout_s,
        cancel_token,
    )
    payload = _extract_json_sentinel(prov_out)
    timeout_recovered = False
    if prov_rc == 124 and payload is not None and payload.get("success") is True:
        timeout_recovered = True
    elif prov_rc != 0 or payload is None or payload.get("success") is not True:
        is_uncertain = prov_rc == 124
        cont = project_continuation(
            error_code="container_provision_timeout" if is_uncertain else "container_provision_failed",
            submission_state="uncertain" if is_uncertain else "confirmed",
            resources_released=None if is_uncertain else True,
            host=rec.ssh_host,
            port=rec.ssh_port,
            user=rec.ssh_user,
            container_name=None,
            remediation=(
                f"Container provisioning {'timed out' if is_uncertain else 'failed'} on {rec.alias}: "
                f"{(prov_err or prov_out).strip()[:300]}"
            ),
        )
        raise ContainerProvisionError(
            "container_provision_timeout" if is_uncertain else "container_provision_failed",
            cont.remediation,
            cont.native_escape_cmd,
            exit_code=ExitCode.UNCERTAIN if is_uncertain else ExitCode.RUNTIME_ERROR,
            details={"continuation": cont},
        )

    cid = str(payload.get("container_id", "")).strip()
    python_path = str(payload.get("python_path", "/usr/bin/python3")).strip() or "/usr/bin/python3"
    smoke_verified = bool(payload.get("smoke_verified", False))
    if spec.bind:
        binding = ContainerBinding(
            mode=spec.mode,
            name=container_name,
            image=resolved.image,
            python=python_path,
            privileged=spec.privileged,
            ssh_port=None,
            container_id=cid if _HEX64_RE.match(cid) else None,
        )
        unconfirmed, warning = _persist_binding_honestly(
            rec.alias, binding, machines_path=effective_path, config_home=config_home
        )
    else:
        unconfirmed, warning = (False, None)
    remote_mindie_status = str(payload.get("remote_mindie_status", "")).strip()
    remote_mindie_digest = str(payload.get("remote_mindie_digest", "")).strip()
    drift_warn: str | None = None
    if remote_mindie_status == "missing":
        drift_warn = (
            f"/opt/mindie-agent is missing on {rec.alias}; container {container_name} lacks mounted "
            "mindie-agent CLI and kernel templates. Sync /opt/mindie-agent to enable them."
        )
    elif remote_mindie_status == "stale":
        local_digest = _local_mindie_fingerprint()
        drift_warn = (
            f"/opt/mindie-agent on {rec.alias} (digest={remote_mindie_digest or 'unknown'}) differs from "
            f"coordinator (digest={local_digest}); sync /opt/mindie-agent so container guides/templates match."
        )
    if drift_warn:
        warning = f"{warning}; {drift_warn}" if warning else drift_warn
    _persist_preflight_metadata_honestly(
        rec.alias, preflight, machines_path=effective_path, config_home=config_home
    )
    return ContainerProvisionReceipt(
        host_alias=rec.alias,
        container_name=container_name,
        container_id=cid,
        mode=spec.mode,
        image=resolved.image,
        machine_type=effective_chip,
        reused=False,
        fast_reuse_ms=None,
        python_path=python_path,
        ssh_port=None,
        ccache_dir=str(payload.get("ccache_dir", DEFAULT_CCACHE_CONTAINER_DIR)),
        compile_cache_root=str(payload.get("compile_cache_root", DEFAULT_COMPILE_CACHE_CONTAINER_DIR)),
        pip_constraint_file=str(payload.get("pip_constraint_file", PIP_CONSTRAINT_PATH)),
        smoke_verified=smoke_verified,
        timeout_recovered_after_payload=timeout_recovered,
        receipt_unconfirmed=unconfirmed,
        receipt_warning=warning,
        next=None,
        bound=spec.bind,
    )


def list_containers(
    host_alias: str,
    *,
    registry: MachinesRegistry,
    runner: CommandRunner | None = None,
    timeout_s: float = FAST_REUSE_TIMEOUT_S,
) -> tuple[RunningContainer, ...]:
    """List the running Docker containers in the host namespace."""
    rec, _ = _resolve_machine_for_container(
        host_alias, registry=registry, machines_path=None, config_home=None,
    )
    exec_runner = runner or run_remote_sh_via_ssh
    try:
        rc, out, err = exec_runner(rec, f"exec {DOCKER_PS_COMMAND}\n", timeout_s, new_cancellation_token())
        if rc:
            raise ContainerProvisionError(
                "container_list_failed", f"Docker inventory command exited with code {rc}: {err.strip()}",
                details={"exit_status": rc, "stderr": err},
            )
        return parse_docker_ps(out)
    except TimeoutError as exc:
        raise ContainerProvisionError("container_list_failed", str(exc), "",
                                      exit_code=ExitCode.RUNTIME_ERROR) from exc
    except (OSError, ValueError, RemoteError) as exc:
        raise ContainerProvisionError("container_list_failed", str(exc), "",
                                      exit_code=ExitCode.RUNTIME_ERROR) from exc


def inspect_container(
    host_alias: str | MachineRecord,
    *,
    container_name: str | None = None,
    registry: MachinesRegistry | None = None,
    runner: CommandRunner | None = None,
    machines_path: Path | None = None,
    config_home: Path | None = None,
    timeout_s: float = FAST_REUSE_TIMEOUT_S,
) -> ContainerInspectResult:
    """Read-only 1-RTT non-root `docker inspect` verification of a remote container."""
    if isinstance(host_alias, MachineRecord):
        rec = host_alias
    else:
        rec, _ = _resolve_machine_for_container(
            host_alias, registry=registry, machines_path=machines_path, config_home=config_home,
        )
    target_name = container_name or (rec.container.name if rec.container is not None else None)
    if not target_name:
        raise ContainerProvisionError(
            "container_not_bound",
            f"No container bound for {rec.alias} and no `--name` was provided.",
            f"Pass `--name <container>` or create one with `mindie-agent container create {rec.alias}`.",
            exit_code=ExitCode.USAGE_ERROR,
        )
    exec_runner = runner if runner is not None else run_remote_sh_via_ssh
    rc, out, err = exec_runner(
        rec,
        build_fast_reuse_probe_script(target_name),
        timeout_s,
        new_cancellation_token(),
    )
    kind, info = _parse_inspect_probe_output(rc, out, err)
    if kind == "error":
        raise ContainerProvisionError(
            "container_observation_error",
            f"Failed to inspect container {target_name!r} on {rec.alias}: {info.get('reason')}",
            exit_code=ExitCode.RUNTIME_ERROR,
        )
    if kind == "missing":
        return ContainerInspectResult(
            host_alias=rec.alias,
            container_name=target_name,
            exists=False,
            container_id="",
            running=False,
            image="",
            privileged=False,
            mode="",
            machine_type="",
            owner="",
            exec_ok=False,
        )
    return ContainerInspectResult(
        host_alias=rec.alias,
        container_name=target_name,
        exists=True,
        container_id=str(info["container_id"]),
        running=bool(info["running"]),
        image=str(info["image"]),
        privileged=bool(info["privileged"]),
        mode=str(info["mode"]),
        machine_type=str(info["machine_type"]),
        owner=str(info["owner"]),
        exec_ok=bool(info["exec_ok"]),
    )


def bind_container(
    host_alias: str,
    container_name: str,
    *,
    mode: ContainerMode = "docker_exec",
    ssh_port: int | None = None,
    python_path: str | None = None,
    registry: MachinesRegistry | None = None,
    runner: CommandRunner | None = None,
    machines_path: Path | None = None,
    config_home: Path | None = None,
    timeout_s: float = FAST_REUSE_TIMEOUT_S,
) -> ContainerProvisionReceipt:
    """Verify an existing running container (docker exec + Python) in 1 RTT before binding to `machines.json`."""
    rec, reg = _resolve_machine_for_container(
        host_alias, registry=registry, machines_path=machines_path, config_home=config_home
    )
    if mode == "ssh" and (ssh_port is None or not (1 <= int(ssh_port) <= 65535)):
        raise ContainerProvisionError(
            "invalid_compat_sshd_port",
            f"Container bind with mode='ssh' requires a valid --ssh-port (got {ssh_port!r}).",
            "Pass `--mode ssh --ssh-port <1..65535>` or use `--mode docker_exec`.",
            exit_code=ExitCode.USAGE_ERROR,
        )

    active_runner = run_remote_sh_via_ssh if runner is None else runner
    probe_script = build_fast_reuse_probe_script(
        container_name,
        probe_python=True,
        python_path=python_path,
    )
    rc, stdout, stderr = active_runner(rec, probe_script, timeout_s, new_cancellation_token())
    kind, info = _parse_inspect_probe_output(rc, stdout, stderr)
    if kind == "error":
        raise ContainerProvisionError(
            "container_inspect_failed",
            f"Failed to probe container {container_name!r} on {rec.alias}: {info.get('reason', 'unknown error')}",
            f"Verify SSH access and `docker ps` on {rec.alias} before binding.",
            exit_code=ExitCode.RUNTIME_ERROR,
        )
    if kind == "missing" or not bool(info.get("running")):
        raise ContainerProvisionError(
            "container_not_running",
            f"Container {container_name!r} on {rec.alias} does not exist or is not running.",
            f"Start it first or create a managed container with `mindie-agent container create {rec.alias}`.",
            exit_code=ExitCode.USAGE_ERROR,
        )
    exec_ok = bool(info.get("exec_ok"))
    if mode == "docker_exec" and not exec_ok:
        raise ContainerProvisionError(
            "container_exec_failed",
            f"`docker exec` failed for container {container_name!r} on {rec.alias}; refusing to persist broken binding.",
            f"Verify `docker exec {container_name} true` succeeds on {rec.alias} (check permissions/runtime).",
            exit_code=ExitCode.PRECONDITION_DENIED,
        )
    probed_python_ok = bool(info.get("python_ok"))
    probed_python_path = str(info.get("python_path") or "").strip()
    if not probed_python_ok or not probed_python_path:
        attempted = str(info.get("python_attempted") or python_path or "auto")
        raise ContainerProvisionError(
            "container_python_not_found",
            f"No working Python interpreter found inside container {container_name!r} on {rec.alias} "
            f"(attempted: {attempted}); refusing to persist blind binding.",
            f"Verify Python inside {container_name!r} and pass `--python /path/to/python3`.",
            exit_code=ExitCode.USAGE_ERROR,
        )

    eff_python = probed_python_path
    inspected_cid = str(info.get("container_id") or "")
    inspected_image = str(info.get("image") or "")
    inspected_privileged = bool(info.get("privileged"))
    inspected_mtype = str(info.get("machine_type") or "")

    binding = ContainerBinding(
        mode=mode,
        name=container_name,
        image=inspected_image or "unknown:bound",
        python=eff_python,
        privileged=inspected_privileged,
        ssh_port=ssh_port if mode == "ssh" else None,
        container_id=inspected_cid if _HEX64_RE.match(inspected_cid) else None,
    )
    effective_path = machines_path if machines_path is not None else reg.path
    unconfirmed, warning = _persist_binding_honestly(
        rec.alias, binding, machines_path=effective_path, config_home=config_home
    )
    chip: ChipFamily = (
        rec.machine_type
        if rec.machine_type != "unknown"
        else (
            cast(ChipFamily, inspected_mtype)
            if inspected_mtype in ("A2", "A3", "A5", "310P")
            else "unknown"
        )
    )
    return ContainerProvisionReceipt(
        host_alias=rec.alias,
        container_name=container_name,
        container_id=inspected_cid,
        mode=mode,
        image=binding.image,
        machine_type=chip,
        reused=True,
        fast_reuse_ms=None,
        python_path=eff_python,
        ssh_port=binding.ssh_port,
        ccache_dir=DEFAULT_CCACHE_CONTAINER_DIR,
        compile_cache_root=DEFAULT_COMPILE_CACHE_CONTAINER_DIR,
        pip_constraint_file=PIP_CONSTRAINT_PATH,
        smoke_verified=exec_ok,
        receipt_unconfirmed=unconfirmed,
        receipt_warning=warning,
    )


def remove_container(
    host_alias: str,
    *,
    container_name: str | None = None,
    registry: MachinesRegistry | None = None,
    runner: CommandRunner | None = None,
    machines_path: Path | None = None,
    config_home: Path | None = None,
    timeout_s: float = 30.0,
) -> ContainerRemoveReceipt:
    """Remove a container via `docker rm -f` and clear `machines.json` under Receipt Honesty."""
    rec, reg = _resolve_machine_for_container(
        host_alias, registry=registry, machines_path=machines_path, config_home=config_home
    )
    target_name = container_name or (rec.container.name if rec.container is not None else None)
    if not target_name:
        raise ContainerProvisionError(
            "container_not_bound",
            f"No container bound for {rec.alias} and no `--name` was provided.",
            exit_code=ExitCode.USAGE_ERROR,
        )

    exec_runner = runner if runner is not None else run_remote_sh_via_ssh
    rm_script = f"#!/bin/sh\ndocker rm -f {shlex.quote(target_name)}\n"
    rc, out, err = exec_runner(rec, rm_script, timeout_s, new_cancellation_token())
    if rc != 0:
        raise ContainerProvisionError(
            "container_remove_failed",
            f"Failed to remove container {target_name!r} on {rec.alias}: {(err or out).strip()}",
            exit_code=ExitCode.RUNTIME_ERROR,
        )

    should_clear = rec.container is not None and rec.container.name == target_name
    unconfirmed = False
    warning: str | None = None
    binding_cleared = False
    if should_clear:
        effective_path = machines_path if machines_path is not None else reg.path
        unconfirmed, warning = _persist_binding_honestly(
            rec.alias, None, machines_path=effective_path, config_home=config_home
        )
        binding_cleared = not unconfirmed

    return ContainerRemoveReceipt(
        host_alias=rec.alias,
        container_name=target_name,
        removed=True,
        binding_cleared=binding_cleared,
        receipt_unconfirmed=unconfirmed,
        receipt_warning=warning,
    )


def unbind_container(
    host_alias: str,
    *,
    registry: MachinesRegistry | None = None,
    machines_path: Path | None = None,
    config_home: Path | None = None,
) -> ContainerRemoveReceipt:
    """Clear the default container binding in `machines.json` without touching any remote container."""
    rec, reg = _resolve_machine_for_container(
        host_alias, registry=registry, machines_path=machines_path, config_home=config_home
    )
    previous = rec.container.name if rec.container is not None else ""
    if rec.container is None:
        return ContainerRemoveReceipt(
            host_alias=rec.alias,
            container_name="",
            removed=False,
            binding_cleared=False,
            receipt_unconfirmed=False,
            receipt_warning=None,
        )
    effective_path = machines_path if machines_path is not None else reg.path
    unconfirmed, warning = _persist_binding_honestly(
        rec.alias, None, machines_path=effective_path, config_home=config_home
    )
    return ContainerRemoveReceipt(
        host_alias=rec.alias,
        container_name=previous,
        removed=False,
        binding_cleared=not unconfirmed,
        receipt_unconfirmed=unconfirmed,
        receipt_warning=warning,
    )


def _wrap_in_container_if_needed(
    machine: MachineRecord,
    inner_script: str,
    target_mode: Literal["container", "host"],
) -> str:
    if target_mode == "container" and machine.container is not None:
        cname = shlex.quote(machine.container.name)
        return (
            "#!/bin/sh\n"
            f"docker exec -i {cname} sh -s <<'MINDIE_MESH_EOF'\n"
            f"{inner_script}\n"
            "MINDIE_MESH_EOF\n"
        )
    return "#!/bin/sh\n" + inner_script + "\n"


def _build_mesh_round1_script(
    machine: MachineRecord,
    target_mode: Literal["container", "host"],
) -> str:
    default_port = (
        machine.container.ssh_port
        if (target_mode == "container" and machine.container is not None and machine.container.ssh_port)
        else machine.ssh_port
    )
    inner = (
        "set -eu\n"
        "umask 077\n"
        "mkdir -p ~/.ssh && chmod 700 ~/.ssh\n"
        'if [ ! -f ~/.ssh/id_ed25519 ]; then ssh-keygen -q -t ed25519 -N "" -f ~/.ssh/id_ed25519; fi\n'
        'printf "PUBKEY=%s\\n" "$(cat ~/.ssh/id_ed25519.pub)"\n'
        f'printf "SSH_HOST=%s\\n" {shlex.quote(machine.ssh_host)}\n'
        f'printf "SSH_PORT=%s\\n" {shlex.quote(str(default_port))}\n'
    )
    return _wrap_in_container_if_needed(machine, inner, target_mode)


def _build_mesh_round2_script(
    machine: MachineRecord,
    peers: Sequence[tuple[str, str, int]],
    target_mode: Literal["container", "host"],
) -> str:
    """Build Round-2 peer key installation + ssh-keyscan script reusing INSTALL_PUBLIC_KEY_SH."""
    lines = ["set -eu", "umask 077", "mkdir -p ~/.ssh && chmod 700 ~/.ssh", "touch ~/.ssh/known_hosts"]
    for peer_pub, peer_host, peer_port in peers:
        lines.append(f"PUB={shlex.quote(peer_pub)}")
        lines.append(INSTALL_PUBLIC_KEY_SH)
        lines.append(
            f"SCAN=$(ssh-keyscan -T 5 -p {int(peer_port)} -- {shlex.quote(peer_host)} 2>/dev/null || true)"
        )
        lines.append(
            'if [ -n "$SCAN" ]; then printf "%s\\n" "$SCAN" | while IFS= read -r kline; do '
            'grep -qxF "$kline" ~/.ssh/known_hosts 2>/dev/null || printf "%s\\n" "$kline" >> ~/.ssh/known_hosts; '
            "done; fi"
        )
    lines.append(f'printf "MESH_PEERS_INSTALLED=%s\\n" {len(peers)}')
    return _wrap_in_container_if_needed(machine, "\n".join(lines), target_mode)


def _parse_mesh_round1_output(
    out: str,
    fallback_host: str,
) -> tuple[str, str, int] | None:
    pub = ""
    ssh_host = ""
    ssh_port = 22
    for line in out.splitlines():
        if line.startswith("PUBKEY="):
            pub = line.split("=", 1)[1].strip()
        elif line.startswith("SSH_HOST="):
            ssh_host = line.split("=", 1)[1].strip()
        elif line.startswith("SSH_PORT="):
            val = line.split("=", 1)[1].strip()
            if val.isdigit():
                ssh_port = int(val)
    if not pub:
        return None
    return (pub, ssh_host or fallback_host, ssh_port)


def setup_host_mesh(
    aliases: Sequence[str],
    *,
    target_mode: Literal["container", "host"] = "container",
    registry: MachinesRegistry | None = None,
    runner: CommandRunner | None = None,
    machines_path: Path | None = None,
    config_home: Path | None = None,
    timeout_s: float = 30.0,
) -> HostMeshResult:
    """Establish N-node SSH trust in strictly 2 parallel RTT rounds with honest partial-failure reporting."""
    unique_aliases = tuple(dict.fromkeys(a.strip() for a in aliases if a.strip()))
    if len(unique_aliases) < 2:
        raise ContainerProvisionError(
            "mesh_requires_two_hosts",
            f"host mesh requires at least 2 distinct aliases (got {len(unique_aliases)}).",
            "Pass two or more registered aliases: `mindie-agent host mesh <a1> <a2> [a3 ...]`.",
            exit_code=ExitCode.USAGE_ERROR,
        )

    reg = (
        registry
        if registry is not None
        else load_machines(path=machines_path, config_home=config_home)
    )
    records: list[MachineRecord] = []
    missing: list[str] = []
    for alias in unique_aliases:
        rec = reg.get(alias)
        if rec is None:
            missing.append(alias)
        else:
            records.append(rec)
    if missing:
        raise ContainerProvisionError(
            "MACHINE_NOT_FOUND",
            f"host mesh alias(es) not registered in {reg.path}: {', '.join(missing)}.",
            "Register missing hosts first with `mindie-agent host add`.",
            exit_code=ExitCode.USAGE_ERROR,
        )

    exec_runner = runner if runner is not None else run_remote_sh_via_ssh
    cancel_token = new_cancellation_token()
    max_workers = min(MESH_MAX_CONCURRENCY, len(records))

    # Round 1 (1 parallel RTT): ensure ed25519 keypair + collect public keys & endpoints.
    round1_pub: dict[str, tuple[str, str, int]] = {}
    round1_err: dict[str, str] = {}

    def _run_r1(rec: MachineRecord) -> tuple[str, int, str, str]:
        script = _build_mesh_round1_script(rec, target_mode)
        rc, out, err = exec_runner(rec, script, timeout_s, cancel_token)
        return (rec.alias, rc, out, err)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for alias, rc, out, err in pool.map(_run_r1, records):
            if rc != 0:
                round1_err[alias] = (err or out).strip() or f"round1 exited rc={rc}"
                continue
            rec = reg.get(alias)
            parsed = _parse_mesh_round1_output(out, rec.ssh_host if rec else alias)
            if parsed is None:
                round1_err[alias] = "round1 did not return a public key"
            else:
                round1_pub[alias] = parsed

    # Round 2 (1 parallel RTT): concurrently distribute N-1 peer pubkeys + known_hosts to each node.
    round2_ok_map: dict[str, int] = {}
    round2_err: dict[str, str] = {}

    r2_targets = [rec for rec in records if rec.alias in round1_pub]

    def _run_r2(rec: MachineRecord) -> tuple[str, int, int, str, str]:
        peers = [
            info
            for peer_alias, info in round1_pub.items()
            if peer_alias != rec.alias
        ]
        if not peers:
            return (rec.alias, 1, 0, "", "no peer public keys available from Round 1")
        script = _build_mesh_round2_script(rec, peers, target_mode)
        rc, out, err = exec_runner(rec, script, timeout_s, cancel_token)
        return (rec.alias, rc, len(peers), out, err)

    if r2_targets:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(MESH_MAX_CONCURRENCY, len(r2_targets))) as pool:
            for alias, rc, peer_cnt, out, err in pool.map(_run_r2, r2_targets):
                if rc == 0:
                    round2_ok_map[alias] = peer_cnt
                else:
                    round2_err[alias] = (err or out).strip() or f"round2 exited rc={rc}"

    node_results: list[HostMeshNodeResult] = []
    retryable: list[str] = []
    for rec in records:
        r1_ok = rec.alias in round1_pub
        r2_ok = rec.alias in round2_ok_map
        err_msg = round1_err.get(rec.alias) or round2_err.get(rec.alias)
        if not (r1_ok and r2_ok):
            retryable.append(rec.alias)
        node_results.append(
            HostMeshNodeResult(
                alias=rec.alias,
                round1_ok=r1_ok,
                round2_ok=r2_ok,
                public_key_present=r1_ok,
                peers_installed=round2_ok_map.get(rec.alias, 0),
                error=err_msg,
            )
        )

    all_ok = len(retryable) == 0
    return HostMeshResult(
        ok=all_ok,
        rounds=2 if r2_targets else 1,
        mode=target_mode,
        nodes=tuple(node_results),
        retryable_aliases=tuple(retryable),
    )
