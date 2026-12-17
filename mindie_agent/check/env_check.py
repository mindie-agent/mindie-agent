# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-NPU Ascend runtime environment preflight validator (`check env`).

[Role] Enforce the 4 high-signal `vllm-ascend` environment conflict rules, optional
read-only `/proc/<pid>/{environ,maps}` inspection, read-only `/dev/shm/hccl*` inspection, and
single-round remote in-place execution.
[Invariants]
- Strictly zero `torch` / `torch_npu` imports and zero NPU device context creation.
- `deletion_authorized` is permanently `False` (read-only SHM inspection only).
- Framework registry `ENV_VALIDATORS` contains only verified `vllm-ascend` in v0.2.0
  (zero dead uncalled validators per NG-17).
- Always precedes `except OSError:` with `except TimeoutError: raise`.
[Timeouts & Locks] Pure memory evaluation <1 ms; environ capped at 256 KiB, maps at 4 MiB.
[Side-Effect Policy] Strictly read-only.
"""

from __future__ import annotations

import importlib.util
import inspect
import ipaddress
import json
import os
import posixpath
import re
import shlex
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Literal, TypeGuard, cast

from mindie_agent.check.api import (
    CommCheckReport,
    CommObservation,
    EnvCheckReport,
    HostEnvProbe,
    InstalledPackageInfo,
    NetworkEndpointProbe,
    NetworkEndpointRole,
    NetworkEndpointStatus,
    NetworkProbeReport,
    PreflightIssue,
    StackInventory,
    StaleShmEntry,
)
from mindie_agent.check.hccl_shm import (
    DEFAULT_MAX_SHM_ENTRIES,
    DEFAULT_SHM_DIR,
    DEFAULT_STALE_AFTER_SEC,
    HcclShmScanError,
    inspect_stale_hccl_shm,
)
from mindie_agent.contracts.ascend_env import is_loopback_value, is_truthy
from mindie_agent.core.ascend_env import (
    ALLOWED_REMOTE_ENV_EXACT as ALLOWED_REMOTE_ENV_EXACT,
)
from mindie_agent.core.ascend_env import (
    ALLOWED_REMOTE_ENV_PREFIXES as ALLOWED_REMOTE_ENV_PREFIXES,
)
from mindie_agent.core.ascend_env import (
    SECRET_ENV_KEY_RE as SECRET_ENV_KEY_RE,
)
from mindie_agent.core.ascend_env import (
    decode_proc_environ,
    match_davinci_device,
    parse_visible_devices,
)
from mindie_agent.core.ascend_env import (
    filter_allowed_env as filter_allowed_env,
)
from mindie_agent.core.outcome import PreconditionError

__all__ = (
    "ALLOWED_REMOTE_ENV_EXACT",
    "ALLOWED_REMOTE_ENV_PREFIXES",
    "ENV_VALIDATORS",
    "MAX_PROC_ENVIRON_BYTES",
    "SECRET_ENV_KEY_RE",
    "EnvValidatorFn",
    "RemoteEnvRunner",
    "build_remote_env_script",
    "check_comm",
    "check_env",
    "filter_allowed_env",
    "read_proc_environ",
    "validate_vllm_ascend_runtime_env",
)

MAX_PROC_ENVIRON_BYTES: int = 256 * 1024

_CHECK_REMOTE_ENV_EXACT: frozenset[str] = ALLOWED_REMOTE_ENV_EXACT | frozenset(
    {"FLA_NPU_OPP_PATH", "HF_ENDPOINT"}
)

_FALSY = frozenset({"0", "false", "no", "off", "none"})
_SOCKET_IFNAME_KEYS: tuple[str, ...] = (
    "HCCL_SOCKET_IFNAME",
    "GLOO_SOCKET_IFNAME",
    "TP_SOCKET_IFNAME",
)
_LOOPBACK_CHECK_KEYS: tuple[str, ...] = (
    "HCCL_SOCKET_IFNAME",
    "GLOO_SOCKET_IFNAME",
    "TP_SOCKET_IFNAME",
    "HCCL_IF_IP",
    "VLLM_HOST_IP",
)

EnvValidatorFn = Callable[..., tuple[tuple[PreflightIssue, ...], tuple[tuple[str, str], ...]]]
RemoteEnvRunner = Callable[[str, str, dict[str, Any]], Mapping[str, Any]]


def _norm(value: str | None) -> str:
    return (value or "").strip()


def _parse_alloc_conf(raw: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in raw.split(","):
        token = item.strip()
        if not token or ":" not in token:
            continue
        k, v = token.split(":", 1)
        key = k.strip().lower()
        val = v.strip().lower()
        if key:
            parsed[key] = val
    return parsed


def _check_rule1_aclgraph_blocking(
    env: Mapping[str, str],
    *,
    enforce_eager: bool,
    issues: list[PreflightIssue],
    recommended: dict[str, str],
) -> None:
    eager_active = enforce_eager or is_truthy(env.get("VLLM_ENFORCE_EAGER"))
    cudagraph_mode = _norm(env.get("VLLM_CUDAGRAPH_MODE")).upper()
    cudagraph_disabled = cudagraph_mode in {"NONE", "0", "FALSE"}
    alt_graph_enabled = any(
        is_truthy(env.get(k))
        for k in (
            "VLLM_USE_TORCHAIR",
            "VLLM_ASCEND_ENABLE_TORCHAIR",
            "VLLM_ASCEND_ENABLE_XLITE",
            "VLLM_ENABLE_NPUGRAPH_EX",
            "VLLM_ASCEND_ENABLE_NPUGRAPH_EX",
        )
    )
    graph_mode_active = (not eager_active and not cudagraph_disabled) or alt_graph_enabled

    launch_blocking = _norm(env.get("ASCEND_LAUNCH_BLOCKING")).lower()
    if graph_mode_active and launch_blocking in {"1", "true", "yes"}:
        issues.append(
            PreflightIssue(
                code="aclgraph_launch_blocking_conflict",
                severity="error",
                detail=(
                    f"ASCEND_LAUNCH_BLOCKING={env.get('ASCEND_LAUNCH_BLOCKING')} conflicts "
                    "with ACLGraph/TorchAir graph capture mode."
                ),
                remediation=(
                    "Set ASCEND_LAUNCH_BLOCKING=0 when graph mode is enabled, "
                    "or pass --enforce-eager for synchronous debugging."
                ),
                env_keys=("ASCEND_LAUNCH_BLOCKING",),
            )
        )
        recommended["ASCEND_LAUNCH_BLOCKING"] = "0"

    dump_ge = _norm(env.get("DUMP_GE_GRAPH"))
    global_log_level = _norm(env.get("ASCEND_GLOBAL_LOG_LEVEL"))
    debug_keys: list[str] = []
    if dump_ge in {"1", "2", "3"}:
        debug_keys.append("DUMP_GE_GRAPH")
        recommended["DUMP_GE_GRAPH"] = "0"
    if global_log_level in {"0", "1"}:
        debug_keys.append("ASCEND_GLOBAL_LOG_LEVEL")
        recommended["ASCEND_GLOBAL_LOG_LEVEL"] = "3"
    if debug_keys:
        issues.append(
            PreflightIssue(
                code="aclgraph_launch_blocking_conflict",
                severity="warning",
                detail=(
                    f"Verbose CANN/GE debug flags ({', '.join(debug_keys)}) are active "
                    "and will severely degrade runtime latency and graph capture speed."
                ),
                remediation=(
                    "Unset DUMP_GE_GRAPH (or set 0) and set ASCEND_GLOBAL_LOG_LEVEL=3 "
                    "outside targeted fault collection."
                ),
                env_keys=tuple(debug_keys),
            )
        )


def _posix_abs_parts(raw: str) -> tuple[str, ...] | None:
    stripped = raw.strip()
    if not stripped.startswith("/") or ":" in stripped or "\x00" in stripped:
        return None
    normalized = posixpath.normpath(stripped)
    if not normalized.startswith("/"):
        return None
    return tuple(part for part in normalized.split("/") if part)


def _is_self_loaded_custom_opp_vendor(vendor: str, env: Mapping[str, str]) -> bool:
    """Return True for self-loaded wheel OPP vendors that load libcust_opapi.so by path.

    `fla_npu` installs `fla_npu_opp_env.pth`, which injects its wheel vendor dir into
    `ASCEND_CUSTOM_OPP_PATH` (and sets `FLA_NPU_OPP_PATH`) on every Python startup,
    while `fla_npu` explicitly loads `<vendor>/op_api/lib/libcust_opapi.so` via
    absolute-path `ctypes.CDLL` rather than `LD_LIBRARY_PATH`.
    """
    vendor_parts = _posix_abs_parts(vendor)
    if not vendor_parts:
        return False

    fla_opp_parts = _posix_abs_parts(env.get("FLA_NPU_OPP_PATH", ""))
    if (
        fla_opp_parts
        and len(vendor_parts) == len(fla_opp_parts) + 2
        and vendor_parts[: len(fla_opp_parts)] == fla_opp_parts
        and vendor_parts[-2] == "vendors"
    ):
        return True

    return len(vendor_parts) >= 4 and vendor_parts[-4:-1] == ("fla_npu", "opp", "vendors")


def _check_rule2_custom_ops_lib_path(
    env: Mapping[str, str],
    *,
    enable_custom_ops: bool,
    mapped_op_api_dirs: tuple[str, ...],
    issues: list[PreflightIssue],
    recommended: dict[str, str],
) -> None:
    if is_truthy(env.get("VLLM_BATCH_INVARIANT")):
        return

    opp_raw = _norm(env.get("ASCEND_CUSTOM_OPP_PATH"))
    compile_custom = is_truthy(env.get("COMPILE_CUSTOM_KERNELS"))
    custom_ops_active = enable_custom_ops or bool(opp_raw) or compile_custom
    if not custom_ops_active:
        return

    if not opp_raw:
        issues.append(
            PreflightIssue(
                code="missing_custom_op_library_path",
                severity="error",
                detail=(
                    "Custom AscendC operators are enabled, but ASCEND_CUSTOM_OPP_PATH "
                    "is unset or empty."
                ),
                remediation=(
                    "Set ASCEND_CUSTOM_OPP_PATH=<vendor_dir> and prepend "
                    "<vendor_dir>/op_api/lib to LD_LIBRARY_PATH."
                ),
                env_keys=("ASCEND_CUSTOM_OPP_PATH", "LD_LIBRARY_PATH"),
            )
        )
        recommended["ASCEND_CUSTOM_OPP_PATH"] = "<vendor_dir>"
        recommended["LD_LIBRARY_PATH"] = "<vendor_dir>/op_api/lib:${LD_LIBRARY_PATH}"
        return

    ld_parts = {
        part.rstrip("/")
        for part in _norm(env.get("LD_LIBRARY_PATH")).split(":")
        if part.strip()
    }
    # A process may have loaded the vendor API by absolute path, outside the
    # dynamic linker's search path. Only credit that exact vendor for this PID.
    ld_parts.update(mapped_op_api_dirs)
    vendor_dirs = [part.rstrip("/") for part in opp_raw.split(":") if part.strip()]
    missing_lib_dirs = [
        f"{vendor}/op_api/lib"
        for vendor in vendor_dirs
        if f"{vendor}/op_api/lib" not in ld_parts
        and not _is_self_loaded_custom_opp_vendor(vendor, env)
    ]
    if missing_lib_dirs:
        joined = ":".join(missing_lib_dirs)
        existing_ld = _norm(env.get("LD_LIBRARY_PATH"))
        rec_ld = f"{joined}:{existing_ld}" if existing_ld else joined
        issues.append(
            PreflightIssue(
                code="missing_custom_op_library_path",
                severity="error",
                detail=(
                    f"ASCEND_CUSTOM_OPP_PATH is set, but {joined} is missing from "
                    "LD_LIBRARY_PATH."
                ),
                remediation=f"Export LD_LIBRARY_PATH={rec_ld}",
                env_keys=("ASCEND_CUSTOM_OPP_PATH", "LD_LIBRARY_PATH"),
            )
        )
        recommended["LD_LIBRARY_PATH"] = rec_ld


def _check_rule3_multinode_socket(
    env: Mapping[str, str],
    *,
    multi_node: bool,
    issues: list[PreflightIssue],
    recommended: dict[str, str],
) -> None:
    loopback_keys = [
        k for k in _LOOPBACK_CHECK_KEYS
        if (multi_node or k != "VLLM_HOST_IP") and is_loopback_value(_norm(env.get(k)))
    ]
    if loopback_keys:
        details = ", ".join(f"{k}={env.get(k)}" for k in loopback_keys)
        issues.append(
            PreflightIssue(
                code="multinode_socket_ifname_mismatch",
                severity="error",
                detail=f"Loopback interface/address detected in distributed env: {details}.",
                remediation=(
                    "Bind HCCL/GLOO/TP socket env vars to the routable cluster NIC "
                    "(e.g. eth0 / bond0) instead of loopback."
                ),
                env_keys=tuple(loopback_keys),
            )
        )

    present_ifnames = {k: _norm(env.get(k)) for k in _SOCKET_IFNAME_KEYS if _norm(env.get(k))}
    mismatched = len(set(present_ifnames.values())) > 1
    candidates = (present_ifnames.get(key) for key in _SOCKET_IFNAME_KEYS)
    canonical = next((name for name in candidates if name and not is_loopback_value(name)), "<non-loopback-nic>")
    if mismatched:
        summary = ", ".join(f"{k}={v}" for k, v in present_ifnames.items())
        issues.append(
            PreflightIssue(
                code="multinode_socket_ifname_mismatch",
                severity="error",
                detail=f"Inconsistent distributed socket interface names: {summary}.",
                remediation=(
                    f"Align HCCL_SOCKET_IFNAME, GLOO_SOCKET_IFNAME, and TP_SOCKET_IFNAME "
                    f"to the same NIC (e.g. {canonical})."
                ),
                env_keys=tuple(present_ifnames.keys()),
            )
        )
    if mismatched or any(key in _SOCKET_IFNAME_KEYS for key in loopback_keys):
        recommended.update(dict.fromkeys(_SOCKET_IFNAME_KEYS, canonical))

    if multi_node:
        missing = [
            k for k in ("HCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME") if not _norm(env.get(k))
        ]
        if missing:
            issues.append(
                PreflightIssue(
                    code="multinode_socket_ifname_mismatch",
                    severity="error",
                    detail=(
                        f"Multi-node mode enabled, but required NIC env vars are missing: "
                        f"{', '.join(missing)}."
                    ),
                    remediation=(
                        "Explicitly export HCCL_SOCKET_IFNAME and GLOO_SOCKET_IFNAME "
                        "matching your inter-node RDMA/Ethernet NIC."
                    ),
                    env_keys=tuple(missing),
                )
            )
            for key in missing:
                recommended[key] = canonical


def _check_rule4_npu_allocator(
    env: Mapping[str, str],
    *,
    enable_sleep_mode: bool,
    dynamic_shape_or_moe: bool,
    issues: list[PreflightIssue],
    recommended: dict[str, str],
) -> None:
    alloc_raw = _norm(env.get("PYTORCH_NPU_ALLOC_CONF"))
    alloc = _parse_alloc_conf(alloc_raw)
    exp_val = alloc.get("expandable_segments")
    exp_true = is_truthy(exp_val)
    exp_false = exp_val in _FALSY

    sleep_active = (
        enable_sleep_mode
        or is_truthy(env.get("VLLM_ENABLE_SLEEP_MODE"))
        or is_truthy(env.get("VLLM_ASCEND_ENABLE_SLEEP_MODE"))
    )
    dyn_or_moe = dynamic_shape_or_moe or is_truthy(env.get("VLLM_ASCEND_ENABLE_MOE"))

    if sleep_active and exp_true:
        issues.append(
            PreflightIssue(
                code="npu_allocator_fragmentation_hazard",
                severity="error",
                detail=(
                    "CaMem sleep mode is active with PYTORCH_NPU_ALLOC_CONF "
                    "expandable_segments:True, which breaks sleep/wake memory reclamation."
                ),
                remediation="Set PYTORCH_NPU_ALLOC_CONF=expandable_segments:False for sleep mode.",
                env_keys=("PYTORCH_NPU_ALLOC_CONF",),
            )
        )
        recommended["PYTORCH_NPU_ALLOC_CONF"] = "expandable_segments:False"
    elif dyn_or_moe and not sleep_active:
        if exp_false:
            issues.append(
                PreflightIssue(
                    code="npu_allocator_fragmentation_hazard",
                    severity="error",
                    detail=(
                        "Dynamic-shape/MoE workload explicitly disables expandable_segments "
                        "in PYTORCH_NPU_ALLOC_CONF, risking severe HBM fragmentation OOM."
                    ),
                    remediation="Set PYTORCH_NPU_ALLOC_CONF=expandable_segments:True.",
                    env_keys=("PYTORCH_NPU_ALLOC_CONF",),
                )
            )
            recommended["PYTORCH_NPU_ALLOC_CONF"] = "expandable_segments:True"
        elif not exp_true:
            issues.append(
                PreflightIssue(
                    code="npu_allocator_fragmentation_hazard",
                    severity="warning",
                    detail=(
                        "Dynamic-shape/MoE workload does not enable expandable_segments:True "
                        "in PYTORCH_NPU_ALLOC_CONF."
                    ),
                    remediation="Set PYTORCH_NPU_ALLOC_CONF=expandable_segments:True.",
                    env_keys=("PYTORCH_NPU_ALLOC_CONF",),
                )
            )
            recommended["PYTORCH_NPU_ALLOC_CONF"] = "expandable_segments:True"

    legacy_split_keys = [
        k for k in ("max_split_size_mb", "garbage_collection_threshold") if k in alloc
    ]
    if exp_true and legacy_split_keys:
        issues.append(
            PreflightIssue(
                code="npu_allocator_fragmentation_hazard",
                severity="warning",
                detail=(
                    f"PYTORCH_NPU_ALLOC_CONF mixes expandable_segments:True with legacy "
                    f"allocator flags ({', '.join(legacy_split_keys)})."
                ),
                remediation=(
                    "Remove max_split_size_mb / garbage_collection_threshold when "
                    "expandable_segments:True is enabled."
                ),
                env_keys=("PYTORCH_NPU_ALLOC_CONF",),
            )
        )


def validate_vllm_ascend_runtime_env(
    env: Mapping[str, str],
    *,
    enforce_eager: bool = False,
    enable_custom_ops: bool = False,
    multi_node: bool = False,
    enable_sleep_mode: bool = False,
    dynamic_shape_or_moe: bool = False,
    mapped_op_api_dirs: tuple[str, ...] = (),
) -> tuple[tuple[PreflightIssue, ...], tuple[tuple[str, str], ...]]:
    """Evaluate all 4 `vllm-ascend` environment conflict rules purely in memory."""
    issues: list[PreflightIssue] = []
    recommended: dict[str, str] = {}

    _check_rule1_aclgraph_blocking(
        env, enforce_eager=enforce_eager, issues=issues, recommended=recommended
    )
    _check_rule2_custom_ops_lib_path(
        env, enable_custom_ops=enable_custom_ops, mapped_op_api_dirs=mapped_op_api_dirs,
        issues=issues, recommended=recommended,
    )
    _check_rule3_multinode_socket(
        env, multi_node=multi_node, issues=issues, recommended=recommended
    )
    _check_rule4_npu_allocator(
        env,
        enable_sleep_mode=enable_sleep_mode,
        dynamic_shape_or_moe=dynamic_shape_or_moe,
        issues=issues,
        recommended=recommended,
    )

    return tuple(issues), tuple(sorted(recommended.items()))


ENV_VALIDATORS: dict[str, EnvValidatorFn] = {
    "vllm-ascend": validate_vllm_ascend_runtime_env,
}


def read_proc_environ(
    pid: int,
    *,
    max_bytes: int = MAX_PROC_ENVIRON_BYTES,
    proc_root: Path | str = "/proc",
) -> tuple[dict[str, str], bool]:
    """Read `/proc/<pid>/environ` with a strict 256 KiB cap (read-only)."""
    if isinstance(pid, bool) or pid <= 0:
        raise ValueError(f"pid must be a positive integer, got {pid!r}")
    if max_bytes <= 0:
        raise ValueError(f"max_bytes must be > 0, got {max_bytes}")

    environ_path = Path(proc_root) / str(pid) / "environ"
    try:
        with open(environ_path, "rb") as fh:
            raw = fh.read(max_bytes + 1)
    except (FileNotFoundError, ProcessLookupError) as exc:
        raise _pid_unavailable(pid) from exc

    truncated = len(raw) > max_bytes
    if truncated:
        raw = raw[:max_bytes]

    return decode_proc_environ(raw, truncated=truncated), truncated


def _parse_int_tuple(raw: Any) -> tuple[int, ...]:
    if not isinstance(raw, (list, tuple)):
        return ()
    if any(type(item) is not int or item < 0 for item in raw):
        return ()
    return tuple(raw)


def _parse_host_env_probe(raw: Any) -> HostEnvProbe | None:
    if not isinstance(raw, Mapping):
        return None
    bool_fields = ("is_container", "cann_env_sourced")
    string_fields = ("cann_home", "cann_version", "driver_version", "visible_devices_env")
    int_fields = ("shm_total_mb", "shm_free_mb", "ulimit_nofile_soft", "ulimit_memlock_kb")
    if (
        any(type(raw.get(key)) is not bool for key in bool_fields)
        or any(key not in raw or (raw[key] is not None and not isinstance(raw[key], str))
               for key in string_fields)
        or any(key not in raw or (raw[key] is not None and type(raw[key]) is not int)
               for key in int_fields)
    ):
        return None
    raw_devs = raw.get("davinci_devices")
    if not isinstance(raw_devs, (list, tuple)) or any(
        not isinstance(dev, str) or match_davinci_device(dev) is None for dev in raw_devs
    ):
        return None
    raw_rootinfo = raw.get("rootinfo_present")
    rootinfo_present = raw_rootinfo if type(raw_rootinfo) is bool else None
    raw_950 = raw.get("ascend_950_topo_present")
    ascend_950 = raw_950 if type(raw_950) is bool else False

    return HostEnvProbe(
        is_container=raw["is_container"],
        cann_home=raw["cann_home"],
        cann_version=raw["cann_version"],
        cann_env_sourced=raw["cann_env_sourced"],
        driver_version=raw["driver_version"],
        davinci_devices=tuple(raw_devs),
        visible_devices_env=raw["visible_devices_env"],
        shm_total_mb=raw["shm_total_mb"],
        shm_free_mb=raw["shm_free_mb"],
        ulimit_nofile_soft=raw["ulimit_nofile_soft"],
        ulimit_memlock_kb=raw["ulimit_memlock_kb"],
        rootinfo_present=rootinfo_present,
        ascend_950_topo_present=ascend_950,
        fabric_active_net_layers=_parse_int_tuple(raw.get("fabric_active_net_layers")),
        fabric_clos_net_layers=_parse_int_tuple(raw.get("fabric_clos_net_layers")),
    )


def _runtime_device_ids(probe: HostEnvProbe) -> tuple[int, ...]:
    # ASCEND_RT_VISIBLE_DEVICES selects logical IDs before the process mask.
    # A container enumerates its mounted devices from zero. The node names
    # retain physical IDs and do not establish logical-to-physical ordering.
    physical = {
        index for path in probe.davinci_devices
        if (index := match_davinci_device(path)) is not None
    }
    return tuple(range(len(physical))) if probe.is_container else tuple(sorted(physical))


def _check_host_probe_rules(
    probe: HostEnvProbe,
    *,
    multi_node: bool,
    issues: list[PreflightIssue],
    env: Mapping[str, str] | None = None,
    recommended: dict[str, str] | None = None,
) -> None:
    if probe.cann_home and not probe.cann_env_sourced:
        set_env_hint = (
            f"source {probe.cann_home.rstrip('/')}/../set_env.sh"
            if probe.cann_home.rstrip("/").endswith("latest")
            else f"source {probe.cann_home.rstrip('/')}/set_env.sh"
        )
        issues.append(
            PreflightIssue(
                code="cann_env_not_sourced",
                severity="error",
                detail=(
                    f"CANN toolkit detected at {probe.cann_home}, but ASCEND_TOOLKIT_HOME/"
                    "LD_LIBRARY_PATH is not sourced in the active environment."
                ),
                remediation=set_env_hint,
                env_keys=("ASCEND_TOOLKIT_HOME", "LD_LIBRARY_PATH"),
            )
        )

    if probe.is_container and probe.shm_total_mb is not None and probe.shm_total_mb < 1024:
        issues.append(
            PreflightIssue(
                code="shm_size_too_small",
                severity="error",
                detail=(
                    f"Container /dev/shm capacity is only {probe.shm_total_mb} MiB (< 1024 MiB), "
                    "which causes HCCL/EngineCore SIGBUS crashes."
                ),
                remediation=(
                    "Recreate container with --shm-size=16g "
                    "(or `mindie-agent container create --shm-size 16g`)."
                ),
            )
        )

    if probe.ulimit_nofile_soft is not None and 0 <= probe.ulimit_nofile_soft < 65535:
        issues.append(
            PreflightIssue(
                code="ulimit_too_low",
                severity="warning",
                detail=(
                    f"Open-file descriptor soft limit is {probe.ulimit_nofile_soft} (< 65535), "
                    "risking EMFILE during distributed serving or checkpoint loading."
                ),
                remediation="Run `ulimit -n 65535` (or configure container `--ulimit nofile=65535:65535`).",
            )
        )
    if multi_node and probe.ulimit_memlock_kb is not None and 0 <= probe.ulimit_memlock_kb < 65536:
        issues.append(
            PreflightIssue(
                code="ulimit_too_low",
                severity="warning",
                detail=(
                    f"Multi-node memlock soft limit is {probe.ulimit_memlock_kb} KiB (< 65536 KiB), "
                    "risking RDMA MR registration failure (EL0006)."
                ),
                remediation="Run `ulimit -l unlimited` (or configure container `--ulimit memlock=-1:-1`).",
            )
        )

    if not probe.davinci_devices:
        issues.append(
            PreflightIssue(
                code="davinci_devices_missing",
                severity="error",
                detail="No /dev/davinci[0-9]* NPU device nodes were observed on the checked host.",
                remediation=(
                    "Pass `--device=/dev/davinci0 --device=/dev/davinci_manager "
                    "--device=/dev/hisi_hdc` when creating the container."
                ),
            )
        )

    if probe.visible_devices_env:
        avail_indices = _runtime_device_ids(probe)
        try:
            indices = parse_visible_devices(probe.visible_devices_env)
        except ValueError as exc:
            issues.append(PreflightIssue(
                code="visible_devices_invalid", severity="error",
                detail=str(exc), remediation="Specify unique numeric Ascend device IDs.",
                env_keys=("ASCEND_RT_VISIBLE_DEVICES",),
            ))
            return
        bad_indices = [str(index) for index in indices if index not in avail_indices]
        if bad_indices:
            issues.append(
                PreflightIssue(
                    code="visible_devices_out_of_range",
                    severity="error",
                    detail=(
                        f"ASCEND_RT_VISIBLE_DEVICES={probe.visible_devices_env!r} references "
                        f"unavailable logical device ID(s): {', '.join(bad_indices)}."
                    ),
                    remediation=(
                        "Align ASCEND_RT_VISIBLE_DEVICES with the runtime's logical device IDs "
                        f"({list(avail_indices)})."
                    ),
                    env_keys=("ASCEND_RT_VISIBLE_DEVICES",),
                )
            )

    if probe.is_container and probe.ascend_950_topo_present and probe.rootinfo_present is False:
        issues.append(
            PreflightIssue(
                code="hccl_rootinfo_missing_in_container",
                severity="warning",
                detail=(
                    "Ascend 950 driver topology is present inside the container, "
                    "but /etc/hccl_rootinfo.json is missing."
                ),
                remediation=(
                    "Mount /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json:ro into the container "
                    "(automatic in `mindie-agent container create`) so `check fabric` and HCCL "
                    "plane diagnostics can inspect active mesh/CLOS layers."
                ),
            )
        )

    unwired_clos = tuple(
        layer
        for layer in probe.fabric_clos_net_layers
        if layer not in probe.fabric_active_net_layers
    )
    active_env = env if env is not None else {}
    if (
        probe.rootinfo_present is True
        and 0 in probe.fabric_active_net_layers
        and unwired_clos
        and not multi_node
        and not _norm(active_env.get("HCCL_USE_NET_LAYER"))
    ):
        issues.append(
            PreflightIssue(
                code="hccl_unwired_clos_plane",
                severity="warning",
                detail=(
                    f"Ascend fabric topology declares CLOS net_layer(s) {list(unwired_clos)} "
                    f"not active in /etc/hccl_rootinfo.json (active net_layer="
                    f"{list(probe.fabric_active_net_layers)}), and HCCL_USE_NET_LAYER is unset; "
                    "multi-rank collectives >=1 MiB may stall on the unwired CLOS plane (EI0006)."
                ),
                remediation=(
                    "Export HCCL_USE_NET_LAYER=0 for intra-node multi-rank collectives on the "
                    "active UB mesh plane."
                ),
                env_keys=("HCCL_USE_NET_LAYER",),
            )
        )
        if recommended is not None:
            recommended["HCCL_USE_NET_LAYER"] = "0"


def _pid_unavailable(pid: int) -> PreconditionError:
    return PreconditionError(
        "PROCESS_ENV_UNAVAILABLE",
        f"Cannot inspect PID {pid}. The process may have exited or may be in another PID namespace.",
        "Run the check in the workload's Linux PID namespace with the PID of a live process.",
    )


def _read_host_text(path, limit):
    try:
        with open(path, "rb") as fh:
            return fh.read(limit).decode("utf-8", errors="replace")
    except TimeoutError:
        raise
    except FileNotFoundError:
        return None
    except OSError as exc:
        print(f"Cannot read host observation {path}: errno={exc.errno}", file=sys.stderr)
        return None


def _mapped_op_api_dirs(pid: int, opp: str, proc_root: str = "/proc") -> "list[str]":  # noqa: UP037 - Python 3.8 payload
    """Report only executable custom API mappings under declared vendor paths."""
    candidates = {
        vendor.rstrip("/") + "/op_api/lib/libcust_opapi.so"
        for vendor in opp.split(":") if vendor.startswith("/")
    }
    if not candidates:
        return []
    maps = _read_host_text(os.path.join(proc_root, str(pid), "maps"), 4 * 1024 * 1024)
    if not maps:
        return []
    # Exclude any partial final record at the read limit and deleted mappings.
    found = set()
    executable = re.compile(r"[0-9a-f]+-[0-9a-f]+ r-x[ps] [0-9a-f]+ [0-9a-f]+:[0-9a-f]+ [1-9][0-9]* +(.+)")
    for line in maps.rpartition("\n")[0].split("\n"):
        match = executable.fullmatch(line)
        if match and match[1] in candidates:
            found.add(match[1].rsplit("/", 1)[0])
    return sorted(found)


def _version_lines(path):
    text = _read_host_text(path, 4096)
    return "\n".join(
        line for line in text.splitlines()
        if re.match(r"^\s*(?:version|[a-z_]*_version|innerversion)\s*[:=]", line, re.IGNORECASE)
    ) if text is not None else None


def _resource_limits():
    if os.name != "posix":
        return {"rlim_infinity": None, "ulimit_nofile_soft": None, "ulimit_memlock_bytes": None}

    import resource

    return {
        "rlim_infinity": resource.RLIM_INFINITY,
        "ulimit_nofile_soft": resource.getrlimit(resource.RLIMIT_NOFILE)[0],
        "ulimit_memlock_bytes": resource.getrlimit(resource.RLIMIT_MEMLOCK)[0],
    }


def _sanitize_endpoint_url(url):
    import urllib.parse

    raw = (url or "").strip()
    if not raw:
        return None
    parsed = urllib.parse.urlsplit(raw)
    if not parsed.scheme or not parsed.hostname:
        return None
    host_port = parsed.netloc.rpartition("@")[2]
    port = None
    if host_port.startswith("["):
        _, _, tail = host_port.partition("]")
        port_raw = tail[1:] if tail.startswith(":") else ""
    elif ":" in host_port:
        _, _, port_raw = host_port.rpartition(":")
    else:
        port_raw = ""
    if port_raw:
        if not re.fullmatch(r"[0-9]{1,5}", port_raw):
            return None
        port_val = int(port_raw)
        if not 1 <= port_val <= 65535:
            return None
        port = port_val
    host = parsed.hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = f"{host}:{port}" if port is not None else host
    path = parsed.path or ""
    return f"{parsed.scheme}://{netloc}{path}"


def _read_pip_index_url(env):
    import configparser
    import urllib.parse

    candidates = []
    env_url = (env.get("PIP_INDEX_URL") or "").strip()
    if env_url:
        candidates.append(env_url)
    home = env.get("HOME") or os.path.expanduser("~")
    pip_conf_paths = (
        os.path.join(home, ".config", "pip", "pip.conf"),
        os.path.join(home, ".pip", "pip.conf"),
        "/etc/pip.conf",
    )
    for conf_path in pip_conf_paths:
        text = _read_host_text(conf_path, 8192)
        if not text:
            continue
        parser = configparser.ConfigParser()
        try:
            parser.read_string(text)
        except configparser.Error as exc:
            print(f"Cannot parse pip config {conf_path}: {exc}", file=sys.stderr)
            continue
        if parser.has_section("global"):
            idx = parser.get("global", "index-url", fallback="").strip()
            if idx:
                candidates.append(idx)
    for raw in candidates:
        sanitized = _sanitize_endpoint_url(raw)
        if not sanitized:
            continue
        parsed = urllib.parse.urlsplit(sanitized)
        host = parsed.hostname
        if not host:
            continue
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
        return sanitized, host, port
    return None, None, None


def _read_git_head_sha(repo_dir):
    dot_git = os.path.join(repo_dir, ".git")
    git_dir = None
    if os.path.isdir(dot_git):
        git_dir = dot_git
    elif os.path.isfile(dot_git):
        pointer = _read_host_text(dot_git, 1024)
        if pointer and pointer.strip().startswith("gitdir:"):
            target = pointer.strip()[len("gitdir:"):].strip()
            git_dir = target if os.path.isabs(target) else os.path.normpath(os.path.join(repo_dir, target))
    if not git_dir or not os.path.isdir(git_dir):
        return None
    head_text = _read_host_text(os.path.join(git_dir, "HEAD"), 512)
    if not head_text:
        return None
    head_line = head_text.strip()
    if head_line.startswith("ref:"):
        ref_name = head_line[4:].strip()
        if not ref_name or ".." in ref_name or ref_name.startswith("/"):
            return None
        search_dirs = [git_dir]
        commondir_text = _read_host_text(os.path.join(git_dir, "commondir"), 512)
        if commondir_text and commondir_text.strip():
            common_raw = commondir_text.strip()
            common_dir = (
                common_raw if os.path.isabs(common_raw) else os.path.normpath(os.path.join(git_dir, common_raw))
            )
            if os.path.isdir(common_dir):
                search_dirs.append(common_dir)
        for base in search_dirs:
            loose = _read_host_text(os.path.join(base, ref_name), 128)
            if loose and re.fullmatch(r"[0-9a-fA-F]{7,40}", loose.strip()):
                return loose.strip().lower()[:12]
            packed = _read_host_text(os.path.join(base, "packed-refs"), 262144)
            if packed:
                for line in packed.splitlines():
                    if not line or line.startswith("#") or line.startswith("^"):
                        continue
                    parts = line.split()
                    if len(parts) >= 2 and parts[1] == ref_name and re.fullmatch(r"[0-9a-fA-F]{7,40}", parts[0]):
                        return parts[0].lower()[:12]
        return None
    if re.fullmatch(r"[0-9a-fA-F]{7,40}", head_line):
        return head_line.lower()[:12]
    return None


def _collect_fabric_layer_summary(
    rootinfo_path="/etc/hccl_rootinfo.json",
    topo_950_dir="/usr/local/Ascend/driver/topo/950",
):
    ascend_950_topo_present = os.path.isdir(topo_950_dir)
    rootinfo_present = os.path.isfile(rootinfo_path)
    active_layers = set()
    clos_layers = set()
    parse_errors = []
    if rootinfo_present:
        raw_root = _read_host_text(rootinfo_path, 2 * 1024 * 1024)
        if raw_root:
            try:
                root_doc = json.loads(raw_root)
            except ValueError as exc:
                parse_errors.append(f"{rootinfo_path}: {exc}")
                print(f"Cannot parse {rootinfo_path}: {exc}", file=sys.stderr)
            else:
                if isinstance(root_doc, dict):
                    rank_list = root_doc.get("rank_list")
                    if isinstance(rank_list, list):
                        for rank in rank_list:
                            if not isinstance(rank, dict):
                                continue
                            for level in rank.get("level_list") or ():
                                if isinstance(level, dict):
                                    layer = level.get("net_layer")
                                    if type(layer) is int and layer >= 0:
                                        active_layers.add(layer)
                    topo_ref = root_doc.get("topo_file_path")
                    if isinstance(topo_ref, str) and topo_ref.strip() and "\x00" not in topo_ref:
                        topo_path = (
                            topo_ref
                            if os.path.isabs(topo_ref)
                            else os.path.normpath(os.path.join(os.path.dirname(rootinfo_path), topo_ref))
                        )
                        raw_topo = _read_host_text(topo_path, 4 * 1024 * 1024)
                        if raw_topo:
                            try:
                                topo_doc = json.loads(raw_topo)
                            except ValueError as exc:
                                parse_errors.append(f"{topo_path}: {exc}")
                                print(f"Cannot parse {topo_path}: {exc}", file=sys.stderr)
                            else:
                                if isinstance(topo_doc, dict):
                                    for edge in topo_doc.get("edge_list") or ():
                                        if not isinstance(edge, dict):
                                            continue
                                        if edge.get("link_type") == "PEER2NET" and edge.get("topo_type") == "CLOS":
                                            layer = edge.get("net_layer")
                                            if type(layer) is int and layer >= 0:
                                                clos_layers.add(layer)
    return {
        "rootinfo_present": rootinfo_present,
        "ascend_950_topo_present": ascend_950_topo_present,
        "fabric_active_net_layers": sorted(active_layers),
        "fabric_clos_net_layers": sorted(clos_layers),
        "fabric_parse_errors": parse_errors,
    }


def _collect_stack_inventory(env):
    import importlib.metadata
    import shutil
    import urllib.parse

    package_names = (
        "vllm",
        "vllm-ascend",
        "torch",
        "torch-npu",
        "triton",
        "triton-ascend",
        "fla-npu",
        "tile-kernels",
        "deep-gemm",
        "deep-ep",
        "flash-mla",
        "transformers",
        "sglang",
        "mindie-agent",
    )
    packages = []
    for pkg in package_names:
        try:
            dist = importlib.metadata.distribution(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
        editable = False
        location = None
        direct_raw = dist.read_text("direct_url.json")
        if isinstance(direct_raw, str) and direct_raw.strip():
            try:
                direct_doc = json.loads(direct_raw)
            except ValueError as exc:
                print(f"Cannot parse direct_url.json for {pkg}: {exc}", file=sys.stderr)
            else:
                if isinstance(direct_doc, dict):
                    dir_info = direct_doc.get("dir_info")
                    if isinstance(dir_info, dict) and dir_info.get("editable") is True:
                        editable = True
                    url = direct_doc.get("url")
                    if isinstance(url, str) and url.startswith("file://"):
                        location = urllib.parse.unquote(urllib.parse.urlsplit(url).path)
        if location is None:
            located = str(dist.locate_file(""))
            if located:
                location = located
        git_head = _read_git_head_sha(location) if location and os.path.isdir(location) else None
        packages.append(
            {
                "name": pkg,
                "version": str(dist.version),
                "location": location,
                "editable": editable,
                "git_head": git_head,
            }
        )

    toolchain_names = (
        "bisheng",
        "cmake",
        "ninja",
        "ld.lld",
        "g++",
        "ccache",
        "msprof",
        "mssanitizer",
        "npu-smi",
        "hccn_tool",
        "git",
    )
    path_env = env.get("PATH")
    toolchains = []
    for tool_name in toolchain_names:
        resolved = shutil.which(tool_name, path=path_env)
        if resolved:
            toolchains.append([tool_name, resolved])

    pip_index_url, _, _ = _read_pip_index_url(env)
    opp_vendors = [
        item.rstrip("/")
        for item in (env.get("ASCEND_CUSTOM_OPP_PATH") or "").split(":")
        if item.strip()
    ]
    return {
        "python_executable": sys.executable,
        "python_version": ".".join(str(part) for part in sys.version_info[:3]),
        "packages": packages,
        "toolchains": toolchains,
        "pip_index_url": pip_index_url,
        "custom_opp_vendors": opp_vendors,
    }


def _host_matches_no_proxy(host, no_proxy_raw):
    target = (host or "").strip().lower().rstrip(".")
    if not target:
        return False
    if target in ("127.0.0.1", "localhost", "::1"):
        return True
    for raw_entry in (no_proxy_raw or "").split(","):
        entry = raw_entry.strip().lower()
        if not entry:
            continue
        if entry == "*":
            return True
        if ":" in entry and not entry.startswith("["):
            entry = entry.split(":", 1)[0]
        entry = entry.lstrip(".").rstrip(".")
        if entry and (target == entry or target.endswith("." + entry)):
            return True
    return False


def _probe_network_endpoints(env, endpoints=None, timeout_s=1.5):
    import concurrent.futures
    import socket
    import urllib.parse

    t_start = time.monotonic()
    offline = (env.get("MINDIE_OFFLINE") or "").strip().lower() in ("1", "true", "yes", "on")
    proxy_env = []
    for key in (
        "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy",
        "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy",
        "HF_ENDPOINT", "PIP_INDEX_URL",
    ):
        val = (env.get(key) or "").strip()
        if not val:
            continue
        if key.lower() == "no_proxy":
            proxy_env.append(f"{key}={val[:128]}")
        else:
            proxy_env.append(f"{key}={_sanitize_endpoint_url(val) or '<redacted>'}")

    if offline:
        return {
            "offline": True,
            "elapsed_ms": int((time.monotonic() - t_start) * 1000),
            "proxy_env": proxy_env,
            "endpoints": [],
        }

    if endpoints is None:
        _, pip_host, pip_port = _read_pip_index_url(env)
        targets = [
            ("github", "git_upstream", "github.com", 443),
            ("gitcode", "git_mirror", "gitcode.com", 443),
            ("huggingface", "model_hub", "huggingface.co", 443),
            ("hf_mirror", "model_mirror", "hf-mirror.com", 443),
            ("modelscope", "model_mirror", "modelscope.cn", 443),
            ("pip_index", "pip_index", pip_host or "pypi.org", pip_port or 443),
        ]
    else:
        targets = [
            (str(item[0]), str(item[1]), str(item[2]), int(item[3]))
            for item in endpoints
        ]

    per_timeout = max(0.2, min(float(timeout_s), 10.0))
    proxy_raw = (
        env.get("HTTPS_PROXY")
        or env.get("https_proxy")
        or env.get("ALL_PROXY")
        or env.get("all_proxy")
        or ""
    ).strip()
    no_proxy_raw = env.get("NO_PROXY") or env.get("no_proxy") or ""

    def _connect_bounded(target_host, target_port, deadline_mono):
        rem = deadline_mono - time.monotonic()
        if rem <= 0.05:
            raise TimeoutError("connect timed out")
        try:
            infos = socket.getaddrinfo(target_host, target_port, socket.AF_INET, socket.SOCK_STREAM)
        except socket.gaierror:
            infos = socket.getaddrinfo(target_host, target_port, socket.AF_UNSPEC, socket.SOCK_STREAM)
        errors = []  # type: list[OSError]
        for af, socktype, proto, _, sa in infos[:2]:
            rem = deadline_mono - time.monotonic()
            if rem <= 0.05:
                raise TimeoutError("connect timed out")
            sock = socket.socket(af, socktype, proto)
            try:
                sock.settimeout(rem)
                sock.connect(sa)
                return sock
            except TimeoutError as exc:
                sock.close()
                errors.append(exc)
            except OSError as exc:
                sock.close()
                errors.append(exc)
        if errors:
            raise errors[-1]
        raise TimeoutError("no address resolved")

    def _probe_one(spec):
        name, role, host, port = spec
        t0 = time.monotonic()
        deadline_mono = t0 + per_timeout
        use_proxy = bool(proxy_raw) and not _host_matches_no_proxy(host, no_proxy_raw)
        try:
            if use_proxy:
                parsed_proxy = urllib.parse.urlsplit(proxy_raw)
                p_scheme = (parsed_proxy.scheme or "").lower()
                p_host = parsed_proxy.hostname
                p_port = parsed_proxy.port or (443 if p_scheme == "https" else 8080)
                if not p_host:
                    return {
                        "name": name, "role": role, "host": host, "port": port,
                        "reachable": False, "status": "unreachable",
                        "latency_ms": int((time.monotonic() - t0) * 1000),
                        "detail": "invalid proxy URL",
                    }
                if p_scheme == "http" and not parsed_proxy.username:
                    with _connect_bounded(p_host, p_port, deadline_mono) as sock:
                        sock.settimeout(max(0.05, deadline_mono - time.monotonic()))
                        req = f"CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n\r\n".encode("ascii")
                        sock.sendall(req)
                        status_line = sock.recv(256).decode("iso-8859-1", errors="replace").splitlines()
                        first = status_line[0].strip() if status_line else ""
                    latency = int((time.monotonic() - t0) * 1000)
                    if " 200 " in first:
                        return {
                            "name": name, "role": role, "host": host, "port": port,
                            "reachable": True, "status": "ok",
                            "latency_ms": latency, "detail": "via_http_proxy",
                        }
                    if " 407 " in first:
                        return {
                            "name": name, "role": role, "host": host, "port": port,
                            "reachable": False, "status": "proxy_auth_required",
                            "latency_ms": latency, "detail": first[:80],
                        }
                    return {
                        "name": name, "role": role, "host": host, "port": port,
                        "reachable": False, "status": "unreachable",
                        "latency_ms": latency, "detail": first[:80] or "empty proxy response",
                    }
                with _connect_bounded(p_host, p_port, deadline_mono):
                    pass
                return {
                    "name": name, "role": role, "host": host, "port": port,
                    "reachable": True, "status": "via_proxy",
                    "latency_ms": int((time.monotonic() - t0) * 1000),
                    "detail": f"proxy_tcp_ok:{p_scheme or 'proxy'}",
                }
            with _connect_bounded(host, port, deadline_mono):
                pass
            return {
                "name": name, "role": role, "host": host, "port": port,
                "reachable": True, "status": "ok",
                "latency_ms": int((time.monotonic() - t0) * 1000),
                "detail": "",
            }
        except TimeoutError as exc:
            return {
                "name": name, "role": role, "host": host, "port": port,
                "reachable": False, "status": "timeout", "timed_out": True,
                "latency_ms": int((time.monotonic() - t0) * 1000),
                "detail": str(exc) or "connect timed out",
            }
        except socket.gaierror as exc:
            return {
                "name": name, "role": role, "host": host, "port": port,
                "reachable": False, "status": "dns_failed",
                "latency_ms": int((time.monotonic() - t0) * 1000),
                "detail": str(exc),
            }
        except ConnectionRefusedError as exc:
            return {
                "name": name, "role": role, "host": host, "port": port,
                "reachable": False, "status": "refused",
                "latency_ms": int((time.monotonic() - t0) * 1000),
                "detail": str(exc),
            }
        except OSError as exc:
            return {
                "name": name, "role": role, "host": host, "port": port,
                "reachable": False, "status": "unreachable",
                "latency_ms": int((time.monotonic() - t0) * 1000),
                "detail": f"errno={exc.errno}: {exc}",
            }

    if not targets:
        results = []
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(targets))) as pool:
            results = list(pool.map(_probe_one, targets))
    return {
        "offline": False,
        "elapsed_ms": int((time.monotonic() - t_start) * 1000),
        "proxy_env": proxy_env,
        "endpoints": results,
    }


def _host_observations(env, shm_dir):
    paths = (
        env.get("ASCEND_TOOLKIT_HOME"),
        env.get("ASCEND_HOME_PATH"),
        "/usr/local/Ascend/ascend-toolkit/latest",
        "/usr/local/Ascend/cann",
    )
    cann_home = next((path for path in paths if path and os.path.isdir(path)), None)
    cann_version_relpaths = (
        "version.cfg",
        "ascend_toolkit_install.info",
        "aarch64-linux/ascend_toolkit_install.info",
        "x86_64-linux/ascend_toolkit_install.info",
        "arm64-linux/ascend_toolkit_install.info",
        "compiler/version.info",
        "opp/version.info",
    )
    devs = None
    if os.name == "posix":
        try:
            devs = sorted("/dev/" + name for name in os.listdir("/dev") if re.fullmatch(r"davinci[0-9]+", name))
        except TimeoutError:
            raise
        except OSError as exc:
            print(f"Cannot inventory Ascend devices: errno={exc.errno}", file=sys.stderr)
    capacity = None
    if shm_dir is not None:
        try:
            if os.name == "posix":
                fs = os.statvfs(shm_dir)
                capacity = [fs.f_frsize, fs.f_blocks, fs.f_bavail]
            elif os.name == "nt":
                from shutil import disk_usage

                usage = disk_usage(shm_dir)
                # The wire format is [unit size, total units, available units].
                capacity = [1, usage.total, usage.free]
        except TimeoutError:
            raise
        except OSError as exc:
            print(f"Cannot inspect shared-memory capacity: errno={exc.errno}", file=sys.stderr)
    return {
        "is_container": os.path.exists("/.dockerenv"),
        "container_cgroup": _read_host_text("/proc/1/cgroup", 4096),
        "cann_home": cann_home,
        "cann_env_sourced": bool(
            env.get("ASCEND_TOOLKIT_HOME") or env.get("ASCEND_HOME_PATH")
            or "ascend" in env.get("LD_LIBRARY_PATH", "").lower()
        ),
        "cann_version_files": (
            [_version_lines(os.path.join(cann_home, filename)) for filename in cann_version_relpaths]
            if cann_home else []
        ),
        "driver_version_file": _version_lines("/usr/local/Ascend/driver/version.info"),
        "davinci_devices": devs,
        "shm_statvfs": capacity,
        "shm_capacity_status": "ok" if capacity is not None else "failed",
        **_resource_limits(),
        **_collect_fabric_layer_summary(),
    }


def _network_inventory():
    try:
        interfaces = sorted(os.listdir("/sys/class/net"))
    except TimeoutError:
        raise
    except OSError as exc:
        return {"interfaces": None, "error": f"NIC inventory failed (errno={exc.errno}).", "rdma": None}
    try:
        rdma = sorted(os.listdir("/sys/class/infiniband"))
    except TimeoutError:
        raise
    except OSError as exc:
        return {"interfaces": interfaces, "rdma": None, "error": f"RDMA inventory unavailable (errno={exc.errno})."}
    return {"interfaces": interfaces, "rdma": rdma, "error": None}


_REMOTE_ENV_COLLECTION_SOURCE = r'''def read_env(pid, maximum):
    if pid is None:
        return dict(os.environ), False
    with open('/proc/{:d}/environ'.format(pid), 'rb') as fh:
        raw = fh.read(maximum + 1)
    truncated = len(raw) > maximum
    fields = raw[:maximum].split(b'\x00')
    if truncated:
        fields.pop()
    return {
        key.decode('utf-8', errors='replace'): value.decode('utf-8', errors='replace')
        for field in fields if b'=' in field for key, value in (field.split(b'=', 1),)
    }, truncated

def shm_observations(shm_dir, maximum):
    rows = []
    status = 'ok'
    try:
        with os.scandir(shm_dir) as entries:
            for entry in entries:
                if not entry.name.lower().startswith('hccl'):
                    continue
                if len(rows) == maximum:
                    status = 'incomplete'
                    break
                info = entry.stat(follow_symlinks=False)
                rows.append([entry.name, info.st_size, info.st_mtime])
    except TimeoutError:
        raise
    except OSError:
        status = 'failed'
    return rows, status

def run(args):
    maximum = min(int(args.get('max_env_bytes', 262144)), 262144)
    if maximum < 1:
        raise ValueError('max_env_bytes must be positive')
    pid = args.get('pid')
    try:
        raw, truncated = read_env(pid, maximum)
    except (FileNotFoundError, ProcessLookupError):
        return {'schema': 'mindie-remote-env-probe/2', 'pid_unavailable': pid}
    # Filter before transport to keep secret and unrelated environment values on the host.
    env = {
        key: value for key, value in raw.items()
        if (key in ALLOW_EXACT or key.startswith(ALLOW_PREFIXES)) and not re.search(DENY_KEY_PATTERN, key, DENY_FLAGS)
    }
    shm_dir = args.get('shm_dir', '/dev/shm')
    observed_at = time.time()
    rows, status = (
        shm_observations(shm_dir, args.get('max_shm_entries', 200))
        if args.get('check_shm', True) else ([], 'not_requested')
    )
    return {
        'schema': 'mindie-remote-env-probe/2',
        'env': env,
        'env_truncated': truncated,
        'mapped_op_api_dirs': (
            _mapped_op_api_dirs(pid, env.get('ASCEND_CUSTOM_OPP_PATH', ''))
            if pid is not None and args.get('observe_custom_ops') else []
        ),
        'host_probe': _host_observations(env, shm_dir if args.get('observe_shm_capacity', True) else None),
        'stack_inventory': _collect_stack_inventory(raw) if args.get('collect_stack') else None,
        'network_probe': (
            _probe_network_endpoints(
                raw,
                endpoints=args.get('network_endpoints'),
                timeout_s=args.get('network_timeout_s', 1.5),
            )
            if args.get('check_network_probe') else None
        ),
        'network_inventory': _network_inventory() if args.get('check_network') else None,
        'shm_rows': rows,
        'shm_observed_at': observed_at,
        'shm_entries_scanned': len(rows),
        'shm_enumeration_status': status,
        'shm_truncated': status == 'incomplete',
        'deletion_authorized': False,
    }

if __name__ == '__main__':
    json.dump(run(json.load(sys.stdin)), sys.stdout)
'''


def build_remote_env_script() -> str:
    """Build the stdlib-only remote collector with the local environment allowlist."""
    filter_constants = (
        f"ALLOW_EXACT = {tuple(sorted(_CHECK_REMOTE_ENV_EXACT))!r}\n"
        f"ALLOW_PREFIXES = {ALLOWED_REMOTE_ENV_PREFIXES!r}\n"
        f"DENY_KEY_PATTERN = {SECRET_ENV_KEY_RE.pattern!r}\n"
        f"DENY_FLAGS = {int(SECRET_ENV_KEY_RE.flags)}\n"
    )
    host_functions = (
        _read_host_text, _mapped_op_api_dirs, _version_lines,
        _resource_limits, _sanitize_endpoint_url, _read_pip_index_url,
        _read_git_head_sha, _collect_fabric_layer_summary, _collect_stack_inventory,
        _host_matches_no_proxy, _probe_network_endpoints,
        _host_observations, _network_inventory,
    )
    source = "\n".join(inspect.getsource(fn) for fn in host_functions)
    return "import json, os, re, sys, time\n" + filter_constants + source + _REMOTE_ENV_COLLECTION_SOURCE


def _observed_version(files: Sequence[object]) -> str | None:
    for text in files:
        if isinstance(text, str) and (match := re.search(r"version\s*[=:]\s*(\S+)", text, re.IGNORECASE)):
            return match[1]
    return None


def _normalize_remote_host_observations(raw: object, env: Mapping[str, str]) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping) or type(raw.get("is_container")) is not bool:
        return None
    cgroup = raw.get("container_cgroup")
    in_container = raw["is_container"] or (
        isinstance(cgroup, str) and any(
            token in cgroup.lower() for token in ("docker", "kubepods", "containerd", "lxc")
        )
    )
    toolkit_files = raw.get("cann_version_files")
    if not isinstance(toolkit_files, list):
        return None
    device_paths = raw.get("davinci_devices")
    capacity = raw.get("shm_statvfs")
    total_mb = free_mb = None
    if (
        isinstance(capacity, list) and len(capacity) == 3
        and all(type(value) is int and value >= 0 for value in capacity)
        and capacity[0] > 0 and capacity[2] <= capacity[1]
    ):
        total_mb = capacity[0] * capacity[1] // (1024 * 1024)
        free_mb = capacity[0] * capacity[2] // (1024 * 1024)
    infinity, nofile, memlock = (
        raw.get(key) for key in ("rlim_infinity", "ulimit_nofile_soft", "ulimit_memlock_bytes")
    )
    return {
        "is_container": in_container,
        "container_status": "ok" if in_container or isinstance(cgroup, str) else "failed",
        "cann_home": raw.get("cann_home"),
        "cann_version": _observed_version(toolkit_files),
        "cann_env_sourced": bool(
            env.get("ASCEND_TOOLKIT_HOME") or env.get("ASCEND_HOME_PATH")
            or "ascend" in env.get("LD_LIBRARY_PATH", "").lower()
        ),
        "driver_version": _observed_version([raw.get("driver_version_file")]),
        "davinci_devices": device_paths if isinstance(device_paths, list) else [],
        "davinci_status": "ok" if isinstance(device_paths, list) else "failed",
        "visible_devices_env": env.get("ASCEND_RT_VISIBLE_DEVICES"),
        "shm_capacity_status": "ok" if total_mb is not None else "failed",
        "shm_total_mb": total_mb,
        "shm_free_mb": free_mb,
        "ulimit_nofile_soft": (-1 if nofile == infinity else nofile) if type(nofile) is int else None,
        "ulimit_memlock_kb": (-1 if memlock == infinity else memlock // 1024) if type(memlock) is int else None,
        "rootinfo_present": raw.get("rootinfo_present") if type(raw.get("rootinfo_present")) is bool else None,
        "ascend_950_topo_present": bool(raw.get("ascend_950_topo_present")) if type(raw.get("ascend_950_topo_present")) is bool else False,
        "fabric_active_net_layers": list(_parse_int_tuple(raw.get("fabric_active_net_layers"))),
        "fabric_clos_net_layers": list(_parse_int_tuple(raw.get("fabric_clos_net_layers"))),
    }


def _valid_timestamp(value: object) -> TypeGuard[int | float]:
    return (type(value) is int or type(value) is float) and -(1 << 63) < value < (1 << 63)


def _normalize_remote_shm_rows(
    raw: object, observed_at: object, *, shm_dir: str, stale_after_sec: int, max_entries: int,
) -> list[dict[str, Any]] | None:
    if not isinstance(raw, list) or len(raw) > max_entries or not _valid_timestamp(observed_at):
        return None
    entries = []
    for row in raw:
        if not isinstance(row, list) or len(row) != 3:
            return None
        name, size, mtime = row
        if (
            not isinstance(name, str) or not name.lower().startswith("hccl") or "/" in name or "\x00" in name
            or type(size) is not int or size < 0
            or not _valid_timestamp(mtime)
        ):
            return None
        age = max(0, int(observed_at - mtime))
        stale = age > stale_after_sec
        entry_path = posixpath.join(shm_dir.rstrip("/") or "/", name)
        entries.append({
            "path": entry_path,
            "size_bytes": size,
            "age_seconds": age,
            "stale_candidate": stale,
            "deletion_authorized": False,
            "suggested_cleanup_cmd": f"rm -f -- {shlex.quote(entry_path)}" if stale else "",
        })
    return entries


def _resolve_default_remote_runner() -> RemoteEnvRunner | None:
    if importlib.util.find_spec("mindie_agent.remote") is None:
        return None
    remote_mod = importlib.import_module("mindie_agent.remote")
    runner = getattr(remote_mod, "run_remote_python_json", None)
    return runner if callable(runner) else None


def _remote_observations(target: str, runner: RemoteEnvRunner, payload: dict[str, Any]) -> Mapping[str, Any]:
    data = runner(target, build_remote_env_script(), payload)
    if data.get("_payload_schema") == "mindie-remote-payload/1":
        body = data.get("data")
        if data.get("_payload_ok") is not True or not isinstance(body, Mapping):
            return {}
        data = body
    pid = payload["pid"]
    if data.get("schema") == "mindie-remote-env-probe/2" and pid is not None and data.get("pid_unavailable") == pid:
        raise _pid_unavailable(pid)
    return data


_VALID_NET_ROLES: frozenset[str] = frozenset(
    {"git_upstream", "git_mirror", "model_hub", "model_mirror", "pip_index", "proxy"}
)
_VALID_NET_STATUSES: frozenset[str] = frozenset(
    {"ok", "timeout", "dns_failed", "refused", "proxy_auth_required", "via_proxy", "unreachable", "skipped"}
)


def _parse_stack_inventory(raw: Any) -> StackInventory | None:
    if not isinstance(raw, Mapping):
        return None
    py_exe = raw.get("python_executable")
    py_ver = raw.get("python_version")
    if not isinstance(py_exe, str) or not isinstance(py_ver, str):
        return None
    pkgs: list[InstalledPackageInfo] = []
    raw_pkgs = raw.get("packages")
    if isinstance(raw_pkgs, (list, tuple)):
        for item in raw_pkgs:
            if not isinstance(item, Mapping):
                continue
            name, ver = item.get("name"), item.get("version")
            if not isinstance(name, str) or not isinstance(ver, str):
                continue
            loc = item.get("location")
            git_head = item.get("git_head")
            pkgs.append(
                InstalledPackageInfo(
                    name=name,
                    version=ver,
                    location=loc if isinstance(loc, str) else None,
                    editable=bool(item.get("editable") is True),
                    git_head=git_head if isinstance(git_head, str) else None,
                )
            )
    toolchains: list[tuple[str, str]] = []
    raw_tc = raw.get("toolchains")
    if isinstance(raw_tc, (list, tuple)):
        for item in raw_tc:
            if (
                isinstance(item, (list, tuple))
                and len(item) == 2
                and isinstance(item[0], str)
                and isinstance(item[1], str)
            ):
                toolchains.append((item[0], item[1]))
    pip_idx = raw.get("pip_index_url")
    raw_opp = raw.get("custom_opp_vendors")
    opp_vendors = (
        tuple(v for v in raw_opp if isinstance(v, str) and v)
        if isinstance(raw_opp, (list, tuple))
        else ()
    )
    return StackInventory(
        python_executable=py_exe,
        python_version=py_ver,
        packages=tuple(pkgs),
        toolchains=tuple(toolchains),
        pip_index_url=pip_idx if isinstance(pip_idx, str) else None,
        custom_opp_vendors=opp_vendors,
    )


def _parse_network_probe(raw: Any) -> NetworkProbeReport | None:
    if not isinstance(raw, Mapping):
        return None
    offline = raw.get("offline")
    elapsed = raw.get("elapsed_ms")
    if type(offline) is not bool or type(elapsed) is not int or elapsed < 0:
        return None
    raw_proxy = raw.get("proxy_env")
    proxy_env = (
        tuple(item for item in raw_proxy if isinstance(item, str))
        if isinstance(raw_proxy, (list, tuple))
        else ()
    )
    endpoints: list[NetworkEndpointProbe] = []
    raw_eps = raw.get("endpoints")
    if isinstance(raw_eps, (list, tuple)):
        for item in raw_eps:
            if not isinstance(item, Mapping):
                continue
            name = item.get("name")
            role = item.get("role")
            host = item.get("host")
            port = item.get("port")
            reachable = item.get("reachable")
            status = item.get("status")
            latency = item.get("latency_ms")
            detail = item.get("detail")
            if (
                not isinstance(name, str)
                or not isinstance(role, str)
                or role not in _VALID_NET_ROLES
                or not isinstance(host, str)
                or type(port) is not int
                or not 1 <= port <= 65535
                or type(reachable) is not bool
                or not isinstance(status, str)
                or status not in _VALID_NET_STATUSES
                or (latency is not None and (type(latency) is not int or latency < 0))
            ):
                continue
            endpoints.append(
                NetworkEndpointProbe(
                    name=name,
                    role=cast(NetworkEndpointRole, role),
                    host=host,
                    port=port,
                    reachable=reachable,
                    status=cast(NetworkEndpointStatus, status),
                    latency_ms=latency,
                    detail=detail if isinstance(detail, str) else "",
                )
            )
    return NetworkProbeReport(
        offline=offline,
        elapsed_ms=elapsed,
        proxy_env=proxy_env,
        endpoints=tuple(endpoints),
    )


def _evaluate_network_probe_recommendations(
    probe: NetworkProbeReport,
    *,
    env: Mapping[str, str],
    issues: list[PreflightIssue],
    recommended: dict[str, str],
) -> NetworkProbeReport:
    if probe.offline:
        return probe
    by_name = {ep.name: ep for ep in probe.endpoints}
    rec_mirrors: list[tuple[str, str]] = []

    hf = by_name.get("huggingface")
    hf_mirror = by_name.get("hf_mirror")
    modelscope = by_name.get("modelscope")
    if hf is not None and not hf.reachable:
        if hf_mirror is not None and hf_mirror.reachable:
            rec_mirrors.append(("huggingface", "https://hf-mirror.com"))
            if not _norm(env.get("HF_ENDPOINT")):
                recommended["HF_ENDPOINT"] = "https://hf-mirror.com"
                issues.append(
                    PreflightIssue(
                        code="network_endpoint_unreachable",
                        severity="warning",
                        detail=(
                            f"huggingface.co:{hf.port} is unreachable ({hf.status}), while "
                            f"hf-mirror.com is reachable ({hf_mirror.latency_ms} ms)."
                        ),
                        remediation=(
                            "Export HF_ENDPOINT=https://hf-mirror.com (or pull weights from "
                            "modelscope.cn) instead of waiting on huggingface.co."
                        ),
                        env_keys=("HF_ENDPOINT",),
                    )
                )
        elif modelscope is not None and modelscope.reachable:
            rec_mirrors.append(("model_hub", "https://modelscope.cn"))
            issues.append(
                PreflightIssue(
                    code="network_endpoint_unreachable",
                    severity="warning",
                    detail=(
                        f"huggingface.co:{hf.port} is unreachable ({hf.status}), while "
                        f"modelscope.cn is reachable ({modelscope.latency_ms} ms)."
                    ),
                    remediation="Pull model artifacts from modelscope.cn or stage them from the coordinator.",
                )
            )
    elif hf is not None and hf.reachable:
        rec_mirrors.append(("huggingface", "https://huggingface.co"))

    gh = by_name.get("github")
    gc = by_name.get("gitcode")
    if gh is not None and not gh.reachable:
        if gc is not None and gc.reachable:
            rec_mirrors.append(("git", "https://gitcode.com"))
            issues.append(
                PreflightIssue(
                    code="network_endpoint_unreachable",
                    severity="warning",
                    detail=(
                        f"github.com:{gh.port} is unreachable ({gh.status}), while "
                        f"gitcode.com is reachable ({gc.latency_ms} ms)."
                    ),
                    remediation=(
                        "Use gitcode.com mirrors or transfer upstream patches from the "
                        "coordinator instead of cloning github.com directly."
                    ),
                )
            )
        else:
            issues.append(
                PreflightIssue(
                    code="network_endpoint_unreachable",
                    severity="warning",
                    detail=f"github.com:{gh.port} is unreachable ({gh.status}).",
                    remediation="Stage upstream diffs or source archives from the coordinator workstation.",
                )
            )
    elif gh is not None and gh.reachable:
        rec_mirrors.append(("git", "https://github.com"))

    pip_ep = by_name.get("pip_index")
    if pip_ep is not None:
        if not pip_ep.reachable:
            issues.append(
                PreflightIssue(
                    code="pip_index_unreachable",
                    severity="warning",
                    detail=(
                        f"Configured pip index {pip_ep.host}:{pip_ep.port} is unreachable "
                        f"({pip_ep.status})."
                    ),
                    remediation=(
                        "Reuse preinstalled container packages or stage wheels/diffs from the "
                        "coordinator instead of running pip install."
                    ),
                )
            )
        else:
            rec_mirrors.append(("pip_index", f"{pip_ep.host}:{pip_ep.port}"))

    if any(ep.status == "proxy_auth_required" for ep in probe.endpoints):
        issues.append(
            PreflightIssue(
                code="proxy_auth_required",
                severity="warning",
                detail="Configured HTTP proxy returned HTTP 407 Proxy Authentication Required.",
                remediation=(
                    "Configure an authenticated local proxy forwarder or stage artifacts "
                    "offline from the coordinator."
                ),
            )
        )
    return replace(probe, recommended_mirrors=tuple(rec_mirrors))


def check_env(
    *,
    env: Mapping[str, str] | None = None,
    target: str | None = None,
    framework: str = "vllm-ascend",
    pid: int | None = None,
    check_shm: bool = False,
    shm_dir: Path | str = DEFAULT_SHM_DIR,
    stale_after_sec: int = DEFAULT_STALE_AFTER_SEC,
    max_shm_entries: int = DEFAULT_MAX_SHM_ENTRIES,
    enforce_eager: bool = False,
    enable_custom_ops: bool = False,
    multi_node: bool = False,
    enable_sleep_mode: bool = False,
    dynamic_shape_or_moe: bool = False,
    check_network: bool = False,
    network_timeout_s: float = 1.5,
    network_endpoints: Sequence[tuple[str, str, str, int]] | None = None,
    proc_root: Path | str = "/proc",
    remote_runner: RemoteEnvRunner | None = None,
) -> EnvCheckReport:
    """Run Ascend environment preflight locally or in-place on a remote target."""
    t0 = time.perf_counter()
    if pid is not None and (type(pid) is not int or pid <= 0):
        raise ValueError("pid must be a positive integer")
    if stale_after_sec < 0 or max_shm_entries < 1:
        raise ValueError("Shared-memory age must be nonnegative and the entry limit must be positive")
    if framework not in ENV_VALIDATORS:
        supported = ", ".join(sorted(ENV_VALIDATORS))
        raise ValueError(f"Unsupported framework {framework!r}; supported: {supported}")
    if not 0.2 <= float(network_timeout_s) <= 10.0:
        raise ValueError("network_timeout_s must be between 0.2 and 10.0 seconds")

    executed_remotely = False
    collected_env: Mapping[str, str]
    env_truncated = False
    mapped_op_api_dirs: tuple[str, ...] = ()
    stale_entries: tuple[StaleShmEntry, ...] = ()
    shm_scanned = 0
    shm_truncated = False
    host_probe: HostEnvProbe | None = None
    stack_inventory: StackInventory | None = None
    network_probe: NetworkProbeReport | None = None
    extra_issues: list[PreflightIssue] = []

    if target is not None:
        runner = remote_runner or _resolve_default_remote_runner()
        if runner is None:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            err = PreflightIssue(
                code="remote_runner_unavailable",
                severity="error",
                detail=f"Remote execution transport is unavailable for target {target!r}.",
                remediation=(
                    "Run `mindie-agent check env` directly inside the target container "
                    "or configure the mindie_agent.remote SSH transport."
                ),
            )
            return EnvCheckReport(
                schema="mindie-env-preflight/1",
                valid=False,
                status="invalid",
                framework="vllm-ascend",
                target=target,
                executed_remotely=False,
                pid_inspected=pid,
                elapsed_ms=elapsed_ms,
                conflicts=(err,),
                warnings=(),
                recommended_env=(),
                stale_hccl_shm=(),
                shm_entries_scanned=0,
                shm_truncated=False,
                deletion_authorized=False,
                host_probe=None,
            )

        payload = {
            "pid": pid,
            "observe_custom_ops": pid is not None,
            "check_shm": True,
            "collect_stack": True,
            "check_network_probe": check_network,
            "network_timeout_s": float(network_timeout_s),
            "network_endpoints": (
                [list(item) for item in network_endpoints]
                if network_endpoints is not None
                else None
            ),
            "shm_dir": str(shm_dir),
            "stale_after_sec": stale_after_sec,
            "max_shm_entries": max_shm_entries,
            "max_env_bytes": MAX_PROC_ENVIRON_BYTES,
        }
        remote_data = _remote_observations(target, runner, payload)
        executed_remotely = True
        if remote_data.get("schema") not in (
            "mindie-remote-env-probe/1", "mindie-remote-env-probe/2",
        ):
            remote_data = {}
        raw_observations = remote_data.get("schema") == "mindie-remote-env-probe/2"
        if pid is not None and raw_observations:
            mapped_op_api_dirs = _reported_names(remote_data.get("mapped_op_api_dirs")) or ()
        raw_env = remote_data.get("env")
        if (
            not isinstance(raw_env, Mapping)
            or any(not isinstance(k, str) or not isinstance(v, str) for k, v in raw_env.items())
            or type(remote_data.get("env_truncated")) is not bool
        ):
            extra_issues.append(PreflightIssue(
                code="remote_env_evidence_unavailable", severity="error",
                detail="Remote helper did not return a valid environment observation.",
                remediation="Verify the remote helper and rerun check env.",
            ))
            collected_env = {}
        else:
            collected_env = filter_allowed_env(raw_env)
            for extra_key in ("FLA_NPU_OPP_PATH", "HF_ENDPOINT"):
                if (extra_val := raw_env.get(extra_key)) is not None:
                    collected_env[extra_key] = extra_val
            env_truncated = remote_data["env_truncated"]

        raw_probe = remote_data.get("host_probe")
        if raw_observations:
            raw_probe = _normalize_remote_host_observations(raw_probe, collected_env)
        host_probe = _parse_host_env_probe(raw_probe)
        if host_probe is None or not isinstance(raw_probe, Mapping):
            extra_issues.append(PreflightIssue(
                code="remote_host_probe_unavailable", severity="error",
                detail="Remote helper did not return a valid host probe.",
                remediation="Verify host access and rerun check env.",
            ))
        else:
            if (
                raw_probe.get("container_status") != "ok" or raw_probe.get("davinci_status") != "ok"
                or host_probe.ulimit_nofile_soft is None or host_probe.ulimit_nofile_soft < -1
                or (multi_node and (host_probe.ulimit_memlock_kb is None or host_probe.ulimit_memlock_kb < -1))
                or host_probe.visible_devices_env != collected_env.get("ASCEND_RT_VISIBLE_DEVICES")
            ):
                extra_issues.append(PreflightIssue(
                    code="remote_host_evidence_incomplete", severity="error",
                    detail="Remote device inventory, environment, or resource limit evidence is incomplete.",
                    remediation="Verify device and resource visibility on the target.",
                ))
            if (
                raw_probe.get("shm_capacity_status") != "ok"
                or host_probe.shm_total_mb is None or host_probe.shm_total_mb < 0
                or host_probe.shm_free_mb is None
                or not 0 <= host_probe.shm_free_mb <= host_probe.shm_total_mb
            ):
                extra_issues.append(PreflightIssue(
                    code="shm_capacity_unavailable", severity="error",
                    detail="Remote shared-memory capacity could not be verified.",
                    remediation="Verify that the shared-memory mount is accessible.",
                ))

        raw_shm = (
            _normalize_remote_shm_rows(
                remote_data.get("shm_rows"), remote_data.get("shm_observed_at"),
                shm_dir=str(shm_dir), stale_after_sec=stale_after_sec, max_entries=max_shm_entries,
            )
            if raw_observations else remote_data.get("stale_hccl_shm")
        )
        raw_scanned = remote_data.get("shm_entries_scanned")
        raw_truncated = remote_data.get("shm_truncated")
        if (
            remote_data.get("shm_enumeration_status") != "ok"
            or raw_truncated is not False
            or type(raw_scanned) is not int or not 0 <= raw_scanned <= max_shm_entries
            or not isinstance(raw_shm, (list, tuple)) or len(raw_shm) != raw_scanned
            or any(
                not isinstance(item, Mapping)
                or not isinstance(item.get("path"), str) or not item["path"]
                or type(item.get("size_bytes")) is not int or item["size_bytes"] < 0
                or type(item.get("age_seconds")) is not int or item["age_seconds"] < 0
                or type(item.get("stale_candidate")) is not bool
                or not isinstance(item.get("suggested_cleanup_cmd"), str)
                or item.get("deletion_authorized") is not False
                for item in raw_shm
            )
        ):
            extra_issues.append(PreflightIssue(
                code="shm_inventory_incomplete", severity="error",
                detail="Remote HCCL shared-memory inventory could not be confirmed.",
                remediation="Verify the mount or increase the HCCL inventory limit and retry.",
            ))
            shm_truncated = raw_truncated is True
        else:
            stale_entries = tuple(
                StaleShmEntry(
                    path=item["path"], size_bytes=item["size_bytes"], age_seconds=item["age_seconds"],
                    stale_candidate=item["stale_candidate"], deletion_authorized=False,
                    suggested_cleanup_cmd=item["suggested_cleanup_cmd"],
                )
                for item in raw_shm
            )
            shm_scanned = raw_scanned
        stack_inventory = _parse_stack_inventory(remote_data.get("stack_inventory"))
        if check_network:
            network_probe = _parse_network_probe(remote_data.get("network_probe"))
            if network_probe is None:
                extra_issues.append(
                    PreflightIssue(
                        code="network_probe_unavailable",
                        severity="warning",
                        detail="Remote helper did not return a valid network reachability probe.",
                        remediation="Run `mindie-agent check env --network` directly on the target.",
                    )
                )
    else:
        if pid is not None:
            collected_env, env_truncated = read_proc_environ(pid, proc_root=proc_root)
            mapped_op_api_dirs = tuple(_mapped_op_api_dirs(
                pid, collected_env.get("ASCEND_CUSTOM_OPP_PATH", ""), str(proc_root),
            ))
        elif env is not None:
            collected_env = env
        else:
            collected_env = os.environ

        if check_shm:
            shm_res = inspect_stale_hccl_shm(
                shm_dir=shm_dir,
                stale_after_sec=stale_after_sec,
                max_entries=max_shm_entries,
            )
            stale_entries = shm_res.entries
            shm_scanned = shm_res.entries_scanned
            shm_truncated = shm_res.truncated

        if env is None or pid is not None:
            probe_data = _normalize_remote_host_observations(
                _host_observations(collected_env, str(shm_dir)), collected_env,
            )
            host_probe = _parse_host_env_probe(probe_data)
            stack_inventory = _parse_stack_inventory(_collect_stack_inventory(collected_env))
            if check_shm and (host_probe is None or host_probe.shm_total_mb is None):
                extra_issues.append(PreflightIssue(
                    code="shm_capacity_unavailable", severity="error",
                    detail="Local shared-memory capacity could not be verified.",
                    remediation="Verify that the shared-memory mount is accessible.",
                ))

        if check_network:
            network_probe = _parse_network_probe(
                _probe_network_endpoints(
                    collected_env,
                    endpoints=network_endpoints,
                    timeout_s=float(network_timeout_s),
                )
            )

    validator = ENV_VALIDATORS[framework]
    rule_issues, base_recommended = validator(
        collected_env,
        enforce_eager=enforce_eager,
        enable_custom_ops=enable_custom_ops,
        mapped_op_api_dirs=mapped_op_api_dirs,
        multi_node=multi_node,
        enable_sleep_mode=enable_sleep_mode,
        dynamic_shape_or_moe=dynamic_shape_or_moe,
    )
    recommended_map = dict(base_recommended)

    if env_truncated:
        extra_issues.append(
            PreflightIssue(
                code="env_scan_incomplete",
                severity="error",
                detail=f"Environment scan for PID {pid} exceeded {MAX_PROC_ENVIRON_BYTES} bytes.",
                remediation="Reduce the process environment size, restart the workload, and rerun check env with its new PID.",
            )
        )

    if host_probe is not None:
        _check_host_probe_rules(
            host_probe,
            multi_node=multi_node,
            issues=extra_issues,
            env=collected_env,
            recommended=recommended_map,
        )

    if network_probe is not None:
        network_probe = _evaluate_network_probe_recommendations(
            network_probe,
            env=collected_env,
            issues=extra_issues,
            recommended=recommended_map,
        )

    recommended_env = tuple(sorted(recommended_map.items()))

    # Leave space in the inline result for conflicts, host facts and receipt metadata.
    shm_detail_budget = 4096
    shm_sample: list[StaleShmEntry] = []
    for entry in stale_entries:
        shm_detail_budget -= len(json.dumps(asdict(entry))) + 1
        if shm_detail_budget < 0:
            break
        shm_sample.append(entry)
    stale_candidates = [item for item in stale_entries if item.stale_candidate]
    if stale_candidates:
        sample_cmds = "; ".join(
            item.suggested_cleanup_cmd for item in shm_sample[:3] if item.stale_candidate
        )
        extra_issues.append(
            PreflightIssue(
                code="stale_hccl_shm_detected",
                severity="warning",
                detail=(
                    f"Detected {len(stale_candidates)} stale /dev/shm/hccl* candidate(s) "
                    f"older than {stale_after_sec}s (read-only inspection; deletion_authorized=False)."
                ),
                remediation=(
                    "Verify no live HCCL jobs use these segments before manually removing them."
                    + (f" Sample cleanup commands: {sample_cmds}" if sample_cmds else "")
                ),
            )
        )
    if len(shm_sample) < len(stale_entries):
        extra_issues.append(PreflightIssue(
            code="shm_details_truncated",
            severity="warning",
            detail=f"Showing {len(shm_sample)} of {shm_scanned} inspected HCCL entries.",
            remediation="Inspect the shared-memory directory for the full list.",
        ))

    all_issues = (*rule_issues, *extra_issues)
    conflicts = tuple(item for item in all_issues if item.severity == "error")
    warnings = tuple(item for item in all_issues if item.severity == "warning")
    valid = len(conflicts) == 0
    status: Literal["ok", "warning", "invalid"] = "invalid" if conflicts else ("warning" if warnings else "ok")
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    return EnvCheckReport(
        schema="mindie-env-preflight/1",
        valid=valid,
        status=status,
        framework="vllm-ascend",
        target=target,
        executed_remotely=executed_remotely,
        pid_inspected=pid,
        elapsed_ms=elapsed_ms,
        conflicts=conflicts,
        warnings=warnings,
        recommended_env=recommended_env,
        stale_hccl_shm=tuple(shm_sample),
        shm_entries_scanned=shm_scanned,
        shm_truncated=shm_truncated,
        deletion_authorized=False,
        host_probe=host_probe,
        stack_inventory=stack_inventory,
        network_probe=network_probe,
    )


def _comm_conflict(code: str, detail: str, remediation: str) -> PreflightIssue:
    return PreflightIssue(code, "error", detail, remediation)


def _comm_int(value: str) -> int:
    if not re.fullmatch(r"[0-9]{1,10}", value):
        raise ValueError("Expected a nonnegative integer of up to ten digits")
    return int(value)


def _rank_observation(env: Mapping[str, str], multi_node: bool) -> tuple[CommObservation, int | None, int | None]:
    values = {key: env[key] for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE") if key in env}
    try:
        parsed = {key: _comm_int(value) for key, value in values.items()}
        world, rank, local = (parsed.get(key) for key in ("WORLD_SIZE", "RANK", "LOCAL_RANK"))
        if world == 0 or (world is not None and any(r is not None and r >= world for r in (rank, local))):
            raise ValueError("WORLD_SIZE must be positive and each rank must be less than WORLD_SIZE")
        if world == 1 and multi_node:
            raise ValueError("A multi-node deployment requires WORLD_SIZE greater than one")
    except ValueError as exc:
        issue = _comm_conflict("invalid_rank_config", str(exc), "Set WORLD_SIZE, RANK and LOCAL_RANK for this worker.")
        return CommObservation("rank", "checked", (str(exc),), issue), None, None

    evidence = tuple(f"{key}={value}" for key, value in parsed.items())
    if rank is not None and world is not None:
        return CommObservation("rank", "checked", evidence), world, local
    detail = "RANK and WORLD_SIZE are required to verify rank assignment."
    return CommObservation("rank", "unavailable", (*evidence, detail)), world, local


def _valid_rendezvous_address(address: str) -> bool:
    try:
        ipaddress.ip_address(address)
    except ValueError:
        return len(address) <= 253 and all(
            re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", label)
            for label in address.removesuffix(".").split(".")
        )
    return True


def _rendezvous_observation(
    env: Mapping[str, str], world_size: int | None, multi_node: bool,
) -> CommObservation:
    address, port = env.get("MASTER_ADDR"), env.get("MASTER_PORT")
    if address is None and port is None and world_size == 1 and not multi_node:
        return CommObservation("rendezvous", "skipped", ("Single-rank run with no rendezvous configured.",))
    if address is None and port is None:
        return CommObservation("rendezvous", "unavailable", ("MASTER_ADDR and MASTER_PORT are unset.",))
    try:
        if address is None or port is None or not _valid_rendezvous_address(address) or not 1 <= _comm_int(port) <= 65535:
            raise ValueError("Set a valid MASTER_ADDR and MASTER_PORT (1–65535).")
        if multi_node and is_loopback_value(address):
            raise ValueError("Use a non-loopback MASTER_ADDR for a multi-node deployment.")
    except ValueError as exc:
        issue = _comm_conflict("invalid_rendezvous", str(exc), "Configure the same rendezvous on all workers.")
        return CommObservation("rendezvous", "checked", (str(exc),), issue)
    return CommObservation("rendezvous", "checked", (f"MASTER_ADDR={address}", f"MASTER_PORT={port}"))


def _nic_observation(env: Mapping[str, str], names: tuple[str, ...] | None, multi_node: bool) -> CommObservation:
    if "HCCL_IF_IP" in env:
        return CommObservation(
            "nic", "unavailable",
            ("HCCL_IF_IP takes precedence. Its host interface binding was not observed.",),
        )
    selected = env.get("HCCL_SOCKET_IFNAME")
    if selected is None:
        return CommObservation("nic", "unavailable", ("HCCL_SOCKET_IFNAME is unset. Automatic selection is runtime-dependent.",))
    if names is None:
        return CommObservation("nic", "unavailable", ("Host network interface inventory is unavailable.",))
    # HCCL supports a comma-separated list of interface prefixes, exact (=) and exclusion (^) selectors.
    excluded = selected.startswith("^")
    selectors = selected.removeprefix("^")
    exact = selectors.startswith("=")
    filters = selectors.removeprefix("=").split(",")
    matched = tuple(
        name for name in names
        if (not multi_node or not is_loopback_value(name))
        and (any(name == item if exact else name.startswith(item) for item in filters) != excluded)
    )
    if all(filters) and matched:
        return CommObservation("nic", "checked", ("Matching host interfaces: " + ", ".join(matched),))
    detail = "HCCL_SOCKET_IFNAME selects no eligible host interface."
    issue = _comm_conflict("hccl_nic_not_found", detail, "Select an available interface for this worker.")
    return CommObservation("nic", "checked", (detail,), issue)


def _hccl_observation(env: Mapping[str, str], multi_node: bool) -> CommObservation:
    keys = tuple(sorted(key for key in env if key.startswith("HCCL_")))
    invalid: list[str] = []
    for key, minimum, maximum in (
        ("HCCL_CONNECT_TIMEOUT", 120, 7200),
        ("HCCL_EXEC_TIMEOUT", 0, 9_999_999_999),
        ("HCCL_BUFFSIZE", 1, 9_999_999_999),
    ):
        if key in env and (not re.fullmatch(r"[0-9]{1,10}", env[key]) or not minimum <= int(env[key]) <= maximum):
            invalid.append(key)
    if "HCCL_IF_IP" in env:
        try:
            address = ipaddress.ip_address(env["HCCL_IF_IP"])
            if address.is_unspecified or (multi_node and address.is_loopback):
                raise ValueError("HCCL_IF_IP must identify a usable host address")
        except ValueError:
            invalid.append("HCCL_IF_IP")
    evidence = ("Configured HCCL variables: " + ", ".join(keys),) if keys else ("No HCCL overrides are set.",)
    issue = None
    if invalid:
        issue = _comm_conflict(
            "invalid_hccl_env", "Invalid HCCL configuration: " + ", ".join(invalid),
            "Verify timeout and buffer ranges for the target CANN release and set a usable literal HCCL_IF_IP.",
        )
    return CommObservation("hccl_env", "checked", evidence, issue)


def _device_observation(host: HostEnvProbe | None, local_rank: int | None) -> CommObservation:
    if host is None:
        return CommObservation("devices", "unavailable", ("Ascend device inventory is unavailable.",))
    devices = host.davinci_devices
    indices = _runtime_device_ids(host)
    visible = indices
    visibility = host.visible_devices_env
    try:
        if visibility is not None:
            visible = parse_visible_devices(visibility) if visibility.strip() else ()
        if not set(visible).issubset(indices):
            raise ValueError("ASCEND_RT_VISIBLE_DEVICES refers to unavailable logical device IDs.")
        if devices and local_rank is not None and local_rank >= len(visible):
            raise ValueError("LOCAL_RANK exceeds the visible device count.")
    except ValueError as exc:
        issue = _comm_conflict("invalid_device_mapping", str(exc), "Align LOCAL_RANK and ASCEND_RT_VISIBLE_DEVICES with the runtime's logical device IDs.")
        return CommObservation("devices", "checked", (str(exc),), issue)
    if not devices:
        return CommObservation("devices", "unavailable", ("No Ascend device nodes were observed.",))
    return CommObservation("devices", "checked", ("Visible Ascend device IDs: " + ", ".join(map(str, visible)),))


def _shm_observation(
    host: HostEnvProbe | None, scan_status: str, scanned: int | None,
) -> CommObservation:
    if scan_status == "not_requested":
        return CommObservation("shm", "skipped", ("Shared-memory inspection was disabled.",))
    if host is None or host.shm_total_mb is None or host.shm_free_mb is None:
        return CommObservation("shm", "unavailable", ("Shared-memory capacity is unavailable.",))
    capacity = f"Shared memory: {host.shm_free_mb} MiB free of {host.shm_total_mb} MiB."
    if scan_status != "ok" or scanned is None:
        return CommObservation("shm", "unavailable", (capacity, "HCCL shared-memory inventory is incomplete."))
    issue = None
    if host.is_container and host.shm_total_mb < 1024:
        issue = _comm_conflict(
            "shm_size_too_small", "Container shared memory is smaller than 1024 MiB.",
            "Recreate the container with a larger shared-memory mount.",
        )
    elif host.shm_free_mb == 0:
        issue = _comm_conflict("shm_exhausted", "No MiB of shared memory is free.", "Free shared memory or increase the mount size.")
    return CommObservation("shm", "checked", (capacity, f"HCCL entries observed: {scanned}."), issue)


def _reported_names(raw: object) -> tuple[str, ...] | None:
    if isinstance(raw, list) and all(isinstance(name, str) for name in raw):
        return tuple(raw)
    return None


def check_comm(
    *,
    target: str | None = None,
    pid: int | None = None,
    env_overrides: Mapping[str, str] | None = None,
    multi_node: bool = False,
    check_shm: bool = True,
    shm_dir: Path | str = DEFAULT_SHM_DIR,
    remote_runner: RemoteEnvRunner | None = None,
) -> CommCheckReport:
    """Inspect communication prerequisites without initializing HCCL or connecting to peers."""
    if pid is not None and (type(pid) is not int or pid <= 0):
        raise ValueError("pid must be a positive integer")
    if target == "local":
        target = None

    if target is None:
        env, truncated = read_proc_environ(pid) if pid is not None else (dict(os.environ), False)
        raw_host = _host_observations(env, str(shm_dir) if check_shm else None)
        network = _network_inventory()
        scan_status = "not_requested"
        scanned = None
        if check_shm:
            scan_status = "failed"
            try:
                scan = inspect_stale_hccl_shm(shm_dir)
            except HcclShmScanError as exc:
                scan_status = exc.error_code
            else:
                scan_status = "incomplete" if scan.truncated else "ok"
                scanned = scan.entries_scanned
    else:
        runner = remote_runner or _resolve_default_remote_runner()
        if runner is None:
            raise PreconditionError(
                "REMOTE_RUNNER_UNAVAILABLE", "Remote communication evidence is unavailable.",
                "Configure the remote target or run check comm directly on that host.",
            )
        raw = _remote_observations(target, runner, {
            "pid": pid, "check_shm": check_shm, "shm_dir": str(shm_dir),
            "check_network": True, "observe_shm_capacity": check_shm,
        })
        raw_env = raw.get("env")
        network = raw.get("network_inventory")
        raw_truncated = raw.get("env_truncated")
        raw_status = raw.get("shm_enumeration_status")
        raw_scanned = raw.get("shm_entries_scanned")
        expected_statuses = ("ok", "incomplete", "failed") if check_shm else ("not_requested",)
        if (
            raw.get("schema") != "mindie-remote-env-probe/2"
            or not isinstance(raw_env, dict) or any(type(k) is not str or type(v) is not str for k, v in raw_env.items())
            or not isinstance(network, dict) or type(raw_truncated) is not bool
            or type(raw_status) is not str or raw_status not in expected_statuses
            or type(raw_scanned) is not int or not 0 <= raw_scanned <= (DEFAULT_MAX_SHM_ENTRIES if check_shm else 0)
        ):
            raise PreconditionError(
                "COMM_EVIDENCE_UNAVAILABLE", "The remote helper did not return valid communication evidence.",
                "Verify access to the target and rerun check comm.",
            )
        env, truncated = raw_env, raw_truncated
        raw_host = raw.get("host_probe")
        scan_status, scanned = raw_status, raw_scanned
    host = _parse_host_env_probe(_normalize_remote_host_observations(raw_host, env))
    if isinstance(raw_host, Mapping) and raw_host.get("davinci_devices") is None:
        device_host = None
    else:
        device_host = host

    filtered_env = filter_allowed_env(env)
    if env_overrides is not None:
        filtered_env.update(filter_allowed_env(env_overrides))
    rank, world, local_rank = _rank_observation(filtered_env, multi_node)
    rendezvous = _rendezvous_observation(filtered_env, world, multi_node)
    nic = _nic_observation(filtered_env, _reported_names(network.get("interfaces")), multi_node)
    hccl = _hccl_observation(filtered_env, multi_node)
    if truncated:
        unavailable = ("Process environment exceeded the inspection limit.",)
        rank = CommObservation("rank", "unavailable", unavailable)
        rendezvous = CommObservation("rendezvous", "unavailable", unavailable)
        nic = CommObservation("nic", "unavailable", unavailable)
        hccl = CommObservation("hccl_env", "unavailable", unavailable)
        local_rank = None

    rdma = _reported_names(network.get("rdma"))
    if rdma:
        topology = CommObservation("topology", "checked", ("Host RDMA device inventory: " + ", ".join(rdma),))
    else:
        detail = network.get("error")
        topology = CommObservation(
            "topology", "unavailable",
            (detail if isinstance(detail, str) else "No host RDMA devices were observed.",),
        )
    observations = (
        rank, rendezvous, nic, hccl, _shm_observation(host, scan_status, scanned),
        _device_observation(device_host, local_rank), topology,
        CommObservation("connectivity", "skipped", ("Read-only preflight performs no peer connections or collectives.",)),
    )
    status: Literal["ready", "incomplete", "invalid"] = (
        "invalid" if any(item.issue is not None for item in observations)
        else "incomplete" if any(item.status == "unavailable" for item in observations)
        else "ready"
    )
    return CommCheckReport("mindie-comm-preflight/1", status, target, target is not None, pid, observations)
