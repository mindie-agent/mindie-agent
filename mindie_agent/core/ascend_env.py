# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Host-side Ascend device masks, toolkit discovery, and environment decoding."""

from __future__ import annotations

import os
import platform
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from mindie_agent.contracts.ascend_topology import (
    normalize_a3_dual_die_phy_ids as normalize_a3_dual_die_phy_ids,
)

ALLOWED_REMOTE_ENV_PREFIXES = (
    "ASCEND_",
    "HCCL_",
    "LCCL_",
    "ATB_",
    "VLLM_",
    "PYTORCH_NPU_",
    "TORCH_NPU_",
    "GLOO_",
    "TP_",
    "MASTER_",
    "NPU_",
    "DUMP_GE_",
    "COMPILE_CUSTOM_",
    "CANN_",
)
ALLOWED_REMOTE_ENV_EXACT = frozenset(
    {"RANK", "LOCAL_RANK", "WORLD_SIZE", "LD_LIBRARY_PATH", "PATH"}
)
SECRET_ENV_KEY_RE = re.compile(
    r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH|COOKIE|PRIVATE", re.I
)
_ASCII_ID = re.compile(r"[0-9]+")
_DEVICE_NODE = re.compile(r"(?:/dev/)?davinci([0-9]+)")
_ARCH_DIRS: tuple[str, ...] = ("aarch64-linux", "x86_64-linux")


def parse_visible_devices(
    value: str | Sequence[int | str],
    *,
    allow_ranges: bool = False,
    duplicates: Literal["reject", "deduplicate", "keep"] = "reject",
    empty_entries: Literal["reject", "skip"] = "reject",
    max_id: int | None = None,
    max_devices: int = 4096,
) -> tuple[int, ...]:
    """Parse ordered IDs, with inclusive ranges and explicit CSV policies."""
    if duplicates not in ("reject", "deduplicate", "keep") or empty_entries not in (
        "reject",
        "skip",
    ):
        raise ValueError("Unknown visible-device parsing policy")
    if max_devices < 0 or (max_id is not None and max_id < 0):
        raise ValueError("Visible-device bounds must be nonnegative")
    tokens = value.split(",") if isinstance(value, str) else value
    ids: list[int] = []
    seen: set[int] = set()
    for raw in tokens:
        token = str(raw).strip()
        if not token and empty_entries == "skip":
            continue
        first, separator, last = token.partition("-")
        if not _ASCII_ID.fullmatch(first) or (
            separator
            and not (allow_ranges and isinstance(value, str) and _ASCII_ID.fullmatch(last))
        ):
            raise ValueError(f"Invalid device ID or range: {token!r}")
        low = int(first)
        high = int(last) if separator else low
        if high < low or (max_id is not None and high > max_id) or high - low + 1 > max_devices:
            raise ValueError(f"Out-of-bounds device ID or range: {token!r}")
        for phy_id in range(low, high + 1):
            if phy_id in seen:
                if duplicates == "reject":
                    raise ValueError(f"Duplicate device ID: {phy_id}")
                if duplicates == "deduplicate":
                    continue
            if len(ids) == max_devices:
                raise ValueError("Too many visible devices")
            seen.add(phy_id)
            ids.append(phy_id)
    return tuple(ids)


def match_davinci_device(value: str | os.PathLike[str]) -> int | None:
    """Decode a /dev/davinci<N> path or its basename."""
    match = _DEVICE_NODE.fullmatch(os.fspath(value))
    return int(match[1]) if match else None


def candidate_cann_roots(
    cann_root: str | os.PathLike[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    ascend_base: str | os.PathLike[str] = "/usr/local/Ascend",
    version_glob: str = "cann-*",
) -> tuple[Path, ...]:
    """List toolkit candidates in precedence order, including explicit missing paths."""
    env = os.environ if environ is None else environ
    candidates = [Path(cann_root).expanduser()] if cann_root is not None else []
    for key in ("MINDIE_CANN_ROOT", "ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        if raw := (env.get(key) or "").strip():
            candidates.append(Path(raw).expanduser())
    base = Path(ascend_base)
    candidates.append(base / "cann")
    candidates.extend(sorted(base.glob(version_glob), reverse=True))
    candidates.append(base / "ascend-toolkit" / "latest")
    unique: dict[Path, None] = dict.fromkeys(candidates)
    return tuple(unique)


def discover_cann_root(
    cann_root: str | os.PathLike[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    ascend_base: str | os.PathLike[str] = "/usr/local/Ascend",
    version_glob: str = "cann-*",
) -> Path | None:
    """Find the first installed directory. An explicit root is authoritative."""
    if cann_root is not None:
        explicit = Path(cann_root).expanduser()
        return explicit if explicit.is_dir() else None
    return next(
        (
            path
            for path in candidate_cann_roots(
                environ=environ, ascend_base=ascend_base, version_glob=version_glob
            )
            if path.is_dir()
        ),
        None,
    )


def preferred_cann_arch_dirs(host_machine: str | None = None) -> tuple[str, ...]:
    machine = (host_machine or platform.machine()).lower()
    return _ARCH_DIRS[::-1] if machine in {"x86_64", "amd64"} else _ARCH_DIRS


def discover_cann_arch_dir(
    root: str | os.PathLike[str],
    *,
    host_machine: str | None = None,
) -> Path | None:
    return next(
        (
            path
            for name in preferred_cann_arch_dirs(host_machine)
            if (path := Path(root) / name).is_dir()
        ),
        None,
    )


def decode_proc_environ(raw: bytes, *, truncated: bool = False) -> dict[str, str]:
    """Decode NUL-separated name/value pairs, excluding a partial final field when capped."""
    entries = raw.split(b"\0")
    if truncated:
        entries.pop()
    environ: dict[str, str] = {}
    for entry in entries:
        key, sep, value = entry.partition(b"=")
        if sep and (name := key.decode("utf-8", errors="replace").strip()):
            environ[name] = value.decode("utf-8", errors="replace")
    return environ


def filter_allowed_env(raw_env: Mapping[str, str]) -> dict[str, str]:
    """Apply the remote environment allowlist and reject secret-bearing names."""
    return {
        key: str(value)
        for raw_key, value in raw_env.items()
        if (
            (key := raw_key.strip()) in ALLOWED_REMOTE_ENV_EXACT
            or key.startswith(ALLOWED_REMOTE_ENV_PREFIXES)
        )
        and not SECRET_ENV_KEY_RE.search(key)
    }
