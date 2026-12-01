# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Read-only `/dev/shm/hccl*` hygiene inspection (`COOC-30`).

[Role] Inspect stale HCCL shared-memory segments under `/dev/shm` without ever mutating
or deleting files; exposes `deletion_authorized=False` at both type and runtime level.
[Invariants]
- Strictly zero `torch` / `torch_npu` imports and zero filesystem writes/deletions.
- Uses `os.scandir` + `follow_symlinks=False` (`lstat`) so symlinks are never traversed.
- Enforces `max_entries` cap (default 200) and always precedes `except OSError:` with
  `except TimeoutError: raise`.
[Timeouts & Locks] Single bounded directory scan; zero locks acquired.
[Side-Effect Policy] Strictly read-only.
"""

from __future__ import annotations

import os
import posixpath
import shlex
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from mindie_agent.check.api import StaleShmEntry
from mindie_agent.core.outcome import EffectState, ExitCode, MindieCoreError

__all__ = (
    "DEFAULT_SHM_DIR",
    "DEFAULT_STALE_AFTER_SEC",
    "DEFAULT_MAX_SHM_ENTRIES",
    "HcclShmScanError",
    "HcclShmScanResult",
    "inspect_stale_hccl_shm",
)

DEFAULT_SHM_DIR: str = "/dev/shm"
DEFAULT_STALE_AFTER_SEC: int = 900
DEFAULT_MAX_SHM_ENTRIES: int = 200


class HcclShmScanError(MindieCoreError):
    """Loud-fail error raised when `/dev/shm` cannot be scanned (`MA-P1-03`)."""

    def __init__(self, shm_dir: str, original_exc: OSError) -> None:
        super().__init__(
            f"Failed to scan HCCL shared-memory directory {shm_dir!r}: {original_exc}",
            error_code="HCCL_SHM_SCAN_FAILED",
            remediation=(
                f"Verify that {shm_dir!r} exists, is a directory, and is readable by the current user."
            ),
            reportable=False,
            exit_code=ExitCode.RUNTIME_ERROR,
            effect_state=EffectState.NOT_APPLIED,
            retryable=False,
            native_escape_hint=f"ls -la {shlex.quote(shm_dir)}",
        )
        self.shm_dir = shm_dir
        self.original_error = f"{type(original_exc).__name__}: {original_exc}"


@dataclass(frozen=True, slots=True)
class HcclShmScanResult:
    """Bounded read-only scan result for `/dev/shm/hccl*` entries."""

    entries: tuple[StaleShmEntry, ...]
    entries_scanned: int
    truncated: bool
    deletion_authorized: Literal[False] = False


def _format_cleanup_cmd(shm_dir: str, entry_name: str) -> str:
    full_path = posixpath.join(shm_dir.rstrip("/") or "/", entry_name)
    return f"rm -f -- {shlex.quote(full_path)}"


def inspect_stale_hccl_shm(
    shm_dir: Path | str = DEFAULT_SHM_DIR,
    *,
    stale_after_sec: int = DEFAULT_STALE_AFTER_SEC,
    max_entries: int = DEFAULT_MAX_SHM_ENTRIES,
    now_epoch: float | None = None,
) -> HcclShmScanResult:
    """Scan `shm_dir` read-only for `hccl*` entries and flag stale candidates.

    Never deletes or modifies any file; `deletion_authorized` is permanently `False`.
    """
    if stale_after_sec < 0:
        raise ValueError(f"stale_after_sec must be >= 0, got {stale_after_sec}")
    if max_entries <= 0:
        raise ValueError(f"max_entries must be > 0, got {max_entries}")

    shm_path = Path(shm_dir)
    shm_str = str(shm_dir)
    now = time.time() if now_epoch is None else float(now_epoch)

    entries: list[StaleShmEntry] = []
    scanned = 0
    truncated = False

    try:
        scanner = os.scandir(shm_path)
    except TimeoutError:
        raise
    except OSError as exc:
        raise HcclShmScanError(shm_str, exc) from exc

    with scanner:
        for entry in scanner:
            if not entry.name.lower().startswith("hccl"):
                continue
            if scanned >= max_entries:
                truncated = True
                break
            try:
                st = entry.stat(follow_symlinks=False)
            except TimeoutError:
                raise
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise HcclShmScanError(shm_str, exc) from exc
            scanned += 1
            age_seconds = max(0, int(now - st.st_mtime))
            is_stale = age_seconds > stale_after_sec
            cleanup_cmd = _format_cleanup_cmd(shm_str, entry.name) if is_stale else ""
            entries.append(
                StaleShmEntry(
                    path=posixpath.join(shm_str.rstrip("/") or "/", entry.name),
                    size_bytes=max(0, int(st.st_size)),
                    age_seconds=age_seconds,
                    stale_candidate=is_stale,
                    deletion_authorized=False,
                    suggested_cleanup_cmd=cleanup_cmd,
                )
            )

    entries.sort(key=lambda item: (-int(item.stale_candidate), -item.age_seconds, item.path))
    return HcclShmScanResult(
        entries=tuple(entries),
        entries_scanned=scanned,
        truncated=truncated,
        deletion_authorized=False,
    )
