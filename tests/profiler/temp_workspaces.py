# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Process-wide registry for temporary test workspaces.

[Role]
  Create short-root and probe workspaces that are always reclaimed, including
  when an assertion, timeout, or interrupt skips a test's own ``finally``.

[Invariants]
  * Every path is absolute once registered; release is idempotent.
  * Cleanup removes only registered roots and never follows a symlink out of
    one; ``atexit`` drains the registry for non-pytest callers as well.
  * A path leaves the registry only after ``shutil.rmtree`` confirms absence,
    so transient Windows handle contention is retried by the next drain.
  * A released root is never re-registered by cleanup itself.

[Timeouts & Locks]
  One process-local ``RLock`` around the registry; no timers or sleeps.

[Side-Effect Policy]
  Writes only directories created under the caller-selected base.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
import threading
from pathlib import Path

_LOCK = threading.RLock()
_LIVE: set[str] = set()


def register_temp_workspace(path: str | os.PathLike[str]) -> Path:
    """Track ``path`` so fixture and ``atexit`` cleanup both remove it."""

    absolute = os.path.abspath(os.fspath(path))
    with _LOCK:
        _LIVE.add(absolute)
    return Path(absolute)


def make_temp_workspace(
    prefix: str,
    *,
    base: str | os.PathLike[str] | None = None,
) -> Path:
    """Create and register a fresh temporary directory."""

    return register_temp_workspace(tempfile.mkdtemp(prefix=prefix, dir=base))


def release_temp_workspace(path: str | os.PathLike[str]) -> None:
    """Remove one workspace; keep it registered until removal is confirmed."""

    absolute = os.path.abspath(os.fspath(path))
    shutil.rmtree(absolute, ignore_errors=True)
    if os.path.lexists(absolute):
        return
    with _LOCK:
        _LIVE.discard(absolute)


def release_all_temp_workspaces() -> int:
    """Remove every registered workspace and return the reclaimed count."""

    with _LOCK:
        paths = sorted(_LIVE, key=len, reverse=True)
    released = 0
    for path in paths:
        shutil.rmtree(path, ignore_errors=True)
        if os.path.lexists(path):
            continue  # Keep it registered so the next atexit drain retries.
        with _LOCK:
            _LIVE.discard(path)
        released += 1
    return released


def live_temp_workspaces() -> tuple[str, ...]:
    with _LOCK:
        return tuple(sorted(_LIVE))


atexit.register(release_all_temp_workspaces)
