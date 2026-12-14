# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Centralized package asset paths, shared static presets, and atomic JSON output.

[Role]
  Provide the single root-anchored locator for packaged ``data/``,
  ``knowledge/``, and ``bench/`` JSON assets, together with the package
  version constant, CLI JSON size ceiling, and atomic JSON emission helper so
  every domain subpackage resolves assets cleanly without upward imports.

[Invariants]
  * Pure stdlib module importing only ``errors``; zero imports of ``torch``,
    ``torch_npu``, ``mindie_sim``, or higher profiler subpackages.
  * Package asset lookups never mutate packaged JSON files on disk.

[Timeouts & Locks]
  Small read-only JSON loads cached via ``functools.lru_cache``; atomic report
  writes use ``tempfile.mkstemp`` + ``os.fsync`` + ``os.replace``.

[Side-Effect Policy]
  Read-only except for explicit ``write_json_atomic`` / ``emit_json`` calls.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

from .errors import ProfilerUsageError

PROFILER_VERSION = "0.5.18"
MAX_JSON_INPUT_BYTES = 32 * 1024 * 1024
PROFILES_SCHEMA = "mindie-bench-profiles/1"


def profiler_root() -> Path:
    """Return the installed ``mindie_profiler`` package root directory."""
    return Path(__file__).resolve().parents[1]


def data_dir() -> Path:
    """Return ``<mindie_profiler>/data``."""
    return profiler_root() / "data"


def knowledge_dir() -> Path:
    """Return ``<mindie_profiler>/knowledge``."""
    return data_dir()


def guard_packaged_resource_write(destination: str | Path) -> Path:
    """Resolve the destination and protect installed package resources."""
    resolved = Path(destination).expanduser().resolve()
    for root in (data_dir(), knowledge_dir(), profiler_root().parent):
        if resolved.is_relative_to(root.resolve()):
            raise ProfilerUsageError(f"Packaged resources are read-only: {resolved}")
    return resolved


def data_file(name: str) -> Path:
    """Return ``<mindie_profiler>/data/<name>``."""
    return data_dir() / name


def knowledge_file(name: str) -> Path:
    """Return ``<mindie_profiler>/knowledge/<name>``."""
    return knowledge_dir() / name


def bench_profiles_file() -> Path:
    """Return ``<mindie_profiler>/bench/bench_profiles.json``."""
    return profiler_root() / "data" / "bench_profiles.json"


@lru_cache(maxsize=1)
def load_bench_profiles() -> Mapping[str, Any]:
    """Read and validate the packaged benchmark profile manifest."""
    try:
        payload = json.loads(bench_profiles_file().read_text(encoding="utf-8"))
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        raise ProfilerUsageError(f"bench_profiles_invalid: {exc}") from exc
    if not isinstance(payload, Mapping) or payload.get("schema") != PROFILES_SCHEMA:
        raise ProfilerUsageError(
            f"bench_profiles_schema_mismatch: expected {PROFILES_SCHEMA}"
        )
    return payload


def profile_section(name: str) -> Mapping[str, Any]:
    """Return one top-level section from ``bench_profiles.json``."""
    section = load_bench_profiles().get(name)
    if not isinstance(section, Mapping):
        raise ProfilerUsageError(f"bench_profiles_section_missing: {name}")
    return section


@lru_cache(maxsize=1)
def load_fabric_probe_presets() -> Mapping[str, Any]:
    """Read and cache ``knowledge/fabric_probe_presets.json``."""
    return json.loads(knowledge_file("fabric_probe_presets.json").read_text(encoding="utf-8"))


FABRIC_PROBE_DEFAULT_OPS = ("all_reduce", "all_gather", "reduce_scatter", "all_to_all", "send_recv")
FABRIC_PROBE_ALL_TO_ALL_V = "all_to_all_v"
FABRIC_PROBE_SUPPORTED_OPS = FABRIC_PROBE_DEFAULT_OPS + (FABRIC_PROBE_ALL_TO_ALL_V,)


def fabric_probe_default_sizes() -> tuple[int, ...]:
    """Return canonical default fabric probe message sizes in bytes."""
    defaults = load_fabric_probe_presets()["defaults"]
    return tuple(2 ** int(exp) for exp in defaults["size_exponents"])


def write_json_atomic(report: dict[str, Any], output_path: str | Path) -> Path:
    """Atomically write JSON to ``output_path``; no partial file is left on failure."""
    destination = Path(output_path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=destination.name + ".",
        suffix=".tmp",
        dir=destination.parent,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            # A PMU-rich C7 can fit in the worker while dumps()'s list of encoded chunks cannot.
            json.dump(report, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, destination)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise
    return destination


def emit_json(
    payload: dict[str, Any],
    output: str | None,
    *,
    summary: dict[str, Any] | None = None,
    stdout: Any = None,
) -> int:
    """Write ``payload`` atomically to ``output`` (printing ``summary``) or stdout."""
    target = sys.stdout if stdout is None else stdout
    if output:
        write_json_atomic(payload, output)
        target.write(
            json.dumps(summary or {"output": output}, ensure_ascii=False, sort_keys=True) + "\n"
        )
    else:
        target.write(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    target.flush()
    return 0


__all__ = [
    "FABRIC_PROBE_ALL_TO_ALL_V",
    "FABRIC_PROBE_DEFAULT_OPS",
    "FABRIC_PROBE_SUPPORTED_OPS",
    "MAX_JSON_INPUT_BYTES",
    "PROFILES_SCHEMA",
    "PROFILER_VERSION",
    "bench_profiles_file",
    "data_dir",
    "data_file",
    "emit_json",
    "fabric_probe_default_sizes",
    "guard_packaged_resource_write",
    "knowledge_dir",
    "knowledge_file",
    "load_bench_profiles",
    "load_fabric_probe_presets",
    "profile_section",
    "profiler_root",
    "write_json_atomic",
]
