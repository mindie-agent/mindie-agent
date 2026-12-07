# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-1 runtime version introspection, forward-compatible PEP 440/SemVer matching, and ABI keys.

[Role] Reports loaded vs active-on-disk runtime version, generation ABI keys, and safe SemVer checks.
[Invariants]
- Depends only on Tier-0 platform module; lazy-imports packaging inside version-check helpers.
- check_version_specifier rejects exact pins (==X.Y.Z, ===X.Y.Z, or min==max >=X,<=X) by default.
- is_monotonic_upgrade enforces strict forward progression on (Version, revision).
"""

from __future__ import annotations

import json
import platform as stdlib_platform
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

from mindie_agent.core.outcome import StateCorruptError
from mindie_agent.core.platform import _notify_degraded, current_platform, resolve_data_home

__all__ = (
    "RuntimeVersionInfo",
    "check_version_specifier",
    "is_monotonic_upgrade",
    "platform_abi_key",
    "runtime_version_info",
)

_SLOT_VERSION_RE = re.compile(r"-py\d+-([0-9]+\.[0-9]+\.[0-9]+(?:[a-zA-Z0-9.+_-]*?)?)-[0-9a-f]{6,16}$")


@cache
def loaded_version() -> str:
    try:
        return distribution("mindie-agent").version
    except PackageNotFoundError:
        import tomllib

        project = Path(__file__).resolve().parents[2] / "pyproject.toml"
        with project.open("rb") as source:
            return tomllib.load(source)["project"]["version"]


@cache
def installed_build_commit() -> str:
    """Resolve an installed VCS build identifier from its distribution metadata."""
    try:
        direct_url = distribution("mindie-agent").read_text("direct_url.json")
    except PackageNotFoundError as exc:
        _notify_degraded("build_distribution_unavailable", type(exc).__name__)
        return ""
    if not direct_url:
        return ""
    commit = json.loads(direct_url).get("vcs_info", {}).get("commit_id", "")
    return commit if re.fullmatch("[a-fA-F0-9]{40}", commit) else ""


_TriageWriter = Callable[..., tuple[str | None, str | None]]
_triage_writer: _TriageWriter | None = None


def register_triage_writer(writer: _TriageWriter | None) -> None:
    """Connect the product diagnostics writer during CLI configuration."""
    global _triage_writer
    _triage_writer = writer


def write_triage_evidence(
    *, status: str, root_cause_category: str | None, root_cause_code: str | None,
    root_cause_rank: int | None, root_cause_timestamp: str | None, domain: str | None,
    files_scanned: int, bytes_scanned: int, executed_remotely: bool, top_events_count: int,
    top_event_summary: str | None, next_action: str | None,
) -> tuple[str | None, str | None]:
    writer = _triage_writer
    if writer is None:
        return None, None
    return writer(
        status=status, root_cause_category=root_cause_category, root_cause_code=root_cause_code,
        root_cause_rank=root_cause_rank, root_cause_timestamp=root_cause_timestamp, domain=domain,
        files_scanned=files_scanned, bytes_scanned=bytes_scanned, executed_remotely=executed_remotely,
        top_events_count=top_events_count, top_event_summary=top_event_summary, next_action=next_action,
    )


@dataclass(frozen=True, slots=True)
class RuntimeVersionInfo:
    loaded_version: str
    active_disk_version: str | None
    active_slot_id: str | None
    previous_slot_id: str | None
    restart_required: bool
    platform_abi_key: str


def platform_abi_key() -> str:
    """Return a deterministic platform + arch + Python ABI key for generation slot isolation."""
    plat = current_platform().value
    arch = stdlib_platform.machine().strip().lower()
    if arch == "amd64":
        arch = "x86_64"
    elif not arch:
        arch = "unknown"
    return f"{plat}-{arch}-py{sys.version_info.major}{sys.version_info.minor}"


def _read_active_slots(data_home: Path) -> tuple[str | None, str | None]:
    pointer = data_home / "runtime" / "pointers.json"
    try:
        if not pointer.exists() and not pointer.is_symlink():
            return None, None
        raw = pointer.read_text(encoding="utf-8-sig")
    except TimeoutError:
        raise
    except (OSError, UnicodeDecodeError) as exc:
        raise StateCorruptError(pointer, f"{type(exc).__name__}: {exc}") from exc
    try:
        parsed = json.loads(raw, object_pairs_hook=_unique_pointer_fields)
    except ValueError as exc:
        raise StateCorruptError(pointer, str(exc)) from exc
    if not isinstance(parsed, dict) or parsed.get("schema") != "mindie-runtime-pointers/1":
        raise StateCorruptError(pointer, "Expected mindie-runtime-pointers/1")
    if parsed.keys() - {"schema", "current", "previous", "channel_revision", "updated_at"}:
        raise StateCorruptError(pointer, "Unexpected runtime pointer field")
    revision = parsed.get("channel_revision")
    updated_at = parsed.get("updated_at")
    if type(revision) is not int or revision < 0 or not isinstance(updated_at, str) or not updated_at:
        raise StateCorruptError(pointer, "Invalid runtime pointer metadata")
    current, previous = parsed.get("current"), parsed.get("previous")
    for name, slot in (("current", current), ("previous", previous)):
        if name not in parsed or (
            slot is not None and (
                not isinstance(slot, str) or not slot.strip()
                or "/" in slot or "\\" in slot or slot in (".", "..")
            )
        ):
            raise StateCorruptError(pointer, f"Invalid runtime pointer slot: {name}")
    return current, previous


def _unique_pointer_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate runtime pointer field: {key}")
        result[key] = value
    return result


def _version_from_slot_id(slot_id: str | None) -> str | None:
    if not slot_id:
        return None
    match = _SLOT_VERSION_RE.search(slot_id)
    return match.group(1) if match is not None else None


def runtime_version_info(*, data_home: Path | None = None) -> RuntimeVersionInfo:
    """Inspect loaded package version vs active on-disk generation pointer."""
    resolved_home = resolve_data_home() if data_home is None else Path(data_home)
    active_slot_id, previous_slot_id = _read_active_slots(resolved_home)
    active_disk_version = _version_from_slot_id(active_slot_id)
    version = loaded_version()
    restart_required = bool(
        active_disk_version is not None and active_disk_version != version
    )
    return RuntimeVersionInfo(
        loaded_version=version,
        active_disk_version=active_disk_version,
        active_slot_id=active_slot_id,
        previous_slot_id=previous_slot_id,
        restart_required=restart_required,
        platform_abi_key=platform_abi_key(),
    )


def check_version_specifier(
    version: str,
    specifier: str,
    *,
    forbid_exact_pin: bool = True,
) -> bool:
    """Check whether version satisfies specifier under forward-compatible PEP 440/SemVer rules.

    When ``forbid_exact_pin=True`` (default), raises ``ValueError`` if ``specifier`` is empty,
    uses an exact pin (``==X.Y.Z`` without wildcard or ``===X.Y.Z``), or pinches an identical
    inclusive lower and upper bound (``>=X.Y.Z,<=X.Y.Z`` / ``min == max``).
    """
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    spec_text = specifier.strip()
    if not spec_text:
        raise ValueError("Version specifier must not be empty")

    ver = Version(version.strip())
    spec_set = SpecifierSet(spec_text)

    if forbid_exact_pin:
        lower_inclusive: list[Version] = []
        upper_inclusive: list[Version] = []
        for item in spec_set:
            if item.operator in ("==", "===") and "*" not in item.version:
                raise ValueError(
                    f"Exact version pin {specifier!r} is forbidden; use a forward-compatible range"
                )
            if item.operator == ">=":
                lower_inclusive.append(Version(item.version))
            elif item.operator == "<=":
                upper_inclusive.append(Version(item.version))
        if lower_inclusive and upper_inclusive and max(lower_inclusive) == min(upper_inclusive):
            raise ValueError(
                f"Exact min==max version pin {specifier!r} is forbidden; use a forward-compatible range"
            )

    return ver in spec_set


def is_monotonic_upgrade(
    current_version: str,
    current_revision: int,
    candidate_version: str,
    candidate_revision: int,
) -> bool:
    """Return True iff (candidate_version, candidate_revision) strictly advances current."""
    if isinstance(current_revision, bool) or current_revision < 0:
        raise ValueError(f"current_revision must be an int >= 0, got {current_revision!r}")
    if isinstance(candidate_revision, bool) or candidate_revision < 0:
        raise ValueError(f"candidate_revision must be an int >= 0, got {candidate_revision!r}")

    from packaging.version import Version

    cur_v = Version(current_version.strip())
    cand_v = Version(candidate_version.strip())
    return (cand_v, candidate_revision) > (cur_v, current_revision)
