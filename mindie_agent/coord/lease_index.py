# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Pure leaf atomic local index (`$MINDIE_DATA_HOME/leases/leases_index.json`) for zero-ceremony leases.

[Invariants]
- Zero intra-`coord` imports (pure leaf imported one-way by `host_queue_client`, `lease_manager`, and `cli`).
- Zero SQLite / WSL2 DrvFS hazards: stores compact JSON via `core.io.atomic_write_text` under
  `FileLock(leases_index.json.lock, shared=False, deadline=Deadline.from_timeout(5.0))`.
- Enforces atomic read-modify-write merge by `lease_id` so concurrent writers never clobber peer entries.
- Corrupt `leases_index.json` raises `StateCorruptError` without touching disk.
[Timeouts & Locks] Exclusive FileLock bounded to 5.0s; never unlinks `.lock`.
[Side-Effect Policy] Zero side effects on import; only mutates `$MINDIE_DATA_HOME/leases/leases_index.json`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mindie_agent.coord.machines import MachinesRegistryError, _validate_alias
from mindie_agent.core.api import (
    Deadline,
    FileLock,
    StateCorruptError,
    atomic_write_text,
    resolve_data_home,
)

__all__ = (
    "LEASES_INDEX_SCHEMA_VERSION",
    "MAX_LEASE_INDEX_ENTRIES",
    "LeaseIndexEntry",
    "default_leases_index_path",
    "list_lease_entries",
    "load_leases_index",
    "lookup_lease_entry",
    "mark_lease_released",
    "update_lease_expiry",
    "upsert_lease_entry",
)

LEASES_INDEX_SCHEMA_VERSION = "mindie-leases-index/1"
MAX_LEASE_INDEX_ENTRIES = 512
_LOCK_TIMEOUT_S = 5.0


@dataclass(frozen=True, slots=True)
class LeaseIndexEntry:
    """Immutable local lease index record enabling 1-arg `lease release/heartbeat/status <id>`."""

    lease_id: str
    host_alias: str
    coordination_epoch: str
    fence_token: int
    host_state_dir: str
    npu_ids: tuple[int, ...] = ()
    gang_members: tuple[str, ...] = ()
    acquired_at: str = ""
    expires_at: str = ""
    released_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "lease_id": self.lease_id,
            "host_alias": self.host_alias,
            "coordination_epoch": self.coordination_epoch,
            "fence_token": int(self.fence_token),
            "host_state_dir": self.host_state_dir,
            "npu_ids": [int(x) for x in self.npu_ids],
            "gang_members": [str(x) for x in self.gang_members],
            "acquired_at": self.acquired_at,
            "expires_at": self.expires_at,
            "released_at": self.released_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LeaseIndexEntry:
        def text_field(name: str, *, default: str | None = None) -> str:
            value = data[name] if default is None else data.get(name, default)
            if not isinstance(value, str):
                raise ValueError(f"{name} must be a string")
            if default is None and (not value or value.strip() != value or not value.isprintable()):
                raise ValueError(f"{name} is empty or malformed")
            return value

        fence = data["fence_token"]
        if type(fence) is not int or fence < 0:
            raise ValueError("fence_token must be a nonnegative integer")
        directory = text_field("host_state_dir")
        if not directory.startswith("/") or ".." in directory.split("/"):
            raise ValueError("host_state_dir must be an absolute remote path")
        epoch = text_field("coordination_epoch")
        if epoch == "auto" or any(char.isspace() for char in epoch):
            raise ValueError("coordination_epoch must be an observed epoch")
        npu_ids = data.get("npu_ids", [])
        if not isinstance(npu_ids, list) or any(type(npu) is not int or npu < 0 for npu in npu_ids):
            raise ValueError("npu_ids must be a list of nonnegative integers")
        gang = data.get("gang_members", [])
        if not isinstance(gang, list) or any(not isinstance(host, str) or not host for host in gang):
            raise ValueError("gang_members must be a list of nonempty host aliases")
        released_at = data.get("released_at")
        if released_at is not None and (not isinstance(released_at, str) or not released_at.strip()):
            raise ValueError("released_at must be a nonempty string or null")
        return cls(
            lease_id=text_field("lease_id"),
            host_alias=_validate_alias(text_field("host_alias")),
            coordination_epoch=epoch,
            fence_token=fence,
            host_state_dir=directory,
            npu_ids=tuple(npu_ids),
            gang_members=tuple(gang),
            acquired_at=text_field("acquired_at", default=""),
            expires_at=text_field("expires_at", default=""),
            released_at=released_at,
        )



def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def default_leases_index_path(*, data_home: Path | None = None) -> Path:
    """Return canonical `$MINDIE_DATA_HOME/leases/leases_index.json` path."""
    base = data_home if data_home is not None else resolve_data_home()
    return base / "leases" / "leases_index.json"


def _lock_path_for(index_path: Path) -> Path:
    return index_path.with_suffix(index_path.suffix + ".lock")


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Repeated index key {key!r}")
        result[key] = value
    return result


def _read_index_entries_unlocked(index_path: Path) -> dict[str, LeaseIndexEntry]:
    try:
        raw_text = index_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    except TimeoutError:
        raise
    except (OSError, UnicodeError) as exc:
        raise StateCorruptError(index_path, f"{type(exc).__name__}: {exc}") from exc
    try:
        doc = json.loads(raw_text, object_pairs_hook=_unique_json_object)
    except ValueError as exc:
        raise StateCorruptError(index_path, str(exc)) from exc
    if not isinstance(doc, dict):
        raise StateCorruptError(index_path, f"Expected JSON object, got {type(doc).__name__}")
    if doc.get("schema_version") != LEASES_INDEX_SCHEMA_VERSION:
        raise StateCorruptError(index_path, "Unrecognized lease index schema version")
    leases_raw = doc.get("leases")
    if not isinstance(leases_raw, dict):
        raise StateCorruptError(
            index_path,
            f"Expected 'leases' mapping, got {type(leases_raw).__name__}",
        )
    entries: dict[str, LeaseIndexEntry] = {}
    for lid, val in leases_raw.items():
        try:
            if not isinstance(val, Mapping):
                raise ValueError("lease row must be an object")
            entry = LeaseIndexEntry.from_dict(val)
            if entry.lease_id != lid:
                raise ValueError("row lease_id does not match its index key")
            entries[lid] = entry
        except (KeyError, TypeError, ValueError, MachinesRegistryError) as exc:
            raise StateCorruptError(index_path, f"Invalid lease row {lid!r}: {exc}") from exc
    return entries


def _write_index_entries_unlocked(
    index_path: Path,
    entries: Mapping[str, LeaseIndexEntry],
) -> None:
    # Retain all active (unreleased) entries plus most recent released entries up to cap.
    active = [e for e in entries.values() if e.released_at is None]
    released = [e for e in entries.values() if e.released_at is not None]
    released.sort(key=lambda e: e.released_at or e.acquired_at, reverse=True)
    budget_rel = max(0, MAX_LEASE_INDEX_ENTRIES - len(active))
    kept = {e.lease_id: e for e in (*active, *released[:budget_rel])}
    payload = {
        "schema_version": LEASES_INDEX_SCHEMA_VERSION,
        "updated_at": _utc_now_iso(),
        "leases": {lid: entry.to_dict() for lid, entry in sorted(kept.items())},
    }
    atomic_write_text(
        index_path,
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
        mode=0o600,
    )


def load_leases_index(*, data_home: Path | None = None) -> dict[str, LeaseIndexEntry]:
    """Read all indexed lease entries from `leases_index.json`."""
    index_path = default_leases_index_path(data_home=data_home)
    return _read_index_entries_unlocked(index_path)


def lookup_lease_entry(
    lease_id: str,
    *,
    data_home: Path | None = None,
) -> LeaseIndexEntry | None:
    """Lookup a single LeaseIndexEntry by `lease_id` in <1ms."""
    return load_leases_index(data_home=data_home).get(lease_id)


def list_lease_entries(
    *,
    active_only: bool = False,
    data_home: Path | None = None,
) -> tuple[LeaseIndexEntry, ...]:
    """Return indexed leases sorted newest-first."""
    entries = list(load_leases_index(data_home=data_home).values())
    if active_only:
        entries = [e for e in entries if e.released_at is None]
    entries.sort(key=lambda e: e.acquired_at or e.expires_at, reverse=True)
    return tuple(entries)


def upsert_lease_entry(
    entry: LeaseIndexEntry,
    *,
    data_home: Path | None = None,
    timeout_s: float = _LOCK_TIMEOUT_S,
) -> LeaseIndexEntry:
    """Atomically read-modify-write merge `entry` by `lease_id` under `FileLock`."""
    index_path = default_leases_index_path(data_home=data_home)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = _lock_path_for(index_path)
    with FileLock(lock_path, shared=False, deadline=Deadline.from_timeout(timeout_s)):
        entries = _read_index_entries_unlocked(index_path)
        entries[entry.lease_id] = entry
        _write_index_entries_unlocked(index_path, entries)
    return entry


def update_lease_expiry(
    lease_id: str,
    *,
    expires_at: str,
    fence_token: int | None = None,
    data_home: Path | None = None,
    timeout_s: float = _LOCK_TIMEOUT_S,
) -> LeaseIndexEntry | None:
    """Atomically update `expires_at` (and optional `fence_token`) for an indexed lease."""
    index_path = default_leases_index_path(data_home=data_home)
    if not index_path.exists():
        return None
    lock_path = _lock_path_for(index_path)
    with FileLock(lock_path, shared=False, deadline=Deadline.from_timeout(timeout_s)):
        entries = _read_index_entries_unlocked(index_path)
        existing = entries.get(lease_id)
        if existing is None:
            return None
        updated = LeaseIndexEntry(
            lease_id=existing.lease_id,
            host_alias=existing.host_alias,
            coordination_epoch=existing.coordination_epoch,
            fence_token=existing.fence_token if fence_token is None else int(fence_token),
            host_state_dir=existing.host_state_dir,
            npu_ids=existing.npu_ids,
            gang_members=existing.gang_members,
            acquired_at=existing.acquired_at,
            expires_at=expires_at,
            released_at=existing.released_at,
        )
        entries[lease_id] = updated
        _write_index_entries_unlocked(index_path, entries)
        return updated


def mark_lease_released(
    lease_id: str,
    *,
    released_at: str | None = None,
    data_home: Path | None = None,
    timeout_s: float = _LOCK_TIMEOUT_S,
) -> LeaseIndexEntry | None:
    """Atomically stamp `released_at` for an indexed lease under `FileLock`."""
    index_path = default_leases_index_path(data_home=data_home)
    if not index_path.exists():
        return None
    lock_path = _lock_path_for(index_path)
    ts = released_at or _utc_now_iso()
    with FileLock(lock_path, shared=False, deadline=Deadline.from_timeout(timeout_s)):
        entries = _read_index_entries_unlocked(index_path)
        existing = entries.get(lease_id)
        if existing is None:
            return None
        updated = LeaseIndexEntry(
            lease_id=existing.lease_id,
            host_alias=existing.host_alias,
            coordination_epoch=existing.coordination_epoch,
            fence_token=existing.fence_token,
            host_state_dir=existing.host_state_dir,
            npu_ids=existing.npu_ids,
            gang_members=existing.gang_members,
            acquired_at=existing.acquired_at,
            expires_at=existing.expires_at,
            released_at=ts,
        )
        entries[lease_id] = updated
        _write_index_entries_unlocked(index_path, entries)
        return updated
