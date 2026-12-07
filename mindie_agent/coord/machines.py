# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Global ~/.mindie/machines.json (mindie-machines/2) registry with atomic lock deep merge.

[Invariants]
- Strictly global registry under resolve_config_home()/machines.json; ZERO `git rev-parse` calls.
- All writes hold an exclusive FileLock (never unlinked), re-read on-disk state inside the lock,
  deep-merge updates without clobbering sibling aliases or nested records, and persist atomically
  via same-volume mkstemp + fsync + os.replace (core.io.atomic_write_text).
- Corrupt JSON or schema mismatch ALWAYS raises MachinesRegistryError honestly (never returns {}).
[Timeouts & Locks] Uses FileLock with bounded 10s Deadline on `<machines.json>.lock`.
[Side-Effect Policy] Read APIs perform zero disk writes; write APIs mutate only the target registry.
"""

from __future__ import annotations

import fnmatch
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from mindie_agent.coord.api import (
    MACHINES_SCHEMA_VERSION,
    ChipFamily,
    ContainerBinding,
    ContainerMode,
    HardwareSummary,
    MachineRecord,
    MountSpec,
)
from mindie_agent.core.api import (
    Deadline,
    ExitCode,
    FileLock,
    MindieCoreError,
    atomic_write_text,
    resolve_config_home,
)
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.platform import resolve_machines_path as default_machines_path
from mindie_agent.remote.api import RemoteError, TargetSpec
from mindie_agent.remote.target import (
    parse_explicit_endpoint,
    target_from_machine_entry,
    validate_proxy_jump,
)

__all__ = (
    "LegacyEndpointsInfo",
    "LegacyMigrationResult",
    "MachinesRegistry",
    "MachinesRegistryError",
    "deep_merge_dicts",
    "default_legacy_endpoints_path",
    "default_machines_path",
    "expand_host_aliases",
    "inspect_legacy_endpoints",
    "load_machines",
    "machine_from_dict",
    "machine_to_dict",
    "machine_to_target_spec",
    "migrate_legacy_endpoints",
    "remove_machine",
    "set_container_binding",
    "upsert_machine",
)

_LOCK_TIMEOUT_S = 10.0
_ALIAS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_RANGE_RE = re.compile(r"^(.*)\[(\d+)-(\d+)\](.*)$")
_VALID_CHIP_FAMILIES: frozenset[str] = frozenset({"A2", "A3", "A5", "310P", "unknown"})
_VALID_CONTAINER_MODES: frozenset[str] = frozenset({"docker_exec", "ssh"})


class MachinesRegistryError(MindieCoreError):
    """Structured honest error for corrupt, invalid, or missing machines.json state."""

    def __init__(
        self,
        error_code: str,
        message: str,
        remediation: str,
        *,
        exit_code: ExitCode = ExitCode.PRECONDITION_DENIED,
    ) -> None:
        super().__init__(
            message,
            error_code=error_code,
            remediation=remediation,
            reportable=False,
            exit_code=exit_code,
        )


@dataclass(frozen=True, slots=True)
class MachinesRegistry:
    """Immutable snapshot of ~/.mindie/machines.json."""

    schema_version: Literal["mindie-machines/2"]
    path: Path
    machines: Mapping[str, MachineRecord]

    def get(self, alias_or_host: str) -> MachineRecord | None:
        """Look up a machine by exact alias or canonical host:port / ssh_host."""
        key = alias_or_host.strip()
        if not key:
            return None
        direct = self.machines.get(key)
        if direct is not None:
            return direct
        lower_key = key.lower()
        for record in self.machines.values():
            raw_host_port = f"{record.ssh_host.strip().lower()}:{record.ssh_port}"
            if (
                record.canonical_host_id == lower_key
                or raw_host_port == lower_key
                or record.ssh_host.strip().lower() == lower_key
            ):
                return record
        return None

    def aliases(self) -> tuple[str, ...]:
        """Return deterministically sorted registered machine aliases."""
        return tuple(sorted(self.machines.keys()))


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _lock_path_for(machines_path: Path) -> Path:
    return machines_path.with_name(f"{machines_path.name}.lock")


def deep_merge_dicts(base: Mapping[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge patch into a shallow copy of base without mutating inputs."""
    merged: dict[str, Any] = dict(base)
    for key, value in patch.items():
        existing = merged.get(key)
        if isinstance(existing, Mapping) and isinstance(value, Mapping):
            merged[key] = deep_merge_dicts(existing, value)
        else:
            merged[key] = value
    return merged


def _validate_alias(alias: str) -> str:
    cleaned = alias.strip()
    if not _ALIAS_RE.match(cleaned):
        raise MachinesRegistryError(
            "MACHINE_ALIAS_INVALID",
            f"Invalid machine alias {alias!r}; expected [A-Za-z0-9][A-Za-z0-9._-]{{0,127}}.",
            "Use an alphanumeric alias containing only letters, digits, '.', '_', or '-'.",
            exit_code=ExitCode.USAGE_ERROR,
        )
    return cleaned


def _parse_chip_family(raw: Any) -> ChipFamily:
    text = str(raw).strip() if raw is not None else "unknown"
    if text in _VALID_CHIP_FAMILIES:
        return cast(ChipFamily, text)
    return "unknown"


def _parse_hardware(raw: Any, alias: str) -> HardwareSummary | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise MachinesRegistryError(
            "MACHINES_SCHEMA_INVALID",
            f"Machine {alias!r} has non-object hardware summary.",
            "Repair the 'hardware' object in ~/.mindie/machines.json.",
        )
    try:
        return HardwareSummary(
            machine_type=_parse_chip_family(raw.get("machine_type", "unknown")),
            soc_name=str(raw.get("soc_name", "")),
            npu_count=int(raw.get("npu_count", 0)),
            die_count=int(raw.get("die_count", 0)),
            hbm_per_die_mb=int(raw.get("hbm_per_die_mb", 0)),
            cpu_cores=int(raw["cpu_cores"]) if raw.get("cpu_cores") is not None else None,
            memory_total_mb=(
                int(raw["memory_total_mb"]) if raw.get("memory_total_mb") is not None else None
            ),
            memory_avail_mb=(
                int(raw["memory_avail_mb"]) if raw.get("memory_avail_mb") is not None else None
            ),
        )
    except (TypeError, ValueError) as exc:
        raise MachinesRegistryError(
            "MACHINES_SCHEMA_INVALID",
            f"Machine {alias!r} has malformed hardware fields: {exc}",
            "Repair numeric hardware fields in ~/.mindie/machines.json.",
        ) from exc


def _parse_mounts(raw: Any, alias: str) -> tuple[MountSpec, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise MachinesRegistryError(
            "MACHINES_SCHEMA_INVALID",
            f"Machine {alias!r} has non-list mounts field.",
            "Repair the 'mounts' array in ~/.mindie/machines.json.",
        )
    mounts: list[MountSpec] = []
    for item in raw:
        if not isinstance(item, Mapping) or not isinstance(item.get("path"), str):
            raise MachinesRegistryError(
                "MACHINES_SCHEMA_INVALID",
                f"Machine {alias!r} contains malformed mount entry: {item!r}",
                "Each mount entry must be an object with 'path' and 'avail_gb'.",
            )
        try:
            mounts.append(
                MountSpec(
                    path=item["path"],
                    avail_gb=float(item.get("avail_gb", 0.0)),
                    total_gb=float(item.get("total_gb", 0.0)),
                    fstype=str(item.get("fstype", "")),
                    weight_candidate=bool(item.get("weight_candidate", False)),
                )
            )
        except (TypeError, ValueError) as exc:
            raise MachinesRegistryError(
                "MACHINES_SCHEMA_INVALID",
                f"Machine {alias!r} contains invalid mount numeric values: {exc}",
                "Fix mount avail_gb/total_gb values in ~/.mindie/machines.json.",
            ) from exc
    return tuple(mounts)


def _parse_container(raw: Any, alias: str) -> ContainerBinding | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise MachinesRegistryError(
            "MACHINES_SCHEMA_INVALID",
            f"Machine {alias!r} has non-object container binding.",
            "Repair the 'container' object in ~/.mindie/machines.json.",
        )
    mode_raw = str(raw.get("mode", "docker_exec"))
    if mode_raw not in _VALID_CONTAINER_MODES:
        raise MachinesRegistryError(
            "MACHINES_SCHEMA_INVALID",
            f"Machine {alias!r} has invalid container mode {mode_raw!r}.",
            "Container mode must be 'docker_exec' or 'ssh'.",
        )
    mode = cast(ContainerMode, mode_raw)
    name = raw.get("name")
    image = raw.get("image")
    if not isinstance(name, str) or not name.strip() or not isinstance(image, str):
        raise MachinesRegistryError(
            "MACHINES_SCHEMA_INVALID",
            f"Machine {alias!r} container binding requires string 'name' and 'image'.",
            "Repair the 'container' entry in ~/.mindie/machines.json.",
        )
    ssh_port_raw = raw.get("ssh_port")
    try:
        ssh_port = int(ssh_port_raw) if ssh_port_raw is not None else None
        return ContainerBinding(
            mode=mode,
            name=name.strip(),
            image=image,
            python=str(raw["python"]) if raw.get("python") is not None else None,
            privileged=bool(raw.get("privileged", True)),
            ssh_port=ssh_port,
            container_id=str(raw["container_id"]) if raw.get("container_id") is not None else None,
        )
    except (TypeError, ValueError) as exc:
        raise MachinesRegistryError(
            "MACHINES_SCHEMA_INVALID",
            f"Machine {alias!r} container binding invariant failed: {exc}",
            "Ensure docker_exec has no ssh_port and ssh mode carries a positive ssh_port.",
        ) from exc


_KNOWN_MACHINE_FIELDS: frozenset[str] = frozenset(
    {
        "ssh_host",
        "ssh_port",
        "ssh_user",
        "auth_ref",
        "identity_file",
        "machine_type",
        "soc_name",
        "hardware",
        "mounts",
        "container",
        "tags",
        "updated_at",
        "cann_version",
        "driver_ready",
        "local_images",
        "topology_preset_hint",
    }
)


def _validate_ssh_field(
    value: str,
    field_name: str,
    alias: str,
    *,
    allow_spaces: bool = False,
) -> str:
    """Reject leading '-', control chars, and disallowed whitespace in SSH host/user/identity_file (REQ-005)."""
    cleaned = value.strip()
    if not cleaned:
        raise MachinesRegistryError(
            "MACHINES_SCHEMA_INVALID",
            f"Machine {alias!r} has empty {field_name!r}.",
            f"Set a valid {field_name!r} in ~/.mindie/machines.json.",
        )
    if cleaned.startswith("-") or value.startswith("-"):
        raise MachinesRegistryError(
            "MACHINES_SCHEMA_INVALID",
            f"Machine {alias!r} {field_name!r} must not start with '-': {value!r}.",
            f"Remove leading '-' from {field_name!r} to prevent SSH option injection.",
        )
    if allow_spaces and value != cleaned:
        raise MachinesRegistryError(
            "MACHINES_SCHEMA_INVALID",
            f"Machine {alias!r} {field_name!r} has leading/trailing whitespace: {value!r}.",
            f"Trim leading/trailing whitespace from {field_name!r}.",
        )
    for ch in value:
        code = ord(ch)
        if code < 0x20 or code == 0x7F:
            raise MachinesRegistryError(
                "MACHINES_SCHEMA_INVALID",
                f"Machine {alias!r} {field_name!r} contains forbidden control character: {value!r}.",
                f"Set a clean {field_name!r} without control characters.",
            )
        if ch.isspace() and not (allow_spaces and ch == " "):
            raise MachinesRegistryError(
                "MACHINES_SCHEMA_INVALID",
                f"Machine {alias!r} {field_name!r} contains forbidden whitespace/control character: {value!r}.",
                f"Set a clean {field_name!r} without whitespace or control characters.",
            )
    return cleaned


def machine_from_dict(alias: str, data: Mapping[str, Any]) -> MachineRecord:
    """Deserialize a single machine JSON mapping into a frozen MachineRecord preserving unknown keys."""
    valid_alias = _validate_alias(alias)
    raw_host = data.get("ssh_host")
    if not isinstance(raw_host, str) or not raw_host.strip():
        raise MachinesRegistryError(
            "MACHINES_SCHEMA_INVALID",
            f"Machine {valid_alias!r} missing required non-empty 'ssh_host'.",
            "Set a valid 'ssh_host' in ~/.mindie/machines.json.",
        )
    ssh_host = _validate_ssh_field(raw_host, "ssh_host", valid_alias)

    raw_user = data.get("ssh_user", "root")
    if raw_user is None or str(raw_user).strip() == "":
        ssh_user = "root"
    else:
        if not isinstance(raw_user, str):
            raise MachinesRegistryError(
                "MACHINES_SCHEMA_INVALID",
                f"Machine {valid_alias!r} 'ssh_user' must be a string.",
                "Set 'ssh_user' to a valid SSH username.",
            )
        ssh_user = _validate_ssh_field(raw_user, "ssh_user", valid_alias)

    raw_identity = data.get("identity_file")
    identity_file: str | None = None
    if raw_identity is not None and str(raw_identity).strip() != "":
        if not isinstance(raw_identity, str):
            raise MachinesRegistryError(
                "MACHINES_SCHEMA_INVALID",
                f"Machine {valid_alias!r} 'identity_file' must be a string path.",
                "Set 'identity_file' to a valid key path or omit it.",
            )
        identity_file = _validate_ssh_field(
            raw_identity, "identity_file", valid_alias, allow_spaces=True
        )

    raw_auth_ref = data.get("auth_ref")
    auth_ref: str | None = (
        str(raw_auth_ref).strip()
        if isinstance(raw_auth_ref, str) and raw_auth_ref.strip()
        else None
    )

    try:
        ssh_port = int(data.get("ssh_port", 22))
    except (TypeError, ValueError) as exc:
        raise MachinesRegistryError(
            "MACHINES_SCHEMA_INVALID",
            f"Machine {valid_alias!r} has invalid ssh_port: {exc}",
            "Set 'ssh_port' to a valid TCP port in [1, 65535].",
        ) from exc
    if not (1 <= ssh_port <= 65535):
        raise MachinesRegistryError(
            "MACHINES_SCHEMA_INVALID",
            f"Machine {valid_alias!r} ssh_port={ssh_port} out of range [1, 65535].",
            "Set 'ssh_port' to a valid TCP port in [1, 65535].",
        )
    raw_tags = data.get("tags", [])
    if not isinstance(raw_tags, list) or not all(isinstance(t, str) for t in raw_tags):
        raise MachinesRegistryError(
            "MACHINES_SCHEMA_INVALID",
            f"Machine {valid_alias!r} 'tags' must be a list of strings.",
            "Fix the 'tags' array in ~/.mindie/machines.json.",
        )
    raw_cann = data.get("cann_version")
    cann_version = str(raw_cann).strip() if isinstance(raw_cann, str) and raw_cann.strip() else None
    raw_driver_ready = data.get("driver_ready")
    driver_ready = raw_driver_ready if isinstance(raw_driver_ready, bool) else None
    raw_local_images = data.get("local_images")
    if isinstance(raw_local_images, list):
        local_images = tuple(
            str(img).strip() for img in raw_local_images if isinstance(img, str) and img.strip()
        )
    else:
        local_images = ()
    raw_topo = data.get("topology_preset_hint")
    topology_preset_hint = (
        str(raw_topo).strip() if isinstance(raw_topo, str) and raw_topo.strip() else None
    )

    raw_jump = data.get("proxy_jump")
    if raw_jump is not None:
        try:
            validate_proxy_jump(raw_jump)
        except RemoteError as exc:
            raise MachinesRegistryError(
                "MACHINES_SCHEMA_INVALID", f"Machine {valid_alias!r} has invalid proxy_jump.",
                "Supply one SSH jump argument in proxy_jump.",
            ) from exc

    extras = tuple(
        (str(k), v)
        for k, v in data.items()
        if str(k) not in _KNOWN_MACHINE_FIELDS
    )
    return MachineRecord(
        alias=valid_alias,
        ssh_host=ssh_host,
        ssh_port=ssh_port,
        ssh_user=ssh_user,
        auth_ref=auth_ref,
        machine_type=_parse_chip_family(data.get("machine_type", "unknown")),
        soc_name=str(data.get("soc_name", "")),
        hardware=_parse_hardware(data.get("hardware"), valid_alias),
        mounts=_parse_mounts(data.get("mounts"), valid_alias),
        container=_parse_container(data.get("container"), valid_alias),
        tags=tuple(t.strip() for t in raw_tags if t.strip()),
        updated_at=str(data.get("updated_at", "")),
        identity_file=identity_file,
        extra_fields=extras,
        cann_version=cann_version,
        driver_ready=driver_ready,
        local_images=local_images,
        topology_preset_hint=topology_preset_hint,
    )


def machine_to_dict(record: MachineRecord, *, omit_none: bool = False) -> dict[str, Any]:
    """Serialize a MachineRecord into canonical JSON-ready dict form preserving unknown keys."""
    out: dict[str, Any] = {str(k): v for k, v in record.extra_fields}
    out.update(
        {
            "ssh_host": record.ssh_host,
            "ssh_port": record.ssh_port,
            "ssh_user": record.ssh_user,
            "machine_type": record.machine_type,
            "soc_name": record.soc_name,
            "tags": list(record.tags),
            "updated_at": record.updated_at or _utc_now_iso(),
        }
    )
    if record.auth_ref is not None or not omit_none:
        out["auth_ref"] = record.auth_ref
    if record.identity_file is not None or not omit_none:
        out["identity_file"] = record.identity_file
    if record.hardware is not None:
        out["hardware"] = {
            "machine_type": record.hardware.machine_type,
            "soc_name": record.hardware.soc_name,
            "npu_count": record.hardware.npu_count,
            "die_count": record.hardware.die_count,
            "hbm_per_die_mb": record.hardware.hbm_per_die_mb,
            "cpu_cores": record.hardware.cpu_cores,
            "memory_total_mb": record.hardware.memory_total_mb,
            "memory_avail_mb": record.hardware.memory_avail_mb,
        }
    elif not omit_none:
        out["hardware"] = None

    if record.mounts or not omit_none:
        out["mounts"] = [
            {
                "path": m.path,
                "avail_gb": m.avail_gb,
                "total_gb": m.total_gb,
                "fstype": m.fstype,
                "weight_candidate": m.weight_candidate,
            }
            for m in record.mounts
        ]

    if record.container is not None:
        out["container"] = {
            "mode": record.container.mode,
            "name": record.container.name,
            "image": record.container.image,
            "python": record.container.python,
            "privileged": record.container.privileged,
            "ssh_port": record.container.ssh_port,
            "container_id": record.container.container_id,
        }
    elif not omit_none:
        out["container"] = None

    if record.cann_version is not None or not omit_none:
        out["cann_version"] = record.cann_version
    if record.driver_ready is not None or not omit_none:
        out["driver_ready"] = record.driver_ready
    if record.local_images or not omit_none:
        out["local_images"] = list(record.local_images)
    if record.topology_preset_hint is not None or not omit_none:
        out["topology_preset_hint"] = record.topology_preset_hint

    return out


def _read_raw_document(machines_path: Path) -> dict[str, Any]:
    if not machines_path.exists():
        return {"schema_version": MACHINES_SCHEMA_VERSION, "machines": {}}
    try:
        raw_text = machines_path.read_text(encoding="utf-8-sig")
    except TimeoutError:
        raise
    except OSError as exc:
        raise MachinesRegistryError(
            "MACHINES_IO_ERROR",
            f"Unable to read machines registry at {machines_path}: {exc}",
            f"Check filesystem permissions on {machines_path}.",
        ) from exc

    try:
        doc = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise MachinesRegistryError(
            "MACHINES_JSON_CORRUPT",
            f"Corrupt JSON in {machines_path} at line {exc.lineno}, col {exc.colno}: {exc.msg}",
            f"Fix or restore valid JSON in {machines_path} (mindie-agent never silently discards corrupt config).",
        ) from exc

    if not isinstance(doc, dict):
        raise MachinesRegistryError(
            "MACHINES_JSON_CORRUPT",
            f"Expected top-level JSON object in {machines_path}, got {type(doc).__name__}.",
            f"Repair {machines_path} so the root value is a mindie-machines/2 JSON object.",
        )

    schema_ver = doc.get("schema_version")
    if schema_ver != MACHINES_SCHEMA_VERSION:
        raise MachinesRegistryError(
            "MACHINES_SCHEMA_INVALID",
            f"Unsupported schema_version {schema_ver!r} in {machines_path}; expected {MACHINES_SCHEMA_VERSION!r}.",
            f"Migrate {machines_path} to schema_version {MACHINES_SCHEMA_VERSION!r}.",
        )

    machines_node = doc.get("machines")
    if not isinstance(machines_node, dict):
        raise MachinesRegistryError(
            "MACHINES_SCHEMA_INVALID",
            f"Missing or non-object 'machines' mapping in {machines_path}.",
            f"Ensure {machines_path} contains a 'machines' object keyed by host alias.",
        )
    return doc


def load_machines(
    path: Path | None = None,
    *,
    config_home: Path | None = None,
) -> MachinesRegistry:
    """Load and validate ~/.mindie/machines.json honestly without side effects."""
    machines_path = path if path is not None else default_machines_path(config_home=config_home)
    doc = _read_raw_document(machines_path)
    parsed: dict[str, MachineRecord] = {}
    for alias, entry in doc["machines"].items():
        if not isinstance(entry, Mapping):
            raise MachinesRegistryError(
                "MACHINES_SCHEMA_INVALID",
                f"Machine entry {alias!r} in {machines_path} must be a JSON object.",
                f"Repair entry {alias!r} in {machines_path}.",
            )
        parsed[alias] = machine_from_dict(alias, entry)
    return MachinesRegistry(
        schema_version=MACHINES_SCHEMA_VERSION,
        path=machines_path,
        machines=parsed,
    )


def _write_raw_document(machines_path: Path, doc: Mapping[str, Any]) -> None:
    payload = json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    atomic_write_text(machines_path, payload, mode=0o600)


def upsert_machine(
    record: MachineRecord | None = None,
    *,
    alias: str | None = None,
    patch: Mapping[str, Any] | None = None,
    replace: bool = False,
    clear_fields: Sequence[str] = (),
    path: Path | None = None,
    config_home: Path | None = None,
) -> MachineRecord:
    """Atomically lock, re-read, deep-merge, validate, and persist a machine record."""
    if record is None and (alias is None or patch is None):
        raise ValueError("upsert_machine requires either `record` or both `alias` and `patch`")
    target_alias = _validate_alias(record.alias if record is not None else str(alias))
    machines_path = path if path is not None else default_machines_path(config_home=config_home)
    lock_path = _lock_path_for(machines_path)

    with FileLock(lock_path, deadline=Deadline.from_timeout(_LOCK_TIMEOUT_S)):
        doc = _read_raw_document(machines_path)
        machines_map: dict[str, Any] = dict(doc["machines"])
        existing_raw = machines_map.get(target_alias)
        existing_dict: dict[str, Any] = (
            dict(existing_raw) if isinstance(existing_raw, Mapping) else {}
        )

        if record is not None:
            incoming = machine_to_dict(record, omit_none=not replace)
            if not replace and existing_dict:
                if not record.tags and existing_dict.get("tags"):
                    incoming.pop("tags", None)
                if not record.soc_name and existing_dict.get("soc_name"):
                    incoming.pop("soc_name", None)
                if record.machine_type == "unknown" and existing_dict.get("machine_type"):
                    incoming.pop("machine_type", None)
                if not record.local_images and existing_dict.get("local_images"):
                    incoming.pop("local_images", None)
                merged = deep_merge_dicts(existing_dict, incoming)
            else:
                merged = incoming
        else:
            assert patch is not None
            merged = dict(patch) if replace else deep_merge_dicts(existing_dict, patch)

        for field_name in clear_fields:
            merged[field_name] = None
        merged["updated_at"] = _utc_now_iso()

        validated = machine_from_dict(target_alias, merged)
        machines_map[target_alias] = merged
        new_doc = {
            **doc,
            "schema_version": MACHINES_SCHEMA_VERSION,
            "machines": machines_map,
        }
        _write_raw_document(machines_path, new_doc)
        return validated


def set_container_binding(
    alias: str,
    binding: ContainerBinding | None,
    *,
    path: Path | None = None,
    config_home: Path | None = None,
) -> MachineRecord:
    """Atomically attach or clear a ContainerBinding on an existing registered machine."""
    target_alias = _validate_alias(alias)
    machines_path = path if path is not None else default_machines_path(config_home=config_home)
    lock_path = _lock_path_for(machines_path)

    with FileLock(lock_path, deadline=Deadline.from_timeout(_LOCK_TIMEOUT_S)):
        doc = _read_raw_document(machines_path)
        machines_map: dict[str, Any] = dict(doc["machines"])
        existing_raw = machines_map.get(target_alias)
        if not isinstance(existing_raw, Mapping):
            raise MachinesRegistryError(
                "MACHINE_NOT_FOUND",
                f"Machine alias {target_alias!r} is not registered in {machines_path}.",
                f"Register the host first with `mindie-agent host add {target_alias} ...`.",
                exit_code=ExitCode.USAGE_ERROR,
            )
        updated = dict(existing_raw)
        if binding is None:
            updated["container"] = None
        else:
            updated["container"] = {
                "mode": binding.mode,
                "name": binding.name,
                "image": binding.image,
                "python": binding.python,
                "privileged": binding.privileged,
                "ssh_port": binding.ssh_port,
                "container_id": binding.container_id,
            }
        updated["updated_at"] = _utc_now_iso()
        validated = machine_from_dict(target_alias, updated)
        machines_map[target_alias] = updated
        new_doc = {
            **doc,
            "schema_version": MACHINES_SCHEMA_VERSION,
            "machines": machines_map,
        }
        _write_raw_document(machines_path, new_doc)
        return validated


def remove_machine(
    alias: str,
    *,
    path: Path | None = None,
    config_home: Path | None = None,
) -> bool:
    """Atomically remove an alias and clear its default binding."""
    target_alias = _validate_alias(alias)
    machines_path = path if path is not None else default_machines_path(config_home=config_home)
    lock_path = _lock_path_for(machines_path)

    with FileLock(lock_path, deadline=Deadline.from_timeout(_LOCK_TIMEOUT_S)):
        doc = _read_raw_document(machines_path)
        machines_map: dict[str, Any] = dict(doc["machines"])
        if target_alias not in machines_map:
            return False
        del machines_map[target_alias]
        new_doc = {
            **doc,
            "schema_version": MACHINES_SCHEMA_VERSION,
            "machines": machines_map,
        }
        if new_doc.get("default_alias") == target_alias:
            new_doc["default_alias"] = None
        _write_raw_document(machines_path, new_doc)
        return True


def _expand_numeric_brackets(token: str) -> list[str]:
    match = _RANGE_RE.match(token)
    if not match:
        return [token]
    prefix, start_s, end_s, suffix = match.groups()
    start, end = int(start_s), int(end_s)
    if end < start or (end - start) > 256:
        return [token]
    width = len(start_s) if start_s.startswith("0") and len(start_s) > 1 else 0
    expanded: list[str] = []
    for num in range(start, end + 1):
        num_str = f"{num:0{width}d}" if width else str(num)
        expanded.append(f"{prefix}{num_str}{suffix}")
    return expanded


def _parse_adhoc_machine(token: str) -> MachineRecord | None:
    if "." not in token and token != "localhost" and ":" not in token and "@" not in token:
        return None
    try:
        target = parse_explicit_endpoint(token, default_user="root")
    except RemoteError as exc:
        record_degraded("adhoc_endpoint_invalid", type(exc).__name__)
        return None
    if target.container_name is not None or target.cwd is not None:
        return None
    alias = re.sub(r"[^A-Za-z0-9._-]+", "-", target.host).strip("-") or "host"
    return MachineRecord(alias=alias, ssh_host=target.host, ssh_port=target.port, ssh_user=target.user)


def expand_host_aliases(
    specs: str | Sequence[str] | None,
    registry: MachinesRegistry,
    *,
    allow_adhoc: bool = True,
) -> tuple[MachineRecord, ...]:
    """Dynamically expand host aliases, tags (`@tag`/`tag:x`), ranges (`a3-[0-3]`), globs, and all."""
    if specs is None:
        return tuple(registry.machines[a] for a in registry.aliases())

    raw_tokens: list[str] = []
    items = [specs] if isinstance(specs, str) else list(specs)
    for item in items:
        for part in item.split(","):
            stripped = part.strip()
            if stripped:
                raw_tokens.append(stripped)

    if not raw_tokens:
        return tuple(registry.machines[a] for a in registry.aliases())

    resolved: list[MachineRecord] = []
    seen_keys: set[str] = set()

    def _add(rec: MachineRecord) -> None:
        dedup_key = f"{rec.alias}|{rec.canonical_host_id}"
        if dedup_key not in seen_keys:
            seen_keys.add(dedup_key)
            resolved.append(rec)

    for raw_token in raw_tokens:
        for token in _expand_numeric_brackets(raw_token):
            if token in ("all", "*"):
                for alias in registry.aliases():
                    _add(registry.machines[alias])
                continue
            if token.startswith("@") or token.startswith("tag:"):
                tag = token[1:] if token.startswith("@") else token[4:]
                matched_tag = [
                    registry.machines[a]
                    for a in registry.aliases()
                    if tag in registry.machines[a].tags
                ]
                if not matched_tag:
                    raise MachinesRegistryError(
                        "MACHINE_NOT_FOUND",
                        f"No machines match tag {tag!r} in {registry.path}.",
                        "Verify machine tags in ~/.mindie/machines.json.",
                        exit_code=ExitCode.USAGE_ERROR,
                    )
                for rec in matched_tag:
                    _add(rec)
                continue
            direct = registry.get(token)
            if direct is not None:
                _add(direct)
                continue
            if allow_adhoc and token.split("@", 1)[-1].startswith("["):
                adhoc = _parse_adhoc_machine(token)
                if adhoc is not None:
                    _add(adhoc)
                    continue
            if any(ch in token for ch in ("*", "?", "[")):
                matched_glob = [
                    registry.machines[a]
                    for a in registry.aliases()
                    if fnmatch.fnmatchcase(a, token)
                ]
                if not matched_glob:
                    raise MachinesRegistryError(
                        "MACHINE_NOT_FOUND",
                        f"No machines match pattern {token!r} in {registry.path}.",
                        "Check available aliases with `mindie-agent host list`.",
                        exit_code=ExitCode.USAGE_ERROR,
                    )
                for rec in matched_glob:
                    _add(rec)
                continue
            if allow_adhoc:
                adhoc = _parse_adhoc_machine(token)
                if adhoc is not None:
                    _add(adhoc)
                    continue
            raise MachinesRegistryError(
                "MACHINE_NOT_FOUND",
                f"Unknown machine alias {token!r} in {registry.path}.",
                f"Register {token!r} in ~/.mindie/machines.json or pass an explicit user@host:port.",
                exit_code=ExitCode.USAGE_ERROR,
            )

    return tuple(resolved)


@dataclass(frozen=True, slots=True)
class LegacyEndpointsInfo:
    """Read-only summary of a legacy v0.1 `~/.mindie/endpoints.json` file."""

    path: Path
    default_alias: str | None
    aliases: tuple[str, ...]
    skipped_aliases: tuple[str, ...] = ()
    parse_error: str | None = None


@dataclass(frozen=True, slots=True)
class LegacyMigrationResult:
    """Immutable receipt returned by `migrate_legacy_endpoints()`."""

    source_path: Path
    target_path: Path
    dry_run: bool
    migrated_aliases: tuple[str, ...]
    skipped_existing: tuple[str, ...] = ()
    skipped_invalid: tuple[str, ...] = ()
    default_alias: str | None = None


def default_legacy_endpoints_path(
    *,
    config_home: Path | None = None,
    machines_path: Path | None = None,
) -> Path:
    """Return legacy v0.1 endpoints.json sibling path without touching disk."""
    if machines_path is not None:
        return machines_path.with_name("endpoints.json")
    base = config_home if config_home is not None else resolve_config_home()
    return base / "endpoints.json"


def _convert_v01_endpoint_entry(
    alias: str,
    raw: Mapping[str, Any],
    *,
    now_iso: str,
) -> dict[str, Any] | None:
    """Convert one v0.1 endpoints.json entry into a validated mindie-machines/2 mapping."""
    cleaned_alias = alias.strip()
    if not _ALIAS_RE.match(cleaned_alias):
        return None
    ssh_host = str(raw.get("ssh_host") or raw.get("host") or "").strip()
    if not ssh_host:
        return None
    raw_port = raw.get("ssh_port")
    if raw_port is None:
        raw_port = raw.get("port")
    try:
        ssh_port = int(raw_port) if raw_port is not None else 22
    except (TypeError, ValueError):
        return None
    if not (1 <= ssh_port <= 65535):
        return None
    ssh_user = str(raw.get("ssh_user") or raw.get("user") or "root").strip() or "root"
    auth_ref = str(raw.get("auth_ref") or "").strip() or None
    raw_tags = raw.get("tags")
    tags_list: list[str] = (
        [t.strip() for t in raw_tags if isinstance(t, str) and t.strip()]
        if isinstance(raw_tags, list)
        else []
    )
    if "migrated-v0.1" not in tags_list:
        tags_list.append("migrated-v0.1")

    converted: dict[str, Any] = {
        "ssh_host": ssh_host,
        "ssh_port": ssh_port,
        "ssh_user": ssh_user,
        "auth_ref": auth_ref,
        "machine_type": _parse_chip_family(raw.get("machine_type", "unknown")),
        "soc_name": str(raw.get("soc_name", "")),
        "tags": tags_list,
        "updated_at": now_iso,
    }
    for opt_key in ("cwd", "root", "identity_file", "runtime_env_file", "default_python"):
        opt_val = raw.get(opt_key)
        if isinstance(opt_val, str) and opt_val.strip():
            converted[opt_key] = opt_val.strip()

    raw_ctr = raw.get("container")
    if isinstance(raw_ctr, Mapping):
        c_name = str(raw_ctr.get("name") or "").strip()
        if c_name:
            c_mode = str(raw_ctr.get("mode") or "docker_exec").strip().lower()
            if c_mode not in _VALID_CONTAINER_MODES:
                c_mode = "docker_exec"
            c_ssh_port_raw = raw_ctr.get("ssh_port")
            c_ssh_port: int | None = None
            if c_mode == "ssh":
                try:
                    cand_port = int(c_ssh_port_raw) if c_ssh_port_raw is not None else None
                except (TypeError, ValueError):
                    cand_port = None
                if cand_port is not None and 1 <= cand_port <= 65535:
                    c_ssh_port = cand_port
                else:
                    c_mode = "docker_exec"
            c_cid = raw_ctr.get("container_id")
            if c_cid is None:
                c_cid = raw_ctr.get("id")
            converted["container"] = {
                "mode": c_mode,
                "name": c_name,
                "image": str(raw_ctr.get("image") or ""),
                "python": str(raw_ctr["python"]) if raw_ctr.get("python") is not None else None,
                "privileged": bool(raw_ctr.get("privileged", True)),
                "ssh_port": c_ssh_port,
                "container_id": str(c_cid) if c_cid is not None else None,
            }

    try:
        machine_from_dict(cleaned_alias, converted)
    except MachinesRegistryError as exc:
        record_degraded("legacy_machine_invalid", type(exc).__name__)
        return None
    return converted


def inspect_legacy_endpoints(
    endpoints_path: Path | None = None,
    *,
    config_home: Path | None = None,
    machines_path: Path | None = None,
) -> LegacyEndpointsInfo | None:
    """Inspect legacy v0.1 endpoints.json strictly read-only; return None if absent."""
    path = (
        endpoints_path
        if endpoints_path is not None
        else default_legacy_endpoints_path(config_home=config_home, machines_path=machines_path)
    )
    if not path.is_file():
        return None
    try:
        raw_text = path.read_text(encoding="utf-8-sig")
    except TimeoutError:
        raise
    except OSError as exc:
        return LegacyEndpointsInfo(path=path, default_alias=None, aliases=(), parse_error=str(exc))

    try:
        doc = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return LegacyEndpointsInfo(
            path=path,
            default_alias=None,
            aliases=(),
            parse_error=f"JSON decode error at line {exc.lineno}, col {exc.colno}: {exc.msg}",
        )

    if not isinstance(doc, Mapping):
        return LegacyEndpointsInfo(
            path=path,
            default_alias=None,
            aliases=(),
            parse_error=f"Expected JSON object in {path}",
        )

    raw_eps = doc.get("endpoints")
    if not isinstance(raw_eps, Mapping):
        return LegacyEndpointsInfo(
            path=path,
            default_alias=None,
            aliases=(),
            parse_error="Missing 'endpoints' object in endpoints.json",
        )

    now_iso = _utc_now_iso()
    valid_aliases: list[str] = []
    skipped_aliases: list[str] = []
    for alias, entry in raw_eps.items():
        if not isinstance(alias, str) or not isinstance(entry, Mapping):
            skipped_aliases.append(str(alias))
            continue
        if _convert_v01_endpoint_entry(alias, entry, now_iso=now_iso) is not None:
            valid_aliases.append(alias.strip())
        else:
            skipped_aliases.append(alias)

    raw_default = doc.get("default_alias")
    default_alias = raw_default.strip() if isinstance(raw_default, str) and raw_default.strip() else None
    return LegacyEndpointsInfo(
        path=path,
        default_alias=default_alias,
        aliases=tuple(sorted(valid_aliases)),
        skipped_aliases=tuple(sorted(skipped_aliases)),
    )


def migrate_legacy_endpoints(
    *,
    endpoints_path: Path | None = None,
    machines_path: Path | None = None,
    config_home: Path | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
) -> LegacyMigrationResult:
    """Convert legacy v0.1 endpoints.json into mindie-machines/2 machines.json without touching source."""
    target = (
        machines_path
        if machines_path is not None
        else default_machines_path(config_home=config_home)
    )
    source = (
        endpoints_path
        if endpoints_path is not None
        else default_legacy_endpoints_path(config_home=config_home, machines_path=target)
    )
    if not source.is_file():
        raise MachinesRegistryError(
            "LEGACY_ENDPOINTS_NOT_FOUND",
            f"Legacy v0.1 endpoints.json not found at {source}.",
            "Pass `--source <path/to/endpoints.json>` or register hosts with `mindie-agent host add`.",
            exit_code=ExitCode.USAGE_ERROR,
        )
    try:
        raw_text = source.read_text(encoding="utf-8-sig")
    except TimeoutError:
        raise
    except OSError as exc:
        raise MachinesRegistryError(
            "LEGACY_ENDPOINTS_CORRUPT",
            f"Unable to read legacy endpoints file {source}: {exc}",
            f"Check filesystem permissions on {source}.",
            exit_code=ExitCode.USAGE_ERROR,
        ) from exc

    try:
        raw_doc = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise MachinesRegistryError(
            "LEGACY_ENDPOINTS_CORRUPT",
            f"Corrupt JSON in legacy endpoints file {source} at line {exc.lineno}, col {exc.colno}: {exc.msg}",
            f"Repair JSON syntax in {source} before running `mindie-agent host migrate`.",
            exit_code=ExitCode.USAGE_ERROR,
        ) from exc

    if not isinstance(raw_doc, Mapping) or not isinstance(raw_doc.get("endpoints"), Mapping):
        raise MachinesRegistryError(
            "LEGACY_ENDPOINTS_CORRUPT",
            f"Expected JSON object with 'endpoints' mapping in {source}.",
            f"Verify {source} is a valid v0.1 endpoints.json file.",
            exit_code=ExitCode.USAGE_ERROR,
        )

    now_iso = _utc_now_iso()
    converted_entries: dict[str, dict[str, Any]] = {}
    skipped_invalid: list[str] = []
    for alias, entry in raw_doc["endpoints"].items():
        if not isinstance(alias, str) or not isinstance(entry, Mapping):
            skipped_invalid.append(str(alias))
            continue
        conv = _convert_v01_endpoint_entry(alias, entry, now_iso=now_iso)
        if conv is None:
            skipped_invalid.append(alias)
        else:
            converted_entries[alias.strip()] = conv

    raw_default = raw_doc.get("default_alias")
    legacy_default = raw_default.strip() if isinstance(raw_default, str) and raw_default.strip() else None

    if dry_run:
        doc = _read_raw_document(target)
        existing_map = doc["machines"]
        migrated: list[str] = []
        skipped_existing: list[str] = []
        for alias in sorted(converted_entries):
            if alias in existing_map and not overwrite:
                skipped_existing.append(alias)
            else:
                migrated.append(alias)
        existing_default = doc.get("default_alias") if isinstance(doc.get("default_alias"), str) else None
        chosen_default = existing_default
        if not chosen_default and legacy_default and (legacy_default in existing_map or legacy_default in migrated):
            chosen_default = legacy_default
        return LegacyMigrationResult(
            source_path=source,
            target_path=target,
            dry_run=True,
            migrated_aliases=tuple(migrated),
            skipped_existing=tuple(skipped_existing),
            skipped_invalid=tuple(sorted(skipped_invalid)),
            default_alias=chosen_default,
        )

    lock_path = _lock_path_for(target)
    with FileLock(lock_path, deadline=Deadline.from_timeout(_LOCK_TIMEOUT_S)):
        doc = _read_raw_document(target)
        machines_map: dict[str, Any] = dict(doc["machines"])
        migrated = []
        skipped_existing = []
        for alias in sorted(converted_entries):
            if alias in machines_map and not overwrite:
                skipped_existing.append(alias)
                continue
            machines_map[alias] = converted_entries[alias]
            migrated.append(alias)

        existing_default = doc.get("default_alias") if isinstance(doc.get("default_alias"), str) else None
        chosen_default = existing_default
        if not chosen_default and legacy_default and legacy_default in machines_map:
            chosen_default = legacy_default

        new_doc: dict[str, Any] = {
            **doc,
            "schema_version": MACHINES_SCHEMA_VERSION,
            "machines": machines_map,
        }
        if chosen_default is not None:
            new_doc["default_alias"] = chosen_default
        _write_raw_document(target, new_doc)

    return LegacyMigrationResult(
        source_path=source,
        target_path=target,
        dry_run=False,
        migrated_aliases=tuple(migrated),
        skipped_existing=tuple(skipped_existing),
        skipped_invalid=tuple(sorted(skipped_invalid)),
        default_alias=chosen_default,
    )


def machine_to_target_spec(
    record: MachineRecord,
    *,
    use_container: bool = False,
    identity_file: str | None = None,
    cwd: str | None = None,
) -> TargetSpec:
    """Project a MachineRecord into a frozen mindie_agent.remote.api.TargetSpec."""
    entry: dict[str, Any] = {
        "ssh_host": record.ssh_host,
        "ssh_port": record.ssh_port,
        "ssh_user": record.ssh_user,
        "auth_ref": record.auth_ref,
        "proxy_jump": dict(record.extra_fields).get("proxy_jump"),
        "identity_file": record.identity_file if identity_file is None else identity_file,
        "machine_type": record.machine_type if record.machine_type != "unknown" else None,
    }
    if use_container and record.container is not None:
        entry["container"] = {
            "mode": record.container.mode,
            "name": record.container.name,
            "container_id": record.container.container_id,
            "ssh_port": record.container.ssh_port,
            "python": record.container.python,
        }
    return target_from_machine_entry(record.alias, entry, cwd_override=cwd)
