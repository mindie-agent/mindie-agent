# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""[Role] Single-target syntax parser, shared ~/.mindie/machines.json + ~/.ssh/config mtime-cached
readers, static TargetResolver registry, path/env policies, and lean local state indices.

[Invariants]
- Depends only on stdlib, mindie_agent.core, and mindie_agent.remote.api (zero upward imports).
- Corrupt ~/.mindie/machines.json raises RemoteError honestly (never silently treated as empty).
- Lock files (machines.json.lock, .prune.lock) are NEVER unlinked.
- Local state lives strictly under REMOTE_DEV_STATE_DIR / MINDIE_DATA_HOME/remote-dev /
  ~/.mindie/state/remote-dev (never under <cwd>/state) with zero local job log mirroring.
- Lazy state pruning never removes active/prepared/stopping/unknown jobs.
[Timeouts & Locks] FileLock with bounded deadline for machines.json writes; singleflight lock
with 300s cooldown and 2.0s monotonic budget for lazy state pruning.
[Side-Effect Policy] Zero side effects on import; read paths perform zero disk writes.
"""

from __future__ import annotations

import getpass
import hashlib
import importlib.util
import json
import math
import ntpath
import os
import posixpath
import re
import shlex
import stat
import struct
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path, PureWindowsPath
from typing import Any, Literal

from mindie_agent.core.api import (
    Deadline,
    FileLock,
    OutcomeState,
    PlatformKind,
    StateCorruptError,
    SubmissionState,
    atomic_write_text,
    current_platform,
    is_pe_binary,
    is_wsl_drvfs,
    resolve_config_home,
    resolve_git,
    strip_extended_path_prefix,
    try_singleflight_lock,
    which_native,
)
from mindie_agent.core.cli_kit import InputPayloadError
from mindie_agent.core.observability import record_degraded
from mindie_agent.core.platform import is_pe_binary_header, resolve_data_home
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.core.redact import is_ip_literal
from mindie_agent.core.task_target import resolve_task_target
from mindie_agent.remote.api import (
    ContainerMode,
    JobLifecycleState,
    PathPolicyError,
    ReadLedgerEntry,
    RemoteError,
    RemoteJobState,
    TargetResolver,
    TargetSpec,
)

__all__ = (
    "MACHINES_SCHEMA_V2",
    "TargetSpec",
    "apply_target_scope",
    "parse_explicit_endpoint",
    "target_from_machine_entry",
    "MAX_READ_LEDGER_ENTRIES",
    "build_runtime_env_prefix",
    "TRIPLET_NO_MUX_OPTS",
    "build_ssh_argv",
    "clear_caches",
    "clear_ssh_discovery_cache",
    "discover_ssh_binary",
    "effective_ssh_config_opts",
    "ssh_destination",
    "clear_target_resolvers",
    "endpoint_key_for_target",
    "get_job_state",
    "get_read_entry",
    "is_valid_container_id_64",
    "lazy_prune_state",
    "list_job_states",
    "load_jobs_index",
    "load_machines_doc",
    "load_read_ledger",
    "machines_json_path",
    "parse_ssh_config",
    "record_read_entry",
    "register_target_resolver",
    "remove_machine_auth_ref",
    "resolve_state_dir",
    "resolve_target",
    "unregister_target_resolver",
    "update_machine_entry",
    "upsert_job_state",
    "validate_remote_path",
    "write_receipt",
)

MACHINES_SCHEMA_V2 = "mindie-machines/2"
_TARGET_HINT = "Use local tools or a known alias/host:port."
MAX_READ_LEDGER_ENTRIES = 4096
_HEX_LOWER = frozenset("0123456789abcdef")
_WINDOWS_DRIVE_ROOT = r"[A-Za-z]:[/\\]"
_READ_LEDGER_RETENTION_S = 7.0 * 86400.0
_JOB_TERMINAL_RETENTION_S = 14.0 * 86400.0
_JOB_TERMINAL_MAX_COUNT = 128
_RECEIPT_RETENTION_S = 7.0 * 86400.0
_ACTIVE_JOB_STATES = frozenset(
    {
        JobLifecycleState.PREPARED,
        JobLifecycleState.RUNNING,
        JobLifecycleState.STOPPING,
        JobLifecycleState.UNKNOWN,
    }
)
_TERMINAL_JOB_STATES = frozenset(
    {
        JobLifecycleState.COMPLETED,
        JobLifecycleState.FAILED,
        JobLifecycleState.KILLED,
        JobLifecycleState.STALE,
    }
)

_LOCK = threading.RLock()
_RESOLVERS: list[TargetResolver] = []
_MACHINES_CACHE: dict[str, tuple[tuple[int, int, int], dict[str, Any]]] = {}


def clear_caches() -> None:
    """Clear the in-process machines.json cache."""
    with _LOCK:
        _MACHINES_CACHE.clear()


def register_target_resolver(resolver: TargetResolver) -> None:
    """Register a static in-process TargetResolver (replaces dynamic REMOTE_DEV_RESOLVERS)."""
    if not isinstance(resolver, TargetResolver):
        raise TypeError("resolver must implement TargetResolver protocol")
    with _LOCK:
        if resolver not in _RESOLVERS:
            _RESOLVERS.append(resolver)


def unregister_target_resolver(resolver: TargetResolver) -> None:
    """Unregister a previously registered TargetResolver."""
    with _LOCK:
        if resolver in _RESOLVERS:
            _RESOLVERS.remove(resolver)


def clear_target_resolvers() -> None:
    """Clear all registered TargetResolver instances."""
    with _LOCK:
        _RESOLVERS.clear()


def is_valid_container_id_64(value: str | None) -> bool:
    """Return True iff value is strictly 64 lowercase hex characters."""
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(ch in _HEX_LOWER for ch in value)


def _is_valid_short_container_id(value: str | None) -> bool:
    """Return True iff value is a Docker-style 12..63 lowercase hex container ID prefix."""
    if not isinstance(value, str) or not (12 <= len(value) < 64):
        return False
    return all(ch in _HEX_LOWER for ch in value)


def machines_json_path() -> Path:
    """Return canonical shared ~/.mindie/machines.json path."""
    return resolve_config_home() / "machines.json"


def _stat_signature(path: Path) -> tuple[int, int, int] | None:
    try:
        st = os.stat(path)
    except TimeoutError:
        raise
    except FileNotFoundError:
        return None
    return (int(st.st_mtime_ns), int(st.st_size), int(st.st_ctime_ns))


def _default_machines_doc() -> dict[str, Any]:
    return {"schema_version": MACHINES_SCHEMA_V2, "default_alias": None, "machines": {}}


def load_machines_doc(*, machines_path: Path | None = None) -> dict[str, Any]:
    """Load ~/.mindie/machines.json with (mtime_ns, size) cache; raise honestly on corruption."""
    path = Path(machines_path) if machines_path is not None else machines_json_path()
    cache_key = str(path)
    try:
        sig = _stat_signature(path)
    except TimeoutError:
        raise
    except OSError as exc:
        raise RemoteError(
            "machines_json_unreadable", f"Cannot inspect {path}: {exc}",
            details={"path": str(path)},
        ) from exc
    if sig is None:
        with _LOCK:
            _MACHINES_CACHE.pop(cache_key, None)
        return _default_machines_doc()

    with _LOCK:
        cached = _MACHINES_CACHE.get(cache_key)
        if cached is not None and cached[0] == sig:
            return json.loads(json.dumps(cached[1]))

    try:
        raw_text = path.read_text(encoding="utf-8-sig")
    except TimeoutError:
        raise
    except FileNotFoundError:
        with _LOCK:
            _MACHINES_CACHE.pop(cache_key, None)
        return _default_machines_doc()
    except (OSError, UnicodeError) as exc:
        raise RemoteError(
            "machines_json_unreadable",
            f"Failed to read {path}: {exc}",
            submission_state=SubmissionState.NOT_SENT,
            details={"path": str(path)},
        ) from exc

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise RemoteError(
            "machines_json_corrupt",
            f"Corrupt JSON in {path} at line {exc.lineno}, col {exc.colno}: {exc.msg}",
            submission_state=SubmissionState.NOT_SENT,
            details={"path": str(path), "line": exc.lineno, "col": exc.colno},
            input_repair={
                "field": "machines.json",
                "problem": "JSON syntax error",
                "suggestion": f"Repair or restore valid JSON in {path}",
            },
        ) from exc

    if not isinstance(parsed, dict):
        raise RemoteError(
            "machines_json_corrupt",
            f"Expected JSON object in {path}, got {type(parsed).__name__}",
            submission_state=SubmissionState.NOT_SENT,
            details={"path": str(path)},
        )

    machines = parsed.get("machines")
    if not isinstance(machines, dict):
        raise RemoteError(
            "machines_json_corrupt",
            f"Expected 'machines' to be a JSON object in {path}",
            submission_state=SubmissionState.NOT_SENT,
            details={"path": str(path)},
        )

    normalized: dict[str, Any] = {
        "schema_version": parsed.get("schema_version") or parsed.get("schema") or MACHINES_SCHEMA_V2,
        "default_alias": parsed.get("default_alias"),
        "machines": dict(machines),
    }
    for k, v in parsed.items():
        if k not in normalized and k != "schema":
            normalized[k] = v

    with _LOCK:
        _MACHINES_CACHE[cache_key] = (sig, normalized)
    return json.loads(json.dumps(normalized))


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in patch.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def update_machine_entry(
    alias: str,
    patch: dict[str, Any],
    *,
    set_default: bool = False,
    machines_path: Path | None = None,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Atomically deep-merge a machine entry in ~/.mindie/machines.json under machines.json.lock."""
    if not alias or not alias.strip():
        raise ValueError("alias must be non-empty")
    path = Path(machines_path) if machines_path is not None else machines_json_path()
    lock_path = path.parent / f"{path.name}.lock"
    deadline = Deadline.from_timeout(timeout_s)
    with FileLock(lock_path, shared=False, deadline=deadline):
        doc = load_machines_doc(machines_path=path)
        machines = doc.setdefault("machines", {})
        existing = machines.get(alias)
        if not isinstance(existing, dict):
            existing = {}
        machines[alias] = _deep_merge(existing, patch)
        doc["schema_version"] = MACHINES_SCHEMA_V2
        doc.pop("schema", None)
        if set_default:
            doc["default_alias"] = alias
        text = json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        atomic_write_text(path, text, mode=0o600)
        sig = _stat_signature(path)
        with _LOCK:
            if sig is not None:
                _MACHINES_CACHE[str(path)] = (sig, doc)
            else:
                _MACHINES_CACHE.pop(str(path), None)
        return json.loads(json.dumps(doc))


def remove_machine_auth_ref(
    auth_id: str,
    *,
    machines_path: Path | None = None,
    timeout_s: float = 10.0,
) -> int:
    """Clear dangling auth_ref pointers matching auth_id in machines.json; return updated count."""
    path = Path(machines_path) if machines_path is not None else machines_json_path()
    if not path.exists():
        return 0
    lock_path = path.parent / f"{path.name}.lock"
    deadline = Deadline.from_timeout(timeout_s)
    updated = 0
    with FileLock(lock_path, shared=False, deadline=deadline):
        doc = load_machines_doc(machines_path=path)
        machines = doc.get("machines", {})
        for entry in machines.values():
            if isinstance(entry, dict) and entry.get("auth_ref") == auth_id:
                entry.pop("auth_ref", None)
                updated += 1
        if updated > 0:
            text = json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
            atomic_write_text(path, text, mode=0o600)
            sig = _stat_signature(path)
            with _LOCK:
                if sig is not None:
                    _MACHINES_CACHE[str(path)] = (sig, doc)
                else:
                    _MACHINES_CACHE.pop(str(path), None)
    return updated


@dataclass(frozen=True, slots=True)
class _SshConfigLookup:
    path: Path | None

    def __getitem__(self, alias: str) -> dict[str, str]:
        options, matched, _ = resolve_ssh_config(alias, ssh_config_path=self.path)
        if not matched:
            raise KeyError(alias)
        return options


def parse_ssh_config(*, ssh_config_path: Path | None = None) -> _SshConfigLookup:
    """Provide indexed lookup of a known alias through OpenSSH."""
    return _SshConfigLookup(ssh_config_path)


def resolve_ssh_config(
    host: str,
    *,
    ssh_config_path: Path | None = None,
    port: int | None = None,
    user: str | None = None,
    proxy_jump: str | None = None,
    extra_ssh_opts: Sequence[str] = (),
    ssh_bin: str | None = None,
    deadline: Deadline | None = None,
    include_default_identities: bool = True,
) -> tuple[dict[str, str], bool, str | None]:
    """Ask OpenSSH for effective values and whether a destination-specific stanza matched."""
    _validate_ssh_arg_token(host, "host")
    config = ssh_config_path or os.environ.get("MINDIE_SSH_CONFIG")
    if config:
        selected = str(Path(config).expanduser().absolute())
        if not Path(selected).is_file():
            raise RemoteError("ssh_config_unreadable", f"Cannot read SSH configuration {selected}",
                              details={"path": selected})
        config_opts = ("-F", selected)
    elif not (Path.home() / ".ssh" / "config").is_file() and not any(
        opt.startswith(("-F", "-J", "ProxyCommand=", "ProxyJump=")) for opt in extra_ssh_opts
    ):
        return {}, False, None
    else:
        config_opts = effective_ssh_config_opts(extra_ssh_opts)
        selected = config_opts[1] if config_opts else None
    bom_tmp_dir: str | None = None
    effective_config_opts = config_opts
    try:
        if selected is not None and config_opts == ("-F", selected):
            try:
                raw_cfg = Path(selected).read_bytes()
            except TimeoutError:
                raise
            except OSError:
                raw_cfg = b""
            if raw_cfg.startswith(b"\xef\xbb\xbf"):
                import tempfile

                bom_tmp_dir = tempfile.mkdtemp(prefix="mindie-sshcfg-")
                bom_clean = Path(bom_tmp_dir) / "ssh_config"
                bom_clean.write_bytes(raw_cfg[3:].replace(b"\r\n", b"\n"))
                effective_config_opts = ("-F", str(bom_clean))
        argv = [ssh_bin or discover_ssh_binary(), "-vv", "-G", "-T", *effective_config_opts]
        if not include_default_identities:
            # An IdentityFile entry keeps OpenSSH from populating its built-in list.
            argv.extend(("-o", "IdentityFile=none"))
        if user is not None:
            argv.extend(("-l", _validate_ssh_arg_token(user, "user")))
        if port is not None:
            argv.extend(("-p", str(port)))
        if proxy_jump is not None:
            argv.extend(("-J", validate_proxy_jump(proxy_jump)))
        argv.extend((*extra_ssh_opts, "--", host))
        budget = Deadline.from_timeout(3.0, cleanup_grace_s=0.0)
        result = run_owned(ProcessSpec(
            argv=tuple(argv), deadline=budget if deadline is None else deadline.tighter(budget),
            max_capture_bytes=128 * 1024, env_overrides=(("LC_ALL", "C"),),
        ))
    finally:
        if bom_tmp_dir is not None:
            import shutil

            shutil.rmtree(bom_tmp_dir, ignore_errors=True)
    diagnostic = result.stderr.decode("utf-8", errors="replace")
    if result.outcome is not OutcomeState.SUCCEEDED or result.stderr_truncated or result.stdout_truncated:
        raise RemoteError(
            "ssh_config_invalid", f"OpenSSH could not resolve {host!r} (exit={result.exit_code}): {diagnostic[-2000:]}",
            submission_state=SubmissionState.NOT_SENT,
        )

    options: dict[str, str] = {}
    for line in result.stdout.decode("utf-8", errors="replace").splitlines():
        key, _, value = line.partition(" ")
        if value and value != "none":
            options.setdefault(key, value)
    matched = False
    host_match = False
    for line in diagnostic.splitlines():
        if re.match(r"debug1: .* line \d+: Applying options for (?!\*$)", line):
            matched = True
        criteria = re.match(r"debug2: checking match for '(.*)' host ", line)
        if criteria:
            host_match = re.search(
                r"(?:^| )!?(?:host|originalhost) (?!\*(?: |$))\S|(?:^| )!?exec .*%[hn]",
                criteria[1],
            ) is not None
        if line == "debug2: match found" and host_match:
            matched = True
    return options, matched, selected


def validate_proxy_jump(value: str) -> str:
    """Validate an explicit comma-separated OpenSSH jump chain."""
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_@.:/%+,\[\]-]+", value):
        raise RemoteError("invalid_ssh_argument", "Supply one nonempty OpenSSH argument in proxy_jump",
                          submission_state=SubmissionState.NOT_SENT)
    return _validate_ssh_arg_token(value, "proxy_jump")


def with_ssh_route(
    target: TargetSpec,
    *,
    ssh_config_path: Path | None = None,
    extra_ssh_opts: Sequence[str] = (),
    ssh_bin: str | None = None,
    deadline: Deadline | None = None,
) -> TargetSpec:
    """Resolve effective routing without changing the durable target address."""
    routed, _ = resolve_ssh_route(
        target, ssh_config_path=ssh_config_path, extra_ssh_opts=extra_ssh_opts,
        ssh_bin=ssh_bin, deadline=deadline,
    )
    return routed


def resolve_ssh_route(
    target: TargetSpec,
    *,
    ssh_config_path: Path | None = None,
    extra_ssh_opts: Sequence[str] = (),
    ssh_bin: str | None = None,
    deadline: Deadline | None = None,
) -> tuple[TargetSpec, bool]:
    """Resolve the route and report whether matched SSH config supplies an identity or proxy."""
    options, matched, selected = resolve_ssh_config(
        ssh_destination(target), ssh_config_path=ssh_config_path or target.ssh_config_file,
        port=target.port, user=target.user, proxy_jump=target.proxy_jump,
        extra_ssh_opts=extra_ssh_opts, ssh_bin=ssh_bin, deadline=deadline,
        include_default_identities=False,
    )
    if not options:
        return target, False
    proxy_override = target.proxy_jump is not None or any(
        opt.startswith("-J") or re.match(r"(?:-o\s*)?proxy(?:jump|command)[\s=]", opt, re.IGNORECASE)
        for opt in extra_ssh_opts
    )
    identity_override = any(
        opt.startswith("-i") or re.match(r"(?:-o\s*)?identityfile[\s=]", opt, re.IGNORECASE)
        for opt in extra_ssh_opts
    )
    config_supplies_identity_or_proxy = matched and (
        ("identityfile" in options and not identity_override)
        or (not proxy_override and ("proxyjump" in options or "proxycommand" in options))
    )
    routed = replace(
        target, effective_host=options.get("hostname"), config_proxy_jump=options.get("proxyjump"),
        proxy_command=options.get("proxycommand"), ssh_config_file=selected,
    )
    return routed, config_supplies_identity_or_proxy


def _validate_host_and_user(host: str, user: str, port: int) -> None:
    if not host or host.startswith("-") or any(ch.isspace() for ch in host) or "\x00" in host:
        raise RemoteError(
            "invalid_target_host",
            f"Invalid target host: {host!r}",
            submission_state=SubmissionState.NOT_SENT,
        )
    if not user or user.startswith("-") or any(ch.isspace() for ch in user) or "\x00" in user:
        raise RemoteError(
            "invalid_target_user",
            f"Invalid target user: {user!r}",
            submission_state=SubmissionState.NOT_SENT,
        )
    if not isinstance(port, int) or isinstance(port, bool) or not (1 <= port <= 65535):
        raise RemoteError(
            "invalid_target_port",
            f"Invalid target port: {port!r} (expected 1..65535)",
            submission_state=SubmissionState.NOT_SENT,
        )


def _split_target_cwd(raw_target: str) -> tuple[str, str | None]:
    """Split the first POSIX or drive-letter cwd delimiter without consuming the port."""
    delimiter = re.search(rf":(?=/|{_WINDOWS_DRIVE_ROOT})", raw_target)
    if delimiter is None:
        return raw_target, None
    endpoint = raw_target[:delimiter.start()]
    cwd = raw_target[delimiter.end():]
    return endpoint, validate_remote_path(cwd)


def _parse_explicit_endpoint(
    endpoint: str,
) -> tuple[str | None, str, int | None, str | None]:
    """Parse `[user@]host[:port][/container]` (IPv4, hostname, or bracketed IPv6)."""
    rest = endpoint
    user: str | None = None
    if "@" in rest:
        user, rest = rest.split("@", 1)
        if not user:
            raise RemoteError(
                "invalid_target",
                f"Empty user before '@' in target {endpoint!r}",
                submission_state=SubmissionState.NOT_SENT,
            )

    container: str | None = None
    if "/" in rest:
        rest, container = rest.split("/", 1)
        if not container or "/" in container or container.startswith("-"):
            raise RemoteError(
                "invalid_target_container",
                f"Invalid container name in target {endpoint!r}",
                submission_state=SubmissionState.NOT_SENT,
            )

    port: int | None = None
    host = rest
    if rest.startswith("["):
        end_bracket = rest.find("]")
        if end_bracket < 0:
            raise RemoteError(
                "invalid_target_host",
                f"Unclosed IPv6 bracket in target {endpoint!r}",
                submission_state=SubmissionState.NOT_SENT,
            )
        host = rest[1:end_bracket]
        after = rest[end_bracket + 1 :]
        if after:
            if not after.startswith(":"):
                raise RemoteError(
                    "invalid_target",
                    f"Unexpected suffix after IPv6 host in target {endpoint!r}",
                    submission_state=SubmissionState.NOT_SENT,
                )
            port = _parse_port_str(after[1:], endpoint)
    elif ":" in rest:
        host_part, port_part = rest.rsplit(":", 1)
        host = host_part
        port = _parse_port_str(port_part, endpoint)

    if not host:
        raise RemoteError(
            "invalid_target_host",
            f"Empty host in target {endpoint!r}",
            submission_state=SubmissionState.NOT_SENT,
        )
    return user, host, port, container


def parse_explicit_endpoint(
    endpoint: str, *, default_user: str | None = None, default_port: int | None = 22,
) -> TargetSpec:
    """Resolve explicit endpoint syntax without registry or SSH configuration lookups."""
    raw, cwd = _split_target_cwd(endpoint.strip())
    user, host, port, container = _parse_explicit_endpoint(raw)
    return _explicit_target_spec(user or default_user, host, port if port is not None else default_port, container, cwd)


def _explicit_target_spec(
    user: str | None, host: str, port: int | None, container: str | None, cwd: str | None,
) -> TargetSpec:
    if port is None:
        raise RemoteError("target_port_required", "Explicit target requires an SSH port", submission_state=SubmissionState.NOT_SENT)
    final_user = user or getpass.getuser()
    _validate_host_and_user(host, final_user, port)
    return TargetSpec(
        host=host, port=port, user=final_user, cwd=cwd,
        container_mode=ContainerMode.DOCKER_EXEC if container else ContainerMode.NONE,
        container_name=container, source="explicit",
    )


def _parse_port_str(port_part: str, raw: str) -> int:
    if not port_part.isascii() or not port_part.isdigit():
        raise RemoteError(
            "invalid_target_port",
            f"Invalid port {port_part!r} in target {raw!r}",
            submission_state=SubmissionState.NOT_SENT,
        )
    port = int(port_part)
    if not (1 <= port <= 65535):
        raise RemoteError(
            "invalid_target_port",
            f"Port out of range (1..65535): {port}",
            submission_state=SubmissionState.NOT_SENT,
        )
    return port


def _decode_container_binding(
    alias: str,
    container_cfg: Mapping[str, Any],
    *,
    default_name: str | None = None,
) -> tuple[ContainerMode, str | None, str | None, int | None, str | None, str | None]:
    """Decode a nested mindie-machines/2 container binding."""
    if "id" in container_cfg:
        raise RemoteError(
            "legacy_container_binding",
            f"Machine {alias!r} uses container.id; run 'mindie-agent host migrate'",
        )
    cname_raw = container_cfg.get("name", default_name)
    if cname_raw is not None and (not isinstance(cname_raw, str) or not cname_raw.strip()):
        raise RemoteError("invalid_container_binding", f"Invalid container name for {alias!r}")
    cname = cname_raw.strip() if cname_raw else None
    raw_cid = container_cfg.get("container_id")

    cid: str | None = None
    if raw_cid is not None:
        if not isinstance(raw_cid, str):
            raise RemoteError(
                "invalid_container_id",
                f"Pinned container_id for alias {alias!r} must be a hex string",
                submission_state=SubmissionState.NOT_SENT,
            )
        cid_clean = raw_cid.strip().lower()
        if cid_clean:
            if is_valid_container_id_64(cid_clean):
                cid = cid_clean
            elif _is_valid_short_container_id(cid_clean):
                # Short Docker IDs (e.g. 12-hex): let ssh_pool pin full 64-hex via docker inspect.
                if cname is None:
                    cname = cid_clean
            else:
                raise RemoteError(
                    "invalid_container_id",
                    f"Pinned container_id for alias {alias!r} must be 64 lowercase hex chars",
                    submission_state=SubmissionState.NOT_SENT,
                )

    raw_mode = container_cfg.get("mode", ContainerMode.DOCKER_EXEC.value)
    if raw_mode not in (ContainerMode.DOCKER_EXEC.value, ContainerMode.SSH.value):
        raise RemoteError("invalid_container_binding", f"Invalid container mode for {alias!r}: {raw_mode!r}")
    mode = ContainerMode(raw_mode)
    raw_ssh_port = container_cfg.get("ssh_port")
    if mode is ContainerMode.SSH:
        if type(raw_ssh_port) is not int or not 1 <= raw_ssh_port <= 65535:
            raise RemoteError("invalid_container_binding", f"Container SSH port required for {alias!r}")
    elif raw_ssh_port is not None or not (cname or cid):
        raise RemoteError("invalid_container_binding", f"Invalid Docker binding for {alias!r}")
    for field in ("ssh_user", "python"):
        raw = container_cfg.get(field)
        if raw is not None and (not isinstance(raw, str) or not raw.strip()):
            raise RemoteError("invalid_container_binding", f"Invalid container {field} for {alias!r}")
    return (mode, cname, cid, raw_ssh_port, container_cfg.get("ssh_user"), container_cfg.get("python"))


def target_from_machine_entry(
    alias: str,
    entry: Mapping[str, Any],
    *,
    force_mode: str | None = None,
    cwd_override: str | None = None,
    container_override: str | None = None,
    default_user: str | None = None,
    default_host: str | None = None,
) -> TargetSpec:
    """Project a registry entry to a target without reading configuration or credentials."""
    host = str(entry.get("ssh_host") or entry.get("host") or default_host or "").strip()
    raw_port = entry.get("ssh_port")
    if raw_port is None:
        raw_port = entry.get("port")
    if raw_port is None:
        port = 22
    elif type(raw_port) is int:
        port = raw_port
    else:
        port = _parse_port_str(str(raw_port).strip(), alias)
    user = str(entry.get("ssh_user") or entry.get("user") or default_user or getpass.getuser()).strip()
    auth_ref = entry.get("auth_ref")
    if auth_ref is not None and (not isinstance(auth_ref, str) or not auth_ref.strip()):
        raise RemoteError("invalid_auth_profile", f"Invalid auth_ref for machine {alias!r}")
    identity_file = entry.get("identity_file")
    if isinstance(identity_file, str) and identity_file.strip():
        identity_file = str(Path(identity_file.strip()).expanduser())
    else:
        identity_file = None
    raw_root = entry.get("root")
    root = validate_remote_path(raw_root) if isinstance(raw_root, str) and raw_root else None
    entry_cwd = entry.get("cwd")
    resolved_cwd = cwd_override or (validate_remote_path(entry_cwd, root=root) if entry_cwd else None)
    if cwd_override is not None and root is not None:
        resolved_cwd = validate_remote_path(cwd_override, root=root)

    if entry.keys() & {"container_mode", "container_name", "container_id"}:
        raise RemoteError(
            "legacy_container_binding",
            f"Machine {alias!r} uses flat container fields; run 'mindie-agent host migrate'",
        )
    containers_map = entry.get("containers", {})
    if not isinstance(containers_map, Mapping):
        raise RemoteError("invalid_container_binding", f"Invalid containers map for {alias!r}")
    mapped_container_key: str | None = None
    if force_mode is not None and force_mode.startswith("container:"):
        mapped_container_key = force_mode[len("container:") :]
        force_mode = None
    elif container_override is not None and container_override in containers_map:
        mapped_container_key = container_override
        container_override = None
        force_mode = None  # An explicit /container overrides the host default, just like an unmapped name.

    container_cfg = (
        containers_map[mapped_container_key] if mapped_container_key is not None
        else entry.get("container")
    )
    if container_cfg is None and mapped_container_key is None:
        raw_cmode, cname, cid, c_ssh_port, c_ssh_user, c_python = (
            ContainerMode.NONE, None, None, None, None, None,
        )
    elif isinstance(container_cfg, Mapping):
        raw_cmode, cname, cid, c_ssh_port, c_ssh_user, c_python = _decode_container_binding(
            alias, container_cfg, default_name=mapped_container_key,
        )
    else:
        raise RemoteError("invalid_container_binding", f"Invalid container binding for {alias!r}")

    cmode = ContainerMode.NONE
    final_cname: str | None = None
    final_cid: str | None = None
    final_port = port
    final_user = user
    final_python = entry.get("default_python")

    if container_override is not None:
        cmode = ContainerMode.DOCKER_EXEC
        final_cname = container_override
        final_cid = None
    elif force_mode == "host":
        cmode = ContainerMode.NONE
    elif force_mode == "docker":
        if raw_cmode is ContainerMode.DOCKER_EXEC and (cname or cid):
            cmode = ContainerMode.DOCKER_EXEC
            final_cname = cname
            final_cid = cid
        elif raw_cmode is ContainerMode.SSH and c_ssh_port:
            cmode = ContainerMode.SSH
            final_cname = cname
            final_cid = cid
            final_port = c_ssh_port
            if c_ssh_user:
                final_user = c_ssh_user
        else:
            raise RemoteError(
                "container_not_configured",
                f"Alias {alias!r} has no container binding for '-docker' suffix",
                submission_state=SubmissionState.NOT_SENT,
                input_repair={
                    "field": "target",
                    "problem": f"Machine {alias!r} does not define a container binding",
                    "suggestion": f"Use '{alias}' or '{alias}-host', or specify '{alias}/<container>'",
                },
            )
    else:
        if raw_cmode is ContainerMode.DOCKER_EXEC and (cname or cid):
            cmode = ContainerMode.DOCKER_EXEC
            final_cname = cname
            final_cid = cid
        elif raw_cmode is ContainerMode.SSH and c_ssh_port:
            cmode = ContainerMode.SSH
            final_cname = cname
            final_cid = cid
            final_port = c_ssh_port
            if c_ssh_user:
                final_user = c_ssh_user

    if cmode is not ContainerMode.NONE and c_python:
        final_python = c_python

    raw_proxy_jump = entry.get("proxy_jump")
    proxy_jump = validate_proxy_jump(raw_proxy_jump) if raw_proxy_jump is not None else None
    _validate_host_and_user(host, final_user, final_port)
    return TargetSpec(
        host=host,
        port=final_port,
        user=final_user,
        alias=alias,
        auth_ref=auth_ref,
        identity_file=identity_file,
        container_mode=cmode,
        container_name=str(final_cname) if final_cname else None,
        container_id=str(final_cid) if final_cid else None,
        root=root,
        cwd=resolved_cwd,
        runtime_env_file=entry.get("runtime_env_file"),
        machine_type=entry.get("machine_type"),
        default_python=str(final_python) if final_python else None,
        source="machines_json",
        proxy_jump=proxy_jump,
    )


def _lookup_machine_alias(
    name: str,
    machines: dict[str, Any],
) -> tuple[str, dict[str, Any], str | None] | None:
    if name in machines:
        entry = machines[name]
        if not isinstance(entry, dict):
            raise RemoteError("machines_json_corrupt", f"Machine {name!r} must be a JSON object")
        return (name, entry, None)
    if name.endswith("-host"):
        base = name[:-5]
        if base in machines and isinstance(machines[base], dict):
            return (base, machines[base], "host")
    if name.endswith("-docker"):
        base = name[:-7]
        if base in machines and isinstance(machines[base], dict):
            return (base, machines[base], "docker")
    # Support bare lookup of an unambiguous named container inside a machine's `containers` map.
    container_matches: list[tuple[str, dict[str, Any]]] = []
    for host_alias, entry in machines.items():
        if not isinstance(entry, dict):
            continue
        cmap = entry.get("containers")
        if isinstance(cmap, dict) and isinstance(cmap.get(name), dict):
            container_matches.append((host_alias, entry))
    if len(container_matches) == 1:
        host_alias, entry = container_matches[0]
        return (host_alias, entry, f"container:{name}")
    return None


def _target_from_ssh_config(
    host: str,
    *,
    ssh_config_path: Path | None,
    cwd: str | None,
    user: str | None = None,
    port: int | None = None,
    container: str | None = None,
) -> TargetSpec | None:
    cfg, matched, selected = resolve_ssh_config(host, ssh_config_path=ssh_config_path, port=port, user=user)
    if not cfg or (not matched and port is None):
        return None
    effective_host = cfg["hostname"]
    effective_user = cfg["user"]
    effective_port = int(cfg["port"])
    _validate_host_and_user(effective_host, effective_user, effective_port)
    configured_alias = matched and not is_ip_literal(host)
    return TargetSpec(
        host=effective_host if configured_alias else host,
        port=effective_port,
        user=effective_user,
        alias=host if configured_alias else None,
        effective_host=effective_host,
        container_mode=ContainerMode.DOCKER_EXEC if container else ContainerMode.NONE,
        container_name=container,
        cwd=cwd,
        source="ssh_config" if configured_alias else "explicit",
        config_proxy_jump=cfg.get("proxyjump"),
        proxy_command=cfg.get("proxycommand"),
        ssh_config_file=selected,
    )


def _missing_target_port() -> RemoteError:
    """Keep the repair bounded independently of the supplied alias or endpoint."""
    return RemoteError(
        "target_port_required",
        "Missing port",
        submission_state=SubmissionState.NOT_SENT,
        input_repair={"field": "target", "problem": "missing_port", "suggestion": _TARGET_HINT},
    )


def resolve_target(
    raw_target: str | None,
    *,
    allow_default_port: bool = False,
    machines_path: Path | None = None,
    ssh_config_path: Path | None = None,
) -> TargetSpec:
    """Resolve single `target` syntax into an immutable TargetSpec."""
    doc = load_machines_doc(machines_path=machines_path)
    machines: dict[str, Any] = doc.get("machines", {})

    # CLI and MCP share this path. Apply a task's container before the
    # machine-wide default, without redirecting explicit or saved endpoints.
    requested = raw_target.strip() if raw_target is not None else ""
    if requested in {"", "default", "auto", "local"}:
        try:
            requested = resolve_task_target(requested or None) or ""
        except InputPayloadError as exc:
            raise RemoteError(
                exc.error_code, str(exc),
                input_repair={"field": "target", "problem": exc.error_code, "suggestion": exc.remediation},
            ) from exc

    if requested in ("", "default"):
        default_alias = doc.get("default_alias")
        if not isinstance(default_alias, str) or not default_alias.strip():
            raise RemoteError(
                "no_default_target",
                "No target or default_alias",
                submission_state=SubmissionState.NOT_SENT,
                input_repair={
                    "field": "target",
                    "problem": "missing_target",
                    "suggestion": _TARGET_HINT,
                },
            )
        raw_str = default_alias.strip()
    else:
        raw_str = requested

    endpoint_part, cwd_override = _split_target_cwd(raw_str)
    if not endpoint_part:
        raise RemoteError(
            "invalid_target",
            f"Empty endpoint in target {raw_target!r}",
            submission_state=SubmissionState.NOT_SENT,
        )

    is_explicit_syntax = (
        "@" in endpoint_part
        or ":" in endpoint_part
        or "/" in endpoint_part
        or is_ip_literal(endpoint_part)
    )

    if not is_explicit_syntax:
        # Priority for bare alias: static TargetResolver -> machines.json -> ~/.ssh/config
        with _LOCK:
            resolvers = tuple(_RESOLVERS)
        for resolver in resolvers:
            found = resolver.resolve(raw_str)
            if found is not None:
                if cwd_override is not None and found.cwd != cwd_override:
                    validated = validate_remote_path(cwd_override, root=found.root)
                    return replace(found, cwd=validated)
                return found

        hit = _lookup_machine_alias(endpoint_part, machines)
        if hit is not None:
            alias, entry, force_mode = hit
            return target_from_machine_entry(
                alias,
                entry,
                force_mode=force_mode,
                cwd_override=cwd_override,
                container_override=None,
            )

        configured = _target_from_ssh_config(
            endpoint_part, ssh_config_path=ssh_config_path, cwd=cwd_override,
        )
        if configured is not None:
            return configured

        if not allow_default_port:
            raise _missing_target_port()
        user = getpass.getuser()
        _validate_host_and_user(endpoint_part, user, 22)
        return TargetSpec(
            host=endpoint_part,
            port=22,
            user=user,
            cwd=cwd_override,
            source="explicit",
        )

    # Explicit syntax: [user@]host[:port][/container]
    user, host, port, container = _parse_explicit_endpoint(endpoint_part)

    # Allow alias/container shortcut when user and port are omitted and host matches machines/ssh_config
    if user is None and port is None:
        hit = _lookup_machine_alias(host, machines)
        if hit is not None:
            alias, entry, force_mode = hit
            return target_from_machine_entry(
                alias,
                entry,
                force_mode=force_mode,
                cwd_override=cwd_override,
                container_override=container,
            )
    configured = _target_from_ssh_config(
        host, ssh_config_path=ssh_config_path, cwd=cwd_override, user=user, port=port, container=container,
    )
    if configured is not None:
        return configured
    if port is None:
        if not allow_default_port:
            raise _missing_target_port()
        port = 22

    return _explicit_target_spec(user, host, port, container, cwd_override)


def apply_target_scope(
    raw_target: str | None,
    *,
    host_only: bool = False,
    container: str | None = None,
    machines_path: Path | None = None,
) -> str | None:
    """Apply explicit bare-host (`host_only`) or container override to a remote target string."""
    if host_only and container is not None:
        raise RemoteError(
            "conflicting_target_scope",
            "Cannot combine --host-only with --container",
            submission_state=SubmissionState.NOT_SENT,
            input_repair={
                "field": "target",
                "problem": "Conflicting target scope flags",
                "suggestion": "Pass either --host-only or --container <name>, not both",
            },
        )
    cleaned_container = container.strip() if container is not None else None
    if container is not None and not cleaned_container:
        raise RemoteError(
            "invalid_container_override",
            "--container must be a non-empty container name or ID",
            submission_state=SubmissionState.NOT_SENT,
        )
    if not host_only and cleaned_container is None:
        return raw_target
    if cleaned_container is not None and (
        "/" in cleaned_container or ":" in cleaned_container or "\x00" in cleaned_container
    ):
        raise RemoteError(
            "invalid_container_override",
            f"Invalid container name {container!r}",
            submission_state=SubmissionState.NOT_SENT,
        )

    doc = load_machines_doc(machines_path=machines_path)
    machines: dict[str, Any] = doc.get("machines", {})
    requested = raw_target.strip() if raw_target is not None else ""
    if requested in {"", "default", "auto", "local"}:
        try:
            requested = resolve_task_target(requested or None) or ""
        except InputPayloadError as exc:
            raise RemoteError(
                exc.error_code, str(exc),
                input_repair={"field": "target", "problem": exc.error_code, "suggestion": exc.remediation},
            ) from exc
    if requested in ("", "default"):
        default_alias = doc.get("default_alias")
        if not isinstance(default_alias, str) or not default_alias.strip():
            raise RemoteError(
                "no_default_target",
                "No target or default_alias",
                submission_state=SubmissionState.NOT_SENT,
                input_repair={
                    "field": "target",
                    "problem": "missing_target",
                    "suggestion": _TARGET_HINT,
                },
            )
        raw_str = default_alias.strip()
    else:
        raw_str = requested

    endpoint_part, cwd_override = _split_target_cwd(raw_str)
    if not endpoint_part:
        raise RemoteError(
            "invalid_target",
            f"Empty endpoint in target {raw_target!r}",
            submission_state=SubmissionState.NOT_SENT,
        )
    cwd_suffix = f":{cwd_override}" if cwd_override is not None else ""
    is_explicit_syntax = (
        "@" in endpoint_part
        or ":" in endpoint_part
        or "/" in endpoint_part
        or is_ip_literal(endpoint_part)
    )
    if not is_explicit_syntax:
        hit = _lookup_machine_alias(endpoint_part, machines)
        if hit is not None:
            alias, _entry, _force_mode = hit
            return f"{alias}-host{cwd_suffix}" if host_only else f"{alias}/{cleaned_container}{cwd_suffix}"
        return f"{endpoint_part}{cwd_suffix}" if host_only else f"{endpoint_part}/{cleaned_container}{cwd_suffix}"

    user, host, port, _existing_container = _parse_explicit_endpoint(endpoint_part)
    if user is None and port is None:
        hit = _lookup_machine_alias(host, machines)
        if hit is not None:
            alias, _entry, _force_mode = hit
            return f"{alias}-host{cwd_suffix}" if host_only else f"{alias}/{cleaned_container}{cwd_suffix}"
    host_literal = f"[{host}]" if ":" in host and not host.startswith("[") else host
    base = f"{user}@{host_literal}" if user else host_literal
    if port is not None:
        base = f"{base}:{port}"
    return f"{base}{cwd_suffix}" if host_only else f"{base}/{cleaned_container}{cwd_suffix}"


def validate_remote_path(
    path: str,
    *,
    root: str | None = None,
    cwd: str | None = None,
) -> str:
    """Normalize remote POSIX or absolute drive-letter paths within an optional root."""
    if not path or "\x00" in path:
        raise PathPolicyError(
            "invalid_remote_path",
            f"Remote path must be non-empty and NUL-free: {path!r}",
            submission_state=SubmissionState.NOT_SENT,
        )
    windows_path = re.match(_WINDOWS_DRIVE_ROOT, path) is not None
    if windows_path:
        norm = ntpath.normpath(path)
    elif path.startswith("/"):
        norm = posixpath.normpath(path)
    else:
        base = cwd or root
        if not base or not base.startswith("/"):
            raise PathPolicyError(
                "relative_path_rejected",
                f"Relative remote path {path!r} rejected without absolute cwd or root",
                submission_state=SubmissionState.NOT_SENT,
                input_repair={
                    "field": "path",
                    "problem": "Relative path cannot be resolved safely",
                    "suggestion": "Provide an absolute remote POSIX path starting with '/'",
                },
            )
        norm = posixpath.normpath(posixpath.join(base, path))

    if root is not None:
        if windows_path and re.match(_WINDOWS_DRIVE_ROOT, root):
            root_norm = ntpath.normpath(root)
            within_root = PureWindowsPath(norm).is_relative_to(PureWindowsPath(root_norm))
        elif root.startswith("/"):
            root_norm = posixpath.normpath(root)
            within_root = not windows_path and (
                root_norm == "/" or norm == root_norm or norm.startswith(root_norm + "/")
            )
        else:
            raise PathPolicyError(
                "invalid_root",
                f"Endpoint root must be absolute: {root!r}",
                submission_state=SubmissionState.NOT_SENT,
            )
        if not within_root:
            raise PathPolicyError(
                "path_outside_root",
                f"Remote path {norm!r} escapes configured endpoint root {root_norm!r}",
                submission_state=SubmissionState.NOT_SENT,
                details={"path": norm, "root": root_norm},
            )
    return norm


def build_runtime_env_prefix(runtime_env_file: str | None) -> str:
    """Build same-shell POSIX snippet sourcing runtime_env_file without breaking errexit/functions."""
    if not runtime_env_file:
        return ""
    env_path = validate_remote_path(runtime_env_file)
    return f"set +eu; . {shlex.quote(env_path)}"


def endpoint_key_for_target(spec: TargetSpec) -> str:
    """Build alias-safe `<alias_or_hashed_host>:<port>:<user>:<container_id_or_host>` key (never raw IPv4)."""
    scope = spec.container_id or spec.container_name or "host"
    if spec.alias:
        label = spec.alias
    elif is_ip_literal(spec.host):
        digest = hashlib.sha256(spec.host.encode("utf-8")).hexdigest()[:12]
        label = f"host-{digest}"
    else:
        label = spec.host
    return f"{label}:{spec.port}:{spec.user}:{scope}"


def _job_route_binding(target: TargetSpec) -> TargetSpec:
    return replace(
        target, cwd=None, root=None, runtime_env_file=None, machine_type=None, default_python=None,
        effective_host=None, config_proxy_jump=None, proxy_command=None, ssh_config_file=None,
    )


def resolve_job_endpoint(
    job: RemoteJobState, endpoint: TargetSpec | None, *, requested: TargetSpec | None = None,
) -> TargetSpec:
    """Reconcile a job through its persisted endpoint and its current alias binding."""
    if endpoint is None:
        if requested is not None:
            return requested
        raise RemoteError(
            "job_endpoint_missing",
            f"Job {job.job_id!r} lacks a saved endpoint; specify --target to reconnect",
            details={"job_id": job.job_id, "target_key": job.target_key},
        )
    if requested is not None:
        if _job_route_binding(requested) != _job_route_binding(endpoint):
            raise RemoteError(
                "job_endpoint_changed", f"Requested target differs from the saved endpoint for job {job.job_id!r}",
                details={"job_id": job.job_id, "target_key": job.target_key},
            )
        return endpoint
    if endpoint.alias is None or endpoint.source == "explicit":
        return endpoint

    current = resolve_target(endpoint.alias)
    if endpoint.source == "machines_json" and current.source == endpoint.source:
        entry = load_machines_doc()["machines"].get(endpoint.alias)
        if not isinstance(entry, dict):
            raise RemoteError("job_endpoint_changed", f"Machine {endpoint.alias!r} is no longer registered")
        if endpoint.container_mode is ContainerMode.NONE:
            current = target_from_machine_entry(endpoint.alias, entry, force_mode="host")
        elif _job_route_binding(current) != _job_route_binding(endpoint):
            for name in entry.get("containers", {}):
                candidate = target_from_machine_entry(endpoint.alias, entry, force_mode=f"container:{name}")
                if _job_route_binding(candidate) == _job_route_binding(endpoint):
                    return endpoint
            if (
                endpoint.container_mode is ContainerMode.DOCKER_EXEC
                and endpoint.container_id is None and endpoint.container_name != current.container_name
            ):
                # Explicit /container overrides still use the saved container and registered host transport.
                current = target_from_machine_entry(endpoint.alias, entry, container_override=endpoint.container_name)
    elif (
        endpoint.source == "ssh_config" and current.source == endpoint.source
        and endpoint.container_mode is ContainerMode.DOCKER_EXEC
    ):
        current = replace(
            current, container_mode=ContainerMode.DOCKER_EXEC, container_name=endpoint.container_name,
        )
    if _job_route_binding(current) != _job_route_binding(endpoint):
        raise RemoteError(
            "job_endpoint_changed", f"Registered endpoint for job {job.job_id!r} has changed",
            details={"job_id": job.job_id, "target_key": job.target_key},
        )
    return endpoint


def resolve_state_dir() -> Path:
    """Resolve local lean state directory (never under <cwd>/state)."""
    explicit = os.environ.get("REMOTE_DEV_STATE_DIR")
    if explicit:
        return Path(explicit).expanduser()
    if os.environ.get("MINDIE_DATA_HOME"):
        return resolve_data_home() / "remote-dev"
    return resolve_config_home() / "state" / "remote-dev"


def _make_state_corrupt_error(
    path: Path,
    original_error: str,
    *,
    native_escape_hint: str | None = None,
) -> StateCorruptError:
    err = StateCorruptError(path, original_error)
    if native_escape_hint:
        err.native_escape_hint = native_escape_hint
    return err


def _read_json_dict(
    path: Path,
    *,
    native_escape_hint: str | None = None,
) -> dict[str, Any] | None:
    try:
        raw_text = path.read_text(encoding="utf-8-sig")
        data = json.loads(raw_text)
        if not isinstance(data, dict):
            raise ValueError(f"expected JSON object, got {type(data).__name__}")
    except FileNotFoundError as exc:
        if not path.is_symlink():
            return None
        raise _make_state_corrupt_error(
            path, str(exc), native_escape_hint=native_escape_hint,
        ) from exc
    except TimeoutError:
        raise
    except (OSError, ValueError) as exc:
        raise _make_state_corrupt_error(
            path, f"{type(exc).__name__}: {exc}", native_escape_hint=native_escape_hint,
        ) from exc
    return data


def _state_field(
    row: Mapping[str, Any],
    name: str,
    expected_type: type,
    *,
    optional: bool = False,
) -> Any:
    value = row.get(name) if optional else row[name]
    if optional and value is None:
        return None
    if expected_type is float:
        valid = type(value) in (int, float) and math.isfinite(value)
    else:
        valid = type(value) is expected_type
    if not valid:
        raise ValueError(f"{name} must be {expected_type.__name__}")
    if expected_type is str and not value.strip():
        raise ValueError(f"{name} must be non-empty")
    return value


def _ledger_key(endpoint_key: str, path: str) -> str:
    return f"{endpoint_key}\x1f{posixpath.normpath(path)}"


def load_read_ledger(*, state_dir: Path | None = None) -> dict[str, ReadLedgerEntry]:
    """Load local read_ledger.json entries; raises StateCorruptError on corrupt JSON."""
    base = state_dir if state_dir is not None else resolve_state_dir()
    ledger_path = base / "read_ledger.json"
    raw = _read_json_dict(ledger_path)
    if raw is None:
        return {}
    entries_raw = raw.get("entries")
    if not isinstance(entries_raw, dict):
        raise StateCorruptError(ledger_path, "Expected required 'entries' object")
    result: dict[str, ReadLedgerEntry] = {}
    for key, val in entries_raw.items():
        try:
            if not isinstance(val, dict):
                raise ValueError("expected an object")
            endpoint = _state_field(val, "endpoint_key", str)
            path = _state_field(val, "path", str)
            if path != validate_remote_path(path) or key != _ledger_key(endpoint, path):
                raise ValueError("key does not match endpoint_key and normalized path")
            size = _state_field(val, "size", int)
            ino = _state_field(val, "ino", int)
            if size < 0 or ino < 0:
                raise ValueError("size and ino must be non-negative")
            if "sha256" not in val:
                raise KeyError("sha256")
            sha = _state_field(val, "sha256", str, optional=True)
            if sha is not None and not re.fullmatch(r"[0-9a-f]{64}", sha):
                raise ValueError("sha256 must be 64 lowercase hex characters")
            result[key] = ReadLedgerEntry(
                endpoint_key=endpoint,
                path=path,
                size=size,
                ino=ino,
                mtime_ns=_state_field(val, "mtime_ns", int),
                sha256=sha,
                recorded_at=_state_field(val, "recorded_at", float),
            )
        except (KeyError, ValueError, OverflowError, RemoteError) as exc:
            raise StateCorruptError(ledger_path, f"Invalid read entry {key!r}: {exc}") from exc
    return result


def get_read_entry(
    endpoint_key: str,
    path: str,
    *,
    state_dir: Path | None = None,
) -> ReadLedgerEntry | None:
    """Lookup a single ReadLedgerEntry for (endpoint_key, path)."""
    return load_read_ledger(state_dir=state_dir).get(_ledger_key(endpoint_key, path))


def record_read_entry(
    entry: ReadLedgerEntry,
    *,
    state_dir: Path | None = None,
    timeout_s: float = 5.0,
) -> None:
    """Atomically upsert a ReadLedgerEntry into read_ledger.json."""
    base = state_dir if state_dir is not None else resolve_state_dir()
    base.mkdir(parents=True, exist_ok=True)
    lock_path = base / "read_ledger.json.lock"
    deadline = Deadline.from_timeout(timeout_s)
    with FileLock(lock_path, shared=False, deadline=deadline):
        entries = load_read_ledger(state_dir=base)
        entries[_ledger_key(entry.endpoint_key, entry.path)] = entry
        payload = {"version": 1, "entries": {k: asdict(v) for k, v in entries.items()}}
        atomic_write_text(
            base / "read_ledger.json",
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
            mode=0o600,
        )


def _job_from_dict(job_id: str, val: Any) -> RemoteJobState:
    if not isinstance(val, dict):
        raise ValueError("expected an object")
    if _state_field(val, "job_id", str) != job_id:
        raise ValueError("job_id does not match the index key")
    try:
        lifecycle = JobLifecycleState(_state_field(val, "state", str))
    except ValueError as exc:
        raise ValueError(f"invalid state: {exc}") from exc
    for name in ("promoted_to_disk", "tty", "has_stdin_fifo"):
        if name in val:
            _state_field(val, name, bool)
    for name in (
        "stdout_logical_bytes", "stderr_logical_bytes",
        "stdout_truncated_head_bytes", "stderr_truncated_head_bytes",
    ):
        if name in val and _state_field(val, name, int) < 0:
            raise ValueError(f"{name} must be non-negative")
    optional_types = {
        "exit_code": int, "pid": int, "start_ticks": int, "boot_id": str,
        "job_token": str, "started_at": float, "finished_at": float,
        "stale_warning": str, "exit_hooks_receipt": dict, "drained_clean": bool,
        "lease_error": str, "lease_heartbeat_error": str,
    }
    for name, expected_type in optional_types.items():
        _state_field(val, name, expected_type, optional=True)
    _state_field(val, "target_key", str)
    state_fields = {f.name for f in fields(RemoteJobState)}
    return RemoteJobState(
        **{name: val[name] for name in state_fields & val.keys() if name != "state"},
        state=lifecycle,
    )


def _job_endpoint_from_dict(val: Any, target_key: str) -> TargetSpec:
    if not isinstance(val, dict):
        raise ValueError("endpoint must be an object")
    for name, expected_type in (
        ("host", str), ("port", int), ("user", str), ("source", str), ("container_mode", str),
    ):
        _state_field(val, name, expected_type)
    for f in fields(TargetSpec):
        if f.name not in {"host", "port", "user", "source", "container_mode"}:
            _state_field(val, f.name, str, optional=True)
    endpoint = TargetSpec(**{**val, "container_mode": ContainerMode(val["container_mode"])})
    _validate_host_and_user(endpoint.host, endpoint.user, endpoint.port)
    if endpoint.source not in ("explicit", "ssh_config", "machines_json", "resolver"):
        raise ValueError("invalid endpoint source")
    if endpoint.source in ("ssh_config", "machines_json") and endpoint.alias is None:
        raise ValueError("endpoint alias is required for its source")
    if endpoint.container_id is not None and not is_valid_container_id_64(endpoint.container_id):
        raise ValueError("invalid endpoint container_id")
    if endpoint.container_mode is ContainerMode.NONE and (endpoint.container_name or endpoint.container_id):
        raise ValueError("host endpoint carries a container binding")
    if endpoint.container_mode is ContainerMode.DOCKER_EXEC and not (endpoint.container_name or endpoint.container_id):
        raise ValueError("Docker endpoint has no container binding")
    if endpoint_key_for_target(endpoint) != target_key:
        raise ValueError("endpoint does not match target_key")
    return endpoint


def load_job_records(
    *, state_dir: Path | None = None,
) -> dict[str, tuple[RemoteJobState, TargetSpec | None]]:
    base = state_dir if state_dir is not None else resolve_state_dir()
    jobs_path = base / "jobs_index.json"
    escape_hint = (
        f"Inspect or back up {jobs_path} locally (`cp {shlex.quote(str(jobs_path))} "
        f"{shlex.quote(str(jobs_path))}.bak`), or check remote job status directly via "
        "`ssh <target> 'ls -la ~/.cache/remote-dev/jobs'`."
    )
    raw = _read_json_dict(jobs_path, native_escape_hint=escape_hint)
    if raw is None:
        return {}
    jobs_raw = raw.get("jobs")
    if not isinstance(jobs_raw, dict):
        raise _make_state_corrupt_error(
            jobs_path, "Expected required 'jobs' object", native_escape_hint=escape_hint,
        )
    result = {}
    for job_id, val in jobs_raw.items():
        try:
            job = _job_from_dict(job_id, val)
            endpoint = _job_endpoint_from_dict(val["endpoint"], job.target_key) if "endpoint" in val else None
            result[job_id] = (job, endpoint)
        except (KeyError, TypeError, ValueError, OverflowError, RemoteError) as exc:
            raise _make_state_corrupt_error(
                jobs_path, f"Invalid job {job_id!r}: {exc}", native_escape_hint=escape_hint,
            ) from exc
    return result


def _serialize_job_record(job: RemoteJobState, endpoint: TargetSpec | None) -> dict[str, Any]:
    record = {**asdict(job), "state": job.state.value}
    if endpoint is not None:
        record["endpoint"] = asdict(endpoint)
    return record


def load_jobs_index(*, state_dir: Path | None = None) -> dict[str, RemoteJobState]:
    """Load local jobs or raise StateCorruptError for invalid state."""
    return {jid: job for jid, (job, _) in load_job_records(state_dir=state_dir).items()}


def get_job_state(job_id: str, *, state_dir: Path | None = None) -> RemoteJobState | None:
    """Lookup a single RemoteJobState in local jobs_index.json."""
    return load_jobs_index(state_dir=state_dir).get(job_id)


def list_job_states(
    *,
    active_only: bool = False,
    state_dir: Path | None = None,
) -> tuple[RemoteJobState, ...]:
    """Return tracked job handles from jobs_index.json."""
    jobs = list(load_jobs_index(state_dir=state_dir).values())
    if active_only:
        jobs = [j for j in jobs if j.state in _ACTIVE_JOB_STATES]
    jobs.sort(key=lambda j: j.started_at or 0.0, reverse=True)
    return tuple(jobs)


def upsert_job_state(
    state: RemoteJobState,
    *,
    target: TargetSpec | None = None,
    state_dir: Path | None = None,
    timeout_s: float = 5.0,
) -> None:
    """Atomically upsert a RemoteJobState handle into jobs_index.json."""
    base = state_dir if state_dir is not None else resolve_state_dir()
    base.mkdir(parents=True, exist_ok=True)
    lock_path = base / "jobs_index.json.lock"
    deadline = Deadline.from_timeout(timeout_s)
    with FileLock(lock_path, shared=False, deadline=deadline):
        jobs = load_job_records(state_dir=base)
        prior = jobs.get(state.job_id)
        if target is None and prior is not None:
            target = prior[1]
        if target is not None:
            _job_endpoint_from_dict(
                {**asdict(target), "container_mode": target.container_mode.value}, state.target_key,
            )
        if (
            prior is not None and prior[1] is not None and target is not None
            and _job_route_binding(prior[1]) != _job_route_binding(target)
        ):
            raise RemoteError(
                "job_endpoint_changed", f"Job {state.job_id!r} already has a different endpoint",
            )
        jobs[state.job_id] = (state, target)
        serialized = {k: _serialize_job_record(*record) for k, record in jobs.items()}
        atomic_write_text(
            base / "jobs_index.json",
            json.dumps({"version": 1, "jobs": serialized}, ensure_ascii=False, separators=(",", ":"))
            + "\n",
            mode=0o600,
        )
    try:
        lazy_prune_state(state_dir=base)
    except TimeoutError:
        raise
    except (OSError, StateCorruptError) as exc:
        record_degraded("job_state_prune_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")


def write_receipt(
    receipt_id: str,
    data: dict[str, Any],
    *,
    state_dir: Path | None = None,
) -> Path:
    """Atomically write a compact patch/artifact receipt JSON under receipts/."""
    safe_id = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in receipt_id)
    base = state_dir if state_dir is not None else resolve_state_dir()
    receipt_path = base / "receipts" / f"{safe_id}.json"
    atomic_write_text(
        receipt_path,
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        mode=0o600,
    )
    try:
        lazy_prune_state(state_dir=base)
    except TimeoutError:
        raise
    except (OSError, StateCorruptError) as exc:
        record_degraded("receipt_prune_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
    return receipt_path


def lazy_prune_state(
    *,
    state_dir: Path | None = None,
    force: bool = False,
    cooldown_s: float = 300.0,
    budget_s: float = 2.0,
    now_epoch: float | None = None,
) -> dict[str, int]:
    """Bounded singleflight state prune (300s cooldown, 2s budget); never prunes active/unknown jobs."""
    base = state_dir if state_dir is not None else resolve_state_dir()
    if not base.exists():
        return {"ledger_pruned": 0, "jobs_pruned": 0, "receipts_pruned": 0}

    now = time.time() if now_epoch is None else now_epoch
    mono_deadline = time.monotonic() + max(0.05, budget_s)
    lock = try_singleflight_lock(base / ".prune.lock")
    if lock is None:
        return {"ledger_pruned": 0, "jobs_pruned": 0, "receipts_pruned": 0}

    counts = {"ledger_pruned": 0, "jobs_pruned": 0, "receipts_pruned": 0}
    try:
        hk_path = base / ".housekeeping.json"
        try:
            hk = _read_json_dict(hk_path)
        except StateCorruptError:
            hk = None
        last_ts = float(hk.get("last_prune_at", 0.0)) if hk else 0.0
        if not force and (now - last_ts) < cooldown_s:
            return counts

        # 1. Prune read_ledger.json (> 7 days) + enforce MAX_READ_LEDGER_ENTRIES LRU cap
        if time.monotonic() < mono_deadline and (base / "read_ledger.json").exists():
            with FileLock(base / "read_ledger.json.lock", deadline=Deadline.from_timeout(1.0)):
                entries = load_read_ledger(state_dir=base)
                kept_items = [
                    (k, v)
                    for k, v in entries.items()
                    if (now - v.recorded_at) <= _READ_LEDGER_RETENTION_S
                ]
                if len(kept_items) > MAX_READ_LEDGER_ENTRIES:
                    kept_items.sort(key=lambda item: item[1].recorded_at, reverse=True)
                    kept_items = kept_items[:MAX_READ_LEDGER_ENTRIES]
                kept_ledger = dict(kept_items)
                counts["ledger_pruned"] = len(entries) - len(kept_ledger)
                if counts["ledger_pruned"] > 0:
                    payload = {"version": 1, "entries": {k: asdict(v) for k, v in kept_ledger.items()}}
                    atomic_write_text(
                        base / "read_ledger.json",
                        json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
                        mode=0o600,
                    )

        # 2. Prune terminal jobs (> 14 days or > 128 terminal); NEVER touch active/unknown
        if time.monotonic() < mono_deadline and (base / "jobs_index.json").exists():
            with FileLock(base / "jobs_index.json.lock", deadline=Deadline.from_timeout(1.0)):
                jobs = load_job_records(state_dir=base)
                active: dict[str, RemoteJobState] = {}
                terminal: list[RemoteJobState] = []
                for jid, (jstate, _) in jobs.items():
                    if jstate.state in _ACTIVE_JOB_STATES or jstate.state not in _TERMINAL_JOB_STATES:
                        active[jid] = jstate
                    else:
                        terminal.append(jstate)
                terminal.sort(key=lambda j: j.finished_at or j.started_at or 0.0, reverse=True)
                kept_terminal = [
                    j
                    for j in terminal
                    if (now - (j.finished_at or j.started_at or now)) <= _JOB_TERMINAL_RETENTION_S
                ][:_JOB_TERMINAL_MAX_COUNT]
                kept_jobs = dict(active)
                for j in kept_terminal:
                    kept_jobs[j.job_id] = j
                counts["jobs_pruned"] = len(jobs) - len(kept_jobs)
                if counts["jobs_pruned"] > 0:
                    serialized = {
                        k: _serialize_job_record(v, jobs[k][1])
                        for k, v in kept_jobs.items()
                    }
                    atomic_write_text(
                        base / "jobs_index.json",
                        json.dumps(
                            {"version": 1, "jobs": serialized},
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        + "\n",
                        mode=0o600,
                    )

        # 3. Prune receipts (> 7 days)
        receipts_dir = base / "receipts"
        if time.monotonic() < mono_deadline and receipts_dir.is_dir():
            for item in sorted(receipts_dir.iterdir()):
                if time.monotonic() >= mono_deadline:
                    break
                if not item.is_file():
                    continue
                try:
                    st = item.stat()
                    if (now - st.st_mtime) > _RECEIPT_RETENTION_S:
                        item.unlink(missing_ok=True)
                        counts["receipts_pruned"] += 1
                except TimeoutError:
                    raise
                except OSError as exc:
                    record_degraded("remote_receipt_prune_failed", f"{item.name}: errno={exc.errno}")

        atomic_write_text(
            hk_path,
            json.dumps({"last_prune_at": now, "outcome": OutcomeState.SUCCEEDED.value}) + "\n",
            mode=0o600,
        )
        return counts
    finally:
        lock.close()


_NO_MUX_OPTS = (
    "-o",
    "ControlMaster=no",
    "-o",
    "ControlPath=none",
    "-o",
    "ControlPersist=no",
)
_SSH_KEEPALIVE_OPTS = (
    "-o",
    "ServerAliveInterval=30",
    "-o",
    "ServerAliveCountMax=10",
)
_BATCH_SSH_OPTS = (
    "-o",
    "BatchMode=yes",
    "-o",
    "StrictHostKeyChecking=accept-new",
    "-o",
    "LogLevel=ERROR",
)
TRIPLET_NO_MUX_OPTS = (*_NO_MUX_OPTS, *_SSH_KEEPALIVE_OPTS, *_BATCH_SSH_OPTS)
_SSH_DISCOVERY_LOCK = threading.Lock()
_SSH_DISCOVERY_CACHE: dict[tuple[str, str, str, tuple[Path, ...]], str] = {}

# ---------------------------------------------------------------------------
# Cross-platform SSH binary discovery cache & safe argv construction
# ---------------------------------------------------------------------------
def clear_ssh_discovery_cache() -> None:
    """Clear in-process SSH binary discovery cache."""
    with _SSH_DISCOVERY_LOCK:
        _SSH_DISCOVERY_CACHE.clear()


def _mountinfo_fingerprint(mountinfo_path: Path) -> str:
    try:
        raw = mountinfo_path.read_bytes()
    except TimeoutError:
        raise
    except OSError as exc:
        record_degraded("mountinfo_read_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
        return ""
    return hashlib.sha256(raw).hexdigest()


def _is_full_pe_binary(path: Path) -> bool:
    """Verify DOS MZ header + e_lfanew -> PE\\0\\0 signature (for strict WSL2 filtering)."""
    try:
        with path.open("rb") as fh:
            hdr = fh.read(64)
            if len(hdr) < 64 or not is_pe_binary_header(hdr):
                return False
            (e_lfanew,) = struct.unpack_from("<I", hdr, 0x3C)
            if e_lfanew < 64 or e_lfanew > 16 * 1024 * 1024:
                return False
            fh.seek(e_lfanew)
            return fh.read(4) == b"PE\x00\x00"
    except TimeoutError:
        raise
    except OSError:
        return is_pe_binary(path)


def _win_git_ssh_dirs() -> tuple[Path, ...]:
    dirs: list[Path] = []
    git_bin = resolve_git()
    if git_bin is not None:
        cleaned = Path(strip_extended_path_prefix(git_bin))
        for ancestor in (cleaned.parent.parent, cleaned.parent):
            cand = ancestor / "usr" / "bin"
            if cand.is_dir() and cand not in dirs:
                dirs.append(cand)
    for env_key, rel in (
        ("ProgramFiles", Path("Git") / "usr" / "bin"),
        ("ProgramFiles(x86)", Path("Git") / "usr" / "bin"),
        ("LOCALAPPDATA", Path("Programs") / "Git" / "usr" / "bin"),
    ):
        base = os.environ.get(env_key)
        if base:
            cand = Path(base) / rel
            if cand.is_dir() and cand not in dirs:
                dirs.append(cand)
    return tuple(dirs)


def discover_ssh_binary(
    *,
    env_path: str | None = None,
    mountinfo_path: Path = Path("/proc/self/mountinfo"),
    extra_dirs: Sequence[Path] = (),
    platform_override: PlatformKind | None = None,
) -> str:
    """Discover native ssh executable with (PATH, mountinfo_sha256, platform) cache."""
    plat = current_platform() if platform_override is None else platform_override
    path_str = os.environ.get("PATH", "") if env_path is None else env_path
    mount_fp = _mountinfo_fingerprint(mountinfo_path) if plat in (PlatformKind.LINUX, PlatformKind.WSL2) else ""
    dirs = tuple(extra_dirs)
    cache_key = (path_str, mount_fp, plat.value, dirs)

    with _SSH_DISCOVERY_LOCK:
        cached = _SSH_DISCOVERY_CACHE.get(cache_key)
        if cached is not None:
            return cached

    found_str: str | None = None
    search_dirs = (*dirs, *(Path(item) for item in path_str.split(os.pathsep) if item))
    if plat is PlatformKind.WIN32:
        extra = (*dirs, *_win_git_ssh_dirs())
        cand = which_native("ssh.exe", extra_dirs=extra) or which_native("ssh", extra_dirs=extra)
        if cand is not None:
            found_str = strip_extended_path_prefix(cand)
    elif plat is PlatformKind.WSL2:
        for directory in search_dirs:
            candidate = directory / "ssh"
            try:
                if not candidate.is_file() or not os.access(candidate, os.X_OK):
                    continue
            except TimeoutError:
                raise
            except OSError as exc:
                record_degraded("ssh_candidate_probe_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
                continue
            if is_wsl_drvfs(candidate):
                continue
            if _is_full_pe_binary(candidate):
                continue
            found_str = str(candidate)
            break
    else:
        if env_path is None:
            cand = which_native("ssh", extra_dirs=dirs) if dirs else which_native("ssh")
            if cand is not None:
                found_str = str(cand)
        else:
            for directory in search_dirs:
                candidate = directory / "ssh"
                try:
                    if candidate.is_file() and os.access(candidate, os.X_OK):
                        found_str = str(candidate)
                        break
                except TimeoutError:
                    raise
                except OSError as exc:
                    record_degraded("ssh_candidate_probe_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
                    continue

    if found_str is None:
        raise RemoteError(
            "ssh_not_found",
            "Native OpenSSH client ('ssh') not found on PATH",
            submission_state=SubmissionState.NOT_SENT,
        )
    with _SSH_DISCOVERY_LOCK:
        _SSH_DISCOVERY_CACHE[cache_key] = found_str
    return found_str


_PRECONNECT_REFUSED_NEEDLES: tuple[str, ...] = (
    "connection refused",
    "no route to host",
    "could not resolve hostname",
    "name or service not known",
    "network is unreachable",
    "host key verification failed",
)


def _validate_ssh_arg_token(value: str, field_name: str, *, allow_spaces: bool = False) -> str:
    """Reject leading '-', whitespace, and control chars in SSH host/user/identity arguments (REQ-005)."""
    if not value:
        raise RemoteError(
            "invalid_ssh_argument",
            f"SSH {field_name} must not be empty",
            submission_state=SubmissionState.NOT_SENT,
        )
    if value.startswith("-") or value.lstrip().startswith("-"):
        raise RemoteError(
            "invalid_ssh_argument",
            f"Refusing SSH {field_name} starting with '-': {value!r}",
            submission_state=SubmissionState.NOT_SENT,
        )
    for ch in value:
        code = ord(ch)
        if code < 0x20 or code == 0x7F:
            raise RemoteError(
                "invalid_ssh_argument",
                f"Refusing control character in SSH {field_name}: {value!r}",
                submission_state=SubmissionState.NOT_SENT,
            )
        if not allow_spaces and ch.isspace():
            raise RemoteError(
                "invalid_ssh_argument",
                f"Refusing whitespace in SSH {field_name}: {value!r}",
                submission_state=SubmissionState.NOT_SENT,
            )
    return value


def _resolve_short_mux_dir() -> Path:
    """Return a verified `0o700` short POSIX mux directory so `ControlPath` stays <= 52 bytes."""
    uid_fn = getattr(os, "getuid", None)
    uid = uid_fn() if callable(uid_fn) else 0
    tag = f"ma-{uid}"
    candidates: list[Path] = []
    if Path("/tmp").is_dir():
        candidates.append(Path("/tmp") / tag)
    candidates.append(Path(tempfile.gettempdir()) / tag)
    for cand in candidates:
        try:
            cand.mkdir(mode=0o700, parents=True, exist_ok=True)
            st = os.lstat(cand)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                continue
            if callable(uid_fn) and st.st_uid != uid:
                continue
            if (st.st_mode & 0o077) != 0:
                os.chmod(cand, 0o700)
            return cand
        except TimeoutError:
            raise
        except OSError as exc:
            record_degraded("ssh_mux_dir_probe_failed", f"{type(exc).__name__} (errno={getattr(exc, 'errno', None)})")
            continue
    fallback = Path(tempfile.gettempdir()) / tag
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def _has_connect_timeout_opt(extra_ssh_opts: tuple[str, ...]) -> bool:
    return any("connecttimeout=" in opt.lower() for opt in extra_ssh_opts)


def effective_ssh_config_opts(extra_ssh_opts: Sequence[str] = ()) -> tuple[str, ...]:
    """Return ('-F', <config_path>) when $HOME/.ssh/config differs from passwd home or MINDIE_SSH_CONFIG is set.

    OpenSSH on POSIX reads getpwuid(getuid())->pw_dir/.ssh/config rather than $HOME/.ssh/config,
    which breaks ~/.ssh/config aliases and ProxyJump whenever $HOME is isolated (sandboxes/CI/containers).
    """
    if "-F" in extra_ssh_opts or any(opt.startswith("-F") and len(opt) > 2 for opt in extra_ssh_opts):
        return ()
    env_cfg = os.environ.get("MINDIE_SSH_CONFIG", "").strip()
    if env_cfg:
        cfg_path = Path(env_cfg).expanduser()
        if cfg_path.is_file():
            return ("-F", str(cfg_path))
    if os.name == "nt":
        return ()
    home_cfg = Path.home() / ".ssh" / "config"
    if not home_cfg.is_file():
        return ()
    if importlib.util.find_spec("pwd") is None:
        return ()
    import pwd

    try:
        pw_home = Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()
        cur_home = Path.home().resolve()
    except TimeoutError:
        raise
    except (KeyError, OSError) as exc:
        record_degraded("ssh_account_home_probe_failed", type(exc).__name__)
        return ("-F", str(home_cfg))
    if cur_home != pw_home:
        return ("-F", str(home_cfg))
    return ()


def ssh_destination(target: TargetSpec) -> str:
    """Keep the SSH config alias so OpenSSH applies its routing options."""
    return target.ssh_token


def build_ssh_argv(
    target: TargetSpec,
    remote_cmd: str,
    *,
    ssh_bin: str | None = None,
    identity_file: str | None = None,
    identity_sha256: str | None = None,
    use_mux: bool = False,
    disable_mux: bool = True,
    connect_timeout_s: float | int = 10,
    extra_ssh_opts: tuple[str, ...] = (),
    verbose: bool = False,
    auth_mode: Literal["batch", "password"] = "batch",
    keepalive: bool = True,
    omit_identity: bool = False,
    identities_only: bool | None = None,
    platform_override: PlatformKind | None = None,
) -> tuple[str, ...]:
    """Build OpenSSH argv for batch operations or password-only setup."""
    if auth_mode not in ("batch", "password"):
        raise ValueError(f"Unsupported SSH authentication mode: {auth_mode!r}")
    password_only = auth_mode == "password"
    if password_only:
        use_mux = False
    plat = current_platform() if platform_override is None else platform_override
    if use_mux and plat is PlatformKind.WIN32:
        raise RemoteError(
            "win_mux_forbidden",
            "SSH ControlMaster multiplexing is strictly forbidden on Windows 11",
            submission_state=SubmissionState.NOT_SENT,
        )

    if use_mux and target.source != "ssh_config" and target.effective_host is None:
        target = with_ssh_route(target, extra_ssh_opts=extra_ssh_opts, ssh_bin=ssh_bin)
    ssh_dest = ssh_destination(target)
    _validate_ssh_arg_token(target.host, "host", allow_spaces=False)
    _validate_ssh_arg_token(ssh_dest, "host", allow_spaces=False)
    _validate_ssh_arg_token(target.user, "user", allow_spaces=False)
    key_file = None if password_only or omit_identity else identity_file or target.identity_file
    if key_file:
        if key_file != key_file.strip():
            raise RemoteError(
                "invalid_ssh_argument",
                f"Refusing leading/trailing whitespace in SSH identity_file: {key_file!r}",
                submission_state=SubmissionState.NOT_SENT,
            )
        _validate_ssh_arg_token(key_file, "identity_file", allow_spaces=True)

    exe = ssh_bin if ssh_bin is not None else discover_ssh_binary(platform_override=plat)
    argv: list[str] = [exe]
    if verbose:
        argv.append("-v")
    cfg_opts = (
        ("-F", target.ssh_config_file)
        if target.ssh_config_file and not any(opt.startswith("-F") for opt in extra_ssh_opts)
        else effective_ssh_config_opts(extra_ssh_opts)
    )
    if cfg_opts:
        argv.extend(cfg_opts)

    ct = max(1, int(math.ceil(float(connect_timeout_s))))
    if password_only:
        argv.extend((
            *_NO_MUX_OPTS,
            "-o", "BatchMode=no", "-o", "PubkeyAuthentication=no",
            "-o", "PreferredAuthentications=keyboard-interactive,password", "-o", "NumberOfPasswordPrompts=1",
            "-o", "StrictHostKeyChecking=accept-new", "-o", "LogLevel=ERROR",
        ))
    elif disable_mux or not use_mux:
        argv.extend(TRIPLET_NO_MUX_OPTS if keepalive else (*_NO_MUX_OPTS, *_BATCH_SSH_OPTS))
    else:
        mux_dir = _resolve_short_mux_dir()
        id_tag = (identity_sha256 or "default")[:12]
        token = hashlib.blake2s(
            repr((ssh_dest, target.route_key, target.ssh_config_file, target.port, target.user, id_tag)).encode(),
            digest_size=8,
        ).hexdigest()
        control_path = f"{mux_dir}/{token}"
        argv.extend(
            [
                "-o",
                "ControlMaster=auto",
                "-o",
                f"ControlPath={control_path}",
                "-o",
                "ControlPersist=120",
                "-o",
                "ServerAliveInterval=30",
                "-o",
                "ServerAliveCountMax=10",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=accept-new",
                "-o",
                "LogLevel=ERROR",
            ]
        )

    if not _has_connect_timeout_opt(extra_ssh_opts):
        argv.extend(["-o", f"ConnectTimeout={ct}"])

    if not password_only:
        if identities_only is not None or key_file:
            argv.extend(("-o", "IdentitiesOnly=no" if identities_only is False else "IdentitiesOnly=yes"))
        if key_file:
            argv.extend(("-i", strip_extended_path_prefix(key_file)))
    # OpenSSH evaluates ProxyJump and ProxyCommand precedence for its config aliases.
    if target.proxy_jump is not None:
        argv.extend(("-J", validate_proxy_jump(target.proxy_jump)))
    if extra_ssh_opts:
        argv.extend(extra_ssh_opts)
    argv.extend(["-l", target.user, "-p", str(target.port), "--", ssh_dest, remote_cmd])
    return tuple(argv)


