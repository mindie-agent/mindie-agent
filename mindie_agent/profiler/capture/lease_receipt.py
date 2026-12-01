# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Native ``mindie-lease-receipt/1`` parser, conflict validator, and env injector.

[Role]
  Parse and strictly validate ``mindie-lease-receipt/1`` payloads supplied via
  ``--lease-file`` or ``--lease-json``, enforce fail-closed conflict checks
  against explicit CLI overrides (``--allowed-phy-ids``, ``--fence-token``,
  ``--devices``, and multi-node Gang flags), and expose reusable parser and
  environment-injection helpers for all T3 ``mindie-profiler`` commands.

[Invariants]
  * Pure stdlib module: never imports ``torch``, ``torch_npu``, or ``mindie_sim``.
  * Mutually exclusive ``--lease-file`` and ``--lease-json``; malformed JSON,
    missing/invalid required fields, or any conflict with explicit CLI flags
    raises ``LeaseReceiptError`` (exit code 2, fail-closed).
  * Every ``except OSError:`` boundary is immediately preceded by
    ``except TimeoutError: raise``.
  * ``scoped_lease_env`` always restores ``os.environ`` to its exact prior state.

[Timeouts & Locks]
  Bounded single-file read (<= 1 MiB) and in-memory validation; no locks or
  background threads.

[Side-Effect Policy]
  Read-only on lease receipt files; ``apply_lease_env`` returns a fresh dict
  without mutating caller mappings.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from mindie_agent.core.ascend_env import parse_visible_devices
from mindie_agent.core.io import safe_read_bounded
from mindie_agent.core.outcome import PreconditionError
from mindie_agent.profiler.bench.profiles import profile_section
from mindie_agent.profiler.sources.events import ProfilerUsageError

LEASE_RECEIPT_SCHEMA = "mindie-lease-receipt/1"
LEASE_USAGE_EXIT_CODE = 2

_UNITS_CFG = profile_section("units")
_ABI_CFG = profile_section("abi")
_MAX_LEASE_FILE_BYTES = int(_UNITS_CFG["mib"])
_MAX_DEVICE_ORDINAL = int(_ABI_CFG["max_device_ordinal"])
_MAX_ALLOWED_PHY_IDS = int(_ABI_CFG["max_allowed_phy_ids"])
_MAX_DIAGNOSTIC_CHARS = int(_ABI_CFG["max_diagnostic_chars"])

_NEG_INT_RE = re.compile(r"^-[0-9]+$")
_ENV_KEY_ORDER = (
    "ASCEND_RT_VISIBLE_DEVICES",
    "MINDIE_LEASE_ID",
    "MINDIE_FENCE_TOKEN",
    "MINDIE_COORDINATION_EPOCH",
    "MINDIE_ALLOWED_PHY_IDS",
    "MINDIE_BENCH_ALLOWED_PHY_IDS",
    "LOCAL_RANK",
    "MASTER_ADDR",
    "MASTER_PORT",
    "NNODES",
    "NODE_RANK",
)


class LeaseReceiptError(ProfilerUsageError):
    """Fail-closed error (exit code 2) for invalid or conflicting lease receipts."""


def _bounded(value: Any) -> str:
    text = str(value).replace("\r", " ").replace("\n", " ").strip()
    if len(text) <= _MAX_DIAGNOSTIC_CHARS:
        return text
    return text[:_MAX_DIAGNOSTIC_CHARS] + "..."


def _require_strict_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LeaseReceiptError(
            f"lease_receipt_invalid: {field_name} must be an integer, got {_bounded(value)!r}"
        )
    return value


def _validate_coordination_epoch(value: Any) -> int | str:
    if isinstance(value, bool) or value is None:
        raise LeaseReceiptError(
            f"lease_receipt_invalid: coordination_epoch must be a non-negative int or non-empty string, got {value!r}"
        )
    if isinstance(value, int):
        if value < 0:
            raise LeaseReceiptError(
                f"lease_receipt_invalid: coordination_epoch must be >= 0, got {value}"
            )
        return value
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned or _NEG_INT_RE.match(cleaned):
            raise LeaseReceiptError(
                f"lease_receipt_invalid: coordination_epoch must be non-empty and non-negative, got {_bounded(value)!r}"
            )
        return cleaned
    raise LeaseReceiptError(
        f"lease_receipt_invalid: coordination_epoch must be a non-negative int or non-empty string, got {type(value).__name__}"
    )


def parse_phy_id_list(
    raw: Any,
    *,
    field_name: str = "allowed_phy_ids",
    allow_ranges: bool = True,
) -> tuple[int, ...]:
    """Parse an ordered, duplicate-free physical die id list (fail-closed)."""
    if isinstance(raw, str):
        devices = raw.strip()
        if allow_ranges:
            # Lease receipts also accept semicolon separators and legacy range spellings.
            devices = re.sub(r"\s*(?:\.\.|:|-)\s*", "-", devices.replace(";", ","))
    elif isinstance(raw, (list, tuple)):
        if len(raw) > _MAX_ALLOWED_PHY_IDS:
            raise LeaseReceiptError(f"lease_receipt_invalid: too many ids in {field_name}")
        devices = tuple(_require_strict_int(item, f"{field_name}[]") for item in raw)
    else:
        raise LeaseReceiptError(
            f"lease_receipt_invalid: {field_name} must be a non-empty list or comma-separated string"
        )
    if not devices:
        raise LeaseReceiptError(f"lease_receipt_invalid: {field_name} must be non-empty")
    try:
        return parse_visible_devices(
            devices, allow_ranges=allow_ranges, max_id=_MAX_DEVICE_ORDINAL,
            max_devices=_MAX_ALLOWED_PHY_IDS,
        )
    except ValueError as exc:
        raise LeaseReceiptError(f"lease_receipt_invalid: {field_name}: {_bounded(exc)}") from exc


def _resolve_visible_devices(raw: Mapping[str, Any], allowed_phy_ids: tuple[int, ...]) -> str:
    lower_val = raw.get("ascend_rt_visible_devices")
    upper_val = raw.get("ASCEND_RT_VISIBLE_DEVICES")
    candidates: list[tuple[str, tuple[int, ...]]] = []
    for key, val in (
        ("ascend_rt_visible_devices", lower_val),
        ("ASCEND_RT_VISIBLE_DEVICES", upper_val),
    ):
        if val is None:
            continue
        if not isinstance(val, str) or not val.strip():
            raise LeaseReceiptError(
                f"lease_receipt_invalid: {key} must be a non-empty comma-separated string"
            )
        parsed = parse_phy_id_list(val, field_name=key, allow_ranges=False)
        candidates.append((key, parsed))
    if not candidates:
        raise LeaseReceiptError(
            "lease_receipt_invalid: missing required ascend_rt_visible_devices / ASCEND_RT_VISIBLE_DEVICES"
        )
    if len(candidates) == 2 and candidates[0][1] != candidates[1][1]:
        raise LeaseReceiptError(
            "lease_receipt_conflict: ascend_rt_visible_devices and ASCEND_RT_VISIBLE_DEVICES disagree"
        )
    visible_ids = candidates[0][1]
    if visible_ids != allowed_phy_ids:
        raise LeaseReceiptError(
            f"lease_receipt_conflict: ASCEND_RT_VISIBLE_DEVICES ({list(visible_ids)}) "
            f"does not match allowed_phy_ids ({list(allowed_phy_ids)})"
        )
    return ",".join(str(phy) for phy in allowed_phy_ids)


def _resolve_gang_field(
    raw: Mapping[str, Any],
    gang: Mapping[str, Any] | None,
    key: str,
) -> Any:
    top_val = raw.get(key)
    gang_val = gang.get(key) if gang is not None else None
    if top_val is not None and gang_val is not None and top_val != gang_val:
        raise LeaseReceiptError(
            f"lease_receipt_conflict: top-level {key}={top_val!r} disagrees with gang.{key}={gang_val!r}"
        )
    return gang_val if gang_val is not None else top_val


def _parse_gang_params(
    raw: Mapping[str, Any],
    allowed_count: int,
) -> dict[str, Any]:
    gang_raw = raw.get("gang")
    if gang_raw is not None and not isinstance(gang_raw, Mapping):
        raise LeaseReceiptError("lease_receipt_invalid: gang must be a JSON object when present")
    gang: Mapping[str, Any] | None = gang_raw if isinstance(gang_raw, Mapping) else None

    nnodes_raw = _resolve_gang_field(raw, gang, "nnodes")
    node_rank_raw = _resolve_gang_field(raw, gang, "node_rank")
    nproc_raw = _resolve_gang_field(raw, gang, "nproc_per_node")
    master_addr_raw = _resolve_gang_field(raw, gang, "master_addr")
    master_port_raw = _resolve_gang_field(raw, gang, "master_port")

    nnodes = _require_strict_int(nnodes_raw, "nnodes") if nnodes_raw is not None else 1
    node_rank = _require_strict_int(node_rank_raw, "node_rank") if node_rank_raw is not None else 0
    nproc_per_node = (
        _require_strict_int(nproc_raw, "nproc_per_node")
        if nproc_raw is not None
        else allowed_count
    )
    if nnodes < 1:
        raise LeaseReceiptError(f"lease_receipt_invalid: nnodes must be >= 1, got {nnodes}")
    if node_rank < 0 or node_rank >= nnodes:
        raise LeaseReceiptError(
            f"lease_receipt_invalid: node_rank={node_rank} must satisfy 0 <= node_rank < nnodes ({nnodes})"
        )
    if nproc_per_node < 1:
        raise LeaseReceiptError(
            f"lease_receipt_invalid: nproc_per_node must be >= 1, got {nproc_per_node}"
        )

    master_addr: str | None = None
    if master_addr_raw is not None:
        if not isinstance(master_addr_raw, str) or not master_addr_raw.strip():
            raise LeaseReceiptError(
                "lease_receipt_invalid: master_addr must be a non-empty string when present"
            )
        master_addr = master_addr_raw.strip()

    master_port: int | None = None
    if master_port_raw is not None:
        master_port = _require_strict_int(master_port_raw, "master_port")
        if master_port <= 0:
            raise LeaseReceiptError(
                f"lease_receipt_invalid: master_port must be positive, got {master_port}"
            )

    if nnodes > 1 and (master_addr is None or master_port is None):
        raise LeaseReceiptError(
            "lease_receipt_invalid: multi-node Gang lease (nnodes > 1) requires master_addr and master_port"
        )

    has_gang = bool(
        gang is not None
        or master_addr is not None
        or master_port is not None
        or nnodes > 1
    )
    return {
        "nnodes": nnodes,
        "node_rank": node_rank,
        "nproc_per_node": nproc_per_node,
        "master_addr": master_addr,
        "master_port": master_port,
        "has_gang": has_gang,
    }


def parse_lease_receipt(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Strictly validate a decoded ``mindie-lease-receipt/1`` mapping."""
    if not isinstance(raw, Mapping):
        raise LeaseReceiptError("lease_receipt_invalid: receipt payload must be a JSON object")

    schema_ver = raw.get("schema_version")
    if schema_ver != LEASE_RECEIPT_SCHEMA:
        raise LeaseReceiptError(
            f"lease_receipt_invalid: schema_version must be {LEASE_RECEIPT_SCHEMA!r}, got {schema_ver!r}"
        )

    raw_lease_id = raw.get("lease_id")
    if not isinstance(raw_lease_id, str) or not raw_lease_id.strip():
        raise LeaseReceiptError("lease_receipt_invalid: missing non-empty lease_id")
    lease_id = raw_lease_id.strip()

    fence_token = _require_strict_int(raw.get("fence_token"), "fence_token")
    if fence_token <= 0:
        raise LeaseReceiptError(
            f"lease_receipt_invalid: fence_token must be > 0, got {fence_token}"
        )

    coordination_epoch = _validate_coordination_epoch(raw.get("coordination_epoch"))
    allowed_phy_ids = parse_phy_id_list(
        raw.get("allowed_phy_ids"),
        field_name="allowed_phy_ids",
        allow_ranges=False,
    )
    visible_str = _resolve_visible_devices(raw, allowed_phy_ids)
    gang = _parse_gang_params(raw, len(allowed_phy_ids))

    local_rank_raw = raw.get("local_rank")
    local_rank: int | None = None
    if local_rank_raw is not None:
        local_rank = _require_strict_int(local_rank_raw, "local_rank")
        if local_rank < 0 or local_rank > _MAX_DEVICE_ORDINAL:
            raise LeaseReceiptError(
                f"lease_receipt_invalid: local_rank={local_rank} out of range"
            )

    host_raw = raw.get("host_alias") or raw.get("host")
    host = str(host_raw).strip() if isinstance(host_raw, str) and host_raw.strip() else None
    container_raw = raw.get("container")
    container = (
        str(container_raw).strip()
        if isinstance(container_raw, str) and container_raw.strip()
        else None
    )

    env: dict[str, str] = {
        "ASCEND_RT_VISIBLE_DEVICES": visible_str,
        "MINDIE_LEASE_ID": lease_id,
        "MINDIE_FENCE_TOKEN": str(fence_token),
        "MINDIE_COORDINATION_EPOCH": str(coordination_epoch),
        "MINDIE_ALLOWED_PHY_IDS": visible_str,
        "MINDIE_BENCH_ALLOWED_PHY_IDS": visible_str,
    }
    if local_rank is not None:
        env["LOCAL_RANK"] = str(local_rank)
    if gang["master_addr"] is not None:
        env["MASTER_ADDR"] = gang["master_addr"]
    if gang["master_port"] is not None:
        env["MASTER_PORT"] = str(gang["master_port"])
    if gang["has_gang"]:
        env["NNODES"] = str(gang["nnodes"])
        env["NODE_RANK"] = str(gang["node_rank"])

    overlay: dict[str, Any] = {
        "schema_version": LEASE_RECEIPT_SCHEMA,
        "lease_id": lease_id,
        "fence_token": fence_token,
        "coordination_epoch": coordination_epoch,
        "allowed_phy_ids": list(allowed_phy_ids),
        "ascend_rt_visible_devices": visible_str,
        "ASCEND_RT_VISIBLE_DEVICES": visible_str,
        "nnodes": gang["nnodes"],
        "node_rank": gang["node_rank"],
        "nproc_per_node": gang["nproc_per_node"],
        "master_addr": gang["master_addr"],
        "master_port": gang["master_port"],
        "local_rank": local_rank,
        "host": host,
        "container": container,
        "has_gang": gang["has_gang"],
        "env": env,
    }
    if gang["master_addr"] is not None:
        overlay["MASTER_ADDR"] = gang["master_addr"]
    if gang["master_port"] is not None:
        overlay["MASTER_PORT"] = str(gang["master_port"])
    if gang["has_gang"]:
        overlay["NNODES"] = str(gang["nnodes"])
        overlay["NODE_RANK"] = str(gang["node_rank"])
    return overlay


def load_lease_json(text: str) -> dict[str, Any]:
    """Parse and validate a ``mindie-lease-receipt/1`` JSON string."""
    if not isinstance(text, str) or not text.strip():
        raise LeaseReceiptError("lease_receipt_invalid: --lease-json must be non-empty JSON")
    try:
        payload = json.loads(text)
    except ValueError as exc:
        raise LeaseReceiptError(f"lease_receipt_invalid: malformed --lease-json: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise LeaseReceiptError("lease_receipt_invalid: --lease-json must decode to a JSON object")
    return parse_lease_receipt(payload)


def load_lease_file(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read, bound-check, and validate a ``mindie-lease-receipt/1`` JSON file."""
    target = Path(os.fspath(path))
    try:
        resolved = target.resolve(strict=True)
        result = safe_read_bounded(resolved, root=resolved.parent, max_bytes=_MAX_LEASE_FILE_BYTES)
        if result.truncated:
            raise LeaseReceiptError(
                f"lease_receipt_invalid: {target} exceeds {_MAX_LEASE_FILE_BYTES} bytes"
            )
        raw_text = result.data.decode("utf-8")
    except TimeoutError:
        raise
    except (OSError, UnicodeError, PreconditionError) as exc:
        raise LeaseReceiptError(f"lease_file_unreadable: {target}: {_bounded(exc)}") from exc
    try:
        payload = json.loads(raw_text)
    except ValueError as exc:
        raise LeaseReceiptError(f"lease_receipt_invalid: {target} is not valid JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise LeaseReceiptError(f"lease_receipt_invalid: {target} must contain a JSON object")
    return parse_lease_receipt(payload)


def add_lease_arguments(parser: argparse.ArgumentParser) -> None:
    """Attach standard lease receipt and override flags without colliding with existing options."""
    existing = set(getattr(parser, "_option_string_actions", {}))
    specs: Sequence[tuple[str, dict[str, Any]]] = (
        ("--lease-file", {"default": None, "help": "path to mindie-lease-receipt/1 JSON file"}),
        ("--lease-json", {"default": None, "help": "inline mindie-lease-receipt/1 JSON string"}),
        ("--allowed-phy-ids", {"default": None, "help": "physical die allowlist, e.g. '0,1' or '12..15'"}),
        ("--devices", {"default": None, "help": "explicit physical device list override (must match lease receipt)"}),
        ("--fence-token", {"type": int, "default": None, "help": "HostQueue lease fence token"}),
        ("--master-addr", {"default": None, "help": "multi-node Gang rendezvous master address"}),
        ("--master-port", {"type": int, "default": None, "help": "multi-node Gang rendezvous master port"}),
        ("--nnodes", {"type": int, "default": None, "help": "multi-node Gang node count"}),
        ("--node-rank", {"type": int, "default": None, "help": "multi-node Gang node rank"}),
    )
    for flag, kwargs in specs:
        if flag not in existing:
            parser.add_argument(flag, **kwargs)


def _arg_value(args: argparse.Namespace | Mapping[str, Any], name: str, override: Any) -> Any:
    if override is not None:
        return override
    if isinstance(args, Mapping):
        return args.get(name)
    return getattr(args, name, None)


def _validate_standalone_overrides(
    *,
    fence_token: Any,
    master_port: Any,
    nnodes: Any,
    node_rank: Any,
) -> None:
    if fence_token is not None:
        token = _require_strict_int(fence_token, "--fence-token")
        if token <= 0:
            raise LeaseReceiptError(
                f"lease_receipt_invalid: --fence-token must be > 0, got {token}"
            )
    if master_port is not None:
        port = _require_strict_int(master_port, "--master-port")
        if port <= 0:
            raise LeaseReceiptError(
                f"lease_receipt_invalid: --master-port must be > 0, got {port}"
            )
    if nnodes is not None:
        nodes_int = _require_strict_int(nnodes, "--nnodes")
        if nodes_int < 1:
            raise LeaseReceiptError(
                f"lease_receipt_invalid: --nnodes must be >= 1, got {nodes_int}"
            )
    if node_rank is not None:
        rank_int = _require_strict_int(node_rank, "--node-rank")
        if rank_int < 0 or (nnodes is not None and rank_int >= int(nnodes)):
            raise LeaseReceiptError(
                f"lease_receipt_invalid: --node-rank={rank_int} is out of range for --nnodes={nnodes}"
            )


def _check_cli_conflicts(
    overlay: Mapping[str, Any],
    *,
    allowed_phy_ids: Any,
    devices: Any,
    fence_token: Any,
    master_addr: Any,
    master_port: Any,
    nnodes: Any,
    node_rank: Any,
    nodes: Any,
) -> None:
    receipt_ids = tuple(overlay["allowed_phy_ids"])
    for flag_name, raw_ids in (("--allowed-phy-ids", allowed_phy_ids), ("--devices", devices)):
        if raw_ids is None:
            continue
        cli_ids = parse_phy_id_list(raw_ids, field_name=flag_name, allow_ranges=True)
        if cli_ids != receipt_ids:
            raise LeaseReceiptError(
                f"lease_receipt_conflict: {flag_name}={list(cli_ids)} conflicts with "
                f"lease receipt allowed_phy_ids={list(receipt_ids)}"
            )
    if fence_token is not None:
        cli_token = _require_strict_int(fence_token, "--fence-token")
        if cli_token <= 0 or cli_token != overlay["fence_token"]:
            raise LeaseReceiptError(
                f"lease_receipt_conflict: --fence-token={cli_token} conflicts with "
                f"lease receipt fence_token={overlay['fence_token']}"
            )
    if master_addr is not None:
        cli_addr = str(master_addr).strip()
        if not cli_addr or overlay["master_addr"] != cli_addr:
            raise LeaseReceiptError(
                f"lease_receipt_conflict: --master-addr={cli_addr!r} conflicts with "
                f"lease receipt master_addr={overlay['master_addr']!r}"
            )
    if master_port is not None:
        cli_port = _require_strict_int(master_port, "--master-port")
        if cli_port <= 0 or overlay["master_port"] != cli_port:
            raise LeaseReceiptError(
                f"lease_receipt_conflict: --master-port={cli_port} conflicts with "
                f"lease receipt master_port={overlay['master_port']!r}"
            )
    if nnodes is not None:
        cli_nnodes = _require_strict_int(nnodes, "--nnodes")
        if cli_nnodes != overlay["nnodes"]:
            raise LeaseReceiptError(
                f"lease_receipt_conflict: --nnodes={cli_nnodes} conflicts with "
                f"lease receipt nnodes={overlay['nnodes']}"
            )
    if node_rank is not None:
        cli_rank = _require_strict_int(node_rank, "--node-rank")
        if cli_rank != overlay["node_rank"]:
            raise LeaseReceiptError(
                f"lease_receipt_conflict: --node-rank={cli_rank} conflicts with "
                f"lease receipt node_rank={overlay['node_rank']}"
            )
    if nodes is not None and overlay["has_gang"]:
        cli_nodes = _require_strict_int(nodes, "--nodes")
        if cli_nodes != overlay["nnodes"]:
            raise LeaseReceiptError(
                f"lease_receipt_conflict: --nodes={cli_nodes} conflicts with "
                f"lease receipt nnodes={overlay['nnodes']}"
            )


def resolve_lease_overlay(
    args: argparse.Namespace | Mapping[str, Any],
    *,
    allowed_phy_ids: Any = None,
    fence_token: Any = None,
    devices: Any = None,
    master_addr: Any = None,
    master_port: Any = None,
    nnodes: Any = None,
    node_rank: Any = None,
) -> dict[str, Any] | None:
    """Resolve and validate lease receipt overlay from parsed CLI args (or None if absent)."""
    lease_file = _arg_value(args, "lease_file", None)
    lease_json = _arg_value(args, "lease_json", None)
    if lease_file is not None and lease_json is not None:
        raise LeaseReceiptError(
            "lease_receipt_conflict: --lease-file and --lease-json are mutually exclusive"
        )

    eff_phy_ids = _arg_value(args, "allowed_phy_ids", allowed_phy_ids)
    eff_devices = _arg_value(args, "devices", devices)
    eff_token = _arg_value(args, "fence_token", fence_token)
    eff_master_addr = _arg_value(args, "master_addr", master_addr)
    eff_master_port = _arg_value(args, "master_port", master_port)
    eff_nnodes = _arg_value(args, "nnodes", nnodes)
    eff_node_rank = _arg_value(args, "node_rank", node_rank)
    eff_nodes = _arg_value(args, "nodes", None)

    if lease_file is None and lease_json is None:
        _validate_standalone_overrides(
            fence_token=eff_token,
            master_port=eff_master_port,
            nnodes=eff_nnodes,
            node_rank=eff_node_rank,
        )
        ids_a: tuple[int, ...] | None = None
        if eff_phy_ids is not None:
            ids_a = parse_phy_id_list(
                eff_phy_ids, field_name="--allowed-phy-ids", allow_ranges=True
            )
        if eff_devices is not None:
            ids_b = parse_phy_id_list(eff_devices, field_name="--devices", allow_ranges=True)
            if ids_a is not None:
                if ids_a != ids_b:
                    raise LeaseReceiptError(
                        f"lease_receipt_conflict: --allowed-phy-ids={list(ids_a)} conflicts with --devices={list(ids_b)}"
                    )
            elif isinstance(args, argparse.Namespace):
                args.allowed_phy_ids = ",".join(str(x) for x in ids_b)
        return None

    overlay = (
        load_lease_file(lease_file)
        if lease_file is not None
        else load_lease_json(lease_json)
    )
    _check_cli_conflicts(
        overlay,
        allowed_phy_ids=eff_phy_ids,
        devices=eff_devices,
        fence_token=eff_token,
        master_addr=eff_master_addr,
        master_port=eff_master_port,
        nnodes=eff_nnodes,
        node_rank=eff_node_rank,
        nodes=eff_nodes,
    )
    return overlay


def apply_lease_env(
    env: Mapping[str, str] | None,
    overlay: Mapping[str, Any] | None,
) -> dict[str, str]:
    """Return a fresh environment dict overlaid with validated lease variables."""
    merged = dict(os.environ if env is None else env)
    if not overlay:
        return merged
    nested_env = overlay.get("env")
    if isinstance(nested_env, Mapping):
        for key, value in nested_env.items():
            if value is not None:
                merged[str(key)] = str(value)
        return merged
    for key in _ENV_KEY_ORDER:
        value = overlay.get(key)
        if value is not None:
            merged[key] = str(value)
    return merged


@contextlib.contextmanager
def scoped_lease_env(overlay: Mapping[str, Any] | None) -> Iterator[dict[str, str]]:
    """Temporarily inject lease environment variables into ``os.environ`` and restore on exit."""
    if not overlay:
        yield {}
        return
    injected = apply_lease_env({}, overlay)
    saved: dict[str, str | None] = {key: os.environ.get(key) for key in injected}
    try:
        os.environ.update(injected)
        yield injected
    finally:
        for key, prior in saved.items():
            if prior is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prior


def build_standalone_override_env(
    args: argparse.Namespace | Mapping[str, Any],
) -> dict[str, str]:
    """Build explicit env overrides from standalone CLI device/lease/Gang flags."""
    extra: dict[str, str] = {}
    phy_raw = effective_allowed_phy_ids(args)
    if phy_raw is not None:
        phy_str = ",".join(
            str(x)
            for x in parse_phy_id_list(
                phy_raw, field_name="--allowed-phy-ids", allow_ranges=True
            )
        )
        extra["ASCEND_RT_VISIBLE_DEVICES"] = phy_str
        extra["MINDIE_ALLOWED_PHY_IDS"] = phy_str
        extra["MINDIE_BENCH_ALLOWED_PHY_IDS"] = phy_str
    fence_token = _arg_value(args, "fence_token", None)
    if fence_token is not None:
        extra["MINDIE_FENCE_TOKEN"] = str(fence_token)
    master_addr = _arg_value(args, "master_addr", None)
    if isinstance(master_addr, str) and master_addr.strip():
        extra["MASTER_ADDR"] = master_addr.strip()
    master_port = _arg_value(args, "master_port", None)
    if master_port is not None:
        extra["MASTER_PORT"] = str(master_port)
    nnodes = _arg_value(args, "nnodes", None)
    if nnodes is not None:
        extra["NNODES"] = str(nnodes)
    node_rank = _arg_value(args, "node_rank", None)
    if node_rank is not None:
        extra["NODE_RANK"] = str(node_rank)
    return extra


def effective_allowed_phy_ids(
    args: argparse.Namespace | Mapping[str, Any],
    overlay: Mapping[str, Any] | None = None,
) -> str | None:
    """Return normalized comma-separated physical die ids from overlay, --allowed-phy-ids, or --devices."""
    if overlay is not None:
        return str(overlay["ascend_rt_visible_devices"])
    phy = _arg_value(args, "allowed_phy_ids", None)
    if phy is not None:
        return str(phy)
    devices = _arg_value(args, "devices", None)
    if devices is not None:
        return ",".join(
            str(x) for x in parse_phy_id_list(devices, field_name="--devices", allow_ranges=True)
        )
    return None


def lease_receipt_metadata(overlay: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return compact portable lease provenance (free of host IPs or local paths)."""
    if not overlay:
        return None
    meta: dict[str, Any] = {
        "schema_version": str(overlay.get("schema_version") or LEASE_RECEIPT_SCHEMA),
        "lease_id": str(overlay["lease_id"]),
        "fence_token": int(overlay["fence_token"]),
        "coordination_epoch": overlay["coordination_epoch"],
        "allowed_phy_ids": list(overlay["allowed_phy_ids"]),
        "ascend_rt_visible_devices": str(overlay["ascend_rt_visible_devices"]),
    }
    if overlay.get("has_gang"):
        meta["nnodes"] = int(overlay["nnodes"])
        meta["node_rank"] = int(overlay["node_rank"])
    return meta


__all__ = [
    "LEASE_RECEIPT_SCHEMA",
    "LEASE_USAGE_EXIT_CODE",
    "LeaseReceiptError",
    "add_lease_arguments",
    "apply_lease_env",
    "build_standalone_override_env",
    "effective_allowed_phy_ids",
    "lease_receipt_metadata",
    "load_lease_file",
    "load_lease_json",
    "parse_lease_receipt",
    "parse_phy_id_list",
    "resolve_lease_overlay",
    "scoped_lease_env",
]
