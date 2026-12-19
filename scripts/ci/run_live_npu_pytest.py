#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Run `@pytest.mark.live_npu` suites remotely via `mindie_agent.coord` + `mindie_agent.remote`.

Dogfoods first-party host registry (`mindie host`), host-side NPU die leasing
(`mindie lease` / `HostQueueClient`), dual-SHA256 `artifact_push`, and MDRP v2
`remote_bash` / `remote_job` subreaper execution — zero orphan `.sh` wrappers
and zero hardcoded host IPs or SSH keys.

Example:
    python3 scripts/ci/run_live_npu_pytest.py \
        --host a5-dev --container msim-s5c-a5 --count 1 \
        -- tests/profiler/test_bench_device_abi.py -ra
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shlex
import sys
import tarfile
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from mindie_agent.contracts.ascend_smi import (  # noqa: E402
    parse_npu_smi_info,
    parse_npu_smi_topology,
)
from mindie_agent.contracts.kernel import CANONICAL_SKU_PROFILES, resolve_scaffold_sku  # noqa: E402
from mindie_agent.coord.api import LeaseReceipt, LeaseRequest  # noqa: E402
from mindie_agent.coord.host_queue_client import HostQueueClient  # noqa: E402
from mindie_agent.coord.identity import resolve_owner  # noqa: E402
from mindie_agent.coord.machines import load_machines  # noqa: E402
from mindie_agent.core.outcome import Deadline  # noqa: E402
from mindie_agent.core.process import ProcessSpec, run_owned  # noqa: E402
from mindie_agent.remote import (  # noqa: E402
    ContainerMode,
    JobAction,
    RemoteBashRequest,
    RemoteError,
    RemoteJobRequest,
    artifact_pull,
    artifact_push,
    remote_bash,
    remote_job,
)
from mindie_agent.remote.ssh_pool import RpcConnectionPool  # noqa: E402
from mindie_agent.remote.target import resolve_target  # noqa: E402

LEASE_HYGIENE_SCHEMA = "mindie-live-npu-lease-hygiene/1"
LEASE_GRANT_SCHEMA = "mindie-lease-receipt/1"
_ACTIVE_LEASE_STATES: frozenset[str] = frozenset({"active", "acquired", "running", "pending"})
_VALID_LIVE_TOPOLOGIES: frozenset[str] = frozenset({"1die", "2die", "2die_sio", "2die_ub", "2die_hccs"})
_DUAL_DIE_TOPOLOGIES: frozenset[str] = frozenset({"2die", "2die_sio", "2die_ub", "2die_hccs"})

_CUSTOM_OPP_ENV_SCRIPT = (
    'for f in '
    '$(python3 -c "import importlib.util, os; '
    's=importlib.util.find_spec(\'vllm_ascend\'); '
    'p=os.path.dirname(s.origin) if s and s.origin else \'\'; '
    'print(os.path.join(p, \'_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash\')) if p else None; '
    's2=importlib.util.find_spec(\'fla_npu\'); '
    'p2=os.path.dirname(s2.origin) if s2 and s2.origin else \'\'; '
    'print(os.path.join(p2, \'opp/vendors/fla_npu_transformer/bin/set_env.bash\')) if p2 else None" 2>/dev/null); '
    'do [ -f "$f" ] && . "$f"; done'
)


def _build_worktree_tarball(worktree: Path, out_tar: Path) -> str:
    """Create a deterministic gzipped tarball of tracked/untracked worktree files and return source_digest."""
    tracked = run_owned(
        ProcessSpec(
            argv=("git", "-C", str(worktree), "ls-files", "-z"),
            deadline=Deadline.from_timeout(30.0),
        )
    )
    if tracked.exit_code != 0:
        raise RuntimeError(f"git ls-files failed: {tracked.stderr.decode('utf-8', errors='replace').strip()}")
    untracked = run_owned(
        ProcessSpec(
            argv=("git", "-C", str(worktree), "ls-files", "--others", "--exclude-standard", "-z"),
            deadline=Deadline.from_timeout(30.0),
        )
    )
    if untracked.exit_code != 0:
        raise RuntimeError(
            f"git ls-files --others failed: {untracked.stderr.decode('utf-8', errors='replace').strip()}"
        )
    rel_paths = sorted(
        {
            p
            for raw in (
                tracked.stdout.decode("utf-8", errors="surrogateescape"),
                untracked.stdout.decode("utf-8", errors="surrogateescape"),
            )
            for p in raw.split("\0")
            if p and (worktree / p).is_file()
        }
    )
    manifest_hash = hashlib.sha256()
    with tarfile.open(out_tar, "w:gz") as tf:
        for rel in rel_paths:
            full_path = worktree / rel
            file_digest = hashlib.sha256(full_path.read_bytes()).hexdigest()
            manifest_hash.update(f"{rel}\0{file_digest}\n".encode("utf-8", errors="surrogateescape"))
            tf.add(full_path, arcname=rel, recursive=False)
    return manifest_hash.hexdigest()


def _run_remote_cmd(
    target_str: str,
    command: str,
    *,
    pool: RpcConnectionPool,
    timeout_s: float,
    description: str,
) -> tuple[int, str, str]:
    """Execute one remote command to completion via MDRP v2 `remote_bash` + `remote_job`."""
    budget = Deadline.from_timeout(timeout_s)
    res = remote_bash(
        RemoteBashRequest(
            target=target_str,
            command=command,
            cwd="/tmp",
            yield_ms=min(int(timeout_s * 1000), 60_000),
            timeout_ms=int(timeout_s * 1000),
            description=description,
        ),
        pool=pool,
        deadline=budget,
    )
    if res.is_error or res.payload is None:
        raise RuntimeError(f"remote_bash failed ({description}): {res.message or res.original_error}")
    payload = res.payload
    stdout_parts = [str(payload.get("stdout", ""))]
    stderr_parts = [str(payload.get("stderr", ""))]
    job_id = str(payload.get("job_id") or "")
    exit_code = payload.get("exit_code")
    cursor: int | None = None
    while exit_code is None and job_id:
        if budget.remaining_s() <= 0:
            remote_job(
                RemoteJobRequest(action=JobAction.STOP, target=target_str, job_id=job_id),
                pool=pool,
                deadline=Deadline.from_timeout(15.0),
            )
            raise TimeoutError(f"remote command timed out ({description})")
        out_res = remote_job(
            RemoteJobRequest(
                action=JobAction.OUTPUT,
                target=target_str,
                job_id=job_id,
                wait_ms=min(15_000, max(500, int(budget.remaining_s() * 1000))),
                cursor=cursor,
            ),
            pool=pool,
            deadline=budget,
        )
        if out_res.is_error or out_res.payload is None:
            raise RuntimeError(f"remote_job output failed ({description}): {out_res.message or out_res.original_error}")
        op = out_res.payload
        chunk_out = str(op.get("stdout", ""))
        chunk_err = str(op.get("stderr", ""))
        if chunk_out:
            stdout_parts.append(chunk_out)
        if chunk_err:
            stderr_parts.append(chunk_err)
        if isinstance(op.get("next_cursor"), int):
            cursor = op["next_cursor"]
        state = str(op.get("state", ""))
        if op.get("exit_code") is not None:
            exit_code = int(op["exit_code"])
        elif state in {"completed", "failed", "stopped", "cancelled"}:
            status_res = remote_job(
                RemoteJobRequest(action=JobAction.STATUS, target=target_str, job_id=job_id),
                pool=pool,
                deadline=budget,
            )
            if not status_res.is_error and status_res.payload and status_res.payload.get("exit_code") is not None:
                exit_code = int(status_res.payload["exit_code"])
            else:
                exit_code = 1
    return (int(exit_code) if exit_code is not None else 1), "".join(stdout_parts), "".join(stderr_parts)


def validate_topology_and_devices(dies: tuple[int, ...], expected_topology: str) -> None:
    """Reject mismatched die counts (never cram 1-die tests into a 2-die batch or vice versa)."""
    if not dies or len(dies) != len(set(dies)) or any(d < 0 for d in dies):
        raise ValueError(f"invalid physical NPU device list: {dies!r}")
    if not expected_topology:
        return
    if expected_topology not in _VALID_LIVE_TOPOLOGIES:
        raise ValueError(
            f"unsupported expected_topology {expected_topology!r}; expected one of {sorted(_VALID_LIVE_TOPOLOGIES)}"
        )
    if expected_topology == "1die" and len(dies) != 1:
        raise ValueError(f"topology='1die' requires exactly 1 allocated die, got {dies!r}")
    if expected_topology in _DUAL_DIE_TOPOLOGIES and len(dies) < 2:
        raise ValueError(f"topology={expected_topology!r} requires at least 2 allocated dies, got {dies!r}")


def _extract_row_phy_ids(row: Mapping[str, Any]) -> tuple[int, ...]:
    if "allowed_phy_ids" in row and isinstance(row["allowed_phy_ids"], (list, tuple)):
        return tuple(int(x) for x in row["allowed_phy_ids"])
    if "devices" in row and isinstance(row["devices"], (list, tuple)):
        return tuple(int(x) for x in row["devices"])
    if "npus" in row and isinstance(row["npus"], (list, tuple)):
        return tuple(int(x) for x in row["npus"])
    return ()


def extract_other_active_lease_ids(
    status_doc: Mapping[str, Any],
    *,
    own_lease_id: str,
) -> tuple[str, ...]:
    """Return sorted active lease IDs belonging to owners other than own_lease_id."""
    if "leases" not in status_doc or not isinstance(status_doc["leases"], list):
        raise RuntimeError("HostQueue status missing 'leases' list")
    other_ids: list[str] = []
    for row in status_doc["leases"]:
        if not isinstance(row, Mapping) or "lease_id" not in row:
            continue
        rid = str(row["lease_id"])
        state = str(row["state"]).lower() if "state" in row else ""
        if state in _ACTIVE_LEASE_STATES and rid != own_lease_id:
            other_ids.append(rid)
    return tuple(sorted(set(other_ids)))


def _parse_iso_utc(raw: Any, *, field_name: str) -> datetime:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{field_name} epoch timestamp must be finite and positive, got {raw!r}")
        return datetime.fromtimestamp(val, tz=UTC)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{field_name} must be a non-empty ISO-8601 timestamp with timezone, got {raw!r}")
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"invalid ISO-8601 timestamp for {field_name}: {raw!r}") from exc
    if dt.tzinfo is None:
        raise ValueError(f"{field_name} must include timezone offset, got {raw!r}")
    return dt.astimezone(UTC)


def build_coordinator_lease_grant(
    *,
    lease_id: str,
    coordination_epoch: str | int,
    fence_token: int,
    devices: Sequence[int],
    expires_at: str | int | float,
    mode: str,
    fault_isolated: bool,
    host_alias: str = "",
    host: str = "",
    container: str | None = None,
    owner: str = "",
    state: str = "active",
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build and fail-closed validate a complete coordinator lease grant JSON payload."""
    lid = str(lease_id).strip()
    if not lid:
        raise ValueError("coordinator lease grant requires non-empty lease_id")
    if isinstance(coordination_epoch, bool) or coordination_epoch is None:
        raise ValueError(f"coordinator lease grant requires valid coordination_epoch, got {coordination_epoch!r}")
    epoch_str = str(coordination_epoch).strip()
    if not epoch_str:
        raise ValueError("coordinator lease grant requires non-empty coordination_epoch")
    if isinstance(fence_token, bool) or not isinstance(fence_token, int) or fence_token <= 0:
        raise ValueError(f"coordinator lease grant requires positive integer fence_token, got {fence_token!r}")
    dev_list: list[int] = []
    for d in devices:
        if isinstance(d, bool) or not isinstance(d, int) or d < 0:
            raise ValueError(f"coordinator lease grant device must be non-negative int, got {d!r}")
        dev_list.append(int(d))
    if not dev_list or len(dev_list) != len(set(dev_list)):
        raise ValueError(f"coordinator lease grant requires non-empty distinct devices, got {devices!r}")
    now_utc = datetime.now(UTC) if now is None else now.astimezone(UTC)
    exp_dt = _parse_iso_utc(expires_at, field_name="expires_at")
    if exp_dt <= now_utc:
        raise ValueError(f"coordinator lease grant expired at {expires_at!r} (now={now_utc.isoformat()})")
    mode_norm = str(mode).strip().lower()
    if not mode_norm:
        raise ValueError("coordinator lease grant requires non-empty mode")
    if fault_isolated and mode_norm != "exclusive":
        raise ValueError(
            f"fault-isolated coordinator lease grant requires mode='exclusive', got {mode!r}"
        )
    state_norm = str(state).strip().lower()
    if state_norm not in _ACTIVE_LEASE_STATES:
        raise ValueError(f"coordinator lease grant state must be active, got {state!r}")
    visible_csv = ",".join(str(d) for d in dev_list)
    grant: dict[str, Any] = {
        "schema_version": LEASE_GRANT_SCHEMA,
        "lease_id": lid,
        "coordination_epoch": epoch_str,
        "fence_token": int(fence_token),
        "devices": dev_list,
        "allowed_phy_ids": list(dev_list),
        "ascend_rt_visible_devices": visible_csv,
        "expires_at": exp_dt.isoformat().replace("+00:00", "Z"),
        "mode": mode_norm,
        "state": state_norm,
        "fault_isolated": bool(fault_isolated),
        "resources_released": False,
        "receipt_unconfirmed": False,
    }
    if host_alias.strip():
        grant["host_alias"] = host_alias.strip()
    if host.strip():
        grant["host"] = host.strip()
    elif host_alias.strip():
        grant["host"] = host_alias.strip()
    if container and str(container).strip():
        grant["container"] = str(container).strip()
    if owner.strip():
        grant["owner"] = owner.strip()
    return grant


def validate_coordinator_lease_grant_payload(
    grant: Mapping[str, Any],
    *,
    require_fault_isolated: bool = False,
    expected_devices: Sequence[int] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Validate an existing coordinator lease grant mapping without synthesizing missing authority."""
    if not isinstance(grant, Mapping):
        raise ValueError("lease_grant must be a mapping")
    if grant.get("receipt_unconfirmed") is True:
        raise ValueError("lease_grant is unconfirmed")
    if grant.get("resources_released") is True:
        raise ValueError("lease_grant resources were already released")
    raw_devices = grant.get("devices")
    raw_allowed = grant.get("allowed_phy_ids")
    if raw_devices is None and raw_allowed is None:
        raise ValueError("lease_grant missing devices / allowed_phy_ids")
    devices = raw_devices if raw_devices is not None else raw_allowed
    if not isinstance(devices, (list, tuple)):
        raise ValueError(f"lease_grant devices must be a list of ints, got {devices!r}")
    if raw_devices is not None and raw_allowed is not None and list(raw_devices) != list(raw_allowed):
        raise ValueError(
            f"lease_grant devices={raw_devices!r} disagrees with allowed_phy_ids={raw_allowed!r}"
        )
    fi_flag = grant.get("fault_isolated")
    if type(fi_flag) is not bool:
        raise ValueError(f"lease_grant fault_isolated must be bool, got {fi_flag!r}")
    if require_fault_isolated and not fi_flag:
        raise ValueError("fault-isolated execution requires lease_grant with fault_isolated=True")
    validated = build_coordinator_lease_grant(
        lease_id=str(grant.get("lease_id", "")),
        coordination_epoch=grant.get("coordination_epoch", ""),
        fence_token=grant.get("fence_token"),  # type: ignore[arg-type]
        devices=devices,
        expires_at=str(grant.get("expires_at", "")),
        mode=str(grant.get("mode", "")),
        fault_isolated=fi_flag,
        host_alias=str(grant.get("host_alias", "")),
        host=str(grant.get("host", "")),
        container=str(grant["container"]) if grant.get("container") is not None else None,
        owner=str(grant.get("owner", "")),
        state=str(grant.get("state", "active")),
        now=now,
    )
    if expected_devices is not None:
        exp_set = set(int(d) for d in expected_devices)
        if not exp_set.issubset(set(validated["devices"])):
            raise ValueError(
                f"lease_grant devices {validated['devices']} do not cover expected devices {sorted(exp_set)}"
            )
    return validated


def verify_outer_lease_ownership(
    status_doc: Mapping[str, Any],
    *,
    lease_id: str,
    expected_epoch: str,
    requested_devices: tuple[int, ...],
    require_fault_isolated: bool = False,
    host_alias: str = "",
    container: str | None = None,
) -> dict[str, Any]:
    """Verify --no-lease --devices matches an active outer lease owned by THIS run and return its full grant."""
    if not lease_id.strip():
        raise ValueError("lease_id must be non-empty when verifying outer lease ownership")
    if "leases" not in status_doc or not isinstance(status_doc["leases"], list):
        raise RuntimeError("HostQueue status missing 'leases' list")
    matched: Mapping[str, Any] | None = None
    for row in status_doc["leases"]:
        if isinstance(row, Mapping) and "lease_id" in row and str(row["lease_id"]) == lease_id:
            matched = row
            break
    if matched is None:
        raise RuntimeError(f"Outer lease {lease_id!r} not found in active HostQueue status")
    state = str(matched["state"]).lower() if "state" in matched else ""
    if state not in _ACTIVE_LEASE_STATES:
        raise RuntimeError(f"Outer lease {lease_id!r} is not active (state={state!r})")
    lease_mode = str(matched.get("mode", "")).strip().lower()
    if require_fault_isolated and lease_mode != "exclusive":
        raise RuntimeError(
            f"Outer lease {lease_id!r} cannot run --fault-isolated workload: "
            f"requires mode='exclusive', observed mode={lease_mode!r}"
        )
    if not lease_mode:
        raise RuntimeError(f"Outer lease {lease_id!r} missing mode in HostQueue status")
    row_epoch = (
        str(matched["coordination_epoch"])
        if "coordination_epoch" in matched and matched["coordination_epoch"]
        else (str(status_doc["coordination_epoch"]) if "coordination_epoch" in status_doc else "")
    )
    if not row_epoch.strip():
        raise RuntimeError(f"Outer lease {lease_id!r} missing coordination_epoch in HostQueue status")
    if not expected_epoch.strip():
        raise RuntimeError(
            f"Outer lease {lease_id!r} requires explicit --coordination-epoch matching active epoch {row_epoch!r}"
        )
    if row_epoch != expected_epoch:
        raise RuntimeError(
            f"Outer lease {lease_id!r} epoch mismatch: expected {expected_epoch!r}, observed {row_epoch!r}"
        )
    raw_fence = matched.get("fence_token")
    if isinstance(raw_fence, bool) or not isinstance(raw_fence, int) or raw_fence <= 0:
        raise RuntimeError(
            f"Outer lease {lease_id!r} missing valid positive fence_token in HostQueue status: {raw_fence!r}"
        )
    raw_expires = matched.get("expires_at")
    if raw_expires is None or isinstance(raw_expires, bool) or (
        isinstance(raw_expires, str) and not raw_expires.strip()
    ):
        raise RuntimeError(f"Outer lease {lease_id!r} missing expires_at timestamp in HostQueue status")
    owned_ids = set(_extract_row_phy_ids(matched))
    missing = sorted(set(requested_devices) - owned_ids)
    if missing:
        raise RuntimeError(
            f"Outer lease {lease_id!r} owns dies {sorted(owned_ids)}, missing requested device(s) {missing}"
        )
    try:
        grant = build_coordinator_lease_grant(
            lease_id=lease_id,
            coordination_epoch=row_epoch,
            fence_token=raw_fence,
            devices=tuple(requested_devices),
            expires_at=raw_expires,
            mode=lease_mode,
            fault_isolated=bool(require_fault_isolated),
            host_alias=host_alias or str(matched.get("host_alias", "")),
            host=str(matched.get("host", "")) or host_alias,
            container=container
            or (
                str(matched["container"])
                if matched.get("container") is not None
                else (str(matched["container_name"]) if matched.get("container_name") is not None else None)
            ),
            owner=str(matched.get("owner", "")),
            state=state,
        )
    except ValueError as exc:
        raise RuntimeError(f"Outer lease {lease_id!r} failed grant validation: {exc}") from exc
    return {
        "lease_id": lease_id,
        "coordination_epoch": row_epoch,
        "fence_token": raw_fence,
        "expires_at": grant["expires_at"],
        "mode": lease_mode,
        "owned_phy_ids": sorted(owned_ids),
        "requested_devices": list(requested_devices),
        "fault_isolated": bool(require_fault_isolated),
        "grant": grant,
        "verified": True,
    }


def verify_own_lease_hygiene(
    status_doc: Mapping[str, Any],
    *,
    lease_id: str,
    coordination_epoch: str,
    leased_dies: tuple[int, ...],
    pre_dies_idle: bool,
    post_dies_idle: bool,
    pre_other_active_leases: Sequence[str] | None = None,
    fault_isolated: bool = False,
) -> dict[str, Any]:
    """Verify THIS run's lease released cleanly without assuming cluster-wide leases == []."""
    if "leases" not in status_doc or not isinstance(status_doc["leases"], list):
        raise RuntimeError("HostQueue post-release status missing 'leases' list")
    own_still_active = False
    other_active_ids: list[str] = []
    for row in status_doc["leases"]:
        if not isinstance(row, Mapping) or "lease_id" not in row:
            continue
        rid = str(row["lease_id"])
        state = str(row["state"]).lower() if "state" in row else ""
        if state not in _ACTIVE_LEASE_STATES:
            continue
        if rid == lease_id:
            own_still_active = True
        else:
            other_active_ids.append(rid)
    post_other_sorted = sorted(set(other_active_ids))
    pre_other_sorted = sorted(set(pre_other_active_leases)) if pre_other_active_leases is not None else None
    missing_pre_other = (
        sorted(set(pre_other_sorted) - set(post_other_sorted))
        if pre_other_sorted is not None
        else []
    )
    other_untouched: bool | None = (len(missing_pre_other) == 0) if pre_other_sorted is not None else None
    released_clean = (not own_still_active) and post_dies_idle
    return {
        "schema": LEASE_HYGIENE_SCHEMA,
        "lease_id": lease_id,
        "coordination_epoch": coordination_epoch,
        "leased_dies": list(leased_dies),
        "fault_isolated": bool(fault_isolated),
        "pre_dies_idle": bool(pre_dies_idle),
        "post_dies_idle": bool(post_dies_idle),
        "own_lease_still_active": own_still_active,
        "released_clean": released_clean,
        "pre_other_active_leases": pre_other_sorted,
        "post_other_active_leases": post_other_sorted,
        "missing_pre_other_leases": missing_pre_other,
        "other_active_leases_count": len(post_other_sorted),
        "other_active_leases_untouched": other_untouched,
    }


def validate_observed_sku(observed_sku: str, expected_sku: str, *, host_alias: str) -> str:
    """Fail closed when --expected-sku is set and observed_sku is empty or mismatched; never fabricate SKU."""
    obs = observed_sku.strip()
    exp = expected_sku.strip()
    if exp:
        if not obs:
            raise RuntimeError(
                f"Cannot verify --expected-sku {exp!r} on {host_alias}: npu-smi reported no resolvable SKU"
            )
        if obs != exp:
            raise RuntimeError(
                f"Target SKU mismatch on {host_alias}: expected {exp!r}, observed {obs!r}"
            )
    return obs


def _classify_pair_links(links: Sequence[str], *, die_count: int) -> str:
    """Classify topology strictly from observed bidirectional link tokens between allocated dies."""
    if die_count <= 0:
        return "unknown"
    if die_count == 1:
        return "1die"
    cleaned = [tok.strip().upper() for tok in links if tok.strip()]
    if not cleaned or any(tok in ("X", "NA", "N/A") for tok in cleaned):
        return "unknown"
    unique = set(cleaned)
    if unique == {"UB"}:
        return "2die_ub"
    if unique == {"SIO"}:
        return "2die_sio"
    if all(tok.startswith("HCCS") for tok in unique):
        return "2die_hccs"
    return "2die"


def observe_allocated_dies_from_smi(
    smi_info_text: str,
    smi_topo_text: str,
    dies: tuple[int, ...],
    *,
    phase: str,
    check_health: bool = False,
) -> tuple[str, str, tuple[dict[str, Any], ...]]:
    """Observe exact physical die identity, idle state, health, SKU, and pair topology from npu-smi output.

    - Validates EVERY allocated die exists in ``npu-smi info`` and carries zero running processes.
    - Resolves and cross-checks EVERY allocated die's canonical SKU (rejects missing/heterogeneous SKUs).
    - When ``check_health=True`` (mandatory for fault-isolated leases), requires health=='OK' on every allocated die.
    - Inspects ONLY the bidirectional matrix cells ``(die_a, die_b)`` and ``(die_b, die_a)`` of ``npu-smi info -t topo``
      for the allocated dies (never machine-wide link union and never echoing ``expected_topology``).
    """
    if not dies or len(dies) != len(set(dies)) or any(d < 0 for d in dies):
        raise ValueError(f"invalid allocated physical die list: {dies!r}")
    parsed = parse_npu_smi_info(smi_info_text)
    by_phy_id = {dev.phy_id: dev for dev in parsed.devices}
    card_chip_to_phy = {(dev.npu_id, dev.chip_id): dev.phy_id for dev in parsed.devices}

    missing_dies = [d for d in dies if d not in by_phy_id]
    if missing_dies:
        raise RuntimeError(
            f"Allocated physical die(s) {missing_dies} not present in npu-smi info during {phase}-check "
            f"(visible phy_ids={sorted(by_phy_id)})"
        )

    busy: list[str] = []
    for proc in parsed.processes:
        proc_phy = (
            proc.phy_id
            if proc.phy_id is not None
            else card_chip_to_phy.get((proc.npu_id, proc.chip_id), proc.npu_id)
        )
        if proc_phy in dies:
            busy.append(f"phy={proc_phy} npu={proc.npu_id} pid={proc.pid} name={proc.process_name}")
    if busy:
        raise RuntimeError(f"NPU dies not idle during {phase}-check: {', '.join(busy)}")

    observed_skus: dict[int, str] = {}
    per_die_records: list[dict[str, Any]] = []
    for d in dies:
        dev = by_phy_id[d]
        health_val = dev.health.strip()
        if check_health and health_val.upper() != "OK":
            raise RuntimeError(
                f"Allocated physical die {d} failed {phase}-check health gate: health={health_val!r} (expected 'OK')"
            )
        if not dev.soc_name:
            raise RuntimeError(f"Allocated physical die {d} reported empty SoC name during {phase}-check")
        try:
            canonical_sku = resolve_scaffold_sku(dev.soc_name)
        except ValueError as exc:
            raise RuntimeError(
                f"Allocated physical die {d} reported unresolvable SoC name {dev.soc_name!r} during {phase}-check"
            ) from exc
        observed_skus[d] = canonical_sku
        per_die_records.append(
            {
                "phy_id": dev.phy_id,
                "npu_id": dev.npu_id,
                "chip_id": dev.chip_id,
                "sku": canonical_sku,
                "health": health_val,
            }
        )

    unique_skus = sorted(set(observed_skus.values()))
    if len(unique_skus) != 1:
        raise RuntimeError(
            f"Heterogeneous canonical SKUs observed across allocated dies during {phase}-check: {observed_skus}"
        )
    observed_sku = unique_skus[0]

    if len(dies) == 1:
        return observed_sku, "1die", tuple(per_die_records)

    rows = parse_npu_smi_topology(smi_topo_text) if smi_topo_text.strip() else ()
    if not rows:
        return observed_sku, "unknown", tuple(per_die_records)

    id_kind = rows[0].id_kind
    index_by_id = {row.device_id: idx for idx, row in enumerate(rows)}
    row_indices: list[int] = []
    for d in dies:
        lookup_id = d if id_kind == "Phy-ID" else by_phy_id[d].npu_id
        if lookup_id not in index_by_id:
            return observed_sku, "unknown", tuple(per_die_records)
        row_indices.append(index_by_id[lookup_id])

    pair_links: list[str] = []
    for i in range(len(dies)):
        for j in range(i + 1, len(dies)):
            idx_a = row_indices[i]
            idx_b = row_indices[j]
            if idx_a == idx_b:
                return observed_sku, "unknown", tuple(per_die_records)
            if idx_b >= len(rows[idx_a].links) or idx_a >= len(rows[idx_b].links):
                return observed_sku, "unknown", tuple(per_die_records)
            link_ab = rows[idx_a].links[idx_b].upper()
            link_ba = rows[idx_b].links[idx_a].upper()
            if link_ab != link_ba:
                raise RuntimeError(
                    f"Asymmetric npu-smi topo matrix cell for dies ({dies[i]}, {dies[j]}): "
                    f"{link_ab!r} vs {link_ba!r}"
                )
            pair_links.append(link_ab)
            pair_links.append(link_ba)

    observed_topology = _classify_pair_links(pair_links, die_count=len(dies))
    return observed_sku, observed_topology, tuple(per_die_records)


def validate_observed_topology(
    observed_topology: str,
    expected_topology: str,
    *,
    dies: tuple[int, ...],
    host_alias: str,
) -> str:
    """Validate observed pair topology against optional --expected-topology; NEVER echo expected_topology."""
    validate_topology_and_devices(dies, expected_topology)
    obs = observed_topology.strip()
    exp = expected_topology.strip()
    if exp:
        if exp == "1die":
            if obs != "1die":
                raise RuntimeError(
                    f"Target topology mismatch on {host_alias} for dies={dies}: expected '1die', observed {obs!r}"
                )
        elif exp == "2die":
            if obs not in _DUAL_DIE_TOPOLOGIES:
                raise RuntimeError(
                    f"Target topology mismatch on {host_alias} for dies={dies}: "
                    f"expected dual-die topology, observed {obs!r}"
                )
        elif obs != exp:
            raise RuntimeError(
                f"Target topology mismatch on {host_alias} for dies={dies}: expected {exp!r}, observed {obs!r}"
            )
    return obs


def _verify_dies_idle(
    target_str: str,
    dies: tuple[int, ...],
    *,
    pool: RpcConnectionPool,
    phase: str,
    check_health: bool = False,
) -> tuple[str, str]:
    """Verify every allocated die is idle (and healthy when required); return (observed_sku, observed_topology)."""
    rc, out, err = _run_remote_cmd(
        target_str,
        "npu-smi info",
        pool=pool,
        timeout_s=30.0,
        description=f"npu-smi {phase}-check",
    )
    if rc != 0:
        raise RuntimeError(f"npu-smi info {phase}-check failed (rc={rc}): {err.strip()}")
    topo_out = ""
    if len(dies) >= 2:
        trc, tout, terr = _run_remote_cmd(
            target_str,
            "npu-smi info -t topo",
            pool=pool,
            timeout_s=30.0,
            description=f"npu-smi topo {phase}-check",
        )
        if trc != 0:
            raise RuntimeError(f"npu-smi info -t topo {phase}-check failed (rc={trc}): {terr.strip()}")
        topo_out = tout
    observed_sku, observed_topology, _per_die = observe_allocated_dies_from_smi(
        out,
        topo_out,
        dies,
        phase=phase,
        check_health=check_health,
    )
    return observed_sku, observed_topology


def _build_remote_execution_command(
    *,
    dies_csv: str,
    remote_tar: str,
    remote_dir: str,
    timeout_s: float,
    marker: str,
    pytest_args: list[str],
    container_mode: ContainerMode,
    container: str,
    observed_sku: str = "",
    observed_topology: str = "",
    remote_report_path: str = "",
    source_digest: str = "",
    lease_id: str = "",
    fence_token: int | None = None,
    coordination_epoch: str = "",
    lease_grant: Mapping[str, Any] | None = None,
    fault_isolated: bool = False,
    fault_lease_id: str = "",
    fault_coordination_epoch: str = "",
) -> str:
    """Build deterministic remote stage + execute command exporting MINDIE_LIVE_NPU=1 and full coordinator grant."""
    dies_parsed = tuple(int(tok.strip()) for tok in dies_csv.split(",") if tok.strip().isdigit())
    validated_grant: dict[str, Any] | None = None
    if lease_grant is not None:
        validated_grant = validate_coordinator_lease_grant_payload(
            lease_grant,
            require_fault_isolated=bool(fault_isolated),
            expected_devices=dies_parsed or None,
        )
        lease_id = validated_grant["lease_id"]
        fence_token = validated_grant["fence_token"]
        coordination_epoch = validated_grant["coordination_epoch"]
        if fault_isolated:
            fault_lease_id = validated_grant["lease_id"]
            fault_coordination_epoch = validated_grant["coordination_epoch"]
    elif fault_isolated:
        raise ValueError(
            "fault_isolated=True requires a complete validated coordinator lease_grant "
            "(lease_id, coordination_epoch, fence_token, devices, expires_at, mode='exclusive', fault_isolated=True); "
            "bare fault_lease_id is rejected"
        )
    effective_pytest_args = list(pytest_args)
    if remote_report_path:
        effective_pytest_args.extend(["--live-npu-report", remote_report_path])
    pytest_cmd = " ".join(shlex.quote(a) for a in effective_pytest_args)
    extra_exports = ""
    extra_docker_env = ""
    if observed_sku:
        extra_exports += f" MINDIE_LIVE_OBSERVED_SKU={shlex.quote(observed_sku)}"
        extra_docker_env += f"-e MINDIE_LIVE_OBSERVED_SKU={shlex.quote(observed_sku)} "
    if observed_topology:
        extra_exports += f" MINDIE_LIVE_OBSERVED_TOPOLOGY={shlex.quote(observed_topology)}"
        extra_docker_env += f"-e MINDIE_LIVE_OBSERVED_TOPOLOGY={shlex.quote(observed_topology)} "
        if observed_topology == "2die_ub":
            # Keep intra-node Ascend 950 UB collectives on active mesh plane 0 so multi-MiB transfers
            # do not stall on unwired CLOS net layers (see mindie_agent/check/fabric.py).
            extra_exports += " HCCL_USE_NET_LAYER=0"
            extra_docker_env += "-e HCCL_USE_NET_LAYER=0 "
    if source_digest:
        extra_exports += f" MINDIE_LIVE_SOURCE_DIGEST={shlex.quote(source_digest)}"
        extra_docker_env += f"-e MINDIE_LIVE_SOURCE_DIGEST={shlex.quote(source_digest)} "
    if lease_id.strip():
        extra_exports += f" MINDIE_LEASE_ID={shlex.quote(lease_id.strip())}"
        extra_docker_env += f"-e MINDIE_LEASE_ID={shlex.quote(lease_id.strip())} "
    if fence_token is not None:
        extra_exports += f" MINDIE_FENCE_TOKEN={shlex.quote(str(int(fence_token)))}"
        extra_docker_env += f"-e MINDIE_FENCE_TOKEN={shlex.quote(str(int(fence_token)))} "
    if coordination_epoch.strip():
        extra_exports += f" MINDIE_COORDINATION_EPOCH={shlex.quote(coordination_epoch.strip())}"
        extra_docker_env += f"-e MINDIE_COORDINATION_EPOCH={shlex.quote(coordination_epoch.strip())} "
    grant_json = ""
    if validated_grant is not None:
        grant_json = json.dumps(validated_grant, separators=(",", ":"), sort_keys=True)
        extra_exports += f" MINDIE_ACTIVE_LEASE_JSON={shlex.quote(grant_json)}"
        extra_docker_env += f"-e MINDIE_ACTIVE_LEASE_JSON={shlex.quote(grant_json)} "
        target_host = str(validated_grant.get("host_alias") or validated_grant.get("host") or "").strip()
        if target_host:
            extra_exports += f" MINDIE_TARGET_HOST={shlex.quote(target_host)}"
            extra_docker_env += f"-e MINDIE_TARGET_HOST={shlex.quote(target_host)} "
        target_container = str(validated_grant.get("container") or container or "").strip()
        if target_container:
            extra_exports += f" MINDIE_TARGET_CONTAINER={shlex.quote(target_container)}"
            extra_docker_env += f"-e MINDIE_TARGET_CONTAINER={shlex.quote(target_container)} "
    fault_env_prelude = ""
    if fault_isolated and validated_grant is not None:
        extra_exports += (
            " MINDIE_LIVE_NPU_FAULT_ISOLATED=1"
            f" MINDIE_FAULT_ISOLATION_LEASE_JSON={shlex.quote(grant_json)}"
            f" MINDIE_LIVE_FAULT_LEASE_ID={shlex.quote(fault_lease_id.strip())}"
        )
        extra_docker_env += (
            "-e MINDIE_LIVE_NPU_FAULT_ISOLATED=1 "
            f"-e MINDIE_FAULT_ISOLATION_LEASE_JSON={shlex.quote(grant_json)} "
            f"-e MINDIE_LIVE_FAULT_LEASE_ID={shlex.quote(fault_lease_id.strip())} "
        )
        if fault_coordination_epoch.strip():
            extra_exports += f" MINDIE_LIVE_FAULT_COORD_EPOCH={shlex.quote(fault_coordination_epoch.strip())}"
            extra_docker_env += (
                f"-e MINDIE_LIVE_FAULT_COORD_EPOCH={shlex.quote(fault_coordination_epoch.strip())} "
            )
    else:
        fault_env_prelude = (
            "unset MINDIE_LIVE_NPU_FAULT_ISOLATED MINDIE_FAULT_ISOLATION_LEASE_JSON "
            "MINDIE_FAULT_ISOLATION_LEASE_FILE MINDIE_LIVE_FAULT_LEASE_ID MINDIE_LIVE_FAULT_COORD_EPOCH; "
        )
    inner_script = (
        f"{_CUSTOM_OPP_ENV_SCRIPT}; "
        f"{fault_env_prelude}"
        f"export MINDIE_LIVE_NPU=1 "
        f"ASCEND_RT_VISIBLE_DEVICES={shlex.quote(dies_csv)} "
        f"MINDIE_ALLOWED_PHY_IDS={shlex.quote(dies_csv)} "
        f"PYTHONPATH={shlex.quote(remote_dir)}{extra_exports}; "
        f"cd {shlex.quote(remote_dir)} && "
        f"exec timeout --signal=TERM --kill-after=15 {int(timeout_s)} "
        f"python3 -m pytest -m {shlex.quote(marker)} --no-header {pytest_cmd}"
    )
    if container_mode is not ContainerMode.NONE:
        extract_cmd = (
            f"set -euo pipefail; "
            f"rm -rf {shlex.quote(remote_dir)} && mkdir -p {shlex.quote(remote_dir)} && "
            f"tar -xzf {shlex.quote(remote_tar)} -C {shlex.quote(remote_dir)} && "
            f"rm -f {shlex.quote(remote_tar)}"
        )
        return f"{extract_cmd} && bash -c {shlex.quote(inner_script)}"

    # Host SSH + docker exec: stream tarball directly into container so containers without
    # a host /tmp bind-mount still stage and execute cleanly.
    stage_in_container = (
        f"rm -rf {shlex.quote(remote_dir)} && mkdir -p {shlex.quote(remote_dir)} && "
        f"tar -xzf - -C {shlex.quote(remote_dir)}"
    )
    return (
        f"set -euo pipefail; "
        f"docker exec -i {shlex.quote(container)} bash -c {shlex.quote(stage_in_container)} < {shlex.quote(remote_tar)} && "
        f"rm -f {shlex.quote(remote_tar)} && "
        f"docker exec "
        f"-e MINDIE_LIVE_NPU=1 "
        f"-e ASCEND_RT_VISIBLE_DEVICES={shlex.quote(dies_csv)} "
        f"-e MINDIE_ALLOWED_PHY_IDS={shlex.quote(dies_csv)} "
        f"-e PYTHONPATH={shlex.quote(remote_dir)} "
        f"{extra_docker_env}"
        f"-w {shlex.quote(remote_dir)} "
        f"{shlex.quote(container)} bash -c {shlex.quote(inner_script)}"
    )


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run live NPU pytest via MindIE host registry, coord NPU lease, and MDRP v2 remote."
    )
    parser.add_argument("--host", required=True, help="Registered MindIE host alias (see `mindie host list`).")
    parser.add_argument("--container", default="", help="Override Ascend container name (defaults to bound container).")
    parser.add_argument("--worktree", default=str(_REPO_ROOT), help="Local git worktree to stage (default: repo root).")
    parser.add_argument("--count", type=int, default=1, help="Number of NPU dies to lease when --devices is omitted.")
    parser.add_argument("--devices", default="", help="Optional comma-separated explicit physical NPU IDs.")
    parser.add_argument("--marker", default="live_npu", help="Pytest -m marker expression (default: live_npu).")
    parser.add_argument("--timeout", type=float, default=300.0, help="Hard timeout seconds for pytest run.")
    parser.add_argument("--no-lease", action="store_true", help="Skip HostQueue lease (requires explicit --devices).")
    parser.add_argument(
        "--lease-id",
        default="",
        help="Outer HostQueue lease ID to verify when using --no-lease --devices.",
    )
    parser.add_argument(
        "--coordination-epoch",
        default="",
        help="Expected HostQueue coordination epoch paired with --lease-id.",
    )
    parser.add_argument(
        "--expected-sku",
        default="",
        help="Optional exact canonical SKU required on target host (e.g. Ascend950DT_9582, Ascend910_9362).",
    )
    parser.add_argument(
        "--expected-topology",
        default="",
        help="Optional required topology batch constraint (1die|2die|2die_sio|2die_ub|2die_hccs).",
    )
    parser.add_argument(
        "--fault-isolated",
        action="store_true",
        help="Require exclusive fault-isolation lease, export MINDIE_LIVE_NPU_FAULT_ISOLATED=1, and verify die health pre/post.",
    )
    parser.add_argument(
        "--report-out",
        default="",
        help="Local path to pull bounded mindie-live-npu-pytest-report/1 JSON before remote cleanup.",
    )
    parser.add_argument(
        "--hygiene-out",
        default="",
        help="Optional local path to write mindie-live-npu-lease-hygiene/1 JSON receipt.",
    )
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER, help="Arguments passed after `--` to pytest.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    pytest_args = list(args.pytest_args)
    if pytest_args and pytest_args[0] == "--":
        pytest_args = pytest_args[1:]
    if not pytest_args:
        pytest_args = [
            "tests/workflows/test_calibrate_stack_live_npu.py",
            "tests/profiler",
            "tests/sim/test_stage_e_foundation_live_npu.py",
            "tests/sim/runtime/test_math_constraints_live_npu.py",
            "tests/scripts/test_stage_e_closure_clis_live_npu.py",
            "-ra",
        ]

    worktree = Path(args.worktree).resolve()
    explicit_devices = tuple(int(d.strip()) for d in args.devices.split(",") if d.strip())
    if args.no_lease and (not explicit_devices or not args.lease_id.strip()):
        print(
            "ERROR: --no-lease requires explicit --devices and --lease-id (plus --coordination-epoch when active)",
            file=sys.stderr,
        )
        return 2
    if args.expected_sku and args.expected_sku not in CANONICAL_SKU_PROFILES:
        print(
            f"ERROR: --expected-sku must be an exact canonical SKU in {sorted(CANONICAL_SKU_PROFILES)}",
            file=sys.stderr,
        )
        return 2

    registry = load_machines()
    record = registry.get(args.host)
    if record is None:
        print(f"ERROR: host alias {args.host!r} not found; register with `mindie host add`", file=sys.stderr)
        return 2
    target_spec = resolve_target(args.host)
    container = args.container or target_spec.container_name or (record.container or "")
    if not container and target_spec.container_mode is ContainerMode.NONE:
        print(f"ERROR: no bound container for {args.host!r}; pass --container or run `mindie container bind`", file=sys.stderr)
        return 2

    hq: HostQueueClient | None = None
    lease: LeaseReceipt | None = None
    pool = RpcConnectionPool()
    run_id = f"mindie_live_pytest_{uuid.uuid4().hex[:10]}"
    remote_tar = f"/tmp/{run_id}.tar.gz"
    remote_dir = f"/tmp/{run_id}"
    remote_report_in_container = f"{remote_dir}/live_npu_report.json" if args.report_out else ""
    remote_report_host = f"/tmp/{run_id}_report.json" if args.report_out else ""
    dies: tuple[int, ...] = ()
    pre_dies_idle = False
    post_dies_idle = False
    pre_other_active_leases: tuple[str, ...] | None = None
    hygiene_rc = 0

    try:
        hq = HostQueueClient(registry=registry)
        active_lease_id = ""
        active_coord_epoch = ""
        active_fence_token: int | None = None
        active_lease_grant: dict[str, Any] | None = None
        if args.no_lease:
            dies = explicit_devices
            status_before = hq.status(args.host, active_only=True)
            outer_verified = verify_outer_lease_ownership(
                status_before,
                lease_id=args.lease_id,
                expected_epoch=args.coordination_epoch,
                requested_devices=dies,
                require_fault_isolated=bool(args.fault_isolated),
                host_alias=args.host,
                container=container or None,
            )
            active_lease_id = str(outer_verified["lease_id"])
            active_coord_epoch = str(outer_verified["coordination_epoch"])
            active_fence_token = int(outer_verified["fence_token"])
            active_lease_grant = dict(outer_verified["grant"])
            pre_other_active_leases = extract_other_active_lease_ids(status_before, own_lease_id=args.lease_id)
        else:
            req = LeaseRequest(
                host_alias=args.host,
                owner=resolve_owner("live_npu_fault_isolated" if args.fault_isolated else "live_npu_pytest"),
                mode="exclusive",
                requested_count=0 if explicit_devices else max(1, int(args.count)),
                requested_devices=explicit_devices,
                heartbeat_ttl_s=max(360.0, float(args.timeout) + 120.0),
                estimated_duration_s=float(args.timeout),
            )
            lease = hq.submit_acquire(req)
            dies = tuple(int(d) for d in lease.allowed_phy_ids)
            active_lease_id = lease.lease_id
            active_coord_epoch = lease.coordination_epoch
            active_fence_token = int(lease.fence_token)
            active_lease_grant = build_coordinator_lease_grant(
                lease_id=lease.lease_id,
                coordination_epoch=lease.coordination_epoch,
                fence_token=int(lease.fence_token),
                devices=dies,
                expires_at=lease.expires_at,
                mode=lease.mode,
                fault_isolated=bool(args.fault_isolated),
                host_alias=lease.host_alias,
                host=lease.host,
                container=container or lease.container,
                owner=lease.owner,
                state=lease.state,
            )
            status_after_acquire = hq.status(args.host, active_only=True)
            pre_other_active_leases = extract_other_active_lease_ids(
                status_after_acquire, own_lease_id=lease.lease_id
            )
            print(
                f"[live-npu] Acquired lease {lease.lease_id} epoch={lease.coordination_epoch} "
                f"fence={lease.fence_token} expires_at={lease.expires_at} "
                f"on {args.host} dies={dies} fault_isolated={bool(args.fault_isolated)}"
            )

        validate_topology_and_devices(dies, args.expected_topology)
        observed_sku, observed_topology = _verify_dies_idle(
            args.host,
            dies,
            pool=pool,
            phase="pre",
            check_health=bool(args.fault_isolated),
        )
        pre_dies_idle = True
        verified_observed_sku = validate_observed_sku(observed_sku, args.expected_sku, host_alias=args.host)
        verified_observed_topology = validate_observed_topology(
            observed_topology,
            args.expected_topology,
            dies=dies,
            host_alias=args.host,
        )

        tmp_parent = Path(os.environ["TMPDIR"]) if "TMPDIR" in os.environ and os.environ["TMPDIR"] else Path(tempfile.gettempdir())
        tmp_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="mindie_live_stage_", dir=str(tmp_parent)) as stage_dir:
            local_tar = Path(stage_dir) / f"{run_id}.tar.gz"
            source_digest = _build_worktree_tarball(worktree, local_tar)
            artifact_push(target_spec, local_tar, remote_tar, overwrite=True, pool=pool)

        dies_csv = ",".join(str(d) for d in dies)
        host_cmd = _build_remote_execution_command(
            dies_csv=dies_csv,
            remote_tar=remote_tar,
            remote_dir=remote_dir,
            timeout_s=args.timeout,
            marker=args.marker,
            pytest_args=pytest_args,
            container_mode=target_spec.container_mode,
            container=container,
            observed_sku=verified_observed_sku,
            observed_topology=verified_observed_topology,
            remote_report_path=remote_report_in_container,
            source_digest=source_digest,
            lease_id=active_lease_id,
            fence_token=active_fence_token,
            coordination_epoch=active_coord_epoch,
            lease_grant=active_lease_grant,
            fault_isolated=bool(args.fault_isolated),
            fault_lease_id=active_lease_id if args.fault_isolated else "",
            fault_coordination_epoch=active_coord_epoch if args.fault_isolated else "",
        )
        rc, out, err = _run_remote_cmd(
            args.host,
            host_cmd,
            pool=pool,
            timeout_s=args.timeout + 60.0,
            description=f"live_npu pytest dies={dies_csv}",
        )
        if out:
            sys.stdout.write(out)
        if err:
            sys.stderr.write(err)

        report_pull_error: RuntimeError | RemoteError | OSError | None = None
        if args.report_out:
            try:
                local_report = Path(args.report_out).resolve()
                local_report.parent.mkdir(parents=True, exist_ok=True)
                pull_src = remote_report_in_container
                if target_spec.container_mode is ContainerMode.NONE and container:
                    copy_cmd = (
                        f"docker cp {shlex.quote(container + ':' + remote_report_in_container)} "
                        f"{shlex.quote(remote_report_host)}"
                    )
                    cp_rc, _cp_out, cp_err = _run_remote_cmd(
                        args.host,
                        copy_cmd,
                        pool=pool,
                        timeout_s=30.0,
                        description="stage live_npu report from container",
                    )
                    if cp_rc != 0:
                        raise RuntimeError(f"Failed to retrieve live_npu report from container: {cp_err.strip()}")
                    pull_src = remote_report_host
                artifact_pull(target_spec, pull_src, local_report, overwrite=True, pool=pool)
            except TimeoutError:
                raise
            except (RuntimeError, RemoteError, OSError) as exc:
                report_pull_error = exc

        # Always verify leased dies are idle (and healthy for fault-isolated runs) post-run.
        _verify_dies_idle(
            args.host,
            dies,
            pool=pool,
            phase="post",
            check_health=bool(args.fault_isolated),
        )
        post_dies_idle = True
        if report_pull_error is not None:
            raise report_pull_error
        return rc
    finally:
        try:
            try:
                cleanup_paths = [remote_dir, remote_tar]
                if remote_report_host:
                    cleanup_paths.append(remote_report_host)
                cleanup_cmd = "rm -rf " + " ".join(shlex.quote(p) for p in cleanup_paths)
                if target_spec.container_mode is ContainerMode.NONE and container:
                    cleanup_cmd = (
                        f"{cleanup_cmd} && "
                        f"docker exec {shlex.quote(container)} rm -rf {shlex.quote(remote_dir)}"
                    )
                cleanup_rc, _cleanup_out, cleanup_err = _run_remote_cmd(
                    args.host,
                    cleanup_cmd,
                    pool=pool,
                    timeout_s=20.0,
                    description="cleanup remote stage",
                )
                if cleanup_rc != 0:
                    print(
                        f"[live-npu] cleanup warning (rc={cleanup_rc}): {cleanup_err.strip()}",
                        file=sys.stderr,
                    )
            except TimeoutError:
                raise
            except (OSError, RuntimeError, RemoteError) as exc:
                print(f"[live-npu] cleanup warning: {exc}", file=sys.stderr)
        finally:
            if hq is not None and lease is not None and lease.lease_id:
                hq.release(
                    lease.host_alias,
                    lease_id=lease.lease_id,
                    coordination_epoch=lease.coordination_epoch,
                    fence_token=lease.fence_token or None,
                    quiet=True,
                )
                post_status = hq.status(lease.host_alias, active_only=True)
                hygiene = verify_own_lease_hygiene(
                    post_status,
                    lease_id=lease.lease_id,
                    coordination_epoch=lease.coordination_epoch,
                    leased_dies=dies,
                    pre_dies_idle=pre_dies_idle,
                    post_dies_idle=post_dies_idle,
                    pre_other_active_leases=pre_other_active_leases,
                    fault_isolated=bool(args.fault_isolated),
                )
                if args.hygiene_out:
                    h_path = Path(args.hygiene_out).resolve()
                    h_path.parent.mkdir(parents=True, exist_ok=True)
                    h_path.write_text(json.dumps(hygiene, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                print(
                    f"[live-npu] Lease hygiene lease_id={hygiene['lease_id']} "
                    f"epoch={hygiene['coordination_epoch']} released_clean={hygiene['released_clean']} "
                    f"other_active_leases={hygiene['other_active_leases_count']}"
                )
                if not hygiene["released_clean"]:
                    hygiene_rc = 1
            pool.close_all()
            if hygiene_rc != 0:
                raise RuntimeError("Own live-NPU lease did not release cleanly or leased dies remained busy")


if __name__ == "__main__":
    raise SystemExit(main())
