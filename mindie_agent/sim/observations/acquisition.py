# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Acquire fenced profiler resources and read their emitted observation shards."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from mindie_agent.core.json_stream import iter_records
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.defaults import DEFAULT_CLEANUP_GRACE_S

_OPAQUE_HEX_LEN = 12
_COORDINATOR_RPC_TIMEOUT_S = 45
_DEFAULT_LEASE_TTL_S = 600
_SUBGRAPH_RUN_SCHEMA = "mindie-bench-subgraph-run/1"
_VALID_LEASE_OUTCOMES = frozenset({"", "success", "ok"})
_VALID_LEASE_STATUSES = frozenset({"", "ready", "granted", "acquired", "active", "ok"})


def sanitize_public_warning(raw: Any, fallback: str = "receipt_warning") -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    head = re.sub(r"[^a-z0-9_]+", "_", text.split(":", 1)[0].strip().lower()).strip("_")
    code = head if head in {"receipt_warning", "receipt_unconfirmed", "host_queue_lease_acquire_unconfirmed", "host_queue_lease_release_unconfirmed", "release_delayed", "acquire_delayed"} else fallback
    return f"{code}:ref={hashlib.sha256(text.encode('utf-8')).hexdigest()[:_OPAQUE_HEX_LEN]}"


def validate_host_queue_grant(lease_info: Mapping[str, Any] | None, *, required_devices: int, min_ttl_seconds: int) -> tuple[str, int, list[int], int]:
    req_npus, info = int(required_devices), dict(lease_info or {})
    lease_id, fence, raw_devs, ttl = str(info.get("lease_id") or "").strip(), info.get("fence_token"), info.get("devices"), info.get("ttl_seconds")
    if req_npus < 1 or not lease_id or type(fence) is not int or fence <= 0:
        raise ModelingError("host_queue_lease_missing_lease_id_or_positive_fence_token")
    if not isinstance(raw_devs, Sequence) or isinstance(raw_devs, (str, bytes)):
        raise ModelingError("host_queue_lease_missing_granted_devices")
    devs = [int(d) for d in raw_devs if type(d) is int and d >= 0]
    if len(devs) != len(raw_devs) or len(set(devs)) != req_npus:
        raise ModelingError(f"host_queue_lease_device_count_mismatch:expected={req_npus}:granted={devs}")
    if type(ttl) is not int or ttl < max(1, int(min_ttl_seconds)):
        raise ModelingError(f"host_queue_lease_ttl_below_subprocess_plus_grace:ttl={ttl!r}:required={min_ttl_seconds}")
    return lease_id, fence, devs, ttl


def _run_coordinator_lease_cmd(*, action: str, endpoint_alias: str, payload: Mapping[str, Any], timeout_s: int, coordinator_bin: str = "") -> dict[str, Any]:
    exe = coordinator_bin.strip() or shutil.which("mindie-coordinator") or ""
    if not exe:
        raise ModelingError("coordinator_cli_not_found:mindie-coordinator")
    cmd = [exe, "lease", "--action", action, "--alias", endpoint_alias, "--json", json.dumps(dict(payload), sort_keys=True)]
    try:
        done = run_owned(ProcessSpec(tuple(cmd), Deadline.from_timeout(timeout_s)))
    except TimeoutError:
        raise
    except OSError as exc:
        raise ModelingError(f"coordinator_lease_{action}_os_error:{exc}") from exc
    if done.timed_out:
        raise TimeoutError(f"coordinator_lease_{action}_timeout:timeout_s={timeout_s}")
    if done.exit_code != 0 or done.stdout_truncated:
        raise ModelingError(f"coordinator_lease_{action}_failed:rc={done.exit_code}")
    parsed = json.loads(done.stdout or "{}")
    if not isinstance(parsed, Mapping):
        raise ModelingError(f"coordinator_lease_{action}_non_mapping_response")
    return dict(parsed)


@contextmanager
def acquire_coordinator_host_queue_lease(
    endpoint_alias: str, *, npu_count: int = 1, devices: Sequence[int] | None = None,
    ttl_seconds: int = _DEFAULT_LEASE_TTL_S, min_subprocess_timeout_s: int = 0,
    cleanup_grace_s: int = DEFAULT_CLEANUP_GRACE_S, rpc_timeout_s: int = _COORDINATOR_RPC_TIMEOUT_S, coordinator_bin: str = "",
) -> Iterator[dict[str, Any]]:
    alias, req_npus, eff_ttl = endpoint_alias.strip(), int(npu_count), int(ttl_seconds)
    min_req = int(min_subprocess_timeout_s) + int(cleanup_grace_s) if int(min_subprocess_timeout_s) > 0 else 1
    if not alias or req_npus < 1 or eff_ttl < min_req:
        raise ModelingError(f"host_queue_lease_invalid_request:npu={req_npus}:ttl={eff_ttl}:min={min_req}")
    req_pl = {"npu_count": req_npus, "ttl_seconds": eff_ttl, "purpose": "mindie-sim-onboarding", **({"devices": [int(d) for d in devices]} if devices else {})}
    acq = _run_coordinator_lease_cmd(action="acquire", endpoint_alias=alias, payload=req_pl, timeout_s=int(rpc_timeout_s), coordinator_bin=coordinator_bin)
    data = acq.get("data") if isinstance(acq.get("data"), Mapping) else acq
    lease_id, fence = str(data.get("lease_id") or "").strip(), data.get("fence_token")
    warn = acq.get("receipt_warning") or data.get("receipt_warning")
    unconf = bool(acq.get("receipt_unconfirmed") or data.get("receipt_unconfirmed") or warn)
    rec: dict[str, Any] = {"lease_mode": "coordinator_host_queue", "lease_id": lease_id, "fence_token": fence if type(fence) is int else 0, "devices": [], "ttl_seconds": eff_ttl, "receipt_unconfirmed": unconf, "receipt_warning": sanitize_public_warning(warn or "host_queue_lease_acquire_unconfirmed") if unconf else ""}
    try:
        if str(acq.get("outcome") or "").lower() not in _VALID_LEASE_OUTCOMES or str(acq.get("status") or "").lower() not in _VALID_LEASE_STATUSES:
            raise ModelingError("host_queue_lease_acquire_rejected")
        _, _, rec["devices"], rec["ttl_seconds"] = validate_host_queue_grant({**dict(data), "lease_id": lease_id, "fence_token": fence, "ttl_seconds": data.get("ttl_seconds", eff_ttl)}, required_devices=req_npus, min_ttl_seconds=min_req)
        yield rec
    finally:
        if lease_id and type(fence) is int and fence > 0:
            try:
                _run_coordinator_lease_cmd(action="release", endpoint_alias=alias, payload={"lease_id": lease_id, "fence_token": fence}, timeout_s=int(rpc_timeout_s), coordinator_bin=coordinator_bin)
            except TimeoutError:
                raise
            except (ModelingError, OSError) as exc:
                rec["receipt_unconfirmed"], rec["receipt_warning"] = True, sanitize_public_warning(f"host_queue_lease_release_unconfirmed:{exc}")


def plan_required_ranks(plan_doc: Mapping[str, Any], declared_ranks: int) -> int:
    req = max(declared_ranks, int(plan_doc.get("world_size") or 1))
    for case in (plan_doc.get("cases") or ()):
        if not isinstance(case, Mapping):
            continue
        ck = case.get("canonical_key") if isinstance(case.get("canonical_key"), Mapping) else {}
        for grp in (case.get("group_ranks"), ck.get("ordered_rank_placement"), *(nd.get("group_ranks") for nd in (case.get("nodes") or ()) if isinstance(nd, Mapping))):
            if isinstance(grp, Sequence) and not isinstance(grp, (str, bytes)) and grp:
                req = max(req, max(int(r) for r in grp) + 1, len(grp))
    return req


def _read_observation_shard(path: Path) -> Iterator[Mapping[str, Any]]:
    with path.open("rb") as stream:
        for record in iter_records(stream):
            yield json.loads(record)


def collect_rank_outputs(tmp: Path, out_f: Path, obs_f: Path, world: int, cdir: Path | None = None) -> list[Mapping[str, Any]]:
    raw: list[Mapping[str, Any]] = []
    mf_path = (out_f if out_f.is_file() else (cdir / "campaign_manifest.json")) if cdir is not None else None
    if cdir is not None and mf_path is not None and mf_path.is_file():
        doc = json.loads(mf_path.read_text(encoding="utf-8"))
        if isinstance(doc, Mapping) and str(doc.get("schema") or "") == "mindie-bench-campaign/1":
            from mindie_agent.sim.observations.campaign_reconcile import verify_campaign_integrity
            bucket = cdir / "buckets" / str(doc.get("env_fingerprint_id", ""))
            base = bucket if bucket.is_dir() else cdir
            if not base.resolve().is_relative_to(cdir.resolve()):
                raise ModelingError("campaign_bucket_path_escape")
            camp = verify_campaign_integrity(doc, base_dir=base)
            shards = (shard.path for shard in camp.run_shards) if camp.run_shards else (camp.observations_jsonl,)
            for rel in shards:
                raw.extend(_read_observation_shard(base / rel))
            if raw:
                return raw
    for rk in range(world):
        rk_obs, rk_out = (tmp / f"obs.rank{rk}.jsonl" if world > 1 else obs_f), (Path(f"{out_f}.rank{rk}.json") if world > 1 else out_f)
        if rk_obs.is_file():
            raw.extend(_read_observation_shard(rk_obs))
        if rk_out.is_file():
            doc = json.loads(rk_out.read_text(encoding="utf-8"))
            raw.extend({**dict(r), "schema": _SUBGRAPH_RUN_SCHEMA, "record_type": "receipt", "run_id": doc.get("run_id", ""), "rank": rk} for r in (doc.get("records") or ()) if isinstance(r, Mapping))
    return raw
