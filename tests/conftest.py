# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Global test isolation & control-plane invariant guards (Wave 0 baseline)."""

from __future__ import annotations

import json
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from mindie_agent.contracts.ascend_smi import parse_npu_smi_info, parse_npu_smi_topology
from mindie_agent.contracts.kernel import resolve_scaffold_sku
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.install._ssot_compiled import HOST_PROFILES

LIVE_NPU_MAX_CASE_TIMEOUT_S: float = 90.0

DEFAULT_TIER_TIMEOUT_S: dict[str, float] = {
    "live_npu": 85.0,
    "live_host": 120.0,
    "archive_integration": 90.0,
    "subgraph_guards": 45.0,
    "perf_heavy": 60.0,
    "tier0": 15.0,
    "default": 30.0,
}
_CASE_TIMEOUT_ENV = pytest.StashKey[str]()
_CASE_TIMEOUT_STATE = pytest.StashKey[dict[str, Any]]()
_LIVE_NPU_COLLECT_RECORDS = pytest.StashKey[dict[str, Any]]()
_LIVE_NPU_REPORT_RECORDS = pytest.StashKey[dict[str, dict[str, Any]]]()
_LIVE_NPU_CASE_EVIDENCE = pytest.StashKey[dict[str, dict[str, Any]]]()
_FAULT_ISOLATED_NODEIDS = pytest.StashKey[frozenset[str]]()
_LIVE_NPU_EVIDENCE_CONFIG_ATTR = "_mindie_live_npu_case_evidence"
_FAULT_ISOLATED_CONFIG_ATTR = "_mindie_fault_isolated_nodeids"
_XDIST_AGGREGATOR_CONFIG_ATTR = "_mindie_live_npu_xdist_aggregator"
_XDIST_RUN_UID_CONFIG_ATTR = "_mindie_live_npu_run_uid"
_LIVE_NPU_REPORT_WRITTEN_ATTR = "_mindie_live_npu_report_written"
_LIVE_NPU_COLLECT_WRITTEN_ATTR = "_mindie_live_npu_collect_written"
_ACTIVE_REPORT_CONFIGS: list[pytest.Config] = []
FAULT_ISOLATION_SKIP_PREFIX = "FAULT_ISOLATION_LEASE_REQUIRED:"
_ACTIVE_GRANT_STATES: frozenset[str] = frozenset({"active", "acquired", "running"})
_LIVE_LEASE_ENV_KEYS: frozenset[str] = frozenset(
    {
        "MINDIE_ACTIVE_LEASE_JSON",
        "MINDIE_FAULT_ISOLATION_LEASE_JSON",
        "MINDIE_FAULT_ISOLATION_LEASE_FILE",
        "MINDIE_LEASE_RECEIPT",
        "MINDIE_LEASE_ID",
        "MINDIE_FENCE_TOKEN",
        "MINDIE_COORDINATION_EPOCH",
        "MINDIE_ALLOWED_PHY_IDS",
        "MINDIE_TARGET_HOST",
        "MINDIE_TARGET_CONTAINER",
    }
)
_HOST_CONFIG_ENV_KEYS = frozenset(
    key for profile in HOST_PROFILES.values() for key in profile["config_env_vars"]
)
_ISOLATED_ENV_PREFIXES = ("XDG_", "MINDIE_", "REMOTE_DEV_")
_ISOLATED_HOST_HARDWARE_ENV_KEYS = frozenset({"ASCEND_SOC_VERSION", "SOC_VERSION"})
_PBT_CONTROL_KEYS = frozenset({"MINDIE_PBT_SEED", "MINDIE_PBT_EXAMPLES"})
ISOLATED_ENV_KEYS: tuple[str, ...] = (
    "HOME",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_CACHE_HOME",
    "MINDIE_CONFIG_HOME",
    "MINDIE_DATA_HOME",
    "MINDIE_DIAGNOSTICS_ROOT",
    "REMOTE_DEV_AUTH_DIR",
    "UV_CACHE_DIR",
    "TMPDIR",
)


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("mindie-timeout", "per-case performance regression timeout guard")
    group.addoption(
        "--case-timeout",
        action="store",
        type=float,
        default=None,
        help="Override default per-case wall-clock timeout in seconds (0 disables).",
    )
    group.addoption(
        "--no-case-timeout",
        action="store_true",
        default=False,
        help="Disable per-case wall-clock timeout enforcement.",
    )
    # xdist workers parse options before nested conftests are discovered for tests/.
    group = parser.getgroup("perf-regression")
    group.addoption("--perf-events", type=Path, help="Write structured per-test performance events.")
    group.addoption("--strict-cli-budget", action="store_true", default=True,
                    help="Enforce the 150 ms CLI gates (always enabled).")
    group = parser.getgroup("sharding")
    group.addoption(
        "--shard-index", action="store", type=int, default=0,
        help="0-based shard index for deterministic CI sharding (default: 0)",
    )
    group.addoption(
        "--num-shards", action="store", type=int, default=1,
        help="Total number of deterministic CI shards (default: 1)",
    )
    camp = parser.getgroup("campaign")
    camp.addoption(
        "--campaign-manifest", action="append", default=[],
        help="Path(s) to mindie-bench-campaign/1 JSON manifest(s) to reconcile",
    )
    camp.addoption(
        "--campaign-dir", action="append", default=[],
        help="Directory(ies) recursively searched for campaign_manifest.json / *.campaign.json",
    )
    camp.addoption(
        "--campaign-sku", action="store", default=None,
        help="Optional SKU filter for dynamically mounted campaigns",
    )
    camp.addoption(
        "--campaign-cann-version", action="store", default=None,
        help="Optional CANN version filter for dynamically mounted campaigns",
    )
    camp.addoption(
        "--campaign-va-commit", action="store", default=None,
        help="Optional vllm-ascend commit prefix filter for dynamically mounted campaigns",
    )
    matrix_grp = parser.getgroup("live-npu-matrix", "live_npu surface matrix collection and reporting")
    matrix_grp.addoption(
        "--live-npu-collect-out",
        action="store",
        type=Path,
        default=None,
        help="Write real pytest --collect-only nodeid, marker, and timeout inventory JSON.",
    )
    matrix_grp.addoption(
        "--live-npu-report",
        action="store",
        type=Path,
        default=None,
        help="Write 3-phase (setup/call/teardown) strict live_npu execution report JSON.",
    )


def _load_matrix_fault_isolated_nodeids() -> frozenset[str]:
    """Load fault_isolated node IDs declared in tests/live_npu_surface_matrix.json when present."""
    matrix_path = Path(__file__).resolve().parent / "live_npu_surface_matrix.json"
    if not matrix_path.is_file():
        return frozenset()
    doc = json.loads(matrix_path.read_text(encoding="utf-8"))
    cells = doc.get("cells")
    if not isinstance(cells, list):
        return frozenset()
    out: set[str] = set()
    for cell in cells:
        if not isinstance(cell, Mapping):
            continue
        res_req = cell.get("resource_requirements")
        is_fi = str(cell.get("execution_mode", "")) == "fault_isolated" or (
            isinstance(res_req, Mapping) and bool(res_req.get("fault_isolated"))
        )
        if not is_fi:
            continue
        node_ids = cell.get("node_ids")
        if isinstance(node_ids, list):
            for nid in node_ids:
                nid_s = str(nid).strip().replace("\\", "/")
                if nid_s:
                    out.add(nid_s)
    return frozenset(out)


def _parse_iso_utc(raw: Any, *, field_name: str) -> datetime:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{field_name} must be a non-empty ISO-8601 timestamp with timezone")
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        raise ValueError(f"{field_name} must include timezone offset")
    return dt.astimezone(UTC)


def _parse_visible_die_ids(raw_values: Sequence[str] | None) -> tuple[int, ...]:
    if not raw_values:
        return ()
    out: list[int] = []
    for raw in raw_values:
        tok = str(raw).strip()
        if not tok:
            continue
        if not tok.isdigit():
            raise ValueError(f"invalid visible device token {tok!r}")
        out.append(int(tok))
    if len(out) != len(set(out)):
        raise ValueError(f"duplicate visible device IDs: {out!r}")
    return tuple(out)


def validate_coordinator_lease_grant(
    raw_grant: Mapping[str, Any] | str | None,
    *,
    require_fault_isolated: bool = False,
    visible_devices: Sequence[str] | None = None,
    now: datetime | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Strictly validate a coordinator lease grant JSON object without synthesizing missing authority."""
    if raw_grant is None:
        return None, "missing coordinator lease grant JSON"
    doc: Any
    if isinstance(raw_grant, str):
        cleaned = raw_grant.strip().lstrip("\ufeff")
        if not cleaned:
            return None, "empty coordinator lease grant JSON"
        try:
            doc = json.loads(cleaned)
        except ValueError as exc:
            return None, f"malformed coordinator lease grant JSON: {exc}"
    else:
        doc = raw_grant
    if not isinstance(doc, Mapping):
        return None, "coordinator lease grant must be a JSON object"
    if doc.get("receipt_unconfirmed") is True:
        return None, "coordinator lease grant is unconfirmed"
    if doc.get("resources_released") is True or doc.get("released") is True:
        return None, "coordinator lease grant resources were already released"

    raw_state = doc.get("state")
    state = "active" if raw_state is None else str(raw_state).strip().lower()
    if state not in _ACTIVE_GRANT_STATES:
        return None, f"coordinator lease grant state is {raw_state!r}, expected active"

    raw_lid = doc.get("lease_id")
    if not isinstance(raw_lid, str) or not raw_lid.strip():
        return None, "coordinator lease grant missing non-empty lease_id"
    lease_id = raw_lid.strip()

    raw_epoch = doc.get("coordination_epoch")
    if isinstance(raw_epoch, bool) or raw_epoch is None:
        return None, "coordinator lease grant missing valid coordination_epoch"
    if isinstance(raw_epoch, int):
        if raw_epoch < 0:
            return None, f"coordinator lease grant negative coordination_epoch: {raw_epoch}"
        coord_epoch = str(raw_epoch)
    elif isinstance(raw_epoch, str) and raw_epoch.strip():
        coord_epoch = raw_epoch.strip()
    else:
        return None, f"coordinator lease grant invalid coordination_epoch: {raw_epoch!r}"

    raw_fence = doc.get("fence_token")
    if isinstance(raw_fence, bool) or not isinstance(raw_fence, int) or raw_fence <= 0:
        return None, f"coordinator lease grant requires positive int fence_token, got {raw_fence!r}"
    fence_token = int(raw_fence)

    raw_devs = doc.get("devices")
    raw_allowed = doc.get("allowed_phy_ids")
    if raw_devs is None and raw_allowed is None:
        return None, "coordinator lease grant missing devices / allowed_phy_ids"
    chosen_devs = raw_devs if raw_devs is not None else raw_allowed
    if not isinstance(chosen_devs, (list, tuple)) or not chosen_devs:
        return None, f"coordinator lease grant requires non-empty devices list, got {chosen_devs!r}"
    devices: list[int] = []
    for d in chosen_devs:
        if isinstance(d, bool) or not isinstance(d, int) or d < 0:
            return None, f"coordinator lease grant device must be non-negative int, got {d!r}"
        devices.append(int(d))
    if len(devices) != len(set(devices)):
        return None, f"coordinator lease grant has duplicate devices: {devices!r}"
    if raw_devs is not None and raw_allowed is not None and (
        not isinstance(raw_allowed, (list, tuple)) or list(raw_allowed) != devices
    ):
        return None, f"coordinator lease grant devices={devices!r} != allowed_phy_ids={raw_allowed!r}"

    try:
        exp_dt = _parse_iso_utc(doc.get("expires_at"), field_name="expires_at")
    except ValueError as exc:
        return None, f"coordinator lease grant invalid expires_at: {exc}"
    now_utc = datetime.now(UTC) if now is None else now.astimezone(UTC)
    if exp_dt <= now_utc:
        return None, f"coordinator lease grant expired at {doc.get('expires_at')!r}"

    raw_mode = doc.get("mode")
    if not isinstance(raw_mode, str) or not raw_mode.strip():
        return None, "coordinator lease grant missing non-empty mode"
    mode = raw_mode.strip().lower()

    fi_raw = doc.get("fault_isolated")
    if fi_raw is not None and type(fi_raw) is not bool:
        return None, f"coordinator lease grant fault_isolated must be bool, got {fi_raw!r}"
    fault_isolated = bool(fi_raw) if fi_raw is not None else False

    if require_fault_isolated:
        if not fault_isolated:
            return None, "fault-isolated execution requires coordinator grant with fault_isolated=True"
        if mode != "exclusive":
            return None, f"fault-isolated execution requires mode='exclusive', got {mode!r}"

    if visible_devices:
        try:
            vis_ids = _parse_visible_die_ids(visible_devices)
        except ValueError as exc:
            return None, str(exc)
        if vis_ids and not set(vis_ids).issubset(set(devices)):
            return (
                None,
                f"visible devices {list(vis_ids)} exceed coordinator lease grant devices {devices}",
            )

    normalized: dict[str, Any] = {
        "schema_version": "mindie-lease-receipt/1",
        "lease_id": lease_id,
        "coordination_epoch": coord_epoch,
        "fence_token": fence_token,
        "devices": list(devices),
        "allowed_phy_ids": list(devices),
        "ascend_rt_visible_devices": ",".join(str(d) for d in devices),
        "expires_at": exp_dt.isoformat().replace("+00:00", "Z"),
        "mode": mode,
        "state": state,
        "fault_isolated": fault_isolated,
        "resources_released": False,
        "receipt_unconfirmed": False,
    }
    for opt_key in ("host_alias", "host", "container", "owner"):
        if opt_key in doc and doc[opt_key] is not None:
            normalized[opt_key] = doc[opt_key]
    return normalized, ""


def _read_grant_source(raw_val: str, *, is_json_only: bool) -> tuple[str | None, str]:
    cleaned = raw_val.strip()
    if not cleaned:
        return None, "empty lease grant value"
    if is_json_only or cleaned.startswith("{"):
        return cleaned, ""
    p = Path(cleaned)
    try:
        return p.read_text(encoding="utf-8-sig"), ""
    except TimeoutError:
        raise
    except OSError as exc:
        return None, f"failed to read lease grant file {cleaned!r}: {exc}"


def resolve_active_coordinator_grant(
    env: Mapping[str, str] | None = None,
    *,
    require_fault_isolated: bool = False,
    now: datetime | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Resolve and strictly validate the active coordinator lease grant from environment."""
    source = os.environ if env is None else env
    visible_raw = source.get("ASCEND_RT_VISIBLE_DEVICES", "").strip() or source.get("MINDIE_ALLOWED_PHY_IDS", "").strip()
    visible_dies = [d.strip() for d in visible_raw.split(",") if d.strip()] if visible_raw else []

    if require_fault_isolated:
        flag = source.get("MINDIE_LIVE_NPU_FAULT_ISOLATED", "").strip()
        if flag != "1":
            return (
                None,
                "fault-isolated live_npu test requires run_live_npu_pytest.py --fault-isolated "
                "(MINDIE_LIVE_NPU_FAULT_ISOLATED=1).",
            )
        candidates: tuple[tuple[str, bool], ...] = (
            ("MINDIE_FAULT_ISOLATION_LEASE_JSON", True),
            ("MINDIE_FAULT_ISOLATION_LEASE_FILE", False),
            ("MINDIE_ACTIVE_LEASE_JSON", True),
            ("MINDIE_LEASE_RECEIPT", False),
        )
    else:
        candidates = (
            ("MINDIE_ACTIVE_LEASE_JSON", True),
            ("MINDIE_FAULT_ISOLATION_LEASE_JSON", True),
            ("MINDIE_LEASE_RECEIPT", False),
            ("MINDIE_FAULT_ISOLATION_LEASE_FILE", False),
        )

    last_err = ""
    for env_key, is_json_only in candidates:
        raw_val = source.get(env_key, "").strip()
        if not raw_val:
            continue
        raw_text, read_err = _read_grant_source(raw_val, is_json_only=is_json_only)
        if raw_text is None:
            last_err = f"{env_key}: {read_err}"
            if require_fault_isolated:
                return None, last_err
            continue
        grant, val_err = validate_coordinator_lease_grant(
            raw_text,
            require_fault_isolated=require_fault_isolated,
            visible_devices=visible_dies,
            now=now,
        )
        if grant is not None:
            return grant, ""
        last_err = f"{env_key}: {val_err}"
        if require_fault_isolated:
            return None, last_err

    if last_err:
        return None, last_err
    return (
        None,
        "missing complete validated coordinator lease grant JSON "
        "(MINDIE_FAULT_ISOLATION_LEASE_JSON / MINDIE_ACTIVE_LEASE_JSON); bare lease IDs are rejected.",
    )


def has_verified_fault_isolation_lease(
    env: Mapping[str, str] | None = None,
    *,
    now: datetime | None = None,
) -> tuple[bool, str]:
    """Check whether this pytest process holds a complete verified coordinator fault-isolation grant."""
    grant, err = resolve_active_coordinator_grant(env, require_fault_isolated=True, now=now)
    if grant is None:
        return False, f"{FAULT_ISOLATION_SKIP_PREFIX} {err}"
    return True, ""


def _get_live_npu_case_evidence_map(config: pytest.Config) -> dict[str, dict[str, Any]]:
    """Return the shared per-session evidence map independent of conftest vs tests.conftest import identity."""
    ev_map = getattr(config, _LIVE_NPU_EVIDENCE_CONFIG_ATTR, None)
    if isinstance(ev_map, dict):
        return ev_map
    ev_map = {}
    setattr(config, _LIVE_NPU_EVIDENCE_CONFIG_ATTR, ev_map)
    return ev_map


def _get_fault_isolated_nodeids(config: pytest.Config) -> frozenset[str]:
    """Return matrix-declared fault-isolated node IDs independent of conftest module identity."""
    declared = getattr(config, _FAULT_ISOLATED_CONFIG_ATTR, None)
    if isinstance(declared, frozenset):
        return declared
    declared = _load_matrix_fault_isolated_nodeids()
    setattr(config, _FAULT_ISOLATED_CONFIG_ATTR, declared)
    return declared


def is_fault_isolated_item(item: pytest.Item) -> bool:
    """Return True if a pytest item requires an isolated fault-injection lease."""
    if item.get_closest_marker("fault_isolated") is not None:
        return True
    declared = _get_fault_isolated_nodeids(item.config)
    if not declared:
        return False
    norm = item.nodeid.replace("\\", "/")
    base = norm.split("[", 1)[0]
    return norm in declared or base in declared


def record_live_npu_case_evidence(
    request: pytest.FixtureRequest,
    *,
    execution_mode: str = "",
    backend: str = "",
    graph_captured: bool | None = None,
    cli_invoked: bool | None = None,
) -> None:
    """Attach observed runtime execution evidence (e.g. graph capture, backend, CLI) to the live_npu report."""
    evidence_map = _get_live_npu_case_evidence_map(request.config)
    nodeid = request.node.nodeid.replace("\\", "/")
    entry = evidence_map.setdefault(nodeid, {})
    if execution_mode:
        mode_s = str(execution_mode).strip()
        if mode_s:
            entry["execution_mode_observed"] = mode_s
            modes = list(entry.get("execution_modes_observed") or [])
            if mode_s not in modes:
                modes.append(mode_s)
            entry["execution_modes_observed"] = sorted(modes)
    if backend:
        backend_s = str(backend).strip()
        if backend_s:
            entry["backend_observed"] = backend_s
            backends = list(entry.get("backends_observed") or [])
            if backend_s not in backends:
                backends.append(backend_s)
            entry["backends_observed"] = sorted(backends)
    # Once False is observed (eager fallback), never overwrite it back to True.
    if graph_captured is not None and entry.get("graph_captured") is not False:
        entry["graph_captured"] = bool(graph_captured)
    if cli_invoked is not None and entry.get("cli_invoked") is not True:
        entry["cli_invoked"] = bool(cli_invoked)


def _classify_observed_pair_links(links: Sequence[str], *, die_count: int) -> str:
    if die_count <= 0:
        return ""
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


def observe_local_live_npu_identity(
    visible_dies: Sequence[str],
    *,
    smi_info_text: str | None = None,
    smi_topo_text: str | None = None,
    env_sku: str = "",
    env_topo: str = "",
    live_flag: bool = False,
) -> tuple[str, str, str]:
    """Observe exact SKU and allocated-pair topology from npu-smi without trusting user overrides.

    When ``smi_info_text`` is supplied (or queried locally from ``npu-smi``), hardware observation is
    authoritative and ``env_sku`` / ``env_topo`` can NEVER override it.
    """
    dies: list[int] = []
    for raw in visible_dies:
        tok = str(raw).strip()
        if tok.isdigit():
            dies.append(int(tok))
        elif tok:
            dies = []
            break
    unique_dies = tuple(dies)
    if len(unique_dies) != len(set(unique_dies)):
        return "", "", "invalid_visible_devices"

    if smi_info_text is not None:
        if not unique_dies:
            return "", "", "local_npu_smi_missing_dies"
        parsed = parse_npu_smi_info(smi_info_text)
        by_phy = {dev.phy_id: dev for dev in parsed.devices}
        if any(d not in by_phy for d in unique_dies):
            return "", "", "local_npu_smi_missing_allocated_die"
        skus: set[str] = set()
        for d in unique_dies:
            soc = by_phy[d].soc_name
            if not soc:
                return "", "", "local_npu_smi_empty_soc"
            try:
                skus.add(resolve_scaffold_sku(soc))
            except ValueError:
                return "", "", "local_npu_smi_unknown_soc"
        if len(skus) != 1:
            return "", "", "local_npu_smi_heterogeneous_sku"
        obs_sku = next(iter(skus))
        if len(unique_dies) == 1:
            return obs_sku, "1die", "local_npu_smi"
        topo_rows = parse_npu_smi_topology(smi_topo_text or "") if (smi_topo_text or "").strip() else ()
        if not topo_rows:
            return obs_sku, "unknown", "local_npu_smi"
        id_kind = topo_rows[0].id_kind
        idx_by_id = {row.device_id: idx for idx, row in enumerate(topo_rows)}
        row_indices: list[int] = []
        for d in unique_dies:
            lookup_id = d if id_kind == "Phy-ID" else by_phy[d].npu_id
            if lookup_id not in idx_by_id:
                return obs_sku, "unknown", "local_npu_smi"
            row_indices.append(idx_by_id[lookup_id])
        pair_links: list[str] = []
        for i in range(len(unique_dies)):
            for j in range(i + 1, len(unique_dies)):
                ia, ib = row_indices[i], row_indices[j]
                if ia == ib or ib >= len(topo_rows[ia].links) or ia >= len(topo_rows[ib].links):
                    return obs_sku, "unknown", "local_npu_smi"
                lab = topo_rows[ia].links[ib].upper()
                lba = topo_rows[ib].links[ia].upper()
                if lab != lba:
                    return obs_sku, "unknown", "local_npu_smi"
                pair_links.extend((lab, lba))
        obs_topo = _classify_observed_pair_links(pair_links, die_count=len(unique_dies))
        return obs_sku, obs_topo, "local_npu_smi"

    # R2-18: Never trust unanchored runner_env fallback for hardware identity; treat as unknown!
    has_env_hints = bool(env_sku.strip() or env_topo.strip())
    if live_flag and not unique_dies:
        return "", "unknown", "unverified_missing_devices"
    if live_flag:
        source = "unverified_runner_env" if has_env_hints else "none"
        return "", "unknown", source
    source = "unverified_runner_env" if has_env_hints else "none"
    return "", "", source


def _query_local_npu_smi(die_count: int) -> tuple[str | None, str | None]:
    """Query local npu-smi info (and topo when die_count >= 2) if npu-smi binary is present."""
    if shutil.which("npu-smi") is None:
        return None, None
    try:
        info_res = run_owned(
            ProcessSpec(argv=("npu-smi", "info"), deadline=Deadline.from_timeout(10.0))
        )
    except TimeoutError:
        raise
    except OSError:
        return None, None
    if info_res.exit_code != 0:
        return None, None
    info_text = info_res.stdout.decode("utf-8", errors="replace")
    topo_text: str | None = ""
    if die_count >= 2:
        try:
            topo_res = run_owned(
                ProcessSpec(argv=("npu-smi", "info", "-t", "topo"), deadline=Deadline.from_timeout(10.0))
            )
        except TimeoutError:
            raise
        except OSError:
            topo_text = ""
        else:
            topo_text = topo_res.stdout.decode("utf-8", errors="replace") if topo_res.exit_code == 0 else ""
    return info_text, topo_text


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write canonical UTF-8 JSON to disk via unique sibling tmp + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _xdist_worker_id(config: pytest.Config) -> str | None:
    """Return active xdist worker ID iff THIS pytest process is an actual xdist worker.

    Uses `config.workerinput` (set by pytest-xdist exclusively in worker processes) instead of
    `os.environ['PYTEST_XDIST_WORKER']`, so nested subprocess pytest invocations launched from
    inside an outer `pytest -n N` worker are never misclassified as xdist workers.
    """
    workerinput = getattr(config, "workerinput", None)
    if isinstance(workerinput, Mapping) and workerinput.get("workerid"):
        return str(workerinput["workerid"]).strip() or None
    return None


def _xdist_worker_count(config: pytest.Config) -> int | None:
    workerinput = getattr(config, "workerinput", None)
    if isinstance(workerinput, Mapping) and workerinput.get("workercount") is not None:
        try:
            return int(workerinput["workercount"])
        except (TypeError, ValueError):
            return None
    return None


def _xdist_run_uid(config: pytest.Config) -> str:
    workerinput = getattr(config, "workerinput", None)
    if isinstance(workerinput, Mapping) and workerinput.get("testrunuid"):
        return str(workerinput["testrunuid"]).strip()
    existing = getattr(config, _XDIST_RUN_UID_CONFIG_ATTR, None)
    if isinstance(existing, str) and existing:
        return existing
    fresh = uuid.uuid4().hex[:12]
    setattr(config, _XDIST_RUN_UID_CONFIG_ATTR, fresh)
    return fresh


def _is_xdist_controller(config: pytest.Config) -> bool:
    if _xdist_worker_id(config) is not None:
        return False
    if config.getoption("--collect-only", default=False):
        return False
    numproc = config.getoption("numprocesses", default=None)
    if numproc is None or numproc == 0:
        return False
    return config.pluginmanager.hasplugin("xdist") or config.pluginmanager.hasplugin("dsession")


def _xdist_shard_path(out_path: Path, *, kind: str, run_uid: str, worker_id: str) -> Path:
    shard_dir = out_path.parent / f".{out_path.name}.xdist_shards.{run_uid}"
    return shard_dir / f"{kind}.{worker_id}.json"


class _XdistLiveNpuAggregator:
    """Controller-only xdist plugin collecting worker collection/execution shards without overwrites."""

    def __init__(self, config: pytest.Config) -> None:
        self.config = config
        self.expected_workers: set[str] = set()
        self.seen_down_workers: set[str] = set()
        self.duplicate_down_workers: list[str] = []
        self.worker_errors: dict[str, str] = {}
        self.worker_reports: list[dict[str, Any]] = []
        self.worker_collections: list[dict[str, Any]] = []
        self.shard_dirs: set[Path] = set()

    def pytest_configure_node(self, node: Any) -> None:
        wid = str(node.gateway.id)
        self.expected_workers.add(wid)

    def pytest_testnodedown(self, node: Any, error: Any) -> None:
        wid = str(node.gateway.id)
        if wid in self.seen_down_workers:
            self.duplicate_down_workers.append(wid)
        else:
            self.seen_down_workers.add(wid)
        if error is not None:
            self.worker_errors[wid] = str(error)
        wout = getattr(node, "workeroutput", None)
        if isinstance(wout, Mapping):
            rep = wout.get("_mindie_live_npu_report")
            if isinstance(rep, Mapping):
                self.worker_reports.append(dict(rep))
            col = wout.get("_mindie_live_npu_collect")
            if isinstance(col, Mapping):
                self.worker_collections.append(dict(col))
            sdirs = wout.get("_mindie_live_npu_shard_dirs")
            if isinstance(sdirs, list):
                for sdir in sdirs:
                    if isinstance(sdir, str) and sdir:
                        self.shard_dirs.add(Path(sdir))


def _resolve_expected_xdist_workers(
    shards: Sequence[Mapping[str, Any]],
    expected_workers: Sequence[str] | None,
) -> set[str] | None:
    if expected_workers is not None:
        return {str(w).strip() for w in expected_workers if str(w).strip()}
    counts: set[int] = set()
    for shard in shards:
        wc = shard.get("workercount")
        if isinstance(wc, int) and not isinstance(wc, bool) and wc > 0:
            counts.add(wc)
    if len(counts) > 1:
        raise ValueError(f"inconsistent xdist workercount across shards: {sorted(counts)}")
    if len(counts) == 1:
        n = next(iter(counts))
        return {f"gw{i}" for i in range(n)}
    return None


def merge_xdist_worker_collections(
    worker_collections: Sequence[Mapping[str, Any]],
    *,
    expected_workers: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Atomically merge xdist worker collection payloads, rejecting missing/duplicate/divergent workers."""
    if not worker_collections:
        raise ValueError("cannot merge empty xdist worker_collections")
    seen_workers: set[str] = set()
    merged_items: dict[str, dict[str, Any]] = {}
    baseline_keys: set[str] | None = None
    merged_dups: set[str] = set()
    ref_default_to: Any = None
    ref_max_to: Any = None

    for idx, shard in enumerate(worker_collections):
        wid = str(shard.get("worker_id", "")).strip()
        if not wid:
            raise ValueError(f"xdist collection shard[{idx}] missing non-empty worker_id")
        if wid in seen_workers:
            raise ValueError(f"duplicate xdist worker collection from {wid!r}")
        seen_workers.add(wid)
        items = shard.get("items")
        if not isinstance(items, Mapping):
            raise ValueError(f"xdist collection shard {wid!r} missing items mapping")
        total_declared = shard.get("total_collected")
        if type(total_declared) is not int or total_declared != len(items):
            raise ValueError(
                f"xdist collection shard {wid!r} count mismatch: total_collected={total_declared!r} != len(items)={len(items)}"
            )
        shard_keys = {str(k) for k in items}
        if baseline_keys is None:
            baseline_keys = shard_keys
            ref_default_to = shard.get("default_live_npu_timeout_s", DEFAULT_TIER_TIMEOUT_S["live_npu"])
            ref_max_to = shard.get("live_npu_max_case_timeout_s", LIVE_NPU_MAX_CASE_TIMEOUT_S)
            for k, v in items.items():
                merged_items[str(k)] = dict(v)
        elif shard_keys != baseline_keys:
            only_a = sorted(baseline_keys - shard_keys)[:5]
            only_b = sorted(shard_keys - baseline_keys)[:5]
            raise ValueError(
                f"divergent xdist collection across workers ({wid!r}): missing={only_a}, extra={only_b}"
            )
        dups = shard.get("duplicate_nodeids")
        if isinstance(dups, list):
            merged_dups.update(str(d) for d in dups)

    expected_set = _resolve_expected_xdist_workers(worker_collections, expected_workers)
    if expected_set is not None:
        missing = sorted(expected_set - seen_workers)
        unexpected = sorted(seen_workers - expected_set)
        if missing:
            raise ValueError(f"missing xdist worker collection(s): {missing}")
        if unexpected:
            raise ValueError(f"unexpected xdist worker collection(s): {unexpected}")

    return {
        "schema": "mindie-live-npu-collect/1",
        "default_live_npu_timeout_s": ref_default_to,
        "live_npu_max_case_timeout_s": ref_max_to,
        "total_collected": len(merged_items),
        "duplicate_nodeids": sorted(merged_dups),
        "items": merged_items,
        "xdist": {
            "mode": "controller_merged",
            "worker_count": len(seen_workers),
            "workers": sorted(seen_workers),
        },
    }


def merge_xdist_worker_reports(
    worker_reports: Sequence[Mapping[str, Any]],
    *,
    expected_workers: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Atomically merge xdist worker execution reports, rejecting missing/duplicate workers or duplicate cases."""
    if not worker_reports:
        raise ValueError("cannot merge empty xdist worker_reports")
    seen_workers: set[str] = set()
    merged_cases: dict[str, dict[str, Any]] = {}
    case_owner_worker: dict[str, str] = {}
    merged_collected: set[str] = set()
    merged_dups: set[str] = set()
    per_worker_counts: dict[str, int] = {}
    max_exitstatus = 0
    ref_env: dict[str, Any] | None = None
    env_consistency_keys = (
        "observed_sku",
        "observed_topology",
        "identity_observation_source",
        "mindie_live_npu",
        "source_digest",
        "lease_id",
        "coordination_epoch",
        "fault_isolated",
        "fault_isolation_lease_id",
        "fault_isolation_coordination_epoch",
    )

    for idx, shard in enumerate(worker_reports):
        wid = str(shard.get("worker_id", "")).strip()
        if not wid:
            raise ValueError(f"xdist report shard[{idx}] missing non-empty worker_id")
        if wid in seen_workers:
            raise ValueError(f"duplicate xdist worker report from {wid!r}")
        seen_workers.add(wid)

        cases = shard.get("cases")
        if not isinstance(cases, Mapping):
            raise ValueError(f"xdist report shard {wid!r} missing cases mapping")
        expected_exec = shard.get("executed_count")
        if expected_exec is not None and (type(expected_exec) is not int or expected_exec != len(cases)):
            raise ValueError(
                f"xdist report shard {wid!r} executed_count={expected_exec!r} != len(cases)={len(cases)}"
            )
        per_worker_counts[wid] = len(cases)

        for nid, rec in cases.items():
            nid_s = str(nid)
            if nid_s in merged_cases:
                raise ValueError(
                    f"duplicate case {nid_s!r} reported by multiple xdist workers: "
                    f"{case_owner_worker[nid_s]!r} and {wid!r}"
                )
            merged_cases[nid_s] = dict(rec)
            case_owner_worker[nid_s] = wid

        col_ids = shard.get("collected_nodeids")
        if isinstance(col_ids, list):
            merged_collected.update(str(n) for n in col_ids)
        dups = shard.get("duplicate_nodeids")
        if isinstance(dups, list):
            merged_dups.update(str(d) for d in dups)

        env = shard.get("environment")
        if isinstance(env, Mapping):
            if ref_env is None:
                ref_env = dict(env)
            else:
                for ek in env_consistency_keys:
                    if env.get(ek) != ref_env.get(ek):
                        raise ValueError(
                            f"inconsistent environment[{ek!r}] across xdist workers: "
                            f"{ref_env.get(ek)!r} vs {env.get(ek)!r} ({wid!r})"
                        )
        raw_exit = shard.get("exitstatus", 0)
        if isinstance(raw_exit, int) and not isinstance(raw_exit, bool):
            max_exitstatus = max(max_exitstatus, raw_exit)

    expected_set = _resolve_expected_xdist_workers(worker_reports, expected_workers)
    if expected_set is not None:
        missing = sorted(expected_set - seen_workers)
        unexpected = sorted(seen_workers - expected_set)
        if missing:
            raise ValueError(f"missing xdist worker report(s): {missing}")
        if unexpected:
            raise ValueError(f"unexpected xdist worker report(s): {unexpected}")

    return {
        "schema": "mindie-live-npu-pytest-report/1",
        "exitstatus": max_exitstatus,
        "environment": ref_env if ref_env is not None else {},
        "collected_nodeids": sorted(merged_collected),
        "duplicate_nodeids": sorted(merged_dups),
        "cases": dict(sorted(merged_cases.items())),
        "xdist": {
            "mode": "controller_merged",
            "worker_count": len(seen_workers),
            "workers": sorted(seen_workers),
            "per_worker_case_counts": dict(sorted(per_worker_counts.items())),
        },
    }


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "fault_isolated: live NPU test that triggers device fault/trap and requires an explicit verified isolation lease.",
    )
    config.stash[_CASE_TIMEOUT_ENV] = os.environ.get("MINDIE_PYTEST_CASE_TIMEOUT", "").strip()
    config.stash[_LIVE_NPU_COLLECT_RECORDS] = {}
    config.stash[_LIVE_NPU_REPORT_RECORDS] = {}
    evidence_map = _get_live_npu_case_evidence_map(config)
    fault_isolated = _get_fault_isolated_nodeids(config)
    config.stash[_LIVE_NPU_CASE_EVIDENCE] = evidence_map
    config.stash[_FAULT_ISOLATED_NODEIDS] = fault_isolated
    if config.getoption("--live-npu-report", default=None) is not None and config not in _ACTIVE_REPORT_CONFIGS:
        _ACTIVE_REPORT_CONFIGS.append(config)
    if (
        _is_xdist_controller(config)
        and (
            config.getoption("--live-npu-report", default=None) is not None
            or config.getoption("--live-npu-collect-out", default=None) is not None
        )
        and getattr(config, _XDIST_AGGREGATOR_CONFIG_ATTR, None) is None
    ):
        agg = _XdistLiveNpuAggregator(config)
        setattr(config, _XDIST_AGGREGATOR_CONFIG_ATTR, agg)
        config.pluginmanager.register(agg, name="mindie_live_npu_xdist_aggregator")


def pytest_unconfigure(config: pytest.Config) -> None:
    if config in _ACTIVE_REPORT_CONFIGS:
        _ACTIVE_REPORT_CONFIGS.remove(config)
    agg = getattr(config, _XDIST_AGGREGATOR_CONFIG_ATTR, None)
    if agg is not None:
        config.pluginmanager.unregister(agg)
        setattr(config, _XDIST_AGGREGATOR_CONFIG_ATTR, None)


def _is_parametrized_item(item: pytest.Item) -> bool:
    return hasattr(item, "callspec")


def pytest_collection_finish(session: pytest.Session) -> None:
    """Capture real collected node IDs, inherited markers, and effective timeout budgets (xdist-safe)."""
    seen: dict[str, int] = {}
    duplicates: list[str] = []
    items_meta: dict[str, dict[str, Any]] = {}
    for item in session.items:
        nodeid = item.nodeid.replace("\\", "/")
        seen[nodeid] = seen[nodeid] + 1 if nodeid in seen else 1
        if seen[nodeid] > 1:
            duplicates.append(nodeid)
        markers = sorted({m.name for m in item.iter_markers()})
        items_meta[nodeid] = {
            "markers": markers,
            "timeout_s": resolve_case_timeout_seconds(item),
            "parametrized": _is_parametrized_item(item),
        }
    payload: dict[str, Any] = {
        "schema": "mindie-live-npu-collect/1",
        "default_live_npu_timeout_s": DEFAULT_TIER_TIMEOUT_S["live_npu"],
        "live_npu_max_case_timeout_s": LIVE_NPU_MAX_CASE_TIMEOUT_S,
        "total_collected": len(session.items),
        "duplicate_nodeids": sorted(set(duplicates)),
        "items": items_meta,
    }
    session.config.stash[_LIVE_NPU_COLLECT_RECORDS] = payload
    collect_out = session.config.getoption("--live-npu-collect-out", default=None)
    if collect_out is None:
        return
    if getattr(session.config, _LIVE_NPU_COLLECT_WRITTEN_ATTR, False):
        return
    setattr(session.config, _LIVE_NPU_COLLECT_WRITTEN_ATTR, True)
    out_path = Path(collect_out)
    worker_id = _xdist_worker_id(session.config)
    if worker_id is not None:
        run_uid = _xdist_run_uid(session.config)
        worker_payload = {
            **payload,
            "worker_id": worker_id,
            "workercount": _xdist_worker_count(session.config),
            "testrunuid": run_uid,
        }
        shard_path = _xdist_shard_path(out_path, kind="collect", run_uid=run_uid, worker_id=worker_id)
        _atomic_write_json(shard_path, worker_payload)
        wout = getattr(session.config, "workeroutput", None)
        if isinstance(wout, dict):
            wout["_mindie_live_npu_collect"] = worker_payload
            sdirs = wout.setdefault("_mindie_live_npu_shard_dirs", [])
            if str(shard_path.parent) not in sdirs:
                sdirs.append(str(shard_path.parent))
    elif not _is_xdist_controller(session.config):
        _atomic_write_json(out_path, payload)


def _extract_skip_reason(report: pytest.TestReport) -> str:
    longrepr = report.longrepr
    if isinstance(longrepr, tuple) and len(longrepr) >= 3:
        return str(longrepr[2])
    return str(longrepr) if longrepr is not None else ""


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    """Record per-phase (setup/call/teardown) outcomes and durations for live_npu reporting."""
    if not _ACTIVE_REPORT_CONFIGS:
        return
    config = _ACTIVE_REPORT_CONFIGS[-1]
    records = config.stash[_LIVE_NPU_REPORT_RECORDS]
    nodeid = report.nodeid.replace("\\", "/")
    if nodeid not in records:
        records[nodeid] = {
            "nodeid": nodeid,
            "setup_outcome": None,
            "call_outcome": None,
            "teardown_outcome": None,
            "setup_duration_s": 0.0,
            "call_duration_s": 0.0,
            "teardown_duration_s": 0.0,
            "skipped": False,
            "xfailed": False,
            "xpassed": False,
            "timed_out": False,
            "skip_reason": "",
            "attempts_failed": 0,
        }
    entry = records[nodeid]
    phase = report.when
    if phase in ("setup", "call", "teardown"):
        entry[f"{phase}_outcome"] = report.outcome
        entry[f"{phase}_duration_s"] = round(float(report.duration), 6)
    if report.skipped:
        if hasattr(report, "wasxfail"):
            entry["xfailed"] = True
        else:
            entry["skipped"] = True
            entry["skip_reason"] = _extract_skip_reason(report)
    elif report.passed and hasattr(report, "wasxfail"):
        entry["xpassed"] = True
    if report.failed:
        entry["attempts_failed"] = int(entry["attempts_failed"]) + 1
        if "PERF_TIMEOUT_REGRESSION" in str(report.longrepr):
            entry["timed_out"] = True


def _build_live_npu_report_environment() -> dict[str, Any]:
    visible_raw = os.environ["ASCEND_RT_VISIBLE_DEVICES"].strip() if "ASCEND_RT_VISIBLE_DEVICES" in os.environ else ""
    allowed_raw = os.environ["MINDIE_ALLOWED_PHY_IDS"].strip() if "MINDIE_ALLOWED_PHY_IDS" in os.environ else ""
    visible_dies = [d.strip() for d in visible_raw.split(",") if d.strip()] if visible_raw else []
    allowed_dies = [d.strip() for d in allowed_raw.split(",") if d.strip()] if allowed_raw else []
    env_sku = os.environ["MINDIE_LIVE_OBSERVED_SKU"].strip() if "MINDIE_LIVE_OBSERVED_SKU" in os.environ else ""
    env_topo = (
        os.environ["MINDIE_LIVE_OBSERVED_TOPOLOGY"].strip() if "MINDIE_LIVE_OBSERVED_TOPOLOGY" in os.environ else ""
    )
    source_digest = os.environ["MINDIE_LIVE_SOURCE_DIGEST"].strip() if "MINDIE_LIVE_SOURCE_DIGEST" in os.environ else ""
    live_flag = (os.environ["MINDIE_LIVE_NPU"].strip() == "1") if "MINDIE_LIVE_NPU" in os.environ else False
    effective_dies = visible_dies or allowed_dies
    local_smi_info: str | None = None
    local_smi_topo: str | None = None
    if live_flag and effective_dies:
        local_smi_info, local_smi_topo = _query_local_npu_smi(len(effective_dies))
    observed_sku, observed_topo, identity_source = observe_local_live_npu_identity(
        effective_dies,
        smi_info_text=local_smi_info,
        smi_topo_text=local_smi_topo,
        env_sku=env_sku,
        env_topo=env_topo,
        live_flag=live_flag,
    )
    active_grant, _ = resolve_active_coordinator_grant(require_fault_isolated=False)
    fi_grant, _ = resolve_active_coordinator_grant(require_fault_isolated=True)
    return {
        "recorded_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "observed_sku": observed_sku,
        "observed_topology": observed_topo,
        "identity_observation_source": identity_source,
        "visible_devices": visible_dies,
        "allowed_phy_ids": allowed_dies,
        "mindie_live_npu": live_flag,
        "source_digest": source_digest,
        "lease_id": active_grant["lease_id"] if active_grant is not None else "",
        "coordination_epoch": active_grant["coordination_epoch"] if active_grant is not None else "",
        "fence_token": active_grant["fence_token"] if active_grant is not None else None,
        "lease_grant": active_grant,
        "fault_isolated": fi_grant is not None,
        "fault_isolation_lease_id": fi_grant["lease_id"] if fi_grant is not None else "",
        "fault_isolation_coordination_epoch": fi_grant["coordination_epoch"] if fi_grant is not None else "",
        "fault_isolation_fence_token": fi_grant["fence_token"] if fi_grant is not None else None,
        "fault_isolation_grant": fi_grant,
    }


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Emit structured 3-phase execution report (and xdist-merged collect/report outputs) safely."""
    report_out = session.config.getoption("--live-npu-report", default=None)
    collect_out = session.config.getoption("--live-npu-collect-out", default=None)
    if report_out is None and collect_out is None:
        return
    if getattr(session.config, _LIVE_NPU_REPORT_WRITTEN_ATTR, False):
        return
    setattr(session.config, _LIVE_NPU_REPORT_WRITTEN_ATTR, True)

    worker_id = _xdist_worker_id(session.config)
    if _is_xdist_controller(session.config):
        agg = getattr(session.config, _XDIST_AGGREGATOR_CONFIG_ATTR, None)
        if not isinstance(agg, _XdistLiveNpuAggregator):
            raise RuntimeError("xdist controller missing _XdistLiveNpuAggregator plugin")
        if agg.duplicate_down_workers:
            raise RuntimeError(f"duplicate xdist worker shutdown(s): {sorted(set(agg.duplicate_down_workers))}")
        if agg.worker_errors:
            raise RuntimeError(f"xdist worker error(s) prevented complete report merge: {agg.worker_errors}")
        expected_workers = sorted(agg.expected_workers)
        if not expected_workers:
            raise RuntimeError("xdist controller observed zero configured workers")
        if collect_out is not None:
            merged_collect = merge_xdist_worker_collections(
                agg.worker_collections,
                expected_workers=expected_workers,
            )
            _atomic_write_json(Path(collect_out), merged_collect)
        if report_out is not None:
            merged_report = merge_xdist_worker_reports(
                agg.worker_reports,
                expected_workers=expected_workers,
            )
            controller_cases = session.config.stash[_LIVE_NPU_REPORT_RECORDS]
            missing_cases = sorted(set(controller_cases.keys()) - set(merged_report["cases"].keys()))
            if missing_cases:
                raise RuntimeError(
                    f"xdist controller observed case(s) absent from merged worker reports: {missing_cases[:10]}"
                )
            merged_report["exitstatus"] = int(exitstatus)
            _atomic_write_json(Path(report_out), merged_report)
        for sdir in agg.shard_dirs:
            shutil.rmtree(sdir, ignore_errors=True)
        return

    if report_out is None:
        return

    collect_meta = session.config.stash[_LIVE_NPU_COLLECT_RECORDS]
    raw_items = collect_meta.get("items")
    items_meta = raw_items if isinstance(raw_items, dict) else {}
    raw_dups = collect_meta.get("duplicate_nodeids")
    duplicate_nodeids = raw_dups if isinstance(raw_dups, list) else []
    raw_cases = session.config.stash[_LIVE_NPU_REPORT_RECORDS]
    case_evidence = _get_live_npu_case_evidence_map(session.config)
    cases: dict[str, dict[str, Any]] = {}
    for nodeid, rec in sorted(raw_cases.items()):
        if nodeid in items_meta:
            budget = items_meta[nodeid]["timeout_s"]
            markers = items_meta[nodeid]["markers"]
        else:
            budget = None
            markers = []
        total_s = round(
            float(rec["setup_duration_s"]) + float(rec["call_duration_s"]) + float(rec["teardown_duration_s"]),
            6,
        )
        timed_out = bool(rec["timed_out"]) or (budget is not None and total_s > float(budget))
        passed_strict = (
            rec["setup_outcome"] == "passed"
            and rec["call_outcome"] == "passed"
            and rec["teardown_outcome"] == "passed"
            and not rec["skipped"]
            and not rec["xfailed"]
            and not rec["xpassed"]
            and not timed_out
            and int(rec["attempts_failed"]) == 0
        )
        ev = case_evidence.get(nodeid, {})
        cases[nodeid] = {
            **rec,
            "total_duration_s": total_s,
            "timeout_budget_s": budget,
            "timed_out": timed_out,
            "markers": markers,
            "passed_strict": passed_strict,
            "execution_mode_observed": ev.get("execution_mode_observed"),
            "execution_modes_observed": ev.get("execution_modes_observed"),
            "backend_observed": ev.get("backend_observed"),
            "backends_observed": ev.get("backends_observed"),
            "graph_captured": ev.get("graph_captured"),
            "cli_invoked": ev.get("cli_invoked"),
            "fault_isolation_unverified": bool(ev.get("fault_isolation_unverified", False)),
        }
    payload: dict[str, Any] = {
        "schema": "mindie-live-npu-pytest-report/1",
        "exitstatus": int(exitstatus),
        "environment": _build_live_npu_report_environment(),
        "collected_nodeids": sorted(items_meta.keys()),
        "duplicate_nodeids": duplicate_nodeids,
        "cases": cases,
    }
    out_path = Path(report_out)
    if worker_id is not None:
        run_uid = _xdist_run_uid(session.config)
        worker_payload = {
            **payload,
            "worker_id": worker_id,
            "workercount": _xdist_worker_count(session.config),
            "testrunuid": run_uid,
            "executed_count": len(cases),
        }
        shard_path = _xdist_shard_path(out_path, kind="report", run_uid=run_uid, worker_id=worker_id)
        _atomic_write_json(shard_path, worker_payload)
        wout = getattr(session.config, "workeroutput", None)
        if isinstance(wout, dict):
            wout["_mindie_live_npu_report"] = worker_payload
            sdirs = wout.setdefault("_mindie_live_npu_shard_dirs", [])
            if str(shard_path.parent) not in sdirs:
                sdirs.append(str(shard_path.parent))
    else:
        _atomic_write_json(out_path, payload)


def resolve_case_timeout_seconds(item: pytest.Item) -> float | None:
    """Resolve the active wall-clock timeout budget for one pytest item."""
    if item.config.getoption("--no-case-timeout", default=False):
        return None
    cli_val = item.config.getoption("--case-timeout", default=None)
    env_raw = item.config.stash[_CASE_TIMEOUT_ENV]
    if cli_val == 0 or (cli_val is None and env_raw == "0"):
        return None
    mark = item.get_closest_marker("case_timeout")
    if mark is not None:
        budget = float(mark.kwargs["seconds"] if "seconds" in mark.kwargs else mark.args[0])
        return budget if budget > 0 else None
    if cli_val is not None:
        return float(cli_val) if cli_val > 0 else None
    if env_raw:
        env_val = float(env_raw)
        return env_val if env_val > 0 else None
    for marker_name in ("live_npu", "live_host", "archive_integration"):
        if item.get_closest_marker(marker_name) is not None:
            return DEFAULT_TIER_TIMEOUT_S[marker_name]
    rel = item.nodeid.replace("\\", "/")
    if rel.startswith("tests/subgraph_guards/"):
        return DEFAULT_TIER_TIMEOUT_S["subgraph_guards"]
    if rel.startswith(("tests/perf/test_l3_", "tests/perf/test_l4_")):
        return DEFAULT_TIER_TIMEOUT_S["perf_heavy"]
    if (
        item.get_closest_marker("tier0") is not None
        or rel.startswith(("tests/perf/test_l0_", "tests/core/"))
    ):
        return DEFAULT_TIER_TIMEOUT_S["tier0"]
    return DEFAULT_TIER_TIMEOUT_S["default"]


def _enforce_phase_budget(item: pytest.Item, phase: str) -> Iterator[None]:
    """Enforce a shared wall-clock budget across setup + call + teardown."""
    if phase == "setup" or _CASE_TIMEOUT_STATE not in item.stash:
        item.stash[_CASE_TIMEOUT_STATE] = {
            "started": time.monotonic(),
            "budget": resolve_case_timeout_seconds(item),
            "timed_out": False,
        }
    state = item.stash[_CASE_TIMEOUT_STATE]
    budget = state["budget"]
    if (
        budget is None
        or sys.platform == "win32"
        or threading.current_thread() is not threading.main_thread()
    ):
        yield
        return

    started = float(state["started"])
    budget_f = float(budget)

    if state["timed_out"] and phase == "teardown":
        # Preserve primary setup/call timeout failure without double-raising during cleanup.
        yield
        return

    elapsed_before = time.monotonic() - started
    remaining = budget_f - elapsed_before
    if remaining <= 0.0:
        if phase != "teardown":
            state["timed_out"] = True
            raise TimeoutError(
                f"PERF_TIMEOUT_REGRESSION: {item.nodeid} exceeded {budget_f:.2f}s case timeout "
                f"budget before {phase} (elapsed={elapsed_before:.2f}s)."
            )
        yield
        if not state["timed_out"]:
            total_elapsed = time.monotonic() - started
            state["timed_out"] = True
            raise TimeoutError(
                f"PERF_TIMEOUT_REGRESSION: {item.nodeid} exceeded {budget_f:.2f}s total "
                f"setup+call+teardown timeout budget (elapsed={total_elapsed:.2f}s)."
            )
        return

    def _on_timeout(_signum: int, _frame: object) -> None:
        elapsed = time.monotonic() - started
        state["timed_out"] = True
        raise TimeoutError(
            f"PERF_TIMEOUT_REGRESSION: {item.nodeid} exceeded {budget_f:.2f}s case timeout "
            f"budget in {phase} (elapsed={elapsed:.2f}s). Add @pytest.mark.case_timeout(N) only if "
            f"justified, or fix the performance regression."
        )

    previous_handler = signal.signal(signal.SIGALRM, _on_timeout)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous_handler)

    if phase == "teardown" and not state["timed_out"]:
        total_elapsed = time.monotonic() - started
        if total_elapsed > budget_f:
            state["timed_out"] = True
            raise TimeoutError(
                f"PERF_TIMEOUT_REGRESSION: {item.nodeid} exceeded {budget_f:.2f}s total "
                f"setup+call+teardown timeout budget (elapsed={total_elapsed:.2f}s)."
            )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_setup(item: pytest.Item) -> Iterator[None]:
    """Enforce fault-isolation lease precondition and shared setup+call+teardown timeout budget."""
    if is_fault_isolated_item(item):
        lease_ok, reason = has_verified_fault_isolation_lease()
        if not lease_ok:
            ev_map = _get_live_npu_case_evidence_map(item.config)
            ev_map.setdefault(item.nodeid.replace("\\", "/"), {})["fault_isolation_unverified"] = True
            pytest.skip(reason)
    yield from _enforce_phase_budget(item, "setup")


@pytest.fixture
def fault_isolated_npu_lease() -> Iterator[dict[str, Any]]:
    """Verify explicit coordinator fault-isolation grant and pre/post allocated die health when npu-smi is present."""
    grant, err = resolve_active_coordinator_grant(require_fault_isolated=True)
    if grant is None:
        pytest.skip(f"{FAULT_ISOLATION_SKIP_PREFIX} {err}")
    dies = tuple(int(d) for d in grant["devices"])

    def _check_health(stage: str) -> None:
        if not dies or shutil.which("npu-smi") is None:
            return
        info_text, _ = _query_local_npu_smi(len(dies))
        if info_text is None:
            raise RuntimeError(f"fault_isolated_npu_lease {stage}-check failed: npu-smi info unavailable")
        parsed = parse_npu_smi_info(info_text)
        by_phy = {dev.phy_id: dev for dev in parsed.devices}
        for d in dies:
            if d not in by_phy:
                raise RuntimeError(f"fault_isolated_npu_lease {stage}-check: die {d} missing from npu-smi info")
            if by_phy[d].health.strip().upper() != "OK":
                raise RuntimeError(
                    f"fault_isolated_npu_lease {stage}-check: die {d} unhealthy (health={by_phy[d].health!r})"
                )

    _check_health("pre")
    yield {
        "fault_isolated": True,
        "lease_id": grant["lease_id"],
        "coordination_epoch": grant["coordination_epoch"],
        "fence_token": grant["fence_token"],
        "devices": list(grant["devices"]),
        "expires_at": grant["expires_at"],
        "mode": grant["mode"],
        "dies": dies,
        "grant": grant,
    }
    _check_health("post")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Iterator[None]:
    """Fail fast when a single test case exceeds its shared setup+call+teardown budget."""
    yield from _enforce_phase_budget(item, "call")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_teardown(item: pytest.Item) -> Iterator[None]:
    """Enforce remaining setup+call+teardown wall-clock budget through teardown."""
    yield from _enforce_phase_budget(item, "teardown")

@pytest.fixture(autouse=True)
def _guard_no_torch_npu(request: pytest.FixtureRequest) -> Iterator[None]:
    """用例后置守卫 2：非 live_npu 控制面测试严禁真实导入 torch_npu（在 monkeypatch 回滚后检查）。"""
    yield
    if "live_npu" not in request.keywords:
        assert "torch_npu" not in sys.modules, "Control-plane test must never import torch_npu!"


@pytest.fixture(autouse=True)
def isolate_host_environment(
    request: pytest.FixtureRequest,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Path]:
    """隔离所有宿主机用户配置、缓存与临时目录，防止测试污染宿主机或相互串味。"""
    iso_root = tmp_path_factory.mktemp("iso_env")
    home = iso_root / "home"
    appdata = iso_root / "appdata"
    localappdata = iso_root / "localappdata"
    xdg_cfg = iso_root / "xdg_config"
    xdg_data = iso_root / "xdg_data"
    xdg_cache = iso_root / "xdg_cache"
    mindie_cfg = home / ".mindie"
    mindie_data = xdg_data / "mindie-agent"
    mindie_diag = mindie_data / "diagnostics"
    remote_auth = mindie_cfg / "ssh"
    uv_cache = mindie_data / "uv-cache"
    case_tmp = iso_root / "case_tmp"

    for d in (home, appdata, localappdata, xdg_cfg, xdg_data, xdg_cache, case_tmp):
        d.mkdir(parents=True, exist_ok=True)
    # 注意：故意不预创建 mindie_cfg / mindie_data / mindie_diag，以验证 doctor/create=False 零副作用

    env_map = {
        "HOME": str(home),
        "USERPROFILE": str(home),
        "APPDATA": str(appdata),
        "LOCALAPPDATA": str(localappdata),
        "XDG_CONFIG_HOME": str(xdg_cfg),
        "XDG_DATA_HOME": str(xdg_data),
        "XDG_CACHE_HOME": str(xdg_cache),
        "MINDIE_CONFIG_HOME": str(mindie_cfg),
        "MINDIE_DATA_HOME": str(mindie_data),
        "MINDIE_DIAGNOSTICS_ROOT": str(mindie_diag),
        "REMOTE_DEV_AUTH_DIR": str(remote_auth),
        "UV_CACHE_DIR": str(uv_cache),
        "TMPDIR": str(case_tmp),
        "TEMP": str(case_tmp),
        "TMP": str(case_tmp),
        "MINDIE_DISABLE_FSYNC": "1",
    }
    property_test = request.node.path.is_relative_to(Path(__file__).parent / "property")
    live_test = any(
        request.node.get_closest_marker(mark) is not None for mark in ("live_npu", "live_host", "fault_isolated")
    )
    if live_test:
        env_map["TORCHINDUCTOR_CACHE_DIR"] = str(xdg_cache / "torchinductor")
        env_map["TRITON_CACHE_DIR"] = str(xdg_cache / "triton")
    for key in tuple(os.environ):
        if (property_test and key in _PBT_CONTROL_KEYS) or (
            live_test and (key.startswith("MINDIE_LIVE_") or key in _LIVE_LEASE_ENV_KEYS)
        ):
            continue
        if (
            key in _HOST_CONFIG_ENV_KEYS
            or key == "SSH_CONFIG_FILE"
            or key.startswith(_ISOLATED_ENV_PREFIXES)
            or (not live_test and key in _ISOLATED_HOST_HARDWARE_ENV_KEYS)
        ):
            monkeypatch.delenv(key)
    for k, v in env_map.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(tempfile, "tempdir", None)

    yield iso_root

    # 用例后置守卫 1：$TMPDIR 零手动临时文件残留（P8）
    leaked = list(case_tmp.iterdir())
    assert not leaked, f"Leaked files in isolated TMPDIR after test: {[p.name for p in leaked]}"
