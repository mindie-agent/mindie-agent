# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tier-2 shared L1 artifact manifests enabling zero-cycle closed-loop sim -> profiler -> exp -> kb.

[Role] Defines frozen RunArtifactRef & RunManifest contracts and atomic CRUD under
$MINDIE_DATA_HOME/runs/<exp_id>/manifest.json (+ active-campaign.json).
[Invariants]
- Imports strictly core.{outcome, io, locks, platform} and stdlib (adds 0 new heavy imports to core/api.py).
- All exported dataclasses are @dataclass(frozen=True, slots=True).
- Corrupt manifest/campaign JSON raises StateCorruptError loudly (never silently overwrites).
- Validates exp_id against path traversal before resolving filesystem paths.
[Timeouts & Locks] Writers hold bounded FileLock; readers are strictly read-only.
[Side-Effect Policy] Zero side effects on import or read calls.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from mindie_agent.core.io import atomic_write_text, read_text_utf8
from mindie_agent.core.locks import FileLock
from mindie_agent.core.outcome import Deadline, StateCorruptError
from mindie_agent.core.platform import is_subpath, resolve_data_home

__all__ = (
    "RunArtifactRef",
    "RunManifest",
    "read_active_campaign",
    "read_run_manifest",
    "register_run_artifact",
    "resolve_run_manifest_path",
    "write_active_campaign",
    "write_run_manifest",
)

_MANIFEST_SCHEMA: Literal["mindie-run-manifest/1"] = "mindie-run-manifest/1"
_SAFE_EXP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


@dataclass(frozen=True, slots=True)
class RunArtifactRef:
    """Immutable reference to a sealed artifact produced by sim/profiler/exp/kb."""

    kind: str
    schema: str
    path: str
    sha256: str
    created_at: str
    exp_id: str | None = None
    run_id: str | None = None
    target_host: str | None = None


@dataclass(frozen=True, slots=True)
class RunManifest:
    """Immutable manifest linking artifacts across an experiment / campaign lifecycle."""

    exp_id: str
    campaign_id: str | None = None
    active_run_id: str | None = None
    refs: tuple[RunArtifactRef, ...] = ()
    schema: Literal["mindie-run-manifest/1"] = "mindie-run-manifest/1"


def _validate_exp_id(exp_id: str) -> str:
    cleaned = exp_id.strip() if isinstance(exp_id, str) else ""
    if not cleaned or not _SAFE_EXP_ID_RE.match(cleaned) or ".." in cleaned:
        raise ValueError(f"Invalid exp_id for artifact manifest path: {exp_id!r}")
    return cleaned


def _runs_root(data_home: Path | None) -> Path:
    base = resolve_data_home() if data_home is None else Path(data_home)
    return base / "runs"


def resolve_run_manifest_path(exp_id: str, *, data_home: Path | None = None) -> Path:
    """Return canonical `$MINDIE_DATA_HOME/runs/<exp_id>/manifest.json` after traversal validation."""
    safe_id = _validate_exp_id(exp_id)
    root = _runs_root(data_home)
    manifest_path = root / safe_id / "manifest.json"
    if not is_subpath(manifest_path, root):
        raise ValueError(f"Resolved manifest path escapes runs root: {manifest_path}")
    return manifest_path


def _parse_manifest(raw: object, path: Path) -> RunManifest:
    if not isinstance(raw, dict) or raw.get("schema") != _MANIFEST_SCHEMA:
        raise StateCorruptError(path, "Invalid or unsupported RunManifest schema")
    exp_id = raw.get("exp_id")
    if not isinstance(exp_id, str) or not exp_id.strip():
        raise StateCorruptError(path, "RunManifest missing valid exp_id")
    raw_refs = raw.get("refs", ())
    if not isinstance(raw_refs, list):
        raise StateCorruptError(path, "RunManifest 'refs' must be a list")
    parsed_refs: list[RunArtifactRef] = []
    for item in raw_refs:
        if not isinstance(item, dict):
            raise StateCorruptError(path, "RunArtifactRef entry must be a JSON object")
        try:
            parsed_refs.append(
                RunArtifactRef(
                    kind=str(item["kind"]),
                    schema=str(item["schema"]),
                    path=str(item["path"]),
                    sha256=str(item["sha256"]),
                    created_at=str(item["created_at"]),
                    exp_id=str(item["exp_id"]) if item.get("exp_id") is not None else None,
                    run_id=str(item["run_id"]) if item.get("run_id") is not None else None,
                    target_host=(
                        str(item["target_host"]) if item.get("target_host") is not None else None
                    ),
                )
            )
        except KeyError as exc:
            raise StateCorruptError(path, f"RunArtifactRef missing required field {exc}") from exc
    camp_id = raw.get("campaign_id")
    run_id = raw.get("active_run_id")
    return RunManifest(
        exp_id=exp_id,
        campaign_id=str(camp_id) if isinstance(camp_id, str) and camp_id else None,
        active_run_id=str(run_id) if isinstance(run_id, str) and run_id else None,
        refs=tuple(parsed_refs),
        schema=_MANIFEST_SCHEMA,
    )


def read_run_manifest(exp_id: str, *, data_home: Path | None = None) -> RunManifest | None:
    """Read RunManifest for exp_id; return None when absent or raise StateCorruptError if corrupt."""
    manifest_path = resolve_run_manifest_path(exp_id, data_home=data_home)
    if not manifest_path.exists():
        return None
    try:
        raw_text = read_text_utf8(manifest_path)
    except TimeoutError:
        raise
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise StateCorruptError(manifest_path, f"{type(exc).__name__}: {exc}") from exc
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise StateCorruptError(manifest_path, f"JSONDecodeError: {exc}") from exc
    return _parse_manifest(parsed, manifest_path)


def write_run_manifest(
    manifest: RunManifest,
    *,
    data_home: Path | None = None,
    deadline: Deadline | None = None,
) -> Path:
    """Atomically persist RunManifest under a bounded FileLock."""
    manifest_path = resolve_run_manifest_path(manifest.exp_id, data_home=data_home)
    lock_path = manifest_path.with_suffix(".lock")
    payload = json.dumps(asdict(manifest), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    with FileLock(lock_path, deadline=deadline):
        atomic_write_text(manifest_path, payload, mode=0o600)
    return manifest_path


def register_run_artifact(
    exp_id: str,
    ref: RunArtifactRef,
    *,
    campaign_id: str | None = None,
    active_run_id: str | None = None,
    data_home: Path | None = None,
    deadline: Deadline | None = None,
) -> RunManifest:
    """Atomically append/update a RunArtifactRef inside exp_id's RunManifest."""
    manifest_path = resolve_run_manifest_path(exp_id, data_home=data_home)
    lock_path = manifest_path.with_suffix(".lock")
    with FileLock(lock_path, deadline=deadline):
        existing = read_run_manifest(exp_id, data_home=data_home)
        prior_refs = list(existing.refs) if existing is not None else []
        deduped = [r for r in prior_refs if not (r.kind == ref.kind and r.path == ref.path and r.sha256 == ref.sha256)]
        deduped.append(ref)
        updated = RunManifest(
            exp_id=_validate_exp_id(exp_id),
            campaign_id=campaign_id if campaign_id is not None else (existing.campaign_id if existing else None),
            active_run_id=(
                active_run_id
                if active_run_id is not None
                else (existing.active_run_id if existing else None)
            ),
            refs=tuple(deduped),
            schema=_MANIFEST_SCHEMA,
        )
        payload = json.dumps(asdict(updated), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        atomic_write_text(manifest_path, payload, mode=0o600)
        return updated


def read_active_campaign(*, data_home: Path | None = None) -> dict[str, str] | None:
    """Read `$MINDIE_DATA_HOME/runs/active-campaign.json`; Loud Fail on corrupt JSON."""
    camp_path = _runs_root(data_home) / "active-campaign.json"
    if not camp_path.exists():
        return None
    try:
        raw_text = read_text_utf8(camp_path)
    except TimeoutError:
        raise
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise StateCorruptError(camp_path, f"{type(exc).__name__}: {exc}") from exc
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise StateCorruptError(camp_path, f"JSONDecodeError: {exc}") from exc
    if not isinstance(parsed, dict):
        raise StateCorruptError(camp_path, "active-campaign.json must contain a JSON object")
    return {str(k): str(v) for k, v in parsed.items() if v is not None}


def write_active_campaign(
    *,
    exp_id: str,
    campaign_id: str | None = None,
    active_run_id: str | None = None,
    data_home: Path | None = None,
    deadline: Deadline | None = None,
) -> Path:
    """Atomically record the active experiment/campaign pointer under `$MINDIE_DATA_HOME/runs/`."""
    safe_id = _validate_exp_id(exp_id)
    root = _runs_root(data_home)
    camp_path = root / "active-campaign.json"
    lock_path = root / "active-campaign.lock"
    body: dict[str, str] = {"exp_id": safe_id}
    if campaign_id:
        body["campaign_id"] = campaign_id
    if active_run_id:
        body["active_run_id"] = active_run_id
    with FileLock(lock_path, deadline=deadline):
        atomic_write_text(
            camp_path,
            json.dumps(body, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            mode=0o600,
        )
    return camp_path
