# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Deterministic bench observation JSONL rows and a torn-tail-safe journal.

[Role]
  Build the ``mindie-bench-observation/1`` and ``mindie-bench-observation/2``
  rows emitted by ``campaign_runner`` (``bench run-plan`` / ``sku`` /
  ``subgraph`` / ``fabric-probe``) so ``mindie_sim.observations.bench_packets``
  ingests them directly,
  and own the append-only resume journal that repairs an unterminated tail.

[Invariants]
  * ``sample_id`` uses pre-timing facts only and never ``duration_ms``.
  * Every observation carries a complete 9-field identity; ``work_bytes`` is
    omitted when zero and ``key`` is always a complete 6-field primitive key.
  * A resume journal is truncated to its last valid newline before a new line
    is appended, so a torn tail can never corrupt a later record.

[Timeouts & Locks]
  Appends, repair and resume scans share one exclusive file lock.

[Side-Effect Policy]
  Writes only the requested journal path; a repair truncates a partial line.
"""

from __future__ import annotations

import json
import os
import stat
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from mindie_agent.contracts.digest import canonical_bytes, canonical_sha256
from mindie_agent.core.io import atomic_write_text
from mindie_agent.profiler.sources.events import ProfilerUsageError
from mindie_agent.profiler.sources.storage_locks import exclusive_lock

from .operators_common import require_declared_dtype
from .profiles import profile_section
from .timing import HOST_FALLBACK

_CFG = profile_section("observations")

OBSERVATION_SCHEMA = "mindie-bench-observation/1"
OBSERVATION_SCHEMA_V2 = "mindie-bench-observation/2"
KV_LEN_CONTRACT = "per_sequence"
OBSERVATION_RECORD = "observation"
CASE_COMPLETE_RECORD = "case_complete"
CASE_OUTCOME_RECORD = "case_outcome"
DEFAULT_ARM = "base"
SAMPLE_ID_PREFIX = "obs-"
SAMPLE_ID_CHARS = int(_CFG["sample_id_chars"])
_JOURNAL_MODE = int(_CFG["journal_mode"])
_TAIL_CHUNK = int(_CFG["tail_repair_chunk_bytes"])
IDENTITY_FIELDS = (
    "level", "boundary", "hardware", "implementation", "phase",
    "shape", "dtype", "layout", "execution",
)
PRIMITIVE_KEY_FIELDS = (
    "hardware", "implementation", "kernel", "dtype", "shape", "scope",
)
EXPERIMENT_SHAPE_KEYS = (
    "contention", "indices_per_cacheline", "path", "placement", "reuse",
    "transfer_protocol", "layout", "format_code", "split_k", "distribution",
    "zero_fraction", "active_experts", "residency", "owners", "direction",
    "pinned", "kernel_class",
)
_ENRICHED_SHAPE_KEYS = EXPERIMENT_SHAPE_KEYS
JSONL_NEWLINE = b"\n"


def _digest(payload: Any) -> str:
    return canonical_sha256(payload)[:SAMPLE_ID_CHARS]


def physical_case_key(sku: Any, evidence: Any) -> tuple[Any, str] | None:
    """Freeze the plan key and requested geometry as a JSON-compatible identity."""
    if not isinstance(evidence, Mapping):
        return None
    plan = evidence.get("plan_key")
    shape = evidence.get("requested_shape")
    if not isinstance(plan, Mapping) or not plan or not isinstance(shape, Mapping):
        return None
    return sku, canonical_bytes([dict(plan), dict(shape)]).decode("ascii")


def sample_id(
    *,
    plan_id: Any,
    case_id: Any,
    run_id: Any,
    arm: Any,
    timing_mode: Any,
    residency: Any,
    trial: Any,
    repeat_index: Any,
    rank: Any,
    case_geometry: str | None = None,
) -> str:
    """Deterministic pre-timing identity; ``duration_ms`` is never an input."""
    payload = [plan_id, case_id, run_id, arm, timing_mode, residency, trial, repeat_index, rank]
    if case_geometry is not None:
        payload.append(case_geometry)
    return SAMPLE_ID_PREFIX + _digest(payload)


def _resolved_impl(case: Mapping[str, Any]) -> str:
    """Distinguish builder families that share one kernel selector (mte2_aic/aiv)."""
    declared = str(case.get("implementation") or "").strip()
    if declared:
        return declared
    builder = str(case.get("builder") or "").strip()
    op = str(case.get("op") or "").strip()
    if builder and op and builder != op:
        return f"{builder}:{op}"
    return builder or op or "declared"


def _enriched_shape(case: Mapping[str, Any]) -> dict[str, Any]:
    """Copy ``case["shape"]`` and fold in declared experiment conditions.

    Conditions such as ``contention`` or ``reuse`` change the measured kernel
    even when the geometry is identical, so they must participate in both the
    primitive key and the observation identity without mutating the case.
    """
    raw = case.get("shape")
    shape = dict(raw) if isinstance(raw, Mapping) else {}
    for key in _ENRICHED_SHAPE_KEYS:
        if key not in shape and case.get(key) is not None:
            shape[key] = case.get(key)
    return shape


def primitive_key(
    case: Mapping[str, Any], *, boundary: str, scope: Any = None
) -> dict[str, Any] | None:
    """Complete 6-field primitive key when every field is declared."""
    shape = _enriched_shape(case)
    key = {
        "hardware": case.get("hardware") or shape.get("hardware"),
        "implementation": _resolved_impl(case),
        "kernel": case.get("kernel") or case.get("op"),
        "dtype": case.get("dtype"),
        "shape": case.get("primitive_shape") or dict(shape) or None,
        "scope": scope or case.get("scope") or boundary,
    }
    for field in PRIMITIVE_KEY_FIELDS:
        if key[field] in (None, ""):
            key[field] = "declared" if field != "shape" else {"declared": True}
    if not isinstance(key["shape"], (Mapping, str, list)):
        key["shape"] = str(key["shape"])
    return key


def identity(
    *,
    case: Mapping[str, Any],
    boundary: str,
    execution: Any,
    level: str = "operator",
    phase: Any = None,
) -> dict[str, Any]:
    """Complete 9-field ``ObservationIdentity`` for one emitted row."""
    shape = _enriched_shape(case)
    return {
        "level": case.get("level") or level,
        "boundary": boundary,
        "hardware": case.get("hardware") or "declared",
        "implementation": _resolved_impl(case),
        "phase": phase or case.get("phase") or "benchmark",
        "shape": case.get("identity_shape") or dict(shape) or {"declared": True},
        "dtype": case.get("dtype") or "declared",
        "layout": case.get("layout") or shape.get("layout") or "declared",
        "execution": execution if execution is not None else {"mode": "declared"},
    }


def timing_rows(
    timing: Mapping[str, Any],
) -> Iterable[tuple[str, bool, int, int, float]]:
    """Yield ``(mode, mode_qualified, trial, repeat_index, repeat_us)``.

    ``mode_qualified`` is true only for device-timed, non-host-fallback modes
    whose per-mode summary is itself explicitly qualified; unqualified rows are
    still yielded so the packet builder can reject them explicitly.
    """
    if not isinstance(timing, Mapping):
        return
    host_fallback = timing.get("timer_source") == "perf_counter_host_fallback"
    modes = timing.get("modes") if isinstance(timing.get("modes"), Mapping) else {}
    for mode, summary in modes.items():
        if not isinstance(summary, Mapping):
            continue
        mode_name = str(mode)
        mode_qualified = bool(
            not host_fallback
            and mode_name != HOST_FALLBACK
            and summary.get("qualified") is True
        )
        for trial in summary.get("trials") or ():
            if not isinstance(trial, Mapping):
                continue
            for repeat_index, value in enumerate(trial.get("repeats_us") or ()):
                yield (
                    mode_name,
                    mode_qualified,
                    int(trial.get("trial") or 0),
                    repeat_index,
                    float(value),
                )


def observation_row(
    *,
    plan_id: Any,
    case: Mapping[str, Any],
    run_id: Any,
    split: str,
    boundary: str,
    timing_mode: str,
    residency: str,
    trial: int,
    repeat_index: int,
    rank: Any,
    duration_ms: float,
    source: str,
    arm: Any = DEFAULT_ARM,
    status: str = "ok",
    validated: bool = True,
    qualified: bool = True,
    sku: Any = None,
    level: str = "operator",
    phase: Any = None,
    execution: Any = None,
    work_bytes: Any = None,
    work: Any = None,
    resource: Any = None,
    work_unit: Any = None,
    active_units: Any = None,
    mixed_domains: Any = None,
    route: Any = None,
    key: Any = None,
    identity_override: Mapping[str, Any] | None = None,
    service_identity: Mapping[str, Any] | None = None,
    collective_rendezvous: str | None = None,
) -> dict[str, Any]:
    """Build one schema-conformant observation row (facets only when present)."""
    case_id = str(case.get("case_id") or case.get("node_id") or "case")
    evidence = {"plan_key": case.get("plan_key"), "requested_shape": case.get("requested_shape", case.get("shape"))}
    physical_key = physical_case_key(sku, evidence)
    record: dict[str, Any] = {
        "schema": OBSERVATION_SCHEMA,
        "record_type": OBSERVATION_RECORD,
        "sample_id": sample_id(
            plan_id=plan_id,
            case_id=case_id,
            run_id=run_id,
            arm=arm,
            timing_mode=timing_mode,
            residency=residency,
            trial=trial,
            repeat_index=repeat_index,
            rank=rank,
            case_geometry=physical_key[1] if physical_key is not None else None,
        ),
        "case_id": case_id,
        "plan_id": plan_id,
        "run_id": str(run_id),
        "trial": int(trial),
        "repeat_index": int(repeat_index),
        "split": "heldout" if split == "heldout" else "train",
        "status": status,
        "validated": bool(validated),
        "qualified": bool(qualified),
        "timing_mode": str(timing_mode),
        "residency": str(residency),
        "boundary": str(boundary),
        "duration_ms": float(duration_ms),
        "source": str(source),
        "identity": identity(
            case=case, boundary=boundary, execution=execution, level=level, phase=phase
        ),
    }
    if physical_key is not None:
        record.update(evidence)
    if isinstance(identity_override, Mapping) and all(
        field in identity_override for field in IDENTITY_FIELDS
    ):
        overridden = dict(identity_override)
        exec_mode = overridden.get("execution")
        exec_mode = dict(exec_mode) if isinstance(exec_mode, Mapping) else {}
        if isinstance(execution, Mapping):
            exec_mode.update(execution)
        exec_mode["mode"] = str(timing_mode)
        overridden["execution"] = exec_mode
        record["identity"] = overridden
    if isinstance(service_identity, Mapping):
        record["service_identity"] = dict(service_identity)
    if sku is not None:
        record["sku"] = str(sku)
    if rank is not None:
        record["rank"] = rank
    declared_bytes = int(work_bytes or 0)
    if declared_bytes > 0:
        record["work_bytes"] = declared_bytes
    if mixed_domains is not None:
        record["mixed_domains"] = bool(mixed_domains)
    if isinstance(route, str) and route:
        record["route"] = route
    if collective_rendezvous:
        record["collective_rendezvous"] = str(collective_rendezvous)
    if work is not None or resource is not None or work_unit is not None:
        record["work"] = work
        record["resource"] = resource
        record["work_unit"] = work_unit
        record["active_units"] = int(active_units or 1)
    primitive = key if isinstance(key, Mapping) else primitive_key(case, boundary=boundary)
    if primitive is not None:
        record["key"] = dict(primitive)
    return record


def observation_row_v2(
    *,
    env_fingerprint_id: str,
    canonical_key_digest: str,
    acquisition_uid: str,
    observed_clock_mhz: float | None,
    clock_operator: str,
    capture_mode: str,
    actual_executed_shape: Mapping[str, Any] | None = None,
    node_shapes: Mapping[str, Any] | None = None,
    hbm_peak_bytes: int | None = None,
    cache_status: str = "measured",
    cold_coverage_verified: bool | None = None,
    collective_rendezvous: str | None = None,
    kv_len_contract: str = KV_LEN_CONTRACT,
    rank: int = 0,
    split: str = "train",
    **kwargs: Any,
) -> dict[str, Any]:
    """Build one ``mindie-bench-observation/2`` row (strict backward-compatible superset of ``/1``)."""
    row = observation_row(rank=int(rank), split=split, **kwargs)
    row["schema"] = OBSERVATION_SCHEMA_V2
    row["kv_len_contract"] = str(kv_len_contract)
    row["split"] = str(split)
    row["rank"] = int(rank)
    row["env_fingerprint_id"] = str(env_fingerprint_id)
    row["canonical_key_digest"] = str(canonical_key_digest)
    row["acquisition_uid"] = str(acquisition_uid)
    row["observed_clock_mhz"] = observed_clock_mhz
    row["clock_operator"] = str(clock_operator)
    row["capture_mode"] = str(capture_mode)
    row["cache_status"] = str(cache_status)
    row["hbm_peak_bytes"] = hbm_peak_bytes
    row["actual_executed_shape"] = dict(actual_executed_shape or {})
    if node_shapes is not None:
        row["node_shapes"] = dict(node_shapes)
    if cold_coverage_verified is not None:
        row["cold_coverage_verified"] = bool(cold_coverage_verified)
    if collective_rendezvous:
        row["collective_rendezvous"] = str(collective_rendezvous)
    return row


def case_outcome_row_v2(
    *,
    env_fingerprint_id: str,
    plan_id: Any,
    run_id: str,
    acquisition_uid: str,
    case_id: str,
    canonical_key_digest: str,
    boundary: str,
    split: str,
    status: str,
    capture_mode: str,
    residency: str,
    rank: int = 0,
    sku: Any = None,
    observed_clock_mhz: float | None = None,
    clock_operator: str = "elapsed_span",
    abi_rejected: bool = False,
    abi_error: str | None = None,
    reason: str | None = None,
    unmodeled_hint: Mapping[str, Any] | None = None,
    actual_executed_shape: Mapping[str, Any] | None = None,
    hbm_peak_bytes: int | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    """Emit a non-timing ``mindie-bench-observation/2`` case outcome row (never fakes 0.0)."""
    return {
        "schema": OBSERVATION_SCHEMA_V2,
        "record_type": CASE_OUTCOME_RECORD,
        "sample_id": sample_id(
            plan_id=plan_id,
            case_id=case_id,
            run_id=run_id,
            arm="outcome",
            timing_mode=capture_mode,
            residency=residency,
            trial=0,
            repeat_index=0,
            rank=int(rank),
        ),
        "env_fingerprint_id": str(env_fingerprint_id),
        "plan_id": plan_id,
        "run_id": str(run_id),
        "acquisition_uid": str(acquisition_uid),
        "case_id": str(case_id),
        "canonical_key_digest": str(canonical_key_digest),
        "boundary": str(boundary),
        "split": str(split),
        "status": str(status),
        "timing_mode": str(capture_mode),
        "capture_mode": str(capture_mode),
        "residency": str(residency),
        "rank": int(rank),
        "source": str(source or f"capture://bench-outcome/{case_id}.json"),
        "sku": None if sku is None else str(sku),
        "duration_ms": None,
        "stats_us": None,
        "measured_ns": None,
        "validated": False,
        "qualified": False,
        "abi_rejected": bool(abi_rejected),
        "abi_error": abi_error,
        "reason": reason,
        "unmodeled_hint": dict(unmodeled_hint) if isinstance(unmodeled_hint, Mapping) else None,
        "observed_clock_mhz": observed_clock_mhz,
        "clock_operator": str(clock_operator),
        "actual_executed_shape": dict(actual_executed_shape or {}),
        "hbm_peak_bytes": hbm_peak_bytes,
    }


def case_complete_row(
    *,
    plan_id: Any,
    case_id: Any,
    run_id: Any,
    sku: Any = None,
    status: str = "ok",
    split: str = "train",
    summary: Any = None,
) -> dict[str, Any]:
    record = {
        "schema": OBSERVATION_SCHEMA,
        "record_type": CASE_COMPLETE_RECORD,
        "plan_id": plan_id,
        "case_id": str(case_id),
        "run_id": str(run_id),
        "sku": sku,
        "split": "heldout" if split == "heldout" else "train",
        "status": str(status),
    }
    if summary is not None:
        record["summary"] = summary
    return record


DEFAULT_OBSERVATION_BOUNDARY = "device_kernel"


def _case_boundary(case: Mapping[str, Any], identities: Mapping[str, Any]) -> str:
    accuracy = identities.get("accuracy_identity")
    declared = accuracy.get("boundary") if isinstance(accuracy, Mapping) else None
    timing = case.get("timing")
    timed = timing.get("boundary") if isinstance(timing, Mapping) else None
    return str(declared or timed or case.get("boundary") or DEFAULT_OBSERVATION_BOUNDARY)

def _row_qualified(record: Mapping[str, Any], graph: str | None, mode_qualified: bool) -> bool:
    if record.get("shape_qualified") is False:
        return False
    if graph == "aclgraph":
        return bool(record.get("qualified") and record.get("outputs_agree") and mode_qualified)
    if graph == "eager":
        return bool(mode_qualified)
    return (record.get("validated") is True) and bool(mode_qualified)

def _emit_case_observations(
    journal: Any, plan: Mapping[str, Any], case: Mapping[str, Any],
    record: Mapping[str, Any], run_id: str, stage: str, *, rank: Any = None,
) -> None:
    if journal is None or record.get("status") not in {"ok", "unqualified"}:
        return
    split = str(case.get("split") or "train")
    identities = case.get("identities") if isinstance(case.get("identities"), Mapping) else {}
    boundary = _case_boundary(case, identities)
    node_shapes = record.get("node_shapes")
    row_rank = case.get("rank") if case.get("rank") is not None else rank
    plan_hw = plan.get("hardware")
    hw = (case.get("hardware") or case.get("sku") or plan.get("sku")
          or (plan_hw.get("sku") if isinstance(plan_hw, Mapping) else plan_hw) or plan.get("plan_id") or "subgraph")
    nodes = [n for n in (case.get("nodes") or ()) if isinstance(n, Mapping)]
    n0 = nodes[0] if nodes else {}
    obs_case = {**case, "hardware": hw,
                "implementation": case.get("implementation") or n0.get("implementation") or n0.get("builder") or n0.get("op") or case.get("archetype") or "subgraph",
                "dtype": require_declared_dtype(case if "dtype" in case else n0)}
    plan_key = case.get("plan_key") or case.get("canonical_key")
    if not plan_key and nodes:
        plan_key = {"nodes": nodes, "edges": case.get("edges") or []}
    requested_shape = case.get("shape")
    if not isinstance(requested_shape, Mapping):
        requested_shape = {str(n.get("node_id")): n.get("shape") or {} for n in nodes}
    physical_evidence = {"plan_key": plan_key, "requested_shape": requested_shape}
    obs_case.update(plan_key=plan_key, requested_shape=requested_shape)
    service = identities.get("service")
    mixed = service.get("mixed_domains") if isinstance(service, Mapping) and "mixed_domains" in service else case.get("mixed_domains")
    wb = case.get("work_bytes") if case.get("work_bytes") is not None else case.get("fabric_bytes")
    facets, base_timing = ("work", "resource", "work_unit", "active_units"), (None if record.get("eager_ran") is False else record.get("timing"))
    arms = [(a, t, g) for a, t, g in (("base", base_timing, None), ("base", record.get("eager"), "eager"), ("aclgraph", record.get("aclgraph"), "aclgraph")) if isinstance(t, Mapping)]
    emitted_rdzv: str | None = None
    for arm, arm_timing, graph in arms:
        capabilities = ({key: service.get(key) for key in facets} if isinstance(service, Mapping)
                        else ({"work": arm_timing.get("minimum_ms"), "resource": case.get("resource"),
                               "work_unit": case.get("work_unit"), "active_units": case.get("active_units")}
                              if case.get("work_unit") else {}))
        raw_rdzv = (
            arm_timing.get("collective_rendezvous")
            if "collective_rendezvous" in arm_timing
            else record.get("collective_rendezvous")
        )
        arm_rdzv = str(raw_rdzv).strip() if raw_rdzv else None
        if arm_rdzv and emitted_rdzv is None:
            emitted_rdzv = arm_rdzv
        for mode, mode_qualified, trial, repeat_index, repeat_us in timing_rows(arm_timing):
            execution: dict[str, Any] = {
                "mode": mode,
                "stage": stage,
                **({"graph": graph} if graph is not None else {}),
                **({"collective_rendezvous": arm_rdzv} if arm_rdzv else {}),
            }
            row_boundary = arm_timing["modes"][mode].get("boundary", boundary)
            row = observation_row(
                plan_id=plan.get("plan_id"), case=obs_case, run_id=f"{run_id}.{arm}.{mode}.t{trial}",
                split=split, boundary=row_boundary, timing_mode=mode, residency=str(case.get("residency") or "device"),
                trial=trial, repeat_index=repeat_index, rank=row_rank, duration_ms=float(repeat_us) / 1000.0,
                source=f"capture://bench-subgraph/{case.get('case_id')}/{arm}.{mode}.{trial}.{repeat_index}",
                arm=arm, sku=hw, validated=(record.get("validated") is True), qualified=_row_qualified(record, graph, mode_qualified),
                level=str(case.get("level") or "subgraph"), phase=case.get("phase"), execution=execution,
                work_bytes=wb, mixed_domains=mixed, route=case.get("route"), key=identities.get("primitive_key"),
                identity_override=identities.get("accuracy_identity"),
                service_identity=(service.get("identity") if isinstance(service, Mapping) else None),
                collective_rendezvous=arm_rdzv,
                **capabilities,
            )
            row["identity"]["boundary"] = row_boundary
            if node_shapes is not None:
                row["node_shapes"] = node_shapes
            journal.append(row)
    summary_rdzv = emitted_rdzv or (str(record.get("collective_rendezvous") or "").strip() or None)
    summary: dict[str, Any] = {**physical_evidence, "stage": stage, "timed_nodes": record.get("timed_nodes"), "outputs_agree": record.get("outputs_agree"),
                               **({"mixed_domains": bool(mixed)} if mixed is not None else {}),
                               **({"work_bytes": int(wb)} if int(wb or 0) > 0 else {}),
                               **({"collective_rendezvous": summary_rdzv} if summary_rdzv else {})}
    if node_shapes is not None:
        summary["node_shapes"] = node_shapes
    journal.append(case_complete_row(plan_id=plan.get("plan_id"), case_id=case.get("case_id"), run_id=run_id, sku=str(hw), status=str(record.get("status")), split=split, summary=summary))


def completion_key(record: Mapping[str, Any]) -> tuple[Any, str] | None:
    """Read a successful completion marker's physical identity."""
    if record.get("record_type") != CASE_COMPLETE_RECORD or record.get("status") != "ok":
        return None
    return physical_case_key(record.get("sku"), record.get("summary"))


def _trailing_line(handle: Any, size: int) -> bytes:
    """Read the final newline-terminated line via bounded backwards chunks."""
    position = size
    buffer = b""
    while True:
        read_size = min(_TAIL_CHUNK, position)
        position -= read_size
        handle.seek(position)
        buffer = handle.read(read_size) + buffer
        body = buffer[:-1] if buffer.endswith(JSONL_NEWLINE) else buffer
        index = body.rfind(JSONL_NEWLINE)
        if index >= 0:
            return body[index + len(JSONL_NEWLINE):]
        if position == 0:
            return body


def _torn_json_tail(exc: ValueError, raw: bytes) -> bool:
    if not raw.startswith(b"{"):
        return False
    if isinstance(exc, UnicodeDecodeError):
        return exc.reason == "unexpected end of data" and exc.end == len(raw)
    if not isinstance(exc, json.JSONDecodeError):
        return False
    suffix = exc.doc[exc.pos:].rstrip()
    if not suffix or exc.msg.startswith("Unterminated string"):
        return True
    if exc.msg == "Expecting value":
        return any(token.startswith(suffix) for token in ("true", "false", "null", "-"))
    return False


class ObservationJournal:
    """Append-only observation journal with torn-tail repair and resume scan."""

    def __init__(self, path: str | Path, *, lock_timeout_s: float | None = None) -> None:
        target = Path(path)
        self.path = target.parent.resolve() / target.name
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock_timeout_s = lock_timeout_s

    @contextmanager
    def _locked(self):
        lock_path = self.path.with_name(self.path.name + ".lock")
        with exclusive_lock(lock_path, require_os=True, timeout_s=self.lock_timeout_s) as held:
            if not held:
                raise ProfilerUsageError(f"bench_observation_lock_unavailable: {self.path}")
            try:
                path_stat = self.path.lstat()
            except FileNotFoundError:
                path_stat = None
            if path_stat is not None and (not stat.S_ISREG(path_stat.st_mode) or path_stat.st_nlink != 1):
                raise ProfilerUsageError(f"bench_observation_path_not_owned: {self.path}")
            yield

    def _verify_handle(self, fd: int) -> int:
        opened = os.fstat(fd)
        current = self.path.lstat()
        if (not stat.S_ISREG(current.st_mode) or opened.st_nlink != 1
                or not os.path.samestat(opened, current)):
            raise ProfilerUsageError(f"bench_observation_path_not_owned: {self.path}")
        return opened.st_size

    def repair(self) -> int:
        """Truncate a torn tail while holding the same lock used by append."""
        with self._locked():
            return self._repair_locked()

    def _repair_locked(self) -> int:
        if not self.path.exists():
            return 0
        with self.path.open("r+b") as handle:
            size = self._verify_handle(handle.fileno())
            if size == 0:
                return 0
            handle.seek(size - 1)
            terminated = handle.read(1) == JSONL_NEWLINE
            raw = _trailing_line(handle, size)
            offset = size - len(raw) - int(terminated)
            try:
                record = json.loads(raw.decode("utf-8"))
            except ValueError as exc:
                if terminated or not _torn_json_tail(exc, raw):
                    self._integrity_error(offset, exc)
                handle.truncate(offset)
                os.fsync(handle.fileno())
                return len(raw)
            self._validate_record(record, offset)
            if not terminated:
                handle.seek(size)
                handle.write(JSONL_NEWLINE)
                handle.flush()
                os.fsync(handle.fileno())
            return 0

    def _integrity_error(self, offset: int, cause: ValueError | None = None) -> None:
        raise ProfilerUsageError(f"bench_observation_integrity: {self.path} byte offset {offset}") from cause

    def _validate_record(self, record: Any, offset: int) -> None:
        if not isinstance(record, dict) or record.get("record_type") not in (
            OBSERVATION_RECORD, CASE_COMPLETE_RECORD, CASE_OUTCOME_RECORD,
        ):
            self._integrity_error(offset)
        if any(
            record.get(field) is not None and not isinstance(record[field], str)
            for field in ("sku", "run_id", "case_id")
        ) or not isinstance(record.get("plan_id"), (str, int, type(None))):
            self._integrity_error(offset)

    def _records_locked(self) -> Iterable[dict[str, Any]]:
        self._repair_locked()
        if not self.path.exists():
            return
        with self.path.open("rb") as handle:
            self._verify_handle(handle.fileno())
            offset = 0
            for raw in handle:
                try:
                    record = json.loads(raw.decode("utf-8"))
                except ValueError as exc:
                    self._integrity_error(offset, exc)
                self._validate_record(record, offset)
                offset += len(raw)
                yield record

    def records(self) -> Iterable[dict[str, Any]]:
        with self._locked():
            records = list(self._records_locked())
        yield from records

    def _migrate_completions(self, records: list[dict[str, Any]]) -> bool:
        evidence_by_run: dict[tuple[Any, ...], dict[tuple[Any, str], dict[str, Any]]] = {}
        migrated = False
        for record in records:
            plan_id, sku, run_id, case_id = (record.get(field) for field in ("plan_id", "sku", "run_id", "case_id"))
            provenance = (plan_id, sku, run_id, case_id)
            if record.get("record_type") == OBSERVATION_RECORD:
                key = physical_case_key(sku, record)
                if key is None or not isinstance(run_id, str) or not run_id:
                    continue
                evidence_by_run.setdefault(provenance, {})[key] = record
                # Older subgraph rows encode the parent run in the per-arm ID.
                arm_run = run_id.rsplit(".", 3)
                source = record.get("source")
                if (len(arm_run) == 4 and isinstance(source, str)
                        and source.startswith(f"capture://bench-subgraph/{case_id}/")
                        and arm_run[-1].startswith("t") and arm_run[-1][1:].isdigit()):
                    evidence_by_run.setdefault((plan_id, sku, arm_run[0], case_id), {})[key] = record
                continue
            if (record.get("record_type") != CASE_COMPLETE_RECORD or record.get("status") != "ok"
                    or completion_key(record) is not None):
                continue
            evidence = evidence_by_run.get(provenance, {})
            if not evidence and sku is None:
                evidence = evidence_by_run.get((None, sku, run_id, case_id), {})
            if len(evidence) != 1:
                raise ProfilerUsageError(
                    f"bench_observation_completion_unmigratable: {self.path} case={record.get('case_id')!r}"
                )
            observation = next(iter(evidence.values()))
            summary = record.get("summary")
            record["summary"] = {
                **(summary if isinstance(summary, Mapping) else {}),
                "plan_key": observation["plan_key"],
                "requested_shape": observation["requested_shape"],
            }
            migrated = True
        return migrated

    def _rewrite_locked(self, records: list[dict[str, Any]]) -> None:
        text = "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records)
        atomic_write_text(self.path, text, mode=_JOURNAL_MODE)

    def completed_keys(self) -> set[tuple[Any, str]]:
        with self._locked():
            records = list(self._records_locked())
            if self._migrate_completions(records):
                self._rewrite_locked(records)
            return {key for record in records if (key := completion_key(record)) is not None}

    def purge_incomplete_cases(self) -> int:
        """Drop rows from an in-flight case that never reached case_complete."""
        with self._locked():
            return self._purge_locked()

    def _purge_locked(self) -> int:
        records = list(self._records_locked())
        migrated = self._migrate_completions(records)
        complete = {key for record in records if (key := completion_key(record)) is not None}
        kept = []
        for record in records:
            if record.get("record_type") != OBSERVATION_RECORD:
                kept.append(record)
                continue
            key = physical_case_key(record.get("sku"), record)
            if key is None:
                raise ProfilerUsageError(
                    f"bench_observation_identity_unmigratable: {self.path} case={record.get('case_id')!r}"
                )
            if key in complete:
                kept.append(record)
        removed = len(records) - len(kept)
        if removed or migrated:
            self._rewrite_locked(kept)
        return removed

    def append(self, record: Mapping[str, Any]) -> None:
        line = json.dumps(dict(record), ensure_ascii=False, sort_keys=True) + "\n"
        with self._locked():
            self._repair_locked()
            descriptor = os.open(
                self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0),
                _JOURNAL_MODE,
            )
            try:
                self._verify_handle(descriptor)
                payload = line.encode("utf-8")
                if os.write(descriptor, payload) != len(payload):
                    raise OSError("short observation journal write")
                os.fsync(descriptor)
            finally:
                os.close(descriptor)


__all__ = [
    "CASE_COMPLETE_RECORD", "CASE_OUTCOME_RECORD", "DEFAULT_ARM", "EXPERIMENT_SHAPE_KEYS",
    "IDENTITY_FIELDS", "KV_LEN_CONTRACT", "OBSERVATION_RECORD", "OBSERVATION_SCHEMA", "OBSERVATION_SCHEMA_V2",
    "ObservationJournal", "PRIMITIVE_KEY_FIELDS", "case_complete_row", "case_outcome_row_v2",
    "completion_key", "identity", "observation_row", "observation_row_v2", "physical_case_key",
    "primitive_key", "sample_id", "timing_rows",
]
