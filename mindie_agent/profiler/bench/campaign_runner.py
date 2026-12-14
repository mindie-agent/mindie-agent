# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Unified incremental silicon benchmark campaign runner (dynamic HBM envelope, S0/S1).

[Role]
  Execute ``mindie-bench-plan/2`` and legacy ``mindie-bench-subgraph-plan/1``
  plans against a version-fingerprinted ``CampaignStore``, running ONLY the
  unmeasured delta inside dynamic device HBM envelopes with verified
  cold-HBM eviction, traced ``busy_union`` vs ``elapsed_span`` labeling,
  multi-node S1 collective topology validation, guarded ``abi_rejection``
  execution, exact multiset conservation, and sealed ``mindie-bench-campaign/1``
  publication.  Also serves the thin ``bench sku`` CLI alias via ``l0_presets``.

[Invariants]
  * Pure CPU at import time (``DEV-ZERO-CTX``); imports ``torch`` /
    ``torch_npu`` lazily only during live execution.
  * Strips ``sim_reference`` and any ``predicted_*`` keys at ingress (after
    verifying ``plan_sha256``) and enforces outbound ``portable_receipt()``.
  * Never silently runs ``inter_node`` collective tiers on loopback; topology
    mismatch returns explicit ``status="unsupported"``.
  * Labels ``clock_operator="busy_union"`` ONLY when traced device kernel
    intervals are provided; raw event-pair/ACLGraph spans are ``elapsed_span``.
  * Conserves ``len(cases) + len(blocked_cases) + len(worker_diagnostics) ==
    len(planned_cases)`` with non-null integer ``rank`` on every row.

[Timeouts & Locks]
  Propagates ``TimeoutError`` on every guarded boundary; delegates bucket
  locking to ``CampaignStore`` (``storage_locks.exclusive_lock``).

[Side-Effect Policy]
  Writes immutable run shards under ``<campaign_dir>/buckets/<env_fp>/runs/``,
  atomically updates ``index.json`` and ``campaign_manifest.json`` via
  ``os.replace``, and optionally writes ``--out``.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import socket
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from functools import wraps
from itertools import accumulate
from pathlib import Path
from typing import Any

from ...contracts.codec import CODEC, load_json
from ...contracts.digest import parse_sha256sums, verify_digest
from ...contracts.ir import ExecutionPlan, TimingProtocolSpec
from ...contracts.matrix import SUBGRAPH_PLAN_SCHEMA, verify_bench_plan_wire
from ...core.io import safe_read_bounded
from ...core.outcome import ExitCode, PreconditionError
from ..abi.hardware_presets import resolve_hardware_sku
from ..capture.lease_receipt import (
    LEASE_USAGE_EXIT_CODE,
    LeaseReceiptError,
    add_lease_arguments,
    build_standalone_override_env,
    effective_allowed_phy_ids,
    lease_receipt_metadata,
    resolve_lease_overlay,
    scoped_lease_env,
)
from ..capture.thermal_guard import review_telemetry_window
from ..sources import _dfx_trace
from ..sources.events import ProfilerUsageError
from .abi import resolve_allowed_phy_ids
from .abi_portable import capture_uri, portable_receipt, strip_caller_predictions
from .campaign_store import (
    CAMPAIGN_SCHEMA,
    PLAN_V2_SCHEMA,
    CampaignStore,
    canonical_case_id,
    canonical_key_digest,
    load_training_manifest_freeze,
    seal_case_raw_sha256,
    seal_payload,
    sha256_canonical,
    stream_shards_sha256,
    synthesize_canonical_key_from_v1_case,
    verify_case_canonical_key,
)
from .env_fingerprint import (
    CACHE_PARTITIONS,
    CPU_SMOKE_PROTOCOL_ID,
    DEFAULT_TIMING_PROTOCOL_ID,
    _bounded_run,
    _resolve_npu_smi_card_chip,
    _select_chip_section,
    classify_npu_smi_clock_sample,
    infer_soc_arch,
    is_live_clock_source,
    probe_env_fingerprint,
    validate_clock_band,
)
from .l0_presets import BASE_DTYPES, DAV_2201, build_l0_plan
from .observations import (
    ObservationJournal,
    _emit_case_observations,
    case_outcome_row_v2,
    observation_row_v2,
    timing_rows,
)
from .operators import BenchUnmodeledOperatorError, build_operator_enqueue
from .operators_common import (
    bootstrap_vllm_ascend_custom_op_env,
    matmul_flops,
    require_declared_dtype,
    shape_of,
    validate_dtype_for_arch,
)
from .planner import (
    BackendCapabilities,
    GangPlan,
    compile_gang,
    compile_wire_case,
    timed_leaf_for_rank,
)
from .profiles import profile_section
from .qualify import require_silicon
from .subgraph_runtime import (
    DECODE_GRAPH_POLICY,
    DEFAULT_EXECUTION_MODES,
    InvalidSubgraphSelection,
    OperatorExecutor,
    TorchJointRuntime,
    _compiled_handle,
    _empty_device_cache,
    _included,
    _is_oom_error,
    _make_probe_reducer,
    bench_cases,
    bench_progress,
    bench_stage,
    execute_joint_case,
    execute_local_case,
    is_collective,
    rank_call,
    resolve_case_execution_modes,
    set_rank_device,
    topological_order,
)
from .timing import (
    CLOCK_OPERATOR_BUSY_UNION,
    CLOCK_OPERATOR_ELAPSED_SPAN,
    COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE,
    HOST_FALLBACK,
    MIB,
    MeasurementProtocol,
    _positive_int,
    calibrate_blocker,
    case_over_budget,
    estimate_working_set_bytes,
    make_l2_flush_op,
    measure_peak_allocated_bytes,
    reset_peak_memory_stats,
)
from .timing_ring import BLOCKER_UNIT_SIZES, make_blocker_unit_op, resolve_l2_bytes

PLAN_V1_SCHEMA = SUBGRAPH_PLAN_SCHEMA
SUBGRAPH_RUN_SCHEMA = "mindie-bench-subgraph-run/1"
SUBGRAPH_NODE_SCHEMA = "mindie-bench-subgraph-node/1"
SUBGRAPH_STAGES = ("s0_local", "s1_joint")
SUBGRAPH_EXECUTION_MODES = ("eager", "aclgraph")
SUBGRAPH_EDGE_KINDS = ("stream", "wait", "data")
SUBGRAPH_NODE_KINDS = ("operator", "collective", "boundary")
_CAMPAIGN_CFG = profile_section("campaign")
_SUBGRAPH_CFG = profile_section("subgraph")
_TIMING_CFG = profile_section("timing")
_RUN_ID_CHARS = int(_CAMPAIGN_CFG["run_id_chars"])
_RUN_SUFFIX_CHARS = int(_CAMPAIGN_CFG["dirty_hash_chars"])
_CAMP_ID_CHARS = int(_CAMPAIGN_CFG["campaign_id_chars"])
_REASON_LIMIT = int(_CAMPAIGN_CFG["max_text_chars"])
_DEFAULT_MASTER_PORT = int(_CAMPAIGN_CFG["default_master_port"])
_RDZV_TIMEOUT_S = float(_CAMPAIGN_CFG["rendezvous_timeout_s"])
_EXIT_ERR = int(_CAMPAIGN_CFG["exit_error"])
_EXIT_UNAVAIL = int(_CAMPAIGN_CFG["exit_torch_unavailable"])
MAX_PLAN_BYTES = int(_SUBGRAPH_CFG["max_plan_bytes"])
_MAX_PLAN_BYTES = MAX_PLAN_BYTES
MAX_CASES = int(_SUBGRAPH_CFG["max_cases"])
MAX_NODES = int(_SUBGRAPH_CFG["max_nodes"])
MAX_EDGES = int(_SUBGRAPH_CFG["max_edges"])
MAX_WORLD = int(_SUBGRAPH_CFG["max_world"])
_CASE_GC_INTERVAL = int(_SUBGRAPH_CFG["graph_gc_interval"])
_LOOPBACK_HOSTS = frozenset({"", "127.0.0.1", "localhost", "::1"})


def _verify_and_strip_plan(raw_plan: Mapping[str, Any]) -> dict[str, Any]:
    try:
        plan_sha = verify_bench_plan_wire(raw_plan)
    except (TypeError, ValueError) as exc:
        raise ProfilerUsageError(str(exc)) from exc
    clean = strip_caller_predictions(dict(raw_plan))
    clean["plan_sha256"] = plan_sha
    return clean


def _normalize_wire_edges(raw_edges: Any) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for edge in raw_edges or ():
        if isinstance(edge, Mapping):
            out.append({
                "from": str(edge.get("from") or ""),
                "to": str(edge.get("to") or ""),
                "kind": str(edge.get("kind") or "data"),
            })
        elif isinstance(edge, (list, tuple)) and len(edge) >= 2:
            out.append({
                "from": str(edge[0]),
                "to": str(edge[1]),
                "kind": str(edge[2]) if len(edge) > 2 and edge[2] else "data",
            })
    return out


def _unrealized_stride_or_offset_reason(key: Mapping[str, Any]) -> str | None:
    offsets = key.get("storage_offsets")
    if isinstance(offsets, Mapping):
        for name, off in sorted(offsets.items()):
            if isinstance(off, int) and not isinstance(off, bool) and off != 0:
                return f"unrealized_storage_offset:{name}={off}"
    strides = key.get("strides")
    if isinstance(strides, Mapping):
        for name, dims in sorted(strides.items()):
            if not isinstance(dims, (list, tuple)) or not dims:
                continue
            vals = [int(v) for v in dims]
            if vals[-1] != 1 or any(vals[i] < vals[i + 1] for i in range(len(vals) - 1)):
                return f"unrealized_non_contiguous_stride:{name}={vals}"
    return None


def _validate_all_case_dtypes(case: Mapping[str, Any], soc_arch: str) -> None:
    seen: set[str] = set()
    key = case.get("canonical_key") if isinstance(case.get("canonical_key"), Mapping) else {}
    dtypes_map = key.get("dtypes") if isinstance(key.get("dtypes"), Mapping) else {}
    for val in dtypes_map.values():
        if isinstance(val, str) and val.strip():
            seen.add(val.strip())
    for field in ("dtype", "weight_dtype", "cache_dtype", "kv_dtype", "output_dtype"):
        val = case.get(field)
        if isinstance(val, str) and val.strip():
            seen.add(val.strip())
    for node in case.get("nodes") or ():
        if not isinstance(node, Mapping):
            continue
        for field in ("dtype", "weight_dtype", "cache_dtype", "kv_dtype", "output_dtype"):
            val = node.get(field)
            if isinstance(val, str) and val.strip():
                seen.add(val.strip())
        shp = node.get("shape") if isinstance(node.get("shape"), Mapping) else {}
        for field in ("dtype", "kv_dtype", "cache_dtype", "weight_dtype"):
            val = shp.get(field)
            if isinstance(val, str) and val.strip():
                seen.add(val.strip())
    for dt in sorted(seen):
        validate_dtype_for_arch(dt, soc_arch)


def _endpoint_host(endpoint: str) -> str:
    raw = str(endpoint or "").strip()
    if raw.startswith("[") and "]" in raw:
        return raw[1 : raw.index("]")].strip().lower()
    if ":" in raw:
        return raw.rsplit(":", 1)[0].strip().lower()
    return raw.lower()


def _plan_source(target: Path) -> tuple[Path, Path, str | None]:
    directory = target.is_dir()
    root = target if directory else target.parent
    manifest = root / "SHA256SUMS"
    if not directory:
        try:
            manifest.lstat()
        except FileNotFoundError:
            target = target.resolve()
            return target, target.parent, None

    sums = safe_read_bounded(manifest, root=root, max_bytes=_MAX_PLAN_BYTES)
    if sums.truncated:
        raise ProfilerUsageError("bench_plan_checksum_manifest_too_large: SHA256SUMS")
    entries: dict[Path, str] = {}
    for name, digest in parse_sha256sums(sums.data.decode("utf-8")).items():
        member = Path(name)
        if not member.parts or member.is_absolute() or ".." in member.parts or any(c in name for c in "\\:\x00"):
            raise ProfilerUsageError(f"bench_plan_checksum_path_invalid: {name!r}")
        if member in entries:
            raise ProfilerUsageError(f"bench_plan_checksum_path_duplicate: {name!r}")
        entries[member] = digest

    if directory:
        plans = [member for member in entries if member.suffix.lower() == ".json"]
        if len(plans) != 1:
            raise ProfilerUsageError(
                "SHA256SUMS must list one JSON plan for directory input. Pass a plan file to select it."
            )
        target = root / plans[0]
    member = target.relative_to(root)
    if member not in entries:
        raise ProfilerUsageError(f"bench_plan_checksum_missing: {member.as_posix()} is absent from SHA256SUMS")
    return target, root, entries[member]


def _load_raw_plan_json(path: str | Path) -> dict[str, Any]:
    try:
        target, root, expected = _plan_source(Path(path))
        plan = safe_read_bounded(target, root=root, max_bytes=_MAX_PLAN_BYTES)
        if plan.truncated:
            raise ProfilerUsageError("bench_plan_too_large")
        if expected is not None and not verify_digest(expected, hashlib.sha256(plan.data).hexdigest()):
            raise ProfilerUsageError(f"bench_plan_checksum_mismatch: {target.name} differs from SHA256SUMS")
        raw = load_json(plan.data, max_bytes=_MAX_PLAN_BYTES)
    except TimeoutError:
        raise
    except (OSError, ValueError, PreconditionError) as exc:
        raise ProfilerUsageError(f"bench_plan_invalid: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ProfilerUsageError("bench_plan_invalid: expected JSON object")
    return dict(raw)


def load_campaign_plan(path: str | Path) -> dict[str, Any]:
    """Verify the plan against any directory ``SHA256SUMS`` and its JSON seal."""
    return normalize_plan(_load_raw_plan_json(path))


def _verify_effective_node(case: Mapping[str, Any], key: Mapping[str, Any]) -> None:
    nodes = case.get("nodes") or ()
    require_silicon(case.get("simulated") is True or any(node.get("simulated") is True for node in nodes))
    if len(nodes) != 1:
        return
    node = nodes[0]
    fields = {"builder": "bench_builder", "upstream_abi": "upstream_abi",
              "abi_backend": "abi_backend", "shape": "canonical_shapes"}
    for field, key_field in fields.items():
        if node.get(field) and node[field] != key[key_field]:
            raise ProfilerUsageError(f"bench_effective_key_mismatch: {field}")
    for field in ("dtypes", "layouts", "strides", "storage_offsets"):
        if any(value != key[field].get(name) for name, value in (node.get(field) or {}).items()):
            raise ProfilerUsageError(f"bench_effective_key_mismatch: {field}")
    for field, slot in (("dtype", "input"), ("output_dtype", "output"), ("weight_dtype", "weight"),
                        ("kv_dtype", "cache"), ("cache_dtype", "cache")):
        if node.get(field) and key["dtypes"].get(slot) and node[field] != key["dtypes"][slot]:
            raise ProfilerUsageError(f"bench_effective_key_mismatch: {field}")


def _compile_campaign(plan: Mapping[str, Any], stage: str, world_size: int) -> GangPlan:
    caps = BackendCapabilities()
    timing = dict(plan.get("timing_protocol") or {})
    timing.setdefault("protocol_version", "profiler-collective-plan/2")
    cases = tuple(compile_wire_case(case, world_size, stage=stage, caps=caps,
                                    declaration=timing) for case in plan["cases"])
    return compile_gang(cases, caps)


def _normalize_v1_residency(item: Mapping[str, Any]) -> dict[str, Any]:
    case = dict(item)
    legacy_hbm = case.pop("hbm_bytes", None)
    if legacy_hbm is not None:
        case.setdefault("resident_hbm_bytes", legacy_hbm)
    return case


def normalize_plan(raw_plan: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize both ``mindie-bench-plan/2`` and ``mindie-bench-subgraph-plan/1`` plans."""
    clean = _verify_and_strip_plan(raw_plan)
    schema = str(clean.get("schema") or "")
    sku = str(clean.get("sku") or (clean.get("hardware") if isinstance(clean.get("hardware"), str) else "") or "unknown")
    soc_arch = str(clean.get("soc_arch") or infer_soc_arch(sku))
    raw_cases = clean.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ProfilerUsageError("bench_plan_cases_missing")

    normalized: list[dict[str, Any]] = []
    if schema == PLAN_V2_SCHEMA:
        for idx, item in enumerate(raw_cases):
            if not isinstance(item, Mapping):
                raise ProfilerUsageError("bench_plan_case_invalid")
            digest, case_id, key = verify_case_canonical_key(item)
            _verify_effective_node(item, key)
            case = dict(item)
            case["canonical_key"] = key
            case["canonical_key_digest"] = digest
            case["case_id"] = case_id
            case.setdefault("acquisition_uid", f"acq-{idx + 1:04d}")
            case.setdefault("boundary", "device_kernel")
            case.setdefault("split", "train")
            case["capture_mode"] = key["capture_mode"]
            case["residency"] = key["residency"]
            case["execution_modes"] = [key["capture_mode"]]
            case["edges"] = _normalize_wire_edges(case.get("edges"))
            shape = key["canonical_shapes"]
            if key["bench_builder"] == "matmul" and {"m", "k", "n"} <= shape.keys():
                case["work_flops"] = matmul_flops(*(int(shape[axis]) for axis in ("m", "k", "n")))
            extra_comm: dict[str, Any] = {}
            if key.get("ordered_rank_placement") is not None:
                extra_comm["group_ranks"] = list(key["ordered_rank_placement"])
            if key.get("split_sizes") is not None:
                extra_comm["send_splits"] = list(key["split_sizes"])
                extra_comm["split_sizes"] = list(key["split_sizes"])
            extra_kv: dict[str, Any] = {}
            if key.get("kv_kernel_block_size") is not None:
                extra_kv["kv_kernel_block_size"] = int(key["kv_kernel_block_size"])
            if key.get("kv_allocator_block_size") is not None:
                extra_kv["kv_allocator_block_size"] = int(key["kv_allocator_block_size"])
            cache_dt = key["dtypes"].get("cache")
            if cache_dt:
                extra_kv["kv_dtype"] = str(cache_dt)
            cache_lay = key["layouts"].get("cache")
            if cache_lay:
                extra_kv["cache_layout"] = str(cache_lay)
            key_attrs = key.get("op_attrs") if isinstance(key.get("op_attrs"), Mapping) else {}
            if key_attrs.get("phase"):
                extra_kv["phase"] = str(key_attrs["phase"])
            if key.get("aclgraph_padded_bucket") is not None:
                extra_kv["aclgraph_padded_bucket"] = int(key["aclgraph_padded_bucket"])
            if case.get("work_flops") is not None:
                extra_kv["work_flops"] = case["work_flops"]
            if case.get("work_bytes") is not None:
                extra_kv["work_bytes"] = case["work_bytes"]
            operands = {
                field: dict(key[field])
                for field in ("dtypes", "layouts", "strides", "storage_offsets")
            }
            if not case.get("nodes"):
                case["nodes"] = [{
                    "node_id": "n0",
                    "boundary": case["boundary"],
                    "kind": "collective" if key["kind"] == "collective" else "operator",
                    "builder": key["bench_builder"],
                    "op": key["bench_builder"],
                    "upstream_abi": key["upstream_abi"],
                    "abi_backend": key["abi_backend"],
                    **({"dtype": key["dtypes"]["input"]} if "input" in key["dtypes"] else {}),
                    "layout": str(key["layouts"].get("input") or "ND"),
                    **operands,
                    "shape": dict(key["canonical_shapes"]),
                    **({"page_geometry": key["page_geometry"]} if key.get("page_geometry") is not None else {}),
                    **({"group_list": list(key["per_expert_token_counts"])} if key.get("per_expert_token_counts") is not None else {}),
                    **extra_kv,
                    **extra_comm,
                }]
                case.setdefault("timed_boundary", {"include": ["n0"]})
            elif len(case["nodes"]) == 1 and isinstance(case["nodes"][0], Mapping):
                node = dict(case["nodes"][0])
                node.setdefault("node_id", "n0")
                node.setdefault("boundary", case["boundary"])
                node.setdefault("kind", "collective" if key["kind"] == "collective" else "operator")
                node.setdefault("builder", key["bench_builder"])
                node.setdefault("op", key["bench_builder"])
                node.setdefault("upstream_abi", key["upstream_abi"])
                node.setdefault("abi_backend", key["abi_backend"])
                if "input" in key["dtypes"]:
                    node.setdefault("dtype", key["dtypes"]["input"])
                node.setdefault("layout", str(key["layouts"].get("input") or "ND"))
                node.update(operands)  # Explicit entries were verified against the key.
                if not node.get("shape"):
                    node["shape"] = dict(key["canonical_shapes"])
                if node.get("page_geometry") is None and key.get("page_geometry") is not None:
                    node["page_geometry"] = key["page_geometry"]
                if node.get("group_list") is None and key.get("per_expert_token_counts") is not None:
                    node["group_list"] = list(key["per_expert_token_counts"])
                for ek, ev in extra_kv.items():
                    node.setdefault(ek, ev)
                if key["bench_builder"] == "matmul" and "work_flops" in extra_kv:
                    node["work_flops"] = extra_kv["work_flops"]
                for ck, cv in extra_comm.items():
                    node.setdefault(ck, cv)
                case["nodes"] = [node]
            counts = key["per_expert_token_counts"]
            if key["bench_builder"] == "grouped_matmul" and counts is not None and len(case["nodes"]) == 1:
                # Canonical counts must describe the actual distribution even when a node uses prefix sums.
                node = case["nodes"][0]
                mode = node.setdefault("group_list_type", 1)
                expected = list(accumulate(counts)) if mode == 0 else counts
                if (type(mode) is not int or mode not in (0, 1)
                        or not isinstance(node["group_list"], (list, tuple)) or list(node["group_list"]) != expected):
                    raise ProfilerUsageError("bench_effective_key_mismatch: group_list")
            normalized.append(case)
    else:
        plan_modes = list(clean.get("execution_modes") or ["eager"])
        reverse_index = clean.get("reverse_index", {})
        normalized_index = {}
        for idx, item in enumerate(raw_cases):
            if not isinstance(item, Mapping):
                raise ProfilerUsageError("bench_plan_case_invalid")
            if "canonical_key" in item:
                raise ProfilerUsageError("bench_subgraph_v1_cannot_represent_v2_canonical_key")
            modes = list(item.get("execution_modes") or plan_modes)
            residency = str(item.get("residency") or "cold_hbm")
            for mode in modes:
                key = synthesize_canonical_key_from_v1_case(
                    item, sku=sku, soc_arch=soc_arch, capture_mode=str(mode), residency=residency
                )
                digest = canonical_key_digest(key)
                case_id = canonical_case_id(key)
                case = _normalize_v1_residency(item)
                case["legacy_case_id"] = str(item.get("case_id") or f"v1-{idx}")
                case["acquisition_uid"] = str(item.get("acquisition_uid") or f"acq-v1-{idx + 1:04d}-{mode}")
                case["case_id"] = case_id
                refs = reverse_index.get(item.get("case_id"), [])
                if refs:
                    normalized_index[case_id] = refs
                case["edges"] = _normalize_wire_edges(case.get("edges"))
                case["canonical_key_digest"] = digest
                case["canonical_key"] = key
                case["capture_mode"] = key["capture_mode"]
                case["residency"] = key["residency"]
                case["execution_modes"] = [key["capture_mode"]]
                case.setdefault("boundary", "device_kernel")
                case.setdefault("split", "train")
                normalized.append(case)
        clean["reverse_index"] = normalized_index

    clean["sku"] = sku
    clean["soc_arch"] = soc_arch
    clean["cases"] = normalized
    clean.setdefault("cache_partition", "shared")
    clean.setdefault("stage", "s0_local")
    return clean


def _local_node_token() -> str:
    raw = f"{socket.gethostname()}:{os.environ.get('NODE_RANK', '')}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:_RUN_ID_CHARS]


def _call_all_gather(
    dist: Any, out: list[Any], obj: Any, *, group_id: str, group: Any = None
) -> None:
    gather = getattr(dist, "all_gather_object", None)
    if not callable(gather):
        raise ProfilerUsageError("bench_all_gather_object_unavailable")
    if group is not None:
        rank_call(group_id, "all_gather_object", None, gather, out, obj, group=group)
    elif group_id == "world":
        rank_call(group_id, "all_gather_object", None, gather, out, obj)
    else:
        raise ProfilerUsageError(f"bench_all_gather_group_unavailable: {group_id}")


def _realized_node_ids(
    runtime: Any,
    world_size: int,
    explicit_node_ids: Sequence[str] | None,
) -> list[str] | None:
    if explicit_node_ids is not None:
        return [str(item) for item in explicit_node_ids if str(item).strip()]
    dist = getattr(runtime, "dist", None) if runtime is not None else None
    if world_size > 1 and dist is not None and callable(getattr(dist, "all_gather_object", None)):
        gathered: list[Any] = [None] * int(world_size)
        gathered = _world_control_gather(runtime, world_size, _local_node_token())
        tokens = [str(item) for item in gathered if item is not None and str(item).strip()]
        if len(tokens) == int(world_size):
            return tokens
    local_world = os.environ.get("LOCAL_WORLD_SIZE")
    if local_world and local_world.strip():
        try:
            local_size = int(local_world)
        except ValueError as exc:
            raise ValueError(f"invalid_local_world_size_env:LOCAL_WORLD_SIZE={local_world!r}") from exc
        if local_size < 1:
            raise ValueError(f"invalid_local_world_size_env:LOCAL_WORLD_SIZE={local_world!r}")
        if local_size >= int(world_size):
            return [_local_node_token()] * max(1, int(world_size))
    return None


def verify_collective_topology(
    case: Mapping[str, Any],
    *,
    world_size: int = 1,
    nnodes: int = 1,
    master_addr: str = "127.0.0.1",
    realized_rank_placement: Sequence[int] | None = None,
    realized_link_tiers: Sequence[str] | None = None,
    realized_node_ids: Sequence[str] | None = None,
    require_node_evidence: bool = False,
) -> tuple[bool, str | None]:
    """Validate realized multi-node/rank topology against declared placement & link tiers."""
    key = case.get("canonical_key") if isinstance(case.get("canonical_key"), Mapping) else {}
    kind = str(key.get("kind") or case.get("kind") or "operator")
    placement = key.get("ordered_rank_placement")
    tiers = key.get("link_tiers")
    is_comm = kind in {"collective", "fabric"} or bool(placement) or bool(tiers)
    if not is_comm:
        return True, None
    tier_set = {str(t).strip().lower() for t in (tiers or ())}
    if "inter_node" in tier_set:
        host = str(master_addr or "").strip().lower()
        if int(nnodes) < 2 or host in _LOOPBACK_HOSTS:
            return False, "inter_node_requires_multi_node_rendezvous"
        if realized_node_ids is not None:
            distinct_nodes = {str(item).strip() for item in realized_node_ids if str(item).strip()}
            if len(distinct_nodes) < 2:
                return False, "inter_node_requires_multiple_distinct_nodes"
        elif require_node_evidence:
            return False, "inter_node_missing_realized_node_evidence"
    if placement is not None:
        required = [int(r) for r in placement]
        if int(world_size) < len(required):
            return False, f"world_size_below_ordered_rank_placement:{world_size}<{len(required)}"
        if realized_rank_placement is not None:
            realized = [int(r) for r in realized_rank_placement]
            if realized != required:
                return False, f"realized_rank_placement_mismatch:{realized}!={required}"
    if tiers is not None and realized_link_tiers is not None:
        realized_tiers = {str(t).strip().lower() for t in realized_link_tiers}
        missing = sorted(tier_set - realized_tiers)
        if missing:
            return False, f"realized_link_tiers_missing:{','.join(missing)}"
    return True, None


def build_torchrun_command(
    *,
    plan_path: str | Path,
    campaign_dir: str | Path,
    world_size: int,
    nnodes: int = 1,
    node_rank: int = 0,
    master_addr: str | None = None,
    master_port: int = _DEFAULT_MASTER_PORT,
    rdzv_backend: str = "c10d",
    rdzv_endpoint: str | None = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Build a multi-node-capable ``torchrun`` rendezvous command (never hardcodes loopback on multi-node)."""
    if int(world_size) < 1 or int(nnodes) < 1:
        raise ProfilerUsageError("bench_torchrun_topology_invalid")
    if int(nnodes) > 1:
        eff_host = _endpoint_host(rdzv_endpoint) if rdzv_endpoint else str(master_addr or "").strip().lower()
        if eff_host in _LOOPBACK_HOSTS:
            raise ProfilerUsageError(
                "bench_multinode_master_addr_required: inter-node torchrun requires a non-loopback --master-addr or --rdzv-endpoint"
            )
        if int(world_size) % int(nnodes) != 0:
            raise ProfilerUsageError("bench_torchrun_world_not_divisible_by_nnodes")
    nproc = max(1, int(world_size) // int(nnodes))
    addr = str(master_addr or "127.0.0.1")
    cmd = [
        "torchrun",
        f"--nnodes={int(nnodes)}",
        f"--node-rank={int(node_rank)}",
        f"--nproc-per-node={nproc}",
        f"--rdzv-backend={rdzv_backend}",
    ]
    if rdzv_endpoint:
        cmd.append(f"--rdzv-endpoint={rdzv_endpoint}")
    else:
        cmd.extend([f"--master-addr={addr}", f"--master-port={int(master_port)}"])
    cmd.extend([
        "-m", "mindie_agent.profiler", "bench", "run-plan",
        "--plan", str(plan_path),
        "--campaign-dir", str(campaign_dir),
        "--world-size", str(int(world_size)),
        "--nnodes", str(int(nnodes)),
        "--node-rank", str(int(node_rank)),
        "--master-addr", addr,
        "--master-port", str(int(master_port)),
        *list(extra_args),
    ])
    return cmd


def _primary_mode_summary(
    record: Mapping[str, Any],
    capture_mode: str,
    *,
    requested_timing_mode: str | None = None,
) -> tuple[str, Mapping[str, Any]]:
    arm = record.get("aclgraph") if capture_mode == "aclgraph" else (record.get("eager") or record.get("timing"))
    if not isinstance(arm, Mapping):
        arm = record.get("timing") if isinstance(record.get("timing"), Mapping) else {}
    modes = arm.get("modes") if isinstance(arm.get("modes"), Mapping) else {}
    if requested_timing_mode and requested_timing_mode in modes and isinstance(modes[requested_timing_mode], Mapping):
        return str(requested_timing_mode), modes[requested_timing_mode]
    for pref in ("stream_saturated", "eager", HOST_FALLBACK):
        if pref in modes and isinstance(modes[pref], Mapping):
            return pref, modes[pref]
    for name, summary in modes.items():
        if isinstance(summary, Mapping):
            return str(name), summary
    return capture_mode, {}


def _build_blocked_entry(
    case: Mapping[str, Any],
    *,
    status: str,
    rank: int,
    observed_clock_mhz: float | None,
    clock_operator: str = CLOCK_OPERATOR_ELAPSED_SPAN,
    abi_rejected: bool = False,
    abi_error: str | None = None,
    reason: str | None = None,
    unmodeled_hint: Mapping[str, Any] | None = None,
    actual_shape: Mapping[str, Any] | None = None,
    hbm_peak_bytes: int | None = None,
    training_manifest_sha256: str | None = None,
    run_id: str | None = None,
    home: str | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "acquisition_uid": str(case["acquisition_uid"]),
        "case_id": str(case["case_id"]),
        "canonical_key_digest": str(case["canonical_key_digest"]),
        "boundary": str(case.get("boundary") or "device_kernel"),
        "split": str(case.get("split") or "train"),
        "capture_mode": str(case.get("capture_mode") or "eager"),
        "residency": str(case.get("residency") or "cold_hbm"),
        "status": str(status),
        "abi_rejected": bool(abi_rejected),
        "abi_error": abi_error,
        "reason": reason,
        "unmodeled_hint": dict(unmodeled_hint) if isinstance(unmodeled_hint, Mapping) else None,
        "stats_us": None,
        "measured_ns": None,
        "observed_clock_mhz": observed_clock_mhz,
        "clock_operator": clock_operator,
        "rank": int(rank),
        "actual_executed_shape": dict(actual_shape or {}),
        "hbm_peak_bytes": hbm_peak_bytes,
        "qualified": False,
        "cache_status": "measured",
    }
    if run_id is not None:
        entry["measured_in_run_id"] = str(run_id)
        entry["run_shard"] = f"runs/{run_id}.jsonl"
    if training_manifest_sha256 is not None:
        entry["training_manifest_sha256"] = training_manifest_sha256
    clean = portable_receipt(entry, home=os.environ.get("HOME") if home is None else home)
    return seal_case_raw_sha256(clean)


def _build_skipped_non_participant_entry(
    case: Mapping[str, Any],
    *,
    rank: int,
    participating_ranks: Sequence[int],
    observed_clock_mhz: float | None,
    run_id: str | None = None,
    home: str | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "acquisition_uid": str(case["acquisition_uid"]),
        "case_id": str(case["case_id"]),
        "canonical_key_digest": str(case["canonical_key_digest"]),
        "boundary": str(case.get("boundary") or "device_kernel"),
        "split": str(case.get("split") or "train"),
        "capture_mode": str(case.get("capture_mode") or "eager"),
        "residency": str(case.get("residency") or "cold_hbm"),
        "status": "skipped_non_participant",
        "non_participant": True,
        "participating_ranks": [int(r) for r in participating_ranks],
        "abi_rejected": False,
        "abi_error": None,
        "reason": None,
        "unmodeled_hint": None,
        "stats_us": None,
        "measured_ns": None,
        "observed_clock_mhz": observed_clock_mhz,
        "clock_operator": CLOCK_OPERATOR_ELAPSED_SPAN,
        "rank": int(rank),
        "actual_executed_shape": {},
        "hbm_peak_bytes": None,
        "qualified": True,
        "cache_status": "skipped",
    }
    if run_id is not None:
        entry["measured_in_run_id"] = str(run_id)
        entry["run_shard"] = f"runs/{run_id}.jsonl"
    clean = portable_receipt(entry, home=os.environ.get("HOME") if home is None else home)
    return seal_case_raw_sha256(clean)


def _execute_abi_rejection_case(
    case: Mapping[str, Any],
    *,
    executor: Any,
    torch: Any,
    torch_npu: Any,
    soc_arch: str,
    rank: int,
    observed_clock_mhz: float | None,
    run_id: str,
    home: str | None = None,
) -> tuple[dict[str, Any], bool]:
    """Run ``split='abi_rejection'`` in a guarded try/except (propagating ``TimeoutError``)."""
    node = (case.get("nodes") or (case,))[0]
    context = getattr(executor, "context", None) if executor is not None else {}
    budget = context.get("budget") if isinstance(context, Mapping) else None
    try:
        over_budget = case_over_budget(case, budget)
    except ProfilerUsageError as exc:
        blocked = _build_blocked_entry(
            case, status="abi_unsupported", rank=rank,
            observed_clock_mhz=observed_clock_mhz,
            reason=str(exc)[:_REASON_LIMIT], run_id=run_id, home=home,
        )
        return blocked, True
    if over_budget:
        blocked = _build_blocked_entry(
            case,
            status="over_budget",
            rank=rank,
            observed_clock_mhz=observed_clock_mhz,
            abi_rejected=False,
            reason="case working set exceeds S0 HBM cap",
            run_id=run_id,
            home=home,
        )
        return blocked, True
    if isinstance(context, dict):
        context["_actual_shape"] = {}
    try:
        _validate_all_case_dtypes(case, soc_arch)
        if executor is not None and hasattr(executor, "build"):
            enqueue = executor.build(node)
        else:
            enqueue = build_operator_enqueue(torch, node, context)
        enqueue()
        sync = getattr(getattr(torch, "npu", None), "synchronize", None)
        if callable(sync):
            sync()
    except TimeoutError:
        raise
    except Exception as exc:
        if executor is not None and callable(getattr(executor, "reset", None)):
            executor.reset()
        gc.collect()
        _empty_device_cache(torch, torch_npu, reclaim_virt_addr=True)
        msg = str(exc)
        low = msg.lower()
        is_oom = (
            isinstance(exc, MemoryError)
            or msg.startswith("bench_vram_budget_exceeded:")
            or "out of memory" in low
        )
        if is_oom:
            status, rejected = "over_budget", False
        elif isinstance(exc, OSError):
            status, rejected = "failed", False
        else:
            status, rejected = "abi_rejected", True
        hint = dict(exc.payload) if isinstance(exc, BenchUnmodeledOperatorError) else None
        actual = dict((context or {}).get("_actual_shape") or {})
        actual.pop("node_shapes", None)
        blocked = _build_blocked_entry(
            case,
            status=status,
            rank=rank,
            observed_clock_mhz=observed_clock_mhz,
            abi_rejected=rejected,
            abi_error=msg[:_REASON_LIMIT] if rejected else None,
            reason=msg[:_REASON_LIMIT],
            unmodeled_hint=hint,
            actual_shape=actual or shape_of(node),
            run_id=run_id,
            home=home,
        )
        return blocked, True
    if executor is not None and callable(getattr(executor, "reset", None)):
        executor.reset()
    gc.collect()
    _empty_device_cache(torch, torch_npu)
    diag = _build_blocked_entry(
        case,
        status="failed",
        rank=rank,
        observed_clock_mhz=observed_clock_mhz,
        abi_rejected=False,
        reason="abi_rejection_unexpected_pass: expected_abi_rejection_passed_unexpectedly",
        actual_shape=shape_of(node),
        run_id=run_id,
        home=home,
    )
    return diag, False


def _reduce_collective_repeats(
    raw_rows: Sequence[tuple[str, bool, int, int, float]],
    *,
    rank: int,
    part_ranks: Sequence[int],
    world_size: int,
    runtime: Any,
    case_group: Any,
    group_id: str = "world",
) -> tuple[list[tuple[str, bool, int, int, float, dict[str, float] | None]], dict[str, float] | None, bool]:
    """Gather per-rank repeats across a collective group and take per-repeat maxima."""
    dist = getattr(runtime, "dist", None) if runtime is not None else None
    control = runtime.control if isinstance(runtime, TorchJointRuntime) else None
    if len(part_ranks) <= 1 or (control is None and (dist is None or not callable(getattr(dist, "all_gather_object", None)))):
        return [(m, mq, ti, ri, us, None) for m, mq, ti, ri, us in raw_rows], None, False
    expected = [int(r) for r in part_ranks]
    expected_set = set(expected)
    if control is None and case_group is None and len(expected) < int(world_size):
        return [(m, mq, ti, ri, us, None) for m, mq, ti, ri, us in raw_rows], None, True
    target_size = len(expected) if case_group is not None else int(world_size)
    gathered: list[Any] = [None] * max(1, target_size)
    payload = (int(rank), [(m, bool(mq), int(ti), int(ri), float(us)) for m, mq, ti, ri, us in raw_rows])
    if control is not None:
        gathered = control.gather(expected, payload)
    else:
        _call_all_gather(dist, gathered, payload, group=case_group, group_id=group_id)
    by_key: dict[tuple[str, int, int], dict[int, tuple[float, bool]]] = {}
    per_rank_vals: dict[int, list[float]] = {r: [] for r in expected}
    for item in gathered:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        rk, r_rows = item
        rk_int = int(rk)
        if rk_int not in expected_set:
            continue
        for m, mq, ti, ri, us in (r_rows or ()):
            by_key.setdefault((str(m), int(ti), int(ri)), {})[rk_int] = (float(us), bool(mq))
            per_rank_vals[rk_int].append(float(us))
    reduced: list[tuple[str, bool, int, int, float, dict[str, float] | None]] = []
    incomplete = False
    for m, _mq, ti, ri, us in raw_rows:
        peers = by_key.get((str(m), int(ti), int(ri))) or {}
        if all(r in peers for r in expected):
            rank_lats = {str(r): float(peers[r][0]) for r in expected}
            max_us = max(rank_lats.values())
            all_q = all(bool(peers[r][1]) for r in expected)
            reduced.append((m, all_q, ti, ri, max_us, rank_lats))
        else:
            incomplete = True
            reduced.append((m, False, ti, ri, float(us), {str(int(rank)): float(us)}))
    rank_medians: dict[str, float] = {}
    for r in expected:
        vals = per_rank_vals.get(r) or []
        if vals:
            rank_medians[str(r)] = float(MeasurementProtocol._mode_summary([], vals, [], True)["p50_us"])
    return reduced, (rank_medians if len(rank_medians) == len(expected) else None), incomplete


_TEMP_C_RE = re.compile(
    r"(?:aicore\s+)?temp(?:erature)?\s*\(c\)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", re.I
)
_POWER_W_RE = re.compile(
    r"(?:real[- ]?time\s+)?power\s*\(w\)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", re.I
)


def _probe_npu_smi_slice_telemetry(physical_id: int | None) -> dict[str, Any] | None:
    """Capture one bounded ``npu-smi`` clock/temp/power sample for thermal bracketing."""
    chip_id: int | None = None
    cmd = ["npu-smi", "info", "-t", "common"]
    if physical_id is not None:
        card_id, chip_id = _resolve_npu_smi_card_chip(int(physical_id))
        cmd.extend(["-i", str(card_id)])
    out = _bounded_run(cmd)
    if not out and physical_id is not None and chip_id is not None and card_id != int(physical_id):
        out = _bounded_run(["npu-smi", "info", "-t", "common", "-i", str(int(physical_id))])
    if not out:
        return None
    scoped = _select_chip_section(out, chip_id)
    if not scoped:
        return None
    clock_cls = classify_npu_smi_clock_sample(scoped)
    temp_m = _TEMP_C_RE.search(scoped)
    power_m = _POWER_W_RE.search(scoped)
    freq_val = clock_cls["cur_freq_mhz"]
    temp_val = float(temp_m.group(1)) if temp_m is not None else None
    power_val = float(power_m.group(1)) if power_m is not None else None
    if temp_val is not None and not math.isfinite(temp_val):
        temp_val = None
    if power_val is not None and (not math.isfinite(power_val) or power_val < 0):
        power_val = None
    if freq_val is None and temp_val is None and power_val is None:
        return None
    return {
        "device_id": int(physical_id) if physical_id is not None else 0,
        "freq_mhz": freq_val,
        "configured_freq_mhz": clock_cls["configured_freq_mhz"],
        "aicore_usage_pct": clock_cls["aicore_usage_pct"],
        "idle_dvfs": bool(clock_cls["idle_dvfs"]),
        "clock_load_qualified": bool(clock_cls["load_qualified"]),
        "clock_source": str(clock_cls["clock_source"]),
        "temp_c": temp_val,
        "power_w": power_val,
    }


def _safe_telemetry_sample(
    probe_fn: Callable[[int | None], Mapping[str, Any] | None],
    physical_id: int | None,
) -> Mapping[str, Any] | None:
    try:
        sample = probe_fn(physical_id)
    except TimeoutError:
        raise
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        _dfx_trace.record_degraded("slice_thermal_probe_failed", f"{type(exc).__name__}: {exc}")
        return None
    return sample if isinstance(sample, Mapping) else None


def _review_slice_thermal_bracket(
    pre_sample: Mapping[str, Any] | None,
    post_sample: Mapping[str, Any] | None,
    *,
    device_id: int,
    start_ts: int,
    end_ts: int,
    nominal_clock_mhz: float | None,
    baseline_clock_mhz: float | None,
) -> tuple[dict[str, Any], float | None]:
    """Feed pre/post slice ``npu-smi`` clock/temp/power brackets into ``thermal_guard``."""
    samples = [s for s in (pre_sample, post_sample) if isinstance(s, Mapping)]
    if not samples:
        review = review_telemetry_window(
            {
                "coverage_ratio": 0.0,
                "throttling_detected": None,
                "measurement_limitations": ["no raw device samples observed from npu-smi"],
                "devices": [],
                "window": {"devices": [int(device_id)], "start_ts": start_ts, "end_ts": end_ts},
            },
            expected_devices=[int(device_id)],
        )
        return review, None

    def _is_idle_or_unqualified_clock(sample: Mapping[str, Any]) -> bool:
        if sample.get("idle_dvfs") is True or sample.get("clock_load_qualified") is False:
            return True
        usage = sample.get("aicore_usage_pct")
        if isinstance(usage, (int, float)) and not isinstance(usage, bool) and float(usage) <= 0.0:
            return True
        src = sample.get("clock_source")
        return isinstance(src, str) and bool(src) and not is_live_clock_source(src)

    qualified_freqs: list[float] = []
    idle_dvfs_observed = False
    for s in samples:
        raw_freq = s.get("freq_mhz")
        if (
            not isinstance(raw_freq, (int, float))
            or isinstance(raw_freq, bool)
            or not math.isfinite(float(raw_freq))
            or float(raw_freq) <= 0
        ):
            continue
        if _is_idle_or_unqualified_clock(s):
            idle_dvfs_observed = True
            continue
        qualified_freqs.append(float(raw_freq))

    temps = [
        float(s["temp_c"])
        for s in samples
        if isinstance(s.get("temp_c"), (int, float))
        and not isinstance(s.get("temp_c"), bool)
        and math.isfinite(float(s["temp_c"]))
    ]
    powers = [
        float(s["power_w"])
        for s in samples
        if isinstance(s.get("power_w"), (int, float))
        and not isinstance(s.get("power_w"), bool)
        and math.isfinite(float(s["power_w"]))
        and float(s["power_w"]) >= 0
    ]
    freq_min = min(qualified_freqs) if qualified_freqs else None
    temp_max = max(temps) if temps else None
    power_max = max(powers) if powers else None

    throttling_detected: bool | None = None
    if any(s.get("throttling_detected") is True for s in samples):
        throttling_detected = True
    elif freq_min is not None:
        band_ok, band_reason = validate_clock_band(
            freq_min,
            nominal_clock_mhz=nominal_clock_mhz,
            baseline_clock_mhz=baseline_clock_mhz,
            require_live_clock=True,
        )
        if not band_ok and band_reason and "throttled" in band_reason:
            throttling_detected = True
        elif band_ok:
            throttling_detected = False

    limitations: list[str] = []
    if freq_min is None:
        if idle_dvfs_observed:
            limitations.append(
                "idle DVFS clock sample (0% utilization) is not load-qualified thermal throttling evidence"
            )
        else:
            limitations.append("frequency register unavailable in npu-smi slice bracket")
    if power_max is None:
        limitations.append("power register unavailable in npu-smi slice bracket")
    coverage_ratio = len(samples) / 2.0
    window_payload = {
        "coverage_ratio": coverage_ratio,
        "throttling_detected": throttling_detected,
        "measurement_limitations": limitations,
        "devices": [
            {
                "device_id": int(device_id),
                "throttling_detected": throttling_detected,
                "freq_mhz_min": freq_min,
                "temp_max_c": temp_max,
                "power_max_w": power_max,
                "sample_count": len(samples),
                "coverage_ratio": coverage_ratio,
                "clock_known": freq_min is not None,
                "measurement_limitations": list(limitations),
            }
        ],
        "window": {"devices": [int(device_id)], "start_ts": start_ts, "end_ts": end_ts},
    }
    review = review_telemetry_window(window_payload, expected_devices=[int(device_id)])
    return review, freq_min


def _link_payload_bytes(case: Mapping[str, Any], node: Mapping[str, Any] | None) -> int | None:
    if node is None:
        return None
    shape = shape_of(node)
    payload = case.get("link_payload_bytes") or node.get("nbytes") or shape.get("bytes")
    return int(payload) if payload is not None else None


def _measurement_admission(
    case: Mapping[str, Any], key: Mapping[str, Any], budget: Mapping[str, Any] | None, soc_arch: str,
) -> tuple[str, str] | None:
    stride_reason = _unrealized_stride_or_offset_reason(key)
    if stride_reason:
        return "unsupported", stride_reason
    try:
        if case_over_budget(case, budget):
            return "over_budget", "case working set exceeds S0 HBM cap"
        _validate_all_case_dtypes(case, soc_arch)
    except ProfilerUsageError as exc:
        return "abi_unsupported", str(exc)[:_REASON_LIMIT]
    return None


def _execute_measured_case(
    case: Mapping[str, Any],
    *,
    execution_plan: ExecutionPlan,
    executor: Any,
    protocol: Any,
    runtime: Any,
    stage: str,
    soc_arch: str,
    rank: int,
    world_size: int,
    campaign_id: str,
    run_id: str,
    env_id: str,
    observed_clock_mhz: float | None,
    clock_source: str | None,
    nominal_clock_mhz: float | None,
    baseline_clock_mhz: float | None,
    l2_bytes: int | None,
    cann_version: str | None = None,
    deadline_monotonic: float | None = None,
    traced_intervals_provider: Callable[[Mapping[str, Any]], Sequence[Any] | None] | None = None,
    home: str | None = None,
    allow_npu_smi: bool = False,
    physical_id: int | None = None,
    telemetry_probe: Callable[[int | None], Mapping[str, Any] | None] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    """[Cohesive-Pipeline] Execute one unmeasured case inside the admitted HBM envelope."""
    context = getattr(executor, "context", None) if executor is not None else {}
    torch = getattr(executor, "torch", None) or (context.get("torch") if isinstance(context, Mapping) else None)
    torch_npu = context.get("torch_npu") if isinstance(context, Mapping) else None
    ordinal = int(((context.get("device") or {}) if isinstance(context, Mapping) else {}).get("ordinal") or 0)
    budget = context.get("budget") if isinstance(context, Mapping) else None
    cap_bytes = int(budget.get("cap_bytes") or 0) if isinstance(budget, Mapping) else 0
    capture_mode = str(case.get("capture_mode") or "eager")
    residency = str(case.get("residency") or "cold_hbm")
    node = (case.get("nodes") or (case,))[0]
    key = case["canonical_key"]
    case_nodes = case.get("nodes") or ()
    has_collective = any(is_collective(n) for n in case_nodes if isinstance(n, Mapping))
    case_ranks = execution_plan.case_ranks
    leaf = timed_leaf_for_rank(execution_plan, rank)
    execution_sha = CODEC.digest("profiler-execution-plan", execution_plan)
    if isinstance(executor, OperatorExecutor):
        executor.execution_plan = execution_plan
        executor.context["rank"] = rank

    reset = getattr(executor, "reset", None)
    if callable(reset):
        reset()
    if isinstance(context, dict):
        context.pop("_cold_coverage", None)
    _empty_device_cache(torch, torch_npu)
    reset_peak_memory_stats(torch_npu, ordinal, torch=torch)

    protocol_budget = execution_plan.timing.vram_budget_bytes
    if protocol_budget is not None:
        admitted = budget.get("cap_bytes") if budget is not None else None
        budget = {**(budget or {}), "cap_bytes": min(protocol_budget, admitted) if admitted is not None else protocol_budget}
        cap_bytes = budget["cap_bytes"]
    admission = _measurement_admission(case, key, budget, soc_arch)
    if isinstance(runtime, TorchJointRuntime) and runtime.control is not None:
        votes = runtime.control.gather(case_ranks, admission)
        admission = next((vote for vote in votes if vote), None)
    if admission is not None:
        status, reason = admission
        blocked = _build_blocked_entry(
            case, status=status, rank=rank, observed_clock_mhz=observed_clock_mhz,
            reason=reason, run_id=run_id, home=home,
        )
        return blocked, [_outcome_row(blocked, env_id=env_id, plan_id=case.get("plan_id"), run_id=run_id, sku=case.get("sku"))], "blocked"
    dtype = require_declared_dtype(node if "dtype" in node else case)

    flush_op = None
    if residency == "cold_hbm" and l2_bytes:
        ring_obj = context.get("ring") if isinstance(context, Mapping) else None
        ring_bytes = int(getattr(ring_obj, "allocated_bytes", 0) or 0) if getattr(ring_obj, "allocated", False) else 0
        ws_bytes = estimate_working_set_bytes(case)
        flush_cap = max(0, cap_bytes - ring_bytes - ws_bytes) if cap_bytes > 0 else 0
        if cap_bytes == 0 or flush_cap > 0:
            flush_op = make_l2_flush_op(torch, l2_bytes, ordinal, cap_bytes=flush_cap)
        if isinstance(context, dict):
            context["explicit_l2_flush"] = callable(flush_op)

    traced_intervals = traced_intervals_provider(case) if callable(traced_intervals_provider) else None
    req_timing_mode = str(case.get("timing_mode")) if case.get("timing_mode") else None
    req_warmup = int(case["warmup"]) if case.get("warmup") is not None else None
    req_iters = int(case["iterations"]) if case.get("iterations") is not None else None
    wrapped_protocol = _ProtocolAdapter(
        protocol,
        pre_repeat=flush_op,
        traced_intervals_us=traced_intervals,
        warmups=req_warmup,
        trials=1 if req_iters is not None else None,
        repeats=req_iters,
        timing_modes=(req_timing_mode,) if req_timing_mode else None,
        deadline_monotonic=deadline_monotonic,
        world_size=len(leaf.member_ranks) if leaf else world_size,
        protocol_spec=execution_plan.timing,
    )
    slice_probe_fn: Callable[[int | None], Mapping[str, Any] | None] | None = (
        telemetry_probe
        if callable(telemetry_probe)
        else (_probe_npu_smi_slice_telemetry if allow_npu_smi else None)
    )
    ctx_phy = ((context.get("device") or {}) if isinstance(context, Mapping) else {}).get("physical_id")
    effective_phy_id = physical_id if physical_id is not None else (
        int(ctx_phy) if isinstance(ctx_phy, int) and not isinstance(ctx_phy, bool) else None
    )
    slice_start_ts = int(time.time())
    pre_telemetry = (
        _safe_telemetry_sample(slice_probe_fn, effective_phy_id)
        if slice_probe_fn is not None
        else None
    )
    try:
        if (stage == "s1_joint" or has_collective) and runtime is not None:
            raw_rec = execute_joint_case(
                executor, case, wrapped_protocol, runtime,
                execution_modes=[capture_mode],
                execution_plan=execution_plan,
                blocker=context.get("blocker") if isinstance(context, Mapping) else None,
                blocker_receipt=context.get("blocker_receipt") if isinstance(context, Mapping) else None,
            )
        else:
            raw_rec = execute_local_case(
                executor, case, wrapped_protocol, runtime=runtime, execution_modes=[capture_mode],
            )
    except TimeoutError:
        if isinstance(runtime, TorchJointRuntime):
            runtime.abort("case timed out")
        flush_op = None
        if callable(reset):
            reset()
        gc.collect()
        _empty_device_cache(torch, torch_npu, reclaim_virt_addr=True)
        raise
    except Exception as exc:  # ALLOWED_BOUNDARY_CATCH: publish worker failure to the gang
        if isinstance(runtime, TorchJointRuntime) and runtime.control is not None:
            runtime.abort(str(exc))
        flush_op = None
        if callable(reset):
            reset()
        gc.collect()
        _empty_device_cache(torch, torch_npu, reclaim_virt_addr=True)
        msg = str(exc)
        is_oom = (
            isinstance(exc, MemoryError)
            or (isinstance(exc, ProfilerUsageError) and msg.startswith("bench_vram_budget_exceeded:"))
            or "out of memory" in msg.lower()
        )
        status = "over_budget" if is_oom else (
            "abi_unsupported" if isinstance(exc, ProfilerUsageError) else "failed"
        )
        hint = dict(exc.payload) if isinstance(exc, BenchUnmodeledOperatorError) else None
        blocked = _build_blocked_entry(
            case, status=status, rank=rank, observed_clock_mhz=observed_clock_mhz,
            abi_rejected=(status == "abi_unsupported"),
            abi_error=msg[:_REASON_LIMIT] if status == "abi_unsupported" else None,
            reason=msg[:_REASON_LIMIT], unmodeled_hint=hint, run_id=run_id,
        )
        return blocked, [_outcome_row(blocked, env_id=env_id, plan_id=case.get("plan_id"), run_id=run_id, sku=case.get("sku"))], "blocked"

    if raw_rec.get("status") == "skipped_non_participant":
        skipped = _build_skipped_non_participant_entry(
            case,
            rank=rank,
            participating_ranks=list(raw_rec.get("participating_ranks") or case_ranks),
            observed_clock_mhz=observed_clock_mhz,
            run_id=run_id,
            home=home,
        )
        return skipped, [], "skipped"

    bench_stage("dispatch_proof")
    peak_bytes = measure_peak_allocated_bytes(torch_npu, ordinal, torch=torch)
    post_telemetry = (
        _safe_telemetry_sample(slice_probe_fn, effective_phy_id)
        if slice_probe_fn is not None
        else None
    )
    slice_end_ts = int(time.time())
    thermal_review: dict[str, Any] | None = None
    effective_clock_mhz = observed_clock_mhz
    effective_clock_source = clock_source
    if slice_probe_fn is not None:
        thermal_review, bracket_freq_min = _review_slice_thermal_bracket(
            pre_telemetry,
            post_telemetry,
            device_id=effective_phy_id if effective_phy_id is not None else ordinal,
            start_ts=slice_start_ts,
            end_ts=slice_end_ts,
            nominal_clock_mhz=nominal_clock_mhz,
            baseline_clock_mhz=baseline_clock_mhz,
        )
        if bracket_freq_min is not None:
            effective_clock_mhz = bracket_freq_min
            if effective_clock_source == "configured_freq_fallback":
                effective_clock_source = "npu-smi_cur_freq_mhz"
    if peak_bytes is None and isinstance(context, Mapping):
        ledger = context.get("_byte_ledger")
        if isinstance(ledger, Mapping) and ledger.get("peak_bytes") is not None:
            peak_bytes = int(ledger["peak_bytes"])
    peak_exceeded_advisory = bool(cap_bytes > 0 and peak_bytes is not None and peak_bytes > cap_bytes)

    bench_stage("qualify_receipt")
    timing_mode, summary = _primary_mode_summary(raw_rec, capture_mode, requested_timing_mode=req_timing_mode)
    arm_timing = raw_rec.get("aclgraph") if capture_mode == "aclgraph" else (raw_rec.get("eager") or raw_rec.get("timing"))
    arm_timing = arm_timing if isinstance(arm_timing, Mapping) else {}
    if arm_timing.get("deadline_exceeded") is True:
        blocked = _build_blocked_entry(
            case,
            status="deadline_exceeded",
            rank=rank,
            observed_clock_mhz=observed_clock_mhz,
            reason="campaign_budget_deadline_exceeded",
            actual_shape=dict(raw_rec.get("actual_shape") or shape_of(node)),
            hbm_peak_bytes=peak_bytes,
            run_id=run_id,
            home=home,
        )
        return blocked, [_outcome_row(blocked, env_id=env_id, plan_id=case.get("plan_id"), run_id=run_id, sku=case.get("sku"))], "blocked"
    stats_us = summary.get("stats_us") if isinstance(summary.get("stats_us"), Mapping) else {}
    p50 = summary.get("p50_us", summary.get("median_us"))
    if p50 is None and raw_rec.get("minimum_ms") is not None:
        p50 = float(raw_rec["minimum_ms"]) * 1000.0
    p50_us = float(p50) if p50 is not None else None
    cap = raw_rec.get("capture") if isinstance(raw_rec.get("capture"), Mapping) else {}
    capture_oom = cap.get("over_budget") is True or raw_rec.get("status") == "over_budget"
    if p50_us is None or p50_us <= 0.0 or capture_oom:
        cap_reason = cap.get("reason") if cap.get("status") not in (None, "captured", "skipped") else None
        blocked = _build_blocked_entry(
            case,
            status="over_budget" if capture_oom else (
                "unsupported_binding" if raw_rec.get("status") == "unsupported_binding" else "failed"
            ),
            rank=rank,
            observed_clock_mhz=observed_clock_mhz,
            reason=str(cap_reason or raw_rec.get("reason") or (
                "measurement_absent" if p50_us is None else "non_positive_measured_duration"
            )),
            actual_shape=dict(raw_rec.get("actual_shape") or shape_of(node)),
            hbm_peak_bytes=peak_bytes,
            run_id=run_id,
        )
        return blocked, [_outcome_row(blocked, env_id=env_id, plan_id=case.get("plan_id"), run_id=run_id, sku=case.get("sku"))], "blocked"
    p90_us = float(summary.get("p90_us", p50_us))
    p95_us = float(
        summary.get(
            "p95_us",
            stats_us.get("p95", p90_us) if isinstance(stats_us, Mapping) else p90_us,
        )
    )
    p99_us = float(summary.get("p99_us", p95_us))
    max_us = float(
        summary.get(
            "max_us",
            stats_us.get("max", p99_us) if isinstance(stats_us, Mapping) else p99_us,
        )
    )
    min_us = float(summary.get("min_us", summary.get("minimum_us", p50_us)))
    iqr_us = float(summary.get("iqr_us", 0.0))
    cv_pct = float(summary.get("cv_pct", 0.0))
    clock_operator = (
        CLOCK_OPERATOR_BUSY_UNION
        if traced_intervals and arm_timing.get("clock_operator") == CLOCK_OPERATOR_BUSY_UNION
        else CLOCK_OPERATOR_ELAPSED_SPAN
    )

    unqualified_reasons: list[str] = []
    timer_source = str(arm_timing.get("timer_source") or "perf_counter_host_fallback")
    if timer_source != "torch.npu.Event(enable_timing=True)":
        unqualified_reasons.append(f"timer_source:{timer_source}")
    if raw_rec.get("shape_qualified") is False:
        unqualified_reasons.append(str(raw_rec.get("reason") or "shape_mismatch"))
    if capture_mode == "aclgraph":
        cap_status = str((raw_rec.get("capture") or {}).get("status") or "capture_failed")
        if cap_status != "captured" or raw_rec.get("outputs_agree") is not True:
            unqualified_reasons.append(f"aclgraph:{cap_status}:agree={raw_rec.get('outputs_agree')}")
    else:
        cap_status = "skipped"

    cold_cov = context.get("_cold_coverage") if isinstance(context, Mapping) else None
    if residency == "cold_hbm":
        if capture_mode == "aclgraph":
            cold_verified = bool(callable(flush_op))
        else:
            cold_verified = bool(
                callable(flush_op)
                or (isinstance(cold_cov, Mapping) and cold_cov.get("cold_coverage_verified") is True)
            )
        if not cold_verified:
            unqualified_reasons.append("cold_eviction_unverified")
    else:
        cold_verified = True

    live_clock = is_live_clock_source(effective_clock_source)
    if not live_clock:
        unqualified_reasons.append(f"clock_not_live:{effective_clock_source or 'unavailable'}")
    clock_ok, clock_reason = validate_clock_band(
        effective_clock_mhz,
        nominal_clock_mhz=nominal_clock_mhz,
        baseline_clock_mhz=baseline_clock_mhz,
        require_live_clock=live_clock,
    )
    if not clock_ok and clock_reason:
        unqualified_reasons.append(clock_reason)
    if thermal_review is not None and thermal_review.get("throttling", {}).get("detected") is True:
        unqualified_reasons.append("thermal_guard_throttled")

    if raw_rec.get("qualified") is False:
        unqualified_reasons.append("runtime_unqualified")
    if (
        summary.get("underrun_detected") is True
        or arm_timing.get("stream_blocker_underrun") is True
    ):
        unqualified_reasons.append("stream_blocker_underrun")

    obs_rows: list[dict[str, Any]] = []
    event_ids: list[str] = []
    actual_shape = dict(raw_rec.get("actual_shape") or shape_of(node))
    node_shapes = raw_rec.get("node_shapes") if isinstance(raw_rec.get("node_shapes"), Mapping) else None
    op_attrs = key.get("op_attrs") if isinstance(key.get("op_attrs"), Mapping) else {}
    part_ranks = list(leaf.member_ranks)
    timed_nodes = set(leaf.timed_op_ids)
    fabric_node = next((n for n in case_nodes if n["node_id"] in timed_nodes and is_collective(n)), None)
    payload_bytes = _link_payload_bytes(case, fabric_node)
    fabric_shape = (node_shapes or {}).get(str(fabric_node["node_id"]), actual_shape) if fabric_node else actual_shape
    actual_payload = fabric_shape.get("actual_bytes", fabric_shape.get("bytes"))
    if payload_bytes is not None and actual_payload != payload_bytes:
        unqualified_reasons.append("payload_bytes_mismatch")
    case_route = case.get("route") or op_attrs.get("route")
    fabric_meta = {
        k: v
        for k, v in (
            ("tier", case.get("tier") or op_attrs.get("tier")),
            ("op", op_attrs.get("op") or (key.get("bench_builder") if key.get("kind") == "collective" else None)),
            ("protocol", case.get("protocol") or op_attrs.get("protocol")),
            ("hops", case.get("hops") if case.get("hops") is not None else op_attrs.get("hops")),
            ("rails", case.get("rails") if case.get("rails") is not None else op_attrs.get("rails")),
            ("split_style", op_attrs.get("split_style")),
            ("regime", op_attrs.get("regime")),
        )
        if v is not None
    }
    observation_case = {
        **case, "hardware": key["sku"], "builder": key["bench_builder"],
        "dtype": dtype, "shape": actual_shape,
    }
    if fabric_node is not None and "tier" in fabric_meta:
        observation_case["implementation"] = key["upstream_abi"]
        observation_case["layout"] = key["layouts"].get("input")
    raw_timing_rows = list(timing_rows(arm_timing))
    if req_timing_mode:
        filtered_rows = [item for item in raw_timing_rows if item[0] == req_timing_mode]
        if filtered_rows:
            raw_timing_rows = filtered_rows
    case_group = _compiled_handle(context["groups"], leaf.group_id) if leaf.group_id and world_size > 1 else None
    reduced_rows, rank_medians, incomplete_ranks = (
        _reduce_collective_repeats(
            raw_timing_rows,
            rank=rank,
            part_ranks=part_ranks,
            world_size=world_size,
            runtime=runtime,
            case_group=case_group,
            group_id=leaf.group_id or "world",
        )
        if len(part_ranks) > 1
        else ([(m, mq, ti, ri, us, None) for m, mq, ti, ri, us in raw_timing_rows], None, False)
    )
    if incomplete_ranks:
        unqualified_reasons.append("incomplete_rank_set")
    qualified = len(unqualified_reasons) == 0 and raw_rec.get("status") == "ok"
    if has_collective and rank_medians and reduced_rows:
        reduced_vals = [float(rep_u) for mode_n, _mq, _ti, _ri, rep_u, _rl in reduced_rows if mode_n == timing_mode] or [
            float(rep_u) for _mode_n, _mq, _ti, _ri, rep_u, _rl in reduced_rows
        ]
        recomputed = MeasurementProtocol._mode_summary(
            [], reduced_vals, [], qualified, clock_operator=clock_operator
        )
        p50_us = float(recomputed["p50_us"])
        p90_us = float(recomputed["p90_us"])
        p95_us = float(recomputed["p95_us"])
        p99_us = float(recomputed["p99_us"])
        max_us = float(recomputed["max_us"])
        min_us = float(recomputed["min_us"])
        iqr_us = float(recomputed["iqr_us"])
        cv_pct = float(recomputed["cv_pct"])
        stats_us = dict(recomputed["stats_us"])
    collective_rendezvous = (
        str(arm_timing["collective_rendezvous"])
        if arm_timing.get("collective_rendezvous")
        else None
    )
    for mode_name, mode_q, trial_idx, rep_idx, rep_us, rank_lats in reduced_rows:
        exec_meta: dict[str, Any] = {"mode": mode_name, "capture_mode": capture_mode, "stage": stage}
        if collective_rendezvous:
            exec_meta["collective_rendezvous"] = collective_rendezvous
        row = observation_row_v2(
            env_fingerprint_id=env_id,
            canonical_key_digest=str(case["canonical_key_digest"]),
            acquisition_uid=str(case["acquisition_uid"]),
            observed_clock_mhz=observed_clock_mhz,
            clock_operator=clock_operator,
            capture_mode=capture_mode,
            actual_executed_shape=actual_shape,
            node_shapes=node_shapes,
            hbm_peak_bytes=peak_bytes,
            cache_status="measured",
            cold_coverage_verified=cold_verified,
            plan_id=case.get("plan_id") or campaign_id,
            case=observation_case,
            run_id=f"{run_id}.{capture_mode}.{mode_name}.t{trial_idx}",
            split=str(case.get("split") or "train"),
            boundary=str(case.get("boundary") or "device_kernel"),
            timing_mode=mode_name,
            residency=residency,
            trial=trial_idx,
            repeat_index=rep_idx,
            rank=int(min(part_ranks)) if rank_lats else int(rank),
            duration_ms=float(rep_us) / 1000.0,
            source=capture_uri(campaign_id, f"{case['case_id']}/{capture_mode}.{trial_idx}.{rep_idx}.json"),
            validated=(raw_rec.get("validated") is True),
            qualified=bool(qualified and mode_q),
            sku=key.get("sku"),
            level=str(case.get("level") or "L1"),
            phase=case.get("phase"),
            execution=exec_meta,
            work_bytes=case.get("work_bytes"),
            route=str(case_route) if case_route else None,
            collective_rendezvous=collective_rendezvous,
        )
        row["participating_ranks"] = part_ranks
        row["timer_source"] = timer_source
        if fabric_node is not None:
            row.update(fabric_meta)
            row["cann_version"] = cann_version
            row["group_ranks"] = list(part_ranks)
            row["group_size"] = len(part_ranks)
            if actual_payload is not None:
                row["bytes"] = actual_payload
                row["link_payload_bytes"] = actual_payload
            if case.get("hbm_bytes") is not None:
                row["hbm_bytes"] = case["hbm_bytes"]
            row["latency_us"] = float(rep_us)
            if timer_source == "torch.npu.Event(enable_timing=True)" and qualified and mode_q:
                row["device_completion_us"] = float(rep_us)
            if rank_lats:
                row["rank_latencies_us"] = dict(rank_lats)
            ident = row.get("identity")
            if isinstance(ident, Mapping):
                row["rate_identity"] = {
                    **dict(ident),
                    "shape": {"group_size": len(part_ranks)},
                }
        obs_rows.append(row)
        event_ids.append(str(row["sample_id"]))

    hot_ctrl = arm_timing.get("hot_control") if isinstance(arm_timing.get("hot_control"), Mapping) else {}
    traced_verified = bool(
        traced_intervals
        and clock_operator == CLOCK_OPERATOR_BUSY_UNION
        and arm_timing.get("traced_interval_verified", True) is True
    )
    if not traced_verified:
        clock_operator = CLOCK_OPERATOR_ELAPSED_SPAN
    timed_nodes_list = list(raw_rec.get("timed_nodes") or ()) or [str(node.get("node_id") or "n0")]
    raw_entry = portable_receipt({
        "acquisition_uid": str(case["acquisition_uid"]),
        "case_id": str(case["case_id"]),
        "canonical_key_digest": str(case["canonical_key_digest"]),
        "cache_status": "measured",
        "measured_in_run_id": str(run_id),
        "run_shard": f"runs/{run_id}.jsonl",
        "level": str(case.get("level") or "L1"),
        "boundary": str(case.get("boundary") or "device_kernel"),
        "split": str(case.get("split") or "train"),
        "status": "ok",
        "validated": (raw_rec.get("validated") is True),
        "qualified": bool(qualified),
        "unqualified_reasons": sorted(set(unqualified_reasons)),
        "abi_backend": str(key.get("abi_backend") or ""),
        "upstream_abi": str(key.get("upstream_abi") or ""),
        "bench_builder": str(key.get("bench_builder") or ""),
        "family": str(node.get("family") or case.get("family") or ""),
        "geometry_key": str(case.get("geometry_key") or case["canonical_key_digest"]),
        "capture_mode": capture_mode,
        "timing_mode": timing_mode,
        "residency": residency,
        "cold_coverage_verified": bool(cold_verified),
        **({"cold_coverage": dict(cold_cov)} if isinstance(cold_cov, Mapping) else {}),
        "traced_interval_verified": traced_verified,
        "clock_operator": clock_operator,
        "timer_source": timer_source,
        **({"collective_rendezvous": collective_rendezvous} if collective_rendezvous else {}),
        "rank": int(min(part_ranks)) if rank_medians else int(rank),
        "participating_ranks": part_ranks,
        "case_sha256": execution_plan.case_sha256,
        "execution_sha256": execution_sha,
        "leaf_id": leaf.id,
        **({"group_size": len(part_ranks)} if fabric_node is not None else {}),
        "link_payload_bytes": actual_payload,
        "hbm_bytes": case.get("hbm_bytes"),
        "work_bytes": case.get("work_bytes"),
        **({"rank_latencies_us": dict(rank_medians)} if rank_medians else {}),
        **({"route": str(case_route)} if case_route else {}),
        **fabric_meta,
        "p50_us": p50_us,
        "p90_us": p90_us,
        "p95_us": p95_us,
        "p99_us": p99_us,
        "max_us": max_us,
        "min_us": min_us,
        "iqr_us": iqr_us,
        "cv_pct": cv_pct,
        "samples_count": max(1, len(obs_rows) if rank_medians else int(summary.get("repeat_count") or len(obs_rows))),
        "stats_us": {
            **dict(stats_us),
            "p95": float(stats_us.get("p95", p95_us)),
            "max": float(stats_us.get("max", max_us)),
        } if stats_us else {
            "min": min_us, "p25": p50_us, "p50": p50_us, "p75": p50_us,
            "p90": p90_us, "p95": p95_us, "p99": p99_us, "max": max_us,
            "iqr": iqr_us, "cv_pct": cv_pct,
        },
        "measured_ns": int(round(p50_us * 1000.0)),
        "measured_p99_ns": int(round(p99_us * 1000.0)),
        "hot_control_p50_us": hot_ctrl.get("median_us"),
        "hbm_peak_bytes": peak_bytes,
        "hbm_budget_cap_bytes": cap_bytes or None,
        **({"hbm_peak_exceeded_advisory_cap": True} if peak_exceeded_advisory else {}),
        "observed_clock_mhz": effective_clock_mhz,
        **({"thermal_guard": thermal_review} if thermal_review is not None else {}),
        "capture_status": cap_status,
        "outputs_agree": raw_rec.get("outputs_agree"),
        "actual_executed_shape": actual_shape,
        "node_shapes": dict(node_shapes) if node_shapes else {},
        "timed_nodes": timed_nodes_list,
        "event_ids": event_ids,
        "capture_uri": capture_uri(campaign_id, f"{case['case_id']}.json"),
    }, home=os.environ.get("HOME") if home is None else home)
    entry = seal_case_raw_sha256(raw_entry)
    return entry, obs_rows, "cases"


def _outcome_row(
    entry: Mapping[str, Any], *, env_id: str, plan_id: Any, run_id: str, sku: Any
) -> dict[str, Any]:
    return case_outcome_row_v2(
        env_fingerprint_id=env_id,
        plan_id=plan_id,
        run_id=run_id,
        acquisition_uid=str(entry["acquisition_uid"]),
        case_id=str(entry["case_id"]),
        canonical_key_digest=str(entry["canonical_key_digest"]),
        boundary=str(entry.get("boundary") or "device_kernel"),
        split=str(entry.get("split") or "train"),
        status=str(entry["status"]),
        capture_mode=str(entry.get("capture_mode") or "eager"),
        residency=str(entry.get("residency") or "cold_hbm"),
        rank=int(entry.get("rank", 0)),
        sku=sku,
        observed_clock_mhz=entry.get("observed_clock_mhz"),
        clock_operator=str(entry.get("clock_operator") or CLOCK_OPERATOR_ELAPSED_SPAN),
        abi_rejected=bool(entry.get("abi_rejected")),
        abi_error=entry.get("abi_error"),
        reason=entry.get("reason"),
        unmodeled_hint=entry.get("unmodeled_hint"),
        actual_executed_shape=entry.get("actual_executed_shape"),
        hbm_peak_bytes=entry.get("hbm_peak_bytes"),
    )


class _ProtocolAdapter:
    """Forwards ``pre_repeat``, traced intervals, and admitted fabric overrides when supported."""

    def __init__(
        self,
        inner: Any,
        *,
        pre_repeat: Callable[[], Any] | None = None,
        traced_intervals_us: Sequence[tuple[float, float]] | None = None,
        warmups: int | None = None,
        trials: int | None = None,
        repeats: int | None = None,
        timing_modes: Sequence[str] | None = None,
        deadline_monotonic: float | None = None,
        world_size: int = 1,
        protocol_spec: TimingProtocolSpec | None = None,
    ) -> None:
        self._inner = inner
        self._pre_repeat = pre_repeat
        self._traced = traced_intervals_us
        self._warmups = warmups
        self._trials = trials
        self._repeats = repeats
        self._timing_modes = tuple(timing_modes) if timing_modes else None
        self._deadline = deadline_monotonic
        self._world_size = max(1, int(world_size))
        self._spec = protocol_spec

    def run(self, enqueue: Callable[[], Any], **kwargs: Any) -> dict[str, Any]:
        extra: dict[str, Any] = {}
        if self._pre_repeat is not None:
            extra["pre_repeat"] = self._pre_repeat
        if self._traced is not None:
            extra["traced_intervals_us"] = self._traced
        if self._warmups is not None:
            extra["warmups"] = self._warmups
        if self._trials is not None:
            extra["trials"] = self._trials
        if self._repeats is not None:
            extra["repeats"] = self._repeats
        if self._timing_modes is not None:
            extra["timing_modes"] = self._timing_modes
        if self._deadline is not None:
            extra["deadline_monotonic"] = self._deadline
        if self._world_size > 1 and "world_size" not in kwargs:
            extra["world_size"] = self._world_size
        if isinstance(self._inner, MeasurementProtocol):
            extra["protocol_spec"] = self._spec
        return self._inner.run(enqueue, **(extra | kwargs))


def _collective_cache_hit_consensus(
    local_hit: bool,
    *,
    runtime: Any,
    world_size: int,
    group: Any = None,
    group_size: int | None = None,
) -> bool:
    """Require unanimous rank agreement before skipping a multi-rank collective."""
    if world_size <= 1 or runtime is None:
        return local_hit
    if group is None and group_size is not None and int(group_size) < int(world_size):
        return False
    dist = getattr(runtime, "dist", None)
    all_gather_obj = getattr(dist, "all_gather_object", None) if dist is not None else None
    if callable(all_gather_obj):
        size = int(group_size) if (group is not None and group_size is not None) else int(world_size)
        flags: list[Any] = [False] * max(1, size)
        _call_all_gather(dist, flags, bool(local_hit), group=group, group_id="world")
        return all(bool(item) for item in flags)
    return False


def _collective_deadline_exceeded_consensus(
    local_exceeded: bool,
    *,
    runtime: Any,
    executor: Any,
    world_size: int,
    group: Any = None,
    group_size: int | None = None,
) -> bool:
    """Consensus OR/MAX of budget_s deadline expiry across participating ranks; never skip unreduced."""
    if world_size <= 1:
        return bool(local_exceeded)
    if group is None and group_size is not None and int(group_size) < int(world_size):
        return False
    ctx = getattr(executor, "context", None) if executor is not None else None
    dist = getattr(runtime, "dist", None) if runtime is not None else None
    if dist is None and isinstance(ctx, Mapping) and ctx.get("dist_initialized"):
        dist = ctx.get("dist")
    all_gather_obj = getattr(dist, "all_gather_object", None) if dist is not None else None
    if callable(all_gather_obj):
        size = int(group_size) if (group is not None and group_size is not None) else int(world_size)
        flags: list[Any] = [False] * max(1, size)
        _call_all_gather(dist, flags, bool(local_exceeded), group=group, group_id="world")
        return any(bool(item) for item in flags)
    reducer = _make_probe_reducer(runtime, executor, group=group)
    if callable(reducer):
        return bool(reducer(1.0 if local_exceeded else 0.0) >= 0.5)
    return False


def _world_control_gather(runtime: Any, world_size: int, payload: Any) -> list[Any]:
    if isinstance(runtime, TorchJointRuntime) and runtime.control is not None:
        return runtime.control.gather(tuple(range(world_size)), payload)
    gathered: list[Any] = [None] * world_size
    _call_all_gather(runtime.dist, gathered, payload, group_id="world")
    return gathered


def _campaign_vote(
    plan: ExecutionPlan, runtime: Any, leaf_id: str | None, cached: Mapping[str, Any] | None,
    env_id: str, rank: int, deadline: float | None,
) -> tuple[bool, bool]:
    if isinstance(runtime, TorchJointRuntime) and runtime.control is not None:
        payload = [leaf_id, cached.get("raw_sha256") if cached else None, env_id]
        votes = runtime.control.gather(plan.case_ranks, payload)
        leader = plan.case_ranks[0]
        expired = rank == leader and deadline is not None and time.monotonic() >= deadline
        deadline_hit = bool(runtime.control.gather(plan.case_ranks, expired)[0])
        hits = {leaf.id: set() for leaf in plan.timed_leaves}
        for voted_leaf, receipt, voted_env in votes:
            if voted_leaf is not None:
                hits[voted_leaf].add(receipt if voted_env == env_id else None)
        return all(len(receipts) == 1 and None not in receipts for receipts in hits.values()), deadline_hit
    expired = deadline is not None and time.monotonic() >= deadline
    if len(plan.case_ranks) > 1 and plan.case_ranks == plan.world_ranks:
        size = len(plan.world_ranks)
        return (_collective_cache_hit_consensus(cached is not None, runtime=runtime, world_size=size),
                _collective_deadline_exceeded_consensus(expired, runtime=runtime, executor=None,
                                                        world_size=size))
    return cached is not None, expired


def _agree_run_identities(
    run_id: str, campaign_id: str, *, rank: int, world_size: int, runtime: Any
) -> tuple[str, str]:
    dist = getattr(runtime, "dist", None) if runtime is not None else None
    if world_size <= 1 or dist is None or not callable(getattr(dist, "all_gather_object", None)):
        return run_id, campaign_id
    gathered: list[Any] = [None] * int(world_size)
    gathered = _world_control_gather(runtime, world_size, (int(rank), (run_id, campaign_id)))
    for item in gathered:
        if isinstance(item, (list, tuple)) and len(item) == 2 and int(item[0]) == 0:
            ids = item[1]
            if isinstance(ids, (list, tuple)) and len(ids) == 2:
                return str(ids[0]), str(ids[1])
    return run_id, campaign_id


def _merge_world_case_records(
    local_records: dict[int, dict[str, Any]],
    *,
    plan_case_count: int,
    rank: int,
    world_size: int,
    runtime: Any,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    int,
    int,
    bool,
]:
    """Gather per-rank case records across WORLD so rank 0 commits each case once."""
    dist = getattr(runtime, "dist", None) if runtime is not None else None
    has_gather = world_size > 1 and dist is not None and callable(getattr(dist, "all_gather_object", None))
    if not has_gather:
        merged = [local_records[i] for i in range(plan_case_count) if i in local_records]
        return _unpack_merged_records(merged) + (world_size <= 1 or int(rank) == 0,)
    gathered: list[Any] = [None] * int(world_size)
    gathered = _world_control_gather(runtime, world_size, (int(rank), local_records))
    by_idx: dict[tuple[int, str], tuple[bool, int, dict[str, Any]]] = {}
    for item in gathered:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        rk, rec_map = item
        rk_int = int(rk)
        for idx, rec in (rec_map or {}).items():
            idx_int = int(idx)
            is_skip = (
                rec.get("dest") == "skipped"
                or (rec.get("entry") or {}).get("status") == "skipped_non_participant"
            )
            key = idx_int, str(rec["entry"].get("leaf_id") or "")
            prev = by_idx.get(key)
            if prev is None or (is_skip, rk_int) < (prev[0], prev[1]):
                by_idx[key] = (is_skip, rk_int, rec)
    ordered = [by_idx[key][2] for key in sorted(by_idx)]
    return _unpack_merged_records(ordered) + (int(rank) == 0,)


def _unpack_merged_records(
    ordered: Sequence[Mapping[str, Any]],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    int,
    int,
]:
    cases_out: list[dict[str, Any]] = []
    blocked_out: list[dict[str, Any]] = []
    diag_out: list[dict[str, Any]] = []
    new_obs_rows: list[dict[str, Any]] = []
    new_index_entries: list[dict[str, Any]] = []
    hits, executed = 0, 0
    for rec in ordered:
        dest = rec["dest"]
        entry = rec["entry"]
        if rec.get("hit"):
            hits += 1
        if rec.get("executed"):
            executed += 1
        if dest == "cases":
            cases_out.append(entry)
        elif dest == "diag":
            diag_out.append(entry)
        else:
            blocked_out.append(entry)
        new_obs_rows.extend(rec.get("rows") or ())
        if rec.get("index_entry") is not None:
            new_index_entries.append(rec["index_entry"])
    return cases_out, blocked_out, diag_out, new_obs_rows, new_index_entries, hits, executed


def _share_sealed_manifest(
    sealed: dict[str, Any] | None, *, rank: int, world_size: int, runtime: Any
) -> dict[str, Any]:
    dist = getattr(runtime, "dist", None) if runtime is not None else None
    if world_size <= 1 or dist is None or not callable(getattr(dist, "all_gather_object", None)):
        if sealed is None:
            raise ProfilerUsageError(
                "bench_multirank_gather_unavailable: world_size > 1 requires distributed all_gather_object"
            )
        return sealed
    gathered: list[Any] = [None] * int(world_size)
    gathered = _world_control_gather(runtime, world_size, sealed if int(rank) == 0 else None)
    for item in gathered:
        if isinstance(item, Mapping):
            return dict(item)
    if sealed is None:
        raise ProfilerUsageError("bench_multirank_manifest_missing_from_rank0")
    return sealed


def _track_campaign(execute):
    @wraps(execute)
    def tracked(plan, **options):
        with bench_progress("bench.run-plan", out_dir=options["campaign_dir"],
                            rank=options.get("rank", 0), world_size=options.get("world_size", 1)):
            return execute(plan, **options)

    return tracked


@_track_campaign
def execute_campaign(
    plan: Mapping[str, Any],
    *,
    campaign_dir: str | Path,
    gang: GangPlan | None = None,
    env_fingerprint: Mapping[str, Any],
    executor: Any = None,
    protocol: Any = None,
    runtime: Any = None,
    stage: str | None = None,
    rank: int = 0,
    world_size: int = 1,
    nnodes: int = 1,
    master_addr: str = "127.0.0.1",
    realized_rank_placement: Sequence[int] | None = None,
    realized_link_tiers: Sequence[str] | None = None,
    realized_node_ids: Sequence[str] | None = None,
    training_manifest: str | Path | Mapping[str, Any] | None = None,
    force_remeasure: bool = False,
    retry_unsupported: bool = False,
    l2_bytes: int | None = None,
    nominal_clock_mhz: float | None = None,
    run_id: str | None = None,
    traced_intervals_provider: Callable[[Mapping[str, Any]], Sequence[Any] | None] | None = None,
    home: str | None = None,
    lease_metadata: Mapping[str, Any] | None = None,
    allow_npu_smi: bool = False,
    physical_id: int | None = None,
    telemetry_probe: Callable[[int | None], Mapping[str, Any] | None] | None = None,
    lock_timeout_s: float | None = None,
) -> dict[str, Any]:
    """[Cohesive-Pipeline] Execute ONLY the unmeasured delta of normalized ``plan``."""
    active_stage = str(stage or plan.get("stage") or "s0_local")
    if gang is None:
        bench_stage("compile_plan", item=str(plan.get("plan_id") or ""))
        gang = _compile_campaign(plan, active_stage, world_size)
    resolved_home = os.environ.get("HOME") if home is None else home
    store = CampaignStore(campaign_dir)
    clean_env = store.ensure_bucket(env_fingerprint, nominal_clock_mhz=nominal_clock_mhz, home=resolved_home,
                                    lock_timeout_s=lock_timeout_s)
    env_id = str(clean_env["env_fingerprint_id"])
    bucket_index = store.load_index(env_id)
    baseline_clock = bucket_index.get("baseline_clock_mhz")
    nominal_clock = nominal_clock_mhz if nominal_clock_mhz is not None else bucket_index.get("nominal_clock_mhz")
    obs_clock = clean_env.get("observed_clock_mhz")
    clock_source = clean_env.get("clock_source")
    soc_arch = str(clean_env.get("soc_arch") or plan.get("soc_arch") or "unknown")
    raw_run_id = str(run_id or f"run-{uuid.uuid4().hex[:_RUN_ID_CHARS]}")
    raw_camp_id = f"camp-{uuid.uuid4().hex[:_CAMP_ID_CHARS]}"
    resolved_run_id, campaign_id = _agree_run_identities(
        raw_run_id, raw_camp_id, rank=rank, world_size=world_size, runtime=runtime
    )
    gathered_node_ids = _realized_node_ids(runtime, world_size, realized_node_ids)
    plan_budget_s = float(plan.get("budget_s") or 0.0)
    deadline_monotonic = (time.monotonic() + plan_budget_s) if plan_budget_s > 0.0 else None

    train_sha, train_digests, train_geoms = load_training_manifest_freeze(training_manifest)
    plan_tm_sha = plan.get("training_manifest_sha256")
    if plan_tm_sha is not None and train_sha != str(plan_tm_sha):
        raise ProfilerUsageError(
            f"bench_training_manifest_sha256_mismatch: plan={plan_tm_sha!r} supplied={train_sha!r}"
        )
    plan_train_digests = {
        str(c["canonical_key_digest"]) for c in plan["cases"] if str(c.get("split") or "") == "train"
    }
    plan_train_geoms = {
        str(c["geometry_key"]) for c in plan["cases"]
        if str(c.get("split") or "") == "train" and c.get("geometry_key")
    }
    forbidden_heldout_digests = train_digests | plan_train_digests
    forbidden_heldout_geoms = train_geoms | plan_train_geoms

    local_records: dict[int, dict[str, Any]] = {}

    compiled_cases = zip(plan["cases"], gang.case_plans, strict=True)
    for idx, (case, execution_plan) in enumerate(bench_cases(compiled_cases, len(plan["cases"]))):
        if rank not in execution_plan.case_ranks:
            continue
        leaf = timed_leaf_for_rank(execution_plan, rank)
        execution_sha = CODEC.digest("profiler-execution-plan", execution_plan)
        digest = str(case["canonical_key_digest"])
        mode = str(case["capture_mode"])
        residency = str(case["residency"])
        boundary = str(case.get("boundary") or "device_kernel")
        split = str(case.get("split") or "train")
        gkey = str(case.get("geometry_key") or "")
        case_with_plan = {**case, "plan_id": plan.get("plan_id"), "sku": plan.get("sku")}

        is_heldout = split == "heldout" or clean_env.get("cache_partition") == "heldout"
        if is_heldout and (digest in forbidden_heldout_digests or (gkey and gkey in forbidden_heldout_geoms)):
            blocked = _build_blocked_entry(
                case_with_plan,
                status="blocked",
                rank=rank,
                observed_clock_mhz=obs_clock,
                reason="heldout_training_overlap: geometry appears in frozen training_manifest_sha256",
                training_manifest_sha256=train_sha,
                run_id=resolved_run_id,
                home=resolved_home,
            )
            local_records[idx] = {
                "dest": "blocked",
                "entry": blocked,
                "rows": [_outcome_row(blocked, env_id=env_id, plan_id=plan.get("plan_id"), run_id=resolved_run_id, sku=plan.get("sku"))],
                "index_entry": None,
                "hit": False,
                "executed": False,
            }
            continue

        topo_ok, topo_reason = verify_collective_topology(
            case_with_plan,
            world_size=world_size,
            nnodes=nnodes,
            master_addr=master_addr,
            realized_rank_placement=realized_rank_placement,
            realized_link_tiers=realized_link_tiers,
            realized_node_ids=gathered_node_ids,
            require_node_evidence=True,
        )
        if not topo_ok:
            blocked = _build_blocked_entry(
                case_with_plan,
                status="unsupported",
                rank=rank,
                observed_clock_mhz=obs_clock,
                reason=topo_reason,
                run_id=resolved_run_id,
                home=resolved_home,
            )
            local_records[idx] = {
                "dest": "blocked",
                "entry": blocked,
                "rows": [_outcome_row(blocked, env_id=env_id, plan_id=plan.get("plan_id"), run_id=resolved_run_id, sku=plan.get("sku"))],
                "index_entry": None,
                "hit": False,
                "executed": False,
            }
            continue

        cached = None
        if not force_remeasure and leaf is not None:
            cached = store.lookup(
                env_id, digest, mode, residency, boundary=boundary, split=split,
                retry_unsupported=retry_unsupported, nominal_clock_mhz=nominal_clock,
                baseline_clock_mhz=baseline_clock, index_snapshot=bucket_index,
                required_collective_rendezvous=(COLLECTIVE_RENDEZVOUS_SAME_STREAM_ALL_REDUCE
                                                if leaf.group_id and len(leaf.member_ranks) > 1 else None),
                execution_sha256=execution_sha if split != "abi_rejection" else None,
                leaf_id=leaf.id, participating_ranks=leaf.member_ranks,
            )
        use_cache, deadline_hit = _campaign_vote(
            execution_plan, runtime, leaf.id if leaf else None, cached, env_id, rank, deadline_monotonic,
        )
        if use_cache and not deadline_hit:
            if cached is not None:
                cached["split"] = split
                local_records[idx] = {
                    "dest": "cases" if cached.get("status") == "ok" else "blocked",
                    "entry": cached, "rows": [], "index_entry": None, "hit": True, "executed": False,
                }
            continue

        if deadline_hit:
            blocked = _build_blocked_entry(
                case_with_plan,
                status="deadline_exceeded",
                rank=rank,
                observed_clock_mhz=obs_clock,
                reason="campaign_budget_deadline_exceeded",
                run_id=resolved_run_id,
                home=resolved_home,
            )
            local_records[idx] = {
                "dest": "blocked",
                "entry": blocked,
                "rows": [_outcome_row(blocked, env_id=env_id, plan_id=plan.get("plan_id"), run_id=resolved_run_id, sku=plan.get("sku"))],
                "index_entry": None,
                "hit": False,
                "executed": True,
            }
            continue

        if split == "abi_rejection":
            torch = getattr(executor, "torch", None) if executor is not None else None
            torch_npu = (getattr(executor, "context", None) or {}).get("torch_npu") if executor is not None else None
            entry, was_rejected = _execute_abi_rejection_case(
                case_with_plan,
                executor=executor,
                torch=torch,
                torch_npu=torch_npu,
                soc_arch=soc_arch,
                rank=rank,
                observed_clock_mhz=obs_clock,
                run_id=resolved_run_id,
                home=resolved_home,
            )
            local_records[idx] = {
                "dest": "blocked" if was_rejected else "diag",
                "entry": entry,
                "rows": [_outcome_row(entry, env_id=env_id, plan_id=plan.get("plan_id"), run_id=resolved_run_id, sku=plan.get("sku"))],
                "index_entry": entry if (was_rejected and entry.get("status") == "abi_rejected") else None,
                "hit": False,
                "executed": True,
            }
            continue

        if executor is None or protocol is None:
            raise ProfilerUsageError("bench_runner_requires_executor_and_protocol")
        entry, rows, dest = _execute_measured_case(
            case_with_plan,
            execution_plan=execution_plan,
            executor=executor,
            protocol=protocol,
            runtime=runtime,
            stage=active_stage,
            soc_arch=soc_arch,
            rank=rank,
            world_size=world_size,
            campaign_id=campaign_id,
            run_id=resolved_run_id,
            env_id=env_id,
            observed_clock_mhz=obs_clock,
            clock_source=clock_source,
            nominal_clock_mhz=nominal_clock,
            baseline_clock_mhz=baseline_clock,
            l2_bytes=l2_bytes,
            cann_version=clean_env.get("cann_version"),
            deadline_monotonic=deadline_monotonic if world_size == 1 else None,
            traced_intervals_provider=traced_intervals_provider,
            home=resolved_home,
            allow_npu_smi=allow_npu_smi,
            physical_id=physical_id,
            telemetry_probe=telemetry_probe,
        )
        if dest != "skipped":
            local_records[idx] = {
                "dest": dest,
                "entry": entry,
                "rows": rows,
                "index_entry": entry if dest == "cases" else None,
                "hit": False,
                "executed": True,
            }
        if executor is not None and callable(getattr(executor, "reset", None)):
            executor.reset()
        gc.collect() if ((idx + 1) % _CASE_GC_INTERVAL == 0) else gc.collect(0)
        exec_ctx = getattr(executor, "context", None) if executor is not None else None
        _empty_device_cache(
            getattr(executor, "torch", None) if executor is not None else None,
            exec_ctx.get("torch_npu") if isinstance(exec_ctx, Mapping) else None,
        )

    bench_stage("qualify_receipt")
    (
        cases_out,
        blocked_out,
        diag_out,
        new_obs_rows,
        new_index_entries,
        hits,
        executed,
        is_writer,
    ) = _merge_world_case_records(
        local_records,
        plan_case_count=len(plan["cases"]),
        rank=rank,
        world_size=world_size,
        runtime=runtime,
    )

    sealed: dict[str, Any] | None = None
    if is_writer:
        all_shards = list(bucket_index.get("run_shards") or [])
        commit: dict[str, Any] | None = None
        if new_obs_rows or new_index_entries or not all_shards:
            commit = store.commit_run(
                clean_env,
                run_id=resolved_run_id,
                observation_rows=new_obs_rows,
                case_entries=new_index_entries,
                nominal_clock_mhz=nominal_clock,
                home=resolved_home,
                lock_timeout_s=lock_timeout_s,
            )
            all_shards = list(commit["run_shards"])
        shard_by_run = {item["run_id"]: item for item in all_shards}
        referenced_shards: list[dict[str, Any]] = []
        seen_runs: set[str] = set()
        for item in (*cases_out, *blocked_out, *diag_out):
            rid = str(item.get("measured_in_run_id") or resolved_run_id)
            if rid not in shard_by_run:
                raise ProfilerUsageError(f"bench_missing_run_shard_descriptor: {rid}")
            if rid not in seen_runs:
                seen_runs.add(rid)
                referenced_shards.append(shard_by_run[rid])
        if commit is not None and resolved_run_id not in seen_runs and resolved_run_id in shard_by_run:
            referenced_shards.append(shard_by_run[resolved_run_id])

        if len(referenced_shards) == 1:
            obs_relpath = str(referenced_shards[0]["path"])
            obs_sha256 = str(referenced_shards[0]["observations_sha256"])
        elif len(referenced_shards) > 1:
            obs_relpath = str(commit["shard_relpath"]) if commit is not None else str(referenced_shards[-1]["path"])
            obs_sha256 = stream_shards_sha256(
                store.bucket_dir(env_id), [str(item["path"]) for item in referenced_shards]
            )
        else:
            obs_relpath = str(commit["shard_relpath"]) if commit is not None else f"runs/{resolved_run_id}.jsonl"
            obs_sha256 = str(commit["observations_sha256"]) if commit is not None else sha256_canonical({})

        clock_ops = {str(item.get("clock_operator") or CLOCK_OPERATOR_ELAPSED_SPAN) for item in cases_out}
        manifest_clock_op = (
            CLOCK_OPERATOR_BUSY_UNION
            if clock_ops == {CLOCK_OPERATOR_BUSY_UNION}
            else CLOCK_OPERATOR_ELAPSED_SPAN
        )
        raw_manifest: dict[str, Any] = {
            "schema": CAMPAIGN_SCHEMA,
            "campaign_id": campaign_id,
            "run_id": resolved_run_id,
            "env_fingerprint_id": env_id,
            "cache_partition": str(clean_env.get("cache_partition") or "shared"),
            "plan_id": plan.get("plan_id"),
            "plan_sha256": plan["plan_sha256"],
            "execution_plan_sha256": gang.sha256,
            "training_manifest_sha256": train_sha,
            "version_fingerprint": clean_env,
            "clock_operator": manifest_clock_op,
            "observations_jsonl": obs_relpath,
            "observations_sha256": obs_sha256,
            "run_shards": referenced_shards,
            "planned_case_count": len(plan["cases"]),
            "cache_hit_count": hits,
            "executed_case_count": executed,
            "cases": cases_out,
            "blocked_cases": blocked_out,
            "worker_diagnostics": diag_out,
        }
        if lease_metadata is not None:
            raw_manifest["lease"] = dict(lease_metadata)
        manifest_body = portable_receipt(raw_manifest, home=resolved_home)
        sealed = seal_payload(manifest_body, "campaign_sha256")
        manifest_path = store.bucket_dir(env_id) / "campaign_manifest.json"
        _atomic_write_json(manifest_path, sealed)
    return _share_sealed_manifest(sealed, rank=rank, world_size=world_size, runtime=runtime)


def run_campaign(
    raw_plan: Mapping[str, Any],
    *,
    campaign_dir: str | Path,
    env_fingerprint: Mapping[str, Any],
    executor: Any = None,
    protocol: Any = None,
    runtime: Any = None,
    stage: str | None = None,
    rank: int = 0,
    world_size: int = 1,
    nnodes: int = 1,
    master_addr: str = "127.0.0.1",
    realized_rank_placement: Sequence[int] | None = None,
    realized_link_tiers: Sequence[str] | None = None,
    realized_node_ids: Sequence[str] | None = None,
    training_manifest: str | Path | Mapping[str, Any] | None = None,
    force_remeasure: bool = False,
    retry_unsupported: bool = False,
    l2_bytes: int | None = None,
    nominal_clock_mhz: float | None = None,
    run_id: str | None = None,
    traced_intervals_provider: Callable[[Mapping[str, Any]], Sequence[Any] | None] | None = None,
    home: str | None = None,
    lease_metadata: Mapping[str, Any] | None = None,
    allow_npu_smi: bool = False,
    physical_id: int | None = None,
    telemetry_probe: Callable[[int | None], Mapping[str, Any] | None] | None = None,
    lock_timeout_s: float | None = None,
) -> dict[str, Any]:
    """Execute ONLY the unmeasured delta of ``raw_plan`` and publish ``mindie-bench-campaign/1``."""
    return execute_campaign(
        normalize_plan(raw_plan),
        campaign_dir=campaign_dir,
        env_fingerprint=env_fingerprint,
        executor=executor,
        protocol=protocol,
        runtime=runtime,
        stage=stage,
        rank=rank,
        world_size=world_size,
        nnodes=nnodes,
        master_addr=master_addr,
        realized_rank_placement=realized_rank_placement,
        realized_link_tiers=realized_link_tiers,
        realized_node_ids=realized_node_ids,
        training_manifest=training_manifest,
        force_remeasure=force_remeasure,
        retry_unsupported=retry_unsupported,
        l2_bytes=l2_bytes,
        nominal_clock_mhz=nominal_clock_mhz,
        run_id=run_id,
        traced_intervals_provider=traced_intervals_provider,
        home=home,
        lease_metadata=lease_metadata,
        allow_npu_smi=allow_npu_smi,
        physical_id=physical_id,
        telemetry_probe=telemetry_probe,
        lock_timeout_s=lock_timeout_s,
    )


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _emit(payload: Mapping[str, Any], output: str | None) -> None:
    if output:
        target = Path(output)
        _atomic_write_json(target, payload)
        print(json.dumps({"output": str(target), "status": payload.get("status", "ok")}, sort_keys=True))
        return
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def _run_plan_parser(*, require_path: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mindie-profiler bench run-plan",
        description="Execute a mindie-bench-plan/2 or /1 incrementally inside a version-fingerprinted campaign store.",
        allow_abbrev=False,
    )
    if require_path:
        parser.add_argument("--plan", required=True, help="sealed bench plan JSON or directory with one plan in SHA256SUMS")
    parser.add_argument("--campaign-dir", required=True, help="content-addressed campaign store directory")
    parser.add_argument("--stage", default=None, choices=("s0_local", "s1_joint", "auto"))
    parser.add_argument("--cache-partition", default=None, choices=CACHE_PARTITIONS)
    parser.add_argument("--training-manifest", default=None, help="frozen training manifest for heldout independence")
    parser.add_argument("--va-commit", default=None, help="explicit vllm-ascend revision override")
    parser.add_argument("--allowed-phy-ids", default=None)
    parser.add_argument("--l2-mib", type=float, default=None)
    parser.add_argument("--world-size", type=int)
    parser.add_argument("--execution-mode", action="append", choices=DEFAULT_EXECUTION_MODES)
    parser.add_argument("--nnodes", type=int, default=None)
    parser.add_argument("--node-rank", type=int, default=None)
    parser.add_argument("--master-addr", default=None)
    parser.add_argument("--master-port", type=int, default=None)
    parser.add_argument("--force-remeasure", action="store_true")
    parser.add_argument("--retry-unsupported", action="store_true")
    parser.add_argument("--allow-cpu-smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", "--output", dest="output", default=None)
    add_lease_arguments(parser)
    return parser


def _prepare_campaign_lease(args: argparse.Namespace) -> dict[str, Any] | None:
    lease_overlay = resolve_lease_overlay(args)
    args._standalone_lease_env = (
        build_standalone_override_env(args) if lease_overlay is None else {}
    )
    eff_phy = effective_allowed_phy_ids(args, lease_overlay)
    if getattr(args, "allowed_phy_ids", None) is None and eff_phy is not None:
        args.allowed_phy_ids = eff_phy
    if lease_overlay is not None:
        if getattr(args, "nnodes", None) is None:
            args.nnodes = lease_overlay["nnodes"]
        if getattr(args, "node_rank", None) is None:
            args.node_rank = lease_overlay["node_rank"]
        if getattr(args, "master_addr", None) is None and lease_overlay["master_addr"]:
            args.master_addr = lease_overlay["master_addr"]
        if getattr(args, "master_port", None) is None and lease_overlay["master_port"] is not None:
            args.master_port = lease_overlay["master_port"]
    values = vars(args)
    for field, default in (("nnodes", 1), ("node_rank", 0), ("master_port", _DEFAULT_MASTER_PORT)):
        if values.get(field) is None:
            try:
                values[field] = int(os.environ.get(field.upper(), str(default)))
            except ValueError as exc:
                raise ProfilerUsageError(f"bench_invalid_launcher_value: {field.upper()}") from exc
    args.master_addr = values.get("master_addr") or os.environ.get("MASTER_ADDR", "127.0.0.1")
    return lease_overlay


def _effective_campaign_env_overlay(
    args: argparse.Namespace,
    lease_overlay: Mapping[str, Any] | None,
) -> Mapping[str, Any] | None:
    if lease_overlay is not None:
        return lease_overlay
    standalone = dict(getattr(args, "_standalone_lease_env", None) or {})
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip():
        standalone.pop("ASCEND_RT_VISIBLE_DEVICES", None)
    return standalone or None


def _execute_cli_plan(
    plan: Mapping[str, Any],
    args: argparse.Namespace,
    *,
    lease_overlay: Mapping[str, Any] | None = None,
) -> int:
    with scoped_lease_env(_effective_campaign_env_overlay(args, lease_overlay)):
        return _run_bench_cli(_execute_cli_plan_in_env, plan, args, lease_overlay=lease_overlay)


def _dry_run_campaign(plan: Mapping[str, Any], lease_overlay: Mapping[str, Any] | None) -> dict[str, Any]:
    fields = ("acquisition_uid", "case_id", "canonical_key_digest", "capture_mode", "split")
    summary = {
        "schema": CAMPAIGN_SCHEMA, "status": "dry_run", "plan_id": plan.get("plan_id"),
        "plan_sha256": plan.get("plan_sha256"), "sku": plan.get("sku"),
        "case_count": len(plan["cases"]),
        "cases": [
            {**{field: case[field] for field in fields},
             **({"work_flops": case["work_flops"]}
                if case["canonical_key"]["bench_builder"] == "matmul" and "work_flops" in case else {})}
            for case in plan["cases"]
        ],
    }
    if lease_overlay is not None:
        summary["lease"] = lease_receipt_metadata(lease_overlay)
    return portable_receipt(summary, home=os.environ.get("HOME"))


def host_memory_copy_smoke(size: int) -> dict[str, Any]:
    data = bytes(size)
    target = bytearray(size)
    start_ns = time.perf_counter_ns()
    target[:] = data
    return {"status": "cpu_smoke", "backend": "cpu",
            "measured_operation": "host_memory_copy", "input_bytes": size,
            "host_elapsed_ns": time.perf_counter_ns() - start_ns, "qualified": False}


def _execute_cli_plan_in_env(
    plan: Mapping[str, Any],
    args: argparse.Namespace,
    *,
    lease_overlay: Mapping[str, Any] | None = None,
) -> int:
    declared_rank = plan.get("rank")
    declared_world = plan.get("world_size")
    explicit_world = vars(args).get("world_size")
    launcher_world = os.environ.get("WORLD_SIZE")
    # A local preview can inspect a gang receipt before any launcher world is assigned.
    local_lease_preview = (
        args.dry_run and lease_overlay is not None and launcher_world is None
        and explicit_world is None and declared_world in (None, 1)
    )
    try:
        rank = int(os.environ.get("RANK", str(0 if declared_rank is None else declared_rank)))
        world = int(launcher_world if launcher_world is not None else explicit_world or declared_world or 1)
    except ValueError as exc:
        raise ProfilerUsageError("bench_invalid_launcher_rank_or_world_size") from exc
    if (not 0 <= rank < world <= MAX_WORLD
            or explicit_world is not None and explicit_world != world
            or declared_world is not None and declared_world != world
            or declared_rank is not None and declared_rank != rank
            or not 0 <= args.node_rank < args.nnodes <= MAX_WORLD
            or (not local_lease_preview and world % args.nnodes)):
        raise ProfilerUsageError("bench_rank_world_or_node_mismatch")
    if not 1 <= args.master_port <= 65535:
        raise ProfilerUsageError("bench_master_port_invalid")
    if args.l2_mib is not None and (not math.isfinite(args.l2_mib) or args.l2_mib <= 0):
        raise ProfilerUsageError("bench_l2_mib_invalid")
    CampaignStore(args.campaign_dir)
    if vars(args).get("observations") is not None:
        raise ProfilerUsageError("--observations is unsupported for campaign plans")
    active_stage = str(plan.get("stage") or "s0_local") if args.stage in (None, "auto") else args.stage
    if active_stage not in SUBGRAPH_STAGES:
        raise ProfilerUsageError(f"bench_stage_invalid: {active_stage}")
    plan_partition = str(plan.get("cache_partition") or "shared")
    effective_partition = str(args.cache_partition or plan_partition)
    if plan_partition not in CACHE_PARTITIONS or effective_partition not in CACHE_PARTITIONS:
        raise ProfilerUsageError("bench_cache_partition_invalid")
    if plan_partition == "heldout" and effective_partition != "heldout":
        raise ProfilerUsageError("bench_heldout_partition_override_forbidden")
    modes = vars(args).get("execution_mode")
    if modes:
        cases = [case for case in plan["cases"] if case["capture_mode"] in modes]
        if not cases:
            raise ProfilerUsageError("bench_no_cases_match_execution_mode")
        reverse_index = plan.get("reverse_index", {})
        plan = {**plan, "cases": cases,
                "reverse_index": {case["case_id"]: reverse_index.get(case["case_id"], []) for case in cases}}
    bench_stage("compile_plan", item=str(plan.get("plan_id") or ""))
    gang = _compile_campaign(plan, active_stage, world)
    is_emitter = rank == 0 or plan.get("rank") == rank
    if args.dry_run:
        _emit({**_dry_run_campaign(plan, lease_overlay), "rank": rank, "world_size": world},
              args.output if is_emitter else None)
        return 0
    if args.nnodes > 1 and args.master_addr.strip().lower() in _LOOPBACK_HOSTS:
        raise ProfilerUsageError(
            "bench_multinode_master_addr_required: inter-node run-plan requires a non-loopback --master-addr"
        )
    bench_stage("preflight_device", item=f"rank={rank}")
    if not args.allow_cpu_smoke:
        bootstrap_vllm_ascend_custom_op_env(allow_cpu_smoke=False)
    try:
        import torch
        import torch_npu
    except TimeoutError:
        raise
    except (ImportError, OSError, RuntimeError) as exc:
        _dfx_trace.record_degraded("torch_npu_unavailable", f"{type(exc).__name__}: {exc}")
        if args.allow_cpu_smoke and world == 1 and lease_overlay is None:
            _emit({
                "schema": CAMPAIGN_SCHEMA, **host_memory_copy_smoke(4096),
                "plan_id": plan.get("plan_id"), "case_count": len(plan["cases"]), "rank": rank,
            }, args.output)
            return ExitCode.OK
        if is_emitter:
            _emit({"schema": CAMPAIGN_SCHEMA, "status": "torch_npu_unavailable",
                   "reason": str(exc)[:_REASON_LIMIT], "rank": rank}, args.output)
        return _EXIT_UNAVAIL
    from .abi import device_properties
    from .timing import admit_context, close_context

    l2_bytes = int(args.l2_mib * MIB) if args.l2_mib is not None else resolve_l2_bytes(None, sku=str(plan.get("sku") or ""), torch_npu=torch_npu)
    context = admit_context(
        torch=torch,
        torch_npu=torch_npu,
        allowed_phy_ids=resolve_allowed_phy_ids(args.allowed_phy_ids),
        l2_bytes=l2_bytes,
        allocate=l2_bytes is not None and not args.allow_cpu_smoke,
        allow_cpu_smoke=bool(args.allow_cpu_smoke),
    )
    context.update({"rank": rank, "world_size": world, "l2_bytes": l2_bytes})
    if not args.allow_cpu_smoke:
        _calibrate_context_blocker(context, auto_unit_op=True)
    props = device_properties(torch_npu, context["device"]["ordinal"], torch=torch)
    hw_sku = str(props.get("name") or plan.get("sku") or "unknown")
    env_fp = probe_env_fingerprint(
        sku=hw_sku,
        device_properties=props,
        torch=torch,
        torch_npu=torch_npu,
        explicit_va_commit=args.va_commit,
        timing_protocol_id=CPU_SMOKE_PROTOCOL_ID if args.allow_cpu_smoke else DEFAULT_TIMING_PROTOCOL_ID,
        cache_partition=effective_partition,
        physical_id=context["device"].get("physical_id"),
        allow_npu_smi=not bool(args.allow_cpu_smoke),
    )
    try:
        runtime = TorchJointRuntime(torch, rank=rank, world_size=world, gang=gang, timeout_s=_RDZV_TIMEOUT_S)
        set_rank_device(context.get("device") or {})
        runtime.init_process_group()
        context.update({"dist": runtime.dist, "groups": runtime.groups, "dist_initialized": runtime.initialized})
        executor = OperatorExecutor(torch, context)
        complete = False
        try:
            manifest = execute_campaign(
                plan,
                campaign_dir=args.campaign_dir,
                gang=gang,
                env_fingerprint=env_fp,
                executor=executor,
                protocol=context["protocol"],
                runtime=runtime,
                stage=None if args.stage == "auto" else args.stage,
                rank=rank,
                world_size=world,
                nnodes=int(args.nnodes),
                master_addr=str(args.master_addr),
                training_manifest=args.training_manifest,
                force_remeasure=bool(args.force_remeasure),
                retry_unsupported=bool(args.retry_unsupported),
                l2_bytes=l2_bytes,
                nominal_clock_mhz=props.get("clock_mhz"),
                lease_metadata=lease_receipt_metadata(lease_overlay),
                allow_npu_smi=not bool(args.allow_cpu_smoke),
                physical_id=context["device"].get("physical_id"),
            )
            complete = True
        finally:
            if not complete:
                runtime.abort("campaign worker exited")
            executor.reset()
            runtime.close()
    finally:
        close_context(context)
    if is_emitter:
        _emit(manifest, args.output)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry for ``mindie-profiler bench run-plan``."""
    args = _run_plan_parser().parse_args(list(argv or ()))
    try:
        lease_overlay = _prepare_campaign_lease(args)
    except LeaseReceiptError as exc:
        print(f"mindie-profiler bench run-plan: {exc}", file=sys.stderr)
        return LEASE_USAGE_EXIT_CODE
    return _run_bench_cli(_load_and_execute_cli_plan, None, args, lease_overlay=lease_overlay)


def run_campaign_plan_cli(raw_plan: Mapping[str, Any], argv: Sequence[str]) -> int:
    """Run a planner-supplied wire plan through the same command preflight."""
    args = _run_plan_parser(require_path=False).parse_args(argv)
    try:
        lease_overlay = _prepare_campaign_lease(args)
    except LeaseReceiptError as exc:
        print(f"mindie-profiler bench run-plan: {exc}", file=sys.stderr)
        return LEASE_USAGE_EXIT_CODE
    return _execute_cli_plan(normalize_plan(raw_plan), args, lease_overlay=lease_overlay)


def _load_and_execute_cli_plan(_plan, args, *, lease_overlay):
    bench_stage("compile_plan", item=args.plan)
    plan = load_campaign_plan(args.plan)
    return _execute_cli_plan(plan, args, lease_overlay=lease_overlay)


def _run_bench_cli(run, plan, args, *, lease_overlay):
    if args.dry_run:
        return run(plan, args, lease_overlay=lease_overlay)
    out_dir = args.campaign_dir or (Path(args.output).parent if args.output else None)
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", str(vars(args).get("world_size") or 1)))
    with bench_progress("bench.run-plan", out_dir=out_dir, rank=rank, world_size=world) as progress:
        rc = run(plan, args, lease_overlay=lease_overlay)
        if rc and progress.tracker is not None:
            progress.tracker.fail(f"Profiler benchmark returned exit code {rc}")
        return rc


def _sku_alias_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mindie-profiler bench sku",
        description="Thin L0 preset CLI alias delegating 100% execution to campaign_runner.",
        allow_abbrev=False,
    )
    sku_group = parser.add_mutually_exclusive_group()
    sku_group.add_argument("positional_sku", nargs="?", metavar="sku")
    sku_group.add_argument("--sku")
    parser.add_argument("--domain", type=int, action="append", default=None)
    parser.set_defaults(dtype=BASE_DTYPES)
    parser.add_argument("--dtype", action="append", dest="selected_dtypes")
    parser.add_argument("--campaign-dir", default=".mindie-bench-campaign")
    parser.add_argument("--cache-partition", default=None, choices=CACHE_PARTITIONS)
    parser.add_argument("--training-manifest", default=None)
    parser.add_argument("--va-commit", default=None)
    parser.add_argument("--allowed-phy-ids", default=None)
    parser.add_argument("--l2-mib", type=float, default=None)
    parser.add_argument("--force-remeasure", action="store_true")
    parser.add_argument("--retry-unsupported", action="store_true")
    parser.add_argument("--allow-cpu-smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", "--output", dest="output", default=None)
    add_lease_arguments(parser)
    return parser


def main_sku(argv: Sequence[str] | None = None) -> int:
    """Thin zero-logic CLI alias for ``mindie-profiler bench sku``."""
    args = _sku_alias_parser().parse_args(list(argv or ()))
    try:
        lease_overlay = _prepare_campaign_lease(args)
    except LeaseReceiptError as exc:
        print(f"mindie-profiler bench sku: {exc}", file=sys.stderr)
        return LEASE_USAGE_EXIT_CODE
    if args.limit is not None and args.limit <= 0:
        raise ProfilerUsageError("bench_limit_invalid")
    sku_label = args.sku or args.positional_sku or DAV_2201
    sku = sku_label if sku_label == DAV_2201 else resolve_hardware_sku(sku_label)
    plan = build_l0_plan(sku=sku, domains=args.domain, dtypes=args.selected_dtypes or args.dtype)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    cases = plan["cases"][: args.limit]
    plan = seal_payload(
        {**plan, "world_size": world, "cases": cases, "reverse_index": {c["case_id"]: [] for c in cases}},
        "plan_sha256",
    )
    normalized = normalize_plan(plan)
    args.stage = "s0_local"
    return _execute_cli_plan(normalized, args, lease_overlay=lease_overlay)


def _subgraph_require(condition: bool, reason: str) -> None:
    if not condition:
        raise ProfilerUsageError(reason)


def _subgraph_bounded(value: Any, reason: str, limit: int) -> None:
    _subgraph_require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0 <= int(value) <= limit,
        reason,
    )


def _calibrate_context_blocker(context: dict[str, Any], *, auto_unit_op: bool = False) -> None:
    if context.get("blocker") is not None or context.get("allow_cpu_smoke"):
        return
    runtime = context.get("runtime")
    if runtime is None or not getattr(runtime, "available", False):
        return
    unit_op = context.get("blocker_unit_op")
    if callable(unit_op):
        calibrated = calibrate_blocker(runtime, unit_op)
        context["blocker_receipt"] = calibrated.receipt()
        if calibrated.repeats:
            context["blocker"] = calibrated.build_arm(unit_op)
        return
    torch = context.get("torch")
    if not auto_unit_op or torch is None:
        return
    if not (
        callable(getattr(torch, "randn", None))
        and (callable(getattr(torch, "mm", None)) or callable(getattr(torch, "matmul", None)))
    ):
        return
    ordinal = int((context.get("device") or {}).get("ordinal") or 0)
    cap_bytes = int((context.get("budget") or {}).get("cap_bytes") or 0)
    best_pair: tuple[Any, Any] | None = None
    for size in BLOCKER_UNIT_SIZES:
        candidate_op = make_blocker_unit_op(torch, ordinal, size=size, cap_bytes=cap_bytes)
        calibrated = calibrate_blocker(runtime, candidate_op)
        if best_pair is None or (
            calibrated.calibrated and not best_pair[0].calibrated
        ) or (
            calibrated.calibrated == best_pair[0].calibrated
            and calibrated.effective_hold_ms > best_pair[0].effective_hold_ms
        ):
            best_pair = (calibrated, candidate_op)
        if calibrated.calibrated and calibrated.device_bound:
            break
    if best_pair is None:
        return
    chosen_cal, chosen_op = best_pair
    context["blocker_unit_op"] = chosen_op
    context["blocker_receipt"] = chosen_cal.receipt()
    if chosen_cal.repeats:
        context["blocker"] = chosen_cal.build_arm(chosen_op)


def validate_subgraph_plan(plan: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a legacy ``mindie-bench-subgraph-plan/1`` payload."""
    plan = dict(plan)
    if plan.get("schema") != SUBGRAPH_PLAN_SCHEMA:
        raise ProfilerUsageError(
            f"bench_subgraph_plan_schema: expected {SUBGRAPH_PLAN_SCHEMA}"
        )
    stage = str(plan.get("stage") or "")
    if stage not in SUBGRAPH_STAGES:
        raise ProfilerUsageError(f"bench_subgraph_stage_invalid: {stage!r}")
    if plan.get("rank") is not None:
        _subgraph_bounded(plan["rank"], "bench_subgraph_rank_invalid", MAX_WORLD - 1)
    world = plan.get("world_size", 1)
    _subgraph_bounded(world, "bench_subgraph_world_invalid", MAX_WORLD)
    _subgraph_require(int(world) >= 1, "bench_subgraph_world_invalid")
    modes = plan.get("execution_modes") or list(DEFAULT_EXECUTION_MODES)
    if any(str(mode) not in SUBGRAPH_EXECUTION_MODES for mode in modes):
        raise ProfilerUsageError("bench_subgraph_execution_mode_invalid")
    plan["execution_modes"] = [str(mode) for mode in modes]
    cases = plan.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ProfilerUsageError("bench_subgraph_cases_missing")
    _subgraph_require(len(cases) <= MAX_CASES, "bench_subgraph_cases_too_many")
    normalized = []
    for case in cases:
        if not isinstance(case, Mapping):
            raise ProfilerUsageError("bench_subgraph_case_invalid")
        nodes = case.get("nodes") or []
        if not isinstance(nodes, list) or not nodes:
            raise ProfilerUsageError("bench_subgraph_nodes_missing")
        _subgraph_require(len(nodes) <= MAX_NODES, "bench_subgraph_nodes_too_many")
        edges = case.get("edges") or []
        _subgraph_require(
            isinstance(edges, list) and len(edges) <= MAX_EDGES,
            "bench_subgraph_edges_invalid",
        )
        for node in nodes:
            if not isinstance(node, Mapping):
                raise ProfilerUsageError("bench_subgraph_node_invalid")
            if str(node.get("kind") or "operator") not in SUBGRAPH_NODE_KINDS:
                raise ProfilerUsageError(
                    f"bench_subgraph_node_kind_invalid: {node.get('kind')!r}"
                )
        for edge in edges:
            if not isinstance(edge, Mapping) or "from" not in edge or "to" not in edge:
                raise ProfilerUsageError("bench_subgraph_edge_invalid")
            if str(edge.get("kind") or "data") not in SUBGRAPH_EDGE_KINDS:
                raise ProfilerUsageError("bench_subgraph_edge_kind_invalid")
        _included(case, topological_order(case))
        normalized.append(_normalize_v1_residency(case))
    plan["cases"] = normalized
    return plan


def load_subgraph_plan(path: str | Path) -> dict[str, Any]:
    """Load and validate a legacy ``mindie-bench-subgraph-plan/1`` JSON file."""
    target = Path(path)
    try:
        if target.stat().st_size > MAX_PLAN_BYTES:
            raise ProfilerUsageError("bench_subgraph_plan_too_large")
        payload = json.loads(target.read_text(encoding="utf-8"))
    except TimeoutError:
        raise
    except (OSError, ValueError, UnicodeError) as exc:
        raise ProfilerUsageError(f"bench_subgraph_plan_invalid: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ProfilerUsageError("bench_subgraph_plan_invalid: expected an object")
    _verify_and_strip_plan(payload)
    return validate_subgraph_plan(payload)


def _subgraph_participant_ranks(case: Mapping[str, Any]) -> set[int] | None:
    ranks = case.get("group_ranks")
    if not isinstance(ranks, (list, tuple, set, frozenset)):
        ranks = case.get("participants")
    if not isinstance(ranks, (list, tuple, set, frozenset)):
        return None
    values = {
        int(item) for item in ranks if isinstance(item, int) and not isinstance(item, bool)
    }
    return values or None


def _subgraph_participates(case: Mapping[str, Any], rank: Any) -> bool:
    ranks = _subgraph_participant_ranks(case)
    if ranks is None or rank is None:
        return True
    return int(rank) in ranks


def _subgraph_case_attempted_shape(
    case: Mapping[str, Any], context: Mapping[str, Any]
) -> dict[str, Any]:
    shapes = (context.get("_actual_shape") or {}).get("node_shapes") or {}
    include = set((case.get("timed_boundary") or {}).get("include") or ())
    return next(
        (dict(shape) for node_id, shape in shapes.items() if not include or node_id in include),
        {},
    )


def run_subgraph_plan(
    plan: Mapping[str, Any],
    *,
    runtime: Any = None,
    protocol: MeasurementProtocol | None = None,
    executor: OperatorExecutor | None = None,
    observations: ObservationJournal | str | Path | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Execute every planned case of a v1 subgraph plan through the shared runtime."""
    stage = str(plan["stage"])
    cases = [_normalize_v1_residency(case) for case in plan["cases"]]
    records: list[dict[str, Any]] = []
    if observations is None or isinstance(observations, ObservationJournal):
        journal = observations
    else:
        journal = ObservationJournal(observations)
    context = (getattr(executor, "context", None) or {}) if executor is not None else {}
    if isinstance(context, dict):
        _calibrate_context_blocker(context, auto_unit_op=True)
    context_rank = context.get("rank")
    identity = run_id or f"{plan.get('plan_id') or 'subgraph'}-{uuid.uuid4().hex[:_RUN_SUFFIX_CHARS]}"
    gang = getattr(runtime, "gang", None)
    for index, (case,) in enumerate(bench_cases(((case,) for case in cases), len(cases))):
        if stage == "s0_local" and (
            case.get("stage") == "s1_joint" or case.get("kind") == "fabric"
        ):
            records.append({
                "case_id": str(case.get("case_id")),
                "status": "skipped_stage",
                "reason": "case belongs to s1_joint",
                "split": str(case.get("split") or "train"),
            })
            continue
        if stage == "s1_joint" and gang is None and not _subgraph_participates(case, context_rank):
            records.append({
                "case_id": str(case.get("case_id")),
                "status": "skipped_non_participant",
                "reason": f"rank {context_rank} is not in the declared participant set",
                "split": str(case.get("split") or "train"),
            })
            continue
        reset = getattr(executor, "reset", None)
        if callable(reset):
            reset()
        plan_modes = plan.get("execution_modes") or list(DEFAULT_EXECUTION_MODES)
        if isinstance(context, dict):
            context["_actual_shape"] = {}
        try:
            _included(case, topological_order(case))
            if case_over_budget(case, context.get("budget")):
                records.append({
                    "case_id": str(case.get("case_id")),
                    "status": "over_budget",
                    "split": str(case.get("split") or "train"),
                })
                continue
            if stage == "s0_local":
                record = execute_local_case(
                    executor, case, protocol, runtime=runtime, execution_modes=plan_modes
                )
            else:
                record = execute_joint_case(
                    executor,
                    case,
                    protocol,
                    runtime,
                    execution_modes=plan_modes,
                    blocker=context.get("blocker"),
                    blocker_receipt=context.get("blocker_receipt"),
                    execution_plan=gang.cases[index] if gang is not None else None,
                )
        except InvalidSubgraphSelection:
            raise
        except TimeoutError:
            raise
        except Exception as exc:
            attempted = _subgraph_case_attempted_shape(case, context)
            if isinstance(exc, ProfilerUsageError):
                record = {
                    "case_id": str(case.get("case_id")),
                    "status": "unsupported_binding",
                    "reason": str(exc),
                    "split": str(case.get("split") or "train"),
                }
                if isinstance(exc, BenchUnmodeledOperatorError):
                    record["unmodeled_hint"] = dict(exc.payload)
            else:
                record = {
                    "case_id": str(case.get("case_id")),
                    "status": "over_budget" if _is_oom_error(exc) else "failed",
                    "reason": str(exc)[:_REASON_LIMIT],
                    "split": str(case.get("split") or "train"),
                }
            if attempted:
                record["actual_shape"] = attempted
        records.append(record)
        _emit_case_observations(
            journal, plan, case, record, identity, stage, rank=context_rank
        )
        if callable(reset):
            reset()
        gc.collect() if (len(records) % _CASE_GC_INTERVAL == 0) else gc.collect(0)
        _empty_device_cache(
            getattr(executor, "torch", None) if executor is not None else None,
            context.get("torch_npu") if isinstance(context, Mapping) else None,
        )
    ok = all(
        record["status"] in {"ok", "skipped_stage", "skipped_non_participant"}
        for record in records
    )
    return {
        "schema": SUBGRAPH_RUN_SCHEMA,
        "status": "ok" if ok else "partial",
        "stage": stage,
        "plan_id": plan.get("plan_id"),
        "run_id": identity,
        "case_count": len(cases),
        "records": records,
    }


def _subgraph_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mindie-profiler bench subgraph",
        description="Replay exported S0 local chains or S1 joined subgraphs via campaign_runner.",
        allow_abbrev=False,
    )
    parser.add_argument("--plan", required=True, help="exported subgraph plan JSON or directory with one plan in SHA256SUMS")
    parser.add_argument("--stage", default=None, choices=SUBGRAPH_STAGES, help="override plan stage")
    parser.add_argument(
        "--execution-mode", action="append", default=None, choices=SUBGRAPH_EXECUTION_MODES
    )
    parser.add_argument("--campaign-dir", default=None, help="optional campaign store directory")
    parser.add_argument("--cache-partition", default=None, choices=CACHE_PARTITIONS)
    parser.add_argument("--training-manifest", default=None)
    parser.add_argument("--va-commit", default=None)
    parser.add_argument("--allowed-phy-ids", default=None, help="physical die allowlist")
    parser.add_argument("--l2-mib", type=float, default=None, help="explicit L2 size (MiB)")
    parser.add_argument("--force-remeasure", action="store_true")
    parser.add_argument("--retry-unsupported", action="store_true")
    parser.add_argument(
        "--allow-cpu-smoke", action="store_true", help="permit host-clock smoke runs"
    )
    parser.add_argument("--observations", default=None, help="append observation rows here")
    parser.add_argument("--out", "--output", dest="output", default=None)
    parser.add_argument("--dry-run", action="store_true")
    add_lease_arguments(parser)
    return parser


def _resolve_l2_bytes(args: argparse.Namespace, plan: Mapping[str, Any]) -> int | None:
    if args.l2_mib is not None:
        return int(args.l2_mib * MIB)
    declared = _positive_int(plan.get("l2_bytes"))
    if declared is not None:
        return declared
    hw = plan.get("hardware")
    if isinstance(hw, Mapping):
        declared = _positive_int(hw.get("l2_bytes_per_die")) or _positive_int(hw.get("l2_bytes"))
        if declared is not None:
            return declared
    meta = plan.get("hardware_meta")
    if isinstance(meta, Mapping):
        declared = _positive_int(meta.get("l2_bytes"))
        if declared is not None:
            return declared
    table = _TIMING_CFG.get("sku_l2_bytes")
    if not isinstance(table, Mapping):
        return None
    sku = str(
        plan.get("sku")
        or (hw.get("sku") if isinstance(hw, Mapping) else plan.get("hardware"))
        or ""
    )
    return _positive_int(table.get(sku))


def _subgraph_rank_environment(plan: Mapping[str, Any]) -> tuple[int, int]:
    plan_rank = plan.get("rank")
    rank = int(os.environ.get("RANK", str(plan_rank if plan_rank is not None else 0)))
    world = int(os.environ.get("WORLD_SIZE", str(plan.get("world_size") or 1)))
    return rank, world


def _subgraph_rank_mismatch(plan: Mapping[str, Any], rank: int, world: int) -> bool:
    if plan.get("rank") is not None:
        return (int(plan["rank"]), int(plan.get("world_size") or 1)) != (rank, world)
    return (
        str(plan.get("stage")) == "s1_joint"
        and int(plan.get("world_size") or 1) > 1
        and int(plan.get("world_size") or 1) != world
    )


def main_subgraph(argv: Sequence[str] | None = None) -> int:
    """CLI entry for ``mindie-profiler bench subgraph`` routed through ``campaign_runner``."""
    args = _subgraph_parser().parse_args(list(argv or ()))
    try:
        lease_overlay = _prepare_campaign_lease(args)
    except LeaseReceiptError as exc:
        print(f"mindie-profiler bench subgraph: {exc}", file=sys.stderr)
        return LEASE_USAGE_EXIT_CODE
    raw = _load_raw_plan_json(args.plan)
    is_v2 = str(raw.get("schema") or "") == PLAN_V2_SCHEMA
    if is_v2 or args.campaign_dir:
        if not is_v2:
            _verify_and_strip_plan(raw)
            validate_subgraph_plan(raw)
        normalized = normalize_plan(raw)
        if args.stage:
            normalized["stage"] = args.stage
        args.campaign_dir = args.campaign_dir or ".mindie-bench-campaign"
        return _execute_cli_plan(normalized, args, lease_overlay=lease_overlay)
    _verify_and_strip_plan(raw)
    plan = validate_subgraph_plan(raw)
    if args.stage:
        plan["stage"] = args.stage
    plan["execution_modes"] = list(
        args.execution_mode or list(plan.get("execution_modes") or DEFAULT_EXECUTION_MODES)
    )
    if args.execution_mode:
        plan["cases"] = [
            {**case, "execution_modes": resolve_case_execution_modes({**case, "execution_modes": None}, plan["execution_modes"])}
            for case in plan["cases"]
        ]
    with scoped_lease_env(_effective_campaign_env_overlay(args, lease_overlay)):
        return _run_bench_cli(_run_v1_subgraph_in_env, plan, args, lease_overlay=lease_overlay)


def _run_v1_subgraph_in_env(
    plan: dict[str, Any],
    args: argparse.Namespace,
    *,
    lease_overlay: Mapping[str, Any] | None = None,
) -> int:
    rank, world = _subgraph_rank_environment(plan)
    if _subgraph_rank_mismatch(plan, rank, world):
        _emit(
            {
                "schema": SUBGRAPH_RUN_SCHEMA,
                "status": "rank_mismatch",
                "plan": [plan.get("rank"), plan.get("world_size")],
                "environment": [rank, world],
            },
            args.output,
        )
        return _EXIT_ERR
    summary: dict[str, Any] = {
        "schema": SUBGRAPH_RUN_SCHEMA,
        "status": "dry_run",
        "plan_id": plan.get("plan_id"),
        "stage": plan["stage"],
        "execution_modes": plan["execution_modes"],
        "graph_policy": DECODE_GRAPH_POLICY,
        "case_count": len(plan["cases"]),
        "cases": [
            {
                "case_id": case.get("case_id"),
                "split": case.get("split", "train"),
                "phase": case.get("phase"),
                "archetype": case.get("archetype"),
                "execution_modes": resolve_case_execution_modes(case, plan["execution_modes"]),
                "nodes": [str(node.get("node_id")) for node in case["nodes"]],
            }
            for case in plan["cases"]
        ],
    }
    if lease_overlay is not None:
        summary["lease"] = lease_receipt_metadata(lease_overlay)
    if args.dry_run:
        _emit(portable_receipt(summary, home=os.environ.get("HOME")), args.output)
        return 0
    bench_stage("preflight_device", item=f"rank={rank}")
    if not args.allow_cpu_smoke:
        bootstrap_vllm_ascend_custom_op_env(allow_cpu_smoke=False)
    try:
        import torch
        import torch_npu
    except TimeoutError:
        raise
    except (ImportError, OSError, RuntimeError) as exc:
        _dfx_trace.record_degraded("torch_npu_unavailable", f"{type(exc).__name__}: {exc}")
        _emit(
            {
                "schema": SUBGRAPH_RUN_SCHEMA,
                "status": "torch_npu_unavailable",
                "reason": str(exc)[:_REASON_LIMIT],
            },
            args.output,
        )
        return _EXIT_UNAVAIL
    from .timing import admit_context, close_context

    journal = (ObservationJournal(args.observations)
               if args.observations and rank == 0 else None)
    l2_bytes = _resolve_l2_bytes(args, plan)
    if l2_bytes is None and not args.allow_cpu_smoke:
        l2_bytes = resolve_l2_bytes(None, sku=str(plan.get("sku") or ""), torch_npu=torch_npu)
    context = admit_context(
        torch=torch,
        torch_npu=torch_npu,
        allowed_phy_ids=resolve_allowed_phy_ids(args.allowed_phy_ids),
        l2_bytes=l2_bytes,
        allocate=bool(l2_bytes is not None and not args.allow_cpu_smoke),
        allow_cpu_smoke=bool(args.allow_cpu_smoke),
    )
    context.update({"rank": rank, "world_size": world})
    _calibrate_context_blocker(context, auto_unit_op=True)
    try:
        gang = _compile_campaign(plan, str(plan["stage"]), world) if plan["stage"] == "s1_joint" else None
        runtime = TorchJointRuntime(
            torch, rank=rank, world_size=world, parallel=plan.get("parallel"), cases=plan["cases"], gang=gang
        )
        set_rank_device(context.get("device") or {})
        runtime.init_process_group()
        context.update({
            "dist": runtime.dist,
            "groups": runtime.groups,
            "dist_initialized": runtime.initialized,
        })
        executor = OperatorExecutor(torch, context)
        try:
            result = run_subgraph_plan(
                plan,
                runtime=runtime,
                protocol=context["protocol"],
                executor=executor,
                observations=journal,
            )
        finally:
            reset = getattr(executor, "reset", None)
            if callable(reset):
                reset()
            runtime.close()
    finally:
        close_context(context)
    if lease_overlay is not None:
        result = {**result, "lease": lease_receipt_metadata(lease_overlay)}
    output = f"{args.output}.rank{rank}.json" if args.output and world > 1 else args.output
    _emit(portable_receipt(result, home=os.environ.get("HOME")), output)
    return 0 if result["status"] == "ok" else _EXIT_ERR


__all__ = [
    "MAX_PLAN_BYTES",
    "PLAN_V1_SCHEMA",
    "SUBGRAPH_NODE_SCHEMA",
    "SUBGRAPH_PLAN_SCHEMA",
    "SUBGRAPH_RUN_SCHEMA",
    "build_torchrun_command",
    "load_campaign_plan",
    "load_subgraph_plan",
    "main",
    "main_sku",
    "main_subgraph",
    "normalize_plan",
    "run_campaign",
    "run_subgraph_plan",
    "validate_subgraph_plan",
    "verify_collective_topology",
]
