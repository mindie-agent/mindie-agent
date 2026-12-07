# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Topology-qualified HCCL probe planning and emitted-script control.

[Role]
  Build a deadline-bounded sweep over explicit physical tiers (intra-package
  die, intra-node HCCS mesh/switch, inter-node RoCE/SuperPod) with declared
  rank groups, estimate and admit only affordable samples, emit the standalone
  probe script and dispatch the fitting CLI.

[Invariants]
  * Tiers are explicit rank groups.  Derived tiers are scheduling assumptions
    labelled ``unverified_rank_group`` unless an explicit topology is supplied.
  * ``a2_hccs_8p_mesh`` models A2's ``K_8`` direct peer mesh (``hops=0``,
    ``channel_semantics="per_pair"``), while ``a2_hccs_8p_ring`` remains a
    backwards-compatible preset alias.
  * ``duration_s`` includes warmup, validation, synchronization and a bounded
    cleanup allowance; unaffordable work is marked ``unmeasured``.
  * The emitted script is syntax checked and contains no package imports.

[Timeouts & Locks]
  Planning is in-memory.  The emitted script owns a monotonic deadline plus a
  ``destroy_process_group`` watchdog.

[Side-Effect Policy]
  Writes only explicitly requested plan/script/profile paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mindie_agent.contracts.ascend_identity import detect_chip_family
from mindie_agent.core.cli_kit import AgentArgumentParser, emit_raw_json
from mindie_agent.core.io import atomic_write_text
from mindie_agent.profiler.bench.profiles import profile_section as _bench_profile_section
from mindie_agent.profiler.capture.lease_receipt import (
    LEASE_USAGE_EXIT_CODE,
    LeaseReceiptError,
    add_lease_arguments,
    effective_allowed_phy_ids,
    lease_receipt_metadata,
    resolve_lease_overlay,
    scoped_lease_env,
)
from mindie_agent.profiler.sources.assets import (
    guard_packaged_resource_write,
    load_fabric_probe_presets,
)
from mindie_agent.profiler.sources.events import ProfilerUsageError
from mindie_agent.profiler.sources.values import (
    bounded_count,
    bounded_mapping,
    bounded_sequence,
    load_cli_json,
)

from .fabric_probe_fit import (
    PROFILE_SCHEMA,
    fit_calibrated_fabric_profile,
    fit_p18_hccl_curves,
    parse_fabric_probe_samples,
)
from .fabric_probe_supervisor import (
    render_fabric_probe_script,
    run_live_hccl_probe,
    supervise_probe_processes,
)
from .subgraph_runtime import bench_advance, bench_progress, bench_stage

_HELDOUT_FABRIC_BYTES = frozenset(int(v) for v in _bench_profile_section("sku_microbench")["heldout_fabric_bytes"])
_FABRIC_UPSTREAM_ABI: dict[str, str] = {
    "all_reduce": "hcclAllReduce",
    "all_gather": "hcclAllGather",
    "reduce_scatter": "hcclReduceScatter",
    "all_to_all": "hcclAlltoAll",
    "all_to_all_v": "hcclAlltoAllV",
    "send_recv": "hcclSendRecv",
}


_PRESETS = load_fabric_probe_presets()
_DEFAULTS = _PRESETS["defaults"]

PLAN_SCHEMA = "mindie-fabric-probe-plan/3"
DEFAULT_SIZES = tuple(2 ** int(exp) for exp in _DEFAULTS["size_exponents"])
DEFAULT_OPS = ("all_reduce", "all_gather", "reduce_scatter", "all_to_all", "send_recv")
ALL_TO_ALL_V = "all_to_all_v"
LOCAL_COPY = "tensor_copy"
SUPPORTED_OPS = DEFAULT_OPS + (ALL_TO_ALL_V, LOCAL_COPY)
_LOCAL_ROUTE = "local_memory"
_A2_PLACEMENT = "a2_hccs_8p_mesh"
SMALL_COLLECTIVE_BYTES = int(_DEFAULTS["small_collective_bytes"])
DEVICE_TIMING_MODES = ("eager", "stream_saturated")
BLOCKER_TARGET_MS = float(_DEFAULTS["blocker_target_ms"])
ALL_TO_ALL_V_STYLES = ("uniform", "skew_circulant")
ALL_TO_ALL_V_ELEMENT_BYTES = int(_DEFAULTS["all_to_all_v_element_bytes"])
FP32_ELEMENT_BYTES = ALL_TO_ALL_V_ELEMENT_BYTES  # four-byte float payload element
SKEW_FRACTION = float(_DEFAULTS["skew_fraction"])
MAX_TIERS = int(_DEFAULTS["max_tiers"])

ROUTE_CLASSES: dict[str, dict[str, Any]] = {
    str(name): dict(entry) for name, entry in _PRESETS["route_classes"].items()
}
ROUTE_CLASSES[_LOCAL_ROUTE] = {
    "hops": 0, "rails": 1, "link": "hbm", "protocol": "device_copy",
    "alpha_us": 0.0, "beta_ns_per_byte": 0.0,
}
PLACEMENT_PRESETS: dict[str, dict[str, Any]] = {
    str(name): dict(entry) for name, entry in _PRESETS["placement_presets"].items()
}

SYNC_OVERHEAD_US = float(_DEFAULTS["sync_overhead_us"])
INIT_OVERHEAD_US = float(_DEFAULTS["init_overhead_us"])
GROUP_CREATE_OVERHEAD_US = float(_DEFAULTS["group_create_overhead_us"])
VALIDATION_OVERHEAD_US = float(_DEFAULTS["validation_overhead_us"])

_DEFAULT_WORLD = int(_DEFAULTS["default_world_size"])
_DEFAULT_PER_NODE = int(_DEFAULTS["default_ranks_per_node"])
_DEFAULT_DIES = int(_DEFAULTS["default_dies_per_package"])
_DEFAULT_DURATION_S = float(_DEFAULTS["default_duration_s"])
_DEFAULT_WARMUP = int(_DEFAULTS["default_warmup"])
_DEFAULT_ITERS = int(_DEFAULTS["default_iterations"])
_MAX_RANK = int(_DEFAULTS["max_rank_id"])
_MAX_WORLD = int(_DEFAULTS["max_world_size"])
_MAX_DURATION_S = float(_DEFAULTS["max_duration_s"])
_MIN_SIZE = int(_DEFAULTS["min_size_bytes"])
_MAX_SIZE = int(_DEFAULTS["max_size_bytes"])
_MAX_SIZES = int(_DEFAULTS["max_sizes"])
_MAX_GROUP_BUF = int(_DEFAULTS["max_group_buffer_bytes"])
_MAX_ADMITTED = int(_DEFAULTS["max_admitted"])
_MAX_PAIRS = int(_DEFAULTS["max_pairs"])
_MAX_ROUNDS = int(_DEFAULTS["max_pair_rounds"])
_MAX_LABEL = int(_DEFAULTS["max_tier_label_chars"])
_CLEANUP_MAX_S = float(_DEFAULTS["cleanup_max_s"])
_CLEANUP_MIN_S = float(_DEFAULTS["cleanup_min_s"])
_CLEANUP_FRAC = float(_DEFAULTS["cleanup_fraction"])
_MIN_SAMPLE_US = float(_DEFAULTS["min_sample_cost_us"])
_BUDGET_EPS_S = float(_DEFAULTS["budget_epsilon_s"])
_ROUND_S = int(_DEFAULTS["round_s_digits"])
_EXIT_ERR = int(_DEFAULTS["exit_error"])


def _route_metadata(name: str, item: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Resolve ``(h, f)`` route metadata; labels may carry an instance suffix."""
    item = item or {}
    route = str(item.get("route") or name.split(".", 1)[0])
    priors = ROUTE_CLASSES.get(route)
    if priors is None:
        raise ProfilerUsageError(f"unknown topology tier {name!r}")
    hops = item.get("hops", priors["hops"])
    rails = item.get("rails", priors["rails"])
    for label, value in (("hops", hops), ("rails", rails)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ProfilerUsageError(f"topology {label} must be a non-negative integer")
    meta: dict[str, Any] = {
        "route": route,
        "hops": int(hops),
        "rails": max(1, int(rails)),
        "link": str(item.get("link") or priors["link"]),
        "protocol": str(item.get("protocol") or priors["protocol"]),
        "route_label": f"{route}(h={int(hops)},f={max(1, int(rails))})",
    }
    semantics = item.get("channel_semantics") or priors.get("channel_semantics")
    if semantics:
        meta["channel_semantics"] = str(semantics)
    return meta


def _default_topology(
    world_size: int, ranks_per_node: int, dies_per_package: int, nodes: int
) -> list[dict[str, Any]]:
    tiers, ranks = [], list(range(world_size))
    if world_size == 1:
        tiers.append({"tier": _LOCAL_ROUTE, "ranks": ranks, "available": True})
    if dies_per_package >= 2 and world_size >= 2:
        tiers.append({"tier": "intra_package_die", "ranks": [0, 1], "available": True})
    if ranks_per_node >= 2:
        group = ranks[: min(ranks_per_node, world_size)]
        tiers.append({"tier": "intra_node_hccs", "ranks": group, "available": len(group) >= 2})
    if nodes >= 2 and ranks_per_node >= 1 and world_size > ranks_per_node:
        group = [idx * ranks_per_node for idx in range(nodes) if idx * ranks_per_node < world_size]
        tiers.append({"tier": "inter_node_roce", "ranks": group, "available": len(group) >= 2})
    return [{
        **tier, **_route_metadata(tier["tier"], tier),
        "pairs": _pairs(tier["ranks"]), "rail_pairs": False,
    } for tier in tiers]


def _explicit_topology(topology: Any, world_size: int) -> list[dict[str, Any]]:
    if not isinstance(topology, dict) or not isinstance(topology.get("tiers"), list):
        raise ProfilerUsageError("topology must be {'tiers': [{'tier','ranks',...}]}")
    tiers = []
    for item in bounded_sequence(topology["tiers"], "tiers", MAX_TIERS):
        if not isinstance(item, dict):
            raise ProfilerUsageError("topology tier must be an object")
        name = str(item.get("tier") or "")
        if not name or len(name) > _MAX_LABEL:
            raise ProfilerUsageError("topology tier label must be 1..64 characters")
        route = _route_metadata(name, item)
        ranks = [
            bounded_count(rank, "topology rank", 0, world_size - 1)
            for rank in bounded_sequence(item.get("ranks", ()), "ranks", _MAX_WORLD)
        ]
        if len(set(ranks)) != len(ranks) or any(tier["tier"] == name for tier in tiers):
            raise ProfilerUsageError("topology has duplicate ranks or tiers")
        ranks.sort()
        explicit_pairs = item.get("pairs")
        pairs = (_validated_pairs(explicit_pairs, world_size)
                 if explicit_pairs is not None else _pairs(ranks))
        rounds = (_validated_pair_rounds(item.get("pair_rounds"), world_size)
                  if item.get("pair_rounds") is not None else [])
        tiers.append({
            "tier": name, "ranks": ranks, **route, "pairs": pairs, "pair_rounds": rounds,
            "rail_pairs": bool(item.get("rail_pairs", False)),
            "available": len(ranks) >= (1 if name == _LOCAL_ROUTE else 2)
            and bool(item.get("available", True)),
        })
    return tiers


def _validated_pairs(pairs: Any, world_size: int) -> list[list[int]]:
    result: list[list[int]] = []
    for pair in bounded_sequence(pairs, "pairs", _MAX_PAIRS):
        values = bounded_sequence(pair, "pair", 2)
        if len(values) != 2:
            raise ProfilerUsageError("pair must contain two ranks")
        first, second = (
            bounded_count(val, "pair rank", 0, world_size - 1) for val in values
        )
        if first == second:
            raise ProfilerUsageError("a rail pair needs two distinct ranks")
        result.append([first, second])
    return result


def _validated_pair_rounds(rounds: Any, world_size: int) -> list[list[list[int]]]:
    return [
        _validated_pairs(round_, world_size)
        for round_ in bounded_sequence(rounds, "pair_rounds", _MAX_ROUNDS)
    ]


def _pairs(ranks: list[int]) -> list[list[int]]:
    return [[ranks[i], ranks[i + 1]] for i in range(0, len(ranks) - 1, 2)]


def _finite(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProfilerUsageError("fabric probe requires non-boolean numeric parameters")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ProfilerUsageError("fabric probe requires finite numeric parameters") from exc
    if not math.isfinite(number):
        raise ProfilerUsageError("fabric probe requires finite numeric parameters")
    return number


def _resolve_placement(
    world_size: Any,
    ranks_per_node: Any,
    dies_per_package: Any,
    nodes: Any,
    placement: Any,
) -> tuple[int, int, int, int, Any]:
    preset = None
    if placement is not None:
        preset = PLACEMENT_PRESETS.get(str(placement))
        if preset is None:
            raise ProfilerUsageError(f"unknown placement preset {placement!r}")

    def pick(value: Any, key: str, default: int) -> int:
        return (
            value
            if value is not None
            else (int(preset[key]) if preset is not None else default)
        )

    world = pick(world_size, "world_size", _DEFAULT_WORLD)
    bounded_count(world, "world_size", 1, _MAX_WORLD)
    per_node = pick(ranks_per_node, "ranks_per_node", min(world, _DEFAULT_PER_NODE))
    bounded_count(per_node, "ranks_per_node", 1, _MAX_WORLD)
    dies = pick(dies_per_package, "dies_per_package", _DEFAULT_DIES)
    node_count = (
        pick(nodes, "nodes", 1)
        if nodes is not None or preset is not None
        else (world + per_node - 1) // per_node
    )
    return world, per_node, dies, node_count, preset


def _timing_modes(size: int, requested: Any) -> list[str]:
    if requested is None:
        return (list(DEVICE_TIMING_MODES) if int(size) <= SMALL_COLLECTIVE_BYTES
                else [DEVICE_TIMING_MODES[0]])
    modes = [
        str(mode)
        for mode in bounded_sequence(requested, "timing_modes", len(DEVICE_TIMING_MODES))
    ]
    if not modes or any(mode not in DEVICE_TIMING_MODES for mode in modes):
        raise ProfilerUsageError(f"unknown timing modes: {modes}")
    return modes


def _hccl_driver_caps(sku: str | None, driver_version: str | None) -> dict[str, int]:
    from .l0_presets import evaluate_hardware_guards

    affected_driver = "25.6.rc1"
    if not ((sku is not None and (sku.upper() == "A5" or detect_chip_family(sku) == "A5"))
            or (driver_version is not None and affected_driver in driver_version)):
        return {}
    caps = {
        op: guard.max_bytes
        for op in ("reduce_scatter", "all_gather")
        for guard in evaluate_hardware_guards("A5", op, driver_version=affected_driver)
        if guard.max_bytes is not None
    }
    caps.update(all_to_all=64 * 1024 * 1024, all_to_all_v=64 * 1024 * 1024)
    return caps


def build_fabric_probe_plan(
    *,
    world_size: int | None = None,
    ranks_per_node: int | None = None,
    duration_s: float = _DEFAULT_DURATION_S,
    sizes: tuple[int, ...] | list[int] | None = None,
    ops: tuple[str, ...] | list[str] | None = None,
    warmup: int = _DEFAULT_WARMUP,
    iterations: int = _DEFAULT_ITERS,
    topology: dict[str, Any] | None = None,
    dies_per_package: int | None = None,
    nodes: int | None = None,
    placement: str | None = None,
    sku: str | None = None,
    timing_modes: tuple[str, ...] | list[str] | None = None,
    allowed_phy_ids: Sequence[int] | None = None,
    run_id: str | None = None,
    aicpu_isolation: bool = False,
    driver_version: str | None = None,
) -> dict[str, Any]:
    """Admit affordable HCCL probe work across declared or derived fabric tiers."""
    if topology is not None:
        topology = bounded_mapping(topology, "topology")
    if (placement is None and topology is None and sku and detect_chip_family(sku) == "A2"
            and nodes in (None, 1) and world_size in (None, PLACEMENT_PRESETS[_A2_PLACEMENT]["world_size"])
            and ranks_per_node in (None, PLACEMENT_PRESETS[_A2_PLACEMENT]["ranks_per_node"])):
        placement = _A2_PLACEMENT
    run_id = str(run_id or os.environ.get("MINDIE_PROBE_RUN_ID") or "")
    phy_ids = None
    if allowed_phy_ids is not None:
        phy_ids = sorted({
            bounded_count(val, "allowed physical id", 0, _MAX_RANK)
            for val in bounded_sequence(allowed_phy_ids, "allowed_phy_ids", _MAX_WORLD)
        })
    world_size, ranks_per_node, dies_per_package, nodes, preset = _resolve_placement(
        world_size, ranks_per_node, dies_per_package, nodes, placement
    )
    bounded_count(dies_per_package, "dies_per_package", 1, _MAX_WORLD)
    bounded_count(nodes, "nodes", 1, _MAX_WORLD)
    if not (nodes - 1) * ranks_per_node < world_size <= nodes * ranks_per_node:
        raise ProfilerUsageError("fabric probe rank count does not match node placement")
    bounded_count(warmup, "warmup")
    bounded_count(iterations, "iterations", 1)
    duration_s = _finite(duration_s)
    if not 0 < duration_s <= _MAX_DURATION_S:
        raise ProfilerUsageError("fabric probe duration_s must be in (0, 600]")
    size_list = sorted({
        bounded_count(size, "size bytes", _MIN_SIZE, _MAX_SIZE)
        for size in bounded_sequence(DEFAULT_SIZES if sizes is None else sizes, "sizes", _MAX_SIZES)
    })
    if not size_list:
        raise ProfilerUsageError("fabric probe needs at least one size >= 4 KiB")
    default_ops = (LOCAL_COPY,) if world_size == 1 else ("all_reduce",) if world_size == 2 and topology is None else DEFAULT_OPS
    op_list = list(bounded_sequence(default_ops if ops is None else ops, "ops", len(SUPPORTED_OPS)))
    caps = _hccl_driver_caps(sku, driver_version)
    applied_caps = {op: caps[op] for op in op_list if op in caps}
    unknown = [op for op in op_list if op not in SUPPORTED_OPS]
    if unknown:
        raise ProfilerUsageError(f"unknown probe operations: {unknown}")
    if len(set(op_list)) != len(op_list):
        raise ProfilerUsageError("fabric probe operations must be unique")
    if ALL_TO_ALL_V in op_list:
        misaligned = [s for s in size_list if s % ALL_TO_ALL_V_ELEMENT_BYTES != 0]
        if misaligned:
            raise ProfilerUsageError(
                f"all_to_all_v sizes must be multiples of "
                f"{ALL_TO_ALL_V_ELEMENT_BYTES} bytes: {misaligned[:2]}"
            )
    declared_topology = topology is not None
    if preset is not None and topology is None:
        topology = {"tiers": [dict(tier) for tier in preset["tiers"]]}
    tiers = (_explicit_topology(topology, world_size)
             if topology is not None
             else _default_topology(world_size, ranks_per_node, dies_per_package, nodes))
    if any(op in {"all_gather", "reduce_scatter", "all_to_all", ALL_TO_ALL_V} for op in op_list):
        factor = 2 if ALL_TO_ALL_V in op_list else 1
        for tier in tiers:
            for op in set(op_list) & {"all_gather", "reduce_scatter", "all_to_all", ALL_TO_ALL_V}:
                max_size = max((size for size in size_list if op not in caps or size <= caps[op]), default=0)
                bounded_count(max_size * len(tier["ranks"]) * factor, "group buffer bytes", 0, _MAX_GROUP_BUF)
    cleanup_s = min(_CLEANUP_MAX_S, max(_CLEANUP_MIN_S, duration_s * _CLEANUP_FRAC))
    measurement_s = max(0.0, duration_s - cleanup_s)
    init_s = INIT_OVERHEAD_US / 1_000_000.0
    group_create_s = GROUP_CREATE_OVERHEAD_US * max(1, len(tiers)) / 1_000_000.0
    fixed_s = init_s + group_create_s + cleanup_s
    remaining_us = max(0.0, (float(duration_s) - fixed_s) * 1_000_000.0)
    estimated_us = warmup_us = measure_us = 0.0
    validation_count = 0
    admitted: list[dict[str, Any]] = []
    unmeasured: list[dict[str, Any]] = []
    per_tier: dict[str, Any] = {}
    for tier in tiers:
        prior = ROUTE_CLASSES[tier["route"]]
        tier_iters: dict[str, int] = {}
        admitted_count = 0
        if not tier.get("available"):
            unmeasured.append({"tier": tier["tier"], "reason": "tier_not_realizable"})
            per_tier[tier["tier"]] = {"iterations_per_size": {}, "admitted": 0,
                                     "status": "unavailable"}
            continue
        for op in op_list:
            if (op == LOCAL_COPY) != (tier["route"] == _LOCAL_ROUTE):
                unmeasured.append({"tier": tier["tier"], "op": op, "reason": "incompatible_tier"})
                continue
            pairs = tier.get("pairs") or _pairs(tier["ranks"])
            participants = len(pairs) * 2 if op == "send_recv" else len(tier["ranks"])
            if participants < (1 if op == LOCAL_COPY else 2):
                unmeasured.append(
                    {"tier": tier["tier"], "op": op, "reason": "insufficient_participants"}
                )
                continue
            for size in size_list:
                if op in caps and size > caps[op]:
                    unmeasured.append({"tier": tier["tier"], "op": op, "bytes": size,
                                       "reason": "driver_size_cap", "max_bytes": caps[op]})
                    continue
                if op == "all_to_all" and max(1, int(size) // FP32_ELEMENT_BYTES) % len(tier["ranks"]) != 0:
                    unmeasured.append({"tier": tier["tier"], "op": op, "bytes": size,
                                       "reason": "indivisible_group_payload"})
                    continue
                modes = _timing_modes(size, timing_modes)
                predicted_us = prior["alpha_us"] + prior["beta_ns_per_byte"] * size / 1000.0
                sample_cost_us = (predicted_us + SYNC_OVERHEAD_US) * len(modes)
                if "stream_saturated" in modes:
                    sample_cost_us += BLOCKER_TARGET_MS * 1000.0
                if op == ALL_TO_ALL_V:
                    sample_cost_us *= len(ALL_TO_ALL_V_STYLES)
                avail_for_combo_us = remaining_us - estimated_us - VALIDATION_OVERHEAD_US
                affordable = int(max(0.0, avail_for_combo_us) / max(sample_cost_us, _MIN_SAMPLE_US))
                count = min(int(iterations), max(0, affordable - int(warmup)))
                combo_us = (int(warmup) + count) * sample_cost_us + VALIDATION_OVERHEAD_US
                if count < 1 or estimated_us + combo_us > remaining_us:
                    unmeasured.append(
                        {"tier": tier["tier"], "op": op, "bytes": size, "reason": "budget_exhausted"}
                    )
                    continue
                estimated_us += combo_us
                warmup_us += int(warmup) * sample_cost_us
                measure_us += count * sample_cost_us
                validation_count += 1
                entry: dict[str, Any] = {
                    "tier": tier["tier"],
                    "op": op,
                    "bytes": size,
                    "iterations": count,
                    "warmup": int(warmup),
                    "regime": "isolated",
                    "timing_modes": modes,
                    "route": tier["route"],
                    "hops": tier["hops"],
                    "rails": tier["rails"],
                }
                if tier.get("channel_semantics"):
                    entry["channel_semantics"] = tier["channel_semantics"]
                if tier.get("rail_pairs"):
                    entry["pairs"] = [list(pair) for pair in pairs]
                    if tier.get("pair_rounds"):
                        entry["pair_rounds"] = tier["pair_rounds"]
                if op == ALL_TO_ALL_V:
                    entry["split_styles"] = list(ALL_TO_ALL_V_STYLES)
                admitted.append(entry)
                tier_iters[str(size)] = max(tier_iters.get(str(size), 0), count)
                admitted_count += 1
        per_tier[tier["tier"]] = {
            "iterations_per_size": tier_iters,
            "admitted": admitted_count,
            "status": "admitted" if admitted_count else "unmeasured",
            "op_count": len(op_list),
        }
    validation_s = validation_count * VALIDATION_OVERHEAD_US / 1_000_000.0
    warmup_s = warmup_us / 1_000_000.0
    measured_s = measure_us / 1_000_000.0
    estimated_total_s = (
        init_s + group_create_s + warmup_s + measured_s + validation_s + cleanup_s
    )
    within_budget = estimated_total_s <= float(duration_s) + _BUDGET_EPS_S
    admitted_ok = bool(admitted) and within_budget
    status = "admitted" if admitted_ok else "rejected" if not within_budget else "unmeasured"
    topology_label = (
        "explicit_topology"
        if declared_topology
        else "declared_placement"
        if preset is not None
        else "unverified_rank_group"
    )
    breakdown = {
        "init_cost_s": round(init_s, _ROUND_S),
        "group_create_s": round(group_create_s, _ROUND_S),
        "warmup_s": round(warmup_s, _ROUND_S),
        "measure_s": round(measured_s, _ROUND_S),
        "validation_s": round(validation_s, _ROUND_S),
        "cleanup_s": round(cleanup_s, _ROUND_S),
    }
    routes_map: dict[str, dict[str, Any]] = {}
    for tier in tiers:
        route_entry = {
            "route": tier["route"],
            "hops": tier["hops"],
            "rails": tier["rails"],
            "protocol": tier["protocol"],
            "link": tier["link"],
            "route_label": tier["route_label"],
        }
        if tier.get("channel_semantics"):
            route_entry["channel_semantics"] = tier["channel_semantics"]
        routes_map[tier["tier"]] = route_entry
    preset_meta = None
    if placement is not None:
        preset_meta = {
            "name": placement,
            "declared": True,
            "physical_verification": declared_topology,
        }
        if preset and preset.get("channel_semantics"):
            preset_meta["channel_semantics"] = preset["channel_semantics"]
        if preset and preset.get("legacy_alias_for"):
            preset_meta["legacy_alias_for"] = preset["legacy_alias_for"]
    seed: list[Any] = [
        placement, world_size, ranks_per_node, nodes, duration_s, size_list, op_list,
        [(tier["tier"], tier["ranks"]) for tier in tiers],
    ]
    if applied_caps or aicpu_isolation or driver_version is not None:
        seed.append((applied_caps, aicpu_isolation, driver_version))
    # Plan v3 IDs also serve as default run IDs. Preserve the original seed bytes.
    plan_id = "fabric-probe-" + hashlib.sha256(json.dumps(seed).encode("utf-8")).hexdigest()
    explicit_run = bool(run_id)
    if not run_id:
        run_id = plan_id
    return {
        "schema": PLAN_SCHEMA,
        **({"driver_caps_applied": applied_caps} if applied_caps else {}),
        **({"driver_version": driver_version} if driver_version is not None else {}),
        **({"aicpu_isolation": True, "aic_metrics": "PipeUtilization"} if aicpu_isolation else {}),
        "run_id": run_id,
        "explicit_run_id": explicit_run,
        "plan_id": plan_id,
        "status": status,
        "world_size": int(world_size),
        "ranks_per_node": int(ranks_per_node),
        "nodes": int(nodes),
        "dies_per_package": int(dies_per_package),
        "budget_s": float(duration_s),
        "budget": {
            "within_budget": within_budget,
            "estimated_s": round(estimated_total_s, _ROUND_S),
            "budget_s": float(duration_s),
        },
        "topology_label": topology_label,
        "topology_source": (
            "explicit_host_map"
            if declared_topology
            else "declared_placement"
            if preset is not None
            else "rank_count_assumption"
        ),
        "physical_verification": declared_topology,
        "deadline": {
            "mode": "time.monotonic",
            "duration_s": float(duration_s),
            "measurement_budget_s": round(measurement_s, _ROUND_S),
            "cleanup_allowance_s": round(cleanup_s, _ROUND_S),
            "init_cost_s": round(init_s, _ROUND_S),
            "group_create_s": round(group_create_s, _ROUND_S),
            "validation_s": round(validation_s, _ROUND_S),
            "includes_warmup": True,
            "includes_validation": True,
            "includes_synchronization": True,
            "max_wall_s": float(duration_s),
        },
        "admission": {
            "admitted": admitted_ok,
            "reason": None if admitted_ok else "estimated_cost_exceeds_budget",
            "estimated_s": round(estimated_total_s, _ROUND_S),
            "budget_s": float(duration_s),
            "breakdown_s": breakdown,
        },
        "warmup": max(0, int(warmup)),
        "max_iterations": int(iterations),
        "sizes_bytes": size_list,
        "ops": op_list,
        "tiers": [
            {
                **tier,
                "group_size": len(tier["ranks"]),
                "pairs": tier["pairs"],
                "physical_verification": declared_topology,
                "topology_label": topology_label,
            }
            for tier in tiers
        ],
        "topology": topology
        or {
            "mode": "derived",
            "ranks_per_node": int(ranks_per_node),
            "nodes": int(nodes),
            "dies_per_package": int(dies_per_package),
        },
        "iterations": per_tier,
        "admitted": admitted,
        "unmeasured": unmeasured,
        "estimated_measurement_s": round(measured_s, _ROUND_S),
        "estimated_s": round(estimated_total_s, _ROUND_S),
        "estimated_breakdown_s": breakdown,
        "cleanup_allowance_s": round(cleanup_s, _ROUND_S),
        "pairwise": {
            "op": "send_recv",
            "pairs_by_tier": {tier["tier"]: tier["pairs"] for tier in tiers},
            "pair_rounds_by_tier": {
                tier["tier"]: tier["pair_rounds"]
                for tier in tiers
                if tier.get("pair_rounds")
            },
        },
        "multi_rank": {
            "ops": [op for op in op_list if op != "send_recv"],
            "world_size": int(world_size),
        },
        "routes": routes_map,
        "rail_pairs": {
            tier["tier"]: [list(pair) for pair in tier["pairs"]]
            for tier in tiers
            if tier.get("rail_pairs")
        },
        "pair_rounds": {
            tier["tier"]: [[list(pair) for pair in round_] for round_ in tier["pair_rounds"]]
            for tier in tiers
            if tier.get("pair_rounds")
        },
        "timing": {
            "device_event": True,
            "host_enqueue_qualified": True,
            "max_across_ranks": True,
            "blocker_target_ms": BLOCKER_TARGET_MS,
            "modes": list(DEVICE_TIMING_MODES),
            "small_collective_bytes": SMALL_COLLECTIVE_BYTES,
            "host_fallback": "declared when torch.npu.Event is unavailable",
        },
        "all_to_all_v": {
            "styles": list(ALL_TO_ALL_V_STYLES),
            "element_bytes": ALL_TO_ALL_V_ELEMENT_BYTES,
            "skew_fraction": SKEW_FRACTION,
            "rule": "quotient_remainder_circulant_then_half_peer_transfer",
            "recv_equals_send_transpose": True,
        },
        "placement": placement,
        "allowed_phy_ids": phy_ids,
        "placement_preset": preset_meta,
    }


def validate_plan(plan: Mapping[str, Any]) -> dict[str, Any]:
    plan = bounded_mapping(plan, "plan")
    if not isinstance(plan, Mapping) or plan.get("schema") != PLAN_SCHEMA:
        raise ProfilerUsageError(f"expected plan schema {PLAN_SCHEMA}")
    for field in ("world_size", "sizes_bytes", "ops", "tiers", "admitted"):
        if field not in plan:
            raise ProfilerUsageError(f"plan missing {field}")
    world = bounded_count(plan["world_size"], "world_size", 1, _MAX_WORLD)
    for field in ("ranks_per_node", "dies_per_package", "nodes"):
        bounded_count(plan.get(field, 1), field, 1, _MAX_WORLD)
    bounded_count(plan.get("warmup", 0), "warmup")
    bounded_count(plan.get("max_iterations", 1), "max_iterations", 1)
    for size in bounded_sequence(plan["sizes_bytes"], "sizes", _MAX_SIZES):
        bounded_count(size, "size bytes", _MIN_SIZE, _MAX_SIZE)
    ops = bounded_sequence(plan["ops"], "ops", len(SUPPORTED_OPS))
    if any(str(op) not in SUPPORTED_OPS for op in ops):
        raise ProfilerUsageError("plan contains an unsupported probe operation")
    if len(set(ops)) != len(ops):
        raise ProfilerUsageError("fabric probe operations must be unique")
    tiers = _explicit_topology({"tiers": plan["tiers"]}, world)
    if len(plan["tiers"]) != len(tiers):
        raise ValueError("probe plan and normalized topology tier counts differ")
    for tier, normalized in zip(plan["tiers"], tiers, strict=True):
        group = bounded_count(
            tier.get("group_size", len(normalized["ranks"])), "group_size", 0, world
        )
        if group != len(normalized["ranks"]):
            raise ProfilerUsageError("group_size does not match topology ranks")
        if (tier.get("route"), tier.get("hops"), tier.get("rails")) != (
            normalized["route"],
            normalized["hops"],
            normalized["rails"],
        ):
            raise ProfilerUsageError("tier route metadata does not match its label")
        entry = (plan.get("routes") or {}).get(tier["tier"])
        if entry is not None and (
            entry.get("route"),
            entry.get("hops"),
            entry.get("rails"),
        ) != (normalized["route"], normalized["hops"], normalized["rails"]):
            raise ProfilerUsageError("plan routes disagree with the tier entries")
        for pair in bounded_sequence(tier.get("pairs", ()), "pairs", _MAX_PAIRS):
            if len(bounded_sequence(pair, "pair", 2)) != 2:
                raise ProfilerUsageError("pair must contain two ranks")
            for rank in pair:
                bounded_count(rank, "pair rank", 0, world - 1)
        for round_ in bounded_sequence(
            tier.get("pair_rounds", ()) or (), "pair_rounds", _MAX_ROUNDS
        ):
            for pair in bounded_sequence(round_, "pair round", _MAX_PAIRS):
                if len(bounded_sequence(pair, "pair", 2)) != 2:
                    raise ProfilerUsageError("pair must contain two ranks")
                for rank in pair:
                    bounded_count(rank, "pair rank", 0, world - 1)
    for value in plan.get("allowed_phy_ids") or ():
        bounded_count(value, "allowed physical id", 0, _MAX_RANK)
    for item in bounded_sequence(plan["admitted"], "admitted", _MAX_ADMITTED):
        if item.get("op") == LOCAL_COPY and (world != 1 or item.get("tier") != _LOCAL_ROUTE):
            raise ProfilerUsageError("local memory copy requires a single-rank local tier")
        bounded_count(item.get("iterations", 0), "iterations")
        bounded_count(item.get("warmup", plan.get("warmup", 0)), "warmup")
        bounded_count(item.get("bytes"), "size bytes", _MIN_SIZE, _MAX_SIZE)
        group = next(
            (len(tier["ranks"]) for tier in tiers if tier["tier"] == item.get("tier")),
            0,
        )
        modes = bounded_sequence(
            item.get("timing_modes", DEVICE_TIMING_MODES),
            "timing_modes",
            len(DEVICE_TIMING_MODES),
        )
        if any(str(mode) not in DEVICE_TIMING_MODES for mode in modes):
            raise ProfilerUsageError("admitted item has an unknown timing mode")
        if item.get("op") in {"all_gather", "reduce_scatter", "all_to_all", ALL_TO_ALL_V}:
            factor = 2 if item.get("op") == ALL_TO_ALL_V else 1
            bounded_count(
                item["bytes"] * group * factor, "group buffer bytes", 0, _MAX_GROUP_BUF
            )
    if plan.get("deadline", {}).get("mode") != "time.monotonic":
        raise ProfilerUsageError("plan deadline must be a monotonic deadline")
    admission = plan.get("admission") or {}
    for section in (plan, plan.get("deadline") or {}, admission):
        for key, value in section.items():
            if key.endswith("_s") and value is not None and not isinstance(value, Mapping):
                _finite(value)
    if admission.get("admitted") and _finite(
        admission.get("estimated_s", 0.0)
    ) > _finite(admission.get("budget_s", 0.0)) + _BUDGET_EPS_S:
        raise ProfilerUsageError("plan admits work whose estimated cost exceeds its budget")
    return dict(plan)


def _fabric_link_tier(route: str) -> str:
    text = str(route or "").strip().lower()
    if text.startswith("inter_node"):
        return "inter_node"
    if text.startswith("intra_package"):
        return "intra_4p"
    return "intra_node"


def _fabric_a2av_splits(group_size: int, total_elements: int, style: str) -> list[int]:
    quotient, remainder = divmod(int(total_elements), max(1, int(group_size)))
    send = [quotient + (1 if idx < remainder else 0) for idx in range(max(1, int(group_size)))]
    if style == "skew_circulant" and len(send) >= 2:
        moved = send[1] // 2
        if moved:
            send[1] -= moved
            send[2 % len(send)] += moved
    return send


def fabric_plan_to_bench_plan_v2(
    plan: Mapping[str, Any],
    *,
    sku: str = "declared",
    soc_arch: str | None = None,
    cache_partition: str = "shared",
    residency: str = "cold_hbm",
) -> dict[str, Any]:
    """Compile a validated fabric probe plan into a sealed ``mindie-bench-plan/2`` plan."""
    from mindie_agent.profiler.bench.campaign_store import (
        PLAN_V2_SCHEMA,
        canonical_case_id,
        canonical_key_digest,
        normalize_canonical_key,
        seal_payload,
    )
    from mindie_agent.profiler.bench.env_fingerprint import infer_soc_arch

    validated = validate_plan(plan)
    resolved_sku = str(sku if sku and sku != "declared" else (validated.get("sku") or validated.get("hardware") or "declared"))
    resolved_arch = str(soc_arch or infer_soc_arch(resolved_sku))
    tiers_by_name = {str(t["tier"]): t for t in validated["tiers"]}
    cases: list[dict[str, Any]] = []
    reverse_index: dict[str, list[dict[str, Any]]] = {}
    seen_keys: set[tuple[str, str, str]] = set()
    seq = 0
    stage = "s0_local" if validated["world_size"] == 1 else "s1_joint"
    for item in validated.get("admitted") or ():
        tier = tiers_by_name.get(str(item["tier"]))
        if tier is None:
            continue
        ranks = [int(r) for r in tier["ranks"]]
        op = str(item["op"])
        size = int(item["bytes"])
        modes = list(item.get("timing_modes") or ("eager",))
        styles = list(item.get("split_styles") or ("uniform",)) if op == ALL_TO_ALL_V else [None]
        route = str(tier["route"])
        link_tier = _fabric_link_tier(route)
        algo = "ring" if "ring" in route else "mesh" if "mesh" in route else "direct"
        local = op == LOCAL_COPY
        kind = "operator" if local else "collective"
        abi_backend = "cann_aclnn" if local else "hccl_mc2"
        upstream_abi = "aclnnInplaceCopy" if local else _FABRIC_UPSTREAM_ABI[op]
        pairs = [[int(p[0]), int(p[1])] for p in (tier.get("pairs") or ())]
        pair_rounds = [
            [[int(p[0]), int(p[1])] for p in rnd]
            for rnd in (item.get("pair_rounds") or tier.get("pair_rounds") or ())
        ]
        in_bytes = size * len(ranks) if op == "reduce_scatter" else size
        out_bytes = size * len(ranks) if op == "all_gather" else size
        shape = {"bytes": size, "group_size": len(ranks), "input_bytes": in_bytes, "output_bytes": out_bytes}
        if local:
            shape.update(tokens=1, width=size // FP32_ELEMENT_BYTES)
        warmup_count = int(item.get("warmup", validated.get("warmup", 0)))
        iter_count = max(1, int(item.get("iterations", validated.get("iterations", 1))))
        for mode in modes:
            for style in styles:
                splits = (
                    _fabric_a2av_splits(len(ranks), max(1, size // FP32_ELEMENT_BYTES), str(style))
                    if op == ALL_TO_ALL_V
                    else None
                )
                op_attrs: dict[str, Any] = {
                    "tier": str(tier["tier"]),
                    "route": route,
                    "hops": int(tier["hops"]),
                    "rails": int(tier["rails"]),
                    "protocol": str(tier["protocol"]),
                    "link": str(tier["link"]),
                    "timing_mode": str(mode),
                    "regime": str(item.get("regime") or "isolated"),
                    "op": op,
                    "input_bytes": in_bytes,
                    "output_bytes": out_bytes,
                }
                if style is not None:
                    op_attrs["split_style"] = str(style)
                if op == "send_recv":
                    if pairs:
                        op_attrs["pairs"] = pairs
                    if pair_rounds:
                        op_attrs["pair_rounds"] = pair_rounds
                key = normalize_canonical_key({
                    "sig_version": 2,
                    "kind": kind,
                    "sku": resolved_sku,
                    "soc_arch": resolved_arch,
                    "abi_backend": abi_backend,
                    "upstream_abi": upstream_abi,
                    "bench_builder": op,
                    "canonical_shapes": shape,
                    "strides": {},
                    "storage_offsets": {},
                    "dtypes": {"input": "fp32", "output": "fp32"},
                    "layouts": {"input": "ND", "output": "ND"},
                    "kv_allocator_block_size": None,
                    "kv_kernel_block_size": None,
                    "cp_kv_cache_interleave_size": None,
                    "page_geometry": None,
                    "per_expert_token_counts": None,
                    "per_rank_token_counts": None,
                    "capture_mode": "eager",
                    "aclgraph_padded_bucket": None,
                    "workspace_policy": "default",
                    "stream_dependencies": [],
                    "residency": residency,
                    "quant_meta": {},
                    "op_attrs": op_attrs,
                    "ordered_rank_placement": None if local else ranks,
                    "link_tiers": None if local else [link_tier],
                    "collective_algorithm": None if local else algo,
                    "split_sizes": splits,
                    "timed_nodes": None,
                    "edges": None,
                })
                digest = canonical_key_digest(key)
                case_id = canonical_case_id(key)
                dedup = (digest, key["capture_mode"], key["residency"])
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)
                seq += 1
                node: dict[str, Any] = {
                    "node_id": "n0",
                    "kind": kind,
                    "builder": op,
                    "op": op,
                    "upstream_abi": upstream_abi,
                    "abi_backend": abi_backend,
                    "dtype": "fp32",
                    "layout": "ND",
                    "shape": shape,
                    "group": str(tier["tier"]),
                    "route": route,
                    "group_ranks": ranks,
                    "group_size": len(ranks),
                    "nbytes": size,
                    "input_bytes": in_bytes,
                    "output_bytes": out_bytes,
                }
                if splits is not None:
                    node["send_splits"] = list(splits)
                    node["split_sizes"] = list(splits)
                    node["split_style"] = str(style)
                if op == "send_recv":
                    if pairs:
                        node["pairs"] = pairs
                        node["pair"] = list(pairs[0])
                    if pair_rounds:
                        node["pair_rounds"] = pair_rounds
                cases.append({
                    "acquisition_uid": f"acq-fab-{seq}",
                    "case_id": case_id,
                    "canonical_key_digest": digest,
                    "canonical_key": key,
                    "kind": kind,
                    "level": "L1",
                    "boundary": "device_kernel",
                    "split": "heldout" if size in _HELDOUT_FABRIC_BYTES else "train",
                    "phase": "fabric",
                    "stage": stage,
                    "capture_mode": key["capture_mode"],
                    "timing_mode": str(mode),
                    "warmup": warmup_count,
                    "iterations": iter_count,
                    "residency": key["residency"],
                    "clock_operator": "elapsed_span",
                    "work_flops": 0,
                    "work_bytes": size,
                    "link_payload_bytes": size,
                    "input_bytes": in_bytes,
                    "output_bytes": out_bytes,
                    "group": str(tier["tier"]),
                    "group_ranks": list(ranks),
                    "route": route,
                    "tier": str(tier["tier"]),
                    "protocol": str(tier["protocol"]),
                    "hops": int(tier["hops"]),
                    "rails": int(tier["rails"]),
                    "nodes": [node],
                    "edges": [],
                    "timed_boundary": {"include": ["n0"]},
                    "identities": {},
                })
                reverse_index[case_id] = []
    budget_s = float(validated["budget_s"])
    return seal_payload(
        {
            "schema": PLAN_V2_SCHEMA,
            "plan_id": str(validated.get("plan_id") or "fabric-probe"),
            "plan_kind": "fabric_tier",
            "sku": resolved_sku,
            "soc_arch": resolved_arch,
            "stage": stage,
            "cache_partition": str(cache_partition),
            "world_size": int(validated["world_size"]),
            "budget_s": budget_s,
            "duration_s": float(validated.get("duration_s") or budget_s),
            "allowed_phy_ids": (
                list(validated["allowed_phy_ids"]) if validated.get("allowed_phy_ids") else None
            ),
            "training_manifest_sha256": None,
            "cases": cases,
            "reverse_index": reverse_index,
        },
        "plan_sha256",
    )


def run_fabric_probe_campaign(
    plan: Mapping[str, Any],
    *,
    campaign_dir: str | Path,
    env_fingerprint: Mapping[str, Any] | None = None,
    sku: str = "declared",
    soc_arch: str | None = None,
    cache_partition: str = "shared",
    executor: Any = None,
    protocol: Any = None,
    runtime: Any = None,
    rank: int = 0,
    world_size: int | None = None,
    nnodes: int | None = None,
    master_addr: str = "127.0.0.1",
    realized_rank_placement: Sequence[int] | None = None,
    realized_link_tiers: Sequence[str] | None = None,
    realized_node_ids: Sequence[str] | None = None,
    force_remeasure: bool = False,
    retry_unsupported: bool = False,
    l2_bytes: int | None = None,
    nominal_clock_mhz: float | None = None,
    run_id: str | None = None,
    home: str | None = None,
) -> dict[str, Any]:
    """Execute a fabric probe plan through the shared ``campaign_runner`` / ``CampaignStore``."""
    from mindie_agent.profiler.bench import campaign_runner
    from mindie_agent.profiler.bench.env_fingerprint import probe_env_fingerprint

    with bench_progress("fabric-probe", out_dir=campaign_dir, rank=rank,
                        world_size=int(world_size if world_size is not None else plan["world_size"])):
        bench_stage("preflight", item=sku)
        bench_plan = fabric_plan_to_bench_plan_v2(
            plan, sku=sku, soc_arch=soc_arch, cache_partition=cache_partition
        )
        resolved_env = (
            dict(env_fingerprint)
            if env_fingerprint is not None
            else probe_env_fingerprint(
                sku=bench_plan["sku"],
                soc_arch=bench_plan["soc_arch"],
                cache_partition=cache_partition,
                home=home,
            )
        )
        resolved_nnodes = int(nnodes) if nnodes is not None else int(os.environ.get("NNODES") or 1)
        bench_stage("probe_mesh", item=sku)
        return campaign_runner.run_campaign(
            bench_plan,
            campaign_dir=campaign_dir,
            env_fingerprint=resolved_env,
            executor=executor,
            protocol=protocol,
            runtime=runtime,
            stage="s1_joint",
            rank=rank,
            world_size=int(world_size if world_size is not None else plan["world_size"]),
            nnodes=resolved_nnodes,
            master_addr=master_addr,
            realized_rank_placement=realized_rank_placement,
            realized_link_tiers=realized_link_tiers,
            realized_node_ids=realized_node_ids,
            force_remeasure=force_remeasure,
            retry_unsupported=retry_unsupported,
            l2_bytes=l2_bytes,
            nominal_clock_mhz=nominal_clock_mhz,
            run_id=run_id,
            home=home,
        )


def emit_fabric_probe_script(
    plan: dict[str, Any],
    *,
    output_path: str | Path | None = None,
    sku: str = "declared",
) -> dict[str, Any]:
    resolved_sku = str(sku if sku and sku != "declared" else (plan.get("sku") or plan.get("hardware") or "declared"))
    plan_with_sku = dict(plan)
    if resolved_sku and resolved_sku != "declared":
        plan_with_sku["sku"] = resolved_sku
        plan_with_sku.setdefault("hardware", resolved_sku)
    bench_plan = fabric_plan_to_bench_plan_v2(plan_with_sku, sku=resolved_sku)
    return render_fabric_probe_script(
        plan_with_sku,
        validator=validate_plan,
        output_path=output_path,
        bench_plan_v2=bench_plan,
    )


def build_fabric_probe_plan_from_args(args: argparse.Namespace) -> dict[str, Any]:
    topology = load_cli_json(args.topology) if args.topology else None
    from mindie_agent.profiler.bench.abi import resolve_allowed_phy_ids

    resolved = resolve_allowed_phy_ids(effective_allowed_phy_ids(args))
    phy_ids = list(resolved) if resolved else None
    return build_fabric_probe_plan(
        world_size=args.world_size,
        ranks_per_node=args.ranks_per_node,
        duration_s=args.duration_s,
        topology=topology,
        placement=args.placement,
        sku=args.sku,
        dies_per_package=args.dies_per_package,
        nodes=args.nodes,
        ops=args.ops,
        timing_modes=args.timing_mode,
        allowed_phy_ids=phy_ids,
        warmup=args.warmup,
        iterations=args.iterations,
        run_id=vars(args).get("run_id"),
        aicpu_isolation=vars(args).get("aicpu") is True,
        driver_version=vars(args).get("driver_version"),
    )


def build_fabric_probe_parser() -> AgentArgumentParser:
    parser = AgentArgumentParser(
        prog="mindie-profiler fabric-probe", allow_abbrev=False,
        description="Plan, emit, or fit bounded multi-tier HCCL fabric sweeps.",
    )
    for flag in ("--world-size", "--ranks-per-node", "--dies-per-package", "--nodes"):
        parser.add_argument(flag, type=int, default=None)
    parser.add_argument("--placement", default=None, choices=tuple(PLACEMENT_PRESETS))
    parser.add_argument("--ops", action="append", default=None, choices=SUPPORTED_OPS)
    parser.add_argument("--timing-mode", action="append", default=None, choices=DEVICE_TIMING_MODES)
    parser.add_argument("--duration-s", type=float, default=_DEFAULT_DURATION_S)
    parser.add_argument("--warmup", type=int, default=_DEFAULT_WARMUP)
    parser.add_argument("--iterations", type=int, default=_DEFAULT_ITERS)
    for flag in (
        "--topology", "--allowed-phy-ids", "--samples", "--plan", "--script", "--run-id",
        "--campaign-dir", "--emit-bench-plan", "--sku", "--master-addr",
    ):
        parser.add_argument(flag, default=None)
    parser.add_argument(
        "--world-sizes",
        default=None,
        help="comma-separated multi-rank world sizes to sweep (e.g. 2,4,8)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="directory for live HCCL probe artifacts, kernel_details.csv, and receipts",
    )
    parser.add_argument(
        "--driver-version",
        default=None,
        help="declared HDK driver version for hardware capability caps (e.g. 25.6.rc1)",
    )
    parser.add_argument("--nnodes", type=int, default=None)
    parser.add_argument("--node-rank", type=int, default=None)
    parser.add_argument("--master-port", type=int, default=None)
    parser.add_argument(
        "--aicpu",
        action="store_true",
        help="enable AICPU launch-overhead isolation and PipeUtilization profiling for P18 sweeps",
    )
    parser.add_argument(
        "--fit-p18",
        action="store_true",
        help="compute P18 collective startup alpha_us, aicpu_launch_us, and algbw_gbps curve fits",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="execute the admitted local HCCL sweep live via torchrun on selected physical dies",
    )
    parser.add_argument(
        "--require-idle-dies",
        action="store_true",
        help="verify npu-smi info reports no running processes on target dies before launch",
    )
    parser.add_argument(
        "--emit-release-receipt",
        action="store_true",
        help="write atomic npu_smi_release_receipt.json after exit confirming zero residual PIDs",
    )
    parser.add_argument("--allow-cpu-smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", "-o", default=None)
    add_lease_arguments(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_fabric_probe_parser().parse_args(argv)
    try:
        lease_overlay = resolve_lease_overlay(args)
    except LeaseReceiptError as exc:
        print(f"mindie-profiler fabric-probe: {exc}", file=sys.stderr)
        return LEASE_USAGE_EXIT_CODE
    if lease_overlay is not None:
        if args.allowed_phy_ids is None:
            args.allowed_phy_ids = lease_overlay["ascend_rt_visible_devices"]
        if args.nnodes is None and lease_overlay["has_gang"]:
            args.nnodes = lease_overlay["nnodes"]
        if args.node_rank is None and lease_overlay["has_gang"]:
            args.node_rank = lease_overlay["node_rank"]
        if args.master_addr is None and lease_overlay["master_addr"]:
            args.master_addr = lease_overlay["master_addr"]
        if args.master_port is None and lease_overlay["master_port"] is not None:
            args.master_port = lease_overlay["master_port"]
        if args.nodes is None and args.placement is None and lease_overlay["nnodes"] > 1:
            args.nodes = lease_overlay["nnodes"]
    for destination in (args.output, args.plan, args.script, args.emit_bench_plan, args.campaign_dir, args.output_dir):
        if destination:
            guard_packaged_resource_write(destination)
    with scoped_lease_env(lease_overlay):
        if args.dry_run:
            return _execute_fabric_probe_cli(args, lease_overlay=lease_overlay)
        output = args.output or args.plan or args.script or args.emit_bench_plan
        out_dir = args.campaign_dir or (Path(output).parent if output else None)
        rank = int(os.environ.get("RANK", "0"))
        world = int(os.environ.get("WORLD_SIZE", str(args.world_size or 1)))
        with bench_progress("fabric-probe", out_dir=out_dir, rank=rank, world_size=world) as progress:
            rc = _execute_fabric_probe_cli(args, lease_overlay=lease_overlay)
            if rc and progress.tracker is not None:
                progress.tracker.fail(f"Fabric probe returned exit code {rc}")
            return rc


def _fabric_world_sizes(raw: str) -> tuple[int, ...]:
    try:
        values = tuple(dict.fromkeys(int(token.strip()) for token in raw.split(",")))
    except ValueError as exc:
        raise ProfilerUsageError("--world-sizes requires comma-separated integers") from exc
    if any(not 2 <= value <= _MAX_WORLD for value in values):
        raise ProfilerUsageError(f"--world-sizes must be between 2 and {_MAX_WORLD}")
    return values


def _execute_fabric_sweep(args: argparse.Namespace, lease_overlay: Mapping[str, Any] | None) -> int:
    if args.world_sizes is not None and args.world_size is not None:
        raise ProfilerUsageError("use either --world-size or --world-sizes")
    if any((args.samples, args.campaign_dir, args.emit_bench_plan, args.script)):
        raise ProfilerUsageError("a world-size sweep cannot reuse a standalone script, samples or campaign destination")
    if args.execute and (args.nnodes not in (None, 1) or args.nodes not in (None, 1)
                         or args.node_rank not in (None, 0) or args.master_addr not in (None, "127.0.0.1")):
        raise ProfilerUsageError("the live torchrun sweep is single-node and loopback-only")
    if args.master_port is not None and not 1 <= args.master_port <= 65535:
        raise ProfilerUsageError("fabric probe master port must be in 1..65535")
    sizes = _fabric_world_sizes(args.world_sizes) if args.world_sizes is not None else (args.world_size,)
    out_root = Path(args.output_dir) if args.output_dir is not None else None
    if args.execute and not args.dry_run and out_root is None:
        raise ProfilerUsageError("--execute requires --output-dir")
    plans = []
    for world in sizes:
        altered = argparse.Namespace(**vars(args))
        altered.world_size = world
        if args.execute:
            altered.nodes = 1
            if world is None:
                altered.world_size = _DEFAULT_WORLD
            if altered.ranks_per_node is None:
                altered.ranks_per_node = altered.world_size
            if altered.ranks_per_node != altered.world_size:
                raise ProfilerUsageError("live --ranks-per-node must match the world size")
            if altered.ops is None:
                altered.ops = ["all_reduce", "reduce_scatter", "all_gather", "all_to_all"]
        plan = build_fabric_probe_plan_from_args(altered)
        if args.execute or args.require_idle_dies or args.emit_release_receipt:
            plan["require_idle_dies"] = args.execute or args.require_idle_dies
            plan["emit_release_receipt"] = args.execute or args.emit_release_receipt
        if args.fit_p18:
            plan["fit_p18"] = True
        if lease_overlay is not None:
            plan["lease"] = lease_receipt_metadata(lease_overlay)
        plans.append(plan)
    if args.plan:
        atomic_write_text(args.plan, json.dumps(plans[0] if len(plans) == 1 else {"plans": plans},
                                               indent=2, sort_keys=True) + "\n")
    results = []
    if args.execute and not args.dry_run and out_root is not None:
        for plan in plans:
            directory = out_root / f"world{plan['world_size']}" if len(plans) > 1 else out_root
            result = run_live_hccl_probe(
                plan, output_dir=directory, sku=args.sku, driver_version=args.driver_version,
                master_port=args.master_port, devices=args.devices,
                require_idle_dies=plan["require_idle_dies"], emit_release_receipt=plan["emit_release_receipt"],
            )
            if result.get("physical_verification") is True:
                plan["physical_verification"] = True
                plan["topology_label"] = result["topology_label"]
                plan["topology_source"] = result["topology_source"]
                if "observed_links" in result:
                    plan["observed_links"] = result["observed_links"]
                for tier in plan.get("tiers", ()):
                    tier["physical_verification"] = True
                    tier["topology_label"] = result["topology_label"]
            results.append(result)
    status = ("ok" if all(result["status"] == "ok" for result in results) else "failed") if results else (
        "dry_run" if args.dry_run else "admitted" if all(plan["admitted"] for plan in plans) else "unmeasured"
    )
    payload = {"status": status, "world_sizes": [plan["world_size"] for plan in plans],
               "plans": plans, "results": results}
    if args.output:
        atomic_write_text(args.output, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    else:
        emit_raw_json(payload, indent=2)
    return _EXIT_ERR if status == "failed" else 0


def _execute_fabric_probe_cli(
    args: argparse.Namespace,
    *,
    lease_overlay: Mapping[str, Any] | None = None,
) -> int:
    options = vars(args)
    if options.get("execute") or options.get("world_sizes") is not None:
        return _execute_fabric_sweep(args, lease_overlay)
    if options.get("require_idle_dies") or options.get("emit_release_receipt"):
        raise ProfilerUsageError("live die checks require --execute")
    destinations = {}
    for flag, value in (
        ("--output", args.output), ("--plan", args.plan),
        ("--script", args.script), ("--emit-bench-plan", args.emit_bench_plan),
    ):
        if value:
            path = Path(value).resolve()
            if path in destinations:
                raise ProfilerUsageError(f"fabric probe destinations must be distinct: {destinations[path]} and {flag}")
            destinations[path] = flag
    bench_stage("preflight", item=args.sku or "fabric")
    plan = build_fabric_probe_plan_from_args(args)
    if args.master_port is not None and not 1 <= args.master_port <= 65535:
        raise ProfilerUsageError("fabric probe master port must be in 1..65535")
    nnodes = plan["nodes"] if args.nnodes is None else args.nnodes
    node_rank = 0 if args.node_rank is None else args.node_rank
    if nnodes != plan["nodes"] or not 0 <= node_rank < nnodes:
        raise ProfilerUsageError("fabric probe launcher disagrees with node placement")
    bench_stage("probe_mesh", item=args.samples or args.campaign_dir or "fabric")
    if lease_overlay is not None:
        plan["lease"] = lease_receipt_metadata(lease_overlay)
    if args.campaign_dir:
        campaign_dir = Path(args.campaign_dir)
        if campaign_dir.exists() and not campaign_dir.is_dir():
            raise ProfilerUsageError(f"bench_campaign_not_directory: {campaign_dir}")
    bench_plan = None
    if plan["admitted"] and (args.emit_bench_plan or args.campaign_dir or args.script):
        bench_plan = fabric_plan_to_bench_plan_v2(plan, sku=args.sku or "declared")
        plan["case_count"] = len(bench_plan["cases"])
    if args.plan:
        atomic_write_text(args.plan, json.dumps(plan, indent=2, sort_keys=True, allow_nan=False) + "\n")
    if args.emit_bench_plan:
        if bench_plan is None:
            raise ProfilerUsageError("fabric probe plan was not admitted")
        atomic_write_text(args.emit_bench_plan, json.dumps(bench_plan, indent=2, sort_keys=True, allow_nan=False) + "\n")
    if args.campaign_dir and not args.script and not args.samples:
        from mindie_agent.profiler.bench import campaign_runner

        if bench_plan is None:
            raise ProfilerUsageError("fabric probe plan was not admitted")
        cli_argv = [
            "--campaign-dir", str(args.campaign_dir),
            "--stage", bench_plan["stage"],
            "--world-size", str(int(plan["world_size"])),
            "--nnodes", str(nnodes),
            "--node-rank", str(node_rank),
        ]
        if args.master_addr:
            cli_argv.extend(["--master-addr", str(args.master_addr)])
        if args.master_port is not None:
            cli_argv.extend(["--master-port", str(int(args.master_port))])
        if args.allowed_phy_ids:
            cli_argv.extend(["--allowed-phy-ids", str(args.allowed_phy_ids)])
        elif plan.get("allowed_phy_ids"):
            cli_argv.extend([
                "--allowed-phy-ids",
                ",".join(str(int(v)) for v in plan["allowed_phy_ids"]),
            ])
        if args.lease_file is not None:
            cli_argv.extend(["--lease-file", str(args.lease_file)])
        if args.lease_json is not None:
            cli_argv.extend(["--lease-json", str(args.lease_json)])
        if args.fence_token is not None:
            cli_argv.extend(["--fence-token", str(int(args.fence_token))])
        if args.allow_cpu_smoke:
            cli_argv.append("--allow-cpu-smoke")
        if args.dry_run:
            cli_argv.append("--dry-run")
        if args.output:
            cli_argv.extend(["--out", str(args.output)])
        return campaign_runner.run_campaign_plan_cli(bench_plan, cli_argv)
    payload: dict[str, Any] = plan
    if args.script:
        payload = emit_fabric_probe_script(
            plan, output_path=args.script, sku=args.sku or "declared"
        )
        if lease_overlay is not None:
            payload = {**payload, "lease": lease_receipt_metadata(lease_overlay)}
    if args.samples:
        sample_path = Path(args.samples)
        if options.get("fit_p18"):
            document = load_cli_json(sample_path) if sample_path.suffix == ".json" else None
            if isinstance(document, Mapping) and "curves" in document:
                records = bounded_sequence(document["curves"], "P18 curves", 100_000)
            else:
                records = parse_fabric_probe_samples(sample_path)
            kernel_root = Path(args.output_dir) if args.output_dir else sample_path.parent
            csv_candidates = (
                kernel_root / "ASCEND_PROFILER_OUTPUT" / "kernel_details.csv",
                kernel_root / "kernel_details.csv",
            )
            csv_path = next((candidate for candidate in csv_candidates if candidate.is_file()), None)
            payload = fit_p18_hccl_curves(records, kernel_csv=csv_path)
        else:
            records = parse_fabric_probe_samples(sample_path)
            bench_stage("fit_topology", item=args.samples, items_total=len(records))
            payload = fit_calibrated_fabric_profile(plan, records)
        bench_advance(args.samples, count=len(records))
        if lease_overlay is not None:
            payload = {**payload, "lease": lease_receipt_metadata(lease_overlay)}
        if args.output is None:
            emit_raw_json(dict(sorted(payload.items())), indent=2)
            successful = ("ok", "partial") if options.get("fit_p18") else ("calibrated",)
            return 0 if payload["status"] in successful else _EXIT_ERR
    elif (args.allow_cpu_smoke and not args.dry_run and not args.script
          and lease_overlay is None and plan["world_size"] == 1 and plan["admitted"]):
        from .campaign_runner import host_memory_copy_smoke

        smoke = host_memory_copy_smoke(plan["admitted"][0]["bytes"])
        payload = {**plan, **smoke, "rank": 0}
    if args.output:
        text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
        atomic_write_text(args.output, text)
    else:
        emit_raw_json(dict(sorted(payload.items())), indent=2)
    if args.samples and options.get("fit_p18"):
        return 0 if payload["status"] in ("ok", "partial") else _EXIT_ERR
    ok = (
        payload.get("status") in {"admitted", "calibrated", "partial", "unmeasured", "ok", "cpu_smoke"}
        or payload.get("syntax_ok") is True
    )
    return 0 if ok else _EXIT_ERR


__all__ = [
    "ALL_TO_ALL_V", "ALL_TO_ALL_V_ELEMENT_BYTES", "BLOCKER_TARGET_MS",
    "DEFAULT_OPS", "DEFAULT_SIZES", "FP32_ELEMENT_BYTES", "PLACEMENT_PRESETS", "PLAN_SCHEMA",
    "PROFILE_SCHEMA", "ROUTE_CLASSES", "SKEW_FRACTION", "SMALL_COLLECTIVE_BYTES",
    "build_fabric_probe_parser", "build_fabric_probe_plan", "build_fabric_probe_plan_from_args",
    "emit_fabric_probe_script", "fabric_plan_to_bench_plan_v2",
    "fit_calibrated_fabric_profile", "fit_p18_hccl_curves", "run_live_hccl_probe", "main", "parse_fabric_probe_samples",
    "run_fabric_probe_campaign", "supervise_probe_processes", "validate_plan",
]

if __name__ == "__main__":
    raise SystemExit(main())
