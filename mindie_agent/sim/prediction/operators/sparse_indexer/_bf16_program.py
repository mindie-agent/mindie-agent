# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Executable resource stages for BF16 LightningIndexerV2.

[Role] Turn the per-owner access ledger into weighted reduction and TopK stages
  partitioned across active AIC/AIV owners with private L1/UB buffers, shared L2
  residency, and disjoint GM exchange grants.
[Invariants] Stages conserve per-owner and aggregate work exactly once across
  all active owners and keep private and shared allocations live across their
  consumers. Exchange reads release each owner's disjoint slot for reuse.
[Timeouts & Locks] Work scales with active tiles and owners; no I/O or locks.
[Side-Effect Policy] Returns immutable virtual resource programs and plans.
"""
from dataclasses import replace
import math
from typing import Literal

from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef

from ._bf16_access import (
    QUERY_TILE_ROWS, SCORE_ELEMENT_BYTES, SOURCES as _ACCESS_SOURCES,
    _key_access_plan, _panel_selection_ops, _tile_sentinel, _weighted_vector_ops,
)
from ...program.primitive_lowering import plan_sort32_mrgsort4
from ...mechanism import OperatorPlan, Work
from mindie_agent.sim.prediction.operators.vector.mixed_core import read_role
from ...ownership import unit_group
from ...program import KernelProgram, ParallelProgram, Stage
from ..matrix.refill_steady import compact_periodic_pipeline

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
SOURCES: tuple[SourceRef, ...] = _ACCESS_SOURCES

_FLOPS_PER_FMA = 2
_EXCHANGE_HBM_ROUND_TRIP = 2
_DEFAULT_AIV_PER_AIC = 2
_MS_PER_SECOND = 1000.0
_NS_TO_MS = 1e-6
COMPACT_PANEL_THRESHOLD = 8
_PANEL_STAGE_COUNT = 3


def _primitive_p50(context, primitive_id: str, metric: str) -> float | None:
    table = getattr(context, "primitive_table", None)
    if table is None or primitive_id not in getattr(table, "primitives", ()):
        return None
    band = table.cell(primitive_id).metrics.get(metric)
    if band is None or band.p50 is None or float(band.p50) <= 0.0:
        return None
    return float(band.p50)


def _with_p10_sort_cap(context, aiv_units: int, *, ops_per_pass: float = 1.0):
    p10_per_aiv = _primitive_p50(context, "P10_sort_topk", "sort_elems_per_s_per_aiv")
    vec_name = getattr(context, "resource_names", {}).get("vector")
    if p10_per_aiv is None or p10_per_aiv <= 0.0 or not vec_name or ops_per_pass <= 0.0:
        return context
    cap_ops_per_ms = (
        p10_per_aiv * float(max(1, aiv_units)) * float(ops_per_pass)
    ) / _MS_PER_SECOND
    base_rate = float(getattr(context, "rates", {}).get(vec_name, 0.0))
    if base_rate <= 0.0 or cap_ops_per_ms >= base_rate:
        return context
    caps = dict(getattr(context, "service_caps", {}) or {})
    prev = caps.get(vec_name)
    caps[vec_name] = min(prev, cap_ops_per_ms) if prev is not None else cap_ops_per_ms
    return replace(context, service_caps=caps)


def _aic_aiv_handoff_ms(context) -> float:
    fixpipe_ns = _primitive_p50(context, "P03_fixpipe", "setup_ns") or 0.0
    sync_ns = _primitive_p50(context, "P13_crosscore_sync", "mode2_paired_ns") or 0.0
    return (fixpipe_ns + sync_ns) * _NS_TO_MS


def _split_loads(geometry):
    return "mte2_aic" in geometry.resource_units


def _shared_l2_allocations(context, access):
    """Single die-shared L2 residency allocation acquired once around owners."""
    names = getattr(context, "pool_names", {})
    capacities = getattr(context, "pool_capacities", {})
    if access.get("l2_allocation_bytes") and "l2" in names:
        size = int(access["l2_allocation_bytes"])
        if "l2" in capacities:
            size = min(size, int(capacities["l2"]))
        if size > 0:
            return (context.allocate("index_k_l2", "l2", size, (0,)),)
    return ()


def _owner_private_allocations(context, owner_plan, *, multi_owner):
    """Private Q/K L1, per-AIV UB, and disjoint GM exchange slot for one owner."""
    allocations = []
    owner = int(owner_plan["owner"])
    capacity = max(1, int(getattr(context, "core_count", 1) or 1))
    if owner >= capacity:
        raise ModelingError("bf16_lightning_indexer_cache_owner_out_of_range")
    names = getattr(context, "pool_names", {})
    units = getattr(context, "pool_units", {})
    sfx = f"_o{owner}" if multi_owner else ""
    if "l1" in names:
        l1_units = unit_group(owner, capacity, units.get("l1", capacity))
        if owner_plan["q_allocation_bytes"]:
            allocations.append(context.allocate(
                f"index_q_l1{sfx}", "l1", int(owner_plan["q_allocation_bytes"]), l1_units))
        if owner_plan["k_allocation_bytes"]:
            allocations.append(context.allocate(
                f"index_k_l1{sfx}", "l1", int(owner_plan["k_allocation_bytes"]), l1_units))
    if owner_plan["exchange_gm_bytes"] and not owner_plan["exchange_grant_reused"]:
        gm_pool = ("gm" if "gm" in names else
                   next((name for name in names
                         if "workspace" in str(name)), None))
        if gm_pool is not None:
            allocations.append(context.allocate(
                f"index_exchange_gm{sfx}", gm_pool,
                int(owner_plan["exchange_gm_bytes"]), (0,)))
    if owner_plan["workspace_bytes"] and "ub" in names:
        aivs = int(owner_plan["aiv_units"])
        ub_units_total = units.get("ub", capacity * aivs)
        for sub in range(aivs):
            unit = unit_group(owner * aivs + sub, capacity * aivs, ub_units_total)
            if owner_plan["score_bytes"]:
                allocations.append(context.allocate(
                    f"index_score_ub{sfx}_{sub}", "ub",
                    int(owner_plan["score_bytes"]), unit))
            if owner_plan["list_bytes"]:
                allocations.append(context.allocate(
                    f"index_lists_ub{sfx}_{sub}", "ub",
                    int(owner_plan["list_bytes"]), unit))
            if owner_plan["exchange_receive_additional_bytes"]:
                allocations.append(context.allocate(
                    f"index_receive_ub{sfx}_{sub}", "ub",
                    int(owner_plan["exchange_receive_additional_bytes"]), unit))
    return tuple(allocations)


def _resident_allocations(context, access):
    """All shared L2 and per-owner private Q/K L1, UB and GM allocations."""
    owner_plans = access.get("owner_plans")
    if owner_plans is None:
        return (
            *_owner_private_allocations(context, access, multi_owner=False),
            *_shared_l2_allocations(context, access),
        )
    multi_owner = len(owner_plans) > 1
    allocations = list(_shared_l2_allocations(context, access))
    for owner_plan in owner_plans:
        allocations.extend(_owner_private_allocations(
            context, owner_plan, multi_owner=multi_owner))
    return tuple(allocations)


def _placement(context, owner, roles, *, core_count, aiv_per_aic=1, aiv=False):
    method = getattr(context, "owned", None)
    if method is None:
        return {}
    if not aiv:
        return method(owner, core_count, roles)
    owners = core_count * aiv_per_aic
    merged = {}
    for sub in range(aiv_per_aic):
        part = method(owner * aiv_per_aic + sub, owners, roles)
        for name, units in part.items():
            merged.setdefault(name, [])
            merged[name].extend(units)
    return {name: tuple(units) for name, units in merged.items()}


def _metadata_bytes_by_tile(tiles, metadata_bytes):
    if not tiles or not metadata_bytes:
        return {}
    first_by_request = {}
    for tile in tiles:
        first_by_request.setdefault(tile["request"], tile["tile_id"])
    first_ids = tuple(first_by_request.values())
    base, rem = divmod(int(metadata_bytes), len(first_ids))
    return {
        tile_id: base + (1 if idx < rem else 0)
        for idx, tile_id in enumerate(first_ids)
    }


def _build(op, geometry):
    metadata = dict(op.metadata)
    ledger = metadata.get("lightning_indexer_work")
    matrix_keys = dict(op.matrix_flops).keys()
    if (ledger is None or op.dtype != "bf16"
            or (matrix_keys and matrix_keys != {"bf16"})
            or (not matrix_keys and op.flops > 0)
            or op.layout != "TND/PA_BBND" or "native_tensor_view" not in metadata):
        raise ModelingError("bf16_lightning_indexer_native_contract_required")
    spans = tuple(tuple(span) for span in ledger["sequence_partition"])
    compression = int(ledger["compression"])
    topk = int(ledger["topk"])
    heads, width, kv_heads = int(ledger["heads"]), int(ledger["head_dim"]), int(ledger["kv_heads"])
    owner = int(ledger.get("cache_owner", 0))
    core_count = max(1, int(geometry.compute_units or 1))
    if owner >= core_count:
        raise ModelingError("bf16_lightning_indexer_cache_owner_out_of_range")
    vector_units = int(geometry.resource_units.get("vector", _DEFAULT_AIV_PER_AIC * core_count))
    aiv_per_aic = max(1, vector_units // core_count)
    key_row_bytes = int(kv_heads * width * dtype_bytes("bf16"))
    q_row_bytes = int(heads * width * dtype_bytes("bf16"))
    l1_capacity = int(geometry.buffers.get("l1", 0) or 0)
    declared_l2 = ledger.get("l2_capacity_bytes")
    l2_capacity = (min(int(declared_l2), int(geometry.buffers["l2"]))
                   if declared_l2 is not None and "l2" in geometry.buffers
                   else None)
    gm_capacity = (int(geometry.buffers["gm"])
                   if "gm" in geometry.buffers else None)
    seq_spans = ledger.get("sequence_layout_spans", ())
    span_keys = (
        tuple(kv_offset for _, _, _, kv_offset, _ in seq_spans)
        if len(seq_spans) == len(spans) else None
    )
    access = _key_access_plan(
        spans, compression=compression, key_row_bytes=key_row_bytes,
        q_row_bytes=q_row_bytes, q_tile_rows=QUERY_TILE_ROWS,
        topk=topk, kv_heads=kv_heads, aiv_units=aiv_per_aic,
        ub_capacity=int(geometry.buffers.get("ub", 0) or 0),
        l1_capacity=l1_capacity, l2_capacity=l2_capacity, owner=owner,
        identity_prefix=f"{op.op_id}|layer={op.layer}|stage={op.stage}|phase={op.phase}",
        gm_capacity=gm_capacity, exchange_grant=ledger.get("exchange_grant"),
        span_keys=span_keys, core_count=core_count,
    )
    tiles = access["tiles"]
    exchange_bytes = sum(tile["exchange_bytes"] for tile in tiles)
    merge_ops = sum(tile["merge_ops"] for tile in tiles)
    lists = sum(tile["lists"] * (tile["q_end"] - tile["q_start"])
                for tile in tiles) * kv_heads
    comparisons = 0.0
    sentinel = 0.0
    for tile in tiles:
        for panel in tile["panels"]:
            comparisons += _panel_selection_ops(
                tile, panel, compression, topk, kv_heads)
        comparisons += tile["panel_merge_ops"]
        sentinel += _tile_sentinel(tile, compression, topk, kv_heads)
    weight_cast_enabled = ledger["weight_dtype"] != "fp32"
    weight_cast_ops = (
        sum((tile["q_end"] - tile["q_start"]) * heads for tile in tiles if tile["panels"])
        if weight_cast_enabled else 0
    )
    weighted = float(ledger["weighted_head_reduce_ops"]) + weight_cast_ops
    vector = weighted + comparisons + sentinel + merge_ops
    query = int(access["q_bytes"])
    mte1_query = sum(int(tile["q_bytes"]) for tile in tiles if tile["panels"])
    metadata_bytes = int(ledger["metadata_read_bytes"]) if tiles else 0
    weight_element_bytes = int(dtype_bytes(ledger["weight_dtype"]))
    weight = sum((tile["q_end"] - tile["q_start"]) * heads * weight_element_bytes for tile in tiles)
    output = sum(int(tile["output_bytes"]) for tile in tiles)
    fixpipe = int(access["pairs"]) * heads * SCORE_ELEMENT_BYTES
    read = read_role(geometry.resource_units)
    split = read == "mte2_aic"
    if split:
        loads = {"mte2_aic": int(access["key_gm_bytes"]) + query + metadata_bytes,
                 "mte2_aiv": weight + exchange_bytes, "mte2": 0}
    else:
        loads = {"mte2": int(access["key_gm_bytes"]) + query + metadata_bytes
                 + weight + exchange_bytes}
    has_l2_resource = bool("l2" in geometry.rates or "l2" in geometry.resource_units)
    exchange_l2_resident = bool(access.get("exchange_l2_resident", False))
    exchange_hbm = int(access.get("exchange_hbm_bytes", _EXCHANGE_HBM_ROUND_TRIP * exchange_bytes))
    resources = {
        "hbm": int(access["key_hbm_bytes"]) + query + weight + metadata_bytes
        + output + exchange_hbm,
        "mte3": output + exchange_bytes, "vector": vector,
        "mte1": int(access["key_logical_bytes"]) + mte1_query,
        "fixpipe": fixpipe, **loads,
    }
    if exchange_l2_resident and exchange_bytes > 0 and has_l2_resource:
        resources["l2"] = _EXCHANGE_HBM_ROUND_TRIP * exchange_bytes
    metadata_by_tile = _metadata_bytes_by_tile(tiles, metadata_bytes)
    owner_plans = access["owner_plans"]
    multi_owner = len(owner_plans) > 1
    owner_stage_defs = []
    addresses = {}
    any_allocations = bool(access["l2_allocation_bytes"])
    for owner_plan in owner_plans:
        sdefs, owner_addrs, has_alloc = _owner_stage_definitions(
            owner_plan, ledger, metadata_by_tile, heads, q_row_bytes,
            key_row_bytes, compression, read, split, weight_cast_enabled,
            kv_heads, width, topk, weight_element_bytes,
            include_l2=(not multi_owner and bool(access["l2_allocation_bytes"])),
            exchange_l2_resident=exchange_l2_resident,
            has_l2_resource=has_l2_resource,
        )
        owner_stage_defs.append(sdefs)
        addresses.update(owner_addrs)
        any_allocations = any_allocations or has_alloc
    owner_stage_defs = tuple(owner_stage_defs)

    def program(context):
        return _lower_index_program(
            context, access, aiv_per_aic, read, split, owner_stage_defs, addresses)

    matrix_work = {k: v for k, v in dict(op.matrix_flops).items() if v}
    work = Work(matrix_work, resources)
    return OperatorPlan(work, program, _index_plan_metadata(
        access, geometry, ledger, owner, read, split, aiv_per_aic, l1_capacity,
        declared_l2, l2_capacity, query, any_allocations, lists, kv_heads,
        merge_ops, exchange_bytes))


def _owner_stage_definitions(
    owner_plan, ledger, metadata_by_tile, heads, q_row_bytes, key_row_bytes,
    compression, read, split, weight_cast_enabled, kv_heads, width, topk,
    weight_element_bytes, *, include_l2, exchange_l2_resident=False, has_l2_resource=False,
):
    stage_defs = []
    addresses = {}
    sequence_spans = ledger.get("sequence_layout_spans", ())
    has_alloc = bool(
        owner_plan["l1_allocation_bytes"]
        or owner_plan["workspace_bytes"]
        or (owner_plan["exchange_gm_bytes"] and not owner_plan["exchange_grant_reused"])
        or include_l2
    )
    reserve = "index_reserve" if has_alloc else None
    if reserve:
        stage_defs.append((reserve, {}, (), "acquire"))
    previous = reserve
    previous_exchange_read = None
    for tile in owner_plan["tiles"]:
        tid = int(tile["tile_id"])
        q_after = (previous,) if previous else ()
        q_rows = tile["q_end"] - tile["q_start"]
        weight_tile_bytes = q_rows * heads * weight_element_bytes
        metadata_tile = metadata_by_tile.get(tid, 0)
        q_stage = f"query_load_{tid}"
        kv_offset = 0
        if sequence_spans:
            _, _, q_offset, kv_offset, _ = sequence_spans[tile["request"]]
            addresses[q_stage] = (q_offset + tile["q_start"]) * q_row_bytes
        q_work = {
            "hbm": tile["q_bytes"] + weight_tile_bytes + metadata_tile,
            read: tile["q_bytes"] + metadata_tile,
        }
        if split:
            q_work["mte2_aiv"] = weight_tile_bytes
        else:
            q_work["mte2"] = q_work.pop(read) + weight_tile_bytes
        stage_defs.append((q_stage, q_work, q_after, None))
        previous = q_stage
        tile_cast_ops = q_rows * heads if (weight_cast_enabled and tile["panels"]) else 0
        for panel_index, panel in enumerate(tile["panels"]):
            load_name = f"key_load_{tid}_{panel_index}"
            if sequence_spans:
                addresses[load_name] = (kv_offset // compression + panel["key_start"]) * key_row_bytes
            stage_defs.append((load_name, {
                "hbm": panel["hbm_bytes"], read: panel["gm_bytes"],
            }, (previous,), None))
            qk_name = f"qk_weighted_reduce_{tid}_{panel_index}"
            cast_ops = tile_cast_ops if panel_index == 0 else 0
            qk_work = {
                "vector": _weighted_vector_ops(panel["pairs"], heads, kv_heads) + cast_ops,
                "mte1": panel["logical_bytes"]
                + (tile["q_bytes"] if panel_index == 0 else 0),
                "fixpipe": panel["pairs"] * heads * SCORE_ELEMENT_BYTES,
                "matrix_bf16": _FLOPS_PER_FMA * panel["pairs"] * heads * width,
            }
            stage_defs.append((qk_name, qk_work, (load_name, q_stage), None))
            update_name = f"topk_update_{tid}_{panel_index}"
            sel_ops = _panel_selection_ops(tile, panel, compression, topk, kv_heads)
            if topk > 1 and tile["visible_rows"] > topk and sel_ops > 0:
                sort_plan = plan_sort32_mrgsort4(max(1, int(panel["rows"])))
                cmp_per_pass = math.log2(topk) / float(1 + sort_plan.merge_passes)
                update_action = ("sort", cmp_per_pass)
            else:
                update_action = None
            stage_defs.append((update_name, {
                "vector": sel_ops,
            }, (qk_name,), update_action))
            previous = update_name
        exchange_tile = tile["exchange_bytes"]
        output_tile = tile["output_bytes"]
        if exchange_tile:
            write_name = f"exchange_write_{tid}"
            write_after = (previous,) if previous else ()
            if previous_exchange_read is not None:
                write_after = (*write_after, previous_exchange_read)
            write_work = {"mte3": exchange_tile}
            if exchange_l2_resident:
                if has_l2_resource:
                    write_work["l2"] = exchange_tile
            else:
                write_work["hbm"] = exchange_tile
            stage_defs.append((write_name, write_work, write_after, None))
            read_name = f"exchange_read_{tid}"
            read_work = {}
            if exchange_l2_resident:
                if has_l2_resource:
                    read_work["l2"] = exchange_tile
            else:
                read_work["hbm"] = exchange_tile
            if split:
                read_work["mte2_aiv"] = exchange_tile
            else:
                read_work["mte2"] = exchange_tile
            stage_defs.append((read_name, read_work, (write_name,), None))
            previous = read_name
            previous_exchange_read = read_name
        merge_name = f"topk_merge_{tid}"
        merge_action = ("sort", 1.0) if tile["merge_ops"] > 0 else None
        stage_defs.append((merge_name, {
            "vector": _tile_sentinel(tile, compression, topk, kv_heads)
            + tile["merge_ops"] + tile["panel_merge_ops"],
        }, (previous,), merge_action))
        previous = merge_name
        output_name = f"output_store_{tid}"
        stage_defs.append((output_name, {
            "hbm": output_tile, "mte3": output_tile,
        }, (previous,), None))
        previous = output_name
    release = "index_release" if has_alloc else None
    if release:
        stage_defs.append((release, {}, (previous,), "free"))
    return tuple(stage_defs), addresses, has_alloc


def _panel_signature(triple):
    """Canonical hashable key for a 3-stage (key_load, qk_weighted_reduce, topk_update) panel."""
    return tuple(
        (tuple(sorted(amounts.items())), action)
        for _, amounts, _, action in triple
    )


def _is_panel_triple(stage_defs, idx: int) -> bool:
    return (
        idx + 2 < len(stage_defs)
        and stage_defs[idx][0].startswith("key_load")
        and stage_defs[idx + 1][0].startswith("qk_weighted_reduce")
        and stage_defs[idx + 2][0].startswith("topk_update")
    )


def _lower_owner_branch(
    context, owner_plan, aiv_per_aic, read, split, stage_defs, addresses, *,
    allocations, multi_owner: bool = False,
):
    owner = int(owner_plan["owner"])
    core = max(1, int(getattr(context, "core_count", 1) or 1))
    aic_roles = ["cube", "mte1", "fixpipe"]
    if read != "mte2_aiv":
        aic_roles.append(read)
    aiv_roles = ["vector", "mte3"]
    if split:
        aiv_roles.append("mte2_aiv")
    aic_place = _placement(context, owner, tuple(aic_roles), core_count=core)
    aiv_place = _placement(context, owner, tuple(aiv_roles),
                           core_count=core, aiv_per_aic=aiv_per_aic, aiv=True)
    generic_mte2_place = ({}
                          if split else
                          _placement(context, owner, ("mte2",), core_count=core))
    total_aiv = max(1, int(getattr(context, "resource_units", {}).get("vector", core * aiv_per_aic)))
    sort_ctx_cache: dict[float, object] = {}
    handoff_ms = _aic_aiv_handoff_ms(context)

    def make_stage(name: str, amounts, after: tuple[str, ...], action, *, attach_addr: bool = True) -> Stage:
        values = dict(amounts)
        matrix = {"bf16": values.pop("matrix_bf16", 0)}
        work = Work({key: value for key, value in matrix.items() if value},
                    {key: value for key, value in values.items() if value})
        kwargs = {}
        stage_ctx = context
        if attach_addr and name in addresses:
            kwargs["metadata"] = {"gm_base_byte": addresses[name]}
        if action == "acquire":
            kwargs["acquire"] = allocations
        elif action == "free":
            kwargs["free"] = allocations
        if name.startswith("key_load"):
            kwargs["placement"] = aic_place
        elif name.startswith("query_load"):
            kwargs["placement"] = ({**aic_place, **aiv_place}
                                   if split else aic_place)
        elif name.startswith("qk_weighted_reduce"):
            kwargs["placement"] = {**aic_place, **aiv_place}
            if matrix["bf16"] > 0 and handoff_ms > 0.0:
                kwargs["latency"] = handoff_ms
        elif name.startswith("exchange_write"):
            kwargs["placement"] = aiv_place
        elif name.startswith("exchange_read"):
            kwargs["placement"] = (aiv_place if split else generic_mte2_place)
        elif name.startswith("topk_update"):
            kwargs["placement"] = {**aiv_place, **generic_mte2_place}
            if isinstance(action, tuple) and action[0] == "sort" and values.get("vector", 0) > 0:
                ratio = float(action[1])
                stage_ctx = sort_ctx_cache.setdefault(
                    ratio, _with_p10_sort_cap(context, total_aiv, ops_per_pass=ratio)
                )
        elif name.startswith("topk_merge"):
            kwargs["placement"] = aiv_place
            if isinstance(action, tuple) and action[0] == "sort" and values.get("vector", 0) > 0:
                ratio = float(action[1])
                stage_ctx = sort_ctx_cache.setdefault(
                    ratio, _with_p10_sort_cap(context, total_aiv, ops_per_pass=ratio)
                )
        elif name.startswith("output_store"):
            kwargs["placement"] = aiv_place
        bound = stage_ctx.bind(work)
        vec_name = context.resource_names.get("vector")
        placed_aivs = len((kwargs.get("placement") or {}).get(vec_name, ())) if vec_name else 0
        cap_share = (
            {vec_name: float(placed_aivs) / float(total_aiv)}
            if (vec_name and placed_aivs > 0)
            else None
        )
        stage_caps = stage_ctx.stage_caps_for(bound, share=cap_share)
        if stage_caps:
            kwargs["caps"] = stage_caps
        return Stage(name, bound, after=after, **kwargs)

    stages: list[Stage] = []
    name_remap: dict[str, str] = {}
    idx = 0
    total_defs = len(stage_defs)
    while idx < total_defs:
        if _is_panel_triple(stage_defs, idx):
            first_triple = (stage_defs[idx], stage_defs[idx + 1], stage_defs[idx + 2])
            sig = _panel_signature(first_triple)
            run_end = idx + _PANEL_STAGE_COUNT
            while _is_panel_triple(stage_defs, run_end) and _panel_signature(
                (stage_defs[run_end], stage_defs[run_end + 1], stage_defs[run_end + 2])
            ) == sig:
                run_end += _PANEL_STAGE_COUNT
            run_len = (run_end - idx) // _PANEL_STAGE_COUNT
            if run_len > COMPACT_PANEL_THRESHOLD:
                prev_after = tuple(dict.fromkeys(name_remap.get(dep, dep) for dep in first_triple[0][2]))
                tpl_load = make_stage("key_load", first_triple[0][1], (), first_triple[0][3], attach_addr=False)
                tpl_qk = make_stage("qk_weighted_reduce", first_triple[1][1], ("key_load",), first_triple[1][3], attach_addr=False)
                tpl_upd = make_stage("topk_update", first_triple[2][1], ("qk_weighted_reduce",), first_triple[2][3], attach_addr=False)
                template = (tpl_load, tpl_qk, tpl_upd)
                has_unplaced = multi_owner and any(
                    not st.placement.get(k) for st in template for k, v in st.work.items() if v
                )
                last_orig_name = stage_defs[run_end - 1][0]
                if not has_unplaced:
                    compacted = compact_periodic_pipeline(
                        context, run_len, 1, lambda _i, tpl=template: tpl,
                        head=1, tail=1, threshold=COMPACT_PANEL_THRESHOLD,
                    )
                    if isinstance(compacted, KernelProgram):
                        cname = f"panels_compact_{first_triple[0][0]}"
                        stages.append(Stage(cname, after=prev_after, program=compacted))
                        name_remap[last_orig_name] = cname
                        idx = run_end
                        continue
                else:
                    l_name = f"compact_{first_triple[0][0]}"
                    q_name = f"compact_{first_triple[1][0]}"
                    u_name = f"compact_{first_triple[2][0]}"
                    stages.append(replace(
                        tpl_load, name=l_name, after=prev_after,
                        work={k: v * run_len for k, v in tpl_load.work.items()},
                    ))
                    stages.append(replace(
                        tpl_qk, name=q_name, after=(l_name,),
                        work={k: v * run_len for k, v in tpl_qk.work.items()},
                        latency=tpl_qk.latency * run_len,
                    ))
                    stages.append(replace(
                        tpl_upd, name=u_name, after=(q_name,),
                        work={k: v * run_len for k, v in tpl_upd.work.items()},
                    ))
                    name_remap[last_orig_name] = u_name
                    idx = run_end
                    continue
        name, amounts, after, action = stage_defs[idx]
        mapped_after = tuple(dict.fromkeys(name_remap.get(dep, dep) for dep in after))
        stages.append(make_stage(name, amounts, mapped_after, action))
        idx += 1
    return KernelProgram(tuple(stages))


def _lower_index_program(context, access, aiv_per_aic, read, split, owner_stage_defs, addresses):
    names = getattr(context, "resource_names", {})
    if names and read not in names:
        raise ModelingError(f"bf16_lightning_indexer_requires_read_port:{read}")
    owner_plans = access["owner_plans"]
    if not owner_plans:
        return KernelProgram(())
    shared_l2 = _shared_l2_allocations(context, access)
    if len(owner_plans) == 1:
        private = _owner_private_allocations(context, owner_plans[0], multi_owner=False)
        return _lower_owner_branch(
            context, owner_plans[0], aiv_per_aic, read, split,
            owner_stage_defs[0], addresses, allocations=(*private, *shared_l2),
            multi_owner=False,
        )
    branches = tuple(
        _lower_owner_branch(
            context, owner_plan, aiv_per_aic, read, split,
            stage_defs, addresses,
            allocations=_owner_private_allocations(context, owner_plan, multi_owner=True),
            multi_owner=True,
        )
        for owner_plan, stage_defs in zip(owner_plans, owner_stage_defs)
    )
    parallel = ParallelProgram(branches)
    if not shared_l2:
        return parallel
    return KernelProgram((
        Stage("index_l2_reserve", context.bind(Work({}, {})), acquire=shared_l2),
        Stage("index_owners", after=("index_l2_reserve",), program=parallel),
        Stage("index_l2_release", context.bind(Work({}, {})),
              after=("index_owners",), free=shared_l2),
    ))


def _index_plan_metadata(
    access, geometry, ledger, owner, read, split, aiv_per_aic, l1_capacity, declared_l2,
    l2_capacity, query, allocations, lists, kv_heads, merge_ops, exchange_bytes,
):
    """[Cohesive-Pipeline] Build structured metadata for a BF16 sparse-indexer access and exchange plan."""
    owner_plans = access["owner_plans"]
    active_owners = tuple(int(o) for o in access["owners"])
    aiv_units_all = tuple(
        oid * aiv_per_aic + sub
        for oid in active_owners for sub in range(aiv_per_aic)
    )
    multi_owner = len(owner_plans) > 1
    disjoint_grants = tuple(
        {
            "owner": int(p["owner"]),
            "grant": p["exchange_grant_slice_name"],
            "offset": int(p["exchange_grant_offset"]),
            "bytes": int(p["exchange_grant_slice_bytes"]),
        }
        for p in owner_plans if p["exchange_per_tile_bytes"] > 0
    )
    exchange_grant_name = (
        "none" if not exchange_bytes else
        access["exchange_grant"] or
        ("index_exchange_gm"
         if access["exchange_gm_bytes"] and "gm" in geometry.buffers
         else "external_gm_grant"))
    ub_alloc_names = tuple(
        f"index_lists_ub_o{p['owner']}_{sub}" if multi_owner else f"index_lists_ub_{sub}"
        for p in owner_plans for sub in range(aiv_per_aic)
    )
    owner_partitions = tuple(
        {
            "owner": int(p["owner"]),
            "aiv_units": tuple(int(p["owner"]) * aiv_per_aic + sub for sub in range(aiv_per_aic)),
            "tile_ids": tuple(int(t["tile_id"]) for t in p["tiles"]),
            "q_allocation_bytes": int(p["q_allocation_bytes"]),
            "k_allocation_bytes": int(p["k_allocation_bytes"]),
            "l1_allocation_bytes": int(p["l1_allocation_bytes"]),
            "l1_policy": p["l1_policy"],
            "key_logical_bytes": int(p["key_logical_bytes"]),
            "key_gm_bytes": int(p["key_gm_bytes"]),
            "key_hbm_bytes": int(p["key_hbm_bytes"]),
            "pairs": int(p["pairs"]),
            "panels": int(p["panels"]),
            "exchange_total_bytes": int(p["exchange_total_bytes"]),
            "exchange_per_tile_bytes": int(p["exchange_per_tile_bytes"]),
            "exchange_grant": p["exchange_grant_slice_name"],
            "exchange_grant_offset": int(p["exchange_grant_offset"]),
            "exchange_grant_bytes": int(p["exchange_grant_slice_bytes"]),
        }
        for p in owner_plans
    )
    return {
        "execution_abstraction": "mechanism_phase_program",
        "native_dispatch_reconstructed": False,
        "internal_cache_reload_and_topk_exchange": "modeled",
        "mechanism": {
            "query_tile_rows": int(access["q_tile_rows"]),
            "cache_owner": owner,
            "active_owners": active_owners,
            "active_owner_count": len(active_owners),
            "read_port": read,
            "split_mte2": split,
            "aiv_per_aic": aiv_per_aic,
            "aiv_owner_units": aiv_units_all,
            "owner_partitions": owner_partitions,
            "cache_levels": {
                "l1": {"capacity_bytes": l1_capacity,
                       "q_allocation_bytes": int(access["q_allocation_bytes"]),
                       "k_allocation_bytes": int(access["k_allocation_bytes"]),
                       "allocation_bytes": int(access["l1_allocation_bytes"]),
                       "total_allocation_bytes": int(access["l1_total_allocation_bytes"]),
                       "policy": access["l1_policy"], "owner": owner,
                       "owners": active_owners, "scope": "per_owner_private"},
                "l2": {"capacity_bytes": access["l2_capacity_bytes"],
                       "declared_capacity_bytes": declared_l2,
                       "allocation_bytes": int(access["l2_allocation_bytes"]),
                       "policy": access["l2_policy"],
                       "shared": True,
                       "scope": ("engine_pool_shared" if l2_capacity is not None
                                 else "declared_policy_no_engine_pool")},
                "gm": {"capacity_bytes": access["exchange_gm_capacity_bytes"],
                       "slot_bytes": int(access["exchange_concurrent_slot_bytes"]),
                       "per_owner_max_slot_bytes": int(access["exchange_per_tile_bytes"]),
                       "allocation_bytes": int(access["exchange_gm_bytes"]),
                       "grant": (access["exchange_grant"] or
                                 ("index_exchange_gm"
                                  if access["exchange_gm_bytes"]
                                  else "external_gm_grant")),
                       "grants": disjoint_grants,
                       "policy": "one_per_tile_slot_per_owner_reused",
                       "scope": ("caller_grant" if access["exchange_grant_reused"]
                                 else "engine_pool_shared"
                                 if access["exchange_gm_bytes"]
                                 and "gm" in geometry.buffers
                                 else "declared_memory_grant")},
            },
            "key_access": {
                "logical_bytes": access["key_logical_bytes"],
                "gm_bytes": access["key_gm_bytes"],
                "hbm_bytes": access["key_hbm_bytes"],
                "q_bytes": query,
                "pairs": access["pairs"],
                "panels": access["panels"],
                "panel_rows": access["panel_rows"],
                "tiles": access["tiles"],
                "capacity_events": ("engine_acquire_free" if allocations
                                    else "none_no_resident_allocation"),
            },
            "key_transport_bytes": int(access["key_logical_bytes"]),
            "key_gm_bytes": int(access["key_gm_bytes"]),
            "key_hbm_bytes": int(access["key_hbm_bytes"]),
            "unique_key_bytes": int(ledger["unique_key_bytes"]),
            "key_hbm_reload_bytes": max(0, int(access["key_hbm_bytes"])
                                        - int(ledger["unique_key_bytes"])),
            "cache_capacity_bytes": l1_capacity,
            "l2_capacity_bytes": access["l2_capacity_bytes"],
            "l1_allocation_bytes": int(access["l1_allocation_bytes"]),
            "q_allocation_bytes": int(access["q_allocation_bytes"]),
            "k_allocation_bytes": int(access["k_allocation_bytes"]),
            "l2_allocation_bytes": int(access["l2_allocation_bytes"]),
            "local_topk_lists": lists,
            "topk_owner_units": aiv_units_all,
            "local_topk_exchange_kv_heads": kv_heads,
            "local_list_merge_ops": merge_ops,
            "exchange_bytes": exchange_bytes,
            "exchange_l2_resident": bool(access.get("exchange_l2_resident", False)),
            "exchange_hbm_bytes": int(access["exchange_hbm_bytes"]),
            "exchange_storage": {
                "total_bytes": exchange_bytes,
                "l2_resident": bool(access.get("exchange_l2_resident", False)),
                "per_tile_bytes": int(access["exchange_per_tile_bytes"]),
                "total_concurrent_slot_bytes": int(access["exchange_concurrent_slot_bytes"]),
                "per_aiv_list_bytes": int(access["list_bytes"]),
                "per_aiv_write_bytes": (int(access["exchange_per_tile_bytes"])
                                        // max(1, aiv_per_aic)),
                "receive_bytes": int(access["exchange_receive_bytes"]),
                "receive_additional_bytes": int(
                    access["exchange_receive_additional_bytes"]),
                "receive_alias": access["exchange_receive_alias"],
                "receive_chunks": int(access["exchange_receive_chunks"]),
                "allocations": ub_alloc_names,
                "gm_allocation": exchange_grant_name,
                "disjoint_grants": disjoint_grants,
                "write_stages": ("exchange_write_<tile>",),
                "read_stage": "exchange_read_<tile>",
                "merge_stage": "topk_merge_<tile>",
                "output_stage": "output_store_<tile>",
                "release_stage": ("index_release" if allocations else "none"),
                "grant": exchange_grant_name,
                "grant_reused": bool(access["exchange_grant_reused"]),
                "capacity_feedback": {
                    "pool": "gm",
                    "capacity_bytes": access["exchange_gm_capacity_bytes"],
                    "slot_bytes": int(access["exchange_concurrent_slot_bytes"]),
                    "fits": bool(access["exchange_gm_fits"]),
                    "allocation_bytes": int(access["exchange_gm_bytes"]),
                    "waits_for_grant": not bool(access["exchange_gm_fits"]),
                    "pool_declared": "gm" in geometry.buffers,
                    "requires_memory_grant": bool(
                        access["exchange_gm_bytes"]
                        and not access["exchange_grant_reused"]),
                },
                "hbm_round_trip_per_tile": _EXCHANGE_HBM_ROUND_TRIP * int(
                    access["exchange_per_tile_bytes"]),
                "hbm_round_trip_total": _EXCHANGE_HBM_ROUND_TRIP * int(
                    access["exchange_total_bytes"]),
                "reuse": ("one disjoint per-tile GM slot per active owner; "
                          "each owner's next write waits for its own prior read"),
            },
            "workspace": {
                "score_bytes_per_aiv": int(access["score_bytes"]),
                "list_bytes_per_aiv": int(access["list_bytes"]),
                "exchange_receive_bytes_per_aiv": int(
                    access["exchange_receive_bytes"]),
                "exchange_receive_additional_bytes_per_aiv": int(
                    access["exchange_receive_additional_bytes"]),
                "exchange_receive_alias": access["exchange_receive_alias"],
                "exchange_receive_chunks": int(
                    access["exchange_receive_chunks"]),
                "resident_bytes_per_aiv": int(access["workspace_bytes"]),
                "full_scores_if_materialized": int(access["full_scores_bytes"]),
                "full_lists_if_materialized": int(access["full_lists_bytes"]),
                "pool": ("ub" if "ub" in geometry.buffers else "unbound"),
                "reuse": ("score slot reused per panel and as the exchange "
                          "receive when it fits; list slot per 16-row tile"),
            },
            "vector_owner_partitions": len(aiv_units_all) if aiv_units_all else aiv_per_aic,
            "source_basis": ("native MIX_AIC M tile plus paired AIV subblocks "
                             "partitioned across active AIC/AIV owners with "
                             "private L1/UB, shared L2, and disjoint GM grants"),
        },
    }
