# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Tile and cache access planning for BF16 LightningIndexerV2.

[Role] Derive causal panels, per-owner private Q/K L1 & shared L2 cache
  transfers, and disjoint TopK exchange storage across active AIC/AIV owners.
[Invariants] Q tiles share each owner's finite private L1 with K panels while
  L2 residency is shared once across the die. Per-owner lists, score slots and
  GM exchange grants are disjoint across concurrent owners, and the union of
  partitioned tiles and logical work equals the serial schedule exactly once.
[Timeouts & Locks] Work scales with active tiles and panels; no I/O or locks.
[Side-Effect Policy] Uses local cache state and returns an access ledger.
"""
import math
from typing import Literal

from mindie_agent.sim.catalog.attention_common import _floor_sum
from mindie_agent.sim.prediction.runtime.l2_residency import LineSegmentLruCache
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="cann/ops-transformer",
        revision="2d3f4f6db0231ac2e9e487cf62e94f6e173eb946",
        relative_path="attention/lightning_indexer_v2/op_host/lightning_indexer_v2_tiling.cpp",
        source_sha256="b8988f5bdc1ccf8900c2a7853c4edf012f8cb99f6e9b5af40af56167bcd9aade",
    ),
)

# Native MIX_AIC M tile shared with the quantized sibling. It bounds how many
# query rows reuse one resident key tile before the next key stream starts.
QUERY_TILE_ROWS = 16
SCORE_ELEMENT_BYTES = int(dtype_bytes("fp32"))
INDEX_ELEMENT_BYTES = int(dtype_bytes("int32"))
LOCAL_LIST_ELEMENT_BYTES = SCORE_ELEMENT_BYTES + INDEX_ELEMENT_BYTES
CACHE_LINE_BYTES = 128
CACHE_TRANSFER_BYTES = 32
_WEIGHTED_REDUCTION_OPS_PER_HEAD = 3
_Q_L1_RESERVE_DIVISOR = 2
_EXCHANGE_HBM_ROUND_TRIP = 2


def _ceil_div(value, divisor):
    return -(-int(value) // int(divisor))


def _weighted_vector_ops(pairs, heads, kv_heads):
    """One weight multiply, ReLU and accumulate per head, then one sum."""
    return pairs * (_WEIGHTED_REDUCTION_OPS_PER_HEAD * heads - kv_heads)


def _sentinel_elements(spans, compression, topk, kv_heads):
    """Missing TopK slots initialized per query row and KV head."""
    total = 0
    for q, c in spans:
        short = max(0, min(q, topk * compression - c - 1))
        total += short * topk - _floor_sum(short, compression, 1, c + 1)
    return total * kv_heads


def _panel_pairs(q_start, q_end, context, compression, key_start, key_end):
    """Causal pairs of query rows [q_start, q_end) against key rows in a panel."""
    total = 0
    for row in range(q_start, q_end):
        visible = (context + row + 1) // compression
        stop = min(key_end, visible)
        if stop > key_start:
            total += stop - key_start
    return total


def _panel_selection_ops(tile, panel, compression, topk, kv_heads):
    """Selection comparisons for one causal panel (Top1 is a max reduce)."""
    if topk != 1:
        return panel["pairs"] * kv_heads * math.log2(topk)
    total = 0
    for row in range(tile["q_start"], tile["q_end"]):
        visible = (tile["context"] + row + 1) // compression
        count = max(0, min(panel["key_end"], visible) - panel["key_start"])
        total += max(0, count - 1)
    return total * kv_heads


def _tile_sentinel(tile, compression, topk, kv_heads):
    q_rows = tile["q_end"] - tile["q_start"]
    return _sentinel_elements(
        ((q_rows, tile["context"] + tile["q_start"]),),
        compression, topk, kv_heads)


def _resolve_q_tile_rows(spans, *, compression, q_row_bytes, q_tile_rows,
                         topk, kv_heads, aiv_units, ub_capacity, l1_capacity):
    max_live_q = max((q for q, _ in spans), default=1)
    resolved = min(max(1, int(q_tile_rows)), max(1, max_live_q))
    if l1_capacity > 0:
        # Reserve at least half of private L1 for K; a smaller Q tile is an
        # analytical sub-tile when the device cannot hold a full M=16 tile.
        resolved = min(
            resolved,
            max(1, l1_capacity // max(1, _Q_L1_RESERVE_DIVISOR * q_row_bytes)),
        )
    if ub_capacity:
        max_visible = max((((c + q) // compression) for q, c in spans if q > 0), default=0)
        list_rows = max(1, min(topk, max_visible))
        per_q_ub = (list_rows * kv_heads * LOCAL_LIST_ELEMENT_BYTES
                    + kv_heads * SCORE_ELEMENT_BYTES)
        receive_reserve = (
            topk * kv_heads * LOCAL_LIST_ELEMENT_BYTES
            if aiv_units > 1 and max_visible > topk else 0
        )
        ub_for_tiles = (
            int(ub_capacity) - receive_reserve
            if int(ub_capacity) > receive_reserve else int(ub_capacity)
        )
        if resolved * per_q_ub > ub_for_tiles:
            resolved = max(1, ub_for_tiles // max(1, per_q_ub))
    return resolved


def _enumerate_tile_specs(spans, resolved_keys, q_tile_rows, compression):
    specs = []
    for request, (q_len, context) in enumerate(spans):
        span_key = resolved_keys[request]
        for q_start in range(0, q_len, q_tile_rows):
            q_end = min(q_len, q_start + q_tile_rows)
            visible = (context + q_end) // compression
            pairs = _panel_pairs(q_start, q_end, context, compression, 0, visible) if visible else 0
            specs.append((len(specs), request, span_key, q_start, q_end, context, visible, pairs))
    return tuple(specs)


def _partition_tile_specs(tile_specs, *, owner, core_count):
    """Assign each query tile once across active physical AIC owners."""
    if not tile_specs:
        return (), {}
    core_count = max(1, int(core_count or 1))
    base_owner = int(owner)
    active_count = min(len(tile_specs), core_count)
    active_owners = tuple((base_owner + idx) % core_count for idx in range(active_count))
    if active_count == 1:
        return active_owners, {active_owners[0]: tile_specs}

    ordered = sorted(tile_specs, key=lambda spec: (-spec[7], spec[0]))
    buckets = [[] for _ in range(active_count)]
    loads = [0] * active_count
    span_sets = [set() for _ in range(active_count)]
    for idx, spec in enumerate(ordered):
        if idx < active_count:
            slot = idx
        else:
            span_key = spec[2]
            slot = min(
                range(active_count),
                key=lambda i: (loads[i], 0 if span_key in span_sets[i] else 1, len(buckets[i]), i),
            )
        buckets[slot].append(spec)
        loads[slot] += spec[7]
        span_sets[slot].add(spec[2])

    owner_specs = {
        active_owners[i]: tuple(sorted(buckets[i], key=lambda spec: spec[0]))
        for i in range(active_count)
    }
    return active_owners, owner_specs


def _visible_bytes_for_specs(specs, key_row_bytes):
    visible_by_key: dict[object, int] = {}
    for _, _, span_key, _, _, _, visible, _ in specs:
        span_bytes = visible * key_row_bytes
        if span_bytes > visible_by_key.get(span_key, 0):
            visible_by_key[span_key] = span_bytes
    return sum(visible_by_key.values())


def _build_tile_entry(
    spec, *, owner_id, q_row_bytes, compression, panel_rows, key_row_bytes,
    retained, l1_state, l2_state, line, aiv_units, topk, kv_heads,
):
    tile_id, request, span_key, q_start, q_end, context, visible, _ = spec
    q_rows = q_end - q_start
    q_bytes = q_rows * q_row_bytes
    if not visible:
        ranges = ()
    elif panel_rows:
        ranges = tuple((start, min(visible, start + panel_rows))
                       for start in range(0, visible, panel_rows))
    else:
        ranges = ((0, visible),)
    panels = []
    score_bytes = 0
    key_gm = key_hbm = key_logical = pairs_total = 0
    for key_start, key_end in ranges:
        rows = key_end - key_start
        logical = rows * key_row_bytes
        pairs = _panel_pairs(q_start, q_end, context, compression, key_start, key_end)
        start_line = (key_start * key_row_bytes) // line
        end_line = _ceil_div(key_end * key_row_bytes, line)
        if retained and l1_state is not None:
            gm_miss_spans = l1_state.access_lines(span_key, start_line, end_line)
            gm = sum(e - s for s, e in gm_miss_spans) * line
        else:
            gm_miss_spans = ((start_line, end_line),) if end_line > start_line else ()
            gm = logical
        if l2_state is not None:
            hbm_miss_lines = 0
            for m_start, m_end in gm_miss_spans:
                for h_start, h_end in l2_state.access_lines(span_key, m_start, m_end):
                    hbm_miss_lines += h_end - h_start
            hbm = min(gm, hbm_miss_lines * line)
        else:
            hbm = gm
        panels.append({
            "key_start": key_start, "key_end": key_end,
            "rows": rows, "logical_bytes": logical,
            "gm_bytes": gm, "hbm_bytes": hbm, "pairs": pairs,
        })
        score_bytes = max(score_bytes, pairs * kv_heads * SCORE_ELEMENT_BYTES)
        key_gm += gm
        key_hbm += hbm
        key_logical += logical
        pairs_total += pairs
    lists = (min(aiv_units, max(1, (visible + topk - 1) // topk))
             if visible else 0)
    entries = min(visible, lists * topk) if lists else 0
    exchange_tile = (q_rows * entries * LOCAL_LIST_ELEMENT_BYTES * kv_heads
                     if lists > 1 else 0)
    merge_ops = (q_rows * entries * max(1.0, math.log2(lists)) * kv_heads
                 if lists > 1 else 0.0)
    panel_merge_ops = (q_rows * kv_heads * max(0, len(panels) - 1)
                       if topk == 1 else 0)
    tile = {
        "tile_id": tile_id, "owner": int(owner_id),
        "request": request, "q_start": q_start, "q_end": q_end,
        "context": context, "q_bytes": q_bytes,
        "visible_rows": visible, "panels": panels,
        "lists": lists, "entries": entries,
        "exchange_bytes": exchange_tile, "merge_ops": merge_ops,
        "panel_merge_ops": panel_merge_ops,
        "output_bytes": q_rows * kv_heads * topk * INDEX_ELEMENT_BYTES,
    }
    return tile, score_bytes, key_gm, key_hbm, key_logical, q_bytes, pairs_total, len(panels)


def _resolve_owner_ub(owner_tiles, *, q_tile_rows, topk, kv_heads, ub_capacity, score_bytes):
    max_q_rows = max((t["q_end"] - t["q_start"] for t in owner_tiles), default=q_tile_rows)
    max_visible = max((t["visible_rows"] for t in owner_tiles), default=0)
    list_rows = max(1, min(topk, max_visible))
    list_bytes = max_q_rows * list_rows * kv_heads * LOCAL_LIST_ELEMENT_BYTES
    exchange_total = sum(t["exchange_bytes"] for t in owner_tiles)
    exchange_per_tile = max((t["exchange_bytes"] for t in owner_tiles), default=0)
    receive_required = topk * kv_heads * LOCAL_LIST_ELEMENT_BYTES if exchange_total else 0
    receive_bytes = 0
    receive_alias = "none"
    receive_chunks = 0
    needs_resolve = False
    if receive_required:
        if receive_required <= score_bytes:
            receive_alias = "score_slot"
            receive_chunks = 1
        else:
            spare = (max(0, int(ub_capacity) - list_bytes - score_bytes)
                     if ub_capacity else receive_required)
            receive_bytes = min(receive_required, spare)
            if receive_bytes <= 0:
                needs_resolve = True
            else:
                receive_alias = "dedicated"
                receive_chunks = _ceil_div(receive_required, receive_bytes)
    workspace = (list_bytes + score_bytes
                 + (receive_bytes if receive_alias == "dedicated" else 0))
    return {
        "list_bytes": list_bytes,
        "score_bytes": score_bytes,
        "exchange_total_bytes": int(exchange_total),
        "exchange_per_tile_bytes": int(exchange_per_tile),
        "exchange_receive_bytes": int(receive_required),
        "exchange_receive_additional_bytes": int(receive_bytes),
        "exchange_receive_alias": receive_alias,
        "exchange_receive_chunks": int(receive_chunks),
        "workspace_bytes": int(workspace),
        "needs_resolve": needs_resolve,
    }


def _assign_owner_grants(owner_plans, exchange_grant, gm_capacity):
    total_slot_bytes = sum(p["exchange_per_tile_bytes"] for p in owner_plans)
    max_slot_bytes = max((p["exchange_per_tile_bytes"] for p in owner_plans), default=0)
    grant_name, grant_bytes = _exchange_grant(
        exchange_grant,
        total_slot_bytes if exchange_grant is not None else max_slot_bytes,
        gm_capacity,
    )
    multi_owner = len(owner_plans) > 1
    offset = 0
    for plan in owner_plans:
        slot = int(plan["exchange_per_tile_bytes"])
        if slot == 0:
            plan["exchange_gm_bytes"] = 0
            plan["exchange_grant_reused"] = grant_name is not None
            plan["exchange_grant_slice_name"] = "none"
            plan["exchange_grant_offset"] = 0
            plan["exchange_grant_slice_bytes"] = 0
        elif grant_name is not None:
            slice_name = f"{grant_name}:owner_{plan['owner']}" if multi_owner else grant_name
            plan["exchange_gm_bytes"] = 0
            plan["exchange_grant_reused"] = True
            plan["exchange_grant_slice_name"] = slice_name
            plan["exchange_grant_offset"] = offset
            plan["exchange_grant_slice_bytes"] = slot
            offset += slot
        else:
            alloc_name = f"index_exchange_gm_o{plan['owner']}" if multi_owner else "index_exchange_gm"
            plan["exchange_gm_bytes"] = slot
            plan["exchange_grant_reused"] = False
            plan["exchange_grant_slice_name"] = alloc_name
            plan["exchange_grant_offset"] = offset
            plan["exchange_grant_slice_bytes"] = slot
            offset += slot
    return grant_name, grant_bytes, total_slot_bytes, max_slot_bytes


def _key_access_plan(spans, *, compression, key_row_bytes, q_row_bytes,
                     q_tile_rows, topk, kv_heads, aiv_units, ub_capacity,
                     l1_capacity, l2_capacity, owner, identity_prefix,
                     gm_capacity=None, exchange_grant=None,
                     score_row_limit=None, span_keys=None, core_count=None):
    """[Cohesive-Pipeline] Resolve joint per-owner Q/K, scores, lists, exchange and output.

    Partitions query tiles across active physical AIC/AIV owners so each owner
    retains private Q/K L1 buffers, private UB slots, and its own disjoint GM
    exchange grant slice while sharing one die-wide L2 residency cache.
    """
    del identity_prefix
    line = CACHE_LINE_BYTES
    transfer = CACHE_TRANSFER_BYTES
    l1_capacity = max(0, int(l1_capacity or 0))
    l2_capacity = None if l2_capacity is None else max(0, int(l2_capacity))
    gm_capacity = None if gm_capacity is None else max(0, int(gm_capacity))
    core_count = max(1, int(core_count or 1))
    q_tile_rows = _resolve_q_tile_rows(
        spans, compression=compression, q_row_bytes=q_row_bytes,
        q_tile_rows=q_tile_rows, topk=topk, kv_heads=kv_heads,
        aiv_units=aiv_units, ub_capacity=ub_capacity, l1_capacity=l1_capacity,
    )
    q_allocation = q_tile_rows * q_row_bytes if l1_capacity > 0 else 0
    k_capacity = max(0, l1_capacity - q_allocation)
    resolved_keys = (
        tuple(span_keys)
        if span_keys is not None and len(span_keys) == len(spans)
        else tuple(range(len(spans)))
    )
    tile_specs = _enumerate_tile_specs(spans, resolved_keys, q_tile_rows, compression)
    total_visible = _visible_bytes_for_specs(tile_specs, key_row_bytes)
    retained = l1_capacity > 0 and total_visible <= k_capacity
    k_allocation = total_visible if retained else min(total_visible, k_capacity)
    panel_rows = max(1, k_allocation // key_row_bytes) if k_allocation >= key_row_bytes else 0
    list_bytes, panel_rows = _score_panel_layout(
        spans, compression, topk, q_tile_rows, kv_heads, ub_capacity, score_row_limit,
        panel_rows,
    )
    l2_retained = (l2_capacity is not None and l2_capacity > 0
                   and total_visible <= l2_capacity)
    l2_state = (LineSegmentLruCache(l2_capacity, line)
                if l2_capacity is not None and l2_capacity > 0 else None)
    active_owners, owner_specs = _partition_tile_specs(
        tile_specs, owner=owner, core_count=core_count,
    )
    owner_states = {}
    for oid in active_owners:
        specs = owner_specs[oid]
        owner_max_q = max((s[4] - s[3] for s in specs), default=q_tile_rows)
        owner_q_alloc = min(q_tile_rows, owner_max_q) * q_row_bytes if l1_capacity > 0 else 0
        owner_k_cap = max(0, l1_capacity - owner_q_alloc)
        owner_visible = _visible_bytes_for_specs(specs, key_row_bytes)
        owner_retained = l1_capacity > 0 and owner_visible <= owner_k_cap
        owner_k_alloc = owner_visible if owner_retained else min(owner_visible, owner_k_cap)
        owner_l1 = (LineSegmentLruCache(owner_k_alloc, line)
                    if owner_retained and owner_k_alloc > 0 else None)
        owner_states[oid] = {
            "owner": oid, "specs": specs, "tiles": [],
            "q_allocation_bytes": owner_q_alloc, "k_allocation_bytes": owner_k_alloc,
            "l1_allocation_bytes": owner_q_alloc + owner_k_alloc,
            "retained": owner_retained,
            "l1_policy": ("retain_prefix" if owner_retained else
                          "stream_panels" if l1_capacity > 0 else "no_l1"),
            "l1_state": owner_l1, "score_bytes": 0,
            "key_gm_bytes": 0, "key_hbm_bytes": 0, "key_logical_bytes": 0,
            "q_bytes": 0, "pairs": 0, "panels": 0,
        }
    max_waves = max((len(owner_specs[oid]) for oid in active_owners), default=0)
    for wave in range(max_waves):
        for oid in active_owners:
            st = owner_states[oid]
            if wave >= len(st["specs"]):
                continue
            (tile, tile_score, gm, hbm, logical, q_b, pairs, panels) = _build_tile_entry(
                st["specs"][wave], owner_id=oid, q_row_bytes=q_row_bytes,
                compression=compression, panel_rows=panel_rows,
                key_row_bytes=key_row_bytes, retained=st["retained"],
                l1_state=st["l1_state"], l2_state=l2_state, line=line,
                aiv_units=aiv_units, topk=topk, kv_heads=kv_heads,
            )
            st["tiles"].append(tile)
            st["score_bytes"] = max(st["score_bytes"], tile_score)
            st["key_gm_bytes"] += gm
            st["key_hbm_bytes"] += hbm
            st["key_logical_bytes"] += logical
            st["q_bytes"] += q_b
            st["pairs"] += pairs
            st["panels"] += panels

    owner_plans = []
    for oid in active_owners:
        st = owner_states[oid]
        ub = _resolve_owner_ub(
            st["tiles"], q_tile_rows=q_tile_rows, topk=topk, kv_heads=kv_heads,
            ub_capacity=ub_capacity, score_bytes=st["score_bytes"],
        )
        if ub["needs_resolve"]:
            if score_row_limit is None and ub_capacity:
                spare_rows = ((int(ub_capacity) - list_bytes - ub["exchange_receive_bytes"])
                              // max(1, q_tile_rows * kv_heads * SCORE_ELEMENT_BYTES))
                if spare_rows >= 1:
                    return _key_access_plan(
                        spans, compression=compression, key_row_bytes=key_row_bytes,
                        q_row_bytes=q_row_bytes, q_tile_rows=q_tile_rows,
                        topk=topk, kv_heads=kv_heads, aiv_units=aiv_units,
                        ub_capacity=ub_capacity, l1_capacity=l1_capacity,
                        l2_capacity=l2_capacity, owner=owner, identity_prefix="",
                        gm_capacity=gm_capacity, exchange_grant=exchange_grant,
                        score_row_limit=spare_rows, span_keys=span_keys,
                        core_count=core_count,
                    )
            raise ModelingError("bf16_lightning_indexer_exchange_receive_has_no_ub")
        if ub_capacity and ub["workspace_bytes"] > ub_capacity:
            raise ModelingError("bf16_lightning_indexer_ub_workspace_exceeds_capacity")
        owner_plans.append({
            "owner": oid, "aiv_units": int(aiv_units),
            "tiles": tuple(st["tiles"]),
            "q_allocation_bytes": int(st["q_allocation_bytes"]),
            "k_allocation_bytes": int(st["k_allocation_bytes"]),
            "l1_allocation_bytes": int(st["l1_allocation_bytes"]),
            "l1_policy": st["l1_policy"], "retained": bool(st["retained"]),
            "key_logical_bytes": int(st["key_logical_bytes"]),
            "key_gm_bytes": int(st["key_gm_bytes"]),
            "key_hbm_bytes": int(st["key_hbm_bytes"]),
            "q_bytes": int(st["q_bytes"]),
            "pairs": int(st["pairs"]), "panels": int(st["panels"]),
            "list_bytes": int(ub["list_bytes"]),
            "score_bytes": int(ub["score_bytes"]),
            "exchange_total_bytes": ub["exchange_total_bytes"],
            "exchange_per_tile_bytes": ub["exchange_per_tile_bytes"],
            "exchange_receive_bytes": ub["exchange_receive_bytes"],
            "exchange_receive_additional_bytes": ub["exchange_receive_additional_bytes"],
            "exchange_receive_alias": ub["exchange_receive_alias"],
            "exchange_receive_chunks": ub["exchange_receive_chunks"],
            "workspace_bytes": ub["workspace_bytes"],
        })

    grant_name, grant_bytes, total_slot_bytes, max_slot_bytes = _assign_owner_grants(
        owner_plans, exchange_grant, gm_capacity,
    )
    all_tiles = sorted(
        (tile for plan in owner_plans for tile in plan["tiles"]),
        key=lambda tile: tile["tile_id"],
    )
    score_bytes = max((p["score_bytes"] for p in owner_plans), default=0)
    max_list_bytes = max((p["list_bytes"] for p in owner_plans), default=list_bytes)
    receive_required = max((p["exchange_receive_bytes"] for p in owner_plans), default=0)
    receive_additional = max((p["exchange_receive_additional_bytes"] for p in owner_plans), default=0)
    receive_alias = (
        "dedicated" if any(p["exchange_receive_alias"] == "dedicated" for p in owner_plans) else
        "score_slot" if any(p["exchange_receive_alias"] == "score_slot" for p in owner_plans) else
        "none"
    )
    receive_chunks = max((p["exchange_receive_chunks"] for p in owner_plans), default=0)
    workspace = max((p["workspace_bytes"] for p in owner_plans), default=0)
    exchange_total = sum(p["exchange_total_bytes"] for p in owner_plans)
    key_gm = sum(p["key_gm_bytes"] for p in owner_plans)
    key_hbm = sum(p["key_hbm_bytes"] for p in owner_plans)
    key_logical = sum(p["key_logical_bytes"] for p in owner_plans)
    q_bytes_total = sum(p["q_bytes"] for p in owner_plans)
    pairs_total = sum(p["pairs"] for p in owner_plans)
    panels_total = sum(p["panels"] for p in owner_plans)
    max_q_alloc = max((p["q_allocation_bytes"] for p in owner_plans), default=0)
    max_k_alloc = max((p["k_allocation_bytes"] for p in owner_plans), default=0)
    max_l1_alloc = max((p["l1_allocation_bytes"] for p in owner_plans), default=0)
    l1_total_alloc = sum(p["l1_allocation_bytes"] for p in owner_plans)
    all_retained = bool(owner_plans) and all(p["retained"] for p in owner_plans)
    l1_policy = (
        "retain_prefix" if all_retained else
        "stream_panels" if l1_capacity > 0 else "no_l1"
    )
    l2_alloc = (min(total_visible, l2_capacity)
                if l2_capacity is not None and l2_capacity > 0 and owner_plans else 0)
    exchange_l2_resident = bool(
        exchange_total > 0
        and l2_capacity is not None
        and l2_capacity > 0
        and total_slot_bytes <= l2_capacity
    )
    exchange_hbm_bytes = (
        0 if exchange_l2_resident else (_EXCHANGE_HBM_ROUND_TRIP * int(exchange_total))
    )
    return {
        "owner": int(owner),
        "owners": active_owners,
        "owner_plans": tuple(owner_plans),
        "aiv_units": int(aiv_units),
        "line_bytes": line, "transfer_bytes": transfer,
        "q_tile_rows": q_tile_rows, "q_row_bytes": q_row_bytes,
        "q_allocation_bytes": max_q_alloc,
        "k_allocation_bytes": max_k_alloc,
        "l1_allocation_bytes": max_l1_alloc,
        "l1_total_allocation_bytes": l1_total_alloc,
        "l2_allocation_bytes": l2_alloc,
        "l1_capacity_bytes": l1_capacity,
        "l2_capacity_bytes": l2_capacity,
        "l1_policy": l1_policy,
        "l2_policy": ("retain_prefix" if l2_retained else
                      "stream_panels" if l2_capacity is not None and l2_capacity > 0
                      else "no_l2"),
        "retained": all_retained, "l2_retained": l2_retained,
        "panel_rows": panel_rows,
        "score_bytes": score_bytes,
        "list_bytes": max_list_bytes,
        "exchange_receive_bytes": int(receive_required),
        "exchange_receive_additional_bytes": int(receive_additional),
        "exchange_receive_alias": receive_alias,
        "exchange_receive_chunks": int(receive_chunks),
        "workspace_bytes": workspace,
        "exchange_total_bytes": int(exchange_total),
        "exchange_per_tile_bytes": int(max_slot_bytes),
        "exchange_concurrent_slot_bytes": int(total_slot_bytes),
        "exchange_gm_bytes": int(total_slot_bytes if grant_name is None else 0),
        "exchange_gm_capacity_bytes": gm_capacity,
        "exchange_gm_fits": (gm_capacity is None or gm_capacity >= total_slot_bytes),
        "exchange_grant": grant_name,
        "exchange_grant_bytes": grant_bytes,
        "exchange_grant_reused": grant_name is not None,
        "exchange_l2_resident": exchange_l2_resident,
        "exchange_hbm_bytes": exchange_hbm_bytes,
        "full_scores_bytes": pairs_total * SCORE_ELEMENT_BYTES,
        "full_lists_bytes": (sum(q for q, _ in spans) * topk * kv_heads
                             * aiv_units * LOCAL_LIST_ELEMENT_BYTES),
        "total_visible_bytes": total_visible,
        "key_logical_bytes": key_logical,
        "key_gm_bytes": key_gm,
        "key_hbm_bytes": key_hbm,
        "q_bytes": q_bytes_total,
        "pairs": pairs_total,
        "panels": panels_total,
        "tiles": all_tiles,
    }


def _score_panel_layout(
    spans, compression, topk, q_tile_rows, kv_heads, ub_capacity, score_row_limit, panel_rows,
):
    # Per-AIV destination buffers: one query-tile score panel and one local-list
    # slot.  They are reused across panels/tiles; the score slot is also the
    # exchange staging slot after its panel is consumed.
    max_visible = max((((c + q) // compression) for q, c in spans if q > 0), default=0)
    list_rows = max(1, min(topk, max_visible))
    list_bytes = q_tile_rows * list_rows * kv_heads * LOCAL_LIST_ELEMENT_BYTES
    if ub_capacity and list_bytes < ub_capacity:
        max_score_rows = max(
            1, (ub_capacity - list_bytes) // max(1, q_tile_rows * kv_heads * SCORE_ELEMENT_BYTES))
        if score_row_limit is not None:
            max_score_rows = min(max_score_rows, max(1, int(score_row_limit)))
        panel_rows = min(panel_rows, max_score_rows) if panel_rows else max_score_rows
    elif score_row_limit is not None:
        panel_rows = max(1, min(panel_rows or int(score_row_limit),
                                int(score_row_limit)))
    return list_bytes, panel_rows


def _exchange_grant(exchange_grant, required_bytes, gm_capacity):
    grant_name = None
    grant_bytes = None
    if exchange_grant is not None:
        if isinstance(exchange_grant, dict):
            grant_name = str(exchange_grant.get("name")
                             or exchange_grant.get("grant") or "")
            grant_bytes = exchange_grant.get("bytes")
        else:
            grant_name = str(exchange_grant)
        if not grant_name:
            raise ModelingError("bf16_lightning_indexer_exchange_grant_invalid")
        if grant_bytes is not None:
            grant_bytes = int(grant_bytes)
            if grant_bytes < required_bytes:
                raise ModelingError(
                    "bf16_lightning_indexer_exchange_grant_too_small")
    if gm_capacity is not None and gm_capacity < required_bytes:
        raise ModelingError("bf16_lightning_indexer_exchange_gm_capacity")
    return grant_name, grant_bytes
