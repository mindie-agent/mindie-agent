# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Resolve paged FIA request spans and batching geometry."""
from __future__ import annotations

from collections.abc import Iterable
from math import sqrt
from typing import TYPE_CHECKING, TypedDict

from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

if TYPE_CHECKING:
    from mindie_agent.sim.catalog.cache_format import CacheFormat
    from mindie_agent.sim.ir.total_values import JsonValue

    class _FiaPort(TypedDict, total=False):
        role: str
        direction: str
        shape: tuple[int, ...]
        dtype: str
        layout: str
        required: bool

    class _FiaPlan(TypedDict):
        ports: dict[str, _FiaPort | None]
        layouts: dict[str, str]

    class _GeometryPort(_FiaPort, total=False):
        offset: int
        value: float
        kind: str
        window: int

    class _PagedFiaPlan(_FiaPlan):
        schema: str
        kind: str
        phase: str
        geometry: dict[str, int | tuple[int, ...]]
        work: dict[str, float | tuple[int, ...]]
        abi: dict[str, str | None]
        execution: dict[str, str]
        state: dict[str, bool | tuple[()]]
        output_prepare: JsonValue | None
        limits: dict[str, bool]


def _canonical(dtype: str) -> str:
    key = dtype.strip().lower()
    return _DTYPE_CANONICAL.get(key, key)


def _paged_fia_request_span(
    q: int, kv: int, *, mask: str, window: int, page_size: int,
) -> tuple[int, int, int]:
    """Return ``(visible_pairs, active_kv_rows, active_pages)`` for one request."""
    if q <= 0 or kv <= 0:
        return 0, 0, 0
    past = max(0, kv - q)
    if mask != "causal":
        pairs, lo, hi = noncausal_window_pairs_and_span(q, past, kv, window)
        active = max(0, hi - lo)
        pages = ((hi - 1) // page_size - lo // page_size + 1) if active > 0 else 0
        return pairs, active, pages
    if window <= 0:
        if kv >= q:
            pairs = q * past + q * (q + 1) // 2
        else:
            pairs = sum(min(kv, past + i + 1) for i in range(q))
        lo, hi = 0, kv
    else:
        lo = max(0, past + 1 - window)
        hi = kv
        if kv >= q:
            first_vis = past + 1
            if first_vis >= window:
                pairs = q * window
            elif kv <= window:
                pairs = q * past + q * (q + 1) // 2
            else:
                ramp = window - past - 1
                pairs = ramp * past + ramp * (ramp + 1) // 2 + (q - ramp) * window
        else:
            pairs = sum(
                max(0, min(kv, past + i + 1) - max(0, past + i + 1 - window))
                for i in range(q)
            )
    active = max(0, hi - lo)
    pages = ((hi - 1) // page_size - lo // page_size + 1) if active > 0 else 0
    return pairs, active, pages


def paged_fia_plan(
    *, requests: Iterable[tuple[int, int]], query_lengths: Iterable[int], kv_lengths: Iterable[int],
    page_size: int, query_heads: int, kv_heads: int, head_dim: int, query_dtype: str,
    output_dtype: str, key_format: CacheFormat, value_format: CacheFormat, phase: str = "decode",
    mask: str = "causal", return_lse: bool = False, output_prepare: JsonValue | None = None,
    v_head_dim: int | None = None, window: int = 0, shared_format: bool = False,
) -> _PagedFiaPlan:
    """Ordinary paged FIA typed ports and executable-plan geometry.

    ``kv_lengths`` are the actual per-request backing KV extents (past context
    plus current query tokens), not a page-pool capacity.  When ``window > 0``,
    active pairs, KV read bytes, and page reads reflect the sliding-window span
    while backing cache/block-table ports retain full ``kv_lengths``.  K/V are
    static reads: no state/KV write is published.  An LSE port exists only when
    the caller requests it; the ordinary no-LSE path materializes zero bytes.
    """
    request_rows = tuple((int(q), int(kv)) for q, kv in requests)
    query_rows = tuple(int(value) for value in query_lengths)
    kv_rows = tuple(int(value) for value in kv_lengths)
    if not request_rows or len(request_rows) != len(query_rows) or len(request_rows) != len(kv_rows):
        raise ModelingError("paged_fia_plan_requests_mismatch")
    v_dim = head_dim if v_head_dim is None else int(v_head_dim)
    win = int(window or 0)
    if page_size < 1 or query_heads < 1 or kv_heads < 1 or head_dim < 1 or v_dim < 1:
        raise ModelingError("paged_fia_plan_nonpositive_geometry")
    if win < 0:
        raise ModelingError("paged_fia_plan_negative_window")
    if query_heads % kv_heads:
        raise ModelingError("paged_fia_plan_query_heads_not_divisible")
    query_dtype = _canonical(str(query_dtype))
    output_dtype = _canonical(str(output_dtype))
    page_counts = tuple(-(-kv // page_size) for kv in kv_rows)
    total_pages = sum(page_counts)
    max_pages = max(page_counts)
    q_total = sum(query_rows)

    spans = tuple(
        _paged_fia_request_span(q, kv, mask=mask, window=win, page_size=page_size)
        for q, kv in zip(query_rows, kv_rows, strict=True)
    )
    pairs = query_heads * sum(item[0] for item in spans)
    active_kv_lengths = tuple(item[1] for item in spans)
    active_page_counts = tuple(item[2] for item in spans)
    active_pages = sum(active_page_counts)
    qk_mac = pairs * head_dim
    pv_mac = pairs * v_dim
    q_bytes = q_total * query_heads * head_dim * dtype_bytes(query_dtype)
    out_bytes = q_total * query_heads * v_dim * dtype_bytes(output_dtype)
    kv_row_b = (
        int(key_format.row_bytes(kv_heads * (head_dim + v_dim)))
        if shared_format
        else (int(key_format.row_bytes(kv_heads * head_dim))
              + int(value_format.row_bytes(kv_heads * v_dim)))
    )
    kv_bytes = sum(akv * kv_row_b for akv in active_kv_lengths)
    block_table_bytes = active_pages * _PAGE_TABLE_BYTES
    q_shape = (q_total, query_heads, head_dim)
    out_shape = (q_total, query_heads, v_dim)
    key_cache_shape = (total_pages, page_size, kv_heads, head_dim)
    value_cache_shape = (total_pages, page_size, kv_heads, v_dim)
    block_shape = (len(request_rows), max_pages)
    query_port: _GeometryPort = {
        "role": "query", "direction": "in", "shape": q_shape,
        "dtype": query_dtype, "layout": "TND", "offset": 0, "required": True,
    }
    scale_port: _GeometryPort = {
        "role": "softmax_scale", "direction": "in", "shape": (),
        "dtype": "fp32", "value": 1.0 / sqrt(head_dim), "required": True,
    }
    mask_port: _GeometryPort = {
        "role": "mask", "direction": "in", "kind": mask,
        **({"window": win} if win > 0 else {}),
        "required": True,
    }
    output_port: _GeometryPort = {
        "role": "output", "direction": "out", "shape": out_shape,
        "dtype": output_dtype, "layout": "TND", "offset": 0, "required": True,
    }
    ports: dict[str, _FiaPort | None] = {
        "query": query_port,
        "key_cache": {"role": "key", "direction": "in",
                      "shape": key_cache_shape, "dtype": key_format.dtype,
                      "layout": "PA_BBND", "required": True},
        "value_cache": {"role": "value", "direction": "in",
                        "shape": value_cache_shape, "dtype": value_format.dtype,
                        "layout": "PA_BBND", "required": True},
        "block_table": {"role": "block_table", "direction": "in",
                        "shape": block_shape, "dtype": "int32",
                        "layout": "row_major", "required": True},
        "sequence_lengths": {"role": "kv_lengths", "direction": "in",
                             "shape": (len(request_rows),), "dtype": "int32",
                             "layout": "row_major", "required": True},
        "scale": scale_port,
        "mask": mask_port,
        "output": output_port,
        "lse": ({"role": "lse", "direction": "out",
                 "shape": (q_total, query_heads), "dtype": "fp32",
                 "layout": "row_major", "required": True}
                if return_lse else None),
    }
    work: dict[str, float | tuple[int, ...]] = {
        "query_tokens": q_total,
        "kv_lengths": kv_rows,
        "active_kv_lengths": active_kv_lengths,
        "head_token_pairs": pairs,
        "qk_mac": qk_mac,
        "pv_mac": pv_mac,
        "q_bytes": q_bytes,
        "out_bytes": out_bytes,
        "kv_valid_bytes": kv_bytes,
        "page_counts": active_page_counts,
        "pages": active_pages,
        "page_table_bytes": block_table_bytes,
        "key_page_reads": active_pages,
        "value_page_reads": active_pages,
        "lse_bytes": 0 if not return_lse else q_total * query_heads * LSE_ELEMENT_BYTES,
        "state_writes": 0,
    }
    plan: _PagedFiaPlan = {
        "schema": PAGED_FIA_PLAN_SCHEMA,
        "kind": "paged_fia",
        "phase": phase,
        "geometry": {
            "batch": len(request_rows),
            "query_heads": query_heads,
            "kv_heads": kv_heads,
            "head_dim": head_dim,
            "v_head_dim": v_dim,
            "window": win,
            "group": query_heads // kv_heads,
            "hq_equals_hkv": query_heads == kv_heads,
            "page_size": page_size,
            "max_pages": max_pages,
            "page_counts": page_counts,
        },
        "layouts": {"query": "TND", "key": "PA_BBND", "value": "PA_BBND",
                    "output": "TND"},
        "ports": ports,
        "work": work,
        "abi": {
            "namespace": "torch",
            "entry": PAGED_FIA_ENTRY,
            "aclnn_symbol": None,
            "source_state": "unresolved",
            "binary_identity": "unresolved",
            "basis": "ordinary_paged_fia_no_d256_ifa_no_mla_no_broadcast",
        },
        "execution": {
            "program": "StagedGQADecode",
            "builder": "StagedGQADecode.build",
            "recipe": "staged_gqa_decode",
            "phase": phase,
            "owner": "family_attention_ifa",
        },
        "state": {"read_only_kv": True, "writes": (),
                  "lse_materialized": bool(return_lse)},
        "output_prepare": output_prepare,
        "limits": {"d256_specialized_ifa": False, "mla": False, "sfa": False,
                   "multiquery_broadcast": False},
    }
    return plan


LSE_ELEMENT_BYTES = 4


_PAGE_TABLE_BYTES = 4


_DTYPE_CANONICAL = {
    "bfloat16": "bf16", "float16": "fp16", "float32": "fp32",
    "fp8": "fp8_e4m3", "fp4": "fp4_e2m1",
    "mxfp8": "fp8_e4m3", "qk_mxfp8_dynamic_v_mxfp8_per_channel": "fp8_e4m3",
}


PAGED_FIA_PLAN_SCHEMA = "mindie-sim/paged-fia-native-plan/1"


PAGED_FIA_ENTRY = "torch_npu.npu_fused_infer_attention_score"


def noncausal_window_pairs_and_span(
    q: int, context: int, kv: int, window: int,
) -> tuple[int, int, int]:
    """O(1) symmetric band ``(W-1, W-1)`` pairs and union ``[lo, hi)`` for noncausal SWA.

    Mirrors ``vllm_ascend/attention/attention_v1.py:679-686`` where each query at
    position ``p`` attends to ``[max(0, p - (W - 1)), min(kv, p + W))``.
    """
    if q <= 0 or kv <= 0:
        return 0, 0, 0
    if window <= 0:
        return q * kv, 0, kv
    radius = window - 1
    p0 = max(0, int(context))
    p1 = p0 + q - 1
    u_lo = max(0, p0 - radius)
    u_hi = min(kv, p1 + radius + 1)
    if u_hi <= u_lo:
        return 0, 0, 0
    # sum_{p=p0}^{p1} min(kv, p + radius + 1) - sum_{p=p0}^{p1} max(0, p - radius)
    x0 = p0 + radius + 1
    x1 = p1 + radius + 1
    if x0 <= kv:
        n_lin = min(x1, kv) - x0 + 1
        sum_hi = n_lin * (2 * x0 + n_lin - 1) // 2 + (q - n_lin) * kv
    else:
        sum_hi = q * kv
    y0 = p0 - radius
    y1 = p1 - radius
    if y1 <= 0:
        sum_lo = 0
    else:
        s_start = max(0, y0)
        count = y1 - s_start + 1
        sum_lo = count * (s_start + y1) // 2
    return max(0, sum_hi - sum_lo), u_lo, u_hi
