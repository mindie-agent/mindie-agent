# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""One complete quantized lightning-indexer invocation.

[Role] Keep QK, weighted head reduction and top-k on one common-engine kernel.
[Invariants] Query/key quantization, rotary transforms, scale producers and host
  metadata remain caller dependencies. The source performs INT8 QK followed by
  FP16 head reduction; per-head scores remain on chip. A resource envelope does
  not identify the captured tiling, owner split, cache residency or binary.
[Timeouts & Locks] O(requests) integer sums; no I/O or locks.
[Side-Effect Policy] Append one operator to the caller-owned builder only.
"""
from bisect import bisect_right
from dataclasses import replace
import math
from typing import Literal

from mindie_agent.sim.catalog.attention_common import _floor_sum
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.prediction.mechanism import OperatorPlan, PlannedRecipe, Work
from mindie_agent.sim.prediction.operators.vector.mixed_core import split_reads
from mindie_agent.sim.prediction.program import KernelProgram, ParallelProgram, Stage
from .sparse_indexer_pipeline import (
    INDEXER_WAVE_ROWS, QUANT_LEDGER, Arch35QuantIndexerRecipe,
    arch35_indexer_work, indexer_waves, key_blocks, wave_key_ranges_from_spans,
)


FP32_SCALE_WEIGHT_BYTES = 4
FP32_SCORE_BYTES = 4
HEAD_REDUCTION_CUBE_TILE_ROWS = 16
INDEX_ELEMENT_BYTES = 4
QUANT_WEIGHT_OPS_PER_HEAD = 17
MS_PER_SECOND = 1000.0
NS_TO_MS = 1e-6


def _primitive_p50(context, primitive_id: str, metric: str) -> float | None:
    table = getattr(context, "primitive_table", None)
    if table is None or primitive_id not in getattr(table, "primitives", ()):
        return None
    band = table.cell(primitive_id).metrics.get(metric)
    if band is None or band.p50 is None or float(band.p50) <= 0.0:
        return None
    return float(band.p50)


def _with_p10_sort_cap(context, aiv_units: int):
    p10_per_aiv = _primitive_p50(context, "P10_sort_topk", "sort_elems_per_s_per_aiv")
    vec_name = getattr(context, "resource_names", {}).get("vector")
    if p10_per_aiv is None or p10_per_aiv <= 0.0 or not vec_name:
        return context
    cap_ops_per_ms = (p10_per_aiv * float(max(1, aiv_units))) / MS_PER_SECOND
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
    return (fixpipe_ns + sync_ns) * NS_TO_MS


TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"
IMPLEMENTATION = "cann_quant_lightning_indexer_v2_complete"
RECIPE = "quant_lightning_indexer_v2"
#: CANN 9.2.1 arch35 FP8 `quant_mode=1` lowering of the same operator family.
ARCH35_IMPLEMENTATION = "aclnn_quant_lightning_indexer_v2_arch35"
ARCH35_RECIPE = "aclnn_quant_lightning_indexer_v2_arch35"
ARCH35_INDEX_DTYPE = "fp8_e4m3"
ARCH35_SCALE_DTYPE = "fp32"
ARCH35_HEAD_COUNT_MAX = 64
ARCH35_TOPK_MAX = 8192
ARCH35_COMPRESSION_MAX = 128
FP32_BYTES = 4
INT32_BYTES = 4
SOURCE = {
    "repository": "ops-transformer",
    "revision": "a3925fd49cd256ad478d2faf983bf2961b8ae2c8",
    "cube": {
        "path": "attention/quant_lightning_indexer_v2/op_kernel/arch22/quant_lightning_indexer_v2_service_cube_arch22.h",
        "sha256": "87a50714932a4e8e7bd65a230c7bb32476456ac4aaa029e63c1f660244b9c4a6",
        "lines": [492, 577],
    },
    "vector": {
        "path": "attention/quant_lightning_indexer_v2/op_kernel/arch22/quant_lightning_indexer_v2_service_vector_arch22.h",
        "sha256": "d2ba785ac291998012c3b33671d708ad184970bd5ff896f79aa74dc319ae2906",
        "lines": [271, 420],
    },
    # Local matching operator checkout used for the review: its arch22 cube and
    # vector hashes equal the two entries above.  The host tiler, not a sampled
    # shape table, supplies the named implementation's legal domain.
    "host_tiler": {
        "path": "csrc/attention/quant_lightning_indexer_v2/op_host/quant_lightning_indexer_v2_tiling.cpp",
        "sha256": "c87c4e5ffd04802bf22f54d09131f9d54f8017b706854b936cfdc144748f33ec",
        "lines": [339, 355, 928, 955],
        "scope": ("local matching arch22 checkout whose cube/vector hashes equal "
                  "the SOURCE entries above; not a captured binary identity"),
    },
    "capture_binary_identity": "not_established",
}
SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="cann/ops-transformer",
        revision=SOURCE["revision"],
        relative_path=SOURCE["cube"]["path"],
        source_sha256=SOURCE["cube"]["sha256"],
    ),
    SourceRef(
        repository="cann/ops-transformer",
        revision=SOURCE["revision"],
        relative_path=SOURCE["vector"]["path"],
        source_sha256=SOURCE["vector"]["sha256"],
    ),
    SourceRef(
        repository="cann/ops-transformer",
        revision="2d3f4f6db0231ac2e9e487cf62e94f6e173eb946",
        relative_path="attention/quant_lightning_indexer_v2/op_kernel/arch35/quant_lightning_indexer_v2_kernel_arch35.h",
        source_sha256="37b78aab1ddb5eb0139e8a8c710610bbbccdc32359c4352ec302057153ed8945",
    ),
)


def recipes():
    return {RECIPE: PlannedRecipe(_build),
            ARCH35_RECIPE: PlannedRecipe(_build_arch35)}


def _slice_span_geometry(spans, start: int, stop: int):
    """Slice contiguous query rows ``[start, stop)`` from ``(q, context, kv_len)`` spans."""
    sliced = []
    pos = 0
    for q_i, ctx_i, kv_i in spans:
        end = pos + q_i
        lo, hi = max(pos, start), min(end, stop)
        if hi > lo:
            sliced.append((hi - lo, ctx_i + (lo - pos), kv_i))
        pos = end
    return tuple(sliced)


def _span_metrics(spans, ratio: int, topk: int, *, noncausal: bool = False):
    """Return ``(pairs, visible_rows, sentinel_fills, topk_comparisons)`` for spans."""
    pairs = visible_rows = sentinel_fills = 0
    for q_i, ctx_i, kv_i in spans:
        if q_i <= 0:
            continue
        if noncausal:
            k_vis = max(0, kv_i) // ratio
            pairs += q_i * k_vis
            if k_vis > 0:
                visible_rows += q_i
            sentinel_fills += q_i * max(0, topk - k_vis)
        else:
            pairs += _floor_sum(q_i, ratio, 1, ctx_i + 1)
            visible_rows += max(0, q_i - max(0, ratio - ctx_i - 1))
            short = max(0, min(q_i, topk * ratio - (ctx_i + 1)))
            if short:
                sentinel_fills += short * topk - _floor_sum(short, ratio, 1, ctx_i + 1)
    return pairs, visible_rows, sentinel_fills, _selection_comparisons(pairs, topk, visible_rows)


def _balanced_owner_bounds(spans, query_rows: int, active_owners: int, ratio: int, *, noncausal: bool):
    """Partition ``[0, query_rows)`` across ``active_owners`` minimizing peak owner QK cost."""
    if query_rows <= active_owners:
        return tuple((i, i + 1) for i in range(query_rows))
    ends = [0]
    cum_cost = [0]
    for q_i, ctx_i, kv_i in spans:
        ends.append(ends[-1] + q_i)
        span_pairs = q_i * (max(0, kv_i) // ratio) if noncausal else _floor_sum(q_i, ratio, 1, ctx_i + 1)
        cum_cost.append(cum_cost[-1] + span_pairs + q_i)

    def prefix_cost(row: int) -> int:
        if row <= 0:
            return 0
        if row >= query_rows:
            return cum_cost[-1]
        idx = bisect_right(ends, row) - 1
        local = row - ends[idx]
        if local == 0:
            return cum_cost[idx]
        _, ctx_i, kv_i = spans[idx]
        part = local * (max(0, kv_i) // ratio) if noncausal else _floor_sum(local, ratio, 1, ctx_i + 1)
        return cum_cost[idx] + part + local

    def max_end_within(pos: int, limit: int, cap: int) -> int:
        base = prefix_cost(pos)
        lo_i, hi_i = pos + 1, limit
        while lo_i < hi_i:
            mid = (lo_i + hi_i + 1) // 2
            if prefix_cost(mid) - base <= cap:
                lo_i = mid
            else:
                hi_i = mid - 1
        return lo_i

    def feasible(cap: int) -> bool:
        pos = 0
        for _ in range(active_owners):
            if pos >= query_rows:
                return True
            if prefix_cost(pos + 1) - prefix_cost(pos) > cap:
                return False
            pos = max_end_within(pos, query_rows, cap)
        return pos >= query_rows

    lo_cap, hi_cap = 1, cum_cost[-1]
    while lo_cap < hi_cap:
        mid_cap = (lo_cap + hi_cap) // 2
        if feasible(mid_cap):
            hi_cap = mid_cap
        else:
            lo_cap = mid_cap + 1

    bounds = []
    pos = 0
    for owner in range(active_owners):
        rem = active_owners - owner
        end = query_rows if rem == 1 else max_end_within(pos, query_rows - (rem - 1), lo_cap)
        bounds.append((pos, end))
        pos = end
    return tuple(bounds)


def _owner_work_slices(op, ledger, query_rows: int, active_owners: int):
    """Derive exact per-owner ``(rows, pairs, visible_rows, topk_vec_raw)`` slices."""
    if active_owners <= 0 or query_rows <= 0:
        return ()
    raw_spans = ledger.get("span_geometry")
    native_view = dict(op.metadata).get("native_tensor_view") or {}
    if raw_spans is not None:
        spans = tuple((int(q_i), int(c_i), int(kv_i)) for q_i, c_i, kv_i in raw_spans)
        ratio = max(1, int(ledger.get("compress_ratio") or native_view.get("compression_ratio") or 1))
        noncausal = bool(ledger.get("noncausal", False))
        topk = int(ledger.get("index_topk") or (native_view.get("output_shape") or (0,))[-1] or 0)
    elif ledger.get("sequence_partition"):
        spans = tuple((int(q_i), int(c_i), int(q_i) + int(c_i)) for q_i, c_i in ledger["sequence_partition"])
        ratio = max(1, int(native_view.get("compression_ratio") or 1))
        noncausal = bool(ledger.get("noncausal", False))
        out_shape = native_view.get("output_shape") or ()
        topk = int(out_shape[-1]) if out_shape else 0
    else:
        spans = ()
        ratio, noncausal, topk = 1, False, 0
    use_spans = bool(spans) and sum(q_i for q_i, _, _ in spans) == query_rows and topk > 0
    if use_spans:
        bounds = _balanced_owner_bounds(spans, query_rows, active_owners, ratio, noncausal=noncausal)
        slices = []
        for start, end in bounds:
            sub = _slice_span_geometry(spans, start, end)
            o_pairs, o_vis, o_sent, o_cmp = _span_metrics(sub, ratio, topk, noncausal=noncausal)
            slices.append((end - start, float(o_pairs), float(o_vis), float(o_cmp + o_sent + 2.0 * o_pairs)))
        return tuple(slices)
    base_rows, rem_rows = divmod(query_rows, active_owners)
    slices = []
    for owner in range(active_owners):
        my_rows = base_rows + (1 if owner < rem_rows else 0)
        share = float(my_rows) / float(query_rows)
        slices.append((my_rows, share, share, share))
    return tuple(slices)


def _build(op, geometry):
    """[Cohesive-Pipeline] Build per-owner INT8 QK, FP16 head-reduce, and TopK program."""
    ledger = dict(op.metadata)["quant_indexer_work"]
    aic_read = float(ledger["aic_read_bytes"])
    aiv_read = float(ledger["aiv_read_bytes"])
    work = split_reads(Work(dict(op.matrix_flops), {
        "hbm": op.hbm_bytes,
        "mte1": ledger["mte1_bytes"],
        "mte2": aic_read + aiv_read,
        "mte3": op.mte3_bytes,
        "vector": op.vector_ops, "fixpipe": ledger["fixpipe_bytes"],
    }), aic_read, geometry.resource_units)
    query_rows = max(0, int(ledger.get("query_rows", 0)))
    aic_units = max(1, int(getattr(geometry, "compute_units", 0) or 1))
    active_owners = min(aic_units, query_rows) if query_rows > 0 else 0

    weight_ws = float(ledger.get("weight_workspace_read_write_bytes", 0.0)) / 2.0
    score_ws = float(ledger.get("reduced_score_workspace_read_write_bytes", 0.0)) / 2.0
    scale_w_read = max(0.0, aiv_read - score_ws)
    score_aiv_read = max(0.0, aiv_read - scale_w_read)
    mte1_total = float(ledger["mte1_bytes"])
    qk_mte1 = min(mte1_total, float(ledger.get("query_bytes", 0.0)) + float(ledger.get("key_bytes", 0.0)))
    reduce_mte1 = max(0.0, mte1_total - qk_mte1)
    fixpipe_total = float(ledger["fixpipe_bytes"])
    reduce_fixpipe = min(fixpipe_total, score_ws)
    qk_fixpipe = max(0.0, fixpipe_total - reduce_fixpipe)
    mte3_total = float(op.mte3_bytes)
    reduce_mte3 = min(mte3_total, weight_ws)
    topk_mte3 = max(0.0, mte3_total - reduce_mte3)
    hbm_total = float(op.hbm_bytes)
    load_hbm = min(hbm_total, aic_read + scale_w_read)
    rem_hbm = max(0.0, hbm_total - load_hbm)
    reduce_hbm = min(rem_hbm, reduce_mte3 + reduce_fixpipe)
    topk_hbm = max(0.0, rem_hbm - reduce_hbm)
    vec_total = float(op.vector_ops)
    topk_vec = min(
        vec_total,
        float(ledger.get("topk_comparisons", 0.0))
        + float(ledger.get("sentinel_fill_elements", 0.0))
        + 2.0 * float(ledger.get("query_key_pairs", 0.0)),
    )
    reduce_vec = max(0.0, vec_total - topk_vec)
    matrix_map = dict(op.matrix_flops)
    int8_flops = float(matrix_map.get("int8", 0.0))
    fp16_flops = float(matrix_map.get("fp16", 0.0))

    # Split mixed-dependency totals into visible-row vs pair components for exact conservation.
    q_bytes_total = float(ledger.get("query_bytes", 0.0))
    aic_vis_total = min(aic_read, q_bytes_total + weight_ws)
    aic_pair_total = max(0.0, aic_read - aic_vis_total)
    key_scale_total = min(scale_w_read, 2.0 * float(ledger.get("query_key_pairs", 0.0)))
    q_scale_w_total = max(0.0, scale_w_read - key_scale_total)
    qk_mte1_vis = min(qk_mte1, q_bytes_total)
    qk_mte1_pair = max(0.0, qk_mte1 - qk_mte1_vis)
    red_mte1_vis = min(reduce_mte1, weight_ws)
    red_mte1_pair = max(0.0, reduce_mte1 - red_mte1_vis)
    owner_slices = _owner_work_slices(op, ledger, query_rows, active_owners)
    total_slice_pairs = sum(s[1] for s in owner_slices)
    total_slice_vis = sum(s[2] for s in owner_slices)
    total_slice_topk = sum(s[3] for s in owner_slices)

    def program(context):
        if active_owners <= 0:
            return KernelProgram((Stage("empty_quant_indexer", keep_empty=True),))
        has_split_mte2 = ("mte2_aic" in context.resource_names and "mte2_aiv" in context.resource_names)
        read_roles = ("mte2_aic", "mte2_aiv") if has_split_mte2 else ("mte2",)
        owned_roles = ("cube", "mte1", "fixpipe", "vector", "mte3", *read_roles)
        load_denom = aic_read + scale_w_read
        reduce_denom = reduce_mte3 + reduce_fixpipe
        topk_denom = score_aiv_read + topk_mte3
        aiv_units = max(1, int(
            getattr(context, "resource_units", {}).get("vector", 2 * aic_units)
        ))
        sort_selected = float(ledger.get("topk_comparisons", 0.0)) > 0.0
        topk_ctx = _with_p10_sort_cap(context, aiv_units) if sort_selected else context
        handoff_ms = _aic_aiv_handoff_ms(context)
        owner_programs = []
        for owner, (my_rows, s_pairs, s_vis, s_topk) in enumerate(owner_slices):
            row_share = float(my_rows) / float(query_rows)
            pair_share = (s_pairs / total_slice_pairs) if total_slice_pairs > 0.0 else 0.0
            vis_share = (s_vis / total_slice_vis) if total_slice_vis > 0.0 else 0.0
            topk_share = (s_topk / total_slice_topk) if total_slice_topk > 0.0 else row_share
            o_aic_read = aic_vis_total * vis_share + aic_pair_total * pair_share
            o_scale_w = q_scale_w_total * vis_share + key_scale_total * pair_share
            o_score_read = score_aiv_read * pair_share
            o_qk_mte1 = qk_mte1_vis * vis_share + qk_mte1_pair * pair_share
            o_red_mte1 = red_mte1_vis * vis_share + red_mte1_pair * pair_share
            o_qk_fixpipe = qk_fixpipe * pair_share
            o_red_fixpipe = reduce_fixpipe * pair_share
            o_red_mte3 = reduce_mte3 * vis_share
            o_topk_mte3 = topk_mte3 * row_share
            o_load_hbm = load_hbm * ((o_aic_read + o_scale_w) / load_denom) if load_denom > 0.0 else load_hbm * row_share
            o_red_hbm = reduce_hbm * ((o_red_mte3 + o_red_fixpipe) / reduce_denom) if reduce_denom > 0.0 else reduce_hbm * row_share
            o_topk_hbm = topk_hbm * ((o_score_read + o_topk_mte3) / topk_denom) if topk_denom > 0.0 else topk_hbm * row_share
            placement = context.owned(owner, aic_units, owned_roles)
            load_res = {"hbm": o_load_hbm}
            if has_split_mte2:
                load_res["mte2_aic"] = o_aic_read
                load_res["mte2_aiv"] = o_scale_w
            else:
                load_res["mte2"] = o_aic_read + o_scale_w
            topk_res = {
                "hbm": o_topk_hbm,
                "mte3": o_topk_mte3,
                "vector": topk_vec * topk_share,
                ("mte2_aiv" if has_split_mte2 else "mte2"): o_score_read,
            }
            o_int8 = int8_flops * pair_share
            o_fp16 = fp16_flops * pair_share
            o_handoff_ms = handoff_ms if (o_int8 > 0.0 or o_fp16 > 0.0) else 0.0
            topk_bound = topk_ctx.bind(Work(resources=topk_res))
            vec_name = context.resource_names.get("vector")
            placed_aivs = len(placement.get(vec_name, ())) if vec_name else 1
            topk_share_map = {vec_name: float(max(1, placed_aivs)) / float(aiv_units)} if vec_name else None
            owner_programs.append(KernelProgram((
                Stage("load_inputs", context.bind(Work(resources=load_res)), placement=placement),
                Stage("qk_int8_cube", context.bind(Work(
                    {"int8": o_int8} if o_int8 else {},
                    {"mte1": o_qk_mte1, "fixpipe": o_qk_fixpipe},
                )), after=("load_inputs",), placement=placement),
                Stage("head_reduce_fp16", context.bind(Work(
                    {"fp16": o_fp16} if o_fp16 else {},
                    {"mte1": o_red_mte1, "fixpipe": o_red_fixpipe,
                     "mte3": o_red_mte3, "hbm": o_red_hbm,
                     "vector": reduce_vec * vis_share},
                )), after=("qk_int8_cube",), latency=o_handoff_ms, placement=placement),
                Stage("topk_select", topk_bound,
                      after=("head_reduce_fp16",), placement=placement,
                      caps=topk_ctx.stage_caps_for(topk_bound, share=topk_share_map)),
            )))
        return ParallelProgram(tuple(owner_programs))

    return OperatorPlan(work, program, {
        "execution_abstraction": "tiled_cube_vector_service_pipeline",
        "active_aic_owners": active_owners,
        "sort_selected": float(ledger.get("topk_comparisons", 0.0)) > 0.0,
        "native_dispatch_reconstructed": False,
        "cross_owner_topk_traffic": "not_selected_without_owner_metadata",
    })


def _owned_spans(view):
    """Owned query spans. Empty ``query_ranges`` is the whole local query."""
    ranges = view.query_ranges
    if not ranges:
        return ((0, view.q_len),)
    return tuple((start, end) for start, end in ranges if end > start)


# Declared native arch22 implementation domain (the SOURCE cube/vector files
# are arch22).  These are the host tiler's actual gates, not a sampled tuple:
# N1/N2 = 64, head dim 128, sparse_count <= 2048, cmp_ratio <= 128 and a power
# of two.
NATIVE_HEAD_DIM = 128
NATIVE_HEAD_COUNT = 64
NATIVE_TOPK_MAX = 2048
NATIVE_COMPRESSION_MAX = 128
NATIVE_BLOCK_ROWS_FACTOR = 16
NATIVE_BLOCK_ROWS_MAX = 1024


def _check_representation(plan, quant, parallel):
    """Validate the representation and single-call boundary shared by both paths."""
    if (parallel.cp != 1 or parallel.pcp < 1 or plan.candidate_filter
            or plan.index_kpool != 1
            or quant.index_dtype != "int8" or quant.index_scale_dtype != "fp16"):
        raise ModelingError("quant_lightning_indexer_v2_complete_domain_mismatch")
    for value in (plan.index_heads, plan.index_dim,
                  plan.index_topk, plan.compress_ratio):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ModelingError("quant_lightning_indexer_v2_complete_domain_mismatch")


def _check_domain(plan, quant, parallel, block_size=None):
    """Validate the selected arch22 native implementation's legal domain.

    The generic analytic path remains available for other legal geometry; this
    check only guards the named ``VllmAscendQuantLightningIndexerV2`` selection.
    """
    _check_representation(plan, quant, parallel)
    if (plan.index_dim != NATIVE_HEAD_DIM
            or plan.index_heads != NATIVE_HEAD_COUNT
            or plan.index_topk > NATIVE_TOPK_MAX
            or plan.compress_ratio > NATIVE_COMPRESSION_MAX
            or (plan.compress_ratio & (plan.compress_ratio - 1))):
        raise ModelingError("quant_lightning_indexer_v2_complete_domain_mismatch")
    if block_size is not None:
        if (type(block_size) is not int or block_size <= 0
                or block_size % NATIVE_BLOCK_ROWS_FACTOR
                or block_size > NATIVE_BLOCK_ROWS_MAX):
            raise ModelingError("quant_lightning_indexer_v2_complete_domain_mismatch")


def _visible_rows(spans, ratio):
    """Rows with at least one visible compressed key (spans are (q, context))."""
    return sum(max(0, q - max(0, ratio - c - 1)) for q, c in spans)


def _selection_comparisons(pairs, topk, visible_rows):
    """TopK selection work; Top1 is a maximum reduction, not zero work."""
    if topk == 1:
        return max(0, pairs - visible_rows)
    return pairs * math.log2(topk)


ARCH35_PRESET = "npu_arch_3510"


def _rle_encode(values):
    runs = []
    for value in values:
        if runs and runs[-1][1] == value:
            runs[-1] = (runs[-1][0] + 1, value)
        else:
            runs.append((1, value))
    return tuple(runs)


def _wave_key_ranges_from_spans(request_spans, wave_rows):
    """Derive per-wave distinct interval fragments for an explicit core count."""
    return wave_key_ranges_from_spans(request_spans, wave_rows)


def _build_arch35(op, geometry):
    """arch35 FP8 (`quant_mode=1`) block pipeline over active AIC owners."""
    compute_arch = getattr(geometry, "compute_arch", None) or getattr(
        getattr(geometry, "datapath", None), "compute_arch", None
    )
    preset = str(getattr(compute_arch, "preset", "") or getattr(compute_arch, "arch_id", "") or "")
    if preset != ARCH35_PRESET:
        raise ModelingError("quant_lightning_indexer_v2_arch35_requires_arch35")
    raw_meta = dict(op.metadata)
    ledger = dict(raw_meta[QUANT_LEDGER])
    stream_owners = getattr(geometry, "stream_owners", None)
    stream_aics = 0
    if stream_owners is not None:
        aic_limit = getattr(stream_owners, "aic_limit", None)
        aic_ids = getattr(stream_owners, "aic", ()) or getattr(stream_owners, "pool_aic", ())
        if aic_limit is not None and int(aic_limit) > 0:
            stream_aics = int(aic_limit)
        elif aic_ids:
            stream_aics = len(aic_ids)
    wave_rows = max(1, int(
        stream_aics
        or getattr(geometry, "compute_units", 0)
        or ledger.get("wave_rows", INDEXER_WAVE_ROWS)
        or INDEXER_WAVE_ROWS
    ))
    query_rows = int(ledger.get("query_rows", 0) or 0)
    waves = (query_rows + wave_rows - 1) // wave_rows if query_rows > 0 else 0
    if (wave_rows != int(ledger.get("wave_rows", INDEXER_WAVE_ROWS) or INDEXER_WAVE_ROWS)
            or waves != int(ledger.get("waves", 0) or 0)):
        ledger["wave_rows"] = wave_rows
        ledger["waves"] = waves
        if "request_key_spans" in ledger:
            ledger["wave_key_ranges"] = _wave_key_ranges_from_spans(
                ledger["request_key_spans"], wave_rows)
        else:
            ledger.pop("wave_key_ranges", None)
        raw_meta[QUANT_LEDGER] = ledger
        op = replace(op, metadata=tuple(raw_meta.items()))
    bound_geometry = replace(geometry, compute_units=wave_rows) if stream_aics > 0 else geometry
    plan = Arch35QuantIndexerRecipe().build(op, bound_geometry)

    def _bound_lower(context):
        return plan.program(replace(context, op=op))

    metadata = {
        "execution_abstraction": "owner_wave_block_pipeline",
        "native_dispatch_reconstructed": False,
        "cross_owner_topk_traffic": "per_token_rolling_merge_declared",
        "wave_rows": wave_rows,
        "waves": waves,
        "key_blocks": ledger["blocks"],
        "owner_schedule": plan.metadata.get("owner_schedule"),
    }
    return OperatorPlan(plan.work, _bound_lower, metadata=metadata)


def _check_arch35_domain(plan, quant, parallel, keys, tokens=1):
    if (parallel.cp != 1 or parallel.pcp < 1 or plan.candidate_filter
            or plan.index_kpool != 1
            or quant.index_dtype != ARCH35_INDEX_DTYPE
            or quant.index_scale_dtype != ARCH35_SCALE_DTYPE):
        raise ModelingError("quant_lightning_indexer_v2_arch35_domain_mismatch")
    if (plan.index_heads < 1
            or plan.index_heads > ARCH35_HEAD_COUNT_MAX
            or plan.index_dim != NATIVE_HEAD_DIM
            or plan.index_topk < 1
            or plan.index_topk > ARCH35_TOPK_MAX
            or plan.compress_ratio < 1
            or plan.compress_ratio > ARCH35_COMPRESSION_MAX):
        raise ModelingError("quant_lightning_indexer_v2_arch35_domain_mismatch")
    if keys < 0 or tokens < 1:
        raise ModelingError("quant_lightning_indexer_v2_arch35_domain_mismatch")


def _view_owned_ranges(view):
    """Owned query offsets; empty ``query_ranges`` is the whole local query."""
    ranges = tuple((int(start), int(end))
                   for start, end in (getattr(view, "query_ranges", ()) or ())
                   if int(end) > int(start))
    return ranges or ((0, max(0, int(getattr(view, "q_len", 0) or 0))),)


def _view_row_keys(view, ratio, noncausal=False):
    """Completed compressed keys visible to every owned query row."""
    context = max(0, int(getattr(view, "context", 0) or 0))
    rows = []
    for start, end in _view_owned_ranges(view):
        for offset in range(start, end):
            visible = (max(0, int(getattr(view, "kv_len", 0) or 0))
                       if noncausal else context + offset + 1)
            rows.append(max(0, visible) if ratio <= 1
                        else max(0, visible) // ratio)
    return tuple(rows)


def _view_completed_keys(view, ratio):
    """Largest completed key count any owned query row of this view sees."""
    return max(_view_row_keys(view, ratio), default=0)


def _candidate_keys(views, ratio, maxima=None):
    """Completed keys of the arch35 scan and of its physical cache payload.

    The scan walks the largest populated cache in one owner wave; the payload
    is every distinct cache row. Each private request owns its own rows, so
    two requests with 1,024 keys each fetch 2,048 rows, not the larger of the
    two. Requests naming the same shared prefix key read one physical union.
    """
    shared: dict[str, int] = {}
    private = 0
    largest = 0
    for index, view in enumerate(views):
        keys = (int(maxima[index]) if maxima is not None
                else _view_completed_keys(view, ratio))
        largest = max(largest, keys)
        context = max(0, int(getattr(view, "context", 0) or 0))
        prefix = max(0, min(int(getattr(view, "prefix_tokens", 0) or 0), context))
        token = str(getattr(view, "prefix_cache_key", "") or "")
        if prefix and token:
            shared_keys = min(keys, prefix if ratio <= 1 else (prefix // ratio))
            shared[token] = max(shared.get(token, 0), shared_keys)
            private += max(0, keys - shared_keys)
        else:
            private += keys
    payload = sum(shared.values()) + private
    scan = max(largest, max(shared.values(), default=0))
    return scan, payload


def _request_key_spans(row_sets, views, ratio, shared):
    """Compact per-request (rle_row_keys, prefix_extent, prefix_key) spans."""
    spans = []
    for values, view in zip(row_sets, views):
        key = view.prefix_cache_key if shared else ""
        extent = min(view.prefix_tokens, view.context) // max(1, ratio) if key else 0
        spans.append((_rle_encode(values), extent, key))
    return tuple(spans)


def declare_arch35(builder, *, deps, views, plan, quant, parallel,
                   block_size=None, prefix_cache_mode="private"):
    """Declare the CANN 9.2.1 arch35 FP8 (`quant_mode=1`) indexer planner.

    `W_T = ceil(T / C_AIC)` owners each walk `ceil(K / 1024)` valid key blocks:
    one FP8 Cube dot of `2 * H * 128 * valid_keys`, then the `H`-independent
    rolling per-token AIV TopK merge of that block. Only the final INT32 token
    indices reach GM; the score plane stays on chip.
    """
    del block_size
    ratio = plan.compress_ratio
    noncausal = bool(getattr(plan, "noncausal_attention", False))
    row_sets = tuple(_view_row_keys(v, ratio, noncausal) for v in views)
    row_completed = tuple(n for values in row_sets for n in values)
    view_max = tuple(max(values, default=0) for values in row_sets)
    shared = prefix_cache_mode == "shared"
    keys = max(view_max, default=0)
    payload_keys = _candidate_keys(views, ratio, view_max)[1] if shared else sum(view_max)
    request_spans = _request_key_spans(row_sets, views, ratio, shared)
    wave_ranges = _wave_key_ranges_from_spans(request_spans, INDEXER_WAVE_ROWS)
    tokens = len(row_completed)
    _check_arch35_domain(plan, quant, parallel, keys, tokens)
    heads, width = plan.index_heads, plan.index_dim
    width = width if isinstance(width, int) and width > 0 else NATIVE_HEAD_DIM
    from mindie_agent.sim.catalog.cache_format import CacheFormat, cache_format
    declared = dict(builder.model.metadata).get("cache_representations", {})
    if "index_k" in declared and cache_format(builder.model, "index_k") != CacheFormat(
            ARCH35_INDEX_DTYPE, width, ARCH35_SCALE_DTYPE):
        raise ModelingError("quant_lightning_indexer_v2_arch35_domain_mismatch")
    key_row_bytes = width + FP32_BYTES
    blocks = key_blocks(keys) if keys > 0 else 0
    keys_padded = blocks * 1024
    runs = _rle_encode(row_completed)
    ledger = {
        "query_rows": int(tokens), "wave_rows": INDEXER_WAVE_ROWS,
        "waves": indexer_waves(tokens), "blocks": blocks,
        "heads": heads, "width": width, "keys": keys_padded,
        "keys_padded": keys_padded,
        "completed_keys": keys, "payload_keys": payload_keys,
        "row_completed_keys": runs,
        "key_row_bytes": key_row_bytes, "wave_key_ranges": wave_ranges,
        "request_key_spans": request_spans,
        "output_bytes": float(tokens) * plan.index_topk * INT32_BYTES,
    }
    # Hardware-independent compulsory lower bound (single wave over all rows)
    # guarantees OpSpec floor <= physical plan for every active AIC count.
    floor_wave_rows = max(1, int(tokens))
    floor_ledger = {
        **ledger,
        "wave_rows": floor_wave_rows,
        "waves": 1 if tokens else 0,
        "wave_key_ranges": _wave_key_ranges_from_spans(request_spans, floor_wave_rows),
    }
    work = arch35_indexer_work(floor_ledger)
    result = builder.work(ARCH35_RECIPE, deps, (tokens, heads, width),
        family="indexer", dtype=ARCH35_INDEX_DTYPE,
        metadata=((QUANT_LEDGER, ledger),
                  ("native_source", {
                      "repository": "ops-transformer", "revision": "2d3f4f6db0231ac2e9e487cf62e94f6e173eb946",
                      "relative_path": ("attention/quant_lightning_indexer_v2/op_kernel/arch35/"
                                        "quant_lightning_indexer_v2_kernel_arch35.h"),
                      "source_sha256": "37b78aab1ddb5eb0139e8a8c710610bbbccdc32359c4352ec302057153ed8945"}),
                  ("native_tensor_view", {
                      "kind": "aclnn_quant_lightning_indexer_v2_arch35",
                      "query_shape": (tokens, heads, width), "query_dtype": ARCH35_INDEX_DTYPE,
                      "cache_dtype": ARCH35_INDEX_DTYPE,
                      "cache_head_shape": (1, width), "scale_dtype": ARCH35_SCALE_DTYPE,
                      "output_shape": (tokens, 1, plan.index_topk), "output_dtype": "int32",
                      "layout": "ND", "quant_mode": 1, "compression_ratio": ratio,
                      "visible_keys": keys}),
                  ("native_implementation", {
                      "native_kind": ARCH35_IMPLEMENTATION,
                      "selection": ARCH35_IMPLEMENTATION,
                      "conditions": {"submitted_kernels": 1, "quant_mode": 1,
                                     "wave_rows": INDEXER_WAVE_ROWS,
                                     "key_blocks": blocks,
                                     "topk_merge_heads_independent": True}})))
    builder.ops[-1] = replace(work.apply(builder.ops[-1]),
                              source_boundary="kernel",
                              coverage="arch35_fp8_wave_block_indexer_program")
    return result


def declare(builder, *, deps, views, plan, quant, parallel, block_size=None,
            prefix_cache_mode="private"):
    """Declare the supported complete boundary without inferring native owners.

    ``block_size`` is the actual KV/index key block size from the runtime. The
    host tiler requires a multiple of 16 in (0, 1024]; T14 must pass it through
    the normal builder option when available. When absent, the domain is not
    silently assumed: the ledger records that the runtime parameter was not
    supplied.
    """
    if quant.index_dtype == ARCH35_INDEX_DTYPE:
        return declare_arch35(builder, deps=deps, views=views, plan=plan,
                              quant=quant, parallel=parallel,
                              block_size=block_size, prefix_cache_mode=prefix_cache_mode)
    _check_domain(plan, quant, parallel, block_size)
    tokens = sum(view.q_len for view in views)
    # Compressed-key counts follow each owned span (causal or noncausal).
    # PCP chunks pass query_ranges; padding and cache allocation do not create index work.
    ratio = plan.compress_ratio
    noncausal = bool(getattr(plan, "noncausal_attention", False))
    spans = tuple((view, start, end) for view in views for start, end in _owned_spans(view))
    span_geometry = tuple((end - start, view.context + start, int(view.kv_len)) for view, start, end in spans)
    heads, width = plan.index_heads, plan.index_dim
    pairs, visible_rows, sentinel_fills, topk_comparisons = _span_metrics(
        span_geometry, ratio, plan.index_topk, noncausal=noncausal,
    )
    # QueryNd2Nz, ProcessVec0 and WeightDmaCopy all execute under the same
    # isFirstS2InnerLoop guard strictly for query rows with >= 1 visible compressed key.
    active_query_rows = visible_rows
    query_bytes = active_query_rows * heads * width
    key_bytes = pairs * width
    scale_weight_bytes = active_query_rows * heads * FP32_SCALE_WEIGHT_BYTES + pairs * 2
    # Source Vec0 broadcasts (weight * query_scale) over the M=16 matrix
    # axis once per active query owner on isFirstS2InnerLoop, and writes/reads
    # that small operand through GM. Only the reduced FP32 score is materialized
    # in GM per pair, not the 64-head INT32 QK result.
    weight_workspace_bytes = active_query_rows * heads * HEAD_REDUCTION_CUBE_TILE_ROWS * 2
    score_workspace_bytes = pairs * FP32_SCORE_BYTES
    output_bytes = tokens * plan.index_topk * INDEX_ELEMENT_BYTES
    aic_read_bytes = query_bytes + key_bytes + weight_workspace_bytes
    aiv_read_bytes = scale_weight_bytes + score_workspace_bytes
    read_bytes = aic_read_bytes + aiv_read_bytes
    mte3_write_bytes = weight_workspace_bytes + output_bytes
    # ProcessQk loads query/key from L1 to L0A/L0B; ProcessWs loads the FP16
    # score tensor (written to L1 by FixpSToL1) and broadcasted FP16 weights.
    mte1_bytes = (aic_read_bytes + 2 * pairs * heads) if pairs else 0
    vector = active_query_rows * heads * QUANT_WEIGHT_OPS_PER_HEAD + pairs * 2 + topk_comparisons + sentinel_fills
    matrix = {"int8": 2 * pairs * heads * width,
              "fp16": 2 * pairs * heads * HEAD_REDUCTION_CUBE_TILE_ROWS}
    ledger = {
        "query_key_pairs": pairs, "query_rows": tokens,
        "sequence_partition": tuple((view.q_len, view.context) for view in views),
        "span_geometry": span_geometry,
        "compress_ratio": ratio,
        "index_topk": plan.index_topk,
        "noncausal": noncausal,
        "qk_int8_flops": matrix["int8"],
        "weighted_head_reduce_fp16_flops": matrix["fp16"],
        "head_reduce_physical_m": HEAD_REDUCTION_CUBE_TILE_ROWS,
        "dequant_relu": "source_fixpipe_before_fp16_head_reduce",
        "fixpipe_bytes": 2 * pairs * heads + FP32_SCORE_BYTES * pairs,
        "mte1_bytes": mte1_bytes,
        "aic_read_bytes": aic_read_bytes, "aiv_read_bytes": aiv_read_bytes,
        "query_bytes": query_bytes, "key_bytes": key_bytes,
        "scale_and_weight_bytes": scale_weight_bytes,
        "weight_workspace_read_write_bytes": 2 * weight_workspace_bytes,
        "reduced_score_workspace_read_write_bytes": 2 * score_workspace_bytes,
        "selection_output_bytes": output_bytes,
        "sentinel_fill_elements": sentinel_fills,
        "topk_comparisons": topk_comparisons,
        "visible_query_rows": visible_rows,
        "native_domain": {"head_dim": NATIVE_HEAD_DIM,
                          "head_count": NATIVE_HEAD_COUNT,
                          "topk_max": NATIVE_TOPK_MAX,
                          "compression_max": NATIVE_COMPRESSION_MAX,
                          "block_rows_factor": NATIVE_BLOCK_ROWS_FACTOR,
                          "block_rows_max": NATIVE_BLOCK_ROWS_MAX},
        "key_block_size": block_size,
        "key_block_size_source": ("runtime" if block_size is not None
                                  else "not_supplied"),
        "traffic_scope": "query_and_key_once_per_query; native_cache_reloads_unresolved",
        "topk_scope": "logical_comparisons; cross_owner_partial_lists_unresolved",
    }
    result = builder.work(RECIPE, deps, (tokens, 1, plan.index_topk),
        flops=sum(matrix.values()), vector=vector,
        read=read_bytes, write=mte3_write_bytes,
        family="indexer", dtype="int8", metadata=(
            ("native_source", SOURCE), ("quant_indexer_work", ledger),
            ("mte1_bytes", mte1_bytes), ("fixpipe_bytes", ledger["fixpipe_bytes"]),
            ("native_tensor_view", {"kind": "quant_lightning_indexer_v2",
                "query_shape": (tokens, heads, width), "query_dtype": "int8",
                "cache_dtype": "int8", "cache_head_shape": (1, width),
                "scale_dtype": "fp16", "weight_dtype": "fp16",
                "output_shape": (tokens, 1, plan.index_topk), "output_dtype": "int32",
                "layout": "ND", "compression_ratio": ratio,
                "key_block_size": block_size}),
            ("native_implementation", {"native_kind": "VllmAscendQuantLightningIndexerV2",
                "selection": IMPLEMENTATION, "conditions": {"submitted_kernels": 1,
                    "source_boundary": "qk_weighted_head_reduce_topk",
                    "upstream_quantization_and_host_metadata": "outside"}}),
        ))
    # Reduced scores are written to GM by Fixpipe (FixpResToGm), so they
    # contribute to HBM and Fixpipe traffic without consuming MTE3 stores.
    builder.ops[-1] = replace(builder.ops[-1], matrix_flops=tuple(matrix.items()),
        hbm_bytes=read_bytes + mte3_write_bytes + score_workspace_bytes,
        source_boundary="kernel", coverage="tiled_quantized_indexer_service_pipeline")
    return result
