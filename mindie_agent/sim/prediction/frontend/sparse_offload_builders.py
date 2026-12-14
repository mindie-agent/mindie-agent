# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit sparse KV offload and selected-cache exchange calls."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from fractions import Fraction
from typing import TYPE_CHECKING, Literal, TypedDict

from mindie_agent.contracts.abi_registry.symbols import CANN_ARCH22_BINARY_SUPPORT
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole
from mindie_agent.sim.ir.op_contracts import OpPortContract
from mindie_agent.sim.ir.op_domain_contracts import MemfabricCallDeclaration
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    SparseOffloadDeclaration,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonObject, JsonValue, Slot
from mindie_agent.sim.prediction.fusion_regions import (
    node_primary_dtype,
    node_primary_shape,
)
from mindie_agent.sim.prediction.ssa_builder import (
    LogicalGraphBuilder,
    SsaBridgePhase,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.json_wire import project_json, wire_mapping

from .sparse_offload_memory import (
    IMPLEMENTATION,
    SparseOffloadConfig,
    _resolve_options,
    sparse_miss_fraction,
)
from .sparse_offload_memory import prepare_case as prepare_case

if TYPE_CHECKING:
    from mindie_agent.sim.schema.model import LayerPlan
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView


DEVICE_SLOT_INDEX_BYTES = 4
OFFLOAD_DIRECTION_COUNT = 2
HOST_SLOT_INDEX_BYTES = 4
KV_COPY_MIN_ENTRIES = 64
_OFFLOAD_SPARSE_COPY = "OffloadSparseCopyOps"
_OFFLOAD_KV_EXCHANGE = "OffloadKvExchangeOps"
_OFFLOAD_ENTRY_GATHER = "OffloadEntryGatherOps"
LIMIT_SCAN_OPS_PER_ENTRY = 6
OFFLOAD_ADDRESS_PAIR_BYTES = 8
OFFLOAD_COLD_FIRST_DECODE = -2
OFFLOAD_INACTIVE_REQUEST = -3
OFFLOAD_STEADY_LONG_DECODE = -1
TOPK_INDEX_BYTES = 4


def _kv_row_bytes(budget: SparseOffloadConfig, layer: int) -> int:
    row_bytes = budget.record("kv_row_bytes_by_layer")
    for key, value in row_bytes.items():
        if str(key) == str(layer):
            if isinstance(value, (int, float, str)):
                return int(value)
            raise ModelingError(f"sparse_offload_invalid_layer_row_bytes:{layer}")
    return budget.integer("kv_row_bytes")


def _logical_role(phase: SsaBridgePhase) -> LogicalRole:
    return "draft" if phase == "draft_prefill" else "denoise" if phase == "denoise_step" else phase


def _bind_transfer_logical(
    node: LogicalOpNode, *, kernel: str, direction: Literal["d2h", "h2d"],
    entries: int, payload_bytes: float, budget: SparseOffloadConfig,
    pages: Slot[int] = EMPTY_SLOT, page_size: Slot[int] = EMPTY_SLOT, rows: Slot[int] = EMPTY_SLOT,
    stream: str = "",
) -> LogicalOpNode:
    execution = node.execution
    alpha_key = f"{direction}_alpha_us"
    call = MemfabricCallDeclaration(
        direction=Slot.of(direction), entries=Slot.of(entries), rows=rows,
        payload_bytes=Slot.of(payload_bytes), pages=pages, page_size=page_size,
        channel_bw_gbps=Slot.of(budget.number(f"{direction}_effective_bw_gbps")),
        channel_alpha_us=Slot.of(budget.number(alpha_key)) if budget.entry(alpha_key).present else EMPTY_SLOT,
    )
    return replace(
        node, source_boundary="kernel", stream=stream if stream else node.stream,
        execution=replace(
            execution,
            lowering=replace(
                execution.lowering, kernel=Slot.of(SymbolName(kernel)),
                implementation=Slot.of(IMPLEMENTATION),
            ),
            memory=replace(execution.memory, memfabric_call=Slot.of(call)),
        ),
    )


def lower_prefill_offload_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: SsaBridgePhase,
    kv_dtype: str, plan: LayerPlan, views: tuple[RequestView, ...], store_id: str,
    budget: SparseOffloadConfig,
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Emit side-stream MemFabric 2-AIV kv_exchange_copy as a pure SSA ``LogicalOpNode``."""
    opts = budget.record("options")
    if not opts.flag("layerwise_kv_offload") or plan.index not in budget.shape("offload_layers"):
        return (), store_id
    valid_tokens = sum(v.q_len for v in views)
    page_size = budget.integer("block_size")
    pages = max(1, (valid_tokens + page_size - 1) // page_size)
    layer_kv_row_bytes = _kv_row_bytes(budget, plan.index)
    payload_bytes = float(valid_tokens * layer_kv_row_bytes)
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests,
    )
    kv_code = parse_dtype_code(kv_dtype)
    x_val = ssa.input("x", (pages, page_size, plan.cache_row_elements), kv_code, producer=NodeId(store_id))
    ssa.native_vector(
        ((PortName("x"), x_val),), family=OpFamilyId("kv_offload_exchange"), output_dtype=Slot.of(kv_code),
        extra_deps=(NodeId(store_id),), name="memfabric_kv_exchange_d2h", stream="offload",
    )
    (node,) = ssa.emit_logical_nodes()
    bound = _bind_transfer_logical(
        replace(node, data_deps=(store_id,), ports=OpPortContract()),
        kernel=_OFFLOAD_KV_EXCHANGE, direction="d2h", entries=pages, payload_bytes=payload_bytes,
        budget=budget, pages=Slot.of(pages), page_size=Slot.of(page_size), rows=Slot.of(valid_tokens),
        stream="offload",
    )
    return (bound,), bound.op_id


def _resolve_tp_rank(
    physical_rank: int | None,
    tp: int,
    *,
    tp_group: tuple[int, ...] | None = None,
    tp_groups: tuple[tuple[int, ...], ...] = (),
) -> int:
    """Resolve logical TP lane index from ordered TP group rather than rank % tp."""
    if physical_rank is None:
        return 0
    rank = int(physical_rank)
    if tp_group is not None:
        ordered = tuple(int(r) for r in tp_group)
        if rank in ordered:
            return ordered.index(rank)
    for group in tp_groups:
        ordered = tuple(int(r) for r in group)
        if rank in ordered:
            return ordered.index(rank)
    return rank % max(1, int(tp))


def _request_slot_ready(
    view: RequestView,
    *,
    prefix: int,
    cache_tokens: int,
    block_size: int,
    topk_buffer_size: int,
    slot_ready_by_request: Mapping[str, bool] | None,
    slot_residency_by_request: Mapping[str, tuple[int, int]] | None,
) -> bool:
    """Match vllm-ascend LIM readiness: prior slot cache == cache and prior prefix <= prefix."""
    req_id = str(view.request_id)
    if slot_residency_by_request is not None and req_id in slot_residency_by_request:
        last_cache, last_prefix = slot_residency_by_request[req_id]
        return int(last_cache) == cache_tokens and int(last_prefix) <= prefix
    if slot_ready_by_request is not None and req_id in slot_ready_by_request:
        return bool(slot_ready_by_request[req_id])
    prev_pub = str(view.previous_state_publication or "")
    if prev_pub.startswith("prefill_state:"):
        return False
    prompt_tokens = int(view.prompt_tokens or 0)
    had_prior_decode = (
        prev_pub.startswith("decode_state:")
        or (prompt_tokens > 0 and int(view.context or 0) > prompt_tokens)
        or int(view.state_version or 0) > 1
    )
    if not had_prior_decode:
        return False
    # Crossing from short (< topk_buffer_size) to long (>= topk_buffer_size) had prior cache == 0.
    prev_context = max(0, int(view.context or 0) - max(1, int(view.q_len or 1)))
    prev_prefix = (prev_context // max(1, block_size)) * max(1, block_size)
    return prev_prefix >= topk_buffer_size


class _RequestOffloadStats(TypedDict):
    request_state: int
    pool_entry: int | None
    hit_pairs: int
    miss_pairs: int
    miss_fraction: float
    resident_fill_tokens: int
    h2d_tokens: int
    miss_h2d_bytes: int


class _DecodeOffloadStats(TypedDict):
    short_requests: int
    long_requests: int
    total_h2d_tokens: int
    total_resident_fill_tokens: int
    total_hit_pairs: int
    total_miss_pairs: int
    request_states: tuple[int, ...]
    request_pool_entries: tuple[int | None, ...]
    per_request_offload: dict[str, _RequestOffloadStats]


def _classify_decode_requests(
    views: tuple[RequestView, ...],
    *,
    topk_buffer_size: int,
    topk_width: int,
    block_size: int,
    kv_row_bytes: int,
    miss_rate: int | float | str | Fraction,
    slot_ready_by_request: Mapping[str, bool] | None,
    slot_residency_by_request: Mapping[str, tuple[int, int]] | None,
) -> _DecodeOffloadStats:
    """Classify decode requests strictly into {-3, -2, -1} with per-request fills & pairs."""
    short_reqs, long_reqs = 0, 0
    total_h2d_tokens, total_resident_fill_tokens = 0, 0
    total_hit_pairs, total_miss_pairs = 0, 0
    request_states: list[int] = []
    pool_entries: list[int | None] = []
    per_request: dict[str, _RequestOffloadStats] = {}
    blk = max(1, int(block_size))
    fraction = sparse_miss_fraction(miss_rate)
    for v in views:
        req_id = str(v.request_id)
        q_len = max(1, int(v.q_len or 1))
        ctx = max(0, int(v.context or 0))
        prefix = (ctx // blk) * blk
        slot_val = v.state_slot.value if v.state_slot.present else None
        pool_entries.append(int(slot_val) if (slot_val is not None and int(slot_val) >= 0) else None)
        if prefix < topk_buffer_size:
            short_reqs += 1
            state = OFFLOAD_INACTIVE_REQUEST
            hit_pairs = q_len * min(ctx, topk_width)
            miss_pairs = 0
            h2d_tokens = 0
            resident_fill = 0
        else:
            long_reqs += 1
            cache_tokens = min(prefix, topk_buffer_size)
            active_topk = min(prefix, topk_width)
            ready = _request_slot_ready(
                v, prefix=prefix, cache_tokens=cache_tokens, block_size=blk,
                topk_buffer_size=topk_buffer_size,
                slot_ready_by_request=slot_ready_by_request,
                slot_residency_by_request=slot_residency_by_request,
            )
            if ready:
                state = OFFLOAD_STEADY_LONG_DECODE
                miss_per_q = math.ceil(active_topk * fraction)
                miss_pairs = q_len * miss_per_q
                hit_pairs = max(0, q_len * active_topk - miss_pairs)
                resident_fill = 0
                h2d_tokens = min(cache_tokens, miss_pairs)
            else:
                state = OFFLOAD_COLD_FIRST_DECODE
                miss_pairs = q_len * active_topk
                hit_pairs = 0
                resident_fill = cache_tokens
                h2d_tokens = cache_tokens
        request_states.append(state)
        total_hit_pairs += hit_pairs
        total_miss_pairs += miss_pairs
        total_h2d_tokens += h2d_tokens
        total_resident_fill_tokens += resident_fill
        if req_id:
            req_pairs = hit_pairs + miss_pairs
            per_request[req_id] = {
                "request_state": state,
                "pool_entry": pool_entries[-1],
                "hit_pairs": hit_pairs,
                "miss_pairs": miss_pairs,
                "miss_fraction": (float(miss_pairs) / float(req_pairs)) if req_pairs > 0 else 0.0,
                "resident_fill_tokens": resident_fill,
                "h2d_tokens": h2d_tokens,
                "miss_h2d_bytes": h2d_tokens * kv_row_bytes,
            }
    return {
        "short_requests": short_reqs,
        "long_requests": long_reqs,
        "total_h2d_tokens": total_h2d_tokens,
        "total_resident_fill_tokens": total_resident_fill_tokens,
        "total_hit_pairs": total_hit_pairs,
        "total_miss_pairs": total_miss_pairs,
        "request_states": tuple(request_states),
        "request_pool_entries": tuple(pool_entries),
        "per_request_offload": per_request,
    }


_FLOAT_INDEXER_DTYPES = frozenset({DTypeCode.BF16, DTypeCode.FP16, DTypeCode.FP32})


def _is_quant_indexer_node(node: LogicalOpNode) -> bool:
    if node_primary_dtype(node) == DTypeCode.INT8:
        return True
    if node.quant.query_dtype == Slot.of(DTypeCode.INT8) or node.quant.kv_cache_dtype == Slot.of(DTypeCode.INT8):
        return True
    if (node.execution.kernels.present
            and node.execution.kernels.value.sparse_indexer.present
            and node.execution.kernels.value.sparse_indexer.value.query_dtype not in _FLOAT_INDEXER_DTYPES):
        return True
    nk = node.execution.lowering.native_kind.value.value.lower() if node.execution.lowering.native_kind.present else ""
    return "quant" in nk


def _lim_work_terms(
    *, long_reqs: int, short_reqs: int, topk_width: int, fuse_with_indexer: bool,
) -> tuple[float, float, float]:
    lim_read = float(long_reqs * topk_width * (TOPK_INDEX_BYTES + DEVICE_SLOT_INDEX_BYTES + HOST_SLOT_INDEX_BYTES))
    lim_write = float(
        long_reqs * topk_width * (TOPK_INDEX_BYTES + OFFLOAD_ADDRESS_PAIR_BYTES)
        + (short_reqs * topk_width * (TOPK_INDEX_BYTES + DEVICE_SLOT_INDEX_BYTES) if fuse_with_indexer else 0)
    )
    lim_vec = float(
        long_reqs * topk_width * LIMIT_SCAN_OPS_PER_ENTRY
        + (short_reqs * topk_width if fuse_with_indexer else 0)
    )
    return lim_read, lim_write, lim_vec


def _emit_or_fuse_lim_logical(
    nodes: Sequence[LogicalOpNode],
    *,
    prefix: str,
    stage: int,
    layer: int,
    requests: tuple[str, ...],
    phase: SsaBridgePhase,
    topk_id: str,
    long_reqs: int,
    short_reqs: int,
    topk_width: int,
    fuse_with_indexer: bool,
    orig_work_hints: tuple[float, float, float] | None = None,
) -> tuple[LogicalOpNode | None, LogicalOpNode | None, str]:
    lim_read, lim_write, lim_vec = _lim_work_terms(
        long_reqs=long_reqs, short_reqs=short_reqs, topk_width=topk_width, fuse_with_indexer=fuse_with_indexer,
    )
    if fuse_with_indexer:
        orig = next((node for node in nodes if node.op_id == topk_id), None)
        if orig is not None:
            execution = orig.execution
            work = execution.lowering.resource_work.value_or(ResourceWorkTerms())
            is_quant = _is_quant_indexer_node(orig)
            lim_kernel = ("npu_fused_quant_lightning_indexer_manage" if is_quant
                          else "npu_fused_lightning_indexer_manage")
            active_reqs = long_reqs + short_reqs
            orig_mte2 = orig_work_hints[0] if orig_work_hints is not None else float(work.mte2_aic_bytes + work.mte2_aiv_bytes)
            orig_mte3 = orig_work_hints[1] if orig_work_hints is not None else float(work.mte3_bytes)
            orig_vec = orig_work_hints[2] if orig_work_hints is not None else float(work.aiv_ops)
            topk_handoff = min(orig_mte3, float(active_reqs * topk_width * TOPK_INDEX_BYTES))
            long_handoff = min(topk_handoff, float(long_reqs * topk_width * TOPK_INDEX_BYTES))
            lim_aiv_read = max(0.0, lim_read - long_handoff)
            fused_mte3 = orig_mte3 - topk_handoff + lim_write
            updated = replace(
                orig,
                source_boundary="kernel",
                execution=replace(
                    execution,
                    memory=replace(execution.memory, mte1_bytes=Slot.of(
                        execution.memory.mte1_bytes.value_or(work.mte1_bytes),
                    )),
                    lowering=replace(
                        execution.lowering, kernel=Slot.of(SymbolName(lim_kernel)), implementation=Slot.of(IMPLEMENTATION),
                        resource_work=Slot.of(replace(
                            work, mte2_aic_bytes=work.mte2_aic_bytes or orig_mte2,
                            mte2_aiv_bytes=work.mte2_aiv_bytes + lim_aiv_read,
                            mte3_bytes=fused_mte3, hbm_read_bytes=work.hbm_read_bytes + lim_aiv_read,
                            hbm_write_bytes=max(0.0, work.hbm_write_bytes - topk_handoff) + lim_write,
                            aiv_ops=orig_vec + lim_vec,
                        )),
                    ),
                ),
            )
            return updated, None, topk_id
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests,
    )
    x_val = ssa.input("x", (max(1, long_reqs + short_reqs), topk_width), DTypeCode.INT32, producer=NodeId(topk_id))
    ssa.native_vector(
        ((PortName("x"), x_val),), family=OpFamilyId("indexer_slot_manage"), output_dtype=Slot.of(DTypeCode.INT32),
        extra_deps=(NodeId(topk_id),), name="fused_lightning_indexer_manage",
    )
    (lim_node,) = ssa.emit_logical_nodes()
    lim_node = replace(
        lim_node, data_deps=(topk_id,), source_boundary="kernel", ports=OpPortContract(),
        execution=OpExecutionContract(lowering=OpLoweringContract(
            kernel=Slot.of(SymbolName("npu_fused_lightning_indexer_manage")),
            implementation=Slot.of(IMPLEMENTATION),
        )),
    )
    return None, lim_node, lim_node.op_id


def lower_decode_offload_logical(
    nodes: Sequence[LogicalOpNode],
    *,
    prefix: str,
    stage: int,
    layer: int,
    requests: tuple[str, ...],
    phase: SsaBridgePhase,
    kv_dtype: str,
    plan: LayerPlan,
    views: tuple[RequestView, ...],
    store_id: str,
    topk_id: str | None,
    budget: SparseOffloadConfig,
    parallel: ParallelSpec | None = None,
    physical_rank: int | None = None,
    tp_group: tuple[int, ...] | None = None,
    slot_ready_by_request: Mapping[str, bool] | None = None,
    slot_residency_by_request: Mapping[str, tuple[int, int]] | None = None,
    fuse_copy_sfa_attention: bool = False,
    orig_topk_work_hints: tuple[float, float, float] | None = None,
) -> tuple[tuple[LogicalOpNode, ...], LogicalOpNode | None, str, str | None, JsonObject]:
    """Emit pure SSA decode Sparse KV Offload nodes (D2H + LIM + H2D) and offload telemetry."""
    opts = budget.record("options")
    valid_tokens = sum(v.q_len for v in views)
    kv_row_bytes = _kv_row_bytes(budget, plan.index)
    topk_buffer_size = budget.integer("topk_buffer_size")
    block_size = budget.integer("block_size", opts.integer("page_size"))
    miss_rate = opts.entry("miss_rate").value_or(0)
    if isinstance(miss_rate, bool) or not isinstance(miss_rate, (int, float, str)):
        raise ModelingError("sparse_kv_offload_invalid_option:miss_rate")
    tp = max(1, int((parallel.tp if parallel is not None else 0) or budget.integer("tp", 1) or 1))
    tp_rank = _resolve_tp_rank(
        physical_rank, tp, tp_group=tp_group, tp_groups=budget.rows("tp_groups"),
    )
    kv_dt = parse_dtype_code(kv_dtype)
    emitted: list[LogicalOpNode] = []
    d2h_id = store_id
    d2h_bytes = 0.0
    if tp_rank == 0:
        d2h_bytes = float(valid_tokens * kv_row_bytes)
        d2h_entries = max(1, 2 * valid_tokens)
        ssa_d2h = LogicalGraphBuilder(
            prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests,
        )
        x_val = ssa_d2h.input("x", (valid_tokens, plan.cache_row_elements), kv_dt, producer=NodeId(store_id))
        ssa_d2h.native_vector(
            ((PortName("x"), x_val),), family=OpFamilyId("kv_offload_d2h"), output_dtype=Slot.of(kv_dt),
            extra_deps=(NodeId(store_id),), name="memfabric_sparse_copy_d2h",
        )
        (d2h_node,) = ssa_d2h.emit_logical_nodes()
        d2h_node = _bind_transfer_logical(
            replace(d2h_node, data_deps=(store_id,), ports=OpPortContract()),
            kernel=_OFFLOAD_SPARSE_COPY, direction="d2h", entries=d2h_entries,
            payload_bytes=d2h_bytes, budget=budget, rows=Slot.of(valid_tokens),
        )
        emitted.append(d2h_node)
        d2h_id = d2h_node.op_id

    has_decode_hot_buffer = budget.integer("topk_buffer_rows") > 0
    topk_width = int(plan.index_topk or topk_buffer_size)
    if has_decode_hot_buffer:
        cls = _classify_decode_requests(
            views, topk_buffer_size=topk_buffer_size, topk_width=topk_width,
            block_size=block_size, kv_row_bytes=kv_row_bytes, miss_rate=miss_rate,
            slot_ready_by_request=slot_ready_by_request,
            slot_residency_by_request=slot_residency_by_request,
        )
    else:
        cls = {
            "short_requests": len(views), "long_requests": 0,
            "total_h2d_tokens": 0, "total_resident_fill_tokens": 0,
            "total_hit_pairs": sum(max(1, int(v.q_len)) * min(int(v.context), topk_width) for v in views),
            "total_miss_pairs": 0,
            "request_states": (OFFLOAD_INACTIVE_REQUEST,) * len(views),
            "request_pool_entries": (None,) * len(views),
            "per_request_offload": {},
        }
    short_reqs = cls["short_requests"]
    long_reqs = cls["long_requests"]
    total_h2d_tokens = cls["total_h2d_tokens"]
    total_hit_pairs = cls["total_hit_pairs"]
    total_miss_pairs = cls["total_miss_pairs"]
    request_states = cls["request_states"]
    request_pool_entries = tuple(
        entry if entry is not None else JsonNull.NULL for entry in cls["request_pool_entries"]
    )
    is_shared_indexer_layer = (not plan.indexer and not plan.owns_topk and plan.topk_owner_layer_id >= 0)
    is_arch22_copy_sfa = bool(
        has_decode_hot_buffer
        and opts.flag("use_fused_copy_sfa")
        and budget.record("hardware_support").text("copy_sfa_attention") == CANN_ARCH22_BINARY_SUPPORT
    )
    lim_id = topk_id
    fused_topk_node: LogicalOpNode | None = None
    run_lim = (
        has_decode_hot_buffer
        and topk_id is not None
        and not is_shared_indexer_layer
        and opts.flag("use_fused_copy_sfa")
        and (long_reqs > 0 or (is_arch22_copy_sfa and short_reqs > 0))
    )
    if run_lim and topk_id is not None:
        fused_topk_node, standalone_lim, lim_id = _emit_or_fuse_lim_logical(
            nodes, prefix=prefix, stage=stage, layer=layer, requests=requests, phase=phase,
            topk_id=topk_id, long_reqs=long_reqs, short_reqs=short_reqs,
            topk_width=topk_width, fuse_with_indexer=is_arch22_copy_sfa,
            orig_work_hints=orig_topk_work_hints,
        )
        if standalone_lim is not None:
            emitted.append(standalone_lim)

    miss_h2d_bytes = total_h2d_tokens * kv_row_bytes
    fuse_copy_sfa_now = bool(is_arch22_copy_sfa and fuse_copy_sfa_attention)
    h2d_folded_into_sfa = bool(opts.flag("use_fused_overlap") or fuse_copy_sfa_now)
    h2d_id = d2h_id
    if has_decode_hot_buffer and total_h2d_tokens > 0 and not h2d_folded_into_sfa:
        h2d_entries = 2 * total_h2d_tokens
        deps = tuple(dict.fromkeys((dep for dep in (d2h_id, lim_id) if dep), False))
        ssa_h2d = LogicalGraphBuilder(
            prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests,
        )
        x_val = ssa_h2d.input("x", (total_h2d_tokens, plan.cache_row_elements), kv_dt, producer=NodeId(deps[0]) if deps else None)
        ssa_h2d.native_vector(
            ((PortName("x"), x_val),), family=OpFamilyId("kv_offload_h2d"), output_dtype=Slot.of(kv_dt),
            extra_deps=tuple(NodeId(dep) for dep in deps), name="memfabric_sparse_copy_h2d",
        )
        (h2d_node,) = ssa_h2d.emit_logical_nodes()
        h2d_node = _bind_transfer_logical(
            replace(h2d_node, data_deps=deps, ports=OpPortContract()),
            kernel=_OFFLOAD_SPARSE_COPY, direction="h2d", entries=h2d_entries,
            payload_bytes=float(miss_h2d_bytes), budget=budget, rows=Slot.of(total_h2d_tokens),
        )
        emitted.append(h2d_node)
        h2d_id = h2d_node.op_id

    fused_sfa_recipe = (
        "fused_sparse_attention_overlap"
        if (has_decode_hot_buffer and opts.flag("use_fused_overlap"))
        else ("copy_sfa_attention" if fuse_copy_sfa_now else None)
    )
    total_pairs = total_hit_pairs + total_miss_pairs
    miss_fraction = (float(total_miss_pairs) / float(total_pairs)) if total_pairs > 0 else 0.0
    info = {
        "request_states": request_states, "request_pool_entries": request_pool_entries,
        "short_requests": short_reqs, "long_requests": long_reqs,
        "miss_tokens": total_h2d_tokens,
        "resident_fill_tokens": cls["total_resident_fill_tokens"],
        "hit_pairs": total_hit_pairs, "miss_pairs": total_miss_pairs,
        "miss_fraction": miss_fraction,
        "per_request_offload": cls["per_request_offload"],
        "miss_h2d_bytes": miss_h2d_bytes, "d2h_writeback_bytes": d2h_bytes,
        "tp_rank": tp_rank, "d2h_owner": tp_rank == 0,
        "shared_indexer_reuse": is_shared_indexer_layer, "skip_topk": is_shared_indexer_layer,
        "use_fused_overlap": bool(has_decode_hot_buffer and opts.flag("use_fused_overlap")),
        "use_fused_copy_sfa": bool(has_decode_hot_buffer and opts.flag("use_fused_copy_sfa")),
        "fused_sfa_recipe": fused_sfa_recipe,
        "channel_bw_gbps": budget.number("h2d_effective_bw_gbps"),
        "hardware_support": budget.record("hardware_support").json_fields(),
    }
    if fused_sfa_recipe is None:
        del info["fused_sfa_recipe"]
    return tuple(emitted), fused_topk_node, h2d_id, lim_id, wire_mapping(project_json(info), "sparse_kv_offload_info")


_OFFLOAD_CALLS = frozenset({
    "memfabric_sparse_copy_d2h", "memfabric_sparse_copy_h2d",
    "memfabric_kv_exchange", "memfabric_entry_gather", "fused_lightning_indexer_manage",
    "copy_sfa_attention", "fused_sparse_attention_overlap",
})
_OFFLOAD_TRANSFER_CALLS: Mapping[str, tuple[str, str, Literal["d2h", "h2d"]]] = {
    "memfabric_sparse_copy_d2h": ("kv_offload_d2h", _OFFLOAD_SPARSE_COPY, "d2h"),
    "memfabric_sparse_copy_h2d": ("kv_offload_h2d", _OFFLOAD_SPARSE_COPY, "h2d"),
    "memfabric_kv_exchange": ("kv_offload_exchange", _OFFLOAD_KV_EXCHANGE, "d2h"),
    "memfabric_entry_gather": ("kv_offload_h2d", _OFFLOAD_ENTRY_GATHER, "h2d"),
}
_FAMILY_TO_OFFLOAD_CALL: Mapping[str, str] = {
    "kv_offload_d2h": "memfabric_sparse_copy_d2h",
    "kv_offload_h2d": "memfabric_sparse_copy_h2d",
    "kv_offload_exchange": "memfabric_kv_exchange",
    "indexer_slot_manage": "fused_lightning_indexer_manage",
}


def _resolve_offload_call_logical(node: LogicalOpNode, offload_call: str) -> str:
    if offload_call in _OFFLOAD_CALLS:
        return offload_call
    kern = node.execution.lowering.kernel.value.value if node.execution.lowering.kernel.present else ""
    if kern == _OFFLOAD_ENTRY_GATHER:
        return "memfabric_entry_gather"
    if kern == _OFFLOAD_KV_EXCHANGE:
        return "memfabric_kv_exchange"
    if node.semantic_kind in _FAMILY_TO_OFFLOAD_CALL:
        return _FAMILY_TO_OFFLOAD_CALL[node.semantic_kind]
    return offload_call or node.semantic_kind


def lower_op_logical(
    node: LogicalOpNode, *, offload_call: str = "", fallback_payload_bytes: float = 0.0,
    **options: JsonValue | None,
) -> tuple[LogicalOpNode, str]:
    """Bind a standalone memory-fabric SSA ``LogicalOpNode`` to its declared kernel boundary."""
    call_name = _resolve_offload_call_logical(node, offload_call)
    if call_name not in _OFFLOAD_CALLS:
        raise ModelingError(f"unsupported_sparse_kv_offload_recipe:{call_name}")
    memory = node.execution.memory
    declared = memory.memfabric_call.value_or(MemfabricCallDeclaration())
    shape = node_primary_shape(node)
    rows = shape[0] if shape else 1
    resolved = _resolve_options(options)
    family = node.semantic_kind
    lowering = node.execution.lowering
    direction = declared.direction
    if transfer := _OFFLOAD_TRANSFER_CALLS.get(call_name):
        fam_str, kernel, expected_direction = transfer
        family = op_enums.parse_kernel_family(fam_str)
        if direction.present and direction.value != expected_direction:
            raise ModelingError(f"sparse_kv_offload_direction_mismatch:{node.op_id}:{direction.value}")
        direction = Slot.of(expected_direction)
        lowering = replace(lowering, kernel=Slot.of(SymbolName(kernel)), implementation=Slot.of(IMPLEMENTATION))
    node_bytes = float(sum(s.logical_bytes for s in node.logical_outputs)) or fallback_payload_bytes
    execution = replace(node.execution, memory=replace(
        memory,
        memfabric_call=Slot.of(replace(
            declared,
            direction=direction,
            payload_bytes=Slot.of(declared.payload_bytes.value_or(node_bytes)),
            entries=Slot.of(declared.entries.value_or(max(1, rows * OFFLOAD_DIRECTION_COUNT))),
        )),
        sparse_kv_offload=Slot.of(replace(
            memory.sparse_kv_offload.value_or(SparseOffloadDeclaration()),
            enabled=Slot.of(True), overlap=Slot.of(resolved["use_fused_overlap"]),
            page_size=Slot.of(resolved["page_size"]),
        )),
    ), lowering=lowering)
    return replace(node, semantic_kind=family, source_boundary="kernel", execution=execution), call_name


_lower_prefill_offload_logical = lower_prefill_offload_logical
_lower_decode_offload_logical = lower_decode_offload_logical
_lower_op_logical = lower_op_logical
