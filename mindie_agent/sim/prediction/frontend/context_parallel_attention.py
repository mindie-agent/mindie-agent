# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build sparse attention views and expand DCP merge calls."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.catalog.cache_format import CacheFormat, cache_format
from mindie_agent.sim.catalog.context_parallel import (
    SparseDcpSequence,
    cp_interleave,
    owned_positions,
    split_sparse_dcp_batch_per_sequence,
)
from mindie_agent.sim.catalog.paired_sfa import PAIRED_SFA_FLOAT_RECIPE
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.affine_legalize import (
    AffinePortRealization,
    AffinePortReference,
    is_contiguous_slice,
)
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.leaf_specs import (
    AttentionKernelSpec,
    ContextParallelParams,
    MlaParams,
    PagedAttentionParams,
)
from mindie_agent.sim.ir.op_contracts import (
    AttentionTensorView,
    RequestShapeRecord,
    SequenceLengthPair,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    AttentionIndexGeometry,
    DeclarationSource,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    NativeAttentionContract,
    NativeProgramExecution,
    OpLoweringContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.context_parallel_builders import (
    pcp_uniform_peer_rows as pcp_uniform_peer_rows,
)
from mindie_agent.sim.prediction.frontend.mla_attention_contracts import SOFTMAX_VECTOR_OPS_PER_PAIR
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import (
    _resolve_arch,
    native_fusion_active,
)
from mindie_agent.sim.prediction.frontend.sparse_mla_builders import (
    bind_nope_a5_sparse_mla_op,
    bind_nope_c8_attention_op,
)
from mindie_agent.sim.prediction.runtime.l2_residency import AdmissionMemoryView
from mindie_agent.sim.prediction.tensors import affine_index
from mindie_agent.sim.prediction.values.typed import produced_values
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.model import LayerPlan
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.tensors import TensorLayout
from mindie_agent.sim.schema.workload import RequestView

from .context_parallel_geometry import (
    _PAIRED_SFA_DEVICE_SOURCE,
    ATTENTION_UPDATE_LSE_EXP_OPS,
    FP8_FORMATS,
    FP32_BYTES,
    MAX_HEADS,
    PACKED_C8_GROUP_SIZE,
    PACKED_C8_LATENT,
    PACKED_C8_ROPE,
    PACKED_CACHE_DTYPES,
    PACKED_KERNEL,
    PAIRED_FP8_QSFA_IMPLEMENTATION,
    PAIRED_INT8_C8_SFA_IMPLEMENTATION,
    PAIRED_SFA_CALLS,
    SFA_MAX_GENERIC_QUERY_GROUP_SIZE,
    SFA_PADDED_QUERY_GROUP_SIZE,
)
from .context_parallel_ops import emit_dcp_output_exchange_combine

if TYPE_CHECKING:
    from mindie_agent.sim.schema.model import ModelSpec


    class _PairedSfaPlacement(TypedDict):
        stage: int
        requests: tuple[str, ...]
        phase: str


    class _PairedSfaBuilder(Protocol):
        @property
        def prefix(self) -> str: ...

        @property
        def model(self) -> ModelSpec: ...

        @property
        def ops(self) -> list[OpSpec]: ...

        @property
        def common(self) -> _PairedSfaPlacement: ...


def paired_sfa_calls(heads: int) -> tuple[int, ...]:
    """Declared sequential native calls of one gathered-head C8 SFA decode."""
    if heads < PAIRED_SFA_CALLS or heads % PAIRED_SFA_CALLS:
        raise ModelingError("paired_sfa_requires_even_gathered_heads")
    return (heads // PAIRED_SFA_CALLS,) * PAIRED_SFA_CALLS


def _round_per_query_selected_rows(
    owned_per_q: Sequence[int], raw_sel_per_q: Sequence[float],
) -> list[int]:
    """Largest-remainder integer rounding capped by ``owned_per_q`` conserving sequence total."""
    qv = len(owned_per_q)
    target_total = min(sum(owned_per_q), int(round(sum(raw_sel_per_q))))
    sel_ints = [min(owned_per_q[i], int(math.floor(raw_sel_per_q[i]))) for i in range(qv)]
    rem = target_total - sum(sel_ints)
    if rem > 0:
        def remainder_key(i: int) -> tuple[float, int]:
            return raw_sel_per_q[i] - sel_ints[i], owned_per_q[i] - sel_ints[i]

        order = sorted(range(qv), key=remainder_key, reverse=True)
        for idx_r in order:
            if rem <= 0:
                break
            if sel_ints[idx_r] < owned_per_q[idx_r]:
                sel_ints[idx_r] += 1
                rem -= 1
    return sel_ints


def _packed_sfa_dcp_critical_sequences(
    views: Sequence[RequestView],
    *,
    degree: int,
    raw_topk: int,
    eff_interleave: int,
    pool_size: int,
    pool_tail: bool,
    runtime: Software | None,
) -> tuple[
    int, int, float, tuple[tuple[int, int], ...], tuple[int, ...],
    tuple[int, ...], tuple[str, ...], tuple[tuple[tuple[int, float], ...], ...],
]:
    """Compute exact per-rank sparse DCP selection and critical-rank local horizons.

    Pools all active queries across ``views`` into one batch-level
    ``split_sparse_dcp_batch_per_sequence`` call so variance pooling matches
    ``pool_sparse_view_records`` (P1-9).
    """
    per_rank_totals = [0.0] * degree
    per_rank_by_seq: list[list[float]] = [[0.0] * len(views) for _ in range(degree)]
    per_seq_q_counts: list[int] = []
    per_seq_query_horizons: list[list[int]] = []
    per_seq_query_selected: list[list[tuple[float, ...]]] = []
    active_coords: list[tuple[int, int]] = []
    batch_seqs: list[SparseDcpSequence] = []
    for seq_idx, v in enumerate(views):
        qv = max(0, int(v.q_len))
        per_seq_q_counts.append(qv)
        q_horizons: list[int] = []
        q_sels: list[tuple[float, ...]] = []
        for offset in range(qv):
            horizon = min(int(v.kv_len), int(v.context) + offset + 1)
            q_horizons.append(horizon)
            q_sels.append((0.0,) * degree)
            if horizon > 0:
                tail_rows = horizon % pool_size if pool_size > 1 and pool_tail else 0
                active_coords.append((seq_idx, offset))
                batch_seqs.append(SparseDcpSequence(
                    kv_len=horizon,
                    selected_rows=float(min(horizon, raw_topk)),
                    q_weight=1.0,
                    compress_ratio=1,
                    always_select_tail=tail_rows,
                ))
        per_seq_query_horizons.append(q_horizons)
        per_seq_query_selected.append(q_sels)
    if batch_seqs:
        _, per_query_splits = split_sparse_dcp_batch_per_sequence(
            batch_seqs, degree, eff_interleave, runtime=Slot.of(runtime) if runtime is not None else EMPTY_SLOT, unit="rows",
        )
        for (seq_idx, offset), split_vals in zip(active_coords, per_query_splits, strict=True):
            vals = tuple(float(split_vals[r]) for r in range(degree))
            per_seq_query_selected[seq_idx][offset] = vals
            for r in range(degree):
                per_rank_by_seq[r][seq_idx] += vals[r]
                per_rank_totals[r] += vals[r]
    r_star = max(range(degree), key=per_rank_totals.__getitem__)
    mean_rank = sum(per_rank_totals) / float(degree)
    cp_sparse_imb = (per_rank_totals[r_star] / mean_rank) if mean_rank > 0.0 else 1.0
    per_query_selected_rows_by_rank = tuple(
        tuple(
            (per_seq_q_counts[idx], round(per_rank_by_seq[r][idx], 4))
            for idx in range(len(views))
        )
        for r in range(degree)
    )
    seq_entries: list[tuple[int, int]] = []
    topk_entries: list[int] = []
    extent_entries: list[int] = []
    key_entries: list[str] = []
    for seq_idx, v in enumerate(views):
        qv = per_seq_q_counts[seq_idx]
        prefix_cap = min(int(v.prefix_tokens or 0), int(v.context))
        ext = (
            owned_positions(0, prefix_cap - 1, degree, eff_interleave, r_star)
            if prefix_cap > 0 else 0
        )
        pkey = str(v.prefix_cache_key or "")
        if qv <= 0:
            seq_entries.append((0, 0))
            topk_entries.append(0)
            extent_entries.append(ext)
            key_entries.append(pkey)
            continue
        owned_per_q = [
            owned_positions(0, h - 1, degree, eff_interleave, r_star) if h > 0 else 0
            for h in per_seq_query_horizons[seq_idx]
        ]
        raw_sel_per_q = [per_seq_query_selected[seq_idx][off][r_star] for off in range(qv)]
        sel_ints = _round_per_query_selected_rows(owned_per_q, raw_sel_per_q)
        step_one = all(owned_per_q[j] == owned_per_q[0] + j for j in range(qv))
        max_sel = max(sel_ints, default=0)
        exact_compact = (
            step_one
            and owned_per_q[0] >= 1
            and owned_per_q == sel_ints
        )
        if exact_compact:
            seq_entries.append((qv, owned_per_q[-1]))
            topk_entries.append(max_sel)
            extent_entries.append(ext)
            key_entries.append(pkey)
        else:
            for off in range(qv):
                seq_entries.append((1, sel_ints[off]))
                topk_entries.append(sel_ints[off])
                extent_entries.append(ext)
                key_entries.append(pkey)
    return (
        r_star, max(topk_entries, default=0), cp_sparse_imb,
        tuple(seq_entries), tuple(topk_entries), tuple(extent_entries),
        tuple(key_entries), per_query_selected_rows_by_rank,
    )


@dataclass(frozen=True, slots=True)
class _PackedSfaGeometry:
    sequences: tuple[SequenceLengthPair, ...]
    topk: int
    critical_rank: int


def packed_sfa_geometry(
    heads: int, plan: LayerPlan, views: Sequence[RequestView], cp: int,
    *, cache_dtype: str = "", cache_fmt: CacheFormat | None = None, runtime: Software | None = None,
    interleave: int | None = None,
) -> _PackedSfaGeometry | None:
    """Packed-C8 geometry of the declared paired calls, or ``None``."""
    if cache_dtype not in PACKED_CACHE_DTYPES:
        return None
    if cache_fmt is not None and not (
            cache_fmt.dtype == "int8"
            and cache_fmt.packed_elements == 1
            and cache_fmt.group_size == PACKED_C8_GROUP_SIZE
            and cache_fmt.scale_dtype == "fp32"
            and cache_fmt.suffix_elements == int(plan.qk_rope_head_dim)
            and cache_fmt.suffix_dtype == "bf16"):
        return None
    if (heads <= 0 or heads > MAX_HEADS or plan.cache_row_elements <= 0
            or int(plan.kv_lora_rank) != PACKED_C8_LATENT
            or int(plan.qk_rope_head_dim) not in PACKED_C8_ROPE):
        return None
    degree = max(1, int(cp))
    raw_topk = int(plan.index_topk)
    if degree > 1 and raw_topk > 0 and views:
        eff_interleave = (
            cp_interleave(Slot.of(runtime) if runtime is not None else EMPTY_SLOT) if interleave is None else max(1, int(interleave))
        )
        pool_size = max(1, int(plan.index_kpool or 1))
        pool_tail = plan.index_kpool_always_select_tail
        r_star, sharded_topk, _, sequences, _, _, _, _ = _packed_sfa_dcp_critical_sequences(
            views,
            degree=degree,
            raw_topk=raw_topk,
            eff_interleave=eff_interleave,
            pool_size=pool_size,
            pool_tail=pool_tail,
            runtime=runtime,
        )
    else:
        r_star = 0
        sharded_topk = max(1, -(-raw_topk // degree)) if raw_topk > 0 else 0
        sequences = tuple((int(v.q_len), max(0, -(-int(v.context) // degree)) + int(v.q_len)) for v in views)
    return _PackedSfaGeometry(
        tuple(SequenceLengthPair(query, context) for query, context in sequences), sharded_topk, r_star,
    )


_SFA_PAGED_INPUTS = frozenset({"key", "value", "key_rope"})
_SFA_FLOAT_INPUTS = _SFA_PAGED_INPUTS | {"query", "query_rope"}
_SFA_INT_INPUTS = frozenset({"sparse_indices", "block_table", "actual_seq_lengths_query", "actual_seq_lengths_kv"})
_SFA_SKUS = frozenset({"A2", "A3", "A5"})
_CUSTOM_SFA_RELEASES = frozenset({
    StackReleasePin.ASCEND_V0340RC1.value, StackReleasePin.ASCEND_NIGHTLY.value,
    "v0.34.0rc1", "nightly-main",
})
_CUSTOM_SFA_CALLER = cann_symbols.SparseFlashAttentionVllm
_CACHE_WRITE_PORTS = frozenset({"k_cache", "ckv_cache"})
_SFA_PORT_ALIASES = {
    "q_nope": "query", "query_nope": "query", "ql_nope": "query", "q_rope": "query_rope", "q_pe": "query_rope",
    "k_nope": "key", "k_rope": "key_rope",
}


def sparse_attention_affine_port(
    caller: str, sku: str, port: str, layout: TensorLayout, *,
    format_name: str, dtype: str, release: str, consumer_field: str = "",
    write_target: Slot[AffinePortReference] = EMPTY_SLOT, operand_port: str = "",
) -> Slot[AffinePortRealization]:
    """Apply the ND input policy of the selected SFA operator definition."""
    if sku not in _SFA_SKUS or format_name != "ND" or not layout.elements:
        return EMPTY_SLOT
    index = Slot.of(affine_index(layout, dtype))
    if caller == cann_symbols.KvRmsNormRopeCacheV2:
        if port not in _CACHE_WRITE_PORTS or dtype not in {"bf16", "fp16"} or not write_target.present:
            return EMPTY_SLOT
        return Slot.of(AffinePortRealization(
            consumer_field or port, index, index, required_dtype=parse_dtype_code(dtype), intent="view_write",
            write_target=write_target, operand_port=operand_port,
        ))
    if caller == cann_symbols.KvQuantSparseFlashAttentionVllm and port == "key" and dtype in PACKED_CACHE_DTYPES:
        return Slot.of(AffinePortRealization(
            consumer_field or port, index, required_dtype=parse_dtype_code(dtype), operand_port=operand_port,
        ))
    if not ((port in _SFA_FLOAT_INPUTS and dtype in {"bf16", "fp16"})
            or (port in _SFA_INT_INPUTS and dtype == "int32")):
        return EMPTY_SLOT
    if caller == cann_symbols.SparseFlashAttention and release.split(".")[:2] == ["9", "3"]:
        accepts_strided = port in _SFA_PAGED_INPUTS
    elif caller == _CUSTOM_SFA_CALLER and release in _CUSTOM_SFA_RELEASES:
        accepts_strided = False
    else:
        return EMPTY_SLOT
    as_strided = (caller == _CUSTOM_SFA_CALLER and sku == "A5" and port in {"key", "value"}
                  and not layout.is_contiguous and not is_contiguous_slice(
                      layout.shape, layout.strides, layout.offset, math.prod(layout.storage_shape), 1,
                  ))
    return Slot.of(AffinePortRealization(
        consumer_field or port, index, accepts_strided=accepts_strided,
        materialize_as_strided=as_strided, operand_port=operand_port,
    ))


def _float_sfa_ports(
    op: OpSpec, ops: Sequence[OpSpec], runtime: Software | None, *, caller: str,
) -> tuple[AffinePortRealization, ...]:
    if runtime is None:
        return ()
    release = runtime.stack_version if caller == _CUSTOM_SFA_CALLER else runtime.environment_declaration.cann_version
    if caller == _CUSTOM_SFA_CALLER and not runtime.stack_impl and release in {"", "shipping"}:
        release = StackReleasePin.ASCEND_V0340RC1.value
    sku = _resolve_arch(runtime)
    predecessors = set(op.deps)
    bindings: defaultdict[str, set[str]] = defaultdict(set)
    for binding in op.ports.input_bindings.value_or(()):
        bindings[binding.producer.value].add(binding.port.value)
    candidates: defaultdict[str, list[Slot[AffinePortRealization]]] = defaultdict(list)
    for producer in ops:
        if producer.op_id not in predecessors:
            continue
        outputs = produced_values(producer)
        selected = bindings.get(producer.op_id)
        if selected is None or not any(str(value["output"]) in selected for value in outputs):
            outputs = outputs[:1]
        else:
            outputs = tuple(value for value in outputs if str(value["output"]) in selected)
        for value in outputs:
            field = str(value["output"])
            port = _SFA_PORT_ALIASES.get(field) or field
            if (value["dtype"] == "int32"
                    and (producer.family in {"indexer", "sparse_indexer", "topk"}
                         or producer.recipe in {"index_topk", "sparse_index_remap", "candidate_merge"})):
                port = field = "sparse_indices"
            format_name = value.get("layout_name")
            if not format_name and producer.layout in {"ND", "contiguous", "strided"}:
                format_name = "ND"
            geometry = value.get("layout")
            declaration: Slot[AffinePortRealization] = EMPTY_SLOT
            if geometry is not None and format_name is not None:
                layout = TensorLayout(tuple(geometry["shape"]), tuple(geometry["strides"]),
                                      geometry["offset"], tuple(geometry["storage_shape"]))
                declaration = sparse_attention_affine_port(
                    caller, sku, port, layout, format_name=format_name, dtype=canonical_format(value["dtype"]),
                    release=release, consumer_field=field,
                )
            candidates[field].append(declaration)
    return tuple(ports[0].value for ports in candidates.values() if len(ports) == 1 and ports[0].present)


def bind_float_sparse_attention(
    ops: list[OpSpec], outputs: Sequence[str], *, model: ModelSpec, plan: LayerPlan,
    views: Sequence[RequestView], runtime: Software | None,
) -> None:
    """Bind local indexed decode/draft to the shipping NoPE / floating sparse-attention caller."""
    arch = _resolve_arch(runtime)
    if (not native_fusion_active(runtime) or arch not in {"A3", "A5"}
            or plan.cache_kind != "dense" or plan.mla_variant != "latent_mla"
            or plan.noncausal_attention or plan.window):
        return
    resolved_fmt = cache_format(model, "mla_kv", plan=Slot.of(plan), phase="decode")
    cache_dtype = canonical_format(resolved_fmt.dtype)
    nope_sparse = plan.qk_rope_head_dim == 0 and bool(plan.indexer)
    is_float_cache = cache_dtype in {"bf16", "fp16"} and cache_dtype == canonical_format(model.kv_dtype)
    is_nope_c8 = nope_sparse and cache_dtype == "int8" and resolved_fmt.group_size == PACKED_C8_GROUP_SIZE
    if not (is_float_cache or is_nope_c8):
        return
    by_request = {view.request_id: view for view in views}
    output_ids = set(outputs)
    insertions: list[tuple[int, OpSpec]] = []
    for index, op in enumerate(ops):
        allowed_phases = {"decode", "draft"} if nope_sparse else {"decode"}
        if (op.op_id not in output_ids or op.phase not in allowed_phases or op.source_boundary
                or op.plan_required or (not is_nope_c8 and op.sharding.cp.value_or(1) != 1)):
            continue
        attention = op.execution.attention
        geometry = attention.indexed_attention_geometry
        if not geometry.present or not geometry.value.top_k.value_or(0):
            continue
        if is_float_cache and cache_dtype != canonical_format(op.dtype):
            continue
        rows = attention.query_rows.value_or(0)
        heads = attention.heads.value_or(0)
        if not rows or not heads or not (
            heads <= SFA_MAX_GENERIC_QUERY_GROUP_SIZE or heads == SFA_PADDED_QUERY_GROUP_SIZE
        ):
            continue
        request_shapes = tuple(
            RequestShapeRecord(request, (by_request[request].q_len, by_request[request].context))
            for request in op.requests if request in by_request
        )
        sequences = tuple(
            SequenceLengthPair(by_request[request].q_len, by_request[request].context + by_request[request].q_len)
            for request in op.requests if request in by_request
        ) or attention.sequences
        topk = geometry.value.top_k.value_or(int(plan.index_topk))
        if is_nope_c8:
            ops[index] = bind_nope_c8_attention_op(
                op, model=model, plan=plan, rows=rows, heads=heads, topk=topk,
                sequences=sequences, request_shapes=request_shapes,
            )
            continue
        if nope_sparse and arch == "A5":
            meta_op, bound_op = bind_nope_a5_sparse_mla_op(
                op, plan=plan, rows=rows, heads=heads, topk=topk,
                sequences=sequences, request_shapes=request_shapes,
            )
            insertions.append((index, meta_op))
            ops[index] = bound_op
            continue
        float_caller = cann_symbols.SparseFlashAttentionVllm if nope_sparse else cann_symbols.SparseFlashAttention
        ops[index] = replace(
            op, recipe=PAIRED_SFA_FLOAT_RECIPE,
            launch_shape=(rows, heads, plan.kv_lora_rank),
            ports=replace(op.ports, request_shapes=request_shapes, affine_realizations=_float_sfa_ports(
                op, ops, runtime, caller=float_caller,
            )),
            execution=replace(
                op.execution,
                lowering=replace(op.execution.lowering, native_kind=Slot.of(SymbolName(float_caller))),
                kernels=Slot.of(replace(
                    op.execution.kernels.value_or(KernelExecutionDeclarations()),
                    paired_float_sfa=Slot.of(True),
                )),
            ),
        )
    for offset, (idx, meta_op) in enumerate(insertions):
        ops.insert(idx + offset, meta_op)


def paired_sfa_attention_batch(
    b: _PairedSfaBuilder, outputs: list[str], views: Sequence[RequestView], *, plan: LayerPlan, heads: int,
    local_heads: int, cp: int, rows: int, runtime: Software | None = None,
    pcp_factor: int = 1, tp_gather: int = 1, dp_width: int = 1,
    peer_rows: Sequence[int] | None = None, local_dp_pos: int = 0,
    interleave: int | None = None,
) -> list[str]:
    """Batch paired-SFA decode ops and emit fused DCP output exchange + LSE combine."""
    ids = set(outputs)
    members = [op for op in b.ops if op.op_id in ids]
    if not members:
        return outputs
    anchor = members[0]
    resolved = cache_format(b.model, "mla_kv")
    fp8 = resolved.dtype in FP8_FORMATS and plan.indexer
    packed = (packed_sfa_geometry(heads, plan, views, cp,
                                  cache_dtype=resolved.dtype, cache_fmt=resolved,
                                  runtime=runtime, interleave=interleave)
              if plan.indexer else None)
    native_packed = fp8 or packed is not None
    if native_packed and (b.model.activation_dtype != "bf16"
                          or not 1 <= heads <= MAX_HEADS):
        raise ModelingError("fp8_qsfa_requires_bf16_queries_and_native_head_domain")
    shape = (sum(view.q_len for view in views), heads, plan.kv_lora_rank)
    out_bytes = dtype_bytes(b.model.activation_dtype)
    phys_rows = max(shape[0], sum(peer_rows) if peer_rows is not None else rows * max(1, dp_width))
    # Upstream ``device_op.py:674-684``: non-quantized BF16 SFA accepts 1..64 or 128
    # query heads, zero-padding intermediate head counts (e.g. 96 -> 128) for the
    # kernel call and slicing output/LSE back to ``heads``.
    pad_bf16_heads = (
        not native_packed and bool(plan.indexer)
        and SFA_MAX_GENERIC_QUERY_GROUP_SIZE < heads < SFA_PADDED_QUERY_GROUP_SIZE
    )
    launch_heads = SFA_PADDED_QUERY_GROUP_SIZE if pad_bf16_heads else heads
    physical_shape = (phys_rows, launch_heads, plan.kv_lora_rank)
    padding_output = max(0, phys_rows - shape[0]) * heads * plan.kv_lora_rank * out_bytes
    statistics = phys_rows * heads * 2 * FP32_BYTES if native_packed or cp > 1 else 0
    extra_output = statistics + padding_output
    sequences = packed.sequences if packed is not None else tuple(
        SequenceLengthPair(view.q_len, view.context + view.q_len) for view in views
    )
    index_geometry = AttentionIndexGeometry(
        query_rows=Slot.of(shape[0]), logical_heads=Slot.of(heads), physical_heads=Slot.of(launch_heads),
        head_dim=Slot.of(plan.kv_lora_rank), context_partitions=Slot.of(cp),
        top_k=Slot.of(packed.topk if packed is not None else int(plan.index_topk)),
        kv_lengths=tuple(pair.context for pair in sequences),
    )
    attention = anchor.execution.attention
    attention_view = attention.attention_tensor_view.value_or(AttentionTensorView())
    attention_view = replace(
        attention_view, query_layout=Slot.of("TND"), kv_layout=Slot.of("PA_BSND"),
        output=Slot.of(TensorGeometry(
            PortName("output"), Slot.of(DTypeCode(b.model.activation_dtype)), Slot.of(physical_shape),
        )),
    )
    recipe = (
        PAIRED_INT8_C8_SFA_IMPLEMENTATION if packed is not None else
        PAIRED_FP8_QSFA_IMPLEMENTATION if fp8 else PAIRED_SFA_FLOAT_RECIPE
    )
    kernel = SymbolName(PACKED_KERNEL if native_packed else "mla_attention")
    native_contract = Slot.of(NativeAttentionContract(
        abi=kernel,
        geometry=AttentionKernelSpec(
            variant="mla_decode", query_tokens=shape[0], num_q_heads=launch_heads,
            head_dim=plan.kv_lora_rank + plan.qk_rope_head_dim, v_head_dim=plan.kv_lora_rank,
            sequences=tuple((pair.query, pair.context) for pair in sequences),
            batch_size=len(sequences), return_lse=bool(statistics), kv_dtype=parse_dtype_code(resolved.dtype),
            query_dtype=parse_dtype_code(b.model.activation_dtype),
            output_dtype=parse_dtype_code(b.model.activation_dtype),
            fa_quant_mode="int8_c8" if packed is not None else "fp8" if fp8 else "none",
            mla=Slot.of(MlaParams(
                plan.kv_lora_rank, q_lora_rank=plan.q_lora_rank,
                qk_nope_head_dim=plan.qk_nope_head_dim, qk_rope_head_dim=plan.qk_rope_head_dim,
                v_head_dim=plan.kv_lora_rank, head_padding_to=launch_heads,
            )),
            paged=Slot.of(PagedAttentionParams(selected_tokens=index_geometry.top_k)),
            cp=Slot.of(ContextParallelParams(
                pcp_degree=pcp_factor, dcp_degree=cp,
                cp_rank=packed.critical_rank if packed is not None else 0,
                cp_mode="dcp_gather" if cp > 1 else "none",
            )),
        ),
    ))
    geometry = native_contract.value.geometry
    local_pairs = geometry.visible_pairs()
    if local_pairs is None:
        raise ModelingError("paired_sfa_requires_sequence_geometry")
    qk_width, value_width = geometry.arithmetic_widths()
    flops = 2 * local_pairs * launch_heads * (qk_width + value_width)
    traffic = attention.attention_traffic_plan.map(lambda plan: replace(
        plan, sequences=sequences, local_pairs=Slot.of(local_pairs), score_flops=Slot.of(flops),
        physical_query_rows=Slot.of(phys_rows), physical_heads=Slot.of(launch_heads),
    ))
    batch = replace(
        anchor, op_id=b.prefix + ".latent_attention_batch",
        recipe=recipe,
        source_boundary="kernel" if native_packed else "",
        semantic_shape=shape, local_shape=shape, padded_shape=physical_shape,
        launch_shape=physical_shape,
        deps=tuple(dict.fromkeys((dep for op in members for dep in op.deps), False)),
        flops=flops, vector_ops=SOFTMAX_VECTOR_OPS_PER_PAIR * local_pairs * launch_heads,
        hbm_bytes=sum(op.hbm_bytes for op in members) + extra_output,
        mte2_bytes=sum(op.mte2_bytes for op in members),
        mte3_bytes=sum(op.mte3_bytes for op in members) + extra_output,
        execution=replace(
            anchor.execution,
            lowering=replace(
                anchor.execution.lowering,
                program_kind=Slot.of(op_enums.parse_program_kind("indexed_attention" if packed is not None else "paired_latent_attention")),
                kernel=Slot.of(kernel),
                source=Slot.of(DeclarationSource(
                    name=recipe, repository=_PAIRED_SFA_DEVICE_SOURCE.repository,
                    revision=_PAIRED_SFA_DEVICE_SOURCE.revision, path=_PAIRED_SFA_DEVICE_SOURCE.relative_path,
                    sha256=_PAIRED_SFA_DEVICE_SOURCE.source_sha256,
                )),
            ),
            attention=replace(
                attention, sequences=sequences, physical_query_rows=Slot.of(phys_rows),
                local_pairs=Slot.of(local_pairs), attention_traffic_plan=traffic,
                paired_sfa=Slot.of(index_geometry) if packed is not None else EMPTY_SLOT,
                indexed_attention_geometry=Slot.of(index_geometry) if native_packed else EMPTY_SLOT,
                attention_tensor_view=Slot.of(attention_view), attention_contract=native_contract,
            ),
            kernels=Slot.of(replace(
                anchor.execution.kernels.value_or(KernelExecutionDeclarations()),
                paired_float_sfa=Slot.of(bool(plan.indexer and not native_packed)),
                lse_write_bytes=Slot.of(float(statistics)),
            )),
        ),
        sharding=replace(anchor.sharding, cp=Slot.of(cp), local_heads=Slot.of(local_heads)),
    )
    if recipe == PAIRED_SFA_FLOAT_RECIPE:
        batch = batch.with_ports(replace(batch.ports, affine_realizations=_float_sfa_ports(
            batch, b.ops, runtime, caller=_CUSTOM_SFA_CALLER,
        )))
    b.ops[:] = [op for op in b.ops if op.op_id not in ids]
    b.ops.append(batch)
    if cp <= 1:
        return [batch.op_id]
    eff_tp = tp_gather if (pcp_factor * tp_gather * dp_width == cp) else cp
    eff_pcp = pcp_factor if (pcp_factor * tp_gather * dp_width == cp) else 1
    eff_dp = dp_width if (pcp_factor * tp_gather * dp_width == cp) else 1
    merged = emit_dcp_output_exchange_combine(
        b.ops, prefix=b.prefix, stage=b.common["stage"], layer=plan.index,
        requests=b.common["requests"], mode=b.common["phase"],
        deps=(batch.op_id,), rows=rows, local_heads=local_heads,
        v_dim=plan.kv_lora_rank, act_dtype=b.model.activation_dtype,
        pcp_factor=eff_pcp, tp_gather=eff_tp, dp_width=eff_dp,
        lse_in_bytes=2 * FP32_BYTES,
        peer_rows=peer_rows, local_dp_pos=local_dp_pos,
    )
    return [merged]


def _dcp_lse_admit_bytes(
    view: AdmissionMemoryView,
    *,
    buf_id: str,
    nbytes: int | float,
    direction: Literal["read", "write"],
    private_workspace: bool,
    live_out: bool,
) -> float:
    """Admit one contiguous LSE chain access through canonical ``AdmissionMemoryView``."""
    from mindie_agent.sim.prediction.runtime.memory_physics import (
        DEFAULT_SECTOR_BYTES,
        AddressRun,
        AddressRunPlan,
        MemoryAccessPattern,
        ReuseKey,
        VisibilityContract,
    )
    nbytes_int = int(round(nbytes))
    if nbytes_int <= 0:
        return 0.0
    plan = AddressRunPlan(
        (AddressRun(0, 1, nbytes_int, nbytes_int),),
        alignment_bytes=1,
        sector_bytes=Slot.of(DEFAULT_SECTOR_BYTES),
    )
    pattern = MemoryAccessPattern(
        tensor_id=buf_id,
        version=0,
        die=0,
        owner=0,
        direction=direction,
        pipe="mte2_aiv" if direction == "read" else "mte3",
        logical_bytes=nbytes_int,
        runs=plan,
        reuse_key=Slot.of(ReuseKey(0, buf_id, 0, "dcp_lse_eager")),
        visibility=VisibilityContract(
            live_out=live_out,
            private_workspace=private_workspace,
        ),
    )
    _, miss = view.admit_access(pattern, Slot.of(nbytes_int))
    evicted_wb = sum(wb.bytes for wb in view.drain_writebacks(0))
    return float(miss + evicted_wb)


def expand_dcp_lse_eager_kernels(
    op: OpSpec, *, l2_bytes: int, include_stack: bool = False, local_ids: bool = False,
) -> tuple[OpSpec, ...]:
    """Expand a ``dcp_lse_merge`` call into the 9-kernel eager LSE combine chain."""
    from mindie_agent.sim.prediction.runtime.l2_residency import AdmissionMemoryView
    from mindie_agent.sim.prediction.runtime.memory_physics import ReuseKey

    cp = max(2, op.sharding.cp.value_or(2))
    shape = tuple(int(d) for d in (op.local_shape or op.semantic_shape or (1, 1, 1)))
    if len(shape) >= 3:
        rows, heads, dim = max(1, shape[0]), max(1, shape[1]), max(1, shape[2])
    elif len(shape) == 2:
        rows, heads, dim = 1, max(1, shape[0]), max(1, shape[1])
    else:
        rows, heads, dim = 1, 1, max(1, shape[0])
    op_dtype = str(op.dtype or "").strip()
    if not op_dtype:
        raise ModelingError("dcp_lse_merge_dtype_required")
    out_bytes = dtype_bytes(op_dtype)
    n_lse = cp * rows * heads
    n_out = cp * rows * heads * dim
    lse_b = n_lse * FP32_BYTES
    red_lse_b = rows * heads * FP32_BYTES
    ol_in_b = n_out * out_bytes
    ol_fp32_b = n_out * FP32_BYTES
    res_fp32_b = rows * heads * dim * FP32_BYTES
    res_out_b = rows * heads * dim * out_bytes

    def _cid(suffix: str) -> str:
        return suffix if local_ids else f"{op.op_id}.{suffix}"

    base_deps = () if local_ids else tuple(op.deps)
    # Each tuple: (suffix, deps, dt, numel, vops, reads, write_spec, retire_bufs, vsub)
    # reads: tuple[(buf_id, bytes)]; write_spec: (buf_id, bytes, private_workspace, live_out)
    specs: list[tuple[
        str, tuple[str, ...], str, int, int,
        tuple[tuple[str, int | float], ...], tuple[str, int | float, bool, bool],
        tuple[str, ...], str,
    ]] = []
    amax_deps: tuple[str, ...]
    mul_deps: tuple[str, ...]
    if include_stack:
        specs.append((
            "lse_stack", base_deps, "fp32", n_lse, n_lse,
            (("lse_in", lse_b),), ("lse_buf", lse_b, True, False), (), "",
        ))
        amax_deps, lse_key = (_cid("lse_stack"),), "lse_buf"
    else:
        amax_deps, lse_key = base_deps, "lse_in"
    specs.extend((
        ("amax", amax_deps, "fp32", n_lse, n_lse,
         ((lse_key, lse_b),), ("red_lse", red_lse_b, True, False), (), ""),
        ("sub", (_cid("amax"),), "fp32", n_lse, n_lse,
         ((lse_key, lse_b), ("red_lse", red_lse_b)), ("sub_lse", lse_b, True, False),
         ("red_lse", *(() if lse_key == "lse_in" else ("lse_buf",))), ""),
        ("exp", (_cid("sub"),), "fp32", n_lse, ATTENTION_UPDATE_LSE_EXP_OPS * n_lse,
         (("sub_lse", lse_b),), ("exp_lse", lse_b, True, False), ("sub_lse",), ""),
        ("wsum", (_cid("exp"),), "fp32", n_lse, n_lse,
         (("exp_lse", lse_b),), ("wsum_lse", red_lse_b, True, False), (), ""),
        ("wdiv", (_cid("wsum"),), "fp32", n_lse, n_lse,
         (("exp_lse", lse_b), ("wsum_lse", red_lse_b)), ("weights", lse_b, True, False),
         ("exp_lse", "wsum_lse"), ""),
        ("cast32", (_cid("wdiv"),), "fp32", n_out, n_out,
         (("ol_in", ol_in_b),), ("ol_fp32", ol_fp32_b, True, False), (), ""),
    ))
    if include_stack:
        specs.append((
            "o_stack", (_cid("cast32"),), "fp32", n_out, n_out,
            (("ol_fp32", ol_fp32_b),), ("ol_stacked", ol_fp32_b, True, False),
            ("ol_fp32",), "",
        ))
        mul_deps, ol_key = (_cid("o_stack"),), "ol_stacked"
    else:
        mul_deps, ol_key = (_cid("cast32"),), "ol_fp32"
    specs.extend((
        ("mul", mul_deps, "fp32", n_out, n_out,
         ((ol_key, ol_fp32_b), ("weights", lse_b)), ("mul_out", ol_fp32_b, True, False),
         (ol_key, "weights"), "broadcast_elementwise"),
        ("osum", (_cid("mul"),), "fp32", n_out, n_out,
         (("mul_out", ol_fp32_b),), ("res_fp32", res_fp32_b, True, False),
         ("mul_out",), "outer_axis_reduction"),
        ("cast16", (_cid("osum"),), op_dtype, rows * heads * dim, rows * heads * dim,
         (("res_fp32", res_fp32_b),), ("res_out", res_out_b, False, True),
         ("res_fp32",), ""),
    ))
    l2_view = AdmissionMemoryView({0: max(0, int(l2_bytes))})
    emitted: list[OpSpec] = []
    for suffix, deps, dt, numel, vops, reads, write_spec, retire_bufs, vsub in specs:
        rd_total = sum(nb for _, nb in reads)
        wr_buf, wr_total, priv_ws, live_out = write_spec
        hbm_total = 0.0
        for r_buf, r_nb in reads:
            hbm_total += _dcp_lse_admit_bytes(
                l2_view, buf_id=r_buf, nbytes=r_nb, direction="read",
                private_workspace=False, live_out=False,
            )
        hbm_total += _dcp_lse_admit_bytes(
            l2_view, buf_id=wr_buf, nbytes=wr_total, direction="write",
            private_workspace=priv_ws, live_out=live_out,
        )
        for dead_buf in retire_bufs:
            l2_view.retire_workspace(ReuseKey(0, dead_buf, 0, "dcp_lse_eager"))
        emitted.append(OpSpec(
            _cid(suffix), "vector", op.phase, op.stage, op.layer, op.requests,
            (numel,), (numel,), (numel,), (numel,),
            deps=deps, dtype=dt, stream=op.stream,
            vector_ops=float(vops), mte2_bytes=float(rd_total), mte3_bytes=float(wr_total),
            hbm_bytes=hbm_total,
            sharding=replace(op.sharding, cp=Slot.of(cp)),
            execution=replace(
                op.execution, lowering=OpLoweringContract(
                    program_execution=Slot.of(NativeProgramExecution(execution_class=Slot.of("aiv_only"))),
                    vector_submode=Slot.of(op_enums.parse_vector_submode(vsub)) if vsub else EMPTY_SLOT,
                ),
            ),
            precision_abi=op.precision_abi,
        ))
    return tuple(emitted)


def expand_dcp_merge_call(op: OpSpec) -> tuple[OpSpec, ...]:
    return expand_dcp_lse_eager_kernels(op, l2_bytes=0, local_ids=True)
