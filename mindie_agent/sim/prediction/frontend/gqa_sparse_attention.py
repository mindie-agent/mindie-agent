# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit GQA sparse selection metadata and QSA FIA calls."""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.attention_common import _long_selected_pairs
from mindie_agent.sim.catalog.context_parallel import owned_positions
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import ControlEdgeRecord, OpPortContract, SequenceLengthPair
from mindie_agent.sim.ir.op_domain_contracts import (
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.attention_prefix_reads import (
    annotate_sparse_prefix_unknown_logical,
)
from mindie_agent.sim.prediction.frontend.fia_host_policy import FIA_PREFILL_NATIVE_KIND
from mindie_agent.sim.prediction.frontend.gqa_cache_builders import _view_store_q
from mindie_agent.sim.prediction.frontend.indexer_call_geometry import (
    is_qsa_pooled_indexer,
    is_region_csa_indexer,
)
from mindie_agent.sim.prediction.frontend.partial_attention_builders import (
    _logical_bytes,
    _logical_role,
    _vector_node_logical,
)
from mindie_agent.sim.prediction.frontend.sparse_builders import is_block_msa_indexer
from mindie_agent.sim.prediction.fusion_regions import node_primary_dtype
from mindie_agent.sim.prediction.lowering import is_raw_eager
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.prediction.values.rewrite import set_input_ports_logical
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef

from .fia_host_policy import supports_gbsa_metadata_reuse

_MSA_METADATA_SOURCE = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="f76408ca5744871adfe43a15a31a458d973b45fd",
    relative_path="vllm_ascend/models/minimax_m3/ops/msa_m3_npu.py",
    source_sha256="7c9f5a12ef951ef05a0df99997b7949296e0838467abd9cc5c00019e83884383",
).to_declaration("_build_generic_block_sparse_attention_metadata")

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Protocol

    from mindie_agent.sim.prediction.frontend.software_bindings import Selection
    from mindie_agent.sim.prediction.operators.attention.leaf import AttentionPolicy
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.workload import RequestView

    class _QsaRequestNodeBuilder(Protocol):
        def __call__(
            self, orig_idx: int, view: RequestView, pairs: float,
            v_pairs: list[float], v_sweeps: list[int], local_pairs: float,
            view_sweeps: int, local_rows: int, eff_cp: int, /, *,
            chunked_pf_pcp: bool, cp_rank: int, physical_rank: int | None,
            selected_rows: int, op_id_override: str, deps_override: tuple[str, ...],
            selection_bytes_override: float, native_kind_override: str,
            topk_override: int,
        ) -> tuple[LogicalOpNode, float, float]: ...


def _qsa_view_uses_fia(view: RequestView) -> bool:
    """Upstream ``qwen4_exp/attention_dispatch.py:27-46`` request-level FIA predicate."""
    if view.padding or str(view.phase) != "prefill":
        return False
    q_len = max(0, int(view.global_q_len or view.q_len or 0))
    context = max(0, int(view.context or 0))
    kv_len = max(q_len, context + q_len, int(view.kv_len or 0))
    fits = kv_len <= QSA_FIA_MAX_LOGICAL_KV_LENGTH
    crosses = (
        kv_len > QSA_FIA_MAX_LOGICAL_KV_LENGTH
        and (kv_len - q_len) < QSA_FIA_MAX_LOGICAL_KV_LENGTH
    )
    return fits or crosses


def _sparse_gqa_native_kind(
    plan: LayerPlan | None, *, mode: str, eff_topk: int, topk_id: str | None,
    view: RequestView | None = None,
) -> str:
    if eff_topk <= 0 or not topk_id:
        return ""
    if is_block_msa_indexer(plan) or is_region_csa_indexer(plan):
        return GBSA_NATIVE_KIND
    if is_qsa_pooled_indexer(plan):
        if view is not None:
            return FIA_PREFILL_NATIVE_KIND if _qsa_view_uses_fia(view) else GBSA_NATIVE_KIND
        return FIA_PREFILL_NATIVE_KIND if mode == "prefill" else GBSA_NATIVE_KIND
    return ""


def _qsa_row_store_node_logical(
    base: LogicalOpNode, op_id: str, deps: tuple[str, ...], *, shape: tuple[int, ...],
) -> LogicalOpNode:
    return _vector_node_logical(
        op_id=op_id, deps=deps, stage=base.stage, layer=base.layer_idx, requests=base.requests,
        phase=base.role, family=base.semantic_kind, dtype=node_primary_dtype(base).value,
        shape=shape, ports=base.ports, quant=base.quant, execution=base.execution,
        quant_role=base.quant_role,
    )


def _split_qsa_row_stores_logical(
    nodes: list[LogicalOpNode], *, prefix: str, plan: LayerPlan, views: Sequence[RequestView],
    kv_heads: int, head_dim: int, padded_tokens: int,
    quant: QuantSpec | None, runtime: Software | None,
) -> None:
    """Split combined K/V and dual-page QSA stores into 4 row-store ``LogicalOpNode`` kernels."""
    ver = str(runtime.stack_version or "").strip().lower() if runtime is not None else ""
    if (not is_qsa_pooled_indexer(plan) or runtime is None or is_raw_eager(runtime)
            or quant is None or not quant.kv_dtype or str(quant.kv_dtype).strip().lower() == "mxfp8"
            or not ("v0." in ver or "nightly" in ver)):
        return
    live = tuple(v for v in views if not v.padding)
    rows = max(sum(int(v.physical_q_len) for v in views), int(padded_tokens), 1)
    qsa_nk = Slot.of(SymbolName(QSA_STORE_ROWS_NATIVE_KIND))
    cache_id, cache_k_id = f"{prefix}.cache", f"{prefix}.cache_k"
    if not any(node.op_id == cache_k_id for node in nodes):
        c_idx = next((i for i, node in enumerate(nodes) if node.op_id == cache_id), None)
        if c_idx is not None and nodes[c_idx].execution.lowering.native_kind == qsa_nk:
            base = nodes[c_idx]
            shape = (rows, max(1, kv_heads), max(1, head_dim))
            nodes[c_idx : c_idx + 1] = [
                _qsa_row_store_node_logical(base, cache_k_id, base.data_deps, shape=shape),
                _qsa_row_store_node_logical(base, cache_id, (*base.data_deps, cache_k_id), shape=shape),
            ]
    idx_id, idx_raw_id = f"{prefix}.index_store", f"{prefix}.index_store_raw"
    if not any(node.op_id == idx_raw_id for node in nodes):
        i_idx = next((i for i, node in enumerate(nodes) if node.op_id == idx_id), None)
        if i_idx is not None and nodes[i_idx].execution.lowering.native_kind == qsa_nk:
            ratio = max(1, int(plan.compress_ratio or QSA_DEFAULT_COMPRESS_RATIO))
            width = max(1, int(plan.index_dim or head_dim))
            total_rows = max(sum(int(v.q_len) for v in live), int(padded_tokens), 1)
            raw_rows = sum(min(max(0, int(v.q_len)), 2 * ratio) for v in live)
            comp_rows = sum(max(0, (int(v.context) + max(0, int(v.q_len))) // ratio - int(v.context) // ratio) for v in live)
            base = nodes[i_idx]
            nodes[i_idx : i_idx + 1] = [
                _qsa_row_store_node_logical(base, idx_raw_id, base.data_deps, shape=(max(1, raw_rows), 1, width)),
                _qsa_row_store_node_logical(base, idx_id, (*base.data_deps, idx_raw_id), shape=(max(total_rows, comp_rows), 1, width)),
            ]


def _emit_gbsa_metadata_if_needed_logical(
    nodes: list[LogicalOpNode], *, prefix: str, stage: int, plan: LayerPlan,
    requests: tuple[str, ...], mode: str, views: Sequence[RequestView],
    topk_id: str | None, eff_topk: int, sel_topk: int, selected: Selection | None,
    local_heads: int, kv_heads: int, head_dim: int, padded_tokens: int,
    quant: QuantSpec | None, runtime: Software | None = None, machine: Hardware | None = None,
    gbsa_metadata_cache: dict[tuple[int, int, int, int, int, int, int, str], str] | None = None,
) -> str | None:
    """Emit AI_CPU ``GenericBlockSparseAttentionMetadata`` natively via ``emit_logical_nodes``."""
    if selected or eff_topk <= 0 or not topk_id or (quant is not None and quant.kv_dtype == "mxfp8"):
        return None
    qsa = is_qsa_pooled_indexer(plan)
    block_msa = is_block_msa_indexer(plan)
    region_csa = is_region_csa_indexer(plan)
    if qsa:
        _split_qsa_row_stores_logical(
            nodes, prefix=prefix, plan=plan, views=views, kv_heads=kv_heads,
            head_dim=head_dim, padded_tokens=padded_tokens, quant=quant, runtime=runtime,
        )
        non_pad_all = tuple(v for v in views if not v.padding)
        gbsa_non_pad = tuple(v for v in non_pad_all if not _qsa_view_uses_fia(v))
        if not gbsa_non_pad:
            return None
        meta_views = views if len(gbsa_non_pad) == len(non_pad_all) else gbsa_non_pad
        eff_padded = padded_tokens if len(meta_views) == len(views) else sum(int(v.physical_q_len) for v in meta_views)
    elif block_msa or region_csa:
        meta_views = views
        eff_padded = padded_tokens
    else:
        return None
    non_pad = tuple(v for v in meta_views if not v.padding)
    q_lens = {int(v.q_len) for v in non_pad}
    uniform_decode = (
        mode == "decode"
        and bool(non_pad)
        and len(q_lens) <= 1
        and all(v.phase == "decode" for v in non_pad)
    )
    if (
        qsa
        and not is_raw_eager(runtime)
        and mode in {"decode", "draft_decode", "verify"}
        and bool(non_pad)
        and len(q_lens) <= 1
        and all(v.phase in {"decode", "draft_decode", "verify"} for v in non_pad)
    ):
        return None
    batch = max(1, len(meta_views))
    phys_q = max(sum(int(v.physical_q_len) for v in meta_views), int(eff_padded))
    max_q = max((int(v.q_len) for v in non_pad), default=1)
    raw_kv_dtype = quant.kv_dtype if quant is not None else ""
    if not raw_kv_dtype:
        raise ModelingError("gbsa_metadata_requires_explicit_kv_dtype")
    kv_dtype = str(raw_kv_dtype)
    can_reuse = (
        gbsa_metadata_cache is not None
        and uniform_decode
        and block_msa
        and supports_gbsa_metadata_reuse(runtime, machine)
    )
    reuse_key = (
        (int(stage), local_heads, kv_heads, head_dim, sel_topk, max_q, phys_q, kv_dtype)
        if can_reuse else None
    )
    if gbsa_metadata_cache is not None and reuse_key is not None and reuse_key in gbsa_metadata_cache:
        return gbsa_metadata_cache[reuse_key]
    meta_reqs = tuple(v.request_id for v in meta_views) if meta_views else requests
    index_width = sel_topk + (1 if region_csa else 0)
    count_shape = (kv_heads, phys_q)
    symbol = SymbolName(GBSA_META_NATIVE_KIND)
    output = TensorGeometry(
        PortName("metadata"), dtype=Slot.of(DTypeCode("int32")),
        shape=Slot.of((GBSA_METADATA_TOTAL_WORDS,)), storage_bytes=Slot.of(GBSA_METADATA_OUTPUT_BYTES),
    )
    call = NativeCallDeclaration(
        abi_id=Slot.of(symbol.value),
        source=Slot.of(_MSA_METADATA_SOURCE) if block_msa else EMPTY_SLOT,
        caller=Slot.of(symbol.value), batch=Slot.of(batch), query_rows=Slot.of(phys_q),
        kv_rows=Slot.of(max((int(v.kv_len) for v in non_pad), default=0)),
        native_kinds=(symbol.value,), outputs=(output,),
        inputs=(
            TensorGeometry(PortName("sparse_block_idx"), dtype=Slot.of(DTypeCode("int32")),
                           shape=Slot.of((*count_shape, index_width))),
            TensorGeometry(PortName("sparse_block_count"), dtype=Slot.of(DTypeCode("int32")),
                           shape=Slot.of(count_shape)),
        ),
    )
    ssa = LogicalGraphBuilder(
        layer_idx=plan.index, role=_logical_role(mode), stage=stage, requests=meta_reqs,
    )
    ssa_inputs = tuple(
        (geom.port, ssa.input(geom.port.value, geom.shape.value, geom.dtype.value))
        for geom in call.inputs
    )
    ssa.attention_metadata(
        ssa_inputs, metadata_call=call, heads=local_heads, head_dim=head_dim,
        sel_topk=sel_topk, region_csa=region_csa,
        extra_deps=(NodeId(topk_id),) if topk_id else (),
        name=f"{prefix}.gbsa_metadata",
    )
    (meta_node,) = ssa.emit_logical_nodes()
    meta_node = replace(
        meta_node,
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                kernel=Slot.of(symbol), native_kind=Slot.of(symbol), execution_core=Slot.of("aicpu"),
                invocation_class=Slot.of("aicpu"), metadata_call=Slot.of(call), metadata_batch=Slot.of(batch),
            ),
            attention=OpAttentionContract(
                heads=Slot.of(local_heads), head_dim=Slot.of(head_dim), sel_topk=Slot.of(sel_topk),
                region_csa=Slot.of(region_csa),
            ),
        ),
    )
    nodes.append(meta_node)
    ready_id = meta_node.op_id
    if reuse_key is not None:
        publish = _vector_node_logical(
            op_id=f"{prefix}.gbsa_metadata_publish", deps=(meta_node.op_id,),
            stage=stage, layer=plan.index, requests=requests, phase=mode,
            family="copy", dtype="int32", shape=(GBSA_METADATA_TOTAL_WORDS,),
            execution=OpExecutionContract(memory=OpMemoryContract(metadata_buffer_publication=Slot.of(True))),
        )
        nodes.append(publish)
        ready_id = publish.op_id
        if gbsa_metadata_cache is not None:
            gbsa_metadata_cache[reuse_key] = ready_id
    return ready_id


def _slice_query_ranges(
    ranges: tuple[tuple[int, int], ...], limit: int,
) -> list[tuple[tuple[int, int], ...]]:
    """Partition logical query ranges into mask-budgeted tiles of <= ``limit`` tokens."""
    tiles: list[tuple[tuple[int, int], ...]] = []
    cur: list[tuple[int, int]] = []
    step = max(1, int(limit))
    rem = step
    for begin, end in ranges:
        pos = begin
        while pos < end:
            take = min(end - pos, rem)
            cur.append((pos, pos + take))
            pos += take
            rem -= take
            if rem == 0:
                tiles.append(tuple(cur))
                cur = []
                rem = step
    if cur:
        tiles.append(tuple(cur))
    return tiles


def _emit_qsa_fia_tile_logical(
    nodes: list[LogicalOpNode], *, fia_id: str, orig_idx: int, tile_view: RequestView, tile_q: int,
    mask_kv_length: int, pairs: float, v_pairs: list[float], v_sweeps: list[int],
    local_pairs: float, view_sweeps: int, local_rows: int, sel_rows: int,
    logical_selected_pairs: float, eff_cp: int, chunked_pf_pcp: bool, sel_r: int,
    eff_phys_rank: int | None, stage: int, plan: LayerPlan, mode: str, model: ModelSpec,
    heads: int, v_width: int, sel_topk: int, topk_id: str | None, store_ids: tuple[str, ...],
    q_prod: str, runtime: Software | None, request_node: _QsaRequestNodeBuilder,
) -> str:
    """Emit one QSA FIA query tile purely as SSA ``LogicalOpNode`` records."""
    req = (tile_view.request_id,)
    mask_bytes = tile_q * mask_kv_length
    mask_words = mask_kv_length // QSA_FIA_MASK_WORD_BYTES
    groups = max(0, int(sel_topk))
    update_width = ((groups + 1 + QSA_FIA_UPDATE_ALIGN - 1) // QSA_FIA_UPDATE_ALIGN) * QSA_FIA_UPDATE_ALIGN
    scatter_shape = (tile_q, mask_words + update_width)
    mask_init = _vector_node_logical(
        op_id=f"{fia_id}.qsa_fia_mask_init",
        deps=(topk_id,) if topk_id else (),
        control_deps=(topk_id,) if topk_id else (),
        stage=stage, layer=plan.index, requests=req, phase=mode,
        family="fill", dtype="int32", shape=(tile_q, mask_words),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(native_kind=Slot.of(SymbolName(QSA_FIA_MASK_INIT_NATIVE_KIND))),
        ),
        ports=OpPortContract(
            control_edges=Slot.of((ControlEdgeRecord(NodeId(topk_id)),) if topk_id else ()),
            output_layout=Slot.of(TensorLayoutDeclaration(
                shape=Slot.of((tile_q, mask_words)), storage_shape=Slot.of(scatter_shape),
                strides=(scatter_shape[-1], 1),
            )),
        ),
    )
    nodes.append(mask_init)
    prep_deps = (topk_id, mask_init.op_id) if topk_id else (mask_init.op_id,)
    prep_outputs = (
        TensorSpec("scatter_indices", (tile_q, update_width), DTypeCode.INT64, _logical_bytes((tile_q, update_width), DTypeCode.INT64)),
        TensorSpec("updates", (tile_q, update_width), DTypeCode.INT32, _logical_bytes((tile_q, update_width), DTypeCode.INT32)),
        TensorSpec("has_selection", (tile_q,), DTypeCode.BOOL, _logical_bytes((tile_q,), DTypeCode.BOOL)),
    )
    mask_prep = _vector_node_logical(
        op_id=f"{fia_id}.qsa_fia_mask_prep",
        deps=prep_deps, control_deps=(mask_init.op_id,),
        stage=stage, layer=plan.index, requests=req, phase=mode,
        family="elementwise", dtype="int32", shape=(tile_q, update_width),
        outputs=prep_outputs,
        execution=OpExecutionContract(
            lowering=OpLoweringContract(native_kind=Slot.of(SymbolName(QSA_FIA_MASK_PREP_NATIVE_KIND))),
        ),
        ports=OpPortContract(
            control_edges=Slot.of((ControlEdgeRecord(NodeId(mask_init.op_id)),)),
            compact_indices_shape=Slot.of((tile_q, groups + QSA_FIA_RESIDUAL_SLOTS)),
            output_count=Slot.of(len(prep_outputs)),
            tensor_outputs=(
                TensorGeometry(PortName("scatter_indices"), dtype=Slot.of(DTypeCode.INT64),
                               shape=Slot.of((tile_q, update_width))),
                TensorGeometry(PortName("updates"), dtype=Slot.of(DTypeCode.INT32),
                               shape=Slot.of((tile_q, update_width))),
                TensorGeometry(PortName("has_selection"), dtype=Slot.of(DTypeCode.BOOL), shape=Slot.of((tile_q,))),
            ),
        ),
    )
    nodes.append(mask_prep)
    mask_scatter = _vector_node_logical(
        op_id=f"{fia_id}.qsa_fia_mask_scatter",
        deps=(mask_init.op_id, mask_prep.op_id),
        stage=stage, layer=plan.index, requests=req, phase=mode,
        family="elementwise", dtype="int32", shape=scatter_shape,
        execution=OpExecutionContract(
            lowering=OpLoweringContract(native_kind=Slot.of(SymbolName(QSA_FIA_MASK_SCATTER_NATIVE_KIND))),
        ),
    )
    nodes.append(set_input_ports_logical(mask_scatter, (
        {"op": mask_prep.op_id, "output": name} for name in ("scatter_indices", "updates")
    )))
    mask_copy = _vector_node_logical(
        op_id=f"{fia_id}.qsa_fia_mask_copy",
        deps=(mask_scatter.op_id,),
        stage=stage, layer=plan.index, requests=req, phase=mode,
        family="copy", dtype="int32", shape=(tile_q, mask_words),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                native_kind=Slot.of(SymbolName(QSA_FIA_MASK_COPY_NATIVE_KIND)),
                tensor_copy_kind=Slot.of("contiguous_copy"),
            ),
        ),
    )
    nodes.append(mask_copy)
    fia_deps = tuple({dep: None for dep in (*store_ids, mask_copy.op_id, q_prod)})
    fia_node, _, _ = request_node(
        orig_idx, tile_view, pairs, v_pairs, v_sweeps, local_pairs,
        view_sweeps, local_rows, eff_cp, chunked_pf_pcp=chunked_pf_pcp,
        cp_rank=sel_r, physical_rank=eff_phys_rank, selected_rows=sel_rows,
        op_id_override=fia_id, deps_override=fia_deps,
        selection_bytes_override=float(mask_bytes),
        native_kind_override=FIA_PREFILL_NATIVE_KIND,
        topk_override=0,
    )
    fia_node = replace(
        fia_node,
        execution=replace(
            fia_node.execution,
            attention=replace(
                fia_node.execution.attention, logical_pairs=Slot.of(logical_selected_pairs),
                sequences=(SequenceLengthPair(tile_q, local_rows),), noncausal=Slot.of(True),
            ),
        ),
    )
    fia_node = annotate_sparse_prefix_unknown_logical(fia_node, runtime)
    nodes.append(fia_node)
    output_copy = _vector_node_logical(
        op_id=f"{fia_id}.qsa_fia_output_copy",
        deps=(fia_node.op_id, mask_prep.op_id),
        stage=stage, layer=plan.index, requests=req, phase=mode,
        family="copy", dtype=model.activation_dtype, shape=(tile_q, heads, v_width),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                native_kind=Slot.of(SymbolName(QSA_FIA_OUTPUT_COPY_NATIVE_KIND)),
                tensor_copy_kind=Slot.of("contiguous_copy"),
            ),
        ),
        ports=OpPortContract(output_layout=Slot.of(TensorLayoutDeclaration(format="TND"))),
    )
    nodes.append(set_input_ports_logical(output_copy, ({"op": mask_prep.op_id, "output": "has_selection"},)))
    return output_copy.op_id


def _emit_qsa_fia_group_logical(
    nodes: list[LogicalOpNode], *, grp_prefix: str, indexed_views: Sequence[tuple[int, RequestView]],
    per_view_pairs: Sequence[Sequence[float]], per_view_sweeps: Sequence[Sequence[int]],
    per_view_rows: Sequence[Sequence[int]],
    sel_r: int, sel_sweeps_r: int, eff_cp: int, eff_window: int, cp_interleave_size: int,
    chunked_pf_pcp: bool, eff_phys_rank: int | None, stage: int, plan: LayerPlan,
    policy: AttentionPolicy, mode: str, model: ModelSpec,
    heads: int, v_width: int, sel_topk: int, topk_id: str | None,
    store_ids: tuple[str, ...], q_prod: str, runtime: Software | None,
    request_node: _QsaRequestNodeBuilder,
) -> list[str]:
    """Emit per-request QSA FIA prefill tiles purely as SSA ``LogicalOpNode`` records."""
    emitted_ids: list[str] = []
    for v_pos, (orig_idx, view) in enumerate(indexed_views):
        q_logical = int(view.logical_q_len)
        q_eff = _view_store_q(view) if chunked_pf_pcp else q_logical
        if q_eff <= 0:
            continue
        full_kv_len = (int(view.context) + q_eff) if chunked_pf_pcp else int(view.kv_len)
        paged_kv = (
            ((full_kv_len + QSA_FIA_PAGE_SIZE - 1) // QSA_FIA_PAGE_SIZE) * QSA_FIA_PAGE_SIZE
            if int(view.context) > 0 else full_kv_len
        )
        mask_kv_length = max(
            QSA_FIA_MASK_ALIGN,
            ((paged_kv + QSA_FIA_MASK_ALIGN - 1) // QSA_FIA_MASK_ALIGN) * QSA_FIA_MASK_ALIGN,
        )
        tile_q_limit = min(QSA_FIA_QUERY_TILE, max(1, QSA_FIA_MASK_BUDGET_BYTES // mask_kv_length))
        base_ranges = ((0, q_eff),) if chunked_pf_pcp else (view.query_ranges or ((0, q_eff),))
        tiles = _slice_query_ranges(base_ranges, tile_q_limit)
        rank_kv = [
            owned_positions(0, full_kv_len - 1, eff_cp, cp_interleave_size, r)
            if eff_cp > 1 and full_kv_len > 0 else full_kv_len
            for r in range(eff_cp)
        ]
        for tile_idx, tile_ranges in enumerate(tiles):
            tile_q = sum(end - start for start, end in tile_ranges)
            fia_id = (
                f"{grp_prefix}.attention.{orig_idx}"
                if len(tiles) == 1 else f"{grp_prefix}.attention.{orig_idx}.tile{tile_idx}"
            )
            if len(tiles) == 1:
                tile_view = view
                logical_pairs = float(per_view_pairs[v_pos][0])
            else:
                tile_view = replace(
                    view, q_len=tile_q, context=max(0, full_kv_len - tile_q),
                    global_q_len=tile_q, query_ranges=((0, tile_q),),
                )
                logical_pairs = float(sum(
                    _long_selected_pairs(
                        end - start, int(view.context) + start, 1, eff_window,
                        noncausal=bool(plan.noncausal_attention), kv_len=Slot.of(full_kv_len),
                    )
                    for start, end in tile_ranges if end > start
                ))
            q_tiles = (tile_q + policy.query_tile - 1) // policy.query_tile
            v_pairs = [float(tile_q * rk) for rk in rank_kv]
            pairs = float(sum(v_pairs))
            v_sweeps = [q_tiles * rk for rk in rank_kv]
            local_rows = rank_kv[sel_r]
            emitted_ids.append(_emit_qsa_fia_tile_logical(
                nodes, fia_id=fia_id, orig_idx=orig_idx, tile_view=tile_view,
                tile_q=tile_q, mask_kv_length=mask_kv_length,
                pairs=pairs, v_pairs=v_pairs, v_sweeps=v_sweeps,
                local_pairs=v_pairs[sel_r], view_sweeps=v_sweeps[sel_sweeps_r],
                local_rows=local_rows, sel_rows=v_sweeps[sel_r],
                logical_selected_pairs=logical_pairs,
                eff_cp=eff_cp, chunked_pf_pcp=chunked_pf_pcp, sel_r=sel_r,
                eff_phys_rank=eff_phys_rank, stage=stage, plan=plan, mode=mode,
                model=model, heads=heads, v_width=v_width, sel_topk=sel_topk,
                topk_id=topk_id, store_ids=store_ids, q_prod=q_prod,
                runtime=runtime, request_node=request_node,
            ))
    return emitted_ids


GBSA_NATIVE_KIND = cann_symbols.GenericBlockSparseAttention
GBSA_META_NATIVE_KIND = "GenericBlockSparseAttentionMetadata"
QSA_FIA_MAX_LOGICAL_KV_LENGTH = 24 * 1024
QSA_FIA_QUERY_TILE = 4096
QSA_FIA_MASK_BUDGET_BYTES = 64 * 1024 * 1024
QSA_FIA_MASK_ALIGN = 32
QSA_FIA_UPDATE_ALIGN = 8
QSA_FIA_RESIDUAL_SLOTS = 3
QSA_FIA_PAGE_SIZE = 128
QSA_FIA_MASK_WORD_BYTES = 4
QSA_FIA_MASK_PREP_OPS_PER_INDEX = 4
QSA_FIA_MASK_SCATTER_OPS_PER_UPDATE = 2
QSA_FIA_OUTPUT_COPY_OPS_PER_ELEMENT = 1
QSA_FIA_MASK_INIT_NATIVE_KIND = "_initialize_qsa_mask_words_kernel"
QSA_FIA_MASK_PREP_NATIVE_KIND = "_prepare_qsa_mask_words_kernel"
QSA_FIA_MASK_SCATTER_NATIVE_KIND = cann_symbols.InplaceScatter
QSA_FIA_MASK_COPY_NATIVE_KIND = "aten.copy_"
QSA_FIA_OUTPUT_COPY_NATIVE_KIND = "_copy_qsa_fia_output_kernel"
QSA_STORE_ROWS_NATIVE_KIND = "_store_qsa_rows_kernel"
QSA_DEFAULT_COMPRESS_RATIO = 4
GBSA_METADATA_TOTAL_WORDS = 1024
GBSA_METADATA_WORD_BYTES = 4
GBSA_METADATA_OUTPUT_BYTES = GBSA_METADATA_TOTAL_WORDS * GBSA_METADATA_WORD_BYTES
INT64_BYTES = 8
INT32_BYTES = 4
