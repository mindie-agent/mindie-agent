# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit MLA input projections, local cache writes, and output projections."""
from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

from mindie_agent.sim.catalog.attention_common import _group_plan, store_dcp_degree
from mindie_agent.sim.catalog.cache import packed_region_row_bytes
from mindie_agent.sim.catalog.cache_format import cache_format
from mindie_agent.sim.catalog.context_parallel import layer_dcp_degree
from mindie_agent.sim.catalog.ops import CUBE_TILE_ALIGN
from mindie_agent.sim.ir.bindings import parse_dtype_code
from mindie_agent.sim.ir.domain_types import OpFamilyId, PortName, SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import EMPTY_OP_PORT_CONTRACT, OpPortContract
from mindie_agent.sim.ir.op_domain_contracts import (
    MatrixProjectionGeometry,
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
)
from mindie_agent.sim.ir.op_extended_contracts import OperandExecutionDeclaration
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction.cache_representation import store as representation_store
from mindie_agent.sim.prediction.frontend import mla_prolog_builders
from mindie_agent.sim.prediction.frontend.context_parallel_attention import (
    bind_float_sparse_attention_logical,
)
from mindie_agent.sim.prediction.frontend.context_parallel_builders import pcp_uniform_peer_rows
from mindie_agent.sim.prediction.frontend.context_parallel_geometry import (
    CP_DECODE_COMM_STREAM,
    pcp_o_proj_weight_sharding_enabled,
)
from mindie_agent.sim.prediction.frontend.context_parallel_ops import (
    emit_dcp_query_gather_logical,
    emit_pcp_hidden_gather_restore_logical,
    emit_pcp_o_proj_weight_allgather_logical,
    emit_pcp_restore_unpermute_logical,
)
from mindie_agent.sim.prediction.frontend.mla_attention_contracts import (
    _CALLER_ATTENTION_CONTEXT_PARALLEL_DSA_CP,
    _CALLER_ATTENTION_CONTEXT_PARALLEL_DSA_V41_CP,
    _CALLER_ATTENTION_INDEXER_KPOOL,
    GATE_APPLY_OPS_PER_ELEMENT,
    RMSNORM_OPS_PER_ELEM,
)
from mindie_agent.sim.prediction.frontend.mla_cp_geometry import owned_store_rows
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import (
    _resolve_arch,
    _set_norm_contract_logical,
    _sparse_qkv_a_quant,
    _uses_fused_sparse_projections,
    bind_restored_sparse_decode_logical,
    finalize_mla_kv_store_logical,
    maybe_restore_sparse_decode_query_logical,
)
from mindie_agent.sim.prediction.frontend.mla_head_builders import (
    attach_dcp_query_wire_bytes_logical,
    attach_pcp_hidden_wire_bytes_logical,
    with_collective_wire_bytes_logical,
)
from mindie_agent.sim.prediction.frontend.mla_index_operand_builders import (
    bind_flash_attention_gate_logical,
    fold_prescaled_hadamard_basis_logical,
    fuse_triton_int8_indexer_quant_cache_logical,
)
from mindie_agent.sim.prediction.frontend.mla_preprocess_builders import (
    _resolve_automatic_mla_preprocess_mode,
)
from mindie_agent.sim.prediction.frontend.mla_prolog_builders import (
    declare_mla_prolog_or_semantic_logical,
)
from mindie_agent.sim.prediction.frontend.mla_tensor_declarations import (
    _build_gemm_node_logical,
    _logical_role,
    absorption_matrix_logical,
)
from mindie_agent.sim.prediction.frontend.mla_view_preparation import (
    _is_unabsorbed_dense_prefill_view,
)
from mindie_agent.sim.prediction.frontend.mla_window_dispatch import (
    attach_control_predecessor_logical,
    attach_mla_slice_realization_logical,
    build_fused_projection_logical,
    build_inverse_rotary_neg_sin_logical,
    fuse_index_projections_logical,
    parse_bridge_phase,
    split_mla_q_views_logical,
)
from mindie_agent.sim.prediction.frontend.rotary_builders import emit_unfused_mla_rotary_logical
from mindie_agent.sim.prediction.implementation_selection import is_caller_pinned_binding
from mindie_agent.sim.prediction.projections import mla_input_projections_logical
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder, SsaBridgePhase
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.tensors import TensorLayout

_SMALL_O_PROJECTION_ROWS = 128
_MX_SCALE_PAIR_K = 64

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from typing import Protocol, TypedDict

    from mindie_agent.sim.prediction.frontend.mla_head_builders import (
        HeadPadding,
        LogicalMlaBuilder,
    )
    from mindie_agent.sim.prediction.frontend.software_bindings import Selection
    from mindie_agent.sim.prediction.lowering import BuilderCoordinates
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

    class _CacheStoreLogical(Protocol):
        def __call__(
            self, *, prefix: str, common: BuilderCoordinates, quant: QuantSpec,
            deps: Sequence[str], rows: int, plan: LayerPlan, **options: JsonValue,
        ) -> LogicalOpNode | None: ...

    class _DeclareRotaryLogical(Protocol):
        def __call__(
            self, *, prefix: str, stage: int, layer: int, requests: tuple[str, ...],
            phase: SsaBridgePhase, dtype: str, name: str, deps: Iterable[str],
            tokens: int, heads: int, head_dim: int, rotary_width: int, inverse: bool = False,
        ) -> LogicalOpNode: ...

    class _PackedKvView(TypedDict):
        row_bytes: int

    _PoolGather = tuple[str, tuple[RequestView, ...], int]


def _absorption_quant(model: ModelSpec) -> QuantSpec:
    # vLLM-Ascend MLA/SFA splits kv_b_proj into BF16/FP16 W_UK_T and W_UV (mla_v1.py:996, sfa_v1.py:1161).
    dtype = model.activation_dtype
    return QuantSpec(name=dtype, weight_format=dtype, activation_format=dtype, native_format=dtype)


def _store_rows(
    rows_by_view: Sequence[int], views: tuple[RequestView, ...], parallel: ParallelSpec, block: int, *,
    contexts: Sequence[int] | None = None, rank_candidates: Sequence[int] | None = None,
    storage_degrees: Sequence[int] | None = None, ratio: int = 1,
) -> int:
    rows: int = owned_store_rows(
        rows_by_view, views, parallel, block, contexts=contexts,
        rank_candidates=rank_candidates, storage_degrees=storage_degrees, ratio=ratio,
    )
    return rows


def enforce_pre_rope_latent_order_logical(
    nodes: Sequence[LogicalOpNode], *, prefix: str, compressed_latent: str | None,
) -> tuple[LogicalOpNode, ...]:
    """Order in-place ``compress_rotary`` strictly after pre-RoPE ``index_k`` on pure SSA ``LogicalOpNode``s."""
    if not compressed_latent:
        return tuple(nodes)
    rotary_id, index_k_id = f"{prefix}.compress_rotary", f"{prefix}.index_k"
    rotary_idx = next((i for i, n in enumerate(nodes) if n.op_id == rotary_id and compressed_latent in n.data_deps), None)
    index_k_idx = next((i for i, n in enumerate(nodes) if n.op_id == index_k_id and compressed_latent in n.data_deps), None)
    if rotary_idx is None or index_k_idx is None or rotary_idx > index_k_idx:
        return tuple(nodes)
    moved_ids = {rotary_id}
    for node in nodes[rotary_idx + 1:]:
        if any(dep in moved_ids for dep in node.data_deps):
            moved_ids.add(node.op_id)
    if index_k_id in moved_ids:
        return tuple(nodes)
    moved, kept = [], []
    for node in nodes:
        if node.op_id in moved_ids:
            if node.op_id == rotary_id and index_k_id not in node.data_deps:
                node = replace(node, data_deps=tuple(dict.fromkeys((*node.data_deps, index_k_id), False)))
            moved.append(node)
        else:
            kept.append(node)
    insert_at = next(i for i, n in enumerate(kept) if n.op_id == index_k_id) + 1
    return tuple(kept[:insert_at] + moved + kept[insert_at:])


def _produce_mla_cache(
    b: LogicalMlaBuilder, views: tuple[RequestView, ...], parallel: ParallelSpec, own_block: int,
    rotary: str, kv: str, kv_a: str, do_rope: bool, prolog: Selection | None,
    native_cache_epilogs: bool, pcp_prefill: bool, *, is_v41: bool = False, padded_tokens: int = 0,
    layer_dcp: int = 1, store_rank_candidates: Sequence[int] | None = None, arch: str = "",
) -> tuple[str | None, str | None]:
    prefix, common, plan, model = b.prefix, b.common, b.plan, b.model
    cache_deps = ((rotary,) if do_rope else (kv, kv_a))
    cache_region = "window" if plan.cache_kind == "window_compressed" else "mla_kv"
    v41_pre_store_gather = bool(is_v41 and pcp_prefill and plan.cache_kind == "window_compressed" and int(parallel.pcp) > 1)
    if v41_pre_store_gather:
        per_peer, global_rows = pcp_uniform_peer_rows(views, parallel.pcp, local_rows=max(1, int(padded_tokens)))
        proj_w = int(plan.kv_lora_rank or plan.cache_row_elements)
        proj_dtype = model.activation_dtype
        proj_row_b = float(proj_w) * dtype_bytes(proj_dtype)
        gathered: str = b.communicate(
            "pcp_kv_gather", cache_deps,
            float(per_peer) * proj_row_b * float(parallel.pcp - 1),
            "allgather", "pcp", dtype=proj_dtype,
            shape=(per_peer * int(parallel.pcp), proj_w),
            pcp_peer_rows=per_peer,
            source=_CALLER_ATTENTION_CONTEXT_PARALLEL_DSA_V41_CP.relative_path)
        restored_node = emit_pcp_restore_unpermute_logical(
            prefix=prefix, name="pcp_kv_restore",
            stage=common["stage"], layer=plan.index,
            requests=common["requests"], mode=common["phase"],
            dep=gathered, global_rows=global_rows,
            row_bytes=proj_row_b, dtype=proj_dtype)
        restored = b.add(restored_node) if restored_node is not None else gathered
        cache_deps, store_rows = (restored,), max(1, global_rows)
    else:
        storage_degrees = [min(store_dcp_degree(parallel, view.phase), max(1, int(layer_dcp))) for view in views]
        store_rows = _store_rows(
            [view.q_len for view in views], views, parallel, own_block,
            rank_candidates=store_rank_candidates, storage_degrees=storage_degrees,
        )
    packed_store: str | None = None
    if prolog:
        if prolog.module is mla_prolog_builders:
            raw_layout = prolog.options.get("cache_layout")
            packed_node = mla_prolog_builders.cache_store_logical(
                prefix=b.prefix, common=b.common, quant=b.quant,
                deps=cache_deps, rows=store_rows, plan=plan,
                cache_layout=raw_layout if isinstance(raw_layout, str) else None,
            )
        else:
            cache_store_fn: _CacheStoreLogical = prolog.module.cache_store_logical
            packed_node = cache_store_fn(
                prefix=b.prefix, common=b.common, quant=b.quant,
                deps=cache_deps, rows=store_rows, plan=plan, **prolog.options,
            )
        if packed_node is not None:
            packed_store = b.add(packed_node)
    store: str | None = packed_store or representation_store(
        b, "kv_store", cache_deps, store_rows, plan.cache_row_elements, cache_region,
    )
    finalized_nodes, store = finalize_mla_kv_store_logical(
        b.nodes, store=store, packed_store=packed_store, prefix=b.prefix,
        model=model, plan=plan, cache_region=cache_region, store_rows=store_rows,
        do_rope=do_rope, native_cache_epilogs=native_cache_epilogs,
        stage=common["stage"], layer=common["layer"],
        requests=common["requests"], phase=parse_bridge_phase(common["phase"]), arch=arch,
    )
    b.nodes[:] = finalized_nodes
    produced = store
    if pcp_prefill and produced is not None and not v41_pre_store_gather:
        prefill_views = tuple(view for view in views if view.phase == "prefill")
        per_peer, rows = pcp_uniform_peer_rows(prefill_views, parallel.pcp)
        if packed_store is not None:
            from mindie_agent.sim.prediction.frontend.packed_prolog import view as packed_kv_view
            packed_view: _PackedKvView = packed_kv_view(plan.kv_lora_rank, plan.qk_rope_head_dim)
            kv_row = packed_view["row_bytes"]
            kv_dtype = "int8"
        else:
            kv_row = packed_region_row_bytes(
                model, cache_region, plan.cache_row_elements, plan=Slot.of(plan), phase=common["phase"])
            kv_dtype = cache_format(model, cache_region, plan=Slot.of(plan), phase=common["phase"]).dtype
        wire_width = int(kv_row / dtype_bytes(kv_dtype))
        if wire_width * dtype_bytes(kv_dtype) != kv_row:
            kv_dtype, wire_width = "int8", int(kv_row)
        gathered_store: str = b.communicate(
            "pcp_kv_gather", (produced,),
            per_peer * kv_row * (parallel.pcp - 1),
            "allgather", "pcp", dtype=kv_dtype,
            shape=(per_peer * parallel.pcp, wire_width), pcp_peer_rows=per_peer)
        store = gathered_store
        if plan.cache_kind == "window_compressed":
            rest_node = emit_pcp_restore_unpermute_logical(
                prefix=prefix, name="pcp_kv_restore",
                stage=common["stage"], layer=plan.index,
                requests=common["requests"], mode=common["phase"],
                dep=gathered_store, global_rows=rows, row_bytes=kv_row, dtype=kv_dtype)
            if rest_node is not None:
                store = b.add(rest_node)
    return store, produced


def _pcp_global_prefill_views(views: tuple[RequestView, ...]) -> tuple[RequestView, ...]:
    return tuple(
        replace(v, q_len=int(v.global_q_len or v.q_len), query_ranges=((0, int(v.global_q_len or v.q_len)),))
        if v.phase == "prefill" else v for v in views
    )


def _prepare_mla_pcp_hidden_gathers(
    b: LogicalMlaBuilder, *, plan: LayerPlan, model: ModelSpec, views: tuple[RequestView, ...],
    parallel: ParallelSpec, q: int, h: int, deps: str, norm_dtype: str, runtime: Software | None,
    is_v41: bool, pcp_prefill: bool,
) -> tuple[_PoolGather | None, bool, tuple[RequestView, ...], int, str]:
    prefix, common = b.prefix, b.common
    kpool_gathered = None
    if pcp_prefill and plan.owns_index_k and plan.index_kpool > 1 and int(parallel.pcp) > 1:
        kpool_views = _pcp_global_prefill_views(views)
        kpool_per_peer, kpool_q = pcp_uniform_peer_rows(views, parallel.pcp, local_rows=q)
        kpool_nodes, kpool_source = emit_pcp_hidden_gather_restore_logical(
            prefix=prefix, gather_name="pcp_keypool_hidden_gather",
            restore_name="pcp_keypool_hidden_restore", stage=common["stage"], layer=plan.index,
            requests=common["requests"], mode=common["phase"], dep=deps, local_rows=q,
            global_rows=kpool_q, hidden=h, pcp=int(parallel.pcp), act_dtype=norm_dtype,
            runtime=runtime, source=_CALLER_ATTENTION_INDEXER_KPOOL.relative_path,
            stream=CP_DECODE_COMM_STREAM, per_peer_rows=kpool_per_peer,
        )
        b.extend(attach_pcp_hidden_wire_bytes_logical(
            kpool_nodes, hidden=h, pcp=int(parallel.pcp), act_dtype=norm_dtype,
        ))
        kpool_gathered = (kpool_source, kpool_views, kpool_q)
    v4_hidden_gathered = pcp_prefill and plan.cache_kind == "window_compressed" and plan.compress_ratio != 2 and not is_v41
    if v4_hidden_gathered:
        cache_views = _pcp_global_prefill_views(views)
        v4_per_peer, cache_q = pcp_uniform_peer_rows(views, parallel.pcp, local_rows=q)
        v4_nodes, cache_hidden = emit_pcp_hidden_gather_restore_logical(
            prefix=prefix, gather_name="pcp_hidden_gather",
            restore_name="pcp_hidden_restore", stage=common["stage"],
            layer=plan.index, requests=common["requests"],
            mode=common["phase"], dep=deps, local_rows=q,
            global_rows=cache_q, hidden=h, pcp=parallel.pcp,
            act_dtype=model.activation_dtype, runtime=runtime,
            source=_CALLER_ATTENTION_CONTEXT_PARALLEL_DSA_CP.relative_path,
            per_peer_rows=v4_per_peer,
        )
        b.extend(attach_pcp_hidden_wire_bytes_logical(
            v4_nodes, hidden=h, pcp=parallel.pcp, act_dtype=model.activation_dtype,
        ))
    else:
        cache_views, cache_q, cache_hidden = views, q, deps
    return kpool_gathered, v4_hidden_gathered, cache_views, cache_q, cache_hidden


def emit_unabsorbed_kv_b_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: str,
    kv_deps: tuple[str, ...], rows: int, heads: int, plan: LayerPlan, model: ModelSpec,
) -> tuple[LogicalOpNode, ...]:
    """Emit pure SSA dense BF16 ``kv_b_proj`` and contiguous K_nope/V split copy ``LogicalOpNode``s."""
    act_dtype = model.activation_dtype
    out_width = heads * (plan.qk_nope_head_dim + plan.v_head_dim)
    dense_quant = _absorption_quant(model)
    kv_b_node = _build_gemm_node_logical(
        prefix=prefix, name="kv_b", deps=kv_deps, input_dims=(rows, plan.kv_lora_rank),
        output_width=out_width, weight_count=1, quant=dense_quant, category="mla_absorb",
        stage=stage, layer=layer, requests=requests, phase=phase,
        activation_dtype=act_dtype, output_dtype=act_dtype,
        execution=OpExecutionContract(
            lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("kv_b_proj"))),
            attention=OpAttentionContract(unabsorbed_mla_prefill=Slot.of(True)),
        ),
    )
    ssa = LogicalGraphBuilder(prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests)
    x_val = ssa.input("x", (rows, out_width), parse_dtype_code(act_dtype))
    ssa.native_vector(((PortName("x"), x_val),), family=OpFamilyId("copy"), name="kv_b_split_copy")
    (copy_emitted,) = ssa.emit_logical_nodes()
    copy_node = replace(
        copy_emitted, data_deps=(kv_b_node.op_id,), ports=EMPTY_OP_PORT_CONTRACT,
        execution=OpExecutionContract(
            lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("kv_b_split_contiguous"))),
            attention=OpAttentionContract(unabsorbed_mla_prefill=Slot.of(True)),
        ),
    )
    return kv_b_node, copy_node


def emit_output_inverse_rotary_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: str,
    deps: tuple[str, ...], q: int, heads: int, head_dim: int, rope_dim: int, act_dtype: str,
) -> tuple[LogicalOpNode, ...]:
    """Emit pure SSA ``output_inverse_rotary`` ``LogicalOpNode``."""
    ssa = LogicalGraphBuilder(prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests)
    x_val = ssa.input("x", (q, heads, rope_dim), parse_dtype_code(act_dtype))
    ssa.native_vector(((PortName("x"), x_val),), family=OpFamilyId("vector"), name="output_inverse_rotary")
    (emitted,) = ssa.emit_logical_nodes()
    return (replace(
        emitted, data_deps=deps, ports=EMPTY_OP_PORT_CONTRACT,
        execution=OpExecutionContract(
            attention=OpAttentionContract(
                rotary_dim=Slot.of(rope_dim), head_dim=Slot.of(head_dim), inverse=Slot.of(True),
            ),
            lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("InplacePartialRotaryMul"))),
        ),
    ),)


def _emit_rmsnorm(
    b: LogicalMlaBuilder, name: str, dep: str, *, elements: int, width: int, shape: tuple[int, ...],
    epsilon: float, dtype: str, weighted: bool = True, output_port: str = "",
) -> str:
    nb = dtype_bytes(dtype)
    w_bytes = (width * nb) if weighted else 0.0
    op_id: str = b.vector(
        name, (dep,), elements, RMSNORM_OPS_PER_ELEM, family="rmsnorm", shape=Slot.of(shape),
        read_bytes_override=Slot.of(elements * nb + w_bytes), write_bytes_override=Slot.of(elements * nb),
    )
    node = _set_norm_contract_logical(
        b.nodes[-1], width=width, epsilon=epsilon,
        weight_dtype=dtype if weighted else "", weight_bytes=w_bytes,
    )
    if output_port and node.logical_outputs:
        node = replace(
            node,
            logical_outputs=(replace(node.logical_outputs[0], name=output_port), *node.logical_outputs[1:]),
            ports=replace(node.ports, primary_output=Slot.of(PortName(output_port))),
        )
    b.nodes[-1] = node
    return op_id


def _preserve_matrix_scale_formats(nodes: list[LogicalOpNode], start: int) -> None:
    for idx in range(start, len(nodes)):
        node = nodes[idx]
        if node.execution.matrix.present and node.quant.activation_scale_format.present and not node.quant.scale_format.present:
            nodes[idx] = replace(node, quant=replace(node.quant, scale_format=node.quant.activation_scale_format))


def _project_mla_inputs(
    b: LogicalMlaBuilder, q: int, h: int, heads: int, width: int, kv_width: int, deps: str,
    prolog: Selection | None, do_rope: bool, partial_rotary: Selection | None,
    views: tuple[RequestView, ...], parallel: ParallelSpec, own_block: int,
    native_cache_epilogs: bool, latent: bool, quant: QuantSpec, *, decode_dcp: bool,
    pcp_factor: int = 1, tp_gather: int, dp_width: int, q_replicate: bool, is_sparse: bool,
    peer_rows: tuple[int, ...] | None = None, local_dp_pos: int = 0, runtime: Software | None = None,
    is_v41: bool = False, machine: Hardware | None = None, layer_dcp: int = 1,
    store_rank_candidates: Sequence[int] | None = None,
    has_unabsorbed_prefill: bool = False, all_unabsorbed_prefill: bool = False,
) -> tuple[
    str, str, str, str, str, str, int, bool, str | None, int, str, tuple[RequestView, ...],
    int, bool, _PoolGather | None, str, int,
]:
    prefix, common, plan, model = b.prefix, b.common, b.plan, b.model
    phase_b = parse_bridge_phase(common["phase"])
    q_replicate_active = bool(q_replicate and tp_gather > 1 and layer_dcp_degree(plan, parallel) > 1)
    proj_heads = (heads * tp_gather) if q_replicate_active else heads
    post_q_heads = heads if (q_replicate_active and not decode_dcp) else proj_heads
    norm_dtype = model.activation_dtype
    pcp_prefill = parallel.pcp > 1 and any(view.phase == "prefill" for view in views)
    kpool_gathered, v4_hidden_gathered, cache_views, cache_q, cache_hidden = _prepare_mla_pcp_hidden_gathers(
        b, plan=plan, model=model, views=views, parallel=parallel, q=q, h=h,
        deps=deps, norm_dtype=norm_dtype, runtime=runtime, is_v41=is_v41, pcp_prefill=pcp_prefill,
    )

    def _emit_kv_norm(kv_source: str) -> str:
        kv_id = _emit_rmsnorm(
            b, "kv_norm", kv_source, elements=cache_q * plan.kv_lora_rank, width=plan.kv_lora_rank,
            shape=(cache_q, plan.kv_lora_rank), epsilon=model.norm_eps, dtype=norm_dtype,
        )
        b.nodes[:], _ = attach_mla_slice_realization_logical(
            b.nodes, kv_source, "kv_a", plan.kv_lora_rank, prefix=prefix, activation_dtype=norm_dtype,
        )
        return kv_id

    proj_start = len(b.nodes)
    kv = ""
    if plan.q_lora_rank:
        fused_quant = (
            _sparse_qkv_a_quant(b, _resolve_arch(runtime, machine))
            if not v4_hidden_gathered and prolog is None and _uses_fused_sparse_projections(plan, runtime, machine)
            else None
        )
        if v4_hidden_gathered:
            q_a: str = b.matrix("q_a", (deps,), q, plan.q_lora_rank, h, category="mla.q_a")
            kv_a: str = b.matrix("kv_a", (cache_hidden,), cache_q, kv_width, h, category="mla.kv_a")
        elif fused_quant is not None:
            mm_node, left_node, right_node = build_fused_projection_logical(
                prefix=prefix, stage=common["stage"], layer=common["layer"],
                requests=common["requests"], phase=phase_b, name="qkv_a_proj",
                deps=(deps,), hidden=h, left=("q_a", q, plan.q_lora_rank),
                right=("kv_a", q, kv_width), quant=fused_quant, category="mla.q_a",
                dtype=norm_dtype,
            )
            b.extend((mm_node, left_node, right_node))
            q_a, kv_a = left_node.op_id, right_node.op_id
        else:
            start = len(b.nodes)
            projected = mla_input_projections_logical(
                b._base, b.nodes, plan=plan, tokens=q, hidden=h, kv_width=kv_width, deps=deps,
                packed=prolog is None,
            )
            padded_q = align_up(q, CUBE_TILE_ALIGN)
            if padded_q > q:
                for pos in range(start, len(b.nodes)):
                    mat_node = b.nodes[pos]
                    if mat_node.execution.matrix.present and not mat_node.execution.matrix.value.matrix_capacity_rows.present:
                        b.nodes[pos] = replace(mat_node, execution=replace(
                            mat_node.execution,
                            matrix=Slot.of(replace(mat_node.execution.matrix.value, matrix_capacity_rows=Slot.of(padded_q))),
                        ))
            q_a, kv_a = projected["q_a"], projected["kv_a"]
        if partial_rotary is not None:
            kv = _emit_kv_norm(kv_a)
        b.nodes[:], q_a_in = attach_mla_slice_realization_logical(
            b.nodes, q_a, "q_a", plan.q_lora_rank, prefix=prefix, activation_dtype=norm_dtype, wrap_view=True,
        )
        q_norm = _emit_rmsnorm(
            b, "q_norm", q_a_in, elements=q * plan.q_lora_rank, width=plan.q_lora_rank,
            shape=(q, plan.q_lora_rank), epsilon=model.norm_eps, dtype=norm_dtype, output_port="norm",
        )
        q_b: str = b.matrix("q_b", (q_norm,), q, proj_heads * width, plan.q_lora_rank, category="mla.q_b")
        q_ready: str = q_b
        if (plan.mla_variant == "latent_mqa"
                and plan.cache_kind == "window_compressed" and not is_v41):
            # V4 DSA (Flash-0731 / Pro-0813 / 10t) applies a weightless RMSNorm
            # over each 512-dim projected query head between q_b and RoPE.
            q_ready = _emit_rmsnorm(
                b, "q_head_norm", q_ready, elements=q * proj_heads * width, width=width,
                shape=(q, proj_heads, width), epsilon=model.norm_eps, dtype=norm_dtype, weighted=False,
            )
    else:
        if prolog:
            raise ModelingError("mla_prolog_v3_direct_q_unsupported")
        q_a = b.matrix("q_proj", (deps,), q, proj_heads * width, h, category="mla.q_proj")
        q_norm = q_b = q_ready = q_a
        kv_a = b.matrix("kv_a", (cache_hidden,), cache_q, kv_width, h, category="mla.kv_a")
    _preserve_matrix_scale_formats(b.nodes, proj_start)
    kv = kv or _emit_kv_norm(kv_a)
    rotary: str
    q_rotary: str
    if not do_rope:
        q_rotary = rotary = kv
    elif partial_rotary:
        declare_rotary: _DeclareRotaryLogical = partial_rotary.module.declare_logical
        rotary = b.add(declare_rotary(
            prefix=prefix, stage=common["stage"], layer=common["layer"],
            requests=common["requests"], phase=phase_b, dtype=norm_dtype,
            name="kv_rotary", deps=(kv,), tokens=cache_q, heads=1,
            head_dim=plan.kv_lora_rank, rotary_width=plan.qk_rope_head_dim,
        ))
        q_ready = b.add(declare_rotary(
            prefix=prefix, stage=common["stage"], layer=common["layer"],
            requests=common["requests"], phase=phase_b, dtype=norm_dtype,
            name="q_rotary", deps=(q_ready,), tokens=q, heads=post_q_heads,
            head_dim=width, rotary_width=plan.qk_rope_head_dim,
        ))
        q_rotary = rotary
    else:
        rot_nodes = emit_unfused_mla_rotary_logical(
            prefix=prefix, stage=common["stage"], layer=common["layer"],
            requests=common["requests"], phase=phase_b, act_dtype=norm_dtype,
            kv=kv, q_ready=q_ready, q=q, cache_q=cache_q, post_q_heads=post_q_heads,
            rotary_width=plan.qk_rope_head_dim,
            split_qk=bool(prolog is None and latent and quant.kv_dtype == "int8"),
        )
        b.extend(rot_nodes)
        if len(rot_nodes) == 4:
            q_rotary, rotary = rot_nodes[1].op_id, rot_nodes[3].op_id
        else:
            q_rotary = rotary = rot_nodes[0].op_id
    valid = sum(view.q_len for view in views)
    store, produced = _produce_mla_cache(
        b, cache_views, parallel, own_block, rotary, kv, kv_a, do_rope, prolog,
        native_cache_epilogs, pcp_prefill and not v4_hidden_gathered,
        is_v41=is_v41, padded_tokens=q, layer_dcp=layer_dcp,
        store_rank_candidates=store_rank_candidates, arch=_resolve_arch(runtime, machine))
    q_unabsorbed = q_ready
    unabsorbed_views = tuple(v for v in views if _is_unabsorbed_dense_prefill_view(v) and int(v.q_len) > 0) if has_unabsorbed_prefill else ()
    unabsorbed_q_rows = sum(int(v.q_len) for v in unabsorbed_views)
    has_local_absorbed = any(not _is_unabsorbed_dense_prefill_view(v) for v in views)
    absorbed_rows = (
        max(0, q - unabsorbed_q_rows)
        if (has_unabsorbed_prefill and has_local_absorbed)
        else (0 if has_unabsorbed_prefill else q)
    )
    if latent and (absorbed_rows > 0 or prolog is not None):
        abs_m = q if prolog is not None else absorbed_rows
        q_absorb_in = q_ready
        if prolog is None and plan.qk_rope_head_dim > 0:
            split_nodes, q_absorb_in, q_rotary = split_mla_q_views_logical(
                b.nodes, q_ready, q_rotary, prefix=prefix, tokens=q, abs_m=abs_m,
                proj_heads=proj_heads, post_q_heads=post_q_heads, width=width,
                nope_dim=plan.qk_nope_head_dim, rope_dim=plan.qk_rope_head_dim, do_rope=do_rope,
            )
            b.nodes[:] = split_nodes
        (q_abs_node,) = absorption_matrix_logical(
            prefix=prefix, plan=plan, model=model, quant=_absorption_quant(model),
            stage=common["stage"], requests=common["requests"], phase=common["phase"],
            name="q_absorb", deps=(q_absorb_in,), tokens=abs_m, heads=post_q_heads,
            input_width=plan.qk_nope_head_dim, output_width=plan.kv_lora_rank,
            role="key_absorption",
        )
        q_ready = b.add(q_abs_node)
    preprocess_mode = (
        _resolve_automatic_mla_preprocess_mode(
            runtime=runtime, plan=plan, parallel=parallel, model=model, quant=quant,
            views=views, padded_tokens=q, machine=machine,
            eff_dcp=max(1, tp_gather * dp_width), is_sparse=is_sparse,
        )
        if (prolog is None and runtime is not None and plan.q_lora_rank) else None
    )
    b.nodes[:] = declare_mla_prolog_or_semantic_logical(
        b.nodes, prefix=prefix, prolog=prolog, plan=plan, model=model, parallel=parallel, quant=quant,
        runtime=runtime, arch=_resolve_arch(runtime), q=q, q_a=q_a, q_norm=q_norm, q_b=q_b,
        kv_a=kv_a, kv=kv, rotary=rotary, produced=produced, q_ready=q_ready, latent=latent,
        preprocess_mode=preprocess_mode, unabsorbed_prefill=all_unabsorbed_prefill,
    )
    q_local, rotary_local = q_ready, q_rotary
    q_dcp, rotary_dcp, dcp_heads = q_local, rotary_local, (proj_heads if decode_dcp else heads)
    if decode_dcp and (tp_gather > 1 or dp_width > 1):
        gather_w = (plan.kv_lora_rank + plan.qk_rope_head_dim) if latent else width
        has_pf = any(v.phase == "prefill" for v in views)
        dcp_q_rows = (
            sum(int(v.q_len) for v in views if v.phase != "prefill")
            if (has_pf and not is_sparse) else q
        )
        pack_deps = (q_local, rotary_local) if latent else (q_local,)
        pack_specs = tuple(
            prod.logical_outputs[0]
            for dep in pack_deps
            if (prod := next((n for n in reversed(b.nodes) if n.op_id == dep), None)) is not None and prod.logical_outputs
        ) if latent else ()
        gather_nodes, gathered, dcp_heads, _ = emit_dcp_query_gather_logical(
            prefix=prefix, stage=common["stage"], layer=plan.index,
            requests=common["requests"], mode=common["phase"],
            deps=pack_deps,
            rows=max(1, dcp_q_rows), local_heads=heads, head_width=gather_w,
            act_dtype=model.activation_dtype, tp_gather=tp_gather,
            dp_width=dp_width, pack_inputs=latent, q_replicate=q_replicate,
            stream=CP_DECODE_COMM_STREAM if is_sparse else "",
            peer_rows=peer_rows, local_dp_pos=local_dp_pos,
            pcp_factor=pcp_factor, pack_input_specs=pack_specs,
        )
        b.extend(attach_dcp_query_wire_bytes_logical(
            gather_nodes, rows=max(1, dcp_q_rows), local_heads=heads, eff_heads=dcp_heads,
            head_width=gather_w, act_dtype=model.activation_dtype, tp_gather=tp_gather,
            dp_width=dp_width, peer_rows=peer_rows,
        ))
        if not q_replicate:
            gathered = maybe_restore_sparse_decode_query_logical(
                b, gathered, runtime=runtime, head_gather=tp_gather, row_gather=dp_width, sparse=is_sparse,
            )
            q_dcp = rotary_dcp = gathered
    return (q_local, q_unabsorbed, rotary_local, q_dcp, rotary_dcp, q_norm, valid, pcp_prefill,
            store, dcp_heads, cache_hidden, cache_views, cache_q, v4_hidden_gathered,
            kpool_gathered, kv, post_q_heads)


def _emit_pcp_o_weight_gather(
    b: LogicalMlaBuilder, *, deps: str, weight_bytes: float, pcp: int, dtype: str,
) -> str:
    common = b.common
    wg_node = emit_pcp_o_proj_weight_allgather_logical(
        prefix=b.prefix, stage=common["stage"], layer=b.plan.index,
        requests=common["requests"], mode=common["phase"],
        deps=(deps,), weight_bytes=weight_bytes, pcp=pcp, weight_dtype=dtype,
    )
    return b.add(with_collective_wire_bytes_logical(wg_node, weight_bytes * float(pcp - 1) / float(pcp)))


def _emit_pcp_decode_output_comm(
    b: LogicalMlaBuilder, last: str, parallel: ParallelSpec, q: int, h: int, model: ModelSpec,
) -> str:
    if parallel.pcp_shard_decode_requests:
        return b.communicate("pcp_o_proj_reduce_scatter", (last,), (parallel.pcp - 1) * q * h * dtype_bytes(model.activation_dtype), "reduce_scatter", "pcp")
    return b.communicate(
        "pcp_o_proj_allreduce", (last,), 2 * (parallel.pcp - 1) / parallel.pcp * q * h * dtype_bytes(model.activation_dtype),
        "allreduce", "pcp", shape=(q, h),
    )


def _project_mla_output(
    b: LogicalMlaBuilder, logical_heads: int, latent: bool, outputs: Sequence[str], q: int,
    plan: LayerPlan, head_contract: HeadPadding | None, deps: str, h: int,
    partial_rotary: Selection | None, parallel: ParallelSpec, model: ModelSpec, dsa_prefill: bool, *,
    views: tuple[RequestView, ...] = (), runtime: Software | None = None,
    has_unabsorbed_prefill: bool = False, unabsorbed_outputs: Sequence[str] = (),
) -> str:
    """[Cohesive-Pipeline] Lower MLA output projection (wo_a/wo_b or O-proj) with TP/OTP sharding."""
    if _uses_fused_sparse_projections(plan, runtime):
        b.nodes[:] = fuse_index_projections_logical(b.nodes, deps, plan, prefix=b.prefix, model=model)
        b.nodes[:] = fold_prescaled_hadamard_basis_logical(b.nodes)
        b.nodes[:] = fuse_triton_int8_indexer_quant_cache_logical(
            b.nodes, plan=plan, arch=_resolve_arch(runtime), pcp=int(parallel.pcp or 1),
        )
    prefix: str = b.prefix
    common: BuilderCoordinates = b.common
    if not (is_caller_pinned_binding(runtime, "families", "attention")
            or any(is_caller_pinned_binding(runtime, "recipes", recipe)
                   for recipe in ("latent_attention0", "latent_attention_batch"))):
        b.nodes[:] = bind_float_sparse_attention_logical(
            b.nodes, outputs, model=model, plan=plan, views=views, runtime=runtime,
        )
        b.nodes[:] = bind_restored_sparse_decode_logical(b.nodes, plan, views)
    heads = logical_heads
    unabsorbed_set = set(unabsorbed_outputs)
    unabsorbed_list = [op_id for op_id in outputs if op_id in unabsorbed_set]
    absorbed_list = [op_id for op_id in outputs if op_id not in unabsorbed_set]
    has_local_absorbed = any(not _is_unabsorbed_dense_prefill_view(v) for v in views)
    unabsorbed_rows = sum(int(v.q_len) for v in views if _is_unabsorbed_dense_prefill_view(v)) if has_unabsorbed_prefill else 0
    v_expand_rows = max(0, q - unabsorbed_rows) if (has_unabsorbed_prefill and has_local_absorbed) else (0 if has_unabsorbed_prefill else q)
    if latent and absorbed_list and v_expand_rows > 0:
        absorbed_ids = set(absorbed_list)
        dense_parts = (
            common["phase"] == "mixed" and len(absorbed_list) > 1
            and all(
                node.execution.attention.attention_tensor_view.present
                and node.execution.attention.attention_tensor_view.value.kind.text_or("") == "dense_paged_latent"
                for node in b.nodes if node.op_id in absorbed_ids
            )
        )
        padding_view: Slot[TensorLayoutDeclaration] = EMPTY_SLOT
        if has_unabsorbed_prefill:
            active = sum(view.logical_q_len for view in views if not _is_unabsorbed_dense_prefill_view(view))
            if active < v_expand_rows:
                layout = TensorLayout.contiguous((v_expand_rows, heads, plan.v_head_dim))
                view = layout.narrow(0, 0, active)
                padding_view = Slot.of(TensorLayoutDeclaration(
                    shape=Slot.of(view.shape), strides=view.strides, storage_shape=Slot.of(view.storage_shape),
                    offset=view.offset,
                ))
        v_exec = OpExecutionContract(
            attention=OpAttentionContract(mla_head_padding=Slot.of(MatrixProjectionGeometry(
                logical_heads=Slot.of(heads), physical_heads=Slot.of(head_contract.physical_heads),
            ))) if head_contract is not None else OpAttentionContract(),
            operands=Slot.of(OperandExecutionDeclaration(activation_concat_axis=Slot.of(1))) if dense_parts else EMPTY_SLOT,
        )
        (v_exp_node,) = absorption_matrix_logical(
            prefix=prefix, plan=plan, model=model, quant=_absorption_quant(model),
            stage=common["stage"], requests=common["requests"], phase=common["phase"],
            name="v_expand", deps=absorbed_list, tokens=v_expand_rows, heads=heads,
            input_width=plan.kv_lora_rank, output_width=plan.v_head_dim,
            role="value_expansion", execution=v_exec, output_layout=padding_view,
        )
        outputs = [*unabsorbed_list, b.add(v_exp_node)]
    output_width, out_start = heads * (plan.v_head_dim if latent else plan.head_dim), len(b.nodes)
    if plan.mla_output_gate and latent:
        gate: str = b.matrix("output_gate", (deps,), q, output_width, h, category="mla.g")
        # Unabsorbed prefill already writes expanded values. Join those rows
        # with the absorbed path's V expansion as one activation operand.
        gated: str = b.vector(
            "gated_output", (*outputs, gate), q * output_width,
            GATE_APPLY_OPS_PER_ELEMENT, shape=Slot.of((q, output_width)),
            read_bytes_override=Slot.of(2 * q * output_width * dtype_bytes(model.activation_dtype)),
        )
        b.nodes[-1] = bind_flash_attention_gate_logical(
            b.nodes[-1], projected_id=outputs[0] if len(outputs) == 1 else "",
            gate_id=gate, rows=q, width=output_width, act_dtype=model.activation_dtype,
        )
        if has_unabsorbed_prefill and len(outputs) > 1:
            active = sum(view.logical_q_len for view in views)
            node = b.nodes[-1]
            b.nodes[-1] = replace(node, execution=replace(node.execution, operands=Slot.of(replace(
                node.execution.operands.value_or(OperandExecutionDeclaration()),
                activation_concat_shape=Slot.of((active, heads, plan.v_head_dim)),
                activation_concat_inputs=Slot.of(len(outputs)),
            ))))
        outputs = [gated]
    if partial_rotary and plan.mla_do_rope:
        phase_b = parse_bridge_phase(common["phase"])
        neg_sin: str | None = None
        if q > 0 and plan.qk_rope_head_dim > 0 and _resolve_arch(runtime) == "A5":
            neg_nodes = build_inverse_rotary_neg_sin_logical(
                prefix=prefix, stage=common["stage"], layer=common["layer"],
                requests=common["requests"], phase=phase_b, deps=tuple(outputs),
                tokens=q, rope_dim=plan.qk_rope_head_dim,
            )
            b.extend(neg_nodes)
            neg_sin = neg_nodes[-1].op_id
        declare_rotary_out: _DeclareRotaryLogical = partial_rotary.module.declare_logical
        rot_out_node = declare_rotary_out(
            prefix=prefix, stage=common["stage"], layer=common["layer"],
            requests=common["requests"], phase=phase_b, dtype=model.activation_dtype,
            name="output_inverse_rotary", deps=outputs, tokens=q, heads=heads,
            head_dim=plan.head_dim, rotary_width=plan.qk_rope_head_dim, inverse=True,
        )
        if neg_sin is not None:
            rot_out_node = attach_control_predecessor_logical(rot_out_node, neg_sin)
        outputs = [b.add(rot_out_node)]
    elif (plan.mla_variant == "latent_mqa"
            and plan.cache_kind == "window_compressed"
            and plan.mla_do_rope and plan.qk_rope_head_dim > 0):
        (rot_node,) = emit_output_inverse_rotary_logical(
            prefix=prefix, stage=common["stage"], layer=common["layer"],
            requests=common["requests"], phase=common["phase"], deps=tuple(outputs),
            q=q, heads=heads, head_dim=plan.head_dim, rope_dim=plan.qk_rope_head_dim,
            act_dtype=model.activation_dtype,
        )
        outputs = [b.add(rot_node)]
    pcp_shard_o = (parallel.pcp > 1 and pcp_o_proj_weight_sharding_enabled(runtime))
    pcp_is_prefill = any(v.phase == "prefill" for v in views)
    o_in_width = output_width
    o_rows = q
    group_parallel, groups = _group_plan(plan, parallel)
    gathered_output: str
    if plan.o_groups:
        if not group_parallel and parallel.tp > 1:
            gathered_output = b.communicate(
                "output_gather", outputs,
                q * output_width * dtype_bytes(model.activation_dtype)
                * (parallel.tp - 1),
                "allgather")
            outputs = [gathered_output]
        group_width = (plan.num_heads
                       * (plan.v_head_dim if latent else plan.head_dim) // plan.o_groups)
        eff_groups = groups
        if pcp_shard_o:
            if pcp_is_prefill:
                quant: QuantSpec = b.quant
                w_bytes = float(
                    quant.matrix_bytes(groups * plan.o_lora_rank, group_width, "mla.o_a")
                    + quant.matrix_bytes(h, groups * plan.o_lora_rank, "mla.o_b")
                )
                outputs = [*outputs, _emit_pcp_o_weight_gather(
                    b, deps=deps, weight_bytes=w_bytes, pcp=parallel.pcp, dtype=model.activation_dtype,
                )]
            else:
                if groups % parallel.pcp != 0:
                    raise ModelingError(f"pcp_o_proj_groups_not_divisible:{groups}%{parallel.pcp}")
                eff_groups = groups // parallel.pcp
                if parallel.pcp_shard_decode_requests:
                    o_rows = q * parallel.pcp
                    full_in_w = groups * group_width
                    gathered_output = b.communicate(
                        "pcp_o_proj_token_allgather", outputs,
                        q * full_in_w * dtype_bytes(model.activation_dtype) * (parallel.pcp - 1),
                        "allgather", "pcp")
                    outputs = [gathered_output]
        quant = b.quant
        group_weight_bytes = Slot.of(quant.matrix_bytes(eff_groups * plan.o_lora_rank, group_width, "mla.o_a"))
        # dsa_v1.py::_wo_a_bmm always uses scaled transpose for MX, even at one local group.
        proj = quant.for_category("mla.o_a")
        mx = _resolve_arch(runtime) == "A5" and proj.linear_method("mla.o_a") == "mx_fp8"
        batched = mx or eff_groups > 1 or o_rows > _SMALL_O_PROJECTION_ROWS
        kinds = ("TransposeQuantBatchMatMul",) if mx else ("TransposeBatchMatMul",) if batched else ()
        call = NativeCallDeclaration(
            inputs=(
                TensorGeometry(PortName("input"), shape=Slot.of((o_rows, eff_groups, group_width))),
                TensorGeometry(PortName("weight"), shape=Slot.of((eff_groups, group_width, plan.o_lora_rank))),
            ),
            outputs=(TensorGeometry(PortName("output"), shape=Slot.of((o_rows, eff_groups, plan.o_lora_rank))),), native_kinds=kinds,
        )
        first: str = b.matrix(
            "grouped_output_a", outputs, o_rows * eff_groups, plan.o_lora_rank, group_width,
            weight_count=eff_groups, category="mla.o_a", weight_bytes_override=group_weight_bytes,
            ports=OpPortContract(native_tensor_views=(*call.inputs, *call.outputs)),
            execution=OpExecutionContract(lowering=OpLoweringContract(native_implementation=Slot.of(call))),
        )
        if batched:
            projection = b.nodes[-1]
            matrix = replace(projection.execution.matrix.value, matrix_capacity_rows=Slot.of(align_up(o_rows, CUBE_TILE_ALIGN)))
            q_contract = projection.quant
            if mx:
                if group_width % _MX_SCALE_PAIR_K:
                    raise ModelingError(f"transpose_mx_group_width_requires_k64:{group_width}")
                q_contract = replace(
                    q_contract, activation_scale_shape=Slot.of((o_rows, eff_groups, group_width // _MX_SCALE_PAIR_K, 2)),
                    weight_scale_shape=Slot.of((eff_groups, group_width // _MX_SCALE_PAIR_K, plan.o_lora_rank, 2)),
                )
            b.nodes[-1] = replace(
                projection, quant=q_contract,
                logical_outputs=(replace(projection.logical_outputs[0], shape=call.outputs[0].shape.value),),
                execution=replace(projection.execution, matrix=Slot.of(matrix)),
            )
        last: str = b.matrix("grouped_output_b", (first,), o_rows, h, eff_groups * plan.o_lora_rank, category="mla.o_b")
        if pcp_shard_o and not pcp_is_prefill:
            last = _emit_pcp_decode_output_comm(b, last, parallel, q, h, model)
        if not group_parallel and parallel.tp > 1:
            b.nodes[-1] = replace(b.nodes[-1], sharding=replace(b.nodes[-1].sharding, tp_output_placement=Slot.of("replicated")))
    else:
        if pcp_shard_o:
            if pcp_is_prefill:
                o_w_bytes = float(b.quant.matrix_bytes(h, output_width, "mla.o"))
                outputs = [*outputs, _emit_pcp_o_weight_gather(
                    b, deps=deps, weight_bytes=o_w_bytes, pcp=parallel.pcp, dtype=model.activation_dtype,
                )]
            else:
                o_in_width = max(1, math.ceil(output_width / parallel.pcp))
                if parallel.pcp_shard_decode_requests:
                    o_rows = q * parallel.pcp
                    outputs = [b.communicate(
                        "pcp_o_proj_token_allgather", outputs,
                        q * output_width * dtype_bytes(model.activation_dtype) * (parallel.pcp - 1),
                        "allgather", "pcp")]
        last = b.matrix("output", outputs, o_rows, h, o_in_width, category="mla.o")
        if pcp_shard_o and not pcp_is_prefill:
            last = _emit_pcp_decode_output_comm(b, last, parallel, q, h, model)
    _preserve_matrix_scale_formats(b.nodes, out_start)
    if parallel.tp > 1 and (not plan.o_groups or group_parallel):
        act_b = dtype_bytes(model.activation_dtype)
        if dsa_prefill:
            return b.communicate("dsa_cp_output_all_gather", (last,), (parallel.tp - 1) / parallel.tp * q * h * act_b, "allgather", "tp")
        return b.communicate(
            "output_reduce", (last,), 2 * (parallel.tp - 1) / parallel.tp * q * h * act_b,
            "allreduce", shape=(q, h), comm_group_size=parallel.tp,
        )
    return last
