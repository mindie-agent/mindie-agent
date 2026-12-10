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
from mindie_agent.sim.catalog.ops import gemm_op
from mindie_agent.sim.ir.domain_types import PortName, SymbolName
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
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonNull, JsonValue, Slot
from mindie_agent.sim.prediction.cache_representation import store as representation_store
from mindie_agent.sim.prediction.frontend.context_parallel_attention import (
    bind_float_sparse_attention,
)
from mindie_agent.sim.prediction.frontend.context_parallel_builders import (
    pcp_uniform_peer_rows,
)
from mindie_agent.sim.prediction.frontend.context_parallel_geometry import (
    CP_DECODE_COMM_STREAM,
    pcp_o_proj_weight_sharding_enabled,
)
from mindie_agent.sim.prediction.frontend.context_parallel_ops import (
    emit_dcp_query_gather,
    emit_pcp_hidden_gather_restore,
    emit_pcp_o_proj_weight_allgather,
    emit_pcp_restore_unpermute,
)
from mindie_agent.sim.prediction.frontend.mla_attention_contracts import (
    _CALLER_ATTENTION_CONTEXT_PARALLEL_DSA_CP,
    _CALLER_ATTENTION_CONTEXT_PARALLEL_DSA_V41_CP,
    _CALLER_ATTENTION_INDEXER_KPOOL,
    GATE_APPLY_OPS_PER_ELEMENT,
    RMSNORM_OPS_PER_ELEM,
    ROPE_OPS,
)
from mindie_agent.sim.prediction.frontend.mla_cp_geometry import owned_store_rows
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import (
    _fuse_index_projections,
    _fused_projection,
    _resolve_arch,
    _set_norm_contract,
    _sparse_qkv_a_quant,
    _uses_fused_sparse_projections,
    attach_mla_slice_realization,
    bind_restored_sparse_decode,
    finalize_mla_kv_store,
    restore_sparse_decode_query,
    split_mla_q_views,
)
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import (
    _unabsorbed_kv_b_input as _unabsorbed_kv_b_input,
)
from mindie_agent.sim.prediction.frontend.mla_index_operand_builders import (
    bind_flash_attention_gate,
    fold_prescaled_hadamard_basis,
    fuse_triton_int8_indexer_quant_cache,
)
from mindie_agent.sim.prediction.frontend.mla_preprocess_builders import (
    _resolve_automatic_mla_preprocess_mode,
)
from mindie_agent.sim.prediction.frontend.mla_tensor_declarations import (
    _MlaPlacementContext,
    absorption_matrix,
)
from mindie_agent.sim.prediction.frontend.mla_view_preparation import (
    _is_unabsorbed_dense_prefill_view,
)
from mindie_agent.sim.prediction.frontend.mla_window_dispatch import (
    attach_control_predecessor,
    emit_inverse_rotary_neg_sin,
)
from mindie_agent.sim.prediction.implementation_selection import is_caller_pinned_binding
from mindie_agent.sim.prediction.projections import mla_input_projections
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.tensors import TensorLayout

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from typing import Protocol, TypedDict

    from mindie_agent.sim.prediction.frontend.mla_head_builders import HeadPadding
    from mindie_agent.sim.prediction.frontend.mla_tensor_declarations import _MlaBuilder as Builder
    from mindie_agent.sim.prediction.frontend.software_bindings import Selection
    from mindie_agent.sim.prediction.lowering import BuilderCoordinates
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

    class _CacheStore(Protocol):
        def __call__(
            self, builder: Builder, /, *, deps: tuple[str, ...], rows: int, plan: LayerPlan,
            **options: JsonValue,
        ) -> str | None: ...

    class _DeclareProlog(Protocol):
        def __call__(
            self, ops: list[OpSpec], /, *, prefix: str, plan: LayerPlan, model: ModelSpec,
            parallel: ParallelSpec, quant: QuantSpec, tokens: int, members: tuple[str | None, ...],
            q_a: str, q_b: str, kv_a: str, q_absorb: str, **options: JsonValue,
        ) -> None: ...

    class _DeclareRotary(Protocol):
        def __call__(
            self, builder: Builder, /, *, name: str, deps: Iterable[str], tokens: int,
            heads: int, head_dim: int, rotary_width: int, inverse: bool = False,
        ) -> str: ...

    class _PackedKvView(TypedDict):
        row_bytes: int

    _PoolGather = tuple[str, tuple[RequestView, ...], int]


class _MlaAbsorptionContext(_MlaPlacementContext):
    @property
    def quant(self) -> QuantSpec:
        quant = super().quant
        if quant.linear_method("mla_absorb") in {"w4a8", "w4a16", "mx_fp4"}:
            # vLLM-Ascend SFA splits dense kv_b_proj into W_UK_T and W_UV at model load.
            dtype = self.model.activation_dtype
            return QuantSpec(name=dtype, weight_format=dtype, activation_format=dtype, native_format=dtype)
        return quant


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


def _enforce_pre_rope_latent_order(b: Builder, compressed_latent: str | None) -> None:
    """Order in-place ``compress_rotary`` strictly after pre-RoPE ``index_k`` (dsa_v41.py:625)."""
    ops: list[OpSpec] = b.ops
    prefix: str = b.prefix
    if not compressed_latent:
        return
    rotary_id = f"{prefix}.compress_rotary"
    index_k_id = f"{prefix}.index_k"
    rotary_idx = next(
        (i for i, op in enumerate(ops)
         if op.op_id == rotary_id and compressed_latent in op.deps),
        None,
    )
    index_k_idx = next(
        (i for i, op in enumerate(ops)
         if op.op_id == index_k_id and compressed_latent in op.deps),
        None,
    )
    if rotary_idx is None or index_k_idx is None or rotary_idx > index_k_idx:
        return
    # Collect transitive post-rotary closure (compress_rotary -> compressed_store -> pcp_kv_gather).
    moved_ids = {rotary_id}
    for op in ops[rotary_idx + 1:]:
        if any(dep in moved_ids for dep in op.deps):
            moved_ids.add(op.op_id)
    if index_k_id in moved_ids:
        return
    moved = []
    kept = []
    for op in ops:
        if op.op_id in moved_ids:
            if op.op_id == rotary_id and index_k_id not in op.deps:
                op = replace(op, deps=tuple(dict.fromkeys((*op.deps, index_k_id), False)))
            moved.append(op)
        else:
            kept.append(op)
    insert_at = next(i for i, op in enumerate(kept) if op.op_id == index_k_id) + 1
    b.ops = kept[:insert_at] + moved + kept[insert_at:]


def _produce_mla_cache(
    b: Builder, views: tuple[RequestView, ...], parallel: ParallelSpec, own_block: int, rotary: str,
    kv: str, kv_a: str, do_rope: bool, prolog: Selection | None, native_cache_epilogs: bool,
    pcp_prefill: bool, *, is_v41: bool = False, padded_tokens: int = 0, layer_dcp: int = 1,
    store_rank_candidates: Sequence[int] | None = None, arch: str = "",
) -> tuple[str | None, str | None]:
    ops: list[OpSpec] = b.ops
    prefix: str = b.prefix
    common: BuilderCoordinates = b.common
    plan: LayerPlan = b.plan
    model: ModelSpec = b.model
    cache_deps = ((rotary,) if do_rope else (kv, kv_a))
    cache_region = "window" if plan.cache_kind == "window_compressed" else "mla_kv"
    v41_pre_store_gather = bool(
        is_v41 and pcp_prefill and plan.cache_kind == "window_compressed" and int(parallel.pcp) > 1
    )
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
        restored = emit_pcp_restore_unpermute(
            ops, prefix=prefix, name="pcp_kv_restore",
            stage=common["stage"], layer=plan.index,
            requests=common["requests"], mode=common["phase"],
            dep=gathered, global_rows=global_rows,
            row_bytes=proj_row_b, dtype=proj_dtype)
        cache_deps, store_rows = (restored,), max(1, global_rows)
    else:
        storage_degrees = [
            min(store_dcp_degree(parallel, view.phase), max(1, int(layer_dcp)))
            for view in views
        ]
        store_rows = _store_rows(
            [view.q_len for view in views], views, parallel, own_block,
            rank_candidates=store_rank_candidates, storage_degrees=storage_degrees,
        )
    packed_store = None
    if prolog:
        cache_store: _CacheStore = prolog.module.cache_store
        packed_store = cache_store(b, deps=cache_deps, rows=store_rows, plan=plan, **prolog.options)
    store: str | None = packed_store or (representation_store(
        b, "kv_store", cache_deps, store_rows, plan.cache_row_elements,
        cache_region))
    store = finalize_mla_kv_store(
        ops, store=store, packed_store=packed_store, prefix=b.prefix,
        model=model, plan=plan, cache_region=cache_region, store_rows=store_rows,
        do_rope=do_rope, native_cache_epilogs=native_cache_epilogs,
        stage=common["stage"], layer=common["layer"],
        requests=common["requests"], phase=common["phase"], arch=arch,
    )
    produced = store
    if pcp_prefill and produced is not None and not v41_pre_store_gather:
        prefill_views = tuple(view for view in views if view.phase == "prefill")
        per_peer, rows = pcp_uniform_peer_rows(prefill_views, parallel.pcp)
        if packed_store is not None:
            from mindie_agent.sim.prediction.frontend.packed_prolog import (
                view as packed_kv_view,
            )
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
            store = emit_pcp_restore_unpermute(
                ops, prefix=prefix, name="pcp_kv_restore",
                stage=common["stage"], layer=plan.index,
                requests=common["requests"], mode=common["phase"],
                dep=gathered_store, global_rows=rows, row_bytes=kv_row, dtype=kv_dtype)
    return store, produced


def _prepare_mla_pcp_hidden_gathers(
    b: Builder, *, plan: LayerPlan, model: ModelSpec, views: tuple[RequestView, ...],
    parallel: ParallelSpec, q: int, h: int, deps: str, norm_dtype: str, runtime: Software | None,
    is_v41: bool, pcp_prefill: bool,
) -> tuple[_PoolGather | None, bool, tuple[RequestView, ...], int, str]:
    ops: list[OpSpec] = b.ops
    prefix: str = b.prefix
    common: BuilderCoordinates = b.common
    kpool_gathered = None
    if pcp_prefill and plan.owns_index_k and plan.index_kpool > 1 and int(parallel.pcp) > 1:
        kpool_views = tuple(
            replace(v, q_len=int(v.global_q_len or v.q_len),
                    query_ranges=((0, int(v.global_q_len or v.q_len)),))
            if v.phase == "prefill" else v
            for v in views
        )
        kpool_per_peer, kpool_q = pcp_uniform_peer_rows(views, parallel.pcp, local_rows=q)
        kpool_source = emit_pcp_hidden_gather_restore(
            ops, prefix=prefix,
            gather_name="pcp_keypool_hidden_gather",
            restore_name="pcp_keypool_hidden_restore",
            stage=common["stage"], layer=plan.index,
            requests=common["requests"], mode=common["phase"],
            dep=deps, local_rows=q, global_rows=kpool_q,
            hidden=h, pcp=int(parallel.pcp),
            act_dtype=norm_dtype, runtime=runtime,
            source=_CALLER_ATTENTION_INDEXER_KPOOL.relative_path,
            stream=CP_DECODE_COMM_STREAM,
            per_peer_rows=kpool_per_peer,
        )
        kpool_gathered = (kpool_source, kpool_views, kpool_q)
    v4_hidden_gathered = (
        pcp_prefill and plan.cache_kind == "window_compressed"
        and plan.compress_ratio != 2 and not is_v41
    )
    if v4_hidden_gathered:
        cache_views = tuple(
            replace(v, q_len=int(v.global_q_len or v.q_len),
                    query_ranges=((0, int(v.global_q_len or v.q_len)),))
            if v.phase == "prefill" else v
            for v in views
        )
        v4_per_peer, cache_q = pcp_uniform_peer_rows(views, parallel.pcp, local_rows=q)
        cache_hidden = emit_pcp_hidden_gather_restore(
            ops, prefix=prefix, gather_name="pcp_hidden_gather",
            restore_name="pcp_hidden_restore", stage=common["stage"],
            layer=plan.index, requests=common["requests"],
            mode=common["phase"], dep=deps, local_rows=q,
            global_rows=cache_q, hidden=h, pcp=parallel.pcp,
            act_dtype=model.activation_dtype, runtime=runtime,
            source=_CALLER_ATTENTION_CONTEXT_PARALLEL_DSA_CP.relative_path,
            per_peer_rows=v4_per_peer,
        )
    else:
        cache_views, cache_q, cache_hidden = views, q, deps
    return kpool_gathered, v4_hidden_gathered, cache_views, cache_q, cache_hidden


def _declare_mla_prolog_or_semantic(
    b: Builder, *, prolog: Selection | None, plan: LayerPlan, model: ModelSpec, parallel: ParallelSpec,
    quant: QuantSpec, runtime: Software | None, q: int, q_a: str, q_norm: str, q_b: str, kv_a: str,
    kv: str, rotary: str, produced: str | None, q_ready: str, latent: bool,
    preprocess_mode: str | None = None, unabsorbed_prefill: bool = False,
) -> None:
    ops: list[OpSpec] = b.ops
    prefix: str = b.prefix
    if prolog:
        declare: _DeclareProlog = prolog.module.declare
        declare(
            ops, prefix=prefix, plan=plan, model=model, parallel=parallel, quant=quant,
            tokens=q, members=tuple(dict.fromkeys(
                (q_a, q_norm, q_b, kv_a, kv, rotary, produced, q_ready), False)),
            q_a=q_a, q_b=q_b, kv_a=kv_a, q_absorb=q_ready, **prolog.options)
        return
    if not plan.q_lora_rank:
        return
    import mindie_agent.sim.prediction.frontend.mla_prolog_builders as family_mla_prolog
    runtime_fields = runtime.metadata if runtime is not None else ()
    single_spine = declared_field(runtime_fields, "single_spine").value_or(JsonNull.NULL)
    nested_track = single_spine.get("stack_track", "") if isinstance(single_spine, dict) else ""
    track = str(declared_field(runtime_fields, "stack_track").value_or("") or nested_track).strip().lower()
    if unabsorbed_prefill:
        reason = "unabsorbed_mla_prefill"
    elif track == "eager":
        reason = "eager_unfused_mla_prolog"
    elif preprocess_mode == "mlapo" and _resolve_arch(runtime) == "A3":
        reason = "mlapo_selected"
    elif preprocess_mode == "strided_kv_adapter":
        reason = "strided_kv_adapter_selected"
    elif plan.mla_variant != "latent_mla":
        reason = f"mla_variant_{plan.mla_variant}_unfused"
    elif plan.cache_kind != "dense":
        reason = f"cache_kind_{plan.cache_kind}_unfused"
    elif plan.q_lora_rank not in family_mla_prolog.MLA_PROLOG_QUERY_LORA_RANKS:
        reason = f"query_lora_rank_{plan.q_lora_rank}_outside_v3_v4_domain"
    else:
        reason = "mla_prolog_lowering_not_selected"
    family_mla_prolog.declare_semantic(
        ops, prefix=prefix, plan=plan, model=model, parallel=parallel, quant=quant,
        tokens=q,
        members=tuple(member for member in (q_a, q_norm, q_b, kv_a, kv, rotary, produced, q_ready)
                      if member is not None),
        q_a=q_a, q_b=q_b, kv_a=kv_a,
        q_absorb=q_ready if (latent and not unabsorbed_prefill) else None,
        anchor=q_ready, reason=reason)


def _emit_unabsorbed_kv_b(
    b: Builder, *, kv_deps: tuple[str, ...], rows: int, heads: int, plan: LayerPlan, model: ModelSpec,
) -> str:
    """Emit dense BF16 ``kv_b_proj`` and contiguous K_nope/V split copies (mla_v1.py:1301,3219)."""
    prefix: str = b.prefix
    common: BuilderCoordinates = b.common
    act_dtype = model.activation_dtype
    out_width = heads * (plan.qk_nope_head_dim + plan.v_head_dim)
    dense_quant = QuantSpec(name=act_dtype, weight_format=act_dtype,
                            activation_format=act_dtype, native_format=act_dtype)
    kv_b_id: str = b.add(gemm_op(
        op_id=prefix + ".kv_b", deps=kv_deps, m=rows, n=out_width,
        k=plan.kv_lora_rank, quant=dense_quant, category="mla_absorb",
        recipe="kv_b", activation_dtype=act_dtype, output_dtype=act_dtype,
        execution=OpExecutionContract(
            lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("kv_b_proj"))),
            attention=OpAttentionContract(unabsorbed_mla_prefill=Slot.of(True)),
        ),
        **common,
    ))
    copy_bytes = float(rows * out_width * dtype_bytes(act_dtype))
    result: str = b.work(
        "kv_b_split_copy", (kv_b_id,), (rows, out_width),
        vector=0.0, read=copy_bytes, write=copy_bytes,
        family="copy", dtype=act_dtype, recipe="kv_b_split_copy",
    )
    op = b.ops[-1]
    b.ops[-1] = replace(op, execution=replace(
        op.execution,
        lowering=replace(op.execution.lowering, native_kind=Slot.of(SymbolName("kv_b_split_contiguous"))),
        attention=replace(op.execution.attention, unabsorbed_mla_prefill=Slot.of(True)),
    ))
    return result


def _project_mla_inputs(
    b: Builder, q: int, h: int, heads: int, width: int, kv_width: int, deps: str,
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
    ops: list[OpSpec] = b.ops
    prefix: str = b.prefix
    common: BuilderCoordinates = b.common
    plan: LayerPlan = b.plan
    model: ModelSpec = b.model
    q_replicate_active = bool(q_replicate and tp_gather > 1 and layer_dcp_degree(plan, parallel) > 1)
    proj_heads = (heads * tp_gather) if q_replicate_active else heads
    post_q_heads = heads if (q_replicate_active and not decode_dcp) else proj_heads
    norm_dtype = model.activation_dtype
    norm_bytes = dtype_bytes(norm_dtype)
    pcp_prefill = parallel.pcp > 1 and any(view.phase == "prefill" for view in views)
    kpool_gathered, v4_hidden_gathered, cache_views, cache_q, cache_hidden = _prepare_mla_pcp_hidden_gathers(
        b, plan=plan, model=model, views=views, parallel=parallel, q=q, h=h,
        deps=deps, norm_dtype=norm_dtype, runtime=runtime, is_v41=is_v41, pcp_prefill=pcp_prefill,
    )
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
            q_a, kv_a = _fused_projection(
                b, name="qkv_a_proj", deps=(deps,), hidden=h,
                left=("q_a", q, plan.q_lora_rank), right=("kv_a", q, kv_width),
                quant=fused_quant, category="mla.q_a",
            )
        else:
            projected = mla_input_projections(
                b, plan=plan, tokens=q, hidden=h, kv_width=kv_width, deps=deps,
                packed=prolog is None)
            q_a, kv_a = projected["q_a"], projected["kv_a"]
        q_a_in = attach_mla_slice_realization(b, q_a, "q_a", plan.q_lora_rank, wrap_view=True)
        q_norm: str = b.vector(
            "q_norm", (q_a_in,), q * plan.q_lora_rank, RMSNORM_OPS_PER_ELEM,
            family="rmsnorm", shape=Slot.of((q, plan.q_lora_rank)),
            read_bytes_override=Slot.of(q * plan.q_lora_rank * norm_bytes
                                + plan.q_lora_rank * norm_bytes),
            write_bytes_override=Slot.of(q * plan.q_lora_rank * norm_bytes),
        )
        _set_norm_contract(
            b, width=plan.q_lora_rank, epsilon=model.norm_eps, weight_dtype=norm_dtype,
            weight_bytes=plan.q_lora_rank * norm_bytes,
        )
        q_b: str = b.matrix("q_b", (q_norm,), q, proj_heads * width, plan.q_lora_rank,
                                category="mla.q_b")
        q_ready: str = q_b
        if (plan.mla_variant == "latent_mqa"
                and plan.cache_kind == "window_compressed" and not is_v41):
            # V4 DSA (Flash-0731 / Pro-0813 / 10t) applies a weightless RMSNorm
            # over each 512-dim projected query head between q_b and RoPE.
            q_ready = b.vector(
                "q_head_norm", (q_ready,), q * proj_heads * width, RMSNORM_OPS_PER_ELEM,
                family="rmsnorm", shape=Slot.of((q, proj_heads, width)),
                read_bytes_override=Slot.of(q * proj_heads * width * norm_bytes),
                write_bytes_override=Slot.of(q * proj_heads * width * norm_bytes),
            )
            _set_norm_contract(b, width=width, epsilon=model.norm_eps)
    else:
        if prolog:
            raise ModelingError("mla_prolog_v3_direct_q_unsupported")
        q_a = b.matrix(
            "q_proj", (deps,), q, proj_heads * width, h, category="mla.q_proj")
        q_norm = q_b = q_ready = q_a
        kv_a = b.matrix("kv_a", (cache_hidden,), cache_q, kv_width, h, category="mla.kv_a")
    kv: str = b.vector(
        "kv_norm", (kv_a,), cache_q * plan.kv_lora_rank, RMSNORM_OPS_PER_ELEM,
        family="rmsnorm", shape=Slot.of((cache_q, plan.kv_lora_rank)),
        read_bytes_override=Slot.of(cache_q * plan.kv_lora_rank * norm_bytes
                            + plan.kv_lora_rank * norm_bytes),
        write_bytes_override=Slot.of(cache_q * plan.kv_lora_rank * norm_bytes),
    )
    _set_norm_contract(
        b, width=plan.kv_lora_rank, epsilon=model.norm_eps, weight_dtype=norm_dtype,
        weight_bytes=plan.kv_lora_rank * norm_bytes,
    )
    attach_mla_slice_realization(b, kv_a, "kv_a", plan.kv_lora_rank)
    rotary: str
    if not do_rope:
        rotary = kv
    elif partial_rotary:
        declare_rotary: _DeclareRotary = partial_rotary.module.declare
        q_ready = declare_rotary(
            b, name="q_rotary", deps=(q_ready,), tokens=q, heads=post_q_heads,
            head_dim=width, rotary_width=plan.qk_rope_head_dim)
        rotary = declare_rotary(
            b, name="kv_rotary", deps=(kv,), tokens=cache_q, heads=1,
            head_dim=plan.kv_lora_rank, rotary_width=plan.qk_rope_head_dim)
    else:
        rotary_rows = q * post_q_heads + cache_q
        rotary_width = plan.qk_rope_head_dim
        rotary_shape = ((q, post_q_heads + 1, rotary_width)
                        if q == cache_q else (rotary_rows, 1, rotary_width))
        rotary = b.vector("rotary", (kv, q_ready),
                          rotary_rows * rotary_width, ROPE_OPS)
        op = b.ops[-1]
        b.ops[-1] = replace(op, execution=replace(op.execution, attention=replace(
            op.execution.attention, prefill_rotary_shape=Slot.of(rotary_shape), rotary_dim=Slot.of(rotary_width),
        )))
    valid = sum(view.q_len for view in views)
    store, produced = _produce_mla_cache(
        b, cache_views, parallel, own_block, rotary, kv, kv_a, do_rope, prolog,
        native_cache_epilogs, pcp_prefill and not v4_hidden_gathered,
        is_v41=is_v41, padded_tokens=q, layer_dcp=layer_dcp,
        store_rank_candidates=store_rank_candidates, arch=_resolve_arch(runtime, machine))
    q_unabsorbed = q_ready
    unabsorbed_views = (
        tuple(v for v in views if _is_unabsorbed_dense_prefill_view(v) and int(v.q_len) > 0)
        if has_unabsorbed_prefill else ()
    )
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
            q_absorb_in, rotary = split_mla_q_views(
                b, q_ready, rotary, tokens=q, abs_m=abs_m, proj_heads=proj_heads,
                post_q_heads=post_q_heads, width=width, nope_dim=plan.qk_nope_head_dim,
                rope_dim=plan.qk_rope_head_dim, do_rope=do_rope,
            )
        q_ready = absorption_matrix(
            _MlaAbsorptionContext(b), "q_absorb", (q_absorb_in,), tokens=abs_m, heads=post_q_heads,
            input_width=plan.qk_nope_head_dim, output_width=plan.kv_lora_rank,
            role="key_absorption",
        )
    preprocess_mode = (
        _resolve_automatic_mla_preprocess_mode(
            runtime=runtime, plan=plan, parallel=parallel, model=model, quant=quant,
            views=views, padded_tokens=q, machine=machine,
            eff_dcp=max(1, tp_gather * dp_width), is_sparse=is_sparse,
        )
        if (prolog is None and runtime is not None and plan.q_lora_rank) else None
    )
    _declare_mla_prolog_or_semantic(
        b, prolog=prolog, plan=plan, model=model, parallel=parallel, quant=quant,
        runtime=runtime, q=q, q_a=q_a, q_norm=q_norm, q_b=q_b, kv_a=kv_a, kv=kv,
        rotary=rotary, produced=produced, q_ready=q_ready, latent=latent,
        preprocess_mode=preprocess_mode, unabsorbed_prefill=all_unabsorbed_prefill)
    q_local, rotary_local = q_ready, rotary
    q_dcp, rotary_dcp, dcp_heads = q_local, rotary_local, (proj_heads if decode_dcp else heads)
    if decode_dcp and (tp_gather > 1 or dp_width > 1):
        gather_w = (plan.kv_lora_rank + plan.qk_rope_head_dim) if latent else width
        has_pf = any(v.phase == "prefill" for v in views)
        dcp_q_rows = (
            sum(int(v.q_len) for v in views if v.phase != "prefill")
            if (has_pf and not is_sparse) else q
        )
        gathered, dcp_heads, _ = emit_dcp_query_gather(
            ops, prefix=prefix, stage=common["stage"], layer=plan.index,
            requests=common["requests"], mode=common["phase"],
            deps=(q_local, rotary_local) if latent else (q_local,),
            rows=max(1, dcp_q_rows), local_heads=heads, head_width=gather_w,
            act_dtype=model.activation_dtype, tp_gather=tp_gather,
            dp_width=dp_width, pack_inputs=latent, q_replicate=q_replicate,
            stream=CP_DECODE_COMM_STREAM if is_sparse else "",
            peer_rows=peer_rows, local_dp_pos=local_dp_pos,
            pcp_factor=pcp_factor,
        )
        if not q_replicate:
            q_dcp = rotary_dcp = restore_sparse_decode_query(
                b, gathered, runtime=runtime, head_gather=tp_gather, row_gather=dp_width, sparse=is_sparse)
    return (q_local, q_unabsorbed, rotary_local, q_dcp, rotary_dcp, q_norm, valid, pcp_prefill,
            store, dcp_heads, cache_hidden, cache_views, cache_q, v4_hidden_gathered,
            kpool_gathered, kv, post_q_heads)


def _project_mla_output(
    b: Builder, logical_heads: int, latent: bool, outputs: Sequence[str], q: int, plan: LayerPlan,
    head_contract: HeadPadding | None, deps: str, h: int, partial_rotary: Selection | None,
    parallel: ParallelSpec, model: ModelSpec, dsa_prefill: bool, *,
    views: tuple[RequestView, ...] = (), runtime: Software | None = None,
    has_unabsorbed_prefill: bool = False, unabsorbed_outputs: Sequence[str] = (),
) -> str:
    """[Cohesive-Pipeline] Lower MLA output projection (wo_a/wo_b or O-proj) with TP/OTP sharding."""
    if _uses_fused_sparse_projections(plan, runtime):
        _fuse_index_projections(b, deps, plan)
        fold_prescaled_hadamard_basis(b.ops)
        fuse_triton_int8_indexer_quant_cache(
            b.ops, plan=plan, arch=_resolve_arch(runtime), pcp=int(parallel.pcp or 1),
        )
    ops: list[OpSpec] = b.ops
    prefix: str = b.prefix
    common: BuilderCoordinates = b.common
    if not (is_caller_pinned_binding(runtime, "families", "attention")
            or any(is_caller_pinned_binding(runtime, "recipes", recipe)
                   for recipe in ("latent_attention0", "latent_attention_batch"))):
        bind_float_sparse_attention(ops, outputs, model=model, plan=plan, views=views, runtime=runtime)
        bind_restored_sparse_decode(ops, plan, views)
    heads = logical_heads
    unabsorbed_set = set(unabsorbed_outputs)
    unabsorbed_list = [op_id for op_id in outputs if op_id in unabsorbed_set]
    absorbed_list = [op_id for op_id in outputs if op_id not in unabsorbed_set]
    has_local_absorbed = any(not _is_unabsorbed_dense_prefill_view(v) for v in views)
    unabsorbed_rows = (
        sum(int(v.q_len) for v in views if _is_unabsorbed_dense_prefill_view(v))
        if has_unabsorbed_prefill else 0
    )
    v_expand_rows = (
        max(0, q - unabsorbed_rows)
        if (has_unabsorbed_prefill and has_local_absorbed)
        else (0 if has_unabsorbed_prefill else q)
    )
    if latent and absorbed_list and v_expand_rows > 0:
        absorbed_ids = set(absorbed_list)
        dense_parts = (
            common["phase"] == "mixed" and len(absorbed_list) > 1
            and all(
                op.execution.attention.attention_tensor_view.present
                and op.execution.attention.attention_tensor_view.value.kind.text_or("") == "dense_paged_latent"
                for op in ops if op.op_id in absorbed_ids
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
        expanded: str = absorption_matrix(
            _MlaAbsorptionContext(b), "v_expand", absorbed_list, tokens=v_expand_rows, heads=heads,
            input_width=plan.kv_lora_rank, output_width=plan.v_head_dim,
            role="value_expansion",
            output_layout=padding_view,
        )
        op = b.ops[-1]
        execution = op.execution
        if head_contract is not None:
            physical_heads = head_contract.physical_heads
            execution = replace(execution, attention=replace(
                execution.attention, mla_head_padding=Slot.of(MatrixProjectionGeometry(
                    logical_heads=Slot.of(heads), physical_heads=Slot.of(physical_heads),
                )),
            ))
        if dense_parts:
            execution = replace(execution, operands=Slot.of(replace(
                execution.operands.value_or(OperandExecutionDeclaration()), activation_concat_axis=Slot.of(1),
            )))
        b.ops[-1] = replace(op, execution=execution)
        outputs = [*unabsorbed_list, expanded]
    output_width = heads * (plan.v_head_dim if latent else plan.head_dim)
    if plan.mla_output_gate and latent:
        gate: str = b.matrix("output_gate", (deps,), q, output_width, h, category="mla.g")
        # Unabsorbed prefill already writes expanded values. Join those rows
        # with the absorbed path's V expansion as one activation operand.
        gated: str = b.vector("gated_output", (*outputs, gate), q * output_width,
                            GATE_APPLY_OPS_PER_ELEMENT, shape=Slot.of((q, output_width)),
                            read_bytes_override=Slot.of(2 * q * output_width * dtype_bytes(model.activation_dtype)))
        b.ops[-1] = bind_flash_attention_gate(
            b.ops[-1], projected_id=outputs[0] if len(outputs) == 1 else "",
            gate_id=gate, rows=q, width=output_width, act_dtype=model.activation_dtype,
        )
        if has_unabsorbed_prefill and len(outputs) > 1:
            active = sum(view.logical_q_len for view in views)
            op = b.ops[-1]
            b.ops[-1] = replace(op, execution=replace(op.execution, operands=Slot.of(replace(
                op.execution.operands.value_or(OperandExecutionDeclaration()),
                activation_concat_shape=Slot.of((active, heads, plan.v_head_dim)),
                activation_concat_inputs=Slot.of(len(outputs)),
            ))))
        outputs = [gated]
    if partial_rotary and plan.mla_do_rope:
        neg_sin: str | None = (
            emit_inverse_rotary_neg_sin(b, deps=tuple(outputs), tokens=q, rope_dim=plan.qk_rope_head_dim)
            if q > 0 and plan.qk_rope_head_dim > 0 and _resolve_arch(runtime) == "A5" else None
        )
        declare_rotary: _DeclareRotary = partial_rotary.module.declare
        rotated_out = declare_rotary(
            b, name="output_inverse_rotary", deps=outputs, tokens=q, heads=heads,
            head_dim=plan.head_dim, rotary_width=plan.qk_rope_head_dim, inverse=True)
        if neg_sin is not None:
            b.ops[-1] = attach_control_predecessor(b.ops[-1], neg_sin)
        outputs = [rotated_out]
    elif (plan.mla_variant == "latent_mqa"
            and plan.cache_kind == "window_compressed"
            and plan.mla_do_rope and plan.qk_rope_head_dim > 0):
        rope_elems = q * heads * plan.qk_rope_head_dim
        rope_bytes = rope_elems * dtype_bytes(model.activation_dtype)
        output_deps = tuple(outputs)
        inverse_rotary: str = b.work(
            "output_inverse_rotary", output_deps, (q, heads, plan.qk_rope_head_dim),
            vector=rope_elems * ROPE_OPS, read=rope_bytes, write=rope_bytes,
            family="vector", dtype=model.activation_dtype, recipe="output_inverse_rotary",
        )
        op = b.ops[-1]
        b.ops[-1] = replace(op, execution=replace(
            op.execution,
            attention=replace(
                op.execution.attention, rotary_dim=Slot.of(plan.qk_rope_head_dim),
                head_dim=Slot.of(plan.head_dim), inverse=Slot.of(True),
            ),
            lowering=replace(op.execution.lowering, native_kind=Slot.of(SymbolName("InplacePartialRotaryMul"))),
        ))
        outputs = [inverse_rotary]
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
                wg = emit_pcp_o_proj_weight_allgather(
                    ops, prefix=prefix, stage=common["stage"], layer=plan.index,
                    requests=common["requests"], mode=common["phase"],
                    deps=(deps,), weight_bytes=w_bytes, pcp=parallel.pcp,
                    weight_dtype=model.activation_dtype)
                outputs = [*outputs, wg]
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
        group_weight_bytes: Slot[float] = Slot.of(quant.matrix_bytes(
            eff_groups * plan.o_lora_rank, group_width, "mla.o_a",
        ))
        first: str = b.matrix("grouped_output_a", outputs, o_rows * eff_groups, plan.o_lora_rank,
                         group_width, weight_count=eff_groups, category="mla.o_a",
                         weight_bytes_override=group_weight_bytes)
        first_op = b.ops[-1]
        grouped_input = TensorGeometry(
            PortName("input"), shape=Slot.of((o_rows, eff_groups, group_width)),
        )
        grouped_weights = TensorGeometry(
            PortName("weight"), shape=Slot.of((eff_groups, group_width, plan.o_lora_rank)),
        )
        grouped_output = TensorGeometry(
            PortName("output"), shape=Slot.of((o_rows, eff_groups, plan.o_lora_rank)),
        )
        call = NativeCallDeclaration(
            inputs=(grouped_input, grouped_weights), outputs=(grouped_output,), native_kinds=("TransposeBatchMatMul",),
        )
        b.ops[-1] = replace(
            first_op,
            ports=replace(first_op.ports, native_tensor_views=(*call.inputs, *call.outputs)),
            execution=replace(first_op.execution, lowering=replace(
                first_op.execution.lowering, native_implementation=Slot.of(call),
            )),
        )
        last: str = b.matrix("grouped_output_b", (first,), o_rows, h, eff_groups * plan.o_lora_rank,
                        category="mla.o_b")
        if pcp_shard_o and not pcp_is_prefill:
            if parallel.pcp_shard_decode_requests:
                last = b.communicate(
                    "pcp_o_proj_reduce_scatter", (last,),
                    (parallel.pcp - 1) * q * h * dtype_bytes(model.activation_dtype),
                    "reduce_scatter", "pcp")
            else:
                last = b.communicate(
                    "pcp_o_proj_allreduce", (last,),
                    2 * (parallel.pcp - 1) / parallel.pcp * q * h
                    * dtype_bytes(model.activation_dtype), "allreduce", "pcp",
                    shape=(q, h))
        if not group_parallel and parallel.tp > 1:
            tail = ops[-1]
            ops[-1] = replace(
                tail,
                sharding=replace(tail.sharding, tp_output_placement=Slot.of("replicated")),
            )
    else:
        if pcp_shard_o:
            if pcp_is_prefill:
                quant = b.quant
                w_bytes = float(quant.matrix_bytes(h, output_width, "mla.o"))
                wg = emit_pcp_o_proj_weight_allgather(
                    ops, prefix=prefix, stage=common["stage"], layer=plan.index,
                    requests=common["requests"], mode=common["phase"],
                    deps=(deps,), weight_bytes=w_bytes, pcp=parallel.pcp,
                    weight_dtype=model.activation_dtype)
                outputs = [*outputs, wg]
            else:
                o_in_width = max(1, math.ceil(output_width / parallel.pcp))
                if parallel.pcp_shard_decode_requests:
                    o_rows = q * parallel.pcp
                    gathered_output = b.communicate(
                        "pcp_o_proj_token_allgather", outputs,
                        q * output_width * dtype_bytes(model.activation_dtype) * (parallel.pcp - 1),
                        "allgather", "pcp")
                    outputs = [gathered_output]
        last = b.matrix("output", outputs, o_rows, h, o_in_width, category="mla.o")
        if pcp_shard_o and not pcp_is_prefill:
            if parallel.pcp_shard_decode_requests:
                last = b.communicate(
                    "pcp_o_proj_reduce_scatter", (last,),
                    (parallel.pcp - 1) * q * h * dtype_bytes(model.activation_dtype),
                    "reduce_scatter", "pcp")
            else:
                last = b.communicate(
                    "pcp_o_proj_allreduce", (last,),
                    2 * (parallel.pcp - 1) / parallel.pcp * q * h
                    * dtype_bytes(model.activation_dtype), "allreduce", "pcp",
                    shape=(q, h))
    if parallel.tp > 1 and (not plan.o_groups or group_parallel):
        if dsa_prefill:
            last = b.communicate(
                "dsa_cp_output_all_gather", (last,),
                (parallel.tp - 1) / parallel.tp * q * h
                * dtype_bytes(model.activation_dtype), "allgather", "tp")
        else:
            last = b.communicate(
                "output_reduce", (last,),
                2 * (parallel.tp - 1) / parallel.tp * q * h
                * dtype_bytes(model.activation_dtype), "allreduce",
                shape=(q, h), comm_group_size=parallel.tp)
    return last
