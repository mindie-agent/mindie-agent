# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit MLA index projections and connect index cache and selection operators."""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Protocol

from mindie_agent.sim.catalog.cache import completed_rows, index_row_bytes, index_selection_cost
from mindie_agent.sim.catalog.context_parallel import (
    dcp_indexer_sharded,
    layer_dcp_degree,
    pcp_rank_chunk_ranges,
)
from mindie_agent.sim.catalog.ops import compute_dtype_for
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.affine_legalize import AffinePortRealization
from mindie_agent.sim.ir.bindings import DTypeCode, PortName
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.leaf_specs import ROTARY_MULTIPLY_ADD_PASSES, rotary_lane_work
from mindie_agent.sim.ir.op_contracts import OpPortContract, OpShardingContract
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry, TensorLayoutDeclaration
from mindie_agent.sim.ir.op_execution_contracts import OpAttentionContract, OpExecutionContract
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.index_pool_builders import _represent_index
from mindie_agent.sim.prediction.frontend.mla_candidate_merge import (
    _bind_mxfp4_indexer_ports,
    _emit_sharded_candidate_merge,
)
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import (
    CANDIDATE_BLOCK_OPS,
    FP32_WEIGHT_DTYPE,
    INT32_BYTES,
    NATIVE_KEYPOOL_IMPLEMENTATION,
    _is_a5_runtime,
    _selection_reference,
    native_indexer_active,
)
from mindie_agent.sim.prediction.frontend.mla_index_cache_builders import (
    _produce_index_cache,
    _select_index_rows,
)
from mindie_agent.sim.prediction.frontend.mla_index_operand_builders import (
    _indexer_matrix_category,
    _indexer_rotates_basis,
)
from mindie_agent.sim.prediction.frontend.mla_indexer_geometry import (
    _index_k_owner_plan,
    _resolve_index_phase,
    index_arithmetic_dtype,
    index_cache_dtype,
    index_cache_is_packed,
    index_operands_quantized,
    sharded_index_visible_rows,
)
from mindie_agent.sim.prediction.frontend.mla_indexer_selection import semantic_index_selection
from mindie_agent.sim.prediction.frontend.mla_view_geometry import (
    FOLDED_INDEX_GROUP_ROWS,
    FOLDED_INDEX_RECORD_BYTES,
    owned_completed_rows,
)
from mindie_agent.sim.prediction.frontend.mla_window_dispatch import (
    uses_v41_partial_rotary,
)
from mindie_agent.sim.prediction.frontend.software_bindings import select
from mindie_agent.sim.prediction.projections import packed_slice_realization
from mindie_agent.sim.prediction.values.rewrite import set_input_ports
from mindie_agent.sim.prediction.values.typed import produced_values
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.frontend.index_pool_builders import (
        _PoolBuilder,
    )
    from mindie_agent.sim.prediction.frontend.index_pool_builders import (
        _PoolBuilder as _IndexBuilder,
    )
    from mindie_agent.sim.prediction.frontend.software_bindings import Selection
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.physical_mechanisms import MemoryHierarchySpec
    from mindie_agent.sim.schema.workload import RequestView

    class _IndexPathBuilder(_PoolBuilder, Protocol):
        def communicate(
            self, name: str, deps: tuple[str, ...], volume: float, family: str, axis: str, *,
            dtype: str | None = ..., shape: tuple[int, ...] | None = ...,
            sharding: OpShardingContract = ..., source_stage: int | None = ...,
            destination_stage: int | None = ..., pcp_peer_rows: int | None = ...,
        ) -> str: ...

    class _CacheIsPacked(Protocol):
        def __call__(self, model: ModelSpec, /, *, plan: LayerPlan, phase: str) -> bool: ...



def _weight_vector(
    builder: _IndexBuilder, name: str, producer: str, *, shape: tuple[int, int],
    input_dtype: str, output_dtype: str, family: str,
) -> str:
    elements = math.prod(shape)
    op_id = builder.vector(
        name, (producer,), elements, 1, family=family, dtype=output_dtype,
        shape=Slot.of(shape),
        read_bytes_override=Slot.of(elements * dtype_bytes(input_dtype)),
        write_bytes_override=Slot.of(elements * dtype_bytes(output_dtype)),
    )
    op = builder.ops[-1]
    builder.ops[-1] = op.with_quant(replace(
        op.quant, input_format=Slot.of(op_enums.parse_numeric_format(input_dtype)), output_format=Slot.of(op_enums.parse_numeric_format(output_dtype)),
    ))
    return op_id


def _dep_output_port(builder: _IndexPathBuilder, producer: str) -> str:
    op = next((item for item in reversed(builder.ops) if item.op_id == producer), None)
    outputs = produced_values(op) if op is not None else ()
    if outputs:
        return str(outputs[0]["output"])
    return "norm" if producer.endswith((".norm1", "_norm")) else "output"


def index_head_weights(
    builder: _IndexPathBuilder, *, plan: LayerPlan, model: ModelSpec, quant: QuantSpec,
    deps: str, pool_weights: str | None, tokens: int, active_tokens: int, native: bool,
) -> str:
    """Project indexer head weights and legalize required dtype/slice conversions."""
    # The per-layer resolved projection format is the operand contract; the
    # model-level preset may still be W8A8 while indexer head weights stay BF16.
    weights_dtype = compute_dtype_for(builder.quant, "indexer.weights")[1]
    weights = pool_weights or builder.matrix(
        "index_weights", (deps,), tokens, plan.index_heads, model.hidden_size,
        category="indexer.weights")
    if (pool_weights is None and weights_dtype in {"fp32", "fp16", "bf16"}
            and weights_dtype != model.activation_dtype):
        input_realization = AffinePortRealization(
            _dep_output_port(builder, deps), required_dtype=DTypeCode(weights_dtype), accepts_strided=False,
        )
        builder.ops[-1] = builder.ops[-1].with_ports(replace(
            builder.ops[-1].ports, affine_realizations=(input_realization,),
        ))
    w_op = next((item for item in reversed(builder.ops) if item.op_id == weights), None)
    w_out_dtype = (
        str(w_op.quant.output_format.text_or("") or w_op.dtype or weights_dtype).strip().lower()
        if w_op is not None else weights_dtype
    )
    phase = builder.placement["phase"]
    owner_plan: LayerPlan | None = _index_k_owner_plan(model, plan)
    eff_index_dtype: str = index_arithmetic_dtype(model, quant, plan=owner_plan, phase=phase)
    operands_quantized: bool = index_operands_quantized(quant, model, plan=owner_plan, phase=phase)
    mode1 = native and plan.index_kpool == 1 and operands_quantized and eff_index_dtype in {"fp8", "fp8_e4m3"}
    packed_fp32: bool = index_cache_is_packed(model, plan=owner_plan, phase=phase)
    int8_qli_fp16 = (
        plan.index_kpool <= 1 and operands_quantized and eff_index_dtype == "int8" and not packed_fp32
    )
    target_weight_dtype = (
        quant.index_dtype if quant.index_dtype in {"bf16", "fp16"} else model.activation_dtype
    )
    kpool_cast_scale = plan.index_kpool > 1 and w_out_dtype != target_weight_dtype
    if native and not mode1 and not packed_fp32 and not int8_qli_fp16 and not kpool_cast_scale:
        # ``aclnnPoolKeyIndexer`` and BF16/FP8 non-mode1 consumers consume the
        # checkpoint head-weight projection directly.
        return weights
    if mode1 or packed_fp32:
        weight_rows = min(tokens, active_tokens)
        if w_out_dtype != FP32_WEIGHT_DTYPE:
            weights = _weight_vector(
                builder, "index_weights_fp32", weights, shape=(weight_rows, plan.index_heads),
                input_dtype=w_out_dtype, output_dtype=FP32_WEIGHT_DTYPE, family="cast",
            )
        if packed_fp32:
            # deepseek_v41/indexer.py:184: self._output(weights_proj, hidden).float() * self.weights_scale
            weights = _weight_vector(
                builder, "index_weights_scale", weights, shape=(weight_rows, plan.index_heads),
                input_dtype=FP32_WEIGHT_DTYPE, output_dtype=FP32_WEIGHT_DTYPE, family="elementwise",
            )
        return weights
    if operands_quantized and eff_index_dtype == "int8":
        if w_out_dtype == "fp16":
            return weights
        return _weight_vector(
            builder, "index_weights_fp16", weights, shape=(min(tokens, active_tokens), plan.index_heads),
            input_dtype=w_out_dtype, output_dtype="fp16", family="cast",
        )
    if plan.index_kpool > 1:
        scale_realizations: tuple[AffinePortRealization, ...] = ()
        if w_out_dtype != target_weight_dtype:
            if pool_weights is not None and (
                resolved := packed_slice_realization(
                    builder, weights, ("index_weights",),
                    required_dtype=DTypeCode(target_weight_dtype), accepts_strided=False,
                )
            ) is not None:
                scale_realizations = (resolved[2],)
            else:
                scale_realizations = (AffinePortRealization(
                    _dep_output_port(builder, weights),
                    required_dtype=DTypeCode(target_weight_dtype), accepts_strided=False,
                ),)
        scaled = builder.vector(
            "index_weights_scale", (weights,), tokens * plan.index_heads, 1,
            dtype=target_weight_dtype, shape=Slot.of((tokens, plan.index_heads)),
        )
        if scale_realizations:
            builder.ops[-1] = builder.ops[-1].with_ports(replace(
                builder.ops[-1].ports, affine_realizations=scale_realizations,
            ))
        return scaled
    return weights


def _fold_index_cache(b: _IndexBuilder, index_store: str, rows: int) -> str:
    """Publish the 64-byte keys and 4-byte scales in eight-row PA_BBND records."""
    row_bytes = FOLDED_INDEX_RECORD_BYTES // FOLDED_INDEX_GROUP_ROWS
    groups = math.ceil(rows / FOLDED_INDEX_GROUP_ROWS)
    shape = (groups, 1, FOLDED_INDEX_RECORD_BYTES)
    op_id = b.work(
        "index_cache_fold", (index_store,), shape,
        read=rows * (row_bytes + 2 * INT32_BYTES), write=rows * row_bytes,
        family="kv_cache_write" if rows else "view", dtype="uint8",
    )
    op = b.ops[-1]
    layout = TensorLayoutDeclaration(shape=Slot.of(shape), format="PA_BBND")
    b.ops[-1] = replace(
        op, ports=replace(op.ports, output_layout=Slot.of(layout)),
        execution=replace(
            op.execution,
            lowering=replace(op.execution.lowering, native_kind=Slot.of(SymbolName("fold_indexer_cache_rows"))),
            attention=replace(op.execution.attention, valid_store_rows=Slot.of(rows)),
        ),
    )
    return op_id


def lower_index_path(
    builder: _IndexPathBuilder, *, plan: LayerPlan, model: ModelSpec, quant: QuantSpec,
    parallel: ParallelSpec, views: tuple[RequestView, ...], deps: str, runtime: Software | None,
    padded_tokens: int, valid: int, cp: int, own_block: int, long_store: str | None,
    compressed_latent: str | None, cache_ids: Mapping[int, str], index_cache_ids: Mapping[int, str],
    candidate_ids: Mapping[int, str], topk_ids: Mapping[int, str], q_norm: str,
    stage: int, stage_of: Callable[[int], int], index_rope: int, pool_binding: Selection | None,
    pcp_prefill: bool, dsa_prefill: bool, hierarchy: MemoryHierarchySpec | None = None,
    reuse_selection: bool = False, shared_topk: Mapping[int, str] | None = None,
    fused_compressor: bool = False, cache_hidden_dep: str | None = None,
    cache_views: Sequence[RequestView] | None = None, cache_padded_tokens: int | None = None,
    skip_pcp_index_gather: bool = False, machine: Hardware | None = None,
    store_rank_candidates: Sequence[int] | None = None, physical_rank: int | None = None,
    shipping_available: Callable[[str, str], bool] | None = None,
) -> tuple[str | None, str | None, str | None, str | None]:
    """[Cohesive-Pipeline] Produce the index cache and (optionally) its TopK selection."""
    b = builder
    q = padded_tokens
    native_indexer = native_indexer_active(runtime, machine)
    ratio = max(1, plan.compress_ratio)
    eff_dcp = max(int(cp), layer_dcp_degree(plan, parallel)) if dcp_indexer_sharded(model, Slot.of(runtime) if runtime is not None else EMPTY_SLOT) else int(cp)
    sharded_index = dcp_indexer_sharded(model, Slot.of(runtime) if runtime is not None else EMPTY_SLOT) and eff_dcp > 1
    idx_block = max(1, own_block // ratio)
    topk: str | None = None
    candidate: str | None = None

    def owner(mapping: Mapping[int, str], layer: int, name: str, volume: float) -> str:
        if layer not in mapping:
            raise ModelingError(f"producer_missing:{b.prefix}:{name}:{layer}")
        ready = mapping[layer]
        producer_stage = stage_of(layer)
        if producer_stage != stage:
            ready = b.communicate(name + "_transfer", (ready,), volume,
                                  "cache_transfer", "pp",
                                  source_stage=producer_stage, destination_stage=stage)
        return ready

    prod_views = cache_views if cache_views is not None else views
    prod_deps = cache_hidden_dep if cache_hidden_dep is not None else deps
    prod_q = cache_padded_tokens if cache_padded_tokens is not None else q
    prod_valid = sum(v.q_len for v in prod_views)
    index_store, pool_weights = _produce_index_cache(
        b, plan, pool_binding, prod_views, prod_deps, model, quant, prod_q, long_store,
        compressed_latent, ratio, prod_valid, fused_compressor, runtime, native_indexer,
        index_rope, parallel, idx_block, sharded_index,
        pcp_prefill=(pcp_prefill and not skip_pcp_index_gather), machine=machine,
        store_rank_candidates=store_rank_candidates, raw_block=own_block,
        shipping_available=shipping_available)
    if (pcp_prefill and not skip_pcp_index_gather and plan.index_kpool <= 1
            and plan.indexer and plan.owns_index_k and index_store is not None):
        # One stored index vector is index_dim wide, not index_heads copies of it.
        gather_phase: str | None = _resolve_index_phase(b.placement["phase"], views)
        pcp_deg = max(1, int(parallel.pcp))
        per_peer_idx_rows = max(
            (
                sum(
                    completed_rows(view.context + hi, ratio) - completed_rows(view.context + lo, ratio)
                    for view in views if view.phase == "prefill"
                    for lo, hi in pcp_rank_chunk_ranges(
                        int(view.global_q_len or view.q_len), pcp_deg, pcp_rank,
                    )
                    if hi > lo
                )
                for pcp_rank in range(pcp_deg)
            ),
            default=0,
        )
        row_bytes = index_row_bytes(model, plan.index_dim, plan=Slot.of(plan), phase=gather_phase or "")
        wire_dtype: str = index_cache_dtype(model, plan=plan, phase=gather_phase)
        wire_width = int(row_bytes / dtype_bytes(wire_dtype))
        if wire_width * dtype_bytes(wire_dtype) != row_bytes:
            wire_dtype, wire_width = "uint8", int(row_bytes)
        index_store = b.communicate(
            "pcp_index_gather", (index_store,),
            per_peer_idx_rows * row_bytes * (pcp_deg - 1),
            "allgather", "pcp", dtype=wire_dtype,
            shape=(per_peer_idx_rows * pcp_deg, wire_width), pcp_peer_rows=per_peer_idx_rows)
    cache_is_packed: _CacheIsPacked = index_cache_is_packed
    folded_store: str | None = None
    if (index_store is not None and plan.owns_candidate_blocks and prod_valid
            and _is_a5_runtime(runtime, machine)
            and cache_is_packed(model, plan=plan, phase=b.placement["phase"])):
        folded_store = _fold_index_cache(b, index_store, sum(owned_completed_rows(view, ratio) for view in prod_views))
    if reuse_selection:
        if shared_topk is None or plan.index not in shared_topk:
            raise ModelingError("mtp_shared_topk_selection_missing")
        return folded_store or index_store, shared_topk[plan.index], None, pool_weights
    if plan.indexer or plan.owns_topk or plan.index_query_per_layer:
        if index_store is None:
            if plan.scope == "draft" and plan.index_k_owner_layer_id < 0:
                index_store = deps
            else:
                owner_plan: LayerPlan | None = _index_k_owner_plan(model, plan)
                if TYPE_CHECKING:
                    assert owner_plan is not None
                index_volume: float = sum(index_selection_cost(
                    model, owner_plan, Slot.of(view.kv_len), phase=view.phase or b.placement["phase"] or ""
                ).index_read_bytes for view in views)
                index_store = owner(index_cache_ids, plan.index_k_owner_layer_id, "index_cache", index_volume)
        shard_sizes: Sequence[int] | None = None
        score_q = q
        if (plan.index_kpool > 1 and pool_binding
                and pool_binding.name == NATIVE_KEYPOOL_IMPLEMENTATION):
            from mindie_agent.sim.prediction.frontend.native_index_pool_builders import supported
            from mindie_agent.sim.prediction.frontend.native_index_pool_geometry import (
                _row_shard,
                resolve_row_shard_rank,
            )
            if supported(views=views, plan=plan, model=model, quant=quant):
                opts = pool_binding.options
                shard_sizes = _row_shard(views, plan, options=opts, runtime=runtime)
                if len(shard_sizes) > 1:
                    shard_rank = resolve_row_shard_rank(
                        opts, len(shard_sizes), physical_rank=physical_rank,
                        parallel=parallel, machine=machine,
                    )
                    score_q = shard_sizes[shard_rank]
        q_index: str = b.matrix(
            "index_q", (q_norm,), score_q,
            plan.index_heads * plan.index_dim,
            plan.q_lora_rank,
            category=_indexer_matrix_category(b.quant, "indexer.wq"),
        )
        if plan.index_kpool == 1 and index_rope:
            partial_rotary = (
                select(runtime.kernels["lowerings"], "v41_rotary")
                if runtime is not None and "lowerings" in runtime.kernels and uses_v41_partial_rotary(runtime, plan, model)
                else None
            )
            if partial_rotary is not None:
                q_index = partial_rotary.module.declare(
                    b, name="index_query_rotary", deps=(q_index,), tokens=valid,
                    heads=plan.index_heads, head_dim=plan.index_dim, rotary_width=index_rope,
                )
            else:
                q_index = b.vector(
                    "index_query_rotary", (q_index,),
                    rotary_lane_work(ROTARY_MULTIPLY_ADD_PASSES, valid * plan.index_heads, index_rope, valid, index_rope // 2), 1,
                    family="rotary", shape=Slot.of((valid, plan.index_heads, plan.index_dim)),
                    execution=OpExecutionContract(attention=OpAttentionContract(rotary_dim=Slot.of(index_rope))),
                )
        q_index = _represent_index(
            b, "index_query", q_index,
            (score_q if plan.index_kpool > 1 else valid) * plan.index_heads, plan.index_dim,
            quant=quant, model=model, rotate_basis=_indexer_rotates_basis(plan, model))
        weights = index_head_weights(
            b, plan=plan, model=model, quant=quant, deps=deps,
            pool_weights=pool_weights, tokens=score_q, active_tokens=valid, native=native_indexer)
        selection_deps = [q_index, weights, index_store]
        folded_candidates = (plan.candidate_filter and plan.candidate_source_layer_id >= 0
                             and _is_a5_runtime(runtime, machine)
                             and cache_is_packed(model, plan=plan, phase=b.placement["phase"]))
        if plan.candidate_filter:
            if folded_candidates:
                selection_deps[2] = owner(
                    index_cache_ids, plan.candidate_source_layer_id, "folded_index_cache",
                    sum(math.ceil(view.kv_len / FOLDED_INDEX_GROUP_ROWS) * FOLDED_INDEX_RECORD_BYTES for view in views),
                )
            if plan.scope == "draft" and plan.candidate_source_layer_id < 0:
                selection_deps.append(deps)
            else:
                selection_deps.append(owner(
                    candidate_ids, plan.candidate_source_layer_id, "candidate",
                    valid * (plan.candidate_topk_blocks + 1) * INT32_BYTES))
        shard = (parallel.tp if dsa_prefill
                 else eff_dcp if sharded_index else 1)
        score_interleave = own_block if ratio > 1 else idx_block
        score_rows: float | None = None
        if sharded_index:
            score_rows = sharded_index_visible_rows(
                views, parallel, score_interleave, ratio,
                sharded_dcp=eff_dcp, rank_candidates=store_rank_candidates,
                noncausal=bool(plan.noncausal_attention),
            )
        selection: str
        if folded_candidates:
            selection_inputs: tuple[str, ...] = tuple(selection_deps)
            selection = semantic_index_selection(
                b, deps=selection_inputs, views=views, plan=plan, model=model,
                quant=quant, parallel=parallel, shard=shard, prefix=b.prefix,
                padded_tokens=q, runtime=runtime, score_rows=score_rows, machine=machine,
                cp_interleave_size=score_interleave, rank_candidates=store_rank_candidates,
                sharded_dcp=eff_dcp, folded_candidates=True,
            )
            position = next(i for i, item in enumerate(b.ops) if item.op_id == selection)
            folded, candidates = selection_deps[2:]
            replace_ports: Callable[[OpSpec, Iterable[Mapping[str, str]]], OpSpec] = set_input_ports
            b.ops[position] = replace_ports(b.ops[position], (
                {"op": folded, "output": "output", "source_op": folded},
                {"op": candidates, "output": "output", "source_op": candidates},
                {"op": candidates, "output": "candidate_lengths", "source_op": candidates},
            ))
        else:
            selection = _select_index_rows(
                b, plan, pool_binding, views, model, quant, q_index, weights, index_store, q,
                runtime, hierarchy, shard_sizes, selection_deps, parallel, stage, ratio, shard,
                score_rows, machine=machine, cp_interleave_size=score_interleave,
                physical_rank=physical_rank,
                rank_candidates=(store_rank_candidates if sharded_index else None),
                sharded_dcp=(eff_dcp if sharded_index else None))
            if cache_is_packed(model, plan=plan, phase=b.placement["phase"]):
                _bind_mxfp4_indexer_ports(b, selection, q_index, index_store, valid, plan.index_topk)
        if shard > 1 and not dsa_prefill:
            return_local = int((parallel.pcp if parallel is not None else 1) or 1) <= 1 or not any(
                v.phase == "prefill" for v in views
            )
            selection = _emit_sharded_candidate_merge(
                b, selection, valid=valid, index_topk=plan.index_topk,
                eff_dcp=eff_dcp, runtime=runtime, machine=machine,
                score_rows=score_rows, return_local=return_local,
            )
        if plan.owns_candidate_blocks:
            candidate = b.work(
                "candidate_blocks", (selection,), (valid, plan.candidate_topk_blocks),
                vector=valid * plan.index_topk * CANDIDATE_BLOCK_OPS,
                read=valid * plan.index_topk * INT32_BYTES,
                write=valid * (plan.candidate_topk_blocks + 1) * INT32_BYTES,
                family="elementwise", dtype="int32",
            )
            op = b.ops[-1]
            b.ops[-1] = replace(
                op, returns=("candidate_lengths",),
                ports=OpPortContract(tensor_outputs=(TensorGeometry(
                    PortName("candidate_lengths"), Slot.of(DTypeCode.INT32), Slot.of((valid,)),
                    storage_bytes=Slot.of(valid * INT32_BYTES),
                ),)),
            )
        topk = selection
    elif plan.topk_owner_layer_id >= 0:
        topk = owner(topk_ids, plan.topk_owner_layer_id, "topk",
                     valid * plan.index_topk * INT32_BYTES)
    return (folded_store or index_store, _selection_reference(b, topk) if topk is not None else None,
            candidate, pool_weights)
