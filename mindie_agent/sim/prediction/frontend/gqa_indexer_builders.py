# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Assemble sparse GQA index preparation and selection graphs."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Protocol

from mindie_agent.sim.catalog.attention_common import comm_op, local_kv_heads
from mindie_agent.sim.catalog.cache import completed_rows
from mindie_agent.sim.catalog.context_parallel import cp_interleave, dcp_indexer_sharded
from mindie_agent.sim.catalog.ops import cache_store_op, gemm_op, vector_op
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.domain_types import AxisName
from mindie_agent.sim.ir.op_contracts import OpQuantContract, OpShardingContract
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.gqa_indexer_geometry import (
    _index_view_work,
    _is_block_msa_indexer,
    _is_qsa_pooled_indexer,
    _is_region_csa_indexer,
)
from mindie_agent.sim.prediction.frontend.gqa_indexer_scores import (
    FP32_SCORE_BYTES,
    _build_index_score_and_topk_ops,
)
from mindie_agent.sim.prediction.frontend.index_cache_builders import (
    _is_arch22_target,
    emit_index_cache_write,
)
from mindie_agent.sim.prediction.implementation_selection import is_caller_pinned_binding
from mindie_agent.sim.prediction.lowering import is_raw_eager
from mindie_agent.sim.prediction.structure_groups import declare_group
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.hardware import Device, Hardware
from mindie_agent.sim.schema.json_codec import freeze_json
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.parallel import GlobalRank
from mindie_agent.sim.schema.parallel import ParallelSpec as ParallelSpec

if TYPE_CHECKING:
    from collections.abc import MutableSequence

    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.json_codec import FrozenJsonValue
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.workload import RequestView

    class _DeclareIndexerGroup(Protocol):
        def __call__(
            self, ops: MutableSequence[OpSpec], /, *, key: str, role: str, family: str,
            members: Sequence[str], entries: Sequence[str], anchor: str,
            view: FrozenJsonValue | None, implementation: FrozenJsonValue,
            source: FrozenJsonValue | None = ..., block: str | None = ...,
            scope_role: str | None = ..., coverage: FrozenJsonValue | None = ...,
            fusion_status: str | None = ..., fusion_reason: str | None = ...,
            native_fusion_eligible: bool = ...,
        ) -> None: ...

INDEX_RMSNORM_OPS: float = 5.0


INDEX_LAYERNORM_OPS: float = 8.0


INDEX_ROPE_OPS: float = 6.0


INDEX_QUANT_OPS: float = 4.0


WEIGHT_CAST_SCALE_OPS: float = 2.0


DEFAULT_KV_BLOCK_SIZE: int = 128


REGION_CSA_DEFAULT_ROPE_DIM: int = 32
SINGLE_INDEX_KV_HEAD = 1


_UNQUANTIZED_INDEX_DTYPES: frozenset[str] = frozenset({"bf16", "bfloat16", "fp16", "float16"})


_REGION_SCORE_NATIVE_DTYPES: frozenset[str] = frozenset({"fp16", "bf16", "fp8_e4m3"})


_DTYPE_ALIASES: dict[str, str] = {
    "bfloat16": "bf16",
    "float16": "fp16",
    "fp8": "fp8_e4m3",
}


def _canonical_dtype(raw: str | None, default: str = "bf16") -> str:
    token = str(raw or "").strip().lower()
    if not token:
        return default
    return _DTYPE_ALIASES.get(token, token)


def _resolve_stage_rank(
    machine: Hardware | None,
    physical_rank: int | None,
    stage: int | None,
    parallel: ParallelSpec | None,
) -> int | None:
    """Map a replica and lane to the same lane on the requested stage."""
    if stage is None or parallel is None:
        return physical_rank
    if not 0 <= stage < parallel.pp:
        raise ModelingError(f"placement_coordinate_unknown:stage:{stage}")
    if machine is None:
        return physical_rank
    placement = machine.validate_placement(parallel)
    if physical_rank is None:
        return placement.coord_for(0, stage, 0).global_rank
    source = placement.coord_for_physical_rank(GlobalRank(physical_rank))
    return placement.coord_for(source.replica, stage, source.local_rank).global_rank


def _target_device_for_rank(
    machine: Hardware | Device | None,
    physical_rank: int | None,
    *,
    stage: int | None = None,
    parallel: ParallelSpec | None = None,
) -> Hardware | Device | None:
    """Resolve the physical die for ``(physical_rank, stage)`` on heterogeneous multi-die machines."""
    placement_hw = None if isinstance(machine, Device) else machine
    resolved_rank = _resolve_stage_rank(placement_hw, physical_rank, stage, parallel)
    if placement_hw is None or resolved_rank is None:
        return machine
    for die in placement_hw.dies:
        if die.rank == resolved_rank:
            return die
    raise ModelingError(f"hardware_placement_unknown:{resolved_rank}")


def _machine_supports_fp8(runtime: Software | None, machine: Hardware | Device | None) -> bool:
    """True unless target is Arch22 (A2/A3) or declares a ComputeArchSpec without native FP8."""
    if _is_arch22_target(runtime, machine):
        return False
    if isinstance(machine, Device):
        compute_arch = machine.compute_arch
    elif machine is not None and machine.dies:
        compute_arch = machine.dies[0].compute_arch
    else:
        compute_arch = None
    if compute_arch is not None and compute_arch.has_native_modes():
        return bool(compute_arch.supports_native("matrix", "fp8_e4m3"))
    return True


def _region_csa_precision(quant: QuantSpec, runtime: Software | None, machine: Hardware | Device | None) -> tuple[str, str]:
    """Resolve ``(cache_dtype, scale_dtype)`` for Step-5 region-CSA indexers.

    On FP8-capable targets (A5 / Arch35), Step-5 region-CSA stores unscaled
    ``fp8_e4m3`` summaries and scores with ``npu_indexer_region_score`` (which
    accepts only FP16/BF16/FP8 E4M3FN). On Arch22 (A2/A3) or non-FP8 targets,
    honor ``quant.index_dtype``. The cache writer rejects explicit
    ``fp8_e4m3`` declarations on Arch22.
    """
    if _machine_supports_fp8(runtime, machine):
        return "fp8_e4m3", "none"
    raw_dtype = quant.index_dtype.strip().lower()
    raw_scale = str(((quant.index_scale_dtype if quant is not None else "") if quant is not None else "") or "").strip().lower()
    eff_dtype = _DTYPE_ALIASES.get(raw_dtype, raw_dtype)
    dtype_bytes(eff_dtype)
    if eff_dtype in _UNQUANTIZED_INDEX_DTYPES:
        eff_scale = "none"
    elif raw_scale:
        eff_scale = raw_scale
    else:
        eff_scale = "fp32"
    return eff_dtype, eff_scale


def _store_ops(emitted: OpSpec | Sequence[OpSpec]) -> tuple[OpSpec, ...]:
    if isinstance(emitted, OpSpec):
        return (emitted,)
    return tuple(emitted)


def _emit_index_store(
    *,
    prefix: str,
    deps: tuple[str, ...],
    stage: int,
    layer: int,
    requests: tuple[str, ...],
    phase: str,
    rows: int,
    completed_rows: int | None = None,
    views: Sequence[RequestView] | None = None,
    row_bytes: float,
    idx_dim: int,
    idx_kv_heads: int = 1,
    cache_dtype: str | None = None,
    scale_dtype: str | None = None,
    plan: LayerPlan | None,
    model: ModelSpec,
    quant: QuantSpec,
    runtime: Software | None,
    machine: Hardware | Device | None,
) -> tuple[OpSpec, ...]:
    if not is_raw_eager(runtime):
        emitted = emit_index_cache_write(
            op_id=prefix + ".index_store",
            prefix=prefix,
            deps=deps,
            stage=stage,
            layer=layer,
            requests=requests,
            phase=phase,
            rows=rows,
            completed_rows=completed_rows,
            views=views,
            dim=idx_dim,
            index_dim=idx_dim,
            heads=idx_kv_heads,
            cache_dtype=cache_dtype,
            scale_dtype=scale_dtype,
            row_bytes=row_bytes,
            plan=plan,
            model=model,
            quant=quant,
            runtime=runtime,
            machine=machine,
        )
        return _store_ops(emitted)
    if plan is not None and not ((plan.owns_index_k if plan is not None else False) or (plan.indexer if plan is not None else False)):
        return ()
    fallback_rows = rows if completed_rows is None else completed_rows
    fallback = cache_store_op(
        op_id=prefix + ".index_store",
        deps=deps,
        stage=stage,
        layer=layer,
        requests=requests,
        phase=phase,
        recipe="index_store",
        rows=fallback_rows,
        row_bytes=max(1, int(round(row_bytes))),
        dtype=cache_dtype or quant.index_dtype,
        kind="index_store",
    )
    return (fallback,)


def lower_gqa_indexer(
    ops: list[OpSpec],
    *,
    prefix: str,
    plan: LayerPlan,
    views: Sequence[RequestView],
    stage: int,
    deps: str,
    model: ModelSpec,
    parallel: ParallelSpec,
    quant: QuantSpec,
    mode: str,
    padded_tokens: int,
    valid: int,
    pcp_prefill: bool,
    runtime: Software | None = None,
    topk_ids: Mapping[int, str] | None = None,
    index_cache_ids: Mapping[int, str] | None = None,
    machine: Hardware | Device | None = None,
    physical_rank: int | None = None,
) -> tuple[int, int, int, str | None, str | None, str | None]:
    """Lower GQA sparse indexer ops; return ``(eff_topk, sel_topk, block_size, index_store_id, topk_id, candidate_id)``."""
    plans = model.layer_plans
    idx_raw, sel_raw = int(plan.index_k_owner_layer_id), int(plan.topk_owner_layer_id)
    if plan.indexer:
        idx_owner = sel_owner = plan.index
    else:
        idx_owner = idx_raw if 0 <= idx_raw < plan.index else -1
        sel_owner = (
            sel_raw
            if 0 <= sel_raw < min(plan.index, len(plans))
            and (plans[sel_raw].indexer or plans[sel_raw].owns_topk)
            else idx_owner
        )
    has_indexer = bool(
        plan.indexer or plan.owns_topk or idx_owner >= 0 or sel_owner >= 0
    )
    eff_topk = int(plan.index_topk) if has_indexer else 0
    index_store_id = candidate_id = None
    topk_id = (topk_ids or {}).get(sel_owner) if sel_owner >= 0 else None
    idx_ratio = max(1, int(plan.compress_ratio or 1), int(plan.index_kpool or 1))
    cand_topk = int((plan.candidate_topk_blocks if plan is not None else 0) or 0)
    if _is_block_msa_indexer(plan) and cand_topk > 0:
        sel_topk = cand_topk
    else:
        sel_topk = max(1, eff_topk // idx_ratio) if idx_ratio > 1 else eff_topk
    block_size = max(
        1,
        int(
            (runtime.kv_block_size if runtime is not None else DEFAULT_KV_BLOCK_SIZE)
            or DEFAULT_KV_BLOCK_SIZE
        ),
    )
    user_pinned_idx = (
        is_caller_pinned_binding(runtime, "families", "indexer")
        or is_caller_pinned_binding(runtime, "recipes", "index_scores")
    )
    requests = tuple(view.request_id for view in views)
    if eff_topk > 0 and (plan.indexer or plan.owns_index_k or plan.owns_topk):
        tp = max(1, int((parallel.tp if parallel is not None else 1) or 1))
        if _is_region_csa_indexer(plan):
            attn_local_kv = local_kv_heads(max(1, int((plan.num_kv_heads if plan is not None else 1) or 1)), tp)
            if attn_local_kv != 1:
                raise ModelingError(
                    f"step5_region_csa_requires_single_local_kv_head:"
                    f"num_kv_heads={plan.num_kv_heads}:tp={tp}:local={attn_local_kv}"
                )
        raw_idx_kv_heads = max(
            1,
            SINGLE_INDEX_KV_HEAD,
        )
        local_idx_kv_heads = local_kv_heads(raw_idx_kv_heads, tp)
        eff_dcp = (
            max(1, int((parallel.cp if parallel is not None else 1) or 1))
            if dcp_indexer_sharded(model, Slot.of(runtime) if runtime is not None else EMPTY_SLOT) else 1
        )
        target_hw = _target_device_for_rank(
            machine, physical_rank, stage=stage, parallel=parallel,
        )
        is_region = _is_region_csa_indexer(plan)
        region_dtype, region_scale_dtype = (
            _region_csa_precision(quant, runtime, target_hw)
            if is_region else (None, None)
        )
        native_region_supported = (
            _machine_supports_fp8(runtime, target_hw)
            and region_dtype in _REGION_SCORE_NATIVE_DTYPES
        ) if is_region else False
        work: tuple[float, int, int, int, list[int], list[int], int, list[int]] = _index_view_work(
            model, plan, views, idx_ratio, valid, block_size,
            local_idx_kv_heads=local_idx_kv_heads, parallel=parallel, eff_dcp=eff_dcp,
            tp=tp, runtime=runtime,
            region_dtype=region_dtype, region_scale_dtype=region_scale_dtype)
        (row_bytes, idx_heads, idx_dim, new_idx_rows, rows_by_view,
         shared_idx_by_view, scored_rows, pairs_by_view) = work
        prep_ops, q_ready_id, weights_ready_id, store_ops, pcp_idx_ops, idx_store_id, idx_ready = _index_cache_inputs(
            prefix, deps, stage, plan, requests, padded_tokens, idx_heads, idx_dim,
            model, quant, mode, valid, new_idx_rows, row_bytes, runtime, target_hw,
            pcp_prefill, views, idx_ratio, parallel, local_idx_kv_heads=local_idx_kv_heads,
            region_dtype=region_dtype, region_scale_dtype=region_scale_dtype)
        tail_ops, scores_anchor, topk_anchor, fused_flag = _build_index_score_and_topk_ops(
            prefix=prefix,
            plan=plan,
            views=views,
            stage=stage,
            requests=requests,
            quant=quant,
            mode=mode,
            valid=valid,
            padded_tokens=padded_tokens,
            idx_heads=idx_heads,
            idx_dim=idx_dim,
            row_bytes=row_bytes,
            rows_by_view=rows_by_view,
            shared_idx_by_view=shared_idx_by_view,
            scored_rows=scored_rows,
            idx_wq_id=q_ready_id,
            idx_weights_id=weights_ready_id,
            idx_ready=idx_ready,
            idx_ratio=idx_ratio,
            sel_topk=sel_topk,
            user_pinned_idx=user_pinned_idx,
            runtime=runtime,
            pairs_by_view=pairs_by_view,
            eff_dcp=eff_dcp,
            cp_stride=(cp_interleave(Slot.of(runtime) if runtime is not None else EMPTY_SLOT) if runtime is not None else block_size),
            region_dtype=region_dtype,
            native_region_supported=native_region_supported,
        )
        ops.extend((*prep_ops, *store_ops, *pcp_idx_ops, *tail_ops))
        _declare_gqa_indexer_group(
            ops, prefix=prefix, plan=plan, parallel=parallel, model=model,
            quant=quant, views=views, padded_tokens=padded_tokens,
            idx_heads=idx_heads, idx_dim=idx_dim, sel_topk=sel_topk,
            idx_ratio=idx_ratio, scores_id=scores_anchor, topk_id=topk_anchor,
            fused_topk=fused_flag,
            region_dtype=region_dtype, region_scale_dtype=region_scale_dtype,
            native_region_supported=native_region_supported,
        )
        index_store_id, topk_id = idx_store_id, topk_anchor
    elif idx_owner >= 0:
        index_store_id = (index_cache_ids or {}).get(idx_owner)
    return eff_topk, sel_topk, block_size, index_store_id, topk_id, candidate_id


def _declare_gqa_indexer_group(
    ops: list[OpSpec], *, prefix: str, plan: LayerPlan, parallel: ParallelSpec,
    model: ModelSpec, quant: QuantSpec, views: Sequence[RequestView], padded_tokens: int,
    idx_heads: int, idx_dim: int, sel_topk: int, idx_ratio: int, scores_id: str, topk_id: str,
    fused_topk: bool = False,
    region_dtype: str | None = None,
    region_scale_dtype: str | None = None,
    native_region_supported: bool = True,
) -> None:
    """Unconditionally declare the GQA sparse indexer semantic subgraph."""
    quantized = quant.index_dtype not in {"bf16", "fp16"}
    is_region = _is_region_csa_indexer(plan)
    if is_region:
        role, family = "pool_key_indexer", "pooled_indexer"
        native_kind = "IndexerRegionScore" if native_region_supported else "AnalyticalRegionScore"
    elif _is_block_msa_indexer(plan):
        role, family, native_kind = "lightning_indexer", "dsa", "MsaIndexScore"
    elif _is_qsa_pooled_indexer(plan):
        role, family, native_kind = "pool_key_indexer", "pooled_indexer", "LightningIndexerV2"
    elif int(plan.index_kpool or 1) > 1:
        role, family, native_kind = "pool_key_indexer", "pooled_indexer", "PoolKeyIndexer"
    elif quantized:
        role, family, native_kind = (
            "quant_lightning_indexer", "dsa", "VllmAscendQuantLightningIndexerV2")
    else:
        role, family, native_kind = "lightning_indexer", "dsa", "LightningIndexer"
    partition = tuple(
        {"query": v.q_len, "context": v.context, "kv_length": v.kv_len}
        for v in views
    )
    members = (scores_id,) if scores_id == topk_id else (scores_id, topk_id)
    single_op = fused_topk and scores_id == topk_id
    is_qsa = _is_qsa_pooled_indexer(plan)
    eff_query_dtype = (region_dtype or quant.index_dtype) if is_region else quant.index_dtype
    eff_scale_dtype = (
        region_scale_dtype
        if (is_region and region_scale_dtype is not None)
        else quant.index_scale_dtype
    )
    if is_region or is_qsa:
        eff_weight_dtype = "fp32"
    elif quant.index_dtype == "int8":
        eff_weight_dtype = "fp16"
    else:
        eff_weight_dtype = model.activation_dtype
    declare_indexer_group: _DeclareIndexerGroup = declare_group
    declare_indexer_group(
        ops, key=prefix + "." + role, role=role, family=family,
        members=members, entries=(scores_id,), anchor=topk_id,
        block="attention",
        view=freeze_json(project_json({
            "tokens": sum(v.q_len for v in views), "physical_tokens": padded_tokens,
            "sequence_partition": partition, "compression_ratio": max(1, idx_ratio),
            "heads": idx_heads, "width": idx_dim, "topk": sel_topk,
            "query_dtype": eff_query_dtype,
            "weight_dtype": eff_weight_dtype,
            "cache_dtype": eff_query_dtype,
            "selection_output_dtype": "int32",
            "scale_dtype": eff_scale_dtype,
        })),
        implementation=freeze_json(project_json({
            "native_kind": native_kind,
            "conditions": {
                "cp": int(parallel.cp), "pcp": int(parallel.pcp),
                "candidate_filter": bool(plan.candidate_filter),
                "source_selection": "gqa_fused_score_topk" if fused_topk else "gqa_semantic_score_and_topk_projection",
                "timing_boundary": "fused_single_op" if single_op else "separate_declared_operators",
            },
        })),
        source=freeze_json(project_json({"kind": "semantic_builder",
                "module": __name__})),
        fusion_status="fused_single_op" if single_op else "unfused_decomposed",
        fusion_reason=(
            ("region_csa_single_op" if native_region_supported else "region_csa_analytical_arch22")
            if (single_op and is_region)
            else ("qsa_lightning_indexer_v2_fused_topk_then_pack" if fused_topk else "gqa_indexer_separate_score_and_topk")
        ),
        native_fusion_eligible=(single_op and (native_region_supported or not is_region)),
    )


def _region_csa_prep_ops(
    *, prefix: str, deps: str, stage: int, plan: LayerPlan, requests: tuple[str, ...],
    padded_tokens: int, idx_heads: int, idx_dim: int, local_k_heads: int,
    idx_wq: OpSpec, idx_wk: OpSpec, model: ModelSpec, quant: QuantSpec, mode: str,
    region_dtype: str = "fp8_e4m3",
) -> tuple[tuple[OpSpec, ...], str, str, tuple[str, ...]]:
    """Emit Step-5 region CSA Z/weight projections, Q/K norms, RoPE, and query quant/cast."""
    act_dtype = model.activation_dtype
    act_bytes = float(dtype_bytes(act_dtype))
    idx_wz = gemm_op(
        op_id=prefix + ".index_wz",
        deps=(deps,),
        stage=stage,
        layer=plan.index,
        requests=requests,
        m=padded_tokens,
        n=local_k_heads * idx_dim,
        k=model.hidden_size,
        quant=quant,
        category="indexer",
        phase=mode,
        recipe="index_wz",
        family="index_projection",
    )
    idx_weights = gemm_op(
        op_id=prefix + ".index_weights",
        deps=(deps,),
        stage=stage,
        layer=plan.index,
        requests=requests,
        m=padded_tokens,
        n=idx_heads,
        k=model.hidden_size,
        quant=quant,
        category="indexer.weights",
        phase=mode,
        recipe="index_weights",
        family="index_projection",
    )
    prep: list[OpSpec] = [idx_wq, idx_wk, idx_wz, idx_weights]
    w_elems = padded_tokens * idx_heads
    weights_ready_op = vector_op(
        op_id=prefix + ".index_weights_fp32",
        deps=(idx_weights.op_id,),
        stage=stage,
        layer=plan.index,
        requests=requests,
        elements=w_elems,
        ops_per_element=WEIGHT_CAST_SCALE_OPS,
        dtype="fp32",
        family="cast",
        phase=mode,
        recipe="index_weights_fp32",
        read_bytes_override=Slot.of(float(w_elems) * act_bytes),
        write_bytes_override=Slot.of(float(w_elems) * float(FP32_SCORE_BYTES)),
        shape=Slot.of((padded_tokens, idx_heads)),
        quant_contract=OpQuantContract(
            input_format=Slot.of(op_enums.parse_numeric_format(act_dtype)),
            output_format=Slot.of('fp32'),
        ),
    )
    prep.append(weights_ready_op)
    q_elems = padded_tokens * idx_heads * idx_dim
    k_elems = padded_tokens * local_k_heads * idx_dim
    q_norm = vector_op(
        op_id=prefix + ".index_q_norm",
        deps=(idx_wq.op_id,),
        stage=stage,
        layer=plan.index,
        requests=requests,
        elements=q_elems,
        ops_per_element=INDEX_RMSNORM_OPS,
        dtype=act_dtype,
        family="rmsnorm",
        phase=mode,
        recipe="index_q_norm",
        read_bytes_override=Slot.of(float(q_elems) * act_bytes + float(idx_dim * FP32_SCORE_BYTES)),
        write_bytes_override=Slot.of(float(q_elems) * act_bytes),
        shape=Slot.of((padded_tokens, idx_heads, idx_dim)),
    )
    k_norm = vector_op(
        op_id=prefix + ".index_k_norm",
        deps=(idx_wk.op_id,),
        stage=stage,
        layer=plan.index,
        requests=requests,
        elements=k_elems,
        ops_per_element=INDEX_LAYERNORM_OPS,
        dtype=act_dtype,
        family="layernorm",
        phase=mode,
        recipe="index_k_norm",
        read_bytes_override=Slot.of(float(k_elems) * act_bytes + float(2 * idx_dim * FP32_SCORE_BYTES)),
        write_bytes_override=Slot.of(float(k_elems) * act_bytes),
        shape=Slot.of((padded_tokens, local_k_heads, idx_dim)),
    )
    qk_elems = q_elems + k_elems
    declared_rope = REGION_CSA_DEFAULT_ROPE_DIM
    rope_dim = min(idx_dim, max(1, declared_rope))
    rope_elems = padded_tokens * (idx_heads + local_k_heads) * rope_dim
    qk_rope = vector_op(
        op_id=prefix + ".index_qk_rope",
        deps=(q_norm.op_id, k_norm.op_id),
        stage=stage,
        layer=plan.index,
        requests=requests,
        elements=rope_elems,
        ops_per_element=INDEX_ROPE_OPS,
        dtype=act_dtype,
        family="rotary",
        phase=mode,
        recipe="rotary",
        read_bytes_override=Slot.of(float(qk_elems) * act_bytes + float(padded_tokens * rope_dim) * act_bytes),
        write_bytes_override=Slot.of(float(qk_elems) * act_bytes),
        shape=Slot.of((padded_tokens, idx_heads + local_k_heads, idx_dim)),
    )
    prep.extend((q_norm, k_norm, qk_rope))
    q_ready_id = qk_rope.op_id
    eff_region_dt = _canonical_dtype(region_dtype, default=_canonical_dtype(act_dtype))
    if eff_region_dt != _canonical_dtype(act_dtype):
        is_quant = eff_region_dt not in _UNQUANTIZED_INDEX_DTYPES
        q_convert = vector_op(
            op_id=prefix + (".index_q_quant" if is_quant else ".index_q_cast"),
            deps=(qk_rope.op_id,),
            stage=stage,
            layer=plan.index,
            requests=requests,
            elements=q_elems,
            ops_per_element=INDEX_QUANT_OPS if is_quant else 1.0,
            dtype=eff_region_dt,
            family="quantize" if is_quant else "cast",
            phase=mode,
            recipe="index_q_quant" if is_quant else "index_q_cast",
            read_bytes_override=Slot.of(float(q_elems) * act_bytes),
            write_bytes_override=Slot.of(float(q_elems) * float(dtype_bytes(eff_region_dt))),
            shape=Slot.of((padded_tokens, idx_heads, idx_dim)),
            quant_contract=OpQuantContract(
                input_format=Slot.of(op_enums.parse_numeric_format(act_dtype)),
                output_format=Slot.of(op_enums.parse_numeric_format(eff_region_dt)),
            ),
        )
        prep.append(q_convert)
        q_ready_id = q_convert.op_id
    return tuple(prep), q_ready_id, weights_ready_op.op_id, (qk_rope.op_id, idx_wz.op_id)


def _index_cache_inputs(
    prefix: str, deps: str, stage: int, plan: LayerPlan, requests: tuple[str, ...],
    padded_tokens: int, idx_heads: int, idx_dim: int, model: ModelSpec, quant: QuantSpec,
    mode: str, valid: int, new_idx_rows: int, row_bytes: float, runtime: Software | None,
    machine: Hardware | Device | None, pcp_prefill: bool, views: Sequence[RequestView],
    idx_ratio: int, parallel: ParallelSpec,
    *, local_idx_kv_heads: int = 1,
    region_dtype: str | None = None,
    region_scale_dtype: str | None = None,
) -> tuple[tuple[OpSpec, ...], str, str | None, tuple[OpSpec, ...], tuple[OpSpec, ...], str | None, str]:
    local_k_heads = max(1, int(local_idx_kv_heads))
    idx_wq = gemm_op(
        op_id=prefix + ".index_wq",
        deps=(deps,),
        stage=stage,
        layer=plan.index,
        requests=requests,
        m=padded_tokens,
        n=idx_heads * idx_dim,
        k=model.hidden_size,
        quant=quant,
        category="indexer",
        phase=mode,
        recipe="index_wq",
        family="index_projection",
    )
    idx_wk = gemm_op(
        op_id=prefix + ".index_wk",
        deps=(deps,),
        stage=stage,
        layer=plan.index,
        requests=requests,
        m=padded_tokens,
        n=local_k_heads * idx_dim,
        k=model.hidden_size,
        quant=quant,
        category="indexer",
        phase=mode,
        recipe="index_wk",
        family="index_projection",
    )
    is_region = _is_region_csa_indexer(plan)
    weights_ready_id: str | None
    if is_region:
        eff_region_dt, eff_region_scale = (
            (region_dtype, region_scale_dtype)
            if (region_dtype is not None and region_scale_dtype is not None)
            else _region_csa_precision(quant, runtime, machine)
        )
        prep_ops, q_ready_id, weights_ready_id, store_deps = _region_csa_prep_ops(
            prefix=prefix, deps=deps, stage=stage, plan=plan, requests=requests,
            padded_tokens=padded_tokens, idx_heads=idx_heads, idx_dim=idx_dim,
            local_k_heads=local_k_heads, idx_wq=idx_wq, idx_wk=idx_wk,
            model=model, quant=quant, mode=mode, region_dtype=eff_region_dt,
        )
        k_ready_id = store_deps[0]
        store_cache_dtype: str | None = eff_region_dt
        store_scale_dtype: str | None = eff_region_scale
    else:
        prep_ops = (idx_wq, idx_wk)
        q_ready_id = idx_wq.op_id
        weights_ready_id = None
        k_ready_id = idx_wk.op_id
        store_deps = (k_ready_id,)
        store_cache_dtype = None
        store_scale_dtype = None
    store_ops = _emit_index_store(
        prefix=prefix,
        deps=store_deps,
        stage=stage,
        layer=plan.index,
        requests=requests,
        phase=mode,
        rows=valid,
        completed_rows=new_idx_rows,
        views=views,
        row_bytes=row_bytes,
        idx_dim=idx_dim,
        idx_kv_heads=local_k_heads,
        cache_dtype=store_cache_dtype,
        scale_dtype=store_scale_dtype,
        plan=plan,
        model=model,
        quant=quant,
        runtime=runtime,
        machine=machine,
    )
    idx_store_id = store_ops[-1].op_id if store_ops else None
    pcp_idx_ops: tuple[OpSpec, ...] = ()
    idx_ready = idx_store_id or k_ready_id
    if pcp_prefill:
        if plan.index_kpool > 1:
            global_idx_rows = sum(
                (v.context + (v.global_q_len or v.q_len)) // plan.index_kpool
                - v.context // plan.index_kpool
                for v in views
                if v.phase == "prefill"
            )
        else:
            global_idx_rows = sum(
                completed_rows(v.context + (v.global_q_len or v.q_len), idx_ratio)
                - completed_rows(v.context, idx_ratio)
                for v in views
                if v.phase == "prefill"
            )
        idx_gather = comm_op(
            op_id=prefix + ".pcp_index_gather",
            deps=(idx_ready,),
            stage=stage,
            layer=plan.index,
            requests=requests,
            family="allgather",
            phase=mode,
            recipe="pcp_index_gather",
            dtype=store_ops[-1].dtype if store_ops else store_cache_dtype or quant.index_dtype,
            link_bytes=float(
                global_idx_rows * row_bytes * (parallel.pcp - 1) / parallel.pcp
            ),
            shape=(max(1, global_idx_rows), idx_dim),
            sharding=OpShardingContract(group_axis=Slot.of(AxisName('pcp'))),
        )
        pcp_idx_ops = (idx_gather,)
        idx_ready = idx_gather.op_id
    return prep_ops, q_ready_id, weights_ready_id, store_ops, pcp_idx_ops, idx_store_id, idx_ready
