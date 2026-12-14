# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit projection-only, shared-KV, and shared SSA attention graph primitives."""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import replace
from math import ceil
from typing import TYPE_CHECKING

from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.sim.catalog.cache import local_kv_heads
from mindie_agent.sim.catalog.cache_format import gqa_kv_formats
from mindie_agent.sim.catalog.context_parallel import (
    DEFAULT_CP_INTERLEAVE,
    layer_dcp_degree,
    owned_positions,
)
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    EMPTY_OP_QUANT_CONTRACT,
    EMPTY_OP_SHARDING_CONTRACT,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    EMPTY_LOGICAL_OP_ATTRIBUTES,
    LogicalOpAttributes,
    MemoryAccessDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    EMPTY_OP_EXECUTION_CONTRACT,
    OpAttentionContract,
    OpExecutionContract,
)
from mindie_agent.sim.ir.op_semantics import OpAlgebraicSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.ir.window_lag import (
    LogicalRegionTransfer,
    MemoryPoolTier,
    TransferOffloadSemantics,
    TransferPlaneKind,
)
from mindie_agent.sim.prediction.lowering import build_gemm_logical
from mindie_agent.sim.prediction.ssa.params import SsaCollectiveKind
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format

if TYPE_CHECKING:
    from typing import Protocol

    from mindie_agent.sim.catalog.cache_format import CacheFormat
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.workload import RequestView

    class _CacheIds(Protocol):
        def __contains__(self, layer: int, /) -> bool: ...

        def __getitem__(self, layer: int, /) -> str: ...


_MX_SCALE_GROUP_SIZE = 32
_MX_V_SCALE_TOKEN_GROUP = 32
_MX_SCALE_DTYPES = frozenset({"fp8_e8m0", "e8m0"})
_FP8_E4M3_DTYPES = frozenset({"fp8_e4m3", "mxfp8"})


def _logical_role(phase: str) -> LogicalRole:
    match phase:
        case "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify":
            return phase
        case "draft_prefill":
            return "draft"
        case "denoise_step":
            return "denoise"
        case _:
            raise ModelingError(f"unsupported_ssa_logical_role:{phase}")


def _dtype_code(raw: str) -> DTypeCode:
    match raw:
        case "w4a8":
            return DTypeCode.INT4
        case "w8a8":
            return DTypeCode.INT8
        case _:
            return parse_dtype_code(canonical_format(raw))


def _logical_bytes(shape: tuple[int, ...], dtype: DTypeCode) -> int:
    return round(math.prod(shape) * dtype_bytes(dtype.value)) if shape else 0


def _gemm_node_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
    requests: tuple[str, ...], m: int, n: int, k: int, quant: QuantSpec,
    category: str, phase: str, family: str = "gemm",
    activation_dtype: str = "", output_dtype: str = "", prequant_dtype: str = "",
    ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
    quant_contract: OpQuantContract = EMPTY_OP_QUANT_CONTRACT,
    sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT,
    execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT,
) -> LogicalOpNode:
    """Build one complete strongly-typed SSA GEMM ``LogicalOpNode`` via ``lowering.build_gemm_logical``."""
    return build_gemm_logical(
        op_id=op_id, deps=deps, stage=stage, layer=layer, requests=requests, m=m, n=n, k=k,
        quant=quant, category=category, phase=phase, family=family,
        activation_dtype=activation_dtype, output_dtype=output_dtype, prequant_dtype=prequant_dtype,
        ports=ports, quant_contract=quant_contract, sharding=sharding,
        execution=execution, semantics=semantics, include_resource_work=False,
    )


def _barrier_node_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
    requests: tuple[str, ...], phase: str,
    execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
) -> LogicalOpNode:
    """Build one pure SSA barrier ``LogicalOpNode``."""
    return LogicalOpNode(
        op_id=op_id, semantic_kind="barrier", layer_idx=layer, role=_logical_role(phase),
        logical_inputs=(), logical_outputs=(), data_deps=deps, control_deps=(),
        quant_role="barrier", execution=execution, stage=stage, requests=requests,
    )


def _vector_node_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
    requests: tuple[str, ...], phase: str, family: str, dtype: str,
    shape: tuple[int, ...],
    inputs: tuple[TensorSpec, ...] = (),
    outputs: tuple[TensorSpec, ...] = (),
    control_deps: tuple[str, ...] = (),
    ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
    quant: OpQuantContract = EMPTY_OP_QUANT_CONTRACT,
    sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT,
    execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT,
    quant_role: op_enums.QuantRole = "vector",
    logical_attrs: LogicalOpAttributes = EMPTY_LOGICAL_OP_ATTRIBUTES,
) -> LogicalOpNode:
    """Build one complete strongly-typed SSA vector/view/copy ``LogicalOpNode``."""
    dt = _dtype_code(dtype)
    eff_outputs = outputs if outputs else (TensorSpec("output", shape, dt, _logical_bytes(shape, dt)),)
    in_fmt = quant.input_format.text_or(dtype)
    out_fmt = quant.output_format.text_or(dtype)
    q_contract = replace(
        quant,
        input_format=Slot.of(op_enums.parse_numeric_format(in_fmt)),
        output_format=Slot.of(op_enums.parse_numeric_format(out_fmt)),
    )
    exec_contract = replace(
        execution,
        lowering=replace(execution.lowering, semantic_family=Slot.of(OpFamilyId(family))),
    )
    return LogicalOpNode(
        op_id=op_id, semantic_kind=op_enums.parse_kernel_family(family), layer_idx=layer,
        role=_logical_role(phase), logical_inputs=inputs, logical_outputs=eff_outputs,
        data_deps=deps, control_deps=control_deps, quant_role=quant_role,
        semantics=semantics, logical_attrs=logical_attrs, ports=ports, quant=q_contract,
        sharding=sharding, execution=exec_contract, stage=stage, requests=requests,
    )


def _collective_node_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
    requests: tuple[str, ...], phase: str, kind: SsaCollectiveKind,
    axis: MeshAxisName, group_size: int, in_dims: tuple[int, ...], dtype: str,
    dim: int = 0, steps: Slot[int] = EMPTY_SLOT, stream: str = "",
    input_port: str = "x", producer_port: str = "output",
) -> LogicalOpNode:
    """Emit one strongly-typed SSA collective ``LogicalOpNode`` via ``LogicalGraphBuilder``."""
    builder = LogicalGraphBuilder(layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests)
    producer = NodeId(deps[0]) if deps else None
    x = builder.input(input_port, in_dims, _dtype_code(dtype), producer=producer, port=PortName(producer_port))
    builder.collective(x, kind=kind, axis=axis, group_size=group_size, dim=dim, name=op_id, stream=stream)
    (node,) = builder.emit_logical_nodes()
    sharding = replace(node.sharding, steps=steps) if steps.present else node.sharding
    return replace(node, data_deps=deps, sharding=sharding)


def _cache_store_node_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int,
    requests: tuple[str, ...], phase: str, rows: int, row_bytes: float,
    dtype: str, kind: op_enums.CacheKind,
) -> LogicalOpNode:
    """Emit one strongly-typed SSA cache_store ``LogicalOpNode`` via ``LogicalGraphBuilder``."""
    eff_rows = max(0, int(rows))
    shape = (max(1, eff_rows), max(1, int(row_bytes)))
    builder = LogicalGraphBuilder(layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests)
    x = builder.input("x", shape, _dtype_code(dtype), producer=NodeId(deps[0]) if deps else None)
    builder.cache_store(
        x, kind="cache_store", cache_kind=Slot.of(kind), row_bytes=Slot.of(int(round(row_bytes))), name=op_id,
    )
    (node,) = builder.emit_logical_nodes()
    return replace(
        node, data_deps=deps,
        execution=replace(
            node.execution,
            attention=replace(node.execution.attention, cache_visible=Slot.of(True)),
            memory=replace(
                node.execution.memory, cache_row_bytes=Slot.of(float(row_bytes)),
                memory_accesses=(
                    *node.execution.memory.memory_accesses,
                    MemoryAccessDeclaration(kind, "write", eff_rows * row_bytes, residency=Slot.of("cache")),
                ),
            ),
        ),
    )


def _is_mxfp8_fmt(fmt: CacheFormat | None) -> bool:
    return (
        fmt is not None and str(fmt.dtype or "").strip().lower() in _FP8_E4M3_DTYPES
        and int(fmt.group_size or 0) == _MX_SCALE_GROUP_SIZE
        and str(fmt.scale_dtype or "").strip().lower() in _MX_SCALE_DTYPES
        and int(fmt.suffix_elements or 0) == 0 and int(fmt.packed_elements or 1) == 1
    )


def _gqa_kv_row_bytes(
    model: ModelSpec | None, plan: LayerPlan, kv_heads: int, v_dim: int, quant: QuantSpec, mode: str,
) -> float:
    """Resolve physical per-token GQA KV cache row bytes matching the cache producer."""
    if model is not None:
        key_fmt, value_fmt, shared_format = gqa_kv_formats(model, plan=Slot.of(plan), phase=mode)
        if shared_format:
            return float(key_fmt.row_bytes(kv_heads * (plan.head_dim + v_dim)))
        return float(key_fmt.row_bytes(kv_heads * plan.head_dim) + value_fmt.row_bytes(kv_heads * v_dim))
    return float(kv_heads * (plan.head_dim + v_dim) * dtype_bytes(quant.kv_dtype))


def _gqa_kv_transfer_bytes(
    model: ModelSpec | None, plan: LayerPlan, kv_heads: int, v_dim: int, quant: QuantSpec, mode: str, tokens: int,
) -> float:
    """Physical bytes for ``tokens`` of GQA KV cache, preserving MXFP8 V token-group scales."""
    if tokens <= 0:
        return 0.0
    if model is not None:
        key_fmt, value_fmt, _shared = gqa_kv_formats(model, plan=Slot.of(plan), phase=mode)
        if _is_mxfp8_fmt(key_fmt) and _is_mxfp8_fmt(value_fmt):
            k_groups = -(-plan.head_dim // _MX_SCALE_GROUP_SIZE)
            v_groups = -(-tokens // _MX_V_SCALE_TOKEN_GROUP)
            return float(tokens * kv_heads * (plan.head_dim + v_dim + k_groups) + v_groups * kv_heads * v_dim)
    return float(tokens) * _gqa_kv_row_bytes(model, plan, kv_heads, v_dim, quant, mode)


def _max_dcp_rank_tokens(
    ranges: Sequence[tuple[int, int]], dcp: int, parallel: ParallelSpec, *,
    rank_candidates: Sequence[int] | None = None, interleave: int | None = None,
) -> int:
    """Rank-exact (when ``rank_candidates`` is given) or heaviest-rank owned KV row count."""
    if dcp <= 1:
        return sum(hi - lo + 1 for lo, hi in ranges if hi >= lo)
    eff_interleave = max(1, int(interleave) if interleave is not None else int(DEFAULT_CP_INTERLEAVE))
    ranks = tuple(int(r) for r in rank_candidates if 0 <= int(r) < dcp) if rank_candidates is not None else tuple(range(dcp))
    return max((sum(owned_positions(lo, hi, dcp, eff_interleave, rank) for lo, hi in ranges if hi >= lo) for rank in ranks), default=0)


def _mark_unmodeled_logical(node: LogicalOpNode, architecture: str) -> LogicalOpNode:
    return replace(node, execution=replace(node.execution, runtime=replace(node.execution.runtime, unmodeled_component=Slot.of(architecture))))


def shared_kv_input_logical(
    *, prefix: str, plan: LayerPlan, stage: int, views: Sequence[RequestView],
    cache_ids: _CacheIds, stage_of: Callable[[int], int], parallel: ParallelSpec,
    quant: QuantSpec, mode: str, model: ModelSpec | None = None,
    rank_candidates: Sequence[int] | None = None, cp_interleave_size: int | None = None,
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Emit pure SSA cross-stage shared-KV transfer ``LogicalOpNode`` when owner lives on another stage."""
    owner = plan.kv_owner_layer_id
    if owner not in cache_ids:
        raise ModelingError(f"shared_kv_producer_missing:{plan.index}:{owner}")
    ready = cache_ids[owner]
    source_stage = stage_of(owner)
    if source_stage == stage:
        return (), ready
    v_dim = plan.v_head_dim or plan.head_dim
    kv_heads = local_kv_heads(plan.num_kv_heads, parallel.tp)
    dcp = max(1, layer_dcp_degree(plan, parallel))
    kv_tokens = sum(view.kv_len for view in views)
    rank_tokens = _max_dcp_rank_tokens(
        tuple((0, view.kv_len - 1) for view in views if view.kv_len > 0),
        dcp, parallel, rank_candidates=rank_candidates, interleave=cp_interleave_size,
    )
    owner_plans = model.layer_plans if model is not None else ()
    owner_plan = owner_plans[owner] if 0 <= owner < len(owner_plans) else plan
    volume = _gqa_kv_transfer_bytes(model, owner_plan, kv_heads, v_dim, quant, mode, rank_tokens)
    payload_dtype = (
        gqa_kv_formats(model, plan=Slot.of(owner_plan), phase=mode)[0].dtype
        if model is not None else quant.kv_dtype
    )
    dt = _dtype_code(payload_dtype)
    shape = (kv_tokens, kv_heads, plan.head_dim + v_dim)
    semantics: Slot[OpAlgebraicSemantics] = (
        Slot.of(TransferOffloadSemantics(logical_transfer=LogicalRegionTransfer(
            TransferPlaneKind.KV_CACHE, MemoryPoolTier.HBM, MemoryPoolTier.HBM, ceil(volume), 0, 0,
        )))
        if volume > 0 else EMPTY_SLOT
    )
    node = LogicalOpNode(
        op_id=prefix + ".shared_kv_transfer", semantic_kind="cache_transfer",
        layer_idx=plan.index, role=_logical_role(mode),
        logical_inputs=(),
        logical_outputs=(TensorSpec("output", shape, dt, ceil(volume) if volume > 0 else 0),),
        data_deps=(ready,), control_deps=(), quant_role="collective",
        semantics=semantics,
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("pp")), comm_axis=Slot.of(AxisName("pp")),
            source_stage=Slot.of(source_stage), destination_stage=Slot.of(stage),
        ),
        execution=OpExecutionContract(attention=OpAttentionContract(v_head_dim=Slot.of(v_dim))),
        stage=stage, requests=tuple(view.request_id for view in views),
    )
    return (node,), node.op_id


def unmodeled_logical(
    *, prefix: str, deps: str, stage: int, plan: LayerPlan, views: Sequence[RequestView],
    mode: str,
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Emit pure SSA unmodeled-attention barrier ``LogicalOpNode``."""
    marker = _mark_unmodeled_logical(
        _barrier_node_logical(
            op_id=prefix + ".unmodeled_attention", deps=(deps,), stage=stage,
            layer=plan.index, requests=tuple(v.request_id for v in views), phase=mode,
        ),
        plan.architecture,
    )
    return (marker,), marker.op_id


def projection_only_logical(
    *, prefix: str, deps: str, stage: int, plan: LayerPlan, views: Sequence[RequestView],
    mode: str, model: ModelSpec, parallel: ParallelSpec, quant: QuantSpec, padded_tokens: int,
    cache_ids: _CacheIds, stage_of: Callable[[int], int],
) -> tuple[tuple[LogicalOpNode, ...], str, Slot[str]]:
    """Emit pure SSA projection-only attention graph as ``tuple[LogicalOpNode, ...]``."""
    requests = tuple(v.request_id for v in views)
    heads = plan.num_heads // parallel.tp
    kv = local_kv_heads(plan.num_kv_heads, parallel.tp)
    v_dim = plan.v_head_dim or plan.head_dim
    dcp = max(1, layer_dcp_degree(plan, parallel))
    shared = 0 <= plan.kv_owner_layer_id < plan.index
    q = plan.q_projection_width(heads, plan.head_dim)
    projected = _gemm_node_logical(
        op_id=prefix + ".known_qkv", deps=(deps,), stage=stage, layer=plan.index,
        requests=requests, m=padded_tokens, n=q + (0 if shared else kv * (plan.head_dim + v_dim)),
        k=model.hidden_size, quant=quant, category="attn.qkv", phase=mode, family="qkv_projection",
    )
    nodes: list[LogicalOpNode] = [projected]
    inputs: list[str] = [projected.op_id]
    cache: str | None = None
    if plan.cache_kind == "dense":
        if shared:
            extra, cache = shared_kv_input_logical(
                prefix=prefix, plan=plan, stage=stage, views=views, cache_ids=cache_ids,
                stage_of=stage_of, parallel=parallel, quant=quant, mode=mode, model=model,
            )
            nodes.extend(extra)
        else:
            store_rows = _max_dcp_rank_tokens(
                tuple((v.context, v.context + v.logical_q_len - 1) for v in views if v.logical_q_len > 0),
                dcp, parallel,
            )
            store = _cache_store_node_logical(
                op_id=prefix + ".known_cache", deps=(projected.op_id,), stage=stage,
                layer=plan.index, requests=requests, phase=mode, rows=store_rows,
                row_bytes=_gqa_kv_row_bytes(model, plan, kv, v_dim, quant, mode),
                dtype=quant.kv_dtype, kind="gqa",
            )
            nodes.append(store)
            cache = store.op_id
        inputs.append(cache)
    marker = _mark_unmodeled_logical(
        _barrier_node_logical(
            op_id=prefix + ".unmodeled_attention_core", deps=tuple(inputs), stage=stage,
            layer=plan.index, requests=requests, phase=mode,
        ),
        plan.architecture,
    )
    nodes.append(marker)
    output = _gemm_node_logical(
        op_id=prefix + ".known_attention_output", deps=(marker.op_id,),
        stage=stage, layer=plan.index, requests=requests, m=padded_tokens,
        n=model.hidden_size, k=heads * v_dim, quant=quant,
        category="attn.o", phase=mode, family="output_projection",
    )
    nodes.append(output)
    last = output.op_id
    if parallel.tp > 1:
        reduction = _collective_node_logical(
            op_id=f"{prefix}.tp_attn", deps=(last,), stage=stage, layer=plan.index,
            requests=requests, phase=mode, kind="allreduce", axis="tp", group_size=parallel.tp,
            in_dims=(padded_tokens, model.hidden_size), dtype=model.activation_dtype,
            steps=Slot.of(2 * (parallel.tp - 1)),
        )
        nodes.append(reduction)
        last = reduction.op_id
    return tuple(nodes), last, (Slot.of(cache) if cache is not None else EMPTY_SLOT)
