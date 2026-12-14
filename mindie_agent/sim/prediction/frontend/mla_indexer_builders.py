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
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId, SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry, TensorLayoutDeclaration
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.index_representation import index_representation_logical
from mindie_agent.sim.prediction.frontend.mla_candidate_merge import (
    bind_mxfp4_indexer_ports_logical,
    emit_sharded_candidate_merge_logical,
)
from mindie_agent.sim.prediction.frontend.mla_compression_builders import (
    resolve_quant_matmul_contracts_logical,
)
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import (
    FP32_WEIGHT_DTYPE,
    INT32_BYTES,
    NATIVE_KEYPOOL_IMPLEMENTATION,
    _is_a5_runtime,
    _selection_reference_logical,
    native_fusion_active,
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
from mindie_agent.sim.prediction.frontend.mla_indexer_declaration import declare_indexer_logical
from mindie_agent.sim.prediction.frontend.mla_indexer_geometry import (
    _index_k_owner_plan,
    _resolve_index_phase,
    index_arithmetic_dtype,
    index_cache_dtype,
    index_cache_is_packed,
    index_operands_quantized,
    sharded_index_visible_rows,
)
from mindie_agent.sim.prediction.frontend.mla_indexer_selection import (
    build_semantic_index_selection_logical,
)
from mindie_agent.sim.prediction.frontend.mla_view_geometry import (
    FOLDED_INDEX_GROUP_ROWS,
    FOLDED_INDEX_RECORD_BYTES,
    owned_completed_rows,
)
from mindie_agent.sim.prediction.frontend.mla_window_dispatch import (
    parse_bridge_phase,
    uses_v41_partial_rotary,
)
from mindie_agent.sim.prediction.frontend.rotary_builders import text_rotary_logical
from mindie_agent.sim.prediction.frontend.software_bindings import select
from mindie_agent.sim.prediction.fusion_regions import (
    node_primary_dtype,
    node_primary_shape,
)
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder, SsaBridgePhase
from mindie_agent.sim.prediction.tensors import affine_index
from mindie_agent.sim.prediction.values.rewrite import set_input_ports_logical
from mindie_agent.sim.prediction.values.typed import produced_values_logical
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.tensors import TensorLayout

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.frontend.mla_head_builders import LogicalMlaBuilder
    from mindie_agent.sim.prediction.frontend.software_bindings import Selection
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec
    from mindie_agent.sim.schema.parallel import ParallelSpec
    from mindie_agent.sim.schema.physical_mechanisms import MemoryHierarchySpec
    from mindie_agent.sim.schema.workload import RequestView

    class _CacheIsPacked(Protocol):
        def __call__(self, model: ModelSpec, /, *, plan: LayerPlan, phase: str) -> bool: ...

    class _DeclareRotaryLogical(Protocol):
        def __call__(
            self, *, prefix: str, stage: int, layer: int, requests: tuple[str, ...],
            phase: SsaBridgePhase, dtype: str, name: str, deps: Iterable[str],
            tokens: int, heads: int, head_dim: int, rotary_width: int, inverse: bool = False,
        ) -> LogicalOpNode: ...


def _pool_weights_slice_realization(
    nodes: Sequence[LogicalOpNode], producer: str, target_dtype: DTypeCode,
) -> tuple[AffinePortRealization, ...]:
    node = next((item for item in reversed(nodes) if item.op_id == producer), None)
    if node is None:
        return ()
    columns = tuple(
        item.columns for item in node.ports.packed_projection_slices if item.port.value == "index_weights"
    )
    if not columns:
        return ()
    start = offset = columns[0].start
    for span in columns:
        if span.start != offset:
            raise ValueError("packed_projection_slice_requires_adjacent_source_roles")
        offset = span.stop
    rows, total_width = node_primary_shape(node)[:2]
    outputs = produced_values_logical(node)
    if not outputs:
        return ()
    source_dtype = parse_dtype_code(str(outputs[0]["dtype"]))
    layout = TensorLayout.contiguous((rows, total_width)).narrow(1, start, offset - start)
    return (AffinePortRealization(
        str(outputs[0]["output"]), Slot.of(affine_index(layout, source_dtype.value)),
        required_dtype=target_dtype, accepts_strided=False,
    ),)



def _logical_role(phase: SsaBridgePhase) -> LogicalRole:
    return "draft" if phase == "draft_prefill" else "denoise" if phase == "denoise_step" else phase


def _dep_output_port_logical(nodes: Sequence[LogicalOpNode], producer: str) -> str:
    node = next((item for item in reversed(nodes) if item.op_id == producer), None)
    outputs = produced_values_logical(node) if node is not None else ()
    if outputs:
        return str(outputs[0]["output"])
    return "output"


def build_index_head_weights_logical(
    nodes: Sequence[LogicalOpNode], *, prefix: str, stage: int, layer: int,
    requests: tuple[str, ...], phase: SsaBridgePhase, builder_quant: QuantSpec,
    plan: LayerPlan, model: ModelSpec, quant: QuantSpec, deps: str,
    pool_weights: str | None, tokens: int, active_tokens: int, native: bool,
    pool_slice_realizations: tuple[AffinePortRealization, ...] = (),
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Emit pure SSA indexer head-weight projection and cast/scale ``LogicalOpNode`` sequence."""
    weights_dtype = compute_dtype_for(builder_quant, "indexer.weights")[1]
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests,
    )
    patches: dict[str, tuple[tuple[str, ...], OpPortContract, OpQuantContract, OpExecutionContract]] = {}
    if pool_weights is None:
        dep_port = _dep_output_port_logical(nodes, deps)
        act_dt, w_dt, out_dt, comp_dt, mm_quant, mm_exec = resolve_quant_matmul_contracts_logical(
            builder_quant, "indexer.weights", tokens, plan.index_heads, model.hidden_size,
        )
        x_val = ssa.input("x", (tokens, model.hidden_size), act_dt, producer=NodeId(deps), port=PortName(dep_port))
        mm_val = ssa.matmul(
            x_val, weight_shape=(plan.index_heads, model.hidden_size), transpose_b=True,
            output_dtype=Slot.of(out_dt), weight_dtype=Slot.of(w_dt), compute_dtype=Slot.of(comp_dt),
            name="index_weights",
        )
        weights = mm_val.producer
        if weights_dtype in {"fp32", "fp16", "bf16"} and weights_dtype != model.activation_dtype:
            formal_port = "norm" if deps.endswith((".norm1", "_norm")) else dep_port
            mm_ports = OpPortContract(
                input_bindings=Slot.of((PortBindingRecord(NodeId(deps), PortName(dep_port)),)),
                affine_realizations=(AffinePortRealization(
                    formal_port,
                    required_dtype=DTypeCode(weights_dtype),
                    accepts_strided=False,
                    operand_port="" if dep_port == formal_port else dep_port,
                ),),
            )
        else:
            mm_ports = OpPortContract()
        patches[weights] = ((deps,), mm_ports, mm_quant, mm_exec)
        w_out_dtype = str(mm_quant.output_format.text_or("") or comp_dt.value or weights_dtype).strip().lower()
    else:
        weights = pool_weights
        w_node = next((item for item in reversed(nodes) if item.op_id == weights), None)
        w_out_dtype = (
            str(w_node.quant.output_format.text_or("") or node_primary_dtype(w_node).value or weights_dtype).strip().lower()
            if w_node is not None else weights_dtype
        )

    def _emit_vec(
        name: str, src: str, *, shape: tuple[int, int], in_dt: str, out_dt_str: str,
        family: str, ports: OpPortContract | None = None,
        execution: OpExecutionContract | None = None,
    ) -> str:
        in_code = parse_dtype_code(in_dt or out_dt_str)
        out_code = parse_dtype_code(out_dt_str)
        x_val = ssa.input(f"{name}_x", shape, in_code, producer=NodeId(src))
        (v_val,) = ssa.native_vector(
            ((PortName("x"), x_val),), family=OpFamilyId(family), output_dtype=Slot.of(out_code),
            extra_deps=(NodeId(src),), name=name,
        )
        patches[v_val.producer] = (
            (src,), ports if ports is not None else OpPortContract(),
            OpQuantContract(
                input_format=Slot.of(op_enums.parse_numeric_format(in_dt)),
                output_format=Slot.of(op_enums.parse_numeric_format(out_dt_str)),
            ) if in_dt else OpQuantContract(),
            execution if execution is not None else OpExecutionContract(),
        )
        return v_val.producer

    owner_plan: LayerPlan | None = _index_k_owner_plan(model, plan)
    eff_index_dtype: str = index_arithmetic_dtype(model, quant, plan=owner_plan, phase=phase)
    operands_quantized: bool = index_operands_quantized(quant, model, plan=owner_plan, phase=phase)
    mode1 = native and plan.index_kpool == 1 and operands_quantized and eff_index_dtype in {"fp8", "fp8_e4m3"}
    packed_fp32: bool = index_cache_is_packed(model, plan=owner_plan, phase=phase)
    int8_qli_fp16 = plan.index_kpool <= 1 and operands_quantized and eff_index_dtype == "int8" and not packed_fp32
    target_weight_dtype = quant.index_dtype if quant.index_dtype in {"bf16", "fp16"} else model.activation_dtype
    kpool_cast_scale = plan.index_kpool > 1 and w_out_dtype != target_weight_dtype
    if not (native and not mode1 and not packed_fp32 and not int8_qli_fp16 and not kpool_cast_scale):
        if mode1 or packed_fp32:
            weight_rows = min(tokens, active_tokens)
            if w_out_dtype != FP32_WEIGHT_DTYPE:
                weights = _emit_vec(
                    "index_weights_fp32", weights, shape=(weight_rows, plan.index_heads),
                    in_dt=w_out_dtype, out_dt_str=FP32_WEIGHT_DTYPE, family="cast",
                )
            if packed_fp32:
                weights = _emit_vec(
                    "index_weights_scale", weights, shape=(weight_rows, plan.index_heads),
                    in_dt=FP32_WEIGHT_DTYPE, out_dt_str=FP32_WEIGHT_DTYPE, family="elementwise",
                    execution=OpExecutionContract(lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("Mul")))),
                )
        elif operands_quantized and eff_index_dtype == "int8":
            if w_out_dtype != "fp16":
                weights = _emit_vec(
                    "index_weights_fp16", weights, shape=(min(tokens, active_tokens), plan.index_heads),
                    in_dt=w_out_dtype, out_dt_str="fp16", family="cast",
                )
        elif plan.index_kpool > 1:
            scale_realizations = pool_slice_realizations
            if w_out_dtype != target_weight_dtype and not scale_realizations:
                scale_realizations = (AffinePortRealization(
                    _dep_output_port_logical(nodes, weights),
                    required_dtype=DTypeCode(target_weight_dtype), accepts_strided=False,
                ),)
            weights = _emit_vec(
                "index_weights_scale", weights, shape=(tokens, plan.index_heads),
                in_dt="", out_dt_str=target_weight_dtype, family="elementwise",
                ports=OpPortContract(affine_realizations=scale_realizations) if scale_realizations else OpPortContract(),
                execution=OpExecutionContract(lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("Mul")))),
            )
    emitted: list[LogicalOpNode] = []
    for node in ssa.emit_logical_nodes():
        p_deps, p_ports, p_quant, p_exec = patches[node.op_id]
        emitted.append(replace(node, data_deps=p_deps, ports=p_ports, quant=p_quant, execution=p_exec))
    return tuple(emitted), weights


def fold_index_cache_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: SsaBridgePhase,
    index_store: str, rows: int,
) -> LogicalOpNode:
    """Publish 64-byte keys and 4-byte scales in eight-row PA_BBND records as a pure SSA node."""
    groups = math.ceil(rows / FOLDED_INDEX_GROUP_ROWS)
    shape = (groups, 1, FOLDED_INDEX_RECORD_BYTES)
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests,
    )
    x_val = ssa.input("x", shape, DTypeCode.UINT8, producer=NodeId(index_store))
    ssa.native_vector(
        ((PortName("x"), x_val),), family=OpFamilyId("kv_cache_write" if rows else "view"),
        output_dtype=Slot.of(DTypeCode.UINT8), extra_deps=(NodeId(index_store),), name="index_cache_fold",
    )
    (node,) = ssa.emit_logical_nodes()
    layout = TensorLayoutDeclaration(shape=Slot.of(shape), format="PA_BBND")
    return replace(
        node, data_deps=(index_store,), ports=OpPortContract(output_layout=Slot.of(layout)),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("fold_indexer_cache_rows"))),
            attention=OpAttentionContract(valid_store_rows=Slot.of(rows)),
        ),
    )


def build_pcp_index_gather_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: SsaBridgePhase,
    index_store: str, per_peer_idx_rows: int, pcp_deg: int, wire_dtype: str, wire_width: int,
    wire_bytes: float = 0.0,
) -> LogicalOpNode:
    """Emit PCP index allgather as a pure SSA ``LogicalOpNode``."""
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests,
    )
    x_val = ssa.input("x", (per_peer_idx_rows, wire_width), parse_dtype_code(wire_dtype), producer=NodeId(index_store))
    ssa.collective(
        x_val, kind="allgather", axis="pcp", group_size=pcp_deg,
        output_layout=Slot.of(TensorLayout.contiguous((per_peer_idx_rows * pcp_deg, wire_width))),
        name="pcp_index_gather",
    )
    (node,) = ssa.emit_logical_nodes()
    return replace(
        node, data_deps=(index_store,), ports=OpPortContract(),
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("pcp")), pcp_peer_rows=Slot.of(per_peer_idx_rows),
            wire_bytes=Slot.of(float(max(0.0, wire_bytes))) if wire_bytes > 0.0 else EMPTY_SLOT,
        ),
    )


def build_index_q_proj_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: SsaBridgePhase,
    q_norm: str, rows: int, index_heads: int, index_dim: int, q_lora_rank: int,
    quant: QuantSpec, category: str, q_norm_port: str = "output",
) -> LogicalOpNode:
    """Emit pure SSA ``index_q`` matmul ``LogicalOpNode``."""
    n_dim = index_heads * index_dim
    act_dt, w_dt, out_dt, comp_dt, mm_quant, mm_exec = resolve_quant_matmul_contracts_logical(
        quant, category, rows, n_dim, q_lora_rank,
    )
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests,
    )
    x_val = ssa.input("x", (rows, q_lora_rank), act_dt, producer=NodeId(q_norm), port=PortName(q_norm_port))
    ssa.matmul(
        x_val, weight_shape=(n_dim, q_lora_rank), transpose_b=True,
        output_dtype=Slot.of(out_dt), weight_dtype=Slot.of(w_dt), compute_dtype=Slot.of(comp_dt), name="index_q",
    )
    (node,) = ssa.emit_logical_nodes()
    return replace(node, data_deps=(q_norm,), ports=OpPortContract(), quant=mm_quant, execution=mm_exec)


def build_index_q_rotary_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: SsaBridgePhase,
    q_index: str, valid: int, index_heads: int, index_dim: int, index_rope: int, act_dtype: str,
) -> LogicalOpNode:
    """Emit pure SSA ``index_query_rotary`` ``LogicalOpNode``."""
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests,
    )
    act_code = parse_dtype_code(act_dtype)
    x_val = ssa.input("x", (valid, index_heads, index_dim), act_code, producer=NodeId(q_index))
    ssa.native_vector(
        ((PortName("x"), x_val),), family=OpFamilyId("rotary"), output_dtype=Slot.of(act_code),
        extra_deps=(NodeId(q_index),), name="index_query_rotary",
    )
    (node,) = ssa.emit_logical_nodes()
    return replace(
        node, data_deps=(q_index,), ports=OpPortContract(),
        execution=OpExecutionContract(attention=OpAttentionContract(rotary_dim=Slot.of(index_rope))),
    )


def build_candidate_blocks_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: SsaBridgePhase,
    selection: str, valid: int, candidate_topk_blocks: int,
) -> LogicalOpNode:
    """Emit pure SSA ``candidate_blocks`` ``LogicalOpNode`` with typed output + length ports."""
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests,
    )
    x_val = ssa.input("x", (valid, candidate_topk_blocks), DTypeCode.INT32, producer=NodeId(selection))
    ssa.native_vector(
        ((PortName("x"), x_val),), family=OpFamilyId("elementwise"), output_dtype=Slot.of(DTypeCode.INT32),
        extra_deps=(NodeId(selection),), name="candidate_blocks",
    )
    (node,) = ssa.emit_logical_nodes()
    return replace(
        node, data_deps=(selection,),
        logical_outputs=(
            node.logical_outputs[0],
            TensorSpec("candidate_lengths", (valid,), DTypeCode.INT32, valid * INT32_BYTES),
        ),
        ports=OpPortContract(tensor_outputs=(
            TensorGeometry(PortName("output"), Slot.of(DTypeCode.INT32), Slot.of((valid, candidate_topk_blocks))),
            TensorGeometry(
                PortName("candidate_lengths"), Slot.of(DTypeCode.INT32), Slot.of((valid,)),
                storage_bytes=Slot.of(valid * INT32_BYTES),
            ),
        )),
    )


def lower_index_path(
    builder: LogicalMlaBuilder, *, plan: LayerPlan, model: ModelSpec, quant: QuantSpec,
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

    def owner(
        mapping: Mapping[int, str], layer: int, name: str, volume: float, *,
        dtype: str | None = None, shape: tuple[int, ...] | None = None,
    ) -> str:
        if layer not in mapping:
            raise ModelingError(f"producer_missing:{b.prefix}:{name}:{layer}")
        ready = mapping[layer]
        producer_stage = stage_of(layer)
        if producer_stage != stage:
            ready = b.communicate(name + "_transfer", (ready,), volume,
                                  "cache_transfer", "pp", dtype=dtype, shape=shape,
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
        phase_b = parse_bridge_phase(b.placement["phase"])
        index_store = b.add(build_pcp_index_gather_logical(
            prefix=b.prefix, stage=b.placement["stage"], layer=b.placement["layer"],
            requests=b.placement["requests"], phase=phase_b, index_store=index_store,
            per_peer_idx_rows=per_peer_idx_rows, pcp_deg=pcp_deg,
            wire_dtype=wire_dtype, wire_width=wire_width,
            wire_bytes=float(per_peer_idx_rows * row_bytes * (pcp_deg - 1)),
        ))
    cache_is_packed: _CacheIsPacked = index_cache_is_packed
    folded_store: str | None = None
    if (index_store is not None and plan.owns_candidate_blocks and prod_valid
            and _is_a5_runtime(runtime, machine)
            and cache_is_packed(model, plan=plan, phase=b.placement["phase"])):
        folded_store = b.add(fold_index_cache_logical(
            prefix=b.prefix, stage=b.placement["stage"], layer=b.placement["layer"],
            requests=b.placement["requests"], phase=parse_bridge_phase(b.placement["phase"]),
            index_store=index_store, rows=sum(owned_completed_rows(view, ratio) for view in prod_views),
        ))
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
        phase_q = parse_bridge_phase(b.placement["phase"])
        wq_cat = _indexer_matrix_category(b.quant, "indexer.wq")
        q_index: str = b.add(build_index_q_proj_logical(
            prefix=b.prefix, stage=b.placement["stage"], layer=b.placement["layer"],
            requests=b.placement["requests"], phase=phase_q, q_norm=q_norm,
            q_norm_port=_dep_output_port_logical(b.nodes, q_norm),
            rows=score_q, index_heads=plan.index_heads, index_dim=plan.index_dim,
            q_lora_rank=plan.q_lora_rank, quant=b.quant, category=wq_cat,
        ))
        if plan.index_kpool == 1 and index_rope:
            partial_rotary = (
                select(runtime.kernels["lowerings"], "v41_rotary")
                if runtime is not None and "lowerings" in runtime.kernels and uses_v41_partial_rotary(runtime, plan, model)
                else None
            )
            if partial_rotary is not None:
                declare_rotary: _DeclareRotaryLogical = partial_rotary.module.declare_logical
                q_index = b.add(declare_rotary(
                    prefix=b.prefix, stage=b.placement["stage"], layer=b.placement["layer"],
                    requests=b.placement["requests"], phase=phase_q, dtype=model.activation_dtype,
                    name="index_query_rotary", deps=(q_index,), tokens=valid,
                    heads=plan.index_heads, head_dim=plan.index_dim, rotary_width=index_rope,
                ))
            else:
                q_rot_node = build_index_q_rotary_logical(
                    prefix=b.prefix, stage=b.placement["stage"], layer=b.placement["layer"],
                    requests=b.placement["requests"], phase=phase_q, q_index=q_index,
                    valid=valid, index_heads=plan.index_heads, index_dim=plan.index_dim,
                    index_rope=index_rope, act_dtype=model.activation_dtype,
                )
                if native_fusion_active(runtime, machine):
                    q_rot_node = text_rotary_logical(q_rot_node, index_rope, fused=False)
                q_index = b.add(q_rot_node)
        q_prod = next((node for node in reversed(b.nodes) if node.op_id == q_index), None)
        q_rep_nodes, q_index = index_representation_logical(
            prefix=b.prefix, stage=b.placement["stage"], layer=b.placement["layer"],
            requests=b.placement["requests"], phase=b.placement["phase"],
            name="index_query", value=q_index,
            rows=(score_q if plan.index_kpool > 1 else valid) * plan.index_heads,
            width=plan.index_dim, quant=quant, model=model, plan=plan,
            rotate_basis=_indexer_rotates_basis(plan, model),
            producer_node=q_prod, matmul_quant=b.quant,
        )
        b.extend(q_rep_nodes)
        target_weight_dtype = quant.index_dtype if quant.index_dtype in {"bf16", "fp16"} else model.activation_dtype
        pool_realizations = (
            _pool_weights_slice_realization(b.nodes, pool_weights, DTypeCode(target_weight_dtype))
            if pool_weights is not None and plan.index_kpool > 1 else ()
        )
        weight_nodes, weights = build_index_head_weights_logical(
            b.nodes, prefix=b.prefix, stage=b.placement["stage"], layer=b.placement["layer"],
            requests=b.placement["requests"], phase=phase_q, builder_quant=b.quant,
            plan=plan, model=model, quant=quant, deps=deps, pool_weights=pool_weights,
            tokens=score_q, active_tokens=valid, native=native_indexer,
            pool_slice_realizations=pool_realizations,
        )
        b.extend(weight_nodes)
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
            sel_nodes, scores_id, selection, selection_quant = build_semantic_index_selection_logical(
                b.nodes, prefix=b.prefix, stage=b.placement["stage"], layer=b.placement["layer"],
                requests=b.placement["requests"], phase=phase_q, deps=tuple(selection_deps),
                views=views, plan=plan, model=model, quant=quant, parallel=parallel, shard=shard,
                runtime=runtime, score_rows=score_rows, machine=machine,
                cp_interleave_size=score_interleave, rank_candidates=store_rank_candidates,
                sharded_dcp=eff_dcp, folded_candidates=True,
            )
            b.extend(sel_nodes)
            declare_indexer_logical(
                b.nodes, prefix=b.prefix, plan=plan, parallel=parallel, model=model,
                quant=selection_quant, views=views, padded_tokens=q, scores=scores_id, topk=selection,
            )
            position = next(i for i, item in enumerate(b.nodes) if item.op_id == selection)
            folded, candidates = selection_deps[2:]
            b.nodes[position] = set_input_ports_logical(b.nodes[position], (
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
                b.nodes[:] = bind_mxfp4_indexer_ports_logical(
                    b.nodes, selection, q_index, index_store, valid, plan.index_topk,
                )
        if shard > 1 and not dsa_prefill:
            return_local = int((parallel.pcp if parallel is not None else 1) or 1) <= 1 or not any(
                v.phase == "prefill" for v in views
            )
            merge_nodes, updated_topk, selection = emit_sharded_candidate_merge_logical(
                b.nodes, selection, prefix=b.prefix, stage=b.placement["stage"],
                layer=b.placement["layer"], requests=b.placement["requests"], phase=phase_q,
                valid=valid, index_topk=plan.index_topk, eff_dcp=eff_dcp,
                runtime=runtime, machine=machine, score_rows=score_rows, return_local=return_local,
            )
            if updated_topk is not None:
                b.nodes[:] = [updated_topk if item.op_id == updated_topk.op_id else item for item in b.nodes]
            b.extend(merge_nodes)
        if plan.owns_candidate_blocks:
            candidate = b.add(build_candidate_blocks_logical(
                prefix=b.prefix, stage=b.placement["stage"], layer=b.placement["layer"],
                requests=b.placement["requests"], phase=phase_q, selection=selection,
                valid=valid, candidate_topk_blocks=plan.candidate_topk_blocks,
            ))
        topk = selection
    elif plan.topk_owner_layer_id >= 0:
        topk = owner(topk_ids, plan.topk_owner_layer_id, "topk",
                     valid * plan.index_topk * INT32_BYTES,
                     dtype="int32", shape=(max(1, valid * plan.index_topk),))
    return (folded_store or index_store, _selection_reference_logical(b.nodes, topk) if topk is not None else None,
            candidate, pool_weights)
