# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit distributed candidate exchange and top-k merge calls."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import CandidateMergeParams, CandidateMergeRoute
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    ControlEdgeRecord,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
)
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
)
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend.context_parallel_geometry import (
    SHARDED_FUSED_SORT_TOPK,
    sharded_candidate_allgather_tiles,
    sharded_fused_sort_eligible,
    sharded_indexer_tile_rows,
)
from mindie_agent.sim.prediction.frontend.mla_epilog_builders import (
    BF16_BYTES,
    CANDIDATE_BYTES,
    FP32_BYTES,
    INT32_BYTES,
    INT64_BYTES,
    MIN_LOG_TOPK,
    MXFP4_INDEXER_NATIVE_KIND,
    SHARDED_FUSED_SORT_BITONIC_HALF,
    SHARDED_GATHER_VECTOR_OPS,
    SHARDED_PACK_VECTOR_OPS,
    SHARDED_PREPARE_VECTOR_OPS,
    SHARDED_RADIX_DIGIT_BITS,
    SHARDED_RADIX_GATHER_STREAMS,
    SHARDED_RADIX_ID_BITS,
    SHARDED_SCORE_BITS_BF16,
    SHARDED_SCORE_BITS_FP32,
    _is_a5_runtime,
)
from mindie_agent.sim.prediction.frontend.mla_head_builders import build_resource_work
from mindie_agent.sim.prediction.fusion_regions import (
    node_primary_dtype,
    strip_legacy_port_shapes,
)
from mindie_agent.sim.prediction.ssa_builder import (
    LogicalGraphBuilder,
    SsaBridgePhase,
)
from mindie_agent.sim.prediction.values.rewrite import set_input_ports_logical
from mindie_agent.sim.prediction.values.typed import produced_values_logical
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.hardware import Device

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.hardware import Hardware

_INDEXER_FAMILIES = frozenset({"indexer", "sparse_indexer"})
_FLOAT_DTYPES = frozenset({DTypeCode.BF16, DTypeCode.FP16, DTypeCode.FP32})
_PACKED_WORDS = 2


def _logical_role(phase: SsaBridgePhase) -> LogicalRole:
    return "draft" if phase == "draft_prefill" else "denoise" if phase == "denoise_step" else phase


def _candidate_execution(
    kernel: str, *, kernels: tuple[str, ...] = (), fused_sort: bool = False,
) -> OpExecutionContract:
    return OpExecutionContract(
        lowering=OpLoweringContract(
            kernel=Slot.of(SymbolName(kernel)), native_kinds=tuple(SymbolName(name) for name in kernels or (kernel,)),
        ),
        attention=OpAttentionContract(sharded_fused_sort=Slot.of(fused_sort)),
    )


def _candidate_ports(
    *, control_deps: tuple[str, ...] = (), tensor_outputs: tuple[TensorGeometry, ...] = (),
) -> OpPortContract:
    return OpPortContract(
        control_edges=Slot.of(tuple(ControlEdgeRecord(NodeId(dep)) for dep in control_deps)),
        tensor_outputs=tensor_outputs,
    )


def _packed_candidate_output(tile_rows: int, index_topk: int) -> tuple[TensorGeometry, ...]:
    return (TensorGeometry(
        PortName("output"), dtype=Slot.of(DTypeCode.INT32), shape=Slot.of((tile_rows, index_topk, _PACKED_WORDS)),
    ),)


def _machine_vector_cores(machine: Hardware | None) -> int | None:
    if machine is None:
        return None
    dies = machine.dies or ()
    if dies:
        die0 = dies[0]
        aiv = die0.units("vector")
        if aiv > 0:
            return aiv
        units = dict(die0.resource_units or ())
        u_aiv = int(units.get("vector", 0) or 0)
        if u_aiv > 0:
            return u_aiv
    return machine.units("vector") if isinstance(machine, Device) else None


def _candidate_merge_geometry(
    *,
    tile_rows: int,
    index_topk: int,
    eff_dcp: int,
    presorted: bool,
    return_local: bool,
    empty_local_shard: bool,
    is_a5: bool,
) -> CandidateMergeParams:
    route: CandidateMergeRoute
    if not presorted:
        route = "full_sort"
    elif return_local:
        route = "empty_local" if empty_local_shard else "owner_prefix"
    else:
        route = "presorted_merge"
    return CandidateMergeParams(tile_rows, index_topk, eff_dcp, route, not is_a5)


def _is_quant_lightning_indexer_node(node: LogicalOpNode) -> bool:
    if node.semantic_kind not in _INDEXER_FAMILIES:
        return False
    if node.execution.lowering.native_kind == Slot.of(SymbolName(cann_symbols.QuantLightningIndexerV2)):
        return True
    if node.execution.kernels.present and node.execution.kernels.value.sparse_indexer.present:
        return node.execution.kernels.value.sparse_indexer.value.query_dtype not in _FLOAT_DTYPES
    return node_primary_dtype(node) not in _FLOAT_DTYPES


def sharded_indexer_key_scale_logical(nodes: Sequence[LogicalOpNode], deps: tuple[str, ...]) -> str | None:
    """Resolve the cached INT8 index-scale store producer purely from SSA node contracts."""
    if len(deps) < 3:
        return None
    query_id, _, key_id = deps[:3]
    by_id = {item.op_id: item for item in nodes}
    query, key = by_id.get(query_id), by_id.get(key_id)
    if (
        query is None or key is None
        or node_primary_dtype(query) != DTypeCode.INT8
        or node_primary_dtype(key) != DTypeCode.INT8
    ):
        return None
    key_scale = next(
        (dep for dep in key.data_deps
         if dep in by_id and by_id[dep].execution.attention.cache_kind == Slot.of("index_scale_store")),
        None,
    )
    if (key_scale is None or key_scale in deps
            or not any(value["output"] == "index_scales" for value in produced_values_logical(query))):
        return None
    return key_scale


def bind_sharded_indexer_ports_logical(nodes: Sequence[LogicalOpNode], node: LogicalOpNode) -> LogicalOpNode:
    """Expose query and cached descales carried by the INT8 quantized indexer SSA node."""
    if not _is_quant_lightning_indexer_node(node):
        return node
    key_scale = sharded_indexer_key_scale_logical(nodes, node.data_deps)
    if key_scale is None:
        return node
    query_id = node.data_deps[0]
    return set_input_ports_logical(
        replace(node, data_deps=(*node.data_deps, key_scale)),
        (
            {"op": query_id, "output": "payload", "source_op": query_id},
            {"op": query_id, "output": "index_scales", "source_op": query_id},
        ),
    )


def bind_mxfp4_indexer_ports_logical(
    nodes: Sequence[LogicalOpNode], indexer_id: str, query_id: str, cache_id: str, rows: int, topk: int,
) -> tuple[LogicalOpNode, ...]:
    """Bind MXFP4 quantized indexer query/cache payload+scale input ports purely on SSA nodes."""
    by_id = {node.op_id: node for node in nodes}
    indexer = by_id[indexer_id]
    cache = by_id.get(cache_id)
    if (indexer.semantic_kind not in _INDEXER_FAMILIES or cache is None
            or cache.execution.lowering.native_kind != Slot.of(SymbolName(MXFP4_INDEXER_NATIVE_KIND))):
        return tuple(nodes)
    out_port = indexer.ports.primary_output.value_or(PortName("output"))
    tensor_outputs = (
        indexer.ports.tensor_outputs
        if indexer.ports.tensor_outputs
        else (TensorGeometry(out_port, dtype=Slot.of(DTypeCode.INT32), shape=Slot.of((rows, topk))),)
    )
    updated = set_input_ports_logical(
        replace(
            indexer,
            ports=replace(strip_legacy_port_shapes(indexer.ports), tensor_outputs=tensor_outputs),
            quant=replace(indexer.quant, output_format=Slot.of(DTypeCode.INT32)),
        ),
        (
            {"op": query_id, "output": "payload", "source_op": query_id},
            {"op": query_id, "output": "index_scales", "source_op": query_id},
            {"op": cache_id, "output": "output", "source_op": cache_id},
            {"op": cache_id, "output": "index_scales", "source_op": cache_id},
        ),
    )
    return tuple(updated if node.op_id == indexer_id else node for node in nodes)


def _emit_candidate_sort_logical(
    ssa: LogicalGraphBuilder, source_id: str, source_output: str, key: str, suffix: str,
    shape: tuple[int, int], is_a5: bool,
    patches: dict[str, tuple[tuple[str, ...], OpPortContract, OpQuantContract | None, OpExecutionContract, tuple[TensorSpec, ...] | None, tuple[dict[str, str], ...]]],
) -> tuple[str, str]:
    sort_in = ssa.input("x", shape, DTypeCode.FP32)
    (sort_val,) = ssa.native_vector(
        ((PortName("x"), sort_in),), family=OpFamilyId("topk"), output_dtype=Slot.of(DTypeCode.FP32),
        extra_deps=(NodeId(source_id),), name=f"candidate_sort_{key}{suffix}",
    )
    sort_id = sort_val.producer
    elems = math.prod(shape)
    patches[sort_id] = (
        (source_id,),
        OpPortContract(
            primary_output=Slot.of(PortName("values")),
            tensor_outputs=(
                TensorGeometry(PortName("values"), dtype=Slot.of(DTypeCode.FP32), shape=Slot.of(shape)),
                TensorGeometry(PortName("indices"), dtype=Slot.of(DTypeCode.INT64), shape=Slot.of(shape)),
            ),
        ),
        None,
        _candidate_execution("Sort"),
        (
            TensorSpec("values", shape, DTypeCode.FP32, elems * FP32_BYTES),
            TensorSpec("indices", shape, DTypeCode.INT64, elems * INT64_BYTES),
        ),
        ({"op": source_id, "output": source_output, "source_op": source_id},),
    )
    if is_a5:
        return sort_id, sort_id
    cast_in = ssa.input("x", shape, DTypeCode.INT64)
    (cast_val,) = ssa.native_vector(
        ((PortName("x"), cast_in),), family=OpFamilyId("cast"), output_dtype=Slot.of(DTypeCode.INT32),
        extra_deps=(NodeId(sort_id),), name=f"candidate_sort_cast{'_scores' if key == 'scores' else ''}{suffix}",
    )
    cast_id = cast_val.producer
    patches[cast_id] = (
        (sort_id,),
        OpPortContract(primary_output=Slot.of(PortName("indices"))),
        OpQuantContract(input_dtype=Slot.of(DTypeCode.INT64), output_dtype=Slot.of(DTypeCode.INT32)),
        _candidate_execution("Cast"),
        None,
        ({"op": sort_id, "output": "indices", "source_op": sort_id},),
    )
    return sort_id, cast_id


def emit_sharded_candidate_merge_logical(
    nodes: Sequence[LogicalOpNode], topk: str, *, prefix: str, stage: int, layer: int,
    requests: tuple[str, ...], phase: SsaBridgePhase, valid: int, index_topk: int, eff_dcp: int,
    runtime: Software | None, machine: Hardware | None,
    score_rows: float | None = None, return_local: bool = True,
) -> tuple[tuple[LogicalOpNode, ...], LogicalOpNode | None, str]:
    """Emit pure SSA per-tile sharded-indexer pack -> AllGather -> merge ``LogicalOpNode`` sequence."""
    n_valid = int(valid)
    if n_valid <= 0:
        return (), None, topk
    is_a5 = _is_a5_runtime(runtime, machine)
    r_tile = sharded_indexer_tile_rows(eff_dcp, index_topk)
    cand_tiles = sharded_candidate_allgather_tiles(n_valid, eff_dcp, index_topk)
    if cand_tiles <= 0:
        return (), None, topk
    topk_node = next((node for node in nodes if node.op_id == topk), None)
    if topk_node is None:
        raise ModelingError(f"sharded_candidate_producer_required:{topk}")
    outputs = {tensor.port.value: tensor for tensor in topk_node.ports.tensor_outputs}
    scores = outputs.get("candidate_scores") or outputs.get("sparse_values")
    if scores is None or not scores.dtype.present:
        raise ModelingError(f"sharded_candidate_scores_required:{topk}")
    score_dtype = scores.dtype.value
    if score_dtype not in {DTypeCode.BF16, DTypeCode.FP32}:
        raise ModelingError(f"sharded_candidate_scores_dtype_unsupported:{topk}:{score_dtype}")
    score_port = scores.port.value
    score_bytes = BF16_BYTES if score_dtype == DTypeCode.BF16 else FP32_BYTES
    shape = (n_valid, index_topk)
    output_ports = tuple(
        replace(tensor, shape=Slot.of(shape), storage_bytes=Slot.of(n_valid * index_topk * score_bytes))
        if tensor.port == scores.port
        else (tensor if tensor.shape.present else replace(tensor, shape=Slot.of(shape)))
        for tensor in topk_node.ports.tensor_outputs
    )
    score_spec = TensorSpec(score_port, shape, score_dtype, n_valid * index_topk * score_bytes)
    existing_out_names = {spec.name for spec in topk_node.logical_outputs}
    updated_outputs = (
        topk_node.logical_outputs
        if score_port in existing_out_names
        else (*topk_node.logical_outputs, score_spec)
    )
    updated_topk = bind_sharded_indexer_ports_logical(
        nodes,
        replace(
            topk_node,
            logical_outputs=updated_outputs,
            ports=replace(strip_legacy_port_shapes(topk_node.ports), tensor_outputs=output_ports),
            quant=replace(topk_node.quant, output_dtype=Slot.of(DTypeCode.INT32)),
        ),
    )
    vector_cores = _machine_vector_cores(machine)
    presorted = int(index_topk) == SHARDED_FUSED_SORT_TOPK
    empty_local_shard = score_rows is not None and float(score_rows) <= 0.0
    gather_kernel = "GatherElements" if is_a5 else "GatherElementsV2"
    pack_seq = (
        ("_prepare_local_sort_inputs", "Sort", "GatherElements",
         "Sort", "GatherElements", "_pack_candidates")
        if is_a5 else
        ("_prepare_local_sort_inputs", "Sort", "Cast", "GatherElementsV2",
         "Sort", "Cast", "GatherElementsV2", "_pack_candidates")
    )
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests,
    )
    patches: dict[
        str,
        tuple[
            tuple[str, ...],
            OpPortContract,
            OpQuantContract | None,
            OpExecutionContract,
            tuple[TensorSpec, ...] | None,
            tuple[dict[str, str], ...],
        ],
    ] = {}
    sharding_patches: dict[str, tuple[str, OpShardingContract]] = {}
    remaining = n_valid
    last_merge = topk
    for tile_idx in range(cand_tiles):
        tile_rows = min(r_tile, remaining)
        remaining -= tile_rows
        tile_shape = (tile_rows, index_topk)
        tile_fused_sort = presorted and return_local and sharded_fused_sort_eligible(
            world_size=eff_dcp, topk=index_topk, rows=tile_rows, vector_cores=vector_cores,
        )
        suffix = "" if tile_idx == 0 else f"_t{tile_idx}"
        tile_deps: tuple[str, ...] = (topk,) if tile_idx == 0 else (topk, last_merge)
        if not presorted or tile_fused_sort:
            merge_kernels: tuple[str, ...] = (
                (
                    ("_unpack_candidates", "Sort", "GatherElements", "Sort", "GatherElements", "_select_local_candidates")
                    if is_a5 else
                    ("_unpack_candidates", "Sort", "Cast", "GatherElementsV2", "Sort", "Cast", "GatherElementsV2", "_select_local_candidates")
                )
                if not presorted
                else (("_merge_owner_prefix",) if return_local else ("_merge_candidates",))
            )
            pack_kernel = "_pack_sorted_candidates" if tile_fused_sort else "_pack_candidates"
            (pack_val,) = ssa.native_vector(
                ((PortName("x"), ssa.input("x", tile_shape, DTypeCode.INT32)),),
                family=OpFamilyId("elementwise"), output_dtype=Slot.of(DTypeCode.INT32),
                extra_deps=tuple(NodeId(dep) for dep in tile_deps), name=f"candidate_pack{suffix}",
            )
            patches[pack_val.producer] = (
                tile_deps,
                _candidate_ports(control_deps=tile_deps[1:], tensor_outputs=_packed_candidate_output(tile_rows, index_topk)),
                None,
                _candidate_execution(pack_kernel, fused_sort=tile_fused_sort),
                None,
                (
                    {"op": topk, "output": "output", "source_op": topk},
                    {"op": topk, "output": score_port, "source_op": topk},
                ),
            )
            gather_dep_val = pack_val
        else:
            merge_kernels = ("_merge_owner_prefix",) if return_local else ("_merge_candidates",)
            (prep_val,) = ssa.native_vector(
                ((PortName("x"), ssa.input("x", tile_shape, DTypeCode.FP32)),),
                family=OpFamilyId("elementwise"), output_dtype=Slot.of(DTypeCode.FP32),
                extra_deps=tuple(NodeId(dep) for dep in tile_deps), name=f"candidate_sort_prepare{suffix}",
            )
            prep_id = prep_val.producer
            elems = tile_rows * index_topk
            patches[prep_id] = (
                tile_deps,
                replace(_candidate_ports(control_deps=tile_deps[1:]), output_count=Slot.of(2)),
                None,
                _candidate_execution("_prepare_local_sort_inputs"),
                (
                    TensorSpec("keys", tile_shape, DTypeCode.FP32, elems * FP32_BYTES),
                    TensorSpec("values", tile_shape, DTypeCode.FP32, elems * FP32_BYTES),
                ),
                (
                    {"op": tile_deps[0], "output": "output", "source_op": tile_deps[0]},
                    {"op": tile_deps[0], "output": score_port, "source_op": tile_deps[0]},
                ),
            )
            sort_ids, id_idx_dep = _emit_candidate_sort_logical(
                ssa, prep_id, "keys", "ids", suffix, tile_shape, is_a5, patches,
            )
            (gather_scores_val,) = ssa.native_vector(
                ((PortName("x"), ssa.input("x", tile_shape, DTypeCode.FP32)),),
                family=OpFamilyId("elementwise"), output_dtype=Slot.of(DTypeCode.FP32),
                extra_deps=(NodeId(prep_id), NodeId(id_idx_dep)), name=f"candidate_gather_scores{suffix}",
            )
            patches[gather_scores_val.producer] = (
                (prep_id, id_idx_dep),
                OpPortContract(),
                None,
                _candidate_execution(gather_kernel),
                None,
                (
                    {"op": prep_id, "output": "values", "source_op": prep_id},
                    {"op": id_idx_dep, "output": "indices", "source_op": id_idx_dep},
                ),
            )
            sort_scores, score_idx_dep = _emit_candidate_sort_logical(
                ssa, gather_scores_val.producer, "output", "scores", suffix, tile_shape, is_a5, patches,
            )
            (gather_ids_val,) = ssa.native_vector(
                ((PortName("x"), ssa.input("x", tile_shape, DTypeCode.FP32)),),
                family=OpFamilyId("elementwise"), output_dtype=Slot.of(DTypeCode.FP32),
                extra_deps=(NodeId(sort_ids), NodeId(score_idx_dep)), name=f"candidate_gather_ids{suffix}",
            )
            patches[gather_ids_val.producer] = (
                (sort_ids, score_idx_dep),
                OpPortContract(),
                None,
                _candidate_execution(gather_kernel),
                None,
                (
                    {"op": sort_ids, "output": "values", "source_op": sort_ids},
                    {"op": score_idx_dep, "output": "indices", "source_op": score_idx_dep},
                ),
            )
            (pack_val,) = ssa.native_vector(
                ((PortName("x"), ssa.input("x", tile_shape, DTypeCode.INT32)),),
                family=OpFamilyId("elementwise"), output_dtype=Slot.of(DTypeCode.INT32),
                extra_deps=(NodeId(gather_ids_val.producer), NodeId(sort_scores)), name=f"candidate_pack{suffix}",
            )
            patches[pack_val.producer] = (
                (gather_ids_val.producer, sort_scores),
                _candidate_ports(tensor_outputs=_packed_candidate_output(tile_rows, index_topk)),
                None,
                _candidate_execution("_pack_candidates", kernels=pack_seq),
                None,
                (),
            )
            gather_dep_val = pack_val
        gather_in = ssa.input(
            f"gather_in{suffix}", (1, tile_rows, index_topk, _PACKED_WORDS), DTypeCode.INT32,
            producer=NodeId(gather_dep_val.producer),
        )
        gathered_val = ssa.collective(
            gather_in, kind="allgather", axis="cp", group_size=eff_dcp,
            name=f"candidate_gather{suffix}",
        )
        sharding_patches[gathered_val.producer] = (
            gather_dep_val.producer,
            OpShardingContract(
                comm_group_size=Slot.of(eff_dcp), dcp_degree=Slot.of(eff_dcp),
                wire_bytes=Slot.of(float(tile_rows * index_topk * CANDIDATE_BYTES * max(0, eff_dcp - 1))),
            ),
        )
        merge_geometry = _candidate_merge_geometry(
            tile_rows=tile_rows, index_topk=index_topk, eff_dcp=eff_dcp,
            presorted=presorted, return_local=return_local, empty_local_shard=empty_local_shard,
            is_a5=is_a5,
        )
        (merge_val,) = ssa.native_vector(
            ((PortName("x"), ssa.input("x", tile_shape, DTypeCode.INT32)),),
            family=OpFamilyId("topk"), output_dtype=Slot.of(DTypeCode.INT32),
            extra_deps=(NodeId(gathered_val.producer),), name=f"candidate_merge{suffix}",
        )
        patches[merge_val.producer] = (
            (gathered_val.producer,),
            OpPortContract(),
            None,
            replace(
                _candidate_execution(merge_kernels[0], kernels=merge_kernels, fused_sort=tile_fused_sort),
                kernels=Slot.of(KernelExecutionDeclarations(candidate_merge=Slot.of(merge_geometry))),
            ),
            None,
            (),
        )
        last_merge = merge_val.producer
    raw_cand_bytes = INT32_BYTES + score_bytes
    idx_bytes = INT64_BYTES if is_a5 else INT32_BYTES
    score_bits = SHARDED_SCORE_BITS_BF16 if score_dtype == DTypeCode.BF16 else SHARDED_SCORE_BITS_FP32
    radix_passes = math.ceil((SHARDED_RADIX_ID_BITS + score_bits) / SHARDED_RADIX_DIGIT_BITS)
    log_k = math.log2(max(MIN_LOG_TOPK, index_topk))
    prefix_dot = f"{prefix}."
    emitted: list[LogicalOpNode] = []
    for node in ssa.emit_logical_nodes():
        if node.op_id in patches:
            p_deps, p_ports, p_quant, p_exec, p_outs, p_in_ports = patches[node.op_id]
            ctrl = tuple(edge.predecessor.value for edge in p_ports.control_edges.value_or(()))
            node = replace(
                node,
                data_deps=p_deps,
                control_deps=ctrl,
                logical_outputs=p_outs if p_outs is not None else node.logical_outputs,
                ports=p_ports,
                quant=p_quant if p_quant is not None else node.quant,
                execution=p_exec,
            )
            if p_in_ports:
                node = set_input_ports_logical(node, p_in_ports)
            stem = node.op_id[len(prefix_dot):] if node.op_id.startswith(prefix_dot) else node.op_id
            rw: ResourceWorkTerms | None = None
            if stem.startswith("candidate_pack"):
                t_rows = node.logical_outputs[0].shape[0]
                t_elems = t_rows * index_topk
                if node.execution.lowering.kernel == Slot.of(SymbolName("_pack_sorted_candidates")):
                    per_pass = (
                        SHARDED_FUSED_SORT_BITONIC_HALF * log_k * (log_k + 1.0)
                        + SHARDED_RADIX_GATHER_STREAMS * SHARDED_GATHER_VECTOR_OPS
                    )
                    vec = float(t_elems * (radix_passes * per_pass + SHARDED_PACK_VECTOR_OPS))
                    r_b, w_b = float(t_elems * raw_cand_bytes), float(t_elems * CANDIDATE_BYTES)
                elif len(node.execution.lowering.native_kinds) > 1:
                    vec = float(t_elems * SHARDED_PACK_VECTOR_OPS)
                    r_b = w_b = float(t_elems * CANDIDATE_BYTES)
                else:
                    vec = float(t_elems * SHARDED_PACK_VECTOR_OPS)
                    r_b, w_b = float(t_elems * raw_cand_bytes), float(t_elems * CANDIDATE_BYTES)
                rw = build_resource_work(aiv_ops=vec, mte2_aiv_bytes=r_b, write_bytes=w_b, hbm_read_bytes=r_b, hbm_write_bytes=w_b)
            elif stem.startswith("candidate_sort_prepare"):
                t_elems = math.prod(node.logical_outputs[0].shape)
                r_b, w_b = float(t_elems * raw_cand_bytes), float(t_elems * CANDIDATE_BYTES)
                rw = build_resource_work(
                    aiv_ops=float(t_elems * SHARDED_PREPARE_VECTOR_OPS),
                    mte2_aiv_bytes=r_b, write_bytes=w_b, hbm_read_bytes=r_b, hbm_write_bytes=w_b,
                )
            elif stem.startswith("candidate_sort_cast"):
                t_elems = math.prod(node.logical_outputs[0].shape)
                r_b, w_b = float(t_elems * INT64_BYTES), float(t_elems * INT32_BYTES)
                rw = build_resource_work(aiv_ops=float(t_elems), mte2_aiv_bytes=r_b, write_bytes=w_b, hbm_read_bytes=r_b, hbm_write_bytes=w_b)
            elif stem.startswith("candidate_sort_"):
                t_elems = math.prod(node.logical_outputs[0].shape)
                r_b, w_b = float(t_elems * FP32_BYTES), float(t_elems * (FP32_BYTES + INT64_BYTES))
                rw = build_resource_work(aiv_ops=float(t_elems * log_k), mte2_aiv_bytes=r_b, write_bytes=w_b, hbm_read_bytes=r_b, hbm_write_bytes=w_b)
            elif stem.startswith(("candidate_gather_scores", "candidate_gather_ids")):
                t_elems = math.prod(node.logical_outputs[0].shape)
                r_b, w_b = float(t_elems * (FP32_BYTES + idx_bytes)), float(t_elems * FP32_BYTES)
                rw = build_resource_work(
                    aiv_ops=float(t_elems * SHARDED_GATHER_VECTOR_OPS),
                    mte2_aiv_bytes=r_b, write_bytes=w_b, hbm_read_bytes=r_b, hbm_write_bytes=w_b,
                )
            elif stem.startswith("candidate_merge"):
                geom = node.execution.kernels.value.candidate_merge.value
                m_r, m_w, m_v = geom.work()
                rw = build_resource_work(
                    aiv_ops=float(m_v), mte2_aiv_bytes=float(m_r), write_bytes=float(m_w),
                    hbm_read_bytes=float(m_r), hbm_write_bytes=float(m_w),
                )
            if rw is not None:
                node = replace(
                    node,
                    execution=replace(node.execution, lowering=replace(node.execution.lowering, resource_work=Slot.of(rw))),
                )
        elif node.op_id in sharding_patches:
            p_dep, s_extra = sharding_patches[node.op_id]
            node = replace(
                node,
                data_deps=(p_dep,),
                sharding=replace(
                    node.sharding, comm_group_size=s_extra.comm_group_size,
                    dcp_degree=s_extra.dcp_degree, wire_bytes=s_extra.wire_bytes,
                ),
            )
        emitted.append(node)
    return tuple(emitted), updated_topk, last_merge
