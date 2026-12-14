# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Project declared HCCL calls onto the collective leaf's logical input."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.weight_terms import vocab_parallel_rows
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
)
from mindie_agent.sim.ir.op_domain_contracts import NativeCallDeclaration, TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpPointwiseContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    CollectiveExecutionDeclaration,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import VectorTermBinding
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.collectives.readiness import rank_ready_span
from mindie_agent.sim.prediction.fusion_regions import (
    node_primary_dtype,
    node_primary_shape,
)
from mindie_agent.sim.prediction.sharding.local_tp import vocab_pad_rows_logical
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder, build_affine_realization
from mindie_agent.sim.schema.common import ModelingError, align_up, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_wire import wire_array, wire_integer, wire_number
from mindie_agent.sim.schema.operators import operator_choice

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.stack import StackValue

_BOUND_COLLECTIVES: tuple[Literal["allreduce"], Literal["allgather"], Literal["reduce_scatter"]] = (
    "allreduce", "allgather", "reduce_scatter",
)
_BOUND_AXES: tuple[Literal["tp"], Literal["pcp"], Literal["etp"]] = ("tp", "pcp", "etp")
# Identical vocabulary implementation on RC1, Nightly and the A5 Qwen4 preview.
_VOCAB_SOURCE = SourceRef(
    repository="vllm-project/vllm-ascend",
    revision="f76408ca5744871adfe43a15a31a458d973b45fd",
    relative_path="vllm_ascend/ops/vocab_parallel_embedding.py",
    source_sha256="b265351f5c8ddaaf6c036565f61bb6b8d2f66d3c91926ea19e68f9eccf1979d6",
)
_PAYLOAD_TOLERANCE = 1e-6
_RANK_2D = 2
_MIN_HCCL_RANKS = 2
_EVIDENCE_FIELDS = frozenset({"reduction_op_kind", "in_place_alias_witness", "rank_ready_times_ns"})
_REDUCTION_OPS: tuple[Literal["none", "sum", "prod", "min", "max", "avg"], ...] = (
    "none", "sum", "prod", "min", "max", "avg",
)
_HCCL_REDUCE_SUPPORTED_DTYPES = frozenset({
    "int8", "int16", "int32", "int64",
    "fp16", "float16", "bf16", "bfloat16", "fp32", "float32",
})
_FULLMESH_TEMPLATES = frozenset({
    "mesh_oneshot", "mesh_twoshot", "mesh_chunk_twoshot", "mesh_oneshot_v1",
    "mesh_2die_broadcast_v1", "rs_mesh_chunk",
})
_HIERARCHY_TEMPLATES = frozenset({
    "nhr", "parallel_mesh_nhr_route0", "z_axis_detour_allgather", "z_axis_detour_reduce_scatter",
})


def _ssa_role(phase: str) -> LogicalRole:
    match phase:
        case (
            "prefill" | "decode" | "mixed" | "denoise"
            | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify"
        ):
            return phase
        case "draft_prefill":
            return "draft"
        case "denoise_step":
            return "denoise"
        case _:
            raise ModelingError(f"unsupported_ssa_logical_role:{phase}")


def vocab_collective_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, requests: tuple[str, ...],
    phase: str, dtype: str, ranks: int, rows: int, width: int,
    family: Literal["allgather", "reduce_scatter", "alltoall"], stride: int,
) -> tuple[LogicalOpNode, ...]:
    """Emit one pure SSA ``LogicalOpNode`` for a Local-TP vocab collective."""
    if type(ranks) is not int or ranks < _MIN_HCCL_RANKS:
        raise ModelingError(f"vocab_collective_requires_group_size_gt_1:{op_id}:{ranks}")
    if type(stride) is not int or stride < 1:
        raise ModelingError(f"vocab_collective_stride_invalid:{op_id}:{stride}")
    if type(rows) is not int or rows < 0 or type(width) is not int or width < 1:
        raise ModelingError(f"vocab_collective_geometry_invalid:{op_id}:{rows}x{width}")
    shard, full = (rows, width), (rows * ranks, width)
    dtype_code = parse_dtype_code(dtype)
    shard_bytes = float(rows * width * dtype_bytes(dtype_code.value))
    sharding = OpShardingContract(
        group_axis=Slot.of(AxisName("local_tp")), comm_axis=Slot.of(AxisName("tp")),
        collective=Slot.of(family), comm_group_size=Slot.of(ranks),
        steps=Slot.of(ranks - 1), wire_bytes=Slot.of(float(ranks - 1) * shard_bytes),
        local_tp_width=Slot.of(ranks), local_tp_stride=Slot.of(stride),
        local_tp_applied=Slot.of(True) if family == "alltoall" else EMPTY_SLOT,
    )
    builder = LogicalGraphBuilder(
        layer_idx=-1, role=_ssa_role(phase), stage=stage, requests=requests,
    )
    src_val = builder.input(
        "x", shard if family == "allgather" else full, dtype_code,
        producer=NodeId(deps[0]) if deps else None,
    )
    if family == "alltoall":
        builder.collective(
            src_val, kind="alltoall", axis="local_tp", group_size=ranks, dim=0,
            received_extent=Slot.of(rows), name=op_id,
        )
        (emitted,) = builder.emit_logical_nodes(stage=stage, requests=requests)
        out_shape = (rows, width * ranks)
        out_bytes = round(math.prod(out_shape) * dtype_bytes(dtype_code.value))
        ports = OpPortContract(
            tensor_inputs=(TensorGeometry(PortName("x"), Slot.of(dtype_code), Slot.of(full)),),
            tensor_outputs=(TensorGeometry(PortName("output"), Slot.of(dtype_code), Slot.of(out_shape)),),
        )
        return (replace(
            emitted, data_deps=deps,
            logical_outputs=(TensorSpec("output", out_shape, dtype_code, out_bytes),),
            sharding=sharding, ports=ports,
        ),)
    builder.collective(
        src_val, kind=family, axis="local_tp", group_size=ranks, dim=0, name=op_id,
    )
    (emitted,) = builder.emit_logical_nodes(stage=stage, requests=requests)
    return (replace(
        emitted, data_deps=deps, sharding=sharding,
        ports=replace(emitted.ports, input_bindings=EMPTY_SLOT),
    ),)


def vocab_local_rows_logical(
    source: LogicalOpNode, *, op_id: str, rows: int, width: int,
) -> tuple[LogicalOpNode, ...]:
    """Emit a pure SSA zero-copy row-narrowing view over a vocab collective."""
    dtype_code = node_primary_dtype(source)
    src_shape = node_primary_shape(source)
    builder = LogicalGraphBuilder(
        layer_idx=source.layer_idx, role=source.role,
        stage=source.stage, requests=source.requests,
    )
    if len(src_shape) == _RANK_2D and src_shape[1] == width and 0 <= rows <= src_shape[0]:
        src_val = builder.input("x", src_shape, dtype_code, producer=NodeId(source.op_id))
        view_val = builder.narrow(src_val, axis=0, start=0, length=rows)
    else:
        view_val = builder.input("x", (rows, width), dtype_code, producer=NodeId(source.op_id))
    builder.materialize_view(view_val, name=op_id)
    (emitted,) = builder.emit_logical_nodes(stage=source.stage, requests=source.requests)
    return (replace(
        emitted,
        ports=replace(
            emitted.ports,
            materialization=Slot.of("view"),
            materialized=EMPTY_SLOT,
            input_bindings=EMPTY_SLOT,
        ),
    ),)


def _vocab_shard_token_work(
    *, vocab_size: int, shard_world_size: int, vocab_padding_size: int = 0,
) -> OpTokenWorkContract:
    """Attach vocabulary shard description strictly as metadata on the lookup node."""
    if vocab_size <= 0:
        return OpTokenWorkContract(embedding_role=Slot.of("vocab"))
    world = max(1, int(shard_world_size))
    shard_rows = (
        int(align_up(vocab_size, math.lcm(int(vocab_padding_size), world))) // world
        if vocab_padding_size > 0
        else vocab_parallel_rows(vocab_size, world)
    )
    return OpTokenWorkContract(
        embedding_role=Slot.of("vocab"),
        vocab_size=Slot.of(int(vocab_size)),
        vocab_padded_size=Slot.of(world * shard_rows),
        vocab_cols_per_rank=Slot.of(shard_rows),
    )


def vocab_mask_embedding_logical(embedding: LogicalOpNode) -> LogicalOpNode:
    """Zero nonlocal vocabulary rows strictly on the looked-up ``[M, H]`` output."""
    if embedding.logical_outputs and embedding.logical_outputs[0].shape:
        shape = embedding.logical_outputs[0].shape
    elif embedding.ports.tensor_outputs and embedding.ports.tensor_outputs[0].shape.present:
        shape = embedding.ports.tensor_outputs[0].shape.value
    else:
        raise ModelingError(f"vocab_mask_requires_embedding_output_shape:{embedding.op_id}")
    if len(shape) != _RANK_2D:
        raise ModelingError(f"vocab_mask_requires_2d_embedding_output:{embedding.op_id}:{shape}")
    dtype = node_primary_dtype(embedding)
    builder = LogicalGraphBuilder(
        layer_idx=embedding.layer_idx, role=embedding.role,
        stage=embedding.stage, requests=embedding.requests,
    )
    src = builder.input("self", shape, dtype, producer=NodeId(embedding.op_id))
    # _mask_input_for_vocab_range supplies both the safe indices for lookup and
    # this predicate. The unsqueezed mask broadcasts one bool across each row.
    mask = builder.input("input_mask", (*shape[:-1], 1), DTypeCode.BOOL)
    caller = "AscendVocabParallelEmbedding." + (
        "_forward_with_token_exchange" if embedding.sharding.local_tp_width.present else "_forward_standard"
    )
    builder.vector_ssa(
        (
            VectorTermBinding("predicate", "broadcast", "expand", ("mask",), shape, DTypeCode.BOOL),
            VectorTermBinding("result", "select", "where", ("predicate", 0, "self"), shape, dtype),
        ),
        ((PortName("self"), src), (PortName("mask"), mask)),
        native_call=Slot.of(NativeCallDeclaration(
            abi_id=Slot.of(cann_symbols.InplaceMaskedFillScalar), caller=Slot.of(caller),
            source=Slot.of(_VOCAB_SOURCE.to_declaration(caller)), native_kinds=("MaskedFill",),
            inputs=(
                TensorGeometry(PortName("self"), Slot.of(src.dtype), Slot.of(src.layout.shape), producer=Slot.of(NodeId(src.producer))),
                TensorGeometry(PortName("mask"), Slot.of(mask.dtype), Slot.of(mask.layout.shape)),
            ),
            outputs=(TensorGeometry(PortName("output"), Slot.of(dtype), Slot.of(shape)),),
        )),
        name=embedding.op_id + ".mask",
    )
    (emitted,) = builder.emit_logical_nodes()
    fmt = Slot.of(op_enums.parse_numeric_format(dtype.value))
    return replace(
        emitted, quant=OpQuantContract(input_format=fmt, output_format=fmt),
        execution=replace(emitted.execution, pointwise=OpPointwiseContract(vocab_mask=Slot.of(True))),
    )


def vocab_allreduce_logical(source: LogicalOpNode, *, tp: int, op_id: str) -> LogicalOpNode:
    """Sum TP columns after local masking and any token-exchange reduction."""
    shape, dtype = node_primary_shape(source), node_primary_dtype(source)
    builder = LogicalGraphBuilder(
        layer_idx=source.layer_idx, role=source.role, stage=source.stage, requests=source.requests,
    )
    src = builder.input("x", shape, dtype, producer=NodeId(source.op_id))
    builder.collective(src, kind="allreduce", axis="tp", group_size=tp, name=op_id)
    (reduction,) = builder.emit_logical_nodes()
    steps = 2 * (tp - 1)
    return replace(reduction, sharding=replace(
        reduction.sharding, steps=Slot.of(steps),
        wire_bytes=Slot.of(steps / tp * src.layout.elements * dtype_bytes(dtype.value)),
    ))


def standard_vocab_embedding_logical(
    *, deps: tuple[str, ...], requests: tuple[str, ...], phase: str, dtype: str,
    tp: int, rows: int, hidden: int, stage: int = 0, prefix: str = "",
    vocab_size: int = 0, vocab_padding_size: int = 0,
) -> tuple[LogicalOpNode, ...]:
    """Look up the runner's INT64 indices in the current TP vocabulary shard."""
    role, activation = _ssa_role(phase), parse_dtype_code(dtype)
    builder = LogicalGraphBuilder(layer_idx=-1, role=role, stage=stage, requests=requests)
    indices = builder.input("token_ids", (rows,), DTypeCode.INT64)
    output = TensorGeometry(PortName("output"), Slot.of(activation), Slot.of((*indices.layout.shape, hidden)))
    predecessors = tuple(NodeId(dep) for dep in deps)
    (result,) = builder.native_vector(
        ((PortName("indices"), indices),), family=OpFamilyId("embedding"), output_dtype=Slot.of(activation),
        native_call=Slot.of(NativeCallDeclaration(outputs=(output,))),
        extra_deps=predecessors, name=prefix + "embedding",
    )
    if role == "draft":
        for predecessor in predecessors:
            builder.add_control_dep(result, predecessor)
    (lookup,) = builder.emit_logical_nodes()
    fmt = Slot.of(op_enums.parse_numeric_format(dtype))
    embedding = replace(
        lookup, quant=OpQuantContract(input_format=fmt, output_format=fmt),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("embedding"))),
            token_work=_vocab_shard_token_work(
                vocab_size=vocab_size, shard_world_size=tp, vocab_padding_size=vocab_padding_size,
            ),
        ),
    )
    if tp <= 1 or not rows:
        return (embedding,)
    masked = vocab_mask_embedding_logical(embedding)
    return embedding, masked, vocab_allreduce_logical(masked, tp=tp, op_id=prefix + "embedding_allreduce")


def vocab_embedding_logical(
    *, deps: tuple[str, ...], requests: tuple[str, ...], phase: str, dtype: str,
    ranks: int, rows: int, padded_rows: int, hidden: int, stride: int,
    vocab_size: int = 0, vocab_padding_size: int = 0,
) -> tuple[LogicalOpNode, ...]:
    """Emit the complete pure SSA Local-TP vocabulary embedding subgraph."""
    if type(ranks) is not int or ranks < _MIN_HCCL_RANKS:
        raise ModelingError(f"vocab_embedding_requires_group_size_gt_1:{ranks}")
    if type(stride) is not int or stride < 1:
        raise ModelingError(f"vocab_embedding_stride_invalid:{stride}")
    if type(rows) is not int or rows < 0 or type(padded_rows) is not int or padded_rows < max(1, rows):
        raise ModelingError(f"vocab_embedding_rows_exceed_padded_span:{rows}>{padded_rows}")
    index_dtype = "int32"
    pad = vocab_pad_rows_logical(
        op_id="embedding_pad", deps=deps, stage=0, requests=requests, phase=phase,
        dtype=index_dtype, rows=rows, padded_rows=padded_rows, width=1,
    )
    (gathered,) = vocab_collective_logical(
        op_id="embedding_vocab_gather", deps=(pad.op_id,), stage=0, requests=requests,
        phase=phase, dtype=index_dtype, ranks=ranks, rows=padded_rows, width=1,
        family="allgather", stride=stride,
    )
    lookup_rows = node_primary_shape(gathered)[0]
    dtype_code = parse_dtype_code(dtype)
    out_geom = TensorGeometry(PortName("output"), Slot.of(dtype_code), Slot.of((lookup_rows, hidden)))
    builder = LogicalGraphBuilder(layer_idx=-1, role=_ssa_role(phase), stage=0, requests=requests)
    idx_val = builder.input("indices", node_primary_shape(gathered), node_primary_dtype(gathered), producer=NodeId(gathered.op_id))
    # The exchange carries INT32 token rows. The lookup consumes masked_input.long().
    ids = builder.reshape(idx_val, (lookup_rows,))
    index_port = build_affine_realization(ids, PortName("indices"), required_dtype=Slot.of(DTypeCode.INT64))
    builder.native_vector(
        ((PortName("indices"), idx_val),), family=OpFamilyId("embedding"),
        output_dtype=Slot.of(dtype_code),
        native_call=Slot.of(NativeCallDeclaration(outputs=(out_geom,))),
        name="embedding",
    )
    (emitted_lookup,) = builder.emit_logical_nodes(stage=0, requests=requests)
    fmt = Slot.of(op_enums.parse_numeric_format(dtype))
    lookup = replace(
        emitted_lookup,
        ports=replace(emitted_lookup.ports, affine_realizations=(index_port,)),
        sharding=OpShardingContract(local_tp_width=Slot.of(ranks), local_tp_stride=Slot.of(stride)),
        quant=OpQuantContract(input_format=fmt, output_format=fmt),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                native_kind=Slot.of(SymbolName("GatherV2")),
                semantic_family=Slot.of(OpFamilyId("embedding")),
            ),
            token_work=_vocab_shard_token_work(
                vocab_size=vocab_size, shard_world_size=ranks * stride, vocab_padding_size=vocab_padding_size,
            ),
        ),
    )
    masked = vocab_mask_embedding_logical(lookup)
    (restored,) = vocab_collective_logical(
        op_id="embedding_vocab_scatter", deps=(masked.op_id,), stage=0, requests=requests,
        phase=phase, dtype=dtype, ranks=ranks, rows=padded_rows, width=hidden,
        family="reduce_scatter", stride=stride,
    )
    (local,) = vocab_local_rows_logical(
        restored, op_id="embedding_local_rows", rows=rows, width=hidden,
    )
    nodes = (pad, gathered, lookup, masked, restored, local)
    if stride > 1 and rows:
        return (*nodes, vocab_allreduce_logical(local, tp=stride, op_id="embedding_allreduce"))
    return nodes


def _applies(binding: Mapping[str, StackValue], axis: str) -> bool:
    axes = binding.get("axes")
    return axis in axes if isinstance(axes, (tuple, list, str)) else axes is None and axis == "tp"


def lower_hccl_logical(
    nodes: Sequence[LogicalOpNode], runtime: Software, source_dtype: str, *,
    payload_bytes_by_id: Mapping[str, float] | None = None,
) -> tuple[LogicalOpNode, ...]:
    """Keep collective SSA nodes intact and attach typed HCCL protocol declarations."""
    raw_bindings = runtime.kernels.get("hccl")
    bindings = {} if raw_bindings is None else raw_bindings
    raw_analytic = runtime.kernels.get("analytic_hierarchy")
    analytic = {} if raw_analytic is None else raw_analytic
    if not isinstance(bindings, Mapping) or set(bindings) - set(_BOUND_COLLECTIVES):
        raise ModelingError("hccl_caller_supports_allreduce_allgather_reduce_scatter")
    if not isinstance(analytic, Mapping) or set(analytic) - {"allreduce"}:
        raise ModelingError("analytic_hierarchy_caller_supports_allreduce")
    result: list[LogicalOpNode] = []
    for node in nodes:
        if node.semantic_kind not in _BOUND_COLLECTIVES:
            result.append(node)
            continue
        axis = node.sharding.group_axis.value.value if node.sharding.group_axis.present else "tp"
        raw = bindings.get(node.semantic_kind)
        hierarchy = analytic.get(node.semantic_kind)
        if raw is not None and not isinstance(raw, Mapping):
            raise ModelingError(f"hccl_source_requires_mapping:{node.semantic_kind}")
        if hierarchy is not None and not isinstance(hierarchy, Mapping):
            raise ModelingError(f"analytic_hierarchy_requires_mapping:{node.semantic_kind}")
        if raw is not None and hierarchy is not None and _applies(raw, axis) and _applies(hierarchy, axis):
            raise ModelingError("collective_cannot_select_both_native_and_analytic_hierarchy")
        is_analytic = hierarchy is not None and _applies(hierarchy, axis)
        fields = hierarchy if is_analytic else raw
        transport = node.execution.transport.value_or(TransportExecutionDeclaration())
        collective = transport.collective.value_or(CollectiveExecutionDeclaration())
        if fields is None or not _applies(fields, axis) or collective.protocol.present:
            result.append(node)
            continue
        lowering = node.execution.lowering
        if node.source_boundary or lowering.native_implementation.present:
            raise ModelingError("hccl_cannot_replace_another_native_kernel_boundary")
        if axis not in _BOUND_AXES:
            raise ModelingError("hccl_source_caller_requires_uniform_intra_replica_group")
        ranks = {"tp": runtime.parallel.tp, "pcp": runtime.parallel.pcp, "etp": runtime.parallel.etp}[axis]
        if ranks < _MIN_HCCL_RANKS:
            result.append(node)
            continue
        if payload_bytes_by_id is not None and node.op_id in payload_bytes_by_id:
            payload = payload_bytes_by_id[node.op_id]
        elif node.logical_inputs:
            payload = float(node.logical_inputs[0].logical_bytes)
        elif node.logical_outputs:
            payload = float(node.logical_outputs[0].logical_bytes)
        else:
            payload = 0.0
        if not math.isclose(payload, round(payload), rel_tol=0, abs_tol=_PAYLOAD_TOLERANCE):
            raise ModelingError("hccl_caller_requires_integer_input_payload")
        node_dt = (
            node.logical_outputs[0].dtype.value if node.logical_outputs
            else node.logical_inputs[0].dtype.value if node.logical_inputs
            else source_dtype
        )
        dtype = (node_dt or source_dtype).strip().lower()
        if not is_analytic and node.semantic_kind in {"allreduce", "reduce_scatter"} and dtype not in _HCCL_REDUCE_SUPPORTED_DTYPES:
            raise ModelingError(f"hccl_reduction_dtype_unsupported:{node.semantic_kind}:{dtype}")
        width = float(dtype_bytes(dtype))
        if not width.is_integer() or width <= 0:
            raise ModelingError(f"hccl_caller_requires_integer_dtype_bytes:{dtype}")
        declared_width = fields["dtype_bytes"] if "dtype_bytes" in fields else int(width)
        if declared_width != width:
            raise ModelingError(f"hccl_dtype_bytes_mismatch:{dtype}")
        algorithm: Literal["auto", "fullmesh", "hierarchy"] = "auto"
        evidence_only = not is_analytic and bool(_EVIDENCE_FIELDS.intersection(fields)) and (
            "expansion" not in fields and "template" not in fields
        )
        if is_analytic:
            reason = "analytic_hierarchy_requires_allreduce_dimensions"
            raw_dims = fields.get("rank_dimensions")
            dims = wire_array([] if raw_dims is None else raw_dims, reason)
            rank_count = math.prod(wire_integer(dim, reason) for dim in dims)
            if rank_count != ranks:
                raise ModelingError("analytic_hierarchy_requires_allreduce_dimensions")
            algorithm = "hierarchy"
        elif not evidence_only:
            expansion = fields.get("expansion")
            template = fields.get("template")
            if expansion == "AICPU_TS":
                collective = replace(collective, hccl_expansion_mode=Slot.of("AICPU"))
            elif expansion == "AIV":
                collective = replace(collective, hccl_expansion_mode=Slot.of("AIV"))
            elif expansion in ("CCU_MS", "CCU_SCHED"):
                lowering = replace(lowering, execution_core=Slot.of("CCU_SCHED"))
            else:
                raise ModelingError("hccl_source_requires_supported_expansion_and_template")
            if not isinstance(template, str) or not template:
                raise ModelingError("hccl_source_requires_supported_expansion_and_template")
            if template in _FULLMESH_TEMPLATES:
                algorithm = "fullmesh"
            elif template in _HIERARCHY_TEMPLATES:
                algorithm = "hierarchy"
            elif node.semantic_kind == "allgather" and template.startswith("mesh"):
                algorithm = "fullmesh"
            else:
                raise ModelingError(f"hccl_source_template_not_implemented:{template}")
        reduction = (
            fields["reduction_op_kind"] if "reduction_op_kind" in fields
            else "none" if node.semantic_kind == "allgather"
            else node.sharding.reduce_op.value_or("sum")
        )
        if not isinstance(reduction, str):
            raise ModelingError("hccl_reduction_op_requires_name")
        reduction_op = operator_choice(reduction, _REDUCTION_OPS)
        if node.semantic_kind == "allgather" and reduction_op != "none":
            raise ModelingError("hccl_allgather_cannot_reduce")
        if node.semantic_kind != "allgather" and reduction_op == "none":
            raise ModelingError("collective_requires_reduction_op")
        raw_alias = fields.get("in_place_alias_witness")
        alias_witness = False if raw_alias is None else raw_alias
        if not isinstance(alias_witness, bool):
            raise ModelingError("hccl_in_place_alias_witness_requires_boolean")
        skew_ns = 0.0
        if "rank_ready_times_ns" in fields:
            reason = "hccl_ready_times_require_one_value_per_group_rank"
            ready = wire_array(fields["rank_ready_times_ns"], reason)
            if len(ready) != ranks or any(isinstance(time, bool) for time in ready):
                raise ModelingError(reason)
            skew_ns = rank_ready_span(tuple(wire_number(time, reason) for time in ready))
        protocol = CollectiveKernelSpec(
            collective=operator_choice(node.semantic_kind, _BOUND_COLLECTIVES),
            comm_axis=operator_choice(axis, _BOUND_AXES), algorithm=algorithm,
            payload_bytes=round(payload), dtype=parse_dtype_code(dtype),
            in_place_alias_witness=alias_witness, reduction_op_kind=reduction_op, ready_time_skew_ns=skew_ns,
        )
        comm_dtype = next((Slot.of(code) for code in DTypeCode if code.value == canonical_format(dtype)), EMPTY_SLOT)
        result.append(replace(
            node, quant=replace(node.quant, comm_dtype=comm_dtype),
            execution=replace(
                node.execution, lowering=lowering,
                transport=Slot.of(replace(transport, collective=Slot.of(replace(collective, protocol=Slot.of(protocol))))),
            ),
        ))
    return tuple(result)
