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
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from mindie_agent.sim.catalog.attention_common import comm_op
from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import AxisName, SymbolName
from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalRole
from mindie_agent.sim.ir.op_contracts import OpPortContract, OpShardingContract
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.op_extended_contracts import (
    CollectiveExecutionDeclaration,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.collectives.readiness import rank_ready_span
from mindie_agent.sim.prediction.sharding.local_tp import vocab_pad_rows
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.json_wire import wire_array, wire_integer, wire_number
from mindie_agent.sim.schema.operators import operator_choice

if TYPE_CHECKING:
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.stack import StackValue

_BOUND_COLLECTIVES: tuple[Literal["allreduce"], Literal["allgather"], Literal["reduce_scatter"]] = (
    "allreduce", "allgather", "reduce_scatter",
)
_BOUND_AXES: tuple[Literal["tp"], Literal["pcp"], Literal["etp"]] = ("tp", "pcp", "etp")
_PAYLOAD_TOLERANCE = 1e-6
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
        case _:
            raise ModelingError(f"unsupported_ssa_logical_role:{phase}")


def vocab_collective(
    *, op_id: str, deps: tuple[str, ...], stage: int, requests: tuple[str, ...],
    phase: str, dtype: str, ranks: int, rows: int, width: int,
    family: Literal["allgather", "reduce_scatter", "alltoall"], stride: int,
) -> OpSpec:
    shard = (rows, width)
    full = (rows * ranks, width)
    dtype_code = parse_dtype_code(dtype)
    sharding = OpShardingContract(
        group_axis=Slot.of(AxisName("local_tp")), comm_axis=Slot.of(AxisName("tp")),
        collective=Slot.of(family), comm_group_size=Slot.of(ranks),
        local_tp_width=Slot.of(ranks), local_tp_stride=Slot.of(stride),
        local_tp_applied=Slot.of(True) if family == "alltoall" else EMPTY_SLOT,
    )
    if family == "alltoall":
        out_shape = (rows, width * ranks)
        return comm_op(
            op_id=op_id, deps=deps, stage=stage, layer=-1, requests=requests,
            family=family, phase=phase, recipe=family, dtype=dtype,
            link_bytes=(ranks - 1) * rows * width * dtype_bytes(dtype),
            shape=out_shape, sharding=sharding,
            ports=OpPortContract(
                tensor_inputs=(TensorGeometry(PortName("x"), Slot.of(dtype_code), Slot.of(full)),),
                tensor_outputs=(TensorGeometry(PortName("output"), Slot.of(dtype_code), Slot.of(out_shape)),),
            ),
        ).with_semantics(CollectiveSemantics(collective_kind=family, comm_domain="local_tp", ordered_group_ranks=()))
    builder = LogicalGraphBuilder(
        layer_idx=-1, role=_ssa_role(phase), stage=stage, requests=requests,
    )
    src_val = builder.input(
        "x", shard if family == "allgather" else full, dtype_code,
        producer=NodeId(deps[0]) if deps else None,
    )
    builder.collective(
        src_val, kind=family, axis="local_tp", group_size=ranks, dim=0,
        name=op_id, recipe=f"ring_{family}",
    )
    (bridged,) = builder.emit_op_spec_bridge()
    return replace(
        bridged,
        phase=phase,
        deps=deps,
        dtype=dtype,
        sharding=sharding,
        ports=replace(bridged.ports, input_bindings=EMPTY_SLOT),
    )


def vocab_local_rows(
    source: OpSpec, *, op_id: str, rows: int, width: int,
) -> OpSpec:
    dtype_code = parse_dtype_code(source.dtype)
    src_shape = source.local_shape
    builder = LogicalGraphBuilder(
        layer_idx=source.layer, role=_ssa_role(source.phase),
        stage=source.stage, requests=source.requests,
    )
    if len(src_shape) == 2 and src_shape[1] == width and 0 <= rows <= src_shape[0]:
        src_val = builder.input("x", src_shape, dtype_code, producer=NodeId(source.op_id))
        view_val = builder.narrow(src_val, axis=0, start=0, length=rows)
    else:
        view_val = builder.input("x", (rows, width), dtype_code, producer=NodeId(source.op_id))
    builder.materialize_view(view_val, name=op_id, recipe="vocab_local_rows")
    (bridged,) = builder.emit_op_spec_bridge()
    return replace(
        bridged,
        phase=source.phase,
        dtype=source.dtype,
        ports=replace(
            bridged.ports,
            materialization=Slot.of("view"),
            materialized=EMPTY_SLOT,
            input_bindings=EMPTY_SLOT,
        ),
    )


def vocab_mask_embedding(embedding: OpSpec) -> OpSpec:
    rows, hidden = embedding.local_shape
    return vector_op(
        op_id=embedding.op_id + ".mask", deps=(embedding.op_id,),
        stage=embedding.stage, layer=embedding.layer, requests=embedding.requests,
        phase=embedding.phase, dtype=embedding.dtype, family="elementwise",
        recipe="vocab_embedding_mask", shape=Slot.of((rows, hidden)),
        elements=rows * hidden, ops_per_element=0,
        read_bytes_override=Slot.of(rows * hidden * dtype_bytes(embedding.dtype) + rows),
    )


def vocab_embedding(
    *, deps: tuple[str, ...], requests: tuple[str, ...], phase: str, dtype: str,
    ranks: int, rows: int, padded_rows: int, hidden: int, stride: int,
) -> tuple[OpSpec, ...]:
    index_dtype = "int32"
    pad = vocab_pad_rows(
        op_id="embedding_pad", deps=deps, stage=0, requests=requests, phase=phase,
        dtype=index_dtype, rows=rows, padded_rows=padded_rows, width=1,
    )
    gathered = vocab_collective(
        op_id="embedding_vocab_gather", deps=(pad.op_id,), stage=0, requests=requests,
        phase=phase, dtype=index_dtype, ranks=ranks, rows=padded_rows, width=1,
        family="allgather", stride=stride,
    )
    lookup_rows = padded_rows * ranks
    lookup = vector_op(
        op_id="embedding", deps=(gathered.op_id,), stage=0, layer=-1, requests=requests,
        phase=phase, dtype=dtype, family="embedding", recipe="embedding",
        elements=lookup_rows * hidden, ops_per_element=1, shape=Slot.of((lookup_rows, hidden)),
        execution=OpExecutionContract(lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("GatherV2")))),
        ports=OpPortContract(
            tensor_inputs=(
                TensorGeometry(
                    PortName("indices"), Slot.of(DTypeCode.INT32), Slot.of((lookup_rows, 1)),
                    producer=Slot.of(NodeId(gathered.op_id)),
                ),
            ),
            tensor_outputs=(
                TensorGeometry(
                    PortName("output"), Slot.of(parse_dtype_code(dtype)), Slot.of((lookup_rows, hidden)),
                ),
            ),
        ),
    )
    lookup = replace(lookup, sharding=replace(lookup.sharding, local_tp_width=Slot.of(ranks)))
    restored = vocab_collective(
        op_id="embedding_vocab_scatter", deps=(lookup.op_id,), stage=0, requests=requests,
        phase=phase, dtype=dtype, ranks=ranks, rows=padded_rows, width=hidden,
        family="reduce_scatter", stride=stride,
    )
    return pad, gathered, lookup, restored, vocab_local_rows(
        restored, op_id="embedding_local_rows", rows=rows, width=hidden,
    )


def _applies(binding: Mapping[str, StackValue], axis: str) -> bool:
    axes = binding.get("axes")
    return axis in axes if isinstance(axes, (tuple, list, str)) else axes is None and axis == "tp"


def lower_hccl(ops: tuple[OpSpec, ...], runtime: Software, source_dtype: str) -> tuple[OpSpec, ...]:
    """Keep the collective occurrence intact and declare its input and executor."""
    bindings = runtime.kernels.get("hccl", {})
    analytic = runtime.kernels.get("analytic_hierarchy", {})
    if not isinstance(bindings, Mapping) or set(bindings) - set(_BOUND_COLLECTIVES):
        raise ModelingError("hccl_caller_supports_allreduce_allgather_reduce_scatter")
    if not isinstance(analytic, Mapping) or set(analytic) - {"allreduce"}:
        raise ModelingError("analytic_hierarchy_caller_supports_allreduce")
    result = []
    for op in ops:
        if op.family not in _BOUND_COLLECTIVES:
            result.append(op)
            continue
        axis = op.sharding.group_axis.value.value if op.sharding.group_axis.present else "tp"
        raw = bindings.get(op.family)
        hierarchy = analytic.get(op.family)
        if raw is not None and not isinstance(raw, Mapping):
            raise ModelingError(f"hccl_source_requires_mapping:{op.family}")
        if hierarchy is not None and not isinstance(hierarchy, Mapping):
            raise ModelingError(f"analytic_hierarchy_requires_mapping:{op.family}")
        if raw is not None and hierarchy is not None and _applies(raw, axis) and _applies(hierarchy, axis):
            raise ModelingError("collective_cannot_select_both_native_and_analytic_hierarchy")
        is_analytic = hierarchy is not None and _applies(hierarchy, axis)
        fields = hierarchy if is_analytic else raw
        transport = op.execution.transport.value_or(TransportExecutionDeclaration())
        collective = transport.collective.value_or(CollectiveExecutionDeclaration())
        if fields is None or not _applies(fields, axis) or collective.protocol.present:
            result.append(op)
            continue
        lowering = op.execution.lowering
        if op.source_boundary or lowering.native_implementation.present:
            raise ModelingError("hccl_cannot_replace_another_native_kernel_boundary")
        if axis not in ("tp", "pcp", "etp"):
            raise ModelingError("hccl_source_caller_requires_uniform_intra_replica_group")
        ranks = {"tp": runtime.parallel.tp, "pcp": runtime.parallel.pcp, "etp": runtime.parallel.etp}[axis]
        if ranks < 2:
            result.append(op)
            continue
        factors = {"allreduce": 2 * (ranks - 1) / ranks, "allgather": ranks - 1, "reduce_scatter": (ranks - 1) / ranks}
        payload = op.link_bytes / factors[op.family]
        if not math.isclose(payload, round(payload), rel_tol=0, abs_tol=_PAYLOAD_TOLERANCE):
            raise ModelingError("hccl_caller_requires_integer_input_payload")
        dtype = (op.dtype or source_dtype).strip().lower()
        if not is_analytic and op.family in {"allreduce", "reduce_scatter"} and dtype not in _HCCL_REDUCE_SUPPORTED_DTYPES:
            raise ModelingError(f"hccl_reduction_dtype_unsupported:{op.family}:{dtype}")
        width = float(dtype_bytes(dtype))
        if not width.is_integer() or width <= 0:
            raise ModelingError(f"hccl_caller_requires_integer_dtype_bytes:{dtype}")
        if fields.get("dtype_bytes", int(width)) != width:
            raise ModelingError(f"hccl_dtype_bytes_mismatch:{dtype}")
        algorithm: Literal["auto", "fullmesh", "hierarchy"] = "auto"
        evidence_only = not is_analytic and bool(_EVIDENCE_FIELDS.intersection(fields)) and (
            "expansion" not in fields and "template" not in fields
        )
        if is_analytic:
            reason = "analytic_hierarchy_requires_allreduce_dimensions"
            dims = wire_array(fields.get("rank_dimensions", []), reason)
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
            elif op.family == "allgather" and template.startswith("mesh"):
                algorithm = "fullmesh"
            else:
                raise ModelingError(f"hccl_source_template_not_implemented:{template}")
        reduction = fields.get(
            "reduction_op_kind", "none" if op.family == "allgather" else op.sharding.reduce_op.value_or("sum"),
        )
        if not isinstance(reduction, str):
            raise ModelingError("hccl_reduction_op_requires_name")
        reduction_op = operator_choice(reduction, _REDUCTION_OPS)
        if op.family == "allgather" and reduction_op != "none":
            raise ModelingError("hccl_allgather_cannot_reduce")
        if op.family != "allgather" and reduction_op == "none":
            raise ModelingError("collective_requires_reduction_op")
        alias_witness = fields.get("in_place_alias_witness", False)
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
            collective=operator_choice(op.family, _BOUND_COLLECTIVES),
            comm_axis=operator_choice(axis, _BOUND_AXES), algorithm=algorithm,
            payload_bytes=round(payload), dtype=parse_dtype_code(dtype),
            in_place_alias_witness=alias_witness, reduction_op_kind=reduction_op, ready_time_skew_ns=skew_ns,
        )
        comm_dtype = next((Slot.of(code) for code in DTypeCode if code.value == canonical_format(dtype)), EMPTY_SLOT)
        result.append(replace(
            op, quant=replace(op.quant, comm_dtype=comm_dtype),
            execution=replace(
                op.execution, lowering=lowering,
                transport=Slot.of(replace(transport, collective=Slot.of(replace(collective, protocol=Slot.of(protocol))))),
            ),
        ))
    return tuple(result)
