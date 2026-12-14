# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Precompute parameter-only gamma shifts for an explicitly requested modeler trial.

[Role] Re-admit a graph with immutable shifted parameters through the original spine.
[Invariants] A per-die substitution changes only Adds and the gamma input of AddRmsNorm.
[Timeouts & Locks] Uses the enclosing invocation's compilation deadline.
[Side-Effect Policy] Produces a separate plan. No checkpoint or executing model is edited.

The loader must apply the same scalar addition in the parameter dtype, before
capture. A parameter reload, in-place update or adapter merge invalidates this
preparation. Recompute before replay and recapture if the buffer address changes.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from typing import Final

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.implementation_evidence import GAMMA_SOURCE
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import (
    DTypeCode,
    ModelingError,
    OccurrenceKey,
    SafetensorsTensorName,
    canonical_sha256,
)
from mindie_agent.sim.ir.leaf_specs import VectorNormKernelSpec
from mindie_agent.sim.ir.logical_graph import LogicalModelGraph, LogicalOpNode
from mindie_agent.sim.ir.op_semantics import NormPointwiseSemantics
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.common import dtype_bytes

_GAMMA_INDEX: Final = 2  # npu_add_rms_norm(x, residual, gamma, epsilon)
_BITS_PER_BYTE: Final = 8
_ALLOWED = frozenset({DTypeCode.FP16, DTypeCode.BF16, DTypeCode.FP32})
_NodeKey = tuple[int, str]


@dataclass(frozen=True, slots=True)
class GammaPreparation:
    """One immutable checkpoint vector and its two physical occurrences."""

    producer_key: OccurrenceKey
    consumer_key: OccurrenceKey
    weight: SafetensorsTensorName
    dtype: DTypeCode
    element_bits: int
    width: int
    offset: float

    @property
    def nbytes(self) -> int:
        return self.width * self.element_bits // _BITS_PER_BYTE


@dataclass(frozen=True, slots=True)
class StaticGammaCandidate:
    """Per-load accounting excludes the unchanged gamma read in every decode."""

    logical_graph: LogicalModelGraph
    physical_plan: PhysicalKernelPlan
    preparations: tuple[GammaPreparation, ...]

    @property
    def preparation_adds(self) -> int:
        return sum(p.width for p in self.preparations)

    @property
    def preparation_read_bytes(self) -> int:
        return sum(p.nbytes for p in self.preparations)

    @property
    def preparation_write_bytes(self) -> int:
        return self.preparation_read_bytes

    @property
    def changed_kernels(self) -> int:
        return 2 * len(self.preparations)

    @property
    def substitution_sha256(self) -> str:
        # Do not bind unrelated kernels, capture segment ids or batch geometry.
        return canonical_sha256(tuple(
            (p.producer_key, p.consumer_key, p.weight.value, p.dtype.value, p.element_bits, (p.width,), p.offset)
            for p in self.preparations
        ))


def _external_shift(node: LogicalOpNode) -> bool:
    # AscendGemmaRMSNorm.forward_oot in vllm_ascend/ops/layernorm.py
    # computes 1.0 + self.weight separately in the residual branch.
    return (
        node.semantic_kind == "elementwise" and node.execution.lowering.native_source == Slot.of(GAMMA_SOURCE)
        and node.quant.weight_offset.value_or(0.0) == 1.0 and not node.data_deps and not node.control_deps
        and not node.input_producers and not node.source_bindings and not node.declares_component_exit
        and not node.published_call_output_port.present and len(node.logical_outputs) == 1
        and not node.contraction_members
    )


def _matches(norm: LogicalOpNode, shift: LogicalOpNode) -> bool:
    sem = norm.semantics
    if not sem.present or not isinstance(sem.value, NormPointwiseSemantics):
        return False
    n, pw = sem.value, norm.execution.pointwise
    gamma = shift.logical_outputs[0]
    return (
        norm.semantic_kind == n.op_kind == "add_rmsnorm" and n.residual_order == "pre_add_emit_both"
        and n.has_weight and not n.has_norm_bias and n.gamma_offset == 0.0
        and pw.norm_weight_offset.value_or(0.0) == 0.0 and pw.norm_has_weight.value_or(False)
        and len(norm.logical_inputs) == len(norm.data_deps) == _GAMMA_INDEX + 1
        and norm.data_deps[_GAMMA_INDEX] == shift.op_id
        and (_GAMMA_INDEX, shift.op_id, gamma.name) in norm.input_producers
        and norm.logical_inputs[_GAMMA_INDEX] == gamma and gamma.dtype in _ALLOWED
        and gamma.shape == (pw.reduction_width.value_or(0),) and gamma.shape[0] > 0
        and norm.quant.norm_weight_dtype == Slot.of(gamma.dtype) and shift.stage == norm.stage
        and gamma.logical_bytes == gamma.shape[0] * dtype_bytes(gamma.dtype)
    )


def _edges(nodes: tuple[LogicalOpNode, ...]) -> dict[str, str]:
    sources = {n.op_id: n for n in nodes if _external_shift(n)}
    users = Counter(dep for n in nodes for dep in (*n.data_deps, *n.control_deps))
    bindings = Counter(source for n in nodes for _, source, _ in n.input_producers)
    return {
        n.op_id: n.data_deps[-1] for n in nodes
        if n.data_deps and (shift := sources.get(n.data_deps[-1])) is not None
        and users[shift.op_id] == bindings[shift.op_id] == 1 and _matches(n, shift)
    }


def _static_weights(invocation: CanonicalOriginSpine.Invocation) -> dict[_NodeKey, SafetensorsTensorName]:
    """Require the same single-use edge in the SSA producer and admitted program."""
    graph = invocation.logical_graph
    outputs = frozenset(graph.boundary_roots)
    result = {}
    for replica, nodes in graph.nodes_by_rank:
        raw = invocation.logical_graphs[replica]
        raw_edges = _edges(raw)
        if not raw_edges:
            continue
        edges = _edges(nodes)
        for norm in nodes:
            if norm.op_id not in edges:
                continue
            producer = edges[norm.op_id]
            if raw_edges.get(norm.op_id) != producer or (replica, producer) in outputs:
                continue
            if len(norm.source_bindings) != 1:
                continue
            source = norm.source_bindings[0].binding
            index = source.composed_bit_map
            gamma = norm.logical_inputs[_GAMMA_INDEX]
            bits = int(dtype_bytes(gamma.dtype) * _BITS_PER_BYTE)
            if (source.consumer_port.value == "weight" and source.source_kind == "weight_plane"
                    and source.plane_kind == "payload" and source.read_version == 0
                    and isinstance(source.source_id, SafetensorsTensorName)
                    and index.domain_shape == gamma.shape and index.base_offset_bits == 0
                    and index.stride_bits == (bits,) and index.elem_bits == bits):
                result[replica, producer] = source.source_id
    return result


def _without_runtime_adds(
    nodes: tuple[LogicalOpNode, ...], removed: frozenset[str],
) -> tuple[LogicalOpNode, ...]:
    result = []
    for node in nodes:
        if node.op_id in removed:
            continue
        if node.data_deps and node.data_deps[-1] in removed:
            # The normal weight binder fills the gamma slot. Both data
            # operands, including a carried residual, retain their exact ports.
            node = replace(
                node, data_deps=node.data_deps[:-1], logical_inputs=node.logical_inputs[:-1],
                input_producers=tuple(row for row in node.input_producers if row[0] != _GAMMA_INDEX),
            )
        result.append(node)
    return tuple(result)


def _recompile(
    spine: CanonicalOriginSpine, invocation: CanonicalOriginSpine.Invocation, weights: dict[_NodeKey, SafetensorsTensorName],
) -> tuple[LogicalModelGraph, PhysicalKernelPlan]:
    # The checkpoint weight obligation is retained, as are state transitions
    # and published outputs. Revalidate both the live slice and the ledger.
    def strip_rank(replica: int, nodes: tuple[LogicalOpNode, ...]) -> tuple[LogicalOpNode, ...]:
        removed = frozenset(key for owner, key in weights if owner == replica)
        return _without_runtime_adds(nodes, removed)

    return spine.recompile_model_graph(invocation, strip_rank)


def _replacement(
    add: PhysicalKernelOp, norm: PhysicalKernelOp, prepared: PhysicalKernelOp,
) -> bool:
    if (
        add.abi_binding.device_kernel_expansion != ("Add",) or add.data_deps or add.control_deps
        or add.abi_binding.abi_id != cann_symbols.Adds or len(add.input_ports) != 1 or len(add.inputs) != 1
        or len(add.output_ports) != 1 or len(norm.inputs) != _GAMMA_INDEX + 1
        or len(norm.input_ports) != _GAMMA_INDEX + 1 or norm.abi_binding.device_kernel_expansion != ("AddRmsNorm",)
        or not isinstance(norm.spec, VectorNormKernelSpec) or norm.spec.has_norm_weight_offset
        or not norm.spec.has_residual_add or not norm.spec.has_norm_weight
    ):
        return False
    parameter, gamma = add.input_ports[0], norm.input_ports[_GAMMA_INDEX]
    if (parameter.port_name != "gamma" or not parameter.producer_op_id or parameter.producer_port_name != "weight"
            or parameter.quant_already_materialized or parameter.scale_bytes or parameter.onchip_ub_resident
            or parameter.logical_shape != (norm.spec.width,) or parameter.logical_shape != parameter.physical_shape
            or parameter.dtype not in _ALLOWED or parameter.physical_bytes != norm.spec.width * dtype_bytes(parameter.dtype)
            or gamma != replace(parameter, producer_op_id=add.occurrence_key[-1],
                                producer_port_name=add.output_ports[0].port_name)):
        return False
    # Comparing the entire kernel also protects EPS, residual order, outputs,
    # device implementation, capture, side effects and all non-gamma metadata.
    return prepared == replace(
        norm, data_deps=norm.data_deps[:-1], inputs=(*norm.inputs[:-1], add.inputs[0]),
        input_ports=(*norm.input_ports[:-1], parameter),
    )


def _prove(
    original: PhysicalKernelPlan, updated: PhysicalKernelPlan, weights: dict[_NodeKey, SafetensorsTensorName],
) -> tuple[GammaPreparation, ...]:
    before = {k.occurrence_key: k for _, kernels in original.kernels_by_rank for k in kernels}
    after = {k.occurrence_key: k for _, kernels in updated.kernels_by_rank for k in kernels}
    if after.keys() - before.keys():
        return ()
    result: list[GammaPreparation] = []
    for key, op in after.items():
        baseline = before[key]
        if baseline == op:
            continue
        if not baseline.data_deps:
            return ()
        replica, stage, die, _ = key
        producer = baseline.data_deps[-1]
        shift = before.get((replica, stage, die, producer))
        source = weights.get((replica, producer))
        if source is None or shift is None or not _replacement(shift, baseline, op):
            return ()
        port = shift.input_ports[0]
        result.append(GammaPreparation(
            shift.occurrence_key, key, source, port.dtype, int(dtype_bytes(port.dtype) * _BITS_PER_BYTE),
            port.logical_shape[0], 1.0,
        ))
    if ({p.producer_key for p in result} != before.keys() - after.keys()
            or len(result) != len(before) - len(after)
            or {(p.producer_key[0], p.producer_key[-1]) for p in result} != weights.keys()):
        return ()
    def by_producer(item: GammaPreparation) -> OccurrenceKey:
        return item.producer_key

    return tuple(sorted(result, key=by_producer))


def build_static_gamma_candidate(
    spine: CanonicalOriginSpine, invocation: CanonicalOriginSpine.Invocation,
) -> Slot[StaticGammaCandidate]:
    """Opt in only for model steps with read-only gamma until the next load."""
    if not CanonicalOriginSpine.is_model_step_invocation(invocation):
        return EMPTY_SLOT
    weights = _static_weights(invocation)
    if not weights:
        return EMPTY_SLOT
    original = spine.compile_physical_plan(invocation.program, invocation)
    graph, plan = _recompile(spine, invocation, weights)
    if plan.logical_graph_sha256 != graph.logical_graph_sha256 or not plan.verify_work_conservation().value.is_clean:
        raise ModelingError("static_gamma_candidate_invalid_program")
    preparations = _prove(original, plan, weights)
    if not preparations:
        return EMPTY_SLOT
    return Slot.of(StaticGammaCandidate(graph, plan, preparations))
