# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Declare MX32 prepared weights and projection occurrences."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, TypeGuard

from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_domain_contracts import MatrixProjectionGeometry, NativeSelection
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixBackingDeclaration,
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.fusion_regions import node_matrix_shape
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.model_types import PreparedKernelHint, PreparedKernelLayerEntry

if TYPE_CHECKING:
    from typing import Protocol

    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model_types import QuantSpec

    class _MatrixSelection(Protocol):
        @property
        def options(self) -> Mapping[str, JsonValue]: ...

MX_SCALE_GROUP = 32
MX_SCALE_GROUP_PAIR = 64
MX_SCALE_PAIR_BYTES = 2
NZ_N_GRANULE = 32

_CALLER_ATTENTION_DSA_V1_PY = SourceRef('', '', 'vllm_ascend/attention/dsa_v1.py', '')


_CALLER_QUANTIZATION_METHODS_W8A8_W8A8_MXFP8_PY = SourceRef('', '', 'vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py', '')


IMPLEMENTATION = "ascend_prepared_mx32_matrix"


_ROLE_RECIPES = (("q_b", "q_b"), ("grouped_output_a", "wo_a"), ("grouped_output_b", "wo_b"))
_ROLE_CATEGORIES: Mapping[str, str] = MappingProxyType({
    "q_b": "mla.q_b",
    "grouped_output_a": "mla.o_a",
    "grouped_output_b": "mla.o_b",
})
_CATEGORY_TO_ROLE: Mapping[str, tuple[str, str]] = MappingProxyType({
    "mla.q_b": ("q_b", "q_b"),
    "mla.o_a": ("grouped_output_a", "wo_a"),
    "mla.o_b": ("grouped_output_b", "wo_b"),
})
_ROLE_SEMANTIC_RECIPE: Mapping[str, str] = MappingProxyType(dict(_ROLE_RECIPES))
_MATRIX_RANK = 3


SOURCE = MappingProxyType({
    "preparation": MappingProxyType({
        "path": _CALLER_QUANTIZATION_METHODS_W8A8_W8A8_MXFP8_PY.relative_path,
        "lines": "493-555",
        "sha256": "9f01afd72f299e3617d4e89059840102fd7df93358f82f372daede7a723aaa16",
        "scope": "retained ds_linear expands checkpoint scales and replaces .data; "
                 "the retained hardcoded128 path does not establish captured32 preparation",
    }),
    "caller": MappingProxyType({"path": _CALLER_ATTENTION_DSA_V1_PY.relative_path, "lines": "1464-1487",
               "sha256": "3fb4e94672e6adb931cb2e2a164201000822fe89250fd3bfd3585ba397acf52e",
               "scope": "dynamic MX quant, strided grouped matmul, BF16 output"}),
    "matrix": MappingProxyType({"path": "samples/matmul/quant_matmul/quant_batch_matmul_mx.py",
               "sha256": "37c9d7f034ae249d2d8fcfe5b310ec6197a6df711736e2ab04ae7e2cdb3ed74e",
               "lines": "1560-1627", "scope": "independent MX scale consumption and Fixpipe GM publication"}),
    "identity": "source_semantics_and_explicit_runtime_representation; not_capture_binary_dispatch",
})


def _is_role_list(roles: tuple[JsonValue, ...]) -> TypeGuard[tuple[str, ...]]:
    return all(isinstance(role, str) for role in roles)


def _roles(selection: _MatrixSelection) -> tuple[str, ...]:
    raw = selection.options.get("projection_recipes", ())
    if not isinstance(raw, (tuple, list, dict, str)):
        raise TypeError(f"'{type(raw).__name__}' object is not iterable")
    roles = tuple(raw)
    if not roles or len(set(roles)) != len(roles) or set(roles).difference(role for role, _ in _ROLE_RECIPES) or not _is_role_list(roles):
        raise ModelingError("prepared_mx32_requires_unique_supported_projection_recipes")
    if selection.options.get("scale_storage") != "replace_checkpoint_scales":
        raise ModelingError("prepared_mx32_requires_explicit_scale_storage_replacement")
    return roles


def runtime_quant(quant: QuantSpec, category: str) -> QuantSpec:
    resolved = quant.for_category(category)
    if (resolved.format_for(category) != "fp8_e4m3"
            or resolved.activation_format != "fp8_e4m3"
            or resolved.activation_group_size != MX_SCALE_GROUP
            or resolved.activation_scale_format != "fp8_e8m0"):
        raise ModelingError("prepared_mx32_requires_e4m3_operands_e8m0_activation_scales")
    return replace(resolved, weight_block=(1, MX_SCALE_GROUP), scale_format="fp8_e8m0", scale_bytes=1)


def prepare_model(model: ModelSpec, runtime: Software, selection: _MatrixSelection) -> ModelSpec:
    del runtime
    roles = _roles(selection)
    from mindie_agent.sim.catalog.quant import projection_quant
    layer_entries: list[PreparedKernelLayerEntry] = []
    layer_indices: list[int] = []
    for plan in model.layer_plans:
        if plan.attention != "mla":
            continue
        supported = [r for r in roles if (r == "q_b" and plan.q_lora_rank)
                     or (r != "q_b" and plan.o_groups > 0)]
        for role in supported:
            runtime_quant(projection_quant(model.quant.value, plan), _ROLE_CATEGORIES[role])
        layer_indices.append(plan.index)
        layer_entries.append(PreparedKernelLayerEntry(
            layer_index=plan.index,
            matrix_names=tuple(recipe for role, recipe in _ROLE_RECIPES if role in supported),
        ))
    hint = PreparedKernelHint(
        implementation=IMPLEMENTATION,
        layer_indices=tuple(sorted(set(layer_indices))),
        layers=tuple(layer_entries),
        projection_recipes=roles,
        scale_storage="replace_checkpoint_scales",
        preparation_boundary="declared_post_load_residency; preparation_latency_outside_body",
    )
    return replace(model, lowering_hints=replace(model.lowering_hints, prepared_mx32_matrix=Slot.of(hint)))


def _matched_role(node: LogicalOpNode, categories: frozenset[str]) -> tuple[str, str] | None:
    matrix = node.execution.matrix
    if not matrix.present or not matrix.value.quant_category.present:
        return None
    cat = matrix.value.quant_category.value.value
    if cat not in categories:
        return None
    return _CATEGORY_TO_ROLE[cat]


def _prepared_weight_bytes(m: int, n: int, k: int, groups: int) -> tuple[int, int]:
    payload = groups * n * k if m else 0
    scales = groups * n * (k // MX_SCALE_GROUP_PAIR) * MX_SCALE_PAIR_BYTES if m else 0
    return payload, scales


def apply_logical(
    nodes: Sequence[LogicalOpNode], selection: _MatrixSelection, *, local_tokens: int | None = None,
) -> tuple[LogicalOpNode, ...]:
    """Bind prepared MX32 matrix declarations strictly on pure SSA ``LogicalOpNode``s."""
    selected_roles = _roles(selection)
    categories = frozenset(_ROLE_CATEGORIES[role] for role in selected_roles)
    result: list[LogicalOpNode] = []
    seen: set[str] = set()
    for node in nodes:
        matched = _matched_role(node, categories)
        if matched is None:
            result.append(node)
            continue
        role, semantic_name = matched
        seen.add(role)
        lowering, quant = node.execution.lowering, node.quant
        mat_shape = node_matrix_shape(node)
        if (len(mat_shape) != _MATRIX_RANK or lowering.program_kind.text_or("") != "matmul"
                or lowering.selection.present
                or quant.matrix_epilogue.present or node.execution.pointwise.bias.value_or(False)):
            raise ModelingError("prepared_mx32_requires_unbound_bias_free_matrix:" + node.op_id)
        m, n, k = mat_shape
        groups = lowering.matrix_groups.value_or(1)
        if k % MX_SCALE_GROUP_PAIR or n % NZ_N_GRANULE or m % groups:
            raise ModelingError("prepared_mx32_requires_K64_N32_integer_groups:" + node.op_id)
        if (quant.activation_format.value_or(DTypeCode.BF16) != DTypeCode.FP8_E4M3
                or quant.weight_format.text_or("") != "fp8_e4m3"
                or quant.activation_group_size.value_or(0) != MX_SCALE_GROUP
                or quant.activation_scale_format.text_or("") != "fp8_e8m0"
                or quant.output_format.text_or("") != "bf16"):
            raise ModelingError("prepared_mx32_requires_e4m3_mx32_bf16_output:" + node.op_id)
        payload, scales = _prepared_weight_bytes(m, n, k, groups)
        layout = "fp8_block1x32_fp8_e8m0"
        matrix = node.execution.matrix.value_or(MatrixExecutionDeclaration())
        backing = replace(
            matrix.backing.value_or(MatrixBackingDeclaration()),
            weight_representation=Slot.of(op_enums.parse_weight_representation(layout)),
            mx_scale_group=Slot.of(MX_SCALE_GROUP),
        )
        updated = replace(
            node,
            quant=replace(
                quant,
                packed_weight_bytes=Slot.of(payload + scales),
                weight_scale_bytes=Slot.of(float(scales)),
                weight_scale_format=Slot.of(DTypeCode.FP8_E8M0),
            ),
            execution=replace(
                node.execution,
                lowering=replace(
                    lowering,
                    selection=Slot.of(NativeSelection(implementation=IMPLEMENTATION, selector_label="mx_matrix")),
                    prepared_mx32_matrix=Slot.of(MatrixProjectionGeometry(
                        m=Slot.of(m), n=Slot.of(n), k=Slot.of(k), group_size=Slot.of(groups),
                        dtype=Slot.of(DTypeCode("fp8_e4m3")), transpose_b=Slot.of(True),
                    )),
                ),
                matrix=Slot.of(replace(matrix, backing=Slot.of(backing))),
                operands=Slot.of(replace(
                    node.execution.operands.value_or(OperandExecutionDeclaration()),
                    weight_bytes=Slot.of(float(payload + scales)),
                )),
            ),
            provenance=node.provenance.with_entry("source", str(SOURCE)).with_entry("semantic_recipe", semantic_name),
        )
        result.append(updated)
    unmatched = set(selected_roles) - seen
    if unmatched and local_tokens != 0:
        raise ModelingError(
            "prepared_mx32_projection_unmatched:" + ",".join(sorted(_ROLE_SEMANTIC_RECIPE[r] for r in unmatched))
        )
    return tuple(result)
