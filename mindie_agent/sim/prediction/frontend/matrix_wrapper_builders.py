# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build logical matrix wrapper operators."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace
from typing import Literal, Protocol

from mindie_agent.contracts.abi_signatures import lookup_abi_signature
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.domain_types import NodeId, SymbolName
from mindie_agent.sim.ir.feature_plan import CaptureSegmentKey
from mindie_agent.sim.ir.leaf_specs import GroupedMatrixParams
from mindie_agent.sim.ir.op_contracts import OpQuantContract
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeCallDeclaration,
    NativeSelection,
)
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixBackingDeclaration,
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import LinearSemantics
from mindie_agent.sim.ir.provenance import OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.operators import OpSpec

TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"


_WRAPPER_REV = "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb"


_OP_PLUGIN_REV = "48189acf95882e23fae56ea96ceeb89358cb42da"


SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision=_WRAPPER_REV,
        relative_path="vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py",
        source_sha256="f9d03f16ae93fb678da5ff0135848226b585960dc1abe45252719ce7eb29e65a",
    ),
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision=_WRAPPER_REV,
        relative_path="vllm_ascend/models/kimi_k3/kimi_k3.py",
        source_sha256="aa666ec743d3c8cd10d58196be9e05d0606aa4ca89d14a94f327a75c9fd44613",
    ),
    SourceRef(
        repository="Ascend/op-plugin",
        revision=_OP_PLUGIN_REV,
        relative_path="op_plugin/ops/opapi/GroupedMatmulKernelNpuOpApi.cpp",
        source_sha256="a58dd51addfa3511735fcf1f46355a4597f62920cc5d24edc335b59610128fdc",
    ),
    SourceRef(
        repository="Ascend/op-plugin",
        revision=_OP_PLUGIN_REV,
        relative_path="op_plugin/ops/opapi/FillKernelNpuOpApi.cpp",
        source_sha256="a514f43d59b0394ced4dae6af31c7b80b50e2171da2792aa500e6ad5f15683ba",
    ),
)


MX_SCALE_GROUP = 32


MX_SCALE_PAIR_LANES = 2


MX_SCALE_GROUP_PAIR = MX_SCALE_PAIR_LANES * MX_SCALE_GROUP


MX_SCALE_PAIR_ROUNDUP = MX_SCALE_GROUP_PAIR - 1


MX_SCALE_BYTES = int(dtype_bytes("fp8_e8m0"))


GROUP_LIST_DTYPE = "int64"


GROUP_LIST_BYTES = float(dtype_bytes(GROUP_LIST_DTYPE))


GROUP_LIST_FILL_RECIPE = "group_list_fill"


IMPLEMENTATION = "mxfp8_single_group_eager"


MAPPING_DOMAIN = "single_group_dense_wrapper"


_WRAPPER_SOURCE = DeclarationSource(
    name="AscendW8A8MXFP8Dynamic", repository=SOURCES[0].repository,
    revision=SOURCES[0].revision, path=SOURCES[0].relative_path, line=Slot.of(167),
    sha256="51ece928e77420a7f6600e2d87c46e9397a5140b6acee324aa75fdb97266d009",
)
_WRAPPER_EVIDENCE = OpaqueProvenance.from_pairs((
    ("wrapper_image_id", "sha256:883670fcc91cbd75a7070b00501be0ecd81a266b81366a21bf02139d8e6a33e1"),
    ("source_basis", "declared_source_wrapper_not_capture_dispatch_proof"),
    ("caller_path", SOURCES[1].relative_path),
    ("caller_sha256", "be9adc792774f919f443caf483eb2e04e4453617465381f47a482dd4736ec63f"),
))


class _MatrixWrapperOptions(Protocol):
    def text_list(self, key: Literal["projection_recipes"], /) -> tuple[str, ...]: ...


def _domain_issue(op: OpSpec, capture_key: CaptureSegmentKey | None) -> str | None:
    lowering = op.execution.lowering
    quant = op.quant
    if (op.family == "grouped_gemm" or lowering.program_kind.text_or("") != "matmul"
            or lowering.matrix_groups.value_or(1) != 1 or lowering.matrix_mapping_domain.present):
        return "requires_single_dense_matrix"
    if len(op.local_shape) != 3 or min(op.local_shape) <= 0:
        return "requires_positive_M_N_K"
    rows, _, width = op.local_shape
    semantics = next(iter(op.semantics.entries), None)
    if op.execution.pointwise.bias.value_or(False) or (isinstance(semantics, LinearSemantics) and semantics.has_bias):
        return "requires_bias_free_projection"
    if quant.activation_format != Slot.of(DTypeCode.FP8_E4M3) or quant.weight_format.text_or("") != "fp8_e4m3":
        return "requires_mxfp8_operands"
    if quant.output_format.text_or("") not in {"bf16", "fp16"}:
        return "requires_float_output"
    matrix = op.execution.matrix.value_or(MatrixExecutionDeclaration())
    backing = matrix.backing.value_or(MatrixBackingDeclaration())
    if (quant.activation_group_size.value_or(0) != MX_SCALE_GROUP
            or quant.activation_scale_format.text_or("") != "fp8_e8m0"
            or quant.activation_scale_shape.value_or(()) != (
                rows, (width + MX_SCALE_PAIR_ROUNDUP) // MX_SCALE_GROUP_PAIR, MX_SCALE_PAIR_LANES)
            or backing.weight_representation.text_or("") != "fp8_block1x32_fp8_e8m0"):
        return "requires_group32_e8m0_scales"
    if op.execution.token_work.expected_rows.value_or(float(rows)) != rows:
        return "requires_all_recorded_rows_active"
    if capture_key is not None or (op.capture.present and op.capture.value.graph_captured.value_or(False)):
        return "requires_eager_dispatch"
    return None


def _group_list_fill_op(op: OpSpec, rows: int) -> OpSpec:
    """Emit the eager 1-element INT64 device ``torch.full`` group-list producer."""
    fill_signature = lookup_abi_signature(name="InplaceFillScalar")
    if fill_signature is None:
        raise ModelingError("matrix_wrapper_group_list_fill_abi_missing")
    return OpSpec(
        precision_abi=EMPTY_SLOT,
        op_id=f"{op.op_id}.group_list_fill",
        family="tensor_fill",
        phase=op.phase,
        stage=op.stage,
        layer=op.layer,
        requests=op.requests,
        deps=op.deps,
        semantic_shape=(1,),
        local_shape=(1,),
        padded_shape=(1,),
        launch_shape=(1,),
        dtype=GROUP_LIST_DTYPE,
        layout="flat",
        recipe=GROUP_LIST_FILL_RECIPE,
        hbm_bytes=GROUP_LIST_BYTES,
        mte2_bytes=0.0,
        mte3_bytes=GROUP_LIST_BYTES,
        vector_ops=1.0,
        stream=op.stream,
        quant=OpQuantContract(output_format=Slot.of(op_enums.parse_numeric_format(GROUP_LIST_DTYPE))),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                native_kind=Slot.of(SymbolName("Fill")), aclnn_symbol=Slot.of(SymbolName(fill_signature.abi_id)),
                structure_block=op.execution.lowering.structure_block,
                structure_role=op.execution.lowering.structure_role,
                source=Slot.of(_WRAPPER_SOURCE),
            ),
            matrix=Slot.of(MatrixExecutionDeclaration(group_list_values=Slot.of((rows,)))),
        ),
        provenance=_WRAPPER_EVIDENCE,
    )


def _paired_weight_scale_storage(op: OpSpec) -> tuple[float, float, float, tuple[int, ...]]:
    """Resolve paired E8M0 scale shape and the change in backing bytes."""
    _, cols, width = op.local_shape
    scale_pairs = (width + MX_SCALE_PAIR_ROUNDUP) // MX_SCALE_GROUP_PAIR
    paired_shape = (1, scale_pairs, cols, MX_SCALE_PAIR_LANES)
    payload_bytes = float(cols * width)
    operands = op.execution.operands.value_or(OperandExecutionDeclaration())
    checkpoint_packed = (
        float(op.quant.packed_weight_bytes.value) if op.quant.packed_weight_bytes.present
        else operands.weight_bytes.value_or(payload_bytes)
    )
    paired_scale_bytes = float(cols * scale_pairs * MX_SCALE_PAIR_LANES * MX_SCALE_BYTES)
    runtime_packed = payload_bytes + paired_scale_bytes
    return paired_scale_bytes, runtime_packed, runtime_packed - checkpoint_packed, paired_shape


def apply_matrix_wrapper(
    ops: Iterable[OpSpec], implementation: str, options: _MatrixWrapperOptions, runtime: Software, *,
    local_tokens: int | None = None,
    capture_keys: Mapping[str, CaptureSegmentKey] | None = None,
) -> tuple[OpSpec, ...]:
    """Bind explicitly named projection recipes after representation lowering.

    ``projection_recipes`` declares the caller domain, not an inferred model
    name. Typed capture membership, when available, vetoes the eager wrapper.
    The runtime must also explicitly select eager dispatch.
    """
    if implementation != IMPLEMENTATION:
        raise ModelingError("matrix_wrapper_implementation_unsupported:" + implementation)
    selected = options.text_list("projection_recipes")
    if not selected:
        raise ModelingError("matrix_wrapper_requires_projection_recipes")
    recipes = set(selected)
    if recipes - {"latent_projection"}:
        raise ModelingError("matrix_wrapper_source_caller_unsupported:"
                            + ",".join(sorted(recipes - {"latent_projection"})))
    if runtime.graph_mode.lower() not in {"none", "off", "eager", "disabled"}:
        raise ModelingError("matrix_wrapper_requires_explicit_eager_dispatch")
    result, seen = [], set()
    for op in ops:
        if op.recipe not in recipes:
            result.append(op)
            continue
        seen.add(op.recipe)
        lowering = op.execution.lowering
        # Existing source programs own their native call/kernel representation.
        if op.plan_required or lowering.selection.present or lowering.matrix_mapping_domain.text_or("") == MAPPING_DOMAIN:
            result.append(op)
            continue
        issue = _domain_issue(op, capture_keys.get(op.op_id) if capture_keys is not None else None)
        if issue:
            raise ModelingError(f"matrix_wrapper_domain_miss:{op.op_id}:{issue}")
        rows = op.local_shape[0]
        fill_op = _group_list_fill_op(op, rows)
        paired_scale_bytes, runtime_packed, delta, paired_shape = _paired_weight_scale_storage(op)
        # The fill op owns group-list traffic.
        new_mte2 = float(op.mte2_bytes) + delta
        new_hbm = float(op.hbm_bytes) + delta
        if new_mte2 < 0.0 or new_hbm < 0.0:
            raise ModelingError(f"matrix_wrapper_negative_weight_scale_traffic:{op.op_id}")
        selection = NativeSelection(implementation=IMPLEMENTATION, selector_label="explicit_matrix_wrapper", selection_evidence=MAPPING_DOMAIN)
        lowering = replace(
            lowering, matrix_mapping_domain=Slot.of(op_enums.parse_matrix_mapping_domain(MAPPING_DOMAIN)), matrix_weight_bank_groups=Slot.of(1),
            native_implementation=Slot.of(NativeCallDeclaration(
                implementation=Slot.of(IMPLEMENTATION), selection=Slot.of(selection),
                source=Slot.of(_WRAPPER_SOURCE), native_kinds=("GroupedMatmul",),
            )),
        )
        matrix = replace(
            op.execution.matrix.value_or(MatrixExecutionDeclaration()), group_list_values=Slot.of((rows,)),
            grouped=Slot.of(GroupedMatrixParams(group_rows=(rows,), allocated_rows=rows, group_list=(rows,))),
        )
        operands = replace(
            op.execution.operands.value_or(OperandExecutionDeclaration()),
            group_list_producer=Slot.of(NodeId(fill_op.op_id)), group_list_shape=Slot.of((1,)),
            group_list_dtype=Slot.of(op_enums.parse_numeric_format(GROUP_LIST_DTYPE)), weight_bytes=Slot.of(runtime_packed),
        )
        dependencies = (*op.deps, fill_op.op_id)
        wrapped_op = replace(
            op,
            deps=tuple({dependency: None for dependency in dependencies}),
            mte2_bytes=new_mte2,
            hbm_bytes=new_hbm,
            execution=replace(op.execution, lowering=lowering, matrix=Slot.of(matrix), operands=Slot.of(operands)),
            quant=replace(
                op.quant, packed_weight_bytes=Slot.of(int(runtime_packed)),
                weight_scale_shape=Slot.of(paired_shape), weight_scale_bytes=Slot.of(paired_scale_bytes),
            ),
            provenance=op.provenance.merged(_WRAPPER_EVIDENCE),
        )
        result.extend((fill_op, wrapped_op))
    missing = recipes - seen
    # Idle DP participants have no local dense projections.
    if missing and local_tokens != 0:
        raise ModelingError("matrix_wrapper_projection_recipes_unmatched:" + ",".join(sorted(missing)))
    return tuple(result)
