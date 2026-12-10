# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Declare MLA projection, absorption, and index normalization tensors."""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.checkpoint_reader import (
    lookup_curated_checkpoint,
    resolve_checkpoint_tensor_tag,
)
from mindie_agent.sim.catalog.ops import gemm_op, matrix_output_format, vector_op
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.affine_legalize import AffinePortRealization
from mindie_agent.sim.ir.bindings import DTypeCode, PortName, parse_dtype_code
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.op_contracts import EMPTY_OP_PORT_CONTRACT, OpPortContract, OpQuantContract
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeCallDeclaration,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpPointwiseContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
    PortByteCount,
)
from mindie_agent.sim.ir.op_semantics import ActivationScalarSpec, NormPointwiseSemantics
from mindie_agent.sim.ir.provenance import OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.prediction.lowering import Builder
from mindie_agent.sim.prediction.ssa_builder import MatmulParams, infer_outputs
from mindie_agent.sim.schema.common import dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_codec import declared_field
from mindie_agent.sim.schema.model_types import QuantSpec
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from typing import Protocol

    from mindie_agent.sim.prediction.lowering import BuilderCoordinates
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan
    from mindie_agent.sim.schema.operators import OpSpec
    from mindie_agent.sim.schema.workload import RequestView

    class _AbsorptionBuilder(Protocol):
        prefix: str
        model: ModelSpec
        plan: LayerPlan
        common: BuilderCoordinates

        @property
        def quant(self) -> QuantSpec: ...

        def add(self, op: OpSpec, /) -> str: ...

    class _NormalizationBuilder(Protocol):
        model: ModelSpec
        prefix: str
        common: BuilderCoordinates

        def add(self, op: OpSpec, /) -> str: ...


class _MlaBuilder(Builder):
    """Give MLA's shared lowering builder a concrete placement and method contract."""

    prefix: str
    model: ModelSpec
    plan: LayerPlan
    effective_l2_bytes: float

    def __init__(
        self, prefix: str, plan: LayerPlan, stage: int, views: Sequence[RequestView],
        model: ModelSpec, mode: str,
    ) -> None:
        self.prefix = prefix
        self.plan = plan
        self.model = model
        self.placement: BuilderCoordinates = {
            "stage": stage, "layer": plan.index,
            "requests": tuple(view.request_id for view in views), "phase": mode,
        }
        self.common: BuilderCoordinates = {
            "stage": stage, "layer": plan.index, "requests": self.placement["requests"], "phase": mode,
        }
        self.ops: list[OpSpec] = []

    if TYPE_CHECKING:
        quant: QuantSpec

    def add(self, op: OpSpec, /) -> str:
        self.ops.append(op)
        return op.op_id


class _MlaPlacementContext:
    def __init__(self, builder: _MlaBuilder) -> None:
        self.prefix = builder.prefix
        self.model = builder.model
        self.plan = builder.plan
        self.ops = builder.ops
        self.common = builder.placement
        self.add = builder.add
        self._builder = builder

    @property
    def quant(self) -> QuantSpec:
        return self._builder.quant


_CALLER_ASCEND_CALLER_UPSTREAM = SourceRef('vllm-project/vllm-ascend', '', '', '')


_CALLER_ATTENTION_DSA_V41_PY = SourceRef('', '', 'vllm_ascend/attention/dsa_v41.py', '')


_CALLER_ATTENTION_SFA_V1_PY = SourceRef('', '', 'vllm_ascend/attention/sfa_v1.py', '')


_CALLER_MODELS_DEEPSEEK_V41_INDEXER_PY = SourceRef('', '', 'vllm_ascend/models/deepseek_v41/indexer.py', '')


_CALLER_OPS_LAYERNORM_PY = SourceRef('', '', 'vllm_ascend/ops/layernorm.py', '')


LAYER_NORM_SOURCE: JsonObject = {
    "repository": _CALLER_ASCEND_CALLER_UPSTREAM.repository,
    "revision": "405617bae227fe5b097ff163efaa60bb7f22c698",
    "relative_path": _CALLER_OPS_LAYERNORM_PY.relative_path,
    "source_sha256": "5d23daa6eba43ddcefcb7ef79a1a2894e3d38a90d9c02ddfe9120f88e8ef745d",
    "symbol": "LayerNorm.forward",
    "scope": "independent_source_semantics; not_capture_binary_identity",
}


BATCHED_MATRIX_SOURCE = {
    "repository": _CALLER_ASCEND_CALLER_UPSTREAM.repository,
    "revision": "405617bae227fe5b097ff163efaa60bb7f22c698",
    "relative_path": _CALLER_ATTENTION_SFA_V1_PY.relative_path,
    "source_sha256": "058aeb723a4ef3cdb0e07a5fc0180ec53f8227f62d98710144ecffb9cc66678f",
    "symbol": "_q_proj_and_k_up_proj/_v_up_proj",
    "scope": "independent_source_semantics; not_capture_binary_identity",
}


GROUPED_OUTPUT_SOURCE = {
    "repository": _CALLER_ASCEND_CALLER_UPSTREAM.repository,
    "revision": "405617bae227fe5b097ff163efaa60bb7f22c698",
    "relative_path": _CALLER_ATTENTION_DSA_V41_PY.relative_path,
    "source_sha256": "1da24c133d0fd473e367aea28419dabd7f42d5e90e4a9215c35e787c182cc195",
    "symbol": "npu_transpose_batchmatmul",
    "scope": "independent_source_semantics; not_capture_binary_identity",
}


RMS_NORM_SOURCE: JsonObject = {
    "repository": _CALLER_ASCEND_CALLER_UPSTREAM.repository,
    "revision": "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
    "relative_path": _CALLER_MODELS_DEEPSEEK_V41_INDEXER_PY.relative_path,
    "source_sha256": "45ec4290a41c25497d3cadfdb40c7466b5a40ae467a76200d82d4fa34b15fa02",
    "symbol": "DeepseekV41Indexer.k_norm",
    "scope": "independent_source_semantics; not_capture_binary_identity",
}


def _batched_matrix_shapes(
    tokens: int, heads: int, input_width: int, output_width: int,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    input_dims = (tokens, heads, input_width)
    input_value = TensorValue("", DTypeCode.BF16, TensorLayout.contiguous(input_dims))
    (inferred,) = infer_outputs((input_value,), MatmulParams((output_width, input_width)))
    out_dims = inferred.shape
    return input_dims, (out_dims[0], out_dims[1], out_dims[2])


def _batched_matrix_ports(
    tokens: int, heads: int, input_width: int, output_width: int, *,
    output_dtype: Slot[DTypeCode] = EMPTY_SLOT,
    output_layout: Slot[TensorLayoutDeclaration] = EMPTY_SLOT,
) -> OpPortContract:
    input_dims, output_dims = _batched_matrix_shapes(tokens, heads, input_width, output_width)
    return OpPortContract(
        output_layout=output_layout,
        tensor_inputs=(
            TensorGeometry(PortName("input"), shape=Slot.of(input_dims)),
            TensorGeometry(PortName("weight"), shape=Slot.of((heads, input_width, output_width))),
        ),
        tensor_outputs=(
            TensorGeometry(PortName("output"), dtype=output_dtype, shape=Slot.of(output_dims), layout=output_layout),
        ),
    )


def batched_matrix_metadata(
    *, tokens: int, heads: int, input_width: int, output_width: int, role: str,
) -> OpExecutionContract:
    source = GROUPED_OUTPUT_SOURCE if role == "grouped_output" else BATCHED_MATRIX_SOURCE
    input_dims, output_dims = _batched_matrix_shapes(tokens, heads, input_width, output_width)
    weight_port = TensorGeometry(PortName("weight"), shape=Slot.of((heads, input_width, output_width)))
    return OpExecutionContract(
        matrix=Slot.of(MatrixExecutionDeclaration(
            matrix_shape=Slot.of((heads, tokens, output_width, input_width)),
            matrix_input_capacity_shape=Slot.of(input_dims), matrix_output_capacity_shape=Slot.of(output_dims),
        )),
        lowering=OpLoweringContract(
            matrix_groups=Slot.of(heads),
            native_implementation=Slot.of(NativeCallDeclaration(
                implementation=Slot.of("TransposeBatchMatMul"), inputs=(weight_port,),
            )),
            native_source=Slot.of(DeclarationSource(
                "transpose_batchmatmul", repository=source["repository"], revision=source["revision"],
                path=source["relative_path"], sha256=source["source_sha256"], symbol=source["symbol"],
            )),
        ),
    )


def absorption_matrix(
    builder: _AbsorptionBuilder, name: str, deps: Iterable[str], *, tokens: int, heads: int,
    input_width: int, output_width: int, role: str, ports: OpPortContract | None = None,
    execution: OpExecutionContract | None = None,
    output_layout: Slot[TensorLayoutDeclaration] = EMPTY_SLOT,
) -> str:
    """Use the checkpoint's dense KV-B slice when the descriptor declares FLOAT."""
    model = builder.model
    quant = builder.quant
    source = OpaqueProvenance()
    repo_id = declared_field(model.metadata, "checkpoint_repo_id").value_or("")
    if isinstance(repo_id, str) and repo_id and (checkpoint := lookup_curated_checkpoint(repo_id)).present:
        tensor = f"model.layers.{builder.plan.index}.self_attn.kv_b_proj.weight"
        if resolve_checkpoint_tensor_tag(checkpoint.value, tensor).value_or("") == "FLOAT":
            dtype = checkpoint.value.native_float_dtype
            quant = QuantSpec(name=dtype, weight_format=dtype,
                              activation_format=dtype, native_format=dtype)
            source = OpaqueProvenance.from_pairs((
                ("checkpoint_weight", tensor), ("checkpoint_weight_tag", "FLOAT"),
                ("weight_preparation_scope", "model_load"),
            ))
    base = batched_matrix_metadata(
        tokens=tokens, heads=heads, input_width=input_width, output_width=output_width, role=role,
    )
    if execution is not None:
        base = replace(base, attention=execution.attention, operands=execution.operands)
    out_code = parse_dtype_code(
        matrix_output_format(quant, "mla_absorb", prequant=quant.native_format or ""),
    )
    return builder.add(gemm_op(
        op_id=builder.prefix + "." + name, deps=tuple(deps),
        m=tokens * heads, n=output_width, k=input_width, weight_count=heads,
        quant=quant, category="mla_absorb", recipe=name,
        output_dtype=out_code.value,
        ports=ports or _batched_matrix_ports(
            tokens, heads, input_width, output_width,
            output_dtype=Slot.of(out_code), output_layout=output_layout,
        ),
        execution=base, provenance=source, **builder.common,
    ))


NATIVE_LAYER_NORM_KIND = cann_symbols.LayerNorm


NATIVE_LAYER_NORM_KINDS = ("LayerNormV3",)


NATIVE_LAYER_NORM_OPS = 8


NATIVE_RMS_NORM_KIND = cann_symbols.RmsNorm


NATIVE_RMS_NORM_KINDS = ("RmsNorm",)


NATIVE_RMS_NORM_OPS = 5


FP32_BYTES = int(dtype_bytes("fp32"))


def _index_norm(
    builder: _NormalizationBuilder, source: str, rows: int, width: int, *,
    dtype: str, output_dtype: str, weight_dtype: str, rms: bool, native: bool,
    ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
) -> str:
    gamma = width * int(dtype_bytes(weight_dtype))
    beta = 0 if rms else gamma
    eps = builder.model.norm_eps if rms else 1e-6
    kind = "rmsnorm" if rms else "layernorm"
    symbol = NATIVE_RMS_NORM_KIND if rms else NATIVE_LAYER_NORM_KIND
    names = NATIVE_RMS_NORM_KINDS if rms else NATIVE_LAYER_NORM_KINDS
    source_ref = RMS_NORM_SOURCE if rms else LAYER_NORM_SOURCE
    native_declaration = DeclarationSource(
        symbol, repository=str(source_ref["repository"]), revision=str(source_ref["revision"]),
        path=str(source_ref["relative_path"]), sha256=str(source_ref["source_sha256"]),
        symbol=str(source_ref["symbol"]),
    )
    op = vector_op(
        op_id=builder.prefix + ".index_norm", deps=(source,), elements=rows * width,
        ops_per_element=NATIVE_RMS_NORM_OPS if rms else NATIVE_LAYER_NORM_OPS,
        family=kind, dtype=dtype, recipe="index_norm", shape=Slot.of((rows, width)),
        read_bytes_override=Slot.of(rows * width * dtype_bytes(dtype) + (gamma + beta if rows or not rms else 0)),
        write_bytes_override=Slot.of(rows * width * dtype_bytes(output_dtype)),
        ports=ports,
        quant_contract=OpQuantContract(
            norm_parameter_dtype=Slot.of(DTypeCode(weight_dtype)),
            norm_weight_dtype=Slot.of(DTypeCode(weight_dtype)),
            output_format=Slot.of(op_enums.parse_numeric_format(output_dtype)),
        ),
        execution=OpExecutionContract(
            pointwise=OpPointwiseContract(
                reduction_width=Slot.of(width), norm_has_weight=Slot.of(True), norm_has_bias=Slot.of(not rms),
                norm_eps=Slot.of(eps), norm_gamma_runtime_bytes=Slot.of(float(gamma)),
            ),
            lowering=OpLoweringContract(
                aclnn_symbol=Slot.of(SymbolName(symbol)) if native else EMPTY_SLOT,
                native_kind=Slot.of(SymbolName(symbol)) if native else EMPTY_SLOT,
                native_kinds=tuple(SymbolName(name) for name in names),
                zero_external_casts=Slot.of(native), native_source=Slot.of(native_declaration),
            ),
            operands=Slot.of(OperandExecutionDeclaration(parameter_read_bytes=Slot.of((
                PortByteCount(PortName("gamma"), float(gamma)), PortByteCount(PortName("beta"), float(beta)),
            )))),
        ),
        **builder.common,
    )
    return builder.add(op.with_semantics(NormPointwiseSemantics(
        "rmsnorm" if rms else "layernorm", Slot.of(eps), 0.0, True, not rms, "none", "none",
        EMPTY_SLOT, ActivationScalarSpec("none"), EMPTY_SLOT,
    )))


def index_rms_norm(
    builder: _NormalizationBuilder, *, source: str, rows: int, width: int,
    input_dtype: str | None = None, output_dtype: str | None = None, weight_dtype: str | None = None,
) -> str:
    dtype = input_dtype or builder.model.activation_dtype
    return _index_norm(builder, source, rows, width, dtype=dtype, output_dtype=output_dtype or dtype,
                       weight_dtype=weight_dtype or dtype, rms=True, native=True)


def index_layer_norm(
    builder: _NormalizationBuilder, *, source: str, rows: int, width: int,
    input_dtype: str | None = None, output_dtype: str | None = None, native: bool = True,
    explicit_fp32_wrapper: bool | None = None,
) -> str:
    """Lower native LayerNorm or FP32 LayerNorm with affine input legalization."""
    dtype = input_dtype or builder.model.activation_dtype
    resolved_output = output_dtype or dtype
    use_fp32 = (not native) if explicit_fp32_wrapper is None else explicit_fp32_wrapper
    if not use_fp32:
        ports = (
            OpPortContract(affine_realizations=(AffinePortRealization("output", accepts_strided=False),))
            if rows > 0 else EMPTY_OP_PORT_CONTRACT
        )
        return _index_norm(
            builder, source, rows, width, dtype=dtype, output_dtype=resolved_output,
            weight_dtype="fp32", rms=False, native=True, ports=ports,
        )
    ports = (
        OpPortContract(affine_realizations=(
            AffinePortRealization("output", required_dtype=DTypeCode.FP32, accepts_strided=False),
        ))
        if rows > 0 else EMPTY_OP_PORT_CONTRACT
    )
    return _index_norm(
        builder, source, rows, width, dtype="fp32", output_dtype="fp32",
        weight_dtype="fp32", rms=False, native=False, ports=ports,
    )
