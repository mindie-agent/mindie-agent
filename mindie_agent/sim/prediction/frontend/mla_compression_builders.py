# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Emit MLA compressor projection and ring-cache calls."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, Protocol

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.ops import (
    FP4_FORMATS,
    W4A16_DEQUANT_OPS_PER_WEIGHT,
    W4A16_WEIGHT_FORMATS,
    activation_scales,
    compute_dtype_for,
    matrix_output_format,
    packed_weight_bytes,
    packed_weight_format,
    precision_abi_for_gemm,
    weight_block_slot,
    weight_only_contract,
)
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName, ResourceKey, parse_dtype_code
from mindie_agent.sim.ir.domain_types import OpFamilyId, SymbolName
from mindie_agent.sim.ir.leaf_specs import (
    COMPRESSION_PROJECTION_POOL_PASSES,
    CompressionPoolParams,
    int8_dequant_ops_per_output,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole
from mindie_agent.sim.ir.op_contracts import OpQuantContract
from mindie_agent.sim.ir.op_domain_contracts import (
    MatrixEpilogueContract,
    NativeCallDeclaration,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpAttentionContract,
    OpExecutionContract,
    OpLoweringContract,
    OpPointwiseContract,
    OpRecurrentContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    KernelExecutionDeclarations,
    MatrixExecutionDeclaration,
)
from mindie_agent.sim.ir.provenance import OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder, SsaBridgePhase
from mindie_agent.sim.prediction.structure_groups import declare_group, source_reference
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.compute_peak_aliases import canonical_format
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_codec import freeze_json
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mindie_agent.sim.prediction.lowering import BuilderCoordinates
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan, QuantSpec

    class _DeclareRotaryLogical(Protocol):
        def __call__(
            self, *, prefix: str, stage: int, layer: int, requests: tuple[str, ...],
            phase: SsaBridgePhase, dtype: str, name: str, deps: Iterable[str],
            tokens: int, heads: int, head_dim: int, rotary_width: int,
            inverse: bool = ..., vector_cores: int | None = ...,
        ) -> LogicalOpNode: ...

    class _PartialRotaryModule(Protocol):
        declare_logical: _DeclareRotaryLogical

    class _PartialRotarySelection(Protocol):
        @property
        def module(self) -> _PartialRotaryModule: ...

    _CompressorField = str | bool | int | tuple[str, ...] | Mapping[str, str | bool]


_SOURCE_REVISION = "0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb"


SOURCES: tuple[SourceRef, ...] = (
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision=_SOURCE_REVISION,
        relative_path="vllm_ascend/models/deepseek_v4/compressor.py",
        source_sha256="757e21d9e95a1bdc19c42921939830d8ba8d210cea635b7e5a694ce351c7a5ca",
    ),
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision=_SOURCE_REVISION,
        relative_path="vllm_ascend/models/deepseek_v41/compressor.py",
        source_sha256="b5bda1c7a95952a6271effcd7b2af99110a6b75129d9c232df44f842ec1ab5e1",
    ),
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision=_SOURCE_REVISION,
        relative_path="vllm_ascend/ops/triton/compressor/compressor_triton.py",
        source_sha256="3a4dc00693c7350d0da1bf85125f62d5fd25ce440f403d72bce2e7a13d740474",
    ),
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision=_SOURCE_REVISION,
        relative_path="vllm_ascend/attention/dsa_v41.py",
        source_sha256="1da24c133d0fd473e367aea28419dabd7f42d5e90e4a9215c35e787c182cc195",
    ),
)


COMPRESSION_RECIPE = "compressor_bf16_runtime"
COMPRESSION_FP32_RECIPE = "compressor_fp32_runtime"
GATED_RING_COMPRESSOR = "gated_ring"
WEIGHTED_POOL_COMPRESSOR = "weighted_pool"
V4_COMPRESSOR_NATIVE_KIND = cann_symbols.Compressor
V4_COMPRESSOR_NATIVE_OP = "torch.ops._C_ascend.compressor"
KV_SCORE_PAIR_STREAMS = 2
FP32_BYTES = int(dtype_bytes("fp32"))
TRITON_C2_COMPRESSOR_KERNELS: tuple[str, ...] = (
    "ZerosLike",
    "_pool_kernel",
    "_cache_update_kernel",
)
SOURCE: dict[str, str] = source_reference(SOURCES[0].relative_path, "Compressor.forward")
V41_SOURCE: dict[str, str] = source_reference(SOURCES[1].relative_path, "DeepseekV41Compressor.pool_projected")


def _compressor_weight_dtype(model: ModelSpec, recipe: str = COMPRESSION_RECIPE) -> str:
    quant = model.quant.value
    if quant is not None:
        fmt = str(quant.format_for(recipe) or "").strip()
        if fmt:
            return fmt
    if quant is not None:
        cat = quant.for_category(recipe)
        fmt = str(cat.weight_format or "").strip()
        if fmt:
            return fmt
    act = str((model.activation_dtype if model is not None else "") or "").strip()
    if not act:
        raise ModelingError("compressor_weight_dtype_unresolved")
    return act


def _resolve_compressor_kind(plan: LayerPlan | None) -> str:
    kind = str((plan.compressor_kind if plan is not None else "") or "").strip()
    return kind or WEIGHTED_POOL_COMPRESSOR


def _ring_update_rows(
    tokens: int, state_rows: int, tokens_by_view: Sequence[int] | None = None,
) -> int:
    if tokens_by_view is not None:
        if state_rows > 0:
            return sum(min(max(0, int(count)), state_rows) for count in tokens_by_view)
        return sum(max(0, int(count)) for count in tokens_by_view)
    return min(tokens, state_rows) if state_rows > 0 else tokens


def _compressor_implementation(
    *, c2_gated_ring: bool, gated: bool, comp_kind: str, norm_weight_dtype: str,
) -> tuple[dict[str, _CompressorField], dict[str, str]]:
    conditions: dict[str, str | bool] = {
        "scope": "projection_gate_pool_norm_rope_state",
        "cache_store_external": True,
        "gated_pool": gated,
        "norm_parameter_dtype": norm_weight_dtype,
    }
    if c2_gated_ring:
        return (
            {
                "native_kind": "_pool_kernel",
                "compressor_kind": comp_kind,
                "triton_c2_kernels": TRITON_C2_COMPRESSOR_KERNELS,
                "conditions": conditions,
            },
            V41_SOURCE,
        )
    if gated:
        return (
            {
                "native_kind": V4_COMPRESSOR_NATIVE_KIND,
                "native_op": V4_COMPRESSOR_NATIVE_OP,
                "compressor_kind": comp_kind,
                "triton_c2_kernels": (),
                "conditions": conditions,
            },
            SOURCE,
        )
    return (
        {
            "native_kind": "compress_values",
            "compressor_kind": comp_kind,
            "triton_c2_kernels": (),
            "conditions": conditions,
        },
        V41_SOURCE if comp_kind == GATED_RING_COMPRESSOR else SOURCE,
    )


_HIGH_PRECISION_FORMATS = frozenset({"bf16", "bfloat16", "fp16", "float16", "fp32", "float32"})


def _logical_role(phase: SsaBridgePhase) -> LogicalRole:
    if phase == "draft_prefill":
        return "draft"
    if phase == "denoise_step":
        return "denoise"
    return phase


def _quant_dtype_code(raw: str) -> DTypeCode:
    match raw:
        case "fp4":
            return DTypeCode.FP4_E2M1
        case "fp8":
            return DTypeCode.FP8_E4M3
        case "w4a8":
            return DTypeCode.INT4
        case "w8a8":
            return DTypeCode.INT8
        case _:
            return parse_dtype_code(raw)


def resolve_quant_matmul_contracts_logical(
    quant: QuantSpec, category: str, m: int, n: int, k: int, *,
    activation_dtype: str = "", output_dtype: str = "", prequant_dtype: str = "",
    compute_format_override: str = "",
) -> tuple[DTypeCode, DTypeCode, DTypeCode, DTypeCode, OpQuantContract, OpExecutionContract]:
    """Derive typed SSA matmul dtypes, ``OpQuantContract``, and ``OpExecutionContract`` from ``QuantSpec``."""
    resolved = quant.for_category(category)
    w_fmt = packed_weight_format(resolved, category)
    default_compute, default_act = compute_dtype_for(resolved, category)
    act = activation_dtype or default_act
    compute = compute_format_override or default_compute
    eff_prequant = prequant_dtype or resolved.native_format or ""
    out_str = matrix_output_format(resolved, category, activation_dtype=act, output_dtype=output_dtype, prequant=eff_prequant)
    group, scale_fmt, scale_shape, scale_bytes = activation_scales(resolved, act, m, k)
    weight_bytes = packed_weight_bytes(resolved, n, k, category) if m else 0.0
    unit_total = float(resolved.matrix_bytes(n, k, category))
    payload_bytes = (
        Slot.of(weight_bytes * resolved.matrix_payload_bytes(n, k, category) / unit_total)
        if unit_total > 0 else EMPTY_SLOT
    )
    abi = precision_abi_for_gemm(
        resolved, category, activation_dtype=act, output_dtype=out_str, compute_dtype=compute,
        prequant_dtype=eff_prequant,
        act_group=Slot.of(group if scale_bytes > 0 else 0),
        act_scale_format=Slot.of(scale_fmt if scale_bytes > 0 else ""),
        act_scale_bytes=Slot.of(scale_bytes),
    )
    act_dt, w_dt, out_dt, comp_dt = (
        _quant_dtype_code(act), _quant_dtype_code(w_fmt), _quant_dtype_code(out_str), _quant_dtype_code(compute),
    )
    accum_dt = DTypeCode.INT32 if compute in {"int8", "int4"} else DTypeCode.FP32
    q_contract = OpQuantContract(
        linear_method=Slot.of(abi.linear_method),
        precision_abi_signature=Slot.of(abi.abi_signature),
        weight_block=weight_block_slot(abi),
        input_dtype=Slot.of(act_dt), weight_dtype=Slot.of(w_dt),
        output_dtype=Slot.of(out_dt), compute_dtype=Slot.of(comp_dt), accum_dtype=Slot.of(accum_dt),
        weight_format=Slot.of(op_enums.parse_numeric_format(w_fmt)),
        activation_format=Slot.of(act_dt),
        input_format=Slot.of(op_enums.parse_numeric_format(act)),
        output_format=Slot.of(op_enums.parse_numeric_format(out_str)),
        compute_format=Slot.of(op_enums.parse_numeric_format(compute)),
        compute_format_origin=Slot.of("explicit" if compute_format_override else "catalog_default"),
        packed_weight_bytes=Slot.of(int(weight_bytes)),
        weight_payload_bytes=payload_bytes,
    )
    if scale_bytes > 0:
        parsed_scale = Slot.of(op_enums.parse_scale_format(scale_fmt))
        q_contract = replace(
            q_contract, activation_group_size=Slot.of(group),
            activation_scale_format=parsed_scale, scale_format=parsed_scale,
            activation_scale_shape=Slot.of(scale_shape), activation_scale_bytes=Slot.of(scale_bytes),
        )
    if w_fmt not in _HIGH_PRECISION_FORMATS:
        groupwise_dequant = w_fmt in W4A16_WEIGHT_FORMATS and compute not in {"int8", "int4"} and m > 0 and unit_total > 0
        q_contract = replace(
            q_contract,
            weight_scale_format=Slot.of(op_enums.parse_scale_format(resolved.execution_weight_scale_format())),
            weight_scale_bytes=Slot.of(resolved.execution_weight_scale_bytes()),
            dequant=Slot.of(op_enums.parse_dequantization(
                "groupwise_fused" if groupwise_dequant
                else "fused" if w_fmt in FP4_FORMATS | W4A16_WEIGHT_FORMATS else "none"
            )),
        )
        if groupwise_dequant:
            q_contract = replace(
                q_contract, dequant_ops_per_weight=Slot.of(float(W4A16_DEQUANT_OPS_PER_WEIGHT)),
                dequant_weight_elements=Slot.of(float(n * k)),
            )
    if w_fmt in {"int8", "w8a8"} and act == "int8" and group >= k and out_str in _HIGH_PRECISION_FORMATS:
        runtime_meta = resolved.execution_int8_weight_metadata()
        meta_cols = 1 if runtime_meta == "scale_only" else 2
        scale_kind: Literal["scale_only", "scale_offset"] = "scale_only" if meta_cols == 1 else "scale_offset"
        col_width = meta_cols * resolved.execution_weight_scale_bytes()
        col_meta = weight_bytes * col_width / (k + col_width)
        q_contract = replace(
            q_contract, int8_weight_metadata=Slot.of(scale_kind),
            matrix_epilogue=Slot.of(MatrixEpilogueContract(scale_bytes, col_meta, int8_dequant_ops_per_output(out_str))),
        )
    if abi.linear_method in {"w8a16", "w4a16"}:
        q_contract = weight_only_contract(q_contract, abi, n, k)
    execution = OpExecutionContract(
        lowering=OpLoweringContract(
            semantic_family=Slot.of(OpFamilyId("gemm")), matrix_groups=Slot.of(1), program_kind=Slot.of("matmul"),
        ),
        matrix=Slot.of(MatrixExecutionDeclaration(
            b_transposed=Slot.of(abi.linear_method != "w8a16"), matrix_shape=Slot.of((m, n, k)),
            quant_category=Slot.of(ResourceKey(category)),
        )),
    )
    return act_dt, w_dt, out_dt, comp_dt, q_contract, execution


def build_v41_pcp_c2_proj_nodes_logical(
    prefix: str, common: BuilderCoordinates, layer: int, phase: SsaBridgePhase, *,
    deps: str, quant: QuantSpec, proj_tokens: int, hidden: int, expansion: int, width: int, act_dtype: str,
) -> tuple[LogicalOpNode, LogicalOpNode, LogicalOpNode]:
    """Emit pure SSA FP32 cast + values/gates matmul nodes for V4.1 PCP C2 compression."""
    act_dt = parse_dtype_code(canonical_format(act_dtype))
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=common["stage"], requests=common["requests"],
    )
    src_val = ssa.input("x", (proj_tokens, hidden), act_dt, producer=NodeId(deps))
    (cast_val,) = ssa.native_vector(
        ((PortName("x"), src_val),), family=OpFamilyId("cast"),
        output_dtype=Slot.of(DTypeCode.FP32), name="compress_input_cast",
    )
    _, w_dt, out_dt, comp_dt, mm_quant, mm_exec = resolve_quant_matmul_contracts_logical(
        quant, COMPRESSION_FP32_RECIPE, proj_tokens, expansion * width, hidden,
        activation_dtype="fp32", output_dtype="fp32", compute_format_override="fp32",
    )
    for name in ("compress_values", "compress_gates"):
        ssa.matmul(
            cast_val, weight_shape=(expansion * width, hidden), transpose_b=True,
            output_dtype=Slot.of(out_dt), weight_dtype=Slot.of(w_dt), compute_dtype=Slot.of(comp_dt), name=name,
        )
    cast_n, vals_n, gates_n = ssa.emit_logical_nodes()
    cast_n = replace(
        cast_n,
        quant=OpQuantContract(
            input_format=Slot.of(op_enums.parse_numeric_format(act_dtype)), input_dtype=Slot.of(act_dt),
            output_format=Slot.of(DTypeCode.FP32), output_dtype=Slot.of(DTypeCode.FP32),
        ),
        execution=OpExecutionContract(lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("cast")))),
    )
    return cast_n, replace(vals_n, quant=mm_quant, execution=mm_exec), replace(gates_n, quant=mm_quant, execution=mm_exec)


def build_v41_pcp_c2_pool_node_logical(
    prefix: str, common: BuilderCoordinates, layer: int, phase: SsaBridgePhase, *,
    pool_deps: tuple[str, ...], valid: int, width: int, expansion: int, ratio: int, local_comp_rows: int, act_dtype: str,
) -> LogicalOpNode:
    """Emit pure SSA ``_pool_kernel`` node for V4.1 PCP C2 compression."""
    act_dt = parse_dtype_code(canonical_format(act_dtype))
    pool = CompressionPoolParams(local_comp_rows, ratio, width, expansion, valid)
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=common["stage"], requests=common["requests"],
    )
    vals_in = ssa.input("values", (valid, expansion * width), DTypeCode.FP32, producer=NodeId(pool_deps[0]))
    gates_in = ssa.input("gates", (valid, expansion * width), DTypeCode.FP32, producer=NodeId(pool_deps[1]))
    ssa.native_vector(
        ((PortName("values"), vals_in), (PortName("gates"), gates_in)),
        family=OpFamilyId("elementwise"), output_dtype=Slot.of(act_dt),
        native_call=Slot.of(NativeCallDeclaration(outputs=(
            TensorGeometry(PortName("output"), Slot.of(act_dt), Slot.of((valid, width))),
        ))),
        extra_deps=tuple(NodeId(dep) for dep in pool_deps[2:]), name="compress_pool",
    )
    (node,) = ssa.emit_logical_nodes()
    fmt = Slot.of(op_enums.parse_numeric_format(act_dtype))
    return replace(
        node, data_deps=pool_deps,
        quant=OpQuantContract(input_format=fmt, output_format=fmt, state_dtype=Slot.of(DTypeCode.FP32)),
        execution=OpExecutionContract(
            attention=OpAttentionContract(valid_store_rows=Slot.of(local_comp_rows), compress_ratio=Slot.of(ratio)),
            kernels=Slot.of(KernelExecutionDeclarations(compression_pool=Slot.of(pool))),
            token_work=OpTokenWorkContract(token_aligned_rows=Slot.of(valid)),
            lowering=OpLoweringContract(
                semantic_family=Slot.of(OpFamilyId("elementwise")),
                kernel=Slot.of(SymbolName("_pool_kernel")),
                native_kinds=(SymbolName("ZerosLike"), SymbolName("_pool_kernel")),
            ),
        ),
    )


def build_compress_rotary_logical(
    prefix: str, common: BuilderCoordinates, layer: int, phase: SsaBridgePhase, *,
    dep: str, rotary_rows: int, width: int, act_dtype: str,
) -> LogicalOpNode:
    """Emit pure SSA ``compress_rotary`` node for V4.1 PCP long-cache compression."""
    act_dt = parse_dtype_code(canonical_format(act_dtype))
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=common["stage"], requests=common["requests"],
    )
    ssa.native_vector(
        ((PortName("x"), ssa.input("x", (rotary_rows, width), act_dt, producer=NodeId(dep))),),
        family=OpFamilyId("rotary"), output_dtype=Slot.of(act_dt),
        output_layout=Slot.of(TensorLayout.contiguous((rotary_rows, width))), name="compress_rotary",
    )
    (node,) = ssa.emit_logical_nodes()
    fmt = Slot.of(op_enums.parse_numeric_format(act_dtype))
    return replace(
        node, quant=replace(node.quant, input_format=fmt, output_format=fmt),
        execution=OpExecutionContract(lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("rotary")))),
    )


def build_compressor_nodes_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: SsaBridgePhase,
    quant: QuantSpec, name: str, source: str, tokens: int, padded_tokens: int,
    valid_rows: int, width: int, plan: LayerPlan, model: ModelSpec,
    fused: bool = False, arch: str = "A5", tokens_by_view: Sequence[int] | None = None,
    shipping_available: Callable[[str, str], bool] | None = None,
    emit_rotary: bool = True,
) -> tuple[tuple[LogicalOpNode, ...], str, str, tuple[str, ...]]:
    """Build the pure SSA ``LogicalOpNode`` sequence for MLA compression."""
    expansion, hidden = plan.compressor_width, model.hidden_size
    gated = plan.compress_ratio > 1
    do_rope = plan.mla_do_rope
    comp_kind = _resolve_compressor_kind(plan)
    c2_gated_ring = gated and comp_kind == GATED_RING_COMPRESSOR
    if fused:
        arch_norm = str(arch or "").strip().upper()
        if (arch_norm not in {"A2", "A3", "A5"} or shipping_available is None
                or not shipping_available(V4_COMPRESSOR_NATIVE_KIND, arch_norm)):
            raise ModelingError(f"compressor_fused_abi_unavailable:{V4_COMPRESSOR_NATIVE_KIND}:{arch_norm or 'unknown'}")
    act_dtype = str((model.activation_dtype if model is not None else "") or "").strip()
    if not act_dtype:
        raise ModelingError("compressor_activation_dtype_unresolved")
    act_dt = parse_dtype_code(act_dtype)
    proj_category = COMPRESSION_FP32_RECIPE if c2_gated_ring else COMPRESSION_RECIPE
    proj_tokens = tokens if comp_kind == GATED_RING_COMPRESSOR else padded_tokens
    ssa = LogicalGraphBuilder(
        prefix=prefix, layer_idx=layer, role=_logical_role(phase), stage=stage, requests=requests,
    )
    src_val = ssa.input("x", (proj_tokens, hidden), act_dt, producer=NodeId(source))
    proj_in = src_val
    entries: list[str] = []
    node_patches: dict[str, tuple[OpQuantContract | None, OpExecutionContract | None, OpaqueProvenance | None, tuple[str, ...] | None]] = {}
    if c2_gated_ring:
        (proj_in,) = ssa.native_vector(
            ((PortName("x"), src_val),), family=OpFamilyId("cast"),
            output_dtype=Slot.of(DTypeCode.FP32), name=name + "_input_cast",
        )
        entries.append(proj_in.producer)
        node_patches[proj_in.producer] = (
            OpQuantContract(
                input_dtype=Slot.of(act_dt), output_dtype=Slot.of(DTypeCode.FP32),
                input_format=Slot.of(op_enums.parse_numeric_format(act_dtype)), output_format=Slot.of(DTypeCode.FP32),
            ),
            OpExecutionContract(lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("cast")))),
            None, None,
        )
    mm_act_dt, mm_w_dt, mm_out_dt, mm_comp_dt, mm_quant, mm_exec = resolve_quant_matmul_contracts_logical(
        quant, proj_category, proj_tokens, expansion * width, hidden,
        activation_dtype="fp32" if c2_gated_ring else "",
        output_dtype="fp32" if c2_gated_ring else "",
        compute_format_override="fp32" if c2_gated_ring else "",
    )
    mm_in = proj_in if proj_in.dtype == mm_act_dt else ssa.input(
        "x", (proj_tokens, hidden), mm_act_dt, producer=NodeId(proj_in.producer),
    )

    def _emit_proj(suffix: str) -> tuple[str, TensorValue]:
        out = ssa.matmul(
            mm_in, weight_shape=(expansion * width, hidden), transpose_b=True,
            output_dtype=Slot.of(mm_out_dt), weight_dtype=Slot.of(mm_w_dt), compute_dtype=Slot.of(mm_comp_dt),
            name=name + suffix,
        )
        node_patches[out.producer] = (mm_quant, mm_exec, None, None)
        return out.producer, out

    proj_id, proj_val = _emit_proj("_values")
    if not c2_gated_ring:
        entries.append(proj_id)
    pool_val = proj_val
    ring_id: str | None = None
    if gated:
        gates_id, gates_val = _emit_proj("_gates")
        if not c2_gated_ring:
            entries.append(gates_id)
        state_rows = _ring_update_rows(tokens, plan.compressor_state_rows, tokens_by_view)
        state_bytes = state_rows * KV_SCORE_PAIR_STREAMS * expansion * width * FP32_BYTES
        if c2_gated_ring:
            completed_rows = max(0, int(valid_rows))
            pool = CompressionPoolParams(completed_rows, plan.compress_ratio, width, expansion, tokens)
            (pool_val,) = ssa.native_vector(
                ((PortName("values"), proj_val), (PortName("gates"), gates_val)),
                family=OpFamilyId("elementwise"), output_dtype=Slot.of(act_dt),
                native_call=Slot.of(NativeCallDeclaration(outputs=(
                    TensorGeometry(PortName("output"), Slot.of(act_dt), Slot.of((tokens, width))),
                ))),
                name=name + "_pool",
            )
            node_patches[pool_val.producer] = (
                OpQuantContract(
                    input_format=Slot.of(op_enums.parse_numeric_format(act_dtype)),
                    output_format=Slot.of(op_enums.parse_numeric_format(act_dtype)),
                    state_dtype=Slot.of(DTypeCode.FP32),
                ),
                OpExecutionContract(
                    attention=OpAttentionContract(valid_store_rows=Slot.of(completed_rows), compress_ratio=Slot.of(plan.compress_ratio)),
                    kernels=Slot.of(KernelExecutionDeclarations(compression_pool=Slot.of(pool))),
                    lowering=OpLoweringContract(
                        semantic_family=Slot.of(OpFamilyId("elementwise")),
                        native_kinds=(SymbolName("ZerosLike"), SymbolName("_pool_kernel")),
                        kernel=Slot.of(SymbolName("_pool_kernel")),
                    ),
                    token_work=OpTokenWorkContract(token_aligned_rows=Slot.of(tokens)),
                ),
                None, None,
            )
            ring_shape = (state_rows, KV_SCORE_PAIR_STREAMS * expansion * width)
            (ring_val,) = ssa.native_vector(
                ((PortName("values"), proj_val), (PortName("gates"), gates_val), (PortName("pooled"), pool_val)),
                family=OpFamilyId("cache_store"), output_dtype=Slot.of(DTypeCode.FP32),
                native_call=Slot.of(NativeCallDeclaration(outputs=(
                    TensorGeometry(PortName("output"), Slot.of(DTypeCode.FP32), Slot.of(ring_shape)),
                ))),
                name=name + "_ring_cache_update",
            )
            ring_id = ring_val.producer
            node_patches[ring_id] = (
                OpQuantContract(
                    input_format=Slot.of(DTypeCode.FP32),
                    output_format=Slot.of(DTypeCode.FP32),
                    state_dtype=Slot.of(DTypeCode.FP32),
                ),
                OpExecutionContract(lowering=OpLoweringContract(
                    semantic_family=Slot.of(OpFamilyId("cache_store")),
                    native_kind=Slot.of(SymbolName("_cache_update_kernel")),
                    kernel=Slot.of(SymbolName("_cache_update_kernel")),
                )),
                None, None,
            )
        else:
            (pool_val,) = ssa.native_vector(
                ((PortName("values"), proj_val), (PortName("gates"), gates_val)),
                family=OpFamilyId("elementwise"), output_dtype=Slot.of(act_dt),
                native_call=Slot.of(NativeCallDeclaration(outputs=(
                    TensorGeometry(PortName("output"), Slot.of(act_dt), Slot.of((tokens * expansion * width,))),
                ))),
                name=name + "_pool",
            )
            node_patches[pool_val.producer] = (
                OpQuantContract(
                    input_format=Slot.of(op_enums.parse_numeric_format(act_dtype)),
                    output_format=Slot.of(op_enums.parse_numeric_format(act_dtype)),
                    state_dtype=Slot.of(DTypeCode.FP32),
                ),
                OpExecutionContract(
                    lowering=OpLoweringContract(
                        semantic_family=Slot.of(OpFamilyId("elementwise")),
                        native_kind=Slot.of(SymbolName(V4_COMPRESSOR_NATIVE_KIND)),
                    ),
                    recurrent=OpRecurrentContract(state_write_bytes=Slot.of(float(state_bytes))),
                    kernels=Slot.of(KernelExecutionDeclarations(compression_pool=Slot.of(
                        CompressionPoolParams(tokens, plan.compress_ratio, width, expansion,
                                              projection_passes=Slot.of(COMPRESSION_PROJECTION_POOL_PASSES)),
                    ))),
                ),
                OpaqueProvenance.from_diagnostic("ape_dtype", "fp32"), None,
            )
    norm_rows = tokens if c2_gated_ring else valid_rows
    norm_weight_dtype = "fp32" if (gated and not c2_gated_ring) else plan.compressor_norm_dtype
    norm_in = ssa.input("x", (norm_rows, width), act_dt, producer=NodeId(pool_val.producer))
    (norm_val,) = ssa.native_vector(
        ((PortName("x"), norm_in),), family=OpFamilyId("rmsnorm"), output_dtype=Slot.of(act_dt),
        native_call=Slot.of(NativeCallDeclaration(outputs=(
            TensorGeometry(PortName("norm"), Slot.of(act_dt), Slot.of((norm_rows, width))),
        ))),
        name=name + "_norm",
    )
    norm_deps = (pool_val.producer, ring_id) if ring_id is not None else (pool_val.producer,)
    node_patches[norm_val.producer] = (
        OpQuantContract(
            input_format=Slot.of(op_enums.parse_numeric_format(act_dtype)),
            output_format=Slot.of(op_enums.parse_numeric_format(act_dtype)),
            norm_weight_dtype=Slot.of(DTypeCode(norm_weight_dtype)),
        ),
        OpExecutionContract(
            lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("rmsnorm"))),
            pointwise=OpPointwiseContract(
                norm_type=Slot.of("rmsnorm"), reduction_width=Slot.of(width),
                norm_has_weight=Slot.of(True), norm_eps=Slot.of(model.norm_eps),
            ),
        ),
        None, norm_deps,
    )
    rotated_id = norm_val.producer
    if emit_rotary and do_rope and not (fused and comp_kind == WEIGHTED_POOL_COMPRESSOR):
        rotary_rows = tokens if c2_gated_ring else valid_rows
        (rot_val,) = ssa.native_vector(
            ((PortName("x"), norm_val),), family=OpFamilyId("rotary"), output_dtype=Slot.of(act_dt),
            output_layout=Slot.of(TensorLayout.contiguous((rotary_rows, width))), name=name + "_rotary",
        )
        rotated_id = rot_val.producer
        node_patches[rotated_id] = (
            OpQuantContract(
                input_format=Slot.of(op_enums.parse_numeric_format(act_dtype)),
                output_format=Slot.of(op_enums.parse_numeric_format(act_dtype)),
            ),
            OpExecutionContract(lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("rotary")))),
            None, None,
        )
    emitted: list[LogicalOpNode] = []
    for node in ssa.emit_logical_nodes():
        patch = node_patches.get(node.op_id)
        if patch is not None:
            p_quant, p_exec, p_prov, p_deps = patch
            node = replace(
                node,
                quant=p_quant if p_quant is not None else node.quant,
                execution=p_exec if p_exec is not None else node.execution,
                provenance=p_prov if p_prov is not None else node.provenance,
                data_deps=p_deps if p_deps is not None else node.data_deps,
            )
        emitted.append(node)
    return tuple(emitted), norm_val.producer, rotated_id, tuple(entries)


def compressor_logical(
    *, prefix: str, stage: int, layer: int, requests: tuple[str, ...], phase: SsaBridgePhase,
    quant: QuantSpec, name: str, source: str, tokens: int, padded_tokens: int,
    valid_rows: int, width: int, plan: LayerPlan, model: ModelSpec,
    fused: bool = False, arch: str = "A5", tokens_by_view: Sequence[int] | None = None,
    shipping_available: Callable[[str, str], bool] | None = None,
    partial_rotary: _PartialRotarySelection | None = None,
) -> tuple[tuple[LogicalOpNode, ...], str, str]:
    """Build complete pure SSA MLA compressor nodes with optional partial rotary and structure group."""
    comp_kind = _resolve_compressor_kind(plan)
    gated = plan.compress_ratio > 1
    c2_gated_ring = gated and comp_kind == GATED_RING_COMPRESSOR
    act_dtype = str((model.activation_dtype if model is not None else "") or "").strip()
    use_partial_rotary = (
        plan.mla_do_rope and not (fused and comp_kind == WEIGHTED_POOL_COMPRESSOR)
        and partial_rotary is not None and act_dtype == "bf16"
    )
    base_nodes, normalized, rotated, entries = build_compressor_nodes_logical(
        prefix=prefix, stage=stage, layer=layer, requests=requests, phase=phase, quant=quant,
        name=name, source=source, tokens=tokens, padded_tokens=padded_tokens,
        valid_rows=valid_rows, width=width, plan=plan, model=model, fused=fused, arch=arch,
        tokens_by_view=tokens_by_view, shipping_available=shipping_available,
        emit_rotary=not use_partial_rotary,
    )
    nodes = list(base_nodes)
    if use_partial_rotary and partial_rotary is not None:
        rotary_rows = tokens if c2_gated_ring else valid_rows
        declare_rotary: _DeclareRotaryLogical = partial_rotary.module.declare_logical
        rot_node = declare_rotary(
            prefix=prefix, stage=stage, layer=layer, requests=requests, phase=phase,
            dtype=act_dtype, name=name + "_rotary", deps=(normalized,),
            tokens=rotary_rows, heads=1, head_dim=width, rotary_width=plan.qk_rope_head_dim,
        )
        nodes.append(rot_node)
        rotated = rot_node.op_id
    proj_category = COMPRESSION_FP32_RECIPE if c2_gated_ring else COMPRESSION_RECIPE
    norm_weight_dtype = "fp32" if (gated and not c2_gated_ring) else plan.compressor_norm_dtype
    members = tuple(dict.fromkeys((*(n.op_id for n in nodes), rotated), False))
    weight_dtype = _compressor_weight_dtype(model, proj_category)
    implementation, group_source = _compressor_implementation(
        c2_gated_ring=c2_gated_ring, gated=gated,
        comp_kind=comp_kind, norm_weight_dtype=norm_weight_dtype,
    )
    view: dict[str, _CompressorField] = {
        "tokens": tokens, "hidden": model.hidden_size, "width": width,
        "coff": plan.compressor_width, "ratio": plan.compress_ratio,
        "compressor_kind": comp_kind, "output_valid_rows": valid_rows,
        "rope_width": plan.qk_rope_head_dim, "dtype": act_dtype,
        "weight_dtype": weight_dtype, "norm_dtype": norm_weight_dtype,
        "state_dtype": "fp32", "ape_dtype": "fp32",
        "has_ape": gated and not c2_gated_ring, "rope_dtype": "fp32", "gated_pool": gated,
    }
    declare_group(
        nodes, key=prefix + "." + name + "or", role="compressor",
        family="compressed_attention", members=members,
        entries=entries, anchor=rotated, view=freeze_json(project_json(view)),
        implementation=freeze_json(project_json(implementation)),
        source=freeze_json(project_json(group_source)),
        coverage={"kind": "complete_subgraph",
                  "limitations": ["native_output_capacity_not_equal_valid_completed_rows",
                                  "native_dispatch_and_scalar_flags_not_observed"]},
        native_fusion_eligible=fused and gated and comp_kind == WEIGHTED_POOL_COMPRESSOR,
    )
    return tuple(nodes), normalized, rotated
