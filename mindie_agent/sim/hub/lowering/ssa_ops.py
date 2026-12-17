# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Pure-SSA Stage-3 lowering helper routines and ABI constants."""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from math import prod
from typing import Literal

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.catalog.parameter_obligations import native_layer_id
from mindie_agent.sim.hub.abi_resolver import GROUPED_SWIGLU_RECIPE, SwiGluBoundary
from mindie_agent.sim.ir import affine_legalize as _al
from mindie_agent.sim.ir import leaf_specs as _ls
from mindie_agent.sim.ir import op_contracts as _oc
from mindie_agent.sim.ir import op_domain_contracts as _odc
from mindie_agent.sim.ir import op_extended_contracts as _oxc
from mindie_agent.sim.ir import op_semantics as _os
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, OpFamilyId, PortName
from mindie_agent.sim.ir.conservation import BitAffineIndexMap
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.leaf_linkage import ScalePlaneKind
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract as _TPC
from mindie_agent.sim.ir.logical_graph import LogicalOpNode as _Node
from mindie_agent.sim.ir.logical_graph import TensorSpec
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.physical_plan import is_shared_dequant_swiglu
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction import fusion_regions as fr
from mindie_agent.sim.prediction.fusion_regions import node_primary_shape
from mindie_agent.sim.prediction.operators.moe_transport.leaf import project_native_dispatch_ports
from mindie_agent.sim.prediction.ssa_builder import bit_affine_index_map
from mindie_agent.sim.prediction.values.contracts import LoweringValue as _Val
from mindie_agent.sim.prediction.values.typed import typed_value
from mindie_agent.sim.resolve.stack_rules import DEFAULT_STACK_ID, StackPolicyBundle
from mindie_agent.sim.schema.abi import AbiQueryKey, OperandPortSig, SocArch
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.common import ModelingError as _ME
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.scenario_contracts import resolve_layer_geometry
from mindie_agent.sim.schema.stack_contracts import CacheStateABI
from mindie_agent.sim.schema.tensors import TensorLayout

KV_COPY_MIN_ENTRIES = 64
MX32_SCALE_GROUP = 32
MX32_SCALE_PAIR = 64
BITS_PER_BYTE = 8
QSA_FIA_MASK_PREP_NATIVE_KIND = "_prepare_qsa_mask_words_kernel"
QSA_FIA_MASK_SCATTER_NATIVE_KIND = cann_symbols.InplaceScatter
QSA_FIA_MASK_COPY_NATIVE_KIND = "aten.copy_"
KEY_POOL_SYMBOL = "KeyPool"
POOL_KEY_INDEXER_SYMBOL = "PoolKeyIndexer"
PREPARE_NONEMPTY_SYMBOL = "_prepare_nonempty_keypool_inputs_kernel"
_INT32_GATE_OUTPUT = "int32_quant_matmul_without_epilogue"
QLI_V2_OPERANDS = ("q", "k", "w", "q_descale", "k_descale")
QLI_BASE_INPUTS = 3


_DISPATCH_V2 = cann_symbols.MoeDistributeDispatchV2.removeprefix(cann_symbols.CANN_CALL_NAMESPACE)
_DISPATCH_V3 = cann_symbols.MoeDistributeDispatchV3.removeprefix(cann_symbols.CANN_CALL_NAMESPACE)
_COMBINE_V2 = cann_symbols.MoeDistributeCombineV2.removeprefix(cann_symbols.CANN_CALL_NAMESPACE)
_COMBINE_V3 = cann_symbols.MoeDistributeCombineV3.removeprefix(cann_symbols.CANN_CALL_NAMESPACE)
_MC2_NATIVE_KINDS = frozenset({_DISPATCH_V2, _DISPATCH_V3, _COMBINE_V2, _COMBINE_V3})


def bind_mc2_call_logical(query: AbiQueryKey | None, node: _Node, by_id: Mapping[str, _Node], model: ModelSpec, parallel: ParallelSpec,) -> AbiQueryKey | None:
    native_kind = node.execution.lowering.native_kind.map(lambda kind: kind.value).text_or()
    if query is None or native_kind not in _MC2_NATIVE_KINDS:
        return query
    v3 = native_kind in {_DISPATCH_V3, _COMBINE_V3}
    dispatch_kind = _DISPATCH_V3 if v3 else _DISPATCH_V2
    dispatch: _Node | None = node if native_kind == dispatch_kind else None
    if dispatch is None:
        for dep in node.data_deps:
            upstream = by_id.get(dep)
            if upstream is not None and upstream.execution.lowering.native_kind.map(lambda kind: kind.value).text_or() == dispatch_kind:
                dispatch = upstream
                break
    if dispatch is None:
        raise _ME(f"mc2_combine_requires_dispatch_frame:{node.op_id}")
    geom = resolve_layer_geometry(model, parallel, node.layer_idx)
    inputs, outputs, mode = project_native_dispatch_ports(dispatch, geom=geom, world_size=query.world_size, soc_arch=query.soc_arch,)
    expert_ids = inputs[1]
    query = replace(query, top_k=expert_ids.shape[-1], moe_expert_num=geom.num_routed_experts)
    returned = {port.role: port for port in outputs}
    if v3:
        geometries = {g.port.value: g for g in dispatch.ports.tensor_outputs}
        for role in ("assist_info_for_combine", "expert_token_nums", "ep_recv_counts", "expand_scales"):
            tensor = geometries.get(role)
            if tensor is None or not tensor.shape.present or tensor.dtype.value.value != returned[role].dtype:
                raise _ME(f"mc2_dispatch_missing_return_buffer:{dispatch.op_id}:{role}")
            returned[role] = replace(returned[role], shape=tensor.shape.value)
        outputs = tuple(returned[port.role] for port in outputs)
    if dispatch is node:
        return replace(query, operands=inputs, outputs=outputs, dispatch_quant_mode=mode)
    scales = OperandPortSig.create("expert_scales", "fp32", "ND", False, expert_ids.shape, "dense", (), "none", ())
    query = replace(query, operands=(
        replace(query.operands[0], role="expand_x", quant_mode="dense"), expert_ids,
        returned["assist_info_for_combine"], replace(returned["ep_recv_counts"], role="ep_send_counts"), scales,
        *((returned["expand_scales"],) if v3 else ()),
    ), outputs=(replace(query.outputs[0], role="x_out"),))
    return query


def swiglu_boundary_logical(node: _Node) -> Slot[SwiGluBoundary]:
    execution = node.execution
    matrix = execution.matrix.value_or(_oxc.MatrixExecutionDeclaration())
    if is_shared_dequant_swiglu(execution.matrix):
        return Slot.of("shared_dequant")
    if matrix.variant.value_or("dense_gemm") == "grouped_swiglu_quant":
        return Slot.of("grouped_epilogue")
    moe = execution.moe
    if (moe.ffn_category.text_or("") == "shared_expert" and moe.ffn_role.text_or("") == "gate_up" and matrix.matrix_output_contract.text_or("") == _INT32_GATE_OUTPUT):
        return Slot.of("shared_accumulator")
    return EMPTY_SLOT


def shared_gate_inputs_logical(node: _Node, inputs: tuple[_Val, ...],) -> tuple[_Val, ...]:
    scale = typed_value(
        producer="", dtype=node.quant.weight_scale_format.value, shape=node.quant.weight_scale_shape.value,
        output="x2_scale", role="weight", source=f"{node.op_id}:x2_scale", layout_name="ND",
    )
    return (*(value for value in inputs if value.output != "activation_scales"), scale)


def dequant_swiglu_inputs_logical(node: _Node, inputs: tuple[_Val, ...],) -> tuple[_Val, ...]:
    if len(inputs) != 2:
        raise _ME(f"dequant_swiglu_quant_requires_accumulator_and_row_scales:{node.op_id}")
    accumulator, row_scale = inputs
    width = node_primary_shape(node)[-1]
    scale = typed_value(
        producer="", dtype=DTypeCode.FP32, shape=node.quant.weight_scale_shape.value_or((2 * width,)), output="weight_scale", role="weight",
        source=f"{node.op_id}:weight_scale", layout_name="ND", consumer_field="weight_scale",
    )
    return accumulator, scale, row_scale


def shared_swiglu_replay_inputs_logical(node: _Node) -> tuple[_Val, ...]:
    accumulator, row_scale = node.ports.input_bindings.value
    rows, width = node_primary_shape(node)
    return (
        typed_value(producer="", output=accumulator.port.value, dtype="int32", shape=(rows, 2 * width),
                    role="input", layout_name="ND", source=f"{accumulator.producer.value}:{accumulator.port.value}"),
        typed_value(producer="", output=row_scale.port.value, dtype="fp32", shape=(rows,),
                    role="input", layout_name="ND", source=f"{row_scale.producer.value}:{row_scale.port.value}"),
    )


def _build_moe_abi_query(
    *, target_arch: SocArch, stack_or_cann_version: str, sku: str, abi_id: str, act_kind: str, rows: int, latent: int, expert_width: int, local_experts: int,
    in_dt: str, w_dt: str, out_dt: str, in_scale: str, out_scale: str, in_group: tuple[int, ...],) -> AbiQueryKey:
    operands: tuple[OperandPortSig, ...]
    op, situ = OperandPortSig.create, abi_id == "GroupedMatmulSituQuant"
    if situ:
        input_scales = (rows, latent // MX32_SCALE_PAIR, 2)
        weight_scales = (local_experts, 2 * expert_width, latent // MX32_SCALE_PAIR, 2)
        operands = (
            op("x", in_dt, "ND", False, (rows, latent), "mx_fp8", in_group, in_scale, input_scales),
            op("weight", w_dt, "FRACTAL_NZ", False, (local_experts, latent, 2 * expert_width), "mx_fp4", in_group, in_scale, weight_scales),
            op("weight_scale", in_scale, "ND", False, weight_scales, "dense", (), "none", ()),
            op("x_scale", in_scale, "ND", False, input_scales, "dense", (), "none", ()),
            op("group_list", "int64", "ND", False, (local_experts,), "none", (), "none", ()),
        )
    elif abi_id == cann_symbols.GroupedMatmulSwigluQuant:
        w_qmode = "w4a8_int" if w_dt == "int4" else "per_channel_int8"
        ws_dt, ws_qmode = ("uint64", "none") if w_dt == "int4" else ("fp32", "dense")
        operands = (
            op("x", in_dt, "ND", False, (rows, latent), "per_token_int8", in_group, in_scale, (rows,)),
            op("weight", w_dt, "FRACTAL_NZ", False, (latent, 2 * expert_width), w_qmode, (), "fp32", (2 * expert_width,)),
            op("weight_scale", ws_dt, "ND", False, (2 * expert_width,), ws_qmode, (), "none", ()),
            op("x_scale", in_scale, "ND", False, (rows,), "dense", (), "none", ()),
            op("group_list", "int64", "ND", False, (max(1, local_experts),), "none", (), "none", ()),
        )
    else:
        match in_dt:
            case "fp8_e4m3fn":
                x_qmode, w_qmode = "mx_fp8", ("mx_fp4" if w_dt == "fp4_e2m1" else "mx_fp8")
            case "fp4_e2m1":
                x_qmode, w_qmode = "mx_fp4", "mx_fp4"
            case "bf16" | "fp16" | "fp32":
                x_qmode, w_qmode = "dense", "dense"
            case _:
                x_qmode, w_qmode = "per_token_int8", ("w4a8_int" if w_dt == "int4" else "per_channel_int8")
        operands = (
            op("x", in_dt, "ND", False, (rows, latent), x_qmode, in_group, in_scale, () if in_scale == "none" else (rows,)),
            op("w", w_dt, "FRACTAL_NZ", False, (latent, 2 * expert_width), w_qmode, in_group, in_scale, () if in_scale == "none" else (2 * expert_width,)),
        )
    outputs = (
        op("y", out_dt, "ND", False, (rows, expert_width), "dense", (), "none", ()),
        op("y_scale", out_scale, "ND", False, (rows, expert_width // MX32_SCALE_PAIR, 2) if situ else (rows,), "none", (), "none", ()),
    )
    return AbiQueryKey.create(soc_arch=target_arch, sku_id=sku, abi_id=abi_id,
        graph_motif="grouped_matmul_situ_quant" if situ else f"moe_grouped_gate_up_{act_kind}_quant",
        model_scope="target", draft_quant_mode="none", pr_track="shipping", operands=operands, outputs=outputs,
        rank_placement="local", world_size=1, comm_group_id="local", comm_domain_width=1, comm_dtype="none",
        reduction_kind="none", activation_kind="none" if situ else act_kind, activation_params=(),
        has_bias=False, has_active_mask=False, dispatch_quant_mode=0, shared_experts_per_rank=0, top_k=0,
        moe_expert_num=max(1, local_experts), qk_rope_head_dim=0, mla_variant="none", sfa_dcp_active=False,
        pcp_size=1, kv_cache_dtype="none", has_kpool_indexer=False, dcp_size=1, is_act_and_mul=True,
        enabled_stack_passes=frozenset(), stack_or_cann_version=stack_or_cann_version,)


def validate_routed_expert_partition(
    policy: StackPolicyBundle, *, weight_dtype: DTypeCode, activation_dtype: DTypeCode,
    weight_block: tuple[int, int] | tuple[()], intermediate_size_per_partition: int,
) -> None:
    """Apply the stack's weight-loader check before building the routed FFN.

    a28bbccfd, quantization/methods/w4a8/w4a8_mxfp4.py:182-192.
    The routed down projection consumes pairs of 32-channel MX groups.
    RC1 inherits the empty loader check and still runs kernel admission.
    """
    if (
        policy.framework == DEFAULT_STACK_ID and policy.release == "nightly"
        and policy.moe.supports_mxfp_quant
        and weight_dtype == DTypeCode.FP4_E2M1 and activation_dtype == DTypeCode.FP8_E4M3
        and weight_block and weight_block[-1] == MX32_SCALE_GROUP
        and intermediate_size_per_partition % MX32_SCALE_PAIR
    ):
        raise ModelingError(
            f"w4a8_mxfp4_routed_expert_partition:width={intermediate_size_per_partition}:"
            f"group={MX32_SCALE_GROUP}:required_multiple={MX32_SCALE_PAIR}"
        )


def grouped_situ_abi_query(*, sku: str, release: str, rows: int, input_width: int, expert_width: int, experts: int, payload_dtype: str,) -> AbiQueryKey:
    return _build_moe_abi_query(
        target_arch="A5", sku=sku, stack_or_cann_version=release, abi_id="GroupedMatmulSituQuant",
        act_kind="situ", rows=rows, latent=input_width, expert_width=expert_width, local_experts=experts,
        in_dt="fp8_e4m3fn", w_dt="fp4_e2m1", out_dt=payload_dtype,
        in_scale="fp8_e8m0", out_scale="fp8_e8m0", in_group=(MX32_SCALE_GROUP,),
    )


def situ_vector_semantics(
    source: _TPC, payload: _TPC, activation: _os.ActivationScalarSpec, *,
    scales: Slot[_TPC] = EMPTY_SLOT, group_size: int = 0,) -> _os.VectorSemantics:
    rows, width = payload.logical_shape
    shape = (rows, width)
    packed_shape = (rows, 2 * width)
    packed = TensorLayout.contiguous(packed_shape)
    dtype, fp32 = DTypeCode(source.dtype), DTypeCode.FP32
    terms: list[_os.VectorTermBinding] = []
    for index, branch in enumerate(("gate", "up")):
        name = branch if dtype == fp32 else f"{branch}_narrow"
        terms.append(_os.VectorTermBinding(
            name, "indexed_move", "slice", ("packed",), shape, dtype,
            source_index=Slot.of(bit_affine_index_map(packed.narrow(-1, index * width, width), dtype)) if rows else EMPTY_SLOT,))
        if dtype != fp32:
            terms.append(_ls.vector_cast(branch, name, shape, dtype, fp32))
    terms.extend(_ls.situ_terms("gate", "up", shape, activation))
    outputs: tuple[tuple[PortName, _TPC], ...]
    if scales.present:
        terms.append(_ls.vector_cast("situ_narrow", "situ_product", shape, fp32, dtype))
        terms.extend(_ls.mx_quant_terms("situ_narrow", shape, scales.value.logical_shape, DTypeCode(payload.dtype), group_size, input_dtype=dtype))
        outputs = ((PortName("mx_payload"), payload), (PortName("mx_scales"), scales.value))
    elif payload.dtype != fp32:
        terms.append(_ls.vector_cast("situ_output", "situ_product", shape, fp32, DTypeCode(payload.dtype)))
        outputs = ((PortName("situ_output"), payload),)
    else:
        outputs = ((PortName("situ_product"), payload),)
    return _os.VectorSemantics(((PortName("packed"), source),), tuple(terms), outputs, situ=Slot.of(activation))


def _capacity_rows_logical(node: _Node) -> int:
    if node.ports.output_layout.present:
        layout = node.ports.output_layout.value
        for slot in (layout.storage_shape, layout.shape):
            if slot.present and slot.value:
                return int(slot.value[0])
    matrix = node.execution.matrix
    if matrix.present and matrix.value.matrix_output_capacity_shape.present and matrix.value.matrix_output_capacity_shape.value:
        return int(matrix.value.matrix_output_capacity_shape.value[0])
    return 0


def _fused_output_ports(
    gate_ports: _oc.OpPortContract, tail_ports: _oc.OpPortContract, *,
    output_layout: Slot[_odc.TensorLayoutDeclaration], tensor_outputs: tuple[_odc.TensorGeometry, ...],) -> _oc.OpPortContract:
    return replace(fr.strip_legacy_port_shapes(gate_ports), primary_output=tail_ports.primary_output, published_call_output=tail_ports.published_call_output,
        output_layout=output_layout, tensor_outputs=tensor_outputs,)


def grouped_swiglu_candidate_logical(
    gate: _Node, tail: _Node, members: Sequence[_Node], outputs: tuple[_Val, ...],
    matrix: _oxc.MatrixExecutionDeclaration, epilogue: _ls.MxQuantEpilogueParams, scale_plane: ScalePlaneKind, *, clipped_activation: Slot[_os.OpAlgebraicSemantics],
) -> _Node:
    payload, _ = outputs
    execution = fr.fold_fusion_execution_logical(gate, members, implementation=GROUPED_SWIGLU_RECIPE)
    payload_shape, payload_storage = payload.logical_shape, payload.storage_shape
    cap_rows = max(_capacity_rows_logical(gate), _capacity_rows_logical(tail))
    if payload_storage and cap_rows > int(payload_storage[0]):
        payload_storage = (cap_rows, *payload_storage[1:])
    out_layout = (Slot.of(_odc.TensorLayoutDeclaration(shape=Slot.of(payload_shape), storage_shape=Slot.of(payload_storage)))
        if payload_storage != payload.storage_shape or not tail.ports.output_layout.present
        else tail.ports.output_layout)
    fused_outputs = tuple(_odc.TensorGeometry(
            PortName(str(v.output)), Slot.of(v.dtype), Slot.of(v.logical_shape),
            layout=(
                Slot.of(_odc.TensorLayoutDeclaration(shape=Slot.of(v.logical_shape), storage_shape=Slot.of(stor)))
                if (stor := payload_storage if idx == 0 else v.storage_shape) != v.logical_shape
                else EMPTY_SLOT),) for idx, v in enumerate(outputs))
    out_specs = tuple(
        TensorSpec(str(v.output), v.logical_shape, v.dtype, round(v.bytes))
        for v in outputs)
    fused_ports = _fused_output_ports(gate.ports, tail.ports, output_layout=out_layout, tensor_outputs=fused_outputs)
    fused_quant = replace(gate.quant, output_format=tail.quant.output_format, output_dtype=tail.quant.output_dtype)
    if (fused_quant.linear_method == Slot.of("mx_fp8")
            and (fused_quant.weight_layout.text_or("") == "fp8_block1x32_fp8_e8m0"
                 or (fused_quant.weight_format == Slot.of(DTypeCode.FP8_E4M3) and fused_quant.weight_scale_format == Slot.of(DTypeCode.FP8_E8M0)))):
        fused_ports = replace(fused_ports, layout_b=Slot.of("NZ"))
        fused_quant = replace(fused_quant, weight_layout=Slot.of("FRACTAL_NZ"))
    elif (fused_quant.linear_method == Slot.of("w8a8")
          and fused_quant.weight_format == Slot.of(DTypeCode.INT8) and not fused_quant.weight_block.present and fused_quant.matrix_epilogue.present
          and (wsb := fused_quant.weight_scale_bytes.value_or(0.0)) > 0.0):
        scale_bytes = int(dtype_bytes("fp32"))
        col_bytes = fused_quant.matrix_epilogue.value.column_scale_bytes
        scale_delta = col_bytes * (scale_bytes / wsb - 1.0)
        packed = fused_quant.packed_weight_bytes
        fused_ports = replace(fused_ports, layout_b=Slot.of("NZ"))
        fused_quant = replace(
            fused_quant,
            weight_layout=Slot.of("FRACTAL_NZ"),
            weight_scale_format=Slot.of(DTypeCode.FP32),
            weight_scale_bytes=Slot.of(float(scale_bytes)),
            matrix_epilogue=Slot.of(replace(fused_quant.matrix_epilogue.value, column_scale_bytes=col_bytes + scale_delta)),
            packed_weight_bytes=Slot.of(math.ceil(packed.value + scale_delta)) if packed.present else packed,
        )
    return replace(
        gate, op_id=tail.op_id, logical_outputs=out_specs,
        semantics=clipped_activation if clipped_activation.present else gate.semantics,
        ports=fused_ports,
        quant=fused_quant,
        execution=replace(execution, matrix=Slot.of(replace(
            matrix, variant=Slot.of("grouped_swiglu_quant"),
            mx_quant=Slot.of(replace(
                epilogue, epilogue_activation="swiglu",
                epilogue_quant_dtype=payload.dtype, epilogue_scale_plane=scale_plane,
            )),
        ))),
    )


def rms_terms(prefix: str, source: str, gamma: str, shape: tuple[int, ...], eps: float,) -> tuple[_os.VectorTermBinding, ...]:
    fp32 = DTypeCode.FP32
    width = shape[-1]
    rows = shape[:-1]
    tree = _os.ReductionTreeSpec((-1,), _os.ReductionOrderKind.FIXED_TILE_TREE, width, fp32, _os.RoundingMode.RNE, _os.SaturationMode.IEEE_OVERFLOW)
    square, summed, mean, adjusted, inverse, scaled = (f"{prefix}_{suffix}" for suffix in ("square", "sum", "mean", "eps", "inverse", "scaled"))
    inverse_view = f"{prefix}_inverse_view"
    return (
        _os.VectorTermBinding(square, "binary", "mul", (source, source), shape, fp32),
        _os.VectorTermBinding(summed, "reduce", "sum", (square,), shape, fp32, reduction=Slot.of(tree)),
        _os.VectorTermBinding(mean, "binary", "mul", (summed, 1 / width), rows, fp32),
        _os.VectorTermBinding(adjusted, "binary", "add", (mean, eps), rows, fp32),
        _os.VectorTermBinding(inverse, "unary", "rsqrt", (adjusted,), rows, fp32),
        _os.VectorTermBinding(inverse_view, "broadcast", "expand", (inverse,), shape, fp32),
        _os.VectorTermBinding(scaled, "binary", "mul", (source, inverse_view), shape, fp32),
        _os.VectorTermBinding(prefix, "binary", "mul", (scaled, gamma), shape, fp32),
    )


def gdn_state_abi_evidence(query: AbiQueryKey, call: Slot[_ls.RecurrentKernelSpec]) -> AbiQueryKey:
    if (not call.present or not call.value.gdn.present or call.value.state_dtype != "bf16" or call.value.variant not in {"recover_ssm_verify", "recover_ssm_commit"}):
        return query
    return replace(
        query,
        operands=tuple(replace(port, dtype="fp32") if port.role == "state" else port for port in query.operands),
        outputs=tuple(replace(port, dtype="fp32") if port.role == "state_out" else port for port in query.outputs),
    )


def bind_indexer_cache_logical(value: _Val, source: _Node, spec: Slot[_ls.SparseIndexerKernelSpec], *, rank: int, draft: bool,) -> _Val:
    attn = source.execution.attention
    prefix = f"r{rank}:" + ("draft." if draft else "") + "index"
    if (spec.present and source.semantic_kind == "view" and attn.cache_kind == Slot.of("index_store") and attn.valid_store_rows == Slot.of(0)):
        geo = spec.value
        rows = sum(kv // geo.compress_ratio for _, kv in geo.request_spans)
        return typed_value(
            producer=f"{prefix}.l{source.layer_idx}.key_cache", output="key_cache", dtype=value.dtype,
            shape=(rows, geo.index_dim), role="input", source="index_cache_carry", consumer_field="key_cache",
        )
    if source.semantic_kind == "indexer_quant_cache" and value.output in {"key_cache", "scale_cache", "index_scales"}:
        is_scale = value.output in {"scale_cache", "index_scales"}
        plane, out_name = (".scale", "scale_cache") if is_scale else ("", value.output)
        return replace(value, producer=f"{prefix}{plane}.l{source.layer_idx}.{out_name}")
    return value


def _chk_ix_sc(owner: _Node, by_id: Mapping[str, _Node], spec: _ls.SparseIndexerKernelSpec,) -> None:
    pl, sc = spec.cache_dtype, spec.head_weight_dtype
    if owner.semantic_kind == "indexer_quant_cache" and (
        owner.quant.scale_dtype.present or (len(owner.ports.kv_ports) == 1 and owner.ports.kv_ports[0].row_bytes.present)
    ):
        rb = round(spec.index_dim * dtype_bytes(pl.value) + dtype_bytes(sc.value))
        match True:
            case _ if owner.quant.payload_dtype != Slot.of(pl) or owner.quant.scale_dtype != Slot.of(sc):
                raise _ME(f"quant_indexer_v2_cache_scale_format:{owner.op_id}")
            case _ if pl == DTypeCode.FP8_E4M3 and (
                sc != DTypeCode.FP32 or owner.quant.scale_count != Slot.of(1) or len(owner.ports.kv_ports) != 1
                or owner.ports.kv_ports[0].row_bytes != Slot.of(rb) or owner.ports.kv_ports[0].width != spec.index_dim or owner.ports.kv_ports[0].dtype != pl
            ):
                raise _ME(f"quant_indexer_v2_packed_cache_row:{owner.op_id}")
        return
    ws = tuple(by_id[d] for d in owner.control_deps if d in by_id and by_id[d].execution.attention.cache_kind == Slot.of("index_scale_store"))
    if len(ws) != 1:
        raise _ME(f"quant_indexer_v2_key_descale_writer_required:{owner.op_id}")
    w, = ws
    if (
        w.layer_idx != owner.layer_idx or w.role != owner.role or w.stage != owner.stage
        or len(w.logical_outputs) != 1 or w.logical_outputs[0].dtype != sc or w.logical_outputs[0].shape != (*owner.logical_outputs[0].shape[:-1], 1)
    ):
        raise _ME(f"quant_indexer_v2_key_descale_geometry:{owner.op_id}")


def bind_indexer_v2_operands_logical(
    node: _Node, inputs: tuple[_Val, ...], produced: Mapping[str, tuple[_Val, ...]],
    rank: int, by_id: Mapping[str, _Node],
) -> tuple[_Val, ...]:
    spec = node.execution.kernels.value.sparse_indexer.value
    if len(inputs) != QLI_BASE_INPUTS:
        raise _ME(f"quant_indexer_v2_operand_arity:{node.op_id}:{len(inputs)}")
    q, w, st = inputs
    if st.producer not in by_id or by_id[st.producer].execution.attention.cache_kind != Slot.of("index_store") or not by_id[st.producer].logical_outputs:
        raise _ME(f"quant_indexer_v2_cache_writer_required:{node.op_id}")
    own = by_id[st.producer]
    _chk_ix_sc(own, by_id, spec)
    qp = q.producer
    match True:
        case _ if qp not in produced:
            raise _ME(f"quant_indexer_v2_query_producer_required:{node.op_id}")
    scs = tuple(v for v in produced[qp] if v.output in {"activation_scales", "index_scales"} and v.producer == qp)
    if len(scs) != 1:
        raise _ME(f"quant_indexer_v2_query_descale_required:{node.op_id}")
    (qs,) = scs
    pl, sc = spec.query_dtype.value, spec.head_weight_dtype.value
    t, h, d = spec.query_tokens, spec.index_heads, spec.index_dim
    qsh = q.logical_shape
    rows = sum(ln // spec.compress_ratio for _, ln in spec.request_spans)
    scale_axes: tuple[int, ...] = qsh[:-1]
    match True:
        case _ if qsh not in {(t * h, d), (t, h, d)}:
            raise _ME(f"quant_indexer_v2_query_axes:{node.op_id}")
        case _ if qs.logical_shape not in {scale_axes, (*scale_axes, 1)}:
            raise _ME(f"quant_indexer_v2_descale_axes:{node.op_id}")
        case _ if w.logical_shape != (t, h):
            raise _ME(f"quant_indexer_v2_weight_axes:{node.op_id}")
        case _ if not spec.request_spans or st.dtype != spec.cache_dtype.value:
            raise _ME(f"quant_indexer_v2_invalid_cache_geometry:{node.op_id}")
    pfx = f"r{rank}:" + ("draft." if own.role == "draft" else "") + "index"
    key, ksc = f"{pfx}.l{own.layer_idx}.key_cache", f"{pfx}.scale.l{own.layer_idx}.key_cache"
    out: list[_Val] = []
    for role, dt, sh, val, buf in (
        ("q", pl, (t, h, d), q, ""), ("k", spec.cache_dtype.value, (rows, d), None, key),
        ("w", sc, (t, h), w, ""), ("q_descale", sc, (t, h), qs, ""), ("k_descale", sc, (rows,), None, ksc),
    ):
        if val is not None and (val.dtype != dt or prod(sh) != prod(val.logical_shape)):
            raise _ME(f"quant_indexer_v2_operand_mismatch:{node.op_id}:{role}")
        out.append(typed_value(
            producer=val.producer if val is not None else buf, output=val.output if val is not None else role,
            dtype=dt, shape=sh, role="input", source="quant_indexer_v2_operand", layout_name="ND", consumer_field=role,
        ))
    return tuple(out)


def _paired_mla_cache_layouts(abi: CacheStateABI,) -> tuple[_al.BitAffineLayout, _al.BitAffineLayout, Slot[_al.BitAffineLayout]]:
    if abi.component_role != "mla_latent" or not abi.kv_pool_num_blocks.present or not abi.pool_region.present:
        raise _ME(f"paired_mla_cache_pool_required:{abi.producer_key}")
    region = abi.pool_region.value
    blocks = abi.kv_pool_num_blocks.value
    pages, page_size = abi.physical_key_view_pages(blocks), abi.effective_kernel_block_size
    payload = next(plane for plane in abi.planes if plane.plane_kind == "payload")
    dtype = payload.dtype
    width_bits = int(dtype_bytes(dtype) * BITS_PER_BYTE)
    row_bits = region.block_stride_bytes * BITS_PER_BYTE // abi.kv_block_size
    shape = (pages, page_size, 1, row_bits // width_bits)
    offset_bits = region.offset_bytes_per_pool_block * blocks * BITS_PER_BYTE
    allocation_bits = region.slab_bytes_per_pool_block * blocks * BITS_PER_BYTE
    backing = _al.BitAffineLayout(region.backing_id, allocation_bits, width_bits, offset_bits, shape, BitAffineIndexMap.dense_strides(shape, width_bits), width_bits, dtype,)
    if payload.layout == "packed_row":
        return backing, backing, EMPTY_SLOT
    rotary = next(plane for plane in abi.planes if plane.plane_kind == "suffix")
    nope_width, rope_width = payload.physical_shape[-1], rotary.physical_shape[-1]
    nope = (pages, page_size, 1, nope_width)
    rope = (pages, page_size, 1, rope_width)
    nope_strides = BitAffineIndexMap.dense_strides(nope, width_bits)
    rope_strides = BitAffineIndexMap.dense_strides(rope, width_bits)
    key = replace(backing, shape=nope, strides_bits=(backing.strides_bits[0], *nope_strides[1:]))
    key_rope = replace(backing, offset_bits=offset_bits + page_size * nope_width * width_bits, shape=rope, strides_bits=(backing.strides_bits[0], *rope_strides[1:]),)
    return backing, key, Slot.of(key_rope)


def _mla_pw(node: _Node, producers: Mapping[str, _Node]) -> bool:
    shape = node_primary_shape(node)
    if not (node.role == "decode" and shape and shape[0] > 0
            and node.semantic_kind in {"cache_store", "kv_compress_epilog"}
            and node.execution.attention.cache_kind.value_or("latent") in {"latent", "mla", "none"}):
        return False
    for dep in node.data_deps:
        source = producers[dep]
        if source.execution.lowering.linear_role == Slot.of(OpFamilyId("mla.kv_a")):
            return True
        if source.semantic_kind == "view" and any(
            producers[parent].execution.lowering.linear_role in (Slot.of(OpFamilyId("mla.q_a")), Slot.of(OpFamilyId("mla.qkv_a")))
            for parent in source.data_deps
        ):
            return True
    return False


def paired_mla_pool_operands_logical(
    node: _Node, abi: CacheStateABI, *, arch: str, flat_slab: bool, version: int,
    writer: bool, writers: tuple[str, ...],
) -> tuple[_Node, ...]:
    kernels = node.execution.kernels.value_or(_oxc.KernelExecutionDeclarations())
    if not (writer or kernels.paired_float_sfa.value_or(False)) or not abi.kv_pool_num_blocks.value_or(0):
        return (node,)
    backing, key, rotary = _paired_mla_cache_layouts(abi)
    if not rotary.present:
        return (node,)
    backing_id = node.op_id + ".pool"
    extent = (backing.alloc_bits // backing.elem_bits,)
    pool = _Node(
        op_id=backing_id, semantic_kind="barrier", layer_idx=node.layer_idx, role=node.role,
        logical_inputs=(), logical_outputs=(TensorSpec("pool", extent, backing.dtype, 0),),
        data_deps=writers, control_deps=writers, quant_role="barrier",
        ports=_oc.OpPortContract(
            alias_of=Slot.of(NodeId(backing.alloc_id)),
            control_edges=Slot.of(tuple(_oc.ControlEdgeRecord(NodeId(dep)) for dep in writers)),
            tensor_outputs=(_odc.TensorGeometry(PortName("pool"), Slot.of(backing.dtype), Slot.of(extent), data_version=Slot.of(version)),),
        ),
        execution=OpExecutionContract(), capture=node.capture, sharding=node.sharding,
        provenance=node.provenance, stage=node.stage, requests=node.requests, stream=node.stream,
    )
    binding_planes = (("k_cache", rotary.value), ("ckv_cache", key)) if writer else (("key", key), ("value", key), ("key_rope", rotary.value))
    bindings = []
    for name, view in binding_planes:
        index = Slot.of(BitAffineIndexMap(view.shape, view.offset_bits, view.strides_bits, view.elem_bits))
        bindings.append(_al.AffinePortRealization(
            name, index, destination=index if writer else EMPTY_SLOT,
            required_dtype=view.dtype, operand_port="pool", accepts_strided=writer and arch == "A5",
            intent="view_write" if writer else "auto",
            write_target=Slot.of(_al.AffinePortReference(backing_id, "pool")) if writer else EMPTY_SLOT,
            materialize_as_strided=not writer and flat_slab and name != "key_rope",
        ))
    bound = (
        replace(node, execution=replace(node.execution, lowering=replace(node.execution.lowering, native_kind=Slot.of(SymbolName(cann_symbols.KvRmsNormRopeCacheV2)))))
        if writer else node
    )
    return pool, replace(
        bound, data_deps=(*bound.data_deps, backing_id),
        ports=replace(
            bound.ports, affine_realizations=(*bound.ports.affine_realizations, *bindings),
            input_bindings=Slot.of((*bound.ports.input_bindings.value_or(()), _oc.PortBindingRecord(NodeId(backing_id), PortName("pool")))),
        ),
    )


def bind_iteration_cache_pool_logical(
    nodes: Sequence[_Node], model: ModelSpec, abis: tuple[CacheStateABI, ...], *, arch: str, flat_slab: bool,
) -> tuple[_Node, ...]:
    pools = {a.native_layer: a for a in abis if a.scope == "target" and a.component_role == "mla_latent" and a.pool_region.present}
    if not pools:
        return tuple(nodes)
    layers, bound, versions = {lp.index: native_layer_id(lp) for lp in model.layer_plans}, list[_Node](), Counter[str]()
    producers = {node.op_id: node for node in nodes}
    writer_ids: set[str] = set()
    for node in nodes:
        abi = pools.get(layers[node.layer_idx]) if node.layer_idx in layers else None
        if abi is not None and node.role != "draft":
            backing = abi.pool_region.value.backing_id
            writer = _mla_pw(node, producers)
            operands = paired_mla_pool_operands_logical(
                node, abi, arch=arch, flat_slab=flat_slab, version=versions[backing],
                writer=writer, writers=tuple(dep for dep in node.data_deps if dep in writer_ids),
            )
            bound.extend(operands)
            if writer and len(operands) > 1:
                writer_ids.add(node.op_id)
                versions[backing] += 1
        else:
            bound.append(node)
    return tuple(bound)


_PAD_NK = (SymbolName("MemSet"), SymbolName("PadV3"))
_PAD_SYM = Slot.of(SymbolName(cann_symbols.ConstantPadNd))
_RP_MAT: Slot[Literal["right_padding"]] = Slot.of("right_padding")
_PAD_REAS: Slot[Literal["pad"]] = Slot.of("pad")


def _pad_attrs_lowering(pad_elements: int, *, root_storage_shape: Slot[tuple[int, ...]] = EMPTY_SLOT,) -> tuple[_odc.LogicalOpAttributes, OpExecutionContract]:
    return (
        _odc.LogicalOpAttributes(elements=Slot.of(pad_elements), root_storage_shape=root_storage_shape),
        OpExecutionContract(lowering=OpLoweringContract(native_kinds=_PAD_NK, aclnn_symbol=_PAD_SYM)),
    )


def _is_unmat_pad(n: _Node) -> bool:
    nat = n.execution.lowering.native_implementation
    return (
        n.semantic_kind == "pad" and not n.ports.materialization.present and not n.logical_attrs.materialization_reason.present
        and nat.present and nat.value.abi_id.text_or("") == cann_symbols.ConstantPadNd and bool(nat.value.native_kinds)
    )


def materialize_sp_padding_ops_logical(nodes: Sequence[_Node]) -> tuple[_Node, ...]:
    raw = tuple(nodes)
    if not any((n.padding_plan.present and n.padding_plan.value.has_padding) or _is_unmat_pad(n) for n in raw):
        return raw
    seen, out = {n.op_id for n in raw}, list[_Node]()
    for n in raw:
        ex, low, pt, la = n.execution, n.execution.lowering, n.ports, n.logical_attrs
        if _is_unmat_pad(n):
            nk = tuple(SymbolName(k) for k in low.native_implementation.value.native_kinds)
            out.append(replace(
                n, ports=replace(pt, materialization=_RP_MAT, materialization_reason=_PAD_REAS),
                logical_attrs=replace(la, materialization_reason=_PAD_REAS),
                execution=replace(ex, lowering=replace(low, native_kinds=nk, aclnn_symbol=_PAD_SYM)),
            ))
            continue
        if not (n.padding_plan.present and n.padding_plan.value.has_padding):
            out.append(n)
            continue
        plan = n.padding_plan.value
        if n.semantic_kind == "tensor_materialization" and not low.native_kind.present and not low.native_kinds:
            if pt.materialization.text_or("") == "cat_zeros":
                cat = SymbolName("ConcatD")
                low_cat = replace(low, native_kind=Slot.of(cat), native_kinds=(cat,), aclnn_symbol=Slot.of(SymbolName(cann_symbols.Cat)),)
                out.append(replace(n, execution=replace(ex, lowering=low_cat)))
                continue
            p_mat = pt.materialization if pt.materialization.present else _RP_MAT
            p_reas = pt.materialization_reason if pt.materialization_reason.present else _PAD_REAS
            low_p = replace(low, native_kind=Slot.of(SymbolName("PadV3")), native_kinds=_PAD_NK, aclnn_symbol=_PAD_SYM)
            lr = la.materialization_reason if la.materialization_reason.present else _PAD_REAS
            pt_p = replace(pt, materialization=p_mat, materialization_reason=p_reas)
            out.append(replace(n, ports=pt_p, logical_attrs=replace(la, materialization_reason=lr), execution=replace(ex, lowering=low_p)))
            continue
        if n.semantic_kind == "view" and n.sharding.sequence_parallel.present and len(n.logical_inputs) == 1 and len(n.logical_outputs) == 1:
            in_s, out_s = n.logical_inputs[0].shape, n.logical_outputs[0].shape
            target = plan.local_padded_extent.value if plan.local_valid_extent.present else plan.padded_extent
            if 0 <= plan.axis < len(in_s) and in_s[plan.axis] < target:
                st = tuple(target if i == plan.axis else d for i, d in enumerate(in_s))
                a, e = _pad_attrs_lowering(max(0, prod(st) - prod(in_s)), root_storage_shape=Slot.of(st))
                tlay = Slot.of(_odc.TensorLayoutDeclaration(shape=Slot.of(out_s), storage_shape=Slot.of(st)))
                p = _oc.OpPortContract(input_shape=Slot.of(in_s), output_shape=Slot.of(out_s), materialization=Slot.of("right_padding_then_shard_view"), target_layout=tlay)
                la_p = replace(la, view=EMPTY_SLOT, elements=a.elements, root_storage_shape=a.root_storage_shape)
                out.append(replace(n, semantic_kind="pad", quant_role="pad", ports=p, logical_attrs=la_p, execution=replace(ex, lowering=e.lowering)))
                continue
        if n.semantic_kind == "reduce_scatter" and len(n.logical_inputs) == 1:
            in_s, pid = n.logical_inputs[0].shape, f"{n.op_id}.pad"
            if 0 <= plan.axis < len(in_s) and in_s[plan.axis] < plan.padded_extent and pid not in seen:
                seen.add(pid)
                ps, dt = tuple(plan.padded_extent if i == plan.axis else d for i, d in enumerate(in_s)), n.logical_inputs[0].dtype
                pb = math.ceil(prod(ps) * dtype_bytes(dt.value))
                a, e = _pad_attrs_lowering(max(0, prod(ps) - prod(in_s)))
                sp = n.sharding.sequence_parallel
                psh = _oc.OpShardingContract(sequence_parallel=sp) if sp.present else _oc.OpShardingContract()
                pnode = _Node(
                    pid, "pad", n.layer_idx, n.role, n.logical_inputs, (TensorSpec("output", ps, dt, pb),),
                    n.data_deps, n.control_deps, "pad", input_producers=n.input_producers, logical_attrs=a,
                    ports=_oc.OpPortContract(input_shape=Slot.of(in_s), output_shape=Slot.of(ps), materialization=_RP_MAT),
                    sharding=psh, execution=e, capture=n.capture, stage=n.stage, requests=n.requests, stream=n.stream, capture_intent=n.capture_intent,
                )
                tg = _odc.TensorGeometry(PortName("x"), Slot.of(dt), Slot.of(ps), layout=pt.source_layout, producer=Slot.of(NodeId(pid)), producer_port=Slot.of(PortName("output")))
                pt_rs = replace(pt, input_shape=Slot.of(ps), input_bindings=EMPTY_SLOT, tensor_inputs=(tg,) if pt.tensor_inputs else ())
                urs = replace(n, logical_inputs=(TensorSpec("output", ps, dt, pb),), data_deps=(pid,), control_deps=(), input_producers=((0, pid, "output"),), ports=pt_rs)
                out.extend((pnode, urs))
                continue
        out.append(n)
    return tuple(out)
