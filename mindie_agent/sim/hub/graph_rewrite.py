# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Shared dependency redirection, affine realization and graph contraction."""
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from math import prod
from types import MappingProxyType

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.backends.abi_registry import ProbedAbiRegistry
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.affine_legalize import (
    BITS_PER_BYTE,
    AbsorbedByFusedKernelWitness,
    AffinePortRealization,
    AffineTransfer,
    AliasZeroCopyWitness,
    AuthorizedBitRegion,
    BitAffineLayout,
    ConsumerPortContract,
    ExplicitCapabilityGap,
    LegalizationVerdict,
    MaterializeGlueOpWitness,
    check_authorized_bit_region,
    legalize_affine_edge,
)
from mindie_agent.sim.ir.bindings import DTypeCode, ResolvedAbiCapability, parse_dtype_code
from mindie_agent.sim.ir.domain_types import (
    AxisName,
    NodeId,
    PortName,
    SymbolName,
    dtype_flop_entries,
)
from mindie_agent.sim.ir.feature_plan import ResolvedFeaturePlan
from mindie_agent.sim.ir.hub_contracts import CannAbiSnapshot
from mindie_agent.sim.ir.leaf_linkage import TensorPortContract
from mindie_agent.sim.ir.leaf_specs import (
    HyperConnKernelSpec,
    MhcParams,
    TextGatedResidualParams,
    VectorNormKernelSpec,
)
from mindie_agent.sim.ir.op_contracts import (
    ControlEdgeRecord,
    OpPortContract,
    PhysicalCaptureDeclaration,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import NativeCallDeclaration, TensorGeometry
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.op_extended_contracts import KernelExecutionDeclarations
from mindie_agent.sim.ir.op_semantics import VectorSemantics, VectorTermBinding
from mindie_agent.sim.ir.physical_plan import (
    HC_COMBINE,
    HC_COMBINE_FINAL,
    HC_COMBINE_NORM,
    HC_POST_FUSED,
    HC_PRE_FUSED,
    OutputAddressRunBinding,
    PhysicalKernelOp,
    affine_output_runs,
    hc_combine_arithmetic,
    text_gated_arithmetic,
)
from mindie_agent.sim.ir.subgraph_conservation import (
    PrecisionTransition,
    SemanticWorkItem,
    SubgraphDemandEntry,
)
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction.execution.submission import is_zero_kernel_view
from mindie_agent.sim.prediction.frontend.moe_native_calls import bind_mc2_call as bind_mc2_call
from mindie_agent.sim.prediction.fusion_regions import fold_fusion_execution
from mindie_agent.sim.prediction.graph import GraphPolicy
from mindie_agent.sim.prediction.program.recipes import expand_call
from mindie_agent.sim.prediction.rewrite_mhc_rules import (
    HC_SCALE_PARAMETERS,
    fuse_native_hyper_connections,
)
from mindie_agent.sim.prediction.values.rewrite import rewire_replacements
from mindie_agent.sim.prediction.values.typed import LoweringValue, typed_value
from mindie_agent.sim.prediction.values.uses import consumer_index
from mindie_agent.sim.schema.abi import OperandPortSig
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.model import ModelSpec
from mindie_agent.sim.schema.operators import OpSpec
from mindie_agent.sim.schema.operators import rewritten_control_edges as rewritten_control_edges
from mindie_agent.sim.schema.step import RankOps
from mindie_agent.sim.schema.tensors import TensorLayout
from mindie_agent.sim.schema.workload import RequestView


def bind_capture_regions(ops: tuple[OpSpec, ...], views: tuple[RequestView, ...], runtime: Software) -> tuple[OpSpec, ...]:
    """Apply the graph boundary after source calls have expanded into kernels."""
    policy = GraphPolicy()
    bucket, scope = policy.select(views, runtime)
    if scope == "none":
        return tuple(ops)
    phase = views[0].phase
    phases = {view.phase for view in views}
    invocation = ",".join(view.request_id for view in views)
    pool = f"{phase if len(phases) == 1 else 'mixed'}:{bucket}"
    return policy.apply(ops, scope, runtime, pool_key=pool, invocation_id=invocation,
                        phase=phase if len(phases) == 1 else None)


def expand_source_calls(operators: tuple[OpSpec, ...], kernels: Mapping[str, JsonValue]) -> tuple[OpSpec, ...]:
    """Retain source-owned call expansion before binding the resulting kernel ABIs."""
    del kernels
    from mindie_agent.sim.prediction.frontend.context_parallel_attention import (
        expand_dcp_merge_call,
    )

    executable: list[OpSpec] = []
    for op in operators:
        if op.source_boundary == "call" and op.recipe == "dcp_lse_merge":
            executable.extend(
                kernel.with_source_call_capture(op)
                for kernel in expand_call(op, expand_dcp_merge_call)
            )
        elif op.source_boundary == "call":
            raise ModelingError(f"source_kernel_expansion_required:{op.op_id}:{op.recipe}")
        else:
            executable.append(op)
    return tuple(executable)


def remap_dependencies(
    dependencies: Iterable[str], aliases: Mapping[str, str],
) -> tuple[str, ...]:
    """Redirect producer IDs and retain first-occurrence order."""
    return tuple(dict.fromkeys((aliases.get(dep, dep) for dep in dependencies), True))


rewritten_control_metadata = rewritten_control_edges


def contraction_features(family: str, sources: tuple[str, ...]) -> tuple[str, ...]:
    if family == "add_rmsnorm_quant" and len(sources) > 1:
        return ("add_rmsnorm_quant_fusion",)
    return ()


_Values = tuple[LoweringValue, ...]
_AbiPorts = tuple[OperandPortSig, ...]
_Edges = tuple[tuple[str, ...], tuple[str, ...]]
_PortKey = tuple[str, str]
_ReadersByVersion = dict[tuple[str, int], dict[str, None]]
_BindInputs = Callable[[OpSpec, tuple[str, ...], Mapping[str, _Values], Mapping[str, OpSpec]], _Values]
QKV_AFFINE_ABIS = frozenset({
    "split_qkv_rmsnorm_rope_kernel", "split_qkv_rmsnorm_rope_simt_kernel", "split_qkv_rmsnorm_mrope_kernel",
})
CAST_ABSORBING_ABIS = frozenset({
    cann_symbols.QuantBatchMatmulV3, cann_symbols.AddRmsNormDynamicQuant, cann_symbols.AddRmsNormDynamicQuantV2,
})
_AFFINE_FAMILIES = MappingProxyType({
    "Slice": "slice", "Cast": "cast", "ContiguousTensorMove": "contiguous_tensor_move",
    "AsStrided": "as_strided", "Transpose": "transpose", "ViewCopy": "view_copy", "TensorMove": "tensor_move",
})
_CONTIGUOUS_REF = SourceRef("ops-math", "3cc7e5bcbb8a592ee327319692ea390567a8dac6", "conversion/contiguous/op_host/op_api/contiguous.cpp", "")
_AFFINE_SOURCE_REFS = MappingProxyType({
    "Slice": f"{_CONTIGUOUS_REF.relative_path}#L412-L417",
    "AsStrided": f"{_CONTIGUOUS_REF.relative_path}#L460-L485",
    "Transpose": f"{_CONTIGUOUS_REF.relative_path}#L428-L435",
    "ViewCopy": f"{_CONTIGUOUS_REF.relative_path}#L671-L726",
    "TensorMove": f"{_CONTIGUOUS_REF.relative_path}#L683-L695",
    "Cast": SourceRef(_CONTIGUOUS_REF.repository, _CONTIGUOUS_REF.revision, "math/cast/op_api/aclnn_cast.cpp", "").relative_path,
})
_SLICE_CALL_REF = SourceRef(_CONTIGUOUS_REF.repository, _CONTIGUOUS_REF.revision, "conversion/slice/op_api/aclnn_slice.cpp#L182-L190", "").relative_path
_TEXTGR = "text_gated_residual"
_HC_FINAL_RECIPE = "hc_final_collapse_mix"
_HC_POST_SYMBOL = "_C_ascend.hc_post"
_HC_PRE_SYMBOL = "_C_ascend.hc_pre"
_HC_NPU_POST = "_C_ascend.npu_hc_post"
_HC_NORM_RECIPE = "hc_combine_norm"
HC_RECIPES = frozenset({
    HC_PRE_FUSED, HC_POST_FUSED, _TEXTGR, _HC_FINAL_RECIPE, _HC_NORM_RECIPE, "hc_combine", "hc_post_mix",
})


def bound_operand(
    name: str, dtype: str, shape: tuple[int, ...], *,
    producer: str = "", output: str = "", layout: str = "ND",
    storage_shape: tuple[int, ...] | None = None,
) -> LoweringValue:
    return {
        **typed_value(producer=producer, dtype=dtype, shape=shape, storage_shape=storage_shape,
                      output=output or name, role="input", source="physical_operand", layout_name=layout),
        "consumer_field": name,
    }


def native_hc_iterations(
    model: ModelSpec, snapshot: CannAbiSnapshot, registry: ProbedAbiRegistry,
) -> dict[int, int]:
    iterations = {layer.index: layer.hc_sinkhorn_iters for layer in model.layer_plans if layer.hyper_connections}
    if not iterations or snapshot.soc_arch not in {"A3", "A5"} or _HC_POST_SYMBOL not in snapshot.available_symbols:
        return {}
    admitted = {entry.entry_id for entry in snapshot.entries}
    rows = registry.lookup(_HC_PRE_SYMBOL, snapshot.soc_arch, available_only=True)
    if not any(row.entry_id in admitted
               and model.hidden_size % (row.shape_constraints.hidden_divisibility or 1) == 0 for row in rows):
        return {}
    return iterations


def text_gated_admitted(snapshot: CannAbiSnapshot) -> bool:
    return cann_symbols.TextGatedResidual in snapshot.available_symbols and any(
        row.symbol_or_kernel == cann_symbols.TextGatedResidual and "TextGatedResidual" in row.device_kernel_expansion
        and (snapshot.soc_arch == "A5" or (snapshot.soc_arch == "A3" and row.optional_provider_pkg))
        for row in snapshot.entries
    )


def rewrite_hyper_connections(
    ops: tuple[OpSpec, ...], iterations: Mapping[int, int], *, text_gated: bool, combine_norm: bool,
) -> tuple[OpSpec, ...]:
    if iterations:
        ops = fuse_native_hyper_connections(ops, iterations)
    if not any(op.recipe == "hc_gate_mix" for op in ops):
        return ops
    if not text_gated:
        return _bind_hc_combine_norm(ops) if combine_norm else ops
    by_id, users = consumer_index(ops)
    control_sources = {edge.predecessor.value for op in ops for edge in op.ports.control_edges.value_or(())}
    replacements: dict[str, OpSpec] = {}
    aliases: dict[str, str] = {}
    ports: dict[str, str] = {}
    for anchor in ops:
        if anchor.recipe != "hc_gate_mix" or anchor.dtype not in {"bf16", "fp16"}:
            continue
        group = next((group for group in anchor.execution.lowering.structure_subgraphs
                      if group.role.text_or("") == "hc_pre"), None)
        if group is None or any(member.value not in by_id for member in group.member_ids):
            continue
        members = tuple(by_id[member.value] for member in group.member_ids)
        if len(members) != 5:
            continue
        norm, down, silu, up, mix = members
        internal = (norm, down, silu, up)
        gate = down.recipe == "hc_lowrank_down_inject"
        if (not _is_hc_norm(norm) or (down.recipe, silu.recipe, up.recipe, mix.recipe) != (
                "hc_lowrank_down_inject" if gate else "hc_lowrank_head_down",
                "hc_silu", "hc_lowrank_up" if gate else "hc_lowrank_head_up", "hc_gate_mix")
                or mix.op_id != anchor.op_id or len(norm.deps) != 1 or len(up.local_shape) != 3
                or (down.deps, silu.deps, up.deps, mix.deps) != (
                    (norm.op_id,), (down.op_id,), (silu.op_id,), (norm.op_id, up.op_id))
                or any(op.plan_required or op.source_boundary or op.link_bytes or op.op_id in control_sources
                       or op.ports.control_edges.present or op.ports.published_call_output.present
                       or op.ports.component_exit.value_or(False)
                       or (op.stage, op.phase, op.stream, op.capture_replay.segment, op.capture_replay.graph_captured) != (
                           mix.stage, mix.phase, mix.stream, mix.capture_replay.segment, mix.capture_replay.graph_captured)
                       for op in internal)):
            continue
        if any({user.op_id for _, user in users[member.op_id]} != expected
               for member, expected in ((norm, {down.op_id, mix.op_id}), (silu, {up.op_id}), (up, {mix.op_id}))):
            continue
        residual, = norm.deps
        post_ids = {user.op_id for _, user in users[down.op_id]} - {silu.op_id}
        if len(post_ids) != int(gate):
            continue
        post = by_id[next(iter(post_ids))] if gate else None
        if post is not None and (post.recipe != "hc_combine" or post.deps[1:] != (residual, down.op_id)):
            continue
        rows, expanded, rank = up.local_shape
        hidden = norm.execution.pointwise.hidden_size.value_or(0)
        streams = norm.execution.pointwise.hc_mult.value_or(0)
        if (min(rows, hidden, streams, rank) <= 0 or expanded != hidden * streams
                or down.semantic_shape != (rows, rank + streams * gate, expanded)
                or norm.local_shape != (rows, expanded) or mix.local_shape != (rows, hidden)):
            continue
        spec = HyperConnKernelSpec(variant="text_gated_residual", tokens=rows, hidden_size=hidden, dtype=parse_dtype_code(mix.dtype),
                                   text_gated=Slot.of(TextGatedResidualParams(streams, expanded, rank, gate)))
        matrix, norm_work, activation, mixing, gates = text_gated_arithmetic(spec)
        read = expanded * ((rows + 2 * rank + gates) * dtype_bytes(mix.dtype) + dtype_bytes("fp32"))
        gate_bytes = rows * gates * dtype_bytes(mix.dtype)
        write = mix.mte3_bytes + gate_bytes
        execution = fold_fusion_execution(mix, members, implementation=_TEXTGR)
        outputs: tuple[TensorGeometry, ...] = (
            TensorGeometry(PortName("output"), Slot.of(DTypeCode(mix.dtype)), Slot.of((rows, hidden))),
        )
        if gate:
            outputs += (TensorGeometry(PortName("inject"), Slot.of(DTypeCode(mix.dtype)), Slot.of((rows, gates))),)
        replacements[mix.op_id] = replace(
            mix, recipe=_TEXTGR, deps=norm.deps, flops=matrix, matrix_flops_typed=dtype_flop_entries(((mix.dtype, matrix),)),
            vector_ops=sum(norm_work) + activation + mixing, mte2_bytes=read, mte3_bytes=write, hbm_bytes=read + write,
            returns=("inject",) if gate else (),
            ports=replace(mix.ports, input_bindings=norm.ports.input_bindings, tensor_outputs=outputs),
            execution=replace(execution, pointwise=norm.execution.pointwise, kernels=Slot.of(replace(
                execution.kernels.value_or(KernelExecutionDeclarations()), hyper_connection=Slot.of(spec),
            ))),
        )
        aliases.update((op.op_id, mix.op_id) for op in internal)
        if post is not None:
            ports[down.op_id] = "inject"
            read = rows * (expanded + hidden) * dtype_bytes(post.dtype) + gate_bytes
            replacements[post.op_id] = replace(
                post, recipe=_HC_FINAL_RECIPE, vector_ops=hc_combine_arithmetic(rows, hidden, streams, True),
                mte2_bytes=read, hbm_bytes=read + post.mte3_bytes,
                ports=replace(post.ports, input_bindings=Slot.of((
                    *post.ports.input_bindings.value_or(()), PortBindingRecord(NodeId(down.op_id), PortName("output")),
                ))),
            )
    if not aliases:
        return ops
    return tuple(rewire_replacements(ops, replacements=replacements, aliases=aliases, removed=aliases.keys(), ports=ports))


def _is_hc_norm(op: OpSpec) -> bool:
    pointwise = op.execution.pointwise
    return (op.family == "rmsnorm" and pointwise.hc_mult.present and pointwise.hidden_size.present
            and pointwise.norm_weight_offset.value_or(0.0) == 1.0)


def _bind_hc_combine_norm(ops: tuple[OpSpec, ...]) -> tuple[OpSpec, ...]:
    by_id, _ = consumer_index(ops)
    control_sources = {edge.predecessor.value for op in ops for edge in op.ports.control_edges.value_or(())}
    replacements: dict[str, OpSpec] = {}
    aliases: dict[str, str] = {}
    for norm in ops:
        if not _is_hc_norm(norm) or norm.dtype != "bf16" or len(norm.deps) != 1:
            continue
        combine = by_id.get(norm.deps[0])
        if (combine is None or combine.recipe != "hc_combine" or combine.op_id in aliases or len(combine.deps) != 3
                or combine.op_id in control_sources or combine.ports.control_edges.present
                or combine.ports.published_call_output.present or combine.ports.component_exit.value_or(False)
                or combine.plan_required or combine.source_boundary or combine.local_shape != norm.local_shape
                or (combine.stage, combine.phase, combine.stream, combine.capture_replay.segment)
                != (norm.stage, norm.phase, norm.stream, norm.capture_replay.segment)):
            continue
        rows, expanded = norm.local_shape
        pointwise = norm.execution.pointwise
        hidden, streams = pointwise.hidden_size.value, pointwise.hc_mult.value
        spec = HyperConnKernelSpec(variant="mhc_post_mix", tokens=rows, hidden_size=hidden, dtype=parse_dtype_code(norm.dtype),
                                   mhc=Slot.of(MhcParams(streams)))
        execution = fold_fusion_execution(norm, (combine, norm), implementation=_HC_NORM_RECIPE)
        read = combine.mte2_bytes + expanded * dtype_bytes(norm.dtype)
        write = combine.mte3_bytes + norm.mte3_bytes
        geometry = tuple(TensorGeometry(PortName(port), Slot.of(DTypeCode(norm.dtype)), Slot.of(norm.local_shape))
                         for port in ("norm", "combined"))
        replacements[norm.op_id] = replace(
            norm, recipe=_HC_NORM_RECIPE, family="mhc", deps=combine.deps,
            vector_ops=combine.vector_ops + norm.vector_ops, mte2_bytes=read, mte3_bytes=write, hbm_bytes=read + write,
            ports=replace(norm.ports, input_bindings=combine.ports.input_bindings, tensor_outputs=geometry),
            execution=replace(execution, kernels=Slot.of(replace(
                execution.kernels.value_or(KernelExecutionDeclarations()), hyper_connection=Slot.of(spec),
            ))),
        )
        aliases[combine.op_id] = norm.op_id
    if not aliases:
        return ops
    return tuple(rewire_replacements(
        ops, replacements=replacements, aliases=aliases, removed=aliases.keys(),
        ports={op_id: "combined" for op_id in aliases},
    ))


def _hc_projection_slice(value: LoweringValue, start: int, width: int) -> LoweringValue:
    layout = TensorLayout.contiguous(tuple(value["logical_shape"])).narrow(-1, start, width)
    payload = prod(layout.shape) * dtype_bytes(value["dtype"])
    return {**value, "logical_shape": layout.shape, "layout": layout.to_dict(),
            "shape": list(layout.shape), "bytes": payload, "read_bytes": payload}


def hc_physical_inputs(op: OpSpec, inputs: _Values, by_id: Mapping[str, OpSpec], *, rank: int) -> _Values:
    spec = op.execution.kernels.value_or(KernelExecutionDeclarations()).hyper_connection
    if op.recipe == HC_PRE_FUSED:
        (residual,) = inputs
        params = spec.value.mhc.value
        return (
            {**residual, "consumer_field": "x"},
            bound_operand("hc_fn", "fp32", (params.n_mix, params.hc_mult * spec.value.hidden_size)),
            bound_operand("hc_scale", "fp32", (HC_SCALE_PARAMETERS,)),
            bound_operand("hc_base", "fp32", (params.n_mix,)),
        )
    if op.recipe in {HC_POST_FUSED, "hc_post_mix"} and len(inputs) == 4:
        by_port = {str(value["output"]): value for value in inputs if value["output"] in {"post", "comb"}}
        if by_port.keys() == {"post", "comb"}:
            data = tuple(value for value in inputs if value["output"] not in by_port)
            return tuple({**value, "consumer_field": role} for value, role in zip(
                (*data, by_port["post"], by_port["comb"]), ("x", "residual", "post", "comb"), strict=True,
            ))
    if op.recipe == _TEXTGR:
        (residual,) = inputs
        text = spec.value.text_gated.value
        return (
            {**residual, "consumer_field": "x"},
            bound_operand("w_down", op.dtype, (text.rank, text.d_dim)),
            bound_operand("w_up", op.dtype, (text.d_dim, text.rank)),
            *((bound_operand("w_gate", op.dtype, (text.hc_mult, text.d_dim)),) if text.has_gate else ()),
            *((bound_operand("gamma", "fp32", (text.d_dim,),
                             producer=f"r{rank}:{op.op_id}.gamma", output="weight"),) if text.has_gamma else ()),
        )
    if op.recipe == "hc_silu" and len(inputs) == 1 and len(op.local_shape) == 2:
        (down,) = inputs
        producer = by_id.get(down["producer"])
        if producer is not None and producer.recipe == "hc_lowrank_down_inject":
            return (_hc_projection_slice(down, 0, op.local_shape[-1]),)
    if op.recipe in {"hc_combine", _HC_FINAL_RECIPE, _HC_NORM_RECIPE} and (
        op.recipe != _HC_FINAL_RECIPE or op.execution.pointwise.hidden_size.present
    ):
        block, residual, *args = inputs
        result: _Values = ({**residual, "consumer_field": "residual"}, {**block, "consumer_field": "block_output"})
        if args:
            injection, = args
            if op.recipe != _HC_FINAL_RECIPE:
                channels = op.execution.pointwise.hc_mult.value
                producer = by_id.get(injection["producer"])
                if producer is not None and producer.recipe == "hc_lowrank_down_inject":
                    injection = _hc_projection_slice(injection, producer.semantic_shape[1] - channels, channels)
            result += ({**injection, "consumer_field": "injection"},)
        if op.recipe == _HC_NORM_RECIPE:
            result += (bound_operand("weight", op.dtype, (spec.value.hidden_size * spec.value.mhc.value.hc_mult,)),)
        return result
    return inputs


def hc_query_ports(
    op: OpSpec, inputs: _AbiPorts, outputs: _AbiPorts,
) -> tuple[str, str, _AbiPorts, _AbiPorts, tuple[tuple[str, float], ...]]:
    inputs = tuple(replace(port, layout="ND", quant_mode="dense") for port in inputs)
    params: tuple[tuple[str, float], ...] = ()
    if op.recipe == HC_PRE_FUSED:
        spec = op.execution.kernels.value.hyper_connection.value
        mhc = spec.mhc.value
        inputs = (replace(inputs[0], shape=(spec.tokens, mhc.hc_mult, spec.hidden_size)), *inputs[1:])
        outputs = tuple(replace(port, role=role) for port, role in zip(outputs, ("y", "post", "comb_frag"), strict=True))
        return _HC_PRE_SYMBOL, "mhc_pre", inputs, outputs, params
    if op.recipe in {HC_POST_FUSED, "hc_post_mix"}:
        if len(inputs) == 4:
            x, residual, post, comb = inputs
            rows, branches = post.shape
            hidden = op.execution.pointwise.hidden_size.value
            inputs = (replace(x, shape=(rows, hidden)), replace(residual, shape=(rows, branches, hidden)), post, comb)
        symbol, result = (_HC_POST_SYMBOL, "y") if op.recipe == HC_POST_FUSED else (_HC_NPU_POST, "out")
        return symbol, "mhc_post", inputs, (replace(outputs[0], role=result, shape=inputs[1].shape),), params
    if op.recipe == _TEXTGR:
        spec = op.execution.kernels.value.hyper_connection.value
        text = spec.text_gated.value
        x, down, up, *optional = inputs
        rows = outputs[0].shape[0]
        expected = tuple(role for role, present in (("w_gate", text.has_gate), ("gamma", text.has_gamma)) if present)
        if tuple(port.role for port in optional) != expected or len(outputs) != 1 + text.has_gate:
            raise ModelingError(f"text_gated_residual_optional_ports:{op.op_id}")
        if text.has_gate and (optional[0].shape != (text.hc_mult, text.d_dim) or optional[0].dtype != x.dtype
                              or outputs[1].shape != (rows, text.hc_mult) or outputs[1].dtype != x.dtype):
            raise ModelingError(f"text_gated_residual_injection_signature:{op.op_id}")
        if text.has_gamma and (optional[-1].shape != (text.d_dim,) or optional[-1].dtype != "fp32"):
            raise ModelingError(f"text_gated_residual_gamma_signature:{op.op_id}")
        inputs = (replace(x, shape=(1, rows, text.d_dim)), down, up)
        mixed = replace(outputs[0], role="mixed", shape=(1, rows, spec.hidden_size))
        params = (("channels", float(text.hc_mult)), ("eps", op.execution.pointwise.norm_eps.value))
        return cann_symbols.TextGatedResidual, _TEXTGR, inputs, (mixed,), params
    if op.recipe == _HC_NORM_RECIPE:
        normalized, combined = outputs
        return HC_COMBINE_NORM, _HC_NORM_RECIPE, inputs, (combined, replace(normalized, role="normalized")), params
    if op.recipe == _HC_FINAL_RECIPE and len(inputs) == 3:
        residual, block, injection = inputs
        rows, branches = outputs[0].shape[0], op.execution.pointwise.hc_mult.value
        if injection.role != "injection" or injection.shape != (rows, branches):
            raise ModelingError(f"hc_final_injection_signature:{op.op_id}")
        if injection.dtype == residual.dtype:
            inputs = (residual, block)
    symbol, motif = (HC_COMBINE_FINAL, "hc_post_mix") if op.recipe == _HC_FINAL_RECIPE else (HC_COMBINE, "hc_combine")
    return symbol, motif, inputs, outputs, params


def materialize_affine_op(op: OpSpec, glue: MaterializeGlueOpWitness, outputs: _Values) -> OpSpec:
    """Retain the existing unary view and cast lowering contract."""
    if op.family == "cast" and op.quant.input_format.present and op.quant.output_format.present:
        return op
    size = prod(outputs[0]["logical_shape"])
    read, write = size * dtype_bytes(glue.src_dtype), size * dtype_bytes(glue.dst_dtype)
    family = _AFFINE_FAMILIES[glue.kind]
    quant = op.quant
    if family == "cast":
        quant = replace(quant, input_format=Slot.of(op_enums.parse_numeric_format(glue.src_dtype)),
                        output_format=Slot.of(op_enums.parse_numeric_format(glue.dst_dtype)))
    return replace(
        op, family=family, dtype=glue.dst_dtype, quant=quant, vector_ops=size if family == "cast" else 0,
        mte2_bytes=read, mte3_bytes=write, hbm_bytes=read + write,
    )


def _structural_op(
    op: OpSpec, aliases: frozenset[str], affine_glue: Mapping[str, MaterializeGlueOpWitness],
) -> bool:
    return (op.family == "barrier" or op.op_id in aliases
            or (op.op_id not in affine_glue and is_zero_kernel_view(op))
            or (op.family == "engram_broadcast" and op.sharding.group_axis == Slot.of(AxisName("local"))))


def executable_edges(
    ops: tuple[OpSpec, ...], edges: Mapping[str, _Edges], aliases: frozenset[str],
    affine_glue: Mapping[str, MaterializeGlueOpWitness],
) -> dict[str, _Edges]:
    """Contract structural boundaries before executable ABI admission."""
    structural = {op.op_id for op in ops if _structural_op(op, aliases, affine_glue)}
    contracted: dict[str, tuple[str, ...]] = {}

    def expand(plane: tuple[str, ...]) -> tuple[str, ...]:
        expanded: dict[str, None] = {}
        for dep in plane:
            producers = contracted.get(dep)
            for producer in (dep,) if producers is None else producers:
                expanded[producer] = None
        return tuple(expanded)

    for op in ops:
        if op.op_id in structural:
            parents = (*edges[op.op_id][0], *edges[op.op_id][1])
            contracted[op.op_id] = expand(parents)

    return {
        op.op_id: (expand(edges[op.op_id][0]), expand(edges[op.op_id][1]))
        for op in ops if op.op_id not in structural
    }


def validate_affine_contraction(
    op: OpSpec, abi: ResolvedAbiCapability, witnesses: tuple[AbsorbedByFusedKernelWitness, ...], inputs: _Values,
) -> None:
    if not witnesses:
        return
    declarations = {port.port_name: port for port in op.ports.affine_realizations}
    operands = {_operand_name(value): value for value in inputs}
    for witness in witnesses:
        accepted = QKV_AFFINE_ABIS if witness.absorbed_conversion == "Slice" else CAST_ABSORBING_ABIS
        if (witness.fused_op_id != op.op_id or abi.aclnn_symbol not in accepted
                or (witness.abi_symbol and (not abi.abi_available or abi.aclnn_symbol != witness.abi_symbol
                    or not _matches_affine_operand(witness, declarations.get(witness.port_name),
                                                   operands.get(witness.port_name))))):
            raise ModelingError(f"affine_fusion_abi_mismatch:{op.op_id}:{witness.absorbed_conversion}:{abi.aclnn_symbol}")


def _matches_affine_operand(
    witness: AbsorbedByFusedKernelWitness, declaration: AffinePortRealization | None, value: LoweringValue | None,
) -> bool:
    if (declaration is None or declaration.fused_abi != witness.abi_symbol or value is None
            or not witness.auth.present or not witness.source.present or "layout" not in value
            or not _matches_producer(value, witness.auth.value)
            or not check_authorized_bit_region(witness.source.value, witness.auth.value)):
        return False
    operand, _ = _producer_layout(value, {})
    if witness.operand_geometry != Slot.of(operand.geometry):
        return False
    if declaration.source.present:
        index = declaration.source.value
        return witness.source.value.geometry == (index.base_offset_bits, index.domain_shape, index.stride_bits, index.elem_bits)
    return witness.source.value.geometry == operand.geometry


def _matches_producer(value: LoweringValue, auth: AuthorizedBitRegion) -> bool:
    return (value["producer"], str(value["output"]), value.get("state_version") or 0) == (
        auth.producer_op_id, auth.producer_port_name, auth.version,
    )


@dataclass(frozen=True, slots=True)
class _AffineCopyKey:
    temporary: str
    producer_version: AuthorizedBitRegion
    views: tuple[AffineTransfer, ...]
    placement: tuple[int, int, str]
    capture_lifetime: Slot[PhysicalCaptureDeclaration]


@dataclass(frozen=True, slots=True)
class AffineRankRewrite:
    ops: tuple[OpSpec, ...]
    inputs: Mapping[str, _Values]
    transfers: Mapping[str, AffineTransfer]
    verdicts: Mapping[tuple[str, str], LegalizationVerdict]
    absorbed: Mapping[str, tuple[AbsorbedByFusedKernelWitness, ...]]


def _operand_name(value: LoweringValue) -> str:
    return str(value["consumer_field"] if "consumer_field" in value else value["output"])


def _producer_layout(
    value: LoweringValue, backing: Mapping[_PortKey, tuple[BitAffineLayout, AuthorizedBitRegion]],
) -> tuple[BitAffineLayout, AuthorizedBitRegion]:
    geometry = value.get("layout")
    if geometry is None:
        raise ModelingError(f"affine_producer_geometry_required:{value['value_id']}")
    bits = int(BITS_PER_BYTE * dtype_bytes(value["dtype"]))
    capacity = prod(geometry["storage_shape"]) * bits
    allocation_bits = min(capacity, int(value["storage_bytes"] * BITS_PER_BYTE)) if value["materialized"] else capacity
    full_write = (value["materialized"] and not geometry["offset"] and (value.get("write_bytes") or 0) * BITS_PER_BYTE == capacity
                  and tuple(geometry["shape"]) == tuple(value["logical_shape"]))
    layout = BitAffineLayout(
        value.get("alias_of") or value["value_id"], allocation_bits, max(BITS_PER_BYTE, bits),
        geometry["offset"] * bits, tuple(geometry["storage_shape"] if full_write else geometry["shape"]),
        tuple(stride * bits for stride in geometry["strides"]), bits, parse_dtype_code(value["dtype"]),
    )
    version = value.get("state_version")
    parent = backing.get((value["producer"], str(value["output"])))
    if parent is not None:
        allocation, parent_region = parent
        layout = replace(layout, alloc_id=allocation.alloc_id, alloc_align_bits=allocation.alloc_align_bits,
                         alloc_bits=allocation.alloc_bits)
        version = parent_region.version if version is None else version
    first, end = layout.bounds()
    if parent is not None:
        first, end = max(first, parent_region.start_bits), min(end, parent_region.end_bits)
    return layout, AuthorizedBitRegion(value["producer"], str(value["output"]), version or 0, first, end)


def _view_value(value: LoweringValue, view: BitAffineLayout, name: str) -> LoweringValue:
    if all(bits % view.elem_bits == 0 for bits in (view.offset_bits, *view.strides_bits)):
        layout = TensorLayout(view.shape, tuple(stride // view.elem_bits for stride in view.strides_bits),
                              view.offset_bits // view.elem_bits, tuple(value["storage_shape"]))
    else:
        layout = TensorLayout.contiguous(view.shape)
    repeats = value.get("repeats")
    if repeats is None:
        repeats = 1
    return {
        **value, "layout": layout.to_dict(), "shape": list(view.shape), "logical_shape": view.shape,
        "dtype": view.dtype.value, "bytes": view.payload_bytes,
        "read_bytes": view.payload_bytes * repeats, "consumer_field": name,
        "layout_kind": "ND" if view.dense else "strided",
    }


def _write_target(
    op: OpSpec, declaration: AffinePortRealization, produced: Mapping[_PortKey, LoweringValue],
    predecessors: frozenset[str], backing: Mapping[_PortKey, tuple[BitAffineLayout, AuthorizedBitRegion]],
) -> tuple[Slot[BitAffineLayout], Slot[AuthorizedBitRegion], Slot[LoweringValue]]:
    if not declaration.write_target.present:
        return EMPTY_SLOT, EMPTY_SLOT, EMPTY_SLOT
    target = declaration.write_target.value
    candidate = produced.get((target.producer_op_id, target.producer_port_name))
    if target.producer_op_id not in predecessors or candidate is None:
        raise ModelingError(f"affine_write_target_unbound:{op.op_id}:{declaration.port_name}")
    layout, auth = _producer_layout(candidate, backing)
    if target.version.present and auth.version != target.version.value:
        raise ModelingError(f"affine_write_target_version_mismatch:{op.op_id}:{declaration.port_name}")
    return Slot.of(layout), Slot.of(auth), Slot.of(candidate)


def _expand_affine_transfer(
    op: OpSpec, port: str, stages: tuple[AffineTransfer, ...], value: LoweringValue,
    destination: Slot[LoweringValue], controls: tuple[str, ...], by_id: dict[str, OpSpec],
    edges: dict[str, _Edges], values: dict[str, _Values], transfers: dict[str, AffineTransfer],
    inputs: dict[str, _Values], expanded: list[OpSpec], readers: _ReadersByVersion,
    *, after_call: bool = False,
) -> LoweringValue:
    previous: AffineTransfer | None = None
    for index, stage in enumerate(stages):
        phase = "after" if after_call else "before"
        op_id = f"{op.op_id}.affine.{phase}.{port}.{index}"
        if op_id in by_id:
            raise ModelingError(f"duplicate_affine_occurrence:{op_id}")
        if previous is not None:
            source_auth = AuthorizedBitRegion(value["producer"], str(value["output"]), previous.destination_version,
                                              *previous.destination.bounds())
            stage = replace(stage, source=replace(stage.source, alloc_id=previous.destination.alloc_id),
                            source_version=source_auth.version, source_auth=Slot.of(source_auth))
        target = stage.destination
        if not target.alloc_id:
            target = replace(target, alloc_id=f"{op_id}.output")
        stage = replace(stage, destination=target, consumer_op_id=op.op_id)
        shape = target.shape
        inputs[op_id] = (_view_value(value, stage.source, "src"),)
        write_target = destination.present and stage.destination_version > 0
        backing = destination.value if write_target else None
        result = typed_value(
            producer=op_id, output="output", dtype=target.dtype.value, shape=shape, layout_kind="ND",
            role="output", source="affine_materialization", state_version=stage.destination_version,
            alias_of=target.alloc_id if write_target else "",
            write_bytes=target.payload_bytes,
        )
        if backing is not None:
            result["storage_shape"] = backing["storage_shape"]
            result["storage_bytes"] = backing["storage_bytes"]
        values[op_id] = (_view_value(result, target, "output"),)
        read, write = stage.source.payload_bytes, target.payload_bytes
        data: tuple[str, ...] = (value["producer"],)
        waits: tuple[str, ...] = ()
        if backing is not None:
            data = tuple(dict.fromkeys((*data, backing["producer"]), True))
            outstanding = readers.pop((target.alloc_id, stage.destination_version - 1), None)
            predecessors = controls if outstanding is None else (*controls, *outstanding)
            waits = tuple(dict.fromkeys((dep for dep in predecessors if dep not in data), True))
        readers.setdefault((stage.source.alloc_id, stage.source_version), {})[op_id] = None
        glue = OpSpec(
            op_id, _AFFINE_FAMILIES[stage.kind], op.phase, op.stage, op.layer, op.requests, shape, shape, shape, shape,
            hbm_bytes=read + write, mte2_bytes=read, mte3_bytes=write,
            vector_ops=prod(shape) if stage.kind == "Cast" else 0,
            deps=data, dtype=target.dtype.value, layout="ND", stream=op.stream, capture=op.capture, precision_abi=EMPTY_SLOT,
            ports=OpPortContract(materialized=Slot.of(True)),
        )
        edges[op_id] = data, waits
        by_id[op_id] = glue
        transfers[op_id] = stage
        expanded.append(glue)
        value = values[op_id][0]
        previous = stage
    return value


def _record_affine_readers(
    op_id: str, operands: _Values, produced: Mapping[_PortKey, LoweringValue],
    backing: Mapping[_PortKey, tuple[BitAffineLayout, AuthorizedBitRegion]],
    transfers: Mapping[str, AffineTransfer], readers: _ReadersByVersion,
) -> None:
    for operand in operands:
        key = operand["producer"], str(operand["output"])
        if (transfer := transfers.get(key[0])) is not None:
            version = transfer.destination.alloc_id, transfer.destination_version
        elif (value := produced.get(key)) is not None:
            state = value.get("state_version")
            if (parent := backing.get(key)) is not None:
                allocation, region = parent
                version = allocation.alloc_id, region.version if state is None else state
            else:
                version = value.get("alias_of") or value["value_id"], state or 0
        else:
            continue
        readers.setdefault(version, {})[op_id] = None


def prepare_affine_ports(
    entry: RankOps, by_id: dict[str, OpSpec], values: dict[str, _Values], edges: dict[str, _Edges],
    bind_inputs: _BindInputs, structural_aliases: frozenset[str], legacy_glue: Mapping[str, MaterializeGlueOpWitness],
) -> AffineRankRewrite:
    if not has_affine_ports(entry):
        return AffineRankRewrite(entry.ops, {}, {}, {}, {})
    inputs: dict[str, _Values] = {}
    transfers: dict[str, AffineTransfer] = {}
    verdicts: dict[tuple[str, str], LegalizationVerdict] = {}
    absorbed: defaultdict[str, list[AbsorbedByFusedKernelWitness]] = defaultdict(list)
    expanded: list[OpSpec] = []
    copies: dict[_AffineCopyKey, LoweringValue] = {}
    published: dict[_PortKey, LoweringValue] = {}
    completed_writes: dict[str, str] = {}
    produced = {(op_id, str(value["output"])): value for op_id, outputs in values.items() for value in outputs}
    backing: dict[_PortKey, tuple[BitAffineLayout, AuthorizedBitRegion]] = {}
    versions: dict[str, int] = {}
    readers: _ReadersByVersion = {}
    track_readers = any(port.write_target.present for op in entry.ops for port in op.ports.affine_realizations)
    for op in entry.ops:
        data, controls = edges[op.op_id]
        structural = _structural_op(op, structural_aliases, legacy_glue)
        after: list[tuple[str, tuple[AffineTransfer, ...], LoweringValue, Slot[LoweringValue]]] = []
        if op.ports.affine_realizations or any(dep in completed_writes for dep in (*data, *controls)):
            bound = list(bind_inputs(op, data, values, by_id))
            original_producers = [value["producer"] for value in bound]
            indices: defaultdict[str, list[int]] = defaultdict(list)
            for index, value in enumerate(bound):
                indices[_operand_name(value)].append(index)
                if (new := published.get((value["producer"], str(value["output"])))) is not None:
                    bound[index] = {**new, "consumer_field": _operand_name(value)}
            formal_ports = {declaration.port_name for declaration in op.ports.affine_realizations}
            replaced_inputs: set[int] = set()
            for declaration in op.ports.affine_realizations:
                if declaration.operand_port and len(indices[declaration.operand_port]) == 1:
                    source_index, = indices[declaration.operand_port]
                    indices[declaration.port_name].append(len(bound))
                    bound.append(bound[source_index])
                    original_producers.append(original_producers[source_index])
                    if declaration.operand_port not in formal_ports:
                        replaced_inputs.add(source_index)
            data_predecessors = frozenset(data)
            predecessors = data_predecessors.union(controls)
            controls = tuple(dict.fromkeys((*controls, *(completed_writes[dep] for dep in (*data, *controls)
                                                         if dep in completed_writes)), True))
            retained = [dep for dep in data if dep not in frozenset(original_producers)]
            for declaration in op.ports.affine_realizations:
                if (structural and declaration.intent == "view_write"
                        and op.ports.materialization_reason.text_or("") == "caller_owned_output"):
                    declaration = replace(declaration, intent="copy_into")
                name = declaration.port_name
                key = op.op_id, name
                if len(indices[name]) != 1 or key in verdicts:
                    raise ModelingError(f"affine_consumer_port_not_unique:{op.op_id}:{name}")
                index, = indices[name]
                operand = bound[index]
                original = produced.get((operand["producer"], str(operand["output"])))
                if original is None:
                    raise ModelingError(f"affine_producer_port_unbound:{op.op_id}:{name}")
                source, auth = _producer_layout(original, backing)
                target, target_auth, target_value = _write_target(op, declaration, produced, predecessors, backing)
                if auth.version < (versions.get(source.alloc_id) or 0) or (
                    target.present and target_auth.value.version < (versions.get(target.value.alloc_id) or 0)
                ):
                    raise ModelingError(f"affine_stale_producer_version:{op.op_id}:{name}")
                required_dtype = (
                    declaration.required_dtype
                    if isinstance(declaration.required_dtype, DTypeCode)
                    else source.dtype
                )
                verdict = legalize_affine_edge(source, auth, ConsumerPortContract(
                    op.op_id, name, required_dtype, declaration.required_align_bits,
                    accepts_strided=declaration.accepts_strided, realization=Slot.of(declaration),
                ), write_layout=target, write_auth=target_auth)
                if isinstance(verdict, ExplicitCapabilityGap):
                    raise ModelingError(f"affine_legalization:{op.op_id}:{name}:{verdict.reason}")
                if isinstance(verdict, AbsorbedByFusedKernelWitness):
                    layout, _ = _producer_layout(operand, backing)
                    verdict = replace(verdict, operand_geometry=Slot.of(layout.geometry))
                    absorbed[op.op_id].append(verdict)
                    bound[index] = {**operand, "state_version": auth.version}
                elif isinstance(verdict, AliasZeroCopyWitness):
                    bound[index] = _view_value(operand, verdict.layout, name)
                else:
                    stages = verdict.before_stages
                    cache_key = _AffineCopyKey(declaration.shared_temporary, auth, stages,
                                               (entry.replica, op.stage, op.stream or "main"), op.capture)
                    reusable = bool(declaration.shared_temporary) and not target.present
                    realized = copies.get(cache_key) if reusable else None
                    if realized is None:
                        immediate_target = EMPTY_SLOT if verdict.after_stages else target_value
                        realized = _expand_affine_transfer(op, name, stages, operand, immediate_target, controls, by_id,
                                                           edges, values, transfers, inputs, expanded, readers)
                        produced[realized["producer"], str(realized["output"])] = realized
                        if target.present and not verdict.after_stages:
                            versions[target.value.alloc_id] = stages[-1].destination_version
                        if reusable:
                            copies[cache_key] = realized
                    if verdict.after_stages:
                        packed = transfers[realized["producer"]].destination
                        version = verdict.after_stages[0].source_version
                        mutation = _view_value(typed_value(
                            producer=op.op_id, output=name, dtype=packed.dtype, shape=packed.shape,
                            layout_kind="ND", role="output", source="affine_parent_mutation", state_version=version,
                            alias_of=packed.alloc_id, write_bytes=packed.payload_bytes,
                        ), packed, name)
                        outputs = values[op.op_id]
                        if any(value["output"] == name for value in outputs):
                            values[op.op_id] = tuple(mutation if value["output"] == name else value for value in outputs)
                        else:
                            values[op.op_id] = (*outputs, mutation)
                        source_auth = AuthorizedBitRegion(op.op_id, name, version, *packed.bounds())
                        after_stages = (replace(verdict.after_stages[0], source=packed,
                                                source_auth=Slot.of(source_auth)), *verdict.after_stages[1:])
                        after.append((name, after_stages, mutation, target_value))
                    bound[index] = {**realized, "consumer_field": name}
                verdicts[key] = verdict
            edges[op.op_id] = tuple(dict.fromkeys((
                *(value["producer"] for index, (value, previous) in enumerate(zip(bound, original_producers, strict=True))
                  if index not in replaced_inputs and previous in data_predecessors),
                *retained,
            ), True)), controls
            inputs[op.op_id] = tuple(value for index, value in enumerate(bound) if index not in replaced_inputs)
        if structural and len(data) == 1:
            views = tuple(value for value in values[op.op_id] if not value["materialized"])
            if views:
                operands = inputs[op.op_id] if op.op_id in inputs else bind_inputs(op, data, values, by_id)
                named = {value["output"]: value for value in operands}
                for value in views:
                    parent = operands[0] if len(operands) == 1 else named.get(value["output"])
                    if parent is not None and parent["dtype"] == value["dtype"] and "layout" in parent:
                        transfer = transfers.get(parent["producer"])
                        if transfer is None:
                            backing[op.op_id, str(value["output"])] = _producer_layout(parent, backing)
                        else:
                            backing[op.op_id, str(value["output"])] = transfer.destination, AuthorizedBitRegion(
                                parent["producer"], str(parent["output"]), transfer.destination_version,
                                *transfer.destination.bounds(),
                            )
        if track_readers and data and not structural:
            operands = inputs[op.op_id] if op.op_id in inputs else bind_inputs(op, data, values, by_id)
            _record_affine_readers(op.op_id, operands, produced, backing, transfers, readers)
        expanded.append(op)
        for name, stages, mutation, target_value in after:
            prior = completed_writes.get(op.op_id)
            waits = controls if prior is None else (*controls, prior)
            result = _expand_affine_transfer(op, name, stages, mutation, target_value, waits, by_id,
                                             edges, values, transfers, inputs, expanded, readers, after_call=True)
            transfer = transfers[result["producer"]]
            versions[transfer.destination.alloc_id] = transfer.destination_version
            produced[result["producer"], str(result["output"])] = result
            published[op.op_id, name] = result
            completed_writes[op.op_id] = result["producer"]
    return AffineRankRewrite(tuple(expanded), inputs, transfers, verdicts,
                             {owner: tuple(witnesses) for owner, witnesses in absorbed.items()})


def has_affine_ports(entry: RankOps) -> bool:
    return any(op.ports.affine_realizations for op in entry.ops)


def bind_affine_transfer(
    transfer: AffineTransfer, snapshot: CannAbiSnapshot, soc_arch: str, *, ideal: bool = False,
) -> ResolvedAbiCapability:
    anchor = transfer.aclnn_symbol
    if not ideal and (
        soc_arch != snapshot.soc_arch or not snapshot.entries or (
            anchor not in snapshot.available_symbols and anchor not in {cann_symbols.Contiguous, cann_symbols.Slice}
        )
    ):
        raise ModelingError(f"affine_device_abi_unavailable:{soc_arch}:{transfer.kind}:{anchor}")
    source = _SLICE_CALL_REF if transfer.aclnn_symbol == cann_symbols.Slice else _AFFINE_SOURCE_REFS[transfer.kind]
    implementation = cann_symbols.Cast if transfer.kind == "Cast" else cann_symbols.InplaceCopy
    return ResolvedAbiCapability(
        implementation, anchor, True, EMPTY_SLOT, cann_symbols.CANN_CALL_NAMESPACE,
        "ideal_hardware_primitive" if ideal else "auto_default", EMPTY_SLOT,
        upstream_source_ref=f"{_CONTIGUOUS_REF.repository}@{_CONTIGUOUS_REF.revision}:{source}", abi_id=transfer.aclnn_symbol,
        abi_verification_basis="theoretical_hardware_envelope" if ideal else "range_inferred_shipping",
        device_kernel_expansion=(transfer.kind,),
    )


def affine_leaf_spec(transfer: AffineTransfer) -> VectorNormKernelSpec:
    return VectorNormKernelSpec(
        variant="affine_transfer",
        rows=1, width=prod(transfer.destination.shape),
        input_dtype=transfer.source.dtype, output_dtype=transfer.destination.dtype,
        affine_transfer=Slot.of(transfer),
    )


def affine_parent_id(kernel: PhysicalKernelOp) -> str:
    if kernel.spec.kind == "vector_norm" and kernel.spec.affine_transfer.present:
        return kernel.spec.affine_transfer.value.consumer_op_id or kernel.occurrence_key[-1]
    return kernel.occurrence_key[-1]


def seal_affine_inputs(kernel: PhysicalKernelOp, rewrite: AffineRankRewrite) -> PhysicalKernelOp:
    op_id = kernel.occurrence_key[-1]
    if (transfer := rewrite.transfers.get(op_id)) is not None:
        source, target = transfer.source, transfer.destination
        return replace(
            kernel,
            inputs=(replace(kernel.inputs[0], affine_view=Slot.of(source), affine_version=Slot.of(transfer.source_version)),),
            outputs=(replace(kernel.outputs[0], affine_view=Slot.of(target),
                             affine_version=Slot.of(transfer.destination_version)),),
            output_address_runs=(OutputAddressRunBinding(PortName("output"), affine_output_runs(target)),),
        )
    if op_id not in rewrite.inputs:
        return kernel
    layouts = list(kernel.inputs)
    for index, port in enumerate(kernel.input_ports):
        verdict = rewrite.verdicts.get((op_id, port.port_name))
        if isinstance(verdict, AliasZeroCopyWitness):
            layouts[index] = replace(layouts[index], affine_view=Slot.of(verdict.layout),
                                     affine_version=Slot.of(verdict.auth.version))
        elif (copied := rewrite.transfers.get(port.producer_op_id)) is not None:
            layouts[index] = replace(layouts[index], affine_view=Slot.of(copied.destination),
                                     affine_version=Slot.of(copied.destination_version))
    return replace(kernel, inputs=tuple(layouts))


def affine_transfer_demands(
    entry: RankOps, rewrite: AffineRankRewrite, owner_die: Callable[[int, int], int],
) -> Iterable[SubgraphDemandEntry]:
    for op in rewrite.ops:
        if (transfer := rewrite.transfers.get(op.op_id)) is None:
            continue
        target = transfer.destination
        owner = entry.replica, op.stage, owner_die(entry.replica, op.stage)
        casts = prod(target.shape) if transfer.kind == "Cast" else 0
        yield SubgraphDemandEntry(
            *owner, op.op_id, f"{op.op_id}:affine:output",
            required_aiv_ops=casts, required_payload_bytes=target.payload_bytes,
            address_runs=affine_output_runs(target),
            semantic_work=(SemanticWorkItem(
                f"{op.op_id}:cast", "vector_alu", transfer.source.dtype, casts, ("aiv_simd", "aiv_simt"),
                replica=owner[0], pp_stage=owner[1], die=owner[2],
            ),) if casts else (),
            precision_transitions=(PrecisionTransition(transfer.source.dtype, target.dtype),) if casts else (),
            payload_dtype=target.dtype, payload_shape=Slot.of(target.shape), bound_output_port="output",
        )


_NIGHTLY_ALLREDUCE_TENSOR_MOVE_MIN_BYTES = 393_216
_NIGHTLY_SK_PLACEHOLDERS_PER_BOUNDARY = 2
_NIGHTLY_SK_DAV_BY_ARCH: Mapping[str, str] = MappingProxyType({"A3": "2201", "A5": "3510"})
_NIGHTLY_TENSOR_MOVE_DTYPES = frozenset({"bf16", "fp16", "fp32"})
_NIGHTLY_MOE_NORM_FAMILIES = frozenset({"rmsnorm", "add_rmsnorm", "rmsnorm_quant", "add_rmsnorm_quant"})
_NIGHTLY_SK_MARKER_SHAPE = (1,)
_NIGHTLY_SK_MARKER_BYTES = 2


def _nightly_sk_marker_op(
    anchor: OpSpec, *, op_id: str, symbol: str, control_dep: str,
) -> OpSpec:
    dtype = DTypeCode.BF16
    in_geo = (TensorGeometry(PortName("x"), Slot.of(dtype), Slot.of(_NIGHTLY_SK_MARKER_SHAPE)),)
    out_geo = (TensorGeometry(PortName("out"), Slot.of(dtype), Slot.of(_NIGHTLY_SK_MARKER_SHAPE)),)
    port_in = TensorPortContract(
        "x", "ND", dtype, _NIGHTLY_SK_MARKER_SHAPE, _NIGHTLY_SK_MARKER_SHAPE,
        _NIGHTLY_SK_MARKER_BYTES, _NIGHTLY_SK_MARKER_BYTES,
    )
    port_out = TensorPortContract(
        "out", "ND", dtype, _NIGHTLY_SK_MARKER_SHAPE, _NIGHTLY_SK_MARKER_SHAPE,
        _NIGHTLY_SK_MARKER_BYTES, _NIGHTLY_SK_MARKER_BYTES,
    )
    semantics = VectorSemantics(
        inputs=((PortName("x"), port_in),),
        terms=(VectorTermBinding("marker", "indexed_move", "copy", ("x",), _NIGHTLY_SK_MARKER_SHAPE, dtype),),
        outputs=((PortName("marker"), port_out),),
    )
    controls = (ControlEdgeRecord(NodeId(control_dep)),) if control_dep else ()
    return OpSpec(
        op_id=op_id, deps=(), stage=anchor.stage, layer=anchor.layer, requests=anchor.requests,
        family="elementwise", phase=anchor.phase, recipe=symbol,
        semantic_shape=_NIGHTLY_SK_MARKER_SHAPE, local_shape=_NIGHTLY_SK_MARKER_SHAPE,
        padded_shape=_NIGHTLY_SK_MARKER_SHAPE, launch_shape=_NIGHTLY_SK_MARKER_SHAPE,
        dtype="bf16", stream=anchor.stream, capture=anchor.capture,
        ports=OpPortContract(
            tensor_inputs=in_geo, tensor_outputs=out_geo,
            control_edges=Slot.of(controls) if controls else EMPTY_SLOT,
        ),
        execution=OpExecutionContract(lowering=OpLoweringContract(
            native_kind=Slot.of(SymbolName(symbol)),
            native_kinds=(SymbolName(symbol),),
            native_implementation=Slot.of(NativeCallDeclaration(
                abi_id=Slot.of(symbol), inputs=in_geo, outputs=out_geo, native_kinds=(symbol,),
            )),
        )),
        semantics=Slot.of(semantics),
        precision_abi=EMPTY_SLOT,
    )


def _nightly_allreduce_tensor_move_op(allreduce: OpSpec) -> OpSpec:
    shape = allreduce.local_shape
    dtype_code = DTypeCode(allreduce.dtype)
    payload_bytes = round(prod(shape) * dtype_bytes(allreduce.dtype))
    producer = allreduce.deps[0]
    producer_port = (
        Slot.of(allreduce.ports.input_bindings.value[0].port)
        if allreduce.ports.input_bindings.present and allreduce.ports.input_bindings.value
        else EMPTY_SLOT
    )
    in_geo = (TensorGeometry(
        PortName("x"), Slot.of(dtype_code), Slot.of(shape),
        producer=Slot.of(NodeId(producer)),
        producer_port=producer_port,
    ),)
    out_geo = (TensorGeometry(PortName("out"), Slot.of(dtype_code), Slot.of(shape)),)
    port_in = TensorPortContract("x", "ND", dtype_code, shape, shape, payload_bytes, payload_bytes)
    port_out = TensorPortContract("out", "ND", dtype_code, shape, shape, payload_bytes, payload_bytes)
    semantics = VectorSemantics(
        inputs=((PortName("x"), port_in),),
        terms=(VectorTermBinding("copied", "indexed_move", "copy", ("x",), shape, dtype_code),),
        outputs=((PortName("copied"), port_out),),
    )
    return OpSpec(
        op_id=f"{allreduce.op_id}.nightly_tensor_move", deps=allreduce.deps,
        stage=allreduce.stage, layer=allreduce.layer, requests=allreduce.requests,
        family="tensor_copy", phase=allreduce.phase, recipe="nightly_allreduce_tensor_move",
        semantic_shape=shape, local_shape=shape, padded_shape=shape, launch_shape=shape,
        hbm_bytes=float(payload_bytes + payload_bytes),
        mte2_bytes=float(payload_bytes), mte3_bytes=float(payload_bytes),
        dtype=allreduce.dtype, stream=allreduce.stream, capture=allreduce.capture,
        ports=OpPortContract(
            input_shape=Slot.of(shape), output_shape=Slot.of(shape),
            input_bindings=allreduce.ports.input_bindings,
            tensor_inputs=in_geo, tensor_outputs=out_geo,
        ),
        execution=OpExecutionContract(lowering=OpLoweringContract(
            aclnn_symbol=Slot.of(SymbolName(cann_symbols.InplaceCopy)),
            native_kind=Slot.of(SymbolName("TensorMove")),
            native_kinds=(SymbolName("TensorMove"),),
            native_implementation=Slot.of(NativeCallDeclaration(
                abi_id=Slot.of("TensorMove"), inputs=in_geo, outputs=out_geo, native_kinds=("TensorMove",),
            )),
        )),
        semantics=Slot.of(semantics),
        precision_abi=EMPTY_SLOT,
    )


def apply_release_track_isolation(
    ops: tuple[OpSpec, ...],
    *,
    soc_arch: str,
    feature_plan: ResolvedFeaturePlan,
    stack_revision: str,
) -> tuple[OpSpec, ...]:
    """Emit verified Nightly-only (9.3.0.P253) runtime kernels; keep RC1 (9.3.0.P257) untouched."""
    if stack_revision != StackReleasePin.ASCEND_NIGHTLY.value or soc_arch not in _NIGHTLY_SK_DAV_BY_ARCH:
        return ops
    work = list(ops)

    # 1. Nightly-only pre-hcom_allReduce_ staging TensorMove for payloads >= 384 KiB.
    staged: list[OpSpec] = []
    for op in work:
        if (op.family in {"allreduce", "tp_allreduce"}
                and op.local_shape
                and op.dtype in _NIGHTLY_TENSOR_MOVE_DTYPES
                and len(op.deps) == 1
                and prod(op.local_shape) * dtype_bytes(op.dtype) >= _NIGHTLY_ALLREDUCE_TENSOR_MOVE_MIN_BYTES):
            tm_op = _nightly_allreduce_tensor_move_op(op)
            staged.append(tm_op)
            rewired_ports = (
                replace(op.ports, input_bindings=Slot.of((PortBindingRecord(NodeId(tm_op.op_id), PortName("out")),)))
                if op.ports.input_bindings.present
                else op.ports
            )
            staged.append(replace(op, deps=(tm_op.op_id,), ports=rewired_ports))
        else:
            staged.append(op)
    work = staged

    # 2. Nightly-only MSO SuperKernel scope/placeholder markers under captured MSO.
    if not (
        feature_plan.moe.multistream_overlap_shared_expert
        and feature_plan.capture.capture_mode != "NONE"
        and not feature_plan.capture.raw_eager_baseline
    ):
        return tuple(work)
    dav = _NIGHTLY_SK_DAV_BY_ARCH[soc_arch]
    begin_sym = f"sk_scope_kernel_begin_dav_{dav}"
    placeholder_sym = f"sk_placeholder_kernel_dav_{dav}"
    end_sym = f"sk_scope_kernel_end_dav_{dav}"

    entry_inserts: dict[int, tuple[str, ...]] = {}
    exit_inserts: dict[int, tuple[str, ...]] = {}
    for exit_idx, op in enumerate(work):
        if op.recipe != "expert_add":
            continue
        key = (op.stage, op.layer, op.phase)
        norm_idx = -1
        for idx in range(exit_idx - 1, -1, -1):
            candidate = work[idx]
            if (candidate.stage, candidate.layer, candidate.phase) != key:
                break
            if candidate.family in _NIGHTLY_MOE_NORM_FAMILIES:
                norm_idx = idx
                break
        if norm_idx < 0 or norm_idx + 1 >= exit_idx:
            continue
        entry_inserts[norm_idx + 1] = (begin_sym, *(placeholder_sym,) * _NIGHTLY_SK_PLACEHOLDERS_PER_BOUNDARY)
        exit_inserts[exit_idx] = (*(placeholder_sym,) * _NIGHTLY_SK_PLACEHOLDERS_PER_BOUNDARY, end_sym)

    if not entry_inserts and not exit_inserts:
        return tuple(work)

    out: list[OpSpec] = []
    for idx, op in enumerate(work):
        prev_id = out[-1].op_id if out else ""
        added_tail = ""
        for tag, table in (("entry", entry_inserts), ("exit", exit_inserts)):
            if idx not in table:
                continue
            cursor = prev_id
            for seq, sym in enumerate(table[idx]):
                marker = _nightly_sk_marker_op(
                    op, op_id=f"{op.op_id}.nightly_{tag}_sk_{seq}", symbol=sym, control_dep=cursor,
                )
                out.append(marker)
                cursor = marker.op_id
            added_tail = cursor
            prev_id = cursor
        if added_tail:
            existing = op.ports.control_edges.value_or(())
            op = op.with_ports(replace(
                op.ports, control_edges=Slot.of((*existing, ControlEdgeRecord(NodeId(added_tail)))),
            ))
        out.append(op)
    return tuple(out)
