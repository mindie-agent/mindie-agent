# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Representation conversions and structural kernel fusion.


[Role] Lower semantic tensor producers into software-selected device operators.
[Invariants] A low-precision input has a producer for payload and scales.
  Fusion removes intermediate traffic but preserves live residual outputs.
  Source planners own their conversions and kernel boundaries; generic passes
  do not rewrite those declared implementations.
  Passes match tensor contracts and dependencies, never model names.
[Timeouts & Locks] Linear passes over an active graph, no I/O or locks.
[Side-Effect Policy] Returns new immutable operators.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, TypedDict, Unpack

from mindie_agent.contracts.stage_e_admission import StackReleasePin
from mindie_agent.sim.catalog.ops import vector_op
from mindie_agent.sim.compose.bindings import binding_origin
from mindie_agent.sim.ir import ResolvedFeaturePlan, op_enums
from mindie_agent.sim.ir.bindings import NodeId, PortName
from mindie_agent.sim.ir.domain_types import dtype_flop_entries
from mindie_agent.sim.ir.feature_plan import CaptureSegmentKey
from mindie_agent.sim.ir.leaf_specs import group_quant_work
from mindie_agent.sim.ir.op_contracts import OpPortContract, OpQuantContract, PortBindingRecord
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.op_extended_contracts import OperandExecutionDeclaration
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.norm_quant_rewrite import (
    _norm_quant_domain,
    norm_quant,
    residual_norm,
)
from mindie_agent.sim.prediction.frontend.shared_expert_builders import lower_shared_experts
from mindie_agent.sim.prediction.lowering import is_raw_eager
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.hardware import Hardware
from mindie_agent.sim.schema.json_codec import FrozenJsonMapping, declared_field
from mindie_agent.sim.schema.operators import OpSpec, replace_input_ports
from mindie_agent.sim.schema.stack import STACK_HOOKS, StackValue

from .fusion_regions import fold_fusion_execution
from .program.implementation_audit import (
    capture_segment_key,
)
from .rewrite_mhc_rules import (
    MHC_DEFAULT_CUTOFF_ROWS,
    gdn_projection_overlap,
    kda_in_kernel_l2norm,
    mhc_boundary_fusion_overlap,
    qkv_norm_rope_fusion,
    users_map,
)
from .sharding.ffn_rules import (
    activation_quant_fusion,
    gmm_swiglu_quant_fusion,
    moe_tail_residual_fusion,
)
from .sharding.local_tp import tp_mc2_overlap_fusion
from .values.rewrite import rewire_replacements
from .values.typed import LoweringValue, produced_values
from .values.uses import producer_input_values

if TYPE_CHECKING:
    from .frontend.software_bindings import Selection

    class _ApplyMatrixWrapper(Protocol):
        def __call__(
            self, ops: Sequence[OpSpec], implementation: str, options: _MatrixWrapperOptions,
            runtime: Software, /, *, local_tokens: int | None,
        ) -> tuple[OpSpec, ...]: ...

    class _ApplyMxMatrix(Protocol):
        def __call__(
            self, ops: Sequence[OpSpec], selection: Selection, /, *, local_tokens: int | None,
        ) -> tuple[OpSpec, ...]: ...


CaptureAssignment = tuple[bool | None, CaptureSegmentKey | None]
CaptureState = dict[str, CaptureAssignment]

_LoweringPass = Callable[[Sequence[OpSpec], str], Sequence[OpSpec]]


class _LoweringOptions(TypedDict, total=False):
    passes: Mapping[str, _LoweringPass] | None
    resource_fusion: bool
    local_tokens: int | None
    skip_passes: Collection[str]
    preactivated: bool
    machine: Hardware | Mapping[str, StackValue] | None
    feature_plan: ResolvedFeaturePlan | None


TORCH_COMPILE_PASSES = frozenset({
    "norm_quant",
    "activation_quant",
    "gmm_swiglu_quant",
    "moe_tail_residual",
})
NPUGRAPH_EX_PASSES = frozenset({
    "gmm_swiglu_quant",
    "moe_tail_residual",
})


# A selected source subgraph owns its own kernel boundaries.  A generic rewrite
# of the same operators is refused instead of being applied before that source.
#: Generic passes whose fusion domain overlaps an explicitly selected native
#: group.  Members of those groups are excluded from the generic rewrite; other
#: independent groups in the same graph remain eligible.
NATIVE_EXCLUSION_ROLES = MappingProxyType({
    "activation_quant": frozenset({
        "situ_quant", "grouped_gate_up_situ_quant",
        "grouped_gate_up_activation_quant"}),
    "mhc_boundary_pr": frozenset({"hc_pre", "hc_post"}),
    "mhc_boundary_ideal": frozenset({"hc_pre", "hc_post"}),
})


class _MatrixWrapperOptions:
    def __init__(self, options: Mapping[str, StackValue]) -> None:
        raw = options.get("projection_recipes", ())
        if not isinstance(raw, (list, tuple)):
            raise ModelingError("operator_array_expected:projection_recipes")
        recipes: list[str] = []
        for recipe in raw:
            if not isinstance(recipe, str):
                raise ModelingError("operator_text_expected:projection_recipes")
            recipes.append(recipe)
        self.projection_recipes = tuple(recipes)

    def text_list(self, key: str) -> tuple[str, ...]:
        if key == "projection_recipes":
            return self.projection_recipes
        raise ModelingError(f"matrix_wrapper_unknown_option:{key}")


def _native_group_members(ops: Sequence[OpSpec], roles: Collection[str]) -> frozenset[str]:
    """Members of declared native groups whose role is explicitly selected."""
    if not roles:
        return frozenset()
    from .fusion_regions import resolve_subgraph_groups
    members: set[str] = set()
    for declaration, group in resolve_subgraph_groups(ops):
        if declaration.get("role") in roles:
            members.update(op.op_id for op in group)
    return frozenset(members)


def _rewrite_outside_native_groups(
    fn: _LoweringPass,
    ops: Sequence[OpSpec],
    source_dtype: str,
    excluded: Collection[str],
) -> list[OpSpec]:
    """Run one generic pass with selected native-group members left intact."""
    kept = [op for op in ops if op.op_id not in excluded]
    transformed = list(fn(kept, source_dtype))
    transformed_by_id = {op.op_id: op for op in transformed}
    replacement_of: dict[str, str] = {}
    for op in transformed:
        for origin in op.execution.fusion.fused_origin_scopes:
            if origin.op_id not in transformed_by_id:
                replacement_of.setdefault(origin.op_id, op.op_id)
    rebuilt = []
    for op in ops:
        if op.op_id in transformed_by_id:
            rebuilt.append(transformed_by_id[op.op_id])
        elif op.op_id in excluded:
            rebuilt.append(op)
    seen = {op.op_id for op in rebuilt}
    rebuilt.extend(op for op in transformed if op.op_id not in seen)
    aliased = []
    for op in rebuilt:
        deps = tuple({replacement_of.get(dep, dep): None for dep in op.deps})
        aliased.append(replace(op, deps=deps) if deps != op.deps else op)
    # If a reader still names a rewritten-away member and the pass declared no
    # replacement for it, keep the original declared graph.
    removed = {op.op_id for op in kept} - set(transformed_by_id)
    if any(dep in removed for op in aliased for dep in op.deps):
        return list(ops)
    return aliased


_LOW_PRECISION_ACTIVATION_FORMATS = frozenset({
    "int8", "fp8", "fp8_e4m3", "fp8_e5m2", "fp4", "fp4_e2m1", "mxfp8", "mxfp4",
})
def _clean_float_matmul_stale_scales(op: OpSpec) -> tuple[OpSpec, bool]:
    """Clear activation scaling for a matrix with native floating-point inputs."""
    if op.execution.lowering.program_kind.text_or("") != "matmul":
        return op, False
    quant = op.quant
    act_fmt = quant.activation_format.value.value if quant.activation_format.present else op.dtype
    if act_fmt.lower().replace("-", "_") in _LOW_PRECISION_ACTIVATION_FORMATS:
        return op, False
    operands = op.execution.operands
    if operands.present and operands.value.activation_scale_in_mte2.present:
        op = op.with_execution(replace(
            op.execution, operands=Slot.of(replace(operands.value, activation_scale_in_mte2=EMPTY_SLOT)),
        ))
    return op.with_quant(replace(
        quant, activation_group_size=EMPTY_SLOT, activation_scale_format=EMPTY_SLOT,
        activation_scale_shape=EMPTY_SLOT, activation_scale_bytes=EMPTY_SLOT,
    )), True


@dataclass(frozen=True, slots=True)
class _ActivationScaleGeometry:
    group_size: int
    shape: tuple[int, ...]
    format: str
    byte_count: float


def _build_activation_quantizer_op(
    op: OpSpec,
    rows: int, cols: int, shape_rows: int, expected_rows: float, read_dtype: str,
    output_dtype: str, read_bytes: float, scale: _ActivationScaleGeometry,
) -> OpSpec:
    """Materialize one explicit dynamic activation-quantization op."""
    output = expected_rows * cols * dtype_bytes(output_dtype) + scale.byte_count
    vector = sum(group_quant_work(expected_rows, cols, scale.group_size))
    operands = op.execution.operands.value_or(OperandExecutionDeclaration())
    deps = op.deps[:operands.activation_concat_inputs.value_or(len(op.deps))]
    source = op.execution.lowering
    quantized = vector_op(
        op_id=op.op_id + ".quantize", deps=deps, stage=op.stage, layer=op.layer,
        requests=op.requests, elements=rows * cols, ops_per_element=0,
        vector_ops_override=Slot.of(vector), dtype=read_dtype, family="quantize",
        phase=op.phase, recipe="dynamic_quantize", shape=Slot.of((shape_rows, cols)),
        read_bytes_override=Slot.of(read_bytes), write_bytes_override=Slot.of(output),
        returns=("activation_scales",), capture=op.capture,
        execution=OpExecutionContract(
            token_work=OpTokenWorkContract(expected_rows=op.execution.token_work.expected_rows),
            lowering=OpLoweringContract(structure_block=source.structure_block, structure_role=source.structure_role),
            operands=Slot.of(OperandExecutionDeclaration(
                activation_concat_inputs=operands.activation_concat_inputs,
                activation_concat_shape=operands.activation_concat_shape,
            )),
        ),
        ports=OpPortContract(primary_output=Slot.of(PortName("payload"))),
        quant_contract=OpQuantContract(
            input_format=Slot.of(op_enums.parse_numeric_format(read_dtype)),
            output_format=Slot.of(op_enums.parse_numeric_format(output_dtype)), activation_group_size=Slot.of(scale.group_size),
            activation_scale_shape=Slot.of(scale.shape), activation_scale_format=Slot.of(op_enums.parse_scale_format(scale.format)),
            activation_scale_bytes=Slot.of(scale.byte_count),
        ),
    )
    return replace(quantized, stream=op.stream)



def activation_quantization(ops: Sequence[OpSpec], source_dtype: str) -> list[OpSpec]:
    result: list[OpSpec] = []
    conversions: dict[tuple[Hashable, ...], str] = {}
    by_id = {op.op_id: op for op in ops}
    outputs_by_id: dict[str, tuple[LoweringValue, ...]] = {}
    for op in ops:
        try:
            outputs_by_id[op.op_id] = produced_values(op)
        except ModelingError:
            outputs_by_id[op.op_id] = ()
    for op in ops:
        op, is_float_matmul = _clean_float_matmul_stale_scales(op)
        quant = op.quant
        kind = op.execution.lowering.program_kind
        program_kind = kind.text_or("")
        if (is_float_matmul or op.plan_required or program_kind != "matmul"
                or op.ports.activation_producer.present):
            # Selected callers or an earlier pass already produced this
            # low-precision payload and scales, or the MatMul consumes FLOAT
            # activations directly (never insert DynamicQuant/DynamicMxQuant).
            result.append(op)
            continue
        scale_bytes = quant.activation_scale_bytes
        scale_byte_count = scale_bytes.value_or(0.0)
        if not scale_byte_count:
            result.append(op)
            continue
        rows, _, cols = op.local_shape
        declared_expected_rows = op.execution.token_work.expected_rows
        expected_rows = declared_expected_rows.value_or(float(rows))
        shape_rows = int(math.ceil(expected_rows)) if expected_rows > 0 else 0
        output_dtype = quant.activation_format.value.value if quant.activation_format.present else op.dtype
        scale = _ActivationScaleGeometry(
            quant.activation_group_size.value_or(0),
            quant.activation_scale_shape.value_or(()),
            quant.activation_scale_format.text_or(""),
            scale_byte_count,
        )
        inputs = producer_input_values(op, outputs_by_id, source_dtype)
        if not inputs:
            raise ModelingError("activation_quantization_requires_typed_operand:" + op.op_id)
        input_value = inputs[0]
        read_dtype = str(input_value["dtype"])
        # A conversion has its own access plan.  It inherits representation,
        # not the matrix's repeats; the matrix repeats move to the payload.
        storage_shape = tuple(input_value.get("storage_shape") or ())
        logical_shape = tuple(input_value.get("logical_shape") or ())
        read_bytes: float | None
        if (storage_shape and logical_shape and storage_shape != logical_shape
                and expected_rows == storage_shape[0]):
            read_bytes = float(expected_rows * cols * dtype_bytes(read_dtype))
        else:
            read_bytes = input_value.get("base_read_bytes")
            if read_bytes is None:
                read_bytes = expected_rows * cols * dtype_bytes(read_dtype)
        # The cache key carries the complete conversion contract.  A new
        # batch/route/layer/phase must not reuse a conversion bound to another
        # live producer merely because its element count is equal.
        layout = input_value.get("layout")
        signature = (
            op.deps, op.stage, op.phase, op.layer, op.requests, op.stream,
            rows, cols, op.dtype, source_dtype, read_dtype, output_dtype,
            scale, declared_expected_rows.present, expected_rows,
            input_value.get("producer"), input_value.get("output"),
            tuple(layout.get("strides", ())) if layout is not None else (),
            layout.get("offset", 0) if layout is not None else 0,
            tuple(layout.get("storage_shape", ())) if layout is not None else (),
            input_value.get("state_version"), input_value.get("binding"),
            input_value.get("binding_name"), read_bytes,
        )
        if signature not in conversions:
            quantized = _build_activation_quantizer_op(
                op, rows, cols, shape_rows, expected_rows, read_dtype, output_dtype, read_bytes, scale,
            )
            source_id = input_value.get("producer") or (op.deps[0] if op.deps else "")
            output_port = input_value.get("output") or "output"
            source = by_id.get(source_id)
            # A sequence-parallel slice shares the gather's backing.
            # Its active read is already priced by the quantizer declaration.
            if not (source is not None and source.sharding.sequence_parallel.present
                    and source.ports.materialization.text_or("") == "view"):
                quantized = replace_input_ports(
                    quantized, (PortBindingRecord(NodeId(source_id), PortName(str(output_port))),),
                )
            result.append(quantized)
            conversions[signature] = quantized.op_id
        old_producer = input_value.get("producer") or (op.deps[0] if op.deps else "")
        operands = op.execution.operands.value_or(OperandExecutionDeclaration())
        partition_count = operands.activation_concat_inputs.value_or(0)
        converted_deps = set(op.deps[:partition_count]) if partition_count else {old_producer}
        retained_deps = tuple({conversions[signature]: None,
                               **{dep: None for dep in op.deps if dep not in converted_deps}})
        consumer = replace(
            op, deps=retained_deps,
            ports=replace(op.ports, activation_producer=Slot.of(NodeId(conversions[signature]))),
            execution=replace(op.execution, operands=Slot.of(replace(
                operands, activation_concat_inputs=EMPTY_SLOT, activation_concat_shape=EMPTY_SLOT,
            ))),
        )
        existing = tuple(
            port for port in op.ports.input_bindings.value_or(()) if port.producer.value not in converted_deps
        )
        producer = NodeId(conversions[signature])
        consumer = replace_input_ports(consumer, (
            *existing, PortBindingRecord(producer, PortName("payload")),
            PortBindingRecord(producer, PortName("activation_scales")),
        ))
        result.append(consumer)
    return result


NO_WORK = 0
LOCAL_REDUCTION_SHARDS = 1
NO_PORTS: Mapping[str, str] = MappingProxyType({})
COMPLETE_LOCAL_REDUCTION = "complete_local"
SCORE_RECIPES = frozenset({"index_scores", "batch_prefix_indexer"})


def online_indexer_topk(ops: Sequence[OpSpec], source_dtype: str) -> list[OpSpec]:
    """Opt-in algorithm; not an assertion about a CANN binary's workspace."""
    del source_dtype
    by_id, users = {item.op_id: item for item in ops}, users_map(ops)
    replacements, aliases, removed = {}, {}, set()
    for topk in ops:
        if (topk.recipe != "index_topk" or topk.plan_required
                or len(topk.deps) != LOCAL_REDUCTION_SHARDS):
            continue
        score = by_id.get(topk.deps[NO_WORK])
        if (score is None or score.plan_required
                or score.recipe not in SCORE_RECIPES
                or users[score.op_id] != [topk.op_id]
                or score.stage != topk.stage or score.stream != topk.stream):
            continue
        attention = score.execution.attention
        if (attention.index_score_shards.value_or(0) != LOCAL_REDUCTION_SHARDS
                or attention.index_context_partitions.value_or(0) != LOCAL_REDUCTION_SHARDS
                or attention.index_candidate_filter.value_or(False)
                or attention.index_head_reduction.text_or("") != COMPLETE_LOCAL_REDUCTION
                or capture_segment_key(score) != capture_segment_key(topk)):
            continue
        score_bytes = float(score.mte3_bytes)
        if score_bytes != float(topk.mte2_bytes):
            continue
        hbm = score.hbm_bytes + topk.hbm_bytes - score_bytes - topk.mte2_bytes
        if hbm < NO_WORK:
            continue
        matrix: dict[str, float] = {}
        for item in (score, topk):
            work = dict(item.matrix_flops) or ({item.dtype: item.flops}
                                               if item.flops else {})
            for dtype, amount in work.items():
                matrix[dtype] = matrix.get(dtype, NO_WORK) + amount
        fused = replace(
            topk, deps=score.deps, family="indexer", recipe="index_online_topk",
            dtype=score.dtype, flops=score.flops + topk.flops,
            matrix_flops_typed=dtype_flop_entries(sorted(matrix.items())),
            vector_ops=score.vector_ops + topk.vector_ops,
            hbm_bytes=hbm, mte2_bytes=score.mte2_bytes,
            mte3_bytes=topk.mte3_bytes,
            execution=fold_fusion_execution(topk, (score, topk), implementation="index_online_topk"),
            quant=replace(topk.quant, output_format=Slot.of("int32")),
            provenance=topk.provenance.merged(score.provenance).with_entry(
                "removed_score_roundtrip_bytes", str(score_bytes + topk.mte2_bytes),
            ),
        )
        replacements[topk.op_id] = fused
        aliases[score.op_id] = topk.op_id
        removed.add(score.op_id)
    if not replacements:
        return list(ops)
    return rewire_replacements(
        ops, replacements=replacements,
        aliases={**{key: key for key in replacements}, **aliases},
        removed=removed, ports=NO_PORTS)


LOWERING_PASSES: Mapping[str, _LoweringPass] = MappingProxyType({
    "activation_quantization": activation_quantization,
    "norm_quant": norm_quant,
    "residual_norm": residual_norm,
    "indexer_online_topk": online_indexer_topk,
    "mhc_boundary_pr": partial(mhc_boundary_fusion_overlap,
                               max_rows=MHC_DEFAULT_CUTOFF_ROWS,
                               require_captured=True),
    "mhc_boundary_ideal": partial(mhc_boundary_fusion_overlap,
                                  max_rows=0, require_captured=False),
    "activation_quant": activation_quant_fusion,
    "gmm_swiglu_quant": gmm_swiglu_quant_fusion,
    "qkv_norm_rope": qkv_norm_rope_fusion,
    "kda_in_kernel_l2norm": kda_in_kernel_l2norm,
    "gdn_projection_overlap": gdn_projection_overlap,
    "moe_tail_residual": moe_tail_residual_fusion,
    "tp_mc2_overlap": tp_mc2_overlap_fusion,
})


def insert_representations(
    ops: Iterable[OpSpec],
    runtime: Software,
    source_dtype: str,
) -> tuple[tuple[OpSpec, ...], bool]:
    """Insert representation/source nodes before the one actual partition."""
    inserted = False
    result = tuple(ops)
    for name in runtime.lowering_passes:
        if name == "activation_quantization":
            result = tuple(activation_quantization(result, source_dtype))
            inserted = True
    return result, inserted


def _resolve_runtime_arch_family(
    runtime: Software | None,
    machine: Hardware | Mapping[str, StackValue] | None = None,
) -> str:
    """Resolve declared Ascend architecture family (``a2``/``a3``/``a5`` or ``""``)."""
    candidates: list[StackValue | None] = []
    if machine is not None:
        if isinstance(machine, Mapping):
            candidates.extend((machine.get("arch_family"), machine.get("architecture"), machine.get("sku")))
        else:
            candidates.extend((machine.arch_family, machine.sku))
    entries = runtime.metadata if runtime is not None else ()
    candidates.append(next(iter(declared_field(entries, "arch_family").entries), None))
    va_prof = declared_field(entries, "va_profile").value_or({})
    if isinstance(va_prof, Mapping):
        candidates.extend((va_prof.get("hardware_arch"), va_prof.get("sku")))
    for raw in candidates:
        low = str(raw or "").strip().lower()
        if not low:
            continue
        if low in {"a5", "arch35", "dav_3510"} or low.startswith(("ascend950", "ascend910_95")):
            return "a5"
        if low in {"a3", "arch22"} or low.startswith("ascend910_93"):
            return "a3"
        if low in {"a2", "arch20"} or low.startswith("ascend910b"):
            return "a2"
    return ""


def _validate_hccl_arch_compatibility(
    runtime: Software | None,
    machine: Hardware | Mapping[str, StackValue] | None = None,
) -> None:
    """Reject explicit hardware CCU collective bindings on non-CCU architectures."""
    bindings = runtime.kernels.get("hccl") if runtime is not None else None
    if not isinstance(bindings, Mapping) or not bindings:
        return
    arch = _resolve_runtime_arch_family(runtime, machine=machine)
    if arch not in {"a2", "a3"}:
        return
    for collective, raw in bindings.items():
        if not isinstance(raw, (dict, FrozenJsonMapping)):
            continue
        expansion = str(raw.get("expansion") or "").strip().upper()
        if expansion.startswith("CCU"):
            raise ModelingError(
                f"hccl_ccu_unsupported_on_arch:{arch.upper()}:{collective}:{expansion}"
            )


def lower_implementations(
    ops: Sequence[OpSpec],
    runtime: Software,
    source_dtype: str,
    *,
    passes: Mapping[str, _LoweringPass] | None = None,
    resource_fusion: bool = True,
    local_tokens: int | None = None,
    replay_scope: str | None = None,
    capture_state: CaptureState | None = None,
    skip_passes: Collection[str] = (),
    preactivated: bool = False,
    machine: Hardware | Mapping[str, StackValue] | None = None,
    feature_plan: ResolvedFeaturePlan | None = None,
) -> tuple[OpSpec, ...]:
    from .frontend.software_bindings import lower_operators, select
    from .program.implementation_audit import capture_partition

    declared_bindings = runtime.kernels.get("lowerings")
    bindings = declared_bindings if isinstance(declared_bindings, Mapping) else {}
    # Bind explicitly selected kernels before generic fusion can erase them.
    # A fused-family selection binds after that family is actually produced.
    ops = lower_operators(ops, bindings)
    moe_init = select(bindings, "moe_init_routing")
    if moe_init:
        apply_moe_init: Callable[[Sequence[OpSpec], Software], tuple[OpSpec, ...]] = moe_init.module.apply
        ops = apply_moe_init(ops, runtime)
    consumers, external_output = _norm_quant_domain(runtime.kernels)
    registry: dict[str, _LoweringPass] = {**LOWERING_PASSES, "norm_quant": partial(
        norm_quant, consumers=consumers, external_output=external_output),
        **(passes or {})}
    activation_quantized = bool(preactivated)
    native = select(bindings, "native_fusion")
    selected_roles = native.options.get("roles") if native else None
    native_roles = {role for role in selected_roles if isinstance(role, str)} if isinstance(selected_roles, (list, tuple)) else set()
    enable_compile = runtime.enable_torch_compile
    enable_npugraph_ex = enable_compile and runtime.enable_npugraph_ex
    entries = runtime.metadata
    qkv_fx_only = declared_field(entries, "qkv_norm_rope_mode").value_or("") == "fx"
    lowering_passes = tuple(runtime.lowering_passes)
    shared_expert = select(bindings, "shared_expert")
    spine = declared_field(runtime.metadata, "single_spine").value_or({})
    stack_id = spine.get("stack_id") if isinstance(spine, Mapping) else None
    stack = feature_plan.stack_id if feature_plan is not None else (
        stack_id if isinstance(stack_id, str) else runtime.stack_impl
    )
    default_stack = STACK_HOOKS.get().default_stack_id.replace("_", "-")
    on_default_stack = stack.replace("_", "-") == default_stack
    shared_caller = not is_raw_eager(runtime) and (shared_expert is not None or on_default_stack)
    revision = runtime.stack_version
    if on_default_stack:
        revision = revision.strip().lower().removeprefix(f"{default_stack}-")
        if revision in {"", "shipping"}:
            revision = StackReleasePin.ASCEND_V0340RC1.value
    for pass_index, name in enumerate(lowering_passes):
        if name in skip_passes:
            continue
        if name in TORCH_COMPILE_PASSES and not enable_compile:
            continue
        if name in NPUGRAPH_EX_PASSES and not enable_npugraph_ex:
            continue
        if name == "qkv_norm_rope" and qkv_fx_only and not enable_npugraph_ex:
            continue
        if shared_caller and activation_quantized and name in {"activation_quant", "gmm_swiglu_quant"}:
            ops = lower_shared_experts(ops, revision, explicit=shared_expert is not None)
            shared_caller = False
        excluded_roles = NATIVE_EXCLUSION_ROLES.get(name)
        if name == "mhc_boundary_pr":
            # ABI admission runs after capture binding. Preserve its complete HC regions.
            excluded = _native_group_members(ops, NATIVE_EXCLUSION_ROLES[name])
        else:
            excluded = (_native_group_members(ops, excluded_roles & native_roles)
                        if excluded_roles else frozenset())
        activation_quantized |= name == "activation_quantization"
        state = None
        if name in {"norm_quant", "residual_norm"}:
            state = ({key: (captured, segment) for key, (captured, segment) in capture_state.items()
                      if captured is not None and segment is not None}
                     if capture_state is not None else capture_partition(ops, runtime, replay_scope))
        transformed: Sequence[OpSpec]
        if name == "norm_quant":
            transformed = norm_quant(
                ops, source_dtype, consumers=consumers,
                external_output=external_output, capture_state=state)
        elif name == "residual_norm":
            transformed = residual_norm(ops, source_dtype, capture_state=state)
        elif excluded:
            transformed = _rewrite_outside_native_groups(
                registry[name], ops, source_dtype, excluded)
        else:
            transformed = registry[name](ops, source_dtype)
        # Defer rmsnorm_quant native binding until a pending residual_norm pass
        # has had a chance to fuse Add + RmsNormDynamicMxQuant into one op.
        pending_residual = (
            "residual_norm" in lowering_passes[pass_index + 1:]
            and "residual_norm" not in skip_passes
            and ("residual_norm" not in TORCH_COMPILE_PASSES or enable_compile)
        )
        step_bindings = (
            {key: value for key, value in bindings.items() if key != "rmsnorm_quant"}
            if (pending_residual and "rmsnorm_quant" in bindings)
            else bindings
        )
        ops = lower_operators(transformed, step_bindings,
                              activation_quantized=activation_quantized)
        if capture_state is not None:
            generated = capture_partition(ops, runtime, replay_scope)
            if generated:
                for identifier, value in generated.items():
                    capture_state.setdefault(identifier, value)
    from mindie_agent.sim.prediction.sharding.context_parallel import rewrite_quantized_allreduce
    ops = rewrite_quantized_allreduce(ops, runtime, source_dtype)
    ops = lower_operators(ops, bindings, activation_quantized=activation_quantized, final=True)
    if shared_caller and (activation_quantized or shared_expert is not None):
        ops = lower_shared_experts(ops, revision, explicit=shared_expert is not None)
    if _resolve_runtime_arch_family(runtime, machine=machine) == "a5":
        from mindie_agent.sim.prediction.frontend.gated_activation import (
            expand_a5_clipped_swiglu_chain,
        )
        ops = expand_a5_clipped_swiglu_chain(ops)
    grouped_int8 = select(bindings, "grouped_int8_caller")
    if grouped_int8:
        lower_int8: Callable[[Sequence[OpSpec], Mapping[str, StackValue], Collection[str]], tuple[OpSpec, ...]] = (
            grouped_int8.module.lower)
        ops = lower_int8(ops, grouped_int8.options, native_roles)
    group_list = select(bindings, "group_list_prefix")
    if group_list:
        lower_group_list: Callable[[Sequence[OpSpec], Collection[str]], tuple[OpSpec, ...]] = group_list.module.lower
        ops = lower_group_list(ops, native_roles)
    wrapper = select(bindings, "matrix_wrapper")
    if wrapper:
        apply_wrapper: _ApplyMatrixWrapper = wrapper.module.apply_matrix_wrapper
        ops = apply_wrapper(
            ops, wrapper.name, _MatrixWrapperOptions(wrapper.options), runtime, local_tokens=local_tokens)
    mx_matrix = select(bindings, "mx_matrix")
    if mx_matrix:
        apply_mx: _ApplyMxMatrix = mx_matrix.module.apply
        ops = apply_mx(ops, mx_matrix, local_tokens=local_tokens)
    _validate_hccl_arch_compatibility(runtime, machine=machine)
    from mindie_agent.sim.prediction.frontend.collective_builders import lower_hccl
    ops = lower_hccl(tuple(ops), runtime, source_dtype)
    return apply_resource_fusion(
        ops, runtime, local_tokens=local_tokens, feature_plan=feature_plan,
    ) if resource_fusion else tuple(ops)


def apply_resource_fusion(
    ops: tuple[OpSpec, ...], runtime: Software, *, local_tokens: int | None = None,
    public_outputs: tuple[str, ...] = (), feature_plan: ResolvedFeaturePlan | None = None,
) -> tuple[OpSpec, ...]:
    from .frontend.software_bindings import select

    declared_bindings = runtime.kernels.get("lowerings")
    bindings = declared_bindings if isinstance(declared_bindings, Mapping) else {}
    native = select(bindings, "native_fusion")
    if native is None:
        return tuple(ops)
    entries = runtime.metadata
    single_spine = declared_field(entries, "single_spine").value_or({})
    role = declared_field(entries, "deployment_role").value_or("") or (
        single_spine.get("deployment_mode") if isinstance(single_spine, Mapping) else ""
    )
    mla_enabled = feature_plan.fusions.mla_prolog_enabled if feature_plan is not None else role != "pd_prefill"
    suppressed_roles = {"mla_prolog"} if not mla_enabled or local_tokens == 0 else set()
    declared_roles = native.options.get("roles")
    roles = tuple(role for role in declared_roles if isinstance(role, str)) if isinstance(declared_roles, (list, tuple)) else ()
    if suppressed_roles.intersection(roles):
        options = dict(native.options)
        roles = tuple(name for name in roles if name not in suppressed_roles)
        if not roles:
            return tuple(ops)
        options["roles"] = list(roles)
        for key in ("program_profiles", "program_options", "traffic_profile"):
            value = options.get(key)
            if isinstance(value, dict):
                options[key] = {name: member for name, member in value.items()
                                if name not in suppressed_roles}
    else:
        options = native.options
    from .frontend.mla_resource_fusion import lower_native_fusions

    return lower_native_fusions(
        ops, runtime, options, public_outputs=public_outputs,
        binding_required=binding_origin(runtime, "lowerings", "native_fusion") == "caller",
    )


def lower_implementations_with_capture(
    ops: Sequence[OpSpec],
    runtime: Software,
    source_dtype: str,
    *,
    replay_scope: str | None = None,
    capture_state: Mapping[str, CaptureAssignment] | None = None,
    **kwargs: Unpack[_LoweringOptions],
) -> tuple[tuple[OpSpec, ...], CaptureState]:
    """Return the lowered ops and the complete capture state.

    The state includes identifiers created by representation insertion
    (for example a quantizer), so a public body entry must consume this return
    instead of copying an older pre-insertion mapping.
    """
    state = dict(capture_state) if capture_state is not None else {}
    lowered = lower_implementations(
        ops, runtime, source_dtype, replay_scope=replay_scope,
        capture_state=state, **kwargs)
    return lowered, state
