# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Build logical GDN and KDA operator declarations."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Protocol

from mindie_agent.contracts.ir.types import MeshAxisName
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import DTypeCode, parse_dtype_code, state_input_node_id
from mindie_agent.sim.ir.domain_types import (
    AxisName,
    NodeId,
    OpFamilyId,
    PortName,
    SymbolName,
)
from mindie_agent.sim.ir.leaf_program import ComputePrecision, ResourceWorkTerms
from mindie_agent.sim.ir.leaf_specs import (
    CausalConvParams,
    GdnParams,
    KdaParams,
    RecoverSsmParams,
    RecurrentKernelSpec,
)
from mindie_agent.sim.ir.logical_graph import (
    LogicalOpNode,
    LogicalRole,
    SourceBoundaryKind,
    TensorSpec,
)
from mindie_agent.sim.ir.op_contracts import (
    EMPTY_OP_PORT_CONTRACT,
    EMPTY_OP_QUANT_CONTRACT,
    EMPTY_OP_SHARDING_CONTRACT,
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
    PortBindingRecord,
)
from mindie_agent.sim.ir.op_domain_contracts import TensorGeometry, TensorLayoutDeclaration
from mindie_agent.sim.ir.op_execution_contracts import (
    EMPTY_OP_EXECUTION_CONTRACT,
    EMPTY_OP_LOWERING_CONTRACT,
    OpAttentionContract,
    OpExecutionContract,
    OpFusionContract,
    OpLoweringContract,
    OpPointwiseContract,
    OpRecurrentContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    KernelExecutionDeclarations,
    RewriteExecutionDeclaration,
)
from mindie_agent.sim.ir.op_semantics import CollectiveSemantics, OpAlgebraicSemantics
from mindie_agent.sim.ir.provenance import EMPTY_PROVENANCE, OpaqueProvenance
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.frontend.recurrent_builders import (
    gdn_record_head_bytes,
    record_head_bytes,
)
from mindie_agent.sim.prediction.operators.linear_attention.leaf import GDN_CHUNK32_TOKENS
from mindie_agent.sim.prediction.operators.recurrent.leaf import (
    COMMIT_INTENT_STAGE,
    is_recover_ssm_verify_view,
)
from mindie_agent.sim.prediction.ssa_builder import (
    LogicalGraphBuilder,
    SsaBridgePhase,
    SsaCollectiveKind,
)
from mindie_agent.sim.prediction.structure_groups import declare_group, source_reference
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.json_wire import project_json
from mindie_agent.sim.schema.tensors import TensorLayout, TensorValue
from mindie_agent.sim.schema.workload import RequestView

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindie_agent.sim.prediction.lowering import BuilderCoordinates
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.model_types import LayerPlan
    from mindie_agent.sim.schema.stack import StackValue

    class _LogicalLinearBuilder(Protocol):
        @property
        def prefix(self) -> str: ...
        @property
        def plan(self) -> LayerPlan: ...
        @property
        def model(self) -> ModelSpec: ...
        @property
        def common(self) -> BuilderCoordinates: ...

        def matrix_logical(
            self, name: str, deps: Iterable[str], m: int, n: int, k: int,
            category: str = ...,
        ) -> LogicalOpNode: ...


_source_reference: Callable[[str, str], dict[str, str]] = source_reference


TARGET_BACKEND: Literal["ascend", "hardware_neutral"] = "ascend"


SOURCES = (
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision="0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
        relative_path="vllm_ascend/ops/gdn.py",
        source_sha256="b170b30626cf46bc4ec1e47080f9487c1e5443e51add42bb8c67bfd20a79fac4",
    ),
    SourceRef(
        repository="vllm-project/vllm-ascend",
        revision="0c99d3fc5ef471224a2109ebb6b6ab848a7e66bb",
        relative_path="vllm_ascend/ops/triton/kda/kda.py",
        source_sha256="1e45592a0675af7dfcc879368f3d1f4ec0065455b2f49109c27a11a586516d5e",
    ),
)


CONV = "ascend_causal_conv1d_update"
GATING = "ascend_gdn_decode_gating"
GDN_RECURRENT_RECIPE = "ascend_recurrent_gdn_fp32_state"
KDA_RECURRENT_ARCH35 = "ascend_recurrent_kda_arch35"
KDA_RECURRENT_ARCH22 = "ascend_recurrent_kda_arch22"
KDA_PREFILL_STATE = "ascend_kda_fwd_h"
QK_INPUTS = 2
DEFAULT_CHUNK_TOKENS = 64
GDN_GATING_OPS_PER_HEAD = 12
DECODE_OPS_PER_STATE_ELEMENT = 7
PREFILL_OPS_PER_STATE_ELEMENT = 4
KDA_BETA_OPS = 5
KDA_DECAY_OPS = 5
KDA_PRODUCT_COUNT = 2
KDA_SOLVE_COST_EXPONENT: Final = 3
FLOPS_PER_MAC = 2
OUTPUT_NORM_GATE_OPS_PER_ELEMENT = 9
GDN_STATE_BLOCK_ELEMENTS = 1024
SWAP_SEQUENCE_AND_HEAD_AXES = (0, 2, 1, 3)
GDN_L2_NORM_OPS = 5
GDN_PREPARE_SCALE_OPS = 6
GDN_GATE_CUMSUM_OPS = 4
GDN_CAUSAL_DECAY_OPS = 7
GDN_CHUNK32_INVERSE_OPS = 66464
GDN_MAX_TASK_GROUP_HEADS = 4
GDN_CHUNK32_AIC_CORES = 32
GDN_OUTPUT_FUSE_OPS = 5
GDN_GATING_SOURCE = MappingProxyType({
    "path": "data/observations/sources/gdn-image-c3d00a196905/fused_gdn_gating.py.txt",
    "sha256": "5587bf3440e64eda125899f5de2d1ab609061e2b5336f847af101ada51d81058",
    "kernel_lines": (14, 56), "wrapper_lines": (59, 101),
})
BF16_BYTES = dtype_bytes("bf16")
KDA_SCORE_INPUT_TENSORS = 3
KDA_SOLVE_BYTES_PER_PAIR = 32
KDA_WY_KEY_TENSORS = 3
KDA_WY_OPS_PER_ELEMENT = 4
KDA_CHUNK_OPS_PER_STATE_ELEMENT = 6
KDA_OUTPUT_OPS_PER_PAIR = 6
KDA_OUTPUT_OPS_PER_VALUE_ELEMENT = 4
KDA_MAX_QUERY_ROWS = 8
KDA_HEAD_TILE_ALIGNMENT = 16
KDA_VALUE_TILE_ALIGNMENT = 8
KDA_SYNC_BUFFER_BYTES = 64
KDA_HOST_UB_GUARD_BYTES = 2048
KDA_DECLARED_UB_BYTES = 253_952
KDA_HOST_KEY_WORKSPACE_ROWS = 3
_ANALYTICAL_VIEW_STAGE_COUNT: Final = 5


def _ssa_phase(phase: str) -> tuple[LogicalRole, SsaBridgePhase]:
    if phase == "draft_prefill":
        return "draft", "draft_prefill"
    if phase == "denoise_step":
        return "denoise", "denoise_step"
    match phase:
        case "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify":
            return phase, phase
        case _:
            raise ModelingError(f"unsupported_ssa_logical_role:{phase}")


@dataclass(frozen=True, slots=True)
class RecurrentSsaContext:
    prefix: str
    layer_idx: int
    role: LogicalRole
    phase: SsaBridgePhase
    stage: int
    requests: tuple[str, ...]


def _ssa_logical_bytes(shape: tuple[int, ...], dtype: DTypeCode) -> int:
    return round(math.prod(shape) * dtype_bytes(dtype.value)) if shape else 0


def _with_input_bindings(ports: OpPortContract, bindings: Sequence[tuple[str, str]]) -> OpPortContract:
    existing = ports.input_bindings.value_or(())
    merged: dict[PortBindingRecord, None] = {item: None for item in existing}
    for producer, port in bindings:
        if producer:
            merged[PortBindingRecord(NodeId(producer), PortName(port))] = None
    updated = tuple(merged)
    return ports if updated == existing else replace(ports, input_bindings=Slot.of(updated))


def _ssa_node(
    place: RecurrentSsaContext, name: str, deps: Sequence[str], shape: tuple[int, ...], *,
    family: str, dtype: str | DTypeCode, ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
    quant: OpQuantContract = EMPTY_OP_QUANT_CONTRACT, sharding: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT,
    execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT, semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT,
    provenance: OpaqueProvenance = EMPTY_PROVENANCE, source_boundary: SourceBoundaryKind = "",
    stream: str = "", requests: tuple[str, ...] | None = None, returns: Sequence[str] = (),
) -> LogicalOpNode:
    op_id = f"{place.prefix}.{name}" if place.prefix else name
    dt = dtype if isinstance(dtype, DTypeCode) else parse_dtype_code(dtype)
    fam = op_enums.parse_kernel_family(family)
    logical_inputs = tuple(
        TensorSpec(g.port.value, g.shape.value_or(()), g.dtype.value_or(dt),
                   g.storage_bytes.value_or(_ssa_logical_bytes(g.shape.value_or(()), g.dtype.value_or(dt))))
        for g in ports.tensor_inputs
    )
    primary = ports.primary_output.value.value if ports.primary_output.present else "output"
    if ports.tensor_outputs and not returns and ports.tensor_outputs[0].shape.value_or(shape) == shape:
        logical_outputs = tuple(
            TensorSpec(g.port.value, g.shape.value_or(shape), g.dtype.value_or(dt),
                       g.storage_bytes.value_or(_ssa_logical_bytes(g.shape.value_or(shape), g.dtype.value_or(dt))))
            for g in ports.tensor_outputs
        )
    else:
        logical_outputs = tuple(
            TensorSpec(out, shape, dt, _ssa_logical_bytes(shape, dt))
            for out in {name: None for name in (primary, *returns)}
        )
    control_deps = tuple({edge.predecessor.value: None for edge in ports.control_edges.value_or(())})
    input_producers = tuple((idx, rec.producer.value, rec.port.value) for idx, rec in enumerate(ports.input_bindings.value_or(())))
    quant_role: op_enums.QuantRole = execution.lowering.structure_role.value if execution.lowering.structure_role.present else fam
    return LogicalOpNode(
        op_id=op_id, semantic_kind=fam, layer_idx=place.layer_idx, role=place.role,
        logical_inputs=logical_inputs, logical_outputs=logical_outputs, data_deps=tuple(deps),
        control_deps=control_deps, quant_role=quant_role, semantics=semantics,
        input_producers=input_producers, ports=ports, quant=quant, sharding=sharding,
        execution=execution, provenance=provenance, stage=place.stage,
        requests=place.requests if requests is None else requests,
        stream=stream, source_boundary=source_boundary,
    )


def _ssa_vector_node(
    place: RecurrentSsaContext, name: str, deps: Sequence[str], shape: tuple[int, ...], *,
    family: str = "elementwise", dtype: str | DTypeCode,
    ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
    quant: OpQuantContract = EMPTY_OP_QUANT_CONTRACT,
    execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
    semantics: Slot[OpAlgebraicSemantics] = EMPTY_SLOT,
    source_boundary: SourceBoundaryKind = "",
    returns: Sequence[str] = (),
) -> LogicalOpNode:
    dt = dtype if isinstance(dtype, DTypeCode) else parse_dtype_code(dtype)
    in_fmt = quant.input_format.text_or(dt.value)
    out_fmt = quant.output_format.text_or(dt.value)
    eff_quant = replace(
        quant,
        input_format=Slot.of(op_enums.parse_numeric_format(in_fmt)),
        output_format=Slot.of(op_enums.parse_numeric_format(out_fmt)),
    )
    eff_exec = replace(
        execution,
        lowering=replace(execution.lowering, semantic_family=Slot.of(OpFamilyId(family))),
    )
    return _ssa_node(
        place, name, deps, shape, family=family, dtype=dt, ports=ports, quant=eff_quant,
        execution=eff_exec, semantics=semantics, source_boundary=source_boundary, returns=returns,
    )


def _ssa_collective_node(
    place: RecurrentSsaContext, name: str, deps: Sequence[str], shape: tuple[int, ...], *,
    kind: SsaCollectiveKind, axis: MeshAxisName, group_size: int, dtype: str | DTypeCode,
    sharding_extra: OpShardingContract = EMPTY_OP_SHARDING_CONTRACT,
    execution: OpExecutionContract = EMPTY_OP_EXECUTION_CONTRACT,
    declare_group_size: bool = True,
) -> LogicalOpNode:
    dt = dtype if isinstance(dtype, DTypeCode) else parse_dtype_code(dtype)
    can_infer = (
        kind == "allreduce"
        or (kind == "reduce_scatter" and bool(shape))
        or (kind == "allgather" and bool(shape) and group_size > 0 and shape[0] % group_size == 0)
    )
    eff_sharding = replace(
        sharding_extra, group_axis=Slot.of(AxisName(axis)), comm_axis=Slot.of(AxisName(axis)),
        collective=Slot.of(kind),
        comm_group_size=Slot.of(group_size) if declare_group_size else sharding_extra.comm_group_size,
    )
    if can_infer and group_size >= 1:
        in_shape = (
            shape if kind == "allreduce"
            else (shape[0] * group_size, *shape[1:]) if kind == "reduce_scatter"
            else (shape[0] // group_size, *shape[1:])
        )
        builder = LogicalGraphBuilder(
            prefix=place.prefix, layer_idx=place.layer_idx, role=place.role,
            stage=place.stage, requests=place.requests,
        )
        x_val = builder.input("x", in_shape, dt, producer=NodeId(deps[0]) if deps else None)
        builder.collective(x_val, kind=kind, axis=axis, group_size=group_size, name=name)
        (node,) = builder.emit_logical_nodes()
        return replace(
            node, data_deps=tuple(deps), ports=EMPTY_OP_PORT_CONTRACT,
            sharding=eff_sharding, execution=execution,
        )
    return _ssa_node(
        place, name, deps, shape, family=kind, dtype=dt, sharding=eff_sharding, execution=execution,
        semantics=Slot.of(CollectiveSemantics(collective_kind=kind, comm_domain=axis, ordered_group_ranks=())),
    )


def emit_commit_op_logical(
    scan_node: LogicalOpNode, views: Sequence[RequestView], *,
    prefix: str, plan: LayerPlan, model: ModelSpec, keys: int, heads: int, dk: int, dv: int,
) -> tuple[LogicalOpNode, ...]:
    """Declare state ownership and leave accepted-token work to service binding in pure SSA."""
    verify = tuple(view for view in views if is_recover_ssm_verify_view(view))
    if not verify:
        return (scan_node,)
    owner = f"layer{plan.index}"
    versions = tuple((view.request_id, view.state_version) for view in verify)
    base_version = max(version for _, version in versions)
    input_version = f"{owner}:v{base_version}"
    if any(version != base_version for _, version in versions):
        input_version = f"{owner}:per_request[" + ",".join(f"{req}:v{ver}" for req, ver in versions) + "]"
    publications = tuple((view.request_id, view.previous_state_publication)
                         for view in verify if view.previous_state_publication)
    dependencies = tuple(dict.fromkeys((state_input_node_id(pub).value for _, pub in publications), False))
    state_dtype = plan.recurrent_state_dtype
    state = TensorGeometry(PortName("state"), dtype=Slot.of(DTypeCode(state_dtype)),
                           data_version=Slot.of(input_version))
    scan_ports = replace(scan_node.ports, tensor_inputs=(*scan_node.ports.tensor_inputs, state))
    rewrite = scan_node.execution.rewrite.value_or(RewriteExecutionDeclaration())
    updated_scan = replace(
        scan_node,
        data_deps=tuple(dict.fromkeys((*scan_node.data_deps, *dependencies), False)),
        ports=scan_ports,
        execution=replace(scan_node.execution, rewrite=Slot.of(replace(rewrite, owner_id=Slot.of(NodeId(owner))))),
    )
    kind = plan.attention
    dtype = model.activation_dtype
    record = gdn_record_head_bytes(dk, dv) if kind == "gdn" else record_head_bytes(dk, dv, dtype)
    requests = tuple(view.request_id for view in verify)
    width = plan.conv_kernel
    kernel = RecurrentKernelSpec(
        variant="recover_ssm_commit", dtype=parse_dtype_code(dtype), state_dtype=parse_dtype_code(state_dtype),
        gdn=Slot.of(GdnParams(keys, keys, heads, dk, dv)) if kind == "gdn" else EMPTY_SLOT,
        kda=Slot.of(KdaParams(heads, keys, dk, dv)) if kind == "kda" else EMPTY_SLOT,
        causal_conv=Slot.of(CausalConvParams(
            QK_INPUTS * keys * dk + heads * dv, width, state_history_slots=max(0, width - 1),
        )),
        recover_ssm=Slot.of(RecoverSsmParams(
            max_num_seqs=len(verify), record_bytes_per_token=heads * record,
            kg_dtype=DTypeCode.FP32 if kind == "gdn" else parse_dtype_code(dtype),
        )),
        cache_indices=tuple(view.state_slot for view in verify),
    )
    place = RecurrentSsaContext(prefix, scan_node.layer_idx, scan_node.role, scan_node.role, scan_node.stage, requests)
    commit_node = _ssa_node(
        place, "recover_ssm_commit", (scan_node.op_id, *dependencies),
        (len(verify), heads, dk, dv), family="elementwise", dtype=model.compute_dtype,
        ports=OpPortContract(tensor_inputs=(state,)),
        execution=OpExecutionContract(
            recurrent=OpRecurrentContract(
                dk=Slot.of(dk), dv=Slot.of(dv), recurrent_attention_kind=Slot.of(op_enums.parse_recurrent_kind(kind)),
                state_contract=Slot.of(op_enums.parse_recurrent_state_contract(COMMIT_INTENT_STAGE)), recover_ssm=Slot.of(True),
            ),
            kernels=Slot.of(KernelExecutionDeclarations(recurrent=Slot.of(kernel))),
            rewrite=Slot.of(RewriteExecutionDeclaration(owner_id=Slot.of(NodeId(owner)), state_effect=Slot.of(True))),
        ),
        requests=requests,
    )
    return (updated_scan, commit_node)


def build_analytical_prefill_views_logical(
    *, prefix: str, plan: LayerPlan, model: ModelSpec, stage: int, requests: tuple[str, ...], phase: str,
    views: Sequence[RequestView], normalized: str, gated: str,
    chunk: int, keys: int, heads: int, dk: int, dv: int, gdn_initial_state: str = "",
) -> tuple[tuple[LogicalOpNode, ...], tuple[str, ...]]:
    """Declare request-local score products, WY transform, state scan, and output in pure SSA."""
    kda = plan.attention == "kda"
    role, bridge_phase = _ssa_phase(phase)
    place = RecurrentSsaContext(prefix, plan.index, role, bridge_phase, stage, requests)
    state_elements = heads * dk * dv
    nodes: list[LogicalOpNode] = []
    outputs: list[str] = []
    compute_dt = model.compute_dtype
    act_dt = parse_dtype_code(model.activation_dtype)
    for index, view in enumerate(views):
        q = view.q_len
        if q == 0:
            continue
        full, tail = divmod(q, chunk)
        chunks = full + bool(tail)
        execution = OpExecutionContract(
            attention=OpAttentionContract(heads=Slot.of(heads), sequence_tokens=(q,)),
            recurrent=OpRecurrentContract(
                chunk=Slot.of(chunk), chunks=Slot.of(chunks), dk=Slot.of(dk), dv=Slot.of(dv),
                recurrent_attention_kind=Slot.of(op_enums.parse_recurrent_kind(plan.attention)),
            ),
            kernels=Slot.of(KernelExecutionDeclarations(
                key_heads=Slot.of(keys), lengths=Slot.of((q,)),
                recurrent=Slot.of(RecurrentKernelSpec(
                    variant="kda_chunk_prefill" if kda else
                    "gdn_prefill_chunk32" if chunk == GDN_CHUNK32_TOKENS else "gdn_prefill_chunk64",
                    lengths=(q,), dtype=act_dt, state_dtype=parse_dtype_code(plan.recurrent_state_dtype),
                    cache_indices=(view.state_slot,),
                    has_initial_state=(bool(view.context or view.state_version),),
                    gdn=EMPTY_SLOT if kda else Slot.of(GdnParams(keys, keys, heads, dk, dv, chunk_size=chunk, bt=chunk)),
                    kda=Slot.of(KdaParams(heads, keys, dk, dv, chunk_size=chunk)) if kda else EMPTY_SLOT,
                )),
            )),
        )
        shape = (q, heads, dk, dv)
        recurrent = execution.kernels.value.recurrent.value
        product_native = SymbolName(
            "chunk_kda_scaled_dot_kkt_fwd_kernel_intra_sub_intra" if kda else "chunk_scaled_dot_kkt_fwd_kernel"
        )
        product_lowering = replace(execution.lowering, native_kind=Slot.of(product_native))
        product_exec = (
            replace(execution, lowering=product_lowering) if kda else replace(
                execution, lowering=product_lowering,
                kernels=Slot.of(replace(
                    execution.kernels.value,
                    recurrent=Slot.of(replace(recurrent, gdn=Slot.of(replace(recurrent.gdn.value, stage="chunk_products")))),
                )),
            )
        )
        product = _ssa_node(
            place, f"chunk_products{index}", (gated, normalized), shape,
            family="recurrent_local", dtype=compute_dt, execution=product_exec,
        )
        solved = _ssa_node(
            place, f"triangular_solve{index}", (product.op_id,), (chunks, heads, chunk, chunk),
            family="triangular_solve", dtype=compute_dt, execution=execution,
        )
        wy_exec = replace(
            execution,
            lowering=replace(execution.lowering, native_kind=Slot.of(SymbolName("recompute_w_u_fwd_kernel"))),
        )
        wy = _ssa_node(
            place, f"wy_transform{index}", (solved.op_id,), shape,
            family="recurrent_local", dtype=compute_dt, execution=wy_exec,
        )
        chunk_vec = chunks * (KDA_CHUNK_OPS_PER_STATE_ELEMENT if kda else QK_INPUTS) * state_elements
        scan_deps = (wy.op_id, normalized, gdn_initial_state) if gdn_initial_state else (wy.op_id, normalized)
        scan = _ssa_node(
            place, f"recurrent_scan{index}", scan_deps, shape,
            family="recurrent_scan", dtype=compute_dt,
            execution=replace(execution, recurrent=replace(execution.recurrent, chunk_vector_ops=Slot.of(float(chunk_vec)))),
            source_boundary="kernel" if gdn_initial_state else "",
        )
        out = _ssa_node(
            place, f"recurrent_output{index}", (scan.op_id, normalized), shape,
            family="recurrent_output", dtype=compute_dt, execution=execution,
            ports=OpPortContract(tensor_outputs=(
                TensorGeometry(PortName("output"), Slot.of(act_dt), Slot.of((q, heads, dv))),
            )),
        )
        nodes.extend((product, solved, wy, scan, out))
        outputs.append(out.op_id)
    return tuple(nodes), tuple(outputs)


def build_linear_output_logical(
    *, prefix: str, plan: LayerPlan, model: ModelSpec, stage: int, requests: tuple[str, ...], phase: str,
    deps: tuple[str, ...], gate: str, tokens: int, heads: int, dv: int, tp: int,
    gate_output: str | int = 0, ports: OpPortContract = EMPTY_OP_PORT_CONTRACT,
    lowering: OpLoweringContract = EMPTY_OP_LOWERING_CONTRACT,
    fusion: OpFusionContract | None = None,
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Emit linear output gated RMSNorm, output projection, and TP allreduce in pure SSA."""
    kind, hidden = plan.attention, model.hidden_size
    dtype = model.activation_dtype
    act_dt = parse_dtype_code(dtype)
    width = heads * dv
    role, bridge_phase = _ssa_phase(phase)
    place = RecurrentSsaContext(prefix, plan.index, role, bridge_phase, stage, requests)
    native_kind = "_layer_norm_fwd_1pass_kernel_npu" if kind == "gdn" else "layer_norm_gated_fwd_kernel"
    op_lowering = (
        replace(lowering, native_kinds=(SymbolName(native_kind), SymbolName("FusedRMSNormGated")))
        if not lowering.native_kinds else lowering
    )
    norm_ports = _with_input_bindings(ports, ((gate, gate_output),)) if isinstance(gate_output, str) else ports
    norm_exec = OpExecutionContract(
        lowering=op_lowering,
        recurrent=OpRecurrentContract(recurrent_attention_kind=Slot.of(op_enums.parse_recurrent_kind(kind))),
        pointwise=OpPointwiseContract(
            norm_type=Slot.of("rmsnorm"), norm_has_weight=Slot.of(True),
            norm_has_bias=Slot.of(False), reduction_width=Slot.of(dv), gate_present=Slot.of(True),
        ),
        fusion=fusion if fusion is not None else OpFusionContract(),
    )
    norm_node = _ssa_vector_node(
        place, "linear_output_norm_gate", (*deps, gate), (tokens * heads, dv),
        dtype=act_dt, ports=norm_ports, execution=norm_exec,
    )
    builder = LogicalGraphBuilder(
        prefix=prefix, layer_idx=plan.index, role=role, stage=stage, requests=requests,
    )
    x_val = builder.input("x", (tokens, width), act_dt, producer=NodeId(norm_node.op_id))
    mm_val = builder.matmul(x_val, weight_shape=(hidden, width), transpose_b=True, name="linear_output")
    if tp > 1:
        builder.collective(mm_val, kind="allreduce", axis="tp", group_size=tp, name="linear_reduce")
    tail_nodes = builder.emit_logical_nodes()
    nodes = (norm_node, *tail_nodes)
    return nodes, nodes[-1].op_id


def _tensor_layout(layout: TensorLayout) -> TensorLayoutDeclaration:
    return TensorLayoutDeclaration(
        shape=Slot.of(layout.shape), strides=layout.strides, offset=layout.offset,
        storage_shape=Slot.of(layout.storage_shape),
    )


def _value_geometry(value: TensorValue, role: str) -> TensorGeometry:
    return TensorGeometry(
        PortName(role), dtype=Slot.of(DTypeCode(value.dtype)), shape=Slot.of(value.layout.shape),
        layout=Slot.of(_tensor_layout(value.layout)), data_version=value.state_version,
        producer=Slot.of(NodeId(value.producer)) if value.producer else EMPTY_SLOT,
        producer_port=Slot.of(PortName(value.output)) if isinstance(value.output, str) else EMPTY_SLOT,
    )


def pipe_work(
    *, aic: tuple[tuple[ComputePrecision, float], ...] = (), aiv: float | None = None,
    read_aic: float | None = None, read_aiv: float | None = None, write_gm: float | None = None,
    hbm_read: float | None = None, hbm_write: float | None = None, hccl: float | None = None,
) -> ResourceWorkTerms:
    """Build canonical hardware pipe work terms for a pure SSA ``LogicalOpNode``."""
    r_aic = 0.0 if read_aic is None else float(read_aic)
    r_aiv = 0.0 if read_aiv is None else float(read_aiv)
    w_gm = 0.0 if write_gm is None else float(write_gm)
    return ResourceWorkTerms(
        aic_flops=aic, aiv_ops=0.0 if aiv is None else float(aiv),
        mte2_aic_bytes=r_aic, mte2_aiv_bytes=r_aiv, mte3_bytes=w_gm,
        hbm_read_bytes=(r_aic + r_aiv) if hbm_read is None else float(hbm_read),
        hbm_write_bytes=w_gm if hbm_write is None else float(hbm_write),
        hccl_bytes=0.0 if hccl is None else float(hccl),
    )


def with_pipe_work(
    node: LogicalOpNode, work: ResourceWorkTerms | None = None, *, implementation: str = "",
) -> LogicalOpNode:
    """Attach hardware pipe work terms and optional implementation symbol onto a pure SSA node."""
    low = node.execution.lowering
    low = replace(low, implementation=Slot.of(implementation)) if implementation else low
    low = replace(low, resource_work=Slot.of(work)) if work is not None else low
    return replace(node, execution=replace(node.execution, lowering=low))


def emit_pipe_node(
    nodes: list[LogicalOpNode], node: LogicalOpNode, work: ResourceWorkTerms | None = None, *, implementation: str = "",
) -> str:
    """Attach hardware pipe work onto ``node``, append to ``nodes``, and return its ``op_id``."""
    bound = with_pipe_work(node, work, implementation=implementation)
    nodes.append(bound)
    return bound.op_id


def _placement_from_builder(b: _LogicalLinearBuilder) -> RecurrentSsaContext:
    role, bridge_phase = _ssa_phase(b.common["phase"])
    return RecurrentSsaContext(b.prefix, b.common["layer"], role, bridge_phase, b.common["stage"], b.common["requests"])


def emit_commit_op_in_place_logical(
    nodes: list[LogicalOpNode], scan: str, views: Sequence[RequestView], *,
    prefix: str, plan: LayerPlan, model: ModelSpec, keys: int, heads: int, dk: int, dv: int,
) -> None:
    """Attach recover_ssm state ownership onto the trailing scan node and append commit intent."""
    if not any(is_recover_ssm_verify_view(view) for view in views):
        return
    if not nodes or nodes[-1].op_id != scan:
        raise ModelingError(f"recover_ssm_scan_must_precede_intent:{scan}")
    nodes[-1], commit_node = emit_commit_op_logical(
        nodes[-1], views, prefix=prefix, plan=plan, model=model, keys=keys, heads=heads, dk=dk, dv=dv,
    )
    emit_pipe_node(nodes, commit_node, pipe_work(), implementation="recover_ssm_commit")


def _compute_precision_code(dtype: str) -> ComputePrecision:
    match dtype:
        case ("bf16" | "fp16" | "fp32" | "hf32" | "int8" | "int4"
              | "fp8_e4m3" | "fp8_e5m2" | "hifloat8" | "mxfp8" | "mxfp4" | "fp4_e2m1"):
            return dtype
        case _:
            return "bf16"


def append_analytical_prefill_views_logical(
    nodes: list[LogicalOpNode], *, prefix: str, plan: LayerPlan, model: ModelSpec,
    stage: int, requests: tuple[str, ...], phase: str, views: Sequence[RequestView],
    normalized: str, gated: str, chunk: int, keys: int, heads: int, dk: int, dv: int,
    gdn_initial_state: str = "",
) -> tuple[str, ...]:
    """Emit analytical prefill stage nodes with bound pipe work and structure group in pure SSA."""
    raw_nodes, outputs = build_analytical_prefill_views_logical(
        prefix=prefix, plan=plan, model=model, stage=stage, requests=requests, phase=phase,
        views=views, normalized=normalized, gated=gated, chunk=chunk, keys=keys, heads=heads,
        dk=dk, dv=dv, gdn_initial_state=gdn_initial_state,
    )
    if not outputs:
        return ()
    kda, item, fp32 = plan.attention == "kda", dtype_bytes(model.activation_dtype), dtype_bytes("fp32")
    state_elements = heads * dk * dv
    state_bytes, comp_dt = state_elements * dtype_bytes(plan.recurrent_state_dtype), _compute_precision_code(model.compute_dtype)
    first, stage_iter = len(nodes), iter(raw_nodes)
    for view in views:
        q = view.q_len
        if q == 0:
            continue
        product, solved, wy, scan, out = (next(stage_iter) for _ in range(_ANALYTICAL_VIEW_STAGE_COUNT))
        full, tail = divmod(q, chunk)
        chunks, pairs = full + bool(tail), full * chunk**2 + tail**2
        products, stored_pairs = (KDA_PRODUCT_COUNT if kda else 1), (pairs if kda else q * chunk)
        product_write = stored_pairs * heads * products * fp32
        recurrent = product.execution.kernels.value.recurrent.value
        p_flops, p_vec = (0.0, recurrent.kda_chunk_products_work()) if kda else recurrent.gdn_chunk_products_work()
        solve_work, wy_width = recurrent.triangular_solve_work(), (KDA_WY_KEY_TENSORS if kda else 1) * dk + dv
        chunk_vec = chunks * (KDA_CHUNK_OPS_PER_STATE_ELEMENT if kda else QK_INPUTS) * state_elements
        token_vec = q * heads * (dk * dv if kda else QK_INPUTS * (1 + dv))
        nodes.extend((
            with_pipe_work(product, pipe_work(
                aic=((comp_dt, float(p_flops)),) if p_flops else (), aiv=float(p_vec),
                read_aiv=q * heads * (KDA_SCORE_INPUT_TENSORS if kda else QK_INPUTS) * dk * item, write_gm=product_write,
            )),
            with_pipe_work(solved, pipe_work(
                aic=((comp_dt, float(solve_work[0])),) if solve_work[0] else (), aiv=float(solve_work[1]),
                read_aiv=pairs * heads * KDA_SOLVE_BYTES_PER_PAIR if kda else product_write,
                write_gm=pairs * heads * (KDA_SOLVE_BYTES_PER_PAIR if kda else QK_INPUTS),
            )),
            with_pipe_work(wy, pipe_work(
                aic=((comp_dt, float(FLOPS_PER_MAC * pairs * heads * (dk + dv))),),
                aiv=float(q * heads * (QK_INPUTS * dk + dv) * KDA_WY_OPS_PER_ELEMENT if kda else 0),
                read_aiv=((products * pairs) + q * wy_width) * heads * item, write_gm=q * heads * wy_width * item,
            )),
            with_pipe_work(scan, pipe_work(
                aic=((comp_dt, float(PREFILL_OPS_PER_STATE_ELEMENT * q * state_elements)),), aiv=float(token_vec + chunk_vec),
                read_aiv=(QK_INPUTS if kda else 1) * chunks * state_bytes
                + q * heads * ((QK_INPUTS * dk + dv) * BF16_BYTES + (dk * fp32 if kda else 0)),
                write_gm=(QK_INPUTS if kda else 1) * (chunks * state_bytes + q * heads * dv * BF16_BYTES),
            ), implementation="chunk_fwd_h" if gdn_initial_state else ""),
            with_pipe_work(out, pipe_work(
                aic=((comp_dt, float(FLOPS_PER_MAC * (q * state_elements + pairs * heads * (dv if kda else dk + dv)))),),
                aiv=float(pairs * heads * KDA_OUTPUT_OPS_PER_PAIR + q * heads * dv * KDA_OUTPUT_OPS_PER_VALUE_ELEMENT if kda else pairs * heads),
                read_aiv=chunks * state_bytes + ((pairs if kda else 0) + q * (QK_INPUTS * dk + dv)) * heads * BF16_BYTES,
                write_gm=q * heads * dv * BF16_BYTES,
            )),
        ))
    core = nodes[first:]
    members = tuple(node.op_id for node in core)
    tensor_view: dict[str, StackValue] = {
        "tokens": sum(request.q_len for request in views), "heads": heads, "key_heads": keys,
        "key_width": dk, "value_width": dv, "dtype": model.activation_dtype,
        "state_dtype": plan.recurrent_state_dtype, "sequence_tokens": tuple(request.q_len for request in views), "chunk": chunk,
    }
    if kda:
        declare_group(
            nodes, key=prefix + ".kda_core", role="kda_chunk", family="kda", members=members,
            entries=(members[0],), anchor=members[-1],
            view=project_json({**tensor_view, "in_kernel_gate_source": False, "beta_dtype": "fp32"}),
            implementation=project_json({"native_kind": "ChunkKdaFwd", "selection": None,
                "conditions": {"scope": "recurrent_algorithm_with_external_gate_prefix", "state_output": True}}),
            source=project_json(_source_reference("", "ChunkKdaFwd")),
            coverage={"kind": "multi_launch_stage_unknown", "limitations": [
                "capture_ABI_has_identical_descriptors_for_multiple_stage_launches",
                "native_stage_scalar_not_observed",
                "source_wrapper_gate_placement_depends_on_implementation_revision",
            ]},
            fusion_status="unfused_decomposed", fusion_reason="analytical_kda_decomposition",
        )
    else:
        core_ids = set(members)
        declare_group(
            nodes, key=prefix + ".gdn_chunk", role="gdn_chunk", family="gdn", members=members,
            entries=tuple(node.op_id for node in core if any(dep not in core_ids for dep in node.data_deps)),
            anchor=members[-1], view=project_json(tensor_view),
            implementation={
                "native_kind": "ChunkGatedDeltaRuleFwd",
                "selection": "compatible_recurrent_algorithm; native_kernel_not_selected",
                "conditions": {"qk_l2norm": "external", "delta_gates": "external", "native_wrapper_state_dtype": "bf16"},
            },
            source=project_json(_source_reference(SOURCES[0].relative_path, "AscendGatedDeltaNetAttention._chunk_gated_delta_rule_fused")),
            coverage={"kind": "native_boundary_unverified", "limitations": [
                "wrapper_and_retained_native_source_have_different_tensor_ABIs",
                "native_kernel_launch_decomposition_not_verified",
                "wrapper_state_cast_and_sequence_metadata_conversion_not_selected",
            ]},
            fusion_status="unfused_decomposed", fusion_reason="analytical_gdn_chunk_decomposition",
        )
    return outputs


def append_linear_output_logical(
    b: _LogicalLinearBuilder, nodes: list[LogicalOpNode], deps: tuple[str, ...], gate: str,
    tokens: int, heads: int, dv: int, tp: int, *, gate_output: str | int = 0,
    ports: OpPortContract = EMPTY_OP_PORT_CONTRACT, lowering: OpLoweringContract = EMPTY_OP_LOWERING_CONTRACT,
    fusion: OpFusionContract | None = None, declare_norm_group: bool = True,
) -> str:
    """Emit linear output gated RMSNorm, output projection, and TP allreduce directly onto ``nodes``."""
    kind, hidden, dtype = b.plan.attention, b.model.hidden_size, b.model.activation_dtype
    item, width = dtype_bytes(dtype), heads * dv
    built, _ = build_linear_output_logical(
        prefix=b.prefix, plan=b.plan, model=b.model, stage=b.common["stage"],
        requests=b.common["requests"], phase=b.common["phase"], deps=deps, gate=gate,
        tokens=tokens, heads=heads, dv=dv, tp=tp, gate_output=gate_output,
        ports=ports, lowering=lowering, fusion=fusion,
    )
    normalized = emit_pipe_node(nodes, built[0], pipe_work(
        aiv=float(tokens * width * OUTPUT_NORM_GATE_OPS_PER_ELEMENT),
        read_aiv=(QK_INPUTS * tokens * width + dv) * item, write_gm=tokens * width * item,
    ))
    if declare_norm_group:
        native_kind = "_layer_norm_fwd_1pass_kernel_npu" if kind == "gdn" else "layer_norm_gated_fwd_kernel"
        declare_group(
            nodes, key=b.prefix + ".gated_rmsnorm", role="gated_rmsnorm", family="norm_gate",
            members=(normalized,), entries=(normalized,), anchor=normalized, block="attention",
            view={"tokens": tokens, "heads": heads, "width": dv, "dtype": dtype, "attention_kind": kind},
            implementation={"native_kind": native_kind, "native_kinds": [native_kind, "FusedRMSNormGated"]},
            source=project_json(_source_reference(SOURCES[0].relative_path, "FusedRMSNormGated") if kind == "gdn"
                    else _source_reference("", native_kind)),
            fusion_status="fused_existing", fusion_reason="triton_fused_rmsnorm_gated_kernel",
            native_fusion_eligible=False,
        )
    mm_node = b.matrix_logical("linear_output", (normalized,), tokens, hidden, width, category=f"{kind}.o")
    nodes.append(mm_node)
    if tp > 1:
        return emit_pipe_node(nodes, built[-1], pipe_work(hccl=QK_INPUTS * (tp - 1) / tp * tokens * hidden * item))
    return mm_node.op_id
