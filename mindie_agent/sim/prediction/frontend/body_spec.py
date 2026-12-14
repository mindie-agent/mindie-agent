# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Model body block lowering, boundary descriptors and padding specs.

[Role] Own layer block lowering, stage boundaries, and body-level graph framing.
[Invariants] Conserves layer ordering and exact token padding contracts.
[Timeouts & Locks] Pure graph construction; no I/O or locks.
[Side-Effect Policy] Pure computation."""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, NotRequired, TypedDict

from mindie_agent.sim.catalog import implementation_evidence as evidence
from mindie_agent.sim.ir import op_contracts as oc
from mindie_agent.sim.ir import op_domain_contracts as odc
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir import op_execution_contracts as oec
from mindie_agent.sim.ir import op_extended_contracts as oxc
from mindie_agent.sim.ir import op_semantics as osem
from mindie_agent.sim.ir.bindings import DTypeCode, parse_dtype_code
from mindie_agent.sim.ir.domain_types import (
    NodeId,
    OpFamilyId,
    PortName,
    ResourceKey,
    SymbolName,
)
from mindie_agent.sim.ir.leaf_specs import (
    HyperConnKernelSpec,
    MhcParams,
)
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, LogicalRole, TensorSpec
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonValue, Slot
from mindie_agent.sim.prediction.frontend.mla_compression_builders import (
    resolve_quant_matmul_contracts_logical,
)
from mindie_agent.sim.prediction.frontend.native_norm_builders import (
    declare_gemma_rmsnorm_logical,
    uses_gemma_swigluoai_norm,
)
from mindie_agent.sim.prediction.fusion_regions import (
    node_primary_dtype,
    strip_legacy_port_shapes,
)
from mindie_agent.sim.prediction.ssa.params import _logical_bytes
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.prediction.structure_groups import _DeclaredSubgraph, source_reference
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.common import ModelingError, dtype_bytes
from mindie_agent.sim.schema.datapath import SourceRef
from mindie_agent.sim.schema.model_types import norm_role
from mindie_agent.sim.schema.tensors import TensorLayout

if TYPE_CHECKING:
    from mindie_agent.sim.prediction.frontend.features import FeatureConfig
    from mindie_agent.sim.schema.case import Case
    from mindie_agent.sim.schema.hardware import Hardware
    from mindie_agent.sim.schema.model import LayerPlan, ModelSpec
    from mindie_agent.sim.schema.model_types import QuantSpec

    class _ResidualContext(TypedDict):
        prefix: str
        plan: LayerPlan
        stage: int
        requests: tuple[str, ...]
        tokens: int
        model: ModelSpec
        mode: str
        structure_block: NotRequired[str]
        residual_sources: NotRequired[tuple[str, ...]]
        features: NotRequired[Software | FeatureConfig | None]

_HC_PROJECTION_ALIGNMENT = 16
_HC_MIXED_STREAM_BIAS = 2
_ADD_SYMBOL = SymbolName("Add")
_ADD_SLOT = Slot.of(_ADD_SYMBOL)
FINAL_LAYER = -1

_QWEN4_HC_SOURCE = SourceRef(
    evidence.ASCEND_CALLER_REPOSITORY.reference, "f76408ca5744871adfe43a15a31a458d973b45fd",
    evidence.SOURCE_OPS_TRITON_QWEN4_EXP_HC_PY.reference, "667e345c64d8883eb68dc3bef57cadca3d24dbedad3e54130b5f340fc69a9df0",
)
_TEXTGR_SOURCE = SourceRef(
    _QWEN4_HC_SOURCE.repository, _QWEN4_HC_SOURCE.revision,
    "vllm_ascend/models/qwen4_exp/hc_fused.py", "baeb0729781544f5831ba4826222fe4e82d1c2f358f97b412a60c86be5296d61",
)


def _hc_input(producer: str, port: str = "output") -> oc.PortBindingRecord:
    return oc.PortBindingRecord(NodeId(producer), PortName(port))


def _hc_output(port: str, dtype: str, shape: tuple[int, ...]) -> odc.TensorGeometry:
    return odc.TensorGeometry(PortName(port), Slot.of(DTypeCode(dtype)), Slot.of(shape))


def _ssa_phase_pair(phase: str) -> tuple[LogicalRole, str]:
    if phase == "draft_prefill":
        return "draft", "draft_prefill"
    if phase == "denoise_step":
        return "denoise", "denoise_step"
    match phase:
        case "prefill" | "decode" | "mixed" | "denoise" | "text_encode" | "vae_decode" | "vision_encode" | "draft" | "verify":
            return phase, phase
        case _:
            raise ModelingError(f"unsupported_ssa_logical_role:{phase}")


def _gemm_quant(model: ModelSpec) -> QuantSpec:
    if not model.quant.present:
        raise AttributeError("'NoneType' object has no attribute 'for_category'")
    return model.quant.value


def _opt_node_id(dep: str) -> NodeId | None:
    return NodeId(dep) if dep else None


def _vector_node_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int, requests: tuple[str, ...],
    phase: str, family: str, dtype: str, shape: tuple[int, ...],
    extra_inputs: Sequence[tuple[str, tuple[int, ...], str]] = (),
    extra_outputs: Sequence[tuple[str, tuple[int, ...], str]] = (),
    ports: oc.OpPortContract = oc.EMPTY_OP_PORT_CONTRACT,
    quant: oc.OpQuantContract = oc.EMPTY_OP_QUANT_CONTRACT,
    sharding: oc.OpShardingContract = oc.EMPTY_OP_SHARDING_CONTRACT,
    execution: oec.OpExecutionContract = oec.EMPTY_OP_EXECUTION_CONTRACT,
    semantics: Slot[osem.OpAlgebraicSemantics] = EMPTY_SLOT,
) -> LogicalOpNode:
    """Emit one strongly-typed SSA vector ``LogicalOpNode`` via ``LogicalGraphBuilder``."""
    dt, (role, _) = parse_dtype_code(dtype), _ssa_phase_pair(phase)
    builder = LogicalGraphBuilder(layer_idx=layer, role=role, stage=stage, requests=requests)
    named = (
        tuple((PortName(pn), builder.input(pn, ps, parse_dtype_code(pd), producer=_opt_node_id(deps[i]) if i < len(deps) else None))
              for i, (pn, ps, pd) in enumerate(extra_inputs)) if extra_inputs
        else ((PortName("x"), builder.input("x", shape, dt, producer=_opt_node_id(deps[0]) if deps else None)),)
    )
    builder.native_vector(named, family=OpFamilyId(family), output_dtype=Slot.of(dt), semantics=semantics, name=op_id)
    (node,) = builder.emit_logical_nodes()
    out_specs = (
        TensorSpec("output", shape, dt, _logical_bytes(shape, dt)),
        *(TensorSpec(on, os, parse_dtype_code(od), _logical_bytes(os, parse_dtype_code(od))) for on, os, od in extra_outputs),
    )
    q_contract = replace(
        quant,
        input_format=Slot.of(op_enums.parse_numeric_format(quant.input_format.text_or(dtype))),
        output_format=Slot.of(op_enums.parse_numeric_format(quant.output_format.text_or(dtype))),
    )
    exec_contract = replace(execution, lowering=replace(execution.lowering, semantic_family=Slot.of(OpFamilyId(family))))
    return replace(node, logical_outputs=out_specs, data_deps=deps, ports=ports, quant=q_contract, sharding=sharding, execution=exec_contract)


def _gemm_node_logical(
    *, op_id: str, deps: tuple[str, ...], stage: int, layer: int, requests: tuple[str, ...],
    m: int, n: int, k: int, quant: QuantSpec, category: str, phase: str, family: str = "gemm",
    activation_dtype: str = "", output_dtype: str = "",
    execution: oec.OpExecutionContract = oec.EMPTY_OP_EXECUTION_CONTRACT,
) -> LogicalOpNode:
    """Emit one strongly-typed SSA GEMM ``LogicalOpNode`` via ``LogicalGraphBuilder``."""
    m, n, k = int(m), int(n), int(k)
    if m < 0 or min(n, k) < 1:
        raise ModelingError(f"matrix_geometry_invalid:{op_id}:{m},{n},{k}")
    act_dt, w_dt, out_dt, comp_dt, q_contract, base_exec = resolve_quant_matmul_contracts_logical(
        quant, category, m, n, k, activation_dtype=activation_dtype, output_dtype=output_dtype,
    )
    role, _ = _ssa_phase_pair(phase)
    builder = LogicalGraphBuilder(layer_idx=layer, role=role, stage=stage, requests=requests)
    x = builder.input("x", (m, k), act_dt, producer=_opt_node_id(deps[0]) if deps else None)
    trans_b = base_exec.matrix.value.b_transposed
    builder.matmul(x, weight_shape=(n, k) if trans_b.value else (k, n), transpose_b=trans_b.value,
                   output_dtype=Slot.of(out_dt), weight_dtype=Slot.of(w_dt), compute_dtype=Slot.of(comp_dt), name=op_id)
    (node,) = builder.emit_logical_nodes()
    mat = execution.matrix.value_or(oxc.MatrixExecutionDeclaration())
    merged_exec = replace(
        execution,
        lowering=replace(execution.lowering, semantic_family=Slot.of(OpFamilyId(family)), matrix_groups=Slot.of(1), program_kind=Slot.of("matmul")),
        matrix=Slot.of(replace(
            mat, b_transposed=trans_b,
            matrix_shape=mat.matrix_shape if mat.matrix_shape.present else Slot.of((m, n, k)),
            quant_category=mat.quant_category if mat.quant_category.present else Slot.of(ResourceKey(category)),
        )),
    )
    return replace(node, semantic_kind=op_enums.parse_kernel_family(family), data_deps=deps, ports=oc.EMPTY_OP_PORT_CONTRACT, quant=q_contract, execution=merged_exec)


def _declare_group_logical(
    nodes: list[LogicalOpNode], *, key: str, role: str, family: str,
    members: Sequence[str], entries: Sequence[str], anchor: str,
    native_kind: str, source: Mapping[str, str] | None = None,
    block: str | None = None, scope_role: str | None = None,
    fusion_status: str | None = None, fusion_reason: str | None = None,
    native_fusion_eligible: bool = True,
) -> None:
    """Attach typed ``_DeclaredSubgraph`` membership directly onto SSA ``LogicalOpNode``s."""
    selected = set(members)
    selection = odc.NativeSelection(implementation=native_kind, selector_label=(fusion_status or "declared") if native_fusion_eligible else "ineligible", reason=fusion_reason or "")
    group_source = Slot.of(odc.DeclarationSource(
        name=key, repository=str(source.get("repository") or ""), revision=str(source.get("revision") or ""),
        path=str(source.get("relative_path") or ""), symbol=str(source.get("symbol") or ""), sha256=str(source.get("source_sha256") or ""),
    )) if source else EMPTY_SLOT
    membership = _DeclaredSubgraph(
        key=key, role=Slot.of(op_enums.parse_structure_role(role)),
        block=Slot.of(op_enums.parse_structure_block(block)) if block is not None else EMPTY_SLOT,
        kind=Slot.of(op_enums.parse_structure_kind(family)), member_ids=tuple(NodeId(m) for m in members),
        output_ports=(), entry_ids=tuple(NodeId(e) for e in entries), outputs=(),
        selection=Slot.of(selection), source=group_source, native_fusion_eligible=native_fusion_eligible,
    )
    for idx, node in enumerate(nodes):
        if node.op_id not in selected:
            continue
        lw = node.execution.lowering
        updated = replace(
            lw,
            structure_block=Slot.of(op_enums.parse_structure_block(block)) if block is not None else lw.structure_block,
            structure_role=Slot.of(op_enums.parse_structure_role(scope_role)) if scope_role is not None else lw.structure_role,
            structure_subgraph_memberships=(*lw.structure_subgraph_memberships, membership),
            structure_subgraph_entries=(*lw.structure_subgraph_entries, membership) if node.op_id in entries else lw.structure_subgraph_entries,
            structure_subgraphs=(*lw.structure_subgraphs, membership) if node.op_id == anchor else lw.structure_subgraphs,
        )
        nodes[idx] = replace(node, execution=replace(node.execution, lowering=updated))


def norm_logical(
    *, name: str, deps: Iterable[str], stage: int, layer: int,
    requests: tuple[str, ...], tokens: int, width: int, model: ModelSpec, mode: str,
) -> LogicalOpNode:
    """Emit one strongly-typed SSA RMSNorm ``LogicalOpNode``."""
    normalization: JsonValue = {}
    for fact_key, fact_val in reversed(model.catalog_facts):
        if fact_key == "normalization":
            normalization = fact_val
            break
    draft_std = bool(model.layer_plans) and all(p.scope == "draft" and p.noncausal_attention and not p.norm_unit_offset for p in model.layer_plans)
    offset = 0 if draft_std else (normalization["norm_weight_offset"] if isinstance(normalization, dict) and "norm_weight_offset" in normalization else 0)
    if not isinstance(offset, (int, float)):
        raise ModelingError("invalid_norm_weight_offset")
    act_bytes = dtype_bytes(model.activation_dtype)
    if model.quant.present:
        role_tag = norm_role(name)
        gamma_runtime, gamma_format = model.quant.value.norm_gamma_bytes(width, role_tag), model.quant.value.norm_gamma_format(role_tag)
    else:
        gamma_runtime, gamma_format = width * act_bytes, model.activation_dtype
    dep_tuple, (role, _) = tuple(deps), _ssa_phase_pair(mode)
    builder = LogicalGraphBuilder(layer_idx=layer, role=role, stage=stage, requests=requests)
    x = builder.input("x", (tokens, width), parse_dtype_code(model.activation_dtype), producer=_opt_node_id(dep_tuple[0]) if dep_tuple else None)
    builder.norm(x, kind="rmsnorm", eps=Slot.of(model.norm_eps), gamma_offset=float(offset), has_weight=True, has_norm_bias=False, name=name)
    (raw_node,) = builder.emit_logical_nodes()
    fmt_slot = Slot.of(op_enums.parse_numeric_format(model.activation_dtype))
    node = replace(
        raw_node, data_deps=dep_tuple, ports=oc.EMPTY_OP_PORT_CONTRACT,
        quant=oc.OpQuantContract(input_format=fmt_slot, output_format=fmt_slot, norm_weight_dtype=Slot.of(DTypeCode(gamma_format))),
        execution=oec.OpExecutionContract(
            lowering=oec.OpLoweringContract(semantic_family=Slot.of(OpFamilyId("rmsnorm"))),
            pointwise=oec.OpPointwiseContract(
                reduction_width=Slot.of(width), norm_has_weight=Slot.of(True), norm_eps=Slot.of(model.norm_eps),
                norm_gamma_runtime_bytes=Slot.of(gamma_runtime), norm_weight_offset=Slot.of(float(offset)),
            ),
        ),
        semantics=Slot.of(osem.NormPointwiseSemantics(
            op_kind="rmsnorm", eps=Slot.of(model.norm_eps), gamma_offset=float(offset),
            has_weight=True, has_norm_bias=False, residual_order="none", gated_norm_order="none",
            variance_reduction=EMPTY_SLOT, activation=osem.ActivationScalarSpec("none"), cast_spec=EMPTY_SLOT,
        )),
    )
    standalone = not draft_std and isinstance(normalization, dict) and normalization.get("standalone_gemma_rmsnorm") is True
    if standalone or (layer == 0 and name.endswith(".norm1") and model.layer_plans and uses_gemma_swigluoai_norm(model, model.layer_plans[0])):
        node = declare_gemma_rmsnorm_logical(node, rows=tokens, width=width, gamma_dtype=gamma_format)
    return node


def _hc_down_inject_logical(
    *, prefix: str, ready_id: str, stage: int, layer: int, requests: tuple[str, ...],
    phase: str, tokens: int, down_width: int, padded_down: int, hc_dim: int, model: ModelSpec,
) -> LogicalOpNode:
    cat = "linear_param_bf16"
    act_dt, w_dt, out_dt, comp_dt, q_c, _ = resolve_quant_matmul_contracts_logical(_gemm_quant(model), cat, tokens, padded_down, hc_dim)
    builder = LogicalGraphBuilder(prefix=prefix, layer_idx=layer, role=_ssa_phase_pair(phase)[0], stage=stage, requests=requests)
    hc_in = builder.input("x", (tokens, hc_dim), act_dt, producer=_opt_node_id(ready_id))
    builder.matmul(
        hc_in, weight_shape=(padded_down, hc_dim), transpose_b=True, output_dtype=Slot.of(out_dt), weight_dtype=Slot.of(w_dt),
        compute_dtype=Slot.of(comp_dt), semantic_n=Slot.of(down_width), tile_alignment=_HC_PROJECTION_ALIGNMENT, name="hc_down_inject",
    )
    (raw_node,) = builder.emit_logical_nodes()
    mat_decl = raw_node.execution.matrix.value_or(oxc.MatrixExecutionDeclaration())
    return replace(
        raw_node,
        quant=replace(
            raw_node.quant, linear_method=q_c.linear_method, precision_abi_signature=q_c.precision_abi_signature,
            activation_format=q_c.activation_format, compute_format=q_c.compute_format,
            compute_format_origin=q_c.compute_format_origin, packed_weight_bytes=q_c.packed_weight_bytes,
            weight_payload_bytes=q_c.weight_payload_bytes,
        ),
        execution=replace(
            raw_node.execution,
            pointwise=replace(raw_node.execution.pointwise, hc_role=Slot.of("lowrank_down_inject")),
            lowering=replace(raw_node.execution.lowering, semantic_family=Slot.of(OpFamilyId("gemm")), matrix_groups=Slot.of(1)),
            matrix=Slot.of(replace(mat_decl, quant_category=Slot.of(ResourceKey(cat)))),
        ),
    )


def _lowrank_hc_chain_logical(
    *, prefix: str, deps: tuple[str, ...], stage: int, layer: int, requests: tuple[str, ...],
    mode: str, tokens: int, h: int, hc: int, lr: int, model: ModelSpec, head: bool, block: str | None = None,
) -> tuple[list[LogicalOpNode], str, str]:
    hc_dim, act_dt, stem = hc * h, model.activation_dtype, f"{prefix}.hc_head_" if head else f"{prefix}.hc_"
    hc_norm = _vector_node_logical(
        op_id=stem + "norm", deps=deps, stage=stage, layer=layer, requests=requests, phase=mode, family="rmsnorm", dtype=act_dt, shape=(tokens, hc_dim),
        execution=oec.OpExecutionContract(pointwise=oec.OpPointwiseContract(
            hc_mult=Slot.of(hc), hidden_size=Slot.of(h), reduction_width=Slot.of(h), norm_eps=Slot.of(model.norm_eps), norm_weight_offset=Slot.of(1.0),
        )),
    )
    if head:
        hc_down = _gemm_node_logical(
            op_id=stem + "down", deps=(hc_norm.op_id,), stage=stage, layer=layer, requests=requests, m=tokens, n=lr, k=hc_dim,
            quant=_gemm_quant(model), category="linear_param_bf16", phase=mode,
            execution=oec.OpExecutionContract(pointwise=oec.OpPointwiseContract(hc_role=Slot.of("lowrank_head_down"))),
        )
    else:
        down_width = lr + hc
        padded_down = -(-down_width // _HC_PROJECTION_ALIGNMENT) * _HC_PROJECTION_ALIGNMENT
        hc_down = _hc_down_inject_logical(
            prefix=prefix, ready_id=hc_norm.op_id, stage=stage, layer=layer, requests=requests,
            phase=mode, tokens=tokens, down_width=down_width, padded_down=padded_down, hc_dim=hc_dim, model=model,
        )
    hc_silu = _vector_node_logical(
        op_id=stem + "silu", deps=(hc_down.op_id,), stage=stage, layer=layer, requests=requests, phase=mode, family="activation",
        dtype=act_dt, shape=(tokens, lr), execution=oec.OpExecutionContract(pointwise=oec.OpPointwiseContract(hc_role=Slot.of("lowrank_silu"))),
    )
    hc_up = _gemm_node_logical(
        op_id=stem + "up", deps=(hc_silu.op_id,), stage=stage, layer=layer, requests=requests, m=tokens, n=hc_dim, k=lr,
        quant=_gemm_quant(model), category="linear_param_bf16", phase=mode,
        execution=oec.OpExecutionContract(pointwise=oec.OpPointwiseContract(hc_role=Slot.of("lowrank_head_up" if head else "lowrank_up"))),
    )
    hc_gate_mix = _vector_node_logical(
        op_id=stem + "gate_mix", deps=(hc_norm.op_id, hc_up.op_id), stage=stage, layer=layer, requests=requests, phase=mode, family="mhc",
        dtype=act_dt, shape=(tokens, h), extra_inputs=(("norm", (tokens, hc_dim), act_dt), ("up", (tokens, hc_dim), act_dt)),
        execution=oec.OpExecutionContract(pointwise=oec.OpPointwiseContract(hc_role=Slot.of("gate_mix"))),
    )
    nodes = [hc_norm, hc_down, hc_silu, hc_up, hc_gate_mix]
    _declare_group_logical(
        nodes, key=prefix + ".hc_pre", role="hc_pre", family="mhc", members=tuple(n.op_id for n in nodes), entries=(hc_norm.op_id,),
        anchor=hc_gate_mix.op_id, block=block, scope_role="residual", native_kind="TextGatedResidual",
        source={**_TEXTGR_SOURCE.to_dict(), "symbol": "AscendTextGatedResidual.mix"},
    )
    return nodes, hc_gate_mix.op_id, hc_down.op_id


class _LogicalResidualBase:
    def before_logical(self, context: _ResidualContext, ready: str) -> tuple[tuple[LogicalOpNode, ...], str, str | tuple[str, str]]:
        raise NotImplementedError


class Residual(_LogicalResidualBase):
    def before_logical(self, context: _ResidualContext, ready: str) -> tuple[tuple[LogicalOpNode, ...], str, str]:
        return (), ready, ready

    def after_logical(self, context: _ResidualContext, output: str, saved: str) -> tuple[tuple[LogicalOpNode, ...], str]:
        c = context
        node = _vector_node_logical(
            op_id=c["prefix"] + ".residual", deps=(output, saved), stage=c["stage"], layer=c["plan"].index,
            requests=c["requests"], phase=c["mode"], family="elementwise", dtype=c["model"].activation_dtype,
            shape=(c["tokens"], c["model"].hidden_size), execution=oec.OpExecutionContract(lowering=oec.OpLoweringContract(native_kind=_ADD_SLOT)),
        )
        return (node,), node.op_id


class _HyperResidualBridge(_LogicalResidualBase):
    def before_logical(self, context: _ResidualContext, ready: str) -> tuple[tuple[LogicalOpNode, ...], str, tuple[str, str]]:
        raise NotImplementedError

    def after_logical(self, context: _ResidualContext, output: str, saved: Iterable[str]) -> tuple[tuple[LogicalOpNode, ...], str]:
        raise NotImplementedError


class HyperConnection(_HyperResidualBridge):
    def before_logical(self, context: _ResidualContext, ready: str) -> tuple[tuple[LogicalOpNode, ...], str, tuple[str, str]]:
        c = context
        plan, model = c["plan"], c["model"]
        h, hc, tokens = model.hidden_size, plan.hc_mult, c["tokens"]
        mixed, stage, layer, requests, mode, act_dt = (_HC_MIXED_STREAM_BIAS + hc) * hc, c["stage"], plan.index, c["requests"], c["mode"], model.activation_dtype
        values = _vector_node_logical(
            op_id=c["prefix"] + ".hc_values_fp32", deps=(ready,), stage=stage, layer=layer, requests=requests, phase=mode, family="cast",
            dtype="fp32", shape=(tokens, hc * h), extra_inputs=(("x", (tokens, hc * h), act_dt),),
            execution=oec.OpExecutionContract(pointwise=oec.OpPointwiseContract(hc_role=Slot.of("values_fp32"))),
        )
        project = _gemm_node_logical(
            op_id=c["prefix"] + ".hc_project", deps=(values.op_id,), stage=stage, layer=layer, requests=requests, m=tokens, n=mixed, k=hc * h,
            quant=_gemm_quant(model), category="mhc", phase=mode, activation_dtype="fp32", output_dtype="fp32",
        )
        inverse_rms = _vector_node_logical(
            op_id=c["prefix"] + ".hc_inv_rms", deps=(values.op_id,), stage=stage, layer=layer, requests=requests, phase=mode, family="mhc",
            dtype="fp32", shape=(tokens,), extra_inputs=(("x", (tokens, hc * h), "fp32"),),
            execution=oec.OpExecutionContract(pointwise=oec.OpPointwiseContract(hc_role=Slot.of("inverse_rms"))),
        )
        affine = _vector_node_logical(
            op_id=c["prefix"] + ".hc_affine", deps=(project.op_id, inverse_rms.op_id), stage=stage, layer=layer, requests=requests, phase=mode,
            family="mhc", dtype="fp32", shape=(tokens, mixed), execution=oec.OpExecutionContract(pointwise=oec.OpPointwiseContract(hc_role=Slot.of("affine"))),
        )
        mhc = MhcParams(hc, mixed, plan.hc_sinkhorn_iters)
        sinkhorn = _vector_node_logical(
            op_id=c["prefix"] + ".hc_sinkhorn", deps=(affine.op_id,), stage=stage, layer=layer, requests=requests, phase=mode, family="mhc",
            dtype="fp32", shape=(tokens * mixed,), extra_outputs=(("post", (tokens, hc), "fp32"), ("comb", (tokens, hc, hc), "fp32")),
            ports=oc.OpPortContract(tensor_outputs=(_hc_output("output", "fp32", (tokens, hc)), _hc_output("post", "fp32", (tokens, hc)), _hc_output("comb", "fp32", (tokens, hc, hc)))),
            execution=oec.OpExecutionContract(
                pointwise=oec.OpPointwiseContract(hc_role=Slot.of("sinkhorn")),
                kernels=Slot.of(oxc.KernelExecutionDeclarations(hyper_connection=Slot.of(HyperConnKernelSpec(variant="mhc_sinkhorn", tokens=tokens, hidden_size=h, dtype=DTypeCode.FP32, mhc=Slot.of(mhc))))),
            ),
        )
        mix = _vector_node_logical(
            op_id=c["prefix"] + ".hc_mix", deps=(ready, sinkhorn.op_id), stage=stage, layer=layer, requests=requests, phase=mode, family="mhc",
            dtype=act_dt, shape=(tokens, h), execution=oec.OpExecutionContract(pointwise=oec.OpPointwiseContract(hidden_size=Slot.of(h), hc_mult=Slot.of(hc), hc_role=Slot.of("pre_mix"))),
        )
        nodes = [values, project, inverse_rms, affine, sinkhorn, mix]
        resolve_source: Callable[[str, str], dict[str, str]] = source_reference
        _declare_group_logical(
            nodes, key=c["prefix"] + ".hc_pre", role="hc_pre", family="mhc", members=tuple(n.op_id for n in nodes), entries=(values.op_id,),
            anchor=mix.op_id, block=c.get("structure_block"), scope_role="residual", native_kind="HcPre",
            source=resolve_source(evidence.SOURCE_MODELS_DEEPSEEK_V4_MODEL_PY.reference, "DeepseekV4DecoderLayer.hc_pre"),
        )
        return tuple(nodes), mix.op_id, (ready, sinkhorn.op_id)

    def after_logical(self, context: _ResidualContext, output: str, saved: Iterable[str]) -> tuple[tuple[LogicalOpNode, ...], str]:
        c, (residual, coefficients) = context, saved
        h, hc, tokens = c["model"].hidden_size, c["plan"].hc_mult, c["tokens"]
        node = _vector_node_logical(
            op_id=c["prefix"] + ".hc_post", deps=(output, residual, coefficients), stage=c["stage"], layer=c["plan"].index,
            requests=c["requests"], phase=c["mode"], family="mhc", dtype=c["model"].activation_dtype, shape=(tokens, hc * h),
            ports=oc.OpPortContract(input_bindings=Slot.of((_hc_input(residual), _hc_input(coefficients, "post"), _hc_input(coefficients, "comb")))),
            execution=oec.OpExecutionContract(
                pointwise=oec.OpPointwiseContract(hidden_size=Slot.of(h), hc_mult=Slot.of(hc), hc_role=Slot.of("post_mix")),
                token_work=oec.OpTokenWorkContract(tokens=Slot.of(tokens)),
            ),
        )
        nodes = [node]
        resolve_source: Callable[[str, str], dict[str, str]] = source_reference
        _declare_group_logical(
            nodes, key=c["prefix"] + ".hc_post_group", role="hc_post", family="mhc", members=(node.op_id,), entries=(node.op_id,),
            anchor=node.op_id, block=c.get("structure_block"), scope_role="residual", native_kind="HcPost",
            source=resolve_source(evidence.SOURCE_MODELS_DEEPSEEK_V4_MODEL_PY.reference, "DeepseekV4DecoderLayer.hc_post"),
        )
        return tuple(nodes), node.op_id


class LowRankHyperConnection(_HyperResidualBridge):
    """Qwen4Exp GatedResidual: grouped Gemma norm, low-rank injections."""

    def before_logical(self, context: _ResidualContext, ready: str) -> tuple[tuple[LogicalOpNode, ...], str, tuple[str, str]]:
        c, plan, model = context, context["plan"], context["model"]
        nodes, mix_id, down_id = _lowrank_hc_chain_logical(
            prefix=c["prefix"], deps=(ready,), stage=c["stage"], layer=plan.index, requests=c["requests"], mode=c["mode"],
            tokens=c["tokens"], h=model.hidden_size, hc=max(1, int(plan.hc_mult or 1)), lr=int(plan.hc_lowrank or 0),
            model=model, head=False, block=c.get("structure_block"),
        )
        return tuple(nodes), mix_id, (ready, down_id)

    def after_logical(self, context: _ResidualContext, output: str, saved: Iterable[str]) -> tuple[tuple[LogicalOpNode, ...], str]:
        c = context
        h, hc, tokens = c["model"].hidden_size, max(1, int(c["plan"].hc_mult or 1)), c["tokens"]
        node = _vector_node_logical(
            op_id=c["prefix"] + ".hc_post", deps=(output, *saved), stage=c["stage"], layer=c["plan"].index,
            requests=c["requests"], phase=c["mode"], family="mhc", dtype=c["model"].activation_dtype, shape=(tokens, hc * h),
            execution=oec.OpExecutionContract(pointwise=oec.OpPointwiseContract(hidden_size=Slot.of(h), hc_mult=Slot.of(hc), hc_role=Slot.of("combine"))),
        )
        nodes = [node]
        _declare_group_logical(
            nodes, key=c["prefix"] + ".hc_post_group", role="hc_post", family="mhc", members=(node.op_id,), entries=(node.op_id,),
            anchor=node.op_id, block=c.get("structure_block"), scope_role="residual", native_kind="Qwen4ExpHcCombine",
            source={**_QWEN4_HC_SOURCE.to_dict(), "symbol": "hc_combine"},
        )
        return tuple(nodes), node.op_id


def lowrank_hyper_final_mixer_logical(
    *, prefix: str, deps: str | tuple[str, ...], stage: int, requests: tuple[str, ...],
    tokens: int, model: ModelSpec, mode: str,
) -> tuple[tuple[LogicalOpNode, ...], str]:
    """Collapse the multi-stream residual to hidden before ``lm_head`` as pure SSA nodes."""
    hc = max((p.hc_mult for p in model.layer_plans), default=1)
    lr = max((p.hc_lowrank for p in model.layer_plans), default=1)
    ready = deps if isinstance(deps, tuple) else (deps,)
    nodes, mix_id, _ = _lowrank_hc_chain_logical(
        prefix=prefix, deps=ready, stage=stage, layer=FINAL_LAYER, requests=requests,
        mode=mode, tokens=tokens, h=model.hidden_size, hc=hc, lr=lr, model=model, head=True,
    )
    return tuple(nodes), mix_id


class AttentionResidual(Residual):
    def before_logical(self, context: _ResidualContext, ready: str) -> tuple[tuple[LogicalOpNode, ...], str, str]:
        c, model, tokens = context, context["model"], context["tokens"]
        residual_srcs: tuple[str, ...] = ()
        if "residual_sources" in c:
            residual_srcs = c["residual_sources"]
        sources = tuple({src: True for src in (*residual_srcs, ready)})
        stage, layer, requests, mode, act_dt, h, n_src = c["stage"], c["plan"].index, c["requests"], c["mode"], model.activation_dtype, model.hidden_size, len(sources)
        concat = _vector_node_logical(
            op_id=c["prefix"] + ".residual_concat", deps=sources, stage=stage, layer=layer, requests=requests, phase=mode, family="tensor_copy",
            dtype=act_dt, shape=(tokens, n_src, h), execution=oec.OpExecutionContract(lowering=oec.OpLoweringContract(tensor_copy_kind=Slot.of("contiguous_copy"))),
        )
        values = _vector_node_logical(
            op_id=c["prefix"] + ".residual_values_fp32", deps=(concat.op_id,), stage=stage, layer=layer, requests=requests, phase=mode,
            family="cast", dtype="fp32", shape=(tokens, n_src, h), extra_inputs=(("x", (tokens, n_src, h), act_dt),),
        )
        normalized = norm_logical(
            name=c["prefix"] + ".residual_norm", deps=(values.op_id,), stage=stage, layer=layer, requests=requests,
            tokens=tokens * n_src, width=h, model=replace(model, activation_dtype="fp32"), mode=mode,
        )
        scores = _gemm_node_logical(
            op_id=c["prefix"] + ".residual_scores", deps=(normalized.op_id,), stage=stage, layer=layer, requests=requests,
            m=tokens * n_src, n=1, k=h, quant=_gemm_quant(model), category="param_fp32", phase=mode,
        )
        probabilities = _vector_node_logical(
            op_id=c["prefix"] + ".residual_probabilities", deps=(scores.op_id,), stage=stage, layer=layer, requests=requests,
            phase=mode, family="softmax", dtype="fp32", shape=(tokens, n_src),
        )
        mix = _vector_node_logical(
            op_id=c["prefix"] + ".residual_mix", deps=(probabilities.op_id, values.op_id), stage=stage, layer=layer, requests=requests, phase=mode,
            family="elementwise", dtype="fp32", shape=(tokens * h * n_src,), extra_inputs=(("probabilities", (tokens, n_src), "fp32"), ("values", (tokens, n_src, h), "fp32")),
        )
        output_cast = _vector_node_logical(
            op_id=c["prefix"] + ".residual_output_cast", deps=(mix.op_id,), stage=stage, layer=layer, requests=requests, phase=mode,
            family="cast", dtype=act_dt, shape=(tokens * h,), extra_inputs=(("x", (tokens * h,), "fp32"),),
        )
        nodes = [concat, values, normalized, scores, probabilities, mix, output_cast]
        features = c.get("features")
        is_eager = False
        arch_fam = ""
        if isinstance(features, Software):
            spine_track = features.spine_contract.value.stack_track if features.spine_contract.present else ""
            raw_track = features.stack_context.stack_track if features.stack_context.stack_track else spine_track
            pol = features.execution_overrides.execution_policy
            is_eager = (
                raw_track.strip().lower() in {"eager", "raw_eager"}
                or features.stack_context.raw_eager
                or (pol.present and pol.value.raw_eager.value_or(False))
            )
            arch_fam = features.stack_context.target_arch.strip().upper()
        elif features is not None:
            entries = dict(features.declarations)
            decl_track = entries.get("stack_track")
            if not decl_track:
                spine_val = entries.get("single_spine")
                if isinstance(spine_val, Mapping):
                    track_val = spine_val.get("track_spec")
                    decl_track = track_val.get("track") if isinstance(track_val, Mapping) else spine_val.get("stack_track")
            track = str(decl_track).strip().lower() if decl_track else ""
            is_eager = track == "eager" or bool(entries.get("raw_eager"))
            raw_arch = entries.get("arch_family")
            arch_fam = str(raw_arch).strip().upper() if raw_arch else ""
        attn_res_fused = (not is_eager) and arch_fam in {"A3", "A5"}
        resolve_source: Callable[[str, str], dict[str, str]] = source_reference
        _declare_group_logical(
            nodes, key=c["prefix"] + ".attention_residual_group", role="attn_res_prefix_point", family="attn_res_prefix",
            members=tuple(n.op_id for n in nodes), entries=(concat.op_id,), anchor=output_cast.op_id, block=c.get("structure_block"),
            scope_role="residual", native_kind="AttnResFwd", source=resolve_source(evidence.SOURCE_MODELS_KIMI_K3_PY.reference, "_apply_attention_residual"),
            fusion_status="fused_existing" if attn_res_fused else "unfused_decomposed",
            fusion_reason="shipping_attn_res_fwd_kernel" if attn_res_fused else "decomposed_attention_residual_fp32_chain",
            native_fusion_eligible=not is_eager,
        )
        return tuple(nodes), output_cast.op_id, ready


RESIDUAL_BUILDERS = {"plain": Residual(), "hyper": HyperConnection(), "lowrank_hyper": LowRankHyperConnection(), "attention": AttentionResidual()}


def _padded_layout_declaration(
    existing: Slot[odc.TensorLayoutDeclaration], logical_shape: tuple[int, ...], padded_shape: tuple[int, ...],
) -> odc.TensorLayoutDeclaration:
    contiguous = TensorLayout.contiguous(padded_shape)
    if existing.present:
        decl = existing.value
        same_storage = decl.storage_shape.value_or(()) == padded_shape
        strides = decl.strides if (same_storage and decl.strides) else contiguous.strides
        shape = decl.shape if decl.shape.present else Slot.of(logical_shape)
        storage_elements = (decl.storage_elements if same_storage else Slot.of(math.prod(padded_shape))) if decl.storage_elements.present else EMPTY_SLOT
        return replace(decl, shape=shape, strides=strides, storage_shape=Slot.of(padded_shape), storage_elements=storage_elements)
    return odc.TensorLayoutDeclaration(shape=Slot.of(logical_shape), strides=contiguous.strides, storage_shape=Slot.of(padded_shape))


def _padded_storage_bytes(geom: odc.TensorGeometry, padded_shape: tuple[int, ...], fallback_dt: str) -> Slot[int]:
    if not geom.storage_bytes.present:
        return EMPTY_SLOT
    return Slot.of(int(math.prod(padded_shape) * dtype_bytes(geom.dtype.value.value if geom.dtype.present else fallback_dt)))


def pad_draft_attention_ports_logical(nodes: Iterable[LogicalOpNode], physical_rows: int) -> tuple[LogicalOpNode, ...]:
    """Bind padded TND allocations via typed ``TensorGeometry`` and ``output_layout`` on SSA nodes."""
    result: list[LogicalOpNode] = []
    for node in nodes:
        attention, view = node.execution.attention, node.execution.attention.attention_tensor_view
        if (node.semantic_kind == "attention" and view.present
                and (attention.attention_contract.present or view.value.kind.text_or("") == "paged_gqa")
                and view.value.query.present and view.value.output.present):
            query, output = view.value.query.value, view.value.output.value
            q_shape, o_shape = query.shape.value_or(()), output.shape.value_or(())
            if q_shape and o_shape and q_shape[0] < physical_rows:
                padded_q, padded_o, node_dt = (physical_rows, *q_shape[1:]), (physical_rows, *o_shape[1:]), node_primary_dtype(node).value
                padded_query = replace(
                    query, shape=Slot.of(padded_q), storage_bytes=_padded_storage_bytes(query, padded_q, node_dt),
                    layout=Slot.of(_padded_layout_declaration(query.layout, q_shape, padded_q)) if query.layout.present else EMPTY_SLOT,
                )
                primary_port = node.ports.primary_output.value_or(PortName("output"))
                item_layout = next((it.layout for it in node.ports.tensor_outputs if it.port == primary_port and it.shape.value_or(()) == o_shape and it.layout.present), EMPTY_SLOT)
                base_out = node.ports.output_layout if node.ports.output_layout.present else (output.layout if output.layout.present else item_layout)
                has_out = base_out.present
                ports_out = _padded_layout_declaration(base_out, o_shape if has_out else padded_o, padded_o)
                padded_output = replace(output, shape=Slot.of(padded_o), layout=Slot.of(ports_out) if has_out else EMPTY_SLOT, storage_bytes=_padded_storage_bytes(output, padded_o, node_dt))
                padded_outputs = tuple(
                    replace(
                        it, shape=ports_out.shape if (has_out and ports_out.shape.present) else Slot.of(padded_o),
                        layout=Slot.of(ports_out) if has_out else EMPTY_SLOT, storage_bytes=_padded_storage_bytes(it, padded_o, node_dt),
                    ) if it.port == primary_port and it.shape.value_or(()) == o_shape else it
                    for it in node.ports.tensor_outputs
                )
                node = replace(
                    node,
                    execution=replace(node.execution, attention=replace(
                        attention, attention_tensor_view=Slot.of(replace(view.value, query=Slot.of(padded_query), output=Slot.of(padded_output))),
                        physical_query_rows=Slot.of(physical_rows),
                    )),
                    ports=strip_legacy_port_shapes(replace(node.ports, output_layout=Slot.of(ports_out), tensor_outputs=padded_outputs)),
                )
        result.append(node)
    return tuple(result)


def physical_global_ranks(
    runtime: Software, replicas: Iterable[int], *, machine: Hardware | None = None, stages: Iterable[int] | None = None,
) -> dict[int, tuple[int, ...]]:
    """Global rank scope for DP replicas across declared stages via ``Topology.ranks``."""
    p = runtime.parallel
    tp, dp, pp, pcp = max(1, int(p.tp)), max(1, int(p.dp)), max(1, int(p.pp)), max(1, int(p.pcp))
    stage_list = tuple(range(pp)) if stages is None else tuple(int(s) for s in stages)
    for stage in stage_list:
        if stage < 0 or stage >= pp:
            raise ModelingError(f"body_stage_outside_declared_pp:{stage}:{pp}")
    topo = None
    if machine is not None:
        from mindie_agent.sim.prediction.topology import Topology
        topo = Topology(machine, p)
    width = tp * pcp
    out: dict[int, tuple[int, ...]] = {}
    for replica in replicas:
        r = int(replica)
        if r < 0 or r >= dp:
            raise ModelingError(f"body_replica_outside_declared_dp:{r}:{dp}")
        out[r] = (
            tuple(rank for stage in stage_list for rank in topo.ranks(r, stage))
            if topo is not None else tuple((r * pp + stage) * width + offset for stage in stage_list for offset in range(width))
        )
    return out


def describe_included_components(case: Case | Mapping[str, JsonValue], *, scope: str = "body") -> dict[str, str | int | None]:
    """Return explicit component provenance so callers see body vs model/draft coverage."""
    parsed = parse_case(case)
    is_model_scope, aux = str(scope) == "model", parsed.model.auxiliary
    draft_kind: str | None = None
    if parsed.runtime.engine_feature_essence.present:
        spec = parsed.runtime.engine_feature_essence.value.speculative
        if is_model_scope and aux.present and spec.method != "none" and spec.draft_mode != "none" and spec.num_speculative_tokens > 0:
            raw_mode = spec.draft_mode if spec.draft_mode else spec.method
            draft_kind = "mtp" if str(raw_mode).strip().lower() == "mtp" else "dspark"
    else:
        spec_in = parsed.runtime.speculative_input
        if is_model_scope and spec_in.draft_proposal_count > 0 and aux.present:
            draft_kind = "mtp" if spec_in.draft_mode.strip().lower() == "mtp" else "dspark"
    return {"scope": str(scope), "target_layers": int(parsed.model.layers), "draft_layers": 0, "draft_kind": draft_kind, "embedding_lm_head": is_model_scope}
