# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Declare and validate grouped expert fusions on typed SSA ``LogicalOpNode``s."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.sim.backends.abi_registry import registered_soc_archs
from mindie_agent.sim.hub.abi_resolver import grouped_swiglu_abi
from mindie_agent.sim.ir import op_enums
from mindie_agent.sim.ir.bindings import NodeId
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_domain_contracts import (
    DeclarationSource,
    NativeSelection,
)
from mindie_agent.sim.ir.op_semantics import NormPointwiseSemantics, VectorSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction import fusion_regions as fr
from mindie_agent.sim.prediction.frontend.gated_activation import SITU_SOURCE
from mindie_agent.sim.prediction.lowering import is_raw_eager
from mindie_agent.sim.prediction.structure_groups import _DeclaredSubgraph, source_reference
from mindie_agent.sim.schema.abi import AbiQueryKey, OperandPortSig, SocArch
from mindie_agent.sim.schema.common import ModelingError

from .moe_router_builders import (
    _ABI_ARCH_SEARCH_ORDER,
    _MOE_MLP_SOURCE,
    _SITU_ADAPTER_SOURCE,
    MX32_SCALE_GROUP,
    MX32_SCALE_PAIR,
    SITU_OVERLAY_ADAPTER_LINES,
)

if TYPE_CHECKING:
    from mindie_agent.sim.ir.op_contracts import OpQuantContract
    from mindie_agent.sim.ir.total_values import JsonValue
    from mindie_agent.sim.schema.case import Software
    from mindie_agent.sim.schema.model import ModelSpec
    from mindie_agent.sim.schema.stack import StackPairs

    from .moe_router_builders import _AbiVerifier

_BALANCED_ROUTING_BASES = frozenset({
    "forced_balanced_integer_counts",
    "source_force_eplb_masked_integer_counts",
})


def _attach_group_logical(
    nodes: Sequence[LogicalOpNode], *, key: str, role: str, members: Sequence[str], entries: Sequence[str],
    anchor: str, source_fields: Mapping[str, JsonValue] | Mapping[str, Sequence[str | int]] | None,
    fusion_status: str, fusion_reason: str, native_fusion_eligible: bool = True,
) -> tuple[LogicalOpNode, ...]:
    selected, entry_set = frozenset(members), frozenset(entries)
    selection = NativeSelection(
        implementation="", selector_label=fusion_status if native_fusion_eligible else "ineligible", reason=fusion_reason,
    )
    group_source = (
        Slot.of(DeclarationSource(
            name=key, repository=str(source_fields.get("repository") or ""),
            revision=str(source_fields.get("revision") or ""), path=str(source_fields.get("relative_path") or ""),
            symbol=str(source_fields.get("symbol") or ""), sha256=str(source_fields.get("source_sha256") or ""),
        )) if source_fields else EMPTY_SLOT
    )
    membership = _DeclaredSubgraph(
        key=key, role=Slot.of(op_enums.parse_structure_role(role)), block=Slot.of("ffn"),
        kind=Slot.of("moe"), member_ids=tuple(NodeId(m) for m in members), output_ports=(),
        entry_ids=tuple(NodeId(e) for e in entries), outputs=(), selection=Slot.of(selection),
        source=group_source, native_fusion_eligible=native_fusion_eligible,
    )
    out: list[LogicalOpNode] = []
    for node in nodes:
        if node.op_id not in selected:
            out.append(node)
            continue
        low = node.execution.lowering
        out.append(replace(node, execution=replace(node.execution, lowering=replace(
            low, structure_block=Slot.of("ffn"), structure_role=Slot.of("body"),
            structure_subgraph_memberships=(*low.structure_subgraph_memberships, membership),
            structure_subgraph_entries=(*low.structure_subgraph_entries, membership) if node.op_id in entry_set else low.structure_subgraph_entries,
            structure_subgraphs=(*low.structure_subgraphs, membership) if node.op_id == anchor else low.structure_subgraphs,
        ))))
    return tuple(out)


def _activation_format(quant: OpQuantContract, default: str = "") -> str:
    return quant.activation_format.value.value if quant.activation_format.present else default


def _normalize_abi_dtype(dtype: str) -> str:
    low = str(dtype or "").strip().lower()
    aliases = {
        "fp8_e4m3": "fp8_e4m3fn", "fp8": "fp8_e4m3fn", "mxfp4": "fp4_e2m1",
        "fp4": "fp4_e2m1", "e8m0": "fp8_e8m0", "bfloat16": "bf16", "float16": "fp16", "float32": "fp32",
    }
    return aliases.get(low, low)


def _build_moe_abi_query(
    *, target_arch: SocArch, stack_or_cann_version: str, sku: str, abi_id: str, act_kind: str,
    rows: int, latent: int, expert_width: int, local_experts: int,
    in_dt: str, w_dt: str, out_dt: str, in_scale: str, out_scale: str, in_group: tuple[int, ...],
) -> AbiQueryKey:
    operands: tuple[OperandPortSig, ...]
    situ = abi_id == "GroupedMatmulSituQuant"
    if situ:
        input_scales = (rows, latent // MX32_SCALE_PAIR, 2)
        weight_scales = (local_experts, 2 * expert_width, latent // MX32_SCALE_PAIR, 2)
        operands = (
            OperandPortSig.create(role="x", dtype=in_dt, layout="ND", transposed=False, shape=(rows, latent),
                                  quant_mode="mx_fp8", group_shape=in_group, scale_dtype=in_scale, scale_shape=input_scales),
            OperandPortSig.create(role="weight", dtype=w_dt, layout="FRACTAL_NZ", transposed=False,
                                  shape=(local_experts, latent, 2 * expert_width), quant_mode="mx_fp4",
                                  group_shape=in_group, scale_dtype=in_scale, scale_shape=weight_scales),
            OperandPortSig.create("weight_scale", in_scale, "ND", False, weight_scales, "dense", (), "none", ()),
            OperandPortSig.create("x_scale", in_scale, "ND", False, input_scales, "dense", (), "none", ()),
            OperandPortSig.create("group_list", "int64", "ND", False, (local_experts,), "none", (), "none", ()),
        )
    elif abi_id == cann_symbols.GroupedMatmulSwigluQuant:
        w_qmode = "w4a8_int" if w_dt == "int4" else "per_channel_int8"
        ws_dt, ws_qmode = ("uint64", "none") if w_dt == "int4" else ("fp32", "dense")
        operands = (
            OperandPortSig.create(role="x", dtype=in_dt, layout="ND", transposed=False, shape=(rows, latent),
                                  quant_mode="per_token_int8", group_shape=in_group, scale_dtype=in_scale, scale_shape=(rows,)),
            OperandPortSig.create(role="weight", dtype=w_dt, layout="FRACTAL_NZ", transposed=False,
                                  shape=(latent, 2 * expert_width), quant_mode=w_qmode,
                                  group_shape=(), scale_dtype="fp32", scale_shape=(2 * expert_width,)),
            OperandPortSig.create(role="weight_scale", dtype=ws_dt, layout="ND", transposed=False,
                                  shape=(2 * expert_width,), quant_mode=ws_qmode, group_shape=(), scale_dtype="none", scale_shape=()),
            OperandPortSig.create(role="x_scale", dtype=in_scale, layout="ND", transposed=False,
                                  shape=(rows,), quant_mode="dense", group_shape=(), scale_dtype="none", scale_shape=()),
            OperandPortSig.create(role="group_list", dtype="int64", layout="ND", transposed=False,
                                  shape=(max(1, local_experts),), quant_mode="none", group_shape=(), scale_dtype="none", scale_shape=()),
        )
    else:
        if in_dt == "fp8_e4m3fn":
            x_qmode, w_qmode = "mx_fp8", ("mx_fp4" if w_dt == "fp4_e2m1" else "mx_fp8")
        elif in_dt == "fp4_e2m1":
            x_qmode, w_qmode = "mx_fp4", "mx_fp4"
        elif in_dt in {"bf16", "fp16", "fp32"}:
            x_qmode, w_qmode = "dense", "dense"
        else:
            x_qmode, w_qmode = "per_token_int8", ("w4a8_int" if w_dt == "int4" else "per_channel_int8")
        operands = (
            OperandPortSig.create(role="x", dtype=in_dt, layout="ND", transposed=False, shape=(rows, latent),
                                  quant_mode=x_qmode, group_shape=in_group, scale_dtype=in_scale,
                                  scale_shape=() if in_scale == "none" else (rows,)),
            OperandPortSig.create(role="w", dtype=w_dt, layout="FRACTAL_NZ", transposed=False, shape=(latent, 2 * expert_width),
                                  quant_mode=w_qmode, group_shape=in_group, scale_dtype=in_scale,
                                  scale_shape=() if in_scale == "none" else (2 * expert_width,)),
        )
    outputs = (
        OperandPortSig.create(role="y", dtype=out_dt, layout="ND", transposed=False, shape=(rows, expert_width),
                              quant_mode="dense", group_shape=(), scale_dtype="none", scale_shape=()),
        OperandPortSig.create(role="y_scale", dtype=out_scale, layout="ND", transposed=False,
                              shape=(rows, expert_width // MX32_SCALE_PAIR, 2) if situ else (rows,),
                              quant_mode="none", group_shape=(), scale_dtype="none", scale_shape=()),
    )
    return AbiQueryKey.create(
        soc_arch=target_arch, sku_id=sku, abi_id=abi_id,
        graph_motif="grouped_matmul_situ_quant" if situ else f"moe_grouped_gate_up_{act_kind}_quant",
        model_scope="target", draft_quant_mode="none", pr_track="shipping", operands=operands, outputs=outputs,
        rank_placement="local", world_size=1, comm_group_id="local", comm_domain_width=1, comm_dtype="none",
        reduction_kind="none", activation_kind="none" if situ else act_kind, activation_params=(),
        has_bias=False, has_active_mask=False, dispatch_quant_mode=0, shared_experts_per_rank=0, top_k=0,
        moe_expert_num=max(1, local_experts), qk_rope_head_dim=0, mla_variant="none", sfa_dcp_active=False,
        pcp_size=1, kv_cache_dtype="none", has_kpool_indexer=False, dcp_size=1, is_act_and_mul=True,
        enabled_stack_passes=frozenset(), stack_or_cann_version=stack_or_cann_version,
    )


def grouped_situ_abi_query(
    *, sku: str, release: str, rows: int, input_width: int, expert_width: int, experts: int, payload_dtype: str,
) -> AbiQueryKey:
    return _build_moe_abi_query(
        target_arch="A5", sku=sku, stack_or_cann_version=release, abi_id="GroupedMatmulSituQuant",
        act_kind="situ", rows=rows, latent=input_width, expert_width=expert_width, local_experts=experts,
        in_dt="fp8_e4m3fn", w_dt="fp4_e2m1", out_dt=_normalize_abi_dtype(payload_dtype),
        in_scale="fp8_e8m0", out_scale="fp8_e8m0", in_group=(MX32_SCALE_GROUP,),
    )


def _probe_grouped_moe_fusion_status_logical(
    *, runtime: Software | None, activation: LogicalOpNode, gate: LogicalOpNode,
    gate_quant: OpQuantContract, down_quant: OpQuantContract, latent: int, expert_width: int,
    local_experts: int, situ_mx_domain: bool, abi_registry: _AbiVerifier | None = None,
) -> tuple[str, str]:
    if abi_registry is None:
        return "fused_new_kernel_required", "grouped_moe_abi_registry_missing"
    ctx = runtime.stack_context if runtime is not None else None
    arch = str((ctx.target_arch or ctx.va_profile_hardware_arch) if ctx is not None else "").strip().upper()
    sku = str(ctx.hardware_sku if ctx is not None else "").strip().lower()
    registered = registered_soc_archs()
    if arch and arch not in registered:
        return "fused_new_kernel_required", f"probed_abi_unsupported_arch:{arch}"
    gate_sh = fr.node_matrix_shape(gate) or fr.node_primary_shape(gate)
    rows = max(1, int(gate_sh[0]) if gate_sh else 1)
    in_dt = _normalize_abi_dtype(_activation_format(gate_quant))
    w_dt = _normalize_abi_dtype(gate_quant.weight_format.text_or(""))
    out_dt = _normalize_abi_dtype(_activation_format(down_quant))
    in_scale = _normalize_abi_dtype(gate_quant.activation_scale_format.text_or(""))
    out_scale = _normalize_abi_dtype(down_quant.activation_scale_format.text_or(""))
    if in_scale in {"", "none"} and (in_dt not in {"bf16", "fp16", "fp32"} or gate_quant.activation_scale_bytes.value_or(0)):
        raise ModelingError(f"grouped_moe_input_scale_dtype_required:{gate.op_id}")
    if out_scale in {"", "none"}:
        raise ModelingError(f"grouped_moe_output_scale_dtype_required:{activation.op_id}")
    in_scale = in_scale or "none"
    in_group = (MX32_SCALE_GROUP,) if int(gate_quant.activation_group_size.value_or(0) or 0) == MX32_SCALE_GROUP else ()
    act_kind = "situ" if activation.semantic_kind == "situ" else "swiglu"
    if act_kind == "situ" and not situ_mx_domain:
        return "unfused_decomposed", "grouped_situ_quant_requires_mx_geometry"
    target_archs = (arch,) if arch else (
        *(c for c in _ABI_ARCH_SEARCH_ORDER if c in registered),
        *(c for c in registered if c not in _ABI_ARCH_SEARCH_ORDER),
    )
    last_reason = "probed_abi_rejected"
    for target_arch in target_archs:
        snapshot = abi_registry.get_snapshot(target_arch)
        probe_sku = sku or (snapshot.sku_id if arch and arch not in _ABI_ARCH_SEARCH_ORDER else "generic_sku")
        if activation.semantic_kind == "situ":
            candidates: tuple[str, ...] = ("GroupedMatmulSituQuant",)
        elif target_arch in {"A2", "A3"} and w_dt == "int4":
            candidates = (cann_symbols.GroupedMatmulSwigluQuantV2,)
        else:
            fused = grouped_swiglu_abi(target_arch)
            candidates = (fused.symbol,) if fused is not None else ()
        for abi_id in candidates:
            verdict = abi_registry.verify(_build_moe_abi_query(
                target_arch=target_arch, sku=probe_sku, abi_id=abi_id, act_kind=act_kind,
                stack_or_cann_version=snapshot.stack_or_cann_version, rows=rows, latent=latent,
                expert_width=expert_width, local_experts=local_experts, in_dt=in_dt, w_dt=w_dt,
                out_dt=out_dt, in_scale=in_scale, out_scale=out_scale, in_group=in_group,
            ))
            if verdict.status == "admitted_shipping":
                return "fused_framework_enable", f"probed_abi_shipping:{verdict.matched_entry_id}"
            if verdict.status == "admitted_proposed_pr":
                return "fused_framework_enable", f"probed_abi_proposed:{verdict.matched_entry_id}"
            last_reason = verdict.rejection_reason or last_reason
    return "fused_new_kernel_required", f"probed_abi_rejected:{last_reason}"


def declare_gate_up_fusion_group_logical(
    *, nodes: Sequence[LogicalOpNode], runtime: Software | None, prefix: str, activation: LogicalOpNode,
    gate_nodes: Sequence[LogicalOpNode], gate: LogicalOpNode, down: LogicalOpNode, local_experts: int, latent: int,
    expert_width: int, routing_metadata: StackPairs, model: ModelSpec, abi_registry: _AbiVerifier | None = None,
) -> tuple[tuple[LogicalOpNode, ...], bool, bool]:
    """Declare the on-chip grouped gate-up + activation/quantization interface on SSA nodes."""
    del routing_metadata
    work = tuple(nodes)
    gate_quant, down_quant = gate.quant, down.quant
    raw_eager = is_raw_eager(runtime)
    semantic = activation.semantics.value if activation.semantics.present else None
    scalar = semantic.activation if isinstance(semantic, NormPointwiseSemantics) else (
        semantic.situ.value if isinstance(semantic, VectorSemantics) and semantic.situ.present else None
    )
    linear_beta = scalar.linear_beta.value_or(0.0) if scalar is not None and scalar.kind == "situ" else 0.0
    has_quant_pass = bool(runtime and "activation_quantization" in runtime.lowering_passes)
    has_routed_mx_scales = bool(down_quant.activation_scale_bytes.value_or(0) and down_quant.activation_scale_format.text_or("") == "fp8_e8m0" and not raw_eager)
    member_ids = (*(g.op_id for g in gate_nodes), activation.op_id)
    if not (down_quant.activation_scale_bytes.value_or(0) and (has_quant_pass or has_routed_mx_scales)):
        group_role = "grouped_gate_up_act"
        reason = "unquantized_expert_activation" if has_quant_pass else "activation_quantization_pass_disabled"
        src = SITU_SOURCE if activation.semantic_kind == "situ" else source_reference(_MOE_MLP_SOURCE.relative_path, "grouped_matmul_swiglu_quant_v2")
        updated = _attach_group_logical(
            work, key=f"{prefix}.{group_role}", role=group_role, members=member_ids, entries=(gate_nodes[0].op_id,),
            anchor=activation.op_id, source_fields=src, fusion_status="unfused_decomposed", fusion_reason=reason,
            native_fusion_eligible=False,
        )
        return updated, False, False
    group_role = "grouped_gate_up_situ_quant" if activation.semantic_kind == "situ" else "grouped_gate_up_activation_quant"
    group_key = f"{prefix}.{group_role}"
    if has_quant_pass:
        work = tuple(
            replace(n, execution=replace(n.execution, lowering=replace(
                n.execution.lowering, input_conversion_subgraphs=(*n.execution.lowering.input_conversion_subgraphs, group_key),
            ))) if n.op_id == down.op_id else n
            for n in work
        )
    situ_mx_domain = (
        activation.semantic_kind == "situ" and fr.node_primary_dtype(activation).value == gate_quant.output_format.text_or("") == "bf16"
        and _activation_format(gate_quant) == _activation_format(down_quant) == "fp8_e4m3"
        and gate_quant.weight_format.text_or("") == "mxfp4" and model.quant.value.expert_block == MX32_SCALE_GROUP
        and gate_quant.activation_group_size.value_or(0) == down_quant.activation_group_size.value_or(0) == MX32_SCALE_GROUP
        and gate_quant.activation_scale_format.text_or("") == down_quant.activation_scale_format.text_or("") == "fp8_e8m0"
        and gate_quant.activation_scale_shape.value_or(())[1:] == (latent // MX32_SCALE_PAIR, 2)
        and down_quant.activation_scale_shape.value_or(())[1:] == (expert_width // MX32_SCALE_PAIR, 2)
        and latent % MX32_SCALE_PAIR == expert_width % MX32_SCALE_PAIR == 0 and bool(linear_beta)
    )
    situ_native_source: dict[str, JsonValue] = {
        **_SITU_ADAPTER_SOURCE.to_dict(), "base_revision": _SITU_ADAPTER_SOURCE.revision,
        "source_state": "independent_local_delivery_overlay", "archive": "gmmsituquant-latest-0916/gmmsituquant-latest-overlay.zip",
        "archive_sha256": "fd5ded62862cabd7b686feceadcd8f39b692bdbb1989eb93c72eea29f4fc11da",
        "path": _SITU_ADAPTER_SOURCE.relative_path, "sha256": _SITU_ADAPTER_SOURCE.source_sha256,
        "lines": list(SITU_OVERLAY_ADAPTER_LINES), "symbol": "RunV2Core",
        "scope": "independent_source_semantics; not_capture_binary_identity",
    }
    f_status, f_reason = _probe_grouped_moe_fusion_status_logical(
        runtime=runtime, activation=activation, gate=gate, gate_quant=gate_quant, down_quant=down_quant,
        latent=latent, expert_width=expert_width, local_experts=local_experts, situ_mx_domain=situ_mx_domain,
        abi_registry=abi_registry,
    )
    canonicalize_balanced = (
        runtime is not None and not raw_eager and "gmm_swiglu_quant" in runtime.lowering_passes
        and f_reason.startswith("probed_abi_shipping:") and activation.semantic_kind == "swiglu"
        and len(gate_nodes) == 1 and gate_nodes[0].execution.moe.routing_basis.text_or("") in _BALANCED_ROUTING_BASES
        and not runtime.kernels.get("recipes")
    )
    src_ref: Mapping[str, JsonValue] | Mapping[str, Sequence[str | int]] = (
        (situ_native_source if situ_mx_domain else SITU_SOURCE)
        if activation.semantic_kind == "situ"
        else source_reference(_MOE_MLP_SOURCE.relative_path, "grouped_matmul_swiglu_quant_v2")
    )
    updated = _attach_group_logical(
        work, key=group_key, role=group_role, members=member_ids, entries=(gate_nodes[0].op_id,),
        anchor=activation.op_id, source_fields=src_ref, fusion_status=f_status, fusion_reason=f_reason,
    )
    return updated, True, canonicalize_balanced
