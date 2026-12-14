# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock unit tests for Wave II-B3 Step 3a-1B MoE core pure SSA builders."""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

from mindie_agent.contracts.abi_registry import symbols as cann_symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.hub.spine import CanonicalOriginSpine, StepRequest
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId
from mindie_agent.sim.ir.domain_types import SymbolName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
    PeerTraffic,
    PeerTrafficRow,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpMoeContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.frontend import (
    expert_parallelism,
    gated_activation,
    group_list_builders,
    moe_builders,
    moe_init_builders,
    moe_native_calls,
    moe_payloads,
    moe_router_builders,
    moe_slot_builders,
    shared_expert_builders,
)
from mindie_agent.sim.prediction.frontend.moe_transport_config import Transport
from mindie_agent.sim.prediction.fusion_regions import node_primary_shape
from mindie_agent.sim.schema.abi import AbiQueryKey, OperandPortSig

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A5 = "ascend950dt_9582"
_FRONTEND_DIR = Path(__file__).resolve().parents[3] / "mindie_agent" / "sim" / "prediction" / "frontend"
_B3_MOE_CORE_FILES = (
    "expert_parallelism.py",
    "gated_activation.py",
    "group_list_builders.py",
    "moe_builders.py",
    "moe_init_builders.py",
    "moe_native_calls.py",
    "moe_payloads.py",
    "moe_router_builders.py",
    "moe_slot_builders.py",
    "shared_expert_builders.py",
)
_FORBIDDEN_OP_BUILDERS = frozenset({
    "barrier_op",
    "comm_op",
    "gemm_op",
    "vector_op",
    "cache_store_op",
})
_FORBIDDEN_LEGACY_KWARGS = frozenset({
    "semantic_shape",
    "local_shape",
    "padded_shape",
    "launch_shape",
    "flops",
    "vector_ops",
    "hbm_bytes",
    "mte2_bytes",
    "mte3_bytes",
    "link_bytes",
    "recipe",
})
_MAX_LOC = 900


def test_b3_moe_core_ast_zero_legacy_bridge_and_pure_logical_cores() -> None:
    """All 10 MoE-core leaves have 0 legacy bridge calls, 0 legacy builders, <=900 LOC, and pure *_logical cores."""
    for filename in _B3_MOE_CORE_FILES:
        source = (_FRONTEND_DIR / filename).read_text(encoding="utf-8")
        assert len(source.splitlines()) <= _MAX_LOC, f"{filename} exceeds {_MAX_LOC} LOC"
        tree = ast.parse(source, filename=filename)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr.startswith("emit_") and node.attr.endswith("_bridge"):
                raise AssertionError(f"{filename}:{node.lineno} still calls legacy bridge {node.attr}")
            if isinstance(node, ast.Name) and node.id.startswith("emit_") and node.id.endswith("_bridge"):
                raise AssertionError(f"{filename}:{node.lineno} still references legacy bridge {node.id}")
            if isinstance(node, ast.Call):
                callee = node.func.id if isinstance(node.func, ast.Name) else (
                    node.func.attr if isinstance(node.func, ast.Attribute) else ""
                )
                assert callee not in _FORBIDDEN_OP_BUILDERS, f"{filename}:{node.lineno} calls {callee}"
        logical_fns = [
            fn for fn in tree.body
            if isinstance(fn, ast.FunctionDef) and fn.name.endswith("_logical")
        ]
        assert logical_fns, f"{filename} must define at least one *_logical core function"
        for fn in logical_fns:
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Attribute) and sub.attr == "recipe":
                    raise AssertionError(f"{filename}:{sub.lineno} ({fn.name}) accesses .recipe")
                if isinstance(sub, ast.Call):
                    callee = sub.func.id if isinstance(sub.func, ast.Name) else (
                        sub.func.attr if isinstance(sub.func, ast.Attribute) else ""
                    )
                    for kw in sub.keywords:
                        if kw.arg in _FORBIDDEN_LEGACY_KWARGS and not (
                            kw.arg == "recipe" and callee == "NativeCallDeclaration"
                        ):
                            raise AssertionError(
                                f"{filename}:{sub.lineno} ({fn.name}) passes legacy kwarg {kw.arg}"
                            )


def test_moe_router_and_selection_logical_preserve_masked_fill_and_roles() -> None:
    """Native router_gemm_logical, _noaux_tc_chain_logical, raw_selection_logical, and build_selection_logical."""
    case = api.compose_case("deepseek-v4.1-flash", _A5, options={
        "admission_mode": _PROBE, "layers": 4, "dp": 4, "tp": 1, "ep": 4, "quant": "w8a8",
    })
    moe_plan = next(p for p in case.model.layer_plans if p.ffn == "moe")
    casts, router_n, weight_dt, _ = moe_router_builders.router_gemm_logical(
        prefix="s0.l3", plan=moe_plan, deps="s0.l3.ffn_norm", stage=0, requests=("req0",),
        tokens=4, model=case.model, hidden=case.model.hidden_size, mode="decode",
    )
    assert all(isinstance(n, LogicalOpNode) for n in (*casts, router_n))
    assert router_n.semantic_kind == "router"
    router_k = moe_plan.router_input_size or case.model.hidden_size
    assert router_n.execution.matrix.value.matrix_shape == Slot.of((4, moe_plan.num_experts, router_k))

    noaux_nodes = moe_router_builders._noaux_tc_chain_logical(
        prefix="s0.l3", logits_input=router_n.op_id, weight_dtype=weight_dt,
        stage=0, layer=moe_plan.index, requests=("req0",), plan=moe_plan, tokens=4, mode="decode",
    )
    assert len(noaux_nodes) == 7
    assert all(isinstance(n, LogicalOpNode) for n in noaux_nodes)
    mask_node = next(n for n in noaux_nodes if n.op_id.endswith(".router_group_mask"))
    assert mask_node.execution.lowering.native_kind == Slot.of(SymbolName(cann_symbols.InplaceMaskedFillScalar))

    raw_nodes, sel_node, ids_id, weights_id = moe_router_builders.raw_selection_logical(
        prefix="s0.l3", plan=moe_plan, logits_input=router_n.op_id, weight_dtype=weight_dt,
        stage=0, requests=("req0",), tokens=4, mode="decode",
    )
    assert raw_nodes and sel_node.op_id == weights_id and ids_id
    if moe_plan.router_norm_topk:
        norm_n = next(n for n in raw_nodes if n.op_id.endswith(".route_normalize"))
        assert norm_n.execution.moe.ffn_role == Slot.of("route_normalize")
    if float(moe_plan.routed_scaling_factor) != 1.0:
        scale_n = next(n for n in raw_nodes if n.op_id.endswith(".route_scale"))
        assert scale_n.execution.moe.routed_scaling_factor == Slot.of(float(moe_plan.routed_scaling_factor))

    fused_sel = moe_builders.build_selection_logical(
        prefix="s0.l3", plan=moe_plan, logits_input=router_n.op_id, weight_dtype=weight_dt,
        stage=0, requests=("req0",), tokens=4, vocab_size=case.model.vocab_size,
        mode="decode", runtime=case.runtime, arch_family="A5",
    )
    assert fused_sel.fused and any(n.op_id.endswith(".moe_gating_topk") for n in fused_sel.nodes)

    norm_bytes = 4 * case.model.hidden_size * 2
    norm_in = LogicalOpNode(
        op_id="s0.l3.ffn_norm", semantic_kind="rmsnorm", layer_idx=moe_plan.index, role="decode",
        logical_inputs=(TensorSpec("x", (4, case.model.hidden_size), DTypeCode.BF16, norm_bytes),),
        logical_outputs=(TensorSpec("output", (4, case.model.hidden_size), DTypeCode.BF16, norm_bytes),),
        data_deps=("s0.l3.attn_out",), control_deps=(), quant_role="norm", stage=0, requests=("req0",),
    )
    scaled_in = moe_router_builders.sandwich_router_input_logical(prefix="s0.l3", normalized=norm_in)
    assert len(scaled_in) == 3 and scaled_in[1].op_id == "s0.l3.router_scalar"
    sw_nodes, sw_weights, sw_ids_id, sw_w_id = moe_router_builders.sandwich_router_selection_logical(
        prefix="s0.l3", plan=moe_plan, logits_input=router_n.op_id,
        stage=0, requests=("req0",), tokens=4, mode="decode",
    )
    assert len(sw_nodes) == 18 and sw_weights.op_id == sw_w_id and sw_ids_id.endswith(".router_ids_cast")


def test_moe_payloads_builders_and_expert_parallelism_logical_preserve_ffn_roles() -> None:
    """Native moe_builders, moe_payloads, and expert_parallelism SSA cores preserve all Wave B1 ffn_roles."""
    case = api.compose_case("deepseek-v4.1-flash", _A5, options={
        "admission_mode": _PROBE, "layers": 4, "dp": 4, "tp": 1, "ep": 4, "quant": "w8a8",
    })
    moe_plan = next(p for p in case.model.layer_plans if p.ffn == "moe")
    hidden = case.model.hidden_size
    transport = Transport(
        kind="alltoallv", payload_dtype="fp8_e4m3", scale_dtype="fp8_e8m0",
        scale_granularity="block32", histogram_dtype="int64", dispatch_dtype="fp8_e4m3",
        scale_group=32, scale_pack=2,
    )
    hist_nodes, hist_gather = moe_builders.build_transport_histogram_logical(
        prefix="s0.l3", plan=moe_plan, stage=0, requests=("req0",), rows=32.0, ep=4,
        deps="s0.l3.topk", ids_producer="s0.l3.topk", realization=None, mode="decode", transport=transport,
    )
    assert len(hist_nodes) == 2 and hist_gather == "s0.l3.moe_histogram_gather"
    assert node_primary_shape(hist_nodes[1]) == (4, moe_plan.num_experts)

    pack = LogicalOpNode(
        op_id="s0.l3.pack", semantic_kind="routing", layer_idx=moe_plan.index, role="decode",
        logical_inputs=(TensorSpec("x", (32, hidden), DTypeCode.BF16, 32 * hidden * 2),),
        logical_outputs=(TensorSpec("output", (32, hidden), DTypeCode.BF16, 32 * hidden * 2),),
        data_deps=("s0.l3.topk",), control_deps=(), quant_role="routing",
        ports=OpPortContract(topk_ids_producer=Slot.of(NodeId("s0.l3.topk"))),
        stage=0, requests=("req0",),
    )
    q_node = moe_builders.build_transport_quantizer_logical(
        prefix="s0.l3", plan=moe_plan, stage=0, requests=("req0",), pack=pack,
        transport=transport, rows=32.0, width=hidden, partitions=1, mode="decode",
    )
    assert q_node is not None and q_node.semantic_kind == "quantize"

    absorbed_pack, absorbed_id = moe_builders.absorb_init_routing_logical(
        pack=pack,
        quantizer=replace(q_node, quant=replace(q_node.quant, quantization_scope=Slot.of("moe_dispatch_expert_input"))),
        ep=4,
    )
    assert absorbed_id == q_node.op_id and absorbed_pack is not None
    assert absorbed_pack.execution.moe.ffn_role == Slot.of("route_pack")
    assert absorbed_pack.execution.lowering.native_kind == Slot.of(SymbolName(cann_symbols.MoeInitRoutingV3))

    remap_n, rec_n = moe_builders.eplb_overhead_ops_logical(pack, assignments=32, slot_count=64, local_slots=16)
    assert remap_n.op_id == "s0.l3.pack.physical_ids" and rec_n.op_id == "s0.l3.pack.expert_load"

    bf16_transport = Transport(
        kind="alltoallv", payload_dtype="bf16", scale_dtype="",
        scale_granularity="none", histogram_dtype="int64", dispatch_dtype="bf16",
        scale_group=0,
    )
    disp_nodes, _, payload_id = moe_payloads.dispatch_logical(
        prefix="s0.l3", plan=moe_plan, stage=0, requests=("req0",), quantized=pack,
        transport=bf16_transport, rows=32.0, width=hidden, ep=4, partitions=1, mode="decode",
        hist_gather=hist_gather, receive_rows=32, local_experts=16,
    )
    assert payload_id is not None
    roles = {n.execution.moe.ffn_role.text_or("") for n in disp_nodes}
    assert {"expert_quantized_dispatch", "receive_reorder"} <= roles

    unorder_n = moe_payloads.combine_unorder_logical(
        prefix="s0.l3", plan=moe_plan, stage=0, requests=("req0",), deps="s0.l3.expert_down",
        transport=bf16_transport, rows=32.0, width=hidden, ep=4, mode="decode",
        payload_dispatch=payload_id, receive_rows=32, local_experts=16,
    )
    assert unorder_n is not None and unorder_n.execution.moe.ffn_role == Slot.of("combine_unorder")

    plain_disp_nodes, _, _, _, _ = moe_payloads.plain_dispatch_logical(
        prefix="s0.l3", plan=moe_plan, stage=0, requests=("req0",), deps=("s0.l3.pack",), mode="decode",
        tokens=4, latent=hidden, ep=4, collective_meta=(), dispatch_row_bytes=float(hidden * 2),
        dispatch_exchange_bytes=float(32 * hidden * 2 * 3 / 4), dispatch_quant_meta=(), mask_meta=(),
        source_traffic=None, exchange_options={"ep_alltoall": False, "overlap": 0.0, "eplb": 1.0, "ranks_per_node": 4},
        exchange_factor=1.0, receive_rows=32, gate_row_cut=None, received_dtype="bf16",
        received_row_bytes=float(hidden * 2), needs_reorder=True, phys_local_experts=16,
    )
    assert any(n.execution.moe.ffn_role == Slot.of("expert_dispatch") for n in plain_disp_nodes)
    assert any(n.execution.moe.ffn_role == Slot.of("receive_reorder") for n in plain_disp_nodes)

    plain_comb_n = moe_payloads.plain_combine_logical(
        prefix="s0.l3", plan=moe_plan, stage=0, requests=("req0",), deps="s0.l3.expert_down", mode="decode",
        tokens=4, latent=hidden, ep=4, collective_meta=(), combine_row_bytes=float(hidden * 2),
        combine_quant_meta=(), source_traffic=None, activation_dtype="bf16",
    )
    assert plain_comb_n.execution.moe.ffn_role == Slot.of("expert_combine")

    matrix_node = replace(
        plain_comb_n,
        sharding=OpShardingContract(peer_traffic=Slot.of(PeerTraffic(
            model=Slot.of("matrix"),
            rows=(
                PeerTrafficRow(0, (0.0, 1024.0, 1024.0, 1024.0)),
                PeerTrafficRow(1, (1024.0, 0.0, 1024.0, 1024.0)),
                PeerTrafficRow(2, (1024.0, 1024.0, 0.0, 1024.0)),
                PeerTrafficRow(3, (1024.0, 1024.0, 1024.0, 0.0)),
            ),
        ))),
    )
    staged = expert_parallelism.scale_exchange_stages_logical(
        matrix_node, 1.0, {"ep_alltoall": True, "overlap": 0.25, "eplb": 1.0, "ranks_per_node": 2},
        ep=4, top_k=moe_plan.top_k, is_combine=True, num_experts=moe_plan.num_experts,
    )
    assert len(staged) == 2 and all(isinstance(n, LogicalOpNode) for n in staged)


def test_group_list_and_moe_init_logical_lowering() -> None:
    """group_list_builders._lower_logical and moe_init_builders._apply_logical operate purely on SSA nodes."""
    case = api.compose_case("deepseek-v4.1-flash", _A5, options={
        "admission_mode": _PROBE, "layers": 4, "dp": 4, "tp": 1, "ep": 4, "quant": "w8a8",
    })
    pack = LogicalOpNode(
        op_id="s0.l3.pack", semantic_kind="routing", layer_idx=3, role="decode",
        logical_inputs=(TensorSpec("x", (32, 2048), DTypeCode.BF16, 32 * 2048 * 2),),
        logical_outputs=(TensorSpec("output", (32, 2048), DTypeCode.BF16, 32 * 2048 * 2),),
        data_deps=("s0.l3.topk",), control_deps=(), quant_role="routing",
        execution=OpExecutionContract(moe=OpMoeContract(ffn_role=Slot.of("route_pack"), num_experts=Slot.of(4))),
        stage=0, requests=("req0",),
    )
    gmm = LogicalOpNode(
        op_id="s0.l3.gate_up", semantic_kind="grouped_gemm", layer_idx=3, role="decode",
        logical_inputs=(TensorSpec("x", (32, 2048), DTypeCode.INT8, 32 * 2048),),
        logical_outputs=(TensorSpec("output", (32, 4096), DTypeCode.BF16, 32 * 4096 * 2),),
        data_deps=("s0.l3.pack",), control_deps=(), quant_role="grouped_gemm",
        quant=OpQuantContract(activation_format=Slot.of(DTypeCode.INT8), weight_format=Slot.of(DTypeCode.INT8)),
        execution=OpExecutionContract(
            moe=OpMoeContract(ffn_role=Slot.of("gate_up")),
            matrix=Slot.of(MatrixExecutionDeclaration(
                variant=Slot.of("grouped_gemm"),
                expert_rows=Slot.of((8, 8, 8, 8)),
                group_list_values=Slot.of((8, 8, 8, 8)),
            )),
            lowering=OpLoweringContract(matrix_groups=Slot.of(4), matrix_weight_bank_groups=Slot.of(4)),
        ),
        stage=0, requests=("req0",),
    )
    unpack = LogicalOpNode(
        op_id="s0.l3.unpack", semantic_kind="routing", layer_idx=3, role="decode",
        logical_inputs=(TensorSpec("x", (32, 2048), DTypeCode.BF16, 32 * 2048 * 2),),
        logical_outputs=(TensorSpec("output", (4, 2048), DTypeCode.BF16, 4 * 2048 * 2),),
        data_deps=("s0.l3.gate_up",), control_deps=(), quant_role="routing",
        execution=OpExecutionContract(
            moe=OpMoeContract(ffn_role=Slot.of("route_unpack")),
            operands=Slot.of(OperandExecutionDeclaration(inverse_index_producer=Slot.of(NodeId("s0.l3.pack")))),
        ),
        stage=0, requests=("req0",),
    )
    gl_nodes = group_list_builders._lower_logical((pack, gmm), {"grouped_gate_up_activation_quant"})
    assert any(n.semantic_kind == "prefix_sum" for n in gl_nodes)
    gl_gmm = next(n for n in gl_nodes if n.op_id == "s0.l3.gate_up")
    assert gl_gmm.execution.operands.value.group_list_producer.present

    ep1_runtime = replace(case.runtime, parallel=replace(case.runtime.parallel, ep=1), kernels={})
    pack_init = replace(
        pack,
        data_deps=("s0.l3.topk", "s0.l3.ffn_norm"),
        logical_outputs=(TensorSpec("output", (4, 8), DTypeCode.BF16, 4 * 8 * 2),),
        ports=OpPortContract(
            topk_ids_producer=Slot.of(NodeId("s0.l3.topk")),
            payload_producer=Slot.of(NodeId("s0.l3.ffn_norm")),
        ),
    )
    gmm_mxfp8 = replace(
        gmm,
        logical_inputs=(TensorSpec("x", (32, 2048), DTypeCode.FP8_E4M3, 32 * 2048),),
        quant=OpQuantContract(
            activation_format=Slot.of(DTypeCode.FP8_E4M3),
            weight_format=Slot.of(DTypeCode.FP8_E4M3),
            activation_scale_format=Slot.of(DTypeCode.FP8_E8M0),
            activation_group_size=Slot.of(32),
            activation_scale_bytes=Slot.of(float(32 * (2048 // 32))),
        ),
        execution=replace(
            gmm.execution,
            matrix=Slot.of(MatrixExecutionDeclaration(
                variant=Slot.of("grouped_gemm"),
                matrix_shape=Slot.of((32, 4096, 2048)),
                expert_rows=Slot.of((8, 8, 8, 8)),
                group_list_values=Slot.of((8, 8, 8, 8)),
            )),
        ),
    )
    init_nodes = moe_init_builders._apply_logical((pack_init, gmm_mxfp8, unpack), ep1_runtime)
    init_pack = next(n for n in init_nodes if n.op_id == "s0.l3.pack")
    assert init_pack.execution.lowering.native_kind == Slot.of(SymbolName("MoeInitRoutingV3"))
    assert init_pack.semantic_kind == "moe_init_routing"
    init_unpack = next(n for n in init_nodes if n.op_id == "s0.l3.unpack")
    assert init_unpack.execution.operands.value.inverse_index_bytes.present
    # Idempotence: already-lowered MoeInitRoutingV3 node is not re-entered.
    assert moe_init_builders._apply_logical(init_nodes, ep1_runtime) == init_nodes


def test_gated_activation_and_shared_expert_logical_chains() -> None:
    """Gated activation SSA chains (silu/geglu/situ/clipped) and shared_expert_builders SSA lowering."""
    case = api.compose_case("deepseek-v3.2", "ascend910_9392", options={
        "admission_mode": _PROBE, "layers": 4, "tp": 4, "ep": 4, "quant": "w8a8",
    })
    plan = case.model.layer_plans[0]
    swiglu_n = gated_activation.gated_activation_logical(
        plan=plan, op_id="s0.l0.swiglu", deps=("s0.l0.gate_up",), rows=4, width=512,
        dtype="bf16", stage=0, requests=("req0",), phase="decode",
    )
    assert swiglu_n.semantic_kind == "swiglu" and node_primary_shape(swiglu_n) == (4, 512)

    geglu_nodes = gated_activation.unfused_geglu_logical(
        op_id="s0.l0.geglu", deps=("s0.l0.gate_up",), rows=4, width=512, stage=0, layer=0,
        requests=("req0",), dtype="bf16", phase="decode",
    )
    assert len(geglu_nodes) == 2 and all(isinstance(n, LogicalOpNode) for n in geglu_nodes)

    situ_plan = replace(
        plan, ffn_activation="situ", activation_situ_beta=4.0, activation_situ_linear_beta=Slot.of(25.0),
    )
    situ_nodes = gated_activation.situ_eager_chain_logical(
        plan=situ_plan, op_id="s0.l0.situ", deps=("s0.l0.gate_up",), rows=4, width=512,
        dtype="bf16", stage=0, requests=("req0",), phase="decode",
    )
    assert len(situ_nodes) == 12 and all(isinstance(n, LogicalOpNode) for n in situ_nodes)

    clip_plan = replace(plan, ffn_activation="swigluoai", swiglu_limit=7.0)
    clip_n = replace(
        gated_activation.gated_activation_logical(
            plan=clip_plan, op_id="s0.l0.clip", deps=("s0.l0.gate_up",), rows=4, width=512,
            dtype="bf16", stage=0, requests=("req0",), phase="decode",
        ),
        execution=OpExecutionContract(moe=OpMoeContract(ffn_category=Slot.of("dense"))),
    )
    expanded = gated_activation.expand_a5_clipped_swiglu_chain_logical((clip_n,))
    assert len(expanded) > 1 and all(isinstance(n, LogicalOpNode) for n in expanded)

    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(StepRequest("decode", 1, 128, 2, scope="model", admission_mode=_PROBE))
    logical_ops = dict(inv.logical_graph.nodes_by_rank)[0]
    rewritten = shared_expert_builders.lower_shared_experts_logical(logical_ops, case.runtime.stack_version)
    assert len(rewritten) == len(logical_ops) and all(isinstance(n, LogicalOpNode) for n in rewritten)


def test_moe_slot_and_native_calls_logical_bindings() -> None:
    """moe_slot_builders and moe_native_calls native SSA bindings preserve phase ids and MC2 V3 dtypes."""
    case = api.compose_case("deepseek-v4.1-flash", _A5, options={
        "admission_mode": _PROBE, "layers": 4, "dp": 4, "tp": 1, "ep": 4, "quant": "w8a8",
    })
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(StepRequest("decode", 1, 128, 4, scope="model", admission_mode=_PROBE))
    rank0_nodes = dict(inv.logical_graph.nodes_by_rank)[0]
    phases = moe_slot_builders.derive_moe_phase_op_ids_logical(rank0_nodes)
    assert phases and any(op_ids for _, op_ids in phases)

    dispatch_raw = next(n for n in rank0_nodes if n.op_id.endswith(".dispatch"))
    dispatch_bytes = 4 * case.model.hidden_size * 2
    dispatch_node = replace(
        dispatch_raw,
        logical_inputs=(TensorSpec("x", (4, case.model.hidden_size), DTypeCode.BF16, dispatch_bytes),),
    )
    hidden = case.model.hidden_size
    seed_query = AbiQueryKey.create(
        soc_arch="A5",
        sku_id=_A5,
        abi_id=cann_symbols.MoeDistributeDispatchV3,
        graph_motif="moe_dispatch",
        model_scope="target",
        draft_quant_mode="none",
        pr_track="shipping",
        operands=(OperandPortSig.create("x", "bf16", "ND", False, (4, hidden), "dense", (), "none", ()),),
        outputs=(OperandPortSig.create("expand_x", "int8", "ND", False, (32, hidden), "dense", (), "none", ()),),
        rank_placement="ub_ccu_intramachine",
        world_size=4,
        comm_group_id="ep",
        comm_domain_width=4,
        comm_dtype="bf16",
        reduction_kind="none",
        activation_kind="none",
        activation_params=(),
        has_bias=False,
        has_active_mask=False,
        dispatch_quant_mode=2,
        shared_experts_per_rank=1,
        top_k=8,
        moe_expert_num=case.model.layer_plans[-1].num_experts,
        qk_rope_head_dim=0,
        mla_variant="none",
        sfa_dcp_active=False,
        pcp_size=1,
        kv_cache_dtype="none",
        has_kpool_indexer=False,
        dcp_size=1,
        is_act_and_mul=False,
        enabled_stack_passes=frozenset(),
        stack_or_cann_version="9.2.1",
    )
    bound_q = moe_native_calls.bind_mc2_call_logical(
        seed_query, dispatch_node, {dispatch_node.op_id: dispatch_node}, case.model, case.runtime.parallel,
    )
    assert bound_q is not None
    returned = {port.role: port.shape for port in bound_q.outputs}
    for role in ("assist_info_for_combine", "ep_recv_counts", "expand_scales", "expert_token_nums"):
        assert returned[role] == next(g.shape.value for g in dispatch_node.ports.tensor_outputs if g.port.value == role)
    assert bound_q.operands[0].dtype == "bf16"
    assert bound_q.outputs[0].dtype == "int8"
