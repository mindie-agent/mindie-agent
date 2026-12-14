# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock unit tests for Wave II-B3 Step 3a-2 MC2 / MoE Transport / Grouped / Collective SSA builders."""
from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, PortName
from mindie_agent.sim.ir.domain_types import AxisName
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    LogicalMatrixGeometry,
    LogicalOpAttributes,
    TensorGeometry,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpPointwiseContract,
    OpTokenWorkContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixExecutionDeclaration,
    Mc2RoutingDeclaration,
    OperandExecutionDeclaration,
    TransportExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction import feedforward
from mindie_agent.sim.prediction.frontend import (
    collective_builders,
    grouped_call_builders,
    grouped_int32_builders,
    local_expert_reduce,
    mc2_fullmesh_calls,
    mc2_unfused_builders,
    mc2_v2_calls,
    moe_caller_plan,
    moe_payloads,
    moe_transport_builders,
    moe_transport_config,
)
from mindie_agent.sim.schema.case import Software
from mindie_agent.sim.schema.parallel import ParallelSpec

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"
_PRED_DIR = Path(__file__).resolve().parents[3] / "mindie_agent" / "sim" / "prediction"
_FRONTEND_DIR = _PRED_DIR / "frontend"
_B3_MOE_MC2_FILES = (
    "collective_builders.py",
    "grouped_call_builders.py",
    "grouped_int32_builders.py",
    "local_expert_reduce.py",
    "mc2_fullmesh_calls.py",
    "mc2_unfused_builders.py",
    "mc2_v2_calls.py",
    "moe_caller_plan.py",
    "moe_transport_builders.py",
    "moe_transport_config.py",
)
_MAX_LOC = 900
_MIN_LOGICAL_CORES = 15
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
    "precision_abi",
})
_ALLOWED_RECIPE_IR_TYPES = frozenset({"NativeCallDeclaration", "FusionOriginScope"})


def test_b3_moe_mc2_ast_zero_bridge_and_pure_logical_cores() -> None:
    """All 10 leaves have 0 legacy bridge calls, 0 legacy builders, <= 900 LOC, and pure *_logical cores."""
    total_logical_fns = 0
    for filename in _B3_MOE_MC2_FILES:
        source = (_FRONTEND_DIR / filename).read_text(encoding="utf-8")
        lines = source.splitlines()
        assert len(lines) <= _MAX_LOC, f"{filename} exceeds {_MAX_LOC} LOC ({len(lines)})"
        tree = ast.parse(source, filename=filename)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr.startswith("emit_") and node.attr.endswith("_bridge"):
                raise AssertionError(f"{filename}:{node.lineno} still calls legacy bridge {node.attr}")
            if isinstance(node, ast.Name) and node.id.startswith("emit_") and node.id.endswith("_bridge"):
                raise AssertionError(f"{filename}:{node.lineno} still references legacy bridge {node.id}")
            if isinstance(node, ast.Call):
                callee = (
                    node.func.id
                    if isinstance(node.func, ast.Name)
                    else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
                )
                assert callee not in _FORBIDDEN_OP_BUILDERS, f"{filename}:{node.lineno} calls {callee}"
        logical_fns = [
            fn for fn in ast.walk(tree)
            if isinstance(fn, ast.FunctionDef) and fn.name.endswith("_logical")
        ]
        assert logical_fns, f"{filename} must define at least one *_logical core function"
        total_logical_fns += len(logical_fns)
        for fn in logical_fns:
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Attribute) and sub.attr in {"recipe", "precision_abi"}:
                    raise AssertionError(f"{filename}:{sub.lineno} ({fn.name}) accesses .{sub.attr}")
                if isinstance(sub, ast.Call):
                    callee = (
                        sub.func.id
                        if isinstance(sub.func, ast.Name)
                        else (sub.func.attr if isinstance(sub.func, ast.Attribute) else "")
                    )
                    for kw in sub.keywords:
                        if kw.arg in _FORBIDDEN_LEGACY_KWARGS and not (
                            kw.arg == "recipe" and callee in _ALLOWED_RECIPE_IR_TYPES
                        ):
                            raise AssertionError(
                                f"{filename}:{sub.lineno} ({fn.name}) passes legacy kwarg {kw.arg}"
                            )
    assert total_logical_fns >= _MIN_LOGICAL_CORES


def test_collective_builders_vocab_and_hccl_logical_invariants() -> None:
    """collective_builders *_logical cores emit pure SSA nodes with typed sharding and transport."""
    for family in ("allgather", "reduce_scatter", "alltoall"):
        nodes = collective_builders.vocab_collective_logical(
            op_id=f"vocab.{family}", deps=("vocab.in",), stage=0, requests=("req",),
            phase="decode", dtype="bf16", ranks=4, rows=4, width=64, family=family, stride=1,
        )
        assert len(nodes) == 1 and isinstance(nodes[0], LogicalOpNode)
        assert nodes[0].op_id == f"vocab.{family}"
        assert nodes[0].semantic_kind == family
        assert nodes[0].sharding.collective == Slot.of(family)
        assert not nodes[0].ports.input_shape.present and not nodes[0].ports.output_shape.present

    emb_nodes = collective_builders.vocab_embedding_logical(
        deps=("in",), requests=("req",), phase="decode", dtype="bf16",
        ranks=4, rows=3, padded_rows=4, hidden=64, stride=1,
    )
    assert emb_nodes and all(isinstance(n, LogicalOpNode) for n in emb_nodes)
    assert any(n.op_id == "embedding" for n in emb_nodes)
    lookup_node = next(n for n in emb_nodes if n.op_id == "embedding")
    assert lookup_node.semantic_kind == "embedding"
    assert not lookup_node.ports.input_shape.present and not lookup_node.ports.output_shape.present

    runtime = Software(
        parallel=ParallelSpec(tp=4, dp=1, ep=4),
        kernels={
            "hccl": {
                "allreduce": {
                    "axes": ["tp"],
                    "expansion": "AIV",
                    "template": "mesh_oneshot",
                },
            },
        },
    )
    ar_node = LogicalOpNode(
        op_id="s0.l0.ar", semantic_kind="allreduce", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", (8, 128), DTypeCode.BF16, 2048),),
        logical_outputs=(TensorSpec("output", (8, 128), DTypeCode.BF16, 2048),),
        data_deps=("s0.l0.mm",), control_deps=(), quant_role="collective",
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp")), comm_group_size=Slot.of(4)),
        stage=0, requests=("req",),
    )
    lowered_nodes = collective_builders.lower_hccl_logical((ar_node,), runtime, "bf16")
    assert len(lowered_nodes) == 1 and lowered_nodes[0].op_id == "s0.l0.ar"
    assert lowered_nodes[0].execution.transport.present
    assert lowered_nodes[0].execution.transport.value.collective.value.protocol.present
    proto = lowered_nodes[0].execution.transport.value.collective.value.protocol.value
    assert proto.algorithm == "fullmesh" and proto.collective == "allreduce"
    assert lowered_nodes[0].execution.transport.value.collective.value.hccl_expansion_mode == Slot.of("AIV")


def test_grouped_call_and_local_expert_reduce_logical_invariants() -> None:
    """grouped_call_builders and local_expert_reduce *_logical cores emit pure SSA contracts."""
    args = {"expert_rows": (4, 0, 4, 4), "k": 128, "n": 256, "phase": "primitive"}
    spec, nodes = grouped_call_builders.build_quantized_grouped_call_logical(args)
    assert spec.rows == 12 and spec.groups == 3
    assert len(nodes) == 1 and isinstance(nodes[0], LogicalOpNode)
    assert nodes[0].semantic_kind == "grouped_gemm"
    assert nodes[0].logical_outputs[0].shape == (12, 256)
    assert nodes[0].role == "decode"

    src_args = {**args, "tiling": {"base_m": 64, "base_n": 128, "base_k": 64, "used_cores": 8}}
    src_spec, tiling, src_nodes = grouped_call_builders.build_quantized_grouped_source_call_logical(src_args)
    assert src_spec == spec and tiling.base_m == 64
    assert len(src_nodes) == 1 and src_nodes[0].op_id == nodes[0].op_id
    assert src_nodes[0].source_boundary == "kernel"

    act_node = LogicalOpNode(
        op_id="s0.l1.expert_act", semantic_kind="swiglu", layer_idx=1, role="decode",
        logical_inputs=(TensorSpec("x", (16, 128), DTypeCode.BF16, 4096),),
        logical_outputs=(TensorSpec("output", (16, 64), DTypeCode.BF16, 2048),),
        data_deps=("s0.l1.expert_up",), control_deps=(), quant_role="vector",
        quant=OpQuantContract(
            activation_scale_shape=Slot.of((16,)), activation_scale_bytes=Slot.of(64.0),
        ),
        stage=0, requests=("req",),
    )
    red_node = LogicalOpNode(
        op_id="s0.l1.expert_reduce", semantic_kind="allreduce", layer_idx=1, role="decode",
        logical_inputs=(TensorSpec("x", (8, 64), DTypeCode.BF16, 1024),),
        logical_outputs=(TensorSpec("output", (8, 64), DTypeCode.BF16, 1024),),
        data_deps=("s0.l1.expert_down",), control_deps=(), quant_role="collective",
        sharding=OpShardingContract(comm_axis=Slot.of(AxisName("tp")), comm_group_size=Slot.of(4)),
        stage=0, requests=("req",),
    )
    ag_caller = local_expert_reduce.AllGatherExpertCaller(tokens=8, top_k=2, experts=16, ep=4)
    ag_act_node = ag_caller.tag_activation_logical(act_node, 4.0)
    assert ag_act_node.logical_outputs[0].shape == (4, 64)
    assert ag_act_node.quant.activation_scale_shape == Slot.of((4,))
    assert ag_act_node.quant.activation_scale_bytes == Slot.of(16.0)
    assert ag_act_node.ports.tensor_inputs[0].layout.value.storage_shape == Slot.of((16, 64))
    ag_red_node = ag_caller.tag_reduce_logical(red_node)
    assert ag_red_node == red_node

    ler_caller = local_expert_reduce.LocalExpertReduce(
        tokens=8, top_k=2, experts=16, ep=4,
    )
    ler_act_node = ler_caller.tag_activation_logical(act_node, 4.0)
    assert ler_act_node.execution.token_work.expected_rows == Slot.of(4.0)
    assert ler_act_node.execution.lowering.caller == Slot.of(local_expert_reduce.LOCAL_EXPERT_REDUCE)
    assert ler_act_node.execution.kernels.value.full_allocation_shape.present
    ler_red_node = ler_caller.tag_reduce_logical(red_node)
    assert ler_red_node.execution.lowering.caller == Slot.of(local_expert_reduce.LOCAL_EXPERT_REDUCE)


def test_moe_caller_plan_and_transport_config_logical_invariants() -> None:
    """moe_caller_plan and moe_transport_config *_logical cores emit pure SSA contracts."""
    quant = moe_transport_config.AllGatherQuantization("fp8_e4m3", "fp8_e8m0", group=32, pack=2)
    part = moe_caller_plan.AllGatherTokenPartition(
        full_rows=12, local_rows=64, tp=4, axis="ep", group_size=4, rows_per_rank=16,
        input_quant=quant,
    )
    prep_nodes = part.prepare_logical(
        prefix="s0.l0", input_id="s0.l0.norm", logits_id="s0.l0.router",
        width=256, experts=32, stage=0, layer=0, requests=("req",),
        phase="decode", dtype="bf16", logits_dtype="fp32",
    )
    assert prep_nodes and all(isinstance(n, LogicalOpNode) for n in prep_nodes)
    assert any(n.semantic_kind == "allgather" for n in prep_nodes)
    fin_nodes = part.finalize_logical(
        prefix="s0.l0", source="s0.l0.expert_out", width=256,
        stage=0, layer=0, requests=("req",), phase="decode", dtype="bf16",
    )
    assert fin_nodes and all(isinstance(n, LogicalOpNode) for n in fin_nodes)
    assert fin_nodes[0].sharding.collective == Slot.of("reduce_scatter")
    assert fin_nodes[0].data_deps == ("s0.l0.expert_out",)

    down_node = LogicalOpNode(
        op_id="s0.l1.expert_down", semantic_kind="elementwise", layer_idx=1, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("output", (8, 64), DTypeCode.BF16, 1024),),
        data_deps=(), control_deps=(), quant_role="vector",
    )
    reduce_node = LogicalOpNode(
        op_id="s0.l1.expert_reduce", semantic_kind="allreduce", layer_idx=1, role="decode",
        logical_inputs=(TensorSpec("x", (8, 64), DTypeCode.BF16, 1024),),
        logical_outputs=(TensorSpec("output", (8, 64), DTypeCode.BF16, 1024),),
        data_deps=(down_node.op_id,), control_deps=(), quant_role="collective",
        sharding=OpShardingContract(comm_axis=Slot.of(AxisName("tp")), comm_group_size=Slot.of(4)),
        stage=0, requests=("req",),
    )
    unpack_node = LogicalOpNode(
        op_id="s0.l1.unpack", semantic_kind="routing", layer_idx=1, role="decode",
        logical_inputs=(TensorSpec("x", (8, 64), DTypeCode.BF16, 1024),),
        logical_outputs=(TensorSpec("output", (4, 64), DTypeCode.BF16, 512),),
        data_deps=(reduce_node.op_id,), control_deps=(), quant_role="routing",
        ports=OpPortContract(payload_producer=Slot.of(NodeId(reduce_node.op_id))),
        stage=0, requests=("req",),
    )
    restored_nodes, last_n = moe_caller_plan.restore_expert_tp_output_logical(
        (down_node, reduce_node, unpack_node),
        unpack_node.op_id, prefix="s0.l1", tokens=4, top_k=2,
    )
    assert last_n == "s0.l1.expert_reduce"
    assert restored_nodes[-1].sharding.collective == Slot.of("allreduce")

    case = api.compose_case(
        "deepseek-v4.1-flash", _A3,
        options={"admission_mode": _PROBE, "layers": 4, "quant": "w8a8", "tp": 4, "ep": 4},
    )
    layer = next(plan for plan in case.model.layer_plans if plan.num_experts)
    pack_bytes = 8 * case.model.hidden_size * 2
    pack_node = LogicalOpNode(
        op_id="s0.l3.pack", semantic_kind="routing", layer_idx=layer.index, role="decode",
        logical_inputs=(),
        logical_outputs=(TensorSpec("output", (8, case.model.hidden_size), DTypeCode.BF16, pack_bytes),),
        data_deps=(), control_deps=(), quant_role="routing",
        stage=0, requests=("req",),
    )
    d_row_l, c_row_l, d_meta_l, c_meta_l, pq_node = moe_transport_config.default_exchange_contract_logical(
        case.model, case.runtime, layer, None, case.model.hidden_size,
        ep=4, prefix="s0.l3", stage=0, requests=("req",),
        pack=pack_node, tokens=4.0, partitions=1, mode="decode",
    )
    assert d_row_l > 0.0 and c_row_l > 0.0
    assert isinstance(d_meta_l, tuple) and isinstance(c_meta_l, tuple)
    assert pq_node is not None and isinstance(pq_node, LogicalOpNode)
    assert pq_node.op_id == "s0.l3.pack.quantize" and pq_node.semantic_kind == "quantize"


def test_moe_transport_builders_partition_and_overlap_logical_invariants() -> None:
    """moe_transport_builders *_logical cores emit native barrier/allgather and SSA overlap splits."""
    part = moe_transport_builders._MoeTokenPartition(
        full_rows=3, local_rows=2, tp=2, gather_output_materialization="per_rank_copy",
        padding="right_to_tp", padding_implementation="pad_v3",
    )
    prep_nodes = part.prepare_logical(
        prefix="s0.l0", input_id="s0.l0.norm", logits_id="s0.l0.router",
        width=16, experts=8, stage=0, layer=0, requests=("req",),
        phase="decode", dtype="bf16", logits_dtype="fp32",
    )
    assert prep_nodes and all(isinstance(n, LogicalOpNode) for n in prep_nodes)
    assert any("s0.l0.norm" in n.data_deps for n in prep_nodes)

    fin_nodes = part.finalize_logical(
        prefix="s0.l0", source="s0.l0.combine", width=16, stage=0, layer=0,
        requests=("req",), phase="decode", dtype="bf16",
    )
    assert fin_nodes and all(isinstance(n, LogicalOpNode) for n in fin_nodes)
    assert fin_nodes[0].sharding.collective == Slot.of("allgather")
    assert fin_nodes[0].logical_outputs[0].shape == (4, 16)
    barriers = [n for n in fin_nodes if n.semantic_kind == "barrier"]
    assert len(barriers) == 1 and barriers[0].logical_inputs == ()
    assert barriers[0].logical_outputs[0].shape == (4, 16)

    case = api.compose_case("glm-5.3-flash", _A5, options={"layers": 4, "tp": 2, "ep": 2, "admission_mode": _PROBE})
    quant = case.model.quant.value
    up_node = feedforward._gemm_node_logical(
        op_id="s0.l1.expert_up", deps=("s0.l1.dispatch",), stage=0, layer=1, requests=("req",),
        m=8, n=128, k=64, quant=quant, category="routed_expert", phase="decode",
    )
    up_nodes, last_up_l = moe_transport_builders.split_ep_alltoall_up_overlap_logical(
        up_node, {"ep_alltoall": True, "overlap": 0.25},
        dispatch_overlap_id="s0.l1.dispatch_overlap", row_cut=(6, 2),
    )
    assert last_up_l == "s0.l1.expert_up_overlap"
    assert [n.op_id for n in up_nodes] == [
        "s0.l1.expert_up.rows0_6", "s0.l1.expert_up",
        "s0.l1.expert_up.rows6_8", "s0.l1.expert_up_overlap",
    ]
    assert all(isinstance(n, LogicalOpNode) for n in up_nodes)

    down_node = feedforward._gemm_node_logical(
        op_id="s0.l1.expert_down", deps=("s0.l1.expert_act",), stage=0, layer=1, requests=("req",),
        m=8, n=64, k=128, quant=quant, category="routed_expert", phase="decode",
    )
    down_nodes, f_l, s_l = moe_transport_builders.split_ep_alltoall_down_overlap_logical(
        down_node, {"ep_alltoall": True, "overlap": 0.25, "ep": 4},
    )
    assert (f_l, s_l) == ("s0.l1.expert_down", "s0.l1.expert_down_overlap")
    assert [n.op_id for n in down_nodes] == ["s0.l1.expert_down", "s0.l1.expert_down_overlap"]
    assert [n.logical_outputs[0].shape for n in down_nodes] == [(8, 16), (8, 48)]


def test_mc2_fullmesh_v2_unfused_and_grouped_int32_logical_invariants() -> None:
    """mc2_fullmesh, mc2_v2, mc2_unfused, and grouped_int32 *_logical cores run purely in SSA."""
    case = api.compose_case(
        "glm-5.3-flash", _A5,
        options={"layers": 4, "tp": 4, "ep": 4, "quant": "bf16", "admission_mode": _PROBE},
    )
    layer = next(plan for plan in case.model.layer_plans if plan.num_experts)
    prefix = f"s0.l{layer.index}"
    dispatch_nodes, *_ = moe_payloads.plain_dispatch_logical(
        prefix=prefix, plan=layer, stage=0, requests=(), deps=(prefix + ".pack",),
        mode="decode", tokens=4, latent=64, ep=4,
        collective_meta=(), dispatch_row_bytes=128, dispatch_exchange_bytes=384,
        dispatch_quant_meta=(), mask_meta=(), source_traffic=None,
        exchange_options={"ep_alltoall": False, "overlap": 0.0, "eplb": 1.0, "ranks_per_node": 4},
        exchange_factor=1.0, receive_rows=6, gate_row_cut=None, received_dtype="bf16",
        received_row_bytes=128, needs_reorder=False, phys_local_experts=layer.num_experts // 4,
    )
    (dispatch,) = dispatch_nodes
    pack = LogicalOpNode(
        op_id=prefix + ".pack", semantic_kind="routing", layer_idx=layer.index, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("output", (8, 64), DTypeCode.BF16, 1024),),
        data_deps=(), control_deps=(), quant_role="routing", stage=0, requests=(),
    )
    combine = LogicalOpNode(
        op_id=prefix + ".combine", semantic_kind="alltoall", layer_idx=layer.index, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("output", (8, 64), DTypeCode.BF16, 1024),),
        data_deps=(prefix + ".expert_down",), control_deps=(), quant_role="collective", stage=0, requests=(),
    )
    unpack = LogicalOpNode(
        op_id=prefix + ".unpack", semantic_kind="routing", layer_idx=layer.index, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("output", (4, 64), DTypeCode.BF16, 512),),
        data_deps=(prefix + ".combine",), control_deps=(), quant_role="routing", stage=0, requests=(),
    )
    runtime = replace(case.runtime, moe_recipe="alltoall", kernels={})

    fm_nodes = mc2_fullmesh_calls.lower_fullmesh_logical(
        (pack, dispatch, combine, unpack),
        selected={"dispatch_quant": "none"}, runtime=runtime, prefix=prefix,
        tokens=4, top_k=layer.top_k, width=64, experts=layer.num_experts, ep=4,
        source_partitions=1, received_assignments=6.0, dtype="bf16", valid_tokens=2.0,
    )
    assert fm_nodes and all(isinstance(n, LogicalOpNode) for n in fm_nodes)
    assert [n.op_id for n in fm_nodes] == [prefix + ".dispatch", prefix + ".unpack"]

    # Regression lock: lower_fullmesh_logical preserves received_quantize capacity output_layout.storage_shape
    pack_quant = LogicalOpNode(
        op_id=prefix + ".pack.quantize", semantic_kind="quantize", layer_idx=layer.index, role="decode",
        logical_inputs=(TensorSpec("x", (8, 64), DTypeCode.BF16, 1024),),
        logical_outputs=(
            TensorSpec("output", (8, 64), DTypeCode.FP8_E4M3, 512),
            TensorSpec("activation_scales", (8, 1, 2), DTypeCode.FP8_E8M0, 16),
        ),
        data_deps=(pack.op_id,), control_deps=(), quant_role="quantize",
        quant=OpQuantContract(
            input_format=Slot.of(DTypeCode.BF16), output_format=Slot.of(DTypeCode.FP8_E4M3),
            activation_group_size=Slot.of(32), activation_scale_format=Slot.of(DTypeCode.FP8_E8M0),
            activation_scale_shape=Slot.of((8, 1, 2)), activation_scale_bytes=Slot.of(16.0),
            quantization_scope=Slot.of("moe_dispatch_expert_input"),
        ),
        execution=OpExecutionContract(token_work=OpTokenWorkContract(source_rows=Slot.of(8.0))),
        stage=0, requests=(),
    )
    q_gate = replace(
        feedforward._gemm_node_logical(
            op_id=prefix + ".expert_up", deps=(dispatch.op_id,), stage=0, layer=layer.index,
            requests=(), m=6, n=128, k=64, quant=case.model.quant.value,
            category="routed_expert", phase="decode",
        ),
        quant=OpQuantContract(activation_format=Slot.of(DTypeCode.FP8_E4M3)),
    )
    rq_disp = replace(dispatch, data_deps=(pack.op_id, pack_quant.op_id))
    rq_nodes = mc2_fullmesh_calls.lower_fullmesh_logical(
        (pack, pack_quant, rq_disp, q_gate, combine, unpack),
        selected={"dispatch_quant": "none"}, runtime=runtime, prefix=prefix,
        tokens=4, top_k=layer.top_k, width=64, experts=layer.num_experts, ep=4,
        source_partitions=1, received_assignments=6.0, dtype="bf16",
    )
    rq_node = next(n for n in rq_nodes if n.op_id == dispatch.op_id + ".received_quantize")
    assert rq_node.semantic_kind == "quantize"
    assert rq_node.ports.output_layout.present
    assert rq_node.ports.output_layout.value.storage_shape.value[0] > 6

    gate = feedforward._gemm_node_logical(
        op_id=prefix + ".expert_up", deps=(dispatch.op_id,), stage=0, layer=layer.index,
        requests=(), m=6, n=128, k=64, quant=case.model.quant.value,
        category="routed_expert", phase="decode",
    )
    down = feedforward._gemm_node_logical(
        op_id=prefix + ".expert_down", deps=(gate.op_id,), stage=0, layer=layer.index,
        requests=(), m=6, n=64, k=128, quant=case.model.quant.value,
        category="routed_expert", phase="decode",
    )
    v2_nodes = mc2_v2_calls.lower_v2_logical(
        (pack, dispatch, gate, down, combine, unpack),
        selected={"global_bs": 16}, runtime=runtime, prefix=prefix,
        tokens=4, top_k=layer.top_k, width=64, experts=layer.num_experts, ep=4,
        source_partitions=1, received_assignments=6.0, dtype="bf16",
    )
    assert v2_nodes and all(isinstance(n, LogicalOpNode) for n in v2_nodes)
    assert any(n.op_id == prefix + ".dispatch" for n in v2_nodes)
    assert any(n.op_id == prefix + ".expert_up" for n in v2_nodes)

    # Pure SSA grouped_int32_builders._lower_logical
    q_scale = LogicalOpNode(
        op_id="s0.l0.q0", semantic_kind="quantize", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", (4, 16), DTypeCode.BF16, 128),),
        logical_outputs=(
            TensorSpec("output", (4, 16), DTypeCode.INT8, 64),
            TensorSpec("activation_scales", (4,), DTypeCode.FP32, 16),
        ),
        data_deps=(), control_deps=(), quant_role="vector",
        quant=OpQuantContract(
            output_format=Slot.of(DTypeCode.INT8), activation_scale_format=Slot.of(DTypeCode.FP32),
            activation_scale_shape=Slot.of((4,)),
        ),
    )
    int8_quant = OpQuantContract(
        activation_format=Slot.of(DTypeCode.INT8), weight_format=Slot.of(DTypeCode.INT8),
        output_format=Slot.of(DTypeCode.BF16), activation_scale_format=Slot.of(DTypeCode.FP32),
        activation_scale_shape=Slot.of((4,)), activation_group_size=Slot.of(16),
        weight_scale_format=Slot.of(DTypeCode.FP32), weight_scale_bytes=Slot.of(4.0),
    )
    g_node = LogicalOpNode(
        op_id="s0.l0.gate", semantic_kind="grouped_gemm", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", (4, 16), DTypeCode.INT8, 64),),
        logical_outputs=(TensorSpec("output", (4, 16), DTypeCode.BF16, 128),),
        data_deps=("s0.l0.q0",), control_deps=(), quant_role="linear",
        logical_attrs=LogicalOpAttributes(matrix_geometry=Slot.of(LogicalMatrixGeometry(4, 16, 16))),
        quant=int8_quant,
        execution=OpExecutionContract(
            lowering=OpLoweringContract(matrix_group_rows=(2, 2)),
            matrix=Slot.of(MatrixExecutionDeclaration(expert_rows=Slot.of((2, 2)))),
        ),
    )
    a_node = LogicalOpNode(
        op_id="s0.l0.act", semantic_kind="swiglu", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", (4, 16), DTypeCode.BF16, 128),),
        logical_outputs=(TensorSpec("output", (4, 8), DTypeCode.BF16, 64),),
        data_deps=("s0.l0.gate",), control_deps=(), quant_role="vector",
        ports=OpPortContract(
            tensor_outputs=(TensorGeometry(PortName("output"), Slot.of(DTypeCode.BF16), Slot.of((4, 8))),),
        ),
        execution=OpExecutionContract(pointwise=OpPointwiseContract(activation=Slot.of("silu"))),
    )
    q_mid = LogicalOpNode(
        op_id="s0.l0.q1", semantic_kind="quantize", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", (4, 8), DTypeCode.BF16, 64),),
        logical_outputs=(TensorSpec("output", (4, 8), DTypeCode.INT8, 32),),
        data_deps=("s0.l0.act",), control_deps=(), quant_role="vector",
        quant=OpQuantContract(
            input_format=Slot.of(DTypeCode.BF16), output_format=Slot.of(DTypeCode.INT8),
            activation_scale_format=Slot.of(DTypeCode.FP32),
            activation_scale_shape=Slot.of((4,)), activation_group_size=Slot.of(8),
        ),
    )
    d_node = LogicalOpNode(
        op_id="s0.l0.down", semantic_kind="grouped_gemm", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", (4, 8), DTypeCode.INT8, 32),),
        logical_outputs=(TensorSpec("output", (4, 16), DTypeCode.BF16, 128),),
        data_deps=("s0.l0.q1",), control_deps=(), quant_role="linear",
        logical_attrs=LogicalOpAttributes(matrix_geometry=Slot.of(LogicalMatrixGeometry(4, 16, 8))),
        quant=replace(int8_quant, activation_group_size=Slot.of(8)),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(matrix_group_rows=(2, 2)),
            matrix=Slot.of(MatrixExecutionDeclaration(expert_rows=Slot.of((2, 2)))),
        ),
    )
    int32_nodes = grouped_int32_builders._lower_logical(
        (q_scale, g_node, a_node, q_mid, d_node),
        {"dequant_program": "arch35_full_load", "input_capacity_rows": "valid_rows"},
        set(),
    )
    assert len(int32_nodes) == 4
    int32_by_id = {n.op_id: n for n in int32_nodes}
    assert int32_by_id["s0.l0.gate"].quant.output_format == Slot.of(DTypeCode.INT32)
    assert int32_by_id["s0.l0.act"].semantic_kind == "dequant_swiglu_quant"

    # Pure SSA mc2_unfused_builders._lower_logical
    mc2_disp = LogicalOpNode(
        op_id="s0.l0.disp", semantic_kind="alltoall", layer_idx=0, role="decode",
        logical_inputs=(TensorSpec("x", (2, 16), DTypeCode.BF16, 64),),
        logical_outputs=(
            TensorSpec("output", (4, 16), DTypeCode.INT8, 64),
            TensorSpec("activation_scales", (4,), DTypeCode.FP32, 16),
        ),
        data_deps=(), control_deps=(), quant_role="collective",
        sharding=OpShardingContract(comm_group_size=Slot.of(4)),
        quant=OpQuantContract(activation_scale_shape=Slot.of((4,))),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(implementation=Slot.of("arch35_fullmesh_per_token_int8")),
            transport=Slot.of(TransportExecutionDeclaration(mc2_phase=Slot.of(Mc2RoutingDeclaration(
                kind=Slot.of("dispatch"), dispatch_quant=Slot.of("per_token_int8"),
                ep=Slot.of(4), top_k=Slot.of(2), experts=Slot.of(8),
                source_tokens=Slot.of(2.0), received_assignments=Slot.of(4.0),
            )))),
        ),
    )
    mc2_gate = replace(
        g_node, data_deps=("s0.l0.disp",),
        ports=OpPortContract(activation_producer=Slot.of(NodeId("s0.l0.disp"))),
        execution=replace(
            g_node.execution,
            operands=Slot.of(OperandExecutionDeclaration(activation_scale_producer=Slot.of(NodeId("s0.l0.disp")))),
        ),
    )
    unfused_nodes = mc2_unfused_builders._lower_logical(
        (mc2_disp, mc2_gate, a_node, q_mid, d_node), {"global_bs": 0}, set(),
    )
    unfused_ids = [n.op_id for n in unfused_nodes]
    assert "s0.l0.gate.weight_scale_cast" in unfused_ids
    assert "s0.l0.down.weight_scale_cast" in unfused_ids
    unfused_by_id = {n.op_id: n for n in unfused_nodes}
    assert unfused_by_id["s0.l0.gate"].execution.lowering.implementation == Slot.of(mc2_unfused_builders.IMPLEMENTATION)
    assert unfused_by_id["s0.l0.disp"].ports.output_layout.value.storage_shape == Slot.of((16, 16))
