# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify declaration carriers, replica rebinding, and native call projection."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.ir.total_values import JsonObject
from mindie_agent.sim.prediction.body_evaluation import body_forward, predict_body
from mindie_agent.sim.prediction.call_builders import build_native_call
from mindie_agent.sim.prediction.native_binding import (
    NATIVE_CALL_METADATA_KEY,
    NativeCallBinding,
    project_native_call,
)
from mindie_agent.sim.prediction.operator_analysis import (
    LogicalModelGraphSet,
    physical_id,
    target_graphs_logical,
)
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.prediction.structure_types import (
    LogicalTargetGraphSet,
    LogicalTargetOperators,
    consume_target_declaration,
)
from mindie_agent.sim.sweep.pd import _case_to_pd_dict
from tests.sim.hub._fixtures import compose_hub_case

pytestmark = pytest.mark.tier0


def test_rank_slice_carries_resolved_kernel_declaration() -> None:
    case = compose_hub_case("qwen3-8b", "Ascend910_9362", options={"layers": 1, "quant": "bf16"})
    assert "programs" not in case.runtime.kernels
    op, = build_native_call({"api": symbols.Matmul, "shape": (4, 8, 16)}).nodes
    kernels: JsonObject = {"lowerings": {"dense_matmul": {"implementation": "aclnnMatmul"}}}
    selection = {"gqa_tiles": None}
    graphs = LogicalTargetGraphSet({0: (op,), 1: (op,)}, kernels=kernels, selection=selection)
    rank_ops = graphs[1]
    assert isinstance(rank_ops, LogicalTargetOperators)
    assert rank_ops[0] is op
    sliced = rank_ops[:1]
    assert sliced is not rank_ops
    assert sliced.effective_kernels is graphs.effective_kernels
    assert sliced.default_selection is graphs.default_selection
    copied = deepcopy(sliced)
    assert copied == sliced
    assert copied.effective_kernels == sliced.effective_kernels
    consumed = consume_target_declaration(case, copied)
    lowerings = consumed.runtime.kernels["lowerings"]
    assert isinstance(lowerings, dict) and lowerings["dense_matmul"] == {"implementation": "aclnnMatmul"}
    assert consume_target_declaration(case, (op,)).runtime.kernels == case.runtime.kernels


def test_caller_gdn_policy_preserves_caller_declared_selector() -> None:
    case = compose_hub_case("qwen3-8b", "Ascend910_9362", options={"layers": 1, "quant": "bf16"})
    source = "ascend_gdn_decode"
    carried: JsonObject = {"otherwise": "analytical"}
    pinned: JsonObject = {"otherwise": {"implementation": source, "options": {"gating_beta_store": {}}}}
    graphs = LogicalTargetGraphSet(
        {0: ()}, kernels={"lowerings": {"gdn_decode": carried, "extra_sel": {"implementation": "aclnn"}}}, selection={},
    )
    case = replace(case, runtime=replace(case.runtime, kernels={"lowerings": {"gdn_decode": deepcopy(pinned)}}))
    resolved = consume_target_declaration(case, graphs)
    lowerings = resolved.runtime.kernels["lowerings"]
    original = graphs.effective_kernels["lowerings"]
    assert isinstance(lowerings, dict) and isinstance(original, dict)
    assert lowerings["gdn_decode"] == pinned
    assert lowerings["extra_sel"] == {"implementation": "aclnn"}
    assert original["gdn_decode"] == carried


def test_model_graph_programs_rebind_request_ownership_for_reused_replicas() -> None:
    case = parse_case(compose_hub_case("glm-5.3-flash", "Ascend910_9362", options={
        "quant": "w8a8", "layers": 4, "dp": 2, "tp": 1, "ep": 2, "pp": 1,
        "prompt_tokens": 4, "output_tokens": 2, "concurrency": 2,
    }))
    case = replace(case, runtime=replace(case.runtime, routing={}))
    graphs = target_graphs_logical(
        case, phase="decode", tokens=1, context=4,
        sequences=(1, 1), layer_limit=1, apply_body_defaults=False,
    )
    assert isinstance(graphs, LogicalModelGraphSet)
    assert tuple(graphs.programs) == (0, 1)
    assert graphs.programs._seeds[0] is graphs.programs._seeds[1]
    for replica, ops in graphs.items():
        attached = graphs.program(replica)
        assert attached is graphs.program(replica)
        assert attached.work.nodes == ops
        assert {request for op in ops for request in op.requests} == {f"analysis{replica}:0"}
    assert [physical_id(op) for op in graphs[0]] == [physical_id(op) for op in graphs[1]]


def test_native_call_metadata_round_trip_uses_the_final_binding() -> None:
    call = build_native_call({
        "api": symbols.MatmulV2,
        "tensors": {"x": {"shape": [4, 16]}, "weight": {"shape": [16, 8]}},
    })
    op, = call.nodes
    binding = project_native_call(op)
    assert binding is not None
    assert binding.symbol == symbols.MatmulV2
    geo = op.logical_attrs.matrix_geometry.value
    assert (geo.m, geo.n, geo.k) == (4, 8, 16)
    entries = binding.to_metadata()
    assert NativeCallBinding.from_metadata(dict(entries)) == binding
    assert NativeCallBinding.from_metadata(((NATIVE_CALL_METADATA_KEY, {}), *entries)) == binding


def test_body_forward_reports_integer_replica_rows() -> None:
    case = compose_hub_case("glm-5.3-flash", "Ascend910_9362", options={
        "quant": "w8a8", "layers": 1, "prompt_tokens": 4, "output_tokens": 2, "concurrency": 2,
    })
    report = body_forward(case, tokens=2, context=4, sequences=[2])
    geometry = report["geometry"]
    assert geometry["valid_query_tokens_by_replica"] == {0: 4}
    assert geometry["graph_query_tokens_by_replica"] == {0: 4}
    assert geometry["padded_query_tokens_by_replica"] == {0: 4}
    assert report["body_forward_ms"] == report["duration_ms"] > 0


def test_native_mixed_attention_layout_keeps_the_abi_spelling() -> None:
    op, = build_native_call({
        "api": symbols.FlashAttentionScore,
        "attrs": {"input_layout": "BNSD_NBSD"},
        "tensors": {
            "query": (2, 4, 3, 128),
            "key": (2, 4, 3, 128),
            "value": (2, 4, 3, 128),
        },
    }).nodes
    view = op.execution.attention.attention_tensor_view.value
    assert view.query_layout.value == "BNSD"
    assert view.output.value.shape.value == (4, 2, 3, 128)
    binding = project_native_call(op)
    assert binding is not None
    assert binding.typed["layout"] == "BNSD_NBSD"
    attrs = binding.typed["attrs"]
    assert isinstance(attrs, Mapping)
    assert attrs["query_layout"] == attrs["kv_layout"] == "BNSD_NBSD"


def test_disaggregated_body_keeps_each_pool_report() -> None:
    admission_mode = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
    case = compose_hub_case("qwen3-8b", "a5", options={
        "layers": 1, "prompt_tokens": 4, "output_tokens": 2, "admission_mode": admission_mode,
    })
    declaration = {
        **_case_to_pd_dict(case),
        "pools": {"prefill": {"slo": {"ttft_ms": 100}}, "decode": {"slo": {"tpot_ms": 100}}},
    }
    report = predict_body(
        declaration, scope="body", phase="decode", tokens=1, context=4, sequences=1,
        primitives=None, recipes=None, lower=None, event_limit=0,
        primitive_table=None, resource_fusion=False, admission_mode=admission_mode,
    )
    assert report.get("deployment") == "disaggregated"
    pools, durations = report.get("pools"), report["body_forward_ms"]
    assert isinstance(pools, Mapping) and set(pools) == {"prefill", "decode"}
    assert isinstance(durations, dict) and set(durations) == set(pools)
    for name, pool in pools.items():
        assert durations[name] == pool["duration_ms"] > 0


def test_b4_pred_struct_pure_ssa_physical_groups_and_work_items() -> None:
    import dataclasses

    from mindie_agent.sim.ir.bindings import DTypeCode, NodeId
    from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
    from mindie_agent.sim.ir.op_contracts import OpPortContract
    from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
    from mindie_agent.sim.ir.physical_plan import (
        MatrixKernelSpec,
        PhysicalKernelOp,
        PhysicalTensorLayout,
        ResolvedAbiCapability,
    )
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
    from mindie_agent.sim.prediction.spine import _work_items
    from mindie_agent.sim.prediction.structure_groups import declare_group, group_wire_fields
    from mindie_agent.sim.prediction.structure_physical import (
        _is_zero_kernel_view_logical,
        node_physical,
    )

    work = ResourceWorkTerms(
        aic_flops=(("fp8_e4m3", 2048.0),), hbm_read_bytes=512.0, mte2_aic_bytes=256.0,
        mte3_bytes=128.0, aiv_ops=64.0, hccl_bytes=32.0,
    )
    gemm = LogicalOpNode(
        op_id="s0.l0.qkv", semantic_kind="qkv_projection", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("out", (4, 16), DTypeCode("bf16"), 128),),
        data_deps=("input",), control_deps=(), quant_role="none", stage=0,
        execution=OpExecutionContract(lowering=OpLoweringContract(
            implementation=Slot.of("dense_matmul"), resource_work=Slot.of(work),
        )),
    )
    alias_view = LogicalOpNode(
        op_id="s0.l0.view", semantic_kind="tensor_view", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("out", (4, 16), DTypeCode("bf16"), 128),),
        data_deps=("s0.l0.qkv",), control_deps=(), quant_role="none", stage=0,
        ports=OpPortContract(alias_of=Slot.of(NodeId("s0.l0.qkv"))),
    )
    gemm_phys = node_physical(gemm)
    assert isinstance(gemm_phys["physical_signature"], str)
    assert gemm_phys["physical_signature"].startswith("sha256:")
    gemm_work = gemm_phys["physical_work"]
    assert isinstance(gemm_work, dict)
    assert gemm_work["launches"] == 1
    assert gemm_work["flops"] == 2048.0
    assert gemm_work["hbm_bytes"] == 512.0
    assert gemm_work["link_bytes"] == 32.0

    assert _is_zero_kernel_view_logical(alias_view) is True
    view_work = node_physical(alias_view)["physical_work"]
    assert isinstance(view_work, dict) and view_work["launches"] == 0

    abi = ResolvedAbiCapability("dense_gemm", "aclnnMatmul", True, EMPTY_SLOT, "aclnn", "caller", EMPTY_SLOT)
    x_lay = PhysicalTensorLayout("x", (4, 16), (4, 16), "ND", DTypeCode("bf16"), 128, 128)
    y_lay = PhysicalTensorLayout("y", (4, 16), (4, 16), "ND", DTypeCode("bf16"), 128, 128)
    kernel = PhysicalKernelOp(
        occurrence_key=(0, 0, 0, "s0.l0.qkv"), source_logical_ids=("s0.l0.qkv",),
        family="qkv_projection", abi_binding=abi, inputs=(x_lay,), outputs=(y_lay,),
        spec=MatrixKernelSpec(m=4, n=16, k=16), workspace_bytes=0, hccl_group=EMPTY_SLOT,
        stream_id=0, capture_mode="eager", data_deps=(), control_deps=(),
    )
    kernel_phys = node_physical(kernel)
    assert isinstance(kernel_phys["physical_signature"], str)
    assert kernel_phys["physical_signature"].startswith("sha256:")
    assert any(item.resource == "cube" and item.amount == 2048.0 for item in _work_items(gemm))
    assert any(item.resource == "cube" and item.amount > 0.0 for item in _work_items(kernel))

    nodes: list[LogicalOpNode] = [gemm, alias_view]
    declare_group(
        nodes, key="l0_attn", role="attention", family="dense_paged_latent",
        members=("s0.l0.qkv", "s0.l0.view"), entries=("s0.l0.qkv",), anchor="s0.l0.qkv",
        view={"output_shapes": {"out": [4, 16]}}, implementation={"native_kind": "dense_matmul"},
    )
    assert dataclasses.is_dataclass(nodes[0])
    assert len(nodes[0].execution.lowering.structure_subgraphs) == 1
    wire = group_wire_fields(nodes[0].execution.lowering.structure_subgraphs[0], nodes[0])
    assert wire["key"] == "l0_attn" and wire["anchor"] == "s0.l0.qkv"


def test_b4_pred_struct_pure_ssa_structure_graph_draft_and_scan() -> None:
    from mindie_agent.sim.ir.bindings import DTypeCode
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
    from mindie_agent.sim.ir.op_execution_contracts import (
        OpExecutionContract,
        OpLoweringContract,
        OpRuntimeContract,
    )
    from mindie_agent.sim.ir.op_extended_contracts import MatrixExecutionDeclaration
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.prediction.structure_graph import (
        build_structure_graph,
        structure_inputs_from_graphs,
    )
    from mindie_agent.sim.prediction.structure_scan import scan_structure

    case = parse_case(compose_hub_case("qwen3-8b", "Ascend910_9362", options={
        "layers": 1, "quant": "bf16", "prompt_tokens": 4, "output_tokens": 2, "concurrency": 1,
    }))
    decode_op = LogicalOpNode(
        op_id="s0.l0.qkv", semantic_kind="qkv_projection", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("out", (4, 16), DTypeCode("bf16"), 128),),
        data_deps=(), control_deps=(), quant_role="none", stage=0,
        execution=OpExecutionContract(lowering=OpLoweringContract(implementation=Slot.of("dense_matmul"))),
    )
    draft_op = LogicalOpNode(
        op_id="draft.s0.l0.qkv", semantic_kind="qkv_projection", layer_idx=0, role="draft",
        logical_inputs=(), logical_outputs=(TensorSpec("out", (2, 16), DTypeCode("bf16"), 64),),
        data_deps=(), control_deps=(), quant_role="none", stage=0,
        execution=OpExecutionContract(lowering=OpLoweringContract(implementation=Slot.of("dense_matmul"))),
    )
    dequant_op = LogicalOpNode(
        op_id="s0.l0.dequant", semantic_kind="dequant_swiglu_quant", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("out", (4, 8), DTypeCode("int8"), 32),),
        data_deps=("s0.l0.qkv",), control_deps=(), quant_role="none", stage=0,
        execution=OpExecutionContract(
            lowering=OpLoweringContract(implementation=Slot.of("grouped_int32_dequant_swiglu")),
            matrix=Slot.of(MatrixExecutionDeclaration(expert_rows=Slot.of((2, 2)))),
        ),
    )
    unmodeled_op = LogicalOpNode(
        op_id="s0.l0.custom", semantic_kind="attention", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("out", (4, 16), DTypeCode("bf16"), 128),),
        data_deps=(), control_deps=(), quant_role="none", stage=0,
        execution=OpExecutionContract(
            runtime=OpRuntimeContract(unmodeled_component=Slot.of("custom_unmodeled_attn")),
        ),
    )
    nodes = (decode_op, draft_op, dequant_op, unmodeled_op)
    graphs, opts = structure_inputs_from_graphs(
        case, {0: nodes}, physical_graphs={0: ()}, phase="decode", tokens=4, context=4, sequences=1, scope="model",
    )
    model_with_aux = dict(opts["model"])
    model_with_aux["auxiliary"] = {"mtp": {"layer_plans": opts["model"]["layer_plans"]}}
    report = build_structure_graph(
        graphs, model=model_with_aux, execution=opts["execution"], kernels=opts["kernels"],
        source=opts["source"], expand_calls=opts["expand_calls"],
        resource_graphs=opts["resource_graphs"], resource_geometries=opts["resource_geometries"],
    )
    rows = report["nodes"]
    assert isinstance(rows, list) and len(rows) == 4
    dequant_row = next(r for r in rows if isinstance(r, dict) and r["op_id"] == "s0.l0.dequant")
    assert isinstance(dequant_row["contract"], list) and dequant_row["contract"][1] == "DequantSwigluQuant"
    from mindie_agent.sim.prediction.network.unmodeled_gate import HINT_KEYS

    assert HINT_KEYS in report

    from collections.abc import Mapping

    from mindie_agent.sim.prediction.structure_inputs import StructureOptions

    seen: list[str] = []

    def _record_seen(kind: str, _row: Mapping[str, object]) -> None:
        seen.append(kind)

    scan_opts: StructureOptions = {
        "model": model_with_aux, "source": opts["source"], "kernels": opts["kernels"],
        "expand_calls": opts["expand_calls"], "resource_graphs": opts["resource_graphs"],
        "resource_geometries": opts["resource_geometries"], "execution": opts["execution"],
    }
    scanned = scan_structure(graphs, scan_opts, _record_seen)
    assert scanned["graph_id"] == report["graph_id"]
    assert seen.count("nodes") == 4


def test_b4_pred_struct_pure_ssa_operator_analysis_and_transport() -> None:
    from mindie_agent.sim.frontend import build_logical_graph
    from mindie_agent.sim.ir.bindings import DTypeCode
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
    from mindie_agent.sim.ir.op_contracts import OpShardingContract
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.prediction.operator_analysis import (
        _rebind_ep_owner_logical,
        _strip_service_tail_logical,
    )
    from mindie_agent.sim.prediction.spine import resolve_step_transport_obligations
    from mindie_agent.sim.resolve import resolve_scenario, resolve_step
    from mindie_agent.sim.spec import (
        DecodeRequest,
        ExpertOverrides,
        HardwareTarget,
        OptimizationSpec,
        SimulationSpec,
    )

    spec = SimulationSpec(
        model="qwen3-8b",
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=1),
        opt=OptimizationSpec(quant="bf16"),
        expert=ExpertOverrides(layers=1),
        admission_tier="structural_probe",
    )
    step = resolve_step(resolve_scenario(spec, enforce_production_admission=False), DecodeRequest(bs=1, ctx=4))
    build = build_logical_graph(step)
    case = build.deployment.as_case()
    model_nodes = build.nodes_by_rank[0][1]
    assert model_nodes and all(isinstance(n, LogicalOpNode) for n in model_nodes)

    base = LogicalOpNode(
        op_id="logits", semantic_kind="logits", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("out", (1, 16), DTypeCode("bf16"), 32),),
        data_deps=(), control_deps=(), quant_role="none", stage=0,
    )
    samp = LogicalOpNode(
        op_id="samp", semantic_kind="sampling", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(), data_deps=("logits",), control_deps=(), quant_role="none", stage=0,
    )
    after = LogicalOpNode(
        op_id="after", semantic_kind="elementwise", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(), data_deps=("samp",), control_deps=(), quant_role="none", stage=0,
    )
    stripped = _strip_service_tail_logical((base, samp, after), "none")
    assert [n.op_id for n in stripped] == ["logits", "after"]
    assert stripped[1].data_deps == ("logits",)

    ep_node = LogicalOpNode(
        op_id="s0.l0.moe", semantic_kind="grouped_gemm", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(), data_deps=(), control_deps=(), quant_role="none", stage=0,
        sharding=OpShardingContract(ep_rank=Slot.of(0)),
    )
    draft_ep = LogicalOpNode(
        op_id="draft.s0.l0.moe", semantic_kind="grouped_gemm", layer_idx=0, role="draft",
        logical_inputs=(), logical_outputs=(), data_deps=(), control_deps=(), quant_role="none", stage=0,
        sharding=OpShardingContract(ep_rank=Slot.of(0)),
    )
    rebound = _rebind_ep_owner_logical((ep_node, draft_ep), 1, model=True)
    assert rebound[0].sharding.ep_rank == Slot.of(1)
    assert rebound[1].sharding.ep_rank == Slot.of(0)

    obs, reshards = resolve_step_transport_obligations(case, {0: model_nodes}, {"execution": {}})
    assert isinstance(obs, dict) and isinstance(reshards, dict)


def test_b4_pred_struct_ast_pure_ssa_and_loc_guards() -> None:
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[3] / "mindie_agent" / "sim" / "prediction"
    targets = (
        "operator_analysis.py", "spine.py", "streams.py", "structure_graph.py",
        "structure_groups.py", "structure_inputs.py", "structure_physical.py", "structure_scan.py",
    )
    allowed_recipe_funcs = {
        "_node_physical_opspec_bridge", "_lift_structure_op_to_logical",
        "_lift_transport_graphs_to_logical", "_native_call_coverage", "_node",
    }
    for name in targets:
        src = (root / name).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "semantic_projection":
                raise AssertionError(f"forbidden semantic_projection in {name}:{node.lineno}")
        for fn in ast.walk(tree):
            if isinstance(fn, ast.FunctionDef) and fn.name not in allowed_recipe_funcs:
                for sub in ast.walk(fn):
                    if isinstance(sub, ast.Attribute) and sub.attr == "recipe":
                        raise AssertionError(f"forbidden .recipe in pure core {name}:{fn.name}:{sub.lineno}")
        if name in {"operator_analysis.py", "structure_graph.py"}:
            # Keep the implementation budget stable when typed imports wrap.
            imports = {
                line for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
                for line in range(node.lineno, (node.end_lineno or node.lineno) + 1)
            }
            code_loc = sum(
                1 for i, ln in enumerate(src.splitlines(), 1)
                if i not in imports and ln.strip() and not ln.lstrip().startswith("#")
            )
            assert code_loc < 900, f"{name} CodeLOC {code_loc} >= 900"
