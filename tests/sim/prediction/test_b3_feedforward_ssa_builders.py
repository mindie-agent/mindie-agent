# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock Wave II-B3 Step 3a-2 SSA tests for ``feedforward.py`` FFN/MoE builders."""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.catalog.quant import projection_quant
from mindie_agent.sim.ir.bindings import DTypeCode, NodeId, ResolvedAbiCapability, ResourceKey
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.op_contracts import OpQuantContract
from mindie_agent.sim.ir.op_semantics import LinearSemantics
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction import feedforward
from mindie_agent.sim.prediction.sharding.sequence_parallel import SequenceParallelPlan
from mindie_agent.sim.schema.case import RuntimeShardingOverrides, Software
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.parallel import ParallelSpec

pytestmark = pytest.mark.tier0

_REPO_ROOT = Path(__file__).resolve().parents[3]
_FEEDFORWARD_PATH = _REPO_ROOT / "mindie_agent" / "sim" / "prediction" / "feedforward.py"
_LOC_CEILING = 2820
_FORBIDDEN_FILE_CALLS = frozenset({
    "gemm_op",
    "_gemm_op",
    "vector_op",
    "comm_op",
    "barrier_op",
    "cache_store_op",
})
_FORBIDDEN_CORE_KWARGS = frozenset({
    "recipe",
    "semantic_shape",
    "local_shape",
    "padded_shape",
    "launch_shape",
    "shape_override",
    "flops",
    "matrix_flops",
    "vector_ops",
    "mte2_bytes",
    "mte3_bytes",
    "hbm_bytes",
    "link_bytes",
})


def test_b3_feedforward_ast_purity_and_loc_ceiling() -> None:
    """Lock 0 legacy op constructors, 0 .recipe accesses, pure *_logical cores, and LOC <= 2820."""
    source = _FEEDFORWARD_PATH.read_text(encoding="utf-8")
    lines = source.splitlines()
    assert len(lines) <= _LOC_CEILING, f"feedforward.py LOC={len(lines)} exceeds {_LOC_CEILING}"
    assert "additional_config" not in source
    assert "vllm_ascend" not in source

    tree = ast.parse(source, filename="feedforward.py")
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id.startswith("emit_") and node.id.endswith("_bridge"):
            violations.append(f"L{node.lineno}:name:{node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("emit_") and node.attr.endswith("_bridge"):
                violations.append(f"L{node.lineno}:attr:{node.attr}")
            elif node.attr == "recipe":
                violations.append(f"L{node.lineno}:attr:.recipe")
        elif isinstance(node, ast.Call):
            callee = node.func
            name = (
                callee.id if isinstance(callee, ast.Name)
                else (callee.attr if isinstance(callee, ast.Attribute) else "")
            )
            if name in _FORBIDDEN_FILE_CALLS:
                violations.append(f"L{node.lineno}:call:{name}")

    logical_fn_count = 0
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or not fn.name.endswith("_logical"):
            continue
        logical_fn_count += 1
        for sub in ast.walk(fn):
            if isinstance(sub, ast.keyword) and sub.arg in _FORBIDDEN_CORE_KWARGS:
                violations.append(f"{fn.name}:L{sub.lineno}:kw:{sub.arg}")
            elif isinstance(sub, ast.Attribute) and sub.attr == "recipe":
                violations.append(f"{fn.name}:L{sub.lineno}:attr:.recipe")

    assert logical_fn_count >= 25
    assert violations == []


def test_b3_feedforward_public_ssa_exports_preserved() -> None:
    """Keep all downstream public pure-SSA exports and registries intact."""
    exported = vars(feedforward)
    for symbol in (
        "select_moe_comm",
        "RoutingPolicy",
        "MOE_RECIPES",
        "FFN_BUILDERS",
        "source_issuance",
        "validate_m10_moe_activation_legality",
        "_verify_dequant_situ_quant_abi",
        "dense_logical",
        "alltoall_logical",
        "chunked_mc2_logical",
        "tp_join_reduce_logical",
        "local_expert_reduce_recipe_logical",
        "moe_logical",
        "reorder_overlapped_shared_logical",
        "bind_moe_transport_logical",
        "_gemm_node_logical",
    ):
        assert symbol in exported, f"missing export: {symbol}"
    assert set(feedforward.MOE_RECIPES) == {"alltoall", "mc2", "tp_join_reduce", "local_expert_reduce"}
    assert set(feedforward.FFN_BUILDERS) == {"dense", "moe"}


@pytest.mark.parametrize("mode", ("prefill", "decode"))
def test_dense_logical_emits_pure_ssa_contracts(mode: str) -> None:
    """Verify dense_logical emits typed SSA LinearSemantics + SwiGLU + TP collective."""
    model = load_model("qwen3-32b")
    plan = next(layer for layer in model.layer_plans if layer.ffn == "dense")
    parallel = ParallelSpec(tp=4, dp=1, pp=1, ep=1)
    nodes, tail = feedforward.dense_logical(
        prefix="l0.ffn", plan=plan, deps="l0.norm", stage=0, requests=("r0",),
        tokens=16, model=model, parallel=parallel, mode=mode,
    )

    assert tail == "l0.ffn.tp"
    assert [n.op_id for n in nodes] == ["l0.ffn.gate_up", "l0.ffn.swiglu", "l0.ffn.down", "l0.ffn.tp"]
    assert all(isinstance(n, LogicalOpNode) for n in nodes)
    assert all(not n.ports.input_shape.present and not n.ports.output_shape.present for n in nodes)

    by_id = {n.op_id: n for n in nodes}
    gate = by_id["l0.ffn.gate_up"]
    down = by_id["l0.ffn.down"]
    tp = by_id["l0.ffn.tp"]
    assert gate.data_deps == ("l0.norm",)
    assert gate.execution.moe.ffn_role == Slot.of("gate_up")
    assert down.execution.moe.ffn_role == Slot.of("down")
    assert isinstance(gate.semantics.value, LinearSemantics)
    assert isinstance(down.semantics.value, LinearSemantics)
    assert tp.semantic_kind == "allreduce"
    assert tp.data_deps == ("l0.ffn.down",)
    assert tp.sharding.comm_group_size == Slot.of(4)


def test_alltoall_logical_preserves_latent_moe_and_expert_slot_annotations() -> None:
    """Verify kimi-k3.1 latent_moe projections, latent_norm, route_pack/unpack, and expert roles."""
    model = load_model("kimi-k3.1")
    plan = next(layer for layer in model.layer_plans if layer.ffn == "moe")
    parallel = ParallelSpec(tp=2, dp=4, pp=1, ep=8)
    nodes, tail = feedforward.alltoall_logical(
        prefix="l3.ffn", plan=plan, deps="l3.norm", stage=0, requests=("r0",),
        tokens=16, model=model, parallel=parallel, mode="prefill",
    )

    assert tail == nodes[-1].op_id
    assert all(isinstance(n, LogicalOpNode) for n in nodes)
    by_id = {n.op_id: n for n in nodes}

    for latent_id in ("l3.ffn.latent_down", "l3.ffn.latent_up"):
        latent_node = by_id[latent_id]
        assert latent_node.execution.matrix.present
        assert latent_node.execution.matrix.value.quant_category == Slot.of(ResourceKey("latent_moe"))
    assert by_id["l3.ffn.latent_norm"].semantic_kind == "rmsnorm"
    assert by_id["l3.ffn.pack"].execution.moe.ffn_role == Slot.of("route_pack")
    assert by_id["l3.ffn.unpack"].execution.moe.ffn_role == Slot.of("route_unpack")
    assert by_id["l3.ffn.expert_up"].execution.moe.expert_slot_weight_kind == Slot.of("gate_up")
    assert by_id["l3.ffn.expert_down"].execution.moe.expert_slot_weight_kind == Slot.of("down")


def test_chunked_mc2_logical_native_barrier_and_shared_overlap_reorder() -> None:
    """Verify chunked_mc2_logical emits a native barrier LogicalOpNode and staged MC2 control edges."""
    model = load_model("deepseek-v3.2")
    plan = next(layer for layer in model.layer_plans if layer.ffn == "moe")
    parallel = ParallelSpec(tp=1, dp=16, pp=1, ep=16)
    nodes, tail = feedforward.chunked_mc2_logical(
        prefix="l3.ffn", plan=plan, deps="l3.norm", stage=0, requests=("r0",),
        tokens=16, model=model, parallel=parallel, mode="decode", overlap_shared=True,
    )

    assert tail == "l3.ffn.chunks_complete"
    assert all(isinstance(n, LogicalOpNode) for n in nodes)

    barrier = nodes[-1]
    assert barrier.op_id == "l3.ffn.chunks_complete"
    assert barrier.semantic_kind == "barrier"
    assert barrier.quant_role == "barrier"
    assert len(barrier.data_deps) == feedforward.DEFAULT_MC2_CHUNKS
    assert barrier.logical_outputs[0].shape == (16, model.hidden_size)
    assert barrier.logical_outputs[0].dtype == DTypeCode.BF16
    assert barrier.role == "decode"
    assert barrier.stage == 0

    # Exercise staged reorder_overlapped_shared_logical directly on one chunk
    chunk_nodes, _ = feedforward.alltoall_logical(
        prefix="l3.ffn", plan=plan, deps="l3.norm", stage=0, requests=("r0",),
        tokens=16, model=model, parallel=parallel, mode="decode", overlap_shared=True,
    )
    staged = feedforward.reorder_overlapped_shared_logical(chunk_nodes, staged_prefix="l3.ffn")
    staged_by_id = {n.op_id: n for n in staged}
    gate = staged_by_id["l3.ffn.shared.gate_up"]
    assert "l3.ffn.router" in gate.control_deps
    assert any(edge.predecessor == NodeId("l3.ffn.router") for edge in gate.ports.control_edges.value_or(()))


def test_alltoall_logical_sequence_parallel_and_moe_dispatch() -> None:
    """Verify SP allgather/reduce_scatter SSA nodes and moe_logical static recipe dispatch."""
    model = load_model("deepseek-v3.2")
    plan = next(layer for layer in model.layer_plans if layer.ffn == "moe")
    sp_plan = SequenceParallelPlan(
        implementation="vllm_ascend_tp_sp", tokens_global=16, tokens_local=4, cohort_tokens=16,
        source_partitions=1, tp=4, ep=16, dp=4, phases=("prefill",), source="test", assumptions=(),
    )
    nodes, tail = feedforward.moe_logical(
        moe_recipe="alltoall", prefix="l3.ffn", plan=plan, deps="l3.norm", stage=0, requests=("r0",),
        tokens=16, model=model, parallel=ParallelSpec(tp=4, dp=4, pp=1, ep=16),
        mode="prefill", overlap_shared=True, runtime=Software(graph_mode="aclgraph"), sequence_plan=sp_plan,
    )
    assert tail == nodes[-1].op_id
    by_id = {n.op_id: n for n in nodes}
    assert by_id["l3.ffn.shared.sp_gather"].semantic_kind == "allgather"
    assert by_id["l3.ffn.shared.sp_scatter"].semantic_kind == "reduce_scatter"

    tp_nodes, tp_tail = feedforward.moe_logical(
        moe_recipe="tp_join_reduce", prefix="l3.ffn", plan=plan, deps="l3.norm", stage=0, requests=("r0",),
        tokens=16, model=model, parallel=ParallelSpec(tp=8, dp=1, pp=1, ep=1), mode="decode",
    )
    assert tp_tail == "l3.ffn.moe_output_reduce"
    assert tp_nodes[-1].semantic_kind == "allreduce"

    with pytest.raises(KeyError):
        feedforward.moe_logical(
            moe_recipe="unknown_recipe", prefix="l3.ffn", plan=plan, deps="l3.norm", stage=0,
            requests=("r0",), tokens=16, model=model, parallel=ParallelSpec(tp=1, dp=1, pp=1, ep=1), mode="decode",
        )


def test_bind_moe_transport_logical_and_gemm_node_logical() -> None:
    """Verify bind_moe_transport_logical ABI policy checks and _gemm_node_logical pure-SSA contract."""
    abi = ResolvedAbiCapability(
        implementation_id="mc2_dispatch_v3",
        aclnn_symbol="aclnnMoeDistributeDispatchV3",
        abi_available=True,
        fallback_reason=EMPTY_SLOT,
        launch_path="aclnn",
        binding_origin="stack_policy",
        comm_quant_mode=Slot.of(1),
    )
    node = LogicalOpNode(
        op_id="l3.ffn.dispatch", semantic_kind="alltoall", layer_idx=3, role="decode",
        logical_inputs=(), logical_outputs=(), data_deps=(), control_deps=(),
        quant_role="collective",
        quant=OpQuantContract(comm_quant_mode=Slot.of("1")),
    )
    sw_routed = Software(sharding_overrides=RuntimeShardingOverrides(moe_dispatch_quantization="routed_expert"))
    binding = feedforward.bind_moe_transport_logical(node, sw_routed, abi)
    assert binding.comm_quant_mode == 1

    abi_mismatch = replace(abi, comm_quant_mode=Slot.of(0))
    with pytest.raises(ModelingError, match="moe_transport_quant_mode_mismatch"):
        feedforward.bind_moe_transport_logical(node, sw_routed, abi_mismatch)

    model = load_model("qwen3-32b")
    plan = next(layer for layer in model.layer_plans if layer.ffn == "dense")
    layer_quant = projection_quant(model.quant.value, plan)
    gemm_node = feedforward._gemm_node_logical(
        op_id="l0.ffn.gate_up", deps=("l0.norm",), stage=0, layer=0, requests=("r0",),
        m=16, n=1024, k=512, quant=layer_quant, category="dense_mlp", phase="prefill",
        family="gate_up_projection",
    )
    assert isinstance(gemm_node, LogicalOpNode)
    assert gemm_node.op_id == "l0.ffn.gate_up"
    assert gemm_node.semantic_kind == "gate_up_projection"
    assert gemm_node.data_deps == ("l0.norm",)
    assert gemm_node.logical_outputs[0].shape == (16, 1024)
    assert gemm_node.logical_outputs[0].dtype == DTypeCode.BF16
    assert gemm_node.quant.weight_dtype == Slot.of(DTypeCode.BF16)
    assert gemm_node.execution.matrix.value.matrix_shape == Slot.of((16, 1024, 512))
    assert isinstance(gemm_node.semantics.value, LinearSemantics)

    with pytest.raises(ModelingError, match="matrix_geometry_invalid"):
        feedforward._gemm_node_logical(
            op_id="bad", deps=(), stage=0, layer=0, requests=("r0",),
            m=16, n=0, k=512, quant=layer_quant, category="dense_mlp", phase="prefill",
        )


def test_validate_m10_moe_activation_legality_guard() -> None:
    """Keep M10 relu2 / is_act_and_mul=False guard enforced."""
    model = load_model("qwen3-30b-a3b")
    plan = next(layer for layer in model.layer_plans if layer.ffn == "moe")
    bad_plan = replace(plan, ffn_activation="relu2")
    with pytest.raises(ModelingError, match="m10_moe_requires_is_act_and_mul"):
        feedforward.validate_m10_moe_activation_legality(bad_plan)
