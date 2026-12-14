# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock Wave II-B3 Step 3b unit tests for pure SSA ``frontend/ports.py`` cores."""
from __future__ import annotations

import ast
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode, OpFamilyId, PortName, SymbolName
from mindie_agent.sim.ir.domain_types import AxisName, ResourceKey
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_contracts import (
    OpPortContract,
    OpQuantContract,
    OpShardingContract,
)
from mindie_agent.sim.ir.op_domain_contracts import (
    LogicalMatrixGeometry,
    LogicalOpAttributes,
    MoeTransportGeometry,
    TensorGeometry,
    TensorLayoutDeclaration,
)
from mindie_agent.sim.ir.op_execution_contracts import (
    OpExecutionContract,
    OpLoweringContract,
    OpMemoryContract,
    OpMoeContract,
)
from mindie_agent.sim.ir.op_extended_contracts import (
    MatrixBackingDeclaration,
    MatrixExecutionDeclaration,
    OperandExecutionDeclaration,
)
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.collectives.topology import Topology
from mindie_agent.sim.prediction.frontend import ports as fe_ports
from mindie_agent.sim.prediction.sharding.local_tp import publish_logits_logical
from mindie_agent.sim.prediction.ssa_builder import LogicalGraphBuilder
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.step import StepRequest
from scripts.ci.sim._arch_governance_ratchet import _scan_ag023, _scan_ag025

pytestmark = pytest.mark.tier0

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9382"
_A5 = "Ascend950DT_9582"
_BASELINE_LOC = 2791
_PUBLIC_LOGICAL_CORES = frozenset({
    "resolve_op_comm_group_spec_logical",
    "resolve_transport_rank_groups_logical",
    "project_ep_exchange_action_logical",
    "project_rank_reshard_actions_logical",
    "project_directed_transport_obligations_logical",
    "resolve_directed_transport_obligation_logical",
    "build_semantic_regions_logical",
    "reattach_semantic_regions_logical",
    "ports_for_nodes_logical",
    "bind_contraction_operands_logical",
})
_FORBIDDEN_OP_BUILDERS = frozenset({
    "barrier_op", "comm_op", "gemm_op", "vector_op", "cache_store_op",
})
_FORBIDDEN_CORE_ATTRS = frozenset({
    "semantic_shape", "local_shape", "padded_shape", "launch_shape",
    "flops", "vector_ops", "hbm_bytes", "mte2_bytes", "mte3_bytes",
    "link_bytes", "matrix_flops", "recipe", "precision_abi",
})


def _tensor_spec(name: str, shape: tuple[int, ...], dtype: DTypeCode, elem_bytes: int = 2) -> TensorSpec:
    elems = 1
    for dim in shape:
        elems *= dim
    return TensorSpec(name, shape, dtype, elems * elem_bytes)


def test_b3_fe_ports_ast_purity_zero_recipe_and_net_loc_reduction() -> None:
    """ports.py stays strictly below 2,791 LOC, has 0 .recipe / op_id.endswith hacks, and pure SSA cores."""
    repo_root = Path(__file__).resolve().parents[3]
    ports_path = repo_root / "mindie_agent/sim/prediction/frontend/ports.py"
    source = ports_path.read_text(encoding="utf-8")
    lines = source.splitlines()
    assert len(lines) < _BASELINE_LOC, f"ports.py must reduce LOC below {_BASELINE_LOC}, got {len(lines)}"
    tree = ast.parse(source, filename="ports.py")

    bridge_section_line = next(
        (idx for idx, line in enumerate(lines, start=1) if line.startswith("# TEMP_B3_TO_B3B_BRIDGE:")),
        len(lines) + 1,
    )

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id.startswith("emit_") and node.id.endswith("_bridge"):
            raise AssertionError(f"ports.py:{node.lineno} references legacy bridge {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("emit_") and node.attr.endswith("_bridge"):
            raise AssertionError(f"ports.py:{node.lineno} accesses legacy bridge .{node.attr}")
        if isinstance(node, ast.Attribute) and node.attr == "recipe":
            raise AssertionError(f"ports.py:{node.lineno} still accesses .recipe")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "endswith"
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "op_id"
        ):
            raise AssertionError(f"ports.py:{node.lineno} uses forbidden op_id.endswith() suffix dispatch")
        if isinstance(node, ast.Call):
            callee = (
                node.func.id if isinstance(node.func, ast.Name)
                else node.func.attr if isinstance(node.func, ast.Attribute) else ""
            )
            assert callee not in _FORBIDDEN_OP_BUILDERS, f"ports.py:{node.lineno} calls forbidden builder {callee}"

    defined_fns = {
        fn.name: fn for fn in tree.body if isinstance(fn, ast.FunctionDef)
    }
    missing = _PUBLIC_LOGICAL_CORES - defined_fns.keys()
    assert not missing, f"missing required public *_logical cores: {sorted(missing)}"

    core_fns = [
        fn for fn in tree.body
        if isinstance(fn, ast.FunctionDef) and fn.lineno < bridge_section_line
    ]
    assert core_fns
    for fn in core_fns:
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Attribute) and sub.attr in _FORBIDDEN_CORE_ATTRS:
                # Allow FusionPhaseDeclaration.link_bytes on typed IR phase records in _megamoe_phase_plans_logical.
                is_ir_phase_bytes = (
                    fn.name == "_megamoe_phase_plans_logical"
                    and sub.attr == "link_bytes"
                    and isinstance(sub.value, ast.Name)
                    and sub.value.id == "p"
                )
                if not is_ir_phase_bytes:
                    raise AssertionError(f"ports.py:{sub.lineno} ({fn.name}) accesses legacy attr .{sub.attr}")

    assert _scan_ag023(repo_root) == []
    shapes, opspecs = _scan_ag025(repo_root)
    rel = "mindie_agent/sim/prediction/frontend/ports.py"
    assert (
        Counter(item.path.as_posix() for item in shapes)[rel],
        Counter(item.path.as_posix() for item in opspecs)[rel],
    ) == (0, 0)


def test_comm_group_and_transport_rank_groups_logical() -> None:
    """resolve_op_comm_group_spec_logical and resolve_transport_rank_groups_logical operate natively on SSA nodes."""
    builder = LogicalGraphBuilder(layer_idx=0, role="decode", stage=0, requests=("r0",))
    x = builder.input("x", (8, 256), DTypeCode.BF16)
    builder.collective(x, kind="allreduce", axis="tp", group_size=4, name="s0.l0.tp_ar")
    (ar_node,) = builder.emit_logical_nodes()
    ar_node = replace(
        ar_node,
        sharding=replace(ar_node.sharding, group_axis=Slot.of(AxisName("tp")), comm_group_size=Slot.of(4)),
    )

    p2p_node = LogicalOpNode(
        op_id="s0.pp_send", semantic_kind="pp_p2p", layer_idx=-1, role="decode",
        logical_inputs=(_tensor_spec("x", (4, 256), DTypeCode.BF16),),
        logical_outputs=(_tensor_spec("output", (4, 256), DTypeCode.BF16),),
        data_deps=("s0.l0.tp_ar",), control_deps=(), quant_role="collective",
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("pp")), source_stage=Slot.of(0), destination_stage=Slot.of(1),
        ),
        stage=0, requests=("r0",),
    )

    parallel = ParallelSpec(tp=4, pp=2)
    assert fe_ports.resolve_op_comm_group_spec_logical(ar_node, parallel) == ("tp", 4)
    assert fe_ports.resolve_op_comm_group_spec_logical(p2p_node, parallel) == ("pp", 2)
    assert ar_node.sharding.group_axis == Slot.of(AxisName("tp"))

    case = compose_case("qwen3-32b", _A3, options={
        "admission_mode": _PROBE, "layers": 2, "tp": 4, "pp": 2, "quant": "bf16", "graph_capture_mode": "none",
    })
    topo = Topology(case.machine, case.runtime.parallel)
    ar_groups = fe_ports.resolve_transport_rank_groups_logical(topo, ar_node, replica=0)
    p2p_groups = fe_ports.resolve_transport_rank_groups_logical(topo, p2p_node, replica=0)
    assert ar_groups == ((0, 1, 2, 3),)
    assert len(p2p_groups) == 4
    assert all(len(grp) == 2 for grp in p2p_groups)


def test_collective_reshard_dcp_logits_draft_localtp_and_zero_wire_logical() -> None:
    """Typed SSA fields resolve DCP, logits, draft, local_tp, and explicit zero-wire reshards without .recipe."""
    dcp_a2a = LogicalOpNode(
        op_id="s0.l0.dcp_exchange", semantic_kind="alltoall", layer_idx=0, role="decode",
        logical_inputs=(_tensor_spec("x", (4, 32, 512), DTypeCode.BF16),),
        logical_outputs=(_tensor_spec("output", (4, 32, 512), DTypeCode.BF16),),
        data_deps=("s0.l0.pack",), control_deps=(), quant_role="collective",
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("dcp_a2a")), comm_axis=Slot.of(AxisName("dcp")),
            comm_group_size=Slot.of(2), collective=Slot.of("alltoall"), tp=Slot.of(2), dp=Slot.of(1),
        ),
        execution=OpExecutionContract(memory=OpMemoryContract(row_bytes=Slot.of(1028.0))),
        stage=0, requests=("r0",),
    )
    assert fe_ports._resolve_collective_shape_logical(dcp_a2a, 2) == (2, 2, 4, 32, 514)

    dcp_q_ag = LogicalOpNode(
        op_id="s0.l0.dcp_q_ag", semantic_kind="allgather", layer_idx=0, role="decode",
        logical_inputs=(),
        logical_outputs=(_tensor_spec("output", (2, 32, 576), DTypeCode.BF16),),
        data_deps=("s0.l0.q_pack",), control_deps=(), quant_role="collective",
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("dcp_tp")), comm_axis=Slot.of(AxisName("dcp")),
            comm_group_size=Slot.of(2), collective=Slot.of("allgather"), tp=Slot.of(2),
        ),
        stage=0, requests=("r0",),
    )
    assert fe_ports._resolve_allgather_shard_dim_logical(dcp_q_ag, (2, 32, 576)) == 1

    raw_logits_ag = LogicalOpNode(
        op_id="head_ag_no_suffix", semantic_kind="allgather", layer_idx=-1, role="decode",
        logical_inputs=(),
        logical_outputs=(_tensor_spec("output", (4, 256), DTypeCode.BF16),),
        data_deps=("logits",), control_deps=(), quant_role="collective",
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp")), comm_group_size=Slot.of(4)),
        stage=0, requests=("r0",),
    )
    published_logits_ag = publish_logits_logical(raw_logits_ag, rows=4, vocab=256, storage_rows=4, storage_vocab=256)
    assert fe_ports._resolve_allgather_shard_dim_logical(published_logits_ag, (4, 256)) == 1

    draft_ag = LogicalOpNode(
        op_id="draft_boundary_ag", semantic_kind="allgather", layer_idx=-1, role="draft",
        logical_inputs=(),
        logical_outputs=(_tensor_spec("output", (4, 512), DTypeCode.BF16),),
        data_deps=("draft_proj",), control_deps=(), quant_role="collective",
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("tp")), comm_axis=Slot.of(AxisName("tp")),
            comm_group_size=Slot.of(4), steps=Slot.of(3),
        ),
        stage=0, requests=("r0",),
    )
    assert fe_ports._resolve_allgather_shard_dim_logical(draft_ag, (4, 512)) == 1

    local_tp_row_a2a = LogicalOpNode(
        op_id="s0.l0.o_proj_row_a2a", semantic_kind="alltoall", layer_idx=0, role="decode",
        logical_inputs=(),
        logical_outputs=(_tensor_spec("output", (16, 128), DTypeCode.BF16),),
        data_deps=("s0.l0.o_in",), control_deps=(), quant_role="collective",
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("local_tp")), comm_group_size=Slot.of(4), local_tp_applied=Slot.of(True),
        ),
        execution=OpExecutionContract(lowering=OpLoweringContract(linear_role=Slot.of(OpFamilyId("attention_output")))),
        stage=0, requests=("r0",),
    )
    assert fe_ports._resolve_collective_shape_logical(local_tp_row_a2a, 4) == (16, 512)

    zero_wire_ag = replace(
        draft_ag,
        op_id="s0.l0.zero_ag",
        sharding=replace(draft_ag.sharding, wire_bytes=Slot.of(0.0)),
    )
    actions = fe_ports.project_rank_reshard_actions_logical(
        (dcp_a2a, dcp_q_ag, published_logits_ag, draft_ag, zero_wire_ag),
        parallel=ParallelSpec(tp=4, dcp=2),
    )
    assert actions["s0.l0.dcp_exchange"].directional_bytes_per_rank == 4 * 32 * 1028
    assert actions["s0.l0.dcp_q_ag"].directional_bytes_per_rank == 2 * 16 * 576 * 2
    assert actions["head_ag_no_suffix"].directional_bytes_per_rank == 3 * 4 * 64 * 2
    assert actions["draft_boundary_ag"].directional_bytes_per_rank == 3 * 4 * 128 * 2
    assert actions["s0.l0.zero_ag"].directional_bytes_per_rank == 0


def test_ep_exchange_scale_and_combine_typed_logical() -> None:
    """project_ep_exchange_action_logical resolves scale dispatch and combine strictly from typed IR fields."""
    ep_parallel = ParallelSpec(ep=4)
    peer_counts = ((0, 2, 1, 0), (1, 0, 1, 1), (0, 1, 0, 2), (2, 0, 1, 0))
    scale_dispatch = LogicalOpNode(
        op_id="s0.l0.scale_ep", semantic_kind="alltoall", layer_idx=0, role="decode",
        logical_inputs=(_tensor_spec("x", (8, 64), DTypeCode.FP8_E8M0, elem_bytes=1),),
        logical_outputs=(_tensor_spec("output", (8, 64), DTypeCode.FP8_E8M0, elem_bytes=1),),
        data_deps=("s0.l0.quant",), control_deps=(), quant_role="collective",
        quant=OpQuantContract(scale_dtype=Slot.of(DTypeCode.FP8_E8M0)),
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("ep")), comm_group_size=Slot.of(4)),
        execution=OpExecutionContract(
            moe=OpMoeContract(
                ffn_role=Slot.of("expert_scale_dispatch"),
                peer_counts=Slot.of(peer_counts),
                peer_rank=Slot.of(0),
            ),
        ),
        stage=0, requests=("r0",),
    )
    scale_action = fe_ports.project_ep_exchange_action_logical(scale_dispatch, ep_parallel, source_rank=0)
    assert scale_action.directional_bytes_per_rank == 3 * 64

    combine_node = LogicalOpNode(
        op_id="s0.l0.typed_combine", semantic_kind="alltoall", layer_idx=0, role="decode",
        logical_inputs=(_tensor_spec("x", (8, 128), DTypeCode.BF16),),
        logical_outputs=(_tensor_spec("output", (8, 128), DTypeCode.BF16),),
        data_deps=("s0.l0.expert_down",), control_deps=(), quant_role="collective",
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("ep")), comm_group_size=Slot.of(4),
            transpose_of_source_assignments=Slot.of(True),
        ),
        execution=OpExecutionContract(
            moe=OpMoeContract(
                ffn_role=Slot.of("expert_combine"),
                moe_route=Slot.of(MoeTransportGeometry(route_reverse=Slot.of(True))),
                peer_counts=Slot.of(peer_counts),
                peer_rank=Slot.of(0),
            ),
        ),
        stage=0, requests=("r0",),
    )
    combine_action = fe_ports.project_ep_exchange_action_logical(combine_node, ep_parallel, source_rank=0)
    # Column 0 of peer_counts off-diagonal: (1, 0, 2) -> 3 rows * 128 elems * 2 bytes.
    assert combine_action.directional_bytes_per_rank == 3 * 128 * 2

    zero_ep = replace(
        combine_node,
        op_id="s0.l0.zero_ep",
        execution=OpExecutionContract(moe=OpMoeContract()),
        sharding=replace(combine_node.sharding, wire_bytes=Slot.of(0.0)),
    )
    zero_action = fe_ports.project_ep_exchange_action_logical(zero_ep, ep_parallel, source_rank=0)
    assert zero_action.directional_bytes_per_rank == 0


def test_directed_transport_obligations_logical_invariants() -> None:
    """project/resolve_directed_transport_obligations_logical run natively on compiled LogicalModelGraph."""
    case = compose_case("qwen3-30b-a3b", _A3, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 2, "dp": 2, "ep": 4,
        "quant": "bf16", "graph_capture_mode": "none",
    })
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(StepRequest("decode", 1, 256, 2, scope="model", admission_mode=_PROBE))
    nodes = dict(inv.logical_graph.nodes_by_rank)[0]
    node_ids = {n.op_id for n in nodes}
    topo = Topology(case.machine, case.runtime.parallel)

    by_logical = fe_ports.project_directed_transport_obligations_logical(nodes, topology=topo, replica=0)
    assert by_logical
    assert set(by_logical.keys()).issubset(node_ids)
    for entry in by_logical.values():
        assert isinstance(entry["group_axis"], str) and entry["group_axis"]
        assert entry["group_size"] >= 2
        assert entry["reshard"] is not None
        assert entry["receipt"] is not None

    sample_node = next(n for n in nodes if n.op_id in by_logical)
    single = fe_ports.resolve_directed_transport_obligation_logical(sample_node, topology=topo, replica=0)
    assert single is not None and single["receipt"] == by_logical[sample_node.op_id]["receipt"]

    bad_node = replace(
        sample_node,
        op_id="s0.l0.missing_wire",
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("replicated")), wire_bytes=Slot.of(1024.0)),
    )
    with pytest.raises(ModelingError, match="transport_obligation_missing"):
        fe_ports.resolve_directed_transport_obligation_logical(bad_node, topology=topo, replica=0)


def test_semantic_regions_reattach_and_ports_for_nodes_logical() -> None:
    """build/reattach_semantic_regions_logical and ports_for_nodes_logical work purely on SSA."""
    case = compose_case("qwen3-30b-a3b", _A3, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 2, "dp": 1, "ep": 2,
        "quant": "bf16", "graph_capture_mode": "none",
    })
    inv = CanonicalOriginSpine(case).resolve_invocation(
        StepRequest("decode", 1, 128, 2, scope="model", admission_mode=_PROBE),
    )
    assert inv.base.runtime_quant_plan.present
    quant_plan = inv.base.runtime_quant_plan.value
    parallel = case.runtime.parallel
    live_nodes = dict(inv.logical_graph.nodes_by_rank)[0]
    live_regions = fe_ports.build_semantic_regions_logical(
        live_nodes, parallel=parallel, quant_plan=quant_plan,
    )
    assert live_regions
    live_ids = {n.op_id for n in live_nodes}
    assert {oid for reg in live_regions for oid in reg.op_ids}.issubset(live_ids)
    assert any(r.kind == "linear_projection" for r in live_regions)
    assert any(r.kind == "reshard_collective" for r in live_regions)

    embed = LogicalOpNode(
        op_id="embedding", semantic_kind="embedding", layer_idx=-1, role="decode",
        logical_inputs=(_tensor_spec("ids", (4,), DTypeCode.INT32, elem_bytes=4),),
        logical_outputs=(_tensor_spec("output", (4, 128), DTypeCode.BF16),),
        data_deps=(), control_deps=(), quant_role="embedding",
        quant=OpQuantContract(input_format=Slot.of(DTypeCode.INT32), output_format=Slot.of(DTypeCode.BF16)),
        execution=OpExecutionContract(lowering=OpLoweringContract(native_kind=Slot.of(SymbolName("GatherV2")))),
        stage=0, requests=("r0",),
    )
    norm = LogicalOpNode(
        op_id="s0.l0.norm1", semantic_kind="rmsnorm", layer_idx=0, role="decode",
        logical_inputs=(_tensor_spec("x", (4, 128), DTypeCode.BF16),),
        logical_outputs=(_tensor_spec("output", (4, 128), DTypeCode.BF16),),
        data_deps=("embedding",), control_deps=(), quant_role="rmsnorm",
        execution=OpExecutionContract(lowering=OpLoweringContract(structure_block=Slot.of("attention"))),
        stage=0, requests=("r0",),
    )
    qkv = LogicalOpNode(
        op_id="s0.l0.qkv", semantic_kind="qkv_projection", layer_idx=0, role="decode",
        logical_inputs=(_tensor_spec("x", (4, 128), DTypeCode.BF16),),
        logical_outputs=(_tensor_spec("output", (4, 256), DTypeCode.BF16),),
        data_deps=("s0.l0.norm1",), control_deps=(), quant_role="qkv_projection",
        execution=OpExecutionContract(lowering=OpLoweringContract(structure_block=Slot.of("attention"))),
        stage=0, requests=("r0",),
    )
    ar = LogicalOpNode(
        op_id="s0.l0.tp_attn", semantic_kind="allreduce", layer_idx=0, role="decode",
        logical_inputs=(_tensor_spec("x", (4, 128), DTypeCode.BF16),),
        logical_outputs=(_tensor_spec("output", (4, 128), DTypeCode.BF16),),
        data_deps=("s0.l0.qkv",), control_deps=(), quant_role="collective",
        sharding=OpShardingContract(group_axis=Slot.of(AxisName("tp")), comm_group_size=Slot.of(2)),
        execution=OpExecutionContract(lowering=OpLoweringContract(structure_block=Slot.of("attention"))),
        stage=0, requests=("r0",),
    )
    commit = LogicalOpNode(
        op_id="token_commit", semantic_kind="token_commit", layer_idx=-1, role="decode",
        logical_inputs=(), logical_outputs=(), data_deps=("s0.l0.tp_attn",), control_deps=(),
        quant_role="token_commit", stage=0, requests=("r0",),
    )
    vision_custom = LogicalOpNode(
        op_id="media.aligner", semantic_kind="custom", layer_idx=0, role="vision_encode",
        logical_inputs=(_tensor_spec("x", (4, 128), DTypeCode.BF16),),
        logical_outputs=(_tensor_spec("output", (4, 128), DTypeCode.BF16),),
        data_deps=("embedding",), control_deps=(), quant_role="custom",
        execution=OpExecutionContract(lowering=OpLoweringContract(semantic_family=Slot.of(OpFamilyId("aligner_w1")))),
        stage=0, requests=("r0",),
    )
    nodes = (embed, norm, qkv, ar, vision_custom, commit)
    regions = fe_ports.build_semantic_regions_logical(nodes, parallel=parallel, quant_plan=quant_plan)
    assert regions
    assert any(r.kind == "linear_projection" and r.sibling_group_key for r in regions)
    assert any(r.kind == "reshard_collective" and r.irreducible_reshards for r in regions)
    assert any(r.kind == "vision_projector" and r.scope == "vision" for r in regions)

    inserted = LogicalOpNode(
        op_id="s0.l0.quant_inserted", semantic_kind="quantize", layer_idx=0, role="decode",
        logical_inputs=(_tensor_spec("x", (4, 128), DTypeCode.BF16),),
        logical_outputs=(_tensor_spec("output", (4, 128), DTypeCode.INT8, elem_bytes=1),),
        data_deps=("s0.l0.norm1",), control_deps=(), quant_role="quantize",
        execution=OpExecutionContract(lowering=OpLoweringContract(structure_block=Slot.of("attention"))),
        stage=0, requests=("r0",),
    )
    qkv_after = replace(qkv, data_deps=("s0.l0.quant_inserted",))
    reattached = fe_ports.reattach_semantic_regions_logical(
        regions, (embed, norm, inserted, qkv_after, ar, vision_custom, commit), parallel=parallel,
    )
    covered_ids = {oid for reg in reattached for oid in reg.op_ids}
    expected_ids = {
        "embedding", "s0.l0.norm1", "s0.l0.quant_inserted", "s0.l0.qkv",
        "s0.l0.tp_attn", "media.aligner", "token_commit",
    }
    assert covered_ids == expected_ids

    port_set = fe_ports.ports_for_nodes_logical(nodes)
    assert len(port_set.tensor_in) == 1
    assert port_set.tensor_in[0].representation == "GatherV2"
    assert port_set.tensor_in[0].dtype == "int32"
    assert any(p.name == "output.media.aligner" and p.representation == "aligner_w1" for p in port_set.tensor_out)
    assert any(p.name == "commit.token_commit" for p in port_set.event_out)
    assert any(p.name == "state.token_committed" for p in port_set.state_out)


def test_bind_contraction_operands_logical_pure_ssa_and_live_parity() -> None:
    """bind_contraction_operands_logical resolves SSA producer A + NZ checkpoint B and matches live compiled graphs."""
    producer = LogicalOpNode(
        op_id="s0.l0.norm1", semantic_kind="rmsnorm", layer_idx=0, role="decode",
        logical_inputs=(_tensor_spec("x", (8, 256), DTypeCode.BF16),),
        logical_outputs=(_tensor_spec("norm", (8, 256), DTypeCode.BF16),),
        data_deps=(), control_deps=(), quant_role="rmsnorm",
        ports=OpPortContract(
            tensor_outputs=(TensorGeometry(
                PortName("norm"), Slot.of(DTypeCode.BF16), Slot.of((8, 256)),
                Slot.of(TensorLayoutDeclaration(Slot.of((8, 256)), (256, 1), Slot.of((8, 256)))),
            ),),
        ),
        stage=0, requests=("r0",),
    )
    gemm = LogicalOpNode(
        op_id="s0.l0.qkv", semantic_kind="qkv_projection", layer_idx=0, role="decode",
        logical_inputs=(_tensor_spec("x", (8, 256), DTypeCode.BF16),),
        logical_outputs=(_tensor_spec("output", (8, 512), DTypeCode.BF16),),
        data_deps=("s0.l0.norm1",), control_deps=(), quant_role="qkv_projection",
        logical_attrs=LogicalOpAttributes(matrix_geometry=Slot.of(LogicalMatrixGeometry(8, 512, 256))),
        quant=OpQuantContract(
            input_dtype=Slot.of(DTypeCode.BF16),
            weight_dtype=Slot.of(DTypeCode.BF16),
            weight_layout=Slot.of("FRACTAL_NZ"),
            packed_weight_bytes=Slot.of(512 * 256 * 2),
        ),
        execution=OpExecutionContract(
            lowering=OpLoweringContract(program_kind=Slot.of("matmul")),
            matrix=Slot.of(MatrixExecutionDeclaration(
                quant_category=Slot.of(ResourceKey("attn.qkv")),
                backing=Slot.of(MatrixBackingDeclaration(weight_tensor_version=Slot.of(3))),
            )),
            operands=Slot.of(OperandExecutionDeclaration(weight_bytes=Slot.of(float(512 * 256 * 2)))),
        ),
        stage=0, requests=("r0",),
    )
    bound = fe_ports.bind_contraction_operands_logical((producer, gemm))
    assert "s0.l0.qkv" in bound
    bind_a, bind_b = bound["s0.l0.qkv"]
    assert bind_a["role"] == "a" and bind_a["shape"] == (8, 256) and bind_a["producer"] == "s0.l0.norm1"
    assert bind_b["role"] == "b" and bind_b["shape"] == (512, 256) and bind_b["layout_kind"] == "fractal_nz"
    assert bind_b["block_shape"] == (16, 16) and bind_b["version"] == 3
    assert "linear_role" in bind_b and "parameter_id" in bind_b

    case = compose_case("glm-5.3-flash", _A5, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 2, "dp": 1, "ep": 1,
        "quant": "w8a8_mxfp8", "graph_capture_mode": "none",
    })
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(StepRequest("decode", 1, 256, 2, scope="model", admission_mode=_PROBE))
    live_nodes = dict(inv.logical_graph.nodes_by_rank)[0]
    live_ids = {n.op_id for n in live_nodes}
    by_logical = fe_ports.bind_contraction_operands_logical(live_nodes)
    assert by_logical
    assert set(by_logical.keys()).issubset(live_ids)
    assert all(pair[0]["role"] == "a" and pair[1]["role"] == "b" for pair in by_logical.values())
