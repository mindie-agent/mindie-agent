# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Bit-exact comparison of replica reuse with independent rank compilation."""

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.frontend import compile_logical_step
from mindie_agent.sim.hub import spine
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.deployment import deployment_primitives
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    SimulationSpec,
    SpeculationSpec,
    VerifyRequest,
    WorkloadSpec,
)
from tests.sim.hub._fixtures import compose_hub_case

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE


@pytest.mark.parametrize("counts", [(2, 2, 2, 2), (1, 1, 2, 2), (1, 2, 1, 2)])
@pytest.mark.parametrize("spec_k", [0, 7])
@pytest.mark.parametrize("force_eplb", [False, True])
@pytest.mark.case_timeout(90)  # Compile, replay and hash both full DP cohorts.
def test_replica_graph_plan_and_receipt_equivalence(counts, spec_k, force_eplb):
    spec = SimulationSpec(
        model="glm-5.3-flash",
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=len(counts)),
        parallel=ParallelSpec(dp=len(counts), tp=1, ep=len(counts), pp=1),
        opt=OptimizationSpec(quant="w8a8", force_eplb=force_eplb, graph_capture="full"),
        speculation=(
            SpeculationSpec(method="mtp", proposal_tokens=spec_k, acceptance_length=4.0)
            if spec_k
            else SpeculationSpec()
        ),
        workload=WorkloadSpec(prompt_tokens=512, output_tokens=32, concurrency=sum(counts)),
        expert=ExpertOverrides(layers=4),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    req = VerifyRequest(bs=sum(counts), ctx=512, proposal_tokens=spec_k) if spec_k else DecodeRequest(bs=sum(counts), ctx=512)
    compiled = compile_logical_step(resolve_step(scenario, req))
    built_graph = compiled.build_result
    shared_spine = spine.CanonicalOriginSpine(built_graph.deployment, primitive_table=Slot.of(deployment_primitives(built_graph.step.scenario)))
    shared_plan = shared_spine.compile_logical_program(
        compiled.verified_program,
        environment=compiled.environment,
        request=built_graph.request,
        request_views=dict(built_graph.request.requests_by_replica),
        reuse_ranks=True,
    )
    independent_plan = shared_spine.compile_logical_program(
        compiled.verified_program,
        environment=compiled.environment,
        request=built_graph.request,
        request_views=dict(built_graph.request.requests_by_replica),
        reuse_ranks=False,
    )

    assert independent_plan is not shared_plan
    assert shared_plan.kernels_by_rank == independent_plan.kernels_by_rank
    assert shared_plan.subgraph_demand == independent_plan.subgraph_demand
    assert shared_plan.pre_contraction_demand == independent_plan.pre_contraction_demand
    assert {entry.replica for entry in shared_plan.pre_contraction_demand.value.entries
            if entry.has_positive_work_demand} == set(range(len(counts)))
    assert shared_plan.verify_work_conservation() == independent_plan.verify_work_conservation()
    shared_receipt = shared_spine.evaluate(shared_plan, built_graph.request.scope)
    independent_receipt = shared_spine.evaluate(independent_plan, built_graph.request.scope)
    assert shared_receipt == independent_receipt
    assert shared_receipt.kernels == independent_receipt.kernels
    assert shared_receipt.receipt_sha256 == independent_receipt.receipt_sha256


def test_b4_exec2_cohort_traffic_logical_and_reverse_binding():
    from mindie_agent.sim.ir.bindings import DTypeCode
    from mindie_agent.sim.ir.domain_types import AxisName, CommunicatorId
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
    from mindie_agent.sim.ir.op_contracts import OpShardingContract, PeerTraffic, PeerTrafficRow
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.prediction.execution.cohort_traffic import (
        bind_cohort_traffic_logical,
        collective_participant_replicas_logical,
        has_reverse_collective_logical,
    )
    from mindie_agent.sim.prediction.topology import Topology

    case = compose_hub_case("glm-5.3-flash", "Ascend910_9362", options={
        "admission_mode": _PROBE, "quant": "w8a8", "layers": 4, "dp": 2, "tp": 1, "ep": 2, "pp": 1,
    })
    topo = Topology(case.machine, case.runtime.parallel)
    traffic = PeerTraffic(
        rows=(PeerTrafficRow(0, (0.0, 256.0)), PeerTrafficRow(1, (64.0, 0.0))),
        model=Slot.of("matrix"),
    )
    t_out = (TensorSpec("out", (4, 64), DTypeCode("bf16"), 512),)
    disp0 = LogicalOpNode(
        "l0:disp@r0", "alltoallv", 0, "decode", (), t_out, (), (), "none",
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("ep")), collective=Slot.of("alltoallv"),
            collective_id=Slot.of(CommunicatorId("ep_l0")), wire_bytes=Slot.of(256.0),
            peer_traffic=Slot.of(traffic),
        ),
    )
    disp1 = LogicalOpNode(
        "l0:disp@r1", "alltoallv", 0, "decode", (), t_out, (), (), "none",
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("ep")), collective=Slot.of("alltoallv"),
            collective_id=Slot.of(CommunicatorId("ep_l0")), wire_bytes=Slot.of(64.0),
            peer_traffic=Slot.of(traffic),
        ),
    )
    comb0 = LogicalOpNode(
        "l0:comb@r0", "alltoallv", 0, "decode", (), t_out, ("l0:disp@r0",), (), "none",
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("ep")), collective=Slot.of("alltoallv"),
            reverse_of_collective=Slot.of(CommunicatorId("ep_l0")),
        ),
    )
    comb1 = LogicalOpNode(
        "l0:comb@r1", "alltoallv", 0, "decode", (), t_out, ("l0:disp@r1",), (), "none",
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("ep")), collective=Slot.of("alltoallv"),
            reverse_of_collective=Slot.of(CommunicatorId("ep_l0")),
        ),
    )
    assert not has_reverse_collective_logical(disp0)
    assert has_reverse_collective_logical(comb0)
    assert collective_participant_replicas_logical(topo, disp0, 0) == (0, 1)
    bound = bind_cohort_traffic_logical(case, {0: (disp0, comb0), 1: (disp1, comb1)})
    assert bound[0][1].sharding.wire_bytes == Slot.of(64.0)
    assert bound[1][1].sharding.wire_bytes == Slot.of(256.0)
    assert bound[0][1].sharding.peer_traffic.value.direction == "transpose"


def test_b4_exec2_cohort_reuse_logical_and_legacy_discriminator():
    from mindie_agent.sim.ir.bindings import DTypeCode
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
    from mindie_agent.sim.ir.op_contracts import OpQuantContract
    from mindie_agent.sim.ir.op_execution_contracts import (
        MemoryAccessDeclaration,
        OpExecutionContract,
        OpMemoryContract,
    )
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.prediction.execution.cohort_reuse import (
        PreparedLogicalCohort,
        prepare_cohort_graphs_logical,
        prove_homogeneous_cohort_logical,
        rebind_replica_graph_logical,
    )

    case = compose_hub_case("glm-5.3-flash", "Ascend910_9362", options={
        "admission_mode": _PROBE, "quant": "w8a8", "layers": 1, "dp": 2, "tp": 1, "ep": 1, "pp": 1,
    })
    spec = (TensorSpec("x", (1, 16), DTypeCode("bf16"), 32),)

    def _make_graph(rank: int, req: str) -> tuple[LogicalOpNode, LogicalOpNode]:
        member = LogicalOpNode(f"l0:sub@r{rank}", "add", 0, "decode", spec, spec, (), (), "none", requests=(req,))
        n0 = LogicalOpNode(
            f"l0:a@r{rank}", "rmsnorm", 0, "decode", spec, spec, (), (), "none", requests=(req,),
            execution=OpExecutionContract(memory=OpMemoryContract(
                memory_accesses=(MemoryAccessDeclaration(f"buf@r{rank}", "readwrite", 64.0),),
            )),
            contraction_members=(member,),
        )
        n1 = LogicalOpNode(
            f"l0:b@r{rank}", "linear", 0, "decode", spec, spec, (f"l0:a@r{rank}",), (f"l0:ctl@r{rank}",), "none",
            input_producers=((0, f"l0:a@r{rank}", "out"),), requests=(req,),
        )
        return n0, n1

    g0, g1 = _make_graph(0, "req0"), _make_graph(1, "req1")
    proof = prove_homogeneous_cohort_logical(case, {0: g0, 1: g1})
    assert proof.template_reused
    rebound = rebind_replica_graph_logical(
        g0, replica=1, placement={0: 1}, request_binding={"req0": "req1"}, state_bindings=None, case=case,
    )
    assert rebound[0].op_id == "l0:a@r1"
    assert rebound[0].execution.memory.memory_accesses[0].buffer == "buf@r1"
    assert rebound[0].contraction_members[0].op_id == "l0:sub@r1"
    assert rebound[1].data_deps == ("l0:a@r1",)
    assert rebound[1].control_deps == ("l0:ctl@r1",)
    assert rebound[1].input_producers == ((0, "l0:a@r1", "out"),)
    prepared = prepare_cohort_graphs_logical(case, {0: g0, 1: g1}, reuse="require")
    assert isinstance(prepared, PreparedLogicalCohort)
    assert prepared.template_reused

    node_a = LogicalOpNode(
        "op@r0", "linear", 0, "decode", spec, spec, (), (), "none", requests=("req0",),
        quant=OpQuantContract(precision_abi_signature=Slot.of("dense:bf16")),
    )
    node_b = LogicalOpNode(
        "op@r1", "linear", 0, "decode", spec, spec, (), (), "none", requests=("req1",),
        quant=OpQuantContract(precision_abi_signature=Slot.of("fp8:fp8_e4m3")),
    )
    assert not prove_homogeneous_cohort_logical(case, {0: (node_a,), 1: (node_b,)}).template_reused


def test_b4_exec2_context_logical_aiv_blocks_and_bridge():
    from mindie_agent.sim.ir.bindings import DTypeCode
    from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
    from mindie_agent.sim.ir.op_contracts import OpShardingContract
    from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.prediction.execution.context import (
        _active_aiv_blocks_logical,
        _logical_cache_identity,
        _logical_contract_key_local,
        _node_wire_bytes,
        _node_work_dtype,
    )
    from mindie_agent.sim.primitives.loader import CalibratedDispatchEnvelope
    from mindie_agent.sim.schema.common import ModelingError

    envelope = CalibratedDispatchEnvelope(
        48, 24, True, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.002, 0.005, "Ascend910_9362", "a" * 64,
    )
    rw = ResourceWorkTerms(
        aic_flops=(("fp8_e4m3", 1e9), ("bf16", 2e8)),
        aiv_ops=8192.0, mte2_aiv_bytes=16384.0, mte3_bytes=8192.0,
    )
    node_with_dt = LogicalOpNode(
        "l0:vec", "add", 0, "decode", (), (TensorSpec("y", (1, 1024), DTypeCode("bf16"), 2048),),
        ("l0:in",), ("l0:ctrl",), "none",
        sharding=OpShardingContract(wire_bytes=Slot.of(4096.0)),
        execution=OpExecutionContract(lowering=OpLoweringContract(resource_work=Slot.of(rw))),
    )
    assert _active_aiv_blocks_logical(node_with_dt, envelope) >= 1
    assert hash(_logical_cache_identity(node_with_dt, _logical_contract_key_local(node_with_dt))) is not None
    assert _node_wire_bytes(node_with_dt) == 4096.0
    assert dict(node_with_dt.execution.lowering.resource_work.value.aic_flops) == {"fp8_e4m3": 1e9, "bf16": 2e8}
    assert node_with_dt.execution.lowering.resource_work.value.total_aiv_ops == 8192.0
    assert _node_work_dtype(node_with_dt) == "bf16"
    assert "l0:ctrl" in node_with_dt.control_deps

    node_no_dt = LogicalOpNode(
        "l0:nodt", "add", 0, "decode", (), (), (), (), "none",
        execution=OpExecutionContract(lowering=OpLoweringContract(
            resource_work=Slot.of(ResourceWorkTerms(aiv_ops=1024.0)),
        )),
    )
    with pytest.raises(ModelingError, match="active_aiv_blocks_dtype_required:l0:nodt"):
        _active_aiv_blocks_logical(node_no_dt, envelope)


def test_b4_exec2_cohort_participant_and_dispatch_logical():
    from collections.abc import Mapping
    from fractions import Fraction

    from mindie_agent.sim.ir.bindings import DTypeCode
    from mindie_agent.sim.ir.domain_types import AxisName
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
    from mindie_agent.sim.ir.op_contracts import OpShardingContract
    from mindie_agent.sim.ir.op_domain_contracts import NativeSelection
    from mindie_agent.sim.ir.op_execution_contracts import (
        MemoryAccessDeclaration,
        OpExecutionContract,
        OpMemoryContract,
    )
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.prediction.execution.cohort import (
        CollectiveParticipant,
        _collective_native_basis_logical,
    )
    from mindie_agent.sim.prediction.execution.dispatch import (
        BatchBinding,
        _iteration_summary_logical,
        _rebind_work_logical,
    )
    from mindie_agent.sim.prediction.offload import StateAccess
    from mindie_agent.sim.prediction.program.binding import RecipeContext
    from mindie_agent.sim.prediction.program.recipes import ControlSyncRecipe
    from mindie_agent.sim.prediction.runtime.engine import Event
    from mindie_agent.sim.prediction.structure_types import LogicalIterationWork
    from mindie_agent.sim.schema.workload import IterationPlan, RequestView

    binding_obj = ControlSyncRecipe()
    ev = Event(0, "ready")
    ctx = RecipeContext(None, {}, {}, {}, 24)
    part = CollectiveParticipant(0, ev, ctx, binding_obj, "op:0", Event(1, "done"))
    assert part.program_binding is binding_obj
    assert part.recipe is binding_obj

    ag_node = LogicalOpNode(
        "l0:ag", "allgather", 0, "decode", (), (TensorSpec("y", (8, 64), DTypeCode("bf16"), 1024),), (), (), "none",
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("tp")), collective=Slot.of("allgather"), wire_bytes=Slot.of(3072.0),
        ),
    )
    coll, expected, dtype = _collective_native_basis_logical(ag_node, 4)
    assert coll == "all_gather"
    assert expected == Fraction(1024)
    assert dtype == "bf16"

    req_view = RequestView.create("req0", 1, 16, False, "decode")
    node = LogicalOpNode(
        "l0:kv", "cache_store", 0, "decode", (), (), (), (), "none", requests=("req0",),
        execution=OpExecutionContract(memory=OpMemoryContract(
            memory_accesses=(MemoryAccessDeclaration("kv_cache", "readwrite", 256.0, residency=Slot.of("host")),),
        )),
    )
    work = LogicalIterationWork(
        nodes=(node,), plan=IterationPlan((req_view,), iteration=0), stage_count=1,
        valid_tokens=1, padded_tokens=1, graph_bucket=Slot.of(1), mode="eager", replay_scope="s0",
        selections=(NativeSelection(implementation="native_a", selector_label="kv", pass_id="p0"),),
    )
    batch = BatchBinding(0, 0, 1, 0, 0, slots=(("req0", 0),), state_versions=(("req0", 7),))
    rebound = _rebind_work_logical(work, batch)
    assert isinstance(rebound, Mapping)
    rows = tuple(rebound["l0:kv"] or ())
    assert len(rows) == 2
    assert {row.direction for row in rows if isinstance(row, StateAccess)} == {"read", "write"}
    summary = _iteration_summary_logical({"arch_family": "a3", "phase": "decode"}, work)
    assert summary["arch_family"] == "a3"


def test_b4_exec2_execution_lower_slice_ast_lock():
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[3] / "mindie_agent" / "sim" / "prediction" / "execution"
    targets = ("cohort.py", "cohort_native.py", "cohort_reuse.py", "cohort_traffic.py", "context.py", "dispatch.py")
    forbidden_shapes = {"local_shape", "global_shape", "tensor_shape", "weight_shape"}
    total_loc = 0
    for name in targets:
        src = (root / name).read_text(encoding="utf-8")
        loc = len(src.splitlines())
        total_loc += loc
        tree = ast.parse(src, filename=name)
        assert not [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "recipe"], name
        assert not [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "semantic_projection"], name
        assert not [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr in forbidden_shapes], name
        if name == "dispatch.py":
            assert loc <= 900
    assert total_loc < 6538


def test_b4_exec1_capture_barriers_pure_ssa_and_bridge_parity() -> None:
    from mindie_agent.sim.hub.lowering.seal import kda_capture_eligibility
    from mindie_agent.sim.ir.bindings import DTypeCode
    from mindie_agent.sim.ir.domain_types import PortName
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
    from mindie_agent.sim.ir.op_contracts import (
        AttentionTensorView,
        OpShardingContract,
        PhysicalCaptureDeclaration,
        TensorGeometry,
    )
    from mindie_agent.sim.ir.op_execution_contracts import (
        NativeProgramExecution,
        OpAttentionContract,
        OpExecutionContract,
        OpLoweringContract,
    )
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.prediction.graph import _capture_eligibility_logical

    view = AttentionTensorView(
        block_table=Slot.of(TensorGeometry(port=PortName("block_table"), shape=Slot.of((1, 2)))),
    )
    attn_exec = OpExecutionContract(attention=OpAttentionContract(attention_tensor_view=Slot.of(view)))
    out_spec = (TensorSpec("output", (4, 64), DTypeCode.BF16, 512),)

    decode_attn = LogicalOpNode(
        op_id="s0.l0.attn", semantic_kind="attention", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=out_spec, data_deps=(), control_deps=(),
        quant_role="attention", execution=attn_exec,
    )
    attn_el = _capture_eligibility_logical(decode_attn, "full")
    assert attn_el.requires_mutable_task_update is True and attn_el.graph_capturable is True

    # Checkpoint 1: non-"attention" op (mla) without quant_role="attention" must NOT flip mutable_task_update.
    decode_mla = LogicalOpNode(
        op_id="s0.l0.mla", semantic_kind="mla", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=out_spec, data_deps=(), control_deps=(),
        quant_role="mla", execution=attn_exec,
    )
    assert _capture_eligibility_logical(decode_mla, "full").requires_mutable_task_update is False

    # Host sync blocks capture; state_write blocks piecewise scope.
    host_sync_node = LogicalOpNode(
        op_id="s0.l0.sync", semantic_kind="custom", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(), data_deps=(), control_deps=(), quant_role="custom",
        capture=Slot.of(PhysicalCaptureDeclaration(host_sync=Slot.of(True))),
    )
    sync_el = _capture_eligibility_logical(host_sync_node, "full")
    assert sync_el.graph_capturable is False and sync_el.blocker_reason == "host_control_flow_sync"

    state_node = LogicalOpNode(
        op_id="s0.l0.state", semantic_kind="cache_store", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(), data_deps=(), control_deps=(), quant_role="cache_store",
        execution=OpExecutionContract(lowering=OpLoweringContract(
            program_execution=Slot.of(NativeProgramExecution(state_effects=("write",))),
        )),
    )
    assert _capture_eligibility_logical(state_node, "piecewise").blocker_reason == "state_write"
    assert _capture_eligibility_logical(state_node, "full").graph_capturable is True

    # Non-decode role does not falsely trigger decode mutable task update.
    prefill_attn = LogicalOpNode(
        op_id="s0.l0.attn", semantic_kind="attention", layer_idx=0, role="prefill",
        logical_inputs=(), logical_outputs=out_spec, data_deps=(), control_deps=(),
        quant_role="attention", execution=attn_exec, sharding=OpShardingContract(),
    )
    assert _capture_eligibility_logical(prefill_attn, "full").requires_mutable_task_update is False
    assert kda_capture_eligibility(decode_attn, "full") == attn_el


def test_b4_exec1_streams_pure_ssa_collective_basis_and_contract_key() -> None:
    from fractions import Fraction

    from mindie_agent.sim.ir.bindings import DTypeCode
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
    from mindie_agent.sim.ir.op_contracts import OpShardingContract
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.prediction.execution.streams import (
        _NO_REV_OPS_CACHE,
        _node_contract_key,
        _node_physical_key_logical,
        collective_native_basis_logical,
        mark_no_rev_collective,
        mark_no_rev_collective_logical,
    )

    ar_node = LogicalOpNode(
        op_id="s0.l0.ar", semantic_kind="allreduce", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("output", (4, 1024), DTypeCode.BF16, 8192),),
        data_deps=(), control_deps=(), quant_role="allreduce",
        sharding=OpShardingContract(
            collective=Slot.of("allreduce"), comm_group_size=Slot.of(4), wire_bytes=Slot.of(3072.0),
        ),
    )
    # AllReduce wire = 2*(N-1)/N * T -> T = 3072 * 4 / 6 = 2048.
    assert collective_native_basis_logical(ar_node, 4) == ("all_reduce", Fraction(2048), "bf16")

    ag_node = LogicalOpNode(
        op_id="s0.l0.ag", semantic_kind="allgather", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("output", (4, 1024), DTypeCode.FP16, 8192),),
        data_deps=(), control_deps=(), quant_role="allgather",
        sharding=OpShardingContract(
            collective=Slot.of("allgather"), comm_group_size=Slot.of(4), wire_bytes=Slot.of(3072.0),
        ),
    )
    # AllGather wire = (N-1) * local_shard -> local_shard = 3072 / 3 = 1024.
    assert collective_native_basis_logical(ag_node, 4) == ("all_gather", Fraction(1024), "fp16")

    from mindie_agent.core.memo_scope import memoized_operation

    batch = (ar_node,)
    batch_bridge = (ar_node, ag_node)

    @memoized_operation
    def _check_memo() -> bool:
        mark_no_rev_collective_logical(batch)
        mark_no_rev_collective(batch_bridge)
        table = _NO_REV_OPS_CACHE.table()
        return table.get(id(batch)) is batch and table.get(id(batch_bridge)) is batch_bridge

    assert _check_memo() is True
    # Occurrence-relative physical key matches across layers 0 and 5.
    ar_l5 = LogicalOpNode(
        op_id="s0.l5.ar", semantic_kind="allreduce", layer_idx=5, role="decode",
        logical_inputs=(), logical_outputs=ar_node.logical_outputs,
        data_deps=(), control_deps=(), quant_role="allreduce", sharding=ar_node.sharding,
    )
    assert _node_contract_key(ar_node) == _node_contract_key(ar_l5)
    assert _node_physical_key_logical(ar_node) == _node_physical_key_logical(ar_l5)


def test_b4_exec1_layer_runs_pure_ssa_work_role_and_templates() -> None:
    from mindie_agent.sim.ir.bindings import DTypeCode
    from mindie_agent.sim.ir.domain_types import OpFamilyId
    from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
    from mindie_agent.sim.ir.op_contracts import (
        OpQuantContract,
        OpShardingContract,
        PhysicalCaptureDeclaration,
    )
    from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.prediction.execution.layer_runs import (
        _node_has_work_logical,
        _node_structural_role,
        body_layer_key_logical,
        homogeneous_layer_runs,
        is_diff_node_safe_to_price_isolated_logical,
        is_target_body_node_logical,
    )

    # Checkpoint 3a: positive-byte SSA output port on aux-stream view/barrier MUST NOT look like compute work.
    aux_view = LogicalOpNode(
        op_id="aux.view", semantic_kind="tensor_view", layer_idx=-1, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("out", (16, 1024), DTypeCode.BF16, 32768),),
        data_deps=(), control_deps=(), quant_role="tensor_view", stream="aux",
    )
    assert _node_has_work_logical(aux_view) is False

    work_node = LogicalOpNode(
        op_id="s0.l0.qkv", semantic_kind="matmul", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(), data_deps=(), control_deps=(), quant_role="matmul",
        execution=OpExecutionContract(lowering=OpLoweringContract(
            resource_work=Slot.of(ResourceWorkTerms(aic_flops=(("bf16", 1024.0),))),
            linear_role=Slot.of(OpFamilyId("qkv")),
        )),
    )
    assert _node_has_work_logical(work_node) is True
    assert is_target_body_node_logical(work_node) is True
    assert body_layer_key_logical(work_node) == ("target", 0)
    assert is_diff_node_safe_to_price_isolated_logical(work_node) is True

    comm_node = LogicalOpNode(
        op_id="s0.l0.ar", semantic_kind="allreduce", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(), data_deps=(), control_deps=(), quant_role="allreduce",
        sharding=OpShardingContract(wire_bytes=Slot.of(4096.0)),
    )
    assert is_diff_node_safe_to_price_isolated_logical(comm_node) is False

    draft_seq = LogicalOpNode(
        op_id="opaque", semantic_kind="attention", layer_idx=2, role="draft", stage=1,
        capture=Slot.of(PhysicalCaptureDeclaration(producer_scope="draft", draft_step=Slot.of(0), spec_module_idx=Slot.of(3))),
        logical_inputs=(), logical_outputs=(), data_deps=(), control_deps=(), quant_role="attention",
    )
    draft_prop = LogicalOpNode(
        op_id="draft_prefill_propose.s0.l0.attn", semantic_kind="attention", layer_idx=0, role="draft",
        logical_inputs=(), logical_outputs=(), data_deps=(), control_deps=(), quant_role="attention",
    )
    # Stage 2B keys drafts by module, step and PP stage. The op ID supplies none of them.
    assert body_layer_key_logical(draft_seq) == ("draft:m3.s0.st1", 2)
    assert body_layer_key_logical(draft_prop) is None

    # Homogeneous runs on pure LogicalOpNode split cleanly on precision_abi_signature.
    l0 = work_node
    l1 = LogicalOpNode(
        op_id="s0.l1.qkv", semantic_kind="matmul", layer_idx=1, role="decode",
        logical_inputs=(), logical_outputs=(), data_deps=(), control_deps=(), quant_role="matmul",
        execution=work_node.execution,
    )
    l2 = LogicalOpNode(
        op_id="s0.l2.qkv", semantic_kind="matmul", layer_idx=2, role="decode",
        logical_inputs=(), logical_outputs=(), data_deps=(), control_deps=(), quant_role="matmul",
        execution=work_node.execution, quant=OpQuantContract(precision_abi_signature=Slot.of("w8a8")),
    )
    runs = homogeneous_layer_runs((l0, l1, l2))
    assert len(runs) == 1 and runs[0].layers == (0, 1)
    assert _node_structural_role(l0) != _node_structural_role(comm_node)


def test_b4_exec1_operator_replay_pure_ssa_and_alltoallv() -> None:
    from mindie_agent.sim.ir.bindings import DTypeCode
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
    from mindie_agent.sim.ir.op_contracts import OpQuantContract, OpShardingContract
    from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
    from mindie_agent.sim.ir.op_extended_contracts import (
        CollectiveExecutionDeclaration,
        TransportExecutionDeclaration,
    )
    from mindie_agent.sim.ir.total_values import Slot
    from mindie_agent.sim.prediction.execution.operator_replay import (
        _prepare_node_for_replay_logical,
        operator_costs_logical,
        physical_id_logical,
        physical_signature_logical,
    )

    case = compose_hub_case("qwen3-32b", "Ascend910_9362", options={
        "layers": 2, "quant": "bf16", "va_recommended": False,
        "prompt_tokens": 32, "output_tokens": 8, "concurrency": 1, "tp": 2,
    })
    coll_decl = CollectiveExecutionDeclaration(send_split_sizes=Slot.of((8, 16)))
    a2av = LogicalOpNode(
        op_id="s0.l0.a2av", semantic_kind="alltoallv", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(), data_deps=(), control_deps=(), quant_role="alltoallv",
        quant=OpQuantContract(payload_dtype=Slot.of(DTypeCode.BF16)),
        sharding=OpShardingContract(collective=Slot.of("alltoallv"), comm_group_size=Slot.of(2)),
        execution=OpExecutionContract(transport=Slot.of(TransportExecutionDeclaration(collective=Slot.of(coll_decl)))),
    )
    prepared = _prepare_node_for_replay_logical(a2av, case=case)
    assert prepared.sharding.peer_traffic.present
    assert prepared.sharding.wire_bytes == Slot.of(24.0)  # off-diagonal average: (32 + 16) / 2 bytes

    # Pure SSA operator_costs_logical pricing directly on LogicalOpNode.
    from mindie_agent.sim.ir.op_domain_contracts import LogicalMatrixGeometry, LogicalOpAttributes

    mm_exec = OpExecutionContract(lowering=OpLoweringContract(program_kind=Slot.of("matmul")))
    mm_attrs = LogicalOpAttributes(matrix_geometry=Slot.of(LogicalMatrixGeometry(4, 128, 128)))
    mm_in = (TensorSpec("x", (4, 128), DTypeCode.BF16, 1024), TensorSpec("w", (128, 128), DTypeCode.BF16, 32768))
    mm_out = (TensorSpec("y", (4, 128), DTypeCode.BF16, 1024),)
    mm_l0 = LogicalOpNode(
        op_id="s0.l0.mm", semantic_kind="gemm", layer_idx=0, role="decode",
        logical_inputs=mm_in, logical_outputs=mm_out, data_deps=(), control_deps=(),
        quant_role="gemm", logical_attrs=mm_attrs, execution=mm_exec,
    )
    mm_l1 = LogicalOpNode(
        op_id="s0.l1.mm", semantic_kind="gemm", layer_idx=1, role="decode",
        logical_inputs=mm_in, logical_outputs=mm_out, data_deps=(), control_deps=(),
        quant_role="gemm", logical_attrs=mm_attrs, execution=mm_exec,
    )
    assert physical_signature_logical(mm_l0) == physical_signature_logical(mm_l1)
    assert physical_id_logical(mm_l0) == physical_id_logical(mm_l1)
    report = operator_costs_logical(case, (mm_l0, mm_l1))
    assert report["operator_occurrences"] == 2
    assert report["operator_sum_ms"] > 0.0


def test_b4_exec1_ssa_ast_ratchet() -> None:
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[3] / "mindie_agent/sim/prediction/execution"
    assert not (root / "capture_barriers.py").exists()
    owned = ("streams.py", "layer_runs.py", "operator_replay.py")
    forbidden_logical_attrs = frozenset({
        "recipe", "local_shape", "semantic_shape", "padded_shape", "launch_shape",
        "flops", "hbm_bytes", "mte2_bytes", "mte3_bytes", "vector_ops", "link_bytes", "precision_abi",
    })
    total_loc = 0
    for filename in owned:
        src = (root / filename).read_text(encoding="utf-8")
        total_loc += len(src.splitlines())
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "mindie_agent.sim.hub" in node.module:
                raise AssertionError(f"L4 hub import leak in {filename}:{node.lineno}")
            if isinstance(node, ast.Attribute) and node.attr == "local_shape":
                raise AssertionError(f"legacy .local_shape read in {filename}:{node.lineno}")
            if filename != "operator_replay.py" and isinstance(node, ast.Attribute) and node.attr == "recipe":
                raise AssertionError(f"legacy .recipe read in {filename}:{node.lineno}")
        for fn in tree.body:
            if isinstance(fn, ast.FunctionDef) and fn.name.endswith("_logical") and not fn.name.startswith("_op_to_"):
                for sub in ast.walk(fn):
                    if isinstance(sub, ast.Attribute) and sub.attr in forbidden_logical_attrs:
                        raise AssertionError(
                            f"legacy .{sub.attr} read inside pure SSA {filename}:{fn.name}:{sub.lineno}"
                        )
    assert total_loc < 5792, f"Expected net LOC reduction below 5792, got {total_loc}"
