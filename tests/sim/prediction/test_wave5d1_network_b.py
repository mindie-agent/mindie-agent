# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for Wave 5D1-W4 network pricing and attribution."""

from dataclasses import replace

import pytest
from mindie_agent.sim.hub.hardware_env import resolve_hardware_env
from mindie_agent.sim.ir.logical_graph import LogicalOpNode
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.network.analysis import (
    _export_occurrence_dag,
    _occurrence_dag_graph,
    analyze_network_efficiency,
    attribute_program,
    executed_occurrence_work_graph,
    occurrence_critical_path,
    occurrence_work_graph,
)
from mindie_agent.sim.prediction.network.attribution import (
    capacity_feedback,
    evaluate_resource_counterfactual,
)
from mindie_agent.sim.prediction.network.cost import CostModel, physical_pipe_capacities
from mindie_agent.sim.prediction.network.exposed_breakdown import unavailable_breakdown
from mindie_agent.sim.prediction.network.exposed_program import declarations_from_program
from mindie_agent.sim.prediction.network.resource_attribution import (
    attribute_resource_exposure,
    physical_resource_supply,
)
from mindie_agent.sim.prediction.network.step_metrics import StepSummary
from mindie_agent.sim.prediction.program.stages import KernelProgram
from mindie_agent.sim.prediction.runtime.contracts import Event
from mindie_agent.sim.prediction.runtime.host_submission import ScheduledIteration
from mindie_agent.sim.prediction.runtime.stage import Stage
from mindie_agent.sim.primitives.loader import CalibratedRateOverlay
from mindie_agent.sim.schema.step import MS_PER_SECOND
from tests.sim.hub._fixtures import compose_hub_case

_SKU = "Ascend950DT_9582"
_FIXPIPE = "fixpipe@r0:s0"
_MEMORY = "memory@r0:s0"


@pytest.fixture(scope="module")
def case():
    return compose_hub_case("qwen3-32b", _SKU, options={
        "tp": 1, "layers": 1, "quant": "bf16", "runtime_stack": "vllm_ascend",
    })


@pytest.fixture(scope="module")
def hardware(case):
    return resolve_hardware_env(case.machine, mode="disabled")


@pytest.mark.parametrize("replay_ratio", [0.25, 0.5])
def test_physical_supply_ignores_slow_overlay_and_keeps_replay_utilization(case, hardware, replay_ratio):
    upper = hardware.chip_physical_upper_rate("fixpipe")
    replay_rate = upper * replay_ratio
    overlay = CalibratedRateOverlay(_SKU, "fixture", "spec", (("fixpipe", replay_rate),))
    environment = replace(hardware, rate_overlay=Slot.of(overlay))
    contract = environment.pipe_rate_contract("fixpipe").value

    capacities = physical_pipe_capacities(environment)
    physical_capacity = upper / MS_PER_SECOND
    replay_capacity = replay_rate / MS_PER_SECOND
    assert contract.replay_rate == replay_rate
    assert contract.physical_upper_rate == upper
    assert capacities["fixpipe"] == pytest.approx(physical_capacity)
    assert physical_resource_supply(_FIXPIPE, capacities) == pytest.approx(physical_capacity)
    assert physical_resource_supply("matrix@r0:s0", capacities) is None

    work = 2 * physical_capacity
    busy_ms = work / replay_capacity
    span = 10.0
    graph = {
        "duration_ms": span,
        "resources": [{
            "resource": _FIXPIPE, "unit": "bytes", "work": work,
            "capacity_per_ms": replay_capacity, "capacity_bound_ms": busy_ms, "busy_ms": busy_ms,
        }],
    }
    # A supplied engine report still uses the case's SKU evidence for supply.
    report = analyze_network_efficiency(case, context=128, operator_report={"operators": []}, graph_report=graph)
    row, = report["attribution"]["resource_service"]
    assert row["physical_capacity_per_ms"] == pytest.approx(physical_capacity)
    assert row["capacity_bound_ms"] == pytest.approx(2.0)
    assert report["physical_resource_cut_ms"] == pytest.approx(2.0)
    assert report["total_roofline_ideal_ms"] == pytest.approx(2.0)
    assert row["capacity_per_ms"] == replay_capacity
    assert row["busy_ms"] == busy_ms
    assert report["effective_service_utilization"]["cube"] == pytest.approx(busy_ms / span)
    assert graph["resources"][0]["capacity_bound_ms"] == busy_ms


def test_occurrence_bounds_and_executed_attribution_use_distinct_rates(hardware):
    capacities = physical_pipe_capacities(hardware)
    physical_capacity = capacities["hbm"]
    replay_capacity = physical_capacity / 4
    work = 2 * physical_capacity
    graph = {
        "duration_ms": 8.0,
        "timeline": [{
            "id": "occ0", "op_id": "read", "replica": 0, "stage": 0,
            "ready_ms": 0.0, "complete_ms": 8.0, "predecessors": (),
        }],
        "resources": [{
            "resource": _MEMORY, "work": work, "capacity_per_ms": replay_capacity,
            "capacity_bound_ms": 8.0, "busy_ms": 8.0,
        }],
    }
    rows = [{"op_id": "read", "duration_ms": 8.0, "serviced": {_MEMORY: work}}]
    ideal = occurrence_work_graph(graph, rows, physical_pipe_rates=capacities)
    assert ideal is not None
    assert ideal.nodes[0].hbm_ms == pytest.approx(2.0)
    roofline = occurrence_critical_path(graph, rows, graph=ideal)
    assert roofline["physical_ideal_ms"] == pytest.approx(2.0)
    assert roofline["critical_path_nodes"] == ("occ0",)
    encoded = _export_occurrence_dag(ideal)
    assert _occurrence_dag_graph(encoded) == ideal
    assert _occurrence_dag_graph({**encoded, "nodes": [encoded["nodes"][0][:-1]]}) == ideal

    executed = executed_occurrence_work_graph(graph, rows)
    assert executed is not None
    attribution = attribute_resource_exposure(graph, executed)
    assert attribution["exposed_hbm_estimate_ms"] == pytest.approx(8.0)
    report = attribute_program(graph, rows, occurrence_graph=ideal, physical_pipe_rates=capacities)
    assert report["stage_clock_attribution"]["memory_service_ms"] == pytest.approx(8.0)
    assert report["resource_service"][0]["capacity_bound_ms"] == pytest.approx(2.0)


def test_cost_ledger_and_fixed_plan_geometry(case):
    barrier = LogicalOpNode(
        op_id="barrier", semantic_kind="barrier", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(), data_deps=(), control_deps=(), quant_role="barrier",
    )
    cost = CostModel(case)
    assert cost.price(barrier, "none").work == {}
    cost.record_mapping({"implementation": "barrier"})
    cost.record_mapping({"implementation": "barrier"})
    assert cost.summary()["matrix_mappings"] == [{"implementation": "barrier", "invocations": 2}]
    assert cost.summary()["operator_occurrences"]["analytic_work"] == 1

    geometry = {"phase": "decode", "tokens": 1, "context": 128, "sequences": 1, "scope": "model"}
    plan = {"graphs": {0: (barrier,)}, "selection": "test_plan", "geometry": geometry}
    result = evaluate_resource_counterfactual(
        case, plan=plan, resource="hbm", factor=0.5, context=256, include_capacity=False,
    )
    assert result["baseline"]["geometry"] == result["counterfactual"]["geometry"] == geometry
    assert result["plan"]["selection"] == "test_plan"
    assert result["work_conservation"]["conserved"]
    assert result["evaluation_consistency"]["same_plan"]

    feedback = capacity_feedback(case, context=128, output_budget=8)
    assert feedback["capacity_window"]["context_tokens"] == 128
    assert feedback["is_joint_feasible"]


def test_exposed_program_and_unavailable_breakdown_keep_wire_shapes():
    stage = Stage("tile", {"matrix@r0:s0": 4.0, _MEMORY: 6.0}, coupled=True, latency=0.25)
    epilogue = Stage("write", {_MEMORY: 2.0}, after=("tile",))
    rates = {"matrix@r0:s0": 2.0, _MEMORY: 2.0}
    assert declarations_from_program(KernelProgram((stage, epilogue)), rates, minimum_ms=0.5) == (
        {"role": "coupled", "cube_ms": 2.0, "memory_ms": 3.0, "control_ms": 0.75},
        {"role": "memory", "memory_ms": 1.0, "serial_after": ["tile"]},
    )
    assert declarations_from_program(KernelProgram(()), {}, minimum_ms=0.5) == (
        {"role": "control", "control_ms": 0.5, "opaque_control_ms": 0.5},
    )
    unavailable = unavailable_breakdown("no_execution", boundary="device_step")
    assert unavailable["exposed_breakdown_ms"] is None
    assert unavailable["exposed_breakdown_pct"] is None
    assert unavailable["exposed_breakdown_basis"]["duration_ms"] is None
    assert unavailable["exposed_breakdown_basis"]["reason"] == "no_execution"


def test_step_summary_counts_declared_fallback_and_incomplete_events():
    completion = Event(1, "ready", Slot.of(6.0))
    declared = Event(2, "declared", Slot.of(4.0))
    fallback = Event(3, "fallback")
    unclassified = Event(4, "compatibility", Slot.of(5.0))
    decision = {"selector": "matmul", "case": 0, "implementation": "tile",
                "coverage": "declared_native", "model_scope": "target"}
    step = ScheduledIteration(
        replica=0, iteration=0, completion=completion, start_ms=2.0,
        mode="decode", valid_tokens=2, padded_tokens=4, graph_bucket=Slot.of(4),
        replay_scope="full", operators=3, device_complete=Event(5, "device", Slot.of(5.0)),
        commits={"a": declared, "b": fallback, "c": unclassified},
        host_results={"a": declared, "b": completion, "c": Event(6, "host", Slot.of(5.5))},
        client_deliveries={"a": Event(7, "delivered", Slot.of(6.0))},
        implementation_selections=(decision, decision),
        declared_commits={"a": declared}, fallback_commits={"b": fallback},
    )
    summary = StepSummary()
    summary.record(step)
    result = summary.to_dict()
    assert result["total"]["duration_ms"] == {"sum": 4.0, "mean": 4.0, "min": 4.0, "max": 4.0}
    assert result["total"]["device_duration_sum_ms"] == 3.0
    assert result["total"]["request_events_completed_at_step_ready"] == {
        "commits": 1, "fallback_completions": 0, "unclassified_commits": 1,
        "merged_commits": 2, "host_results": 1, "client_deliveries": 1,
    }
    assert result["total"]["request_events"]["fallback_completions"] == 1
    assert result["total"]["request_event_windows_ms"] == {
        "first_commit": 4.0, "last_commit": 4.0, "first_delivery": 6.0, "last_delivery": 6.0,
    }
    assert result["groups"][0]["graph_bucket"] == 4
    assert result["implementation_selections"] == [{**decision, "steps": 1, "calls": 2}]


def test_cost_pricing_and_primitive_key_on_logical_and_physical_ops() -> None:
    from mindie_agent.sim.ir.bindings import DTypeCode, ResolvedAbiCapability
    from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
    from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec, MatrixKernelSpec
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
    from mindie_agent.sim.ir.op_contracts import OpPortContract, OpQuantContract, OpShardingContract
    from mindie_agent.sim.ir.op_domain_contracts import TensorLayoutDeclaration
    from mindie_agent.sim.ir.op_execution_contracts import (
        OpExecutionContract,
        OpLoweringContract,
        OpMemoryContract,
    )
    from mindie_agent.sim.ir.physical_plan import (
        HcclCommGroup,
        PhysicalKernelOp,
        PhysicalTensorLayout,
    )
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT
    from mindie_agent.sim.observations.bench_packets import PRIMITIVE_KEY_FIELDS
    from mindie_agent.sim.prediction.network.cost import primitive_key

    parsed = compose_hub_case("qwen3-32b", _SKU, options={
        "tp": 1, "layers": 1, "quant": "bf16", "runtime_stack": "vllm_ascend",
    })
    cost = CostModel(parsed)
    dedup_node = LogicalOpNode(
        op_id="s0.l7.qkv_proj",
        semantic_kind="matmul",
        layer_idx=7,
        role="decode",
        logical_inputs=(TensorSpec("x", (4, 64), DTypeCode.BF16, 512),),
        logical_outputs=(TensorSpec("y", (4, 128), DTypeCode.BF16, 1024),),
        data_deps=(),
        control_deps=(),
        quant_role="matmul",
        quant=OpQuantContract(fixpipe_bytes=Slot.of(256.0)),
        sharding=OpShardingContract(wire_bytes=Slot.of(128.0)),
        ports=OpPortContract(output_layout=Slot.of(TensorLayoutDeclaration(format="ND"))),
        execution=OpExecutionContract(
            memory=OpMemoryContract(mte1_bytes=Slot.of(512.0), cert_hbm_bytes=Slot.of(64.0)),
            lowering=OpLoweringContract(
                implementation=Slot.of("dense_gemm"),
                resource_work=Slot.of(ResourceWorkTerms(
                    aic_flops=(("bf16", 1024.0),),
                    mte1_bytes=512.0,
                    fixpipe_bytes=256.0,
                    hbm_read_bytes=64.0,
                    hccl_bytes=128.0,
                )),
            ),
        ),
        stage=0,
    )
    priced = cost.price(dedup_node, "none")
    assert priced.work["cube"] == pytest.approx(1024.0)
    assert priced.work["mte1"] == pytest.approx(512.0)
    assert priced.work["fixpipe"] == pytest.approx(256.0)
    assert priced.work["hbm"] == pytest.approx(64.0)
    assert priced.work["link"] == pytest.approx(128.0)

    fallback_free_node = LogicalOpNode(
        op_id="s0.l7.mem_only",
        semantic_kind="copy",
        layer_idx=7,
        role="decode",
        logical_inputs=(),
        logical_outputs=(),
        data_deps=(),
        control_deps=(),
        quant_role="copy",
        quant=OpQuantContract(fixpipe_bytes=Slot.of(16.0)),
        sharding=OpShardingContract(wire_bytes=Slot.of(32.0)),
        execution=OpExecutionContract(
            memory=OpMemoryContract(mte1_bytes=Slot.of(48.0), cert_hbm_bytes=Slot.of(64.0)),
        ),
        stage=0,
    )
    fb_priced = cost.price(fallback_free_node, "none")
    assert fb_priced.work == {"mte1": 48.0, "fixpipe": 16.0, "hbm": 64.0, "link": 32.0}

    logical_key = primitive_key(parsed, dedup_node, "none")
    for field in PRIMITIVE_KEY_FIELDS:
        assert f'"{field}":' in logical_key.document
    assert '"layout":"ND"' in logical_key.document

    in_layout = PhysicalTensorLayout("x", (16, 64), (16, 64), "ND", DTypeCode.BF16, 2048, 2048)
    out_layout = PhysicalTensorLayout("y", (16, 32), (16, 32), "ND", DTypeCode.BF16, 1024, 1024)
    mm_abi = ResolvedAbiCapability("gemm_v1", "aclnnMm", True, EMPTY_SLOT, "aclnn", "stack_policy", EMPTY_SLOT, abi_id="gemm_v1")
    mm_phys = PhysicalKernelOp(
        occurrence_key=(0, 0, 0, "s0.l7.qkv_proj"),
        source_logical_ids=("s0.l7.qkv_proj",),
        family="matmul",
        abi_binding=mm_abi,
        inputs=(in_layout,),
        outputs=(out_layout,),
        spec=MatrixKernelSpec(m=16, n=32, k=64),
        workspace_bytes=0,
        hccl_group=EMPTY_SLOT,
        stream_id=0,
        capture_mode="eager",
        data_deps=(),
        control_deps=(),
    )
    mm_work = cost.price(mm_phys, "none").work
    assert mm_work["cube"] == pytest.approx(2.0 * 16 * 32 * 64)
    assert mm_work["hbm"] == pytest.approx(3072.0)
    phys_key = primitive_key(parsed, mm_phys, "none")
    for field in PRIMITIVE_KEY_FIELDS:
        assert f'"{field}":' in phys_key.document

    ar_abi = ResolvedAbiCapability("hccl_ar", "HcclAllReduce", True, EMPTY_SLOT, "hccl", "stack_policy", EMPTY_SLOT, abi_id="hccl_ar")
    ar_g4 = PhysicalKernelOp(
        occurrence_key=(0, 0, 0, "s0.l7.ar"),
        source_logical_ids=("s0.l7.ar",),
        family="allreduce",
        abi_binding=ar_abi,
        inputs=(out_layout,),
        outputs=(out_layout,),
        spec=CollectiveKernelSpec(collective="allreduce", payload_bytes=4096, dtype=DTypeCode.BF16),
        workspace_bytes=0,
        hccl_group=Slot.of(HcclCommGroup("tp4", (0, 1, 2, 3), "HCCS")),
        stream_id=1,
        capture_mode="eager",
        data_deps=(),
        control_deps=(),
    )
    ar_g1 = replace(ar_g4, hccl_group=Slot.of(HcclCommGroup("tp1", (0,), "HCCS")))
    rs_g4 = replace(ar_g4, family="reduce_scatter", spec=CollectiveKernelSpec(collective="reduce_scatter", payload_bytes=4096, dtype=DTypeCode.BF16))
    assert cost.price(ar_g4, "none").work["link"] == pytest.approx(6144.0)
    assert cost.price(ar_g1, "none").work["link"] == pytest.approx(4096.0)
    assert cost.price(rs_g4, "none").work["link"] == pytest.approx(3072.0)


def test_analysis_receipt_row_and_attribution_plan_on_native_ir() -> None:
    from mindie_agent.sim.ir.bindings import (
        DTypeCode,
        ResolvedAbiCapability,
        cached_canonical_sha256,
    )
    from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
    from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
    from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
    from mindie_agent.sim.ir.origin_receipt import EvaluatedKernelReceipt
    from mindie_agent.sim.ir.physical_plan import (
        PhysicalKernelOp,
        PhysicalTensorLayout,
    )
    from mindie_agent.sim.ir.total_values import EMPTY_SLOT
    from mindie_agent.sim.prediction.network.analysis import _receipt_operator_row
    from mindie_agent.sim.prediction.network.attribution import _declared_plan_work

    parsed = compose_hub_case("qwen3-32b", _SKU, options={
        "tp": 1, "layers": 1, "quant": "bf16", "runtime_stack": "vllm_ascend",
    })
    logical_node = LogicalOpNode(
        op_id="s0.l7.qkv_proj",
        semantic_kind="matmul",
        layer_idx=7,
        role="decode",
        logical_inputs=(),
        logical_outputs=(TensorSpec("y", (4, 128), DTypeCode.BF16, 1024),),
        data_deps=(),
        control_deps=(),
        quant_role="matmul",
        execution=OpExecutionContract(
            lowering=OpLoweringContract(
                implementation=Slot.of("dense_gemm"),
                resource_work=Slot.of(ResourceWorkTerms(aic_flops=(("bf16", 2048.0),), hbm_read_bytes=1024.0)),
            ),
        ),
        stage=0,
    )
    out_layout = PhysicalTensorLayout("y", (16, 32), (16, 32), "ND", DTypeCode.BF16, 1024, 1024)
    abi = ResolvedAbiCapability("gemm_v1", "aclnnMm", True, EMPTY_SLOT, "aclnn", "stack_policy", EMPTY_SLOT, abi_id="gemm_v1")
    phys_op = PhysicalKernelOp(
        occurrence_key=(0, 0, 0, "s0.l7.qkv_proj"),
        source_logical_ids=("s0.l7.qkv_proj",),
        family="matmul",
        abi_binding=abi,
        inputs=(),
        outputs=(out_layout,),
        spec=MatrixKernelSpec(m=16, n=32, k=64),
        workspace_bytes=0,
        hccl_group=EMPTY_SLOT,
        stream_id=0,
        capture_mode="eager",
        data_deps=(),
        control_deps=(),
    )
    kernel_receipt = EvaluatedKernelReceipt(
        occurrence_key=(0, 0, 0, "s0.l7.qkv_proj"),
        aclnn_symbol="aclnnMm",
        family="matmul",
        stream_id=0,
        core_type="AIC",
        start_us=0.0,
        duration_us=100.0,
        l_star_us=50.0,
        gap_vs_l_star_us=50.0,
        compute_ops=2048.0,
        hbm_read_bytes=1024,
        hbm_write_bytes=0,
        hbm_total_bytes=1024,
        link_bytes=0,
        mfu=0.5,
        mbu=0.25,
        link_util=0.0,
        bound_type="aic",
        implementation_id="dense_gemm",
    )
    logical_row = _receipt_operator_row(kernel_receipt, logical_node, parsed, "decode", {}, {})
    assert logical_row.layer == 7
    assert logical_row.physical_id == cached_canonical_sha256(logical_node)
    assert logical_row.local_shape == (4, 128)

    phys_row_unscoped = _receipt_operator_row(kernel_receipt, phys_op, parsed, "decode", {}, {})
    assert phys_row_unscoped.layer == 0
    phys_row = _receipt_operator_row(
        kernel_receipt, phys_op, parsed, "decode", {}, {}, layer_idx=logical_node.layer_idx,
    )
    assert phys_row.layer == 7
    assert phys_row.physical_id == phys_op.kernel_sha256
    assert phys_row.local_shape == (16, 32, 64)

    totals = _declared_plan_work({0: (logical_node, phys_op)})
    assert totals["total_flops"] == pytest.approx(2048.0 + 2.0 * 16 * 32 * 64)
    assert totals["total_hbm_bytes"] == pytest.approx(2048.0)

    barrier_node = LogicalOpNode(
        op_id="s0.l0.barrier",
        semantic_kind="barrier",
        layer_idx=0,
        role="decode",
        logical_inputs=(),
        logical_outputs=(),
        data_deps=(),
        control_deps=(),
        quant_role="barrier",
        stage=0,
    )
    cf = evaluate_resource_counterfactual(
        parsed,
        plan={
            "graphs": {0: (barrier_node,)},
            "selection": "ssa_plan",
            "geometry": {"phase": "decode", "tokens": 1, "context": 128, "sequences": 1, "scope": "model"},
        },
        resource="hbm",
        factor=0.5,
        context=128,
        include_capacity=False,
    )
    from collections.abc import Mapping

    plan_meta = cf["plan"]
    assert isinstance(plan_meta, Mapping)
    assert plan_meta["selection"] == "ssa_plan"
    wc = cf["work_conservation"]
    assert isinstance(wc, Mapping)
    assert wc["conserved"] is True
    consistency = cf["evaluation_consistency"]
    assert isinstance(consistency, Mapping)
    assert consistency["same_plan"] is True
