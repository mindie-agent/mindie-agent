# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Behavioral coverage for the typed network prediction boundaries."""

from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.backends import parse_hardware
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.leaf_program import ResourceWorkTerms
from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpLoweringContract
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Metric, Slot
from mindie_agent.sim.prediction.capacity import Memory, MemoryPolicy
from mindie_agent.sim.prediction.network.capacity_window import (
    _vram_max_sequences_per_dp,
    capacity_window,
)
from mindie_agent.sim.prediction.network.metrics import serving_boundaries, summarize
from mindie_agent.sim.prediction.network.peaks import (
    DirectedTransportService,
    analyze_operator_row,
    extract_hardware_peaks,
    occurrence_transport_bound_ms,
    required_speculative_tokens,
    scale_case_hardware,
    step_transport_bound_ms,
)
from mindie_agent.sim.prediction.network.sla import (
    DEFAULT_SLA_SCENARIOS,
    _cohort_hw_signature,
    _distinct_eval_cohorts,
)
from mindie_agent.sim.prediction.network.unmodeled_gate import (
    ONBOARDING_SCHEMA,
    assert_report_supported,
    assert_timing_supported,
    collect_blockers,
)
from mindie_agent.sim.prediction.scheduler.progress import Progress
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.schema.common import UnmodeledCapabilityError
from mindie_agent.sim.schema.model import ModelSpec, RequestSpec, SloSpec, WorkloadSpec
from mindie_agent.sim.schema.parallel import ParallelSpec
from mindie_agent.sim.schema.runtime_contracts import Case, Software
from mindie_agent.sim.schema.step import (
    OperatorSequenceRow,
    OpOccurrence,
    StepEvaluation,
    StepRequest,
)
from tests.sim.hub._fixtures import compose_hub_case, evaluate_hub_step

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier0


def _declared_case(*, dp: int = 1, tp: int = 1, pp: int = 1, ep: int = 1, prompt: int = 4, output: int = 3) -> Case:
    ranks = dp * tp * pp
    machine = parse_hardware({
        "name": "declared-gpu", "architecture": "declared", "num_devices": ranks,
        "device": {"memory_bytes": 1024 ** 3, "compute_peaks": {"bf16": 1e9, "fp32": 1e9},
                   "rates": {"memory": 1e9, "vector": 1e9}, "compute_units": 4},
        "links": [{"name": "fabric", "capacity_bytes_per_ms": 1000,
                   "members": list(range(ranks)), "semantics": "shared"}],
    })
    model = ModelSpec(
        name="geometry", layers=2, hidden_size=32, num_heads=4,
        head_dim=8, intermediate_size=64, vocab_size=128, num_kv_heads=2,
    )
    workload = WorkloadSpec((RequestSpec("r", 0.0, prompt, output),))
    runtime = Software(parallel=ParallelSpec(dp=dp, tp=tp, pp=pp, ep=ep), max_num_batched_tokens=16)
    return parse_case(Case(machine=machine, model=model, workload=workload, runtime=runtime))


def _budget_memory(budget_bytes: int) -> Memory:
    base = _declared_case()
    tuned = replace(
        base,
        runtime=replace(
            base.runtime,
            kv_block_size=1,
            gpu_memory_utilization=1.0,
            memory={"derive_workspace": False},
        ),
    )
    weights = Memory(tuned).weights
    dies = tuple(
        replace(die, memory_bytes=int(weights[index % len(weights)] + budget_bytes))
        for index, die in enumerate(tuned.machine.dies)
    )
    return Memory(replace(tuned, machine=replace(tuned.machine, dies=dies)), MemoryPolicy(derive_workspace=False))


def test_capacity_search_agrees_with_rank_window_admission() -> None:
    memory = _budget_memory(2200)
    sizing = {"context": 4, "tokens_per_seq": 1, "output_budget": 3, "async_scheduling": False}
    windows = [
        capacity_window(memory.case, sequences=batch, **sizing)
        for batch in range(1, memory.case.runtime.max_num_batched_tokens + 1)
    ]
    expected = max(window["sequences"] for window in windows if window["fits"])
    assert 0 < expected < len(windows)
    assert _vram_max_sequences_per_dp(memory.case, **sizing) == expected
    for window in windows:
        rank, = window["stage_rank"]
        assert rank["peak_kv_bytes"] == window["peak_bytes"]
        assert rank["headroom_bytes"] == pytest.approx(rank["supply_bytes"] - rank["peak_kv_bytes"])
        assert window["fits"] == (rank["headroom_bytes"] >= 0)


def test_hardware_scales_and_serialized_operator_work() -> None:
    parsed = _declared_case(tp=2)
    base = extract_hardware_peaks(parsed)
    scaled_case = scale_case_hardware(parsed, hbm_bw_scale=2.0, vector_ops_scale=3.0, link_bw_scale=2.0)
    scaled = extract_hardware_peaks(scaled_case)
    assert scaled["hbm_peak_bytes_per_s"] == 2 * base["hbm_peak_bytes_per_s"]
    assert scaled["vector_peak_ops_per_s"] == 3 * base["vector_peak_ops_per_s"]
    assert scaled["link_peak_bytes_per_s"] == 2 * base["link_peak_bytes_per_s"]
    assert scaled["compute_peaks"] == base["compute_peaks"]

    shape = (4,)
    op_node = LogicalOpNode(
        op_id="v", semantic_kind="vector", layer_idx=0, role="decode",
        logical_inputs=(), logical_outputs=(TensorSpec("output", shape, DTypeCode.BF16, 8),),
        data_deps=(), control_deps=(), quant_role="vector",
        execution=OpExecutionContract(lowering=OpLoweringContract(
            resource_work=Slot.of(ResourceWorkTerms(aiv_ops=3_000_000.0)),
        )),
    )
    row = analyze_operator_row(
        {
            "operator": {
                "op_id": op_node.op_id, "family": "vector", "phase": "decode", "stage": 0, "layer": 0,
                "local_shape": shape, "vector_ops": 3_000_000.0, "dtype": "bf16",
            },
            "duration_ms": 2.0,
        },
        scaled_case,
        peaks=scaled,
    )
    assert row["op_id"] == op_node.op_id
    assert row["local_shape"] == shape
    assert row["t_vec_ideal_ms"] == pytest.approx(1.0)
    assert row["vec_mfu"] == pytest.approx(0.5)
    assert DirectedTransportService(EMPTY_SLOT).bound_ms(op_node, 0) == EMPTY_SLOT
    assert required_speculative_tokens(parsed, tokens_per_seq=None, emitted_tokens_per_seq=None) == (1, 1.0)


def test_transport_receipt_deduplicates_shared_source_views() -> None:
    link = "port:fabric:tx:0"
    receipt = {
        "invocation_id": "collective-1",
        "total_wire_bytes": 1000.0,
        "resources": {link: {"wire_bytes": 1000.0, "physical_capacity_bytes_per_ms": 500.0}},
        "source_resource_demands": [
            {"source_rank": 0, "resource": link, "wire_bytes": 1000.0,
             "physical_capacity_bytes_per_ms": 500.0},
        ],
    }
    assert occurrence_transport_bound_ms({"receipt": receipt}) == (2.0, 1000.0, link, {link: 2.0})

    first = OpOccurrence.from_rank_key((0, 0, 0, "allreduce"))
    second = OpOccurrence.from_rank_key((0, 0, 1, "allreduce"))
    event = Metric.unobserved()
    head = OperatorSequenceRow(
        first, 0, "allreduce", "", (), "main", (4,), "bf16", (), event, event, event,
        transport_obligations=Slot.of(receipt),
    )
    tail = replace(head, occurrence=second, ordinal=1, predecessors=(first,))
    step = StepEvaluation(
        "transport", StepRequest("decode", 1, 4, 1, "body", admission_mode=_PROBE), "mainline", 4.0, (head, tail), (),
    )
    bound = step_transport_bound_ms(step)
    assert bound["occurrence_bounds_ms"] == {first: 2.0, second: 2.0}
    assert bound["resource_service_ms"] == {link: 2.0}
    assert bound["bound_ms"] == bound["dep_path_ms"] == 4.0


def test_sla_report_preserves_capacity_and_baseline_metrics() -> None:
    parsed = compose_hub_case("qwen3-32b", "a3", options={
        "admission_mode": _PROBE,
        "layers": 1, "tp": 1, "prompt_tokens": 16, "output_tokens": 2,
    })
    assert _distinct_eval_cohorts(parsed) == ((0,),)
    scaled = scale_case_hardware(parsed, hbm_bw_scale=2.0)
    assert _cohort_hw_signature(parsed, (0,)) != _cohort_hw_signature(scaled, (0,))
    report = CanonicalOriginSpine.solve_sla_sizing(
        parsed, admission_mode=_PROBE, sla_ms=100.0, context=16, max_sequences_per_dp=1, output_budget=2,
        scenarios=DEFAULT_SLA_SCENARIOS[:1], fast_span_probes=False,
        evaluate_step=lambda c, req: evaluate_hub_step(c, req).evaluated_origin,
    )
    baseline, = report["scenarios"]
    assert baseline["scenario_id"] == "baseline"
    assert baseline["b_sla"] == baseline["b_feasible"] == 1
    assert baseline["tps_gain_vs_baseline"] == 1.0
    assert baseline["capacity_window"]["fits"] is True
    assert baseline["search"]["certified_optimal"] is True


def test_serving_boundary_metrics_exempt_missing_one_token_intervals() -> None:
    single = Progress(
        RequestSpec("single", 0.0, 4, 1), generated=1,
        first_token_ms=2.0, last_token_ms=2.0, finish_ms=2.0,
    )
    unserved = Progress(RequestSpec("unserved", 1.0, 4, 2))
    single.host_result.record(1, 3.0)
    single.client_delivery.record(1, 5.0)

    slo = SloSpec(ttft_ms=Slot.of(4.0), tpot_ms=Slot.of(1.0), itl_ms=Slot.of(1.0))
    rows, reports = serving_boundaries([single, unserved], slo, host_results=True, client_delivery=True)
    assert reports["device_token_commit"]["slo"]["passing_fraction"] == 0.5
    assert reports["host_result_ready"]["slo"]["passing_requests"] == 1
    assert reports["client_delivery"]["slo"]["failures"]["single"] == ["ttft_ms"]
    assert rows[0]["boundaries"]["host_result_ready"]["ttft_ms"] == 3.0
    assert summarize(rows, slo, now_ms=10.0)["output_tps"] == 100.0


def test_unmodeled_report_and_declaration_publish_same_onboarding_schema() -> None:
    declaration = {"layer_plans": [{"index": 2, "architecture": "example_core", "attention": "projection_only"}]}
    op = {
        "op_id": "attention:2", "layer": 2, "family": "attention", "recipe": "unmodeled_attention_core",
        "metadata": [("architecture", "example_core"), ("attention_kind", "projection_only")],
    }
    blocker, = collect_blockers(declaration, (op,))
    assert blocker["op_ids"] == ("attention:2",)
    assert blocker["recipes"] == ("unmodeled_attention_core",)
    with pytest.raises(UnmodeledCapabilityError) as declared:
        assert_timing_supported(declaration, (op,), entry="solve_sla_sizing")
    with pytest.raises(UnmodeledCapabilityError) as reported:
        assert_report_supported({"timeline": [{"operator": op}]}, entry="operator_costs")

    hint = declared.value.onboarding_hint
    assert hint == reported.value.onboarding_hint
    assert hint["schema"] == ONBOARDING_SCHEMA
    assert hint["observed_abi_summary"]["op_ids"] == ["attention:2"]
    assert_timing_supported({"layer_plans": [{"index": 0, "attention": "gqa"}]}, entry="predict")


def test_peaks_transport_accepts_native_logical_and_physical_kernels() -> None:
    from mindie_agent.sim.ir.bindings import DTypeCode, ResolvedAbiCapability
    from mindie_agent.sim.ir.domain_types import AxisName, OpFamilyId
    from mindie_agent.sim.ir.leaf_specs import CollectiveKernelSpec
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode, TensorSpec
    from mindie_agent.sim.ir.op_contracts import OpShardingContract
    from mindie_agent.sim.ir.physical_plan import (
        HcclCommGroup,
        PhysicalKernelOp,
        PhysicalTensorLayout,
    )
    from mindie_agent.sim.prediction.collectives.topology import Topology
    from mindie_agent.sim.prediction.network.peaks import _logical_node_from_input

    parsed = compose_hub_case("qwen3-32b", "a3", options={"tp": 2, "layers": 1, "quant": "bf16"})
    topo = Topology(parsed.machine, parsed.runtime.parallel)
    logical_op = LogicalOpNode(
        op_id="s0.l3.tp_ar",
        semantic_kind="allreduce",
        layer_idx=3,
        role="decode",
        logical_inputs=(),
        logical_outputs=(TensorSpec("out", (4, 512), DTypeCode.BF16, 4096),),
        data_deps=(),
        control_deps=(),
        quant_role="collective",
        sharding=OpShardingContract(
            group_axis=Slot.of(AxisName("tp")),
            comm_axis=Slot.of(AxisName("tp")),
            collective=Slot.of("allreduce"),
            group_ranks=(0, 1),
            comm_group_size=Slot.of(2),
            wire_bytes=Slot.of(4096.0),
        ),
        stage=0,
    )
    logical_occ = occurrence_transport_bound_ms(parsed=parsed, op=logical_op, replica=0)
    assert logical_occ is not None
    assert logical_occ[0] > 0.0
    assert logical_occ[1] == pytest.approx(8192.0)

    service = DirectedTransportService(Slot.of(topo))
    logical_bound = service.bound_ms(logical_op, 0)
    assert logical_bound.present
    assert logical_bound.value == pytest.approx(logical_occ[0])

    out_layout = PhysicalTensorLayout("out", (4, 512), (4, 512), "ND", DTypeCode.BF16, 4096, 4096)
    abi = ResolvedAbiCapability("hccl_ar", "HcclAllReduce", True, EMPTY_SLOT, "hccl", "stack_policy", EMPTY_SLOT)
    phys_op = PhysicalKernelOp(
        occurrence_key=(0, 0, 0, "s0.l3.tp_ar"),
        source_logical_ids=("s0.l3.tp_ar",),
        family="allreduce",
        abi_binding=abi,
        inputs=(out_layout,),
        outputs=(out_layout,),
        spec=CollectiveKernelSpec(collective="allreduce", comm_axis="tp", payload_bytes=4096, dtype=DTypeCode.BF16),
        workspace_bytes=0,
        hccl_group=Slot.of(HcclCommGroup("tp0", (0, 1), "HCCS")),
        stream_id=1,
        capture_mode="eager",
        data_deps=(),
        control_deps=(),
    )
    phys_bound = service.bound_ms(phys_op, 0)
    assert phys_bound.present
    assert phys_bound.value == pytest.approx(logical_bound.value)

    unknown_wire = _logical_node_from_input({
        "op_id": "s0.l0.ext",
        "family": "unknown_custom_transport",
        "dtype": "",
        "local_shape": [4, 16],
        "link_bytes": 512.0,
    })
    assert unknown_wire is not None
    assert unknown_wire.semantic_kind == "custom"
    assert unknown_wire.execution.lowering.semantic_family == Slot.of(OpFamilyId("unknown_custom_transport"))
    assert unknown_wire.logical_outputs == ()


def test_unmodeled_gate_accepts_native_logical_and_physical_kernels() -> None:
    from mindie_agent.sim.ir.bindings import DTypeCode, ResolvedAbiCapability
    from mindie_agent.sim.ir.leaf_specs import MatrixKernelSpec
    from mindie_agent.sim.ir.logical_graph import LogicalOpNode
    from mindie_agent.sim.ir.op_execution_contracts import OpExecutionContract, OpRuntimeContract
    from mindie_agent.sim.ir.physical_plan import (
        PhysicalKernelOp,
        PhysicalTensorLayout,
    )
    from mindie_agent.sim.prediction.network.unmodeled_gate import op_blocks_timing

    unmodeled_node = LogicalOpNode(
        op_id="s0.l4.novel_attn",
        semantic_kind="attention",
        layer_idx=4,
        role="decode",
        logical_inputs=(),
        logical_outputs=(),
        data_deps=(),
        control_deps=(),
        quant_role="attention",
        execution=OpExecutionContract(runtime=OpRuntimeContract(unmodeled_component=Slot.of("novel_core"))),
        stage=0,
    )
    assert op_blocks_timing(unmodeled_node) is True
    blocker, = collect_blockers(None, (unmodeled_node,))
    assert blocker["layer_index"] == 4
    assert blocker["architecture"] == "novel_core"
    assert blocker["recipes"] == ()
    assert blocker["op_ids"] == ("s0.l4.novel_attn",)
    with pytest.raises(UnmodeledCapabilityError):
        assert_timing_supported(None, (unmodeled_node,), entry="predict")

    layout = PhysicalTensorLayout("y", (4, 8), (4, 8), "ND", DTypeCode.BF16, 64, 64)
    abi = ResolvedAbiCapability("gemm", "aclnnMm", True, EMPTY_SLOT, "aclnn", "stack_policy", EMPTY_SLOT)
    phys_op = PhysicalKernelOp(
        occurrence_key=(0, 0, 0, "s0.l4.mm"),
        source_logical_ids=("s0.l4.mm",),
        family="matmul",
        abi_binding=abi,
        inputs=(layout,),
        outputs=(layout,),
        spec=MatrixKernelSpec(m=4, n=8, k=8),
        workspace_bytes=0,
        hccl_group=EMPTY_SLOT,
        stream_id=0,
        capture_mode="eager",
        data_deps=(),
        control_deps=(),
    )
    assert op_blocks_timing(phys_op) is False
    assert collect_blockers(None, (phys_op,)) == ()


def test_network_b4_ast_ratchets_lock_sla_peaks_and_no_semantic_projection() -> None:
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[3] / "mindie_agent" / "sim" / "prediction" / "network"
    for mod in ("analysis.py", "attribution.py", "cost.py", "peaks.py", "sla.py", "unmodeled_gate.py"):
        tree = ast.parse((root / mod).read_text(encoding="utf-8"))
        attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        assert "semantic_projection" not in attrs
    sla_src = (root / "sla.py").read_text(encoding="utf-8")
    assert "TEMP_B4_BRIDGE" not in sla_src

    peaks_tree = ast.parse((root / "peaks.py").read_text(encoding="utf-8"))
    peaks_defs = {node.name for node in ast.walk(peaks_tree) if isinstance(node, ast.FunctionDef)}
    peaks_kw = {node.arg for node in ast.walk(peaks_tree) if isinstance(node, ast.keyword)}
    assert "_op_spec_from_mapping" not in peaks_defs
    assert "recipe" not in peaks_kw
