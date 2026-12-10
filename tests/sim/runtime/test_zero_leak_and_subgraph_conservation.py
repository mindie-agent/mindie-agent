# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""CE-E6 feature isolation and independent subgraph demand witnesses."""

from collections import defaultdict
from collections.abc import Callable, Iterator
from dataclasses import replace
from statistics import median
from time import perf_counter_ns

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.compose import compose_case
from mindie_agent.sim.hub.evaluator import PeriodicLeafLowering, evaluate_plan, map_leaf_stages
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import BufferName, PortName, ResolvedHardwareEnv
from mindie_agent.sim.ir.leaf_program import LeafStageSpec
from mindie_agent.sim.ir.op_extended_contracts import (
    RegionAddressRun,
    RegionTensorObligation,
    WeightByteRange,
)
from mindie_agent.sim.ir.origin_receipt import EvaluatedOriginReceipt
from mindie_agent.sim.ir.physical_plan import PhysicalKernelOp, PhysicalKernelPlan
from mindie_agent.sim.ir.subgraph_conservation import verify_declared_work_and_scale_conservation
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, JsonObject, Slot
from mindie_agent.sim.optimization.fusion_witness import (
    validate_linear_attn_wy_and_state_equivalence,
)
from mindie_agent.sim.prediction.runtime.leaf_lowering import LoweredLeafProgram
from mindie_agent.sim.prediction.runtime.memory_physics import AddressRun
from mindie_agent.sim.prediction.structure import parse_case
from mindie_agent.sim.public import sdk
from mindie_agent.sim.rewrite.dual_cert import _region_obligation
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.datapath import datapath_for_die
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.stacks.vllm_ascend.profiles import sync_moe_route_on_runtime

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_DECODE = StepRequest("decode", 1, 128, 1, scope="model", admission_mode=_PROBE)
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_MSO = "multistream_overlap_shared_expert"
_MSO_FEATURE = "shared_expert_multistream_overlap"
_SHARED_STREAMS = {"shared_stream", "compute_shared_expert"}
_VALIDATION_BUDGET_PERCENT = 1.0
_CONSERVATION_BUDGET_PERCENT = 0.1
_TIMING_PAIRS = 3


def _compile(spine: CanonicalOriginSpine, request: StepRequest = _DECODE) -> PhysicalKernelPlan:
    invocation = spine.resolve_invocation(request)
    return spine.compile_physical_plan(invocation.program, invocation)


def _kernels(plan: PhysicalKernelPlan) -> Iterator[PhysicalKernelOp]:
    return (kernel for _, kernels in plan.kernels_by_rank for kernel in kernels)


def _with_kernel(plan: PhysicalKernelPlan, mutated: PhysicalKernelOp) -> PhysicalKernelPlan:
    return replace(plan, kernels_by_rank=tuple(
        (rank, tuple(mutated if kernel.occurrence_key == mutated.occurrence_key else kernel for kernel in kernels))
        for rank, kernels in plan.kernels_by_rank
    ))


def _evaluate(spine: CanonicalOriginSpine, plan: PhysicalKernelPlan) -> EvaluatedOriginReceipt:
    return evaluate_plan(plan, "model", registry=spine.leaf_registry, lower=spine.lower_kernel)


def _step_metrics(receipt: EvaluatedOriginReceipt) -> tuple[int, int, int]:
    return (
        receipt.summary.step_span_ns,
        sum(kernel.link_bytes for kernel in receipt.kernels),
        sum(kernel.hbm_total_bytes for kernel in receipt.kernels),
    )


@pytest.mark.case_timeout(90)
def test_witness_one_legacy_metadata_cannot_enable_shared_expert_overlap(
    capsys: pytest.CaptureFixture[str],
) -> None:
    baseline = sdk.compose_case("kimi-k3", _A3, options={
        "layers": 24, "quant": "bf16", "tp": 2, "dp": 1, "ep": 2,
        _MSO: False, "admission_mode": _PROBE,
    })
    case = parse_case(compose_case(
        "kimi-k3", _A3, layers=24, quant="bf16", tp=2, dp=1, ep=2,
        multistream_overlap_shared_expert=False, admission_mode=_PROBE,
    ))
    wire = case.runtime.to_dict()
    assert wire[_MSO] is False
    metadata = wire["metadata"]
    assert isinstance(metadata, dict)
    assert metadata[_MSO] is False
    spine = metadata["single_spine"]
    assert isinstance(spine, dict)
    contract_inputs = spine["contract_inputs"]
    assert isinstance(contract_inputs, dict)
    requested = contract_inputs["requested_options"]
    assert isinstance(requested, dict)
    assert requested[_MSO] is False
    previous_route = metadata["moe_route"]
    assert isinstance(previous_route, dict)
    previous_route["requested_multistream_overlap_shared_expert"] = True
    aliases: JsonObject = {"overlap_shared_expert": True, "enable_shared_expert_overlap": True}
    metadata.update(aliases)
    metadata[_MSO] = True
    route = sync_moe_route_on_runtime(wire, arch="a3", model_spec=case.model, tp=2)
    assert route["requested_multistream_overlap_shared_expert"] is False
    assert route["effective_multistream_overlap_shared_expert"] is False
    assert wire[_MSO] is False
    synced_metadata = wire["metadata"]
    assert isinstance(synced_metadata, dict)
    assert synced_metadata[_MSO] is False
    poisoned = replace(case, runtime=replace(case.runtime, metadata=tuple({**synced_metadata, **aliases}.items())))

    def evaluate(case: Case) -> EvaluatedOriginReceipt:
        assert case.model.layers == 24
        evaluator = CanonicalOriginSpine(case)
        invocation = evaluator.resolve_invocation(_DECODE)
        plan = evaluator.compile_physical_plan(invocation.program, invocation)
        assert not plan.feature_plan.value.moe.multistream_overlap_shared_expert
        assert all(op.stream not in _SHARED_STREAMS for ops in invocation.graphs.values() for op in ops)
        assert all(
            not kernel.stream_overlap.present or kernel.stream_overlap.value.stream_domain not in _SHARED_STREAMS
            for kernel in _kernels(plan)
        )
        receipt = evaluate_plan(
            plan, "model", registry=evaluator.leaf_registry,
            lower=PeriodicLeafLowering(evaluator.lower_kernel, evaluator.leaf_registry),
        )
        assert receipt.subgraph_conservation.value.is_clean is True
        return receipt

    clean, stale = evaluate(baseline), evaluate(poisoned)
    delta = tuple(
        poisoned_metric - clean_metric
        for poisoned_metric, clean_metric in zip(
            _step_metrics(stale), _step_metrics(clean), strict=True,
        )
    )
    assert delta == (0, 0, 0)
    with capsys.disabled():
        print(f"CE-E6(a) Δstep_span_ns, Δlink_bytes, Δhbm_bytes = {delta}")


def test_deepseek_profile_enables_overlap_in_both_feature_plan_and_execution() -> None:
    case = sdk.compose_case("deepseek-v3.2", _A3, options={
        "layers": 4, "quant": "bf16", "tp": 2, "ep": 2, "admission_mode": _PROBE,
    })
    assert case.runtime.multistream_overlap_shared_expert is True
    spine = CanonicalOriginSpine(case)
    plan = _compile(spine)
    assert plan.feature_plan.value.moe.multistream_overlap_shared_expert is True
    receipt = _evaluate(spine, plan)
    assert receipt.subgraph_conservation.value.is_clean is True
    assert any(
        row.feature_id == _MSO_FEATURE and row.executed for row in receipt.feature_receipt.value.entries
    )


@pytest.fixture(scope="module")
def quantized_step() -> tuple[CanonicalOriginSpine, PhysicalKernelPlan]:
    case = sdk.compose_case("kimi-k3", _A5, options={
        "layers": 2, "quant": "W4A8_MXFP", "tp": 2, "ep": 2,
        _MSO: False, "admission_mode": _PROBE,
    })
    spine = CanonicalOriginSpine(case)
    plan = _compile(spine)
    plan.validate_executable_abis()
    assert _evaluate(spine, plan).subgraph_conservation.value.is_clean is True
    return spine, plan


def test_evaluator_rejects_unfiltered_disabled_feature_lineage(
    quantized_step: tuple[CanonicalOriginSpine, PhysicalKernelPlan],
) -> None:
    spine, plan = quantized_step
    assert _MSO_FEATURE in plan.feature_plan.value.disabled_feature_ids
    kernel = next(_kernels(plan))
    mutated = replace(kernel, feature_lineage_ids=(*kernel.feature_lineage_ids, _MSO))
    with pytest.raises(ModelingError, match=rf"^disabled_feature_leak:{_MSO_FEATURE}:"):
        _evaluate(spine, _with_kernel(plan, mutated))


def test_w8a8_fixpipe_epilogue_and_required_vector_work() -> None:
    spine = CanonicalOriginSpine(sdk.compose_case("qwen3-8b", _A3, options={
        "layers": 1, "quant": "w8a8", "admission_mode": _PROBE,
    }))
    plan = _compile(spine)
    qkv = next(kernel for kernel in _kernels(plan) if kernel.family == "qkv_projection")
    norm = next(kernel for kernel in _kernels(plan) if kernel.family == "rmsnorm")
    work = spine.lower_kernel(qkv, plan.hardware_env).source.total_work
    assert qkv.declared_work.total_aiv_ops > 0 and work.total_aiv_ops == 0 and work.fixpipe_bytes > 0
    assert _evaluate(spine, plan).subgraph_conservation.value.is_clean

    def lower(kernel: PhysicalKernelOp, hardware: ResolvedHardwareEnv) -> LoweredLeafProgram:
        leaf = spine.lower_kernel(kernel, hardware)
        if kernel.occurrence_key == norm.occurrence_key:
            work = replace(leaf.source.total_work, aiv_ops=0, aiv_ops_by_dtype=())
            return replace(leaf, source=replace(leaf.source, total_work=work))
        return leaf

    with pytest.raises(ModelingError, match="^subgraph_conservation_violation:zero_leaf_aiv_ops:"):
        evaluate_plan(plan, "model", registry=spine.leaf_registry, lower=lower)


def test_decode_capture_evidence_respects_the_resolved_mode() -> None:
    feature = "aclgraph_decode_capture"
    for mode in ("decode_only_graph_capture", "piecewise", "none"):
        spine = CanonicalOriginSpine(sdk.compose_case("qwen3-8b", _A5, options={
            "layers": 1, "graph_capture_mode": mode, "admission_mode": _PROBE,
        }))
        plan = _compile(spine)
        receipt = _evaluate(spine, plan)
        evidence = next(item for item in receipt.feature_receipt.value.entries if item.feature_id == feature)
        assert evidence.executed == (mode != "none")
        if mode == "none":
            kernel = next(_kernels(plan))
            changed = replace(kernel, feature_lineage_ids=(*kernel.feature_lineage_ids, feature))
            with pytest.raises(ModelingError, match=f"^disabled_feature_leak:{feature}:"):
                _evaluate(spine, _with_kernel(plan, changed))


def test_leaf_scale_supply_excludes_unrelated_payload_traffic() -> None:
    spine = CanonicalOriginSpine(sdk.compose_case("kimi-k3", _A5, options={
        "layers": 2, "dp": 2, "tp": 1, "ep": 2, "quant": "W4A8_MXFP", "admission_mode": _PROBE,
    }))
    plan = _compile(spine, replace(_DECODE, sequences=(1, 1)))
    projection = next(kernel for kernel in _kernels(plan)
                      if kernel.occurrence_key[0] == 1 and kernel.family == "gate_up_projection")
    assert projection.implicit_weight_scale_bytes > 0
    assert _evaluate(spine, plan).subgraph_conservation.value.is_clean

    def erase_scales(stage: LeafStageSpec) -> LeafStageSpec:
        return replace(stage, hbm_accesses=tuple(
            access for access in stage.hbm_accesses if access.operand_port.entries != (PortName("scale_b"),)
        ))

    def lower(kernel: PhysicalKernelOp, hardware: ResolvedHardwareEnv) -> LoweredLeafProgram:
        leaf = spine.lower_kernel(kernel, hardware)
        if kernel.occurrence_key == projection.occurrence_key:
            assert leaf.source.useful_flops.value
            return replace(leaf, source=map_leaf_stages(leaf.source, erase_scales))
        return leaf

    with pytest.raises(ModelingError, match=r"^subgraph_conservation_violation:insufficient_leaf_scale_traffic:\(1,"):
        evaluate_plan(plan, "model", registry=spine.leaf_registry, lower=lower)


def test_ce_e6b_direct_abi_validation_intercepts_erased_work_and_scale(
    quantized_step: tuple[CanonicalOriginSpine, PhysicalKernelPlan],
) -> None:
    _, plan = quantized_step
    with pytest.raises(ModelingError, match="^subgraph_demand_commitment_mismatch$"):
        replace(plan, subgraph_demand=EMPTY_SLOT).validate_executable_abis()
    demands = {
        (entry.replica, entry.pp_stage, entry.die, entry.source_id, entry.semantic_role): entry
        for entry in plan.subgraph_demand.value.entries
    }
    kernel = next(
        kernel for kernel in _kernels(plan)
        if kernel.declared_work.total_aic_flops > 0
        and (entry := demands.get((*kernel.subgraph_source_key, f"{kernel.occurrence_key[-1]}:compute"))) is not None
        and entry.required_aic_flops > 0
    )
    zero_work = replace(kernel, declared_work=replace(kernel.declared_work, aic_flops=()))
    with pytest.raises(ModelingError, match="^subgraph_conservation_violation:zero_declared_aic_flops:"):
        _with_kernel(plan, zero_work).validate_executable_abis()

    kernel, direction, index = next(
        (kernel, direction, index)
        for kernel in _kernels(plan)
        for direction, ports in (("input", kernel.input_ports), ("output", kernel.output_ports))
        for index, port in enumerate(ports)
        if port.scale_dtype == "fp8_e8m0" and port.scale_bytes > 0
    )
    ports = kernel.input_ports if direction == "input" else kernel.output_ports
    port = ports[index]
    role = f"{kernel.occurrence_key[-1]}:{direction}:{index}:{port.port_name}"
    assert demands[(*kernel.subgraph_source_key, role)].required_scale_bytes > 0
    changed_ports = (*ports[:index], replace(port, scales=replace(port.scales, byte_count=0)), *ports[index + 1:])
    zero_scale = (
        replace(kernel, input_ports=changed_ports) if direction == "input"
        else replace(kernel, output_ports=changed_ports)
    )
    with pytest.raises(ModelingError, match="^subgraph_conservation_violation:zero_or_underdeclared_scale_bytes:"):
        _with_kernel(plan, zero_scale).validate_executable_abis()
    ungrouped = replace(port, scales=replace(port.scales, shape=(), group_size=0, byte_count=0))
    ungrouped_ports = (*ports[:index], ungrouped, *ports[index + 1:])
    undeclared_group = (
        replace(kernel, input_ports=ungrouped_ports) if direction == "input"
        else replace(kernel, output_ports=ungrouped_ports)
    )
    with pytest.raises(ModelingError, match="^subgraph_conservation_violation:zero_or_underdeclared_scale_bytes:"):
        undeclared_group.validate_subgraph_declarations()


@pytest.fixture(scope="module")
def bf16_replicas() -> tuple[Case, CanonicalOriginSpine, StepRequest, PhysicalKernelPlan]:
    case = sdk.compose_case("kimi-k3", _A5, options={
        "layers": 2, "quant": "bf16", "dp": 2, "tp": 1, "ep": 2,
        _MSO: False, "admission_mode": _PROBE,
    })
    request = replace(_DECODE, sequences=(1, 1))
    spine = CanonicalOriginSpine(case)
    return case, spine, request, _compile(spine, request)


def test_bf16_zero_scale_passes_with_positive_compute_demand(
    bf16_replicas: tuple[Case, CanonicalOriginSpine, StepRequest, PhysicalKernelPlan],
) -> None:
    _, spine, _, plan = bf16_replicas
    entries = plan.subgraph_demand.value.entries
    assert any(entry.has_positive_work_demand for entry in entries)
    assert all(not entry.has_positive_scale_demand for entry in entries)
    assert any(port.dtype == "bf16" and port.scale_bytes == 0 for kernel in _kernels(plan) for port in kernel.input_ports)
    plan.validate_executable_abis()
    assert _evaluate(spine, plan).subgraph_conservation.value.is_clean is True


def test_evaluator_checks_nonfirst_replica_leaf_supply_with_shared_abi(
    bf16_replicas: tuple[Case, CanonicalOriginSpine, StepRequest, PhysicalKernelPlan],
) -> None:
    _, spine, _, plan = bf16_replicas
    first = {kernel.occurrence_key[-1]: kernel for kernel in _kernels(plan) if kernel.occurrence_key[0] == 0}
    assert {kernel.occurrence_key[0] for kernel in _kernels(plan)} == {0, 1}
    second = next(
        kernel for kernel in _kernels(plan)
        if kernel.occurrence_key[0] == 1 and kernel.declared_work.total_aic_flops > 0
        and kernel.occurrence_key[-1] in first and kernel.abi_binding is first[kernel.occurrence_key[-1]].abi_binding
    )
    first_key = first[second.occurrence_key[-1]].occurrence_key
    checked_first = False

    def lower(kernel: PhysicalKernelOp, hardware: ResolvedHardwareEnv) -> LoweredLeafProgram:
        nonlocal checked_first
        leaf = spine.lower_kernel(kernel, hardware)
        if kernel.occurrence_key == first_key:
            assert leaf.source.total_work.total_aic_flops > 0
            checked_first = True
        if kernel.occurrence_key == second.occurrence_key:
            assert checked_first and leaf.source.total_work.total_aic_flops > 0
            assert sum(flops for _, flops in leaf.source.useful_flops.value) > 0
            erased = map_leaf_stages(leaf.source, lambda stage: replace(stage, work=replace(stage.work, aic_flops=())))
            return replace(leaf, source=replace(erased, total_work=replace(erased.total_work, aic_flops=())))
        return leaf

    with pytest.raises(ModelingError, match=r"^subgraph_conservation_violation:zero_leaf_aic_flops:\(1,"):
        evaluate_plan(plan, "model", registry=spine.leaf_registry, lower=lower)


def test_wy_fusion_rejects_missing_or_short_transform_work(
    bf16_replicas: tuple[Case, CanonicalOriginSpine, StepRequest, PhysicalKernelPlan],
) -> None:
    case, _, _, _ = bf16_replicas
    datapath = datapath_for_die(case.machine.dies[0])
    for accounted in (0, 1):
        result = validate_linear_attn_wy_and_state_equivalence(
            operation="gdn_prefill", lengths=(4,), hq=1, hk=1, hv=1, dk=64, dv=64, chunk_tokens=4,
            datapath=datapath, wy_transform_flops_accounted=accounted,
        )
        assert result.strict_lower_pairs == 6
        assert result.passed is False
        assert result.reason == "linear_attn_wy_transform_omitted"


def test_dual_cert_preserves_l0_obligation_ranges_and_strides() -> None:
    obligation = RegionTensorObligation(
        die=1, allocation_id=BufferName("layer_boundary"), tensor_version=2,
        ranges=(WeightByteRange(0, 128),),
        address_runs=(RegionAddressRun(base_byte=256, stride_bytes=128, rows=3, row_bytes=64),),
        initial_residency=Slot.of("l2_warm"), required_final_visibility=Slot.of("host"),
    )
    normalized = _region_obligation(obligation)
    assert (normalized.die, normalized.allocation_id, normalized.tensor_version) == (1, "layer_boundary", 2)
    assert normalized.ranges == ((0, 128),)
    assert normalized.address_runs == (AddressRun(base_byte=256, stride_bytes=128, rows=3, row_bytes=64),)
    assert normalized.initial_residency == "l2_warm"
    assert normalized.required_final_visibility == "host"


def test_alternating_conservation_overhead(
    capsys: pytest.CaptureFixture[str],
) -> None:
    case = sdk.compose_case("qwen3-8b", _A5, options={
        "layers": 1, "quant": "bf16", "tp": 1, "admission_mode": _PROBE,
    })
    plan = _compile(CanonicalOriginSpine(case))
    aic: dict[tuple[int, int, int, str], int] = defaultdict(int)
    aiv: dict[tuple[int, int, int, str], int] = defaultdict(int)
    for kernel in _kernels(plan):
        aic[kernel.subgraph_source_key] += round(kernel.declared_work.total_aic_flops)
        aiv[kernel.subgraph_source_key] += round(kernel.declared_work.total_aiv_ops)

    def verify() -> None:
        assert verify_declared_work_and_scale_conservation(plan.subgraph_demand.value, aic, aiv, {}).is_clean

    def compile_and_evaluate() -> None:
        spine = CanonicalOriginSpine(case)
        assert _evaluate(spine, _compile(spine)).subgraph_conservation.value.is_clean

    def elapsed(operation: Callable[[], None]) -> int:
        start = perf_counter_ns()
        operation()
        return perf_counter_ns() - start

    operations = (plan.validate_executable_abis, verify, compile_and_evaluate)
    latencies: dict[Callable[[], None], list[int]] = {operation: [] for operation in operations}
    for sample in range(_TIMING_PAIRS):
        for operation in (operations if sample % 2 == 0 else reversed(operations)):
            latencies[operation].append(elapsed(operation))
    cold_ns = median(latencies[compile_and_evaluate])
    validation_percent = 100 * median(latencies[operations[0]]) / cold_ns
    conservation_percent = 100 * median(latencies[verify]) / cold_ns
    with capsys.disabled():
        print(f"CE-E6 overhead: {validation_percent:.4f}% ABI validation, {conservation_percent:.4f}% demand vs supply")
    assert validation_percent < _VALIDATION_BUDGET_PERCENT
    assert conservation_percent < _CONSERVATION_BUDGET_PERCENT
