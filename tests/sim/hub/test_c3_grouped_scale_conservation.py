# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Check grouped activation planes across capture padding and sealed SK members."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import (
    SimulationAdmissionMode,
    StackReleasePin,
)
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.hub.evaluator import (
    _claim_dispatch_output_scales,
    _superkernel_grouped_inputs,
    evaluate_physical_plan,
)
from mindie_agent.sim.hub.lowering.seal import SealedSuperKernelProgram
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import ModelingError
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.modeling.report_builder import record_plan_execution
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec import (
    DecodeRequest,
    ExpertOverrides,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
    SpeculationSpec,
    StepWorkloadRequest,
    VerifyRequest,
    WorkloadSpec,
)
from tests.sim.hub._fixtures import compose_hub_case as compose_case

pytestmark = pytest.mark.tier0
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_RC = StackReleasePin.ASCEND_V0340RC1


def _compiled(case: Case, batch: int) -> PhysicalKernelPlan:
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(StepRequest("decode", tokens=1, sequences=batch, context=4096, scope="model", admission_mode=_PROBE))
    plan = spine.compile_physical_plan(inv.program, inv)
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    replay = evaluate_physical_plan(plan, scope="model")
    assert replay.subgraph_conservation.value.checked_entries > 0
    assert not replay.subgraph_conservation.value.violations
    return plan


def _compile_spec(spec: SimulationSpec, request: StepWorkloadRequest) -> PhysicalKernelPlan:
    compiled = compile_logical_step(
        resolve_step(resolve_scenario(spec, enforce_production_admission=False), request),
    )
    plan = compiled.physical_plan
    plan.validate_executable_abis()
    assert plan.verify_work_conservation().value.is_clean
    replay = evaluate_physical_plan(plan, scope="model")
    assert replay.subgraph_conservation.value.checked_entries > 0
    assert not replay.subgraph_conservation.value.violations
    return plan


def test_dispatch_writes_only_live_scale_rows_and_requires_the_bound_plane() -> None:
    spec = SimulationSpec(
        model="deepseek-v4.1-flash",
        hardware=HardwareTarget(sku="Ascend950DT_9582", num_devices=4),
        parallel=ParallelSpec(tp=1, dp=4, ep=4, sp=False),
        env=RuntimeEnv(stack_pin=StackReleasePin.ASCEND_NIGHTLY.value),
        opt=OptimizationSpec(
            quant="w8a8_dynamic",
            graph_capture="full_decode_only",
            force_eplb=True,
            multistream_shared_expert=False,
        ),
        workload=WorkloadSpec(max_num_seqs=16),
        expert=ExpertOverrides(layers=2, n_routed_experts=32, num_experts_per_tok=6),
        admission_tier="structural_probe",
    )
    compiled = compile_logical_step(
        resolve_step(resolve_scenario(spec, enforce_production_admission=False), DecodeRequest(bs=1, ctx=784)),
    )
    plan = compiled.physical_plan
    _, execution = record_plan_execution(plan, "model")
    op = next(op for op in plan.kernels_by_rank[0][1] if op.occurrence_key[-1] == "s0.l0.dispatch")
    leaf = next(x.program for x in execution.trace.leaves if x.program.occurrence_key == op.occurrence_key)
    entry = next(e for e in plan.subgraph_demand.value.entries
                 if e.semantic_role == "s0.l0.dispatch:output:0:output")
    out = op.output_ports[0]
    assert out.logical_shape[0] == 6 and out.physical_shape[0] == 6 * 4
    assert out.scale_bytes == 6 * 4 * 4 and entry.required_scale_bytes == 6 * 4
    actual = sum(n * access.logical_bytes for stage, n in leaf.stage_runs() for access in stage.hbm_accesses
                 if access.direction == "write" and access.operand_port.present
                 and access.operand_port.value.value == out.scales.bound_port)
    assert actual == 6 * 4
    missing = {("write", out.scales.bound_port): actual - 4, ("read", out.scales.bound_port): actual,
               ("write", "other_scales"): out.scale_bytes}
    with pytest.raises(ModelingError, match="insufficient_leaf_scale_traffic.*20<24"):
        _claim_dispatch_output_scales(op.occurrence_key, out, entry.required_scale_bytes, Counter(missing))
    with pytest.raises(ModelingError, match="insufficient_leaf_scale_traffic.*0<24"):
        _claim_dispatch_output_scales(op.occurrence_key, out, entry.required_scale_bytes, Counter())
    short = replace(out, scales=replace(out.scales, byte_count=out.scale_bytes - 4))
    with pytest.raises(ModelingError, match="zero_or_underdeclared_scale_bytes"):
        replace(op, output_ports=(short, *op.output_ports[1:])).validate_subgraph_declarations()


def test_mx_grouped_scale_demand_uses_live_rows_in_padded_storage() -> None:
    case = compose_case("kimi-k3.1", "Ascend950DT_9582", options={
        "admission_mode": _PROBE, "quant": "mxfp8_mxfp4", "tp": 4, "ep": 4, "layers": 2,
        "n_routed_experts": 64, "num_experts_per_tok": 16, "enable_force_eplb": True,
        "graph_capture_mode": "decode_only_graph_capture", "max_num_seqs": 16, "sp": True,
        "enable_flashcomm1": False, "multistream_overlap_shared_expert": False,
    })
    plan = _compiled(case, 1)
    kernels = {op.occurrence_key[-1]: op for op in plan.kernels_by_rank[0][1]}
    for name in ("s0.l1.expert_down_quant", "s0.l1.expert_down"):
        x, scale = kernels[name].input_ports[:2]
        live, width = x.logical_shape
        assert live < x.physical_shape[0]
        assert scale.logical_shape == (live, width // 64, 2)
        assert x.scale_bytes == scale.physical_bytes
        # Dispatch pads both allocations. Fused SwiGLU writes a compact output scale plane.
        assert scale.physical_shape[0] == (x.physical_shape[0] if name.endswith("_quant") else live)
        (entry,) = (e for e in plan.subgraph_demand.value.entries if e.semantic_role == f"{name}:input:0:{x.port_name}")
        assert entry.required_scale_bytes == live * width // 32 == scale.payload_bytes


@pytest.mark.parametrize("batch", [1, 4])
def test_superkernel_uses_grouped_member_scale_accesses(batch: int) -> None:
    spec = SimulationSpec(
        model="deepseek-v3.2",
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=ParallelSpec(tp=4, ep=4, sp=True),
        env=RuntimeEnv(stack_pin=_RC.value),
        opt=OptimizationSpec(
            quant="w8a8_dynamic",
            graph_capture="full_decode_only",
            # Keep dispatch outside the grouped region. MC2 may place the
            # producer and consumer together, making the scale an internal edge.
            moe_comm_mode="alltoall",
            force_eplb=True,
            npugraph_ex=True,
            enable_super_kernel=True,
            flashcomm1=True,
            multistream_shared_expert=False,
        ),
        workload=WorkloadSpec(max_num_seqs=32, concurrency=batch),
        expert=ExpertOverrides(layers=4, n_routed_experts=64, num_experts_per_tok=8),
        admission_tier="structural_probe",
    )
    plan = _compile_spec(spec, DecodeRequest(bs=batch, ctx=4096))
    up = "s0.l3.expert_down_quant"
    (fused,) = (k for k in plan.kernels_by_rank[0][1] if any(m.occurrence_key[-1] == up for m in k.region_members))
    region = dict(plan.sealed_region_programs)[fused.occurrence_key]
    assert isinstance(region, SealedSuperKernelProgram)
    bindings = _superkernel_grouped_inputs(fused, region)
    ((index, (_, original, phase)),) = (
        (i, record) for i, record in bindings.items() if record[0].occurrence_key[-1] == up and record[1].scales.bound_port
    )
    assert phase.occurrence_key[-1] == up and original.scales.bound_port == "activation_scales"
    x = fused.input_ports[index]
    assert x.scales.bound_port == fused.input_ports[index + 1].port_name
    assert len(fused.region_members) > 1
    if batch == 4:
        # Both grouped GEMMs have split banks. The second member's duplicate
        # names must be disambiguated and still resolve to its own work phase.
        renamed = [
            (port, fused.input_ports[i], member, owner_phase)
            for i, (member, port, owner_phase) in bindings.items()
            if port.port_name != fused.input_ports[i].port_name
        ]
        assert {src.port_name for src, _, _, _ in renamed} == {"weight_slice0", "weight_slice1"}
        for src, boundary, member, owner_phase in renamed:
            assert member.occurrence_key == owner_phase.occurrence_key
            assert (boundary.dtype, boundary.logical_shape) == (src.dtype, src.logical_shape)
        # Check the activation pair independently of duplicate weight names.
        renamed_scale = replace(fused.input_ports[index + 1], port_name="renamed_scale")
        renamed_x = replace(x, port_name="renamed_activation", scales=replace(x.scales, bound_port="renamed_scale"))
        rebound = (*fused.input_ports[:index], renamed_x, renamed_scale, *fused.input_ports[index + 2:])
        assert _superkernel_grouped_inputs(replace(fused, input_ports=rebound), region) == bindings
    broken = replace(x, scales=replace(x.scales, bound_port=fused.input_ports[0].port_name))
    ports = (*fused.input_ports[:index], broken, *fused.input_ports[index + 1:])
    with pytest.raises(ModelingError, match="grouped_scale_binding"):
        _superkernel_grouped_inputs(replace(fused, input_ports=ports), region)


@pytest.mark.case_timeout(45)
def test_superkernel_includes_cache_quantization_alongside_typed_rotary_work() -> None:
    spec = SimulationSpec(
        model="glm-5.2",
        hardware=HardwareTarget(sku="Ascend910_9362", num_devices=4),
        parallel=ParallelSpec(tp=2, dp=2, ep=4, sp=True, shared_expert_dp=True),
        env=RuntimeEnv(stack_pin=_RC.value),
        opt=OptimizationSpec(
            quant="w4a8_dynamic",
            kv_cache_dtype="int8",
            graph_capture="full_decode_only",
            force_eplb=True,
            npugraph_ex=True,
            enable_super_kernel=True,
            flashcomm1=True,
            # Exercise the individual KV normalization, rotary and C8
            # quantization calls instead of absorbing them into MLA prolog.
            mlapo=False,
            multistream_shared_expert=True,
            fused_mc2=0,
        ),
        speculation=SpeculationSpec(method="mtp", proposal_tokens=1, acceptance_length=1.5, recover_ssm=False),
        workload=WorkloadSpec(max_num_seqs=16, concurrency=8),
        expert=ExpertOverrides(layers=4, n_routed_experts=64, num_experts_per_tok=8),
        admission_tier="structural_probe",
    )
    plan = _compile_spec(spec, VerifyRequest(bs=4, ctx=4096, proposal_tokens=1))
    kernels = {k.occurrence_key[-1]: k for k in plan.kernels_by_rank[0][1]}
    regions = dict(plan.sealed_region_programs)
    rotary = regions[kernels["s0.l3.q_rotary"].occurrence_key]
    work = {phase.occurrence_key[-1]: phase.total_work for phase in rotary.phases}
    assert work["s0.l3.rope"].aiv_ops_by_dtype and work["s0.l3.kv_norm"].aiv_ops_by_dtype
    # The C8 block quantizer precedes the packed write. Its INT8 payload,
    # FP32 scales and BF16 rotary tail share one 656-byte cache row.
    quant = kernels["s0.l3.kv_c8_block_quant"]
    packed = kernels["s0.l3.kv_c8_pack_concat"]
    store = kernels["s0.l3.kv_cache_store"]
    assert quant.abi_binding.aclnn_symbol == symbols.DynamicBlockQuantV2
    assert quant.occurrence_key[-1] in packed.data_deps
    assert store.data_deps == (packed.occurrence_key[-1],)
    assert store.output_ports[0].logical_shape == (8, 512 + 4 * 4 + 64 * 2)
    _, execution = record_plan_execution(plan, "model")
    (leaf,) = (x.program for x in execution.trace.leaves if x.program.occurrence_key == quant.occurrence_key)
    assert leaf.total_work.total_aiv_ops > 0
    assert sum(p.total_work.total_aiv_ops for p in regions[store.occurrence_key].phases) == 0
