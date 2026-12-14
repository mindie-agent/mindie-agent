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
from mindie_agent.contracts.stage_e_admission import (
    STAGE_E_OFFICIAL_TRACK_PINS,
    SimulationAdmissionMode,
    StackReleasePin,
)
from mindie_agent.sim.hub.evaluator import (
    _claim_dispatch_output_scales,
    _superkernel_grouped_inputs,
    evaluate_physical_plan,
)
from mindie_agent.sim.hub.lowering.seal import SealedSuperKernelProgram
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import ModelingError
from mindie_agent.sim.ir.physical_plan import PhysicalKernelPlan
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.modeling.report_builder import record_plan_execution
from mindie_agent.sim.public.sdk import compose_case
from mindie_agent.sim.schema.case import AscendCompilationOptions, Case, StackExtraOptions
from mindie_agent.sim.schema.step import StepRequest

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


def _superkernel_case(case: Case) -> Case:
    receipt = case.runtime.spine_contract.value
    extra = receipt.requested_options.stack_extra_config.value_or(StackExtraOptions())
    config = AscendCompilationOptions(enable_npugraph_ex=Slot.of(True), enable_static_kernel=Slot.of(True), enable_super_kernel=Slot.of(True))
    opts = replace(
        receipt.requested_options, enable_super_kernel=Slot.of(True),
        stack_extra_config=Slot.of(replace(extra, ascend_compilation_config=Slot.of(config))),
    )
    runtime = replace(
        case.runtime, spine_contract=Slot.of(replace(receipt, requested_options=opts)),
        environment=Slot.of(replace(case.runtime.environment_declaration, cann_version=STAGE_E_OFFICIAL_TRACK_PINS[_RC])),
    )
    return replace(case, runtime=runtime)


def test_dispatch_writes_only_live_scale_rows_and_requires_the_bound_plane() -> None:
    case = compose_case("deepseek-v4.1-flash", "Ascend950DT_9582", options={
        "admission_mode": _PROBE, "quant": "w8a8_dynamic", "tp": 1, "dp": 4, "ep": 4, "layers": 2,
        "n_routed_experts": 32, "num_experts_per_tok": 6, "enable_force_eplb": True,
        "graph_capture_mode": "decode_only_graph_capture", "max_num_seqs": 16, "sp": False,
        "stack_version": StackReleasePin.ASCEND_NIGHTLY.value, "multistream_overlap_shared_expert": False,
    })
    spine = CanonicalOriginSpine(case)
    inv = spine.resolve_invocation(StepRequest(
        "decode", tokens=1, sequences=(1, 1, 1, 1), context=784, scope="model", admission_mode=_PROBE,
    ))
    plan = spine.compile_physical_plan(inv.program, inv)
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
    for name in ("s0.l1.expert_down.quantize", "s0.l1.expert_down"):
        x, scale = kernels[name].input_ports[:2]
        live, width = x.logical_shape
        assert live < x.physical_shape[0]
        assert scale.logical_shape == (live, width // 64, 2)
        assert x.scale_bytes == scale.physical_bytes
        # Dispatch pads both allocations. Fused SwiGLU writes a compact output scale plane.
        assert scale.physical_shape[0] == (x.physical_shape[0] if name.endswith(".quantize") else live)
        (entry,) = (e for e in plan.subgraph_demand.value.entries if e.semantic_role == f"{name}:input:0:{x.port_name}")
        assert entry.required_scale_bytes == live * width // 32 == scale.payload_bytes


@pytest.mark.parametrize("batch", [1, 4])
def test_superkernel_uses_grouped_member_scale_accesses(batch: int) -> None:
    case = compose_case("deepseek-v3.2", "Ascend910_9362", options={
        "admission_mode": _PROBE, "quant": "w8a8_dynamic", "tp": 4, "ep": 4, "layers": 4,
        "n_routed_experts": 64, "num_experts_per_tok": 8, "enable_force_eplb": True,
        "graph_capture_mode": "decode_only_graph_capture", "max_num_seqs": 32, "sp": True,
        "stack_version": _RC.value, "enable_npugraph_ex": True, "enable_flashcomm1": True,
        "multistream_overlap_shared_expert": False, "concurrency": batch,
    })
    plan = _compiled(_superkernel_case(case), batch)
    up = "s0.l3.expert_down.quantize"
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
        assert x.port_name != original.port_name
    broken = replace(x, scales=replace(x.scales, bound_port=fused.input_ports[0].port_name))
    ports = (*fused.input_ports[:index], broken, *fused.input_ports[index + 1:])
    with pytest.raises(ModelingError, match="grouped_scale_binding"):
        _superkernel_grouped_inputs(replace(fused, input_ports=ports), region)


def test_superkernel_includes_cache_quantization_alongside_typed_rotary_work() -> None:
    case = compose_case("glm-5.2", "Ascend910_9362", options={
        "admission_mode": _PROBE, "stack_version": _RC.value, "quant": "w4a8_dynamic", "kv_cache_dtype": "int8",
        "tp": 2, "dp": 2, "ep": 4, "layers": 4, "n_routed_experts": 64, "num_experts_per_tok": 8,
        "sp": True, "enable_flashcomm1": True, "enable_mlapo": True, "enable_force_eplb": True,
        "enable_shared_expert_dp": True, "multistream_overlap_shared_expert": True, "enable_fused_mc2": 0,
        "enable_npugraph_ex": True, "graph_capture_mode": "decode_only_graph_capture",
        "max_num_seqs": 16, "concurrency": 8, "spec_method": "deepseek_mtp", "mtp_proposal_tokens": 1,
        "mtp_acceptance_length": 1.5, "recover_ssm": False,
    })
    plan = _compiled(_superkernel_case(case), 4)
    (store,) = (op for op in plan.kernels_by_rank[0][1] if op.occurrence_key[-1] == "s0.l3.kv_store")
    phases = dict(plan.sealed_region_programs)[store.occurrence_key].phases
    work = {phase.occurrence_key[-1]: phase.total_work for phase in phases}
    assert work["s0.l3.kv_store"].total_aiv_ops > 0
    assert work["s0.l3.rotary"].aiv_ops_by_dtype and work["s0.l3.kv_norm"].aiv_ops_by_dtype
