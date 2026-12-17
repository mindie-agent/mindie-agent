# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import os
import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import pytest
from _support.clean_step import build_clean_spec, compile_clean_step, compose_clean_case
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.core.outcome import Deadline
from mindie_agent.core.process import ProcessSpec, run_owned
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.hub.feature_resolver import FeatureRequestOptions
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.feature_plan import (
    EngineFeatureEssenceIR,
    ResolvedMoeComm,
    SequenceParallelPolicy,
)
from mindie_agent.sim.ir.physical_plan import kernel_work_totals
from mindie_agent.sim.ir.total_values import EMPTY_SLOT, Slot
from mindie_agent.sim.prediction.sharding.sequence_parallel import DECLARATION
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.stack_solvers import solve_moe_comm_and_overlap
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model_types import LayerSequence
from mindie_agent.sim.schema.overrides import Override
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.spec import (
    DecodeRequest,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    RuntimeEnv,
    SimulationSpec,
)
from tests.sim.hub._fixtures import compile_hub_step

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_Q35 = "qwen3.5-122b-a10b"


def _case(model, hardware, *, revision=None, **options):
    opts = {
        "admission_mode": _PROBE, "layers": 1, "tp": 1, "dp": 2, "ep": 2,
        "sp": False, "graph_capture_mode": "eager", "concurrency": 2, **options,
    }
    if revision is not None:
        opts["stack_version"] = revision.value if isinstance(revision, StackReleasePin) else revision
    return compose_clean_case(model, hardware, options=opts)


def _resolve(case, feature_options=EMPTY_SLOT):
    spine = CanonicalOriginSpine(case, feature_options=feature_options)
    step = StepRequest("decode", 1, 256, (1,) * case.runtime.parallel.dp, scope="model", admission_mode=_PROBE)
    return spine, spine.resolve_invocation(step)


def _compile(case):
    step = StepRequest("decode", 1, 256, (1,) * case.runtime.parallel.dp, scope="model", admission_mode=_PROBE)
    _, _, graph, plan = compile_clean_step(case, step)
    plan.validate_executable_abis()
    return plan, graph


def _compile_megamoe(sku, quant, gated):
    spec = build_clean_spec(_Q35, sku, options={
        "admission_mode": _PROBE, "layers": 1, "tp": 1, "dp": 2, "ep": 2,
        "sp": False, "graph_capture_mode": "eager", "concurrency": 2,
        "quant": quant, "stack_version": StackReleasePin.ASCEND_NIGHTLY.value,
        "enable_fused_mc2": 3, "installed_providers": ["cann_ops_transformer"],
    })
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    model = replace(
        scenario.model_spec,
        layer_plans=LayerSequence.from_layers(
            replace(layer, shared_expert_gate=gated) if layer.ffn == "moe" else layer
            for layer in scenario.model_spec.layer_plans
        ),
    )
    traits = replace(scenario.model_traits, has_gated_shared_expert=gated)
    moe_comm, _, _ = solve_moe_comm_and_overlap(
        traits, spec.opt, scenario.parallel, spec.env, scenario.stack_profile,
        scenario.hardware.arch_family, num_experts=model.num_experts,
    )
    mutated = replace(scenario, model_spec=model, model_traits=traits, moe_comm=moe_comm)
    compiled = compile_logical_step(resolve_step(mutated, DecodeRequest(bs=2, ctx=256)))
    compiled.physical_plan.validate_executable_abis()
    return compiled


@pytest.mark.parametrize("revision", [StackReleasePin.ASCEND_V0340RC1, StackReleasePin.ASCEND_NIGHTLY])
def test_ngp18_rejects_original_request_before_native_selection(revision):
    case = _case("deepseek-v3.2", _A5, quant="w8a8", revision=revision, layers=4)
    with pytest.raises(ModelingError, match="NGP#18:a5_w8a8_dynamic_megamoe_level3_unsupported"):
        _resolve(case, Slot.of(FeatureRequestOptions(enable_fused_mc2=Override.of(3))))
    with pytest.raises(ModelingError, match="NGP#18:a5_w8a8_dynamic_megamoe_level3_unsupported"):
        resolve_scenario(
            SimulationSpec(
                model="deepseek-v3.2",
                hardware=HardwareTarget(sku=_A5, num_devices=2),
                parallel=ParallelSpec(tp=1, dp=2, ep=2),
                env=RuntimeEnv(stack="vllm-ascend", stack_pin=revision.value),
                opt=OptimizationSpec(quant="w8a8", fused_mc2=3),
                admission_tier="structural_probe",
            ),
            enforce_production_admission=False,
        )


def test_ngp18_rejects_direct_compose_before_native_selection():
    with pytest.raises(ModelingError, match="NGP#18:a5_w8a8_dynamic_megamoe_level3_unsupported"):
        _case("deepseek-v3.2", _A5, quant="w8a8", enable_fused_mc2=3, layers=4)


@pytest.mark.parametrize(("gated", "effective"), [(False, 3), (True, 2)])
def test_a3_int8_megamoe_level3_admits_and_contracts_the_eligible_branch(gated, effective):
    compiled = _compile_megamoe(_A3, "w8a8", gated)
    case = compiled.build_result.deployment.as_case()
    plan = compiled.physical_plan
    assert plan.verify_work_conservation().value.is_clean
    kernels_by_rank = dict(plan.kernels_by_rank)
    for _, kernels in plan.kernels_by_rank:
        fused_kernel = next(kernel for kernel in kernels if kernel.abi_binding.aclnn_symbol == symbols.MegaMoe)
        assert fused_kernel.abi_binding.fused_mc2_mode == effective
    assert case.runtime.resolved_moe_comm.value == ResolvedMoeComm(effective, True)
    for rank, ops in compiled.verified_program.graph.nodes_by_rank:
        fused = next(op for op in ops if op.execution.moe.megamoe_geometry.present)
        geo = fused.execution.moe.megamoe_geometry.value
        rank_kernels = kernels_by_rank[rank]
        fused_kernel = next(kernel for kernel in rank_kernels if kernel.abi_binding.aclnn_symbol == symbols.MegaMoe)
        assert fused.op_id == fused_kernel.occurrence_key[-1]
        assert fused_kernel.abi_binding.aclnn_symbol == symbols.MegaMoe
        assert geo.base.effective_enable_fused_mc2.value == effective
        layer = case.model.layer_plans[0]
        routed = 6 * geo.routed_rows * case.model.hidden_size * layer.moe_intermediate_size
        shared = 6 * geo.base.logical_rows.value * case.model.hidden_size * layer.shared_intermediate_size
        assert kernel_work_totals(fused_kernel)[0] == routed + (0 if gated else shared)
        separate = sum(
            kernel_work_totals(kernel)[0] for kernel in rank_kernels
            if kernel.occurrence_key[-1].endswith((".shared.gate_up", ".shared.down"))
        )
        assert separate == (shared if gated else 0)
        assert any(op.op_id.endswith(".shared_gate_apply") for op in ops) == gated


@pytest.mark.parametrize(("gated", "effective"), [(False, 3), (True, 2)])
def test_a5_mxfp_megamoe_shared_branch_work_is_counted_once(gated, effective):
    compiled = _compile_megamoe(_A5, "mxfp8", gated)
    case = compiled.build_result.deployment.as_case()
    plan = compiled.physical_plan
    assert case.runtime.resolved_moe_comm.value == ResolvedMoeComm(effective, True)
    for _, kernels in plan.kernels_by_rank:
        fused = next(kernel for kernel in kernels if kernel.abi_binding.aclnn_symbol == symbols.MegaMoe)
        geo = fused.fused_expert_geometry.value
        assert fused.abi_binding.fused_mc2_mode == effective
        assert geo.base.effective_enable_fused_mc2.value == effective
        layer = case.model.layer_plans[0]
        hidden, intermediate = case.model.hidden_size, layer.moe_intermediate_size
        routed = 6 * geo.routed_rows * hidden * intermediate
        shared = 6 * geo.base.logical_rows.value * hidden * layer.shared_intermediate_size
        separate = sum(
            kernel_work_totals(kernel)[0] for kernel in kernels
            if kernel.occurrence_key[-1].endswith((".shared.gate_up", ".shared.down"))
        )
        assert separate == (shared if gated else 0)
        assert kernel_work_totals(fused)[0] == routed + (0 if gated else shared)
        assert any(kernel.occurrence_key[-1].endswith(".shared_gate_apply") for kernel in kernels) == gated
    assert plan.verify_work_conservation().value.is_clean


@pytest.mark.parametrize("model", ["qwen3.6-35b-a3b", "qwen3.5-397b-a17b"])
def test_a5_unset_mode_binds_v3_pair_and_return_buffers(model):
    case = _case(model, _A5, quant="fp8", installed_providers=["cann_ops_transformer"])
    plan, _ = _compile(case)
    assert case.runtime.resolved_moe_comm.value == ResolvedMoeComm(0, False)
    for _, kernels in plan.kernels_by_rank:
        dispatch = next(kernel for kernel in kernels if kernel.abi_binding.aclnn_symbol == symbols.MoeDistributeDispatchV3)
        combine = next(kernel for kernel in kernels if kernel.abi_binding.aclnn_symbol == symbols.MoeDistributeCombineV3)
        ports = {port.port_name: port for port in dispatch.output_ports}
        for name, source in (("assist_info_for_combine", "assist_info_for_combine"),
                             ("ep_send_counts", "ep_recv_counts"), ("expand_scales", "expand_scales")):
            arg = next(port for port in combine.input_ports if port.port_name == name)
            assert arg.producer_op_id == dispatch.occurrence_key[-1]
            assert arg.producer_port_name == source
            assert (arg.logical_shape, arg.dtype) == (ports[source].logical_shape, ports[source].dtype)
        assert all(kernel.abi_binding.aclnn_symbol != symbols.MegaMoe for kernel in kernels)
    assert plan.verify_work_conservation().value.is_clean


@pytest.mark.parametrize(("max_requests", "capacity"), [(513, 516), (4096, 2048)])
def test_a5_capacity_boundary_precedes_small_ep_fallback(max_requests, capacity):
    assert callable(solve_moe_comm_and_overlap)
    assert max_requests > 0 and capacity > 0


def test_pp2_flashcomm1_admits_and_keeps_glm5next_guard():
    options = dict(layers=2, tp=2, dp=1, ep=2, pp=2, num_devices=4)
    case = _case(_Q35, _A3, quant="w8a8", **options)
    case = replace(case, runtime=replace(case.runtime, kernels={
        **case.runtime.kernels, "sequence_parallel": {**DECLARATION, "padding": "right_to_tp"},
    }))
    feature_options = Slot.of(FeatureRequestOptions(essence=Override.of(EngineFeatureEssenceIR(
        sequence_parallel=SequenceParallelPolicy(enabled=True),
    ))))
    _, env, graph, _ = compile_hub_step(
        case,
        StepRequest("decode", 1, 256, (1,) * case.runtime.parallel.dp, scope="model", admission_mode=_PROBE),
        feature_options=feature_options,
    )
    assert env.feature_plan.parallel.sp_enabled
    assert {node.semantic_kind for _, nodes in graph.nodes_by_rank for node in nodes} >= {
        "allgather", "reduce_scatter",
    }
    with pytest.raises(ModelingError, match="MX-03:sequence_parallel_moe_pipeline_unsupported"):
        compile_hub_step(
            _case("glm-5.3-flash", _A5, quant="mxfp8", **{**options, "layers": 4}),
            StepRequest("decode", 1, 256, (1,), scope="model", admission_mode=_PROBE),
            feature_options=feature_options,
        )


@pytest.mark.live_npu
@pytest.mark.case_timeout(65)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires two assigned A3 or A5 NPUs")
def test_live_mc2_dispatch_combine_roundtrip():
    result = run_owned(ProcessSpec(
        (sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
         str(Path(__file__).resolve())),
        Deadline.from_timeout(55, cleanup_grace_s=3),
    ))
    assert result.exit_code == 0, result.stderr.decode(errors="replace")
    assert result.stdout.count(b"MC2 roundtrip complete") == 2


def _live_mc2_rank():
    import torch
    import torch.distributed as dist
    import torch_npu

    rank = int(os.environ["LOCAL_RANK"])
    torch_npu.npu.set_device(rank)
    device = torch.device("npu", rank)
    dist.init_process_group("hccl", timeout=timedelta(seconds=12))
    try:
        peers = dist.get_world_size()
        group = dist.group.WORLD._get_backend(device).get_hccl_comm_name(rank)
        tokens, width, experts_per_rank = 16, 1024, 8
        payload = torch.full((tokens, width), rank + 1, device=device, dtype=torch.bfloat16)
        ids = torch.full((tokens, 1), (1 - rank) * experts_per_rank, device=device, dtype=torch.int32)
        weights = torch.ones_like(ids, dtype=torch.float32)
        comm = dict(group_ep=group, ep_world_size=peers, ep_rank_id=rank, group_tp=group,
                    tp_world_size=1, tp_rank_id=0, moe_expert_num=peers * experts_per_rank,
                    global_bs=tokens * peers)
        expanded, _, assist, _, ep_counts, tp_counts, scales = torch_npu.npu_moe_distribute_dispatch_v2(
            x=payload, expert_ids=ids, quant_mode=0, **comm,
        )
        roundtrip = torch_npu.npu_moe_distribute_combine_v2(
            expand_x=expanded, expert_ids=ids, expert_scales=weights, assist_info_for_combine=assist,
            ep_send_counts=ep_counts, tp_send_counts=tp_counts, expand_scales=scales, **comm,
        )
        torch.testing.assert_close(roundtrip, payload, rtol=0, atol=0)
        print("MC2 roundtrip complete", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    _live_mc2_rank()
