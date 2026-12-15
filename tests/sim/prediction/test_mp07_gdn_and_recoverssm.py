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
from dataclasses import replace

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.catalog.loading import load_model
from mindie_agent.sim.catalog.quant import projection_quant
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.prediction.projections import bind_gdn_projection_quant
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.model_types import LayerSequence
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.spec.diagnostics import SimDiagnosticError
from mindie_agent.sim.spec.requests import DecodeRequest, VerifyRequest
from tests.profiler.live_npu_bench_support import require_live_npu
from tests.sim.prediction._helpers import (
    _spec_from_case,
    build_pred_spec,
    compile_pred_step,
    compose_pred_case,
    resolve_pred_invocation,
    resolve_pred_scenario,
    slice_model_layers,
)

_Q36 = "qwen3.6-35b-a3b"
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"
_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_GDN_VERIFY_KERNEL = "_gdn_recoverssm_verify_kernel"


def _case(hardware, model=_Q36, **options):
    if isinstance(model, str):
        return compose_pred_case(model, hardware, options={
            "admission_mode": _PROBE, "layers": 2, "tp": 1, "sp": False,
            "enable_torch_compile": False, **options,
        })
    target_layers = options.get("layers", 2)
    sliced = slice_model_layers(model, target_layers) if isinstance(target_layers, int) else model
    built = compose_pred_case(model.name, hardware, options={
        "admission_mode": _PROBE, "layers": sliced.layers, "tp": 1, "sp": False,
        "enable_torch_compile": False, **options,
    })
    return replace(built, model=replace(sliced, quant=built.model.quant))


def _compile(case, *, requests=()):
    proposals = max((v.draft_proposal_tokens for v in requests), default=0)
    if requests and proposals > 0:
        spec = _spec_from_case(case)
        scenario = resolve_scenario(spec, enforce_production_admission=False)
        workload_req = (
            VerifyRequest(
                bs=len(requests), ctx=256, proposal_tokens=proposals,
                recover_ssm=True, request_views=tuple(requests),
            )
            if case.runtime.recover_ssm
            else DecodeRequest(bs=len(requests), ctx=256, request_views=tuple(requests))
        )
        compiled = compile_logical_step(resolve_step(scenario, workload_req))
        bridge = compiled.build_result.bridge
        spine = CanonicalOriginSpine(
            bridge.case, primitive_table=Slot.of(bridge.primitive_table), resource_fusion=False,
        )
        inv = spine.resolve_invocation(
            bridge.request, environment=compiled.environment, program=compiled.verified_program,
            request_views=bridge.request_views, scenario=bridge.scenario_contract,
            quant_plan=bridge.quant_plan, lowering=bridge.lowering_plan,
        )
        assert compiled.physical_plan.verify_work_conservation().value.is_clean
        return spine, compiled.environment, inv, compiled.physical_plan
    req = StepRequest(
        "decode", 1, 256, 1, scope="model", requests=requests, admission_mode=_PROBE,
    )
    spine, env, _, plan = compile_pred_step(case, req)
    invocation = resolve_pred_invocation(case, req)
    assert plan.verify_work_conservation().value.is_clean
    return spine, env, invocation, plan


@pytest.mark.parametrize("proposals", [0, 3])
def test_native_gdn_decode_conserves_fused_aiv_work(proposals):
    case = _case(_A5, "qwen3.5-35b-a3b", layers=1, quant="w4a4_mxfp4", recover_ssm=False,
                 spec_method="mtp" if proposals else "none", mtp_proposal_tokens=proposals)
    view = RequestView("req", proposals + 1, 256, bool(proposals), "decode", state_slot=Slot.of(1),
                       draft_proposal_tokens=proposals, draft_advanced_tokens=proposals)
    spine, env, _, plan = _compile(case, requests=(view,))
    scan, = (kernel for kernel in plan.kernels_by_rank[0][1]
             if kernel.occurrence_key[-1] == "s0.l0.gdn")
    assert scan.spec.kind == "recurrent"
    assert scan.spec.lengths == (proposals + 1,)
    assert scan.spec.fused_qk_l2norm_ops > 0
    assert scan.spec.fused_gdn_gate_ops > 0
    leaf = spine.lower_kernel(scan, env.hardware).source
    assert leaf.total_work.total_aiv_ops == scan.spec.gdn_decode_work()


@pytest.mark.parametrize("changes", [
    {"pp": 2}, {"pcp": 2}, {"dcp": 2, "tp": 2},
])
def test_gdn_recoverssm_rejects_invalid_topology_and_rounding(changes):
    spec, _ = build_pred_spec(
        _Q36, _A3, options={
            "admission_mode": _PROBE, "quant": "bf16", "spec_method": "mtp",
            "mtp_proposal_tokens": 2, "recover_ssm": True, **changes,
        },
    )
    with pytest.raises((ModelingError, SimDiagnosticError)):
        resolve_scenario(spec, enforce_production_admission=False)


@pytest.mark.parametrize("revision", [StackReleasePin.ASCEND_V0340RC1, StackReleasePin.ASCEND_NIGHTLY])
@pytest.mark.parametrize(("hardware", "state_dtype", "cache_mode"), [
    (_A3, "fp32", "private"), (_A5, "bf16", "shared"),
])
def test_shipping_gdn_recoverssm_runs_device_verify_and_grouped_commit(revision, hardware, state_dtype, cache_mode):
    model = load_model(_Q36)
    model = replace(model, layer_plans=LayerSequence.from_layers(
        replace(layer, recurrent_state_dtype=state_dtype) if layer.attention == "gdn" else layer
        for layer in model.layer_plans
    ))
    case = _case(hardware, model=model, quant="bf16", mtp_proposal_tokens=2, spec_method="ngram",
                 recover_ssm=True, prefix_cache_mode=cache_mode, stack_version=revision.value)
    view = RequestView("req", 3, 256, True, "decode", state_slot=Slot.of(1),
                       draft_proposal_tokens=2, draft_advanced_tokens=2)
    _, _, invocation, plan = _compile(case, requests=(view,))
    kernels = plan.kernels_by_rank[0][1]
    verify = [kernel for kernel in kernels if kernel.abi_binding.device_kernel_expansion == (_GDN_VERIFY_KERNEL,)]
    assert len(verify) == 2
    (commit,) = [kernel for kernel in kernels
                 if kernel.spec.kind == "recurrent" and kernel.spec.variant == "recover_ssm_commit"]
    assert commit.spec.recover_ssm.value.num_layers == 2
    assert commit.spec.state_dtype == state_dtype
    assert commit.spec.recover_ssm.value.align_mode == ("mrv2_aligned" if cache_mode == "shared" else "none")
    assert commit.abi_binding.device_kernel_expansion == (
        "_commit_gdn_state_grouped_kernel" if hardware == _A5 else "_commit_gdn_state_kernel",
    )
    assert set(commit.data_deps) == {kernel.occurrence_key[-1] for kernel in verify}
    assert all("l2norm" not in kernel.occurrence_key[-1] and "delta_gates" not in kernel.occurrence_key[-1]
               for kernel in kernels)
    assert sum(op.execution.recurrent.state_contract.text_or() == "state_publish"
               for op in invocation.logical_graph.nodes_by_rank[0][1]) == 2
    assert all(effect[0][1].endswith(".recover_ssm_commit") for effect in invocation.program.graph.state_effects
               if effect[2] == "ssm")


def test_packed_gqa_output_gate_lowers_to_sigmoid_and_mul():
    _, _, _, plan = _compile(_case(_A5, layers=4, quant="bf16"))
    gate = [kernel.abi_binding.device_kernel_expansion for kernel in plan.kernels_by_rank[0][1]
            if ".output_gate" in kernel.occurrence_key[-1]]
    assert gate == [("Sigmoid",), ("Mul",)]


@pytest.mark.parametrize(("shared_gate", "fused_level"), [(False, 3), (True, 2)])
def test_a5_megamoe_mxfp4_conserves_pack_quantize_precision(shared_gate, fused_level):
    model = load_model("qwen3.5-122b-a10b")
    model = replace(model, layer_plans=LayerSequence.from_layers(
        replace(layer, shared_expert_gate=shared_gate) for layer in model.layer_plans
    ))
    case = _case(_A5, model=model, layers=1, dp=2, ep=2, concurrency=2,
                 quant="w4a4_mxfp4", enable_fused_mc2=3, installed_providers=["cann_ops_transformer"],
                 stack_version=StackReleasePin.ASCEND_NIGHTLY.value)
    _, _, _, plan = _compile(case)
    for _, kernels in plan.kernels_by_rank:
        (fused,) = [kernel for kernel in kernels if kernel.abi_binding.aclnn_symbol == symbols.MegaMoe]
        assert fused.spec.kind == "moe_dispatch"
        assert fused.spec.fused_mc2_mode == fused_level
        assert fused.spec.dispatch_dtype in {"fp4_e2m1", "mxfp4"}
        assert any(source.endswith(".pack.quantize") for source in fused.source_logical_ids)


@pytest.mark.live_npu
@pytest.mark.case_timeout(75)
@pytest.mark.skipif(os.environ.get("MINDIE_LIVE_NPU") != "1", reason="requires an assigned live NPU")
@pytest.mark.parametrize("state_dtype", ["float32", "bfloat16"])
def test_gdn_verify_writes_replay_without_mutating_checkpoint(state_dtype):
    torch, _ = require_live_npu()
    from vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify import gdn_recoverssm_verify

    device = torch.device("npu", torch.npu.current_device())
    steps, width = 2, 128
    qkv = torch.ones((1, steps, 1, width), device=device, dtype=torch.bfloat16)
    gates = torch.zeros((steps, 1), device=device, dtype=torch.bfloat16)
    parameters = torch.zeros((1,), device=device, dtype=torch.float32)
    state = torch.zeros((2, 1, width, width), device=device,
                        dtype=torch.float32 if state_dtype == "float32" else torch.bfloat16)
    replay = torch.zeros((2, 1, steps, 2 * width + 1), device=device, dtype=torch.float32)
    out = gdn_recoverssm_verify(
        parameters, gates, gates, parameters, qkv, qkv, qkv, checkpoint_state=state, replay_cache=replay,
        query_start_loc=torch.tensor([0, steps], device=device, dtype=torch.int32),
        state_indices=torch.tensor([1], device=device, dtype=torch.int32), spec_query_len=steps,
    )
    assert torch.isfinite(out).all().item() and out.abs().sum().item() > 0
    assert replay[1].abs().sum().item() > 0
    assert state.count_nonzero().item() == replay[0].count_nonzero().item() == 0


def test_gdn_int8_projection_preserves_w8a8_dynamic_runtime_weight_scale():
    case = _case(_A5, layers=1, quant="w8a8_dynamic")
    invocation = resolve_pred_invocation(
        case, StepRequest("decode", 1, 256, 1, scope="model", admission_mode=_PROBE),
    )
    model = bind_gdn_projection_quant(case.model, invocation.base.runtime_quant_plan.value)
    quant = projection_quant(model.quant.value, model.layer_plans[0]).for_category("gdn.out_proj")
    assert quant.weight_format == "int8"
    assert quant.runtime_weight_scale_format == "bf16"
    assert quant.runtime_weight_scale_bytes == 2


@pytest.mark.parametrize("model", ["qwen3.5-35b-a3b", _Q36, "qwen3.8-flash-next"])
def test_ngram_gdn_recover_ssm_evaluates_the_physical_commit(model):
    case = _case(_A5, model, layers=1, quant="bf16", spec_method="ngram",
                 mtp_proposal_tokens=2, recover_ssm=True)
    view = RequestView("req", 3, 256, True, "decode", state_slot=Slot.of(1),
                       draft_proposal_tokens=2, draft_advanced_tokens=2)
    spine, _, _, plan = _compile(case, requests=(view,))
    receipt = spine.evaluate(plan)
    commit, = (kernel for kernel in receipt.kernels if kernel.occurrence_key[-1] == "s0.recover_ssm_commit")
    assert commit.duration_us > 0


def test_replayssm_opt_in_is_disabled_without_proposals():
    scenario = resolve_pred_scenario(_Q36, _A5, options={
        "admission_mode": _PROBE, "layers": 1, "quant": "bf16", "recover_ssm": True,
        "spec_method": "none", "mtp_proposal_tokens": 0,
    })
    assert scenario.speculation.proposal_tokens == 0


def test_a3_and_a5_dflash_gdn_decode_fuse_gating_and_l2norm_with_native_output_norm():
    a3_case = _case(_A3, _Q36, layers=1, quant="bf16")
    _, _, a3_inv, a3_plan = _compile(a3_case)
    a3_kernels = a3_plan.kernels_by_rank[0][1]
    a3_syms = {sym for kernel in a3_kernels for sym in kernel.abi_binding.device_kernel_expansion}
    assert "RecurrentGatedDeltaRule" in a3_syms
    assert "l2norm_fwd_kernel2" not in a3_syms
    assert "fused_gdn_gating_kernel" not in a3_syms
    a3_scan, = (kernel for kernel in a3_kernels if kernel.occurrence_key[-1] == "s0.l0.gdn")
    assert a3_scan.spec.fused_qk_l2norm_ops > 0
    assert a3_scan.spec.fused_gdn_gate_ops > 0
    norm_op = next(
        op for op in a3_inv.logical_graph.nodes_by_rank[0][1] if op.op_id.endswith(".linear_output_norm_gate")
    )
    assert tuple(kind.value for kind in norm_op.execution.lowering.native_kinds) == (
        "_layer_norm_fwd_1pass_kernel_npu", "FusedRMSNormGated",
    )

    dflash_case = _case(_A5, _Q36, layers=1, quant="w4a8_mxfp", recover_ssm=False,
                        spec_method="dflash", mtp_proposal_tokens=15)
    dflash_view = RequestView("req", 16, 256, True, "decode", state_slot=Slot.of(1),
                              draft_proposal_tokens=15, draft_advanced_tokens=15)
    _, _, _, dflash_plan = _compile(dflash_case, requests=(dflash_view,))
    dflash_syms = {
        sym for kernel in dflash_plan.kernels_by_rank[0][1]
        for sym in kernel.abi_binding.device_kernel_expansion
    }
    assert "RecurrentGatedDeltaRule" in dflash_syms
    assert "l2norm_fwd_kernel2" not in dflash_syms
    assert "fused_gdn_gating_kernel" not in dflash_syms


def test_stock_gdn_router_fp32_and_mxfp8_gdn_quant_preserve_qwen4_isolation():
    stock = load_model(_Q36)
    qwen4 = load_model("qwen4-35b-a3b")
    assert stock.layer_plans[0].norm_unit_offset is True
    assert stock.layer_plans[0].router_output_dtype == "fp32"
    assert stock.layer_plans[3].router_output_dtype == "fp32"
    assert qwen4.layer_plans[0].norm_unit_offset is False
    assert qwen4.layer_plans[0].router_output_dtype == "fp32"

    mxfp8_dense = _case(_A5, "qwen3.8-27b", layers=1, quant="w8a8_mxfp8")
    _, _, _, mxfp8_plan = _compile(mxfp8_dense)
    gdn_gemms = [
        kernel.abi_binding.device_kernel_expansion
        for kernel in mxfp8_plan.kernels_by_rank[0][1]
        if kernel.occurrence_key[-1] in {"s0.l0.gdn_qkvz", "s0.l0.gdn_ba", "s0.l0.gdn_o"}
    ]
    assert gdn_gemms == [("QuantBatchMatmulV3",)] * 3

    q4_mxfp8 = projection_quant(mxfp8_dense.model.quant.value, qwen4.layer_plans[0]).for_category("gdn.qkvz")
    assert q4_mxfp8.weight_format == "bf16"
