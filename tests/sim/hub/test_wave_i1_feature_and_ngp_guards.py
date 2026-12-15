# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock regression tests for Wave I-1 feature, fusion-role, and NGP guards."""

from dataclasses import replace

import pytest
from _support.clean_step import build_clean_spec, compose_clean_case
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.frontend.driver import compile_logical_step
from mindie_agent.sim.hub.feature_resolver import model_uses_sfa_sparse
from mindie_agent.sim.ir.op_enums import parse_fusion_role
from mindie_agent.sim.resolve import resolve_scenario, resolve_step
from mindie_agent.sim.resolve.stack_solvers import (
    JointOffloadAndEplbConstraints,
    solve_moe_comm_and_overlap,
)
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.runtime_contracts import Case
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.schema.workload import RequestView
from mindie_agent.sim.spec import (
    DecodeRequest,
    HardwareTarget,
    OptimizationSpec,
    ParallelSpec,
    SimulationSpec,
    VerifyRequest,
)

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A2 = "Ascend910B4"
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"


def _resolve(model: str, hardware: str, *, step: StepRequest | None = None, **options):
    opts: dict[str, object] = {
        "admission_mode": _PROBE,
        "prompt_tokens": 512,
        "output_tokens": 8,
        "concurrency": 2,
        **options,
    }
    enable_mlapo = opts.pop("enable_mlapo", None)
    enable_sfa_dcp_sharded_indexer = opts.pop("enable_sfa_dcp_sharded_indexer", None)
    spec = build_clean_spec(model, hardware, options=opts)
    opt_updates: dict[str, object] = {}
    if enable_mlapo is not None:
        opt_updates["mlapo"] = bool(enable_mlapo)
    if enable_sfa_dcp_sharded_indexer is not None:
        opt_updates["sfa_dcp_sharded_indexer"] = bool(enable_sfa_dcp_sharded_indexer)
    if opt_updates:
        spec = replace(spec, opt=replace(spec.opt, **opt_updates))  # type: ignore[arg-type]
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    req = step or StepRequest("decode", 1, 512, (1,) * scenario.parallel.dp, scope="model", admission_mode=_PROBE)
    compiled = compile_logical_step(resolve_step(scenario, DecodeRequest(bs=max(1, scenario.parallel.dp), ctx=req.context)))
    case = compiled.build_result.bridge.case
    return case, compiled.environment, compiled.verified_program.graph, compiled.physical_plan


def _resolve_with_additional_config(case: Case, additional_config: dict[str, int | str]):
    par = case.runtime.parallel
    spec = SimulationSpec(
        model=case.model.name,
        hardware=HardwareTarget(sku=case.machine.sku, num_devices=max(len(case.machine.dies), par.world_size, 1)),
        parallel=ParallelSpec(tp=par.tp, dp=par.dp, ep=par.ep, pp=par.pp, dcp=par.cp),
        opt=OptimizationSpec(
            force_eplb=bool(additional_config.get("enable_force_eplb", False)),
            fused_mc2=int(additional_config["enable_fused_mc2"])
            if "enable_fused_mc2" in additional_config
            else 0,
        ),
        admission_tier="structural_probe",
    )
    scenario = resolve_scenario(spec, enforce_production_admission=False)
    alg = str(additional_config.get("mc2_comm_alg", "default"))
    joint = JointOffloadAndEplbConstraints(mc2_comm_alg=alg)  # type: ignore[arg-type]
    return solve_moe_comm_and_overlap(
        scenario.model_traits, spec.opt, scenario.parallel, spec.env,
        scenario.stack_profile, scenario.hardware.arch_family,
        joint=joint, num_experts=scenario.model_spec.num_experts,
    )


@pytest.mark.parametrize("sp_opts", ({"sp": False, "enable_flashcomm1": False}, {"enable_flashcomm1": False}))
def test_kimi_k3_explicit_sp_false_keeps_mc2_tp_force_eplb(sp_opts: dict[str, bool]):
    case, env, _, plan = _resolve(
        "kimi-k3", _A5, layers=4, tp=2, dp=1, pp=2, ep=2, quant="w8a8_mxfp8",
        enable_force_eplb=True, **sp_opts,
        stack_version=StackReleasePin.ASCEND_NIGHTLY.value,
    )
    assert case.runtime.sharding_overrides.force_eplb_mode == "mc2_tp"
    assert env.feature_plan.moe.force_eplb_mode == "mc2_tp"
    assert plan.verify_work_conservation().value.is_clean


def test_pcp_allowed_on_qsa_gdn_and_rejected_on_stock_gdn_and_msa_gbsa():
    for model, pin in (
        ("qwen4-35b-a3b", StackReleasePin.ASCEND_QWEN4_PREVIEW.value),
        ("qwen3.8-flash-next", StackReleasePin.ASCEND_NIGHTLY.value),
    ):
        _, _, _, plan = _resolve(
            model, _A3, layers=4, tp=2, dp=1, pcp=2, ep=4, quant="w8a8_dynamic",
            stack_version=pin,
        )
        plan.validate_executable_abis()

    with pytest.raises(ModelingError, match="MX-09:pcp_unsupported_on_gdn"):
        _resolve(
            "qwen3.6-35b-a3b", _A3, layers=4, tp=2, dp=1, pcp=2, ep=4, quant="w8a8_dynamic",
            stack_version=StackReleasePin.ASCEND_NIGHTLY.value,
        )

    with pytest.raises(ModelingError, match="MX-09:pcp_unsupported_on_msa_gbsa"):
        _resolve(
            "minimax-m3.1-flash", _A5, layers=4, tp=2, dp=1, pcp=2, ep=4,
            sp=True, enable_flashcomm1=True, quant="w8a8_mxfp8",
            stack_version=StackReleasePin.ASCEND_V0340RC1.value,
        )


def test_a5_fp8_megamoe_level3_downgrades_while_a2_and_ngp18_still_reject():
    _, env, _, _ = _resolve(
        "deepseek-v3.2", _A5, layers=4, tp=1, dp=4, ep=4, quant="fp8",
        kv_cache_dtype="fp8_e4m3", enable_fused_mc2=3, enable_force_eplb=True,
        sp=False, enable_flashcomm1=False,
        stack_version=StackReleasePin.ASCEND_NIGHTLY.value,
    )
    assert env.feature_plan.moe.enable_fused_mc2 == 0

    with pytest.raises(ModelingError, match="cann_megamoe_fusion:MX-05"):
        _resolve("deepseek-v3.2", _A2, layers=4, tp=1, dp=4, ep=4, quant="w8a8", enable_fused_mc2=2)

    with pytest.raises(ModelingError, match="NGP#18:a5_w8a8_dynamic_megamoe_level3_unsupported"):
        _resolve(
            "deepseek-v3.2", _A5, layers=4, tp=4, dp=1, ep=4,
            quant="w8a8_dynamic", enable_fused_mc2=3, enable_mlapo=False,
        )


def test_qwen36_a5_dflash_gdn_multi_query_decode_and_recurrent_vector_role():
    assert parse_fusion_role("recurrent_vector") == "recurrent_vector"
    dflash_spec = build_clean_spec(
        "qwen3.6-35b-a3b", _A5, options={
            "admission_mode": _PROBE, "layers": 4, "tp": 2, "dp": 1, "ep": 2,
            "quant": "w8a8_mxfp8", "spec_method": "dflash", "mtp_proposal_tokens": 15,
            "stack_version": StackReleasePin.ASCEND_NIGHTLY.value,
        },
    )
    dflash_spec = replace(dflash_spec, speculation=replace(dflash_spec.speculation, recover_ssm=False))
    dflash_sc = resolve_scenario(dflash_spec, enforce_production_admission=False)
    dflash_comp = compile_logical_step(resolve_step(dflash_sc, VerifyRequest(bs=1, ctx=512, proposal_tokens=15)))
    gdn_ops = [op for op in dict(dflash_comp.verified_program.graph.nodes_by_rank)[0] if op.semantic_kind == "gdn"]
    assert any(
        op.op_id.endswith(".gdn")
        and op.execution.lowering.implementation.value_or("") == "ascend_gdn_decode"
        for op in gdn_ops
    )
    # Multi-query bf16 GDN decode without dflash draft compiles end-to-end cleanly.
    body_spec = build_clean_spec(
        "qwen3.6-35b-a3b", _A5, options={
            "admission_mode": _PROBE, "layers": 4, "tp": 2, "dp": 1, "ep": 2,
            "quant": "w8a8_mxfp8", "stack_version": StackReleasePin.ASCEND_NIGHTLY.value,
        },
    )
    body_spec = replace(body_spec, speculation=replace(body_spec.speculation, recover_ssm=False))
    body_sc = resolve_scenario(body_spec, enforce_production_admission=False)
    multi_view = RequestView.create("r0", 16, 512, True, "decode")
    body_comp = compile_logical_step(resolve_step(body_sc, DecodeRequest(bs=1, ctx=512, request_views=(multi_view,))))
    assert body_comp.physical_plan.verify_work_conservation().value.is_clean


@pytest.mark.parametrize("pin", (StackReleasePin.ASCEND_V0340RC1.value, StackReleasePin.ASCEND_NIGHTLY.value))
def test_qwen4_moe_rejected_on_stock_releases_and_accepted_on_preview(pin: str):
    with pytest.raises(ModelingError, match="stack_release_model_architecture_unsupported"):
        _resolve("qwen4-35b-a3b", _A3, layers=4, tp=2, ep=2, quant="w4a8_dynamic", stack_version=pin)
    _, env, _, _ = _resolve(
        "qwen4-35b-a3b", _A3, layers=4, tp=2, ep=2, quant="w4a8_dynamic",
        stack_version=StackReleasePin.ASCEND_QWEN4_PREVIEW.value,
    )
    assert env.feature_plan is not None


def test_model_uses_sfa_sparse_handles_all_zero_compress_ratios_and_enforces_glm53_dcp():
    assert model_uses_sfa_sparse(load_model("glm-5.3")) is True
    assert model_uses_sfa_sparse(load_model("deepseek-v4-flash-0731")) is False
    assert model_uses_sfa_sparse(load_model("glm-5.3-flash")) is False
    assert model_uses_sfa_sparse(load_model("kimi-k3")) is False

    with pytest.raises(ModelingError, match="sfa_dcp_must_equal_tp"):
        _resolve(
            "glm-5.3", _A5, layers=4, n_routed_experts=64, tp=4, ep=4, dcp=2,
            quant="fp8", enable_force_eplb=True, enable_sfa_dcp_sharded_indexer=False,
            stack_version=StackReleasePin.ASCEND_V0340RC1.value,
        )


def test_a3_colocated_dense_mla_int8_kv_and_mc2_hardware_guards():
    for model, quant in (("deepseek-v3", "w4a8_dynamic"), ("kimi-k3", "w8a8_dynamic")):
        with pytest.raises(ModelingError, match=r"(?=.*fa_quant)(?=.*mla_prolog)"):
            _resolve(
                model, _A3, layers=4, tp=4, ep=4, sp=True, enable_flashcomm1=True,
                quant=quant, kv_cache_dtype="int8", role="colocated",
                stack_version=StackReleasePin.ASCEND_NIGHTLY.value,
            )

    # Sparse MLA on A3 colocated with INT8 KV remains supported.
    _, sparse_env, _, _ = _resolve(
        "deepseek-v3.2", _A3, layers=4, tp=4, ep=4, quant="w8a8_dynamic",
        kv_cache_dtype="int8", role="colocated",
        stack_version=StackReleasePin.ASCEND_NIGHTLY.value,
    )
    assert sparse_env.feature_plan is not None

    base = compose_clean_case("deepseek-v3.2", _A3, options={
        "admission_mode": _PROBE, "layers": 4, "n_routed_experts": 64,
        "tp": 4, "ep": 4, "sp": True, "enable_flashcomm1": True,
        "enable_fused_mc2": 0, "enable_force_eplb": True, "quant": "w8a8_dynamic",
        "stack_version": StackReleasePin.ASCEND_NIGHTLY.value,
    })
    with pytest.raises(ModelingError, match="combine_quant_mode"):
        _resolve_with_additional_config(base, {"combine_quant_mode": 4})
    with pytest.raises(ModelingError, match="hierarchy"):
        _resolve_with_additional_config(base, {"mc2_comm_alg": "hierarchy", "enable_fused_mc2": 0})
