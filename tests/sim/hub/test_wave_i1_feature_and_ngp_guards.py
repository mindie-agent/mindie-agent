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

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim import api
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.hub.feature_resolver import model_uses_sfa_sparse
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.op_enums import parse_fusion_role
from mindie_agent.sim.schema.case import Case
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest
from mindie_agent.sim.stacks.vllm_ascend.adapter import VllmAscendStackAdapter

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A2 = "Ascend910B4"
_A3 = "Ascend910_9362"
_A5 = "Ascend950DT_9582"


def _resolve(model: str, hardware: str, *, step: StepRequest | None = None, **options):
    case = api.compose_case(model, hardware, options={
        "admission_mode": _PROBE,
        "prompt_tokens": 512,
        "output_tokens": 8,
        "concurrency": 2,
        **options,
    })
    spine = CanonicalOriginSpine(case)
    req = step or StepRequest("decode", 1, 512, (1,) * case.runtime.parallel.dp, scope="model", admission_mode=_PROBE)
    env = spine.resolve_environment(req)
    return case, spine, env, spine.resolve_invocation(req)


def _resolve_with_additional_config(case: Case, additional_config: dict[str, int | str]):
    assert case.runtime.spine_contract.present
    receipt = case.runtime.spine_contract.value
    req_opts = {
        **receipt.requested_options_dict(),
        "additional_config": dict(additional_config),
    }
    return VllmAscendStackAdapter().resolve_options(
        case.model,
        case.machine,
        case.runtime.parallel,
        role=case.runtime.stack_context.deployment_role or "colocated",
        track=receipt.stack_track or "shipping",
        requested_options=req_opts,
        field_origins={},
    )


@pytest.mark.parametrize("sp_opts", ({"sp": False, "enable_flashcomm1": False}, {"enable_flashcomm1": False}))
def test_kimi_k3_explicit_sp_false_keeps_mc2_tp_force_eplb(sp_opts: dict[str, bool]):
    case, spine, env, invocation = _resolve(
        "kimi-k3", _A5, layers=4, tp=2, dp=1, pp=2, ep=2, quant="w8a8_mxfp8",
        enable_force_eplb=True, **sp_opts,
        stack_version=StackReleasePin.ASCEND_NIGHTLY.value,
    )
    assert case.runtime.sharding_overrides.force_eplb_mode == "mc2_tp"
    assert env.feature_plan.moe.force_eplb_mode == "mc2_tp"
    plan = spine.compile_physical_plan(invocation.program, invocation)
    assert plan.verify_work_conservation().value.is_clean


def test_pcp_allowed_on_qsa_gdn_and_rejected_on_stock_gdn_and_msa_gbsa():
    for model, pin in (
        ("qwen4-35b-a3b", StackReleasePin.ASCEND_QWEN4_PREVIEW.value),
        ("qwen3.8-flash-next", StackReleasePin.ASCEND_NIGHTLY.value),
    ):
        _, spine, _, invocation = _resolve(
            model, _A3, layers=4, tp=2, dp=1, pcp=2, ep=4, quant="w8a8_dynamic",
            stack_version=pin,
        )
        plan = spine.compile_physical_plan(invocation.program, invocation)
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
    _, _, env, _ = _resolve(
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
    step = StepRequest("decode", 16, 512, (1,), scope="model", admission_mode=_PROBE)
    _, _, _, inv = _resolve(
        "qwen3.6-35b-a3b", _A5, step=step, layers=4, tp=2, dp=1, ep=2, quant="w8a8_mxfp8",
        spec_method="dflash", mtp_proposal_tokens=15, recover_ssm=False,
        stack_version=StackReleasePin.ASCEND_NIGHTLY.value,
    )
    gdn_ops = [op for op in inv.logical_graphs[0] if op.semantic_kind in {"gdn_gating", "recurrent_vector"}]
    assert any(
        op.op_id.endswith(".decode_recurrent_scan")
        and op.execution.lowering.implementation.value_or("") == "analytical"
        for op in gdn_ops
    )
    # Multi-query bf16 GDN decode without dflash draft compiles end-to-end cleanly.
    body_step = StepRequest("decode", 16, 512, (1,), scope="model", admission_mode=_PROBE)
    _, spine, _, body_inv = _resolve(
        "qwen3.6-35b-a3b", _A5, step=body_step, layers=4, tp=2, dp=1, ep=2, quant="w8a8_mxfp8",
        recover_ssm=False, stack_version=StackReleasePin.ASCEND_NIGHTLY.value,
    )
    plan = spine.compile_physical_plan(body_inv.program, body_inv)
    assert plan.verify_work_conservation().value.is_clean


@pytest.mark.parametrize("pin", (StackReleasePin.ASCEND_V0340RC1.value, StackReleasePin.ASCEND_NIGHTLY.value))
def test_qwen4_moe_rejected_on_stock_releases_and_accepted_on_preview(pin: str):
    with pytest.raises(ModelingError, match="stack_release_model_architecture_unsupported"):
        _resolve("qwen4-35b-a3b", _A3, layers=4, tp=2, ep=2, quant="w4a8_dynamic", stack_version=pin)
    _, _, env, _ = _resolve(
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
    _, _, sparse_env, _ = _resolve(
        "deepseek-v3.2", _A3, layers=4, tp=4, ep=4, quant="w8a8_dynamic",
        kv_cache_dtype="int8", role="colocated",
        stack_version=StackReleasePin.ASCEND_NIGHTLY.value,
    )
    assert sparse_env.feature_plan is not None

    base = api.compose_case("deepseek-v3.2", _A3, options={
        "admission_mode": _PROBE, "layers": 4, "n_routed_experts": 64,
        "tp": 4, "ep": 4, "sp": True, "enable_flashcomm1": True,
        "enable_fused_mc2": 0, "enable_force_eplb": True, "quant": "w8a8_dynamic",
        "stack_version": StackReleasePin.ASCEND_NIGHTLY.value,
    })
    with pytest.raises(ModelingError, match="combine_quant_mode"):
        _resolve_with_additional_config(base, {"combine_quant_mode": 4})
    with pytest.raises(ModelingError, match="hierarchy"):
        _resolve_with_additional_config(base, {"mc2_comm_alg": "hierarchy", "enable_fused_mc2": 0})
