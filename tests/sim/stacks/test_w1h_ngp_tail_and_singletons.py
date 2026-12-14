# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Zero-mock unit tests for Wave I-1b NGP tail guards and positive singletons."""
from __future__ import annotations

from dataclasses import replace

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim.catalog import load_model
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.bindings import DTypeCode
from mindie_agent.sim.ir.memory_ledger import StatePlaneResidency
from mindie_agent.sim.ir.total_values import Slot
from mindie_agent.sim.public.sdk import compose_case, evaluate_step
from mindie_agent.sim.schema.case import Case, KvTransferConfigOption
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3_9362 = "Ascend910_9362"
_A3_9382 = "Ascend910_9382"
_A5_9582 = "Ascend950DT_9582"
_DECODE_4K = StepRequest("decode", 1, 4096, 1, scope="model", admission_mode=_PROBE)
_KIMI_LINEAR_HIDDEN = 2304
_KIMI_LINEAR_LAYERS = 27
_KIMI_LINEAR_GATE_RANK = 128
_QWEN4_CONTEXT_32K = 32768
_GLM53_CONTEXT = 512


def _inject_spine_requested(
    case: Case,
    *,
    mamba_cache_mode: str,
    kv_connector: str,
    kv_role: str,
) -> Case:
    assert case.runtime.spine_contract.present
    receipt = case.runtime.spine_contract.value
    req_opts = replace(
        receipt.requested_options,
        mamba_cache_mode=mamba_cache_mode,
        kv_transfer_config=Slot.of(KvTransferConfigOption(kv_connector=kv_connector, kv_role=kv_role)),
    )
    return replace(
        case,
        runtime=replace(case.runtime, spine_contract=Slot.of(replace(receipt, requested_options=req_opts))),
    )


def test_gdn_recoverssm_kv_transfer_connector_forwarded_end_to_end() -> None:
    base_opts: dict[str, object] = {
        "layers": 4,
        "tp": 4,
        "ep": 4,
        "sp": True,
        "enable_flashcomm1": True,
        "enable_force_eplb": True,
        "quant": "w8a8_dynamic",
        "spec_method": "ngram",
        "mtp_proposal_tokens": 3,
        "recover_ssm": True,
        "prefix_cache_mode": "shared",
        "admission_mode": _PROBE,
    }
    bad_case = _inject_spine_requested(
        compose_case("qwen3.6-35b-a3b", _A3_9362, options=base_opts),
        mamba_cache_mode="align",
        kv_connector="AscendStoreConnector",
        kv_role="kv_both",
    )
    with pytest.raises(ModelingError, match="gdn_recoverssm_unsupported_kv_connector:AscendStoreConnector"):
        evaluate_step(bad_case, _DECODE_4K)

    ok_case = _inject_spine_requested(
        compose_case("qwen3.6-35b-a3b", _A3_9362, options=base_opts),
        mamba_cache_mode="align",
        kv_connector="MooncakeConnectorV2",
        kv_role="kv_both",
    )
    ev = evaluate_step(ok_case, _DECODE_4K)
    ev.physical_plan.validate_executable_abis()


def test_kimi_linear_48b_a3b_catalog_and_kda_full_rank_gate_and_siblings() -> None:
    model = load_model("kimi-linear-48b-a3b")
    assert model.hidden_size == _KIMI_LINEAR_HIDDEN
    assert model.layers == _KIMI_LINEAR_LAYERS
    assert not model.auxiliary.present or not model.auxiliary.value.dspark.present
    mla_layers = [p for p in model.layer_plans if p.attention == "mla"]
    kda_layers = [p for p in model.layer_plans if p.attention == "kda"]
    assert len(mla_layers) == 7
    assert len(kda_layers) == 20
    assert all(p.q_lora_rank == 0 and not p.mla_output_gate for p in mla_layers)
    assert all(p.gate_rank == _KIMI_LINEAR_GATE_RANK and not p.kda_beta_in_kernel for p in kda_layers)

    with pytest.raises(
        ModelingError,
        match="kda_mixed_projection_requires_integral_equal_heads_and_full_rank_bf16_gate",
    ):
        compose_case(
            "kimi-linear-48b-a3b",
            _A3_9362,
            options={"layers": 13, "tp": 4, "ep": 4, "quant": "bf16", "admission_mode": _PROBE},
        )

    # Positive siblings: Kimi-K3.1 (full-rank KDA gate) & GLM-5.3-Flash (low-rank gate with kda_beta_in_kernel=True).
    k31 = compose_case(
        "kimi-k3.1",
        _A3_9382,
        options={"layers": 4, "tp": 4, "ep": 4, "quant": "bf16", "admission_mode": _PROBE},
    )
    evaluate_step(k31, _DECODE_4K).physical_plan.validate_executable_abis()

    glm_flash = compose_case(
        "glm-5.3-flash",
        _A3_9362,
        options={"layers": 4, "tp": 4, "ep": 4, "quant": "bf16", "admission_mode": _PROBE},
    )
    evaluate_step(glm_flash, _DECODE_4K).physical_plan.validate_executable_abis()


def test_a3_dsv4_turboquant_requires_explicit_int8_indexer_without_rejecting_valid_entries() -> None:
    base_dsv4: dict[str, object] = {
        "layers": 4,
        "dp": 2,
        "tp": 2,
        "ep": 4,
        "sp": True,
        "enable_flashcomm1": True,
        "enable_shared_expert_dp": True,
        "enable_fused_mc2": 0,
        "enable_force_eplb": True,
        "quant": "w8a8_dynamic",
        "kv_cache_dtype": "turboquant_4bit_nc",
        "admission_mode": _PROBE,
    }
    # Missing explicit indexer_kv_dtype='int8' on A3 DS-V4 MUST fail closed with "indexer".
    for model_id in ("deepseek-v4-pro-0813", "deepseek-v4-flash"):
        with pytest.raises(ModelingError, match="indexer"):
            compose_case(model_id, _A3_9382, options=base_dsv4)
        with pytest.raises(ModelingError, match="indexer"):
            compose_case(model_id, _A3_9382, options={**base_dsv4, "indexer_kv_dtype": "bf16"})

    # Explicit indexer_kv_dtype='int8' passes stack resolution & logical invocation on A3 DS-V4 / DS-V4-Flash.
    for model_id in ("deepseek-v4-pro-0813", "deepseek-v4-flash"):
        ok = compose_case(model_id, _A3_9382, options={**base_dsv4, "indexer_kv_dtype": "int8"})
        inv = CanonicalOriginSpine(ok).resolve_invocation(_DECODE_4K)
        assert inv.logical_graph.checkpoint_quant.cache_state_abi.fa_quant_mode == "turboquant_v4"

    # Non-DS-V4 TurboQuant (GLM-5.2, DeepSeek-V3.2) has has_csa2_compressed_indexer=False -> accepted without explicit int8.
    for model_id in ("glm-5.2", "deepseek-v3.2"):
        sfa = compose_case(
            model_id,
            _A3_9382,
            options={
                "layers": 4,
                "dp": 2,
                "tp": 2,
                "ep": 4,
                "quant": "w8a8_dynamic",
                "kv_cache_dtype": "turboquant_4bit_nc",
                "admission_mode": _PROBE,
            },
        )
        inv = CanonicalOriginSpine(sfa).resolve_invocation(_DECODE_4K)
        assert inv.logical_graph.checkpoint_quant.cache_state_abi.fa_quant_mode == "turboquant_sfa"


# Compiles and evaluates full 40-layer Qwen4-35B-A3B across PCP=2 and PCP=4 (32K context).
@pytest.mark.case_timeout(90)
def test_qwen4_32k_pcp_gqa_kv_sharding_and_state_plane_guard_intact() -> None:
    # StatePlaneResidency invariant itself remains strictly enforced.
    with pytest.raises(ValueError, match="state_plane_valid_exceeds_allocated:gqa_kv"):
        StatePlaneResidency("gqa_kv", DTypeCode.BF16, allocated_hbm_bytes=128, valid_hbm_bytes=256)

    for pcp in (2, 4):
        case = compose_case(
            "qwen4-35b-a3b",
            _A3_9362,
            options={
                "layers": 40,
                "tp": 2,
                "pcp": pcp,
                "ep": 2 * pcp,
                "sp": True,
                "enable_flashcomm1": True,
                "enable_force_eplb": True,
                "quant": "w8a8_dynamic",
                "kv_cache_dtype": "bf16",
                "stack_version": "qwen4-35b-a3b@cd01a021",
                "admission_mode": _PROBE,
            },
        )
        ev = evaluate_step(
            case,
            StepRequest("decode", 1, _QWEN4_CONTEXT_32K, 4, scope="model", admission_mode=_PROBE),
        )
        ev.physical_plan.validate_executable_abis()
        assert ev.physical_plan.execution_envelope.present
        baseline = ev.physical_plan.execution_envelope.value.capacity_state.resident_baseline
        assert baseline.present
        for die in baseline.value.dies:
            kv = next(plane for plane in die.state_planes.planes if plane.plane == "gqa_kv")
            assert 0 < kv.valid_hbm_bytes <= kv.allocated_hbm_bytes


def test_glm53_pp2_stage1_topk_transfer_preserves_int32_sparse_indices() -> None:
    case = compose_case(
        "glm-5.3",
        _A5_9582,
        options={
            "layers": 8,
            "pp": 2,
            "tp": 2,
            "ep": 2,
            "quant": "w8a8_mxfp8",
            "kv_cache_dtype": "bf16",
            "pp_layer_partition": [4, 4],
            "enable_force_eplb": True,
            "sp": False,
            "admission_mode": _PROBE,
        },
    )
    ev = evaluate_step(
        case,
        StepRequest("decode", 1, _GLM53_CONTEXT, 4, scope="model", admission_mode=_PROBE),
    )
    ev.physical_plan.validate_executable_abis()
    kernels = [op for _, rks in ev.physical_plan.kernels_by_rank for op in rks]
    topk_transfers = [op for op in kernels if op.occurrence_key[3] == "s1.l4.topk_transfer"]
    assert topk_transfers
    assert all(op.abi_binding.aclnn_symbol == "HcclSend" for op in topk_transfers)
    assert all(
        op.output_ports and op.output_ports[0].dtype == DTypeCode.INT32
        for op in topk_transfers
    )
    assert any(op.occurrence_key[3] == "s1.l4.latent_attention_batch" for op in kernels)
