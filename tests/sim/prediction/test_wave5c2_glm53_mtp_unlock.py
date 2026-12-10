# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Verify GLM-5.3-Flash KeyPool and draft MLA decode ABI selection."""

import pytest
from mindie_agent.contracts.abi_registry import symbols
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode
from mindie_agent.sim import api
from mindie_agent.sim.catalog.draft import draft_quant
from mindie_agent.sim.schema.step import OriginStepEvaluation, StepRequest

_PROBE = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE

pytestmark = pytest.mark.tier1

PROMPT_TOKENS = 512
MTP_PROPOSALS = 3


@pytest.mark.parametrize(
    ("quant", "proposals", "batch"),
    [
        pytest.param("w8a8", MTP_PROPOSALS, 1, id="w8a8-mtp-b1"),
        pytest.param("w8a8", MTP_PROPOSALS, 4, id="w8a8-mtp-b4"),
        pytest.param("w8a8", 0, 8, id="w8a8-nospec-b8"),
        pytest.param("mxfp8", 0, 1, id="mxfp8-nospec-b1"),
    ],
)
def test_glm53_flash_decode_abis(quant: str, proposals: int, batch: int) -> None:
    case = api.compose_case("glm-5.3-flash", "Ascend950DT_9582", options={
        "admission_mode": _PROBE,
        "layers": 16, "quant": quant, "dp": 1, "tp": 8, "ep": 8, "pp": 1,
        "prompt_tokens": PROMPT_TOKENS, "output_tokens": 48, "concurrency": batch,
        "spec_method": "mtp" if proposals else "none", "mtp_proposal_tokens": proposals,
        "graph_capture_mode": "decode_only_graph_capture",
    })
    query_tokens = 1 + proposals
    result = api.evaluate_step(case, StepRequest("decode", query_tokens, PROMPT_TOKENS, batch, scope="model", admission_mode=_PROBE))
    assert isinstance(result, OriginStepEvaluation)
    result.physical_plan.validate_executable_abis()

    attention_suffix = "latent_attention_batch" if batch > 1 else "latent_attention0"
    for _, kernels in result.physical_plan.kernels_by_rank:
        by_name = {op.occurrence_key[-1]: op for op in kernels}
        pool = by_name["s0.l3.cann_key_pool"]
        assert pool.abi_binding.aclnn_symbol == symbols.KeyPool
        assert pool.abi_binding.abi_verification_basis == "verified_shipping"
        hidden, state = pool.input_ports
        assert hidden.dtype == "bf16"
        assert hidden.logical_shape == (query_tokens * batch, case.model.hidden_size)
        assert state.dtype == "fp32"
        target = by_name[f"s0.l3.{attention_suffix}"]
        assert target.abi_binding.aclnn_symbol == symbols.FusedInferAttentionScore
        assert target.abi_binding.abi_verification_basis == "verified_shipping"

        draft_attention = {name: op for name, op in by_name.items()
                           if name.startswith("draft") and name.endswith(attention_suffix)}
        assert draft_attention.keys() == {
            f"draft{step}.s0.l0.{attention_suffix}" for step in range(proposals)
        }
        for attention in draft_attention.values():
            assert attention.abi_binding.aclnn_symbol == target.abi_binding.aclnn_symbol
            assert attention.abi_binding.abi_verification_basis == "verified_shipping"


def test_glm53_flash_mtp_draft_kv_is_bf16() -> None:
    case = api.compose_case("glm-5.3-flash", "Ascend950DT_9582", options={
        "admission_mode": _PROBE,
        "layers": 16, "quant": "w8a8", "dp": 1, "tp": 8, "ep": 8, "pp": 1,
        "prompt_tokens": PROMPT_TOKENS, "output_tokens": 48, "concurrency": 1,
        "spec_method": "mtp", "mtp_proposal_tokens": MTP_PROPOSALS,
        "graph_capture_mode": "decode_only_graph_capture",
    })
    assert draft_quant(case.model, case.model.auxiliary.value.mtp.value).kv_dtype == "bf16"
