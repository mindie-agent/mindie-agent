# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Zero-mock Wave I-3 parity tests for GDN prepare, mixed W8A8 MLA, Kimi-K3 SP/MXFP, and A5 MC2."""
from __future__ import annotations

from collections import Counter

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.public import sdk as api
from mindie_agent.sim.schema.step import StepRequest

pytestmark = [pytest.mark.tier0, pytest.mark.case_timeout(60)]
_P = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE
_A3, _A5 = "Ascend910_9362", "Ascend950DT_9582"
_RC1, _NIGHTLY = StackReleasePin.ASCEND_V0340RC1.value, "nightly-main@a28bbccfd"


def _eval(model: str, hw: str, opts: dict[str, object]) -> tuple[Counter[str], str, str]:
    case = api.compose_case(model, hw, options={"layers": 4, "admission_mode": _P, "graph_capture_mode": "decode_only_graph_capture", **opts})
    ev = api.evaluate_step(case, StepRequest("decode", 4, 2048, 4, scope="model", admission_mode=_P))
    ev.physical_plan.validate_executable_abis()
    assert ev.physical_plan.verify_work_conservation().value.is_clean
    assert all(
        not r.capture_lineage.present
        or r.capture_lineage.value.capture.graph_capturable
        or r.capture_lineage.value.capture.effective_capture_mode == "eager"
        for r in ev.evaluated_origin.kernels
    )
    syms = Counter(s for k in ev.physical_plan.kernels_by_rank[0][1] for s in k.abi_binding.device_kernel_expansion)
    src = dict(case.model.quant.value.source) if case.model.quant.present else {}
    return syms, str(src.get("checkpoint", "")), str(case.model.kv_dtype)


def test_w3e_gdn_prepare_kernel_nightly_and_guards() -> None:
    s_n, _, _ = _eval("qwen3.8-27b", _A3, {"tp": 4, "dp": 1, "ep": 1, "quant": "w8a8_dynamic", "stack_version": _NIGHTLY})
    s_rc, _, _ = _eval("qwen3.8-27b", _A3, {"tp": 4, "dp": 1, "ep": 1, "quant": "w8a8_dynamic", "stack_version": _RC1})
    s_nxt, _, _ = _eval("qwen3-next", _A3, {"tp": 4, "dp": 1, "ep": 4, "quant": "w8a8_dynamic", "stack_version": _NIGHTLY})
    assert (s_n["fused_gdn_prepare_kernel"], s_rc["fused_gdn_prepare_kernel"]) == (3, 0)
    assert (s_nxt["fused_gdn_prepare_kernel"], s_nxt["fused_qkvzba_split_reshape_cat_kernel"]) == (0, 3)


def test_w3e_curated_mixed_w8a8_mla_and_indexer_float_parity() -> None:
    s_ds, ck_ds, kv_ds = _eval("deepseek-v3.2", _A3, {"tp": 4, "dp": 1, "ep": 4, "quant": "w8a8_dynamic", "kv_cache_dtype": "bf16", "sp": False, "enable_flashcomm1": False, "stack_version": _RC1})
    s_c8, ck_c8, kv_c8 = _eval("deepseek-v3.2", _A3, {"tp": 4, "dp": 1, "ep": 4, "quant": "w8a8c8", "kv_cache_dtype": "int8", "sp": True, "enable_flashcomm1": True, "stack_version": _RC1})
    s_g5, ck_g5, _ = _eval("glm-5", _A3, {"tp": 2, "dp": 4, "ep": 8, "quant": "w8a8_dynamic", "kv_cache_dtype": "bf16", "sp": True, "enable_flashcomm1": True, "stack_version": _RC1})
    s_g53, ck_g53, _ = _eval("glm-5.3", _A3, {"tp": 2, "dp": 4, "ep": 8, "quant": "w8a8_dynamic", "kv_cache_dtype": "bf16", "sp": True, "enable_flashcomm1": True, "stack_version": _RC1})
    assert ck_ds == "Eco-Tech/DeepSeek-V3.2-w8a8-mtp-QuaRot" and kv_ds == "bf16"
    assert (s_ds["MlaPreprocess"], s_ds["AscendQuantV2"]) == (4, 4) and s_ds["MatMulV2"] >= 9
    assert ck_c8 == "Eco-Tech/DeepSeek-V3.2-w8a8-mtp-QuaRot" and kv_c8 == "int8" and s_c8["MatMulV2"] >= 9
    assert ck_g5 == "Eco-Tech/GLM-5-w8a8" and (s_g5["MlaPreprocess"], s_g5["MlaPrologV3"], s_g5["AscendQuantV2"]) == (4, 0, 4)
    assert ck_g53 == "Eco-Tech/GLM-5.3-w8a8" and (s_g53["MlaPreprocess"], s_g53["MlaPrologV3"]) == (0, 4)


def test_w3e_kimi_k3_sp_mxfp_and_a5_tp_mc2_overlap_parity() -> None:
    s_k3, _, _ = _eval("kimi-k3", _A3, {"tp": 4, "dp": 1, "ep": 4, "quant": "w4a8_dynamic", "sp": False, "enable_flashcomm1": False, "stack_version": _NIGHTLY})
    s_k31, _, _ = _eval("kimi-k3.1", _A3, {"tp": 4, "dp": 1, "ep": 4, "quant": "bf16", "sp": False, "enable_flashcomm1": False, "stack_version": _NIGHTLY})
    s_k3a5, ck_k3a5, _ = _eval("kimi-k3", _A5, {"tp": 1, "dp": 4, "ep": 4, "quant": "w4a8_mxfp", "sp": False, "enable_flashcomm1": False, "stack_version": _NIGHTLY})
    s_q38, _, _ = _eval("qwen3.8-2.4t-a95b", _A5, {"tp": 4, "dp": 1, "ep": 4, "quant": "w8a8_dynamic", "sp": True, "enable_flashcomm1": True, "stack_version": _NIGHTLY})
    s_q35, _, _ = _eval("qwen3.5-397b-a17b", _A5, {"tp": 4, "dp": 1, "ep": 4, "quant": "w4a8_mxfp", "sp": True, "enable_flashcomm1": True, "stack_version": _NIGHTLY})
    assert s_k3["hcom_reduceScatter_"] >= 8 and s_k31["hcom_reduceScatter_"] == 0
    assert ck_k3a5 == "Eco-Tech/Kimi-K3-w4a8-mxfp" and s_k3a5["MatMulV3"] >= 12
    assert (s_q38["MatmulReduceScatter"], s_q38["AllGatherMatmul"], s_q38["fused_gdn_prepare_kernel"]) == (0, 0, 3)
    assert (s_q35["MatmulReduceScatter"], s_q35["AllGatherMatmul"], s_q35["fused_gdn_prepare_kernel"]) == (0, 0, 3)
