# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
"""Zero-mock Wave I-2c parity tests for A3 static W8A8 MLA (`MlaPreprocess`/`AscendQuantV2`/`MlaPrologV3`)."""
from __future__ import annotations

from collections import Counter

import pytest
from mindie_agent.contracts.stage_e_admission import SimulationAdmissionMode, StackReleasePin
from mindie_agent.sim.public import sdk as api
from mindie_agent.sim.schema.step import StepRequest

pytestmark = pytest.mark.tier0
_PROBE, _A3, _RC1 = SimulationAdmissionMode.UNCERTIFIED_STRUCTURAL_PROBE, "Ascend910_9362", StackReleasePin.ASCEND_V0340RC1.value


def _eval_syms(model: str, opts: dict[str, object]) -> Counter[str]:
    case = api.compose_case(model, _A3, options={"layers": 4, "stack_version": _RC1, "admission_mode": _PROBE, "graph_capture_mode": "decode_only_graph_capture", **opts})
    ev = api.evaluate_step(case, StepRequest("decode", 4, 2048, 4, scope="model", admission_mode=_PROBE))
    ev.physical_plan.validate_executable_abis()
    assert ev.physical_plan.verify_work_conservation().value.is_clean
    assert all(
        not r.capture_lineage.present
        or r.capture_lineage.value.capture.graph_capturable
        or r.capture_lineage.value.capture.effective_capture_mode == "eager"
        for r in ev.evaluated_origin.kernels
    )
    return Counter(s for k in ev.physical_plan.kernels_by_rank[0][1] for s in k.abi_binding.device_kernel_expansion)


@pytest.mark.parametrize(("model", "opts", "exp_mlapo", "exp_v3", "min_aq2"), [
    ("deepseek-v3.2", {"tp": 16, "dp": 1, "ep": 16, "quant": "w8a8_dynamic", "kv_cache_dtype": "bf16"}, 4, 0, 4),
    ("glm-5.2", {"tp": 16, "dp": 1, "ep": 16, "quant": "w8a8_dynamic", "kv_cache_dtype": "bf16"}, 4, 0, 7),
    ("deepseek-v3.2", {"tp": 16, "dp": 1, "ep": 16, "quant": "w8a8c8", "kv_cache_dtype": "int8"}, 0, 0, 12),
    ("glm-5.2", {"tp": 16, "dp": 1, "ep": 16, "quant": "w8a8_dynamic", "kv_cache_dtype": "turboquant_4bit_nc"}, 0, 0, 12),
    ("glm-5.2", {"tp": 16, "dp": 1, "ep": 16, "quant": "w4a8_dynamic", "kv_cache_dtype": "int8"}, 0, 4, 0),
    ("glm-5.3", {"tp": 16, "dp": 1, "ep": 16, "quant": "w8a8_dynamic", "kv_cache_dtype": "bf16"}, 0, 4, 0),
    ("glm-5.3-flash", {"tp": 2, "dp": 2, "ep": 4, "quant": "w8a8_dynamic", "kv_cache_dtype": "bf16"}, 0, 0, 0),
    ("kimi-k3.1", {"tp": 2, "dp": 2, "ep": 4, "quant": "bf16", "kv_cache_dtype": "bf16"}, 0, 0, 0),
])
def test_w2k_mla_static_w8a8_and_prolog_v3_parity(model: str, opts: dict[str, object], exp_mlapo: int, exp_v3: int, min_aq2: int) -> None:
    syms = _eval_syms(model, opts)
    assert (syms["MlaPreprocess"], syms["MlaPrologV3"]) == (exp_mlapo, exp_v3)
    assert syms["AscendQuantV2"] >= min_aq2 if min_aq2 else syms["AscendQuantV2"] == 0
