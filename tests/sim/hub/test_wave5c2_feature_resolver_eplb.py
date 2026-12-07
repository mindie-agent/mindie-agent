# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""Regression coverage for A5 Force-EPLB caller qualification in the hub."""

import pytest
from mindie_agent.sim import api
from mindie_agent.sim.hub.feature_resolver import resolve_force_eplb_mode
from mindie_agent.sim.hub.spine import CanonicalOriginSpine
from mindie_agent.sim.ir.feature_plan import ForceEplbMode
from mindie_agent.sim.schema.common import ModelingError
from mindie_agent.sim.schema.step import StepRequest

pytestmark = pytest.mark.tier0


@pytest.mark.parametrize(
    "tp,dp,ep,sp,mode",
    [
        pytest.param(1, 8, 8, False, "dp_ep", id="dp8-ep8"),
        pytest.param(2, 8, 8, False, "dp_ep", id="ep-subgroup"),
        pytest.param(2, 8, 8, True, "sp_mc2", id="sp-takes-precedence"),
        pytest.param(8, 1, 8, False, "mc2_tp", id="tp-only"),
    ],
)
def test_a5_resolves_aligned_force_eplb_caller(tp: int, dp: int, ep: int, sp: bool, mode: ForceEplbMode) -> None:
    assert resolve_force_eplb_mode(
        arch="A5", has_moe=True, sp_enabled=sp, tp=tp, dp=dp, ep=ep, dcp=1,
    ) == mode


@pytest.mark.parametrize(
    "tp,dp,ep,dcp,moe",
    [
        pytest.param(1, 8, 1, 1, True, id="no-expert-parallelism"),
        pytest.param(2, 4, 8, 2, True, id="decode-context-parallelism"),
        pytest.param(1, 8, 8, 1, False, id="dense-model"),
        pytest.param(1, 8, 3, 1, True, id="ep-does-not-divide-world"),
        pytest.param(4, 2, 2, 1, True, id="tp-does-not-divide-ep"),
        pytest.param(0, 8, 8, 1, True, id="zero-tp"),
        pytest.param(1, 0, 8, 1, True, id="zero-dp"),
    ],
)
def test_a5_rejects_incompatible_force_eplb_caller(tp: int, dp: int, ep: int, dcp: int, moe: bool) -> None:
    with pytest.raises(ModelingError, match=r"^force_eplb_requires_compatible_communicator:A5:"):
        resolve_force_eplb_mode(
            arch="A5", has_moe=moe, sp_enabled=False, tp=tp, dp=dp, ep=ep, dcp=dcp,
        )


def test_a5_dp8_ep8_force_eplb_passes_hub_resolution() -> None:
    case = api.compose_case("deepseek-v4.1-flash", "Ascend950DT_9582", options={
        "dp": 8, "tp": 1, "ep": 8, "quant": "fp8", "enable_force_eplb": True,
        "graph_capture_mode": "decode_only_graph_capture",
        "concurrency": 8, "prompt_tokens": 4096, "output_tokens": 32,
    })
    request = StepRequest("decode", 1, 4096, 8, scope="model")
    environment = CanonicalOriginSpine(case).resolve_environment(request)
    assert environment.feature_plan.moe.force_eplb_mode == "dp_ep"
